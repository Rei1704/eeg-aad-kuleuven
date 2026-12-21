"""Linear backward model (stimulus reconstruction) for auditory attention decoding.

A decoder w maps time lagged EEG to the speech envelope:

    s_hat(t) = sum_c sum_tau w[c, tau] * eeg[t + tau, c],   tau in 0..250 ms

It is trained with ridge regression on the attended envelope. To decide attention
for a window of EEG, we correlate s_hat with both candidate envelopes and pick the
speaker with the higher correlation (O'Sullivan et al. 2015, Biesmans et al. 2016).
"""

from __future__ import annotations

import numpy as np

FS = 32
MAX_LAG_MS = 250
N_LAGS = int(round(MAX_LAG_MS / 1000 * FS)) + 1  # 9 lags at 32 Hz
ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def lag_matrix(eeg: np.ndarray, n_lags: int = N_LAGS) -> np.ndarray:
    """(T, C) -> (T, C * n_lags) with eeg[t + tau] for tau = 0..n_lags-1 (zero padded)."""
    T, C = eeg.shape
    X = np.zeros((T, C * n_lags), dtype=np.float64)
    for tau in range(n_lags):
        X[: T - tau, tau * C:(tau + 1) * C] = eeg[tau:]
    return X


def zscore(x, axis=0):
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + 1e-12)


class TrialStats:
    """Per trial lagged EEG and sufficient statistics (X'X, X'y) for fast ridge CV."""

    def __init__(self, trial):
        X = lag_matrix(zscore(trial.eeg_lin.astype(np.float64)))
        self.ya = zscore(trial.env_att.astype(np.float64))
        self.yu = zscore(trial.env_unatt.astype(np.float64))
        self.XtX = X.T @ X
        self.Xty = X.T @ self.ya
        self.X = X.astype(np.float32)  # keep a float32 copy to save memory


def ridge_solve(XtX, Xty, alpha):
    d = XtX.shape[0]
    lam = alpha * np.trace(XtX) / d
    return np.linalg.solve(XtX + lam * np.eye(d), Xty)


def fit(stats: list[TrialStats], alpha: float):
    XtX = sum(s.XtX for s in stats)
    Xty = sum(s.Xty for s in stats)
    return ridge_solve(XtX, Xty, alpha)


def select_alpha(stats: list[TrialStats], groups: list, alphas=ALPHAS) -> float:
    """Inner cross validation over groups of trials; maximise reconstruction r."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    XtX_all = sum(s.XtX for s in stats)
    Xty_all = sum(s.Xty for s in stats)
    scores = []
    for a in alphas:
        rs = []
        for g in uniq:
            held = [s for s, gg in zip(stats, groups) if gg == g]
            w = ridge_solve(XtX_all - sum(s.XtX for s in held),
                            Xty_all - sum(s.Xty for s in held), a)
            for s in held:
                rs.append(np.corrcoef(s.X @ w, s.ya)[0, 1])
        scores.append(np.mean(rs))
    return alphas[int(np.argmax(scores))]


def window_decisions(recon, ya, yu, win_samples):
    """Correct/incorrect per non overlapping window: is corr(recon, attended) larger?"""
    out = []
    for start in range(0, len(recon) - win_samples + 1, win_samples):
        sl = slice(start, start + win_samples)
        ra = np.corrcoef(recon[sl], ya[sl])[0, 1]
        ru = np.corrcoef(recon[sl], yu[sl])[0, 1]
        out.append(ra > ru)
    return np.array(out, dtype=bool)
