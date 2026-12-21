"""A small CNN that classifies the attended ear (left or right) directly from 1 s of EEG.

This is the "direct classification" family of AAD methods (for example
Vandecappelle et al. 2021, eLife). It does not use the audio at test time.
The dataset authors warn that this family is the most prone to two problems:

1. Trial identity leakage: attention stays on one ear for a whole trial, so a
   model that can recognise which trial a window came from gets the label for free.
2. Eye gaze bias: subjects may look toward the attended side, and EEG picks up
   eye movements, which the dataset does not control for.

We use it here mainly to measure how much the evaluation split changes results.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

FS = 64
WIN = FS  # 1 s input windows


class SmallCNN(nn.Module):
    def __init__(self, n_ch=64, n_filters=16, kernel=9, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, n_filters, kernel),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(n_filters, 2),
        )

    def forward(self, x):  # x: (B, C, T)
        return self.net(x)


def make_windows(data):
    """Cut every trial into non overlapping 1 s windows.

    Returns X (N, 64, 64) float32, y (N,), and per window metadata arrays
    subject, trial_id, part, and index of the window inside its trial.
    """
    X, y, subj, trial, part, idx = [], [], [], [], [], []
    for s, trials in data.items():
        for t in trials:
            e = t.eeg_cnn
            e = (e - e.mean(0)) / (e.std(0) + 1e-6)  # z-score each channel per trial
            n = len(e) // WIN
            w = e[: n * WIN].reshape(n, WIN, -1).transpose(0, 2, 1)
            X.append(w.astype(np.float32))
            y.append(np.full(n, 1 if t.attended_ear == "R" else 0))
            subj.append(np.full(n, s))
            trial.append(np.full(n, t.trial_id))
            part.append(np.full(n, t.part))
            idx.append(np.arange(n))
    cat = np.concatenate
    return cat(X), cat(y), cat(subj), cat(trial), cat(part), cat(idx)


def train(X, y, epochs=20, batch=256, lr=1e-3, wd=1e-4, seed=0, verbose=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        tot = 0.0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if verbose:
            print(f"  epoch {ep + 1}: loss {tot / len(X):.3f}", flush=True)
    return model


@torch.no_grad()
def predict_proba(model, X, batch=2048):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.softmax(model(torch.from_numpy(X[i:i + batch])), 1)[:, 1].numpy())
    return np.concatenate(out)
