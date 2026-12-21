"""Linear backward model under four evaluation schemes.

Schemes (all subject specific except loso):
  random_window      windows of length W from all trials shuffled into 5 folds (leaky)
  leave_one_trial    20 folds, one trial held out (other trials may share its audio)
  leave_one_story    4 folds, every trial that uses the same story part is held out,
                     so no test audio is ever seen in training
  leave_one_subject  decoder trained on the other 15 subjects

The ridge penalty is always picked by nested CV on the training data only. For the
subject specific schemes the inner CV holds out story parts. The random_window scheme
uses one penalty per subject, picked the same way on all of that subject's data,
which is a small extra leak we accept to keep that scheme cheap.
leave_one_trial_leaky_tuning repeats leave_one_trial with an inner CV that holds
out single trials, to show what leaky hyperparameter tuning does.

Usage: python scripts/02_run_linear.py --cache cache --out results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aad.data import load_all  # noqa: E402
from aad.linear import (ALPHAS, FS, TrialStats, fit, ridge_solve, select_alpha,  # noqa: E402
                        window_decisions)

WINDOWS = [1, 2, 5, 10, 20, 30]
SEED = 0

p = argparse.ArgumentParser()
p.add_argument("--cache", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

data = load_all(args.cache)
stats = {s: [TrialStats(t) for t in trials] for s, trials in data.items()}
rows, recon_rows = [], []


def evaluate(scheme, subject, test_stats, w):
    for s in test_stats:
        rec = s.X @ w
        recon_rows.append(dict(scheme=scheme, subject=subject,
                               r_att=np.corrcoef(rec, s.ya)[0, 1],
                               r_unatt=np.corrcoef(rec, s.yu)[0, 1]))
        yield rec, s


def add(scheme, subject, decisions_by_w, alpha=None):
    for W, d in decisions_by_w.items():
        d = np.concatenate(d)
        rows.append(dict(scheme=scheme, subject=subject, window_s=W,
                         accuracy=d.mean(), n_windows=len(d), alpha=alpha))


best_alpha = {}
for subj, st in stats.items():
    trials = data[subj]

    parts = np.array([t.part for t in trials])

    # leave one trial out. The ridge penalty is chosen by an inner CV that holds out
    # story parts (no shared audio). A second variant chooses it with an inner
    # leave-one-trial-out CV, which shares audio between inner train and validation.
    for name, inner in [("leave_one_trial", "story"), ("leave_one_trial_leaky_tuning", "trial")]:
        dec = {W: [] for W in WINDOWS}
        alphas_used = []
        for i in range(len(st)):
            keep = [j for j in range(len(st)) if j != i]
            train = [st[j] for j in keep]
            groups = [parts[j] for j in keep] if inner == "story" else keep
            a = select_alpha(train, groups)
            alphas_used.append(a)
            w = fit(train, a)
            for rec, s in evaluate(name, subj, [st[i]], w):
                for W in WINDOWS:
                    dec[W].append(window_decisions(rec, s.ya, s.yu, W * FS))
        add(name, subj, dec, float(np.median(alphas_used)))
    best_alpha[subj] = select_alpha(st, list(parts))

    # leave one story part out
    dec = {W: [] for W in WINDOWS}
    for part in np.unique(parts):
        train = [s for s, pp in zip(st, parts) if pp != part]
        a = select_alpha(train, [pp for pp in parts if pp != part])
        w = fit(train, a)
        test = [s for s, pp in zip(st, parts) if pp == part]
        for rec, s in evaluate("leave_one_story", subj, test, w):
            for W in WINDOWS:
                dec[W].append(window_decisions(rec, s.ya, s.yu, W * FS))
    add("leave_one_story", subj, dec)

    # random window split (5 folds), alpha fixed to the subject's CV choice
    X = np.concatenate([s.X for s in st])
    ya = np.concatenate([s.ya for s in st])
    yu = np.concatenate([s.yu for s in st])
    XtX_all = sum(s.XtX for s in st)
    Xty_all = sum(s.Xty for s in st)
    rng = np.random.default_rng(SEED + subj)
    for W in WINDOWS:
        n = W * FS
        starts = []
        off = 0
        for s in st:
            starts += [off + k for k in range(0, len(s.ya) - n + 1, n)]
            off += len(s.ya)
        starts = np.array(starts)
        fold = rng.permutation(len(starts)) % 5
        d = []
        for f in range(5):
            mask = np.zeros(len(ya), bool)
            for st0 in starts[fold == f]:
                mask[st0:st0 + n] = True
            # training statistics = all data minus the held out windows (cheaper)
            Xte = X[mask].astype(np.float64)
            wv = ridge_solve(XtX_all - Xte.T @ Xte, Xty_all - Xte.T @ ya[mask],
                             best_alpha[subj])
            for st0 in starts[fold == f]:
                sl = slice(st0, st0 + n)
                d.append(window_decisions(X[sl] @ wv, ya[sl], yu[sl], n))
        add("random_window", subj, {W: d}, best_alpha[subj])
    print(f"S{subj} done (alpha={best_alpha[subj]})", flush=True)

# leave one subject out
subj_XtX = {s: sum(x.XtX for x in st) for s, st in stats.items()}
subj_Xty = {s: sum(x.Xty for x in st) for s, st in stats.items()}
for subj in stats:
    others = [s for s in stats if s != subj]
    # inner CV over the 15 training subjects (5 groups of 3)
    groups = np.arange(len(others)) % 5
    tot_XtX = sum(subj_XtX[s] for s in others)
    tot_Xty = sum(subj_Xty[s] for s in others)
    scores = []
    alphas = ALPHAS
    for a in alphas:
        rs = []
        for g in range(5):
            held = [s for s, gg in zip(others, groups) if gg == g]
            w = ridge_solve(tot_XtX - sum(subj_XtX[s] for s in held),
                            tot_Xty - sum(subj_Xty[s] for s in held), a)
            rs += [np.corrcoef(x.X @ w, x.ya)[0, 1] for s in held for x in stats[s]]
        scores.append(np.mean(rs))
    a = alphas[int(np.argmax(scores))]
    w = ridge_solve(tot_XtX, tot_Xty, a)
    dec = {W: [] for W in WINDOWS}
    for rec, s in evaluate("leave_one_subject", subj, stats[subj], w):
        for W in WINDOWS:
            dec[W].append(window_decisions(rec, s.ya, s.yu, W * FS))
    add("leave_one_subject", subj, dec, a)
    print(f"LOSO S{subj} done (alpha={a})", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(args.out, "linear_accuracy.csv"), index=False)
pd.DataFrame(recon_rows).to_csv(os.path.join(args.out, "linear_recon_r.csv"), index=False)
df = pd.DataFrame(rows)
print(df.groupby(["scheme", "window_s"]).accuracy.agg(["mean", "std"]).unstack(0).round(3))
