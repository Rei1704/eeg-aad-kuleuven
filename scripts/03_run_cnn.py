"""Small CNN (attended ear from 1 s of EEG), pooled over all 16 subjects.

Schemes:
  random_window      all 1 s windows shuffled into 5 folds (leaky: neighbours of a
                     test window from the same trial are in training)
  held_out_trials    5 folds over (subject, trial) groups: whole trials held out
  leave_one_story    4 folds: every trial with the same story part held out
  leave_one_subject  16 folds: one subject held out

For schemes that hold out whole trials, longer decision windows are formed by
averaging the predicted probability over consecutive 1 s windows of a test trial.

Usage: python scripts/03_run_cnn.py --cache cache --out results
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aad.cnn import make_windows, predict_proba, train  # noqa: E402
from aad.data import load_all  # noqa: E402

WINDOWS = [1, 2, 5, 10, 20, 30]

p = argparse.ArgumentParser()
p.add_argument("--cache", required=True)
p.add_argument("--out", required=True)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--schemes", default="random_window,held_out_trials,leave_one_story,leave_one_subject")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_num_threads(os.cpu_count())

X, y, subj, trial, part, idx = make_windows(load_all(args.cache))
print(f"{len(X)} windows of shape {X.shape[1:]}", flush=True)

rng = np.random.default_rng(0)
trial_key = subj * 100 + trial
uniq_trials = np.unique(trial_key)
trial_fold = dict(zip(uniq_trials, rng.permutation(len(uniq_trials)) % 5))

folds = {
    "random_window": rng.permutation(len(X)) % 5,
    "held_out_trials": np.array([trial_fold[k] for k in trial_key]),
    "leave_one_story": part - 1,
    "leave_one_subject": subj - 1,
}

rows, train_rows = [], []
for scheme in args.schemes.split(","):
    fold = folds[scheme]
    prob = np.full(len(X), np.nan)
    for f in np.unique(fold):
        t0 = time.time()
        tr, te = fold != f, fold == f
        model = train(X[tr], y[tr], epochs=args.epochs, seed=int(f))
        prob[te] = predict_proba(model, X[te])
        train_acc = ((predict_proba(model, X[tr]) > 0.5) == y[tr]).mean()
        train_rows.append(dict(scheme=scheme, fold=int(f), train_acc=train_acc,
                               test_acc=((prob[te] > 0.5) == y[te]).mean()))
        print(f"{scheme} fold {f}: train {train_acc:.3f} test "
              f"{train_rows[-1]['test_acc']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    # per subject accuracy for each decision window length
    for s in np.unique(subj):
        for W in (WINDOWS if scheme != "random_window" else [1]):
            correct = []
            for k in np.unique(trial_key[subj == s]):
                m = trial_key == k
                order = np.argsort(idx[m])
                pk, yk = prob[m][order], y[m][order]
                for st in range(0, len(pk) - W + 1, W):
                    correct.append((pk[st:st + W].mean() > 0.5) == yk[0])
            rows.append(dict(scheme=scheme, subject=int(s), window_s=W,
                             accuracy=np.mean(correct), n_windows=len(correct)))

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "cnn_accuracy.csv"), index=False)
    pd.DataFrame(train_rows).to_csv(os.path.join(args.out, "cnn_folds.csv"), index=False)

df = pd.DataFrame(rows)
print(df.groupby(["scheme", "window_s"]).accuracy.agg(["mean", "std"]).unstack(0).round(3))
