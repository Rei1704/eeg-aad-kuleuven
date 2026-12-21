"""Preprocess all 16 subjects and cache them as .npz files.

Usage: python scripts/01_preprocess.py --raw data/kul --stim data/stim/stimuli --out cache
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aad.data import EnvelopeCache, preprocess_subject, save_subject  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--raw", required=True, help="folder with S1.mat ... S16.mat")
p.add_argument("--stim", required=True, help="folder with the *_dry.wav stimuli")
p.add_argument("--out", required=True)
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
envs = EnvelopeCache(args.stim)
for s in range(1, 17):
    out = os.path.join(args.out, f"S{s}.npz")
    if os.path.exists(out):
        continue
    trials = preprocess_subject(os.path.join(args.raw, f"S{s}.mat"), envs, s)
    save_subject(trials, out)
    print(f"S{s}: {len(trials)} trials, "
          f"{sum(len(t.env_att) for t in trials) / 32 / 60:.1f} min", flush=True)
