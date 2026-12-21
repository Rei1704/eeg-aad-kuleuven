"""Make the summary table and figures from the results CSVs.

Usage: python scripts/04_figures.py --results results
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--results", required=True)
args = p.parse_args()
R = args.results

LABELS = {
    "random_window": "Random windows (leaky)",
    "leave_one_trial": "Leave one trial out",
    "held_out_trials": "Held out trials",
    "leave_one_story": "Leave one story out",
    "leave_one_subject": "Leave one subject out",
}
COLORS = {
    "random_window": "#d1495b",
    "leave_one_trial": "#edae49",
    "leave_one_trial_leaky_tuning": "#b08d57",
    "held_out_trials": "#edae49",
    "leave_one_story": "#00798c",
    "leave_one_subject": "#30638e",
}


def summarise(df):
    g = df.groupby(["scheme", "window_s"]).accuracy
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n_subjects": g.size()}).reset_index()


def chance_threshold(n_windows, alpha=0.05):
    """Smallest accuracy that is above chance for n binary decisions (one sided binomial)."""
    return (binom.ppf(1 - alpha, n_windows, 0.5) + 1) / n_windows


lines = []
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, name, title in [(axes[0], "linear", "Linear backward model (stimulus reconstruction)"),
                        (axes[1], "cnn", "Small CNN (attended ear from EEG only)")]:
    path = os.path.join(R, f"{name}_accuracy.csv")
    if not os.path.exists(path):
        ax.set_title(title + "\n(not run yet)")
        continue
    df = pd.read_csv(path)
    s = summarise(df)
    s.to_csv(os.path.join(R, f"{name}_summary.csv"), index=False)
    lines.append(f"\n## {title}\n")
    lines.append("Mean accuracy over 16 subjects (SD across subjects), by decision window length.\n")
    piv = s.assign(cell=s["mean"].map("{:.1%}".format) + " (" + s["sd"].map("{:.1%}".format) + ")") \
           .pivot(index="window_s", columns="scheme", values="cell")
    piv = piv[[c for c in LABELS if c in piv.columns]].rename(columns=LABELS).fillna("")
    lines.append(piv.to_markdown())
    for scheme in [c for c in LABELS if c in s.scheme.unique()]:
        d = s[s.scheme == scheme]
        if len(d) == 1:
            ax.errorbar(d.window_s, d["mean"], yerr=d.sd, fmt="o", ms=8, capsize=4,
                        color=COLORS[scheme], label=LABELS[scheme])
        else:
            ax.plot(d.window_s, d["mean"], marker="o", color=COLORS[scheme], label=LABELS[scheme])
            ax.fill_between(d.window_s, d["mean"] - d.sd, d["mean"] + d.sd,
                            color=COLORS[scheme], alpha=0.12, lw=0)
    ax.axhline(0.5, color="grey", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 30])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "30"])
    ax.set_xlabel("Decision window (s)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Accuracy (mean over 16 subjects, band = ± SD)")
axes[0].set_ylim(0.25, 1.0)
fig.tight_layout()
fig.savefig(os.path.join(R, "accuracy_vs_window.png"), dpi=150)

# per subject chance level note for the strictest linear scheme
lin = os.path.join(R, "linear_accuracy.csv")
if os.path.exists(lin):
    df = pd.read_csv(lin)
    d = df[df.scheme == "leave_one_story"]
    sig = d.apply(lambda r: r.accuracy >= chance_threshold(int(r.n_windows)), axis=1)
    lines.append("\nSubjects above chance (p < 0.05, binomial) with the linear model, leave one story out:\n")
    for W, g in d.assign(sig=sig).groupby("window_s"):
        lines.append(f"* {W} s windows: {g.sig.sum()} of {len(g)}")

with open(os.path.join(R, "summary_tables.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
