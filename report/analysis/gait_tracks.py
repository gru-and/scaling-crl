"""Progress tracks of the final depth-32 policies (Figure 2 of the report).

Reads report/data/gait.csv (from gait_analysis.py) and draws one horizontal
line per stored rollout: how far the torso got along the start-target line
before the agent fell, as a fraction of the start distance (1 = target).
Rollouts are grouped by outcome (gait class).

Writes report/figures/gait_tracks.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gait_table import label

ROOT = Path(__file__).resolve().parents[1]
DEPTH = 32
POLICIES = [  # (label in gait.csv, panel title)
    ("InfoNCE", "InfoNCE"),
    ("SIGReg-C, $\\lambda=0.02$", "SIGReg (main, $\\lambda=0.02$)"),
    ("SIGReg-C, LeJEPA form, $\\lambda=0.05$", "SIGReg (LeJEPA form, $\\lambda=0.05$)"),
]
# outcome groups in fixed order, with fixed categorical colours
GROUPS = [
    ("walk+stay", "stood at goal", "#257de0"),
    ("lunge", "lunge", "#f47230"),
    ("fall", "other fall", "#00b894"),
]
GAP = 7  # empty rows between outcome groups

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def load():
    df = pd.read_csv(ROOT / "data" / "gait.csv")
    df["sigreg_form"] = df.sigreg_form.fillna("sum")
    df["sigreg_targets"] = df.sigreg_targets.fillna("both")
    df["label"] = df.apply(label, axis=1)
    df["frac"] = (df.progress_alive / df.start_dist).clip(0, 1)
    return df[df.critic_depth == DEPTH]


def main():
    df = load()
    subsets = [df[df.label == lab] for lab, _ in POLICIES]
    rows = [len(s) + GAP * (len(GROUPS) - 1) for s in subsets]
    fig, axes = plt.subplots(len(POLICIES), 1, sharex=True, figsize=(6.3, 0.9 + 0.02 * sum(rows)),
                             gridspec_kw={"height_ratios": rows})

    for ax, (_, title), sub in zip(axes, POLICIES, subsets):
        y = 0
        for gait, name, colour in GROUPS:
            g = sub[sub.gait == gait].sort_values("frac", ascending=False)
            if len(g):
                ys = range(y, y + len(g))
                ax.hlines(ys, 0, g.frac, color=colour, lw=0.7)
                ax.text(1.03, y + (len(g) - 1) / 2, f"{name}: {len(g)}", va="center", fontsize=7,
                        transform=ax.get_yaxis_transform())
                y += len(g)
            y += GAP
        ax.axvline(1, color="0.3", lw=0.8, ls="--")
        ax.set_ylim(y - GAP, -1)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{title}, depth {DEPTH}: {len(sub)} rollouts from {sub.run.nunique()} runs",
                     fontsize=8, loc="left")

    axes[0].text(1, -1, "target", ha="center", va="bottom", fontsize=7)
    axes[-1].set_xlim(0, 1.0)
    axes[-1].set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[-1].set_xlabel("progress towards the target before falling (fraction of start distance)")
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    out = ROOT / "figures" / "gait_tracks.pdf"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
