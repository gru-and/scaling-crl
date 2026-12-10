"""Figures and LaTeX table for the critic representation analysis (reads report/data/repr_*.csv)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, TAB = ROOT / "data", ROOT / "figures", ROOT / "tables"
COL = {"InfoNCE": "C0", "SIGReg": "C3"}
DEPTHS = [4, 8, 16, 32]
METRICS = [
    ("retrieval_acc_walk", r"Retrieval acc. $\uparrow$ (walk)"),
    ("pos_neg_ratio_walk", r"$d_+/\bar d_-$ $\downarrow$ (walk)"),
    ("rho_space_walk", r"$\rho_{\mathrm{space}}$ $\uparrow$ (walk)"),
    ("rho_space_fall", r"$\rho_{\mathrm{space}}$ $\uparrow$ (fall)"),
    ("rho_dt_walk", r"$\rho_{\Delta t}$ $\uparrow$ (walk)"),
    ("erank_phi", r"Eff. rank $\phi$"),
    ("erank_psi", r"Eff. rank $\psi$"),
    ("sigreg_stat", r"SIGReg statistic $\downarrow$"),
]


def metric_grid(df):
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
    for ax, (k, title) in zip(axes.flat, METRICS):
        for g, sub in df.groupby("group"):
            s = sub.groupby("depth")[k].agg(["mean", "std"]).reindex(DEPTHS)
            ax.errorbar(range(4), s["mean"], yerr=s["std"], marker="o", capsize=3, color=COL[g], label=g)
        ax.set_xticks(range(4), DEPTHS)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3)
        if k.startswith("rho"):
            ax.axhline(0, color="k", lw=.6)
    for ax in axes[1]:
        ax.set_xlabel("Network depth")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "repr_metrics.pdf")


def spectra(sp):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    cols = [c for c in sp.columns if c.startswith("sv")]
    for ax, d in zip(axes, [4, 32]):
        for g, sub in sp[sp.depth == d].groupby("group"):
            v = sub[cols].to_numpy()
            ax.semilogy(np.arange(1, len(cols) + 1), v.mean(0), color=COL[g], label=g)
            ax.fill_between(np.arange(1, len(cols) + 1), v.min(0), v.max(0), color=COL[g], alpha=.2)
        ax.set_title(f"Depth {d}")
        ax.set_xlabel("Singular value index")
        ax.grid(alpha=.3)
    axes[0].set_ylabel(r"Normalised singular value of $\phi$")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "repr_spectra.pdf")


def evolution(ev):
    keys = ["retrieval_acc_walk", "rho_space_walk", "erank_phi", "sigreg_stat"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    ev = ev.sort_values("step")
    for ax, k in zip(axes, keys):
        for (g, run), sub in ev.groupby(["group", "run"]):
            ax.plot(sub.step / 1e6, sub[k], marker=".", color=COL[g], alpha=.8,
                    label=g if run == ev[ev.group == g].run.min() else None)
        ax.set_title(dict(METRICS)[k], fontsize=10)
        ax.set_xlabel("Env steps (M)")
        ax.grid(alpha=.3)
        if k.startswith("rho"):
            ax.axhline(0, color="k", lw=.6)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "repr_evolution.pdf")


def table(df):
    keys = ["retrieval_acc_walk", "pos_neg_ratio_walk", "rho_space_walk", "rho_space_fall",
            "rho_dt_walk", "erank_phi", "erank_psi", "sigreg_stat"]
    fmt = {"erank_phi": "{:.1f}", "erank_psi": "{:.1f}", "sigreg_stat": "{:.1f}"}
    rows = []
    for d in DEPTHS:
        for g in ["InfoNCE", "SIGReg"]:
            sub = df[(df.depth == d) & (df.group == g)]
            cells = [str(d) if g == "InfoNCE" else "", g]
            for k in keys:
                cells.append(fmt.get(k, "{:.2f}").format(sub[k].mean()))
            rows.append(" & ".join(cells) + r" \\")
        if d != DEPTHS[-1]:
            rows.append(r"\midrule")
    (TAB / "repr_results.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    df = pd.read_csv(DATA / "repr_final.csv")
    metric_grid(df)
    spectra(pd.read_csv(DATA / "repr_spectra.csv"))
    if (DATA / "repr_evolution.csv").exists():
        evolution(pd.read_csv(DATA / "repr_evolution.csv"))
    table(df)
    print(df.groupby(["group", "depth"])[[k for k, _ in METRICS]].agg("mean").round(3).to_string())
