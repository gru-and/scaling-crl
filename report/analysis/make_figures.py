"""Produce figures and LaTeX tables for the report from report/data/.

Primary metric: time at goal (`eval/episode_success`, number of steps out of
1000 within 0.5 m of the goal) -- the metric used by Wang et al. (2025).
Final performance of a run = mean over the last 10 evaluation epochs.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, TAB = ROOT / "data", ROOT / "figures", ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

DEPTHS = [4, 8, 16, 32]
PAPER = {4: 19.5, 8: 562, 16: 696, 32: 780}  # Wang et al. 2025, Fig. 5 (humanoid)
METRICS = {
    "eval/episode_success": "Time at goal",
    "eval/episode_success_any": "Success rate (any)",
    "eval/episode_dist": "Distance to goal",
    "eval/avg_episode_length": "Episode length",
}
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.3})


def load():
    m = pd.read_csv(DATA / "runs.csv")
    m = m[m.loss != "hybrid"]  # hybrid (InfoNCE + beta*SIGReg) runs are not part of the report
    h = pd.read_parquet(DATA / "history.parquet")
    h = h.dropna(subset=["eval/episode_success"]).sort_values(["run_id", "training/envsteps"])
    h["epoch"] = h.groupby("run_id").cumcount()

    for col, default in [("sigreg_form", "sum"), ("sigreg_targets", "both")]:
        if col not in m:
            m[col] = default
        m[col] = m[col].fillna(default)

    def variant(r):
        """Short name of the SIGReg code variant, including the newer options."""
        v = {"A_initial": "A", "B_projector": "B (proj.)", "C_current": "C"}.get(r.impl, r.impl)
        if r.sigreg_form == "lejepa":
            v += ", LeJEPA form"
        if r.sigreg_targets == "sa":
            v += ", $\\phi$ only"
        if r.num_envs != 512:
            v += f", {r.num_envs:g} envs"
        return v

    m["variant"] = m.apply(variant, axis=1)

    def label(r):
        if r.loss == "contrastive":
            return "InfoNCE+proj." if r.group == "baseline_proj" else "InfoNCE (baseline)"
        if r.loss == "hybrid":
            return f"Hybrid ($\\beta$={r.sigreg_beta:g})"
        if r.variant == "C" and r.sigreg_lambda == 0.02:
            return "SIGReg"
        return f"SIGReg-{r.variant} ($\\lambda$={r.sigreg_lambda:g})"

    m["label"] = m.apply(label, axis=1)
    final = h.groupby("run_id").tail(10).groupby("run_id")[list(METRICS) + ["training/sps"]].mean()
    m = m.merge(final, left_on="run_id", right_index=True)
    return m, h.merge(m[["run_id", "label", "depth"]], on="run_id")


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


COLORS = {"InfoNCE (baseline)": "C0", "SIGReg": "C3"}


def color(label):
    if "0.1)" in label:
        return "C7"
    if "0.5)" in label:
        return "C4"
    if "LeJEPA form" in label:
        return "C1"
    return COLORS.get(label, "C2" if label.startswith("Hybrid") else "C1")


def curves(h, labels, metric, fname, ylabel):
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.4), sharey=True)
    for ax, d in zip(axes, DEPTHS):
        for lab in labels:
            sub = h[(h.label == lab) & (h.depth == d)]
            if sub.empty:
                continue
            g = sub.groupby("epoch")
            x = g["training/envsteps"].mean() / 1e6
            mu = g[metric].mean()
            ci = g[metric].agg(ci95)
            ax.plot(x, mu, color=color(lab), label=lab, lw=1.2)
            ax.fill_between(x, np.maximum(mu - ci, 0), mu + ci, color=color(lab), alpha=0.2)
        ax.set_title(f"Depth {d}")
        ax.set_xlabel("Env steps (M)")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / fname)
    plt.close(fig)


def scaling_plot(m, labels, fname):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
    for ax, metric in zip(axes, ["eval/episode_success", "eval/episode_success_any",
                                 "eval/avg_episode_length"]):
        for lab in labels:
            sub = m[m.label == lab]
            if sub.empty:
                continue
            g = sub.groupby("depth")[metric]
            mu, ci = g.mean(), g.agg(ci95).fillna(0)
            ax.errorbar(mu.index, mu, yerr=[np.minimum(ci, mu), ci], marker="o", ms=3,
                        capsize=2, color=color(lab), label=lab, ls="" if len(mu) == 1 else "-")
        if metric == "eval/episode_success":
            ax.plot(list(PAPER), list(PAPER.values()), "k--", marker="x", lw=0.8,
                    label="Wang et al. (2025)")
        if metric == "eval/episode_success_any":
            ax.set_ylim(0, 1.05)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DEPTHS, [str(d) for d in DEPTHS])
        ax.set_xlabel("Network depth")
        ax.set_title(METRICS[metric])
    axes[0].legend(fontsize=7)
    fig.savefig(FIG / fname)
    plt.close(fig)


def main_table(m):
    rows = []
    base = m[m.label == "InfoNCE (baseline)"]
    sig = m[m.label == "SIGReg"]
    for d in DEPTHS:
        b = base[base.depth == d]
        s = sig[sig.depth == d]
        r = {"Depth": d, "Paper": PAPER[d]}
        for name, df in [("InfoNCE", b), ("SIGReg", s)]:
            for met, short in [("eval/episode_success", "TaG"),
                               ("eval/episode_success_any", "Succ"),
                               ("eval/avg_episode_length", "Len")]:
                r[f"{name} {short}"] = f"{df[met].mean():.1f} $\\pm$ {ci95(df[met]):.1f}" \
                    if short != "Succ" else f"{df[met].mean():.2f} $\\pm$ {ci95(df[met]):.2f}"
        t = stats.ttest_ind(b["eval/episode_success"], s["eval/episode_success"], equal_var=False)
        u = stats.mannwhitneyu(b["eval/episode_success"], s["eval/episode_success"])
        r["Welch p"] = f"{t.pvalue:.1e}"
        r["MWU p"] = f"{u.pvalue:.1e}"
        r["n"] = f"{len(b)}/{len(s)}"
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "main_results.csv", index=False)
    return df


def lambda_table(m):
    s = m[(m.loss == "sigreg")]
    g = s.groupby(["variant", "sigreg_lambda", "depth"])["eval/episode_success"]
    t = (g.mean().round(1).astype(str) + " (" + g.size().astype(str) + ")").unstack("depth").fillna("--")
    t.to_csv(TAB / "lambda_ablation.csv")
    return t


def lambda_plot(m):
    s = m[(m.loss == "sigreg")]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for ax, metric in zip(axes, ["eval/episode_success", "eval/episode_success_any"]):
        for (name, lam), sub in s.groupby(["variant", "sigreg_lambda"]):
            g = sub.groupby("depth")[metric]
            ax.errorbar(g.mean().index, g.mean(), yerr=g.agg(ci95), marker="o", ms=3, capsize=2,
                        label=f"{name}, $\\lambda$={lam:g}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(DEPTHS, [str(d) for d in DEPTHS])
        ax.set_xlabel("Network depth")
        ax.set_title(METRICS[metric])
    axes[0].legend(fontsize=6.5)
    fig.savefig(FIG / "lambda_ablation.pdf")
    plt.close(fig)


def sps_table(m):
    g = m.groupby(["loss", "depth"])
    t = pd.DataFrame({"runtime_h": (g.runtime_s.mean() / 3600).round(2),
                      "sps": g["training/sps"].mean().round(0)}).unstack("loss")
    t.to_csv(TAB / "runtime.csv")
    return t


def losses_plot(h):
    sub = h[h.label == "SIGReg"]
    if "training/inv_loss" not in sub or sub["training/inv_loss"].isna().all():
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.4))
    for d in DEPTHS:
        g = sub[sub.depth == d].groupby("epoch")
        x = g["training/envsteps"].mean() / 1e6
        axes[0].plot(x, g["training/inv_loss"].mean(), label=f"depth {d}")
        axes[1].plot(x, g["training/sigreg_loss"].mean(), label=f"depth {d}")
    axes[0].set_title("Invariance (MSE) term")
    axes[1].set_title("SIGReg term")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Env steps (M)")
    axes[0].legend(fontsize=7)
    fig.savefig(FIG / "sigreg_loss_terms.pdf")
    plt.close(fig)


def write_tex_tables(m):
    base, sig = m[m.label == "InfoNCE (baseline)"], m[m.label == "SIGReg"]
    lines = []
    for d in DEPTHS:
        b, s = base[base.depth == d], sig[sig.depth == d]
        cells = [str(d), f"{PAPER[d]:g}"]
        for met, fmt in [("eval/episode_success", "{:.1f}"), ("eval/episode_success_any", "{:.2f}"),
                         ("eval/avg_episode_length", "{:.0f}")]:
            for df in (b, s):
                cells.append(f"{fmt.format(df[met].mean())}{{\\scriptsize$\\pm${fmt.format(ci95(df[met]))}}}")
        p = stats.mannwhitneyu(b["eval/episode_success"], s["eval/episode_success"]).pvalue
        cells.append(f"{p:.0e}".replace("e-0", "e-"))
        lines.append(" & ".join(cells) + r" \\")
    (TAB / "main_results.tex").write_text("\n".join(lines) + "\n")

    s = m[m.loss == "sigreg"]
    rows = []
    for (name, lam), sub in s.groupby(["variant", "sigreg_lambda"]):
        cells = [name, f"{lam:g}"]
        for d in DEPTHS:
            x = sub[sub.depth == d]
            cells.append("--" if x.empty else
                         f"{x['eval/episode_success'].mean():.1f} / {x['eval/episode_success_any'].mean():.2f} ({len(x)})")
        rows.append(" & ".join(cells) + r" \\")
    (TAB / "lambda_ablation.tex").write_text("\n".join(rows) + "\n")

    g = m.groupby(["loss", "depth"])
    rows = []
    for d in DEPTHS:
        cells = [str(d)]
        for loss in ["contrastive", "sigreg"]:
            if (loss, d) in g.groups:
                x = g.get_group((loss, d))
                cells += [f"{x.runtime_s.mean() / 3600:.2f}", f"{x['training/sps'].mean() / 1000:.1f}k"]
            else:
                cells += ["--", "--"]
        rows.append(" & ".join(cells) + r" \\")
    (TAB / "runtime.tex").write_text("\n".join(rows) + "\n")

    hyb = m[m.loss == "hybrid"]
    rows = []
    for lab, sub in [("InfoNCE", base), ("SIGReg", sig)] + [
            (f"Hybrid $\\beta={b:g}$", x) for b, x in hyb.groupby("sigreg_beta")]:
        cells = [lab]
        for d in DEPTHS:
            x = sub[sub.depth == d]
            cells.append("--" if x.empty else
                         f"{x['eval/episode_success'].mean():.1f} / {x['eval/episode_success_any'].mean():.2f} ({len(x)})")
        rows.append(" & ".join(cells) + r" \\")
    if not hyb.empty:
        (TAB / "hybrid_results.tex").write_text("\n".join(rows) + "\n")
        (TAB / "hybrid_summary.tex").write_text(hybrid_summary(base, hyb) + "\n")
        (TAB / "hybrid_brief.tex").write_text(hybrid_brief(base, hyb) + "\n")


def seeds_table(m):
    """Final time at goal per InfoNCE seed; both trainings of a seed separated by a slash."""
    base = m[m.label == "InfoNCE (baseline)"]
    rows = []
    for d in DEPTHS:
        cells = [str(d)]
        for s in [1000, 2000, 3000, 4000, 5000]:
            x = base[(base.depth == d) & (base.seed == s)].sort_values("created_at")
            cells.append(" / ".join(f"{v:.0f}" for v in x["eval/episode_success"]) or "--")
        rows.append(" & ".join(cells) + r" \\")
    (TAB / "seeds.tex").write_text("\n".join(rows) + "\n")


def hybrid_brief(base, hyb):
    """One factual sentence on the hybrid result for abstract and conclusion."""
    b = hyb.groupby("sigreg_beta").size().idxmax()
    x = hyb[hyb.sigreg_beta == b]
    depths = [d for d in DEPTHS if (x.depth == d).any()]
    hm = [x[x.depth == d]["eval/episode_success"].mean() for d in depths]
    bm = [base[base.depth == d]["eval/episode_success"].mean() for d in depths]
    better = sum(h >= v for h, v in zip(hm, bm))
    complete = all((x.depth == d).sum() >= 3 for d in DEPTHS)
    verdict = ("matches or exceeds" if better == len(depths) else
               "falls below" if better == 0 else f"matches or exceeds, at {better} of {len(depths)} depths,")
    s = (f"Adding SIGReg as a regulariser to InfoNCE (hybrid objective, $\\beta={b:g}$) {verdict} the InfoNCE baseline"
         f" ({' / '.join(f'{h:.0f}' for h in hm)} vs.\\ {' / '.join(f'{v:.0f}' for v in bm)} steps at goal"
         f" at depth{'s' if len(depths) > 1 else ''} {', '.join(map(str, depths))})")
    return s + (", but this result is preliminary." if not complete else ".")


def hybrid_summary(base, hyb):
    """Auto-generated, purely factual paragraph for the hybrid section (no interpretation)."""
    complete = all((hyb.depth == d).sum() >= 3 for d in DEPTHS)
    tag = "" if complete else (r"\emph{Preliminary: the hybrid sweep was not complete when this report was compiled; "
                                r"only finished runs are included.} ")
    parts = []
    for b, x in hyb.groupby("sigreg_beta"):
        for d in DEPTHS:
            h, bs = x[x.depth == d], base[base.depth == d]
            if h.empty or bs.empty:
                continue
            hm, bm = h["eval/episode_success"].mean(), bs["eval/episode_success"].mean()
            parts.append(f"at depth {d} the hybrid objective with $\\beta={b:g}$ reaches a time at goal of {hm:.1f} "
                         f"({len(h)} run{'s' if len(h) > 1 else ''}) compared with {bm:.1f} for InfoNCE "
                         f"({hm / bm:.2f}$\\times$)")
    return (tag + "Using the final performance (mean over the last 10 evaluations), " + "; ".join(parts) + "."
            + ("" if complete else
               r" With fewer than three runs per configuration and the large seed-to-seed variance of the baseline "
               r"at depths 8 and 16 (\cref{tab:seeds}), these numbers are not yet conclusive."))


if __name__ == "__main__":
    m, h = load()
    main_labels = ["InfoNCE (baseline)", "SIGReg"] + sorted(l for l in m.label.unique() if l.startswith("Hybrid"))
    sweep_labels = [l for l in main_labels if "0.1)" not in l and "0.5)" not in l]
    curves(h, sweep_labels, "eval/episode_success", "curves_time_at_goal.pdf", "Time at goal")
    curves(h, sweep_labels, "eval/episode_success_any", "curves_success_any.pdf", "Success rate")
    curves(h, sweep_labels, "eval/avg_episode_length", "curves_episode_length.pdf", "Episode length")
    best = "SIGReg-C, LeJEPA form ($\\lambda$=0.05)"
    scaling_plot(m, main_labels + [best], "depth_scaling.pdf")
    lambda_plot(m)
    losses_plot(h)
    pd.set_option("display.width", 250)
    print(main_table(m).to_string())
    print(lambda_table(m).to_string())
    print(sps_table(m).to_string())
    write_tex_tables(m)
    seeds_table(m)
    if any(m.loss == "hybrid"):
        hyb = m[m.loss == "hybrid"].groupby(["sigreg_beta", "depth"])[list(METRICS)].agg(["mean", ci95, "size"])
        hyb.to_csv(TAB / "hybrid_results.csv")
        print(hyb.round(2).to_string())
