"""Summarise report/data/gait.csv (from gait_analysis.py) per objective and depth.

Writes report/tables/gait.tex and report/tables/gait.csv.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["walk+stay", "walk", "stand", "lunge", "fall"]


def label(r):
    loss = r.loss if isinstance(r.loss, str) else "contrastive"
    if loss == "contrastive":
        return "InfoNCE+proj." if r.use_projector == 1 else "InfoNCE"
    if loss == "hybrid":
        return f"Hybrid $\\beta={r.sigreg_beta:g}$"
    v = {"A_initial": "A", "B_projector": "B (proj.)", "C_current": "C"}.get(r.impl, "?")
    if r.sigreg_form == "lejepa":
        v += ", LeJEPA form"
    if r.sigreg_targets == "sa":
        v += ", $\\phi$ only"
    if r.num_envs != 512:
        v += f", {r.num_envs:g} envs"
    return f"SIGReg-{v}, $\\lambda={r.sigreg_lambda:g}$"


def main():
    df = pd.read_csv(ROOT / "data" / "gait.csv")
    df["sigreg_form"] = df.sigreg_form.fillna("sum")
    df["sigreg_targets"] = df.sigreg_targets.fillna("both")
    df["label"] = df.apply(label, axis=1)
    g = df.groupby(["label", "critic_depth"])
    t = pd.DataFrame({
        "runs": g.run.nunique(),
        "fall_step": g.first_fall.median(),
        "progress": g.progress_alive.median(),
        **{c: g.gait.apply(lambda x, c=c: (x == c).mean()) for c in CLASSES},
    }).reset_index()
    t.to_csv(ROOT / "tables" / "gait.csv", index=False)
    order = lambda s: (0 if s.startswith("InfoNCE") else 1 if s.startswith("Hybrid") else 2, s)
    keep = ["InfoNCE", "SIGReg-C, $\\lambda=0.02$",
            "SIGReg-C, LeJEPA form, $\\lambda=0.05$", "SIGReg-B (proj.), $\\lambda=0.1$"]
    rows = []
    for lab in sorted((l for l in t.label.unique() if l in keep), key=order):
        for _, r in t[t.label == lab].sort_values("critic_depth").iterrows():
            name = lab.replace("SIGReg-C, LeJEPA form", "SIGReg, LeJEPA form").replace("SIGReg-C,", "SIGReg (main),")
            rows.append(" & ".join([name, f"{r.critic_depth:g}", f"{r.runs:g}", f"{r.fall_step:.0f}",
                                    f"{r.progress:.1f}"] + [f"{100 * r[c]:.0f}" for c in ["walk+stay", "lunge", "fall"]]) + r" \\")
    (ROOT / "tables" / "gait.tex").write_text("\n".join(rows) + "\n")
    write_depth32_table(df)
    pd.set_option("display.width", 200)
    print(t.round(2).to_string())


def write_depth32_table(df):
    """Outcome table of the depth-32 policies for the results section (tables/gait_d32.tex)."""
    policies = [("InfoNCE", "InfoNCE"),
                ("SIGReg-C, $\\lambda=0.02$", "SIGReg, main ($\\lambda=0.02$)"),
                ("SIGReg-C, LeJEPA form, $\\lambda=0.05$", "SIGReg, LeJEPA form ($\\lambda=0.05$)")]
    d = df[df.critic_depth == 32]
    frac = (d.progress_alive / d.start_dist).clip(0, 1)
    rows = []
    for lab, name in policies:
        x, f = d[d.label == lab], frac[d.label == lab]
        share = [f"{100 * (x.gait == c).mean():.0f}\\%" for c in ["walk+stay", "lunge", "fall"]]
        rows.append(" & ".join([name, f"{len(x)} ({x.run.nunique()})"] + share + [
            f"{x.first_fall.median():.0f}",
            f"{f.median():.2f} ({f.quantile(0.25):.2f}--{f.quantile(0.75):.2f})"]) + r" \\")
    (ROOT / "tables" / "gait_d32.tex").write_text("\n".join(rows) + "\n", newline="\n")


if __name__ == "__main__":
    main()
