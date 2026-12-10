"""Summarise the April 2026 runs on the old CUDA 11 stack (256 envs, batch 512).

In that code version `use_sigreg=True` meant InfoNCE + 1.0 * mean(SIGReg(phi), SIGReg(psi)),
i.e. a hybrid objective (beta = 0.5 in the notation of the report), not pure SIGReg.
Writes report/data/old_stack_raw.csv and report/tables/old_stack.tex.
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "old_stack_raw.csv"
ENTITY_PROJECT = "k00627350-johannes-kepler-universit-t-linz/rl_with_lejepa"
KEYS = ["eval/episode_success", "eval/episode_success_any", "eval/avg_episode_length"]


def fetch():
    import wandb
    if "WANDB_API_KEY" not in os.environ and (ROOT.parent / "wandb.key").exists():
        os.environ["WANDB_API_KEY"] = (ROOT.parent / "wandb.key").read_text().strip().split("=")[-1]
    api = wandb.Api(timeout=120)
    rows = []
    for r in api.runs(ENTITY_PROJECT, filters={"created_at": {"$gte": "2026-04-15", "$lt": "2026-05-01"}}):
        h = r.history(keys=KEYS, samples=1000)
        if h.empty:
            continue
        t = h.tail(10).mean(numeric_only=True)
        c = r.config
        rows.append(dict(id=r.id, state=r.state, created=r.created_at[:10], sig=c.get("use_sigreg"),
                         d=c.get("critic_depth"), seed=c.get("seed"), envs=c.get("num_envs"),
                         bs=c.get("batch_size"), n=len(h), tag=t[KEYS[0]], succ=t[KEYS[1]], len=t[KEYS[2]]))
    pd.DataFrame(rows).to_csv(RAW, index=False)


def main():
    if not RAW.exists():
        fetch()
    df = pd.read_csv(RAW)
    df = df[(df.state == "finished") & (df.envs == 256) & (df.bs == 512) & (df.n == 100)]
    df["objective"] = df.sig.map(lambda s: "InfoNCE + SIGReg" if str(s) == "True" else "InfoNCE")
    lines = []
    for obj in ["InfoNCE", "InfoNCE + SIGReg"]:
        cells = [obj]
        for d in [4, 8, 16, 32]:
            x = df[(df.objective == obj) & (df.d == d)]
            cells.append("--" if x.empty else f"{x.tag.mean():.1f} / {x.succ.mean():.2f} ({len(x)})")
        lines.append(" & ".join(cells) + r" \\")
    (ROOT / "tables" / "old_stack.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
