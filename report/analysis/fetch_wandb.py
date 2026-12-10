"""Download configs and histories of the relevant runs from wandb into report/data/.

Groups:
  baseline     - contrastive runs with explicit `loss` key (May 2026)
  baseline_rerun - contrastive runs from 16-18 May 2026, same code path and
                 settings, logged before the `loss` key existed
  baseline_proj  - contrastive runs with the projector head (June 2026)
  sigreg_main  - SIGReg runs with the current implementation (July 2026)
  sigreg_june  - SIGReg lambda sweep with the older implementation (May/June 2026)
  hybrid       - InfoNCE + beta*SIGReg runs (if present)
"""
import os
from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "report" / "data"
ENTITY_PROJECT = "k00627350-johannes-kepler-universit-t-linz/rl_with_lejepa"

HIST_KEYS = [
    "eval/episode_success_any", "eval/episode_success", "eval/episode_reward",
    "eval/episode_dist", "eval/avg_episode_length",
    "training/envsteps", "training/walltime", "training/sps",
    "training/critic_loss", "training/actor_loss", "training/inv_loss",
    "training/sigreg_loss", "training/logsumexp", "training/sample_entropy",
]


def impl_of(cfg):
    """Identify the SIGReg code variant from the logged config keys."""
    if "use_projector" in cfg:
        return "B_projector"
    if "sigreg_knots" in cfg:
        return "C_current"
    if "sigreg_t_max" in cfg:
        return "A_initial"
    return "unknown"


def group_of(run):
    loss = run.config.get("loss")
    month = run.created_at[:7]
    if loss is None:
        day = run.created_at[:10]
        if "2026-05-16" <= day <= "2026-05-18" and run.config.get("num_envs") == 512:
            return "baseline_rerun"
        return None
    if loss == "contrastive":
        if run.config.get("use_projector"):
            return "baseline_proj"
        return "baseline" if month == "2026-05" else None
    if loss == "sigreg":
        return "sigreg_main" if month >= "2026-07" else "sigreg_june"
    if loss == "hybrid":
        return "hybrid"
    return None


def main():
    if "WANDB_API_KEY" not in os.environ and (ROOT / "wandb.key").exists():
        key = (ROOT / "wandb.key").read_text().strip().split("=")[-1]
        os.environ["WANDB_API_KEY"] = key
    api = wandb.Api(timeout=120)
    DATA.mkdir(parents=True, exist_ok=True)

    meta, hists = [], []
    for run in api.runs(ENTITY_PROJECT):
        if run.state != "finished":
            continue
        group = group_of(run)
        if group is None:
            continue
        cfg = run.config
        meta.append(dict(
            run_id=run.id, name=run.name, group=group, created_at=run.created_at,
            loss=cfg.get("loss") or "contrastive", depth=cfg.get("critic_depth"),
            actor_depth=cfg.get("actor_depth"), seed=cfg.get("seed"),
            sigreg_lambda=cfg.get("sigreg_lambda"), sigreg_beta=cfg.get("sigreg_beta"),
            impl=impl_of(cfg), sigreg_form=cfg.get("sigreg_form", "sum"),
            sigreg_targets=cfg.get("sigreg_targets", "both"), sigreg_num_slices=cfg.get("sigreg_num_slices"),
            sigreg_t_max=cfg.get("sigreg_t_max"), sigreg_num_points=cfg.get("sigreg_num_points"),
            sigreg_knots=cfg.get("sigreg_knots"), use_projector=cfg.get("use_projector"),
            projector_dim=cfg.get("projector_dim"),
            total_env_steps=cfg.get("total_env_steps"), num_envs=cfg.get("num_envs"),
            batch_size=cfg.get("batch_size"), env_id=cfg.get("env_id"),
            runtime_s=run.summary.get("_runtime"),
        ))
        h = run.history(keys=HIST_KEYS, samples=10000, pandas=True)
        if h.empty:
            h = pd.DataFrame(list(run.scan_history()))
        h["run_id"] = run.id
        hists.append(h)
        print(f"{group:12s} d={cfg.get('critic_depth')} s={cfg.get('seed')} "
              f"lam={cfg.get('sigreg_lambda')} rows={len(h)}", flush=True)

    pd.DataFrame(meta).to_csv(DATA / "runs.csv", index=False)
    pd.concat(hists, ignore_index=True).to_parquet(DATA / "history.parquet")
    print(f"saved {len(meta)} runs")


if __name__ == "__main__":
    main()
