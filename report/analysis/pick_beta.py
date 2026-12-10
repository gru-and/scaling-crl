"""Pick the hybrid beta with the best final time-at-goal from the pilot runs."""
import os
from pathlib import Path

import numpy as np
import wandb

ROOT = Path(__file__).resolve().parents[2]
if "WANDB_API_KEY" not in os.environ:
    os.environ["WANDB_API_KEY"] = (ROOT / "wandb.key").read_text().strip().split("=")[-1]

api = wandb.Api(timeout=120)
scores = {}
for run in api.runs("k00627350-johannes-kepler-universit-t-linz/rl_with_lejepa",
                    filters={"config.loss": "hybrid", "config.critic_depth": 8}):
    if run.state != "finished":
        continue
    h = run.history(keys=["eval/episode_success"], samples=1000, pandas=True)
    scores.setdefault(run.config["sigreg_beta"], []).append(h["eval/episode_success"].tail(10).mean())

means = {b: float(np.mean(v)) for b, v in scores.items()}
print(f"pilot scores: {means}", file=os.sys.stderr)
print(max(means, key=means.get) if means else 0.01)
