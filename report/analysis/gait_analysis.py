"""Gait analysis of the rendered final policies (runs/*/vis.html).

Each vis.html holds 10 rollouts of 1000 steps of the deterministic final
policy. The render loop ignores termination, so a rollout continues after the
humanoid falls. From the link positions we measure, per rollout, how long the
torso stays upright, whether the agent walks towards the target, and whether
it reaches the target while upright (as opposed to lunging at it).

Usage: gait_analysis.py [run_dir ...]   (default: all runs/*/vis.html)
Writes report/data/gait.csv (one row per rollout).
"""
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "data" / "gait.csv"
STEPS = 1000
UPRIGHT_Z = 1.0          # healthy_z_range lower bound of the humanoid env
TARGET_Z = 1.25
ARG_KEYS = ["loss", "critic_depth", "seed", "sigreg_lambda", "sigreg_beta", "sigreg_form",
            "sigreg_targets", "num_envs", "use_projector"]


class _Lenient(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "Args":
            return SimpleNamespace
        return super().find_class(module, name)


def load_args(run):
    with (run / "args.pkl").open("rb") as f:
        a = _Lenient(f).load()
    a = a if isinstance(a, dict) else a.__dict__
    out = {k: a.get(k) for k in ARG_KEYS}
    # same code-variant detection as fetch_wandb.impl_of
    out["impl"] = ("B_projector" if "use_projector" in a else "C_current" if "sigreg_knots" in a
                   else "A_initial" if "sigreg_t_max" in a else "unknown")
    return out


def load_positions(run):
    s = (run / "vis.html").read_text()
    i = s.index("var system = ") + len("var system = ")
    j = s.index("};\n", i) + 1
    sysd = json.loads(s[i:j])
    pos = np.asarray(sysd["states"]["x"]["pos"], dtype=np.float32)   # (T, links, 3)
    return sysd["link_names"], pos


def rollout_metrics(pos, names):
    torso = pos[:, names.index("torso")]
    target = pos[:, names.index("target")].copy()
    target[:, 2] = TARGET_Z
    z = torso[:, 2]
    d3 = np.linalg.norm(torso - target, axis=1)
    dxy = np.linalg.norm(torso[:, :2] - target[:, :2], axis=1)
    below = np.flatnonzero(z < UPRIGHT_Z)
    fall = int(below[0]) if below.size else STEPS
    alive = slice(0, fall)
    step_xy = np.linalg.norm(np.diff(torso[:, :2], axis=0), axis=1)
    at_goal = d3 < 0.5
    first_goal = int(np.argmax(at_goal)) if at_goal.any() else -1
    return dict(
        first_fall=fall,
        upright_frac=float((z >= UPRIGHT_Z).mean()),
        max_z=float(z.max()),
        start_dist=float(dxy[0]),
        min_dist_alive=float(dxy[alive].min()) if fall else float(dxy[0]),
        progress_alive=float(dxy[0] - dxy[alive].min()) if fall else 0.0,
        path_alive=float(step_xy[:max(fall - 1, 0)].sum()),
        tag_alive=int(at_goal[alive].sum()),            # what the eval metric counts
        tag_total=int(at_goal.sum()),
        reached=bool(at_goal[alive].any()),
        # reached the goal and fell within 10 steps: a lunge, not walking
        lunge=bool(first_goal >= 0 and first_goal < fall and fall - first_goal <= 10),
        stand_at_goal=int((at_goal & (z >= UPRIGHT_Z))[alive].sum()) >= 50,
    )


def classify(m):
    if m["stand_at_goal"]:
        return "walk+stay"
    if m["first_fall"] >= 300 and m["path_alive"] > 2.0:
        return "walk"
    if m["first_fall"] >= 300:
        return "stand"
    if m["lunge"]:
        return "lunge"
    return "fall"


def main(runs):
    rows = []
    for run in runs:
        try:
            names, pos = load_positions(run)
        except (OSError, ValueError, KeyError) as e:
            print(f"skip {run.name}: {e}", file=sys.stderr)
            continue
        args = load_args(run)
        for r in range(pos.shape[0] // STEPS):
            m = rollout_metrics(pos[r * STEPS:(r + 1) * STEPS], names)
            m["gait"] = classify(m)
            rows.append(dict(run=run.name, rollout=r, **args, **m))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"wrote {len(df)} rollouts of {df.run.nunique()} runs to {OUT}")
    return df


if __name__ == "__main__":
    dirs = [Path(p) for p in sys.argv[1:]] or sorted(p.parent for p in (ROOT / "runs").glob("*/vis.html"))
    main(dirs)
