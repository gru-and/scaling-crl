"""Stick-figure chronophotographs of rendered rollouts (runs/*/vis.html).

Usage: gait_strip.py out.png label=run_dir[:rollout[:last_step]] [...]
Each panel shows one rollout in the vertical plane through start and target.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gait_analysis import STEPS, TARGET_Z, load_positions  # noqa: E402

BONES = [("torso", "lwaist"), ("lwaist", "pelvis"),
         ("pelvis", "right_thigh"), ("right_thigh", "right_shin"), ("right_shin", "right_foot"),
         ("pelvis", "left_thigh"), ("left_thigh", "left_shin"), ("left_shin", "left_foot"),
         ("torso", "right_upper_arm"), ("right_upper_arm", "right_lower_arm"), ("right_lower_arm", "right_hand"),
         ("torso", "left_upper_arm"), ("left_upper_arm", "left_lower_arm"), ("left_lower_arm", "left_hand"),
         ("torso", "head")]
# end points in the parent's body frame (MuJoCo humanoid geometry)
TIPS = {"right_foot": ("right_shin", (0, 0, -0.45)), "left_foot": ("left_shin", (0, 0, -0.45)),
        "right_hand": ("right_lower_arm", (.18, .18, .18)), "left_hand": ("left_lower_arm", (.18, -.18, .18)),
        "head": ("torso", (0, 0, .19))}


def rotate(q, v):
    w, x, y, z = q
    v = np.asarray(v, dtype=float)
    u = np.array([x, y, z])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def skeleton(names, pos, rot, t):
    pts = {n: pos[t, i] for i, n in enumerate(names)}
    for tip, (parent, off) in TIPS.items():
        i = names.index(parent)
        pts[tip] = pos[t, i] + rotate(rot[t, i], off)
    return pts


def main(out, specs):
    fig, axes = plt.subplots(len(specs), 1, figsize=(10, 1.9 * len(specs)), squeeze=False)
    for ax, spec in zip(axes[:, 0], specs):
        label, path = spec.split("=", 1)
        path, _, r = path.partition(":")
        r, _, e = r.partition(":")
        r = int(r or 0)
        import json
        s = (Path(path) / "vis.html").read_text()
        i = s.index("var system = ") + len("var system = ")
        sysd = json.loads(s[i:s.index("};\n", i) + 1])
        names = sysd["link_names"]
        pos = np.asarray(sysd["states"]["x"]["pos"])[r * STEPS:(r + 1) * STEPS]
        rot = np.asarray(sysd["states"]["x"]["rot"])[r * STEPS:(r + 1) * STEPS]
        torso, target = pos[:, names.index("torso")], pos[0, names.index("target")]
        u = target[:2] - torso[0, :2]
        dist = np.linalg.norm(u)
        u = u / dist
        z = torso[:, 2]
        fall = int(np.argmax(z < 1.0)) if (z < 1.0).any() else STEPS
        end = int(e) if e else min(STEPS, max(fall + 20, 60))
        frames = np.linspace(0, end - 1, 14).astype(int)
        cmap = plt.get_cmap("viridis")
        for k, t in enumerate(frames):
            pts = skeleton(names, pos, rot, t)
            c = cmap(k / (len(frames) - 1))
            for a, b in BONES:
                p, q = pts[a], pts[b]
                ax.plot([(p[:2] - torso[0, :2]) @ u, (q[:2] - torso[0, :2]) @ u], [p[2], q[2]], color=c, lw=1.2)
        ax.plot(dist, TARGET_Z, marker="*", color="red", ms=12)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_aspect("equal")
        ax.set_ylim(-0.1, 2.0)
        ax.set_yticks([])
        ax.set_title(f"{label}: steps 0-{end - 1}, torso below 1 m at step {fall if fall < STEPS else 'never'}",
                     fontsize=8, loc="left")
    axes[-1, 0].set_xlabel("distance along start-target line [m]")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
