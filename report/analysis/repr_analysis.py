"""Representation analysis of trained critics (InfoNCE vs. SIGReg) on humanoid.

1. Collect a shared evaluation dataset by rolling out trained actors (CPU, so the
   GPU stays free for training).
2. For every critic checkpoint, embed (s, a) and goals and compute:
   - retrieval accuracy (InfoNCE-style top-1 among B candidates),
   - Spearman correlation of critic distance with temporal / Euclidean distance,
   - Spearman correlation of -Q(s, a, g*) with distance to the commanded goal,
   - effective rank and SIGReg (Epps-Pulley) statistic of the embeddings,
   - embedding scale and positive/negative distance ratio.

Run from the repo root with the training environment:
    JAX_PLATFORMS=cpu uv run python report/analysis/repr_analysis.py
"""
import glob
import os
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from brax import envs  # noqa: E402
from envs.humanoid import Humanoid  # noqa: E402
from train import SA_encoder, G_encoder, Actor, sigreg_loss, load_params  # noqa: E402

OUT = ROOT / "report" / "data"
OBS_DIM, GOAL = 268, slice(0, 3)
GAMMA = 0.99
N_ENVS, T = 32, 1000


class _Stub:
    def __setstate__(self, s):
        self.__dict__.update(s)


class _ArgsUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "__main__":
            return _Stub
        return super().find_class(mod, name)


def run_index():
    rows = []
    for d in sorted(glob.glob(str(ROOT / "runs" / "*"))):
        if not (os.path.exists(f"{d}/args.pkl") and os.path.exists(f"{d}/final.pkl")):
            continue
        with open(f"{d}/args.pkl", "rb") as f:
            a = _ArgsUnpickler(f).load().__dict__
        loss = a.get("loss")
        if loss == "contrastive" and "sigreg_t_max" in a and "use_projector" not in a:
            group = "InfoNCE"
        elif loss == "sigreg" and "sigreg_knots" in a:
            group = "SIGReg"
        elif loss == "hybrid":
            group = f"Hybrid b={a['sigreg_beta']:g}"
        else:
            continue
        rows.append(dict(path=d, group=group, depth=a["critic_depth"], seed=a["seed"],
                         width=a["critic_network_width"], actor_width=a["actor_network_width"]))
    return pd.DataFrame(rows)


def make_nets(depth, width, action_size=17):
    return (SA_encoder(network_width=width, network_depth=depth),
            G_encoder(network_width=width, network_depth=depth),
            Actor(action_size=action_size, network_width=width, network_depth=depth))


def collect(policies, key):
    """Roll out stochastic policies; returns obs (P*N, T, 271), act, done."""
    env = envs.training.wrap(
        Humanoid(backend="spring", exclude_current_positions_from_observation=False,
                 terminate_when_unhealthy=True), episode_length=T)
    obs_l, act_l, done_l = [], [], []
    for actor, params in policies:
        key, k_reset, k_roll = jax.random.split(key, 3)
        state = jax.jit(env.reset)(jax.random.split(k_reset, N_ENVS))

        def step(carry, _):
            st, k = carry
            k, ka = jax.random.split(k)
            mean, log_std = actor.apply(params, st.obs)
            a = jnp.tanh(mean + jnp.exp(log_std) * jax.random.normal(ka, mean.shape))
            nst = env.step(st, a)
            return (nst, k), (st.obs, a, nst.done)

        t0 = time.time()
        _, (o, a, d) = jax.jit(lambda s, k: jax.lax.scan(step, (s, k), None, length=T))(state, k_roll)
        print(f"rollout {time.time() - t0:.1f}s", flush=True)
        obs_l.append(np.swapaxes(np.asarray(o), 0, 1))
        act_l.append(np.swapaxes(np.asarray(a), 0, 1))
        done_l.append(np.swapaxes(np.asarray(d), 0, 1))
    return np.concatenate(obs_l), np.concatenate(act_l), np.concatenate(done_l)


def episode_ids(done):
    E = done.shape[0]
    return np.cumsum(np.concatenate([np.zeros((E, 1)), done[:, :-1]], axis=1), axis=1)


def build_anchors(obs, act, done, rng, n=256, horizon=200):
    """Anchors with >= horizon future steps in the same episode, plus their future goals."""
    E, Tn = done.shape
    ep_id = episode_ids(done)
    # Only segments where the torso actually travels, so temporal distance is informative.
    cand = [(i, t) for i in range(E) for t in range(0, Tn - horizon, 10)
            if ep_id[i, t] == ep_id[i, t + horizon]
            and np.linalg.norm(obs[i, t + horizon, :2] - obs[i, t, :2]) > 2.0]
    sel = rng.choice(len(cand), min(n, len(cand)), replace=False)
    i, t = np.array([cand[j] for j in sel]).T
    ks = np.arange(1, horizon + 1)
    return dict(s=obs[i, t, :OBS_DIM], a=act[i, t],
                g=obs[i[:, None], t[:, None] + ks[None], GOAL], ks=ks)


def build_pairs(obs, act, done, rng, n=8192):
    """Sample (s_t, a_t, g = xyz_{t+k}) with k ~ Geom(1 - gamma) inside one episode."""
    E, Tn = done.shape
    ep_id = episode_ids(done)
    i = rng.integers(0, E, n * 3)
    t = rng.integers(0, Tn - 1, n * 3)
    k = rng.geometric(1 - GAMMA, n * 3)
    tf = t + k
    ok = tf < Tn
    i, t, tf = i[ok], t[ok], tf[ok]
    ok = ep_id[i, t] == ep_id[i, tf]
    i, t, tf = i[ok][:n], t[ok][:n], tf[ok][:n]
    s = obs[i, t, :OBS_DIM]
    return dict(s=s, a=act[i, t], g=obs[i, tf, GOAL], dt=tf - t,
                dxyz=np.linalg.norm(s[:, GOAL] - obs[i, tf, GOAL], axis=1),
                g_cmd=obs[i, t, OBS_DIM:OBS_DIM + 3],
                d_cmd=np.linalg.norm(s[:, GOAL] - obs[i, t, OBS_DIM:OBS_DIM + 3], axis=1))


def effective_rank(z):
    z = z - z.mean(0)
    sv = np.linalg.svd(z, compute_uv=False)
    p = sv / sv.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum())), sv


def embed(sa_enc, g_enc, critic_params):
    sa = jax.jit(sa_enc.apply)
    g = jax.jit(g_enc.apply)
    return (lambda s, a: np.asarray(sa(critic_params["sa_encoder"], s, a)),
            lambda x: np.asarray(g(critic_params["g_encoder"], x)))


def pair_metrics(phi_fn, psi_fn, pairs, B=256):
    phi, psi = phi_fn(pairs["s"], pairs["a"]), psi_fn(pairs["g"])
    d_pos = np.linalg.norm(phi - psi, axis=1)
    accs, d_negs = [], []
    for j in range(0, len(phi) - B + 1, B):
        D = np.linalg.norm(phi[j:j + B, None] - psi[None, j:j + B], axis=-1)
        accs.append(np.mean(D.argmin(1) == np.arange(B)))
        d_negs.append(D[~np.eye(B, dtype=bool)].mean())
    # Spatial ranking: for each (s, a), candidate goals at known xy-distances around the torso.
    rng = np.random.default_rng(1)
    n = min(512, len(phi))
    radii = np.repeat(np.linspace(0.25, 10.0, 40), 4)
    ang = rng.uniform(0, 2 * np.pi, (n, len(radii)))
    torso = pairs["s"][:n, GOAL]
    cand = np.repeat(torso[:, None], len(radii), 1)
    cand[..., 0] += radii * np.cos(ang)
    cand[..., 1] += radii * np.sin(ang)
    psi_c = psi_fn(cand.reshape(-1, 3)).reshape(n, len(radii), -1)
    dc = np.linalg.norm(phi[:n, None] - psi_c, axis=-1)
    spatial = np.nanmean([stats.spearmanr(radii, row).statistic for row in dc])
    return phi, psi, dict(
        retrieval_acc=float(np.mean(accs)),
        rho_space=float(spatial),
        pos_neg_ratio=float(d_pos.mean() / np.mean(d_negs)),
    )


def analyse(sa_enc, g_enc, critic_params, datasets, anchors):
    phi_fn, psi_fn = embed(sa_enc, g_enc, critic_params)
    res, phis, psis = {}, [], []
    for name, pairs in datasets.items():
        phi, psi, m = pair_metrics(phi_fn, psi_fn, pairs)
        phis.append(phi)
        psis.append(psi)
        res.update({f"{k}_{name}": v for k, v in m.items()})

    # Temporal monotonicity: along one trajectory, distance to later goals should grow.
    phi_a = phi_fn(anchors["s"], anchors["a"])
    n, H, _ = anchors["g"].shape
    psi_a = psi_fn(anchors["g"].reshape(n * H, 3)).reshape(n, H, -1)
    d = np.linalg.norm(phi_a[:, None] - psi_a, axis=-1)
    res["rho_dt_walk"] = float(np.nanmean([stats.spearmanr(anchors["ks"], row).statistic for row in d]))

    phi, psi = np.concatenate(phis), np.concatenate(psis)
    key = jax.random.PRNGKey(0)
    sig = [float(sigreg_loss(jnp.asarray(z[:512]), k, num_slices=1024))
           for z in (phi, psi) for k in jax.random.split(key, 4)]
    er_phi, sv_phi = effective_rank(phi)
    er_psi, _ = effective_rank(psi)
    res.update(erank_phi=er_phi, erank_psi=er_psi, sigreg_stat=float(np.mean(sig)),
               norm_phi=float(np.linalg.norm(phi, axis=1).mean()),
               std_phi=float(phi.std(0).mean()))
    return res, sv_phi / sv_phi.sum()


def main():
    idx = run_index()
    print(idx.groupby(["group", "depth"]).size().unstack(), flush=True)
    rng = np.random.default_rng(0)

    # Shared dataset: best baseline policy (walks to goals) + SIGReg policy (falls early).
    policies = []
    for group in ["InfoNCE", "SIGReg"]:
        r = idx[(idx.group == group) & (idx.depth == 32)].iloc[0]
        _, _, actor = make_nets(32, r.actor_width)
        _, actor_params, _ = load_params(f"{r.path}/final.pkl")
        policies.append((actor, actor_params))
    cache = OUT / "repr_dataset.npz"
    if cache.exists():
        z = np.load(cache)
        obs, act, done = z["obs"], z["act"], z["done"]
    else:
        obs, act, done = collect(policies, jax.random.PRNGKey(42))
        np.savez_compressed(cache, obs=obs, act=act, done=done)
    # First N_ENVS episodes come from the InfoNCE policy (walks), the rest from SIGReg (falls).
    datasets = {"walk": build_pairs(obs[:N_ENVS], act[:N_ENVS], done[:N_ENVS], rng),
                "fall": build_pairs(obs[N_ENVS:], act[N_ENVS:], done[N_ENVS:], rng)}
    anchors = build_anchors(obs[:N_ENVS], act[:N_ENVS], done[:N_ENVS], rng)
    for k, v in datasets.items():
        print(f"{k}: {len(v['dt'])} pairs, mean dt {v['dt'].mean():.1f}", flush=True)
    print(f"anchors: {len(anchors['s'])}", flush=True)

    rows, spectra = [], []
    for r in idx.itertuples():
        sa_enc, g_enc, _ = make_nets(r.depth, r.width)
        _, _, critic = load_params(f"{r.path}/final.pkl")
        res, sv = analyse(sa_enc, g_enc, critic, datasets, anchors)
        rows.append(dict(group=r.group, depth=r.depth, seed=r.seed, run=os.path.basename(r.path), **res))
        spectra.append(dict(group=r.group, depth=r.depth, seed=r.seed, **{f"sv{i}": v for i, v in enumerate(sv)}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "repr_final.csv", index=False)
    pd.DataFrame(spectra).to_csv(OUT / "repr_spectra.csv", index=False)

    # Evolution over training for depth 16 (2 seeds per method).
    evo = []
    for group in ["InfoNCE", "SIGReg"]:
        for r in idx[(idx.group == group) & (idx.depth == 16)].head(2).itertuples():
            sa_enc, g_enc, _ = make_nets(r.depth, r.width)
            for ck in glob.glob(f"{r.path}/step_*.pkl"):
                step = int(Path(ck).stem.split("_")[1])
                _, _, critic = load_params(ck)
                res, _ = analyse(sa_enc, g_enc, critic, datasets, anchors)
                evo.append(dict(group=group, seed=r.seed, run=os.path.basename(r.path), step=step, **res))
    pd.DataFrame(evo).to_csv(OUT / "repr_evolution.csv", index=False)


if __name__ == "__main__":
    main()
