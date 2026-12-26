"""Fast 40-Clip Nominal LAFAN1 Evaluator & JAX Checkpoint Bridge.

Produces the EXACT same metrics as third_party/NablaMimic/src/nablamimic/evaluate.py:
  - full_norm_return, alive_frac, failed_frac, return_per_alive_step
  - joint_abs_err_mean, joint_abs_err (29,), joint_signed_err (29,)
  - fall_cause_counts ({height, tilt, both, nonfinite})
  - term_frac_alive, bins_s, bins_alive, term_frac_by_bin (10 s = 500-step bins)
  - per_clip ({clip, alive_frac, terms, fall_s, cause, return})

Also supports loading/exporting official JAX NablaMimic .pkl checkpoints for cross-evaluation
inside official NablaEngine / MuJoCo Warp.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .env import EnvConfig, G1TrackingEnv
from .motion import (
    DEFAULT_BAKED_MODEL,
    DEFAULT_CACHE_DIR,
    DT,
    HIST_DIM,
    MAX_REWARD,
    REW_W,
    TERMS,
    TORSO_LINK_ID,
    G1RobotConst,
    MotionLibGPU,
)
from .nets import ACTOR_HIDDEN, ACTOR_LATENT, CRITIC_HIDDEN, PrivilegedCritic, SuperMimicActor

EVAL_BIN = 500  # steps per 10 s time bin (exact match to evaluate.py)


def load_actor_from_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cuda:0",
    *,
    actor_key: str | None = None,
) -> tuple[SuperMimicActor, dict[str, Any], str]:
    """Load SuperMimicActor from either a PyTorch (.pt) or official JAX (.pkl) checkpoint."""
    path = Path(ckpt_path)
    dev = torch.device(device)
    if path.suffix == ".pkl":
        with open(path, "rb") as f:
            ck = pickle.load(f)
        akey = actor_key or ("actor_ema" if "actor_ema" in ck else "actor")
        enc_hidden = tuple(int(w.shape[1]) for w, _ in ck[akey]["enc"][:-1])
        latent = int(ck[akey]["enc"][-1][1].shape[0])
        actor = SuperMimicActor(hidden=enc_hidden, latent=latent).to(dev)
        actor.from_jax_dict_(ck[akey])
        meta = {
            "iter": int(ck.get("iter", 0)),
            "wall_s": float(ck.get("wall_s", 0.0)),
            "env_steps": int(ck.get("env_steps", 0)),
        }
        return actor.eval(), meta, akey

    ck = torch.load(path, map_location=dev, weights_only=False)
    akey = actor_key or ("actor_ema" if ("actor_ema" in ck and ck["actor_ema"] is not None) else "actor")
    cfg = ck.get("config", {})
    hidden = tuple(cfg.get("actor_hidden", ACTOR_HIDDEN))
    latent = int(cfg.get("actor_latent", ACTOR_LATENT))
    actor = SuperMimicActor(hidden=hidden, latent=latent).to(dev)
    actor.load_state_dict(ck[akey])
    meta = {
        "iter": int(ck.get("iter", 0)),
        "wall_s": float(ck.get("wall_s", 0.0)),
        "env_steps": int(ck.get("env_steps", 0)),
        "residual_action": bool(cfg.get("residual_action", True)),
    }
    return actor.eval(), meta, akey


def export_jax_pkl(
    pt_ckpt_path: str | Path,
    pkl_out_path: str | Path,
) -> Path:
    """Convert a PyTorch nablamimic_pt checkpoint (.pt) to official JAX NablaMimic (.pkl) format."""
    ck = torch.load(pt_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    hidden = tuple(cfg.get("actor_hidden", ACTOR_HIDDEN))
    latent = int(cfg.get("actor_latent", ACTOR_LATENT))
    crit_hidden = tuple(cfg.get("critic_hidden", CRITIC_HIDDEN))

    actor = SuperMimicActor(hidden=hidden, latent=latent)
    actor.load_state_dict(ck["actor"])
    out: dict[str, Any] = {
        "actor": actor.to_jax_dict(),
        "iter": int(ck.get("iter", 0)),
        "wall_s": float(ck.get("wall_s", 0.0)),
        "env_steps": int(ck.get("env_steps", 0)),
    }
    if ck.get("actor_ema") is not None:
        actor_ema = SuperMimicActor(hidden=hidden, latent=latent)
        actor_ema.load_state_dict(ck["actor_ema"])
        out["actor_ema"] = actor_ema.to_jax_dict()
    if ck.get("critic") is not None:
        critic = PrivilegedCritic(hidden=crit_hidden)
        critic.load_state_dict(ck["critic"])
        crit_layers, cnorm = critic.to_jax_dict()
        out["critic"] = crit_layers
        out["cnorm"] = cnorm
    if ck.get("bin_q") is not None:
        stat = np.asarray(ck["bin_q"]["stat"], dtype=np.float32)
        past = np.asarray(ck["bin_q"]["past"], dtype=np.float32)
        out["bin_q"] = np.stack([stat, past], axis=0)

    out_path = Path(pkl_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    tmp.rename(out_path)
    return out_path


@torch.no_grad()
def evaluate_nominal_40clips(
    actor_net: SuperMimicActor,
    lib: MotionLibGPU,
    const: G1RobotConst,
    *,
    dt: float = 0.005,
    substeps: int = 4,
    solver_iterations: int = 10,
    residual_action: bool = True,
    model_path: str | Path = DEFAULT_BAKED_MODEL,
) -> dict[str, Any]:
    """Run exact nominal 40-clip LAFAN1 evaluation in FP32 (matches evaluate.py 1:1)."""
    t0 = time.perf_counter()
    dev = lib.device
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        n = lib.n_clips
        eval_cfg = EnvConfig(
            dt=dt,
            substeps=substeps,
            solver_iterations=solver_iterations,
            dr=False,
            obs_noise=False,
            reset_noise=False,
            term_penalty=None,
            residual_action=residual_action,
            action_rate_space="setpoint",
            task_backend="pytorch",
        )
        env = G1TrackingEnv(lib, const, n, eval_cfg, model_path=model_path)
        st = env.sample_reset_batch(lib.starts, dr=False, reset_noise=False, obs_noise=False)
        q, v, ws = st.q, st.v, st.ws
        frame, ep, hist, prev_a = st.frame, st.ep, st.hist, st.prev_a
        xi_fric, xi_enc, xi_com = st.xi_fric, st.xi_enc, st.xi_com
        xi_n = env.normalize_xi(xi_fric, xi_enc, xi_com)

        steps = int(lib.lengths_np.max() - 1)
        nb = steps // EVAL_BIN + 1

        alive = torch.ones((n,), dtype=torch.bool, device=dev)
        fall_t = torch.full((n,), -1, dtype=torch.long, device=dev)
        cause = torch.zeros((n,), dtype=torch.int32, device=dev)
        tsum = torch.zeros((n, len(TERMS)), dtype=torch.float32, device=dev)
        tbin = torch.zeros((n, nb, len(TERMS)), dtype=torch.float32, device=dev)
        cbin = torch.zeros((n, nb), dtype=torch.float32, device=dev)
        jerr = torch.zeros((n, const.nu), dtype=torch.float32, device=dev)
        jabs = torch.zeros((n, const.nu), dtype=torch.float32, device=dev)

        was_training = actor_net.training
        actor_net.eval()
        try:
            kin_cur = env.kin_fwd(q, v, xi_com)
            for t in range(steps):
                if not bool(alive.any().item()):
                    break
                anc6 = env.anchor_rel(
                    kin_cur.xpos[:, TORSO_LINK_ID],
                    kin_cur.xquat_wxyz[:, TORSO_LINK_ID],
                    frame,
                )[:, 3:9]
                goal = torch.cat([lib.goal_ref(frame), anc6], dim=-1)
                a = actor_net(hist.reshape(n, HIST_DIM), goal).float()

                ctrl = env.ctrl_of(a, frame)
                q2, v2, ws2, kin2 = env.step_notape(q, v, ws, ctrl, xi_fric, xi_com, with_kin=True)
                f_next = torch.minimum(frame + 1, lib.last[frame])
                gref_next = lib.goal_ref(f_next)

                _, terms, term, dz, dg, p2_clean, _, _ = env.bm_obs_rew(
                    q2, v2, kin2, a, prev_a, frame, ep, hist, f_next, gref_next, xi_enc, xi_n,
                    with_term_penalty=False, return_terms=True,
                )
                tv = torch.stack([terms[nm] for nm in TERMS], dim=-1)
                am = alive.unsqueeze(-1)
                tsum.add_(torch.where(am, tv, torch.zeros_like(tv)))
                b = t // EVAL_BIN
                tbin[:, b, :].add_(torch.where(am, tv, torch.zeros_like(tv)))
                cbin[:, b].add_(alive.to(torch.float32))

                dj = q2[:, 7:] - lib.qpos_xyzw[f_next, 7:]
                jerr.add_(torch.where(am, dj, torch.zeros_like(dj)))
                jabs.add_(torch.where(am, dj.abs(), torch.zeros_like(jabs)))

                newfall = alive & term
                fall_t = torch.where(newfall, torch.full_like(fall_t, t + 1), fall_t)
                c_val = (dz > eval_cfg.term_height).to(torch.int32) + (dg > eval_cfg.term_tilt).to(torch.int32) * 2
                cause = torch.where(newfall, c_val, cause)
                clip_end = f_next >= lib.last[f_next]
                alive = alive & (~term) & (~clip_end)

                hist = torch.cat([hist[:, 1:, :], p2_clean.unsqueeze(1)], dim=1)
                q, v, ws, kin_cur = q2, v2, ws2, kin2
                frame, ep, prev_a = f_next, ep + 1, a
        finally:
            if was_training:
                actor_net.train()

        torch.cuda.synchronize(dev)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    full_len = lib.lengths_np - 1
    fall_np = fall_t.cpu().numpy()
    cause_np = cause.cpu().numpy()
    tsum_np = tsum.cpu().numpy()
    tbin_np = tbin.cpu().numpy()
    cbin_np = cbin.cpu().numpy()
    jerr_np = jerr.cpu().numpy()
    jabs_np = jabs.cpu().numpy()
    nal = np.where(fall_np > 0, fall_np, full_len)
    tmax = np.array([abs(REW_W[nm]) * DT for nm in TERMS], dtype=np.float64)

    out: dict[str, Any] = {
        "full_norm_return": float((tsum_np.sum(1) / (full_len * MAX_REWARD)).mean()),
        "alive_frac": float((nal / full_len).mean()),
        "failed_frac": float((fall_np > 0).mean()),
        "fall_cause_counts": {
            c: int(((fall_np > 0) & (cause_np == val)).sum())
            for c, val in (("height", 1), ("tilt", 2), ("both", 3), ("nonfinite", 0))
        },
        "term_frac_alive": {nm: float(tsum_np[:, i].sum() / max(nal.sum(), 1) / tmax[i]) for i, nm in enumerate(TERMS)},
        "return_per_alive_step": float(tsum_np.sum() / max(nal.sum(), 1) / MAX_REWARD),
    }
    cb = cbin_np.sum(0)
    tb = tbin_np.sum(0)
    keep = cb > 0
    out["bins_s"] = (np.nonzero(keep)[0] * EVAL_BIN * DT).tolist()
    out["bins_alive"] = cb[keep].tolist()
    out["term_frac_by_bin"] = {
        nm: (tb[keep, i] / cb[keep] / tmax[i]).round(4).tolist() for i, nm in enumerate(TERMS)
    }
    nal_s = np.maximum(nal, 1)[:, None]
    out["joint_signed_err"] = (jerr_np / nal_s).mean(0).round(4).tolist()
    out["joint_abs_err"] = (jabs_np / nal_s).mean(0).round(4).tolist()
    out["joint_abs_err_mean"] = float((jabs_np / nal_s).mean())

    track = [i for i, nm in enumerate(TERMS) if REW_W[nm] > 0]
    pct = {TERMS[i]: tsum_np[:, i] / np.maximum(nal, 1) / tmax[i] for i in track}
    out["per_clip"] = [
        {
            "clip": lib.names[i],
            "alive_frac": round(float(nal[i] / full_len[i]), 4),
            "terms": {nm: round(float(v[i]), 4) for nm, v in pct.items()},
            "fall_s": round(float(fall_np[i]) * DT, 2) if fall_np[i] > 0 else None,
            "cause": int(cause_np[i]) if fall_np[i] > 0 else None,
            "return": round(float(tsum_np[i].sum() / (full_len[i] * MAX_REWARD)), 4),
        }
        for i in range(lib.n_clips)
    ]
    out["seconds"] = round(time.perf_counter() - t0, 2)
    out["solver_iterations"] = int(solver_iterations)
    out["action_rate_space"] = "setpoint"
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m nablamimic_pt.eval", description="40-clip nominal LAFAN1 evaluator.")
    ap.add_argument("--run", default=None, help="Run directory containing ckpt/it_XXXXXX.{pt,pkl}")
    ap.add_argument("--ckpt", default=None, help="Single checkpoint path (.pt or .pkl)")
    ap.add_argument("--iters", type=int, nargs="+", default=None, help="Checkpoint iterations to evaluate")
    ap.add_argument("--out", default=None, help="Output JSON path (merged under it<N>/nominal)")
    ap.add_argument("--export-jax-pkl", default=None, help="Export --ckpt (.pt) to official JAX .pkl at this path")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--model-path", default=str(DEFAULT_BAKED_MODEL))
    ap.add_argument("--clips", nargs="+", default=["all"])
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--solver-iterations", type=int, default=10)
    ap.add_argument("--actor-key", default=None)
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=True)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.export_jax_pkl:
        if not args.ckpt:
            raise ValueError("--export-jax-pkl requires --ckpt")
        out_p = export_jax_pkl(args.ckpt, args.export_jax_pkl)
        print(f"Exported JAX checkpoint -> {out_p}")
        if args.out is None and args.run is None:
            return

    dev = torch.device(args.device)
    const = G1RobotConst(dev, model_path=args.model_path)
    lib = MotionLibGPU(args.cache_dir, args.clips, device=dev, q0_np=const.q0_np)

    ckpts: list[tuple[str, Path]] = []
    if args.ckpt:
        p = Path(args.ckpt)
        ckpts.append((p.stem, p))
    elif args.run and args.iters:
        run_dir = Path(args.run)
        for it in sorted(set(args.iters)):
            pt = run_dir / "ckpt" / f"it_{it:06d}.pt"
            pkl = run_dir / "ckpt" / f"it_{it:06d}.pkl"
            p = pt if pt.exists() else pkl
            ckpts.append((f"it{it}/nominal", p))
    else:
        raise ValueError("Provide either --ckpt PATH or --run DIR --iters N ...")

    out_path = Path(args.out) if args.out else None
    out_data: dict[str, Any] = json.loads(out_path.read_text()) if (out_path and out_path.exists()) else {}
    out_data.setdefault("clips", lib.names)
    out_data.setdefault("terms", list(TERMS))
    if args.run:
        out_data.setdefault("run", str(args.run))

    gpu_name = torch.cuda.get_device_name(dev)
    for key, p in ckpts:
        if out_path and key in out_data:
            continue
        actor, meta, akey = load_actor_from_checkpoint(p, dev, actor_key=args.actor_key)
        res_act = meta.get("residual_action", args.residual_action)
        rec = evaluate_nominal_40clips(
            actor, lib, const,
            dt=args.dt, substeps=args.substeps, solver_iterations=args.solver_iterations,
            residual_action=res_act, model_path=args.model_path,
        )
        rec.update(
            iter=meta["iter"],
            wall_s=meta["wall_s"],
            gpu=gpu_name,
            actor_key=akey,
        )
        out_data[key] = rec
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out_data, indent=2))
        brief = {
            k: rec[k]
            for k in ("full_norm_return", "alive_frac", "failed_frac", "return_per_alive_step",
                      "joint_abs_err_mean", "fall_cause_counts", "seconds")
        }
        print(key, json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
