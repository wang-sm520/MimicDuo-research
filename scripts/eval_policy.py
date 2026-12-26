#!/usr/bin/env python3
"""Cross-evaluate NablaMimic / G1Cuda checkpoints on all 40 LAFAN1 clips.

Supports evaluating ANY run checkpoint (from NablaMimic or G1Cuda) under:
  - engine : official NablaEngine 5ms x 4 (apples-to-apples sim-to-sim ground truth)
  - g1cuda : G1Cuda with configurable --g1-dt and --g1-substeps
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

GSAC_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Run directory containing config.json and ckpt/")
    ap.add_argument("--iters", type=int, nargs="+", required=True, help="Checkpoint iterations to evaluate")
    ap.add_argument("--backend", default="engine", choices=["engine", "g1cuda"], help="Evaluation physics backend")
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-model", default=str(GSAC_ROOT / "baked" / "g1_nablamimic.bin"))
    ap.add_argument("--nablamimic-dir", default=str(GSAC_ROOT / "third_party" / "NablaMimic"))
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--actor-key", default=None)
    args = ap.parse_args()

    nm_root = Path(args.nablamimic_dir).resolve()
    sys.path.insert(0, str(GSAC_ROOT))
    sys.path.insert(0, str(nm_root / "src"))
    os.chdir(nm_root)

    import mujoco
    from nablamimic import evaluate as nm_eval
    from nablamimic import jax_cache, sim
    from nablamimic.env import BM_BODIES, EnvConfig, TrackingEnv
    from nablamimic.motion import all_clip_names, load_library

    jax_cache.enable()
    jax.config.update("jax_default_matmul_precision", "highest")

    run = Path(args.run).resolve()
    cfg = json.loads((run / "config.json").read_text())
    names = all_clip_names() if cfg["clips"] == ["all"] else cfg["clips"]
    lib = load_library(names, bodies=BM_BODIES)
    env = TrackingEnv(
        lib,
        EnvConfig(
            solver_iterations=10,
            dr=False,
            obs_noise=False,
            reset_noise=False,
            residual_action=bool(cfg.get("residual_action", False)),
            action_rate_space="setpoint",
        ),
    )
    nclip = len(env.starts)
    if args.backend == "engine":
        env.warp = sim.make_engine(env, [nclip], clamp_kv=0, normal=3, clamp_soft=None)
        tag = "engine_5msx4"
    else:
        from g1cuda.jax_ffi import G1CudaPhysics
        env.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        env.warp = {
            nclip: G1CudaPhysics(
                nclip,
                dt=args.g1_dt,
                substeps=args.g1_substeps,
                max_iterations=12,
                solver_tol=1e-4,
                floor_friction=1.0,
                use_implicit_stiffness=True,
                warm_start=True,
                model_path=args.g1_model,
            )
        }
        tag = f"g1cuda_{int(round(args.g1_dt * 1e3))}msx{args.g1_substeps}"

    steps = int(env.lengths.max() - 1)
    starts = env.starts.astype(np.int32)
    fn = nm_eval.make_rollout(env, steps)

    out_path = Path(args.out).resolve()
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    out.setdefault("clips", names)
    out.setdefault("terms", list(nm_eval.TERMS))
    out.setdefault("run", str(run))
    out["eval_backend"] = tag

    for it in sorted(set(args.iters)):
        key = f"it{it}/{tag}"
        with open(run / "ckpt" / f"it_{it:06d}.pkl", "rb") as f:
            ck = pickle.load(f)
        akey = args.actor_key or ("actor_ema" if "actor_ema" in ck else "actor")
        actor = jax.tree_util.tree_map(jnp.asarray, ck[akey])
        t0 = time.time()
        res = jax.device_get(fn(actor, jnp.asarray(starts), jax.random.PRNGKey(1), env.tables()))
        rec = nm_eval.summarize(res, env, names)
        rec["joint_abs_err_mean"] = round(float(np.mean(rec["joint_abs_err"])), 4)
        rec.update(
            iter=int(ck["iter"]),
            wall_s=float(ck["wall_s"]),
            seconds=round(time.time() - t0, 1),
            gpu=jax.devices()[0].device_kind,
            actor_key=akey,
            eval_backend=tag,
        )
        out[key] = rec
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(
            f"[{tag}] {key}: return={rec['full_norm_return']:.4f} alive={rec['alive_frac']:.4f} "
            f"failed={rec['failed_frac']:.4f} ret/alive={rec['return_per_alive_step']:.4f} "
            f"jerr={rec['joint_abs_err_mean']:.4f} falls={rec['fall_cause_counts']} ({rec['seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
