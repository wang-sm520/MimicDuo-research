"""Evaluate a saved GSAC / FlashSAC checkpoint on 40-clip LAFAN1 at any (dt, substeps)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from g1cuda.task_ops import G1TaskEngine
from gsac.fast_kernels import FastRunningNorm
from gsac.networks import FlashSACActor, G1TrackingTask
from gsac.train import DEFAULT_BAKED_NABLA, DEFAULT_NABLA_DIR, evaluate_40_clips


def build_actor_from_ckpt(
    ckpt: dict[str, Any], task: G1TrackingTask, device: torch.device
) -> tuple[FlashSACActor, FlashSACActor | None, FastRunningNorm | None]:
    cfg = ckpt["learner"]["cfg"]
    cargs = ckpt.get("args", {})
    algo = cfg.get("algo", "gsac")
    act = cfg.get("actor_act", "auto")
    if act == "auto":
        act = "silu" if algo == "gsac" else "relu"
    emb_norm = "rms" if bool(cargs.get("sym", False)) else str(cfg.get("norm_type", "ln"))

    kw = dict(
        num_blocks=int(cfg["actor_num_blocks"]),
        input_dim=task.actor_obs_dim,
        hidden_dim=int(cfg["actor_hidden"]),
        action_dim=task.action_dim,
        norm_type=str(cfg.get("norm_type", "ln")),
        emb_norm_type=emb_norm,
        act=str(act),
        noise_zeta_mu=float(cfg.get("noise_zeta_mu", 2.0)),
        noise_zeta_max=int(cfg.get("noise_zeta_max", 16)),
        mean_scale=float(cfg.get("actor_mean_scale", 0.25)),
        device=device,
    )
    actor = FlashSACActor(**kw).to(device)
    actor.load_state_dict(ckpt["learner"]["actor"])
    actor.eval()

    eval_actor = None
    if ckpt["learner"].get("eval_actor") is not None:
        eval_actor = FlashSACActor(**kw).to(device)
        eval_actor.load_state_dict(ckpt["learner"]["eval_actor"])
        eval_actor.eval()

    obs_norm = None
    if ckpt["learner"].get("actor_obs_norm") is not None:
        nsd = ckpt["learner"]["actor_obs_norm"]
        obs_norm = FastRunningNorm(
            int(nsd["dim"]), device=device, eps=float(nsd["eps"]), clip=float(nsd["clip"])
        )
        obs_norm.load_state_dict(nsd)
    return actor, eval_actor, obs_norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--max-iters", type=int, default=12)
    ap.add_argument("--g1-model", default=str(DEFAULT_BAKED_NABLA))
    ap.add_argument("--nablamimic-dir", default=str(DEFAULT_NABLA_DIR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cargs = ckpt.get("args", {})

    task = G1TrackingTask(
        device=device,
        nablamimic_dir=args.nablamimic_dir,
        clips=cargs.get("clips", ["all"]),
        goal_steps=int(cargs.get("goal_steps", 4)),
        residual_action=bool(cargs.get("residual_action", True)),
        action_range=float(cargs.get("action_range", 2.0)),
        term_penalty=None,
        max_episode_steps=int(cargs.get("max_episode_steps", 500)),
        actor_obs_mode=str(cargs.get("actor_obs_mode", "full")),
        obs_hist=int(cargs.get("obs_hist", 1)),
        use_mberr=bool(cargs.get("use_mberr", False)),
        ori_mode=str(cargs.get("ori_mode", "full6d")),
    )
    sim_eval = G1TaskEngine(
        task.n_clips,
        max_horizon=0,
        substeps=args.substeps,
        dt=args.dt,
        max_iterations=args.max_iters,
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        device=device,
        model_path=args.g1_model,
        residual_action=bool(cargs.get("residual_action", True)),
        action_rate_setpoint=True,
        tp_w=0.0,
        tp_dz0=0.08,
        tp_dtilt0=0.10,
    )

    actor, eval_actor, obs_norm = build_actor_from_ckpt(ckpt, task, device)
    res: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "train_dt": cargs.get("g1_dt"),
        "train_substeps": cargs.get("g1_substeps"),
        "eval_dt": args.dt,
        "eval_substeps": args.substeps,
        "iter": ckpt.get("iter"),
        "env_steps": ckpt.get("env_steps"),
        "online": evaluate_40_clips(actor, task, sim_eval, obs_norm=obs_norm),
    }
    if eval_actor is not None:
        res["ema"] = evaluate_40_clips(eval_actor, task, sim_eval, obs_norm=obs_norm)

    onl = res["online"]
    print(
        f"[Eval online @ dt={args.dt}x{args.substeps}] ret={onl['eval_return']:.4f} "
        f"alive={onl['eval_alive']:.4f} fail={onl['eval_failed']:.3f} "
        f"ret/al={onl['eval_ret_alive']:.4f} jerr={onl['eval_jerr']:.4f} "
        f"falls={onl['eval_falls']}"
    )
    print(f"  terms(online): {onl['eval_terms']}")
    if "ema" in res:
        em = res["ema"]
        print(
            f"[Eval EMA    @ dt={args.dt}x{args.substeps}] ret={em['eval_return']:.4f} "
            f"alive={em['eval_alive']:.4f} fail={em['eval_failed']:.3f} "
            f"ret/al={em['eval_ret_alive']:.4f} jerr={em['eval_jerr']:.4f} "
            f"falls={em['eval_falls']}"
        )
        print(f"  terms(EMA):    {em['eval_terms']}")

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
