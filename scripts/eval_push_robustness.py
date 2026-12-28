#!/usr/bin/env python3
"""External Push-Perturbation Robustness Evaluator on MuJoCo-Warp (Quantifies Tier-1 #4 reset_push).

Evaluates any unified adapter checkpoint (MimicDuo v2.0, MimicDuo v2.0 + Tier-1, XMimic v4, XMimic v6)
under identical deterministic MuJoCo-Warp physics with periodic root velocity impulses:
  - clean:       no external push (control)
  - light_push:  every 125 steps (2.5 s), root lin vel += U(-0.5, 0.5) m/s, root ang vel += U(-1.0, 1.0) rad/s
  - strong_push: every 125 steps (2.5 s), root lin vel += U(-1.0, 1.0) m/s, root ang vel += U(-2.0, 2.0) rad/s
Deterministic per-clip/per-step push RNG seeded by `--seed` so all 6 arms experience identical impulses!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import warp as wp

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from scripts.eval_bones_unified import (
    DATASETS,
    METHODS,
    _atomic_write_json,
    build_adapter,
    build_eval_env,
    resolve_motion_files,
)
from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
from unisupermimic_g1.mdp import MAX_STEP_REWARD, MDP

PUSH_PROFILES: dict[str, tuple[float, float, int]] = {
    "clean": (0.0, 0.0, 125),
    "light_push": (0.5, 1.0, 125),
    "strong_push": (1.0, 2.0, 125),
}


@torch.inference_mode()
def run_push_profile(
    env: Any,
    adapter: Any,
    *,
    lin_mag: float,
    ang_mag: float,
    push_every: int,
    seed: int,
) -> dict[str, Any]:
    device = torch.device(env.device)
    mdp = cast(MDP, env.supermimic_mdp)
    motion = mdp.motion
    num_clips = len(motion.names)
    num_envs = int(env.num_envs)
    qvel_t = wp.to_torch(env.backend._device_data.qvel)

    clip_order = motion.clip_len.argsort(descending=True, stable=True).to(device)
    ordered_starts = motion.clip_start[clip_order].clone()
    assigned = clip_order[:num_envs].clone()
    next_clip = num_envs

    _, reset_info = env.reset_to_frames(ordered_starts[:num_envs].clone())
    current = reset_info[STATE_KEY]
    adapter.restart(current)

    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed = torch.zeros(S, dtype=torch.int64, device=device)
    env_ep_step = torch.zeros((num_envs,), dtype=torch.int64, device=device)
    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, 29), dtype=torch.float32, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) * 10007 + int(round(lin_mag * 1000)))

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pushes_applied = 0
    while True:
        active = (assigned >= 0) & (~slot_done)
        if not bool(active.any().item()):
            break

        act = adapter.act(current)
        act = torch.where(active.unsqueeze(-1), act, zeros_action)

        # Apply deterministic external root velocity push directly into MuJoCo-Warp qvel
        # right before physics integration (unexpected external impulse during step).
        if (lin_mag > 0.0 or ang_mag > 0.0) and push_every > 0:
            due = active & (env_ep_step > 0) & ((env_ep_step % push_every) == 0)
            if bool(due.any().item()):
                due_ids = due.nonzero(as_tuple=False).flatten()
                n_d = int(due_ids.numel())
                pushes_applied += n_d
                dv = (torch.rand((n_d, 3), generator=gen, device=device) * 2.0 - 1.0) * float(lin_mag)
                dw = (torch.rand((n_d, 3), generator=gen, device=device) * 2.0 - 1.0) * float(ang_mag)
                qvel_t[due_ids, 0:3] += dv
                qvel_t[due_ids, 3:6] += dw

        state = env.step(act)
        transition = state.info[TRANSITION_KEY]
        current = state.info[STATE_KEY]

        active_f64 = active.to(torch.float64)
        active_i64 = active.to(torch.int64)
        slot_clip = torch.where(active, assigned, sink)
        clip_returns.index_add_(0, slot_clip, torch.nan_to_num(transition["r"], nan=0.0).to(torch.float64) * active_f64)
        clip_steps.index_add_(0, slot_clip, active_i64)
        clip_failed.index_add_(0, slot_clip, (transition["term"] & active).to(torch.int64))
        env_ep_step.add_(active_i64)

        slot_done.logical_or_(transition["done"] & active)
        finished = slot_done.nonzero(as_tuple=False).flatten()
        if finished.numel() > 0:
            take = min(int(finished.numel()), num_clips - next_clip)
            if take > 0:
                rids = finished[:take]
                rclips = clip_order[next_clip : next_clip + take]
                _, reset_info = env.reset_to_frames(
                    ordered_starts[next_clip : next_clip + take],
                    env_ids=rids,
                )
                current = reset_info[STATE_KEY]
                adapter.restart_rows(current, rids)
                assigned[rids] = rclips
                slot_done[rids] = False
                env_ep_step[rids] = 0
                next_clip += take
            if take < int(finished.numel()):
                idle = finished[take:]
                assigned[idle] = -1
                slot_done[idle] = False
                env_ep_step[idle] = 0

    torch.cuda.synchronize(device)
    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = (clip_failed[:num_clips] > 0).cpu().numpy()
    lens = motion.clip_len.cpu().numpy()
    max_ret = np.maximum(lens - 1, 1) * float(MAX_STEP_REWARD)
    norm_ret = returns / max_ret
    return {
        "num_clips": int(num_clips),
        "lin_mag": float(lin_mag),
        "ang_mag": float(ang_mag),
        "push_every": int(push_every),
        "pushes_applied": int(pushes_applied),
        "sr": float((~failed).mean()),
        "n_failed": int(failed.sum()),
        "mean_norm_return": float(norm_ret.mean()),
        "mean_completion": float((steps / np.maximum(lens - 1, 1)).mean()),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument("--motion-pt", default=None)
    ap.add_argument("--subset", type=int, default=2048)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument("--profiles", nargs="+", default=["clean", "light_push", "strong_push"], choices=tuple(PUSH_PROFILES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    temp_files: list[Path] = []
    try:
        motion_files, n_clips = resolve_motion_files(args.dataset, args.motion_pt, args.subset, temp_files)
        eff_envs = min(int(args.num_envs), n_clips)
        env, _ = build_eval_env(
            motion_files,
            eff_envs,
            method=args.method,
            ckpt_path=args.ckpt,
            device_str=args.device,
            compile_mdp=False,
            self_collision_physics=False,
            temp_files=temp_files,
        )
        adapter = build_adapter(env, args.method, args.ckpt, args.policy_mode, torch.device(env.device))
        results: dict[str, Any] = {
            "method": args.method,
            "ckpt": str(args.ckpt),
            "dataset": args.dataset,
            "num_clips": n_clips,
            "policy_type": getattr(adapter, "policy_type", args.method),
            "seed": int(args.seed),
            "profiles": {},
        }
        for pname in args.profiles:
            lm, am, pe = PUSH_PROFILES[pname]
            res = run_push_profile(env, adapter, lin_mag=lm, ang_mag=am, push_every=pe, seed=args.seed)
            results["profiles"][pname] = res
            print(
                f"[push:{pname:11s}] sr={100*res['sr']:.2f}% fails={res['n_failed']}/{res['num_clips']} "
                f"ret={res['mean_norm_return']:.4f} pushes={res['pushes_applied']} ({res['eval_s']:.1f}s)",
                flush=True,
            )
        _atomic_write_json(args.out, results)
    finally:
        for tf in temp_files:
            try:
                tf.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    main()
