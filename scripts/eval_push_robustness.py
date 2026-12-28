#!/usr/bin/env python3
"""External Push-Perturbation Robustness Evaluator on MuJoCo-Warp (Quantifies Tier-1 #4 reset_push).

Evaluates any unified adapter checkpoint (MimicDuo v2.0/v3.0/v3.1, XMimic v4/v6) under identical
deterministic MuJoCo-Warp physics (`self_collision_physics=False`) with periodic root velocity impulses:
  - clean:       no external push (control)
  - light_push:  every 125 steps (2.5 s), root lin vel += U(-0.5, 0.5) m/s, root ang vel += U(-1.0, 1.0) rad/s
  - strong_push: every 125 steps (2.5 s), root lin vel += U(-1.0, 1.0) m/s, root ang vel += U(-2.0, 2.0) rad/s

Perturbations are generated from a stateless deterministic table keyed strictly by
`(eval_seed, clip_id, push_idx, profile_name)` so every shared `(clip_id, step)` prefix receives
the bit-exact same impulse regardless of `num_envs`, clip scheduling order, or early terminations!
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from nablamimic_pt.bones_motion import compute_names_sha256

PUSH_PROFILES: dict[str, tuple[float, float, int]] = {
    "clean": (0.0, 0.0, 125),
    "light_push": (0.5, 1.0, 125),
    "strong_push": (1.0, 2.0, 125),
}


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Stateless vectorized SplitMix64 bijective mixer over uint64 arrays."""
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def generate_clip_push_table(
    num_clips: int,
    max_pushes: int,
    *,
    seed: int,
    profile_name: str,
    lin_mag: float,
    ang_mag: float,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Build deterministic per-(seed, clip_id, push_idx, profile_name) impulse tables.

    Every entry depends strictly on `(seed, profile_name, clip_id, push_idx, lin_mag, ang_mag)` —
    100% invariant to `num_envs`, scheduling order, and early terminations on shared prefixes.
    Returns `(dv_table [num_clips, max_pushes, 3], dw_table [num_clips, max_pushes, 3], push_table_sha256)`.
    """
    n_c = int(num_clips)
    n_p = max(int(max_pushes), 0)
    if n_c <= 0 or n_p == 0 or (float(lin_mag) == 0.0 and float(ang_mag) == 0.0):
        dv_np = np.zeros((max(n_c, 0), n_p, 3), dtype=np.float32)
        dw_np = np.zeros((max(n_c, 0), n_p, 3), dtype=np.float32)
        sha = hashlib.sha256(
            f"mimicduo_push_v1:{int(seed)}:{profile_name}:{n_c}:{n_p}:".encode("utf-8")
            + dv_np.tobytes()
            + dw_np.tobytes()
        ).hexdigest()
        return (
            torch.from_numpy(dv_np).to(device=device),
            torch.from_numpy(dw_np).to(device=device),
            sha,
        )

    key_bytes = hashlib.blake2b(
        f"mimicduo_push_v1:{int(seed)}:{str(profile_name)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    base_key = np.uint64(int.from_bytes(key_bytes, "little", signed=False))

    clip_ids = np.arange(n_c, dtype=np.uint64)[:, None, None]
    push_ids = np.arange(n_p, dtype=np.uint64)[None, :, None]
    axes = np.arange(6, dtype=np.uint64)[None, None, :]

    with np.errstate(over="ignore"):
        state = (
            base_key
            ^ (clip_ids * np.uint64(0xD6E8FEB86659FD93))
            ^ (push_ids * np.uint64(0xA5A3564E27F8862D))
            ^ (axes * np.uint64(0x9E3779B97F4A7C15))
        )
    rnd_u64 = _splitmix64(state)
    u01 = (rnd_u64 >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))
    u_pm1 = (2.0 * u01 - 1.0).astype(np.float32)
    dv_np = np.ascontiguousarray(u_pm1[:, :, 0:3] * np.float32(lin_mag), dtype=np.float32)
    dw_np = np.ascontiguousarray(u_pm1[:, :, 3:6] * np.float32(ang_mag), dtype=np.float32)
    sha = hashlib.sha256(
        f"mimicduo_push_v1:{int(seed)}:{profile_name}:{n_c}:{n_p}:".encode("utf-8")
        + dv_np.tobytes()
        + dw_np.tobytes()
    ).hexdigest()
    return (
        torch.from_numpy(dv_np).to(device=device),
        torch.from_numpy(dw_np).to(device=device),
        sha,
    )


def lookup_clip_push(
    dv_table: torch.Tensor,
    dw_table: torch.Tensor,
    clip_ids: torch.Tensor,
    ep_steps: torch.Tensor,
    push_every: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up deterministic per-clip, per-push-index impulses for due environments."""
    push_idx = torch.div(ep_steps.long(), int(push_every), rounding_mode="floor") - 1
    max_p = int(dv_table.shape[1])
    if max_p <= 0:
        z = torch.zeros((int(clip_ids.numel()), 3), dtype=torch.float32, device=dv_table.device)
        return z, z
    if bool((push_idx < 0).any().item()) or bool((push_idx >= max_p).any().item()):
        raise IndexError(
            f"push_idx out of range [0, {max_p - 1}]: min={int(push_idx.min().item())}, max={int(push_idx.max().item())}"
        )
    c_i64 = clip_ids.long()
    return dv_table[c_i64, push_idx], dw_table[c_i64, push_idx]


@torch.inference_mode()
def run_push_profile(
    env: Any,
    adapter: Any,
    *,
    profile_name: str,
    lin_mag: float,
    ang_mag: float,
    push_every: int,
    seed: int,
) -> dict[str, Any]:
    import warp as wp
    from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
    from unisupermimic_g1.mdp import MAX_STEP_REWARD, MDP

    device = torch.device(env.device)
    mdp = cast(MDP, env.supermimic_mdp)
    motion = mdp.motion
    num_clips = len(motion.names)
    num_envs = int(env.num_envs)
    qvel_t = wp.to_torch(env.backend._device_data.qvel)

    max_len = int(motion.clip_len.max().item()) if num_clips > 0 else 0
    max_pushes = max((max_len // int(push_every)) + 1, 1) if int(push_every) > 0 else 0
    dv_table, dw_table, push_table_sha256 = generate_clip_push_table(
        num_clips,
        max_pushes,
        seed=int(seed),
        profile_name=str(profile_name),
        lin_mag=float(lin_mag),
        ang_mag=float(ang_mag),
        device=device,
    )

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

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    pushes_applied = 0
    while True:
        active = (assigned >= 0) & (~slot_done)
        if not bool(active.any().item()):
            break

        act = adapter.act(current)
        act = torch.where(active.unsqueeze(-1), act, zeros_action)

        # Apply stateless deterministic per-(seed, clip_id, push_idx, profile_name) root velocity impulse
        # right before physics integration — bit-exact across num_envs, scheduling order, & early terminations!
        if (lin_mag > 0.0 or ang_mag > 0.0) and push_every > 0:
            due = active & (env_ep_step > 0) & ((env_ep_step % push_every) == 0)
            if bool(due.any().item()):
                due_ids = due.nonzero(as_tuple=False).flatten()
                pushes_applied += int(due_ids.numel())
                dv, dw = lookup_clip_push(
                    dv_table,
                    dw_table,
                    assigned[due_ids],
                    env_ep_step[due_ids],
                    push_every,
                )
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
        "profile_name": str(profile_name),
        "num_clips": int(num_clips),
        "num_envs": int(num_envs),
        "self_collision_physics": False,
        "lin_mag": float(lin_mag),
        "ang_mag": float(ang_mag),
        "push_every": int(push_every),
        "max_pushes_per_clip": int(max_pushes),
        "push_table_sha256": push_table_sha256,
        "pushes_applied": int(pushes_applied),
        "sr": float((~failed).mean()),
        "n_failed": int(failed.sum()),
        "mean_norm_return": float(norm_ret.mean()),
        "mean_completion": float((steps / np.maximum(lens - 1, 1)).mean()),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    from scripts.eval_bones_unified import (
        DATASETS,
        METHODS,
        _atomic_write_json,
        build_adapter,
        build_eval_env,
        resolve_motion_files,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument("--motion-pt", default=None)
    ap.add_argument("--subset", type=int, default=2048, help="Number of clips to evaluate (default: 2048; distinct from --num-envs)")
    ap.add_argument("--num-envs", type=int, default=512, help="Parallel MuJoCo-Warp envs (default: 512; perturbations are invariant to --num-envs)")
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
        mdp = cast(Any, env.supermimic_mdp)
        clip_names_sha256 = compute_names_sha256(list(mdp.motion.names))
        results: dict[str, Any] = {
            "method": args.method,
            "ckpt": str(args.ckpt),
            "dataset": args.dataset if args.motion_pt is None else str(args.motion_pt),
            "subset": int(args.subset),
            "num_clips": int(n_clips),
            "num_envs": int(eff_envs),
            "self_collision_physics": False,
            "clip_names_sha256": clip_names_sha256,
            "policy_type": getattr(adapter, "policy_type", args.method),
            "seed": int(args.seed),
            "profiles": {},
        }
        for pname in args.profiles:
            lm, am, pe = PUSH_PROFILES[pname]
            res = run_push_profile(
                env,
                adapter,
                profile_name=pname,
                lin_mag=lm,
                ang_mag=am,
                push_every=pe,
                seed=args.seed,
            )
            results["profiles"][pname] = res
            print(
                f"[push:{pname:11s}] sr={100*res['sr']:.2f}% fails={res['n_failed']}/{res['num_clips']} "
                f"ret={res['mean_norm_return']:.4f} pushes={res['pushes_applied']} "
                f"sha={res['push_table_sha256'][:12]} ({res['eval_s']:.1f}s)",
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
