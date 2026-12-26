#!/usr/bin/env python3
"""Exact Paired Sim2Sim Gap Evaluator: Native G1CUDA (4x5ms) vs Unified MuJoCo-Warp (4x5ms).

Evaluates the EXACT same deployable checkpoint, EXACT same length-stratified clip subset
(default 2,048 BONES-SEED clips), EXACT same policy adapter, and EXACT same Uni-SuperMimic
MDP reward, termination, and kinematic error formulas under:
  1. Unified strict deterministic MuJoCo-Warp (4 x 5 ms, zero noise, zero DR)
  2. Native strict deterministic G1CUDA (4 x 5 ms, max_iters=12, zero noise, zero DR)

Reports paired metrics + exact (MJWarp - G1CUDA) deltas + per-clip correlation!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from g1cuda.task_ops import G1TaskEngine
from nablamimic_pt.motion import DEFAULT_BAKED_MODEL
from unisupermimic.contracts import STATE_KEY
from unisupermimic.contracts.geometry import mat_to_quat, matmul, matvec, quat_to_mat, yaw_mat
from unisupermimic_g1.mdp import MAX_STEP_REWARD, MDP
from unisupermimic_g1.motion import CONTROL_DT
from unisupermimic_g1.robot import G1_JOINT_NAMES, NUM_JOINTS, TRACKED_BODIES, action_scale

from scripts.eval_bones_unified import (
    METHODS,
    STRICT_ORI_MAX_BAD_STEPS,
    STRICT_ORI_RAD,
    _atomic_write_json,
    _rot_angle,
    build_adapter,
    build_eval_env,
    resolve_motion_files,
    run_unified_evaluation,
)


@torch.inference_mode()
def run_g1cuda_evaluation(
    env: Any,
    adapter: Any,
    *,
    dt: float = 0.005,
    substeps: int = 4,
    max_iters: int = 12,
    model_path: str | Path = DEFAULT_BAKED_MODEL,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all clips in `env.supermimic_mdp.motion` once from frame 0 in native G1CUDA."""
    device = torch.device(env.device)
    mdp = cast(MDP, env.supermimic_mdp)
    motion = mdp.motion
    kin = mdp.kin
    num_clips = len(motion.names)
    num_envs = int(env.num_envs)
    assert 1 <= num_envs <= num_clips

    sim = G1TaskEngine(
        num_envs,
        max_horizon=0,
        substeps=substeps,
        dt=dt,
        max_iterations=max_iters,
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        device=device,
        model_path=model_path,
    )

    default_q = mdp.default_q.to(device).float()
    alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    ctrl_lo = torch.as_tensor(sim.ctrl_lo, dtype=torch.float32, device=device)
    ctrl_hi = torch.as_tensor(sim.ctrl_hi, dtype=torch.float32, device=device)
    soft_lo = mdp.soft_lo.to(device).float()
    soft_hi = mdp.soft_hi.to(device).float()

    # Exact same clip ordering as run_unified_evaluation
    clip_order = motion.clip_len.argsort(descending=True, stable=True).to(device)
    ordered_starts = motion.clip_start[clip_order].clone()
    assigned = clip_order[:num_envs].clone()
    next_clip = num_envs

    def _ref_to_g1_state(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p, R, v, w, q, qd = motion.ref_state(frames)
        qwxyz = mat_to_quat(R)
        q_xyzw = torch.cat((p, qwxyz[:, 1:4], qwxyz[:, 0:1], q), dim=-1).contiguous()
        w_body = matvec(R.transpose(-1, -2), w)
        v_sim = torch.cat((v, w_body, qd), dim=-1).contiguous()
        s_flat = mdp.codec.flatten((p, R, v, w, q, qd))
        return q_xyzw, v_sim, s_flat, torch.zeros((frames.shape[0], NUM_JOINTS), dtype=torch.float32, device=device)

    def _g1_to_mdp_state(q_xyzw: torch.Tensor, v_sim: torch.Tensor):
        p = q_xyzw[:, 0:3]
        qwxyz = torch.cat((q_xyzw[:, 6:7], q_xyzw[:, 3:6]), dim=-1)
        R = quat_to_mat(qwxyz)
        v_world = v_sim[:, 0:3]
        w_world = matvec(R, v_sim[:, 3:6])
        q = q_xyzw[:, 7:36]
        qd = v_sim[:, 6:35]
        return (p, R, v_world, w_world, q, qd)

    # Initial reset at frame 0
    f_cur = ordered_starts[:num_envs].clone()
    q_sim, v_sim, s_flat, a_prev = _ref_to_g1_state(f_cur)
    ws_sim: torch.Tensor | None = None
    xi_zero = torch.zeros((num_envs, mdp.context_dim), dtype=torch.float32, device=device)
    current = {"s": s_flat, "f": f_cur, "a_prev": a_prev, "xi": xi_zero}
    adapter.restart(current)

    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_ori_bad_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_l_mpjpe_sum = torch.zeros(S, dtype=torch.float64, device=device)

    tot_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_g_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_l_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l1 = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_body = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_root = torch.zeros((), dtype=torch.float64, device=device)
    tot_act_rate = torch.zeros((), dtype=torch.float64, device=device)
    tot_jlim_viol = torch.zeros((), dtype=torch.float64, device=device)

    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    step_idx = 0
    refill_every = 10 if num_clips > 256 else 1

    while True:
        active = (assigned >= 0) & (~slot_done)
        env_action = adapter.act(current)
        env_action = torch.where(active.unsqueeze(-1), env_action, zeros_action)
        ctrl = torch.clamp(default_q.unsqueeze(0) + alpha.unsqueeze(0) * env_action, ctrl_lo, ctrl_hi)

        q_next, v_next, ws_next, _, _, _ = sim.step_kin_notape(q_sim, v_sim, ws_sim, ctrl, None, None)
        state1 = _g1_to_mdp_state(q_next, v_next)
        s1_flat = mdp.codec.flatten(state1)
        f1 = f_cur + 1
        aux1 = {"f": f1}

        rew = mdp.reward(state1, aux1, env_action, a_prev, terms=False)
        nonfinite = (~torch.isfinite(q_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1))
        term = mdp.termination(state1, aux1) | nonfinite
        clip_end = f1 >= motion.clip_end[motion.clip_id[f_cur]]
        done = term | clip_end

        # Exact same kinematic metrics as eval_bones_unified.py
        p1, R1, v1, w1, q1, qd1 = state1
        body_p, body_R, _, _ = kin.forward(p1, R1, v1, w1, q1, qd1)
        ref_p, ref_R, _, _, ref_q, _ = motion.ref_state(f1)
        ref_body_p, ref_body_R, _, _ = motion.body_state(f1)
        delta_R = yaw_mat(matmul(R1, ref_R.transpose(-1, -2)))
        anchor = torch.cat((p1[..., :2], ref_p[..., 2:3]), dim=-1)
        ref_body_p_re = anchor.unsqueeze(-2) + matvec(
            delta_R.unsqueeze(-3), ref_body_p - ref_p.unsqueeze(-2)
        )
        ref_body_R_re = matmul(delta_R.unsqueeze(-3), ref_body_R)
        g_mpjpe_m = torch.linalg.norm(body_p - ref_body_p, dim=-1).mean(dim=-1)
        l_mpjpe_m = torch.linalg.norm(body_p - ref_body_p_re, dim=-1).mean(dim=-1)
        jerr_l1 = (q1 - ref_q).abs().mean(dim=-1)
        ori_body_rad = _rot_angle(ref_body_R_re, body_R).mean(dim=-1)
        ori_root_rad = _rot_angle(ref_R, R1)
        act_rate = ((env_action - a_prev) ** 2).sum(dim=-1)
        jlim_viol = ((q1 < soft_lo) | (q1 > soft_hi)).any(dim=-1).to(torch.float64)

        active_f64 = active.to(torch.float64)
        active_i64 = active.to(torch.int64)
        slot_clip = torch.where(active, assigned, sink)

        clip_returns.index_add_(0, slot_clip, torch.nan_to_num(rew, nan=0.0).to(torch.float64) * active_f64)
        clip_steps.index_add_(0, slot_clip, active_i64)
        clip_failed_cnt.index_add_(0, slot_clip, (term & active).to(torch.int64))
        clip_ori_bad_cnt.index_add_(0, slot_clip, ((ori_root_rad > STRICT_ORI_RAD) & active).to(torch.int64))
        clip_l_mpjpe_sum.index_add_(0, slot_clip, torch.nan_to_num(l_mpjpe_m, nan=0.0).to(torch.float64) * active_f64)

        tot_steps.add_(active_f64.sum())
        tot_g_mpjpe.add_((torch.nan_to_num(g_mpjpe_m, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_l_mpjpe.add_((torch.nan_to_num(l_mpjpe_m, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_jerr_l1.add_((torch.nan_to_num(jerr_l1, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_ori_body.add_((torch.nan_to_num(ori_body_rad, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_ori_root.add_((torch.nan_to_num(ori_root_rad, nan=0.0).to(torch.float64) * active_f64).sum())
        tot_act_rate.add_((act_rate.to(torch.float64) * active_f64).sum())
        tot_jlim_viol.add_((jlim_viol * active_f64).sum())

        q_sim, v_sim, ws_sim = q_next, v_next, ws_next
        f_cur = torch.where(done, f_cur, f1)
        a_prev = env_action.clone()
        s_flat = s1_flat
        slot_done.logical_or_(done & active)
        step_idx += 1

        if step_idx % refill_every == 0:
            finished = slot_done.nonzero(as_tuple=False).flatten()
            if finished.numel() > 0:
                reset_count = min(int(finished.numel()), num_clips - next_clip)
                if reset_count > 0:
                    reset_ids = finished[:reset_count]
                    reset_clips = clip_order[next_clip : next_clip + reset_count]
                    new_f = ordered_starts[next_clip : next_clip + reset_count]
                    rq, rv, rs, ra = _ref_to_g1_state(new_f)
                    q_sim[reset_ids] = rq
                    v_sim[reset_ids] = rv
                    if ws_sim is not None:
                        ws_sim[reset_ids] = 0.0
                    s_flat[reset_ids] = rs
                    f_cur[reset_ids] = new_f
                    a_prev[reset_ids] = ra
                    current = {"s": s_flat, "f": f_cur, "a_prev": a_prev, "xi": xi_zero}
                    adapter.restart_rows(current, reset_ids)
                    assigned[reset_ids] = reset_clips
                    slot_done[reset_ids] = False
                    next_clip += reset_count
                if reset_count < int(finished.numel()):
                    idle_ids = finished[reset_count:]
                    assigned[idle_ids] = -1
                    slot_done[idle_ids] = False
                if next_clip >= num_clips and not bool((assigned >= 0).any().item()):
                    break

        current = {"s": s_flat, "f": f_cur, "a_prev": a_prev, "xi": xi_zero}

    torch.cuda.synchronize(device)
    eval_s = time.perf_counter() - t0

    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = (clip_failed_cnt[:num_clips] > 0).cpu().numpy()
    ori_bad = clip_ori_bad_cnt[:num_clips].cpu().numpy()
    clip_mpjpe_m = clip_l_mpjpe_sum[:num_clips].cpu().numpy() / np.maximum(steps, 1)
    clip_lens = motion.clip_len.cpu().numpy()

    max_steps = clip_lens - 1
    max_returns = max_steps.astype(np.float64) * MAX_STEP_REWARD
    norm_returns = returns / max_returns
    n_failed = int(failed.sum())
    strict_ok = (~failed) & (ori_bad <= STRICT_ORI_MAX_BAD_STEPS)
    q_vals = np.quantile(norm_returns, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    denom_steps = max(float(tot_steps.item()), 1.0)
    e_ori_body_rad = float(tot_ori_body.item()) / denom_steps
    e_ori_root_rad = float(tot_ori_root.item()) / denom_steps

    res = {
        "n_clips": int(num_clips),
        "n_failed": n_failed,
        "success_rate_pct": round(100.0 * (1.0 - n_failed / num_clips), 4),
        "strict_success_rate_pct": round(100.0 * float(strict_ok.mean()), 4),
        "alive_frac_pct": round(100.0 * float(steps.sum()) / float(max_steps.sum()), 4),
        "norm_return": round(float(norm_returns.mean()), 6),
        "norm_return_framew": round(float(returns.sum() / max_returns.sum()), 6),
        "ret_min": round(float(q_vals[0]), 6),
        "ret_p1": round(float(q_vals[1]), 6),
        "ret_p5": round(float(q_vals[2]), 6),
        "ret_p10": round(float(q_vals[3]), 6),
        "ret_median": round(float(q_vals[4]), 6),
        "ret_p90": round(float(q_vals[5]), 6),
        "E_g_mpjpe_mm": round(float(tot_g_mpjpe.item()) / denom_steps * 1000.0, 3),
        "E_mpjpe_mm": round(float(tot_l_mpjpe.item()) / denom_steps * 1000.0, 3),
        "jerr_rad": round(float(tot_jerr_l1.item()) / denom_steps, 5),
        "E_ori_body_deg": round(math.degrees(e_ori_body_rad), 4),
        "E_ori_root_deg": round(math.degrees(e_ori_root_rad), 4),
        "action_rate": round(float(tot_act_rate.item()) / denom_steps, 5),
        "joint_limit_viol_rate_pct": round(100.0 * float(tot_jlim_viol.item()) / denom_steps, 4),
        "eval_s": round(eval_s, 3),
        "dt": dt,
        "substeps": substeps,
        "max_iters": max_iters,
    }
    per_clip = {
        motion.names[i]: {
            "norm_return": float(norm_returns[i]),
            "failed": bool(failed[i]),
            "strict_success": bool(strict_ok[i]),
            "mean_mpjpe_mm": float(clip_mpjpe_m[i] * 1000.0),
        }
        for i in range(num_clips)
    }
    return res, per_clip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--dataset", default="bones_seed")
    ap.add_argument("--motion-pt", default=None)
    ap.add_argument("--subset", type=int, default=2048)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument(
        "--g1-model",
        type=Path,
        default=GSAC_ROOT / "baked" / "g1_supermimic.bin",
        help="Baked G1Cuda model binary (default: baked/g1_supermimic.bin)",
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    temp_files: list[Path] = []
    env = None
    try:
        motion_files, num_clips = resolve_motion_files(args.dataset, args.motion_pt, args.subset, temp_files)
        num_envs = min(int(args.num_envs), num_clips)
        env, scene_xml = build_eval_env(
            motion_files,
            num_envs,
            method=args.method,
            ckpt_path=args.ckpt.resolve(),
            device_str=args.device,
            compile_mdp=True,
            self_collision_physics=False,
            temp_files=temp_files,
        )
        device = torch.device(env.device)
        adapter = build_adapter(env, args.method, args.ckpt.resolve(), args.policy_mode, device)

        # 1. Native G1CUDA (4x5ms)
        g1_model_path = args.g1_model.resolve()
        g1_res, g1_pc = run_g1cuda_evaluation(
            env,
            adapter,
            dt=args.g1_dt,
            substeps=args.g1_substeps,
            max_iters=args.g1_max_iters,
            model_path=g1_model_path,
        )
        g1_res["g1_model"] = str(g1_model_path)

        # 2. Unified MuJoCo-Warp (4x5ms) on the exact same clips & adapter!
        mjw_res, mjw_pc = run_unified_evaluation(
            env, adapter, scene_xml, refill_every=(10 if num_clips > 256 else 1), enable_self_contact_probe=False
        )

        # Paired per-clip agreement
        names = sorted(g1_pc.keys())
        r_g1 = np.array([g1_pc[k]["norm_return"] for k in names], dtype=np.float64)
        r_mjw = np.array([mjw_pc[k]["norm_return"] for k in names], dtype=np.float64)
        f_g1 = np.array([g1_pc[k]["failed"] for k in names], dtype=bool)
        f_mjw = np.array([mjw_pc[k]["failed"] for k in names], dtype=bool)
        pearson = float(np.corrcoef(r_g1, r_mjw)[0, 1]) if (r_g1.std() > 1e-12 and r_mjw.std() > 1e-12) else 1.0

        delta_keys = [
            "norm_return", "success_rate_pct", "strict_success_rate_pct", "alive_frac_pct",
            "E_mpjpe_mm", "E_g_mpjpe_mm", "jerr_rad", "E_ori_body_deg", "E_ori_root_deg", "action_rate",
        ]
        delta = {k: round(float(mjw_res[k]) - float(g1_res[k]), 5) for k in delta_keys}
        payload = {
            "method": args.method,
            "ckpt": str(args.ckpt.resolve()),
            "policy_mode": args.policy_mode,
            "dataset": args.dataset,
            "subset": int(num_clips),
            "g1_model": str(g1_model_path),
            "g1cuda": g1_res,
            "mjwarp": {k: mjw_res[k] for k in delta_keys + ["n_failed", "eval_s", "ret_p1", "ret_p5", "ret_median"]},
            "delta_mjwarp_minus_g1cuda": delta,
            "paired_stats": {
                "pearson_r_norm_return": round(pearson, 5),
                "mean_abs_clip_return_diff": round(float(np.abs(r_mjw - r_g1).mean()), 6),
                "both_pass_clips": int((~f_g1 & ~f_mjw).sum()),
                "only_mjwarp_fail_clips": int((~f_g1 & f_mjw).sum()),
                "only_g1cuda_fail_clips": int((f_g1 & ~f_mjw).sum()),
                "both_fail_clips": int((f_g1 & f_mjw).sum()),
            },
        }
        _atomic_write_json(args.out.resolve(), payload)
        print(
            f"[SIM2SIM {args.method}] N={num_clips} | "
            f"G1CUDA ret={g1_res['norm_return']:.4f} fail={g1_res['n_failed']} mpjpe={g1_res['E_mpjpe_mm']:.1f}mm Eg={g1_res['E_g_mpjpe_mm']:.1f}mm | "
            f"MJWarp ret={mjw_res['norm_return']:.4f} fail={mjw_res['n_failed']} mpjpe={mjw_res['E_mpjpe_mm']:.1f}mm Eg={mjw_res['E_g_mpjpe_mm']:.1f}mm | "
            f"dRet={delta['norm_return']:+.4f} r={pearson:.4f}",
            flush=True,
        )
    finally:
        if env is not None:
            with torch.inference_mode():
                env.close()
                cast(Any, env.backend).close()
        for tf in temp_files:
            tf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
