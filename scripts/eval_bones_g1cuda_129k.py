#!/usr/bin/env python3
"""Unified Full-129k Strict Deterministic G1CUDA Evaluator (11 Methods x 4 Datasets).

Evaluates 100% deployable Actors from all 11 methods in `scripts/eval_bones_unified.py` under
identical strict deterministic G1CUDA physics (4 x 5 ms = 20 ms, max_iters=12, zero noise,
zero DR, friction=1.0, longest-first clip recycling, up to 16,384 parallel worlds) and the exact
Uni-SuperMimic MDP reward, termination, kinematic error, strict orientation SR, and native CUDA
capsule self-contact probe definitions.

Outputs the exact same JSON schema as `scripts/eval_bones_unified.py` plus G1CUDA engine audit
stats (`nonconv`, `failed`, `con_overflow`, `substeps`), enabling 1-to-1 cross-engine comparison
across all 129,487 BONES-SEED clips in ~1-2 min per checkpoint!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from g1cuda.task_ops import G1TaskEngine
from gsac.native_capsule_sc import NativeCapsuleSelfCollisionCost
from unisupermimic.contracts.geometry import mat_to_quat, matmul, matvec, quat_to_mat, yaw_mat
from unisupermimic_g1.mdp import MAX_STEP_REWARD, MDP
from unisupermimic_g1.motion import CONTROL_DT
from unisupermimic_g1.robot import G1_JOINT_NAMES, NUM_JOINTS, TRACKED_BODIES, _kd, _kp, action_scale, motor_of

from scripts.eval_bones_unified import (
    DATASETS,
    METHODS,
    STRICT_ORI_MAX_BAD_STEPS,
    STRICT_ORI_RAD,
    _atomic_write_json,
    _rot_angle,
    build_adapter,
    build_eval_env,
    resolve_motion_files,
)

DEFAULT_G1_MODEL = GSAC_ROOT / "baked" / "g1_supermimic.bin"
DEFAULT_SC_BIN = GSAC_ROOT / "baked" / "g1_capsules_sm.bin"


class _G1CudaEvalEnvShim:
    """Lightweight env shim reusing the exact Uni-SuperMimic MDP/MotionLib/Kinematics at W envs."""

    def __init__(self, mdp: MDP, num_envs: int, device: torch.device, compile_mdp: bool):
        self.supermimic_mdp = mdp
        self.num_envs = int(num_envs)
        self.device = device
        self._supermimic_command = SimpleNamespace(cfg=SimpleNamespace(compile=bool(compile_mdp)))


@torch.inference_mode()
def run_g1cuda_unified_evaluation(
    mdp: MDP,
    adapter: Any,
    *,
    num_envs: int,
    device: torch.device,
    g1_model: Path = DEFAULT_G1_MODEL,
    dt: float = 0.005,
    substeps: int = 4,
    max_iters: int = 12,
    refill_every: int = 1,
    compile_metrics: bool = True,
    enable_self_contact_probe: bool = True,
    sc_bin: Path = DEFAULT_SC_BIN,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all clips in `mdp.motion` once from frame 0 in native G1CUDA, matching eval_bones_unified.py."""
    motion = mdp.motion
    kin = mdp.kin
    num_clips = len(motion.names)
    num_envs = int(num_envs)
    assert 1 <= num_envs <= num_clips, f"num_envs={num_envs} must be in [1, {num_clips}]"

    sim = G1TaskEngine(
        num_envs,
        max_horizon=0,
        substeps=int(substeps),
        dt=float(dt),
        max_iterations=int(max_iters),
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        device=device,
        model_path=g1_model,
    )
    sim.enable_stats()

    sc_probe: NativeCapsuleSelfCollisionCost | None = None
    sc_dists_buf: torch.Tensor | None = None
    if enable_self_contact_probe:
        sc_probe = NativeCapsuleSelfCollisionCost(
            device=device,
            bin_path=sc_bin,
        )
        sc_dists_buf = torch.empty((num_envs, sc_probe.num_pairs), dtype=torch.float32, device=device)

    def _compute_step_all(
        q_safe: torch.Tensor,
        v_safe: torch.Tensor,
        f_cur_t: torch.Tensor,
        env_action: torch.Tensor,
        a_prev_t: torch.Tensor,
        nonfinite_t: torch.Tensor,
        prev_bv: torch.Tensor,
        prev_rbv: torch.Tensor,
        default_q_t: torch.Tensor,
        alpha_t: torch.Tensor,
        kp_t: torch.Tensor,
        kd_t: torch.Tensor,
        effort_thr_t: torch.Tensor,
        soft_lo_t: torch.Tensor,
        soft_hi_t: torch.Tensor,
    ):
        p1 = q_safe[:, 0:3]
        qwxyz = torch.cat((q_safe[:, 6:7], q_safe[:, 3:6]), dim=-1)
        R1 = quat_to_mat(qwxyz)
        v1 = v_safe[:, 0:3]
        w1 = matvec(R1, v_safe[:, 3:6])
        q1 = q_safe[:, 7:36]
        qd1 = v_safe[:, 6:35]
        state1 = (p1, R1, v1, w1, q1, qd1)
        s1_flat = mdp.codec.flatten(state1)
        f1 = f_cur_t + 1
        aux1 = {"f": f1}

        rew = mdp.reward(state1, aux1, env_action, a_prev_t, terms=False)
        rew = torch.where(nonfinite_t, torch.zeros_like(rew), torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0))
        term = mdp.termination(state1, aux1) | nonfinite_t
        clip_end = f1 >= motion.clip_end[motion.clip_id[f_cur_t]]
        done = term | clip_end

        body_p, body_R, body_v, _ = kin.forward(p1, R1, v1, w1, q1, qd1)
        ref_p, ref_R, _, _, ref_q, _ = motion.ref_state(f1)
        ref_body_p, ref_body_R, ref_body_v, _ = motion.body_state(f1)
        delta_R = yaw_mat(matmul(R1, ref_R.transpose(-1, -2)))
        anchor = torch.cat((p1[..., :2], ref_p[..., 2:3]), dim=-1)
        ref_body_p_re = anchor.unsqueeze(-2) + matvec(
            delta_R.unsqueeze(-3), ref_body_p - ref_p.unsqueeze(-2)
        )
        ref_body_R_re = matmul(delta_R.unsqueeze(-3), ref_body_R)
        g_mpjpe_m = torch.linalg.norm(body_p - ref_body_p, dim=-1).mean(dim=-1)
        l_mpjpe_m = torch.linalg.norm(body_p - ref_body_p_re, dim=-1).mean(dim=-1)
        dq = q1 - ref_q
        jerr_l1 = dq.abs().mean(dim=-1)
        jerr_l2 = torch.linalg.norm(dq, dim=-1) * (1.0 / math.sqrt(NUM_JOINTS))
        ori_body_rad = _rot_angle(ref_body_R_re, body_R).mean(dim=-1)
        ori_root_rad = _rot_angle(ref_R, R1)
        vel_err = torch.linalg.norm(body_v - ref_body_v, dim=-1).mean(dim=-1)
        acc_err = torch.linalg.norm((body_v - prev_bv) - (ref_body_v - prev_rbv), dim=-1).mean(dim=-1) * (
            1.0 / CONTROL_DT
        )
        act_rate = ((env_action - a_prev_t) ** 2).sum(dim=-1)
        jlim_viol = ((q1 < soft_lo_t) | (q1 > soft_hi_t)).any(dim=-1).to(torch.float64)
        q_tgt = default_q_t + alpha_t * env_action
        tau = kp_t * (q_tgt - q1) - kd_t * qd1
        torque_sat_frac = (tau.abs() >= effort_thr_t).to(torch.float64).mean(dim=-1)
        return (
            s1_flat,
            f1,
            q1,
            rew,
            term,
            done,
            body_v,
            ref_body_v,
            g_mpjpe_m,
            l_mpjpe_m,
            jerr_l1,
            jerr_l2,
            ori_body_rad,
            ori_root_rad,
            vel_err,
            acc_err,
            act_rate,
            jlim_viol,
            torque_sat_frac,
        )

    step_all_fn = torch.compile(_compute_step_all) if compile_metrics else _compute_step_all

    # Exact motor & joint-limit constants on device
    default_q = mdp.default_q.to(device).float()
    alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    kp = torch.tensor([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    kd = torch.tensor([_kd(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    effort_thr = 0.99 * torch.tensor(
        [motor_of(n)[0] for n in G1_JOINT_NAMES], dtype=torch.float32, device=device
    )
    ctrl_lo = torch.as_tensor(sim.ctrl_lo, dtype=torch.float32, device=device)
    ctrl_hi = torch.as_tensor(sim.ctrl_hi, dtype=torch.float32, device=device)
    soft_lo = mdp.soft_lo.to(device).float()
    soft_hi = mdp.soft_hi.to(device).float()

    # Safe parked standing pose for idle/diverged slots so G1CUDA never wastes iterations on NaNs
    park_q = torch.zeros((36,), dtype=torch.float32, device=device)
    park_q[2] = 0.78
    park_q[6] = 1.0
    park_q[7:36] = default_q
    park_v = torch.zeros((35,), dtype=torch.float32, device=device)

    # Longest-first clip recycling (matches eval_bones_unified.py)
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

    # Per-clip accumulators (size num_clips + 1: last slot is sink for inactive envs -> zero-sync!)
    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_ori_bad_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_l_mpjpe_sum = torch.zeros(S, dtype=torch.float64, device=device)
    clip_sc_cnt = torch.zeros(S, dtype=torch.int64, device=device)

    # Global active-step accumulators (FP64 on GPU -> zero precision drift over 47M frames!)
    tot_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_g_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_l_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l1 = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l2 = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_body = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_root = torch.zeros((), dtype=torch.float64, device=device)
    tot_vel = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_act_rate = torch.zeros((), dtype=torch.float64, device=device)
    tot_jlim_viol = torch.zeros((), dtype=torch.float64, device=device)
    tot_torque_sat = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_pairs = torch.zeros((), dtype=torch.float64, device=device)

    prev_body_v = torch.zeros((num_envs, len(TRACKED_BODIES), 3), dtype=torch.float32, device=device)
    prev_ref_body_v = torch.zeros((num_envs, len(TRACKED_BODIES), 3), dtype=torch.float32, device=device)
    has_prev_vel = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_eval_start = time.perf_counter()
    step_idx = 0

    try:
        while True:
            active = (assigned >= 0) & (~slot_done)
            env_action = adapter.act(current)
            env_action = torch.where(active.unsqueeze(-1), env_action, zeros_action)
            ctrl = torch.clamp(default_q.unsqueeze(0) + alpha.unsqueeze(0) * env_action, ctrl_lo, ctrl_hi)

            q_next, v_next, ws_next, _, _, _ = sim.step_kin_notape(q_sim, v_sim, ws_sim, ctrl, None, None)
            nonfinite = (~torch.isfinite(q_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1))

            # Sanitize any non-finite rows before kinematics / reward / SC probe
            q_safe = torch.where(nonfinite.unsqueeze(-1), park_q.unsqueeze(0), q_next)
            v_safe = torch.where(nonfinite.unsqueeze(-1), park_v.unsqueeze(0), v_next)
            ws_safe = torch.where(nonfinite.unsqueeze(-1), park_v.unsqueeze(0), ws_next)

            # --- Pure GPU fused reward + termination + kinematics + metrics (ZERO host sync!) ---
            (
                s1_flat,
                f1,
                q1,
                rew,
                term,
                done,
                body_v,
                ref_body_v,
                g_mpjpe_m,
                l_mpjpe_m,
                jerr_l1,
                jerr_l2,
                ori_body_rad,
                ori_root_rad,
                vel_err,
                acc_err,
                act_rate,
                jlim_viol,
                torque_sat_frac,
            ) = step_all_fn(
                q_safe,
                v_safe,
                f_cur,
                env_action,
                a_prev,
                nonfinite,
                prev_body_v,
                prev_ref_body_v,
                default_q,
                alpha,
                kp,
                kd,
                effort_thr,
                soft_lo,
                soft_hi,
            )

            active_f64 = active.to(torch.float64)
            active_i64 = active.to(torch.int64)
            acc_active_f64 = (active & has_prev_vel).to(torch.float64)
            slot_clip = torch.where(active, assigned, sink)

            prev_body_v.copy_(body_v)
            prev_ref_body_v.copy_(ref_body_v)
            has_prev_vel.logical_or_(active)

            clip_returns.index_add_(0, slot_clip, rew.to(torch.float64) * active_f64)
            clip_steps.index_add_(0, slot_clip, active_i64)
            clip_failed_cnt.index_add_(0, slot_clip, (term & active).to(torch.int64))
            clip_ori_bad_cnt.index_add_(
                0, slot_clip, ((ori_root_rad > STRICT_ORI_RAD) & active).to(torch.int64)
            )
            clip_l_mpjpe_sum.index_add_(
                0, slot_clip, torch.nan_to_num(l_mpjpe_m, nan=0.0).to(torch.float64) * active_f64
            )

            tot_steps.add_(active_f64.sum())
            tot_g_mpjpe.add_((torch.nan_to_num(g_mpjpe_m, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_l_mpjpe.add_((torch.nan_to_num(l_mpjpe_m, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_jerr_l1.add_((torch.nan_to_num(jerr_l1, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_jerr_l2.add_((torch.nan_to_num(jerr_l2, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_ori_body.add_((torch.nan_to_num(ori_body_rad, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_ori_root.add_((torch.nan_to_num(ori_root_rad, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_vel.add_((torch.nan_to_num(vel_err, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_acc.add_((torch.nan_to_num(acc_err, nan=0.0).to(torch.float64) * acc_active_f64).sum())
            tot_acc_steps.add_(acc_active_f64.sum())
            tot_act_rate.add_((torch.nan_to_num(act_rate, nan=0.0).to(torch.float64) * active_f64).sum())
            tot_jlim_viol.add_((jlim_viol * active_f64).sum())
            tot_torque_sat.add_((torque_sat_frac * active_f64).sum())

            if sc_probe is not None:
                assert sc_dists_buf is not None
                sc_probe.pair_distances(q1, out_dists=sc_dists_buf)
                sc_pairs = (sc_dists_buf < 0.0).sum(dim=-1)
                sc_has = sc_pairs > 0
                clip_sc_cnt.index_add_(0, slot_clip, (sc_has & active).to(torch.int64))
                tot_sc_steps.add_((sc_has.to(torch.float64) * active_f64).sum())
                tot_sc_pairs.add_((sc_pairs.to(torch.float64) * active_f64).sum())

            # Advance state; park inactive/newly-done slots so they don't burn solver iters
            slot_done.logical_or_(done & active)
            inactive_next = (assigned < 0) | slot_done
            q_sim = torch.where(inactive_next.unsqueeze(-1), park_q.unsqueeze(0), q_safe)
            v_sim = torch.where(inactive_next.unsqueeze(-1), park_v.unsqueeze(0), v_safe)
            ws_sim = torch.where(inactive_next.unsqueeze(-1), park_v.unsqueeze(0), ws_safe)
            f_cur = torch.where(done, f_cur, f1)
            a_prev = env_action.clone()
            s_flat = s1_flat
            step_idx += 1

            # Batched clip recycling every `refill_every` steps (no per-step host sync!)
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
                        ws_sim[reset_ids] = 0.0
                        s_flat[reset_ids] = rs
                        f_cur[reset_ids] = new_f
                        a_prev[reset_ids] = ra
                        current = {"s": s_flat, "f": f_cur, "a_prev": a_prev, "xi": xi_zero}
                        adapter.restart_rows(current, reset_ids)
                        assigned[reset_ids] = reset_clips
                        slot_done[reset_ids] = False
                        has_prev_vel[reset_ids] = False
                        next_clip += reset_count
                    if reset_count < int(finished.numel()):
                        idle_ids = finished[reset_count:]
                        assigned[idle_ids] = -1
                        slot_done[idle_ids] = False
                        has_prev_vel[idle_ids] = False
                        q_sim[idle_ids] = park_q
                        v_sim[idle_ids] = park_v
                        ws_sim[idle_ids] = 0.0

                    if next_clip >= num_clips and not bool((assigned >= 0).any().item()):
                        break

            current = {"s": s_flat, "f": f_cur, "a_prev": a_prev, "xi": xi_zero}

        torch.cuda.synchronize(device)
        g1_stats = sim.read_stats()
    finally:
        sim.close()

    free_after, total_mem = torch.cuda.mem_get_info(device)
    eval_s = time.perf_counter() - t_eval_start
    peak_torch_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    used_cuda_gb = (total_mem - free_after) / (1024.0**3)
    peak_vram_gb = max(peak_torch_gb, used_cuda_gb)

    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = (clip_failed_cnt[:num_clips] > 0).cpu().numpy()
    ori_bad = clip_ori_bad_cnt[:num_clips].cpu().numpy()
    clip_mpjpe_m = clip_l_mpjpe_sum[:num_clips].cpu().numpy() / np.maximum(steps, 1)
    clip_sc_steps = clip_sc_cnt[:num_clips].cpu().numpy()
    clip_sc = clip_sc_steps > 0
    clip_lens = motion.clip_len.cpu().numpy()

    max_steps_per_clip = clip_lens - 1
    max_returns = max_steps_per_clip.astype(np.float64) * MAX_STEP_REWARD
    norm_returns = returns / max_returns

    n_failed = int(failed.sum())
    strict_ok = (~failed) & (ori_bad <= STRICT_ORI_MAX_BAD_STEPS)

    q_vals = np.quantile(norm_returns, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    worst_idx = np.argsort(norm_returns, kind="stable")[: min(10, num_clips)]
    worst10 = [
        {
            "name": str(motion.names[int(i)]),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "failed": bool(failed[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
        }
        for i in worst_idx
    ]
    failed_idx = np.where(failed)[0]
    if failed_idx.size > 0:
        failed_idx = failed_idx[np.argsort(norm_returns[failed_idx], kind="stable")][:250]
    failed_clips_list = [
        {
            "clip_idx": int(i),
            "name": str(motion.names[int(i)]),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
            "ori_bad_steps": int(ori_bad[int(i)]),
            "sc_steps": int(clip_sc_steps[int(i)]),
        }
        for i in failed_idx
    ]

    denom_steps = max(float(tot_steps.item()), 1.0)
    denom_acc = max(float(tot_acc_steps.item()), 1.0)
    e_ori_body_rad = float(tot_ori_body.item()) / denom_steps
    e_ori_root_rad = float(tot_ori_root.item()) / denom_steps

    result: dict[str, Any] = {
        # Coverage & stability
        "n_clips": int(num_clips),
        "n_failed": n_failed,
        "success_rate_pct": round(100.0 * (1.0 - n_failed / num_clips), 4),
        "strict_success_rate_pct": round(100.0 * float(strict_ok.mean()), 4),
        "alive_frac_pct": round(100.0 * float(steps.sum()) / float(max_steps_per_clip.sum()), 4),
        "self_contact_rate_pct": round(100.0 * float(tot_sc_steps.item()) / denom_steps, 4),
        "self_contact_pairs_per_step": round(float(tot_sc_pairs.item()) / denom_steps, 5),
        "clips_with_self_contact_pct": round(100.0 * float(clip_sc.mean()), 4),
        # Tracking return & tail distribution
        "norm_return": round(float(norm_returns.mean()), 6),
        "norm_return_framew": round(float(returns.sum() / max_returns.sum()), 6),
        "ret_min": round(float(q_vals[0]), 6),
        "ret_p1": round(float(q_vals[1]), 6),
        "ret_p5": round(float(q_vals[2]), 6),
        "ret_p10": round(float(q_vals[3]), 6),
        "ret_median": round(float(q_vals[4]), 6),
        "ret_p90": round(float(q_vals[5]), 6),
        "worst10_clips": worst10,
        "failed_clips": failed_clips_list,
        # Kinematics & deployment smoothness (14 TRACKED_BODIES)
        "E_g_mpjpe_mm": round(float(tot_g_mpjpe.item()) / denom_steps * 1000.0, 3),
        "E_mpjpe_mm": round(float(tot_l_mpjpe.item()) / denom_steps * 1000.0, 3),
        "jerr_rad": round(float(tot_jerr_l1.item()) / denom_steps, 5),
        "jerr_l2_rad": round(float(tot_jerr_l2.item()) / denom_steps, 5),
        "E_ori_body_rad": round(e_ori_body_rad, 5),
        "E_ori_body_deg": round(math.degrees(e_ori_body_rad), 4),
        "E_ori_root_deg": round(math.degrees(e_ori_root_rad), 4),
        "E_vel_mps": round(float(tot_vel.item()) / denom_steps, 5),
        "E_acc_mps2": round(float(tot_acc.item()) / denom_acc, 5),
        "action_rate": round(float(tot_act_rate.item()) / denom_steps, 5),
        "joint_limit_viol_rate_pct": round(100.0 * float(tot_jlim_viol.item()) / denom_steps, 4),
        "torque_sat_rate_pct": round(100.0 * float(tot_torque_sat.item()) / denom_steps, 4),
        # Runtime & metadata (matching eval_bones_unified.py + G1CUDA engine audit)
        "engine": "g1cuda",
        "g1_model": str(g1_model.resolve()),
        "g1_dt": float(dt),
        "g1_substeps": int(substeps),
        "g1_max_iters": int(max_iters),
        "g1_stats": g1_stats,
        "eval_s": round(eval_s, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "policy_type": adapter.policy_type,
        "policy_mode": adapter.policy_mode,
        "resolved_policy_mode": adapter.resolved_policy_mode,
        "actor_key": adapter.actor_key,
        "deployable_verified": adapter.deployable_verified,
        "uses_residual_action": adapter.uses_residual_action,
        "self_collision_physics": False,
        "self_contact_probe_enabled": bool(enable_self_contact_probe),
        "num_envs": num_envs,
        "refill_every": int(refill_every),
        "total_active_steps": int(round(denom_steps)),
        "vector_steps": int(step_idx),
    }

    per_clip = {
        motion.names[i]: {
            "norm_return": round(float(norm_returns[i]), 6),
            "steps": int(steps[i]),
            "clip_len": int(clip_lens[i]),
            "failed": bool(failed[i]),
            "strict_success": bool(strict_ok[i]),
            "ori_bad_steps": int(ori_bad[i]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[i] * 1000.0), 3),
            "has_self_contact": bool(clip_sc[i]),
        }
        for i in range(num_clips)
    }
    return result, per_clip


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified Full-129k Strict Deterministic G1CUDA Evaluator (11 methods x 4 datasets)."
    )
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path, help="Checkpoint file (.pt, .pkl, or .npz)")
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument(
        "--motion-pt",
        default=None,
        help="Explicit compact .pt library or CSV directory (overrides --dataset)",
    )
    ap.add_argument(
        "--subset",
        type=int,
        default=0,
        help="0 = ALL clips; >0 = deterministic length-stratified subset of N clips",
    )
    ap.add_argument(
        "--num-envs",
        type=int,
        default=16384,
        help="Max parallel G1CUDA worlds (auto-capped to min(num_envs, num_clips))",
    )
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument(
        "--g1-model",
        type=Path,
        default=DEFAULT_G1_MODEL,
        help="Baked G1Cuda model binary (default: baked/g1_supermimic.bin)",
    )
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument(
        "--sc-bin",
        type=Path,
        default=DEFAULT_SC_BIN,
        help="Baked capsule self-collision binary for passive SC probe (default: baked/g1_capsules_sm.bin)",
    )
    ap.add_argument(
        "--no-self-contact-probe",
        action="store_true",
        default=False,
        help="Disable GPU capsule self-contact probe",
    )
    ap.add_argument(
        "--refill-every",
        type=int,
        default=0,
        help="Clip-recycling check cadence in steps (0 = auto: 1 for <=256 clips, 10 for >256)",
    )
    ap.add_argument("--out", "--out-json", dest="out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--save-per-clip", action="store_true", help="Include full per_clip dict in JSON")
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=None)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--compile", dest="compile", action="store_true", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--allow-non-deployable", action="store_true", default=False)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    t_total = time.perf_counter()
    ckpt_path = args.ckpt.resolve()
    if not (ckpt_path.is_file() or (args.method == "nablapo_latest" and ckpt_path.is_dir())):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    temp_files: list[Path] = []
    env = None
    try:
        motion_files, num_clips = resolve_motion_files(
            args.dataset, args.motion_pt, int(args.subset), temp_files
        )
        num_envs = min(int(args.num_envs), num_clips)
        if num_envs <= 0:
            raise ValueError(f"Invalid num_envs={num_envs} for num_clips={num_clips}")

        compile_mdp = True if args.compile is None else bool(args.compile)
        refill_every = (1 if num_clips <= 256 else 10) if args.refill_every <= 0 else int(args.refill_every)

        # Build exact Uni-SuperMimic MDP / MotionLib / Kinematics with tiny 1-env backend (zero MJWarp VRAM waste!)
        env, _scene_xml = build_eval_env(
            motion_files,
            1,
            method=args.method,
            ckpt_path=ckpt_path,
            device_str=args.device,
            compile_mdp=compile_mdp,
            self_collision_physics=False,
            temp_files=temp_files,
        )
        device = torch.device(env.device)
        mdp = cast(MDP, env.supermimic_mdp)
        shim = _G1CudaEvalEnvShim(mdp, num_envs=num_envs, device=device, compile_mdp=compile_mdp)

        adapter = build_adapter(
            cast(Any, shim),
            args.method,
            ckpt_path,
            args.policy_mode,
            device,
            residual_action_override=args.residual_action,
            allow_non_deployable=args.allow_non_deployable,
        )

        result, per_clip = run_g1cuda_unified_evaluation(
            mdp,
            adapter,
            num_envs=num_envs,
            device=device,
            g1_model=args.g1_model.resolve(),
            dt=args.g1_dt,
            substeps=args.g1_substeps,
            max_iters=args.g1_max_iters,
            refill_every=refill_every,
            compile_metrics=compile_mdp,
            enable_self_contact_probe=not args.no_self_contact_probe,
            sc_bin=args.sc_bin.resolve(),
        )
        result["method"] = args.method
        result["dataset"] = args.dataset if args.motion_pt is None else str(args.motion_pt)
        result["subset"] = int(args.subset)
        result["ckpt"] = str(ckpt_path)
        result["total_s"] = round(time.perf_counter() - t_total, 3)

        if args.save_per_clip:
            result["per_clip"] = per_clip

        # Auto-attach exact 129,420 intersection summary whenever evaluating full 129,514 or 129,487 store
        audit_diff_p = GSAC_ROOT / "results" / "bones_seed_129514_vs_129487_audit.json"
        if num_clips in (129514, 129487) and audit_diff_p.is_file():
            ad = json.loads(audit_diff_p.read_text(encoding="utf-8"))
            excl_set = set(ad["only_in_official_129514_clips"] if num_clips == 129514 else ad["only_in_unisupermimic_129487_clips"])
            inter_items = [v for k, v in per_clip.items() if k not in excl_set]
            diff_items = [(k, v) for k, v in per_clip.items() if k in excl_set]
            if len(inter_items) == 129420:
                ir = np.array([v["norm_return"] for v in inter_items], dtype=np.float64)
                ifail = np.array([v["failed"] for v in inter_items], dtype=bool)
                ist = np.array([v["strict_success"] for v in inter_items], dtype=bool)
                iq = np.quantile(ir, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
                result["intersection_129420"] = {
                    "n_clips": len(inter_items),
                    "n_failed": int(ifail.sum()),
                    "success_rate_pct": round(100.0 * (1.0 - float(ifail.mean())), 4),
                    "strict_success_rate_pct": round(100.0 * float(ist.mean()), 4),
                    "norm_return": round(float(ir.mean()), 6),
                    "ret_min": round(float(iq[0]), 6),
                    "ret_p1": round(float(iq[1]), 6),
                    "ret_p5": round(float(iq[2]), 6),
                    "ret_p10": round(float(iq[3]), 6),
                    "ret_median": round(float(iq[4]), 6),
                    "ret_p90": round(float(iq[5]), 6),
                    "mean_clip_mpjpe_mm": round(float(np.mean([v["mean_mpjpe_mm"] for v in inter_items])), 3),
                    "clips_with_self_contact_pct": round(100.0 * float(np.mean([v["has_self_contact"] for v in inter_items])), 4),
                }
                result["diff_only_subset"] = {
                    "label": "only_in_129514_94" if num_clips == 129514 else "only_in_129487_67",
                    "n_clips": len(diff_items),
                    "n_failed": int(sum(1 for _, v in diff_items if v["failed"])),
                    "norm_return": round(float(np.mean([v["norm_return"] for _, v in diff_items])), 6) if diff_items else None,
                    "failed_names": [k for k, v in diff_items if v["failed"]],
                }

        if args.out is not None:
            _atomic_write_json(args.out.resolve(), result)

        summary = {k: v for k, v in result.items() if k != "per_clip"}
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if env is not None:
            with torch.inference_mode():
                env.close()
                cast(Any, env.backend).close()
        for tf in temp_files:
            tf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
