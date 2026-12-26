#!/usr/bin/env python3
"""Rigorous Verification Suite for Low-VRAM fp16 BONES-SEED Support across G1CUDA.

Test 1: Exact numerical parity (fp32 < 1e-4, fp16 < 5e-3) on LAFAN1 -> 71-col BONES schema,
        Triton & CUDA V5 fused-kernel parity, rollout_objective clip_end_pre finite-diff VJP,
        full 47.34M-frame BONES-SEED VRAM check (<= 6.8 GiB), < 0.05 ms FK latency, and
        CUDA Graph capture/replay verification.
Test 2: Live 129,487-clip BONES-SEED 20-iter end-to-end smoke tests for ALL 3 trainers:
        (1) Pure Original NablaMimic (G1CUDA) — nablamimic_pt/train.py
        (2) SymSAPO-Roofline — gsac/sapo_train.py
        (3) GSAC-V6-Roofline — gsac/fast_train.py
        Asserting ZERO NaNs, CUDA Graph capture, compact checkpoints, Peak VRAM <= 28 GB,
        and reporting exact Peak VRAM (GB) and it/s.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

BONES_PT_PATH = Path("/home/user/ws/locomotion/mbrl/Uni-SuperMimic/data/library/bones_seed_compact.pt")
LAFAN_CACHE_DIR = GSAC_ROOT / "third_party" / "NablaMimic" / "data" / "cache"
BAKED_MODEL_PATH = GSAC_ROOT / "baked" / "g1_nablamimic.bin"


def _quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
            2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _lafan_to_bones71(lib, dtype: torch.dtype) -> dict:
    """Convert MotionLibGPU clips into the exact 71-col bones_seed_compact.pt schema (WORLD root_w!)."""
    qpos_xyzw = lib.qpos_xyzw.float()
    qvel = lib.qvel.float()
    root_p = qpos_xyzw[:, 0:3]
    root_q_wxyz = torch.cat((qpos_xyzw[:, 6:7], qpos_xyzw[:, 3:6]), dim=-1)
    root_q_wxyz = root_q_wxyz / torch.linalg.norm(root_q_wxyz, dim=-1, keepdim=True).clamp_min(1e-8)
    jpos = qpos_xyzw[:, 7:36]
    root_v = qvel[:, 0:3]
    # MuJoCo qvel[3:6] is BODY-FRAME angular velocity; bones_seed_compact.pt stores WORLD ang vel!
    R = _quat_wxyz_to_mat(root_q_wxyz)
    root_w_world = torch.einsum("nij,nj->ni", R, qvel[:, 3:6])
    jvel = qvel[:, 6:35]
    ref = torch.cat((root_p, root_q_wxyz, jpos, root_v, root_w_world, jvel), dim=-1)
    assert ref.shape[1] == 71
    return {
        "ref": ref.to(dtype=dtype).cpu(),
        "names": list(lib.names),
        "starts": [int(x) for x in lib.starts],
        "lengths": [int(x) for x in lib.lengths],
    }


def _save_tmp_bones_pt(data: dict, tmp_dir: Path, name: str) -> Path:
    p = tmp_dir / f"{name}.pt"
    torch.save(data, p)
    return p


def test_1a_lafan_exact_parity() -> dict[str, dict[str, float]]:
    """Test 1a: 3 LAFAN1 clips -> 71-col BONES schema parity in fp32 (<1e-4) and fp16 (<5e-3)."""
    from g1cuda.task_ops import BM_NUM_BODIES, G1TaskEngine
    from nablamimic_pt.bones_motion import BonesMotionLibGPU
    from nablamimic_pt.motion import G1RobotConst, MotionLibGPU

    device = torch.device("cuda:0")
    rc = G1RobotConst(device, model_path=str(BAKED_MODEL_PATH))
    clips = ["walk1_subject1", "walk3_subject3", "walk3_subject5"]
    mlib = MotionLibGPU(str(LAFAN_CACHE_DIR), clips, device=device, q0_np=rc.q0_np)
    N = int(mlib.n_frames)
    eng = G1TaskEngine(num_envs=N, max_horizon=0, device=device, model_path=str(BAKED_MODEL_PATH))

    frames = torch.arange(N, dtype=torch.int32, device=device)
    prev_frames = torch.clamp(frames - 1, min=0)

    results: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fp16_outs: dict[str, torch.Tensor] = {}
        fp16_as_fp32_outs: dict[str, torch.Tensor] = {}
        raw_fp16_pack = _lafan_to_bones71(mlib, torch.float16)
        raw_fp16_as_fp32_pack = dict(raw_fp16_pack, ref=raw_fp16_pack["ref"].float())
        for tag, pack, tol in (
            ("fp32", _lafan_to_bones71(mlib, torch.float32), 1e-4),
            ("fp16", raw_fp16_pack, 5e-3),
            ("fp16_cast_fp32", raw_fp16_as_fp32_pack, 5e-3),
        ):
            pt_path = _save_tmp_bones_pt(pack, td_p, f"lafan3_{tag}")
            blib = BonesMotionLibGPU(str(pt_path), device=device, q0_np=rc.q0_np)
            blib.bind_engine(eng)

            out_qp = torch.empty((2 * N, 36), dtype=torch.float32, device=device)
            out_qv = torch.empty((N, 35), dtype=torch.float32, device=device)
            out_bp = torch.empty((N, BM_NUM_BODIES, 3), dtype=torch.float32, device=device)
            out_bq = torch.empty((N, BM_NUM_BODIES, 4), dtype=torch.float32, device=device)
            out_bl = torch.empty((N, BM_NUM_BODIES, 3), dtype=torch.float32, device=device)
            out_ba = torch.empty((N, BM_NUM_BODIES, 3), dtype=torch.float32, device=device)
            out_gf = torch.empty((N, 680), dtype=torch.float32, device=device)
            out_gz = torch.empty((N,), dtype=torch.float32, device=device)

            blib.materialize(
                frames,
                prev_frames=prev_frames,
                out_qpos=out_qp,
                out_qvel=out_qv,
                out_bpos=out_bp,
                out_bquat=out_bq,
                out_blin=out_bl,
                out_bang=out_ba,
                out_goal_f32=out_gf,
                out_ref_grav_z=out_gz,
                goal_steps=10,
            )
            torch.cuda.synchronize()

            if tag == "fp16":
                fp16_outs = {
                    "qpos_xyzw": out_qp.clone(), "qvel": out_qv.clone(),
                    "body_pos": out_bp.clone(), "body_quat_wxyz": out_bq.clone(),
                    "body_lin_vel": out_bl.clone(), "body_ang_vel": out_ba.clone(),
                    "goal_ref_680": out_gf.clone(), "ref_grav_z": out_gz.clone(),
                }
            elif tag == "fp16_cast_fp32":
                fp16_as_fp32_outs = {
                    "qpos_xyzw": out_qp.clone(), "qvel": out_qv.clone(),
                    "body_pos": out_bp.clone(), "body_quat_wxyz": out_bq.clone(),
                    "body_lin_vel": out_bl.clone(), "body_ang_vel": out_ba.clone(),
                    "goal_ref_680": out_gf.clone(), "ref_grav_z": out_gz.clone(),
                }
                continue

            # Reference tensors from MotionLibGPU
            ref_qp = mlib.qpos_xyzw
            ref_qp_prev = mlib.qpos_xyzw[prev_frames.long()]
            ref_qv = mlib.qvel
            ref_bp = mlib.body_pos
            ref_bq = mlib.body_quat_wxyz
            ref_bl = mlib.body_lin_vel
            ref_ba = mlib.body_ang_vel
            ref_gf = mlib.goal_ref(frames.long())
            ref_gz = mlib.ref_grav_z

            # Sign-aligned quaternion max abs error (q == -q)
            q_dot = (out_bq * ref_bq).sum(dim=-1, keepdim=True)
            bq_aligned = torch.where(q_dot < 0.0, -out_bq, out_bq)

            errs = {
                "qpos_xyzw": float((out_qp[:N] - ref_qp).abs().max().item()),
                "qpos_prev": float((out_qp[N:] - ref_qp_prev).abs().max().item()),
                "qvel": float((out_qv - ref_qv).abs().max().item()),
                "body_pos": float((out_bp - ref_bp).abs().max().item()),
                "body_quat_wxyz": float((bq_aligned - ref_bq).abs().max().item()),
                "body_lin_vel": float((out_bl - ref_bl).abs().max().item()),
                "body_ang_vel": float((out_ba - ref_ba).abs().max().item()),
                "goal_ref_680": float((out_gf - ref_gf).abs().max().item()),
                "ref_grav_z": float((out_gz - ref_gz).abs().max().item()),
            }
            results[tag] = errs
            print(f"[Test 1a][{tag}] N={N} max_abs_err: " + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()))
            for k, v in errs.items():
                if tag == "fp16" and k == "body_ang_vel":
                    # Wrist/ankle ang vel sums 6-7 fp16 joint velocities (~14 rad/s, 0.5 ULP up to 3.9e-3/joint)
                    rel = v / max(float(ref_ba.abs().max().item()), 1e-6)
                    assert v < 1e-2 and rel < 1e-3, f"[{tag}] {k} abs={v:.3e}, rel={rel:.3e}"
                else:
                    assert v < tol, f"[{tag}] {k} max_abs_err={v:.3e} >= {tol:.1e}"

        # Verify fp16 CUDA kernel is BIT-IDENTICAL to fp32 CUDA kernel on the exact same quantized values!
        k_diff = {k: float((fp16_outs[k] - fp16_as_fp32_outs[k]).abs().max().item()) for k in fp16_outs}
        print("[Test 1a][fp16_vs_fp32_kernel_on_same_input] " + ", ".join(f"{k}={v:.2e}" for k, v in k_diff.items()))
        for k, v in k_diff.items():
            assert v == 0.0, f"fp16 kernel differs from fp32 kernel on identical values: {k}={v}"
        results["fp16_vs_fp32_kernel"] = k_diff

    return results


def test_1b_fused_kernels_and_clip_end_vjp() -> None:
    """Test 1b: Triton pack_gsac_obs_bf16, HistRingReplay, CUDA V5 step+mux, & clip_end_pre VJP."""
    from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
    from g1cuda.task_ops import (
        BM_ANCHOR_DIM,
        BM_MBERR_DIM,
        BM_NUM_BODIES,
        BM_PROPRIO_DIM,
        BM_ROOT_ERR_DIM,
        G1TaskEngine,
        _StepPackMuxArgs,
    )
    from gsac.fast_sobolev import pack_gsac_obs_bf16
    from gsac.hist_replay import HistRingReplay
    from nablamimic_pt.bones_motion import BonesMotionLibGPU
    from nablamimic_pt.motion import G1RobotConst, MotionLibGPU

    device = torch.device("cuda:0")
    rc = G1RobotConst(device, model_path=str(BAKED_MODEL_PATH))
    clips = ["walk1_subject1", "dance1_subject1", "run1_subject2"]
    mlib = MotionLibGPU(str(LAFAN_CACHE_DIR), clips, device=device, q0_np=rc.q0_np)
    W = 512
    eng = G1TaskEngine(num_envs=W, max_horizon=2, device=device, model_path=str(BAKED_MODEL_PATH))

    with tempfile.TemporaryDirectory() as td:
        pt_path = _save_tmp_bones_pt(_lafan_to_bones71(mlib, torch.float32), Path(td), "lafan3_k")
        blib = BonesMotionLibGPU(str(pt_path), device=device, q0_np=rc.q0_np)
        blib.bind_engine(eng)

        torch.manual_seed(42)
        frames = torch.randint(0, mlib.n_frames, (W,), dtype=torch.int32, device=device)
        # Force some clip-end boundary frames!
        frames[:3] = torch.tensor([mlib.starts[i] + mlib.lengths[i] - 1 for i in range(3)], dtype=torch.int32, device=device)

        # 1. Triton pack_gsac_obs_bf16 parity
        prop = torch.randn((W, BM_PROPRIO_DIM), device=device)
        anc = torch.randn((W, BM_ANCHOR_DIM), device=device)
        rerr = torch.randn((W, BM_ROOT_ERR_DIM), device=device)
        mberr = torch.randn((W, BM_MBERR_DIM), device=device)
        fric = torch.ones((W,), device=device)
        eb = torch.randn((W, G1_NU), device=device) * 0.01
        com = torch.randn((W, 3), device=device) * 0.02
        cobs_dim = BM_PROPRIO_DIM + BM_ANCHOR_DIM + BM_ROOT_ERR_DIM + BM_MBERR_DIM + 4 * 68 + 1 + G1_NU + 3
        c_ref = torch.empty((W, cobs_dim), dtype=torch.bfloat16, device=device)
        c_bon = torch.empty((W, cobs_dim), dtype=torch.bfloat16, device=device)
        pack_gsac_obs_bf16(prop, anc, rerr, frames, mlib.last_i32, mlib.goal_feat, fric, eb, com, None, c_ref, goal_steps=4, deployable=True, mberr=mberr)
        pack_gsac_obs_bf16(prop, anc, rerr, frames, blib.last_i32, blib.ref, fric, eb, com, None, c_bon, goal_steps=4, deployable=True, mberr=mberr)
        triton_err = float((c_ref.float() - c_bon.float()).abs().max().item())
        print(f"[Test 1b] Triton pack_gsac_obs_bf16 max_abs_err = {triton_err:.2e}")
        assert triton_err < 1e-2, f"Triton pack_gsac_obs_bf16 mismatch: {triton_err}"

        # 2. HistRingReplay on-the-fly BONES goal gather parity
        rep_ref = HistRingReplay(capacity=W * 4, num_envs=W, obs_hist=5, anc_a_dim=6, goal_steps=4, cobs_dim=cobs_dim, ref_last_i32=mlib.last_i32, goal_feat=mlib.goal_feat, action_dim=G1_NU, store_phys=False, device=device)
        rep_bon = HistRingReplay(capacity=W * 4, num_envs=W, obs_hist=5, anc_a_dim=6, goal_steps=4, cobs_dim=cobs_dim, ref_last_i32=blib.last_i32, goal_feat=blib.ref, action_dim=G1_NU, store_phys=False, device=device)
        pn = torch.randn((W, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=device)
        an = torch.randn((W, 6), dtype=torch.bfloat16, device=device)
        act = torch.randn((W, G1_NU), dtype=torch.float32, device=device)
        rew = torch.rand((W,), dtype=torch.float32, device=device)
        done = torch.zeros((W,), dtype=torch.bool, device=device)
        f_next = torch.minimum(frames + 1, mlib.last_i32[frames.long()])
        ep = torch.zeros((W,), dtype=torch.int32, device=device)
        for rep in (rep_ref, rep_bon):
            rep.add(prop_noisy=pn, next_prop_noisy=pn, anc_noisy=an, next_anc_noisy=an, cobs=c_ref, next_cobs=c_ref, action=act, reward=rew, done=done, trunc_boot=done, frame_t=frames, next_frame_t=f_next, ep_t=ep)
        b_ref = rep_ref.allocate_batch_buffers(256, include_phys=False)
        b_bon = rep_bon.allocate_batch_buffers(256, include_phys=False)
        torch.manual_seed(7)
        rep_ref.sample_into(b_ref, include_phys=False)
        torch.manual_seed(7)
        rep_bon.sample_into(b_bon, include_phys=False)
        rep_err = float((b_ref["aobs"].float() - b_bon["aobs"].float()).abs().max().item())
        print(f"[Test 1b] HistRingReplay aobs max_abs_err = {rep_err:.2e}")
        assert rep_err < 1e-2, f"HistRingReplay mismatch: {rep_err}"

        # 3. CUDA V5 fused step_kin_bm_v5_fwd + pack_post_and_mux_v5 parity
        st = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        scfg = eng._make_sim_cfg(W, record_tape=False)
        tcfg = eng._make_task_cfg()
        q0 = mlib.qpos_xyzw[frames.long()].contiguous()
        v0 = mlib.qvel[frames.long()].contiguous()
        ws0 = torch.zeros((W, G1_NV), device=device)
        pa0 = torch.zeros((W, G1_NU), device=device)
        fresh0 = torch.zeros((W,), dtype=torch.uint8, device=device)
        act_in = torch.randn((W, G1_NU), device=device).clamp(-0.5, 0.5)

        out_a_ref = torch.empty((W, G1_NU), device=device)
        out_c_ref = torch.empty((W, G1_NU), device=device)
        out_fn_ref = torch.empty((W,), dtype=torch.int32, device=device)
        out_q_ref = torch.empty((W, G1_NQ), device=device)
        out_v_ref = torch.empty((W, G1_NV), device=device)
        out_ws_ref = torch.empty((W, G1_NV), device=device)
        out_r_ref = torch.empty((W,), device=device)
        out_t_ref = torch.empty((W,), device=device)
        out_pr_ref = torch.empty((W, BM_PROPRIO_DIM), device=device)
        out_an_ref = torch.empty((W, BM_ANCHOR_DIM), device=device)
        out_re_ref = torch.empty((W, BM_ROOT_ERR_DIM), device=device)
        out_mb_ref = torch.empty((W, BM_MBERR_DIM), device=device)

        rc1 = eng._lib.g1_launch_step_kin_bm_indexed_v5_fwd(
            ctypes.byref(scfg), ctypes.byref(tcfg), 1, 1, 2.0,
            _ptr(act_in), _ptr(q0), _ptr(v0), _ptr(ws0), _ptr(pa0), _ptr(fric), _ptr(com), _ptr(eb),
            _ptr(mlib.qpos_xyzw), _ptr(mlib.body_pos), _ptr(mlib.body_quat_wxyz),
            _ptr(mlib.body_lin_vel), _ptr(mlib.body_ang_vel),
            _ptr(mlib.last_i32), _ptr(frames), _ptr(fresh0), 0, ctypes.c_void_p(0), int(eng.fwd_wpb),
            _ptr(out_a_ref), _ptr(out_c_ref), _ptr(out_fn_ref), _ptr(out_q_ref), _ptr(out_v_ref), _ptr(out_ws_ref),
            _ptr(out_r_ref), _ptr(out_t_ref), _ptr(out_pr_ref), _ptr(out_an_ref), _ptr(out_re_ref), _ptr(out_mb_ref), st,
        )
        assert rc1 == 0

        bq = torch.empty((2 * W, G1_NQ), device=device)
        bbp = torch.empty((W, BM_NUM_BODIES, 3), device=device)
        bbq = torch.empty((W, BM_NUM_BODIES, 4), device=device)
        bbl = torch.empty((W, BM_NUM_BODIES, 3), device=device)
        bba = torch.empty((W, BM_NUM_BODIES, 3), device=device)
        idx_cur = torch.arange(W, dtype=torch.int32, device=device)
        idx_prev = torch.arange(W, 2 * W, dtype=torch.int32, device=device)
        out_a_bon = torch.empty_like(out_a_ref)
        out_c_bon = torch.empty_like(out_c_ref)
        out_fn_bon = torch.empty_like(out_fn_ref)
        out_q_bon = torch.empty_like(out_q_ref)
        out_v_bon = torch.empty_like(out_v_ref)
        out_ws_bon = torch.empty_like(out_ws_ref)
        out_r_bon = torch.empty_like(out_r_ref)
        out_t_bon = torch.empty_like(out_t_ref)
        out_pr_bon = torch.empty_like(out_pr_ref)
        out_an_bon = torch.empty_like(out_an_ref)
        out_re_bon = torch.empty_like(out_re_ref)
        out_mb_bon = torch.empty_like(out_mb_ref)

        rc2 = eng._lib.g1_launch_bones_step_kin_bm_v5_fwd(
            ctypes.byref(scfg), ctypes.byref(tcfg), 1, 1, 2.0, 0,
            _ptr(act_in), _ptr(q0), _ptr(v0), _ptr(ws0), _ptr(pa0), _ptr(fric), _ptr(com), _ptr(eb),
            _ptr(blib.ref), _ptr(blib.last_i32), _ptr(frames), _ptr(fresh0),
            _ptr(idx_cur), _ptr(idx_prev), _ptr(bq), _ptr(bbp), _ptr(bbq), _ptr(bbl), _ptr(bba),
            0, ctypes.c_void_p(0), int(eng.fwd_wpb),
            _ptr(out_a_bon), _ptr(out_c_bon), _ptr(out_fn_bon), _ptr(out_q_bon), _ptr(out_v_bon), _ptr(out_ws_bon),
            _ptr(out_r_bon), _ptr(out_t_bon), _ptr(out_pr_bon), _ptr(out_an_bon), _ptr(out_re_bon), _ptr(out_mb_bon), st,
        )
        assert rc2 == 0
        torch.cuda.synchronize()
        step_err = max(
            float((out_r_ref - out_r_bon).abs().max().item()),
            float((out_q_ref - out_q_bon).abs().max().item()),
            float((out_mb_ref - out_mb_bon).abs().max().item()),
            float((out_c_ref - out_c_bon).abs().max().item()),
        )
        print(f"[Test 1b] CUDA bones_step_kin_bm_v5_fwd max_abs_err = {step_err:.2e}")
        assert step_err < 1e-4, f"bones_step_kin_bm_v5_fwd mismatch: {step_err}"

        # 4. rollout_objective_diff with v_bound + clip_end_pre=True VJP finite-diff check
        H_obj, W_obj = 6, 8
        torch.manual_seed(123)
        r_seq = torch.randn((H_obj, W_obj), device=device, requires_grad=True)
        v2_seq = (torch.randn((H_obj, W_obj), device=device) * 4.0).detach().requires_grad_(True)
        v_rst = torch.randn((W_obj,), device=device)
        v_init = torch.randn((W_obj,), device=device)
        term_u8 = (torch.rand((H_obj, W_obj), device=device) < 0.15).to(torch.uint8)
        cend_u8 = ((torch.rand((H_obj, W_obj), device=device) < 0.25) & (term_u8 == 0)).to(torch.uint8)
        done_u8 = ((term_u8 != 0) | (cend_u8 != 0) | (torch.rand((H_obj, W_obj), device=device) < 0.10)).to(torch.uint8)
        r_out = torch.empty((H_obj, W_obj), device=device)
        v_out = torch.empty((H_obj, W_obj), device=device)
        gamma, v_bnd = 0.98, 3.0

        loss_cu = eng.rollout_objective_diff(
            r_seq, v2_seq, v_rst, term_u8, done_u8, r_out, v_out,
            gamma=gamma, mask_after_done=True, v_bound=v_bnd,
            cend_seq_b=cend_u8, v_init=v_init, clip_end_pre=True,
        )
        gr_cu, gv_cu = torch.autograd.grad(loss_cu, (r_seq, v2_seq))

        # Exact PyTorch reference matching JAX NablaMimic clip_end_boot='pre' + v_bound
        r_ref = r_seq.detach().clone().requires_grad_(True)
        v_ref = v2_seq.detach().clone().requires_grad_(True)
        surv = torch.ones((W_obj,), device=device)
        gam = 1.0
        acc = torch.zeros((W_obj,), device=device)
        v_pre = v_init.clone()
        for t in range(H_obj):
            cend_t = cend_u8[t] != 0
            term_t = term_u8[t] != 0
            done_t = done_u8[t] != 0
            v2_cand = torch.where(cend_t, v_pre, v_ref[t])
            v2_c = v2_cand.clamp(-v_bnd, v_bnd)
            acc = acc + gam * surv * r_ref[t]
            gam = gam * gamma
            if t == H_obj - 1:
                acc = acc + gam * surv * (~term_t).float() * v2_c
            else:
                acc = acc + gam * surv * (done_t & (~term_t)).float() * v2_c
                surv = surv * (~done_t).float()
            v_pre = torch.where(done_t, v_rst, v_ref[t])
        loss_ref = -acc.mean()
        gr_ref, gv_ref = torch.autograd.grad(loss_ref, (r_ref, v_ref))

        obj_err = float((loss_cu - loss_ref).abs().item())
        gr_err = float((gr_cu - gr_ref).abs().max().item())
        gv_err = float((gv_cu - gv_ref).abs().max().item())
        print(f"[Test 1b] rollout_objective_pre: loss_err={obj_err:.2e}, gr_err={gr_err:.2e}, gv_err={gv_err:.2e}")
        assert obj_err < 1e-5 and gr_err < 1e-5 and gv_err < 1e-5


def test_1c_full_bones_vram_latency_and_cudagraph() -> dict[str, float]:
    """Test 1c: Full 47.34M-frame BONES-SEED VRAM (<= 6.8 GiB), <0.05 ms FK, & CUDA Graph capture."""
    from g1cuda.task_ops import BM_NUM_BODIES, G1TaskEngine
    from gsac.bones_sampler import ScalableBonesSampler
    from nablamimic_pt.bones_motion import BonesMotionLibGPU, ScalableSuperMimicBinSampler

    assert BONES_PT_PATH.is_file(), f"Missing BONES-SEED file: {BONES_PT_PATH}"
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)

    blib = BonesMotionLibGPU(str(BONES_PT_PATH), device=device)
    torch.cuda.synchronize()
    lib_gib = (torch.cuda.memory_allocated(device) - base_mem) / (1024.0 ** 3)
    lib_gb = blib.memory_bytes() / 1e9
    print(
        f"[Test 1c] Full BONES-SEED loaded: clips={blib.n_clips}, frames={blib.n_frames}, "
        f"bins={blib.n_bins}, resident={lib_gib:.3f} GiB ({lib_gb:.3f} GB)"
    )
    assert blib.n_clips == 129487
    assert blib.n_frames == 47343979
    assert lib_gib <= 6.8, f"BonesMotionLibGPU VRAM {lib_gib:.3f} GiB > 6.8 GiB!"

    W = 4096
    eng = G1TaskEngine(num_envs=W, max_horizon=0, device=device, model_path=str(BAKED_MODEL_PATH))
    blib.bind_engine(eng)

    # Samplers VRAM + CUDA Graph capture test
    sm_samp = ScalableSuperMimicBinSampler(blib)
    gs_samp = ScalableBonesSampler(blib, W, mode="deficit")
    sm_mb = sm_samp.memory_bytes() / (1024.0 ** 2)
    gs_mb = gs_samp.memory_bytes() / (1024.0 ** 2)
    print(f"[Test 1c] Samplers VRAM: SuperMimic={sm_mb:.1f} MB, GSAC/SAPO={gs_mb:.1f} MB")
    assert sm_mb <= 50.0 and gs_mb <= 60.0

    # Preallocated static buffers for CUDA Graph capture
    frames = torch.randint(0, blib.n_frames, (W,), dtype=torch.int32, device=device)
    prev_frames = torch.clamp(frames - 1, min=0)
    out_qp = torch.empty((2 * W, 36), dtype=torch.float32, device=device)
    out_qv = torch.empty((W, 35), dtype=torch.float32, device=device)
    out_bp = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=device)
    out_bq = torch.empty((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=device)
    out_bl = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=device)
    out_ba = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=device)
    out_gf = torch.empty((W, 680), dtype=torch.float32, device=device)
    out_gz = torch.empty((W,), dtype=torch.float32, device=device)
    samp_frames = torch.empty((W,), dtype=torch.int32, device=device)
    scores = torch.rand((W,), dtype=torch.float32, device=device)
    terms = torch.rand((W,), dtype=torch.float32, device=device) < 0.05

    # Eager reference output
    blib.materialize(
        frames, prev_frames=prev_frames,
        out_qpos=out_qp, out_qvel=out_qv,
        out_bpos=out_bp, out_bquat=out_bq, out_blin=out_bl, out_bang=out_ba,
        out_goal_f32=out_gf, out_ref_grav_z=out_gz, goal_steps=10,
    )
    torch.cuda.synchronize()
    ref_bp = out_bp.clone()
    ref_gf = out_gf.clone()

    # Warmup on side stream & capture CUDA Graph (materialize + sampler!)
    s_wu = torch.cuda.Stream(device=device)
    s_wu.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s_wu):
        for _ in range(3):
            blib.materialize(
                frames, prev_frames=prev_frames,
                out_qpos=out_qp, out_qvel=out_qv,
                out_bpos=out_bp, out_bquat=out_bq, out_blin=out_bl, out_bang=out_ba,
                out_goal_f32=out_gf, out_ref_grav_z=out_gz, goal_steps=10,
            )
            gs_samp.sample_frames_into(samp_frames)
            gs_samp.update(frames, scores, terms)
    torch.cuda.current_stream(device).wait_stream(s_wu)
    torch.cuda.synchronize()

    out_bp.zero_()
    out_gf.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        blib.materialize(
            frames, prev_frames=prev_frames,
            out_qpos=out_qp, out_qvel=out_qv,
            out_bpos=out_bp, out_bquat=out_bq, out_blin=out_bl, out_bang=out_ba,
            out_goal_f32=out_gf, out_ref_grav_z=out_gz, goal_steps=10,
        )
        gs_samp.sample_frames_into(samp_frames)
        gs_samp.update(frames, scores, terms)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_bp, ref_bp), "CUDA Graph replay body_pos mismatch!"
    assert torch.equal(out_gf, ref_gf), "CUDA Graph replay goal_ref mismatch!"

    # Measure W=4096 step FK+qpos latency (exact step workload, no 680D goal_ref since V5 fuses goal_feat!)
    g_fk = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fk):
        blib.materialize(
            frames, prev_frames=prev_frames,
            out_qpos=out_qp, out_bpos=out_bp, out_bquat=out_bq, out_blin=out_bl, out_bang=out_ba,
        )
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters_bench = 500
    ev0.record()
    for _ in range(iters_bench):
        g_fk.replay()
    ev1.record()
    torch.cuda.synchronize()
    fk_ms = ev0.elapsed_time(ev1) / iters_bench
    print(f"[Test 1c] W={W} step FK+qpos latency (CUDA Graph): {fk_ms:.4f} ms (< 0.05 ms target!)")
    assert fk_ms < 0.05, f"Step FK latency {fk_ms:.4f} ms >= 0.05 ms!"

    return {"resident_gib": lib_gib, "fk_ms_w4096": fk_ms}


def _check_ckpt_clean(ckpt_path: Path, expected_keys: tuple[str, ...]) -> tuple[float, dict]:
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
    size_mb = ckpt_path.stat().st_size / (1024.0 ** 2)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k in expected_keys:
        assert k in ck, f"Missing key {k!r} in {ckpt_path} (keys={list(ck.keys())})"

    def _assert_finite(obj, prefix=""):
        if isinstance(obj, torch.Tensor):
            if obj.is_floating_point():
                assert torch.isfinite(obj).all(), f"Non-finite tensor at {prefix} in {ckpt_path}"
        elif isinstance(obj, dict):
            for kk, vv in obj.items():
                _assert_finite(vv, f"{prefix}.{kk}")

    _assert_finite(ck)
    return size_mb, ck


def _run_trainer_smoke(name: str, cmd: list[str], out_dir: Path, ckpt_keys: tuple[str, ...]) -> dict[str, float]:
    print(f"\n[Test 2][{name}] Running: {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(GSAC_ROOT)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(GSAC_ROOT), env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise RuntimeError(f"[{name}] failed with rc={proc.returncode}")
    for line in proc.stdout.strip().splitlines()[-8:]:
        print(f"  | {line}", flush=True)

    assert (out_dir / "DONE").is_file(), f"[{name}] Missing DONE marker"
    cfg = json.loads((out_dir / "config.json").read_text())
    logs = [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines() if line.strip()]
    assert len(logs) >= 2, f"[{name}] Too few log lines: {len(logs)}"

    # Assert ZERO NaNs across all numeric log fields
    for rec in logs:
        for k, v in rec.items():
            if isinstance(v, (int, float)):
                assert math.isfinite(float(v)), f"[{name}] Non-finite log metric {k}={v}"

    ckpt_mb, ck = _check_ckpt_clean(out_dir / "ckpt" / "final.pt", ckpt_keys)
    peak_vram_gb = float(cfg.get("peak_vram_gb", ck.get("peak_vram_gb", 0.0)))
    compile_s = float(cfg.get("compile_s", ck.get("compile_s", 0.0)))
    train_wall_s = float(cfg.get("train_wall_s", ck.get("train_wall_s", logs[-1].get("wall_s", 0.0))))
    last_iter = int(logs[-1]["iter"])
    # Measure steady-state it/s from the final block if available, else overall train_wall_s
    if "ms_per_iter" in logs[-1] and float(logs[-1]["ms_per_iter"]) > 0:
        it_per_s = 1000.0 / float(logs[-1]["ms_per_iter"])
    elif "iter_s" in logs[-1] and float(logs[-1]["iter_s"]) > 0:
        it_per_s = 1.0 / float(logs[-1]["iter_s"])
    else:
        it_per_s = last_iter / max(train_wall_s, 1e-6)

    print(
        f"[Test 2][{name}] PASS: iters={last_iter}, compile_s={compile_s:.2f}s, "
        f"train_wall_s={train_wall_s:.2f}s, steady_it_s={it_per_s:.2f} it/s, "
        f"peak_vram={peak_vram_gb:.2f} GB, ckpt={ckpt_mb:.2f} MB (proc_wall={wall:.1f}s)"
    )
    assert peak_vram_gb <= 28.0, f"[{name}] Peak VRAM {peak_vram_gb:.2f} GB > 28.0 GB!"
    assert peak_vram_gb > 5.0, f"[{name}] Suspiciously low VRAM {peak_vram_gb:.2f} GB"
    return {
        "peak_vram_gb": peak_vram_gb,
        "compile_s": compile_s,
        "train_wall_s": train_wall_s,
        "it_per_s": it_per_s,
        "ckpt_mb": ckpt_mb,
    }


def test_2_live_bones_trainers_smoke() -> dict[str, dict[str, float]]:
    """Test 2: 20-iter live BONES-SEED 129,487-clip smoke tests for all 3 G1CUDA trainers."""
    assert BONES_PT_PATH.is_file(), f"Missing BONES-SEED file: {BONES_PT_PATH}"
    py = sys.executable
    summary: dict[str, dict[str, float]] = {}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Pure Original NablaMimic (G1CUDA) — configs/bones.args settings
        out_nm = td_p / "nablamimic_bones"
        cmd_nm = [
            py, "-m", "nablamimic_pt.train",
            "--out", str(out_nm),
            "--bones-pt", str(BONES_PT_PATH),
            "--mode", "graph_multistream",
            "--num-envs", "2048",
            "--horizon", "16",
            "--residual-action",
            "--v-bound",
            "--clip-end-boot", "pre",
            "--iters", "20",
            "--log-every", "10",
            "--ckpt-every", "0",
            "--eval-every", "0",
            "--ckpt-wall-mins", "0.001",
        ]
        summary["nablamimic_g1cuda"] = _run_trainer_smoke(
            "NablaMimic(G1CUDA)", cmd_nm, out_nm,
            ("actor", "actor_ema", "critic", "config", "compile_s", "peak_vram_gb", "train_wall_s"),
        )
        # Verify wall-clock checkpoint triggered and is compact & clean!
        wall_ckpts = list((out_nm / "ckpt").glob("wall_*.pt"))
        assert len(wall_ckpts) >= 1, "NablaMimic wall-clock ckpt did not trigger"
        nm_w_mb, _ = _check_ckpt_clean(wall_ckpts[0], ("actor", "actor_ema", "config", "compile_s", "peak_vram_gb", "train_wall_s"))
        summary["nablamimic_g1cuda"]["wall_ckpt_mb"] = nm_w_mb
        summary["nablamimic_g1cuda"]["wall_ckpt_name"] = wall_ckpts[0].name

        # 2. SymSAPO-Roofline
        out_sapo = td_p / "symsapo_bones"
        cmd_sapo = [
            py, "-m", "gsac.sapo_train",
            "--out", str(out_sapo),
            "--bones-pt", str(BONES_PT_PATH),
            "--mode", "graph_overlap",
            "--num-envs", "2048",
            "--horizon", "24",
            "--v-updates", "12",
            "--v-batch-size", "4096",
            "--v-buf-iters", "4",
            "--actor-hidden", "512",
            "--critic-hidden", "512",
            "--v-bound",
            "--clip-end-boot", "pre",
            "--iters", "20",
            "--log-every", "10",
            "--ckpt-wall-mins", "0.001",
        ]
        summary["symsapo_roofline"] = _run_trainer_smoke(
            "SymSAPO-Roofline", cmd_sapo, out_sapo,
            ("actor", "eval_actor", "actor_obs_norm", "critic", "cfg", "args", "compile_s", "peak_vram_gb", "train_wall_s"),
        )
        sapo_w = list((out_sapo / "ckpt").glob("wall_*.pt"))
        assert len(sapo_w) >= 1, "SymSAPO wall-clock ckpt did not trigger"
        sapo_w_mb, _ = _check_ckpt_clean(sapo_w[0], ("actor", "eval_actor", "actor_obs_norm", "cfg", "args", "compile_s", "peak_vram_gb", "train_wall_s"))
        summary["symsapo_roofline"]["wall_ckpt_mb"] = sapo_w_mb
        summary["symsapo_roofline"]["wall_ckpt_name"] = sapo_w[0].name

        # 3. GSAC-V6-Roofline
        out_gsac = td_p / "gsac_v6_bones"
        cmd_gsac = [
            py, "-m", "gsac.fast_train",
            "--out", str(out_gsac),
            "--bones-pt", str(BONES_PT_PATH),
            "--algo", "gsac",
            "--mode", "graph_overlap",
            "--v6-hybrid",
            "--num-envs", "2048",
            "--sobolev-horizon", "16",
            "--sob-keep", "8",
            "--sob-mode", "dir1st",
            "--batch-size", "2048",
            "--updates-per-step", "8",
            "--policy-freq", "2",
            "--replay-cap", "1048576",
            "--actor-obs-mode", "deployable",
            "--obs-hist", "5",
            "--use-mberr",
            "--obs-norm",
            "--sym",
            "--critic-dist", "hlg",
            "--num-atoms", "32",
            "--zero-init-critic-head",
            "--opt", "normuon",
            "--actor-hidden", "512",
            "--critic-hidden", "512",
            "--v-bound",
            "--clip-end-boot", "pre",
            "--iters", "20",
            "--log-every", "10",
            "--eval-every", "0",
            "--ckpt-every", "0",
            "--ckpt-wall-mins", "0.001",
        ]
        summary["gsac_v6_roofline"] = _run_trainer_smoke(
            "GSAC-V6-Roofline", cmd_gsac, out_gsac,
            ("learner", "args", "compile_s", "peak_vram_gb", "train_wall_s"),
        )
        ck_gsac = torch.load(out_gsac / "ckpt" / "final.pt", map_location="cpu", weights_only=False)
        assert ck_gsac["learner"]["actor"] is not None
        assert ck_gsac["learner"]["eval_actor"] is not None
        assert ck_gsac["learner"]["actor_obs_norm"] is not None
        gsac_w = list((out_gsac / "ckpt").glob("wall_*.pt"))
        assert len(gsac_w) >= 1, "GSAC-V6 wall-clock ckpt did not trigger"
        gsac_w_mb, ck_gw = _check_ckpt_clean(gsac_w[0], ("learner", "args", "compile_s", "peak_vram_gb", "train_wall_s"))
        assert ck_gw["learner"]["actor"] is not None and ck_gw["learner"]["eval_actor"] is not None
        summary["gsac_v6_roofline"]["wall_ckpt_mb"] = gsac_w_mb
        summary["gsac_v6_roofline"]["wall_ckpt_name"] = gsac_w[0].name

    return summary


def main() -> None:
    print("=== Test 1a: LAFAN1 -> 71-col BONES Exact Numerical Parity ===", flush=True)
    p_res = test_1a_lafan_exact_parity()

    print("\n=== Test 1b: Triton + CUDA V5 Fused Kernels & clip_end_pre VJP ===", flush=True)
    test_1b_fused_kernels_and_clip_end_vjp()

    print("\n=== Test 1c: Full BONES-SEED (47.34M frames) VRAM, Latency & CUDA Graph ===", flush=True)
    c_res = test_1c_full_bones_vram_latency_and_cudagraph()

    # Release Test 1 GPU allocations cleanly before Test 2 subprocesses
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Test 2: Live 129,487-Clip BONES-SEED 20-Iter Smoke Tests (All 3 Trainers) ===", flush=True)
    t2_res = test_2_live_bones_trainers_smoke()

    print("\n=== ALL BONES-SEED TESTS PASSED ===")
    print(json.dumps({"test1a": p_res, "test1c": c_res, "test2": t2_res}, indent=2))


if __name__ == "__main__":
    main()
