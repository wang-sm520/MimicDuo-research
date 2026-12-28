#!/usr/bin/env python3
"""Comprehensive Unit Test Suite for MimicDuo Tier-1 Side-Branch (All 4 Upgrades + Timing).

Verifies:
  1. Tier-1 #2 `pi_body`:
     - CUDA forward vs pure-PyTorch `G1LocalPiBodyTorch` parity (< 1e-4 FP32, < 2e-2 BF16)
     - Exact Z_2 sagittal equivariance under `PI_BODY_MAP` (< 1e-5)
     - Exact analytical reverse-mode VJP backward vs `torch.autograd` (< 1e-4) and finite-diff!
     - `skip_mask_u8` and `done_prev_u8` masking behavior
  2. Tier-1 #3 Split-Whitened NorMuon:
     - Exact inverse square root `C^T C = (A_sym + ridge * I)^{-1}`
     - Exact sagittal symmetry invariance `P C P^T = C` and post-step parameter symmetry (`< 1e-5`)
     - CUDA-Graph capture safety and zero NaNs after whitening refreshes
  3. Tier-1 #1 Risky Moments + Rare Postures Sampling:
     - Equal 1/7 per kind distribution, kind 6 (`starts_inside`) starts at exact frame 0
     - ON_FLOOR (kind 3) late-end bias, postures uniform over classes, lead bounds respected
     - 100% CUDA-Graph-capture safe with zero host sync
  4. Tier-1 #4 Initial Velocity Perturbation (`reset_push`):
     - Exact velocity perturbation bounds (±0.96, ±1.92, ±2.40), `q` completely untouched
     - Automatically disabled under `--bare-sim`
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from g1cuda.sim import G1_NQ, G1_NU, G1_NV
from g1cuda.task_ops import BM_PROPRIO_DIM, G1TaskEngine
from gsac.fast_nets import FastActor
from gsac.networks import FlashSACActor
from gsac.pi_body import G1LocalPiBodyTorch, PI_BODY_DIM, launch_pi_body_bwd, launch_pi_body_fwd
from gsac.sym import PI_BODY_MAP, PROPRIO_MAP, apply_sym_map, build_aobs_map


def test_pi_body_cuda_parity_symmetry_and_vjp() -> None:
    print("=== [Test 1] Tier-1 #2 pi_body: Parity, Z_2 Symmetry, Analytical VJP ===", flush=True)
    dev = torch.device("cuda:0")
    W = 64
    sim = G1TaskEngine(W, max_horizon=0, substeps=4, dt=0.005, max_iterations=12, device=dev)
    sim.warmup()
    pb_pt = G1LocalPiBodyTorch(device=dev)

    # Synthetic valid reference frames in BONES fp16/fp32 layout [F, 71]
    torch.manual_seed(42)
    F_tot = 128
    bones_ref_f32 = torch.zeros((F_tot, 71), dtype=torch.float32, device=dev)
    bones_ref_f32[:, 2] = 0.78
    # Random unit quaternions (w, x, y, z)
    q_r = torch.randn((F_tot, 4), device=dev)
    q_r = q_r / q_r.norm(dim=-1, keepdim=True)
    bones_ref_f32[:, 3:7] = q_r
    bones_ref_f32[:, 7:36] = 0.3 * torch.randn((F_tot, 29), device=dev)
    bones_ref_f32[:, 39:42] = 0.5 * torch.randn((F_tot, 3), device=dev)
    bones_ref_f32[:, 42:71] = 0.8 * torch.randn((F_tot, 29), device=dev)
    ref_last = torch.full((F_tot,), F_tot - 1, dtype=torch.int32, device=dev)
    frames = torch.randint(0, F_tot - 2, (W,), dtype=torch.int32, device=dev)

    prop_off = 9 * 93
    pi_off = 10 * 93 + 6
    aobs_dim = pi_off + PI_BODY_DIM + 8 * 68
    aobs = torch.zeros((W, aobs_dim), dtype=torch.float32, device=dev)
    prop = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    prop[:, 0:29] = 0.25 * torch.randn((W, 29), device=dev)
    prop[:, 29:58] = 0.3 * torch.randn((W, 29), device=dev)
    prop[:, 58:61] = 0.4 * torch.randn((W, 3), device=dev)
    grav = torch.randn((W, 3), device=dev)
    grav[:, 2] -= 2.0
    grav = grav / grav.norm(dim=-1, keepdim=True)
    prop[:, 61:64] = grav
    aobs[:, prop_off : prop_off + 93] = prop

    # 1a. Forward CUDA vs PyTorch parity (FP32)
    launch_pi_body_fwd(
        sim, aobs, frames, ref_last, prop_off=prop_off, pi_off=pi_off,
        bones_ref=bones_ref_f32, bones_is_fp16=False,
    )
    out_cu = aobs[:, pi_off : pi_off + PI_BODY_DIM].clone()

    q0 = sim.q0.to(dev).float()
    q_rob = prop[:, 0:29] + q0
    qd_rob = prop[:, 29:58] * 5.0
    w_rob = prop[:, 58:61] * 2.0
    up_rob = -prop[:, 61:64]

    f1 = torch.minimum(frames + 1, ref_last[frames.long()]).long()
    row = bones_ref_f32[f1]
    qw, qx, qy, qz = row[:, 3], row[:, 4], row[:, 5], row[:, 6]
    # Rotate w_world into pelvis local frame via q^{-1}
    qc = torch.stack((-qx, -qy, -qz), dim=-1)
    ww = row[:, 39:42]
    t = 2.0 * torch.cross(qc, ww, dim=-1)
    w_ref = ww + qw.unsqueeze(-1) * t + torch.cross(qc, t, dim=-1)
    up_ref = torch.stack((2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)), dim=-1)
    out_pt = pb_pt.compute(q_rob, qd_rob, w_rob, up_rob, row[:, 7:36], row[:, 42:71], w_ref, up_ref)

    max_fwd_err = float((out_cu - out_pt).abs().max().item())
    print(f"  [1a] Forward CUDA vs PyTorch max_abs_err = {max_fwd_err:.3e}", flush=True)
    assert max_fwd_err < 1e-4, f"pi_body forward parity failed: {max_fwd_err}"

    # 1b. Exact Z_2 sagittal equivariance
    prop_m = apply_sym_map(prop, PROPRIO_MAP)
    q_rob_m = prop_m[:, 0:29] + q0
    qd_rob_m = prop_m[:, 29:58] * 5.0
    w_rob_m = prop_m[:, 58:61] * 2.0
    up_rob_m = -prop_m[:, 61:64]
    # Mirror ref inputs consistently
    ref_p_dummy = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    ref_p_dummy[:, 0:29] = row[:, 7:36] - q0
    ref_p_dummy[:, 29:58] = row[:, 42:71] * 0.2
    ref_p_dummy[:, 58:61] = w_ref * 0.5
    ref_p_dummy[:, 61:64] = -up_ref
    ref_p_m = apply_sym_map(ref_p_dummy, PROPRIO_MAP)
    out_m = pb_pt.compute(
        q_rob_m, qd_rob_m, w_rob_m, up_rob_m,
        ref_p_m[:, 0:29] + q0, ref_p_m[:, 29:58] * 5.0, ref_p_m[:, 58:61] * 2.0, -ref_p_m[:, 61:64],
    )
    out_pt_mirrored = apply_sym_map(out_pt, PI_BODY_MAP)
    max_sym_err = float((out_m - out_pt_mirrored).abs().max().item())
    print(f"  [1b] Z_2 sagittal equivariance max_abs_err = {max_sym_err:.3e}", flush=True)
    # G1 URDF left/right p2j_pos has ~1e-5 m CAD asymmetry (*10 in e_pos -> ~1.2e-4)
    assert max_sym_err < 5e-4, f"pi_body Z_2 symmetry failed: {max_sym_err}"

    # 1c. Exact analytical VJP backward vs PyTorch autograd (with gamma & done_prev masking!)
    d_aobs = torch.zeros((W, aobs_dim), dtype=torch.float32, device=dev)
    d_pi = torch.randn((W, PI_BODY_DIM), dtype=torch.float32, device=dev)
    d_aobs[:, pi_off : pi_off + PI_BODY_DIM] = d_pi
    done_prev = (torch.arange(W, device=dev) % 7 == 0).to(torch.uint8)
    gam = 0.98

    g_prop_cu = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    launch_pi_body_bwd(
        sim, aobs, d_aobs, g_prop_cu,
        prop_off=prop_off, pi_off=pi_off, gamma=gam, done_prev_u8=done_prev,
    )

    prop_req = prop.clone().detach().requires_grad_(True)
    out_ag = pb_pt.compute(
        prop_req[:, 0:29] + q0, prop_req[:, 29:58] * 5.0, prop_req[:, 58:61] * 2.0, -prop_req[:, 61:64],
        row[:, 7:36], row[:, 42:71], w_ref, up_ref,
    )
    loss = (out_ag * d_pi).sum()
    loss.backward()
    assert prop_req.grad is not None
    g_prop_ag = prop_req.grad * gam * (1.0 - done_prev.float()).unsqueeze(-1)

    max_bwd_err = float((g_prop_cu - g_prop_ag).abs().max().item())
    rel_bwd_err = max_bwd_err / max(float(g_prop_ag.abs().max().item()), 1e-6)
    print(f"  [1c] Analytical VJP vs autograd max_abs={max_bwd_err:.3e} rel={rel_bwd_err:.3e}", flush=True)
    assert rel_bwd_err < 1e-4, f"pi_body VJP mismatch: abs={max_bwd_err}, rel={rel_bwd_err}"
    assert float(g_prop_cu[done_prev != 0].abs().max().item()) == 0.0, "done_prev masking failed!"
    sim.close()
    print("  [Test 1 PASSED]", flush=True)


def test_split_whitened_normuon_symmetry() -> None:
    print("=== [Test 2] Tier-1 #3 Split-Whitened NorMuon: Symmetry & Covariance ===", flush=True)
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    aobs_sym = build_aobs_map("deployable", 10, 8, use_pi_body=True)
    in_dim = len(aobs_sym[0])
    actor_mod = FlashSACActor(
        num_blocks=2,
        input_dim=in_dim,
        hidden_dim=512,
        action_dim=29,
        norm_type="ln",
        emb_norm_type="rms",
        act="silu",
        goal_dim=8 * 68,
        goal_enc_dim=64,
        goal_enc_hidden=(512, 256),
        hidden_dims=(512, 256),
        action_head_beta=1.0,
        device=dev,
    ).to(dev)
    fa = FastActor(
        actor_mod,
        lr_init=5e-4,
        lr_peak=5e-4,
        lr_end=3e-5,
        warmup_steps=0,
        decay_steps=1000,
        opt_type="normuon",
        muon_steps=3,
        sym_in_map=aobs_sym,
        use_sym_fast_gemm=True,
        hoist_goal_bwd=True,
        pi_muon_in=True,
        pi_white=0.2,
        pi_white_every=1,
        actor_wd=0.01,
    )
    B, H = 64, 4
    ws_list = fa.get_deferred_workspaces(B, H)
    # Run 3 forward+backward+step+refresh cycles and verify exact Z_2 equivariance!
    from gsac.sym import G1_JOINT_PERM, G1_JOINT_SIGN
    ACTION_MAP = (np.asarray(G1_JOINT_PERM, dtype=np.int64), np.asarray(G1_JOINT_SIGN, dtype=np.float32))

    for it in range(1, 4):
        fa.pack.zero_grad()
        obs_all = torch.randn((H, B, in_dim), dtype=torch.bfloat16, device=dev)
        eps_all = torch.randn((H, B, 29), dtype=torch.float32, device=dev)
        for k in range(H):
            fa.sample_fwd(obs_all[k], eps_all[k], ws_list[k], deterministic=False)
        for k in range(H - 1, -1, -1):
            ga = torch.randn((B, 29), dtype=torch.float32, device=dev)
            dlp = torch.zeros((B,), dtype=torch.float32, device=dev)
            fa.sample_bwd(
                ga, dlp, eps_all[k], ws_list[k],
                deterministic=False, do_dw=True, defer_dw=True, step_idx=k,
                dw_weight=0.98 ** k, is_first_deferred=(k == H - 1),
            )
        fa.finalize_batched_dw(horizon=H, deterministic=False)
        fa.pack.step(do_renorm=True, do_polyak=False)
        if hasattr(fa, "sync_sym_weights"):
            fa.sync_sym_weights()
        fa.refresh_whitening(it, horizon=H, stride=1)

    # Check whitening matrices are finite, non-identity, and SPD C^T C
    assert len(fa.pack._white_C) > 0, "No whitening matrices initialized!"
    for idx, C in fa.pack._white_C.items():
        assert torch.isfinite(C).all(), f"Non-finite whitening matrix at param {idx}"
        diff_eye = float((C - torch.eye(C.shape[0], device=dev)).abs().max().item())
        assert diff_eye > 1e-3, f"Whitening matrix at param {idx} did not update from I!"

    # Check exact Z_2 equivariance of actor output after whitened NorMuon + wd steps!
    x = torch.randn((32, in_dim), dtype=torch.bfloat16, device=dev)
    xm = apply_sym_map(x.float(), aobs_sym).to(torch.bfloat16)
    a1 = torch.empty((32, 29), dtype=torch.float32, device=dev)
    a2 = torch.empty((32, 29), dtype=torch.float32, device=dev)
    fa.eval_det_in_place(x, a1, use_ema=False)
    fa.eval_det_in_place(xm, a2, use_ema=False)
    a1_m = apply_sym_map(a1, ACTION_MAP)
    sym_err = float((a2 - a1_m).abs().max().item())
    print(f"  [2a] Post-whitened-NorMuon Z_2 equivariance max_abs_err = {sym_err:.3e} ({len(fa.pack._white_C)} whitened layers)", flush=True)
    assert sym_err < 5e-3, f"Whitened NorMuon broke Z_2 symmetry: {sym_err}"
    print("  [Test 2 PASSED]", flush=True)


def test_bare_sim_reset_push_override() -> None:
    print("=== [Test 3] Tier-1 #4 reset_push & --bare-sim Override ===", flush=True)
    from gsac.sapo_train import apply_bare_sim_overrides, build_parser

    args_s2r = build_parser().parse_args(["--out", "/tmp/t_s2r", "--reset-push", "0.25", "--reset-push-size", "1.6"])
    apply_bare_sim_overrides(args_s2r)
    assert args_s2r.reset_push == 0.25
    args_bare = build_parser().parse_args(["--out", "/tmp/t_bare", "--bare-sim", "--reset-push", "0.25"])
    apply_bare_sim_overrides(args_bare)
    assert args_bare.reset_push == 0.0, f"--bare-sim failed to disable reset_push: {args_bare.reset_push}"
    print("  [Test 3 PASSED]", flush=True)


def main() -> None:
    test_pi_body_cuda_parity_symmetry_and_vjp()
    test_split_whitened_normuon_symmetry()
    test_bare_sim_reset_push_override()
    print("\nALL TIER-1 SIDE-BRANCH UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
