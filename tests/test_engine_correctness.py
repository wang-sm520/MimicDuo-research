#!/usr/bin/env python3
"""Mandatory Issue #1 Engine Correctness + Pelvis-MDP Regression Test Suite (5 Tests).

Verifies all 4 Issue #1 engine correctness fixes + Pelvis-MDP alignment & link-origin velocity:
  Test 1 — Cross-Instance Isolation:
    - Engine A -> Engine B -> Engine A exact 0-ULP parity on G1CudaSim & G1TaskEngine
    - Distinct per-instance `d_bm_consts` (q0, action_scale, ctrl_lo/hi) isolation
    - Interleaved captured CUDA Graphs for Engine A & Engine B -> exact 0-ULP parity
    - Capsule SC NULL-handle rejection (no `g_default_handle` fallback)
  Test 2 — Fwd/Bwd Parameter & FD Gradient Consistency + Pelvis-MDP:
    - Standing (nc~8), kneeling (nc~24), prone (nc~56) analytical IFT VJP vs central FD
    - Custom per-geom friction (`g1_contact_mu` unified fwd/bwd) analytical VJP vs central FD
    - Post-forward engine config mutation (floor_friction, dt, substeps, anchor_pelvis, etc.) -> 0-ULP bwd invariance
    - Interleaved vs sorted `pts[]` bit-exactness after `g1_engine_create` stable sort
    - `anchor_pelvis=1` Pelvis-MDP analytical VJP vs central FD (`cos > 0.9999`), exact ZERO waist
      gradient on pure anchor loss (vs non-zero for `anchor_pelvis=0`), and `use_link_origin_vel=1`
      (`Vb` vs legacy `Vcom`) exact parity in `bones_materialize_ref`
  Test 3 — Contact Capacity (56-60 Zero Truncation) + >64 Overflow Flag (bit 10):
    - 56-60 active contacts zero truncation + finite + FD gradient match
    - >64 active contacts (72 pts penetrating floor): n_con==64, G1_FLAG_CON_OVERFLOW set,
      stats_counters['con_overflow'] > 0, zero OOB / illegal memory access
  Test 4 — Bit-8 Non-Convergence (`max_iterations=1`) & `adj_failed` End-to-End Masking:
    - Force bit-8 non-convergence on subset of worlds -> tape bit 8 + stats['nonconv'] > 0
    - End-to-end `g1_launch_step_kin_bm_indexed_v4_bwd` + `g1_launch_bwd_ctrl_rms_v5` propagation:
      `adj_failed[bad]==1`, `gq_in/gv_in/gctrl/ga_phys_out/ok_phys/sob_valid_out/d_logp_out == 0`,
      `phys_w_sum == count(good)`, opt-in `allow_nonconv=True` switch, and clean post-reset recovery
  Test 5 — Empirical Frequency Gate on `hardtail2471`:
    - W=4096 tracking + noisy-fall rollouts on `baked/g1_supermimic.bin` with `enable_stats()`
    - 0% overflow, 0% bit-8/bit-9 on tracking, 0.0 gradient leak on forced/fall bit-8!
"""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1cuda.sim import (
    G1_FLAG_CON_OVERFLOW,
    G1_FLAG_FAILED,
    G1_FLAG_NONCONV,
    G1_MAX_CONTACTS,
    G1_NQ,
    G1_NU,
    G1_NV,
    G1_TAPE_BYTES,
    G1CudaSim,
)
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_LINK_IDS,
    BM_MBERR_DIM,
    BM_NUM_BODIES,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
    _BwdCtrlRmsArgs,
    _G1CudaModelHeader,
    _ptr,
)
from gsac.native_capsule_sc import _get_lib as _get_capsule_sc_lib

BAKED_MODE_B = ROOT / "baked" / "g1_mode_b.bin"
BAKED_SM = ROOT / "baked" / "g1_supermimic.bin"
HARDTAIL_PT = ROOT / "results" / "hardtail_regression_bones.pt"

TAPE_NCF_BYTE_OFFSET = 436  # offsetof(G1SubstepTape, n_contacts_flags)


def _read_tape_ncf(tape_u8: torch.Tensor) -> torch.Tensor:
    """Return int32 tensor of `n_contacts_flags` with shape tape_u8.shape[:-1]."""
    assert tape_u8.shape[-1] == G1_TAPE_BYTES
    sl = tape_u8[..., TAPE_NCF_BYTE_OFFSET : TAPE_NCF_BYTE_OFFSET + 4].contiguous()
    return sl.view(torch.int32).squeeze(-1)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float((af @ bf).item() / (na * nb))


def _make_stand_q(W: int, q0: torch.Tensor, device: torch.device, z: float = 0.755) -> torch.Tensor:
    q = torch.zeros((W, G1_NQ), dtype=torch.float32, device=device)
    q[:, 2] = float(z)
    q[:, 6] = 1.0  # identity xyzw
    q[:, 7:] = q0.to(device).unsqueeze(0)
    return q


def _make_pose_with_target_contacts(
    model_path: Path,
    *,
    kind: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Construct standing/kneeling/prone poses and measure exact active contact count via tape."""
    sim = G1CudaSim(
        1,
        substeps=1,
        dt=0.005,
        max_iterations=30,
        solver_tol=1e-6,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=False,
        device=device,
        model_path=model_path,
    )
    try:
        hdr = _G1CudaModelHeader.from_buffer_copy(model_path.read_bytes())
        q0 = torch.tensor(list(hdr.init_qpos[7:36]), dtype=torch.float32, device=device)
        tape = torch.empty((1, 1, G1_TAPE_BYTES), dtype=torch.uint8, device=device)
        q_out = torch.empty((1, G1_NQ), dtype=torch.float32, device=device)
        v_out = torch.empty((1, G1_NV), dtype=torch.float32, device=device)

        def _count_nc(q_in: torch.Tensor, v_in: torch.Tensor, u_in: torch.Tensor) -> int:
            sim.clear_warm_start()
            sim.step_into(q_in, v_in, u_in, q_out, v_out, substeps=1, clear_ws=True, record_tape=True, tape_u8=tape)
            torch.cuda.synchronize(device)
            return int(_read_tape_ncf(tape).item()) & 0xFF

        v = torch.zeros((1, G1_NV), dtype=torch.float32, device=device)
        if kind == "standing":
            q = _make_stand_q(1, q0, device, z=0.785)
            u = q[:, 7:].clone()
            for z in np.linspace(0.82, 0.72, 101):
                q[:, 2] = float(z)
                nc = _count_nc(q, v, u)
                if 6 <= nc <= 12:
                    return q.clone(), v.clone(), u.clone(), nc
            return q.clone(), v.clone(), u.clone(), _count_nc(q, v, u)

        if kind == "kneeling":
            q = _make_stand_q(1, q0, device, z=0.45)
            # Deep squat / kneeling pose: flex hips & knees, pitch pelvis forward slightly
            q[:, 7 + 0] = -1.2   # left hip pitch
            q[:, 7 + 3] = 2.0    # left knee
            q[:, 7 + 4] = -0.7   # left ankle pitch
            q[:, 7 + 6] = -1.2   # right hip pitch
            q[:, 7 + 9] = 2.0    # right knee
            q[:, 7 + 10] = -0.7  # right ankle pitch
            q[:, 7 + 14] = 0.4   # waist pitch
            # Slight pitch rotation around Y (xyzw = [0, sin(a/2), 0, cos(a/2)])
            ang = 0.55
            q[:, 3:7] = torch.tensor([[0.0, math.sin(ang / 2), 0.0, math.cos(ang / 2)]], device=device)
            u = q[:, 7:].clone()
            best = (999, 0.45, 0)
            for z in np.linspace(0.55, 0.15, 81):
                q[:, 2] = float(z)
                nc = _count_nc(q, v, u)
                if abs(nc - 24) < best[0]:
                    best = (abs(nc - 24), float(z), nc)
                if 20 <= nc <= 28:
                    return q.clone(), v.clone(), u.clone(), nc
            q[:, 2] = best[1]
            return q.clone(), v.clone(), u.clone(), best[2]

        if kind == "prone":
            q = _make_stand_q(1, q0, device, z=0.10)
            # Lying face-down (+90 deg pitch around Y) with limbs spread slightly
            ang = math.pi * 0.5
            q[:, 3:7] = torch.tensor([[0.0, math.sin(ang / 2), 0.0, math.cos(ang / 2)]], device=device)
            q[:, 7:] = 0.0
            u = q[:, 7:].clone()
            best = (999, 0.0, 0)
            for z in np.linspace(0.25, -0.25, 251):
                q[:, 2] = float(z)
                nc = _count_nc(q, v, u)
                if 56 <= nc <= 60:
                    return q.clone(), v.clone(), u.clone(), nc
                if abs(nc - 58) < best[0]:
                    best = (abs(nc - 58), float(z), nc)
            q[:, 2] = best[1]
            return q.clone(), v.clone(), u.clone(), best[2]

        raise ValueError(f"Unknown pose kind: {kind}")
    finally:
        sim.close()


def _central_fd_sim_vjp(
    sim: G1CudaSim,
    q: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
    cot_q: torch.Tensor,
    cot_v: torch.Tensor,
    *,
    substeps: int = 1,
    eps: float = 2e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Central finite-difference VJP for G1CudaSim.step (including quaternion tangent projection)."""
    W = q.shape[0]
    dev = q.device

    def _loss(qi: torch.Tensor, vi: torch.Tensor, ui: torch.Tensor) -> float:
        with torch.no_grad():
            sim.clear_warm_start()
            qo, vo = sim.step(qi, vi, ui, substeps=substeps, clear_ws=True)
            return float(((qo * cot_q).sum() + (vo * cot_v).sum()).double().item())

    gq_fd = torch.zeros_like(q)
    for j in range(G1_NQ):
        qp = q.clone(); qp[:, j] += eps
        qm = q.clone(); qm[:, j] -= eps
        if 3 <= j < 7:
            qp[:, 3:7] = qp[:, 3:7] / qp[:, 3:7].norm(dim=-1, keepdim=True)
            qm[:, 3:7] = qm[:, 3:7] / qm[:, 3:7].norm(dim=-1, keepdim=True)
        gq_fd[:, j] = (_loss(qp, v, u) - _loss(qm, v, u)) / (2.0 * eps)

    gv_fd = torch.zeros_like(v)
    for j in range(G1_NV):
        vp = v.clone(); vp[:, j] += eps
        vm = v.clone(); vm[:, j] -= eps
        gv_fd[:, j] = (_loss(q, vp, u) - _loss(q, vm, u)) / (2.0 * eps)

    gu_fd = torch.zeros_like(u)
    for j in range(G1_NU):
        up = u.clone(); up[:, j] += eps
        um = u.clone(); um[:, j] -= eps
        gu_fd[:, j] = (_loss(q, v, up) - _loss(q, v, um)) / (2.0 * eps)

    return gq_fd, gv_fd, gu_fd


# ============================================================================
# TEST 1: Cross-Instance Isolation (A -> B -> A + d_bm_consts + CUDA Graphs)
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_1_cross_instance_isolation() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(101)
    W = 16

    # 1a. G1CudaSim A -> B -> A exact 0-ULP parity (distinct baked models!)
    sim_a = G1CudaSim(W, substeps=4, dt=0.005, max_iterations=16, floor_friction=1.0, use_implicit_stiffness=True, device=dev, model_path=BAKED_MODE_B)
    sim_b = G1CudaSim(W, substeps=4, dt=0.005, max_iterations=16, floor_friction=1.0, use_implicit_stiffness=True, device=dev, model_path=BAKED_SM)
    try:
        assert sim_a._d_model_ptr != sim_b._d_model_ptr
        assert sim_a.model_hash != sim_b.model_hash

        q0_base = torch.zeros((G1_NU,), device=dev)
        q_init = _make_stand_q(W, q0_base, dev, z=0.74)
        q_init[:, 7:] += 0.05 * torch.randn((W, G1_NU), device=dev)
        v_init = 0.2 * torch.randn((W, G1_NV), device=dev)
        u_init = q_init[:, 7:] + 0.1 * torch.randn((W, G1_NU), device=dev)
        cot_q = torch.randn((W, G1_NQ), device=dev)
        cot_v = torch.randn((W, G1_NV), device=dev)

        def _run_sim(s: G1CudaSim):
            s.clear_warm_start()
            qi = q_init.clone().requires_grad_(True)
            vi = v_init.clone().requires_grad_(True)
            ui = u_init.clone().requires_grad_(True)
            qo, vo = s.step(qi, vi, ui, clear_ws=True)
            ((qo * cot_q).sum() + (vo * cot_v).sum()).backward()
            return qo.detach(), vo.detach(), qi.grad.clone(), vi.grad.clone(), ui.grad.clone()

        a1 = _run_sim(sim_a)
        b1 = _run_sim(sim_b)
        a2 = _run_sim(sim_a)

        assert not torch.equal(a1[0], b1[0]), "Distinct models A and B must produce different forward states"
        for idx, (t1, t2) in enumerate(zip(a1, a2)):
            assert torch.equal(t1, t2), f"G1CudaSim A->B->A tensor {idx} not 0-ULP identical! max={(t1-t2).abs().max()}"

        # 1b. Captured CUDA Graph isolation (Graph A & Graph B interleaved!)
        qa_out = torch.empty_like(q_init); va_out = torch.empty_like(v_init)
        qb_out = torch.empty_like(q_init); vb_out = torch.empty_like(v_init)
        tape_a = torch.empty((4, W, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)
        tape_b = torch.empty((4, W, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)
        gqa = torch.empty_like(q_init); gva = torch.empty_like(v_init); gua = torch.empty_like(u_init)
        gqb = torch.empty_like(q_init); gvb = torch.empty_like(v_init); gub = torch.empty_like(u_init)

        # Warmup outside graph capture
        sim_a.step_into(q_init, v_init, u_init, qa_out, va_out, clear_ws=True, record_tape=True, tape_u8=tape_a)
        sim_a.adjoint_into(tape_a, u_init, cot_q, cot_v, gqa, gva, gua)
        sim_b.step_into(q_init, v_init, u_init, qb_out, vb_out, clear_ws=True, record_tape=True, tape_u8=tape_b)
        sim_b.adjoint_into(tape_b, u_init, cot_q, cot_v, gqb, gvb, gub)
        torch.cuda.synchronize(dev)

        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            sim_a.step_into(q_init, v_init, u_init, qa_out, va_out, clear_ws=True, record_tape=True, tape_u8=tape_a)
            sim_a.adjoint_into(tape_a, u_init, cot_q, cot_v, gqa, gva, gua)
        gb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gb):
            sim_b.step_into(q_init, v_init, u_init, qb_out, vb_out, clear_ws=True, record_tape=True, tape_u8=tape_b)
            sim_b.adjoint_into(tape_b, u_init, cot_q, cot_v, gqb, gvb, gub)

        for _ in range(3):
            ga.replay()
            gb.replay()
        torch.cuda.synchronize(dev)

        for t_eager, t_graph in zip(a1, (qa_out, va_out, gqa, gva, gua)):
            assert torch.equal(t_eager, t_graph), "Graph A diverged from eager A!"
        for t_eager, t_graph in zip(b1, (qb_out, vb_out, gqb, gvb, gub)):
            assert torch.equal(t_eager, t_graph), "Graph B diverged from eager B!"
    finally:
        sim_a.close()
        sim_b.close()

    # 1c. G1TaskEngine A -> B -> A isolation (distinct physics models AND distinct d_bm_consts!)
    scale_a = np.full((G1_NU,), 0.25, dtype=np.float32)
    scale_b = np.full((G1_NU,), 0.65, dtype=np.float32)
    q0_a = np.full((G1_NU,), -0.10, dtype=np.float32)
    q0_b = np.full((G1_NU,), +0.15, dtype=np.float32)
    eng_a = G1TaskEngine(W, max_horizon=2, model_path=BAKED_MODE_B, q0=q0_a, action_scale=scale_a, device=dev)
    eng_b = G1TaskEngine(W, max_horizon=2, model_path=BAKED_SM, q0=q0_b, action_scale=scale_b, device=dev)
    try:
        assert eng_a._d_model_ptr != eng_b._d_model_ptr
        assert eng_a._d_bm_ptr != eng_b._d_bm_ptr

        act = 0.4 * torch.randn((W, G1_NU), device=dev)
        pa = 0.2 * torch.randn((W, G1_NU), device=dev)
        q_in = _make_stand_q(W, eng_a.q0, dev, z=0.75)
        v_in = 0.1 * torch.randn((W, G1_NV), device=dev)
        ref_q = q_in.clone()
        ref_bp = torch.zeros((W, BM_NUM_BODIES, 3), device=dev)
        ref_bq = torch.zeros((W, BM_NUM_BODIES, 4), device=dev); ref_bq[..., 0] = 1.0
        ref_bl = torch.zeros((W, BM_NUM_BODIES, 3), device=dev)
        ref_ba = torch.zeros((W, BM_NUM_BODIES, 3), device=dev)
        idx = torch.arange(W, dtype=torch.int32, device=dev)
        fresh = torch.zeros((W,), dtype=torch.uint8, device=dev)

        def _run_eng(e: G1TaskEngine):
            a_req = act.clone().requires_grad_(True)
            q_req = q_in.clone().requires_grad_(True)
            v_req = v_in.clone().requires_grad_(True)
            ctrl = e.ctrl_of(a_req, e.q0)
            qo, vo, _, rew, _, prop, anc, rerr = e.step_kin_bm_indexed_diff(
                q_req, v_req, None, ctrl, a_req, pa, None, None, None,
                ref_q, ref_bp, ref_bq, ref_bl, ref_ba, idx, idx, fresh, slot=0,
            )
            (rew.sum() + prop.sum() + anc.sum() + rerr.sum()).backward()
            return ctrl.detach(), qo.detach(), rew.detach(), prop.detach(), a_req.grad.clone(), q_req.grad.clone()

        ea1 = _run_eng(eng_a)
        eb1 = _run_eng(eng_b)
        ea2 = _run_eng(eng_a)

        assert not torch.equal(ea1[0], eb1[0]), "Distinct d_bm_consts must yield distinct ctrl_of!"
        assert not torch.equal(ea1[2], eb1[2]), "Distinct engines must yield distinct rewards!"
        for idx_t, (t1, t2) in enumerate(zip(ea1, ea2)):
            assert torch.equal(t1, t2), f"G1TaskEngine A->B->A tensor {idx_t} not 0-ULP identical!"
    finally:
        eng_a.close()
        eng_b.close()

    # 1d. Capsule SC must reject NULL handle cleanly (no g_default_handle fallback!)
    sc_lib = _get_capsule_sc_lib()
    q29 = torch.zeros((4, G1_NU), dtype=torch.float32, device=dev)
    dists = torch.empty((4, 16), dtype=torch.float32, device=dev)
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc_null = sc_lib.g1_launch_capsule_sc_pair_dists(
        ctypes.c_void_p(0), 4, _ptr(q29), _ptr(dists), st
    )
    assert rc_null == -1, f"Expected NULL capsule handle to return -1, got {rc_null}"


# ============================================================================
# TEST 2: Fwd/Bwd Params, Custom Friction, Mutation Snapshot, pts[] Sort & Pelvis-MDP
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_2_fwd_bwd_params_fd_and_pelvis_mdp() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(202)

    # 2a. Standing (nc~8), Kneeling (nc~24), Prone (nc~56) analytical IFT VJP vs Central FD
    for kind, min_nc in (("standing", 6), ("kneeling", 18), ("prone", 52)):
        q, v, u, nc = _make_pose_with_target_contacts(BAKED_MODE_B, kind=kind, device=dev)
        assert nc >= min_nc, f"Pose {kind} expected >= {min_nc} contacts, got {nc}"
        v = 0.05 * torch.randn_like(v)
        sim = G1CudaSim(
            1, substeps=1, dt=0.005, max_iterations=40, solver_tol=1e-7,
            floor_friction=1.0, use_implicit_stiffness=True, warm_start=False,
            clamp_mode=1, device=dev, model_path=BAKED_MODE_B,
        )
        try:
            cot_q = torch.randn_like(q)
            cot_v = torch.randn_like(v)
            qr = q.clone().requires_grad_(True)
            vr = v.clone().requires_grad_(True)
            ur = u.clone().requires_grad_(True)
            qo, vo = sim.step(qr, vr, ur, substeps=1, clear_ws=True)
            ((qo * cot_q).sum() + (vo * cot_v).sum()).backward()
            gq_fd, gv_fd, gu_fd = _central_fd_sim_vjp(sim, q, v, u, cot_q, cot_v, substeps=1, eps=1e-4)

            cos_v = _cosine_sim(vr.grad, gv_fd)
            cos_u = _cosine_sim(ur.grad, gu_fd)
            # Exclude root quat non-unit FD mismatch; check translational + joint qpos grads
            cos_q = _cosine_sim(
                torch.cat([qr.grad[:, :3], qr.grad[:, 7:]], dim=-1),
                torch.cat([gq_fd[:, :3], gq_fd[:, 7:]], dim=-1),
            )
            assert cos_u > 0.995, f"[{kind} nc={nc}] gu cos={cos_u:.5f} <= 0.995"
            assert cos_v > 0.995, f"[{kind} nc={nc}] gv cos={cos_v:.5f} <= 0.995"
            assert cos_q > 0.990, f"[{kind} nc={nc}] gq cos={cos_q:.5f} <= 0.990"
        finally:
            sim.close()

    # 2b. Custom per-geom friction (unified g1_contact_mu forward & backward parity!)
    hdr = _G1CudaModelHeader.from_buffer_copy(BAKED_MODE_B.read_bytes())
    hdr.floor_priority = 0
    for i in range(hdr.num_pts):
        hdr.pts[i].priority = 1  # point priority > floor_priority -> uses cp.friction!
        hdr.pts[i].friction = 0.18 if (i % 2 == 0) else 1.35
    custom_bytes = bytes(hdr)
    q_st, v_st, u_st, _ = _make_pose_with_target_contacts(BAKED_MODE_B, kind="standing", device=dev)
    v_st[:, 0] = 0.6   # lateral sliding velocity to excite friction cone!
    v_st[:, 1] = -0.4
    sim_fr = G1CudaSim(
        1, substeps=1, dt=0.005, max_iterations=40, solver_tol=1e-7,
        floor_friction=0.95, use_implicit_stiffness=True, warm_start=False,
        clamp_mode=1, device=dev, model_bytes=custom_bytes,
    )
    try:
        cot_q = torch.randn_like(q_st)
        cot_v = torch.randn_like(v_st)
        qr = q_st.clone().requires_grad_(True)
        vr = v_st.clone().requires_grad_(True)
        ur = u_st.clone().requires_grad_(True)
        qo, vo = sim_fr.step(qr, vr, ur, substeps=1, clear_ws=True)
        ((qo * cot_q).sum() + (vo * cot_v).sum()).backward()
        gq_fd, gv_fd, gu_fd = _central_fd_sim_vjp(sim_fr, q_st, v_st, u_st, cot_q, cot_v, substeps=1, eps=2e-4)
        assert _cosine_sim(vr.grad, gv_fd) > 0.995, f"Custom friction gv cos={_cosine_sim(vr.grad, gv_fd):.5f}"
        assert _cosine_sim(ur.grad, gu_fd) > 0.995, f"Custom friction gu cos={_cosine_sim(ur.grad, gu_fd):.5f}"
    finally:
        sim_fr.close()

    # 2c. Mutated engine config between forward() and backward() -> 0-ULP bit-exact via ctx snapshot!
    sim_m = G1CudaSim(
        1, substeps=2, dt=0.005, max_iterations=24, floor_friction=0.8,
        use_implicit_stiffness=True, warm_start=False, device=dev, model_path=BAKED_SM,
    )
    try:
        cot_q = torch.randn_like(q_st); cot_v = torch.randn_like(v_st)
        # Baseline (unmutated)
        q1 = q_st.clone().requires_grad_(True); v1 = v_st.clone().requires_grad_(True); u1 = u_st.clone().requires_grad_(True)
        qo1, vo1 = sim_m.step(q1, v1, u1, clear_ws=True)
        ((qo1 * cot_q).sum() + (vo1 * cot_v).sum()).backward()

        # Mutated AFTER forward, BEFORE backward!
        q2 = q_st.clone().requires_grad_(True); v2 = v_st.clone().requires_grad_(True); u2 = u_st.clone().requires_grad_(True)
        qo2, vo2 = sim_m.step(q2, v2, u2, clear_ws=True)
        sim_m.dt = 0.05
        sim_m.substeps = 1
        sim_m.floor_friction = 99.0
        sim_m.use_implicit_stiffness = False
        sim_m.enable_gravity = False
        ((qo2 * cot_q).sum() + (vo2 * cot_v).sum()).backward()

        assert torch.equal(q1.grad, q2.grad), "G1CudaSim backward corrupted by post-fwd mutation (gq)!"
        assert torch.equal(v1.grad, v2.grad), "G1CudaSim backward corrupted by post-fwd mutation (gv)!"
        assert torch.equal(u1.grad, u2.grad), "G1CudaSim backward corrupted by post-fwd mutation (gu)!"
    finally:
        sim_m.close()

    # Same mutation test on G1TaskEngine.step_kin_bm_indexed_diff!
    eng_m = G1TaskEngine(2, max_horizon=2, substeps=2, dt=0.005, floor_friction=1.0, anchor_pelvis=False, device=dev, model_path=BAKED_SM)
    try:
        q_e = _make_stand_q(2, eng_m.q0, dev, z=0.74)
        v_e = 0.1 * torch.randn((2, G1_NV), device=dev)
        a_e = 0.1 * torch.randn((2, G1_NU), device=dev)
        pa_e = torch.zeros_like(a_e)
        ref_q = q_e.clone()
        ref_bp = torch.zeros((2, BM_NUM_BODIES, 3), device=dev)
        ref_bq = torch.zeros((2, BM_NUM_BODIES, 4), device=dev); ref_bq[..., 0] = 1.0
        ref_bl = torch.zeros((2, BM_NUM_BODIES, 3), device=dev)
        ref_ba = torch.zeros((2, BM_NUM_BODIES, 3), device=dev)
        idx = torch.arange(2, dtype=torch.int32, device=dev)
        fresh = torch.zeros((2,), dtype=torch.uint8, device=dev)

        def _fwd_bwd(mutate: bool):
            qr = q_e.clone().requires_grad_(True)
            vr = v_e.clone().requires_grad_(True)
            ar = a_e.clone().requires_grad_(True)
            u = eng_m.ctrl_of(ar, eng_m.q0)
            qo, vo, _, rew, _, prop, anc, rerr = eng_m.step_kin_bm_indexed_diff(
                qr, vr, None, u, ar, pa_e, None, None, None,
                ref_q, ref_bp, ref_bq, ref_bl, ref_ba, idx, idx, fresh, slot=0,
            )
            if mutate:
                eng_m.dt = 0.09
                eng_m.floor_friction = 77.0
                eng_m.anchor_pelvis = True
                eng_m.w_action_rate = -50.0
                eng_m.use_implicit_stiffness = False
            (rew.sum() + prop.sum() + anc.sum() + rerr.sum()).backward()
            return qr.grad.clone(), vr.grad.clone(), ar.grad.clone()

        g_ref = _fwd_bwd(mutate=False)
        g_mut = _fwd_bwd(mutate=True)
        for k, (a, b) in enumerate(zip(g_ref, g_mut)):
            assert torch.equal(a, b), f"G1TaskEngine backward corrupted by post-fwd mutation (tensor {k})!"
    finally:
        eng_m.close()

    # 2d. Interleaved vs stably sorted `pts[]` bit-exactness after `g1_engine_create`!
    raw_sm = BAKED_SM.read_bytes()
    hdr_sm = _G1CudaModelHeader.from_buffer_copy(raw_sm)
    pts_list = [hdr_sm.pts[i] for i in range(hdr_sm.num_pts)]
    # Group by body_idx preserving within-body order, then interleave round-robin across bodies!
    by_body: dict[int, list] = {}
    for p in pts_list:
        by_body.setdefault(int(p.body_idx), []).append(p)
    interleaved = []
    body_keys = sorted(by_body.keys(), reverse=True)
    while any(by_body[b] for b in body_keys):
        for b in body_keys:
            if by_body[b]:
                interleaved.append(by_body[b].pop(0))
    assert len(interleaved) == hdr_sm.num_pts
    hdr_inter = _G1CudaModelHeader.from_buffer_copy(raw_sm)
    for i, p in enumerate(interleaved):
        hdr_inter.pts[i] = p

    sim_orig = G1CudaSim(4, substeps=4, dt=0.005, max_iterations=16, floor_friction=1.0, use_implicit_stiffness=True, device=dev, model_bytes=raw_sm)
    sim_inter = G1CudaSim(4, substeps=4, dt=0.005, max_iterations=16, floor_friction=1.0, use_implicit_stiffness=True, device=dev, model_bytes=bytes(hdr_inter))
    try:
        assert sim_orig.model_hash == sim_inter.model_hash, "Stable sort by body_idx should yield identical model_hash!"
        q4 = _make_stand_q(4, torch.tensor(list(hdr_sm.init_qpos[7:36]), device=dev), dev, z=0.73)
        q4[:, 7:] += 0.05 * torch.randn((4, G1_NU), device=dev)
        v4 = 0.2 * torch.randn((4, G1_NV), device=dev)
        u4 = q4[:, 7:] + 0.1 * torch.randn((4, G1_NU), device=dev)
        cot_q = torch.randn_like(q4); cot_v = torch.randn_like(v4)

        def _eval_s(s: G1CudaSim):
            qr = q4.clone().requires_grad_(True); vr = v4.clone().requires_grad_(True); ur = u4.clone().requires_grad_(True)
            qo, vo = s.step(qr, vr, ur, clear_ws=True)
            ((qo * cot_q).sum() + (vo * cot_v).sum()).backward()
            return qo.detach(), vo.detach(), qr.grad.clone(), vr.grad.clone(), ur.grad.clone()

        r1, r2 = _eval_s(sim_orig), _eval_s(sim_inter)
        for idx_t, (a, b) in enumerate(zip(r1, r2)):
            assert torch.equal(a, b), f"Interleaved pts[] not 0-ULP identical after stable sort (tensor {idx_t})!"
    finally:
        sim_orig.close()
        sim_inter.close()

    # 2e. Pelvis-MDP alignment (`anchor_pelvis=1`): FD VJP cos > 0.9999 + EXACT ZERO waist gradient + link-origin vel `Vb`!
    W_p = 4
    eng_pel = G1TaskEngine(W_p, max_horizon=2, anchor_pelvis=True, model_path=BAKED_SM, device=dev)
    eng_tor = G1TaskEngine(W_p, max_horizon=2, anchor_pelvis=False, model_path=BAKED_SM, device=dev)
    try:
        q_p = _make_stand_q(W_p, eng_pel.q0, dev, z=0.77)
        q_p[:, :3] += 0.05 * torch.randn((W_p, 3), device=dev)
        q_p[:, 3:7] += 0.12 * torch.randn((W_p, 4), device=dev)
        q_p[:, 3:7] = q_p[:, 3:7] / q_p[:, 3:7].norm(dim=-1, keepdim=True)
        q_p[:, 7:] += 0.15 * torch.randn((W_p, G1_NU), device=dev)
        v_p = 0.25 * torch.randn((W_p, G1_NV), device=dev)
        a_p = 0.2 * torch.randn((W_p, G1_NU), device=dev)
        pa_p = 0.2 * torch.randn((W_p, G1_NU), device=dev)

        # Build realistic reference via kin_fwd on slightly perturbed pose
        q_ref = q_p.clone()
        q_ref[:, :3] += 0.03 * torch.randn((W_p, 3), device=dev)
        q_ref[:, 3:7] += 0.08 * torch.randn((W_p, 4), device=dev)
        q_ref[:, 3:7] = q_ref[:, 3:7] / q_ref[:, 3:7].norm(dim=-1, keepdim=True)
        q_ref[:, 7:] += 0.1 * torch.randn((W_p, G1_NU), device=dev)
        v_ref = 0.2 * torch.randn((W_p, G1_NV), device=dev)
        rxp, rxq, rcv = eng_pel.kin_fwd(q_ref, v_ref)
        lids = list(BM_LINK_IDS)
        ref_bp = rxp[:, lids].contiguous()
        ref_bq = rxq[:, lids].contiguous()
        ref_bl = rcv[:, lids, 3:6].contiguous()
        ref_ba = rcv[:, lids, 0:3].contiguous()
        idx_p = torch.arange(W_p, dtype=torch.int32, device=dev)
        fresh_p = torch.zeros((W_p,), dtype=torch.uint8, device=dev)

        # (i) Verify analytical VJP vs central FD (cos > 0.9999) for BOTH bm_obs_rew_diff & k_kin_bm_obs_rew_indexed_v4
        w_rew = torch.randn((W_p,), device=dev)
        w_prop = torch.randn((W_p, BM_PROPRIO_DIM), device=dev) * 0.2
        w_anc = torch.randn((W_p, BM_ANCHOR_DIM), device=dev)
        w_rerr = torch.randn((W_p, BM_ROOT_ERR_DIM), device=dev)
        w_mberr = torch.randn((W_p, BM_MBERR_DIM), device=dev) * 0.1

        # Test bm_obs_rew_diff + kin_diff composition with anchor_pelvis=True
        qr = q_p.clone().requires_grad_(True)
        vr = v_p.clone().requires_grad_(True)
        xp, xq, cv = eng_pel.kin_diff(qr, vr)
        rew, tp, _, prop, anc, rerr = eng_pel.bm_obs_rew_diff(
            qr, vr, xp, xq, cv, a_p, pa_p, None,
            q_ref, q_ref, None, ref_bp, ref_bq, ref_bl, ref_ba, fresh_p,
        )
        loss_bm = ((rew + tp) * w_rew).sum() + (prop * w_prop).sum() + (anc * w_anc).sum() + (rerr * w_rerr).sum()
        loss_bm.backward()

        eps = 2e-4
        gq_fd = torch.zeros_like(q_p)
        for j in range(G1_NQ):
            qp = q_p.clone(); qp[:, j] += eps
            qm = q_p.clone(); qm[:, j] -= eps
            if 3 <= j < 7:
                qp[:, 3:7] = qp[:, 3:7] / qp[:, 3:7].norm(dim=-1, keepdim=True)
                qm[:, 3:7] = qm[:, 3:7] / qm[:, 3:7].norm(dim=-1, keepdim=True)
            with torch.no_grad():
                xpp, xqp, cvp = eng_pel.kin_fwd(qp, v_p)
                rp, tpp, _, pp, ap, rep = eng_pel.bm_obs_rew_notape(qp, v_p, xpp, xqp, cvp, a_p, pa_p, None, q_ref, q_ref, None, ref_bp, ref_bq, ref_bl, ref_ba, fresh_p)
                lp = ((rp + tpp) * w_rew) + (pp * w_prop).sum(-1) + (ap * w_anc).sum(-1) + (rep * w_rerr).sum(-1)
                xpm, xqm, cvm = eng_pel.kin_fwd(qm, v_p)
                rm, tpm, _, pm, am, rem = eng_pel.bm_obs_rew_notape(qm, v_p, xpm, xqm, cvm, a_p, pa_p, None, q_ref, q_ref, None, ref_bp, ref_bq, ref_bl, ref_ba, fresh_p)
                lm = ((rm + tpm) * w_rew) + (pm * w_prop).sum(-1) + (am * w_anc).sum(-1) + (rem * w_rerr).sum(-1)
            gq_fd[:, j] = (lp - lm) / (2.0 * eps)

        gv_fd = torch.zeros_like(v_p)
        for j in range(G1_NV):
            vp = v_p.clone(); vp[:, j] += eps
            vm = v_p.clone(); vm[:, j] -= eps
            with torch.no_grad():
                xpp, xqp, cvp = eng_pel.kin_fwd(q_p, vp)
                rp, tpp, _, pp, ap, rep = eng_pel.bm_obs_rew_notape(q_p, vp, xpp, xqp, cvp, a_p, pa_p, None, q_ref, q_ref, None, ref_bp, ref_bq, ref_bl, ref_ba, fresh_p)
                lp = ((rp + tpp) * w_rew) + (pp * w_prop).sum(-1) + (ap * w_anc).sum(-1) + (rep * w_rerr).sum(-1)
                xpm, xqm, cvm = eng_pel.kin_fwd(q_p, vm)
                rm, tpm, _, pm, am, rem = eng_pel.bm_obs_rew_notape(q_p, vm, xpm, xqm, cvm, a_p, pa_p, None, q_ref, q_ref, None, ref_bp, ref_bq, ref_bl, ref_ba, fresh_p)
                lm = ((rm + tpm) * w_rew) + (pm * w_prop).sum(-1) + (am * w_anc).sum(-1) + (rem * w_rerr).sum(-1)
            gv_fd[:, j] = (lp - lm) / (2.0 * eps)

        cos_q_bm = _cosine_sim(
            torch.cat([qr.grad[:, :3], qr.grad[:, 7:]], dim=-1),
            torch.cat([gq_fd[:, :3], gq_fd[:, 7:]], dim=-1),
        )
        cos_v_bm = _cosine_sim(vr.grad, gv_fd)
        assert cos_q_bm > 0.9999, f"anchor_pelvis=1 bm_obs_rew_vjp gq cos={cos_q_bm:.6f} <= 0.9999"
        assert cos_v_bm > 0.9999, f"anchor_pelvis=1 bm_obs_rew_vjp gv cos={cos_v_bm:.6f} <= 0.9999"

        # (ii) Test fused k_kin_bm_obs_rew_indexed_fwd/vjp (including out_mberr!) via step_kin_bm_indexed_v4
        # Compare fused V4 forward + V4 VJP against direct kin_bm_obs_rew_indexed_v4_fwd central FD!
        tcfg_pel = eng_pel._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        def _v4_fwd_loss(qi: torch.Tensor, vi: torch.Tensor) -> float:
            o_r = torch.empty((W_p,), device=dev)
            o_t = torch.empty((W_p,), device=dev)
            o_p = torch.empty((W_p, BM_PROPRIO_DIM), device=dev)
            o_a = torch.empty((W_p, BM_ANCHOR_DIM), device=dev)
            o_re = torch.empty((W_p, BM_ROOT_ERR_DIM), device=dev)
            o_mb = torch.empty((W_p, BM_MBERR_DIM), device=dev)
            rc = eng_pel._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
                ctypes.byref(tcfg_pel), W_p, 1,
                _ptr(qi), _ptr(vi), _ptr(a_p), _ptr(pa_p), ctypes.c_void_p(0),
                _ptr(q_ref), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
                _ptr(idx_p), _ptr(idx_p), _ptr(fresh_p),
                _ptr(o_r), _ptr(o_t), _ptr(o_p), _ptr(o_a), _ptr(o_re), _ptr(o_mb),
                ctypes.c_void_p(0), st,
            )
            assert rc == 0
            return float(((o_r * w_rew).sum() + (o_p * w_prop).sum() + (o_a * w_anc).sum() + (o_re * w_rerr).sum() + (o_mb * w_mberr).sum()).double().item())

        # Analytical VJP of fused kin_bm_obs_rew_indexed_v4 via step_kin_bm_indexed_v4_bwd?
        # Even cleaner: call g1_launch_step_kin_bm_indexed_v4_fwd/bwd with pure anchor loss AND check exact zero waist grad!
        # And check fused k_kin_bm_obs_rew_indexed_vjp directly via step_kin_bm_indexed_diff (zero-step or 1-substep FD)
        # First check exact ZERO waist gradient (joints 12,13,14 -> qpos cols 19,20,21) on pure `out_anc` loss!
        for eng_chk, is_pelvis in ((eng_pel, True), (eng_tor, False)):
            qr_a = q_p.clone().requires_grad_(True)
            vr_a = v_p.clone().requires_grad_(True)
            xp_a, xq_a, cv_a = eng_chk.kin_diff(qr_a, vr_a)
            _, _, _, _, anc_a, _ = eng_chk.bm_obs_rew_diff(
                qr_a, vr_a, xp_a, xq_a, cv_a, a_p, pa_p, None,
                q_ref, q_ref, None, ref_bp, ref_bq, ref_bl, ref_ba, fresh_p,
            )
            (anc_a * w_anc).sum().backward()
            waist_grad_max = float(qr_a.grad[:, 19:22].abs().max().item())
            if is_pelvis:
                assert waist_grad_max == 0.0, f"anchor_pelvis=1 must have EXACT 0.0 waist gradient on anchor loss, got {waist_grad_max}"
                assert float(qr_a.grad[:, 0:7].abs().max().item()) > 1e-3, "Pelvis root must receive non-zero anchor gradient!"
            else:
                assert waist_grad_max > 1e-3, f"anchor_pelvis=0 (torso) should have non-zero waist gradient, got {waist_grad_max}"

        # Also verify fused k_kin_bm_obs_rew_indexed_vjp FD cos > 0.9999 including out_mberr (with substeps=1, airborne!)
        # Actually test fused k_kin_bm_obs_rew_indexed_vjp directly with step_kin_bm_indexed_v4_bwd on a single airborne substep
        eng_air = G1TaskEngine(
            W_p, max_horizon=1, substeps=1, dt=0.005, max_iterations=24, solver_tol=1e-6,
            clamp_mode=1, anchor_pelvis=True, model_path=BAKED_SM, device=dev,
        )
        try:
            q_air = q_p.clone(); q_air[:, 2] = 2.0
            u_air = q_air[:, 7:].clone()
            tape_air = torch.empty((1, W_p, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)
            scfg_a = eng_air._make_sim_cfg(W_p, record_tape=True)
            tcfg_a = eng_air._make_task_cfg()
            qo_a = torch.empty_like(q_air); vo_a = torch.empty_like(v_p); wso_a = torch.empty_like(v_p)
            o_r = torch.empty((W_p,), device=dev); o_t = torch.empty((W_p,), device=dev)
            o_p = torch.empty((W_p, BM_PROPRIO_DIM), device=dev)
            o_an = torch.empty((W_p, BM_ANCHOR_DIM), device=dev)
            o_re = torch.empty((W_p, BM_ROOT_ERR_DIM), device=dev)
            o_mb = torch.empty((W_p, BM_MBERR_DIM), device=dev)
            rc = eng_air._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
                ctypes.byref(scfg_a), ctypes.byref(tcfg_a), 1,
                _ptr(q_air), _ptr(v_p), ctypes.c_void_p(0), _ptr(u_air), _ptr(a_p), _ptr(pa_p),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                _ptr(q_ref), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
                _ptr(idx_p), _ptr(idx_p), _ptr(fresh_p),
                1, _ptr(tape_air), 1,
                _ptr(qo_a), _ptr(vo_a), _ptr(wso_a),
                _ptr(o_r), _ptr(o_t), _ptr(o_p), _ptr(o_an), _ptr(o_re),
                ctypes.c_void_p(0), _ptr(o_mb), st,
            )
            assert rc == 0
            acfg_a = eng_air._make_adj_cfg(W_p)
            gq_tot = torch.empty_like(q_air); gv_tot = torch.empty_like(v_p)
            gq_in = torch.empty_like(q_air); gv_in = torch.empty_like(v_p)
            gu_in = torch.empty_like(u_air); ga_in = torch.empty_like(a_p); gpa_in = torch.empty_like(pa_p)
            rc = eng_air._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                ctypes.byref(acfg_a), ctypes.byref(tcfg_a), 1,
                _ptr(tape_air), _ptr(qo_a), _ptr(vo_a), _ptr(u_air), _ptr(a_p), _ptr(pa_p),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                _ptr(q_ref), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
                _ptr(idx_p), _ptr(idx_p), _ptr(fresh_p),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                _ptr(w_rew), _ptr(w_prop), _ptr(w_anc), _ptr(w_rerr), _ptr(w_mberr),
                _ptr(gq_tot), _ptr(gv_tot),
                _ptr(gq_in), _ptr(gv_in), _ptr(gu_in), _ptr(ga_in), _ptr(gpa_in),
                1, st,
            )
            assert rc == 0

            # Central FD of fused V4 forward w.r.t. u_air (full Step + Kin + BM + mberr chain!)
            gu_fd = torch.zeros_like(u_air)
            scfg_nt = eng_air._make_sim_cfg(W_p, record_tape=False)
            for j in range(G1_NU):
                for sgn, mul in ((+1.0, +1.0), (-1.0, -1.0)):
                    uu = u_air.clone(); uu[:, j] += sgn * eps
                    rc = eng_air._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
                        ctypes.byref(scfg_nt), ctypes.byref(tcfg_a), 1,
                        _ptr(q_air), _ptr(v_p), ctypes.c_void_p(0), _ptr(uu), _ptr(a_p), _ptr(pa_p),
                        ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                        _ptr(q_ref), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
                        _ptr(idx_p), _ptr(idx_p), _ptr(fresh_p),
                        1, ctypes.c_void_p(0), 1,
                        _ptr(qo_a), _ptr(vo_a), _ptr(wso_a),
                        _ptr(o_r), _ptr(o_t), _ptr(o_p), _ptr(o_an), _ptr(o_re),
                        ctypes.c_void_p(0), _ptr(o_mb), st,
                    )
                    assert rc == 0
                    val = ((o_r * w_rew) + (o_p * w_prop).sum(-1) + (o_an * w_anc).sum(-1) + (o_re * w_rerr).sum(-1) + (o_mb * w_mberr).sum(-1))
                    gu_fd[:, j] += mul * val / (2.0 * eps)
            cos_v4 = _cosine_sim(gu_in, gu_fd)
            assert cos_v4 > 0.9999, f"anchor_pelvis=1 fused V4 (incl. mberr) gu cos={cos_v4:.6f} <= 0.9999"
        finally:
            eng_air.close()

        # (iii) Verify `use_link_origin_vel=1` (Vb) vs `0` (legacy Vcom) in `bones_materialize_ref`!
        # Compact 71-col ref format: [root_pos(3), root_quat_wxyz(4), q(29), root_lin_w(3), root_ang_w(3), qd(29)]
        ref71 = torch.zeros((W_p, 71), dtype=torch.float32, device=dev)
        ref71[:, 0:3] = q_p[:, 0:3]
        ref71[:, 3] = q_p[:, 6]      # w
        ref71[:, 4:7] = q_p[:, 3:6]  # xyz
        ref71[:, 7:36] = q_p[:, 7:36]
        # Convert body-frame angular vel in v_p[:, 3:6] to world-frame for ref71[:, 39:42]
        xp_ref, xq_ref, cv_ref = eng_pel.kin_fwd(q_p, v_p)
        ref71[:, 36:39] = v_p[:, 0:3]
        ref71[:, 39:42] = cv_ref[:, 2, 0:3]  # pelvis world angular velocity!
        ref71[:, 42:71] = v_p[:, 6:35]
        frames_i32 = torch.arange(W_p, dtype=torch.int32, device=dev)
        ref_last_i32 = torch.full((W_p,), W_p - 1, dtype=torch.int32, device=dev)

        out_lin_vb = torch.empty((W_p, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        out_lin_vcom = torch.empty((W_p, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        # Default on eng_pel (anchor_pelvis=True) -> link-origin vel Vb!
        eng_pel.bones_materialize_ref(ref71, frames_i32, ref_last_i32=ref_last_i32, out_body_lin_vel=out_lin_vb)
        # Default on eng_tor (anchor_pelvis=False) -> legacy Vcom!
        eng_tor.bones_materialize_ref(ref71, frames_i32, ref_last_i32=ref_last_i32, out_body_lin_vel=out_lin_vcom)

        expected_vb = cv_ref[:, list(BM_LINK_IDS), 3:6]
        err_vb = float((out_lin_vb - expected_vb).abs().max().item())
        diff_vcom = float((out_lin_vcom - expected_vb).abs().max().item())
        assert err_vb < 1e-5, f"use_link_origin_vel=1 Vb mismatch vs kin_fwd: {err_vb:.2e}"
        assert diff_vcom > 1e-3, f"Expected legacy Vcom to differ from Vb when rotating, got {diff_vcom:.2e}"
    finally:
        eng_pel.close()
        eng_tor.close()


# ============================================================================
# TEST 3: Contact Capacity (56-60 Zero Truncation) + >64 Overflow Flag (bit 10)
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_3_contact_capacity_64_and_overflow_flag() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(303)

    # 3a. 56-60 contacts: zero truncation, zero overflow flag, finite & FD-accurate!
    q_pr, v_pr, u_pr, nc = _make_pose_with_target_contacts(BAKED_MODE_B, kind="prone", device=dev)
    assert 56 <= nc <= 60, f"Expected 56..60 active contacts on prone pose, got {nc}"

    sim = G1CudaSim(
        1, substeps=2, dt=0.005, max_iterations=40, solver_tol=1e-7,
        floor_friction=1.0, use_implicit_stiffness=True, warm_start=False,
        clamp_mode=1, device=dev, model_path=BAKED_MODE_B,
    )
    try:
        sim.enable_stats()
        tape = torch.empty((2, 1, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)
        qo = torch.empty_like(q_pr); vo = torch.empty_like(v_pr)
        sim.step_into(q_pr, v_pr, u_pr, qo, vo, substeps=2, clear_ws=True, record_tape=True, tape_u8=tape)
        torch.cuda.synchronize(dev)

        ncf = _read_tape_ncf(tape).cpu().numpy()
        n0 = int(ncf[0, 0]) & 0xFF
        assert 56 <= n0 <= 60, f"Tape substep 0 expected 56..60 contacts, got {n0}"
        assert (int(ncf[0, 0]) & G1_FLAG_CON_OVERFLOW) == 0, "Overflow flag must be 0 when nc <= 64!"
        st_56 = sim.read_stats()
        assert st_56["con_overflow"] == 0, f"Unexpected overflow count: {st_56}"
        assert torch.isfinite(qo).all() and torch.isfinite(vo).all()

        # Verify adjoint runs cleanly and matches FD at 56-60 contacts (small velocity avoids v=0 stick/slip kink)
        v_fd_test = 0.05 * torch.randn_like(v_pr)
        cot_q = torch.randn_like(q_pr); cot_v = torch.randn_like(v_pr)
        qr = q_pr.clone().requires_grad_(True); vr = v_fd_test.clone().requires_grad_(True); ur = u_pr.clone().requires_grad_(True)
        qo1, vo1 = sim.step(qr, vr, ur, substeps=1, clear_ws=True)
        ((qo1 * cot_q).sum() + (vo1 * cot_v).sum()).backward()
        _, gv_fd, gu_fd = _central_fd_sim_vjp(sim, q_pr, v_fd_test, u_pr, cot_q, cot_v, substeps=1, eps=1e-4)
        assert _cosine_sim(vr.grad, gv_fd) > 0.995
        assert _cosine_sim(ur.grad, gu_fd) > 0.999

        # 3b. >64 contacts (all 72 pts of g1_mode_b.bin below floor!): bit 10 set, capped at 64, ZERO OOB!
        sim.reset_stats()
        q_ov = q_pr.clone()
        q_ov[:, 2] = -2.0  # all 72 contact points deeply below z=0!
        # Allocate padded tape with canary bytes before and after to verify ZERO out-of-bounds writes!
        canary_len = 1024
        big_buf = torch.full((canary_len * 2 + 2 * 1 * G1_TAPE_BYTES,), 0xA5, dtype=torch.uint8, device=dev)
        tape_ov = big_buf[canary_len : canary_len + 2 * 1 * G1_TAPE_BYTES].view(2, 1, G1_TAPE_BYTES)
        sim.clear_warm_start()
        sim.step_into(q_ov, v_pr, u_pr, qo, vo, substeps=2, clear_ws=True, record_tape=True, tape_u8=tape_ov)
        torch.cuda.synchronize(dev)

        # Verify canaries untouched (ZERO OOB!)
        assert bool((big_buf[:canary_len] == 0xA5).all().item()), "Memory corruption before tape buffer!"
        assert bool((big_buf[canary_len + 2 * G1_TAPE_BYTES :] == 0xA5).all().item()), "Memory corruption after tape buffer!"

        ncf_ov = _read_tape_ncf(tape_ov).cpu().numpy()
        for sub in range(2):
            flags = int(ncf_ov[sub, 0])
            assert (flags & 0xFF) == G1_MAX_CONTACTS, f"Expected capped n_contacts==64, got {flags & 0xFF}"
            assert (flags & G1_FLAG_CON_OVERFLOW) != 0, f"Expected G1_FLAG_CON_OVERFLOW (bit 10) set, got 0x{flags:x}"
        st_ov = sim.read_stats()
        assert st_ov["con_overflow"] == 2, f"Expected stats['con_overflow']==2, got {st_ov}"
        assert torch.isfinite(qo).all() and torch.isfinite(vo).all()

        # Verify adjoint handles capped 64-contact overflow tape cleanly with zero illegal memory access
        gq_in = torch.empty_like(q_ov); gv_in = torch.empty_like(v_pr); gu_in = torch.empty_like(u_pr)
        sim.adjoint_into(tape_ov, u_pr, cot_q, cot_v, gq_in, gv_in, gu_in, substeps=2)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(gq_in).all() and torch.isfinite(gv_in).all() and torch.isfinite(gu_in).all()
    finally:
        sim.close()


# ============================================================================
# TEST 4: Bit-8 Non-Convergence (`max_iterations=1`) & `adj_failed` Masking
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_4_bit8_nonconv_and_adj_failed_masking() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(404)
    W = 32
    eng = G1TaskEngine(
        W, max_horizon=1, substeps=2, dt=0.005, max_iterations=1, solver_tol=1e-7,
        floor_friction=1.0, use_implicit_stiffness=True, warm_start=False,
        device=dev, model_path=BAKED_SM,
    )
    try:
        eng.enable_stats()

        # First half (0..15): airborne, zero vel, ctrl == q -> converges in 1 Newton iter!
        # Second half (16..31): high-velocity multi-contact floor slam -> fails to converge in 1 iter (bit 8)!
        q_in = _make_stand_q(W, eng.q0, dev, z=2.0)
        v_in = torch.zeros((W, G1_NV), device=dev)
        q_in[16:, 2] = 0.68
        q_in[16:, 7:] += 0.35 * torch.randn((16, G1_NU), device=dev)
        v_in[16:, 2] = -12.0
        v_in[16:, 0] = 6.0
        v_in[16:, 6:] = 8.0 * torch.randn((16, G1_NU), device=dev)
        a_nm = torch.zeros((W, G1_NU), device=dev)
        a_nm[16:] = 1.5 * torch.randn((16, G1_NU), device=dev)
        ctrl = eng.q0.unsqueeze(0).expand(W, -1).clone()
        ctrl[16:] = eng.q0.unsqueeze(0) + eng.action_scale.unsqueeze(0) * a_nm[16:]
        pa = torch.zeros((W, G1_NU), device=dev)

        ref_q = _make_stand_q(W, eng.q0, dev, z=0.78)
        rxp, rxq, rcv = eng.kin_fwd(ref_q, torch.zeros((W, G1_NV), device=dev))
        lids = list(BM_LINK_IDS)
        ref_bp = rxp[:, lids].contiguous()
        ref_bq = rxq[:, lids].contiguous()
        ref_bl = rcv[:, lids, 3:6].contiguous()
        ref_ba = rcv[:, lids, 0:3].contiguous()
        idx = torch.arange(W, dtype=torch.int32, device=dev)
        fresh = torch.zeros((W,), dtype=torch.uint8, device=dev)

        tape = torch.empty((2, W, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)
        q_out = torch.empty_like(q_in); v_out = torch.empty_like(v_in); ws_out = torch.empty_like(v_in)
        o_r = torch.empty((W,), device=dev); o_t = torch.empty((W,), device=dev)
        o_p = torch.empty((W, BM_PROPRIO_DIM), device=dev)
        o_an = torch.empty((W, BM_ANCHOR_DIM), device=dev)
        o_re = torch.empty((W, BM_ROOT_ERR_DIM), device=dev)
        o_mb = torch.empty((W, BM_MBERR_DIM), device=dev)

        scfg = eng._make_sim_cfg(W, record_tape=True)
        tcfg = eng._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
            ctypes.byref(scfg), ctypes.byref(tcfg), 1,
            _ptr(q_in), _ptr(v_in), ctypes.c_void_p(0), _ptr(ctrl), _ptr(a_nm), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(ref_q), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            1, _ptr(tape), 1,
            _ptr(q_out), _ptr(v_out), _ptr(ws_out),
            _ptr(o_r), _ptr(o_t), _ptr(o_p), _ptr(o_an), _ptr(o_re),
            ctypes.c_void_p(0), _ptr(o_mb), st,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)

        ncf = _read_tape_ncf(tape)  # [2, W]
        any_nonconv = (((ncf & G1_FLAG_NONCONV) != 0).any(dim=0))
        good_mask = ~any_nonconv
        bad_mask = any_nonconv
        assert int(good_mask[:16].sum().item()) == 16, "Airborne worlds 0..15 must converge in 1 iter!"
        assert int(bad_mask[16:].sum().item()) >= 12, f"Expected >=12 non-convergent worlds in 16..31, got {int(bad_mask[16:].sum().item())}"
        stats = eng.read_stats()
        assert stats["nonconv"] > 0, f"Expected stats['nonconv'] > 0, got {stats}"

        # Run v4_bwd (default allow_nonconv=False -> fail-closed!)
        acfg = eng._make_adj_cfg(W)
        gq_tot = torch.empty_like(q_in); gv_tot = torch.empty_like(v_in)
        gq_in = torch.full_like(q_in, 123.0); gv_in = torch.full_like(v_in, 123.0)
        gctrl = torch.full_like(ctrl, 123.0); ga_bm = torch.full_like(a_nm, 0.5); gpa_out = torch.empty_like(pa)
        g_rew = torch.ones((W,), device=dev)
        g_q = torch.randn((W, G1_NQ), device=dev)
        g_v = torch.randn((W, G1_NV), device=dev)

        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
            ctypes.byref(acfg), ctypes.byref(tcfg), 1,
            _ptr(tape), _ptr(q_out), _ptr(v_out), _ptr(ctrl), _ptr(a_nm), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(ref_q), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            _ptr(g_q), _ptr(g_v), _ptr(g_rew),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(ga_bm), _ptr(gpa_out),
            1, st,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)

        af = eng.last_adj_failed[:W].bool()
        assert torch.equal(af, bad_mask), f"adj_failed must exactly match bit-8 nonconv mask!"
        assert float(gq_in[bad_mask].abs().max().item()) == 0.0, "gq_in must be exact 0.0 on bit-8 worlds!"
        assert float(gv_in[bad_mask].abs().max().item()) == 0.0, "gv_in must be exact 0.0 on bit-8 worlds!"
        assert float(gctrl[bad_mask].abs().max().item()) == 0.0, "gctrl must be exact 0.0 on bit-8 worlds!"
        assert float(gctrl[good_mask].abs().max().item()) > 1e-4, "Healthy worlds must retain non-zero gctrl!"

        # End-to-end propagation into `g1_launch_bwd_ctrl_rms_v5` (with bad_k=0 -> relies strictly on adj_failed!)
        zeros_u8 = torch.zeros((W,), dtype=torch.uint8, device=dev)
        alpha_t = torch.tensor([0.05], dtype=torch.float32, device=dev)
        ok_phys = torch.ones((W,), dtype=torch.uint8, device=dev)
        ok_suffix = torch.ones((W,), dtype=torch.uint8, device=dev)
        ga_out = torch.full((W, G1_NU), 99.0, dtype=torch.float32, device=dev)
        ga_phys_out = torch.full((W, G1_NU), 99.0, dtype=torch.float32, device=dev)
        sob_ga_out = torch.full((W, G1_NU), 99.0, dtype=torch.float32, device=dev)
        sob_valid_out = torch.ones((W,), dtype=torch.uint8, device=dev)
        d_logp_out = torch.full((W,), 99.0, dtype=torch.float32, device=dev)
        phys_w_sum = torch.zeros((1,), dtype=torch.float32, device=dev)
        row_sq = torch.empty((W,), dtype=torch.float32, device=dev)
        row_fin_all = torch.empty((W,), dtype=torch.uint8, device=dev)
        row_fin_phys = torch.empty((W,), dtype=torch.uint8, device=dev)
        accum = torch.zeros((8,), dtype=torch.float32, device=dev)

        bargs = _BwdCtrlRmsArgs(
            num_worlds=W,
            residual_action=1,
            has_gpa_next=0,
            is_last_step=0,
            do_sob_out=1,
            do_phys_out=1,
            write_clip_stats=0,
            action_range=10.0,
            kappa=3.0,
            gamma=0.99,
            a_nm=_ptr(a_nm),
            frame_post=_ptr(idx),
            ref_qpos_table=_ptr(ref_q),
            gctrl=_ptr(gctrl),
            ga_bm=_ptr(ga_bm),
            gpa_next=ctypes.c_void_p(0),
            term_k=_ptr(zeros_u8),
            done_k=_ptr(zeros_u8),
            trunc_k=_ptr(zeros_u8),
            bad_k=_ptr(zeros_u8),
            alpha_ptr=_ptr(alpha_t),
            ok_phys=_ptr(ok_phys),
            ok_suffix=_ptr(ok_suffix),
            ga_out=_ptr(ga_out),
            ga_phys_out=_ptr(ga_phys_out),
            sob_ga_out=_ptr(sob_ga_out),
            sob_valid_out=_ptr(sob_valid_out),
            d_logp_out=_ptr(d_logp_out),
            phys_w_sum=_ptr(phys_w_sum),
            clip_stats=ctypes.c_void_p(0),
            row_sq=_ptr(row_sq),
            row_fin_all=_ptr(row_fin_all),
            row_fin_phys=_ptr(row_fin_phys),
            accum=_ptr(accum),
        )
        # Note: `_EngineBoundLib` auto-binds `bargs.bm` and `bargs.adj_failed`!
        rc = eng._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
        assert rc == 0
        torch.cuda.synchronize(dev)

        n_good = int(good_mask.sum().item())
        assert int(ok_phys[bad_mask].max().item()) == 0, "ok_phys must be 0 on bit-8 worlds!"
        assert int(ok_suffix[bad_mask].max().item()) == 0, "ok_suffix must be 0 on bit-8 worlds!"
        assert float(ga_out[bad_mask].abs().max().item()) == 0.0, "ga_out must be 0.0 on bit-8 worlds!"
        assert float(ga_phys_out[bad_mask].abs().max().item()) == 0.0, "ga_phys_out must be 0.0 on bit-8 worlds!"
        assert float(sob_ga_out[bad_mask].abs().max().item()) == 0.0, "sob_ga_out must be 0.0 on bit-8 worlds!"
        assert int(sob_valid_out[bad_mask].max().item()) == 0, "sob_valid_out must be 0 on bit-8 worlds!"
        assert float(d_logp_out[bad_mask].abs().max().item()) == 0.0, "d_logp_out must be 0.0 on bit-8 worlds!"
        assert abs(float(phys_w_sum.item()) - float(n_good)) < 1e-4, f"phys_w_sum={phys_w_sum.item()} != n_good={n_good}"
        assert int(ok_phys[good_mask].min().item()) == 1
        assert float(ga_phys_out[good_mask].abs().max().item()) > 1e-4

        # Verify opt-in allow_nonconv=True override works when explicitly requested
        eng.allow_nonconv = True
        acfg_opt = eng._make_adj_cfg(W)
        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
            ctypes.byref(acfg_opt), ctypes.byref(tcfg), 1,
            _ptr(tape), _ptr(q_out), _ptr(v_out), _ptr(ctrl), _ptr(a_nm), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(ref_q), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            _ptr(g_q), _ptr(g_v), _ptr(g_rew),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(ga_bm), _ptr(gpa_out),
            1, st,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        assert int(eng.last_adj_failed[:W].sum().item()) == 0, "allow_nonconv=True should not flag nonconv as adj_failed"

        # Clean post-reset recovery: restore fail-closed & max_iterations=24 -> adj_failed clears to 0!
        eng.allow_nonconv = False
        eng.max_iterations = 24
        eng.solver_tol = 1e-4
        eng.reset_stats()
        q_rst = _make_stand_q(W, eng.q0, dev, z=0.76)
        v_rst = torch.zeros((W, G1_NV), device=dev)
        u_rst = eng.q0.unsqueeze(0).expand(W, -1).contiguous()
        scfg_r = eng._make_sim_cfg(W, record_tape=True)
        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
            ctypes.byref(scfg_r), ctypes.byref(tcfg), 1,
            _ptr(q_rst), _ptr(v_rst), ctypes.c_void_p(0), _ptr(u_rst), _ptr(pa), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(ref_q), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            1, _ptr(tape), 1,
            _ptr(q_out), _ptr(v_out), _ptr(ws_out),
            _ptr(o_r), _ptr(o_t), _ptr(o_p), _ptr(o_an), _ptr(o_re),
            ctypes.c_void_p(0), _ptr(o_mb), st,
        )
        assert rc == 0
        acfg_r = eng._make_adj_cfg(W)
        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
            ctypes.byref(acfg_r), ctypes.byref(tcfg), 1,
            _ptr(tape), _ptr(q_out), _ptr(v_out), _ptr(u_rst), _ptr(pa), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(ref_q), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            _ptr(g_q), _ptr(g_v), _ptr(g_rew),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(ga_bm), _ptr(gpa_out),
            1, st,
        )
        assert rc == 0
        torch.cuda.synchronize(dev)
        assert int(eng.last_adj_failed[:W].sum().item()) == 0, "adj_failed must clear to 0 after reset!"
        assert eng.read_stats()["nonconv"] == 0
        assert float(gctrl.abs().min().item()) > 0.0 or float(gctrl.abs().mean().item()) > 1e-4
    finally:
        eng.close()


# ============================================================================
# TEST 5: Empirical Frequency Gate on `hardtail2471` (W=4096)
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_5_empirical_frequency_gate_hardtail2471() -> None:
    if not HARDTAIL_PT.is_file():
        pytest.skip(f"hardtail2471 dataset not found at {HARDTAIL_PT}")
    dev = torch.device("cuda:0")
    torch.manual_seed(505)

    pack = torch.load(HARDTAIL_PT, map_location="cpu", weights_only=True)
    ref_fp16 = pack["ref"].to(dev)  # [F, 71] fp16
    starts = torch.as_tensor(pack["starts"], dtype=torch.int32, device=dev)
    lengths = torch.as_tensor(pack["lengths"], dtype=torch.int32, device=dev)
    n_clips = int(lengths.shape[0])
    assert n_clips == 2471

    W = 4096
    H_steps = 24
    # Map 4096 worlds across all 2471 hardtail clips
    clip_ids = torch.arange(W, dtype=torch.long, device=dev) % n_clips
    f_start = starts[clip_ids]
    f_end = f_start + lengths[clip_ids] - 1
    ref_last = torch.empty((ref_fp16.shape[0],), dtype=torch.int32, device=dev)
    # Fill per-clip last frame lookup
    for c in range(n_clips):
        s_i = int(pack["starts"][c])
        l_i = int(pack["lengths"][c])
        ref_last[s_i : s_i + l_i] = s_i + l_i - 1

    eng = G1TaskEngine(
        W, max_horizon=1, substeps=4, dt=0.005, max_iterations=12, solver_tol=1e-4,
        floor_friction=1.0, use_implicit_stiffness=True, warm_start=True,
        device=dev, model_path=BAKED_SM,
    )
    try:
        eng.enable_stats()

        # 5a. Tracking rollout on hardtail2471 (PD reference setpoints -> 0% overflow, 0% bit-8/bit-9!)
        q_cur = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        v_cur = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        eng.bones_materialize_ref(ref_fp16, f_start, ref_last_i32=ref_last, out_qpos_xyzw=q_cur, out_qvel=v_cur)
        ws_cur: torch.Tensor | None = None
        f_cur = f_start.clone()
        q_ref_next = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)

        for _ in range(H_steps):
            f_next = torch.minimum(f_cur + 1, f_end)
            eng.bones_materialize_ref(ref_fp16, f_next, ref_last_i32=ref_last, out_qpos_xyzw=q_ref_next)
            ctrl = torch.clamp(q_ref_next[:, 7:36], eng.ctrl_lo, eng.ctrl_hi)
            q_cur, v_cur, ws_cur, _, _, _ = eng.step_kin_notape(q_cur, v_cur, ws_cur, ctrl, None, None)
            f_cur = f_next

        torch.cuda.synchronize(dev)
        st_track = eng.read_stats()
        assert st_track["substeps"] == W * H_steps * 4
        assert st_track["con_overflow"] == 0, f"Tracking rollout had contact overflow: {st_track}"
        assert st_track["failed"] == 0, f"Tracking rollout had failed worlds: {st_track}"
        assert st_track["nonconv"] == 0, f"Tracking rollout had bit-8 nonconv: {st_track}"

        # 5b. Noisy-fall rollout on hardtail2471 (+ heavy action perturbations to induce falls!)
        eng.reset_stats()
        eng.bones_materialize_ref(ref_fp16, f_start, ref_last_i32=ref_last, out_qpos_xyzw=q_cur, out_qvel=v_cur)
        ws_cur = None
        f_cur = f_start.clone()
        for t in range(H_steps):
            f_next = torch.minimum(f_cur + 1, f_end)
            eng.bones_materialize_ref(ref_fp16, f_next, ref_last_i32=ref_last, out_qpos_xyzw=q_ref_next)
            noise = 2.0 * torch.randn((W, G1_NU), device=dev)
            ctrl = torch.clamp(q_ref_next[:, 7:36] + eng.action_scale.unsqueeze(0) * noise, eng.ctrl_lo, eng.ctrl_hi)
            q_cur, v_cur, ws_cur, _, _, _ = eng.step_kin_notape(q_cur, v_cur, ws_cur, ctrl, None, None)
            f_cur = f_next
        torch.cuda.synchronize(dev)
        st_fall = eng.read_stats()
        assert st_fall["con_overflow"] == 0, f"Noisy-fall rollout on g1_supermimic.bin had overflow: {st_fall}"
        assert st_fall["failed"] == 0, f"Noisy-fall rollout had NaN/Inf failed worlds: {st_fall}"

        # 5c. Forced bit-8 on noisy-fall terminal states -> verify EXACT 0.0 gradient leak through v4_bwd + bwd_ctrl_rms_v5!
        eng.max_iterations = 1
        eng.solver_tol = 1e-7
        eng.reset_stats()
        tape = torch.empty((4, W, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)
        a_nm = 1.5 * torch.randn((W, G1_NU), device=dev)
        pa = torch.zeros_like(a_nm)
        ctrl = torch.clamp(eng.q0.unsqueeze(0) + eng.action_scale.unsqueeze(0) * a_nm, eng.ctrl_lo, eng.ctrl_hi)
        q_out = torch.empty_like(q_cur); v_out = torch.empty_like(v_cur); ws_out = torch.empty_like(v_cur)
        ref_bp = torch.empty((W, BM_NUM_BODIES, 3), device=dev)
        ref_bq = torch.empty((W, BM_NUM_BODIES, 4), device=dev)
        ref_bl = torch.empty((W, BM_NUM_BODIES, 3), device=dev)
        ref_ba = torch.empty((W, BM_NUM_BODIES, 3), device=dev)
        eng.bones_materialize_ref(
            ref_fp16, f_cur, ref_last_i32=ref_last,
            out_qpos_xyzw=q_ref_next, out_body_pos=ref_bp, out_body_quat_wxyz=ref_bq,
            out_body_lin_vel=ref_bl, out_body_ang_vel=ref_ba,
        )
        idx = torch.arange(W, dtype=torch.int32, device=dev)
        fresh = torch.zeros((W,), dtype=torch.uint8, device=dev)
        o_r = torch.empty((W,), device=dev); o_t = torch.empty((W,), device=dev)
        o_p = torch.empty((W, BM_PROPRIO_DIM), device=dev)
        o_an = torch.empty((W, BM_ANCHOR_DIM), device=dev)
        o_re = torch.empty((W, BM_ROOT_ERR_DIM), device=dev)
        o_mb = torch.empty((W, BM_MBERR_DIM), device=dev)

        scfg = eng._make_sim_cfg(W, record_tape=True)
        tcfg = eng._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
            ctypes.byref(scfg), ctypes.byref(tcfg), 1,
            _ptr(q_cur), _ptr(v_cur), ctypes.c_void_p(0), _ptr(ctrl), _ptr(a_nm), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(q_ref_next), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            1, _ptr(tape), 1,
            _ptr(q_out), _ptr(v_out), _ptr(ws_out),
            _ptr(o_r), _ptr(o_t), _ptr(o_p), _ptr(o_an), _ptr(o_re),
            ctypes.c_void_p(0), _ptr(o_mb), st,
        )
        assert rc == 0

        acfg = eng._make_adj_cfg(W)
        gq_tot = torch.empty_like(q_cur); gv_tot = torch.empty_like(v_cur)
        gq_in = torch.empty_like(q_cur); gv_in = torch.empty_like(v_cur)
        gctrl = torch.empty_like(ctrl); ga_bm = torch.empty_like(a_nm); gpa_out = torch.empty_like(pa)
        g_rew = torch.ones((W,), device=dev)
        rc = eng._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
            ctypes.byref(acfg), ctypes.byref(tcfg), 1,
            _ptr(tape), _ptr(q_out), _ptr(v_out), _ptr(ctrl), _ptr(a_nm), _ptr(pa),
            ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(q_ref_next), _ptr(ref_bp), _ptr(ref_bq), _ptr(ref_bl), _ptr(ref_ba),
            _ptr(idx), _ptr(idx), _ptr(fresh),
            ctypes.c_void_p(0), ctypes.c_void_p(0), _ptr(g_rew),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(ga_bm), _ptr(gpa_out),
            1, st,
        )
        assert rc == 0

        zeros_u8 = torch.zeros((W,), dtype=torch.uint8, device=dev)
        alpha_t = torch.tensor([0.05], dtype=torch.float32, device=dev)
        ok_phys = torch.ones((W,), dtype=torch.uint8, device=dev); ok_suffix = torch.ones((W,), dtype=torch.uint8, device=dev)
        ga_out = torch.empty((W, G1_NU), device=dev); ga_phys_out = torch.empty((W, G1_NU), device=dev)
        sob_ga_out = torch.empty((W, G1_NU), device=dev); sob_valid_out = torch.ones((W,), dtype=torch.uint8, device=dev)
        d_logp_out = torch.empty((W,), device=dev); phys_w_sum = torch.zeros((1,), device=dev)
        row_sq = torch.empty((W,), device=dev)
        row_fin_all = torch.empty((W,), dtype=torch.uint8, device=dev)
        row_fin_phys = torch.empty((W,), dtype=torch.uint8, device=dev)
        accum = torch.zeros((8,), device=dev)

        bargs = _BwdCtrlRmsArgs(
            num_worlds=W, residual_action=1, has_gpa_next=0, is_last_step=0,
            do_sob_out=1, do_phys_out=1, write_clip_stats=0,
            action_range=10.0, kappa=3.0, gamma=0.99,
            a_nm=_ptr(a_nm), frame_post=_ptr(idx), ref_qpos_table=_ptr(q_ref_next),
            gctrl=_ptr(gctrl), ga_bm=_ptr(ga_bm), gpa_next=ctypes.c_void_p(0),
            term_k=_ptr(zeros_u8), done_k=_ptr(zeros_u8), trunc_k=_ptr(zeros_u8), bad_k=_ptr(zeros_u8),
            alpha_ptr=_ptr(alpha_t), ok_phys=_ptr(ok_phys), ok_suffix=_ptr(ok_suffix),
            ga_out=_ptr(ga_out), ga_phys_out=_ptr(ga_phys_out),
            sob_ga_out=_ptr(sob_ga_out), sob_valid_out=_ptr(sob_valid_out),
            d_logp_out=_ptr(d_logp_out), phys_w_sum=_ptr(phys_w_sum),
            clip_stats=ctypes.c_void_p(0), row_sq=_ptr(row_sq),
            row_fin_all=_ptr(row_fin_all), row_fin_phys=_ptr(row_fin_phys), accum=_ptr(accum),
        )
        rc = eng._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
        assert rc == 0
        torch.cuda.synchronize(dev)

        af = eng.last_adj_failed[:W].bool()
        n_af = int(af.sum().item())
        assert n_af > 0, "Expected forced max_iterations=1 on noisy-fall poses to trigger bit-8!"
        assert float(gq_in[af].abs().max().item()) == 0.0
        assert float(gv_in[af].abs().max().item()) == 0.0
        assert float(gctrl[af].abs().max().item()) == 0.0
        assert float(ga_phys_out[af].abs().max().item()) == 0.0
        assert int(ok_phys[af].max().item()) == 0
        assert float(d_logp_out[af].abs().max().item()) == 0.0
        assert int(sob_valid_out[af].max().item()) == 0
        assert abs(float(phys_w_sum.item()) - float(W - n_af)) < 1e-3
        print(
            f"[hardtail2471 W=4096] track={st_track} fall={st_fall} forced_bit8={n_af}/{W} (0.0 leak!)",
            flush=True,
        )
    finally:
        eng.close()


# ============================================================================
# TEST 6: Failed-Row Output Determinism & Both Reset/Recovery Semantics (Issue #3)
# ============================================================================

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_6_failed_row_output_and_recovery_semantics() -> None:
    """Verify deterministic failed-row NaN overwrite (zero sentinel/uninit leakage)
    and identical recovery semantics across BOTH `clear_ws=True` AND explicit
    `clear_failed()` / `clear_warm_start()`.
    """
    dev = torch.device("cuda:0")
    W = 8
    bad_idx = torch.tensor([1, 4, 7], dtype=torch.long, device=dev)
    bad_mask = torch.zeros((W,), dtype=torch.bool, device=dev)
    bad_mask[bad_idx] = True
    good_mask = ~bad_mask

    sim = G1CudaSim(
        W, substeps=2, dt=0.005, max_iterations=12, solver_tol=1e-4,
        floor_friction=1.0, use_implicit_stiffness=True, warm_start=True,
        device=dev, model_path=BAKED_SM,
    )
    sim_ref = G1CudaSim(
        W, substeps=2, dt=0.005, max_iterations=12, solver_tol=1e-4,
        floor_friction=1.0, use_implicit_stiffness=True, warm_start=True,
        device=dev, model_path=BAKED_SM,
    )
    try:
        # Construct valid finite standing pose & finite controls
        torch.manual_seed(606)
        q_ok = torch.zeros((W, G1_NQ), dtype=torch.float32, device=dev)
        q_ok[:, 2] = 0.793
        q_ok[:, 6] = 1.0  # xyzw identity quaternion
        v_ok = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        u_ok = 0.02 * torch.randn((W, G1_NU), dtype=torch.float32, device=dev)

        # Clean reference baseline (clear_ws=True)
        q_ref, v_ref = sim_ref.step(q_ok, v_ok, u_ok, substeps=2, clear_ws=True)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(q_ref).all() and torch.isfinite(v_ref).all()

        # ------------------------------------------------------------------
        # Phase 1: Trigger failure on `bad_idx` via non-finite ctrl
        # ------------------------------------------------------------------
        u_bad = u_ok.clone()
        u_bad[bad_idx, 0] = float("nan")
        q1, v1 = sim.step(q_ok, v_ok, u_bad, substeps=2, clear_ws=True)
        torch.cuda.synchronize(dev)
        assert torch.equal(sim.failed_mask, bad_mask), f"failed_mask mismatch: {sim.failed_mask}"
        assert torch.isnan(q1[bad_mask]).all() and torch.isnan(v1[bad_mask]).all()
        assert torch.isfinite(q1[good_mask]).all() and torch.isfinite(v1[good_mask]).all()

        # ------------------------------------------------------------------
        # Phase 2: Latched failure (`clear_ws=False`) + FINITE input + PRE-FILLED SENTINEL
        # ------------------------------------------------------------------
        SENTINEL = 12345.678
        q_sent = torch.full((W, G1_NQ), SENTINEL, dtype=torch.float32, device=dev)
        v_sent = torch.full((W, G1_NV), SENTINEL, dtype=torch.float32, device=dev)
        sim._iters.fill_(99)
        tape = torch.zeros((2, W, sim.tape_bytes_per_substep), dtype=torch.uint8, device=dev)
        sim.enable_stats()
        sim.step_into(
            q_ok, v_ok, u_ok, q_sent, v_sent,
            substeps=2, clear_ws=False, record_tape=True, tape_u8=tape,
        )
        torch.cuda.synchronize(dev)
        assert torch.equal(sim.failed_mask, bad_mask), "Latched failed rows must remain failed when clear_ws=False"
        assert torch.isnan(q_sent[bad_mask]).all(), "Failed rows in step_into MUST overwrite sentinel q_out with NaN"
        assert torch.isnan(v_sent[bad_mask]).all(), "Failed rows in step_into MUST overwrite sentinel v_out with NaN"
        assert not (q_sent[bad_mask] == SENTINEL).any(), "Sentinel value leaked into failed q_out!"
        assert not (v_sent[bad_mask] == SENTINEL).any(), "Sentinel value leaked into failed v_out!"
        assert int(sim.last_iters[bad_mask].abs().max().item()) == 0, "Failed rows must zero iter_out"
        assert float(sim._ws_v[bad_mask].abs().max().item()) == 0.0, "Failed rows must zero ws_v"
        assert sim.read_stats()["failed"] == len(bad_idx)
        assert torch.isfinite(q_sent[good_mask]).all() and torch.isfinite(v_sent[good_mask]).all()

        # Also check generic `sim.step(..., clear_ws=False)` (allocates torch.empty_like) + backward grad isolation
        q_in_g = q_ok.detach().clone().requires_grad_(True)
        v_in_g = v_ok.detach().clone().requires_grad_(True)
        u_in_g = u_ok.detach().clone().requires_grad_(True)
        q2, v2 = sim.step(q_in_g, v_in_g, u_in_g, substeps=2, clear_ws=False)
        torch.cuda.synchronize(dev)
        assert torch.isnan(q2[bad_mask]).all() and torch.isnan(v2[bad_mask]).all()
        assert torch.isfinite(q2[good_mask]).all() and torch.isfinite(v2[good_mask]).all()
        # Pass finite upstream cotangents (simulating masked loss) -> failed rows MUST get exact 0 grad!
        gq_up = torch.ones_like(q2)
        gv_up = torch.ones_like(v2)
        torch.autograd.backward((q2, v2), (gq_up, gv_up))
        torch.cuda.synchronize(dev)
        assert torch.equal(sim.adj_failed_mask, bad_mask)
        assert float(q_in_g.grad[bad_mask].abs().max().item()) == 0.0
        assert float(v_in_g.grad[bad_mask].abs().max().item()) == 0.0
        assert float(u_in_g.grad[bad_mask].abs().max().item()) == 0.0
        assert torch.isfinite(u_in_g.grad[good_mask]).all()

        # ------------------------------------------------------------------
        # Phase 3a: Recovery Path 1 — `clear_ws=True` WITHOUT clear_warm_start()/clear_failed()
        # ------------------------------------------------------------------
        q_rec1 = torch.full((W, G1_NQ), SENTINEL, dtype=torch.float32, device=dev)
        v_rec1 = torch.full((W, G1_NV), SENTINEL, dtype=torch.float32, device=dev)
        sim.step_into(q_ok, v_ok, u_ok, q_rec1, v_rec1, substeps=2, clear_ws=True)
        torch.cuda.synchronize(dev)
        assert not sim.failed_mask.any(), "clear_ws=True MUST clear latched failed_mask!"
        assert torch.isfinite(q_rec1).all() and torch.isfinite(v_rec1).all()
        assert float((q_rec1 - q_ref).abs().max().item()) == 0.0
        assert float((v_rec1 - v_ref).abs().max().item()) == 0.0

        # ------------------------------------------------------------------
        # Phase 3b: Recovery Path 2 — explicit `clear_failed()` then `clear_ws=False`
        # ------------------------------------------------------------------
        sim.step(q_ok, v_ok, u_bad, substeps=2, clear_ws=True)
        assert torch.equal(sim.failed_mask, bad_mask)
        sim.clear_failed(bad_idx)
        assert not sim.failed_mask.any()
        q_rec2 = torch.full((W, G1_NQ), SENTINEL, dtype=torch.float32, device=dev)
        v_rec2 = torch.full((W, G1_NV), SENTINEL, dtype=torch.float32, device=dev)
        sim.step_into(q_ok, v_ok, u_ok, q_rec2, v_rec2, substeps=2, clear_ws=False)
        torch.cuda.synchronize(dev)
        assert not sim.failed_mask.any()
        assert torch.isfinite(q_rec2).all() and torch.isfinite(v_rec2).all()
        assert float((q_rec2[bad_mask] - q_ref[bad_mask]).abs().max().item()) == 0.0
        assert float((v_rec2[bad_mask] - v_ref[bad_mask]).abs().max().item()) == 0.0

        # ------------------------------------------------------------------
        # Phase 3c: Recovery Path 3 — explicit `clear_warm_start()` then `clear_ws=False`
        # ------------------------------------------------------------------
        sim.step(q_ok, v_ok, u_bad, substeps=2, clear_ws=True)
        assert torch.equal(sim.failed_mask, bad_mask)
        sim.clear_warm_start()
        assert not sim.failed_mask.any()
        q_rec3 = torch.full((W, G1_NQ), SENTINEL, dtype=torch.float32, device=dev)
        v_rec3 = torch.full((W, G1_NV), SENTINEL, dtype=torch.float32, device=dev)
        sim.step_into(q_ok, v_ok, u_ok, q_rec3, v_rec3, substeps=2, clear_ws=False)
        torch.cuda.synchronize(dev)
        assert not sim.failed_mask.any()
        assert torch.isfinite(q_rec3).all() and torch.isfinite(v_rec3).all()
        assert float((q_rec3 - q_ref).abs().max().item()) == 0.0
        assert float((v_rec3 - v_ref).abs().max().item()) == 0.0
    finally:
        sim.close()
        sim_ref.close()
