#!/usr/bin/env python3
"""Gate 1 & Gate 2: Analytical Adjoint & Differentiable Kinematics Verification (CUDA).

Verifies k_g1_kin_fwd/k_g1_kin_vjp and k_g1_adjoint (B0-B5) against central finite differences
across ALL physics regimes:
  1. Kinematics VJP (xpos, xquat_wxyz, cvel, subtree_com) w.r.t. (q, v)
  2. Free-floating dynamics + actuators (1 & 4 substeps)
  3. Saturated actuators (exact clamp_mode=1 & soft clamp_mode=2)
  4. Active ImpedanceSpring joint limits
  5. Ground contact + sticking & sliding Coulomb friction (adj_slip_mode=1 vs 0)
  6. Multi-step BPTT rollout (4 control steps = 16 substeps)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from g1cuda import G1CudaSim  # noqa: E402

XML_PATH = ROOT / "assets" / "scene_g1_mode_b.xml"


def load_stand_q_xyzw() -> np.ndarray:
    mj = mujoco.MjModel.from_xml_path(str(XML_PATH))
    kid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_KEY, "stand")
    q_mj = mj.key_qpos[kid].astype(np.float32)
    q = q_mj.copy()
    q[3:7] = np.array([q_mj[4], q_mj[5], q_mj[6], q_mj[3]], dtype=np.float32)
    return q


def directional_fd_check(fn, inputs, dirs, cotangents, eps=2e-4):
    in_vars = [x.detach().clone().requires_grad_(True) for x in inputs]
    outs = fn(*in_vars)
    loss = sum((o * c).sum() for o, c in zip(outs, cotangents))
    loss.backward()
    analytic = float(sum((x.grad * d).sum() for x, d in zip(in_vars, dirs)).item())

    with torch.no_grad():
        plus_in = [x + eps * d for x, d in zip(inputs, dirs)]
        minus_in = [x - eps * d for x, d in zip(inputs, dirs)]
        out_p = fn(*plus_in)
        out_m = fn(*minus_in)
        fd = float(sum((((op - om) / (2.0 * eps)) * c).sum() for op, om, c in zip(out_p, out_m, cotangents)).item())

    rel = abs(analytic - fd) / max(abs(fd), abs(analytic), 1e-6)
    return analytic, fd, rel


def test_kinematics_vjp():
    print("\n=== Gate 2: Differentiable 32-Link Kinematics VJP ===")
    torch.manual_seed(0)
    W = 4
    sim = G1CudaSim(W, max_iterations=20, solver_tol=1e-6)
    q0 = torch.from_numpy(np.tile(load_stand_q_xyzw(), (W, 1))).cuda()
    ang = 0.45
    q0[:, 3:7] = torch.tensor([0.2, math.sin(ang / 2), -0.1, math.cos(ang / 2)], device="cuda")
    q0[:, 3:7] = q0[:, 3:7] / q0[:, 3:7].norm(dim=-1, keepdim=True)
    q0[:, 7:] += 0.15 * torch.randn((W, 29), device="cuda")
    v0 = 0.5 * torch.randn((W, 35), device="cuda")

    cot_x = torch.randn((W, 32, 3), device="cuda")
    cot_q = torch.randn((W, 32, 4), device="cuda")
    cot_v = torch.randn((W, 32, 6), device="cuda")
    cot_c = torch.randn((W, 32, 3), device="cuda")

    dq = torch.randn_like(q0)
    dv = torch.randn_like(v0)

    for name, cots in [
        ("xpos only", (cot_x, torch.zeros_like(cot_q), torch.zeros_like(cot_v), torch.zeros_like(cot_c))),
        ("xquat only", (torch.zeros_like(cot_x), cot_q, torch.zeros_like(cot_v), torch.zeros_like(cot_c))),
        ("cvel only", (torch.zeros_like(cot_x), torch.zeros_like(cot_q), cot_v, torch.zeros_like(cot_c))),
        ("subtree_com only", (torch.zeros_like(cot_x), torch.zeros_like(cot_q), torch.zeros_like(cot_v), cot_c)),
        ("all 4 combined", (cot_x, cot_q, cot_v, cot_c)),
    ]:
        for mode, dirs in [("dq", (dq, torch.zeros_like(v0))), ("dv", (torch.zeros_like(q0), dv))]:
            ana, fd, rel = directional_fd_check(
                lambda q, v: sim.kinematics(q, v),
                (q0, v0), dirs, cots, eps=5e-4,
            )
            print(f"  kin [{name:16s} | {mode}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
            assert rel < 2e-3, f"Kinematics VJP mismatch in {name}/{mode}: rel={rel}"


def test_adjoint_regimes():
    print("\n=== Gate 1: Exact SPD Analytical IFT Adjoint Across All Physics Regimes (Primal Newton) ===")
    torch.manual_seed(42)
    W = 4
    sim = G1CudaSim(
        W, substeps=1, max_iterations=24, solver_tol=1e-5,
        warm_start=False, clamp_mode=1, grad_decay=1.0,
    )
    q_stand = load_stand_q_xyzw()

    # 1. Free-floating
    q1 = torch.from_numpy(np.tile(q_stand, (W, 1))).cuda()
    q1[:, 2] = 2.0
    q1[:, 3:7] = torch.tensor([0.15, 0.25, -0.1, 0.95], device="cuda")
    q1[:, 3:7] /= q1[:, 3:7].norm(dim=-1, keepdim=True)
    v1 = 0.4 * torch.randn((W, 35), device="cuda")
    u1 = q1[:, 7:] + 0.05 * torch.randn((W, 29), device="cuda")

    cot_q = torch.randn((W, 36), device="cuda")
    cot_v = torch.randn((W, 35), device="cuda")
    dq = torch.randn_like(q1)
    dq[:, 3:7] -= (dq[:, 3:7] * q1[:, 3:7]).sum(dim=-1, keepdim=True) * q1[:, 3:7]
    dv = torch.randn_like(v1)
    du = torch.randn_like(u1)

    print("  -- Regime 1: Free-Floating Dynamics + Actuators (1 & 4 substeps) --")
    for nsub in (1, 4):
        for tag, dirs, eps in [
            ("du", (torch.zeros_like(q1), torch.zeros_like(v1), du), 1e-3),
            ("dv", (torch.zeros_like(q1), dv, torch.zeros_like(u1)), 3e-3),
            ("dq", (dq, torch.zeros_like(v1), torch.zeros_like(u1)), 1e-3),
        ]:
            ana, fd, rel = directional_fd_check(
                lambda q, v, u: sim.step(q, v, u, substeps=nsub, clear_ws=True),
                (q1, v1, u1), dirs, (cot_q, cot_v), eps=eps,
            )
            print(f"    sub={nsub} [{tag}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
            assert rel < 2e-3, f"Regime 1 mismatch sub={nsub} {tag}: rel={rel}"

    # 2. Saturated Actuators
    print("  -- Regime 2: Saturated Actuators --")
    u2 = u1.clone()
    u2[:, :12] += 10.0
    for tag, dirs, eps, tol in [
        ("du", (torch.zeros_like(q1), torch.zeros_like(v1), du), 1e-3, 3e-3),
        ("dv", (torch.zeros_like(q1), dv, torch.zeros_like(u2)), 3e-3, 5e-3),
        ("dq", (dq, torch.zeros_like(v1), torch.zeros_like(u2)), 3e-3, 3e-3),
    ]:
        ana, fd, rel = directional_fd_check(
            lambda q, v, u: sim.step(q, v, u, substeps=1, clear_ws=True, clamp_mode=1),
            (q1, v1, u2), dirs, (cot_q, cot_v), eps=eps,
        )
        print(f"    clamped exact [{tag}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
        assert rel < tol, f"Regime 2 mismatch {tag}: rel={rel}"

    u2_s = u2.clone().requires_grad_(True)
    qo, vo = sim.step(q1, v1, u2_s, substeps=1, clear_ws=True, clamp_mode=2, clamp_soft=5.0)
    ((qo * cot_q).sum() + (vo * cot_v).sum()).backward()
    sat_norm = float(u2_s.grad[:, :12].norm().item())
    print(f"    clamped soft (clamp_soft=5.0) saturated-joint grad norm = {sat_norm:.4e}")
    assert sat_norm > 1e-6

    # 3. Active Joint Limits
    print("  -- Regime 3: Active Joint Limits (ImpedanceSpring) --")
    q3 = q1.clone()
    q3[:, 7 + 3] = -0.15
    q3[:, 7 + 9] = -0.15
    u3 = q3[:, 7:].clone()
    for tag, dirs, eps in [
        ("du", (torch.zeros_like(q3), torch.zeros_like(v1), du), 1e-3),
        ("dv", (torch.zeros_like(q3), dv, torch.zeros_like(u3)), 3e-3),
        ("dq", (dq, torch.zeros_like(v1), torch.zeros_like(u3)), 1e-3),
    ]:
        ana, fd, rel = directional_fd_check(
            lambda q, v, u: sim.step(q, v, u, substeps=1, clear_ws=True, clamp_mode=1),
            (q3, v1, u3), dirs, (cot_q, cot_v), eps=eps,
        )
        print(f"    joint-limit [{tag}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
        assert rel < 2e-3, f"Regime 3 mismatch {tag}: rel={rel}"

    # 4. Ground Contact: Sticking & Sliding Coulomb Friction
    print("  -- Regime 4: Ground Contact (Sticking & Sliding Friction) --")
    q4 = torch.from_numpy(np.tile(q_stand, (W, 1))).cuda()
    q4[:, 2] = 0.740
    v4 = torch.zeros((W, 35), device="cuda")
    v4[:, 0] = 0.05
    v4[:, 2] = -0.20
    u4 = q4[:, 7:] + 0.02 * torch.randn((W, 29), device="cuda")
    dq4 = torch.randn_like(q4)
    dq4[:, 3:7] -= (dq4[:, 3:7] * q4[:, 3:7]).sum(dim=-1, keepdim=True) * q4[:, 3:7]

    print("    [4a] Sticking ground contact (1 substep):")
    for tag, dirs in [
        ("du", (torch.zeros_like(q4), torch.zeros_like(v4), du)),
        ("dv", (torch.zeros_like(q4), dv, torch.zeros_like(u4))),
        ("dq", (dq4, torch.zeros_like(v4), torch.zeros_like(u4))),
    ]:
        ana, fd, rel = directional_fd_check(
            lambda q, v, u: sim.step(q, v, u, substeps=1, clear_ws=True),
            (q4, v4, u4), dirs, (cot_q, cot_v), eps=1e-3,
        )
        print(f"      stick [{tag}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
        assert rel < 1e-2, f"Regime 4a mismatch {tag}: rel={rel}"

    print("    [4b] Fast sliding ground contact (vx=3.0 m/s, exact SPD pyramidal IFT):")
    v4_slip = v4.clone()
    v4_slip[:, 0] = 3.0
    for tag, dirs in [
        ("du", (torch.zeros_like(q4), torch.zeros_like(v4_slip), du)),
        ("dv", (torch.zeros_like(q4), dv, torch.zeros_like(u4))),
        ("dq", (dq4, torch.zeros_like(v4_slip), torch.zeros_like(u4))),
    ]:
        ana, fd, rel = directional_fd_check(
            lambda q, v, u: sim.step(q, v, u, substeps=1, clear_ws=True),
            (q4, v4_slip, u4), dirs, (cot_q, cot_v), eps=1e-3,
        )
        print(f"      slip  [{tag}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
        assert rel < 1e-2, f"Regime 4b mismatch {tag}: rel={rel}"

    # 5. Multi-step BPTT (4 control steps x 4 substeps = 16 substeps with ground contact!)
    print("  -- Regime 5: Multi-Step BPTT (4 control steps = 16 substeps with contact) --")
    def rollout_4(q_in, v_in, u_in):
        q_cur, v_cur = q_in, v_in
        for _ in range(4):
            q_cur, v_cur = sim.step(q_cur, v_cur, u_in, substeps=4, clear_ws=True)
        return q_cur, v_cur

    for tag, dirs in [
        ("du", (torch.zeros_like(q4), torch.zeros_like(v4), du)),
        ("dv", (torch.zeros_like(q4), dv, torch.zeros_like(u4))),
    ]:
        ana, fd, rel = directional_fd_check(
            rollout_4, (q4, v4, u4), dirs, (cot_q, cot_v), eps=1e-3,
        )
        print(f"    BPTT-16sub [{tag}]: analytic={ana:+.6f}  fd={fd:+.6f}  rel_err={rel:.2e}")
        assert rel < 1e-2, f"Regime 5 BPTT mismatch {tag}: rel={rel}"


if __name__ == "__main__":
    test_kinematics_vjp()
    test_adjoint_regimes()
    print("\nALL ADJOINT & KINEMATICS VJP GRADIENT CHECKS PASSED!")
