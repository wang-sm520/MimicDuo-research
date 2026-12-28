#!/usr/bin/env python3
"""Forward physics parity tests: G1CudaSim vs MotrixSim CPU (Golden Oracle) + MuJoCo CRBA/RNE."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

mtx = pytest.importorskip("motrixsim")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from g1cuda import G1CudaSim  # noqa: E402

XML_PATH = ROOT / "assets" / "scene_g1_mode_b.xml"


def random_quat_xyzw(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4).astype(np.float32)
    return q / np.linalg.norm(q)


def test_1_fk_and_crba_rne():
    print("\n=== Test 1: FK + CRBA Mass Matrix H + RNE Bias Force Parity (50 random states) ===")
    m = mtx.load_model(str(XML_PATH))
    mj = mujoco.MjModel.from_xml_path(str(XML_PATH))
    low_map = [int(m.low.link_low_maps[i].index) for i in range(m.num_links)]

    rng = np.random.default_rng(42)
    W = 50
    q_batch = np.zeros((W, 36), dtype=np.float32)
    v_batch = np.zeros((W, 35), dtype=np.float32)
    for w in range(W):
        q_batch[w, 0:3] = rng.uniform(-2.0, 2.0, size=3)
        q_batch[w, 2] += 3.0
        q_batch[w, 3:7] = random_quat_xyzw(rng)
        q_batch[w, 7:] = rng.uniform(-0.4, 0.4, size=29)
        v_batch[w] = rng.uniform(-1.0, 1.0, size=35)
    u_batch = q_batch[:, 7:].copy()

    sim = G1CudaSim(W, max_iterations=16)
    H_cu, bias_cu, pos_cu = sim.debug_dynamics(
        torch.from_numpy(q_batch).cuda(),
        torch.from_numpy(v_batch).cuda(),
        torch.from_numpy(u_batch).cuda(),
    )
    H_cu = H_cu.cpu().numpy()
    bias_cu = bias_cu.cpu().numpy()
    pos_cu = pos_cu.cpu().numpy()

    max_pos_err = 0.0
    max_H_err = 0.0
    max_bias_err = 0.0
    for w in range(W):
        # 1) MotrixSim CPU FK check
        d = mtx.SceneData(m)
        d.set_dof_pos(q_batch[w], m)
        m.forward_kinematic(d)
        ref_poses = m.get_link_poses(d)  # (30, 7)
        for hi in range(m.num_links):
            li = low_map[hi]
            bi = 0 if li == 1 else (li - 2)
            err = float(np.max(np.abs(pos_cu[w, bi] - ref_poses[hi, :3])))
            max_pos_err = max(max_pos_err, err)

        # 2) MuJoCo CRBA M(q) & RNE bias(q, v) check
        md = mujoco.MjData(mj)
        md.qpos[:3] = q_batch[w, :3]
        md.qpos[3:7] = [q_batch[w, 6], q_batch[w, 3], q_batch[w, 4], q_batch[w, 5]]  # xyzw -> wxyz
        md.qpos[7:] = q_batch[w, 7:]
        md.qvel[:] = v_batch[w]
        mujoco.mj_forward(mj, md)
        M_mj = np.zeros((35, 35), dtype=np.float64)
        mujoco.mj_fullM(mj, md, M_mj)
        max_H_err = max(max_H_err, float(np.max(np.abs(H_cu[w] - M_mj))))
        max_bias_err = max(max_bias_err, float(np.max(np.abs(bias_cu[w] - md.qfrc_bias))))

    sym_err = float(np.max(np.abs(H_cu - np.transpose(H_cu, (0, 2, 1)))))
    min_eig = float(np.min([np.linalg.eigvalsh(H_cu[w]).min() for w in range(W)]))
    print(f"  max FK pos err  = {max_pos_err:.3e} m")
    print(f"  max H err vs MJ = {max_H_err:.3e}  (sym_err={sym_err:.3e}, min_eig={min_eig:.3e})")
    print(f"  max bias err    = {max_bias_err:.3e}")
    assert max_pos_err < 1e-5, f"FK error too large: {max_pos_err}"
    assert max_H_err < 5e-4, f"CRBA H error too large: {max_H_err}"
    assert max_bias_err < 5e-3, f"RNE bias error too large: {max_bias_err}"
    assert sym_err < 1e-6 and min_eig > 0.0


def test_2_free_floating_dynamics():
    print("\n=== Test 2: Free-Floating Dynamics + Actuators Parity (fold=0 & fold=1 vs MotrixSim CPU, 20 steps) ===")
    m = mtx.load_model(str(XML_PATH))
    rng = np.random.default_rng(123)

    q0 = np.asarray(m.compute_init_dof_pos(), dtype=np.float32)
    q0[2] = 5.0
    q0[3:7] = random_quat_xyzw(rng)
    q0[7:] += rng.uniform(-0.2, 0.2, size=29).astype(np.float32)
    v0 = rng.uniform(-0.8, 0.8, size=35).astype(np.float32)
    ctrl = (q0[7:] + rng.uniform(-0.3, 0.3, size=29)).astype(np.float32)

    # Keep q0 strictly inside joint limits for pure free-floating + actuator parity
    mj = mujoco.MjModel.from_xml_path(str(XML_PATH))
    for i in range(29):
        lo, hi = mj.jnt_range[i + 1]
        q0[7 + i] = float(np.clip(q0[7 + i], lo + 0.05, hi - 0.05))

    d = mtx.SceneData(m)
    d.set_dof_pos(q0, m)
    d.set_dof_vel(v0)
    d.actuator_ctrls = ctrl

    sim = G1CudaSim(1, substeps=1, max_iterations=20, solver_tol=1e-6, warm_start=True)
    qt = torch.from_numpy(q0[None]).cuda()
    vt = torch.from_numpy(v0[None]).cuda()
    ut = torch.from_numpy(ctrl[None]).cuda()

    for step in range(1, 21):
        m.step(d)
        with torch.no_grad():
            qt, vt = sim.step(qt, vt, ut, substeps=1)
    q_err = float(np.max(np.abs(qt[0].cpu().numpy() - d.dof_pos)))
    v_err = float(np.max(np.abs(vt[0].cpu().numpy() - d.dof_vel)))
    iters = int(sim.last_iters[0].item())
    print(f"  Primal-Newton: step 20 max|dq|={q_err:.3e}, max|dv|={v_err:.3e}, last_iters={iters}")
    assert q_err < 5e-4 and v_err < 5e-3, f"Free-floating mismatch: q={q_err}, v={v_err}"


def test_3_joint_limits():
    print("\n=== Test 3: Active Joint Limits Parity (10 steps vs MotrixSim CPU) ===")
    m = mtx.load_model(str(XML_PATH))
    q0 = np.asarray(m.compute_init_dof_pos(), dtype=np.float32)
    q0[2] = 5.0
    q0[12] = 0.35   # > ankle_roll upper 0.2618
    q0[10] = -0.18  # < knee lower -0.087267
    v0 = np.zeros(35, dtype=np.float32)
    ctrl = q0[7:].copy()

    d = mtx.SceneData(m)
    d.set_dof_pos(q0, m)
    d.set_dof_vel(v0)
    d.actuator_ctrls = ctrl

    sim = G1CudaSim(1, substeps=1, max_iterations=20, solver_tol=1e-6, warm_start=True)
    qt = torch.from_numpy(q0[None]).cuda()
    vt = torch.from_numpy(v0[None]).cuda()
    ut = torch.from_numpy(ctrl[None]).cuda()

    for _ in range(10):
        m.step(d)
        with torch.no_grad():
            qt, vt = sim.step(qt, vt, ut, substeps=1)
    q_err = float(np.max(np.abs(qt[0].cpu().numpy() - d.dof_pos)))
    v_err = float(np.max(np.abs(vt[0].cpu().numpy() - d.dof_vel)))
    print(f"  Primal-Newton: step 10 max|dq|={q_err:.3e}, max|dv|={v_err:.3e}, last_iters={int(sim.last_iters[0])}")
    assert q_err < 5e-3 and v_err < 5e-2  # small diff only from baked dof_invweight0 vs dynamic H^-1[d,d]


def test_4_standing_and_sliding_contacts():
    print("\n=== Test 4: Standing (50 steps) & Fast Sliding (20 steps, vx=3 m/s) vs MotrixSim CPU & MuJoCo ===")
    m = mtx.load_model(str(XML_PATH))
    mj = mujoco.MjModel.from_xml_path(str(XML_PATH))
    q0 = np.asarray(m.compute_init_dof_pos(), dtype=np.float32)
    v0 = np.zeros(35, dtype=np.float32)
    ctrl = q0[7:].copy()

    # 4a. Standing (50 steps = 0.25s)
    d = mtx.SceneData(m)
    d.set_dof_pos(q0, m)
    d.set_dof_vel(v0)
    d.actuator_ctrls = ctrl
    for _ in range(50):
        m.step(d)
    q_ref = np.asarray(d.dof_pos, dtype=np.float32)
    v_ref = np.asarray(d.dof_vel, dtype=np.float32)

    sim = G1CudaSim(1, substeps=1, max_iterations=16, solver_tol=1e-4, warm_start=True)
    qt = torch.from_numpy(q0[None]).cuda()
    vt = torch.from_numpy(v0[None]).cuda()
    ut = torch.from_numpy(ctrl[None]).cuda()
    iters_list = []
    for _ in range(50):
        with torch.no_grad():
            qt, vt = sim.step(qt, vt, ut, substeps=1)
        iters_list.append(int(sim.last_iters[0].item()))
    q_out = qt[0].cpu().numpy()
    v_out = vt[0].cpu().numpy()
    q_err = float(np.max(np.abs(q_out - q_ref)))
    z_err = abs(float(q_out[2] - q_ref[2]))
    print(f"  4a. Standing (50 steps): z={q_out[2]:.5f} (mtx={q_ref[2]:.5f}, dz={z_err:.2e}m), max|dq|={q_err:.3e}, mean_iters={np.mean(iters_list):.2f}")
    assert not bool(sim.failed_mask[0].item())
    assert np.isfinite(q_out).all() and np.isfinite(v_out).all()
    assert z_err < 3e-3, f"Standing height drift too large: {z_err}"

    # 4b. Fast sliding (vx = 3.0 m/s, 20 steps = 0.1s)
    kid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_KEY, "stand")
    qs_mj = mj.key_qpos[kid].copy()
    qs = qs_mj.astype(np.float32).copy(); qs[3:7] = qs[[4, 5, 6, 3]]; qs[2] = 0.785
    vs = np.zeros(35, dtype=np.float32); vs[0] = 3.0
    us = qs[7:].copy()

    d2 = mtx.SceneData(m); d2.set_dof_pos(qs, m); d2.set_dof_vel(vs); d2.actuator_ctrls = us
    md = mujoco.MjData(mj); md.qpos[:] = qs_mj; md.qpos[2] = 0.785; md.qvel[:] = vs; md.ctrl[:] = us
    sim_sl = G1CudaSim(1, substeps=1, max_iterations=16, solver_tol=1e-4, warm_start=True)
    qt = torch.from_numpy(qs[None]).cuda(); vt = torch.from_numpy(vs[None]).cuda(); ut = torch.from_numpy(us[None]).cuda()
    its_sl = []
    for k in range(20):
        m.step(d2)
        mujoco.mj_step(mj, md)
        with torch.no_grad():
            qt, vt = sim_sl.step(qt, vt, ut, substeps=1, clear_ws=(k == 0))
        its_sl.append(int(sim_sl.last_iters[0].item()))
    qo = qt[0].cpu().numpy(); vo = vt[0].cpu().numpy()
    print(f"  4b. Sliding vx=3 (20 steps): G1Cuda z={qo[2]:.4f} vx={vo[0]:.3f} vz={vo[2]:+.4f} (mean_it={np.mean(its_sl):.2f}) | MTX z={d2.dof_pos[2]:.4f} vx={d2.dof_vel[0]:.3f} | MJ z={md.qpos[2]:.4f} vx={md.qvel[0]:.3f}")
    assert abs(float(qo[2]) - float(d2.dof_pos[2])) < 0.02 and abs(float(vo[0]) - float(d2.dof_vel[0])) < 0.2


def test_5_multi_substep_equivalence():
    print("\n=== Test 5: Fused 4-Substep Launch == 4x Single-Substep Launches ===")
    m = mtx.load_model(str(XML_PATH))
    q0 = np.asarray(m.compute_init_dof_pos(), dtype=np.float32)
    q0[2] = 0.745
    v0 = np.zeros(35, dtype=np.float32)
    v0[0] = 0.25
    v0[2] = -0.15
    ctrl = q0[7:].copy()

    W = 8
    qt0 = torch.from_numpy(np.tile(q0, (W, 1))).cuda()
    vt0 = torch.from_numpy(np.tile(v0, (W, 1))).cuda()
    ut = torch.from_numpy(np.tile(ctrl, (W, 1))).cuda()

    sim_fused = G1CudaSim(W, substeps=4, max_iterations=16, warm_start=True)
    sim_seq   = G1CudaSim(W, substeps=1, max_iterations=16, warm_start=True)

    with torch.no_grad():
        qf, vf = sim_fused.step(qt0, vt0, ut, substeps=4, clear_ws=True)
        qs, vs = qt0.clone(), vt0.clone()
        for k in range(4):
            qs, vs = sim_seq.step(qs, vs, ut, substeps=1, clear_ws=(k == 0))

    dq = float((qf - qs).abs().max().item())
    dv = float((vf - vs).abs().max().item())
    print(f"  max|q_fused - q_4x1| = {dq:.3e}, max|v_fused - v_4x1| = {dv:.3e}")
    assert dq < 1e-6 and dv < 1e-6


if __name__ == "__main__":
    test_1_fk_and_crba_rne()
    test_2_free_floating_dynamics()
    test_3_joint_limits()
    test_4_standing_and_sliding_contacts()
    test_5_multi_substep_equivalence()
    print("\nALL FORWARD PARITY TESTS PASSED!")
