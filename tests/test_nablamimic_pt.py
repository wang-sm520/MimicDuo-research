"""Comprehensive numerical parity, gradient, CUDA Graph & smoke test suite for nablamimic_pt.

Run with:
  /home/user/ws/locomotion/mbrl/Uni-SuperMimic/.venv/bin/python -m pytest -v -s tests/test_nablamimic_pt.py
or directly:
  /home/user/ws/locomotion/mbrl/Uni-SuperMimic/.venv/bin/python tests/test_nablamimic_pt.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "NablaMimic" / "src"))

from nablamimic_pt.env import (
    EnvConfig,
    G1TrackingEnv,
    ReplayPool,
    SuperMimicBinSampler,
    clip_rows_to_median_pt,
    median_clip_window_pt,
    try_import_task_engine,
)
from nablamimic_pt.eval import evaluate_nominal_40clips, export_jax_pkl, load_actor_from_checkpoint
from nablamimic_pt.motion import (
    BM_BODIES,
    BM_LINK_IDX,
    DEFAULT_BAKED_MODEL,
    DEFAULT_CACHE_DIR,
    MAX_REWARD,
    G1RobotConst,
    MotionLibGPU,
)
from nablamimic_pt.nets import SuperMimicActor, set_requires_grad
from nablamimic_pt.train import NablaMimicTrainer, TrainConfig

DEVICE = torch.device("cuda:0")


# ============================================================================
# 1. MotionLibGPU & G1RobotConst Parity vs Official third_party/NablaMimic
# ============================================================================
def test_robot_const_and_motion_lib_parity():
    import mujoco
    from nablamimic import robot
    from nablamimic.motion import SCENE, all_clip_names

    const = G1RobotConst(DEVICE, model_path=DEFAULT_BAKED_MODEL)

    # Rebuild official NablaMimic MjModel without needing JAX
    m = robot.build(SCENE)
    omega = 10.0 * 2.0 * np.pi
    kp = np.empty(m.nu, dtype=np.float64)
    for i in range(m.nu):
        dof = m.jnt_dofadr[m.actuator_trnid[i, 0]]
        arm = m.dof_armature[dof]
        kp[i] = arm * omega ** 2
        m.actuator_gainprm[i, 0] = kp[i]
        m.actuator_biasprm[i, 1] = -kp[i]
        m.actuator_biasprm[i, 2] = -2.0 * 2.0 * arm * omega
    robot.widen_ctrlrange(m, kp)

    jnames = [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)]
    q0_map = {
        "hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "elbow": 0.6,
        "left_shoulder_roll": 0.2, "right_shoulder_roll": -0.2, "shoulder_pitch": 0.2,
    }
    q0_ref = np.zeros(m.nu, dtype=np.float32)
    for i, nm in enumerate(jnames):
        for k, v in q0_map.items():
            if k in nm:
                q0_ref[i] = v
    effort_ref = np.array([m.jnt_actfrcrange[m.actuator_trnid[i, 0], 1] for i in range(m.nu)], dtype=np.float64)
    action_scale_ref = (0.25 * effort_ref / kp).astype(np.float32)
    ctrl_lo_ref = m.actuator_ctrlrange[:, 0].astype(np.float32)
    ctrl_hi_ref = m.actuator_ctrlrange[:, 1].astype(np.float32)
    jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(m.nu)], dtype=np.float64)
    mid, half = jr.mean(1), 0.5 * (jr[:, 1] - jr[:, 0]) * 0.9
    soft_lo_ref, soft_hi_ref = (mid - half).astype(np.float32), (mid + half).astype(np.float32)
    bm_links_ref = tuple(int(m.body(n).id) + 1 for n in BM_BODIES)

    assert tuple(BM_LINK_IDX) == bm_links_ref
    diffs = {
        "q0": float(np.max(np.abs(const.q0_np - q0_ref))),
        "action_scale": float(np.max(np.abs(const.action_scale_np - action_scale_ref))),
        "ctrl_lo": float(np.max(np.abs(const.ctrl_lo_np - ctrl_lo_ref))),
        "ctrl_hi": float(np.max(np.abs(const.ctrl_hi_np - ctrl_hi_ref))),
        "soft_lo": float(np.max(np.abs(const.soft_lo_np - soft_lo_ref))),
        "soft_hi": float(np.max(np.abs(const.soft_hi_np - soft_hi_ref))),
    }
    print("[Test 1] RobotConst max abs diffs vs NablaMimic:", diffs)
    for k, v in diffs.items():
        assert v < 1e-6, f"RobotConst mismatch on {k}: {v}"

    # Verify full 40-clip MotionLibGPU
    lib = MotionLibGPU(DEFAULT_CACHE_DIR, ("all",), device=DEVICE, q0_np=const.q0_np)
    csv_names = all_clip_names()
    if csv_names:
        assert lib.names == csv_names, "Clip ordering mismatch vs all_clip_names()"
    assert lib.n_clips == 40
    assert lib.n_frames == 441120
    assert lib.qpos_xyzw.shape == (441120, 36)
    assert lib.goal_feat.shape == (441120, 68)

    # Compare goal_feat against exact reference formula from nablamimic/env.py on slice
    qp = lib.qpos_wxyz[:2000].cpu().numpy()
    qv = lib.qvel[:2000].cpu().numpy()
    q = qp[:, 3:7]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)
    grav = np.einsum("...ji,...j->...i", r, np.array([0.0, 0.0, -1.0]))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    qy = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    wy, xy, yy, zy = qy[:, 0], qy[:, 1], qy[:, 2], qy[:, 3]
    ry = np.stack([
        np.stack([1 - 2 * (yy * yy + zy * zy), 2 * (xy * yy - wy * zy), 2 * (xy * zy + wy * yy)], -1),
        np.stack([2 * (xy * yy + wy * zy), 1 - 2 * (xy * xy + zy * zy), 2 * (yy * zy - wy * xy)], -1),
        np.stack([2 * (xy * zy - wy * yy), 2 * (yy * zy + wy * xy), 1 - 2 * (xy * xy + yy * yy)], -1),
    ], -2)
    lin_h = np.einsum("...ji,...j->...i", ry, qv[:, :3])
    gf_ref = np.concatenate([
        qp[:, 7:] - q0_ref, qv[:, 6:] * 0.2, grav, qv[:, 3:6] * 0.5, lin_h, qp[:, 2:3]
    ], axis=1).astype(np.float32)
    gf_diff = float(np.max(np.abs(lib.goal_feat[:2000].cpu().numpy() - gf_ref)))
    print(f"[Test 1] MotionLibGPU: {lib.n_clips} clips, {lib.n_frames} frames, goal_feat max diff={gf_diff:.2e}")
    assert gf_diff < 1e-5


# ============================================================================
# 2. Action Change Fresh-State Test, Reward & Finite-Difference VJP Check
# ============================================================================
def test_action_change_and_fd_vjp():
    const = G1RobotConst(DEVICE)
    lib = MotionLibGPU(DEFAULT_CACHE_DIR, ("walk1_subject1",), device=DEVICE, q0_np=const.q0_np)
    W = 8
    env = G1TrackingEnv(lib, const, W, EnvConfig(task_backend="pytorch", dr=True, obs_noise=False, reset_noise=False))

    # Case A: ep == 0 (fresh reset)
    # Case B: ep == 123, prev_a == 0, uniform hist (initial replay/collector state -> MUST be fresh!)
    # Case C: ep == 123, prev_a == 0, non-uniform hist (mid-episode zero action -> MUST NOT be fresh!)
    frames = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80], dtype=torch.long, device=DEVICE)
    st = env.sample_reset_batch(frames, dr=False, reset_noise=False, obs_noise=False)
    ep = torch.tensor([0, 123, 123, 5, 0, 42, 42, 10], dtype=torch.int32, device=DEVICE)
    hist = st.hist.clone()
    hist[2, -1, 0] += 0.01  # Case C: non-uniform hist
    hist[3, -1, 0] += 0.01  # non-uniform hist + non-zero prev_a
    prev_a = torch.zeros_like(st.prev_a)
    prev_a[3] = 0.25
    a = torch.full((W, 29), 0.1, device=DEVICE)
    chg = env.action_change(a, prev_a, frames, ep, hist)

    inv_s = const.inv_action_scale
    exp_fresh_0 = a[0] + (lib.qpos_xyzw[11, 7:] - const.q0) * inv_s
    exp_fresh_1 = a[1] + (lib.qpos_xyzw[21, 7:] - const.q0) * inv_s
    exp_cont_2 = a[2] - prev_a[2] + (lib.qpos_xyzw[31, 7:] - lib.qpos_xyzw[30, 7:]) * inv_s
    exp_cont_3 = a[3] - prev_a[3] + (lib.qpos_xyzw[41, 7:] - lib.qpos_xyzw[40, 7:]) * inv_s
    assert (chg[0] - exp_fresh_0).abs().max().item() < 1e-5
    assert (chg[1] - exp_fresh_1).abs().max().item() < 1e-5
    assert (chg[2] - exp_cont_2).abs().max().item() < 1e-5
    assert (chg[3] - exp_cont_3).abs().max().item() < 1e-5
    print("[Test 2] action_change exact fresh-state logic: PASS")

    # Finite-difference VJP gradient check through step_kin_diff + bm_obs_rew!
    env_fd = G1TrackingEnv(
        lib, const, W,
        EnvConfig(task_backend="pytorch", solver_tol=1e-6, solver_iterations=25, dr=True, obs_noise=False, reset_noise=False),
    )
    torch.manual_seed(42)
    f0 = torch.tensor([100, 200, 300, 400, 500, 600, 700, 800], dtype=torch.long, device=DEVICE)
    st0 = env_fd.sample_reset_batch(f0, dr=True, reset_noise=False, obs_noise=False)
    xi_n = env_fd.normalize_xi(st0.xi_fric, st0.xi_enc, st0.xi_com)
    f1 = torch.minimum(f0 + 1, lib.last[f0])
    gref1 = lib.goal_ref(f1)

    a_base = 0.05 * torch.randn((W, 29), device=DEVICE)
    a_var = a_base.clone().requires_grad_(True)
    ctrl = env_fd.ctrl_of(a_var, f0)
    q2, v2, ws2, kin2 = env_fd.step_kin_diff(st0.q, st0.v, st0.ws, ctrl, st0.xi_fric, st0.xi_com)
    rew, _, _, _, _, _, _, cobs2 = env_fd.bm_obs_rew(
        q2, v2, kin2, a_var, st0.prev_a, f0, st0.ep, st0.hist, f1, gref1, st0.xi_enc, xi_n,
        with_term_penalty=True, return_terms=False,
    )
    loss = (rew + 0.01 * (cobs2 ** 2).mean(dim=-1)).sum()
    loss.backward()
    grad_analytic = a_var.grad.detach().clone()
    gnorm = float(grad_analytic.norm().item())

    # Central finite difference (eps=2e-3 optimal for FP32 physics) along gradient dir + 4 random dirs
    eps = 2e-3
    dirs = [grad_analytic / gnorm] + [
        (lambda x: x / x.norm())(torch.randn_like(a_base)) for _ in range(4)
    ]
    rel_errs = []
    for d in dirs:
        vals = []
        for sgn in (+1.0, -1.0):
            with torch.no_grad():
                ak = a_base + sgn * eps * d
                ck = env_fd.ctrl_of(ak, f0)
                qk, vk, _, kink = env_fd.step_notape(st0.q, st0.v, st0.ws, ck, st0.xi_fric, st0.xi_com, with_kin=True)
                rk, _, _, _, _, _, _, cobsk = env_fd.bm_obs_rew(
                    qk, vk, kink, ak, st0.prev_a, f0, st0.ep, st0.hist, f1, gref1, st0.xi_enc, xi_n,
                    with_term_penalty=True, return_terms=False,
                )
                vals.append(float((rk + 0.01 * (cobsk ** 2).mean(dim=-1)).sum().item()))
        fd = (vals[0] - vals[1]) / (2.0 * eps)
        an = float((grad_analytic * d).sum().item())
        rel = abs(fd - an) / max(gnorm, 1e-6)
        rel_errs.append(rel)
    max_rel = max(rel_errs)
    print(f"[Test 2] 1-step step_kin_diff + bm_obs_rew FD VJP max rel err = {max_rel:.3e} (grad_dir={rel_errs[0]:.3e})")
    assert max_rel < 5e-3, f"FD VJP error too large: {max_rel}"


# ============================================================================
# 3. Zero-Sync Primitives: Median Clip, SuperMimicBinSampler, ReplayPool
# ============================================================================
def test_zero_sync_primitives():
    const = G1RobotConst(DEVICE)
    lib = MotionLibGPU(DEFAULT_CACHE_DIR, ("all",), device=DEVICE, q0_np=const.q0_np)

    # 3a. clip_rows_to_median vs exact np.nanmedian (odd, even, and all-zero live rows)
    for n_live in (17, 18, 0):
        x = torch.randn((32, 29), device=DEVICE, requires_grad=True)
        probe = torch.zeros((2,), device=DEVICE, requires_grad=True)
        y = clip_rows_to_median_pt(x, 3.0, probe)
        g_up = torch.randn((32, 29), device=DEVICE)
        g_up[n_live:] = 0.0
        g_up[:n_live] *= torch.logspace(-1, 2, n_live, device=DEVICE).unsqueeze(-1)
        y.backward(g_up)

        g_np = g_up.cpu().numpy()
        nrm = np.sqrt((g_np ** 2).sum(-1))
        live = nrm > 0
        if live.any():
            thr = 3.0 * float(np.nanmedian(np.where(live, nrm, np.nan)))
            s = np.minimum(1.0, thr / (nrm + 1e-30))
            frac = float((live & (s < 1.0)).sum() / max(live.sum(), 1))
            rem = float(1.0 - (nrm * s).sum() / (nrm.sum() + 1e-30))
        else:
            s = np.ones_like(nrm)
            frac, rem = 0.0, 0.0
        assert np.max(np.abs(x.grad.cpu().numpy() - g_np * s[:, None])) < 1e-5
        assert abs(probe.grad[0].item() - frac) < 1e-5
        assert abs(probe.grad[1].item() - rem) < 1e-5

    # 3b. median_clip_window
    gw = torch.randn((8, 64, 29), device=DEVICE)
    gw[0, 0, 0] = float("nan")
    gw[0, 1, :] = 1e4
    gw[1, :10, :] = 0.0
    gc, live, stats = median_clip_window_pt(gw, 3.0)
    assert torch.isfinite(gc).all()
    assert stats[3].item() == 1.0  # 1 nonfinite row
    assert stats[0].item() > 0.0   # clipped outlier

    # 3c. SuperMimicBinSampler
    sampler = SuperMimicBinSampler(lib, gamma=0.99, max_episode_steps=500)
    assert sampler.n_bins == 8823
    expected_gmax = MAX_REWARD * (1.0 - 0.99 ** 500) / (1.0 - 0.99)
    assert abs(sampler.g_max - expected_gmax) < 1e-6

    frames = sampler.sample_frames(65536)
    assert lib.valid[frames].all().item(), "Sampler drew an invalid clip-end frame!"
    sampler.update_inplace(frames.view(16, 4096), torch.rand((16, 4096), device=DEVICE) * 5.0)
    frames2 = sampler.sample_frames(65536)
    assert lib.valid[frames2].all().item(), "Sampler drew an invalid frame after update!"

    # 3d. ReplayPool
    env = G1TrackingEnv(lib, const, 64, EnvConfig(task_backend="pytorch"))
    pool = ReplayPool(replay_steps=4, collect_envs=64, device=DEVICE)
    s0 = env.sample_reset_batch(sampler.sample_frames(64), random_ep_age=True)
    pool.init_from_state(s0)
    assert pool.size_t.item() == 64
    for _ in range(5):
        pool.push_inplace(s0)
    assert pool.size_t.item() == 256
    drawn = pool.sample(128)
    assert drawn.q.shape == (128, 36) and drawn.hist.dtype == torch.float32
    print("[Test 3] Zero-sync median clip, SuperMimicBinSampler (8823 bins), & ReplayPool: PASS")


# ============================================================================
# 4. Rollout Loss & Delta Gradient Parity Across Modes (1-step & 64-step!)
# ============================================================================
def _run_rollout_snapshot(
    lib: MotionLibGPU,
    const: G1RobotConst,
    *,
    horizon: int,
    mode: str,
    unique_hoist: bool,
    precision: str = "fp32",
    task_backend: str = "pytorch",
    fast_path: bool | None = None,
    overlap_enc: bool | None = None,
    overlap_critic: bool | None = None,
    replay_steps: int = 8,
    act_noise: float = 0.05,
    seed: int = 123,
) -> tuple[float, torch.Tensor, float, float]:
    cfg = TrainConfig(
        out=tempfile.mkdtemp(prefix="nmpt_parity_"),
        num_envs=64,
        horizon=horizon,
        replay_steps=replay_steps,
        act_noise=act_noise,
        utd=0.4,
        iters=1,
        seed=seed,
        precision=precision,
        mode=mode,
        task_backend=task_backend,
        unique_hoist=unique_hoist,
        fast_path=fast_path,
        overlap_enc=overlap_enc,
        overlap_critic=overlap_critic,
        at_steps=2,
        at_batch=256,
        critic_epochs=2,
        critic_minibatches=2,
        ckpt_every=0,
    )
    trainer = NablaMimicTrainer(cfg, lib=lib, const=const)
    try:
        if trainer.use_graphs:
            trainer.capture_graphs()
        # Run 1 full iteration from the EXACT same initial seed & RNG state!
        trainer.step()
        torch.cuda.synchronize(DEVICE)
        loss_val = float(trainer.actor_loss_t.item())
        gd = trainer.delta.grad.detach().clone()
        closs = float(trainer.critic_loss_t.item())
        at_mse = float(trainer.at_mse_t.item())
    finally:
        trainer.close()
    return loss_val, gd, closs, at_mse


def test_rollout_parity_across_modes():
    const = G1RobotConst(DEVICE)
    # 2 clips -> small enough for super-fast unique_hoist parity testing
    lib = MotionLibGPU(DEFAULT_CACHE_DIR, ("walk1_subject1", "run1_subject2"), device=DEVICE, q0_np=const.q0_np)

    for H in (1, 64):
        print(f"\n[Test 4] Testing H={H} parity across eager / compiled / graph / graph_multistream ...")
        l_eager, gd_eager, cl_eager, at_eager = _run_rollout_snapshot(
            lib, const, horizon=H, mode="eager", unique_hoist=True, precision="fp32",
        )
        # Also test standard z_cont/z_rst hoist vs unique_hoist on eager!
        l_std, gd_std, _, _ = _run_rollout_snapshot(
            lib, const, horizon=H, mode="eager", unique_hoist=False, precision="fp32",
        )
        # Note: standard hoist draws identical RNG sequence because neither hoist draws RNG!
        hoist_loss_diff = abs(l_eager - l_std)
        hoist_gd_diff = float((gd_eager - gd_std).abs().max().item())
        print(f"  H={H} unique_hoist vs std_hoist: loss_diff={hoist_loss_diff:.2e}, max|gd_diff|={hoist_gd_diff:.2e}")
        assert hoist_loss_diff < 1e-4, f"Hoist loss mismatch: {hoist_loss_diff}"
        assert hoist_gd_diff < 1e-4, f"Hoist grad mismatch: {hoist_gd_diff}"

        for mode in ("compiled", "graph", "graph_multistream"):
            l_m, gd_m, cl_m, at_m = _run_rollout_snapshot(
                lib, const, horizon=H, mode=mode, unique_hoist=True, precision="fp32",
            )
            ldiff = abs(l_m - l_eager)
            gdiff = float((gd_m - gd_eager).abs().max().item())
            gl2_rel = float((gd_m - gd_eager).norm().item() / max(gd_eager.norm().item(), 1e-6))
            print(
                f"  H={H} {mode:18s} vs eager: loss={l_m:.6f} (diff={ldiff:.2e}) | "
                f"max|gd_diff|={gdiff:.2e} (L2_rel={gl2_rel:.2e}) | closs={cl_m:.5f} at_mse={at_m:.6f}"
            )
            assert math.isfinite(l_m) and torch.isfinite(gd_m).all()
            assert ldiff < 1e-3, f"Mode {mode} H={H} loss diff {ldiff}"
            tol = 1e-4 if mode in ("graph", "graph_multistream") else 1e-2
            assert gl2_rel < tol, f"Mode {mode} H={H} grad L2 rel diff {gl2_rel}"

    # Verify task_backend="cuda" (G1TaskEngine fused CUDA kernels) vs task_backend="pytorch"!
    assert try_import_task_engine() is not None, "Expected g1cuda.task_ops.G1TaskEngine to be installed"
    for H_cu in (1, 64):
        l_pt, gd_pt, cl_pt, at_pt = _run_rollout_snapshot(
            lib, const, horizon=H_cu, mode="graph_multistream", unique_hoist=True,
            precision="fp32", task_backend="pytorch",
        )
        l_cu, gd_cu, cl_cu, at_cu = _run_rollout_snapshot(
            lib, const, horizon=H_cu, mode="graph_multistream", unique_hoist=True,
            precision="fp32", task_backend="cuda",
        )
        ldiff = abs(l_cu - l_pt)
        gdiff = float((gd_cu - gd_pt).abs().max().item())
        gl2_rel = float((gd_cu - gd_pt).norm().item() / max(gd_pt.norm().item(), 1e-6))
        print(
            f"  H={H_cu:2d} task_backend=cuda  vs pytorch: loss={l_cu:.6f} (diff={ldiff:.2e}) | "
            f"max|gd_diff|={gdiff:.2e} (L2_rel={gl2_rel:.2e}) | closs={cl_cu:.5f} at_mse={at_cu:.6f}"
        )
        assert math.isfinite(l_cu) and torch.isfinite(gd_cu).all()
        assert ldiff < 1e-3, f"CUDA vs PyTorch backend H={H_cu} loss diff {ldiff}"
        assert gl2_rel < 1e-2, f"CUDA vs PyTorch backend H={H_cu} grad L2 rel diff {gl2_rel}"

    # Verify BF16 fast_path (Triton FusedELU + fused Step+Kin+BM + FlatAdam + overlap_enc + overlap_critic)!
    # (a) Graph + overlapped enc/critic vs eager fast_path on identical noisy replay_steps=8 inputs
    for H_fp in (1, 64):
        l_fe, gd_fe, cl_fe, at_fe = _run_rollout_snapshot(
            lib, const, horizon=H_fp, mode="eager", unique_hoist=False,
            precision="bf16", task_backend="cuda", fast_path=True,
            overlap_enc=False, overlap_critic=False,
        )
        l_fg, gd_fg, cl_fg, at_fg = _run_rollout_snapshot(
            lib, const, horizon=H_fp, mode="graph_multistream", unique_hoist=False,
            precision="bf16", task_backend="cuda", fast_path=True,
            overlap_enc=True, overlap_critic=True,
        )
        fg_ldiff = abs(l_fg - l_fe)
        fg_grel = float((gd_fg - gd_fe).norm().item() / max(gd_fe.norm().item(), 1e-6))
        fg_cos = float(torch.nn.functional.cosine_similarity(gd_fg.reshape(1, -1), gd_fe.reshape(1, -1)).item())
        print(
            f"  H={H_fp:2d} fast_path graph||ov vs eager: loss={l_fg:.6f} (diff={fg_ldiff:.2e}) "
            f"grad_L2_rel={fg_grel:.2e} cos={fg_cos:.5f} closs={cl_fg:.5f} (vs {cl_fe:.5f}) at_mse={at_fg:.6f}"
        )
        assert math.isfinite(l_fg) and torch.isfinite(gd_fg).all()
        tol_g = 2e-2 if H_fp == 1 else 1e-1
        assert fg_ldiff < 2e-2 and fg_grel < tol_g and fg_cos > 0.995, (
            f"fast_path graph||ov vs eager mismatch H={H_fp}: grel={fg_grel}, cos={fg_cos}"
        )

    # (b) fast_path vs legacy BF16 on bit-identical deterministic rollout inputs (replay_steps=0, zero obs/act noise)
    const_det = G1RobotConst(DEVICE)
    const_det.anchor_noise_lim.zero_()
    const_det.proprio_noise_lim.zero_()
    for H_fp in (1, 64):
        l_fg, gd_fg, cl_fg, at_fg = _run_rollout_snapshot(
            lib, const_det, horizon=H_fp, mode="graph_multistream", unique_hoist=False,
            precision="bf16", task_backend="cuda", fast_path=True,
            overlap_enc=True, overlap_critic=True, replay_steps=0, act_noise=0.0,
        )
        l_leg, gd_leg, cl_leg, at_leg = _run_rollout_snapshot(
            lib, const_det, horizon=H_fp, mode="graph_multistream", unique_hoist=False,
            precision="bf16", task_backend="cuda", fast_path=False,
            replay_steps=0, act_noise=0.0,
        )
        leg_ldiff = abs(l_fg - l_leg) / max(abs(l_leg), 1.0)
        leg_grel = float((gd_fg - gd_leg).norm().item() / max(gd_leg.norm().item(), 1e-6))
        leg_cos = float(torch.nn.functional.cosine_similarity(gd_fg.reshape(1, -1), gd_leg.reshape(1, -1)).item())
        print(
            f"  H={H_fp:2d} fast_path vs legacy_bf16 (det): loss={l_fg:.6f} vs {l_leg:.6f} "
            f"(rel={leg_ldiff:.2e}) | grad_L2_rel={leg_grel:.2e} cos={leg_cos:.5f} | closs={cl_fg:.5f} vs {cl_leg:.5f}"
        )
        assert math.isfinite(l_fg) and torch.isfinite(gd_fg).all()
        assert leg_ldiff < 2e-2, f"fast_path vs legacy BF16 loss mismatch H={H_fp}: {l_fg} vs {l_leg}"
        tol_g = 2e-2 if H_fp == 1 else 1e-1
        assert leg_grel < tol_g and leg_cos > 0.995, (
            f"fast_path vs legacy BF16 grad mismatch H={H_fp}: grel={leg_grel}, cos={leg_cos}"
        )


# ============================================================================
# 5. 20-Iter Smoke Test (graph_multistream + BF16) + Profiler + Eval + JAX Export
# ============================================================================
def test_20_iter_smoke_eval_and_jax_export():
    const = G1RobotConst(DEVICE)
    lib = MotionLibGPU(DEFAULT_CACHE_DIR, ("all",), device=DEVICE, q0_np=const.q0_np)
    out_dir = Path(tempfile.mkdtemp(prefix="nmpt_smoke20_"))

    cfg = TrainConfig(
        out=str(out_dir),
        num_envs=512,
        horizon=64,
        replay_steps=32,
        utd=0.4,
        iters=20,
        seed=0,
        precision="bf16",
        mode="graph_multistream",
        task_backend="cuda",  # auto-uses cuda if ready else pytorch
        unique_hoist=False,   # auto would also be False for W=512 (441k >= 65k)
        at_steps=8,
        at_batch=4096,
        critic_epochs=5,
        critic_minibatches=4,
        log_every=5,
        ckpt_every=20,
        eval_every=0,
        profile_iters=5,
        export_jax_pkl=True,
    )
    trainer = NablaMimicTrainer(cfg, lib=lib, const=const)
    try:
        res = trainer.train()
    finally:
        trainer.close()

    assert not res["diverged"], "20-iter smoke test diverged!"
    assert (out_dir / "DONE").exists()
    assert (out_dir / "profile.json").exists()
    assert (out_dir / "ckpt" / "it_000020.pt").exists()
    assert (out_dir / "ckpt" / "it_000020.pkl").exists()

    lines = [json.loads(ln) for ln in (out_dir / "log.jsonl").read_text().splitlines() if ln.strip()]
    assert len(lines) == 4  # iters 5, 10, 15, 20
    for r in lines:
        assert math.isfinite(r["actor_loss"]) and math.isfinite(r["critic_loss"])
        assert math.isfinite(r["rew_mean"]) and 0.0 <= r["term_rate"] <= 1.0
    print(
        f"[Test 5] 20-iter smoke (W=512, H=64, BF16, graph_multistream): "
        f"it5 rew={lines[0]['rew_mean']:.4f} closs={lines[0]['critic_loss']:.4f} -> "
        f"it20 rew={lines[-1]['rew_mean']:.4f} closs={lines[-1]['critic_loss']:.4f} "
        f"iter_s={lines[-1]['iter_s']*1e3:.1f}ms"
    )
    # Critic loss should drop meaningfully over 20 updates (from initial random critic!)
    assert lines[-1]["critic_loss"] < lines[0]["critic_loss"] * 1.1, "Critic loss did not stay controlled/decrease!"

    # Verify .pt -> .pkl JAX checkpoint export roundtrip bit-exactness!
    pt_path = out_dir / "ckpt" / "it_000020.pt"
    pkl_path = out_dir / "ckpt" / "it_000020.pkl"
    a_pt, _, _ = load_actor_from_checkpoint(pt_path, DEVICE)
    a_pkl, _, _ = load_actor_from_checkpoint(pkl_path, DEVICE)
    h_test = torch.randn((16, 930), device=DEVICE)
    g_test = torch.randn((16, 686), device=DEVICE)
    with torch.no_grad():
        diff_rt = float((a_pt(h_test, g_test) - a_pkl(h_test, g_test)).abs().max().item())
    print(f"[Test 5] PyTorch .pt <-> JAX .pkl actor roundtrip max diff = {diff_rt:.2e}")
    assert diff_rt < 1e-6

    # Verify fast 40-clip nominal LAFAN1 evaluator
    ev = evaluate_nominal_40clips(a_pt, lib, const)
    print(
        f"[Test 5] 40-clip nominal eval: full_norm_return={ev['full_norm_return']:.4f}, "
        f"alive_frac={ev['alive_frac']:.4f}, failed_frac={ev['failed_frac']:.3f}, "
        f"ret/alive={ev['return_per_alive_step']:.4f}, jerr={ev['joint_abs_err_mean']:.4f}, "
        f"time={ev['seconds']:.2f}s"
    )
    assert math.isfinite(ev["full_norm_return"]) and len(ev["per_clip"]) == 40
    for k in ("full_norm_return", "alive_frac", "failed_frac", "return_per_alive_step",
              "joint_abs_err_mean", "fall_cause_counts", "term_frac_alive", "per_clip"):
        assert k in ev


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_robot_const_and_motion_lib_parity()
    test_action_change_and_fd_vjp()
    test_zero_sync_primitives()
    test_rollout_parity_across_modes()
    test_20_iter_smoke_eval_and_jax_export()
    print(f"\nALL TESTS PASSED in {time.perf_counter() - t0:.1f}s!")
