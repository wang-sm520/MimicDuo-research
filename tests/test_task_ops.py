#!/usr/bin/env python3
"""Comprehensive numerical parity, analytical VJP, CUDA Graph, and latency verification for G1TaskEngine."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from g1cuda.build import BUILD_DIR, build_task_libraries  # noqa: E402
from g1cuda.task_ops import (  # noqa: E402
    BM_ANCHOR_K,
    BM_HIST_LEN,
    BM_LINK_IDS,
    BM_NUM_BODIES,
    BM_PROPRIO_DIM,
    BM_TERM_NAMES,
    BM_TORSO_LID,
    G1_NQ,
    G1_NU,
    G1_NUM_LINKS,
    G1_NV,
    G1TaskEngine,
)

# ============================================================================
# PURE-PYTORCH REFERENCE IMPLEMENTATION OF NABLAMIMIC/ENV.PY
# ============================================================================

def _qw_inv(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)


def _qw_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _qw_rot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u = q[..., 1:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + q[..., 0:1] * t + torch.cross(u, t, dim=-1)


def _qw_yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    h = 0.5 * yaw
    zeros = torch.zeros_like(h)
    return torch.stack([torch.cos(h), zeros, zeros, torch.sin(h)], dim=-1)


def _qw_grav_b(q_wxyz: torch.Tensor) -> torch.Tensor:
    g = torch.tensor([0.0, 0.0, -1.0], dtype=q_wxyz.dtype, device=q_wxyz.device).expand(q_wxyz.shape[:-1] + (3,))
    return _qw_rot(_qw_inv(q_wxyz), g)


def _qw_rot6d(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], dim=-1)
    c1 = torch.stack([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)], dim=-1)
    return torch.cat([c0, c1], dim=-1)


def _qw_angle_sq(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    e = _qw_mul(q1, _qw_inv(q2))
    vn = torch.sqrt((e[..., 1:4] ** 2).sum(dim=-1) + 1e-12)
    return (2.0 * torch.atan2(vn, torch.abs(e[..., 0]))) ** 2


def _xyzw_to_wxyz(q_xyzw: torch.Tensor) -> torch.Tensor:
    return torch.stack([q_xyzw[..., 3], q_xyzw[..., 0], q_xyzw[..., 1], q_xyzw[..., 2]], dim=-1)


def bm_obs_rew_torch_ref(
    q_next: torch.Tensor,
    v_next: torch.Tensor,
    xpos: torch.Tensor,
    xquat_wxyz: torch.Tensor,
    cvel: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    enc_bias: torch.Tensor,
    ref_qpos_cur: torch.Tensor,
    ref_qpos_prev: torch.Tensor,
    ref_qpos_next_base: torch.Tensor,
    ref_body_pos: torch.Tensor,
    ref_body_quat_wxyz: torch.Tensor,
    ref_body_lin: torch.Tensor,
    ref_body_ang: torch.Tensor,
    is_fresh: torch.Tensor,
    *,
    q0: torch.Tensor,
    action_scale: torch.Tensor,
    soft_lo: torch.Tensor,
    soft_hi: torch.Tensor,
    dt: float = 0.02,
    term_height: float = 0.25,
    term_tilt: float = 0.80,
    tp_w: float = 2.0,
    tp_dz0: float = 0.08,
    tp_dtilt0: float = 0.10,
    residual_action: bool = True,
    action_rate_setpoint: bool = True,
):
    lids = list(BM_LINK_IDS)
    pos = xpos[:, lids, :]
    quat = xquat_wxyz[:, lids, :]
    ang = cvel[:, lids, :3]
    lin = cvel[:, lids, 3:]

    ra_p = pos[:, BM_ANCHOR_K, :]
    ra_q = quat[:, BM_ANCHOR_K, :]
    ma_p = ref_body_pos[:, BM_ANCHOR_K, :]
    ma_q = ref_body_quat_wxyz[:, BM_ANCHOR_K, :]

    d_pos = torch.cat([ra_p[:, :2], ma_p[:, 2:3]], dim=-1)
    d_ori = _qw_yaw(_qw_mul(ra_q, _qw_inv(ma_q)))

    rel_p = d_pos[:, None, :] + _qw_rot(d_ori[:, None, :].expand(-1, BM_NUM_BODIES, -1), ref_body_pos - ma_p[:, None, :])
    rel_q = _qw_mul(d_ori[:, None, :].expand(-1, BM_NUM_BODIES, -1), ref_body_quat_wxyz)

    e_rpos = ((ma_p - ra_p) ** 2).sum(dim=-1)
    e_rori = _qw_angle_sq(ma_q, ra_q)
    e_bpos = ((rel_p - pos) ** 2).sum(dim=-1).mean(dim=-1)
    e_bori = _qw_angle_sq(rel_q, quat).mean(dim=-1)
    e_blin = ((ref_body_lin - lin) ** 2).sum(dim=-1).mean(dim=-1)
    e_bang = ((ref_body_ang - ang) ** 2).sum(dim=-1).mean(dim=-1)

    t_rpos = dt * 0.5 * torch.exp(-e_rpos / (0.3 ** 2))
    t_rori = dt * 0.5 * torch.exp(-e_rori / (0.4 ** 2))
    t_bpos = dt * 1.0 * torch.exp(-e_bpos / (0.3 ** 2))
    t_bori = dt * 1.0 * torch.exp(-e_bori / (0.4 ** 2))
    t_blin = dt * 1.0 * torch.exp(-e_blin / (1.0 ** 2))
    t_bang = dt * 1.0 * torch.exp(-e_bang / (3.14 ** 2))

    if residual_action and action_rate_setpoint:
        fresh_b = (is_fresh != 0)[:, None]
        chg_fresh = action + (ref_qpos_next_base - q0[None, :]) / action_scale[None, :]
        chg_cont = (action - prev_action) + (ref_qpos_next_base - ref_qpos_prev[:, 7:]) / action_scale[None, :]
        chg = torch.where(fresh_b, chg_fresh, chg_cont)
    else:
        chg = action - prev_action
    t_arat = dt * (-0.1) * (chg ** 2).sum(dim=-1)

    qj = q_next[:, 7:]
    jlim = (torch.clamp(qj - soft_hi[None, :], min=0.0) + torch.clamp(soft_lo[None, :] - qj, min=0.0)).sum(dim=-1)
    t_jlim = dt * (-2.0) * jlim

    terms = torch.stack([t_rpos, t_rori, t_bpos, t_bori, t_blin, t_bang, t_arat, t_jlim], dim=-1)
    reward = terms.sum(dim=-1)
    reward = torch.where(torch.isfinite(reward), reward, torch.zeros_like(reward))

    q_root = _xyzw_to_wxyz(q_next[:, 3:7])
    rq_root = _xyzw_to_wxyz(ref_qpos_cur[:, 3:7])
    grav_b = _qw_grav_b(q_root)
    ref_gz = _qw_grav_b(rq_root)[:, 2]

    dz = torch.abs(q_next[:, 2] - ref_qpos_cur[:, 2])
    dtilt = torch.abs(grav_b[:, 2] - ref_gz)
    ez = torch.clamp(dz - tp_dz0, min=0.0) / (term_height - tp_dz0)
    et = torch.clamp(dtilt - tp_dtilt0, min=0.0) / (term_tilt - tp_dtilt0)
    term_pen = -tp_w * dt * (ez ** 2 + et ** 2)
    term_pen = torch.where(torch.isfinite(term_pen), term_pen, torch.zeros_like(term_pen))

    bad = (~torch.isfinite(q_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1))
    terminated = ((dz > term_height) | (dtilt > term_tilt) | bad).to(torch.float32)

    proprio = torch.cat(
        [
            qj - q0[None, :] + enc_bias,
            v_next[:, 6:] * 0.2,
            v_next[:, 3:6] * 0.5,
            grav_b,
            action,
        ],
        dim=-1,
    )

    anc_pos = _qw_rot(_qw_inv(ra_q), ma_p - ra_p)
    anc_rot6 = _qw_rot6d(_qw_mul(_qw_inv(ra_q), ma_q))
    anchor_rel = torch.cat([anc_pos, anc_rot6], dim=-1)

    qy_inv = _qw_inv(_qw_yaw(q_root))
    v_loc = _qw_rot(qy_inv, v_next[:, :3])
    root_err = torch.cat([q_next[:, 2:3] - ref_qpos_cur[:, 2:3], v_loc], dim=-1)

    return reward, term_pen, terminated, proprio, anchor_rel, root_err, terms


def _rand_unit_quat_xyzw(shape, device):
    q = torch.randn(shape + (4,), device=device)
    return q / q.norm(dim=-1, keepdim=True)


def _rand_unit_quat_wxyz(shape, device):
    q = torch.randn(shape + (4,), device=device)
    return q / q.norm(dim=-1, keepdim=True)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a - b).abs().max().item()
    denom = max(b.abs().max().item(), a.abs().max().item(), 1e-6)
    return diff / denom


# ============================================================================
# TESTS
# ============================================================================

def test_01_build_both_arches():
    print("\n=== Test 1: Build Portable Static-CUDART Task Libraries (sm_89 & sm_120) ===")
    paths = build_task_libraries(("sm_89", "sm_120"), force=False, verbose=False)
    for p in paths:
        assert p.exists() and p.stat().st_size > 100_000, f"Missing or tiny .so: {p}"
        print(f"  OK: {p.name} ({p.stat().st_size / 1e6:.2f} MB)")


def test_02_bm_obs_rew_forward_and_vjp_random():
    print("\n=== Test 2: bm_obs_rew_diff Forward & Analytical VJP vs PyTorch Reference (Random States) ===")
    torch.manual_seed(123)
    W = 64
    dev = torch.device("cuda:0")

    for residual, sp_rate in [(True, True), (True, False), (False, True)]:
        eng = G1TaskEngine(
            W, max_horizon=4, residual_action=residual, action_rate_setpoint=sp_rate, device=dev
        )
        q_next = torch.randn((W, G1_NQ), device=dev) * 0.5
        q_next[:, 2] = 0.78 + 0.35 * torch.randn((W,), device=dev)  # triggers both term_pen & terminated
        q_next[:, 3:7] = _rand_unit_quat_xyzw((W,), dev)
        # Push some joints past soft_lo / soft_hi to test joint_limit & VJP!
        q_next[:, 7:] = eng.q0[None, :] + 1.8 * torch.randn((W, G1_NU), device=dev)
        v_next = torch.randn((W, G1_NV), device=dev) * 1.2
        xpos = torch.randn((W, G1_NUM_LINKS, 3), device=dev) * 0.5
        xquat = _rand_unit_quat_wxyz((W, G1_NUM_LINKS), dev)
        cvel = torch.randn((W, G1_NUM_LINKS, 6), device=dev) * 1.5
        action = torch.randn((W, G1_NU), device=dev) * 0.6
        prev_action = torch.randn((W, G1_NU), device=dev) * 0.6
        enc_bias = (torch.rand((W, G1_NU), device=dev) * 2.0 - 1.0) * 0.01

        ref_qpos_cur = torch.randn((W, G1_NQ), device=dev) * 0.3
        ref_qpos_cur[:, 2] = 0.78
        ref_qpos_cur[:, 3:7] = _rand_unit_quat_xyzw((W,), dev)
        ref_qpos_prev = torch.randn((W, G1_NQ), device=dev) * 0.3
        ref_qpos_prev[:, 3:7] = _rand_unit_quat_xyzw((W,), dev)
        ref_qpos_next_base = ref_qpos_cur[:, 7:] + 0.05 * torch.randn((W, G1_NU), device=dev)
        ref_bp = torch.randn((W, BM_NUM_BODIES, 3), device=dev) * 0.5
        ref_bq = _rand_unit_quat_wxyz((W, BM_NUM_BODIES), dev)
        ref_bl = torch.randn((W, BM_NUM_BODIES, 3), device=dev) * 1.5
        ref_ba = torch.randn((W, BM_NUM_BODIES, 3), device=dev) * 1.5
        # Half fresh, half continuing
        is_fresh = (torch.arange(W, device=dev) % 2 == 0).to(torch.uint8)

        # Forward parity
        outs_cu = eng.bm_obs_rew_diff(
            q_next, v_next, xpos, xquat, cvel, action, prev_action, enc_bias,
            ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_bp, ref_bq, ref_bl, ref_ba, is_fresh, return_terms=True,
        )
        outs_ref = bm_obs_rew_torch_ref(
            q_next, v_next, xpos, xquat, cvel, action, prev_action, enc_bias,
            ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
            q0=eng.q0, action_scale=eng.action_scale, soft_lo=eng.soft_lo, soft_hi=eng.soft_hi,
            residual_action=residual, action_rate_setpoint=sp_rate,
        )
        names = ["reward", "term_pen", "terminated", "proprio", "anchor_rel", "root_err", "terms"]
        max_fwd = 0.0
        for name, a, b in zip(names, outs_cu, outs_ref):
            err = (a - b).abs().max().item()
            max_fwd = max(max_fwd, err)
            assert err < 1e-5, f"Forward mismatch on {name} (res={residual}, sp={sp_rate}): {err:.2e}"

        # VJP parity across ALL 7 inputs (both combined and single-cotangent subsets)
        cot_rew = torch.randn((W,), device=dev)
        cot_tp = torch.randn((W,), device=dev)
        cot_prop = torch.randn((W, BM_PROPRIO_DIM), device=dev)
        cot_anc = torch.randn((W, 9), device=dev)
        cot_rerr = torch.randn((W, 4), device=dev)

        in_names = ["q_next", "v_next", "xpos", "xquat", "cvel", "action", "prev_action"]
        base_inputs = [q_next, v_next, xpos, xquat, cvel, action, prev_action]

        cu_vars = [x.detach().clone().requires_grad_(True) for x in base_inputs]
        ref_vars = [x.detach().clone().requires_grad_(True) for x in base_inputs]

        o_cu = eng.bm_obs_rew_diff(
            *cu_vars, enc_bias, ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_bp, ref_bq, ref_bl, ref_ba, is_fresh, return_terms=False,
        )
        o_ref = bm_obs_rew_torch_ref(
            *ref_vars, enc_bias, ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
            q0=eng.q0, action_scale=eng.action_scale, soft_lo=eng.soft_lo, soft_hi=eng.soft_hi,
            residual_action=residual, action_rate_setpoint=sp_rate,
        )[:6]

        cots = (cot_rew, cot_tp, None, cot_prop, cot_anc, cot_rerr)
        loss_cu = sum((o * c).sum() for o, c in zip(o_cu, cots) if c is not None)
        loss_ref = sum((o * c).sum() for o, c in zip(o_ref, cots) if c is not None)
        loss_cu.backward()
        loss_ref.backward()

        max_rel = 0.0
        for nm, cv, rv in zip(in_names, cu_vars, ref_vars):
            rel = _rel_err(cv.grad, rv.grad)
            max_rel = max(max_rel, rel)
            assert rel < 1e-5, f"VJP mismatch on {nm} (res={residual}, sp={sp_rate}): rel={rel:.2e}"
        print(f"  [res={int(residual)} sp={int(sp_rate)}] max_fwd_abs={max_fwd:.2e}  max_vjp_rel={max_rel:.2e}  OK")

    # Test non-finite guard (NaN in q_next / Inf in v_next) in BOTH fwd and VJP!
    q_nan = q_next.detach().clone()
    q_nan[0, 5] = float("nan")
    q_nan.requires_grad_(True)
    v_inf = v_next.detach().clone()
    v_inf[1, 10] = float("inf")
    v_inf.requires_grad_(True)
    xp_n = xpos.detach().clone().requires_grad_(True)
    xq_n = xquat.detach().clone().requires_grad_(True)
    cv_n = cvel.detach().clone().requires_grad_(True)
    a_n = action.detach().clone().requires_grad_(True)
    pa_n = prev_action.detach().clone().requires_grad_(True)
    o_nan = eng.bm_obs_rew_diff(
        q_nan, v_inf, xp_n, xq_n, cv_n, a_n, pa_n, enc_bias,
        ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
        ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
    )
    assert o_nan[2][0].item() == 1.0 and o_nan[2][1].item() == 1.0, "Non-finite q/v must trigger terminated=1"
    assert torch.isfinite(o_nan[0]).all() and torch.isfinite(o_nan[1]).all(), "Non-finite reward/term_pen must be zeroed"
    (o_nan[0].sum() + o_nan[1].sum() + o_nan[3].sum() + o_nan[4].sum() + o_nan[5].sum()).backward()
    for nm, t in [("q", q_nan), ("v", v_inf), ("xp", xp_n), ("xq", xq_n), ("cv", cv_n), ("a", a_n), ("pa", pa_n)]:
        assert torch.isfinite(t.grad).all(), f"NaN escaped VJP into {nm}.grad!"
        assert t.grad[:2].abs().max().item() == 0.0, f"Exploded worlds [0,1] must have zero grad in {nm}.grad!"
    print("  [non-finite guard] fwd terminated=1 & zero NaNs in ALL 7 VJP outputs OK")

    # Test null cotangent skipping (each output individually)
    for idx, tag in [(0, "reward"), (1, "term_pen"), (3, "proprio"), (4, "anchor_rel"), (5, "root_err")]:
        cv = [x.detach().clone().requires_grad_(True) for x in base_inputs]
        rv = [x.detach().clone().requires_grad_(True) for x in base_inputs]
        oc = eng.bm_obs_rew_diff(
            *cv, enc_bias, ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
        )
        or_ = bm_obs_rew_torch_ref(
            *rv, enc_bias, ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
            q0=eng.q0, action_scale=eng.action_scale, soft_lo=eng.soft_lo, soft_hi=eng.soft_hi,
            residual_action=False, action_rate_setpoint=True,
        )[:6]
        c_only = torch.randn_like(oc[idx])
        (oc[idx] * c_only).sum().backward()
        (or_[idx] * c_only).sum().backward()
        mrel = max(
            _rel_err(
                a.grad if a.grad is not None else torch.zeros_like(a),
                b.grad if b.grad is not None else torch.zeros_like(b),
            )
            for a, b in zip(cv, rv)
        )
        assert mrel < 1e-5, f"Single-cotangent VJP mismatch on {tag}: {mrel:.2e}"
    print("  [single-cotangent null-ptr skipping] all 5 differentiable outputs OK")


def test_03_bm_obs_rew_real_lafan1():
    print("\n=== Test 3: bm_obs_rew_diff Forward & VJP on Real LAFAN1 Motion States ===")
    sys.path.insert(0, str(ROOT / "third_party" / "NablaMimic" / "src"))
    from nablamimic import motion, robot

    BM_BODIES = (
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    )
    clips = motion.all_clip_names()
    assert clips, "No LAFAN1 clips found"
    m = robot.build(motion.SCENE)
    lib = motion.load_library(clips[:2], model=m, bodies=BM_BODIES)

    dev = torch.device("cuda:0")
    W = 64
    eng = G1TaskEngine(W, max_horizon=4, residual_action=True, action_rate_setpoint=True, device=dev)

    # Convert reference qpos from MuJoCo wxyz -> G1Cuda xyzw
    wxyz_to_xyzw = np.array([0, 1, 2, 4, 5, 6, 3] + list(range(7, G1_NQ)), dtype=np.int64)
    ref_q_xyzw = torch.from_numpy(lib.qpos[:, wxyz_to_xyzw]).to(dev)
    ref_v = torch.from_numpy(lib.qvel).to(dev)
    ref_bp_all = torch.from_numpy(lib.body_pos).to(dev)
    ref_bq_all = torch.from_numpy(lib.body_quat).to(dev)
    ref_bl_all = torch.from_numpy(lib.body_lin_vel).to(dev)
    ref_ba_all = torch.from_numpy(lib.body_ang_vel).to(dev)

    torch.manual_seed(7)
    f_prev = torch.randint(0, len(lib.qpos) - 2, (W,), device=dev)
    f_cur = f_prev + 1

    # Perturb real LAFAN1 frames slightly and compute kinematics via G1TaskEngine.kin_fwd!
    q_cur = ref_q_xyzw[f_cur].clone()
    q_cur[:, :3] += 0.03 * torch.randn((W, 3), device=dev)
    q_cur[:, 7:] += 0.05 * torch.randn((W, G1_NU), device=dev)
    v_cur = ref_v[f_cur] + 0.1 * torch.randn((W, G1_NV), device=dev)
    xpos, xquat, cvel = eng.kin_fwd(q_cur, v_cur)

    # Also test exact unperturbed reference frame -> tracking reward should be near max (0.10)!
    xp_exact, xq_exact, cv_exact = eng.kin_fwd(ref_q_xyzw[f_cur], ref_v[f_cur])
    zero_a = torch.zeros((W, G1_NU), device=dev)
    rew_ex, tp_ex, term_ex, *_ = eng.bm_obs_rew_notape(
        ref_q_xyzw[f_cur], ref_v[f_cur], xp_exact, xq_exact, cv_exact,
        zero_a, zero_a, zero_a,
        ref_q_xyzw[f_cur], ref_q_xyzw[f_cur], ref_q_xyzw[f_cur, 7:],
        ref_bp_all[f_cur], ref_bq_all[f_cur], ref_bl_all[f_cur], ref_ba_all[f_cur],
        torch.zeros((W,), dtype=torch.uint8, device=dev),
        return_terms=True,
    )
    print(f"  Exact LAFAN1 replay: mean_rew={rew_ex.mean().item():.6f} (max=0.100000), mean_tp={tp_ex.mean().item():.6f}, term_rate={term_ex.mean().item():.4f}")
    assert rew_ex.mean().item() > 0.095, f"Expected near-max tracking reward on exact LAFAN1 frame, got {rew_ex.mean().item()}"
    assert tp_ex.abs().max().item() < 1e-6
    assert term_ex.sum().item() == 0.0

    # Perturbed LAFAN1 parity vs PyTorch reference (fwd + VJP)
    action = 0.2 * torch.randn((W, G1_NU), device=dev)
    prev_action = 0.2 * torch.randn((W, G1_NU), device=dev)
    enc_bias = (torch.rand((W, G1_NU), device=dev) * 2.0 - 1.0) * 0.01
    is_fresh = (torch.arange(W, device=dev) < W // 4).to(torch.uint8)

    base_inputs = [q_cur, v_cur, xpos, xquat, cvel, action, prev_action]
    cv = [x.detach().clone().requires_grad_(True) for x in base_inputs]
    rv = [x.detach().clone().requires_grad_(True) for x in base_inputs]

    o_cu = eng.bm_obs_rew_diff(
        *cv, enc_bias, ref_q_xyzw[f_cur], ref_q_xyzw[f_prev], ref_q_xyzw[f_cur, 7:],
        ref_bp_all[f_cur], ref_bq_all[f_cur], ref_bl_all[f_cur], ref_ba_all[f_cur],
        is_fresh, return_terms=True,
    )
    o_ref = bm_obs_rew_torch_ref(
        *rv, enc_bias, ref_q_xyzw[f_cur], ref_q_xyzw[f_prev], ref_q_xyzw[f_cur, 7:],
        ref_bp_all[f_cur], ref_bq_all[f_cur], ref_bl_all[f_cur], ref_ba_all[f_cur],
        is_fresh, q0=eng.q0, action_scale=eng.action_scale, soft_lo=eng.soft_lo, soft_hi=eng.soft_hi,
    )

    max_fwd = max((a - b).abs().max().item() for a, b in zip(o_cu, o_ref))
    assert max_fwd < 1e-5, f"LAFAN1 forward mismatch: {max_fwd:.2e}"

    cots = [torch.randn_like(o_cu[i]) if i not in (2, 6) else None for i in range(7)]
    sum((a * c).sum() for a, c in zip(o_cu, cots) if c is not None).backward()
    sum((b * c).sum() for b, c in zip(o_ref, cots) if c is not None).backward()
    max_vjp = max(_rel_err(a.grad, b.grad) for a, b in zip(cv, rv))
    assert max_vjp < 1e-5, f"LAFAN1 VJP mismatch: {max_vjp:.2e}"
    print(f"  Perturbed LAFAN1 ({clips[0]}, {clips[1]}): max_fwd_abs={max_fwd:.2e}  max_vjp_rel={max_vjp:.2e}  OK")


def test_04_end_to_end_step_kin_bm_fd():
    print("\n=== Test 4: End-to-End ctrl_of + step_kin_diff + bm_obs_rew_diff VJP vs Central FD ===")
    torch.manual_seed(42)
    W = 4
    dev = torch.device("cuda:0")
    eng = G1TaskEngine(
        W, max_horizon=4, substeps=4, max_iterations=20, solver_tol=1e-6,
        warm_start=False, residual_action=True, action_rate_setpoint=True, device=dev,
    )
    eng.warmup()

    q0_state = torch.zeros((W, G1_NQ), device=dev)
    q0_state[:, 2] = 0.785  # standing near floor contact!
    q0_state[:, 3:7] = torch.tensor([0.05, 0.08, -0.04, 0.99], device=dev)
    q0_state[:, 3:7] /= q0_state[:, 3:7].norm(dim=-1, keepdim=True)
    q0_state[:, 7:] = eng.q0[None, :] + 0.05 * torch.randn((W, G1_NU), device=dev)
    v0_state = 0.15 * torch.randn((W, G1_NV), device=dev)
    ws0 = torch.zeros((W, G1_NV), device=dev)
    fr = torch.full((W,), 0.8, device=dev)
    cm = torch.zeros((W, 3), device=dev)
    a0 = 0.1 * torch.randn((W, G1_NU), device=dev)
    pa0 = 0.1 * torch.randn((W, G1_NU), device=dev)
    eb = torch.zeros((W, G1_NU), device=dev)

    ref_q = q0_state.clone()
    ref_q[:, 2] = 0.74
    ref_xp, ref_xq, ref_cv = eng.kin_fwd(ref_q, torch.zeros_like(v0_state))
    lids = list(BM_LINK_IDS)
    ref_bp = ref_xp[:, lids, :].contiguous()
    ref_bq = ref_xq[:, lids, :].contiguous()
    ref_bl = ref_cv[:, lids, 3:].contiguous()
    ref_ba = ref_cv[:, lids, :3].contiguous()
    is_fresh = torch.zeros((W,), dtype=torch.uint8, device=dev)

    w_rew = torch.randn((W,), device=dev)
    w_tp = torch.randn((W,), device=dev)
    w_prop = 0.1 * torch.randn((W, BM_PROPRIO_DIM), device=dev)
    w_anc = 0.3 * torch.randn((W, 9), device=dev)
    w_rerr = 0.3 * torch.randn((W, 4), device=dev)

    for slot_name, slot in [("resident slot=0", 0), ("dynamic slot=-1 (GSAC)", -1)]:
        def run_fn(q, v, a, pa):
            ctrl = eng.ctrl_of(a, ref_q[:, 7:])
            q2, v2, _ws2, xp, xq, cv = eng.step_kin_diff(q, v, ws0, ctrl, fr, cm, slot=slot)
            rew, tp, _term, prop, anc, rerr = eng.bm_obs_rew_diff(
                q2, v2, xp, xq, cv, a, pa, eb,
                ref_q, ref_q, ref_q[:, 7:],
                ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
            )
            return (rew * w_rew).sum() + (tp * w_tp).sum() + (prop * w_prop).sum() + (anc * w_anc).sum() + (rerr * w_rerr).sum()

        inputs = (q0_state, v0_state, a0, pa0)
        vars_ = [x.detach().clone().requires_grad_(True) for x in inputs]
        loss = run_fn(*vars_)
        loss.backward()

        dq = torch.randn_like(q0_state)
        dq[:, 3:7] -= (dq[:, 3:7] * q0_state[:, 3:7]).sum(dim=-1, keepdim=True) * q0_state[:, 3:7]
        dv = torch.randn_like(v0_state)
        da = torch.randn_like(a0)
        dpa = torch.randn_like(pa0)

        for tag, dirs, eps in [
            ("da", (torch.zeros_like(q0_state), torch.zeros_like(v0_state), da, torch.zeros_like(pa0)), 1e-3),
            ("dpa", (torch.zeros_like(q0_state), torch.zeros_like(v0_state), torch.zeros_like(a0), dpa), 2e-2),
            ("dv", (torch.zeros_like(q0_state), dv, torch.zeros_like(a0), torch.zeros_like(pa0)), 1e-3),
            ("dq", (dq, torch.zeros_like(v0_state), torch.zeros_like(a0), torch.zeros_like(pa0)), 5e-4),
        ]:
            ana = float(sum((x.grad * d).sum() for x, d in zip(vars_, dirs)).item())
            with torch.no_grad():
                lp = run_fn(*(x + eps * d for x, d in zip(inputs, dirs))).item()
                lm = run_fn(*(x - eps * d for x, d in zip(inputs, dirs))).item()
            fd = (lp - lm) / (2.0 * eps)
            rel = abs(ana - fd) / max(abs(ana), abs(fd), 1e-6)
            print(f"  [{slot_name:22s} | {tag:3s}]: ana={ana:+.6f}  fd={fd:+.6f}  rel={rel:.2e}")
            assert rel < 1e-3, f"End-to-end FD mismatch ({slot_name}, {tag}): rel={rel:.2e}"

    # Multi-step BPTT (H=4 steps using tape_ring slots 0..3!)
    def run_bptt4(q, v, a):
        qc, vc, ws, pa = q, v, ws0, pa0
        tot = torch.zeros((), device=dev)
        for t in range(4):
            ctrl = eng.ctrl_of(a, ref_q[:, 7:])
            qc, vc, ws, xp, xq, cv = eng.step_kin_diff(qc, vc, ws, ctrl, fr, cm, slot=t)
            rew, tp, _term, prop, anc, rerr = eng.bm_obs_rew_diff(
                qc, vc, xp, xq, cv, a, pa, eb,
                ref_q, ref_q, ref_q[:, 7:],
                ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
            )
            tot = tot + (rew * w_rew).sum() + (tp * w_tp).sum() + (anc * w_anc).sum()
            pa = a
        return tot

    qv4 = q0_state.detach().clone().requires_grad_(True)
    vv4 = v0_state.detach().clone().requires_grad_(True)
    av4 = a0.detach().clone().requires_grad_(True)
    run_bptt4(qv4, vv4, av4).backward()
    da4 = torch.randn_like(a0)
    ana4 = float((av4.grad * da4).sum().item())
    with torch.no_grad():
        lp4 = run_bptt4(q0_state, v0_state, a0 + 1e-3 * da4).item()
        lm4 = run_bptt4(q0_state, v0_state, a0 - 1e-3 * da4).item()
    fd4 = (lp4 - lm4) / 2e-3
    rel4 = abs(ana4 - fd4) / max(abs(ana4), abs(fd4), 1e-6)
    print(f"  [BPTT H=4 slots 0..3    | da ]: ana={ana4:+.6f}  fd={fd4:+.6f}  rel={rel4:.2e}")
    assert rel4 < 1e-3, f"Multi-step BPTT FD mismatch: rel={rel4:.2e}"


def test_05_ctrl_of():
    print("\n=== Test 5: ctrl_of Forward & Masked VJP (Batched & Broadcast Base, Clipped & Unclipped) ===")
    torch.manual_seed(99)
    W = 128
    dev = torch.device("cuda:0")
    eng = G1TaskEngine(W, max_horizon=1, device=dev)

    # Large actions so many entries saturate ctrl_lo / ctrl_hi
    action = 12.0 * torch.randn((W, G1_NU), device=dev)
    g_out = torch.randn((W, G1_NU), device=dev)

    for tag, base in [("broadcast [29]", eng.q0.clone()), ("batched [W,29]", eng.q0[None, :] + 0.5 * torch.randn((W, G1_NU), device=dev))]:
        a_cu = action.clone().requires_grad_(True)
        b_cu = base.clone().requires_grad_(base.ndim == 2)
        c_cu = eng.ctrl_of(a_cu, b_cu)
        (c_cu * g_out).sum().backward()

        a_ref = action.clone().requires_grad_(True)
        b_ref = base.clone().requires_grad_(base.ndim == 2)
        raw = b_ref + eng.action_scale * a_ref
        c_ref = torch.clamp(raw, eng.ctrl_lo, eng.ctrl_hi)
        (c_ref * g_out).sum().backward()

        fwd_err = (c_cu - c_ref).abs().max().item()
        ga_err = (a_cu.grad - a_ref.grad).abs().max().item()
        assert fwd_err < 1e-6 and ga_err < 1e-6, f"ctrl_of mismatch ({tag}): fwd={fwd_err:.2e}, ga={ga_err:.2e}"
        if base.ndim == 2:
            gb_err = (b_cu.grad - b_ref.grad).abs().max().item()
            assert gb_err < 1e-6, f"ctrl_of g_base mismatch: {gb_err:.2e}"
        print(f"  [{tag:16s}]: fwd_err={fwd_err:.2e}  ga_err={ga_err:.2e}  OK")


def test_06_median_clip_rows():
    print("\n=== Test 6: Zero-Sync GPU clip_rows_to_median & median_clip_inplace ===")
    torch.manual_seed(2026)
    dev = torch.device("cuda:0")
    eng = G1TaskEngine(4096, max_horizon=1, max_mclip_rows=262144, device=dev)

    def ref_clip(g_in: torch.Tensor, kappa: float, avg_even: bool):
        g = torch.where(torch.isfinite(g_in), g_in, torch.zeros_like(g_in))
        nrm = torch.sqrt((g ** 2).sum(dim=-1))
        bad_row = ~torch.isfinite(nrm)
        g = torch.where(bad_row[:, None], torch.zeros_like(g), g)
        nrm = torch.where(bad_row, torch.zeros_like(nrm), nrm)
        live = nrm > 0
        if live.any():
            vals = nrm[live]
            med = torch.nanquantile(vals, 0.5) if avg_even else torch.nanmedian(vals)
            thr = kappa * med
            if not torch.isfinite(thr):
                thr = torch.tensor(float("inf"), device=g.device)
        else:
            thr = torch.tensor(float("inf"), device=g.device)
        s = torch.clamp(thr / (nrm + 1e-30), max=1.0)
        g_out = g * s[:, None]
        n_live = live.sum().clamp(min=1).to(torch.float32)
        frac_cl = (live & (s < 1.0)).sum().to(torch.float32) / n_live
        sum_nrm = nrm.sum()
        frac_rm = (nrm * (1.0 - s)).sum() / (sum_nrm + 1e-30) if sum_nrm > 0 else torch.tensor(0.0, device=g.device)
        return g_out, torch.stack([frac_cl, frac_rm])

    # Test small (N=16), medium (N=4096, small-N SMEM path), large (N=65536, 262144 multi-block path)
    # with NaNs, +/-Infs, overflow rows, zero rows, and heavy-tail outliers!
    for N in [1, 15, 16, 4096, 65536, 262144]:
        for avg_even in (False, True):
            g0 = torch.randn((N, 29), device=dev)
            # Heavy tail outliers so ~15% rows get clipped
            if N >= 16:
                g0[::7] *= 10.0
                g0[0] = 0.0                         # zero row
                g0[1, 3] = float("nan")             # partial NaN row
                g0[2, 5] = float("inf")             # partial +Inf row
                g0[3, 7] = float("-inf")            # partial -Inf row
                g0[4, 0] = 1e25                     # L2 norm overflow row!
                g0[5] = float("nan")                # all-NaN row

            g_cu = g0.clone()
            stats_cu = torch.empty((2,), dtype=torch.float32, device=dev)
            eng.median_clip_inplace(g_cu, kappa=3.0, stats_out=stats_cu, accumulate_stats=False, avg_even=avg_even)
            g_ref, stats_ref = ref_clip(g0, kappa=3.0, avg_even=avg_even)

            g_err = _rel_err(g_cu, g_ref)
            s_err = (stats_cu - stats_ref).abs().max().item()
            assert torch.isfinite(g_cu).all(), f"Non-finite output for N={N}"
            assert g_err < 1e-5, f"median_clip mismatch N={N} avg_even={avg_even}: g_err={g_err:.2e}"
            assert s_err < 1e-5, f"median_clip stats mismatch N={N} avg_even={avg_even}: s_err={s_err:.2e} ({stats_cu.tolist()} vs {stats_ref.tolist()})"
        print(f"  N={N:6d} (with NaN/Inf/overflow/zero/outliers, both modes): g_rel={g_err:.2e}  stats_err={s_err:.2e}  OK")

    # Edge cases: all-zero / all-NaN, all-identical
    for tag, g_edge in [
        ("all_zero", torch.zeros((128, 29), device=dev)),
        ("all_nan", torch.full((128, 29), float("nan"), device=dev)),
        ("all_identical", torch.ones((128, 29), device=dev)),
    ]:
        g_cu = g_edge.clone()
        st_cu = torch.empty((2,), device=dev)
        eng.median_clip_inplace(g_cu, kappa=3.0, stats_out=st_cu)
        g_ref, st_ref = ref_clip(g_edge, kappa=3.0, avg_even=False)
        assert torch.isfinite(g_cu).all() and (g_cu - g_ref).abs().max().item() < 1e-6
        assert (st_cu - st_ref).abs().max().item() < 1e-6
        print(f"  Edge case [{tag:13s}]: OK")

    # Autograd clip_rows_to_median (both mutable probe and requires_grad=True probe)
    x = torch.randn((4096, 29), device=dev, requires_grad=True)
    g_up = torch.randn((4096, 29), device=dev)
    g_up[::5] *= 15.0
    g_up[0] = 0.0
    g_up[1, 0] = float("nan")
    probe_mut = torch.zeros((2,), device=dev)
    y = eng.clip_rows_to_median(x, kappa=3.0, probe=probe_mut)
    (y * g_up).sum().backward()
    g_ref, st_ref = ref_clip(g_up, kappa=3.0, avg_even=False)
    assert _rel_err(x.grad, g_ref) < 1e-5
    assert (probe_mut - st_ref).abs().max().item() < 1e-5

    x2 = torch.randn((4096, 29), device=dev, requires_grad=True)
    probe_ag = torch.zeros((2,), device=dev, requires_grad=True)
    y2 = eng.clip_rows_to_median(x2, kappa=3.0, probe=probe_ag)
    (y2 * g_up).sum().backward()
    assert _rel_err(x2.grad, g_ref) < 1e-5
    assert (probe_ag.grad - st_ref).abs().max().item() < 1e-5
    print("  clip_rows_to_median autograd (mutable probe + requires_grad probe): OK")


def test_07_post_step_reset_and_hist_diff():
    print("\n=== Test 7: Fused post_step_reset (In-Place + PRNG) & Differentiable hist_update_diff ===")
    torch.manual_seed(77)
    W = 64
    dev = torch.device("cuda:0")
    eng = G1TaskEngine(W, max_horizon=2, device=dev)

    # 1. Differentiable hist_update_diff
    hist_in = torch.randn((W, BM_HIST_LEN, BM_PROPRIO_DIM), device=dev, requires_grad=True)
    prop_in = torch.randn((W, BM_PROPRIO_DIM), device=dev, requires_grad=True)
    rst_hist = torch.randn((W, BM_HIST_LEN, BM_PROPRIO_DIM), device=dev)
    done = (torch.arange(W, device=dev) % 3 == 0).to(torch.float32)

    h_out = eng.hist_update_diff(hist_in, prop_in, rst_hist, done, enable_noise=True, seed=123)
    # Check noise bounds & shift
    done_b = done > 0.5
    assert torch.allclose(h_out[done_b], rst_hist[done_b], atol=1e-6)
    assert torch.allclose(h_out[~done_b, :-1], hist_in.detach()[~done_b, 1:], atol=1e-6)
    noise = (h_out[~done_b, -1] - prop_in.detach()[~done_b]).abs()
    assert noise[:, :29].max().item() <= 0.01 + 1e-6 and noise[:, :29].max().item() > 0.005
    assert noise[:, 29:58].max().item() <= 0.10 + 1e-6 and noise[:, 29:58].max().item() > 0.05
    assert noise[:, 58:61].max().item() <= 0.10 + 1e-6
    assert noise[:, 61:64].max().item() <= 0.05 + 1e-6
    assert noise[:, 64:].max().item() == 0.0

    # Check exact VJP (zero across done, exact pass-through for continuing envs)
    g_ho = torch.randn_like(h_out)
    (h_out * g_ho).sum().backward()
    assert hist_in.grad[done_b].abs().max().item() == 0.0
    assert prop_in.grad[done_b].abs().max().item() == 0.0
    assert hist_in.grad[~done_b, 0].abs().max().item() == 0.0
    assert torch.allclose(hist_in.grad[~done_b, 1:], g_ho[~done_b, :-1], atol=1e-6)
    assert torch.allclose(prop_in.grad[~done_b], g_ho[~done_b, -1], atol=1e-6)
    print("  hist_update_diff forward + noise bounds + masked VJP: OK")

    # 2. In-place post_step_reset
    ref_last = torch.full((200,), 100, dtype=torch.int32, device=dev)
    frame = torch.randint(0, 100, (W,), dtype=torch.int32, device=dev)
    frame[1] = 99  # will hit clip_ended
    ep = torch.randint(0, 100, (W,), dtype=torch.int32, device=dev)
    ep[2] = 499    # will hit max_ep=500
    term = torch.zeros((W,), device=dev)
    term[0] = 1.0  # will hit terminated
    q_s = torch.randn((W, G1_NQ), device=dev)
    v_s = torch.randn((W, G1_NV), device=dev)
    ws_s = torch.randn((W, G1_NV), device=dev)
    act = torch.randn((W, G1_NU), device=dev)
    prop = torch.randn((W, BM_PROPRIO_DIM), device=dev)
    anc = torch.randn((W, 9), device=dev)
    hist_buf = torch.randn((W, BM_HIST_LEN, BM_PROPRIO_DIM), device=dev)
    hist_orig = hist_buf.clone()
    rst_q = torch.randn((W, G1_NQ), device=dev)
    rst_v = torch.randn((W, G1_NV), device=dev)
    rst_frame = torch.zeros((W,), dtype=torch.int32, device=dev)
    rst_ep = torch.zeros((W,), dtype=torch.int32, device=dev)
    out_done = torch.empty((W,), device=dev)
    out_cend = torch.empty((W,), device=dev)
    out_pa = torch.empty((W, G1_NU), device=dev)
    out_anc_n = torch.empty((W, 6), device=dev)
    ctr0 = eng._step_counter_dev.item()

    eng.post_step_reset(
        max_ep=500, enable_noise=True, seed=42, ref_last=ref_last, terminated=term,
        frame_in=frame, ep_in=ep, q_step=q_s, v_step=v_s, ws_step=ws_s,
        action=act, proprio=prop, anchor_rel=anc, hist_in=hist_buf,
        rst_q=rst_q, rst_v=rst_v, rst_frame=rst_frame, rst_ep=rst_ep, rst_hist=rst_hist,
        out_done=out_done, out_clip_ended=out_cend,
        out_q=q_s, out_v=v_s, out_ws=ws_s, out_frame=frame, out_ep=ep,
        out_prev_a=out_pa, out_hist=hist_buf, out_anchor_ori_noisy=out_anc_n,
    )
    assert eng._step_counter_dev.item() == ctr0 + 1
    assert out_done[0].item() == 1.0 and out_done[1].item() == 1.0 and out_done[2].item() == 1.0
    assert out_cend[1].item() == 1.0
    assert torch.allclose(q_s[:3], rst_q[:3]) and ws_s[:3].abs().max().item() == 0.0
    assert torch.allclose(hist_buf[:3], rst_hist[:3])
    cont = out_done < 0.5
    assert torch.allclose(hist_buf[cont, :-1], hist_orig[cont, 1:], atol=1e-6)
    assert (out_anc_n - anc[:, 3:9]).abs().max().item() <= 0.05 + 1e-6
    print("  post_step_reset in-place aliasing + done/reset + PRNG counter inc: OK")


def test_08_cuda_graph_and_benchmark():
    print("\n=== Test 8: CUDA Graph Capture & Replay Parity + W=4096 Latency Benchmark ===")
    torch.manual_seed(314)
    W = 4096
    H = 4
    dev = torch.device("cuda:0")
    eng = G1TaskEngine(
        W, max_horizon=H, substeps=4, max_iterations=12, solver_tol=1e-4,
        warm_start=True, residual_action=True, action_rate_setpoint=True,
        fwd_wpb=1, adj_wpb=1, device=dev,
    )
    eng.warmup()

    # Realistic standing + slight perturbation across 4096 envs
    q_init = torch.zeros((W, G1_NQ), device=dev)
    q_init[:, 2] = 0.785
    q_init[:, 6] = 1.0
    q_init[:, 7:] = eng.q0[None, :] + 0.02 * torch.randn((W, G1_NU), device=dev)
    v_init = 0.05 * torch.randn((W, G1_NV), device=dev)
    ws_init = torch.zeros((W, G1_NV), device=dev)
    fr = torch.full((W,), 0.8, device=dev)
    cm = torch.zeros((W, 3), device=dev)
    eb = torch.zeros((W, G1_NU), device=dev)
    actions_seq = [0.05 * torch.randn((W, G1_NU), device=dev) for _ in range(H)]
    pa_init = torch.zeros((W, G1_NU), device=dev)
    hist_init = torch.zeros((W, BM_HIST_LEN, BM_PROPRIO_DIM), device=dev)
    done_zero = torch.zeros((W,), device=dev)
    is_fresh = torch.zeros((W,), dtype=torch.uint8, device=dev)

    ref_xp, ref_xq, ref_cv = eng.kin_fwd(q_init, torch.zeros_like(v_init))
    lids = list(BM_LINK_IDS)
    ref_bp = ref_xp[:, lids, :].contiguous()
    ref_bq = ref_xq[:, lids, :].contiguous()
    ref_bl = ref_cv[:, lids, 3:].contiguous()
    ref_ba = ref_cv[:, lids, :3].contiguous()

    def run_rollout(q0, v0, act_list, probe_buf):
        q, v, ws, pa, hist = q0, v0, ws_init, pa_init, hist_init
        total_loss = torch.zeros((), device=dev)
        for t in range(H):
            a = eng.clip_rows_to_median(act_list[t], kappa=3.0, probe=probe_buf)
            ctrl = eng.ctrl_of(a, q_init[:, 7:])
            q, v, ws, xp, xq, cv = eng.step_kin_diff(q, v, ws, ctrl, fr, cm, slot=t)
            rew, tp, _term, prop, anc, rerr = eng.bm_obs_rew_diff(
                q, v, xp, xq, cv, a, pa, eb,
                q_init, q_init, q_init[:, 7:],
                ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
            )
            hist = eng.hist_update_diff(hist, prop, hist_init, done_zero, enable_noise=False)
            total_loss = total_loss - (rew.mean() + tp.mean()) + 1e-4 * (anc.pow(2).mean() + rerr.pow(2).mean() + hist[:, -1].pow(2).mean())
            pa = a
        return total_loss

    # 1. Eager reference
    q_e = q_init.clone().requires_grad_(True)
    v_e = v_init.clone().requires_grad_(True)
    a_e = [a.clone().requires_grad_(True) for a in actions_seq]
    probe_e = torch.zeros((2,), device=dev)
    loss_e = run_rollout(q_e, v_e, a_e, probe_e)
    loss_e.backward()
    torch.cuda.synchronize()

    # 2. CUDA Graph capture & replay on a non-default stream (PyTorch requirement!)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        q_g = q_init.clone().requires_grad_(True)
        v_g = v_init.clone().requires_grad_(True)
        a_g = [a.clone().requires_grad_(True) for a in actions_seq]
        probe_g = torch.zeros((2,), device=dev)

        # Warmup 2 eager iterations on capture stream so caching allocator is primed
        for _ in range(2):
            q_g.grad = None
            v_g.grad = None
            for ai in a_g:
                ai.grad = None
            probe_g.zero_()
            loss_w = run_rollout(q_g, v_g, a_g, probe_g)
            loss_w.backward()
            del loss_w

        # Capture!
        g = torch.cuda.CUDAGraph()
        q_g.grad = None
        v_g.grad = None
        for ai in a_g:
            ai.grad = None
        probe_g.zero_()
        with torch.cuda.graph(g):
            probe_g.zero_()
            loss_g = run_rollout(q_g, v_g, a_g, probe_g)
            loss_g.backward()

    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize()

    # Replay & verify parity!
    g.replay()
    torch.cuda.synchronize()

    loss_diff = abs(loss_g.item() - loss_e.item())
    gq_diff = (q_g.grad - q_e.grad).abs().max().item()
    gv_diff = (v_g.grad - v_e.grad).abs().max().item()
    ga_diff = max((ag.grad - ae.grad).abs().max().item() for ag, ae in zip(a_g, a_e))
    pr_diff = (probe_g - probe_e).abs().max().item()
    print(f"  CUDA Graph vs Eager (H={H}, W={W}):")
    print(f"    loss_diff={loss_diff:.2e}  gq_diff={gq_diff:.2e}  gv_diff={gv_diff:.2e}  ga_diff={ga_diff:.2e}  probe_diff={pr_diff:.2e}")
    assert loss_diff < 1e-6 and gq_diff < 1e-6 and gv_diff < 1e-6 and ga_diff < 1e-6 and pr_diff < 1e-6

    # 3. Latency benchmarks at W = 4096 (CUDA events)
    def bench(fn, iters=50, warmup=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters  # microseconds

    ctrl_b = eng.ctrl_of(actions_seq[0], q_init[:, 7:]).detach()
    us_step_notape = bench(lambda: eng.step_kin_notape(q_init, v_init, ws_init, ctrl_b, fr, cm))
    us_bm_fwd = bench(lambda: eng.bm_obs_rew_notape(
        q_init, v_init, ref_xp, ref_xq, ref_cv, actions_seq[0], pa_init, eb,
        q_init, q_init, q_init[:, 7:], ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
    ))

    # Benchmark bm_obs_rew_diff fwd+bwd at W=4096
    qb_ = q_init.clone().requires_grad_(True)
    vb_ = v_init.clone().requires_grad_(True)
    xpb_ = ref_xp.clone().requires_grad_(True)
    xqb_ = ref_xq.clone().requires_grad_(True)
    cvb_ = ref_cv.clone().requires_grad_(True)
    ab_ = actions_seq[0].clone().requires_grad_(True)
    pab_ = pa_init.clone().requires_grad_(True)
    def _bm_fb():
        for t in (qb_, vb_, xpb_, xqb_, cvb_, ab_, pab_):
            t.grad = None
        o = eng.bm_obs_rew_diff(
            qb_, vb_, xpb_, xqb_, cvb_, ab_, pab_, eb,
            q_init, q_init, q_init[:, 7:], ref_bp, ref_bq, ref_bl, ref_ba, is_fresh,
        )
        (o[0].sum() + o[1].sum() + o[3].sum() + o[4].sum() + o[5].sum()).backward()
    us_bm_fb = bench(_bm_fb)

    g_4k = torch.randn((4096, 29), device=dev)
    g_256k = torch.randn((262144, 29), device=dev)
    probe_b = torch.zeros((2,), device=dev)
    us_mclip_4k = bench(lambda: eng.median_clip_inplace(g_4k, kappa=3.0, stats_out=probe_b))
    us_mclip_256k = bench(lambda: eng.median_clip_inplace(g_256k, kappa=3.0, stats_out=probe_b))

    # Full CUDA Graph H=4 fwd+bwd replay -> per-step latency!
    us_graph_h4 = bench(lambda: g.replay(), iters=50, warmup=10)
    us_graph_per_step = us_graph_h4 / H

    print(f"  Benchmarks (W=4096 on {torch.cuda.get_device_name(0)}):")
    print(f"    step_kin_notape (4 substeps + kin):       {us_step_notape:7.1f} us/step")
    print(f"    bm_obs_rew_fwd  (14-body + obs + rew):    {us_bm_fwd:7.1f} us/step")
    print(f"    bm_obs_rew fwd+bwd (analytical VJP):      {us_bm_fb:7.1f} us/step")
    print(f"    median_clip_inplace (N=4096,   D=29):     {us_mclip_4k:7.1f} us")
    print(f"    median_clip_inplace (N=262144, D=29):     {us_mclip_256k:7.1f} us")
    print(f"    CUDA Graph FULL fwd+bwd (H={H}, W=4096):   {us_graph_h4:7.1f} us total ({us_graph_per_step:6.1f} us/step)")


def test_09_fast_ops_and_fused_step_kin_bm():
    print("\n=== Test 9: Fast Ops (step_kin_bm_indexed, hist_bf16, action_to_ctrl, td_lambda, FlatAdam, ScatterDB) ===")
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    W = 128
    F_frames = 256
    eng = G1TaskEngine(W, max_horizon=4, substeps=4, dt=0.005, max_iterations=10, device=dev)
    eng.warmup()

    # 1. Fused step_kin_bm_indexed_diff vs step_kin_diff + bm_obs_rew_indexed_diff
    ref_qpos = torch.zeros((F_frames, G1_NQ), device=dev)
    ref_qpos[:, 2] = 0.78
    ref_qpos[:, 6] = 1.0
    ref_qpos[:, 7:] = eng.q0[None, :] + 0.08 * torch.randn((F_frames, G1_NU), device=dev)
    ref_bp = torch.randn((F_frames, BM_NUM_BODIES, 3), device=dev) * 0.3
    ref_bq = torch.randn((F_frames, BM_NUM_BODIES, 4), device=dev)
    ref_bq /= ref_bq.norm(dim=-1, keepdim=True)
    ref_bl = torch.randn((F_frames, BM_NUM_BODIES, 3), device=dev) * 0.2
    ref_ba = torch.randn((F_frames, BM_NUM_BODIES, 3), device=dev) * 0.2
    f_cur = torch.randint(1, F_frames - 1, (W,), dtype=torch.int32, device=dev)
    f_prev = f_cur - 1

    q0 = ref_qpos[f_cur.long()].clone()
    q0[:, 2] += 0.03 * torch.randn((W,), device=dev)
    v0 = 0.2 * torch.randn((W, G1_NV), device=dev)
    ws0 = torch.zeros((W, G1_NV), device=dev)
    u0 = (eng.q0[None, :] + 0.15 * torch.randn((W, G1_NU), device=dev)).clamp(eng.ctrl_lo, eng.ctrl_hi)
    a0 = 0.2 * torch.randn((W, G1_NU), device=dev)
    pa0 = 0.2 * torch.randn((W, G1_NU), device=dev)
    fr = torch.ones((W,), device=dev)
    cm = 0.01 * torch.randn((W, 3), device=dev)
    eb = 0.01 * torch.randn((W, G1_NU), device=dev)
    fresh = (torch.rand((W,), device=dev) < 0.25).to(torch.uint8)

    qr, vr, ur, ar, par = [t.clone().requires_grad_(True) for t in (q0, v0, u0, a0, pa0)]
    tsum_r = torch.zeros((9,), device=dev)
    q2r, v2r, _, xpr, xqr, cvr = eng.step_kin_diff(qr, vr, ws0, ur, fr, cm, slot=0)
    rr, termr, propr, ancr, rerrr = eng.bm_obs_rew_indexed_diff(
        q2r, v2r, xpr, xqr, cvr, ar, par, eb,
        ref_qpos, ref_bp, ref_bq, ref_bl, ref_ba,
        f_cur, f_prev, fresh, terms_sum_out=tsum_r, with_term_penalty=True,
    )

    qf, vf, uf, af, paf = [t.clone().requires_grad_(True) for t in (q0, v0, u0, a0, pa0)]
    tsum_f = torch.zeros((9,), device=dev)
    q2f, v2f, _, rf, termf, propf, ancf, rerrf = eng.step_kin_bm_indexed_diff(
        qf, vf, ws0, uf, af, paf, fr, cm, eb,
        ref_qpos, ref_bp, ref_bq, ref_bl, ref_ba,
        f_cur, f_prev, fresh, terms_sum_out=tsum_f, slot=1, with_term_penalty=True,
    )

    fwd_d = max((a - b).abs().max().item() for a, b in [
        (q2f, q2r), (v2f, v2r), (rf, rr), (termf, termr), (propf, propr), (ancf, ancr), (rerrf, rerrr), (tsum_f, tsum_r)
    ])
    gq2, gv2, gr, gp, ga, gre = [torch.randn_like(t) for t in (q2r, v2r, rr, propr, ancr, rerrr)]
    ((q2r * gq2).sum() + (v2r * gv2).sum() + (rr * gr).sum() + (propr * gp).sum() + (ancr * ga).sum() + (rerrr * gre).sum()).backward()
    ((q2f * gq2).sum() + (v2f * gv2).sum() + (rf * gr).sum() + (propf * gp).sum() + (ancf * ga).sum() + (rerrf * gre).sum()).backward()
    bwd_rel = max(_rel_err(a.grad, b.grad) for a, b in [(qf, qr), (vf, vr), (uf, ur), (af, ar), (paf, par)])
    print(f"  step_kin_bm_indexed_diff: max_fwd_abs={fwd_d:.2e}  max_vjp_rel={bwd_rel:.2e}  OK")
    assert fwd_d < 1e-5 and bwd_rel < 2e-5

    # 2. hist_update_bf16_diff (vectorized contiguous stream)
    h_in_f = torch.randn((W, BM_HIST_LEN, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev, requires_grad=True)
    h_in_r = h_in_f.detach().float().requires_grad_(True)
    p_f = torch.randn((W, BM_PROPRIO_DIM), device=dev, requires_grad=True)
    p_r = p_f.detach().clone().requires_grad_(True)
    pn = 0.05 * torch.randn((W, BM_PROPRIO_DIM), device=dev)
    rst_h = torch.randn((W, BM_HIST_LEN, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
    done_b = (torch.rand((W,), device=dev) < 0.25).to(torch.uint8)
    ho_f = eng.hist_update_bf16_diff(h_in_f, p_f, pn, rst_h, done_b)
    ho_r = torch.where(done_b.bool().view(W, 1, 1), rst_h.float(), torch.cat([h_in_r[:, 1:, :], (p_r + pn).unsqueeze(1)], dim=1))
    gho = torch.randn_like(ho_f)
    ho_f.backward(gho)
    ho_r.backward(gho.float())
    assert _rel_err(ho_f.float(), ho_r) < 5e-3
    assert (h_in_f.grad.float() - h_in_r.grad).abs().max().item() == 0.0
    assert (p_f.grad - p_r.grad).abs().max().item() < 1e-6
    print(f"  hist_update_bf16_diff: fwd_rel={_rel_err(ho_f.float(), ho_r):.2e}  bwd_exact  OK")

    # 3. action_to_ctrl_diff (t>0 & t=0 grad_seed + median clip + probe)
    ref_last = torch.full((F_frames,), F_frames - 1, dtype=torch.int32, device=dev)
    api_bf = (0.4 * torch.randn((W, G1_NU), device=dev)).to(torch.bfloat16)
    an = 0.05 * torch.randn((W, G1_NU), device=dev)
    api_f = api_bf.clone().requires_grad_(True)
    api_r = api_bf.float().clone().requires_grad_(True)
    d_r = torch.zeros((W, G1_NU), device=dev, requires_grad=True)
    probe_f = torch.zeros((2,), device=dev)
    probe_r = torch.zeros((2,), device=dev, requires_grad=True)
    api_buf = torch.empty((W, G1_NU), device=dev)
    d_grad_f = torch.zeros((W, G1_NU), device=dev)
    g_work = torch.empty((W, G1_NU), device=dev)
    seed_t = torch.zeros((1,), device=dev, requires_grad=True)
    ae_f, ct_f, _ = eng.action_to_ctrl_diff(api_f, an, None, f_cur, ref_last, ref_qpos, api_buf, d_grad_f, g_work, probe_f, kappa=3.0, grad_seed=seed_t)
    ae_r = eng.clip_rows_to_median(api_r + an, kappa=3.0, probe=probe_r, avg_even=True) + d_r
    ct_r, _ = eng.ctrl_of_indexed_diff(ae_r, f_cur, ref_last, ref_qpos)
    gae, gct = torch.randn_like(ae_r), torch.randn_like(ct_r)
    gct[:6] *= 40.0
    (ae_f * gae + ct_f * gct).sum().backward()
    (ae_r * gae + ct_r * gct).sum().backward()
    assert (d_grad_f - d_r.grad).abs().max().item() < 1e-5
    assert _rel_err(api_f.grad.float(), api_r.grad) < 5e-3
    assert (probe_f - probe_r.grad).abs().max().item() < 1e-5
    print(f"  action_to_ctrl_diff: delta_grad_err={(d_grad_f - d_r.grad).abs().max().item():.2e}  probe_err={(probe_f - probe_r.grad).abs().max().item():.2e}  OK")

    # 4. td_lambda_scan
    H_s = 64
    r_s = torch.randn((H_s, W), device=dev)
    v2_s = torch.randn((H_s, W), device=dev)
    term_s = (torch.rand((H_s, W), device=dev) < 0.05).to(torch.uint8)
    done_s = (term_s.bool() | (torch.rand((H_s, W), device=dev) < 0.05)).to(torch.uint8)
    out_td = torch.empty((H_s, W), device=dev)
    eng.td_lambda_scan(r_s, term_s, done_s, v2_s, 0.99, 0.95, out_td)
    ref_td = torch.empty((H_s, W), device=dev)
    g_next = v2_s[-1]
    for t in range(H_s - 1, -1, -1):
        live = (~term_s[t].bool()).float()
        cont = (~done_s[t].bool()).float()
        boot = live * (v2_s[t] * (1.0 - cont * 0.95) + g_next * (cont * 0.95))
        g_next = r_s[t] + 0.99 * boot
        ref_td[t] = g_next
    td_err = (out_td - ref_td).abs().max().item()
    assert td_err < 1e-5
    print(f"  td_lambda_scan (H={H_s}, W={W}): max_abs={td_err:.2e}  OK")

    # 5. Vectorized flat_adam_step (float4 + uint2 + clear_grad=False) + scatter_db
    N_p = 4096
    w_f = torch.randn((N_p,), device=dev)
    w_r = w_f.clone().requires_grad_(True)
    m_f = torch.zeros_like(w_f)
    v_f = torch.zeros_like(w_f)
    w_bf = w_f.to(torch.bfloat16)
    g_bf = (0.3 * torch.randn((N_p,), device=dev)).to(torch.bfloat16)
    st_buf = torch.zeros((8,), dtype=torch.int32, device=dev)
    lr_d = torch.tensor([6e-4], device=dev)
    eng.flat_adam_step(w_f, m_f, v_f, g_bf, w_bf, lr_d, st_buf, max_norm=1.0, elem_clip=0.1, beta1=0.9, beta2=0.95, clear_grad=False)
    opt = torch.optim.Adam([w_r], lr=6e-4, betas=(0.9, 0.95), eps=1e-8)
    w_r.grad = g_bf.float().clone()
    tn = w_r.grad.norm()
    w_r.grad.mul_(min(1.0, 1.0 / (tn.item() + 1e-6))).clamp_(-0.1, 0.1)
    opt.step()
    adam_err = (w_f - w_r.detach()).abs().max().item()
    assert adam_err < 1e-6 and (w_bf - w_f.to(torch.bfloat16)).abs().max().item() == 0.0
    # Verify scatter_db_f32_to_bf16_and_zero
    db_f32 = torch.randn((64,), device=dev)
    db_ref = db_f32.to(torch.bfloat16).clone()
    dst_idx = torch.arange(100, 164, dtype=torch.int32, device=dev)
    eng.scatter_db_f32_to_bf16_and_zero(dst_idx, db_f32, g_bf)
    assert (g_bf[100:164] - db_ref).abs().max().item() == 0.0 and db_f32.abs().max().item() == 0.0
    print(f"  flat_adam_step (float4/uint2) + scatter_db: max_abs={adam_err:.2e}  OK")


if __name__ == "__main__":
    test_01_build_both_arches()
    test_02_bm_obs_rew_forward_and_vjp_random()
    test_03_bm_obs_rew_real_lafan1()
    test_04_end_to_end_step_kin_bm_fd()
    test_05_ctrl_of()
    test_06_median_clip_rows()
    test_07_post_step_reset_and_hist_diff()
    test_08_cuda_graph_and_benchmark()
    test_09_fast_ops_and_fused_step_kin_bm()
    print("\nALL TASK OPS TESTS PASSED!")
