#!/usr/bin/env python3
"""FlashMimic-Standard Whole-Body Tracking Validator for MimicDuo v3.1+ ONNX Policies.

Implements 100% of FlashMimic official evaluation standards (exact formulas from
`gmt_metrics.py`, `deploy/sim2sim_mujoco.py`, and `deploy/analyze_real_g1_log.py`):

  Tier 1 — 14-Body GMT Benchmark Metrics (float64, SuperMimic unified criterion):
    - SR_Uni (%): pelvis |dz| <= 0.25 m AND |dR22| <= 0.8
    - MPJPE-L (mm): pelvis-local 14-body mean position error
    - MPJPE-G (mm): world-frame 14-body mean position error
    - FM-MPJPE (mm), FM-RMSE (mm), PCK@50 (%): 13 non-torso bodies
    - BodyOri (deg), RootOri (deg): rotation-matrix geodesic angle
    - RootDrift mean / max / last (mm), RootDz (mm)
    - WristPos (mm), AnklePos (mm): end-effector precision
    - E_vel (mm/frame), E_acc (mm/frame^2): 14-body kinematics smoothness

  Tier 2 — Zero-Trust CPU MuJoCo Deployment Gates (Gates 3 & 4):
    - Gate 3a (Nominal dt=0.005x4 + RealG1 HW Twin mu=0.50, 15ms, 88Nm, parallel-kd):
        qRMSE (rad/deg), dqRMSE (rad/s), IMU roll/pitch RMSE (deg),
        peak & P99 torque utilization (% of G1 88 Nm HW limits), joint limit margin (rad)
    - Gate 3b (Yaw Alignment Invariance +73 deg, zero mocap)
    - Gate 3c (3-Dir Instantaneous Impulse Push Recovery: +X, -X, +Y @ 0.50 m/s, t=2.0s):
        impulse (N*s), recovered, t_recover_s, peak_rp_err_deg, peak_gyro_rad_s
    - Gate 4a (Single-Thread CPU ONNX Latency: mean/P95/P99/max ms, budget headroom vs 20ms)
    - Gate 4b (Hann-Windowed FFT PSD Smoothness Audit: <5Hz, 5-10Hz, >10Hz energy %
        for joint acceleration ddq, action acceleration d2a, and motor torque tau_est)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEPLOY_ROOT = Path(os.environ.get("MIMICDUO_DEPLOY_DIR", str(ROOT / "deploy_general_v31")))
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from deploy_v31 import (
    MimicDuoV31Bundle,
    MimicDuoV31ObsBuilder,
    MimicDuoV31OnnxPolicy,
    decode_action_v31,
)
from deploy_v31.runtime import quat_mul_wxyz, quat_wxyz_to_mat

DEFAULT_SCENE = ROOT / "assets" / "scene_g1_mode_b.xml"
DEFAULT_MOTIONS_DIR = DEPLOY_ROOT / "policies" / "v31_shared" / "motions"

BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
PELVIS, TORSO = 0, 7
FM_BODIES = [i for i in range(14) if i != TORSO]
WRISTS, ANKLES = [10, 13], [3, 6]
PCK_M = 0.05
UNIFIED_HEIGHT_M, UNIFIED_TILT = 0.25, 0.8

G1_HW_TORQUE_LIMIT_SDK = np.asarray(
    [
        88.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        88.0, 139.0, 88.0, 139.0, 50.0, 50.0,
        88.0, 50.0, 50.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
        25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0,
    ],
    dtype=np.float64,
)
JOINT_LIMIT_LOW_SDK = np.asarray(
    [
        -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
        -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
        -2.618, -0.52, -0.52,
        -3.0892, -1.5882, -2.618, -1.0472, -1.97222, -1.61443, -1.61443,
        -3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.61443, -1.61443,
    ],
    dtype=np.float64,
)
JOINT_LIMIT_HIGH_SDK = np.asarray(
    [
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
        2.618, 0.52, 0.52,
        2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443,
        2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443,
    ],
    dtype=np.float64,
)


class _SimState:
    __slots__ = ("pelvis_quat", "gyro", "joint_pos", "joint_vel", "torso_gyro", "torso_quat_override")

    def __init__(self, pelvis_quat, gyro, joint_pos, joint_vel):
        self.pelvis_quat = np.asarray(pelvis_quat, dtype=np.float64)
        self.gyro = np.asarray(gyro, dtype=np.float64)
        self.joint_pos = np.asarray(joint_pos, dtype=np.float64)
        self.joint_vel = np.asarray(joint_vel, dtype=np.float64)
        self.torso_gyro = None
        self.torso_quat_override = None

    def validate(self) -> None:
        pass


def quat_to_rpy_xyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Batch or single quaternion [..., 4] (w,x,y,z) -> ZYX Euler [..., 3] (roll,pitch,yaw)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.stack([roll, pitch, yaw], axis=-1)


def geodesic_rad(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact rotation-matrix geodesic angle in radians (matches gmt_metrics.py)."""
    m = np.matmul(np.swapaxes(a, -1, -2), b)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    vee = np.stack(
        [m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]],
        axis=-1,
    )
    return np.arctan2(np.linalg.norm(vee, axis=-1), trace - 1.0)


def compute_psd_bands(signal: np.ndarray, fs_hz: float = 50.0) -> dict[str, float]:
    """Exact Hann-windowed one-sided FFT PSD band fractions (<5, 5-10, >10 Hz) from analyze_real_g1_log.py."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = arr.shape[0]
    if n < 8:
        return {"lt5_pct": 0.0, "b5_10_pct": 0.0, "gt10_pct": 0.0, "total_power": 0.0}
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    win = np.hanning(n)[:, None]
    win_norm = float(np.sum(win[:, 0] ** 2))
    spec = np.fft.rfft(centered * win, axis=0)
    psd = (np.abs(spec) ** 2) / (fs_hz * win_norm)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    p_freq = np.sum(psd, axis=1) * df
    total = float(np.sum(p_freq))
    if total <= 1e-18:
        return {"lt5_pct": 0.0, "b5_10_pct": 0.0, "gt10_pct": 0.0, "total_power": 0.0}
    lt5 = float(np.sum(p_freq[freqs < 5.0])) / total * 100.0
    b5_10 = float(np.sum(p_freq[(freqs >= 5.0) & (freqs <= 10.0)])) / total * 100.0
    gt10 = float(np.sum(p_freq[freqs > 10.0])) / total * 100.0
    return {
        "lt5_pct": round(lt5, 2),
        "b5_10_pct": round(b5_10, 2),
        "gt10_pct": round(gt10, 2),
        "total_power": round(total, 4),
    }


def compute_push_recovery(
    t: np.ndarray,
    imu_rpy: np.ndarray,
    imu_gyro: np.ndarray,
    ref_rpy: np.ndarray,
    push_time_s: float,
    tilt_thresh_deg: float = 10.0,
    gyro_thresh_rad_s: float = 1.2,
    hold_duration_s: float = 0.20,
) -> dict[str, Any]:
    """Exact push recovery metric from FlashMimic deploy/analyze_real_g1_log.py."""
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    hold_steps = max(1, int(round(hold_duration_s / dt)))
    rp_err_deg = np.degrees(np.linalg.norm(imu_rpy[:, :2] - ref_rpy[:, :2], axis=-1))
    gyro_norm = np.linalg.norm(imu_gyro, axis=-1)
    start_idx = int(np.searchsorted(t, push_time_s))
    if start_idx >= len(t):
        return {"recovered": False, "t_recover_s": None, "peak_rp_err_deg": 0.0, "peak_gyro_rad_s": 0.0}
    peak_end = min(len(t), start_idx + int(round(2.0 / dt)))
    peak_rp = float(rp_err_deg[start_idx:peak_end].max())
    peak_gyro = float(gyro_norm[start_idx:peak_end].max())
    search_start = min(len(t) - 1, start_idx + max(3, int(np.argmax(rp_err_deg[start_idx:peak_end]))))
    settled = (rp_err_deg <= tilt_thresh_deg) & (gyro_norm <= gyro_thresh_rad_s)
    t_rec = None
    for idx in range(search_start, len(t) - hold_steps + 1):
        if bool(np.all(settled[idx : idx + hold_steps])):
            t_rec = float(t[idx] - t[start_idx])
            break
    return {
        "recovered": t_rec is not None,
        "t_recover_s": round(t_rec, 3) if t_rec is not None else None,
        "peak_rp_err_deg": round(peak_rp, 2),
        "peak_gyro_rad_s": round(peak_gyro, 3),
    }


def _run_clip(cfg: dict[str, Any]) -> dict[str, Any]:
    policy_dir = Path(cfg["policy_dir"])
    motion_path = Path(cfg["motion_path"])
    scene_xml = str(cfg["scene_xml"])
    hw_twin = bool(cfg.get("hw_twin", False))
    yaw_deg = float(cfg.get("yaw_offset_deg", 0.0))
    push_step = cfg.get("push_step", None)
    push_dv = cfg.get("push_dv", None)

    bundle = MimicDuoV31Bundle.load(policy_dir, motion=motion_path)
    motion = bundle.reference
    T = motion.num_frames
    policy = MimicDuoV31OnnxPolicy(bundle, threads=1)

    model = mujoco.MjModel.from_xml_path(scene_xml)
    if hw_twin:
        dt, substeps = 0.002, 10  # 500 Hz matching flashmimic_dds_sim2sim
        delay_ms = 15.0
        floor_mu = 0.50
    else:
        dt, substeps = 0.005, 4   # 200 Hz matching flashmimic-sim2sim Gate 3a
        delay_ms = 0.0
        floor_mu = 0.80
    model.opt.timestep = dt
    model.dof_armature[6] = 0.01017752
    model.dof_armature[12] = 0.01017752

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id >= 0:
        model.geom_friction[floor_id, 0] = floor_mu

    kp = np.asarray(bundle.kp, dtype=np.float64).copy()
    kd = np.asarray(bundle.kd, dtype=np.float64).copy()
    if hw_twin:
        # Real G1 parallel 2-DoF ankle/waist damping mismatch (roll*0.55, pitch*1.75)
        for j_roll in (5, 11, 13):
            kd[j_roll] *= 0.55
        for j_pitch in (4, 10, 14):
            kd[j_pitch] *= 1.75

    fmax = np.asarray(bundle.manifest["fmax_sdk"], dtype=np.float64).copy()
    fmax[0] = min(fmax[0], 88.0)
    fmax[6] = min(fmax[6], 88.0)
    for i in range(29):
        model.actuator_gainprm[i, 0] = kp[i]
        model.actuator_biasprm[i, 1] = -kp[i]
        model.actuator_biasprm[i, 2] = -kd[i]
        model.actuator_forcerange[i, 0] = -fmax[i]
        model.actuator_forcerange[i, 1] = fmax[i]

    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in BODY_NAMES]
    assert all(b >= 0 for b in body_ids), f"Missing body ids: {body_ids}"

    # Precompute rotated reference 14-body world pos & rot mats (exact GMT reference)
    yaw_rad = math.radians(yaw_deg)
    c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
    Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    q_yaw = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)

    ref_data = mujoco.MjData(model)
    ref_p = np.zeros((T, 14, 3), dtype=np.float64)
    ref_R = np.zeros((T, 14, 3, 3), dtype=np.float64)
    ref_rpy = np.zeros((T, 3), dtype=np.float64)
    for fi in range(T):
        rp = Rz @ motion.root_pos[fi].astype(np.float64)
        rq = quat_mul_wxyz(q_yaw, motion.pelvis_quat[fi].astype(np.float64))
        ref_data.qpos[0:3] = rp
        ref_data.qpos[3:7] = rq
        ref_data.qpos[7:36] = motion.q_ref[fi]
        mujoco.mj_kinematics(model, ref_data)
        ref_p[fi] = ref_data.xpos[body_ids]
        ref_R[fi] = ref_data.xmat[body_ids].reshape(14, 3, 3)
        ref_rpy[fi] = quat_to_rpy_xyz(rq)

    data = mujoco.MjData(model)
    data.qpos[0:3] = Rz @ motion.root_pos[0].astype(np.float64)
    data.qpos[3:7] = quat_mul_wxyz(q_yaw, motion.pelvis_quat[0].astype(np.float64))
    data.qpos[7:36] = motion.q_ref[0]
    data.qvel[0:3] = Rz @ motion.root_lin_vel_world[0].astype(np.float64)
    data.qvel[3:6] = motion.w_pelvis_local_ref[0]
    data.qvel[6:35] = motion.qd_ref[0]
    mujoco.mj_forward(model, data)

    obs_builder = MimicDuoV31ObsBuilder(bundle)
    obs_builder.reset()
    st0 = _SimState(data.qpos[3:7], data.qvel[3:6], data.qpos[7:36], data.qvel[6:35])
    obs_builder.align_heading(st0, 0)
    last_action = np.zeros(29, dtype=np.float32)

    delay_substeps = max(0, int(round(delay_ms / (dt * 1000.0))))
    ctrl_ring = [data.qpos[7:36].copy() for _ in range(delay_substeps + 1)]

    # Float64 GMT accumulators (exact match to gmt_metrics.py)
    sim_p_hist = np.zeros((T, 14, 3), dtype=np.float64)
    sim_R_hist = np.zeros((T, 14, 3, 3), dtype=np.float64)
    sim_p_hist[0] = data.xpos[body_ids]
    sim_R_hist[0] = data.xmat[body_ids].reshape(14, 3, 3)

    q_hist = np.zeros((T, 29), dtype=np.float64)
    dq_hist = np.zeros((T, 29), dtype=np.float64)
    qref_hist = np.zeros((T, 29), dtype=np.float64)
    dqref_hist = np.zeros((T, 29), dtype=np.float64)
    tau_hist = np.zeros((T, 29), dtype=np.float64)
    act_hist = np.zeros((T, 29), dtype=np.float64)
    rpy_hist = np.zeros((T, 3), dtype=np.float64)
    gyro_hist = np.zeros((T, 3), dtype=np.float64)
    t_hist = np.arange(T, dtype=np.float64) * 0.02

    total_mass = float(np.sum(model.body_mass))
    push_impulse_ns = None
    failed_uni = False
    fail_frame = -1
    completed_steps = 0

    for f in range(T - 1):
        if push_step is not None and push_dv is not None and f == int(push_step):
            dv = np.asarray(push_dv, dtype=np.float64)
            data.qvel[0:3] += dv
            push_impulse_ns = round(float(total_mass * np.linalg.norm(dv)), 2)

        st = _SimState(data.qpos[3:7], data.qvel[3:6], data.qpos[7:36], data.qvel[6:35])
        obs = obs_builder.build(st, f, last_action)
        raw_act = policy(obs)
        a_nm, target, _ = decode_action_v31(bundle, raw_act, f)
        last_action = a_nm

        q_hist[f] = data.qpos[7:36]
        dq_hist[f] = data.qvel[6:35]
        qref_hist[f] = motion.q_ref[f]
        dqref_hist[f] = motion.qd_ref[f]
        act_hist[f] = a_nm
        rpy_hist[f] = quat_to_rpy_xyz(data.qpos[3:7])
        gyro_hist[f] = data.qvel[3:6]

        peak_step_tau = np.zeros(29, dtype=np.float64)
        for _ in range(substeps):
            ctrl_ring.append(target.copy())
            data.ctrl[:29] = ctrl_ring.pop(0)
            mujoco.mj_step(model, data)
            peak_step_tau = np.maximum(peak_step_tau, np.abs(data.actuator_force[:29]))
        tau_hist[f] = data.actuator_force[:29]

        fn = f + 1
        sim_p_hist[fn] = data.xpos[body_ids]
        sim_R_hist[fn] = data.xmat[body_ids].reshape(14, 3, 3)

        # Unified SuperMimic failure check
        dz = abs(float(ref_p[fn, PELVIS, 2] - sim_p_hist[fn, PELVIS, 2]))
        dR22 = abs(float(ref_R[fn, PELVIS, 2, 2] - sim_R_hist[fn, PELVIS, 2, 2]))
        if (dz > UNIFIED_HEIGHT_M or dR22 > UNIFIED_TILT) and not failed_uni:
            failed_uni = True
            fail_frame = fn
        completed_steps = fn

    # Fill final frame telemetry
    q_hist[-1] = data.qpos[7:36]
    dq_hist[-1] = data.qvel[6:35]
    qref_hist[-1] = motion.q_ref[-1]
    dqref_hist[-1] = motion.qd_ref[-1]
    act_hist[-1] = last_action
    rpy_hist[-1] = quat_to_rpy_xyz(data.qpos[3:7])
    gyro_hist[-1] = data.qvel[3:6]
    tau_hist[-1] = data.actuator_force[:29]

    # Exact GMT float64 metrics over frames k = 1..T-1
    sp = sim_p_hist[1:]     # [K, 14, 3]
    rp = ref_p[1:]          # [K, 14, 3]
    sR = sim_R_hist[1:]     # [K, 14, 3, 3]
    rR = ref_R[1:]          # [K, 14, 3, 3]

    # Pelvis-local positions (exact gmt_metrics.py: (p - p_pelvis) @ R_pelvis)
    sp_loc = np.matmul(sp - sp[:, PELVIS : PELVIS + 1, :], sR[:, PELVIS])
    rp_loc = np.matmul(rp - rp[:, PELVIS : PELVIS + 1, :], rR[:, PELVIS])

    d_loc = np.linalg.norm(sp_loc - rp_loc, axis=-1)   # [K, 14]
    d_glo = np.linalg.norm(sp - rp, axis=-1)           # [K, 14]
    d_fm = d_loc[:, FM_BODIES]                         # [K, 13]
    ori_rad = geodesic_rad(sR, rR)                     # [K, 14]

    root_drift = np.linalg.norm(sp[:, PELVIS, :2] - rp[:, PELVIS, :2], axis=-1)
    root_dz = np.abs(sp[:, PELVIS, 2] - rp[:, PELVIS, 2])

    vel_sim = np.diff(sim_p_hist, axis=0)              # [T-1, 14, 3]
    vel_ref = np.diff(ref_p, axis=0)
    evel = np.linalg.norm(vel_sim - vel_ref, axis=-1).mean(axis=-1)
    acc_sim = np.diff(vel_sim, axis=0)                 # [T-2, 14, 3]
    acc_ref = np.diff(vel_ref, axis=0)
    eacc = np.linalg.norm(acc_sim - acc_ref, axis=-1).mean(axis=-1)

    gmt = {
        "sr_uni": 0.0 if failed_uni else 100.0,
        "failed_unified": bool(failed_uni),
        "fail_frame": int(fail_frame),
        "mpjpe_l_mm": round(float(d_loc.mean() * 1000.0), 3),
        "mpjpe_g_mm": round(float(d_glo.mean() * 1000.0), 3),
        "fm_mpjpe_mm": round(float(d_fm.mean() * 1000.0), 3),
        "fm_rmse_mm": round(float(math.sqrt(float((d_fm ** 2).mean())) * 1000.0), 3),
        "pck50_pct": round(float((d_fm <= PCK_M).mean() * 100.0), 3),
        "bodyori_deg": round(float(np.degrees(ori_rad.mean())), 3),
        "root_ori_deg": round(float(np.degrees(ori_rad[:, PELVIS].mean())), 3),
        "root_drift_mean_mm": round(float(root_drift.mean() * 1000.0), 2),
        "root_drift_max_mm": round(float(root_drift.max() * 1000.0), 2),
        "root_drift_last_mm": round(float(root_drift[-1] * 1000.0), 2),
        "root_dz_mm": round(float(root_dz.mean() * 1000.0), 3),
        "wrist_pos_mm": round(float(d_loc[:, WRISTS].mean() * 1000.0), 3),
        "ankle_pos_mm": round(float(d_loc[:, ANKLES].mean() * 1000.0), 3),
        "evel_mm_per_frame": round(float(evel.mean() * 1000.0), 3),
        "eacc_mm_per_frame2": round(float(eacc.mean() * 1000.0), 3),
    }

    # Tier 2 Tracking, Safety Envelope & Hann FFT PSD (analyze_real_g1_log.py)
    q_err = q_hist - qref_hist
    dq_err = dq_hist - dqref_hist
    q_rmse_rad = float(np.sqrt(np.mean(q_err ** 2)))
    dq_rmse = float(np.sqrt(np.mean(dq_err ** 2)))
    roll_err_deg = np.degrees(rpy_hist[:, 0] - ref_rpy[:, 0])
    pitch_err_deg = np.degrees(rpy_hist[:, 1] - ref_rpy[:, 1])
    imu_rp_rmse_deg = float(np.sqrt(np.mean(0.5 * (roll_err_deg ** 2 + pitch_err_deg ** 2))))

    tau_pct_hw = 100.0 * np.abs(tau_hist) / G1_HW_TORQUE_LIMIT_SDK[None, :]
    peak_tau_hw_pct = float(np.max(tau_pct_hw))
    p99_tau_hw_pct = float(np.percentile(tau_pct_hw, 99))
    max_hp_nm = float(max(np.max(np.abs(tau_hist[:, 0])), np.max(np.abs(tau_hist[:, 6]))))

    lim_margin = np.minimum(q_hist - JOINT_LIMIT_LOW_SDK[None, :], JOINT_LIMIT_HIGH_SDK[None, :] - q_hist)
    min_lim_margin = float(np.min(lim_margin))
    lim_viol_frames = int(np.sum(np.any(lim_margin < 0.0, axis=1)))

    dt_ctrl = 0.02
    ddq = np.diff(dq_hist, n=1, axis=0) / dt_ctrl
    d2a = np.diff(act_hist, n=2, axis=0) / (dt_ctrl * dt_ctrl)
    psd_ddq = compute_psd_bands(ddq, 50.0)
    psd_d2a = compute_psd_bands(d2a, 50.0)
    psd_tau = compute_psd_bands(tau_hist, 50.0)

    out: dict[str, Any] = {
        "name": motion_path.stem.replace(".mdm2", ""),
        "hw_twin": hw_twin,
        "yaw_offset_deg": yaw_deg,
        "frames": T,
        "completed_steps": completed_steps,
        "gmt": gmt,
        "tracking": {
            "q_rmse_rad": round(q_rmse_rad, 5),
            "q_rmse_deg": round(math.degrees(q_rmse_rad), 3),
            "dq_rmse_rad_s": round(dq_rmse, 4),
            "imu_rp_rmse_deg": round(imu_rp_rmse_deg, 3),
        },
        "safety": {
            "peak_tau_hw88_pct": round(peak_tau_hw_pct, 2),
            "p99_tau_hw88_pct": round(p99_tau_hw_pct, 2),
            "max_hp_nm": round(max_hp_nm, 2),
            "min_joint_limit_margin_rad": round(min_lim_margin, 4),
            "limit_violation_frames": lim_viol_frames,
        },
        "psd": {
            "ddq": psd_ddq,
            "d2a": psd_d2a,
            "tau_est": psd_tau,
        },
    }
    if push_step is not None and push_dv is not None:
        out["push_impulse_ns"] = push_impulse_ns
        out["push_recovery"] = compute_push_recovery(
            t_hist, rpy_hist, gyro_hist, ref_rpy, push_time_s=float(push_step) * 0.02
        )
    return out


def benchmark_onnx_latency(policy_dir: Path, motion_path: Path, iters: int = 2000) -> dict[str, Any]:
    bundle = MimicDuoV31Bundle.load(policy_dir, motion=motion_path)
    policy = MimicDuoV31OnnxPolicy(bundle, threads=1)
    obs = np.zeros(int(bundle.manifest["obs_dim"]), dtype=np.float32)
    for _ in range(50):
        policy(obs)
    times = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        policy(obs)
        times[i] = (time.perf_counter() - t0) * 1000.0
    p99 = float(np.percentile(times, 99))
    return {
        "iters": iters,
        "mean_ms": round(float(np.mean(times)), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 4),
        "p99_ms": round(p99, 4),
        "max_ms": round(float(np.max(times)), 4),
        "budget_headroom_x": round(20.0 / max(p99, 1e-6), 2),
        "gate4_latency_pass": p99 < 20.0,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gmt_keys = [
        "sr_uni", "mpjpe_l_mm", "mpjpe_g_mm", "fm_mpjpe_mm", "fm_rmse_mm", "pck50_pct",
        "bodyori_deg", "root_ori_deg", "root_drift_mean_mm", "root_drift_max_mm",
        "wrist_pos_mm", "ankle_pos_mm", "evel_mm_per_frame", "eacc_mm_per_frame2",
    ]
    return {
        "n_clips": len(rows),
        "gmt": {k: round(float(np.mean([r["gmt"][k] for r in rows])), 3) for k in gmt_keys},
        "tracking": {
            "q_rmse_rad": round(float(np.mean([r["tracking"]["q_rmse_rad"] for r in rows])), 5),
            "q_rmse_deg": round(float(np.mean([r["tracking"]["q_rmse_deg"] for r in rows])), 3),
            "dq_rmse_rad_s": round(float(np.mean([r["tracking"]["dq_rmse_rad_s"] for r in rows])), 4),
            "imu_rp_rmse_deg": round(float(np.mean([r["tracking"]["imu_rp_rmse_deg"] for r in rows])), 3),
        },
        "safety": {
            "peak_tau_hw88_pct": round(float(np.max([r["safety"]["peak_tau_hw88_pct"] for r in rows])), 2),
            "p99_tau_hw88_pct": round(float(np.mean([r["safety"]["p99_tau_hw88_pct"] for r in rows])), 2),
            "max_hp_nm": round(float(np.max([r["safety"]["max_hp_nm"] for r in rows])), 2),
            "min_joint_limit_margin_rad": round(float(np.min([r["safety"]["min_joint_limit_margin_rad"] for r in rows])), 4),
            "total_limit_violation_frames": int(sum(r["safety"]["limit_violation_frames"] for r in rows)),
        },
        "psd": {
            ch: {
                "lt5_pct": round(float(np.mean([r["psd"][ch]["lt5_pct"] for r in rows])), 2),
                "b5_10_pct": round(float(np.mean([r["psd"][ch]["b5_10_pct"] for r in rows])), 2),
                "gt10_pct": round(float(np.mean([r["psd"][ch]["gt10_pct"] for r in rows])), 2),
                "total_power": round(float(np.mean([r["psd"][ch]["total_power"] for r in rows])), 2),
            }
            for ch in ("ddq", "d2a", "tau_est")
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--scene-xml", type=Path, default=DEFAULT_SCENE)
    ap.add_argument("--motions-dir", type=Path, default=DEFAULT_MOTIONS_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--latency-iters", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    motions = sorted(args.motions_dir.glob("*.mdm2.npz"))
    assert len(motions) > 0, f"No motions in {args.motions_dir}"
    push_motion = next((m for m in motions if "01_walk_turn_steady" in m.name), motions[0])

    jobs: list[tuple[str, dict[str, Any]]] = []
    # Gate 3a Nominal (8 clips)
    for m in motions:
        jobs.append(("nominal", {"policy_dir": str(args.policy_dir), "motion_path": str(m), "scene_xml": str(args.scene_xml), "hw_twin": False}))
    # Gate 3a Real-G1 HW Twin (mu=0.50, 15ms, 88Nm, parallel-kd) (8 clips)
    for m in motions:
        jobs.append(("hw_twin", {"policy_dir": str(args.policy_dir), "motion_path": str(m), "scene_xml": str(args.scene_xml), "hw_twin": True}))
    # Gate 3b Yaw +73 deg invariance (Nominal)
    jobs.append(("yaw73", {"policy_dir": str(args.policy_dir), "motion_path": str(push_motion), "scene_xml": str(args.scene_xml), "hw_twin": False, "yaw_offset_deg": 73.0}))
    # Gate 3c 3-dir push recovery (+X, -X, +Y @ 0.50 m/s, t=2.0s = step 100)
    for pname, dv in [("push_posX", (0.50, 0.0, 0.0)), ("push_negX", (-0.50, 0.0, 0.0)), ("push_posY", (0.0, 0.50, 0.0))]:
        jobs.append((pname, {"policy_dir": str(args.policy_dir), "motion_path": str(push_motion), "scene_xml": str(args.scene_xml), "hw_twin": False, "push_step": 100, "push_dv": dv}))

    results_by_tag: dict[str, list[dict[str, Any]]] = {}
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [(tag, ex.submit(_run_clip, cfg)) for tag, cfg in jobs]
        for tag, fut in futs:
            results_by_tag.setdefault(tag, []).append(fut.result())

    latency = benchmark_onnx_latency(args.policy_dir, push_motion, iters=args.latency_iters)

    nom_agg = _agg(results_by_tag["nominal"])
    hw_agg = _agg(results_by_tag["hw_twin"])
    yaw73 = results_by_tag["yaw73"][0]
    pushes = {k: results_by_tag[k][0] for k in ("push_posX", "push_negX", "push_posY")}

    summary = {
        "policy_dir": str(args.policy_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "nominal_summary": nom_agg,
        "hw_twin_summary": hw_agg,
        "gate3b_yaw73": yaw73,
        "gate3c_push3dir": pushes,
        "gate4a_latency": latency,
        "nominal_clips": results_by_tag["nominal"],
        "hw_twin_clips": results_by_tag["hw_twin"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")

    es = summary["elapsed_s"]
    print(f"=== FlashMimic Standard Eval: {args.policy_dir.name} ({es}s) ===")
    for tag, agg in [("Nominal (dt=5msx4, mu=0.8)", nom_agg), ("RealG1 HW Twin (15ms, mu=0.5, parKd)", hw_agg)]:
        g, tr, sf, p_d = agg["gmt"], agg["tracking"], agg["safety"], agg["psd"]
        print(
            f"[{tag}] SR_Uni={g['sr_uni']:.1f}% | MPJPE-L={g['mpjpe_l_mm']:.2f}mm MPJPE-G={g['mpjpe_g_mm']:.1f}mm "
            f"FM={g['fm_mpjpe_mm']:.2f}mm PCK50={g['pck50_pct']:.2f}% BodyOri={g['bodyori_deg']:.2f}deg "
            f"Drift={g['root_drift_mean_mm']:.1f}mm Wrist={g['wrist_pos_mm']:.2f}mm Ankle={g['ankle_pos_mm']:.2f}mm "
            f"Evel={g['evel_mm_per_frame']:.2f} Eacc={g['eacc_mm_per_frame2']:.2f}"
        )
        print(
            f"    Track: qRMSE={tr['q_rmse_rad']:.4f}rad ({tr['q_rmse_deg']:.2f}deg) dqRMSE={tr['dq_rmse_rad_s']:.3f} "
            f"IMU_rp={tr['imu_rp_rmse_deg']:.2f}deg | Safety: peakTau88={sf['peak_tau_hw88_pct']:.1f}% "
            f"p99Tau={sf['p99_tau_hw88_pct']:.1f}% maxHP={sf['max_hp_nm']:.1f}Nm limMarg={sf['min_joint_limit_margin_rad']:.3f}rad"
        )
        ddq_p, d2a_p, tau_p = p_d["ddq"], p_d["d2a"], p_d["tau_est"]
        print(
            f"    PSD >10Hz: ddq={ddq_p['gt10_pct']:.1f}% (P={ddq_p['total_power']:.0f}) "
            f"d2a={d2a_p['gt10_pct']:.1f}% (P={d2a_p['total_power']:.0f}) "
            f"tau={tau_p['gt10_pct']:.1f}% (P={tau_p['total_power']:.0f})"
        )
    yg, yt = yaw73["gmt"], yaw73["tracking"]
    print(
        f"[Gate3b Yaw+73deg] SR_Uni={yg['sr_uni']:.0f}% qRMSE={yt['q_rmse_rad']:.4f}rad "
        f"MPJPE-L={yg['mpjpe_l_mm']:.2f}mm PCK50={yg['pck50_pct']:.2f}%"
    )
    for k, pr in pushes.items():
        r = pr["push_recovery"]
        pg = pr["gmt"]
        imp = pr["push_impulse_ns"]
        print(
            f"[Gate3c {k}] SR_Uni={pg['sr_uni']:.0f}% imp={imp}N*s "
            f"rec={r['recovered']} t_rec={r['t_recover_s']}s peakRP={r['peak_rp_err_deg']}deg peakG={r['peak_gyro_rad_s']}"
        )
    print(
        f"[Gate4a Latency] mean={latency['mean_ms']:.3f}ms p95={latency['p95_ms']:.3f}ms "
        f"p99={latency['p99_ms']:.3f}ms max={latency['max_ms']:.3f}ms ({latency['budget_headroom_x']}x headroom)"
    )


if __name__ == "__main__":
    main()
