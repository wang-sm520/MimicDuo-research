#!/usr/bin/env python3
"""Multi-Direction MuJoCo Sim2Sim Stress Test Suite v2 (500 Hz, Real-G1 88 Nm Twin)
for MimicDuo v3.1+ universal whole-body tracking policies.

Suites (120 MuJoCo 500 Hz rollouts):
  S0_nominal      (8):  0ms, 0Nm, mu=1.0, + upright settle (precision, smoothness, wobble, settle)
  S1_realg1       (8):  12ms delay, 0.8Nm dry fric, mu=0.7, + upright settle
  S2_delay_ext   (16):  20ms undamped (0Nm) & 30ms + 0.5Nm (phase-margin stress!)
  S3_push_mod    (16):  +X/-X 0.55 m/s, +Y/-Y 0.45 m/s, ang 0.35 rad/s (4 motions x 4 dirs)
  S3b_push_hard  (16):  +X/-X 0.85 m/s, +Y/-Y 0.65 m/s, ang 0.55 rad/s (4 motions x 4 dirs)
  S4_friction    (16):  mu=0.35 slippery & mu=1.50 sticky (8 motions x 2)
  S5_pd_mass     (16):  soft+heavy (kp*0.85,kd*0.80,+2.5kg) & stiff (kp*1.15,kd*1.20,-0.5kg)
  S6_yaw_cold    (16):  yaw+73 cold FixStand start & yaw-115 aligned
  S8_combined     (8):  Real-G1 worst-case combo (14ms + 1.0Nm + mu=0.6 + kp*0.9 + kd*0.85 + 2.0kg + sensor noise)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
from dataclasses import dataclass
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
from deploy_v31.runtime import (
    OFFICIAL_FIXSTAND_POSE_F32,
    DEFAULT_UPRIGHT_ROOT_Z,
    quat_mul_wxyz,
    quat_wxyz_to_mat,
)

DEFAULT_SCENE = ROOT / "assets" / "scene_g1_mode_b.xml"
DEFAULT_MOTIONS_GLOB = DEPLOY_ROOT / "policies" / "v31"
PUSH_MOTIONS = [
    "01_walk_turn_steady",
    "05_dance_wholebody_coord",
    "p1_02_sidestep_athletic",
    "p1_07_boxing_combo",
]

# 14 tracked bodies matching MimicDuo / BeyondMimic BM_BODIES
TRACKED_BODY_NAMES = [
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]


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


@dataclass
class TrialSpec:
    suite: str
    tag: str
    motion_name: str
    motion_path: str
    delay_ms: float = 0.0
    joint_fric_nm: float = 0.0
    floor_mu: float = 1.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    torso_mass_add: float = 0.0
    yaw_offset_deg: float = 0.0
    cold_fixstand_start: bool = False
    with_settle: bool = True
    sensor_noise: bool = False
    push_dir: str = ""
    push_lin_mps: float = 0.0
    push_ang_rps: float = 0.0


def _yaw_quat(yaw_rad: float) -> np.ndarray:
    h = 0.5 * yaw_rad
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _rot_z_vec(yaw_rad: float, v: np.ndarray) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]], dtype=np.float64)


def _gyro_wobble_band_pct(gyro_hist: np.ndarray, fs: float = 50.0) -> tuple[float, float]:
    if len(gyro_hist) < 32:
        return 0.0, 0.0
    sig = gyro_hist[:, :2] - np.mean(gyro_hist[:, :2], axis=0, keepdims=True)
    win = np.hanning(len(sig))[:, None]
    spec = np.fft.rfft(sig * win, axis=0)
    psd = np.sum(np.abs(spec) ** 2, axis=1)
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    total = float(np.sum(psd[1:])) + 1e-12
    mask = (freqs >= 2.0) & (freqs <= 5.0)
    band = float(np.sum(psd[mask]))
    pct = 100.0 * band / total
    rms_all = float(np.sqrt(np.mean(np.sum(sig ** 2, axis=1))))
    rms_band = rms_all * math.sqrt(max(band / total, 0.0))
    return pct, rms_band


def _pelvis_local_14_pos(model: mujoco.MjModel, data: mujoco.MjData, body_ids: list[int]) -> np.ndarray:
    p0 = data.xpos[body_ids[0]]
    R0 = data.xmat[body_ids[0]].reshape(3, 3)
    pts = data.xpos[body_ids] - p0[None, :]
    return pts @ R0  # local pelvis frame [14, 3]


def _run_one_trial(args_tuple: tuple[str, str, TrialSpec]) -> dict[str, Any]:
    policy_dir_s, scene_xml_s, spec = args_tuple
    policy_dir = Path(policy_dir_s)
    bundle = MimicDuoV31Bundle.load(policy_dir, motion=Path(spec.motion_path))
    motion_raw = bundle.reference
    raw_frames = motion_raw.num_frames
    motion = motion_raw.with_upright_settle(blend_s=0.7, hold_s=0.8) if spec.with_settle else motion_raw
    bundle.reference = motion
    policy = MimicDuoV31OnnxPolicy(bundle, threads=1)

    model = mujoco.MjModel.from_xml_path(scene_xml_s)
    dt = 0.002
    substeps = 10
    model.opt.timestep = dt
    model.dof_armature[6] = 0.01017752
    model.dof_armature[12] = 0.01017752

    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in TRACKED_BODY_NAMES]
    has_mpjpe = all(bid >= 0 for bid in body_ids)

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_id >= 0:
        model.geom_friction[floor_id, 0] = float(spec.floor_mu)
    if spec.joint_fric_nm > 0.0:
        model.dof_frictionloss[6:35] = float(spec.joint_fric_nm)
    if spec.torso_mass_add != 0.0:
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if torso_id >= 0:
            model.body_mass[torso_id] = max(1.0, float(model.body_mass[torso_id]) + float(spec.torso_mass_add))

    kp = np.asarray(bundle.kp, dtype=np.float64) * float(spec.kp_scale)
    kd = np.asarray(bundle.kd, dtype=np.float64) * float(spec.kd_scale)
    fmax = np.asarray(bundle.manifest["fmax_sdk"], dtype=np.float64).copy()
    fmax[0] = min(fmax[0], 88.0)
    fmax[6] = min(fmax[6], 88.0)
    fmin = -fmax

    for i in range(29):
        model.actuator_gainprm[i, 0] = kp[i]
        model.actuator_biasprm[i, 1] = -kp[i]
        model.actuator_biasprm[i, 2] = -kd[i]
        model.actuator_forcerange[i, 0] = fmin[i]
        model.actuator_forcerange[i, 1] = fmax[i]

    # Precompute pelvis-local 14-body ref positions via kinematics (only for raw_frames)
    ref_local_14 = None
    if has_mpjpe:
        ref_data = mujoco.MjData(model)
        ref_local_14 = np.zeros((raw_frames, 14, 3), dtype=np.float64)
        for fi in range(raw_frames):
            ref_data.qpos[0:3] = motion.root_pos[fi]
            ref_data.qpos[3:7] = motion.pelvis_quat[fi]
            ref_data.qpos[7:36] = motion.q_ref[fi]
            mujoco.mj_kinematics(model, ref_data)
            ref_local_14[fi] = _pelvis_local_14_pos(model, ref_data, body_ids)

    data = mujoco.MjData(model)
    yaw_rad = math.radians(float(spec.yaw_offset_deg))
    q_yaw = _yaw_quat(yaw_rad)

    if spec.cold_fixstand_start:
        data.qpos[0:3] = [0.0, 0.0, DEFAULT_UPRIGHT_ROOT_Z]
        data.qpos[3:7] = q_yaw
        data.qpos[7:36] = OFFICIAL_FIXSTAND_POSE_F32.astype(np.float64)
        data.qvel[:] = 0.0
    else:
        data.qpos[0:3] = _rot_z_vec(yaw_rad, motion.root_pos[0])
        data.qpos[3:7] = quat_mul_wxyz(q_yaw, motion.pelvis_quat[0])
        data.qpos[7:36] = motion.q_ref[0]
        data.qvel[0:3] = _rot_z_vec(yaw_rad, motion.root_lin_vel_world[0])
        data.qvel[3:6] = motion.w_pelvis_local_ref[0]
        data.qvel[6:35] = motion.qd_ref[0]
    mujoco.mj_forward(model, data)

    obs_builder = MimicDuoV31ObsBuilder(bundle)
    obs_builder.reset()
    st0 = _SimState(data.qpos[3:7], data.qvel[3:6], data.qpos[7:36], data.qvel[6:35])
    obs_builder.align_heading(st0, 0)
    last_action = np.zeros(29, dtype=np.float32)

    delay_substeps = max(0, int(round(float(spec.delay_ms) / (dt * 1000.0))))
    ctrl_ring = [data.qpos[7:36].copy() for _ in range(delay_substeps + 1)]

    push_frames = set()
    if spec.push_dir:
        push_frames = {int(round(0.35 * raw_frames)), int(round(0.65 * raw_frames))}

    rng = np.random.default_rng(1000 + abs(hash((spec.suite, spec.tag, spec.motion_name))) % 100000)

    T = motion.num_frames
    settle_start = raw_frames
    settle_hold_start = raw_frames + int(round(0.7 * 50))

    q_sq_errs = []
    hip_pitch_errs = []
    mpjpe_mm_list = []
    pelvis_rp_errs = []
    da_norms = []
    d2a_norms = []
    gyro_motion = []
    settle_q_list = []
    settle_gyro_list = []
    peak_tau_ratio = 0.0
    max_tilt_deg = 0.0
    fell = False
    fail_frame = -1
    prev_a = None
    prev2_a = None

    for f in range(T):
        if spec.with_settle and f == settle_start:
            st_al = _SimState(data.qpos[3:7], data.qvel[3:6], data.qpos[7:36], data.qvel[6:35])
            obs_builder.align_heading(st_al, f)

        if f in push_frames:
            R_cur = quat_wxyz_to_mat(data.qpos[3:7])
            fwd = np.array([R_cur[0, 0], R_cur[1, 0], 0.0])
            fwd /= max(np.linalg.norm(fwd), 1e-8)
            left = np.array([-fwd[1], fwd[0], 0.0])
            if spec.push_dir == "+X":
                dv = fwd * spec.push_lin_mps
                dw = np.array([0.0, spec.push_ang_rps, 0.0])
            elif spec.push_dir == "-X":
                dv = -fwd * spec.push_lin_mps
                dw = np.array([0.0, -spec.push_ang_rps, 0.0])
            elif spec.push_dir == "+Y":
                dv = left * spec.push_lin_mps
                dw = np.array([-spec.push_ang_rps, 0.0, 0.0])
            else:
                dv = -left * spec.push_lin_mps
                dw = np.array([spec.push_ang_rps, 0.0, 0.0])
            data.qvel[0:3] += dv
            data.qvel[3:6] += dw

        quat_obs = data.qpos[3:7].copy()
        gyro_obs = data.qvel[3:6].copy()
        q_obs = data.qpos[7:36].copy()
        qd_obs = data.qvel[6:35].copy()
        if spec.sensor_noise:
            gyro_obs += rng.normal(0.0, 0.04, size=3)
            q_obs += rng.normal(0.0, 0.004, size=29)
            qd_obs += rng.normal(0.0, 0.15, size=29)

        st = _SimState(quat_obs, gyro_obs, q_obs, qd_obs)
        obs = obs_builder.build(st, f, last_action)
        raw_act = policy(obs)
        a_nm, target, _ = decode_action_v31(bundle, raw_act, f)
        if f < settle_start:
            if prev_a is not None:
                da_norms.append(float(np.mean(np.abs(a_nm - prev_a))))
                if prev2_a is not None:
                    d2a_norms.append(float(np.mean(np.abs(a_nm - 2.0 * prev_a + prev2_a))))
            prev2_a = prev_a
            prev_a = a_nm.copy()
        last_action = a_nm

        for _ in range(substeps):
            ctrl_ring.append(target.copy())
            cmd_q = ctrl_ring.pop(0)
            data.ctrl[:29] = cmd_q
            mujoco.mj_step(model, data)
            tau_ratio = float(np.max(np.abs(data.actuator_force[:29]) / fmax))
            if tau_ratio > peak_tau_ratio:
                peak_tau_ratio = tau_ratio

        fn = min(f + 1, T - 1)
        dq = data.qpos[7:36] - motion.q_ref[fn]
        R_rob = quat_wxyz_to_mat(data.qpos[3:7])
        R_ref = quat_wxyz_to_mat(motion.pelvis_quat[fn])
        rp_err_deg = float(math.degrees(math.acos(np.clip(float(np.dot(R_rob[2, :], R_ref[2, :])), -1.0, 1.0))))
        tilt_deg = float(math.degrees(math.acos(np.clip(float(R_rob[2, 2]), -1.0, 1.0))))
        if tilt_deg > max_tilt_deg:
            max_tilt_deg = tilt_deg

        if f < settle_start:
            q_sq_errs.append(float(np.mean(dq ** 2)))
            hip_pitch_errs.append(float(0.5 * (dq[0] ** 2 + dq[6] ** 2)))
            pelvis_rp_errs.append(rp_err_deg ** 2)
            gyro_motion.append(data.qvel[3:6].copy())
            if ref_local_14 is not None and fn < raw_frames:
                rob_14 = _pelvis_local_14_pos(model, data, body_ids)
                err_14 = np.linalg.norm(rob_14 - ref_local_14[fn], axis=1)
                mpjpe_mm_list.append(float(np.mean(err_14)) * 1000.0)
        elif f >= settle_hold_start:
            settle_q_list.append(data.qpos[7:36].copy())
            settle_gyro_list.append(data.qvel[3:6].copy())

        dz = abs(float(data.qpos[2]) - float(motion.root_pos[fn, 2]))
        z_lim = 0.30 if (spec.push_dir or spec.cold_fixstand_start) else 0.25
        dg = abs(float(-R_rob[2, 2]) - float(-R_ref[2, 2]))
        if (
            not np.all(np.isfinite(data.qpos))
            or not np.all(np.isfinite(data.qvel))
            or dz > z_lim
            or dg > 0.80
            or float(data.qpos[2]) < 0.35
        ):
            fell = True
            fail_frame = fn
            break

    wobble_pct, wobble_rms = _gyro_wobble_band_pct(np.asarray(gyro_motion, dtype=np.float64))
    settle_q_std = 0.0
    settle_gyro_rms = 0.0
    if len(settle_q_list) >= 5:
        sq = np.asarray(settle_q_list)
        sg = np.asarray(settle_gyro_list)
        settle_q_std = float(np.mean(np.std(sq, axis=0)))
        settle_gyro_rms = float(np.sqrt(np.mean(sg ** 2)))

    return {
        "suite": spec.suite,
        "tag": spec.tag,
        "motion": spec.motion_name,
        "passed": not fell,
        "fail_frame": fail_frame,
        "completion_pct": round(100.0 * (fail_frame if fell else T) / max(T, 1), 2),
        "q_rmse": round(math.sqrt(float(np.mean(q_sq_errs))) if q_sq_errs else 9.99, 4),
        "hip_pitch_rmse": round(math.sqrt(float(np.mean(hip_pitch_errs))) if hip_pitch_errs else 9.99, 4),
        "mpjpe_mm": round(float(np.mean(mpjpe_mm_list)) if mpjpe_mm_list else 999.0, 2),
        "pelvis_rp_rmse_deg": round(math.sqrt(float(np.mean(pelvis_rp_errs))) if pelvis_rp_errs else 99.0, 2),
        "da_mean": round(float(np.mean(da_norms)) if da_norms else 0.0, 4),
        "d2a_mean": round(float(np.mean(d2a_norms)) if d2a_norms else 0.0, 4),
        "wobble_2_5hz_pct": round(wobble_pct, 2),
        "wobble_2_5hz_rms": round(wobble_rms, 4),
        "peak_tau_pct": round(100.0 * peak_tau_ratio, 1),
        "max_tilt_deg": round(max_tilt_deg, 2),
        "settle_q_std": round(settle_q_std, 4),
        "settle_gyro_rms": round(settle_gyro_rms, 4),
    }


def build_specs(motions_root: Path) -> list[TrialSpec]:
    motion_paths = sorted(motions_root.glob("*/*.mdm2.npz"))
    motions = [(p.parent.name, str(p)) for p in motion_paths]
    if not motions:
        raise FileNotFoundError(f"No *.mdm2.npz motions found under {motions_root}")
    motion_map = dict(motions)
    specs: list[TrialSpec] = []

    for name, path in motions:
        specs.append(TrialSpec("S0_nominal", "nom", name, path, delay_ms=0.0, joint_fric_nm=0.0, floor_mu=1.0, with_settle=True))
    for name, path in motions:
        specs.append(TrialSpec("S1_realg1", "12ms_0.8Nm_mu0.7", name, path, delay_ms=12.0, joint_fric_nm=0.8, floor_mu=0.7, with_settle=True))
    for name, path in motions:
        specs.append(TrialSpec("S2_delay_ext", "20ms_undamped", name, path, delay_ms=20.0, joint_fric_nm=0.0, floor_mu=0.8, with_settle=False))
        specs.append(TrialSpec("S2_delay_ext", "30ms_0.5Nm", name, path, delay_ms=30.0, joint_fric_nm=0.5, floor_mu=0.8, with_settle=False))
    for name in PUSH_MOTIONS:
        if name not in motion_map:
            continue
        path = motion_map[name]
        for d, v_lin in (("+X", 0.55), ("-X", 0.55), ("+Y", 0.45), ("-Y", 0.45)):
            specs.append(TrialSpec("S3_push_mod", f"push_{d}", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.8, with_settle=False, push_dir=d, push_lin_mps=v_lin, push_ang_rps=0.35))
        for d, v_lin in (("+X", 0.85), ("-X", 0.85), ("+Y", 0.65), ("-Y", 0.65)):
            specs.append(TrialSpec("S3b_push_hard", f"push_{d}", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.8, with_settle=False, push_dir=d, push_lin_mps=v_lin, push_ang_rps=0.55))
    for name, path in motions:
        specs.append(TrialSpec("S4_friction", "mu0.35", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.35, with_settle=False))
        specs.append(TrialSpec("S4_friction", "mu1.50", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=1.50, with_settle=False))
    for name, path in motions:
        specs.append(TrialSpec("S5_pd_mass", "soft_heavy", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.8, kp_scale=0.85, kd_scale=0.80, torso_mass_add=2.5, with_settle=False))
        specs.append(TrialSpec("S5_pd_mass", "stiff", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.8, kp_scale=1.15, kd_scale=1.20, torso_mass_add=-0.5, with_settle=False))
    for name, path in motions:
        specs.append(TrialSpec("S6_yaw_cold", "yaw+73_cold", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.8, yaw_offset_deg=73.0, cold_fixstand_start=True, with_settle=False))
        specs.append(TrialSpec("S6_yaw_cold", "yaw-115", name, path, delay_ms=8.0, joint_fric_nm=0.5, floor_mu=0.8, yaw_offset_deg=-115.0, cold_fixstand_start=False, with_settle=False))
    for name, path in motions:
        specs.append(TrialSpec("S8_combined", "worst_realg1", name, path, delay_ms=14.0, joint_fric_nm=1.0, floor_mu=0.6, kp_scale=0.90, kd_scale=0.85, torso_mass_add=2.0, sensor_noise=True, with_settle=True))
    return specs


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    order = ["S0_nominal", "S1_realg1", "S2_delay_ext", "S3_push_mod", "S3b_push_hard", "S4_friction", "S5_pd_mass", "S6_yaw_cold", "S8_combined"]
    suites = [s for s in order if any(r["suite"] == s for r in rows)]
    summary: dict[str, Any] = {}
    for s in suites:
        sub = [r for r in rows if r["suite"] == s]
        passed = [r for r in sub if r["passed"]]
        rec: dict[str, Any] = {
            "pass": f"{len(passed)}/{len(sub)}",
            "pass_rate": round(100.0 * len(passed) / max(len(sub), 1), 1),
            "q_rmse": round(float(np.mean([r["q_rmse"] for r in passed])) if passed else 9.99, 4),
            "hip_pitch_rmse": round(float(np.mean([r["hip_pitch_rmse"] for r in passed])) if passed else 9.99, 4),
            "mpjpe_mm": round(float(np.mean([r["mpjpe_mm"] for r in passed])) if passed else 999.0, 2),
            "pelvis_rp_deg": round(float(np.mean([r["pelvis_rp_rmse_deg"] for r in passed])) if passed else 99.0, 2),
            "da_mean": round(float(np.mean([r["da_mean"] for r in passed])) if passed else 9.99, 4),
            "d2a_mean": round(float(np.mean([r["d2a_mean"] for r in passed])) if passed else 9.99, 4),
            "wobble_rms": round(float(np.mean([r["wobble_2_5hz_rms"] for r in passed])) if passed else 9.99, 4),
            "wobble_pct": round(float(np.mean([r["wobble_2_5hz_pct"] for r in passed])) if passed else 0.0, 1),
            "peak_tau_pct": round(float(np.max([r["peak_tau_pct"] for r in sub])), 1),
            "failed_cases": [f"{r['motion']}[{r['tag']}]@{r['fail_frame']}" for r in sub if not r["passed"]],
        }
        if s in ("S0_nominal", "S1_realg1", "S8_combined"):
            rec["settle_gyro_rms"] = round(float(np.mean([r["settle_gyro_rms"] for r in passed])) if passed else 9.99, 4)
        if s in ("S3_push_mod", "S3b_push_hard"):
            by_dir = {}
            for d in ("push_+X", "push_-X", "push_+Y", "push_-Y"):
                ds = [r for r in sub if r["tag"] == d]
                by_dir[d] = f"{sum(r['passed'] for r in ds)}/{len(ds)}"
            rec["by_dir"] = by_dir
        summary[s] = rec
    tot_pass = sum(r["passed"] for r in rows)
    summary["OVERALL"] = {"pass": f"{tot_pass}/{len(rows)}", "pass_rate": round(100.0 * tot_pass / max(len(rows), 1), 1)}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-dir", type=Path, required=True)
    ap.add_argument("--scene-xml", type=Path, default=DEFAULT_SCENE)
    ap.add_argument("--motions-root", type=Path, default=DEFAULT_MOTIONS_GLOB)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    specs = build_specs(args.motions_root)
    tasks = [(str(args.policy_dir.resolve()), str(args.scene_xml.resolve()), sp) for sp in specs]
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_run_one_trial, tasks))

    summary = summarize_results(rows)
    out = {"policy_dir": str(args.policy_dir), "elapsed_s": round(time.time() - t0, 1), "summary": summary, "trials": rows}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))

    print(f"\n=== Sim2Sim S2R Stress v2 ({args.policy_dir.name}, {out['elapsed_s']}s) ===")
    for k, v in summary.items():
        if k == "OVERALL":
            print(f"OVERALL: {v['pass']} ({v['pass_rate']}%)")
        else:
            extra = ""
            if "settle_gyro_rms" in v:
                extra += f" setG={v['settle_gyro_rms']:.3f}"
            if "by_dir" in v:
                extra += f" dirs={v['by_dir']}"
            fails = f" FAILS={v['failed_cases'][:4]}" if v["failed_cases"] else ""
            print(
                f"  {k:13s}: {v['pass']:5s} ({v['pass_rate']:5.1f}%) | q={v['q_rmse']:.4f} hipP={v['hip_pitch_rmse']:.4f} "
                f"mpjpe={v['mpjpe_mm']:4.1f}mm rp={v['pelvis_rp_deg']:4.2f}d | "
                f"|da|={v['da_mean']:.4f} |d2a|={v['d2a_mean']:.4f} wob={v['wobble_rms']:.3f}{extra}{fails}"
            )


if __name__ == "__main__":
    main()
