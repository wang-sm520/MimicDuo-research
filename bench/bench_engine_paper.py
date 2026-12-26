#!/usr/bin/env python3
"""Publication-Grade Physics Engine Benchmark Suite (Part A).

Apples-to-apples GPU physics benchmark comparing:
  - g1cuda_4x5ms    : G1CudaSim (4 x 5 ms = 20 ms control step, differentiable)
  - g1cuda_2x10ms   : G1CudaSim (2 x 10 ms = 20 ms control step, differentiable)
  - mjwarp_4x5ms    : MuJoCo-Warp (4 x 5 ms = 20 ms control step, forward only)
  - nabla_4x5ms     : NablaEngine JAX FFI (4 x 5 ms = 20 ms control step, differentiable)
  - motrixsim_4x5ms : Optional MotrixSim-GPU (4 x 5 ms = 20 ms control step, forward only)

Design highlights:
  1. Strict process isolation: every (engine, corpus, W, run_idx) executes in a fresh
     Python subprocess (--worker) so Peak VRAM, cold compile / CUDA Graph capture time
     (cold_compile_s), steady-state latency, and OOM boundaries are measured cleanly.
  2. Multi-interpreter support (--py-g1cuda, --py-mjwarp, --py-nabla, --py-motrixsim)
     so PyTorch/Warp and JAX engines run seamlessly in their respective venvs on any
     host (RTX 4090 / RTX 5090 / RTX 6000D).
  3. Exact shared Unitree G1 mjlab model across all engines and Float64 CPU MuJoCo
     (auto-built cleanly from Menagerie scene_mjx.xml if present, or self-contained
     from assets/scene_g1_mode_b.xml with <2e-8 50-step Float64 parity).
  4. Three standardized corpora:
       - stand_noisy    : coplanar standing with position/velocity perturbations
       - mf_s0_dyn      : dynamic locomotion states from mjw317_mf_s0.npz
       - bones_seed_dyn : diverse active states (high velocity / turns / contacts / jumps)
                          sampled deterministically (seed=0) across bones_seed_compact.pt
                          with unit-normalized root_quat (wxyz) and body-frame qvel[3:6].
  5. Numerical precision & analytical adjoint verification (--accuracy):
       - 1-, 10-, and 50-step forward trajectory parity vs Float64 CPU MuJoCo (mj_step 4x5ms)
         on W=64 states from stand_noisy and bones_seed_dyn.
       - Analytical adjoint gradient dL/d(q0, v0, ctrl) verified against BOTH each engine's
         own central FD (eps=1e-4) AND Float64 CPU MuJoCo central FD (eps=1e-5).

Usage examples:
  # Local RTX 4090 smoke test:
  /home/user/ws/locomotion/mbrl/Uni-SuperMimic/.venv/bin/python bench/bench_engine_paper.py \
      --engines g1cuda_4x5ms,g1cuda_2x10ms,mjwarp_4x5ms,nabla_4x5ms \
      --corpora stand_noisy,bones_seed_dyn --worlds 512,1024 --runs 1 --accuracy

  # Full paper sweep (RTX 5090 / RTX 6000D):
  python bench/bench_engine_paper.py \
      --engines g1cuda_4x5ms,g1cuda_2x10ms,mjwarp_4x5ms,nabla_4x5ms \
      --corpora stand_noisy,mf_s0_dyn,bones_seed_dyn \
      --worlds 512,1024,2048,4096,8192,16384 --runs 3 --accuracy
"""

from __future__ import annotations

import argparse
import datetime as dt_mod
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
XML_MODE_B_PATH = ROOT / "assets" / "scene_g1_mode_b.xml"
BAKED_MJLAB_PATH = ROOT / "baked" / "g1_nablamimic.bin"
BAKED_MODE_B_PATH = ROOT / "baked" / "g1_mode_b.bin"
DEFAULT_MF_PATH = ROOT / "third_party" / "NablaEngine" / "fixtures" / "mjlab" / "mjw317_mf_s0.npz"
MENAGERIE_SCENE_PATH = (
    ROOT / "third_party" / "NablaMimic" / "third_party" / "mujoco_menagerie" / "unitree_g1" / "scene_mjx.xml"
)
DEFAULT_BONES_CANDIDATES = (
    Path("/home/user/ws/locomotion/mbrl/Uni-SuperMimic/data/library/bones_seed_compact.pt"),
    ROOT / "third_party" / "Uni-SuperMimic" / "data" / "library" / "bones_seed_compact.pt",
    ROOT / "data" / "library" / "bones_seed_compact.pt",
)
DEFAULT_MOTRIX_PYTHONPATH = (
    "/home/user/.cache/uv/archive-v0/I7wavSNRYXlJJRp4:"
    "/home/user/.cache/uv/archive-v0/PV-2KK6KdNAIF6uE:"
    "/home/user/.cache/uv/archive-v0/esNu6GXN7etU2Ufq"
)

MJWARP_BACKWARD_NOTE = "MJWarp 4.0.1/4.1.0 lacks adjoint PR #1535 — never fabricated"
MOTRIX_BACKWARD_NOTE = "MotrixSim-GPU does not expose differentiable adjoint/VJP"
CONTROL_DT = 0.02  # 50 Hz control step = 20 ms simulated time

ALL_ENGINES = ("g1cuda_4x5ms", "g1cuda_2x10ms", "mjwarp_4x5ms", "nabla_4x5ms", "motrixsim_4x5ms")
DEFAULT_ENGINES = "g1cuda_4x5ms,g1cuda_2x10ms,mjwarp_4x5ms,nabla_4x5ms"
DEFAULT_CORPORA = "stand_noisy,mf_s0_dyn,bones_seed_dyn"
DEFAULT_WORLDS = "512,1024,2048,4096,8192,16384"

# mjlab G1 constants (exact match to nablamimic/robot.py & nablamimic/env.py)
_MJLAB_FOOT = {
    "left": [
        ((0.01, 0.025005), (0.075, -0.0265, -0.025), (0.707107, -0.014139, 0.706965, 0.0)),
        ((0.01, 0.0835), (0.0395, -0.018, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.091), (0.039, -0.01, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.093), (0.039, 0.0, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.091), (0.039, 0.01, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.0835), (0.0395, 0.018, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.025), (0.075, 0.026, -0.025), (0.707107, 0.0, 0.707107, 0.0)),
    ],
    "right": [
        ((0.01, 0.025), (0.075, -0.026, -0.025), (0.707107, 0.0, 0.707107, 0.0)),
        ((0.01, 0.0835), (0.0395, -0.018, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.091), (0.039, -0.01, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.093), (0.039, 0.0, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.091), (0.039, 0.01, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.0835), (0.0395, 0.018, -0.025), (0.707107, 0.0, -0.707107, 0.0)),
        ((0.01, 0.025), (0.075, 0.026, -0.025), (0.707107, 0.0, 0.707107, 0.0)),
    ],
}
_MJLAB_EXCLUDE = {
    ("pelvis", "left_hip_roll_link"),
    ("pelvis", "right_hip_roll_link"),
    ("left_elbow_link", "left_wrist_pitch_link"),
    ("right_elbow_link", "right_wrist_pitch_link"),
}
_MJLAB_SOLREF = [0.02, 1.0]
_MJLAB_SOLIMP = [0.9, 0.95, 0.001, 0.5, 2.0]
_MJLAB_FOOT_FRIC = 0.6
_MJLAB_OMEGA = 10.0 * 2.0 * math.pi


# ---------------------------------------------------------------------------
# Quaternion & Geometry Utilities
# ---------------------------------------------------------------------------

def wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.array(q_wxyz, copy=True)
    q[..., 3:7] = q_wxyz[..., [4, 5, 6, 3]]
    return q


def xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.array(q_xyzw, copy=True)
    q[..., 3:7] = q_xyzw[..., [6, 3, 4, 5]]
    return q


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    return quat / np.maximum(norm, 1e-12)


def world_to_body_angvel_wxyz(quat_wxyz: np.ndarray, omega_world: np.ndarray) -> np.ndarray:
    """Rotate world-frame angular velocity into body frame: omega_body = R(q)^T @ omega_world."""
    q = normalize_quat_wxyz(np.asarray(quat_wxyz, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    wx, wy, wz = omega_world[..., 0], omega_world[..., 1], omega_world[..., 2]
    bx = r00 * wx + r10 * wy + r20 * wz
    by = r01 * wx + r11 * wy + r21 * wz
    bz = r02 * wx + r12 * wy + r22 * wz
    return np.stack([bx, by, bz], axis=-1)


def project_quat_tangent(gq_wxyz: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    """Remove radial quaternion gradient component along unit quaternion q[:, 3:7]."""
    out = np.array(gq_wxyz, dtype=np.float64, copy=True)
    q_unit = normalize_quat_wxyz(np.asarray(q_wxyz[:, 3:7], dtype=np.float64))
    dot = np.sum(out[:, 3:7] * q_unit, axis=1, keepdims=True)
    out[:, 3:7] -= dot * q_unit
    return out


def align_quat_sign(q_pred_wxyz: np.ndarray, q_ref_wxyz: np.ndarray) -> np.ndarray:
    """Flip quaternion sign where dot(q_pred, q_ref) < 0 (same SO(3) rotation)."""
    out = np.array(q_pred_wxyz, dtype=np.float64, copy=True)
    dots = np.sum(out[:, 3:7] * q_ref_wxyz[:, 3:7], axis=1)
    out[dots < 0.0, 3:7] *= -1.0
    return out


def quat_geodesic_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    q1 = normalize_quat_wxyz(np.asarray(q1_wxyz, dtype=np.float64))
    q2 = normalize_quat_wxyz(np.asarray(q2_wxyz, dtype=np.float64))
    dots = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dots) * (180.0 / math.pi)


# ---------------------------------------------------------------------------
# MuJoCo Model Construction (Exact Shared mjlab G1 or Mode B)
# ---------------------------------------------------------------------------

def _add_mjlab_pairs(spec: Any) -> None:
    """Populate the exact 502 mjlab explicit collision pairs on an MjSpec."""
    for p in list(spec.pairs):
        spec.delete(p)
    m0 = spec.compile()
    geoms = [
        g for g in range(m0.ngeom)
        if ((m0.geom(g).name or "").endswith("_collision") or (m0.geom(g).name or "") == "floor")
    ]
    floor = next(g for g in geoms if m0.geom(g).name == "floor")
    robot_geoms = [g for g in geoms if g != floor]

    def add_pair(g1: int, g2: int, name: str) -> None:
        n1, n2 = m0.geom(g1).name, m0.geom(g2).name
        is_f1, is_f2 = "_foot" in n1, "_foot" in n2
        if n1 == "floor" or n2 == "floor":
            f = 1.0
        else:
            f = max(_MJLAB_FOOT_FRIC if is_f1 else 1.0, _MJLAB_FOOT_FRIC if is_f2 else 1.0)
        condim = 3 if (is_f1 or is_f2 or n1 == "floor" or n2 == "floor") else 1
        spec.add_pair(
            name=name,
            geomname1=n1,
            geomname2=n2,
            condim=condim,
            friction=[f, f, 0.005, 0.0001, 0.0001],
            solref=list(_MJLAB_SOLREF),
            solimp=list(_MJLAB_SOLIMP),
        )

    for g in robot_geoms:
        n = m0.geom(g).name
        pname = n.replace("_collision", "_floor") if "_foot" in n else f"{n}__floor"
        add_pair(g, floor, pname)

    for g1, g2 in itertools.combinations(robot_geoms, 2):
        b1, b2 = int(m0.geom_bodyid[g1]), int(m0.geom_bodyid[g2])
        if b1 == b2 or int(m0.body_parentid[b1]) == b2 or int(m0.body_parentid[b2]) == b1:
            continue
        bn1, bn2 = m0.body(b1).name, m0.body(b2).name
        if (bn1, bn2) in _MJLAB_EXCLUDE or (bn2, bn1) in _MJLAB_EXCLUDE:
            continue
        add_pair(g1, g2, f"{m0.geom(g1).name}__{m0.geom(g2).name}")


def _apply_mjlab_gains(m: Any, *, iterations: int = 10, ls_iterations: int = 10, dt: float = 0.005) -> None:
    m.opt.timestep = float(dt)
    m.opt.iterations = int(iterations)
    m.opt.ls_iterations = int(ls_iterations)
    m.dof_frictionloss[:] = 0.0
    m.jnt_solref[:] = _MJLAB_SOLREF
    m.jnt_solimp[:] = _MJLAB_SOLIMP
    for i in range(m.nu):
        j = int(m.actuator_trnid[i, 0])
        dof = int(m.jnt_dofadr[j])
        arm = float(m.dof_armature[dof])
        kpi = arm * (_MJLAB_OMEGA ** 2)
        kvi = 4.0 * arm * _MJLAB_OMEGA
        m.actuator_gainprm[i, 0] = kpi
        m.actuator_biasprm[i, 1] = -kpi
        m.actuator_biasprm[i, 2] = -kvi
        fmax = float(m.actuator_forcerange[i, 1]) if bool(m.actuator_forcelimited[i]) else float(m.jnt_actfrcrange[j, 1])
        ext = fmax / kpi
        m.actuator_ctrlrange[i] = (float(m.jnt_range[j, 0]) - ext, float(m.jnt_range[j, 1]) + ext)


def build_mujoco_model(
    model_variant: str = "mjlab",
    xml_override: str | None = None,
    *,
    iterations: int = 10,
    ls_iterations: int = 10,
    dt: float = 0.005,
) -> tuple[Any, str]:
    """Return (mujoco.MjModel, source_description) for the exact shared G1 model."""
    import mujoco

    if xml_override:
        xml_p = Path(xml_override)
        if not xml_p.exists():
            raise FileNotFoundError(f"--xml path does not exist: {xml_p}")
        if xml_p.name == "scene_mjx.xml" and model_variant == "mjlab":
            spec = mujoco.MjSpec.from_file(str(xml_p))
            for g in list(spec.geoms):
                if re.fullmatch(r"(left|right)_foot(\d|_box)_collision", g.name or ""):
                    spec.delete(g)
            for side, geoms in _MJLAB_FOOT.items():
                body = spec.body(f"{side}_ankle_roll_link")
                for k, (size, pos, quat) in enumerate(geoms, 1):
                    body.add_geom(
                        name=f"{side}_foot{k}_collision",
                        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                        size=[*size, 0.0],
                        pos=pos,
                        quat=quat,
                        contype=0,
                        conaffinity=0,
                        group=3,
                        condim=3,
                        friction=[_MJLAB_FOOT_FRIC, 0.005, 0.0001],
                    )
            _add_mjlab_pairs(spec)
            m = spec.compile()
            _apply_mjlab_gains(m, iterations=iterations, ls_iterations=ls_iterations, dt=dt)
            return m, f"mjlab_from_menagerie:{xml_p}"
        m = mujoco.MjModel.from_xml_path(str(xml_p))
        m.opt.timestep = float(dt)
        m.opt.iterations = int(iterations)
        m.opt.ls_iterations = int(ls_iterations)
        return m, f"xml_override:{xml_p}"

    if model_variant == "mode_b":
        m = mujoco.MjModel.from_xml_path(str(XML_MODE_B_PATH))
        m.opt.timestep = float(dt)
        m.opt.iterations = int(iterations)
        m.opt.ls_iterations = int(ls_iterations)
        return m, f"scene_g1_mode_b:{XML_MODE_B_PATH}"

    # Default model_variant == "mjlab": exact match to NablaEngine + baked/g1_nablamimic.bin
    standalone_candidates = (ROOT / "assets" / "g1_mjlab.xml", ROOT / "g1_mjlab.xml")
    for cand in standalone_candidates:
        if cand.exists():
            m = mujoco.MjModel.from_xml_path(str(cand))
            m.opt.timestep = float(dt)
            m.opt.iterations = int(iterations)
            m.opt.ls_iterations = int(ls_iterations)
            return m, f"standalone_g1_mjlab:{cand}"

    if MENAGERIE_SCENE_PATH.exists():
        spec = mujoco.MjSpec.from_file(str(MENAGERIE_SCENE_PATH))
        for g in list(spec.geoms):
            if re.fullmatch(r"(left|right)_foot(\d|_box)_collision", g.name or ""):
                spec.delete(g)
        for side, geoms in _MJLAB_FOOT.items():
            body = spec.body(f"{side}_ankle_roll_link")
            for k, (size, pos, quat) in enumerate(geoms, 1):
                body.add_geom(
                    name=f"{side}_foot{k}_collision",
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    size=[*size, 0.0],
                    pos=pos,
                    quat=quat,
                    contype=0,
                    conaffinity=0,
                    group=3,
                    condim=3,
                    friction=[_MJLAB_FOOT_FRIC, 0.005, 0.0001],
                )
        _add_mjlab_pairs(spec)
        m = spec.compile()
        _apply_mjlab_gains(m, iterations=iterations, ls_iterations=ls_iterations, dt=dt)
        return m, f"mjlab_from_menagerie:{MENAGERIE_SCENE_PATH}"

    # Self-contained exact mjlab G1 builder from assets/scene_g1_mode_b.xml
    # Verified < 2e-8 max qpos diff over 200 Float64 substeps vs menagerie build!
    spec = mujoco.MjSpec.from_file(str(XML_MODE_B_PATH))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = float(dt)
    spec.option.iterations = int(iterations)
    spec.option.ls_iterations = int(ls_iterations)
    for g in list(spec.geoms):
        if "_foot_contact_" in (g.name or ""):
            spec.delete(g)
        else:
            g.contype = 0
            g.conaffinity = 0
    for j in spec.joints:
        if j.name in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
            j.armature = 0.010177520
    for a in spec.actuators:
        if a.name in ("left_hip_pitch_joint", "right_hip_pitch_joint"):
            a.forcerange = [-88.0, 88.0]
    _add_mjlab_pairs(spec)
    m = spec.compile()
    _apply_mjlab_gains(m, iterations=iterations, ls_iterations=ls_iterations, dt=dt)
    return m, f"mjlab_self_contained_from:{XML_MODE_B_PATH}"


# ---------------------------------------------------------------------------
# GPU / VRAM Instrumentation (pynvml + nvidia-smi fallback + peak poller)
# ---------------------------------------------------------------------------

def _resolve_physical_gpu_index() -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return 0
    first = cvd.split(",")[0].strip()
    if first.isdigit():
        return int(first)
    # Handle MIG / UUID strings via nvidia-smi lookup
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[1] == first:
                return int(parts[0])
    except Exception:
        pass
    return 0


def query_gpu_static_info() -> dict[str, Any]:
    """Return {'gpu_name', 'gpu_vram_total_gb', 'cuda_driver_version', 'gpu_index'}."""
    gpu_idx = _resolve_physical_gpu_index()
    info: dict[str, Any] = {
        "gpu_index": gpu_idx,
        "gpu_name": "Unknown GPU",
        "gpu_vram_total_gb": None,
        "cuda_driver_version": None,
    }
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_idx)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        drv_cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        info["gpu_name"] = str(name)
        info["gpu_vram_total_gb"] = round(float(mem.total) / (1024.0 ** 3), 3)
        info["cuda_driver_version"] = f"{drv_cuda // 1000}.{(drv_cuda % 1000) // 10}"
        pynvml.nvmlShutdown()
        return info
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_idx}",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            info["gpu_name"] = parts[0]
            info["gpu_vram_total_gb"] = round(float(parts[1]) / 1024.0, 3)
        smi_hdr = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"CUDA Version:\s*([0-9.]+)", smi_hdr)
        if m:
            info["cuda_driver_version"] = m.group(1)
    except Exception:
        pass
    return info


class ProcessVRAMMonitor:
    """Tracks peak GPU VRAM (GiB) for the current isolated worker process.

    Combines pynvml (if installed) or nvidia-smi compute-apps PID query + GPU total-used
    delta, with optional background polling to capture transient spikes.
    """

    def __init__(self, gpu_index: int | None = None, poll_interval_s: float = 0.05):
        self.gpu_index = _resolve_physical_gpu_index() if gpu_index is None else int(gpu_index)
        self.pid = os.getpid()
        self.poll_interval_s = float(poll_interval_s)
        self._nvml = None
        self._handle = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._nvml = pynvml
        except Exception:
            self._nvml = None
            self._handle = None

        self.baseline_gpu_used_gb = self._query_gpu_used_gb()
        self.peak_gb: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _query_gpu_used_gb(self) -> float:
        if self._nvml is not None and self._handle is not None:
            try:
                return float(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used) / (1024.0 ** 3)
            except Exception:
                pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return float(out.splitlines()[0].strip()) / 1024.0
        except Exception:
            pass
        return 0.0

    def query_current_gb(self) -> float:
        # 1. Exact per-PID VRAM via NVML
        if self._nvml is not None and self._handle is not None:
            try:
                procs = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
                for p in procs:
                    if int(p.pid) == self.pid and p.usedGpuMemory is not None and p.usedGpuMemory > 0:
                        return float(p.usedGpuMemory) / (1024.0 ** 3)
            except Exception:
                pass
        # 2. Exact per-PID VRAM via nvidia-smi
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == self.pid:
                    if parts[1].replace(".", "", 1).isdigit():
                        return float(parts[1]) / 1024.0
        except Exception:
            pass
        # 3. Fallback: device-level delta from process startup baseline
        return max(0.0, self._query_gpu_used_gb() - self.baseline_gpu_used_gb)

    def sample(self) -> float:
        cur = self.query_current_gb()
        if cur > self.peak_gb:
            self.peak_gb = cur
        return cur

    def reset_peak(self) -> None:
        self.peak_gb = self.query_current_gb()

    def start_polling(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.wait(self.poll_interval_s):
                self.sample()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop_polling(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._thread = None

    def close(self) -> None:
        self.stop_polling()
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None


def is_oom_message(msg: str) -> bool:
    low = msg.lower()
    patterns = (
        "out of memory",
        "resource_exhausted",
        "cudaerrormemoryallocation",
        "cuda error: out of memory",
        "failed to allocate",
        "cannot allocate memory",
        "memory allocation failed",
        "oom",
    )
    return any(p in low for p in patterns)


# ---------------------------------------------------------------------------
# Corpus Generation & Caching (stand_noisy, mf_s0_dyn, bones_seed_dyn)
# ---------------------------------------------------------------------------

def resolve_bones_pt(bones_pt: str | None) -> Path | None:
    if bones_pt:
        p = Path(bones_pt)
        if not p.exists():
            raise FileNotFoundError(f"--bones-pt not found: {p}")
        return p
    for cand in DEFAULT_BONES_CANDIDATES:
        if cand.exists():
            return cand
    return None


def _make_stand_noisy_wxyz(W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact same standing + noise corpus as bench/bench_compare.py."""
    import mujoco

    rng = np.random.default_rng(0)
    mj = mujoco.MjModel.from_xml_path(str(XML_MODE_B_PATH))
    kid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_KEY, "stand")
    q_stand = mj.key_qpos[kid].astype(np.float32)  # wxyz
    q = np.tile(q_stand, (W, 1))
    q[:, 2] += (0.005 * rng.standard_normal(W)).astype(np.float32)
    q[:, 7:] += (0.03 * rng.standard_normal((W, 29))).astype(np.float32)
    q[:, 3:7] = normalize_quat_wxyz(q[:, 3:7]).astype(np.float32)
    v = (0.05 * rng.standard_normal((W, 35))).astype(np.float32)
    u = q[:, 7:].copy()
    return q, v, u


def _make_mf_s0_dyn_wxyz(W: int, mf_npz: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact same dynamic locomotion corpus as bench/bench_compare.py."""
    if not mf_npz.exists():
        raise FileNotFoundError(f"mf_s0_dyn fixture not found: {mf_npz}")
    mf = np.load(str(mf_npz))
    q_base = mf["out_qpos"].astype(np.float32)  # wxyz, (4096, 36)
    v_base = mf["out_qvel"].astype(np.float32)  # (4096, 35)
    n_src = q_base.shape[0]
    reps = (W + n_src - 1) // n_src
    q = np.tile(q_base, (reps, 1))[:W].copy()
    q[:, 3:7] = normalize_quat_wxyz(q[:, 3:7]).astype(np.float32)
    v = np.tile(v_base, (reps, 1))[:W].copy()
    u = q[:, 7:].copy()
    return q, v, u


def _make_bones_seed_dyn_wxyz(W: int, bones_pt: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample diverse active dynamic states deterministically (seed=0) from bones_seed_compact.pt.

    bones_seed_compact.pt['ref'] layout (47.34M x 71 float16):
      [0:3]   root_pos (world)
      [3:7]   root_quat (wxyz)
      [7:36]  joint_pos (29 DoFs, MuJoCo G1 order)
      [36:39] root_lin_vel (world)
      [39:42] root_ang_vel (world -> rotated via R(q)^T into body-frame qvel[3:6])
      [42:71] joint_vel (29 DoFs)
    """
    import torch

    rng = np.random.default_rng(0)
    data = torch.load(str(bones_pt), map_location="cpu", weights_only=False)
    ref = data["ref"]
    n_total = int(ref.shape[0])

    # Build clip-end mask on a uniform stride across the entire library (all 129k clips)
    n_scan = min(n_total - 1, max(400_000, W * 12))
    scan_idx = np.linspace(0, n_total - 2, n_scan, dtype=np.int64)
    cand = ref[scan_idx].float().numpy()

    finite = np.isfinite(cand).all(axis=1)
    qnorm = np.linalg.norm(cand[:, 3:7], axis=1)
    z = cand[:, 2]
    valid = finite & (qnorm > 0.9) & (z >= 0.25) & (z <= 1.60)
    valid_pos = np.nonzero(valid)[0]
    cand_v = cand[valid_pos]
    idx_v = scan_idx[valid_pos]

    v_lin = np.linalg.norm(cand_v[:, 36:39], axis=1)
    v_ang = np.linalg.norm(cand_v[:, 39:42], axis=1)
    v_jnt = np.linalg.norm(cand_v[:, 42:71], axis=1)
    z_v = cand_v[:, 2]

    # Stratified sampling across 4 diverse dynamic regimes:
    #   35% high linear speed (running/sprinting/lunging)
    #   25% high angular velocity (turns/spins)
    #   20% contacts/crouches (z < 0.68) & jumps/leaps (z > 0.80)
    #   20% high joint velocity (kicks/swings/acrobatics)
    b_lin = np.nonzero(v_lin >= np.percentile(v_lin, 75))[0]
    b_ang = np.nonzero(v_ang >= np.percentile(v_ang, 75))[0]
    b_ext_z = np.nonzero((z_v < 0.68) | (z_v > 0.80))[0]
    b_jnt = np.nonzero(v_jnt >= np.percentile(v_jnt, 75))[0]

    n1 = int(round(0.35 * W))
    n2 = int(round(0.25 * W))
    n3 = int(round(0.20 * W))
    n4 = W - (n1 + n2 + n3)

    picked_parts = []
    for bucket, cnt in ((b_lin, n1), (b_ang, n2), (b_ext_z, n3), (b_jnt, n4)):
        if bucket.size == 0:
            bucket = np.arange(cand_v.shape[0])
        replace = bucket.size < cnt
        picked_parts.append(rng.choice(bucket, size=cnt, replace=replace))

    picked_local = np.concatenate(picked_parts, axis=0)
    rng.shuffle(picked_local)
    sel = cand_v[picked_local].astype(np.float64)
    sel_global_idx = idx_v[picked_local]

    # Build q_wxyz (unit quaternion) and body-frame qvel
    q_wxyz = sel[:, 0:36].copy()
    q_wxyz[:, 3:7] = normalize_quat_wxyz(q_wxyz[:, 3:7])

    v_body = sel[:, 36:71].copy()
    v_body[:, 3:6] = world_to_body_angvel_wxyz(q_wxyz[:, 3:7], sel[:, 39:42])

    # Actuator setpoint u: use next frame's joint pos if inside same clip (small delta),
    # else hold current frame's joint pos.
    next_rows = ref[sel_global_idx + 1].float().numpy().astype(np.float64)
    pos_jump = np.linalg.norm(next_rows[:, 0:3] - sel[:, 0:3], axis=1)
    jnt_jump = np.max(np.abs(next_rows[:, 7:36] - sel[:, 7:36]), axis=1)
    same_clip = np.isfinite(next_rows).all(axis=1) & (pos_jump < 0.25) & (jnt_jump < 0.5)
    u = np.where(same_clip[:, None], next_rows[:, 7:36], q_wxyz[:, 7:36])

    del data, ref
    return q_wxyz.astype(np.float32), v_body.astype(np.float32), u.astype(np.float32)


def build_corpus_cache(
    cache_path: Path,
    corpora: list[str],
    max_w: int,
    *,
    mf_npz: Path,
    bones_pt: Path | None,
) -> dict[str, dict[str, float]]:
    """Pre-extract all requested corpora once into a compact NPZ shared by all workers."""
    arrays: dict[str, np.ndarray] = {}
    summary: dict[str, dict[str, float]] = {}
    for corpus in corpora:
        t0 = time.perf_counter()
        if corpus == "stand_noisy":
            q, v, u = _make_stand_noisy_wxyz(max_w)
        elif corpus == "mf_s0_dyn":
            q, v, u = _make_mf_s0_dyn_wxyz(max_w, mf_npz)
        elif corpus == "bones_seed_dyn":
            if bones_pt is None:
                raise FileNotFoundError(
                    "bones_seed_dyn requested but bones_seed_compact.pt not found. Pass --bones-pt <path>."
                )
            q, v, u = _make_bones_seed_dyn_wxyz(max_w, bones_pt)
        else:
            raise ValueError(f"Unknown corpus: {corpus}")

        arrays[f"{corpus}__q"] = q
        arrays[f"{corpus}__v"] = v
        arrays[f"{corpus}__u"] = u
        vlin = np.linalg.norm(v[:, 0:3], axis=1)
        vang = np.linalg.norm(v[:, 3:6], axis=1)
        summary[corpus] = {
            "pool_size": int(max_w),
            "extract_s": round(time.perf_counter() - t0, 3),
            "root_z_mean": round(float(np.mean(q[:, 2])), 4),
            "root_z_p05": round(float(np.percentile(q[:, 2], 5)), 4),
            "root_z_p95": round(float(np.percentile(q[:, 2], 95)), 4),
            "vlin_mean": round(float(np.mean(vlin)), 4),
            "vlin_p95": round(float(np.percentile(vlin, 95)), 4),
            "vang_mean": round(float(np.mean(vang)), 4),
            "vang_p95": round(float(np.percentile(vang, 95)), 4),
        }
    np.savez(str(cache_path), **arrays)
    return summary


def load_corpus_slice(
    corpus: str,
    W: int,
    *,
    corpus_cache: str | None = None,
    mf_npz: Path = DEFAULT_MF_PATH,
    bones_pt: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if corpus_cache and Path(corpus_cache).exists():
        with np.load(corpus_cache) as npz:
            q = npz[f"{corpus}__q"][:W].astype(np.float32, copy=True)
            v = npz[f"{corpus}__v"][:W].astype(np.float32, copy=True)
            u = npz[f"{corpus}__u"][:W].astype(np.float32, copy=True)
            if q.shape[0] < W:
                raise ValueError(f"Corpus cache for {corpus} has only {q.shape[0]} < {W} worlds")
            return q, v, u
    if corpus == "stand_noisy":
        return _make_stand_noisy_wxyz(W)
    if corpus == "mf_s0_dyn":
        return _make_mf_s0_dyn_wxyz(W, mf_npz)
    if corpus == "bones_seed_dyn":
        bp = resolve_bones_pt(str(bones_pt) if bones_pt else None)
        if bp is None:
            raise FileNotFoundError("bones_seed_compact.pt not found")
        return _make_bones_seed_dyn_wxyz(W, bp)
    raise ValueError(f"Unknown corpus: {corpus}")


# ---------------------------------------------------------------------------
# Derived Throughput Metrics
# ---------------------------------------------------------------------------

def compute_throughput_metrics(W: int, ms: float | None) -> tuple[float | None, float | None]:
    """Return (Msteps_per_wall_s, sim_hours_per_wall_s) for a 20 ms control step."""
    if ms is None or ms <= 0.0 or not math.isfinite(ms):
        return None, None
    steps_per_s = float(W) / (float(ms) * 1e-3)
    msteps_s = steps_per_s / 1e6
    sim_hr_s = (steps_per_s * CONTROL_DT) / 3600.0
    return msteps_s, sim_hr_s


# ---------------------------------------------------------------------------
# Isolated Benchmark Workers (1 subprocess per (engine, corpus, W, run_idx))
# ---------------------------------------------------------------------------

def _worker_g1cuda(
    *,
    engine: str,
    q_wxyz: np.ndarray,
    v_np: np.ndarray,
    u_np: np.ndarray,
    warmup: int,
    iters: int,
    model_variant: str,
    vram_mon: ProcessVRAMMonitor,
) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    import torch
    from g1cuda import G1CudaSim

    W = int(q_wxyz.shape[0])
    substeps = 4 if engine == "g1cuda_4x5ms" else 2
    dt_step = 0.005 if engine == "g1cuda_4x5ms" else 0.010
    baked_path = BAKED_MJLAB_PATH if model_variant == "mjlab" else BAKED_MODE_B_PATH
    floor_fric = 1.0 if model_variant == "mjlab" else 0.3

    gpu_info = query_gpu_static_info()
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 3)
    cuda_ver = str(torch.version.cuda or gpu_info.get("cuda_driver_version") or "unknown")

    def time_cuda(fn) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        return float(np.median(ts)), float(np.min(ts))

    q_xyzw = wxyz_to_xyzw(q_wxyz)
    vram_mon.start_polling()
    torch.cuda.reset_peak_memory_stats()

    # ---------------- Phase 1: Forward-only (no tape, no grad buffers) ----------------
    t_cold_0 = time.perf_counter()
    q0 = torch.from_numpy(q_xyzw).cuda()
    v0 = torch.from_numpy(v_np).cuda()
    u0 = torch.from_numpy(u_np).cuda()
    sim = G1CudaSim(
        W,
        substeps=substeps,
        dt=dt_step,
        max_iterations=12,
        floor_friction=floor_fric,
        use_implicit_stiffness=True,
        warm_start=True,
        fwd_wpb=1,
        adj_wpb=1,
        model_path=baked_path,
    )
    qo = torch.empty_like(q0)
    vo = torch.empty_like(v0)

    # First warmup seeds warm-start + compiles/loads CUDA module
    sim.step_into(q0, v0, u0, qo, vo, record_tape=False)
    torch.cuda.synchronize()

    # Capture forward CUDA Graph
    g_fwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fwd):
        sim.step_into(q0, v0, u0, qo, vo, record_tape=False)
    torch.cuda.synchronize()
    cold_compile_s = time.perf_counter() - t_cold_0

    fwd_graph_med, fwd_graph_min = time_cuda(lambda: g_fwd.replay())
    fwd_eager_med, fwd_eager_min = time_cuda(lambda: sim.step_into(q0, v0, u0, qo, vo, record_tape=False))
    mean_iters = float(sim.last_iters.float().mean().item())
    failed_worlds = int(sim.failed_mask.sum().item())

    torch.cuda.synchronize()
    vram_mon.sample()
    fwd_alloc_vram_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    fwd_reserved_vram_gb = float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3)
    fwd_peak_vram_gb = max(vram_mon.peak_gb, fwd_reserved_vram_gb)

    fwd_msteps, fwd_sim_hr = compute_throughput_metrics(W, fwd_graph_med)
    result: dict[str, Any] = {
        "status": "OK",
        "engine": engine,
        "substeps": substeps,
        "dt": dt_step,
        "world": W,
        "gpu_name": gpu_name,
        "gpu_vram_total_gb": total_vram_gb,
        "engine_version": f"g1cuda (torch {torch.__version__}, tape={sim.tape_bytes_per_substep}B/sub)",
        "cuda_version": cuda_ver,
        "tape_bytes_per_substep": int(sim.tape_bytes_per_substep),
        "cold_compile_s": cold_compile_s,
        "fwd_ms": fwd_graph_med,
        "fwd_min_ms": fwd_graph_min,
        "fwd_eager_ms": fwd_eager_med,
        "throughput_Msteps_s": fwd_msteps,
        "sim_hours_per_wall_s": fwd_sim_hr,
        "fwd_peak_vram_gb": fwd_peak_vram_gb,
        "fwd_alloc_vram_gb": fwd_alloc_vram_gb,
        "mean_newton_iters": mean_iters,
        "failed_worlds": failed_worlds,
        "backward_supported": True,
        "backward_note": None,
    }

    # ---------------- Phase 2: Differentiable (fwd_tape, bwd, full VJP) ----------------
    try:
        t_vjp_cold_0 = time.perf_counter()
        tape = torch.empty((substeps, W, sim.tape_bytes_per_substep), dtype=torch.uint8, device="cuda")
        torch.manual_seed(1)
        gqo = torch.randn_like(q0)
        gvo = torch.randn_like(v0)
        gqi = torch.empty_like(q0)
        gvi = torch.empty_like(v0)
        gu = torch.empty_like(u0)

        # Warmup eager before graph capture
        sim.step_into(q0, v0, u0, qo, vo, record_tape=True, tape_u8=tape)
        sim.adjoint_into(tape, u0, gqo, gvo, gqi, gvi, gu)
        torch.cuda.synchronize()

        g_fwd_tape = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fwd_tape):
            sim.step_into(q0, v0, u0, qo, vo, record_tape=True, tape_u8=tape)

        g_bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bwd):
            sim.adjoint_into(tape, u0, gqo, gvo, gqi, gvi, gu)

        g_vjp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_vjp):
            sim.step_into(q0, v0, u0, qo, vo, record_tape=True, tape_u8=tape)
            sim.adjoint_into(tape, u0, gqo, gvo, gqi, gvi, gu)
        torch.cuda.synchronize()
        vjp_cold_compile_s = time.perf_counter() - t_vjp_cold_0

        fwd_tp_med, fwd_tp_min = time_cuda(lambda: g_fwd_tape.replay())
        bwd_med, bwd_min = time_cuda(lambda: g_bwd.replay())
        vjp_med, vjp_min = time_cuda(lambda: g_vjp.replay())

        # Also check PyTorch autograd overhead
        def run_autograd() -> None:
            qa = q0.detach().requires_grad_(True)
            va = v0.detach().requires_grad_(True)
            ua = u0.detach().requires_grad_(True)
            qn, vn = sim.step(qa, va, ua)
            torch.autograd.backward((qn, vn), (gqo, gvo))

        ag_med, _ = time_cuda(run_autograd)

        torch.cuda.synchronize()
        vram_mon.sample()
        vjp_alloc_vram_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
        vjp_reserved_vram_gb = float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3)
        vjp_peak_vram_gb = max(vram_mon.peak_gb, vjp_reserved_vram_gb)
        vjp_msteps, vjp_sim_hr = compute_throughput_metrics(W, vjp_med)

        result.update({
            "vjp_cold_compile_s": vjp_cold_compile_s,
            "fwd_tape_ms": fwd_tp_med,
            "fwd_tape_min_ms": fwd_tp_min,
            "bwd_ms": bwd_med,
            "bwd_min_ms": bwd_min,
            "vjp_ms": vjp_med,
            "vjp_min_ms": vjp_min,
            "autograd_vjp_ms": ag_med,
            "vjp_throughput_Msteps_s": vjp_msteps,
            "vjp_sim_hours_per_wall_s": vjp_sim_hr,
            "vjp_peak_vram_gb": vjp_peak_vram_gb,
            "vjp_alloc_vram_gb": vjp_alloc_vram_gb,
            "peak_vram_gb": {"fwd": fwd_peak_vram_gb, "vjp": vjp_peak_vram_gb},
        })
    except Exception as exc:
        if is_oom_message(f"{type(exc).__name__}: {exc}"):
            vram_mon.sample()
            result.update({
                "status": "PARTIAL_VJP_OOM",
                "vjp_status": "OOM",
                "oom_stage": "vjp",
                "oom_vram_gb": max(vram_mon.peak_gb, float(torch.cuda.max_memory_reserved()) / (1024.0 ** 3)),
                "oom_error": f"{type(exc).__name__}: {exc}"[:300],
                "fwd_tape_ms": None,
                "bwd_ms": None,
                "vjp_ms": None,
                "vjp_throughput_Msteps_s": None,
                "vjp_sim_hours_per_wall_s": None,
                "vjp_peak_vram_gb": None,
                "vjp_alloc_vram_gb": None,
                "peak_vram_gb": {"fwd": fwd_peak_vram_gb, "vjp": None},
            })
        else:
            raise
    return result


def _worker_mjwarp(
    *,
    q_wxyz: np.ndarray,
    v_np: np.ndarray,
    u_np: np.ndarray,
    warmup: int,
    iters: int,
    model_variant: str,
    xml_override: str | None,
    vram_mon: ProcessVRAMMonitor,
) -> dict[str, Any]:
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    W = int(q_wxyz.shape[0])
    gpu_info = query_gpu_static_info()
    cuda_ver = gpu_info.get("cuda_driver_version") or "unknown"
    try:
        import torch

        if torch.version.cuda:
            cuda_ver = str(torch.version.cuda)
    except Exception:
        pass

    vram_mon.start_polling()
    t_cold_0 = time.perf_counter()
    wp.init()
    mjm, model_src = build_mujoco_model(model_variant, xml_override, iterations=10, ls_iterations=10, dt=0.005)
    m = mjw.put_model(mjm)
    if hasattr(m.opt, "warn_overflow"):
        m.opt.warn_overflow = 0
    d = mjw.make_data(mjm, nworld=W, nconmax=48, njmax=192)
    q_wp = wp.array(q_wxyz, dtype=wp.float32)
    v_wp = wp.array(v_np, dtype=wp.float32)
    u_wp = wp.array(u_np, dtype=wp.float32)

    # Eager warmup compiles Warp kernels & seeds warm-start
    wp.copy(d.qpos, q_wp)
    wp.copy(d.qvel, v_wp)
    wp.copy(d.ctrl, u_wp)
    for _ in range(4):
        mjw.step(m, d)
    wp.synchronize()

    # CUDA Graph capture for 1 control step (4 x 5 ms)
    with wp.ScopedCapture() as capture:
        wp.copy(d.qpos, q_wp)
        wp.copy(d.qvel, v_wp)
        wp.copy(d.ctrl, u_wp)
        for _ in range(4):
            mjw.step(m, d)
    graph = capture.graph
    wp.synchronize()
    cold_compile_s = time.perf_counter() - t_cold_0

    for _ in range(warmup):
        wp.capture_launch(graph)
    wp.synchronize()

    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        wp.capture_launch(graph)
        wp.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)

    vram_mon.sample()
    wp_alloc_gb = 0.0
    if hasattr(wp, "get_mempool_used_mem_high"):
        try:
            wp_alloc_gb = float(wp.get_mempool_used_mem_high()) / (1024.0 ** 3)
        except Exception:
            wp_alloc_gb = 0.0
    fwd_peak_vram_gb = max(vram_mon.peak_gb, wp_alloc_gb)

    fwd_med = float(np.median(ts))
    fwd_min = float(np.min(ts))
    fwd_msteps, fwd_sim_hr = compute_throughput_metrics(W, fwd_med)

    dev = wp.get_cuda_device()
    gpu_name = getattr(dev, "name", None) or gpu_info["gpu_name"]
    total_vram_gb = gpu_info["gpu_vram_total_gb"]
    if total_vram_gb is None and hasattr(dev, "total_memory"):
        total_vram_gb = round(float(dev.total_memory) / (1024.0 ** 3), 3)

    return {
        "status": "OK",
        "engine": "mjwarp_4x5ms",
        "substeps": 4,
        "dt": 0.005,
        "world": W,
        "model_source": model_src,
        "gpu_name": str(gpu_name),
        "gpu_vram_total_gb": total_vram_gb,
        "engine_version": f"mujoco_warp {getattr(mjw, '__version__', 'unknown')} (warp {wp.__version__}, mujoco {mujoco.__version__})",
        "cuda_version": cuda_ver,
        "cold_compile_s": cold_compile_s,
        "vjp_cold_compile_s": None,
        "fwd_ms": fwd_med,
        "fwd_min_ms": fwd_min,
        "fwd_tape_ms": None,
        "bwd_ms": None,
        "vjp_ms": None,
        "throughput_Msteps_s": fwd_msteps,
        "sim_hours_per_wall_s": fwd_sim_hr,
        "vjp_throughput_Msteps_s": None,
        "vjp_sim_hours_per_wall_s": None,
        "fwd_peak_vram_gb": fwd_peak_vram_gb,
        "vjp_peak_vram_gb": None,
        "fwd_alloc_vram_gb": wp_alloc_gb,
        "vjp_alloc_vram_gb": None,
        "peak_vram_gb": {"fwd": fwd_peak_vram_gb, "vjp": None},
        "backward_supported": False,
        "backward_note": MJWARP_BACKWARD_NOTE,
    }


def _worker_nabla(
    *,
    q_wxyz: np.ndarray,
    v_np: np.ndarray,
    u_np: np.ndarray,
    warmup: int,
    iters: int,
    model_variant: str,
    vram_mon: ProcessVRAMMonitor,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import nablaengine
    import nablaengine.jax_ffi as jffi

    W = int(q_wxyz.shape[0])
    gpu_info = query_gpu_static_info()
    cuda_ver = gpu_info.get("cuda_driver_version") or "unknown"
    try:
        from jaxlib import version as jv  # type: ignore

        if hasattr(jv, "__cuda_version__"):
            cuda_ver = str(jv.__cuda_version__)
    except Exception:
        pass

    dev = jax.devices()[0]
    floor_fric = 1.0 if model_variant == "mjlab" else 0.6

    def jax_peak_gb() -> tuple[float, float]:
        try:
            st = dev.memory_stats() or {}
            in_use = float(st.get("peak_bytes_in_use", 0)) / (1024.0 ** 3)
            pool = float(st.get("peak_pool_bytes", st.get("peak_bytes_in_use", 0))) / (1024.0 ** 3)
            return in_use, max(in_use, pool)
        except Exception:
            return 0.0, 0.0

    def time_jax(fn) -> tuple[float, float]:
        for _ in range(warmup):
            res = fn()
            jax.block_until_ready(res)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            res = fn()
            jax.block_until_ready(res)
            ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts)), float(np.min(ts))

    vram_mon.start_polling()

    # ---------------- Phase 1: Forward-only ----------------
    t_cold_0 = time.perf_counter()
    jffi.init()
    tape_bytes = int(jffi.tape_bytes(1, 1))
    q = jnp.asarray(q_wxyz)
    v = jnp.asarray(v_np)
    u = jnp.asarray(u_np)
    warm = jnp.zeros((W, 35), dtype=jnp.float32)
    fric = jnp.full((W,), floor_fric, dtype=jnp.float32)
    com = jnp.zeros((W, 3), dtype=jnp.float32)

    @jax.jit
    def f_fwd(q_, v_, warm_, u_, fric_, com_):
        return jffi.step(q_, v_, warm_, u_, fric_, com_, iterations=10, substeps=4, clamp_kv=1, normal=0)

    # First compiled run seeds warm-start + compiles XLA graph
    _, _, warm_seeded = f_fwd(q, v, warm, u, fric, com)
    jax.block_until_ready(warm_seeded)
    cold_compile_s = time.perf_counter() - t_cold_0

    fwd_med, fwd_min = time_jax(lambda: f_fwd(q, v, warm_seeded, u, fric, com))
    vram_mon.sample()
    fwd_alloc_gb, fwd_pool_gb = jax_peak_gb()
    fwd_peak_vram_gb = max(vram_mon.peak_gb, fwd_pool_gb)
    fwd_msteps, fwd_sim_hr = compute_throughput_metrics(W, fwd_med)

    result: dict[str, Any] = {
        "status": "OK",
        "engine": "nabla_4x5ms",
        "substeps": 4,
        "dt": 0.005,
        "world": W,
        "gpu_name": gpu_info["gpu_name"],
        "gpu_vram_total_gb": gpu_info["gpu_vram_total_gb"],
        "engine_version": f"nablaengine {getattr(nablaengine, '__version__', 'unknown')} (jax {jax.__version__}, tape={tape_bytes}B/sub)",
        "cuda_version": cuda_ver,
        "tape_bytes_per_substep": tape_bytes,
        "cold_compile_s": cold_compile_s,
        "fwd_ms": fwd_med,
        "fwd_min_ms": fwd_min,
        "throughput_Msteps_s": fwd_msteps,
        "sim_hours_per_wall_s": fwd_sim_hr,
        "fwd_peak_vram_gb": fwd_peak_vram_gb,
        "fwd_alloc_vram_gb": fwd_alloc_gb,
        "backward_supported": True,
        "backward_note": None,
    }

    # ---------------- Phase 2: Differentiable (fwd_tape, bwd, full VJP) ----------------
    try:
        t_vjp_cold_0 = time.perf_counter()
        rng_cot = np.random.default_rng(1)
        gq = jnp.asarray(rng_cot.standard_normal((W, 36)).astype(np.float32))
        gv = jnp.asarray(rng_cot.standard_normal((W, 35)).astype(np.float32))

        @jax.jit
        def f_fwd_tp(q_, v_, warm_, u_, fric_, com_):
            return jffi.forward(q_, v_, warm_, u_, fric_, com_, iterations=10, substeps=4, tape=True)

        @jax.jit
        def f_bwd(tape_, fric_, com_, gq_, gv_):
            return jffi.backward(tape_, fric_, com_, gq_, gv_, substeps=4, clamp_kv=1, normal=0)

        @jax.jit
        def f_vjp(q_, v_, warm_, u_, fric_, com_, gq_, gv_):
            def _s(q_i, v_i, u_i):
                qn, vn, _ = jffi.step(
                    q_i, v_i, warm_, u_i, fric_, com_, iterations=10, substeps=4, clamp_kv=1, normal=0
                )
                return qn, vn

            _, pullback = jax.vjp(_s, q_, v_, u_)
            return pullback((gq_, gv_))

        tape_res = f_fwd_tp(q, v, warm_seeded, u, fric, com)
        jax.block_until_ready(tape_res)
        tape_arr = tape_res[-1]
        jax.block_until_ready(f_bwd(tape_arr, fric, com, gq, gv))
        jax.block_until_ready(f_vjp(q, v, warm_seeded, u, fric, com, gq, gv))
        vjp_cold_compile_s = time.perf_counter() - t_vjp_cold_0

        fwd_tp_med, fwd_tp_min = time_jax(lambda: f_fwd_tp(q, v, warm_seeded, u, fric, com))
        bwd_med, bwd_min = time_jax(lambda: f_bwd(tape_arr, fric, com, gq, gv))
        vjp_med, vjp_min = time_jax(lambda: f_vjp(q, v, warm_seeded, u, fric, com, gq, gv))

        vram_mon.sample()
        vjp_alloc_gb, vjp_pool_gb = jax_peak_gb()
        vjp_peak_vram_gb = max(vram_mon.peak_gb, vjp_pool_gb)
        vjp_msteps, vjp_sim_hr = compute_throughput_metrics(W, vjp_med)

        result.update({
            "vjp_cold_compile_s": vjp_cold_compile_s,
            "fwd_tape_ms": fwd_tp_med,
            "fwd_tape_min_ms": fwd_tp_min,
            "bwd_ms": bwd_med,
            "bwd_min_ms": bwd_min,
            "vjp_ms": vjp_med,
            "vjp_min_ms": vjp_min,
            "vjp_throughput_Msteps_s": vjp_msteps,
            "vjp_sim_hours_per_wall_s": vjp_sim_hr,
            "vjp_peak_vram_gb": vjp_peak_vram_gb,
            "vjp_alloc_vram_gb": vjp_alloc_gb,
            "peak_vram_gb": {"fwd": fwd_peak_vram_gb, "vjp": vjp_peak_vram_gb},
        })
    except Exception as exc:
        if is_oom_message(f"{type(exc).__name__}: {exc}"):
            vram_mon.sample()
            _, vjp_pool_gb = jax_peak_gb()
            result.update({
                "status": "PARTIAL_VJP_OOM",
                "vjp_status": "OOM",
                "oom_stage": "vjp",
                "oom_vram_gb": max(vram_mon.peak_gb, vjp_pool_gb),
                "oom_error": f"{type(exc).__name__}: {exc}"[:300],
                "fwd_tape_ms": None,
                "bwd_ms": None,
                "vjp_ms": None,
                "vjp_throughput_Msteps_s": None,
                "vjp_sim_hours_per_wall_s": None,
                "vjp_peak_vram_gb": None,
                "vjp_alloc_vram_gb": None,
                "peak_vram_gb": {"fwd": fwd_peak_vram_gb, "vjp": None},
            })
        else:
            raise
    return result


def _worker_motrixsim(
    *,
    q_wxyz: np.ndarray,
    v_np: np.ndarray,
    u_np: np.ndarray,
    warmup: int,
    iters: int,
    vram_mon: ProcessVRAMMonitor,
) -> dict[str, Any]:
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    try:
        import motrixsim
        import motrixsim.gpu as mg  # type: ignore
    except Exception as exc:
        return {
            "status": "UNAVAILABLE",
            "engine": "motrixsim_4x5ms",
            "error": f"motrixsim.gpu unavailable: {type(exc).__name__}: {exc}",
            "backward_supported": False,
            "backward_note": MOTRIX_BACKWARD_NOTE,
        }

    W = int(q_wxyz.shape[0])
    gpu_info = query_gpu_static_info()
    vram_mon.start_polling()

    t_cold_0 = time.perf_counter()
    m = mg.load_model(str(XML_MODE_B_PATH), max_contact_constraints=192)
    d = mg.SceneData(m, batch=W)
    q_xyzw = wxyz_to_xyzw(q_wxyz)
    q_wp = wp.array(q_xyzw, dtype=wp.float32)
    v_wp = wp.array(v_np, dtype=wp.float32)
    u_wp = wp.array(u_np, dtype=wp.float32)

    def reset_state() -> None:
        wp.copy(d.dof_pos, q_wp)
        wp.copy(d.dof_vel, v_wp)
        wp.copy(d.actuator_ctrls, u_wp)

    reset_state()
    for _ in range(4):
        mg.step(m, d)
    wp.synchronize()
    cold_compile_s = time.perf_counter() - t_cold_0

    for _ in range(max(warmup, 5)):
        reset_state()
        for _ in range(4):
            mg.step(m, d)
    wp.synchronize()

    n_run = min(iters, 20) if W >= 8192 else iters
    ts = []
    for _ in range(n_run):
        reset_state()
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(4):
            mg.step(m, d)
        wp.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)

    vram_mon.sample()
    wp_alloc_gb = float(wp.get_mempool_used_mem_high()) / (1024.0 ** 3) if hasattr(wp, "get_mempool_used_mem_high") else 0.0
    fwd_peak_vram_gb = max(vram_mon.peak_gb, wp_alloc_gb)
    fwd_med, fwd_min = float(np.median(ts)), float(np.min(ts))
    fwd_msteps, fwd_sim_hr = compute_throughput_metrics(W, fwd_med)

    return {
        "status": "OK",
        "engine": "motrixsim_4x5ms",
        "substeps": 4,
        "dt": 0.005,
        "world": W,
        "gpu_name": gpu_info["gpu_name"],
        "gpu_vram_total_gb": gpu_info["gpu_vram_total_gb"],
        "engine_version": f"motrixsim-gpu {getattr(motrixsim, '__version__', 'unknown')} (warp {wp.__version__})",
        "cuda_version": gpu_info.get("cuda_driver_version") or "unknown",
        "cold_compile_s": cold_compile_s,
        "vjp_cold_compile_s": None,
        "fwd_ms": fwd_med,
        "fwd_min_ms": fwd_min,
        "fwd_tape_ms": None,
        "bwd_ms": None,
        "vjp_ms": None,
        "throughput_Msteps_s": fwd_msteps,
        "sim_hours_per_wall_s": fwd_sim_hr,
        "vjp_throughput_Msteps_s": None,
        "vjp_sim_hours_per_wall_s": None,
        "fwd_peak_vram_gb": fwd_peak_vram_gb,
        "vjp_peak_vram_gb": None,
        "fwd_alloc_vram_gb": wp_alloc_gb,
        "vjp_alloc_vram_gb": None,
        "peak_vram_gb": {"fwd": fwd_peak_vram_gb, "vjp": None},
        "backward_supported": False,
        "backward_note": MOTRIX_BACKWARD_NOTE,
    }


def run_benchmark_worker(args: argparse.Namespace) -> None:
    """Isolated subprocess entrypoint for a single (engine, corpus, W, run_idx) cell."""
    vram_mon = ProcessVRAMMonitor()
    gpu_info = query_gpu_static_info()
    res: dict[str, Any]
    try:
        q_wxyz, v_np, u_np = load_corpus_slice(
            args.corpus,
            args.world,
            corpus_cache=args.corpus_cache,
            mf_npz=Path(args.mf_npz),
            bones_pt=Path(args.bones_pt) if args.bones_pt else None,
        )
        if args.engine in ("g1cuda_4x5ms", "g1cuda_2x10ms"):
            res = _worker_g1cuda(
                engine=args.engine,
                q_wxyz=q_wxyz,
                v_np=v_np,
                u_np=u_np,
                warmup=args.warmup,
                iters=args.iters,
                model_variant=args.model_variant,
                vram_mon=vram_mon,
            )
        elif args.engine == "mjwarp_4x5ms":
            res = _worker_mjwarp(
                q_wxyz=q_wxyz,
                v_np=v_np,
                u_np=u_np,
                warmup=args.warmup,
                iters=args.iters,
                model_variant=args.model_variant,
                xml_override=args.xml,
                vram_mon=vram_mon,
            )
        elif args.engine == "nabla_4x5ms":
            res = _worker_nabla(
                q_wxyz=q_wxyz,
                v_np=v_np,
                u_np=u_np,
                warmup=args.warmup,
                iters=args.iters,
                model_variant=args.model_variant,
                vram_mon=vram_mon,
            )
        elif args.engine == "motrixsim_4x5ms":
            res = _worker_motrixsim(
                q_wxyz=q_wxyz,
                v_np=v_np,
                u_np=u_np,
                warmup=args.warmup,
                iters=args.iters,
                vram_mon=vram_mon,
            )
        else:
            raise ValueError(f"Unsupported engine: {args.engine}")
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        vram_mon.sample()
        if is_oom_message(err_msg):
            res = {
                "status": "OOM",
                "engine": args.engine,
                "world": args.world,
                "oom_stage": "fwd",
                "oom_vram_gb": round(vram_mon.peak_gb, 3),
                "gpu_name": gpu_info["gpu_name"],
                "gpu_vram_total_gb": gpu_info["gpu_vram_total_gb"],
                "error": err_msg[:400],
            }
        else:
            res = {
                "status": "ERROR",
                "engine": args.engine,
                "world": args.world,
                "gpu_name": gpu_info["gpu_name"],
                "gpu_vram_total_gb": gpu_info["gpu_vram_total_gb"],
                "error": err_msg[:500],
            }
    finally:
        vram_mon.close()

    res["corpus"] = args.corpus
    res["run_idx"] = args.run_idx
    if args.result_file:
        Path(args.result_file).write_text(json.dumps(res))
    else:
        print(json.dumps(res), flush=True)


# ---------------------------------------------------------------------------
# Numerical Precision & Analytical Gradient Check (--accuracy)
# ---------------------------------------------------------------------------

def _body_xpos_batch(mj_model: Any, qpos_batch_wxyz: np.ndarray) -> np.ndarray:
    """Compute Float64 body xpos [W, nbody-1, 3] (all robot bodies 1..30) via mj_kinematics."""
    import mujoco

    W = qpos_batch_wxyz.shape[0]
    nb = mj_model.nbody - 1
    out = np.empty((W, nb, 3), dtype=np.float64)
    md = mujoco.MjData(mj_model)
    for i in range(W):
        md.qpos[:] = qpos_batch_wxyz[i]
        mujoco.mj_kinematics(mj_model, md)
        out[i] = md.xpos[1:]
    return out


def compute_mujoco_f64_reference(
    *,
    corpora: list[str],
    corpus_cache: Path,
    ref_npz_path: Path,
    n_traj: int,
    n_grad: int,
    horizons: tuple[int, ...] = (1, 10, 50),
    fd_eps: float = 1e-5,
    model_variant: str = "mjlab",
    xml_override: str | None = None,
) -> dict[str, Any]:
    """Compute Float64 CPU MuJoCo 1/10/50-step trajectories + central FD gradients."""
    import mujoco

    mj, model_src = build_mujoco_model(model_variant, xml_override, iterations=10, ls_iterations=10, dt=0.005)
    md = mujoco.MjData(mj)
    max_h = max(horizons)
    arrays: dict[str, np.ndarray] = {}

    for corpus in corpora:
        q0_f32, v0_f32, u0_f32 = load_corpus_slice(corpus, n_traj, corpus_cache=str(corpus_cache))
        q0 = q0_f32.astype(np.float64)
        v0 = v0_f32.astype(np.float64)
        u0 = u0_f32.astype(np.float64)
        q0[:, 3:7] = normalize_quat_wxyz(q0[:, 3:7])

        # 1. Forward trajectories at horizons (1, 10, 50)
        q_h = {h: np.empty((n_traj, 36), dtype=np.float64) for h in horizons}
        v_h = {h: np.empty((n_traj, 35), dtype=np.float64) for h in horizons}
        x_h = {h: np.empty((n_traj, mj.nbody - 1, 3), dtype=np.float64) for h in horizons}

        for i in range(n_traj):
            md.qpos[:] = q0[i]
            md.qvel[:] = v0[i]
            md.ctrl[:] = u0[i]
            md.qacc_warmstart[:] = 0.0
            for st in range(1, max_h + 1):
                for _ in range(4):
                    mujoco.mj_step(mj, md)
                if st in q_h:
                    q_h[st][i] = md.qpos
                    v_h[st][i] = md.qvel
                    mujoco.mj_kinematics(mj, md)
                    x_h[st][i] = md.xpos[1:]

        arrays[f"{corpus}__q0"] = q0
        arrays[f"{corpus}__v0"] = v0
        arrays[f"{corpus}__u0"] = u0
        for h in horizons:
            arrays[f"{corpus}__ref_q_{h}"] = q_h[h]
            arrays[f"{corpus}__ref_v_{h}"] = v_h[h]
            arrays[f"{corpus}__ref_x_{h}"] = x_h[h]

        # 2. Float64 central FD gradients for 1 control step (4 x 5 ms) on first n_grad states
        rng_cot = np.random.default_rng(12345 + (0 if corpus == "stand_noisy" else 1))
        cot_q = rng_cot.standard_normal((n_grad, 36)).astype(np.float64)
        cot_v = rng_cot.standard_normal((n_grad, 35)).astype(np.float64)
        arrays[f"{corpus}__cot_q"] = cot_q
        arrays[f"{corpus}__cot_v"] = cot_v

        def _mj_loss(qi: np.ndarray, vi: np.ndarray, ui: np.ndarray, cq: np.ndarray, cv: np.ndarray) -> float:
            md.qpos[:] = qi
            md.qvel[:] = vi
            md.ctrl[:] = ui
            md.qacc_warmstart[:] = 0.0
            for _ in range(4):
                mujoco.mj_step(mj, md)
            return float(np.dot(md.qpos, cq) + np.dot(md.qvel, cv))

        gq_fd = np.empty((n_grad, 36), dtype=np.float64)
        gv_fd = np.empty((n_grad, 35), dtype=np.float64)
        gu_fd = np.empty((n_grad, 29), dtype=np.float64)
        for i in range(n_grad):
            qi, vi, ui = q0[i], v0[i], u0[i]
            cqi, cvi = cot_q[i], cot_v[i]
            for d in range(36):
                qp = qi.copy()
                qm = qi.copy()
                qp[d] += fd_eps
                qm[d] -= fd_eps
                if 3 <= d < 7:
                    qp[3:7] /= np.linalg.norm(qp[3:7])
                    qm[3:7] /= np.linalg.norm(qm[3:7])
                gq_fd[i, d] = (_mj_loss(qp, vi, ui, cqi, cvi) - _mj_loss(qm, vi, ui, cqi, cvi)) / (2.0 * fd_eps)
            for d in range(35):
                vp = vi.copy()
                vm = vi.copy()
                vp[d] += fd_eps
                vm[d] -= fd_eps
                gv_fd[i, d] = (_mj_loss(qi, vp, ui, cqi, cvi) - _mj_loss(qi, vm, ui, cqi, cvi)) / (2.0 * fd_eps)
            for d in range(29):
                up = ui.copy()
                um = ui.copy()
                up[d] += fd_eps
                um[d] -= fd_eps
                gu_fd[i, d] = (_mj_loss(qi, vi, up, cqi, cvi) - _mj_loss(qi, vi, um, cqi, cvi)) / (2.0 * fd_eps)

        gq_fd = project_quat_tangent(gq_fd, q0[:n_grad])
        arrays[f"{corpus}__mj_gq"] = gq_fd
        arrays[f"{corpus}__mj_gv"] = gv_fd
        arrays[f"{corpus}__mj_gu"] = gu_fd

    np.savez(str(ref_npz_path), **arrays)
    return {"model_source": model_src, "n_traj": n_traj, "n_grad": n_grad, "fd_eps": fd_eps}


def _summarize_grad_pair(
    ga_q: np.ndarray,
    ga_v: np.ndarray,
    ga_u: np.ndarray,
    gr_q: np.ndarray,
    gr_v: np.ndarray,
    gr_u: np.ndarray,
) -> dict[str, dict[str, float]]:
    def _metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        num = np.linalg.norm(a - b, axis=1)
        den = np.maximum(np.linalg.norm(b, axis=1), 1e-8)
        rel = num / den
        cos_den = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
        cos = np.clip(np.sum(a * b, axis=1) / cos_den, -1.0, 1.0)
        return {
            "rel_l2_median": float(np.median(rel)),
            "rel_l2_mean": float(np.mean(rel)),
            "cos_median": float(np.median(cos)),
            "cos_mean": float(np.mean(cos)),
        }

    ga_all = np.concatenate([ga_q, ga_v, ga_u], axis=1)
    gr_all = np.concatenate([gr_q, gr_v, gr_u], axis=1)
    return {
        "all": _metrics(ga_all, gr_all),
        "q0": _metrics(ga_q, gr_q),
        "v0": _metrics(ga_v, gr_v),
        "ctrl": _metrics(ga_u, gr_u),
    }


def _summarize_traj_horizon(
    mj_model: Any,
    q_pred_wxyz: np.ndarray,
    v_pred: np.ndarray,
    q_ref_wxyz: np.ndarray,
    v_ref: np.ndarray,
    x_ref: np.ndarray,
    failed_worlds: int = 0,
) -> dict[str, Any]:
    q_p = align_quat_sign(q_pred_wxyz.astype(np.float64), q_ref_wxyz)
    q_p[:, 3:7] = normalize_quat_wxyz(q_p[:, 3:7])
    v_p = v_pred.astype(np.float64)

    qpos_l2 = np.linalg.norm(q_p - q_ref_wxyz, axis=1)
    qvel_l2 = np.linalg.norm(v_p - v_ref, axis=1)
    root_pos_mm = np.linalg.norm(q_p[:, :3] - q_ref_wxyz[:, :3], axis=1) * 1e3
    root_ori_deg = quat_geodesic_deg(q_p[:, 3:7], q_ref_wxyz[:, 3:7])

    x_pred = _body_xpos_batch(mj_model, q_p)
    body_pos_mm_per_world = np.mean(np.linalg.norm(x_pred - x_ref, axis=2), axis=1) * 1e3

    finite = np.isfinite(qpos_l2) & np.isfinite(qvel_l2) & np.isfinite(root_pos_mm)
    nonfinite = int(np.sum(~finite))
    if np.any(finite):
        qpos_l2 = qpos_l2[finite]
        qvel_l2 = qvel_l2[finite]
        root_pos_mm = root_pos_mm[finite]
        body_pos_mm_per_world = body_pos_mm_per_world[finite]
        root_ori_deg = root_ori_deg[finite]

    return {
        "qpos_l2_mean": float(np.mean(qpos_l2)),
        "qpos_l2_p95": float(np.percentile(qpos_l2, 95)),
        "qvel_l2_mean": float(np.mean(qvel_l2)),
        "qvel_l2_p95": float(np.percentile(qvel_l2, 95)),
        "root_pos_mm_mean": float(np.mean(root_pos_mm)),
        "root_pos_mm_p95": float(np.percentile(root_pos_mm, 95)),
        "body_pos_mm_mean": float(np.mean(body_pos_mm_per_world)),
        "body_pos_mm_p95": float(np.percentile(body_pos_mm_per_world, 95)),
        "root_ori_deg_mean": float(np.mean(root_ori_deg)),
        "root_ori_deg_p95": float(np.percentile(root_ori_deg, 95)),
        "failed_worlds": int(failed_worlds + nonfinite),
    }


def run_accuracy_worker(args: argparse.Namespace) -> None:
    """Isolated subprocess entrypoint evaluating 1/10/50-step forward parity + adjoint gradient check."""
    engine = args.engine
    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    horizons = (1, 10, 50)
    max_h = max(horizons)

    mj, _ = build_mujoco_model(args.model_variant, args.xml, iterations=10, ls_iterations=10, dt=0.005)
    ref_npz = np.load(args.ref_npz)
    eps_q, eps_v, eps_u = 1e-4, 1e-3, 1e-3
    eps_vec = np.array([eps_q] * 36 + [eps_v] * 35 + [eps_u] * 29, dtype=np.float64)
    eps_self_meta = {"q0": eps_q, "v0": eps_v, "ctrl": eps_u}

    out: dict[str, Any] = {
        "status": "OK",
        "engine": engine,
        "forward_parity": {},
        "adjoint_gradient": {},
    }

    if engine in ("g1cuda_4x5ms", "g1cuda_2x10ms"):
        sys.path.insert(0, str(ROOT))
        import torch
        from g1cuda import G1CudaSim

        substeps = 4 if engine == "g1cuda_4x5ms" else 2
        dt_step = 0.005 if engine == "g1cuda_4x5ms" else 0.010
        baked_path = BAKED_MJLAB_PATH if args.model_variant == "mjlab" else BAKED_MODE_B_PATH
        floor_fric = 1.0 if args.model_variant == "mjlab" else 0.3

        for corpus in corpora:
            q0 = ref_npz[f"{corpus}__q0"]
            v0 = ref_npz[f"{corpus}__v0"]
            u0 = ref_npz[f"{corpus}__u0"]
            W_tr = int(q0.shape[0])

            sim = G1CudaSim(
                W_tr,
                substeps=substeps,
                dt=dt_step,
                max_iterations=12,
                floor_friction=floor_fric,
                use_implicit_stiffness=True,
                warm_start=True,
                model_path=baked_path,
            )
            qt = torch.from_numpy(wxyz_to_xyzw(q0).astype(np.float32)).cuda()
            vt = torch.from_numpy(v0.astype(np.float32)).cuda()
            ut = torch.from_numpy(u0.astype(np.float32)).cuda()

            out["forward_parity"][corpus] = {}
            with torch.no_grad():
                for st in range(1, max_h + 1):
                    qt, vt = sim.step(qt, vt, ut, clear_ws=(st == 1))
                    if st in horizons:
                        q_pred_wxyz = xyzw_to_wxyz(qt.cpu().numpy())
                        v_pred = vt.cpu().numpy()
                        n_fail = int(sim.failed_mask.sum().item())
                        out["forward_parity"][corpus][str(st)] = _summarize_traj_horizon(
                            mj,
                            q_pred_wxyz,
                            v_pred,
                            ref_npz[f"{corpus}__ref_q_{st}"],
                            ref_npz[f"{corpus}__ref_v_{st}"],
                            ref_npz[f"{corpus}__ref_x_{st}"],
                            failed_worlds=n_fail,
                        )

            # Analytical adjoint gradient check on first W_g worlds
            cot_q = ref_npz[f"{corpus}__cot_q"]
            cot_v = ref_npz[f"{corpus}__cot_v"]
            W_g = int(cot_q.shape[0])
            qg0, vg0, ug0 = q0[:W_g], v0[:W_g], u0[:W_g]

            sim_g = G1CudaSim(
                W_g,
                substeps=substeps,
                dt=dt_step,
                max_iterations=24,
                solver_tol=1e-5,
                floor_friction=floor_fric,
                use_implicit_stiffness=True,
                warm_start=False,
                clamp_mode=1,
                model_path=baked_path,
            )
            qt_g = torch.from_numpy(wxyz_to_xyzw(qg0).astype(np.float32)).cuda().requires_grad_(True)
            vt_g = torch.from_numpy(vg0.astype(np.float32)).cuda().requires_grad_(True)
            ut_g = torch.from_numpy(ug0.astype(np.float32)).cuda().requires_grad_(True)
            cq_t = torch.from_numpy(wxyz_to_xyzw(cot_q).astype(np.float32)).cuda()
            cv_t = torch.from_numpy(cot_v.astype(np.float32)).cuda()
            qo_g, vo_g = sim_g.step(qt_g, vt_g, ut_g, clear_ws=True)
            ((qo_g * cq_t).sum() + (vo_g * cv_t).sum()).backward()
            ga_q = project_quat_tangent(xyzw_to_wxyz(qt_g.grad.cpu().numpy().astype(np.float64)), qg0)
            ga_v = vt_g.grad.cpu().numpy().astype(np.float64)
            ga_u = ut_g.grad.cpu().numpy().astype(np.float64)

            # Batched self-FD (100 dims x W_g in two GPU passes!)
            D = 36 + 35 + 29
            q_xyzw_g = wxyz_to_xyzw(qg0)
            qp = np.tile(q_xyzw_g, (D, 1))
            vp = np.tile(vg0, (D, 1))
            up = np.tile(ug0, (D, 1))
            qm, vm, um = qp.copy(), vp.copy(), up.copy()
            for d in range(36):
                qp[d * W_g : (d + 1) * W_g, d] += eps_q
                qm[d * W_g : (d + 1) * W_g, d] -= eps_q
                if 3 <= d < 7:
                    qp[d * W_g : (d + 1) * W_g, 3:7] /= np.linalg.norm(
                        qp[d * W_g : (d + 1) * W_g, 3:7], axis=1, keepdims=True
                    )
                    qm[d * W_g : (d + 1) * W_g, 3:7] /= np.linalg.norm(
                        qm[d * W_g : (d + 1) * W_g, 3:7], axis=1, keepdims=True
                    )
            for d in range(35):
                vp[(36 + d) * W_g : (37 + d) * W_g, d] += eps_v
                vm[(36 + d) * W_g : (37 + d) * W_g, d] -= eps_v
            for d in range(29):
                up[(71 + d) * W_g : (72 + d) * W_g, d] += eps_u
                um[(71 + d) * W_g : (72 + d) * W_g, d] -= eps_u

            sim_fd = G1CudaSim(
                D * W_g,
                substeps=substeps,
                dt=dt_step,
                max_iterations=24,
                solver_tol=1e-5,
                floor_friction=floor_fric,
                use_implicit_stiffness=True,
                warm_start=False,
                model_path=baked_path,
            )
            with torch.no_grad():
                qop, vop = sim_fd.step(
                    torch.from_numpy(qp.astype(np.float32)).cuda(),
                    torch.from_numpy(vp.astype(np.float32)).cuda(),
                    torch.from_numpy(up.astype(np.float32)).cuda(),
                    clear_ws=True,
                )
                qom, vom = sim_fd.step(
                    torch.from_numpy(qm.astype(np.float32)).cuda(),
                    torch.from_numpy(vm.astype(np.float32)).cuda(),
                    torch.from_numpy(um.astype(np.float32)).cuda(),
                    clear_ws=True,
                )
            dqo = (qop.cpu().numpy().astype(np.float64) - qom.cpu().numpy().astype(np.float64)).reshape(D, W_g, 36) / (
                2.0 * eps_vec[:, None, None]
            )
            dvo = (vop.cpu().numpy().astype(np.float64) - vom.cpu().numpy().astype(np.float64)).reshape(D, W_g, 35) / (
                2.0 * eps_vec[:, None, None]
            )
            cq_xyzw_np = wxyz_to_xyzw(cot_q)
            gfd = np.einsum("dwk,wk->wd", dqo, cq_xyzw_np) + np.einsum("dwk,wk->wd", dvo, cot_v)
            gfd_q = project_quat_tangent(xyzw_to_wxyz(gfd[:, :36]), qg0)
            gfd_v = gfd[:, 36:71]
            gfd_u = gfd[:, 71:]

            out["adjoint_gradient"][corpus] = {
                "vs_self_fd": {
                    "eps": eps_self_meta,
                    **_summarize_grad_pair(ga_q, ga_v, ga_u, gfd_q, gfd_v, gfd_u),
                },
                "vs_mujoco_f64_fd": {
                    "eps": 1e-5,
                    **_summarize_grad_pair(
                        ga_q,
                        ga_v,
                        ga_u,
                        ref_npz[f"{corpus}__mj_gq"],
                        ref_npz[f"{corpus}__mj_gv"],
                        ref_npz[f"{corpus}__mj_gu"],
                    ),
                },
            }

    elif engine == "mjwarp_4x5ms":
        import mujoco_warp as mjw
        import warp as wp

        wp.config.log_level = wp.LOG_WARNING
        wp.init()
        m_w = mjw.put_model(mj)
        if hasattr(m_w.opt, "warn_overflow"):
            m_w.opt.warn_overflow = 0

        for corpus in corpora:
            q0 = ref_npz[f"{corpus}__q0"]
            v0 = ref_npz[f"{corpus}__v0"]
            u0 = ref_npz[f"{corpus}__u0"]
            W_tr = int(q0.shape[0])

            d_w = mjw.make_data(mj, nworld=W_tr, nconmax=48, njmax=192)
            wp.copy(d_w.qpos, wp.array(q0.astype(np.float32), dtype=wp.float32))
            wp.copy(d_w.qvel, wp.array(v0.astype(np.float32), dtype=wp.float32))
            wp.copy(d_w.ctrl, wp.array(u0.astype(np.float32), dtype=wp.float32))

            out["forward_parity"][corpus] = {}
            for st in range(1, max_h + 1):
                for _ in range(4):
                    mjw.step(m_w, d_w)
                if st in horizons:
                    wp.synchronize()
                    out["forward_parity"][corpus][str(st)] = _summarize_traj_horizon(
                        mj,
                        d_w.qpos.numpy(),
                        d_w.qvel.numpy(),
                        ref_npz[f"{corpus}__ref_q_{st}"],
                        ref_npz[f"{corpus}__ref_v_{st}"],
                        ref_npz[f"{corpus}__ref_x_{st}"],
                    )
            out["adjoint_gradient"][corpus] = {
                "supported": False,
                "note": MJWARP_BACKWARD_NOTE,
            }

    elif engine == "nabla_4x5ms":
        import jax
        import jax.numpy as jnp
        import nablaengine.jax_ffi as jffi

        jffi.init()
        floor_fric = 1.0 if args.model_variant == "mjlab" else 0.6

        for corpus in corpora:
            q0 = ref_npz[f"{corpus}__q0"]
            v0 = ref_npz[f"{corpus}__v0"]
            u0 = ref_npz[f"{corpus}__u0"]
            W_tr = int(q0.shape[0])

            q_cur = jnp.asarray(q0.astype(np.float32))
            v_cur = jnp.asarray(v0.astype(np.float32))
            u_j = jnp.asarray(u0.astype(np.float32))
            warm = jnp.zeros((W_tr, 35), dtype=jnp.float32)
            fric = jnp.full((W_tr,), floor_fric, dtype=jnp.float32)
            com = jnp.zeros((W_tr, 3), dtype=jnp.float32)

            @jax.jit
            def _step_nb(q_, v_, w_, u_, f_, c_):
                return jffi.step(q_, v_, w_, u_, f_, c_, iterations=10, substeps=4, clamp_kv=1, normal=0)

            out["forward_parity"][corpus] = {}
            for st in range(1, max_h + 1):
                q_cur, v_cur, warm = _step_nb(q_cur, v_cur, warm, u_j, fric, com)
                if st in horizons:
                    jax.block_until_ready((q_cur, v_cur))
                    out["forward_parity"][corpus][str(st)] = _summarize_traj_horizon(
                        mj,
                        np.asarray(q_cur),
                        np.asarray(v_cur),
                        ref_npz[f"{corpus}__ref_q_{st}"],
                        ref_npz[f"{corpus}__ref_v_{st}"],
                        ref_npz[f"{corpus}__ref_x_{st}"],
                    )

            # Analytical adjoint gradient check
            cot_q = ref_npz[f"{corpus}__cot_q"]
            cot_v = ref_npz[f"{corpus}__cot_v"]
            W_g = int(cot_q.shape[0])
            qg0, vg0, ug0 = q0[:W_g], v0[:W_g], u0[:W_g]
            warm_g = jnp.zeros((W_g, 35), dtype=jnp.float32)
            fric_g = jnp.full((W_g,), floor_fric, dtype=jnp.float32)
            com_g = jnp.zeros((W_g, 3), dtype=jnp.float32)

            def _nb_s(q_, v_, u_):
                qn, vn, _ = jffi.step(
                    q_, v_, warm_g, u_, fric_g, com_g, iterations=10, substeps=4, clamp_kv=1, normal=0
                )
                return qn, vn

            _, pullback = jax.vjp(
                _nb_s,
                jnp.asarray(qg0.astype(np.float32)),
                jnp.asarray(vg0.astype(np.float32)),
                jnp.asarray(ug0.astype(np.float32)),
            )
            gq_j, gv_j, gu_j = pullback(
                (jnp.asarray(cot_q.astype(np.float32)), jnp.asarray(cot_v.astype(np.float32)))
            )
            jax.block_until_ready((gq_j, gv_j, gu_j))
            ga_q = project_quat_tangent(np.asarray(gq_j, dtype=np.float64), qg0)
            ga_v = np.asarray(gv_j, dtype=np.float64)
            ga_u = np.asarray(gu_j, dtype=np.float64)

            # Batched self-FD
            D = 36 + 35 + 29
            qp = np.tile(qg0, (D, 1))
            vp = np.tile(vg0, (D, 1))
            up = np.tile(ug0, (D, 1))
            qm, vm, um = qp.copy(), vp.copy(), up.copy()
            for d in range(36):
                qp[d * W_g : (d + 1) * W_g, d] += eps_q
                qm[d * W_g : (d + 1) * W_g, d] -= eps_q
                if 3 <= d < 7:
                    qp[d * W_g : (d + 1) * W_g, 3:7] /= np.linalg.norm(
                        qp[d * W_g : (d + 1) * W_g, 3:7], axis=1, keepdims=True
                    )
                    qm[d * W_g : (d + 1) * W_g, 3:7] /= np.linalg.norm(
                        qm[d * W_g : (d + 1) * W_g, 3:7], axis=1, keepdims=True
                    )
            for d in range(35):
                vp[(36 + d) * W_g : (37 + d) * W_g, d] += eps_v
                vm[(36 + d) * W_g : (37 + d) * W_g, d] -= eps_v
            for d in range(29):
                up[(71 + d) * W_g : (72 + d) * W_g, d] += eps_u
                um[(71 + d) * W_g : (72 + d) * W_g, d] -= eps_u

            warm_fd = jnp.zeros((D * W_g, 35), dtype=jnp.float32)
            fric_fd = jnp.full((D * W_g,), floor_fric, dtype=jnp.float32)
            com_fd = jnp.zeros((D * W_g, 3), dtype=jnp.float32)
            qop, vop, _ = jffi.step(
                jnp.asarray(qp.astype(np.float32)),
                jnp.asarray(vp.astype(np.float32)),
                warm_fd,
                jnp.asarray(up.astype(np.float32)),
                fric_fd,
                com_fd,
                iterations=10,
                substeps=4,
                clamp_kv=1,
                normal=0,
            )
            qom, vom, _ = jffi.step(
                jnp.asarray(qm.astype(np.float32)),
                jnp.asarray(vm.astype(np.float32)),
                warm_fd,
                jnp.asarray(um.astype(np.float32)),
                fric_fd,
                com_fd,
                iterations=10,
                substeps=4,
                clamp_kv=1,
                normal=0,
            )
            jax.block_until_ready((qop, vop, qom, vom))
            dqo = (np.asarray(qop, dtype=np.float64) - np.asarray(qom, dtype=np.float64)).reshape(D, W_g, 36) / (
                2.0 * eps_vec[:, None, None]
            )
            dvo = (np.asarray(vop, dtype=np.float64) - np.asarray(vom, dtype=np.float64)).reshape(D, W_g, 35) / (
                2.0 * eps_vec[:, None, None]
            )
            gfd = np.einsum("dwk,wk->wd", dqo, cot_q) + np.einsum("dwk,wk->wd", dvo, cot_v)
            gfd_q = project_quat_tangent(gfd[:, :36], qg0)
            gfd_v = gfd[:, 36:71]
            gfd_u = gfd[:, 71:]

            out["adjoint_gradient"][corpus] = {
                "vs_self_fd": {
                    "eps": eps_self_meta,
                    **_summarize_grad_pair(ga_q, ga_v, ga_u, gfd_q, gfd_v, gfd_u),
                },
                "vs_mujoco_f64_fd": {
                    "eps": 1e-5,
                    **_summarize_grad_pair(
                        ga_q,
                        ga_v,
                        ga_u,
                        ref_npz[f"{corpus}__mj_gq"],
                        ref_npz[f"{corpus}__mj_gv"],
                        ref_npz[f"{corpus}__mj_gu"],
                    ),
                },
            }

    else:
        out["status"] = "SKIPPED"
        out["note"] = f"Accuracy worker not implemented for {engine}"

    if args.result_file:
        Path(args.result_file).write_text(json.dumps(out))
    else:
        print(json.dumps(out), flush=True)


# ---------------------------------------------------------------------------
# Orchestrator: Subprocess Dispatch, Aggregation (Median + IQR), Reporting
# ---------------------------------------------------------------------------

def resolve_engine_python(engine: str, args: argparse.Namespace) -> str:
    if engine in ("g1cuda_4x5ms", "g1cuda_2x10ms"):
        if args.py_g1cuda:
            return args.py_g1cuda
        return sys.executable
    if engine == "mjwarp_4x5ms":
        if args.py_mjwarp:
            return args.py_mjwarp
        if args.py_g1cuda:
            return args.py_g1cuda
        return sys.executable
    if engine == "nabla_4x5ms":
        if args.py_nabla:
            return args.py_nabla
        for cand in (
            ROOT / "third_party" / "NablaMimic" / ".venv-gpu" / "bin" / "python",
            Path("/home/user/ws/locomotion/mbrl/Nabla/NablaMimic/.venv-gpu/bin/python"),
            Path("/home/user/ws/locomotion/mbrl/diffsim/Nabla/NablaMimic/.venv-gpu/bin/python"),
        ):
            if cand.exists():
                return str(cand)
        return sys.executable
    if engine == "motrixsim_4x5ms":
        return args.py_motrixsim or args.py_g1cuda or sys.executable
    raise ValueError(f"Unknown engine: {engine}")


def build_worker_env(engine: str, args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    if engine == "nabla_4x5ms":
        # Disable JAX 75% VRAM preallocation so Peak VRAM reflects true engine footprint
        # (empirically verified zero latency penalty on NablaEngine FFI).
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env.setdefault("JAX_TRACEBACK_FILTERING", "off")
    elif engine == "motrixsim_4x5ms":
        mpath = args.motrix_pythonpath or DEFAULT_MOTRIX_PYTHONPATH
        existing = [p for p in mpath.split(":") if p and Path(p).exists()]
        if existing:
            prev = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = ":".join(existing) + (":" + prev if prev else "")
    return env


def launch_isolated_worker(
    *,
    py: str,
    cmd_args: list[str],
    env: dict[str, str],
    result_file: Path,
    timeout_s: int,
    engine: str,
    world: int | None = None,
) -> dict[str, Any]:
    if result_file.exists():
        result_file.unlink()
    cmd = [py, str(Path(__file__).resolve()), *cmd_args, "--result-file", str(result_file)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "engine": engine, "world": world, "error": f"Timed out after {timeout_s}s"}

    if result_file.exists():
        try:
            return json.loads(result_file.read_text())
        except Exception as exc:
            return {
                "status": "ERROR",
                "engine": engine,
                "world": world,
                "error": f"Corrupt worker JSON: {exc}",
            }

    combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
    if is_oom_message(combined) or proc.returncode in (-9, 137):
        gpu_info = query_gpu_static_info()
        return {
            "status": "OOM",
            "engine": engine,
            "world": world,
            "oom_stage": "subprocess_killed",
            "oom_vram_gb": gpu_info.get("gpu_vram_total_gb"),
            "gpu_name": gpu_info.get("gpu_name"),
            "gpu_vram_total_gb": gpu_info.get("gpu_vram_total_gb"),
            "returncode": proc.returncode,
            "error": combined.strip()[-400:],
        }

    return {
        "status": "ERROR",
        "engine": engine,
        "world": world,
        "returncode": proc.returncode,
        "error": combined.strip()[-500:],
    }


def _agg_stat(vals: list[float]) -> dict[str, float] | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median": float(med),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
    }


def aggregate_runs(runs: list[dict[str, Any]], engine: str, corpus: str, W: int) -> dict[str, Any]:
    ok_runs = [r for r in runs if r.get("status") in ("OK", "PARTIAL_VJP_OOM")]
    oom_runs = [r for r in runs if r.get("status") == "OOM"]
    unavail_runs = [r for r in runs if r.get("status") == "UNAVAILABLE"]

    if not ok_runs:
        if oom_runs:
            oom_vrams = [r.get("oom_vram_gb") for r in oom_runs if r.get("oom_vram_gb") is not None]
            return {
                "status": "OOM",
                "engine": engine,
                "corpus": corpus,
                "world": W,
                "runs_ok": 0,
                "runs_total": len(runs),
                "oom_vram_gb": float(np.median(oom_vrams)) if oom_vrams else None,
                "gpu_name": oom_runs[0].get("gpu_name"),
                "gpu_vram_total_gb": oom_runs[0].get("gpu_vram_total_gb"),
                "error": oom_runs[0].get("error"),
                "runs_raw": runs,
            }
        if unavail_runs:
            return {
                "status": "UNAVAILABLE",
                "engine": engine,
                "corpus": corpus,
                "world": W,
                "runs_ok": 0,
                "runs_total": len(runs),
                "error": unavail_runs[0].get("error"),
                "runs_raw": runs,
            }
        return {
            "status": runs[0].get("status", "ERROR") if runs else "ERROR",
            "engine": engine,
            "corpus": corpus,
            "world": W,
            "runs_ok": 0,
            "runs_total": len(runs),
            "error": runs[0].get("error") if runs else "No runs",
            "runs_raw": runs,
        }

    metric_keys = (
        "cold_compile_s",
        "vjp_cold_compile_s",
        "fwd_ms",
        "fwd_min_ms",
        "fwd_eager_ms",
        "fwd_tape_ms",
        "bwd_ms",
        "vjp_ms",
        "autograd_vjp_ms",
        "throughput_Msteps_s",
        "sim_hours_per_wall_s",
        "vjp_throughput_Msteps_s",
        "vjp_sim_hours_per_wall_s",
        "fwd_peak_vram_gb",
        "vjp_peak_vram_gb",
        "fwd_alloc_vram_gb",
        "vjp_alloc_vram_gb",
        "mean_newton_iters",
    )
    stats: dict[str, Any] = {}
    for k in metric_keys:
        vals = [r[k] for r in ok_runs if r.get(k) is not None]
        st = _agg_stat(vals)
        if st is not None:
            stats[k] = st

    ref = ok_runs[0]
    any_partial_vjp_oom = any(r.get("status") == "PARTIAL_VJP_OOM" for r in ok_runs)
    status = "PARTIAL_VJP_OOM" if (any_partial_vjp_oom and "vjp_ms" not in stats) else "OK"

    def _med(k: str) -> float | None:
        return stats[k]["median"] if k in stats else None

    def _iqr(k: str) -> float | None:
        return stats[k]["iqr"] if k in stats else None

    agg: dict[str, Any] = {
        "status": status,
        "engine": engine,
        "corpus": corpus,
        "world": W,
        "runs_ok": len(ok_runs),
        "runs_total": len(runs),
        "cold_compile_s": _med("cold_compile_s"),
        "cold_compile_s_iqr": _iqr("cold_compile_s"),
        "vjp_cold_compile_s": _med("vjp_cold_compile_s"),
        "fwd_ms": _med("fwd_ms"),
        "fwd_ms_iqr": _iqr("fwd_ms"),
        "fwd_tape_ms": _med("fwd_tape_ms"),
        "fwd_tape_ms_iqr": _iqr("fwd_tape_ms"),
        "bwd_ms": _med("bwd_ms"),
        "bwd_ms_iqr": _iqr("bwd_ms"),
        "vjp_ms": _med("vjp_ms"),
        "vjp_ms_iqr": _iqr("vjp_ms"),
        "throughput_Msteps_s": _med("throughput_Msteps_s"),
        "throughput_Msteps_s_iqr": _iqr("throughput_Msteps_s"),
        "sim_hours_per_wall_s": _med("sim_hours_per_wall_s"),
        "sim_hours_per_wall_s_iqr": _iqr("sim_hours_per_wall_s"),
        "vjp_throughput_Msteps_s": _med("vjp_throughput_Msteps_s"),
        "vjp_throughput_Msteps_s_iqr": _iqr("vjp_throughput_Msteps_s"),
        "vjp_sim_hours_per_wall_s": _med("vjp_sim_hours_per_wall_s"),
        "vjp_sim_hours_per_wall_s_iqr": _iqr("vjp_sim_hours_per_wall_s"),
        "peak_vram_gb": {
            "fwd": _med("fwd_peak_vram_gb"),
            "vjp": _med("vjp_peak_vram_gb"),
        },
        "fwd_peak_vram_gb": _med("fwd_peak_vram_gb"),
        "fwd_peak_vram_gb_iqr": _iqr("fwd_peak_vram_gb"),
        "vjp_peak_vram_gb": _med("vjp_peak_vram_gb"),
        "vjp_peak_vram_gb_iqr": _iqr("vjp_peak_vram_gb"),
        "fwd_alloc_vram_gb": _med("fwd_alloc_vram_gb"),
        "vjp_alloc_vram_gb": _med("vjp_alloc_vram_gb"),
        "gpu_name": ref.get("gpu_name"),
        "gpu_vram_total_gb": ref.get("gpu_vram_total_gb"),
        "engine_version": ref.get("engine_version"),
        "cuda_version": ref.get("cuda_version"),
        "backward_supported": ref.get("backward_supported"),
        "backward_note": ref.get("backward_note"),
        "tape_bytes_per_substep": ref.get("tape_bytes_per_substep"),
        "stats": stats,
        "runs_raw": runs,
    }
    if status == "PARTIAL_VJP_OOM":
        vjp_oom_vrams = [r.get("oom_vram_gb") for r in ok_runs if r.get("oom_vram_gb") is not None]
        agg["vjp_status"] = "OOM"
        agg["oom_vram_gb"] = float(np.median(vjp_oom_vrams)) if vjp_oom_vrams else None
    return agg


def _fmt_val(v: float | None, iqr: float | None = None, fmt: str = ".3f", show_iqr: bool = False) -> str:
    if v is None:
        return "N/A"
    s = f"{v:{fmt}}"
    if show_iqr and iqr is not None and iqr > 0.0:
        s += f"±{iqr:{fmt}}"
    return s


def format_paper_report(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    bench = payload.get("benchmarks", {})
    acc = payload.get("accuracy")
    engines = meta["engines"]
    corpora = meta["corpora"]
    worlds = meta["worlds"]
    show_iqr = meta["runs"] > 1

    lines: list[str] = []
    lines.append("=" * 116)
    lines.append(
        f"PUBLICATION PHYSICS ENGINE BENCHMARK | GPU: {meta['gpu_name']} ({meta['gpu_vram_total_gb']} GiB) | "
        f"CUDA: {meta['cuda_version']} | Model: {meta['model_variant']} | Runs: {meta['runs']} (isolated procs)"
    )
    lines.append("=" * 116)

    for eng, em in meta.get("engine_meta", {}).items():
        note = f" | Note: {em['backward_note']}" if em.get("backward_note") else ""
        lines.append(f"  [{eng:15s}] {em.get('engine_version', '?')}{note}")

    if bench:
        for corpus in corpora:
            lines.append(f"\n--- Table A1: Forward Steady-State Performance | Corpus = {corpus} (1 ctrl step = 20 ms sim) ---")
            hdr = (
                f"{'Engine':15s} | {'W':>6s} | {'Status':>6s} | {'Fwd ms':>12s} | {'Mstep/s':>8s} | "
                f"{'SimHr/s':>8s} | {'vs MJW':>7s} | {'vs Nab':>7s} | {'Cold s':>7s} | {'VRAM GB':>8s} | {'Alloc MB':>8s}"
            )
            lines.append(hdr)
            lines.append("-" * len(hdr))
            for W in worlds:
                sw = str(W)
                mjw_fwd = bench.get("mjwarp_4x5ms", {}).get(corpus, {}).get(sw, {}).get("fwd_ms")
                nab_fwd = bench.get("nabla_4x5ms", {}).get(corpus, {}).get(sw, {}).get("fwd_ms")
                for eng in engines:
                    cell = bench.get(eng, {}).get(corpus, {}).get(sw)
                    if not cell:
                        continue
                    st = cell.get("status", "?")
                    if st == "OOM":
                        oom_v = _fmt_val(cell.get("oom_vram_gb"), fmt=".2f")
                        lines.append(
                            f"{eng:15s} | {W:6d} | {'OOM':>6s} | {'OOM':>12s} | {'-':>8s} | {'-':>8s} | "
                            f"{'-':>7s} | {'-':>7s} | {'-':>7s} | {oom_v:>8s} | {'-':>8s}"
                        )
                    elif st not in ("OK", "PARTIAL_VJP_OOM"):
                        lines.append(
                            f"{eng:15s} | {W:6d} | {st[:6]:>6s} | {'-':>12s} | {'-':>8s} | {'-':>8s} | "
                            f"{'-':>7s} | {'-':>7s} | {'-':>7s} | {'-':>8s} | {'-':>8s}"
                        )
                    else:
                        fwd_v = cell.get("fwd_ms")
                        f_s = _fmt_val(fwd_v, cell.get("fwd_ms_iqr"), ".3f", show_iqr)
                        m_s = _fmt_val(cell.get("throughput_Msteps_s"), fmt=".2f")
                        h_s = _fmt_val(cell.get("sim_hours_per_wall_s"), fmt=".2f")
                        vs_mjw = f"{mjw_fwd / fwd_v:6.2f}x" if (mjw_fwd and fwd_v) else "-"
                        vs_nab = f"{nab_fwd / fwd_v:6.2f}x" if (nab_fwd and fwd_v) else "-"
                        c_s = _fmt_val(cell.get("cold_compile_s"), fmt=".2f")
                        v_s = _fmt_val(cell.get("fwd_peak_vram_gb"), fmt=".2f")
                        a_mb = cell.get("fwd_alloc_vram_gb")
                        a_s = f"{a_mb * 1024.0:8.1f}" if a_mb is not None else "     N/A"
                        lines.append(
                            f"{eng:15s} | {W:6d} | {st[:6]:>6s} | {f_s:>12s} | {m_s:>8s} | {h_s:>8s} | "
                            f"{vs_mjw:>7s} | {vs_nab:>7s} | {c_s:>7s} | {v_s:>8s} | {a_s:>8s}"
                        )
                if len(engines) > 1:
                    lines.append("-" * len(hdr))

            lines.append(f"\n--- Table A2: Differentiable Physics (Fwd+Tape, Backward, Full VJP) | Corpus = {corpus} ---")
            hdr2 = (
                f"{'Engine':15s} | {'W':>6s} | {'FwdTp ms':>10s} | {'Bwd ms':>10s} | {'VJP ms':>12s} | "
                f"{'VJP Ms/s':>8s} | {'VJP Hr/s':>8s} | {'vs Nab':>7s} | {'VJP VRAM':>8s} | {'Note':s}"
            )
            lines.append(hdr2)
            lines.append("-" * len(hdr2))
            for W in worlds:
                sw = str(W)
                nab_vjp = bench.get("nabla_4x5ms", {}).get(corpus, {}).get(sw, {}).get("vjp_ms")
                for eng in engines:
                    cell = bench.get(eng, {}).get(corpus, {}).get(sw)
                    if not cell:
                        continue
                    st = cell.get("status", "?")
                    if st == "OOM":
                        lines.append(
                            f"{eng:15s} | {W:6d} | {'OOM':>10s} | {'OOM':>10s} | {'OOM':>12s} | "
                            f"{'-':>8s} | {'-':>8s} | {'-':>7s} | {'-':>8s} | OOM"
                        )
                    elif cell.get("backward_supported") is False:
                        lines.append(
                            f"{eng:15s} | {W:6d} | {'null':>10s} | {'null':>10s} | {'null':>12s} | "
                            f"{'null':>8s} | {'null':>8s} | {'-':>7s} | {'null':>8s} | {cell.get('backward_note', 'unsupported')}"
                        )
                    elif st == "PARTIAL_VJP_OOM":
                        lines.append(
                            f"{eng:15s} | {W:6d} | {'OOM':>10s} | {'OOM':>10s} | {'OOM':>12s} | "
                            f"{'-':>8s} | {'-':>8s} | {'-':>7s} | {_fmt_val(cell.get('oom_vram_gb'), fmt='.2f'):>8s} | VJP OOM"
                        )
                    elif st == "OK":
                        vjp_v = cell.get("vjp_ms")
                        ft_s = _fmt_val(cell.get("fwd_tape_ms"), fmt=".3f")
                        bw_s = _fmt_val(cell.get("bwd_ms"), fmt=".3f")
                        vj_s = _fmt_val(vjp_v, cell.get("vjp_ms_iqr"), ".3f", show_iqr)
                        vm_s = _fmt_val(cell.get("vjp_throughput_Msteps_s"), fmt=".2f")
                        vh_s = _fmt_val(cell.get("vjp_sim_hours_per_wall_s"), fmt=".2f")
                        vs_nab_v = f"{nab_vjp / vjp_v:6.2f}x" if (nab_vjp and vjp_v) else "-"
                        vv_s = _fmt_val(cell.get("vjp_peak_vram_gb"), fmt=".2f")
                        lines.append(
                            f"{eng:15s} | {W:6d} | {ft_s:>10s} | {bw_s:>10s} | {vj_s:>12s} | "
                            f"{vm_s:>8s} | {vh_s:>8s} | {vs_nab_v:>7s} | {vv_s:>8s} |"
                        )

    if acc:
        lines.append("\n" + "=" * 116)
        lines.append(
            f"Table A3: Forward Trajectory Parity vs Float64 CPU MuJoCo (mj_step 4x5ms, W={acc['config']['n_traj_worlds']})"
        )
        lines.append("=" * 116)
        hdr3 = (
            f"{'Corpus':15s} | {'Engine':14s} | {'Step':>4s} | {'qpos L2 (m/p95)':>18s} | {'qvel L2 (m/p95)':>18s} | "
            f"{'root mm (m/p95)':>16s} | {'body mm (m/p95)':>16s} | {'ori deg (m/p95)':>16s}"
        )
        lines.append(hdr3)
        lines.append("-" * len(hdr3))
        for corpus, eng_map in acc.get("forward_parity", {}).items():
            for eng, h_map in eng_map.items():
                for hs in ("1", "10", "50"):
                    m = h_map.get(hs)
                    if not m:
                        continue
                    lines.append(
                        f"{corpus:15s} | {eng:14s} | {int(hs):4d} | "
                        f"{m['qpos_l2_mean']:8.2e}/{m['qpos_l2_p95']:8.2e} | "
                        f"{m['qvel_l2_mean']:8.2e}/{m['qvel_l2_p95']:8.2e} | "
                        f"{m['root_pos_mm_mean']:7.2f}/{m['root_pos_mm_p95']:7.2f} | "
                        f"{m['body_pos_mm_mean']:7.2f}/{m['body_pos_mm_p95']:7.2f} | "
                        f"{m['root_ori_deg_mean']:7.3f}/{m['root_ori_deg_p95']:7.3f}"
                    )

        lines.append("\n" + "=" * 116)
        lines.append(
            f"Table A4: Analytical Adjoint Gradient Verification dL/d(q0,v0,ctrl) (1 ctrl step, W={acc['config']['n_grad_worlds']})"
        )
        lines.append("=" * 116)
        hdr4 = (
            f"{'Corpus':15s} | {'Engine':14s} | {'Reference':16s} | {'Part':>4s} | "
            f"{'RelL2 Med':>10s} | {'RelL2 Mean':>10s} | {'Cos Med':>9s} | {'Cos Mean':>9s}"
        )
        lines.append(hdr4)
        lines.append("-" * len(hdr4))
        for corpus, eng_map in acc.get("adjoint_gradient", {}).items():
            for eng, g_info in eng_map.items():
                if g_info.get("supported") is False:
                    lines.append(f"{corpus:15s} | {eng:14s} | {'UNSUPPORTED':16s} | {'-':>4s} | {g_info.get('note', '')}")
                    continue
                for ref_key in ("vs_self_fd", "vs_mujoco_f64_fd"):
                    blk = g_info.get(ref_key)
                    if not blk:
                        continue
                    for part in ("all", "q0", "v0", "ctrl"):
                        pm = blk[part]
                        lines.append(
                            f"{corpus:15s} | {eng:14s} | {ref_key:16s} | {part:>4s} | "
                            f"{pm['rel_l2_median']:10.3e} | {pm['rel_l2_mean']:10.3e} | "
                            f"{pm['cos_median']:9.6f} | {pm['cos_mean']:9.6f}"
                        )
    return "\n".join(lines)


def _gpu_slug(gpu_name: str) -> str:
    s = gpu_name.lower()
    for token in ("nvidia", "geforce", "rtx", "pro", "blackwell"):
        pass
    s = re.sub(r"nvidia\s+", "", s)
    s = re.sub(r"geforce\s+", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "gpu"


def run_orchestrator(args: argparse.Namespace) -> None:
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    for e in engines:
        if e not in ALL_ENGINES:
            raise ValueError(f"Unknown engine '{e}'. Valid choices: {ALL_ENGINES}")
    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    worlds = [int(w.strip()) for w in args.worlds.split(",") if w.strip()]

    gpu_info = query_gpu_static_info()
    bones_pt = resolve_bones_pt(args.bones_pt)
    mf_npz = Path(args.mf_npz)

    acc_corpora = [c for c in ("stand_noisy", "bones_seed_dyn") if c in corpora or args.accuracy or args.accuracy_only]
    if "bones_seed_dyn" in acc_corpora and bones_pt is None:
        acc_corpora = [c for c in acc_corpora if c != "bones_seed_dyn"]

    all_needed_corpora = list(dict.fromkeys(corpora + (acc_corpora if (args.accuracy or args.accuracy_only) else [])))
    max_w = max([*worlds, args.accuracy_worlds, args.grad_worlds])

    tmpdir = Path(tempfile.mkdtemp(prefix="g1_paper_bench_"))
    try:
        corpus_cache = tmpdir / "corpora_cache.npz"
        print(
            f"[paper-bench] Extracting corpora {all_needed_corpora} (max W={max_w}) -> {corpus_cache} ...",
            flush=True,
        )
        corpus_summary = build_corpus_cache(
            corpus_cache,
            all_needed_corpora,
            max_w,
            mf_npz=mf_npz,
            bones_pt=bones_pt,
        )
        for cname, cs in corpus_summary.items():
            print(
                f"  corpus={cname:15s} pool={cs['pool_size']} ({cs['extract_s']:.2f}s) "
                f"z=[{cs['root_z_p05']:.2f},{cs['root_z_p95']:.2f}] "
                f"vlin_p95={cs['vlin_p95']:.2f} vang_p95={cs['vang_p95']:.2f}",
                flush=True,
            )

        benchmarks: dict[str, dict[str, dict[str, Any]]] = {}
        engine_meta: dict[str, dict[str, Any]] = {}
        cuda_version_global = gpu_info.get("cuda_driver_version") or "unknown"

        if not args.accuracy_only:
            for eng in engines:
                py = resolve_engine_python(eng, args)
                env = build_worker_env(eng, args)
                benchmarks[eng] = {}
                print(f"\n[paper-bench] === Engine: {eng} (python: {py}) ===", flush=True)
                for corpus in corpora:
                    benchmarks[eng][corpus] = {}
                    oom_hit = False
                    for W in worlds:
                        if oom_hit and not args.no_oom_skip:
                            benchmarks[eng][corpus][str(W)] = {
                                "status": "OOM",
                                "engine": eng,
                                "corpus": corpus,
                                "world": W,
                                "runs_ok": 0,
                                "runs_total": args.runs,
                                "oom_vram_gb": gpu_info.get("gpu_vram_total_gb"),
                                "note": "Skipped after OOM at smaller W",
                            }
                            print(f"  [{eng:14s} | {corpus:14s} | W={W:5d}] OOM (skipped after smaller-W OOM)", flush=True)
                            continue

                        run_results: list[dict[str, Any]] = []
                        for r_idx in range(args.runs):
                            rf = tmpdir / f"res_{eng}_{corpus}_{W}_r{r_idx}.json"
                            cmd_args = [
                                "--worker",
                                "--engine", eng,
                                "--corpus", corpus,
                                "--world", str(W),
                                "--run-idx", str(r_idx),
                                "--warmup", str(args.warmup),
                                "--iters", str(args.iters),
                                "--model-variant", args.model_variant,
                                "--corpus-cache", str(corpus_cache),
                                "--mf-npz", str(mf_npz),
                            ]
                            if args.xml:
                                cmd_args += ["--xml", args.xml]
                            if bones_pt:
                                cmd_args += ["--bones-pt", str(bones_pt)]

                            res = launch_isolated_worker(
                                py=py,
                                cmd_args=cmd_args,
                                env=env,
                                result_file=rf,
                                timeout_s=args.timeout,
                                engine=eng,
                                world=W,
                            )
                            run_results.append(res)
                            if res.get("status") in ("OOM", "UNAVAILABLE"):
                                break

                        agg = aggregate_runs(run_results, eng, corpus, W)
                        benchmarks[eng][corpus][str(W)] = agg

                        if agg.get("engine_version") and eng not in engine_meta:
                            engine_meta[eng] = {
                                "engine_version": agg.get("engine_version"),
                                "cuda_version": agg.get("cuda_version"),
                                "backward_supported": agg.get("backward_supported"),
                                "backward_note": agg.get("backward_note"),
                                "tape_bytes_per_substep": agg.get("tape_bytes_per_substep"),
                                "python": py,
                            }
                        if agg.get("cuda_version") and cuda_version_global == (gpu_info.get("cuda_driver_version") or "unknown"):
                            cuda_version_global = agg["cuda_version"]

                        if agg["status"] == "OOM":
                            oom_hit = True
                            print(
                                f"  [{eng:14s} | {corpus:14s} | W={W:5d}] OOM (vram={agg.get('oom_vram_gb')} GB)",
                                flush=True,
                            )
                        elif agg["status"] == "UNAVAILABLE":
                            print(
                                f"  [{eng:14s} | {corpus:14s} | W={W:5d}] UNAVAILABLE: {agg.get('error', '')[:100]}",
                                flush=True,
                            )
                            break
                        elif agg["status"] in ("OK", "PARTIAL_VJP_OOM"):
                            vjp_str = (
                                f"vjp={agg['vjp_ms']:.3f}ms"
                                if agg.get("vjp_ms") is not None
                                else ("vjp=OOM" if agg["status"] == "PARTIAL_VJP_OOM" else "vjp=N/A")
                            )
                            print(
                                f"  [{eng:14s} | {corpus:14s} | W={W:5d}] "
                                f"fwd={agg['fwd_ms']:.3f}ms ({agg['throughput_Msteps_s']:.2f} Mstep/s, {agg['sim_hours_per_wall_s']:.2f} sim-hr/s) "
                                f"{vjp_str} cold={agg['cold_compile_s']:.2f}s vram={agg['fwd_peak_vram_gb']:.2f}/{agg.get('vjp_peak_vram_gb') or 0:.2f}GB",
                                flush=True,
                            )
                        else:
                            print(
                                f"  [{eng:14s} | {corpus:14s} | W={W:5d}] {agg['status']}: {agg.get('error', '')[:140]}",
                                flush=True,
                            )

        accuracy_block: dict[str, Any] | None = None
        if args.accuracy or args.accuracy_only:
            print(
                f"\n[paper-bench] === Numerical Precision & Adjoint Gradient Check "
                f"(corpora={acc_corpora}, W_traj={args.accuracy_worlds}, W_grad={args.grad_worlds}) ===",
                flush=True,
            )
            ref_npz_path = tmpdir / "mujoco_f64_ref.npz"
            t_ref0 = time.perf_counter()
            ref_meta = compute_mujoco_f64_reference(
                corpora=acc_corpora,
                corpus_cache=corpus_cache,
                ref_npz_path=ref_npz_path,
                n_traj=args.accuracy_worlds,
                n_grad=args.grad_worlds,
                horizons=(1, 10, 50),
                fd_eps=1e-5,
                model_variant=args.model_variant,
                xml_override=args.xml,
            )
            print(
                f"  Float64 CPU MuJoCo oracle ready in {time.perf_counter() - t_ref0:.2f}s ({ref_meta['model_source']})",
                flush=True,
            )

            fwd_parity: dict[str, dict[str, Any]] = {c: {} for c in acc_corpora}
            adj_grad: dict[str, dict[str, Any]] = {c: {} for c in acc_corpora}

            for eng in engines:
                if eng == "motrixsim_4x5ms":
                    continue
                py = resolve_engine_python(eng, args)
                env = build_worker_env(eng, args)
                rf = tmpdir / f"acc_{eng}.json"
                cmd_args = [
                    "--accuracy-worker",
                    "--engine", eng,
                    "--corpora", ",".join(acc_corpora),
                    "--model-variant", args.model_variant,
                    "--ref-npz", str(ref_npz_path),
                ]
                if args.xml:
                    cmd_args += ["--xml", args.xml]
                print(f"  Evaluating accuracy/grad for {eng} ...", flush=True)
                res = launch_isolated_worker(
                    py=py,
                    cmd_args=cmd_args,
                    env=env,
                    result_file=rf,
                    timeout_s=args.timeout,
                    engine=eng,
                )
                if res.get("status") == "OK":
                    for c in acc_corpora:
                        if c in res.get("forward_parity", {}):
                            fwd_parity[c][eng] = res["forward_parity"][c]
                        if c in res.get("adjoint_gradient", {}):
                            adj_grad[c][eng] = res["adjoint_gradient"][c]
                else:
                    print(f"  WARNING: accuracy worker for {eng} returned {res.get('status')}: {res.get('error', '')[:200]}", flush=True)

            accuracy_block = {
                "config": {
                    "corpora": acc_corpora,
                    "n_traj_worlds": args.accuracy_worlds,
                    "n_grad_worlds": args.grad_worlds,
                    "horizons": [1, 10, 50],
                    "fd_eps_mujoco_f64": 1e-5,
                    "fd_eps_engine_self": {"q0": 1e-4, "v0": 1e-3, "ctrl": 1e-3},
                    "oracle_model_source": ref_meta["model_source"],
                },
                "forward_parity": fwd_parity,
                "adjoint_gradient": adj_grad,
            }

        payload: dict[str, Any] = {
            "meta": {
                "timestamp_utc": dt_mod.datetime.now(dt_mod.timezone.utc).isoformat(),
                "gpu_name": gpu_info["gpu_name"],
                "gpu_vram_total_gb": gpu_info["gpu_vram_total_gb"],
                "cuda_version": cuda_version_global,
                "cuda_driver_version": gpu_info.get("cuda_driver_version"),
                "model_variant": args.model_variant,
                "xml_override": args.xml,
                "bones_pt": str(bones_pt) if bones_pt else None,
                "mf_npz": str(mf_npz),
                "engines": engines,
                "corpora": corpora,
                "worlds": worlds,
                "runs": args.runs,
                "warmup": args.warmup,
                "iters": args.iters,
                "control_dt_s": CONTROL_DT,
                "corpus_stats": corpus_summary,
                "engine_meta": engine_meta,
            },
            "benchmarks": benchmarks,
            "accuracy": accuracy_block,
        }

        if args.save:
            save_path = Path(args.save)
        else:
            save_path = ROOT / "bench" / f"engine_paper_{_gpu_slug(gpu_info['gpu_name'])}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(payload, indent=2))
        print(f"\n[paper-bench] Saved full JSON results -> {save_path}\n", flush=True)
        print(format_paper_report(payload), flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Publication-Grade Physics Engine Benchmark Suite (G1CUDA vs MJWarp vs NablaEngine)"
    )
    ap.add_argument("--engines", default=DEFAULT_ENGINES, help=f"Comma-separated subset of {ALL_ENGINES}")
    ap.add_argument("--corpora", default=DEFAULT_CORPORA, help="Comma-separated corpora: stand_noisy,mf_s0_dyn,bones_seed_dyn")
    ap.add_argument("--worlds", default=DEFAULT_WORLDS, help="Comma-separated world counts")
    ap.add_argument("--runs", type=int, default=3, help="Independent subprocess runs per (engine, corpus, W)")
    ap.add_argument("--warmup", type=int, default=10, help="Warmup iterations before timing")
    ap.add_argument("--iters", type=int, default=40, help="Timed iterations per subprocess")
    ap.add_argument("--bones-pt", default=None, help="Path to bones_seed_compact.pt")
    ap.add_argument("--mf-npz", default=str(DEFAULT_MF_PATH), help="Path to mjw317_mf_s0.npz")
    ap.add_argument("--xml", default=None, help="Optional explicit G1 XML path override")
    ap.add_argument("--model-variant", default="mjlab", choices=["mjlab", "mode_b"], help="Shared G1 model variant")

    ap.add_argument("--py-g1cuda", default=None, help="Python interpreter for G1CUDA")
    ap.add_argument("--py-mjwarp", default=None, help="Python interpreter for MuJoCo-Warp")
    ap.add_argument("--py-nabla", default=None, help="Python interpreter for NablaEngine (JAX)")
    ap.add_argument("--py-motrixsim", default=None, help="Python interpreter for MotrixSim-GPU")
    ap.add_argument("--motrix-pythonpath", default=None, help="Optional PYTHONPATH for MotrixSim-GPU")

    ap.add_argument("--accuracy", action="store_true", help="Run 1/10/50-step forward parity + analytical adjoint FD check")
    ap.add_argument("--accuracy-only", action="store_true", help="Run ONLY accuracy/gradient verification (skip speed sweep)")
    ap.add_argument("--accuracy-worlds", type=int, default=64, help="Number of states for 1/10/50-step trajectory parity")
    ap.add_argument("--grad-worlds", type=int, default=16, help="Number of states for 100-dim central FD gradient check")
    ap.add_argument("--timeout", type=int, default=300, help="Per-worker subprocess timeout in seconds")
    ap.add_argument("--no-oom-skip", action="store_true", help="Do not skip larger W after OOM on a corpus")
    ap.add_argument("--save", default=None, help="Output JSON path (default: bench/engine_paper_<gpu>.json)")

    # Internal isolated subprocess flags
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--accuracy-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--engine", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--corpus", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run-idx", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--corpus-cache", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ref-npz", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--result-file", default=None, help=argparse.SUPPRESS)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.worker:
        run_benchmark_worker(args)
    elif args.accuracy_worker:
        run_accuracy_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
