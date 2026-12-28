#!/usr/bin/env python3
"""Unified Strict Deterministic MuJoCo-Warp Evaluator for 10-Method BONES-SEED + OOD Benchmark.

Evaluates 100% deployable Actors from all 10 methods under one identical, strict,
deterministic MuJoCo-Warp physics engine (4 x 5 ms = 20 ms, zero noise, zero DR,
friction=1.0, longest-first clip recycling, up to 16,384 parallel environments):

  1. unisupermimic     : Uni-SuperMimic (format-1 & format-2, MLP & JointTokenPolicy)
  2. mimicnow          : MimicNow (99D obs + ReferenceActionPrior + sagittal Mirror)
  3. partymimic        : PartyMimic (99D/126D obs w/ optional obs_err='kp' + ref_skip + MLP/XAttn)
  4. nablamimic_jax    : Official JAX NablaMimic v0.2.0 (.pkl via SafeUnpickler or .npz)
  5. nablamimic_g1cuda : PyTorch nablamimic_pt Actor (.pt)
  6. symsapo           : SymSAPO deployable FlashSACActor (.pt, EMA & online)
  7. gsac              : GSAC-V6-Roofline deployable FlashSACActor (.pt, EMA & online)
  8. blinkmimic2       : BlinkMimic v2 (99D obs + 730D exact goal + ref_skip + bf16 autocast)
  9. instanttrack      : InstantTrack (99D obs + 730D exact goal + ref_skip + bf16 autocast)
  10. xmimic_v4        : XMimic v4 (.npz JAX->PyTorch, default/tilt obs, settled_starts, golden check)
  11. nablapo_latest   : Official NablaPO v0.1.1+ (nablapo.ckpt/1 & nablapo.policy/1, ln1p+SiLU, obs_applied_action)

Computes all 4 papers' strict metrics in ONE GPU-vectorized pass (zero per-step host sync):
  - Coverage & stability: n_clips, n_failed, success_rate_pct, strict_success_rate_pct
    (PartyMimic <= 10 steps with pelvis rot error > 57 deg), alive_frac_pct,
    self_contact_rate_pct, self_contact_pairs_per_step, clips_with_self_contact_pct
  - Tracking return & tail distribution: norm_return, norm_return_framew,
    ret_min, ret_p1, ret_p5, ret_p10, ret_median, ret_p90, worst10_clips
  - Kinematics & deployment smoothness (14 TRACKED_BODIES):
    E_g_mpjpe_mm, E_mpjpe_mm, jerr_rad, jerr_l2_rad, E_ori_body_rad, E_ori_body_deg,
    E_ori_root_deg, E_vel_mps, E_acc_mps2, action_rate, joint_limit_viol_rate_pct,
    torque_sat_rate_pct
  - Runtime: eval_s, total_s, peak_vram_gb, policy_type, policy_mode
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
import re
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
from hydra import compose, initialize_config_dir
try:
    from mujoco_warp._src.collision_driver import prepare_collision_context
except ImportError:
    prepare_collision_context = None
from omegaconf import OmegaConf
from unilab.base.config_adapter import create_env
from unilab.base.process_device import configure_backend_process_device
from unilab.training import ensure_registries
from unilab.utils.device import get_default_device

import unisupermimic_g1
from unisupermimic import CHECKPOINT_FORMAT, SuperMimicConfig
from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
from unisupermimic.contracts.geometry import (
    mat_to_6d,
    mat_to_quat,
    matmul,
    matvec,
    quat_to_mat,
    rot_angle_sq,
    so3_log,
    yaw_mat,
)
from unisupermimic_g1.architectures import actor_factory_for_spec, model_spec_from_checkpoint
from unisupermimic_g1.env import SuperMimicManagerBasedRlEnv
from unisupermimic_g1.mdp import MAX_STEP_REWARD, MDP
from unisupermimic_g1.motion import CONTROL_DT
from unisupermimic_g1.robot import (
    G1_JOINT_NAMES,
    NUM_JOINTS,
    TRACKED_BODIES,
    _kd,
    _kp,
    action_scale,
    default_joint_pos_list,
    motor_of,
)
from unisupermimic_g1.scripts.train_supermimic import build_env_override

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

METHODS = (
    "unisupermimic",
    "mimicnow",
    "partymimic",
    "nablamimic_jax",
    "nablamimic_g1cuda",
    "symsapo",
    "gsac",
    "blinkmimic2",
    "instanttrack",
    "xmimic_v4",
    "xmimic_v6",
    "nablapo_latest",
)
DATASETS = ("bones_seed", "lafan1", "parkour16", "php5")

# PartyMimic strict orientation error threshold: 57 deg (0.99483767 rad), <= 10 steps (0.2 s)
STRICT_ORI_RAD = math.radians(57.0)  # 0.9948376736367679
STRICT_ORI_MAX_BAD_STEPS = 10

# NablaMimic / GSAC / SymSAPO exact constants
NM_SCALE_JVEL = 0.2   # 1 / 5.0
NM_SCALE_AVEL = 0.5   # 1 / 2.0
NM_TORSO_TRACKED_IDX = TRACKED_BODIES.index("torso_link")  # 7
assert NM_TORSO_TRACKED_IDX == 7

# PartyMimic sparse5 / obs_err='kp' tracked-body indices: [torso, L_wrist, R_wrist, L_ankle, R_ankle]
PM_KP_TRACKED_IDX = (
    TRACKED_BODIES.index("torso_link"),
    TRACKED_BODIES.index("left_wrist_yaw_link"),
    TRACKED_BODIES.index("right_wrist_yaw_link"),
    TRACKED_BODIES.index("left_ankle_roll_link"),
    TRACKED_BODIES.index("right_ankle_roll_link"),
)


# ============================================================================
# Shared Geometry Helpers (exact per-repo conventions)
# ============================================================================


def _yaw_mat_exact(R: torch.Tensor) -> torch.Tensor:
    """Heading (yaw-only) rotation matrix matching MimicNow / PartyMimic (eps=1e-9)."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    z, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, one), dim=-1).reshape(R.shape[:-2] + (3, 3))


def _mat_to_6d_colmajor(R: torch.Tensor) -> torch.Tensor:
    """Column-major 6D rotation [col0(3), col1(3)] = [R00, R10, R20, R01, R11, R21].

    Matches NablaMimic / nablamimic_pt / GSAC / SymSAPO.
    (Distinct from Uni-SuperMimic / MimicNow / PartyMimic row-major mat_to_6d!)
    """
    return torch.cat((R[..., :, 0], R[..., :, 1]), dim=-1)


def _rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Exact geodesic rotation angle in radians in [0, pi] between rotation matrices."""
    tr = (Ra * Rb).sum(dim=(-1, -2))
    cos = torch.clamp((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


def _compute_tilt_ori6d_colmajor(R_robot: torch.Tensor, R_ref: torch.Tensor) -> torch.Tensor:
    """Yaw-cancelled IMU-only relative tilt rot6d (column-major), matching GSAC ori_mode='tilt_only'."""
    R_tilt = matmul(_yaw_mat_exact(R_robot).transpose(-1, -2), R_robot)
    R_ref_tilt = matmul(_yaw_mat_exact(R_ref).transpose(-1, -2), R_ref)
    rel_tilt = matmul(R_tilt.transpose(-1, -2), R_ref_tilt)
    return _mat_to_6d_colmajor(rel_tilt)


def _compute_goal_73d_exact(motion: Any, frames: torch.Tensor, num_frames: int) -> torch.Tensor:
    """Exact 73D-per-frame future reference goal using `_yaw_mat_exact` (eps=1e-9).

    Matches blinkmimic2/motion.py:233-248, instanttrack/motion.py:114-126, and
    xmimic/motion.py:120-130 (whereas Uni-SuperMimic's motion.goal clamps yaw norm at 4e-4).
    Supports both compact and full Uni-SuperMimic MotionLib storage.
    """
    future = motion.future_frames(frames, num_frames)
    if motion.compact:
        reference = motion._ref[future].float()
        current_rotation = quat_to_mat(motion._ref[frames, 3:7].float())
        current_p = motion._ref[frames, :3].float()
        root_p = reference[..., :3]
        root_R = quat_to_mat(reference[..., 3:7])
        root_v = reference[..., 36:39]
        root_w = reference[..., 39:42]
        root_v_local = matvec(root_R.transpose(-1, -2), root_v)
        root_w_local = matvec(root_R.transpose(-1, -2), root_w)
        q, qd = reference[..., 7:36], reference[..., 42:71]
    else:
        current_rotation = motion.root_R[frames]
        current_p = motion.root_p[frames]
        root_p = motion.root_p[future]
        root_R = motion.root_R[future]
        root_v_local = motion.root_v_local[future]
        root_w_local = motion.root_w_local[future]
        q, qd = motion.q[future], motion.qd[future]
    heading_t = _yaw_mat_exact(current_rotation).transpose(-1, -2).unsqueeze(1)
    position_delta = matvec(heading_t, root_p - current_p.unsqueeze(1))
    rotation = mat_to_6d(matmul(heading_t, root_R))
    features = torch.cat(
        (position_delta, rotation, root_v_local, root_w_local, q, qd * 0.1), dim=-1
    )
    return features.reshape(frames.shape[0], -1)


def _parse_hidden_widths(a_: Mapping[str, Any], key: str, default: tuple[int, ...]) -> tuple[int, ...]:
    v = a_.get(key)
    if v is None:
        return default
    if isinstance(v, str):
        return tuple(int(x) for x in v.split(",") if x.strip())
    return tuple(int(x) for x in v)


# ============================================================================
# Zero-Sync GPU Self-Contact Detection (MJWarp Passive Probe + Live Buffer)
# ============================================================================

_SC_BIT_WORDS = 20  # 20 * 32 = 640 >= 579 robot-vs-robot filtered geom pairs


@wp.kernel
def _sc_mark_pairs_kernel(
    nacon: wp.array(dtype=int),
    worldid: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    dist: wp.array(dtype=float),
    pair_lut: wp.array2d(dtype=wp.int16),
    pair_bits: wp.array2d(dtype=wp.uint32),
    world_offset: int,
    n_valid: int,
    naconmax: int,
):
    tid = wp.tid()
    n = wp.min(nacon[0], naconmax)
    if tid >= n:
        return
    if dist[tid] >= 0.0:
        return
    w = worldid[tid]
    if w < 0 or w >= n_valid:
        return
    g = geom[tid]
    g1 = g[0]
    g2 = g[1]
    pidx = int(pair_lut[g1, g2])
    if pidx >= 0:
        word = pidx >> 5
        bit = wp.uint32(1) << wp.uint32(pidx & 31)
        wp.atomic_or(pair_bits, world_offset + w, word, bit)


@wp.kernel
def _sc_reduce_and_clear_kernel(
    pair_bits: wp.array2d(dtype=wp.uint32),
    out_pairs: wp.array(dtype=wp.int32),
    out_has: wp.array(dtype=wp.uint8),
    num_words: int,
):
    w = wp.tid()
    total = wp.int32(0)
    for k in range(num_words):
        v = pair_bits[w, k]
        if v != wp.uint32(0):
            # Portable 32-bit Hamming weight (SWAR popcount)
            x = v
            x = x - ((x >> wp.uint32(1)) & wp.uint32(0x55555555))
            x = (x & wp.uint32(0x33333333)) + ((x >> wp.uint32(2)) & wp.uint32(0x33333333))
            x = ((x + (x >> wp.uint32(4))) & wp.uint32(0x0F0F0F0F)) * wp.uint32(0x01010101)
            total = total + wp.int32(x >> wp.uint32(24))
            pair_bits[w, k] = wp.uint32(0)
    out_pairs[w] = total
    out_has[w] = wp.uint8(1) if total > wp.int32(0) else wp.uint8(0)


class MJWarpSelfContactDetector:
    """Zero-sync GPU robot-vs-robot self-contact detector over MJWarp live geometry.

    Operates in two modes:
      - ``live_physics=False`` (default): keeps exact Uni-SuperMimic physics (no self-collision
        forces altering dynamics) and runs a zero-copy passive ``mjw.collision`` probe over the
        exact live ``d.geom_xpos`` / ``d.geom_xquat`` using a self-collision-enabled ``m_sc``
        model (excluding floor body=0 and respecting MuJoCo's weld / parent-child adjacency
        filter). Chunked at ``chunk_size <= 4096`` so VRAM stays < 1.8 GiB even at N=16,384!
      - ``live_physics=True``: reads robot-vs-robot contacts directly from the live physics
        backend's ``d.contact`` buffer (no extra collision pass needed).
    """

    def __init__(
        self,
        backend: Any,
        scene_xml_path: str,
        num_envs: int,
        device: torch.device,
        *,
        live_physics: bool = False,
        chunk_size: int = 4096,
        probe_nconmax: int = 24,
    ):
        self.backend = backend
        self.num_envs = int(num_envs)
        self.device = device
        self.live_physics = bool(live_physics)
        self.wp_device = wp.device_from_torch(device)

        # Build self-collision MjModel (floor disabled, all robot collision geoms ca=1)
        spec = mujoco.MjSpec.from_file(scene_xml_path)
        for g in spec.geoms:
            if g.name == "floor":
                g.contype = 0
                g.conaffinity = 0
            elif g.contype == 1:
                g.conaffinity = 1
        self.m_sc_cpu = spec.compile()
        with wp.ScopedDevice(self.wp_device):
            self.mw_sc = mjw.put_model(self.m_sc_cpu)

        # Build symmetric (ngeom x ngeom) LUT of valid non-floor non-adjacent robot geom pairs
        ngeom = int(self.m_sc_cpu.ngeom)
        pf = self.mw_sc.nxn_geom_pair_filtered.numpy()
        lut_np = np.full((ngeom, ngeom), -1, dtype=np.int16)
        valid_pairs = 0
        for g1, g2 in pf:
            b1 = int(self.m_sc_cpu.geom_bodyid[g1])
            b2 = int(self.m_sc_cpu.geom_bodyid[g2])
            if b1 == 0 or b2 == 0 or b1 == b2:
                continue
            lut_np[g1, g2] = valid_pairs
            lut_np[g2, g1] = valid_pairs
            valid_pairs += 1
        self.num_valid_pairs = valid_pairs
        self.num_words = (valid_pairs + 31) // 32
        assert self.num_words <= _SC_BIT_WORDS, (
            f"num_words={self.num_words} exceeds {_SC_BIT_WORDS}; bump _SC_BIT_WORDS"
        )
        self.pair_lut = wp.array(lut_np, dtype=wp.int16, device=self.wp_device)

        # Persistent zero-sync GPU output buffers (shared with PyTorch via wp.to_torch)
        self.pair_bits = wp.zeros((self.num_envs, self.num_words), dtype=wp.uint32, device=self.wp_device)
        self._pairs_wp = wp.zeros((self.num_envs,), dtype=wp.int32, device=self.wp_device)
        self._has_wp = wp.zeros((self.num_envs,), dtype=wp.uint8, device=self.wp_device)
        self.pairs_t = wp.to_torch(self._pairs_wp)
        self.has_t = wp.to_torch(self._has_wp).view(torch.bool)

        # Allocate chunked passive collision Data + CollisionContext if not reading live_physics
        self.chunk_size = min(self.num_envs, int(chunk_size))
        self.dw_sc: Any = None
        self.ctx_sc: Any = None
        if not self.live_physics:
            with wp.ScopedDevice(self.wp_device):
                self.dw_sc = mjw.make_data(
                    self.m_sc_cpu,
                    nworld=self.chunk_size,
                    nconmax=int(probe_nconmax),
                    njmax=1,
                )
                self.ctx_sc = (
                    prepare_collision_context(self.mw_sc, self.dw_sc)
                    if prepare_collision_context is not None
                    else None
                )

    def detect(self) -> None:
        """Populate ``self.pairs_t`` (int32) and ``self.has_t`` (bool) on GPU (zero host sync)."""
        dw_live = self.backend._device_data
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            if self.live_physics:
                wp.launch(
                    _sc_mark_pairs_kernel,
                    dim=int(dw_live.naconmax),
                    inputs=[
                        dw_live.nacon,
                        dw_live.contact.worldid,
                        dw_live.contact.geom,
                        dw_live.contact.dist,
                        self.pair_lut,
                        self.pair_bits,
                        0,
                        self.num_envs,
                        int(dw_live.naconmax),
                    ],
                    device=self.wp_device,
                )
            else:
                assert self.dw_sc is not None
                C = self.chunk_size
                for s in range(0, self.num_envs, C):
                    e = min(s + C, self.num_envs)
                    nw = e - s
                    self.dw_sc.nworld = nw
                    self.dw_sc.geom_xpos = dw_live.geom_xpos[s:e]
                    if hasattr(dw_live, "geom_xquat") and hasattr(self.dw_sc, "geom_xquat"):
                        self.dw_sc.geom_xquat = dw_live.geom_xquat[s:e]
                    if hasattr(dw_live, "geom_xmat") and hasattr(self.dw_sc, "geom_xmat"):
                        self.dw_sc.geom_xmat = dw_live.geom_xmat[s:e]
                    if hasattr(dw_live, "body_awake") and hasattr(self.dw_sc, "body_awake"):
                        self.dw_sc.body_awake = dw_live.body_awake[s:e]
                    if self.ctx_sc is not None:
                        mjw.collision(self.mw_sc, self.dw_sc, ctx=self.ctx_sc, sort_contacts=False)
                    else:
                        mjw.collision(self.mw_sc, self.dw_sc)
                    wp.launch(
                        _sc_mark_pairs_kernel,
                        dim=int(self.dw_sc.naconmax),
                        inputs=[
                            self.dw_sc.nacon,
                            self.dw_sc.contact.worldid,
                            self.dw_sc.contact.geom,
                            self.dw_sc.contact.dist,
                            self.pair_lut,
                            self.pair_bits,
                            s,
                            nw,
                            int(self.dw_sc.naconmax),
                        ],
                        device=self.wp_device,
                    )
                self.dw_sc.nworld = C

            wp.launch(
                _sc_reduce_and_clear_kernel,
                dim=self.num_envs,
                inputs=[self.pair_bits, self._pairs_wp, self._has_wp, self.num_words],
                device=self.wp_device,
            )


# ============================================================================
# Safe JAX/Optax Unpickler (loads official NablaMimic .pkl in PyTorch venv)
# ============================================================================


class _PickleStub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        return object.__new__(cls)


class _SafeJaxUnpickler(pickle.Unpickler):
    """Unpickle official NablaMimic JAX checkpoints without requiring jax/optax installed."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("optax", "jax", "flax", "chex")):
            return type(name, (_PickleStub,), {})
        return super().find_class(module, name)


def _load_jax_checkpoint(path: Path) -> dict[str, Any]:
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=True)
        out: dict[str, Any] = {}
        for k in z.files:
            val = z[k]
            out[k] = val.item() if val.ndim == 0 and val.dtype == object else val
        return out
    with path.open("rb") as f:
        return cast(dict[str, Any], _SafeJaxUnpickler(f).load())


# ============================================================================
# Standalone Network Definitions for MimicNow & PartyMimic (100% Exact Parity)
# ============================================================================


def _make_elu_mlp(inp: int, hidden: Sequence[int], out: int, act: type[nn.Module] = nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = int(inp)
    for h in hidden:
        layers.append(nn.Linear(d, int(h)))
        layers.append(act())
        d = int(h)
    layers.append(nn.Linear(d, int(out)))
    return nn.Sequential(*layers)


class _SimpleRunningNorm(nn.Module):
    """Exact mirror of MimicNow / PartyMimic RunningNorm (eps=1e-2)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)


class _MimicNowReferenceActionPrior(nn.Module):
    """Exact mirror of MimicNow/mimicnow/action_prior.py."""

    def __init__(self, mode: str = "off", rho: float = 0.0):
        super().__init__()
        self.mode = str(mode)
        self.rho = float(rho)
        if self.mode == "reference_pd":
            self.register_buffer("default_q", torch.tensor(default_joint_pos_list(), dtype=torch.float32))
            self.register_buffer(
                "alpha",
                torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32),
            )
            self.register_buffer(
                "kd_over_kp",
                torch.tensor(
                    [_kd(motor_of(n)[2]) / _kp(motor_of(n)[2]) for n in G1_JOINT_NAMES],
                    dtype=torch.float32,
                ),
            )

    def forward(self, residual: torch.Tensor, raw_goal: torch.Tensor) -> torch.Tensor:
        if self.mode == "off":
            return residual
        ref_q = raw_goal[..., 15:44].float()
        ref_qd = raw_goal[..., 44:73].float() * 10.0
        prior = (ref_q - self.default_q + self.rho * self.kd_over_kp * ref_qd) / self.alpha
        return prior + residual.float()


def _mimicnow_mirror_maps(goal_frames: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Exact mirror of MimicNow/mimicnow/symmetry.py (OBS_DIM=99, goal_frame=73)."""
    j_perm, j_sign = [], []
    for name in G1_JOINT_NAMES:
        other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        j_perm.append(G1_JOINT_NAMES.index(other))
        j_sign.append(-1.0 if ("_roll_" in name or "_yaw_" in name) else 1.0)
    vec = [1.0, -1.0, 1.0]
    axial = [-1.0, 1.0, -1.0]
    rot6 = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0]  # row-major first two cols of M R M

    def jp(off: int) -> list[int]:
        return [off + j_perm[i] for i in range(NUM_JOINTS)]

    obs_perm = jp(0) + jp(29) + [58, 59, 60] + [61, 62, 63] + jp(64) + list(range(93, 99))
    obs_sign = j_sign + j_sign + axial + vec + j_sign + rot6
    g_perm = [0, 1, 2] + list(range(3, 9)) + [9, 10, 11] + [12, 13, 14] + jp(15) + jp(44)
    g_sign = vec + rot6 + vec + axial + j_sign + j_sign
    assert len(obs_perm) == 99 and len(g_perm) == 73
    goal_perm = [k * 73 + i for k in range(goal_frames) for i in g_perm]
    return {
        "obs_perm": torch.tensor(obs_perm, dtype=torch.long, device=device),
        "obs_sign": torch.tensor(obs_sign, dtype=torch.float32, device=device),
        "goal_perm": torch.tensor(goal_perm, dtype=torch.long, device=device),
        "goal_sign": torch.tensor(g_sign * goal_frames, dtype=torch.float32, device=device),
        "act_perm": torch.tensor(j_perm, dtype=torch.long, device=device),
        "act_sign": torch.tensor(j_sign, dtype=torch.float32, device=device),
    }


class _MimicNowPolicy(nn.Module):
    """Exact mirror of MimicNow/mimicnow/networks.py Policy."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        hidden: Sequence[int] = (2048, 1024, 512, 256),
        encoder_hidden: Sequence[int] | None = None,
        action_prior: str = "off",
        action_prior_rho: float = 0.0,
    ):
        super().__init__()
        self.hist = int(hist)
        enc_h = tuple(hidden if encoder_hidden is None else encoder_hidden)
        self.enc = _make_elu_mlp(goal_dim, enc_h, z_dim)
        self.dec = _make_elu_mlp(z_dim + obs_dim * self.hist, hidden, NUM_JOINTS)
        self.obs_norm = _SimpleRunningNorm(obs_dim)
        self.goal_norm = _SimpleRunningNorm(goal_dim)
        self.prior = _MimicNowReferenceActionPrior(action_prior, action_prior_rho)
        self.symmetric = False

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):  # type: ignore[override]
        sd = dict(state_dict)
        flag = sd.pop("symmetric_policy", None)
        self.symmetric = flag is not None and bool(flag)
        if self.symmetric:
            goal_frames = int(self.enc[0].in_features) // 73  # type: ignore[union-attr]
            dev = cast(nn.Linear, self.dec[-1]).weight.device
            for name, tensor in _mimicnow_mirror_maps(goal_frames, dev).items():
                self.register_buffer("m_" + name, tensor, persistent=False)
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def _run_once(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.enc(self.goal_norm(goal)))
        o = self.obs_norm(obs_hist).flatten(-2)
        res = self.dec(torch.cat((z, o), dim=-1))
        return self.prior(res, goal)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if self.symmetric:
            n = obs_hist.shape[0]
            o2 = torch.cat((obs_hist, obs_hist[..., self.m_obs_perm] * self.m_obs_sign), dim=0)
            g2 = torch.cat((goal, goal[..., self.m_goal_perm] * self.m_goal_sign), dim=0)
            a2 = self._run_once(o2, g2)
            return 0.5 * (a2[:n] + a2[n:][..., self.m_act_perm] * self.m_act_sign)
        return self._run_once(obs_hist, goal)


class _PartyMimicFrozenMLP(nn.Module):
    """Exact mirror of PartyMimic/src/partymimic/networks.py FrozenMLP."""

    def __init__(self, inp: int, hidden: Sequence[int], out: int):
        super().__init__()
        dims = [int(inp), *(int(h) for h in hidden), int(out)]
        self.n = len(dims) - 1
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            self.register_buffer(f"w{i}", torch.zeros(b, a))
            self.register_buffer(f"b{i}", torch.zeros(b))
        self.register_buffer("mu", torch.zeros(inp))
        self.register_buffer("sd", torch.ones(inp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mu) / self.sd
        for i in range(self.n):
            x = F.linear(x, getattr(self, f"w{i}"), getattr(self, f"b{i}"))
            if i < self.n - 1:
                x = F.elu(x)
        return x


class _PartyMimicMHA(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = int(heads)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, y: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, n, d = x.shape
        sp = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(sp(self.q(x)), sp(self.k(y)), sp(self.v(y)), is_causal=causal)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / (10000.0 ** (i / d))
    return torch.stack((ang.sin(), ang.cos()), dim=-1).flatten(1)


class _PartyMimicXAttnEncoder(nn.Module):
    def __init__(self, obs_dim: int, frame_dim: int, K: int, hist: int, d: int = 128, heads: int = 4):
        super().__init__()
        self.K = int(K)
        self.obs_in = _make_elu_mlp(obs_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_h", _sinusoid(hist, d))
        self.ln_h1 = nn.LayerNorm(d)
        self.sa = _PartyMimicMHA(d, heads)
        self.ln_h2 = nn.LayerNorm(d)
        self.ff_h = _make_elu_mlp(d, [2 * d], d, act=nn.SiLU)
        self.q_mlp = _make_elu_mlp(d, [d], d, act=nn.SiLU)
        self.cmd = _make_elu_mlp(frame_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_c", _sinusoid(K, d))
        self.ln_q = nn.LayerNorm(d)
        self.xa = _PartyMimicMHA(d, heads)
        self.ln_s = nn.LayerNorm(d)
        self.ff = _make_elu_mlp(d, [2 * d], d, act=nn.SiLU)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, o_n: torch.Tensor, g_n: torch.Tensor) -> torch.Tensor:
        x = self.obs_in(o_n) + self.pos_h
        x = x + self.sa(self.ln_h1(x), self.ln_h1(x), causal=True)
        x = x + self.ff_h(self.ln_h2(x))
        q = self.q_mlp(x[:, -1:])
        Z = self.cmd(g_n.unflatten(-1, (self.K, -1))) + self.pos_c
        s = q + self.xa(self.ln_q(q), Z)
        s = s + self.ff(self.ln_s(s))
        return self.ln_out(s).squeeze(1)


class _PartyMimicPolicy(nn.Module):
    """Exact mirror of PartyMimic / BlinkMimic v2 / InstantTrack Policy."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        act_dim: int = NUM_JOINTS,
        hist: int = 10,
        z_dim: int = 32,
        enc_hidden: Sequence[int] = (2048, 1024, 512, 256),
        dec_hidden: Sequence[int] = (2048, 1024, 512, 256),
        ref_skip: tuple[int, Sequence[float], Sequence[float]] | None = None,
        ref_enc: str = "mlp",
        goal_frames: int = 10,
        xattn_dim: int = 128,
        xattn_heads: int = 4,
        obs_err: int = 0,
        kp_skip: tuple[Sequence[float], Sequence[int]] | None = None,
        kp_aux: int = 0,
        amp_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.hist = int(hist)
        self.obs_err = int(obs_err)
        self.amp_dtype = amp_dtype
        base = obs_dim - self.obs_err
        self.ref_off: int | None = None
        if ref_skip is not None:
            self.ref_off = int(ref_skip[0])
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        self.xattn = ref_enc == "xattn"
        if self.xattn:
            z_dim = int(xattn_dim)
            self.enc: nn.Module = _PartyMimicXAttnEncoder(
                base, goal_dim // goal_frames, goal_frames, self.hist, z_dim, xattn_heads
            )
        else:
            self.enc = _make_elu_mlp(goal_dim, enc_hidden, z_dim)
        self.dec = _make_elu_mlp(z_dim + base * self.hist + self.obs_err, dec_hidden, act_dim)
        self.obs_norm = _SimpleRunningNorm(obs_dim)
        self.goal_norm = _SimpleRunningNorm(goal_dim)
        self.kp2q: _PartyMimicFrozenMLP | None = None
        if kp_skip is not None:
            self.kp2q = _PartyMimicFrozenMLP(goal_dim, kp_skip[1], act_dim)
            self.register_buffer("kp_alpha", torch.tensor(kp_skip[0], dtype=torch.float32))
        self.aux = nn.Linear(z_dim, kp_aux) if kp_aux else None

    def _run_mlp(self, net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.amp_dtype is None or x.device.type != "cuda":
            return net(x)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            return net(x).float()

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        o_n = self.obs_norm(obs_hist)
        if self.obs_err:
            o = torch.cat((o_n[..., : -self.obs_err].flatten(-2), o_n[..., -1, -self.obs_err :]), dim=-1)
            o_n_base = o_n[..., : -self.obs_err]
        else:
            o = o_n.flatten(-2)
            o_n_base = o_n
        if self.xattn:
            z = self.enc(o_n_base, self.goal_norm(goal))
        else:
            z = torch.tanh(self._run_mlp(self.enc, self.goal_norm(goal)))
        a = self._run_mlp(self.dec, torch.cat((z, o), dim=-1))
        if self.ref_off is not None:
            q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]
            a = a + (q_ref - self.ref_q0) / self.ref_alpha
        if self.kp2q is not None:
            a = a + self.kp2q(goal) / self.kp_alpha
        return a


_XMIMIC_ACTS: dict[str, Any] = {
    "elu": F.elu,
    "silu": F.silu,
    "gelu": lambda x: F.gelu(x, approximate="tanh"),  # matches jax.nn.gelu default (approximate=True)
    "relu": F.relu,
    "mish": F.mish,
    "tanh": torch.tanh,
}


class _XMimicV4Layer(nn.Module):
    """Exact PyTorch mirror of one XMimic v4 JAX MLP layer (Linear + optional ln/rms/dyt + act)."""

    def __init__(self, layer_np: Mapping[str, np.ndarray], *, is_last: bool):
        super().__init__()
        b_np = np.asarray(layer_np["b"], dtype=np.float32)
        w_jax = np.asarray(layer_np["w"], dtype=np.float32)
        out_dim = int(b_np.shape[0])
        # CRITICAL: transpose JAX (in_dim, out_dim) -> PyTorch (out_dim, in_dim)
        w_pt = np.ascontiguousarray(w_jax[:, :out_dim].T)
        self.in_dim = int(w_pt.shape[1])
        self.out_dim = out_dim
        self.is_last = bool(is_last)
        self.register_buffer("weight", torch.from_numpy(w_pt))
        self.register_buffer("weight_bf16", torch.from_numpy(w_pt).to(torch.bfloat16))
        self.register_buffer("bias", torch.from_numpy(np.ascontiguousarray(b_np)))

        self.norm_kind = "none"
        if not self.is_last:
            if "ln_g" in layer_np:
                self.norm_kind = "ln"
                self.register_buffer(
                    "ln_g", torch.from_numpy(np.ascontiguousarray(layer_np["ln_g"], dtype=np.float32))
                )
                self.register_buffer(
                    "ln_b", torch.from_numpy(np.ascontiguousarray(layer_np["ln_b"], dtype=np.float32))
                )
            elif "rms_g" in layer_np:
                self.norm_kind = "rms"
                self.register_buffer(
                    "rms_g", torch.from_numpy(np.ascontiguousarray(layer_np["rms_g"], dtype=np.float32))
                )
            elif "dyt_a" in layer_np:
                self.norm_kind = "dyt"
                self.register_buffer(
                    "dyt_a", torch.from_numpy(np.ascontiguousarray(layer_np["dyt_a"], dtype=np.float32))
                )
                self.register_buffer(
                    "dyt_g", torch.from_numpy(np.ascontiguousarray(layer_np["dyt_g"], dtype=np.float32))
                )
                self.register_buffer(
                    "dyt_b", torch.from_numpy(np.ascontiguousarray(layer_np["dyt_b"], dtype=np.float32))
                )
            if "g" in layer_np:
                g_jax = np.asarray(layer_np["g"], dtype=np.float32)
                g_pt = np.ascontiguousarray(g_jax.T)
                self.register_buffer("gate_w", torch.from_numpy(g_pt))
                self.register_buffer("gate_w_bf16", torch.from_numpy(g_pt).to(torch.bfloat16))
            else:
                self.gate_w = None  # type: ignore[assignment]
                self.gate_w_bf16 = None  # type: ignore[assignment]
        else:
            self.gate_w = None  # type: ignore[assignment]
            self.gate_w_bf16 = None  # type: ignore[assignment]

    def forward(
        self,
        h: torch.Tensor,
        act_fn: Any,
        *,
        bf16_mm: bool = True,
        gate_src: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.in_dim > h.shape[-1]:
            h = F.pad(h, (0, self.in_dim - h.shape[-1]))
        if bf16_mm:
            # Exact mirror of xmimic/nets.py:90-93 (bf16 matmul, fp32 bias/norm/act)
            h = F.linear(h.to(torch.bfloat16), self.weight_bf16).float() + self.bias
        else:
            h = F.linear(h, self.weight, self.bias)
        if self.is_last:
            return h
        if self.norm_kind == "ln":
            mu = h.mean(dim=-1, keepdim=True)
            var = ((h - mu) ** 2).mean(dim=-1, keepdim=True)
            h = (h - mu) * torch.rsqrt(var + 1e-5) * self.ln_g + self.ln_b
        elif self.norm_kind == "rms":
            h = h * torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-5) * self.rms_g
        elif self.norm_kind == "dyt":
            h = torch.tanh(self.dyt_a * h) * self.dyt_g + self.dyt_b
        h = act_fn(h)
        if self.gate_w is not None and gate_src is not None:
            gx = gate_src[..., : self.gate_w.shape[1]]
            if bf16_mm:
                g_val = 1.0 + torch.tanh(F.linear(gx.to(torch.bfloat16), self.gate_w_bf16).float())
            else:
                g_val = 1.0 + torch.tanh(F.linear(gx, self.gate_w))
            h = h * g_val
        return h


def _xmimic_fold(x: torch.Tensor, n: int) -> torch.Tensor:
    """Exact PyTorch mirror of xmimic_v6/xmimic/nets.py:fold."""
    m = x.shape[-1]
    lead = x.shape[:-1]
    if m == n:
        return x
    if m > n:
        return x.reshape(*lead, 2, m // n, n // 2).sum(dim=-2).reshape(*lead, n) * math.sqrt(n / m)
    return torch.cat([x.reshape(*lead, 2, m // 2)] * (n // m), dim=-1).reshape(*lead, n) * math.sqrt(m / n)


_XMIMIC_V6_SIDE_PTS = [
    ("ankle_roll_link", (x, y, -0.03), 0.005)
    for x, y in ((-0.05, 0.025), (-0.05, -0.025), (0.12, 0.03), (0.12, -0.03))
] + [
    ("knee_link", (0.02, 0.0, 0.0), 0.05),
    ("knee_link", (0.02, 0.0, -0.12), 0.04),
    ("hip_roll_link", (0.03, 0.0, -0.05), 0.07),
    ("shoulder_yaw_link", (0.0, 0.0, -0.05), 0.04),
    ("elbow_link", (0.0, 0.0, -0.01), 0.04),
    ("wrist_yaw_link", (0.03, 0.0, 0.0), 0.035),
]
_XMIMIC_V6_MID_PTS = [
    ("pelvis", (0.0, 0.0, -0.08), 0.06),
    ("torso_link", (0.03, 0.0, 0.18), 0.09),
    ("torso_link", (0.0, 0.0, 0.43), 0.09),
]
_XMIMIC_V6_PBODY_FR = (1, 2, 3, 5, 7, 10)
_XMIMIC_V6_PBODY_P = 23
_XMIMIC_V6_PBODY_NEAR = 0.03


class _XMimicV6PolicyBody(nn.Module):
    """Exact PyTorch mirror of xmimic_v6/xmimic/pi_body.py (23-point local-pelvis FK)."""

    def __init__(self, kin: Any, part: int, default_q: Sequence[float], device: torch.device):
        super().__init__()
        self.kin = kin
        self.far = part in (1, 2)
        self.near = part in (1, 3)
        self.J = len(default_q)
        names = list(kin.body_names)
        pts = [(names.index("left_" + b), off, r) for b, off, r in _XMIMIC_V6_SIDE_PTS]
        pts += [(names.index("right_" + b), (x, -y, z), r) for b, (x, y, z), r in _XMIMIC_V6_SIDE_PTS]
        pts += [(names.index(b), off, r) for b, off, r in _XMIMIC_V6_MID_PTS]
        self.body_idx = [p[0] for p in pts]
        self.register_buffer("q0", torch.tensor(list(default_q), dtype=torch.float32, device=device))
        self.register_buffer("off", torch.tensor([p[1] for p in pts], dtype=torch.float32, device=device))
        self.register_buffer("r", torch.tensor([p[2] for p in pts], dtype=torch.float32, device=device))
        self.register_buffer("fr_idx", torch.tensor([f - 1 for f in _XMIMIC_V6_PBODY_FR], dtype=torch.long, device=device))

    def points(self, q: torch.Tensor, qd: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = q.shape[:-1]
        n = int(math.prod(lead)) if lead else 1
        q_f = q.reshape(n, self.J).float()
        qd_f = qd.reshape(n, self.J).float()
        w_f = w.reshape(n, 3).float()
        dev = q_f.device
        zero = torch.zeros((n, 3), dtype=torch.float32, device=dev)
        eye = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3, 3)
        p, R, v, om = self.kin.forward(zero, eye, zero, w_f, q_f, qd_f, all_bodies=True)
        pb = p[:, self.body_idx, :]
        Rb = R[:, self.body_idx, :, :]
        vb = v[:, self.body_idx, :]
        omb = om[:, self.body_idx, :]
        d = (Rb * self.off.unsqueeze(0).unsqueeze(2)).sum(dim=-1)
        xp = (pb + d).reshape(*lead, _XMIMIC_V6_PBODY_P, 3)
        vp = (vb + torch.cross(omb, d, dim=-1)).reshape(*lead, _XMIMIC_V6_PBODY_P, 3)
        return xp, vp

    def goal(self, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = goal.shape[:-1]
        J = self.J
        g_all = goal.reshape(*lead, -1, 15 + 2 * J)
        g = g_all.index_select(-2, self.fr_idx)
        c1 = g[..., 3:9:2]
        c2 = g[..., 4:9:2]
        up = torch.stack((c1[..., 2], c2[..., 2], c1[..., 0] * c2[..., 1] - c1[..., 1] * c2[..., 0]), dim=-1)
        x, v = self.points(g[..., 15 : 15 + J], 10.0 * g[..., 15 + J :], g[..., 12:15])
        h = g[..., 2:3] + (x * up.unsqueeze(-2)).sum(dim=-1) - self.r
        h = h - h.amin(dim=(-2, -1), keepdim=True)
        xf = x.reshape(*x.shape[:-2], 3 * _XMIMIC_V6_PBODY_P)
        vf = v.reshape(*v.shape[:-2], 3 * _XMIMIC_V6_PBODY_P)
        f = torch.cat((xf / 0.3, vf, h / 0.3, torch.exp(-h / _XMIMIC_V6_PBODY_NEAR)), dim=-1)
        return f.reshape(*lead, 8 * _XMIMIC_V6_PBODY_P * len(_XMIMIC_V6_PBODY_FR)), f[..., 0, :]

    def now(self, o: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
        J = self.J
        x, v = self.points(o[..., :J] + self.q0, o[..., J : 2 * J], o[..., 2 * J : 2 * J + 3])
        up = -o[..., 2 * J + 3 : 2 * J + 6].unsqueeze(-2)
        h = (x * up).sum(dim=-1) - self.r
        h = h - h.amin(dim=-1, keepdim=True)
        xf = x.reshape(*x.shape[:-2], 3 * _XMIMIC_V6_PBODY_P)
        vf = v.reshape(*v.shape[:-2], 3 * _XMIMIC_V6_PBODY_P)
        p3 = 3 * _XMIMIC_V6_PBODY_P
        e = torch.cat(((xf - 0.3 * first[..., :p3]) / 0.1, vf - first[..., p3 : 2 * p3]), dim=-1)
        return torch.cat((torch.clamp(e, -5.0, 5.0), h / 0.3, torch.exp(-h / _XMIMIC_V6_PBODY_NEAR), first), dim=-1)


class _XMimicV4Policy(nn.Module):
    """Exact PyTorch mirror of XMimic v4 & v6 JAX Policy (pi_encode + pi_apply + pi_skip + pi_body + prior)."""

    def __init__(
        self,
        enc_layers: Sequence[Mapping[str, np.ndarray]],
        dec_layers: Sequence[Mapping[str, np.ndarray]],
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        goal_mean: np.ndarray,
        goal_var: np.ndarray,
        *,
        pi_act: str = "elu",
        ref_offset: int = 15,
        default_q: Sequence[float] | None = None,
        alpha: Sequence[float] | None = None,
        pi_skip: int = 0,
        pi_res: bool = False,
        pbody: _XMimicV6PolicyBody | None = None,
        action_prior_rho: float = 0.0,
        kd_over_kp: Sequence[float] | None = None,
    ):
        super().__init__()
        if pi_act not in _XMIMIC_ACTS:
            raise ValueError(f"Unsupported XMimic pi_act={pi_act!r}; expected one of {tuple(_XMIMIC_ACTS)}")
        self.pi_act_name = str(pi_act)
        self.act_fn = _XMIMIC_ACTS[self.pi_act_name]
        self.ref_off = int(ref_offset)
        self.pi_skip_dims = 73 * int(pi_skip)
        self.pi_res = bool(pi_res)
        self.pbody = pbody
        self.action_prior_rho = float(action_prior_rho)

        self.enc = nn.ModuleList(
            [_XMimicV4Layer(layer, is_last=(i == len(enc_layers) - 1)) for i, layer in enumerate(enc_layers)]
        )
        self.dec = nn.ModuleList(
            [_XMimicV4Layer(layer, is_last=(i == len(dec_layers) - 1)) for i, layer in enumerate(dec_layers)]
        )
        self.obs_norm = _SimpleRunningNorm(int(obs_mean.shape[0]), eps=1e-2)
        self.goal_norm = _SimpleRunningNorm(int(goal_mean.shape[0]), eps=1e-2)
        with torch.no_grad():
            self.obs_norm.mean.copy_(torch.from_numpy(np.ascontiguousarray(obs_mean, dtype=np.float32)))
            self.obs_norm.var.copy_(torch.from_numpy(np.ascontiguousarray(obs_var, dtype=np.float32)))
            self.goal_norm.mean.copy_(torch.from_numpy(np.ascontiguousarray(goal_mean, dtype=np.float32)))
            self.goal_norm.var.copy_(torch.from_numpy(np.ascontiguousarray(goal_var, dtype=np.float32)))

        q0 = default_joint_pos_list() if default_q is None else list(default_q)
        al = [action_scale(n) for n in G1_JOINT_NAMES] if alpha is None else list(alpha)
        kk = (
            [_kd(motor_of(n)[2]) / _kp(motor_of(n)[2]) for n in G1_JOINT_NAMES]
            if kd_over_kp is None
            else list(kd_over_kp)
        )
        self.register_buffer("ref_q0", torch.tensor(q0, dtype=torch.float32))
        self.register_buffer("ref_alpha", torch.tensor(al, dtype=torch.float32))
        self.register_buffer("ref_kd_over_kp", torch.tensor(kk, dtype=torch.float32))

    def _run_mlp(self, layers: nn.ModuleList, x: torch.Tensor, *, bf16_mm: bool, res: bool = False) -> torch.Tensor:
        h = x
        for i, layer in enumerate(layers):
            prev = h
            h = layer(h, self.act_fn, bf16_mm=bf16_mm, gate_src=x)
            if res and i > 0 and (not layer.is_last):
                h = h + _xmimic_fold(prev, layer.out_dim)
        return h

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, *, bf16_mm: bool = True) -> torch.Tensor:
        o = self.obs_norm(obs_hist).flatten(-2)
        g_n = self.goal_norm(goal)
        if self.pbody is not None:
            far_f, first_f = self.pbody.goal(goal)
        else:
            far_f, first_f = None, None
        enc_in = torch.cat((g_n, far_f), dim=-1) if (self.pbody is not None and self.pbody.far and far_f is not None) else g_n
        z = torch.tanh(self._run_mlp(self.enc, enc_in, bf16_mm=bf16_mm, res=False))
        if self.pi_skip_dims > 0:
            z = torch.cat((z, g_n[..., : self.pi_skip_dims]), dim=-1)
        if self.pbody is not None and self.pbody.near and first_f is not None:
            dec_in = torch.cat((z, o, self.pbody.now(obs_hist[..., -1, :], first_f)), dim=-1)
        else:
            dec_in = torch.cat((z, o), dim=-1)
        a = self._run_mlp(self.dec, dec_in, bf16_mm=bf16_mm, res=self.pi_res)
        J = a.shape[-1]
        q_ref = goal[..., self.ref_off : self.ref_off + J]
        if self.action_prior_rho > 0.0:
            qd_ref = goal[..., self.ref_off + J : self.ref_off + 2 * J] * 10.0
            prior = (q_ref - self.ref_q0 + self.action_prior_rho * self.ref_kd_over_kp * qd_ref) / self.ref_alpha
        else:
            prior = (q_ref - self.ref_q0) / self.ref_alpha
        return a + prior


# ============================================================================
# Unified Deployable Policy Adapters (All 7 Methods, Zero Privileged Leakage)
# ============================================================================


class PolicyAdapter(ABC):
    """Unified zero-sync deployable actor interface over SuperMimicManagerBasedRlEnv."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        policy_mode: str,
        device: torch.device,
    ):
        self.env = env
        self.mdp = cast(MDP, env.supermimic_mdp)
        self.motion = self.mdp.motion
        self.kin = self.mdp.kin
        self.num_envs = int(env.num_envs)
        self.device = device
        self.policy_mode = str(policy_mode)
        self.resolved_policy_mode = str(policy_mode)
        self.policy_type = "unknown"
        self.actor_key = "unknown"
        self.deployable_verified = True
        self.uses_residual_action = False

        # Exact G1 PD / action-scale / ctrl-clip constants (verified 0.0 diff across all repos)
        self.default_q = self.mdp.default_q.to(device).float()
        self.alpha = torch.tensor(
            [action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device
        )
        self.inv_alpha = 1.0 / self.alpha
        kp = torch.tensor([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
        effort = torch.tensor([motor_of(n)[0] for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
        ext = effort / kp
        self.ctrl_lo = self.kin.q_lo.to(device).float() - ext
        self.ctrl_hi = self.kin.q_hi.to(device).float() + ext

    @abstractmethod
    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        """Reset internal observation history and policy-space prev_a for all envs."""

    @abstractmethod
    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        """Reset internal observation history and policy-space prev_a for ``env_ids``."""

    @abstractmethod
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Return deterministic action in Uni-SuperMimic env action space: q_tgt = q0 + alpha * a."""


class UniSuperMimicAdapter(PolicyAdapter):
    """Adapter 1: Uni-SuperMimic (format-1 & format-2 checkpoints, MLP & JointTokenPolicy)."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        policy_mode: str,
        device: torch.device,
    ):
        super().__init__(env, policy_mode, device)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        model_spec = model_spec_from_checkpoint(checkpoint)
        current = checkpoint.get("format") == CHECKPOINT_FORMAT
        args = checkpoint["config"] if current else checkpoint["args"]
        amp_mode = cast("Literal['none', 'bf16']", str(args.get("amp", "none")))
        config = SuperMimicConfig(amp=amp_mode)

        # Select EMA vs online weights cleanly
        if current:
            models = checkpoint["models"]
            if policy_mode == "online":
                if "policy_live" in models:
                    state = models["policy_live"]
                    self.actor_key = "models.policy_live"
                    self.resolved_policy_mode = "online"
                elif "online_policy" in models:
                    state = models["online_policy"]
                    self.actor_key = "models.online_policy"
                    self.resolved_policy_mode = "online"
                else:
                    state = models["policy"]
                    self.actor_key = "models.policy"
                    self.resolved_policy_mode = "ema_only_in_ckpt"
            else:
                state = models["policy"]
                self.actor_key = "models.policy"
                self.resolved_policy_mode = "ema"
        else:
            if policy_mode == "online" and "pi_live" in checkpoint:
                state = checkpoint["pi_live"]
                self.actor_key = "pi_live"
                self.resolved_policy_mode = "online"
            else:
                state = checkpoint["pi"]
                self.actor_key = "pi"
                self.resolved_policy_mode = "ema" if "pi_live" in checkpoint else "deployed"

        # Support BOTH current 93D obs ([g_b, w_b, q-q0, qd, a_prev]) and legacy 99D obs
        # ([q-q0, qd, w_b, g_b, a_prev, mat_to_6d(R^T @ ref_R)]) automatically!
        ckpt_obs_dim = int(state["obs_norm.mean"].shape[0]) if "obs_norm.mean" in state else int(self.mdp.obs_dim)
        self._legacy_obs_99 = ckpt_obs_dim == 99
        if self._legacy_obs_99:
            from types import SimpleNamespace

            mdp_proxy = SimpleNamespace(
                obs_dim=99,
                goal_dim=self.mdp.goal_dim,
                goal_frames=self.mdp.goal_frames,
                history_length=self.mdp.history_length,
                codec=self.mdp.codec,
            )
            self.policy = cast(Any, actor_factory_for_spec(model_spec)(mdp_proxy, config)).to(device)
        else:
            self.policy = cast(Any, actor_factory_for_spec(model_spec)(self.mdp, config)).to(device)

        self.policy.load_state_dict(state)
        self.policy.eval()
        arch_name = model_spec["policy"]["name"]
        obs_tag = "_obs99" if self._legacy_obs_99 else ""
        self.policy_type = f"unisupermimic/{arch_name}{obs_tag}"
        self.hist_len = int(self.mdp.history_length)
        self.obs_hist = torch.zeros((self.num_envs, self.hist_len, ckpt_obs_dim), device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        del record
        self.fresh.fill_(True)

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        del record
        self.fresh[env_ids] = True

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        state = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        aux = {"f": f}
        if self._legacy_obs_99:
            _, R, _, w_world, q, qd = state
            Rt = R.transpose(-1, -2)
            g_b = -R[..., 2, :]
            w_body = matvec(Rt, w_world)
            ref_R = self.motion.ref_state(f)[1]
            rel_rot6 = mat_to_6d(matmul(Rt, ref_R))
            obs = torch.cat((q - self.default_q, qd, w_body, g_b, record["a_prev"], rel_rot6), dim=-1)
        else:
            obs = self.mdp.observe(state, record["a_prev"], record["xi"], aux)
        shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), dim=1)
        self.obs_hist.copy_(
            torch.where(self.fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted)
        )
        self.fresh.zero_()
        goal = self.mdp.goal(state, aux)
        return self.policy(self.obs_hist, goal).float()


class MimicNowAdapter(PolicyAdapter):
    """Adapter 2: MimicNow (99D obs + ReferenceActionPrior + sagittal Mirror equivariance)."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        policy_mode: str,
        device: torch.device,
    ):
        super().__init__(env, policy_mode, device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        arch = ck.get("architecture", {})
        cargs = ck.get("args", {})
        self.goal_frames = int(arch.get("goal_frames", cargs.get("goal_frames", 10)))
        self.hist_len = int(arch.get("hist", cargs.get("hist", 10)))
        obs_dim = int(arch.get("obs_dim", 99))
        assert obs_dim == 99, f"MimicNow adapter expects obs_dim=99, got {obs_dim}"
        z_dim = int(arch.get("z_dim", 32))
        hidden = tuple(arch.get("policy_hidden", cargs.get("policy_hidden", (2048, 1024, 512, 256))))
        enc_hidden = arch.get("encoder_hidden", None)
        action_prior = str(arch.get("action_prior", cargs.get("action_prior", "off")))
        action_prior_rho = float(arch.get("action_prior_rho", cargs.get("action_prior_rho", 0.0)))

        if policy_mode == "online" and "pi_live" in ck:
            sd = ck["pi_live"]
            self.actor_key = "pi_live"
            self.resolved_policy_mode = "online"
        else:
            sd = ck["pi"]
            self.actor_key = "pi"
            self.resolved_policy_mode = str(ck.get("policy_source", "ema"))

        self.policy = _MimicNowPolicy(
            obs_dim=obs_dim,
            goal_dim=73 * self.goal_frames,
            hist=self.hist_len,
            z_dim=z_dim,
            hidden=hidden,
            encoder_hidden=enc_hidden,
            action_prior=action_prior,
            action_prior_rho=action_prior_rho,
        ).to(device)
        self.policy.load_state_dict(sd)
        self.policy.eval()

        sym_tag = "sym_" if self.policy.symmetric else ""
        self.policy_type = f"mimicnow/{sym_tag}mlp_{action_prior}"
        self.uses_residual_action = (action_prior != "off")
        self.obs_hist = torch.zeros((self.num_envs, self.hist_len, obs_dim), device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        del record
        self.fresh.fill_(True)

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        del record
        self.fresh[env_ids] = True

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        _, R, _, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        a_prev = record["a_prev"]
        Rt = R.transpose(-1, -2)
        g_b = -R[..., 2, :]
        w_body = matvec(Rt, w_world)
        ref_R = self.motion.ref_state(f)[1]
        rel_rot6 = mat_to_6d(matmul(Rt, ref_R))
        obs = torch.cat((q - self.default_q, qd, w_body, g_b, a_prev, rel_rot6), dim=-1)

        shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), dim=1)
        self.obs_hist.copy_(
            torch.where(self.fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted)
        )
        self.fresh.zero_()

        goal = self.motion.goal(f, self.goal_frames)
        # Exact FP32 inference matching MimicNow scripts/evaluate.py (no TF32, no BF16)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return self.policy(self.obs_hist, goal).float()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class PartyMimicAdapter(PolicyAdapter):
    """Adapter 3: PartyMimic (99D or 126D w/ obs_err='kp', ref_skip, MLP or XAttn)."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        policy_mode: str,
        device: torch.device,
    ):
        super().__init__(env, policy_mode, device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        a_ = ck.get("args", {})
        self.interface = str(a_.get("interface", "joint"))
        self.obs_err_mode = str(a_.get("obs_err", "none"))
        if self.interface != "joint":
            raise ValueError(
                f"PartyMimicAdapter currently supports interface='joint' (got {self.interface!r})"
            )
        if self.obs_err_mode not in ("none", "kp"):
            raise ValueError(f"Unsupported PartyMimic obs_err={self.obs_err_mode!r}")
        if a_.get("grip", False):
            raise ValueError("PartyMimic grip policies are not supported in standard locomotion eval")

        self.goal_frames = int(a_.get("goal_frames", 10))
        self.hist_len = int(a_.get("hist", 10))
        self.obs_err_dim = 27 if self.obs_err_mode == "kp" else 0
        obs_dim = 99 + self.obs_err_dim
        goal_dim = 73 * self.goal_frames

        def _parse_widths(key: str, default: tuple[int, ...]) -> tuple[int, ...]:
            v = a_.get(key)
            if v is None:
                return default
            if isinstance(v, str):
                return tuple(int(x) for x in v.split(","))
            return tuple(int(x) for x in v)

        enc_h = _parse_widths("enc_hidden", (2048, 1024, 512, 256))
        dec_h = _parse_widths("dec_hidden", (2048, 1024, 512, 256))
        ref_skip = None
        if bool(a_.get("pi_ref_skip", False)):
            ref_skip = (15, default_joint_pos_list(), [action_scale(n) for n in G1_JOINT_NAMES])
        ref_enc = str(a_.get("ref_enc", "mlp"))
        kp_aux = int(self.goal_frames * NUM_JOINTS) if float(a_.get("kp_aux", 0.0)) > 0 else 0

        if policy_mode == "online" and "pi_live" in ck:
            sd = ck["pi_live"]
            self.actor_key = "pi_live"
            self.resolved_policy_mode = "online"
        else:
            sd = ck["pi"]
            self.actor_key = "pi"
            self.resolved_policy_mode = "ema" if "pi_live" in ck else "deployed"

        self.policy = _PartyMimicPolicy(
            obs_dim=obs_dim,
            goal_dim=goal_dim,
            act_dim=NUM_JOINTS,
            hist=self.hist_len,
            z_dim=32,
            enc_hidden=enc_h,
            dec_hidden=dec_h,
            ref_skip=ref_skip,
            ref_enc=ref_enc,
            goal_frames=self.goal_frames,
            xattn_dim=int(a_.get("xattn_dim", 128)),
            xattn_heads=int(a_.get("xattn_heads", 4)),
            obs_err=self.obs_err_dim,
            kp_aux=kp_aux,
        ).to(device)
        self.policy.load_state_dict(sd)
        self.policy.eval()

        self.policy_type = f"partymimic/{ref_enc}_{self.obs_err_mode}"
        self.uses_residual_action = ref_skip is not None
        self.obs_hist = torch.zeros((self.num_envs, self.hist_len, obs_dim), device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
        self._kp_idx = list(PM_KP_TRACKED_IDX)
        self._kp_err_fn = (
            torch.compile(self._compute_kp_err)
            if bool(getattr(env._supermimic_command.cfg, "compile", False))
            else self._compute_kp_err
        )

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        del record
        self.fresh.fill_(True)

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        del record
        self.fresh[env_ids] = True

    def _compute_kp_err(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        f: torch.Tensor,
    ) -> torch.Tensor:
        """Exact PartyMimic MDP.kp_err (27D): 100% deployable (IMU tilt + joint encoders + ref)."""
        body_p, body_R, _, _ = self.kin.forward(p, R, v, w, q, qd)
        Ht = _yaw_mat_exact(R).transpose(-1, -2).unsqueeze(-3)
        bp = matvec(Ht, body_p[:, self._kp_idx, :] - p.unsqueeze(-2))  # (N, 5, 3)
        bR = matmul(Ht, body_R[:, self._kp_idx, :, :])                 # (N, 5, 3, 3)

        ref_p, ref_R = self.motion.ref_state(f)[:2]
        ref_bp_all, ref_bR_all = self.motion.body_state(f)[:2]
        Ht_ref = _yaw_mat_exact(ref_R).transpose(-1, -2).unsqueeze(-3)
        rp = matvec(Ht_ref, ref_bp_all[:, self._kp_idx, :] - ref_p.unsqueeze(-2))
        rR = matmul(Ht_ref, ref_bR_all[:, self._kp_idx, :, :])

        e_R = so3_log(matmul(rR.transpose(-1, -2), bR))  # (N, 5, 3)
        return torch.cat(
            ((bp - rp)[:, 1:, :].flatten(-2), e_R[:, 1:, :].flatten(-2), e_R[:, 0, :]),
            dim=-1,
        )

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        p, R, v, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        a_prev = record["a_prev"]
        Rt = R.transpose(-1, -2)
        g_b = -R[..., 2, :]
        w_body = matvec(Rt, w_world)
        ref_R = self.motion.ref_state(f)[1]
        rel_rot6 = mat_to_6d(matmul(Rt, ref_R))
        parts = [q - self.default_q, qd, w_body, g_b, a_prev, rel_rot6]
        if self.obs_err_dim > 0:
            parts.append(self._kp_err_fn(p, R, v, w_world, q, qd, f))
        obs = torch.cat(parts, dim=-1)

        shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), dim=1)
        self.obs_hist.copy_(
            torch.where(self.fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted)
        )
        self.fresh.zero_()

        goal = self.motion.goal(f, self.goal_frames)
        return self.policy(self.obs_hist, goal).float()


class _NablaStyleBaseAdapter(PolicyAdapter):
    """Shared deployable observation & residual-action conversion for NablaMimic / SymSAPO / GSAC.

    Computes 100% on-the-fly from MotionLib (zero full-library precomputation -> works on
    47.3M-frame BONES-SEED with < 20 MB extra VRAM!).
    """

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        policy_mode: str,
        device: torch.device,
        *,
        obs_hist_len: int,
        goal_steps: int,
        residual_action: bool,
        ori_mode: str = "full6d",
        obs_applied_action: bool = False,
        goal_offsets: Sequence[int] | None = None,
        anchor_body: str = "torso",
        obs_ori_hist: bool = False,
        goal_rel_pos_full6d: bool = False,
    ):
        super().__init__(env, policy_mode, device)
        self.obs_hist_len = int(obs_hist_len)
        self.goal_steps = int(goal_steps)
        self.uses_residual_action = bool(residual_action)
        self.ori_mode = str(ori_mode)
        self.obs_applied_action = bool(obs_applied_action)
        if anchor_body not in ("torso", "pelvis"):
            raise ValueError(f"Unsupported anchor_body={anchor_body!r}; expected 'torso' or 'pelvis'")
        self.anchor_body = str(anchor_body)
        self.obs_ori_hist = bool(obs_ori_hist)
        self.goal_rel_pos_full6d = bool(goal_rel_pos_full6d)
        self.hist_frame_dim = 99 if self.obs_ori_hist else 93
        self.proprio_hist = torch.zeros((self.num_envs, self.obs_hist_len, self.hist_frame_dim), device=device)
        self.prev_a_nm = torch.zeros((self.num_envs, NUM_JOINTS), device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
        if goal_offsets is not None and len(goal_offsets) > 0:
            go_list = [int(x) for x in goal_offsets]
            if len(go_list) != self.goal_steps:
                raise ValueError(
                    f"len(goal_offsets)={len(go_list)} != goal_steps={self.goal_steps}"
                )
            self._goal_offsets = torch.tensor(go_list, dtype=torch.long, device=device)
        else:
            self._goal_offsets = torch.arange(self.goal_steps, dtype=torch.long, device=device)
        # Precompute exact ancestor chain pelvis -> torso_link (3 joints) for O(1) torso FK
        chain: list[int] = []
        idx_b = int(self.kin.tracked_idx[NM_TORSO_TRACKED_IDX])
        while idx_b > 0:
            chain.append(idx_b)
            idx_b = int(self.kin.parent[idx_b])
        chain.reverse()
        self._torso_chain = tuple(chain)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        del record
        self.prev_a_nm.zero_()
        self.fresh.fill_(True)

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        del record
        self.prev_a_nm[env_ids] = 0.0
        self.fresh[env_ids] = True

    def _compute_proprio_and_push(
        self,
        R: torch.Tensor,
        w_world: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        *,
        ori6: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact 93D (or 99D with obs_ori_hist=True) deployable NablaMimic proprioception."""
        Rt = R.transpose(-1, -2)
        w_body = matvec(Rt, w_world)
        grav_b = -R[..., 2, :]
        prop = torch.cat(
            (
                q - self.default_q,
                qd * NM_SCALE_JVEL,
                w_body * NM_SCALE_AVEL,
                grav_b,
                self.prev_a_nm,
            ),
            dim=-1,
        )
        if self.obs_ori_hist:
            assert ori6 is not None, "ori6 is required when obs_ori_hist=True"
            frame_feat = torch.cat((prop, ori6), dim=-1)
        else:
            frame_feat = prop
        shifted = torch.cat((self.proprio_hist[:, 1:], frame_feat.unsqueeze(1)), dim=1)
        self.proprio_hist.copy_(
            torch.where(
                self.fresh[:, None, None], frame_feat.unsqueeze(1).expand_as(self.proprio_hist), shifted
            )
        )
        self.fresh.zero_()
        return self.proprio_hist.reshape(self.num_envs, self.obs_hist_len * self.hist_frame_dim)

    def _compute_goal_ref_68d(self, f: torch.Tensor) -> torch.Tensor:
        """Exact on-the-fly NablaMimic 68D per-frame reference goal for f+0 .. f+(K-1)."""
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        idx = torch.minimum(f.unsqueeze(-1) + self._goal_offsets.unsqueeze(0), clip_end.unsqueeze(-1))
        B, K = idx.shape
        flat_idx = idx.reshape(-1)
        ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd = self.motion.ref_state(flat_idx)
        grav = -ref_R[..., 2, :]
        w_body = matvec(ref_R.transpose(-1, -2), ref_w)
        lin_h = matvec(_yaw_mat_exact(ref_R).transpose(-1, -2), ref_v)
        feat = torch.cat(
            (
                ref_q - self.default_q,
                ref_qd * NM_SCALE_JVEL,
                grav,
                w_body * NM_SCALE_AVEL,
                lin_h,
                ref_p[..., 2:3],
            ),
            dim=-1,
        )
        return feat.reshape(B, K * 68)

    def _compute_goal_ref_73d(self, f: torch.Tensor) -> torch.Tensor:
        """Exact on-the-fly 73D per-frame future goal:
        [dp3=H_t(p_k-p_f), rot6d=col6d(H_t R_k), v_local3, 0.5*w_local3, q_k-q0, 0.2*qd_k].
        """
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        idx = torch.minimum(f.unsqueeze(-1) + self._goal_offsets.unsqueeze(0), clip_end.unsqueeze(-1))
        B, K = idx.shape
        cur_p, cur_R = self.motion.ref_state(f)[:2]
        heading_t = _yaw_mat_exact(cur_R).transpose(-1, -2).unsqueeze(1)
        flat_idx = idx.reshape(-1)
        ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd = self.motion.ref_state(flat_idx)
        ref_p = ref_p.reshape(B, K, 3)
        ref_R = ref_R.reshape(B, K, 3, 3)
        ref_v = ref_v.reshape(B, K, 3)
        ref_w = ref_w.reshape(B, K, 3)
        ref_q = ref_q.reshape(B, K, NUM_JOINTS)
        ref_qd = ref_qd.reshape(B, K, NUM_JOINTS)
        dp3 = matvec(heading_t, ref_p - cur_p.unsqueeze(1))
        rot6d = _mat_to_6d_colmajor(matmul(heading_t, ref_R))
        Rt = ref_R.transpose(-1, -2)
        v_local = matvec(Rt, ref_v)
        w_local = matvec(Rt, ref_w) * NM_SCALE_AVEL
        feat = torch.cat(
            (dp3, rot6d, v_local, w_local, ref_q - self.default_q, ref_qd * NM_SCALE_JVEL),
            dim=-1,
        )
        return feat.reshape(B, K * 73)

    def _compute_torso_R(self, R_pelvis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Exact pelvis -> torso_link rotation along the 3-joint waist chain (matches kin.forward bit-for-bit)."""
        from unisupermimic.contracts.geometry import axis_angle_to_mat

        R_cur = R_pelvis
        for b_idx in self._torso_chain:
            j_idx = self.kin.joint_idx[b_idx]
            R_off = matmul(R_cur, self.kin.off_R[b_idx])
            R_cur = matmul(R_off, axis_angle_to_mat(self.kin.axes[b_idx], q[..., j_idx]))
        return R_cur

    def _compute_anchor_ori6d(
        self,
        p: torch.Tensor,
        R: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        f: torch.Tensor,
    ) -> torch.Tensor:
        """Exact 6D column-major anchor orientation error (torso, pelvis, or IMU tilt_only)."""
        del p, v, w, qd
        if self.ori_mode == "tilt_only":
            ref_R = self.motion.ref_state(f)[1]
            return _compute_tilt_ori6d_colmajor(R, ref_R)
        if self.anchor_body == "pelvis":
            ref_R = self.motion.ref_state(f)[1]
            R_rel = matmul(R.transpose(-1, -2), ref_R)
            return _mat_to_6d_colmajor(R_rel)
        body_R = self._compute_torso_R(R, q)
        if self.motion.compact:
            ref_state = self.motion.ref_state(f)
            ref_body_R = self._compute_torso_R(ref_state[1], ref_state[4])
        else:
            ref_body_R = self.motion.body_state(f)[1][:, NM_TORSO_TRACKED_IDX]
        R_rel = matmul(body_R.transpose(-1, -2), ref_body_R)
        return _mat_to_6d_colmajor(R_rel)

    def _nm_action_to_env_action(self, a_nm: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """Convert NablaMimic/GSAC/NablaPO policy action a_nm -> Uni-SuperMimic env_action."""
        if self.uses_residual_action:
            clip_end = self.motion.clip_end[self.motion.clip_id[f]]
            f_next = torch.minimum(f + 1, clip_end)
            base = self.motion.ref_state(f_next)[4]  # ref_q[f_next]
        else:
            base = self.default_q.unsqueeze(0)
        q_target = torch.clamp(base + self.alpha * a_nm, self.ctrl_lo, self.ctrl_hi)
        if self.obs_applied_action:
            self.prev_a_nm.copy_((q_target - base) * self.inv_alpha)
        else:
            self.prev_a_nm.copy_(a_nm)
        return (q_target - self.default_q) * self.inv_alpha


class NablaMimicAdapter(_NablaStyleBaseAdapter):
    """Adapters 4 & 5: Official JAX NablaMimic (.pkl/.npz) AND PyTorch nablamimic_pt (.pt)."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        method: str,
        policy_mode: str,
        device: torch.device,
        *,
        residual_action_override: bool | None = None,
    ):
        from nablamimic_pt.nets import ACTOR_HIDDEN, ACTOR_LATENT, SuperMimicActor

        self._jax_obs_norm: tuple[torch.Tensor, torch.Tensor] | None = None
        self._jax_ppo_net: nn.Sequential | None = None
        self._anchor_to_decoder = True
        self.actor_net: nn.Module | None = None

        if method == "nablamimic_jax" or ckpt_path.suffix in (".pkl", ".npz"):
            ck = _load_jax_checkpoint(ckpt_path)
            if policy_mode == "online" and "actor" in ck:
                akey = "actor"
                resolved = "online"
            elif "actor_ema" in ck and ck["actor_ema"] is not None:
                akey = "actor_ema"
                resolved = "ema"
            else:
                akey = "actor"
                resolved = "online"
            p_dict = ck[akey]

            # Infer residual_action from sibling config.json unless explicitly overridden
            res_act = residual_action_override
            if res_act is None:
                for cand in (ckpt_path.parent.parent / "config.json", ckpt_path.parent / "config.json"):
                    if cand.is_file():
                        cfg_j = json.loads(cand.read_text())
                        if "residual_action" in cfg_j:
                            res_act = bool(cfg_j["residual_action"])
                            break
            if res_act is None:
                res_act = True

            if "obs_norm" in p_dict:
                m_np, v_np = p_dict["obs_norm"]
                self._jax_obs_norm = (
                    torch.as_tensor(np.asarray(m_np, dtype=np.float32), device=device),
                    torch.as_tensor(np.asarray(v_np, dtype=np.float32), device=device),
                )

            if "net" in p_dict:
                # PPO MLP checkpoint
                layers_np = p_dict["net"]
                in_d = int(np.asarray(layers_np[0][0]).shape[0])
                hidden = [int(np.asarray(w).shape[1]) for w, _ in layers_np[:-1]]
                out_d = int(np.asarray(layers_np[-1][1]).shape[0])
                hist_len = 10
                goal_steps = (in_d - hist_len * 93 - 6) // 68
                super().__init__(
                    env,
                    policy_mode,
                    device,
                    obs_hist_len=hist_len,
                    goal_steps=goal_steps,
                    residual_action=res_act,
                )
                net = _make_elu_mlp(in_d, hidden, out_d).to(device)
                lins = [m for m in net if isinstance(m, nn.Linear)]
                with torch.no_grad():
                    for lin, (w_np, b_np) in zip(lins, layers_np):
                        lin.weight.copy_(torch.as_tensor(np.asarray(w_np, dtype=np.float32).T, device=device))
                        lin.bias.copy_(torch.as_tensor(np.asarray(b_np, dtype=np.float32), device=device))
                net.eval()
                self._jax_ppo_net = net
                self.policy_type = "nablamimic_jax/ppo_mlp"
            else:
                enc_np = p_dict["enc"]
                dec_np = p_dict["dec"]
                enc_in = int(np.asarray(enc_np[0][0]).shape[0])
                dec_in = int(np.asarray(dec_np[0][0]).shape[0])
                enc_hidden = tuple(int(np.asarray(w).shape[1]) for w, _ in enc_np[:-1])
                latent = int(np.asarray(enc_np[-1][1]).shape[0])
                has_anc_dec = "anchor_dec" in p_dict
                self._anchor_to_decoder = has_anc_dec
                anc_k = int(np.asarray(p_dict["anchor_dec"]).shape[-1]) if has_anc_dec else 0
                goal_steps = enc_in // 68 if has_anc_dec else (enc_in - 6) // 68
                hist_len = (dec_in - latent - anc_k) // 93
                super().__init__(
                    env,
                    policy_mode,
                    device,
                    obs_hist_len=hist_len,
                    goal_steps=goal_steps,
                    residual_action=res_act,
                )
                actor = SuperMimicActor(
                    hidden=enc_hidden,
                    latent=latent,
                    goal_ref_dim=enc_in,
                    hist_dim=hist_len * 93,
                    anchor_dim=anc_k,
                    action_dim=NUM_JOINTS,
                ).to(device)
                actor.from_jax_dict_(p_dict)
                actor.eval()
                self.actor_net = actor
                self.policy_type = "nablamimic_jax/enc_dec"
            self.actor_key = akey
            self.resolved_policy_mode = resolved
        else:
            # PyTorch nablamimic_pt checkpoint (.pt)
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ck.get("config", {})
            if policy_mode == "online" and "actor" in ck:
                akey = "actor"
                resolved = "online"
            elif ck.get("actor_ema") is not None:
                akey = "actor_ema"
                resolved = "ema"
            else:
                akey = "actor"
                resolved = "online"
            res_act = (
                bool(residual_action_override)
                if residual_action_override is not None
                else bool(cfg.get("residual_action", True))
            )
            hidden = tuple(cfg.get("actor_hidden", ACTOR_HIDDEN))
            latent = int(cfg.get("actor_latent", ACTOR_LATENT))
            sd = ck[akey]
            enc_in = int(sd["enc.0.weight"].shape[1])
            dec_in = int(sd["dec.0.weight"].shape[1])
            goal_steps = enc_in // 68
            hist_len = (dec_in - latent - 6) // 93
            super().__init__(
                env,
                policy_mode,
                device,
                obs_hist_len=hist_len,
                goal_steps=goal_steps,
                residual_action=res_act,
            )
            actor = SuperMimicActor(
                hidden=hidden,
                latent=latent,
                goal_ref_dim=enc_in,
                hist_dim=hist_len * 93,
                anchor_dim=6,
                action_dim=NUM_JOINTS,
            ).to(device)
            actor.load_state_dict(sd)
            actor.eval()
            self.actor_net = actor
            self.actor_key = akey
            self.resolved_policy_mode = resolved
            self.policy_type = "nablamimic_g1cuda/enc_dec"

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        p, R, v, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        hist_flat = self._compute_proprio_and_push(R, w_world, q, qd)
        g_ref = self._compute_goal_ref_68d(f)
        anc6 = self._compute_anchor_ori6d(p, R, v, w_world, q, qd, f)
        goal = torch.cat((g_ref, anc6), dim=-1)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if self._jax_ppo_net is not None:
                x = torch.cat((hist_flat, goal), dim=-1)
                if self._jax_obs_norm is not None:
                    mu, var = self._jax_obs_norm
                    x = torch.clamp((x - mu) * torch.rsqrt(var + 1e-5), -10.0, 10.0)
                a_nm = self._jax_ppo_net(x).float()
            else:
                assert self.actor_net is not None
                h_in, g_in = hist_flat, goal
                if self._jax_obs_norm is not None:
                    mu, var = self._jax_obs_norm
                    x = torch.cat((hist_flat, goal), dim=-1)
                    x = torch.clamp((x - mu) * torch.rsqrt(var + 1e-5), -10.0, 10.0)
                    h_in = x[..., : hist_flat.shape[-1]]
                    g_in = x[..., hist_flat.shape[-1] :]
                if self._anchor_to_decoder:
                    a_nm = self.actor_net(h_in, g_in).float()
                else:
                    # Non-anchor-to-decoder legacy JAX actor: full goal into encoder
                    z = torch.tanh(self.actor_net.enc(g_in))  # type: ignore[union-attr]
                    a_nm = self.actor_net.dec(torch.cat((z, h_in), dim=-1)).float()  # type: ignore[union-attr]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        return self._nm_action_to_env_action(a_nm, f)


_NABLAPO_LATEST_ACTS: dict[str, Any] = {
    "silu": F.silu,
    "elu": F.elu,
}


class _NablaPOLatestLayer(nn.Module):
    """Exact PyTorch fp32 mirror of one NablaPO v0.1.1+ MLP layer (Linear + optional ln1p/ln/rms + act)."""

    def __init__(
        self,
        layer_tuple: Sequence[np.ndarray],
        *,
        is_last: bool,
        norm: str = "none",
        activation: str = "silu",
    ):
        super().__init__()
        if len(layer_tuple) not in (2, 4):
            raise ValueError(f"Expected 2-tuple (W, b) or 4-tuple (W, b, g, beta), got len={len(layer_tuple)}")
        w_jax = np.asarray(layer_tuple[0], dtype=np.float32)
        b_np = np.asarray(layer_tuple[1], dtype=np.float32)
        if w_jax.ndim != 2 or b_np.ndim != 1 or w_jax.shape[1] != b_np.shape[0]:
            raise ValueError(f"Incompatible NablaPO layer shapes: W={w_jax.shape}, b={b_np.shape}")
        # Transpose JAX (in_dim, out_dim) -> PyTorch (out_dim, in_dim)
        self.in_dim = int(w_jax.shape[0])
        self.out_dim = int(w_jax.shape[1])
        self.is_last = bool(is_last)
        self.norm_kind = "none" if (self.is_last or len(layer_tuple) == 2) else str(norm)
        if self.norm_kind not in ("none", "ln1p", "ln", "rms"):
            raise ValueError(f"Unsupported NablaPO layer norm: {self.norm_kind!r}")
        if activation not in _NABLAPO_LATEST_ACTS:
            raise ValueError(f"Unsupported NablaPO activation: {activation!r}")
        self.act_fn = _NABLAPO_LATEST_ACTS[activation]

        self.register_buffer("weight", torch.from_numpy(np.ascontiguousarray(w_jax.T)))
        self.register_buffer("bias", torch.from_numpy(np.ascontiguousarray(b_np)))
        if len(layer_tuple) == 4 and not self.is_last:
            g_np = np.asarray(layer_tuple[2], dtype=np.float32)
            beta_np = np.asarray(layer_tuple[3], dtype=np.float32)
            if g_np.shape != b_np.shape or beta_np.shape != b_np.shape:
                raise ValueError(f"Norm param shapes {g_np.shape}/{beta_np.shape} != bias {b_np.shape}")
            self.register_buffer("g", torch.from_numpy(np.ascontiguousarray(g_np)))
            self.register_buffer("beta", torch.from_numpy(np.ascontiguousarray(beta_np)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.weight, self.bias)
        if self.is_last:
            return h
        if self.norm_kind == "ln1p":
            mu = h.mean(dim=-1, keepdim=True)
            var = (h.square().mean(dim=-1, keepdim=True) - mu.square()).clamp_min(0.0)
            h = (h - mu) * torch.rsqrt(var + 1e-5) * self.g + self.beta
        elif self.norm_kind == "ln":
            mu = h.mean(dim=-1, keepdim=True)
            var = (h - mu).square().mean(dim=-1, keepdim=True)
            h = (h - mu) * torch.rsqrt(var + 1e-5) * self.g + self.beta
        elif self.norm_kind == "rms":
            h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-5) * self.g + self.beta
        return self.act_fn(h)


class _NablaPOLatestActor(nn.Module):
    """Exact PyTorch fp32 mirror of NablaPO v0.1.1+ actor (enc_dec or mlp, ln1p/ln/rms, SiLU/ELU)."""

    def __init__(
        self,
        *,
        family: str,
        enc_layers: Sequence[Sequence[np.ndarray]] | None = None,
        dec_layers: Sequence[Sequence[np.ndarray]] | None = None,
        net_layers: Sequence[Sequence[np.ndarray]] | None = None,
        decoder_tail: int = 6,
        norm: str = "ln1p",
        activation: str = "silu",
        obs_norm: tuple[np.ndarray, np.ndarray] | None = None,
        obs_norm_eps: float = 1e-5,
        output_tanh: bool = False,
    ):
        super().__init__()
        if family not in ("enc_dec", "mlp"):
            raise ValueError(f"Unsupported NablaPO actor family: {family!r}")
        self.family = str(family)
        self.decoder_tail = int(decoder_tail)
        self.norm = str(norm)
        self.activation = str(activation)
        self.obs_norm_eps = float(obs_norm_eps)
        self.output_tanh = bool(output_tanh)

        self.has_obs_norm = obs_norm is not None
        if obs_norm is not None:
            self.register_buffer("obs_mean", torch.from_numpy(np.ascontiguousarray(obs_norm[0], dtype=np.float32)))
            self.register_buffer("obs_var", torch.from_numpy(np.ascontiguousarray(obs_norm[1], dtype=np.float32)))

        if self.family == "enc_dec":
            assert enc_layers is not None and dec_layers is not None
            self.enc = nn.ModuleList(
                [
                    _NablaPOLatestLayer(layer, is_last=(i == len(enc_layers) - 1), norm=norm, activation=activation)
                    for i, layer in enumerate(enc_layers)
                ]
            )
            self.dec = nn.ModuleList(
                [
                    _NablaPOLatestLayer(layer, is_last=(i == len(dec_layers) - 1), norm=norm, activation=activation)
                    for i, layer in enumerate(dec_layers)
                ]
            )
            self.net: nn.ModuleList | None = None
        else:
            assert net_layers is not None
            self.enc = None  # type: ignore[assignment]
            self.dec = None  # type: ignore[assignment]
            self.net = nn.ModuleList(
                [
                    _NablaPOLatestLayer(layer, is_last=(i == len(net_layers) - 1), norm=norm, activation=activation)
                    for i, layer in enumerate(net_layers)
                ]
            )

    @staticmethod
    def _run_mlp(layers: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in layers:
            h = layer(h)
        return h

    def forward(self, hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if self.has_obs_norm:
            x_all = torch.cat((hist, goal), dim=-1)
            x_all = torch.clamp(
                (x_all - self.obs_mean) * torch.rsqrt(self.obs_var + self.obs_norm_eps),
                -10.0,
                10.0,
            )
            hist = x_all[..., : hist.shape[-1]]
            goal = x_all[..., hist.shape[-1] :]
        if self.family == "mlp":
            assert self.net is not None
            y = self._run_mlp(self.net, torch.cat((hist, goal), dim=-1))
            return torch.tanh(y) if self.output_tanh else y
        k = self.decoder_tail
        goal_static = goal[..., :-k] if k > 0 else goal
        z = torch.tanh(self._run_mlp(self.enc, goal_static))
        dec_in = torch.cat((z, hist, goal[..., -k:]), dim=-1) if k > 0 else torch.cat((z, hist), dim=-1)
        return self._run_mlp(self.dec, dec_in)


def _find_sibling_json(ckpt_path: Path, filename: str) -> dict[str, Any] | None:
    search_dirs = [ckpt_path] if ckpt_path.is_dir() else [ckpt_path.parent, ckpt_path.parent.parent]
    for d in search_dirs:
        cand = d / filename
        if cand.is_file():
            return cast(dict[str, Any], json.loads(cand.read_text(encoding="utf-8")))
    return None


def _load_nablapo_latest_checkpoint(ckpt_path: Path, policy_mode: str) -> dict[str, Any]:
    """Load either a `nablapo.ckpt/1` (.npz: wall_*/full_*/actor_*) or `nablapo.policy/1` export."""
    if ckpt_path.is_dir():
        npz_path = ckpt_path / "actor.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Expected actor.npz inside NablaPO policy directory: {ckpt_path}")
        spec = _find_sibling_json(ckpt_path, "policy_spec.json")
        cfg_json = _find_sibling_json(ckpt_path, "config.json")
    else:
        npz_path = ckpt_path
        spec = _find_sibling_json(ckpt_path, "policy_spec.json")
        cfg_json = _find_sibling_json(ckpt_path, "config.json")

    with np.load(npz_path, allow_pickle=False) as z:
        files = list(z.files)
        if "__meta__" in z:
            # Training checkpoint: nablapo.ckpt/1 (wall_*.npz, full_*.npz, actor_*.npz)
            meta = json.loads(z["__meta__"].tobytes().decode("utf-8"))
            fmt = meta.get("format")
            if fmt != "nablapo.ckpt/1":
                raise ValueError(f"{npz_path}: unsupported checkpoint format {fmt!r} (expected 'nablapo.ckpt/1')")
            has_ema = any(k.startswith("actor_ema/") for k in files)
            has_actor = any(k.startswith("actor/") for k in files)
            if not (has_ema or has_actor):
                raise ValueError(f"{npz_path}: checkpoint has neither 'actor/' nor 'actor_ema/' keys")

            if policy_mode == "online":
                if has_ema and has_actor:
                    prefix = "actor"
                    resolved = "online"
                elif has_actor:
                    prefix = "actor"
                    resolved = "online" if meta.get("actor") == "live" else "ema_only_in_ckpt"
                else:
                    prefix = "actor_ema"
                    resolved = "ema_only_in_ckpt"
            else:
                if has_ema:
                    prefix = "actor_ema"
                    resolved = "ema"
                else:
                    prefix = "actor"
                    resolved = "ema" if meta.get("actor") == "ema" else "online_fallback"

            pat = re.compile(rf"^{re.escape(prefix)}/\['(enc|dec|net)'\]\[(\d+)\]\[(\d+)\]$")
            grouped: dict[str, dict[int, dict[int, np.ndarray]]] = {}
            for k in files:
                m = pat.match(k)
                if m is not None:
                    part, li, ti = m.group(1), int(m.group(2)), int(m.group(3))
                    grouped.setdefault(part, {}).setdefault(li, {})[ti] = np.asarray(z[k], dtype=np.float32)

            parts: dict[str, list[tuple[np.ndarray, ...]]] = {}
            for part, layer_map in grouped.items():
                n_layers = len(layer_map)
                parts[part] = [
                    tuple(layer_map[i][j] for j in range(len(layer_map[i])))
                    for i in range(n_layers)
                ]

            obs_norm: tuple[np.ndarray, np.ndarray] | None = None
            k_m = f"{prefix}/['obs_norm'][0]"
            k_v = f"{prefix}/['obs_norm'][1]"
            if k_m in z and k_v in z:
                obs_norm = (np.asarray(z[k_m], dtype=np.float32), np.asarray(z[k_v], dtype=np.float32))

            return {
                "format": "nablapo.ckpt/1",
                "meta": meta,
                "spec": spec,
                "cfg_json": cfg_json,
                "parts": parts,
                "obs_norm": obs_norm,
                "actor_key": prefix,
                "resolved_policy_mode": resolved,
            }

        # Released policy export: nablapo.policy/1 (actor.npz + policy_spec.json)
        if spec is not None and spec.get("format") not in (None, "nablapo.policy/1"):
            raise ValueError(f"{npz_path}: unexpected policy_spec.json format {spec.get('format')!r}")
        pat = re.compile(r"^(enc|dec|net)/(\d+)/(w|b|g|beta)$")
        grouped_exp: dict[str, dict[int, dict[str, np.ndarray]]] = {}
        for k in files:
            m = pat.match(k)
            if m is not None:
                part, li, field = m.group(1), int(m.group(2)), m.group(3)
                grouped_exp.setdefault(part, {}).setdefault(li, {})[field] = np.asarray(z[k], dtype=np.float32)
        if not grouped_exp:
            raise ValueError(
                f"{npz_path}: unrecognized NablaPO file (missing '__meta__' and no enc/dec/net flat keys)"
            )
        parts_exp: dict[str, list[tuple[np.ndarray, ...]]] = {}
        for part, layer_map in grouped_exp.items():
            n_layers = len(layer_map)
            layers_list: list[tuple[np.ndarray, ...]] = []
            for i in range(n_layers):
                lm = layer_map[i]
                tup = [lm["w"], lm["b"]]
                if "g" in lm and "beta" in lm:
                    tup.extend([lm["g"], lm["beta"]])
                layers_list.append(tuple(tup))
            parts_exp[part] = layers_list

        obs_norm_exp: tuple[np.ndarray, np.ndarray] | None = None
        if "obs_norm/mean" in z and "obs_norm/var" in z:
            obs_norm_exp = (
                np.asarray(z["obs_norm/mean"], dtype=np.float32),
                np.asarray(z["obs_norm/var"], dtype=np.float32),
            )

        prov_actor = str((spec or {}).get("provenance", {}).get("actor", "ema")).lower()
        if policy_mode == "online":
            resolved_exp = "online" if prov_actor in ("live", "online") else "ema_only_in_ckpt"
        else:
            resolved_exp = "ema" if prov_actor != "live" else "online_fallback"

        return {
            "format": "nablapo.policy/1",
            "meta": {},
            "spec": spec,
            "cfg_json": cfg_json,
            "parts": parts_exp,
            "obs_norm": obs_norm_exp,
            "actor_key": "policy_export",
            "resolved_policy_mode": resolved_exp,
        }


class NablaPOLatestMethodAdapter(_NablaStyleBaseAdapter):
    """Adapter 11: Official NablaPO v0.1.1+ (`nablapo.ckpt/1` & `nablapo.policy/1`).

    Implements exact NablaPO v0.1.1+ semantics:
      - `obs_applied_action=True`: stores clipped applied action `(clamp(base + alpha * a, lo, hi) - base) / alpha`
        into `prev_a_nm` (matching `tasks/tracking/env.py:357-360, 390-391`).
      - Pre-activation one-pass LayerNorm `ln1p` (`var = clamp_min(E[h^2] - E[h]^2, 0)`, `eps=1e-5`)
        + `SiLU` on hidden layers `0..3`, `tanh` on `enc` output (dim 32), linear on `dec` output (dim 29).
      - Exact `fp32` inference (`allow_tf32=False`), `decoder_tail=6` (`R_torso^T @ R_ref_torso` col-major 6D),
        `obs_hist=10`, `goal_steps=10`, `residual_action=True`, 100% deployable (zero privileged obs).
    """

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        policy_mode: str,
        device: torch.device,
        *,
        residual_action_override: bool | None = None,
    ):
        loaded = _load_nablapo_latest_checkpoint(ckpt_path, policy_mode)
        parts: dict[str, list[tuple[np.ndarray, ...]]] = loaded["parts"]
        spec: dict[str, Any] | None = loaded["spec"]
        cfg_json: dict[str, Any] | None = loaded["cfg_json"]
        cfg_vals: dict[str, Any] = dict((cfg_json or {}).get("values", {}) or {})
        net_spec: dict[str, Any] = dict((spec or {}).get("network", {}) or {})
        ctrl_spec: dict[str, Any] = dict((spec or {}).get("control", {}) or {})
        obs_spec: dict[str, Any] = dict((spec or {}).get("observation", {}) or {})

        family = str(net_spec.get("family") or ("mlp" if "net" in parts else "enc_dec"))
        sample_layers = parts["net"] if family == "mlp" else parts["enc"]
        has_norm_layers = len(sample_layers) > 1 and len(sample_layers[0]) == 4

        norm = str(
            net_spec.get("norm")
            or cfg_vals.get("learner.actor.norm")
            or ("ln1p" if has_norm_layers else "none")
        )
        activation = str(
            net_spec.get("activation")
            or cfg_vals.get("learner.actor.activation")
            or ("silu" if has_norm_layers else "elu")
        )
        obs_norm_eps = float(net_spec.get("input_norm_eps", 1e-5))

        if residual_action_override is not None:
            residual_action = bool(residual_action_override)
        elif "action_mode" in ctrl_spec:
            residual_action = str(ctrl_spec["action_mode"]) == "residual"
        elif "task.residual_action" in cfg_vals:
            residual_action = bool(cfg_vals["task.residual_action"])
        else:
            residual_action = True

        if "task.obs_applied_action" in cfg_vals:
            obs_applied_action = bool(cfg_vals["task.obs_applied_action"])
        else:
            obs_applied_action = True

        if family == "enc_dec":
            enc_layers = parts["enc"]
            dec_layers = parts["dec"]
            enc_in = int(enc_layers[0][0].shape[0])
            latent = int(enc_layers[-1][1].shape[0])
            dec_in = int(dec_layers[0][0].shape[0])
            act_dim = int(dec_layers[-1][1].shape[0])
            if "decoder_tail" in net_spec:
                decoder_tail = int(net_spec["decoder_tail"])
            else:
                decoder_tail = (dec_in - latent) % 93
            if decoder_tail not in (0, 6):
                raise ValueError(f"Unexpected NablaPO decoder_tail={decoder_tail} (enc_in={enc_in}, dec_in={dec_in})")
            hist_dim = dec_in - latent - decoder_tail
            if hist_dim <= 0 or hist_dim % 93 != 0:
                raise ValueError(
                    f"Non-deployable or invalid NablaPO hist_dim={hist_dim} (dec_in={dec_in}, latent={latent}, "
                    f"decoder_tail={decoder_tail})"
                )
            hist_len = hist_dim // 93
            goal_dim = enc_in + decoder_tail
            if goal_dim < 6 or (goal_dim - 6) % 68 != 0:
                raise ValueError(
                    f"Non-deployable or invalid NablaPO goal_dim={goal_dim} (enc_in={enc_in}, tail={decoder_tail})"
                )
            goal_steps = (goal_dim - 6) // 68
            if act_dim != NUM_JOINTS:
                raise ValueError(f"Expected NablaPO action_dim={NUM_JOINTS}, got {act_dim}")
            if "hist_dim" in obs_spec and int(obs_spec["hist_dim"]) != hist_dim:
                raise ValueError(f"policy_spec hist_dim={obs_spec['hist_dim']} != weight hist_dim={hist_dim}")
            if "goal_dim" in obs_spec and int(obs_spec["goal_dim"]) != goal_dim:
                raise ValueError(f"policy_spec goal_dim={obs_spec['goal_dim']} != weight goal_dim={goal_dim}")
            actor = _NablaPOLatestActor(
                family="enc_dec",
                enc_layers=enc_layers,
                dec_layers=dec_layers,
                decoder_tail=decoder_tail,
                norm=norm,
                activation=activation,
                obs_norm=loaded["obs_norm"],
                obs_norm_eps=obs_norm_eps,
            ).to(device)
        else:
            net_layers = parts["net"]
            in_dim = int(net_layers[0][0].shape[0])
            act_dim = int(net_layers[-1][1].shape[0])
            hist_len = int(obs_spec.get("history_len", 10))
            hist_dim = hist_len * 93
            goal_dim = in_dim - hist_dim
            if goal_dim < 6 or (goal_dim - 6) % 68 != 0 or act_dim != NUM_JOINTS:
                raise ValueError(
                    f"Invalid/non-deployable NablaPO MLP dims: in_dim={in_dim}, hist_len={hist_len}, act_dim={act_dim}"
                )
            goal_steps = (goal_dim - 6) // 68
            decoder_tail = 0
            output_tanh = str(net_spec.get("output") or ctrl_spec.get("output") or "none") == "tanh"
            actor = _NablaPOLatestActor(
                family="mlp",
                net_layers=net_layers,
                decoder_tail=0,
                norm=norm,
                activation=activation,
                obs_norm=loaded["obs_norm"],
                obs_norm_eps=obs_norm_eps,
                output_tanh=output_tanh,
            ).to(device)

        actor.eval()
        super().__init__(
            env,
            policy_mode,
            device,
            obs_hist_len=hist_len,
            goal_steps=goal_steps,
            residual_action=residual_action,
            ori_mode="full6d",
            obs_applied_action=obs_applied_action,
        )
        # Cross-check control constants against policy_spec.json if present
        if "control_range" in ctrl_spec and ctrl_spec["control_range"] is not None:
            spec_lo = torch.tensor(ctrl_spec["control_range"][0], dtype=torch.float32, device=device)
            spec_hi = torch.tensor(ctrl_spec["control_range"][1], dtype=torch.float32, device=device)
            assert float((spec_lo - self.ctrl_lo).abs().max().item()) < 1e-4, "ctrl_lo mismatch vs policy_spec.json"
            assert float((spec_hi - self.ctrl_hi).abs().max().item()) < 1e-4, "ctrl_hi mismatch vs policy_spec.json"

        self.actor_net = actor
        self.decoder_tail = decoder_tail
        self.ckpt_format = str(loaded["format"])
        self.actor_key = str(loaded["actor_key"])
        self.resolved_policy_mode = str(loaded["resolved_policy_mode"])
        app_tag = "_app" if self.obs_applied_action else ""
        self.policy_type = f"nablapo_latest/{family}_{norm}_{activation}{app_tag}"

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        p, R, v, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        hist_flat = self._compute_proprio_and_push(R, w_world, q, qd)
        g_ref = self._compute_goal_ref_68d(f)
        anc6 = self._compute_anchor_ori6d(p, R, v, w_world, q, qd, f)
        goal = torch.cat((g_ref, anc6), dim=-1)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            a_nm = self.actor_net(hist_flat, goal).float()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        return self._nm_action_to_env_action(a_nm, f)


class FlashSACMethodAdapter(_NablaStyleBaseAdapter):
    """Adapters 6 & 7: SymSAPO and GSAC-V6-Roofline (deployable FlashSACActor + FastRunningNorm)."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        method: str,
        policy_mode: str,
        device: torch.device,
        *,
        allow_non_deployable: bool = False,
    ):
        from gsac.fast_kernels import FastRunningNorm
        from gsac.networks import FlashSACActor

        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        cargs = ck.get("args", ck.get("config", {})) or {}
        learner = ck.get("learner")

        # Support BOTH fast_train.py's ckpt["learner"] AND flat top-level SymSAPO checkpoint layouts
        if isinstance(learner, dict):
            cfg = learner.get("cfg", {}) or {}
            sd_online = learner.get("actor")
            sd_ema = learner.get("eval_actor") or learner.get("actor_ema")
            nsd = learner.get("actor_obs_norm")
            key_prefix = "learner."
        else:
            cfg = ck.get("cfg", cargs) or {}
            sd_online = ck.get("actor")
            sd_ema = ck.get("eval_actor") or ck.get("actor_ema")
            nsd = ck.get("actor_obs_norm")
            key_prefix = ""

        if policy_mode == "online":
            assert sd_online is not None, f"Online actor state_dict missing in {ckpt_path}"
            sd = sd_online
            akey = f"{key_prefix}actor"
            resolved = "online"
        else:
            if sd_ema is not None:
                sd = sd_ema
                akey = f"{key_prefix}eval_actor"
                resolved = "ema"
            else:
                assert sd_online is not None, f"No actor weights found in {ckpt_path}"
                sd = sd_online
                akey = f"{key_prefix}actor"
                resolved = "online_fallback"

        actor_obs_mode = str(cargs.get("actor_obs_mode", "deployable"))
        obs_hist = int(cargs.get("obs_hist", 5))
        raw_goal_offsets = cargs.get("goal_offsets", cfg.get("goal_offsets", None))
        parsed_goal_offsets: tuple[int, ...] | None = None
        if raw_goal_offsets is not None:
            if isinstance(raw_goal_offsets, str):
                toks = [t.strip() for t in raw_goal_offsets.split(",") if t.strip()]
                if toks:
                    parsed_goal_offsets = tuple(int(t) for t in toks)
            else:
                seq = tuple(int(x) for x in raw_goal_offsets)
                if seq:
                    parsed_goal_offsets = seq
            if parsed_goal_offsets is not None and any(x < 0 for x in parsed_goal_offsets):
                raise ValueError(f"Invalid negative goal_offsets in {ckpt_path}: {parsed_goal_offsets}")
        goal_steps = len(parsed_goal_offsets) if parsed_goal_offsets is not None else int(cargs.get("goal_steps", 4))
        ori_mode = str(cargs.get("ori_mode", "full6d"))
        root_anchor_mode = str(cargs.get("root_anchor_mode", cfg.get("root_anchor_mode", "torso")))
        obs_ori_hist = bool(cargs.get("obs_ori_hist", cfg.get("obs_ori_hist", False)))
        goal_rel_pos_full6d = bool(cargs.get("goal_rel_pos_full6d", cfg.get("goal_rel_pos_full6d", False)))
        action_range = float(cargs.get("action_range", 2.0))
        residual_action = bool(cargs.get("residual_action", True))

        # Reconstruct any FlashSACActor (SimBa, Wide, GoalBottleneck, Pyramid) directly from checkpoint
        cfg_eff = dict(cfg)
        if isinstance(ck.get("actor_arch"), Mapping):
            cfg_eff.update(ck["actor_arch"])
        if isinstance(cfg.get("actor_arch"), Mapping):
            cfg_eff.update(cfg["actor_arch"])
        cfg_eff.setdefault("algo", method)

        actor = FlashSACActor.from_checkpoint(sd, cfg=cfg_eff, cargs=cargs, device=device)
        actor.eval()
        input_dim = int(actor.input_dim)
        action_dim = int(actor.action_dim)
        emb_norm = str(actor.emb_norm_type)

        # Strictly verify ZERO privileged observation leakage!
        goal_frame_dim = 73 if goal_rel_pos_full6d else 68
        hist_total_dim = obs_hist * 99 if obs_ori_hist else (obs_hist * 93 + 6)
        base_deployable_dim = hist_total_dim + goal_steps * goal_frame_dim
        use_pi_body = bool(cargs.get("actor_pi_body", cfg.get("use_pi_body", False))) or (
            input_dim == base_deployable_dim + 224
        )
        expected_deployable_dim = base_deployable_dim + (224 if use_pi_body else 0)
        if actor_obs_mode != "deployable" or input_dim != expected_deployable_dim:
            if not allow_non_deployable:
                raise ValueError(
                    f"Privileged observation leakage guard tripped for {ckpt_path}: "
                    f"actor_obs_mode={actor_obs_mode!r}, input_dim={input_dim}, "
                    f"expected deployable dim={expected_deployable_dim} "
                    f"(obs_hist={obs_hist}, obs_ori_hist={obs_ori_hist}, use_pi_body={use_pi_body}, "
                    f"goal_steps={goal_steps}, goal_rel_pos_full6d={goal_rel_pos_full6d}). "
                    f"All benchmarked actors must be 100% deployable!"
                )
        assert input_dim == expected_deployable_dim, (
            f"Actor input_dim={input_dim} != expected deployable dim={expected_deployable_dim}"
        )

        super().__init__(
            env,
            policy_mode,
            device,
            obs_hist_len=obs_hist,
            goal_steps=goal_steps,
            residual_action=residual_action,
            ori_mode=ori_mode,
            goal_offsets=parsed_goal_offsets,
            anchor_body=root_anchor_mode,
            obs_ori_hist=obs_ori_hist,
            goal_rel_pos_full6d=goal_rel_pos_full6d,
        )
        self.use_pi_body = use_pi_body
        self.pi_body_fn = None
        if self.use_pi_body:
            from gsac.pi_body import G1LocalPiBodyTorch

            self.pi_body_fn = G1LocalPiBodyTorch(device=device)
        self.action_range = action_range
        self.action_prior_rho = float(cargs.get("action_prior_rho", cfg.get("action_prior_rho", 0.0)))
        kd_over_kp = torch.tensor(
            [_kd(motor_of(n)[2]) / _kp(motor_of(n)[2]) for n in G1_JOINT_NAMES],
            dtype=torch.float32,
            device=device,
        )
        self._prior_vel_coeff = (self.action_prior_rho * kd_over_kp) / self.alpha
        self.actor = actor

        self.obs_norm: FastRunningNorm | None = None
        if nsd is not None:
            self.obs_norm = FastRunningNorm(
                int(nsd["dim"]),
                device=device,
                eps=float(nsd["eps"]),
                clip=float(nsd["clip"]),
            )
            self.obs_norm.load_state_dict(nsd)

        sym_tag = "_sym" if emb_norm == "rms" else ""
        ge_tag = f"_ge{actor.goal_enc_dim}" if actor.goal_enc_dim > 0 else ""
        pb_tag = "_pibody" if self.use_pi_body else ""
        if actor.is_pyramid and actor.hidden_dims is not None:
            trunk_tag = "pyr" + "x".join(str(d) for d in actor.hidden_dims)
        else:
            trunk_tag = f"h{actor.hidden_dim}b{len(actor.encoder)}"
        self.policy_type = f"{method}/flashsac{sym_tag}{ge_tag}{pb_tag}_{trunk_tag}_{ori_mode}"
        self.actor_key = akey
        self.resolved_policy_mode = resolved
        self._action_tanh_buf = torch.empty((self.num_envs, action_dim), dtype=torch.float32, device=device)

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        p, R, v, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        ori6 = self._compute_anchor_ori6d(p, R, v, w_world, q, qd, f)
        if self.obs_ori_hist:
            hist_flat = self._compute_proprio_and_push(R, w_world, q, qd, ori6=ori6)
        else:
            hist_flat = self._compute_proprio_and_push(R, w_world, q, qd)
        g_ref = self._compute_goal_ref_73d(f) if self.goal_rel_pos_full6d else self._compute_goal_ref_68d(f)
        if self.use_pi_body:
            assert self.pi_body_fn is not None
            Rt = R.transpose(-1, -2)
            w_loc = matvec(Rt, w_world)
            up_rob = R[..., 2, :]
            clip_end = self.motion.clip_end[self.motion.clip_id[f]]
            f1 = torch.minimum(f + 1, clip_end)
            _, ref_R, _, ref_w_world, ref_q, ref_qd = self.motion.ref_state(f1)
            w_ref_loc = matvec(ref_R.transpose(-1, -2), ref_w_world)
            up_ref = ref_R[..., 2, :]
            pi_b = self.pi_body_fn.compute(q, qd, w_loc, up_rob, ref_q, ref_qd, w_ref_loc, up_ref)
            raw = (
                torch.cat((hist_flat, pi_b, g_ref), dim=-1)
                if self.obs_ori_hist
                else torch.cat((hist_flat, ori6, pi_b, g_ref), dim=-1)
            )
        else:
            raw = torch.cat((hist_flat, g_ref), dim=-1) if self.obs_ori_hist else torch.cat((hist_flat, ori6, g_ref), dim=-1)
        aobs = self.obs_norm.apply_fwd_copy(raw) if self.obs_norm is not None else raw

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self.actor.explore_in_place(aobs, self._action_tanh_buf, deterministic=True, use_amp=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        a_nm = self._action_tanh_buf * self.action_range
        if self.action_prior_rho != 0.0:
            clip_end = self.motion.clip_end[self.motion.clip_id[f]]
            f_next = torch.minimum(f + 1, clip_end)
            ref_qd = self.motion.ref_state(f_next)[5]
            a_nm = a_nm + ref_qd * self._prior_vel_coeff.unsqueeze(0)
        return self._nm_action_to_env_action(a_nm, f)


class _BlinkStyleRefSkipAdapter(PolicyAdapter):
    """Shared deployable adapter for BlinkMimic v2 and InstantTrack (.pt checkpoints).

    Exact 99D obs, hist=10 (oldest first, repeated on reset), exact 730D goal using
    `_yaw_mat_exact` (eps=1e-9), `_PartyMimicPolicy` with optional `ref_skip`, and
    FP32 normalizers/tanh/ref_skip + BF16 autocast on enc/dec MLPs when `args["amp"] == "bf16"`.
    """

    _METHOD_PREFIX = "blinkmimic2"

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        policy_mode: str,
        device: torch.device,
    ):
        super().__init__(env, policy_mode, device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        a_ = ck.get("args", {}) or {}

        if policy_mode == "online":
            if "pi_live" in ck and ck["pi_live"] is not None:
                sd = ck["pi_live"]
                self.actor_key = "pi_live"
                self.resolved_policy_mode = "online"
            else:
                sd = ck["pi"]
                self.actor_key = "pi"
                self.resolved_policy_mode = "ema_only_in_ckpt"
        else:
            sd = ck["pi"]
            self.actor_key = "pi"
            self.resolved_policy_mode = "ema_avg" if ck.get("averaged_from") else "ema"

        self.goal_frames = int(a_.get("goal_frames", int(sd["goal_norm.mean"].shape[0]) // 73))
        self.hist_len = int(a_.get("hist", 10))
        obs_dim = int(sd["obs_norm.mean"].shape[0])
        goal_dim = int(sd["goal_norm.mean"].shape[0])
        assert obs_dim == 99, f"{self._METHOD_PREFIX} expects obs_dim=99, got {obs_dim}"
        assert goal_dim == 73 * self.goal_frames, (
            f"{self._METHOD_PREFIX} goal_dim={goal_dim} != 73 * goal_frames ({73 * self.goal_frames})"
        )

        enc_h = _parse_hidden_widths(a_, "enc_hidden", (2048, 1024, 512, 256))
        dec_h = _parse_hidden_widths(a_, "dec_hidden", (2048, 1024, 512, 256))
        last_enc_bias_key = f"enc.{2 * len(enc_h)}.bias"
        inferred_z = int(sd[last_enc_bias_key].shape[0]) if last_enc_bias_key in sd else 32
        z_dim = int(a_.get("z_dim", inferred_z))

        use_ref_skip = bool(a_.get("pi_ref_skip", "ref_q0" in sd))
        ref_skip = (
            (15, default_joint_pos_list(), [action_scale(n) for n in G1_JOINT_NAMES])
            if use_ref_skip
            else None
        )
        amp_mode = str(a_.get("amp", "none"))
        amp_dtype = torch.bfloat16 if amp_mode == "bf16" else None

        self.policy = _PartyMimicPolicy(
            obs_dim=obs_dim,
            goal_dim=goal_dim,
            act_dim=NUM_JOINTS,
            hist=self.hist_len,
            z_dim=z_dim,
            enc_hidden=enc_h,
            dec_hidden=dec_h,
            ref_skip=ref_skip,
            ref_enc="mlp",
            goal_frames=self.goal_frames,
            amp_dtype=amp_dtype,
        ).to(device)
        self.policy.load_state_dict(sd, strict=True)
        self.policy.eval()

        skip_tag = "refskip" if use_ref_skip else "norefskip"
        self.policy_type = f"{self._METHOD_PREFIX}/mlp_{skip_tag}"
        self.uses_residual_action = use_ref_skip
        self.obs_hist = torch.zeros((self.num_envs, self.hist_len, obs_dim), device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        del record
        self.fresh.fill_(True)

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        del record
        self.fresh[env_ids] = True

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        _, R, _, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        a_prev = record["a_prev"]
        Rt = R.transpose(-1, -2)
        g_b = -R[..., 2, :]
        w_body = matvec(Rt, w_world)
        ref_R = self.motion.ref_state(f)[1]
        rel_rot6 = mat_to_6d(matmul(Rt, ref_R))
        obs = torch.cat((q - self.default_q, qd, w_body, g_b, a_prev, rel_rot6), dim=-1)

        shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), dim=1)
        self.obs_hist.copy_(
            torch.where(self.fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted)
        )
        self.fresh.zero_()

        goal = _compute_goal_73d_exact(self.motion, f, self.goal_frames)
        return self.policy(self.obs_hist, goal).float()


class BlinkMimic2Adapter(_BlinkStyleRefSkipAdapter):
    """Adapter 8: BlinkMimic v2 (99D obs + 730D exact goal + ref_skip + bf16 autocast)."""

    _METHOD_PREFIX = "blinkmimic2"


class InstantTrackAdapter(_BlinkStyleRefSkipAdapter):
    """Adapter 9: InstantTrack (99D obs + 730D exact goal + ref_skip + bf16 autocast)."""

    _METHOD_PREFIX = "instanttrack"


class XMimicV4Adapter(PolicyAdapter):
    """Adapter 10: XMimic v4 (.npz JAX->PyTorch, default & tilt obs, settled_starts, golden check)."""

    def __init__(
        self,
        env: SuperMimicManagerBasedRlEnv,
        ckpt_path: Path,
        policy_mode: str,
        device: torch.device,
    ):
        super().__init__(env, policy_mode, device)
        with np.load(ckpt_path, allow_pickle=False) as npz:
            meta = json.loads(str(npz["meta"])) if "meta" in npz else {}
            cargs = meta.get("args", {}) or {}

            def _extract_layers(prefix: str) -> list[dict[str, np.ndarray]]:
                layers: list[dict[str, np.ndarray]] = []
                i = 0
                while f"{prefix}.{i}.w" in npz:
                    pfx = f"{prefix}.{i}."
                    layer = {
                        k[len(pfx) :]: np.asarray(npz[k], dtype=np.float32)
                        for k in npz.files
                        if k.startswith(pfx)
                    }
                    layers.append(layer)
                    i += 1
                if not layers:
                    raise ValueError(f"XMimic v4 checkpoint {ckpt_path} missing '{prefix}.0.w'")
                return layers

            enc_layers = _extract_layers("enc")
            dec_layers = _extract_layers("dec")
            obs_mean = np.asarray(npz["obs_norm.mean"], dtype=np.float32)
            obs_var = np.asarray(npz["obs_norm.var"], dtype=np.float32)
            goal_mean = np.asarray(npz["goal_norm.mean"], dtype=np.float32)
            goal_var = np.asarray(npz["goal_norm.var"], dtype=np.float32)

            test_oh_np = np.asarray(npz["test_oh"], dtype=np.float32) if "test_oh" in npz else None
            test_g_np = np.asarray(npz["test_g"], dtype=np.float32) if "test_g" in npz else None
            test_a_np = np.asarray(npz["test_a"], dtype=np.float32) if "test_a" in npz else None

        obs_dim = int(obs_mean.shape[0])
        goal_dim = int(goal_mean.shape[0])
        assert obs_dim == 99, f"XMimicV4Adapter expects obs_dim=99, got {obs_dim}"
        assert goal_dim % 73 == 0, f"XMimicV4Adapter goal_dim={goal_dim} must be divisible by 73"
        self.goal_frames = int(cargs.get("goal_frames", goal_dim // 73))
        assert self.goal_frames * 73 == goal_dim, (
            f"XMimicV4Adapter goal_dim={goal_dim} != 73 * goal_frames ({73 * self.goal_frames})"
        )

        z_dim = int(enc_layers[-1]["b"].shape[0])
        dec_in = int(dec_layers[0]["w"].shape[0])
        pi_skip = int(cargs.get("pi_skip", 0) or 0)
        pi_body = int(cargs.get("pi_body", 0) or 0)
        pi_res = bool(int(cargs.get("pi_res", 0) or 0))
        action_prior_rho = float(cargs.get("action_prior_rho", 0.0) or 0.0)
        pbody_dec_dim = (16 * _XMIMIC_V6_PBODY_P) if pi_body in (1, 3) else 0
        dec_extra = z_dim + 73 * pi_skip + pbody_dec_dim
        assert (dec_in - dec_extra) % obs_dim == 0, (
            f"XMimic adapter dec_in={dec_in}, dec_extra={dec_extra} (z={z_dim}, skip={pi_skip}, pi_body={pi_body}), "
            f"obs_dim={obs_dim} inconsistent"
        )
        inferred_hist = (dec_in - dec_extra) // obs_dim
        self.hist_len = int(cargs.get("hist", inferred_hist))
        assert self.hist_len == inferred_hist, (
            f"XMimic meta hist={self.hist_len} != weight-inferred hist={inferred_hist}"
        )
        act_dim = int(dec_layers[-1]["b"].shape[0])
        assert act_dim == NUM_JOINTS, f"XMimicV4Adapter expects act_dim={NUM_JOINTS}, got {act_dim}"

        sim2real_flag = bool(cargs.get("sim2real", 0))
        self.obs_mode = str(cargs.get("obs_mode", "tilt" if sim2real_flag else "default"))
        if self.obs_mode not in ("default", "tilt"):
            raise ValueError(f"Unsupported XMimic obs_mode={self.obs_mode!r}")
        self.settled_starts = bool(cargs.get("settled_starts", 1 if sim2real_flag else 0))
        pi_act = str(cargs.get("pi_act", "elu"))
        pi_norm = str(cargs.get("pi_norm", "none"))
        self.pi_body_mode = pi_body
        self.pi_skip_frames = pi_skip
        self.action_prior_rho = action_prior_rho

        # Clean policy_mode metadata from filename / meta
        fname = ckpt_path.name.lower()
        meta_source = str(meta.get("policy_mode", meta.get("policy_source", ""))).lower()
        if fname.endswith("_online.npz") or meta_source == "online":
            self.resolved_policy_mode = "online"
            self.actor_key = "npz_online"
        elif fname.endswith("_ema.npz") or meta_source == "ema":
            self.resolved_policy_mode = "ema_only_in_ckpt" if policy_mode == "online" else "ema"
            self.actor_key = "npz_ema"
        else:
            self.resolved_policy_mode = "ema_only_in_ckpt" if policy_mode == "online" else "ema"
            self.actor_key = "npz_ema"

        pbody_mod = (
            _XMimicV6PolicyBody(self.mdp.kin, pi_body, default_joint_pos_list(), device)
            if pi_body > 0
            else None
        )
        self.policy = _XMimicV4Policy(
            enc_layers=enc_layers,
            dec_layers=dec_layers,
            obs_mean=obs_mean,
            obs_var=obs_var,
            goal_mean=goal_mean,
            goal_var=goal_var,
            pi_act=pi_act,
            ref_offset=15,
            default_q=default_joint_pos_list(),
            alpha=[action_scale(n) for n in G1_JOINT_NAMES],
            pi_skip=pi_skip,
            pi_res=pi_res,
            pbody=pbody_mod,
            action_prior_rho=action_prior_rho,
        ).to(device)
        self.policy.eval()

        # Golden-vector self-check at load time (verifies JAX->PyTorch weight transpose, norms, ref_skip)
        self.golden_max_abs_err: float | None = None
        self.golden_max_rel_err: float | None = None
        self.golden_fp32_max_abs_err: float | None = None
        if test_oh_np is not None and test_g_np is not None and test_a_np is not None:
            with torch.inference_mode():
                t_oh = torch.as_tensor(test_oh_np, device=device)
                t_g = torch.as_tensor(test_g_np, device=device)
                t_a = torch.as_tensor(test_a_np, device=device)
                pred_bf16 = self.policy(t_oh, t_g, bf16_mm=True)
                pred_fp32 = self.policy(t_oh, t_g, bf16_mm=False)
                if not torch.isfinite(pred_bf16).all():
                    raise AssertionError(
                        f"XMimicV4 golden-vector check produced non-finite actions for {ckpt_path}"
                    )
                abs_bf16 = float((pred_bf16 - t_a).abs().max().item())
                abs_fp32 = float((pred_fp32 - t_a).abs().max().item())
                scale = max(1.0, float(t_a.abs().max().item()))
                rel_bf16 = abs_bf16 / scale
                rel_fp32 = abs_fp32 / scale
                self.golden_max_abs_err = abs_bf16
                self.golden_max_rel_err = rel_bf16
                self.golden_fp32_max_abs_err = abs_fp32
                # Real XMimic v4 checkpoints compute test_a via JAX bf16 matmuls (xmimic/nets.py:90,
                # MM_OUT=bf16 on CPU), where cross-backend XLA:CPU vs cuBLAS bf16 tie flips on trained
                # 2048-wide weights yield ~1e-3..3e-3 relative error (official xmimic_to_blink.py checks
                # rel < 5e-2), while FP32/non-tie golden vectors match to < 1e-4.
                if min(rel_bf16, rel_fp32) >= 5e-2:
                    raise AssertionError(
                        f"XMimicV4 golden-vector parity failed for {ckpt_path}: "
                        f"bf16 abs={abs_bf16:.3e} (rel={rel_bf16:.3e}), "
                        f"fp32 abs={abs_fp32:.3e} (rel={rel_fp32:.3e}), scale={scale:.3f}"
                    )

        settled_tag = "_settled" if self.settled_starts else ""
        norm_tag = f"_{pi_norm}" if pi_norm != "none" else ""
        act_tag = f"_{pi_act}" if pi_act != "elu" else ""
        pb_tag = f"_pb{self.pi_body_mode}" if self.pi_body_mode > 0 else ""
        sk_tag = f"_sk{self.pi_skip_frames}" if self.pi_skip_frames > 0 else ""
        pr_tag = f"_rho{self.action_prior_rho:g}" if self.action_prior_rho > 0.0 else ""
        ver_tag = "xmimic_v6" if (self.pi_body_mode > 0 or self.pi_skip_frames > 0 or self.action_prior_rho > 0.0) else "xmimic_v4"
        self.policy_type = f"{ver_tag}/mlp_{self.obs_mode}{settled_tag}{norm_tag}{act_tag}{pb_tag}{sk_tag}{pr_tag}"
        self.uses_residual_action = True
        self.obs_hist = torch.zeros((self.num_envs, self.hist_len, obs_dim), device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)

    def restart(self, record: Mapping[str, torch.Tensor]) -> None:
        del record
        self.fresh.fill_(True)

    def restart_rows(self, record: Mapping[str, torch.Tensor], env_ids: torch.Tensor) -> None:
        del record
        self.fresh[env_ids] = True

    @torch.inference_mode()
    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor:
        _, R, _, w_world, q, qd = self.mdp.codec.unflatten(record["s"])
        f = record["f"]
        if self.settled_starts:
            a_init = (q - self.default_q) * self.inv_alpha
            a_prev = torch.where(self.fresh.unsqueeze(-1), a_init, record["a_prev"])
        else:
            a_prev = record["a_prev"]

        Rt = R.transpose(-1, -2)
        g_b = -R[..., 2, :]
        w_body = matvec(Rt, w_world)
        ref_R = self.motion.ref_state(f)[1]
        if self.obs_mode == "tilt":
            R_t = matmul(_yaw_mat_exact(R).transpose(-1, -2), R)
            ref_R_t = matmul(_yaw_mat_exact(ref_R).transpose(-1, -2), ref_R)
            rel_rot6 = mat_to_6d(matmul(R_t.transpose(-1, -2), ref_R_t))
        else:
            rel_rot6 = mat_to_6d(matmul(Rt, ref_R))
        obs = torch.cat((q - self.default_q, qd, w_body, g_b, a_prev, rel_rot6), dim=-1)

        shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), dim=1)
        self.obs_hist.copy_(
            torch.where(self.fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted)
        )
        self.fresh.zero_()

        goal = _compute_goal_73d_exact(self.motion, f, self.goal_frames)
        return self.policy(self.obs_hist, goal, bf16_mm=True).float()


# ============================================================================
# Dataset Resolution & Deterministic Length-Stratified Subsetting
# ============================================================================


def _resolve_library_file(filename: str) -> Path:
    candidates: list[Path] = []
    if filename == "bones_seed_compact.pt" and os.environ.get("BONES_PT"):
        candidates.append(Path(os.environ["BONES_PT"]).expanduser())
    if os.environ.get("MOTION_DATA_DIR"):
        candidates.append(Path(os.environ["MOTION_DATA_DIR"]).expanduser() / filename)
    candidates.extend([
        GSAC_ROOT / "data" / "library" / filename,
        Path(unisupermimic_g1.__file__).resolve().parents[3] / "data" / "library" / filename,
    ])
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Could not find motion library {filename!r} in {[str(c) for c in candidates]}. "
        "Pass --motion-pt /path/to/file.pt or set BONES_PT / MOTION_DATA_DIR."
    )


def _stratified_subset_indices(lengths: Sequence[int], subset: int) -> list[int]:
    """Deterministic length-stratified clip indices covering all clip-length quantiles."""
    n = len(lengths)
    if subset <= 0 or subset >= n:
        return list(range(n))
    order = np.argsort(np.asarray(lengths, dtype=np.int64), kind="stable")
    # Evenly spaced quantile midpoints: strictly unique indices for any 1 <= subset < n
    pos = np.floor((np.arange(subset, dtype=np.float64) + 0.5) * n / subset).astype(np.int64)
    pos = np.clip(pos, 0, n - 1)
    selected = order[pos].tolist()
    assert len(set(selected)) == subset, "Stratified subset indices must be unique"
    return selected


def resolve_motion_files(
    dataset: str,
    motion_pt: str | None,
    subset: int,
    temp_files: list[Path],
) -> tuple[list[str], int]:
    """Resolve dataset paths and optionally build a lightweight length-stratified compact subset."""
    if motion_pt is not None:
        mp = Path(motion_pt).resolve()
        if mp.is_dir():
            files = sorted(glob.glob(str(mp / "*.csv")))
            if not files:
                raise FileNotFoundError(f"No CSV files in {mp}")
            if 0 < subset < len(files):
                lens = [sum(1 for ln in open(f) if ln.strip() and not ln.lstrip().startswith("#")) for f in files]
                idx = _stratified_subset_indices(lens, subset)
                files = [files[i] for i in idx]
            return files, len(files)
        if not mp.is_file():
            raise FileNotFoundError(f"--motion-pt not found: {mp}")
        compact_path = mp
    elif dataset == "lafan1":
        lafan_dir = (
            Path(os.environ["LAFAN1_DIR"]).expanduser()
            if os.environ.get("LAFAN1_DIR")
            else Path(unisupermimic_g1.__file__).resolve().parent / "assets/motions/g1/lafan1_supermimic"
        )
        files = sorted(glob.glob(str(lafan_dir / "*.csv")))
        if not files:
            raise FileNotFoundError(f"No LAFAN1 CSVs found in {lafan_dir}")
        if 0 < subset < len(files):
            lens = [sum(1 for ln in open(f) if ln.strip() and not ln.lstrip().startswith("#")) for f in files]
            idx = _stratified_subset_indices(lens, subset)
            files = [files[i] for i in idx]
        return files, len(files)
    elif dataset == "bones_seed":
        compact_path = _resolve_library_file("bones_seed_compact.pt")
    elif dataset == "parkour16":
        compact_path = _resolve_library_file("parkour16_test.pt")
    elif dataset == "php5":
        compact_path = _resolve_library_file("php5_test.pt")
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    pack = torch.load(compact_path, map_location="cpu", weights_only=True, mmap=True)
    total_clips = len(pack["lengths"])
    if subset <= 0 or subset >= total_clips:
        return [str(compact_path)], total_clips

    # Build a small compact subset .pt on CPU via mmap (avoids loading 6.7 GB onto GPU for probes!)
    sel_idx = _stratified_subset_indices(pack["lengths"], subset)
    ref = pack["ref"]
    names = pack["names"]
    starts = pack["starts"]
    lengths = pack["lengths"]

    sub_names: list[str] = []
    sub_starts: list[int] = []
    sub_lengths: list[int] = []
    chunks: list[torch.Tensor] = []
    cursor = 0
    for i in sel_idx:
        s = int(starts[i])
        l = int(lengths[i])
        sub_names.append(names[i])
        sub_starts.append(cursor)
        sub_lengths.append(l)
        chunks.append(ref[s : s + l].clone())
        cursor += l
    sub_pack = {
        "ref": torch.cat(chunks, dim=0),
        "names": sub_names,
        "starts": sub_starts,
        "lengths": sub_lengths,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f"eval_subset_{dataset}_{subset}_", suffix=".pt")
    os.close(fd)
    tmp_path = Path(tmp_name)
    torch.save(sub_pack, tmp_path)
    temp_files.append(tmp_path)
    return [str(tmp_path)], len(sub_names)


def _make_self_collision_scene_xml(orig_scene_xml: Path, temp_files: list[Path]) -> Path:
    """Create a temporary scene XML identical to scene_supermimic.xml with robot conaffinity=1."""
    robot_dir = orig_scene_xml.parent
    orig_robot_xml = (robot_dir / "supermimic.xml").read_text(encoding="utf-8")
    # Resolve meshdir to absolute path and flip robot collision geoms to conaffinity="1"
    abs_meshdir = str((robot_dir / "assets").resolve())
    robot_sc = orig_robot_xml.replace('meshdir="assets"', f'meshdir="{abs_meshdir}"').replace(
        'contype="1" conaffinity="0"', 'contype="1" conaffinity="1"'
    )
    fd_r, tmp_r = tempfile.mkstemp(prefix="supermimic_sc_", suffix=".xml")
    os.close(fd_r)
    tmp_robot_path = Path(tmp_r)
    tmp_robot_path.write_text(robot_sc, encoding="utf-8")
    temp_files.append(tmp_robot_path)

    orig_scene = orig_scene_xml.read_text(encoding="utf-8")
    scene_sc = orig_scene.replace('file="supermimic.xml"', f'file="{tmp_robot_path}"')
    fd_s, tmp_s = tempfile.mkstemp(prefix="scene_supermimic_sc_", suffix=".xml")
    os.close(fd_s)
    tmp_scene_path = Path(tmp_s)
    tmp_scene_path.write_text(scene_sc, encoding="utf-8")
    temp_files.append(tmp_scene_path)
    return tmp_scene_path


def _inspect_unisupermimic_task_contract(ckpt_path: Path) -> dict[str, Any]:
    """Read goal_frames / history_length / wm_structured from a Uni-SuperMimic checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    out: dict[str, Any] = {}
    if ck.get("format") == CHECKPOINT_FORMAT and isinstance(ck.get("task"), dict):
        t = ck["task"]
        for k in ("goal_frames", "history_length", "wm_structured"):
            if k in t:
                out[k] = t[k]
    else:
        run_cfg = ckpt_path.parent / "run_config.json"
        if run_cfg.is_file():
            rc = json.loads(run_cfg.read_text())
            snap = rc.get("contract_snapshot", {})
            mc = snap.get("env", {}).get("commands", {}).get("motion", {})
            for k in ("goal_frames", "history_length", "wm_structured"):
                if k in mc:
                    out[k] = mc[k]
        # Fallback: infer goal_frames and history_length from weight shapes
        sd = ck.get("pi") or ck.get("models", {}).get("policy")
        if isinstance(sd, dict):
            if "goal_norm.mean" in sd and "goal_frames" not in out:
                out["goal_frames"] = int(sd["goal_norm.mean"].shape[0]) // 73
            if "dec.0.weight" in sd and "enc.8.bias" in sd and "history_length" not in out:
                z_d = int(sd["enc.8.bias"].shape[0])
                obs_d = int(sd["obs_norm.mean"].shape[0])
                out["history_length"] = (int(sd["dec.0.weight"].shape[1]) - z_d) // obs_d
    return out


def build_eval_env(
    motion_files: list[str],
    num_envs: int,
    *,
    method: str,
    ckpt_path: Path,
    device_str: str,
    compile_mdp: bool,
    self_collision_physics: bool,
    temp_files: list[Path],
) -> tuple[SuperMimicManagerBasedRlEnv, Path]:
    """Construct the deterministic MuJoCo-Warp SuperMimicManagerBasedRlEnv."""
    config_dir = Path(unisupermimic_g1.__file__).resolve().parent / "conf" / "supermimic"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="config", overrides=["task=g1_super_mimic/mjwarp"])
    ensure_registries()

    OmegaConf.update(cfg, "env.commands.motion.motion_files", motion_files, merge=False)
    OmegaConf.update(cfg, "env.commands.motion.compile", bool(compile_mdp), merge=False)
    if method == "unisupermimic":
        contract = _inspect_unisupermimic_task_contract(ckpt_path)
        for k, v in contract.items():
            OmegaConf.update(cfg, f"env.commands.motion.{k}", v, merge=False)

    device = torch.device(device_str) if device_str else get_default_device()
    bound_device = configure_backend_process_device("mjwarp", str(device))
    if bound_device is not None:
        device = torch.device(bound_device)

    override = build_env_override(cfg, eval_mode=True, learner_device=str(device))
    scene_xml = Path(override["scene"]["model_file"]).resolve()
    if self_collision_physics:
        sc_xml = _make_self_collision_scene_xml(scene_xml, temp_files)
        override["scene"]["model_file"] = str(sc_xml)
        scene_xml = sc_xml

    env = cast(
        SuperMimicManagerBasedRlEnv,
        create_env(cfg, num_envs=num_envs, env_cfg_override=override),
    )
    return env, scene_xml


def build_adapter(
    env: SuperMimicManagerBasedRlEnv,
    method: str,
    ckpt_path: Path,
    policy_mode: str,
    device: torch.device,
    *,
    residual_action_override: bool | None = None,
    allow_non_deployable: bool = False,
) -> PolicyAdapter:
    if method == "unisupermimic":
        return UniSuperMimicAdapter(env, ckpt_path, policy_mode, device)
    if method == "mimicnow":
        return MimicNowAdapter(env, ckpt_path, policy_mode, device)
    if method == "partymimic":
        return PartyMimicAdapter(env, ckpt_path, policy_mode, device)
    if method in ("nablamimic_jax", "nablamimic_g1cuda"):
        return NablaMimicAdapter(
            env,
            ckpt_path,
            method,
            policy_mode,
            device,
            residual_action_override=residual_action_override,
        )
    if method in ("symsapo", "gsac"):
        return FlashSACMethodAdapter(
            env,
            ckpt_path,
            method,
            policy_mode,
            device,
            allow_non_deployable=allow_non_deployable,
        )
    if method == "blinkmimic2":
        return BlinkMimic2Adapter(env, ckpt_path, policy_mode, device)
    if method == "instanttrack":
        return InstantTrackAdapter(env, ckpt_path, policy_mode, device)
    if method in ("xmimic_v4", "xmimic_v6"):
        return XMimicV4Adapter(env, ckpt_path, policy_mode, device)
    if method == "nablapo_latest":
        return NablaPOLatestMethodAdapter(
            env,
            ckpt_path,
            policy_mode,
            device,
            residual_action_override=residual_action_override,
        )
    raise ValueError(f"Unknown method: {method!r}")


# ============================================================================
# Main GPU-Vectorized Single-Pass Strict Evaluation Loop
# ============================================================================


@torch.inference_mode()
def run_unified_evaluation(
    env: SuperMimicManagerBasedRlEnv,
    adapter: PolicyAdapter,
    scene_xml: Path,
    *,
    refill_every: int = 1,
    self_collision_physics: bool = False,
    enable_self_contact_probe: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all clips once from frame 0, computing all 4 papers' strict metrics on GPU."""
    device = torch.device(env.device)
    mdp = cast(MDP, env.supermimic_mdp)
    motion = mdp.motion
    kin = mdp.kin
    num_clips = len(motion.names)
    num_envs = int(env.num_envs)
    assert 1 <= num_envs <= num_clips, f"num_envs={num_envs} must be in [1, {num_clips}]"

    # Attach zero-sync GPU self-contact detector right inside update_state (before auto_reset!)
    sc_detector: MJWarpSelfContactDetector | None = None
    orig_update_state = env.update_state
    if enable_self_contact_probe:
        sc_detector = MJWarpSelfContactDetector(
            env.backend,
            str(scene_xml),
            num_envs,
            device,
            live_physics=self_collision_physics,
        )

        def _hooked_update_state(st: Any) -> Any:
            out_st = orig_update_state(st)
            assert sc_detector is not None
            sc_detector.detect()
            return out_st

        env.update_state = _hooked_update_state  # type: ignore[method-assign]

    # Compile step-hot kinematics + metric computation when env uses compiled MDP (15x FK speedup!)
    use_compiled_metrics = bool(getattr(env._supermimic_command.cfg, "compile", False))
    compiled_ref_body_state = (
        torch.compile(motion.body_state) if (use_compiled_metrics and motion.compact) else motion.body_state
    )

    def _compute_step_kin_metrics(
        s1_flat: torch.Tensor,
        ref_p: torch.Tensor,
        ref_R: torch.Tensor,
        ref_q: torch.Tensor,
        ref_body_p: torch.Tensor,
        ref_body_R: torch.Tensor,
        ref_body_v: torch.Tensor,
        prev_bv: torch.Tensor,
        prev_rbv: torch.Tensor,
        a_cur: torch.Tensor,
        a_prev: torch.Tensor,
        default_q_t: torch.Tensor,
        alpha_t: torch.Tensor,
        kp_t: torch.Tensor,
        kd_t: torch.Tensor,
        effort_thr_t: torch.Tensor,
        soft_lo_t: torch.Tensor,
        soft_hi_t: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        p1, R1, v1, w1, q1, qd1 = mdp.codec.unflatten(s1_flat)
        body_p, body_R, body_v, _ = kin.forward(p1, R1, v1, w1, q1, qd1)
        delta_R = yaw_mat(matmul(R1, ref_R.transpose(-1, -2)))
        anchor = torch.cat((p1[..., :2], ref_p[..., 2:3]), dim=-1)
        ref_body_p_re = anchor.unsqueeze(-2) + matvec(
            delta_R.unsqueeze(-3), ref_body_p - ref_p.unsqueeze(-2)
        )
        ref_body_R_re = matmul(delta_R.unsqueeze(-3), ref_body_R)
        g_mpjpe_m = torch.linalg.norm(body_p - ref_body_p, dim=-1).mean(dim=-1)
        l_mpjpe_m = torch.linalg.norm(body_p - ref_body_p_re, dim=-1).mean(dim=-1)
        dq = q1 - ref_q
        jerr_l1 = dq.abs().mean(dim=-1)
        jerr_l2 = torch.linalg.norm(dq, dim=-1) * (1.0 / math.sqrt(NUM_JOINTS))
        ori_body_rad = _rot_angle(ref_body_R_re, body_R).mean(dim=-1)
        ori_root_rad = _rot_angle(ref_R, R1)
        vel_err = torch.linalg.norm(body_v - ref_body_v, dim=-1).mean(dim=-1)
        acc_err = torch.linalg.norm((body_v - prev_bv) - (ref_body_v - prev_rbv), dim=-1).mean(dim=-1) * (
            1.0 / CONTROL_DT
        )
        act_rate = ((a_cur - a_prev) ** 2).sum(dim=-1)
        jlim_viol = ((q1 < soft_lo_t) | (q1 > soft_hi_t)).any(dim=-1).to(torch.float64)
        q_tgt = default_q_t + alpha_t * a_cur
        tau = kp_t * (q_tgt - q1) - kd_t * qd1
        torque_sat_frac = (tau.abs() >= effort_thr_t).to(torch.float64).mean(dim=-1)
        return (
            body_v,
            g_mpjpe_m,
            l_mpjpe_m,
            jerr_l1,
            jerr_l2,
            ori_body_rad,
            ori_root_rad,
            vel_err,
            acc_err,
            act_rate,
            jlim_viol,
            torque_sat_frac,
        )

    step_metrics_fn = torch.compile(_compute_step_kin_metrics) if use_compiled_metrics else _compute_step_kin_metrics

    # Precompute motor & joint-limit constants on device
    default_q = mdp.default_q.to(device).float()
    alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    kp = torch.tensor([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    kd = torch.tensor([_kd(motor_of(n)[2]) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
    effort_thr = 0.99 * torch.tensor(
        [motor_of(n)[0] for n in G1_JOINT_NAMES], dtype=torch.float32, device=device
    )
    soft_lo = mdp.soft_lo.to(device).float()
    soft_hi = mdp.soft_hi.to(device).float()
    inv_sqrt_29 = 1.0 / math.sqrt(NUM_JOINTS)
    inv_dt = 1.0 / CONTROL_DT

    # Longest-first clip recycling (matches Uni-SuperMimic evaluate.py)
    clip_order = motion.clip_len.argsort(descending=True, stable=True).to(device)
    ordered_starts = motion.clip_start[clip_order].clone()
    assigned = clip_order[:num_envs].clone()
    next_clip = num_envs

    # Per-clip accumulators (size num_clips + 1: last slot is a sink for idle envs -> zero-sync!)
    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_ori_bad_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_l_mpjpe_sum = torch.zeros(S, dtype=torch.float64, device=device)
    clip_sc_cnt = torch.zeros(S, dtype=torch.int64, device=device)

    # Global active-step accumulators (FP64 on GPU -> zero precision drift over 47M frames!)
    tot_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_g_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_l_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l1 = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l2 = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_body = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_root = torch.zeros((), dtype=torch.float64, device=device)
    tot_vel = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_act_rate = torch.zeros((), dtype=torch.float64, device=device)
    tot_jlim_viol = torch.zeros((), dtype=torch.float64, device=device)
    tot_torque_sat = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_pairs = torch.zeros((), dtype=torch.float64, device=device)

    # Per-slot tracking for E_acc (excluding step 0 of each clip!) & batched refill
    prev_body_v = torch.zeros((num_envs, len(TRACKED_BODIES), 3), dtype=torch.float32, device=device)
    prev_ref_body_v = torch.zeros((num_envs, len(TRACKED_BODIES), 3), dtype=torch.float32, device=device)
    has_prev_vel = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)

    # Initial reset
    _, reset_info = env.reset_to_frames(ordered_starts[:num_envs].clone())
    current = reset_info[STATE_KEY]
    adapter.restart(current)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_eval_start = time.perf_counter()

    step_idx = 0
    try:
        while True:
            active = (assigned >= 0) & (~slot_done)
            env_action = adapter.act(current)
            # Keep inactive/waiting slots safely at zero action so they never blow up before refill
            env_action = torch.where(active.unsqueeze(-1), env_action, zeros_action)

            state = env.step(env_action)
            transition = state.info[TRANSITION_KEY]
            current = state.info[STATE_KEY]
            step_idx += 1

            # --- Pure GPU metric accumulation (ZERO host sync!) ---
            active_f64 = active.to(torch.float64)
            active_i64 = active.to(torch.int64)
            slot_clip = torch.where(active, assigned, sink)

            f1 = transition["f"] + 1
            ref_p, ref_R, _, _, ref_q, _ = motion.ref_state(f1)
            ref_body_p, ref_body_R, ref_body_v, _ = compiled_ref_body_state(f1)
            (
                body_v,
                g_mpjpe_m,
                l_mpjpe_m,
                jerr_l1,
                jerr_l2,
                ori_body_rad,
                ori_root_rad,
                vel_err,
                acc_err,
                act_rate,
                jlim_viol,
                torque_sat_frac,
            ) = step_metrics_fn(
                transition["s1"],
                ref_p,
                ref_R,
                ref_q,
                ref_body_p,
                ref_body_R,
                ref_body_v,
                prev_body_v,
                prev_ref_body_v,
                transition["a"],
                transition["a_prev"],
                default_q,
                alpha,
                kp,
                kd,
                effort_thr,
                soft_lo,
                soft_hi,
            )
            acc_active_f64 = (active & has_prev_vel).to(torch.float64)
            prev_body_v.copy_(body_v)
            prev_ref_body_v.copy_(ref_body_v)
            has_prev_vel.logical_or_(active)

            # Per-clip scatter accumulation (index_add_ to sink slot for inactive envs)
            clip_returns.index_add_(0, slot_clip, transition["r"].to(torch.float64) * active_f64)
            clip_steps.index_add_(0, slot_clip, active_i64)
            clip_failed_cnt.index_add_(0, slot_clip, (transition["term"] & active).to(torch.int64))
            clip_ori_bad_cnt.index_add_(
                0, slot_clip, ((ori_root_rad > STRICT_ORI_RAD) & active).to(torch.int64)
            )
            clip_l_mpjpe_sum.index_add_(0, slot_clip, l_mpjpe_m.to(torch.float64) * active_f64)

            # Global scalar accumulations
            tot_steps.add_(active_f64.sum())
            tot_g_mpjpe.add_((g_mpjpe_m.to(torch.float64) * active_f64).sum())
            tot_l_mpjpe.add_((l_mpjpe_m.to(torch.float64) * active_f64).sum())
            tot_jerr_l1.add_((jerr_l1.to(torch.float64) * active_f64).sum())
            tot_jerr_l2.add_((jerr_l2.to(torch.float64) * active_f64).sum())
            tot_ori_body.add_((ori_body_rad.to(torch.float64) * active_f64).sum())
            tot_ori_root.add_((ori_root_rad.to(torch.float64) * active_f64).sum())
            tot_vel.add_((vel_err.to(torch.float64) * active_f64).sum())
            tot_acc.add_((acc_err.to(torch.float64) * acc_active_f64).sum())
            tot_acc_steps.add_(acc_active_f64.sum())
            tot_act_rate.add_((act_rate.to(torch.float64) * active_f64).sum())
            tot_jlim_viol.add_((jlim_viol * active_f64).sum())
            tot_torque_sat.add_((torque_sat_frac * active_f64).sum())

            if sc_detector is not None:
                sc_has = sc_detector.has_t
                sc_pairs = sc_detector.pairs_t
                clip_sc_cnt.index_add_(0, slot_clip, (sc_has & active).to(torch.int64))
                tot_sc_steps.add_((sc_has.to(torch.float64) * active_f64).sum())
                tot_sc_pairs.add_((sc_pairs.to(torch.float64) * active_f64).sum())

            # Mark completed slots on GPU without syncing
            slot_done.logical_or_(transition["done"] & active)

            # Batched clip recycling every `refill_every` steps (no per-step host sync!)
            if step_idx % refill_every != 0:
                continue

            finished = slot_done.nonzero(as_tuple=False).flatten()
            if finished.numel() > 0:
                reset_count = min(int(finished.numel()), num_clips - next_clip)
                if reset_count > 0:
                    reset_ids = finished[:reset_count]
                    reset_clips = clip_order[next_clip : next_clip + reset_count]
                    _, reset_info = env.reset_to_frames(
                        ordered_starts[next_clip : next_clip + reset_count],
                        env_ids=reset_ids,
                    )
                    current = reset_info[STATE_KEY]
                    adapter.restart_rows(current, reset_ids)
                    assigned[reset_ids] = reset_clips
                    slot_done[reset_ids] = False
                    has_prev_vel[reset_ids] = False
                    next_clip += reset_count
                if reset_count < int(finished.numel()):
                    idle_ids = finished[reset_count:]
                    assigned[idle_ids] = -1
                    slot_done[idle_ids] = False
                    has_prev_vel[idle_ids] = False

                if next_clip >= num_clips and not bool((assigned >= 0).any().item()):
                    break
    finally:
        env.update_state = orig_update_state  # type: ignore[method-assign]

    torch.cuda.synchronize(device)
    free_after, total_mem = torch.cuda.mem_get_info(device)
    eval_s = time.perf_counter() - t_eval_start
    peak_torch_gb = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    used_cuda_gb = (total_mem - free_after) / (1024.0**3)
    peak_vram_gb = max(peak_torch_gb, used_cuda_gb)

    # Final reduction on CPU (only once at the very end!)
    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = (clip_failed_cnt[:num_clips] > 0).cpu().numpy()
    ori_bad = clip_ori_bad_cnt[:num_clips].cpu().numpy()
    clip_mpjpe_m = clip_l_mpjpe_sum[:num_clips].cpu().numpy() / np.maximum(steps, 1)
    clip_sc_steps = clip_sc_cnt[:num_clips].cpu().numpy()
    clip_sc = clip_sc_steps > 0
    clip_lens = motion.clip_len.cpu().numpy()

    max_steps_per_clip = clip_lens - 1
    max_returns = max_steps_per_clip.astype(np.float64) * MAX_STEP_REWARD
    norm_returns = returns / max_returns

    n_failed = int(failed.sum())
    strict_ok = (~failed) & (ori_bad <= STRICT_ORI_MAX_BAD_STEPS)

    q_vals = np.quantile(norm_returns, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    worst_idx = np.argsort(norm_returns, kind="stable")[: min(10, num_clips)]
    worst10 = [
        {
            "name": str(motion.names[int(i)]),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "failed": bool(failed[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
        }
        for i in worst_idx
    ]
    failed_idx = np.where(failed)[0]
    if failed_idx.size > 0:
        failed_idx = failed_idx[np.argsort(norm_returns[failed_idx], kind="stable")][:250]
    failed_clips_list = [
        {
            "clip_idx": int(i),
            "name": str(motion.names[int(i)]),
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(clip_lens[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
            "ori_bad_steps": int(ori_bad[int(i)]),
            "sc_steps": int(clip_sc_steps[int(i)]),
        }
        for i in failed_idx
    ]

    denom_steps = max(float(tot_steps.item()), 1.0)
    denom_acc = max(float(tot_acc_steps.item()), 1.0)
    e_ori_body_rad = float(tot_ori_body.item()) / denom_steps
    e_ori_root_rad = float(tot_ori_root.item()) / denom_steps

    result: dict[str, Any] = {
        # Coverage & stability
        "n_clips": int(num_clips),
        "n_failed": n_failed,
        "success_rate_pct": round(100.0 * (1.0 - n_failed / num_clips), 4),
        "strict_success_rate_pct": round(100.0 * float(strict_ok.mean()), 4),
        "alive_frac_pct": round(100.0 * float(steps.sum()) / float(max_steps_per_clip.sum()), 4),
        "self_contact_rate_pct": round(100.0 * float(tot_sc_steps.item()) / denom_steps, 4),
        "self_contact_pairs_per_step": round(float(tot_sc_pairs.item()) / denom_steps, 5),
        "clips_with_self_contact_pct": round(100.0 * float(clip_sc.mean()), 4),
        # Tracking return & tail distribution
        "norm_return": round(float(norm_returns.mean()), 6),
        "norm_return_framew": round(float(returns.sum() / max_returns.sum()), 6),
        "ret_min": round(float(q_vals[0]), 6),
        "ret_p1": round(float(q_vals[1]), 6),
        "ret_p5": round(float(q_vals[2]), 6),
        "ret_p10": round(float(q_vals[3]), 6),
        "ret_median": round(float(q_vals[4]), 6),
        "ret_p90": round(float(q_vals[5]), 6),
        "worst10_clips": worst10,
        "failed_clips": failed_clips_list,
        # Kinematics & deployment smoothness (14 TRACKED_BODIES)
        "E_g_mpjpe_mm": round(float(tot_g_mpjpe.item()) / denom_steps * 1000.0, 3),
        "E_mpjpe_mm": round(float(tot_l_mpjpe.item()) / denom_steps * 1000.0, 3),
        "jerr_rad": round(float(tot_jerr_l1.item()) / denom_steps, 5),
        "jerr_l2_rad": round(float(tot_jerr_l2.item()) / denom_steps, 5),
        "E_ori_body_rad": round(e_ori_body_rad, 5),
        "E_ori_body_deg": round(math.degrees(e_ori_body_rad), 4),
        "E_ori_root_deg": round(math.degrees(e_ori_root_rad), 4),
        "E_vel_mps": round(float(tot_vel.item()) / denom_steps, 5),
        "E_acc_mps2": round(float(tot_acc.item()) / denom_acc, 5),
        "action_rate": round(float(tot_act_rate.item()) / denom_steps, 5),
        "joint_limit_viol_rate_pct": round(100.0 * float(tot_jlim_viol.item()) / denom_steps, 4),
        "torque_sat_rate_pct": round(100.0 * float(tot_torque_sat.item()) / denom_steps, 4),
        # Runtime & metadata
        "eval_s": round(eval_s, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "policy_type": adapter.policy_type,
        "policy_mode": adapter.policy_mode,
        "resolved_policy_mode": adapter.resolved_policy_mode,
        "actor_key": adapter.actor_key,
        "deployable_verified": adapter.deployable_verified,
        "uses_residual_action": adapter.uses_residual_action,
        "self_collision_physics": bool(self_collision_physics),
        "self_contact_probe_enabled": bool(enable_self_contact_probe),
        "num_envs": num_envs,
        "refill_every": int(refill_every),
        "total_active_steps": int(round(denom_steps)),
        "vector_steps": int(step_idx),
    }

    return result, {
        motion.names[i]: {
            "norm_return": round(float(norm_returns[i]), 6),
            "steps": int(steps[i]),
            "clip_len": int(clip_lens[i]),
            "failed": bool(failed[i]),
            "strict_success": bool(strict_ok[i]),
            "ori_bad_steps": int(ori_bad[i]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[i] * 1000.0), 3),
            "has_self_contact": bool(clip_sc[i]),
        }
        for i in range(num_clips)
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified strict deterministic MuJoCo-Warp evaluator (10 methods x 4 datasets)."
    )
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--ckpt", required=True, type=Path, help="Checkpoint file (.pt, .pkl, or .npz)")
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument(
        "--motion-pt",
        default=None,
        help="Explicit compact .pt library or CSV directory (overrides --dataset)",
    )
    ap.add_argument(
        "--subset",
        type=int,
        default=0,
        help="0 = ALL clips; >0 = deterministic length-stratified subset of N clips",
    )
    ap.add_argument(
        "--num-envs",
        type=int,
        default=16384,
        help="Max parallel MuJoCo-Warp envs (auto-capped to min(num_envs, num_clips))",
    )
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument(
        "--refill-every",
        type=int,
        default=0,
        help="Clip-recycling check cadence in steps (0 = auto: 1 for <=256 clips, 10 for >256)",
    )
    ap.add_argument("--out", "--out-json", dest="out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--save-per-clip", action="store_true", help="Include full per_clip dict in JSON")
    ap.add_argument(
        "--residual-action",
        dest="residual_action",
        action="store_true",
        default=None,
        help="Force residual_action=True (only needed for nablamimic_jax without config.json)",
    )
    ap.add_argument(
        "--no-residual-action",
        dest="residual_action",
        action="store_false",
        help="Force residual_action=False",
    )
    ap.add_argument(
        "--self-collision-physics",
        action="store_true",
        default=False,
        help="Enable robot-vs-robot contact forces inside physics (default: exact Uni-SuperMimic physics + passive probe)",
    )
    ap.add_argument(
        "--no-self-contact-probe",
        action="store_true",
        default=False,
        help="Disable GPU self-contact probe",
    )
    ap.add_argument("--compile", dest="compile", action="store_true", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--allow-non-deployable", action="store_true", default=False)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    t_total = time.perf_counter()
    ckpt_path = args.ckpt.resolve()
    if not (ckpt_path.is_file() or (args.method == "nablapo_latest" and ckpt_path.is_dir())):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    temp_files: list[Path] = []
    env: SuperMimicManagerBasedRlEnv | None = None
    try:
        motion_files, num_clips = resolve_motion_files(
            args.dataset, args.motion_pt, int(args.subset), temp_files
        )
        num_envs = min(int(args.num_envs), num_clips)
        if num_envs <= 0:
            raise ValueError(f"Invalid num_envs={num_envs} for num_clips={num_clips}")

        compile_mdp = True if args.compile is None else bool(args.compile)
        refill_every = (1 if num_clips <= 256 else 10) if args.refill_every <= 0 else int(args.refill_every)

        env, scene_xml = build_eval_env(
            motion_files,
            num_envs,
            method=args.method,
            ckpt_path=ckpt_path,
            device_str=args.device,
            compile_mdp=compile_mdp,
            self_collision_physics=args.self_collision_physics,
            temp_files=temp_files,
        )
        device = torch.device(env.device)
        adapter = build_adapter(
            env,
            args.method,
            ckpt_path,
            args.policy_mode,
            device,
            residual_action_override=args.residual_action,
            allow_non_deployable=args.allow_non_deployable,
        )

        result, per_clip = run_unified_evaluation(
            env,
            adapter,
            scene_xml,
            refill_every=refill_every,
            self_collision_physics=args.self_collision_physics,
            enable_self_contact_probe=not args.no_self_contact_probe,
        )
        result["method"] = args.method
        result["dataset"] = args.dataset if args.motion_pt is None else str(args.motion_pt)
        result["subset"] = int(args.subset)
        result["ckpt"] = str(ckpt_path)
        result["total_s"] = round(time.perf_counter() - t_total, 3)

        if args.save_per_clip:
            result["per_clip"] = per_clip

        # Auto-attach exact 129,420 intersection summary whenever evaluating full 129,514 or 129,487 store
        audit_diff_p = GSAC_ROOT / "results" / "bones_seed_129514_vs_129487_audit.json"
        if num_clips in (129514, 129487) and audit_diff_p.is_file():
            ad = json.loads(audit_diff_p.read_text(encoding="utf-8"))
            excl_set = set(ad["only_in_official_129514_clips"] if num_clips == 129514 else ad["only_in_unisupermimic_129487_clips"])
            inter_items = [v for k, v in per_clip.items() if k not in excl_set]
            diff_items = [(k, v) for k, v in per_clip.items() if k in excl_set]
            if len(inter_items) == 129420:
                ir = np.array([v["norm_return"] for v in inter_items], dtype=np.float64)
                ifail = np.array([v["failed"] for v in inter_items], dtype=bool)
                ist = np.array([v["strict_success"] for v in inter_items], dtype=bool)
                iq = np.quantile(ir, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
                result["intersection_129420"] = {
                    "n_clips": len(inter_items),
                    "n_failed": int(ifail.sum()),
                    "success_rate_pct": round(100.0 * (1.0 - float(ifail.mean())), 4),
                    "strict_success_rate_pct": round(100.0 * float(ist.mean()), 4),
                    "norm_return": round(float(ir.mean()), 6),
                    "ret_min": round(float(iq[0]), 6),
                    "ret_p1": round(float(iq[1]), 6),
                    "ret_p5": round(float(iq[2]), 6),
                    "ret_p10": round(float(iq[3]), 6),
                    "ret_median": round(float(iq[4]), 6),
                    "ret_p90": round(float(iq[5]), 6),
                    "mean_clip_mpjpe_mm": round(float(np.mean([v["mean_mpjpe_mm"] for v in inter_items])), 3),
                    "clips_with_self_contact_pct": round(100.0 * float(np.mean([v["has_self_contact"] for v in inter_items])), 4),
                }
                result["diff_only_subset"] = {
                    "label": "only_in_129514_94" if num_clips == 129514 else "only_in_129487_67",
                    "n_clips": len(diff_items),
                    "n_failed": int(sum(1 for _, v in diff_items if v["failed"])),
                    "norm_return": round(float(np.mean([v["norm_return"] for _, v in diff_items])), 6) if diff_items else None,
                    "failed_names": [k for k, v in diff_items if v["failed"]],
                }

        if args.out is not None:
            _atomic_write_json(args.out.resolve(), result)

        summary = {k: v for k, v in result.items() if k != "per_clip"}
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if env is not None:
            with torch.inference_mode():
                env.close()
                cast(Any, env.backend).close()
        for tf in temp_files:
            tf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
