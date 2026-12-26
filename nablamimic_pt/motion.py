"""GPU-resident LAFAN1 50 Hz Motion Library & Baked G1 Robot Constants (ZERO runtime MuJoCo dependency).

Matches official NablaMimic v0.2.0 (third_party/NablaMimic/src/nablamimic/{motion.py,env.py,robot.py})
to < 1e-6 on every robot constant and reference feature.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BAKED_MODEL = ROOT / "baked" / "g1_nablamimic.bin"
DEFAULT_CACHE_DIR = ROOT / "third_party" / "NablaMimic" / "data" / "cache"
CACHE_TAG = "50hz_3696f8c8"

# Exact NablaMimic / BeyondMimic constants (env.py)
G1_NB = 30
G1_NUM_LINKS = 32
G1_NQ = 36
G1_NV = 35
G1_NV_PAD = 36
G1_NU = 29
G1_NPTS = 72
G1_NNZ_PAD = 344
G1_DESC_LEN = 308
G1_BAKED_MAGIC = 0x47314355
G1_BAKED_VERSION = 2

BM_BODIES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
# MotrixSim / G1Cuda 32-link indices corresponding to BM_BODIES (mj_body_id + 1)
BM_LINK_IDX: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31)
ANCHOR_NAME = "torso_link"
ANCHOR_K = BM_BODIES.index(ANCHOR_NAME)  # 7
TORSO_LINK_ID = BM_LINK_IDX[ANCHOR_K]    # 17

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

Q0_MAP: dict[str, float] = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "elbow": 0.6,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "shoulder_pitch": 0.2,
}

DT = 0.02
BIN_SIZE = 50
HIST = 10
FUTURE = 10
PROPRIO_DIM = 93
GOAL_FRAME_DIM = 68
ANCHOR_DIM = 9
GOAL_ANCHOR = slice(3, 9)
GOAL_ANC_DIM = GOAL_ANCHOR.stop - GOAL_ANCHOR.start  # 6
GOAL_REF_DIM = FUTURE * GOAL_FRAME_DIM               # 680
GOAL_DIM = GOAL_REF_DIM + GOAL_ANC_DIM               # 686
HIST_DIM = HIST * PROPRIO_DIM                        # 930
XI_DIM = 1 + G1_NU + 3                               # 33
CRITIC_DIM = PROPRIO_DIM + ANCHOR_DIM + GOAL_DIM + 1 + 3 + XI_DIM  # 825

STD: dict[str, float] = {
    "body_pos": 0.3,
    "body_ori": 0.4,
    "body_lin_vel": 1.0,
    "body_ang_vel": 3.14,
    "root_pos": 0.3,
    "root_ori": 0.4,
}
REW_W: dict[str, float] = {
    "body_pos": 1.0,
    "body_ori": 1.0,
    "body_lin_vel": 1.0,
    "body_ang_vel": 1.0,
    "root_pos": 0.5,
    "root_ori": 0.5,
    "action_rate": -0.1,
    "joint_limit": -2.0,
}
TERMS: tuple[str, ...] = tuple(REW_W.keys())
MAX_REWARD: float = DT * (
    REW_W["body_pos"]
    + REW_W["body_ori"]
    + REW_W["body_lin_vel"]
    + REW_W["body_ang_vel"]
    + REW_W["root_pos"]
    + REW_W["root_ori"]
)  # 0.10

NOISE: dict[str, float] = {
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "ang_vel": 0.2,
    "gravity": 0.05,
}
SCALE_JVEL = 1.0 / 5.0
SCALE_AVEL = 1.0 / 2.0


def _build_q0_np() -> np.ndarray:
    q0 = np.zeros(G1_NU, dtype=np.float64)
    for i, name in enumerate(G1_JOINT_NAMES):
        for substr, val in Q0_MAP.items():
            if substr in name:
                q0[i] = val
    return q0


Q0_NP_F64 = _build_q0_np()
Q0_NP_F32 = Q0_NP_F64.astype(np.float32)


# ============================================================================
# Binary parser for baked/g1_nablamimic.bin (exact mirror of csrc/g1_model.h)
# ============================================================================
class _G1Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class _G1ForceModel(ctypes.Structure):
    _fields_ = [
        ("k", ctypes.c_float), ("d", ctypes.c_float), ("d0", ctypes.c_float), ("dmax", ctypes.c_float),
        ("width", ctypes.c_float), ("middle", ctypes.c_float), ("power", ctypes.c_float),
        ("force_type", ctypes.c_int32),
    ]


class _G1ContactPoint(ctypes.Structure):
    _fields_ = [
        ("local_x", ctypes.c_float), ("local_y", ctypes.c_float), ("local_z", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("priority", ctypes.c_int32),
        ("friction", ctypes.c_float),
        ("_pad0", ctypes.c_int32),
    ]


class _G1CudaModelStruct(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_bodies", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("torso_body_idx", ctypes.c_int32),
        ("floor_priority", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("gravity_x", ctypes.c_float),
        ("gravity_y", ctypes.c_float),
        ("gravity_z", ctypes.c_float),
        ("solver_tol", ctypes.c_float),
        ("max_iterations", ctypes.c_int32),
        ("num_pts", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("contact_fm", _G1ForceModel),
        ("limit_fm", _G1ForceModel),
        ("parent", ctypes.c_int32 * 32),
        ("axis_id", ctypes.c_int32 * 32),
        ("child_start", ctypes.c_int32 * 32),
        ("child_count", ctypes.c_int32 * 32),
        ("children", ctypes.c_int32 * 32),
        ("layer_offsets", ctypes.c_int32 * 16),
        ("layer_bodies", ctypes.c_int32 * 32),
        ("p2j_pos", _G1Float4 * 32),
        ("p2j_quat", _G1Float4 * 32),
        ("mass", ctypes.c_float * 32),
        ("com_local", _G1Float4 * 32),
        ("diag_inertia", _G1Float4 * 32),
        ("iquat", _G1Float4 * 32),
        ("body_invweight0", ctypes.c_float * 32),
        ("dof_invweight0", ctypes.c_float * G1_NV_PAD),
        ("dof_armature", ctypes.c_float * G1_NV_PAD),
        ("dof_body", ctypes.c_int32 * G1_NV_PAD),
        ("body_anc_nnz", ctypes.c_int32 * 32),
        ("body_anc_dofs", ctypes.c_uint8 * (32 * 16)),
        ("row_off", ctypes.c_uint16 * G1_NV_PAD),
        ("dof_depth_pos", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_start", ctypes.c_uint16 * G1_NV_PAD),
        ("desc_count", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_dofs", ctypes.c_uint8 * G1_DESC_LEN),
        ("nz_ij", ctypes.c_uint16 * G1_NNZ_PAD),
        ("sym_pair_ij", ctypes.c_uint16 * 138),
        ("act_kp", ctypes.c_float * 32),
        ("act_kv", ctypes.c_float * 32),
        ("act_fmin", ctypes.c_float * 32),
        ("act_fmax", ctypes.c_float * 32),
        ("lim_lo", ctypes.c_float * 32),
        ("lim_hi", ctypes.c_float * 32),
        ("init_qpos", ctypes.c_float * G1_NV_PAD),
        ("init_ctrl", ctypes.c_float * 32),
        ("pts", _G1ContactPoint * G1_NPTS),
    ]


class G1RobotConst:
    """Exact Unitree G1 constants loaded directly from baked/g1_nablamimic.bin onto GPU."""

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        model_path: str | Path = DEFAULT_BAKED_MODEL,
    ):
        self.device = torch.device(device)
        self.model_path = Path(model_path).resolve()
        raw = self.model_path.read_bytes()
        expected = ctypes.sizeof(_G1CudaModelStruct)
        if len(raw) != expected:
            raise ValueError(f"Baked model size mismatch: {len(raw)} != {expected} ({self.model_path})")
        cm = _G1CudaModelStruct.from_buffer_copy(raw)
        if cm.magic != G1_BAKED_MAGIC or cm.version != G1_BAKED_VERSION:
            raise ValueError(f"Invalid baked model header: magic=0x{cm.magic:x}, version={cm.version}")

        kp = np.array([cm.act_kp[i] for i in range(G1_NU)], dtype=np.float64)
        kv = np.array([cm.act_kv[i] for i in range(G1_NU)], dtype=np.float64)
        effort = np.array([cm.act_fmax[i] for i in range(G1_NU)], dtype=np.float64)
        lim_lo = np.array([cm.lim_lo[i] for i in range(G1_NU)], dtype=np.float64)
        lim_hi = np.array([cm.lim_hi[i] for i in range(G1_NU)], dtype=np.float64)

        action_scale = (0.25 * effort / kp).astype(np.float32)
        ext = effort / kp
        ctrl_lo = (lim_lo - ext).astype(np.float32)
        ctrl_hi = (lim_hi + ext).astype(np.float32)
        mid = 0.5 * (lim_lo + lim_hi)
        half = 0.5 * (lim_hi - lim_lo) * 0.9
        soft_lo = (mid - half).astype(np.float32)
        soft_hi = (mid + half).astype(np.float32)

        self.nu = G1_NU
        self.nq = G1_NQ
        self.nv = G1_NV
        self.torso_body_idx = int(cm.torso_body_idx)
        self.torso_link_id = self.torso_body_idx + 2  # 17
        assert self.torso_link_id == TORSO_LINK_ID
        self.anchor_k = ANCHOR_K

        self.q0_np = Q0_NP_F32.copy()
        self.kp_np = kp.astype(np.float32)
        self.kv_np = kv.astype(np.float32)
        self.effort_np = effort.astype(np.float32)
        self.action_scale_np = action_scale
        self.ctrl_lo_np = ctrl_lo
        self.ctrl_hi_np = ctrl_hi
        self.soft_lo_np = soft_lo
        self.soft_hi_np = soft_hi

        dev = self.device
        self.q0 = torch.from_numpy(self.q0_np).to(dev)
        self.kp = torch.from_numpy(self.kp_np).to(dev)
        self.kv = torch.from_numpy(self.kv_np).to(dev)
        self.effort = torch.from_numpy(self.effort_np).to(dev)
        self.action_scale = torch.from_numpy(self.action_scale_np).to(dev)
        self.action_scale_sq = (self.action_scale * self.action_scale).contiguous()
        self.inv_action_scale = (1.0 / self.action_scale).contiguous()
        self.ctrl_lo = torch.from_numpy(self.ctrl_lo_np).to(dev)
        self.ctrl_hi = torch.from_numpy(self.ctrl_hi_np).to(dev)
        self.soft_lo = torch.from_numpy(self.soft_lo_np).to(dev)
        self.soft_hi = torch.from_numpy(self.soft_hi_np).to(dev)
        self.bm_link_idx = torch.tensor(BM_LINK_IDX, dtype=torch.long, device=dev)
        self.bm_link_idx_i32 = torch.tensor(BM_LINK_IDX, dtype=torch.int32, device=dev)

        noise_vec = np.concatenate([
            np.full(G1_NU, NOISE["joint_pos"], dtype=np.float32),
            np.full(G1_NU, NOISE["joint_vel"] * SCALE_JVEL, dtype=np.float32),
            np.full(3, NOISE["ang_vel"] * SCALE_AVEL, dtype=np.float32),
            np.full(3, NOISE["gravity"], dtype=np.float32),
            np.zeros(G1_NU, dtype=np.float32),
        ])
        self.proprio_noise_lim = torch.from_numpy(noise_vec).to(dev)
        self.anchor_noise_lim = torch.full((GOAL_ANC_DIM,), 0.05, dtype=torch.float32, device=dev)
        self.reset_pos_lim = torch.tensor([0.05, 0.05, 0.01], dtype=torch.float32, device=dev)
        self.reset_rpy_lim = torch.tensor([0.1, 0.1, 0.2], dtype=torch.float32, device=dev)
        self.reset_vel_lim = torch.tensor([0.5, 0.5, 0.2, 0.52, 0.52, 0.78], dtype=torch.float32, device=dev)
        self.com_lim = torch.tensor([0.025, 0.05, 0.05], dtype=torch.float32, device=dev)


# ============================================================================
# Motion Library Loader (50 Hz LAFAN1 .npz cache -> GPU)
# ============================================================================
def _np_rotate_inv(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by inverse of unit quaternion q (wxyz), matching env.py _np_rotate_inv."""
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    r = np.stack([
        np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], axis=-1),
        np.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], axis=-1),
        np.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1),
    ], axis=-2)
    return np.einsum("...ji,...j->...i", r, v)


def _compute_goal_features_np(qpos_wxyz: np.ndarray, qvel: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Exact mirror of TrackingEnv._goal_features in third_party/NablaMimic/src/nablamimic/env.py."""
    q = qpos_wxyz[:, 3:7].astype(np.float64)
    grav = _np_rotate_inv(q, np.array([0.0, 0.0, -1.0], dtype=np.float64))
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    qy = np.stack([np.cos(0.5 * yaw), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(0.5 * yaw)], axis=-1)
    lin_h = _np_rotate_inv(qy, qvel[:, :3].astype(np.float64))
    feat = np.concatenate([
        qpos_wxyz[:, 7:].astype(np.float64) - q0.astype(np.float64),
        qvel[:, 6:].astype(np.float64) * SCALE_JVEL,
        grav,
        qvel[:, 3:6].astype(np.float64) * SCALE_AVEL,
        lin_h,
        qpos_wxyz[:, 2:3].astype(np.float64),
    ], axis=1)
    return feat.astype(np.float32)


def discover_cache_clips(cache_dir: str | Path = DEFAULT_CACHE_DIR, tag: str = CACHE_TAG) -> list[str]:
    """Return sorted clip names matching nablamimic.motion.all_clip_names()."""
    cdir = Path(cache_dir)
    suffix = f"_{tag}.npz"
    names = []
    for p in cdir.glob(f"*{suffix}"):
        if p.name.endswith(suffix):
            names.append(p.name[: -len(suffix)])
    names.sort()
    return names


class MotionLibGPU:
    """Concatenated 50 Hz LAFAN1 reference library resident on CUDA."""

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        clips: Sequence[str] | str = ("all",),
        *,
        device: str | torch.device = "cuda:0",
        q0_np: np.ndarray | None = None,
        tag: str = CACHE_TAG,
        fps: float = 50.0,
    ):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir).resolve()
        self.fps = float(fps)

        if isinstance(clips, str):
            clip_list = discover_cache_clips(self.cache_dir, tag) if clips == "all" else [clips]
        elif list(clips) == ["all"]:
            clip_list = discover_cache_clips(self.cache_dir, tag)
        else:
            clip_list = list(clips)
        if not clip_list:
            raise FileNotFoundError(f"No *_{tag}.npz cache files found in {self.cache_dir}")

        qpos_list, qvel_list = [], []
        bpos_list, bquat_list, blin_list, bang_list = [], [], [], []
        last_list, starts, lengths = [], [], []
        offset = 0

        for name in clip_list:
            npz_path = self.cache_dir / f"{name}_{tag}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing LAFAN1 cache file: {npz_path}")
            with np.load(npz_path) as z:
                qp = z["qpos"].astype(np.float32)
                qv = z["qvel"].astype(np.float32)
                bp = z["body_pos"].astype(np.float32)
                bq = z["body_quat"].astype(np.float32)
                bl = z["body_lin_vel"].astype(np.float32)
                ba = z["body_ang_vel"].astype(np.float32)
            n_f = qp.shape[0]
            qpos_list.append(qp)
            qvel_list.append(qv)
            bpos_list.append(bp)
            bquat_list.append(bq)
            blin_list.append(bl)
            bang_list.append(ba)
            starts.append(offset)
            lengths.append(n_f)
            last_list.append(np.full(n_f, offset + n_f - 1, dtype=np.int64))
            offset += n_f

        qpos_wxyz_np = np.concatenate(qpos_list, axis=0)
        qpos_xyzw_np = qpos_wxyz_np.copy()
        qpos_xyzw_np[:, 3:7] = qpos_wxyz_np[:, [4, 5, 6, 3]]
        qvel_np = np.concatenate(qvel_list, axis=0)
        bpos_np = np.concatenate(bpos_list, axis=0)
        bquat_np = np.concatenate(bquat_list, axis=0)
        blin_np = np.concatenate(blin_list, axis=0)
        bang_np = np.concatenate(bang_list, axis=0)
        last_np = np.concatenate(last_list, axis=0)

        q0_use = Q0_NP_F64 if q0_np is None else np.asarray(q0_np, dtype=np.float64)
        goal_feat_np = _compute_goal_features_np(qpos_wxyz_np, qvel_np, q0_use)

        self.names: list[str] = list(clip_list)
        self.n_clips = len(self.names)
        self.n_frames = int(offset)
        self.starts_np = np.asarray(starts, dtype=np.int64)
        self.lengths_np = np.asarray(lengths, dtype=np.int64)
        self.last_np = last_np
        valid_np = np.arange(self.n_frames, dtype=np.int64) < last_np

        dev = self.device
        self.qpos_wxyz = torch.from_numpy(qpos_wxyz_np).to(dev).contiguous()
        self.qpos_xyzw = torch.from_numpy(qpos_xyzw_np).to(dev).contiguous()
        self.qvel = torch.from_numpy(qvel_np).to(dev).contiguous()
        self.body_pos = torch.from_numpy(bpos_np).to(dev).contiguous()
        self.body_quat_wxyz = torch.from_numpy(bquat_np).to(dev).contiguous()
        self.body_lin_vel = torch.from_numpy(blin_np).to(dev).contiguous()
        self.body_ang_vel = torch.from_numpy(bang_np).to(dev).contiguous()
        self.goal_feat = torch.from_numpy(goal_feat_np).to(dev).contiguous()
        self.goal_feat_bf16 = self.goal_feat.to(torch.bfloat16).contiguous()
        # grav_z is column 29 + 29 + 2 = 60 in goal_feat
        self.ref_grav_z = self.goal_feat[:, 29 + 29 + 2].contiguous()
        self.last = torch.from_numpy(last_np).to(dev).contiguous()
        self.last_i32 = self.last.to(torch.int32).contiguous()
        self.starts = torch.from_numpy(self.starts_np).to(dev).contiguous()
        self.lengths = torch.from_numpy(self.lengths_np).to(dev).contiguous()
        self.valid = torch.from_numpy(valid_np).to(dev).contiguous()
        self.future_offsets = torch.arange(FUTURE, dtype=torch.long, device=dev)

    def goal_ref(self, frames: torch.Tensor) -> torch.Tensor:
        """Gather FUTURE=10 reference goal frames clamped at clip end -> [..., 680]."""
        f64 = frames if frames.dtype == torch.long else frames.long()
        idx = torch.minimum(f64.unsqueeze(-1) + self.future_offsets, self.last[f64].unsqueeze(-1))
        return self.goal_feat[idx].reshape(*f64.shape, GOAL_REF_DIM)
