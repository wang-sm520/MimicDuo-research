"""Zero-sync, CUDA-Graph-safe PyTorch engine for G1Cuda Physics + Kinematics + BeyondMimic Task Ops.

Wraps the unified single-TU shared library ``build/libg1cuda_task_sm_<arch>.so`` (static CUDA runtime)
so physics, 32-link kinematics, BeyondMimic/NablaMimic rewards & observations, zero-sync GPU median
gradient clipping, clipped setpoints, and fused post-step / BPTT history updates execute directly on
PyTorch's active CUDA stream with zero host synchronizations and zero allocations inside CUDA graphs.
"""

from __future__ import annotations

import ctypes
import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .build import BUILD_DIR, build_task_library

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NABLA_BAKED = ROOT / "baked" / "g1_supermimic.bin"

G1_NB = 30
G1_NUM_LINKS = 32
G1_NQ = 36
G1_NV = 35
G1_NU = 29
G1_MAX_CONTACTS = 64
G1_TAPE_BYTES = 576
G1_FLAG_NONCONV = 1 << 8
G1_FLAG_FAILED = 1 << 9
G1_FLAG_CON_OVERFLOW = 1 << 10

BM_NUM_BODIES = 14
BM_ANCHOR_K = 7
BM_TORSO_LID = 17
BM_PELVIS_LID = 2
BM_LINK_IDS = (2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31)
BM_PROPRIO_DIM = 93
BM_ANCHOR_DIM = 9
BM_ROOT_ERR_DIM = 4
BM_MBERR_DIM = 239
BM_HIST_LEN = 10
BM_TERM_NAMES = (
    "root_pos",
    "root_ori",
    "body_pos",
    "body_ori",
    "body_lin_vel",
    "body_ang_vel",
    "action_rate",
    "joint_limit",
)

# mjlab knees-bent default joint pose Q0 (matching third_party/NablaMimic/src/nablamimic/env.py)
DEFAULT_G1_Q0 = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,       # left leg (6)
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,       # right leg (6)
        0.0, 0.0, 0.0,                              # waist (3)
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,          # left arm (7)
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,         # right arm (7)
    ],
    dtype=np.float32,
)


class _G1SimConfig(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("substeps", ctypes.c_int32),
        ("max_iterations", ctypes.c_int32),
        ("use_implicit_stiffness", ctypes.c_int32),
        ("warm_start", ctypes.c_int32),
        ("enable_gravity", ctypes.c_int32),
        ("record_tape", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("solver_tol", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("_pad1", ctypes.c_float),
        ("model", ctypes.c_void_p),
        ("stats_counters", ctypes.c_void_p),
        ("kp_scale_buf", ctypes.c_void_p),
        ("kd_scale_buf", ctypes.c_void_p),
        ("mass_add_buf", ctypes.c_void_p),
        ("_dr_pad0", ctypes.c_void_p),
    ]


class _G1AdjConfig(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("substeps", ctypes.c_int32),
        ("clamp_mode", ctypes.c_int32),
        ("use_implicit_stiffness", ctypes.c_int32),
        ("clamp_soft", ctypes.c_float),
        ("grad_decay", ctypes.c_float),
        ("impulse_clip", ctypes.c_float),
        ("dt", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("enable_gravity", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("allow_nonconv", ctypes.c_int32),
        ("model", ctypes.c_void_p),
        ("adj_failed_out", ctypes.c_void_p),
        ("kp_scale_buf", ctypes.c_void_p),
        ("kd_scale_buf", ctypes.c_void_p),
        ("mass_add_buf", ctypes.c_void_p),
        ("_dr_pad0", ctypes.c_void_p),
    ]


assert ctypes.sizeof(_G1SimConfig) == 96
assert ctypes.sizeof(_G1AdjConfig) == 96


class _BMTaskConsts(ctypes.Structure):
    _fields_ = [
        ("q0", ctypes.c_float * 32),
        ("action_scale", ctypes.c_float * 32),
        ("soft_lo", ctypes.c_float * 32),
        ("soft_hi", ctypes.c_float * 32),
        ("ctrl_lo", ctypes.c_float * 32),
        ("ctrl_hi", ctypes.c_float * 32),
    ]


class _BMTaskCfg(ctypes.Structure):
    _fields_ = [
        ("dt", ctypes.c_float),
        ("term_height", ctypes.c_float),
        ("term_tilt", ctypes.c_float),
        ("tp_w", ctypes.c_float),
        ("tp_dz0", ctypes.c_float),
        ("tp_dtilt0", ctypes.c_float),
        ("residual_action", ctypes.c_int32),
        ("action_rate_setpoint", ctypes.c_int32),
        ("w_action_rate", ctypes.c_float),
        ("w_action_acc", ctypes.c_float),
        ("anchor_pelvis", ctypes.c_int32),
        ("sharp_body_frac", ctypes.c_float),
        ("prev2_action", ctypes.c_void_p),
        ("gprev2_action", ctypes.c_void_p),
        ("model", ctypes.c_void_p),
        ("bm", ctypes.c_void_p),
        ("ctrl_delay_prev", ctypes.c_void_p),
        ("ctrl_delay_d", ctypes.c_void_p),
    ]


assert ctypes.sizeof(_BMTaskCfg) == 96


class _StepPackMuxArgs(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("obs_hist", ctypes.c_int32),
        ("goal_steps", ctypes.c_int32),
        ("aobs_dim", ctypes.c_int32),
        ("cobs_dim", ctypes.c_int32),
        ("anc_a_dim", ctypes.c_int32),
        ("deployable", ctypes.c_int32),
        ("use_mberr", ctypes.c_int32),
        ("obs_noise", ctypes.c_int32),
        ("step_salt", ctypes.c_uint32),
        ("rng_counter", ctypes.c_void_p),
        ("prop_noise_lim", ctypes.c_void_p),
        ("anc_noise_lim", ctypes.c_void_p),
        ("q_post", ctypes.c_void_p),
        ("v_post", ctypes.c_void_p),
        ("ws_post", ctypes.c_void_p),
        ("a_nm", ctypes.c_void_p),
        ("rew_raw", ctypes.c_void_p),
        ("term_f", ctypes.c_void_p),
        ("prop_post", ctypes.c_void_p),
        ("anc_post", ctypes.c_void_p),
        ("rerr_post", ctypes.c_void_p),
        ("mberr_post", ctypes.c_void_p),
        ("frame_post", ctypes.c_void_p),
        ("ep_k", ctypes.c_void_p),
        ("max_ep_per_env", ctypes.c_void_p),
        ("ref_last", ctypes.c_void_p),
        ("goal_feat", ctypes.c_void_p),
        ("fric_k", ctypes.c_void_p),
        ("enc_k", ctypes.c_void_p),
        ("com_k", ctypes.c_void_p),
        ("hist_k", ctypes.c_void_p),
        ("rst_q", ctypes.c_void_p),
        ("rst_v", ctypes.c_void_p),
        ("rst_pa", ctypes.c_void_p),
        ("rst_frame", ctypes.c_void_p),
        ("rst_ep", ctypes.c_void_p),
        ("rst_fresh", ctypes.c_void_p),
        ("rst_fric", ctypes.c_void_p),
        ("rst_enc", ctypes.c_void_p),
        ("rst_com", ctypes.c_void_p),
        ("rst_prop_noisy", ctypes.c_void_p),
        ("rst_anc_noisy", ctypes.c_void_p),
        ("rst_hist", ctypes.c_void_p),
        ("rst_aobs", ctypes.c_void_p),
        ("rst_cobs", ctypes.c_void_p),
        ("out_rew", ctypes.c_void_p),
        ("out_rew_pure", ctypes.c_void_p),
        ("out_term", ctypes.c_void_p),
        ("out_done", ctypes.c_void_p),
        ("out_trunc", ctypes.c_void_p),
        ("out_bad", ctypes.c_void_p),
        ("out_cobs_post", ctypes.c_void_p),
        ("out_aobs_post", ctypes.c_void_p),
        ("out_prop_noisy_post", ctypes.c_void_p),
        ("out_anc_noisy_post", ctypes.c_void_p),
        ("next_q", ctypes.c_void_p),
        ("next_v", ctypes.c_void_p),
        ("next_ws", ctypes.c_void_p),
        ("next_pa", ctypes.c_void_p),
        ("next_frame", ctypes.c_void_p),
        ("next_ep", ctypes.c_void_p),
        ("next_fresh", ctypes.c_void_p),
        ("next_fric", ctypes.c_void_p),
        ("next_enc", ctypes.c_void_p),
        ("next_com", ctypes.c_void_p),
        ("next_prop_noisy", ctypes.c_void_p),
        ("next_anc_noisy", ctypes.c_void_p),
        ("next_hist", ctypes.c_void_p),
        ("next_aobs", ctypes.c_void_p),
        ("next_cobs", ctypes.c_void_p),
        ("bones_ref", ctypes.c_void_p),
        ("bones_is_fp16", ctypes.c_int32),
        ("obs_noise_start_env", ctypes.c_int32),
        # K2.4 additive optional fields (default 0/nullptr -> 100% backward compatible!)
        ("goal_offsets_i32", ctypes.c_void_p),
        ("ref_q_post", ctypes.c_void_p),
        ("out_risk", ctypes.c_void_p),
        ("risk_z_dead", ctypes.c_float),
        ("risk_inv_z_span", ctypes.c_float),
        ("risk_g_dead", ctypes.c_float),
        ("risk_inv_g_span", ctypes.c_float),
        ("bm", ctypes.c_void_p),
    ]


class _ExamStepArgs(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("obs_hist", ctypes.c_int32),
        ("aobs_dim", ctypes.c_int32),
        ("goal_dim", ctypes.c_int32),
        ("anc_stride", ctypes.c_int32),
        ("aobs_is_bf16", ctypes.c_int32),
        ("eval_body", ctypes.c_int32),
        ("inv_z_term", ctypes.c_float),
        ("inv_g_term", ctypes.c_float),
        ("inv_body_term", ctypes.c_float),
        ("q_n", ctypes.c_void_p),
        ("v_n", ctypes.c_void_p),
        ("ws_n", ctypes.c_void_p),
        ("a_nm", ctypes.c_void_p),
        ("xpos_32", ctypes.c_void_p),
        ("prop_n", ctypes.c_void_p),
        ("anc_n", ctypes.c_void_p),
        ("goal_n", ctypes.c_void_p),
        ("ref_qpos", ctypes.c_void_p),
        ("ref_bpos_14", ctypes.c_void_p),
        ("bm_link_ids", ctypes.c_void_p),
        ("f_next", ctypes.c_void_p),
        ("end_cur", ctypes.c_void_p),
        ("bin_idx", ctypes.c_void_p),
        ("q_cur", ctypes.c_void_p),
        ("v_cur", ctypes.c_void_p),
        ("ws_cur", ctypes.c_void_p),
        ("pa_cur", ctypes.c_void_p),
        ("f_cur", ctypes.c_void_p),
        ("aobs_buf", ctypes.c_void_p),
        ("speak", ctypes.c_void_p),
        ("sdanger", ctypes.c_void_p),
        ("sbody", ctypes.c_void_p),
        ("spf", ctypes.c_void_p),
        ("sff", ctypes.c_void_p),
        ("done", ctypes.c_void_p),
        ("active", ctypes.c_void_p),
        ("bin_peak", ctypes.c_void_p),
        ("out_body_err", ctypes.c_void_p),
    ]


class _BwdCtrlRmsArgs(ctypes.Structure):
    _fields_ = [
        ("num_worlds", ctypes.c_int32),
        ("residual_action", ctypes.c_int32),
        ("has_gpa_next", ctypes.c_int32),
        ("is_last_step", ctypes.c_int32),
        ("do_sob_out", ctypes.c_int32),
        ("do_phys_out", ctypes.c_int32),
        ("write_clip_stats", ctypes.c_int32),
        ("action_range", ctypes.c_float),
        ("kappa", ctypes.c_float),
        ("gamma", ctypes.c_float),
        ("a_nm", ctypes.c_void_p),
        ("frame_post", ctypes.c_void_p),
        ("ref_qpos_table", ctypes.c_void_p),
        ("gctrl", ctypes.c_void_p),
        ("ga_bm", ctypes.c_void_p),
        ("gpa_next", ctypes.c_void_p),
        ("term_k", ctypes.c_void_p),
        ("done_k", ctypes.c_void_p),
        ("trunc_k", ctypes.c_void_p),
        ("bad_k", ctypes.c_void_p),
        ("alpha_ptr", ctypes.c_void_p),
        ("ok_phys", ctypes.c_void_p),
        ("ok_suffix", ctypes.c_void_p),
        ("ga_out", ctypes.c_void_p),
        ("ga_phys_out", ctypes.c_void_p),
        ("sob_ga_out", ctypes.c_void_p),
        ("sob_valid_out", ctypes.c_void_p),
        ("d_logp_out", ctypes.c_void_p),
        ("phys_w_sum", ctypes.c_void_p),
        ("clip_stats", ctypes.c_void_p),
        ("row_sq", ctypes.c_void_p),
        ("row_fin_all", ctypes.c_void_p),
        ("row_fin_phys", ctypes.c_void_p),
        ("accum", ctypes.c_void_p),
        ("bm", ctypes.c_void_p),
        ("adj_failed", ctypes.c_void_p),
    ]


# Partial layout prefix of G1CudaModel to extract act_kp, act_fmax, lim_lo, lim_hi without MuJoCo XML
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
        ("body_idx", ctypes.c_int32), ("priority", ctypes.c_int32),
        ("friction", ctypes.c_float), ("_pad0", ctypes.c_int32),
    ]


class _G1CudaModelHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32), ("version", ctypes.c_uint32),
        ("num_bodies", ctypes.c_int32), ("num_layers", ctypes.c_int32),
        ("torso_body_idx", ctypes.c_int32), ("floor_priority", ctypes.c_int32),
        ("dt", ctypes.c_float), ("floor_friction", ctypes.c_float),
        ("gravity_x", ctypes.c_float), ("gravity_y", ctypes.c_float),
        ("gravity_z", ctypes.c_float), ("solver_tol", ctypes.c_float),
        ("max_iterations", ctypes.c_int32), ("num_pts", ctypes.c_int32),
        ("_pad0", ctypes.c_int32), ("_pad1", ctypes.c_int32),
        ("contact_fm", _G1ForceModel), ("limit_fm", _G1ForceModel),
        ("parent", ctypes.c_int32 * 32), ("axis_id", ctypes.c_int32 * 32),
        ("child_start", ctypes.c_int32 * 32), ("child_count", ctypes.c_int32 * 32),
        ("children", ctypes.c_int32 * 32), ("layer_offsets", ctypes.c_int32 * 16),
        ("layer_bodies", ctypes.c_int32 * 32),
        ("p2j_pos", _G1Float4 * 32), ("p2j_quat", _G1Float4 * 32),
        ("mass", ctypes.c_float * 32), ("com_local", _G1Float4 * 32),
        ("diag_inertia", _G1Float4 * 32), ("iquat", _G1Float4 * 32),
        ("body_invweight0", ctypes.c_float * 32), ("dof_invweight0", ctypes.c_float * 36),
        ("dof_armature", ctypes.c_float * 36), ("dof_body", ctypes.c_int32 * 36),
        ("body_anc_nnz", ctypes.c_int32 * 32), ("body_anc_dofs", ctypes.c_uint8 * (32 * 16)),
        ("row_off", ctypes.c_uint16 * 36), ("dof_depth_pos", ctypes.c_uint8 * 36),
        ("desc_start", ctypes.c_uint16 * 36), ("desc_count", ctypes.c_uint8 * 36),
        ("desc_dofs", ctypes.c_uint8 * 308), ("nz_ij", ctypes.c_uint16 * 344),
        ("sym_pair_ij", ctypes.c_uint16 * 138),
        ("act_kp", ctypes.c_float * 32), ("act_kv", ctypes.c_float * 32),
        ("act_fmin", ctypes.c_float * 32), ("act_fmax", ctypes.c_float * 32),
        ("lim_lo", ctypes.c_float * 32), ("lim_hi", ctypes.c_float * 32),
        ("init_qpos", ctypes.c_float * 36), ("init_ctrl", ctypes.c_float * 32),
        ("pts", _G1ContactPoint * 72),
    ]


_TASK_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0) if t is None else ctypes.c_void_p(t.data_ptr())


def _resolve_task_so(device: torch.device, so_path: str | Path | None = None) -> Path:
    if so_path is not None:
        return Path(so_path).resolve()
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    arch = f"sm_{major}{minor}"
    cand = BUILD_DIR / f"libg1cuda_task_{arch}.so"
    if cand.exists():
        return cand.resolve()
    return build_task_library(arch=arch, force=False, verbose=False).resolve()


def _load_task_lib(so_path: Path) -> ctypes.CDLL:
    key = str(so_path.resolve())
    if key in _TASK_LIB_CACHE:
        return _TASK_LIB_CACHE[key]

    lib = ctypes.CDLL(key)
    vp, i32, u32, u64, f32, sz = (
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_size_t,
    )

    lib.g1_engine_create.argtypes = [vp, ctypes.POINTER(_BMTaskConsts), i32]
    lib.g1_engine_create.restype = vp
    lib.g1_engine_destroy.argtypes = [vp]
    lib.g1_engine_destroy.restype = None
    lib.g1_engine_model_ptr.argtypes = [vp]
    lib.g1_engine_model_ptr.restype = vp
    lib.g1_engine_bm_ptr.argtypes = [vp]
    lib.g1_engine_bm_ptr.restype = vp
    lib.g1_engine_model_hash.argtypes = [vp]
    lib.g1_engine_model_hash.restype = u64

    lib.g1_fwd_smem_bytes.argtypes = []
    lib.g1_fwd_smem_bytes.restype = sz
    lib.g1_adj_smem_bytes.argtypes = []
    lib.g1_adj_smem_bytes.restype = sz
    lib.g1_tape_bytes_per_substep.argtypes = []
    lib.g1_tape_bytes_per_substep.restype = sz
    lib.g1_median_clip_scratch_bytes.argtypes = [i32]
    lib.g1_median_clip_scratch_bytes.restype = sz

    lib.g1_launch_kin_fwd.argtypes = [vp, i32, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_kin_fwd.restype = i32
    lib.g1_launch_kin_vjp.argtypes = [vp, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_kin_vjp.restype = i32

    lib.g1_launch_step_kin_fwd.argtypes = [
        ctypes.POINTER(_G1SimConfig),
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, i32, vp, vp, i32,
        vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_step_kin_fwd.restype = i32

    lib.g1_launch_step_kin_bwd.argtypes = [
        ctypes.POINTER(_G1AdjConfig),
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        i32, vp, vp, vp, vp, vp, vp, i32,
        vp,
    ]
    lib.g1_launch_step_kin_bwd.restype = i32

    lib.g1_launch_bm_obs_rew_fwd.argtypes = [
        ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_bm_obs_rew_fwd.restype = i32

    lib.g1_launch_bm_obs_rew_vjp.argtypes = [
        ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_bm_obs_rew_vjp.restype = i32

    lib.g1_launch_median_clip_rows.argtypes = [i32, i32, f32, i32, vp, vp, vp, i32, vp]
    lib.g1_launch_median_clip_rows.restype = i32

    lib.g1_launch_ctrl_of_fwd.argtypes = [vp, i32, i32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_ctrl_of_fwd.restype = i32
    lib.g1_launch_ctrl_of_vjp.argtypes = [vp, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_ctrl_of_vjp.restype = i32

    lib.g1_launch_post_step_reset.argtypes = [
        i32, i32, i32, u32, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_post_step_reset.restype = i32

    lib.g1_launch_hist_update_fwd.argtypes = [i32, i32, u32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_hist_update_fwd.restype = i32
    lib.g1_launch_hist_update_vjp.argtypes = [i32, vp, vp, vp, vp, vp]
    lib.g1_launch_hist_update_vjp.restype = i32

    # --- Indexed BM task + fast fused NablaMimic ops ---
    lib.g1_launch_bm_obs_rew_indexed_fwd.argtypes = [
        ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_bm_obs_rew_indexed_fwd.restype = i32

    lib.g1_launch_bm_obs_rew_indexed_vjp.argtypes = [
        ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_bm_obs_rew_indexed_vjp.restype = i32

    lib.g1_launch_ctrl_of_indexed_fwd.argtypes = [vp, i32, i32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_ctrl_of_indexed_fwd.restype = i32
    lib.g1_launch_ctrl_of_indexed_vjp.argtypes = [vp, i32, i32, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_ctrl_of_indexed_vjp.restype = i32

    lib.g1_launch_gather_goal_ref_bf16.argtypes = [i32, i32, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_gather_goal_ref_bf16.restype = i32

    lib.g1_launch_pods_gather_batch_bf16.argtypes = [
        i32, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_pods_gather_batch_bf16.restype = i32

    lib.g1_launch_pack_dec_in_bf16_fwd.argtypes = [i32, i32, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_pack_dec_in_bf16_fwd.restype = i32
    lib.g1_launch_pack_dec_in_bf16_vjp.argtypes = [i32, i32, vp, vp, vp, vp]
    lib.g1_launch_pack_dec_in_bf16_vjp.restype = i32

    lib.g1_launch_pack_cobs_norm_bf16_fwd.argtypes = [
        i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_pack_cobs_norm_bf16_fwd.restype = i32
    lib.g1_launch_pack_cobs_norm_bf16_vjp.argtypes = [i32, i32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_pack_cobs_norm_bf16_vjp.restype = i32

    lib.g1_launch_rollout_step_select_fwd.argtypes = [
        i32, i32, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_rollout_step_select_fwd.restype = i32
    lib.g1_launch_rollout_step_select_vjp.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_rollout_step_select_vjp.restype = i32

    lib.g1_launch_hist_update_extnoise_fwd.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_hist_update_extnoise_fwd.restype = i32
    lib.g1_launch_hist_update_extnoise_vjp.argtypes = [i32, vp, vp, vp, vp, vp]
    lib.g1_launch_hist_update_extnoise_vjp.restype = i32

    lib.g1_launch_rollout_objective_fwd.argtypes = [
        i32, i32, f32, i32, f32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_rollout_objective_fwd.restype = i32
    lib.g1_launch_rollout_objective_vjp.argtypes = [i32, f32, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_rollout_objective_vjp.restype = i32

    lib.g1_launch_td_lambda_scan.argtypes = [i32, i32, f32, f32, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_td_lambda_scan.restype = i32

    lib.g1_launch_build_critic_xnorm_bf16.argtypes = [
        i32, i32, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_build_critic_xnorm_bf16.restype = i32

    lib.g1_launch_update_cnorm_from_post.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_update_cnorm_from_post.restype = i32

    lib.g1_launch_pods_prep_and_targets.argtypes = [
        i32, f32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_pods_prep_and_targets.restype = i32

    lib.g1_launch_flat_adam_step.argtypes = [
        i32, i32, f32, f32, f32, f32, f32, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_flat_adam_step.restype = i32

    lib.g1_launch_flat_ema_lerp.argtypes = [i32, vp, vp, vp, vp]
    lib.g1_launch_flat_ema_lerp.restype = i32

    # --- V2 Roofline Kernels ---
    lib.g1_launch_pack_dec_in_from_bf16_fwd.argtypes = [i32, i32, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_pack_dec_in_from_bf16_fwd.restype = i32
    lib.g1_launch_pack_dec_in_from_bf16_vjp.argtypes = [i32, i32, i32, vp, vp, vp, vp]
    lib.g1_launch_pack_dec_in_from_bf16_vjp.restype = i32

    lib.g1_launch_hist_update_bf16_fwd.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_hist_update_bf16_fwd.restype = i32
    lib.g1_launch_hist_update_bf16_vjp.argtypes = [i32, vp, vp, vp, vp, vp]
    lib.g1_launch_hist_update_bf16_vjp.restype = i32

    lib.g1_launch_action_to_ctrl_fwd.argtypes = [
        vp, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_action_to_ctrl_fwd.restype = i32
    lib.g1_launch_action_to_ctrl_vjp.argtypes = [
        vp, i32, i32, f32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp
    ]
    lib.g1_launch_action_to_ctrl_vjp.restype = i32

    lib.g1_launch_pack_cobs_norm_bf16_vjp112.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_pack_cobs_norm_bf16_vjp112.restype = i32

    lib.g1_launch_pods_mse_grad.argtypes = [i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.g1_launch_pods_mse_grad.restype = i32

    # --- V3 Fused Step+Kin+BM + Vectorized FlatAdam + ScatterDB ---
    lib.g1_launch_step_kin_bm_indexed_fwd.argtypes = [
        ctypes.POINTER(_G1SimConfig), ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        i32, vp, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_step_kin_bm_indexed_fwd.restype = i32
    lib.g1_launch_step_kin_bm_indexed_bwd.argtypes = [
        ctypes.POINTER(_G1AdjConfig), ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        i32, vp,
    ]
    lib.g1_launch_step_kin_bm_indexed_bwd.restype = i32

    lib.g1_launch_flat_adam_step_ex.argtypes = [
        i32, i32, i32, f32, f32, f32, f32, f32,
        vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_flat_adam_step_ex.restype = i32

    lib.g1_launch_scatter_db_f32_to_bf16_and_zero.argtypes = [i32, vp, vp, vp, vp]
    lib.g1_launch_scatter_db_f32_to_bf16_and_zero.restype = i32

    # --- V4 Fused Step+Kin+BM + 239D Multi-Body Tracking Error ---
    lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd.argtypes = [
        ctypes.POINTER(_BMTaskCfg), i32, i32,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd.restype = i32

    lib.g1_launch_step_kin_bm_indexed_v4_fwd.argtypes = [
        ctypes.POINTER(_G1SimConfig), ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        i32, vp, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_step_kin_bm_indexed_v4_fwd.restype = i32

    lib.g1_launch_step_kin_bm_indexed_v4_bwd.argtypes = [
        ctypes.POINTER(_G1AdjConfig), ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        i32, vp,
    ]
    lib.g1_launch_step_kin_bm_indexed_v4_bwd.restype = i32

    lib.g1_launch_step_kin_bm_indexed_v4_bwd_ex.argtypes = [
        ctypes.POINTER(_G1AdjConfig), ctypes.POINTER(_BMTaskCfg), i32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vp, i32, vp,
    ]
    lib.g1_launch_step_kin_bm_indexed_v4_bwd_ex.restype = i32

    # --- V5 Deep Step-Level Fused Kernels (SymSAPO & GSAC V6 Roofline) ---
    lib.g1_launch_act_to_ctrl_indexed_fwd.argtypes = [
        vp, i32, i32, f32, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_act_to_ctrl_indexed_fwd.restype = i32

    lib.g1_launch_step_kin_bm_indexed_v5_fwd.argtypes = [
        ctypes.POINTER(_G1SimConfig), ctypes.POINTER(_BMTaskCfg), i32, i32, f32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        i32, vp, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_step_kin_bm_indexed_v5_fwd.restype = i32

    lib.g1_launch_pack_post_and_mux_v5.argtypes = [ctypes.POINTER(_StepPackMuxArgs), vp]
    lib.g1_launch_pack_post_and_mux_v5.restype = i32

    lib.g1_launch_bwd_ctrl_rms_v5.argtypes = [ctypes.POINTER(_BwdCtrlRmsArgs), vp]
    lib.g1_launch_bwd_ctrl_rms_v5.restype = i32

    lib.g1_launch_bwd_prop_cotangents_v5.argtypes = [
        i32, i32, i32, i32, i32, f32,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_bwd_prop_cotangents_v5.restype = i32

    # --- Rollout Objective with --clip-end-boot pre ---
    lib.g1_launch_rollout_objective_pre_fwd.argtypes = [
        i32, i32, f32, i32, f32, i32,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_rollout_objective_pre_fwd.restype = i32

    # --- Low-VRAM fp16/fp32 BONES-SEED On-the-Fly FK & Goal-Feature Kernels ---
    lib.g1_launch_bones_materialize_ref.argtypes = [
        vp, vp, i32, i32, i32, i32, i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp,
    ]
    lib.g1_launch_bones_materialize_ref.restype = i32

    lib.g1_launch_bones_ctrl_of_indexed_fwd.argtypes = [
        vp, i32, i32, i32, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_ctrl_of_indexed_fwd.restype = i32

    lib.g1_launch_bones_ctrl_of_indexed_vjp.argtypes = [
        vp, i32, i32, i32, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_ctrl_of_indexed_vjp.restype = i32

    lib.g1_launch_bones_action_to_ctrl_fwd.argtypes = [
        vp, i32, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_action_to_ctrl_fwd.restype = i32

    lib.g1_launch_bones_action_to_ctrl_vjp.argtypes = [
        vp, i32, i32, i32, f32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_action_to_ctrl_vjp.restype = i32

    lib.g1_launch_bones_gather_goal_ref_bf16.argtypes = [
        vp, i32, i32, i32, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_gather_goal_ref_bf16.restype = i32

    lib.g1_launch_bones_pods_gather_batch_bf16.argtypes = [
        vp, i32, i32, i32, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_pods_gather_batch_bf16.restype = i32

    lib.g1_launch_bones_pack_cobs_norm_bf16_fwd.argtypes = [
        vp, i32, i32, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_pack_cobs_norm_bf16_fwd.restype = i32

    lib.g1_launch_bones_build_critic_xnorm_bf16.argtypes = [
        vp, i32, i32, i32, i32, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_build_critic_xnorm_bf16.restype = i32

    lib.g1_launch_bones_update_cnorm_from_post.argtypes = [
        vp, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_update_cnorm_from_post.restype = i32

    lib.g1_launch_bones_step_kin_bm_v5_fwd.argtypes = [
        ctypes.POINTER(_G1SimConfig), ctypes.POINTER(_BMTaskCfg), i32, i32, f32, i32,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        i32, vp, i32,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.g1_launch_bones_step_kin_bm_v5_fwd.restype = i32

    # --- K2.6 Fused Exam Step Bookkeeping (1-launch, zero .nonzero() syncs, CUDA-Graph safe) ---
    if hasattr(lib, "g1_launch_exam_step_bookkeeping"):
        lib.g1_launch_exam_step_bookkeeping.argtypes = [ctypes.POINTER(_ExamStepArgs), vp]
        lib.g1_launch_exam_step_bookkeeping.restype = i32

    _TASK_LIB_CACHE[key] = lib
    return lib


def get_task_lib(device: torch.device | str = "cuda:0", so_path: str | Path | None = None) -> ctypes.CDLL:
    """Resolve and load libg1cuda_task_<arch>.so for standalone CUDA kernel callers."""
    dev = torch.device(device)
    return _load_task_lib(_resolve_task_so(dev, so_path))


def exam_step_update_cuda(
    *,
    q_n: torch.Tensor,
    v_n: torch.Tensor,
    a_nm: torch.Tensor,
    prop_n: torch.Tensor,
    anc_n: torch.Tensor,
    ref_qpos: torch.Tensor,
    f_next: torch.Tensor,
    end_cur: torch.Tensor,
    q_cur: torch.Tensor,
    v_cur: torch.Tensor,
    pa_cur: torch.Tensor,
    f_cur: torch.Tensor,
    aobs_buf: torch.Tensor,
    speak: torch.Tensor,
    done: torch.Tensor,
    obs_hist: int,
    ws_n: torch.Tensor | None = None,
    ws_cur: torch.Tensor | None = None,
    xpos_32: torch.Tensor | None = None,
    ref_bpos_14: torch.Tensor | None = None,
    bm_link_ids: torch.Tensor | None = None,
    goal_n: torch.Tensor | None = None,
    bin_idx: torch.Tensor | None = None,
    sdanger: torch.Tensor | None = None,
    sbody: torch.Tensor | None = None,
    spf: torch.Tensor | None = None,
    sff: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
    bin_peak: torch.Tensor | None = None,
    out_body_err: torch.Tensor | None = None,
    eval_body: bool = True,
    z_term: float = 0.25,
    g_term: float = 0.80,
    body_term: float = 0.25,
) -> None:
    """Fused 1-launch CUDA exam step bookkeeping (anchored 14-body RMS, peak/danger/fail_frame,
    bin_peak atomicMax, termination/done, NaN state sanitize, in-place hist shift & aobs_buf pack).
    Zero PyTorch glue ops, zero .nonzero() syncs, 100% CUDA-Graph safe!"""
    W = int(q_n.shape[0])
    if W <= 0:
        return
    dev = q_n.device
    lib = get_task_lib(dev)
    aobs_is_bf16 = 1 if aobs_buf.dtype == torch.bfloat16 else 0
    if not aobs_is_bf16 and aobs_buf.dtype != torch.float32:
        raise TypeError(f"aobs_buf must be bfloat16 or float32, got {aobs_buf.dtype}")
    goal_dim = int(goal_n.shape[1]) if goal_n is not None else 0
    anc_stride = int(anc_n.shape[1])
    done_u8 = done.view(torch.uint8)
    act_u8 = active.view(torch.uint8) if active is not None else None
    args = _ExamStepArgs(
        num_worlds=W,
        obs_hist=int(obs_hist),
        aobs_dim=int(aobs_buf.shape[1]),
        goal_dim=goal_dim,
        anc_stride=anc_stride,
        aobs_is_bf16=aobs_is_bf16,
        eval_body=1 if (eval_body and xpos_32 is not None and ref_bpos_14 is not None and bm_link_ids is not None) else 0,
        inv_z_term=1.0 / float(z_term),
        inv_g_term=1.0 / float(g_term),
        inv_body_term=1.0 / float(body_term),
        q_n=_ptr(q_n),
        v_n=_ptr(v_n),
        ws_n=_ptr(ws_n),
        a_nm=_ptr(a_nm),
        xpos_32=_ptr(xpos_32),
        prop_n=_ptr(prop_n),
        anc_n=_ptr(anc_n),
        goal_n=_ptr(goal_n),
        ref_qpos=_ptr(ref_qpos),
        ref_bpos_14=_ptr(ref_bpos_14),
        bm_link_ids=_ptr(bm_link_ids),
        f_next=_ptr(f_next),
        end_cur=_ptr(end_cur),
        bin_idx=_ptr(bin_idx),
        q_cur=_ptr(q_cur),
        v_cur=_ptr(v_cur),
        ws_cur=_ptr(ws_cur),
        pa_cur=_ptr(pa_cur),
        f_cur=_ptr(f_cur),
        aobs_buf=_ptr(aobs_buf),
        speak=_ptr(speak),
        sdanger=_ptr(sdanger),
        sbody=_ptr(sbody),
        spf=_ptr(spf),
        sff=_ptr(sff),
        done=_ptr(done_u8),
        active=_ptr(act_u8),
        bin_peak=_ptr(bin_peak),
        out_body_err=_ptr(out_body_err),
    )
    st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.g1_launch_exam_step_bookkeeping(ctypes.byref(args), st)
    if rc != 0:
        raise RuntimeError(f"g1_launch_exam_step_bookkeeping failed (CUDA error {rc})")


def _extract_robot_vectors_from_baked(raw: bytes) -> dict[str, np.ndarray]:
    if len(raw) < ctypes.sizeof(_G1CudaModelHeader):
        raise ValueError(f"Baked model binary too small: {len(raw)} < {ctypes.sizeof(_G1CudaModelHeader)}")
    hdr = _G1CudaModelHeader.from_buffer_copy(raw[: ctypes.sizeof(_G1CudaModelHeader)])
    kp = np.array(hdr.act_kp[:G1_NU], dtype=np.float32)
    fmax = np.array(hdr.act_fmax[:G1_NU], dtype=np.float32)
    lim_lo = np.array(hdr.lim_lo[:G1_NU], dtype=np.float32)
    lim_hi = np.array(hdr.lim_hi[:G1_NU], dtype=np.float32)
    action_scale = (0.25 * fmax / kp).astype(np.float32)
    mid = 0.5 * (lim_lo + lim_hi)
    half = 0.5 * (lim_hi - lim_lo) * 0.9
    soft_lo = (mid - half).astype(np.float32)
    soft_hi = (mid + half).astype(np.float32)
    ext = fmax / kp
    ctrl_lo = (lim_lo - ext).astype(np.float32)
    ctrl_hi = (lim_hi + ext).astype(np.float32)
    return dict(
        q0=DEFAULT_G1_Q0.copy(),
        action_scale=action_scale,
        soft_lo=soft_lo,
        soft_hi=soft_hi,
        ctrl_lo=ctrl_lo,
        ctrl_hi=ctrl_hi,
    )


def _as_u8_mask(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
        return None
    if x.dtype == torch.uint8 or x.dtype == torch.bool:
        return x.contiguous()
    return (x != 0).to(torch.uint8).contiguous()


class _EngineBoundLib:
    """Zero-global per-instance C-ABI wrapper bound to a G1TaskEngine's device handles.

    Automatically injects per-instance `d_model`, `d_bm`, `adj_failed`, and `use_link_origin_vel`
    for legacy positional callers (e.g. `gsac/*`, `scripts/*`) while transparently passing through
    full explicit-arity calls. Zero allocations, 100% CUDA-Graph safe!
    """

    _PREPEND_MODEL = frozenset({"g1_launch_kin_fwd", "g1_launch_kin_vjp"})
    _PREPEND_BM = frozenset(
        {
            "g1_launch_ctrl_of_fwd",
            "g1_launch_ctrl_of_vjp",
            "g1_launch_ctrl_of_indexed_fwd",
            "g1_launch_ctrl_of_indexed_vjp",
            "g1_launch_action_to_ctrl_fwd",
            "g1_launch_action_to_ctrl_vjp",
            "g1_launch_act_to_ctrl_indexed_fwd",
            "g1_launch_bones_ctrl_of_indexed_fwd",
            "g1_launch_bones_ctrl_of_indexed_vjp",
            "g1_launch_bones_action_to_ctrl_fwd",
            "g1_launch_bones_action_to_ctrl_vjp",
            "g1_launch_bones_gather_goal_ref_bf16",
            "g1_launch_bones_pods_gather_batch_bf16",
            "g1_launch_bones_pack_cobs_norm_bf16_fwd",
            "g1_launch_bones_build_critic_xnorm_bf16",
            "g1_launch_bones_update_cnorm_from_post",
        }
    )
    _SIM_CFG_0 = frozenset({"g1_launch_step_kin_fwd"})
    _ADJ_CFG_0 = frozenset({"g1_launch_step_kin_bwd"})
    _TASK_CFG_0 = frozenset(
        {
            "g1_launch_bm_obs_rew_fwd",
            "g1_launch_bm_obs_rew_vjp",
            "g1_launch_bm_obs_rew_indexed_fwd",
            "g1_launch_bm_obs_rew_indexed_vjp",
            "g1_launch_kin_bm_obs_rew_indexed_v4_fwd",
        }
    )
    _SIM_TASK_01 = frozenset(
        {
            "g1_launch_step_kin_bm_indexed_fwd",
            "g1_launch_step_kin_bm_indexed_v4_fwd",
            "g1_launch_step_kin_bm_indexed_v5_fwd",
            "g1_launch_bones_step_kin_bm_v5_fwd",
        }
    )
    _ADJ_TASK_01 = frozenset(
        {
            "g1_launch_step_kin_bm_indexed_bwd",
            "g1_launch_step_kin_bm_indexed_v4_bwd",
            "g1_launch_step_kin_bm_indexed_v4_bwd_ex",
        }
    )

    def __init__(self, raw_lib: ctypes.CDLL, engine: "G1TaskEngine"):
        self._raw = raw_lib
        self._engine = engine
        self._cache: dict[str, Any] = {}

    @staticmethod
    def _deref(arg: Any) -> Any:
        return arg._obj if hasattr(arg, "_obj") else arg

    def _fill_sim_cfg(self, arg: Any) -> None:
        obj = self._deref(arg)
        if not obj.model:
            obj.model = ctypes.c_void_p(self._engine._d_model_ptr)
        if not obj.stats_counters and self._engine._stats_counters is not None:
            obj.stats_counters = _ptr(self._engine._stats_counters)

    def _fill_adj_cfg(self, arg: Any) -> None:
        obj = self._deref(arg)
        if not obj.model:
            obj.model = ctypes.c_void_p(self._engine._d_model_ptr)
        if not obj.adj_failed_out:
            obj.adj_failed_out = ctypes.c_void_p(self._engine._get_adj_failed_ptr(int(obj.num_worlds)))

    def _fill_task_cfg(self, arg: Any) -> None:
        obj = self._deref(arg)
        if not obj.model:
            obj.model = ctypes.c_void_p(self._engine._d_model_ptr)
        if not obj.bm:
            obj.bm = ctypes.c_void_p(self._engine._d_bm_ptr)

    def __getattr__(self, name: str) -> Any:
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        fn = getattr(self._raw, name)
        eng = self._engine

        if name == "g1_launch_pack_post_and_mux_v5":
            def _wrap_pack(pargs_ref, st):
                obj = self._deref(pargs_ref)
                if not obj.bm:
                    obj.bm = ctypes.c_void_p(eng._d_bm_ptr)
                return fn(pargs_ref, st)
            wrapped = _wrap_pack
        elif name == "g1_launch_bwd_ctrl_rms_v5":
            def _wrap_bwd_rms(bargs_ref, st):
                obj = self._deref(bargs_ref)
                if not obj.bm:
                    obj.bm = ctypes.c_void_p(eng._d_bm_ptr)
                if not obj.adj_failed:
                    obj.adj_failed = ctypes.c_void_p(eng._get_adj_failed_ptr(int(obj.num_worlds)))
                return fn(bargs_ref, st)
            wrapped = _wrap_bwd_rms
        elif name == "g1_launch_bones_materialize_ref":
            def _wrap_mat(*args):
                n = len(args)
                if n == 18:
                    return fn(
                        ctypes.c_void_p(eng._d_model_ptr),
                        ctypes.c_void_p(eng._d_bm_ptr),
                        args[0], args[1], args[2], args[3],
                        int(eng.anchor_pelvis),
                        *args[4:],
                    )
                if n == 19:
                    return fn(
                        ctypes.c_void_p(eng._d_model_ptr),
                        ctypes.c_void_p(eng._d_bm_ptr),
                        *args,
                    )
                return fn(*args)
            wrapped = _wrap_mat
        elif name in self._PREPEND_MODEL:
            full_arity = len(fn.argtypes)
            def _wrap_model(*args):
                if len(args) == full_arity - 1:
                    return fn(ctypes.c_void_p(eng._d_model_ptr), *args)
                return fn(*args)
            wrapped = _wrap_model
        elif name in self._PREPEND_BM:
            full_arity = len(fn.argtypes)
            def _wrap_bm(*args):
                if len(args) == full_arity - 1:
                    return fn(ctypes.c_void_p(eng._d_bm_ptr), *args)
                return fn(*args)
            wrapped = _wrap_bm
        elif name in self._SIM_CFG_0:
            def _wrap_s0(*args):
                self._fill_sim_cfg(args[0])
                return fn(*args)
            wrapped = _wrap_s0
        elif name in self._ADJ_CFG_0:
            def _wrap_a0(*args):
                self._fill_adj_cfg(args[0])
                return fn(*args)
            wrapped = _wrap_a0
        elif name in self._TASK_CFG_0:
            def _wrap_t0(*args):
                self._fill_task_cfg(args[0])
                return fn(*args)
            wrapped = _wrap_t0
        elif name in self._SIM_TASK_01:
            def _wrap_st01(*args):
                self._fill_sim_cfg(args[0])
                self._fill_task_cfg(args[1])
                return fn(*args)
            wrapped = _wrap_st01
        elif name in self._ADJ_TASK_01:
            def _wrap_at01(*args):
                self._fill_adj_cfg(args[0])
                self._fill_task_cfg(args[1])
                return fn(*args)
            wrapped = _wrap_at01
        else:
            wrapped = fn

        self._cache[name] = wrapped
        return wrapped


# ============================================================================
# PYTORCH AUTOGRAD FUNCTIONS
# ============================================================================

class _StepKinDiffFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        v: torch.Tensor,
        ws_in: torch.Tensor | None,
        ctrl: torch.Tensor,
        friction: torch.Tensor | None,
        com: torch.Tensor | None,
        engine: "G1TaskEngine",
        slot: int,
    ):
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[3]
        q_c = q.contiguous()
        v_c = v.contiguous()
        ws_c = None if ws_in is None else ws_in.contiguous()
        u_c = ctrl.contiguous()
        fr_c = None if friction is None else friction.contiguous()
        cm_c = None if com is None else com.contiguous()

        W = q_c.shape[0]
        dev = q_c.device
        q_out = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        v_out = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        ws_out = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
        cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
        scom = engine._get_scom_scratch(W, dev)

        if need_grad:
            tape = engine._get_tape_buf(W, slot, dev)
        else:
            tape = None

        cfg = engine._make_sim_cfg(W, record_tape=need_grad)
        clear_ws = 1 if ws_c is None else 0
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_step_kin_fwd(
            ctypes.byref(cfg),
            _ptr(q_c), _ptr(v_c), _ptr(ws_c), _ptr(u_c), _ptr(fr_c), _ptr(cm_c),
            ctypes.c_void_p(0),
            _ptr(q_out), _ptr(v_out), _ptr(ws_out),
            clear_ws, _ptr(tape), ctypes.c_void_p(0), int(engine.fwd_wpb),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_step_kin_fwd failed (CUDA error {rc})")

        ctx.mark_non_differentiable(ws_out)
        if need_grad:
            ctx.save_for_backward(q_out, v_out, u_c, fr_c, cm_c)
            ctx.tape = tape
            ctx.engine = engine
            ctx.adj_snap = engine._snapshot_adj_params()
        return q_out, v_out, ws_out, xpos, xquat, cvel

    @staticmethod
    def backward(ctx, gq_out, gv_out, _gws_out, g_xpos, g_xquat, g_cvel):
        q_out, v_out, u_c, fr_c, cm_c = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        tape: torch.Tensor = ctx.tape
        W = q_out.shape[0]
        dev = q_out.device

        gq_o = None if gq_out is None else gq_out.contiguous()
        gv_o = None if gv_out is None else gv_out.contiguous()
        run_kin = int(g_xpos is not None or g_xquat is not None or g_cvel is not None)
        if run_kin:
            gx = engine._get_zero_buf("_g_xpos_zero", (W, G1_NUM_LINKS, 3), dev) if g_xpos is None else g_xpos.contiguous()
            gq = engine._get_zero_buf("_g_xquat_zero", (W, G1_NUM_LINKS, 4), dev) if g_xquat is None else g_xquat.contiguous()
            gv = engine._get_zero_buf("_g_cvel_zero", (W, G1_NUM_LINKS, 6), dev) if g_cvel is None else g_cvel.contiguous()
            gc = engine._get_zero_buf("_g_scom_zero", (W, G1_NUM_LINKS, 3), dev)
        else:
            gx = gq = gv = gc = None

        gq_tot, gv_tot = engine._get_adj_tot_scratch(W, dev)
        gq_in = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        gv_in = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        gctrl = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)

        adj_failed_ptr = engine._get_adj_failed_ptr(W)
        acfg = engine._make_adj_cfg_from_snap(W, ctx.adj_snap, adj_failed_ptr=adj_failed_ptr)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._raw_lib.g1_launch_step_kin_bwd(
            ctypes.byref(acfg),
            _ptr(tape), _ptr(q_out), _ptr(v_out), _ptr(u_c), _ptr(fr_c), _ptr(cm_c),
            _ptr(gq_o), _ptr(gv_o), _ptr(gx), _ptr(gq), _ptr(gv), _ptr(gc),
            run_kin, _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), ctypes.c_void_p(adj_failed_ptr),
            int(ctx.adj_snap["adj_wpb"]),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_step_kin_bwd failed (CUDA error {rc})")

        return (
            gq_in if ctx.needs_input_grad[0] else None,
            gv_in if ctx.needs_input_grad[1] else None,
            None,
            gctrl if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
            None,
        )


class _KinDiffFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, v: torch.Tensor, com: torch.Tensor | None, engine: "G1TaskEngine"):
        q_c = q.contiguous()
        v_c = v.contiguous()
        cm_c = None if com is None else com.contiguous()
        W = q_c.shape[0]
        dev = q_c.device
        xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
        cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
        scom = engine._get_scom_scratch(W, dev)
        d_model_ptr = int(engine._d_model_ptr)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._raw_lib.g1_launch_kin_fwd(
            ctypes.c_void_p(d_model_ptr),
            W, _ptr(q_c), _ptr(v_c), _ptr(cm_c),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(q_c, v_c, cm_c)
            ctx.engine = engine
            ctx.d_model_ptr = d_model_ptr
        return xpos, xquat, cvel

    @staticmethod
    def backward(ctx, g_xpos, g_xquat, g_cvel):
        q_c, v_c, cm_c = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = q_c.shape[0]
        dev = q_c.device
        gx = engine._get_zero_buf("_g_xpos_zero", (W, G1_NUM_LINKS, 3), dev) if g_xpos is None else g_xpos.contiguous()
        gq = engine._get_zero_buf("_g_xquat_zero", (W, G1_NUM_LINKS, 4), dev) if g_xquat is None else g_xquat.contiguous()
        gv = engine._get_zero_buf("_g_cvel_zero", (W, G1_NUM_LINKS, 6), dev) if g_cvel is None else g_cvel.contiguous()
        gc = engine._get_zero_buf("_g_scom_zero", (W, G1_NUM_LINKS, 3), dev)
        gq_out = torch.zeros((W, G1_NQ), dtype=torch.float32, device=dev)
        gv_out = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._raw_lib.g1_launch_kin_vjp(
            ctypes.c_void_p(ctx.d_model_ptr),
            W, _ptr(q_c), _ptr(v_c), _ptr(cm_c),
            _ptr(gx), _ptr(gq), _ptr(gv), _ptr(gc), _ptr(gq_out), _ptr(gv_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_vjp failed (CUDA error {rc})")
        return (
            gq_out if ctx.needs_input_grad[0] else None,
            gv_out if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


class _BMObsRewDiffFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_next: torch.Tensor,
        v_next: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        cvel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        enc_bias: torch.Tensor | None,
        ref_qpos_cur: torch.Tensor,
        ref_qpos_prev: torch.Tensor,
        ref_qpos_next_base: torch.Tensor | None,
        ref_body_pos: torch.Tensor,
        ref_body_quat_wxyz: torch.Tensor,
        ref_body_lin: torch.Tensor,
        ref_body_ang: torch.Tensor,
        is_fresh: torch.Tensor | None,
        engine: "G1TaskEngine",
        return_terms: bool,
        prev2_action: torch.Tensor | None,
    ):
        q_c = q_next.contiguous()
        v_c = v_next.contiguous()
        xp_c = xpos.contiguous()
        xq_c = xquat_wxyz.contiguous()
        cv_c = cvel.contiguous()
        a_c = action.contiguous()
        pa_c = prev_action.contiguous()
        pa2_c = None if prev2_action is None else prev2_action.contiguous()
        eb_c = None if enc_bias is None else enc_bias.contiguous()
        rqc_c = ref_qpos_cur.contiguous()
        rqp_c = ref_qpos_prev.contiguous()
        rqb_c = None if ref_qpos_next_base is None else ref_qpos_next_base.contiguous()
        rbp_c = ref_body_pos.contiguous()
        rbq_c = ref_body_quat_wxyz.contiguous()
        rbl_c = ref_body_lin.contiguous()
        rba_c = ref_body_ang.contiguous()
        fr_u8 = _as_u8_mask(is_fresh)

        W = q_c.shape[0]
        dev = q_c.device
        out_rew = torch.empty((W,), dtype=torch.float32, device=dev)
        out_tp = torch.empty((W,), dtype=torch.float32, device=dev)
        out_term = torch.empty((W,), dtype=torch.float32, device=dev)
        out_prop = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        out_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        out_rerr = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        out_terms = torch.empty((W, len(BM_TERM_NAMES)), dtype=torch.float32, device=dev) if return_terms else None

        tcfg = engine._make_task_cfg(prev2_action=pa2_c)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_bm_obs_rew_fwd(
            ctypes.byref(tcfg), W,
            _ptr(q_c), _ptr(v_c), _ptr(xp_c), _ptr(xq_c), _ptr(cv_c),
            _ptr(a_c), _ptr(pa_c), _ptr(eb_c),
            _ptr(rqc_c), _ptr(rqp_c), _ptr(rqb_c),
            _ptr(rbp_c), _ptr(rbq_c), _ptr(rbl_c), _ptr(rba_c), _ptr(fr_u8),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(out_rew), _ptr(out_tp), _ptr(out_term),
            _ptr(out_prop), _ptr(out_anc), _ptr(out_rerr), _ptr(out_terms),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_bm_obs_rew_fwd failed (CUDA error {rc})")

        if return_terms:
            ctx.mark_non_differentiable(out_term, out_terms)
        else:
            ctx.mark_non_differentiable(out_term)

        need_grad = any(ctx.needs_input_grad[i] for i in range(7)) or ctx.needs_input_grad[18]
        if need_grad:
            ctx.save_for_backward(
                q_c, v_c, xp_c, xq_c, cv_c, a_c, pa_c, pa2_c,
                rqc_c, rqp_c, rqb_c, rbp_c, rbq_c, rbl_c, rba_c, fr_u8,
            )
            ctx.engine = engine
            ctx.task_snap = engine._snapshot_task_params()

        if return_terms:
            return out_rew, out_tp, out_term, out_prop, out_anc, out_rerr, out_terms
        return out_rew, out_tp, out_term, out_prop, out_anc, out_rerr

    @staticmethod
    def backward(ctx, *grads):
        g_rew, g_tp, _g_term, g_prop, g_anc, g_rerr = grads[:6]
        (
            q_c, v_c, xp_c, xq_c, cv_c, a_c, pa_c, pa2_c,
            rqc_c, rqp_c, rqb_c, rbp_c, rbq_c, rbl_c, rba_c, fr_u8,
        ) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = q_c.shape[0]
        dev = q_c.device

        gr_c = None if g_rew is None else g_rew.contiguous()
        gtp_c = None if g_tp is None else g_tp.contiguous()
        gp_c = None if g_prop is None else g_prop.contiguous()
        ga_c = None if g_anc is None else g_anc.contiguous()
        gre_c = None if g_rerr is None else g_rerr.contiguous()

        gq = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        gv = torch.empty((W, G1_NV), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        gxp = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        gxq = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev) if ctx.needs_input_grad[3] else None
        gcv = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev) if ctx.needs_input_grad[4] else None
        gact = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[5] else None
        gpact = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[6] else None
        gp2act = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if (pa2_c is not None and ctx.needs_input_grad[18]) else None

        tcfg = engine._make_task_cfg_from_snap(ctx.task_snap, prev2_action=pa2_c, gprev2_action=gp2act)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._raw_lib.g1_launch_bm_obs_rew_vjp(
            ctypes.byref(tcfg), W,
            _ptr(q_c), _ptr(v_c), _ptr(xp_c), _ptr(xq_c), _ptr(cv_c),
            _ptr(a_c), _ptr(pa_c),
            _ptr(rqc_c), _ptr(rqp_c), _ptr(rqb_c),
            _ptr(rbp_c), _ptr(rbq_c), _ptr(rbl_c), _ptr(rba_c), _ptr(fr_u8),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            _ptr(gr_c), _ptr(gtp_c), _ptr(gp_c), _ptr(ga_c), _ptr(gre_c),
            _ptr(gq), _ptr(gv), _ptr(gxp), _ptr(gxq), _ptr(gcv), _ptr(gact), _ptr(gpact),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_bm_obs_rew_vjp failed (CUDA error {rc})")

        return (
            gq, gv, gxp, gxq, gcv, gact, gpact,
            None, None, None, None, None, None, None, None, None, None, None, gp2act,
        )


class _ClipRowsToMedianFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        probe: torch.Tensor | None,
        engine: "G1TaskEngine",
        kappa: float,
        avg_even: bool,
    ):
        ctx.engine = engine
        ctx.kappa = float(kappa)
        ctx.avg_even = bool(avg_even)
        ctx.probe_buf = None if (probe is None or ctx.needs_input_grad[1]) else probe
        ctx.probe_needs_grad = probe is not None and ctx.needs_input_grad[1]
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        engine: G1TaskEngine = ctx.engine
        g = grad_output.contiguous().clone()
        g_probe = None
        if ctx.probe_needs_grad:
            g_probe = torch.empty((2,), dtype=torch.float32, device=g.device)
            engine.median_clip_inplace(
                g, kappa=ctx.kappa, stats_out=g_probe, accumulate_stats=False, avg_even=ctx.avg_even
            )
        elif ctx.probe_buf is not None:
            engine.median_clip_inplace(
                g, kappa=ctx.kappa, stats_out=ctx.probe_buf, accumulate_stats=True, avg_even=ctx.avg_even
            )
        else:
            engine.median_clip_inplace(
                g, kappa=ctx.kappa, stats_out=None, accumulate_stats=False, avg_even=ctx.avg_even
            )
        return g, g_probe, None, None, None


class _CtrlOfFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        action: torch.Tensor,
        base: torch.Tensor,
        action_scale: torch.Tensor | None,
        ctrl_lo: torch.Tensor | None,
        ctrl_hi: torch.Tensor | None,
        engine: "G1TaskEngine",
    ):
        a_c = action.contiguous()
        b_c = base.contiguous()
        sc_c = None if action_scale is None else action_scale.contiguous()
        lo_c = None if ctrl_lo is None else ctrl_lo.contiguous()
        hi_c = None if ctrl_hi is None else ctrl_hi.contiguous()

        W = a_c.shape[0]
        base_is_batched = 1 if b_c.ndim == 2 else 0
        out_ctrl = torch.empty_like(a_c)
        d_bm_ptr = int(engine._d_bm_ptr)
        st = ctypes.c_void_p(torch.cuda.current_stream(a_c.device).cuda_stream)
        rc = engine._raw_lib.g1_launch_ctrl_of_fwd(
            ctypes.c_void_p(d_bm_ptr),
            W, base_is_batched, _ptr(a_c), _ptr(b_c), _ptr(sc_c), _ptr(lo_c), _ptr(hi_c), _ptr(out_ctrl), st
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_ctrl_of_fwd failed (CUDA error {rc})")
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(a_c, b_c, sc_c, lo_c, hi_c)
            ctx.base_is_batched = base_is_batched
            ctx.engine = engine
            ctx.d_bm_ptr = d_bm_ptr
        return out_ctrl

    @staticmethod
    def backward(ctx, g_ctrl: torch.Tensor):
        a_c, b_c, sc_c, lo_c, hi_c = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = a_c.shape[0]
        gc_c = g_ctrl.contiguous()
        ga = torch.empty_like(a_c) if ctx.needs_input_grad[0] else None
        gb = torch.empty_like(b_c) if (ctx.needs_input_grad[1] and ctx.base_is_batched) else None
        st = ctypes.c_void_p(torch.cuda.current_stream(a_c.device).cuda_stream)
        rc = engine._raw_lib.g1_launch_ctrl_of_vjp(
            ctypes.c_void_p(ctx.d_bm_ptr),
            W, ctx.base_is_batched,
            _ptr(a_c), _ptr(b_c), _ptr(sc_c), _ptr(lo_c), _ptr(hi_c),
            _ptr(gc_c), _ptr(ga), _ptr(gb), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_ctrl_of_vjp failed (CUDA error {rc})")
        return ga, gb, None, None, None, None


class _HistUpdateDiffFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hist_in: torch.Tensor,
        proprio: torch.Tensor,
        rst_hist: torch.Tensor,
        done_mask: torch.Tensor | None,
        engine: "G1TaskEngine",
        enable_noise: bool,
        seed: int,
        step_counter_dev: torch.Tensor | None,
    ):
        h_c = hist_in.contiguous()
        p_c = proprio.contiguous()
        r_c = rst_hist.contiguous()
        d_c = None if done_mask is None else done_mask.to(torch.float32).contiguous()
        W = h_c.shape[0]
        h_out = torch.empty_like(h_c)
        ctr = engine._step_counter_dev if step_counter_dev is None else step_counter_dev
        st = ctypes.c_void_p(torch.cuda.current_stream(h_c.device).cuda_stream)
        rc = engine._lib.g1_launch_hist_update_fwd(
            W, int(enable_noise), ctypes.c_uint32(seed & 0xFFFFFFFF), _ptr(ctr),
            _ptr(h_c), _ptr(p_c), _ptr(r_c), _ptr(d_c), _ptr(h_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_hist_update_fwd failed (CUDA error {rc})")
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(d_c)
            ctx.engine = engine
        return h_out

    @staticmethod
    def backward(ctx, g_hist_out: torch.Tensor):
        (d_c,) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        gh_o = g_hist_out.contiguous()
        W = gh_o.shape[0]
        dev = gh_o.device
        gh_in = torch.empty((W, BM_HIST_LEN, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        gp = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_hist_update_vjp(W, _ptr(gh_o), _ptr(d_c), _ptr(gh_in), _ptr(gp), st)
        if rc != 0:
            raise RuntimeError(f"g1_launch_hist_update_vjp failed (CUDA error {rc})")
        return gh_in, gp, None, None, None, None, None, None


class _BMObsRewIndexedDiffFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_next: torch.Tensor,
        v_next: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        cvel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        enc_bias: torch.Tensor | None,
        ref_qpos_table: torch.Tensor,
        ref_body_pos_table: torch.Tensor,
        ref_body_quat_table: torch.Tensor,
        ref_body_lin_table: torch.Tensor,
        ref_body_ang_table: torch.Tensor,
        ref_idx_cur: torch.Tensor,
        ref_idx_prev: torch.Tensor,
        is_fresh: torch.Tensor | None,
        terms_sum_out: torch.Tensor | None,
        engine: "G1TaskEngine",
        with_term_penalty: bool,
        prev2_action: torch.Tensor | None,
    ):
        q_c = q_next.contiguous()
        v_c = v_next.contiguous()
        xp_c = xpos.contiguous()
        xq_c = xquat_wxyz.contiguous()
        cv_c = cvel.contiguous()
        a_c = action.contiguous()
        pa_c = prev_action.contiguous()
        pa2_c = None if prev2_action is None else prev2_action.contiguous()
        eb_c = None if enc_bias is None else enc_bias.contiguous()
        rc_i32 = ref_idx_cur if ref_idx_cur.dtype == torch.int32 else ref_idx_cur.to(torch.int32)
        rp_i32 = ref_idx_prev if ref_idx_prev.dtype == torch.int32 else ref_idx_prev.to(torch.int32)
        rc_i32 = rc_i32.contiguous()
        rp_i32 = rp_i32.contiguous()
        fr_u8 = _as_u8_mask(is_fresh)

        W = q_c.shape[0]
        dev = q_c.device
        out_rew = torch.empty((W,), dtype=torch.float32, device=dev)
        out_tp = torch.empty((W,), dtype=torch.float32, device=dev)
        out_term = torch.empty((W,), dtype=torch.float32, device=dev)
        out_prop = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        out_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        out_rerr = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)

        tcfg = engine._make_task_cfg(prev2_action=pa2_c)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_bm_obs_rew_indexed_fwd(
            ctypes.byref(tcfg), W,
            _ptr(q_c), _ptr(v_c), _ptr(xp_c), _ptr(xq_c), _ptr(cv_c),
            _ptr(a_c), _ptr(pa_c), _ptr(eb_c),
            _ptr(ref_qpos_table), _ptr(ref_body_pos_table), _ptr(ref_body_quat_table),
            _ptr(ref_body_lin_table), _ptr(ref_body_ang_table),
            _ptr(rc_i32), _ptr(rp_i32), _ptr(fr_u8),
            _ptr(out_rew), _ptr(out_tp), _ptr(out_term),
            _ptr(out_prop), _ptr(out_anc), _ptr(out_rerr),
            ctypes.c_void_p(0), _ptr(terms_sum_out),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_bm_obs_rew_indexed_fwd failed (CUDA error {rc})")

        rew_total = out_rew + out_tp if with_term_penalty else out_rew
        ctx.mark_non_differentiable(out_term)
        need_grad = any(ctx.needs_input_grad[i] for i in range(7)) or ctx.needs_input_grad[19]
        if need_grad:
            ctx.save_for_backward(
                q_c, v_c, xp_c, xq_c, cv_c, a_c, pa_c, pa2_c,
                ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
                ref_body_lin_table, ref_body_ang_table, rc_i32, rp_i32, fr_u8,
            )
            ctx.engine = engine
            ctx.with_term_penalty = bool(with_term_penalty)
            ctx.task_snap = engine._snapshot_task_params()
        return rew_total, out_term, out_prop, out_anc, out_rerr

    @staticmethod
    def backward(ctx, g_rew_tot, _g_term, g_prop, g_anc, g_rerr):
        (
            q_c, v_c, xp_c, xq_c, cv_c, a_c, pa_c, pa2_c,
            rqt, rbpt, rbqt, rblt, rbat, rc_i32, rp_i32, fr_u8,
        ) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = q_c.shape[0]
        dev = q_c.device

        gr_c = None if g_rew_tot is None else g_rew_tot.contiguous()
        gtp_c = gr_c if ctx.with_term_penalty else None
        gp_c = None if g_prop is None else g_prop.contiguous()
        ga_c = None if g_anc is None else g_anc.contiguous()
        gre_c = None if g_rerr is None else g_rerr.contiguous()

        gq = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        gv = torch.empty((W, G1_NV), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        gxp = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        gxq = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev) if ctx.needs_input_grad[3] else None
        gcv = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev) if ctx.needs_input_grad[4] else None
        gact = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[5] else None
        gpact = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[6] else None
        gp2act = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if (pa2_c is not None and ctx.needs_input_grad[19]) else None

        tcfg = engine._make_task_cfg_from_snap(ctx.task_snap, prev2_action=pa2_c, gprev2_action=gp2act)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._raw_lib.g1_launch_bm_obs_rew_indexed_vjp(
            ctypes.byref(tcfg), W,
            _ptr(q_c), _ptr(v_c), _ptr(xp_c), _ptr(xq_c), _ptr(cv_c),
            _ptr(a_c), _ptr(pa_c),
            _ptr(rqt), _ptr(rbpt), _ptr(rbqt), _ptr(rblt), _ptr(rbat),
            _ptr(rc_i32), _ptr(rp_i32), _ptr(fr_u8),
            _ptr(gr_c), _ptr(gtp_c), _ptr(gp_c), _ptr(ga_c), _ptr(gre_c),
            _ptr(gq), _ptr(gv), _ptr(gxp), _ptr(gxq), _ptr(gcv), _ptr(gact), _ptr(gpact),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_bm_obs_rew_indexed_vjp failed (CUDA error {rc})")
        return (
            gq, gv, gxp, gxq, gcv, gact, gpact,
            None, None, None, None, None, None, None, None, None, None, None, None, gp2act,
        )


class _CtrlOfIndexedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        action: torch.Tensor,
        frame_cur_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        ref_qpos: torch.Tensor,
        engine: "G1TaskEngine",
    ):
        a_c = action.contiguous()
        fc_c = frame_cur_i32.contiguous()
        W = a_c.shape[0]
        dev = a_c.device
        out_ctrl = torch.empty_like(a_c)
        out_f_next = torch.empty((W,), dtype=torch.int32, device=dev)
        d_bm_ptr = int(engine._d_bm_ptr)
        res_act = int(engine.residual_action)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if ref_qpos.shape[-1] == 71:
            is_fp16 = 1 if ref_qpos.dtype == torch.float16 else 0
            rc = engine._raw_lib.g1_launch_bones_ctrl_of_indexed_fwd(
                ctypes.c_void_p(d_bm_ptr),
                W, res_act, is_fp16, _ptr(a_c), _ptr(fc_c),
                _ptr(ref_last_i32), _ptr(ref_qpos), _ptr(out_ctrl), _ptr(out_f_next), st,
            )
        else:
            rc = engine._raw_lib.g1_launch_ctrl_of_indexed_fwd(
                ctypes.c_void_p(d_bm_ptr),
                W, res_act, _ptr(a_c), _ptr(fc_c),
                _ptr(ref_last_i32), _ptr(ref_qpos), _ptr(out_ctrl), _ptr(out_f_next), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_ctrl_of_indexed_fwd failed (CUDA error {rc})")
        ctx.mark_non_differentiable(out_f_next)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(a_c, out_f_next, ref_qpos)
            ctx.engine = engine
            ctx.d_bm_ptr = d_bm_ptr
            ctx.residual_action = res_act
        return out_ctrl, out_f_next

    @staticmethod
    def backward(ctx, g_ctrl, _g_fn):
        a_c, f_next, ref_qpos = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = a_c.shape[0]
        gc_c = g_ctrl.contiguous()
        ga = torch.empty_like(a_c) if ctx.needs_input_grad[0] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(a_c.device).cuda_stream)
        if ref_qpos.shape[-1] == 71:
            is_fp16 = 1 if ref_qpos.dtype == torch.float16 else 0
            rc = engine._raw_lib.g1_launch_bones_ctrl_of_indexed_vjp(
                ctypes.c_void_p(ctx.d_bm_ptr),
                W, ctx.residual_action, is_fp16, _ptr(a_c), _ptr(f_next), _ptr(ref_qpos),
                _ptr(gc_c), _ptr(ga), st,
            )
        else:
            rc = engine._raw_lib.g1_launch_ctrl_of_indexed_vjp(
                ctypes.c_void_p(ctx.d_bm_ptr),
                W, ctx.residual_action, _ptr(a_c), _ptr(f_next), _ptr(ref_qpos),
                _ptr(gc_c), _ptr(ga), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_ctrl_of_indexed_vjp failed (CUDA error {rc})")
        return ga, None, None, None, None


class _PackDecInBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z_t: torch.Tensor,
        hist: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
        out_dim: int,
        engine: "G1TaskEngine",
    ):
        z_c = z_t.contiguous()
        h_c = hist.contiguous()
        a_c = anc_cur.contiguous()
        n_c = None if anc_noise is None else anc_noise.contiguous()
        W = h_c.shape[0]
        dev = h_c.device
        out = torch.empty((W, int(out_dim)), dtype=torch.bfloat16, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_pack_dec_in_bf16_fwd(
            W, int(out_dim), _ptr(z_c), _ptr(h_c), _ptr(a_c), _ptr(n_c),
            _ptr(out), _ptr(out_hbuf), _ptr(out_abuf), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_dec_in_bf16_fwd failed (CUDA error {rc})")
        ctx.out_dim = int(out_dim)
        ctx.hist_shape = h_c.shape
        ctx.engine = engine
        return out

    @staticmethod
    def backward(ctx, g_out):
        engine: G1TaskEngine = ctx.engine
        go_c = g_out.contiguous()
        W = go_c.shape[0]
        dev = go_c.device
        gh = torch.empty(ctx.hist_shape, dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        ga = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_pack_dec_in_bf16_vjp(W, ctx.out_dim, _ptr(go_c), _ptr(gh), _ptr(ga), st)
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_dec_in_bf16_vjp failed (CUDA error {rc})")
        return None, gh, ga, None, None, None, None, None


class _PackCobsNormBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        prop: torch.Tensor,
        anc: torch.Tensor,
        rerr: torch.Tensor,
        xi_n: torch.Tensor,
        frames_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
        out_dim: int,
        engine: "G1TaskEngine",
    ):
        p_c = prop.contiguous()
        a_c = anc.contiguous()
        r_c = rerr.contiguous()
        x_c = xi_n.contiguous()
        f_c = frames_i32.contiguous()
        N = p_c.shape[0]
        dev = p_c.device
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        out_x = torch.empty((N, int(out_dim)), dtype=torch.bfloat16, device=dev)
        out_m = torch.empty((N, 4), dtype=torch.int32, device=dev) if need_grad else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if goal_feat.shape[-1] == 71:
            is_fp16 = 1 if goal_feat.dtype == torch.float16 else 0
            rc = engine._lib.g1_launch_bones_pack_cobs_norm_bf16_fwd(
                N, int(out_dim), is_fp16, _ptr(p_c), _ptr(a_c), _ptr(r_c), _ptr(x_c),
                _ptr(f_c), _ptr(ref_last_i32), _ptr(goal_feat), _ptr(cnorm_mean), _ptr(cnorm_var),
                _ptr(out_x), _ptr(out_m), st,
            )
        else:
            rc = engine._lib.g1_launch_pack_cobs_norm_bf16_fwd(
                N, int(out_dim), _ptr(p_c), _ptr(a_c), _ptr(r_c), _ptr(x_c),
                _ptr(f_c), _ptr(ref_last_i32), _ptr(goal_feat), _ptr(cnorm_mean), _ptr(cnorm_var),
                _ptr(out_x), _ptr(out_m), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_cobs_norm_bf16_fwd failed (CUDA error {rc})")
        if need_grad:
            ctx.save_for_backward(out_m, cnorm_var)
            ctx.out_dim = int(out_dim)
            ctx.engine = engine
        return out_x

    @staticmethod
    def backward(ctx, g_out):
        out_m, cnorm_var = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        go_c = g_out.contiguous()
        N = go_c.shape[0]
        dev = go_c.device
        gp = torch.empty((N, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        ga = torch.empty((N, BM_ANCHOR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        gr = torch.empty((N, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_pack_cobs_norm_bf16_vjp(
            N, ctx.out_dim, _ptr(go_c), _ptr(out_m), _ptr(cnorm_var), _ptr(gp), _ptr(ga), _ptr(gr), st
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_cobs_norm_bf16_vjp failed (CUDA error {rc})")
        return gp, ga, gr, None, None, None, None, None, None, None, None


class _StepKinBMIndexedDiffFn(torch.autograd.Function):
    """V3 Fused Step + Kinematics + BeyondMimic Obs/Rew (ZERO xpos/xquat/cvel/scom HBM traffic!)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        v: torch.Tensor,
        ws_in: torch.Tensor | None,
        ctrl: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        friction: torch.Tensor | None,
        com: torch.Tensor | None,
        enc_bias: torch.Tensor | None,
        ref_qpos_table: torch.Tensor,
        ref_body_pos_table: torch.Tensor,
        ref_body_quat_table: torch.Tensor,
        ref_body_lin_table: torch.Tensor,
        ref_body_ang_table: torch.Tensor,
        ref_idx_cur: torch.Tensor,
        ref_idx_prev: torch.Tensor,
        is_fresh: torch.Tensor | None,
        terms_sum_out: torch.Tensor | None,
        engine: "G1TaskEngine",
        slot: int,
        with_term_penalty: bool,
        prev2_action: torch.Tensor | None,
    ):
        ctx.set_materialize_grads(False)
        need_grad = (
            ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
            or ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
            or ctx.needs_input_grad[5] or ctx.needs_input_grad[21]
        )
        q_c = q.contiguous()
        v_c = v.contiguous()
        ws_c = None if ws_in is None else ws_in.contiguous()
        u_c = ctrl.contiguous()
        a_c = action.contiguous()
        pa_c = prev_action.contiguous()
        pa2_c = None if prev2_action is None else prev2_action.contiguous()
        fr_c = None if friction is None else friction.contiguous()
        cm_c = None if com is None else com.contiguous()
        eb_c = None if enc_bias is None else enc_bias.contiguous()
        ic_c = ref_idx_cur.contiguous()
        ip_c = ref_idx_prev.contiguous()
        f_u8 = _as_u8_mask(is_fresh)

        W = q_c.shape[0]
        dev = q_c.device
        q_out = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        v_out = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        ws_out = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        out_rew = torch.empty((W,), dtype=torch.float32, device=dev)
        out_term = torch.empty((W,), dtype=torch.float32, device=dev)
        out_prop = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        out_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        out_rerr = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)

        tape = engine._get_tape_buf(W, slot, dev) if need_grad else None
        scfg = engine._make_sim_cfg(W, record_tape=need_grad)
        tcfg = engine._make_task_cfg(prev2_action=pa2_c)
        clear_ws = 1 if ws_c is None else 0
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_step_kin_bm_indexed_fwd(
            ctypes.byref(scfg), ctypes.byref(tcfg), int(with_term_penalty),
            _ptr(q_c), _ptr(v_c), _ptr(ws_c), _ptr(u_c), _ptr(a_c), _ptr(pa_c),
            _ptr(fr_c), _ptr(cm_c), _ptr(eb_c),
            _ptr(ref_qpos_table), _ptr(ref_body_pos_table), _ptr(ref_body_quat_table),
            _ptr(ref_body_lin_table), _ptr(ref_body_ang_table),
            _ptr(ic_c), _ptr(ip_c), _ptr(f_u8),
            clear_ws, _ptr(tape), int(engine.fwd_wpb),
            _ptr(q_out), _ptr(v_out), _ptr(ws_out),
            _ptr(out_rew), _ptr(out_term), _ptr(out_prop), _ptr(out_anc), _ptr(out_rerr),
            _ptr(terms_sum_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_step_kin_bm_indexed_fwd failed (CUDA error {rc})")

        ctx.mark_non_differentiable(ws_out, out_term)
        if need_grad:
            assert tape is not None
            ctx.save_for_backward(
                tape, q_out, v_out, u_c, a_c, pa_c, pa2_c, fr_c, cm_c,
                ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
                ref_body_lin_table, ref_body_ang_table, ic_c, ip_c, f_u8,
            )
            ctx.engine = engine
            ctx.with_term_penalty = int(with_term_penalty)
            ctx.adj_snap = engine._snapshot_adj_params()
            ctx.task_snap = engine._snapshot_task_params()
        return q_out, v_out, ws_out, out_rew, out_term, out_prop, out_anc, out_rerr

    @staticmethod
    def backward(ctx, g_q, g_v, _g_ws, g_r, _g_term, g_prop, g_anc, g_rerr):
        (
            tape, q_out, v_out, u_c, a_c, pa_c, pa2_c, fr_c, cm_c,
            rqt, rbpt, rbqt, rblt, rbat, ic_c, ip_c, f_u8,
        ) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = q_out.shape[0]
        dev = q_out.device

        gq_tot, gv_tot = engine._get_adj_tot_scratch(W, dev)
        gq_in = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        gv_in = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        gctrl = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        ga = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[4] else None
        gpa = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[5] else None
        gpa2 = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if (pa2_c is not None and ctx.needs_input_grad[21]) else None

        adj_failed_ptr = engine._get_adj_failed_ptr(W)
        acfg = engine._make_adj_cfg_from_snap(W, ctx.adj_snap, adj_failed_ptr=adj_failed_ptr)
        tcfg = engine._make_task_cfg_from_snap(ctx.task_snap, prev2_action=pa2_c, gprev2_action=gpa2)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._raw_lib.g1_launch_step_kin_bm_indexed_bwd(
            ctypes.byref(acfg), ctypes.byref(tcfg), int(ctx.with_term_penalty),
            _ptr(tape), _ptr(q_out), _ptr(v_out), _ptr(u_c), _ptr(a_c), _ptr(pa_c),
            _ptr(fr_c), _ptr(cm_c),
            _ptr(rqt), _ptr(rbpt), _ptr(rbqt), _ptr(rblt), _ptr(rbat),
            _ptr(ic_c), _ptr(ip_c), _ptr(f_u8),
            _ptr(None if g_q is None else g_q.contiguous()),
            _ptr(None if g_v is None else g_v.contiguous()),
            _ptr(None if g_r is None else g_r.contiguous()),
            _ptr(None if g_prop is None else g_prop.contiguous()),
            _ptr(None if g_anc is None else g_anc.contiguous()),
            _ptr(None if g_rerr is None else g_rerr.contiguous()),
            _ptr(gq_tot), _ptr(gv_tot),
            _ptr(gq_in), _ptr(gv_in), _ptr(gctrl), _ptr(ga), _ptr(gpa),
            int(ctx.adj_snap["adj_wpb"]), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_step_kin_bm_indexed_bwd failed (CUDA error {rc})")
        return (
            gq_in if ctx.needs_input_grad[0] else None,
            gv_in if ctx.needs_input_grad[1] else None,
            None,
            gctrl if ctx.needs_input_grad[3] else None,
            ga,
            gpa,
        ) + (None,) * 15 + (gpa2,)


class _RolloutStepSelectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q2: torch.Tensor,
        v2: torch.Tensor,
        anc2: torch.Tensor,
        a_exec: torch.Tensor,
        ws2: torch.Tensor,
        prop2: torch.Tensor,
        rerr2: torch.Tensor,
        term_f: torch.Tensor,
        frame_cur: torch.Tensor,
        ep_cur: torch.Tensor,
        xi_fric: torch.Tensor,
        xi_enc: torch.Tensor,
        xi_com: torch.Tensor,
        xi_n: torch.Tensor,
        rst_q: torch.Tensor,
        rst_v: torch.Tensor,
        rst_ws: torch.Tensor,
        rst_anc: torch.Tensor,
        rst_prev_a: torch.Tensor,
        rst_frame: torch.Tensor,
        rst_ep: torch.Tensor,
        rst_xi_fric: torch.Tensor,
        rst_xi_enc: torch.Tensor,
        rst_xi_com: torch.Tensor,
        rst_xi_n: torch.Tensor,
        z_cont_next: torch.Tensor | None,
        z_rst0: torch.Tensor | None,
        ref_last_i32: torch.Tensor,
        out_term_b: torch.Tensor,
        out_done_b: torch.Tensor,
        out_frame_post: torch.Tensor,
        out_cobs_dyn: torch.Tensor,
        max_ep: int,
        engine: "G1TaskEngine",
    ):
        W = q2.shape[0]
        dev = q2.device
        out_q = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        out_v = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        out_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        out_prev_a = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        out_ws = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        out_frame = torch.empty((W,), dtype=torch.int32, device=dev)
        out_ep = torch.empty((W,), dtype=torch.int32, device=dev)
        out_xi_fric = torch.empty((W,), dtype=torch.float32, device=dev)
        out_xi_enc = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        out_xi_com = torch.empty((W, 3), dtype=torch.float32, device=dev)
        out_xi_n = torch.empty((W, 33), dtype=torch.float32, device=dev)
        out_z_next = torch.empty((W, 32), dtype=torch.bfloat16, device=dev) if (z_cont_next is not None and z_rst0 is not None) else None
        out_is_fresh = torch.empty((W,), dtype=torch.uint8, device=dev)

        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_rollout_step_select_fwd(
            W, int(max_ep), _ptr(ref_last_i32), _ptr(term_f.contiguous()),
            _ptr(frame_cur.contiguous()), _ptr(ep_cur.contiguous()),
            _ptr(q2.contiguous()), _ptr(v2.contiguous()), _ptr(ws2.contiguous()),
            _ptr(anc2.contiguous()), _ptr(a_exec.contiguous()),
            _ptr(prop2.detach().contiguous()), _ptr(rerr2.detach().contiguous()),
            _ptr(xi_fric.contiguous()), _ptr(xi_enc.contiguous()), _ptr(xi_com.contiguous()), _ptr(xi_n.contiguous()),
            _ptr(rst_q), _ptr(rst_v), _ptr(rst_ws), _ptr(rst_anc), _ptr(rst_prev_a),
            _ptr(rst_frame), _ptr(rst_ep), _ptr(rst_xi_fric), _ptr(rst_xi_enc), _ptr(rst_xi_com), _ptr(rst_xi_n),
            _ptr(z_cont_next), _ptr(z_rst0),
            _ptr(out_q), _ptr(out_v), _ptr(out_anc), _ptr(out_prev_a),
            _ptr(out_ws), _ptr(out_frame), _ptr(out_ep), _ptr(out_xi_fric), _ptr(out_xi_enc),
            _ptr(out_xi_com), _ptr(out_xi_n), _ptr(out_z_next), _ptr(out_is_fresh),
            _ptr(out_term_b), _ptr(out_done_b), _ptr(out_frame_post), _ptr(out_cobs_dyn),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_rollout_step_select_fwd failed (CUDA error {rc})")

        ctx.set_materialize_grads(False)
        nd = [out_ws, out_frame, out_ep, out_xi_fric, out_xi_enc, out_xi_com, out_xi_n, out_is_fresh]
        if out_z_next is not None:
            nd.append(out_z_next)
        ctx.mark_non_differentiable(*nd)
        ctx.save_for_backward(out_done_b)
        ctx.engine = engine
        return (
            out_q, out_v, out_anc, out_prev_a,
            out_ws, out_frame, out_ep, out_xi_fric, out_xi_enc, out_xi_com, out_xi_n,
            out_z_next, out_is_fresh,
        )

    @staticmethod
    def backward(ctx, *grads):
        g_oq, g_ov, g_oanc, g_opa = grads[:4]
        (done_b,) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = done_b.shape[0]
        dev = done_b.device
        gq = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        gv = torch.empty((W, G1_NV), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        ganc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        ga = torch.empty((W, G1_NU), dtype=torch.float32, device=dev) if ctx.needs_input_grad[3] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_rollout_step_select_vjp(
            W, _ptr(done_b),
            _ptr(None if g_oq is None else g_oq.contiguous()),
            _ptr(None if g_ov is None else g_ov.contiguous()),
            _ptr(None if g_oanc is None else g_oanc.contiguous()),
            _ptr(None if g_opa is None else g_opa.contiguous()),
            _ptr(gq), _ptr(gv), _ptr(ganc), _ptr(ga), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_rollout_step_select_vjp failed (CUDA error {rc})")
        return (gq, gv, ganc, ga) + (None,) * 30


class _HistUpdateExtNoiseFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hist_in: torch.Tensor,
        proprio: torch.Tensor,
        p_noise: torch.Tensor | None,
        rst_hist: torch.Tensor,
        done_b: torch.Tensor,
        engine: "G1TaskEngine",
    ):
        h_c = hist_in.contiguous()
        p_c = proprio.contiguous()
        pn_c = None if p_noise is None else p_noise.contiguous()
        r_c = rst_hist.contiguous()
        d_c = done_b.contiguous()
        W = h_c.shape[0]
        dev = h_c.device
        h_out = torch.empty_like(h_c)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_hist_update_extnoise_fwd(
            W, _ptr(h_c), _ptr(p_c), _ptr(pn_c), _ptr(r_c), _ptr(d_c), _ptr(h_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_hist_update_extnoise_fwd failed (CUDA error {rc})")
        ctx.set_materialize_grads(False)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(d_c)
            ctx.engine = engine
        return h_out

    @staticmethod
    def backward(ctx, g_hist_out):
        if g_hist_out is None:
            return None, None, None, None, None, None
        (d_c,) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        gh_o = g_hist_out.contiguous()
        W = gh_o.shape[0]
        dev = gh_o.device
        gh_in = torch.empty((W, BM_HIST_LEN, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        gp = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_hist_update_extnoise_vjp(W, _ptr(gh_o), _ptr(d_c), _ptr(gh_in), _ptr(gp), st)
        if rc != 0:
            raise RuntimeError(f"g1_launch_hist_update_extnoise_vjp failed (CUDA error {rc})")
        return gh_in, gp, None, None, None, None


class _RolloutObjectiveFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        r_all: torch.Tensor,
        v2_all: torch.Tensor,
        v_rst: torch.Tensor,
        term_seq_b: torch.Tensor,
        done_seq_b: torch.Tensor,
        out_r_safe: torch.Tensor,
        out_v2_safe: torch.Tensor,
        gamma: float,
        mask_after_done: bool,
        v_bound: float,
        cend_seq_b: torch.Tensor | None,
        v_init: torch.Tensor | None,
        clip_end_pre: bool,
        engine: "G1TaskEngine",
    ):
        r_c = r_all.contiguous()
        v2_c = v2_all.contiguous()
        vr_c = v_rst.contiguous()
        ts_c = term_seq_b.contiguous()
        ds_c = done_seq_b.contiguous()
        H, W = r_c.shape
        dev = r_c.device
        out_total = torch.empty((W,), dtype=torch.float32, device=dev)
        out_wr = torch.empty((H, W), dtype=torch.float32, device=dev)
        out_wv = torch.empty((H, W), dtype=torch.float32, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if clip_end_pre:
            cs_c = None if cend_seq_b is None else cend_seq_b.contiguous()
            vi_c = None if v_init is None else v_init.contiguous()
            rc = engine._lib.g1_launch_rollout_objective_pre_fwd(
                H, W, float(gamma), int(mask_after_done), float(v_bound), 1,
                _ptr(r_c), _ptr(v2_c), _ptr(vr_c), _ptr(vi_c), _ptr(ts_c), _ptr(ds_c), _ptr(cs_c),
                _ptr(out_total), _ptr(out_r_safe), _ptr(out_v2_safe), _ptr(out_wr), _ptr(out_wv),
                st,
            )
        else:
            rc = engine._lib.g1_launch_rollout_objective_fwd(
                H, W, float(gamma), int(mask_after_done), float(v_bound),
                _ptr(r_c), _ptr(v2_c), _ptr(vr_c), _ptr(ts_c), _ptr(ds_c),
                _ptr(out_total), _ptr(out_r_safe), _ptr(out_v2_safe), _ptr(out_wr), _ptr(out_wv),
                st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_rollout_objective_fwd failed (CUDA error {rc})")
        loss_obj = -out_total.mean()
        ctx.save_for_backward(out_wr, out_wv)
        ctx.W = W
        ctx.engine = engine
        return loss_obj

    @staticmethod
    def backward(ctx, g_loss):
        out_wr, out_wv = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        H, W = out_wr.shape
        dev = out_wr.device
        gl_c = g_loss.contiguous().view(1)
        g_r = torch.empty((H, W), dtype=torch.float32, device=dev)
        g_v2 = torch.empty((H, W), dtype=torch.float32, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_rollout_objective_vjp(
            H * W, -1.0 / float(W), _ptr(gl_c), _ptr(out_wr), _ptr(out_wv), _ptr(g_r), _ptr(g_v2), st
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_rollout_objective_vjp failed (CUDA error {rc})")
        return g_r, g_v2, None, None, None, None, None, None, None, None, None, None, None, None


class _PackDecInFromBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z_t: torch.Tensor,
        hist_bf16: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
        out_dim: int,
        engine: "G1TaskEngine",
    ):
        z_c = z_t.contiguous()
        h_c = hist_bf16.contiguous()
        a_c = anc_cur.contiguous()
        n_c = None if anc_noise is None else anc_noise.contiguous()
        W = h_c.shape[0]
        dev = h_c.device
        out = torch.empty((W, int(out_dim)), dtype=torch.bfloat16, device=dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_pack_dec_in_from_bf16_fwd(
            W, int(out_dim), _ptr(z_c), _ptr(h_c), _ptr(a_c), _ptr(n_c),
            _ptr(out), _ptr(out_hbuf), _ptr(out_abuf), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_dec_in_from_bf16_fwd failed (CUDA error {rc})")
        ctx.hist_shape = h_c.shape
        ctx.engine = engine
        return out

    @staticmethod
    def backward(ctx, g_out):
        engine: G1TaskEngine = ctx.engine
        go_c = g_out.contiguous()
        W, out_dim = go_c.shape
        dev = go_c.device
        # Supports both full [W, 976] (hist at col 32) and compact [W, 936] (hist at col 0)!
        hist_col_off = 0 if out_dim == 936 else 32
        gh = torch.empty(ctx.hist_shape, dtype=torch.bfloat16, device=dev) if ctx.needs_input_grad[1] else None
        ga = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_pack_dec_in_from_bf16_vjp(
            W, int(out_dim), int(hist_col_off), _ptr(go_c), _ptr(gh), _ptr(ga), st
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_dec_in_from_bf16_vjp failed (CUDA error {rc})")
        return None, gh, ga, None, None, None, None, None


class _HistUpdateBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hist_in_bf16: torch.Tensor,
        proprio_f32: torch.Tensor,
        p_noise_f32: torch.Tensor | None,
        rst_hist_bf16: torch.Tensor,
        done_b: torch.Tensor,
        engine: "G1TaskEngine",
    ):
        h_c = hist_in_bf16.contiguous()
        p_c = proprio_f32.contiguous()
        pn_c = None if p_noise_f32 is None else p_noise_f32.contiguous()
        r_c = rst_hist_bf16.contiguous()
        d_c = done_b.contiguous()
        W = h_c.shape[0]
        dev = h_c.device
        h_out = torch.empty_like(h_c)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_hist_update_bf16_fwd(
            W, _ptr(h_c), _ptr(p_c), _ptr(pn_c), _ptr(r_c), _ptr(d_c), _ptr(h_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_hist_update_bf16_fwd failed (CUDA error {rc})")
        ctx.set_materialize_grads(False)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(d_c)
            ctx.engine = engine
        return h_out

    @staticmethod
    def backward(ctx, g_hist_out):
        if g_hist_out is None:
            return None, None, None, None, None, None
        (d_c,) = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        gh_o = g_hist_out.contiguous()
        W = gh_o.shape[0]
        dev = gh_o.device
        gh_in = torch.empty((W, BM_HIST_LEN, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev) if ctx.needs_input_grad[0] else None
        gp = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = engine._lib.g1_launch_hist_update_bf16_vjp(W, _ptr(gh_o), _ptr(d_c), _ptr(gh_in), _ptr(gp), st)
        if rc != 0:
            raise RuntimeError(f"g1_launch_hist_update_bf16_vjp failed (CUDA error {rc})")
        return gh_in, gp, None, None, None, None


class _ActionToCtrlFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a_pi_bf16: torch.Tensor,
        act_noise: torch.Tensor | None,
        delta_t: torch.Tensor | None,
        grad_seed: torch.Tensor | None,
        frame_cur_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        ref_qpos: torch.Tensor,
        out_api_buf: torch.Tensor,
        out_delta_grad_t: torch.Tensor | None,
        g_work_tmp: torch.Tensor,
        probe_acc: torch.Tensor | None,
        kappa: float,
        engine: "G1TaskEngine",
    ):
        api_c = a_pi_bf16.contiguous()
        an_c = None if act_noise is None else act_noise.contiguous()
        dt_c = None if delta_t is None else delta_t.contiguous()
        fc_c = frame_cur_i32.contiguous()
        W = api_c.shape[0]
        dev = api_c.device
        out_a_exec = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        out_ctrl = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        out_f_next = torch.empty((W,), dtype=torch.int32, device=dev)
        d_bm_ptr = int(engine._d_bm_ptr)
        res_act = int(engine.residual_action)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if ref_qpos.shape[-1] == 71:
            is_fp16 = 1 if ref_qpos.dtype == torch.float16 else 0
            rc = engine._raw_lib.g1_launch_bones_action_to_ctrl_fwd(
                ctypes.c_void_p(d_bm_ptr),
                W, res_act, is_fp16, _ptr(api_c), _ptr(an_c), _ptr(dt_c),
                _ptr(fc_c), _ptr(ref_last_i32), _ptr(ref_qpos),
                _ptr(out_api_buf), _ptr(out_a_exec), _ptr(out_ctrl), _ptr(out_f_next), st,
            )
        else:
            rc = engine._raw_lib.g1_launch_action_to_ctrl_fwd(
                ctypes.c_void_p(d_bm_ptr),
                W, res_act, _ptr(api_c), _ptr(an_c), _ptr(dt_c),
                _ptr(fc_c), _ptr(ref_last_i32), _ptr(ref_qpos),
                _ptr(out_api_buf), _ptr(out_a_exec), _ptr(out_ctrl), _ptr(out_f_next), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_action_to_ctrl_fwd failed (CUDA error {rc})")
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(out_f_next)
        ctx.save_for_backward(out_a_exec, out_f_next, ref_qpos)
        ctx.out_delta_grad_t = out_delta_grad_t
        ctx.g_work_tmp = g_work_tmp
        ctx.probe_acc = probe_acc
        ctx.kappa = float(kappa)
        ctx.engine = engine
        ctx.d_bm_ptr = d_bm_ptr
        ctx.residual_action = res_act
        return out_a_exec, out_ctrl, out_f_next

    @staticmethod
    def backward(ctx, g_a_exec, g_ctrl, _g_fn):
        a_exec, f_next, ref_qpos = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        W = a_exec.shape[0]
        dev = a_exec.device
        g_api_bf16 = torch.empty((W, G1_NU), dtype=torch.bfloat16, device=dev)
        d_grad_buf = ctx.out_delta_grad_t
        return_delta_grad = False
        if d_grad_buf is None:
            d_grad_buf = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
            return_delta_grad = bool(ctx.needs_input_grad[2])
        scratch = engine._get_mclip_scratch(W, dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if ref_qpos.shape[-1] == 71:
            is_fp16 = 1 if ref_qpos.dtype == torch.float16 else 0
            rc = engine._raw_lib.g1_launch_bones_action_to_ctrl_vjp(
                ctypes.c_void_p(ctx.d_bm_ptr),
                W, ctx.residual_action, is_fp16, ctx.kappa,
                _ptr(a_exec), _ptr(f_next), _ptr(ref_qpos),
                _ptr(None if g_ctrl is None else g_ctrl.contiguous()),
                _ptr(None if g_a_exec is None else g_a_exec.contiguous()),
                _ptr(d_grad_buf), _ptr(ctx.g_work_tmp), _ptr(scratch),
                _ptr(ctx.probe_acc), _ptr(g_api_bf16), st,
            )
        else:
            rc = engine._raw_lib.g1_launch_action_to_ctrl_vjp(
                ctypes.c_void_p(ctx.d_bm_ptr),
                W, ctx.residual_action, ctx.kappa,
                _ptr(a_exec), _ptr(f_next), _ptr(ref_qpos),
                _ptr(None if g_ctrl is None else g_ctrl.contiguous()),
                _ptr(None if g_a_exec is None else g_a_exec.contiguous()),
                _ptr(d_grad_buf), _ptr(ctx.g_work_tmp), _ptr(scratch),
                _ptr(ctx.probe_acc), _ptr(g_api_bf16), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_action_to_ctrl_vjp failed (CUDA error {rc})")
        g_api_ret = g_api_bf16 if ctx.needs_input_grad[0] else None
        g_delta_ret = d_grad_buf if return_delta_grad else None
        return (g_api_ret, None, g_delta_ret) + (None,) * 10


class _PackCobsNormCompact112Fn(torch.autograd.Function):
    """Forward produces [N, 832] BF16; Backward accepts compact [N, 112] BF16 (86.5% smaller dx GEMM!)."""

    @staticmethod
    def forward(
        ctx,
        prop: torch.Tensor,
        anc: torch.Tensor,
        rerr: torch.Tensor,
        xi_n: torch.Tensor,
        frames_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
        out_dim: int,
        engine: "G1TaskEngine",
    ):
        p_c = prop.contiguous()
        a_c = anc.contiguous()
        r_c = rerr.contiguous()
        x_c = xi_n.contiguous()
        f_c = frames_i32.contiguous()
        N = p_c.shape[0]
        dev = p_c.device
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        out_x = torch.empty((N, int(out_dim)), dtype=torch.bfloat16, device=dev)
        out_m = torch.empty((N, 4), dtype=torch.int32, device=dev) if need_grad else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if goal_feat.shape[-1] == 71:
            is_fp16 = 1 if goal_feat.dtype == torch.float16 else 0
            rc = engine._lib.g1_launch_bones_pack_cobs_norm_bf16_fwd(
                N, int(out_dim), is_fp16, _ptr(p_c), _ptr(a_c), _ptr(r_c), _ptr(x_c),
                _ptr(f_c), _ptr(ref_last_i32), _ptr(goal_feat), _ptr(cnorm_mean), _ptr(cnorm_var),
                _ptr(out_x), _ptr(out_m), st,
            )
        else:
            rc = engine._lib.g1_launch_pack_cobs_norm_bf16_fwd(
                N, int(out_dim), _ptr(p_c), _ptr(a_c), _ptr(r_c), _ptr(x_c),
                _ptr(f_c), _ptr(ref_last_i32), _ptr(goal_feat), _ptr(cnorm_mean), _ptr(cnorm_var),
                _ptr(out_x), _ptr(out_m), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_cobs_norm_bf16_fwd failed (CUDA error {rc})")
        if need_grad:
            ctx.save_for_backward(out_m, cnorm_var)
            ctx.engine = engine
        return out_x

    @staticmethod
    def backward(ctx, g_x112):
        out_m, cnorm_var = ctx.saved_tensors
        engine: G1TaskEngine = ctx.engine
        go_c = g_x112.contiguous()
        N, D = go_c.shape
        dev = go_c.device
        gp = torch.empty((N, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        ga = torch.empty((N, BM_ANCHOR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        gr = torch.empty((N, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if D == 112:
            rc = engine._lib.g1_launch_pack_cobs_norm_bf16_vjp112(
                N, _ptr(go_c), _ptr(out_m), _ptr(cnorm_var), _ptr(gp), _ptr(ga), _ptr(gr), st
            )
        else:
            rc = engine._lib.g1_launch_pack_cobs_norm_bf16_vjp(
                N, D, _ptr(go_c), _ptr(out_m), _ptr(cnorm_var), _ptr(gp), _ptr(ga), _ptr(gr), st
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_cobs_norm_bf16_vjp failed (CUDA error {rc})")
        return gp, ga, gr, None, None, None, None, None, None, None, None


# ============================================================================
# MAIN ENGINE CLASS
# ============================================================================

class G1TaskEngine:
    """Unified zero-sync PyTorch CUDA engine for G1 physics, kinematics, and BeyondMimic task ops."""

    def __init__(
        self,
        num_envs: int,
        *,
        max_horizon: int = 32,
        substeps: int = 4,
        dt: float = 0.005,
        max_iterations: int = 12,
        solver_tol: float = 1e-4,
        floor_friction: float = 1.0,
        use_implicit_stiffness: bool = True,
        warm_start: bool = True,
        enable_gravity: bool = True,
        clamp_mode: int = 1,
        clamp_soft: float = 0.2,
        grad_decay: float = 1.0,
        impulse_clip: float = 0.0,
        allow_nonconv: bool = False,
        fwd_wpb: int = 2,
        adj_wpb: int = 2,
        # Task hyperparameters (matching NablaMimic defaults)
        control_dt: float = 0.02,
        term_height: float = 0.25,
        term_tilt: float = 0.80,
        tp_w: float = 2.0,
        tp_dz0: float = 0.08,
        tp_dtilt0: float = 0.10,
        residual_action: bool = True,
        action_rate_setpoint: bool = True,
        w_action_rate: float = -0.1,
        w_action_acc: float = 0.0,
        sharp_body_frac: float = 0.0,
        anchor_pelvis: bool = False,
        max_mclip_rows: int | None = None,
        device: str | torch.device = "cuda:0",
        model_path: str | Path | None = None,
        model_bytes: bytes | None = None,
        so_path: str | Path | None = None,
        q0: np.ndarray | torch.Tensor | None = None,
        action_scale: np.ndarray | torch.Tensor | None = None,
        soft_lo: np.ndarray | torch.Tensor | None = None,
        soft_hi: np.ndarray | torch.Tensor | None = None,
        ctrl_lo: np.ndarray | torch.Tensor | None = None,
        ctrl_hi: np.ndarray | torch.Tensor | None = None,
    ):
        self.num_envs = int(num_envs)
        self.max_horizon = int(max_horizon)
        self.substeps = int(substeps)
        self.dt = float(dt)
        self.max_iterations = int(max_iterations)
        self.solver_tol = float(solver_tol)
        self.floor_friction = float(floor_friction)
        self.use_implicit_stiffness = bool(use_implicit_stiffness)
        self.warm_start = bool(warm_start)
        self.enable_gravity = bool(enable_gravity)
        self.clamp_mode = int(clamp_mode)
        self.clamp_soft = float(clamp_soft)
        self.grad_decay = float(grad_decay)
        self.impulse_clip = float(impulse_clip)
        self.allow_nonconv = bool(allow_nonconv)
        self.fwd_wpb = int(fwd_wpb)
        self.adj_wpb = int(adj_wpb)

        self.control_dt = float(control_dt)
        self.term_height = float(term_height)
        self.term_tilt = float(term_tilt)
        self.tp_w = float(tp_w)
        self.tp_dz0 = float(tp_dz0)
        self.tp_dtilt0 = float(tp_dtilt0)
        self.residual_action = bool(residual_action)
        self.action_rate_setpoint = bool(action_rate_setpoint)
        self.w_action_rate = float(w_action_rate)
        self.w_action_acc = float(w_action_acc)
        self.sharp_body_frac = float(sharp_body_frac)
        self.anchor_pelvis = bool(anchor_pelvis)

        self._handle: int = 0
        self._d_model_ptr: int = 0
        self._d_bm_ptr: int = 0
        self._stats_counters: torch.Tensor | None = None
        self._kp_scale: torch.Tensor | None = None
        self._kd_scale: torch.Tensor | None = None
        self._mass_add: torch.Tensor | None = None

        self.device = torch.device(device)
        dev_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", dev_idx)

        self.so_path = _resolve_task_so(self.device, so_path=so_path)
        self._raw_lib = _load_task_lib(self.so_path)
        self._lib = _EngineBoundLib(self._raw_lib, self)

        if model_bytes is not None:
            raw_bytes = bytes(model_bytes)
        else:
            m_path = Path(model_path or DEFAULT_NABLA_BAKED).resolve()
            raw_bytes = m_path.read_bytes()
        vecs = _extract_robot_vectors_from_baked(raw_bytes)

        def _override(name: str, val: np.ndarray | torch.Tensor | None) -> np.ndarray:
            if val is None:
                return vecs[name]
            arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            arr = arr.astype(np.float32).reshape(-1)
            if arr.shape != (G1_NU,):
                raise ValueError(f"{name} must have shape ({G1_NU},), got {arr.shape}")
            return arr

        q0_np = _override("q0", q0)
        scale_np = _override("action_scale", action_scale)
        slo_np = _override("soft_lo", soft_lo)
        shi_np = _override("soft_hi", soft_hi)
        clo_np = _override("ctrl_lo", ctrl_lo)
        chi_np = _override("ctrl_hi", ctrl_hi)

        # Create isolated per-instance GPU engine handle (stably sorts pts[] by body_idx; ZERO globals!)
        c_struct = _BMTaskConsts()
        for i in range(G1_NU):
            c_struct.q0[i] = float(q0_np[i])
            c_struct.action_scale[i] = float(scale_np[i])
            c_struct.soft_lo[i] = float(slo_np[i])
            c_struct.soft_hi[i] = float(shi_np[i])
            c_struct.ctrl_lo[i] = float(clo_np[i])
            c_struct.ctrl_hi[i] = float(chi_np[i])

        with torch.cuda.device(dev_idx):
            buf = (ctypes.c_char * len(raw_bytes)).from_buffer_copy(raw_bytes)
            h = self._raw_lib.g1_engine_create(ctypes.byref(buf), ctypes.byref(c_struct), int(dev_idx))
            if not h:
                raise RuntimeError(f"g1_engine_create failed on cuda:{dev_idx}")
            self._handle = int(h)
            self._d_model_ptr = int(self._raw_lib.g1_engine_model_ptr(ctypes.c_void_p(self._handle)))
            self._d_bm_ptr = int(self._raw_lib.g1_engine_bm_ptr(ctypes.c_void_p(self._handle)))
            self.model_hash = int(self._raw_lib.g1_engine_model_hash(ctypes.c_void_p(self._handle)))

        self.tape_bytes_per_substep = int(self._raw_lib.g1_tape_bytes_per_substep())
        assert self.tape_bytes_per_substep == G1_TAPE_BYTES
        self.model_sha256 = hashlib.sha256(raw_bytes).hexdigest()[:16]

        # Resident robot constant tensors on device
        self.q0 = torch.from_numpy(q0_np).to(self.device)
        self.action_scale = torch.from_numpy(scale_np).to(self.device)
        self.soft_lo = torch.from_numpy(slo_np).to(self.device)
        self.soft_hi = torch.from_numpy(shi_np).to(self.device)
        self.ctrl_lo = torch.from_numpy(clo_np).to(self.device)
        self.ctrl_hi = torch.from_numpy(chi_np).to(self.device)

        # Resident CUDA-Graph-safe tape ring & scratch buffers (ZERO allocs inside graphs!)
        self.tape_ring = (
            torch.empty(
                (self.max_horizon, self.substeps, self.num_envs, G1_TAPE_BYTES),
                dtype=torch.uint8,
                device=self.device,
            )
            if self.max_horizon > 0
            else None
        )
        self._adj_failed_buf = torch.zeros((max(self.num_envs, 1),), dtype=torch.uint8, device=self.device)
        self._scom_scratch = torch.empty((self.num_envs, G1_NUM_LINKS, 3), dtype=torch.float32, device=self.device)
        self._gq_tot_scratch = torch.empty((self.num_envs, G1_NQ), dtype=torch.float32, device=self.device)
        self._gv_tot_scratch = torch.empty((self.num_envs, G1_NV), dtype=torch.float32, device=self.device)
        self._g_xpos_zero = torch.zeros((self.num_envs, G1_NUM_LINKS, 3), dtype=torch.float32, device=self.device)
        self._g_xquat_zero = torch.zeros((self.num_envs, G1_NUM_LINKS, 4), dtype=torch.float32, device=self.device)
        self._g_cvel_zero = torch.zeros((self.num_envs, G1_NUM_LINKS, 6), dtype=torch.float32, device=self.device)
        self._g_scom_zero = torch.zeros((self.num_envs, G1_NUM_LINKS, 3), dtype=torch.float32, device=self.device)

        self._mclip_max_rows = int(max_mclip_rows) if max_mclip_rows is not None else max(self.num_envs, 64 * self.num_envs)
        mclip_bytes = int(self._raw_lib.g1_median_clip_scratch_bytes(self._mclip_max_rows))
        self._mclip_scratch = torch.empty((mclip_bytes,), dtype=torch.uint8, device=self.device)
        self._step_counter_dev = torch.zeros((1,), dtype=torch.int32, device=self.device)

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            self._d_model_ptr = 0
            self._d_bm_ptr = 0
            try:
                self._raw_lib.g1_engine_destroy(ctypes.c_void_p(h))
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    @property
    def last_adj_failed(self) -> torch.Tensor:
        """Per-world uint8 flag written by the most recent adjoint launch (1 = bit-8/bit-9 fail-closed)."""
        return self._adj_failed_buf

    def enable_stats(self) -> torch.Tensor:
        """Enable optional GPU atomic audit counters [nonconv, failed, con_overflow, substeps]."""
        if self._stats_counters is None:
            self._stats_counters = torch.zeros((4,), dtype=torch.int32, device=self.device)
        else:
            self._stats_counters.zero_()
        return self._stats_counters

    def disable_stats(self) -> None:
        self._stats_counters = None

    def reset_stats(self) -> None:
        if self._stats_counters is not None:
            self._stats_counters.zero_()

    def read_stats(self) -> dict[str, int]:
        if self._stats_counters is None:
            return {"nonconv": 0, "failed": 0, "con_overflow": 0, "substeps": 0}
        v = self._stats_counters.detach().cpu().to(torch.int64).tolist()
        return {
            "nonconv": int(v[0] & 0xFFFFFFFF),
            "failed": int(v[1] & 0xFFFFFFFF),
            "con_overflow": int(v[2] & 0xFFFFFFFF),
            "substeps": int(v[3] & 0xFFFFFFFF),
        }

    def set_kp_scale(self, kp_scale: torch.Tensor | None) -> None:
        self._kp_scale = None if kp_scale is None else kp_scale.to(device=self.device, dtype=torch.float32).contiguous()

    def set_kd_scale(self, kd_scale: torch.Tensor | None) -> None:
        self._kd_scale = None if kd_scale is None else kd_scale.to(device=self.device, dtype=torch.float32).contiguous()

    def set_torso_mass_add(self, mass_add: torch.Tensor | None) -> None:
        self._mass_add = None if mass_add is None else mass_add.to(device=self.device, dtype=torch.float32).contiguous()

    # ------------------------------------------------------------------ internal config / scratch helpers
    def _get_adj_failed_ptr(self, W: int) -> int:
        if W > self._adj_failed_buf.shape[0]:
            self._adj_failed_buf = torch.zeros((int(W),), dtype=torch.uint8, device=self.device)
        return int(self._adj_failed_buf.data_ptr())

    def _snapshot_adj_params(self) -> dict[str, Any]:
        return dict(
            substeps=int(self.substeps),
            clamp_mode=int(self.clamp_mode),
            use_implicit_stiffness=int(self.use_implicit_stiffness),
            clamp_soft=float(self.clamp_soft),
            grad_decay=float(self.grad_decay),
            impulse_clip=float(self.impulse_clip),
            dt=float(self.dt),
            floor_friction=float(self.floor_friction),
            enable_gravity=int(self.enable_gravity),
            allow_nonconv=int(self.allow_nonconv),
            adj_wpb=int(self.adj_wpb),
            model=int(self._d_model_ptr),
            kp_scale_ptr=0 if self._kp_scale is None else int(self._kp_scale.data_ptr()),
            kd_scale_ptr=0 if self._kd_scale is None else int(self._kd_scale.data_ptr()),
            mass_add_ptr=0 if self._mass_add is None else int(self._mass_add.data_ptr()),
        )

    def _make_adj_cfg_from_snap(
        self, W: int, snap: dict[str, Any], *, adj_failed_ptr: int | None = None
    ) -> _G1AdjConfig:
        af_ptr = self._get_adj_failed_ptr(W) if adj_failed_ptr is None else int(adj_failed_ptr)
        return _G1AdjConfig(
            num_worlds=int(W),
            substeps=snap["substeps"],
            clamp_mode=snap["clamp_mode"],
            use_implicit_stiffness=snap["use_implicit_stiffness"],
            clamp_soft=snap["clamp_soft"],
            grad_decay=snap["grad_decay"],
            impulse_clip=snap["impulse_clip"],
            dt=snap["dt"],
            floor_friction=snap["floor_friction"],
            enable_gravity=snap["enable_gravity"],
            _pad0=0,
            allow_nonconv=snap["allow_nonconv"],
            model=ctypes.c_void_p(snap["model"]),
            adj_failed_out=ctypes.c_void_p(af_ptr),
            kp_scale_buf=ctypes.c_void_p(snap["kp_scale_ptr"]),
            kd_scale_buf=ctypes.c_void_p(snap["kd_scale_ptr"]),
            mass_add_buf=ctypes.c_void_p(snap["mass_add_ptr"]),
            _dr_pad0=ctypes.c_void_p(0),
        )

    def _snapshot_task_params(self) -> dict[str, Any]:
        return dict(
            dt=float(self.control_dt),
            term_height=float(self.term_height),
            term_tilt=float(self.term_tilt),
            tp_w=float(self.tp_w),
            tp_dz0=float(self.tp_dz0),
            tp_dtilt0=float(self.tp_dtilt0),
            residual_action=int(self.residual_action),
            action_rate_setpoint=int(self.action_rate_setpoint),
            w_action_rate=float(self.w_action_rate),
            w_action_acc=float(self.w_action_acc),
            sharp_body_frac=float(self.sharp_body_frac),
            anchor_pelvis=int(self.anchor_pelvis),
            model=int(self._d_model_ptr),
            bm=int(self._d_bm_ptr),
        )

    def _make_task_cfg_from_snap(
        self,
        snap: dict[str, Any],
        *,
        prev2_action: torch.Tensor | None = None,
        gprev2_action: torch.Tensor | None = None,
        ctrl_delay_prev: torch.Tensor | None = None,
        ctrl_delay_d: torch.Tensor | None = None,
    ) -> _BMTaskCfg:
        return _BMTaskCfg(
            dt=snap["dt"],
            term_height=snap["term_height"],
            term_tilt=snap["term_tilt"],
            tp_w=snap["tp_w"],
            tp_dz0=snap["tp_dz0"],
            tp_dtilt0=snap["tp_dtilt0"],
            residual_action=snap["residual_action"],
            action_rate_setpoint=snap["action_rate_setpoint"],
            w_action_rate=snap["w_action_rate"],
            w_action_acc=snap["w_action_acc"],
            anchor_pelvis=snap["anchor_pelvis"],
            sharp_body_frac=snap["sharp_body_frac"],
            prev2_action=_ptr(prev2_action),
            gprev2_action=_ptr(gprev2_action),
            model=ctypes.c_void_p(snap["model"]),
            bm=ctypes.c_void_p(snap["bm"]),
            ctrl_delay_prev=_ptr(ctrl_delay_prev),
            ctrl_delay_d=_ptr(ctrl_delay_d),
        )

    def _make_sim_cfg(self, W: int, *, record_tape: bool) -> _G1SimConfig:
        return _G1SimConfig(
            num_worlds=int(W),
            substeps=self.substeps,
            max_iterations=self.max_iterations,
            use_implicit_stiffness=int(self.use_implicit_stiffness),
            warm_start=int(self.warm_start),
            enable_gravity=int(self.enable_gravity),
            record_tape=int(record_tape),
            _pad0=0,
            dt=self.dt,
            solver_tol=self.solver_tol,
            floor_friction=self.floor_friction,
            _pad1=0.0,
            model=ctypes.c_void_p(self._d_model_ptr),
            stats_counters=_ptr(self._stats_counters),
            kp_scale_buf=_ptr(self._kp_scale),
            kd_scale_buf=_ptr(self._kd_scale),
            mass_add_buf=_ptr(self._mass_add),
            _dr_pad0=ctypes.c_void_p(0),
        )

    def _make_adj_cfg(self, W: int) -> _G1AdjConfig:
        return _G1AdjConfig(
            num_worlds=int(W),
            substeps=self.substeps,
            clamp_mode=self.clamp_mode,
            use_implicit_stiffness=int(self.use_implicit_stiffness),
            clamp_soft=self.clamp_soft,
            grad_decay=self.grad_decay,
            impulse_clip=self.impulse_clip,
            dt=self.dt,
            floor_friction=self.floor_friction,
            enable_gravity=int(self.enable_gravity),
            _pad0=0,
            allow_nonconv=int(self.allow_nonconv),
            model=ctypes.c_void_p(self._d_model_ptr),
            adj_failed_out=ctypes.c_void_p(self._get_adj_failed_ptr(W)),
            kp_scale_buf=_ptr(self._kp_scale),
            kd_scale_buf=_ptr(self._kd_scale),
            mass_add_buf=_ptr(self._mass_add),
            _dr_pad0=ctypes.c_void_p(0),
        )

    def _make_task_cfg(
        self,
        *,
        prev2_action: torch.Tensor | None = None,
        gprev2_action: torch.Tensor | None = None,
        ctrl_delay_prev: torch.Tensor | None = None,
        ctrl_delay_d: torch.Tensor | None = None,
    ) -> _BMTaskCfg:
        return _BMTaskCfg(
            dt=self.control_dt,
            term_height=self.term_height,
            term_tilt=self.term_tilt,
            tp_w=self.tp_w,
            tp_dz0=self.tp_dz0,
            tp_dtilt0=self.tp_dtilt0,
            residual_action=int(self.residual_action),
            action_rate_setpoint=int(self.action_rate_setpoint),
            w_action_rate=self.w_action_rate,
            w_action_acc=self.w_action_acc,
            anchor_pelvis=int(self.anchor_pelvis),
            sharp_body_frac=float(self.sharp_body_frac),
            prev2_action=_ptr(prev2_action),
            gprev2_action=_ptr(gprev2_action),
            model=ctypes.c_void_p(self._d_model_ptr),
            bm=ctypes.c_void_p(self._d_bm_ptr),
            ctrl_delay_prev=_ptr(ctrl_delay_prev),
            ctrl_delay_d=_ptr(ctrl_delay_d),
        )

    def _get_tape_buf(self, W: int, slot: int, dev: torch.device) -> torch.Tensor:
        if slot >= 0:
            if self.tape_ring is None or slot >= self.max_horizon:
                raise IndexError(f"tape_ring slot {slot} out of range [0, {self.max_horizon})")
            if W <= self.num_envs:
                if W == self.num_envs:
                    return self.tape_ring[slot]
                # Contiguous sub-view of preallocated resident slot (zero allocation!)
                nbytes = self.substeps * W * G1_TAPE_BYTES
                return self.tape_ring[slot].view(-1)[:nbytes].view(self.substeps, W, G1_TAPE_BYTES)
        return torch.empty((self.substeps, W, G1_TAPE_BYTES), dtype=torch.uint8, device=dev)

    def _get_scom_scratch(self, W: int, dev: torch.device) -> torch.Tensor:
        if W <= self.num_envs and dev == self.device:
            return self._scom_scratch[:W]
        return torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)

    def _get_adj_tot_scratch(self, W: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if W <= self.num_envs and dev == self.device:
            return self._gq_tot_scratch[:W], self._gv_tot_scratch[:W]
        return (
            torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
        )

    def _get_zero_buf(self, attr: str, shape: tuple[int, ...], dev: torch.device) -> torch.Tensor:
        W = shape[0]
        if W <= self.num_envs and dev == self.device:
            return getattr(self, attr)[:W]
        return torch.zeros(shape, dtype=torch.float32, device=dev)

    def _get_mclip_scratch(self, N: int, dev: torch.device) -> torch.Tensor:
        if N <= self._mclip_max_rows and dev == self.device:
            return self._mclip_scratch
        req = int(self._lib.g1_median_clip_scratch_bytes(N))
        return torch.empty((req,), dtype=torch.uint8, device=dev)

    # ------------------------------------------------------------------ public API
    def warmup(self) -> None:
        """Run 1 eager fwd+bwd pass outside CUDA graph capture to trigger cudaFuncSetAttribute."""
        W = min(self.num_envs, 32)
        dev = self.device
        q = torch.zeros((W, G1_NQ), dtype=torch.float32, device=dev)
        q[:, 2] = 0.78
        q[:, 6] = 1.0  # identity quat xyzw
        q[:, 7:] = self.q0.unsqueeze(0)
        q.requires_grad_(True)
        v = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev, requires_grad=True)
        ws = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        a = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev, requires_grad=True)
        pa = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev, requires_grad=True)
        fr = torch.ones((W,), dtype=torch.float32, device=dev)
        cm = torch.zeros((W, 3), dtype=torch.float32, device=dev)
        eb = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)

        ctrl = self.ctrl_of(a, self.q0)
        ctrl_c = self.clip_rows_to_median(ctrl, kappa=3.0)
        slot = 0 if self.max_horizon > 0 else -1
        q2, v2, _ws2, xp, xq, cv = self.step_kin_diff(q, v, ws, ctrl_c, fr, cm, slot=slot)

        ref_bp = torch.zeros((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        ref_bq = torch.zeros((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
        ref_bq[..., 0] = 1.0
        ref_bl = torch.zeros((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        ref_ba = torch.zeros((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        fresh = torch.zeros((W,), dtype=torch.uint8, device=dev)
        rew, tp, _term, prop, anc, rerr = self.bm_obs_rew_diff(
            q2, v2, xp, xq, cv, a, pa, eb,
            q.detach(), q.detach(), self.q0.unsqueeze(0).expand(W, -1),
            ref_bp, ref_bq, ref_bl, ref_ba, fresh,
        )
        hist = torch.zeros((W, BM_HIST_LEN, BM_PROPRIO_DIM), dtype=torch.float32, device=dev, requires_grad=True)
        done = torch.zeros((W,), dtype=torch.float32, device=dev)
        hist2 = self.hist_update_diff(hist, prop, hist.detach(), done, enable_noise=False)
        loss = rew.sum() + tp.sum() + prop.sum() + anc.sum() + rerr.sum() + hist2.sum()
        loss.backward()
        torch.cuda.current_stream(dev).synchronize()

    def step_kin_diff(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        ws_in: torch.Tensor | None,
        ctrl: torch.Tensor,
        friction: torch.Tensor | None,
        com: torch.Tensor | None,
        slot: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable physics step + 32-link kinematics.

        Use ``slot >= 0`` for zero-alloc resident tape_ring (CUDA Graph BPTT) or ``slot == -1``
        for dynamically allocated scratch tape (e.g. GSAC).
        Returns ``(q_next, v_next, ws_out, xpos, xquat_wxyz, cvel)``.
        """
        return _StepKinDiffFn.apply(q, v, ws_in, ctrl, friction, com, self, int(slot))

    def step_kin_notape(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        ws_in: torch.Tensor | None,
        ctrl: torch.Tensor,
        friction: torch.Tensor | None,
        com: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Non-differentiable physics step + 32-link kinematics (no tape, for collector / eval)."""
        q_c = q.detach().contiguous()
        v_c = v.detach().contiguous()
        ws_c = None if ws_in is None else ws_in.detach().contiguous()
        u_c = ctrl.detach().contiguous()
        fr_c = None if friction is None else friction.detach().contiguous()
        cm_c = None if com is None else com.detach().contiguous()

        W = q_c.shape[0]
        dev = q_c.device
        q_out = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        v_out = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        ws_out = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
        cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
        scom = self._get_scom_scratch(W, dev)

        cfg = self._make_sim_cfg(W, record_tape=False)
        clear_ws = 1 if ws_c is None else 0
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = self._lib.g1_launch_step_kin_fwd(
            ctypes.byref(cfg),
            _ptr(q_c), _ptr(v_c), _ptr(ws_c), _ptr(u_c), _ptr(fr_c), _ptr(cm_c),
            ctypes.c_void_p(0),
            _ptr(q_out), _ptr(v_out), _ptr(ws_out),
            clear_ws, ctypes.c_void_p(0), ctypes.c_void_p(0), int(self.fwd_wpb),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_step_kin_fwd(notape) failed (CUDA error {rc})")
        return q_out, v_out, ws_out, xpos, xquat, cvel

    def kin_fwd(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        com: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Non-differentiable 32-link kinematics -> (xpos, xquat_wxyz, cvel)."""
        q_c = q.detach().contiguous()
        v_c = v.detach().contiguous()
        cm_c = None if com is None else com.detach().contiguous()
        W = q_c.shape[0]
        dev = q_c.device
        xpos = torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev)
        xquat = torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev)
        cvel = torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev)
        scom = self._get_scom_scratch(W, dev)
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        rc = self._lib.g1_launch_kin_fwd(
            W, _ptr(q_c), _ptr(v_c), _ptr(cm_c),
            _ptr(xpos), _ptr(xquat), _ptr(cvel), _ptr(scom), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_kin_fwd failed (CUDA error {rc})")
        return xpos, xquat, cvel

    def kin_diff(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        com: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable 32-link kinematics -> (xpos, xquat_wxyz, cvel)."""
        return _KinDiffFn.apply(q, v, com, self)

    def bm_obs_rew_diff(
        self,
        q_next: torch.Tensor,
        v_next: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        cvel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        enc_bias: torch.Tensor | None,
        ref_qpos_cur: torch.Tensor,
        ref_qpos_prev: torch.Tensor,
        ref_qpos_next_base: torch.Tensor | None,
        ref_body_pos: torch.Tensor,
        ref_body_quat_wxyz: torch.Tensor,
        ref_body_lin: torch.Tensor,
        ref_body_ang: torch.Tensor,
        is_fresh: torch.Tensor | None,
        return_terms: bool = False,
        *,
        prev2_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Differentiable fused BeyondMimic reward, term_pen, terminated, proprio, anchor_rel, root_err."""
        return _BMObsRewDiffFn.apply(
            q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action, enc_bias,
            ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
            ref_body_pos, ref_body_quat_wxyz, ref_body_lin, ref_body_ang, is_fresh,
            self, bool(return_terms), prev2_action,
        )

    def bm_obs_rew_notape(
        self,
        q_next: torch.Tensor,
        v_next: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        cvel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        enc_bias: torch.Tensor | None,
        ref_qpos_cur: torch.Tensor,
        ref_qpos_prev: torch.Tensor,
        ref_qpos_next_base: torch.Tensor | None,
        ref_body_pos: torch.Tensor,
        ref_body_quat_wxyz: torch.Tensor,
        ref_body_lin: torch.Tensor,
        ref_body_ang: torch.Tensor,
        is_fresh: torch.Tensor | None,
        return_terms: bool = False,
        *,
        prev2_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Non-differentiable fused BeyondMimic reward & observations (collector / eval)."""
        with torch.no_grad():
            return self.bm_obs_rew_diff(
                q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action, enc_bias,
                ref_qpos_cur, ref_qpos_prev, ref_qpos_next_base,
                ref_body_pos, ref_body_quat_wxyz, ref_body_lin, ref_body_ang, is_fresh,
                return_terms=return_terms, prev2_action=prev2_action,
            )

    def clip_rows_to_median(
        self,
        x: torch.Tensor,
        kappa: float = 3.0,
        probe: torch.Tensor | None = None,
        *,
        avg_even: bool = False,
    ) -> torch.Tensor:
        """Identity forward; zero-sync CUDA median-relative per-row gradient clip in backward.

        ``probe``: optional ``(2,)`` CUDA float32 tensor. If ``probe.requires_grad`` is True,
        ``[frac_clipped, frac_norm_removed]`` is returned as ``probe.grad`` (matching JAX NablaMimic);
        otherwise it is accumulated in-place into ``probe`` on device with zero allocations.
        """
        return _ClipRowsToMedianFn.apply(x, probe, self, float(kappa), bool(avg_even))

    def median_clip_inplace(
        self,
        g: torch.Tensor,
        kappa: float = 3.0,
        stats_out: torch.Tensor | None = None,
        *,
        accumulate_stats: bool = False,
        avg_even: bool = False,
    ) -> torch.Tensor:
        """Zero-sync in-place GPU median-relative row clipping on ``g`` of shape ``(..., D)``.

        Zeroes non-finite entries in ``g``, computes exact median row L2 norm over live rows
        (``nrm > 0``) on GPU with zero host sync, scales each row by ``min(1, kappa * med / (nrm + 1e-30))``,
        and optionally writes/accumulates ``[frac_clipped, frac_norm_removed]`` into ``stats_out[2]``.
        """
        if not g.is_contiguous():
            raise ValueError("median_clip_inplace requires a contiguous CUDA float32 tensor")
        if g.dtype != torch.float32:
            raise TypeError(f"median_clip_inplace expects float32, got {g.dtype}")
        if g.ndim < 2:
            raise ValueError(f"median_clip_inplace expects ndim >= 2, got shape {tuple(g.shape)}")
        D = int(g.shape[-1])
        N = int(g.numel() // D)
        if N == 0 or D == 0:
            return g
        scratch = self._get_mclip_scratch(N, g.device)
        st = ctypes.c_void_p(torch.cuda.current_stream(g.device).cuda_stream)
        rc = self._lib.g1_launch_median_clip_rows(
            N, D, float(kappa), int(avg_even),
            _ptr(g), _ptr(scratch), _ptr(stats_out), int(accumulate_stats), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_median_clip_rows failed (CUDA error {rc})")
        return g

    def ctrl_of(
        self,
        action: torch.Tensor,
        base: torch.Tensor,
        action_scale: torch.Tensor | None = None,
        ctrl_lo: torch.Tensor | None = None,
        ctrl_hi: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable clipped joint setpoints: ``clip(base + action_scale * action, ctrl_lo, ctrl_hi)``."""
        return _CtrlOfFn.apply(action, base, action_scale, ctrl_lo, ctrl_hi, self)

    def hist_update_diff(
        self,
        hist_in: torch.Tensor,
        proprio: torch.Tensor,
        rst_hist: torch.Tensor,
        done_mask: torch.Tensor | None,
        *,
        enable_noise: bool = True,
        seed: int = 0,
        step_counter_dev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable BPTT history shift + obs noise + reset select (zeroes grads across done)."""
        return _HistUpdateDiffFn.apply(
            hist_in, proprio, rst_hist, done_mask, self, bool(enable_noise), int(seed), step_counter_dev
        )

    def post_step_reset(
        self,
        *,
        max_ep: int,
        enable_noise: bool,
        seed: int,
        ref_last: torch.Tensor,
        terminated: torch.Tensor,
        frame_in: torch.Tensor,
        ep_in: torch.Tensor,
        q_step: torch.Tensor,
        v_step: torch.Tensor,
        action: torch.Tensor,
        proprio: torch.Tensor,
        hist_in: torch.Tensor,
        rst_q: torch.Tensor,
        rst_v: torch.Tensor,
        rst_frame: torch.Tensor,
        rst_ep: torch.Tensor,
        rst_hist: torch.Tensor,
        out_done: torch.Tensor,
        out_q: torch.Tensor,
        out_v: torch.Tensor,
        out_frame: torch.Tensor,
        out_ep: torch.Tensor,
        out_prev_a: torch.Tensor,
        out_hist: torch.Tensor,
        ws_step: torch.Tensor | None = None,
        out_ws: torch.Tensor | None = None,
        anchor_rel: torch.Tensor | None = None,
        out_anchor_ori_noisy: torch.Tensor | None = None,
        out_clip_ended: torch.Tensor | None = None,
        rst_prev_a: torch.Tensor | None = None,
        friction_cur: torch.Tensor | None = None,
        enc_bias_cur: torch.Tensor | None = None,
        com_cur: torch.Tensor | None = None,
        rst_friction: torch.Tensor | None = None,
        rst_enc_bias: torch.Tensor | None = None,
        rst_com: torch.Tensor | None = None,
        out_friction: torch.Tensor | None = None,
        out_enc_bias: torch.Tensor | None = None,
        out_com: torch.Tensor | None = None,
        step_counter_dev: torch.Tensor | None = None,
    ) -> None:
        """Zero-sync fused non-diff post-step obs_noise + hist shift + branchless masked reset."""
        W = int(q_step.shape[0])
        ctr = self._step_counter_dev if step_counter_dev is None else step_counter_dev
        st = ctypes.c_void_p(torch.cuda.current_stream(q_step.device).cuda_stream)
        rc = self._lib.g1_launch_post_step_reset(
            W, int(max_ep), int(enable_noise), ctypes.c_uint32(seed & 0xFFFFFFFF), _ptr(ctr),
            _ptr(ref_last), _ptr(terminated), _ptr(frame_in), _ptr(ep_in),
            _ptr(q_step), _ptr(v_step), _ptr(ws_step), _ptr(action), _ptr(proprio), _ptr(anchor_rel), _ptr(hist_in),
            _ptr(friction_cur), _ptr(enc_bias_cur), _ptr(com_cur),
            _ptr(rst_q), _ptr(rst_v), _ptr(rst_frame), _ptr(rst_ep), _ptr(rst_prev_a), _ptr(rst_hist),
            _ptr(rst_friction), _ptr(rst_enc_bias), _ptr(rst_com),
            _ptr(out_done), _ptr(out_clip_ended), _ptr(out_q), _ptr(out_v), _ptr(out_ws),
            _ptr(out_frame), _ptr(out_ep), _ptr(out_prev_a), _ptr(out_hist),
            _ptr(out_friction), _ptr(out_enc_bias), _ptr(out_com), _ptr(out_anchor_ori_noisy),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_post_step_reset failed (CUDA error {rc})")

    # ------------------------------------------------------------------ Fast Fused NablaMimic Ops
    def bm_obs_rew_indexed_diff(
        self,
        q_next: torch.Tensor,
        v_next: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        cvel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        enc_bias: torch.Tensor | None,
        ref_qpos_table: torch.Tensor,
        ref_body_pos_table: torch.Tensor,
        ref_body_quat_table: torch.Tensor,
        ref_body_lin_table: torch.Tensor,
        ref_body_ang_table: torch.Tensor,
        ref_idx_cur: torch.Tensor,
        ref_idx_prev: torch.Tensor,
        is_fresh: torch.Tensor | None,
        terms_sum_out: torch.Tensor | None = None,
        *,
        with_term_penalty: bool = True,
        prev2_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-gather indexed BeyondMimic reward + obs + direct terms_sum accumulation."""
        return _BMObsRewIndexedDiffFn.apply(
            q_next, v_next, xpos, xquat_wxyz, cvel, action, prev_action, enc_bias,
            ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
            ref_body_lin_table, ref_body_ang_table, ref_idx_cur, ref_idx_prev,
            is_fresh, terms_sum_out, self, bool(with_term_penalty), prev2_action,
        )

    def ctrl_of_indexed_diff(
        self,
        action: torch.Tensor,
        frame_cur_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        ref_qpos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-gather indexed clipped setpoints -> (ctrl [W, 29], f_next_i32 [W])."""
        return _CtrlOfIndexedFn.apply(action, frame_cur_i32, ref_last_i32, ref_qpos, self)

    @torch.no_grad()
    def gather_goal_ref_bf16(
        self,
        frames_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat_bf16: torch.Tensor,
        out: torch.Tensor,
        idx_i32: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused BF16 goal_ref gather with optional 680->688 zero-padding (supports 71-col BONES ref!)."""
        N = int(out.shape[0])
        out_dim = int(out.shape[1])
        st = ctypes.c_void_p(torch.cuda.current_stream(out.device).cuda_stream)
        if goal_feat_bf16.shape[-1] == 71:
            is_fp16 = 1 if goal_feat_bf16.dtype == torch.float16 else 0
            rc = self._lib.g1_launch_bones_gather_goal_ref_bf16(
                N, out_dim, is_fp16, _ptr(frames_i32.contiguous()),
                _ptr(None if idx_i32 is None else idx_i32.contiguous()),
                _ptr(ref_last_i32), _ptr(goal_feat_bf16), _ptr(out), st,
            )
        else:
            rc = self._lib.g1_launch_gather_goal_ref_bf16(
                N, out_dim, _ptr(frames_i32.contiguous()),
                _ptr(None if idx_i32 is None else idx_i32.contiguous()),
                _ptr(ref_last_i32), _ptr(goal_feat_bf16), _ptr(out), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_gather_goal_ref_bf16 failed (CUDA error {rc})")
        return out

    @torch.no_grad()
    def pods_gather_batch_bf16(
        self,
        idx_i32: torch.Tensor,
        frame_pre_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat_bf16: torch.Tensor,
        hist_buf_bf16: torch.Tensor,
        anc6_buf_bf16: torch.Tensor,
        a_tgt_all: torch.Tensor,
        live_all: torch.Tensor,
        out_gref: torch.Tensor,
        out_h_anc: torch.Tensor,
        out_y: torch.Tensor,
        out_w: torch.Tensor,
    ) -> None:
        """Fused single-kernel PODS minibatch gather (gref_pad + h_anc_pad + y + w, supports 71-col BONES ref!)."""
        bs = int(idx_i32.shape[0])
        st = ctypes.c_void_p(torch.cuda.current_stream(out_gref.device).cuda_stream)
        if goal_feat_bf16.shape[-1] == 71:
            is_fp16 = 1 if goal_feat_bf16.dtype == torch.float16 else 0
            rc = self._lib.g1_launch_bones_pods_gather_batch_bf16(
                bs, int(out_gref.shape[1]), int(out_h_anc.shape[1]), is_fp16,
                _ptr(idx_i32.contiguous()), _ptr(frame_pre_i32.contiguous()), _ptr(ref_last_i32),
                _ptr(goal_feat_bf16), _ptr(hist_buf_bf16), _ptr(anc6_buf_bf16),
                _ptr(a_tgt_all), _ptr(live_all),
                _ptr(out_gref), _ptr(out_h_anc), _ptr(out_y), _ptr(out_w), st,
            )
        else:
            rc = self._lib.g1_launch_pods_gather_batch_bf16(
                bs, int(out_gref.shape[1]), int(out_h_anc.shape[1]),
                _ptr(idx_i32.contiguous()), _ptr(frame_pre_i32.contiguous()), _ptr(ref_last_i32),
                _ptr(goal_feat_bf16), _ptr(hist_buf_bf16), _ptr(anc6_buf_bf16),
                _ptr(a_tgt_all), _ptr(live_all),
                _ptr(out_gref), _ptr(out_h_anc), _ptr(out_y), _ptr(out_w), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pods_gather_batch_bf16 failed (CUDA error {rc})")

    def pack_dec_in_bf16_diff(
        self,
        z_t: torch.Tensor,
        hist: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
        out_dim: int = 976,
    ) -> torch.Tensor:
        """Differentiable BF16 decoder input packer [z, hist, anc6_noisy, pad] + PODS buf saver."""
        return _PackDecInBF16Fn.apply(z_t, hist, anc_cur, anc_noise, out_hbuf, out_abuf, int(out_dim), self)

    def pack_cobs_norm_bf16_diff(
        self,
        prop: torch.Tensor,
        anc: torch.Tensor,
        rerr: torch.Tensor,
        xi_n: torch.Tensor,
        frames_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
        out_dim: int = 832,
    ) -> torch.Tensor:
        """Differentiable fused cobs packer + cnorm normalize + BF16 cast + 825->832 pad."""
        return _PackCobsNormBF16Fn.apply(
            prop, anc, rerr, xi_n, frames_i32, ref_last_i32, goal_feat,
            cnorm_mean, cnorm_var, int(out_dim), self,
        )

    def rollout_step_select_diff(
        self,
        q2: torch.Tensor,
        v2: torch.Tensor,
        anc2: torch.Tensor,
        a_exec: torch.Tensor,
        ws2: torch.Tensor,
        prop2: torch.Tensor,
        rerr2: torch.Tensor,
        term_f: torch.Tensor,
        frame_cur: torch.Tensor,
        ep_cur: torch.Tensor,
        xi_fric: torch.Tensor,
        xi_enc: torch.Tensor,
        xi_com: torch.Tensor,
        xi_n: torch.Tensor,
        rst_q: torch.Tensor,
        rst_v: torch.Tensor,
        rst_ws: torch.Tensor,
        rst_anc: torch.Tensor,
        rst_prev_a: torch.Tensor,
        rst_frame: torch.Tensor,
        rst_ep: torch.Tensor,
        rst_xi_fric: torch.Tensor,
        rst_xi_enc: torch.Tensor,
        rst_xi_com: torch.Tensor,
        rst_xi_n: torch.Tensor,
        z_cont_next: torch.Tensor | None,
        z_rst0: torch.Tensor | None,
        ref_last_i32: torch.Tensor,
        out_term_b: torch.Tensor,
        out_done_b: torch.Tensor,
        out_frame_post: torch.Tensor,
        out_cobs_dyn: torch.Tensor,
        max_ep: int,
    ):
        """Fused branchless rollout step reset select + per-step recording + cobs_dyn pack."""
        return _RolloutStepSelectFn.apply(
            q2, v2, anc2, a_exec, ws2, prop2, rerr2, term_f, frame_cur, ep_cur,
            xi_fric, xi_enc, xi_com, xi_n,
            rst_q, rst_v, rst_ws, rst_anc, rst_prev_a, rst_frame, rst_ep,
            rst_xi_fric, rst_xi_enc, rst_xi_com, rst_xi_n,
            z_cont_next, z_rst0, ref_last_i32,
            out_term_b, out_done_b, out_frame_post, out_cobs_dyn, int(max_ep), self,
        )

    def hist_update_extnoise_diff(
        self,
        hist_in: torch.Tensor,
        proprio: torch.Tensor,
        p_noise: torch.Tensor | None,
        rst_hist: torch.Tensor,
        done_b: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable history shift + external pre-generated noise + reset select."""
        return _HistUpdateExtNoiseFn.apply(hist_in, proprio, p_noise, rst_hist, done_b, self)

    def rollout_objective_diff(
        self,
        r_all: torch.Tensor,
        v2_all: torch.Tensor,
        v_rst: torch.Tensor,
        term_seq_b: torch.Tensor,
        done_seq_b: torch.Tensor,
        out_r_safe: torch.Tensor,
        out_v2_safe: torch.Tensor,
        *,
        gamma: float,
        mask_after_done: bool,
        v_bound: float | None = None,
        cend_seq_b: torch.Tensor | None = None,
        v_init: torch.Tensor | None = None,
        clip_end_pre: bool = False,
    ) -> torch.Tensor:
        """Fused H-step discounted objective scan + exact VJP (supports --v-bound & --clip-end-boot pre!)."""
        vb = 0.0 if v_bound is None else float(v_bound)
        return _RolloutObjectiveFn.apply(
            r_all, v2_all, v_rst, term_seq_b, done_seq_b, out_r_safe, out_v2_safe,
            float(gamma), bool(mask_after_done), vb,
            cend_seq_b, v_init, bool(clip_end_pre), self,
        )

    @torch.no_grad()
    def td_lambda_scan(
        self,
        r_seq: torch.Tensor,
        term_seq_b: torch.Tensor,
        done_seq_b: torch.Tensor,
        v2_seq: torch.Tensor,
        gamma: float,
        lam: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Single-kernel CUDA reverse TD(lambda) scan."""
        H, W = r_seq.shape
        st = ctypes.c_void_p(torch.cuda.current_stream(r_seq.device).cuda_stream)
        rc = self._lib.g1_launch_td_lambda_scan(
            H, W, float(gamma), float(lam),
            _ptr(r_seq.contiguous()), _ptr(term_seq_b.contiguous()),
            _ptr(done_seq_b.contiguous()), _ptr(v2_seq.contiguous()), _ptr(out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_td_lambda_scan failed (CUDA error {rc})")
        return out

    @torch.no_grad()
    def build_critic_xnorm_bf16(
        self,
        cobs_dyn_init: torch.Tensor,
        cobs_dyn_rst: torch.Tensor,
        cobs_dyn_post: torch.Tensor,
        done_seq_b: torch.Tensor,
        frame_pre_seq_i32: torch.Tensor,
        frame_post_seq_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
        out_xnorm: torch.Tensor,
        *,
        critic_pre_state: bool = True,
    ) -> torch.Tensor:
        """Fused builder for normalized, BF16, 832-padded critic inputs from compact dyn state."""
        H, W = done_seq_b.shape
        out_dim = int(out_xnorm.shape[-1])
        st = ctypes.c_void_p(torch.cuda.current_stream(out_xnorm.device).cuda_stream)
        if goal_feat.shape[-1] == 71:
            is_fp16 = 1 if goal_feat.dtype == torch.float16 else 0
            rc = self._lib.g1_launch_bones_build_critic_xnorm_bf16(
                H, W, out_dim, int(critic_pre_state), is_fp16,
                _ptr(cobs_dyn_init.contiguous()), _ptr(cobs_dyn_rst.contiguous()),
                _ptr(cobs_dyn_post.contiguous()), _ptr(done_seq_b.contiguous()),
                _ptr(frame_pre_seq_i32.contiguous()), _ptr(frame_post_seq_i32.contiguous()),
                _ptr(ref_last_i32), _ptr(goal_feat), _ptr(cnorm_mean), _ptr(cnorm_var),
                _ptr(out_xnorm), st,
            )
        else:
            rc = self._lib.g1_launch_build_critic_xnorm_bf16(
                H, W, out_dim, int(critic_pre_state),
                _ptr(cobs_dyn_init.contiguous()), _ptr(cobs_dyn_rst.contiguous()),
                _ptr(cobs_dyn_post.contiguous()), _ptr(done_seq_b.contiguous()),
                _ptr(frame_pre_seq_i32.contiguous()), _ptr(frame_post_seq_i32.contiguous()),
                _ptr(ref_last_i32), _ptr(goal_feat), _ptr(cnorm_mean), _ptr(cnorm_var),
                _ptr(out_xnorm), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_build_critic_xnorm_bf16 failed (CUDA error {rc})")
        return out_xnorm

    @torch.no_grad()
    def update_cnorm_from_post(
        self,
        cobs_dyn_post: torch.Tensor,
        frame_post_seq_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        scratch_sum: torch.Tensor,
        scratch_sq_sum: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
    ) -> None:
        """Fused post-transition cobs moments + cnorm EMA (0.99/0.01) update."""
        N = int(frame_post_seq_i32.numel())
        st = ctypes.c_void_p(torch.cuda.current_stream(cnorm_mean.device).cuda_stream)
        if goal_feat.shape[-1] == 71:
            is_fp16 = 1 if goal_feat.dtype == torch.float16 else 0
            rc = self._lib.g1_launch_bones_update_cnorm_from_post(
                N, is_fp16, _ptr(cobs_dyn_post.contiguous()), _ptr(frame_post_seq_i32.contiguous()),
                _ptr(ref_last_i32), _ptr(goal_feat),
                _ptr(scratch_sum), _ptr(scratch_sq_sum), _ptr(cnorm_mean), _ptr(cnorm_var), st,
            )
        else:
            rc = self._lib.g1_launch_update_cnorm_from_post(
                N, _ptr(cobs_dyn_post.contiguous()), _ptr(frame_post_seq_i32.contiguous()),
                _ptr(ref_last_i32), _ptr(goal_feat),
                _ptr(scratch_sum), _ptr(scratch_sq_sum), _ptr(cnorm_mean), _ptr(cnorm_var), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_update_cnorm_from_post failed (CUDA error {rc})")

    @torch.no_grad()
    def pods_prep_and_targets(
        self,
        delta_grad: torch.Tensor,
        api_buf: torch.Tensor,
        action_scale_sq: torch.Tensor,
        delta_rad_dev: torch.Tensor,
        g_work: torch.Tensor,
        ss_cnt_scratch: torch.Tensor,
        out_a_tgt: torch.Tensor,
        out_live_f32: torch.Tensor,
        out_at_clip4: torch.Tensor,
        *,
        kappa: float | None = 3.0,
    ) -> None:
        """Fused PODS negate + median clip + RMS setpoint eta + a_tgt & live mask."""
        N = int(delta_grad.numel() // G1_NU)
        scratch = self._get_mclip_scratch(N, delta_grad.device)
        st = ctypes.c_void_p(torch.cuda.current_stream(delta_grad.device).cuda_stream)
        rc = self._lib.g1_launch_pods_prep_and_targets(
            N, 0.0 if kappa is None else float(kappa),
            _ptr(delta_grad.contiguous()), _ptr(api_buf.contiguous()),
            _ptr(action_scale_sq), _ptr(delta_rad_dev),
            _ptr(g_work), _ptr(scratch), _ptr(ss_cnt_scratch),
            _ptr(out_a_tgt), _ptr(out_live_f32), _ptr(out_at_clip4), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pods_prep_and_targets failed (CUDA error {rc})")

    @torch.no_grad()
    def flat_adam_step(
        self,
        w_f32: torch.Tensor,
        m_f32: torch.Tensor,
        v_f32: torch.Tensor,
        g_buf: torch.Tensor,
        w_bf16: torch.Tensor | None,
        lr_dev: torch.Tensor,
        state_buf: torch.Tensor,
        *,
        max_norm: float = 1.0,
        elem_clip: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clear_grad: bool = True,
    ) -> None:
        """Fused FlatAdam: global norm clip + elem clip + Adam + BF16 shadow sync (+ optional zero grad)."""
        N = int(w_f32.numel())
        grad_is_bf16 = 1 if g_buf.dtype == torch.bfloat16 else 0
        st = ctypes.c_void_p(torch.cuda.current_stream(w_f32.device).cuda_stream)
        rc = self._lib.g1_launch_flat_adam_step_ex(
            N, grad_is_bf16, int(clear_grad), float(max_norm), float(elem_clip),
            float(beta1), float(beta2), float(eps),
            _ptr(lr_dev), _ptr(state_buf), _ptr(w_f32), _ptr(m_f32), _ptr(v_f32),
            _ptr(w_bf16), _ptr(g_buf), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_flat_adam_step_ex failed (CUDA error {rc})")

    @torch.no_grad()
    def scatter_db_f32_to_bf16_and_zero(
        self,
        dst_idx_i32: torch.Tensor,
        db_f32_flat: torch.Tensor,
        g_bf16: torch.Tensor,
    ) -> None:
        """Single-kernel cast & scatter of all layer bias grads from FP32 -> flat g_bf16 + zero."""
        total_b = int(dst_idx_i32.numel())
        st = ctypes.c_void_p(torch.cuda.current_stream(g_bf16.device).cuda_stream)
        rc = self._lib.g1_launch_scatter_db_f32_to_bf16_and_zero(
            total_b, _ptr(dst_idx_i32), _ptr(db_f32_flat), _ptr(g_bf16), st
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_scatter_db_f32_to_bf16_and_zero failed (CUDA error {rc})")

    def step_kin_bm_indexed_diff(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        ws_in: torch.Tensor | None,
        ctrl: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        friction: torch.Tensor | None,
        com: torch.Tensor | None,
        enc_bias: torch.Tensor | None,
        ref_qpos_table: torch.Tensor,
        ref_body_pos_table: torch.Tensor,
        ref_body_quat_table: torch.Tensor,
        ref_body_lin_table: torch.Tensor,
        ref_body_ang_table: torch.Tensor,
        ref_idx_cur: torch.Tensor,
        ref_idx_prev: torch.Tensor,
        is_fresh: torch.Tensor | None,
        terms_sum_out: torch.Tensor | None = None,
        *,
        slot: int = -1,
        with_term_penalty: bool = True,
        prev2_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """V3 Fused Step + Kinematics + BeyondMimic Obs/Rew (ZERO xpos/xquat/cvel HBM traffic!)."""
        return _StepKinBMIndexedDiffFn.apply(
            q, v, ws_in, ctrl, action, prev_action, friction, com, enc_bias,
            ref_qpos_table, ref_body_pos_table, ref_body_quat_table,
            ref_body_lin_table, ref_body_ang_table, ref_idx_cur, ref_idx_prev,
            is_fresh, terms_sum_out, self, int(slot), bool(with_term_penalty), prev2_action,
        )

    @torch.no_grad()
    def flat_ema_lerp(
        self,
        src_f32: torch.Tensor,
        ema_f32: torch.Tensor,
        weight_dev: torch.Tensor,
    ) -> None:
        """Fused single-kernel Polyak EMA lerp on flat FP32 weights."""
        N = int(src_f32.numel())
        st = ctypes.c_void_p(torch.cuda.current_stream(src_f32.device).cuda_stream)
        rc = self._lib.g1_launch_flat_ema_lerp(N, _ptr(weight_dev), _ptr(src_f32), _ptr(ema_f32), st)
        if rc != 0:
            raise RuntimeError(f"g1_launch_flat_ema_lerp failed (CUDA error {rc})")

    def pack_dec_in_from_bf16_diff(
        self,
        z_t: torch.Tensor,
        hist_bf16: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
        out_dim: int = 976,
    ) -> torch.Tensor:
        """BF16-native decoder input packer (cuts hist bandwidth in half!)."""
        return _PackDecInFromBF16Fn.apply(z_t, hist_bf16, anc_cur, anc_noise, out_hbuf, out_abuf, int(out_dim), self)

    def hist_update_bf16_diff(
        self,
        hist_in_bf16: torch.Tensor,
        proprio_f32: torch.Tensor,
        p_noise_f32: torch.Tensor | None,
        rst_hist_bf16: torch.Tensor,
        done_b: torch.Tensor,
    ) -> torch.Tensor:
        """BF16-native differentiable history shift + noise + reset select."""
        return _HistUpdateBF16Fn.apply(hist_in_bf16, proprio_f32, p_noise_f32, rst_hist_bf16, done_b, self)

    def action_to_ctrl_diff(
        self,
        a_pi_bf16: torch.Tensor,
        act_noise: torch.Tensor | None,
        delta_t: torch.Tensor | None,
        frame_cur_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        ref_qpos: torch.Tensor,
        out_api_buf: torch.Tensor,
        out_delta_grad_t: torch.Tensor | None,
        g_work_tmp: torch.Tensor,
        probe_acc: torch.Tensor | None,
        kappa: float | None = 3.0,
        *,
        grad_seed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused a_pi_bf16 -> save api_buf -> +noise -> +delta -> ctrl_of (+ exact unclipped delta.grad & median clip in bwd!)."""
        return _ActionToCtrlFn.apply(
            a_pi_bf16, act_noise, delta_t, grad_seed, frame_cur_i32, ref_last_i32, ref_qpos,
            out_api_buf, out_delta_grad_t, g_work_tmp, probe_acc,
            0.0 if kappa is None else float(kappa), self,
        )

    def _launch_pack_dec_in_from_bf16_fwd(
        self,
        z_t: torch.Tensor,
        hist_bf16: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_dec_in: torch.Tensor,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
    ) -> None:
        W = int(hist_bf16.shape[0])
        out_dim = int(out_dec_in.shape[1])
        st = ctypes.c_void_p(torch.cuda.current_stream(out_dec_in.device).cuda_stream)
        rc = self._lib.g1_launch_pack_dec_in_from_bf16_fwd(
            W, out_dim, _ptr(z_t.contiguous()), _ptr(hist_bf16.contiguous()),
            _ptr(anc_cur.contiguous()), _ptr(None if anc_noise is None else anc_noise.contiguous()),
            _ptr(out_dec_in), _ptr(out_hbuf), _ptr(out_abuf), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_dec_in_from_bf16_fwd failed (CUDA error {rc})")

    def _launch_pack_dec_in_from_bf16_vjp(
        self,
        g_dec_in: torch.Tensor,
        hist_col_off: int,
        g_hist_bf16: torch.Tensor | None,
        g_anc_cur: torch.Tensor | None,
    ) -> None:
        go_c = g_dec_in.contiguous()
        W, out_dim = int(go_c.shape[0]), int(go_c.shape[1])
        st = ctypes.c_void_p(torch.cuda.current_stream(go_c.device).cuda_stream)
        rc = self._lib.g1_launch_pack_dec_in_from_bf16_vjp(
            W, out_dim, int(hist_col_off), _ptr(go_c), _ptr(g_hist_bf16), _ptr(g_anc_cur), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_dec_in_from_bf16_vjp failed (CUDA error {rc})")

    def _launch_pack_cobs_norm_bf16_fwd(
        self,
        prop: torch.Tensor,
        anc: torch.Tensor,
        rerr: torch.Tensor,
        xi_n: torch.Tensor,
        frames_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
        out_xnorm: torch.Tensor,
        out_mask: torch.Tensor | None,
    ) -> None:
        N = int(prop.shape[0])
        out_dim = int(out_xnorm.shape[1])
        st = ctypes.c_void_p(torch.cuda.current_stream(out_xnorm.device).cuda_stream)
        if goal_feat.shape[-1] == 71:
            is_fp16 = 1 if goal_feat.dtype == torch.float16 else 0
            rc = self._lib.g1_launch_bones_pack_cobs_norm_bf16_fwd(
                N, out_dim, is_fp16, _ptr(prop.contiguous()), _ptr(anc.contiguous()),
                _ptr(rerr.contiguous()), _ptr(xi_n.contiguous()),
                _ptr(frames_i32.contiguous()), _ptr(ref_last_i32), _ptr(goal_feat),
                _ptr(cnorm_mean), _ptr(cnorm_var), _ptr(out_xnorm), _ptr(out_mask), st,
            )
        else:
            rc = self._lib.g1_launch_pack_cobs_norm_bf16_fwd(
                N, out_dim, _ptr(prop.contiguous()), _ptr(anc.contiguous()),
                _ptr(rerr.contiguous()), _ptr(xi_n.contiguous()),
                _ptr(frames_i32.contiguous()), _ptr(ref_last_i32), _ptr(goal_feat),
                _ptr(cnorm_mean), _ptr(cnorm_var), _ptr(out_xnorm), _ptr(out_mask), st,
            )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_cobs_norm_bf16_fwd failed (CUDA error {rc})")

    @torch.no_grad()
    def bones_materialize_ref(
        self,
        ref_table: torch.Tensor,
        frames_i32: torch.Tensor,
        *,
        ref_last_i32: torch.Tensor | None = None,
        prev_frames_i32: torch.Tensor | None = None,
        goal_steps: int = 10,
        goal_out_dim: int = 0,
        use_link_origin_vel: bool | None = None,
        out_qpos_xyzw: torch.Tensor | None = None,
        out_qvel: torch.Tensor | None = None,
        out_body_pos: torch.Tensor | None = None,
        out_body_quat_wxyz: torch.Tensor | None = None,
        out_body_lin_vel: torch.Tensor | None = None,
        out_body_ang_vel: torch.Tensor | None = None,
        out_goal_ref_f32: torch.Tensor | None = None,
        out_goal_ref_bf16: torch.Tensor | None = None,
        out_ref_grav_z: torch.Tensor | None = None,
    ) -> None:
        """Zero-alloc, CUDA-Graph-safe batched materializer from compact [F, 71] fp16/fp32 ref."""
        W = int(frames_i32.shape[0])
        is_fp16 = 1 if ref_table.dtype == torch.float16 else 0
        use_lov = int(self.anchor_pelvis if use_link_origin_vel is None else use_link_origin_vel)
        st = ctypes.c_void_p(torch.cuda.current_stream(frames_i32.device).cuda_stream)
        rc = self._raw_lib.g1_launch_bones_materialize_ref(
            ctypes.c_void_p(self._d_model_ptr),
            ctypes.c_void_p(self._d_bm_ptr),
            W, is_fp16, int(goal_steps), int(goal_out_dim), use_lov,
            _ptr(ref_table), _ptr(ref_last_i32),
            _ptr(frames_i32.contiguous()),
            _ptr(None if prev_frames_i32 is None else prev_frames_i32.contiguous()),
            _ptr(out_qpos_xyzw), _ptr(out_qvel),
            _ptr(out_body_pos), _ptr(out_body_quat_wxyz),
            _ptr(out_body_lin_vel), _ptr(out_body_ang_vel),
            _ptr(out_goal_ref_f32), _ptr(out_goal_ref_bf16),
            _ptr(out_ref_grav_z), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_bones_materialize_ref failed (CUDA error {rc})")

    def _launch_pack_cobs_norm_bf16_vjp112(
        self,
        g_x112: torch.Tensor,
        mask: torch.Tensor,
        cnorm_var: torch.Tensor,
        g_prop: torch.Tensor | None,
        g_anc: torch.Tensor | None,
        g_rerr: torch.Tensor | None,
    ) -> None:
        go_c = g_x112.contiguous()
        N = int(go_c.shape[0])
        st = ctypes.c_void_p(torch.cuda.current_stream(go_c.device).cuda_stream)
        rc = self._lib.g1_launch_pack_cobs_norm_bf16_vjp112(
            N, _ptr(go_c), _ptr(mask), _ptr(cnorm_var), _ptr(g_prop), _ptr(g_anc), _ptr(g_rerr), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pack_cobs_norm_bf16_vjp112 failed (CUDA error {rc})")

    def pack_cobs_norm_compact112_diff(
        self,
        prop: torch.Tensor,
        anc: torch.Tensor,
        rerr: torch.Tensor,
        xi_n: torch.Tensor,
        frames_i32: torch.Tensor,
        ref_last_i32: torch.Tensor,
        goal_feat: torch.Tensor,
        cnorm_mean: torch.Tensor,
        cnorm_var: torch.Tensor,
        out_dim: int = 832,
    ) -> torch.Tensor:
        """Differentiable cobs packer matching compact-112 Critic Rollout dx backward."""
        return _PackCobsNormCompact112Fn.apply(
            prop, anc, rerr, xi_n, frames_i32, ref_last_i32, goal_feat,
            cnorm_mean, cnorm_var, int(out_dim), self,
        )

    @torch.no_grad()
    def pods_mse_grad(
        self,
        pred_bf16: torch.Tensor,
        y_tgt: torch.Tensor,
        w_row: torch.Tensor,
        w_err: torch.Tensor,
        wsum_scratch: torch.Tensor,
        g_out_bf16: torch.Tensor,
        loss_acc: torch.Tensor,
        db_f32: torch.Tensor,
        db_bf16_out: torch.Tensor,
    ) -> None:
        """Fused PODS weighted MSE loss accumulation + g_out_bf16 + db_bf16."""
        bs = int(pred_bf16.shape[0])
        st = ctypes.c_void_p(torch.cuda.current_stream(pred_bf16.device).cuda_stream)
        rc = self._lib.g1_launch_pods_mse_grad(
            bs, _ptr(pred_bf16.contiguous()), _ptr(y_tgt.contiguous()),
            _ptr(w_row.contiguous()), _ptr(w_err.contiguous()),
            _ptr(wsum_scratch), _ptr(g_out_bf16), _ptr(loss_acc), _ptr(db_f32), _ptr(db_bf16_out), st,
        )
        if rc != 0:
            raise RuntimeError(f"g1_launch_pods_mse_grad failed (CUDA error {rc})")


__all__ = [
    "G1TaskEngine",
    "DEFAULT_NABLA_BAKED",
    "DEFAULT_G1_Q0",
    "BM_NUM_BODIES",
    "BM_ANCHOR_K",
    "BM_TORSO_LID",
    "BM_PELVIS_LID",
    "BM_LINK_IDS",
    "BM_PROPRIO_DIM",
    "BM_ANCHOR_DIM",
    "BM_ROOT_ERR_DIM",
    "BM_HIST_LEN",
    "BM_TERM_NAMES",
    "G1_NB",
    "G1_NUM_LINKS",
    "G1_NQ",
    "G1_NV",
    "G1_NU",
    "G1_MAX_CONTACTS",
    "G1_TAPE_BYTES",
    "G1_FLAG_NONCONV",
    "G1_FLAG_FAILED",
    "G1_FLAG_CON_OVERFLOW",
]
