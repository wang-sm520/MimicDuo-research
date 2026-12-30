#!/usr/bin/env python3
"""MimicDuo-Pelvis: Differentiable First-Order Max-Entropy Actor-Critic on G1CUDA.

Frozen champion architecture for large-scale Unitree G1 whole-body motion tracking:
  - Pelvis-anchored (`--root-anchor-mode pelvis`) 1480D strictly deployable Actor
    (`obs_hist=10`, `full6d`, 8 sparse future goals `0,1,2,3,8,16,28,44`, GoalBottleneck64,
    Pyramid MLP `2048->1024->512->256`, linear action head `beta=1.0`, exact sagittal
    symmetry `--sym`, `FastRunningNorm`, Polar-3 `NorMuon`, `RowRenorm`, Polyak EMA).
  - Privileged Double Scalar-Huber State-Value Critic `V_1(s), V_2(s)` (`cobs=922` with
    `mb_err(239)`, NO action input, exact sagittal invariance, Polar-3 `NorMuon`).
  - Long-horizon differentiable physics BPTT (`W=2048, H=24`) through `G1CUDA` with Issue #1
    `adj_failed` fail-closed non-convergence masking, KDA `graph_overlap` async dual-stream
    Critic & EMAStream hiding, Native CUDA Capsule Self-Collision barrier, Full-129k
    Incremental Exam + Failure Curriculum, OracleBranch, and RealPhysicsEMAStream.
  - Supports `--bare-sim` 2x2 fairness control (disabling noise/DR/SC while preserving exact
    physics, Pelvis-MDP, and stochastic SAPO exploration).
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any

_MODULE_START_EPOCH: float = time.time()

import numpy as np
import sys as _sys
import numpy.core as _np_core
import numpy.core.multiarray as _np_ma
import numpy.core.numeric as _np_num
import numpy.core._multiarray_umath as _np_mu
_sys.modules.setdefault("numpy._core", _np_core)
_sys.modules.setdefault("numpy._core.multiarray", _np_ma)
_sys.modules.setdefault("numpy._core.numeric", _np_num)
_sys.modules.setdefault("numpy._core._multiarray_umath", _np_mu)
import torch
import triton
import triton.language as tl

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_NUM_BODIES,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
    _BwdCtrlRmsArgs,
    _StepPackMuxArgs,
)
from gsac.bones_curriculum import BonesFailureCurriculum, G1CudaFullLibraryExam, KD_OVER_KP_G1
from gsac.bones_sampler import ScalableBonesSampler
from gsac.fast_kernels import (
    FastRewardNormalizer,
    FastRunningNorm,
    _temp_adam_step_kernel,
    compute_actor_fail_penalty_grad,
    fill_sparse_goal_inplace,
    fused_td_lambda_scan,
    pack_gsac_obs_bf16,
    parse_goal_offsets,
    resolve_target_entropy,
    rms_clip_inplace,
)
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.native_capsule_sc import (
    NativeCapsuleLegSeparator as G1LegSeparator,
    NativeCapsuleSelfCollisionCost as G1SelfCollisionCost,
)
from gsac.networks import (
    DEFAULT_BAKED_NABLA,
    DEFAULT_NABLA_DIR,
    FlashSACActor,
    FlashSACDoubleCritic,
    G1TrackingTask,
)
from gsac.oracle_branch import OracleBranchManager
from gsac.pi_body import PI_BODY_DIM, launch_pi_body_bwd, launch_pi_body_fwd
from gsac.real_ema_stream import RealPhysicsEMAStream
from gsac.startup_align import (
    StartupAlignConfig,
    apply_startup_reset_alignment,
    inject_frame0_resets_inplace,
)
from gsac.sym import build_aobs_map, build_cobs_map

GSAC_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SC_BIN = GSAC_ROOT / "baked" / "g1_capsules_sm.bin"


# ============================================================================
# K3: Fused Triton Graph-Node-Collapse Kernels
# ============================================================================


@triton.jit
def _sapo_hash_u32(a, b, c):
    x = (a.to(tl.uint32) * tl.full((), 0x9E3779B1, tl.uint32)) ^ (
        b.to(tl.uint32) * tl.full((), 0x85EBCA77, tl.uint32)
    ) ^ (c.to(tl.uint32) * tl.full((), 0xC2B2AE3D, tl.uint32))
    x = x ^ (x >> 16)
    x = x * tl.full((), 0x7FEB352D, tl.uint32)
    x = x ^ (x >> 15)
    x = x * tl.full((), 0x846CA68B, tl.uint32)
    x = x ^ (x >> 16)
    return x


@triton.jit
def _add_action_prior_kernel(
    ACT_IN_ptr,     # [W, 29] fp32
    FRAME_ptr,      # [W] int32
    LAST_ptr,       # [N_frames] int32
    REF_ptr,        # [N_frames, REF_STRIDE] fp16 or fp32
    COEFF_ptr,      # [29] fp32
    ACT_OUT_ptr,    # [W, 29] fp32
    W_ENVS,
    REF_STRIDE: tl.constexpr,
    QD_OFF: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    if w >= W_ENVS:
        return
    f = tl.load(FRAME_ptr + w).to(tl.int64)
    f_last = tl.load(LAST_ptr + f).to(tl.int64)
    f_next = tl.minimum(f + 1, f_last)
    j = tl.arange(0, 32)
    m = j < 29
    a = tl.load(ACT_IN_ptr + w * 29 + j, mask=m, other=0.0).to(tl.float32)
    qd = tl.load(REF_ptr + f_next * REF_STRIDE + QD_OFF + j, mask=m, other=0.0).to(tl.float32)
    c = tl.load(COEFF_ptr + j, mask=m, other=0.0).to(tl.float32)
    tl.store(ACT_OUT_ptr + w * 29 + j, a + qd * c, mask=m)


@triton.jit
def _advance_h_to_0_kernel(
    Q_SRC, Q_DST,
    V_SRC, V_DST,
    WS_SRC, WS_DST,
    PA_SRC, PA_DST,
    PA2_SRC, PA2_DST,
    FR_SRC, FR_DST,
    EP_SRC, EP_DST,
    FRESH_SRC, FRESH_DST,
    FRIC_SRC, FRIC_DST,
    ENC_SRC, ENC_DST,
    COM_SRC, COM_DST,
    HIST_SRC, HIST_DST,
    AOBS_SRC, AOBS_DST,
    COBS_SRC, COBS_DST,
    HAS_PA2: tl.constexpr,
    HIST_ELEMS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    COBS_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    o64 = tl.arange(0, 64)
    m36 = o64 < 36
    m35 = o64 < 35
    o32 = tl.arange(0, 32)
    m29 = o32 < 29
    m3 = o32 < 3

    tl.store(Q_DST + w * 36 + o64, tl.load(Q_SRC + w * 36 + o64, mask=m36, other=0.0), mask=m36)
    tl.store(V_DST + w * 35 + o64, tl.load(V_SRC + w * 35 + o64, mask=m35, other=0.0), mask=m35)
    tl.store(WS_DST + w * 35 + o64, tl.load(WS_SRC + w * 35 + o64, mask=m35, other=0.0), mask=m35)
    tl.store(PA_DST + w * 29 + o32, tl.load(PA_SRC + w * 29 + o32, mask=m29, other=0.0), mask=m29)
    if HAS_PA2:
        tl.store(PA2_DST + w * 29 + o32, tl.load(PA2_SRC + w * 29 + o32, mask=m29, other=0.0), mask=m29)
    tl.store(FR_DST + w, tl.load(FR_SRC + w))
    tl.store(EP_DST + w, tl.load(EP_SRC + w))
    tl.store(FRESH_DST + w, tl.load(FRESH_SRC + w))
    tl.store(FRIC_DST + w, tl.load(FRIC_SRC + w))
    tl.store(ENC_DST + w * 29 + o32, tl.load(ENC_SRC + w * 29 + o32, mask=m29, other=0.0), mask=m29)
    tl.store(COM_DST + w * 3 + o32, tl.load(COM_SRC + w * 3 + o32, mask=m3, other=0.0), mask=m3)

    hb = w * HIST_ELEMS
    for off in tl.static_range(0, HIST_ELEMS, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < HIST_ELEMS
        tl.store(HIST_DST + hb + idx, tl.load(HIST_SRC + hb + idx, mask=m, other=0.0), mask=m)

    ab = w * AOBS_DIM
    for off in tl.static_range(0, AOBS_DIM, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < AOBS_DIM
        tl.store(AOBS_DST + ab + idx, tl.load(AOBS_SRC + ab + idx, mask=m, other=0.0), mask=m)

    cb = w * COBS_DIM
    for off in tl.static_range(0, COBS_DIM, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < COBS_DIM
        tl.store(COBS_DST + cb + idx, tl.load(COBS_SRC + cb + idx, mask=m, other=0.0), mask=m)


@triton.jit
def _fill_mid_hist_bones_kernel(
    FR_ptr,            # [W] int32
    EB_ptr,            # [W, 29] fp32
    MID_MASK_ptr,      # [W] uint8
    CLIP_ID_ptr,       # [N_FRAMES] int32
    STARTS_ptr,        # [N_CLIPS] int32
    REF_ptr,           # [N_FRAMES, 71] fp16/fp32
    Q0_ptr,            # [29] fp32
    PROP_NLIM_ptr,     # [93] fp32
    RNG_ptr,           # [1] int32
    OUT_H_ptr,         # [W, H_HIST, 93] bf16
    OUT_AOBS_ptr,      # [W, AOBS_DIM] bf16 (used if WRITE_AOBS)
    CLEAN_N,
    H_HIST: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    OBS_NOISE: tl.constexpr,
    WRITE_AOBS: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)
    if tl.load(MID_MASK_ptr + w) == 0:
        return

    fr = tl.load(FR_ptr + w)
    cid = tl.load(CLIP_ID_ptr + fr.to(tl.int64)).to(tl.int64)
    c_start = tl.load(STARTS_ptr + cid)
    lag = (H_HIST - 1) - h_idx.to(tl.int32)
    f_h = tl.maximum(c_start, fr - lag).to(tl.int64)

    add_noise = (w >= CLEAN_N) if OBS_NOISE else False
    seed = tl.load(RNG_ptr).to(tl.int64) if OBS_NOISE else tl.full((), 0, tl.int64)

    o32 = tl.arange(0, 32)
    m29 = o32 < 29
    q_j = tl.load(REF_ptr + f_h * 71 + 7 + o32, mask=m29, other=0.0).to(tl.float32)
    q0_j = tl.load(Q0_ptr + o32, mask=m29, other=0.0)
    eb_j = tl.load(EB_ptr + w * 29 + o32, mask=m29, other=0.0)
    p_pos = q_j - q0_j + eb_j
    qd_j = tl.load(REF_ptr + f_h * 71 + 42 + o32, mask=m29, other=0.0).to(tl.float32) * 0.2

    qw = tl.load(REF_ptr + f_h * 71 + 3).to(tl.float32)
    qx = tl.load(REF_ptr + f_h * 71 + 4).to(tl.float32)
    qy = tl.load(REF_ptr + f_h * 71 + 5).to(tl.float32)
    qz = tl.load(REF_ptr + f_h * 71 + 6).to(tl.float32)
    inv_n = 1.0 / tl.maximum(tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-8)
    qw = qw * inv_n
    qx = qx * inv_n
    qy = qy * inv_n
    qz = qz * inv_n

    wx = tl.load(REF_ptr + f_h * 71 + 39).to(tl.float32)
    wy = tl.load(REF_ptr + f_h * 71 + 40).to(tl.float32)
    wz = tl.load(REF_ptr + f_h * 71 + 41).to(tl.float32)
    tcx = 2.0 * ((-qy) * wz - (-qz) * wy)
    tcy = 2.0 * ((-qz) * wx - (-qx) * wz)
    tcz = 2.0 * ((-qx) * wy - (-qy) * wx)
    wlx = (wx + qw * tcx + ((-qy) * tcz - (-qz) * tcy)) * 0.5
    wly = (wy + qw * tcy + ((-qz) * tcx - (-qx) * tcz)) * 0.5
    wlz = (wz + qw * tcz + ((-qx) * tcy - (-qy) * tcx)) * 0.5
    gx = -2.0 * (qx * qz - qw * qy)
    gy = -2.0 * (qy * qz + qw * qx)
    gz = 2.0 * (qx * qx + qy * qy) - 1.0

    p_act = tl.zeros((32,), dtype=tl.float32)
    if add_noise:
        scale_u = 2.0 / 16777216.0
        u0 = (_sapo_hash_u32(w, h_idx * 128 + o32, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        p_pos = p_pos + u0 * tl.load(PROP_NLIM_ptr + o32, mask=m29, other=0.0)
        u1 = (_sapo_hash_u32(w, h_idx * 128 + 29 + o32, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        qd_j = qd_j + u1 * tl.load(PROP_NLIM_ptr + 29 + o32, mask=m29, other=0.0)
        u2 = (_sapo_hash_u32(w, h_idx * 128 + 64 + o32, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        p_act = u2 * tl.load(PROP_NLIM_ptr + 64 + o32, mask=m29, other=0.0)

        u58 = (_sapo_hash_u32(w, h_idx * 128 + 58, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u59 = (_sapo_hash_u32(w, h_idx * 128 + 59, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u60 = (_sapo_hash_u32(w, h_idx * 128 + 60, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u61 = (_sapo_hash_u32(w, h_idx * 128 + 61, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u62 = (_sapo_hash_u32(w, h_idx * 128 + 62, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u63 = (_sapo_hash_u32(w, h_idx * 128 + 63, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        wlx = wlx + u58 * tl.load(PROP_NLIM_ptr + 58)
        wly = wly + u59 * tl.load(PROP_NLIM_ptr + 59)
        wlz = wlz + u60 * tl.load(PROP_NLIM_ptr + 60)
        gx = gx + u61 * tl.load(PROP_NLIM_ptr + 61)
        gy = gy + u62 * tl.load(PROP_NLIM_ptr + 62)
        gz = gz + u63 * tl.load(PROP_NLIM_ptr + 63)

    h_dst = (w * H_HIST + h_idx) * 93
    tl.store(OUT_H_ptr + h_dst + o32, p_pos.to(tl.bfloat16), mask=m29)
    tl.store(OUT_H_ptr + h_dst + 29 + o32, qd_j.to(tl.bfloat16), mask=m29)
    tl.store(OUT_H_ptr + h_dst + 58, wlx.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 59, wly.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 60, wlz.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 61, gx.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 62, gy.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 63, gz.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 64 + o32, p_act.to(tl.bfloat16), mask=m29)

    if WRITE_AOBS:
        a_dst = w * AOBS_DIM + h_idx * 93
        tl.store(OUT_AOBS_ptr + a_dst + o32, p_pos.to(tl.bfloat16), mask=m29)
        tl.store(OUT_AOBS_ptr + a_dst + 29 + o32, qd_j.to(tl.bfloat16), mask=m29)
        tl.store(OUT_AOBS_ptr + a_dst + 58, wlx.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 59, wly.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 60, wlz.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 61, gx.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 62, gy.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 63, gz.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 64 + o32, p_act.to(tl.bfloat16), mask=m29)


@triton.jit
def _fused_reset_aobs_pack_kernel(
    PROP_ptr,          # [N_SUB, 93] fp32
    ANC_ptr,           # [N_SUB, 9] fp32
    RERR_ptr,          # [N_SUB, 4] fp32
    PROP_NLIM_ptr,     # [93] fp32
    ANC_NLIM_ptr,      # [ANC_A_DIM] fp32
    RNG_ptr,           # [1] int32
    OUT_P_ptr,         # [N_SUB, 93] bf16
    OUT_A_ptr,         # [N_SUB, ANC_A_DIM] bf16
    OUT_H_ptr,         # [N_SUB, H_HIST, 93] bf16
    OUT_AOBS_ptr,      # [N_SUB, AOBS_DIM] bf16
    W_OFF,
    CLEAN_N,
    H_HIST: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    ANC_A_DIM: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    DEPLOYABLE: tl.constexpr,
    OBS_NOISE: tl.constexpr,
):
    lw = tl.program_id(0).to(tl.int64)
    abs_w = lw + W_OFF
    add_noise = (abs_w >= CLEAN_N) if OBS_NOISE else False
    seed = (tl.load(RNG_ptr).to(tl.int64) + 17) if OBS_NOISE else tl.full((), 0, tl.int64)
    scale_u = 2.0 / 16777216.0

    o128 = tl.arange(0, 128)
    m93 = o128 < 93
    p = tl.load(PROP_ptr + lw * 93 + o128, mask=m93, other=0.0).to(tl.float32)
    if add_noise:
        up = (_sapo_hash_u32(abs_w, o128, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        p = p + up * tl.load(PROP_NLIM_ptr + o128, mask=m93, other=0.0)
    p16 = p.to(tl.bfloat16)
    tl.store(OUT_P_ptr + lw * 93 + o128, p16, mask=m93)

    h_base = lw * (H_HIST * 93)
    a_base = lw * AOBS_DIM
    for j in tl.static_range(0, H_HIST):
        tl.store(OUT_H_ptr + h_base + j * 93 + o128, p16, mask=m93)
        tl.store(OUT_AOBS_ptr + a_base + j * 93 + o128, p16, mask=m93)

    o16 = tl.arange(0, 16)
    ma = o16 < ANC_A_DIM
    if DEPLOYABLE:
        anc = tl.load(ANC_ptr + lw * ANC_STRIDE + 3 + o16, mask=ma, other=0.0).to(tl.float32)
    else:
        m_a9 = o16 < 9
        m_r4 = (o16 >= 9) & ma
        a9 = tl.load(ANC_ptr + lw * ANC_STRIDE + o16, mask=m_a9, other=0.0).to(tl.float32)
        r4 = tl.load(RERR_ptr + lw * 4 + (o16 - 9), mask=m_r4, other=0.0).to(tl.float32)
        anc = tl.where(m_a9, a9, r4)
    if add_noise:
        ua = (_sapo_hash_u32(abs_w, 256 + o16, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        anc = anc + ua * tl.load(ANC_NLIM_ptr + o16, mask=ma, other=0.0)
    anc16 = anc.to(tl.bfloat16)
    tl.store(OUT_A_ptr + lw * ANC_A_DIM + o16, anc16, mask=ma)
    tl.store(OUT_AOBS_ptr + a_base + H_HIST * 93 + o16, anc16, mask=ma)


@triton.jit
def _merge_oracle_ema_flags_kernel(
    BR_VALID_ptr,      # [W_BR] uint8
    EMA_OVER_ptr,      # [W] uint8
    PA0_ptr,           # [W, 29] fp32
    PA2_0_ptr,         # [W, 29] fp32
    ENV_FS_ptr,        # [W] uint8
    ENV_RV_ptr,        # [W] int32
    ENV_REV_ptr,       # [W] int32
    RST_HIST_ptr,      # [N_DIRTY, HIST_ELEMS] bf16
    RST_AOBS_ptr,      # [N_DIRTY, AOBS_DIM] bf16
    RST_COBS_ptr,      # [N_DIRTY, COBS_DIM] bf16
    HIST0_ptr,         # [W, HIST_ELEMS] bf16
    AOBS0_ptr,         # [W, AOBS_DIM] bf16
    COBS0_ptr,         # [W, COBS_DIM] bf16
    BR_ONLY_OUT_ptr,   # [W_BR] uint8
    S_DIRTY,
    BR_START,
    W_BR,
    HAS_ORACLE: tl.constexpr,
    HAS_EMA: tl.constexpr,
    HAS_PA2: tl.constexpr,
    HAS_FC: tl.constexpr,
    HIST_ELEMS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    COBS_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    w = S_DIRTY + i
    is_ema = (tl.load(EMA_OVER_ptr + w) != 0) if HAS_EMA else tl.full((), 0, tl.int1)
    br_idx = w - BR_START
    in_br = ((br_idx >= 0) & (br_idx < W_BR)) if HAS_ORACLE else tl.full((), 0, tl.int1)
    is_br_raw = (tl.load(BR_VALID_ptr + br_idx) != 0) if in_br else tl.full((), 0, tl.int1)
    is_br_only = is_br_raw & (~is_ema)
    if in_br:
        tl.store(BR_ONLY_OUT_ptr + br_idx, tl.where(is_br_only, 1, 0).to(tl.uint8))

    any_dirty = is_ema | is_br_only
    if not any_dirty:
        return

    if HAS_PA2:
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        tl.store(PA2_0_ptr + w * 29 + o32, tl.load(PA0_ptr + w * 29 + o32, mask=m29, other=0.0), mask=m29)

    if HAS_FC:
        tl.store(ENV_FS_ptr + w, tl.where(is_ema, 1, 0).to(tl.uint8))
        tl.store(ENV_RV_ptr + w, tl.full((), -1, tl.int32))
        tl.store(ENV_REV_ptr + w, tl.full((), -1, tl.int32))

    cb_src = i * COBS_DIM
    cb_dst = w * COBS_DIM
    for off in tl.static_range(0, COBS_DIM, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < COBS_DIM
        tl.store(COBS0_ptr + cb_dst + idx, tl.load(RST_COBS_ptr + cb_src + idx, mask=m, other=0.0), mask=m)

    if is_br_only:
        hb_src = i * HIST_ELEMS
        hb_dst = w * HIST_ELEMS
        for off in tl.static_range(0, HIST_ELEMS, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            m = idx < HIST_ELEMS
            tl.store(HIST0_ptr + hb_dst + idx, tl.load(RST_HIST_ptr + hb_src + idx, mask=m, other=0.0), mask=m)
        ab_src = i * AOBS_DIM
        ab_dst = w * AOBS_DIM
        for off in tl.static_range(0, AOBS_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            m = idx < AOBS_DIM
            tl.store(AOBS0_ptr + ab_dst + idx, tl.load(RST_AOBS_ptr + ab_src + idx, mask=m, other=0.0), mask=m)


@triton.jit
def _bwd_inject_gr_sc_kernel(
    BAD_ptr,           # [W] uint8
    RSCALE_ptr,        # [1] fp32
    SC_DQ_ptr,         # [W, 29] fp32
    GR_ptr,            # [W] fp32 (out)
    GQ_ptr,            # [W, 36] fp32 (in/out)
    HAS_SC: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    bad = tl.load(BAD_ptr + w) != 0
    rscale = tl.load(RSCALE_ptr)
    gr = tl.where(bad, 0.0, rscale)
    tl.store(GR_ptr + w, gr)
    if HAS_SC:
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        gq = tl.load(GQ_ptr + w * 36 + 7 + o32, mask=m29, other=0.0)
        sc = tl.load(SC_DQ_ptr + w * 29 + o32, mask=m29, other=0.0)
        tl.store(GQ_ptr + w * 36 + 7 + o32, gq - sc * gr, mask=m29)


def _parse_float_list(vals: list[str] | None) -> list[float]:
    if not vals:
        return []
    out: list[float] = []
    for item in vals:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(float(tok))
    return out


def _parse_int_tuple(val: str | None) -> tuple[int, ...]:
    if not val:
        return ()
    return tuple(int(tok.strip()) for tok in str(val).split(",") if tok.strip() and int(tok.strip()) > 0)


def _fmt_wall_tag(sec: float, *, is_mins: bool) -> str:
    if is_mins:
        m = sec / 60.0
        if abs(m - round(m)) < 1e-6:
            return f"wall_{int(round(m))}m"
        return f"wall_{m:g}m"
    return f"wall_{int(round(sec))}s"


class _UniformResetSampler:
    """Lightweight CUDA-Graph-safe uniform frame sampler fallback for non-BONES clip libraries."""

    def __init__(self, task: G1TrackingTask):
        valid_idx = torch.nonzero(task.valid_frames, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()
        self.valid_idx = valid_idx
        self.n_valid = max(int(valid_idx.shape[0]), 1)
        self.device = task.device

    @torch.no_grad()
    def sample_frames_into(self, out_frames: torch.Tensor) -> None:
        r = torch.randint(0, self.n_valid, out_frames.shape, device=self.device, dtype=torch.int64)
        out_frames.copy_(self.valid_idx[r])

    @torch.no_grad()
    def update(self, *args: Any, **kwargs: Any) -> None:
        return


def apply_bare_sim_overrides(args: argparse.Namespace) -> None:
    """Apply unconstrained bare-sim 2x2 fairness overrides (no noise, no DR, no SC, friction=1.0)."""
    if not bool(getattr(args, "bare_sim", False)):
        return
    args.no_obs_noise = True
    args.no_reset_noise = True
    args.no_dr = True
    args.train_floor_friction = 1.0
    args.clean_env_share = 0.0
    args.sc_body_weight = 0.0
    args.sc_leg_weight = 0.0
    args.sc_project_soft_limits = False
    args.sc_pinit_gap = 0.0
    args.mid_pa_jitter = 0.0
    args.reset_push = 0.0


class SAPOTrainer:
    """100% CUDA-Graph-captured MimicDuo-Pelvis first-order Max-Ent FOAC trainer on G1CUDA."""

    def __init__(self, args: argparse.Namespace):
        apply_bare_sim_overrides(args)
        self.args = args
        self.device = torch.device(args.device)
        dev = self.device
        self.term_pen = None if args.no_term_penalty else tuple(args.term_penalty)
        self.goal_offsets = parse_goal_offsets(getattr(args, "goal_offsets", ""))
        if self.goal_offsets is not None:
            args.goal_steps = len(self.goal_offsets)

        self.root_anchor_mode = str(getattr(args, "root_anchor_mode", "pelvis"))
        self.anchor_pelvis = self.root_anchor_mode == "pelvis"
        self.bare_sim = bool(getattr(args, "bare_sim", False))
        self.use_pi_body = bool(getattr(args, "actor_pi_body", False))
        self.pi_body_dim = PI_BODY_DIM if self.use_pi_body else 0

        bones_src = getattr(args, "bones_mmap_dir", None) or args.bones_pt
        self.task = G1TrackingTask(
            device=dev,
            clips=args.clips,
            goal_steps=args.goal_steps,
            goal_offsets=self.goal_offsets,
            action_range=args.action_range,
            residual_action=args.residual_action,
            term_penalty=self.term_pen,
            nablamimic_dir=args.nablamimic_dir,
            bones_pt=bones_src,
            max_episode_steps=args.max_episode_steps,
            actor_obs_mode=args.actor_obs_mode,
            obs_hist=args.obs_hist,
            use_mberr=args.use_mberr,
            ori_mode=args.ori_mode,
            baked_path=args.g1_model,
            anchor_pelvis=self.anchor_pelvis,
            use_pi_body=self.use_pi_body,
            async_ref_h2d=bool(bones_src is not None and dev.type == "cuda"),
        )
        self.is_bones = bool(self.task.is_bones)
        self.bones_lib = self.task.bones_lib

        tp_w, tp_dz0, tp_dg0 = self.term_pen if self.term_pen is not None else (0.0, 0.08, 0.10)
        self.w_action_rate = float(getattr(args, "w_action_rate", -0.1))
        self.w_action_acc = float(getattr(args, "w_action_acc", 0.0))
        self.use_action_acc = self.w_action_acc != 0.0
        self.sharp_body_frac = float(getattr(args, "sharp_body_frac", 0.0))
        self.task._dr_mu_lo = float(getattr(args, "dr_mu_lo", 0.3))
        self.task._dr_mu_hi = float(getattr(args, "dr_mu_hi", 1.2))
        task_kw = dict(
            substeps=args.g1_substeps,
            dt=args.g1_dt,
            max_iterations=args.g1_max_iters,
            solver_tol=1e-4,
            floor_friction=float(getattr(args, "train_floor_friction", 1.0)),
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=dev,
            model_path=args.g1_model,
            residual_action=args.residual_action,
            action_rate_setpoint=True,
            w_action_rate=self.w_action_rate,
            w_action_acc=self.w_action_acc,
            sharp_body_frac=self.sharp_body_frac,
            tp_w=tp_w,
            tp_dz0=tp_dz0,
            tp_dtilt0=tp_dg0,
        )
        _eng_supports_pelvis = "anchor_pelvis" in inspect.signature(G1TaskEngine.__init__).parameters
        if _eng_supports_pelvis:
            task_kw["anchor_pelvis"] = self.anchor_pelvis
        self._need_pelvis_ori_fallback = bool(self.anchor_pelvis and (not _eng_supports_pelvis))
        self._task_kw_base = dict(task_kw)
        self.w = int(args.num_envs)
        self.h = int(args.horizon)
        self.h_max = max(
            self.h,
            int(getattr(args, "mid_horizon", 0) or self.h),
            int(getattr(args, "stage2_horizon", 0) or self.h),
        )
        self.sim = G1TaskEngine(self.w, max_horizon=self.h_max, **task_kw)
        self.sim.warmup()
        self.dr_kp_lo = float(getattr(args, "dr_kp_lo", 1.0))
        self.dr_kp_hi = float(getattr(args, "dr_kp_hi", 1.0))
        self.dr_kd_lo = float(getattr(args, "dr_kd_lo", 1.0))
        self.dr_kd_hi = float(getattr(args, "dr_kd_hi", 1.0))
        self.dr_mass_lo = float(getattr(args, "dr_mass_lo", 0.0))
        self.dr_mass_hi = float(getattr(args, "dr_mass_hi", 0.0))
        _dr_on = not bool(getattr(args, "no_dr", False))
        self.use_dr_kp = _dr_on and (abs(self.dr_kp_lo - 1.0) > 1e-6 or abs(self.dr_kp_hi - 1.0) > 1e-6)
        self.use_dr_kd = _dr_on and (abs(self.dr_kd_lo - 1.0) > 1e-6 or abs(self.dr_kd_hi - 1.0) > 1e-6)
        self.use_dr_mass = _dr_on and (abs(self.dr_mass_lo) > 1e-6 or abs(self.dr_mass_hi) > 1e-6)
        self._dr_kp_buf = torch.ones((self.w, G1_NU), dtype=torch.float32, device=dev) if self.use_dr_kp else None
        self._dr_kd_buf = torch.ones((self.w, G1_NU), dtype=torch.float32, device=dev) if self.use_dr_kd else None
        self._dr_mass_buf = torch.zeros((self.w,), dtype=torch.float32, device=dev) if self.use_dr_mass else None
        if self._dr_kp_buf is not None:
            self.sim.set_kp_scale(self._dr_kp_buf)
        if self._dr_kd_buf is not None:
            self.sim.set_kd_scale(self._dr_kd_buf)
        if self._dr_mass_buf is not None:
            self.sim.set_torso_mass_add(self._dr_mass_buf)

        self.dr_delay_prob = float(getattr(args, "dr_delay_prob", 0.0)) if _dr_on else 0.0
        self.dr_delay_max = float(getattr(args, "dr_delay_max", 0.0)) if _dr_on else 0.0
        self.dr_delay_start_iter = int(getattr(args, "dr_delay_start_iter", 0))
        self.dr_delay_ramp_iters = int(getattr(args, "dr_delay_ramp_iters", 0))
        self.dr_delay_discrete = bool(getattr(args, "dr_delay_discrete", False))
        self.use_dr_delay = (self.dr_delay_prob > 0.0) and (self.dr_delay_max > 0.0)
        self._dr_delay_d = torch.zeros((self.w, 1), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._dr_delay_scale_t = torch.tensor(
            [1.0 if (self.use_dr_delay and self.dr_delay_start_iter <= 0 and self.dr_delay_ramp_iters <= 0) else 0.0],
            dtype=torch.float32, device=dev,
        )
        self._ctrl_delay_prev = torch.zeros((self.w, G1_NU), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._ctrl_delay_tmp = torch.empty((self.w, G1_NU), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._d_eff_buf = torch.zeros((self.w, 1), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._zero_d_eff = torch.zeros((self.w, 1), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._gctrl_delay_carry = torch.zeros((self.w, G1_NU), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._gctrl_delay_out = torch.empty((self.w, G1_NU), dtype=torch.float32, device=dev) if self.use_dr_delay else None
        self._dr_need_resample = torch.ones((self.w,), dtype=torch.bool, device=dev)

        self.dr_mid_push_prob = float(getattr(args, "dr_mid_push_prob", 0.0)) if _dr_on else 0.0
        self.dr_mid_push_xy = float(getattr(args, "dr_mid_push_xy", 0.0))
        self.dr_mid_push_ang = float(getattr(args, "dr_mid_push_ang", 0.0))
        self.dr_mid_push_start_iter = int(getattr(args, "dr_mid_push_start_iter", 0))
        self.dr_mid_push_ramp_iters = int(getattr(args, "dr_mid_push_ramp_iters", 0))
        self.use_dr_mid_push = (self.dr_mid_push_prob > 0.0) and (self.dr_mid_push_xy > 0.0 or self.dr_mid_push_ang > 0.0)
        self._mid_push_scale_t = torch.tensor(
            [1.0 if (self.use_dr_mid_push and self.dr_mid_push_start_iter <= 0 and self.dr_mid_push_ramp_iters <= 0) else 0.0],
            dtype=torch.float32, device=dev,
        )
        if self.is_bones and self.bones_lib is not None:
            self.bones_lib.bind_engine(self.sim)

        aobs_sym = (
            build_aobs_map(args.actor_obs_mode, args.obs_hist, self.task.goal_steps, use_pi_body=self.use_pi_body)
            if args.sym
            else None
        )
        cobs_sym = build_cobs_map(self.task.goal_steps, args.use_mberr) if args.sym else None
        emb_norm = "rms" if args.sym else "ln"

        self.pi_body_no_norm = bool(getattr(args, "pi_body_no_norm", False)) and self.use_pi_body
        _anc_a_dim_init = 6 if (args.actor_obs_mode == "deployable") else 13
        _pb_off_init = int(self.task.obs_hist) * int(self.task.hist_frame_dim) + _anc_a_dim_init
        _actor_freeze_slice = (_pb_off_init, _pb_off_init + self.pi_body_dim) if self.pi_body_no_norm else None

        self.actor_obs_norm = (
            FastRunningNorm(
                self.task.actor_obs_dim,
                device=dev,
                eps=args.obs_norm_eps,
                sym_map=aobs_sym,
                freeze_slice=_actor_freeze_slice,
            )
            if args.obs_norm
            else None
        )
        self.critic_obs_norm = (
            FastRunningNorm(self.task.critic_obs_dim, device=dev, eps=args.obs_norm_eps, sym_map=cobs_sym)
            if args.obs_norm
            else None
        )

        goal_enc_dim = int(getattr(args, "goal_enc_dim", 0))
        goal_dim = int(self.task.actor_goal_ref_dim) if goal_enc_dim > 0 else 0
        goal_enc_hidden = _parse_int_tuple(getattr(args, "goal_enc_hidden", "512,256")) if goal_enc_dim > 0 else ()
        self.pi_skip = max(int(getattr(args, "pi_skip", 0)), 0)
        goal_frame_dim = int(self.task.actor_goal_ref_dim) // max(int(self.task.goal_steps), 1)
        goal_skip_dim = (min(self.pi_skip, int(self.task.goal_steps)) * goal_frame_dim) if (goal_enc_dim > 0 and self.pi_skip > 0) else 0
        actor_hidden_dims = _parse_int_tuple(getattr(args, "actor_hidden_dims", "")) or None
        self.action_head_beta = float(getattr(args, "action_head_beta", 0.0))
        self.startup_cfg = StartupAlignConfig(
            fresh_mode=str(getattr(args, "fresh_mode", "off")),  # type: ignore[arg-type]
            frame0_align_frac=float(getattr(args, "frame0_align_frac", 0.0)),
            mid_pa_jitter=float(getattr(args, "mid_pa_jitter", 0.08)),
        )

        self.actor_mod = FlashSACActor(
            num_blocks=args.actor_blocks,
            input_dim=self.task.actor_obs_dim,
            hidden_dim=args.actor_hidden,
            action_dim=self.task.action_dim,
            norm_type="ln",
            emb_norm_type=emb_norm,
            act="silu",
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
            mean_scale=args.actor_mean_scale,
            std_bias_init=args.std_bias_init,
            goal_dim=goal_dim,
            goal_enc_dim=goal_enc_dim,
            goal_enc_hidden=goal_enc_hidden,
            goal_skip_dim=goal_skip_dim,
            hidden_dims=actor_hidden_dims,
            action_head_beta=self.action_head_beta,
            device=dev,
        ).to(dev)
        has_ema = (float(args.actor_ema_tau) > 0.0) or (args.ema_tau_start is not None)
        self.eval_actor_mod = copy.deepcopy(self.actor_mod).to(dev) if has_ema else None
        if self.eval_actor_mod is not None:
            self.eval_actor_mod.eval()
            for p in self.eval_actor_mod.parameters():
                p.requires_grad_(False)

        _init_ckpt_path = str(getattr(args, "init_ckpt", "") or "").strip()
        _init_ckpt = None
        if _init_ckpt_path:
            _init_ckpt = torch.load(_init_ckpt_path, map_location="cpu", weights_only=False)
            self.actor_mod.load_state_dict(_init_ckpt["actor"], strict=True)
            if self.eval_actor_mod is not None:
                _ea_sd = _init_ckpt.get("eval_actor") or _init_ckpt["actor"]
                self.eval_actor_mod.load_state_dict(_ea_sd, strict=True)
            if self.actor_obs_norm is not None and _init_ckpt.get("actor_obs_norm") is not None:
                self.actor_obs_norm.load_state_dict(_init_ckpt["actor_obs_norm"])
            if self.critic_obs_norm is not None and _init_ckpt.get("critic_obs_norm") is not None:
                self.critic_obs_norm.load_state_dict(_init_ckpt["critic_obs_norm"])

        self.action_range = float(self.task.action_range)
        self.critic_dist = str(getattr(args, "critic_dist", "scalar_huber"))
        self.scalar_huber_delta = float(getattr(args, "scalar_huber_delta", 1.0))
        self.critic_every = max(int(getattr(args, "critic_every", 1)), 1)
        self.v_updates_target = max(int(args.v_updates), 1)
        _early_vu = int(getattr(args, "early_v_updates", 0) or 0)
        _mid_vu = int(getattr(args, "mid_v_updates", 0) or 0)
        self.v_updates = max(_early_vu, 1) if _early_vu > 0 else self.v_updates_target
        self.v_updates_max = max(self.v_updates_target, self.v_updates, _mid_vu, 1)
        self.save_critic_in_wall_ckpt = getattr(args, "save_critic_in_wall_ckpt", None)
        self.lr_boost_mult = float(getattr(args, "lr_boost_mult", 1.0))
        self.lr_boost_hold = int(getattr(args, "lr_boost_hold", 0))
        self.lr_boost_decay = int(getattr(args, "lr_boost_decay", 0))
        self.lr_decay_start = int(getattr(args, "lr_decay_start", 0))
        self._q0_f32 = self.task.q0.to(dev).float().contiguous()

        self.fast_actor = FastActor(
            self.actor_mod,
            eval_actor=self.eval_actor_mod,
            lr_init=(0.0 if (_init_ckpt is not None and int(args.lr_warmup_iters) > 0) else args.lr_actor),
            lr_peak=args.lr_actor,
            lr_end=args.lr_actor_end,
            warmup_steps=args.lr_warmup_iters,
            decay_steps=max(args.lr_decay_iters, 1),
            max_norm=0.0,
            ema_tau=args.actor_ema_tau,
            ema_tau_start=args.ema_tau_start,
            ema_ramp_steps=args.ema_ramp_steps,
            ema_tau_mid=float(getattr(args, "ema_tau_mid", 0.0)),
            ema_mid_steps=int(getattr(args, "ema_mid_steps", 0)),
            ema_end_steps=int(getattr(args, "ema_end_steps", 0)),
            opt_type=args.opt,
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=args.muon_steps,
            obs_norm=self.actor_obs_norm,
            sym_in_map=aobs_sym,
            use_sym_fast_gemm=bool(args.sym),
            hoist_goal_bwd=bool(args.sym),
            pi_muon_in=bool(getattr(args, "pi_muon_in", False)),
            pi_white=float(getattr(args, "pi_white", 0.0)),
            pi_white_every=int(getattr(args, "pi_white_every", 10)),
            pi_white_in_only=bool(getattr(args, "pi_white_in_only", False)),
            actor_wd=float(getattr(args, "actor_wd", 0.0)),
            actor_wd_head=bool(getattr(args, "actor_wd_head", True)),
            rollout_fp8=bool(getattr(args, "actor_rollout_fp8", False)),
        )
        self.fast_actor.pack.boost_mult = self.lr_boost_mult
        self.fast_actor.pack.boost_hold = self.lr_boost_hold
        self.fast_actor.pack.boost_decay = self.lr_boost_decay
        self.fast_actor.pack.decay_start = self.lr_decay_start
        self.fast_actor.pack.lr_mid = float(getattr(args, "lr_actor_mid", 0.0))
        self.fast_actor.pack.lr_mid_step = int(getattr(args, "lr_mid_iters", 0))

        critic_type = "scalar" if self.critic_dist in ("scalar", "scalar_huber", "scalar_mse") else "c51"
        self.v_mod = FlashSACDoubleCritic(
            num_blocks=args.critic_blocks,
            input_dim=self.task.critic_obs_dim,
            hidden_dim=args.critic_hidden,
            num_bins=args.num_atoms,
            min_v=args.critic_min_v,
            max_v=args.critic_max_v,
            num_qs=2,
            norm_type="ln",
            emb_norm_type=emb_norm,
            act="silu",
            critic_type=critic_type,
            critic_dist=self.critic_dist,
            zero_init_head=args.zero_init_critic_head,
            device=dev,
        ).to(dev)
        if _init_ckpt is not None and _init_ckpt.get("critic") is not None:
            self.v_mod.load_state_dict(_init_ckpt["critic"], strict=True)
        self.target_v_mod = copy.deepcopy(self.v_mod).to(dev)
        self.target_v_mod.eval()
        for p in self.target_v_mod.parameters():
            p.requires_grad_(False)

        crit_step_mult = self.v_updates_target
        self.fast_v = FastDoubleCritic(
            self.v_mod,
            self.target_v_mod,
            lr_init=(0.25 * args.lr_critic if (_init_ckpt is not None and int(args.lr_warmup_iters) > 0) else args.lr_critic),
            lr_peak=args.lr_critic,
            lr_end=args.lr_critic_end,
            warmup_steps=args.lr_warmup_iters * crit_step_mult,
            decay_steps=max(args.lr_decay_iters * crit_step_mult, 1),
            max_norm=args.critic_grad_clip,
            tau=args.tau,
            cobs_dim=self.task.critic_obs_dim,
            action_dim=0,
            critic_dist=self.critic_dist,
            hlg_sigma_ratio=args.hlg_sigma_ratio,
            scalar_huber_delta=self.scalar_huber_delta,
            opt_type=args.opt,
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=args.muon_steps,
            obs_norm=self.critic_obs_norm,
            sym_cobs_map=cobs_sym,
            use_sym_fast_gemm=bool(args.sym),
        )
        self.fast_v.pack.boost_mult = self.lr_boost_mult
        self.fast_v.pack.boost_hold = self.lr_boost_hold * crit_step_mult
        self.fast_v.pack.boost_decay = self.lr_boost_decay * crit_step_mult
        self.fast_v.pack.decay_start = self.lr_decay_start * crit_step_mult
        self.fast_v.pack.lr_mid = float(getattr(args, "lr_critic_mid", 0.0))
        self.fast_v.pack.lr_mid_step = int(getattr(args, "lr_mid_iters", 0)) * crit_step_mult
        if getattr(args, "v_tau_start", None) is not None and float(args.v_tau_start) > 0.0:
            self.fast_v.pack.tau_start = float(args.v_tau_start)
            self.fast_v.pack.ema_ramp_steps = max(int(getattr(args, "v_tau_ramp_steps", 20000)), 1)
            self.fast_v.pack.anneal_ema = True

        # Auto-tuned SAC entropy temperature
        self.target_entropy = resolve_target_entropy(self.task.action_dim, args.target_sigma)
        self.log_temp_t = torch.tensor([math.log(max(args.temp_init, 1e-6))], dtype=torch.float32, device=dev)
        self.alpha_t = torch.tensor([max(args.temp_init, 1e-6)], dtype=torch.float32, device=dev)
        if _init_ckpt is not None:
            if _init_ckpt.get("log_temp") is not None:
                _lt = float(_init_ckpt["log_temp"])
                self.log_temp_t.fill_(_lt)
                self.alpha_t.fill_(math.exp(_lt))
            _ac = float(self.actor_obs_norm.count.item()) if self.actor_obs_norm is not None else 0.0
            _cc = float(self.critic_obs_norm.count.item()) if self.critic_obs_norm is not None else 0.0
            _has_c = int(_init_ckpt.get("critic") is not None)
            print(
                f"[MimicDuo] Warm-started from --init-ckpt={_init_ckpt_path} "
                f"(actor+eval_actor+critic={_has_c}, "
                f"aNorm_c={_ac:.2e}, cNorm_c={_cc:.2e}, alpha={float(self.alpha_t.item()):.5f})",
                flush=True,
            )
        self.temp_m_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_v_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_step_t = torch.zeros((1,), dtype=torch.int32, device=dev)

        self.reward_normalizer = FastRewardNormalizer(gamma=args.gamma, g_max=5.0, device=dev)
        self.reward_normalizer._ensure_g_r_shape(self.w)
        _mw_s = getattr(args, "max_wall_s", None)
        self.total_wall_s: float | None = (
            float(args.max_wall_mins) * 60.0
            if getattr(args, "max_wall_mins", None) is not None
            else (float(_mw_s) if (_mw_s is not None and float(_mw_s) > 0.0) else None)
        )
        self.failure_curr: BonesFailureCurriculum | None = None
        if self.is_bones:
            assert self.bones_lib is not None
            if args.reset_sampling == "failure_curriculum":
                t1_shares_active = (
                    float(getattr(args, "tier1_moments_share", 0.0)) > 0.0
                    or float(getattr(args, "tier1_moments_late_share", -1.0)) > 0.0
                    or float(getattr(args, "tier1_postures_share", 0.0)) > 0.0
                    or float(getattr(args, "tier1_postures_late_share", -1.0)) > 0.0
                )
                t1_pt_arg = resolve_tier1_tables_path(
                    getattr(args, "tier1_tables", "") or None,
                    getattr(self.bones_lib, "source_dir", None),
                    shares_active=t1_shares_active,
                )
                self.failure_curr = BonesFailureCurriculum(
                    self.bones_lib,
                    self.w,
                    args.max_episode_steps,
                    review_share=float(args.review_share),
                    reverse_share=float(args.reverse_share),
                    start_iters=int(args.review_start_iters),
                    review_capacity=int(args.review_capacity),
                    review_levels=int(args.review_levels),
                    review_recent=int(args.review_recent),
                    reverse_max_lead=int(args.reverse_max_lead),
                    reverse_top_k=int(args.reverse_top_k),
                    use_carried_states=bool(args.use_carried_states),
                    seed=int(args.seed),
                    review_share_end=getattr(args, "review_share_end", None),
                    reverse_share_end=getattr(args, "reverse_share_end", None),
                    stage2_start_frac=float(getattr(args, "stage2_start_frac", 0.5)),
                    stage2_ramp_frac=float(getattr(args, "stage2_ramp_frac", 0.2)),
                    total_wall_s=self.total_wall_s,
                    exam_every_s=float(args.exam_every_s) if float(args.exam_every_s) > 0.0 else 300.0,
                    exam_every_s_stage2=getattr(args, "exam_every_s_stage2", None),
                    real_falls_only=bool(getattr(args, "real_falls_only", False)),
                    stage2_real_falls_only=bool(getattr(args, "stage2_real_falls_only", False)),
                    real_fall_top_k=int(getattr(args, "real_fall_top_k", 0)),
                    real_fall_fallback_top_k=int(getattr(args, "real_fall_fallback_top_k", 64)),
                    frontier_share=float(getattr(args, "frontier_share", 0.0)),
                    frontier_share_end=getattr(args, "frontier_share_end", None),
                    frontier_win_frames=int(getattr(args, "frontier_win_frames", 50)),
                    hard_floor_q=float(getattr(args, "hard_floor_q", 0.0)),
                    tier1_tables_pt=t1_pt_arg,
                    tier1_moments_share=float(getattr(args, "tier1_moments_share", 0.0)),
                    tier1_moments_late_share=float(getattr(args, "tier1_moments_late_share", -1.0)),
                    tier1_postures_share=float(getattr(args, "tier1_postures_share", 0.0)),
                    tier1_postures_late_share=float(getattr(args, "tier1_postures_late_share", -1.0)),
                    tier1_after_hard=bool(getattr(args, "tier1_after_hard", False)),
                    tier1_stage2_scale=float(getattr(args, "tier1_stage2_scale", 1.0)),
                    stage2_start_iter=int(getattr(args, "stage2_start_iter", -1)),
                    stage2_ramp_iters=int(getattr(args, "stage2_ramp_iters", -1)),
                    curriculum_cache_pt=(getattr(args, "curriculum_cache", "") or None),
                )
                self.sampler = self.failure_curr
            else:
                self.sampler = ScalableBonesSampler(
                    self.bones_lib,
                    self.w,
                    mode=args.reset_sampling,
                    def_share=args.def_share,
                    fail_reset=args.fail_reset,
                )
        else:
            self.sampler = _UniformResetSampler(self.task)

        # Hybrid W_online + W_branch G1CUDA OracleBranch off-state parallel branching
        self.hist_frame_dim = int(self.task.hist_frame_dim)
        oracle_frac = float(getattr(args, "oracle_branch_frac", 0.0))
        self.oracle_mgr: OracleBranchManager | None = None
        self._oracle_false_br: torch.Tensor | None = None
        self._oracle_neg1_br: torch.Tensor | None = None
        if oracle_frac > 0.0:
            w_online = max(1, min(self.w - 1, int(self.w * (1.0 - oracle_frac))))
            br_start = w_online
            br_count = self.w - w_online
            self.oracle_mgr = OracleBranchManager(
                total_envs=self.w,
                w_online=w_online,
                branch_start=br_start,
                branch_count=br_count,
                obs_hist=int(self.task.obs_hist),
                proprio_dim=self.hist_frame_dim,
                hard_frac=float(getattr(args, "oracle_hard_frac", 0.5)),
                hard_frac_end=float(getattr(args, "oracle_hard_frac_end", 0.85)),
                branch_clean_physics=bool(getattr(args, "oracle_clean_phys", False)),
                device=dev,
            )
            self._oracle_false_br = torch.zeros((self.oracle_mgr.w_branch,), dtype=torch.bool, device=dev)
            self._oracle_neg1_br = torch.full((self.oracle_mgr.w_branch,), -1, dtype=torch.int32, device=dev)
            if self.failure_curr is not None:
                self.failure_curr.attach_oracle_pool(self.oracle_mgr.pool, online_envs=0)

        # Native Analytic CUDA Capsule Self-Collision Clearance & Optional P_init
        sc_bin = getattr(args, "sc_bin", None) or str(DEFAULT_SC_BIN)
        self.sc_cost: G1SelfCollisionCost | None = (
            G1SelfCollisionCost(
                dev,
                leg_weight=float(args.sc_leg_weight),
                leg_margin=float(args.sc_leg_margin),
                body_weight=float(args.sc_body_weight),
                body_margin=float(args.sc_body_margin),
                body_floor=float(args.sc_body_floor),
                quad_barrier=bool(getattr(args, "sc_quad", False)),
                project_soft_limits=bool(getattr(args, "sc_project_soft_limits", False)),
                soft_limit_ratio=float(getattr(args, "sc_soft_limit_ratio", 0.90)),
                bin_path=sc_bin,
            )
            if (float(args.sc_leg_weight) > 0.0 or float(args.sc_body_weight) > 0.0)
            else None
        )
        self.leg_sep: G1LegSeparator | None = (
            G1LegSeparator(
                self.task.ctrl_lo,
                self.task.ctrl_hi,
                dev,
                gap=float(args.sc_pinit_gap),
                bin_path=sc_bin,
            )
            if float(args.sc_pinit_gap) > 0.0
            else None
        )

        # ReferenceActionPrior velocity feedforward & Clean-env share
        self.action_prior_rho = float(args.action_prior_rho)
        self._prior_vel_coeff_act = (
            (self.action_prior_rho * KD_OVER_KP_G1)
            / (self.task.action_scale.to(dev).float() * float(self.task.action_range))
        ).contiguous()
        self._act_exec_buf = torch.empty((self.w, G1_NU), dtype=torch.float32, device=dev)

        self.clean_n = max(0, min(self.w, int(round(self.w * float(args.clean_env_share)))))

        # G1CUDA Full-Library Incremental Real-Physics Exam
        self.exam_runner: G1CudaFullLibraryExam | None = (
            G1CudaFullLibraryExam(
                self.bones_lib,
                self.task,
                width=int(args.exam_width),
                dt=0.005,
                substeps=4,
                max_iters=12,
                model_path=args.g1_model,
                residual_action=bool(args.residual_action),
                action_range=float(self.task.action_range),
                action_prior_rho=self.action_prior_rho,
                obs_hist=int(self.task.obs_hist),
                goal_steps=int(self.task.goal_steps),
                segment=int(args.exam_segment),
                runup=int(args.exam_runup),
                leg_separator=self.leg_sep,
                incremental=bool(getattr(args, "exam_incremental", False)),
                near_thresh=float(getattr(args, "exam_near_thresh", 0.35)),
                rot_period=int(getattr(args, "exam_rot_period", 8)),
                first_frac=float(getattr(args, "exam_first_frac", 1.0)),
                reexam_include_mirror=bool(getattr(args, "exam_reexam_mirror", True)),
                legacy_idx_shard=bool(getattr(args, "exam_legacy_idx_shard", False)),
                track_ori_bad=bool(getattr(args, "exam_track_ori_bad", False)),
                anchor_pelvis=self.anchor_pelvis,
            )
            if (self.is_bones and (float(args.exam_every_s) > 0.0 or int(getattr(args, "exam_every_iters", 0)) > 0))
            else None
        )

        # Real-Physics EMA Deployment Stream
        self.ema_stream_frac = float(getattr(args, "ema_stream_frac", 0.0))
        self.ema_stream: RealPhysicsEMAStream | None = (
            RealPhysicsEMAStream(
                self.task,
                width=int(getattr(args, "ema_stream_width", 2048)),
                steps_per_iter=int(getattr(args, "ema_stream_steps", 2)),
                dt=float(args.g1_dt),
                substeps=int(args.g1_substeps),
                max_iters=int(args.g1_max_iters),
                floor_friction=1.0,
                model_path=args.g1_model,
                sc_bin=sc_bin,
                sc_pinit_gap=float(args.sc_pinit_gap),
                leg_separator=self.leg_sep,
                residual_action=bool(args.residual_action),
                action_range=float(self.action_range),
                action_prior_rho=self.action_prior_rho,
                obs_applied_action=False,
                obs_hist=int(self.task.obs_hist),
                goal_steps=int(self.task.goal_steps),
                priority_mix=float(getattr(args, "ema_stream_priority_mix", 0.0)),
                use_bf16_actor=True,
                anchor_pelvis=self.anchor_pelvis,
                device=dev,
            )
            if self.ema_stream_frac > 0.0
            else None
        )
        self._true_w = torch.ones((self.w,), dtype=torch.bool, device=dev)
        self._neg1_w = torch.full((self.w,), -1, dtype=torch.int32, device=dev)

        # Actor-Only Late Explicit Survival Barrier (zero-recapture GPU P_t)
        self.actor_fail_penalty = float(getattr(args, "actor_fail_penalty", 0.0))
        self.actor_fail_tau_z = float(getattr(args, "actor_fail_tau_z", 0.015))
        self.actor_fail_tau_g = float(getattr(args, "actor_fail_tau_g", 0.03))
        self._actor_fail_P_t = torch.zeros((1,), dtype=torch.float32, device=dev)

        # Mid-Clip History De-Aliasing
        self.mid_hist_from_ref = bool(getattr(args, "mid_hist_from_ref", False))
        self._rst_used_carry = torch.zeros((self.w,), dtype=torch.bool, device=dev)
        self._mid_hist_mask = torch.zeros((self.w,), dtype=torch.bool, device=dev)
        self._mid_ref_prop_buf = (
            torch.empty((self.w, self.hist_frame_dim), dtype=torch.float32, device=dev)
            if self.mid_hist_from_ref
            else None
        )

        # Static config & references
        w, h, hmax = self.w, self.h, self.h_max
        self.gamma = float(args.gamma)
        self.td_lambda = float(args.td_lambda)
        self.kappa = float(args.sob_kappa)
        self.sob_clip = str(args.sob_clip)
        self.actor_grad_clip = float(args.actor_grad_clip)
        self.v_bound: float | None = (
            max(abs(float(args.critic_min_v)), abs(float(args.critic_max_v)))
            if bool(getattr(args, "v_bound", False))
            else None
        )
        self.clip_end_pre = str(getattr(args, "clip_end_boot", "next")) == "pre"
        self.dr = not args.no_dr
        self.obs_noise = not args.no_obs_noise
        self.reset_noise = not args.no_reset_noise
        self.with_term_penalty = self.term_pen is not None
        self.deployable = self.task.actor_obs_mode == "deployable"
        self.obs_hist = int(self.task.obs_hist)
        self.use_mberr = bool(self.task.use_mberr)
        self.ori_mode = str(self.task.ori_mode)
        self.anc_a_dim = 6 if self.deployable else 13
        self._anc_a_buf_dim = self.anc_a_dim
        self._pi_prop_off = (self.obs_hist - 1) * self.hist_frame_dim
        self._pi_body_off = self.obs_hist * self.hist_frame_dim + self.anc_a_dim
        self._a_gref_off = self.task.actor_obs_dim - self.task.actor_goal_ref_dim
        self._c_gref_off = (106 + BM_MBERR_DIM) if self.use_mberr else 106
        self.norm_stride = max(h // 4, 1)

        # Tier-1 #4: Initial velocity perturbation (XMimic v6 reset_push, S2R only; disabled by --bare-sim)
        self.reset_push = float(getattr(args, "reset_push", 0.0))
        self.reset_push_size = float(getattr(args, "reset_push_size", 1.6))
        self.reset_push_no_start = bool(getattr(args, "reset_push_no_start", False))
        self.reset_push_start_frac = float(getattr(args, "reset_push_start_frac", 0.0))
        self.reset_push_start_iter = int(getattr(args, "reset_push_start_iter", -1))
        self.reset_push_ramp_iters = max(int(getattr(args, "reset_push_ramp_iters", 0)), 0)
        self.reset_push_init_scale = float(min(max(float(getattr(args, "reset_push_init_scale", 0.25)), 0.0), 1.0))
        _rp_delayed = self.reset_push_start_iter > 0 or self.reset_push_start_frac > 0.0
        _rp_init_s = 0.0 if _rp_delayed else (self.reset_push_init_scale if self.reset_push_ramp_iters > 0 else 1.0)
        self._reset_push_scale_t = torch.tensor(
            [_rp_init_s],
            dtype=torch.float32,
            device=dev,
        )
        if self.pi_body_no_norm and self.actor_obs_norm is not None:
            assert self.actor_obs_norm.freeze_lo == self._pi_body_off, (
                f"pi_body freeze_lo={self.actor_obs_norm.freeze_lo} != _pi_body_off={self._pi_body_off}"
            )
        _rpl = torch.empty((1, G1_NV), dtype=torch.float32, device=dev)
        _rpl[0, 0:3] = 0.6 * self.reset_push_size
        _rpl[0, 3:6] = 1.2 * self.reset_push_size
        _rpl[0, 6:35] = 1.5 * self.reset_push_size
        self._reset_push_lim = _rpl

        if args.short_long_ep and args.max_episode_steps > 125:
            mep = torch.full((w,), args.max_episode_steps, dtype=torch.int32, device=dev)
            mep[: (3 * w) // 4] = 125
            self.max_ep_per_env = mep
        else:
            self.max_ep_per_env = torch.full((w,), args.max_episode_steps, dtype=torch.int32, device=dev)

        self.ref_last_i32 = self.task.ref_last_i32.contiguous()
        if self.is_bones:
            assert self.bones_lib is not None
            self.ref_qpos_xyzw = None
            self.ref_body_pos = None
            self.ref_body_quat = None
            self.ref_body_lin = None
            self.ref_body_ang = None
            self.goal_feat = self.bones_lib.ref
            self._bones_qpos = torch.empty((hmax, 2 * w, G1_NQ), dtype=torch.float32, device=dev)
            self._bones_bpos = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_bquat = torch.empty((hmax, w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
            self._bones_blin = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_bang = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_rst_qpos = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
            self._bones_rst_bpos = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_rst_bquat = torch.empty((w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
            self._bones_rst_blin = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_rst_bang = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
            self._bones_idx_cur = torch.arange(w, dtype=torch.int32, device=dev)
            self._bones_idx_prev = torch.arange(w, 2 * w, dtype=torch.int32, device=dev)
        else:
            self.ref_qpos_xyzw = self.task.ref_qpos_xyzw.contiguous()
            self.ref_body_pos = self.task.ref_body_pos.contiguous()
            self.ref_body_quat = self.task.ref_body_quat.contiguous()
            self.ref_body_lin = self.task.ref_body_lin.contiguous()
            self.ref_body_ang = self.task.ref_body_ang.contiguous()
            self.goal_feat = self.task.goal_feat.contiguous()
            self._bones_qpos = None
            self._bones_bpos = None
            self._bones_bquat = None
            self._bones_blin = None
            self._bones_bang = None
            self._bones_rst_qpos = None
            self._bones_rst_bpos = None
            self._bones_rst_bquat = None
            self._bones_rst_blin = None
            self._bones_rst_bang = None
            self._bones_idx_cur = None
            self._bones_idx_prev = None
        self._prop_noise_lim = self.task._proprio_noise_lim.contiguous()
        self._ori_noise_lim = self.task._anchor_noise_lim[3:9].contiguous()
        self._anc_a_noise_lim = (
            self._ori_noise_lim
            if self.deployable
            else torch.cat((self.task._anchor_noise_lim, self.task._root_err_noise_lim), dim=0).contiguous()
        )

        # Contiguous rollout trajectory backing (zero-copy [H, W, ...] views)
        self.q_buf_all = torch.empty((hmax + 1, w, G1_NQ), dtype=torch.float32, device=dev)
        self.v_buf_all = torch.empty((hmax + 1, w, G1_NV), dtype=torch.float32, device=dev)
        self.ws_buf_all = torch.empty((hmax + 1, w, G1_NV), dtype=torch.float32, device=dev)
        self.pa_buf_all = torch.empty((hmax + 1, w, G1_NU), dtype=torch.float32, device=dev)
        self.pa2_buf_all = (
            torch.zeros((hmax + 1, w, G1_NU), dtype=torch.float32, device=dev)
            if self.use_action_acc
            else None
        )
        self.frame_buf_all = torch.empty((hmax + 1, w), dtype=torch.int32, device=dev)
        self.ep_buf_all = torch.empty((hmax + 1, w), dtype=torch.int32, device=dev)
        self.fresh_buf_all = torch.empty((hmax + 1, w), dtype=torch.uint8, device=dev)
        self._delay_first_buf = (
            torch.ones((hmax + 1, w, 1), dtype=torch.bool, device=dev) if self.use_dr_delay else None
        )
        self.fric_buf_all = torch.empty((hmax + 1, w), dtype=torch.float32, device=dev)
        self.enc_buf_all = torch.empty((hmax + 1, w, G1_NU), dtype=torch.float32, device=dev)
        self.com_buf_all = torch.empty((hmax + 1, w, 3), dtype=torch.float32, device=dev)
        self.hist_buf_all = torch.empty((hmax + 1, w, self.obs_hist, self.hist_frame_dim), dtype=torch.bfloat16, device=dev)

        self.q_buf = [self.q_buf_all[k] for k in range(hmax + 1)]
        self.v_buf = [self.v_buf_all[k] for k in range(hmax + 1)]
        self.ws_buf = [self.ws_buf_all[k] for k in range(hmax + 1)]
        self.pa_buf = [self.pa_buf_all[k] for k in range(hmax + 1)]
        self.pa2_buf = [self.pa2_buf_all[k] for k in range(hmax + 1)] if self.pa2_buf_all is not None else None
        self.frame_buf = [self.frame_buf_all[k] for k in range(hmax + 1)]
        self.ep_buf = [self.ep_buf_all[k] for k in range(hmax + 1)]
        self.fresh_buf = [self.fresh_buf_all[k] for k in range(hmax + 1)]
        self.fric_buf = [self.fric_buf_all[k] for k in range(hmax + 1)]
        self.enc_buf = [self.enc_buf_all[k] for k in range(hmax + 1)]
        self.com_buf = [self.com_buf_all[k] for k in range(hmax + 1)]
        self.hist_buf = [self.hist_buf_all[k] for k in range(hmax + 1)]

        self.aobs_all = torch.empty((hmax + 1, w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_all = torch.empty((hmax + 1, w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.logp_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_pure_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.term_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.done_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.trunc_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.bad_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.cend_all = torch.empty((hmax, w), dtype=torch.bool, device=dev) if self.clip_end_pre else None

        self.q_post_all = torch.empty((hmax, w, G1_NQ), dtype=torch.float32, device=dev)
        self.v_post_all = torch.empty((hmax, w, G1_NV), dtype=torch.float32, device=dev)
        self.ctrl_buf_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
        self.a_nm_buf_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
        self.q_post = [self.q_post_all[k] for k in range(hmax)]
        self.v_post = [self.v_post_all[k] for k in range(hmax)]
        self.ws_post = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.ctrl_buf = [self.ctrl_buf_all[k] for k in range(hmax)]
        self.a_nm_buf = [self.a_nm_buf_all[k] for k in range(hmax)]
        self.frame_post_all = torch.empty((hmax, w), dtype=torch.int32, device=dev)
        self.frame_post = [self.frame_post_all[k] for k in range(hmax)]
        self.rew_raw = torch.empty((w,), dtype=torch.float32, device=dev)
        self.term_f = torch.empty((w,), dtype=torch.float32, device=dev)
        self.prop_post = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.anc_post = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rerr_post = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.mberr_post = torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.use_mberr else None
        self.p_noisy_post = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.a_noisy_post = torch.empty((w, self._anc_a_buf_dim), dtype=torch.bfloat16, device=dev)
        self.hist_post = torch.empty((w, self.obs_hist, self.hist_frame_dim), dtype=torch.bfloat16, device=dev)
        self.aobs_post = torch.empty((w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_post = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_H_raw = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)

        # Reset pool scratch
        self.rst_frames = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_bins = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_max_ep = torch.full((w,), int(args.max_episode_steps), dtype=torch.int32, device=dev)
        self.rst_at_start = torch.ones((w,), dtype=torch.bool, device=dev)
        self.rst_from_start = torch.ones((w,), dtype=torch.bool, device=dev)
        self.rst_rv_target = torch.full((w,), -1, dtype=torch.int32, device=dev)
        self.rst_rev_target = torch.full((w,), -1, dtype=torch.int32, device=dev)
        self.rst_rev_lead = torch.zeros((w,), dtype=torch.int32, device=dev)
        self.frame_pre_all = self.frame_buf_all[:hmax]

        # Native CUDA Capsule SC scratch (K2.5a strided zero-copy fast path)
        self._sc_q_stack = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_qr_stack = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_cost_all = torch.empty((hmax, w), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_dq_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_strided_fn: Any = None
        self._sc_bones_qr_idx: torch.Tensor | None = None
        if self.sc_cost is not None and hasattr(self.sc_cost._lib, "g1_launch_capsule_sc_q_strided_fwd_bwd"):
            _sc_sfn = self.sc_cost._lib.g1_launch_capsule_sc_q_strided_fwd_bwd
            _sc_sfn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            _sc_sfn.restype = ctypes.c_int
            self._sc_strided_fn = _sc_sfn
            if self.is_bones:
                k_ar = torch.arange(hmax, dtype=torch.int32, device=dev).unsqueeze(1)
                w_ar = torch.arange(w, dtype=torch.int32, device=dev).unsqueeze(0)
                self._sc_bones_qr_idx = (k_ar * (2 * w) + w_ar).contiguous()
        self.sc_cost_mean_out = torch.zeros((), dtype=torch.float32, device=dev)

        self.rst_rew = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_term = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.rst_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rst_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.rst_mberr = torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.use_mberr else None
        self.rst_prop_noisy = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.rst_anc_a_noisy = torch.empty((w, self._anc_a_buf_dim), dtype=torch.bfloat16, device=dev)
        self.rst_hist_prop = torch.empty((w, self.obs_hist, self.hist_frame_dim), dtype=torch.bfloat16, device=dev)
        self.rst_aobs = torch.empty((w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.rst_cobs = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self._zero_u8 = torch.zeros((w,), dtype=torch.uint8, device=dev)
        self._rst_fresh_u8 = torch.empty((w,), dtype=torch.uint8, device=dev)
        if not self.is_bones:
            self._lafan_starts_i32 = torch.as_tensor(self.task.starts_np, dtype=torch.int32, device=dev)
            self._lafan_clip_id_i32 = torch.repeat_interleave(
                torch.arange(self.task.n_clips, dtype=torch.int32, device=dev),
                torch.as_tensor(self.task.lengths_np, dtype=torch.long, device=dev),
            )
        else:
            self._lafan_starts_i32 = None
            self._lafan_clip_id_i32 = None

        # Noise & workspaces (K1.3 zero-copy deferred [H, W, dim] actor slab for batched H*W dW GEMMs)
        self.eps_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self._use_deferred_actor_dw = hasattr(self.fast_actor, "get_deferred_workspaces")
        if self._use_deferred_actor_dw:
            self.actor_ws = self.fast_actor.get_deferred_workspaces(w, hmax, slot_base=40)
        else:
            self.actor_ws = [self.fast_actor.get_workspace(w, slot=40 + k) for k in range(hmax)]

        self.v_batch = min(int(args.v_batch_size), h * w)
        self.v_ws_H = self.fast_v.get_workspace(w, slot=40)
        self.v_ws_mid: Any = None
        self.v_ws_mid_a: Any = None
        self.v_ws_mid_b: Any = None
        self.v_mid_pair_buf: torch.Tensor | None = None
        self._vmid_h_split: int = 0
        self.v_ws_pre: Any = None
        self._init_vmid_workspaces(h)
        self.v_ws_train = self.fast_v.get_workspace(self.v_batch, slot=0)
        self.v_cobs_all_mb = torch.empty((self.v_updates_max, self.v_batch, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.v_targ_all_mb = torch.empty((self.v_updates_max, self.v_batch), dtype=torch.float32, device=dev)
        self.v_valid_all_mb = torch.empty((self.v_updates_max, self.v_batch), dtype=torch.float32, device=dev)

        # Value Soft-TD(lambda) targets & multi-iter state-value ring buffer
        self.v_next_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_targ_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_valid_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        use_ov_ring = (args.mode == "graph_overlap") and (self.critic_every == 1)
        self.v_buf_iters = max(int(args.v_buf_iters), 2 if use_ov_ring else 1)
        if self.v_buf_iters > 1 or use_ov_ring:
            self._init_v_ring(h)
        else:
            self.v_ring_cobs = None

        # Multi-stream async Critic, Aux & EMAStream hiding resources (K3.4 + K3.7 + KDA-v2)
        # 3-level hardware priority hierarchy: main (highest) > aux (medium) > crit/ema (lowest)
        if dev.type == "cuda":
            lo_p, hi_p = torch.cuda.Stream.priority_range()
            self._main_stream_prio = int(hi_p)
            aux_p = max(int(hi_p), -1) if hi_p < lo_p else int(lo_p)
            bg_p = int(lo_p)
            self._cap_stream = torch.cuda.Stream(device=dev, priority=self._main_stream_prio)
            self.stream_crit = torch.cuda.Stream(device=dev, priority=bg_p)
            self.stream_ema = torch.cuda.Stream(device=dev, priority=bg_p)
            self.stream_aux = torch.cuda.Stream(device=dev, priority=aux_p)
        else:
            self._main_stream_prio = 0
            self._cap_stream = None
            self.stream_crit = torch.cuda.Stream(device=dev)
            self.stream_ema = torch.cuda.Stream(device=dev)
            self.stream_aux = torch.cuda.Stream(device=dev)
        self.ev_fork = torch.cuda.Event()
        self.ev_rst_fork = torch.cuda.Event()
        self.ev_rst_done = torch.cuda.Event()
        self.ev_vmid_a_ready = torch.cuda.Event()
        self.ev_fwd_done = torch.cuda.Event()
        self.ev_vH_done = torch.cuda.Event()
        self.ev_sc_done = torch.cuda.Event()
        self.ev_aux_done = torch.cuda.Event()
        self.ev_ema_fork = torch.cuda.Event()
        self.ev_crit_done = torch.cuda.Event()
        self.ev_ema_done = torch.cuda.Event()
        self._ema_ref_cnt: int = 0
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)
        self._br_only_buf = (
            torch.zeros((self.oracle_mgr.w_branch,), dtype=torch.bool, device=dev)
            if self.oracle_mgr is not None
            else None
        )

        # Adjoint scratch
        self.gq = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.gv = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.gq_in = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.gv_in = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.gctrl = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_bm = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_bm = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_next = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa2_bm = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev) if self.use_action_acc else None
        self.gpa2_carry = torch.zeros((w, G1_NU), dtype=torch.float32, device=dev) if self.use_action_acc else None
        self.ga_ctrl = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_phys_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gr_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_logp_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_aobs_k = torch.empty((w, self.task.actor_obs_dim), dtype=torch.float32, device=dev)
        self.g_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.g_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.g_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.g_mberr = torch.zeros((w, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.use_mberr else None
        self.d_hist = (
            torch.zeros((w, self.obs_hist, self.hist_frame_dim), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.d_hist_tmp = (
            torch.zeros((w, self.obs_hist, self.hist_frame_dim), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.boot_scale = torch.empty((2, w), dtype=torch.float32, device=dev)
        self.ok_phys = torch.empty((w,), dtype=torch.bool, device=dev)
        self.phys_w_sum = torch.zeros((), dtype=torch.float32, device=dev)

        # Fixed scalar metrics
        self.rew_mean_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.term_rate_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.v_loss_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.v_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.ent_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.phys_gnorm_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.phys_valid_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.found_inf_a = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.found_inf_v = torch.zeros((1,), dtype=torch.float32, device=dev)

        # V5 deep step-level CUDA fusion scratch & counter
        self._v5_rng_counter = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._v5_row_sq = torch.empty((w,), dtype=torch.float32, device=dev)
        self._v5_row_fin_all = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_row_fin_phys = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_accum = torch.zeros((6,), dtype=torch.float32, device=dev)
        self.use_v5_fwd_fuse = (
            (self.ori_mode == "full6d")
            and (not self._need_pelvis_ori_fallback)
            and hasattr(self.sim._lib, "g1_launch_pack_post_and_mux_v5")
        )
        self._has_k24_pack_mux = any(f[0] == "goal_offsets_i32" for f in _StepPackMuxArgs._fields_)
        self.use_v5_bwd_fuse = self.use_v5_fwd_fuse and (self.sob_clip == "rms")
        self.use_v5_fuse = self.use_v5_bwd_fuse

        # Pre-allocate physics tape & adjoint scratch BEFORE graph capture
        for k in range(self.h_max):
            self.sim._get_tape_buf(w, k, dev)
        self.sim._get_adj_tot_scratch(w, dev)

        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_no_critic: torch.cuda.CUDAGraph | None = None
        self._graph_with_ema: torch.cuda.CUDAGraph | None = None
        self._graph_no_critic_with_ema: torch.cuda.CUDAGraph | None = None
        self.env_steps = 0
        self.actor_updates = 0
        self.critic_updates = 0
        if self.is_bones and self.bones_lib is not None and hasattr(self.bones_lib, "wait_ref_ready"):
            self.bones_lib.wait_ref_ready()
        self.reset_all()

    def _init_vmid_workspaces(self, h_cur: int) -> None:
        """Allocate zero-extra-VRAM split Target-V mid workspaces (`n_a + n_b == (H-1)*W`)."""
        w = self.w
        if self.clip_end_pre:
            self.v_ws_pre = self.fast_v.get_workspace(h_cur * w, slot=42)
            self.v_ws_mid = None
            self.v_ws_mid_a = None
            self.v_ws_mid_b = None
            self.v_mid_pair_buf = None
            self._vmid_h_split = 0
        elif h_cur > 3:
            h_split = (h_cur // 2) + 1  # H=24 -> 13 (12*W + 11*W), H=8 -> 5 (4*W + 3*W)
            self._vmid_h_split = h_split
            self.v_ws_mid_a = self.fast_v.get_workspace((h_split - 1) * w, slot=43)
            self.v_ws_mid_b = self.fast_v.get_workspace((h_cur - h_split) * w, slot=44)
            self.v_mid_pair_buf = torch.empty((2, (h_cur - 1) * w), dtype=torch.float32, device=self.device)
            self.v_ws_mid = None
            self.v_ws_pre = None
        elif h_cur > 1:
            self._vmid_h_split = 0
            self.v_ws_mid = self.fast_v.get_workspace((h_cur - 1) * w, slot=41)
            self.v_ws_mid_a = None
            self.v_ws_mid_b = None
            self.v_mid_pair_buf = None
            self.v_ws_pre = None
        else:
            self._vmid_h_split = 0
            self.v_ws_mid = None
            self.v_ws_mid_a = None
            self.v_ws_mid_b = None
            self.v_mid_pair_buf = None
            self.v_ws_pre = None

    def _init_v_ring(self, h_cur: int) -> None:
        hw = h_cur * self.w
        dev = self.device
        self.v_ring_cobs = torch.empty((self.v_buf_iters, hw, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.v_ring_targ = torch.empty((self.v_buf_iters, hw), dtype=torch.float32, device=dev)
        self.v_ring_valid = torch.empty((self.v_buf_iters, hw), dtype=torch.float32, device=dev)
        self.v_ring_ptr = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.v_ring_fill = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._v_ring_n_tot = self.v_buf_iters * hw

    @torch.no_grad()
    def _fill_mid_hist_from_ref_inplace(
        self,
        fr_i32: torch.Tensor,
        eb: torch.Tensor,
        mid_hist_mask: torch.Tensor,
        out_h: torch.Tensor,
        *,
        out_aobs: torch.Tensor | None = None,
    ) -> None:
        """Populate obs_hist[0..H_hist-2] from real preceding ref frames on uncarried mid-clip resets."""
        if self.obs_hist <= 1:
            return
        dev = self.device
        if self.is_bones and self.bones_lib is not None and dev.type == "cuda":
            n_w = int(fr_i32.shape[0])
            _fill_mid_hist_bones_kernel[(n_w, self.obs_hist - 1)](
                fr_i32,
                eb,
                mid_hist_mask.view(torch.uint8),
                self.bones_lib.clip_id_i32,
                self.bones_lib.starts_i32,
                self.bones_lib.ref,
                self._q0_f32,
                self._prop_noise_lim,
                self._v5_rng_counter,
                out_h,
                out_aobs if out_aobs is not None else self.rst_aobs,
                int(self.clean_n),
                H_HIST=self.obs_hist,
                AOBS_DIM=self.task.actor_obs_dim,
                OBS_NOISE=1 if self.obs_noise else 0,
                WRITE_AOBS=1 if out_aobs is not None else 0,
                num_warps=2,
            )
            return
        if self._mid_ref_prop_buf is None:
            return
        if self.is_bones and self.bones_lib is not None:
            c_ids = self.bones_lib.clip_id_i32[fr_i32.long()].long()
            c_starts = self.bones_lib.starts_i32[c_ids]
        elif self._lafan_clip_id_i32 is not None and self._lafan_starts_i32 is not None:
            c_ids = self._lafan_clip_id_i32[fr_i32.long()].long()
            c_starts = self._lafan_starts_i32[c_ids]
        else:
            return

        p_ref = self._mid_ref_prop_buf
        m2 = mid_hist_mask.unsqueeze(-1)
        for h_idx in range(self.obs_hist - 1):
            lag = (self.obs_hist - 1) - h_idx
            f_h = torch.maximum(c_starts, fr_i32 - lag).long()
            if self.is_bones and self.bones_lib is not None:
                row = self.bones_lib.ref[f_h].float()
                p_ref[:, 0:29].copy_(row[:, 7:36] - self._q0_f32.unsqueeze(0) + eb)
                p_ref[:, 29:58].copy_(row[:, 42:71] * 0.2)
                qn = row[:, 3:7] / row[:, 3:7].norm(dim=-1, keepdim=True).clamp_min(1e-8)
                qw, qx, qy, qz = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
                q_conj_xyz = torch.stack((-qx, -qy, -qz), dim=-1)
                t_c = 2.0 * torch.cross(q_conj_xyz, row[:, 39:42], dim=-1)
                w_loc = row[:, 39:42] + qw.unsqueeze(-1) * t_c + torch.cross(q_conj_xyz, t_c, dim=-1)
                p_ref[:, 58:61].copy_(w_loc * 0.5)
                p_ref[:, 61].copy_(-2.0 * (qx * qz - qw * qy))
                p_ref[:, 62].copy_(-2.0 * (qy * qz + qw * qx))
                p_ref[:, 63].copy_(2.0 * (qx * qx + qy * qy) - 1.0)
            else:
                assert self.ref_qpos_xyzw is not None
                rq = self.ref_qpos_xyzw[f_h]
                rv = self.task.ref_qvel[f_h]
                p_ref[:, 0:29].copy_(rq[:, 7:36] - self._q0_f32.unsqueeze(0) + eb)
                p_ref[:, 29:58].copy_(rv[:, 6:35] * 0.2)
                p_ref[:, 58:61].copy_(rv[:, 3:6] * 0.5)
                qx, qy, qz, qw = rq[:, 3], rq[:, 4], rq[:, 5], rq[:, 6]
                p_ref[:, 61].copy_(-2.0 * (qx * qz - qw * qy))
                p_ref[:, 62].copy_(-2.0 * (qy * qz + qw * qx))
                p_ref[:, 63].copy_(2.0 * (qx * qx + qy * qy) - 1.0)
            p_ref[:, 64:93].zero_()
            if self.obs_noise:
                n_cur = int(p_ref.shape[0])
                p_n = (torch.rand((n_cur, BM_PROPRIO_DIM), device=dev) * 2.0 - 1.0) * self._prop_noise_lim
                if self.clean_n > 0:
                    p_n[: min(self.clean_n, n_cur)].zero_()
                p_ref[:, :BM_PROPRIO_DIM].add_(p_n)
            torch.where(m2, p_ref.to(torch.bfloat16), out_h[:, h_idx, :], out=out_h[:, h_idx, :])
        if out_aobs is not None:
            h_off = self.obs_hist * self.hist_frame_dim
            out_aobs[:, :h_off].copy_(out_h.view(out_h.shape[0], h_off))

    @torch.no_grad()
    def _build_noisy_parts(self, q_t, fr_i32, prop_c, anc_c, rerr_c, out_p, out_a, *, w_off: int = 0) -> None:
        n_sub = int(prop_c.shape[0])
        if self.obs_noise:
            p_n = (torch.rand((n_sub, BM_PROPRIO_DIM), device=self.device) * 2.0 - 1.0) * self._prop_noise_lim
            n_clean_sub = max(0, min(n_sub, self.clean_n - w_off))
            if n_clean_sub > 0:
                p_n[:n_clean_sub].zero_()
            out_p.copy_((prop_c + p_n).to(torch.bfloat16))
        else:
            out_p.copy_(prop_c.to(torch.bfloat16))
        if self.deployable:
            if self.ori_mode == "tilt_only":
                base_a = self.task.compute_tilt_ori6d(q_t, fr_i32.long())
            elif self._need_pelvis_ori_fallback:
                base_a = self.task.compute_pelvis_ori6d(q_t, fr_i32)
            else:
                base_a = anc_c[:, 3:9]
        else:
            if self._need_pelvis_ori_fallback:
                anc_eff = anc_c.clone()
                anc_eff[:, 3:9].copy_(self.task.compute_pelvis_ori6d(q_t, fr_i32))
                base_a = torch.cat((anc_eff, rerr_c), dim=-1)
            else:
                base_a = torch.cat((anc_c, rerr_c), dim=-1)
        if self.obs_noise:
            a_n = (torch.rand((n_sub, self._anc_a_buf_dim), device=self.device) * 2.0 - 1.0) * self._anc_a_noise_lim
            n_clean_sub = max(0, min(n_sub, self.clean_n - w_off))
            if n_clean_sub > 0:
                a_n[:n_clean_sub].zero_()
            out_a.copy_((base_a + a_n).to(torch.bfloat16))
        else:
            out_a.copy_(base_a.to(torch.bfloat16))

    @torch.no_grad()
    def _sample_reset_pool(self) -> dict[str, torch.Tensor]:
        """Sample reset frames & states with FailureCurriculum, Carried States, P_init & optional Clean Envs."""
        if self.failure_curr is not None:
            self.failure_curr.sample_reset_pool(
                self.rst_frames,
                self.rst_bins,
                self.rst_max_ep,
                self.rst_at_start,
                self.rst_rv_target,
                self.rst_rev_target,
                self.rst_rev_lead,
            )
        else:
            self.sampler.sample_frames_into(self.rst_frames)
            if self.is_bones and self.bones_lib is not None:
                c_ids = self.bones_lib.clip_id_i32[self.rst_frames.long()].long()
                self.rst_at_start.copy_(self.rst_frames == self.bones_lib.starts_i32[c_ids])
            elif self._lafan_clip_id_i32 is not None and self._lafan_starts_i32 is not None:
                c_ids = self._lafan_clip_id_i32[self.rst_frames.long()].long()
                self.rst_at_start.copy_(self.rst_frames == self._lafan_starts_i32[c_ids])
            else:
                self.rst_at_start.fill_(True)

        if self.startup_cfg.frame0_align_frac > 0.0:
            if self.is_bones and self.bones_lib is not None:
                inject_frame0_resets_inplace(
                    self.rst_frames,
                    self.rst_at_start,
                    self.bones_lib.starts_i32,
                    self.bones_lib.clip_id_i32,
                    self.startup_cfg.frame0_align_frac,
                    rst_bins=self.rst_bins if self.failure_curr is not None else None,
                    clip_bin_offset=self.bones_lib.clip_bin_offset_i32 if self.failure_curr is not None else None,
                )
            elif self._lafan_clip_id_i32 is not None and self._lafan_starts_i32 is not None:
                inject_frame0_resets_inplace(
                    self.rst_frames,
                    self.rst_at_start,
                    self._lafan_starts_i32,
                    self._lafan_clip_id_i32,
                    self.startup_cfg.frame0_align_frac,
                )

        st = self.task.sample_reset_states(self.rst_frames.long(), dr=self.dr, reset_noise=self.reset_noise)

        if self.clean_n > 0:
            if self.is_bones and self.bones_lib is not None:
                c_q, c_v, _ = self.bones_lib.decode_qpos_qvel(self.rst_frames[: self.clean_n], need_qvel=True)
                st["q"][: self.clean_n].copy_(c_q)
                st["v"][: self.clean_n].copy_(c_v)
            else:
                f_cl = self.rst_frames[: self.clean_n].long()
                st["q"][: self.clean_n].copy_(self.task.ref_qpos_xyzw[f_cl])
                st["v"][: self.clean_n].copy_(self.task.ref_qvel[f_cl])
            st["friction"][: self.clean_n].fill_(1.0)
            st["enc_bias"][: self.clean_n].zero_()
            st["com"][: self.clean_n].zero_()

        used_carry = torch.zeros((self.w,), dtype=torch.bool, device=self.device)
        if self.failure_curr is not None and self.failure_curr.carry_bank is not None:
            used_carry = self.failure_curr.carry_bank.lookup_and_apply(
                self.rst_frames, self.rst_bins, self.rst_at_start, st["q"], st["v"], st["prev_a"]
            )
            st["frame"] = self.rst_frames.long()
        self._rst_used_carry.copy_(used_carry)
        self._mid_hist_mask.copy_((~self.rst_at_start) & (~used_carry))
        self.rst_from_start.copy_(self.rst_at_start | used_carry)

        if self.reset_push > 0.0:
            push_m = (torch.rand((self.w,), device=self.device) < self.reset_push) & (~used_carry)
            if self.reset_push_no_start:
                push_m = push_m & (~self.rst_at_start)
            if self.clean_n > 0:
                push_m[: self.clean_n] = False
            dv = (torch.rand((self.w, G1_NV), device=self.device) * 2.0 - 1.0) * (self._reset_push_lim * self._reset_push_scale_t[0])
            st["v"].add_(torch.where(push_m.unsqueeze(-1), dv, torch.zeros_like(dv)))

        apply_startup_reset_alignment(
            self.rst_at_start,
            used_carry,
            st["prev_a"],
            self._rst_fresh_u8,
            self.startup_cfg,
            legacy_fresh_val=not (self.task.smooth_reset_action_rate and (self.dr or self.reset_noise)),
        )
        st["is_fresh"] = self._rst_fresh_u8

        if self.leg_sep is not None:
            pinit_mask = self.rst_at_start & (~used_carry)
            self.leg_sep.separate_inplace(st["q"], active_mask=pinit_mask)

        return st

    @torch.no_grad()
    def _fill_pi_body(
        self, aobs: torch.Tensor, fr_i32: torch.Tensor, skip_mask_u8: torch.Tensor | None = None
    ) -> None:
        if not self.use_pi_body:
            return
        launch_pi_body_fwd(
            self.sim,
            aobs,
            fr_i32,
            self.ref_last_i32,
            prop_off=self._pi_prop_off,
            pi_off=self._pi_body_off,
            bones_ref=self.bones_lib.ref if (self.is_bones and self.bones_lib is not None) else None,
            bones_is_fp16=bool(self.bones_lib.is_fp16) if (self.is_bones and self.bones_lib is not None) else True,
            ref_qpos_xyzw=None if (self.is_bones and self.bones_lib is not None) else self.ref_qpos_xyzw,
            ref_qvel=None if (self.is_bones and self.bones_lib is not None) else self.task.ref_qvel,
            skip_mask_u8=skip_mask_u8,
        )

    @torch.no_grad()
    def _assemble_aobs(self, hist_bf16, anc_a_bf16, fr_i32, out_aobs) -> None:
        n_w = int(fr_i32.shape[0])
        h_off = self.obs_hist * self.hist_frame_dim
        out_aobs[:, :h_off].copy_(hist_bf16.view(n_w, h_off))
        out_aobs[:, h_off : h_off + self.anc_a_dim].copy_(anc_a_bf16)
        g_off = self._a_gref_off
        if self.task.has_sparse_goal_offsets:
            fill_sparse_goal_inplace(
                fr_i32,
                self.ref_last_i32,
                self.goal_feat,
                self.task.goal_offsets_i32,
                aobs_buf=out_aobs,
                a_gref_off=g_off,
                q0=self.task.q0,
            )
        else:
            out_aobs[:, g_off:].copy_(self.task.goal_ref(fr_i32.long()).to(torch.bfloat16))
        self._fill_pi_body(out_aobs, fr_i32)

    @torch.no_grad()
    def _obs_from_reset(
        self,
        q,
        v,
        pa,
        fr_i32,
        fric,
        eb,
        com,
        out_p,
        out_a,
        out_h,
        out_aobs,
        out_cobs,
        *,
        mid_hist_mask: torch.Tensor | None = None,
        row_slice: slice | None = None,
        need_aobs: bool = True,
    ) -> None:
        if row_slice is not None:
            w_off = int(row_slice.start or 0)
            q_s, v_s, pa_s, fr_s = q[row_slice], v[row_slice], pa[row_slice], fr_i32[row_slice]
            fric_s, eb_s, com_s = fric[row_slice], eb[row_slice], com[row_slice]
            n_sub = int(fr_s.shape[0])
            out_p_s = out_p[:n_sub]
            out_a_s = out_a[:n_sub]
            out_h_s = out_h[:n_sub]
            out_aobs_s = out_aobs[:n_sub]
            out_cobs_s = out_cobs[:n_sub]
        else:
            w_off = 0
            q_s, v_s, pa_s, fr_s = q, v, pa, fr_i32
            fric_s, eb_s, com_s = fric, eb, com
            n_sub = self.w
            out_p_s, out_a_s, out_h_s, out_aobs_s, out_cobs_s = out_p, out_a, out_h, out_aobs, out_cobs

        tcfg = self.sim._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        mb_sub = self.rst_mberr[:n_sub] if self.rst_mberr is not None else None
        mb_ptr = _ptr(mb_sub) if mb_sub is not None else ctypes.c_void_p(0)
        if self.is_bones:
            assert (
                self.bones_lib is not None
                and self._bones_rst_qpos is not None
                and self._bones_rst_bpos is not None
                and self._bones_rst_bquat is not None
                and self._bones_rst_blin is not None
                and self._bones_rst_bang is not None
                and self._bones_idx_cur is not None
            )
            self.bones_lib.materialize(
                fr_s,
                out_qpos=self._bones_rst_qpos[:n_sub],
                out_bpos=self._bones_rst_bpos[:n_sub],
                out_bquat=self._bones_rst_bquat[:n_sub],
                out_blin=self._bones_rst_blin[:n_sub],
                out_bang=self._bones_rst_bang[:n_sub],
            )
            rq_p = _ptr(self._bones_rst_qpos[:n_sub])
            rbp_p = _ptr(self._bones_rst_bpos[:n_sub])
            rbq_p = _ptr(self._bones_rst_bquat[:n_sub])
            rbl_p = _ptr(self._bones_rst_blin[:n_sub])
            rba_p = _ptr(self._bones_rst_bang[:n_sub])
            idx_p = _ptr(self._bones_idx_cur[:n_sub])
        else:
            rq_p = _ptr(self.ref_qpos_xyzw)
            rbp_p = _ptr(self.ref_body_pos)
            rbq_p = _ptr(self.ref_body_quat)
            rbl_p = _ptr(self.ref_body_lin)
            rba_p = _ptr(self.ref_body_ang)
            idx_p = _ptr(fr_s)
        rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg), n_sub, 0,
            _ptr(q_s), _ptr(v_s), _ptr(pa_s), _ptr(pa_s), _ptr(eb_s),
            rq_p, rbp_p, rbq_p, rbl_p, rba_p,
            idx_p, idx_p, _ptr(self._zero_u8[:n_sub]),
            _ptr(self.rst_rew[:n_sub]), _ptr(self.rst_term[:n_sub]),
            _ptr(self.rst_prop[:n_sub]), _ptr(self.rst_anc[:n_sub]), _ptr(self.rst_rerr[:n_sub]),
            ctypes.c_void_p(0), mb_ptr, st,
        )
        if rc != 0:
            raise RuntimeError(f"sapo reset kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")

        pack_gsac_obs_bf16(
            self.rst_prop[:n_sub], self.rst_anc[:n_sub], self.rst_rerr[:n_sub], fr_s, self.ref_last_i32, self.goal_feat,
            fric_s, eb_s, com_s, None, out_cobs_s,
            goal_steps=self.task.goal_steps, deployable=self.deployable,
            mberr=mb_sub if self.use_mberr else None,
            goal_offsets_i32=self.task.goal_offsets_i32 if self.task.has_sparse_goal_offsets else None,
        )
        if not need_aobs:
            return
        use_fused_pack = (
            (self.device.type == "cuda")
            and ((not self.deployable) or (self.ori_mode != "tilt_only"))
            and (not self._need_pelvis_ori_fallback)
        )
        if use_fused_pack:
            _fused_reset_aobs_pack_kernel[(n_sub,)](
                self.rst_prop[:n_sub],
                self.rst_anc[:n_sub],
                self.rst_rerr[:n_sub],
                self._prop_noise_lim,
                self._anc_a_noise_lim,
                self._v5_rng_counter,
                out_p_s,
                out_a_s,
                out_h_s,
                out_aobs_s,
                w_off,
                int(self.clean_n),
                H_HIST=self.obs_hist,
                ANC_STRIDE=BM_ANCHOR_DIM,
                ANC_A_DIM=self.anc_a_dim,
                AOBS_DIM=self.task.actor_obs_dim,
                DEPLOYABLE=1 if self.deployable else 0,
                OBS_NOISE=1 if self.obs_noise else 0,
                num_warps=4,
            )
            if mid_hist_mask is not None and self.mid_hist_from_ref:
                mm_s = mid_hist_mask[row_slice] if row_slice is not None else mid_hist_mask
                self._fill_mid_hist_from_ref_inplace(fr_s, eb_s, mm_s, out_h_s, out_aobs=out_aobs_s)
            g_off = self._a_gref_off
            if self.task.has_sparse_goal_offsets:
                fill_sparse_goal_inplace(
                    fr_s,
                    self.ref_last_i32,
                    self.goal_feat,
                    self.task.goal_offsets_i32,
                    aobs_buf=out_aobs_s,
                    a_gref_off=g_off,
                    q0=self.task.q0,
                )
            else:
                out_aobs_s[:, g_off:].copy_(self.task.goal_ref(fr_s.long()).to(torch.bfloat16))
            self._fill_pi_body(out_aobs_s, fr_s)
        else:
            self._build_noisy_parts(
                q_s, fr_s, self.rst_prop[:n_sub], self.rst_anc[:n_sub], self.rst_rerr[:n_sub],
                out_p_s, out_a_s, w_off=w_off,
            )
            out_h_s.copy_(out_p_s.unsqueeze(1).expand(n_sub, self.obs_hist, BM_PROPRIO_DIM))
            if mid_hist_mask is not None and self.mid_hist_from_ref:
                mm_s = mid_hist_mask[row_slice] if row_slice is not None else mid_hist_mask
                self._fill_mid_hist_from_ref_inplace(fr_s, eb_s, mm_s, out_h_s)
            self._assemble_aobs(out_h_s, out_a_s, fr_s, out_aobs_s)

    @torch.no_grad()
    def reset_all(self) -> None:
        st = self._sample_reset_pool()
        if self.failure_curr is not None:
            self.failure_curr.env_from_start.copy_(self.rst_from_start)
            self.failure_curr.env_rv_target.copy_(self.rst_rv_target)
            self.failure_curr.env_rev_target.copy_(self.rst_rev_target)
            self.failure_curr.env_rev_lead.copy_(self.rst_rev_lead)
            self.max_ep_per_env.copy_(self.rst_max_ep)
        self.q_buf[0].copy_(st["q"])
        self.v_buf[0].copy_(st["v"])
        self.ws_buf[0].zero_()
        self.pa_buf[0].copy_(st["prev_a"])
        if self.pa2_buf is not None:
            self.pa2_buf[0].copy_(st["prev_a"])
        self.frame_buf[0].copy_(st["frame"].to(torch.int32))
        self.ep_buf[0].copy_(st["ep"].to(torch.int32))
        self.fresh_buf[0].copy_(st["is_fresh"].to(torch.uint8))
        self.fric_buf[0].copy_(st["friction"])
        self.enc_buf[0].copy_(st["enc_bias"])
        self.com_buf[0].copy_(st["com"])
        self._obs_from_reset(
            self.q_buf[0], self.v_buf[0], self.pa_buf[0], self.frame_buf[0],
            self.fric_buf[0], self.enc_buf[0], self.com_buf[0],
            self.rst_prop_noisy, self.rst_anc_a_noisy, self.hist_buf[0],
            self.aobs_all[0], self.cobs_all[0],
            mid_hist_mask=self._mid_hist_mask if self.mid_hist_from_ref else None,
        )
        if self.oracle_mgr is not None and self.oracle_mgr.trail is not None:
            self.oracle_mgr.trail.reset()
        h = self.h
        self.q_buf[h].copy_(self.q_buf[0])
        self.v_buf[h].copy_(self.v_buf[0])
        self.ws_buf[h].copy_(self.ws_buf[0])
        self.pa_buf[h].copy_(self.pa_buf[0])
        if self.pa2_buf is not None:
            self.pa2_buf[h].copy_(self.pa2_buf[0])
        self.frame_buf[h].copy_(self.frame_buf[0])
        self.ep_buf[h].copy_(self.ep_buf[0])
        self.fresh_buf[h].copy_(self.fresh_buf[0])
        if self._delay_first_buf is not None:
            self._delay_first_buf[0].fill_(True)
            self._delay_first_buf[h].fill_(True)
        self.fric_buf[h].copy_(self.fric_buf[0])
        self.enc_buf[h].copy_(self.enc_buf[0])
        self.com_buf[h].copy_(self.com_buf[0])
        self.hist_buf[h].copy_(self.hist_buf[0])
        self.aobs_all[h].copy_(self.aobs_all[0])
        self.cobs_all[h].copy_(self.cobs_all[0])

    @torch.no_grad()
    def _push_v_ring(self) -> None:
        assert self.v_ring_cobs is not None
        hw = self.h * self.w
        cobs_flat = self.cobs_all[: self.h].reshape(hw, -1)
        targ_flat = self.v_targ_all[: self.h].reshape(hw)
        val_flat = self.v_valid_all[: self.h].reshape(hw)
        self.v_ring_cobs.index_copy_(0, self.v_ring_ptr, cobs_flat.unsqueeze(0))
        self.v_ring_targ.index_copy_(0, self.v_ring_ptr, targ_flat.unsqueeze(0))
        self.v_ring_valid.index_copy_(0, self.v_ring_ptr, val_flat.unsqueeze(0))
        self.v_ring_ptr.add_(1).remainder_(self.v_buf_iters)
        self.v_ring_fill.add_(1).clamp_(max=self.v_buf_iters)

    @torch.no_grad()
    def _run_v_updates_from_ring(self, src_cobs=None, src_targ=None, src_val=None, cur_n=None) -> None:
        dev = self.device
        hw = self.h * self.w
        if src_cobs is None:
            assert self.v_ring_cobs is not None
            cur_n = self.v_ring_fill[0] * hw
            src_cobs = self.v_ring_cobs.view(self._v_ring_n_tot, -1)
            src_targ = self.v_ring_targ.view(self._v_ring_n_tot)
            src_val = self.v_ring_valid.view(self._v_ring_n_tot)
        n_tot_mb = self.v_updates * self.v_batch
        u_idx = torch.rand((n_tot_mb,), dtype=torch.float32, device=dev)
        if isinstance(cur_n, int):
            idx_all = torch.floor(u_idx * float(cur_n)).to(torch.int64).clamp_(max=cur_n - 1)
        else:
            idx_all = torch.minimum(torch.floor(u_idx * cur_n.to(torch.float32)).to(torch.int64), cur_n - 1)
        torch.index_select(src_cobs, 0, idx_all, out=self.v_cobs_all_mb[: self.v_updates].view(n_tot_mb, -1))
        torch.index_select(src_targ, 0, idx_all, out=self.v_targ_all_mb[: self.v_updates].view(n_tot_mb))
        torch.index_select(src_val, 0, idx_all, out=self.v_valid_all_mb[: self.v_updates].view(n_tot_mb))
        for u in range(self.v_updates):
            self.fast_v.pack.zero_grad()
            self.fast_v.target_val_fwd_bwd(
                self.v_cobs_all_mb[u], None, self.v_targ_all_mb[u],
                self.v_loss_out, self.v_mean_out, self.v_ws_train,
                loss_weight=1.0, valid_mask=self.v_valid_all_mb[u],
            )
            self.found_inf_v[0].copy_((~torch.isfinite(self.v_loss_out[0])).float())
            self.fast_v.pack.step(found_inf=self.found_inf_v, do_renorm=True, do_polyak=True)

    @torch.no_grad()
    def rollout_and_bwd(
        self,
        *,
        eps_override: list[torch.Tensor] | None = None,
        update_norms: bool = True,
        apply_actor_step: bool = True,
        apply_critic_step: bool = True,
        overlap_critic: bool = False,
        run_ema_stream: bool = False,
    ) -> None:
        w, h = self.w, self.h
        sim = self.sim
        dev = self.device
        main_stream = torch.cuda.current_stream(dev)
        st = ctypes.c_void_p(main_stream.cuda_stream)
        scfg = sim._make_sim_cfg(w, record_tape=True)
        acfg = sim._make_adj_cfg(w)
        tcfg = sim._make_task_cfg()
        with_tp = int(self.with_term_penalty)

        # K3.7 + KDA-v2: Overlap split Target-V mid-trajectory forward on low-priority stream_crit
        _vmid_split = (
            self._vmid_h_split
            if (not (self.clip_end_pre and self.cend_all is not None) and self._vmid_h_split > 1 and self._vmid_h_split < h and self.v_ws_mid_a is not None and self.v_ws_mid_b is not None)
            else 0
        )
        v_mid_overlapped = bool(
            overlap_critic
            and apply_critic_step
            and (
                (self.clip_end_pre and self.cend_all is not None and self.v_ws_pre is not None)
                or (_vmid_split > 0)
                or (h > 1 and self.v_ws_mid is not None)
            )
        )
        aux_async_active = bool(
            (dev.type == "cuda")
            and (overlap_critic or torch.cuda.is_current_stream_capturing())
        )

        # Dual-stream async Critic hiding: BEFORE fork, snapshot V_target, update critic_obs_norm, push prev window
        if overlap_critic and apply_critic_step:
            if update_norms and self.critic_obs_norm is not None:
                for k_n in range(0, h, self.norm_stride):
                    self.critic_obs_norm.update(self.cobs_all[k_n])
            self._push_v_ring()
            self.fast_v.snapshot_target_for_sobolev()
            self.ev_fork.record(main_stream)
            with torch.cuda.stream(self.stream_crit):
                self.stream_crit.wait_event(self.ev_fork)
                self._run_v_updates_from_ring()
                if not v_mid_overlapped:
                    self.ev_crit_done.record(self.stream_crit)

        # 0a. Advance live state [H] -> [0] (K3.3 fused single-launch Triton kernel)
        if dev.type == "cuda":
            _advance_h_to_0_kernel[(w,)](
                self.q_buf[h], self.q_buf[0],
                self.v_buf[h], self.v_buf[0],
                self.ws_buf[h], self.ws_buf[0],
                self.pa_buf[h], self.pa_buf[0],
                self.pa2_buf[h] if self.pa2_buf is not None else self._dummy_f32,
                self.pa2_buf[0] if self.pa2_buf is not None else self._dummy_f32,
                self.frame_buf[h], self.frame_buf[0],
                self.ep_buf[h], self.ep_buf[0],
                self.fresh_buf[h], self.fresh_buf[0],
                self.fric_buf[h], self.fric_buf[0],
                self.enc_buf[h], self.enc_buf[0],
                self.com_buf[h], self.com_buf[0],
                self.hist_buf[h].view(w, -1), self.hist_buf[0].view(w, -1),
                self.aobs_all[h], self.aobs_all[0],
                self.cobs_all[h], self.cobs_all[0],
                HAS_PA2=1 if self.pa2_buf is not None else 0,
                HIST_ELEMS=self.obs_hist * self.hist_frame_dim,
                AOBS_DIM=self.task.actor_obs_dim,
                COBS_DIM=self.task.critic_obs_dim,
                BLOCK_G=128,
                num_warps=4,
            )
        else:
            self.q_buf[0].copy_(self.q_buf[h])
            self.v_buf[0].copy_(self.v_buf[h])
            self.ws_buf[0].copy_(self.ws_buf[h])
            self.pa_buf[0].copy_(self.pa_buf[h])
            if self.pa2_buf is not None:
                self.pa2_buf[0].copy_(self.pa2_buf[h])
            self.frame_buf[0].copy_(self.frame_buf[h])
            self.ep_buf[0].copy_(self.ep_buf[h])
            self.fresh_buf[0].copy_(self.fresh_buf[h])
            self.fric_buf[0].copy_(self.fric_buf[h])
            self.enc_buf[0].copy_(self.enc_buf[h])
            self.com_buf[0].copy_(self.com_buf[h])
            self.hist_buf[0].copy_(self.hist_buf[h])
            self.aobs_all[0].copy_(self.aobs_all[h])
            self.cobs_all[0].copy_(self.cobs_all[h])

        if self._delay_first_buf is not None:
            self._delay_first_buf[0].copy_(self._delay_first_buf[h])

        # 0a.5 + 0a.6 Merged (K3.3): OracleBranch Injection + EMAStream Start Mixing
        has_ora = self.oracle_mgr is not None
        has_ema = self.ema_stream is not None
        if has_ora or has_ema:
            br_valid: torch.Tensor | None = None
            ema_over: torch.Tensor | None = None
            if has_ora:
                assert self.oracle_mgr is not None
                br_valid = self.oracle_mgr.inject_branch_starts_inplace(
                    self.q_buf[0],
                    self.v_buf[0],
                    self.ws_buf[0],
                    self.pa_buf[0],
                    self.frame_buf[0],
                    ep_0=self.ep_buf[0],
                    fresh_0=self.fresh_buf[0],
                    hist_0=self.hist_buf[0],
                    fric_0=self.fric_buf[0],
                    enc_0=self.enc_buf[0],
                    com_0=self.com_buf[0],
                )
            if has_ema:
                assert self.ema_stream is not None
                ema_over = self.ema_stream.overwrite_bptt_starts(
                    self.ema_stream_frac,
                    self.q_buf[0],
                    self.v_buf[0],
                    self.frame_buf[0],
                    self.pa_buf[0],
                    self.hist_buf[0],
                    self.fresh_buf[0],
                    horizon=h,
                    rst_ws=self.ws_buf[0],
                    rst_ep=self.ep_buf[0],
                    rst_fric=self.fric_buf[0],
                    rst_enc=self.enc_buf[0],
                    rst_com=self.com_buf[0],
                    rst_aobs=self.aobs_all[0],
                    require_active=True,
                )

            br_start = self.oracle_mgr.branch_start if (has_ora and self.oracle_mgr is not None) else w
            w_br = self.oracle_mgr.w_branch if (has_ora and self.oracle_mgr is not None) else 0
            k_ema_max = min(int(w * self.ema_stream_frac), w) if has_ema else 0
            ema_start = w - k_ema_max
            s_dirty = min(br_start, ema_start)
            n_dirty = w - s_dirty
            if n_dirty > 0:
                self._obs_from_reset(
                    self.q_buf[0], self.v_buf[0], self.pa_buf[0], self.frame_buf[0],
                    self.fric_buf[0], self.enc_buf[0], self.com_buf[0],
                    self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
                    self.rst_aobs, self.rst_cobs,
                    row_slice=slice(s_dirty, w),
                    need_aobs=has_ora,
                )
                if dev.type == "cuda":
                    assert (not has_ora) or (
                        self.oracle_mgr is not None
                        and br_valid is not None
                        and self._br_only_buf is not None
                    )
                    _merge_oracle_ema_flags_kernel[(n_dirty,)](
                        br_valid.view(torch.uint8) if (has_ora and br_valid is not None) else self._dummy_u8,
                        ema_over.view(torch.uint8) if (has_ema and ema_over is not None) else self._dummy_u8,
                        self.pa_buf[0],
                        self.pa2_buf[0] if self.pa2_buf is not None else self._dummy_f32,
                        self.failure_curr.env_from_start.view(torch.uint8) if self.failure_curr is not None else self._dummy_u8,
                        self.failure_curr.env_rv_target if self.failure_curr is not None else self._dummy_i32,
                        self.failure_curr.env_rev_target if self.failure_curr is not None else self._dummy_i32,
                        self.rst_hist_prop[:n_dirty].view(n_dirty, -1),
                        self.rst_aobs[:n_dirty],
                        self.rst_cobs[:n_dirty],
                        self.hist_buf[0].view(w, -1),
                        self.aobs_all[0],
                        self.cobs_all[0],
                        self._br_only_buf.view(torch.uint8) if (has_ora and self._br_only_buf is not None) else self._dummy_u8,
                        s_dirty,
                        br_start,
                        w_br,
                        HAS_ORACLE=1 if has_ora else 0,
                        HAS_EMA=1 if has_ema else 0,
                        HAS_PA2=1 if self.pa2_buf is not None else 0,
                        HAS_FC=1 if self.failure_curr is not None else 0,
                        HIST_ELEMS=self.obs_hist * self.hist_frame_dim,
                        AOBS_DIM=self.task.actor_obs_dim,
                        COBS_DIM=self.task.critic_obs_dim,
                        BLOCK_G=128,
                        num_warps=4,
                    )
                    if has_ora and self.oracle_mgr is not None:
                        self.oracle_mgr.restore_branch_obs_hist_inplace(
                            self.hist_buf[0],
                            self.aobs_all[0],
                            valid_mask_override=self._br_only_buf,
                        )
                        if self.use_pi_body:
                            sl_b = self.oracle_mgr.branch_slice
                            self._fill_pi_body(self.aobs_all[0][sl_b], self.frame_buf[0][sl_b])
                else:
                    sl_d = slice(s_dirty, w)
                    if has_ora and self.oracle_mgr is not None and br_valid is not None:
                        sl = self.oracle_mgr.branch_slice
                        br_only = br_valid & (~ema_over[sl]) if ema_over is not None else br_valid
                        off_b = br_start - s_dirty
                        end_b = off_b + self.oracle_mgr.w_branch
                        bv2 = br_only.unsqueeze(-1)
                        bv3 = bv2.unsqueeze(-1)
                        if self.pa2_buf is not None:
                            torch.where(bv2, self.pa_buf[0][sl], self.pa2_buf[0][sl], out=self.pa2_buf[0][sl])
                        if self.failure_curr is not None:
                            assert self._oracle_false_br is not None and self._oracle_neg1_br is not None
                            torch.where(br_only, self._oracle_false_br, self.failure_curr.env_from_start[sl], out=self.failure_curr.env_from_start[sl])
                            torch.where(br_only, self._oracle_neg1_br, self.failure_curr.env_rv_target[sl], out=self.failure_curr.env_rv_target[sl])
                            torch.where(br_only, self._oracle_neg1_br, self.failure_curr.env_rev_target[sl], out=self.failure_curr.env_rev_target[sl])
                        torch.where(bv3, self.rst_hist_prop[off_b:end_b], self.hist_buf[0][sl], out=self.hist_buf[0][sl])
                        torch.where(bv2, self.rst_aobs[off_b:end_b], self.aobs_all[0][sl], out=self.aobs_all[0][sl])
                        torch.where(bv2, self.rst_cobs[off_b:end_b], self.cobs_all[0][sl], out=self.cobs_all[0][sl])
                        self.oracle_mgr.restore_branch_obs_hist_inplace(self.hist_buf[0], self.aobs_all[0], valid_mask_override=br_only)
                        if self.use_pi_body:
                            self._fill_pi_body(self.aobs_all[0][sl], self.frame_buf[0][sl])
                    if has_ema and ema_over is not None:
                        em_d = ema_over[sl_d]
                        if self.pa2_buf is not None:
                            torch.where(ema_over.unsqueeze(-1), self.pa_buf[0], self.pa2_buf[0], out=self.pa2_buf[0])
                        if self.failure_curr is not None:
                            torch.where(ema_over, self._true_w, self.failure_curr.env_from_start, out=self.failure_curr.env_from_start)
                            torch.where(ema_over, self._neg1_w, self.failure_curr.env_rv_target, out=self.failure_curr.env_rv_target)
                            torch.where(ema_over, self._neg1_w, self.failure_curr.env_rev_target, out=self.failure_curr.env_rev_target)
                        torch.where(em_d.unsqueeze(-1), self.rst_cobs[:n_dirty], self.cobs_all[0][sl_d], out=self.cobs_all[0][sl_d])

        # 0a.7 Resample S2R per-world physics/delay DR for worlds that reset in previous rollout (CUDA-Graph-safe)
        if self.use_dr_kp or self.use_dr_kd or self.use_dr_mass or self.use_dr_delay:
            res_m = self._dr_need_resample | (self.fresh_buf[0] > 0)
            if self.clean_n > 0:
                res_m = res_m.clone()
                res_m[: self.clean_n] = False
            res_m2 = res_m.unsqueeze(-1)
            if self._dr_kp_buf is not None:
                kp_s = self.dr_kp_lo + (self.dr_kp_hi - self.dr_kp_lo) * torch.rand((w, G1_NU), device=dev)
                torch.where(res_m2, kp_s, self._dr_kp_buf, out=self._dr_kp_buf)
                if self.clean_n > 0:
                    self._dr_kp_buf[: self.clean_n].fill_(1.0)
            if self._dr_kd_buf is not None:
                kd_s = self.dr_kd_lo + (self.dr_kd_hi - self.dr_kd_lo) * torch.rand((w, G1_NU), device=dev)
                torch.where(res_m2, kd_s, self._dr_kd_buf, out=self._dr_kd_buf)
                if self.clean_n > 0:
                    self._dr_kd_buf[: self.clean_n].fill_(1.0)
            if self._dr_mass_buf is not None:
                ma_s = self.dr_mass_lo + (self.dr_mass_hi - self.dr_mass_lo) * torch.rand((w,), device=dev)
                torch.where(res_m, ma_s, self._dr_mass_buf, out=self._dr_mass_buf)
                if self.clean_n > 0:
                    self._dr_mass_buf[: self.clean_n].zero_()
            if self._dr_delay_d is not None:
                if self.dr_delay_discrete:
                    d_s = (torch.rand((w, 1), device=dev) < (self.dr_delay_prob * self._dr_delay_scale_t)).float()
                else:
                    dm_on = (torch.rand((w, 1), device=dev) < self.dr_delay_prob).float()
                    d_s = dm_on * (self.dr_delay_max * torch.rand((w, 1), device=dev))
                torch.where(res_m2, d_s, self._dr_delay_d, out=self._dr_delay_d)
                if self.clean_n > 0:
                    self._dr_delay_d[: self.clean_n].zero_()
        if self._delay_first_buf is not None:
            self._delay_first_buf[0].logical_or_((self.fresh_buf[0] > 0).unsqueeze(-1))
            if has_ora or has_ema:
                ov_m = torch.zeros((w,), dtype=torch.bool, device=dev)
                if has_ora and self.oracle_mgr is not None and br_valid is not None:
                    ov_m[self.oracle_mgr.branch_slice] |= br_valid
                if has_ema and ema_over is not None:
                    ov_m |= ema_over
                self._delay_first_buf[0].logical_or_(ov_m.unsqueeze(-1))

        # 0b. Pre-sample 1 reset pool per rollout (overlapped on stream_aux with k=0 forward)
        use_fwd_fuse = bool(self.use_v5_fwd_fuse)
        use_bwd_fuse = bool(self.use_v5_bwd_fuse)
        if aux_async_active:
            self.ev_rst_fork.record(main_stream)
            with torch.cuda.stream(self.stream_aux):
                self.stream_aux.wait_event(self.ev_rst_fork)
                rst = self._sample_reset_pool()
                self._obs_from_reset(
                    rst["q"], rst["v"], rst["prev_a"], self.rst_frames,
                    rst["friction"], rst["enc_bias"], rst["com"],
                    self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
                    self.rst_aobs, self.rst_cobs,
                    mid_hist_mask=self._mid_hist_mask if self.mid_hist_from_ref else None,
                )
                rst_q, rst_v, rst_pa = rst["q"], rst["v"], rst["prev_a"]
                rst_ep_i32 = rst["ep"].to(torch.int32)
                rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
                rst_fric, rst_enc, rst_com = rst["friction"], rst["enc_bias"], rst["com"]
                self.ev_rst_done.record(self.stream_aux)
        else:
            rst = self._sample_reset_pool()
            self._obs_from_reset(
                rst["q"], rst["v"], rst["prev_a"], self.rst_frames,
                rst["friction"], rst["enc_bias"], rst["com"],
                self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
                self.rst_aobs, self.rst_cobs,
                mid_hist_mask=self._mid_hist_mask if self.mid_hist_from_ref else None,
            )
            rst_q, rst_v, rst_pa = rst["q"], rst["v"], rst["prev_a"]
            rst_ep_i32 = rst["ep"].to(torch.int32)
            rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
            rst_fric, rst_enc, rst_com = rst["friction"], rst["enc_bias"], rst["com"]

        # 1. Forward Differentiable Rollout (k = 0 .. H-1) with current online Actor
        k24_sparse_goals = bool(
            use_fwd_fuse and self._has_k24_pack_mux and self.task.has_sparse_goal_offsets
        )
        ema_async_active = bool(
            run_ema_stream
            and (self.ema_stream is not None)
            and (dev.type == "cuda")
            and (overlap_critic or torch.cuda.is_current_stream_capturing())
        )
        ema_fork_k = ((h - 1) // self.norm_stride) * self.norm_stride if update_norms else 0
        if use_fwd_fuse and (not aux_async_active):
            self._v5_rng_counter.add_(1)
        for k in range(h):
            if update_norms and (k % self.norm_stride) == 0:
                if self.actor_obs_norm is not None:
                    self.actor_obs_norm.update(self.aobs_all[k])
                if (not overlap_critic) and self.critic_obs_norm is not None:
                    self.critic_obs_norm.update(self.cobs_all[k])
            if ema_async_active and k == ema_fork_k:
                assert self.ema_stream is not None
                self.ev_ema_fork.record(main_stream)
                with torch.cuda.stream(self.stream_ema):
                    self.stream_ema.wait_event(self.ev_ema_fork)
                    self.ema_stream.step_graph_body(
                        self.fast_actor,
                        self.actor_obs_norm,
                        use_ema=True,
                        refresh_reset_pool=False,
                    )
                    self.ev_ema_done.record(self.stream_ema)

            if eps_override is not None:
                self.eps_buf[k].copy_(eps_override[k])
            else:
                self.eps_buf[k].normal_()
                if self.clean_n > 0:
                    self.eps_buf[k][: self.clean_n].zero_()

            act_k, logp_k = self.fast_actor.sample_fwd(
                self.aobs_all[k], self.eps_buf[k], self.actor_ws[k],
                deterministic=False, use_snapshot=False,
            )
            if self.action_prior_rho != 0.0:
                if dev.type == "cuda":
                    ref_src = self.bones_lib.ref if (self.is_bones and self.bones_lib is not None) else self.task.ref_qvel
                    ref_stride = int(ref_src.stride(0))
                    qd_off = 42 if (self.is_bones and self.bones_lib is not None) else 6
                    _add_action_prior_kernel[(w,)](
                        act_k,
                        self.frame_buf[k],
                        self.ref_last_i32,
                        ref_src,
                        self._prior_vel_coeff_act,
                        self._act_exec_buf,
                        w,
                        REF_STRIDE=ref_stride,
                        QD_OFF=qd_off,
                        num_warps=1,
                    )
                else:
                    f_n_prior = torch.minimum(self.frame_buf[k] + 1, self.ref_last_i32[self.frame_buf[k].long()])
                    if self.is_bones and self.bones_lib is not None:
                        ref_qd_p = self.bones_lib.ref[f_n_prior.long(), 42:71].float()
                    else:
                        ref_qd_p = self.task.ref_qvel[f_n_prior.long(), 6:35]
                    torch.add(act_k, ref_qd_p * self._prior_vel_coeff_act.unsqueeze(0), out=self._act_exec_buf)
                act_k = self._act_exec_buf
            _use_ctrl_delay = (
                self.use_dr_delay
                and self._dr_delay_d is not None
                and self._ctrl_delay_prev is not None
                and self._d_eff_buf is not None
                and self._zero_d_eff is not None
                and self._delay_first_buf is not None
            )
            if _use_ctrl_delay:
                torch.where(self._delay_first_buf[k], self._zero_d_eff, self._dr_delay_d, out=self._d_eff_buf)
                if not self.dr_delay_discrete:
                    self._d_eff_buf.mul_(self._dr_delay_scale_t)
            if self.use_dr_mid_push:
                mp_m = (torch.rand((w,), device=dev) < self.dr_mid_push_prob) & (self.fresh_buf[k] == 0)
                if self.clean_n > 0:
                    mp_m[: self.clean_n] = False
                mp_s = mp_m.float().unsqueeze(-1) * self._mid_push_scale_t
                if self.dr_mid_push_xy > 0.0:
                    dv_xy = (torch.rand((w, 2), device=dev) * 2.0 - 1.0) * (self.dr_mid_push_xy * mp_s)
                    self.v_buf[k][:, 0:2].add_(dv_xy)
                if self.dr_mid_push_ang > 0.0:
                    dw_rp = (torch.rand((w, 2), device=dev) * 2.0 - 1.0) * (self.dr_mid_push_ang * mp_s)
                    self.v_buf[k][:, 3:5].add_(dw_rp)
            self.logp_all[k].copy_(logp_k)
            tape_k = sim._get_tape_buf(w, k, dev)
            mb_ptr = _ptr(self.mberr_post) if self.mberr_post is not None else ctypes.c_void_p(0)
            tcfg_fwd = (
                sim._make_task_cfg(
                    prev2_action=self.pa2_buf[k] if self.pa2_buf is not None else None,
                    ctrl_delay_prev=self._ctrl_delay_prev if _use_ctrl_delay else None,
                    ctrl_delay_d=self._d_eff_buf if _use_ctrl_delay else None,
                )
                if (self.pa2_buf is not None or _use_ctrl_delay)
                else tcfg
            )

            if use_fwd_fuse:
                if self.is_bones:
                    assert (
                        self.bones_lib is not None
                        and self._bones_qpos is not None
                        and self._bones_bpos is not None
                        and self._bones_bquat is not None
                        and self._bones_blin is not None
                        and self._bones_bang is not None
                        and self._bones_idx_cur is not None
                        and self._bones_idx_prev is not None
                    )
                    rc = sim._lib.g1_launch_bones_step_kin_bm_v5_fwd(
                        ctypes.byref(scfg), ctypes.byref(tcfg_fwd), with_tp,
                        int(sim.residual_action), float(self.action_range),
                        int(self.bones_lib.is_fp16),
                        _ptr(act_k), _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                        _ptr(self.pa_buf[k]), _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                        _ptr(self.bones_lib.ref), _ptr(self.ref_last_i32),
                        _ptr(self.frame_buf[k]), _ptr(self.fresh_buf[k]),
                        _ptr(self._bones_idx_cur), _ptr(self._bones_idx_prev),
                        _ptr(self._bones_qpos[k]), _ptr(self._bones_bpos[k]), _ptr(self._bones_bquat[k]),
                        _ptr(self._bones_blin[k]), _ptr(self._bones_bang[k]),
                        0, _ptr(tape_k), int(sim.fwd_wpb),
                        _ptr(self.a_nm_buf[k]), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]),
                        _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                        _ptr(self.rew_raw), _ptr(self.term_f),
                        _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post), mb_ptr, st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo bones_step_kin_bm_v5_fwd failed ({rc})")
                else:
                    rc = sim._lib.g1_launch_step_kin_bm_indexed_v5_fwd(
                        ctypes.byref(scfg), ctypes.byref(tcfg_fwd), with_tp,
                        int(sim.residual_action), float(self.action_range),
                        _ptr(act_k), _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                        _ptr(self.pa_buf[k]), _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                        _ptr(self.ref_qpos_xyzw), _ptr(self.ref_body_pos), _ptr(self.ref_body_quat),
                        _ptr(self.ref_body_lin), _ptr(self.ref_body_ang),
                        _ptr(self.ref_last_i32), _ptr(self.frame_buf[k]), _ptr(self.fresh_buf[k]),
                        0, _ptr(tape_k), int(sim.fwd_wpb),
                        _ptr(self.a_nm_buf[k]), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]),
                        _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                        _ptr(self.rew_raw), _ptr(self.term_f),
                        _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post), mb_ptr, st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo step_kin_bm_indexed_v5_fwd failed ({rc})")

                if aux_async_active and k == 0:
                    main_stream.wait_event(self.ev_rst_done)
                    self._v5_rng_counter.add_(1)
                pargs = _StepPackMuxArgs(
                    num_worlds=w, obs_hist=self.obs_hist, goal_steps=self.task.goal_steps,
                    aobs_dim=self.task.actor_obs_dim, cobs_dim=self.task.critic_obs_dim,
                    anc_a_dim=self.anc_a_dim, deployable=int(self.deployable),
                    use_mberr=int(self.use_mberr), obs_noise=int(self.obs_noise),
                    step_salt=int(k * 7919 + 17),
                    rng_counter=_ptr(self._v5_rng_counter),
                    prop_noise_lim=_ptr(self._prop_noise_lim),
                    anc_noise_lim=_ptr(self._anc_a_noise_lim),
                    q_post=_ptr(self.q_post[k]), v_post=_ptr(self.v_post[k]),
                    ws_post=_ptr(self.ws_post), a_nm=_ptr(self.a_nm_buf[k]),
                    rew_raw=_ptr(self.rew_raw), term_f=_ptr(self.term_f),
                    prop_post=_ptr(self.prop_post), anc_post=_ptr(self.anc_post),
                    rerr_post=_ptr(self.rerr_post), mberr_post=mb_ptr,
                    frame_post=_ptr(self.frame_post[k]), ep_k=_ptr(self.ep_buf[k]),
                    max_ep_per_env=_ptr(self.max_ep_per_env), ref_last=_ptr(self.ref_last_i32),
                    goal_feat=_ptr(self.goal_feat), fric_k=_ptr(self.fric_buf[k]),
                    enc_k=_ptr(self.enc_buf[k]), com_k=_ptr(self.com_buf[k]),
                    hist_k=_ptr(self.hist_buf[k]),
                    rst_q=_ptr(rst_q), rst_v=_ptr(rst_v), rst_pa=_ptr(rst_pa),
                    rst_frame=_ptr(self.rst_frames), rst_ep=_ptr(rst_ep_i32),
                    rst_fresh=_ptr(rst_fresh_u8), rst_fric=_ptr(rst_fric),
                    rst_enc=_ptr(rst_enc), rst_com=_ptr(rst_com),
                    rst_prop_noisy=ctypes.c_void_p(0), rst_anc_noisy=ctypes.c_void_p(0),
                    rst_hist=_ptr(self.rst_hist_prop), rst_aobs=_ptr(self.rst_aobs),
                    rst_cobs=_ptr(self.rst_cobs),
                    out_rew=_ptr(self.rew_all[k]), out_rew_pure=_ptr(self.rew_pure_all[k]),
                    out_term=_ptr(self.term_all[k]), out_done=_ptr(self.done_all[k]),
                    out_trunc=_ptr(self.trunc_all[k]), out_bad=_ptr(self.bad_all[k]),
                    out_cobs_post=_ptr(self.cobs_H_raw) if k == h - 1 else ctypes.c_void_p(0),
                    out_aobs_post=ctypes.c_void_p(0),
                    out_prop_noisy_post=ctypes.c_void_p(0), out_anc_noisy_post=ctypes.c_void_p(0),
                    next_q=_ptr(self.q_buf[k + 1]), next_v=_ptr(self.v_buf[k + 1]),
                    next_ws=_ptr(self.ws_buf[k + 1]), next_pa=_ptr(self.pa_buf[k + 1]),
                    next_frame=_ptr(self.frame_buf[k + 1]), next_ep=_ptr(self.ep_buf[k + 1]),
                    next_fresh=_ptr(self.fresh_buf[k + 1]), next_fric=_ptr(self.fric_buf[k + 1]),
                    next_enc=_ptr(self.enc_buf[k + 1]), next_com=_ptr(self.com_buf[k + 1]),
                    next_prop_noisy=ctypes.c_void_p(0), next_anc_noisy=ctypes.c_void_p(0),
                    next_hist=_ptr(self.hist_buf[k + 1]), next_aobs=_ptr(self.aobs_all[k + 1]),
                    next_cobs=_ptr(self.cobs_all[k + 1]),
                    bones_ref=_ptr(self.bones_lib.ref) if (self.is_bones and self.bones_lib is not None) else ctypes.c_void_p(0),
                    bones_is_fp16=int(self.bones_lib.is_fp16) if (self.is_bones and self.bones_lib is not None) else 0,
                    obs_noise_start_env=int(self.clean_n),
                )
                if self._has_k24_pack_mux:
                    pargs.goal_offsets_i32 = (
                        _ptr(self.task.goal_offsets_i32) if k24_sparse_goals else ctypes.c_void_p(0)
                    )
                    pargs.ref_q_post = ctypes.c_void_p(0)
                    pargs.out_risk = ctypes.c_void_p(0)
                rc = sim._lib.g1_launch_pack_post_and_mux_v5(ctypes.byref(pargs), st)
                if rc != 0:
                    raise RuntimeError(f"sapo pack_post_and_mux_v5 failed ({rc})")

                if self.task.has_sparse_goal_offsets and (not k24_sparse_goals):
                    fill_sparse_goal_inplace(
                        self.frame_buf[k + 1], self.ref_last_i32, self.goal_feat, self.task.goal_offsets_i32,
                        aobs_buf=self.aobs_all[k + 1], a_gref_off=self._a_gref_off,
                        cobs_buf=self.cobs_all[k + 1], c_gref_off=self._c_gref_off,
                        q0=self.task.q0,
                    )
                    if k == h - 1:
                        fill_sparse_goal_inplace(
                            self.frame_post[k], self.ref_last_i32, self.goal_feat, self.task.goal_offsets_i32,
                            cobs_buf=self.cobs_H_raw, c_gref_off=self._c_gref_off,
                            q0=self.task.q0,
                        )
                self._fill_pi_body(
                    self.aobs_all[k + 1],
                    self.frame_buf[k + 1],
                    skip_mask_u8=self.done_all[k].view(torch.uint8),
                )
            else:
                torch.mul(act_k, self.action_range, out=self.a_nm_buf[k])

                if self.is_bones:
                    assert (
                        self.bones_lib is not None
                        and self._bones_qpos is not None
                        and self._bones_bpos is not None
                        and self._bones_bquat is not None
                        and self._bones_blin is not None
                        and self._bones_bang is not None
                        and self._bones_idx_cur is not None
                        and self._bones_idx_prev is not None
                    )
                    rc = sim._lib.g1_launch_bones_ctrl_of_indexed_fwd(
                        w, int(sim.residual_action), int(self.bones_lib.is_fp16),
                        _ptr(self.a_nm_buf[k]), _ptr(self.frame_buf[k]), _ptr(self.ref_last_i32),
                        _ptr(self.bones_lib.ref), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]), st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo bones_ctrl_of_indexed_fwd failed ({rc})")
                    self.bones_lib.materialize(
                        self.frame_post[k], prev_frames=self.frame_buf[k],
                        out_qpos=self._bones_qpos[k], out_bpos=self._bones_bpos[k],
                        out_bquat=self._bones_bquat[k], out_blin=self._bones_blin[k],
                        out_bang=self._bones_bang[k],
                    )
                    rq_p = _ptr(self._bones_qpos[k])
                    rbp_p = _ptr(self._bones_bpos[k])
                    rbq_p = _ptr(self._bones_bquat[k])
                    rbl_p = _ptr(self._bones_blin[k])
                    rba_p = _ptr(self._bones_bang[k])
                    ic_p = _ptr(self._bones_idx_cur)
                    ip_p = _ptr(self._bones_idx_prev)
                else:
                    rc = sim._lib.g1_launch_ctrl_of_indexed_fwd(
                        w, int(sim.residual_action),
                        _ptr(self.a_nm_buf[k]), _ptr(self.frame_buf[k]), _ptr(self.ref_last_i32),
                        _ptr(self.ref_qpos_xyzw), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]), st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo ctrl_of_indexed_fwd failed ({rc})")
                    rq_p = _ptr(self.ref_qpos_xyzw)
                    rbp_p = _ptr(self.ref_body_pos)
                    rbq_p = _ptr(self.ref_body_quat)
                    rbl_p = _ptr(self.ref_body_lin)
                    rba_p = _ptr(self.ref_body_ang)
                    ic_p = _ptr(self.frame_post[k])
                    ip_p = _ptr(self.frame_buf[k])

                if _use_ctrl_delay and self._ctrl_delay_prev is not None and self._ctrl_delay_tmp is not None and self._d_eff_buf is not None:
                    self._ctrl_delay_tmp.copy_(self.ctrl_buf[k])
                    torch.lerp(self._ctrl_delay_tmp, self._ctrl_delay_prev, self._d_eff_buf, out=self.ctrl_buf[k])
                    self._ctrl_delay_prev.copy_(self._ctrl_delay_tmp)
                rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
                    ctypes.byref(scfg), ctypes.byref(tcfg_fwd), with_tp,
                    _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                    _ptr(self.ctrl_buf[k]), _ptr(self.a_nm_buf[k]), _ptr(self.pa_buf[k]),
                    _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                    rq_p, rbp_p, rbq_p, rbl_p, rba_p,
                    ic_p, ip_p, _ptr(self.fresh_buf[k]),
                    0, _ptr(tape_k), int(sim.fwd_wpb),
                    _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                    _ptr(self.rew_raw), _ptr(self.term_f),
                    _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post),
                    ctypes.c_void_p(0), mb_ptr, st,
                )
                if rc != 0:
                    raise RuntimeError(f"sapo step_kin_bm_indexed_v4_fwd failed ({rc})")

                bad_k = (~torch.isfinite(self.q_post[k]).all(dim=-1)) | (~torch.isfinite(self.v_post[k]).all(dim=-1))
                rew_safe = torch.where(bad_k | (~torch.isfinite(self.rew_raw)), torch.zeros_like(self.rew_raw), self.rew_raw)
                term_k = (self.term_f > 0.5) | bad_k
                ep_next = self.ep_buf[k] + 1
                cend_k = self.frame_post[k] >= self.ref_last_i32[self.frame_post[k]]
                tout_k = ep_next >= self.max_ep_per_env
                done_k = term_k | cend_k | tout_k
                trunc_k = (cend_k | tout_k) & (~term_k)

                self.rew_all[k].copy_(rew_safe)
                self.rew_pure_all[k].copy_(rew_safe)
                self.term_all[k].copy_(term_k)
                self.done_all[k].copy_(done_k)
                self.trunc_all[k].copy_(trunc_k)
                self.bad_all[k].copy_(bad_k)

                pack_gsac_obs_bf16(
                    self.prop_post, self.anc_post, self.rerr_post, self.frame_post[k],
                    self.ref_last_i32, self.goal_feat, self.fric_buf[k], self.enc_buf[k], self.com_buf[k],
                    None, self.cobs_post,
                    goal_steps=self.task.goal_steps, deployable=self.deployable,
                    mberr=self.mberr_post if self.use_mberr else None,
                    goal_offsets_i32=self.task.goal_offsets_i32 if self.task.has_sparse_goal_offsets else None,
                )
                if k == h - 1:
                    self.cobs_H_raw.copy_(self.cobs_post)

                self._build_noisy_parts(
                    self.q_post[k], self.frame_post[k], self.prop_post, self.anc_post, self.rerr_post,
                    self.p_noisy_post, self.a_noisy_post,
                )
                if self.obs_hist > 1:
                    self.hist_post[:, :-1, :].copy_(self.hist_buf[k][:, 1:, :])
                    self.hist_post[:, -1, :].copy_(self.p_noisy_post)
                else:
                    self.hist_post[:, 0, :].copy_(self.p_noisy_post)
                self._assemble_aobs(self.hist_post, self.a_noisy_post, self.frame_post[k], self.aobs_post)

                d1 = done_k
                d2 = done_k.unsqueeze(-1)
                d3 = d2.unsqueeze(-1)
                if aux_async_active and k == 0:
                    main_stream.wait_event(self.ev_rst_done)
                torch.where(d2, rst_q, self.q_post[k], out=self.q_buf[k + 1])
                torch.where(d2, rst_v, self.v_post[k], out=self.v_buf[k + 1])
                torch.where(d2, torch.zeros_like(self.ws_post), self.ws_post, out=self.ws_buf[k + 1])
                torch.where(d2, rst_pa, self.a_nm_buf[k], out=self.pa_buf[k + 1])
                torch.where(d1, self.rst_frames, self.frame_post[k], out=self.frame_buf[k + 1])
                torch.where(d1, rst_ep_i32, ep_next, out=self.ep_buf[k + 1])
                torch.where(d1, rst_fresh_u8, self._zero_u8, out=self.fresh_buf[k + 1])
                torch.where(d1, rst_fric, self.fric_buf[k], out=self.fric_buf[k + 1])
                torch.where(d2, rst_enc, self.enc_buf[k], out=self.enc_buf[k + 1])
                torch.where(d2, rst_com, self.com_buf[k], out=self.com_buf[k + 1])
                torch.where(d3, self.rst_hist_prop, self.hist_post, out=self.hist_buf[k + 1])
                torch.where(d2, self.rst_aobs, self.aobs_post, out=self.aobs_all[k + 1])
                torch.where(d2, self.rst_cobs, self.cobs_post, out=self.cobs_all[k + 1])

            if self.pa2_buf is not None:
                torch.where(self.done_all[k].unsqueeze(-1), rst_pa, self.pa_buf[k], out=self.pa2_buf[k + 1])
            if self._delay_first_buf is not None:
                torch.logical_or(
                    self.done_all[k].unsqueeze(-1),
                    (self.fresh_buf[k + 1] > 0).unsqueeze(-1),
                    out=self._delay_first_buf[k + 1],
                )

            # KDA-v2: Fork Target-V mid Chunk A (cobs_all[1:_vmid_split]) onto stream_crit
            # immediately once ready so stream_crit fills the t=11..16ms idle gap!
            if v_mid_overlapped and _vmid_split > 0 and k == (_vmid_split - 2):
                assert self.v_ws_mid_a is not None and self.v_mid_pair_buf is not None
                n_a = (_vmid_split - 1) * w
                self.ev_vmid_a_ready.record(main_stream)
                with torch.cuda.stream(self.stream_crit):
                    self.stream_crit.wait_event(self.ev_vmid_a_ready)
                    self.fast_v.forward_values(
                        self.cobs_all[1:_vmid_split].reshape(n_a, -1),
                        None, self.v_ws_mid_a, use_target=True, use_snapshot=True,
                    )
                    self.v_mid_pair_buf[:, :n_a].copy_(self.v_ws_mid_a.v_out)

        if update_norms:
            self.reward_normalizer.update_from_transitions(
                self.rew_all[:h], self.done_all[:h].view(torch.uint8)
            )

        if self.clip_end_pre and self.cend_all is not None:
            self.cend_all[:h].copy_(
                self.frame_post_all[:h] >= self.ref_last_i32[self.frame_post_all[:h].long()]
            )

        def _run_curr_and_oracle() -> None:
            if update_norms and self.is_bones:
                if self.failure_curr is not None:
                    assert self._bones_qpos is not None
                    self.failure_curr.observe_rollout_graph(
                        self.frame_pre_all[:h],
                        self.frame_post_all[:h],
                        self.q_post[:h],
                        self.v_post[:h],
                        self.a_nm_buf[:h],
                        self._bones_qpos[:h],
                        self.rew_pure_all[:h],
                        self.term_all[:h],
                        self.done_all[:h],
                        self.max_ep_per_env,
                        self.rst_from_start,
                        self.rst_rv_target,
                        self.rst_rev_target,
                        self.rst_rev_lead,
                        self.rst_max_ep,
                    )
                else:
                    scores_h = (self.rew_pure_all[:h] / self.task.max_reward) * (~self.term_all[:h]).float()
                    self.sampler.update(self.frame_post_all[:h], scores_h, self.term_all[:h])
            if update_norms and self.oracle_mgr is not None:
                self.oracle_mgr.observe_online_rollout(
                    self.q_buf[:h],
                    self.v_buf[:h],
                    self.pa_buf[:h],
                    self.frame_pre_all[:h],
                    self.term_all[:h],
                    self.done_all[:h],
                    hist_pre_h=self.hist_buf[:h],
                    frame_post_h=self.frame_post_all[:h],
                    q_post_h=self.q_post[:h],
                    v_post_h=self.v_post[:h],
                    pa_post_h=self.a_nm_buf[:h],
                    hist_post_h=self.hist_buf[1 : h + 1],
                    bones_lib=self.bones_lib,
                )

        def _run_sc(sc_stream_ptr: ctypes.c_void_p) -> None:
            if self.sc_cost is not None:
                assert self._sc_cost_all is not None and self._sc_dq_all is not None
                if self._sc_strided_fn is not None and dev.type == "cuda":
                    if self.is_bones and self._bones_qpos is not None and self._sc_bones_qr_idx is not None:
                        qr_base_p = _ptr(self._bones_qpos)
                        qr_idx_p = _ptr(self._sc_bones_qr_idx[:h])
                    else:
                        assert self.ref_qpos_xyzw is not None
                        qr_base_p = _ptr(self.ref_qpos_xyzw)
                        qr_idx_p = _ptr(self.frame_post_all[:h])
                    rc = self._sc_strided_fn(
                        ctypes.c_void_p(self.sc_cost._handle),
                        int(h * w),
                        _ptr(self.q_post_all[:h]),
                        int(G1_NQ),
                        7,
                        qr_base_p,
                        int(G1_NQ),
                        7,
                        qr_idx_p,
                        ctypes.byref(self.sc_cost._cfg),
                        _ptr(self._sc_cost_all[:h]),
                        _ptr(self._sc_dq_all[:h]),
                        sc_stream_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo capsule_sc_q_strided_fwd_bwd failed ({rc})")
                else:
                    assert self._sc_q_stack is not None and self._sc_qr_stack is not None
                    self._sc_q_stack[:h].copy_(self.q_post_all[:h, :, 7:36])
                    if self.is_bones and self._bones_qpos is not None:
                        self._sc_qr_stack[:h].copy_(self._bones_qpos[:h, :w, 7:36])
                    else:
                        assert self.ref_qpos_xyzw is not None
                        self._sc_qr_stack[:h].copy_(self.ref_qpos_xyzw[self.frame_post_all[:h].long(), 7:36])
                    self.sc_cost.cost_and_grad(
                        self._sc_q_stack[:h].view(h * w, G1_NU),
                        self._sc_qr_stack[:h].view(h * w, G1_NU),
                        out_cost=self._sc_cost_all[:h].view(h * w),
                        out_dq=self._sc_dq_all[:h].view(h * w, G1_NU),
                    )

        # KDA-v2: Run Capsule SC concurrently with v_H on stream_aux; defer curriculum/oracle & v_mid Chunk B until ev_vH_done!
        if aux_async_active:
            if self.sc_cost is not None:
                self.ev_fwd_done.record(main_stream)
                with torch.cuda.stream(self.stream_aux):
                    self.stream_aux.wait_event(self.ev_fwd_done)
                    _run_sc(ctypes.c_void_p(self.stream_aux.cuda_stream))
                    self.ev_sc_done.record(self.stream_aux)
        else:
            _run_curr_and_oracle()
            _run_sc(st)
            if self.sc_cost is not None:
                self.sc_cost_mean_out.copy_(self._sc_cost_all[:h].mean() / self.task.max_reward)
            self.rew_mean_out.copy_(self.rew_pure_all[:h].mean() / self.task.max_reward)
            self.term_rate_out.copy_(self.term_all[:h].float().mean())

        alpha_f = self.alpha_t[0]
        rscale_f = self.reward_normalizer.get_scale() if update_norms else torch.ones((), device=dev)
        if not update_norms and hasattr(self, "_rscale_override") and self._rscale_override is not None:
            rscale_f = self._rscale_override

        # 2. Terminal State Value V_target(s_H) & exact state gradient dV/ds_H (uncontended by v_mid!)
        boot_H = (~self.term_all[h - 1]) & (~self.bad_all[h - 1])
        if self.clip_end_pre and self.cend_all is not None:
            boot_H = boot_H & (~self.cend_all[h - 1])
        w_b = boot_H.float() * 0.5
        self.boot_scale[0].copy_(w_b)
        self.boot_scale[1].copy_(w_b)
        v_H_pair, d_cobs_H, _ = self.fast_v.value_and_grad_input(
            self.cobs_H_raw, None, self.v_ws_H, use_target=True, use_snapshot=overlap_critic, scale=self.boot_scale
        )
        v_H_min = torch.minimum(v_H_pair[0], v_H_pair[1])
        dc_sum = d_cobs_H.sum(dim=0)
        if self.v_bound is not None:
            v_H_min = v_H_min.clamp(-self.v_bound, self.v_bound)

        if v_mid_overlapped or aux_async_active:
            self.ev_vH_done.record(main_stream)

        # KDA-v2: Fork Target-V mid Chunk B (or full v_mid) AFTER v_H so v_H is never starved,
        # overlapping with FP32 ALU physics adjoint k=H-1..0!
        if v_mid_overlapped:
            with torch.cuda.stream(self.stream_crit):
                self.stream_crit.wait_event(self.ev_vH_done)
                if _vmid_split > 0:
                    assert self.v_ws_mid_b is not None and self.v_mid_pair_buf is not None
                    n_a = (_vmid_split - 1) * w
                    n_b = (h - _vmid_split) * w
                    self.fast_v.forward_values(
                        self.cobs_all[_vmid_split:h].reshape(n_b, -1),
                        None, self.v_ws_mid_b, use_target=True, use_snapshot=True,
                    )
                    self.v_mid_pair_buf[:, n_a:].copy_(self.v_ws_mid_b.v_out)
                elif self.clip_end_pre and self.cend_all is not None:
                    assert self.v_ws_pre is not None
                    cobs_pre_ov = self.cobs_all[:h].reshape(h * w, -1)
                    self.fast_v.forward_values(
                        cobs_pre_ov, None, self.v_ws_pre, use_target=True, use_snapshot=True
                    )
                elif h > 1:
                    assert self.v_ws_mid is not None
                    cobs_mid_ov = self.cobs_all[1:h].reshape((h - 1) * w, -1)
                    self.fast_v.forward_values(
                        cobs_mid_ov, None, self.v_ws_mid, use_target=True, use_snapshot=True
                    )
                self.ev_crit_done.record(self.stream_crit)

        # KDA-v2: Offload curriculum, oracle rollout stats & scalar metric reductions onto stream_aux
        if aux_async_active:
            with torch.cuda.stream(self.stream_aux):
                self.stream_aux.wait_event(self.ev_vH_done)
                if self.sc_cost is not None:
                    self.sc_cost_mean_out.copy_(self._sc_cost_all[:h].mean() / self.task.max_reward)
                self.rew_mean_out.copy_(self.rew_pure_all[:h].mean() / self.task.max_reward)
                self.term_rate_out.copy_(self.term_all[:h].float().mean())
                _run_curr_and_oracle()
                self.ev_aux_done.record(self.stream_aux)
            if self.sc_cost is not None:
                main_stream.wait_event(self.ev_sc_done)

        # 3. Direct First-Order Analytic Max-Ent Policy Gradient (Horner-discounted, k = H-1 .. 0)
        gam = self.gamma
        self.fast_actor.pack.zero_grad()
        self.phys_w_sum.zero_()
        self.gq.zero_()
        self.gv.zero_()
        self.gpa_next.zero_()
        if self.gpa2_carry is not None:
            self.gpa2_carry.zero_()
        self.g_prop.copy_(dc_sum[:, :93]).mul_(gam)
        self.g_anc.copy_(dc_sum[:, 93:102]).mul_(gam)
        self.g_rerr.copy_(dc_sum[:, 102:106]).mul_(gam)
        if self.g_mberr is not None:
            self.g_mberr.copy_(dc_sum[:, 106 : 106 + BM_MBERR_DIM]).mul_(gam)
        if self.d_hist is not None:
            self.d_hist.zero_()

        h_off = self.obs_hist * self.hist_frame_dim
        gq_tot, gv_tot = sim._get_adj_tot_scratch(w, dev)
        has_sc = self.sc_cost is not None and self._sc_dq_all is not None

        for k in range(h - 1, -1, -1):
            if (not use_bwd_fuse) and k < h - 1:
                c2 = ((~self.done_all[k]).float() * gam).unsqueeze(-1)
                self.gq.mul_(c2)
                self.gv.mul_(c2)
                self.gpa_next.mul_(c2)
                if self.gpa2_carry is not None:
                    self.gpa2_carry.mul_(c2)
                self.g_prop.mul_(c2)
                self.g_anc.mul_(c2)
                self.g_rerr.mul_(c2)
                if self.g_mberr is not None:
                    self.g_mberr.mul_(c2)
                if self.d_hist is not None:
                    self.d_hist.mul_(c2.unsqueeze(-1))

            if dev.type == "cuda":
                _bwd_inject_gr_sc_kernel[(w,)](
                    self.bad_all[k].view(torch.uint8),
                    rscale_f,
                    self._sc_dq_all[k] if (has_sc and self._sc_dq_all is not None) else self._dummy_f32,
                    self.gr_k,
                    self.gq,
                    HAS_SC=1 if has_sc else 0,
                    num_warps=2,
                )
            else:
                torch.mul((~self.bad_all[k]).float(), rscale_f, out=self.gr_k)
                if has_sc and self._sc_dq_all is not None:
                    self.gq[:, 7:36].add_(self._sc_dq_all[k] * (-self.gr_k).unsqueeze(-1))

            if self.actor_fail_penalty > 0.0:
                ref_q_fail = (
                    self._bones_qpos[k, :w]
                    if (self.is_bones and self._bones_qpos is not None)
                    else self.ref_qpos_xyzw[self.frame_post[k].long()]
                )
                compute_actor_fail_penalty_grad(
                    self.q_post[k],
                    ref_q_fail,
                    P=self._actor_fail_P_t,
                    z0=0.25,
                    g0=0.80,
                    tau_z=self.actor_fail_tau_z,
                    tau_g=self.actor_fail_tau_g,
                    weight=self.gr_k,
                    gq_accum=self.gq,
                    quat_order="xyzw",
                )

            tape_k = sim._get_tape_buf(w, k, dev)
            gmb_ptr = _ptr(self.g_mberr) if (self.g_mberr is not None and k == h - 1) else ctypes.c_void_p(0)
            tcfg_bwd = (
                sim._make_task_cfg(prev2_action=self.pa2_buf[k], gprev2_action=self.gpa2_bm)
                if (self.pa2_buf is not None and self.gpa2_bm is not None)
                else tcfg
            )
            if self.is_bones:
                assert (
                    self._bones_qpos is not None
                    and self._bones_bpos is not None
                    and self._bones_bquat is not None
                    and self._bones_blin is not None
                    and self._bones_bang is not None
                    and self._bones_idx_cur is not None
                    and self._bones_idx_prev is not None
                )
                rq_p = _ptr(self._bones_qpos[k])
                rbp_p = _ptr(self._bones_bpos[k])
                rbq_p = _ptr(self._bones_bquat[k])
                rbl_p = _ptr(self._bones_blin[k])
                rba_p = _ptr(self._bones_bang[k])
                ic_p = _ptr(self._bones_idx_cur)
                ip_p = _ptr(self._bones_idx_prev)
            else:
                rq_p = _ptr(self.ref_qpos_xyzw)
                rbp_p = _ptr(self.ref_body_pos)
                rbq_p = _ptr(self.ref_body_quat)
                rbl_p = _ptr(self.ref_body_lin)
                rba_p = _ptr(self.ref_body_ang)
                ic_p = _ptr(self.frame_post[k])
                ip_p = _ptr(self.frame_buf[k])

            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                ctypes.byref(acfg), ctypes.byref(tcfg_bwd), with_tp,
                _ptr(tape_k), _ptr(self.q_post[k]), _ptr(self.v_post[k]),
                _ptr(self.ctrl_buf[k]), _ptr(self.a_nm_buf[k]), _ptr(self.pa_buf[k]),
                _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]),
                rq_p, rbp_p, rbq_p, rbl_p, rba_p,
                ic_p, ip_p, _ptr(self.fresh_buf[k]),
                _ptr(self.gq), _ptr(self.gv), _ptr(self.gr_k),
                _ptr(self.g_prop), _ptr(self.g_anc), _ptr(self.g_rerr), gmb_ptr,
                _ptr(gq_tot), _ptr(gv_tot), _ptr(self.gq_in), _ptr(self.gv_in),
                _ptr(self.gctrl), _ptr(self.ga_bm), _ptr(self.gpa_bm), int(sim.adj_wpb), st,
            )
            if rc != 0:
                raise RuntimeError(f"sapo step_kin_bm_indexed_v4_bwd failed ({rc})")

            if self.gpa2_carry is not None and k < h - 1:
                self.gpa_bm.add_(self.gpa2_carry)

            if (
                self.use_dr_delay
                and self._dr_delay_d is not None
                and self._gctrl_delay_carry is not None
                and self._gctrl_delay_out is not None
                and self._d_eff_buf is not None
                and self._zero_d_eff is not None
                and self._delay_first_buf is not None
            ):
                if k == h - 1:
                    self._gctrl_delay_carry.zero_()
                torch.where(self._delay_first_buf[k], self._zero_d_eff, self._dr_delay_d, out=self._d_eff_buf)
                if not self.dr_delay_discrete:
                    self._d_eff_buf.mul_(self._dr_delay_scale_t)
                torch.mul(self.gctrl, 1.0 - self._d_eff_buf, out=self._gctrl_delay_out)
                self._gctrl_delay_out.add_(self._gctrl_delay_carry)
                if k > 0:
                    torch.mul(
                        self.gctrl,
                        (float(gam) * (~self.done_all[k - 1]).float().unsqueeze(-1)) * self._d_eff_buf,
                        out=self._gctrl_delay_carry,
                    )
                self.gctrl.copy_(self._gctrl_delay_out)

            if use_bwd_fuse:
                bargs = _BwdCtrlRmsArgs(
                    num_worlds=w, residual_action=int(sim.residual_action),
                    has_gpa_next=int(k < h - 1), is_last_step=int(k == h - 1),
                    do_sob_out=0, do_phys_out=1, write_clip_stats=0,
                    action_range=float(self.action_range), kappa=float(self.kappa), gamma=float(gam),
                    a_nm=_ptr(self.a_nm_buf[k]), frame_post=ic_p,
                    ref_qpos_table=rq_p, gctrl=_ptr(self.gctrl),
                    ga_bm=_ptr(self.ga_bm),
                    gpa_next=_ptr(self.gpa_next) if (k < h - 1) else ctypes.c_void_p(0),
                    term_k=_ptr(self.term_all[k]), done_k=_ptr(self.done_all[k]),
                    trunc_k=_ptr(self.trunc_all[k]), bad_k=_ptr(self.bad_all[k]),
                    alpha_ptr=_ptr(alpha_f),
                    ok_phys=_ptr(self.ok_phys), ok_suffix=ctypes.c_void_p(0),
                    ga_out=_ptr(self.ga_k), ga_phys_out=_ptr(self.ga_phys_k),
                    sob_ga_out=ctypes.c_void_p(0), sob_valid_out=ctypes.c_void_p(0),
                    d_logp_out=_ptr(self.d_logp_k), phys_w_sum=_ptr(self.phys_w_sum),
                    clip_stats=ctypes.c_void_p(0),
                    row_sq=_ptr(self._v5_row_sq), row_fin_all=_ptr(self._v5_row_fin_all),
                    row_fin_phys=_ptr(self._v5_row_fin_phys), accum=_ptr(self._v5_accum),
                )
                rc = sim._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
                if rc != 0:
                    raise RuntimeError(f"sapo bwd_ctrl_rms_v5 failed ({rc})")

                if self.clean_n > 0:
                    self.d_logp_k[: self.clean_n].zero_()
                ga_actor_k = self.ga_phys_k
                if self._use_deferred_actor_dw:
                    self.fast_actor.sample_bwd(
                        ga_actor_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                        deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                        defer_dw=True, step_idx=k, dw_weight=(gam ** k), is_first_deferred=(k == h - 1),
                    )
                else:
                    self.fast_actor.pack.g_fp32.mul_(gam)
                    self.fast_actor.sample_bwd(
                        ga_actor_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                        deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                    )

                if k > 0:
                    rc = sim._lib.g1_launch_bwd_prop_cotangents_v5(
                        w, self.obs_hist, self.task.actor_obs_dim, int(self.deployable),
                        0, float(gam),
                        _ptr(self.done_all[k - 1]),
                        _ptr(self.gq_in), _ptr(self.gv_in), _ptr(self.gpa_bm), _ptr(self.d_aobs_k),
                        _ptr(self.gq), _ptr(self.gv), _ptr(self.gpa_next),
                        _ptr(self.d_hist) if self.d_hist is not None else ctypes.c_void_p(0),
                        _ptr(self.g_prop), _ptr(self.g_anc), _ptr(self.g_rerr),
                        ctypes.c_void_p(0),
                        st,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sapo bwd_prop_cotangents_v5 failed ({rc})")
                    if self.use_pi_body:
                        launch_pi_body_bwd(
                            sim,
                            self.aobs_all[k],
                            self.d_aobs_k,
                            self.g_prop,
                            prop_off=self._pi_prop_off,
                            pi_off=self._pi_body_off,
                            gamma=float(gam),
                            done_prev_u8=self.done_all[k - 1].view(torch.uint8),
                        )
                    if self.gpa2_bm is not None and self.gpa2_carry is not None:
                        cg_prev = ((~self.done_all[k - 1]).float() * gam).unsqueeze(-1)
                        torch.mul(self.gpa2_bm, cg_prev, out=self.gpa2_carry)
                continue

            rc = sim._lib.g1_launch_ctrl_of_indexed_vjp(
                w, int(sim.residual_action), _ptr(self.a_nm_buf[k]), ic_p,
                rq_p, _ptr(self.gctrl), _ptr(self.ga_ctrl), st,
            )
            if rc != 0:
                raise RuntimeError(f"sapo ctrl_of_indexed_vjp failed ({rc})")

            torch.add(self.ga_ctrl, self.ga_bm, out=self.ga_k)
            if k < h - 1:
                self.ga_k.add_(self.gpa_next)
            self.ga_k.mul_(self.action_range)

            bad_any = self.bad_all[k] | (sim.last_adj_failed[:w] != 0)
            if k == h - 1:
                self.ok_phys.copy_(~bad_any)
            else:
                self.ok_phys.copy_((~bad_any) & (~self.trunc_all[k]) & (self.term_all[k] | self.ok_phys))

            if self.kappa > 0.0:
                if self.sob_clip == "rms":
                    rms_clip_inplace(self.ga_k, kappa=self.kappa)
                else:
                    sim.median_clip_inplace(self.ga_k, kappa=self.kappa)

            fin_pk = self.ok_phys & torch.isfinite(self.ga_k).all(dim=-1)
            torch.where(fin_pk.unsqueeze(-1), self.ga_k, torch.zeros_like(self.ga_k), out=self.ga_phys_k)
            self.phys_w_sum.mul_(gam).add_(fin_pk.float().sum())
            torch.mul(fin_pk.float(), -alpha_f, out=self.d_logp_k)
            if self.clean_n > 0:
                self.d_logp_k[: self.clean_n].zero_()
            ga_actor_k = self.ga_phys_k
            if self._use_deferred_actor_dw:
                self.fast_actor.sample_bwd(
                    ga_actor_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                    deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                    defer_dw=True, step_idx=k, dw_weight=(gam ** k), is_first_deferred=(k == h - 1),
                )
            else:
                self.fast_actor.pack.g_fp32.mul_(gam)
                self.fast_actor.sample_bwd(
                    ga_actor_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                    deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None), use_snapshot=False,
                )

            if k > 0:
                self.gq.copy_(self.gq_in)
                self.gv.copy_(self.gv_in)
                self.gpa_next.copy_(self.gpa_bm)
                if self.gpa2_bm is not None and self.gpa2_carry is not None:
                    self.gpa2_carry.copy_(self.gpa2_bm)
                if self.d_hist is not None and self.d_hist_tmp is not None:
                    self.d_hist.add_(self.d_aobs_k[:, :h_off].view(w, self.obs_hist, self.hist_frame_dim))
                    self.g_prop.copy_(self.d_hist[:, -1, :BM_PROPRIO_DIM])
                    self.d_hist_tmp[:, 1:, :].copy_(self.d_hist[:, :-1, :])
                    self.d_hist_tmp[:, 0, :].zero_()
                    self.d_hist, self.d_hist_tmp = self.d_hist_tmp, self.d_hist
                else:
                    self.g_prop.copy_(self.d_aobs_k[:, :BM_PROPRIO_DIM])
                if self.deployable:
                    self.g_anc.zero_()
                    self.g_anc[:, 3:9].copy_(self.d_aobs_k[:, h_off : h_off + 6])
                    self.g_rerr.zero_()
                else:
                    self.g_anc.copy_(self.d_aobs_k[:, h_off : h_off + 9])
                    self.g_rerr.copy_(self.d_aobs_k[:, h_off + 9 : h_off + 13])
                if self.g_mberr is not None:
                    self.g_mberr.zero_()
                if self.use_pi_body:
                    launch_pi_body_bwd(
                        sim,
                        self.aobs_all[k],
                        self.d_aobs_k,
                        self.g_prop,
                        prop_off=self._pi_prop_off,
                        pi_off=self._pi_body_off,
                        gamma=1.0,
                        done_prev_u8=None,
                    )

        # K1.3: Batched H-step Actor dW GEMMs + zero-atomic LN/RMS/bias reductions
        if self._use_deferred_actor_dw:
            self.fast_actor.finalize_batched_dw(horizon=h, deterministic=False)

        # K3.4: Join concurrent stream_ema BEFORE actor Polyak EMA weight update (zero race)
        if ema_async_active:
            main_stream.wait_event(self.ev_ema_done)
        elif run_ema_stream and self.ema_stream is not None:
            self.ema_stream.step_graph_body(
                self.fast_actor,
                self.actor_obs_norm,
                use_ema=True,
                refresh_reset_pool=False,
            )

        # Negate (+J -> -J) & normalize by effective surviving env count
        w_norm_const = (1.0 - (gam ** h)) / max(1.0 - gam, 1e-8) if gam < 0.999999 else float(h)
        self.phys_valid_out.copy_(self.phys_w_sum / (w_norm_const * float(w)))
        eff_w = (self.phys_w_sum / w_norm_const).clamp_min(1.0)
        self.fast_actor.pack.g_fp32.mul_(-1.0 / eff_w)
        gn_raw = torch.linalg.norm(self.fast_actor.pack.g_fp32)
        self.phys_gnorm_out.copy_(gn_raw)

        if self.use_dr_kp or self.use_dr_kd or self.use_dr_mass or self.use_dr_delay:
            torch.any(self.done_all[:h], dim=0, out=self._dr_need_resample)
        if apply_actor_step:
            bad_a = (~torch.isfinite(gn_raw)) | (self.phys_w_sum < 0.5)
            if self.actor_grad_clip > 0.0:
                clip_s = torch.clamp(self.actor_grad_clip / (gn_raw + 1e-8), max=1.0)
                self.fast_actor.pack.g_fp32.mul_(torch.where(bad_a, torch.zeros_like(clip_s), clip_s))
            self.found_inf_a[0].copy_(bad_a.float())
            self.fast_actor.pack.step(found_inf=self.found_inf_a, do_renorm=True, do_polyak=True)

            # Auto-tune entropy temperature alpha
            if self.clean_n > 0 and self.clean_n < w:
                self.ent_mean_out[0].copy_(-self.logp_all[:h, self.clean_n :].mean())
            else:
                self.ent_mean_out[0].copy_(-self.logp_all[:h].mean())
            _temp_decay = int(getattr(self.args, "temp_lr_decay_iters", 0) or 0) or int(self.args.lr_decay_iters)
            _temp_adam_step_kernel[(1,)](
                self.log_temp_t, self.alpha_t, self.ent_mean_out,
                self.temp_m_t, self.temp_v_t, self.temp_step_t,
                self.target_entropy,
                self.args.lr_actor, self.args.lr_actor, self.args.lr_actor_end,
                self.args.lr_warmup_iters, max(_temp_decay, 1),
                num_warps=1,
            )

        # 4. Exact Soft-TD(lambda) State-Value Targets & V(s) Updates
        if apply_critic_step:
            if overlap_critic:
                main_stream.wait_event(self.ev_crit_done)

            lam = self.td_lambda
            use_fused_vmid_pair = bool(
                (dev.type == "cuda")
                and (not (self.clip_end_pre and self.cend_all is not None))
                and (h > 1)
                and ((_vmid_split > 0 and self.v_mid_pair_buf is not None) or (self.v_ws_mid is not None))
            )
            if use_fused_vmid_pair:
                if _vmid_split > 0:
                    assert self.v_ws_mid_a is not None and self.v_ws_mid_b is not None and self.v_mid_pair_buf is not None
                    if not v_mid_overlapped:
                        n_a = (_vmid_split - 1) * w
                        n_b = (h - _vmid_split) * w
                        self.fast_v.forward_values(
                            self.cobs_all[1:_vmid_split].reshape(n_a, -1),
                            None, self.v_ws_mid_a, use_target=True, use_snapshot=overlap_critic,
                        )
                        self.v_mid_pair_buf[:, :n_a].copy_(self.v_ws_mid_a.v_out)
                        self.fast_v.forward_values(
                            self.cobs_all[_vmid_split:h].reshape(n_b, -1),
                            None, self.v_ws_mid_b, use_target=True, use_snapshot=overlap_critic,
                        )
                        self.v_mid_pair_buf[:, n_a:].copy_(self.v_ws_mid_b.v_out)
                    vmid_pair_t = self.v_mid_pair_buf
                else:
                    assert self.v_ws_mid is not None
                    if not v_mid_overlapped:
                        cobs_mid = self.cobs_all[1:h].reshape((h - 1) * w, -1)
                        self.fast_v.forward_values(
                            cobs_mid, None, self.v_ws_mid, use_target=True, use_snapshot=overlap_critic
                        )
                    vmid_pair_t = self.v_ws_mid.v_out
                fused_td_lambda_scan(
                    self.rew_all[:h],
                    self.term_all[:h].view(torch.uint8),
                    self.done_all[:h].view(torch.uint8),
                    self.trunc_all[:h].view(torch.uint8),
                    self.bad_all[:h].view(torch.uint8),
                    self.v_next_all[:h],
                    self.v_targ_all[:h],
                    self.v_valid_all[:h],
                    rscale=rscale_f,
                    alpha=self.alpha_t,
                    logp_all=self.logp_all[:h],
                    cend_all=None,
                    v_mid_pair=vmid_pair_t,
                    v_H_min=v_H_min,
                    gamma=float(gam),
                    td_lambda=float(lam),
                    v_bound=self.v_bound,
                    write_v_next=True,
                )
            else:
                self.v_next_all[h - 1].copy_(v_H_min)
                if self.clip_end_pre and self.cend_all is not None:
                    assert self.v_ws_pre is not None
                    if v_mid_overlapped:
                        v_pre_pair = self.v_ws_pre.v_out
                    else:
                        cobs_pre = self.cobs_all[:h].reshape(h * w, -1)
                        v_pre_pair = self.fast_v.forward_values(
                            cobs_pre, None, self.v_ws_pre, use_target=True, use_snapshot=overlap_critic
                        )
                    v_pre_min = torch.minimum(v_pre_pair[0], v_pre_pair[1]).view(h, w)
                    if self.v_bound is not None:
                        v_pre_min = v_pre_min.clamp(-self.v_bound, self.v_bound)
                    if h > 1:
                        self.v_next_all[: h - 1].copy_(v_pre_min[1:h])
                    self.v_next_all[:h].copy_(torch.where(self.cend_all[:h], v_pre_min, self.v_next_all[:h]))
                elif h > 1 and (not v_mid_overlapped):
                    if _vmid_split > 0:
                        assert self.v_ws_mid_a is not None and self.v_ws_mid_b is not None and self.v_mid_pair_buf is not None
                        n_a = (_vmid_split - 1) * w
                        n_b = (h - _vmid_split) * w
                        self.fast_v.forward_values(
                            self.cobs_all[1:_vmid_split].reshape(n_a, -1),
                            None, self.v_ws_mid_a, use_target=True, use_snapshot=overlap_critic,
                        )
                        self.v_mid_pair_buf[:, :n_a].copy_(self.v_ws_mid_a.v_out)
                        self.fast_v.forward_values(
                            self.cobs_all[_vmid_split:h].reshape(n_b, -1),
                            None, self.v_ws_mid_b, use_target=True, use_snapshot=overlap_critic,
                        )
                        self.v_mid_pair_buf[:, n_a:].copy_(self.v_ws_mid_b.v_out)
                        v_mid_pair = self.v_mid_pair_buf
                    else:
                        assert self.v_ws_mid is not None
                        cobs_mid = self.cobs_all[1:h].reshape((h - 1) * w, -1)
                        v_mid_pair = self.fast_v.forward_values(
                            cobs_mid, None, self.v_ws_mid, use_target=True, use_snapshot=overlap_critic
                        )
                    v_mid_min = torch.minimum(v_mid_pair[0], v_mid_pair[1]).view(h - 1, w)
                    if self.v_bound is not None:
                        v_mid_min = v_mid_min.clamp(-self.v_bound, self.v_bound)
                    self.v_next_all[: h - 1].copy_(v_mid_min)

                if dev.type == "cuda":
                    fused_td_lambda_scan(
                        self.rew_all[:h],
                        self.term_all[:h].view(torch.uint8),
                        self.done_all[:h].view(torch.uint8),
                        self.trunc_all[:h].view(torch.uint8),
                        self.bad_all[:h].view(torch.uint8),
                        self.v_next_all[:h],
                        self.v_targ_all[:h],
                        self.v_valid_all[:h],
                        rscale=rscale_f,
                        alpha=self.alpha_t,
                        logp_all=self.logp_all[:h],
                        cend_all=(self.cend_all[:h].view(torch.uint8) if (self.clip_end_pre and self.cend_all is not None) else None),
                        v_mid_pair=None,
                        v_H_min=None,
                        gamma=float(gam),
                        td_lambda=float(lam),
                        v_bound=self.v_bound,
                        write_v_next=False,
                    )
                else:
                    g_next = self.v_next_all[h - 1]
                    td_ok = torch.ones((w,), dtype=torch.bool, device=dev)
                    for k in range(h - 1, -1, -1):
                        r_soft = self.rew_all[k] * rscale_f - alpha_f * self.logp_all[k]
                        not_term = (~self.term_all[k]).float()
                        not_done = (~self.done_all[k]).float()
                        if k == h - 1:
                            g_k = r_soft + gam * not_term * self.v_next_all[k]
                            ok_k = ~self.bad_all[k]
                        elif self.clip_end_pre and self.cend_all is not None:
                            cont_boot = (1.0 - lam) * self.v_next_all[k] + lam * g_next
                            boot_term = torch.where(self.done_all[k], self.v_next_all[k], cont_boot)
                            g_k = r_soft + gam * not_term * boot_term
                            ok_k = (~self.bad_all[k]) & (self.term_all[k] | self.cend_all[k] | ((~self.trunc_all[k]) & td_ok))
                        else:
                            g_k = r_soft + gam * not_term * not_done * ((1.0 - lam) * self.v_next_all[k] + lam * g_next)
                            ok_k = (~self.bad_all[k]) & (~self.trunc_all[k]) & (self.term_all[k] | td_ok)
                        if self.v_bound is not None:
                            g_k = g_k.clamp(-self.v_bound, self.v_bound)
                        self.v_targ_all[k].copy_(g_k)
                        self.v_valid_all[k].copy_(ok_k.float())
                        g_next = g_k
                        td_ok = ok_k

            if not overlap_critic:
                if self.v_ring_cobs is not None:
                    self._push_v_ring()
                    self._run_v_updates_from_ring()
                else:
                    hw = h * w
                    self._run_v_updates_from_ring(
                        src_cobs=self.cobs_all[:h].reshape(hw, -1),
                        src_targ=self.v_targ_all[:h].reshape(hw),
                        src_val=self.v_valid_all[:h].reshape(hw),
                        cur_n=hw,
                    )

        if aux_async_active:
            main_stream.wait_event(self.ev_aux_done)

    def _capture_all_graphs(self, use_ov: bool, *, warmup_iters: int = 2) -> None:
        """Capture main (+ shared-pool EMAStream) CUDA graphs cleanly without perturbing ema_stream state."""
        dev = self.device
        has_ema = self.ema_stream is not None
        ema_snap = self.ema_stream.snapshot_state() if (has_ema and self.ema_stream is not None) else None

        s_wu = torch.cuda.Stream(device=dev)
        s_wu.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_wu):
            for _ in range(warmup_iters):
                self.rollout_and_bwd(overlap_critic=use_ov, run_ema_stream=False)
            if has_ema:
                self.rollout_and_bwd(overlap_critic=use_ov, run_ema_stream=True)
            if self.critic_every > 1:
                self.rollout_and_bwd(apply_critic_step=False, overlap_critic=False, run_ema_stream=False)
                if has_ema:
                    self.rollout_and_bwd(apply_critic_step=False, overlap_critic=False, run_ema_stream=True)
        torch.cuda.current_stream(dev).wait_stream(s_wu)
        torch.cuda.synchronize(dev)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._cap_stream):
            self.rollout_and_bwd(overlap_critic=use_ov, run_ema_stream=False)
        shared_pool = self._graph.pool()
        if has_ema:
            self._graph_with_ema = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_with_ema, pool=shared_pool, stream=self._cap_stream):
                self.rollout_and_bwd(overlap_critic=use_ov, run_ema_stream=True)
        else:
            self._graph_with_ema = None

        if self.critic_every > 1:
            self._graph_no_critic = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_no_critic, pool=shared_pool, stream=self._cap_stream):
                self.rollout_and_bwd(apply_critic_step=False, overlap_critic=False, run_ema_stream=False)
            if has_ema:
                self._graph_no_critic_with_ema = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph_no_critic_with_ema, pool=shared_pool, stream=self._cap_stream):
                    self.rollout_and_bwd(apply_critic_step=False, overlap_critic=False, run_ema_stream=True)
            else:
                self._graph_no_critic_with_ema = None
        else:
            self._graph_no_critic = None
            self._graph_no_critic_with_ema = None

        torch.cuda.synchronize(dev)
        if ema_snap is not None and self.ema_stream is not None:
            self.ema_stream.restore_state(ema_snap)

    def warmup_and_capture(self) -> float:
        t0 = time.perf_counter()
        use_ov = (self.args.mode == "graph_overlap") and (self.critic_every == 1)
        for _ in range(2):
            self.rollout_and_bwd(update_norms=True, apply_actor_step=False, apply_critic_step=True, overlap_critic=False)
            self.env_steps += self.w * self.h
        torch.cuda.synchronize()
        if self.args.mode == "eager":
            return time.perf_counter() - t0
        self._capture_all_graphs(use_ov, warmup_iters=1)
        return time.perf_counter() - t0

    def switch_stage2_physics(
        self,
        dt: float,
        substeps: int,
        max_iters: int,
        new_horizon: int = 0,
        new_v_updates: int = 0,
    ) -> float:
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        self._graph = None
        self._graph_no_critic = None
        self._graph_with_ema = None
        self._graph_no_critic_with_ema = None
        old_h = self.h
        if new_v_updates > 0 and new_v_updates != self.v_updates:
            assert new_v_updates <= self.v_updates_max, f"new_v_updates={new_v_updates} > v_updates_max={self.v_updates_max}"
            self.v_updates = int(new_v_updates)
        if new_horizon > 0 and new_horizon != old_h:
            new_h = int(new_horizon)
            assert new_h <= self.h_max, f"stage2_horizon={new_h} > h_max={self.h_max}"
            self.q_buf[new_h].copy_(self.q_buf[old_h])
            self.v_buf[new_h].copy_(self.v_buf[old_h])
            self.ws_buf[new_h].copy_(self.ws_buf[old_h])
            self.pa_buf[new_h].copy_(self.pa_buf[old_h])
            if self.pa2_buf is not None:
                self.pa2_buf[new_h].copy_(self.pa2_buf[old_h])
            self.frame_buf[new_h].copy_(self.frame_buf[old_h])
            self.ep_buf[new_h].copy_(self.ep_buf[old_h])
            self.fresh_buf[new_h].copy_(self.fresh_buf[old_h])
            if self._delay_first_buf is not None:
                self._delay_first_buf[new_h].copy_(self._delay_first_buf[old_h])
            self.fric_buf[new_h].copy_(self.fric_buf[old_h])
            self.enc_buf[new_h].copy_(self.enc_buf[old_h])
            self.com_buf[new_h].copy_(self.com_buf[old_h])
            self.hist_buf[new_h].copy_(self.hist_buf[old_h])
            self.aobs_all[new_h].copy_(self.aobs_all[old_h])
            self.cobs_all[new_h].copy_(self.cobs_all[old_h])
            self.h = new_h
            self.norm_stride = max(self.h // 4, 1)
            self._init_vmid_workspaces(self.h)
            if self.v_ring_cobs is not None:
                self._init_v_ring(self.h)

        phys_changed = (
            abs(float(dt) - float(self._task_kw_base["dt"])) > 1e-9
            or int(substeps) != int(self._task_kw_base["substeps"])
            or int(max_iters) != int(self._task_kw_base["max_iterations"])
        )
        if phys_changed:
            kw = dict(self._task_kw_base)
            kw["dt"] = float(dt)
            kw["substeps"] = int(substeps)
            kw["max_iterations"] = int(max_iters)
            self._task_kw_base = dict(kw)
            self.sim = G1TaskEngine(self.w, max_horizon=self.h, **kw)
            self.sim.warmup()
            if self._dr_kp_buf is not None:
                self.sim.set_kp_scale(self._dr_kp_buf)
            if self._dr_kd_buf is not None:
                self.sim.set_kd_scale(self._dr_kd_buf)
            if self._dr_mass_buf is not None:
                self.sim.set_torso_mass_add(self._dr_mass_buf)
            if self.is_bones and self.bones_lib is not None:
                self.bones_lib.bind_engine(self.sim)
            for k in range(self.h):
                self.sim._get_tape_buf(self.w, k, self.device)
            self.sim._get_adj_tot_scratch(self.w, self.device)
            if self.ema_stream is not None:
                self.ema_stream.switch_physics(dt, substeps, max_iters)
        use_ov = (self.args.mode == "graph_overlap") and (self.critic_every == 1)
        if new_horizon > 0 and new_horizon != old_h:
            self.rollout_and_bwd(update_norms=True, apply_actor_step=True, apply_critic_step=True, overlap_critic=False)
            self.env_steps += self.w * self.h
            torch.cuda.synchronize()
        if self.args.mode != "eager":
            self._capture_all_graphs(use_ov, warmup_iters=1)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def step_iter(self, it_num: int | None = None) -> None:
        ema_active = bool(self.ema_stream is not None and self.ema_stream.active)
        if ema_active and self.ema_stream is not None:
            if (self._ema_ref_cnt % 4) == 0:
                self.ema_stream._refresh_reset_pool()
            self._ema_ref_cnt += 1
        do_crit = (
            True
            if (self.critic_every <= 1 or it_num is None)
            else (((int(it_num) - 1) % self.critic_every) == 0)
        )
        if self.args.mode == "eager":
            self.rollout_and_bwd(apply_critic_step=do_crit, run_ema_stream=ema_active)
        elif do_crit:
            if ema_active and self._graph_with_ema is not None:
                self._graph_with_ema.replay()
            else:
                if ema_active and self.ema_stream is not None:
                    self.ema_stream.step(self.fast_actor, self.actor_obs_norm, use_ema=True)
                assert self._graph is not None
                self._graph.replay()
        else:
            if ema_active and self._graph_no_critic_with_ema is not None:
                self._graph_no_critic_with_ema.replay()
            else:
                if ema_active and self.ema_stream is not None:
                    self.ema_stream.step(self.fast_actor, self.actor_obs_norm, use_ema=True)
                assert self._graph_no_critic is not None
                self._graph_no_critic.replay()
        self.env_steps += self.w * self.h
        self.actor_updates += 1
        if do_crit:
            self.critic_updates += self.v_updates

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        it_num: int,
        train_wall_s: float,
        compile_s: float,
        compact: bool = False,
        process_start_epoch: float | None = None,
    ) -> tuple[Path, float]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        peak_vram_gb = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
        actor_arch = self.actor_mod.arch_config()
        cfg_meta: dict[str, Any] = {
            "algo": "symsapo",
            "norm_type": "ln",
            "actor_act": "silu",
            "critic_act": "silu",
            "critic_arch": "simba",
            "actor_num_blocks": int(actor_arch["actor_num_blocks"]),
            "critic_num_blocks": int(self.args.critic_blocks),
            "actor_hidden": int(actor_arch["actor_hidden"]),
            "critic_hidden": int(self.args.critic_hidden),
            "actor_hidden_dims": actor_arch["actor_hidden_dims"],
            "goal_dim": int(actor_arch["goal_dim"]),
            "goal_enc_dim": int(actor_arch["goal_enc_dim"]),
            "goal_enc_hidden": actor_arch["goal_enc_hidden"],
            "actor_mean_scale": float(self.args.actor_mean_scale),
            "log_std_min": float(self.args.log_std_min),
            "log_std_max": float(self.args.log_std_max),
            "action_head_beta": float(actor_arch["action_head_beta"]),
            "critic_dist": str(self.critic_dist),
            "goal_offsets": list(self.goal_offsets) if self.goal_offsets is not None else None,
            "root_anchor_mode": str(self.root_anchor_mode),
            "bare_sim": bool(self.bare_sim),
            "use_pi_body": bool(self.use_pi_body),
            "pi_body_dim": int(self.pi_body_dim),
            "actor_arch": actor_arch,
        }
        payload: dict[str, Any] = {
            "iter": int(it_num),
            "updates": int(self.critic_updates),
            "actor_updates": int(self.actor_updates),
            "env_steps": int(self.env_steps),
            "wall_s": float(train_wall_s),
            "train_wall_s": float(train_wall_s),
            "compile_s": float(compile_s),
            "process_to_ckpt_est_s": round(time.time() - process_start_epoch, 3) if process_start_epoch is not None else None,
            "peak_vram_gb": float(peak_vram_gb),
            "actor_arch": actor_arch,
            "cfg": cfg_meta,
            "args": vars(self.args),
            "actor": self.actor_mod.state_dict(),
            "eval_actor": self.eval_actor_mod.state_dict() if self.eval_actor_mod is not None else None,
            "actor_obs_norm": self.actor_obs_norm.state_dict() if self.actor_obs_norm is not None else None,
            "log_temp": float(self.log_temp_t.item()),
        }
        critic_bytes = sum(par.numel() * par.element_size() for par in self.v_mod.parameters())
        save_critic = (not compact) or (
            bool(self.save_critic_in_wall_ckpt)
            if self.save_critic_in_wall_ckpt is not None
            else (critic_bytes < 15 * 1024 * 1024)
        )
        if save_critic:
            payload["critic"] = self.v_mod.state_dict()
            payload["critic_obs_norm"] = self.critic_obs_norm.state_dict() if self.critic_obs_norm is not None else None
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(p)
        try:
            dir_fd = os.open(str(p.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
        done_epoch = time.time()
        return p, done_epoch

    def update_s2r_dr_scales(self, current_iter: int) -> tuple[float, float]:
        d_sc = 0.0
        if self.use_dr_delay:
            if current_iter >= self.dr_delay_start_iter:
                if self.dr_delay_ramp_iters <= 0:
                    d_sc = 1.0
                else:
                    d_sc = min(1.0, max(0.0, float(current_iter - self.dr_delay_start_iter) / float(self.dr_delay_ramp_iters)))
            self._dr_delay_scale_t.fill_(d_sc)
        mp_sc = 0.0
        if self.use_dr_mid_push:
            if current_iter >= self.dr_mid_push_start_iter:
                if self.dr_mid_push_ramp_iters <= 0:
                    mp_sc = 1.0
                else:
                    mp_sc = min(1.0, max(0.0, float(current_iter - self.dr_mid_push_start_iter) / float(self.dr_mid_push_ramp_iters)))
            self._mid_push_scale_t.fill_(mp_sc)
        return d_sc, mp_sc

    def update_reset_push_scale(self, current_iter: int, act_iter: int) -> float:
        """Update GPU `_reset_push_scale_t` in-place (zero CUDA-graph recapture)."""
        if self.reset_push_ramp_iters <= 0:
            scale = 1.0
        else:
            prog = min(max(float(int(current_iter) - int(act_iter)) / float(self.reset_push_ramp_iters), 0.0), 1.0)
            scale = self.reset_push_init_scale + (1.0 - self.reset_push_init_scale) * prog
        self._reset_push_scale_t.fill_(float(scale))
        return float(scale)

    def read_metrics(self) -> dict[str, float | int]:
        torch.cuda.synchronize()
        return {
            "rew_mean": float(self.rew_mean_out.item()),
            "term_rate": float(self.term_rate_out.item()),
            "v_loss": float(self.v_loss_out[0].item()),
            "v_mean": float(self.v_mean_out[0].item()),
            "entropy": float(self.ent_mean_out[0].item()),
            "alpha": float(self.alpha_t[0].item()),
            "phys_gnorm": float(self.phys_gnorm_out.item()),
            "phys_valid_frac": float(self.phys_valid_out.item()),
            "sc_cost": float(self.sc_cost_mean_out.item()) if self.sc_cost is not None else 0.0,
            "critic_updates_done": int(self.fast_v.pack.step_t[0].item()),
            "lr_actor": float(self.fast_actor.pack.current_lr()),
            "lr_critic": float(self.fast_v.pack.current_lr()),
            "horizon": int(self.h),
            "v_updates": int(self.v_updates),
        }


def resolve_tier1_tables_path(
    explicit_arg: str | Path | None,
    source_dir: str | Path | None,
    *,
    shares_active: bool,
) -> str | None:
    """Resolve Tier-1 tables path with strict explicit-path precedence and fail-fast checks.

    1. If `explicit_arg` is provided, ALWAYS use it (NEVER overwrite with a cached copy in `source_dir`),
       and fail fast with FileNotFoundError if it does not exist.
    2. Only if `explicit_arg` is omitted AND `shares_active` is True, auto-resolve `source_dir/tier1_tables.pt`
       when present; otherwise fail fast with ValueError when `shares_active` is True.
    """
    if explicit_arg is not None and str(explicit_arg).strip():
        p = Path(str(explicit_arg))
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --tier1-tables not found: {p}")
        return str(p)
    if shares_active:
        if source_dir is not None:
            local_t1 = Path(source_dir) / "tier1_tables.pt"
            if local_t1.is_file():
                return str(local_t1)
        raise ValueError(
            "Tier-1 moments/postures shares are > 0, but --tier1-tables was not provided "
            "and no cached tier1_tables.pt exists in --bones-mmap-dir! "
            "Pass --tier1-tables <path> or zero out --tier1-*-share for a no-Tier-1 ablation."
        )
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MimicDuo-Pelvis Differentiable First-Order Max-Ent Actor-Critic on G1CUDA")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-ckpt", type=str, default="", help="Warm-start actor/eval_actor/critic/obs_norms/log_temp from checkpoint")
    ap.add_argument("--mode", default="graph_overlap", choices=["eager", "graph", "graph_overlap"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--clips", nargs="+", default=["all"])

    # Physics & Task
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument("--g1-model", default=str(DEFAULT_BAKED_NABLA))
    ap.add_argument("--nablamimic-dir", default=str(DEFAULT_NABLA_DIR))
    ap.add_argument("--bones-pt", default=None, help="Path to compact fp16 BONES-SEED .pt library")
    ap.add_argument("--bones-mmap-dir", default=None, help="v3.1 zero-copy raw mmap directory (`ref.bin` + `meta.pt` + optional `curr_cache_seed*.pt`)")
    ap.add_argument("--curriculum-cache", default="", help="v3.1 optional precomputed cluster+mirror cache .pt path")
    ap.add_argument("--goal-steps", type=int, default=8)
    ap.add_argument("--goal-offsets", type=str, default="0,1,2,3,8,16,28,44", help="Comma-separated sparse future goal offsets")
    ap.add_argument("--action-range", type=float, default=2.0)
    ap.add_argument("--actor-mean-scale", type=float, default=0.25)
    ap.add_argument("--log-std-min", type=float, default=-5.0)
    ap.add_argument("--log-std-max", type=float, default=0.5)
    ap.add_argument("--std-bias-init", type=float, default=0.0)
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=True)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--term-penalty", type=float, nargs=3, default=[2.0, 0.08, 0.10])
    ap.add_argument("--no-term-penalty", action="store_true")
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--short-long-ep", dest="short_long_ep", action="store_true", default=True)
    ap.add_argument("--no-short-long-ep", dest="short_long_ep", action="store_false")
    ap.add_argument("--reset-sampling", default="failure_curriculum", choices=["uniform", "adaptive", "deficit", "failure_curriculum"])
    ap.add_argument("--def-share", type=float, default=0.75)
    ap.add_argument("--fail-reset", type=float, default=0.25)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--no-obs-noise", action="store_true")
    ap.add_argument("--no-reset-noise", action="store_true")
    ap.add_argument("--train-floor-friction", type=float, default=0.3)

    # Action Smoothness & Startup Alignment
    ap.add_argument("--w-action-rate", type=float, default=-0.1)
    ap.add_argument("--w-action-acc", type=float, default=0.0)
    ap.add_argument("--sharp-body-frac", type=float, default=0.0, help="FlashMimic dual-scale sharp body reward fraction in [0,1]")
    ap.add_argument("--dr-mu-lo", type=float, default=0.3)
    ap.add_argument("--dr-mu-hi", type=float, default=1.2)
    ap.add_argument("--dr-kp-lo", type=float, default=1.0)
    ap.add_argument("--dr-kp-hi", type=float, default=1.0)
    ap.add_argument("--dr-kd-lo", type=float, default=1.0)
    ap.add_argument("--dr-kd-hi", type=float, default=1.0)
    ap.add_argument("--dr-mass-lo", type=float, default=0.0)
    ap.add_argument("--dr-mass-hi", type=float, default=0.0)
    ap.add_argument("--dr-delay-prob", type=float, default=0.0)
    ap.add_argument("--dr-delay-max", type=float, default=0.0)
    ap.add_argument("--dr-delay-start-iter", type=int, default=0)
    ap.add_argument("--dr-delay-ramp-iters", type=int, default=0)
    ap.add_argument("--dr-delay-discrete", action="store_true", default=False, help="Pure discrete {0,1}-step transport delay (all-pass, zero LPF Nyquist blind spot)")
    ap.add_argument("--dr-mid-push-prob", type=float, default=0.0)
    ap.add_argument("--dr-mid-push-xy", type=float, default=0.0)
    ap.add_argument("--dr-mid-push-ang", type=float, default=0.0)
    ap.add_argument("--dr-mid-push-start-iter", type=int, default=0)
    ap.add_argument("--dr-mid-push-ramp-iters", type=int, default=0)
    ap.add_argument("--fresh-mode", default="at_start_unaliased", choices=["off", "at_start", "at_start_unaliased", "non_carried"])
    ap.add_argument("--frame0-align-frac", type=float, default=0.35)
    ap.add_argument("--mid-pa-jitter", type=float, default=0.35)
    ap.add_argument("--mid-hist-from-ref", dest="mid_hist_from_ref", action="store_true", default=True)
    ap.add_argument("--no-mid-hist-from-ref", dest="mid_hist_from_ref", action="store_false")
    ap.add_argument("--action-head-beta", type=float, default=1.0)
    ap.add_argument("--action-prior-rho", type=float, default=0.0)
    ap.add_argument("--clean-env-share", type=float, default=0.0)

    # Native CUDA Capsule Self-Collision Clearance
    ap.add_argument("--sc-leg-weight", type=float, default=0.65)
    ap.add_argument("--sc-leg-margin", type=float, default=0.036)
    ap.add_argument("--sc-body-weight", type=float, default=0.085)
    ap.add_argument("--sc-body-margin", type=float, default=0.008)
    ap.add_argument("--sc-body-floor", type=float, default=0.0015)
    ap.add_argument("--sc-quad", action="store_true", default=False)
    ap.add_argument("--sc-project-soft-limits", dest="sc_project_soft_limits", action="store_true", default=True)
    ap.add_argument("--no-sc-project-soft-limits", dest="sc_project_soft_limits", action="store_false")
    ap.add_argument("--sc-soft-limit-ratio", type=float, default=0.90)
    ap.add_argument("--sc-bin", type=str, default=str(DEFAULT_SC_BIN))
    ap.add_argument("--sc-pinit-gap", type=float, default=0.0)

    # Full-129k Incremental Exam & 2-Stage Failure Curriculum
    ap.add_argument("--exam-every-s", type=float, default=180.0)
    ap.add_argument("--exam-start-s", type=float, default=150.0)
    ap.add_argument("--exam-risk-thresh", type=float, default=0.60)
    ap.add_argument("--exam-fall-boost", type=float, default=0.0)
    ap.add_argument("--exam-width", type=int, default=16384)
    ap.add_argument("--exam-segment", type=int, default=1000)
    ap.add_argument("--exam-runup", type=int, default=50)
    ap.add_argument("--exam-incremental", dest="exam_incremental", action="store_true", default=True)
    ap.add_argument("--no-exam-incremental", dest="exam_incremental", action="store_false")
    ap.add_argument("--exam-near-thresh", type=float, default=0.35)
    ap.add_argument("--exam-rot-period", type=int, default=8)
    ap.add_argument("--exam-first-frac", type=float, default=1.0, help="v3.1 stratified first-exam clip fraction (e.g. 0.25 covers 100%% of clips within 3 incremental rounds)")
    ap.add_argument("--no-exam-reexam-mirror", dest="exam_reexam_mirror", action="store_false", default=True, help="Disable mirror-twin inclusion when re-examining borderline/failing clips")
    ap.add_argument("--exam-legacy-idx-shard", action="store_true", default=False, help="Legacy (clip_id // 2) %% k sharding matching commit 6290208 bit-for-bit")
    ap.add_argument("--exam-track-ori-bad", action="store_true", default=False, help="Opt-in SO(3) root orientation exceedance (>57 deg) tracking in exam as independent review signal")
    ap.add_argument("--exam-ori-bad-thresh", type=int, default=10, help="Max allowed SO(3) root orientation exceedance steps (>57 deg) before flagging clip")
    ap.add_argument("--exam-fp8", action="store_true", default=False, help="v3.1 hybrid Rowwise Sym-FP8 Exam Actor inference on large buckets (M >= 8192)")
    ap.add_argument("--actor-rollout-fp8", action="store_true", default=False, help="v3.1 KDA-v4 opt-in Rowwise Sym-FP8 Actor Rollout+Exam forward (BF16 BPTT backward)")
    ap.add_argument("--frontier-share", type=float, default=0.25)
    ap.add_argument("--frontier-share-end", type=float, default=0.50)
    ap.add_argument("--frontier-win-frames", type=int, default=50)
    ap.add_argument("--hard-floor-q", type=float, default=0.001)
    ap.add_argument("--review-share", type=float, default=0.15)
    ap.add_argument("--reverse-share", type=float, default=0.05)
    ap.add_argument("--review-start-iters", type=int, default=40)
    ap.add_argument("--review-capacity", type=int, default=1024)
    ap.add_argument("--review-levels", type=int, default=2)
    ap.add_argument("--review-recent", type=int, default=3)
    ap.add_argument("--reverse-max-lead", type=int, default=8)
    ap.add_argument("--reverse-top-k", type=int, default=512)
    ap.add_argument("--use-carried-states", dest="use_carried_states", action="store_true", default=True)
    ap.add_argument("--no-carried-states", dest="use_carried_states", action="store_false")
    ap.add_argument("--review-share-end", type=float, default=0.45)
    ap.add_argument("--reverse-share-end", type=float, default=0.20)
    ap.add_argument("--stage2-start-frac", type=float, default=0.55)
    ap.add_argument("--stage2-ramp-frac", type=float, default=0.20)
    ap.add_argument("--exam-every-s-stage2", type=float, default=60.0)
    ap.add_argument("--real-falls-only", action="store_true", default=False)
    ap.add_argument("--stage2-real-falls-only", dest="stage2_real_falls_only", action="store_true", default=True)
    ap.add_argument("--no-stage2-real-falls-only", dest="stage2_real_falls_only", action="store_false")
    ap.add_argument("--real-fall-top-k", type=int, default=0)
    ap.add_argument("--real-fall-fallback-top-k", type=int, default=64, help="Worst-margin fallback clip top-K when real_falls==0 in Stage-2 real_falls_only mode (default 64)")

    # OracleBranch & RealPhysicsEMAStream & Late Survival Barrier
    ap.add_argument("--oracle-branch-frac", type=float, default=0.35)
    ap.add_argument("--oracle-hard-frac", type=float, default=0.50)
    ap.add_argument("--oracle-hard-frac-end", type=float, default=0.85)
    ap.add_argument("--oracle-clean-phys", action="store_true", default=False)
    ap.add_argument("--ema-stream-frac", type=float, default=0.25)
    ap.add_argument("--ema-stream-width", type=int, default=2048)
    ap.add_argument("--ema-stream-steps", type=int, default=2)
    ap.add_argument("--ema-stream-start-frac", type=float, default=0.35)
    ap.add_argument("--ema-stream-start-iter", type=int, default=-1)
    ap.add_argument("--ema-stream-burn-in", type=int, default=150)
    ap.add_argument("--ema-stream-priority-mix", type=float, default=0.0)
    ap.add_argument("--actor-fail-penalty", type=float, default=0.75)
    ap.add_argument("--actor-fail-start-frac", type=float, default=0.50)
    ap.add_argument("--actor-fail-start-iter", type=int, default=-1)
    ap.add_argument("--actor-fail-tau-z", type=float, default=0.015)
    ap.add_argument("--actor-fail-tau-g", type=float, default=0.03)

    # Observability, Pelvis Anchor & 2x2 Bare-Sim Fairness Toggle
    ap.add_argument("--actor-obs-mode", default="deployable", choices=["full", "deployable"])
    ap.add_argument("--obs-hist", type=int, default=10)
    ap.add_argument("--ori-mode", default="full6d", choices=["full6d", "tilt_only"])
    ap.add_argument("--root-anchor-mode", default="pelvis", choices=["pelvis", "torso"])
    ap.add_argument("--bare-sim", action="store_true", default=False, help="Unconstrained bare-sim 2x2 fairness control")
    ap.add_argument("--use-mberr", dest="use_mberr", action="store_true", default=True)
    ap.add_argument("--no-use-mberr", dest="use_mberr", action="store_false")
    ap.add_argument("--obs-norm", dest="obs_norm", action="store_true", default=True)
    ap.add_argument("--no-obs-norm", dest="obs_norm", action="store_false")
    ap.add_argument("--obs-norm-eps", type=float, default=1e-2)
    ap.add_argument("--sym", dest="sym", action="store_true", default=True)
    ap.add_argument("--no-sym", dest="sym", action="store_false")

    # Rollout & Critic Hyperparams
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--v-updates", type=int, default=4)
    ap.add_argument("--v-batch-size", type=int, default=4096)
    ap.add_argument("--v-buf-iters", type=int, default=2)
    ap.add_argument("--critic-every", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--td-lambda", type=float, default=0.95)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--v-tau-start", type=float, default=None)
    ap.add_argument("--v-tau-ramp-steps", type=int, default=20000)
    ap.add_argument("--sob-clip", default="rms", choices=["median", "rms"])
    ap.add_argument("--sob-kappa", type=float, default=2.0)
    ap.add_argument("--v-bound", dest="v_bound", action="store_true", default=True)
    ap.add_argument("--no-v-bound", dest="v_bound", action="store_false")
    ap.add_argument("--clip-end-boot", default="next", choices=["next", "pre"])
    ap.add_argument("--actor-grad-clip", type=float, default=10.0)
    ap.add_argument("--critic-grad-clip", type=float, default=10.0)
    ap.add_argument("--save-critic-in-wall-ckpt", action=argparse.BooleanOptionalAction, default=True)

    # Networks & Optimizer
    ap.add_argument("--actor-hidden", type=int, default=512)
    ap.add_argument("--actor-hidden-dims", type=str, default="2048,1024,512,256")
    ap.add_argument("--goal-enc-dim", type=int, default=64)
    ap.add_argument("--goal-enc-hidden", type=str, default="512,256")
    ap.add_argument("--critic-hidden", type=int, default=384)
    ap.add_argument("--actor-blocks", type=int, default=2)
    ap.add_argument("--critic-blocks", type=int, default=2)
    ap.add_argument("--critic-dist", default="scalar_huber", choices=["hlg", "scalar", "scalar_huber", "scalar_mse"])
    ap.add_argument("--scalar-huber-delta", type=float, default=1.0)
    ap.add_argument("--num-atoms", type=int, default=32)
    ap.add_argument("--hlg-sigma-ratio", type=float, default=0.75)
    ap.add_argument("--zero-init-critic-head", action="store_true", default=True)
    ap.add_argument("--critic-min-v", type=float, default=-5.0)
    ap.add_argument("--critic-max-v", type=float, default=5.0)
    ap.add_argument("--opt", default="normuon", choices=["adam", "normuon"])
    ap.add_argument("--muon-lr-mult", type=float, default=1.0)
    ap.add_argument("--muon-steps", type=int, default=3)
    ap.add_argument("--lr-actor", type=float, default=5e-4)
    ap.add_argument("--lr-actor-mid", type=float, default=0.0, help="Anytime 2-phase LR: mid polish LR reached at --lr-mid-iters (0=off)")
    ap.add_argument("--lr-actor-end", type=float, default=3e-5)
    ap.add_argument("--lr-critic", type=float, default=5e-4)
    ap.add_argument("--lr-critic-mid", type=float, default=0.0, help="Anytime 2-phase critic LR reached at --lr-mid-iters (0=off)")
    ap.add_argument("--lr-critic-end", type=float, default=3e-5)
    ap.add_argument("--lr-warmup-iters", type=int, default=0)
    ap.add_argument("--lr-mid-iters", type=int, default=0, help="Anytime 2-phase LR: fast-decay elbow iteration (e.g. 7000)")
    ap.add_argument("--lr-decay-iters", type=int, default=28000)
    ap.add_argument("--lr-boost-mult", type=float, default=1.0)
    ap.add_argument("--lr-boost-hold", type=int, default=0)
    ap.add_argument("--lr-boost-decay", type=int, default=0)
    ap.add_argument("--lr-decay-start", type=int, default=0)
    ap.add_argument("--temp-init", type=float, default=0.005)
    ap.add_argument("--temp-lr-decay-iters", type=int, default=0,
                    help="Optional separate cosine decay horizon for SAC entropy temperature Adam (0=use --lr-decay-iters)")
    ap.add_argument("--target-sigma", type=float, default=0.15)
    ap.add_argument("--actor-ema-tau", type=float, default=0.005)
    ap.add_argument("--ema-tau-start", type=float, default=0.08)
    ap.add_argument("--ema-ramp-steps", type=int, default=5500)
    ap.add_argument("--ema-tau-mid", type=float, default=0.0, help="Anytime 2-phase EMA: mid tau reached at --ema-mid-steps (0=off/legacy)")
    ap.add_argument("--ema-mid-steps", type=int, default=0, help="Anytime 2-phase EMA: Phase-1 elbow step")
    ap.add_argument("--ema-end-steps", type=int, default=0, help="Anytime 2-phase EMA: Phase-2 end step reaching --actor-ema-tau")

    # Budget & Optional 2-Stage Physics
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--max-wall-s", type=float, default=575.0,
                    help="Internal pure-training clock limit in seconds (excludes startup/warmup/capture; exact E2E timestamps logged to wallclock_events.jsonl)")
    ap.add_argument("--max-wall-mins", type=float, default=None,
                    help="Internal pure-training clock limit in minutes (overrides --max-wall-s; excludes startup/warmup/capture)")
    ap.add_argument("--max-e2e-mins", type=float, default=0.0,
                    help="Optional strict process-start-to-stop E2E wall-clock limit in minutes (0 = disabled)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--ckpt-iters", type=str, default="", help="Comma-separated iteration milestones to save ckpt_<iter>.pt")
    ap.add_argument("--ckpt-wall-mins", nargs="*", default=[])
    ap.add_argument("--exam-start-iter", type=int, default=-1, help="Iteration-driven exam start (>=0 disables wall-s exam cadence)")
    ap.add_argument("--exam-every-iters", type=int, default=0, help="Iteration-driven exam period in Stage 1")
    ap.add_argument("--exam-every-iters-stage2", type=int, default=0, help="Iteration-driven exam period in Stage 2")

    # Tier-1 Side-Branch Upgrades (all opt-in, default OFF for 0 regression on MimicDuo v2.0!)
    ap.add_argument("--tier1-tables", type=str, default="", help="Path to Tier-1 #1 moments+postures CSR .pt table")
    ap.add_argument("--tier1-moments-share", type=float, default=0.0, help="Tier-1 #1 early risky-moments reset share (e.g. 0.30)")
    ap.add_argument("--tier1-moments-late-share", type=float, default=-1.0, help="Tier-1 #1 late risky-moments reset share (e.g. 0.20)")
    ap.add_argument("--tier1-postures-share", type=float, default=0.0, help="Tier-1 #1 early rare-postures reset share (e.g. 0.15)")
    ap.add_argument("--tier1-postures-late-share", type=float, default=-1.0, help="Tier-1 #1 late rare-postures reset share (e.g. 0.10)")
    ap.add_argument("--tier1-after-hard", action="store_true", default=False, help="Tier-1 v2: sample frontier/review/reverse FIRST so static Tier-1 never crowds Stage-2 hard mining")
    ap.add_argument("--tier1-stage2-scale", type=float, default=1.0, help="Tier-1 v2: Stage-2 multiplier on static Tier-1 shares (e.g. 0.0 or 0.15)")
    ap.add_argument("--actor-pi-body", action="store_true", default=False, help="Tier-1 #2 deployable 224D local-pelvis 14-body FK features (decoder-only)")
    ap.add_argument("--pi-body-no-norm", action="store_true", default=False, help="Tier-1 v2: keep 224D pi_body at fixed physical units (exempt from FastRunningNorm)")
    ap.add_argument("--pi-skip", type=int, default=0, help="Tier-1 v2: direct leading goal-frame skip into decoder alongside z (e.g. 3)")
    ap.add_argument("--pi-muon-in", action="store_true", default=False, help="Tier-1 #3 include actor input matrices in NorMuon")
    ap.add_argument("--pi-white", type=float, default=0.0, help="Tier-1 #3 split-whitened NorMuon ridge (e.g. 0.2; 0=off)")
    ap.add_argument("--pi-white-every", type=int, default=10, help="Tier-1 #3 whitening inverse refresh cadence (iters)")
    ap.add_argument("--pi-white-in-only", action="store_true", default=False, help="Tier-1 v2: whiten only input projections (keep hidden trunk in fused sym NorMuon)")
    ap.add_argument("--actor-wd", type=float, default=0.0, help="Tier-1 #3 actor decoupled weight decay (e.g. 0.002)")
    ap.add_argument("--actor-wd-head", action=argparse.BooleanOptionalAction, default=True, help="Tier-1 v2: apply actor_wd to Adam policy head (use --no-actor-wd-head to exempt)")
    ap.add_argument("--reset-push", type=float, default=0.0, help="Tier-1 #4 initial velocity perturbation probability (e.g. 0.15; S2R only)")
    ap.add_argument("--reset-push-size", type=float, default=1.6, help="Tier-1 #4 velocity perturbation scale (XMimic v6 default 1.6)")
    ap.add_argument("--reset-push-no-start", action="store_true", default=False, help="Tier-1 v2: never perturb frame-0 / at_start resets")
    ap.add_argument("--reset-push-start-frac", type=float, default=0.0, help="Tier-1 v2: delay reset_push activation until budget progress >= frac")
    ap.add_argument("--reset-push-start-iter", type=int, default=-1, help="Anytime Tier-1 v2: absolute iter to activate reset_push (decoupled from total iters)")
    ap.add_argument("--reset-push-ramp-iters", type=int, default=0, help="Wave-3 soft reset_push ramp duration in iters after activation (0=instant legacy step)")
    ap.add_argument("--reset-push-init-scale", type=float, default=0.25, help="Wave-3 initial reset_push amplitude scale when --reset-push-ramp-iters > 0")
    ap.add_argument("--stage2-start-iter", type=int, default=-1, help="Anytime Tier-1 v2: absolute iter to enter Stage-2 curriculum (decoupled from total iters)")
    ap.add_argument("--stage2-ramp-iters", type=int, default=-1, help="Anytime Tier-1 v2: absolute iter ramp length for Stage-2 curriculum")
    ap.add_argument("--stage2-real-falls-thresh", type=int, default=-1, help="Anytime Tier-1 v2: online exam trigger (first exam with real_falls <= thresh triggers Stage-2 & fail barrier)")

    ap.add_argument("--stage2-wall-s", type=float, default=0.0)
    ap.add_argument("--mid-horizon", type=int, default=0, help="v3.1 optional intermediate horizon for 3-stage ladder (0=disabled)")
    ap.add_argument("--mid-switch-iter", type=int, default=0, help="v3.1 iteration to switch from --horizon to --mid-horizon (0=disabled)")
    ap.add_argument("--early-v-updates", type=int, default=0, help="v3.1 optional early critic updates/iter before stage2/mid switch (0=use --v-updates)")
    ap.add_argument("--mid-v-updates", type=int, default=0, help="v3.1 optional critic updates/iter starting at --mid-switch-iter (0=unchanged)")
    ap.add_argument("--stage2-switch-iter", type=int, default=0, help="Iteration-driven Stage-2 physics/horizon switch (works with --max-wall-s 0)")
    ap.add_argument("--stage2-dt", type=float, default=0.005)
    ap.add_argument("--stage2-substeps", type=int, default=4)
    ap.add_argument("--stage2-max-iters", type=int, default=12)
    ap.add_argument("--stage2-horizon", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> None:
    env_start = os.environ.get("MIMICDUO_PROCESS_START_EPOCH")
    process_start_epoch = float(env_start) if env_start else _MODULE_START_EPOCH
    args = build_parser().parse_args(argv)
    apply_bare_sim_overrides(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out).resolve()
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "wallclock_events.jsonl"

    def _log_wc_event(event: str, **extra: Any) -> None:
        now_ep = float(extra.pop("epoch_s", time.time()))
        rec = {
            "event": event,
            "epoch_s": round(now_ep, 6),
            "process_to_event_s": round(now_ep - process_start_epoch, 3),
            **extra,
        }
        with events_path.open("a", encoding="utf-8") as ef:
            ef.write(json.dumps(rec) + "\n")

    _log_wc_event("process_start", epoch_s=process_start_epoch, seed=int(args.seed))

    tr = SAPOTrainer(args)
    cap_s = tr.warmup_and_capture()
    cap_done_epoch = time.time()
    _log_wc_event("capture_done", epoch_s=cap_done_epoch, capture_s=round(cap_s, 3))
    peak_vram_gb = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
    run_cfg: dict[str, Any] = {
        "args": vars(args),
        "actor_arch": tr.actor_mod.arch_config(),
        "actor_obs_dim": tr.task.actor_obs_dim,
        "critic_obs_dim": tr.task.critic_obs_dim,
        "action_dim": tr.task.action_dim,
        "n_clips": tr.task.n_clips,
        "n_frames": tr.task.n_frames,
        "process_start_epoch": round(process_start_epoch, 6),
        "setup_and_capture_s": round(cap_done_epoch - process_start_epoch, 3),
        "capture_s": round(cap_s, 3),
        "compile_s": round(cap_s, 3),
        "peak_vram_gb": peak_vram_gb,
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")

    tags = [f"anc={tr.root_anchor_mode}"]
    if tr.actor_mod.goal_enc_dim > 0:
        tags.append(f"ge={tr.actor_mod.goal_enc_dim}")
    if tr.actor_mod.is_pyramid and tr.actor_mod.hidden_dims is not None:
        tags.append("pyr=" + "x".join(str(d) for d in tr.actor_mod.hidden_dims))
    if tr.critic_dist != "hlg":
        tags.append(f"vdist={tr.critic_dist}")
    if tr.oracle_mgr is not None:
        tags.append(f"oracle={tr.oracle_mgr.w_online}+{tr.oracle_mgr.w_branch}")
    if tr.bare_sim:
        tags.append("bareSim=1")
    if tr.startup_cfg.fresh_mode != "off":
        tags.append(f"fresh={tr.startup_cfg.fresh_mode}")
    if tr.action_head_beta != 0.0:
        tags.append(f"hbeta={tr.action_head_beta}")
    if tr.ema_stream is not None:
        tags.append(f"emaStr={tr.ema_stream_frac}(W{tr.ema_stream.width}x{tr.ema_stream.steps_per_iter})")
    if tr.actor_fail_penalty > 0.0:
        tags.append(f"failP={tr.actor_fail_penalty:g}@{args.actor_fail_start_frac}")
    if getattr(args, "exam_incremental", False):
        _ef = float(getattr(args, "exam_first_frac", 1.0))
        _ef_s = f"/f{_ef:g}" if _ef < 0.999 else ""
        tags.append(f"exInc={args.exam_near_thresh}/r{args.exam_rot_period}{_ef_s}")
    if bool(getattr(args, "exam_fp8", False)) or bool(getattr(args, "actor_rollout_fp8", False)):
        tags.append("aFP8=" + ("roll+ex" if bool(getattr(args, "actor_rollout_fp8", False)) else "ex"))
    if int(getattr(args, "mid_horizon", 0)) > 0 and int(getattr(args, "mid_switch_iter", 0)) > 0:
        tags.append(f"H3={args.horizon}->{args.mid_horizon}@{args.mid_switch_iter}->{args.stage2_horizon or args.mid_horizon}@{args.stage2_switch_iter}")
    if int(getattr(args, "early_v_updates", 0)) > 0:
        tags.append(f"vUdyn={tr.v_updates}->{args.v_updates}")
    if tr.goal_offsets is not None:
        tags.append("go=" + ",".join(str(x) for x in tr.goal_offsets))
    if tr.use_pi_body:
        tags.append("piBody=224(noNorm)" if tr.pi_body_no_norm else "piBody=224")
    if tr.pi_skip > 0:
        tags.append(f"piSkip={tr.pi_skip}")
    if tr.action_prior_rho != 0.0:
        tags.append(f"priorRho={tr.action_prior_rho:g}")
    if tr.sharp_body_frac != 0.0:
        tags.append(f"sharpBody={tr.sharp_body_frac:g}")
    if tr.use_dr_kp or tr.use_dr_kd or tr.use_dr_mass:
        tags.append(f"drPhys=kp[{tr.dr_kp_lo:g},{tr.dr_kp_hi:g}]kd[{tr.dr_kd_lo:g},{tr.dr_kd_hi:g}]m[{tr.dr_mass_lo:+g},{tr.dr_mass_hi:+g}]")
    if tr.use_dr_delay:
        tags.append(f"drDelay={'disc' if tr.dr_delay_discrete else 'lerp'}p{tr.dr_delay_prob:g}x{tr.dr_delay_max:g}@{tr.dr_delay_start_iter}+{tr.dr_delay_ramp_iters}")
    if tr.use_dr_mid_push:
        tags.append(f"drMidPush=p{tr.dr_mid_push_prob:g}xy{tr.dr_mid_push_xy:g}a{tr.dr_mid_push_ang:g}@{tr.dr_mid_push_start_iter}+{tr.dr_mid_push_ramp_iters}")
    if float(getattr(args, "pi_white", 0.0)) > 0.0:
        tags.append(f"piW={args.pi_white:g}/{args.pi_white_every}" + ("(in)" if getattr(args, "pi_white_in_only", False) else ""))
    if bool(getattr(args, "pi_muon_in", False)):
        tags.append("muonIn=1")
    if float(getattr(args, "actor_wd", 0.0)) > 0.0:
        tags.append(f"aWD={args.actor_wd:g}" + ("(noHd)" if not getattr(args, "actor_wd_head", True) else ""))
    if tr.reset_push > 0.0:
        rp_tag = f"rPush={tr.reset_push:g}x{tr.reset_push_size:g}"
        if tr.reset_push_no_start:
            rp_tag += "(noS0)"
        if tr.reset_push_start_frac > 0.0:
            rp_tag += f"@{tr.reset_push_start_frac:g}"
        if tr.reset_push_ramp_iters > 0:
            rp_tag += f"(ramp{tr.reset_push_init_scale:g}->1/{tr.reset_push_ramp_iters})"
        tags.append(rp_tag)
    if tr.failure_curr is not None and tr.failure_curr.has_tier1:
        tags.append(f"t1M={tr.failure_curr.tier1_moments_share_init:g}->{tr.failure_curr.tier1_moments_share_end:g}")
        tags.append(f"t1P={tr.failure_curr.tier1_postures_share_init:g}->{tr.failure_curr.tier1_postures_share_end:g}")
        if tr.failure_curr.tier1_after_hard:
            tags.append(f"t1AfterH(s2x{tr.failure_curr.tier1_stage2_scale:g})")
    if tr.failure_curr is not None and tr.failure_curr.real_fall_fallback_top_k != 64:
        tags.append(f"rfFb={tr.failure_curr.real_fall_fallback_top_k}")
    if float(getattr(args, "lr_actor_mid", 0.0)) > 0.0 and int(getattr(args, "lr_mid_iters", 0)) > 0:
        tags.append(f"lr2P={args.lr_actor:g}->{args.lr_actor_mid:g}@{args.lr_mid_iters}->{args.lr_actor_end:g}")
    if float(getattr(args, "ema_tau_mid", 0.0)) > 0.0 and int(getattr(args, "ema_mid_steps", 0)) > 0:
        tags.append(f"ema2P={args.ema_tau_start:g}->{args.ema_tau_mid:g}@{args.ema_mid_steps}->{args.actor_ema_tau:g}@{args.ema_end_steps}")
    if int(getattr(args, "stage2_start_iter", -1)) >= 0 or int(getattr(args, "stage2_real_falls_thresh", -1)) >= 0:
        tags.append(f"anyS2=it{args.stage2_start_iter}/rf<={args.stage2_real_falls_thresh}/r{args.stage2_ramp_iters}")
    tag_str = (" " + " ".join(tags)) if tags else ""

    print(
        f"[MimicDuo] mode={args.mode} obs={args.actor_obs_mode}/h{args.obs_hist}/{args.ori_mode} "
        f"aobs={tr.task.actor_obs_dim} cobs={tr.task.critic_obs_dim} mb={int(args.use_mberr)} sym={int(args.sym)} "
        f"opt={args.opt}(ns{args.muon_steps}) dt={args.g1_dt}x{args.g1_substeps} W={args.num_envs} H={args.horizon} "
        f"vU={args.v_updates}x{args.v_batch_size}(buf={args.v_buf_iters},ev={tr.critic_every}) lrA={args.lr_actor} "
        f"clips={tr.task.n_clips}{tag_str} capture={cap_s:.2f}s peak_vram={peak_vram_gb:.2f}GB",
        flush=True,
    )

    log_f = (out_dir / "log.jsonl").open("a", buffering=1)
    max_wall_lim = (
        float(args.max_wall_mins) * 60.0
        if args.max_wall_mins is not None
        else (float(args.max_wall_s) if (args.max_wall_s is not None and float(args.max_wall_s) > 0.0) else None)
    )
    ckpt_iter_set = set(_parse_int_tuple(getattr(args, "ckpt_iters", "")))
    use_iter_exam = (int(getattr(args, "exam_start_iter", -1)) >= 0) or (int(getattr(args, "exam_every_iters", 0)) > 0)
    last_exam_iter: int | None = None
    pi_white_on = float(getattr(args, "pi_white", 0.0)) > 0.0
    pi_white_every = max(int(getattr(args, "pi_white_every", 10)), 1)
    ckpt_sched: list[tuple[float, str]] = [
        (m * 60.0, _fmt_wall_tag(m * 60.0, is_mins=True)) for m in _parse_float_list(args.ckpt_wall_mins)
    ]
    ckpt_sched.sort(key=lambda x: x[0])
    next_ck_idx = 0
    mid_switched = False
    stage2_switched = False
    ema_stream_activated = False
    actor_fail_activated = False
    reset_push_activated = not (tr.reset_push > 0.0 and (tr.reset_push_start_iter > 0 or tr.reset_push_start_frac > 0.0))
    reset_push_act_iter: int | None = 1 if reset_push_activated else None
    last_exam_wall_s: float | None = None
    exam_round = 0
    train_wall_s = 0.0
    total_start = time.perf_counter()
    last_t = total_start
    last_it = 0
    final_it = 0

    def _budget_progress(it_cur: int, wall_cur: float) -> float:
        iter_p = float(it_cur) / float(max(args.iters, 1))
        if max_wall_lim is not None and float(max_wall_lim) > 0.0:
            return max(float(wall_cur) / float(max_wall_lim), iter_p)
        return iter_p

    for it in range(1, args.iters + 1):
        # Zero-recapture activations: RealPhysicsEMAStream burn-in & Actor-only late fail barrier
        if tr.ema_stream is not None and (not ema_stream_activated):
            est_wall = train_wall_s + (time.perf_counter() - last_t)
            ema_trigger = (
                (int(args.ema_stream_start_iter) >= 0 and it >= int(args.ema_stream_start_iter))
                or (int(args.ema_stream_start_iter) < 0 and _budget_progress(it, est_wall) >= float(args.ema_stream_start_frac))
            )
            if ema_trigger:
                torch.cuda.synchronize(tr.device)
                now_em = time.perf_counter()
                train_wall_s += now_em - last_t
                burn_s = tr.ema_stream.burn_in(
                    tr.fast_actor,
                    tr.actor_obs_norm,
                    steps=int(args.ema_stream_burn_in),
                    use_ema=True,
                )
                train_wall_s += burn_s
                ema_stream_activated = True
                print(
                    f"[MimicDuo] Activated RealPhysicsEMAStream @ it={it} wall={train_wall_s:.1f}s "
                    f"(burn_in={args.ema_stream_burn_in} in {burn_s:.2f}s, "
                    f"vram={tr.ema_stream.memory_bytes()/1e6:.1f}MB)",
                    flush=True,
                )
                last_t = time.perf_counter()
                last_it = it - 1

        if tr.actor_fail_penalty > 0.0 and (not actor_fail_activated):
            est_wall = train_wall_s + (time.perf_counter() - last_t)
            fail_trigger = (
                (int(args.actor_fail_start_iter) >= 0 and it >= int(args.actor_fail_start_iter))
                or (int(args.actor_fail_start_iter) < 0 and _budget_progress(it, est_wall) >= float(args.actor_fail_start_frac))
            )
            if fail_trigger:
                tr._actor_fail_P_t.fill_(float(tr.actor_fail_penalty))
                actor_fail_activated = True
                print(
                    f"[MimicDuo] Activated Actor-Only Fail Barrier P={tr.actor_fail_penalty:g} "
                    f"@ it={it} wall={est_wall:.1f}s",
                    flush=True,
                )

        if tr.reset_push > 0.0 and (not reset_push_activated):
            est_wall = train_wall_s + (time.perf_counter() - last_t)
            rp_trigger = (
                (tr.reset_push_start_iter > 0 and it >= tr.reset_push_start_iter)
                or (tr.reset_push_start_iter <= 0 and _budget_progress(it, est_wall) >= float(tr.reset_push_start_frac))
            )
            if rp_trigger:
                reset_push_activated = True
                reset_push_act_iter = it
                rp_s = tr.update_reset_push_scale(it, reset_push_act_iter)
                rp_ramp_info = (
                    f" (soft ramp {rp_s:g}->1.0 over {tr.reset_push_ramp_iters} iters)"
                    if tr.reset_push_ramp_iters > 0
                    else ""
                )
                print(
                    f"[MimicDuo] Activated Tier-1 reset_push={tr.reset_push:g}x{tr.reset_push_size:g} "
                    f"@ it={it} wall={est_wall:.1f}s{rp_ramp_info}",
                    flush=True,
                )

        if (it == 1) or (it % 10 == 0):
            tr.update_s2r_dr_scales(it)
        tr.step_iter(it)
        final_it = it

        if pi_white_on and (it <= 20 or (it % pi_white_every == 0)):
            tr.fast_actor.refresh_whitening(it, horizon=tr.h)

        hit_ck_iter = it in ckpt_iter_set
        hit_mid_iter = (
            (not mid_switched)
            and (int(getattr(args, "mid_switch_iter", 0)) > 0)
            and (int(getattr(args, "mid_horizon", 0)) > 0 or int(getattr(args, "mid_v_updates", 0)) > 0)
            and (it >= int(args.mid_switch_iter))
        )
        hit_s2_iter = (not stage2_switched) and (int(args.stage2_switch_iter) > 0) and (it >= int(args.stage2_switch_iter))
        iter_exam_due = False
        if use_iter_exam and int(args.exam_every_iters) > 0:
            ex_s0 = max(int(args.exam_start_iter), 1)
            in_s2_now = bool(tr.failure_curr.in_stage2) if tr.failure_curr is not None else (it / max(args.iters, 1) >= float(args.stage2_start_frac))
            cur_ex_it = (
                int(args.exam_every_iters_stage2)
                if (in_s2_now and int(args.exam_every_iters_stage2) > 0)
                else int(args.exam_every_iters)
            )
            iter_exam_due = (
                (last_exam_iter is None and it >= ex_s0)
                or (last_exam_iter is not None and it >= (last_exam_iter + cur_ex_it))
            )

        if (it % 10 != 0) and (it != 1) and (it != args.iters) and (not hit_ck_iter) and (not iter_exam_due) and (not hit_mid_iter) and (not hit_s2_iter):
            continue
        torch.cuda.synchronize()
        now = time.perf_counter()
        dt_blk = now - last_t
        train_wall_s += dt_blk
        ms_it = 1000.0 * dt_blk / max(it - last_it, 1)
        last_t = now
        last_it = it

        if tr.reset_push > 0.0 and reset_push_activated and tr.reset_push_ramp_iters > 0 and reset_push_act_iter is not None:
            if it <= reset_push_act_iter + tr.reset_push_ramp_iters + 10:
                tr.update_reset_push_scale(it, reset_push_act_iter)

        if tr.failure_curr is not None:
            tr.failure_curr.update_schedule(wall_s=train_wall_s, current_iter=it, total_iters=args.iters)
            tr.failure_curr.refresh_caches(it)
        if tr.oracle_mgr is not None:
            tr.oracle_mgr.update_schedule(
                wall_s=train_wall_s,
                current_iter=it,
                total_iters=args.iters,
                stage2_start_frac=float(args.stage2_start_frac),
                stage2_start_iter=(tr.failure_curr.stage2_start_iter if tr.failure_curr is not None else int(getattr(args, "stage2_start_iter", -1))),
                stage2_ramp_iters=(tr.failure_curr.stage2_ramp_iters if tr.failure_curr is not None else int(getattr(args, "stage2_ramp_iters", -1))),
                total_wall_s=tr.total_wall_s,
            )

        # Periodic G1CUDA Full-129k Incremental Exam (honestly counted inside train_wall_s)
        if use_iter_exam:
            exam_enabled = int(args.exam_every_iters) > 0
            exam_due = iter_exam_due and (it < args.iters)
        else:
            exam_enabled = float(args.exam_every_s) > 0.0
            cur_exam_every_s = (
                tr.failure_curr.current_exam_every_s(wall_s=train_wall_s, current_iter=it, total_iters=args.iters)
                if tr.failure_curr is not None
                else float(args.exam_every_s)
            )
            exam_due = (
                (last_exam_wall_s is None and train_wall_s >= float(args.exam_start_s))
                or (last_exam_wall_s is not None and train_wall_s >= (last_exam_wall_s + cur_exam_every_s))
            )
        if (
            exam_enabled
            and tr.exam_runner is not None
            and (tr.failure_curr is not None or tr.oracle_mgr is not None)
            and exam_due
            and (max_wall_lim is None or (float(max_wall_lim) - train_wall_s) > 35.0)
        ):
            exam_round += 1
            ex = tr.exam_runner.run_exam(
                tr.actor_mod,
                tr.actor_obs_norm,
                carry_bank=(tr.failure_curr.carry_bank if tr.failure_curr is not None else None),
                oracle_pool=(tr.oracle_mgr.pool if tr.oracle_mgr is not None else None),
                fast_actor=tr.fast_actor,
                use_fp8_actor=bool(getattr(args, "exam_fp8", False) or getattr(args, "actor_rollout_fp8", False)),
            )
            ex_st = (
                tr.failure_curr.observe_exam(
                    ex["bin_peak"],
                    ex["clip_risk"],
                    ex["clip_body_peak"],
                    ex["peak_frame"],
                    fail_frame=ex["fail_frame"],
                    swept_this_round=ex.get("swept_this_round"),
                    clip_ori_bad_steps=ex.get("clip_ori_bad_steps"),
                    ori_bad_thresh=int(getattr(args, "exam_ori_bad_thresh", 10)),
                    track_ori_bad=bool(getattr(args, "exam_track_ori_bad", False)),
                    risk_thresh=float(args.exam_risk_thresh),
                    fall_boost=float(args.exam_fall_boost),
                )
                if tr.failure_curr is not None
                else None
            )
            if tr.failure_curr is not None:
                s2_rf_thr = int(getattr(args, "stage2_real_falls_thresh", -1))
                est_real_falls = int(ex_st.get("n_real_falls", 999999)) if ex_st is not None else 999999
                if ex_st is not None and ex["exam_round"] == 0 and 0 < int(ex["n_swept_clips"]) < int(tr.task.n_clips):
                    est_real_falls = int(round(est_real_falls * (float(tr.task.n_clips) / float(ex["n_swept_clips"]))))
                if (
                    s2_rf_thr >= 0
                    and ex_st is not None
                    and (not tr.failure_curr.in_stage2)
                    and est_real_falls <= s2_rf_thr
                ):
                    if tr.failure_curr.trigger_stage2_now(it):
                        tr.failure_curr.update_schedule(wall_s=train_wall_s, current_iter=it, total_iters=args.iters)
                        print(
                            f"[MimicDuo-Anytime] Online Stage-2 triggered @ it={it} wall={train_wall_s:.1f}s "
                            f"(real_falls={ex_st['n_real_falls']} <= {s2_rf_thr}, ramp={tr.failure_curr.stage2_ramp_iters})",
                            flush=True,
                        )
                        if tr.actor_fail_penalty > 0.0 and (not actor_fail_activated):
                            tr._actor_fail_P_t.fill_(float(tr.actor_fail_penalty))
                            actor_fail_activated = True
                            print(
                                f"[MimicDuo-Anytime] Co-activated Actor-Only Fail Barrier P={tr.actor_fail_penalty:g} "
                                f"@ it={it} wall={train_wall_s:.1f}s",
                                flush=True,
                            )
                tr.failure_curr.refresh_caches(it)
            if tr.ema_stream is not None and float(args.ema_stream_priority_mix) > 0.0:
                tr.ema_stream.set_clip_priority(ex["clip_risk"], float(args.ema_stream_priority_mix))
            now_ex = time.perf_counter()
            train_wall_s += now_ex - last_t
            last_t = now_ex
            last_exam_wall_s = train_wall_s
            last_exam_iter = it
            ex_msg = (
                f"[G1CUDA-EXAM #{exam_round:2d} @ wall={train_wall_s:6.1f}s ({ex['exam_s']:.1f}s)]"
                f" uniq_round={ex.get('unique_swept_this_round', ex['n_swept_clips'])}/{tr.task.n_clips}"
                f" cum_cov={ex.get('cumulative_unique_coverage', ex['n_swept_clips'])}/{tr.task.n_clips}"
                f" mirror_reexam={int(ex.get('reexam_include_mirror', True))}"
            )
            if ex_st is not None:
                ex_msg += (
                    f" front={ex_st.get('n_frontier_clips', 0)}"
                    f" fail_risk={ex_st['n_fail_risk']} real_falls={ex_st['n_real_falls']}"
                    f" cand_bins={ex_st['n_cand_bins']} rev_bins={ex_st['n_review_bins']}"
                    f" grad={ex_st['n_graduated']} rf_only={int(ex_st.get('real_falls_only_active', False))}"
                )
                if bool(getattr(args, "exam_track_ori_bad", False)):
                    ex_msg += f" ori_bad={ex_st.get('n_ori_bad_clips', 0)}"
            if tr.oracle_mgr is not None:
                ex_msg += f" oracle_push=+{ex.get('oracle_hard_pushed', 0)}H/+{ex.get('oracle_carry_pushed', 0)}C"
            print(ex_msg, flush=True)

        if (not mid_switched) and (
            int(getattr(args, "mid_switch_iter", 0)) > 0
            and (int(getattr(args, "mid_horizon", 0)) > 0 or int(getattr(args, "mid_v_updates", 0)) > 0)
            and it >= int(args.mid_switch_iter)
        ):
            mid_switched = True
            mid_h = int(getattr(args, "mid_horizon", 0)) or tr.h
            mid_vu = int(getattr(args, "mid_v_updates", 0))
            recap_mid_s = tr.switch_stage2_physics(
                args.g1_dt, args.g1_substeps, args.g1_max_iters,
                new_horizon=mid_h, new_v_updates=mid_vu,
            )
            print(
                f"[MimicDuo] Mid-Stage horizon/vU switch @ it={it} wall={train_wall_s:.1f}s "
                f"-> H={tr.h} vU={tr.v_updates} (recap={recap_mid_s:.2f}s)",
                flush=True,
            )
            last_t = time.perf_counter()

        if (not stage2_switched) and (
            (float(args.stage2_wall_s) > 0.0 and train_wall_s >= float(args.stage2_wall_s))
            or (int(args.stage2_switch_iter) > 0 and it >= int(args.stage2_switch_iter))
        ):
            stage2_switched = True
            s2_vu = tr.v_updates_target if tr.v_updates != tr.v_updates_target else 0
            recap_s = tr.switch_stage2_physics(
                args.stage2_dt, args.stage2_substeps, args.stage2_max_iters,
                new_horizon=int(args.stage2_horizon), new_v_updates=s2_vu,
            )
            print(
                f"[MimicDuo] Stage-2 physics switch @ it={it} wall={train_wall_s:.1f}s "
                f"-> dt={args.stage2_dt}x{args.stage2_substeps}(it{args.stage2_max_iters}) H={tr.h} vU={tr.v_updates} (recap={recap_s:.2f}s)",
                flush=True,
            )
            last_t = time.perf_counter()

        hit_ck_wall = (next_ck_idx < len(ckpt_sched)) and (train_wall_s >= ckpt_sched[next_ck_idx][0])
        hit_max = (max_wall_lim is not None) and (train_wall_s >= float(max_wall_lim))
        do_log = hit_ck_wall or hit_ck_iter or hit_max or (it % args.log_every == 0) or (it == 1) or (it == args.iters)

        if do_log:
            m = tr.read_metrics()
            peak_vram_gb = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
            rec: dict[str, Any] = {
                "iter": it,
                "updates": tr.critic_updates,
                "actor_updates": tr.actor_updates,
                "env_steps": tr.env_steps,
                "wall_s": round(train_wall_s, 2),
                "train_wall_s": round(train_wall_s, 2),
                "compile_s": round(cap_s, 3),
                "peak_vram_gb": peak_vram_gb,
                "total_wall_s": round(time.perf_counter() - total_start, 2),
                "ms_per_iter": round(ms_it, 2),
            }
            rec.update(m)
            log_f.write(json.dumps(rec) + "\n")
            print(
                f"[mimicduo] it={it:5d} aUpd={tr.actor_updates:5d} vUpd={tr.critic_updates:6d} steps={tr.env_steps/1e6:6.2f}M "
                f"wall={train_wall_s:6.1f}s ({ms_it:5.1f}ms/it) rew={rec['rew_mean']:.3f} v={rec['v_mean']:.3f} "
                f"a={rec['alpha']:.4f} vl={rec['v_loss']:.3f} |gPhys|={rec['phys_gnorm']:.3f} "
                f"pv={rec['phys_valid_frac']:.2f} sc={rec['sc_cost']:.3f} vram={peak_vram_gb:.2f}GB",
                flush=True,
            )

        if hit_ck_iter:
            ck_p, ck_done_ep = tr.save_checkpoint(
                out_dir / "ckpt" / f"ckpt_{it:06d}.pt",
                it_num=it, train_wall_s=train_wall_s, compile_s=cap_s, compact=True,
                process_start_epoch=process_start_epoch,
            )
            e2e_ck_s = ck_done_ep - process_start_epoch
            _log_wc_event(
                "checkpoint_saved", epoch_s=ck_done_ep, ckpt=ck_p.name,
                iter=int(it), pure_train_s=round(train_wall_s, 3),
                process_to_ckpt_s=round(e2e_ck_s, 3),
            )
            print(
                f"[MimicDuo] saved iter ckpt {ck_p.name} @ it={it} wall={train_wall_s:.1f}s e2e={e2e_ck_s:.1f}s",
                flush=True,
            )
            last_t = time.perf_counter()

        if hit_ck_wall:
            while next_ck_idx < len(ckpt_sched) and train_wall_s >= ckpt_sched[next_ck_idx][0]:
                tag_ck = ckpt_sched[next_ck_idx][1]
                ck_p, ck_done_ep = tr.save_checkpoint(
                    out_dir / "ckpt" / f"{tag_ck}.pt",
                    it_num=it, train_wall_s=train_wall_s, compile_s=cap_s, compact=True,
                    process_start_epoch=process_start_epoch,
                )
                e2e_ck_s = ck_done_ep - process_start_epoch
                _log_wc_event(
                    "checkpoint_saved", epoch_s=ck_done_ep, ckpt=ck_p.name,
                    iter=int(it), pure_train_s=round(train_wall_s, 3),
                    process_to_ckpt_s=round(e2e_ck_s, 3),
                )
                print(
                    f"[MimicDuo] saved wall-clock ckpt {tag_ck}.pt @ wall={train_wall_s:.1f}s "
                    f"e2e={e2e_ck_s:.1f}s it={it}",
                    flush=True,
                )
                next_ck_idx += 1
            last_t = time.perf_counter()
        elif args.ckpt_every > 0 and (it % args.ckpt_every == 0):
            ck_p, ck_done_ep = tr.save_checkpoint(
                out_dir / "ckpt" / f"it_{it:06d}.pt",
                it_num=it, train_wall_s=train_wall_s, compile_s=cap_s,
                process_start_epoch=process_start_epoch,
            )
            _log_wc_event(
                "checkpoint_saved", epoch_s=ck_done_ep, ckpt=ck_p.name,
                iter=int(it), pure_train_s=round(train_wall_s, 3),
                process_to_ckpt_s=round(ck_done_ep - process_start_epoch, 3),
            )
            last_t = time.perf_counter()

        hit_e2e = (float(args.max_e2e_mins) > 0.0) and ((time.time() - process_start_epoch) >= float(args.max_e2e_mins) * 60.0)
        if hit_max or hit_e2e:
            break

    torch.cuda.synchronize()
    fin_p, fin_done_ep = tr.save_checkpoint(
        out_dir / "ckpt" / "final.pt",
        it_num=final_it, train_wall_s=train_wall_s, compile_s=cap_s,
        process_start_epoch=process_start_epoch,
    )
    _log_wc_event(
        "checkpoint_saved", epoch_s=fin_done_ep, ckpt=fin_p.name,
        iter=int(final_it), pure_train_s=round(train_wall_s, 3),
        process_to_ckpt_s=round(fin_done_ep - process_start_epoch, 3),
    )
    _log_wc_event("train_done", epoch_s=fin_done_ep, iter=int(final_it), pure_train_s=round(train_wall_s, 3))
    run_cfg["train_wall_s"] = round(train_wall_s, 3)
    run_cfg["total_process_e2e_s"] = round(fin_done_ep - process_start_epoch, 3)
    run_cfg["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")
    log_f.close()
    (out_dir / "DONE").write_text("done\n")


if __name__ == "__main__":
    main()
