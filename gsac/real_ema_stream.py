"""Real-Physics EMA Deployment Stream for MimicDuo (Zero World Model, < 100 MB VRAM).

Replaces NablaPO's 6.7 GB Auxiliary World Model + 36.1 GB fp32 FIFO replay pool with a
lightweight forward-only ``G1TaskEngine(W_stream=2048, max_horizon=0)`` running 100% EXACT
``G1CUDA`` rigid-body physics under the deterministic EMA actor (ZERO DR, ZERO obs noise,
starting from true frame 0 with ``is_fresh=1, prev_a=0`` just like evaluation).

Key properties:
  - Total GPU footprint: ~35–55 MB VRAM for ``W_stream=2048, H_hist=10`` (fp16 ``obs_hist``).
  - Step latency: < 1.0 ms/iter for ``W_stream=2048, steps_per_iter=2`` via fused V5 forward
    physics + single-launch Triton post-step state/history mux (zero intermediate allocs).
  - ``burn_in(actor_mod, steps=150)`` takes < 0.08 s when activated at Stage 2.
  - ``overwrite_bptt_starts(...)`` is 100% CUDA-Graph-safe (zero host sync, zero dynamic
    shapes), overwriting the last ``int(W * frac)`` BPTT start slots ONLY with valid live
    stream states satisfying ``frame + H + 1 < clip_end`` and falling back gracefully when
    fewer valid states exist.
"""
from __future__ import annotations

import ctypes
import inspect
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
)
from gsac.bones_curriculum import KD_OVER_KP_G1
from gsac.fast_kernels import unit_ln_fwd, unit_rms_fwd
from gsac.fast_nets import _goal_tanh_fwd_kernel, _policy_head_fwd_kernel
from gsac.pi_body import PI_BODY_DIM, launch_pi_body_fwd
from gsac.startup_align import hybrid_policy_head_fwd

__all__ = ["RealPhysicsEMAStream"]


@triton.jit
def _stream_post_step_mux_kernel(
    # Post-step outputs from V5 forward
    Q_POST_ptr,        # [W, 36] fp32
    QD_POST_ptr,       # [W, 35] fp32
    WS_POST_ptr,       # [W, 35] fp32
    PA_POST_ptr,       # [W, 29] fp32 (a_nm or applied action)
    F_POST_ptr,        # [W] int32
    TERM_POST_ptr,     # [W] fp32 (>0.5 terminated)
    PROP_POST_ptr,     # [W, 93] fp32
    ANC_POST_ptr,      # [W, ANC_STRIDE] fp32
    GOAL_POST_ptr,     # [W, GOAL_DIM] fp32
    # Pre-sampled frame-0 reset pool
    RST_Q_ptr,         # [W, 36] fp32
    RST_QD_ptr,        # [W, 35] fp32
    RST_F_ptr,         # [W] int32
    RST_CLIP_ptr,      # [W] int32
    RST_CEND_ptr,      # [W] int32
    RST_PROP_ptr,      # [W, 93] fp16
    RST_AOBS_ptr,      # [W, AOBS_DIM] fp32
    # Live stream state (updated in-place)
    Q_ptr,             # [W, 36] fp32
    QD_ptr,            # [W, 35] fp32
    WS_ptr,            # [W, 35] fp32
    PA_ptr,            # [W, 29] fp32
    F_ptr,             # [W] int32
    CLIP_ptr,          # [W] int32
    CEND_ptr,          # [W] int32
    FRESH_ptr,         # [W] uint8
    HIST_ptr,          # [W, H_HIST, 93] fp16
    AOBS_ptr,          # [W, AOBS_DIM] fp32
    # Atomic counters
    DONE_CNT_ptr,      # [1] int32
    FAIL_CNT_ptr,      # [1] int32
    # Compile-time dims
    H_HIST: tl.constexpr,
    HIST_DIM: tl.constexpr,
    OBS_ORI_HIST: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    ANC_OFF: tl.constexpr,
    ANC_DIM: tl.constexpr,
    ORI_STRIDE: tl.constexpr,
    ORI_OFF: tl.constexpr,
    GOAL_DIM: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    AOBS_BF16: tl.constexpr,
    TRACK_COUNTS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)

    o64 = tl.arange(0, 64)
    m36 = o64 < 36
    m35 = o64 < 35
    o32 = tl.arange(0, 32)
    m29 = o32 < 29

    qp = tl.load(Q_POST_ptr + w * 36 + o64, mask=m36, other=0.0).to(tl.float32)
    vp = tl.load(QD_POST_ptr + w * 35 + o64, mask=m35, other=0.0).to(tl.float32)
    wsp = tl.load(WS_POST_ptr + w * 35 + o64, mask=m35, other=0.0).to(tl.float32)
    pap = tl.load(PA_POST_ptr + w * 29 + o32, mask=m29, other=0.0).to(tl.float32)

    # In-register finite check
    q_bad = tl.sum(tl.where(m36, (~((qp == qp) & (tl.abs(qp) < 1.0e38))).to(tl.int32), 0), axis=0)
    v_bad = tl.sum(tl.where(m35, (~((vp == vp) & (tl.abs(vp) < 1.0e38))).to(tl.int32), 0), axis=0)
    nonfin = (q_bad + v_bad) != 0

    term_v = tl.load(TERM_POST_ptr + w).to(tl.float32)
    f_post = tl.load(F_POST_ptr + w)
    c_end = tl.load(CEND_ptr + w)

    fell = (term_v > 0.5) | nonfin
    ended = f_post >= c_end
    done = fell | ended

    if TRACK_COUNTS:
        if done:
            tl.atomic_add(DONE_CNT_ptr, 1)
        if fell:
            tl.atomic_add(FAIL_CNT_ptr, 1)

    o128 = tl.arange(0, 128)
    m93 = o128 < 93
    m_hd = o128 < HIST_DIM
    hist_base = w * (H_HIST * HIST_DIM)
    aobs_base = w * AOBS_DIM

    if done:
        rq = tl.load(RST_Q_ptr + w * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        rv = tl.load(RST_QD_ptr + w * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        tl.store(Q_ptr + w * 36 + o64, rq, mask=m36)
        tl.store(QD_ptr + w * 35 + o64, rv, mask=m35)
        tl.store(WS_ptr + w * 35 + o64, tl.zeros((64,), dtype=tl.float32), mask=m35)
        tl.store(PA_ptr + w * 29 + o32, tl.zeros((32,), dtype=tl.float32), mask=m29)
        tl.store(F_ptr + w, tl.load(RST_F_ptr + w))
        tl.store(CLIP_ptr + w, tl.load(RST_CLIP_ptr + w))
        tl.store(CEND_ptr + w, tl.load(RST_CEND_ptr + w))
        tl.store(FRESH_ptr + w, tl.full((), 1, tl.uint8))

        rp16 = tl.load(RST_PROP_ptr + w * HIST_DIM + o128, mask=m_hd, other=0.0)
        for j in tl.static_range(0, H_HIST):
            tl.store(HIST_ptr + hist_base + j * HIST_DIM + o128, rp16, mask=m_hd)

        for off in tl.static_range(0, AOBS_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            m = idx < AOBS_DIM
            val = tl.load(RST_AOBS_ptr + aobs_base + idx, mask=m, other=0.0)
            tl.store(AOBS_ptr + aobs_base + idx, val, mask=m)
    else:
        tl.store(Q_ptr + w * 36 + o64, qp, mask=m36)
        tl.store(QD_ptr + w * 35 + o64, vp, mask=m35)
        tl.store(WS_ptr + w * 35 + o64, wsp, mask=m35)
        tl.store(PA_ptr + w * 29 + o32, pap, mask=m29)
        tl.store(F_ptr + w, f_post)
        tl.store(FRESH_ptr + w, tl.full((), 0, tl.uint8))

        # Shift fp16 obs_hist left by 1 frame in-place (j = 0 .. H_HIST-2) & mirror into aobs
        for j in tl.static_range(0, H_HIST - 1):
            h_next = tl.load(HIST_ptr + hist_base + (j + 1) * HIST_DIM + o128, mask=m_hd, other=0.0)
            tl.store(HIST_ptr + hist_base + j * HIST_DIM + o128, h_next, mask=m_hd)
            if AOBS_BF16:
                tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + o128, h_next.to(tl.bfloat16), mask=m_hd)
            else:
                tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + o128, h_next.to(tl.float32), mask=m_hd)

        p_new_f32 = tl.load(PROP_POST_ptr + w * 93 + o128, mask=m93, other=0.0).to(tl.float32)
        p_new_f32 = tl.minimum(tl.maximum(p_new_f32, -65000.0), 65000.0)
        p_new_f16 = p_new_f32.to(tl.float16)
        tl.store(HIST_ptr + hist_base + (H_HIST - 1) * HIST_DIM + o128, p_new_f16, mask=m93)
        if AOBS_BF16:
            tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + o128, p_new_f16.to(tl.bfloat16), mask=m93)
        else:
            tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + o128, p_new_f16.to(tl.float32), mask=m93)

        if OBS_ORI_HIST:
            o8 = tl.arange(0, 8)
            m6 = o8 < 6
            ori_f32 = tl.load(ANC_POST_ptr + w * ORI_STRIDE + ORI_OFF + o8, mask=m6, other=0.0).to(tl.float32)
            ori_f32 = tl.minimum(tl.maximum(ori_f32, -65000.0), 65000.0)
            ori_f16 = ori_f32.to(tl.float16)
            tl.store(HIST_ptr + hist_base + (H_HIST - 1) * HIST_DIM + 93 + o8, ori_f16, mask=m6)
            if AOBS_BF16:
                tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + 93 + o8, ori_f16.to(tl.bfloat16), mask=m6)
            else:
                tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + 93 + o8, ori_f16.to(tl.float32), mask=m6)

        # Write anchor feature slice (0D when deployable+obs_ori_hist, 6D or 13D otherwise)
        h_off = H_HIST * HIST_DIM
        if ANC_DIM > 0:
            o16 = tl.arange(0, 16)
            ma = o16 < ANC_DIM
            anc_v = tl.load(ANC_POST_ptr + w * ANC_STRIDE + ANC_OFF + o16, mask=ma, other=0.0).to(tl.float32)
            if AOBS_BF16:
                tl.store(AOBS_ptr + aobs_base + h_off + o16, anc_v.to(tl.bfloat16), mask=ma)
            else:
                tl.store(AOBS_ptr + aobs_base + h_off + o16, anc_v, mask=ma)

        # Write goal feature slice (always trailing GOAL_DIM so optional pi_body sits cleanly before goal)
        g_base = aobs_base + (AOBS_DIM - GOAL_DIM)
        for off in tl.static_range(0, GOAL_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            mg = idx < GOAL_DIM
            gv = tl.load(GOAL_POST_ptr + w * GOAL_DIM + idx, mask=mg, other=0.0)
            if AOBS_BF16:
                tl.store(AOBS_ptr + g_base + idx, gv.to(tl.bfloat16), mask=mg)
            else:
                tl.store(AOBS_ptr + g_base + idx, gv.to(tl.float32), mask=mg)


@triton.jit
def _ema_mark_valid_kernel(
    F_ptr,           # [W_stream] int32
    CEND_ptr,        # [W_stream] int32
    Q_ptr,           # [W_stream, 36] fp32
    QD_ptr,          # [W_stream, 35] fp32
    VALID_ptr,       # [W_stream] uint8 (out)
    HORIZON,
):
    w = tl.program_id(0)
    w64 = w.to(tl.int64)
    f = tl.load(F_ptr + w64)
    ce = tl.load(CEND_ptr + w64)
    if (f + HORIZON + 1) >= ce:
        tl.store(VALID_ptr + w64, tl.full((), 0, tl.uint8))
        return
    o64 = tl.arange(0, 64)
    m36 = o64 < 36
    m35 = o64 < 35
    qv = tl.load(Q_ptr + w64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
    vv = tl.load(QD_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float32)
    qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
    vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
    ok = (qb + vb) == 0
    tl.store(VALID_ptr + w64, tl.where(ok, 1, 0).to(tl.uint8))


@triton.jit
def _ema_prefix_compact_kernel(
    VALID_ptr,       # [W_stream] uint8
    COMPACT_ptr,     # [W_stream+1] int32
    N_VALID_ptr,     # [1] int32
    W_STREAM,
    BLOCK_W: tl.constexpr,
):
    running = tl.full((), 0, tl.int32)
    base = 0
    while base < W_STREAM:
        offs = base + tl.arange(0, BLOCK_W)
        m = offs < W_STREAM
        v = tl.where(m, (tl.load(VALID_ptr + offs.to(tl.int64), mask=m, other=0) != 0).to(tl.int32), 0)
        cs = tl.cumsum(v, axis=0)
        pos = (running + cs - 1).to(tl.int64)
        tl.store(COMPACT_ptr + pos, offs.to(tl.int32), mask=m & (v != 0))
        running = running + tl.sum(v, axis=0)
        base += BLOCK_W
    tl.store(N_VALID_ptr, running)


@triton.jit
def _ema_overwrite_bptt_kernel(
    COMPACT_ptr,     # [W_stream+1] int32
    N_VALID_ptr,     # [1] int32
    IS_ACT_ptr,      # [1] uint8
    RNG_STEP_ptr,    # [1] int32
    # Stream source buffers
    SQ_ptr,
    SQD_ptr,
    SF_ptr,
    SPA_ptr,
    SHIST_ptr,
    SFRESH_ptr,
    SWS_ptr,
    SAOBS_ptr,
    # Destination BPTT buffers (full [W, ...], writes at w_dst = (W - K) + i)
    DQ_ptr,
    DQD_ptr,
    DF_ptr,
    DPA_ptr,
    DHIST_ptr,
    DFRESH_ptr,
    DWS_ptr,
    DEP_ptr,
    DFRIC_ptr,
    DENC_ptr,
    DCOM_ptr,
    DAOBS_ptr,
    OVER_ptr,        # [W] uint8
    W_TOTAL,
    K_OVER,
    HIST_ELEMS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    REQUIRE_ACTIVE: tl.constexpr,
    HAS_WS: tl.constexpr,
    HAS_EP: tl.constexpr,
    HAS_FRIC: tl.constexpr,
    HAS_ENC: tl.constexpr,
    HAS_COM: tl.constexpr,
    HAS_AOBS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    w_dst = tl.program_id(0)
    w_dst64 = w_dst.to(tl.int64)
    start_w = W_TOTAL - K_OVER
    if w_dst < start_w:
        tl.store(OVER_ptr + w_dst64, tl.full((), 0, tl.uint8))
        return

    i = w_dst - start_w
    n_valid = tl.load(N_VALID_ptr)
    slot_ok = i < n_valid
    if REQUIRE_ACTIVE:
        slot_ok = slot_ok & (tl.load(IS_ACT_ptr) != 0)
    tl.store(OVER_ptr + w_dst64, tl.where(slot_ok, 1, 0).to(tl.uint8))
    if not slot_ok:
        return

    if n_valid < K_OVER:
        r = i
    else:
        rstep = tl.load(RNG_STEP_ptr).to(tl.int64)
        u = (i.to(tl.int64) * 747796405 + rstep * 2891336453 + 0x51F15E5D) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = ((u >> 16) ^ u) & 0xFFFFFFFF
        r = (u % n_valid.to(tl.int64)).to(tl.int32)

    src = tl.load(COMPACT_ptr + r.to(tl.int64)).to(tl.int64)

    o64 = tl.arange(0, 64)
    m36 = o64 < 36
    m35 = o64 < 35
    o32 = tl.arange(0, 32)
    m29 = o32 < 29

    tl.store(DQ_ptr + w_dst64 * 36 + o64, tl.load(SQ_ptr + src * 36 + o64, mask=m36, other=0.0).to(DQ_ptr.dtype.element_ty), mask=m36)
    tl.store(DQD_ptr + w_dst64 * 35 + o64, tl.load(SQD_ptr + src * 35 + o64, mask=m35, other=0.0).to(DQD_ptr.dtype.element_ty), mask=m35)
    tl.store(DF_ptr + w_dst64, tl.load(SF_ptr + src).to(DF_ptr.dtype.element_ty))
    tl.store(DPA_ptr + w_dst64 * 29 + o32, tl.load(SPA_ptr + src * 29 + o32, mask=m29, other=0.0).to(DPA_ptr.dtype.element_ty), mask=m29)
    tl.store(DFRESH_ptr + w_dst64, tl.load(SFRESH_ptr + src).to(DFRESH_ptr.dtype.element_ty))

    if HAS_WS:
        tl.store(DWS_ptr + w_dst64 * 35 + o64, tl.load(SWS_ptr + src * 35 + o64, mask=m35, other=0.0).to(DWS_ptr.dtype.element_ty), mask=m35)
    if HAS_EP:
        tl.store(DEP_ptr + w_dst64, tl.full((), 0, DEP_ptr.dtype.element_ty))
    if HAS_FRIC:
        tl.store(DFRIC_ptr + w_dst64, tl.full((), 1.0, DFRIC_ptr.dtype.element_ty))
    if HAS_ENC:
        tl.store(DENC_ptr + w_dst64 * 29 + o32, tl.zeros((32,), dtype=DENC_ptr.dtype.element_ty), mask=m29)
    if HAS_COM:
        o4 = tl.arange(0, 4)
        m3 = o4 < 3
        tl.store(DCOM_ptr + w_dst64 * 3 + o4, tl.zeros((4,), dtype=DCOM_ptr.dtype.element_ty), mask=m3)

    h_src = src * HIST_ELEMS
    h_dst = w_dst64 * HIST_ELEMS
    for off in tl.static_range(0, HIST_ELEMS, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        mh = idx < HIST_ELEMS
        hv = tl.load(SHIST_ptr + h_src + idx, mask=mh, other=0.0)
        tl.store(DHIST_ptr + h_dst + idx, hv.to(DHIST_ptr.dtype.element_ty), mask=mh)

    if HAS_AOBS:
        a_src = src * AOBS_DIM
        a_dst = w_dst64 * AOBS_DIM
        for off in tl.static_range(0, AOBS_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            ma = idx < AOBS_DIM
            av = tl.load(SAOBS_ptr + a_src + idx, mask=ma, other=0.0)
            tl.store(DAOBS_ptr + a_dst + idx, av.to(DAOBS_ptr.dtype.element_ty), mask=ma)


class RealPhysicsEMAStream:
    """Forward-only real-physics EMA deployment stream on GPU (< 100 MB VRAM, < 1 ms/iter).

    Maintains ``W_stream`` parallel worlds stepping exact ``G1CUDA`` physics with the
    deterministic EMA policy (ZERO DR, ZERO obs noise, frame-0 starts with ``is_fresh=1``,
    ``prev_a=0``) and provides a 100% CUDA-Graph-safe ``overwrite_bptt_starts(...)`` hook
    for mixing clean EMA deployment states directly into BPTT window starts.
    """

    def __init__(
        self,
        task: Any,
        *,
        width: int = 2048,
        steps_per_iter: int = 2,
        dt: float = 0.005,
        substeps: int = 4,
        max_iters: int = 12,
        floor_friction: float | None = None,
        train_floor_friction: float | None = None,
        model_path: str | Path | None = None,
        g1_model: str | Path | None = None,
        sc_bin: str | Path | None = None,
        sc_pinit_gap: float = 0.0,
        leg_separator: Any | None = None,
        residual_action: bool | None = None,
        action_range: float | None = None,
        action_prior_rho: float = 0.0,
        obs_applied_action: bool = False,
        obs_hist: int | None = None,
        goal_steps: int | None = None,
        anchor_pelvis: bool | None = None,
        obs_ori_hist: bool | None = None,
        goal_rel_pos_full6d: bool | None = None,
        priority_weights: torch.Tensor | None = None,
        priority_mix: float = 0.0,
        use_bf16_actor: bool = True,
        device: str | torch.device | None = None,
    ) -> None:
        self.task = task
        self.is_bones = bool(getattr(task, "is_bones", False))
        self.bones_lib = getattr(task, "bones_lib", None)
        self.device = torch.device(device if device is not None else task.device)
        dev = self.device

        self.width = int(width)
        if self.width <= 0:
            raise ValueError(f"width must be > 0, got {self.width}")
        self.steps_per_iter = max(int(steps_per_iter), 1)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.max_iters = int(max_iters)

        eff_fric = (
            float(train_floor_friction)
            if train_floor_friction is not None
            else (float(floor_friction) if floor_friction is not None else 1.0)
        )
        self.floor_friction = eff_fric
        eff_model = g1_model if g1_model is not None else model_path
        self.model_path = eff_model
        self.sc_bin = sc_bin
        self.sc_pinit_gap = float(sc_pinit_gap)

        self.residual_action = bool(task.residual_action if residual_action is None else residual_action)
        self.action_range = float(task.action_range if action_range is None else action_range)
        self.action_prior_rho = float(action_prior_rho)
        self.obs_applied_action = bool(obs_applied_action)
        self.obs_hist_len = int(task.obs_hist if obs_hist is None else obs_hist)
        self.goal_steps = int(task.goal_steps if goal_steps is None else goal_steps)
        self.actor_obs_mode = str(getattr(task, "actor_obs_mode", "deployable"))
        self.deployable = self.actor_obs_mode == "deployable"
        self.ori_mode = str(getattr(task, "ori_mode", "full6d"))
        self.anchor_pelvis = bool(
            getattr(task, "anchor_pelvis", False) if anchor_pelvis is None else anchor_pelvis
        )
        self.obs_ori_hist = bool(
            getattr(task, "obs_ori_hist", False) if obs_ori_hist is None else obs_ori_hist
        )
        self.goal_rel_pos_full6d = bool(
            getattr(task, "goal_rel_pos_full6d", False)
            if goal_rel_pos_full6d is None
            else goal_rel_pos_full6d
        )
        self.hist_frame_dim = (BM_PROPRIO_DIM + 6) if self.obs_ori_hist else BM_PROPRIO_DIM
        self.anc_a_dim = (0 if self.obs_ori_hist else 6) if self.deployable else (BM_ANCHOR_DIM + BM_ROOT_ERR_DIM)
        self.use_pi_body = bool(getattr(task, "use_pi_body", False))
        self.pi_body_dim = PI_BODY_DIM if self.use_pi_body else 0
        self.prop_off = (self.obs_hist_len - 1) * self.hist_frame_dim
        self.pi_off = self.obs_hist_len * self.hist_frame_dim + self.anc_a_dim
        self.goal_frame_dim = 73 if self.goal_rel_pos_full6d else 68
        self.goal_dim = self.goal_steps * self.goal_frame_dim
        self.aobs_dim = int(self.obs_hist_len * self.hist_frame_dim + self.anc_a_dim + self.pi_body_dim + self.goal_dim)
        if hasattr(task, "actor_obs_dim") and int(task.actor_obs_dim) != self.aobs_dim:
            raise ValueError(
                f"Stream aobs_dim={self.aobs_dim} != task.actor_obs_dim={int(task.actor_obs_dim)}"
            )
        self.use_bf16_actor = bool(use_bf16_actor)
        self._engine_supports_anchor_pelvis = (
            "anchor_pelvis" in inspect.signature(G1TaskEngine.__init__).parameters
        )
        self._need_pelvis_ori_fallback = bool(self.anchor_pelvis and (not self._engine_supports_anchor_pelvis))

        # Lightweight forward-only G1TaskEngine (max_horizon=0, minimal mclip scratch -> ~5 MB VRAM!)
        self._sim_kw: dict[str, Any] = dict(
            max_horizon=0,
            substeps=self.substeps,
            dt=self.dt,
            max_iterations=self.max_iters,
            solver_tol=1e-4,
            floor_friction=self.floor_friction,
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=dev,
            model_path=eff_model,
            residual_action=self.residual_action,
            action_rate_setpoint=True,
            tp_w=0.0,
            fwd_wpb=2,
            max_mclip_rows=32,
        )
        if self._engine_supports_anchor_pelvis:
            self._sim_kw["anchor_pelvis"] = self.anchor_pelvis
        self.sim = G1TaskEngine(self.width, **self._sim_kw)
        with torch.enable_grad():
            self.sim.warmup()

        self.alpha = self.sim.action_scale.to(dev).float()
        self.q0 = self.sim.q0.to(dev).float()
        self.ctrl_lo = self.sim.ctrl_lo.to(dev).float()
        self.ctrl_hi = self.sim.ctrl_hi.to(dev).float()
        self._prior_vel_coeff_act = (
            (self.action_prior_rho * KD_OVER_KP_G1) / (self.alpha * max(self.action_range, 1e-8))
        ).contiguous()

        # Optional P_init capsule leg separator using sc_bin (matching evaluation / training starts)
        if leg_separator is not None:
            self.leg_separator = leg_separator
        elif self.sc_pinit_gap > 0.0:
            from gsac.native_capsule_sc import NativeCapsuleLegSeparator as G1LegSeparator

            self.leg_separator = G1LegSeparator(
                self.ctrl_lo,
                self.ctrl_hi,
                dev,
                gap=self.sc_pinit_gap,
                bin_path=self.sc_bin,
            )
        else:
            self.leg_separator = None

        # Clip metadata & 1 / clip_len sampling CDF (float64 for zero precision bias on 129k+ clips!)
        if self.is_bones and self.bones_lib is not None:
            self.n_clips = int(self.bones_lib.n_clips)
            self.starts_i32 = self.bones_lib.starts_i32.to(dev).contiguous()
            self.lengths_i32 = self.bones_lib.lengths_i32.to(dev).contiguous()
            self.clip_end_i32 = self.bones_lib.clip_end_i32.to(dev).contiguous()
            self.ref_last_i32 = self.bones_lib.last_i32.to(dev).contiguous()
        else:
            starts_np = np.asarray(task.starts_np, dtype=np.int32)
            lengths_np = np.asarray(task.lengths_np, dtype=np.int32)
            self.n_clips = int(len(starts_np))
            self.starts_i32 = torch.from_numpy(starts_np).to(dev).contiguous()
            self.lengths_i32 = torch.from_numpy(lengths_np).to(dev).contiguous()
            self.clip_end_i32 = (self.starts_i32 + self.lengths_i32 - 1).contiguous()
            self.ref_last_i32 = task.ref_last_i32.to(dev).contiguous()

        inv_len = 1.0 / self.lengths_i32.to(torch.float64).clamp_min(1.0)
        self.base_clip_probs = (inv_len / inv_len.sum().clamp_min(1e-30)).contiguous()
        self.clip_cdf = torch.empty((self.n_clips,), dtype=torch.float64, device=dev)
        self.priority_mix = float(min(max(priority_mix, 0.0), 1.0))
        self.set_clip_priority(priority_weights, self.priority_mix)

        # Live stream state buffers on GPU (fp16 obs_hist keeps total VRAM well under 100 MB!)
        W = self.width
        self.q = torch.zeros((W, G1_NQ), dtype=torch.float32, device=dev)
        self.qd = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        self.v = self.qd  # alias matching G1CUDA naming
        self.ws = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        self.frame = torch.zeros((W,), dtype=torch.int32, device=dev)
        self.clip_id = torch.zeros((W,), dtype=torch.int32, device=dev)
        self.clip_end = torch.zeros((W,), dtype=torch.int32, device=dev)
        self.prev_a = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        self.obs_hist = torch.zeros((W, self.obs_hist_len, self.hist_frame_dim), dtype=torch.float16, device=dev)
        self.is_fresh = torch.ones((W,), dtype=torch.uint8, device=dev)
        self.aobs_dtype = torch.bfloat16 if self.use_bf16_actor else torch.float32
        self.aobs = torch.zeros((W, self.aobs_dim), dtype=self.aobs_dtype, device=dev)

        # Fixed-address zero-DR / zero-noise constant buffers
        self._ones_fric = torch.ones((W,), dtype=torch.float32, device=dev)
        self._zeros_com = torch.zeros((W, 3), dtype=torch.float32, device=dev)
        self._zeros_enc = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        self._zeros_pa = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        self._zeros_eps = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        self._zeros_u8 = torch.zeros((W,), dtype=torch.uint8, device=dev)
        self._idx_cur = torch.arange(W, dtype=torch.int32, device=dev)
        self._idx_prev = torch.arange(W, 2 * W, dtype=torch.int32, device=dev)

        # Fixed-address actor & V5 forward scratch (zero allocation per step!)
        self._aobs_norm_buf = torch.empty((W, self.aobs_dim), dtype=self.aobs_dtype, device=dev)
        self._act_raw = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        self._act_exec = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        self._a_nm_post = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        self._ctrl_post = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)
        self._f_post = torch.empty((W,), dtype=torch.int32, device=dev)
        self._q_post = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        self._qd_post = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        self._ws_post = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        self._rew_post = torch.empty((W,), dtype=torch.float32, device=dev)
        self._term_post = torch.empty((W,), dtype=torch.float32, device=dev)
        self._prop_post = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self._anc_post = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self._rerr_post = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self._goal_post = torch.empty((W, self.goal_dim), dtype=self.aobs_dtype, device=dev)
        self._anc_a_post = (
            torch.empty((W, max(self.anc_a_dim, 6)), dtype=torch.float32, device=dev)
            if ((not self.deployable) or self.ori_mode == "tilt_only" or self._need_pelvis_ori_fallback)
            else None
        )

        # Pre-sampled frame-0 reset pool scratch
        self._rst_q = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        self._rst_qd = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        self._rst_frame = torch.empty((W,), dtype=torch.int32, device=dev)
        self._rst_clip = torch.empty((W,), dtype=torch.int32, device=dev)
        self._rst_cend = torch.empty((W,), dtype=torch.int32, device=dev)
        self._rst_prop_f32 = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self._rst_prop_f16 = torch.empty((W, self.hist_frame_dim), dtype=torch.float16, device=dev)
        self._rst_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self._rst_rerr = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self._rst_goal = torch.empty((W, self.goal_dim), dtype=self.aobs_dtype, device=dev)
        self._rst_aobs = torch.empty((W, self.aobs_dim), dtype=self.aobs_dtype, device=dev)

        # On-the-fly BONES FK materialization workspace (only when is_bones=True)
        if self.is_bones and self.bones_lib is not None:
            self._m_qpos_2w = torch.empty((2 * W, G1_NQ), dtype=torch.float32, device=dev)
            self._m_bpos = torch.empty((W, 14, 3), dtype=torch.float32, device=dev)
            self._m_bquat = torch.empty((W, 14, 4), dtype=torch.float32, device=dev)
            self._m_blin = torch.empty((W, 14, 3), dtype=torch.float32, device=dev)
            self._m_bang = torch.empty((W, 14, 3), dtype=torch.float32, device=dev)
        else:
            self._m_qpos_2w = None
            self._m_bpos = None
            self._m_bquat = None
            self._m_blin = None
            self._m_bang = None

        # Fixed-address GPU compaction scratch for CUDA-Graph-safe overwrite_bptt_starts
        self._compact_idx = torch.zeros((W + 1,), dtype=torch.int64, device=dev)
        self._compact_idx_i32 = torch.zeros((W + 1,), dtype=torch.int32, device=dev)
        self._valid_u8 = torch.zeros((W,), dtype=torch.uint8, device=dev)
        self._n_valid_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._over_rng_step = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._overwritten_cache: dict[int, torch.Tensor] = {}
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._stream_iota = torch.arange(W, dtype=torch.int64, device=dev)
        self._spare_slot_vec = torch.full((W,), W, dtype=torch.int64, device=dev)
        self._iota_k_cache: dict[int, torch.Tensor] = {}

        # Status & zero-sync counters
        self.active = False
        self.is_active_t = torch.zeros((1,), dtype=torch.bool, device=dev)
        self.done_count_t = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.fail_count_t = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.total_steps = 0

        # Internal cached CUDA graphs for standalone step() & _refresh_reset_pool() calls (zero eager launch tax!)
        self._step_graph_plain: torch.cuda.CUDAGraph | None = None
        self._step_graph_refresh: torch.cuda.CUDAGraph | None = None
        self._step_graph_key: tuple[Any, ...] | None = None
        self._refresh_pool_graph: torch.cuda.CUDAGraph | None = None

        # Initialize all stream worlds to clean frame-0 clip starts & prefill initial reset pool
        self.reset_all()
        self._refresh_reset_pool_eager()
        self._step_calls = 0

    @torch.no_grad()
    def set_clip_priority(
        self,
        priority_weights: torch.Tensor | None = None,
        priority_mix: float | None = None,
    ) -> None:
        """Update clip sampling CDF in-place: `(1 - mix) * (1 / clip_len) + mix * priority_probs`."""
        if priority_mix is not None:
            self.priority_mix = float(min(max(priority_mix, 0.0), 1.0))
        if priority_weights is None or self.priority_mix <= 0.0:
            probs = self.base_clip_probs
        else:
            pw = priority_weights.to(device=self.device, dtype=torch.float64).clamp_min(0.0)
            if pw.shape != (self.n_clips,):
                raise ValueError(f"priority_weights must have shape ({self.n_clips},), got {tuple(pw.shape)}")
            s = pw.sum()
            if float(s.item()) > 0.0:
                p_norm = pw / s
                probs = (1.0 - self.priority_mix) * self.base_clip_probs + self.priority_mix * p_norm
            else:
                probs = self.base_clip_probs
        torch.cumsum(probs, dim=0, out=self.clip_cdf)
        self.clip_cdf.div_(self.clip_cdf[-1].clamp_min(1e-30))
        self.clip_cdf[-1].fill_(1.0)

    @torch.no_grad()
    def set_active(self, active: bool) -> None:
        """Toggle device-side active flag in-place (zero CUDA-graph recapture)."""
        self.active = bool(active)
        self.is_active_t.fill_(self.active)

    @torch.no_grad()
    def switch_physics(self, dt: float, substeps: int, max_iters: int) -> None:
        """Rebuild forward-only G1TaskEngine for Stage-2 physics (dt, substeps, max_iters) & drop cached graphs."""
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.max_iters = int(max_iters)
        self._sim_kw["dt"] = self.dt
        self._sim_kw["substeps"] = self.substeps
        self._sim_kw["max_iterations"] = self.max_iters
        self.sim = G1TaskEngine(self.width, **self._sim_kw)
        with torch.enable_grad():
            self.sim.warmup()
        self._step_graph_plain = None
        self._step_graph_refresh = None
        self._step_graph_key = None
        self._refresh_pool_graph = None

    @torch.no_grad()
    def _gather_goal_into(self, frames_i32: torch.Tensor, out_goal: torch.Tensor) -> None:
        if self.goal_rel_pos_full6d:
            self.task.actor_goal_ref_into(frames_i32, out_goal)
            return
        if getattr(self.task, "has_sparse_goal_offsets", False):
            self.task.goal_ref_into(frames_i32, out_goal)
            return
        if self.is_bones and self.bones_lib is not None:
            if out_goal.dtype == torch.bfloat16:
                self.bones_lib.materialize(
                    frames_i32,
                    goal_steps=self.goal_steps,
                    out_goal_bf16=out_goal,
                    engine=self.sim,
                )
            else:
                self.bones_lib.materialize(
                    frames_i32,
                    goal_steps=self.goal_steps,
                    out_goal_f32=out_goal,
                    engine=self.sim,
                )
        else:
            out_goal.copy_(self.task.goal_ref(frames_i32.long()))

    @torch.no_grad()
    def _build_frame0_pool(
        self,
        clip_ids: torch.Tensor,
        out_q: torch.Tensor,
        out_qd: torch.Tensor,
        out_frame: torch.Tensor,
        out_clip: torch.Tensor,
        out_cend: torch.Tensor,
        out_prop_f16: torch.Tensor,
        out_aobs: torch.Tensor,
    ) -> None:
        """Populate a full batch of exact frame-0 clip starts (`is_fresh=1, prev_a=0, ws=0`)."""
        W = self.width
        dev = self.device
        c_i64 = clip_ids.long()
        f0 = self.starts_i32[c_i64]
        out_frame.copy_(f0)
        out_clip.copy_(clip_ids.to(torch.int32))
        out_cend.copy_(self.clip_end_i32[c_i64])

        tcfg = self.sim._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        if self.is_bones and self.bones_lib is not None:
            assert (
                self._m_qpos_2w is not None
                and self._m_bpos is not None
                and self._m_bquat is not None
                and self._m_blin is not None
                and self._m_bang is not None
            )
            qp = self._m_qpos_2w[:W]
            has_custom_goal = bool(getattr(self.task, "has_sparse_goal_offsets", False)) or self.goal_rel_pos_full6d
            mat_kw: dict[str, Any] = dict(
                goal_steps=0 if has_custom_goal else self.goal_steps,
                out_qpos=qp,
                out_qvel=out_qd,
                out_bpos=self._m_bpos,
                out_bquat=self._m_bquat,
                out_blin=self._m_blin,
                out_bang=self._m_bang,
                engine=self.sim,
            )
            if not has_custom_goal:
                if self._rst_goal.dtype == torch.bfloat16:
                    mat_kw["out_goal_bf16"] = self._rst_goal
                else:
                    mat_kw["out_goal_f32"] = self._rst_goal
            self.bones_lib.materialize(out_frame, **mat_kw)
            if has_custom_goal:
                self.task.actor_goal_ref_into(out_frame, self._rst_goal)
            out_q.copy_(qp)
            if self.leg_separator is not None:
                self.leg_separator.separate_inplace(out_q)
            rq_p = _ptr(qp)
            rbp_p = _ptr(self._m_bpos)
            rbq_p = _ptr(self._m_bquat)
            rbl_p = _ptr(self._m_blin)
            rba_p = _ptr(self._m_bang)
            idx_p = _ptr(self._idx_cur)
        else:
            f0_l = out_frame.long()
            out_q.copy_(self.task.ref_qpos_xyzw[f0_l])
            out_qd.copy_(self.task.ref_qvel[f0_l])
            if self.leg_separator is not None:
                self.leg_separator.separate_inplace(out_q)
            if self.goal_rel_pos_full6d:
                self.task.actor_goal_ref_into(out_frame, self._rst_goal)
            else:
                self._rst_goal.copy_(self.task.goal_ref(f0_l))
            rq_p = _ptr(self.task.ref_qpos_xyzw)
            rbp_p = _ptr(self.task.ref_body_pos)
            rbq_p = _ptr(self.task.ref_body_quat)
            rbl_p = _ptr(self.task.ref_body_lin)
            rba_p = _ptr(self.task.ref_body_ang)
            idx_p = _ptr(out_frame)

        rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg),
            W,
            0,
            _ptr(out_q),
            _ptr(out_qd),
            _ptr(self._zeros_pa),
            _ptr(self._zeros_pa),
            _ptr(self._zeros_enc),
            rq_p,
            rbp_p,
            rbq_p,
            rbl_p,
            rba_p,
            idx_p,
            idx_p,
            _ptr(self._zeros_u8),
            _ptr(self._rew_post),
            _ptr(self._term_post),
            _ptr(self._rst_prop_f32),
            _ptr(self._rst_anc),
            _ptr(self._rst_rerr),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            st,
        )
        if rc != 0:
            raise RuntimeError(f"RealPhysicsEMAStream frame0 kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")

        if self.ori_mode == "tilt_only":
            ori6 = self.task.compute_tilt_ori6d(out_q, out_frame.long())
        elif self._need_pelvis_ori_fallback:
            ori6 = self.task.compute_pelvis_ori6d(out_q, out_frame.long())
        else:
            ori6 = self._rst_anc[:, 3:9]

        if self.obs_ori_hist:
            out_prop_f16[:, :BM_PROPRIO_DIM].copy_(self._rst_prop_f32.clamp(-65000.0, 65000.0).to(torch.float16))
            out_prop_f16[:, BM_PROPRIO_DIM:].copy_(ori6.clamp(-65000.0, 65000.0).to(torch.float16))
        else:
            out_prop_f16.copy_(self._rst_prop_f32.clamp(-65000.0, 65000.0).to(torch.float16))
        h_off = self.obs_hist_len * self.hist_frame_dim
        p_aobs = out_prop_f16.to(out_aobs.dtype)
        out_aobs[:, :h_off].copy_(p_aobs.unsqueeze(1).expand(W, self.obs_hist_len, self.hist_frame_dim).reshape(W, h_off))
        if self.deployable:
            if not self.obs_ori_hist:
                out_aobs[:, h_off : h_off + 6].copy_(ori6)
        else:
            out_aobs[:, h_off : h_off + BM_ANCHOR_DIM].copy_(self._rst_anc)
            if self._need_pelvis_ori_fallback:
                out_aobs[:, h_off + 3 : h_off + 9].copy_(ori6)
            out_aobs[:, h_off + BM_ANCHOR_DIM : h_off + self.anc_a_dim].copy_(self._rst_rerr)
        out_aobs[:, self.aobs_dim - self.goal_dim :].copy_(self._rst_goal)
        if self.use_pi_body:
            launch_pi_body_fwd(
                self.sim,
                out_aobs,
                out_frame,
                self.ref_last_i32,
                prop_off=self.prop_off,
                pi_off=self.pi_off,
                bones_ref=self.bones_lib.ref if (self.is_bones and self.bones_lib is not None) else None,
                bones_is_fp16=bool(self.bones_lib.is_fp16) if (self.is_bones and self.bones_lib is not None) else True,
                ref_qpos_xyzw=None if (self.is_bones and self.bones_lib is not None) else self.task.ref_qpos_xyzw,
                ref_qvel=None if (self.is_bones and self.bones_lib is not None) else self.task.ref_qvel,
            )

    @torch.no_grad()
    def _sample_clip_ids(self, n: int) -> torch.Tensor:
        u = torch.rand((n,), dtype=torch.float64, device=self.device) * (1.0 - 1e-12)
        return torch.searchsorted(self.clip_cdf, u, right=True).clamp(0, self.n_clips - 1).to(torch.int32)

    @torch.no_grad()
    def _refresh_reset_pool_eager(self) -> None:
        c_ids = self._sample_clip_ids(self.width)
        self._build_frame0_pool(
            c_ids,
            self._rst_q,
            self._rst_qd,
            self._rst_frame,
            self._rst_clip,
            self._rst_cend,
            self._rst_prop_f16,
            self._rst_aobs,
        )

    @torch.no_grad()
    def _refresh_reset_pool(self) -> None:
        if self.device.type != "cuda" or torch.cuda.is_current_stream_capturing():
            self._refresh_reset_pool_eager()
            return
        if self._refresh_pool_graph is None:
            dev = self.device
            rng_st = torch.cuda.get_rng_state(dev)
            s_wu = torch.cuda.Stream(device=dev)
            s_wu.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_wu):
                self._refresh_reset_pool_eager()
            torch.cuda.current_stream(dev).wait_stream(s_wu)
            torch.cuda.synchronize(dev)
            torch.cuda.set_rng_state(rng_st, dev)
            g_ref = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ref):
                self._refresh_reset_pool_eager()
            torch.cuda.synchronize(dev)
            self._refresh_pool_graph = g_ref
        self._refresh_pool_graph.replay()

    @torch.no_grad()
    def reset_all(self, clip_ids: torch.Tensor | None = None) -> None:
        """Reset all `W_stream` worlds to exact frame 0 (`is_fresh=1, prev_a=0, ws=0`, tiled fp16 `obs_hist`)."""
        c_ids = (
            self._sample_clip_ids(self.width)
            if clip_ids is None
            else clip_ids.to(device=self.device, dtype=torch.int32).reshape(self.width)
        )
        self._build_frame0_pool(
            c_ids,
            self.q,
            self.qd,
            self.frame,
            self.clip_id,
            self.clip_end,
            self._rst_prop_f16,
            self.aobs,
        )
        self.ws.zero_()
        self.prev_a.zero_()
        self.is_fresh.fill_(1)
        self.obs_hist.copy_(self._rst_prop_f16.unsqueeze(1).expand(self.width, self.obs_hist_len, self.hist_frame_dim))

    @torch.no_grad()
    def _eval_fast_actor_det(
        self,
        fast_actor: Any,
        aobs: torch.Tensor,
        out_act: torch.Tensor,
        *,
        use_ema: bool = True,
        obs_norm: Any | None = None,
    ) -> None:
        """Fused BF16 Tensor-Core deterministic forward directly on FastActor's EMA (or online) shadows."""
        if getattr(fast_actor, "use_sym_fast_gemm", False):
            eff_norm = fast_actor.obs_norm if fast_actor.obs_norm is not None else obs_norm
            fast_actor.eval_det_in_place(aobs, out_act, use_ema=use_ema, obs_norm_override=eff_norm, slot=101)
            return
        b = int(aobs.shape[0])
        ws = fast_actor.get_workspace(b, slot=101)
        use_tgt = bool(use_ema and fast_actor.pack.has_target)
        w32 = fast_actor.pack.tgt_views_fp32 if use_tgt else fast_actor.pack.param_views_fp32
        w16 = fast_actor.pack.tgt_views_bf16 if use_tgt else fast_actor.pack.param_views_bf16
        eff_norm = fast_actor.obs_norm if fast_actor.obs_norm is not None else obs_norm

        if fast_actor.has_goal_enc:
            if fast_actor.goal_norm is not None:
                obs_p = aobs[:, : fast_actor.prop_dim].contiguous()
                obs_g = aobs[:, fast_actor.prop_dim :].contiguous()
                if eff_norm is not None:
                    eff_norm.apply_fwd(obs_p, ws.prop_norm_buf)
                else:
                    ws.prop_norm_buf.copy_(obs_p.to(torch.bfloat16))
                fast_actor.goal_norm.apply_fwd(obs_g, ws.g_x_in)
                ws.x_in[:, : fast_actor.prop_dim].copy_(ws.prop_norm_buf)
            else:
                if eff_norm is not None:
                    eff_norm.apply_fwd(aobs, ws.x_raw_norm)
                else:
                    ws.x_raw_norm.copy_(aobs.to(torch.bfloat16))
                ws.x_in[:, : fast_actor.prop_dim].copy_(ws.x_raw_norm[:, : fast_actor.prop_dim])
                ws.g_x_in.copy_(ws.x_raw_norm[:, fast_actor.prop_dim :])

            if fast_actor.emb_is_rms:
                unit_rms_fwd(ws.g_x_in, w32[fast_actor._i_ge_in_w], ws.g_in_ln, ws.g_in_r)
            else:
                unit_ln_fwd(
                    ws.g_x_in,
                    w32[fast_actor._i_ge_in_w],
                    w32[fast_actor._i_ge_in_b],
                    ws.g_in_ln,
                    ws.g_in_m,
                    ws.g_in_r,
                    act_silu=False,
                )
            h_ge = ws.g_in_ln
            for i, ge in enumerate(fast_actor._ge_idx):
                torch.mm(h_ge, w16[ge["w"]].t(), out=ws.g_z[i])
                unit_ln_fwd(
                    ws.g_z[i],
                    w32[ge["ln_w"]],
                    w32[ge["ln_b"]],
                    ws.g_a[i],
                    ws.g_m[i],
                    ws.g_r[i],
                    act_silu=True,
                )
                h_ge = ws.g_a[i]
            torch.mm(h_ge, w16[fast_actor._i_ge_out_w].t(), out=ws.z_raw)
            _goal_tanh_fwd_kernel[(b,)](
                ws.z_raw,
                w32[fast_actor._i_ge_out_b],
                ws.z_fp32,
                ws.x_in,
                fast_actor.goal_enc_dim,
                fast_actor.prop_dim,
                fast_actor.trunk_in_dim,
                BLOCK_Z=fast_actor._block_z,
                num_warps=2,
            )
            x_in_t = ws.x_in
        else:
            if eff_norm is not None:
                eff_norm.apply_fwd(aobs, ws.x_in)
                x_in_t = ws.x_in
            elif aobs.dtype == torch.bfloat16:
                x_in_t = aobs
            else:
                ws.x_in.copy_(aobs.to(torch.bfloat16))
                x_in_t = ws.x_in

        if fast_actor.emb_is_rms:
            unit_rms_fwd(x_in_t, w32[fast_actor._i_emb_ln_w], ws.x_ln, ws.emb_r)
        else:
            unit_ln_fwd(
                x_in_t,
                w32[fast_actor._i_emb_ln_w],
                w32[fast_actor._i_emb_ln_b],
                ws.x_ln,
                ws.emb_m,
                ws.emb_r,
                act_silu=False,
            )

        if fast_actor.is_pyramid:
            torch.mm(ws.x_ln, w16[fast_actor._i_emb_w].t(), out=ws.p_z[0])
            unit_ln_fwd(
                ws.p_z[0],
                w32[fast_actor._i_emb_act_ln_w],
                w32[fast_actor._i_emb_act_ln_b],
                ws.p_a[0],
                ws.p_m[0],
                ws.p_r[0],
                act_silu=True,
            )
            for k, pi in enumerate(fast_actor._pyr_idx):
                torch.mm(ws.p_a[k], w16[pi["w"]].t(), out=ws.p_z[k + 1])
                unit_ln_fwd(
                    ws.p_z[k + 1],
                    w32[pi["ln_w"]],
                    w32[pi["ln_b"]],
                    ws.p_a[k + 1],
                    ws.p_m[k + 1],
                    ws.p_r[k + 1],
                    act_silu=True,
                )
            h_trunk_out = ws.p_a[-1]
        else:
            torch.mm(ws.x_ln, w16[fast_actor._i_emb_w].t(), out=ws.h_in[0])
            for k in range(fast_actor.n_blocks):
                bi = fast_actor._blk_idx[k]
                torch.mm(ws.h_in[k], w16[bi["w1"]].t(), out=ws.z1[k])
                unit_ln_fwd(
                    ws.z1[k],
                    w32[bi["ln1_w"]],
                    w32[bi["ln1_b"]],
                    ws.a1[k],
                    ws.m1[k],
                    ws.r1[k],
                    act_silu=True,
                )
                torch.mm(ws.a1[k], w16[bi["w2"]].t(), out=ws.z2[k])
                unit_ln_fwd(
                    ws.z2[k],
                    w32[bi["ln2_w"]],
                    w32[bi["ln2_b"]],
                    ws.h_in[k + 1],
                    ws.m2[k],
                    ws.r2[k],
                    act_silu=True,
                    res=ws.h_in[k],
                )
            h_trunk_out = ws.h_in[fast_actor.n_blocks]

        unit_rms_fwd(h_trunk_out, w32[fast_actor._i_post_w], ws.h_post, ws.post_r)
        torch.mm(ws.h_post, w16[fast_actor._i_mean_w].t(), out=ws.mraw)

        if fast_actor.action_head_beta != 0.0:
            act_v, _ = hybrid_policy_head_fwd(
                ws.mraw,
                ws.mraw,
                w32[fast_actor._i_mean_b],
                w32[fast_actor._i_std_b],
                self._zeros_eps,
                out_act,
                ws.logp,
                ws.raw_a,
                ws.lstd,
                ws.th,
                mean_scale=fast_actor.mean_scale,
                std_scale=fast_actor.std_scale,
                log_std_min=fast_actor.log_std_min,
                log_std_max=fast_actor.log_std_max,
                beta=fast_actor.action_head_beta,
                deterministic=True,
            )
            if act_v is not out_act:
                out_act.copy_(act_v)
        else:
            _policy_head_fwd_kernel[(b,)](
                ws.mraw,
                ws.mraw,
                w32[fast_actor._i_mean_b],
                w32[fast_actor._i_std_b],
                self._zeros_eps,
                out_act,
                ws.logp,
                ws.raw_a,
                ws.lstd,
                ws.th,
                fast_actor.a_dim,
                fast_actor.mean_scale,
                fast_actor.std_scale,
                fast_actor.log_std_min,
                fast_actor.log_std_max,
                DETERMINISTIC=True,
                BLOCK_A=fast_actor._block_a,
                num_warps=2,
            )

    @torch.no_grad()
    def _step_once(
        self,
        actor_mod: Any,
        obs_norm: Any | None = None,
        *,
        track_counts: bool = True,
        use_ema: bool = True,
    ) -> None:
        """Advance all `W_stream` worlds by 1 exact real-physics step (zero alloc, zero host sync!)."""
        W = self.width
        dev = self.device
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        # 1. Deterministic EMA actor forward (zero noise!)
        if hasattr(actor_mod, "pack") and hasattr(actor_mod, "_trunk_fwd"):
            self._eval_fast_actor_det(
                actor_mod, self.aobs, self._act_raw, use_ema=use_ema, obs_norm=obs_norm
            )
        else:
            if obs_norm is not None:
                obs_norm.apply_fwd(self.aobs, self._aobs_norm_buf)
                aobs_in = self._aobs_norm_buf
            else:
                aobs_in = self.aobs

            if hasattr(actor_mod, "explore_in_place"):
                actor_mod.explore_in_place(
                    aobs_in, self._act_raw, deterministic=True, use_amp=self.use_bf16_actor
                )
            else:
                out_a = actor_mod(aobs_in)
                self._act_raw.copy_(out_a.float())

        if self.action_prior_rho != 0.0:
            f_n_prior = torch.minimum(self.frame + 1, self.clip_end)
            if self.is_bones and self.bones_lib is not None:
                ref_qd_p = self.bones_lib.ref[f_n_prior.long(), 42:71].float()
            else:
                ref_qd_p = self.task.ref_qvel[f_n_prior.long(), 6:35]
            torch.add(self._act_raw, ref_qd_p * self._prior_vel_coeff_act.unsqueeze(0), out=self._act_exec)
            act_in = self._act_exec
        else:
            act_in = self._act_raw

        # 2. Single-ABI fused forward-only physics + kinematics + BM obs (NO tape!)
        scfg = self.sim._make_sim_cfg(W, record_tape=False)
        tcfg = self.sim._make_task_cfg()
        if self.is_bones and self.bones_lib is not None:
            assert (
                self._m_qpos_2w is not None
                and self._m_bpos is not None
                and self._m_bquat is not None
                and self._m_blin is not None
                and self._m_bang is not None
            )
            rc = self.sim._lib.g1_launch_bones_step_kin_bm_v5_fwd(
                ctypes.byref(scfg),
                ctypes.byref(tcfg),
                0,
                int(self.residual_action),
                float(self.action_range),
                int(self.bones_lib.is_fp16),
                _ptr(act_in),
                _ptr(self.q),
                _ptr(self.qd),
                _ptr(self.ws),
                _ptr(self.prev_a),
                _ptr(self._ones_fric),
                _ptr(self._zeros_com),
                _ptr(self._zeros_enc),
                _ptr(self.bones_lib.ref),
                _ptr(self.ref_last_i32),
                _ptr(self.frame),
                _ptr(self.is_fresh),
                _ptr(self._idx_cur),
                _ptr(self._idx_prev),
                _ptr(self._m_qpos_2w),
                _ptr(self._m_bpos),
                _ptr(self._m_bquat),
                _ptr(self._m_blin),
                _ptr(self._m_bang),
                0,
                ctypes.c_void_p(0),
                int(self.sim.fwd_wpb),
                _ptr(self._a_nm_post),
                _ptr(self._ctrl_post),
                _ptr(self._f_post),
                _ptr(self._q_post),
                _ptr(self._qd_post),
                _ptr(self._ws_post),
                _ptr(self._rew_post),
                _ptr(self._term_post),
                _ptr(self._prop_post),
                _ptr(self._anc_post),
                _ptr(self._rerr_post),
                ctypes.c_void_p(0),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"RealPhysicsEMAStream bones_step_kin_bm_v5_fwd failed ({rc})")
        else:
            rc = self.sim._lib.g1_launch_step_kin_bm_indexed_v5_fwd(
                ctypes.byref(scfg),
                ctypes.byref(tcfg),
                0,
                int(self.residual_action),
                float(self.action_range),
                _ptr(act_in),
                _ptr(self.q),
                _ptr(self.qd),
                _ptr(self.ws),
                _ptr(self.prev_a),
                _ptr(self._ones_fric),
                _ptr(self._zeros_com),
                _ptr(self._zeros_enc),
                _ptr(self.task.ref_qpos_xyzw),
                _ptr(self.task.ref_body_pos),
                _ptr(self.task.ref_body_quat),
                _ptr(self.task.ref_body_lin),
                _ptr(self.task.ref_body_ang),
                _ptr(self.ref_last_i32),
                _ptr(self.frame),
                _ptr(self.is_fresh),
                0,
                ctypes.c_void_p(0),
                int(self.sim.fwd_wpb),
                _ptr(self._a_nm_post),
                _ptr(self._ctrl_post),
                _ptr(self._f_post),
                _ptr(self._q_post),
                _ptr(self._qd_post),
                _ptr(self._ws_post),
                _ptr(self._rew_post),
                _ptr(self._term_post),
                _ptr(self._prop_post),
                _ptr(self._anc_post),
                _ptr(self._rerr_post),
                ctypes.c_void_p(0),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"RealPhysicsEMAStream step_kin_bm_indexed_v5_fwd failed ({rc})")

        # Optional applied-action override for obs_hist / prev_a (matching NablaPO obs_applied_action=true)
        if self.obs_applied_action:
            if self.residual_action:
                if self.is_bones and self.bones_lib is not None:
                    assert self._m_qpos_2w is not None
                    base_q = self._m_qpos_2w[:W, 7:36]
                else:
                    base_q = self.task.ref_qpos_xyzw[self._f_post.long(), 7:36]
            else:
                base_q = self.q0.unsqueeze(0)
            torch.div(self._ctrl_post - base_q, self.alpha.unsqueeze(0), out=self._a_nm_post)
            self._prop_post[:, 64:93].copy_(self._a_nm_post)

        # 3. Goal features for post frame
        self._gather_goal_into(self._f_post, self._goal_post)

        # Anchor slice setup
        if self.deployable and self.ori_mode == "full6d" and (not self._need_pelvis_ori_fallback):
            anc_ptr = self._anc_post
            anc_stride = BM_ANCHOR_DIM
            anc_off = 3
            ori_stride = BM_ANCHOR_DIM
            ori_off = 3
        elif self.deployable and (self.ori_mode == "tilt_only" or self._need_pelvis_ori_fallback):
            assert self._anc_a_post is not None
            if self.ori_mode == "tilt_only":
                self._anc_a_post[:, :6].copy_(self.task.compute_tilt_ori6d(self._q_post, self._f_post.long()))
            else:
                self._anc_a_post[:, :6].copy_(self.task.compute_pelvis_ori6d(self._q_post, self._f_post.long()))
            anc_ptr = self._anc_a_post
            anc_stride = int(self._anc_a_post.shape[1])
            anc_off = 0
            ori_stride = anc_stride
            ori_off = 0
        else:
            assert self._anc_a_post is not None
            self._anc_a_post[:, :BM_ANCHOR_DIM].copy_(self._anc_post)
            if self._need_pelvis_ori_fallback:
                self._anc_a_post[:, 3:9].copy_(self.task.compute_pelvis_ori6d(self._q_post, self._f_post.long()))
            self._anc_a_post[:, BM_ANCHOR_DIM : self.anc_a_dim].copy_(self._rerr_post)
            anc_ptr = self._anc_a_post
            anc_stride = int(self._anc_a_post.shape[1])
            anc_off = 0
            ori_stride = anc_stride
            ori_off = 3

        # 4. Single-launch fused Triton post-step mux + fp16 obs_hist shift/tile + aobs pack
        _stream_post_step_mux_kernel[(W,)](
            self._q_post,
            self._qd_post,
            self._ws_post,
            self._a_nm_post,
            self._f_post,
            self._term_post,
            self._prop_post,
            anc_ptr,
            self._goal_post,
            self._rst_q,
            self._rst_qd,
            self._rst_frame,
            self._rst_clip,
            self._rst_cend,
            self._rst_prop_f16,
            self._rst_aobs,
            self.q,
            self.qd,
            self.ws,
            self.prev_a,
            self.frame,
            self.clip_id,
            self.clip_end,
            self.is_fresh,
            self.obs_hist,
            self.aobs,
            self.done_count_t,
            self.fail_count_t,
            H_HIST=self.obs_hist_len,
            HIST_DIM=self.hist_frame_dim,
            OBS_ORI_HIST=1 if self.obs_ori_hist else 0,
            ANC_STRIDE=anc_stride,
            ANC_OFF=anc_off,
            ANC_DIM=self.anc_a_dim,
            ORI_STRIDE=ori_stride,
            ORI_OFF=ori_off,
            GOAL_DIM=self.goal_dim,
            AOBS_DIM=self.aobs_dim,
            AOBS_BF16=(self.aobs.dtype == torch.bfloat16),
            TRACK_COUNTS=track_counts,
            BLOCK_G=128,
            num_warps=4,
        )
        if self.use_pi_body:
            launch_pi_body_fwd(
                self.sim,
                self.aobs,
                self.frame,
                self.ref_last_i32,
                prop_off=self.prop_off,
                pi_off=self.pi_off,
                bones_ref=self.bones_lib.ref if (self.is_bones and self.bones_lib is not None) else None,
                bones_is_fp16=bool(self.bones_lib.is_fp16) if (self.is_bones and self.bones_lib is not None) else True,
                ref_qpos_xyzw=None if (self.is_bones and self.bones_lib is not None) else self.task.ref_qpos_xyzw,
                ref_qvel=None if (self.is_bones and self.bones_lib is not None) else self.task.ref_qvel,
            )
        self.total_steps += 1

    @torch.no_grad()
    def step_graph_body(
        self,
        actor_mod: Any,
        obs_norm: Any | None = None,
        *,
        steps: int | None = None,
        refresh_reset_pool: bool = False,
        track_counts: bool = True,
        use_ema: bool = True,
    ) -> None:
        """100% CUDA-Graph-capturable step body (ZERO host branches, ZERO host sync!)."""
        n_steps = self.steps_per_iter if steps is None else int(steps)
        if n_steps <= 0:
            return
        if refresh_reset_pool:
            self._refresh_reset_pool()
        for _ in range(n_steps):
            self._step_once(actor_mod, obs_norm, track_counts=track_counts, use_ema=use_ema)

    @torch.no_grad()
    def snapshot_state(self) -> tuple[Any, ...]:
        """Snapshot all live & reset-pool buffers so outer/inner CUDA graph capture leaves state unperturbed."""
        return (
            self.q.clone(),
            self.qd.clone(),
            self.ws.clone(),
            self.frame.clone(),
            self.clip_id.clone(),
            self.clip_end.clone(),
            self.prev_a.clone(),
            self.obs_hist.clone(),
            self.is_fresh.clone(),
            self.aobs.clone(),
            self.done_count_t.clone(),
            self.fail_count_t.clone(),
            self._rst_q.clone(),
            self._rst_qd.clone(),
            self._rst_frame.clone(),
            self._rst_clip.clone(),
            self._rst_cend.clone(),
            self._rst_prop_f16.clone(),
            self._rst_aobs.clone(),
            int(self.total_steps),
        )

    @torch.no_grad()
    def restore_state(self, snap: tuple[Any, ...]) -> None:
        (
            q0, qd0, ws0, f0, c0, ce0, pa0, h0, fr0, ao0, dc0, fc0,
            rq0, rqd0, rf0, rc0, rce0, rp0, rao0, prev_total,
        ) = snap
        self.q.copy_(q0)
        self.qd.copy_(qd0)
        self.ws.copy_(ws0)
        self.frame.copy_(f0)
        self.clip_id.copy_(c0)
        self.clip_end.copy_(ce0)
        self.prev_a.copy_(pa0)
        self.obs_hist.copy_(h0)
        self.is_fresh.copy_(fr0)
        self.aobs.copy_(ao0)
        self.done_count_t.copy_(dc0)
        self.fail_count_t.copy_(fc0)
        self._rst_q.copy_(rq0)
        self._rst_qd.copy_(rqd0)
        self._rst_frame.copy_(rf0)
        self._rst_clip.copy_(rc0)
        self._rst_cend.copy_(rce0)
        self._rst_prop_f16.copy_(rp0)
        self._rst_aobs.copy_(rao0)
        self.total_steps = int(prev_total)

    def _capture_step_graphs(
        self,
        actor_mod: Any,
        obs_norm: Any | None,
        n_steps: int,
        track_counts: bool,
        use_ema: bool,
        key: tuple[Any, ...],
    ) -> None:
        """Capture both plain and refresh-pool CUDA graphs without perturbing live stream state."""
        dev = self.device
        snap = self.snapshot_state()
        torch.cuda.synchronize(dev)
        s_wu = torch.cuda.Stream(device=dev)
        s_wu.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_wu):
            self.step_graph_body(actor_mod, obs_norm, steps=n_steps, refresh_reset_pool=True, track_counts=track_counts, use_ema=use_ema)
        torch.cuda.current_stream(dev).wait_stream(s_wu)
        torch.cuda.synchronize(dev)

        g_plain = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_plain):
            self.step_graph_body(actor_mod, obs_norm, steps=n_steps, refresh_reset_pool=False, track_counts=track_counts, use_ema=use_ema)
        g_ref = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ref, pool=g_plain.pool()):
            self.step_graph_body(actor_mod, obs_norm, steps=n_steps, refresh_reset_pool=True, track_counts=track_counts, use_ema=use_ema)
        torch.cuda.synchronize(dev)

        self.restore_state(snap)

        self._step_graph_plain = g_plain
        self._step_graph_refresh = g_ref
        self._step_graph_key = key

    @torch.no_grad()
    def step(
        self,
        actor_mod: Any,
        obs_norm: Any | None = None,
        *,
        steps: int | None = None,
        refresh_reset_pool: bool | None = None,
        reset_refresh_every: int = 4,
        track_counts: bool = True,
        use_ema: bool = True,
        use_graph: bool = True,
    ) -> None:
        """Advance the real-physics EMA deployment stream by `steps` (default `steps_per_iter=2`)."""
        n_steps = self.steps_per_iter if steps is None else int(steps)
        if n_steps <= 0:
            return
        do_ref = bool(
            refresh_reset_pool is True
            or (refresh_reset_pool is None and (self._step_calls % max(int(reset_refresh_every), 1)) == 0)
        )
        self._step_calls += 1

        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if capturing:
            # Inside an outer CUDA graph capture: run fixed graph-safe body directly!
            self.step_graph_body(
                actor_mod,
                obs_norm,
                steps=n_steps,
                refresh_reset_pool=bool(refresh_reset_pool is True),
                track_counts=track_counts,
                use_ema=use_ema,
            )
            return

        was_training = bool(getattr(actor_mod, "training", False))
        if was_training and hasattr(actor_mod, "eval"):
            actor_mod.eval()
        try:
            if use_graph and self.device.type == "cuda" and hasattr(actor_mod, "pack") and hasattr(actor_mod, "_trunk_fwd"):
                g_key = (
                    id(actor_mod),
                    actor_mod.pack.w_fp32.data_ptr(),
                    actor_mod.pack.tgt_fp32.data_ptr() if actor_mod.pack.has_target else 0,
                    id(obs_norm),
                    n_steps,
                    bool(track_counts),
                    bool(use_ema),
                )
                if self._step_graph_plain is None or self._step_graph_refresh is None or self._step_graph_key != g_key:
                    self._capture_step_graphs(actor_mod, obs_norm, n_steps, track_counts, use_ema, g_key)
                assert self._step_graph_plain is not None and self._step_graph_refresh is not None
                if do_ref:
                    self._step_graph_refresh.replay()
                else:
                    self._step_graph_plain.replay()
                self.total_steps += n_steps
            else:
                if do_ref:
                    self._refresh_reset_pool()
                for _ in range(n_steps):
                    self._step_once(actor_mod, obs_norm, track_counts=track_counts, use_ema=use_ema)
        finally:
            if was_training and hasattr(actor_mod, "train"):
                actor_mod.train()

    @torch.no_grad()
    def burn_in(
        self,
        actor_mod: Any,
        obs_norm: Any | None = None,
        *,
        steps: int = 150,
        reset_refresh_every: int = 8,
        reset_first: bool = True,
        use_ema: bool = True,
    ) -> float:
        """Activate stream at Stage 2 and burn in `steps` real-physics EMA rollout steps (< 0.08 s)."""
        t0 = time.perf_counter()
        if reset_first:
            self.reset_all()
        n_steps = max(int(steps), 0)
        ref_ev = max(int(reset_refresh_every), 1)
        was_training = bool(getattr(actor_mod, "training", False))
        if was_training and hasattr(actor_mod, "eval"):
            actor_mod.eval()
        try:
            for s in range(n_steps):
                if (s % ref_ev) == 0:
                    self._refresh_reset_pool_eager()
                self._step_once(actor_mod, obs_norm, track_counts=True, use_ema=use_ema)
        finally:
            if was_training and hasattr(actor_mod, "train"):
                actor_mod.train()
        self.set_active(True)
        torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    @torch.no_grad()
    def valid_mask(self, horizon: int = 32) -> torch.Tensor:
        """Boolean mask `[W_stream]` of live states satisfying `frame + horizon + 1 < clip_end` and finite."""
        return (
            (self.frame + int(horizon) + 1 < self.clip_end)
            & torch.isfinite(self.q).all(dim=-1)
            & torch.isfinite(self.qd).all(dim=-1)
        )

    @torch.no_grad()
    def overwrite_bptt_starts(
        self,
        frac: float,
        rst_q: torch.Tensor,
        rst_qd: torch.Tensor,
        rst_frames: torch.Tensor,
        rst_pa: torch.Tensor,
        rst_hist: torch.Tensor,
        rst_fresh: torch.Tensor,
        *,
        horizon: int = 32,
        rst_ws: torch.Tensor | None = None,
        rst_ep: torch.Tensor | None = None,
        rst_fric: torch.Tensor | None = None,
        rst_enc: torch.Tensor | None = None,
        rst_com: torch.Tensor | None = None,
        rst_aobs: torch.Tensor | None = None,
        require_active: bool = False,
    ) -> torch.Tensor:
        """100% CUDA-Graph-safe overwrite of the last `int(W * frac)` BPTT start slots with valid EMA states.

        Selects ONLY live stream states where `frame + horizon + 1 < clip_end` (matching NablaPO's
        `idx + 32 <= ref_last`), using fixed-shape GPU prefix-sum compaction (ZERO `.nonzero()`,
        ZERO host sync). If fewer than `k = int(W * frac)` valid states exist, overwrites only
        the available valid slots without duplicating and gracefully preserves original `rst_*`
        values in the remaining slots.

        Returns:
            `[W]` boolean mask indicating which BPTT start slots were overwritten.
        """
        W = int(rst_q.shape[0])
        dev = rst_q.device
        overwritten = torch.zeros((W,), dtype=torch.bool, device=dev)
        k = int(W * float(frac))
        if k <= 0:
            return overwritten
        if k > W:
            k = W
        if rst_hist.shape[1] != self.obs_hist_len or rst_hist.shape[2] != self.hist_frame_dim:
            raise ValueError(
                f"rst_hist shape {tuple(rst_hist.shape)} incompatible with stream "
                f"(obs_hist={self.obs_hist_len}, hist_frame_dim={self.hist_frame_dim})"
            )

        if (
            self.device.type == "cuda"
            and rst_q.is_contiguous()
            and rst_qd.is_contiguous()
            and rst_pa.is_contiguous()
            and rst_hist.is_contiguous()
            and (rst_ws is None or rst_ws.is_contiguous())
            and (rst_enc is None or (rst_enc.is_contiguous() and rst_enc.shape[-1] == G1_NU))
            and (rst_com is None or (rst_com.is_contiguous() and rst_com.shape[-1] == 3))
            and (rst_aobs is None or rst_aobs.is_contiguous())
        ):
            self._over_rng_step.add_(1)
            _ema_mark_valid_kernel[(self.width,)](
                self.frame,
                self.clip_end,
                self.q,
                self.qd,
                self._valid_u8,
                int(horizon),
                num_warps=2,
            )
            _ema_prefix_compact_kernel[(1,)](
                self._valid_u8,
                self._compact_idx_i32,
                self._n_valid_i32,
                self.width,
                BLOCK_W=2048,
                num_warps=8,
            )
            hist_elems = self.obs_hist_len * self.hist_frame_dim
            _ema_overwrite_bptt_kernel[(W,)](
                self._compact_idx_i32,
                self._n_valid_i32,
                self.is_active_t.view(torch.uint8),
                self._over_rng_step,
                self.q,
                self.qd,
                self.frame,
                self.prev_a,
                self.obs_hist.view(self.width, hist_elems),
                self.is_fresh,
                self.ws,
                self.aobs,
                rst_q,
                rst_qd,
                rst_frames,
                rst_pa,
                rst_hist.view(W, hist_elems),
                rst_fresh,
                rst_ws if rst_ws is not None else self._dummy_f32,
                rst_ep if rst_ep is not None else self._dummy_i32,
                rst_fric if rst_fric is not None else self._dummy_f32,
                rst_enc if rst_enc is not None else self._dummy_f32,
                rst_com if rst_com is not None else self._dummy_f32,
                rst_aobs if rst_aobs is not None else self._dummy_f32,
                overwritten.view(torch.uint8),
                W,
                k,
                HIST_ELEMS=hist_elems,
                AOBS_DIM=self.aobs_dim,
                REQUIRE_ACTIVE=1 if require_active else 0,
                HAS_WS=1 if rst_ws is not None else 0,
                HAS_EP=1 if rst_ep is not None else 0,
                HAS_FRIC=1 if rst_fric is not None else 0,
                HAS_ENC=1 if rst_enc is not None else 0,
                HAS_COM=1 if rst_com is not None else 0,
                HAS_AOBS=1 if rst_aobs is not None else 0,
                BLOCK_G=128,
                num_warps=4,
            )
            return overwritten

        # Fixed-shape GPU prefix-sum compaction of valid live stream indices (zero host sync!)
        stream_valid = self.valid_mask(horizon=horizon)
        valid_i64 = stream_valid.to(torch.int64)
        n_valid = valid_i64.sum()
        pos = torch.cumsum(valid_i64, dim=0) - 1
        dst = torch.where(stream_valid, pos, self._spare_slot_vec)
        self._compact_idx.scatter_(0, dst, self._stream_iota)

        iota_k = self._iota_k_cache.get(k)
        if iota_k is None:
            iota_k = torch.arange(k, dtype=torch.int64, device=dev)
            self._iota_k_cache[k] = iota_k

        # When n_valid >= k: draw uniformly from [0, n_valid).
        # When 0 < n_valid < k: assign all n_valid distinct valid states and leave remaining k - n_valid untouched!
        n_val_safe = n_valid.clamp_min(1)
        rand_r = torch.floor(
            torch.rand((k,), dtype=torch.float32, device=dev) * n_val_safe.to(torch.float32)
        ).to(torch.int64)
        rand_r = torch.minimum(rand_r, n_val_safe - 1)
        direct_r = torch.minimum(iota_k, n_val_safe - 1)
        r = torch.where(n_valid < k, direct_r, rand_r)
        pick = self._compact_idx[r]

        slot_ok = iota_k < n_valid
        if require_active:
            slot_ok = slot_ok & self.is_active_t[0]

        sl = slice(W - k, W)
        ok1 = slot_ok
        ok2 = slot_ok.unsqueeze(-1)
        ok3 = ok2.unsqueeze(-1)

        torch.where(ok2, self.q[pick].to(rst_q.dtype), rst_q[sl], out=rst_q[sl])
        torch.where(ok2, self.qd[pick].to(rst_qd.dtype), rst_qd[sl], out=rst_qd[sl])
        torch.where(ok1, self.frame[pick].to(rst_frames.dtype), rst_frames[sl], out=rst_frames[sl])
        torch.where(ok2, self.prev_a[pick].to(rst_pa.dtype), rst_pa[sl], out=rst_pa[sl])
        torch.where(ok3, self.obs_hist[pick].to(rst_hist.dtype), rst_hist[sl], out=rst_hist[sl])
        torch.where(ok1, self.is_fresh[pick].to(rst_fresh.dtype), rst_fresh[sl], out=rst_fresh[sl])

        if rst_ws is not None:
            torch.where(ok2, self.ws[pick].to(rst_ws.dtype), rst_ws[sl], out=rst_ws[sl])
        if rst_ep is not None:
            torch.where(ok1, torch.zeros((k,), dtype=rst_ep.dtype, device=dev), rst_ep[sl], out=rst_ep[sl])
        if rst_fric is not None:
            torch.where(ok1, torch.ones((k,), dtype=rst_fric.dtype, device=dev), rst_fric[sl], out=rst_fric[sl])
        if rst_enc is not None:
            torch.where(ok2, torch.zeros((k, rst_enc.shape[-1]), dtype=rst_enc.dtype, device=dev), rst_enc[sl], out=rst_enc[sl])
        if rst_com is not None:
            torch.where(ok2, torch.zeros((k, rst_com.shape[-1]), dtype=rst_com.dtype, device=dev), rst_com[sl], out=rst_com[sl])
        if rst_aobs is not None:
            torch.where(ok2, self.aobs[pick].to(rst_aobs.dtype), rst_aobs[sl], out=rst_aobs[sl])

        overwritten[sl].copy_(ok1)
        return overwritten

    @torch.no_grad()
    def take_counts(self) -> dict[str, int]:
        """Read and reset episode end & fall counters (call outside CUDA graph for logging)."""
        d = int(self.done_count_t[0].item())
        f = int(self.fail_count_t[0].item())
        self.done_count_t.zero_()
        self.fail_count_t.zero_()
        return {"done": d, "fail": f}

    def memory_bytes(self) -> int:
        """Exact GPU memory footprint (bytes) of all resident stream + forward-engine tensors."""
        seen: set[int] = set()
        total = 0

        def _acc(obj: Any) -> None:
            nonlocal total
            if isinstance(obj, torch.Tensor) and obj.is_cuda:
                ptr = obj.untyped_storage().data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    total += obj.untyped_storage().nbytes()

        for v in self.__dict__.values():
            _acc(v)
        for v in self.sim.__dict__.values():
            _acc(v)
        for v in self._iota_k_cache.values():
            _acc(v)
        return int(total)
