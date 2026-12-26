"""Zero-Autograd, Zero-Allocation, CUDA-Graph-Safe Differentiable Sobolev Engine (GSAC V3 & V4).

Supports:
  - Direct CUDA ``g1_launch_step_kin_bm_indexed_v4_fwd/bwd`` (ZERO xpos/xquat/cvel HBM!)
  - Multi-body tracking error privileged Critic features (``mb_err[239]``) with exact VJP!
  - Multi-frame differentiable Actor history (``obs_hist = 1, 5, 10``) with exact BPTT through
    sliding history buffer (``d_hist_prev[:, 1:] += d_hist_cur[:, :-1]``)!
  - Optional yaw-cancelled IMU-only ``tilt_only`` Actor orientation with exact VJP!
  - O(B) RMS cotangent clipping (``sob_clip="rms"``, xmimic-v4) or NablaPO median clipping!
  - Optional fading smooth pseudo-Huber dense tracking aid with exact analytical gradient!
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch
import triton
import triton.language as tl

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    DEFAULT_G1_Q0,
    G1TaskEngine,
)

from .fast_nets import FastActor, FastDoubleCritic
from .networks import DT, G1TrackingTask

_DEFAULT_Q0_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_default_q0(device: torch.device) -> torch.Tensor:
    t = _DEFAULT_Q0_CACHE.get(device)
    if t is None:
        t = torch.as_tensor(DEFAULT_G1_Q0, dtype=torch.float32, device=device).contiguous()
        _DEFAULT_Q0_CACHE[device] = t
    return t


@triton.jit
def _store_bones_goal_frame_bf16(
    REF_ptr,     # [F, 71] fp16 or fp32
    Q0_ptr,      # [29] fp32
    fg,          # int32 frame index
    DST_ptr,     # destination buffer base pointer (BF16)
    dst_off,     # int64/int32 element offset in DST_ptr
):
    row = fg.to(tl.int64) * 71
    offs32 = tl.arange(0, 32)
    m29 = offs32 < 29
    qj = tl.load(REF_ptr + row + 7 + offs32, mask=m29, other=0.0).to(tl.float32)
    q0 = tl.load(Q0_ptr + offs32, mask=m29, other=0.0)
    qd = tl.load(REF_ptr + row + 42 + offs32, mask=m29, other=0.0).to(tl.float32)
    tl.store(DST_ptr + dst_off + offs32, (qj - q0).to(tl.bfloat16), mask=m29)
    tl.store(DST_ptr + dst_off + 29 + offs32, (qd * 0.2).to(tl.bfloat16), mask=m29)

    pz = tl.load(REF_ptr + row + 2).to(tl.float32)
    qw = tl.load(REF_ptr + row + 3).to(tl.float32)
    qx = tl.load(REF_ptr + row + 4).to(tl.float32)
    qy = tl.load(REF_ptr + row + 5).to(tl.float32)
    qz = tl.load(REF_ptr + row + 6).to(tl.float32)
    inv_n = tl.extra.cuda.libdevice.rsqrt(tl.maximum(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12))
    qw = qw * inv_n
    qx = qx * inv_n
    qy = qy * inv_n
    qz = qz * inv_n

    gx = -2.0 * (qx * qz - qw * qy)
    gy = -2.0 * (qy * qz + qw * qx)
    gz = 2.0 * (qx * qx + qy * qy) - 1.0

    rwx = tl.load(REF_ptr + row + 39).to(tl.float32)
    rwy = tl.load(REF_ptr + row + 40).to(tl.float32)
    rwz = tl.load(REF_ptr + row + 41).to(tl.float32)
    tx = 2.0 * ((-qy) * rwz - (-qz) * rwy)
    ty = 2.0 * ((-qz) * rwx - (-qx) * rwz)
    tz = 2.0 * ((-qx) * rwy - (-qy) * rwx)
    wbx = 0.5 * (rwx + qw * tx + ((-qy) * tz - (-qz) * ty))
    wby = 0.5 * (rwy + qw * ty + ((-qz) * tx - (-qx) * tz))
    wbz = 0.5 * (rwz + qw * tz + ((-qx) * ty - (-qy) * tx))

    rvx = tl.load(REF_ptr + row + 36).to(tl.float32)
    rvy = tl.load(REF_ptr + row + 37).to(tl.float32)
    rvz = tl.load(REF_ptr + row + 38).to(tl.float32)
    ya = 2.0 * (qw * qz + qx * qy)
    yb = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = tl.extra.cuda.libdevice.atan2(ya, yb)
    cy = tl.cos(yaw)
    sy = tl.sin(yaw)
    lhx = cy * rvx + sy * rvy
    lhy = -sy * rvx + cy * rvy
    lhz = rvz

    tl.store(DST_ptr + dst_off + 58, gx.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 59, gy.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 60, gz.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 61, wbx.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 62, wby.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 63, wbz.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 64, lhx.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 65, lhy.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 66, lhz.to(tl.bfloat16))
    tl.store(DST_ptr + dst_off + 67, pz.to(tl.bfloat16))


# ============================================================================
# Fused Triton Observation Packer (hist_prop + anc + rerr + mb_err + g_ref + xi_n -> BF16)
# ============================================================================


@triton.jit
def _pack_gsac_obs_v4_kernel(
    HIST_ptr,       # [B, H_OBS, 93] BF16 (when H_OBS > 1)
    PROP_ptr,       # [B, 93] FP32
    ANC_ptr,        # [B, 9]  FP32
    ORI_OVR_ptr,    # [B, 6]  FP32 (when USE_ORI_OVR)
    RERR_ptr,       # [B, 4]  FP32
    MBERR_ptr,      # [B, 239] FP32 (when USE_MBERR)
    FRAME_ptr,      # [B]     int32
    REF_LAST_ptr,   # [F]     int32
    GOAL_FEAT_ptr,  # [F, 68] FP32 or [F, 71] FP16/FP32 BONES ref
    Q0_ptr,         # [29]    FP32 (used when IS_BONES)
    FRIC_ptr,       # [B]     FP32
    ENC_ptr,        # [B, 29] FP32
    COM_ptr,        # [B, 3]  FP32
    AOBS_ptr,       # [B, AOBS_DIM] BF16 out (when WRITE_AOBS)
    COBS_ptr,       # [B, COBS_DIM] BF16 out (when WRITE_COBS)
    H_OBS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    COBS_DIM: tl.constexpr,
    GOAL_STEPS: tl.constexpr,
    DEPLOYABLE: tl.constexpr,
    USE_MBERR: tl.constexpr,
    USE_ORI_OVR: tl.constexpr,
    WRITE_AOBS: tl.constexpr,
    WRITE_COBS: tl.constexpr,
    IS_BONES: tl.constexpr,
):
    b = tl.program_id(0)
    f0 = tl.load(FRAME_ptr + b)
    flast = tl.load(REF_LAST_ptr + f0)

    offs93 = tl.arange(0, 128)
    m93 = offs93 < 93
    p = tl.load(PROP_ptr + b * 93 + offs93, mask=m93, other=0.0)

    # 1. Actor proprio / history
    if WRITE_AOBS:
        if H_OBS == 1:
            tl.store(AOBS_ptr + b * AOBS_DIM + offs93, p.to(tl.bfloat16), mask=m93)
        else:
            for h in range(H_OBS):
                hp = tl.load(HIST_ptr + (b * H_OBS + h) * 93 + offs93, mask=m93, other=0.0)
                tl.store(AOBS_ptr + b * AOBS_DIM + h * 93 + offs93, hp, mask=m93)

    if WRITE_COBS:
        tl.store(COBS_ptr + b * COBS_DIM + offs93, p.to(tl.bfloat16), mask=m93)

    # 2. Anchor + Root err
    offs16 = tl.arange(0, 16)
    m9 = offs16 < 9
    m6 = offs16 < 6
    m4 = offs16 < 4
    anc = tl.load(ANC_ptr + b * 9 + offs16, mask=m9, other=0.0)
    rerr = tl.load(RERR_ptr + b * 4 + offs16, mask=m4, other=0.0)

    a_hist_off: tl.constexpr = H_OBS * 93
    if WRITE_AOBS:
        if DEPLOYABLE:
            if USE_ORI_OVR:
                anc6 = tl.load(ORI_OVR_ptr + b * 6 + offs16, mask=m6, other=0.0)
            else:
                anc6 = tl.load(ANC_ptr + b * 9 + 3 + offs16, mask=m6, other=0.0)
            tl.store(AOBS_ptr + b * AOBS_DIM + a_hist_off + offs16, anc6.to(tl.bfloat16), mask=m6)
            a_gref_off: tl.constexpr = a_hist_off + 6
        else:
            tl.store(AOBS_ptr + b * AOBS_DIM + a_hist_off + offs16, anc.to(tl.bfloat16), mask=m9)
            tl.store(AOBS_ptr + b * AOBS_DIM + a_hist_off + 9 + offs16, rerr.to(tl.bfloat16), mask=m4)
            a_gref_off: tl.constexpr = a_hist_off + 13
    else:
        a_gref_off: tl.constexpr = 0

    if WRITE_COBS:
        tl.store(COBS_ptr + b * COBS_DIM + 93 + offs16, anc.to(tl.bfloat16), mask=m9)
        tl.store(COBS_ptr + b * COBS_DIM + 102 + offs16, rerr.to(tl.bfloat16), mask=m4)
        if USE_MBERR:
            offs256 = tl.arange(0, 256)
            m239 = offs256 < 239
            mb = tl.load(MBERR_ptr + b * 239 + offs256, mask=m239, other=0.0)
            tl.store(COBS_ptr + b * COBS_DIM + 106 + offs256, mb.to(tl.bfloat16), mask=m239)
            c_gref_off: tl.constexpr = 345
        else:
            c_gref_off: tl.constexpr = 106
    else:
        c_gref_off: tl.constexpr = 106

    # 3. Goal ref (GOAL_STEPS * 68)
    offs68 = tl.arange(0, 128)
    m68 = offs68 < 68
    for g in range(GOAL_STEPS):
        fg = tl.minimum(f0 + g, flast)
        if IS_BONES:
            if WRITE_AOBS:
                _store_bones_goal_frame_bf16(
                    GOAL_FEAT_ptr, Q0_ptr, fg, AOBS_ptr, b.to(tl.int64) * AOBS_DIM + a_gref_off + g * 68
                )
            if WRITE_COBS:
                _store_bones_goal_frame_bf16(
                    GOAL_FEAT_ptr, Q0_ptr, fg, COBS_ptr, b.to(tl.int64) * COBS_DIM + c_gref_off + g * 68
                )
        else:
            gf = tl.load(GOAL_FEAT_ptr + fg.to(tl.int64) * 68 + offs68, mask=m68, other=0.0).to(tl.bfloat16)
            if WRITE_AOBS:
                tl.store(AOBS_ptr + b * AOBS_DIM + a_gref_off + g * 68 + offs68, gf, mask=m68)
            if WRITE_COBS:
                tl.store(COBS_ptr + b * COBS_DIM + c_gref_off + g * 68 + offs68, gf, mask=m68)

    # 4. Normalized DR xi_n (33D) into COBS tail
    if WRITE_COBS:
        xi_off: tl.constexpr = c_gref_off + GOAL_STEPS * 68
        fric_n = (tl.load(FRIC_ptr + b) - 0.75) / 0.45
        tl.store(COBS_ptr + b * COBS_DIM + xi_off, fric_n.to(tl.bfloat16))
        offs32 = tl.arange(0, 32)
        m29 = offs32 < 29
        enc_n = tl.load(ENC_ptr + b * 29 + offs32, mask=m29, other=0.0) * 100.0
        tl.store(COBS_ptr + b * COBS_DIM + xi_off + 1 + offs32, enc_n.to(tl.bfloat16), mask=m29)
        m3 = offs16 < 3
        com_n = tl.load(COM_ptr + b * 3 + offs16, mask=m3, other=0.0) * 20.0
        tl.store(COBS_ptr + b * COBS_DIM + xi_off + 30 + offs16, com_n.to(tl.bfloat16), mask=m3)


def pack_gsac_obs_bf16(
    prop: torch.Tensor,
    anc: torch.Tensor,
    rerr: torch.Tensor,
    frame_i32: torch.Tensor,
    ref_last_i32: torch.Tensor,
    goal_feat: torch.Tensor,
    friction: torch.Tensor,
    enc_bias: torch.Tensor,
    com: torch.Tensor,
    aobs_out: torch.Tensor | None,
    cobs_out: torch.Tensor | None,
    *,
    goal_steps: int,
    deployable: bool,
    hist_bf16: torch.Tensor | None = None,
    mberr: torch.Tensor | None = None,
    ori_override: torch.Tensor | None = None,
    q0: torch.Tensor | None = None,
) -> None:
    b = int(prop.shape[0])
    obs_hist = int(hist_bf16.shape[1]) if hist_bf16 is not None else 1
    write_a = aobs_out is not None
    write_c = cobs_out is not None
    assert write_a or write_c
    aobs_dim = int(aobs_out.shape[1]) if write_a else int(cobs_out.shape[1])  # type: ignore[union-attr]
    cobs_dim = int(cobs_out.shape[1]) if write_c else aobs_dim
    is_bones = (goal_feat.shape[-1] == 71)
    q0_t = q0 if q0 is not None else _get_default_q0(prop.device)
    _pack_gsac_obs_v4_kernel[(b,)](
        hist_bf16 if hist_bf16 is not None else prop,
        prop,
        anc,
        ori_override if ori_override is not None else anc,
        rerr,
        mberr if mberr is not None else prop,
        frame_i32,
        ref_last_i32,
        goal_feat,
        q0_t,
        friction,
        enc_bias,
        com,
        aobs_out if write_a else cobs_out,
        cobs_out if write_c else aobs_out,
        H_OBS=obs_hist,
        AOBS_DIM=aobs_dim,
        COBS_DIM=cobs_dim,
        GOAL_STEPS=int(goal_steps),
        DEPLOYABLE=bool(deployable),
        USE_MBERR=(mberr is not None),
        USE_ORI_OVR=(ori_override is not None),
        WRITE_AOBS=write_a,
        WRITE_COBS=write_c,
        IS_BONES=is_bones,
        num_warps=4,
    )


# ============================================================================
# O(B) RMS Cotangent Clipping + Smooth Pseudo-Huber Dense Tracking Aid
# ============================================================================


@torch.no_grad()
def rms_clip_inplace(
    g: torch.Tensor,
    kappa: float,
    stats_out: torch.Tensor | None = None,
) -> None:
    """O(B) zero-sync RMS row-norm clipping (xmimic-v4): clip ||g_i|| <= kappa * rms(||g||)."""
    norms_sq = (g * g).sum(dim=-1)  # [B]
    finite = torch.isfinite(norms_sq)
    n_fin = finite.float().sum().clamp_min(1.0)
    safe_sq = torch.where(finite, norms_sq, torch.zeros_like(norms_sq))
    rms = torch.sqrt(safe_sq.sum() / n_fin + 1e-12)
    cap = rms * float(kappa)
    norms = torch.sqrt(safe_sq + 1e-12)
    scale = torch.minimum(torch.ones_like(norms), cap / norms)
    scale = torch.where(finite, scale, torch.zeros_like(scale))
    g.mul_(scale.unsqueeze(-1))
    if stats_out is not None:
        clipped = (norms > cap) & finite
        stats_out[0].copy_(clipped.float().mean())
        stats_out[1].copy_(rms)


@torch.no_grad()
def dense_track_bonus_fwd(mberr: torch.Tensor, weight_t: torch.Tensor) -> torch.Tensor:
    """Smooth pseudo-Huber dense tracking bonus from mb_err [B, 239] (0 when weight_t == 0)."""
    eb_pos = mberr[:, :42]
    eq = mberr[:, 210:239]
    u_pos = (eb_pos * eb_pos).sum(dim=-1) * (1.0 / 14.0)
    u_q = (eq * eq).sum(dim=-1) * (1.0 / 29.0)
    d1_sq = 0.25 * 0.25
    d2_sq = 0.35 * 0.35
    h_pos = d1_sq * (torch.sqrt(1.0 + u_pos / d1_sq) - 1.0)
    h_q = d2_sq * (torch.sqrt(1.0 + u_q / d2_sq) - 1.0)
    return (-DT) * weight_t * (h_pos + 0.5 * h_q)


@torch.no_grad()
def dense_track_bonus_bwd_add(
    mberr: torch.Tensor,
    g_rew: torch.Tensor,
    weight_t: torch.Tensor,
    g_mberr_inout: torch.Tensor,
) -> None:
    """Accumulate exact analytical gradient of ``dense_track_bonus_fwd`` into ``g_mberr_inout``."""
    eb_pos = mberr[:, :42]
    eq = mberr[:, 210:239]
    u_pos = (eb_pos * eb_pos).sum(dim=-1) * (1.0 / 14.0)
    u_q = (eq * eq).sum(dim=-1) * (1.0 / 29.0)
    d1_sq = 0.25 * 0.25
    d2_sq = 0.35 * 0.35
    # d(h_pos)/d(eb_pos) = (1 / sqrt(1 + u_pos/d1^2)) * (eb_pos / 14)
    c_pos = (-DT / 14.0) * weight_t * g_rew * torch.rsqrt(1.0 + u_pos / d1_sq)
    c_q = (-0.5 * DT / 29.0) * weight_t * g_rew * torch.rsqrt(1.0 + u_q / d2_sq)
    g_mberr_inout[:, :42].add_(eb_pos * c_pos.unsqueeze(-1))
    g_mberr_inout[:, 210:239].add_(eq * c_q.unsqueeze(-1))


# ============================================================================
# FastSobolevEngine: Zero-Autograd Direct CUDA + FastActor + FastTargetCritic
# ============================================================================


class FastSobolevEngine:
    """Preallocated, zero-autograd, CUDA-Graph-safe H-step differentiable Sobolev target engine."""

    def __init__(
        self,
        *,
        batch_size: int,
        horizon: int,
        sim_sob: G1TaskEngine,
        task: G1TrackingTask,
        fast_actor: FastActor,
        fast_critic: FastDoubleCritic,
        gamma: float = 0.99,
        kappa: float = 3.0,
        sob_clip: str = "median",
        with_term_penalty: bool = True,
        max_episode_steps: int = 500,
        deterministic_target_actor: bool = False,
        grad_q_agg: str = "mean",
        dense_w_t: torch.Tensor | None = None,
    ):
        assert horizon >= 1
        assert int(batch_size) <= int(sim_sob.num_envs)
        assert int(horizon) <= int(sim_sob.max_horizon)
        assert grad_q_agg in ("mean", "min")
        assert sob_clip in ("median", "rms")

        self.b = int(batch_size)
        self.h = int(horizon)
        self.sim = sim_sob
        self.task = task
        self.fast_actor = fast_actor
        self.fast_critic = fast_critic
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.sob_clip = str(sob_clip)
        self.with_term_penalty = bool(with_term_penalty)
        self.max_ep = int(max_episode_steps)
        self.det_target = bool(deterministic_target_actor)
        self.grad_q_agg = str(grad_q_agg)
        self.deployable = (task.actor_obs_mode == "deployable")
        self.obs_hist = int(getattr(task, "obs_hist", 1))
        self.use_mberr = bool(getattr(task, "use_mberr", False))
        self.ori_mode = str(getattr(task, "ori_mode", "full6d"))
        self.dense_w_t = dense_w_t  # Optional 0D GPU scalar tensor for fading dense tracking aid
        self.need_mberr = self.use_mberr or (self.dense_w_t is not None)
        self.action_range = float(task.action_range)
        self.dev = task.device

        dev = self.dev
        b, h = self.b, self.h

        # Static int32 ref_last & contiguous ref tables for zero-copy indexed CUDA kernels
        self.ref_last_i32 = task.ref_last.to(torch.int32).contiguous()
        self.ref_qpos_xyzw = task.ref_qpos_xyzw.contiguous()
        self.ref_body_pos = task.ref_body_pos.contiguous()
        self.ref_body_quat = task.ref_body_quat.contiguous()
        self.ref_body_lin = task.ref_body_lin.contiguous()
        self.ref_body_ang = task.ref_body_ang.contiguous()
        self.goal_feat = task.goal_feat.contiguous()

        # Preallocated per-step forward state buffers (fixed addresses for CUDA Graph!)
        self.q_buf = [torch.empty((b, G1_NQ), dtype=torch.float32, device=dev) for _ in range(h + 1)]
        self.v_buf = [torch.empty((b, G1_NV), dtype=torch.float32, device=dev) for _ in range(h + 1)]
        self.ws_buf = [torch.empty((b, G1_NV), dtype=torch.float32, device=dev) for _ in range(h + 1)]
        self.ctrl_buf = [torch.empty((b, G1_NU), dtype=torch.float32, device=dev) for _ in range(h)]
        self.a_nm_buf = [torch.empty((b, G1_NU), dtype=torch.float32, device=dev) for _ in range(h)]
        self.pa_buf = [torch.empty((b, G1_NU), dtype=torch.float32, device=dev) for _ in range(h)]
        self.frame_buf = [torch.empty((b,), dtype=torch.int32, device=dev) for _ in range(h + 1)]
        self.fresh_u8 = [torch.zeros((b,), dtype=torch.uint8, device=dev) for _ in range(h)]
        self.rew_buf = [torch.empty((b,), dtype=torch.float32, device=dev) for _ in range(h)]
        self.term_f_buf = [torch.empty((b,), dtype=torch.float32, device=dev) for _ in range(h)]
        self.prop_buf = [torch.empty((b, BM_PROPRIO_DIM), dtype=torch.float32, device=dev) for _ in range(h)]
        self.anc_buf = [torch.empty((b, BM_ANCHOR_DIM), dtype=torch.float32, device=dev) for _ in range(h)]
        self.rerr_buf = [torch.empty((b, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev) for _ in range(h)]
        self.mberr_buf = (
            [torch.empty((b, BM_MBERR_DIM), dtype=torch.float32, device=dev) for _ in range(h)]
            if self.need_mberr
            else None
        )
        self.alive_buf = [torch.empty((b,), dtype=torch.bool, device=dev) for _ in range(h + 1)]

        # Differentiable multi-frame sliding history buffers (when obs_hist > 1)
        self.hist_buf = (
            [torch.empty((b, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev) for _ in range(h + 1)]
            if self.obs_hist > 1
            else None
        )
        self.d_hist = (
            torch.zeros((b, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.d_hist_tmp = (
            torch.zeros((b, self.obs_hist, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.ori_ovr_buf = (
            torch.empty((b, 6), dtype=torch.float32, device=dev) if self.ori_mode == "tilt_only" else None
        )

        # Obs & noise buffers
        self.aobs_buf = [
            torch.empty((b, task.actor_obs_dim), dtype=torch.bfloat16, device=dev) for _ in range(h + 1)
        ]
        self.cobs_H = torch.empty((b, task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.eps_buf = [torch.empty((b, G1_NU), dtype=torch.float32, device=dev) for _ in range(h)]
        # Dedicated workspace slots 20..20+h so stream_phys NEVER aliases stream_nn workspaces!
        self.actor_ws = [fast_actor.get_workspace(b, slot=20 + k) for k in range(h + 1)]
        self.crit_ws_H = fast_critic.get_workspace(b, slot=20)

        # Preallocated reverse adjoint scratch buffers
        self.gq = torch.empty((b, G1_NQ), dtype=torch.float32, device=dev)
        self.gv = torch.empty((b, G1_NV), dtype=torch.float32, device=dev)
        self.gq_in = torch.empty((b, G1_NQ), dtype=torch.float32, device=dev)
        self.gv_in = torch.empty((b, G1_NV), dtype=torch.float32, device=dev)
        self.gctrl = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.ga_bm = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_bm = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_next = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.ga_ctrl = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.ga_k = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.gr_k = torch.empty((b,), dtype=torch.float32, device=dev)
        self.d_logp_k = torch.empty((b,), dtype=torch.float32, device=dev)
        self.d_aobs_k = torch.empty((b, task.actor_obs_dim), dtype=torch.float32, device=dev)
        self.g_prop = torch.empty((b, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.g_anc = torch.empty((b, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.g_rerr = torch.empty((b, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.g_mberr = (
            torch.zeros((b, BM_MBERR_DIM), dtype=torch.float32, device=dev) if self.need_mberr else None
        )
        self.boot_scale = torch.empty((2, b), dtype=torch.float32, device=dev)

        # Outputs (fixed addresses!)
        self.g_a_targ = torch.empty((b, G1_NU), dtype=torch.float32, device=dev)
        self.valid_mask = torch.empty((b,), dtype=torch.bool, device=dev)
        self.clip_stats = torch.zeros((2,), dtype=torch.float32, device=dev)
        self.clip_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.nonfin_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.valid_frac_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.targ_norm_out = torch.zeros((), dtype=torch.float32, device=dev)

        # Preallocated masks
        self.early_ok = torch.empty((b,), dtype=torch.bool, device=dev)
        self.sim_failed = torch.empty((b,), dtype=torch.bool, device=dev)
        self.term_0 = torch.empty((b,), dtype=torch.bool, device=dev)
        self.boot_mask = torch.empty((b,), dtype=torch.bool, device=dev)
        self.ep_cur = torch.empty((b,), dtype=torch.int32, device=dev)

        # Ensure G1TaskEngine tapes & scratch exist for all slots 0..h-1 BEFORE graph capture!
        for k in range(h):
            sim_sob._get_tape_buf(b, k, dev)
        sim_sob._get_adj_tot_scratch(b, dev)

    def _tilt_ori_vjp_into_gq(self, q_step: torch.Tensor, frame_i32: torch.Tensor, g_ori6: torch.Tensor) -> None:
        """Exact autograd VJP of yaw-cancelled IMU-only tilt_ori6d w.r.t. q_step[:, 3:7] -> self.gq."""
        with torch.enable_grad():
            q_req = q_step.detach().requires_grad_(True)
            ori6 = self.task.compute_tilt_ori6d(q_req, frame_i32.long())
            (gq_tilt,) = torch.autograd.grad(ori6, q_req, grad_outputs=g_ori6)
        self.gq.add_(gq_tilt)

    @torch.no_grad()
    def compute_target_grad(
        self,
        phys_batch: dict[str, torch.Tensor],
        alpha: torch.Tensor,
        reward_scale: torch.Tensor,
        *,
        a_0_override: torch.Tensor | None = None,
        use_snapshot: bool = False,
        eps_override: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact H-step Sobolev target grad ``g_a_targ`` into fixed buffers."""
        b, h = self.b, self.h
        sim = self.sim
        dev = self.dev
        st = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        scfg = sim._make_sim_cfg(b, record_tape=True)
        acfg = sim._make_adj_cfg(b)
        tcfg = sim._make_task_cfg()
        with_tp = int(self.with_term_penalty)

        # Load initial replayed states into fixed buffers
        self.q_buf[0].copy_(phys_batch["q_t"])
        self.v_buf[0].copy_(phys_batch["v_t"])
        self.ws_buf[0].copy_(phys_batch["ws_t"])
        self.pa_buf[0].copy_(phys_batch["prev_a_t"])
        self.frame_buf[0].copy_(phys_batch["frame_t"])
        self.ep_cur.copy_(phys_batch["ep_t"])
        self.fresh_u8[0].copy_(phys_batch["is_fresh_t"])
        if self.hist_buf is not None:
            self.hist_buf[0].copy_(phys_batch["hist_init"])
        friction = phys_batch["friction_t"].contiguous()
        enc_bias = phys_batch["enc_bias_t"].contiguous()
        com = phys_batch["com_t"].contiguous()

        a_src = phys_batch["action"] if a_0_override is None else a_0_override
        self.alive_buf[0].fill_(True)
        self.early_ok.fill_(True)
        self.sim_failed.fill_(False)

        for k in range(h):
            if eps_override is not None:
                self.eps_buf[k].copy_(eps_override[k])
            elif not self.det_target:
                self.eps_buf[k].normal_()

        # ---- FORWARD PASS: k = 0 .. H-1 ----
        for k in range(h):
            if k == 0:
                torch.mul(a_src, self.action_range, out=self.a_nm_buf[0])
            else:
                if self.hist_buf is not None:
                    self.hist_buf[k][:, :-1, :].copy_(self.hist_buf[k - 1][:, 1:, :])
                    self.hist_buf[k][:, -1, :].copy_(self.prop_buf[k - 1].to(torch.bfloat16))
                if self.ori_ovr_buf is not None:
                    self.ori_ovr_buf.copy_(
                        self.task.compute_tilt_ori6d(self.q_buf[k], self.frame_buf[k].long())
                    )
                pack_gsac_obs_bf16(
                    self.prop_buf[k - 1],
                    self.anc_buf[k - 1],
                    self.rerr_buf[k - 1],
                    self.frame_buf[k],
                    self.ref_last_i32,
                    self.goal_feat,
                    friction,
                    enc_bias,
                    com,
                    self.aobs_buf[k],
                    None,
                    goal_steps=self.task.goal_steps,
                    deployable=self.deployable,
                    hist_bf16=self.hist_buf[k] if self.hist_buf is not None else None,
                    mberr=None,
                    ori_override=self.ori_ovr_buf,
                )
                a_k, _ = self.fast_actor.sample_fwd(
                    self.aobs_buf[k],
                    self.eps_buf[k - 1],
                    self.actor_ws[k],
                    deterministic=self.det_target,
                    use_snapshot=use_snapshot,
                )
                torch.mul(a_k, self.action_range, out=self.a_nm_buf[k])
                self.pa_buf[k].copy_(self.a_nm_buf[k - 1])

            rc = sim._lib.g1_launch_ctrl_of_indexed_fwd(
                b,
                int(sim.residual_action),
                _ptr(self.a_nm_buf[k]),
                _ptr(self.frame_buf[k]),
                _ptr(self.ref_last_i32),
                _ptr(self.ref_qpos_xyzw),
                _ptr(self.ctrl_buf[k]),
                _ptr(self.frame_buf[k + 1]),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"g1_launch_ctrl_of_indexed_fwd failed ({rc})")

            tape_k = sim._get_tape_buf(b, k, dev)
            mb_ptr = _ptr(self.mberr_buf[k]) if self.mberr_buf is not None else ctypes.c_void_p(0)
            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_fwd(
                ctypes.byref(scfg),
                ctypes.byref(tcfg),
                with_tp,
                _ptr(self.q_buf[k]),
                _ptr(self.v_buf[k]),
                _ptr(self.ws_buf[k]),
                _ptr(self.ctrl_buf[k]),
                _ptr(self.a_nm_buf[k]),
                _ptr(self.pa_buf[k]),
                _ptr(friction),
                _ptr(com),
                _ptr(enc_bias),
                _ptr(self.ref_qpos_xyzw),
                _ptr(self.ref_body_pos),
                _ptr(self.ref_body_quat),
                _ptr(self.ref_body_lin),
                _ptr(self.ref_body_ang),
                _ptr(self.frame_buf[k + 1]),
                _ptr(self.frame_buf[k]),
                _ptr(self.fresh_u8[k]),
                0,
                _ptr(tape_k),
                int(sim.fwd_wpb),
                _ptr(self.q_buf[k + 1]),
                _ptr(self.v_buf[k + 1]),
                _ptr(self.ws_buf[k + 1]),
                _ptr(self.rew_buf[k]),
                _ptr(self.term_f_buf[k]),
                _ptr(self.prop_buf[k]),
                _ptr(self.anc_buf[k]),
                _ptr(self.rerr_buf[k]),
                ctypes.c_void_p(0),
                mb_ptr,
                st,
            )
            if rc != 0:
                raise RuntimeError(f"g1_launch_step_kin_bm_indexed_v4_fwd failed ({rc})")

            self.ep_cur.add_(1)
            bad_k = (~torch.isfinite(self.q_buf[k + 1]).all(dim=-1)) | (
                ~torch.isfinite(self.v_buf[k + 1]).all(dim=-1)
            )
            self.sim_failed.logical_or_(bad_k)
            term_k = (self.term_f_buf[k] > 0.5) | bad_k
            cend_k = self.frame_buf[k + 1] >= self.ref_last_i32[self.frame_buf[k + 1]]
            tout_k = self.ep_cur >= self.max_ep
            done_k = term_k | cend_k | tout_k
            if k == 0:
                self.term_0.copy_(term_k)
            if k < h - 1:
                self.early_ok.logical_and_(~(self.alive_buf[k] & done_k))
            else:
                self.boot_mask.copy_(self.alive_buf[k] & (~term_k))
            torch.logical_and(self.alive_buf[k], ~done_k, out=self.alive_buf[k + 1])

        # ---- TERMINAL STEP H BOOTSTRAP (FastActor + FastTargetCritic) ----
        if self.hist_buf is not None:
            self.hist_buf[h][:, :-1, :].copy_(self.hist_buf[h - 1][:, 1:, :])
            self.hist_buf[h][:, -1, :].copy_(self.prop_buf[h - 1].to(torch.bfloat16))
        if self.ori_ovr_buf is not None:
            self.ori_ovr_buf.copy_(
                self.task.compute_tilt_ori6d(self.q_buf[h], self.frame_buf[h].long())
            )
        pack_gsac_obs_bf16(
            self.prop_buf[h - 1],
            self.anc_buf[h - 1],
            self.rerr_buf[h - 1],
            self.frame_buf[h],
            self.ref_last_i32,
            self.goal_feat,
            friction,
            enc_bias,
            com,
            self.aobs_buf[h],
            self.cobs_H,
            goal_steps=self.task.goal_steps,
            deployable=self.deployable,
            hist_bf16=self.hist_buf[h] if self.hist_buf is not None else None,
            mberr=self.mberr_buf[h - 1] if self.use_mberr and self.mberr_buf is not None else None,
            ori_override=self.ori_ovr_buf,
        )
        a_H, _ = self.fast_actor.sample_fwd(
            self.aobs_buf[h],
            self.eps_buf[h - 1],
            self.actor_ws[h],
            deterministic=self.det_target,
            use_snapshot=use_snapshot,
        )
        disc_H = self.gamma ** h
        if self.grad_q_agg == "mean":
            w_boot = self.boot_mask.float() * (0.5 * disc_H)
            self.boot_scale[0].copy_(w_boot)
            self.boot_scale[1].copy_(w_boot)
            _, d_cobs_H, d_a_H = self.fast_critic.value_and_grad_input(
                self.cobs_H,
                a_H,
                self.crit_ws_H,
                use_target=True,
                use_snapshot=use_snapshot,
                scale=self.boot_scale,
            )
        else:
            logits_H = self.fast_critic.forward_logits(
                self.cobs_H, a_H, self.crit_ws_H, use_target=True, use_snapshot=use_snapshot
            )
            probs_H = torch.softmax(logits_H.float(), dim=-1)
            q_H = (probs_H * self.fast_critic.support.view(1, 1, -1)).sum(dim=-1)
            m0 = (q_H[0] <= q_H[1]).float() * self.boot_mask.float() * disc_H
            m1 = (q_H[0] > q_H[1]).float() * self.boot_mask.float() * disc_H
            self.boot_scale[0].copy_(m0)
            self.boot_scale[1].copy_(m1)
            _, d_cobs_H, d_a_H = self.fast_critic.value_and_grad_input(
                self.cobs_H,
                a_H,
                self.crit_ws_H,
                use_target=True,
                use_snapshot=use_snapshot,
                scale=self.boot_scale,
            )

        alpha_f = alpha.reshape(())
        rscale_f = reward_scale.reshape(())
        if not self.det_target:
            torch.mul(self.boot_mask.float(), -alpha_f * disc_H, out=self.d_logp_k)
        self.fast_actor.sample_bwd(
            d_a_H.sum(dim=0),
            None if self.det_target else self.d_logp_k,
            self.eps_buf[h - 1],
            self.actor_ws[h],
            deterministic=self.det_target,
            do_dw=False,
            d_obs_out=self.d_aobs_k,
            use_snapshot=use_snapshot,
        )

        # Combine d_cobs_H.sum(0) + d_aobs_H into (g_prop, g_anc, g_rerr, g_mberr, d_hist)
        self.gq.zero_()
        self.gv.zero_()
        self.gpa_next.zero_()
        dc_sum = d_cobs_H.sum(dim=0)  # [B, cobs_dim]
        h_off = self.obs_hist * 93

        if self.d_hist is not None and self.d_hist_tmp is not None:
            self.d_hist.copy_(self.d_aobs_k[:, :h_off].view(b, self.obs_hist, 93))
            torch.add(dc_sum[:, :93], self.d_hist[:, -1, :], out=self.g_prop)
            # Shift running history cotangent right for step H-1
            self.d_hist_tmp[:, 1:, :].copy_(self.d_hist[:, :-1, :])
            self.d_hist_tmp[:, 0, :].zero_()
            self.d_hist, self.d_hist_tmp = self.d_hist_tmp, self.d_hist
        else:
            torch.add(dc_sum[:, :93], self.d_aobs_k[:, :93], out=self.g_prop)

        if self.deployable:
            self.g_anc.copy_(dc_sum[:, 93:102])
            if self.ori_mode == "tilt_only":
                self._tilt_ori_vjp_into_gq(self.q_buf[h], self.frame_buf[h], self.d_aobs_k[:, h_off : h_off + 6])
            else:
                self.g_anc[:, 3:9].add_(self.d_aobs_k[:, h_off : h_off + 6])
            self.g_rerr.copy_(dc_sum[:, 102:106])
        else:
            torch.add(dc_sum[:, 93:102], self.d_aobs_k[:, h_off : h_off + 9], out=self.g_anc)
            torch.add(dc_sum[:, 102:106], self.d_aobs_k[:, h_off + 9 : h_off + 13], out=self.g_rerr)

        if self.g_mberr is not None:
            if self.use_mberr:
                self.g_mberr.copy_(dc_sum[:, 106 : 106 + BM_MBERR_DIM])
            else:
                self.g_mberr.zero_()

        # ---- REVERSE PASS: k = H-1 .. 0 ----
        gq_tot, gv_tot = sim._get_adj_tot_scratch(b, dev)
        for k in range(h - 1, -1, -1):
            disc_k = self.gamma ** k
            torch.mul(self.alive_buf[k].float(), rscale_f * disc_k, out=self.gr_k)
            if self.dense_w_t is not None and self.mberr_buf is not None and self.g_mberr is not None:
                dense_track_bonus_bwd_add(self.mberr_buf[k], self.gr_k, self.dense_w_t, self.g_mberr)

            tape_k = sim._get_tape_buf(b, k, dev)
            gmb_ptr = _ptr(self.g_mberr) if self.g_mberr is not None else ctypes.c_void_p(0)
            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                ctypes.byref(acfg),
                ctypes.byref(tcfg),
                with_tp,
                _ptr(tape_k),
                _ptr(self.q_buf[k + 1]),
                _ptr(self.v_buf[k + 1]),
                _ptr(self.ctrl_buf[k]),
                _ptr(self.a_nm_buf[k]),
                _ptr(self.pa_buf[k]),
                _ptr(friction),
                _ptr(com),
                _ptr(self.ref_qpos_xyzw),
                _ptr(self.ref_body_pos),
                _ptr(self.ref_body_quat),
                _ptr(self.ref_body_lin),
                _ptr(self.ref_body_ang),
                _ptr(self.frame_buf[k + 1]),
                _ptr(self.frame_buf[k]),
                _ptr(self.fresh_u8[k]),
                _ptr(self.gq),
                _ptr(self.gv),
                _ptr(self.gr_k),
                _ptr(self.g_prop),
                _ptr(self.g_anc),
                _ptr(self.g_rerr),
                gmb_ptr,
                _ptr(gq_tot),
                _ptr(gv_tot),
                _ptr(self.gq_in),
                _ptr(self.gv_in),
                _ptr(self.gctrl),
                _ptr(self.ga_bm),
                _ptr(self.gpa_bm),
                int(sim.adj_wpb),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"g1_launch_step_kin_bm_indexed_v4_bwd failed ({rc})")

            rc = sim._lib.g1_launch_ctrl_of_indexed_vjp(
                b,
                int(sim.residual_action),
                _ptr(self.a_nm_buf[k]),
                _ptr(self.frame_buf[k + 1]),
                _ptr(self.ref_qpos_xyzw),
                _ptr(self.gctrl),
                _ptr(self.ga_ctrl),
                st,
            )
            if rc != 0:
                raise RuntimeError(f"g1_launch_ctrl_of_indexed_vjp failed ({rc})")

            torch.add(self.ga_ctrl, self.ga_bm, out=self.ga_k)
            if k < h - 1:
                self.ga_k.add_(self.gpa_next)
            self.ga_k.mul_(self.action_range)

            if k > 0:
                if self.kappa > 0.0:
                    if self.sob_clip == "rms":
                        rms_clip_inplace(self.ga_k, kappa=self.kappa)
                    else:
                        sim.median_clip_inplace(self.ga_k, kappa=self.kappa)
                if not self.det_target:
                    torch.mul(self.alive_buf[k].float(), -alpha_f * disc_k, out=self.d_logp_k)
                self.fast_actor.sample_bwd(
                    self.ga_k,
                    None if self.det_target else self.d_logp_k,
                    self.eps_buf[k - 1],
                    self.actor_ws[k],
                    deterministic=self.det_target,
                    do_dw=False,
                    d_obs_out=self.d_aobs_k,
                    use_snapshot=use_snapshot,
                )
                self.gq.copy_(self.gq_in)
                self.gv.copy_(self.gv_in)
                self.gpa_next.copy_(self.gpa_bm)

                if self.d_hist is not None and self.d_hist_tmp is not None:
                    self.d_hist.add_(self.d_aobs_k[:, :h_off].view(b, self.obs_hist, 93))
                    self.g_prop.copy_(self.d_hist[:, -1, :])
                    self.d_hist_tmp[:, 1:, :].copy_(self.d_hist[:, :-1, :])
                    self.d_hist_tmp[:, 0, :].zero_()
                    self.d_hist, self.d_hist_tmp = self.d_hist_tmp, self.d_hist
                else:
                    self.g_prop.copy_(self.d_aobs_k[:, :93])

                if self.deployable:
                    self.g_anc.zero_()
                    if self.ori_mode == "tilt_only":
                        self._tilt_ori_vjp_into_gq(
                            self.q_buf[k], self.frame_buf[k], self.d_aobs_k[:, h_off : h_off + 6]
                        )
                    else:
                        self.g_anc[:, 3:9].copy_(self.d_aobs_k[:, h_off : h_off + 6])
                    self.g_rerr.zero_()
                else:
                    self.g_anc.copy_(self.d_aobs_k[:, h_off : h_off + 9])
                    self.g_rerr.copy_(self.d_aobs_k[:, h_off + 9 : h_off + 13])

                if self.g_mberr is not None:
                    self.g_mberr.zero_()

        # ---- FINALIZE g_a_targ + cotangent clip + stats (zero host sync!) ----
        base_valid = (~self.term_0) & self.early_ok & (~self.sim_failed)
        finite_row = torch.isfinite(self.ga_k).all(dim=-1)
        torch.logical_and(base_valid, finite_row, out=self.valid_mask)
        torch.where(self.valid_mask.unsqueeze(-1), self.ga_k, torch.zeros_like(self.ga_k), out=self.g_a_targ)

        if self.kappa > 0.0:
            self.clip_stats.zero_()
            if self.sob_clip == "rms":
                rms_clip_inplace(self.g_a_targ, kappa=self.kappa, stats_out=self.clip_stats)
            else:
                sim.median_clip_inplace(self.g_a_targ, kappa=self.kappa, stats_out=self.clip_stats)
            self.clip_frac_out.copy_(self.clip_stats[0])
        else:
            self.clip_frac_out.zero_()

        self.nonfin_frac_out.copy_((~finite_row).float().mean())
        self.valid_frac_out.copy_(self.valid_mask.float().mean())
        targ_norms = torch.linalg.norm(self.g_a_targ, dim=-1)
        denom = self.valid_mask.float().sum().clamp_min(1.0)
        self.targ_norm_out.copy_((targ_norms * self.valid_mask.float()).sum() / denom)
        return self.g_a_targ, self.valid_mask
