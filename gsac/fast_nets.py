"""Hardware-roofline BF16 Tensor-Core FastActor & FastDoubleCritic for GSAC V3.

Key architectural optimizations (zero algorithmic changes, 100% compatible with FlashSACActor
and FlashSACDoubleCritic checkpoints & evaluate_40_clips):
  - Zero 2B BatchNorm concatenation under LayerNorm/RMSNorm (instant 2x FLOP reduction!)
  - All weights packed into FlatGSACPack (FP32 master + persistent BF16 shadows + Polyak EMA)
  - Fused Triton UnitLayerNorm/SiLU/Residual, UnitRMSNorm, C51 TD+CE+dLogits, and Policy Head
  - Explicit zero-autograd reverse pass for Actor, Critic TD, Critic d_act-only, and Sobolev rollout
  - Zero-create_graph Exact Dual-Number Forward-over-Reverse Sobolev 2nd-order weight gradients
    using single-bmm [primal; tangent] stacked GEMMs (6-8x faster than eager create_graph=True!)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

from .fast_kernels import (
    FastRunningNorm,
    FlatGSACPack,
    _get_sm_count,
    c51_jvp_bwd,
    c51_td_loss_and_dlogits,
    c51_val_and_dlogits,
    fused_goal_tanh_emb_rms_fwd,
    fused_obs_norm_combine_bwd,
    fused_obs_norm_ens_norm_fwd,
    fused_obs_norm_split_ge_rms_fwd,
    fused_post_rms_scalar_head_fwd,
    hlg_target_val_loss_and_dlogits,
    hlg_td_loss_and_dlogits,
    reduce_partial_dw_db,
    unit_ln_bwd,
    unit_ln_fwd,
    unit_ln_jvp_bwd,
    unit_ln_jvp_fwd,
    unit_rms_bwd,
    unit_rms_fwd,
    unit_rms_jvp_bwd,
    unit_rms_jvp_fwd,
)
from .layers import EnsembleCategoricalValue, EnsembleScalarValue, RowRenormalizer, fused_explore_step
from .networks import FlashSACActor, FlashSACDoubleCritic
from .startup_align import hybrid_policy_head_bwd, hybrid_policy_head_fwd  # noqa: F401
from .sym import (
    FlatSymProjector,
    SymMap,
    build_actor_sym_specs,
    build_critic_sym_specs,
    cat_maps,
    split_sym_map,
    swap_map,
)
from .sym_fast_ops import (
    SymEigenBasis,
    actor_emb_rms_bwd_sym_hoist,
    add_sym_dw_even_half,
    add_sym_dw_gen,
    add_sym_dw_swap,
    fused_goal_tanh_emb_rms_sym_fwd,
    fused_logits_bias_to_val,
    fused_obs_norm_ens_rms_sym_fp8_fwd,
    fused_obs_norm_ens_rms_sym_fwd,
    fused_obs_norm_split_ge_rms_sym_fwd,
    fused_post_rms_scalar_head_sym_bwd,
    fused_post_rms_scalar_head_sym_fwd,
    fused_post_rms_sym_even_bwd,
    fused_post_rms_sym_even_fwd,
    goal_tanh_bwd_sym_batched,
    pack_sym_weight_even_half,
    pack_sym_weight_gen,
    pack_sym_weight_swap,
    quant_rows_to_fp8,
    reduce_partial_dw_db_sym,
    unit_ln_bwd_sym,
    unit_ln_fwd_sym,
    unit_ln_fwd_sym_fp8,
    unit_rms_bwd_primal_to_sym,
    unit_rms_bwd_sym_gen,
    unit_rms_fwd_sym_to_primal,
)

_LOG_2PI = tl.constexpr(math.log(2.0 * math.pi))
_LOG_2 = tl.constexpr(math.log(2.0))


# ============================================================================
# Fused Triton Packed Policy Head (Aligned 32/64, Tanh/Linear/Hybrid, Partial Bwd)
# ============================================================================


@triton.jit
def _packed_policy_head_fwd_kernel(
    MSRAW_PAD_ptr,  # [B, 2 * A_PAD] BF16 = h_post @ [mean_w_pad; std_w_pad]^T
    MB_ptr,         # [A_dim] FP32
    SB_ptr,         # [A_dim] FP32
    EPS_ptr,        # [B, A_dim] FP32
    ACT_ptr,        # [B, A_dim] FP32 out
    LOGP_ptr,       # [B] FP32 out
    RAW_ptr,        # [B, A_dim] FP32 saved
    LSTD_ptr,       # [B, A_dim] FP32 saved
    TH_ptr,         # [B, A_dim] FP32 saved
    B_rows,
    A_dim,
    A_PAD: tl.constexpr,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    beta,
    HEAD_MODE: tl.constexpr,     # 0=tanh (beta=0), 1=linear (beta=1), 2=hybrid
    DETERMINISTIC: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = pid * TILE_R + tl.arange(0, TILE_R)
    offs_a = tl.arange(0, BLOCK_A)
    mask_r = offs_r < B_rows
    mask_a = offs_a < A_dim
    mask = mask_r[:, None] & mask_a[None, :]
    pad_base = offs_r[:, None] * (2 * A_PAD)
    off = offs_r[:, None] * A_dim + offs_a[None, :]

    mraw = tl.load(MSRAW_PAD_ptr + pad_base + offs_a[None, :], mask=mask, other=0.0).to(tl.float32)
    sraw = tl.load(MSRAW_PAD_ptr + pad_base + A_PAD + offs_a[None, :], mask=mask, other=0.0).to(tl.float32)
    mb = tl.load(MB_ptr + offs_a, mask=mask_a, other=0.0).to(tl.float32)
    sb = tl.load(SB_ptr + offs_a, mask=mask_a, other=0.0).to(tl.float32)

    mean = mean_scale * mraw + mb[None, :]
    raw_ls = std_scale * sraw + sb[None, :]
    th = tl.extra.cuda.libdevice.tanh(raw_ls)
    half_span = 0.5 * (log_std_max - log_std_min)
    log_std = log_std_min + half_span * (1.0 + th)
    std = tl.exp(log_std)

    if DETERMINISTIC:
        if HEAD_MODE == 1:
            act = mean
        elif HEAD_MODE == 0:
            act = tl.extra.cuda.libdevice.tanh(mean)
        else:
            act = (1.0 - beta) * tl.extra.cuda.libdevice.tanh(mean) + beta * mean
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, mean, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + offs_r, tl.zeros((TILE_R,), dtype=tl.float32), mask=mask_r)
    else:
        eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
        raw_a = mean + std * eps
        if HEAD_MODE == 1:
            act = raw_a
            lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std, 0.0)
        elif HEAD_MODE == 0:
            act = tl.extra.cuda.libdevice.tanh(raw_a)
            neg2x = -2.0 * raw_a
            sp = tl.where(neg2x > 20.0, neg2x, tl.log(1.0 + tl.exp(tl.minimum(neg2x, 20.0))))
            ldj = 2.0 * (_LOG_2 - raw_a - sp)
            lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std - ldj, 0.0)
        else:
            one_m_b = 1.0 - beta
            t = tl.extra.cuda.libdevice.tanh(raw_a)
            act = one_m_b * t + beta * raw_a
            e = tl.exp(-2.0 * tl.abs(raw_a))
            sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
            ldj = tl.log(tl.maximum(one_m_b * sech2 + beta, 1e-30))
            lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std - ldj, 0.0)
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, raw_a, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + offs_r, tl.sum(lp_elem, axis=1), mask=mask_r)


@triton.jit
def _packed_policy_head_bwd_kernel(
    DACT_ptr,        # [B, A_dim] FP32
    DLOGP_ptr,       # [B] FP32
    EPS_ptr,         # [B, A_dim] FP32
    ACT_ptr,         # [B, A_dim] FP32 (= tanh(raw_a) for mode 0)
    RAW_ptr,         # [B, A_dim] FP32 (= raw_a for mode 2)
    LSTD_ptr,        # [B, A_dim] FP32
    TH_ptr,          # [B, A_dim] FP32
    DMSRAW_PAD_ptr,  # [B, 2 * A_PAD] BF16 out (zeroes padding cols!)
    DMB_ptr,         # [A_dim] FP32 (MODE=1 atomic)
    DSB_ptr,         # [A_dim] FP32 (MODE=1 atomic)
    PDMB_ptr,        # [GRID_G, A_dim] FP32 (MODE=2/3 partial)
    PDSB_ptr,        # [GRID_G, A_dim] FP32 (MODE=2/3 partial)
    B_rows,
    A_dim,
    A_PAD: tl.constexpr,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    beta,
    grad_scale,
    HEAD_MODE: tl.constexpr,     # 0=tanh, 1=linear, 2=hybrid
    HAS_DLOGP: tl.constexpr,
    DETERMINISTIC: tl.constexpr,
    HAS_GSCALE: tl.constexpr,
    MODE: tl.constexpr,          # 0=no_db, 1=atomic, 2=partial_init, 3=partial_accum
    GRID_G: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_A)
    mask = offs < A_dim
    mask_pad = offs < A_PAD
    half_span = 0.5 * (log_std_max - log_std_min)

    if MODE > 0:
        dmb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)
        dsb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)

    r = pid
    while r < B_rows:
        off = r * A_dim + offs
        da = tl.load(DACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GSCALE:
            da = da * grad_scale

        if HEAD_MODE == 1:
            if DETERMINISTIC:
                d_mean = da
                d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
            else:
                dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
                if HAS_GSCALE:
                    dlp = dlp * grad_scale
                eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
                lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
                th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
                std = tl.exp(lstd)
                d_mean = da
                d_lstd = da * (std * eps) - dlp
                d_raw_ls = d_lstd * (half_span * (1.0 - th * th))
        elif HEAD_MODE == 0:
            act = tl.load(ACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if DETERMINISTIC:
                d_mean = da * (1.0 - act * act)
                d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
            else:
                dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
                if HAS_GSCALE:
                    dlp = dlp * grad_scale
                eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
                lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
                th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
                std = tl.exp(lstd)
                d_raw = da * (1.0 - act * act) + dlp * (2.0 * act)
                d_mean = d_raw
                d_lstd = d_raw * (std * eps) - dlp
                d_raw_ls = d_lstd * (half_span * (1.0 - th * th))
        else:
            one_m_b = 1.0 - beta
            raw_a = tl.load(RAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
            t = tl.extra.cuda.libdevice.tanh(raw_a)
            e = tl.exp(-2.0 * tl.abs(raw_a))
            sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
            f_prime = one_m_b * sech2 + beta
            if DETERMINISTIC:
                d_mean = da * f_prime
                d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
            else:
                dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
                if HAS_GSCALE:
                    dlp = dlp * grad_scale
                eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
                lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
                th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
                std = tl.exp(lstd)
                d_neg_ldj = (2.0 * one_m_b * t * sech2) / tl.maximum(f_prime, 1e-30)
                d_raw = da * f_prime + dlp * d_neg_ldj
                d_mean = d_raw
                d_lstd = d_raw * (std * eps) - dlp
                d_raw_ls = d_lstd * (half_span * (1.0 - th * th))

        if MODE > 0:
            dmb_acc += tl.where(mask, d_mean, 0.0)
            dsb_acc += tl.where(mask, d_raw_ls, 0.0)

        pad_base = r * (2 * A_PAD)
        dm_out = tl.where(mask, d_mean * mean_scale, 0.0).to(tl.bfloat16)
        ds_out = tl.where(mask, d_raw_ls * std_scale, 0.0).to(tl.bfloat16)
        tl.store(DMSRAW_PAD_ptr + pad_base + offs, dm_out, mask=mask_pad)
        tl.store(DMSRAW_PAD_ptr + pad_base + A_PAD + offs, ds_out, mask=mask_pad)
        r += GRID_G

    if MODE == 1:
        tl.atomic_add(DMB_ptr + offs, dmb_acc, mask=mask)
        tl.atomic_add(DSB_ptr + offs, dsb_acc, mask=mask)
    elif MODE == 2:
        poff = pid * A_dim + offs
        tl.store(PDMB_ptr + poff, dmb_acc, mask=mask)
        tl.store(PDSB_ptr + poff, dsb_acc, mask=mask)
    elif MODE == 3:
        poff = pid * A_dim + offs
        dmb_acc += tl.load(PDMB_ptr + poff, mask=mask, other=0.0)
        dsb_acc += tl.load(PDSB_ptr + poff, mask=mask, other=0.0)
        tl.store(PDMB_ptr + poff, dmb_acc, mask=mask)
        tl.store(PDSB_ptr + poff, dsb_acc, mask=mask)


@triton.jit
def _packed_policy_mean_std_kernel(
    MSRAW_PAD_ptr,
    MB_ptr,
    SB_ptr,
    MEAN_ptr,
    STD_ptr,
    A_dim,
    A_PAD: tl.constexpr,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    BLOCK_A: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_A)
    mask = offs < A_dim
    pad_base = row * (2 * A_PAD)
    off = row * A_dim + offs
    mraw = tl.load(MSRAW_PAD_ptr + pad_base + offs, mask=mask, other=0.0).to(tl.float32)
    sraw = tl.load(MSRAW_PAD_ptr + pad_base + A_PAD + offs, mask=mask, other=0.0).to(tl.float32)
    mb = tl.load(MB_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sb = tl.load(SB_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean = mean_scale * mraw + mb
    raw_ls = std_scale * sraw + sb
    th = tl.extra.cuda.libdevice.tanh(raw_ls)
    log_std = log_std_min + 0.5 * (log_std_max - log_std_min) * (1.0 + th)
    tl.store(MEAN_ptr + off, mean, mask=mask)
    tl.store(STD_ptr + off, tl.exp(log_std), mask=mask)


# ============================================================================
# Legacy Policy Head Kernels (kept for external callers if any)
# ============================================================================


@triton.jit
def _policy_head_fwd_kernel(
    MRAW_ptr,   # [B, A] = h @ mean_w^T
    SRAW_ptr,   # [B, A] = h @ std_w^T
    MB_ptr,     # [A]
    SB_ptr,     # [A]
    EPS_ptr,    # [B, A]
    ACT_ptr,    # [B, A] FP32 out
    LOGP_ptr,   # [B]    FP32 out
    RAW_ptr,    # [B, A] FP32 saved (raw_action = mean + std * eps)
    LSTD_ptr,   # [B, A] FP32 saved (log_std)
    TH_ptr,     # [B, A] FP32 saved (tanh(raw_log_std))
    A_dim,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    DETERMINISTIC: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_A)
    mask = offs < A_dim
    off = row * A_dim + offs

    mraw = tl.load(MRAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sraw = tl.load(SRAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
    mb = tl.load(MB_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sb = tl.load(SB_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    mean = mean_scale * mraw + mb
    raw_ls = std_scale * sraw + sb
    th = tl.extra.cuda.libdevice.tanh(raw_ls)
    half_span = 0.5 * (log_std_max - log_std_min)
    log_std = log_std_min + half_span * (1.0 + th)
    std = tl.exp(log_std)

    if DETERMINISTIC:
        act = tl.extra.cuda.libdevice.tanh(mean)
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, mean, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + row, 0.0)
    else:
        eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
        raw_a = mean + std * eps
        act = tl.extra.cuda.libdevice.tanh(raw_a)
        # safe_tanh_log_det_jacobian = 2*(log2 - x - softplus(-2x))
        neg2x = -2.0 * raw_a
        sp = tl.where(neg2x > 20.0, neg2x, tl.log(1.0 + tl.exp(tl.minimum(neg2x, 20.0))))
        ldj = 2.0 * (_LOG_2 - raw_a - sp)
        lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std - ldj, 0.0)
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, raw_a, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + row, tl.sum(lp_elem, axis=0))


@triton.jit
def _policy_head_bwd_kernel(
    DACT_ptr,    # [B, A] FP32
    DLOGP_ptr,   # [B]    FP32 (scalar cotangent per row on log_prob)
    EPS_ptr,     # [B, A] FP32
    ACT_ptr,     # [B, A] FP32 (= tanh(raw_a))
    LSTD_ptr,    # [B, A] FP32
    TH_ptr,      # [B, A] FP32
    DMRAW_ptr,   # [B, A] BF16 out (cotangent w.r.t. mraw = h @ mean_w^T)
    DSRAW_ptr,   # [B, A] BF16 out (cotangent w.r.t. sraw = h @ std_w^T)
    DMB_ptr,     # [A]    FP32 atomic out (if DO_DB)
    DSB_ptr,     # [A]    FP32 atomic out (if DO_DB)
    B_rows,
    A_dim,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    HAS_DLOGP: tl.constexpr,
    DETERMINISTIC: tl.constexpr,
    DO_DB: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    pid = tl.program_id(0)
    r0 = pid * ROWS_PER_CTA
    r1 = tl.minimum(r0 + ROWS_PER_CTA, B_rows)
    offs = tl.arange(0, BLOCK_A)
    mask = offs < A_dim
    half_span = 0.5 * (log_std_max - log_std_min)

    if DO_DB:
        dmb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)
        dsb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)

    for r in range(r0, r1):
        off = r * A_dim + offs
        da = tl.load(DACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
        act = tl.load(ACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
        # d(tanh(raw))/d(raw) = 1 - act^2
        # d(-ldj)/d(raw) = 2 * tanh(raw) = 2 * act! (Exact: d/dx [2(x + log(1+e^-2x) - log2)] = 2(1 - 2/(1+e^2x)) = 2*tanh(x)!)
        if DETERMINISTIC:
            d_raw = da * (1.0 - act * act)
            d_mean = d_raw
            d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
        else:
            dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
            eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
            lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
            th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
            std = tl.exp(lstd)

            # dL/d(raw_a) = da * (1 - act^2) + dlp * (-2 * act)
            # Check sign of ldj: log_prob = ... - ldj where ldj = log(1 - tanh^2(x)).
            # d/dx[-log(1 - tanh^2(x))] = -(-2*tanh(x)*(1-tanh^2(x))) / (1-tanh^2(x)) = +2*tanh(x)!
            # Wait: let's check! ldj = log(sech^2(x)) = -2*log(cosh(x)), so -ldj = +2*log(cosh(x)),
            # derivative of +2*log(cosh(x)) is +2*tanh(x) = +2*act!
            d_raw = da * (1.0 - act * act) + dlp * (2.0 * act)
            d_mean = d_raw
            d_lstd = d_raw * (std * eps) - dlp
            d_raw_ls = d_lstd * (half_span * (1.0 - th * th))

        if DO_DB:
            dmb_acc += tl.where(mask, d_mean, 0.0)
            dsb_acc += tl.where(mask, d_raw_ls, 0.0)

        tl.store(DMRAW_ptr + off, (d_mean * mean_scale).to(tl.bfloat16), mask=mask)
        tl.store(DSRAW_ptr + off, (d_raw_ls * std_scale).to(tl.bfloat16), mask=mask)

    if DO_DB:
        tl.atomic_add(DMB_ptr + offs, dmb_acc, mask=mask)
        tl.atomic_add(DSB_ptr + offs, dsb_acc, mask=mask)


@triton.jit
def _policy_mean_std_kernel(
    MRAW_ptr,
    SRAW_ptr,
    MB_ptr,
    SB_ptr,
    MEAN_ptr,
    STD_ptr,
    A_dim,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    BLOCK_A: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_A)
    mask = offs < A_dim
    off = row * A_dim + offs
    mraw = tl.load(MRAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sraw = tl.load(SRAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
    mb = tl.load(MB_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sb = tl.load(SB_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean = mean_scale * mraw + mb
    raw_ls = std_scale * sraw + sb
    th = tl.extra.cuda.libdevice.tanh(raw_ls)
    log_std = log_std_min + 0.5 * (log_std_max - log_std_min) * (1.0 + th)
    tl.store(MEAN_ptr + off, mean, mask=mask)
    tl.store(STD_ptr + off, tl.exp(log_std), mask=mask)


# ============================================================================
# Fused Triton Goal-Bottleneck Tanh & Fast Scalar Critic Head Kernels
# ============================================================================


@triton.jit
def _goal_tanh_fwd_kernel(
    ZRAW_ptr,     # [B, Z] BF16
    ZB_ptr,       # [Z]    FP32
    Z_FP32_ptr,   # [B, Z] FP32 out (saved for exact bwd)
    X_CAT_ptr,    # [B, trunk_in_dim] BF16 out (writes [:, prop_dim:prop_dim+Z])
    Z_dim,
    prop_dim,
    trunk_in_dim,
    BLOCK_Z: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_Z)
    mask = offs < Z_dim
    zraw = tl.load(ZRAW_ptr + row * Z_dim + offs, mask=mask, other=0.0).to(tl.float32)
    zb = tl.load(ZB_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.extra.cuda.libdevice.tanh(zraw + zb)
    tl.store(Z_FP32_ptr + row * Z_dim + offs, z, mask=mask)
    tl.store(X_CAT_ptr + row * trunk_in_dim + prop_dim + offs, z.to(tl.bfloat16), mask=mask)


@triton.jit
def _goal_tanh_bwd_kernel(
    GX_CAT_ptr,   # [B, trunk_in_dim] FP32/BF16 (reads [:, prop_dim:prop_dim+Z])
    Z_FP32_ptr,   # [B, Z] FP32
    DZRAW_ptr,    # [B, Z] BF16 out
    DZB_ptr,      # [Z]    FP32 atomic out (MODE=1)
    PDZB_ptr,     # [GRID_G, Z] FP32 partial out (MODE=2/3)
    B_rows,
    Z_dim,
    prop_dim,
    trunk_in_dim,
    MODE: tl.constexpr,          # 0=no_db, 1=atomic, 2=partial_init, 3=partial_accum
    GRID_G: tl.constexpr,
    BLOCK_Z: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_Z)
    mask = offs < Z_dim
    if MODE > 0:
        dzb_acc = tl.zeros((BLOCK_Z,), dtype=tl.float32)
    r = pid
    while r < B_rows:
        gz = tl.load(GX_CAT_ptr + r * trunk_in_dim + prop_dim + offs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(Z_FP32_ptr + r * Z_dim + offs, mask=mask, other=0.0).to(tl.float32)
        dz = gz * (1.0 - z * z)
        tl.store(DZRAW_ptr + r * Z_dim + offs, dz.to(tl.bfloat16), mask=mask)
        if MODE > 0:
            dzb_acc += tl.where(mask, dz, 0.0)
        r += GRID_G
    if MODE == 1:
        tl.atomic_add(DZB_ptr + offs, dzb_acc, mask=mask)
    elif MODE == 2:
        tl.store(PDZB_ptr + pid * Z_dim + offs, dzb_acc, mask=mask)
    elif MODE == 3:
        poff = pid * Z_dim + offs
        dzb_acc += tl.load(PDZB_ptr + poff, mask=mask, other=0.0)
        tl.store(PDZB_ptr + poff, dzb_acc, mask=mask)


@triton.jit
def _scalar_head_fwd_kernel(
    H_ptr,       # [E, B, H] BF16
    W_ptr,       # [E, 1, H] FP32
    B_ptr,       # [E, 1]    FP32
    V_ptr,       # [E, B]    FP32 out
    B_rows,
    H_dim,
    BLOCK_H: tl.constexpr,
):
    """Exact FP32 dot-product scalar value head (zero BF16 output quantization)."""
    row = tl.program_id(0)
    e = row // B_rows
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H_dim
    h = tl.load(H_ptr + row * H_dim + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + e * H_dim + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + e).to(tl.float32)
    v = tl.sum(tl.where(mask, h * w, 0.0), axis=0) + b
    tl.store(V_ptr + row, v)


@triton.jit
def _scalar_target_val_loss_kernel(
    V_ptr,        # [E, B] FP32
    TARG_ptr,     # [B]    FP32
    VALID_ptr,    # [B]    FP32 (or dummy)
    DVAL_ptr,     # [E, B] FP32 out
    LOSS_ptr,     # [1]    FP32 atomic out
    QMEAN_ptr,    # [1]    FP32 atomic out
    B_rows,
    loss_weight,
    huber_delta,
    E_NUM: tl.constexpr,
    HAS_VALID: tl.constexpr,
    USE_HUBER: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-launch scalar Huber/MSE value loss + exact FP32 dV (zero HLG erf/softmax)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < B_rows
    y = tl.load(TARG_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w_v = tl.load(VALID_ptr + offs, mask=mask, other=0.0).to(tl.float32) if HAS_VALID else 1.0
    inv_n = 1.0 / (E_NUM * B_rows)
    grad_s = inv_n * loss_weight * w_v

    loss_sum = 0.0
    qmean_sum = 0.0
    for e in tl.static_range(E_NUM):
        v_off = e * B_rows + offs
        v = tl.load(V_ptr + v_off, mask=mask, other=0.0).to(tl.float32)
        diff = v - y
        if USE_HUBER:
            ad = tl.abs(diff)
            loss_i = tl.where(ad <= huber_delta, 0.5 * diff * diff, huber_delta * (ad - 0.5 * huber_delta))
            dv = tl.minimum(tl.maximum(diff, -huber_delta), huber_delta) * grad_s
        else:
            loss_i = 0.5 * diff * diff
            dv = diff * grad_s
        tl.store(DVAL_ptr + v_off, dv, mask=mask)
        loss_sum += tl.sum(tl.where(mask, loss_i * inv_n * w_v, 0.0), axis=0)
        qmean_sum += tl.sum(tl.where(mask, v * inv_n, 0.0), axis=0)

    tl.atomic_add(LOSS_ptr, loss_sum)
    tl.atomic_add(QMEAN_ptr, qmean_sum)


@triton.jit
def _scalar_td_loss_kernel(
    NEXT_V_ptr,    # [E, B] FP32/BF16
    PRED_V_ptr,    # [E, B] FP32
    REW_ptr,       # [B]    FP32
    DONE_ptr,      # [B]    FP32
    TRUNC_ptr,     # [B]    FP32
    ENT_ptr,       # [B]    FP32
    INV_DENOM_ptr, # [1]    FP32
    GAMMA_N_ptr,   # [B]    FP32
    DVAL_ptr,      # [E, B] FP32 out
    LOSS_ptr,      # [1]    FP32 atomic out
    QMEAN_ptr,     # [1]    FP32 atomic out
    TD_ABS_ptr,    # [B]    FP32 out
    B_rows,
    gamma,
    loss_weight,
    huber_delta,
    E_NUM: tl.constexpr,
    USE_GAMMA_N: tl.constexpr,
    WRITE_TD_ABS: tl.constexpr,
    USE_HUBER: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-launch 1-step Bellman TD Huber/MSE loss + exact FP32 dV for scalar Double Critic."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < B_rows

    v_next_min = tl.load(NEXT_V_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    for e in tl.static_range(1, E_NUM):
        vn = tl.load(NEXT_V_ptr + e * B_rows + offs, mask=mask, other=0.0).to(tl.float32)
        v_next_min = tl.minimum(v_next_min, vn)

    inv_den = tl.load(INV_DENOM_ptr)
    r = tl.load(REW_ptr + offs, mask=mask, other=0.0).to(tl.float32) * inv_den
    dn = tl.load(DONE_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tr = tl.load(TRUNC_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ent = tl.load(ENT_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    boot = tl.minimum(tl.maximum(1.0 - dn + tr, 0.0), 1.0)
    g_eff = tl.load(GAMMA_N_ptr + offs, mask=mask, other=gamma).to(tl.float32) if USE_GAMMA_N else gamma
    y = r + boot * g_eff * (v_next_min - ent)

    inv_n = 1.0 / (E_NUM * B_rows)
    grad_s = inv_n * loss_weight
    loss_sum = 0.0
    qmean_sum = 0.0
    v_avg = tl.zeros((BLOCK_B,), dtype=tl.float32)

    for e in tl.static_range(E_NUM):
        v_off = e * B_rows + offs
        v = tl.load(PRED_V_ptr + v_off, mask=mask, other=0.0).to(tl.float32)
        v_avg += v * (1.0 / E_NUM)
        diff = v - y
        if USE_HUBER:
            ad = tl.abs(diff)
            loss_i = tl.where(ad <= huber_delta, 0.5 * diff * diff, huber_delta * (ad - 0.5 * huber_delta))
            dv = tl.minimum(tl.maximum(diff, -huber_delta), huber_delta) * grad_s
        else:
            loss_i = 0.5 * diff * diff
            dv = diff * grad_s
        tl.store(DVAL_ptr + v_off, dv, mask=mask)
        loss_sum += tl.sum(tl.where(mask, loss_i * inv_n, 0.0), axis=0)
        qmean_sum += tl.sum(tl.where(mask, v * inv_n, 0.0), axis=0)

    if WRITE_TD_ABS:
        tl.store(TD_ABS_ptr + offs, tl.abs(y - v_avg), mask=mask)
    tl.atomic_add(LOSS_ptr, loss_sum)
    tl.atomic_add(QMEAN_ptr, qmean_sum)


@triton.jit
def _scalar_head_bwd_kernel(
    DVAL_ptr,     # [E, B]    FP32 (used when HAS_DVAL=True)
    H_ptr,        # [E, B, H] BF16
    W_ptr,        # [E, 1, H] FP32
    GH_ptr,       # [E, B, H] BF16 out
    DW_ptr,       # [E, 1, H] FP32 atomic out (if DO_DW)
    DB_ptr,       # [E, 1]    FP32 atomic out (if DO_DW)
    B_rows,
    H_dim,
    CONST_SCALE,
    HAS_DVAL: tl.constexpr,
    DO_DW: tl.constexpr,
    GRID_PER_E: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused 2D grid-stride scalar value head backward: gh = dv * w + low-contention atomic dW/dB."""
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs_h = tl.arange(0, BLOCK_H)
    offs_r = tl.arange(0, TILE_R)
    mask_h = offs_h < H_dim
    w_off = e * H_dim + offs_h
    w = tl.load(W_ptr + w_off, mask=mask_h, other=0.0).to(tl.float32)

    if DO_DW:
        dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        db_acc = 0.0

    ebase = e * B_rows
    tile_idx = local_pid
    num_tiles = tl.cdiv(B_rows, TILE_R)
    while tile_idx < num_tiles:
        rows = tile_idx * TILE_R + offs_r
        mask_r = rows < B_rows
        mask = mask_r[:, None] & mask_h[None, :]
        if HAS_DVAL:
            dv = tl.load(DVAL_ptr + ebase + rows, mask=mask_r, other=0.0).to(tl.float32)
        else:
            dv = tl.where(mask_r, CONST_SCALE, 0.0)
        h_ptrs = (ebase + rows)[:, None] * H_dim + offs_h[None, :]
        tl.store(GH_ptr + h_ptrs, (dv[:, None] * w[None, :]).to(tl.bfloat16), mask=mask)
        if DO_DW:
            h = tl.load(H_ptr + h_ptrs, mask=mask, other=0.0).to(tl.float32)
            dw_acc += tl.sum(tl.where(mask, dv[:, None] * h, 0.0), axis=0)
            db_acc += tl.sum(dv, axis=0)
        tile_idx += GRID_PER_E

    if DO_DW:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask_h)
        tl.atomic_add(DB_ptr + e, db_acc)


# ============================================================================
# FastActor (FlatGSACPack-backed, BF16 Tensor Core, Zero-Autograd, Graph-Safe)
# ============================================================================


class _ActorWorkspace:
    def __init__(
        self,
        batch: int,
        in_dim: int,
        h_dim: int,
        a_dim: int,
        n_blocks: int,
        dev: torch.device,
        *,
        goal_dim: int = 0,
        goal_enc_dim: int = 0,
        goal_enc_hidden: tuple[int, ...] = (),
        goal_skip_dim: int = 0,
        hidden_dims: tuple[int, ...] | None = None,
        sym_trunk_basis: SymEigenBasis | None = None,
        sym_goal_basis: SymEigenBasis | None = None,
        _skip_alloc: bool = False,
    ):
        self.batch = batch
        self.has_goal_enc = goal_enc_dim > 0
        self.is_pyramid = hidden_dims is not None
        self.use_sym_fast = sym_trunk_basis is not None
        self.a_dim_pad = ((a_dim + 7) // 8) * 8
        self._defer_slab: _ActorDeferredSlab | None = None
        self._defer_step_idx: int = -1
        if _skip_alloc:
            return
        prop_dim = in_dim - goal_dim if self.has_goal_enc else in_dim
        direct_dim = prop_dim + int(goal_skip_dim) if self.has_goal_enc else in_dim
        trunk_in_dim = direct_dim + goal_enc_dim if self.has_goal_enc else in_dim
        trunk_in_dim_pad = ((trunk_in_dim + 31) // 32) * 32
        out_h_dim = int(hidden_dims[-1]) if hidden_dims is not None else int(h_dim)

        # Input & optional GoalBottleneckEncoder buffers
        if self.has_goal_enc:
            self.x_raw_norm = torch.empty((batch, in_dim), dtype=torch.bfloat16, device=dev)
            self.prop_norm_buf = torch.empty((batch, prop_dim), dtype=torch.bfloat16, device=dev)
            self.g_x_in = torch.empty((batch, goal_dim), dtype=torch.bfloat16, device=dev)
            self.g_in_ln = torch.empty((batch, goal_dim), dtype=torch.bfloat16, device=dev)
            self.g_in_m = torch.empty((batch,), dtype=torch.float32, device=dev)
            self.g_in_r = torch.empty((batch,), dtype=torch.float32, device=dev)
            self.g_z = [torch.empty((batch, eh), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
            self.g_a = [torch.empty((batch, eh), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
            self.g_m = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in goal_enc_hidden]
            self.g_r = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in goal_enc_hidden]
            self.z_raw = torch.empty((batch, goal_enc_dim), dtype=torch.bfloat16, device=dev)
            self.z_fp32 = torch.empty((batch, goal_enc_dim), dtype=torch.float32, device=dev)
            self.x_in = torch.empty((batch, trunk_in_dim), dtype=torch.bfloat16, device=dev)
            # Goal encoder backward scratch
            self.gx_cat = torch.empty((batch, trunk_in_dim), dtype=torch.float32, device=dev)
            self.dz_pre = torch.empty((batch, goal_enc_dim), dtype=torch.bfloat16, device=dev)
            self.dg_a = [torch.empty((batch, eh), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
            self.dg_z = [torch.empty((batch, eh), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
            self.dg_in_ln = torch.empty((batch, goal_dim), dtype=torch.bfloat16, device=dev)
            self.dg_x_in = torch.empty((batch, goal_dim), dtype=torch.float32, device=dev)
        else:
            self.x_in = torch.empty((batch, in_dim), dtype=torch.bfloat16, device=dev)
            self.x_raw_norm = self.x_in

        # Keep ws.x_ln exact [B, trunk_in_dim] for external eval hooks (real_ema_stream.py);
        # ws.x_ln_pad is 32-aligned [B, trunk_in_dim_pad] (e.g. 1000->1024) for 161 TFLOPS TC GEMMs!
        self.x_ln = torch.empty((batch, trunk_in_dim), dtype=torch.bfloat16, device=dev)
        self.x_ln_pad = (
            torch.empty((batch, trunk_in_dim_pad), dtype=torch.bfloat16, device=dev)
            if trunk_in_dim_pad != trunk_in_dim
            else self.x_ln
        )
        self.emb_m = torch.empty((batch,), dtype=torch.float32, device=dev)
        self.emb_r = torch.empty((batch,), dtype=torch.float32, device=dev)

        if self.is_pyramid:
            assert hidden_dims is not None
            self.p_z = [torch.empty((batch, d), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
            self.p_a = [torch.empty((batch, d), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
            self.p_m = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in hidden_dims]
            self.p_r = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in hidden_dims]
            self.gp_a = [torch.empty((batch, d), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
            self.gp_z = [torch.empty((batch, d), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
            self.h_in = []
        else:
            # h_in[k] = input to block k; h_in[n_blocks] = post-blocks trunk
            self.h_in = [torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks + 1)]
            self.z1 = [torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
            self.a1 = [torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
            self.m1 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
            self.r1 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
            self.z2 = [torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
            self.m2 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
            self.r2 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
            self.gz2 = torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev)
            self.ga1 = torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev)
            self.gz1 = torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev)

        self.h_post = torch.empty((batch, out_h_dim), dtype=torch.bfloat16, device=dev)
        self.post_r = torch.empty((batch,), dtype=torch.float32, device=dev)
        self.msraw_pad = torch.empty((batch, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        self.mraw = torch.empty((batch, a_dim), dtype=torch.bfloat16, device=dev)
        self.sraw = torch.empty((batch, a_dim), dtype=torch.bfloat16, device=dev)

        # Saved policy head state
        self.raw_a = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.lstd = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.th = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.act = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.logp = torch.empty((batch,), dtype=torch.float32, device=dev)
        self.mean_buf = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.std_buf = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)

        # Backward scratch
        self.dmsraw_pad = torch.empty((batch, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        self.dmraw = torch.empty((batch, a_dim), dtype=torch.bfloat16, device=dev)
        self.dsraw = torch.empty((batch, a_dim), dtype=torch.bfloat16, device=dev)
        self.gh = torch.empty((batch, out_h_dim), dtype=torch.bfloat16, device=dev)
        self.gh_tmp = torch.empty((batch, out_h_dim), dtype=torch.bfloat16, device=dev)
        self.gx_ln = torch.empty((batch, trunk_in_dim), dtype=torch.bfloat16, device=dev)
        self.gx_ln_pad = (
            torch.empty((batch, trunk_in_dim_pad), dtype=torch.bfloat16, device=dev)
            if trunk_in_dim_pad != trunk_in_dim
            else self.gx_ln
        )
        if sym_trunk_basis is not None:
            self.x_p = torch.empty((batch, sym_trunk_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
            self.x_m = torch.empty((batch, sym_trunk_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
            self.gx_p = torch.empty((batch, sym_trunk_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
            self.gx_m = torch.empty((batch, sym_trunk_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
            self.gh_pm = torch.empty((2, batch, out_h_dim // 2), dtype=torch.bfloat16, device=dev)
            self.gh_tmp_pm = torch.empty((2, batch, out_h_dim // 2), dtype=torch.bfloat16, device=dev)
            if self.has_goal_enc:
                assert sym_goal_basis is not None
                self.g_in_p = torch.empty((batch, sym_goal_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
                self.g_in_m = torch.empty((batch, sym_goal_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
                self.dg_in_p = torch.empty((batch, sym_goal_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
                self.dg_in_m = torch.empty((batch, sym_goal_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
                self.g_z_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
                self.g_a_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
                self.dg_a_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
                self.dg_z_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
                self.z_raw_pm = torch.empty((2, batch, goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
                self.dz_pre_pm = torch.empty((2, batch, goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
                self.gz_post = torch.empty((batch, goal_enc_dim), dtype=torch.float32, device=dev)
            if self.is_pyramid:
                assert hidden_dims is not None
                self.p_z_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
                self.p_a_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
                self.gp_a_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
                self.gp_z_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
            else:
                self.h_in_pm = [torch.empty((2, batch, h_dim // 2), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks + 1)]
                self.z1_pm = [torch.empty((2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
                self.a1_pm = [torch.empty((2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
                self.z2_pm = [torch.empty((2, batch, h_dim // 2), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
                self.gz2_pm = torch.empty((2, batch, h_dim // 2), dtype=torch.bfloat16, device=dev)
                self.ga1_pm = torch.empty((2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev)
                self.gz1_pm = torch.empty((2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev)


class _ActorDeferredSlab:
    """Contiguous [H, B, dim] activation & grad slab for zero-copy batched H-step dW + zero-atomic LN/RMS."""

    def __init__(self, actor: "FastActor", batch: int, horizon: int):
        dev = actor.device
        h, b = int(horizon), int(batch)
        self.batch = b
        self.horizon = h
        self.a_dim_pad = actor.a_dim_pad
        self.has_goal_enc = actor.has_goal_enc
        self.is_pyramid = actor.is_pyramid
        self.use_sym_fast = actor.use_sym_fast_gemm
        self.partial_is_sym: dict[int, bool] = {}

        # Shared 1-step scratch (not needed across steps -> saves VRAM vs H separate workspaces!)
        shared_msraw_pad = torch.empty((b, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        shared_mraw = torch.empty((b, actor.a_dim), dtype=torch.bfloat16, device=dev)
        shared_sraw = torch.empty((b, actor.a_dim), dtype=torch.bfloat16, device=dev)
        shared_mean_buf = torch.empty((b, actor.a_dim), dtype=torch.float32, device=dev)
        shared_std_buf = torch.empty((b, actor.a_dim), dtype=torch.float32, device=dev)
        shared_dmraw = torch.empty((b, actor.a_dim), dtype=torch.bfloat16, device=dev)
        shared_dsraw = torch.empty((b, actor.a_dim), dtype=torch.bfloat16, device=dev)
        shared_gh = torch.empty((b, actor.out_h_dim), dtype=torch.bfloat16, device=dev)
        shared_gh_tmp = torch.empty((b, actor.out_h_dim), dtype=torch.bfloat16, device=dev)
        shared_gx_ln = torch.empty((b, actor.trunk_in_dim), dtype=torch.bfloat16, device=dev)
        shared_gx_ln_pad = (
            torch.empty((b, actor.trunk_in_dim_pad), dtype=torch.bfloat16, device=dev)
            if actor.trunk_in_dim_pad != actor.trunk_in_dim
            else shared_gx_ln
        )
        shared_x_ln = torch.empty((b, actor.trunk_in_dim), dtype=torch.bfloat16, device=dev)

        # Contiguous [H, B, dim] forward activations & backward dW-input grads
        self.h_post_all = torch.empty((h, b, actor.out_h_dim), dtype=torch.bfloat16, device=dev)
        self.post_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)
        self.dmsraw_pad_all = torch.empty((h, b, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        self.raw_a_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.lstd_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.th_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.act_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.logp_all = torch.empty((h, b), dtype=torch.float32, device=dev)

        self.emb_m_all = torch.empty((h, b), dtype=torch.float32, device=dev)
        self.emb_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)

        if self.use_sym_fast:
            tb = actor._trunk_basis
            assert tb is not None
            self.x_in_all = torch.empty((h, b, actor.trunk_in_dim), dtype=torch.bfloat16, device=dev)
            self.x_p_all = torch.empty((h, b, tb.d_plus_pad), dtype=torch.bfloat16, device=dev)
            self.x_m_all = torch.empty((h, b, tb.d_minus_pad), dtype=torch.bfloat16, device=dev)
            shared_gx_p = torch.empty((b, tb.d_plus_pad), dtype=torch.bfloat16, device=dev)
            shared_gx_m = torch.empty((b, tb.d_minus_pad), dtype=torch.bfloat16, device=dev)
            shared_gh_pm = torch.empty((2, b, actor.out_h_dim // 2), dtype=torch.bfloat16, device=dev)
            shared_gh_tmp_pm = torch.empty((2, b, actor.out_h_dim // 2), dtype=torch.bfloat16, device=dev)

            if self.has_goal_enc:
                gb = actor._goal_basis
                assert gb is not None
                self.g_x_in_all = torch.empty((h, b, actor.goal_dim), dtype=torch.bfloat16, device=dev)
                self.g_in_p_all = torch.empty((h, b, gb.d_plus_pad), dtype=torch.bfloat16, device=dev)
                self.g_in_m_all = torch.empty((h, b, gb.d_minus_pad), dtype=torch.bfloat16, device=dev)
                self.g_in_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)
                self.g_z_pm_all = [torch.empty((2, h, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                self.g_a_pm_all = [torch.empty((2, h, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                self.g_m_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.goal_enc_hidden]
                self.g_r_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.goal_enc_hidden]
                self.z_fp32_all = torch.empty((h, b, actor.goal_enc_dim), dtype=torch.float32, device=dev)
                self.gz_post_all = torch.empty((h, b, actor.goal_enc_dim), dtype=torch.float32, device=dev)
                self.dz_pre_pm_all = torch.empty((2, h, b, actor.goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
                self.dg_z_pm_all = [torch.empty((2, h, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                # Batched GoalEnc bwd scratch (used once per iter in finalize_batched_dw when hoisted!)
                self.dg_a_pm_batched = [torch.empty((2, h * b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                self.dg_in_p_batched = torch.empty((h * b, gb.d_plus_pad), dtype=torch.bfloat16, device=dev)
                self.dg_in_m_batched = torch.empty((h * b, gb.d_minus_pad), dtype=torch.bfloat16, device=dev)
                shared_z_raw_pm = torch.empty((2, b, actor.goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
                shared_dg_a_pm = [torch.empty((2, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                shared_dg_in_p = torch.empty((b, gb.d_plus_pad), dtype=torch.bfloat16, device=dev)
                shared_dg_in_m = torch.empty((b, gb.d_minus_pad), dtype=torch.bfloat16, device=dev)
                shared_dg_x_in = torch.empty((b, actor.goal_dim), dtype=torch.float32, device=dev)

            if self.is_pyramid:
                assert actor.hidden_dims is not None
                self.p_z_pm_all = [torch.empty((2, h, b, d // 2), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
                self.p_a_pm_all = [torch.empty((2, h, b, d // 2), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
                self.p_m_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.hidden_dims]
                self.p_r_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.hidden_dims]
                self.gp_z_pm_all = [torch.empty((2, h, b, d // 2), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
                shared_gp_a_pm = [torch.empty((2, b, d // 2), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
            else:
                nb = actor.n_blocks
                hd = actor.h_dim
                self.h_in_pm_all = [torch.empty((2, h, b, hd // 2), dtype=torch.bfloat16, device=dev) for _ in range(nb + 1)]
                self.z1_pm_all = [torch.empty((2, h, b, 2 * hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.a1_pm_all = [torch.empty((2, h, b, 2 * hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.m1_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.r1_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.z2_pm_all = [torch.empty((2, h, b, hd // 2), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.m2_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.r2_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.gz2_pm_all = [torch.empty((2, h, b, hd // 2), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.gz1_pm_all = [torch.empty((2, h, b, 2 * hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.gh_emb_pm_all = torch.empty((2, h, b, hd // 2), dtype=torch.bfloat16, device=dev)
                shared_ga1_pm = torch.empty((2, b, 2 * hd), dtype=torch.bfloat16, device=dev)
        else:
            self.x_ln_pad_all = torch.empty((h, b, actor.trunk_in_dim_pad), dtype=torch.bfloat16, device=dev)
            self.x_ln_all = self.x_ln_pad_all[:, :, : actor.trunk_in_dim]

            if self.has_goal_enc:
                self.x_in_all = torch.empty((h, b, actor.trunk_in_dim), dtype=torch.bfloat16, device=dev)
                self.g_x_in_all = torch.empty((h, b, actor.goal_dim), dtype=torch.bfloat16, device=dev)
                self.g_in_ln_all = torch.empty((h, b, actor.goal_dim), dtype=torch.bfloat16, device=dev)
                self.g_in_m_all = torch.empty((h, b), dtype=torch.float32, device=dev)
                self.g_in_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)
                self.g_z_all = [torch.empty((h, b, eh), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                self.g_a_all = [torch.empty((h, b, eh), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                self.g_m_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.goal_enc_hidden]
                self.g_r_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.goal_enc_hidden]
                self.z_fp32_all = torch.empty((h, b, actor.goal_enc_dim), dtype=torch.float32, device=dev)
                self.dz_pre_all = torch.empty((h, b, actor.goal_enc_dim), dtype=torch.bfloat16, device=dev)
                self.dg_z_all = [torch.empty((h, b, eh), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                shared_x_raw_norm = torch.empty((b, actor.in_dim), dtype=torch.bfloat16, device=dev)
                shared_prop_norm = torch.empty((b, actor.prop_dim), dtype=torch.bfloat16, device=dev)
                shared_z_raw = torch.empty((b, actor.goal_enc_dim), dtype=torch.bfloat16, device=dev)
                shared_gx_cat = torch.empty((b, actor.trunk_in_dim), dtype=torch.float32, device=dev)
                shared_dg_a = [torch.empty((b, eh), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
                shared_dg_in_ln = torch.empty((b, actor.goal_dim), dtype=torch.bfloat16, device=dev)
                shared_dg_x_in = torch.empty((b, actor.goal_dim), dtype=torch.float32, device=dev)
            else:
                self.x_in_all = torch.empty((h, b, actor.in_dim), dtype=torch.bfloat16, device=dev)

            if self.is_pyramid:
                assert actor.hidden_dims is not None
                self.p_z_all = [torch.empty((h, b, d), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
                self.p_a_all = [torch.empty((h, b, d), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
                self.p_m_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.hidden_dims]
                self.p_r_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.hidden_dims]
                self.gp_z_all = [torch.empty((h, b, d), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
                shared_gp_a = [torch.empty((b, d), dtype=torch.bfloat16, device=dev) for d in actor.hidden_dims]
            else:
                nb = actor.n_blocks
                hd = actor.h_dim
                self.h_in_all = [torch.empty((h, b, hd), dtype=torch.bfloat16, device=dev) for _ in range(nb + 1)]
                self.z1_all = [torch.empty((h, b, 4 * hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.a1_all = [torch.empty((h, b, 4 * hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.m1_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.r1_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.z2_all = [torch.empty((h, b, hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.m2_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.r2_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in range(nb)]
                self.gz2_all = [torch.empty((h, b, hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.gz1_all = [torch.empty((h, b, 4 * hd), dtype=torch.bfloat16, device=dev) for _ in range(nb)]
                self.gh_emb_all = torch.empty((h, b, hd), dtype=torch.bfloat16, device=dev)
                shared_ga1 = torch.empty((b, 4 * hd), dtype=torch.bfloat16, device=dev)

        # Partial-sum FP32 buffers for zero-atomic LN/RMS/GoalTanh/Head-bias reduction across H steps
        sm_c = _get_sm_count(dev)

        def _g_for_dim(d: int) -> int:
            tile_r = 8 if d <= 512 else 2
            return min(256, max(1, triton.cdiv(b, tile_r)))

        # Saturate 170-SM RTX 5090 on packed policy head bwd (was 64 CTAs -> 0.33ms, 256 CTAs -> ~0.10ms!)
        self.g_head = min(256, max(1, triton.cdiv(b, 8)))
        self.pdmb = torch.empty((self.g_head, actor.a_dim), dtype=torch.float32, device=dev)
        self.pdsb = torch.empty((self.g_head, actor.a_dim), dtype=torch.float32, device=dev)
        self.partial_dw: dict[int, torch.Tensor] = {}
        self.partial_db: dict[int, torch.Tensor] = {}
        self.partial_grid: dict[int, int] = {}

        def _alloc_norm_p(idx_w: int, idx_b: int, d: int, *, sym_half: bool = False) -> None:
            if sym_half:
                g = min(b, 512) if idx_b >= 0 else min(b, 2 * sm_c)
                w_d = d // 2
            elif self.use_sym_fast:
                g = min(b, 2 * sm_c)
                w_d = d
            else:
                g = _g_for_dim(d)
                w_d = d
            self.partial_dw[idx_w] = torch.empty((g, w_d), dtype=torch.float32, device=dev)
            self.partial_grid[idx_w] = g
            self.partial_is_sym[idx_w] = sym_half
            if idx_b >= 0:
                self.partial_db[idx_b] = torch.empty((g, w_d), dtype=torch.float32, device=dev)

        _alloc_norm_p(actor._i_post_w, -1, actor.out_h_dim, sym_half=self.use_sym_fast)
        _alloc_norm_p(actor._i_emb_ln_w, actor._i_emb_ln_b, actor.trunk_in_dim, sym_half=False)
        if self.is_pyramid:
            assert actor.hidden_dims is not None
            _alloc_norm_p(actor._i_emb_act_ln_w, actor._i_emb_act_ln_b, actor.hidden_dims[0], sym_half=self.use_sym_fast)
            for k, pi in enumerate(actor._pyr_idx):
                _alloc_norm_p(pi["ln_w"], pi["ln_b"], actor.hidden_dims[k + 1], sym_half=self.use_sym_fast)
        else:
            for bi in actor._blk_idx:
                _alloc_norm_p(bi["ln2_w"], bi["ln2_b"], actor.h_dim, sym_half=self.use_sym_fast)
                _alloc_norm_p(bi["ln1_w"], bi["ln1_b"], 4 * actor.h_dim, sym_half=self.use_sym_fast)
        if self.has_goal_enc:
            self.pdzb = torch.empty((self.g_head, actor.goal_enc_dim), dtype=torch.float32, device=dev)
            _alloc_norm_p(actor._i_ge_in_w, actor._i_ge_in_b, actor.goal_dim, sym_half=False)
            for i, ge in enumerate(actor._ge_idx):
                _alloc_norm_p(ge["ln_w"], ge["ln_b"], actor.goal_enc_hidden[i], sym_half=self.use_sym_fast)

        # Build zero-copy step workspaces wrapping slice [k] of the contiguous slabs
        self.step_ws: list[_ActorWorkspace] = []
        for k in range(h):
            ws = _ActorWorkspace(
                b, actor.in_dim, actor.h_dim, actor.a_dim, actor.n_blocks, dev,
                goal_dim=actor.goal_dim, goal_enc_dim=actor.goal_enc_dim,
                goal_enc_hidden=actor.goal_enc_hidden, hidden_dims=actor.hidden_dims,
                sym_trunk_basis=actor._trunk_basis, sym_goal_basis=actor._goal_basis,
                _skip_alloc=True,
            )
            ws._defer_slab = self
            ws._defer_step_idx = k
            ws.x_in = self.x_in_all[k]
            ws.emb_m = self.emb_m_all[k]
            ws.emb_r = self.emb_r_all[k]
            if self.use_sym_fast:
                ws.x_p = self.x_p_all[k]
                ws.x_m = self.x_m_all[k]
                ws.gx_p = shared_gx_p
                ws.gx_m = shared_gx_m
                ws.gh_pm = shared_gh_pm
                ws.gh_tmp_pm = shared_gh_tmp_pm
                if self.has_goal_enc:
                    ws.g_x_in = self.g_x_in_all[k]
                    ws.g_in_p = self.g_in_p_all[k]
                    ws.g_in_m = self.g_in_m_all[k]
                    ws.g_in_r = self.g_in_r_all[k]
                    ws.g_z_pm = [t[:, k] for t in self.g_z_pm_all]
                    ws.g_a_pm = [t[:, k] for t in self.g_a_pm_all]
                    ws.g_m = [t[k] for t in self.g_m_all]
                    ws.g_r = [t[k] for t in self.g_r_all]
                    ws.z_raw_pm = shared_z_raw_pm
                    ws.z_fp32 = self.z_fp32_all[k]
                    ws.gz_post = self.gz_post_all[k]
                    ws.dz_pre_pm = self.dz_pre_pm_all[:, k]
                    ws.dg_z_pm = [t[:, k] for t in self.dg_z_pm_all]
                    ws.dg_a_pm = shared_dg_a_pm
                    ws.dg_in_p = shared_dg_in_p
                    ws.dg_in_m = shared_dg_in_m
                    ws.dg_x_in = shared_dg_x_in
                if self.is_pyramid:
                    ws.p_z_pm = [t[:, k] for t in self.p_z_pm_all]
                    ws.p_a_pm = [t[:, k] for t in self.p_a_pm_all]
                    ws.p_m = [t[k] for t in self.p_m_all]
                    ws.p_r = [t[k] for t in self.p_r_all]
                    ws.gp_a_pm = shared_gp_a_pm
                    ws.gp_z_pm = [t[:, k] for t in self.gp_z_pm_all]
                    ws.h_in = []
                else:
                    ws.h_in_pm = [t[:, k] for t in self.h_in_pm_all]
                    ws.z1_pm = [t[:, k] for t in self.z1_pm_all]
                    ws.a1_pm = [t[:, k] for t in self.a1_pm_all]
                    ws.m1 = [t[k] for t in self.m1_all]
                    ws.r1 = [t[k] for t in self.r1_all]
                    ws.z2_pm = [t[:, k] for t in self.z2_pm_all]
                    ws.m2 = [t[k] for t in self.m2_all]
                    ws.r2 = [t[k] for t in self.r2_all]
                    ws.gz2_pm = self.gz2_pm_all[0][:, k] if actor.n_blocks > 0 else shared_gh_pm
                    ws.ga1_pm = shared_ga1_pm
                    ws.gz1_pm = self.gz1_pm_all[0][:, k] if actor.n_blocks > 0 else shared_ga1_pm
            else:
                ws.x_ln_pad = self.x_ln_pad_all[k]
                ws.x_ln = self.x_ln_pad_all[k] if actor.trunk_in_dim_pad == actor.trunk_in_dim else shared_x_ln
                if self.has_goal_enc:
                    ws.x_raw_norm = shared_x_raw_norm
                    ws.prop_norm_buf = shared_prop_norm
                    ws.g_x_in = self.g_x_in_all[k]
                    ws.g_in_ln = self.g_in_ln_all[k]
                    ws.g_in_m = self.g_in_m_all[k]
                    ws.g_in_r = self.g_in_r_all[k]
                    ws.g_z = [t[k] for t in self.g_z_all]
                    ws.g_a = [t[k] for t in self.g_a_all]
                    ws.g_m = [t[k] for t in self.g_m_all]
                    ws.g_r = [t[k] for t in self.g_r_all]
                    ws.z_raw = shared_z_raw
                    ws.z_fp32 = self.z_fp32_all[k]
                    ws.gx_cat = shared_gx_cat
                    ws.dz_pre = self.dz_pre_all[k]
                    ws.dg_a = shared_dg_a
                    ws.dg_z = [t[k] for t in self.dg_z_all]
                    ws.dg_in_ln = shared_dg_in_ln
                    ws.dg_x_in = shared_dg_x_in
                else:
                    ws.x_raw_norm = ws.x_in
                if self.is_pyramid:
                    ws.p_z = [t[k] for t in self.p_z_all]
                    ws.p_a = [t[k] for t in self.p_a_all]
                    ws.p_m = [t[k] for t in self.p_m_all]
                    ws.p_r = [t[k] for t in self.p_r_all]
                    ws.gp_a = shared_gp_a
                    ws.gp_z = [t[k] for t in self.gp_z_all]
                    ws.h_in = []
                else:
                    ws.h_in = [t[k] for t in self.h_in_all]
                    ws.z1 = [t[k] for t in self.z1_all]
                    ws.a1 = [t[k] for t in self.a1_all]
                    ws.m1 = [t[k] for t in self.m1_all]
                    ws.r1 = [t[k] for t in self.r1_all]
                    ws.z2 = [t[k] for t in self.z2_all]
                    ws.m2 = [t[k] for t in self.m2_all]
                    ws.r2 = [t[k] for t in self.r2_all]
                    ws.gz2 = self.gz2_all[0][k] if actor.n_blocks > 0 else shared_gh
                    ws.ga1 = shared_ga1
                    ws.gz1 = self.gz1_all[0][k] if actor.n_blocks > 0 else shared_ga1
            ws.h_post = self.h_post_all[k]
            ws.post_r = self.post_r_all[k]
            ws.msraw_pad = shared_msraw_pad
            ws.mraw = shared_mraw
            ws.sraw = shared_sraw
            ws.raw_a = self.raw_a_all[k]
            ws.lstd = self.lstd_all[k]
            ws.th = self.th_all[k]
            ws.act = self.act_all[k]
            ws.logp = self.logp_all[k]
            ws.mean_buf = shared_mean_buf
            ws.std_buf = shared_std_buf
            ws.dmsraw_pad = self.dmsraw_pad_all[k]
            ws.dmraw = shared_dmraw
            ws.dsraw = shared_dsraw
            ws.gh = shared_gh
            ws.gh_tmp = shared_gh_tmp
            ws.gx_ln = shared_gx_ln
            ws.gx_ln_pad = shared_gx_ln_pad
            self.step_ws.append(ws)


class FastActor:
    """Hardware-roofline BF16 Tensor-Core executor bound directly to a FlashSACActor.

    Supports classic SimBa ResNet (``h512..1536, blocks=2,3``), Goal-Encoder Bottleneck
    (``goal_enc_dim > 0``), and Asymmetric Pyramid MLP (``hidden_dims=[2048,1024,512,256]``)
    with 100% exact sagittal equivariance, Polar-3 NorMuon, and CUDA Graph capture.
    """

    def __init__(
        self,
        actor: FlashSACActor,
        *,
        eval_actor: FlashSACActor | None = None,
        lr_init: float = 3e-4,
        lr_peak: float = 3e-4,
        lr_end: float = 2e-5,
        warmup_steps: int = 0,
        decay_steps: int = 200000,
        max_norm: float = 0.0,
        ema_tau: float = 0.005,
        ema_tau_start: float | None = None,
        ema_ramp_steps: int = 0,
        ema_tau_mid: float = 0.0,
        ema_mid_steps: int = 0,
        ema_end_steps: int = 0,
        opt_type: str = "adam",
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        pi_muon_in: bool = False,
        pi_white: float = 0.0,
        pi_white_mem: float = 0.95,
        pi_white_every: int = 10,
        pi_white_in_only: bool = False,
        actor_wd: float = 0.0,
        actor_wd_head: bool = True,
        obs_norm: FastRunningNorm | None = None,
        goal_norm: FastRunningNorm | None = None,
        sym_in_map: SymMap | None = None,
        accumulate_dw_deferred: bool = False,
        use_sym_fast_gemm: bool = False,
        hoist_goal_bwd: bool = False,
        rollout_fp8: bool = False,
    ):
        assert actor.norm_type == "ln" and actor.act == "silu", (
            f"FastActor requires norm_type='ln' and act='silu', got {actor.norm_type}/{actor.act}"
        )
        assert actor.emb_norm_type in ("ln", "rms"), f"Unsupported emb_norm_type={actor.emb_norm_type}"
        self.module = actor
        self.eval_module = eval_actor
        self.device = next(actor.parameters()).device
        self.in_dim = int(actor.input_dim)
        self.h_dim = int(actor.hidden_dim)
        self.out_h_dim = int(actor.out_hidden_dim)
        self.a_dim = int(actor.action_dim)
        self.a_dim_pad = ((self.a_dim + 7) // 8) * 8
        self.n_blocks = len(actor.encoder)
        self.emb_is_rms = (actor.emb_norm_type == "rms")
        self.goal_dim = int(actor.goal_dim)
        self.goal_enc_dim = int(actor.goal_enc_dim)
        self.goal_enc_hidden = tuple(actor.goal_enc_hidden)
        self.goal_skip_dim = int(getattr(actor, "goal_skip_dim", 0))
        self.prop_dim = int(actor.prop_dim)
        self.direct_dim = int(getattr(actor, "direct_dim", self.prop_dim))
        self.trunk_in_dim = int(actor.trunk_in_dim)
        self.trunk_in_dim_pad = ((self.trunk_in_dim + 31) // 32) * 32
        self._has_emb_pad = self.trunk_in_dim_pad != self.trunk_in_dim
        self.has_goal_enc = actor.goal_enc is not None
        self.is_pyramid = bool(actor.is_pyramid)
        self.hidden_dims = actor.hidden_dims
        self.obs_norm = obs_norm
        self.goal_norm = goal_norm
        self.accumulate_dw_deferred = bool(accumulate_dw_deferred)
        self.use_sym_fast_gemm = bool(
            use_sym_fast_gemm
            and (sym_in_map is not None)
            and self.emb_is_rms
            and (self.goal_norm is None)
        )
        _cc_ok = (
            self.device.type == "cuda"
            and hasattr(torch, "float8_e4m3fn")
            and hasattr(torch, "_scaled_mm")
            and torch.cuda.get_device_capability(self.device) >= (8, 9)
        )
        self.use_rollout_fp8 = bool(rollout_fp8 and self.use_sym_fast_gemm and self.is_pyramid and _cc_ok)
        self._fp8_act_scratch: dict[int, dict[str, Any]] = {}
        self.hoist_goal_bwd = bool(hoist_goal_bwd and self.use_sym_fast_gemm and self.has_goal_enc)
        self._trunk_basis: SymEigenBasis | None = None
        self._goal_basis: SymEigenBasis | None = None
        if self.use_sym_fast_gemm:
            assert sym_in_map is not None
            if self.has_goal_enc:
                prop_map, goal_map = split_sym_map(sym_in_map, self.prop_dim)
                direct_map = split_sym_map(sym_in_map, self.direct_dim)[0] if self.direct_dim < self.in_dim else sym_in_map
                self._goal_basis = SymEigenBasis(goal_map, self.device, pad_align=32)
                trunk_in_map = cat_maps(direct_map, swap_map(self.goal_enc_dim))
                self._trunk_basis = SymEigenBasis(trunk_in_map, self.device, pad_align=32)
            else:
                self._trunk_basis = SymEigenBasis(sym_in_map, self.device, pad_align=32)
        if self.goal_norm is not None:
            assert self.has_goal_enc, "Separate goal_norm requires goal_enc_dim > 0"
            assert self.goal_norm.dim == self.goal_dim, (
                f"goal_norm.dim={self.goal_norm.dim} != goal_dim={self.goal_dim}"
            )
            if self.obs_norm is not None:
                assert self.obs_norm.dim == self.prop_dim, (
                    f"With separate goal_norm, obs_norm.dim={self.obs_norm.dim} must equal prop_dim={self.prop_dim}"
                )
        self.mean_scale = float(actor.predictor.mean_scale)
        self.std_scale = float(actor.predictor.std_scale)
        self.log_std_min = float(actor.predictor.log_std_min)
        self.log_std_max = float(actor.predictor.log_std_max)
        self.action_head_beta = float(getattr(actor, "action_head_beta", 0.0))
        self._head_mode = 0 if self.action_head_beta == 0.0 else (1 if self.action_head_beta == 1.0 else 2)

        # Ordered parameter list for FlatGSACPack (MUST match build_actor_sym_specs!)
        params: list[torch.nn.Parameter] = []
        tparams: list[torch.nn.Parameter] | None = [] if eval_actor is not None else None

        def _reg(m_src: torch.nn.Parameter, m_tgt: torch.nn.Parameter | None) -> int:
            idx = len(params)
            params.append(m_src)
            if tparams is not None:
                assert m_tgt is not None
                tparams.append(m_tgt)
            return idx

        ea = eval_actor
        muon_indices: list[int] = []
        muon_sym_indices: set[int] = set()
        self.pi_white = float(pi_white)
        self.pi_white_mem = float(pi_white_mem)
        self.pi_white_every = max(int(pi_white_every), 1)
        self.pi_white_in_only = bool(pi_white_in_only)
        self.pi_muon_in = bool(pi_muon_in or (self.pi_white > 0.0))
        self.actor_wd = float(actor_wd)
        self.actor_wd_head = bool(actor_wd_head)
        self._sym_in_map = sym_in_map

        # 1. Optional GoalBottleneckEncoder
        self._ge_idx: list[dict[str, int]] = []
        if self.has_goal_enc:
            ge = actor.goal_enc
            get = ea.goal_enc if ea else None
            assert ge is not None
            self._i_ge_in_w = _reg(ge.in_norm.weight, get.in_norm.weight if get else None)
            self._i_ge_in_b = (
                -1
                if self.emb_is_rms
                else _reg(ge.in_norm.bias, get.in_norm.bias if get else None)
            )
            for i in range(len(self.goal_enc_hidden)):
                i_w = _reg(ge.layers[i].w.weight, get.layers[i].w.weight if get else None)
                i_ln_w = _reg(ge.norms[i].weight, get.norms[i].weight if get else None)
                i_ln_b = _reg(ge.norms[i].bias, get.norms[i].bias if get else None)
                # Layers i >= 1 have swap_map -> swap_map exact block-circulant symmetry!
                if i >= 1:
                    muon_indices.append(i_w)
                    if sym_in_map is not None:
                        muon_sym_indices.add(i_w)
                elif self.pi_muon_in:
                    muon_indices.append(i_w)
                self._ge_idx.append({"w": i_w, "ln_w": i_ln_w, "ln_b": i_ln_b})
            self._i_ge_out_w = _reg(ge.out_w.w.weight, get.out_w.w.weight if get else None)
            self._i_ge_out_b = _reg(ge.out_bias, get.out_bias if get else None)
            if self.pi_muon_in:
                muon_indices.append(self._i_ge_out_w)
                if sym_in_map is not None and len(self.goal_enc_hidden) > 0:
                    muon_sym_indices.add(self._i_ge_out_w)
        else:
            self._i_ge_in_w = -1
            self._i_ge_in_b = -1
            self._i_ge_out_w = -1
            self._i_ge_out_b = -1

        # 2. Trunk Embedder
        self._i_emb_ln_w = _reg(actor.embedder.norm.weight, ea.embedder.norm.weight if ea else None)
        self._i_emb_ln_b = (
            -1
            if self.emb_is_rms
            else _reg(actor.embedder.norm.bias, ea.embedder.norm.bias if ea else None)
        )
        self._i_emb_w = _reg(actor.embedder.w.w.weight, ea.embedder.w.w.weight if ea else None)
        if self.pi_muon_in:
            muon_indices.append(self._i_emb_w)

        # 3. Trunk: SimBa ResNet OR Asymmetric Pyramid MLP
        self._blk_idx: list[dict[str, int]] = []
        self._pyr_idx: list[dict[str, int]] = []
        if self.is_pyramid:
            assert actor.emb_act_norm is not None and actor.pyramid is not None
            self._i_emb_act_ln_w = _reg(actor.emb_act_norm.weight, ea.emb_act_norm.weight if ea else None)
            self._i_emb_act_ln_b = _reg(actor.emb_act_norm.bias, ea.emb_act_norm.bias if ea else None)
            for k in range(len(actor.pyramid)):
                pl = actor.pyramid[k]
                plt = ea.pyramid[k] if ea else None
                i_w = _reg(pl.w.w.weight, plt.w.w.weight if plt else None)
                i_ln_w = _reg(pl.norm.weight, plt.norm.weight if plt else None)
                i_ln_b = _reg(pl.norm.bias, plt.norm.bias if plt else None)
                muon_indices.append(i_w)
                if sym_in_map is not None:
                    muon_sym_indices.add(i_w)
                self._pyr_idx.append({"w": i_w, "ln_w": i_ln_w, "ln_b": i_ln_b})
        else:
            self._i_emb_act_ln_w = -1
            self._i_emb_act_ln_b = -1
            for k in range(self.n_blocks):
                b = actor.encoder[k]
                bt = ea.encoder[k] if ea else None
                i_w1 = _reg(b.w1.w.weight, bt.w1.w.weight if bt else None)
                i_ln1_w = _reg(b.norm1.weight, bt.norm1.weight if bt else None)
                i_ln1_b = _reg(b.norm1.bias, bt.norm1.bias if bt else None)
                i_w2 = _reg(b.w2.w.weight, bt.w2.w.weight if bt else None)
                i_ln2_w = _reg(b.norm2.weight, bt.norm2.weight if bt else None)
                i_ln2_b = _reg(b.norm2.bias, bt.norm2.bias if bt else None)
                muon_indices.extend([i_w1, i_w2])
                if sym_in_map is not None:
                    muon_sym_indices.update([i_w1, i_w2])
                self._blk_idx.append(
                    {
                        "w1": i_w1,
                        "ln1_w": i_ln1_w,
                        "ln1_b": i_ln1_b,
                        "w2": i_w2,
                        "ln2_w": i_ln2_w,
                        "ln2_b": i_ln2_b,
                    }
                )

        # 4. Post RMSNorm & Policy Heads
        self._i_post_w = _reg(actor.post_norm.weight, ea.post_norm.weight if ea else None)
        self._i_mean_w = _reg(actor.predictor.mean_w.w.weight, ea.predictor.mean_w.w.weight if ea else None)
        self._i_mean_b = _reg(actor.predictor.mean_bias, ea.predictor.mean_bias if ea else None)
        self._i_std_w = _reg(actor.predictor.std_w.w.weight, ea.predictor.std_w.w.weight if ea else None)
        self._i_std_b = _reg(actor.predictor.std_bias, ea.predictor.std_bias if ea else None)

        if self.pi_white > 0.0 and opt_type == "normuon":
            if self.pi_white_in_only:
                white_indices: list[int] | None = [self._i_emb_w]
                if self.has_goal_enc:
                    white_indices.append(self._ge_idx[0]["w"] if len(self._ge_idx) > 0 else self._i_ge_out_w)
            else:
                white_indices = list(muon_indices)
        else:
            white_indices = None

        wd_excl = None if self.actor_wd_head else {self._i_mean_w, self._i_std_w}

        # KDA-v3: Pass SymEigenBasis for input layers (emb_w, ge0_w) so NorMuon runs 4x-faster eigenblock Polar-NS!
        muon_gen_bases: dict[int, Any] = {}
        if self.use_sym_fast_gemm and opt_type == "normuon":
            muon_set_local = set(muon_indices)
            if self._i_emb_w in muon_set_local and self._trunk_basis is not None:
                muon_gen_bases[self._i_emb_w] = self._trunk_basis
            if self.has_goal_enc and self._goal_basis is not None:
                ge_in_idx = self._ge_idx[0]["w"] if len(self._ge_idx) > 0 else self._i_ge_out_w
                if ge_in_idx in muon_set_local:
                    muon_gen_bases[ge_in_idx] = self._goal_basis

        # Build offsets early if symmetry projector is requested
        self.sym_proj: FlatSymProjector | None = None
        self.pack = FlatGSACPack(
            params,
            target_params=tparams,
            renorm_fn=None,  # Rebuilt right after rebinding views!
            lr_init=lr_init,
            lr_peak=lr_peak,
            lr_end=lr_end,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            max_norm=max_norm,
            tau=ema_tau,
            tau_start=ema_tau_start,
            ema_ramp_steps=ema_ramp_steps,
            tau_mid=ema_tau_mid,
            ema_mid_steps=ema_mid_steps,
            ema_end_steps=ema_end_steps,
            opt_type=opt_type,
            muon_indices=muon_indices,
            muon_sym_indices=(muon_sym_indices if sym_in_map is not None else None),
            muon_gen_bases=(muon_gen_bases if muon_gen_bases else None),
            white_indices=white_indices,
            weight_decay=self.actor_wd,
            wd_exclude_indices=wd_excl,
            muon_lr_mult=muon_lr_mult,
            muon_steps=muon_steps,
            muon_sym_block=(sym_in_map is not None),
            sym_proj=None,
        )
        # Split-Whitened NorMuon EMA covariance & SymEigenBasis orthonormal transform caches
        self._white_cov: dict[int, Any] = {}
        self._white_basis_mats: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._white_refresh_count: int = 0
        if white_indices:
            self._init_whitening_state(white_indices, muon_sym_indices)
        if sym_in_map is not None:
            specs = build_actor_sym_specs(
                sym_in_map,
                self.h_dim,
                self.n_blocks,
                emb_is_rms=self.emb_is_rms,
                goal_dim=self.goal_dim,
                goal_enc_dim=self.goal_enc_dim,
                goal_enc_hidden=self.goal_enc_hidden,
                goal_skip_dim=self.goal_skip_dim,
                hidden_dims=self.hidden_dims,
            )
            self.sym_proj = FlatSymProjector(self.pack.total, self.pack.offsets, specs, self.device)
            self.pack.sym_proj = self.sym_proj
            self.sym_proj.project_init(self.pack.w_fp32)
        # Rebuild RowRenormalizer AFTER FlatGSACPack rebound Parameter.data pointers!
        self.renorm = RowRenormalizer(actor)
        self.pack.renorm_fn = self.renorm
        if sym_in_map is not None:
            self.renorm()
            if self.pack.has_target:
                self.pack.tgt_fp32.copy_(self.pack.w_fp32)
            self.pack.sync_bf16_shadows()

        # Stacked 8-aligned BF16 shadow for policy head [mean_w_pad32; std_w_pad32] -> [64, 256]
        # + 32-aligned BF16 shadow for trunk embedder weight [hidden0, trunk_in_dim_pad] (e.g. 1000->1024).
        # Keeps pack.param_views_* & state_dict() strictly exact while hitting 161/219 TFLOPS TC peak!
        self._head_w_pad_bf16 = torch.zeros(
            (2 * self.a_dim_pad, self.out_h_dim), dtype=torch.bfloat16, device=self.device
        )
        self._tgt_head_w_pad_bf16 = (
            torch.zeros_like(self._head_w_pad_bf16) if self.pack.has_target else self._head_w_pad_bf16
        )
        self._snap_head_w_pad_bf16 = torch.zeros_like(self._head_w_pad_bf16)
        self._dw_head_pad_bf16 = torch.empty(
            (2 * self.a_dim_pad, self.out_h_dim), dtype=torch.bfloat16, device=self.device
        )
        emb_out_dim = int(self.pack.param_views_bf16[self._i_emb_w].shape[0])
        if self._has_emb_pad:
            self._emb_w_pad_bf16 = torch.zeros(
                (emb_out_dim, self.trunk_in_dim_pad), dtype=torch.bfloat16, device=self.device
            )
            self._snap_emb_w_pad_bf16 = torch.zeros_like(self._emb_w_pad_bf16)
            self._dw_emb_pad_bf16 = torch.empty_like(self._emb_w_pad_bf16)
        else:
            self._emb_w_pad_bf16 = self.pack.param_views_bf16[self._i_emb_w]
            self._snap_emb_w_pad_bf16 = self._emb_w_pad_bf16
            self._dw_emb_pad_bf16 = torch.empty_like(self._emb_w_pad_bf16)

        # KDA v2 Exact Involution Eigenspace (Sym-Hadamard) 2x-reduced BF16 weight shadows
        if self.use_sym_fast_gemm:
            tb = self._trunk_basis
            assert tb is not None
            emb_m = emb_out_dim // 2
            self._emb_wp = torch.zeros((emb_m, tb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
            self._emb_wm = torch.zeros((emb_m, tb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
            self._snap_emb_wp = torch.zeros_like(self._emb_wp)
            self._snap_emb_wm = torch.zeros_like(self._emb_wm)
            self._dw_emb_wp = torch.empty_like(self._emb_wp)
            self._dw_emb_wm = torch.empty_like(self._emb_wm)
            if self.is_pyramid:
                assert self.hidden_dims is not None
                self._pyr_w_pm = [
                    torch.empty((2, self.hidden_dims[k + 1] // 2, self.hidden_dims[k] // 2), dtype=torch.bfloat16, device=self.device)
                    for k in range(len(self._pyr_idx))
                ]
                self._snap_pyr_w_pm = [torch.empty_like(t) for t in self._pyr_w_pm]
                self._dw_pyr_w_pm = [torch.empty_like(t) for t in self._pyr_w_pm]
                if self.use_rollout_fp8:
                    self._emb_wp_fp8 = torch.empty_like(self._emb_wp, dtype=torch.float8_e4m3fn)
                    self._emb_wm_fp8 = torch.empty_like(self._emb_wm, dtype=torch.float8_e4m3fn)
                    self._emb_sp = torch.ones((1, self._emb_wp.shape[0]), dtype=torch.float32, device=self.device)
                    self._emb_sm = torch.ones((1, self._emb_wm.shape[0]), dtype=torch.float32, device=self.device)
                    self._snap_emb_wp_fp8 = torch.empty_like(self._emb_wp_fp8)
                    self._snap_emb_wm_fp8 = torch.empty_like(self._emb_wm_fp8)
                    self._snap_emb_sp = torch.ones_like(self._emb_sp)
                    self._snap_emb_sm = torch.ones_like(self._emb_sm)
                    self._pyr_w_pm_fp8 = [torch.empty_like(t, dtype=torch.float8_e4m3fn) for t in self._pyr_w_pm]
                    self._pyr_w_s_pm = [
                        torch.ones((2, 1, t.shape[1]), dtype=torch.float32, device=self.device) for t in self._pyr_w_pm
                    ]
                    self._snap_pyr_w_pm_fp8 = [torch.empty_like(t) for t in self._pyr_w_pm_fp8]
                    self._snap_pyr_w_s_pm = [torch.ones_like(t) for t in self._pyr_w_s_pm]
            else:
                self._blk_w1_pm = [
                    torch.empty((2, 2 * self.h_dim, self.h_dim // 2), dtype=torch.bfloat16, device=self.device)
                    for _ in range(self.n_blocks)
                ]
                self._blk_w2_pm = [
                    torch.empty((2, self.h_dim // 2, 2 * self.h_dim), dtype=torch.bfloat16, device=self.device)
                    for _ in range(self.n_blocks)
                ]
                self._snap_blk_w1_pm = [torch.empty_like(t) for t in self._blk_w1_pm]
                self._snap_blk_w2_pm = [torch.empty_like(t) for t in self._blk_w2_pm]
                self._dw_blk_w1_pm = [torch.empty_like(t) for t in self._blk_w1_pm]
                self._dw_blk_w2_pm = [torch.empty_like(t) for t in self._blk_w2_pm]
            if self.has_goal_enc:
                gb = self._goal_basis
                assert gb is not None
                if len(self._ge_idx) > 0:
                    ge0_m = self.goal_enc_hidden[0] // 2
                    self._ge0_wp = torch.zeros((ge0_m, gb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
                    self._ge0_wm = torch.zeros((ge0_m, gb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
                    self._snap_ge0_wp = torch.zeros_like(self._ge0_wp)
                    self._snap_ge0_wm = torch.zeros_like(self._ge0_wm)
                    self._dw_ge0_wp = torch.empty_like(self._ge0_wp)
                    self._dw_ge0_wm = torch.empty_like(self._ge0_wm)
                    self._ge_w_pm = [
                        torch.empty((2, self.goal_enc_hidden[i] // 2, self.goal_enc_hidden[i - 1] // 2), dtype=torch.bfloat16, device=self.device)
                        for i in range(1, len(self._ge_idx))
                    ]
                    self._snap_ge_w_pm = [torch.empty_like(t) for t in self._ge_w_pm]
                    self._dw_ge_w_pm = [torch.empty_like(t) for t in self._ge_w_pm]
                    self._ge_out_w_pm = torch.empty(
                        (2, self.goal_enc_dim // 2, self.goal_enc_hidden[-1] // 2), dtype=torch.bfloat16, device=self.device
                    )
                    self._snap_ge_out_w_pm = torch.empty_like(self._ge_out_w_pm)
                    self._dw_ge_out_w_pm = torch.empty_like(self._ge_out_w_pm)
                else:
                    self._ge_out_wp = torch.zeros((self.goal_enc_dim // 2, gb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
                    self._ge_out_wm = torch.zeros((self.goal_enc_dim // 2, gb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
                    self._snap_ge_out_wp = torch.zeros_like(self._ge_out_wp)
                    self._snap_ge_out_wm = torch.zeros_like(self._ge_out_wm)
                    self._dw_ge_out_wp = torch.empty_like(self._ge_out_wp)
                    self._dw_ge_out_wm = torch.empty_like(self._ge_out_wm)
            # EMA (target) sym shadows for RealPhysicsEMAStream & G1CudaFullLibraryExam (1.8x faster eval!)
            if self.pack.has_target:
                self._tgt_emb_wp = torch.zeros_like(self._emb_wp)
                self._tgt_emb_wm = torch.zeros_like(self._emb_wm)
                if self.is_pyramid:
                    self._tgt_pyr_w_pm = [torch.empty_like(t) for t in self._pyr_w_pm]
                else:
                    self._tgt_blk_w1_pm = [torch.empty_like(t) for t in self._blk_w1_pm]
                    self._tgt_blk_w2_pm = [torch.empty_like(t) for t in self._blk_w2_pm]
                if self.has_goal_enc:
                    if len(self._ge_idx) > 0:
                        self._tgt_ge0_wp = torch.zeros_like(self._ge0_wp)
                        self._tgt_ge0_wm = torch.zeros_like(self._ge0_wm)
                        self._tgt_ge_w_pm = [torch.empty_like(t) for t in self._ge_w_pm]
                        self._tgt_ge_out_w_pm = torch.empty_like(self._ge_out_w_pm)
                    else:
                        self._tgt_ge_out_wp = torch.zeros_like(self._ge_out_wp)
                        self._tgt_ge_out_wm = torch.zeros_like(self._ge_out_wm)

        self.pack.register_post_sync_fn(self._sync_padded_shadows)

        # Pre-allocated BF16 dW scratch per linear layer (eliminates 216 .float() casts/iter!)
        self._dw_bf16: dict[int, torch.Tensor] = {}
        for idx_lin in (
            [self._i_emb_w]
            + [pi["w"] for pi in self._pyr_idx]
            + [bi["w1"] for bi in self._blk_idx]
            + [bi["w2"] for bi in self._blk_idx]
            + ([self._i_ge_out_w] + [ge["w"] for ge in self._ge_idx] if self.has_goal_enc else [])
        ):
            self._dw_bf16[idx_lin] = torch.empty_like(self.pack.param_views_bf16[idx_lin])

        # Convenience snapshot buffer for concurrent multi-stream Sobolev rollout!
        self.snap_fp32 = self.pack.w_fp32.clone()
        self.snap_bf16 = self.pack.w_bf16.clone()
        self._snap_views_fp32 = [self.snap_fp32[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._snap_views_bf16 = [self.snap_bf16[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._snap_head_w_pad_bf16.copy_(self._head_w_pad_bf16)
        if self._has_emb_pad:
            self._snap_emb_w_pad_bf16.copy_(self._emb_w_pad_bf16)
        else:
            self._snap_emb_w_pad_bf16 = self._snap_views_bf16[self._i_emb_w]
        if self.use_sym_fast_gemm:
            self._copy_sym_to_snap()

        self._ws_cache: dict[tuple[int, int], _ActorWorkspace] = {}
        self._defer_slab_cache: dict[tuple[int, int, int], _ActorDeferredSlab] = {}
        self._active_defer_slab: _ActorDeferredSlab | None = None
        self._block_a = max(32, int(triton.next_power_of_2(self.a_dim_pad)))
        self._block_z = max(32, int(triton.next_power_of_2(self.goal_enc_dim))) if self.has_goal_enc else 32

    @staticmethod
    def _build_basis_u_mats(basis: SymEigenBasis) -> tuple[torch.Tensor, torch.Tensor]:
        """Build orthonormal U_+ [d_plus, D] and U_- [d_minus, D] matrices matching SymEigenBasis."""
        dev = basis.device
        d = basis.dim
        u_p = torch.zeros((basis.d_plus, d), dtype=torch.float32, device=dev)
        rows_p = torch.arange(basis.d_plus, device=dev)
        u_p[rows_p, basis.plus_a.long()] += basis.x_plus_ca
        u_p[rows_p, basis.plus_b.long()] += basis.x_plus_cb
        u_m = torch.zeros((basis.d_minus, d), dtype=torch.float32, device=dev)
        rows_m = torch.arange(basis.d_minus, device=dev)
        u_m[rows_m, basis.minus_a.long()] += basis.x_minus_ca
        u_m[rows_m, basis.minus_b.long()] += basis.x_minus_cb
        return u_p, u_m

    def _init_whitening_state(self, white_indices: list[int], muon_sym_indices: set[int]) -> None:
        dev = self.device
        self._white_keep_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._white_graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._white_warmed: set[tuple[int, int, int]] = set()
        self._white_eye_batch_cache: dict[tuple[int, int], torch.Tensor] = {}
        if dev.type == "cuda":
            self._white_streams: list[torch.cuda.Stream] = [torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)]
            self._white_cap_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=dev)
        else:
            self._white_streams = []
            self._white_cap_stream = None
        for idx_p in white_indices:
            n_d = int(self.pack.param_views_fp32[idx_p].shape[-1])
            if self.use_sym_fast_gemm:
                if idx_p in self.pack._white_C_pm:
                    h = n_d // 2
                    self._white_cov[idx_p] = torch.zeros((2, h, h), dtype=torch.float32, device=dev)
                elif idx_p in self.pack._white_C_gen:
                    basis = self.pack._muon_gen_bases[idx_p]
                    self._white_cov[idx_p] = (
                        torch.zeros((basis.d_plus, basis.d_plus), dtype=torch.float32, device=dev),
                        torch.zeros((basis.d_minus, basis.d_minus), dtype=torch.float32, device=dev),
                    )
                elif idx_p in muon_sym_indices:
                    h = n_d // 2
                    self._white_cov[idx_p] = (
                        torch.zeros((h, h), dtype=torch.float32, device=dev),
                        torch.zeros((h, h), dtype=torch.float32, device=dev),
                    )
                else:
                    self._white_cov[idx_p] = torch.zeros((n_d, n_d), dtype=torch.float32, device=dev)
            else:
                self._white_cov[idx_p] = torch.zeros((n_d, n_d), dtype=torch.float32, device=dev)

    @staticmethod
    def _chol_inv_lower(mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        """Compute L^{-1} where mat = L L^T so (L^{-1})^T (L^{-1}) = mat^{-1} (20x faster than eigh!)."""
        l_mat, info = torch.linalg.cholesky_ex(mat, check_errors=False)
        w = torch.linalg.solve_triangular(l_mat, eye, upper=False)
        ok = (info == 0) & torch.isfinite(w).all()
        return torch.where(ok, w, eye)

    @staticmethod
    def _chol_inv_lower_batched(mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        """Batched [B, N, N] Cholesky L^{-1} with exact per-matrix branchless finite/PD guard."""
        l_mat, info = torch.linalg.cholesky_ex(mat, check_errors=False)
        w = torch.linalg.solve_triangular(l_mat, eye, upper=False)
        ok = ((info == 0) & torch.isfinite(w).amin(dim=(-2, -1))).view(-1, 1, 1)
        return torch.where(ok, w, eye)

    def _get_white_eye(self, n: int) -> torch.Tensor:
        if not hasattr(self, "_white_eye_cache"):
            self._white_eye_cache: dict[int, torch.Tensor] = {}
        e = self._white_eye_cache.get(n)
        if e is None:
            e = torch.eye(n, dtype=torch.float32, device=self.device)
            self._white_eye_cache[n] = e
        return e

    def _get_white_eye_batched(self, b: int, n: int) -> torch.Tensor:
        e = self._white_eye_batch_cache.get((b, n))
        if e is None:
            e = torch.eye(n, dtype=torch.float32, device=self.device).unsqueeze(0).expand(b, -1, -1).contiguous()
            self._white_eye_batch_cache[(b, n)] = e
        return e

    @torch.no_grad()
    def _run_refresh_whitening_sym_body(self, sl: _ActorDeferredSlab, h: int, stride: int) -> None:
        """Graph-capturable multi-stream Z_2 eigenblock whitening refresh (zero host sync, zero full-matrix rebuild!)."""
        keep = self._white_keep_t[0]
        one_m_keep = 1.0 - keep
        damp = self.pi_white

        def _do_swap_pm(idx_p: int, act_pm: torch.Tensor) -> None:
            hd = int(act_pm.shape[-1])
            # act_pm: [2, H, B, hd] BF16 -> batched [2, M_sub, hd] BF16 TC Gram!
            a2 = act_pm[:, :h, ::stride].reshape(2, -1, hd)
            inv_n = 1.0 / float(max(a2.shape[1], 1))
            s_now = torch.bmm(a2.transpose(1, 2), a2).float().mul_(inv_n)
            ok_g = torch.isfinite(s_now).all()
            cov = self._white_cov[idx_p]  # [2, hd, hd]
            torch.where(ok_g, cov * keep + s_now * one_m_keep, cov, out=cov)
            tr_mean = cov.diagonal(dim1=-2, dim2=-1).sum() * (1.0 / float(2 * hd))
            ridge = damp * tr_mean + 1e-8
            eye2 = self._get_white_eye_batched(2, hd)
            s_reg = 0.5 * (cov + cov.transpose(-1, -2)) + ridge * eye2
            uv = self._chol_inv_lower_batched(s_reg, eye2)
            ok_c = torch.isfinite(uv).all()
            dst = self.pack._white_C_pm[idx_p]
            torch.where(ok_c, uv, dst, out=dst)
            self.pack._white_C_pm_bf16[idx_p].copy_(dst)

        def _do_basis_gen(idx_p: int, xp_all: torch.Tensor, xm_all: torch.Tensor, dp: int, dm: int) -> None:
            ap = xp_all[:h, ::stride, :dp].reshape(-1, dp)
            am = xm_all[:h, ::stride, :dm].reshape(-1, dm)
            inv_n = 1.0 / float(max(ap.shape[0], 1))
            sp_now = torch.mm(ap.t(), ap).float().mul_(inv_n)
            sm_now = torch.mm(am.t(), am).float().mul_(inv_n)
            ok_g = torch.isfinite(sp_now).all() & torch.isfinite(sm_now).all()
            cov_p, cov_m = self._white_cov[idx_p]
            torch.where(ok_g, cov_p * keep + sp_now * one_m_keep, cov_p, out=cov_p)
            torch.where(ok_g, cov_m * keep + sm_now * one_m_keep, cov_m, out=cov_m)
            tr_mean = (cov_p.diagonal().sum() + cov_m.diagonal().sum()) * (1.0 / float(dp + dm))
            ridge = damp * tr_mean + 1e-8
            if dp == dm:
                eye2 = self._get_white_eye_batched(2, dp)
                s2 = torch.stack((0.5 * (cov_p + cov_p.t()), 0.5 * (cov_m + cov_m.t())), dim=0) + ridge * eye2
                w2 = self._chol_inv_lower_batched(s2, eye2)
                wp, wm = w2[0], w2[1]
            else:
                ep = self._get_white_eye(dp)
                em = self._get_white_eye(dm)
                sp = 0.5 * (cov_p + cov_p.t()) + ridge * ep
                sm = 0.5 * (cov_m + cov_m.t()) + ridge * em
                wp = self._chol_inv_lower(sp, ep)
                wm = self._chol_inv_lower(sm, em)
            ok_c = torch.isfinite(wp).all() & torch.isfinite(wm).all()
            dst_full = self.pack._white_C_gen[idx_p]
            dst_p = dst_full[0, :dp, :dp]
            dst_m = dst_full[1, :dm, :dm]
            torch.where(ok_c, wp, dst_p, out=dst_p)
            torch.where(ok_c, wm, dst_m, out=dst_m)
            self.pack._white_C_gen_bf16[idx_p].copy_(dst_full)

        # Collect all active tasks with estimated weight (n^3) and partition across 3 parallel streams!
        tasks: list[tuple[int, Any]] = []
        if self._i_emb_w in self.pack._white_C_gen:
            assert self._trunk_basis is not None
            tb = self._trunk_basis
            tasks.append((max(tb.d_plus, tb.d_minus), lambda tb=tb: _do_basis_gen(self._i_emb_w, sl.x_p_all, sl.x_m_all, tb.d_plus, tb.d_minus)))
        if self.is_pyramid:
            for k, pi in enumerate(self._pyr_idx):
                if pi["w"] in self.pack._white_C_pm:
                    hd = int(sl.p_a_pm_all[k].shape[-1])
                    tasks.append((hd, lambda idx=pi["w"], act=sl.p_a_pm_all[k]: _do_swap_pm(idx, act)))
        else:
            for k, bi in enumerate(self._blk_idx):
                if bi["w1"] in self.pack._white_C_pm:
                    hd = int(sl.h_in_pm_all[k].shape[-1])
                    tasks.append((hd, lambda idx=bi["w1"], act=sl.h_in_pm_all[k]: _do_swap_pm(idx, act)))
                if bi["w2"] in self.pack._white_C_pm:
                    hd = int(sl.a1_pm_all[k].shape[-1])
                    tasks.append((hd, lambda idx=bi["w2"], act=sl.a1_pm_all[k]: _do_swap_pm(idx, act)))
        if self.has_goal_enc:
            assert self._goal_basis is not None
            gb = self._goal_basis
            n_ge = len(self._ge_idx)
            if n_ge > 0:
                if self._ge_idx[0]["w"] in self.pack._white_C_gen:
                    tasks.append((max(gb.d_plus, gb.d_minus), lambda idx=self._ge_idx[0]["w"], gb=gb: _do_basis_gen(idx, sl.g_in_p_all, sl.g_in_m_all, gb.d_plus, gb.d_minus)))
                for i in range(1, n_ge):
                    if self._ge_idx[i]["w"] in self.pack._white_C_pm:
                        hd = int(sl.g_a_pm_all[i - 1].shape[-1])
                        tasks.append((hd, lambda idx=self._ge_idx[i]["w"], act=sl.g_a_pm_all[i - 1]: _do_swap_pm(idx, act)))
                if self._i_ge_out_w in self.pack._white_C_pm:
                    hd = int(sl.g_a_pm_all[-1].shape[-1])
                    tasks.append((hd, lambda idx=self._i_ge_out_w, act=sl.g_a_pm_all[-1]: _do_swap_pm(idx, act)))
            elif self._i_ge_out_w in self.pack._white_C_gen:
                tasks.append((max(gb.d_plus, gb.d_minus), lambda idx=self._i_ge_out_w, gb=gb: _do_basis_gen(idx, sl.g_in_p_all, sl.g_in_m_all, gb.d_plus, gb.d_minus)))

        if not tasks:
            return
        if len(tasks) == 1 or (not self._white_streams):
            for _, fn in tasks:
                fn()
            return

        # Greedy LPT bin-packing by n^3 across 3 streams (main + 2 aux): pyr0 (~1024) || emb (~721) || rest!
        tasks.sort(key=lambda x: -x[0])
        buckets: list[list[Any]] = [[], [], []]
        loads = [0.0, 0.0, 0.0]
        for sz, fn in tasks:
            bi_min = min(range(3), key=lambda i: loads[i])
            buckets[bi_min].append(fn)
            loads[bi_min] += float(sz) ** 3

        cur_s = torch.cuda.current_stream(self.device)
        ev_fork = torch.cuda.Event()
        ev_fork.record(cur_s)
        ev_done: list[torch.cuda.Event] = []
        for s_idx in (0, 1):
            if buckets[s_idx + 1]:
                aux_s = self._white_streams[s_idx]
                with torch.cuda.stream(aux_s):
                    aux_s.wait_event(ev_fork)
                    for fn in buckets[s_idx + 1]:
                        fn()
                    ev = torch.cuda.Event()
                    ev.record(aux_s)
                    ev_done.append(ev)
        for fn in buckets[0]:
            fn()
        for ev in ev_done:
            cur_s.wait_event(ev)

    @torch.no_grad()
    def refresh_whitening(self, it_num: int, *, horizon: int | None = None, stride: int = 8) -> None:
        """Refresh Split-Whitened NorMuon inverse factors into fixed-address GPU buffers (ZERO host sync!).

        Uses BF16 Tensor-Core Gram matrices (`X^T X`), batched Cholesky inverse (`cholesky_ex + solve_triangular`),
        direct Z_2 eigenblock storage (zero full-matrix rebuild), and multi-stream CUDA-Graph replay!
        """
        if self.pi_white <= 0.0 or (not self.pack._white_C):
            return
        sl = self._active_defer_slab
        if sl is None:
            return
        h = sl.horizon if horizon is None else int(horizon)
        t = self._white_refresh_count
        if it_num <= 20:
            keep = min(self.pi_white_mem, float(t) / float(t + 1)) if t > 0 else 0.0
        else:
            keep = self.pi_white_mem ** float(self.pi_white_every)

        if self.use_sym_fast_gemm and sl.use_sym_fast and (not self.pack._has_primal_white):
            self._white_keep_t.fill_(float(keep))
            g_key = (id(sl), h, int(stride))
            in_cap = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            if (not in_cap) and (self._white_cap_stream is not None):
                g = self._white_graphs.get(g_key)
                if g is not None:
                    g.replay()
                elif g_key in self._white_warmed:
                    cur_s = torch.cuda.current_stream(self.device)
                    cap_s = self._white_cap_stream
                    cap_s.wait_stream(cur_s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=cap_s):
                        self._run_refresh_whitening_sym_body(sl, h, int(stride))
                    cur_s.wait_stream(cap_s)
                    self._white_graphs[g_key] = g
                    g.replay()
                else:
                    self._run_refresh_whitening_sym_body(sl, h, int(stride))
                    self._white_warmed.add(g_key)
            else:
                self._run_refresh_whitening_sym_body(sl, h, int(stride))
            self._white_refresh_count += 1
            return

        damp = self.pi_white

        def _commit_c(idx_p: int, c_mat: torch.Tensor) -> None:
            ok_c = torch.isfinite(c_mat).all()
            dst = self.pack._white_C[idx_p]
            torch.where(ok_c, c_mat, dst, out=dst)
            self.pack._white_C_bf16[idx_p].copy_(dst)

        def _update_primal(idx_p: int, act: torch.Tensor, *, sym_sqrt: bool = False) -> None:
            del sym_sqrt
            x = act[:h, ::stride].reshape(-1, act.shape[-1])
            inv_n = 1.0 / float(max(x.shape[0], 1))
            a_now = torch.mm(x.t(), x).float().mul_(inv_n)
            ok_g = torch.isfinite(a_now).all()
            cov = self._white_cov[idx_p]
            torch.where(ok_g, cov * keep + a_now * (1.0 - keep), cov, out=cov)
            nd = cov.shape[0]
            ridge = damp * (torch.trace(cov) * (1.0 / float(nd))) + 1e-8
            eye = self._get_white_eye(nd)
            s_mat = 0.5 * (cov + cov.t()) + ridge * eye
            c_mat = self._chol_inv_lower(s_mat, eye)
            _commit_c(idx_p, c_mat)

        if self._i_emb_w in self.pack._white_C:
            _update_primal(self._i_emb_w, sl.x_ln_all, sym_sqrt=True)
        if self.is_pyramid:
            for k, pi in enumerate(self._pyr_idx):
                if pi["w"] in self.pack._white_C:
                    _update_primal(pi["w"], sl.p_a_all[k])
        else:
            for k, bi in enumerate(self._blk_idx):
                if bi["w1"] in self.pack._white_C:
                    _update_primal(bi["w1"], sl.h_in_all[k])
                if bi["w2"] in self.pack._white_C:
                    _update_primal(bi["w2"], sl.a1_all[k])
        if self.has_goal_enc:
            n_ge = len(self._ge_idx)
            if n_ge > 0:
                if self._ge_idx[0]["w"] in self.pack._white_C:
                    _update_primal(self._ge_idx[0]["w"], sl.g_in_ln_all, sym_sqrt=True)
                for i in range(1, n_ge):
                    if self._ge_idx[i]["w"] in self.pack._white_C:
                        _update_primal(self._ge_idx[i]["w"], sl.g_a_all[i - 1])
                if self._i_ge_out_w in self.pack._white_C:
                    _update_primal(self._i_ge_out_w, sl.g_a_all[-1])
            elif self._i_ge_out_w in self.pack._white_C:
                _update_primal(self._i_ge_out_w, sl.g_in_ln_all, sym_sqrt=True)

        self._white_refresh_count += 1

    @torch.no_grad()
    def _copy_sym_to_snap(self) -> None:
        self._snap_emb_wp.copy_(self._emb_wp)
        self._snap_emb_wm.copy_(self._emb_wm)
        if self.is_pyramid:
            for s, d in zip(self._pyr_w_pm, self._snap_pyr_w_pm, strict=True):
                d.copy_(s)
            if self.use_rollout_fp8:
                self._snap_emb_wp_fp8.copy_(self._emb_wp_fp8)
                self._snap_emb_wm_fp8.copy_(self._emb_wm_fp8)
                self._snap_emb_sp.copy_(self._emb_sp)
                self._snap_emb_sm.copy_(self._emb_sm)
                for s, d in zip(self._pyr_w_pm_fp8, self._snap_pyr_w_pm_fp8, strict=True):
                    d.copy_(s)
                for s, d in zip(self._pyr_w_s_pm, self._snap_pyr_w_s_pm, strict=True):
                    d.copy_(s)
        else:
            for s, d in zip(self._blk_w1_pm, self._snap_blk_w1_pm, strict=True):
                d.copy_(s)
            for s, d in zip(self._blk_w2_pm, self._snap_blk_w2_pm, strict=True):
                d.copy_(s)
        if self.has_goal_enc:
            if len(self._ge_idx) > 0:
                self._snap_ge0_wp.copy_(self._ge0_wp)
                self._snap_ge0_wm.copy_(self._ge0_wm)
                for s, d in zip(self._ge_w_pm, self._snap_ge_w_pm, strict=True):
                    d.copy_(s)
                self._snap_ge_out_w_pm.copy_(self._ge_out_w_pm)
            else:
                self._snap_ge_out_wp.copy_(self._ge_out_wp)
                self._snap_ge_out_wm.copy_(self._ge_out_wm)

    @torch.no_grad()
    def _sync_padded_shadows(self) -> None:
        w32 = self.pack.param_views_fp32
        w16 = self.pack.param_views_bf16
        self._head_w_pad_bf16[: self.a_dim].copy_(w16[self._i_mean_w])
        self._head_w_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim].copy_(w16[self._i_std_w])
        if self._has_emb_pad:
            self._emb_w_pad_bf16[:, : self.trunk_in_dim].copy_(w16[self._i_emb_w])
        if self.use_sym_fast_gemm:
            assert self._trunk_basis is not None
            pack_sym_weight_gen(w32[self._i_emb_w], self._trunk_basis, self._emb_wp, self._emb_wm)
            if self.is_pyramid:
                for k, pi in enumerate(self._pyr_idx):
                    pack_sym_weight_swap(w32[pi["w"]], self._pyr_w_pm[k])
                if self.use_rollout_fp8:
                    quant_rows_to_fp8(self._emb_wp, self._emb_wp_fp8, self._emb_sp)
                    quant_rows_to_fp8(self._emb_wm, self._emb_wm_fp8, self._emb_sm)
                    for k in range(len(self._pyr_idx)):
                        quant_rows_to_fp8(self._pyr_w_pm[k], self._pyr_w_pm_fp8[k], self._pyr_w_s_pm[k])
            else:
                for k, bi in enumerate(self._blk_idx):
                    pack_sym_weight_swap(w32[bi["w1"]], self._blk_w1_pm[k])
                    pack_sym_weight_swap(w32[bi["w2"]], self._blk_w2_pm[k])
            if self.has_goal_enc:
                assert self._goal_basis is not None
                if len(self._ge_idx) > 0:
                    pack_sym_weight_gen(w32[self._ge_idx[0]["w"]], self._goal_basis, self._ge0_wp, self._ge0_wm)
                    for i in range(1, len(self._ge_idx)):
                        pack_sym_weight_swap(w32[self._ge_idx[i]["w"]], self._ge_w_pm[i - 1])
                    pack_sym_weight_swap(w32[self._i_ge_out_w], self._ge_out_w_pm)
                else:
                    pack_sym_weight_gen(w32[self._i_ge_out_w], self._goal_basis, self._ge_out_wp, self._ge_out_wm)
            if self.pack.has_target:
                t32 = self.pack.tgt_views_fp32
                t16 = self.pack.tgt_views_bf16
                self._tgt_head_w_pad_bf16[: self.a_dim].copy_(t16[self._i_mean_w])
                self._tgt_head_w_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim].copy_(t16[self._i_std_w])
                pack_sym_weight_gen(t32[self._i_emb_w], self._trunk_basis, self._tgt_emb_wp, self._tgt_emb_wm)
                if self.is_pyramid:
                    for k, pi in enumerate(self._pyr_idx):
                        pack_sym_weight_swap(t32[pi["w"]], self._tgt_pyr_w_pm[k])
                else:
                    for k, bi in enumerate(self._blk_idx):
                        pack_sym_weight_swap(t32[bi["w1"]], self._tgt_blk_w1_pm[k])
                        pack_sym_weight_swap(t32[bi["w2"]], self._tgt_blk_w2_pm[k])
                if self.has_goal_enc:
                    assert self._goal_basis is not None
                    if len(self._ge_idx) > 0:
                        pack_sym_weight_gen(t32[self._ge_idx[0]["w"]], self._goal_basis, self._tgt_ge0_wp, self._tgt_ge0_wm)
                        for i in range(1, len(self._ge_idx)):
                            pack_sym_weight_swap(t32[self._ge_idx[i]["w"]], self._tgt_ge_w_pm[i - 1])
                        pack_sym_weight_swap(t32[self._i_ge_out_w], self._tgt_ge_out_w_pm)
                    else:
                        pack_sym_weight_gen(t32[self._i_ge_out_w], self._goal_basis, self._tgt_ge_out_wp, self._tgt_ge_out_wm)

    def get_workspace(self, batch: int, slot: int = 0) -> _ActorWorkspace:
        key = (int(batch), int(slot))
        ws = self._ws_cache.get(key)
        if ws is None:
            ws = _ActorWorkspace(
                int(batch),
                self.in_dim,
                self.h_dim,
                self.a_dim,
                self.n_blocks,
                self.device,
                goal_dim=self.goal_dim,
                goal_enc_dim=self.goal_enc_dim,
                goal_enc_hidden=self.goal_enc_hidden,
                goal_skip_dim=self.goal_skip_dim,
                hidden_dims=self.hidden_dims,
                sym_trunk_basis=self._trunk_basis,
                sym_goal_basis=self._goal_basis,
            )
            self._ws_cache[key] = ws
        return ws

    def get_deferred_workspaces(
        self, batch: int, horizon: int, *, slot_base: int = 40
    ) -> list[_ActorWorkspace]:
        """Allocate zero-copy contiguous [H, B, dim] workspaces for batched H-step dW & zero-atomic LN/RMS."""
        key = (int(batch), int(horizon), int(slot_base))
        slab = self._defer_slab_cache.get(key)
        if slab is None:
            slab = _ActorDeferredSlab(self, int(batch), int(horizon))
            self._defer_slab_cache[key] = slab
        self._active_defer_slab = slab
        return slab.step_ws

    @torch.no_grad()
    def snapshot_for_sobolev(self) -> None:
        """Copy current online weights into snapshot buffers for race-free stream_phys overlap."""
        self.snap_fp32.copy_(self.pack.w_fp32)
        self.snap_bf16.copy_(self.pack.w_bf16)
        self._snap_head_w_pad_bf16.copy_(self._head_w_pad_bf16)
        if self._has_emb_pad:
            self._snap_emb_w_pad_bf16.copy_(self._emb_w_pad_bf16)
        if self.use_sym_fast_gemm:
            self._copy_sym_to_snap()

    def alloc_grad_buffer(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Allocate a separate contiguous FP32 grad buffer + views matching pack.offsets (for V6)."""
        buf = torch.zeros_like(self.pack.g_fp32)
        views = [buf[s:e].view(shp) for s, e, shp in self.pack.offsets]
        return buf, views

    def _views(
        self, use_snapshot: bool, *, use_target: bool = False
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if use_target and self.pack.has_target:
            return self.pack.tgt_views_fp32, self.pack.tgt_views_bf16
        if use_snapshot:
            return self._snap_views_fp32, self._snap_views_bf16
        return self.pack.param_views_fp32, self.pack.param_views_bf16

    def _head_w_pad(self, use_snapshot: bool, *, use_target: bool = False) -> torch.Tensor:
        if use_target and self.pack.has_target:
            return self._tgt_head_w_pad_bf16
        return self._snap_head_w_pad_bf16 if use_snapshot else self._head_w_pad_bf16

    def _emb_w_pad(self, use_snapshot: bool) -> torch.Tensor:
        return self._snap_emb_w_pad_bf16 if use_snapshot else self._emb_w_pad_bf16

    def _get_rollout_fp8_scratch(self, batch: int) -> dict[str, Any]:
        b = int(batch)
        sc = self._fp8_act_scratch.get(b)
        if sc is None:
            dev = self.device
            tb = self._trunk_basis
            assert tb is not None and self.hidden_dims is not None
            sc = {
                "xp_fp8": torch.empty((b, tb.d_plus_pad), dtype=torch.float8_e4m3fn, device=dev),
                "xm_fp8": torch.empty((b, tb.d_minus_pad), dtype=torch.float8_e4m3fn, device=dev),
                "sp": torch.empty((b, 1), dtype=torch.float32, device=dev),
                "sm": torch.empty((b, 1), dtype=torch.float32, device=dev),
                "pa_fp8": [
                    torch.empty((2, b, d // 2), dtype=torch.float8_e4m3fn, device=dev)
                    for d in self.hidden_dims[:-1]
                ],
                "spa": [
                    torch.empty((2, b, 1), dtype=torch.float32, device=dev)
                    for _ in self.hidden_dims[:-1]
                ],
            }
            self._fp8_act_scratch[b] = sc
        return sc

    @torch.no_grad()
    def _trunk_fwd_sym(
        self,
        obs: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        use_snapshot: bool = False,
        use_target: bool = False,
        obs_norm_override: FastRunningNorm | None = None,
    ) -> None:
        """Exact Involution Eigenspace (Sym-Hadamard) Actor forward (2.00x fewer GEMM FLOPs!)."""
        use_t = bool(use_target and self.pack.has_target)
        w32, _ = self._views(use_snapshot, use_target=use_t)
        on = obs_norm_override if obs_norm_override is not None else self.obs_norm
        tb = self._trunk_basis
        assert tb is not None

        # 1. Input obs_norm + optional GoalBottleneckEncoder + Trunk Emb RMSNorm -> (ws.x_p, ws.x_m)
        if self.has_goal_enc:
            gb = self._goal_basis
            assert gb is not None
            fused_obs_norm_split_ge_rms_sym_fwd(
                obs,
                on,
                w32[self._i_ge_in_w],
                gb,
                ws.x_in,
                ws.g_x_in,
                ws.g_in_p,
                ws.g_in_m,
                ws.g_in_r,
                prop_dim=self.prop_dim,
                direct_dim=self.direct_dim,
                goal_dim=self.goal_dim,
                trunk_in_dim=self.trunk_in_dim,
            )
            n_ge = len(self._ge_idx)
            if n_ge > 0:
                ge0_wp = self._tgt_ge0_wp if use_t else (self._snap_ge0_wp if use_snapshot else self._ge0_wp)
                ge0_wm = self._tgt_ge0_wm if use_t else (self._snap_ge0_wm if use_snapshot else self._ge0_wm)
                ge_w_pm = self._tgt_ge_w_pm if use_t else (self._snap_ge_w_pm if use_snapshot else self._ge_w_pm)
                ge_out_w_pm = self._tgt_ge_out_w_pm if use_t else (self._snap_ge_out_w_pm if use_snapshot else self._ge_out_w_pm)

                torch.mm(ws.g_in_p, ge0_wp.t(), out=ws.g_z_pm[0][0])
                torch.mm(ws.g_in_m, ge0_wm.t(), out=ws.g_z_pm[0][1])
                ge0 = self._ge_idx[0]
                unit_ln_fwd_sym(
                    ws.g_z_pm[0], w32[ge0["ln_w"]], w32[ge0["ln_b"]],
                    ws.g_a_pm[0], ws.g_m[0], ws.g_r[0], act_silu=True,
                )
                for i in range(1, n_ge):
                    ge = self._ge_idx[i]
                    torch.bmm(ws.g_a_pm[i - 1], ge_w_pm[i - 1].transpose(1, 2), out=ws.g_z_pm[i])
                    unit_ln_fwd_sym(
                        ws.g_z_pm[i], w32[ge["ln_w"]], w32[ge["ln_b"]],
                        ws.g_a_pm[i], ws.g_m[i], ws.g_r[i], act_silu=True,
                    )
                torch.bmm(ws.g_a_pm[-1], ge_out_w_pm.transpose(1, 2), out=ws.z_raw_pm)
            else:
                ge_out_wp = self._tgt_ge_out_wp if use_t else (self._snap_ge_out_wp if use_snapshot else self._ge_out_wp)
                ge_out_wm = self._tgt_ge_out_wm if use_t else (self._snap_ge_out_wm if use_snapshot else self._ge_out_wm)
                torch.mm(ws.g_in_p, ge_out_wp.t(), out=ws.z_raw_pm[0])
                torch.mm(ws.g_in_m, ge_out_wm.t(), out=ws.z_raw_pm[1])

            fused_goal_tanh_emb_rms_sym_fwd(
                ws.z_raw_pm,
                w32[self._i_ge_out_b],
                w32[self._i_emb_ln_w],
                tb,
                ws.z_fp32,
                ws.x_in,
                ws.x_p,
                ws.x_m,
                ws.emb_r,
                prop_dim=self.direct_dim,
                z_dim=self.goal_enc_dim,
                trunk_in_dim=self.trunk_in_dim,
            )
        else:
            fused_obs_norm_ens_rms_sym_fwd(
                obs,
                on,
                w32[self._i_emb_ln_w].unsqueeze(0),
                tb,
                ws.x_p.unsqueeze(0),
                ws.x_m.unsqueeze(0),
                cobs_norm_out=ws.x_in,
                rstd_out=ws.emb_r.unsqueeze(0),
                eps=1e-6,
            )

        # 2. Trunk: Asymmetric Pyramid MLP OR SimBa ResNet in exact Hadamard [2, B, M] space!
        emb_wp = self._tgt_emb_wp if use_t else (self._snap_emb_wp if use_snapshot else self._emb_wp)
        emb_wm = self._tgt_emb_wm if use_t else (self._snap_emb_wm if use_snapshot else self._emb_wm)
        if self.is_pyramid:
            pyr_w_pm = self._tgt_pyr_w_pm if use_t else (self._snap_pyr_w_pm if use_snapshot else self._pyr_w_pm)
            if self.use_rollout_fp8 and (not use_t):
                b_cur = int(ws.x_p.shape[0])
                fsc = self._get_rollout_fp8_scratch(b_cur)
                ewp8 = self._snap_emb_wp_fp8 if use_snapshot else self._emb_wp_fp8
                ewm8 = self._snap_emb_wm_fp8 if use_snapshot else self._emb_wm_fp8
                esp = self._snap_emb_sp if use_snapshot else self._emb_sp
                esm = self._snap_emb_sm if use_snapshot else self._emb_sm
                pw8 = self._snap_pyr_w_pm_fp8 if use_snapshot else self._pyr_w_pm_fp8
                pws = self._snap_pyr_w_s_pm if use_snapshot else self._pyr_w_s_pm
                quant_rows_to_fp8(ws.x_p, fsc["xp_fp8"], fsc["sp"])
                quant_rows_to_fp8(ws.x_m, fsc["xm_fp8"], fsc["sm"])
                torch._scaled_mm(
                    fsc["xp_fp8"], ewp8.t(), scale_a=fsc["sp"], scale_b=esp,
                    out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.p_z_pm[0][0],
                )
                torch._scaled_mm(
                    fsc["xm_fp8"], ewm8.t(), scale_a=fsc["sm"], scale_b=esm,
                    out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.p_z_pm[0][1],
                )
                n_pyr = len(self._pyr_idx)
                if n_pyr > 0:
                    unit_ln_fwd_sym_fp8(
                        ws.p_z_pm[0].unsqueeze(0),
                        w32[self._i_emb_act_ln_w].unsqueeze(0),
                        w32[self._i_emb_act_ln_b].unsqueeze(0),
                        fsc["pa_fp8"][0].unsqueeze(0),
                        fsc["spa"][0].unsqueeze(0),
                        y_pm_bf16_out=ws.p_a_pm[0].unsqueeze(0),
                        mean_out=ws.p_m[0].unsqueeze(0),
                        rstd_out=ws.p_r[0].unsqueeze(0),
                        act_silu=True,
                    )
                else:
                    unit_ln_fwd_sym(
                        ws.p_z_pm[0], w32[self._i_emb_act_ln_w], w32[self._i_emb_act_ln_b],
                        ws.p_a_pm[0], ws.p_m[0], ws.p_r[0], act_silu=True,
                    )
                for k, pi in enumerate(self._pyr_idx):
                    for pm in (0, 1):
                        torch._scaled_mm(
                            fsc["pa_fp8"][k][pm], pw8[k][pm].t(),
                            scale_a=fsc["spa"][k][pm], scale_b=pws[k][pm],
                            out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.p_z_pm[k + 1][pm],
                        )
                    if k + 1 < n_pyr:
                        unit_ln_fwd_sym_fp8(
                            ws.p_z_pm[k + 1].unsqueeze(0),
                            w32[pi["ln_w"]].unsqueeze(0),
                            w32[pi["ln_b"]].unsqueeze(0),
                            fsc["pa_fp8"][k + 1].unsqueeze(0),
                            fsc["spa"][k + 1].unsqueeze(0),
                            y_pm_bf16_out=ws.p_a_pm[k + 1].unsqueeze(0),
                            mean_out=ws.p_m[k + 1].unsqueeze(0),
                            rstd_out=ws.p_r[k + 1].unsqueeze(0),
                            act_silu=True,
                        )
                    else:
                        unit_ln_fwd_sym(
                            ws.p_z_pm[k + 1], w32[pi["ln_w"]], w32[pi["ln_b"]],
                            ws.p_a_pm[k + 1], ws.p_m[k + 1], ws.p_r[k + 1], act_silu=True,
                        )
            else:
                torch.mm(ws.x_p, emb_wp.t(), out=ws.p_z_pm[0][0])
                torch.mm(ws.x_m, emb_wm.t(), out=ws.p_z_pm[0][1])
                unit_ln_fwd_sym(
                    ws.p_z_pm[0], w32[self._i_emb_act_ln_w], w32[self._i_emb_act_ln_b],
                    ws.p_a_pm[0], ws.p_m[0], ws.p_r[0], act_silu=True,
                )
                for k, pi in enumerate(self._pyr_idx):
                    # On sm_120: 2mm beats bmm on Pyr1 (K=512, N=256: 9.78 vs 12.59 us); bmm wins on Pyr0/Pyr2
                    if self.hidden_dims[k] == 1024 and self.hidden_dims[k + 1] == 512:
                        torch.mm(ws.p_a_pm[k][0], pyr_w_pm[k][0].t(), out=ws.p_z_pm[k + 1][0])
                        torch.mm(ws.p_a_pm[k][1], pyr_w_pm[k][1].t(), out=ws.p_z_pm[k + 1][1])
                    else:
                        torch.bmm(ws.p_a_pm[k], pyr_w_pm[k].transpose(1, 2), out=ws.p_z_pm[k + 1])
                    unit_ln_fwd_sym(
                        ws.p_z_pm[k + 1], w32[pi["ln_w"]], w32[pi["ln_b"]],
                        ws.p_a_pm[k + 1], ws.p_m[k + 1], ws.p_r[k + 1], act_silu=True,
                    )
            h_trunk_out_pm = ws.p_a_pm[-1]
        else:
            blk_w1_pm = self._tgt_blk_w1_pm if use_t else (self._snap_blk_w1_pm if use_snapshot else self._blk_w1_pm)
            blk_w2_pm = self._tgt_blk_w2_pm if use_t else (self._snap_blk_w2_pm if use_snapshot else self._blk_w2_pm)
            torch.mm(ws.x_p, emb_wp.t(), out=ws.h_in_pm[0][0])
            torch.mm(ws.x_m, emb_wm.t(), out=ws.h_in_pm[0][1])
            for k in range(self.n_blocks):
                bi = self._blk_idx[k]
                torch.bmm(ws.h_in_pm[k], blk_w1_pm[k].transpose(1, 2), out=ws.z1_pm[k])
                unit_ln_fwd_sym(
                    ws.z1_pm[k], w32[bi["ln1_w"]], w32[bi["ln1_b"]],
                    ws.a1_pm[k], ws.m1[k], ws.r1[k], act_silu=True,
                )
                torch.bmm(ws.a1_pm[k], blk_w2_pm[k].transpose(1, 2), out=ws.z2_pm[k])
                unit_ln_fwd_sym(
                    ws.z2_pm[k], w32[bi["ln2_w"]], w32[bi["ln2_b"]],
                    ws.h_in_pm[k + 1], ws.m2[k], ws.r2[k], act_silu=True, res_pm=ws.h_in_pm[k],
                )
            h_trunk_out_pm = ws.h_in_pm[self.n_blocks]

        # 3. Fused Post-RMSNorm Hadamard -> Primal [B, out_h_dim] + Aligned Policy Head [B, 64]
        unit_rms_fwd_sym_to_primal(h_trunk_out_pm, w32[self._i_post_w], ws.h_post, ws.post_r)
        torch.mm(ws.h_post, self._head_w_pad(use_snapshot, use_target=use_t).t(), out=ws.msraw_pad)

    @torch.no_grad()
    def eval_det_in_place(
        self,
        obs: torch.Tensor,
        out_action: torch.Tensor,
        *,
        use_ema: bool = True,
        obs_norm_override: FastRunningNorm | None = None,
        slot: int = 101,
    ) -> torch.Tensor:
        """Zero-alloc deterministic eval (EMA or online) using Sym-Eigenspace when enabled!"""
        b = int(obs.shape[0])
        ws = self.get_workspace(b, slot=slot)
        use_t = bool(use_ema and self.pack.has_target)
        if self.use_sym_fast_gemm and ws.use_sym_fast:
            self._trunk_fwd_sym(obs, ws, use_snapshot=False, use_target=use_t, obs_norm_override=obs_norm_override)
        else:
            assert not use_t, "eval_det_in_place(use_ema=True) requires use_sym_fast_gemm=True"
            self._trunk_fwd(obs, ws, use_snapshot=False)
        w32, _ = self._views(False, use_target=use_t)
        _packed_policy_head_fwd_kernel[(triton.cdiv(b, 8),)](
            ws.msraw_pad,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            out_action,  # unused when DETERMINISTIC=True
            out_action,
            ws.logp,
            ws.raw_a,
            ws.lstd,
            ws.th,
            b,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            self.action_head_beta,
            HEAD_MODE=self._head_mode,
            DETERMINISTIC=True,
            TILE_R=8,
            BLOCK_A=self._block_a,
            num_warps=4,
        )
        return out_action

    @torch.no_grad()
    def _trunk_fwd(
        self,
        obs: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        use_snapshot: bool = False,
    ) -> None:
        if self.use_sym_fast_gemm and ws.use_sym_fast:
            self._trunk_fwd_sym(obs, ws, use_snapshot=use_snapshot)
            return
        b = int(obs.shape[0])
        w32, w16 = self._views(use_snapshot)

        # 1. Running observation norm + optional GoalBottleneckEncoder + Trunk Embedder Norm
        fused_ge_rms = self.has_goal_enc and (self.goal_norm is None) and self.emb_is_rms
        if fused_ge_rms:
            fused_obs_norm_split_ge_rms_fwd(
                obs,
                self.obs_norm,
                w32[self._i_ge_in_w],
                ws.x_in,
                ws.g_x_in,
                ws.g_in_ln,
                ws.g_in_r,
                prop_dim=self.prop_dim,
                direct_dim=self.direct_dim,
                goal_dim=self.goal_dim,
                trunk_in_dim=self.trunk_in_dim,
            )
            h_ge = ws.g_in_ln
            for i, ge in enumerate(self._ge_idx):
                torch.mm(h_ge, w16[ge["w"]].t(), out=ws.g_z[i])
                unit_ln_fwd(
                    ws.g_z[i], w32[ge["ln_w"]], w32[ge["ln_b"]],
                    ws.g_a[i], ws.g_m[i], ws.g_r[i], act_silu=True,
                )
                h_ge = ws.g_a[i]
            torch.mm(h_ge, w16[self._i_ge_out_w].t(), out=ws.z_raw)
            fused_goal_tanh_emb_rms_fwd(
                ws.z_raw,
                w32[self._i_ge_out_b],
                w32[self._i_emb_ln_w],
                ws.z_fp32,
                ws.x_in,
                ws.x_ln_pad,
                ws.emb_r,
                prop_dim=self.direct_dim,
                z_dim=self.goal_enc_dim,
                trunk_in_dim=self.trunk_in_dim,
            )
        elif self.has_goal_enc:
            if self.goal_norm is not None:
                obs_p = obs[:, : self.prop_dim].contiguous()
                obs_g = obs[:, self.prop_dim :].contiguous()
                if self.obs_norm is not None:
                    self.obs_norm.apply_fwd(obs_p, ws.prop_norm_buf)
                elif obs_p.dtype == torch.bfloat16:
                    ws.prop_norm_buf.copy_(obs_p)
                else:
                    ws.prop_norm_buf.copy_(obs_p.to(torch.bfloat16))
                self.goal_norm.apply_fwd(obs_g, ws.g_x_in)
                ws.x_in[:, : self.prop_dim].copy_(ws.prop_norm_buf)
                if self.goal_skip_dim > 0:
                    ws.x_in[:, self.prop_dim : self.direct_dim].copy_(ws.g_x_in[:, : self.goal_skip_dim])
            else:
                if self.obs_norm is not None:
                    self.obs_norm.apply_fwd(obs, ws.x_raw_norm)
                elif obs.dtype == torch.bfloat16:
                    ws.x_raw_norm.copy_(obs)
                else:
                    ws.x_raw_norm.copy_(obs.to(torch.bfloat16))
                ws.x_in[:, : self.direct_dim].copy_(ws.x_raw_norm[:, : self.direct_dim])
                ws.g_x_in.copy_(ws.x_raw_norm[:, self.prop_dim :])

            if self.emb_is_rms:
                unit_rms_fwd(ws.g_x_in, w32[self._i_ge_in_w], ws.g_in_ln, ws.g_in_r)
            else:
                unit_ln_fwd(
                    ws.g_x_in, w32[self._i_ge_in_w], w32[self._i_ge_in_b],
                    ws.g_in_ln, ws.g_in_m, ws.g_in_r, act_silu=False,
                )
            h_ge = ws.g_in_ln
            for i, ge in enumerate(self._ge_idx):
                torch.mm(h_ge, w16[ge["w"]].t(), out=ws.g_z[i])
                unit_ln_fwd(ws.g_z[i], w32[ge["ln_w"]], w32[ge["ln_b"]], ws.g_a[i], ws.g_m[i], ws.g_r[i], act_silu=True)
                h_ge = ws.g_a[i]
            torch.mm(h_ge, w16[self._i_ge_out_w].t(), out=ws.z_raw)
            _goal_tanh_fwd_kernel[(b,)](
                ws.z_raw,
                w32[self._i_ge_out_b],
                ws.z_fp32,
                ws.x_in,
                self.goal_enc_dim,
                self.direct_dim,
                self.trunk_in_dim,
                BLOCK_Z=self._block_z,
                num_warps=2,
            )
            if self.emb_is_rms:
                unit_rms_fwd(ws.x_in, w32[self._i_emb_ln_w], ws.x_ln_pad, ws.emb_r)
            else:
                unit_ln_fwd(ws.x_in, w32[self._i_emb_ln_w], w32[self._i_emb_ln_b], ws.x_ln_pad, ws.emb_m, ws.emb_r, act_silu=False)
        else:
            if self.obs_norm is not None:
                self.obs_norm.apply_fwd(obs, ws.x_in)
            elif obs.dtype == torch.bfloat16:
                ws.x_in.copy_(obs)
            else:
                ws.x_in.copy_(obs.to(torch.bfloat16))
            if self.emb_is_rms:
                unit_rms_fwd(ws.x_in, w32[self._i_emb_ln_w], ws.x_ln_pad, ws.emb_r)
            else:
                unit_ln_fwd(ws.x_in, w32[self._i_emb_ln_w], w32[self._i_emb_ln_b], ws.x_ln_pad, ws.emb_m, ws.emb_r, act_silu=False)

        # 3. Trunk: Asymmetric Pyramid MLP OR SimBa ResNet
        emb_w_pad = self._emb_w_pad(use_snapshot)
        if self.is_pyramid:
            torch.mm(ws.x_ln_pad, emb_w_pad.t(), out=ws.p_z[0])
            unit_ln_fwd(
                ws.p_z[0], w32[self._i_emb_act_ln_w], w32[self._i_emb_act_ln_b],
                ws.p_a[0], ws.p_m[0], ws.p_r[0], act_silu=True,
            )
            for k, pi in enumerate(self._pyr_idx):
                torch.mm(ws.p_a[k], w16[pi["w"]].t(), out=ws.p_z[k + 1])
                unit_ln_fwd(
                    ws.p_z[k + 1], w32[pi["ln_w"]], w32[pi["ln_b"]],
                    ws.p_a[k + 1], ws.p_m[k + 1], ws.p_r[k + 1], act_silu=True,
                )
            h_trunk_out = ws.p_a[-1]
        else:
            torch.mm(ws.x_ln_pad, emb_w_pad.t(), out=ws.h_in[0])
            for k in range(self.n_blocks):
                bi = self._blk_idx[k]
                torch.mm(ws.h_in[k], w16[bi["w1"]].t(), out=ws.z1[k])
                unit_ln_fwd(ws.z1[k], w32[bi["ln1_w"]], w32[bi["ln1_b"]], ws.a1[k], ws.m1[k], ws.r1[k], act_silu=True)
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
            h_trunk_out = ws.h_in[self.n_blocks]

        # 4. Post RMSNorm + Aligned Stacked Policy Head ([B, 256] @ [256, 64])
        unit_rms_fwd(h_trunk_out, w32[self._i_post_w], ws.h_post, ws.post_r)
        torch.mm(ws.h_post, self._head_w_pad(use_snapshot).t(), out=ws.msraw_pad)

    @torch.no_grad()
    def explore_in_place(
        self,
        obs: torch.Tensor,
        out_action: torch.Tensor,
        dones: torch.Tensor | None = None,
        *,
        slot: int = 100,
    ) -> None:
        b = int(obs.shape[0])
        ws = self.get_workspace(b, slot=slot)
        self._trunk_fwd(obs, ws, use_snapshot=False)
        w32 = self.pack.param_views_fp32
        _packed_policy_mean_std_kernel[(b,)](
            ws.msraw_pad,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            ws.mean_buf,
            ws.std_buf,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            BLOCK_A=self._block_a,
            num_warps=2,
        )
        m = self.module
        m._ensure_exploration_state(b, self.a_dim, out_action.device, torch.float32)
        if self.action_head_beta == 0.0:
            ok = fused_explore_step(
                mean=ws.mean_buf,
                std=ws.std_buf,
                dones=dones,
                zeta_cdf=m.zeta_cdf,
                noise=m._noise,
                repeat_count=m._repeat_count,
                repeat_target=m._repeat_target,
                rng_counter=m._rng_counter,
                out_action=out_action,
                seed=m._rng_seed,
            )
            assert ok, "fused_explore_step must run on CUDA"
        else:
            dones_dev = (
                dones.to(device=out_action.device)
                if dones is not None and dones.device != out_action.device
                else dones
            )
            if dones_dev is None:
                done_mask = torch.zeros(b, device=out_action.device, dtype=torch.bool)
            elif dones_dev.dtype == torch.bool:
                done_mask = dones_dev.reshape(-1)
            else:
                done_mask = dones_dev.reshape(-1) > 0.5
            reinit = done_mask | (m._repeat_count <= 0) | (m._repeat_count >= m._repeat_target)
            new_noise = torch.randn(b, self.a_dim, device=out_action.device, dtype=torch.float32)
            new_target = m._sample_repeat_targets(b, out_action.device)
            m._noise.copy_(torch.where(reinit.unsqueeze(-1), new_noise, m._noise))
            m._repeat_target.copy_(torch.where(reinit, new_target, m._repeat_target))
            m._repeat_count.copy_(
                torch.where(reinit, torch.ones_like(m._repeat_count), m._repeat_count + 1)
            )
            pre_action = ws.mean_buf.float() + ws.std_buf.float() * m._noise
            m._apply_head_squash(pre_action, out=out_action)

    @torch.no_grad()
    def sample_fwd(
        self,
        obs: torch.Tensor,
        eps: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        deterministic: bool = False,
        use_snapshot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = int(obs.shape[0])
        self._trunk_fwd(obs, ws, use_snapshot=use_snapshot)
        w32, _ = self._views(use_snapshot)
        _packed_policy_head_fwd_kernel[(triton.cdiv(b, 8),)](
            ws.msraw_pad,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            eps,
            ws.act,
            ws.logp,
            ws.raw_a,
            ws.lstd,
            ws.th,
            b,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            self.action_head_beta,
            HEAD_MODE=self._head_mode,
            DETERMINISTIC=deterministic,
            TILE_R=8,
            BLOCK_A=self._block_a,
            num_warps=4,
        )
        return ws.act, ws.logp

    @torch.no_grad()
    def _sample_bwd_sym(
        self,
        d_act: torch.Tensor,
        d_logp: torch.Tensor | None,
        eps: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        deterministic: bool = False,
        do_dw: bool = True,
        d_obs_out: torch.Tensor | None = None,
        use_snapshot: bool = False,
        grad_views: list[torch.Tensor] | None = None,
        defer_dw: bool | None = None,
        step_idx: int = 0,
        dw_weight: float = 1.0,
        is_first_deferred: bool = False,
    ) -> None:
        """Exact Involution Eigenspace Actor backward (+ hoisted batched GoalEncoder backward!)."""
        b = ws.batch
        w32, _ = self._views(use_snapshot)
        head_w_pad = self._head_w_pad(use_snapshot)
        use_defer = bool(do_dw and (self.accumulate_dw_deferred if defer_dw is None else defer_dw))

        slab: _ActorDeferredSlab | None = None
        if use_defer:
            slab = ws._defer_slab if ws._defer_slab is not None else self._active_defer_slab
            assert slab is not None and slab.batch == b and slab.use_sym_fast
            self._active_defer_slab = slab
            s_idx = ws._defer_step_idx if ws._defer_step_idx >= 0 else int(step_idx)
            p_accum = not bool(is_first_deferred)
            g32 = None
            g_scale = float(dw_weight)
            inv_g_scale = (1.0 / g_scale) if g_scale != 1.0 else 1.0
            immediate_dw = False
        else:
            s_idx = 0
            p_accum = False
            g32 = (grad_views if grad_views is not None else self.pack.grad_views_fp32) if do_dw else None
            g_scale = 1.0
            inv_g_scale = 1.0
            immediate_dw = bool(do_dw)

        # 1. Packed Policy Head Backward (256-CTA saturated on RTX 5090!)
        if use_defer:
            assert slab is not None
            head_mode_b = 3 if p_accum else 2
            head_grid = slab.g_head
            pdmb_t = slab.pdmb
            pdsb_t = slab.pdsb
        elif immediate_dw:
            head_mode_b = 1
            head_grid = min(triton.cdiv(b, 8), 256)
            pdmb_t = w32[self._i_mean_b]
            pdsb_t = w32[self._i_std_b]
        else:
            head_mode_b = 0
            head_grid = triton.cdiv(b, 4)
            pdmb_t = w32[self._i_mean_b]
            pdsb_t = w32[self._i_std_b]

        dmsraw_dst = slab.dmsraw_pad_all[s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dmsraw_pad
        _packed_policy_head_bwd_kernel[(head_grid,)](
            d_act,
            d_logp if d_logp is not None else ws.logp,
            eps,
            ws.act,
            ws.raw_a,
            ws.lstd,
            ws.th,
            dmsraw_dst,
            g32[self._i_mean_b] if g32 is not None else w32[self._i_mean_b],
            g32[self._i_std_b] if g32 is not None else w32[self._i_std_b],
            pdmb_t,
            pdsb_t,
            b,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            self.action_head_beta,
            g_scale,
            HEAD_MODE=self._head_mode,
            HAS_DLOGP=(d_logp is not None),
            DETERMINISTIC=deterministic,
            HAS_GSCALE=(g_scale != 1.0),
            MODE=head_mode_b,
            GRID_G=head_grid,
            BLOCK_A=self._block_a,
            num_warps=2,
        )

        torch.mm(dmsraw_dst, head_w_pad, out=ws.gh)
        if immediate_dw:
            assert g32 is not None
            torch.mm(dmsraw_dst.t(), ws.h_post, out=self._dw_head_pad_bf16)
            g32[self._i_mean_w].add_(self._dw_head_pad_bf16[: self.a_dim])
            if not deterministic:
                g32[self._i_std_w].add_(
                    self._dw_head_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim]
                )
        elif use_defer and slab is not None and ws._defer_slab is None:
            slab.h_post_all[s_idx].copy_(ws.h_post)

        # 2. Fused Post-RMSNorm Primal -> Hadamard backward
        h_trunk_out_pm = ws.p_a_pm[-1] if self.is_pyramid else ws.h_in_pm[self.n_blocks]
        unit_rms_bwd_primal_to_sym(
            ws.gh,
            h_trunk_out_pm,
            w32[self._i_post_w],
            ws.post_r,
            ws.gh_tmp_pm,
            g32[self._i_post_w] if g32 is not None else None,
            partial_dw=(slab.partial_dw[self._i_post_w] if (use_defer and slab is not None) else None),
            partial_accum=p_accum,
            partial_grid=(slab.partial_grid[self._i_post_w] if (use_defer and slab is not None) else 0),
        )

        # 3. Trunk backward in exact Hadamard [2, B, M] space!
        if self.is_pyramid:
            pyr_w_pm = self._snap_pyr_w_pm if use_snapshot else self._pyr_w_pm
            gh_p = ws.gh_tmp_pm
            for k in range(len(self._pyr_idx) - 1, -1, -1):
                pi = self._pyr_idx[k]
                gp_z_dst = slab.gp_z_pm_all[k + 1][:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gp_z_pm[k + 1]
                unit_ln_bwd_sym(
                    gh_p,
                    ws.p_z_pm[k + 1],
                    w32[pi["ln_w"]],
                    w32[pi["ln_b"]],
                    ws.p_m[k + 1],
                    ws.p_r[k + 1],
                    gp_z_dst,
                    g32[pi["ln_w"]] if g32 is not None else None,
                    g32[pi["ln_b"]] if g32 is not None else None,
                    act_silu=True,
                    partial_dw=(slab.partial_dw[pi["ln_w"]] if (use_defer and slab is not None) else None),
                    partial_db=(slab.partial_db[pi["ln_b"]] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[pi["ln_w"]] if (use_defer and slab is not None) else 0),
                )
                # On sm_120: 2mm CRUSHES NN bmm on Pyr0 dX (28.3 vs 46.9 us) and Pyr1 dX (10.6 vs 13.9 us)!
                if self.hidden_dims[k + 1] >= 512:
                    torch.mm(gp_z_dst[0], pyr_w_pm[k][0], out=ws.gp_a_pm[k][0])
                    torch.mm(gp_z_dst[1], pyr_w_pm[k][1], out=ws.gp_a_pm[k][1])
                else:
                    torch.bmm(gp_z_dst, pyr_w_pm[k], out=ws.gp_a_pm[k])
                if immediate_dw:
                    assert g32 is not None
                    dw_pm = self._dw_pyr_w_pm[k]
                    torch.mm(gp_z_dst[0].t(), ws.p_a_pm[k][0], out=dw_pm[0])
                    torch.mm(gp_z_dst[1].t(), ws.p_a_pm[k][1], out=dw_pm[1])
                    add_sym_dw_swap(dw_pm, g32[pi["w"]])
                elif use_defer and slab is not None and ws._defer_slab is None:
                    slab.p_a_pm_all[k][:, s_idx].copy_(ws.p_a_pm[k])
                gh_p = ws.gp_a_pm[k]

            gp_z0_dst = slab.gp_z_pm_all[0][:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gp_z_pm[0]
            unit_ln_bwd_sym(
                gh_p,
                ws.p_z_pm[0],
                w32[self._i_emb_act_ln_w],
                w32[self._i_emb_act_ln_b],
                ws.p_m[0],
                ws.p_r[0],
                gp_z0_dst,
                g32[self._i_emb_act_ln_w] if g32 is not None else None,
                g32[self._i_emb_act_ln_b] if g32 is not None else None,
                act_silu=True,
                partial_dw=(slab.partial_dw[self._i_emb_act_ln_w] if (use_defer and slab is not None) else None),
                partial_db=(slab.partial_db[self._i_emb_act_ln_b] if (use_defer and slab is not None) else None),
                partial_accum=p_accum,
                partial_grid=(slab.partial_grid[self._i_emb_act_ln_w] if (use_defer and slab is not None) else 0),
            )
            gh_cur_pm = gp_z0_dst
        else:
            blk_w1_pm = self._snap_blk_w1_pm if use_snapshot else self._blk_w1_pm
            blk_w2_pm = self._snap_blk_w2_pm if use_snapshot else self._blk_w2_pm
            gh_cur_pm = ws.gh_tmp_pm
            gh_other_pm = ws.gh_pm
            for k in range(self.n_blocks - 1, -1, -1):
                bi = self._blk_idx[k]
                gz2_dst = slab.gz2_pm_all[k][:, s_idx] if (use_defer and slab is not None) else ws.gz2_pm
                unit_ln_bwd_sym(
                    gh_cur_pm,
                    ws.z2_pm[k],
                    w32[bi["ln2_w"]],
                    w32[bi["ln2_b"]],
                    ws.m2[k],
                    ws.r2[k],
                    gz2_dst,
                    g32[bi["ln2_w"]] if g32 is not None else None,
                    g32[bi["ln2_b"]] if g32 is not None else None,
                    act_silu=True,
                    partial_dw=(slab.partial_dw[bi["ln2_w"]] if (use_defer and slab is not None) else None),
                    partial_db=(slab.partial_db[bi["ln2_b"]] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[bi["ln2_w"]] if (use_defer and slab is not None) else 0),
                )
                torch.bmm(gz2_dst, blk_w2_pm[k], out=ws.ga1_pm)
                if immediate_dw:
                    assert g32 is not None
                    dw_pm = self._dw_blk_w2_pm[k]
                    torch.bmm(gz2_dst.transpose(1, 2), ws.a1_pm[k], out=dw_pm)
                    add_sym_dw_swap(dw_pm, g32[bi["w2"]])
                elif use_defer and slab is not None and ws._defer_slab is None:
                    slab.a1_pm_all[k][:, s_idx].copy_(ws.a1_pm[k])

                gz1_dst = slab.gz1_pm_all[k][:, s_idx] if (use_defer and slab is not None) else ws.gz1_pm
                unit_ln_bwd_sym(
                    ws.ga1_pm,
                    ws.z1_pm[k],
                    w32[bi["ln1_w"]],
                    w32[bi["ln1_b"]],
                    ws.m1[k],
                    ws.r1[k],
                    gz1_dst,
                    g32[bi["ln1_w"]] if g32 is not None else None,
                    g32[bi["ln1_b"]] if g32 is not None else None,
                    act_silu=True,
                    partial_dw=(slab.partial_dw[bi["ln1_w"]] if (use_defer and slab is not None) else None),
                    partial_db=(slab.partial_db[bi["ln1_b"]] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[bi["ln1_w"]] if (use_defer and slab is not None) else 0),
                )
                torch.baddbmm(gh_cur_pm, gz1_dst, blk_w1_pm[k], out=gh_other_pm)
                if immediate_dw:
                    assert g32 is not None
                    dw_pm = self._dw_blk_w1_pm[k]
                    torch.bmm(gz1_dst.transpose(1, 2), ws.h_in_pm[k], out=dw_pm)
                    add_sym_dw_swap(dw_pm, g32[bi["w1"]])
                elif use_defer and slab is not None and ws._defer_slab is None:
                    slab.h_in_pm_all[k][:, s_idx].copy_(ws.h_in_pm[k])
                gh_cur_pm, gh_other_pm = gh_other_pm, gh_cur_pm
            if use_defer and slab is not None:
                slab.gh_emb_pm_all[:, s_idx].copy_(gh_cur_pm)

        # 4. Embedder backward (2 half-width GEMMs!) + Fused Emb-RMS / Hoisted GoalEncoder
        tb = self._trunk_basis
        assert tb is not None
        emb_wp = self._snap_emb_wp if use_snapshot else self._emb_wp
        emb_wm = self._snap_emb_wm if use_snapshot else self._emb_wm
        if immediate_dw:
            assert g32 is not None
            torch.mm(gh_cur_pm[0].t(), ws.x_p, out=self._dw_emb_wp)
            torch.mm(gh_cur_pm[1].t(), ws.x_m, out=self._dw_emb_wm)
            add_sym_dw_gen(self._dw_emb_wp, self._dw_emb_wm, tb, g32[self._i_emb_w])
        elif use_defer and slab is not None and ws._defer_slab is None:
            slab.x_p_all[s_idx].copy_(ws.x_p)
            slab.x_m_all[s_idx].copy_(ws.x_m)

        if do_dw or d_obs_out is not None:
            torch.mm(gh_cur_pm[0], emb_wp, out=ws.gx_p)
            torch.mm(gh_cur_pm[1], emb_wm, out=ws.gx_m)
            if self.has_goal_enc:
                gz_dst = slab.gz_post_all[s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gz_post
                actor_emb_rms_bwd_sym_hoist(
                    ws.gx_p,
                    ws.gx_m,
                    ws.x_in,
                    w32[self._i_emb_ln_w],
                    ws.emb_r,
                    tb,
                    gz_dst,
                    prop_dim=self.prop_dim,
                    direct_dim=self.direct_dim,
                    z_dim=self.goal_enc_dim,
                    d_obs_out=d_obs_out,
                    obs_norm=self.obs_norm,
                    inv_g_scale=inv_g_scale,
                    dw_out=(g32[self._i_emb_ln_w] if g32 is not None else None),
                    partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
                )
                # V2.2: When hoist_goal_bwd=True in deferred BPTT, GoalEnc bwd runs ONCE batched in finalize_batched_dw!
                if not (self.hoist_goal_bwd and use_defer):
                    gb = self._goal_basis
                    assert gb is not None
                    dz_pre_dst = slab.dz_pre_pm_all[:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dz_pre_pm
                    goal_tanh_bwd_sym_batched(
                        gz_dst,
                        ws.z_fp32,
                        dz_pre_dst,
                        g32[self._i_ge_out_b] if g32 is not None else None,
                    )
                    n_ge = len(self._ge_idx)
                    if n_ge > 0:
                        ge_out_w_pm = self._snap_ge_out_w_pm if use_snapshot else self._ge_out_w_pm
                        ge_w_pm = self._snap_ge_w_pm if use_snapshot else self._ge_w_pm
                        ge0_wp = self._snap_ge0_wp if use_snapshot else self._ge0_wp
                        ge0_wm = self._snap_ge0_wm if use_snapshot else self._ge0_wm
                        if immediate_dw:
                            assert g32 is not None
                            torch.bmm(dz_pre_dst.transpose(1, 2), ws.g_a_pm[-1], out=self._dw_ge_out_w_pm)
                            add_sym_dw_swap(self._dw_ge_out_w_pm, g32[self._i_ge_out_w])
                        torch.bmm(dz_pre_dst, ge_out_w_pm, out=ws.dg_a_pm[-1])
                        dg_cur = ws.dg_a_pm[-1]
                        for i in range(n_ge - 1, -1, -1):
                            ge = self._ge_idx[i]
                            dg_z_dst = slab.dg_z_pm_all[i][:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dg_z_pm[i]
                            unit_ln_bwd_sym(
                                dg_cur,
                                ws.g_z_pm[i],
                                w32[ge["ln_w"]],
                                w32[ge["ln_b"]],
                                ws.g_m[i],
                                ws.g_r[i],
                                dg_z_dst,
                                g32[ge["ln_w"]] if g32 is not None else None,
                                g32[ge["ln_b"]] if g32 is not None else None,
                                act_silu=True,
                                partial_dw=(slab.partial_dw[ge["ln_w"]] if (use_defer and slab is not None) else None),
                                partial_db=(slab.partial_db[ge["ln_b"]] if (use_defer and slab is not None) else None),
                                partial_accum=p_accum,
                                partial_grid=(slab.partial_grid[ge["ln_w"]] if (use_defer and slab is not None) else 0),
                            )
                            if i > 0:
                                if immediate_dw:
                                    assert g32 is not None
                                    torch.bmm(dg_z_dst.transpose(1, 2), ws.g_a_pm[i - 1], out=self._dw_ge_w_pm[i - 1])
                                    add_sym_dw_swap(self._dw_ge_w_pm[i - 1], g32[ge["w"]])
                                torch.bmm(dg_z_dst, ge_w_pm[i - 1], out=ws.dg_a_pm[i - 1])
                                dg_cur = ws.dg_a_pm[i - 1]
                            else:
                                if immediate_dw:
                                    assert g32 is not None
                                    torch.mm(dg_z_dst[0].t(), ws.g_in_p, out=self._dw_ge0_wp)
                                    torch.mm(dg_z_dst[1].t(), ws.g_in_m, out=self._dw_ge0_wm)
                                    add_sym_dw_gen(self._dw_ge0_wp, self._dw_ge0_wm, gb, g32[ge["w"]])
                                torch.mm(dg_z_dst[0], ge0_wp, out=ws.dg_in_p)
                                torch.mm(dg_z_dst[1], ge0_wm, out=ws.dg_in_m)
                    else:
                        ge_out_wp = self._snap_ge_out_wp if use_snapshot else self._ge_out_wp
                        ge_out_wm = self._snap_ge_out_wm if use_snapshot else self._ge_out_wm
                        if immediate_dw:
                            assert g32 is not None
                            torch.mm(dz_pre_dst[0].t(), ws.g_in_p, out=self._dw_ge_out_wp)
                            torch.mm(dz_pre_dst[1].t(), ws.g_in_m, out=self._dw_ge_out_wm)
                            add_sym_dw_gen(self._dw_ge_out_wp, self._dw_ge_out_wm, gb, g32[self._i_ge_out_w])
                        torch.mm(dz_pre_dst[0], ge_out_wp, out=ws.dg_in_p)
                        torch.mm(dz_pre_dst[1], ge_out_wm, out=ws.dg_in_m)

                    dg_x_dst = ws.dg_x_in if d_obs_out is not None else None
                    unit_rms_bwd_sym_gen(
                        ws.dg_in_p,
                        ws.dg_in_m,
                        ws.g_x_in,
                        w32[self._i_ge_in_w],
                        ws.g_in_r,
                        gb,
                        dg_x_dst,
                        dw_out=(g32[self._i_ge_in_w] if g32 is not None else None),
                        partial_dw=(slab.partial_dw[self._i_ge_in_w] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_ge_in_w] if (use_defer and slab is not None) else 0),
                    )
                    if d_obs_out is not None:
                        if self.obs_norm is not None:
                            clip_lim = self.obs_norm.clip - 1e-3
                            istd_g = self.obs_norm.inv_std[self.prop_dim :]
                            gx_g = torch.where(
                                ws.g_x_in.float().abs() < clip_lim,
                                ws.dg_x_in * istd_g,
                                torch.zeros_like(ws.dg_x_in),
                            )
                            if inv_g_scale != 1.0:
                                gx_g.mul_(inv_g_scale)
                            d_obs_out[:, self.prop_dim :].copy_(gx_g)
                        else:
                            if inv_g_scale != 1.0:
                                torch.mul(ws.dg_x_in, inv_g_scale, out=d_obs_out[:, self.prop_dim :])
                            else:
                                d_obs_out[:, self.prop_dim :].copy_(ws.dg_x_in)
            else:
                unit_rms_bwd_sym_gen(
                    ws.gx_p,
                    ws.gx_m,
                    ws.x_in,
                    w32[self._i_emb_ln_w],
                    ws.emb_r,
                    tb,
                    d_obs_out,
                    dw_out=(g32[self._i_emb_ln_w] if g32 is not None else None),
                    obs_norm=self.obs_norm,
                    partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
                    gx_scale=inv_g_scale,
                    shared_x=False,
                )

    @torch.no_grad()
    def sample_bwd(
        self,
        d_act: torch.Tensor,
        d_logp: torch.Tensor | None,
        eps: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        deterministic: bool = False,
        do_dw: bool = True,
        d_obs_out: torch.Tensor | None = None,
        use_snapshot: bool = False,
        grad_views: list[torch.Tensor] | None = None,
        defer_dw: bool | None = None,
        step_idx: int = 0,
        dw_weight: float = 1.0,
        is_first_deferred: bool = False,
    ) -> None:
        if self.use_sym_fast_gemm and ws.use_sym_fast:
            self._sample_bwd_sym(
                d_act, d_logp, eps, ws,
                deterministic=deterministic, do_dw=do_dw, d_obs_out=d_obs_out,
                use_snapshot=use_snapshot, grad_views=grad_views, defer_dw=defer_dw,
                step_idx=step_idx, dw_weight=dw_weight, is_first_deferred=is_first_deferred,
            )
            return
        b = ws.batch
        w32, w16 = self._views(use_snapshot)
        head_w_pad = self._head_w_pad(use_snapshot)
        use_defer = bool(do_dw and (self.accumulate_dw_deferred if defer_dw is None else defer_dw))

        slab: _ActorDeferredSlab | None = None
        if use_defer:
            slab = ws._defer_slab
            if slab is None:
                slab = self._active_defer_slab
            assert slab is not None and slab.batch == b, (
                "defer_dw=True requires workspaces from get_deferred_workspaces(batch, horizon)"
            )
            self._active_defer_slab = slab
            s_idx = ws._defer_step_idx if ws._defer_step_idx >= 0 else int(step_idx)
            p_accum = not bool(is_first_deferred)
            g32 = None
            g_scale = float(dw_weight)
            inv_g_scale = (1.0 / g_scale) if g_scale != 1.0 else 1.0
            immediate_dw = False
        else:
            s_idx = 0
            p_accum = False
            g32 = (grad_views if grad_views is not None else self.pack.grad_views_fp32) if do_dw else None
            g_scale = 1.0
            inv_g_scale = 1.0
            immediate_dw = bool(do_dw)

        # 1. Packed Policy Head Backward (aligned [B, 64] BF16 out, zero-atomic partial when deferred!)
        if use_defer:
            assert slab is not None
            head_mode_b = 3 if p_accum else 2
            head_grid = slab.g_head
            pdmb_t = slab.pdmb
            pdsb_t = slab.pdsb
        elif immediate_dw:
            head_mode_b = 1
            head_grid = min(triton.cdiv(b, 16), 64)
            pdmb_t = w32[self._i_mean_b]
            pdsb_t = w32[self._i_std_b]
        else:
            head_mode_b = 0
            head_grid = triton.cdiv(b, 4)
            pdmb_t = w32[self._i_mean_b]
            pdsb_t = w32[self._i_std_b]

        dmsraw_dst = slab.dmsraw_pad_all[s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dmsraw_pad
        _packed_policy_head_bwd_kernel[(head_grid,)](
            d_act,
            d_logp if d_logp is not None else ws.logp,
            eps,
            ws.act,
            ws.raw_a,
            ws.lstd,
            ws.th,
            dmsraw_dst,
            g32[self._i_mean_b] if g32 is not None else w32[self._i_mean_b],
            g32[self._i_std_b] if g32 is not None else w32[self._i_std_b],
            pdmb_t,
            pdsb_t,
            b,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            self.action_head_beta,
            g_scale,
            HEAD_MODE=self._head_mode,
            HAS_DLOGP=(d_logp is not None),
            DETERMINISTIC=deterministic,
            HAS_GSCALE=(g_scale != 1.0),
            MODE=head_mode_b,
            GRID_G=head_grid,
            BLOCK_A=self._block_a,
            num_warps=2,
        )

        # Head linear bwd: 1 aligned GEMM gh_post = dmsraw_pad @ head_w_pad!
        torch.mm(dmsraw_dst, head_w_pad, out=ws.gh)
        if immediate_dw:
            assert g32 is not None
            torch.mm(dmsraw_dst.t(), ws.h_post, out=self._dw_head_pad_bf16)
            g32[self._i_mean_w].add_(self._dw_head_pad_bf16[: self.a_dim])
            if not deterministic:
                g32[self._i_std_w].add_(
                    self._dw_head_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim]
                )
        elif use_defer and slab is not None and ws._defer_slab is None:
            slab.h_post_all[s_idx].copy_(ws.h_post)

        # 2. Post RMSNorm bwd -> ws.gh_tmp
        h_trunk_out = ws.p_a[-1] if self.is_pyramid else ws.h_in[self.n_blocks]
        unit_rms_bwd(
            ws.gh,
            h_trunk_out,
            w32[self._i_post_w],
            ws.post_r,
            ws.gh_tmp,
            g32[self._i_post_w] if g32 is not None else None,
            partial_dw=(slab.partial_dw[self._i_post_w] if (use_defer and slab is not None) else None),
            partial_accum=p_accum,
            partial_grid=(slab.partial_grid[self._i_post_w] if (use_defer and slab is not None) else 0),
        )

        # 3. Trunk bwd: Asymmetric Pyramid MLP OR SimBa ResNet
        if self.is_pyramid:
            gh_p = ws.gh_tmp
            for k in range(len(self._pyr_idx) - 1, -1, -1):
                pi = self._pyr_idx[k]
                gp_z_dst = slab.gp_z_all[k + 1][s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gp_z[k + 1]
                unit_ln_bwd(
                    gh_p,
                    ws.p_z[k + 1],
                    w32[pi["ln_w"]],
                    w32[pi["ln_b"]],
                    ws.p_m[k + 1],
                    ws.p_r[k + 1],
                    gp_z_dst,
                    g32[pi["ln_w"]] if g32 is not None else None,
                    g32[pi["ln_b"]] if g32 is not None else None,
                    act_silu=True,
                    partial_dw=(slab.partial_dw[pi["ln_w"]] if (use_defer and slab is not None) else None),
                    partial_db=(slab.partial_db[pi["ln_b"]] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[pi["ln_w"]] if (use_defer and slab is not None) else 0),
                )
                torch.mm(gp_z_dst, w16[pi["w"]], out=ws.gp_a[k])
                if immediate_dw:
                    assert g32 is not None
                    dw_t = self._dw_bf16[pi["w"]]
                    torch.mm(gp_z_dst.t(), ws.p_a[k], out=dw_t)
                    g32[pi["w"]].add_(dw_t)
                elif use_defer and slab is not None and ws._defer_slab is None:
                    slab.p_a_all[k][s_idx].copy_(ws.p_a[k])
                gh_p = ws.gp_a[k]

            gp_z0_dst = slab.gp_z_all[0][s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gp_z[0]
            unit_ln_bwd(
                gh_p,
                ws.p_z[0],
                w32[self._i_emb_act_ln_w],
                w32[self._i_emb_act_ln_b],
                ws.p_m[0],
                ws.p_r[0],
                gp_z0_dst,
                g32[self._i_emb_act_ln_w] if g32 is not None else None,
                g32[self._i_emb_act_ln_b] if g32 is not None else None,
                act_silu=True,
                partial_dw=(slab.partial_dw[self._i_emb_act_ln_w] if (use_defer and slab is not None) else None),
                partial_db=(slab.partial_db[self._i_emb_act_ln_b] if (use_defer and slab is not None) else None),
                partial_accum=p_accum,
                partial_grid=(slab.partial_grid[self._i_emb_act_ln_w] if (use_defer and slab is not None) else 0),
            )
            gh_cur = gp_z0_dst
        else:
            gh_cur = ws.gh_tmp
            gh_other = ws.gh
            for k in range(self.n_blocks - 1, -1, -1):
                bi = self._blk_idx[k]
                gz2_dst = slab.gz2_all[k][s_idx] if (use_defer and slab is not None) else ws.gz2
                unit_ln_bwd(
                    gh_cur,
                    ws.z2[k],
                    w32[bi["ln2_w"]],
                    w32[bi["ln2_b"]],
                    ws.m2[k],
                    ws.r2[k],
                    gz2_dst,
                    g32[bi["ln2_w"]] if g32 is not None else None,
                    g32[bi["ln2_b"]] if g32 is not None else None,
                    act_silu=True,
                    partial_dw=(slab.partial_dw[bi["ln2_w"]] if (use_defer and slab is not None) else None),
                    partial_db=(slab.partial_db[bi["ln2_b"]] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[bi["ln2_w"]] if (use_defer and slab is not None) else 0),
                )
                torch.mm(gz2_dst, w16[bi["w2"]], out=ws.ga1)
                if immediate_dw:
                    assert g32 is not None
                    dw_t = self._dw_bf16[bi["w2"]]
                    torch.mm(gz2_dst.t(), ws.a1[k], out=dw_t)
                    g32[bi["w2"]].add_(dw_t)
                elif use_defer and slab is not None and ws._defer_slab is None:
                    slab.a1_all[k][s_idx].copy_(ws.a1[k])

                gz1_dst = slab.gz1_all[k][s_idx] if (use_defer and slab is not None) else ws.gz1
                unit_ln_bwd(
                    ws.ga1,
                    ws.z1[k],
                    w32[bi["ln1_w"]],
                    w32[bi["ln1_b"]],
                    ws.m1[k],
                    ws.r1[k],
                    gz1_dst,
                    g32[bi["ln1_w"]] if g32 is not None else None,
                    g32[bi["ln1_b"]] if g32 is not None else None,
                    act_silu=True,
                    partial_dw=(slab.partial_dw[bi["ln1_w"]] if (use_defer and slab is not None) else None),
                    partial_db=(slab.partial_db[bi["ln1_b"]] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[bi["ln1_w"]] if (use_defer and slab is not None) else 0),
                )
                torch.addmm(gh_cur, gz1_dst, w16[bi["w1"]], out=gh_other)
                if immediate_dw:
                    assert g32 is not None
                    dw_t = self._dw_bf16[bi["w1"]]
                    torch.mm(gz1_dst.t(), ws.h_in[k], out=dw_t)
                    g32[bi["w1"]].add_(dw_t)
                elif use_defer and slab is not None and ws._defer_slab is None:
                    slab.h_in_all[k][s_idx].copy_(ws.h_in[k])
                gh_cur, gh_other = gh_other, gh_cur
            if use_defer and slab is not None:
                slab.gh_emb_all[s_idx].copy_(gh_cur)

        # 4. Embedder bwd: h_in[0] (or p_z[0]) = x_ln_pad @ emb_w_pad^T (32-aligned!)
        emb_w_pad = self._emb_w_pad(use_snapshot)
        if immediate_dw:
            assert g32 is not None
            torch.mm(gh_cur.t(), ws.x_ln_pad, out=self._dw_emb_pad_bf16)
            g32[self._i_emb_w].add_(self._dw_emb_pad_bf16[:, : self.trunk_in_dim])
        elif use_defer and slab is not None and ws._defer_slab is None:
            slab.x_ln_pad_all[s_idx].copy_(ws.x_ln_pad)

        if do_dw or d_obs_out is not None:
            torch.mm(gh_cur, emb_w_pad, out=ws.gx_ln_pad)
            if self.has_goal_enc:
                if self.emb_is_rms:
                    unit_rms_bwd(
                        ws.gx_ln_pad,
                        ws.x_in,
                        w32[self._i_emb_ln_w],
                        ws.emb_r,
                        ws.gx_cat,
                        g32[self._i_emb_ln_w] if g32 is not None else None,
                        partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
                    )
                else:
                    unit_ln_bwd(
                        ws.gx_ln_pad,
                        ws.x_in,
                        w32[self._i_emb_ln_w],
                        w32[self._i_emb_ln_b],
                        ws.emb_m,
                        ws.emb_r,
                        ws.gx_cat,
                        g32[self._i_emb_ln_w] if g32 is not None else None,
                        g32[self._i_emb_ln_b] if g32 is not None else None,
                        act_silu=False,
                        partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                        partial_db=(slab.partial_db[self._i_emb_ln_b] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
                    )

                # GoalBottleneckEncoder bwd
                dz_pre_dst = slab.dz_pre_all[s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dz_pre
                if use_defer:
                    assert slab is not None
                    gt_mode = 3 if p_accum else 2
                    gt_grid = slab.g_head
                    pdzb_t = slab.pdzb
                elif immediate_dw:
                    gt_mode = 1
                    gt_grid = min(triton.cdiv(b, 16), 64)
                    pdzb_t = w32[self._i_ge_out_b]
                else:
                    gt_mode = 0
                    gt_grid = triton.cdiv(b, 4)
                    pdzb_t = w32[self._i_ge_out_b]
                _goal_tanh_bwd_kernel[(gt_grid,)](
                    ws.gx_cat,
                    ws.z_fp32,
                    dz_pre_dst,
                    g32[self._i_ge_out_b] if g32 is not None else w32[self._i_ge_out_b],
                    pdzb_t,
                    b,
                    self.goal_enc_dim,
                    self.direct_dim,
                    self.trunk_in_dim,
                    MODE=gt_mode,
                    GRID_G=gt_grid,
                    BLOCK_Z=self._block_z,
                    num_warps=2,
                )
                n_ge = len(self._ge_idx)
                h_ge_last = ws.g_a[-1] if n_ge > 0 else ws.g_in_ln
                if immediate_dw:
                    assert g32 is not None
                    dw_t = self._dw_bf16[self._i_ge_out_w]
                    torch.mm(dz_pre_dst.t(), h_ge_last, out=dw_t)
                    g32[self._i_ge_out_w].add_(dw_t)
                elif use_defer and slab is not None and ws._defer_slab is None:
                    if n_ge > 0:
                        slab.g_a_all[-1][s_idx].copy_(ws.g_a[-1])
                    else:
                        slab.g_in_ln_all[s_idx].copy_(ws.g_in_ln)

                if n_ge > 0:
                    torch.mm(dz_pre_dst, w16[self._i_ge_out_w], out=ws.dg_a[-1])
                    dg_cur = ws.dg_a[-1]
                    for i in range(n_ge - 1, -1, -1):
                        ge = self._ge_idx[i]
                        dg_z_dst = slab.dg_z_all[i][s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dg_z[i]
                        unit_ln_bwd(
                            dg_cur,
                            ws.g_z[i],
                            w32[ge["ln_w"]],
                            w32[ge["ln_b"]],
                            ws.g_m[i],
                            ws.g_r[i],
                            dg_z_dst,
                            g32[ge["ln_w"]] if g32 is not None else None,
                            g32[ge["ln_b"]] if g32 is not None else None,
                            act_silu=True,
                            partial_dw=(slab.partial_dw[ge["ln_w"]] if (use_defer and slab is not None) else None),
                            partial_db=(slab.partial_db[ge["ln_b"]] if (use_defer and slab is not None) else None),
                            partial_accum=p_accum,
                            partial_grid=(slab.partial_grid[ge["ln_w"]] if (use_defer and slab is not None) else 0),
                        )
                        h_prev = ws.g_a[i - 1] if i > 0 else ws.g_in_ln
                        if immediate_dw:
                            assert g32 is not None
                            dw_t = self._dw_bf16[ge["w"]]
                            torch.mm(dg_z_dst.t(), h_prev, out=dw_t)
                            g32[ge["w"]].add_(dw_t)
                        elif use_defer and slab is not None and ws._defer_slab is None:
                            if i > 0:
                                slab.g_a_all[i - 1][s_idx].copy_(ws.g_a[i - 1])
                            else:
                                slab.g_in_ln_all[s_idx].copy_(ws.g_in_ln)
                        if i > 0:
                            torch.mm(dg_z_dst, w16[ge["w"]], out=ws.dg_a[i - 1])
                            dg_cur = ws.dg_a[i - 1]
                        else:
                            torch.mm(dg_z_dst, w16[ge["w"]], out=ws.dg_in_ln)
                else:
                    torch.mm(dz_pre_dst, w16[self._i_ge_out_w], out=ws.dg_in_ln)

                # When d_obs_out is None (e.g. step k=0), skip computing/storing dg_x_in!
                dg_x_dst = ws.dg_x_in if d_obs_out is not None else None
                if self.emb_is_rms:
                    unit_rms_bwd(
                        ws.dg_in_ln,
                        ws.g_x_in,
                        w32[self._i_ge_in_w],
                        ws.g_in_r,
                        dg_x_dst,
                        g32[self._i_ge_in_w] if g32 is not None else None,
                        partial_dw=(slab.partial_dw[self._i_ge_in_w] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_ge_in_w] if (use_defer and slab is not None) else 0),
                    )
                else:
                    unit_ln_bwd(
                        ws.dg_in_ln,
                        ws.g_x_in,
                        w32[self._i_ge_in_w],
                        w32[self._i_ge_in_b],
                        ws.g_in_m,
                        ws.g_in_r,
                        dg_x_dst,
                        g32[self._i_ge_in_w] if g32 is not None else None,
                        g32[self._i_ge_in_b] if g32 is not None else None,
                        act_silu=False,
                        partial_dw=(slab.partial_dw[self._i_ge_in_w] if (use_defer and slab is not None) else None),
                        partial_db=(slab.partial_db[self._i_ge_in_b] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_ge_in_w] if (use_defer and slab is not None) else 0),
                    )
                if d_obs_out is not None:
                    if self.goal_norm is not None:
                        d_obs_out[:, : self.prop_dim].copy_(ws.gx_cat[:, : self.prop_dim])
                        d_obs_out[:, self.prop_dim :].copy_(ws.dg_x_in)
                        if self.goal_skip_dim > 0:
                            d_obs_out[:, self.prop_dim : self.direct_dim].add_(ws.gx_cat[:, self.prop_dim : self.direct_dim])
                        if self.obs_norm is not None:
                            self.obs_norm.apply_bwd_inplace(
                                d_obs_out[:, : self.prop_dim], ws.prop_norm_buf, grad_scale=inv_g_scale
                            )
                        elif inv_g_scale != 1.0:
                            d_obs_out[:, : self.prop_dim].mul_(inv_g_scale)
                        self.goal_norm.apply_bwd_inplace(
                            d_obs_out[:, self.prop_dim :], ws.g_x_in, grad_scale=inv_g_scale
                        )
                    else:
                        # Single fused kernel: combine proprio + goal grads, apply obs_norm bwd + inv_g_scale!
                        fused_obs_norm_combine_bwd(
                            ws.gx_cat,
                            ws.dg_x_in,
                            ws.x_in,
                            ws.g_x_in,
                            self.obs_norm,
                            d_obs_out,
                            prop_dim=self.prop_dim,
                            direct_dim=self.direct_dim,
                            goal_dim=self.goal_dim,
                            trunk_in_dim=self.trunk_in_dim,
                            grad_scale=inv_g_scale,
                        )
            else:
                gx_dst = d_obs_out
                gx_s = inv_g_scale if (d_obs_out is not None and self.obs_norm is None) else 1.0
                if self.emb_is_rms:
                    unit_rms_bwd(
                        ws.gx_ln_pad,
                        ws.x_in,
                        w32[self._i_emb_ln_w],
                        ws.emb_r,
                        gx_dst,
                        g32[self._i_emb_ln_w] if g32 is not None else None,
                        partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
                        gx_scale=gx_s,
                    )
                else:
                    unit_ln_bwd(
                        ws.gx_ln_pad,
                        ws.x_in,
                        w32[self._i_emb_ln_w],
                        w32[self._i_emb_ln_b],
                        ws.emb_m,
                        ws.emb_r,
                        gx_dst,
                        g32[self._i_emb_ln_w] if g32 is not None else None,
                        g32[self._i_emb_ln_b] if g32 is not None else None,
                        act_silu=False,
                        partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                        partial_db=(slab.partial_db[self._i_emb_ln_b] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
                        gx_scale=gx_s,
                    )
                if d_obs_out is not None and self.obs_norm is not None:
                    self.obs_norm.apply_bwd_inplace(d_obs_out, ws.x_in, grad_scale=inv_g_scale)

    @torch.no_grad()
    def _finalize_batched_dw_sym(
        self,
        h: int,
        sl: _ActorDeferredSlab,
        g32: list[torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> None:
        """Exact Sym-Eigenspace batched H-step dW GEMMs (2.00x fewer FLOPs!) + hoisted 1-shot GoalEnc bwd!"""
        m = h * sl.batch
        w32 = self.pack.param_views_fp32
        tb = self._trunk_basis
        assert tb is not None

        # 1. Policy head dW (primal [M, 64]^T @ [M, 256])
        torch.mm(
            sl.dmsraw_pad_all[:h].view(m, 2 * self.a_dim_pad).t(),
            sl.h_post_all[:h].view(m, self.out_h_dim),
            out=self._dw_head_pad_bf16,
        )
        g32[self._i_mean_w].add_(self._dw_head_pad_bf16[: self.a_dim])
        if not deterministic:
            g32[self._i_std_w].add_(
                self._dw_head_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim]
            )

        # 2. Saturated M=H*B Sym-Eigenspace Trunk dW GEMMs (2mm -> add_sym_dw_swap / add_sym_dw_gen!)
        if self.is_pyramid:
            assert self.hidden_dims is not None
            for k, pi in enumerate(self._pyr_idx):
                gp = sl.gp_z_pm_all[k + 1][:, :h].view(2, m, self.hidden_dims[k + 1] // 2)
                pa = sl.p_a_pm_all[k][:, :h].view(2, m, self.hidden_dims[k] // 2)
                dw_pm = self._dw_pyr_w_pm[k]
                torch.mm(gp[0].t(), pa[0], out=dw_pm[0])
                torch.mm(gp[1].t(), pa[1], out=dw_pm[1])
                add_sym_dw_swap(dw_pm, g32[pi["w"]])
            gh_emb = sl.gp_z_pm_all[0][:, :h].view(2, m, self.hidden_dims[0] // 2)
        else:
            for k, bi in enumerate(self._blk_idx):
                gz2 = sl.gz2_pm_all[k][:, :h].view(2, m, self.h_dim // 2)
                a1 = sl.a1_pm_all[k][:, :h].view(2, m, 2 * self.h_dim)
                dw2 = self._dw_blk_w2_pm[k]
                torch.mm(gz2[0].t(), a1[0], out=dw2[0])
                torch.mm(gz2[1].t(), a1[1], out=dw2[1])
                add_sym_dw_swap(dw2, g32[bi["w2"]])

                gz1 = sl.gz1_pm_all[k][:, :h].view(2, m, 2 * self.h_dim)
                hin = sl.h_in_pm_all[k][:, :h].view(2, m, self.h_dim // 2)
                dw1 = self._dw_blk_w1_pm[k]
                torch.mm(gz1[0].t(), hin[0], out=dw1[0])
                torch.mm(gz1[1].t(), hin[1], out=dw1[1])
                add_sym_dw_swap(dw1, g32[bi["w1"]])
            gh_emb = sl.gh_emb_pm_all[:, :h].view(2, m, self.h_dim // 2)

        torch.mm(gh_emb[0].t(), sl.x_p_all[:h].view(m, tb.d_plus_pad), out=self._dw_emb_wp)
        torch.mm(gh_emb[1].t(), sl.x_m_all[:h].view(m, tb.d_minus_pad), out=self._dw_emb_wm)
        add_sym_dw_gen(self._dw_emb_wp, self._dw_emb_wm, tb, g32[self._i_emb_w])

        # 3. GoalBottleneckEncoder: V2.2 ONE-SHOT hoisted batched bwd at M=H*B (skips dg_x_in!)
        if self.has_goal_enc:
            gb = self._goal_basis
            assert gb is not None
            z_half = self.goal_enc_dim // 2
            n_ge = len(self._ge_idx)
            if self.hoist_goal_bwd:
                dz_pm = sl.dz_pre_pm_all[:, :h].view(2, m, z_half)
                goal_tanh_bwd_sym_batched(
                    sl.gz_post_all[:h].view(m, self.goal_enc_dim),
                    sl.z_fp32_all[:h].view(m, self.goal_enc_dim),
                    dz_pm,
                    g32[self._i_ge_out_b],
                )
                if n_ge > 0:
                    h_ge_last = sl.g_a_pm_all[-1][:, :h].view(2, m, self.goal_enc_hidden[-1] // 2)
                    torch.mm(dz_pm[0].t(), h_ge_last[0], out=self._dw_ge_out_w_pm[0])
                    torch.mm(dz_pm[1].t(), h_ge_last[1], out=self._dw_ge_out_w_pm[1])
                    add_sym_dw_swap(self._dw_ge_out_w_pm, g32[self._i_ge_out_w])

                    dg_cur = sl.dg_a_pm_batched[-1][:, :m]
                    torch.mm(dz_pm[0], self._ge_out_w_pm[0], out=dg_cur[0])
                    torch.mm(dz_pm[1], self._ge_out_w_pm[1], out=dg_cur[1])
                    for i in range(n_ge - 1, -1, -1):
                        ge = self._ge_idx[i]
                        eh_h = self.goal_enc_hidden[i] // 2
                        dg_z = sl.dg_z_pm_all[i][:, :h].view(2, m, eh_h)
                        unit_ln_bwd_sym(
                            dg_cur,
                            sl.g_z_pm_all[i][:, :h].view(2, m, eh_h),
                            w32[ge["ln_w"]],
                            w32[ge["ln_b"]],
                            sl.g_m_all[i][:h].view(m),
                            sl.g_r_all[i][:h].view(m),
                            dg_z,
                            g32[ge["ln_w"]],
                            g32[ge["ln_b"]],
                            act_silu=True,
                        )
                        if i > 0:
                            h_prev = sl.g_a_pm_all[i - 1][:, :h].view(2, m, self.goal_enc_hidden[i - 1] // 2)
                            dw_g = self._dw_ge_w_pm[i - 1]
                            torch.mm(dg_z[0].t(), h_prev[0], out=dw_g[0])
                            torch.mm(dg_z[1].t(), h_prev[1], out=dw_g[1])
                            add_sym_dw_swap(dw_g, g32[ge["w"]])
                            dg_next = sl.dg_a_pm_batched[i - 1][:, :m]
                            torch.mm(dg_z[0], self._ge_w_pm[i - 1][0], out=dg_next[0])
                            torch.mm(dg_z[1], self._ge_w_pm[i - 1][1], out=dg_next[1])
                            dg_cur = dg_next
                        else:
                            torch.mm(dg_z[0].t(), sl.g_in_p_all[:h].view(m, gb.d_plus_pad), out=self._dw_ge0_wp)
                            torch.mm(dg_z[1].t(), sl.g_in_m_all[:h].view(m, gb.d_minus_pad), out=self._dw_ge0_wm)
                            add_sym_dw_gen(self._dw_ge0_wp, self._dw_ge0_wm, gb, g32[ge["w"]])
                            dg_in_p = sl.dg_in_p_batched[:m]
                            dg_in_m = sl.dg_in_m_batched[:m]
                            torch.mm(dg_z[0], self._ge0_wp, out=dg_in_p)
                            torch.mm(dg_z[1], self._ge0_wm, out=dg_in_m)
                            unit_rms_bwd_sym_gen(
                                dg_in_p,
                                dg_in_m,
                                sl.g_x_in_all[:h].view(m, self.goal_dim),
                                w32[self._i_ge_in_w],
                                sl.g_in_r_all[:h].view(m),
                                gb,
                                None,
                                g32[self._i_ge_in_w],
                            )
                else:
                    torch.mm(dz_pm[0].t(), sl.g_in_p_all[:h].view(m, gb.d_plus_pad), out=self._dw_ge_out_wp)
                    torch.mm(dz_pm[1].t(), sl.g_in_m_all[:h].view(m, gb.d_minus_pad), out=self._dw_ge_out_wm)
                    add_sym_dw_gen(self._dw_ge_out_wp, self._dw_ge_out_wm, gb, g32[self._i_ge_out_w])
                    dg_in_p = sl.dg_in_p_batched[:m]
                    dg_in_m = sl.dg_in_m_batched[:m]
                    torch.mm(dz_pm[0], self._ge_out_wp, out=dg_in_p)
                    torch.mm(dz_pm[1], self._ge_out_wm, out=dg_in_m)
                    unit_rms_bwd_sym_gen(
                        dg_in_p,
                        dg_in_m,
                        sl.g_x_in_all[:h].view(m, self.goal_dim),
                        w32[self._i_ge_in_w],
                        sl.g_in_r_all[:h].view(m),
                        gb,
                        None,
                        g32[self._i_ge_in_w],
                    )
            else:
                dz_pm = sl.dz_pre_pm_all[:, :h].view(2, m, z_half)
                if n_ge > 0:
                    h_ge_last = sl.g_a_pm_all[-1][:, :h].view(2, m, self.goal_enc_hidden[-1] // 2)
                    torch.mm(dz_pm[0].t(), h_ge_last[0], out=self._dw_ge_out_w_pm[0])
                    torch.mm(dz_pm[1].t(), h_ge_last[1], out=self._dw_ge_out_w_pm[1])
                    add_sym_dw_swap(self._dw_ge_out_w_pm, g32[self._i_ge_out_w])
                    for i, ge in enumerate(self._ge_idx):
                        dg_z = sl.dg_z_pm_all[i][:, :h].view(2, m, self.goal_enc_hidden[i] // 2)
                        if i > 0:
                            h_prev = sl.g_a_pm_all[i - 1][:, :h].view(2, m, self.goal_enc_hidden[i - 1] // 2)
                            dw_g = self._dw_ge_w_pm[i - 1]
                            torch.mm(dg_z[0].t(), h_prev[0], out=dw_g[0])
                            torch.mm(dg_z[1].t(), h_prev[1], out=dw_g[1])
                            add_sym_dw_swap(dw_g, g32[ge["w"]])
                        else:
                            torch.mm(dg_z[0].t(), sl.g_in_p_all[:h].view(m, gb.d_plus_pad), out=self._dw_ge0_wp)
                            torch.mm(dg_z[1].t(), sl.g_in_m_all[:h].view(m, gb.d_minus_pad), out=self._dw_ge0_wm)
                            add_sym_dw_gen(self._dw_ge0_wp, self._dw_ge0_wm, gb, g32[ge["w"]])
                else:
                    torch.mm(dz_pm[0].t(), sl.g_in_p_all[:h].view(m, gb.d_plus_pad), out=self._dw_ge_out_wp)
                    torch.mm(dz_pm[1].t(), sl.g_in_m_all[:h].view(m, gb.d_minus_pad), out=self._dw_ge_out_wm)
                    add_sym_dw_gen(self._dw_ge_out_wp, self._dw_ge_out_wm, gb, g32[self._i_ge_out_w])

        # 4. Zero-atomic partial reductions for biases and LN/RMS params!
        reduce_partial_dw_db(
            sl.pdmb,
            None if deterministic else sl.pdsb,
            g32[self._i_mean_b],
            None if deterministic else g32[self._i_std_b],
            e_num=1,
            g_per_e=sl.g_head,
        )
        reduce_partial_dw_db_sym(
            sl.partial_dw[self._i_post_w], None, g32[self._i_post_w], None,
            e_num=1, g_per_e=sl.partial_grid[self._i_post_w],
        )
        reduce_partial_dw_db(
            sl.partial_dw[self._i_emb_ln_w],
            None,
            g32[self._i_emb_ln_w],
            None,
            e_num=1,
            g_per_e=sl.partial_grid[self._i_emb_ln_w],
        )
        if self.is_pyramid:
            reduce_partial_dw_db_sym(
                sl.partial_dw[self._i_emb_act_ln_w],
                sl.partial_db[self._i_emb_act_ln_b],
                g32[self._i_emb_act_ln_w],
                g32[self._i_emb_act_ln_b],
                e_num=1,
                g_per_e=sl.partial_grid[self._i_emb_act_ln_w],
            )
            for pi in self._pyr_idx:
                reduce_partial_dw_db_sym(
                    sl.partial_dw[pi["ln_w"]],
                    sl.partial_db[pi["ln_b"]],
                    g32[pi["ln_w"]],
                    g32[pi["ln_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[pi["ln_w"]],
                )
        else:
            for bi in self._blk_idx:
                reduce_partial_dw_db_sym(
                    sl.partial_dw[bi["ln2_w"]],
                    sl.partial_db[bi["ln2_b"]],
                    g32[bi["ln2_w"]],
                    g32[bi["ln2_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[bi["ln2_w"]],
                )
                reduce_partial_dw_db_sym(
                    sl.partial_dw[bi["ln1_w"]],
                    sl.partial_db[bi["ln1_b"]],
                    g32[bi["ln1_w"]],
                    g32[bi["ln1_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[bi["ln1_w"]],
                )
        if self.has_goal_enc and (not self.hoist_goal_bwd):
            reduce_partial_dw_db(
                sl.partial_dw[self._i_ge_in_w],
                None,
                g32[self._i_ge_in_w],
                None,
                e_num=1,
                g_per_e=sl.partial_grid[self._i_ge_in_w],
            )
            for ge in self._ge_idx:
                reduce_partial_dw_db_sym(
                    sl.partial_dw[ge["ln_w"]],
                    sl.partial_db[ge["ln_b"]],
                    g32[ge["ln_w"]],
                    g32[ge["ln_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[ge["ln_w"]],
                )

    @torch.no_grad()
    def finalize_batched_dw(
        self,
        horizon: int | None = None,
        *,
        slab: _ActorDeferredSlab | None = None,
        grad_views: list[torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> None:
        """Compute ALL H-step linear dW in ONE saturated [H*B, out]^T @ [H*B, in] GEMM per layer
        plus zero-atomic partial reductions for ALL LN/RMS/bias parameters!"""
        sl = slab if slab is not None else self._active_defer_slab
        assert sl is not None, "finalize_batched_dw called without active deferred slab"
        h = int(horizon) if horizon is not None else sl.horizon
        g32 = grad_views if grad_views is not None else self.pack.grad_views_fp32
        if self.use_sym_fast_gemm and sl.use_sym_fast:
            self._finalize_batched_dw_sym(h, sl, g32, deterministic=deterministic)
            return
        m = h * sl.batch

        # 1. Saturated M=H*B linear dW GEMMs back-to-back (zero interleaved add_ bubbles!)
        torch.mm(
            sl.dmsraw_pad_all[:h].view(m, 2 * self.a_dim_pad).t(),
            sl.h_post_all[:h].view(m, self.out_h_dim),
            out=self._dw_head_pad_bf16,
        )
        if self.is_pyramid:
            assert self.hidden_dims is not None
            for k, pi in enumerate(self._pyr_idx):
                torch.mm(
                    sl.gp_z_all[k + 1][:h].view(m, self.hidden_dims[k + 1]).t(),
                    sl.p_a_all[k][:h].view(m, self.hidden_dims[k]),
                    out=self._dw_bf16[pi["w"]],
                )
            torch.mm(
                sl.gp_z_all[0][:h].view(m, self.hidden_dims[0]).t(),
                sl.x_ln_pad_all[:h].view(m, self.trunk_in_dim_pad),
                out=self._dw_emb_pad_bf16,
            )
        else:
            for k, bi in enumerate(self._blk_idx):
                torch.mm(
                    sl.gz2_all[k][:h].view(m, self.h_dim).t(),
                    sl.a1_all[k][:h].view(m, 4 * self.h_dim),
                    out=self._dw_bf16[bi["w2"]],
                )
                torch.mm(
                    sl.gz1_all[k][:h].view(m, 4 * self.h_dim).t(),
                    sl.h_in_all[k][:h].view(m, self.h_dim),
                    out=self._dw_bf16[bi["w1"]],
                )
            torch.mm(
                sl.gh_emb_all[:h].view(m, self.h_dim).t(),
                sl.x_ln_pad_all[:h].view(m, self.trunk_in_dim_pad),
                out=self._dw_emb_pad_bf16,
            )
        if self.has_goal_enc:
            n_ge = len(self._ge_idx)
            h_ge_last = sl.g_a_all[-1][:h] if n_ge > 0 else sl.g_in_ln_all[:h]
            torch.mm(
                sl.dz_pre_all[:h].view(m, self.goal_enc_dim).t(),
                h_ge_last.view(m, int(h_ge_last.shape[-1])),
                out=self._dw_bf16[self._i_ge_out_w],
            )
            for i, ge in enumerate(self._ge_idx):
                h_prev = sl.g_a_all[i - 1][:h] if i > 0 else sl.g_in_ln_all[:h]
                torch.mm(
                    sl.dg_z_all[i][:h].view(m, self.goal_enc_hidden[i]).t(),
                    h_prev.view(m, int(h_prev.shape[-1])),
                    out=self._dw_bf16[ge["w"]],
                )

        # Accumulate BF16 dW tiles into FP32 pack grad buffer
        g32[self._i_mean_w].add_(self._dw_head_pad_bf16[: self.a_dim])
        if not deterministic:
            g32[self._i_std_w].add_(
                self._dw_head_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim]
            )
        if self.is_pyramid:
            for pi in self._pyr_idx:
                g32[pi["w"]].add_(self._dw_bf16[pi["w"]])
        else:
            for bi in self._blk_idx:
                g32[bi["w2"]].add_(self._dw_bf16[bi["w2"]])
                g32[bi["w1"]].add_(self._dw_bf16[bi["w1"]])
        g32[self._i_emb_w].add_(self._dw_emb_pad_bf16[:, : self.trunk_in_dim])
        if self.has_goal_enc:
            g32[self._i_ge_out_w].add_(self._dw_bf16[self._i_ge_out_w])
            for ge in self._ge_idx:
                g32[ge["w"]].add_(self._dw_bf16[ge["w"]])

        # 2. Zero-atomic partial reductions for ALL policy head biases, goal tanh bias, and LN/RMS params!
        reduce_partial_dw_db(
            sl.pdmb,
            None if deterministic else sl.pdsb,
            g32[self._i_mean_b],
            None if deterministic else g32[self._i_std_b],
            e_num=1,
            g_per_e=sl.g_head,
        )
        reduce_partial_dw_db(
            sl.partial_dw[self._i_post_w], None, g32[self._i_post_w], None,
            e_num=1, g_per_e=sl.partial_grid[self._i_post_w],
        )
        reduce_partial_dw_db(
            sl.partial_dw[self._i_emb_ln_w],
            sl.partial_db.get(self._i_emb_ln_b),
            g32[self._i_emb_ln_w],
            g32[self._i_emb_ln_b] if self._i_emb_ln_b >= 0 else None,
            e_num=1,
            g_per_e=sl.partial_grid[self._i_emb_ln_w],
        )
        if self.is_pyramid:
            reduce_partial_dw_db(
                sl.partial_dw[self._i_emb_act_ln_w],
                sl.partial_db[self._i_emb_act_ln_b],
                g32[self._i_emb_act_ln_w],
                g32[self._i_emb_act_ln_b],
                e_num=1,
                g_per_e=sl.partial_grid[self._i_emb_act_ln_w],
            )
            for pi in self._pyr_idx:
                reduce_partial_dw_db(
                    sl.partial_dw[pi["ln_w"]],
                    sl.partial_db[pi["ln_b"]],
                    g32[pi["ln_w"]],
                    g32[pi["ln_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[pi["ln_w"]],
                )
        else:
            for bi in self._blk_idx:
                reduce_partial_dw_db(
                    sl.partial_dw[bi["ln2_w"]],
                    sl.partial_db[bi["ln2_b"]],
                    g32[bi["ln2_w"]],
                    g32[bi["ln2_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[bi["ln2_w"]],
                )
                reduce_partial_dw_db(
                    sl.partial_dw[bi["ln1_w"]],
                    sl.partial_db[bi["ln1_b"]],
                    g32[bi["ln1_w"]],
                    g32[bi["ln1_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[bi["ln1_w"]],
                )
        if self.has_goal_enc:
            reduce_partial_dw_db(
                sl.pdzb, None, g32[self._i_ge_out_b], None, e_num=1, g_per_e=sl.g_head
            )
            reduce_partial_dw_db(
                sl.partial_dw[self._i_ge_in_w],
                sl.partial_db.get(self._i_ge_in_b),
                g32[self._i_ge_in_w],
                g32[self._i_ge_in_b] if self._i_ge_in_b >= 0 else None,
                e_num=1,
                g_per_e=sl.partial_grid[self._i_ge_in_w],
            )
            for ge in self._ge_idx:
                reduce_partial_dw_db(
                    sl.partial_dw[ge["ln_w"]],
                    sl.partial_db[ge["ln_b"]],
                    g32[ge["ln_w"]],
                    g32[ge["ln_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[ge["ln_w"]],
                )


FastGoalBottleneckActor = FastActor


# ============================================================================
# FastDoubleCritic (FlatGSACPack-backed, BF16 Tensor Core, Exact Dual-Number Sobolev!)
# ============================================================================


class _CriticWorkspace:
    def __init__(
        self,
        e_num: int,
        batch: int,
        cobs_dim: int,
        a_dim: int,
        h_dim: int,
        num_bins: int,
        n_blocks: int,
        dev: torch.device,
        *,
        alloc_dual: bool = False,
        sym_cobs_basis: SymEigenBasis | None = None,
    ):
        self.e_num = e_num
        self.batch = batch
        in_dim = cobs_dim + a_dim
        in_dim_pad = ((in_dim + 7) // 8) * 8
        self.in_dim = in_dim
        self.in_dim_pad = in_dim_pad
        self.cobs_dim = cobs_dim
        self.a_dim = a_dim
        self.use_sym_fast = sym_cobs_basis is not None

        self.cobs_norm = torch.empty((batch, cobs_dim), dtype=torch.bfloat16, device=dev)
        self.x_in = torch.empty((e_num, batch, in_dim), dtype=torch.bfloat16, device=dev) if a_dim > 0 else self.cobs_norm
        self.x_ln_pad = torch.empty((e_num, batch, in_dim_pad), dtype=torch.bfloat16, device=dev)
        self.x_ln = self.x_ln_pad[:, :, :in_dim]
        self.emb_m = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.emb_r = torch.empty((e_num, batch), dtype=torch.float32, device=dev)

        self.h_in = [torch.empty((e_num, batch, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks + 1)]
        self.z1 = [torch.empty((e_num, batch, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.a1 = [torch.empty((e_num, batch, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.m1 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.r1 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.z2 = [torch.empty((e_num, batch, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.m2 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.r2 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]

        self.h_post = torch.empty((e_num, batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.post_r = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.logits = torch.empty((e_num, batch, num_bins), dtype=torch.bfloat16, device=dev)

        # Backward / TD scratch
        self.dlogits = torch.empty((e_num, batch, num_bins), dtype=torch.bfloat16, device=dev)
        self.gh = torch.empty((e_num, batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.gh_tmp = torch.empty((e_num, batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.gz2 = torch.empty((e_num, batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.ga1 = torch.empty((e_num, batch, 4 * h_dim), dtype=torch.bfloat16, device=dev)
        self.gz1 = torch.empty((e_num, batch, 4 * h_dim), dtype=torch.bfloat16, device=dev)
        self.gx_ln_pad = torch.empty((e_num, batch, in_dim_pad), dtype=torch.bfloat16, device=dev)
        self.gx_ln = self.gx_ln_pad[:, :, :in_dim]
        self.gx_in = torch.empty((e_num, batch, in_dim), dtype=torch.float32, device=dev)
        self.v_out = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.dval = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.targ_probs = torch.empty((batch, num_bins), dtype=torch.float32, device=dev)

        # Pre-allocated BF16 dW scratch (eliminates temp allocations & .float() casts!)
        self.dw_emb_pad_bf16 = torch.empty((e_num, h_dim, in_dim_pad), dtype=torch.bfloat16, device=dev)
        self.dw_w1_bf16 = torch.empty((e_num, 4 * h_dim, h_dim), dtype=torch.bfloat16, device=dev)
        self.dw_w2_bf16 = torch.empty((e_num, h_dim, 4 * h_dim), dtype=torch.bfloat16, device=dev)
        self.dw_logit_bf16 = torch.empty((e_num, num_bins, h_dim), dtype=torch.bfloat16, device=dev)

        # KDA v2 Exact Sym-Eigenspace zero-extra-VRAM views + eigenspace input buffers
        if sym_cobs_basis is not None:
            mh = h_dim // 2
            self.h_in_pm = [t.view(e_num, 2, batch, mh) for t in self.h_in]
            self.z1_pm = [t.view(e_num, 2, batch, 2 * h_dim) for t in self.z1]
            self.a1_pm = [t.view(e_num, 2, batch, 2 * h_dim) for t in self.a1]
            self.z2_pm = [t.view(e_num, 2, batch, mh) for t in self.z2]
            self.gh_pm = self.gh.view(e_num, 2, batch, mh)
            self.gh_tmp_pm = self.gh_tmp.view(e_num, 2, batch, mh)
            self.gz2_pm = self.gz2.view(e_num, 2, batch, mh)
            self.ga1_pm = self.ga1.view(e_num, 2, batch, 2 * h_dim)
            self.gz1_pm = self.gz1.view(e_num, 2, batch, 2 * h_dim)
            self.xp = torch.empty((e_num, batch, sym_cobs_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
            self.xm = torch.empty((e_num, batch, sym_cobs_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
            self.gxp = torch.empty((e_num, batch, sym_cobs_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
            self.gxm = torch.empty((e_num, batch, sym_cobs_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
            self.dw_emb_p = torch.empty((e_num, mh, sym_cobs_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
            self.dw_emb_m = torch.empty((e_num, mh, sym_cobs_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
            self.dw_w1_pm = torch.empty((e_num, 2, 2 * h_dim, mh), dtype=torch.bfloat16, device=dev)
            self.dw_w2_pm = torch.empty((e_num, 2, mh, 2 * h_dim), dtype=torch.bfloat16, device=dev)
            # Zero-extra-VRAM contiguous views inside unused h_post / dw_logit_bf16 for Sym-Hadamard categorical heads!
            half_hp = e_num * batch * mh
            hp_flat = self.h_post.view(-1)
            self.h_post_p = hp_flat[:half_hp].view(e_num, batch, mh)
            self.gh_post_p = hp_flat[half_hp : 2 * half_hp].view(e_num, batch, mh)
            self.dw_logit_half = self.dw_logit_bf16.view(-1)[: e_num * num_bins * mh].view(e_num, num_bins, mh)
            # Rowwise FP8 pure-inference scratch for large-batch v_mid (B >= 8192) on Blackwell sm>=10
            self.has_fp8_infer = (
                dev.type == "cuda"
                and torch.cuda.get_device_capability(dev)[0] >= 10
                and batch >= 8192
            )
            if self.has_fp8_infer:
                self.xp_fp8 = torch.empty((e_num, batch, sym_cobs_basis.d_plus_pad), dtype=torch.float8_e4m3fn, device=dev)
                self.xm_fp8 = torch.empty((e_num, batch, sym_cobs_basis.d_minus_pad), dtype=torch.float8_e4m3fn, device=dev)
                self.sp = torch.empty((e_num, batch, 1), dtype=torch.float32, device=dev)
                self.sm = torch.empty((e_num, batch, 1), dtype=torch.float32, device=dev)
                self.h_pm_fp8 = torch.empty((e_num, 2, batch, mh), dtype=torch.float8_e4m3fn, device=dev)
                self.sh_pm = torch.empty((e_num, 2, batch, 1), dtype=torch.float32, device=dev)
                self.a1_pm_fp8 = torch.empty((e_num, 2, batch, 2 * h_dim), dtype=torch.float8_e4m3fn, device=dev)
                self.sa1_pm = torch.empty((e_num, 2, batch, 1), dtype=torch.float32, device=dev)

        # Dual-number stacked [E, 2*B, D] buffers for single-bmm Sobolev 2nd-order backprop!
        self.has_dual = alloc_dual
        if alloc_dual:
            b2 = 2 * batch
            self.dx_in = torch.empty((e_num, b2, in_dim), dtype=torch.bfloat16, device=dev)
            self.dx_ln = torch.empty((e_num, b2, in_dim), dtype=torch.bfloat16, device=dev)
            self.dh_in = [torch.empty((e_num, b2, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks + 1)]
            self.dz1 = [torch.empty((e_num, b2, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
            self.da1 = [torch.empty((e_num, b2, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
            self.dz2 = [torch.empty((e_num, b2, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
            self.dh_post = torch.empty((e_num, b2, h_dim), dtype=torch.bfloat16, device=dev)
            self.d_logits = torch.empty((e_num, b2, num_bins), dtype=torch.bfloat16, device=dev)
            # Dual reverse scratch [E, 2*B, D]
            self.dg_logits = torch.empty((e_num, b2, num_bins), dtype=torch.bfloat16, device=dev)
            self.dg_h = torch.empty((e_num, b2, h_dim), dtype=torch.bfloat16, device=dev)
            self.dg_h_tmp = torch.empty((e_num, b2, h_dim), dtype=torch.bfloat16, device=dev)
            self.dg_z2 = torch.empty((e_num, b2, h_dim), dtype=torch.bfloat16, device=dev)
            self.dg_a1 = torch.empty((e_num, b2, 4 * h_dim), dtype=torch.bfloat16, device=dev)
            self.dg_z1 = torch.empty((e_num, b2, 4 * h_dim), dtype=torch.bfloat16, device=dev)
            self.dg_xln = torch.empty((e_num, b2, in_dim), dtype=torch.bfloat16, device=dev)
            self.dg_xin = torch.empty((e_num, b2, in_dim), dtype=torch.bfloat16, device=dev)


class FastDoubleCritic:
    """Hardware-roofline BF16 Tensor-Core Double Critic (C51, HL-Gauss, or Fast Scalar Huber/MSE)."""

    def __init__(
        self,
        critic: FlashSACDoubleCritic,
        target_critic: FlashSACDoubleCritic,
        *,
        lr_init: float = 3e-4,
        lr_peak: float = 3e-4,
        lr_end: float = 2e-5,
        warmup_steps: int = 0,
        decay_steps: int = 200000,
        max_norm: float = 10.0,
        tau: float = 0.05,
        cobs_dim: int,
        action_dim: int,
        critic_dist: str = "c51",
        hlg_sigma_ratio: float = 0.75,
        scalar_huber_delta: float = 1.0,
        opt_type: str = "adam",
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        obs_norm: FastRunningNorm | None = None,
        sym_cobs_map: SymMap | None = None,
        use_sym_fast_gemm: bool = False,
    ):
        assert critic.norm_type == "ln" and critic.act == "silu"
        assert critic.emb_norm_type in ("ln", "rms"), f"Unsupported emb_norm_type={critic.emb_norm_type}"
        self.critic_dist = str(critic_dist)
        self.is_scalar = (critic.critic_type == "scalar") or (
            self.critic_dist in ("scalar", "scalar_huber", "scalar_mse")
        )
        if self.is_scalar:
            assert isinstance(critic.predictor, EnsembleScalarValue) and isinstance(
                target_critic.predictor, EnsembleScalarValue
            ), "Scalar FastDoubleCritic requires critic_type='scalar' (EnsembleScalarValue)"
        else:
            assert critic.critic_type == "c51" and isinstance(critic.predictor, EnsembleCategoricalValue)
        self.module = critic
        self.target_module = target_critic
        self.device = next(critic.parameters()).device
        self.e_num = int(critic.num_qs)
        self.cobs_dim = int(cobs_dim)
        self.a_dim = int(action_dim)
        self.in_dim = self.cobs_dim + self.a_dim
        self.in_dim_pad = ((self.in_dim + 7) // 8) * 8
        self.h_dim = int(critic.hidden_dim)
        self.n_blocks = len(critic.encoder)
        self.emb_is_rms = (critic.emb_norm_type == "rms")
        self.hlg_sigma_ratio = float(hlg_sigma_ratio)
        self.scalar_huber_delta = float(scalar_huber_delta)
        self.scalar_use_huber = (self.critic_dist != "scalar_mse") and (self.scalar_huber_delta > 0.0)
        self.obs_norm = obs_norm
        self.use_sym_fast_gemm = bool(
            use_sym_fast_gemm
            and (sym_cobs_map is not None)
            and (self.a_dim == 0)
            and self.emb_is_rms
        )
        self._cobs_basis: SymEigenBasis | None = (
            SymEigenBasis(sym_cobs_map, self.device, pad_align=32)
            if (self.use_sym_fast_gemm and sym_cobs_map is not None)
            else None
        )
        self._block_h = max(64, int(triton.next_power_of_2(self.h_dim)))
        self._warps_h = 4 if self._block_h <= 1024 else 8
        if self.is_scalar:
            self.support: torch.Tensor | None = None
            self.num_bins = 1
            self.v_min = -float("inf")
            self.v_max = float("inf")
        else:
            assert isinstance(critic.predictor, EnsembleCategoricalValue)
            self.support = critic.predictor.support.float().contiguous()
            self.num_bins = int(self.support.numel())
            self.v_min = float(critic.predictor.min_v) if hasattr(critic.predictor, "min_v") else float(self.support[0].item())
            self.v_max = float(critic.predictor.max_v) if hasattr(critic.predictor, "max_v") else float(self.support[-1].item())

        params: list[torch.nn.Parameter] = []
        tparams: list[torch.nn.Parameter] = []

        def _reg(ms: torch.nn.Parameter, mt: torch.nn.Parameter) -> int:
            idx = len(params)
            params.append(ms)
            tparams.append(mt)
            return idx

        self._i_emb_ln_w = _reg(critic.embedder.norm.weight, target_critic.embedder.norm.weight)
        self._i_emb_ln_b = (
            -1
            if self.emb_is_rms
            else _reg(critic.embedder.norm.bias, target_critic.embedder.norm.bias)
        )
        self._i_emb_w = _reg(critic.embedder.w.weight, target_critic.embedder.w.weight)
        self._blk_idx: list[dict[str, int]] = []
        muon_indices: list[int] = []
        for k in range(self.n_blocks):
            b = critic.encoder[k]
            bt = target_critic.encoder[k]
            i_w1 = _reg(b.w1.weight, bt.w1.weight)
            i_ln1_w = _reg(b.norm1.weight, bt.norm1.weight)
            i_ln1_b = _reg(b.norm1.bias, bt.norm1.bias)
            i_w2 = _reg(b.w2.weight, bt.w2.weight)
            i_ln2_w = _reg(b.norm2.weight, bt.norm2.weight)
            i_ln2_b = _reg(b.norm2.bias, bt.norm2.bias)
            muon_indices.extend([i_w1, i_w2])
            self._blk_idx.append(
                {
                    "w1": i_w1,
                    "ln1_w": i_ln1_w,
                    "ln1_b": i_ln1_b,
                    "w2": i_w2,
                    "ln2_w": i_ln2_w,
                    "ln2_b": i_ln2_b,
                }
            )
        self._i_post_w = _reg(critic.post_norm.weight, target_critic.post_norm.weight)
        if self.is_scalar:
            assert isinstance(critic.predictor, EnsembleScalarValue) and isinstance(
                target_critic.predictor, EnsembleScalarValue
            )
            self._i_logit_w = _reg(critic.predictor.value_w.weight, target_critic.predictor.value_w.weight)
            self._i_logit_b = _reg(critic.predictor.value_bias, target_critic.predictor.value_bias)
        else:
            assert isinstance(critic.predictor, EnsembleCategoricalValue) and isinstance(
                target_critic.predictor, EnsembleCategoricalValue
            )
            self._i_logit_w = _reg(critic.predictor.logit_w.weight, target_critic.predictor.logit_w.weight)
            self._i_logit_b = _reg(critic.predictor.logit_bias, target_critic.predictor.logit_bias)

        self.sym_proj: FlatSymProjector | None = None
        self.pack = FlatGSACPack(
            params,
            target_params=tparams,
            renorm_fn=None,
            lr_init=lr_init,
            lr_peak=lr_peak,
            lr_end=lr_end,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            max_norm=max_norm,
            tau=tau,
            opt_type=opt_type,
            muon_indices=muon_indices,
            muon_lr_mult=muon_lr_mult,
            muon_steps=muon_steps,
            muon_sym_block=(sym_cobs_map is not None),
            sym_proj=None,
        )
        if sym_cobs_map is not None:
            specs = build_critic_sym_specs(
                sym_cobs_map,
                self.h_dim,
                self.n_blocks,
                self.num_bins,
                emb_is_rms=self.emb_is_rms,
                has_action=(self.a_dim > 0),
            )
            self.sym_proj = FlatSymProjector(self.pack.total, self.pack.offsets, specs, self.device)
            self.pack.sym_proj = self.sym_proj
            self.sym_proj.project_init(self.pack.w_fp32)
        self.renorm = RowRenormalizer(critic)
        self.pack.renorm_fn = self.renorm
        if sym_cobs_map is not None:
            self.renorm()
            self.pack.tgt_fp32.copy_(self.pack.w_fp32)
            self.pack.sync_bf16_shadows()

        # 8-aligned padded BF16 shadows for first SimBa embedder weight (e.g. 922 -> 928)
        # Keeps pack.param_views_* & state_dict() strictly exact [E, H, 922] while killing align2 GEMM!
        self._has_in_pad = self.in_dim_pad != self.in_dim
        if self._has_in_pad:
            self._emb_w_pad_bf16 = torch.zeros(
                (self.e_num, self.h_dim, self.in_dim_pad), dtype=torch.bfloat16, device=self.device
            )
            self._tgt_emb_w_pad_bf16 = torch.zeros_like(self._emb_w_pad_bf16)
            self._tgt_snap_emb_w_pad_bf16 = torch.zeros_like(self._emb_w_pad_bf16)
        else:
            self._emb_w_pad_bf16 = self.pack.param_views_bf16[self._i_emb_w]
            self._tgt_emb_w_pad_bf16 = self.pack.tgt_views_bf16[self._i_emb_w]
            self._tgt_snap_emb_w_pad_bf16 = self._tgt_emb_w_pad_bf16

        # KDA v2 Exact Involution Eigenspace (Sym-Hadamard) 2x-reduced Critic weight shadows
        if self.use_sym_fast_gemm:
            cb = self._cobs_basis
            assert cb is not None
            mh = self.h_dim // 2
            self._emb_wp = torch.zeros((self.e_num, mh, cb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
            self._emb_wm = torch.zeros((self.e_num, mh, cb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
            self._tgt_emb_wp = torch.zeros_like(self._emb_wp)
            self._tgt_emb_wm = torch.zeros_like(self._emb_wm)
            self._tgt_snap_emb_wp = torch.zeros_like(self._emb_wp)
            self._tgt_snap_emb_wm = torch.zeros_like(self._emb_wm)
            self._w1_pm = [
                torch.empty((self.e_num, 2, 2 * self.h_dim, mh), dtype=torch.bfloat16, device=self.device)
                for _ in range(self.n_blocks)
            ]
            self._w2_pm = [
                torch.empty((self.e_num, 2, mh, 2 * self.h_dim), dtype=torch.bfloat16, device=self.device)
                for _ in range(self.n_blocks)
            ]
            self._tgt_w1_pm = [torch.empty_like(t) for t in self._w1_pm]
            self._tgt_w2_pm = [torch.empty_like(t) for t in self._w2_pm]
            self._tgt_snap_w1_pm = [torch.empty_like(t) for t in self._w1_pm]
            self._tgt_snap_w2_pm = [torch.empty_like(t) for t in self._w2_pm]
            if not self.is_scalar:
                self._logit_w_half = torch.empty((self.e_num, self.num_bins, mh), dtype=torch.bfloat16, device=self.device)
                self._tgt_logit_w_half = torch.empty_like(self._logit_w_half)
                self._tgt_snap_logit_w_half = torch.empty_like(self._logit_w_half)
            # Rowwise FP8 target weight shadows for large-batch pure-inference v_mid on Blackwell sm>=10
            self._use_fp8_vmid = (
                self.device.type == "cuda"
                and torch.cuda.get_device_capability(self.device)[0] >= 10
            )
            if self._use_fp8_vmid:
                self._tgt_emb_wp_fp8 = torch.empty_like(self._tgt_emb_wp, dtype=torch.float8_e4m3fn)
                self._tgt_emb_wm_fp8 = torch.empty_like(self._tgt_emb_wm, dtype=torch.float8_e4m3fn)
                self._tgt_emb_sp = torch.empty((self.e_num, 1, mh), dtype=torch.float32, device=self.device)
                self._tgt_emb_sm = torch.empty((self.e_num, 1, mh), dtype=torch.float32, device=self.device)
                self._tgt_w1_pm_fp8 = [torch.empty_like(t, dtype=torch.float8_e4m3fn) for t in self._tgt_w1_pm]
                self._tgt_w1_s_pm = [torch.empty((self.e_num, 2, 1, 2 * self.h_dim), dtype=torch.float32, device=self.device) for _ in range(self.n_blocks)]
                self._tgt_w2_pm_fp8 = [torch.empty_like(t, dtype=torch.float8_e4m3fn) for t in self._tgt_w2_pm]
                self._tgt_w2_s_pm = [torch.empty((self.e_num, 2, 1, mh), dtype=torch.float32, device=self.device) for _ in range(self.n_blocks)]
                self._tgt_snap_emb_wp_fp8 = torch.empty_like(self._tgt_emb_wp_fp8)
                self._tgt_snap_emb_wm_fp8 = torch.empty_like(self._tgt_emb_wm_fp8)
                self._tgt_snap_emb_sp = torch.empty_like(self._tgt_emb_sp)
                self._tgt_snap_emb_sm = torch.empty_like(self._tgt_emb_sm)
                self._tgt_snap_w1_pm_fp8 = [torch.empty_like(t) for t in self._tgt_w1_pm_fp8]
                self._tgt_snap_w1_s_pm = [torch.empty_like(t) for t in self._tgt_w1_s_pm]
                self._tgt_snap_w2_pm_fp8 = [torch.empty_like(t) for t in self._tgt_w2_pm_fp8]
                self._tgt_snap_w2_s_pm = [torch.empty_like(t) for t in self._tgt_w2_s_pm]
        else:
            self._use_fp8_vmid = False

        if self._has_in_pad or self.use_sym_fast_gemm:
            self.pack.register_post_sync_fn(self._sync_emb_w_pad)

        # Target snapshot buffer for race-free stream_phys overlap
        self.tgt_snap_fp32 = self.pack.tgt_fp32.clone()
        self.tgt_snap_bf16 = self.pack.tgt_bf16.clone()
        self._tgt_snap_views_fp32 = [self.tgt_snap_fp32[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._tgt_snap_views_bf16 = [self.tgt_snap_bf16[s:e].view(shp) for s, e, shp in self.pack.offsets]
        if self._has_in_pad:
            self._tgt_snap_emb_w_pad_bf16.copy_(self._tgt_emb_w_pad_bf16)
        else:
            self._tgt_snap_emb_w_pad_bf16 = self._tgt_snap_views_bf16[self._i_emb_w]
        if self.use_sym_fast_gemm:
            self._copy_tgt_sym_to_snap()

        self._ws_cache: dict[tuple[int, int], _CriticWorkspace] = {}
        self._dir_ws_cache: dict[tuple[int, int, int], dict[str, Any]] = {}
        # On Blackwell (sm>=10) ALWAYS use e_num x torch.mm (kills catastrophic wmma_32x32 bmm!);
        # on sm<10 (e.g. sm_89 4090), small B<=2048 benefits slightly from parallel bmm across E=2.
        self._use_small_bmm = (
            self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] < 10
            and self.e_num > 1
        )

    @torch.no_grad()
    def _copy_tgt_sym_to_snap(self) -> None:
        self._tgt_snap_emb_wp.copy_(self._tgt_emb_wp)
        self._tgt_snap_emb_wm.copy_(self._tgt_emb_wm)
        for s, d in zip(self._tgt_w1_pm, self._tgt_snap_w1_pm, strict=True):
            d.copy_(s)
        for s, d in zip(self._tgt_w2_pm, self._tgt_snap_w2_pm, strict=True):
            d.copy_(s)
        if not self.is_scalar:
            self._tgt_snap_logit_w_half.copy_(self._tgt_logit_w_half)
        if self._use_fp8_vmid:
            self._tgt_snap_emb_wp_fp8.copy_(self._tgt_emb_wp_fp8)
            self._tgt_snap_emb_wm_fp8.copy_(self._tgt_emb_wm_fp8)
            self._tgt_snap_emb_sp.copy_(self._tgt_emb_sp)
            self._tgt_snap_emb_sm.copy_(self._tgt_emb_sm)
            for s, d in zip(self._tgt_w1_pm_fp8, self._tgt_snap_w1_pm_fp8, strict=True):
                d.copy_(s)
            for s, d in zip(self._tgt_w1_s_pm, self._tgt_snap_w1_s_pm, strict=True):
                d.copy_(s)
            for s, d in zip(self._tgt_w2_pm_fp8, self._tgt_snap_w2_pm_fp8, strict=True):
                d.copy_(s)
            for s, d in zip(self._tgt_w2_s_pm, self._tgt_snap_w2_s_pm, strict=True):
                d.copy_(s)

    @torch.no_grad()
    def _sync_emb_w_pad(self) -> None:
        w32 = self.pack.param_views_fp32
        t32 = self.pack.tgt_views_fp32
        w16 = self.pack.param_views_bf16
        t16 = self.pack.tgt_views_bf16
        if self._has_in_pad:
            self._emb_w_pad_bf16[:, :, : self.in_dim].copy_(w16[self._i_emb_w])
            self._tgt_emb_w_pad_bf16[:, :, : self.in_dim].copy_(t16[self._i_emb_w])
        if self.use_sym_fast_gemm:
            cb = self._cobs_basis
            assert cb is not None
            pack_sym_weight_gen(w32[self._i_emb_w], cb, self._emb_wp, self._emb_wm)
            pack_sym_weight_gen(t32[self._i_emb_w], cb, self._tgt_emb_wp, self._tgt_emb_wm)
            for k, bi in enumerate(self._blk_idx):
                pack_sym_weight_swap(w32[bi["w1"]], self._w1_pm[k])
                pack_sym_weight_swap(w32[bi["w2"]], self._w2_pm[k])
                pack_sym_weight_swap(t32[bi["w1"]], self._tgt_w1_pm[k])
                pack_sym_weight_swap(t32[bi["w2"]], self._tgt_w2_pm[k])
            if not self.is_scalar:
                pack_sym_weight_even_half(w32[self._i_logit_w], self._logit_w_half)
                pack_sym_weight_even_half(t32[self._i_logit_w], self._tgt_logit_w_half)
            if self._use_fp8_vmid:
                quant_rows_to_fp8(self._tgt_emb_wp, self._tgt_emb_wp_fp8, self._tgt_emb_sp)
                quant_rows_to_fp8(self._tgt_emb_wm, self._tgt_emb_wm_fp8, self._tgt_emb_sm)
                for k in range(self.n_blocks):
                    quant_rows_to_fp8(self._tgt_w1_pm[k], self._tgt_w1_pm_fp8[k], self._tgt_w1_s_pm[k])
                    quant_rows_to_fp8(self._tgt_w2_pm[k], self._tgt_w2_pm_fp8[k], self._tgt_w2_s_pm[k])

    def get_dir_sob_workspace(
        self, batch: int, *, dir_k: int = 2, slot: int = 90
    ) -> dict[str, Any]:
        """Fixed-address 1st-order Directional Sobolev workspace (zero 2nd-order dual buffers!)."""
        b = int(batch)
        k = max(int(dir_k), 1)
        key = (b, k, int(slot))
        dws = self._dir_ws_cache.get(key)
        if dws is None:
            dev = self.device
            b_eff = 2 * k * b
            ws_c = self.get_workspace(b_eff, slot=int(slot), alloc_dual=False)
            dws = {
                "batch": b,
                "dir_k": k,
                "ws_c": ws_c,
                "cobs_rep": torch.empty((b_eff, self.cobs_dim), dtype=torch.bfloat16, device=dev),
                "act_pert": torch.empty((b_eff, self.a_dim), dtype=torch.float32, device=dev),
                "d_vecs": torch.empty((k, b, self.a_dim), dtype=torch.float32, device=dev),
                "dq_targ": torch.empty((k, b), dtype=torch.float32, device=dev),
                "u_rand": torch.empty((max(k - 1, 1), b, self.a_dim), dtype=torch.float32, device=dev),
                "dq_scale": torch.empty((self.e_num, b_eff), dtype=torch.float32, device=dev),
                "w_dir": torch.ones((1, k, 1), dtype=torch.float32, device=dev),
            }
            self._dir_ws_cache[key] = dws
        return dws

    def get_workspace(self, batch: int, slot: int = 0, *, alloc_dual: bool = False) -> _CriticWorkspace:
        key = (int(batch), int(slot))
        ws = self._ws_cache.get(key)
        if ws is None or (alloc_dual and not ws.has_dual):
            ws = _CriticWorkspace(
                self.e_num,
                int(batch),
                self.cobs_dim,
                self.a_dim,
                self.h_dim,
                self.num_bins,
                self.n_blocks,
                self.device,
                alloc_dual=alloc_dual,
                sym_cobs_basis=self._cobs_basis,
            )
            self._ws_cache[key] = ws
        return ws

    @torch.no_grad()
    def snapshot_target_for_sobolev(self) -> None:
        self.tgt_snap_fp32.copy_(self.pack.tgt_fp32)
        self.tgt_snap_bf16.copy_(self.pack.tgt_bf16)
        if self._has_in_pad:
            self._tgt_snap_emb_w_pad_bf16.copy_(self._tgt_emb_w_pad_bf16)
        if self.use_sym_fast_gemm:
            self._copy_tgt_sym_to_snap()

    def _views(self, use_target: bool, use_snapshot: bool) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if use_target and use_snapshot:
            return self._tgt_snap_views_fp32, self._tgt_snap_views_bf16
        if use_target:
            return self.pack.tgt_views_fp32, self.pack.tgt_views_bf16
        return self.pack.param_views_fp32, self.pack.param_views_bf16

    def _emb_w_pad(self, use_target: bool, use_snapshot: bool) -> torch.Tensor:
        if use_target and use_snapshot:
            return self._tgt_snap_emb_w_pad_bf16
        if use_target:
            return self._tgt_emb_w_pad_bf16
        return self._emb_w_pad_bf16

    @torch.no_grad()
    def _pack_input(self, cobs: torch.Tensor, act: torch.Tensor | None, ws: _CriticWorkspace) -> None:
        """Pack (optionally running-normalized) cobs [B, C] (+ optional act [B, A]) into ws.x_in."""
        if self.obs_norm is not None:
            self.obs_norm.apply_fwd(cobs, ws.cobs_norm)
            c16 = ws.cobs_norm
        else:
            c16 = cobs if cobs.dtype == torch.bfloat16 else cobs.to(torch.bfloat16)
        ws.x_in[:, :, : self.cobs_dim].copy_(c16.unsqueeze(0))
        if self.a_dim > 0:
            assert act is not None
            a16 = act if act.dtype == torch.bfloat16 else act.to(torch.bfloat16)
            ws.x_in[:, :, self.cobs_dim :].copy_(a16.unsqueeze(0))

    @torch.no_grad()
    def _forward_trunk_to_post(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        save_for_bwd: bool = True,
        skip_post_rms: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        w32, w16 = self._views(use_target, use_snapshot)
        emb_w_pad = self._emb_w_pad(use_target, use_snapshot)
        if self.a_dim == 0:
            fused_obs_norm_ens_norm_fwd(
                cobs,
                self.obs_norm,
                w32[self._i_emb_ln_w],
                None if self.emb_is_rms else w32[self._i_emb_ln_b],
                ws.x_ln_pad,
                cobs_norm_out=(ws.cobs_norm if save_for_bwd else None),
                mean_out=(None if (self.emb_is_rms or not save_for_bwd) else ws.emb_m),
                rstd_out=(ws.emb_r if save_for_bwd else None),
                is_rms=self.emb_is_rms,
                eps=(1e-6 if self.emb_is_rms else 1e-5),
            )
        else:
            self._pack_input(cobs, act, ws)
            if self.emb_is_rms:
                unit_rms_fwd(ws.x_in, w32[self._i_emb_ln_w], ws.x_ln_pad, ws.emb_r)
            else:
                unit_ln_fwd(ws.x_in, w32[self._i_emb_ln_w], w32[self._i_emb_ln_b], ws.x_ln_pad, ws.emb_m, ws.emb_r, act_silu=False)

        use_bmm = self._use_small_bmm and ws.batch <= 2048
        if use_bmm:
            torch.bmm(ws.x_ln_pad, emb_w_pad.transpose(1, 2), out=ws.h_in[0])
        else:
            for e in range(self.e_num):
                torch.mm(ws.x_ln_pad[e], emb_w_pad[e].t(), out=ws.h_in[0][e])
        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            w1_e = w16[bi["w1"]]
            if use_bmm:
                torch.bmm(ws.h_in[k], w1_e.transpose(1, 2), out=ws.z1[k])
            else:
                for e in range(self.e_num):
                    torch.mm(ws.h_in[k][e], w1_e[e].t(), out=ws.z1[k][e])
            unit_ln_fwd(ws.z1[k], w32[bi["ln1_w"]], w32[bi["ln1_b"]], ws.a1[k], ws.m1[k], ws.r1[k], act_silu=True)
            w2_e = w16[bi["w2"]]
            if use_bmm:
                torch.bmm(ws.a1[k], w2_e.transpose(1, 2), out=ws.z2[k])
            else:
                for e in range(self.e_num):
                    torch.mm(ws.a1[k][e], w2_e[e].t(), out=ws.z2[k][e])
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
        if not skip_post_rms:
            unit_rms_fwd(ws.h_in[self.n_blocks], w32[self._i_post_w], ws.h_post, ws.post_r)
        return w32, w16

    @torch.no_grad()
    def _scalar_head_fwd(self, ws: _CriticWorkspace, w32: list[torch.Tensor]) -> torch.Tensor:
        _scalar_head_fwd_kernel[(self.e_num * ws.batch,)](
            ws.h_post,
            w32[self._i_logit_w],
            w32[self._i_logit_b],
            ws.v_out,
            ws.batch,
            self.h_dim,
            BLOCK_H=self._block_h,
            num_warps=self._warps_h,
        )
        return ws.v_out

    @torch.no_grad()
    def _scalar_head_bwd(
        self,
        ws: _CriticWorkspace,
        w32: list[torch.Tensor],
        g32: list[torch.Tensor] | None,
        *,
        dval: torch.Tensor | None = None,
        const_scale: float = 1.0,
        do_dw: bool = True,
    ) -> None:
        tile_r = 8 if self.h_dim <= 512 else 2
        num_tiles = triton.cdiv(ws.batch, tile_r)
        sm_c = _get_sm_count(self.device)
        g_per_e = min(num_tiles, max(1, (sm_c if do_dw else 2 * sm_c) // self.e_num))
        _scalar_head_bwd_kernel[(self.e_num * g_per_e,)](
            dval if dval is not None else ws.dval,
            ws.h_post,
            w32[self._i_logit_w],
            ws.gh,
            g32[self._i_logit_w] if (do_dw and g32 is not None) else w32[self._i_logit_w],
            g32[self._i_logit_b] if (do_dw and g32 is not None) else w32[self._i_logit_b],
            ws.batch,
            self.h_dim,
            float(const_scale),
            HAS_DVAL=(dval is not None),
            DO_DW=do_dw,
            GRID_PER_E=g_per_e,
            TILE_R=tile_r,
            BLOCK_H=self._block_h,
            num_warps=self._warps_h,
        )

    def _sym_weights(
        self, use_target: bool, use_snapshot: bool
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        if use_target and use_snapshot:
            return self._tgt_snap_emb_wp, self._tgt_snap_emb_wm, self._tgt_snap_w1_pm, self._tgt_snap_w2_pm
        if use_target:
            return self._tgt_emb_wp, self._tgt_emb_wm, self._tgt_w1_pm, self._tgt_w2_pm
        return self._emb_wp, self._emb_wm, self._w1_pm, self._w2_pm

    @torch.no_grad()
    def _forward_trunk_sym(
        self,
        cobs: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        save_for_bwd: bool = True,
    ) -> list[torch.Tensor]:
        """Exact Sym-Eigenspace Critic SimBa forward (2.00x fewer GEMM FLOPs!)."""
        w32, _ = self._views(use_target, use_snapshot)
        emb_wp, emb_wm, w1_pm, w2_pm = self._sym_weights(use_target, use_snapshot)
        cb = self._cobs_basis
        assert cb is not None

        fused_obs_norm_ens_rms_sym_fwd(
            cobs,
            self.obs_norm,
            w32[self._i_emb_ln_w],
            cb,
            ws.xp,
            ws.xm,
            cobs_norm_out=(ws.cobs_norm if save_for_bwd else None),
            rstd_out=(ws.emb_r if save_for_bwd else None),
            eps=1e-6,
        )
        for e in range(self.e_num):
            torch.mm(ws.xp[e], emb_wp[e].t(), out=ws.h_in_pm[0][e, 0])
            torch.mm(ws.xm[e], emb_wm[e].t(), out=ws.h_in_pm[0][e, 1])

        b = ws.batch
        e2 = 2 * self.e_num
        mh = self.h_dim // 2
        m4h = 2 * self.h_dim
        use_4bmm_w1 = b <= 2048
        use_4bmm_w2 = b <= 4096
        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            if use_4bmm_w1:
                torch.bmm(
                    ws.h_in_pm[k].view(e2, b, mh),
                    w1_pm[k].view(e2, m4h, mh).transpose(1, 2),
                    out=ws.z1_pm[k].view(e2, b, m4h),
                )
            else:
                for e in range(self.e_num):
                    torch.mm(ws.h_in_pm[k][e, 0], w1_pm[k][e, 0].t(), out=ws.z1_pm[k][e, 0])
                    torch.mm(ws.h_in_pm[k][e, 1], w1_pm[k][e, 1].t(), out=ws.z1_pm[k][e, 1])
            unit_ln_fwd_sym(
                ws.z1_pm[k],
                w32[bi["ln1_w"]],
                w32[bi["ln1_b"]],
                ws.a1_pm[k],
                ws.m1[k] if save_for_bwd else None,
                ws.r1[k] if save_for_bwd else None,
                act_silu=True,
            )
            if use_4bmm_w2:
                torch.bmm(
                    ws.a1_pm[k].view(e2, b, m4h),
                    w2_pm[k].view(e2, mh, m4h).transpose(1, 2),
                    out=ws.z2_pm[k].view(e2, b, mh),
                )
            else:
                for e in range(self.e_num):
                    torch.mm(ws.a1_pm[k][e, 0], w2_pm[k][e, 0].t(), out=ws.z2_pm[k][e, 0])
                    torch.mm(ws.a1_pm[k][e, 1], w2_pm[k][e, 1].t(), out=ws.z2_pm[k][e, 1])
            unit_ln_fwd_sym(
                ws.z2_pm[k],
                w32[bi["ln2_w"]],
                w32[bi["ln2_b"]],
                ws.h_in_pm[k + 1],
                ws.m2[k] if save_for_bwd else None,
                ws.r2[k] if save_for_bwd else None,
                act_silu=True,
                res_pm=ws.h_in_pm[k],
            )
        return w32

    @torch.no_grad()
    def _backward_from_gh_sym(
        self,
        ws: _CriticWorkspace,
        w32: list[torch.Tensor],
        g32: list[torch.Tensor] | None,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        do_dw: bool = True,
        do_dx: bool = False,
    ) -> None:
        """Exact Sym-Eigenspace Critic SimBa backward starting from ws.gh_tmp_pm."""
        emb_wp, emb_wm, w1_pm, w2_pm = self._sym_weights(use_target, use_snapshot)
        cb = self._cobs_basis
        assert cb is not None

        b = ws.batch
        e2 = 2 * self.e_num
        mh = self.h_dim // 2
        m4h = 2 * self.h_dim
        use_4bmm = b <= 4096

        gh_cur = ws.gh_tmp_pm
        gh_other = ws.gh_pm
        for k in range(self.n_blocks - 1, -1, -1):
            bi = self._blk_idx[k]
            unit_ln_bwd_sym(
                gh_cur,
                ws.z2_pm[k],
                w32[bi["ln2_w"]],
                w32[bi["ln2_b"]],
                ws.m2[k],
                ws.r2[k],
                ws.gz2_pm,
                g32[bi["ln2_w"]] if g32 is not None else None,
                g32[bi["ln2_b"]] if g32 is not None else None,
                act_silu=True,
            )
            # On sm_120: 4mm beats NN 4bmm on w2 dX (39.1 vs 56.4 us) AND crushes 4bmm on dW (37.7 vs 92.1 us, Split-K!)
            for e in range(self.e_num):
                torch.mm(ws.gz2_pm[e, 0], w2_pm[k][e, 0], out=ws.ga1_pm[e, 0])
                torch.mm(ws.gz2_pm[e, 1], w2_pm[k][e, 1], out=ws.ga1_pm[e, 1])
            if do_dw:
                assert g32 is not None
                for e in range(self.e_num):
                    torch.mm(ws.gz2_pm[e, 0].t(), ws.a1_pm[k][e, 0], out=ws.dw_w2_pm[e, 0])
                    torch.mm(ws.gz2_pm[e, 1].t(), ws.a1_pm[k][e, 1], out=ws.dw_w2_pm[e, 1])
                add_sym_dw_swap(ws.dw_w2_pm, g32[bi["w2"]])

            unit_ln_bwd_sym(
                ws.ga1_pm,
                ws.z1_pm[k],
                w32[bi["ln1_w"]],
                w32[bi["ln1_b"]],
                ws.m1[k],
                ws.r1[k],
                ws.gz1_pm,
                g32[bi["ln1_w"]] if g32 is not None else None,
                g32[bi["ln1_b"]] if g32 is not None else None,
                act_silu=True,
            )
            if use_4bmm:
                torch.baddbmm(
                    gh_cur.view(e2, b, mh),
                    ws.gz1_pm.view(e2, b, m4h),
                    w1_pm[k].view(e2, m4h, mh),
                    out=gh_other.view(e2, b, mh),
                )
            else:
                for e in range(self.e_num):
                    torch.addmm(gh_cur[e, 0], ws.gz1_pm[e, 0], w1_pm[k][e, 0], out=gh_other[e, 0])
                    torch.addmm(gh_cur[e, 1], ws.gz1_pm[e, 1], w1_pm[k][e, 1], out=gh_other[e, 1])
            if do_dw:
                assert g32 is not None
                for e in range(self.e_num):
                    torch.mm(ws.gz1_pm[e, 0].t(), ws.h_in_pm[k][e, 0], out=ws.dw_w1_pm[e, 0])
                    torch.mm(ws.gz1_pm[e, 1].t(), ws.h_in_pm[k][e, 1], out=ws.dw_w1_pm[e, 1])
                add_sym_dw_swap(ws.dw_w1_pm, g32[bi["w1"]])
            gh_cur, gh_other = gh_other, gh_cur

        # Embedder bwd (2 half-width GEMMs per ensemble member!)
        if do_dw:
            assert g32 is not None
            for e in range(self.e_num):
                torch.mm(gh_cur[e, 0].t(), ws.xp[e], out=ws.dw_emb_p[e])
                torch.mm(gh_cur[e, 1].t(), ws.xm[e], out=ws.dw_emb_m[e])
            add_sym_dw_gen(ws.dw_emb_p, ws.dw_emb_m, cb, g32[self._i_emb_w])
        if do_dw or do_dx:
            for e in range(self.e_num):
                torch.mm(gh_cur[e, 0], emb_wp[e], out=ws.gxp[e])
                torch.mm(gh_cur[e, 1], emb_wm[e], out=ws.gxm[e])
            unit_rms_bwd_sym_gen(
                ws.gxp,
                ws.gxm,
                ws.cobs_norm,
                w32[self._i_emb_ln_w],
                ws.emb_r,
                cb,
                ws.gx_in if do_dx else None,
                g32[self._i_emb_ln_w] if g32 is not None else None,
                obs_norm=(self.obs_norm if do_dx else None),
                shared_x=True,
            )

    def _sym_logit_w_half(self, use_target: bool, use_snapshot: bool) -> torch.Tensor:
        if use_target and use_snapshot:
            return self._tgt_snap_logit_w_half
        if use_target:
            return self._tgt_logit_w_half
        return self._logit_w_half

    @torch.no_grad()
    def forward_logits(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
    ) -> torch.Tensor:
        if self.use_sym_fast_gemm and ws.use_sym_fast:
            if self.is_scalar:
                self.forward_values(cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot)
                ws.logits.copy_(ws.v_out.unsqueeze(-1).to(torch.bfloat16))
                return ws.logits
            w32 = self._forward_trunk_sym(
                cobs, ws, use_target=use_target, use_snapshot=use_snapshot, save_for_bwd=True
            )
            _, w16 = self._views(use_target, use_snapshot)
            fused_post_rms_sym_even_fwd(
                ws.h_in_pm[self.n_blocks], w32[self._i_post_w], ws.h_post_p, rrms_out=ws.post_r, eps=1e-6
            )
            wh = self._sym_logit_w_half(use_target, use_snapshot)
            torch.bmm(ws.h_post_p, wh.transpose(1, 2), out=ws.logits)
            ws.logits.add_(w16[self._i_logit_b].unsqueeze(1))
            return ws.logits
        w32, w16 = self._forward_trunk_to_post(
            cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot
        )
        if self.is_scalar:
            self._scalar_head_fwd(ws, w32)
            ws.logits.copy_(ws.v_out.unsqueeze(-1).to(torch.bfloat16))
            return ws.logits
        wl = w16[self._i_logit_w]
        for e in range(self.e_num):
            torch.mm(ws.h_post[e], wl[e].t(), out=ws.logits[e])
        ws.logits.add_(w16[self._i_logit_b].unsqueeze(1))
        return ws.logits

    @torch.no_grad()
    def _backward_from_gh(
        self,
        ws: _CriticWorkspace,
        w32: list[torch.Tensor],
        w16: list[torch.Tensor],
        g32: list[torch.Tensor] | None,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        do_dw: bool = True,
        do_dx: bool = False,
    ) -> None:
        # Post RMSNorm bwd
        unit_rms_bwd(
            ws.gh,
            ws.h_in[self.n_blocks],
            w32[self._i_post_w],
            ws.post_r,
            ws.gh_tmp,
            g32[self._i_post_w] if g32 is not None else None,
        )
        gh_cur = ws.gh_tmp
        gh_other = ws.gh

        use_bmm = self._use_small_bmm and ws.batch <= 2048
        for k in range(self.n_blocks - 1, -1, -1):
            bi = self._blk_idx[k]
            unit_ln_bwd(
                gh_cur,
                ws.z2[k],
                w32[bi["ln2_w"]],
                w32[bi["ln2_b"]],
                ws.m2[k],
                ws.r2[k],
                ws.gz2,
                g32[bi["ln2_w"]] if g32 is not None else None,
                g32[bi["ln2_b"]] if g32 is not None else None,
                act_silu=True,
            )
            w2_e = w16[bi["w2"]]
            if use_bmm:
                torch.bmm(ws.gz2, w2_e, out=ws.ga1)
            else:
                for e in range(self.e_num):
                    torch.mm(ws.gz2[e], w2_e[e], out=ws.ga1[e])
            if do_dw:
                assert g32 is not None
                if use_bmm:
                    torch.bmm(ws.gz2.transpose(1, 2), ws.a1[k], out=ws.dw_w2_bf16)
                else:
                    for e in range(self.e_num):
                        torch.mm(ws.gz2[e].t(), ws.a1[k][e], out=ws.dw_w2_bf16[e])
                g32[bi["w2"]].add_(ws.dw_w2_bf16)

            unit_ln_bwd(
                ws.ga1,
                ws.z1[k],
                w32[bi["ln1_w"]],
                w32[bi["ln1_b"]],
                ws.m1[k],
                ws.r1[k],
                ws.gz1,
                g32[bi["ln1_w"]] if g32 is not None else None,
                g32[bi["ln1_b"]] if g32 is not None else None,
                act_silu=True,
            )
            w1_e = w16[bi["w1"]]
            if use_bmm:
                torch.baddbmm(gh_cur, ws.gz1, w1_e, out=gh_other)
            else:
                for e in range(self.e_num):
                    torch.addmm(gh_cur[e], ws.gz1[e], w1_e[e], out=gh_other[e])
            if do_dw:
                assert g32 is not None
                if use_bmm:
                    torch.bmm(ws.gz1.transpose(1, 2), ws.h_in[k], out=ws.dw_w1_bf16)
                else:
                    for e in range(self.e_num):
                        torch.mm(ws.gz1[e].t(), ws.h_in[k][e], out=ws.dw_w1_bf16[e])
                g32[bi["w1"]].add_(ws.dw_w1_bf16)
            gh_cur, gh_other = gh_other, gh_cur

        # Embedder bwd (8-aligned on in_dim_pad!)
        emb_w_pad = self._emb_w_pad(use_target, use_snapshot)
        if do_dw:
            assert g32 is not None
            if use_bmm:
                torch.bmm(gh_cur.transpose(1, 2), ws.x_ln_pad, out=ws.dw_emb_pad_bf16)
            else:
                for e in range(self.e_num):
                    torch.mm(gh_cur[e].t(), ws.x_ln_pad[e], out=ws.dw_emb_pad_bf16[e])
            g32[self._i_emb_w].add_(ws.dw_emb_pad_bf16[:, :, : self.in_dim])
        if do_dw or do_dx:
            if use_bmm:
                torch.bmm(gh_cur, emb_w_pad, out=ws.gx_ln_pad)
            else:
                for e in range(self.e_num):
                    torch.mm(gh_cur[e], emb_w_pad[e], out=ws.gx_ln_pad[e])
            x_src = ws.cobs_norm if self.a_dim == 0 else ws.x_in
            gx_dst = ws.gx_in if do_dx else None
            if self.emb_is_rms:
                unit_rms_bwd(
                    ws.gx_ln_pad,
                    x_src,
                    w32[self._i_emb_ln_w],
                    ws.emb_r,
                    gx_dst,
                    g32[self._i_emb_ln_w] if g32 is not None else None,
                    shared_x=(self.a_dim == 0),
                )
            else:
                unit_ln_bwd(
                    ws.gx_ln_pad,
                    x_src,
                    w32[self._i_emb_ln_w],
                    w32[self._i_emb_ln_b],
                    ws.emb_m,
                    ws.emb_r,
                    gx_dst,
                    g32[self._i_emb_ln_w] if g32 is not None else None,
                    g32[self._i_emb_ln_b] if g32 is not None else None,
                    act_silu=False,
                    shared_x=(self.a_dim == 0),
                )
            if do_dx and self.obs_norm is not None:
                self.obs_norm.apply_bwd_inplace(ws.gx_in[:, :, : self.cobs_dim], ws.cobs_norm)

    @torch.no_grad()
    def _backward_from_dlogits(
        self,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        do_dw: bool = True,
        do_dx: bool = False,
    ) -> None:
        w32, w16 = self._views(use_target, use_snapshot)
        g32 = self.pack.grad_views_fp32 if do_dw else None

        if self.use_sym_fast_gemm and ws.use_sym_fast:
            wh = self._sym_logit_w_half(use_target, use_snapshot)
            torch.bmm(ws.dlogits, wh, out=ws.gh_post_p)
            if do_dw:
                assert g32 is not None
                torch.bmm(ws.dlogits.transpose(1, 2), ws.h_post_p, out=ws.dw_logit_half)
                add_sym_dw_even_half(ws.dw_logit_half, g32[self._i_logit_w])
                g32[self._i_logit_b].add_(ws.dlogits.float().sum(dim=1))
            fused_post_rms_sym_even_bwd(
                ws.gh_post_p,
                ws.h_in_pm[self.n_blocks],
                w32[self._i_post_w],
                ws.post_r,
                ws.gh_tmp_pm,
                g32[self._i_post_w] if g32 is not None else None,
            )
            self._backward_from_gh_sym(
                ws, w32, g32, use_target=use_target, use_snapshot=use_snapshot, do_dw=do_dw, do_dx=do_dx
            )
            return

        # Head bwd
        wl = w16[self._i_logit_w]
        for e in range(self.e_num):
            torch.mm(ws.dlogits[e], wl[e], out=ws.gh[e])
        if do_dw:
            assert g32 is not None
            for e in range(self.e_num):
                torch.mm(ws.dlogits[e].t(), ws.h_post[e], out=ws.dw_logit_bf16[e])
            g32[self._i_logit_w].add_(ws.dw_logit_bf16)
            g32[self._i_logit_b].add_(ws.dlogits.float().sum(dim=1))

        self._backward_from_gh(
            ws, w32, w16, g32, use_target=use_target, use_snapshot=use_snapshot, do_dw=do_dw, do_dx=do_dx
        )

    @torch.no_grad()
    def _forward_trunk_sym_fp8_infer(
        self,
        cobs: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        use_snapshot: bool = False,
    ) -> list[torch.Tensor]:
        """Fused Rowwise Sym-FP8 pure-inference Critic forward (target network, large B >= 8192)."""
        w32, _ = self._views(True, use_snapshot)
        cb = self._cobs_basis
        assert cb is not None
        if use_snapshot:
            emb_wp, emb_wm = self._tgt_snap_emb_wp_fp8, self._tgt_snap_emb_wm_fp8
            emb_sp, emb_sm = self._tgt_snap_emb_sp, self._tgt_snap_emb_sm
            w1_pm, w1_s = self._tgt_snap_w1_pm_fp8, self._tgt_snap_w1_s_pm
            w2_pm, w2_s = self._tgt_snap_w2_pm_fp8, self._tgt_snap_w2_s_pm
        else:
            emb_wp, emb_wm = self._tgt_emb_wp_fp8, self._tgt_emb_wm_fp8
            emb_sp, emb_sm = self._tgt_emb_sp, self._tgt_emb_sm
            w1_pm, w1_s = self._tgt_w1_pm_fp8, self._tgt_w1_s_pm
            w2_pm, w2_s = self._tgt_w2_pm_fp8, self._tgt_w2_s_pm

        fused_obs_norm_ens_rms_sym_fp8_fwd(
            cobs, self.obs_norm, w32[self._i_emb_ln_w], cb,
            ws.xp_fp8, ws.xm_fp8, ws.sp, ws.sm, eps=1e-6,
        )
        for e in range(self.e_num):
            torch._scaled_mm(
                ws.xp_fp8[e], emb_wp[e].t(), scale_a=ws.sp[e], scale_b=emb_sp[e],
                out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.h_in_pm[0][e, 0],
            )
            torch._scaled_mm(
                ws.xm_fp8[e], emb_wm[e].t(), scale_a=ws.sm[e], scale_b=emb_sm[e],
                out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.h_in_pm[0][e, 1],
            )
        quant_rows_to_fp8(ws.h_in_pm[0], ws.h_pm_fp8, ws.sh_pm)

        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            for e in range(self.e_num):
                for pm in (0, 1):
                    torch._scaled_mm(
                        ws.h_pm_fp8[e, pm], w1_pm[k][e, pm].t(),
                        scale_a=ws.sh_pm[e, pm], scale_b=w1_s[k][e, pm],
                        out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.z1_pm[k][e, pm],
                    )
            unit_ln_fwd_sym_fp8(
                ws.z1_pm[k], w32[bi["ln1_w"]], w32[bi["ln1_b"]],
                ws.a1_pm_fp8, ws.sa1_pm, act_silu=True,
            )
            for e in range(self.e_num):
                for pm in (0, 1):
                    torch._scaled_mm(
                        ws.a1_pm_fp8[e, pm], w2_pm[k][e, pm].t(),
                        scale_a=ws.sa1_pm[e, pm], scale_b=w2_s[k][e, pm],
                        out_dtype=torch.bfloat16, use_fast_accum=True, out=ws.z2_pm[k][e, pm],
                    )
            if k < self.n_blocks - 1:
                unit_ln_fwd_sym_fp8(
                    ws.z2_pm[k], w32[bi["ln2_w"]], w32[bi["ln2_b"]],
                    ws.h_pm_fp8, ws.sh_pm,
                    y_pm_bf16_out=ws.h_in_pm[k + 1], res_pm=ws.h_in_pm[k], act_silu=True,
                )
            else:
                unit_ln_fwd_sym(
                    ws.z2_pm[k], w32[bi["ln2_w"]], w32[bi["ln2_b"]],
                    ws.h_in_pm[k + 1], None, None, act_silu=True, res_pm=ws.h_in_pm[k],
                )
        return w32

    @torch.no_grad()
    def forward_values(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = True,
        use_snapshot: bool = False,
    ) -> torch.Tensor:
        """Fast expected value E[Q(cobs, act)] -> [E, B] FP32 without backward pass."""
        if self.use_sym_fast_gemm and ws.use_sym_fast:
            if use_target and self._use_fp8_vmid and ws.has_fp8_infer:
                w32 = self._forward_trunk_sym_fp8_infer(cobs, ws, use_snapshot=use_snapshot)
            else:
                w32 = self._forward_trunk_sym(
                    cobs, ws, use_target=use_target, use_snapshot=use_snapshot, save_for_bwd=False
                )
            if self.is_scalar:
                fused_post_rms_scalar_head_sym_fwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    w32[self._i_logit_b],
                    ws.v_out,
                    rrms_out=None,
                    eps=1e-6,
                )
            else:
                assert self.support is not None
                fused_post_rms_sym_even_fwd(
                    ws.h_in_pm[self.n_blocks], w32[self._i_post_w], ws.h_post_p, rrms_out=None, eps=1e-6
                )
                wh = self._sym_logit_w_half(use_target, use_snapshot)
                torch.bmm(ws.h_post_p, wh.transpose(1, 2), out=ws.logits)
                fused_logits_bias_to_val(ws.logits, w32[self._i_logit_b], self.support, ws.v_out)
            return ws.v_out
        if self.is_scalar:
            w32, _ = self._forward_trunk_to_post(
                cobs,
                act,
                ws,
                use_target=use_target,
                use_snapshot=use_snapshot,
                save_for_bwd=False,
                skip_post_rms=True,
            )
            fused_post_rms_scalar_head_fwd(
                ws.h_in[self.n_blocks],
                w32[self._i_post_w],
                w32[self._i_logit_w],
                w32[self._i_logit_b],
                ws.v_out,
                eps=1e-6,
            )
            return ws.v_out
        assert self.support is not None
        logits = self.forward_logits(cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot)
        probs = torch.softmax(logits.float(), dim=-1)
        torch.sum(probs * self.support.view(1, 1, -1), dim=-1, out=ws.v_out)
        return ws.v_out

    @torch.no_grad()
    def td_fwd_bwd(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        next_logits: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        trunc_boot: torch.Tensor,
        actor_ent: torch.Tensor,
        inv_rew_denom: torch.Tensor,
        loss_out: torch.Tensor,
        qmean_out: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        gamma: float = 0.99,
        loss_weight: float = 1.0,
        gamma_n: torch.Tensor | None = None,
        td_abs_out: torch.Tensor | None = None,
    ) -> None:
        if self.is_scalar:
            if self.use_sym_fast_gemm and ws.use_sym_fast:
                w32 = self._forward_trunk_sym(cobs, ws, use_target=False, save_for_bwd=True)
                fused_post_rms_scalar_head_sym_fwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    w32[self._i_logit_b],
                    ws.v_out,
                    rrms_out=ws.post_r,
                    eps=1e-6,
                )
            else:
                w32, w16 = self._forward_trunk_to_post(cobs, act, ws, use_target=False)
                self._scalar_head_fwd(ws, w32)
            loss_out.zero_()
            qmean_out.zero_()
            next_v = next_logits.squeeze(-1) if next_logits.ndim == 3 else next_logits
            _scalar_td_loss_kernel[(triton.cdiv(ws.batch, 256),)](
                next_v.contiguous(),
                ws.v_out,
                reward,
                done,
                trunc_boot,
                actor_ent,
                inv_rew_denom,
                gamma_n if gamma_n is not None else reward,
                ws.dval,
                loss_out,
                qmean_out,
                td_abs_out if td_abs_out is not None else reward,
                ws.batch,
                float(gamma),
                float(loss_weight),
                float(self.scalar_huber_delta),
                E_NUM=self.e_num,
                USE_GAMMA_N=(gamma_n is not None),
                WRITE_TD_ABS=(td_abs_out is not None),
                USE_HUBER=self.scalar_use_huber,
                BLOCK_B=256,
                num_warps=4,
            )
            g32 = self.pack.grad_views_fp32
            if self.use_sym_fast_gemm and ws.use_sym_fast:
                fused_post_rms_scalar_head_sym_bwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    ws.post_r,
                    ws.gh_tmp_pm,
                    g32[self._i_post_w],
                    g32[self._i_logit_w],
                    g32[self._i_logit_b],
                    dval=ws.dval,
                    do_dw=True,
                )
                self._backward_from_gh_sym(ws, w32, g32, do_dw=True, do_dx=False)
            else:
                self._scalar_head_bwd(ws, w32, g32, dval=ws.dval, do_dw=True)
                self._backward_from_gh(ws, w32, w16, g32, do_dw=True, do_dx=False)
            return
        assert self.support is not None
        self.forward_logits(cobs, act, ws, use_target=False)
        if self.critic_dist == "hlg":
            hlg_td_loss_and_dlogits(
                next_logits,
                ws.logits,
                reward,
                done,
                trunc_boot,
                actor_ent,
                inv_rew_denom,
                self.support,
                ws.dlogits,
                loss_out,
                qmean_out,
                gamma=gamma,
                v_min=self.v_min,
                v_max=self.v_max,
                sigma_ratio=self.hlg_sigma_ratio,
                loss_weight=loss_weight,
                gamma_n=gamma_n,
                td_abs_out=td_abs_out,
            )
        else:
            c51_td_loss_and_dlogits(
                next_logits,
                ws.logits,
                reward,
                done,
                trunc_boot,
                actor_ent,
                inv_rew_denom,
                self.support,
                ws.targ_probs,
                ws.dlogits,
                loss_out,
                qmean_out,
                gamma=gamma,
                v_min=self.v_min,
                v_max=self.v_max,
            )
            if loss_weight != 1.0:
                ws.dlogits.mul_(float(loss_weight))
        self._backward_from_dlogits(ws, use_target=False, do_dw=True, do_dx=False)

    @torch.no_grad()
    def target_val_fwd_bwd(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        target_vals: torch.Tensor,
        loss_out: torch.Tensor,
        qmean_out: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        loss_weight: float = 1.0,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Direct multi-step scalar target (e.g. Soft-TD(lambda)) fwd+bwd accumulating into pack.g_fp32."""
        if self.is_scalar:
            if self.use_sym_fast_gemm and ws.use_sym_fast:
                w32 = self._forward_trunk_sym(cobs, ws, use_target=False, save_for_bwd=True)
                fused_post_rms_scalar_head_sym_fwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    w32[self._i_logit_b],
                    ws.v_out,
                    rrms_out=ws.post_r,
                    eps=1e-6,
                )
            else:
                w32, w16 = self._forward_trunk_to_post(cobs, act, ws, use_target=False)
                self._scalar_head_fwd(ws, w32)
            loss_out.zero_()
            qmean_out.zero_()
            _scalar_target_val_loss_kernel[(triton.cdiv(ws.batch, 256),)](
                ws.v_out,
                target_vals,
                valid_mask if valid_mask is not None else target_vals,
                ws.dval,
                loss_out,
                qmean_out,
                ws.batch,
                float(loss_weight),
                float(self.scalar_huber_delta),
                E_NUM=self.e_num,
                HAS_VALID=(valid_mask is not None),
                USE_HUBER=self.scalar_use_huber,
                BLOCK_B=256,
                num_warps=4,
            )
            g32 = self.pack.grad_views_fp32
            if self.use_sym_fast_gemm and ws.use_sym_fast:
                fused_post_rms_scalar_head_sym_bwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    ws.post_r,
                    ws.gh_tmp_pm,
                    g32[self._i_post_w],
                    g32[self._i_logit_w],
                    g32[self._i_logit_b],
                    dval=ws.dval,
                    do_dw=True,
                )
                self._backward_from_gh_sym(ws, w32, g32, do_dw=True, do_dx=False)
            else:
                self._scalar_head_bwd(ws, w32, g32, dval=ws.dval, do_dw=True)
                self._backward_from_gh(ws, w32, w16, g32, do_dw=True, do_dx=False)
            return
        assert self.support is not None
        self.forward_logits(cobs, act, ws, use_target=False)
        hlg_target_val_loss_and_dlogits(
            ws.logits,
            target_vals,
            self.support,
            ws.dlogits,
            loss_out,
            qmean_out,
            v_min=self.v_min,
            v_max=self.v_max,
            sigma_ratio=self.hlg_sigma_ratio,
            loss_weight=loss_weight,
            valid_mask=valid_mask,
        )
        self._backward_from_dlogits(ws, use_target=False, do_dw=True, do_dx=False)

    @torch.no_grad()
    def value_and_grad_input(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        scale: torch.Tensor | None = None,
        const_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (v_out [E, B], d_cobs [E, B, C], d_act [E, B, A]) without touching dW!"""
        if self.is_scalar:
            if self.use_sym_fast_gemm and ws.use_sym_fast:
                w32 = self._forward_trunk_sym(
                    cobs, ws, use_target=use_target, use_snapshot=use_snapshot, save_for_bwd=True
                )
                fused_post_rms_scalar_head_sym_fwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    w32[self._i_logit_b],
                    ws.v_out,
                    rrms_out=ws.post_r,
                    eps=1e-6,
                )
                fused_post_rms_scalar_head_sym_bwd(
                    ws.h_in_pm[self.n_blocks],
                    w32[self._i_post_w],
                    w32[self._i_logit_w],
                    ws.post_r,
                    ws.gh_tmp_pm,
                    None,
                    None,
                    None,
                    dval=scale,
                    const_scale=const_scale,
                    do_dw=False,
                )
                self._backward_from_gh_sym(
                    ws, w32, None, use_target=use_target, use_snapshot=use_snapshot, do_dw=False, do_dx=True
                )
                return ws.v_out, ws.gx_in[:, :, : self.cobs_dim], ws.gx_in[:, :, self.cobs_dim :]
            w32, w16 = self._forward_trunk_to_post(
                cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot
            )
            self._scalar_head_fwd(ws, w32)
            self._scalar_head_bwd(
                ws, w32, None, dval=scale, const_scale=const_scale, do_dw=False
            )
            self._backward_from_gh(
                ws, w32, w16, None, use_target=use_target, use_snapshot=use_snapshot, do_dw=False, do_dx=True
            )
            return ws.v_out, ws.gx_in[:, :, : self.cobs_dim], ws.gx_in[:, :, self.cobs_dim :]
        assert self.support is not None
        self.forward_logits(cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot)
        c51_val_and_dlogits(
            ws.logits, self.support, ws.v_out, ws.dlogits, scale=scale, const_scale=const_scale
        )
        self._backward_from_dlogits(
            ws, use_target=use_target, use_snapshot=use_snapshot, do_dw=False, do_dx=True
        )
        return ws.v_out, ws.gx_in[:, :, : self.cobs_dim], ws.gx_in[:, :, self.cobs_dim :]

    @torch.no_grad()
    def sobolev_1st_dir_bwd(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor,
        g_a_targ: torch.Tensor,
        valid_mask: torch.Tensor,
        grad_scale: torch.Tensor | None,
        dws: dict[str, Any],
        *,
        lambda_a: float,
        eps: float = 0.40,
        orth_weight: float = 2.0,
        huber_delta: float = 1.0,
        loss_out: torch.Tensor,
        cos_out: torch.Tensor,
        gpred_out: torch.Tensor,
        gtarg_out: torch.Tensor,
        u_rand_override: torch.Tensor | None = None,
    ) -> None:
        """Pure 1st-Order Central-Difference Directional Sobolev (ZERO 2nd-order dual backward!).

        Supervises directional derivative (Q(s, a+eps*d) - Q(s, a-eps*d)) / (2*eps) along:
          - d_0 = g_a_targ / ||g_a_targ||_2 (principal physical steepest-ascent direction)
          - d_1..d_{K-1}: random unit directions orthogonal to d_0 (suppresses spurious perp grad)
        Runs ONE ordinary 1st-order Critic forward + ONE 1st-order backward at B_eff = 2*K*B,
        with zero TD bootstrap noise and zero 2nd-order dual-number overhead!
        """
        b = int(dws["batch"])
        k_dir = int(dws["dir_k"])
        ws_c: _CriticWorkspace = dws["ws_c"]
        e_num = self.e_num
        eps_f = float(eps)
        inv_2eps = 0.5 / eps_f

        g_t = g_a_targ.float()  # [B, A]
        targ_n = torch.linalg.norm(g_t, dim=-1)  # [B]
        w_m = (valid_mask & (targ_n > 1e-6)).float()
        denom = w_m.sum().clamp_min(1.0)
        inv_s = (
            1.0 / grad_scale.float().clamp_min(1e-4)
            if grad_scale is not None
            else torch.ones((), device=self.device, dtype=torch.float32)
        )

        # 1. Construct K unit directions (d_0 = unit g_targ; d_1..K-1 = random orthogonal unit dirs)
        d_vecs: torch.Tensor = dws["d_vecs"]     # [K, B, A]
        dq_targ: torch.Tensor = dws["dq_targ"]   # [K, B]
        d0 = g_t / targ_n.unsqueeze(-1).clamp_min(1e-8)
        d_vecs[0].copy_(d0)
        dq_targ[0].copy_(targ_n)
        if k_dir > 1:
            u_buf: torch.Tensor = dws["u_rand"]
            if u_rand_override is not None:
                u_buf[: k_dir - 1].copy_(u_rand_override[: k_dir - 1])
            else:
                u_buf[: k_dir - 1].normal_()
            for j in range(1, k_dir):
                uj = u_buf[j - 1]
                dot0 = (uj * d0).sum(dim=-1, keepdim=True)
                u_orth = uj - dot0 * d0
                dj = u_orth / torch.linalg.norm(u_orth, dim=-1, keepdim=True).clamp_min(1e-8)
                d_vecs[j].copy_(dj)
                dq_targ[j].copy_((g_t * dj).sum(dim=-1))

        # 2. Pack [K, 2, B, ...] perturbed actions & replicated cobs into ONE contiguous batch
        c16 = cobs if cobs.dtype == torch.bfloat16 else cobs.to(torch.bfloat16)
        dws["cobs_rep"].view(k_dir, 2, b, self.cobs_dim).copy_(c16.view(1, 1, b, self.cobs_dim))
        act_f = act.float()
        ap_v = dws["act_pert"].view(k_dir, 2, b, self.a_dim)
        torch.add(act_f.unsqueeze(0), d_vecs, alpha=eps_f, out=ap_v[:, 0, :, :])
        torch.add(act_f.unsqueeze(0), d_vecs, alpha=-eps_f, out=ap_v[:, 1, :, :])

        # 3. Single ordinary 1st-order Critic forward -> expected values [E, K, 2, B]
        if self.is_scalar:
            w32, w16 = self._forward_trunk_to_post(dws["cobs_rep"], dws["act_pert"], ws_c, use_target=False)
            q_flat = self._scalar_head_fwd(ws_c, w32)
        else:
            assert self.support is not None
            logits = self.forward_logits(dws["cobs_rep"], dws["act_pert"], ws_c, use_target=False)
            probs = torch.softmax(logits.float(), dim=-1)
            q_flat = (probs * self.support.view(1, 1, -1)).sum(dim=-1)  # [E, 2*K*B]
        q_v = q_flat.view(e_num, k_dir, 2, b)
        dq_pred = (q_v[:, :, 0, :] - q_v[:, :, 1, :]) * inv_2eps    # [E, K, B]

        # 4. Scaled Huber loss & exact 1st-order cotangent dL / dQ(s, a +/- eps*d)
        w_dir: torch.Tensor = dws["w_dir"]
        w_dir.fill_(1.0)
        if k_dir > 1:
            w_dir[:, 1:, :].fill_(float(orth_weight) / float(k_dir - 1))

        diff_s = (dq_pred - dq_targ.unsqueeze(0)) * inv_s
        adiff = diff_s.abs()
        delta = float(huber_delta)
        hub = torch.where(adiff < delta, 0.5 * diff_s * diff_s, delta * (adiff - 0.5 * delta))
        per_row = (hub * w_dir).sum(dim=1)  # [E, B]
        loss_val = (per_row * w_m.unsqueeze(0)).sum(dim=-1).mean() / denom

        d_diff_s = torch.clamp(diff_s, -delta, delta) * w_dir
        coeff = (float(lambda_a) / float(e_num)) * inv_s / denom
        d_dq_pred = d_diff_s * (w_m.view(1, 1, b) * coeff)  # [E, K, B]

        dqs_v = dws["dq_scale"].view(e_num, k_dir, 2, b)
        torch.mul(d_dq_pred, inv_2eps, out=dqs_v[:, :, 0, :])
        torch.mul(d_dq_pred, -inv_2eps, out=dqs_v[:, :, 1, :])

        # 5. Single ordinary 1st-order backward into Critic weights (ZERO 2nd-order dual pass!)
        if self.is_scalar:
            g32 = self.pack.grad_views_fp32
            self._scalar_head_bwd(ws_c, w32, g32, dval=dws["dq_scale"], do_dw=True)
            self._backward_from_gh(ws_c, w32, w16, g32, do_dw=True, do_dx=False)
        else:
            assert self.support is not None
            c51_val_and_dlogits(ws_c.logits, self.support, ws_c.v_out, ws_c.dlogits, scale=dws["dq_scale"])
            self._backward_from_dlogits(ws_c, use_target=False, do_dw=True, do_dx=False)

        # 6. Zero-sync metrics: directional cosine estimate + magnitude
        dq0 = dq_pred[:, 0, :]  # [E, B]
        if k_dir > 1:
            perp_sq = dq_pred[:, 1:, :].square().mean(dim=1) * float(max(self.a_dim - 1, 1))
            est_norm = torch.sqrt(dq0.square() + perp_sq + 1e-12)
            cos_est = dq0 / est_norm.clamp_min(1e-8)
        else:
            cos_est = torch.clamp(dq0 / targ_n.unsqueeze(0).clamp_min(1e-8), -1.0, 1.0)
        loss_out.copy_(loss_val)
        cos_out.copy_((cos_est * w_m.unsqueeze(0)).sum(dim=-1).mean() / denom)
        gpred_out.copy_((dq0.abs() * w_m.unsqueeze(0)).sum(dim=-1).mean() / denom)
        gtarg_out.copy_((targ_n * w_m).sum() / denom)

    @torch.no_grad()
    def sobolev_huber_bwd(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor,
        g_a_targ: torch.Tensor,
        valid_mask: torch.Tensor,
        grad_scale: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        lambda_a: float,
        huber_delta: float = 1.0,
        loss_out: torch.Tensor,
        cos_out: torch.Tensor,
        gpred_out: torch.Tensor,
        gtarg_out: torch.Tensor,
    ) -> None:
        """Exact 2nd-order Sobolev Huber loss + weight gradient via Dual-Number Forward-over-Reverse.

        Zero ``create_graph=True`` overhead! Uses stacked [primal; tangent] BF16 Tensor-Core bmm
        so the entire 2nd-order backward runs in ONE pass at ~150 TFLOPS and accumulates exact
        ``d(lambda_a * L_sob) / d phi`` directly into ``self.pack.g_fp32``.
        """
        assert ws.has_dual, "Workspace must be allocated with alloc_dual=True"
        b = ws.batch
        e_num = self.e_num

        # 1. Exact 1st-order action gradient g_a_pred [E, B, A] (no dW!)
        _, _, g_a_pred = self.value_and_grad_input(cobs, act, ws, use_target=False, const_scale=1.0)

        # 2. Exact scaled Huber loss + cotangent v = d(lambda_a * L_sob) / d(g_a_pred) [E, B, A]
        w_m = valid_mask.float()  # [B]
        denom = w_m.sum().clamp_min(1.0)
        inv_s = (
            1.0 / grad_scale.float().clamp_min(1e-4)
            if grad_scale is not None
            else torch.ones((), device=self.device, dtype=torch.float32)
        )
        g_targ = g_a_targ.float().unsqueeze(0)  # [1, B, A]
        diff_s = (g_a_pred - g_targ) * inv_s    # [E, B, A]
        adiff = diff_s.abs()
        delta = float(huber_delta)
        hub_elem = torch.where(adiff < delta, 0.5 * diff_s * diff_s, delta * (adiff - 0.5 * delta))
        per_row = hub_elem.sum(dim=-1)  # [E, B]
        loss_val = (per_row * w_m.unsqueeze(0)).sum(dim=-1).mean() / denom

        # d(hub_elem)/d(diff_s) = clamp(diff_s, -delta, delta)
        d_diff_s = torch.clamp(diff_s, -delta, delta)
        # Chain rule: d(lambda_a * loss_val) / d(g_a_pred) = lambda_a * (1 / (E * denom)) * w_m * inv_s * d_diff_s
        coeff = (float(lambda_a) / float(e_num)) * inv_s / denom
        v_cot = d_diff_s * (w_m.unsqueeze(0).unsqueeze(-1) * coeff)  # [E, B, A]

        # Metrics (zero host sync!)
        pred_n = torch.linalg.norm(g_a_pred, dim=-1)  # [E, B]
        targ_n = torch.linalg.norm(g_a_targ.float(), dim=-1)  # [B]
        cos_m = (valid_mask & (targ_n > 1e-5)).float()
        cos_d = cos_m.sum().clamp_min(1.0)
        cos_sim = (g_a_pred * g_targ).sum(dim=-1) / (pred_n.clamp_min(1e-8) * targ_n.unsqueeze(0).clamp_min(1e-8))
        loss_out.copy_(loss_val)
        cos_out.copy_((cos_sim * cos_m.unsqueeze(0)).sum(dim=-1).mean() / cos_d)
        gpred_out.copy_((pred_n * w_m.unsqueeze(0)).sum(dim=-1).mean() / denom)
        gtarg_out.copy_((targ_n * w_m).sum() / denom)

        # 3. Exact Dual-Number JVP Forward with stacked [primal; tangent] [E, 2*B, D]!
        w32, w16 = self.pack.param_views_fp32, self.pack.param_views_bf16
        g32 = self.pack.grad_views_fp32

        # Pack x0 = [cobs, act] into dx_in[:, :B, :], tx0 = [0, v_cot] into dx_in[:, B:, :]
        ws.dx_in[:, :b, :].copy_(ws.x_in)
        ws.dx_in[:, b:, : self.cobs_dim].zero_()
        ws.dx_in[:, b:, self.cobs_dim :].copy_(v_cot.to(torch.bfloat16))

        if self.emb_is_rms:
            unit_rms_jvp_fwd(
                ws.dx_in[:, :b, :],
                ws.dx_in[:, b:, :],
                w32[self._i_emb_ln_w],
                ws.dx_ln[:, :b, :],
                ws.dx_ln[:, b:, :],
                ws.emb_r,
            )
        else:
            unit_ln_jvp_fwd(
                ws.dx_in[:, :b, :],
                ws.dx_in[:, b:, :],
                w32[self._i_emb_ln_w],
                w32[self._i_emb_ln_b],
                ws.dx_ln[:, :b, :],
                ws.dx_ln[:, b:, :],
                ws.emb_m,
                ws.emb_r,
                act_silu=False,
            )
        for e in range(e_num):
            torch.mm(ws.dx_ln[e], w16[self._i_emb_w][e].t(), out=ws.dh_in[0][e])

        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            for e in range(e_num):
                torch.mm(ws.dh_in[k][e], w16[bi["w1"]][e].t(), out=ws.dz1[k][e])
            unit_ln_jvp_fwd(
                ws.dz1[k][:, :b, :],
                ws.dz1[k][:, b:, :],
                w32[bi["ln1_w"]],
                w32[bi["ln1_b"]],
                ws.da1[k][:, :b, :],
                ws.da1[k][:, b:, :],
                ws.m1[k],
                ws.r1[k],
                act_silu=True,
            )
            for e in range(e_num):
                torch.mm(ws.da1[k][e], w16[bi["w2"]][e].t(), out=ws.dz2[k][e])
            unit_ln_jvp_fwd(
                ws.dz2[k][:, :b, :],
                ws.dz2[k][:, b:, :],
                w32[bi["ln2_w"]],
                w32[bi["ln2_b"]],
                ws.dh_in[k + 1][:, :b, :],
                ws.dh_in[k + 1][:, b:, :],
                ws.m2[k],
                ws.r2[k],
                act_silu=True,
                res=ws.dh_in[k][:, :b, :],
                tres=ws.dh_in[k][:, b:, :],
            )

        unit_rms_jvp_fwd(
            ws.dh_in[self.n_blocks][:, :b, :],
            ws.dh_in[self.n_blocks][:, b:, :],
            w32[self._i_post_w],
            ws.dh_post[:, :b, :],
            ws.dh_post[:, b:, :],
            ws.post_r,
        )
        for e in range(e_num):
            torch.mm(ws.dh_post[e], w16[self._i_logit_w][e].t(), out=ws.d_logits[e])
        ws.d_logits[:, :b, :].add_(w16[self._i_logit_b].unsqueeze(1))

        # 4. Exact JVP-Adjoint Reverse Pass accumulating exact 2nd-order dW directly into g32!
        c51_jvp_bwd(
            ws.d_logits[:, :b, :],
            ws.d_logits[:, b:, :],
            self.support,
            ws.dg_logits[:, :b, :],
            ws.dg_logits[:, b:, :],
        )

        # Head linear JVP-adjoint: e_num x torch.mm for both dx & dW!
        for e in range(e_num):
            torch.mm(ws.dg_logits[e], w16[self._i_logit_w][e], out=ws.dg_h[e])
            torch.mm(ws.dg_logits[e].t(), ws.dh_post[e], out=ws.dw_logit_bf16[e])
        g32[self._i_logit_w].add_(ws.dw_logit_bf16)
        g32[self._i_logit_b].add_(ws.dg_logits[:, :b, :].float().sum(dim=1))

        # Post RMSNorm JVP-adjoint
        unit_rms_jvp_bwd(
            ws.dg_h[:, :b, :],
            ws.dg_h[:, b:, :],
            ws.dh_in[self.n_blocks][:, :b, :],
            ws.dh_in[self.n_blocks][:, b:, :],
            w32[self._i_post_w],
            ws.post_r,
            ws.dg_h_tmp[:, :b, :],
            ws.dg_h_tmp[:, b:, :],
            g32[self._i_post_w],
        )
        dg_cur = ws.dg_h_tmp
        dg_other = ws.dg_h

        for k in range(self.n_blocks - 1, -1, -1):
            bi = self._blk_idx[k]
            unit_ln_jvp_bwd(
                dg_cur[:, :b, :],
                dg_cur[:, b:, :],
                ws.dz2[k][:, :b, :],
                ws.dz2[k][:, b:, :],
                w32[bi["ln2_w"]],
                w32[bi["ln2_b"]],
                ws.m2[k],
                ws.r2[k],
                ws.dg_z2[:, :b, :],
                ws.dg_z2[:, b:, :],
                g32[bi["ln2_w"]],
                g32[bi["ln2_b"]],
                act_silu=True,
            )
            for e in range(e_num):
                torch.mm(ws.dg_z2[e], w16[bi["w2"]][e], out=ws.dg_a1[e])
                torch.mm(ws.dg_z2[e].t(), ws.da1[k][e], out=ws.dw_w2_bf16[e])
            g32[bi["w2"]].add_(ws.dw_w2_bf16)

            unit_ln_jvp_bwd(
                ws.dg_a1[:, :b, :],
                ws.dg_a1[:, b:, :],
                ws.dz1[k][:, :b, :],
                ws.dz1[k][:, b:, :],
                w32[bi["ln1_w"]],
                w32[bi["ln1_b"]],
                ws.m1[k],
                ws.r1[k],
                ws.dg_z1[:, :b, :],
                ws.dg_z1[:, b:, :],
                g32[bi["ln1_w"]],
                g32[bi["ln1_b"]],
                act_silu=True,
            )
            for e in range(e_num):
                torch.addmm(dg_cur[e], ws.dg_z1[e], w16[bi["w1"]][e], out=dg_other[e])
                torch.mm(ws.dg_z1[e].t(), ws.dh_in[k][e], out=ws.dw_w1_bf16[e])
            g32[bi["w1"]].add_(ws.dw_w1_bf16)
            dg_cur, dg_other = dg_other, dg_cur

        # Embedder JVP-adjoint
        for e in range(e_num):
            torch.mm(dg_cur[e].t(), ws.dx_ln[e], out=ws.dw_emb_pad_bf16[e, :, : self.in_dim])
            torch.mm(dg_cur[e], w16[self._i_emb_w][e], out=ws.dg_xln[e])
        g32[self._i_emb_w].add_(ws.dw_emb_pad_bf16[:, :, : self.in_dim])
        if self.emb_is_rms:
            unit_rms_jvp_bwd(
                ws.dg_xln[:, :b, :],
                ws.dg_xln[:, b:, :],
                ws.dx_in[:, :b, :],
                ws.dx_in[:, b:, :],
                w32[self._i_emb_ln_w],
                ws.emb_r,
                ws.dg_xin[:, :b, :],
                ws.dg_xin[:, b:, :],
                g32[self._i_emb_ln_w],
            )
        else:
            unit_ln_jvp_bwd(
                ws.dg_xln[:, :b, :],
                ws.dg_xln[:, b:, :],
                ws.dx_in[:, :b, :],
                ws.dx_in[:, b:, :],
                w32[self._i_emb_ln_w],
                w32[self._i_emb_ln_b],
                ws.emb_m,
                ws.emb_r,
                ws.dg_xin[:, :b, :],
                ws.dg_xin[:, b:, :],
                g32[self._i_emb_ln_w],
                g32[self._i_emb_ln_b],
                act_silu=False,
            )
