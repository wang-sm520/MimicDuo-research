"""Hardware-roofline fused Triton kernels for GSAC & FlashSAC (sm_89 / sm_120, CUDA-Graph safe).

Every kernel is 100% zero-sync, fixed-address, and verified to machine precision against
reference PyTorch FP32 autograd (including exact 2nd-order Sobolev derivatives via Dual-Number
Forward-over-Reverse JVP + JVP-Adjoint — ZERO ``create_graph=True`` overhead!).

Included kernels:
  1. Fused ``UnitLayerNorm`` / ``UnitLayerNorm + SiLU`` / ``UnitLayerNorm + SiLU + Residual``:
       - Forward (BF16/FP32 in -> BF16 out, saves FP32 mean & rstd)
       - 1st-order Backward (dx + optional atomic dw/db)
       - Dual-Number JVP Forward ((x, tx) -> (y, ty) in ONE pass)
       - Exact JVP-Adjoint Backward ((gy, gty) -> (gx, gtx, dw, db) in ONE pass)
  2. Fused ``UnitRMSNorm`` (Forward, 1st-order Backward, Dual-Number JVP, JVP-Adjoint Backward)
  3. Fused ``C51`` Categorical Head:
       - Min-Q Target Projection + Cross-Entropy Loss + dLogits (2 launches, L2-resident)
       - Value + 1st-order dLogits + Dual-Number JVP + JVP-Adjoint Backward
  4. Fused ``NormalTanhPolicy`` Head (Forward + sample_with_eps + Backward for Actor & Sobolev)
  5. Fused ``FlatGSACPack``:
       - Single contiguous FP32 master + BF16 shadow + FP32 Adam (m, v) + Polyak EMA shadow
       - Device-side cosine LR schedule, L2 grad clip, finite guard, Adam step, RowRenormalizer,
         BF16 shadow refresh, and Polyak EMA update — 100% CUDA-Graph capturable!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

_RENORM_EPS = 1e-8


def _next_pow2(n: int) -> int:
    return max(64, int(triton.next_power_of_2(n)))


def _warps_for_block(block: int) -> int:
    if block <= 256:
        return 4
    if block <= 1024:
        return 4
    return 8


# ============================================================================
# 1. FUSED UNIT LAYERNORM (+ optional SiLU, + optional Residual)
# ============================================================================


@triton.jit
def _unit_ln_fwd_kernel(
    X_ptr,
    W_ptr,
    B_ptr,
    RES_ptr,
    Y_ptr,
    MEAN_ptr,
    RSTD_ptr,
    B_rows,
    D,
    eps,
    ACT_SILU: tl.constexpr,
    ADD_RES: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    e = row // B_rows
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x_off = row * D + offs
    x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    xhat = xc * rstd

    w_off = e * D + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    u = xhat * w + b

    if ACT_SILU:
        y = u * tl.sigmoid(u)
    else:
        y = u

    if ADD_RES:
        res = tl.load(RES_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        y = y + res

    tl.store(MEAN_ptr + row, mean)
    tl.store(RSTD_ptr + row, rstd)
    if OUT_BF16:
        tl.store(Y_ptr + x_off, y.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + x_off, y, mask=mask)


@triton.jit
def _unit_ln_bwd_kernel(
    GY_ptr,
    X_ptr,
    W_ptr,
    B_ptr,
    MEAN_ptr,
    RSTD_ptr,
    GX_ptr,
    DW_ptr,
    DB_ptr,
    B_rows,
    D,
    ACT_SILU: tl.constexpr,
    DO_DW: tl.constexpr,
    OUT_BF16: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_e = tl.cdiv(B_rows, ROWS_PER_CTA)
    e = pid // chunks_per_e
    chunk = pid - e * chunks_per_e
    row_start = chunk * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, B_rows)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w_off = e * D + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    if DO_DW:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(row_start, row_end):
        row = e * B_rows + r
        x_off = row * D + offs
        x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)

        if ACT_SILU:
            u = xhat * w + b
            sig = tl.sigmoid(u)
            psi1 = sig * (1.0 + u * (1.0 - sig))
            gu = tl.where(mask, gy * psi1, 0.0)
        else:
            gu = tl.where(mask, gy, 0.0)

        if DO_DW:
            dw_acc += gu * xhat
            db_acc += gu

        gxhat = gu * w
        c1 = tl.sum(gxhat, axis=0) / D
        c2 = tl.sum(gxhat * xhat, axis=0) / D
        gx = rstd * (gxhat - c1 - xhat * c2)
        if OUT_BF16:
            tl.store(GX_ptr + x_off, gx.to(tl.bfloat16), mask=mask)
        else:
            tl.store(GX_ptr + x_off, gx, mask=mask)

    if DO_DW:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask)
        tl.atomic_add(DB_ptr + w_off, db_acc, mask=mask)


@triton.jit
def _unit_ln_jvp_fwd_kernel(
    X_ptr,
    TX_ptr,
    W_ptr,
    B_ptr,
    RES_ptr,
    TRES_ptr,
    Y_ptr,
    TY_ptr,
    MEAN_ptr,
    RSTD_ptr,
    B_rows,
    D,
    stride_xe,
    stride_ye,
    stride_re,
    eps,
    ACT_SILU: tl.constexpr,
    ADD_RES: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    e = row // B_rows
    r = row - e * B_rows
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_off = e * stride_xe + r * D + offs
    y_off = e * stride_ye + r * D + offs
    w_off = e * D + offs

    x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    tx = tl.load(TX_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / D
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.rsqrt(var + eps)
    xhat = xc * rstd

    t1 = tl.sum(tx, axis=0) / D
    t2 = tl.sum(tx * xhat, axis=0) / D
    txhat = tl.where(mask, rstd * (tx - t1 - xhat * t2), 0.0)

    u = xhat * w + b
    tu = txhat * w

    if ACT_SILU:
        sig = tl.sigmoid(u)
        psi1 = sig * (1.0 + u * (1.0 - sig))
        y = u * sig
        ty = psi1 * tu
    else:
        y = u
        ty = tu

    if ADD_RES:
        res_off = e * stride_re + r * D + offs
        res = tl.load(RES_ptr + res_off, mask=mask, other=0.0).to(tl.float32)
        tres = tl.load(TRES_ptr + res_off, mask=mask, other=0.0).to(tl.float32)
        y = y + res
        ty = ty + tres

    tl.store(MEAN_ptr + row, mean)
    tl.store(RSTD_ptr + row, rstd)
    if OUT_BF16:
        tl.store(Y_ptr + y_off, y.to(tl.bfloat16), mask=mask)
        tl.store(TY_ptr + y_off, ty.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + y_off, y, mask=mask)
        tl.store(TY_ptr + y_off, ty, mask=mask)


@triton.jit
def _unit_ln_jvp_bwd_kernel(
    GY_ptr,
    GTY_ptr,
    X_ptr,
    TX_ptr,
    W_ptr,
    B_ptr,
    MEAN_ptr,
    RSTD_ptr,
    GX_ptr,
    GTX_ptr,
    DW_ptr,
    DB_ptr,
    B_rows,
    D,
    stride_gye,
    stride_xe,
    stride_gxe,
    ACT_SILU: tl.constexpr,
    DO_DW: tl.constexpr,
    OUT_BF16: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_e = tl.cdiv(B_rows, ROWS_PER_CTA)
    e = pid // chunks_per_e
    chunk = pid - e * chunks_per_e
    row_start = chunk * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, B_rows)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w_off = e * D + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    if DO_DW:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(row_start, row_end):
        row = e * B_rows + r
        x_off = e * stride_xe + r * D + offs
        gy_off = e * stride_gye + r * D + offs
        gx_off = e * stride_gxe + r * D + offs
        x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        tx = tl.load(TX_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY_ptr + gy_off, mask=mask, other=0.0).to(tl.float32)
        gty = tl.load(GTY_ptr + gy_off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)

        xhat = tl.where(mask, (x - mean) * rstd, 0.0)
        t1 = tl.sum(tx, axis=0) / D
        t2 = tl.sum(tx * xhat, axis=0) / D
        txhat = tl.where(mask, rstd * (tx - t1 - xhat * t2), 0.0)
        u = xhat * w + b
        tu = txhat * w

        if ACT_SILU:
            sig = tl.sigmoid(u)
            om = 1.0 - sig
            psi1 = sig * (1.0 + u * om)
            psi2 = sig * om * (2.0 + u * (1.0 - 2.0 * sig))
            gtu = tl.where(mask, gty * psi1, 0.0)
            gu = tl.where(mask, gy * psi1 + gty * tu * psi2, 0.0)
        else:
            gtu = tl.where(mask, gty, 0.0)
            gu = tl.where(mask, gy, 0.0)

        if DO_DW:
            dw_acc += gu * xhat + gtu * txhat
            db_acc += gu

        gxhat = gu * w
        gtxhat = gtu * w

        # Exact cotangent w.r.t. tx
        a1 = tl.sum(gtxhat, axis=0) / D
        a2 = tl.sum(gtxhat * xhat, axis=0) / D
        gtx = rstd * (gtxhat - a1 - xhat * a2)

        # Exact cotangent w.r.t. x (includes both d(xhat)/dx and d(rstd)/dx terms!)
        m_gt = tl.sum(gtxhat * txhat, axis=0) / D
        q = tl.where(mask, gxhat - (rstd * t2) * gtxhat - (rstd * a2) * tx, 0.0)
        q1 = tl.sum(q, axis=0) / D
        q2 = tl.sum(q * xhat, axis=0) / D
        gx = rstd * (q - q1 - xhat * (q2 + m_gt))

        if OUT_BF16:
            tl.store(GX_ptr + gx_off, gx.to(tl.bfloat16), mask=mask)
            tl.store(GTX_ptr + gx_off, gtx.to(tl.bfloat16), mask=mask)
        else:
            tl.store(GX_ptr + gx_off, gx, mask=mask)
            tl.store(GTX_ptr + gx_off, gtx, mask=mask)

    if DO_DW:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask)
        tl.atomic_add(DB_ptr + w_off, db_acc, mask=mask)


# ============================================================================
# 2. FUSED UNIT RMSNORM (Forward, 1st-Order Bwd, JVP Fwd, JVP-Adjoint Bwd)
# ============================================================================


@triton.jit
def _unit_rms_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    RRMS_ptr,
    B_rows,
    D,
    eps,
    OUT_BF16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    e = row // B_rows
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_off = row * D + offs
    w_off = e * D + offs

    x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    y = x * rrms * w

    tl.store(RRMS_ptr + row, rrms)
    if OUT_BF16:
        tl.store(Y_ptr + x_off, y.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + x_off, y, mask=mask)


@triton.jit
def _unit_rms_bwd_kernel(
    GY_ptr,
    X_ptr,
    W_ptr,
    RRMS_ptr,
    GX_ptr,
    DW_ptr,
    B_rows,
    D,
    DO_DW: tl.constexpr,
    OUT_BF16: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_e = tl.cdiv(B_rows, ROWS_PER_CTA)
    e = pid // chunks_per_e
    chunk = pid - e * chunks_per_e
    row_start = chunk * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, B_rows)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w_off = e * D + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    if DO_DW:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(row_start, row_end):
        row = e * B_rows + r
        x_off = row * D + offs
        x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.load(RRMS_ptr + row)
        xhat = tl.where(mask, x * rrms, 0.0)
        gy_m = tl.where(mask, gy, 0.0)
        if DO_DW:
            dw_acc += gy_m * xhat
        gxhat = gy_m * w
        c2 = tl.sum(gxhat * xhat, axis=0) / D
        gx = rrms * (gxhat - xhat * c2)
        if OUT_BF16:
            tl.store(GX_ptr + x_off, gx.to(tl.bfloat16), mask=mask)
        else:
            tl.store(GX_ptr + x_off, gx, mask=mask)

    if DO_DW:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask)


@triton.jit
def _unit_rms_jvp_fwd_kernel(
    X_ptr,
    TX_ptr,
    W_ptr,
    Y_ptr,
    TY_ptr,
    RRMS_ptr,
    B_rows,
    D,
    stride_xe,
    stride_ye,
    eps,
    OUT_BF16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    e = row // B_rows
    r = row - e * B_rows
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_off = e * stride_xe + r * D + offs
    y_off = e * stride_ye + r * D + offs
    w_off = e * D + offs

    x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    tx = tl.load(TX_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    xhat = tl.where(mask, x * rrms, 0.0)
    t2 = tl.sum(tx * xhat, axis=0) / D
    txhat = tl.where(mask, rrms * (tx - xhat * t2), 0.0)

    y = xhat * w
    ty = txhat * w
    tl.store(RRMS_ptr + row, rrms)
    if OUT_BF16:
        tl.store(Y_ptr + y_off, y.to(tl.bfloat16), mask=mask)
        tl.store(TY_ptr + y_off, ty.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + y_off, y, mask=mask)
        tl.store(TY_ptr + y_off, ty, mask=mask)


@triton.jit
def _unit_rms_jvp_bwd_kernel(
    GY_ptr,
    GTY_ptr,
    X_ptr,
    TX_ptr,
    W_ptr,
    RRMS_ptr,
    GX_ptr,
    GTX_ptr,
    DW_ptr,
    B_rows,
    D,
    stride_gye,
    stride_xe,
    stride_gxe,
    DO_DW: tl.constexpr,
    OUT_BF16: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_e = tl.cdiv(B_rows, ROWS_PER_CTA)
    e = pid // chunks_per_e
    chunk = pid - e * chunks_per_e
    row_start = chunk * ROWS_PER_CTA
    row_end = tl.minimum(row_start + ROWS_PER_CTA, B_rows)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    w_off = e * D + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    if DO_DW:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r in range(row_start, row_end):
        row = e * B_rows + r
        x_off = e * stride_xe + r * D + offs
        gy_off = e * stride_gye + r * D + offs
        gx_off = e * stride_gxe + r * D + offs
        x = tl.load(X_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        tx = tl.load(TX_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY_ptr + gy_off, mask=mask, other=0.0).to(tl.float32)
        gty = tl.load(GTY_ptr + gy_off, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.load(RRMS_ptr + row)

        xhat = tl.where(mask, x * rrms, 0.0)
        t2 = tl.sum(tx * xhat, axis=0) / D
        txhat = tl.where(mask, rrms * (tx - xhat * t2), 0.0)

        gy_m = tl.where(mask, gy, 0.0)
        gty_m = tl.where(mask, gty, 0.0)
        if DO_DW:
            dw_acc += gy_m * xhat + gty_m * txhat

        gxhat = gy_m * w
        gtxhat = gty_m * w
        a2 = tl.sum(gtxhat * xhat, axis=0) / D
        gtx = rrms * (gtxhat - xhat * a2)

        m_gt = tl.sum(gtxhat * txhat, axis=0) / D
        q = tl.where(mask, gxhat - (rrms * t2) * gtxhat - (rrms * a2) * tx, 0.0)
        q2 = tl.sum(q * xhat, axis=0) / D
        gx = rrms * (q - xhat * (q2 + m_gt))

        if OUT_BF16:
            tl.store(GX_ptr + gx_off, gx.to(tl.bfloat16), mask=mask)
            tl.store(GTX_ptr + gx_off, gtx.to(tl.bfloat16), mask=mask)
        else:
            tl.store(GX_ptr + gx_off, gx, mask=mask)
            tl.store(GTX_ptr + gx_off, gtx, mask=mask)

    if DO_DW:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask)


# ============================================================================
# 3. FUSED C51 HEAD KERNELS (TD Projection+CE+dLogits, Value+Bwd, JVP+Adjoint)
# ============================================================================


@triton.jit
def _c51_td_project_kernel(
    NEXT_LOGITS_ptr,  # [2, B, K]
    REW_ptr,          # [B]
    DONE_ptr,         # [B]
    TRUNC_ptr,        # [B]
    ENT_ptr,          # [B] (already alpha * log_prob)
    INV_DENOM_ptr,    # [1] (1 / reward_denom)
    SUPPORT_ptr,      # [K]
    TARG_PROBS_ptr,   # [B, K] (must be pre-zeroed!)
    B_rows,
    K: tl.constexpr,
    gamma,
    v_min,
    v_max,
    delta_z,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    supp = tl.load(SUPPORT_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Member 0 & 1 softmax + expected Q
    l0 = tl.load(NEXT_LOGITS_ptr + b * K + offs, mask=mask, other=-1e9).to(tl.float32)
    m0 = tl.max(l0, axis=0)
    e0 = tl.where(mask, tl.exp(l0 - m0), 0.0)
    p0 = e0 / tl.sum(e0, axis=0)
    q0 = tl.sum(p0 * supp, axis=0)

    l1 = tl.load(NEXT_LOGITS_ptr + (B_rows + b) * K + offs, mask=mask, other=-1e9).to(tl.float32)
    m1 = tl.max(l1, axis=0)
    e1 = tl.where(mask, tl.exp(l1 - m1), 0.0)
    p1 = e1 / tl.sum(e1, axis=0)
    q1 = tl.sum(p1 * supp, axis=0)

    p_min = tl.where(q0 <= q1, p0, p1)

    inv_den = tl.load(INV_DENOM_ptr)
    r = tl.load(REW_ptr + b).to(tl.float32) * inv_den
    dn = tl.load(DONE_ptr + b).to(tl.float32)
    tr = tl.load(TRUNC_ptr + b).to(tl.float32)
    ent = tl.load(ENT_ptr + b).to(tl.float32)
    boot = tl.minimum(tl.maximum(1.0 - dn + tr, 0.0), 1.0)

    tz = r + boot * gamma * (supp - ent)
    tz = tl.minimum(tl.maximum(tz, v_min), v_max)
    b_f = (tz - v_min) / delta_z
    lo = tl.floor(b_f).to(tl.int32)
    hi = tl.ceil(b_f).to(tl.int32)
    lo = tl.minimum(tl.maximum(lo, 0), K - 1)
    hi = tl.minimum(tl.maximum(hi, 0), K - 1)
    frac = b_f - lo.to(tl.float32)

    row_base = TARG_PROBS_ptr + b * K
    tl.atomic_add(row_base + lo, p_min * (1.0 - frac), mask=mask)
    tl.atomic_add(row_base + hi, p_min * frac, mask=mask)


@triton.jit
def _c51_ce_dlogits_kernel(
    PRED_LOGITS_ptr,  # [2, B, K]
    TARG_PROBS_ptr,   # [B, K]
    SUPPORT_ptr,      # [K]
    DLOGITS_ptr,      # [2, B, K] (BF16 or FP32)
    LOSS_OUT_ptr,     # [1] (FP32 atomic sum -> mean)
    QMEAN_OUT_ptr,    # [1] (FP32 atomic sum -> mean)
    B_rows,
    K: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)  # 0 .. 2*B - 1
    b = row % B_rows
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K

    z = tl.load(PRED_LOGITS_ptr + row * K + offs, mask=mask, other=-1e9).to(tl.float32)
    tp = tl.load(TARG_PROBS_ptr + b * K + offs, mask=mask, other=0.0).to(tl.float32)
    supp = tl.load(SUPPORT_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    zm = tl.max(z, axis=0)
    ez = tl.where(mask, tl.exp(z - zm), 0.0)
    se = tl.sum(ez, axis=0)
    p = ez / se
    logp = z - zm - tl.log(se)

    loss_i = -tl.sum(tl.where(mask, tp * logp, 0.0), axis=0)
    q_i = tl.sum(p * supp, axis=0)

    inv_n = 1.0 / (2.0 * B_rows)
    dz = (p - tp) * inv_n
    if OUT_BF16:
        tl.store(DLOGITS_ptr + row * K + offs, dz.to(tl.bfloat16), mask=mask)
    else:
        tl.store(DLOGITS_ptr + row * K + offs, dz, mask=mask)

    tl.atomic_add(LOSS_OUT_ptr, loss_i * inv_n)
    tl.atomic_add(QMEAN_OUT_ptr, q_i * inv_n)


@triton.jit
def _c51_val_dlogits_kernel(
    LOGITS_ptr,     # [E, B, K]
    SUPPORT_ptr,    # [K]
    V_OUT_ptr,      # [E, B]
    DLOGITS_ptr,    # [E, B, K]
    SCALE_ptr,      # [E, B] or nullptr (scalar weight per row, e.g. 1.0 or -0.5/B)
    HAS_SCALE: tl.constexpr,
    CONST_SCALE,
    K: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K

    z = tl.load(LOGITS_ptr + row * K + offs, mask=mask, other=-1e9).to(tl.float32)
    supp = tl.load(SUPPORT_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    zm = tl.max(z, axis=0)
    ez = tl.where(mask, tl.exp(z - zm), 0.0)
    p = ez / tl.sum(ez, axis=0)
    v = tl.sum(p * supp, axis=0)
    tl.store(V_OUT_ptr + row, v)

    sc = tl.load(SCALE_ptr + row).to(tl.float32) if HAS_SCALE else CONST_SCALE
    dz = p * (supp - v) * sc
    if OUT_BF16:
        tl.store(DLOGITS_ptr + row * K + offs, dz.to(tl.bfloat16), mask=mask)
    else:
        tl.store(DLOGITS_ptr + row * K + offs, dz, mask=mask)


@triton.jit
def _c51_jvp_bwd_kernel(
    LOGITS_ptr,      # [E, B, K]
    TLOGITS_ptr,     # [E, B, K]
    SUPPORT_ptr,     # [K]
    GZ_ptr,          # [E, B, K]
    GTZ_ptr,         # [E, B, K]
    B_rows,
    stride_ze,
    stride_ge,
    K: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Exact reverse of scalar sum(tV) where tV = sum_k p_k (s_k - V) tz_k."""
    row = tl.program_id(0)
    e = row // B_rows
    r = row - e * B_rows
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    z_off = e * stride_ze + r * K + offs
    g_off = e * stride_ge + r * K + offs

    z = tl.load(LOGITS_ptr + z_off, mask=mask, other=-1e9).to(tl.float32)
    tz = tl.load(TLOGITS_ptr + z_off, mask=mask, other=0.0).to(tl.float32)
    supp = tl.load(SUPPORT_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    zm = tl.max(z, axis=0)
    ez = tl.where(mask, tl.exp(z - zm), 0.0)
    p = ez / tl.sum(ez, axis=0)
    v = tl.sum(p * supp, axis=0)

    sv = supp - v
    gtz = p * sv
    tp_bar = tl.sum(p * tz, axis=0)
    tv = tl.sum(gtz * tz, axis=0)
    gz = p * (sv * (tz - tp_bar) - tv)

    if OUT_BF16:
        tl.store(GZ_ptr + g_off, gz.to(tl.bfloat16), mask=mask)
        tl.store(GTZ_ptr + g_off, gtz.to(tl.bfloat16), mask=mask)
    else:
        tl.store(GZ_ptr + g_off, gz, mask=mask)
        tl.store(GTZ_ptr + g_off, gtz, mask=mask)


@triton.jit
def _hlg_td_ce_dlogits_kernel(
    NEXT_LOGITS_ptr,  # [2, B, K]
    PRED_LOGITS_ptr,  # [2, B, K]
    REW_ptr,          # [B]
    DONE_ptr,         # [B]
    TRUNC_ptr,        # [B]
    ENT_ptr,          # [B] (already alpha * log_prob)
    INV_DENOM_ptr,    # [1]
    SUPPORT_ptr,      # [K] (bin centers)
    GAMMA_N_ptr,      # [B] per-sample gamma^n (used when USE_GAMMA_N=True)
    DLOGITS_ptr,      # [2, B, K]
    LOSS_OUT_ptr,     # [1]
    QMEAN_OUT_ptr,    # [1]
    TD_ABS_OUT_ptr,   # [B] per-sample |y - Q_mean| (used when WRITE_TD_ABS=True)
    B_rows,
    K: tl.constexpr,
    gamma,
    v_min,
    v_max,
    bin_w,
    inv_sqrt2_sigma,
    loss_weight,
    OUT_BF16: tl.constexpr,
    USE_GAMMA_N: tl.constexpr,
    WRITE_TD_ABS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-launch fused HL-Gauss TD target + CE loss + dLogits (ZERO scatter atomics!)."""
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    supp = tl.load(SUPPORT_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # 1. Target Q = min(E[Q0'], E[Q1'])
    nl0 = tl.load(NEXT_LOGITS_ptr + b * K + offs, mask=mask, other=-1e9).to(tl.float32)
    nm0 = tl.max(nl0, axis=0)
    ne0 = tl.where(mask, tl.exp(nl0 - nm0), 0.0)
    q0 = tl.sum((ne0 / tl.sum(ne0, axis=0)) * supp, axis=0)

    nl1 = tl.load(NEXT_LOGITS_ptr + (B_rows + b) * K + offs, mask=mask, other=-1e9).to(tl.float32)
    nm1 = tl.max(nl1, axis=0)
    ne1 = tl.where(mask, tl.exp(nl1 - nm1), 0.0)
    q1 = tl.sum((ne1 / tl.sum(ne1, axis=0)) * supp, axis=0)
    q_min = tl.minimum(q0, q1)

    inv_den = tl.load(INV_DENOM_ptr)
    r = tl.load(REW_ptr + b).to(tl.float32) * inv_den
    dn = tl.load(DONE_ptr + b).to(tl.float32)
    tr = tl.load(TRUNC_ptr + b).to(tl.float32)
    ent = tl.load(ENT_ptr + b).to(tl.float32)
    boot = tl.minimum(tl.maximum(1.0 - dn + tr, 0.0), 1.0)

    g_eff = tl.load(GAMMA_N_ptr + b).to(tl.float32) if USE_GAMMA_N else gamma
    y = r + boot * g_eff * (q_min - ent)
    y = tl.minimum(tl.maximum(y, v_min), v_max)

    # 2. Exact closed-form HL-Gauss target distribution via libdevice.erf
    e_lo = v_min + offs.to(tl.float32) * bin_w
    e_hi = e_lo + bin_w
    cdf_hi = tl.extra.cuda.libdevice.erf((e_hi - y) * inv_sqrt2_sigma)
    cdf_lo = tl.extra.cuda.libdevice.erf((e_lo - y) * inv_sqrt2_sigma)
    tp_raw = tl.where(mask, tl.maximum(0.5 * (cdf_hi - cdf_lo), 0.0), 0.0)
    tp = tp_raw / tl.maximum(tl.sum(tp_raw, axis=0), 1e-12)

    inv_n = 1.0 / (2.0 * B_rows)
    grad_s = inv_n * loss_weight

    # 3. Cross-entropy + dLogits for BOTH ensemble members in the same CTA!
    z0 = tl.load(PRED_LOGITS_ptr + b * K + offs, mask=mask, other=-1e9).to(tl.float32)
    zm0 = tl.max(z0, axis=0)
    ez0 = tl.where(mask, tl.exp(z0 - zm0), 0.0)
    se0 = tl.sum(ez0, axis=0)
    p0 = ez0 / se0
    lp0 = z0 - zm0 - tl.log(se0)
    loss0 = -tl.sum(tl.where(mask, tp * lp0, 0.0), axis=0)
    qv0 = tl.sum(p0 * supp, axis=0)
    dz0 = (p0 - tp) * grad_s

    z1 = tl.load(PRED_LOGITS_ptr + (B_rows + b) * K + offs, mask=mask, other=-1e9).to(tl.float32)
    zm1 = tl.max(z1, axis=0)
    ez1 = tl.where(mask, tl.exp(z1 - zm1), 0.0)
    se1 = tl.sum(ez1, axis=0)
    p1 = ez1 / se1
    lp1 = z1 - zm1 - tl.log(se1)
    loss1 = -tl.sum(tl.where(mask, tp * lp1, 0.0), axis=0)
    qv1 = tl.sum(p1 * supp, axis=0)
    dz1 = (p1 - tp) * grad_s

    if OUT_BF16:
        tl.store(DLOGITS_ptr + b * K + offs, dz0.to(tl.bfloat16), mask=mask)
        tl.store(DLOGITS_ptr + (B_rows + b) * K + offs, dz1.to(tl.bfloat16), mask=mask)
    else:
        tl.store(DLOGITS_ptr + b * K + offs, dz0, mask=mask)
        tl.store(DLOGITS_ptr + (B_rows + b) * K + offs, dz1, mask=mask)

    if WRITE_TD_ABS:
        tl.store(TD_ABS_OUT_ptr + b, tl.abs(y - 0.5 * (qv0 + qv1)))

    tl.atomic_add(LOSS_OUT_ptr, (loss0 + loss1) * inv_n)
    tl.atomic_add(QMEAN_OUT_ptr, (qv0 + qv1) * inv_n)


@triton.jit
def _hlg_target_val_ce_dlogits_kernel(
    PRED_LOGITS_ptr,  # [2, B, K]
    TARGET_VAL_ptr,   # [B] precomputed normalized multi-step TD(lambda) return
    VALID_ptr,        # [B] FP32 0/1 mask (or dummy when HAS_VALID=False)
    SUPPORT_ptr,      # [K]
    DLOGITS_ptr,      # [2, B, K]
    LOSS_OUT_ptr,     # [1]
    QMEAN_OUT_ptr,    # [1]
    B_rows,
    K: tl.constexpr,
    v_min,
    v_max,
    bin_w,
    inv_sqrt2_sigma,
    loss_weight,
    HAS_VALID: tl.constexpr,
    OUT_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-launch fused HL-Gauss CE + dLogits for direct scalar multi-step target values."""
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    supp = tl.load(SUPPORT_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    w_v = tl.load(VALID_ptr + b).to(tl.float32) if HAS_VALID else 1.0
    y_raw = tl.load(TARGET_VAL_ptr + b).to(tl.float32)
    y = tl.minimum(tl.maximum(y_raw, v_min), v_max)

    e_lo = v_min + offs.to(tl.float32) * bin_w
    e_hi = e_lo + bin_w
    cdf_hi = tl.extra.cuda.libdevice.erf((e_hi - y) * inv_sqrt2_sigma)
    cdf_lo = tl.extra.cuda.libdevice.erf((e_lo - y) * inv_sqrt2_sigma)
    tp_raw = tl.where(mask, tl.maximum(0.5 * (cdf_hi - cdf_lo), 0.0), 0.0)
    tp = tp_raw / tl.maximum(tl.sum(tp_raw, axis=0), 1e-12)

    inv_n = 1.0 / (2.0 * B_rows)
    grad_s = inv_n * loss_weight * w_v

    z0 = tl.load(PRED_LOGITS_ptr + b * K + offs, mask=mask, other=-1e9).to(tl.float32)
    zm0 = tl.max(z0, axis=0)
    ez0 = tl.where(mask, tl.exp(z0 - zm0), 0.0)
    se0 = tl.sum(ez0, axis=0)
    p0 = ez0 / se0
    lp0 = z0 - zm0 - tl.log(se0)
    loss0 = -tl.sum(tl.where(mask, tp * lp0, 0.0), axis=0)
    qv0 = tl.sum(p0 * supp, axis=0)
    dz0 = (p0 - tp) * grad_s

    z1 = tl.load(PRED_LOGITS_ptr + (B_rows + b) * K + offs, mask=mask, other=-1e9).to(tl.float32)
    zm1 = tl.max(z1, axis=0)
    ez1 = tl.where(mask, tl.exp(z1 - zm1), 0.0)
    se1 = tl.sum(ez1, axis=0)
    p1 = ez1 / se1
    lp1 = z1 - zm1 - tl.log(se1)
    loss1 = -tl.sum(tl.where(mask, tp * lp1, 0.0), axis=0)
    qv1 = tl.sum(p1 * supp, axis=0)
    dz1 = (p1 - tp) * grad_s

    if OUT_BF16:
        tl.store(DLOGITS_ptr + b * K + offs, dz0.to(tl.bfloat16), mask=mask)
        tl.store(DLOGITS_ptr + (B_rows + b) * K + offs, dz1.to(tl.bfloat16), mask=mask)
    else:
        tl.store(DLOGITS_ptr + b * K + offs, dz0, mask=mask)
        tl.store(DLOGITS_ptr + (B_rows + b) * K + offs, dz1, mask=mask)

    tl.atomic_add(LOSS_OUT_ptr, (loss0 + loss1) * inv_n * w_v)
    tl.atomic_add(QMEAN_OUT_ptr, (qv0 + qv1) * inv_n)


# ============================================================================
# 4. FUSED RUNNING OBSERVATION NORMALIZER (Zero-Sync, Mirror-Pooled, Exact Bwd)
# ============================================================================


@triton.jit
def _rnorm_fwd_kernel(
    X_ptr,
    MEAN_ptr,
    ISTD_ptr,
    Y_ptr,
    D,
    clip_val,
    OUT_BF16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    off = row * D + offs
    x = tl.load(X_ptr + off, mask=mask, other=0.0).to(tl.float32)
    mu = tl.load(MEAN_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    istd = tl.load(ISTD_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    y = (x - mu) * istd
    y = tl.minimum(tl.maximum(y, -clip_val), clip_val)
    if OUT_BF16:
        tl.store(Y_ptr + off, y.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + off, y, mask=mask)


@triton.jit
def _rnorm_bwd_inplace_kernel(
    GX_ptr,
    XNORM_ptr,
    ISTD_ptr,
    B_rows,
    D,
    stride_gx_row,
    clip_lim,
    BLOCK_D: tl.constexpr,
):
    """Exact in-place backward through clamped running norm: GX *= istd where |x_norm| < clip_lim."""
    row = tl.program_id(0)
    b = row % B_rows
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    gx_off = row * stride_gx_row + offs
    xn_off = b * D + offs
    gx = tl.load(GX_ptr + gx_off, mask=mask, other=0.0).to(tl.float32)
    xn = tl.load(XNORM_ptr + xn_off, mask=mask, other=0.0).to(tl.float32)
    istd = tl.load(ISTD_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    keep = tl.abs(xn) < clip_lim
    out = tl.where(keep, gx * istd, 0.0)
    tl.store(GX_ptr + gx_off, out, mask=mask)


class FastRunningNorm:
    """Zero-sync, CUDA-Graph-safe per-channel running normalizer with optional mirror pooling."""

    def __init__(
        self,
        dim: int,
        *,
        device: str | torch.device = "cuda:0",
        eps: float = 1e-2,
        clip: float = 10.0,
        max_count: float = 2e8,
        sym_map: tuple[Any, Any] | None = None,
    ):
        self.dim = int(dim)
        self.device = torch.device(device)
        self.eps = float(eps)
        self.clip = float(clip)
        self.max_count = float(max_count)
        self.block_d = _next_pow2(self.dim)

        self.mean = torch.zeros((self.dim,), dtype=torch.float32, device=self.device)
        self.var = torch.ones((self.dim,), dtype=torch.float32, device=self.device)
        self.inv_std = torch.full((self.dim,), 1.0 / math.sqrt(1.0 + self.eps), dtype=torch.float32, device=self.device)
        self.count = torch.zeros((), dtype=torch.float32, device=self.device)
        self._max_count_t = torch.tensor(self.max_count, dtype=torch.float32, device=self.device)

        # Optional sagittal mirror involution for exact moment pooling!
        self.sym_perm: torch.Tensor | None = None
        self.sym_sign: torch.Tensor | None = None
        if sym_map is not None:
            self.sym_perm = torch.as_tensor(sym_map[0], dtype=torch.long, device=self.device)
            self.sym_sign = torch.as_tensor(sym_map[1], dtype=torch.float32, device=self.device)

        # Scratch for zero-sync Welford update
        self._b_mean = torch.empty((self.dim,), dtype=torch.float32, device=self.device)
        self._b_var = torch.empty((self.dim,), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Parallel Welford update (zero host sync, frozen once count >= max_count)."""
        xf = x.float()
        b = float(xf.shape[0])
        b_mean = xf.mean(dim=0)
        b_var = xf.var(dim=0, correction=0)
        active = self.count < self._max_count_t

        # Parallel Welford merge (exact even when count == 0!)
        old_c = self.count
        new_c = old_c + b
        delta = b_mean - self.mean
        w_new = b / new_c.clamp_min(1.0)
        mu_next = self.mean + delta * w_new
        m_a = self.var * old_c
        m_b = b_var * b
        m2 = m_a + m_b + (delta * delta) * (old_c * b / new_c.clamp_min(1.0))
        var_next = m2 / new_c.clamp_min(1.0)

        # Mirror moment pooling (xmimic-v4 sym.rn: exact moments of data union mirror(data))
        if self.sym_perm is not None and self.sym_sign is not None:
            mu_m = mu_next.index_select(0, self.sym_perm) * self.sym_sign
            var_m = var_next.index_select(0, self.sym_perm)
            mu_sym = 0.5 * (mu_next + mu_m)
            var_sym = 0.5 * (var_next + var_m) + 0.25 * (mu_next - mu_m).square()
            mu_next = mu_sym
            var_next = var_sym

        self.mean.copy_(torch.where(active, mu_next, self.mean))
        self.var.copy_(torch.where(active, var_next.clamp_min(0.0), self.var))
        self.count.copy_(torch.where(active, new_c, old_c))
        self.inv_std.copy_(torch.rsqrt(self.var + self.eps))

    @torch.no_grad()
    def apply_fwd(self, x: torch.Tensor, out: torch.Tensor) -> None:
        b = int(x.shape[0])
        _rnorm_fwd_kernel[(b,)](
            x,
            self.mean,
            self.inv_std,
            out,
            self.dim,
            self.clip,
            OUT_BF16=(out.dtype == torch.bfloat16),
            BLOCK_D=self.block_d,
            num_warps=_warps_for_block(self.block_d),
        )

    @torch.no_grad()
    def apply_fwd_copy(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        self.apply_fwd(x, out)
        return out

    @torch.no_grad()
    def apply_bwd_inplace(self, gx: torch.Tensor, x_norm: torch.Tensor) -> None:
        """Exact chain-rule backward for gx [B, D] or [E, B, D] given x_norm [B, D]."""
        if gx.ndim == 3:
            e_num, b_rows, d = gx.shape
        else:
            e_num, b_rows, d = 1, gx.shape[0], gx.shape[1]
        assert d == self.dim and gx.stride(-1) == 1
        _rnorm_bwd_inplace_kernel[(e_num * b_rows,)](
            gx,
            x_norm,
            self.inv_std,
            b_rows,
            d,
            gx.stride(-2),
            self.clip - 1e-3,
            BLOCK_D=self.block_d,
            num_warps=_warps_for_block(self.block_d),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "eps": self.eps,
            "clip": self.clip,
            "mean": self.mean.detach().cpu(),
            "var": self.var.detach().cpu(),
            "inv_std": self.inv_std.detach().cpu(),
            "count": float(self.count.item()),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.mean.copy_(sd["mean"].to(self.device))
        self.var.copy_(sd["var"].to(self.device))
        self.inv_std.copy_(sd["inv_std"].to(self.device))
        self.count.fill_(float(sd["count"]))


# ============================================================================
# 5. FUSED FLAT ADAM / POLAR-3 NORMUON + COSINE LR + BF16 SHADOW + ANNEAL EMA
# ============================================================================

# Polar Express optimal quintic coefficients (Amsel et al. 2025) on [1e-2, 1]
_POLAR_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
)


@triton.jit
def _bf16_lincomb_kernel(
    A_ptr, B_ptr, OUT_ptr,
    ca, cb, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    a = tl.load(A_ptr + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + offs, (ca * a + cb * b).to(tl.bfloat16), mask=m)


@triton.jit
def _normuon_prep_sym_kernel(
    G_ptr, M_ptr, UV_ptr, SQ_ptr,
    INF_ptr, GS_ptr,
    mom,
    HM: tl.constexpr,
    HK: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused (g*gs, momentum update, Nesterov, sym fold u=a+b, v=a-b, norm_sq accum) for [N, 2*HM, 2*HK]."""
    n_idx = tl.program_id(0)
    row = tl.program_id(1)
    ok = tl.load(INF_ptr) <= 0.5
    gs = tl.load(GS_ptr)
    K = 2 * HK
    mat_stride = (2 * HM) * K
    base_top = n_idx * mat_stride + row * K
    base_bot = n_idx * mat_stride + (row + HM) * K

    row_sq = 0.0
    for c0 in range(0, HK, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < HK
        ga = tl.load(G_ptr + base_top + offs, mask=m, other=0.0) * gs
        gb = tl.load(G_ptr + base_top + HK + offs, mask=m, other=0.0) * gs
        ma = tl.load(M_ptr + base_top + offs, mask=m, other=0.0)
        mb = tl.load(M_ptr + base_top + HK + offs, mask=m, other=0.0)
        ma_new = mom * ma + (1.0 - mom) * ga
        mb_new = mom * mb + (1.0 - mom) * gb
        na = ga + mom * (ma_new - ga)
        nb = gb + mom * (mb_new - gb)
        if ok:
            tl.store(M_ptr + base_top + offs, ma_new, mask=m)
            tl.store(M_ptr + base_top + HK + offs, mb_new, mask=m)
            # Mirror exact sym block [[A, B], [B, A]] into bottom half momentum!
            tl.store(M_ptr + base_bot + offs, mb_new, mask=m)
            tl.store(M_ptr + base_bot + HK + offs, ma_new, mask=m)
        u = na + nb
        v = na - nb
        row_sq += tl.sum(tl.where(m, u * u + v * v, 0.0), axis=0)
        if TALL:
            # Store transposed: [2*N, HK, HM], so (row, offs) -> (offs, row)
            uv_stride = HK * HM
            tl.store(UV_ptr + (2 * n_idx) * uv_stride + offs * HM + row, u, mask=m)
            tl.store(UV_ptr + (2 * n_idx + 1) * uv_stride + offs * HM + row, v, mask=m)
        else:
            # Store normal: [2*N, HM, HK]
            uv_stride = HM * HK
            tl.store(UV_ptr + (2 * n_idx) * uv_stride + row * HK + offs, u, mask=m)
            tl.store(UV_ptr + (2 * n_idx + 1) * uv_stride + row * HK + offs, v, mask=m)
    tl.atomic_add(SQ_ptr + n_idx, row_sq)


@triton.jit
def _normuon_norm_cast_kernel(
    UV_ptr, SQ_ptr, X_BF16_ptr,
    MAT_ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    n_idx = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    tot = 2 * MAT_ELEMS
    m = offs < tot
    sq = tl.load(SQ_ptr + n_idx)
    inv_nrm = 1.0 / (tl.maximum(tl.sqrt(sq), 1e-7) * 1.02)
    base = n_idx * tot
    val = tl.load(UV_ptr + base + offs, mask=m, other=0.0)
    tl.store(X_BF16_ptr + base + offs, (val * inv_nrm).to(tl.bfloat16), mask=m)


@triton.jit
def _normuon_rms_accum_kernel(
    X_BF16_ptr, ROW_SQ_ptr, TOT_SQ_ptr,
    HM: tl.constexpr,
    HK: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Compute exact Parseval row mean-sq = 0.25 * mean_c(u^2 + v^2) & global sum-sq per matrix."""
    n_idx = tl.program_id(0)
    row = tl.program_id(1)
    uv_stride = HM * HK
    rsq = 0.0
    for c0 in range(0, HK, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < HK
        if TALL:
            u = tl.load(X_BF16_ptr + (2 * n_idx) * uv_stride + offs * HM + row, mask=m, other=0.0).to(tl.float32)
            v = tl.load(X_BF16_ptr + (2 * n_idx + 1) * uv_stride + offs * HM + row, mask=m, other=0.0).to(tl.float32)
        else:
            u = tl.load(X_BF16_ptr + (2 * n_idx) * uv_stride + row * HK + offs, mask=m, other=0.0).to(tl.float32)
            v = tl.load(X_BF16_ptr + (2 * n_idx + 1) * uv_stride + row * HK + offs, mask=m, other=0.0).to(tl.float32)
        # oa^2 + ob^2 = 0.5*(u^2 + v^2); row has 2*HK cols, so mean = sum(oa^2 + ob^2) / (2*HK) = sum(u^2 + v^2) / (4*HK)
        rsq += tl.sum(tl.where(m, u * u + v * v, 0.0), axis=0)
    row_mean_sq = rsq * (0.25 / HK)
    tl.store(ROW_SQ_ptr + n_idx * HM + row, row_mean_sq)
    tl.atomic_add(TOT_SQ_ptr + n_idx, row_mean_sq * (1.0 / HM))


@triton.jit
def _normuon_apply_sym_kernel(
    W_ptr, X_BF16_ptr, ROW_SQ_ptr, TOT_SQ_ptr,
    INF_ptr, LR_ptr,
    ratio,
    HM: tl.constexpr,
    HK: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused sym unfold oa=0.5*(u+v), ob=0.5*(u-v) + NorMuon RMS equalization + in-place W update."""
    n_idx = tl.program_id(0)
    row = tl.program_id(1)
    if tl.load(INF_ptr) > 0.5:
        return
    step_scale = tl.load(LR_ptr) * ratio
    rms_row = tl.sqrt(tl.load(ROW_SQ_ptr + n_idx * HM + row) + 1e-12)
    rms_all = tl.sqrt(tl.load(TOT_SQ_ptr + n_idx) + 1e-12)
    eff_s = step_scale * (rms_all / rms_row) * 0.5  # 0.5 folded from oa=0.5*(u+v)!

    K = 2 * HK
    mat_stride = (2 * HM) * K
    base_top = n_idx * mat_stride + row * K
    base_bot = n_idx * mat_stride + (row + HM) * K
    uv_stride = HM * HK

    for c0 in range(0, HK, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < HK
        if TALL:
            u = tl.load(X_BF16_ptr + (2 * n_idx) * uv_stride + offs * HM + row, mask=m, other=0.0).to(tl.float32)
            v = tl.load(X_BF16_ptr + (2 * n_idx + 1) * uv_stride + offs * HM + row, mask=m, other=0.0).to(tl.float32)
        else:
            u = tl.load(X_BF16_ptr + (2 * n_idx) * uv_stride + row * HK + offs, mask=m, other=0.0).to(tl.float32)
            v = tl.load(X_BF16_ptr + (2 * n_idx + 1) * uv_stride + row * HK + offs, mask=m, other=0.0).to(tl.float32)
        da = eff_s * (u + v)
        db = eff_s * (u - v)
        wa = tl.load(W_ptr + base_top + offs, mask=m, other=0.0) - da
        wb = tl.load(W_ptr + base_top + HK + offs, mask=m, other=0.0) - db
        tl.store(W_ptr + base_top + offs, wa, mask=m)
        tl.store(W_ptr + base_top + HK + offs, wb, mask=m)
        # Mirror bottom half [[B, A]]!
        tl.store(W_ptr + base_bot + offs, wb, mask=m)
        tl.store(W_ptr + base_bot + HK + offs, wa, mask=m)


@torch.no_grad()
def _polar_ns_batched(g_stack: torch.Tensor, steps: int = 3, eps: float = 1e-7) -> torch.Tensor:
    """Polar Express 3-step Newton-Schulz in BF16 on batched matrices [N, M, K]."""
    x = g_stack.to(torch.bfloat16)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.transpose(-1, -2).contiguous()
    nrm = torch.linalg.vector_norm(x.float(), dim=(-2, -1), keepdim=True).clamp_min(eps) * 1.02
    x = (x.float() / nrm).to(torch.bfloat16)
    coeffs = _POLAR_COEFFS[:steps]
    for idx_s, (a, b, c) in enumerate(coeffs):
        if idx_s < len(coeffs) - 1:
            a, b, c = a / 1.01, b / (1.01**3), c / (1.01**5)
        a_mat = torch.bmm(x, x.transpose(-1, -2))  # BF16 tensor core!
        aa = torch.bmm(a_mat, a_mat)
        b_mat = (b * a_mat.float() + c * aa.float()).to(torch.bfloat16)
        bx = torch.bmm(b_mat, x)
        x = (a * x.float() + bx.float()).to(torch.bfloat16)
    return x.transpose(-1, -2).contiguous() if tall else x


@torch.no_grad()
def _polar_ns_sym(g_stack: torch.Tensor, steps: int = 3, eps: float = 1e-7) -> torch.Tensor:
    """Exact block-circulant Polar Express NS for half-swap tied matrices [[A, B], [B, A]] (75% fewer FLOPs!)."""
    n, m, k = g_stack.shape
    hm, hk = m // 2, k // 2
    top = g_stack[:, :hm, :].float()
    a, b = top[:, :, :hk], top[:, :, hk:]
    uv = torch.stack((a + b, a - b), dim=1)  # [N, 2, hm, hk]
    tall = hm > hk
    if tall:
        uv = uv.transpose(-1, -2).contiguous()
    # Joint Frobenius norm across (a+b, a-b) = sqrt(2) * ||G||_F -> exact spectral normalization!
    nrm = torch.linalg.vector_norm(uv, dim=(-3, -2, -1), keepdim=True).clamp_min(eps) * 1.02
    x = (uv / nrm).to(torch.bfloat16).reshape(n * 2, uv.shape[-2], uv.shape[-1])
    coeffs = _POLAR_COEFFS[:steps]
    for idx_s, (ca, cb, cc) in enumerate(coeffs):
        if idx_s < len(coeffs) - 1:
            ca, cb, cc = ca / 1.01, cb / (1.01**3), cc / (1.01**5)
        a_mat = torch.bmm(x, x.transpose(-1, -2))
        aa = torch.bmm(a_mat, a_mat)
        b_mat = (cb * a_mat.float() + cc * aa.float()).to(torch.bfloat16)
        bx = torch.bmm(b_mat, x)
        x = (ca * x.float() + bx.float()).to(torch.bfloat16)
    if tall:
        x = x.transpose(-1, -2)
    x = x.reshape(n, 2, hm, hk).float()
    u, v = x[:, 0], x[:, 1]
    oa = 0.5 * (u + v)
    ob = 0.5 * (u - v)
    top_out = torch.cat((oa, ob), dim=-1)
    bot_out = torch.cat((ob, oa), dim=-1)
    return torch.cat((top_out, bot_out), dim=-2)


@triton.jit
def _compute_lr_gscale_kernel(
    STEP_ptr,
    GNORM_SQ_ptr,
    LR_MULT_ptr,
    LR_OUT_ptr,
    GSCALE_OUT_ptr,
    lr_init,
    lr_peak,
    lr_end,
    warmup_steps,
    decay_steps,
    max_norm,
):
    step_i = tl.load(STEP_ptr)
    if warmup_steps > 0 and step_i < warmup_steps:
        frac = (step_i + 1).to(tl.float32) / warmup_steps
        lr = lr_init + (lr_peak - lr_init) * frac
    elif decay_steps <= warmup_steps:
        lr = lr_peak
    else:
        prog = (step_i - warmup_steps).to(tl.float32) / (decay_steps - warmup_steps)
        prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
        lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))
    lr = lr * tl.load(LR_MULT_ptr)
    g_scale = 1.0
    if max_norm > 0.0:
        gn = tl.sqrt(tl.load(GNORM_SQ_ptr))
        if gn > max_norm:
            g_scale = max_norm / (gn + 1e-6)
    tl.store(LR_OUT_ptr, lr)
    tl.store(GSCALE_OUT_ptr, g_scale)


@triton.jit
def _grad_norm_sq_kernel(G_ptr, OUT_ptr, N, NUM_BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    stride = NUM_BLOCKS * BLOCK
    base = pid * BLOCK + tl.arange(0, BLOCK)
    # Grid-stride accumulation in registers -> only NUM_BLOCKS (256) global atomics!
    idx = base
    while tl.min(idx, axis=0) < N:
        mask = idx < N
        g = tl.load(G_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += g * g
        idx += stride
    tl.atomic_add(OUT_ptr, tl.sum(acc, axis=0))


@triton.jit
def _flat_adam_step_kernel(
    W_ptr,
    G_ptr,
    M_ptr,
    V_ptr,
    MUON_MASK_ptr,  # [N] uint8 (1 = handled by NorMuon, skip Adam!)
    STEP_ptr,       # [1] int32 (0-based before increment -> step = cur + 1)
    GNORM_SQ_ptr,   # [1] float32 (sum of g^2)
    FOUND_INF_ptr,  # [1] float32 (>0.5 skips update)
    LR_MULT_ptr,    # [1] float32 dynamic device multiplier (default 1.0)
    N,
    lr_init,
    lr_peak,
    lr_end,
    warmup_steps,
    decay_steps,
    beta1,
    beta2,
    eps,
    max_norm,       # <= 0 disables clipping
    HAS_MUON: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    if HAS_MUON:
        is_m = tl.load(MUON_MASK_ptr + offs, mask=mask, other=1)
        mask = mask & (is_m == 0)

    found_inf = tl.load(FOUND_INF_ptr)
    if found_inf > 0.5:
        return

    step_i = tl.load(STEP_ptr)
    t = (step_i + 1).to(tl.float32)

    # Device-side warmup + cosine LR schedule matching build_lr_lambda()
    if warmup_steps > 0 and step_i < warmup_steps:
        frac = (step_i + 1).to(tl.float32) / warmup_steps
        lr = lr_init + (lr_peak - lr_init) * frac
    elif decay_steps <= warmup_steps:
        lr = lr_peak
    else:
        prog = (step_i - warmup_steps).to(tl.float32) / (decay_steps - warmup_steps)
        prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
        cos_v = 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))
        lr = lr_end + (lr_peak - lr_end) * cos_v
    lr = lr * tl.load(LR_MULT_ptr)

    g_scale = 1.0
    if max_norm > 0.0:
        gn = tl.sqrt(tl.load(GNORM_SQ_ptr))
        if gn > max_norm:
            g_scale = max_norm / (gn + 1e-6)

    bc1 = 1.0 - tl.extra.cuda.libdevice.pow(beta1, t)
    bc2 = 1.0 - tl.extra.cuda.libdevice.pow(beta2, t)
    step_size = lr / bc1
    inv_sqrt_bc2 = tl.rsqrt(bc2)

    w = tl.load(W_ptr + offs, mask=mask, other=0.0)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0) * g_scale
    m = tl.load(M_ptr + offs, mask=mask, other=0.0)
    v = tl.load(V_ptr + offs, mask=mask, other=0.0)

    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    w = w - step_size * m / (tl.sqrt(v) * inv_sqrt_bc2 + eps)

    tl.store(M_ptr + offs, m, mask=mask)
    tl.store(V_ptr + offs, v, mask=mask)
    tl.store(W_ptr + offs, w, mask=mask)


@triton.jit
def _flat_bf16_and_polyak_kernel(
    W_ptr,
    W_BF16_ptr,
    TGT_ptr,
    TGT_BF16_ptr,
    STEP_ptr,
    N,
    tau,
    tau_start,
    ema_ramp_steps,
    HAS_TGT: tl.constexpr,
    ANNEAL_EMA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    w = tl.load(W_ptr + offs, mask=mask, other=0.0)
    tl.store(W_BF16_ptr + offs, w.to(tl.bfloat16), mask=mask)
    if HAS_TGT:
        if ANNEAL_EMA:
            step_i = tl.load(STEP_ptr)
            sf = step_i.to(tl.float32)
            frac = tl.minimum(tl.maximum((sf - 1.0) / ema_ramp_steps, 0.0), 1.0)
            d_tgt = (1.0 - tau_start) + ((1.0 - tau) - (1.0 - tau_start)) * frac
            d_wu = sf / (sf + 7.0)
            tau_eff = 1.0 - tl.minimum(d_tgt, d_wu)
        else:
            tau_eff = tau
        t = tl.load(TGT_ptr + offs, mask=mask, other=0.0)
        t_new = t + tau_eff * (w - t)
        tl.store(TGT_ptr + offs, t_new, mask=mask)
        tl.store(TGT_BF16_ptr + offs, t_new.to(tl.bfloat16), mask=mask)


# ============================================================================
# PYTHON WRAPPERS (Clean, Zero-Allocation, Graph-Capturable!)
# ============================================================================


def unit_ln_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    y_out: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    *,
    eps: float = 1e-5,
    act_silu: bool = False,
    res: torch.Tensor | None = None,
) -> None:
    """x: [E, B, D] or [B, D]; w, b: [E, D] or [D]."""
    if x.ndim == 3:
        e_num, b_rows, d = x.shape
    else:
        e_num, b_rows, d = 1, x.shape[0], x.shape[1]
    block_d = _next_pow2(d)
    _unit_ln_fwd_kernel[(e_num * b_rows,)](
        x,
        w,
        b,
        res if res is not None else x,
        y_out,
        mean_out,
        rstd_out,
        b_rows,
        d,
        eps,
        ACT_SILU=act_silu,
        ADD_RES=res is not None,
        OUT_BF16=(y_out.dtype == torch.bfloat16),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_ln_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    gx_out: torch.Tensor,
    dw_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    *,
    act_silu: bool = False,
) -> None:
    if x.ndim == 3:
        e_num, b_rows, d = x.shape
    else:
        e_num, b_rows, d = 1, x.shape[0], x.shape[1]
    do_dw = dw_out is not None and db_out is not None
    rows_per_cta = 16 if do_dw else 4
    chunks = triton.cdiv(b_rows, rows_per_cta)
    block_d = _next_pow2(d)
    _unit_ln_bwd_kernel[(e_num * chunks,)](
        gy,
        x,
        w,
        b,
        mean,
        rstd,
        gx_out,
        dw_out if do_dw else w,
        db_out if do_dw else b,
        b_rows,
        d,
        ACT_SILU=act_silu,
        DO_DW=do_dw,
        OUT_BF16=(gx_out.dtype == torch.bfloat16),
        ROWS_PER_CTA=rows_per_cta,
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_ln_jvp_fwd(
    x: torch.Tensor,
    tx: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    y_out: torch.Tensor,
    ty_out: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    *,
    eps: float = 1e-5,
    act_silu: bool = False,
    res: torch.Tensor | None = None,
    tres: torch.Tensor | None = None,
) -> None:
    e_num, b_rows, d = x.shape
    block_d = _next_pow2(d)
    add_res = res is not None and tres is not None
    _unit_ln_jvp_fwd_kernel[(e_num * b_rows,)](
        x,
        tx,
        w,
        b,
        res if add_res else x,
        tres if add_res else tx,
        y_out,
        ty_out,
        mean_out,
        rstd_out,
        b_rows,
        d,
        x.stride(0),
        y_out.stride(0),
        res.stride(0) if add_res else x.stride(0),
        eps,
        ACT_SILU=act_silu,
        ADD_RES=add_res,
        OUT_BF16=(y_out.dtype == torch.bfloat16),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_ln_jvp_bwd(
    gy: torch.Tensor,
    gty: torch.Tensor,
    x: torch.Tensor,
    tx: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    gx_out: torch.Tensor,
    gtx_out: torch.Tensor,
    dw_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    *,
    act_silu: bool = False,
) -> None:
    e_num, b_rows, d = x.shape
    do_dw = dw_out is not None and db_out is not None
    rows_per_cta = 16 if do_dw else 4
    chunks = triton.cdiv(b_rows, rows_per_cta)
    block_d = _next_pow2(d)
    _unit_ln_jvp_bwd_kernel[(e_num * chunks,)](
        gy,
        gty,
        x,
        tx,
        w,
        b,
        mean,
        rstd,
        gx_out,
        gtx_out,
        dw_out if do_dw else w,
        db_out if do_dw else b,
        b_rows,
        d,
        gy.stride(0),
        x.stride(0),
        gx_out.stride(0),
        ACT_SILU=act_silu,
        DO_DW=do_dw,
        OUT_BF16=(gx_out.dtype == torch.bfloat16),
        ROWS_PER_CTA=rows_per_cta,
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_rms_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    y_out: torch.Tensor,
    rrms_out: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    if x.ndim == 3:
        e_num, b_rows, d = x.shape
    else:
        e_num, b_rows, d = 1, x.shape[0], x.shape[1]
    block_d = _next_pow2(d)
    _unit_rms_fwd_kernel[(e_num * b_rows,)](
        x,
        w,
        y_out,
        rrms_out,
        b_rows,
        d,
        eps,
        OUT_BF16=(y_out.dtype == torch.bfloat16),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_rms_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    rrms: torch.Tensor,
    gx_out: torch.Tensor,
    dw_out: torch.Tensor | None = None,
) -> None:
    if x.ndim == 3:
        e_num, b_rows, d = x.shape
    else:
        e_num, b_rows, d = 1, x.shape[0], x.shape[1]
    do_dw = dw_out is not None
    rows_per_cta = 16 if do_dw else 4
    chunks = triton.cdiv(b_rows, rows_per_cta)
    block_d = _next_pow2(d)
    _unit_rms_bwd_kernel[(e_num * chunks,)](
        gy,
        x,
        w,
        rrms,
        gx_out,
        dw_out if do_dw else w,
        b_rows,
        d,
        DO_DW=do_dw,
        OUT_BF16=(gx_out.dtype == torch.bfloat16),
        ROWS_PER_CTA=rows_per_cta,
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_rms_jvp_fwd(
    x: torch.Tensor,
    tx: torch.Tensor,
    w: torch.Tensor,
    y_out: torch.Tensor,
    ty_out: torch.Tensor,
    rrms_out: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    e_num, b_rows, d = x.shape
    block_d = _next_pow2(d)
    _unit_rms_jvp_fwd_kernel[(e_num * b_rows,)](
        x,
        tx,
        w,
        y_out,
        ty_out,
        rrms_out,
        b_rows,
        d,
        x.stride(0),
        y_out.stride(0),
        eps,
        OUT_BF16=(y_out.dtype == torch.bfloat16),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_rms_jvp_bwd(
    gy: torch.Tensor,
    gty: torch.Tensor,
    x: torch.Tensor,
    tx: torch.Tensor,
    w: torch.Tensor,
    rrms: torch.Tensor,
    gx_out: torch.Tensor,
    gtx_out: torch.Tensor,
    dw_out: torch.Tensor | None = None,
) -> None:
    e_num, b_rows, d = x.shape
    do_dw = dw_out is not None
    rows_per_cta = 16 if do_dw else 4
    chunks = triton.cdiv(b_rows, rows_per_cta)
    block_d = _next_pow2(d)
    _unit_rms_jvp_bwd_kernel[(e_num * chunks,)](
        gy,
        gty,
        x,
        tx,
        w,
        rrms,
        gx_out,
        gtx_out,
        dw_out if do_dw else w,
        b_rows,
        d,
        gy.stride(0),
        x.stride(0),
        gx_out.stride(0),
        DO_DW=do_dw,
        OUT_BF16=(gx_out.dtype == torch.bfloat16),
        ROWS_PER_CTA=rows_per_cta,
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def c51_td_loss_and_dlogits(
    next_logits: torch.Tensor,
    pred_logits: torch.Tensor,
    reward: torch.Tensor,
    done: torch.Tensor,
    trunc_boot: torch.Tensor,
    actor_entropy: torch.Tensor,
    inv_rew_denom: torch.Tensor,
    support: torch.Tensor,
    targ_probs_buf: torch.Tensor,
    dlogits_out: torch.Tensor,
    loss_out: torch.Tensor,
    qmean_out: torch.Tensor,
    *,
    gamma: float,
    v_min: float,
    v_max: float,
) -> None:
    _, b_rows, k = pred_logits.shape
    block_k = max(64, int(triton.next_power_of_2(k)))
    delta_z = (v_max - v_min) / float(k - 1)
    targ_probs_buf.zero_()
    loss_out.zero_()
    qmean_out.zero_()
    _c51_td_project_kernel[(b_rows,)](
        next_logits,
        reward,
        done,
        trunc_boot,
        actor_entropy,
        inv_rew_denom,
        support,
        targ_probs_buf,
        b_rows,
        K=k,
        gamma=float(gamma),
        v_min=float(v_min),
        v_max=float(v_max),
        delta_z=float(delta_z),
        BLOCK_K=block_k,
        num_warps=4,
    )
    _c51_ce_dlogits_kernel[(2 * b_rows,)](
        pred_logits,
        targ_probs_buf,
        support,
        dlogits_out,
        loss_out,
        qmean_out,
        b_rows,
        K=k,
        OUT_BF16=(dlogits_out.dtype == torch.bfloat16),
        BLOCK_K=block_k,
        num_warps=4,
    )


def hlg_td_loss_and_dlogits(
    next_logits: torch.Tensor,
    pred_logits: torch.Tensor,
    reward: torch.Tensor,
    done: torch.Tensor,
    trunc_boot: torch.Tensor,
    actor_entropy: torch.Tensor,
    inv_rew_denom: torch.Tensor,
    support: torch.Tensor,
    dlogits_out: torch.Tensor,
    loss_out: torch.Tensor,
    qmean_out: torch.Tensor,
    *,
    gamma: float,
    v_min: float,
    v_max: float,
    sigma_ratio: float = 0.75,
    loss_weight: float = 1.0,
    gamma_n: torch.Tensor | None = None,
    td_abs_out: torch.Tensor | None = None,
) -> None:
    """Single-launch fused HL-Gauss TD target + CE loss + dLogits (ZERO scatter atomics!)."""
    _, b_rows, k = pred_logits.shape
    block_k = max(64, int(triton.next_power_of_2(k)))
    bin_w = (v_max - v_min) / float(k)
    sigma = float(sigma_ratio) * bin_w
    inv_s2 = 1.0 / (math.sqrt(2.0) * sigma)
    loss_out.zero_()
    qmean_out.zero_()
    _hlg_td_ce_dlogits_kernel[(b_rows,)](
        next_logits,
        pred_logits,
        reward,
        done,
        trunc_boot,
        actor_entropy,
        inv_rew_denom,
        support,
        gamma_n if gamma_n is not None else reward,
        dlogits_out,
        loss_out,
        qmean_out,
        td_abs_out if td_abs_out is not None else reward,
        b_rows,
        K=k,
        gamma=float(gamma),
        v_min=float(v_min),
        v_max=float(v_max),
        bin_w=float(bin_w),
        inv_sqrt2_sigma=float(inv_s2),
        loss_weight=float(loss_weight),
        OUT_BF16=(dlogits_out.dtype == torch.bfloat16),
        USE_GAMMA_N=(gamma_n is not None),
        WRITE_TD_ABS=(td_abs_out is not None),
        BLOCK_K=block_k,
        num_warps=4,
    )


def hlg_target_val_loss_and_dlogits(
    pred_logits: torch.Tensor,
    target_vals: torch.Tensor,
    support: torch.Tensor,
    dlogits_out: torch.Tensor,
    loss_out: torch.Tensor,
    qmean_out: torch.Tensor,
    *,
    v_min: float,
    v_max: float,
    sigma_ratio: float = 0.75,
    loss_weight: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> None:
    """Single-launch fused HL-Gauss CE + dLogits for direct scalar multi-step TD(lambda) targets."""
    _, b_rows, k = pred_logits.shape
    block_k = max(64, int(triton.next_power_of_2(k)))
    bin_w = (v_max - v_min) / float(k)
    sigma = float(sigma_ratio) * bin_w
    inv_s2 = 1.0 / (math.sqrt(2.0) * sigma)
    loss_out.zero_()
    qmean_out.zero_()
    _hlg_target_val_ce_dlogits_kernel[(b_rows,)](
        pred_logits,
        target_vals,
        valid_mask if valid_mask is not None else target_vals,
        support,
        dlogits_out,
        loss_out,
        qmean_out,
        b_rows,
        K=k,
        v_min=float(v_min),
        v_max=float(v_max),
        bin_w=float(bin_w),
        inv_sqrt2_sigma=float(inv_s2),
        loss_weight=float(loss_weight),
        HAS_VALID=(valid_mask is not None),
        OUT_BF16=(dlogits_out.dtype == torch.bfloat16),
        BLOCK_K=block_k,
        num_warps=4,
    )


def c51_val_and_dlogits(
    logits: torch.Tensor,
    support: torch.Tensor,
    v_out: torch.Tensor,
    dlogits_out: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
    const_scale: float = 1.0,
) -> None:
    e_num, b_rows, k = logits.shape
    block_k = max(64, int(triton.next_power_of_2(k)))
    _c51_val_dlogits_kernel[(e_num * b_rows,)](
        logits,
        support,
        v_out,
        dlogits_out,
        scale if scale is not None else v_out,
        HAS_SCALE=(scale is not None),
        CONST_SCALE=float(const_scale),
        K=k,
        OUT_BF16=(dlogits_out.dtype == torch.bfloat16),
        BLOCK_K=block_k,
        num_warps=4,
    )


def c51_jvp_bwd(
    logits: torch.Tensor,
    tlogits: torch.Tensor,
    support: torch.Tensor,
    gz_out: torch.Tensor,
    gtz_out: torch.Tensor,
) -> None:
    e_num, b_rows, k = logits.shape
    block_k = max(64, int(triton.next_power_of_2(k)))
    _c51_jvp_bwd_kernel[(e_num * b_rows,)](
        logits,
        tlogits,
        support,
        gz_out,
        gtz_out,
        b_rows,
        logits.stride(0),
        gz_out.stride(0),
        K=k,
        OUT_BF16=(gz_out.dtype == torch.bfloat16),
        BLOCK_K=block_k,
        num_warps=4,
    )


# ============================================================================
# 5. FLAT PARAMETER PACK + FUSED ADAM + RENORM + BF16 SHADOW + POLYAK EMA
# ============================================================================


class FlatGSACPack:
    """Contiguous FP32 master + BF16 shadow + FP32 Adam + optional Polyak target pack.

    Every slice is 16-element aligned for Tensor Core vectorization. Supports 100% zero-sync
    CUDA-Graph-capturable Adam step + cosine LR + grad clip + hyperspherical renorm +
    BF16 shadow refresh + Polyak EMA update.
    """

    def __init__(
        self,
        params: list[torch.nn.Parameter],
        *,
        target_params: list[torch.nn.Parameter] | None = None,
        renorm_fn: Any | None = None,
        lr_init: float = 3e-4,
        lr_peak: float = 3e-4,
        lr_end: float = 2e-5,
        warmup_steps: int = 0,
        decay_steps: int = 200000,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_norm: float = 0.0,
        tau: float = 0.0,
        tau_start: float | None = None,
        ema_ramp_steps: int = 0,
        opt_type: str = "adam",
        muon_indices: list[int] | None = None,
        muon_momentum: float = 0.95,
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        muon_sym_block: bool = False,
        sym_proj: Any | None = None,
    ):
        assert len(params) > 0
        assert opt_type in ("adam", "normuon"), f"unknown opt_type={opt_type}"
        dev = params[0].device
        self.device = dev
        self.renorm_fn = renorm_fn
        self.sym_proj = sym_proj
        self.lr_init = float(lr_init)
        self.lr_peak = float(lr_peak)
        self.lr_end = float(lr_end)
        self.warmup_steps = int(warmup_steps)
        self.decay_steps = int(decay_steps)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.max_norm = float(max_norm)
        self.tau = float(tau)
        self.tau_start = float(tau_start) if tau_start is not None else float(tau)
        self.ema_ramp_steps = int(ema_ramp_steps)
        self.anneal_ema = (tau_start is not None) and (int(ema_ramp_steps) > 0)
        self.opt_type = str(opt_type)
        self.muon_momentum = float(muon_momentum)
        self.muon_lr_mult = float(muon_lr_mult)
        self.muon_steps = max(1, min(int(muon_steps), 3))
        self.muon_sym_block = bool(muon_sym_block)
        self.has_target = target_params is not None and len(target_params) == len(params)

        # Compute 16-aligned offsets
        offsets: list[tuple[int, int, tuple[int, ...]]] = []
        total = 0
        for p in params:
            n = p.numel()
            offsets.append((total, total + n, tuple(p.shape)))
            total = ((total + n + 15) // 16) * 16
        self.total = total
        self.offsets = offsets

        self.w_fp32 = torch.zeros((total,), dtype=torch.float32, device=dev)
        self.w_bf16 = torch.zeros((total,), dtype=torch.bfloat16, device=dev)
        self.g_fp32 = torch.zeros((total,), dtype=torch.float32, device=dev)
        self.m_fp32 = torch.zeros((total,), dtype=torch.float32, device=dev)
        self.v_fp32 = torch.zeros((total,), dtype=torch.float32, device=dev)

        if self.has_target:
            self.tgt_fp32 = torch.zeros((total,), dtype=torch.float32, device=dev)
            self.tgt_bf16 = torch.zeros((total,), dtype=torch.bfloat16, device=dev)
        else:
            self.tgt_fp32 = self.w_fp32
            self.tgt_bf16 = self.w_bf16

        self.step_t = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.gnorm_sq_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.zero_inf_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.one_mult_t = torch.ones((1,), dtype=torch.float32, device=dev)
        self.lr_cur_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.gscale_cur_t = torch.ones((1,), dtype=torch.float32, device=dev)

        # Build NorMuon element mask and shape-grouped view list (2D [M, N] or 3D [E, M, N])
        self.muon_mask_t = torch.zeros((total,), dtype=torch.uint8, device=dev)
        self._muon_groups: list[tuple[tuple[int, int], list[int]]] = []
        self.has_muon = (self.opt_type == "normuon") and bool(muon_indices)
        if self.has_muon and muon_indices:
            by_shape: dict[tuple[int, int], list[int]] = {}
            for idx_p in muon_indices:
                s, e, shp = offsets[idx_p]
                assert len(shp) in (2, 3), f"NorMuon param must be 2D/3D, got {shp}"
                self.muon_mask_t[s:e].fill_(1)
                mn = (int(shp[-2]), int(shp[-1]))
                by_shape.setdefault(mn, []).append(idx_p)
            self._muon_groups = list(by_shape.items())

        # Rebind module parameters to contiguous views inside w_fp32 / tgt_fp32!
        self.param_views_fp32: list[torch.Tensor] = []
        self.param_views_bf16: list[torch.Tensor] = []
        self.grad_views_fp32: list[torch.Tensor] = []
        self.mom_views_fp32: list[torch.Tensor] = []
        self.tgt_views_fp32: list[torch.Tensor] = []
        self.tgt_views_bf16: list[torch.Tensor] = []

        with torch.no_grad():
            for i, (p, (s, e, shp)) in enumerate(zip(params, offsets, strict=True)):
                view_w = self.w_fp32[s:e].view(shp)
                view_w.copy_(p.data.float())
                p.data = view_w
                self.param_views_fp32.append(view_w)
                self.param_views_bf16.append(self.w_bf16[s:e].view(shp))
                self.grad_views_fp32.append(self.g_fp32[s:e].view(shp))
                self.mom_views_fp32.append(self.m_fp32[s:e].view(shp))

                if self.has_target:
                    assert target_params is not None
                    tp = target_params[i]
                    view_t = self.tgt_fp32[s:e].view(shp)
                    view_t.copy_(tp.data.float())
                    tp.data = view_t
                    self.tgt_views_fp32.append(view_t)
                    self.tgt_views_bf16.append(self.tgt_bf16[s:e].view(shp))

            # Apply exact init mirror projection if symmetry is enabled (and sync target!)
            if self.sym_proj is not None:
                self.sym_proj.project_init(self.w_fp32)
                if self.has_target:
                    self.tgt_fp32.copy_(self.w_fp32)
            self.sync_bf16_shadows()

    @torch.no_grad()
    def zero_grad(self) -> None:
        self.g_fp32.zero_()

    @torch.no_grad()
    def sync_bf16_shadows(self) -> None:
        self.w_bf16.copy_(self.w_fp32)
        if self.has_target:
            self.tgt_bf16.copy_(self.tgt_fp32)

    @torch.no_grad()
    def _step_normuon_groups(
        self, inf_t: torch.Tensor, lr_scale: float = 1.0, lr_mult_t: torch.Tensor | None = None
    ) -> None:
        """Polar-3/2 NorMuon update for grouped 2D/3D hidden matrices (zero host sync!)."""
        lrs = float(lr_scale)
        mult_t = lr_mult_t if lr_mult_t is not None else self.one_mult_t
        _compute_lr_gscale_kernel[(1,)](
            self.step_t,
            self.gnorm_sq_t,
            mult_t,
            self.lr_cur_t,
            self.gscale_cur_t,
            self.lr_init * lrs,
            self.lr_peak * lrs,
            self.lr_end * lrs,
            self.warmup_steps,
            self.decay_steps,
            self.max_norm,
            num_warps=1,
        )
        ok = (inf_t[0] <= 0.5)
        lr_s = self.lr_cur_t[0]
        gs = self.gscale_cur_t[0]
        mom = self.muon_momentum

        for (m_dim, n_dim), idx_list in self._muon_groups:
            use_sym_ns = (
                self.muon_sym_block
                and (m_dim % 2 == 0)
                and (n_dim % 2 == 0)
                and (max(m_dim, n_dim) >= 512)
            )
            if use_sym_ns and self._step_normuon_sym_fused(m_dim, n_dim, idx_list, inf_t):
                continue

            nests: list[torch.Tensor] = []
            slices: list[tuple[int, int, int]] = []  # (idx_p, start_batch, count)
            cur_b = 0
            for idx_p in idx_list:
                g = self.grad_views_fp32[idx_p] * gs
                m_buf = self.mom_views_fp32[idx_p]
                m_new = mom * m_buf + (1.0 - mom) * g
                nest = g + mom * (m_new - g)
                m_buf.copy_(torch.where(ok, m_new, m_buf))
                if g.ndim == 2:
                    nests.append(nest.unsqueeze(0))
                    slices.append((idx_p, cur_b, 1))
                    cur_b += 1
                else:
                    cnt = int(g.shape[0])
                    nests.append(nest)
                    slices.append((idx_p, cur_b, cnt))
                    cur_b += cnt

            stack = torch.cat(nests, dim=0)  # [N_tot, M, N]
            use_sym_ns = (
                self.muon_sym_block
                and (m_dim % 2 == 0)
                and (n_dim % 2 == 0)
                and (max(m_dim, n_dim) >= 512)
            )
            upd = (
                _polar_ns_sym(stack, steps=self.muon_steps)
                if use_sym_ns
                else _polar_ns_batched(stack, steps=self.muon_steps).float()
            )
            # NorMuon per-output-neuron (per-row in PyTorch [out, in]) RMS equalization
            rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
            rms_all = torch.sqrt(upd.square().mean(dim=(-2, -1), keepdim=True) + 1e-12)
            upd = upd * (rms_all / rms_row)

            ratio = 0.2 * math.sqrt(float(max(m_dim, n_dim))) * self.muon_lr_mult
            step_scale = lr_s * ratio
            for idx_p, sb, cnt in slices:
                w = self.param_views_fp32[idx_p]
                u_slice = upd[sb] if cnt == 1 and w.ndim == 2 else upd[sb : sb + cnt]
                w_new = w - step_scale * u_slice
                w.copy_(torch.where(ok, w_new, w))

    @torch.no_grad()
    def _step_normuon_sym_fused(
        self, m_dim: int, n_dim: int, idx_list: list[int], inf_t: torch.Tensor
    ) -> bool:
        """Ultra-fast fused Triton + BF16 Tensor-Core Polar-NS NorMuon for sym-tied matrices (~4x faster!)."""
        dev = self.device
        hm, hk = m_dim // 2, n_dim // 2
        tall = hm > hk
        r_dim, c_dim = (hk, hm) if tall else (hm, hk)
        key = (m_dim, n_dim, tuple(idx_list))
        if not hasattr(self, "_muon_sym_cache"):
            self._muon_sym_cache: dict[Any, dict[str, Any]] = {}
        cache = self._muon_sym_cache.get(key)
        if cache is None:
            n_tot = sum(1 if self.grad_views_fp32[i].ndim == 2 else int(self.grad_views_fp32[i].shape[0]) for i in idx_list)
            cache = {
                "n_tot": n_tot,
                "uv_fp32": torch.empty((2 * n_tot, r_dim, c_dim), dtype=torch.float32, device=dev),
                "x_bf16": torch.empty((2 * n_tot, r_dim, c_dim), dtype=torch.bfloat16, device=dev),
                "x_bf16_2": torch.empty((2 * n_tot, r_dim, c_dim), dtype=torch.bfloat16, device=dev),
                "a_mat": torch.empty((2 * n_tot, r_dim, r_dim), dtype=torch.bfloat16, device=dev),
                "aa_mat": torch.empty((2 * n_tot, r_dim, r_dim), dtype=torch.bfloat16, device=dev),
                "b_mat": torch.empty((2 * n_tot, r_dim, r_dim), dtype=torch.bfloat16, device=dev),
                "bx_mat": torch.empty((2 * n_tot, r_dim, c_dim), dtype=torch.bfloat16, device=dev),
                "sq": torch.empty((n_tot,), dtype=torch.float32, device=dev),
                "row_sq": torch.empty((n_tot, hm), dtype=torch.float32, device=dev),
                "tot_sq": torch.empty((n_tot,), dtype=torch.float32, device=dev),
            }
            self._muon_sym_cache[key] = cache

        n_tot = cache["n_tot"]
        uv_fp32 = cache["uv_fp32"]
        x_cur = cache["x_bf16"]
        x_alt = cache["x_bf16_2"]
        a_mat = cache["a_mat"]
        aa_mat = cache["aa_mat"]
        b_mat = cache["b_mat"]
        bx_mat = cache["bx_mat"]
        sq = cache["sq"]
        row_sq = cache["row_sq"]
        tot_sq = cache["tot_sq"]

        sq.zero_()
        block_c = min(256, triton.next_power_of_2(hk))
        cur_n = 0
        slices: list[tuple[int, int, int]] = []
        for idx_p in idx_list:
            g = self.grad_views_fp32[idx_p]
            m_buf = self.mom_views_fp32[idx_p]
            cnt = 1 if g.ndim == 2 else int(g.shape[0])
            _normuon_prep_sym_kernel[(cnt, hm)](
                g, m_buf, uv_fp32[2 * cur_n :], sq[cur_n:],
                inf_t, self.gscale_cur_t,
                self.muon_momentum,
                HM=hm, HK=hk, TALL=tall, BLOCK_C=block_c,
                num_warps=4,
            )
            slices.append((idx_p, cur_n, cnt))
            cur_n += cnt

        mat_elems = r_dim * c_dim
        blk_n = 1024
        _normuon_norm_cast_kernel[(n_tot, triton.cdiv(2 * mat_elems, blk_n))](
            uv_fp32, sq, x_cur, MAT_ELEMS=mat_elems, BLOCK=blk_n, num_warps=4,
        )

        # Pure BF16 Tensor-Core Polar Express NS (zero FP32 HBM round-trips!)
        n_a = a_mat.numel()
        n_x = x_cur.numel()
        g_a = (triton.cdiv(n_a, 1024),)
        g_x = (triton.cdiv(n_x, 1024),)
        coeffs = _POLAR_COEFFS[: self.muon_steps]
        for idx_s, (ca, cb, cc) in enumerate(coeffs):
            if idx_s < len(coeffs) - 1:
                ca, cb, cc = ca / 1.01, cb / (1.01**3), cc / (1.01**5)
            torch.bmm(x_cur, x_cur.transpose(-1, -2), out=a_mat)
            torch.bmm(a_mat, a_mat, out=aa_mat)
            _bf16_lincomb_kernel[g_a](a_mat, aa_mat, b_mat, cb, cc, n_a, BLOCK=1024, num_warps=4)
            torch.bmm(b_mat, x_cur, out=bx_mat)
            _bf16_lincomb_kernel[g_x](x_cur, bx_mat, x_alt, ca, 1.0, n_x, BLOCK=1024, num_warps=4)
            x_cur, x_alt = x_alt, x_cur

        # Parseval row-RMS & global RMS + fused sym unfold & in-place W update!
        tot_sq.zero_()
        _normuon_rms_accum_kernel[(n_tot, hm)](
            x_cur, row_sq, tot_sq, HM=hm, HK=hk, TALL=tall, BLOCK_C=block_c, num_warps=4,
        )
        ratio = 0.2 * math.sqrt(float(max(m_dim, n_dim))) * self.muon_lr_mult
        for idx_p, sb, cnt in slices:
            w = self.param_views_fp32[idx_p]
            _normuon_apply_sym_kernel[(cnt, hm)](
                w, x_cur[2 * sb :], row_sq[sb:], tot_sq[sb:],
                inf_t, self.lr_cur_t, ratio,
                HM=hm, HK=hk, TALL=tall, BLOCK_C=block_c, num_warps=4,
            )
        return True

    @torch.no_grad()
    def step(
        self,
        found_inf: torch.Tensor | None = None,
        *,
        do_renorm: bool = True,
        do_polyak: bool = True,
        lr_scale: float = 1.0,
        lr_mult_t: torch.Tensor | None = None,
    ) -> None:
        if self.sym_proj is not None:
            self.sym_proj.project_grad(self.g_fp32)
        block = 2048
        grid = (triton.cdiv(self.total, block),)
        if self.max_norm > 0.0:
            self.gnorm_sq_t.zero_()
            n_red = 256
            _grad_norm_sq_kernel[(n_red,)](
                self.g_fp32, self.gnorm_sq_t, self.total, NUM_BLOCKS=n_red, BLOCK=2048, num_warps=8
            )
        inf_t = found_inf if found_inf is not None else self.zero_inf_t
        mult_t = lr_mult_t if lr_mult_t is not None else self.one_mult_t
        lrs = float(lr_scale)
        _flat_adam_step_kernel[grid](
            self.w_fp32,
            self.g_fp32,
            self.m_fp32,
            self.v_fp32,
            self.muon_mask_t,
            self.step_t,
            self.gnorm_sq_t,
            inf_t,
            mult_t,
            self.total,
            self.lr_init * lrs,
            self.lr_peak * lrs,
            self.lr_end * lrs,
            self.warmup_steps,
            self.decay_steps,
            self.beta1,
            self.beta2,
            self.eps,
            self.max_norm,
            HAS_MUON=self.has_muon,
            BLOCK=block,
            num_warps=8,
        )
        if self.has_muon:
            self._step_normuon_groups(inf_t, lr_scale=lrs, lr_mult_t=mult_t)
        self.step_t.add_(1)
        if do_renorm and self.renorm_fn is not None:
            self.renorm_fn()
        _flat_bf16_and_polyak_kernel[grid](
            self.w_fp32,
            self.w_bf16,
            self.tgt_fp32,
            self.tgt_bf16,
            self.step_t,
            self.total,
            self.tau,
            self.tau_start,
            float(max(self.ema_ramp_steps, 1)),
            HAS_TGT=(self.has_target and do_polyak and (self.tau > 0.0 or self.anneal_ema)),
            ANNEAL_EMA=self.anneal_ema,
            BLOCK=block,
            num_warps=8,
        )
