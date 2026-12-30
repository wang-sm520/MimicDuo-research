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
_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = int(device.index if device.index is not None else 0)
    n = _SM_COUNT_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = n
    return n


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
    OUT_STRIDE,
    eps,
    ACT_SILU: tl.constexpr,
    ADD_RES: tl.constexpr,
    OUT_BF16: tl.constexpr,
    PAD_OUT: tl.constexpr,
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
    y_row = row * OUT_STRIDE
    if OUT_BF16:
        tl.store(Y_ptr + y_row + offs, y.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + y_row + offs, y, mask=mask)
    if PAD_OUT:
        tail = D + tl.arange(0, 32)
        tmask = tail < OUT_STRIDE
        if OUT_BF16:
            tl.store(Y_ptr + y_row + tail, tl.zeros((32,), dtype=tl.bfloat16), mask=tmask)
        else:
            tl.store(Y_ptr + y_row + tail, tl.zeros((32,), dtype=tl.float32), mask=tmask)


@triton.jit
def _unit_ln_bwd_2d_kernel(
    GY_ptr,
    X_ptr,
    W_ptr,
    B_ptr,
    MEAN_ptr,
    RSTD_ptr,
    GX_ptr,
    DW_ptr,
    DB_ptr,
    PDW_ptr,
    PDB_ptr,
    B_rows,
    D,
    STRIDE_GY,
    STRIDE_X,
    STRIDE_GX,
    gx_scale,
    ACT_SILU: tl.constexpr,
    MODE: tl.constexpr,          # 0=no_dw, 1=atomic, 2=partial_init, 3=partial_accum
    DO_GX: tl.constexpr,
    HAS_GX_SCALE: tl.constexpr,
    SHARED_X: tl.constexpr,
    OUT_BF16: tl.constexpr,
    GRID_PER_E: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs_d = tl.arange(0, BLOCK_D)
    offs_r = tl.arange(0, TILE_R)
    mask_d = offs_d < D
    w_off = e * D + offs_d
    w = tl.load(W_ptr + w_off, mask=mask_d, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask_d, other=0.0).to(tl.float32)

    if MODE > 0:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    gy_ebase = e * B_rows * STRIDE_GY
    x_ebase = 0 if SHARED_X else e * B_rows * STRIDE_X
    gx_ebase = e * B_rows * STRIDE_GX
    mr_ebase = e * B_rows

    tile_idx = local_pid
    num_tiles = tl.cdiv(B_rows, TILE_R)
    while tile_idx < num_tiles:
        rows = tile_idx * TILE_R + offs_r
        mask_r = rows < B_rows
        mask = mask_r[:, None] & mask_d[None, :]
        x = tl.load(X_ptr + x_ebase + rows[:, None] * STRIDE_X + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY_ptr + gy_ebase + rows[:, None] * STRIDE_GY + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN_ptr + mr_ebase + rows, mask=mask_r, other=0.0)[:, None]
        rstd = tl.load(RSTD_ptr + mr_ebase + rows, mask=mask_r, other=0.0)[:, None]
        xhat = tl.where(mask, (x - mean) * rstd, 0.0)

        if ACT_SILU:
            u = xhat * w[None, :] + b[None, :]
            sig = tl.sigmoid(u)
            gu = tl.where(mask, gy * (sig * (1.0 + u * (1.0 - sig))), 0.0)
        else:
            gu = tl.where(mask, gy, 0.0)

        if MODE > 0:
            dw_acc += tl.sum(gu * xhat, axis=0)
            db_acc += tl.sum(gu, axis=0)

        if DO_GX:
            gxhat = gu * w[None, :]
            c1 = tl.sum(gxhat, axis=1)[:, None] / D
            c2 = tl.sum(gxhat * xhat, axis=1)[:, None] / D
            gx = rstd * (gxhat - c1 - xhat * c2)
            if HAS_GX_SCALE:
                gx = gx * gx_scale
            gx_ptrs = GX_ptr + gx_ebase + rows[:, None] * STRIDE_GX + offs_d[None, :]
            if OUT_BF16:
                tl.store(gx_ptrs, gx.to(tl.bfloat16), mask=mask)
            else:
                tl.store(gx_ptrs, gx, mask=mask)
        tile_idx += GRID_PER_E

    if MODE == 1:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask_d)
        tl.atomic_add(DB_ptr + w_off, db_acc, mask=mask_d)
    elif MODE == 2:
        poff = pid * D + offs_d
        tl.store(PDW_ptr + poff, dw_acc, mask=mask_d)
        tl.store(PDB_ptr + poff, db_acc, mask=mask_d)
    elif MODE == 3:
        poff = pid * D + offs_d
        dw_acc += tl.load(PDW_ptr + poff, mask=mask_d, other=0.0)
        db_acc += tl.load(PDB_ptr + poff, mask=mask_d, other=0.0)
        tl.store(PDW_ptr + poff, dw_acc, mask=mask_d)
        tl.store(PDB_ptr + poff, db_acc, mask=mask_d)


@triton.jit
def _reduce_partial_dw_db_kernel(
    PDW_ptr,
    PDB_ptr,
    DW_ptr,
    DB_ptr,
    E_NUM: tl.constexpr,
    G_PER_E: tl.constexpr,
    D,
    HAS_DB: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cid = tl.program_id(0)
    e = tl.program_id(1)
    offs_c = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < D
    offs_g = tl.arange(0, BLOCK_G)
    sdw = tl.zeros((BLOCK_C,), dtype=tl.float32)
    if HAS_DB:
        sdb = tl.zeros((BLOCK_C,), dtype=tl.float32)
    base_g = e * G_PER_E
    for g0 in range(0, G_PER_E, BLOCK_G):
        g_idx = g0 + offs_g
        mask = (g_idx < G_PER_E)[:, None] & mask_c[None, :]
        poff = (base_g + g_idx)[:, None] * D + offs_c[None, :]
        sdw += tl.sum(tl.load(PDW_ptr + poff, mask=mask, other=0.0), axis=0)
        if HAS_DB:
            sdb += tl.sum(tl.load(PDB_ptr + poff, mask=mask, other=0.0), axis=0)
    w_off = e * D + offs_c
    tl.store(DW_ptr + w_off, tl.load(DW_ptr + w_off, mask=mask_c, other=0.0) + sdw, mask=mask_c)
    if HAS_DB:
        tl.store(DB_ptr + w_off, tl.load(DB_ptr + w_off, mask=mask_c, other=0.0) + sdb, mask=mask_c)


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
    OUT_STRIDE,
    eps,
    OUT_BF16: tl.constexpr,
    PAD_OUT: tl.constexpr,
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
    y_row = row * OUT_STRIDE
    if OUT_BF16:
        tl.store(Y_ptr + y_row + offs, y.to(tl.bfloat16), mask=mask)
    else:
        tl.store(Y_ptr + y_row + offs, y, mask=mask)
    if PAD_OUT:
        tail = D + tl.arange(0, 32)
        tmask = tail < OUT_STRIDE
        if OUT_BF16:
            tl.store(Y_ptr + y_row + tail, tl.zeros((32,), dtype=tl.bfloat16), mask=tmask)
        else:
            tl.store(Y_ptr + y_row + tail, tl.zeros((32,), dtype=tl.float32), mask=tmask)


@triton.jit
def _unit_rms_bwd_2d_kernel(
    GY_ptr,
    X_ptr,
    W_ptr,
    RRMS_ptr,
    GX_ptr,
    DW_ptr,
    PDW_ptr,
    B_rows,
    D,
    STRIDE_GY,
    STRIDE_X,
    STRIDE_GX,
    gx_scale,
    MODE: tl.constexpr,          # 0=no_dw, 1=atomic, 2=partial_init, 3=partial_accum
    DO_GX: tl.constexpr,
    HAS_GX_SCALE: tl.constexpr,
    SHARED_X: tl.constexpr,
    OUT_BF16: tl.constexpr,
    GRID_PER_E: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs_d = tl.arange(0, BLOCK_D)
    offs_r = tl.arange(0, TILE_R)
    mask_d = offs_d < D
    w_off = e * D + offs_d
    if DO_GX:
        w = tl.load(W_ptr + w_off, mask=mask_d, other=0.0).to(tl.float32)

    if MODE > 0:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    gy_ebase = e * B_rows * STRIDE_GY
    x_ebase = 0 if SHARED_X else e * B_rows * STRIDE_X
    gx_ebase = e * B_rows * STRIDE_GX
    mr_ebase = e * B_rows

    tile_idx = local_pid
    num_tiles = tl.cdiv(B_rows, TILE_R)
    while tile_idx < num_tiles:
        rows = tile_idx * TILE_R + offs_r
        mask_r = rows < B_rows
        mask = mask_r[:, None] & mask_d[None, :]
        x = tl.load(X_ptr + x_ebase + rows[:, None] * STRIDE_X + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(GY_ptr + gy_ebase + rows[:, None] * STRIDE_GY + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
        rrms = tl.load(RRMS_ptr + mr_ebase + rows, mask=mask_r, other=0.0)[:, None]
        xhat = tl.where(mask, x * rrms, 0.0)
        gy_m = tl.where(mask, gy, 0.0)
        if MODE > 0:
            dw_acc += tl.sum(gy_m * xhat, axis=0)
        if DO_GX:
            gxhat = gy_m * w[None, :]
            c2 = tl.sum(gxhat * xhat, axis=1)[:, None] / D
            gx = rrms * (gxhat - xhat * c2)
            if HAS_GX_SCALE:
                gx = gx * gx_scale
            gx_ptrs = GX_ptr + gx_ebase + rows[:, None] * STRIDE_GX + offs_d[None, :]
            if OUT_BF16:
                tl.store(gx_ptrs, gx.to(tl.bfloat16), mask=mask)
            else:
                tl.store(gx_ptrs, gx, mask=mask)
        tile_idx += GRID_PER_E

    if MODE == 1:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask_d)
    elif MODE == 2:
        poff = pid * D + offs_d
        tl.store(PDW_ptr + poff, dw_acc, mask=mask_d)
    elif MODE == 3:
        poff = pid * D + offs_d
        dw_acc += tl.load(PDW_ptr + poff, mask=mask_d, other=0.0)
        tl.store(PDW_ptr + poff, dw_acc, mask=mask_d)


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
    grad_scale,
    HAS_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact in-place backward through clamped running norm: GX *= istd * scale where |x_norm| < clip_lim."""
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
    if HAS_SCALE:
        out = out * grad_scale
    tl.store(GX_ptr + gx_off, out, mask=mask)


@triton.jit
def _rnorm_welford_split_kernel(
    X_ptr,
    PS1_ptr,
    PS2_ptr,
    PX0_ptr,
    B_rows,
    D,
    SPLIT_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Shifted-reference per-chunk column sums for cancellation-free parallel Chan Welford."""
    cid = tl.program_id(0)
    sid = tl.program_id(1)
    offs = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < D
    chunk = tl.cdiv(B_rows, SPLIT_R)
    r0 = sid * chunk
    r1 = tl.minimum(r0 + chunk, B_rows)
    if r0 >= B_rows:
        return
    x0 = tl.load(X_ptr + r0 * D + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    s2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r in range(r0, r1):
        x = tl.load(X_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
        dx = x - x0
        s1 += dx
        s2 += dx * dx
    poff = sid * D + offs
    tl.store(PX0_ptr + poff, x0, mask=mask)
    tl.store(PS1_ptr + poff, s1, mask=mask)
    tl.store(PS2_ptr + poff, s2, mask=mask)


@triton.jit
def _rnorm_welford_merge_kernel(
    PS1_ptr,
    PS2_ptr,
    PX0_ptr,
    MEAN_ptr,
    VAR_ptr,
    ISTD_ptr,
    COUNT_ptr,
    BM_ptr,
    BV_ptr,
    B_rows,
    D,
    eps,
    max_count,
    WRITE_DIRECT: tl.constexpr,
    SPLIT_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    FREEZE_LO: tl.constexpr = 0,
    FREEZE_HI: tl.constexpr = 0,
):
    """Parallel Chan merge across SPLIT_R chunks + Welford merge with running (mean, var, count)."""
    cid = tl.program_id(0)
    offs = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < D
    chunk = tl.cdiv(B_rows, SPLIT_R)

    cur_c = tl.zeros((BLOCK_C,), dtype=tl.float32)
    cur_m = tl.zeros((BLOCK_C,), dtype=tl.float32)
    cur_m2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for sid in tl.static_range(SPLIT_R):
        r0 = sid * chunk
        r1 = tl.minimum(r0 + chunk, B_rows)
        if r0 < B_rows:
            n_s = (r1 - r0).to(tl.float32)
            poff = sid * D + offs
            x0 = tl.load(PX0_ptr + poff, mask=mask, other=0.0)
            s1 = tl.load(PS1_ptr + poff, mask=mask, other=0.0)
            s2 = tl.load(PS2_ptr + poff, mask=mask, other=0.0)
            m1 = s1 / n_s
            ms = x0 + m1
            m2s = tl.maximum(s2 - s1 * m1, 0.0)
            tot_c = cur_c + n_s
            delta = ms - cur_m
            cur_m = tl.where(cur_c > 0.0, cur_m + delta * (n_s / tot_c), ms)
            cur_m2 = tl.where(cur_c > 0.0, cur_m2 + m2s + delta * delta * (cur_c * n_s / tot_c), m2s)
            cur_c = tot_c

    b_f = B_rows.to(tl.float32)
    b_mean = cur_m
    b_var = tl.maximum(cur_m2 / b_f, 0.0)

    old_c = tl.load(COUNT_ptr)
    old_m = tl.load(MEAN_ptr + offs, mask=mask, other=0.0)
    old_v = tl.load(VAR_ptr + offs, mask=mask, other=1.0)
    new_c = old_c + b_f
    denom = tl.maximum(new_c, 1.0)
    delta = b_mean - old_m
    mu_next = old_m + delta * (b_f / denom)
    m2 = old_v * old_c + b_var * b_f + (delta * delta) * (old_c * b_f / denom)
    var_next = tl.maximum(m2 / denom, 0.0)

    if WRITE_DIRECT:
        active = old_c < max_count
        if active:
            if FREEZE_HI > FREEZE_LO:
                m_upd = mask & (~((offs >= FREEZE_LO) & (offs < FREEZE_HI)))
            else:
                m_upd = mask
            tl.store(MEAN_ptr + offs, mu_next, mask=m_upd)
            tl.store(VAR_ptr + offs, var_next, mask=m_upd)
            tl.store(ISTD_ptr + offs, tl.rsqrt(var_next + eps), mask=m_upd)
            if cid == 0:
                tl.store(COUNT_ptr, new_c)
    else:
        tl.store(BM_ptr + offs, mu_next, mask=mask)
        tl.store(BV_ptr + offs, var_next, mask=mask)


@triton.jit
def _rnorm_sym_pool_finish_kernel(
    BM_ptr,
    BV_ptr,
    PERM_ptr,
    SIGN_ptr,
    MEAN_ptr,
    VAR_ptr,
    ISTD_ptr,
    COUNT_ptr,
    B_rows,
    D,
    eps,
    max_count,
    BLOCK_C: tl.constexpr,
    FREEZE_LO: tl.constexpr = 0,
    FREEZE_HI: tl.constexpr = 0,
):
    """Exact mirror moment pooling + active guard + inv_std/count update in one pass."""
    cid = tl.program_id(0)
    offs = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < D
    old_c = tl.load(COUNT_ptr)
    if old_c >= max_count:
        return
    mu = tl.load(BM_ptr + offs, mask=mask, other=0.0)
    va = tl.load(BV_ptr + offs, mask=mask, other=0.0)
    perm = tl.load(PERM_ptr + offs, mask=mask, other=0)
    sign = tl.load(SIGN_ptr + offs, mask=mask, other=1.0)
    mu_m = tl.load(BM_ptr + perm, mask=mask, other=0.0) * sign
    va_m = tl.load(BV_ptr + perm, mask=mask, other=0.0)
    mu_sym = 0.5 * (mu + mu_m)
    va_sym = tl.maximum(0.5 * (va + va_m) + 0.25 * (mu - mu_m) * (mu - mu_m), 0.0)
    if FREEZE_HI > FREEZE_LO:
        m_upd = mask & (~((offs >= FREEZE_LO) & (offs < FREEZE_HI)))
    else:
        m_upd = mask
    tl.store(MEAN_ptr + offs, mu_sym, mask=m_upd)
    tl.store(VAR_ptr + offs, va_sym, mask=m_upd)
    tl.store(ISTD_ptr + offs, tl.rsqrt(va_sym + eps), mask=m_upd)
    if cid == 0:
        tl.store(COUNT_ptr, old_c + B_rows.to(tl.float32))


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
        freeze_slice: tuple[int, int] | None = None,
    ):
        self.dim = int(dim)
        self.device = torch.device(device)
        self.eps = float(eps)
        self.clip = float(clip)
        self.max_count = float(max_count)
        self.block_d = _next_pow2(self.dim)
        if freeze_slice is not None and int(freeze_slice[1]) > int(freeze_slice[0]):
            self.freeze_lo = max(0, int(freeze_slice[0]))
            self.freeze_hi = min(self.dim, int(freeze_slice[1]))
        else:
            self.freeze_lo = 0
            self.freeze_hi = 0

        self.mean = torch.zeros((self.dim,), dtype=torch.float32, device=self.device)
        self.var = torch.ones((self.dim,), dtype=torch.float32, device=self.device)
        self.inv_std = torch.full((self.dim,), 1.0 / math.sqrt(1.0 + self.eps), dtype=torch.float32, device=self.device)
        if self.freeze_hi > self.freeze_lo:
            self.mean[self.freeze_lo : self.freeze_hi].zero_()
            self.var[self.freeze_lo : self.freeze_hi].fill_(1.0)
            self.inv_std[self.freeze_lo : self.freeze_hi].fill_(1.0)
        self.count = torch.zeros((), dtype=torch.float32, device=self.device)
        self._max_count_t = torch.tensor(self.max_count, dtype=torch.float32, device=self.device)

        # Optional sagittal mirror involution for exact moment pooling!
        self.sym_perm: torch.Tensor | None = None
        self.sym_sign: torch.Tensor | None = None
        if sym_map is not None:
            self.sym_perm = torch.as_tensor(sym_map[0], dtype=torch.long, device=self.device)
            self.sym_sign = torch.as_tensor(sym_map[1], dtype=torch.float32, device=self.device)

        # Fixed-address scratch for 3-kernel fused Triton Welford update
        self._split_r = 16
        self._b_mean = torch.empty((self.dim,), dtype=torch.float32, device=self.device)
        self._b_var = torch.empty((self.dim,), dtype=torch.float32, device=self.device)
        self._ps1 = torch.empty((self._split_r, self.dim), dtype=torch.float32, device=self.device)
        self._ps2 = torch.empty((self._split_r, self.dim), dtype=torch.float32, device=self.device)
        self._px0 = torch.empty((self._split_r, self.dim), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Fused parallel Welford update (zero host sync, frozen once count >= max_count)."""
        if x.device.type == "cuda" and x.ndim == 2 and x.is_contiguous() and int(x.shape[0]) >= 64 and int(x.shape[1]) == self.dim:
            b_rows = int(x.shape[0])
            d = self.dim
            sr = self._split_r
            bc = 64
            has_sym = (self.sym_perm is not None) and (self.sym_sign is not None)
            _rnorm_welford_split_kernel[(triton.cdiv(d, bc), sr)](
                x, self._ps1, self._ps2, self._px0, b_rows, d,
                SPLIT_R=sr, BLOCK_C=bc, num_warps=4,
            )
            _rnorm_welford_merge_kernel[(triton.cdiv(d, 128),)](
                self._ps1, self._ps2, self._px0,
                self.mean, self.var, self.inv_std, self.count,
                self._b_mean, self._b_var,
                b_rows, d, self.eps, self.max_count,
                WRITE_DIRECT=(not has_sym), SPLIT_R=sr, BLOCK_C=128,
                FREEZE_LO=self.freeze_lo, FREEZE_HI=self.freeze_hi,
                num_warps=4,
            )
            if has_sym:
                _rnorm_sym_pool_finish_kernel[(triton.cdiv(d, 128),)](
                    self._b_mean, self._b_var, self.sym_perm, self.sym_sign,
                    self.mean, self.var, self.inv_std, self.count,
                    b_rows, d, self.eps, self.max_count,
                    BLOCK_C=128,
                    FREEZE_LO=self.freeze_lo, FREEZE_HI=self.freeze_hi,
                    num_warps=4,
                )
            return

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
        if self.freeze_hi > self.freeze_lo:
            self.mean[self.freeze_lo : self.freeze_hi].zero_()
            self.var[self.freeze_lo : self.freeze_hi].fill_(1.0)
            self.inv_std[self.freeze_lo : self.freeze_hi].fill_(1.0)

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
    def apply_bwd_inplace(
        self, gx: torch.Tensor, x_norm: torch.Tensor, *, grad_scale: float = 1.0
    ) -> None:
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
            float(grad_scale),
            HAS_SCALE=(grad_scale != 1.0),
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
# 4b. FUSED CRITIC/ACTOR INPUT NORM + EMBEDDER NORM & TD(lambda) & REWARD NORM
# ============================================================================


@triton.jit
def _fused_obs_norm_ens_norm_fwd_kernel(
    COBS_ptr,           # [B, D]
    OBS_MEAN_ptr,       # [D]
    OBS_ISTD_ptr,       # [D]
    W_ptr,              # [E, D]
    B_ptr,              # [E, D]
    COBS_NORM_OUT_ptr,  # [B, D] BF16 (when SAVE_COBS_NORM)
    XLN_PAD_OUT_ptr,    # [E, B, D_PAD] BF16
    MEAN_OUT_ptr,       # [E, B] FP32 (when SAVE_STATS and not IS_RMS)
    RSTD_OUT_ptr,       # [E, B] FP32 (when SAVE_STATS)
    B_rows,
    D,
    D_PAD,
    obs_clip,
    norm_eps,
    E_NUM: tl.constexpr,
    HAS_OBS_NORM: tl.constexpr,
    IS_RMS: tl.constexpr,
    SAVE_COBS_NORM: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    PAD_OUT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass fused Critic obs_norm + [E] broadcast + RMS/LN + 8-aligned zero-pad!"""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(COBS_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        mu = tl.load(OBS_MEAN_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        istd = tl.load(OBS_ISTD_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        x = tl.minimum(tl.maximum((x - mu) * istd, -obs_clip), obs_clip)
    x_bf16 = x.to(tl.bfloat16)
    if SAVE_COBS_NORM:
        tl.store(COBS_NORM_OUT_ptr + row * D + offs, x_bf16, mask=mask)
    xf = x_bf16.to(tl.float32)

    if IS_RMS:
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + norm_eps)
        xhat = xf * rstd
    else:
        mean = tl.sum(xf, axis=0) / D
        xc = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = tl.rsqrt(var + norm_eps)
        xhat = xc * rstd

    if PAD_OUT:
        tail = D + tl.arange(0, 8)
        tmask = tail < D_PAD
        z8 = tl.zeros((8,), dtype=tl.bfloat16)

    for e in tl.static_range(E_NUM):
        w_off = e * D + offs
        w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
        if IS_RMS:
            y = xhat * w
        else:
            bv = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
            y = xhat * w + bv
        out_row = (e * B_rows + row) * D_PAD
        tl.store(XLN_PAD_OUT_ptr + out_row + offs, y.to(tl.bfloat16), mask=mask)
        if PAD_OUT:
            tl.store(XLN_PAD_OUT_ptr + out_row + tail, z8, mask=tmask)
        if SAVE_STATS:
            tl.store(RSTD_OUT_ptr + e * B_rows + row, rstd)
            if not IS_RMS:
                tl.store(MEAN_OUT_ptr + e * B_rows + row, mean)


def fused_obs_norm_ens_norm_fwd(
    cobs: torch.Tensor,
    obs_norm: FastRunningNorm | None,
    emb_w: torch.Tensor,
    emb_b: torch.Tensor | None,
    x_ln_pad_out: torch.Tensor,
    *,
    cobs_norm_out: torch.Tensor | None = None,
    mean_out: torch.Tensor | None = None,
    rstd_out: torch.Tensor | None = None,
    is_rms: bool = True,
    eps: float = 1e-6,
) -> None:
    b_rows, d = int(cobs.shape[0]), int(cobs.shape[1])
    e_num = int(emb_w.shape[0])
    d_pad = int(x_ln_pad_out.shape[-1])
    block_d = _next_pow2(d)
    has_on = obs_norm is not None
    _fused_obs_norm_ens_norm_fwd_kernel[(b_rows,)](
        cobs,
        obs_norm.mean if has_on else emb_w,
        obs_norm.inv_std if has_on else emb_w,
        emb_w,
        emb_b if emb_b is not None else emb_w,
        cobs_norm_out if cobs_norm_out is not None else x_ln_pad_out,
        x_ln_pad_out,
        mean_out if mean_out is not None else (rstd_out if rstd_out is not None else emb_w),
        rstd_out if rstd_out is not None else emb_w,
        b_rows,
        d,
        d_pad,
        obs_norm.clip if has_on else 10.0,
        float(eps),
        E_NUM=e_num,
        HAS_OBS_NORM=has_on,
        IS_RMS=is_rms,
        SAVE_COBS_NORM=(cobs_norm_out is not None),
        SAVE_STATS=(rstd_out is not None),
        PAD_OUT=(d_pad > d),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


@triton.jit
def _fused_obs_norm_split_ge_rms_fwd_kernel(
    OBS_ptr,          # [B, IN_DIM]
    OBS_MEAN_ptr,     # [IN_DIM]
    OBS_ISTD_ptr,     # [IN_DIM]
    GE_W_ptr,         # [GOAL_DIM]
    X_IN_ptr,         # [B, TRUNK_IN_DIM] BF16 (writes [:, :DIRECT_DIM])
    G_X_IN_ptr,       # [B, GOAL_DIM] BF16
    G_IN_LN_ptr,      # [B, GOAL_DIM] BF16
    G_IN_R_ptr,       # [B] FP32
    IN_DIM: tl.constexpr,
    PROP_DIM: tl.constexpr,
    DIRECT_DIM: tl.constexpr,
    GOAL_DIM: tl.constexpr,
    TRUNK_IN_DIM: tl.constexpr,
    obs_clip,
    rms_eps,
    HAS_OBS_NORM: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Fuses Actor obs_norm + proprio(+pi_skip)/goal split + GoalBottleneck input RMSNorm into 1 launch!"""
    row = tl.program_id(0)
    in_base = row * IN_DIM

    # 1. Direct slice (proprio + optional pi_skip goal frames) -> X_IN[:, :DIRECT_DIM]
    offs_p = tl.arange(0, BLOCK_P)
    mp = offs_p < DIRECT_DIM
    xp = tl.load(OBS_ptr + in_base + offs_p, mask=mp, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        mup = tl.load(OBS_MEAN_ptr + offs_p, mask=mp, other=0.0).to(tl.float32)
        isp = tl.load(OBS_ISTD_ptr + offs_p, mask=mp, other=1.0).to(tl.float32)
        xp = tl.minimum(tl.maximum((xp - mup) * isp, -obs_clip), obs_clip)
    tl.store(X_IN_ptr + row * TRUNK_IN_DIM + offs_p, xp.to(tl.bfloat16), mask=mp)

    # 2. Goal slice -> G_X_IN + fused RMSNorm -> G_IN_LN, G_IN_R
    offs_g = tl.arange(0, BLOCK_G)
    mg = offs_g < GOAL_DIM
    g_src = PROP_DIM + offs_g
    xg = tl.load(OBS_ptr + in_base + g_src, mask=mg, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        mug = tl.load(OBS_MEAN_ptr + g_src, mask=mg, other=0.0).to(tl.float32)
        isg = tl.load(OBS_ISTD_ptr + g_src, mask=mg, other=1.0).to(tl.float32)
        xg = tl.minimum(tl.maximum((xg - mug) * isg, -obs_clip), obs_clip)
    xg_bf16 = xg.to(tl.bfloat16)
    g_off = row * GOAL_DIM + offs_g
    tl.store(G_X_IN_ptr + g_off, xg_bf16, mask=mg)
    xg_f = xg_bf16.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(xg_f * xg_f, axis=0) / GOAL_DIM + rms_eps)
    gw = tl.load(GE_W_ptr + offs_g, mask=mg, other=0.0).to(tl.float32)
    tl.store(G_IN_R_ptr + row, rrms)
    tl.store(G_IN_LN_ptr + g_off, (xg_f * rrms * gw).to(tl.bfloat16), mask=mg)


def fused_obs_norm_split_ge_rms_fwd(
    obs: torch.Tensor,
    obs_norm: FastRunningNorm | None,
    ge_in_w: torch.Tensor,
    x_in_out: torch.Tensor,
    g_x_in_out: torch.Tensor,
    g_in_ln_out: torch.Tensor,
    g_in_r_out: torch.Tensor,
    *,
    prop_dim: int,
    goal_dim: int,
    trunk_in_dim: int,
    direct_dim: int | None = None,
    rms_eps: float = 1e-6,
) -> None:
    b = int(obs.shape[0])
    in_dim = int(obs.shape[1])
    ddim = int(prop_dim if direct_dim is None else direct_dim)
    bp = _next_pow2(ddim)
    bg = _next_pow2(goal_dim)
    has_on = obs_norm is not None
    _fused_obs_norm_split_ge_rms_fwd_kernel[(b,)](
        obs,
        obs_norm.mean if has_on else ge_in_w,
        obs_norm.inv_std if has_on else ge_in_w,
        ge_in_w,
        x_in_out,
        g_x_in_out,
        g_in_ln_out,
        g_in_r_out,
        IN_DIM=in_dim,
        PROP_DIM=prop_dim,
        DIRECT_DIM=ddim,
        GOAL_DIM=goal_dim,
        TRUNK_IN_DIM=trunk_in_dim,
        obs_clip=obs_norm.clip if has_on else 10.0,
        rms_eps=float(rms_eps),
        HAS_OBS_NORM=has_on,
        BLOCK_P=bp,
        BLOCK_G=bg,
        num_warps=_warps_for_block(max(bp, bg)),
    )


@triton.jit
def _fused_post_rms_scalar_head_fwd_kernel(
    H_ptr,       # [E, B, D] BF16
    PW_ptr,      # [E, D]    FP32
    HW_ptr,      # [E, 1, D] FP32
    HB_ptr,      # [E, 1]    FP32
    V_ptr,       # [E, B]    FP32 out
    B_rows,
    D,
    eps,
    TILE_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused post-RMSNorm + scalar value head dot product for inference (3x less HBM traffic!)."""
    pid_r = tl.program_id(0)
    e = tl.program_id(1)
    offs_r = pid_r * TILE_R + tl.arange(0, TILE_R)
    offs_d = tl.arange(0, BLOCK_D)
    mask_r = offs_r < B_rows
    mask_d = offs_d < D
    mask = mask_r[:, None] & mask_d[None, :]

    w_off = e * D + offs_d
    pw = tl.load(PW_ptr + w_off, mask=mask_d, other=0.0).to(tl.float32)
    hw = tl.load(HW_ptr + w_off, mask=mask_d, other=0.0).to(tl.float32)
    phw = pw * hw
    hb = tl.load(HB_ptr + e).to(tl.float32)

    ebase = e * B_rows
    x_offs = (ebase + offs_r)[:, None] * D + offs_d[None, :]
    x = tl.load(H_ptr + x_offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    v = tl.sum(tl.where(mask, x * phw[None, :], 0.0), axis=1) * rstd + hb
    tl.store(V_ptr + ebase + offs_r, v, mask=mask_r)


def fused_post_rms_scalar_head_fwd(
    h_in: torch.Tensor,
    post_w: torch.Tensor,
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    v_out: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    e_num, b_rows, d = int(h_in.shape[0]), int(h_in.shape[1]), int(h_in.shape[2])
    block_d = _next_pow2(d)
    tile_r = 8 if d <= 512 else 2
    _fused_post_rms_scalar_head_fwd_kernel[(triton.cdiv(b_rows, tile_r), e_num)](
        h_in,
        post_w,
        head_w,
        head_b,
        v_out,
        b_rows,
        d,
        float(eps),
        TILE_R=tile_r,
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


@triton.jit
def _fused_goal_tanh_emb_rms_fwd_kernel(
    ZRAW_ptr,     # [B, Z_DIM] BF16
    ZB_ptr,       # [Z_DIM] FP32
    EMB_W_ptr,    # [TRUNK_IN_DIM] FP32
    Z_FP32_ptr,   # [B, Z_DIM] FP32 out
    X_IN_ptr,     # [B, TRUNK_IN_DIM] BF16 (reads [:PROP_DIM], writes [PROP_DIM:])
    X_LN_ptr,     # [B, X_LN_STRIDE] BF16 out (zeroes tail cols if PAD_OUT!)
    EMB_R_ptr,    # [B] FP32 out
    PROP_DIM: tl.constexpr,
    Z_DIM: tl.constexpr,
    TRUNK_IN_DIM: tl.constexpr,
    X_LN_STRIDE: tl.constexpr,
    rms_eps,
    PAD_OUT: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Z: tl.constexpr,
):
    """Fuses goal tanh + concat into X_IN + trunk embedder RMSNorm (+ optional 32-align zero pad)!"""
    row = tl.program_id(0)
    x_row = row * TRUNK_IN_DIM
    y_row = row * X_LN_STRIDE

    offs_z = tl.arange(0, BLOCK_Z)
    mz = offs_z < Z_DIM
    zraw = tl.load(ZRAW_ptr + row * Z_DIM + offs_z, mask=mz, other=0.0).to(tl.float32)
    zb = tl.load(ZB_ptr + offs_z, mask=mz, other=0.0).to(tl.float32)
    z = tl.extra.cuda.libdevice.tanh(zraw + zb)
    tl.store(Z_FP32_ptr + row * Z_DIM + offs_z, z, mask=mz)
    z_bf16 = z.to(tl.bfloat16)
    tl.store(X_IN_ptr + x_row + PROP_DIM + offs_z, z_bf16, mask=mz)
    zf = tl.where(mz, z_bf16.to(tl.float32), 0.0)

    offs_p = tl.arange(0, BLOCK_P)
    mp = offs_p < PROP_DIM
    xp = tl.load(X_IN_ptr + x_row + offs_p, mask=mp, other=0.0).to(tl.float32)

    sq = tl.sum(xp * xp, axis=0) + tl.sum(zf * zf, axis=0)
    rrms = tl.rsqrt(sq / TRUNK_IN_DIM + rms_eps)
    tl.store(EMB_R_ptr + row, rrms)

    wp = tl.load(EMB_W_ptr + offs_p, mask=mp, other=0.0).to(tl.float32)
    wz = tl.load(EMB_W_ptr + PROP_DIM + offs_z, mask=mz, other=0.0).to(tl.float32)
    tl.store(X_LN_ptr + y_row + offs_p, (xp * rrms * wp).to(tl.bfloat16), mask=mp)
    tl.store(X_LN_ptr + y_row + PROP_DIM + offs_z, (zf * rrms * wz).to(tl.bfloat16), mask=mz)
    if PAD_OUT:
        tail = TRUNK_IN_DIM + tl.arange(0, 32)
        tmask = tail < X_LN_STRIDE
        tl.store(X_LN_ptr + y_row + tail, tl.zeros((32,), dtype=tl.bfloat16), mask=tmask)


def fused_goal_tanh_emb_rms_fwd(
    z_raw: torch.Tensor,
    z_b: torch.Tensor,
    emb_w: torch.Tensor,
    z_fp32_out: torch.Tensor,
    x_in_inout: torch.Tensor,
    x_ln_out: torch.Tensor,
    emb_r_out: torch.Tensor,
    *,
    prop_dim: int,
    z_dim: int,
    trunk_in_dim: int,
    rms_eps: float = 1e-6,
) -> None:
    b = int(z_raw.shape[0])
    x_ln_stride = int(x_ln_out.shape[-1])
    bp = _next_pow2(prop_dim)
    bz = max(32, int(triton.next_power_of_2(z_dim)))
    _fused_goal_tanh_emb_rms_fwd_kernel[(b,)](
        z_raw, z_b, emb_w, z_fp32_out, x_in_inout, x_ln_out, emb_r_out,
        PROP_DIM=prop_dim, Z_DIM=z_dim, TRUNK_IN_DIM=trunk_in_dim,
        X_LN_STRIDE=x_ln_stride, rms_eps=float(rms_eps),
        PAD_OUT=(x_ln_stride > trunk_in_dim), BLOCK_P=bp, BLOCK_Z=bz,
        num_warps=_warps_for_block(bp),
    )


@triton.jit
def _fused_obs_norm_combine_bwd_kernel(
    GX_CAT_ptr,     # [B, TRUNK_IN_DIM] FP32
    DG_X_IN_ptr,    # [B, GOAL_DIM] FP32
    X_IN_ptr,       # [B, TRUNK_IN_DIM] BF16 (direct normalized)
    G_X_IN_ptr,     # [B, GOAL_DIM] BF16 (goal normalized)
    ISTD_ptr,       # [IN_DIM] FP32
    D_OBS_OUT_ptr,  # [B, IN_DIM] FP32 out
    IN_DIM: tl.constexpr,
    PROP_DIM: tl.constexpr,
    SKIP_DIM: tl.constexpr,
    GOAL_DIM: tl.constexpr,
    TRUNK_IN_DIM: tl.constexpr,
    clip_lim,
    grad_scale,
    HAS_OBS_NORM: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Fuses d_obs_out[:, :PROP_DIM] + [:, PROP_DIM:] copy (+ optional pi_skip grad sum) + obs_norm bwd + deferred inv_scale!"""
    row = tl.program_id(0)
    out_base = row * IN_DIM

    offs_p = tl.arange(0, BLOCK_P)
    mp = offs_p < PROP_DIM
    gp = tl.load(GX_CAT_ptr + row * TRUNK_IN_DIM + offs_p, mask=mp, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xnp = tl.load(X_IN_ptr + row * TRUNK_IN_DIM + offs_p, mask=mp, other=0.0).to(tl.float32)
        isp = tl.load(ISTD_ptr + offs_p, mask=mp, other=1.0).to(tl.float32)
        gp = tl.where(tl.abs(xnp) < clip_lim, gp * isp, 0.0)
    if HAS_SCALE:
        gp = gp * grad_scale
    tl.store(D_OBS_OUT_ptr + out_base + offs_p, gp, mask=mp)

    offs_g = tl.arange(0, BLOCK_G)
    mg = offs_g < GOAL_DIM
    gg = tl.load(DG_X_IN_ptr + row * GOAL_DIM + offs_g, mask=mg, other=0.0).to(tl.float32)
    if SKIP_DIM > 0:
        ms = offs_g < SKIP_DIM
        gg = gg + tl.load(GX_CAT_ptr + row * TRUNK_IN_DIM + PROP_DIM + offs_g, mask=ms, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xng = tl.load(G_X_IN_ptr + row * GOAL_DIM + offs_g, mask=mg, other=0.0).to(tl.float32)
        isg = tl.load(ISTD_ptr + PROP_DIM + offs_g, mask=mg, other=1.0).to(tl.float32)
        gg = tl.where(tl.abs(xng) < clip_lim, gg * isg, 0.0)
    if HAS_SCALE:
        gg = gg * grad_scale
    tl.store(D_OBS_OUT_ptr + out_base + PROP_DIM + offs_g, gg, mask=mg)


def fused_obs_norm_combine_bwd(
    gx_cat: torch.Tensor,
    dg_x_in: torch.Tensor,
    x_in: torch.Tensor,
    g_x_in: torch.Tensor,
    obs_norm: FastRunningNorm | None,
    d_obs_out: torch.Tensor,
    *,
    prop_dim: int,
    goal_dim: int,
    trunk_in_dim: int,
    direct_dim: int | None = None,
    grad_scale: float = 1.0,
) -> None:
    b = int(d_obs_out.shape[0])
    in_dim = int(d_obs_out.shape[1])
    skip_dim = max(0, int((prop_dim if direct_dim is None else direct_dim) - prop_dim))
    bp = _next_pow2(prop_dim)
    bg = _next_pow2(goal_dim)
    has_on = obs_norm is not None
    _fused_obs_norm_combine_bwd_kernel[(b,)](
        gx_cat, dg_x_in, x_in, g_x_in,
        obs_norm.inv_std if has_on else gx_cat,
        d_obs_out,
        IN_DIM=in_dim, PROP_DIM=prop_dim, SKIP_DIM=skip_dim, GOAL_DIM=goal_dim, TRUNK_IN_DIM=trunk_in_dim,
        clip_lim=(obs_norm.clip - 1e-3) if has_on else 1e9,
        grad_scale=float(grad_scale),
        HAS_OBS_NORM=has_on,
        HAS_SCALE=(grad_scale != 1.0),
        BLOCK_P=bp, BLOCK_G=bg,
        num_warps=_warps_for_block(max(bp, bg)),
    )


@triton.jit
def _reward_norm_update_kernel(
    REW_ptr,        # [T, W] FP32
    DONE_ptr,       # [T, W] FP32/bool/uint8
    GR_ptr,         # [W] FP32 in/out
    GR_MAX_ptr,     # [1] FP32 in/out
    RMS_MEAN_ptr,   # [1] FP32 in/out
    RMS_VAR_ptr,    # [1] FP32 in/out
    RMS_COUNT_ptr,  # [1] FP32 in/out
    T_steps,
    W_envs,
    gamma,
    BLOCK_W: tl.constexpr,
):
    """Single-CTA fused RewardNormalizer update over T steps x W envs (zero host sync!)."""
    offs = tl.arange(0, BLOCK_W)
    mask = offs < W_envs
    w_f = W_envs.to(tl.float32)

    g_r = tl.load(GR_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g_max = tl.load(GR_MAX_ptr).to(tl.float32)
    r_mean = tl.load(RMS_MEAN_ptr).to(tl.float32)
    r_var = tl.load(RMS_VAR_ptr).to(tl.float32)
    r_cnt = tl.load(RMS_COUNT_ptr).to(tl.float32)

    for t in range(T_steps):
        row_off = t * W_envs + offs
        rew = tl.load(REW_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        dn = tl.load(DONE_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        dn = tl.minimum(tl.maximum(dn, 0.0), 1.0)
        g_r = g_r * (gamma * (1.0 - dn)) + rew

        step_max = tl.max(tl.where(mask, tl.abs(g_r), 0.0), axis=0)
        g_max = tl.maximum(g_max, step_max)

        b_mean = tl.sum(tl.where(mask, g_r, 0.0), axis=0) / w_f
        diff = tl.where(mask, g_r - b_mean, 0.0)
        b_var = tl.sum(diff * diff, axis=0) / w_f

        delta = b_mean - r_mean
        tot_cnt = r_cnt + w_f
        r_mean = r_mean + delta * (w_f / tot_cnt)
        m2 = r_var * r_cnt + b_var * w_f + delta * delta * (r_cnt * w_f / tot_cnt)
        r_var = m2 / tot_cnt
        r_cnt = tot_cnt

    tl.store(GR_ptr + offs, g_r, mask=mask)
    tl.store(GR_MAX_ptr, g_max)
    tl.store(RMS_MEAN_ptr, r_mean)
    tl.store(RMS_VAR_ptr, r_var)
    tl.store(RMS_COUNT_ptr, r_cnt)


class _FastRunningMeanStd:
    def __init__(self, device: torch.device):
        self.mean = torch.zeros(1, device=device, dtype=torch.float32)
        self.var = torch.ones(1, device=device, dtype=torch.float32)
        self.count = torch.tensor(1e-4, device=device, dtype=torch.float32)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.mean.copy_(state_dict["mean"])
        self.var.copy_(state_dict["var"])
        self.count.copy_(state_dict["count"])


class FastRewardNormalizer:
    """Drop-in 1-kernel Triton replacement for `gsac.layers.RewardNormalizer` (100% state_dict compatible)."""

    def __init__(
        self,
        gamma: float,
        g_max: float = 5.0,
        device: str | torch.device = "cuda",
        eps: float = 1e-8,
    ):
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.eps = float(eps)
        self.device = torch.device(device)
        self.rms = _FastRunningMeanStd(self.device)
        self.g_r = torch.zeros(0, device=self.device, dtype=torch.float32)
        self.g_r_max = torch.tensor(0.0, device=self.device, dtype=torch.float32)

    def _ensure_g_r_shape(self, num_envs: int) -> None:
        if self.g_r.shape == (num_envs,):
            return
        self.g_r = torch.zeros(num_envs, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def update_from_transitions(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        if rewards.numel() == 0:
            return
        if rewards.ndim == 1:
            t_steps, w_envs = 1, int(rewards.shape[0])
        else:
            t_steps, w_envs = int(rewards.shape[0]), int(rewards.shape[1])
        self._ensure_g_r_shape(w_envs)

        if self.device.type == "cuda" and rewards.is_contiguous() and dones.is_contiguous() and w_envs <= 4096:
            bw = max(64, int(triton.next_power_of_2(w_envs)))
            nw = 4 if bw <= 1024 else 8
            _reward_norm_update_kernel[(1,)](
                rewards, dones, self.g_r, self.g_r_max,
                self.rms.mean, self.rms.var, self.rms.count,
                t_steps, w_envs, self.gamma,
                BLOCK_W=bw, num_warps=nw,
            )
            return

        # Fallback for CPU or W > 4096
        rew = rewards.to(device=self.device, dtype=torch.float32).reshape(t_steps, w_envs)
        dn = dones.to(device=self.device, dtype=torch.float32).reshape(t_steps, w_envs).clamp(0.0, 1.0)
        for s in range(t_steps):
            self.g_r.mul_(self.gamma * (1.0 - dn[s])).add_(rew[s])
            self.g_r_max.copy_(torch.maximum(self.g_r_max, self.g_r.abs().max()))
            bm = self.g_r.mean()
            bv = self.g_r.var(unbiased=False)
            bc = float(w_envs)
            delta = bm - self.rms.mean
            tc = self.rms.count + bc
            self.rms.mean.copy_(self.rms.mean + delta * bc / tc)
            self.rms.var.copy_((self.rms.var * self.rms.count + bv * bc + delta * delta * self.rms.count * bc / tc) / tc)
            self.rms.count.copy_(tc)

    def get_denominator(self) -> torch.Tensor:
        return torch.maximum(
            torch.sqrt(self.rms.var + self.eps),
            self.g_r_max / max(self.g_max, self.eps),
        ).squeeze()

    def get_scale(self) -> torch.Tensor:
        return (1.0 / self.get_denominator()).detach()

    def normalize(self, rewards: torch.Tensor) -> torch.Tensor:
        return rewards / self.get_denominator()

    def state_dict(self) -> dict[str, Any]:
        return {
            "rms": self.rms.state_dict(),
            "g_r": self.g_r,
            "g_r_max": self.g_r_max,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.rms.load_state_dict(state_dict["rms"])
        if self.g_r.shape != state_dict["g_r"].shape:
            self.g_r = torch.empty_like(state_dict["g_r"], device=self.device)
        self.g_r.copy_(state_dict["g_r"])
        self.g_r_max.copy_(state_dict["g_r_max"])


@triton.jit
def _fused_td_lambda_scan_kernel(
    REW_ptr,        # [H, W] FP32
    LOGP_ptr,       # [H, W] FP32 (when USE_ENTROPY)
    TERM_ptr,       # [H, W] bool/uint8
    DONE_ptr,       # [H, W] bool/uint8
    TRUNC_ptr,      # [H, W] bool/uint8
    BAD_ptr,        # [H, W] bool/uint8
    CEND_ptr,       # [H, W] bool/uint8 (when CLIP_END_PRE)
    V_NEXT_ptr,     # [H, W] FP32 (read when not FUSE_VMID_PAIR, else written!)
    V_MID_PAIR_ptr, # [2, (H-1)*W] FP32 (when FUSE_VMID_PAIR)
    V_H_MIN_ptr,    # [W] FP32 (when FUSE_VMID_PAIR)
    RSCALE_ptr,     # [1] FP32
    ALPHA_ptr,      # [1] FP32
    V_TARG_OUT_ptr, # [H, W] FP32
    V_VAL_OUT_ptr,  # [H, W] FP32
    H_steps: tl.constexpr,
    W_envs,
    gamma,
    td_lambda,
    v_bound,
    USE_ENTROPY: tl.constexpr,
    CLIP_END_PRE: tl.constexpr,
    HAS_V_BOUND: tl.constexpr,
    FUSE_VMID_PAIR: tl.constexpr,
    WRITE_V_NEXT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Single-launch fused Soft-TD(lambda) reverse scan (replaces 24-step Python loop -> 1 node!)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W_envs

    rscale = tl.load(RSCALE_ptr).to(tl.float32)
    alpha = tl.load(ALPHA_ptr).to(tl.float32) if USE_ENTROPY else 0.0
    one_m_lam = 1.0 - td_lambda
    hw_mid = (H_steps - 1) * W_envs

    g_next = tl.zeros((BLOCK_W,), dtype=tl.float32)
    td_ok = tl.full((BLOCK_W,), 1, dtype=tl.int1)

    for rev in range(H_steps):
        k = H_steps - 1 - rev
        off = k * W_envs + offs
        rew = tl.load(REW_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if USE_ENTROPY:
            lp = tl.load(LOGP_ptr + off, mask=mask, other=0.0).to(tl.float32)
            r_soft = rew * rscale - alpha * lp
        else:
            r_soft = rew * rscale

        term_b = tl.load(TERM_ptr + off, mask=mask, other=0).to(tl.int1)
        done_b = tl.load(DONE_ptr + off, mask=mask, other=0).to(tl.int1)
        trunc_b = tl.load(TRUNC_ptr + off, mask=mask, other=0).to(tl.int1)
        bad_b = tl.load(BAD_ptr + off, mask=mask, other=0).to(tl.int1)
        not_term = tl.where(term_b, 0.0, 1.0)
        not_done = tl.where(done_b, 0.0, 1.0)

        if FUSE_VMID_PAIR:
            if k == H_steps - 1:
                v_nxt = tl.load(V_H_MIN_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                v0 = tl.load(V_MID_PAIR_ptr + off, mask=mask, other=0.0).to(tl.float32)
                v1 = tl.load(V_MID_PAIR_ptr + hw_mid + off, mask=mask, other=0.0).to(tl.float32)
                v_nxt = tl.minimum(v0, v1)
            if HAS_V_BOUND:
                v_nxt = tl.minimum(tl.maximum(v_nxt, -v_bound), v_bound)
            if WRITE_V_NEXT:
                tl.store(V_NEXT_ptr + off, v_nxt, mask=mask)
        else:
            v_nxt = tl.load(V_NEXT_ptr + off, mask=mask, other=0.0).to(tl.float32)

        if k == H_steps - 1:
            g_k = r_soft + gamma * not_term * v_nxt
            ok_k = ~bad_b
        else:
            if CLIP_END_PRE:
                cend_b = tl.load(CEND_ptr + off, mask=mask, other=0).to(tl.int1)
                cont_boot = one_m_lam * v_nxt + td_lambda * g_next
                boot_term = tl.where(done_b, v_nxt, cont_boot)
                g_k = r_soft + gamma * not_term * boot_term
                ok_k = (~bad_b) & (term_b | cend_b | ((~trunc_b) & td_ok))
            else:
                g_k = r_soft + gamma * not_term * not_done * (one_m_lam * v_nxt + td_lambda * g_next)
                ok_k = (~bad_b) & (~trunc_b) & (term_b | td_ok)

        if HAS_V_BOUND:
            g_k = tl.minimum(tl.maximum(g_k, -v_bound), v_bound)

        tl.store(V_TARG_OUT_ptr + off, g_k, mask=mask)
        tl.store(V_VAL_OUT_ptr + off, tl.where(ok_k, 1.0, 0.0), mask=mask)
        g_next = g_k
        td_ok = ok_k


def fused_td_lambda_scan(
    rew_all: torch.Tensor,
    term_all: torch.Tensor,
    done_all: torch.Tensor,
    trunc_all: torch.Tensor,
    bad_all: torch.Tensor,
    v_next_all: torch.Tensor,
    v_targ_out: torch.Tensor,
    v_valid_out: torch.Tensor,
    *,
    rscale: torch.Tensor,
    alpha: torch.Tensor | None = None,
    logp_all: torch.Tensor | None = None,
    cend_all: torch.Tensor | None = None,
    v_mid_pair: torch.Tensor | None = None,
    v_H_min: torch.Tensor | None = None,
    gamma: float = 0.99,
    td_lambda: float = 0.95,
    v_bound: float | None = None,
    write_v_next: bool = True,
) -> None:
    """Single-launch fused Soft-TD(lambda) reverse scan over [H, W] (CUDA-Graph-safe, exact <1e-6)."""
    h_steps, w_envs = int(rew_all.shape[0]), int(rew_all.shape[1])
    use_ent = (logp_all is not None) and (alpha is not None)
    clip_end = cend_all is not None
    fuse_vmid = (v_mid_pair is not None) and (v_H_min is not None) and (not clip_end)
    block_w = 128
    _fused_td_lambda_scan_kernel[(triton.cdiv(w_envs, block_w),)](
        rew_all,
        logp_all if use_ent else rew_all,
        term_all,
        done_all,
        trunc_all,
        bad_all,
        cend_all if clip_end else term_all,
        v_next_all,
        v_mid_pair if fuse_vmid else v_next_all,
        v_H_min if fuse_vmid else v_next_all,
        rscale,
        alpha if use_ent else rscale,
        v_targ_out,
        v_valid_out,
        H_steps=h_steps,
        W_envs=w_envs,
        gamma=float(gamma),
        td_lambda=float(td_lambda),
        v_bound=float(v_bound) if v_bound is not None else 0.0,
        USE_ENTROPY=use_ent,
        CLIP_END_PRE=clip_end,
        HAS_V_BOUND=(v_bound is not None),
        FUSE_VMID_PAIR=fuse_vmid,
        WRITE_V_NEXT=bool(write_v_next and fuse_vmid),
        BLOCK_W=block_w,
        num_warps=4,
    )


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
    OUT_BF16: tl.constexpr = False,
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
        if not OUT_BF16:
            row_sq += tl.sum(tl.where(m, u * u + v * v, 0.0), axis=0)
        u_out = u.to(tl.bfloat16) if OUT_BF16 else u
        v_out = v.to(tl.bfloat16) if OUT_BF16 else v
        if TALL:
            # Store transposed: [2*N, HK, HM], so (row, offs) -> (offs, row)
            uv_stride = HK * HM
            tl.store(UV_ptr + (2 * n_idx) * uv_stride + offs * HM + row, u_out, mask=m)
            tl.store(UV_ptr + (2 * n_idx + 1) * uv_stride + offs * HM + row, v_out, mask=m)
        else:
            # Store normal: [2*N, HM, HK]
            uv_stride = HM * HK
            tl.store(UV_ptr + (2 * n_idx) * uv_stride + row * HK + offs, u_out, mask=m)
            tl.store(UV_ptr + (2 * n_idx + 1) * uv_stride + row * HK + offs, v_out, mask=m)
    if not OUT_BF16:
        tl.atomic_add(SQ_ptr + n_idx, row_sq)


@triton.jit
def _normuon_sq_sum_bf16_kernel(
    X_BF16_ptr, SQ_ptr,
    HM: tl.constexpr,
    HK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Joint Frobenius norm-sq across [2*N, HM, HK] BF16 planes: sq[n] = sum(u^2 + v^2)."""
    n_idx = tl.program_id(0)
    row = tl.program_id(1)
    uv_stride = HM * HK
    rsq = 0.0
    for c0 in range(0, HK, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < HK
        u = tl.load(X_BF16_ptr + (2 * n_idx) * uv_stride + row * HK + offs, mask=m, other=0.0).to(tl.float32)
        v = tl.load(X_BF16_ptr + (2 * n_idx + 1) * uv_stride + row * HK + offs, mask=m, other=0.0).to(tl.float32)
        rsq += tl.sum(tl.where(m, u * u + v * v, 0.0), axis=0)
    tl.atomic_add(SQ_ptr + n_idx, rsq)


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
    val = tl.load(UV_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(X_BF16_ptr + base + offs, (val * inv_nrm).to(tl.bfloat16), mask=m)


@triton.jit
def _normuon_rms_accum_kernel(
    X_BF16_ptr, ROW_SQ_ptr, TOT_SQ_ptr,
    HM: tl.constexpr,
    HK: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_C: tl.constexpr,
    INV_D_HALF: tl.constexpr = 0.0,
):
    """Compute exact Parseval row mean-sq = 0.5/D * sum_c(u^2 + v^2) & global sum-sq per matrix."""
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
        rsq += tl.sum(tl.where(m, u * u + v * v, 0.0), axis=0)
    scale_d = INV_D_HALF if INV_D_HALF > 0.0 else (0.25 / HK)
    row_mean_sq = rsq * scale_d
    tl.store(ROW_SQ_ptr + n_idx * HM + row, row_mean_sq)
    tl.atomic_add(TOT_SQ_ptr + n_idx, row_mean_sq * (1.0 / HM))


@triton.jit
def _normuon_rms_accum_white_kernel(
    U_BF16_ptr, B_BF16_ptr, USQ_ptr, BSQ_ptr, ROW_SQ_ptr, TOT_SQ_ptr,
    HM: tl.constexpr,
    HK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    INV_D_HALF: tl.constexpr = 0.0,
):
    """Single-pass Frobenius norm preservation (||U||_F^2, ||B||_F^2) + Parseval row/global RMS for whitened NorMuon."""
    n_idx = tl.program_id(0)
    row = tl.program_id(1)
    uv_stride = HM * HK
    usq = 0.0
    bsq = 0.0
    for c0 in range(0, HK, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < HK
        p_off = (2 * n_idx) * uv_stride + row * HK + offs
        m_off = (2 * n_idx + 1) * uv_stride + row * HK + offs
        up = tl.load(U_BF16_ptr + p_off, mask=m, other=0.0).to(tl.float32)
        um = tl.load(U_BF16_ptr + m_off, mask=m, other=0.0).to(tl.float32)
        bp = tl.load(B_BF16_ptr + p_off, mask=m, other=0.0).to(tl.float32)
        bm = tl.load(B_BF16_ptr + m_off, mask=m, other=0.0).to(tl.float32)
        usq += tl.sum(tl.where(m, up * up + um * um, 0.0), axis=0)
        bsq += tl.sum(tl.where(m, bp * bp + bm * bm, 0.0), axis=0)
    scale_d = INV_D_HALF if INV_D_HALF > 0.0 else (0.25 / HK)
    row_mean_sq = bsq * scale_d
    tl.store(ROW_SQ_ptr + n_idx * HM + row, row_mean_sq)
    tl.atomic_add(TOT_SQ_ptr + n_idx, row_mean_sq * (1.0 / HM))
    tl.atomic_add(USQ_ptr + n_idx, usq)
    tl.atomic_add(BSQ_ptr + n_idx, bsq)


@triton.jit
def _normuon_apply_sym_kernel(
    W_ptr, X_BF16_ptr, ROW_SQ_ptr, TOT_SQ_ptr,
    USQ_ptr, BSQ_ptr,
    INF_ptr, LR_ptr,
    ratio,
    wd,
    HM: tl.constexpr,
    HK: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_WHITE_NORM: tl.constexpr = False,
):
    """Fused sym unfold oa=0.5*(u+v), ob=0.5*(u-v) + Frobenius preserve + NorMuon RMS eq + WD + in-place W update."""
    n_idx = tl.program_id(0)
    row = tl.program_id(1)
    if tl.load(INF_ptr) > 0.5:
        return
    lr_val = tl.load(LR_ptr)
    step_scale = lr_val * ratio
    decay = 1.0 - lr_val * wd
    rsq_raw = tl.load(ROW_SQ_ptr + n_idx * HM + row)
    tsq_raw = tl.load(TOT_SQ_ptr + n_idx)
    if HAS_WHITE_NORM:
        u_n = tl.sqrt(tl.load(USQ_ptr + n_idx) + 1e-30)
        b_n = tl.sqrt(tl.load(BSQ_ptr + n_idx) + 1e-30)
        alpha = u_n / b_n
        a2 = alpha * alpha
        rms_row = tl.sqrt(a2 * rsq_raw + 1e-12)
        rms_all = tl.sqrt(a2 * tsq_raw + 1e-12)
        eff_s = step_scale * alpha * (rms_all / rms_row) * 0.5
    else:
        rms_row = tl.sqrt(rsq_raw + 1e-12)
        rms_all = tl.sqrt(tsq_raw + 1e-12)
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
        wa = tl.load(W_ptr + base_top + offs, mask=m, other=0.0) * decay - da
        wb = tl.load(W_ptr + base_top + HK + offs, mask=m, other=0.0) * decay - db
        tl.store(W_ptr + base_top + offs, wa, mask=m)
        tl.store(W_ptr + base_top + HK + offs, wb, mask=m)
        # Mirror bottom half [[B, A]]!
        tl.store(W_ptr + base_bot + offs, wb, mask=m)
        tl.store(W_ptr + base_bot + HK + offs, wa, mask=m)


@triton.jit
def _normuon_prep_gen_mom_kernel(
    G_ptr, M_ptr, NEST_TOP_ptr,
    INF_ptr, GS_ptr,
    mom,
    HM: tl.constexpr,
    D: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Coalesced momentum update on [2*HM, D] + Nesterov top-half output [HM, D] for SymEigenBasis NorMuon."""
    row = tl.program_id(0)
    ok = tl.load(INF_ptr) <= 0.5
    gs = tl.load(GS_ptr)
    base = row * D
    is_top = row < HM
    for c0 in range(0, D, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < D
        g = tl.load(G_ptr + base + offs, mask=m, other=0.0) * gs
        mo = tl.load(M_ptr + base + offs, mask=m, other=0.0)
        mn = mom * mo + (1.0 - mom) * g
        if ok:
            tl.store(M_ptr + base + offs, mn, mask=m)
        if is_top:
            tl.store(NEST_TOP_ptr + base + offs, g + mom * (mn - g), mask=m)


@triton.jit
def _normuon_gen_fold_kernel(
    NEST_TOP_ptr,
    PA_ptr, PB_ptr, WPCA_ptr, WPCB_ptr,
    MA_ptr, MB_ptr, WMCA_ptr, WMCB_ptr,
    UV_ptr, SQ_ptr,
    HM: tl.constexpr,
    D: tl.constexpr,
    Dp: tl.constexpr,
    Dm: tl.constexpr,
    D_BLK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    OUT_BF16: tl.constexpr = False,
):
    """Exact orthonormal eigenspace fold H_M N U^T -> zero-padded [2, HM, D_BLK] for SymEigenBasis NorMuon."""
    row = tl.program_id(0)
    row_in = row * D
    uv_stride = HM * D_BLK
    row_sq = 0.0
    for c0 in range(0, D_BLK, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        mb = offs < D_BLK
        mp = offs < Dp
        mm = offs < Dm

        pa = tl.load(PA_ptr + offs, mask=mp, other=0)
        pb = tl.load(PB_ptr + offs, mask=mp, other=0)
        pca = tl.load(WPCA_ptr + offs, mask=mp, other=0.0)
        pcb = tl.load(WPCB_ptr + offs, mask=mp, other=0.0)
        gp = tl.where(
            mp,
            pca * tl.load(NEST_TOP_ptr + row_in + pa, mask=mp, other=0.0)
            + pcb * tl.load(NEST_TOP_ptr + row_in + pb, mask=mp, other=0.0),
            0.0,
        )

        ma = tl.load(MA_ptr + offs, mask=mm, other=0)
        mb_i = tl.load(MB_ptr + offs, mask=mm, other=0)
        mca = tl.load(WMCA_ptr + offs, mask=mm, other=0.0)
        mcb = tl.load(WMCB_ptr + offs, mask=mm, other=0.0)
        gm = tl.where(
            mm,
            mca * tl.load(NEST_TOP_ptr + row_in + ma, mask=mm, other=0.0)
            + mcb * tl.load(NEST_TOP_ptr + row_in + mb_i, mask=mm, other=0.0),
            0.0,
        )

        if not OUT_BF16:
            row_sq += tl.sum(tl.where(mb, gp * gp + gm * gm, 0.0), axis=0)
        gp_out = gp.to(tl.bfloat16) if OUT_BF16 else gp
        gm_out = gm.to(tl.bfloat16) if OUT_BF16 else gm
        tl.store(UV_ptr + row * D_BLK + offs, gp_out, mask=mb)
        tl.store(UV_ptr + uv_stride + row * D_BLK + offs, gm_out, mask=mb)
    if not OUT_BF16:
        tl.atomic_add(SQ_ptr, row_sq)


@triton.jit
def _normuon_apply_gen_kernel(
    W_ptr, X_BF16_ptr,
    RKP_ptr, RKM_ptr, RCP_ptr, RCM_ptr,
    ROW_SQ_ptr, TOT_SQ_ptr,
    USQ_ptr, BSQ_ptr,
    INF_ptr, LR_ptr,
    ratio,
    wd,
    HM: tl.constexpr,
    D: tl.constexpr,
    D_BLK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_WHITE_NORM: tl.constexpr = False,
):
    """Exact eigenspace unfold H_M^T blkdiag(B_+, B_-) U + Frobenius preserve + NorMuon RMS eq + WD into W [2*HM, D]."""
    row = tl.program_id(0)
    if tl.load(INF_ptr) > 0.5:
        return
    lr_val = tl.load(LR_ptr)
    step_scale = lr_val * ratio
    decay = 1.0 - lr_val * wd
    rsq_raw = tl.load(ROW_SQ_ptr + row)
    tsq_raw = tl.load(TOT_SQ_ptr)
    inv_sqrt2 = 0.7071067811865476
    if HAS_WHITE_NORM:
        u_n = tl.sqrt(tl.load(USQ_ptr) + 1e-30)
        b_n = tl.sqrt(tl.load(BSQ_ptr) + 1e-30)
        alpha = u_n / b_n
        a2 = alpha * alpha
        rms_row = tl.sqrt(a2 * rsq_raw + 1e-12)
        rms_all = tl.sqrt(a2 * tsq_raw + 1e-12)
        eff_s = step_scale * alpha * (rms_all / rms_row) * inv_sqrt2
    else:
        rms_row = tl.sqrt(rsq_raw + 1e-12)
        rms_all = tl.sqrt(tsq_raw + 1e-12)
        eff_s = step_scale * (rms_all / rms_row) * inv_sqrt2

    base_top = row * D
    base_bot = (row + HM) * D
    p_row = row * D_BLK
    m_row = HM * D_BLK + row * D_BLK

    for c0 in range(0, D, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        m = offs < D
        kp = tl.load(RKP_ptr + offs, mask=m, other=0)
        km = tl.load(RKM_ptr + offs, mask=m, other=0)
        cp = tl.load(RCP_ptr + offs, mask=m, other=0.0)
        cm = tl.load(RCM_ptr + offs, mask=m, other=0.0)
        bp = tl.load(X_BF16_ptr + p_row + kp, mask=m, other=0.0).to(tl.float32)
        bm = tl.load(X_BF16_ptr + m_row + km, mask=m, other=0.0).to(tl.float32)
        up = cp * bp
        vm = cm * bm
        da = eff_s * (up + vm)
        db = eff_s * (up - vm)
        wt = tl.load(W_ptr + base_top + offs, mask=m, other=0.0) * decay - da
        wb = tl.load(W_ptr + base_bot + offs, mask=m, other=0.0) * decay - db
        tl.store(W_ptr + base_top + offs, wt, mask=m)
        tl.store(W_ptr + base_bot + offs, wb, mask=m)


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
def _eval_lr_schedule(
    step_i,
    lr_init,
    lr_peak,
    lr_end,
    warmup_steps,
    decay_steps,
    boost_mult,
    boost_hold,
    boost_decay,
    decay_start,
    lr_mid=0.0,
    lr_mid_step=0,
):
    if (lr_mid > 0.0) & (lr_mid_step > warmup_steps) & (decay_start <= 0):
        if warmup_steps > 0 and step_i < warmup_steps:
            frac = (step_i + 1).to(tl.float32) / warmup_steps
            lr = lr_init + (lr_peak - lr_init) * frac
        elif step_i < lr_mid_step:
            prog = (step_i - warmup_steps).to(tl.float32) / (lr_mid_step - warmup_steps)
            prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
            lr = lr_mid + (lr_peak - lr_mid) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))
        elif decay_steps <= lr_mid_step:
            lr = lr_mid
        else:
            prog = (step_i - lr_mid_step).to(tl.float32) / (decay_steps - lr_mid_step)
            prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
            lr = lr_end + (lr_mid - lr_end) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))
    elif decay_start > 0:
        if warmup_steps > 0 and step_i < warmup_steps:
            frac = (step_i + 1).to(tl.float32) / warmup_steps
            lr = lr_init + (lr_peak - lr_init) * frac
        elif step_i < decay_start or decay_steps <= 0:
            lr = lr_peak
        else:
            prog = (step_i - decay_start).to(tl.float32) / decay_steps
            prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
            lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))
    else:
        if warmup_steps > 0 and step_i < warmup_steps:
            frac = (step_i + 1).to(tl.float32) / warmup_steps
            lr = lr_init + (lr_peak - lr_init) * frac
        elif decay_steps <= warmup_steps:
            lr = lr_peak
        else:
            prog = (step_i - warmup_steps).to(tl.float32) / (decay_steps - warmup_steps)
            prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
            lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))

    if boost_mult != 1.0:
        if boost_decay > 0:
            rem = 1.0 - (step_i - boost_hold).to(tl.float32) / boost_decay
            rem = tl.minimum(tl.maximum(rem, 0.0), 1.0)
            bf = 1.0 + (boost_mult - 1.0) * rem
        else:
            bf = boost_mult if step_i < boost_hold else 1.0
        lr = lr * bf
    return lr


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
    boost_mult=1.0,
    boost_hold=0,
    boost_decay=0,
    decay_start=0,
    lr_mid=0.0,
    lr_mid_step=0,
):
    step_i = tl.load(STEP_ptr)
    lr = _eval_lr_schedule(
        step_i,
        lr_init,
        lr_peak,
        lr_end,
        warmup_steps,
        decay_steps,
        boost_mult,
        boost_hold,
        boost_decay,
        decay_start,
        lr_mid,
        lr_mid_step,
    )
    lr = lr * tl.load(LR_MULT_ptr)
    g_scale = 1.0
    if max_norm > 0.0:
        gn = tl.sqrt(tl.load(GNORM_SQ_ptr))
        if gn > max_norm:
            g_scale = max_norm / (gn + 1e-6)
    tl.store(LR_OUT_ptr, lr)
    tl.store(GSCALE_OUT_ptr, g_scale)


def eval_lr_schedule_scalar(
    step_i: int,
    *,
    lr_init: float,
    lr_peak: float,
    lr_end: float,
    warmup_steps: int = 0,
    decay_steps: int = 200000,
    lr_mult: float = 1.0,
    boost_mult: float = 1.0,
    boost_hold: int = 0,
    boost_decay: int = 0,
    decay_start: int = 0,
    lr_mid: float = 0.0,
    lr_mid_step: int = 0,
) -> float:
    """Host-side reference matching `_eval_lr_schedule` (warmup -> optional 2-phase anytime cosine)."""
    s = int(step_i)
    w = int(warmup_steps)
    d = int(decay_steps)
    ds = int(decay_start)
    lm = float(lr_mid)
    lms = int(lr_mid_step)
    if lm > 0.0 and lms > w and ds <= 0:
        if w > 0 and s < w:
            frac = float(s + 1) / float(w)
            lr = float(lr_init) + (float(lr_peak) - float(lr_init)) * frac
        elif s < lms:
            prog = min(max(float(s - w) / float(lms - w), 0.0), 1.0)
            lr = lm + (float(lr_peak) - lm) * 0.5 * (1.0 + math.cos(math.pi * prog))
        elif d <= lms:
            lr = lm
        else:
            prog = min(max(float(s - lms) / float(d - lms), 0.0), 1.0)
            lr = float(lr_end) + (lm - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))
    elif ds > 0:
        if w > 0 and s < w:
            frac = float(s + 1) / float(w)
            lr = float(lr_init) + (float(lr_peak) - float(lr_init)) * frac
        elif s < ds or d <= 0:
            lr = float(lr_peak)
        else:
            prog = min(max(float(s - ds) / float(d), 0.0), 1.0)
            lr = float(lr_end) + (float(lr_peak) - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))
    else:
        if w > 0 and s < w:
            frac = float(s + 1) / float(w)
            lr = float(lr_init) + (float(lr_peak) - float(lr_init)) * frac
        elif d <= w:
            lr = float(lr_peak)
        else:
            prog = min(max(float(s - w) / float(d - w), 0.0), 1.0)
            lr = float(lr_end) + (float(lr_peak) - float(lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))

    bm = float(boost_mult)
    if bm != 1.0:
        bh = int(boost_hold)
        bd = int(boost_decay)
        if bd > 0:
            rem = min(max(1.0 - float(s - bh) / float(bd), 0.0), 1.0)
            bf = 1.0 + (bm - 1.0) * rem
        else:
            bf = bm if s < bh else 1.0
        lr *= bf
    return float(lr * float(lr_mult))


@torch.no_grad()
def compute_lr_gscale(
    step_t: torch.Tensor,
    gnorm_sq_t: torch.Tensor,
    lr_mult_t: torch.Tensor,
    lr_out_t: torch.Tensor,
    gscale_out_t: torch.Tensor,
    *,
    lr_init: float,
    lr_peak: float,
    lr_end: float,
    warmup_steps: int = 0,
    decay_steps: int = 200000,
    max_norm: float = 0.0,
    boost_mult: float = 1.0,
    boost_hold: int = 0,
    boost_decay: int = 0,
    decay_start: int = 0,
    lr_mid: float = 0.0,
    lr_mid_step: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync, CUDA-Graph-safe wrapper around `_compute_lr_gscale_kernel`."""
    _compute_lr_gscale_kernel[(1,)](
        step_t,
        gnorm_sq_t,
        lr_mult_t,
        lr_out_t,
        gscale_out_t,
        float(lr_init),
        float(lr_peak),
        float(lr_end),
        int(warmup_steps),
        int(decay_steps),
        float(max_norm),
        float(boost_mult),
        int(boost_hold),
        int(boost_decay),
        int(decay_start),
        float(lr_mid),
        int(lr_mid_step),
        num_warps=1,
    )
    return lr_out_t, gscale_out_t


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
    boost_mult=1.0,
    boost_hold=0,
    boost_decay=0,
    decay_start=0,
    lr_mid=0.0,
    lr_mid_step=0,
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

    # Device-side warmup + optional early boost + hold-then-cosine / 2-phase anytime LR schedule
    lr = _eval_lr_schedule(
        step_i,
        lr_init,
        lr_peak,
        lr_end,
        warmup_steps,
        decay_steps,
        boost_mult,
        boost_hold,
        boost_decay,
        decay_start,
        lr_mid,
        lr_mid_step,
    )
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
    tau_mid=0.0,
    ema_mid_steps=0.0,
    ema_end_steps=0.0,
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
            if tau_mid > 0.0 and ema_mid_steps > 0.0:
                if sf <= ema_mid_steps:
                    frac = tl.minimum(tl.maximum(sf / ema_mid_steps, 0.0), 1.0)
                    d_tgt = (1.0 - tau_start) + ((1.0 - tau_mid) - (1.0 - tau_start)) * frac
                elif ema_end_steps > ema_mid_steps:
                    frac = tl.minimum(tl.maximum((sf - ema_mid_steps) / (ema_end_steps - ema_mid_steps), 0.0), 1.0)
                    d_tgt = (1.0 - tau_mid) + ((1.0 - tau) - (1.0 - tau_mid)) * frac
                else:
                    d_tgt = 1.0 - tau_mid
            else:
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


def eval_ema_tau_scalar(
    step_i: int,
    *,
    tau: float,
    tau_start: float | None = None,
    ema_ramp_steps: int = 0,
    tau_mid: float = 0.0,
    ema_mid_steps: int = 0,
    ema_end_steps: int = 0,
) -> float:
    """Host-side reference matching `_flat_bf16_and_polyak_kernel` (legacy & 2-phase anytime EMA)."""
    anneal = (tau_start is not None) and ((int(ema_ramp_steps) > 0) or (float(tau_mid) > 0.0 and int(ema_mid_steps) > 0))
    if not anneal:
        return float(tau)
    sf = float(step_i)
    ts = float(tau_start) if tau_start is not None else float(tau)
    tm = float(tau_mid)
    ms = float(ema_mid_steps)
    es = float(ema_end_steps)
    if tm > 0.0 and ms > 0.0:
        if sf <= ms:
            frac = min(max(sf / ms, 0.0), 1.0)
            d_tgt = (1.0 - ts) + ((1.0 - tm) - (1.0 - ts)) * frac
        elif es > ms:
            frac = min(max((sf - ms) / (es - ms), 0.0), 1.0)
            d_tgt = (1.0 - tm) + ((1.0 - float(tau)) - (1.0 - tm)) * frac
        else:
            d_tgt = 1.0 - tm
    else:
        frac = min(max((sf - 1.0) / float(max(int(ema_ramp_steps), 1)), 0.0), 1.0)
        d_tgt = (1.0 - ts) + ((1.0 - float(tau)) - (1.0 - ts)) * frac
    d_wu = sf / (sf + 7.0)
    return float(1.0 - min(d_tgt, d_wu))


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
    out_stride = int(y_out.shape[-1])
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
        out_stride,
        eps,
        ACT_SILU=act_silu,
        ADD_RES=res is not None,
        OUT_BF16=(y_out.dtype == torch.bfloat16),
        PAD_OUT=(out_stride > d),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def reduce_partial_dw_db(
    pdw: torch.Tensor,
    pdb: torch.Tensor | None,
    dw_out: torch.Tensor,
    db_out: torch.Tensor | None = None,
    *,
    e_num: int = 1,
    g_per_e: int | None = None,
) -> None:
    """Reduce non-atomic partial LN/RMS gradients `[E*G, D]` into `dw_out` (+ `db_out`)."""
    d = int(dw_out.shape[-1])
    g = int(g_per_e) if g_per_e is not None else (int(pdw.shape[0]) // e_num)
    has_db = (pdb is not None) and (db_out is not None)
    bc = 32
    bg = 64 if g >= 64 else max(16, int(triton.next_power_of_2(g)))
    _reduce_partial_dw_db_kernel[(triton.cdiv(d, bc), e_num)](
        pdw,
        pdb if has_db else pdw,
        dw_out,
        db_out if has_db else dw_out,
        E_NUM=e_num,
        G_PER_E=g,
        D=d,
        HAS_DB=has_db,
        BLOCK_G=bg,
        BLOCK_C=bc,
        num_warps=4,
    )


def unit_ln_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    gx_out: torch.Tensor | None,
    dw_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    *,
    act_silu: bool = False,
    partial_dw: torch.Tensor | None = None,
    partial_db: torch.Tensor | None = None,
    partial_accum: bool = False,
    partial_grid: int = 0,
    gx_scale: float = 1.0,
    shared_x: bool = False,
) -> None:
    if gy.ndim == 3:
        e_num, b_rows = int(gy.shape[0]), int(gy.shape[1])
    else:
        e_num, b_rows = 1, int(gy.shape[0])
    d = int(w.shape[-1])
    block_d = _next_pow2(d)
    do_partial = (partial_dw is not None) and (partial_db is not None)
    do_atomic = (not do_partial) and (dw_out is not None) and (db_out is not None)
    mode = (3 if partial_accum else 2) if do_partial else (1 if do_atomic else 0)
    do_gx = gx_out is not None

    if block_d <= 2048:
        tile_r = 8 if d <= 512 else 2
        num_tiles = triton.cdiv(b_rows, tile_r)
        if do_partial:
            g_per_e = int(partial_grid) if partial_grid > 0 else (int(partial_dw.shape[0]) // e_num)  # type: ignore[union-attr]
        elif mode == 1:
            sm_c = _get_sm_count(gy.device)
            g_per_e = min(num_tiles, max(1, sm_c // e_num))
        else:
            sm_c = _get_sm_count(gy.device)
            g_per_e = min(num_tiles, max(1, (2 * sm_c) // e_num))
        stride_gy = int(gy.stride(-2))
        stride_x = int(x.stride(-2))
        stride_gx = int(gx_out.stride(-2)) if do_gx else d  # type: ignore[union-attr]
        _unit_ln_bwd_2d_kernel[(e_num * g_per_e,)](
            gy,
            x,
            w,
            b,
            mean,
            rstd,
            gx_out if do_gx else x,
            dw_out if do_atomic else w,
            db_out if do_atomic else b,
            partial_dw if do_partial else w,
            partial_db if do_partial else b,
            b_rows,
            d,
            stride_gy,
            stride_x,
            stride_gx,
            float(gx_scale),
            ACT_SILU=act_silu,
            MODE=mode,
            DO_GX=do_gx,
            HAS_GX_SCALE=(gx_scale != 1.0),
            SHARED_X=shared_x,
            OUT_BF16=(gx_out.dtype == torch.bfloat16) if do_gx else False,  # type: ignore[union-attr]
            GRID_PER_E=g_per_e,
            TILE_R=tile_r,
            BLOCK_D=block_d,
            num_warps=_warps_for_block(block_d),
        )
        return

    assert gx_out is not None and (not do_partial) and (not shared_x)
    rows_per_cta = 16 if do_atomic else 4
    chunks = triton.cdiv(b_rows, rows_per_cta)
    _unit_ln_bwd_kernel[(e_num * chunks,)](
        gy,
        x,
        w,
        b,
        mean,
        rstd,
        gx_out,
        dw_out if do_atomic else w,
        db_out if do_atomic else b,
        b_rows,
        d,
        ACT_SILU=act_silu,
        DO_DW=do_atomic,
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
    out_stride = int(y_out.shape[-1])
    block_d = _next_pow2(d)
    _unit_rms_fwd_kernel[(e_num * b_rows,)](
        x,
        w,
        y_out,
        rrms_out,
        b_rows,
        d,
        out_stride,
        eps,
        OUT_BF16=(y_out.dtype == torch.bfloat16),
        PAD_OUT=(out_stride > d),
        BLOCK_D=block_d,
        num_warps=_warps_for_block(block_d),
    )


def unit_rms_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    rrms: torch.Tensor,
    gx_out: torch.Tensor | None,
    dw_out: torch.Tensor | None = None,
    *,
    partial_dw: torch.Tensor | None = None,
    partial_accum: bool = False,
    partial_grid: int = 0,
    gx_scale: float = 1.0,
    shared_x: bool = False,
) -> None:
    if gy.ndim == 3:
        e_num, b_rows = int(gy.shape[0]), int(gy.shape[1])
    else:
        e_num, b_rows = 1, int(gy.shape[0])
    d = int(w.shape[-1])
    block_d = _next_pow2(d)
    do_partial = partial_dw is not None
    do_atomic = (not do_partial) and (dw_out is not None)
    mode = (3 if partial_accum else 2) if do_partial else (1 if do_atomic else 0)
    do_gx = gx_out is not None

    if block_d <= 2048:
        tile_r = 8 if d <= 512 else 2
        num_tiles = triton.cdiv(b_rows, tile_r)
        if do_partial:
            g_per_e = int(partial_grid) if partial_grid > 0 else (int(partial_dw.shape[0]) // e_num)  # type: ignore[union-attr]
        elif mode == 1:
            sm_c = _get_sm_count(gy.device)
            g_per_e = min(num_tiles, max(1, sm_c // e_num))
        else:
            sm_c = _get_sm_count(gy.device)
            g_per_e = min(num_tiles, max(1, (2 * sm_c) // e_num))
        stride_gy = int(gy.stride(-2))
        stride_x = int(x.stride(-2))
        stride_gx = int(gx_out.stride(-2)) if do_gx else d  # type: ignore[union-attr]
        _unit_rms_bwd_2d_kernel[(e_num * g_per_e,)](
            gy,
            x,
            w,
            rrms,
            gx_out if do_gx else x,
            dw_out if do_atomic else w,
            partial_dw if do_partial else w,
            b_rows,
            d,
            stride_gy,
            stride_x,
            stride_gx,
            float(gx_scale),
            MODE=mode,
            DO_GX=do_gx,
            HAS_GX_SCALE=(gx_scale != 1.0),
            SHARED_X=shared_x,
            OUT_BF16=(gx_out.dtype == torch.bfloat16) if do_gx else False,  # type: ignore[union-attr]
            GRID_PER_E=g_per_e,
            TILE_R=tile_r,
            BLOCK_D=block_d,
            num_warps=_warps_for_block(block_d),
        )
        return

    assert gx_out is not None and (not do_partial) and (not shared_x)
    rows_per_cta = 16 if do_atomic else 4
    chunks = triton.cdiv(b_rows, rows_per_cta)
    _unit_rms_bwd_kernel[(e_num * chunks,)](
        gy,
        x,
        w,
        rrms,
        gx_out,
        dw_out if do_atomic else w,
        b_rows,
        d,
        DO_DW=do_atomic,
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
        boost_mult: float = 1.0,
        boost_hold: int = 0,
        boost_decay: int = 0,
        decay_start: int = 0,
        lr_mid: float = 0.0,
        lr_mid_step: int = 0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_norm: float = 0.0,
        tau: float = 0.0,
        tau_start: float | None = None,
        ema_ramp_steps: int = 0,
        tau_mid: float = 0.0,
        ema_mid_steps: int = 0,
        ema_end_steps: int = 0,
        opt_type: str = "adam",
        muon_indices: list[int] | None = None,
        muon_sym_indices: set[int] | None = None,
        muon_gen_bases: dict[int, Any] | None = None,
        white_indices: list[int] | None = None,
        weight_decay: float = 0.0,
        wd_exclude_indices: set[int] | None = None,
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
        self.boost_mult = float(boost_mult)
        self.boost_hold = int(boost_hold)
        self.boost_decay = int(boost_decay)
        self.decay_start = int(decay_start)
        self.lr_mid = float(lr_mid)
        self.lr_mid_step = int(lr_mid_step)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.max_norm = float(max_norm)
        self.tau = float(tau)
        self.tau_start = float(tau_start) if tau_start is not None else float(tau)
        self.ema_ramp_steps = int(ema_ramp_steps)
        self.tau_mid = float(tau_mid)
        self.ema_mid_steps = int(ema_mid_steps)
        self.ema_end_steps = int(ema_end_steps)
        self.anneal_ema = (tau_start is not None) and (
            (int(ema_ramp_steps) > 0) or (self.tau_mid > 0.0 and self.ema_mid_steps > 0)
        )
        self.opt_type = str(opt_type)
        self.muon_momentum = float(muon_momentum)
        self.muon_lr_mult = float(muon_lr_mult)
        self.muon_steps = max(1, min(int(muon_steps), 3))
        self.muon_sym_block = bool(muon_sym_block)
        self.weight_decay = float(weight_decay)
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

        # Build NorMuon element mask, optional per-layer whiteners, and shape-grouped view list
        self.muon_mask_t = torch.zeros((total,), dtype=torch.uint8, device=dev)
        self._muon_groups: list[tuple[tuple[int, int, bool, bool], list[int]]] = []
        self._muon_gen_bases: dict[int, Any] = dict(muon_gen_bases) if muon_gen_bases else {}
        self._white_C: dict[int, torch.Tensor] = {}
        self._white_C_bf16: dict[int, torch.Tensor] = {}
        self._white_C_pm: dict[int, torch.Tensor] = {}
        self._white_C_pm_bf16: dict[int, torch.Tensor] = {}
        self._white_C_pm_grp_bf16: dict[tuple[int, int, tuple[int, ...]], torch.Tensor] = {}
        self._white_C_gen: dict[int, torch.Tensor] = {}
        self._white_C_gen_bf16: dict[int, torch.Tensor] = {}
        self._adam_wd_indices: list[int] = []
        self._muon_streams: list[torch.cuda.Stream] = (
            [torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)]
            if (dev.type == "cuda" and self.opt_type == "normuon")
            else []
        )
        self._has_nonsym_muon = False
        self._has_primal_white = False
        white_set = set(white_indices) if white_indices else set()
        self.has_muon = (self.opt_type == "normuon") and bool(muon_indices)
        muon_set = set(muon_indices) if (self.has_muon and muon_indices) else set()
        if self.has_muon and muon_indices:
            by_key: dict[tuple[int, int, bool, bool], list[int]] = {}
            for idx_p in muon_indices:
                s, e, shp = offsets[idx_p]
                assert len(shp) in (2, 3), f"NorMuon param must be 2D/3D, got {shp}"
                self.muon_mask_t[s:e].fill_(1)
                m_d, n_d = int(shp[-2]), int(shp[-1])
                is_sym_sw = bool(self.muon_sym_block if muon_sym_indices is None else (idx_p in muon_sym_indices))
                is_sym_gen = (not is_sym_sw) and (idx_p in self._muon_gen_bases) and (len(shp) == 2) and (m_d % 2 == 0)
                if (not is_sym_sw) and (not is_sym_gen):
                    self._has_nonsym_muon = True
                is_wh = idx_p in white_set
                if is_wh:
                    assert len(shp) == 2, f"Whitened NorMuon currently supports 2D matrices, got {shp}"
                    if is_sym_gen:
                        basis = self._muon_gen_bases[idx_p]
                        d_blk = max(int(basis.d_plus_pad), int(basis.d_minus_pad))
                        c_gen = torch.zeros((2, d_blk, d_blk), dtype=torch.float32, device=dev)
                        dp, dm = int(basis.d_plus), int(basis.d_minus)
                        c_gen[0, :dp, :dp] = torch.eye(dp, dtype=torch.float32, device=dev)
                        c_gen[1, :dm, :dm] = torch.eye(dm, dtype=torch.float32, device=dev)
                        self._white_C_gen[idx_p] = c_gen
                        self._white_C_gen_bf16[idx_p] = c_gen.to(torch.bfloat16)
                        self._white_C[idx_p] = c_gen[0, :dp, :dp]
                    elif not (is_sym_sw and (m_d % 2 == 0) and (n_d % 2 == 0) and (max(m_d, n_d) >= 64)):
                        self._has_primal_white = True
                        eye_f = torch.eye(n_d, dtype=torch.float32, device=dev)
                        self._white_C[idx_p] = eye_f
                        self._white_C_bf16[idx_p] = eye_f.to(torch.bfloat16)
                by_key.setdefault((m_d, n_d, is_sym_sw, is_wh), []).append(idx_p)
            self._muon_groups = list(by_key.items())
            # Allocate contiguous group-packed [2*N, hk, hk] whiteners for fused sym-swap whitened groups!
            for (m_d, n_d, is_sym_sw, is_wh), idx_list in self._muon_groups:
                if is_sym_sw and is_wh and (m_d % 2 == 0) and (n_d % 2 == 0) and (max(m_d, n_d) >= 64):
                    hk = n_d // 2
                    n_g = len(idx_list)
                    eye_hk = torch.eye(hk, dtype=torch.float32, device=dev)
                    c_grp = eye_hk.unsqueeze(0).expand(2 * n_g, -1, -1).contiguous().clone()
                    c_grp_bf16 = c_grp.to(torch.bfloat16)
                    g_key = (m_d, n_d, tuple(idx_list))
                    self._white_C_pm_grp_bf16[g_key] = c_grp_bf16
                    for k_i, idx_p in enumerate(idx_list):
                        self._white_C_pm[idx_p] = c_grp[2 * k_i : 2 * k_i + 2]
                        self._white_C_pm_bf16[idx_p] = c_grp_bf16[2 * k_i : 2 * k_i + 2]
                        self._white_C[idx_p] = self._white_C_pm[idx_p][0]
        wd_excl = set(wd_exclude_indices) if wd_exclude_indices else set()
        if self.weight_decay > 0.0:
            for idx_p, (_, _, shp) in enumerate(offsets):
                if len(shp) >= 2 and (idx_p not in muon_set) and (idx_p not in wd_excl):
                    self._adam_wd_indices.append(idx_p)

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
            self._post_sync_fns: list[Any] = []
            self.sync_bf16_shadows()

    def register_post_sync_fn(self, fn: Any) -> None:
        """Register a CUDA-Graph-safe callback run after BF16 shadow refresh (e.g. padded weights)."""
        self._post_sync_fns.append(fn)
        fn()

    @torch.no_grad()
    def zero_grad(self) -> None:
        self.g_fp32.zero_()

    def current_lr(self, step_override: int | None = None) -> float:
        """Exact host-side evaluation of the active LR schedule at `step_t` (valid for Adam & NorMuon)."""
        step_i = int(self.step_t[0].item()) if step_override is None else int(step_override)
        # step_t increments at end of step(); report the LR applied on the most recent update (step_i - 1) if step_i > 0
        s = max(step_i - 1, 0) if step_override is None else max(step_i, 0)
        ws = int(self.warmup_steps)
        ds = int(self.decay_steps)
        dstart = int(self.decay_start)
        lr_mid = float(self.lr_mid)
        lr_mid_step = int(self.lr_mid_step)
        lr_init = float(self.lr_init)
        lr_peak = float(self.lr_peak)
        lr_end = float(self.lr_end)
        if lr_mid > 0.0 and lr_mid_step > ws and dstart <= 0:
            if ws > 0 and s < ws:
                lr = lr_init + (lr_peak - lr_init) * ((s + 1) / float(ws))
            elif s < lr_mid_step:
                prog = min(max((s - ws) / float(lr_mid_step - ws), 0.0), 1.0)
                lr = lr_mid + (lr_peak - lr_mid) * 0.5 * (1.0 + math.cos(math.pi * prog))
            elif ds <= lr_mid_step:
                lr = lr_mid
            else:
                prog = min(max((s - lr_mid_step) / float(ds - lr_mid_step), 0.0), 1.0)
                lr = lr_end + (lr_mid - lr_end) * 0.5 * (1.0 + math.cos(math.pi * prog))
        elif dstart > 0:
            if ws > 0 and s < ws:
                lr = lr_init + (lr_peak - lr_init) * ((s + 1) / float(ws))
            elif s < dstart or ds <= 0:
                lr = lr_peak
            else:
                prog = min(max((s - dstart) / float(ds), 0.0), 1.0)
                lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            if ws > 0 and s < ws:
                lr = lr_init + (lr_peak - lr_init) * ((s + 1) / float(ws))
            elif ds <= ws:
                lr = lr_peak
            else:
                prog = min(max((s - ws) / float(ds - ws), 0.0), 1.0)
                lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + math.cos(math.pi * prog))
        if self.boost_mult != 1.0:
            if self.boost_decay > 0:
                rem = min(max(1.0 - (s - int(self.boost_hold)) / float(self.boost_decay), 0.0), 1.0)
                bf = 1.0 + (float(self.boost_mult) - 1.0) * rem
            else:
                bf = float(self.boost_mult) if s < int(self.boost_hold) else 1.0
            lr *= bf
        return float(lr)

    @torch.no_grad()
    def sync_bf16_shadows(self) -> None:
        self.w_bf16.copy_(self.w_fp32)
        if self.has_target:
            self.tgt_bf16.copy_(self.tgt_fp32)
        for fn in self._post_sync_fns:
            fn()

    @torch.no_grad()
    def _step_normuon_groups(
        self, inf_t: torch.Tensor, lr_scale: float = 1.0, lr_mult_t: torch.Tensor | None = None
    ) -> None:
        """Polar-3/2 NorMuon update for grouped 2D/3D hidden matrices (zero host sync!)."""
        lrs = float(lr_scale)
        mult_t = lr_mult_t if lr_mult_t is not None else self.one_mult_t
        compute_lr_gscale(
            self.step_t,
            self.gnorm_sq_t,
            mult_t,
            self.lr_cur_t,
            self.gscale_cur_t,
            lr_init=self.lr_init * lrs,
            lr_peak=self.lr_peak * lrs,
            lr_end=self.lr_end * lrs,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            max_norm=self.max_norm,
            boost_mult=self.boost_mult,
            boost_hold=self.boost_hold,
            boost_decay=self.boost_decay,
            decay_start=self.decay_start,
            lr_mid=self.lr_mid * lrs,
            lr_mid_step=self.lr_mid_step,
        )
        ok = (inf_t[0] <= 0.5)
        lr_s = self.lr_cur_t[0]
        gs = self.gscale_cur_t[0]
        mom = self.muon_momentum
        wd = self.weight_decay

        def _run_one_group(m_dim: int, n_dim: int, is_sym_sw: bool, is_wh: bool, idx_list: list[int]) -> None:
            use_sym_ns = (
                is_sym_sw
                and (m_dim % 2 == 0)
                and (n_dim % 2 == 0)
                and (max(m_dim, n_dim) >= 64)
            )
            if use_sym_ns and self._step_normuon_sym_fused(m_dim, n_dim, idx_list, inf_t, is_wh=is_wh):
                return

            if (not is_sym_sw) and (m_dim % 2 == 0) and all(idx_p in self._muon_gen_bases for idx_p in idx_list):
                all_done = True
                for idx_p in idx_list:
                    if not self._step_normuon_gen_fused(m_dim, n_dim, idx_p, inf_t, is_wh=is_wh):
                        all_done = False
                        break
                if all_done:
                    return

            nests: list[torch.Tensor] = []
            slices: list[tuple[int, int, int]] = []  # (idx_p, start_batch, count)
            cur_b = 0
            for idx_p in idx_list:
                g = self.grad_views_fp32[idx_p] * gs
                m_buf = self.mom_views_fp32[idx_p]
                m_new = mom * m_buf + (1.0 - mom) * g
                nest = g + mom * (m_new - g)
                m_buf.copy_(torch.where(ok, m_new, m_buf))
                if is_wh:
                    # Exact PyTorch [out, in] transpose of XMimic `C @ G`: `nest @ C.T` (BF16 Tensor Core!)
                    nest = torch.mm(nest.to(torch.bfloat16), self._white_C_bf16[idx_p].t()).float()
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
            upd = (
                _polar_ns_sym(stack, steps=self.muon_steps)
                if use_sym_ns
                else _polar_ns_batched(stack, steps=self.muon_steps).float()
            )
            if is_wh:
                # Exact PyTorch [out, in] transpose of XMimic `C.T @ U` (BF16 TC) + Frobenius norm preservation
                outs_wh: list[torch.Tensor] = []
                for idx_p, sb, cnt in slices:
                    assert cnt == 1
                    u_k = upd[sb]
                    b_k = torch.mm(u_k.to(torch.bfloat16), self._white_C_bf16[idx_p]).float()
                    u_n = torch.sqrt(u_k.square().sum() + 1e-30)
                    b_n = torch.sqrt(b_k.square().sum() + 1e-30)
                    outs_wh.append((b_k * (u_n / b_n)).unsqueeze(0))
                upd = torch.cat(outs_wh, dim=0)

            # NorMuon per-output-neuron (per-row in PyTorch [out, in]) RMS equalization
            rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
            rms_all = torch.sqrt(upd.square().mean(dim=(-2, -1), keepdim=True) + 1e-12)
            upd = upd * (rms_all / rms_row)

            ratio = 0.2 * math.sqrt(float(max(m_dim, n_dim))) * self.muon_lr_mult
            step_scale = lr_s * ratio
            for idx_p, sb, cnt in slices:
                w = self.param_views_fp32[idx_p]
                u_slice = upd[sb] if cnt == 1 and w.ndim == 2 else upd[sb : sb + cnt]
                w_base = w * (1.0 - lr_s * wd) if wd > 0.0 else w
                w_new = w_base - step_scale * u_slice
                w.copy_(torch.where(ok, w_new, w))

        # KDA-v3: Run >= 3 independent Actor NorMuon groups as a 3-stream fork-join DAG inside the CUDA graph!
        if len(self._muon_groups) >= 3 and self._muon_streams:
            groups_sorted = sorted(
                self._muon_groups,
                key=lambda kv: -(kv[0][0] * kv[0][1] * min(kv[0][0], kv[0][1]) * len(kv[1])),
            )
            buckets: list[list[Any]] = [[], [], []]
            loads = [0.0, 0.0, 0.0]
            for kv in groups_sorted:
                bi_min = min(range(3), key=lambda i: loads[i])
                buckets[bi_min].append(kv)
                m_d, n_d, _, _ = kv[0]
                loads[bi_min] += float(m_d) * float(n_d) * float(min(m_d, n_d)) * float(len(kv[1]))
            cur_s = torch.cuda.current_stream(self.device)
            ev_fork = torch.cuda.Event()
            ev_fork.record(cur_s)
            ev_done: list[torch.cuda.Event] = []
            for s_idx in (0, 1):
                if buckets[s_idx + 1]:
                    aux_s = self._muon_streams[s_idx]
                    with torch.cuda.stream(aux_s):
                        aux_s.wait_event(ev_fork)
                        for (m_dim, n_dim, is_sym_sw, is_wh), idx_list in buckets[s_idx + 1]:
                            _run_one_group(m_dim, n_dim, is_sym_sw, is_wh, idx_list)
                        ev = torch.cuda.Event()
                        ev.record(aux_s)
                        ev_done.append(ev)
            for (m_dim, n_dim, is_sym_sw, is_wh), idx_list in buckets[0]:
                _run_one_group(m_dim, n_dim, is_sym_sw, is_wh, idx_list)
            for ev in ev_done:
                cur_s.wait_event(ev)
        else:
            for (m_dim, n_dim, is_sym_sw, is_wh), idx_list in self._muon_groups:
                _run_one_group(m_dim, n_dim, is_sym_sw, is_wh, idx_list)

        if wd > 0.0 and self._adam_wd_indices:
            for idx_p in self._adam_wd_indices:
                w = self.param_views_fp32[idx_p]
                w.copy_(torch.where(ok, w * (1.0 - lr_s * wd), w))

        if self.sym_proj is not None and (self._has_nonsym_muon or self._has_primal_white):
            self.sym_proj.project_grad(self.w_fp32)

    @torch.no_grad()
    def _step_normuon_sym_fused(
        self, m_dim: int, n_dim: int, idx_list: list[int], inf_t: torch.Tensor, *, is_wh: bool = False
    ) -> bool:
        """Ultra-fast fused Triton + BF16 Tensor-Core Polar-NS NorMuon for sym-tied matrices (with or without whitening!)."""
        dev = self.device
        hm, hk = m_dim // 2, n_dim // 2
        tall = hm > hk
        small_dim = hk if tall else hm
        key = (m_dim, n_dim, tuple(idx_list))
        if not hasattr(self, "_muon_sym_cache"):
            self._muon_sym_cache: dict[Any, dict[str, Any]] = {}
        cache = self._muon_sym_cache.get(key)
        if cache is None:
            n_tot = sum(1 if self.grad_views_fp32[i].ndim == 2 else int(self.grad_views_fp32[i].shape[0]) for i in idx_list)
            cache = {
                "n_tot": n_tot,
                "uv_fp32": None if is_wh else torch.empty((2 * n_tot, hm, hk), dtype=torch.float32, device=dev),
                "x_bf16": torch.empty((2 * n_tot, hm, hk), dtype=torch.bfloat16, device=dev),
                "x_bf16_2": torch.empty((2 * n_tot, hm, hk), dtype=torch.bfloat16, device=dev),
                "a_mat": torch.empty((2 * n_tot, small_dim, small_dim), dtype=torch.bfloat16, device=dev),
                "aa_mat": torch.empty((2 * n_tot, small_dim, small_dim), dtype=torch.bfloat16, device=dev),
                "b_mat": torch.empty((2 * n_tot, small_dim, small_dim), dtype=torch.bfloat16, device=dev),
                "bx_mat": torch.empty((2 * n_tot, hm, hk), dtype=torch.bfloat16, device=dev),
                "sq": torch.empty((n_tot,), dtype=torch.float32, device=dev),
                "u_sq": torch.empty((n_tot,), dtype=torch.float32, device=dev),
                "b_sq": torch.empty((n_tot,), dtype=torch.float32, device=dev),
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
        u_sq = cache["u_sq"]
        b_sq = cache["b_sq"]
        row_sq = cache["row_sq"]
        tot_sq = cache["tot_sq"]

        sq.zero_()
        block_c = min(256, triton.next_power_of_2(hk))
        cur_n = 0
        slices: list[tuple[int, int, int]] = []
        prep_dst = x_alt if is_wh else uv_fp32
        for idx_p in idx_list:
            g = self.grad_views_fp32[idx_p]
            m_buf = self.mom_views_fp32[idx_p]
            cnt = 1 if g.ndim == 2 else int(g.shape[0])
            _normuon_prep_sym_kernel[(cnt, hm)](
                g, m_buf, prep_dst[2 * cur_n :], sq[cur_n:],
                inf_t, self.gscale_cur_t,
                self.muon_momentum,
                HM=hm, HK=hk, TALL=False, BLOCK_C=block_c,
                OUT_BF16=is_wh,
                num_warps=4,
            )
            slices.append((idx_p, cur_n, cnt))
            cur_n += cnt

        mat_elems = hm * hk
        blk_n = 1024
        if is_wh:
            c_uv_bf16 = self._white_C_pm_grp_bf16[key]
            # Exact block-diagonal pre-whitening: [N_+ U^T, N_- V^T] (4x fewer FLOPs!)
            torch.bmm(x_alt, c_uv_bf16.transpose(-1, -2), out=bx_mat)
            _normuon_sq_sum_bf16_kernel[(n_tot, hm)](
                bx_mat, sq, HM=hm, HK=hk, BLOCK_C=block_c, num_warps=4,
            )
            _normuon_norm_cast_kernel[(n_tot, triton.cdiv(2 * mat_elems, blk_n))](
                bx_mat, sq, x_cur, MAT_ELEMS=mat_elems, BLOCK=blk_n, num_warps=4,
            )
        else:
            _normuon_norm_cast_kernel[(n_tot, triton.cdiv(2 * mat_elems, blk_n))](
                uv_fp32, sq, x_cur, MAT_ELEMS=mat_elems, BLOCK=blk_n, num_warps=4,
            )

        # Pure BF16 Tensor-Core Polar Express NS (zero FP32 HBM round-trips, zero transpose!)
        n_a = a_mat.numel()
        n_x = x_cur.numel()
        g_a = (triton.cdiv(n_a, 1024),)
        g_x = (triton.cdiv(n_x, 1024),)
        coeffs = _POLAR_COEFFS[: self.muon_steps]
        for idx_s, (ca, cb, cc) in enumerate(coeffs):
            if idx_s < len(coeffs) - 1:
                ca, cb, cc = ca / 1.01, cb / (1.01**3), cc / (1.01**5)
            if tall:
                torch.bmm(x_cur.transpose(-1, -2), x_cur, out=a_mat)
                torch.bmm(a_mat, a_mat, out=aa_mat)
                _bf16_lincomb_kernel[g_a](a_mat, aa_mat, b_mat, cb, cc, n_a, BLOCK=1024, num_warps=4)
                torch.bmm(x_cur, b_mat, out=bx_mat)
            else:
                torch.bmm(x_cur, x_cur.transpose(-1, -2), out=a_mat)
                torch.bmm(a_mat, a_mat, out=aa_mat)
                _bf16_lincomb_kernel[g_a](a_mat, aa_mat, b_mat, cb, cc, n_a, BLOCK=1024, num_warps=4)
                torch.bmm(b_mat, x_cur, out=bx_mat)
            _bf16_lincomb_kernel[g_x](x_cur, bx_mat, x_alt, ca, 1.0, n_x, BLOCK=1024, num_warps=4)
            x_cur, x_alt = x_alt, x_cur

        # Post-whiten (4x fewer FLOPs!) + Parseval row/global RMS + fused sym unfold & in-place W update!
        tot_sq.zero_()
        if is_wh:
            c_uv_bf16 = self._white_C_pm_grp_bf16[key]
            torch.bmm(x_cur, c_uv_bf16, out=bx_mat)
            u_sq.zero_()
            b_sq.zero_()
            _normuon_rms_accum_white_kernel[(n_tot, hm)](
                x_cur, bx_mat, u_sq, b_sq, row_sq, tot_sq,
                HM=hm, HK=hk, BLOCK_C=block_c, num_warps=4,
            )
            upd_src = bx_mat
        else:
            _normuon_rms_accum_kernel[(n_tot, hm)](
                x_cur, row_sq, tot_sq, HM=hm, HK=hk, TALL=False, BLOCK_C=block_c, num_warps=4,
            )
            upd_src = x_cur
        ratio = 0.2 * math.sqrt(float(max(m_dim, n_dim))) * self.muon_lr_mult
        wd_f = float(self.weight_decay)
        for idx_p, sb, cnt in slices:
            w = self.param_views_fp32[idx_p]
            _normuon_apply_sym_kernel[(cnt, hm)](
                w, upd_src[2 * sb :], row_sq[sb:], tot_sq[sb:],
                u_sq[sb:], b_sq[sb:],
                inf_t, self.lr_cur_t, ratio, wd_f,
                HM=hm, HK=hk, TALL=False, BLOCK_C=block_c,
                HAS_WHITE_NORM=is_wh,
                num_warps=4,
            )
        return True

    @torch.no_grad()
    def _step_normuon_gen_fused(
        self, m_dim: int, n_dim: int, idx_p: int, inf_t: torch.Tensor, *, is_wh: bool = False
    ) -> bool:
        """Exact Z_2 SymEigenBasis fused Triton + BF16 TC Polar-NS NorMuon for input layers (emb_w, ge0_w) — 4x fewer FLOPs!"""
        dev = self.device
        basis = self._muon_gen_bases[idx_p]
        hm = m_dim // 2
        d_in = int(basis.dim)
        dp, dm = int(basis.d_plus), int(basis.d_minus)
        d_blk = max(int(basis.d_plus_pad), int(basis.d_minus_pad))
        tall = hm > d_blk
        small_dim = d_blk if tall else hm
        if not hasattr(self, "_muon_gen_cache"):
            self._muon_gen_cache: dict[int, dict[str, Any]] = {}
        cache = self._muon_gen_cache.get(idx_p)
        if cache is None:
            cache = {
                "nest_top": torch.empty((hm, d_in), dtype=torch.float32, device=dev),
                "uv_fp32": None if is_wh else torch.empty((2, hm, d_blk), dtype=torch.float32, device=dev),
                "x_bf16": torch.empty((2, hm, d_blk), dtype=torch.bfloat16, device=dev),
                "x_bf16_2": torch.empty((2, hm, d_blk), dtype=torch.bfloat16, device=dev),
                "a_mat": torch.empty((2, small_dim, small_dim), dtype=torch.bfloat16, device=dev),
                "aa_mat": torch.empty((2, small_dim, small_dim), dtype=torch.bfloat16, device=dev),
                "b_mat": torch.empty((2, small_dim, small_dim), dtype=torch.bfloat16, device=dev),
                "bx_mat": torch.empty((2, hm, d_blk), dtype=torch.bfloat16, device=dev),
                "sq": torch.empty((1,), dtype=torch.float32, device=dev),
                "u_sq": torch.empty((1,), dtype=torch.float32, device=dev),
                "b_sq": torch.empty((1,), dtype=torch.float32, device=dev),
                "row_sq": torch.empty((1, hm), dtype=torch.float32, device=dev),
                "tot_sq": torch.empty((1,), dtype=torch.float32, device=dev),
            }
            self._muon_gen_cache[idx_p] = cache

        nest_top = cache["nest_top"]
        uv_fp32 = cache["uv_fp32"]
        x_cur = cache["x_bf16"]
        x_alt = cache["x_bf16_2"]
        a_mat = cache["a_mat"]
        aa_mat = cache["aa_mat"]
        b_mat = cache["b_mat"]
        bx_mat = cache["bx_mat"]
        sq = cache["sq"]
        u_sq = cache["u_sq"]
        b_sq = cache["b_sq"]
        row_sq = cache["row_sq"]
        tot_sq = cache["tot_sq"]

        g = self.grad_views_fp32[idx_p]
        m_buf = self.mom_views_fp32[idx_p]
        w = self.param_views_fp32[idx_p]
        block_d = min(256, triton.next_power_of_2(d_in))
        block_blk = min(256, triton.next_power_of_2(d_blk))

        # 1. Coalesced momentum update + top-half Nesterov
        _normuon_prep_gen_mom_kernel[(2 * hm,)](
            g, m_buf, nest_top,
            inf_t, self.gscale_cur_t,
            self.muon_momentum,
            HM=hm, D=d_in, BLOCK_C=block_d,
            num_warps=4,
        )

        # 2. Orthonormal SymEigenBasis fold H_M N U^T -> [2, hm, d_blk]
        sq.zero_()
        fold_dst = x_alt if is_wh else uv_fp32
        _normuon_gen_fold_kernel[(hm,)](
            nest_top,
            basis.plus_a, basis.plus_b, basis.w_plus_ca, basis.w_plus_cb,
            basis.minus_a, basis.minus_b, basis.w_minus_ca, basis.w_minus_cb,
            fold_dst, sq,
            HM=hm, D=d_in, Dp=dp, Dm=dm, D_BLK=d_blk,
            BLOCK_C=block_blk,
            OUT_BF16=is_wh,
            num_warps=4,
        )

        mat_elems = hm * d_blk
        blk_n = 1024
        if is_wh:
            c_gen_bf16 = self._white_C_gen_bf16[idx_p]
            torch.bmm(x_alt, c_gen_bf16.transpose(-1, -2), out=bx_mat)
            _normuon_sq_sum_bf16_kernel[(1, hm)](
                bx_mat, sq, HM=hm, HK=d_blk, BLOCK_C=block_blk, num_warps=4,
            )
            _normuon_norm_cast_kernel[(1, triton.cdiv(2 * mat_elems, blk_n))](
                bx_mat, sq, x_cur, MAT_ELEMS=mat_elems, BLOCK=blk_n, num_warps=4,
            )
        else:
            _normuon_norm_cast_kernel[(1, triton.cdiv(2 * mat_elems, blk_n))](
                uv_fp32, sq, x_cur, MAT_ELEMS=mat_elems, BLOCK=blk_n, num_warps=4,
            )

        # 3. Pure BF16 Tensor-Core Polar Express NS on [2, hm, d_blk] (4x fewer FLOPs!)
        n_a = a_mat.numel()
        n_x = x_cur.numel()
        g_a = (triton.cdiv(n_a, 1024),)
        g_x = (triton.cdiv(n_x, 1024),)
        coeffs = _POLAR_COEFFS[: self.muon_steps]
        for idx_s, (ca, cb, cc) in enumerate(coeffs):
            if idx_s < len(coeffs) - 1:
                ca, cb, cc = ca / 1.01, cb / (1.01**3), cc / (1.01**5)
            if tall:
                torch.bmm(x_cur.transpose(-1, -2), x_cur, out=a_mat)
                torch.bmm(a_mat, a_mat, out=aa_mat)
                _bf16_lincomb_kernel[g_a](a_mat, aa_mat, b_mat, cb, cc, n_a, BLOCK=1024, num_warps=4)
                torch.bmm(x_cur, b_mat, out=bx_mat)
            else:
                torch.bmm(x_cur, x_cur.transpose(-1, -2), out=a_mat)
                torch.bmm(a_mat, a_mat, out=aa_mat)
                _bf16_lincomb_kernel[g_a](a_mat, aa_mat, b_mat, cb, cc, n_a, BLOCK=1024, num_warps=4)
                torch.bmm(b_mat, x_cur, out=bx_mat)
            _bf16_lincomb_kernel[g_x](x_cur, bx_mat, x_alt, ca, 1.0, n_x, BLOCK=1024, num_warps=4)
            x_cur, x_alt = x_alt, x_cur

        # 4. Post-whiten + exact Parseval row/global RMS (denom = D = basis.dim!) + fused unfold & W update
        tot_sq.zero_()
        inv_d_half = 0.5 / float(d_in)
        if is_wh:
            c_gen_bf16 = self._white_C_gen_bf16[idx_p]
            torch.bmm(x_cur, c_gen_bf16, out=bx_mat)
            u_sq.zero_()
            b_sq.zero_()
            _normuon_rms_accum_white_kernel[(1, hm)](
                x_cur, bx_mat, u_sq, b_sq, row_sq, tot_sq,
                HM=hm, HK=d_blk, BLOCK_C=block_blk, INV_D_HALF=inv_d_half, num_warps=4,
            )
            upd_src = bx_mat
        else:
            _normuon_rms_accum_kernel[(1, hm)](
                x_cur, row_sq, tot_sq,
                HM=hm, HK=d_blk, TALL=False, BLOCK_C=block_blk, INV_D_HALF=inv_d_half, num_warps=4,
            )
            upd_src = x_cur

        ratio = 0.2 * math.sqrt(float(max(m_dim, n_dim))) * self.muon_lr_mult
        wd_f = float(self.weight_decay)
        _normuon_apply_gen_kernel[(hm,)](
            w, upd_src,
            basis.rev_kp, basis.rev_km, basis.rev_cp, basis.rev_cm,
            row_sq, tot_sq,
            u_sq, b_sq,
            inf_t, self.lr_cur_t, ratio, wd_f,
            HM=hm, D=d_in, D_BLK=d_blk, BLOCK_C=block_d,
            HAS_WHITE_NORM=is_wh,
            num_warps=4,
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
            boost_mult=self.boost_mult,
            boost_hold=self.boost_hold,
            boost_decay=self.boost_decay,
            decay_start=self.decay_start,
            lr_mid=self.lr_mid * lrs,
            lr_mid_step=self.lr_mid_step,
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
            tau_mid=float(self.tau_mid),
            ema_mid_steps=float(self.ema_mid_steps),
            ema_end_steps=float(self.ema_end_steps),
            num_warps=8,
        )
        for fn in self._post_sync_fns:
            fn()


# ============================================================================
# 6. MimicDuo-Pelvis Rollout Utilities (Sparse Goal, Obs Pack, RMS Clip,
#    Temperature Adam, Target Entropy, Actor-Only Failure Barrier)
# ============================================================================

_DEFAULT_Q0_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_default_q0(device: torch.device) -> torch.Tensor:
    t = _DEFAULT_Q0_CACHE.get(device)
    if t is None:
        from g1cuda.task_ops import DEFAULT_G1_Q0

        t = torch.as_tensor(DEFAULT_G1_Q0, dtype=torch.float32, device=device).contiguous()
        _DEFAULT_Q0_CACHE[device] = t
    return t


def parse_goal_offsets(val: Any) -> tuple[int, ...] | None:
    """Parse sparse future goal frame offsets (e.g. '0,1,2,3,8,16,28,44' or tuple of ints)."""
    if val is None:
        return None
    if isinstance(val, str):
        toks = [t.strip() for t in val.split(",") if t.strip()]
        if not toks:
            return None
        out = tuple(int(t) for t in toks)
    else:
        out = tuple(int(x) for x in val)
        if not out:
            return None
    if any(x < 0 for x in out):
        raise ValueError(f"goal_offsets must be non-negative integers, got {out}")
    return out


def resolve_target_entropy(
    action_dim: int,
    target_sigma: float = 0.15,
    target_entropy: float | None = None,
) -> float:
    if target_entropy is not None:
        return float(target_entropy)
    sigma = max(float(target_sigma), 1e-6)
    per_dim_entropy = 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)
    return float(action_dim) * per_dim_entropy


@triton.jit
def _store_bones_goal_frame_bf16(
    REF_ptr,
    Q0_ptr,
    fg,
    DST_ptr,
    dst_off,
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


@triton.jit
def _store_bones_goal_frame_f32(
    REF_ptr,
    Q0_ptr,
    fg,
    DST_ptr,
    dst_off,
):
    row = fg.to(tl.int64) * 71
    offs32 = tl.arange(0, 32)
    m29 = offs32 < 29
    qj = tl.load(REF_ptr + row + 7 + offs32, mask=m29, other=0.0).to(tl.float32)
    q0 = tl.load(Q0_ptr + offs32, mask=m29, other=0.0)
    qd = tl.load(REF_ptr + row + 42 + offs32, mask=m29, other=0.0).to(tl.float32)
    tl.store(DST_ptr + dst_off + offs32, qj - q0, mask=m29)
    tl.store(DST_ptr + dst_off + 29 + offs32, qd * 0.2, mask=m29)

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

    tl.store(DST_ptr + dst_off + 58, gx)
    tl.store(DST_ptr + dst_off + 59, gy)
    tl.store(DST_ptr + dst_off + 60, gz)
    tl.store(DST_ptr + dst_off + 61, wbx)
    tl.store(DST_ptr + dst_off + 62, wby)
    tl.store(DST_ptr + dst_off + 63, wbz)
    tl.store(DST_ptr + dst_off + 64, lhx)
    tl.store(DST_ptr + dst_off + 65, lhy)
    tl.store(DST_ptr + dst_off + 66, lhz)
    tl.store(DST_ptr + dst_off + 67, pz)


@triton.jit
def _fill_sparse_goal_kernel(
    FRAME_ptr,
    REF_LAST_ptr,
    GOAL_FEAT_ptr,
    GOAL_OFFSETS_ptr,
    Q0_ptr,
    AOBS_ptr,
    COBS_ptr,
    A_STRIDE: tl.constexpr,
    A_GREF_OFF: tl.constexpr,
    C_STRIDE: tl.constexpr,
    C_GREF_OFF: tl.constexpr,
    GOAL_STEPS: tl.constexpr,
    WRITE_A: tl.constexpr,
    WRITE_C: tl.constexpr,
    IS_BONES: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    b = tl.program_id(0)
    f0 = tl.load(FRAME_ptr + b)
    flast = tl.load(REF_LAST_ptr + f0)
    offs68 = tl.arange(0, 128)
    m68 = offs68 < 68
    for g in range(GOAL_STEPS):
        off_g = tl.load(GOAL_OFFSETS_ptr + g)
        fg = tl.minimum(f0 + off_g, flast)
        if IS_BONES:
            if OUT_BF16:
                if WRITE_A:
                    _store_bones_goal_frame_bf16(
                        GOAL_FEAT_ptr, Q0_ptr, fg, AOBS_ptr, b.to(tl.int64) * A_STRIDE + A_GREF_OFF + g * 68
                    )
                if WRITE_C:
                    _store_bones_goal_frame_bf16(
                        GOAL_FEAT_ptr, Q0_ptr, fg, COBS_ptr, b.to(tl.int64) * C_STRIDE + C_GREF_OFF + g * 68
                    )
            else:
                if WRITE_A:
                    _store_bones_goal_frame_f32(
                        GOAL_FEAT_ptr, Q0_ptr, fg, AOBS_ptr, b.to(tl.int64) * A_STRIDE + A_GREF_OFF + g * 68
                    )
                if WRITE_C:
                    _store_bones_goal_frame_f32(
                        GOAL_FEAT_ptr, Q0_ptr, fg, COBS_ptr, b.to(tl.int64) * C_STRIDE + C_GREF_OFF + g * 68
                    )
        else:
            gf_f32 = tl.load(GOAL_FEAT_ptr + fg.to(tl.int64) * 68 + offs68, mask=m68, other=0.0)
            gf = gf_f32.to(tl.bfloat16) if OUT_BF16 else gf_f32
            if WRITE_A:
                tl.store(AOBS_ptr + b.to(tl.int64) * A_STRIDE + A_GREF_OFF + g * 68 + offs68, gf, mask=m68)
            if WRITE_C:
                tl.store(COBS_ptr + b.to(tl.int64) * C_STRIDE + C_GREF_OFF + g * 68 + offs68, gf, mask=m68)


def fill_sparse_goal_inplace(
    frame_i32: torch.Tensor,
    ref_last_i32: torch.Tensor,
    goal_feat: torch.Tensor,
    goal_offsets_i32: torch.Tensor,
    *,
    aobs_buf: torch.Tensor | None = None,
    a_gref_off: int = 0,
    cobs_buf: torch.Tensor | None = None,
    c_gref_off: int = 0,
    q0: torch.Tensor | None = None,
) -> None:
    """Single-launch CUDA-Graph-safe Triton kernel filling sparse future goal features (BF16 or FP32)."""
    write_a = aobs_buf is not None
    write_c = cobs_buf is not None
    assert write_a or write_c
    f_i32 = frame_i32 if frame_i32.dtype == torch.int32 else frame_i32.to(torch.int32)
    b = int(f_i32.shape[0])
    g_steps = int(goal_offsets_i32.shape[0])
    is_bones = (goal_feat.shape[-1] == 71)
    ref_buf = aobs_buf if write_a else cobs_buf
    assert ref_buf is not None
    out_bf16 = (ref_buf.dtype == torch.bfloat16)
    if write_a and write_c:
        assert aobs_buf.dtype == cobs_buf.dtype  # type: ignore[union-attr]
    a_stride = int(aobs_buf.shape[1]) if write_a else int(cobs_buf.shape[1])  # type: ignore[union-attr]
    c_stride = int(cobs_buf.shape[1]) if write_c else a_stride
    q0_t = q0 if q0 is not None else _get_default_q0(f_i32.device)
    _fill_sparse_goal_kernel[(b,)](
        f_i32,
        ref_last_i32,
        goal_feat,
        goal_offsets_i32,
        q0_t,
        aobs_buf if write_a else cobs_buf,
        cobs_buf if write_c else aobs_buf,
        A_STRIDE=a_stride,
        A_GREF_OFF=int(a_gref_off),
        C_STRIDE=c_stride,
        C_GREF_OFF=int(c_gref_off),
        GOAL_STEPS=g_steps,
        WRITE_A=write_a,
        WRITE_C=write_c,
        IS_BONES=is_bones,
        OUT_BF16=out_bf16,
        num_warps=4,
    )


@triton.jit
def _pack_gsac_obs_v4_kernel(
    HIST_ptr,
    PROP_ptr,
    ANC_ptr,
    ORI_OVR_ptr,
    RERR_ptr,
    MBERR_ptr,
    FRAME_ptr,
    REF_LAST_ptr,
    GOAL_FEAT_ptr,
    GOAL_OFFSETS_ptr,
    Q0_ptr,
    FRIC_ptr,
    ENC_ptr,
    COM_ptr,
    AOBS_ptr,
    COBS_ptr,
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
    USE_GOAL_OFFSETS: tl.constexpr,
):
    b = tl.program_id(0)
    f0 = tl.load(FRAME_ptr + b)
    flast = tl.load(REF_LAST_ptr + f0)

    offs93 = tl.arange(0, 128)
    m93 = offs93 < 93
    p = tl.load(PROP_ptr + b * 93 + offs93, mask=m93, other=0.0)

    if WRITE_AOBS:
        if H_OBS == 1:
            tl.store(AOBS_ptr + b * AOBS_DIM + offs93, p.to(tl.bfloat16), mask=m93)
        else:
            for h in range(H_OBS):
                hp = tl.load(HIST_ptr + (b * H_OBS + h) * 93 + offs93, mask=m93, other=0.0)
                tl.store(AOBS_ptr + b * AOBS_DIM + h * 93 + offs93, hp, mask=m93)

    if WRITE_COBS:
        tl.store(COBS_ptr + b * COBS_DIM + offs93, p.to(tl.bfloat16), mask=m93)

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

    offs68 = tl.arange(0, 128)
    m68 = offs68 < 68
    for g in range(GOAL_STEPS):
        g_off = tl.load(GOAL_OFFSETS_ptr + g) if USE_GOAL_OFFSETS else g
        fg = tl.minimum(f0 + g_off, flast)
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
    goal_offsets_i32: torch.Tensor | None = None,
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
    use_go = goal_offsets_i32 is not None
    if use_go:
        assert int(goal_offsets_i32.shape[0]) == int(goal_steps)  # type: ignore[union-attr]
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
        goal_offsets_i32 if use_go else frame_i32,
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
        USE_GOAL_OFFSETS=use_go,
        num_warps=4,
    )


@torch.no_grad()
def rms_clip_inplace(
    g: torch.Tensor,
    kappa: float,
    stats_out: torch.Tensor | None = None,
) -> None:
    """O(B) zero-sync RMS row-norm clipping: clip ||g_i|| <= kappa * rms(||g||)."""
    norms_sq = (g * g).sum(dim=-1)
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


@triton.jit
def _temp_adam_step_kernel(
    LOG_TEMP_ptr,
    ALPHA_ptr,
    ENT_ptr,
    M_ptr,
    V_ptr,
    STEP_ptr,
    target_entropy,
    lr_init,
    lr_peak,
    lr_end,
    warmup_steps,
    decay_steps,
):
    """1-scalar CUDA-Graph-safe device-side Adam for SAC entropy temperature alpha."""
    step_i = tl.load(STEP_ptr)
    t = (step_i + 1).to(tl.float32)

    if warmup_steps > 0 and step_i < warmup_steps:
        frac = t / warmup_steps
        lr = lr_init + (lr_peak - lr_init) * frac
    elif decay_steps <= warmup_steps:
        lr = lr_peak
    else:
        prog = (step_i - warmup_steps).to(tl.float32) / (decay_steps - warmup_steps)
        prog = tl.minimum(tl.maximum(prog, 0.0), 1.0)
        lr = lr_end + (lr_peak - lr_end) * 0.5 * (1.0 + tl.cos(3.141592653589793 * prog))

    lt = tl.load(LOG_TEMP_ptr)
    alpha = tl.exp(lt)
    ent = tl.load(ENT_ptr)
    g = alpha * (ent - target_entropy)

    is_fin = (g == g) & (tl.abs(g) < 1e30)
    g_s = tl.where(is_fin, g, 0.0)
    m_old = tl.load(M_ptr)
    v_old = tl.load(V_ptr)
    m = tl.where(is_fin, 0.9 * m_old + 0.1 * g_s, m_old)
    v = tl.where(is_fin, 0.999 * v_old + 0.001 * g_s * g_s, v_old)
    bc1 = 1.0 - tl.extra.cuda.libdevice.pow(0.9, t)
    bc2 = 1.0 - tl.extra.cuda.libdevice.pow(0.999, t)
    lt_new = lt - (lr / bc1) * m / (tl.sqrt(v) * tl.rsqrt(bc2) + 1e-8)
    lt_new = tl.minimum(tl.maximum(lt_new, -12.0), 4.0)
    lt_out = tl.where(is_fin, lt_new, lt)
    tl.store(M_ptr, m)
    tl.store(V_ptr, v)
    tl.store(LOG_TEMP_ptr, lt_out)
    tl.store(ALPHA_ptr, tl.exp(lt_out))
    tl.store(STEP_ptr, step_i + 1)


@triton.jit
def _actor_fail_pen_grad_kernel(
    Q_ptr,
    REF_Q_ptr,
    P_ptr,
    WEIGHT_ptr,
    GQ_ptr,
    PEN_ptr,
    W,
    NQ: tl.constexpr,
    P_VAL,
    Z0,
    G0,
    INV_TAU_Z,
    INV_TAU_G,
    INV_SIG_Z0,
    INV_SIG_G0,
    ABS_EPS_SQ,
    P_IS_TENSOR: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ACCUM_GQ: tl.constexpr,
    WRITE_PEN: tl.constexpr,
    QUAT_WXYZ: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    w = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w < W
    w64 = w.to(tl.int64)
    row = w64 * NQ

    p_eff = tl.load(P_ptr).to(tl.float32) if P_IS_TENSOR else P_VAL
    col_x = 4 if QUAT_WXYZ else 3
    col_y = 5 if QUAT_WXYZ else 4

    qz = tl.load(Q_ptr + row + 2, mask=mask, other=0.0).to(tl.float32)
    qx = tl.load(Q_ptr + row + col_x, mask=mask, other=0.0).to(tl.float32)
    qy = tl.load(Q_ptr + row + col_y, mask=mask, other=0.0).to(tl.float32)

    rqz = tl.load(REF_Q_ptr + row + 2, mask=mask, other=0.0).to(tl.float32)
    rqx = tl.load(REF_Q_ptr + row + col_x, mask=mask, other=0.0).to(tl.float32)
    rqy = tl.load(REF_Q_ptr + row + col_y, mask=mask, other=0.0).to(tl.float32)

    z_err = qz - rqz
    gz = 2.0 * (qx * qx + qy * qy) - 1.0
    rgz = 2.0 * (rqx * rqx + rqy * rqy) - 1.0
    g_err = gz - rgz

    fin = (
        ((z_err - z_err) == 0.0)
        & ((g_err - g_err) == 0.0)
        & ((qx - qx) == 0.0)
        & ((qy - qy) == 0.0)
        & ((p_eff - p_eff) == 0.0)
    )
    z_s = tl.where(fin, z_err, 0.0)
    g_s = tl.where(fin, g_err, 0.0)
    qx_s = tl.where(fin, qx, 0.0)
    qy_s = tl.where(fin, qy, 0.0)

    if ABS_EPS_SQ > 0.0:
        dz = tl.sqrt(z_s * z_s + ABS_EPS_SQ)
        ddz = z_s / dz
        dg = tl.sqrt(g_s * g_s + ABS_EPS_SQ)
        ddg = g_s / dg
    else:
        dz = tl.abs(z_s)
        ddz = tl.where(z_s > 0.0, 1.0, tl.where(z_s < 0.0, -1.0, 0.0))
        dg = tl.abs(g_s)
        ddg = tl.where(g_s > 0.0, 1.0, tl.where(g_s < 0.0, -1.0, 0.0))

    uz = (Z0 - dz) * INV_TAU_Z
    ug = (G0 - dg) * INV_TAU_G
    ez = tl.extra.cuda.libdevice.exp(-tl.abs(uz))
    eg = tl.extra.cuda.libdevice.exp(-tl.abs(ug))
    iz = 1.0 / (1.0 + ez)
    ig = 1.0 / (1.0 + eg)
    pz = tl.where(uz >= 0.0, iz, ez * iz)
    om_pz = tl.where(uz >= 0.0, ez * iz, iz)
    pg = tl.where(ug >= 0.0, ig, eg * ig)
    om_pg = tl.where(ug >= 0.0, eg * ig, ig)

    sz_raw = pz * INV_SIG_Z0
    st_raw = pg * INV_SIG_G0
    sz = tl.minimum(1.0, sz_raw)
    st = tl.minimum(1.0, st_raw)
    c = sz * st

    if WRITE_PEN:
        pen = tl.where(fin, -p_eff * (1.0 - c), 0.0)
        tl.store(PEN_ptr + w64, pen, mask=mask)

    w_eff = tl.load(WEIGHT_ptr + w64, mask=mask, other=0.0).to(tl.float32) if HAS_WEIGHT else 1.0
    w_ok = fin & ((w_eff - w_eff) == 0.0)
    scale = tl.where(w_ok, w_eff * p_eff, 0.0)

    act_z = (dz > 0.0).to(tl.float32)
    act_g = (dg > 0.0).to(tl.float32)
    dr_dz = -scale * st * act_z * (sz_raw * om_pz * INV_TAU_Z) * ddz
    dr_dg = -scale * sz * act_g * (st_raw * om_pg * INV_TAU_G) * ddg

    dq_z = dr_dz
    dq_x = dr_dg * (4.0 * qx_s)
    dq_y = dr_dg * (4.0 * qy_s)

    if ACCUM_GQ:
        old_z = tl.load(GQ_ptr + row + 2, mask=mask, other=0.0).to(tl.float32)
        old_x = tl.load(GQ_ptr + row + col_x, mask=mask, other=0.0).to(tl.float32)
        old_y = tl.load(GQ_ptr + row + col_y, mask=mask, other=0.0).to(tl.float32)
        tl.store(GQ_ptr + row + 2, old_z + dq_z, mask=mask)
        tl.store(GQ_ptr + row + col_x, old_x + dq_x, mask=mask)
        tl.store(GQ_ptr + row + col_y, old_y + dq_y, mask=mask)
    else:
        tl.store(GQ_ptr + row + 2, dq_z, mask=mask)
        tl.store(GQ_ptr + row + col_x, dq_x, mask=mask)
        tl.store(GQ_ptr + row + col_y, dq_y, mask=mask)


def _smooth_abs_and_deriv(x: torch.Tensor, abs_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if abs_eps > 0.0:
        a = torch.sqrt(x * x + (abs_eps * abs_eps))
        return a, x / a
    return x.abs(), torch.sign(x)


def actor_fail_penalty(
    q: torch.Tensor,
    ref_q: torch.Tensor,
    *,
    P: float | torch.Tensor = 3.0,
    z0: float = 0.25,
    g0: float = 0.80,
    tau_z: float = 0.02,
    tau_g: float = 0.04,
    abs_eps: float = 0.0,
    quat_order: str = "xyzw",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable boundary survival penalty (actor objective ONLY, NOT multiplied by dt)."""
    if tau_z <= 0.0 or tau_g <= 0.0:
        raise ValueError(f"tau_z={tau_z} and tau_g={tau_g} must be > 0")
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")
    if isinstance(P, (int, float)) and float(P) == 0.0:
        zeros = torch.zeros(q.shape[:-1], dtype=q.dtype, device=q.device)
        ones = torch.ones(q.shape[:-1], dtype=q.dtype, device=q.device)
        return zeros, ones

    col_x, col_y = (4, 5) if quat_order == "wxyz" else (3, 4)
    z_err = q[..., 2] - ref_q[..., 2]
    qx, qy = q[..., col_x], q[..., col_y]
    rqx, rqy = ref_q[..., col_x], ref_q[..., col_y]
    gz = 2.0 * (qx * qx + qy * qy) - 1.0
    rgz = 2.0 * (rqx * rqx + rqy * rqy) - 1.0
    g_err = gz - rgz

    if abs_eps > 0.0:
        eps2 = float(abs_eps) * float(abs_eps)
        dz = torch.sqrt(z_err * z_err + eps2)
        dg = torch.sqrt(g_err * g_err + eps2)
    else:
        dz = z_err.abs()
        dg = g_err.abs()

    inv_tz = 1.0 / float(tau_z)
    inv_tg = 1.0 / float(tau_g)
    inv_sig_z0 = 1.0 + math.exp(-float(z0) * inv_tz)
    inv_sig_g0 = 1.0 + math.exp(-float(g0) * inv_tg)

    sz = torch.clamp(torch.sigmoid((float(z0) - dz) * inv_tz) * inv_sig_z0, max=1.0)
    st = torch.clamp(torch.sigmoid((float(g0) - dg) * inv_tg) * inv_sig_g0, max=1.0)
    c = sz * st
    p_val = P.to(dtype=q.dtype, device=q.device) if isinstance(P, torch.Tensor) else float(P)
    r_pen = -p_val * (1.0 - c)
    return r_pen, c


@torch.no_grad()
def compute_actor_fail_penalty_grad(
    q: torch.Tensor,
    ref_q: torch.Tensor,
    *,
    P: float | torch.Tensor = 3.0,
    z0: float = 0.25,
    g0: float = 0.80,
    tau_z: float = 0.02,
    tau_g: float = 0.04,
    abs_eps: float = 0.0,
    weight: torch.Tensor | None = None,
    gq_accum: torch.Tensor | None = None,
    out_pen: torch.Tensor | None = None,
    out_gq: torch.Tensor | None = None,
    quat_order: str = "xyzw",
    use_triton: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Analytical, CUDA-Graph-safe, zero-NaN gradient of actor-only boundary failure penalty."""
    if tau_z <= 0.0 or tau_g <= 0.0:
        raise ValueError(f"tau_z={tau_z} and tau_g={tau_g} must be > 0")
    if quat_order not in ("xyzw", "wxyz"):
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz', got {quat_order!r}")

    p_is_tensor = isinstance(P, torch.Tensor)
    if (not p_is_tensor) and float(P) == 0.0:
        if gq_accum is not None:
            if out_pen is not None:
                out_pen.zero_()
                return out_pen, gq_accum
            return None, gq_accum
        pen_z = out_pen.zero_() if out_pen is not None else torch.zeros(q.shape[:-1], dtype=q.dtype, device=q.device)
        gq_z = out_gq.zero_() if out_gq is not None else torch.zeros_like(q)
        return pen_z, gq_z

    inv_tz = 1.0 / float(tau_z)
    inv_tg = 1.0 / float(tau_g)
    inv_sig_z0 = 1.0 + math.exp(-float(z0) * inv_tz)
    inv_sig_g0 = 1.0 + math.exp(-float(g0) * inv_tg)

    if (
        use_triton
        and q.is_cuda
        and q.dtype == torch.float32
        and ref_q.dtype == torch.float32
        and q.ndim == 2
        and ref_q.shape == q.shape
        and q.is_contiguous()
        and ref_q.is_contiguous()
        and (gq_accum is None or (gq_accum.is_contiguous() and gq_accum.dtype == torch.float32 and gq_accum.shape == q.shape))
        and (out_gq is None or (out_gq.is_contiguous() and out_gq.dtype == torch.float32 and out_gq.shape == q.shape))
        and (out_pen is None or (out_pen.is_contiguous() and out_pen.dtype == torch.float32 and out_pen.shape == (q.shape[0],)))
        and (weight is None or (weight.is_cuda and weight.ndim == 1 and weight.shape[0] == q.shape[0] and weight.is_contiguous()))
    ):
        W, NQ = int(q.shape[0]), int(q.shape[1])
        accum_gq = gq_accum is not None
        if accum_gq:
            assert gq_accum is not None
            gq_dst = gq_accum
        else:
            gq_dst = out_gq.zero_() if out_gq is not None else torch.zeros_like(q)

        write_pen = (out_pen is not None) or (not accum_gq)
        pen_dst = (
            out_pen
            if out_pen is not None
            else (torch.empty((W,), dtype=torch.float32, device=q.device) if write_pen else q)
        )
        p_t = P.contiguous() if p_is_tensor else q
        w_t = weight if weight is not None else q
        block_w = 256
        _actor_fail_pen_grad_kernel[(triton.cdiv(W, block_w),)](
            q,
            ref_q,
            p_t,
            w_t,
            gq_dst,
            pen_dst,
            W,
            NQ=NQ,
            P_VAL=0.0 if p_is_tensor else float(P),
            Z0=float(z0),
            G0=float(g0),
            INV_TAU_Z=inv_tz,
            INV_TAU_G=inv_tg,
            INV_SIG_Z0=inv_sig_z0,
            INV_SIG_G0=inv_sig_g0,
            ABS_EPS_SQ=float(abs_eps) * float(abs_eps),
            P_IS_TENSOR=p_is_tensor,
            HAS_WEIGHT=(weight is not None),
            ACCUM_GQ=accum_gq,
            WRITE_PEN=write_pen,
            QUAT_WXYZ=(quat_order == "wxyz"),
            BLOCK_W=block_w,
            num_warps=4,
        )
        return (pen_dst if write_pen else None), gq_dst

    col_x, col_y = (4, 5) if quat_order == "wxyz" else (3, 4)
    z_err = q[..., 2] - ref_q[..., 2]
    qx, qy = q[..., col_x], q[..., col_y]
    rqx, rqy = ref_q[..., col_x], ref_q[..., col_y]
    gz = 2.0 * (qx * qx + qy * qy) - 1.0
    rgz = 2.0 * (rqx * rqx + rqy * rqy) - 1.0
    g_err = gz - rgz

    p_eff = P.to(dtype=q.dtype, device=q.device).reshape(()) if p_is_tensor else torch.tensor(float(P), dtype=q.dtype, device=q.device)
    fin = torch.isfinite(z_err) & torch.isfinite(g_err) & torch.isfinite(qx) & torch.isfinite(qy) & torch.isfinite(p_eff)
    zeros_s = torch.zeros_like(z_err)
    z_s = torch.where(fin, z_err, zeros_s)
    g_s = torch.where(fin, g_err, zeros_s)
    qx_s = torch.where(fin, qx, zeros_s)
    qy_s = torch.where(fin, qy, zeros_s)

    dz, ddz = _smooth_abs_and_deriv(z_s, float(abs_eps))
    dg, ddg = _smooth_abs_and_deriv(g_s, float(abs_eps))

    uz = (float(z0) - dz) * inv_tz
    ug = (float(g0) - dg) * inv_tg
    pz = torch.sigmoid(uz)
    om_pz = torch.sigmoid(-uz)
    pg = torch.sigmoid(ug)
    om_pg = torch.sigmoid(-ug)
    sz_raw = pz * inv_sig_z0
    st_raw = pg * inv_sig_g0
    sz = torch.clamp(sz_raw, max=1.0)
    st = torch.clamp(st_raw, max=1.0)
    c = sz * st

    r_pen = torch.where(fin, -p_eff * (1.0 - c), zeros_s)
    if out_pen is not None:
        out_pen.copy_(r_pen)
        r_pen = out_pen

    if weight is not None:
        w_t = weight.to(dtype=q.dtype, device=q.device)
        w_ok = fin & torch.isfinite(w_t)
        scale = torch.where(w_ok, w_t * p_eff, zeros_s)
    else:
        scale = torch.where(fin, p_eff.expand_as(z_s), zeros_s)

    act_z = (dz > 0.0).to(q.dtype)
    act_g = (dg > 0.0).to(q.dtype)
    dr_dz = -scale * st * act_z * (sz_raw * om_pz * inv_tz) * ddz
    dr_dg = -scale * sz * act_g * (st_raw * om_pg * inv_tg) * ddg

    dq_z = dr_dz
    dq_x = dr_dg * (4.0 * qx_s)
    dq_y = dr_dg * (4.0 * qy_s)

    if gq_accum is not None:
        gq_accum[..., 2].add_(dq_z)
        gq_accum[..., col_x].add_(dq_x)
        gq_accum[..., col_y].add_(dq_y)
        return r_pen, gq_accum

    gq_dst = out_gq.zero_() if out_gq is not None else torch.zeros_like(q)
    gq_dst[..., 2].copy_(dq_z)
    gq_dst[..., col_x].copy_(dq_x)
    gq_dst[..., col_y].copy_(dq_y)
    return r_pen, gq_dst
