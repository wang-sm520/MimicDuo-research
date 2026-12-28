"""Exact Involution Eigenspace (Sym-Hadamard) & Low-Register Persistent Norm Kernels for KDA v2.

Mathematical foundation (100% exact, zero approximation for any `--sym` equivariant/invariant network):
  For any weight W obeying P_out W P_in = W with P_out = swap_map(2M) and orthonormal involution
  eigenspace basis U = [U_+; U_-] (U U^T = U^T U = I_D, P_in U^T = U^T diag(+I, -I)):
      H_M W U^T = block_diag(W_+, W_-),    H_M = (1/sqrt(2)) [[I_M, I_M], [I_M, -I_M]].
  This splits EVERY linear layer (Actor Pyramid, Actor Embedder, GoalEncoder, Critic SimBa,
  Critic Embedder) into two independent half-width GEMMs (EXACT 2.00x FLOP & weight reduction)
  with the orthogonal butterfly fused directly into UnitLayerNorm / UnitRMSNorm (ZERO extra HBM traffic!).

Also fixes the RTX 5090 (sm_120) 168-register occupancy collapse in `_unit_ln_bwd_2d_kernel` and
`_unit_rms_bwd_2d_kernel` via 1-row-per-iteration persistent CTA loops (~48-64 regs, exact 170-SM wave)
and fuses Actor Emb-RMS backward with proprio-only obs_norm backward + hoisted GoalEncoder gz capture.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl

from .fast_kernels import FastRunningNorm, _get_sm_count, _next_pow2, _warps_for_block
from .sym import SymMap

_INV_SQRT2 = tl.constexpr(0.7071067811865476)
_SQRT2 = tl.constexpr(1.4142135623730951)


def _warps_sym(block: int) -> int:
    if block <= 128:
        return 2
    if block <= 512:
        return 4
    return 8


# ============================================================================
# 1. General Involution Eigenspace Basis & Branchless Weight/Grad Pack Kernels
# ============================================================================


class SymEigenBasis:
    """Precomputed branchless orthonormal eigenspace tables for an arbitrary SymMap involution."""

    def __init__(self, sym_map: SymMap, device: torch.device, *, pad_align: int = 32):
        p = np.asarray(sym_map[0], dtype=np.int64)
        s = np.asarray(sym_map[1], dtype=np.float32)
        d = len(p)
        pairs = [(i, int(p[i]), float(s[i])) for i in range(d) if i < p[i]]
        evens = [i for i in range(d) if p[i] == i and s[i] > 0.0]
        odds = [i for i in range(d) if p[i] == i and s[i] < 0.0]

        n_p = len(pairs)
        n_e = len(evens)
        n_o = len(odds)
        dp = n_p + n_e
        dm = n_p + n_o
        dp_pad = ((dp + pad_align - 1) // pad_align) * pad_align
        dm_pad = ((dm + pad_align - 1) // pad_align) * pad_align

        c = math.sqrt(0.5)
        sq2 = math.sqrt(2.0)

        # Forward activation transform tables:
        #   x_plus[k]  = x_plus_ca[k]  * x[plus_a[k]]  + x_plus_cb[k]  * x[plus_b[k]]
        #   x_minus[k] = x_minus_ca[k] * x[minus_a[k]] + x_minus_cb[k] * x[minus_b[k]]
        # Weight transform tables (for W_top = W[:M, :]):
        #   W_plus[:, k]  = w_plus_ca[k]  * W_top[:, plus_a[k]]  + w_plus_cb[k]  * W_top[:, plus_b[k]]
        #   W_minus[:, k] = w_minus_ca[k] * W_top[:, minus_a[k]] + w_minus_cb[k] * W_top[:, minus_b[k]]
        plus_a = np.zeros(dp, dtype=np.int32)
        plus_b = np.zeros(dp, dtype=np.int32)
        x_plus_ca = np.zeros(dp, dtype=np.float32)
        x_plus_cb = np.zeros(dp, dtype=np.float32)
        w_plus_ca = np.zeros(dp, dtype=np.float32)
        w_plus_cb = np.zeros(dp, dtype=np.float32)

        minus_a = np.zeros(dm, dtype=np.int32)
        minus_b = np.zeros(dm, dtype=np.int32)
        x_minus_ca = np.zeros(dm, dtype=np.float32)
        x_minus_cb = np.zeros(dm, dtype=np.float32)
        w_minus_ca = np.zeros(dm, dtype=np.float32)
        w_minus_cb = np.zeros(dm, dtype=np.float32)

        # Reverse activation / dW tables (for every original col d in 0..D-1):
        #   gx[d]      = rev_cp[d] * gx_plus[rev_kp[d]] + rev_cm[d] * gx_minus[rev_km[d]]
        #   dW_top[:,d]= c * (rev_cp[d] * Gp[:, rev_kp[d]] + rev_cm[d] * Gm[:, rev_km[d]])
        #   dW_bot[:,d]= c * (rev_cp[d] * Gp[:, rev_kp[d]] - rev_cm[d] * Gm[:, rev_km[d]])
        rev_kp = np.zeros(d, dtype=np.int32)
        rev_km = np.zeros(d, dtype=np.int32)
        rev_cp = np.zeros(d, dtype=np.float32)
        rev_cm = np.zeros(d, dtype=np.float32)

        for k, (i, j, sg) in enumerate(pairs):
            plus_a[k] = i
            plus_b[k] = j
            x_plus_ca[k] = c
            x_plus_cb[k] = sg * c
            w_plus_ca[k] = 1.0
            w_plus_cb[k] = sg

            minus_a[k] = i
            minus_b[k] = j
            x_minus_ca[k] = c
            x_minus_cb[k] = -sg * c
            w_minus_ca[k] = 1.0
            w_minus_cb[k] = -sg

            rev_kp[i] = k
            rev_km[i] = k
            rev_cp[i] = c
            rev_cm[i] = c

            rev_kp[j] = k
            rev_km[j] = k
            rev_cp[j] = sg * c
            rev_cm[j] = -sg * c

        for r, i in enumerate(evens):
            k = n_p + r
            plus_a[k] = i
            plus_b[k] = i
            x_plus_ca[k] = 1.0
            x_plus_cb[k] = 0.0
            w_plus_ca[k] = sq2
            w_plus_cb[k] = 0.0

            rev_kp[i] = k
            rev_km[i] = 0
            rev_cp[i] = 1.0
            rev_cm[i] = 0.0

        for r, i in enumerate(odds):
            k = n_p + r
            minus_a[k] = i
            minus_b[k] = i
            x_minus_ca[k] = 1.0
            x_minus_cb[k] = 0.0
            w_minus_ca[k] = sq2
            w_minus_cb[k] = 0.0

            rev_kp[i] = 0
            rev_km[i] = k
            rev_cp[i] = 0.0
            rev_cm[i] = 1.0

        self.dim = int(d)
        self.n_pairs = int(n_p)
        self.d_plus = int(dp)
        self.d_minus = int(dm)
        self.d_plus_pad = int(dp_pad)
        self.d_minus_pad = int(dm_pad)
        self.device = device

        self.plus_a = torch.as_tensor(plus_a, dtype=torch.int32, device=device)
        self.plus_b = torch.as_tensor(plus_b, dtype=torch.int32, device=device)
        self.x_plus_ca = torch.as_tensor(x_plus_ca, dtype=torch.float32, device=device)
        self.x_plus_cb = torch.as_tensor(x_plus_cb, dtype=torch.float32, device=device)
        self.w_plus_ca = torch.as_tensor(w_plus_ca, dtype=torch.float32, device=device)
        self.w_plus_cb = torch.as_tensor(w_plus_cb, dtype=torch.float32, device=device)

        self.minus_a = torch.as_tensor(minus_a, dtype=torch.int32, device=device)
        self.minus_b = torch.as_tensor(minus_b, dtype=torch.int32, device=device)
        self.x_minus_ca = torch.as_tensor(x_minus_ca, dtype=torch.float32, device=device)
        self.x_minus_cb = torch.as_tensor(x_minus_cb, dtype=torch.float32, device=device)
        self.w_minus_ca = torch.as_tensor(w_minus_ca, dtype=torch.float32, device=device)
        self.w_minus_cb = torch.as_tensor(w_minus_cb, dtype=torch.float32, device=device)

        self.rev_kp = torch.as_tensor(rev_kp, dtype=torch.int32, device=device)
        self.rev_km = torch.as_tensor(rev_km, dtype=torch.int32, device=device)
        self.rev_cp = torch.as_tensor(rev_cp, dtype=torch.float32, device=device)
        self.rev_cm = torch.as_tensor(rev_cm, dtype=torch.float32, device=device)


@triton.jit
def _pack_sym_weight_swap_kernel(
    W_ptr,       # [E, 2M, 2K] FP32 or BF16
    WPM_ptr,     # [E, 2, M, K] BF16 out
    M,
    K,
    BLOCK_K: tl.constexpr,
):
    em = tl.program_id(0)
    kblk = tl.program_id(1)
    e = em // M
    m = em - e * M
    offs_k = kblk * BLOCK_K + tl.arange(0, BLOCK_K)
    mk = offs_k < K
    # Read top half row m of member e: A = W[e, m, 0..K), B = W[e, m, K..2K)
    row_base = (e * (2 * M) + m) * (2 * K)
    a = tl.load(W_ptr + row_base + offs_k, mask=mk, other=0.0).to(tl.float32)
    b = tl.load(W_ptr + row_base + K + offs_k, mask=mk, other=0.0).to(tl.float32)
    p_base = (e * 2 * M + m) * K
    m_base = ((e * 2 + 1) * M + m) * K
    tl.store(WPM_ptr + p_base + offs_k, (a + b).to(tl.bfloat16), mask=mk)
    tl.store(WPM_ptr + m_base + offs_k, (a - b).to(tl.bfloat16), mask=mk)


@triton.jit
def _add_sym_dw_swap_kernel(
    GPM_ptr,     # [E, 2, M, K] BF16 in
    G32_ptr,     # [E, 2M, 2K] FP32 in/out
    M,
    K,
    BLOCK_K: tl.constexpr,
):
    em = tl.program_id(0)
    kblk = tl.program_id(1)
    e = em // M
    m = em - e * M
    offs_k = kblk * BLOCK_K + tl.arange(0, BLOCK_K)
    mk = offs_k < K
    p_base = (e * 2 * M + m) * K
    m_base = ((e * 2 + 1) * M + m) * K
    gp = tl.load(GPM_ptr + p_base + offs_k, mask=mk, other=0.0).to(tl.float32)
    gm = tl.load(GPM_ptr + m_base + offs_k, mask=mk, other=0.0).to(tl.float32)
    da = 0.5 * (gp + gm)
    db = 0.5 * (gp - gm)

    top_base = (e * (2 * M) + m) * (2 * K)
    bot_base = (e * (2 * M) + m + M) * (2 * K)
    tl.store(G32_ptr + top_base + offs_k, tl.load(G32_ptr + top_base + offs_k, mask=mk, other=0.0) + da, mask=mk)
    tl.store(G32_ptr + top_base + K + offs_k, tl.load(G32_ptr + top_base + K + offs_k, mask=mk, other=0.0) + db, mask=mk)
    tl.store(G32_ptr + bot_base + offs_k, tl.load(G32_ptr + bot_base + offs_k, mask=mk, other=0.0) + db, mask=mk)
    tl.store(G32_ptr + bot_base + K + offs_k, tl.load(G32_ptr + bot_base + K + offs_k, mask=mk, other=0.0) + da, mask=mk)


@triton.jit
def _pack_sym_weight_gen_kernel(
    W_ptr,         # [E, 2M, D] FP32 or BF16
    PA_ptr, PB_ptr, PCA_ptr, PCB_ptr,  # [Dp]
    MA_ptr, MB_ptr, MCA_ptr, MCB_ptr,  # [Dm]
    WP_ptr,        # [E, M, Dp_pad] BF16 out
    WM_ptr,        # [E, M, Dm_pad] BF16 out
    M,
    D,
    Dp,
    Dm,
    Dp_pad,
    Dm_pad,
    BLOCK_K: tl.constexpr,
):
    em = tl.program_id(0)
    kblk = tl.program_id(1)
    e = em // M
    m = em - e * M
    offs = kblk * BLOCK_K + tl.arange(0, BLOCK_K)
    w_row = (e * (2 * M) + m) * D

    # Plus block
    mp_pad = offs < Dp_pad
    mp = offs < Dp
    pa = tl.load(PA_ptr + offs, mask=mp, other=0)
    pb = tl.load(PB_ptr + offs, mask=mp, other=0)
    ca = tl.load(PCA_ptr + offs, mask=mp, other=0.0)
    cb = tl.load(PCB_ptr + offs, mask=mp, other=0.0)
    wa = tl.load(W_ptr + w_row + pa, mask=mp, other=0.0).to(tl.float32)
    wb = tl.load(W_ptr + w_row + pb, mask=mp, other=0.0).to(tl.float32)
    wp = tl.where(mp, ca * wa + cb * wb, 0.0)
    tl.store(WP_ptr + (e * M + m) * Dp_pad + offs, wp.to(tl.bfloat16), mask=mp_pad)

    # Minus block
    mm_pad = offs < Dm_pad
    mm = offs < Dm
    ma = tl.load(MA_ptr + offs, mask=mm, other=0)
    mb = tl.load(MB_ptr + offs, mask=mm, other=0)
    mca = tl.load(MCA_ptr + offs, mask=mm, other=0.0)
    mcb = tl.load(MCB_ptr + offs, mask=mm, other=0.0)
    wma = tl.load(W_ptr + w_row + ma, mask=mm, other=0.0).to(tl.float32)
    wmb = tl.load(W_ptr + w_row + mb, mask=mm, other=0.0).to(tl.float32)
    wm = tl.where(mm, mca * wma + mcb * wmb, 0.0)
    tl.store(WM_ptr + (e * M + m) * Dm_pad + offs, wm.to(tl.bfloat16), mask=mm_pad)


@triton.jit
def _add_sym_dw_gen_kernel(
    GP_ptr,        # [E, M, Dp_pad] BF16 in
    GM_ptr,        # [E, M, Dm_pad] BF16 in
    RKP_ptr, RKM_ptr, RCP_ptr, RCM_ptr,  # [D]
    G32_ptr,       # [E, 2M, D] FP32 in/out
    M,
    D,
    Dp_pad,
    Dm_pad,
    BLOCK_D: tl.constexpr,
):
    em = tl.program_id(0)
    dblk = tl.program_id(1)
    e = em // M
    m = em - e * M
    offs = dblk * BLOCK_D + tl.arange(0, BLOCK_D)
    md = offs < D

    kp = tl.load(RKP_ptr + offs, mask=md, other=0)
    km = tl.load(RKM_ptr + offs, mask=md, other=0)
    cp = tl.load(RCP_ptr + offs, mask=md, other=0.0)
    cm = tl.load(RCM_ptr + offs, mask=md, other=0.0)

    gp = tl.load(GP_ptr + (e * M + m) * Dp_pad + kp, mask=md, other=0.0).to(tl.float32)
    gm = tl.load(GM_ptr + (e * M + m) * Dm_pad + km, mask=md, other=0.0).to(tl.float32)
    tp = cp * gp
    tm = cm * gm
    d_top = _INV_SQRT2 * (tp + tm)
    d_bot = _INV_SQRT2 * (tp - tm)

    top_base = (e * (2 * M) + m) * D
    bot_base = (e * (2 * M) + m + M) * D
    tl.store(G32_ptr + top_base + offs, tl.load(G32_ptr + top_base + offs, mask=md, other=0.0) + d_top, mask=md)
    tl.store(G32_ptr + bot_base + offs, tl.load(G32_ptr + bot_base + offs, mask=md, other=0.0) + d_bot, mask=md)


def pack_sym_weight_swap(w: torch.Tensor, w_pm_out: torch.Tensor) -> None:
    if w.ndim == 2:
        e_num, m2, k2 = 1, int(w.shape[0]), int(w.shape[1])
    else:
        e_num, m2, k2 = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    m, k = m2 // 2, k2 // 2
    bk = 128
    _pack_sym_weight_swap_kernel[(e_num * m, triton.cdiv(k, bk))](
        w, w_pm_out, m, k, BLOCK_K=bk, num_warps=4
    )


def add_sym_dw_swap(g_pm: torch.Tensor, g32_out: torch.Tensor) -> None:
    if g32_out.ndim == 2:
        e_num, m2, k2 = 1, int(g32_out.shape[0]), int(g32_out.shape[1])
    else:
        e_num, m2, k2 = int(g32_out.shape[0]), int(g32_out.shape[1]), int(g32_out.shape[2])
    m, k = m2 // 2, k2 // 2
    bk = 128
    _add_sym_dw_swap_kernel[(e_num * m, triton.cdiv(k, bk))](
        g_pm, g32_out, m, k, BLOCK_K=bk, num_warps=4
    )


def pack_sym_weight_gen(
    w: torch.Tensor, basis: SymEigenBasis, wp_out: torch.Tensor, wm_out: torch.Tensor
) -> None:
    if w.ndim == 2:
        e_num, m2, d = 1, int(w.shape[0]), int(w.shape[1])
    else:
        e_num, m2, d = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    m = m2 // 2
    bk = 128
    max_pad = max(basis.d_plus_pad, basis.d_minus_pad)
    _pack_sym_weight_gen_kernel[(e_num * m, triton.cdiv(max_pad, bk))](
        w,
        basis.plus_a, basis.plus_b, basis.w_plus_ca, basis.w_plus_cb,
        basis.minus_a, basis.minus_b, basis.w_minus_ca, basis.w_minus_cb,
        wp_out, wm_out,
        m, d, basis.d_plus, basis.d_minus, basis.d_plus_pad, basis.d_minus_pad,
        BLOCK_K=bk, num_warps=4,
    )


def add_sym_dw_gen(
    gp: torch.Tensor, gm: torch.Tensor, basis: SymEigenBasis, g32_out: torch.Tensor
) -> None:
    if g32_out.ndim == 2:
        e_num, m2, d = 1, int(g32_out.shape[0]), int(g32_out.shape[1])
    else:
        e_num, m2, d = int(g32_out.shape[0]), int(g32_out.shape[1]), int(g32_out.shape[2])
    m = m2 // 2
    bd = 128
    _add_sym_dw_gen_kernel[(e_num * m, triton.cdiv(d, bd))](
        gp, gm,
        basis.rev_kp, basis.rev_km, basis.rev_cp, basis.rev_cm,
        g32_out,
        m, d, basis.d_plus_pad, basis.d_minus_pad,
        BLOCK_D=bd, num_warps=4,
    )


# ============================================================================
# 2. Fused Swap-Butterfly UnitLayerNorm Fwd & Low-Reg Persistent Bwd (V2.1+V2.3)
# ============================================================================


@triton.jit
def _unit_ln_fwd_sym_kernel(
    ZPM_ptr,     # [E, 2, B, M] BF16 (or [2, B, M] when E=1; supports strided pm plane!)
    W_ptr,       # [E, 2M] FP32 (symmetric: W[e, 0:M] == W[e, M:2M])
    B_ptr,       # [E, 2M] FP32
    RESPM_ptr,   # [E, 2, B, M] BF16 (optional, already in Hadamard basis!)
    YPM_ptr,     # [E, 2, B, M] BF16 out
    MEAN_ptr,    # [E, B] FP32
    RSTD_ptr,    # [E, B] FP32
    B_rows,
    M,
    STRIDE_Z_E,
    STRIDE_Z_PM,
    STRIDE_Y_E,
    STRIDE_Y_PM,
    STRIDE_R_E,
    STRIDE_R_PM,
    eps,
    ACT_SILU: tl.constexpr,
    ADD_RES: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused (zp,zm) -> (x0,x1) -> exact UnitLN (+SiLU) -> (yp,ym) (+res_pm) in ONE pass!"""
    row = tl.program_id(0)
    e = row // B_rows
    r = row - e * B_rows
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M

    zp_off = e * STRIDE_Z_E + r * M + offs
    zm_off = zp_off + STRIDE_Z_PM
    zp = tl.load(ZPM_ptr + zp_off, mask=mask, other=0.0).to(tl.float32)
    zm = tl.load(ZPM_ptr + zm_off, mask=mask, other=0.0).to(tl.float32)

    x0 = _INV_SQRT2 * (zp + zm)
    x1 = _INV_SQRT2 * (zp - zm)
    inv_d = 0.5 / M
    mean = (tl.sum(tl.where(mask, x0, 0.0), axis=0) + tl.sum(tl.where(mask, x1, 0.0), axis=0)) * inv_d
    xc0 = tl.where(mask, x0 - mean, 0.0)
    xc1 = tl.where(mask, x1 - mean, 0.0)
    var = (tl.sum(xc0 * xc0, axis=0) + tl.sum(xc1 * xc1, axis=0)) * inv_d
    rstd = tl.rsqrt(var + eps)

    # Load symmetric w, b ONCE (only M floats instead of 2M!)
    w_off = e * (2 * M) + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    u0 = (xc0 * rstd) * w + b
    u1 = (xc1 * rstd) * w + b
    if ACT_SILU:
        a0 = u0 * tl.sigmoid(u0)
        a1 = u1 * tl.sigmoid(u1)
    else:
        a0 = u0
        a1 = u1

    yp = _INV_SQRT2 * (a0 + a1)
    ym = _INV_SQRT2 * (a0 - a1)
    if ADD_RES:
        rp_off = e * STRIDE_R_E + r * M + offs
        yp = yp + tl.load(RESPM_ptr + rp_off, mask=mask, other=0.0).to(tl.float32)
        ym = ym + tl.load(RESPM_ptr + rp_off + STRIDE_R_PM, mask=mask, other=0.0).to(tl.float32)

    if SAVE_STATS:
        tl.store(MEAN_ptr + row, mean)
        tl.store(RSTD_ptr + row, rstd)
    yp_off = e * STRIDE_Y_E + r * M + offs
    tl.store(YPM_ptr + yp_off, yp.to(tl.bfloat16), mask=mask)
    tl.store(YPM_ptr + yp_off + STRIDE_Y_PM, ym.to(tl.bfloat16), mask=mask)


@triton.jit
def _unit_ln_bwd_sym_kernel(
    GYPM_ptr,    # [E, 2, B, M] BF16
    ZPM_ptr,     # [E, 2, B, M] BF16
    W_ptr,       # [E, 2M] FP32
    B_ptr,       # [E, 2M] FP32
    MEAN_ptr,    # [E, B] FP32
    RSTD_ptr,    # [E, B] FP32
    GZPM_ptr,    # [E, 2, B, M] BF16 out
    DW_ptr,      # [E, 2M] FP32 atomic out (MODE=1)
    DB_ptr,      # [E, 2M] FP32 atomic out (MODE=1)
    PDW_ptr,     # [E*GRID_PER_E, M] FP32 partial out (MODE=2/3)
    PDB_ptr,     # [E*GRID_PER_E, M] FP32 partial out (MODE=2/3)
    B_rows,
    M,
    STRIDE_GY_E,
    STRIDE_GY_PM,
    STRIDE_Z_E,
    STRIDE_Z_PM,
    STRIDE_GZ_E,
    STRIDE_GZ_PM,
    ACT_SILU: tl.constexpr,
    MODE: tl.constexpr,          # 0=no_dw, 1=atomic, 2=partial_init, 3=partial_accum
    GRID_PER_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """1-row-per-iter persistent CTA sym-butterfly LN backward (tuned for RTX 5090 sm_120!)."""
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    w_off = e * (2 * M) + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    if MODE > 0:
        dw_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    z_ebase = e * STRIDE_Z_E
    gy_ebase = e * STRIDE_GY_E
    gz_ebase = e * STRIDE_GZ_E
    mr_ebase = e * B_rows
    inv_d = 0.5 / M

    r = local_pid
    while r < B_rows:
        row_off = r * M + offs
        zp = tl.load(ZPM_ptr + z_ebase + row_off, mask=mask, other=0.0).to(tl.float32)
        zm = tl.load(ZPM_ptr + z_ebase + STRIDE_Z_PM + row_off, mask=mask, other=0.0).to(tl.float32)
        gyp = tl.load(GYPM_ptr + gy_ebase + row_off, mask=mask, other=0.0).to(tl.float32)
        gym = tl.load(GYPM_ptr + gy_ebase + STRIDE_GY_PM + row_off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN_ptr + mr_ebase + r)
        rstd = tl.load(RSTD_ptr + mr_ebase + r)

        x0 = _INV_SQRT2 * (zp + zm)
        x1 = _INV_SQRT2 * (zp - zm)
        gy0 = _INV_SQRT2 * (gyp + gym)
        gy1 = _INV_SQRT2 * (gyp - gym)

        xh0 = tl.where(mask, (x0 - mean) * rstd, 0.0)
        xh1 = tl.where(mask, (x1 - mean) * rstd, 0.0)

        if ACT_SILU:
            u0 = xh0 * w + b
            s0 = tl.sigmoid(u0)
            gu0 = tl.where(mask, gy0 * (s0 * (1.0 + u0 * (1.0 - s0))), 0.0)
            u1 = xh1 * w + b
            s1 = tl.sigmoid(u1)
            gu1 = tl.where(mask, gy1 * (s1 * (1.0 + u1 * (1.0 - s1))), 0.0)
        else:
            gu0 = tl.where(mask, gy0, 0.0)
            gu1 = tl.where(mask, gy1, 0.0)

        if MODE > 0:
            dw_acc += 0.5 * (gu0 * xh0 + gu1 * xh1)
            db_acc += 0.5 * (gu0 + gu1)

        gxh0 = gu0 * w
        gxh1 = gu1 * w
        c1 = (tl.sum(gxh0, axis=0) + tl.sum(gxh1, axis=0)) * inv_d
        c2 = (tl.sum(gxh0 * xh0, axis=0) + tl.sum(gxh1 * xh1, axis=0)) * inv_d
        gx0 = rstd * (gxh0 - c1 - xh0 * c2)
        gx1 = rstd * (gxh1 - c1 - xh1 * c2)

        gxp = _INV_SQRT2 * (gx0 + gx1)
        gxm = _INV_SQRT2 * (gx0 - gx1)
        tl.store(GZPM_ptr + gz_ebase + row_off, gxp.to(tl.bfloat16), mask=mask)
        tl.store(GZPM_ptr + gz_ebase + STRIDE_GZ_PM + row_off, gxm.to(tl.bfloat16), mask=mask)
        r += GRID_PER_E

    if MODE == 1:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask)
        tl.atomic_add(DW_ptr + w_off + M, dw_acc, mask=mask)
        tl.atomic_add(DB_ptr + w_off, db_acc, mask=mask)
        tl.atomic_add(DB_ptr + w_off + M, db_acc, mask=mask)
    elif MODE == 2:
        poff = pid * M + offs
        tl.store(PDW_ptr + poff, dw_acc, mask=mask)
        tl.store(PDB_ptr + poff, db_acc, mask=mask)
    elif MODE == 3:
        poff = pid * M + offs
        dw_acc += tl.load(PDW_ptr + poff, mask=mask, other=0.0)
        db_acc += tl.load(PDB_ptr + poff, mask=mask, other=0.0)
        tl.store(PDW_ptr + poff, dw_acc, mask=mask)
        tl.store(PDB_ptr + poff, db_acc, mask=mask)


@triton.jit
def _reduce_partial_dw_db_sym_kernel(
    PDW_ptr,    # [E*G, M] FP32
    PDB_ptr,    # [E*G, M] FP32
    DW_ptr,     # [E, 2M] FP32
    DB_ptr,     # [E, 2M] FP32
    G_PER_E: tl.constexpr,
    M,
    HAS_DB: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    cid = tl.program_id(0)
    e = tl.program_id(1)
    offs_c = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mc = offs_c < M
    offs_g = tl.arange(0, BLOCK_G)
    sdw = tl.zeros((BLOCK_C,), dtype=tl.float32)
    if HAS_DB:
        sdb = tl.zeros((BLOCK_C,), dtype=tl.float32)
    base_g = e * G_PER_E
    for g0 in range(0, G_PER_E, BLOCK_G):
        g_idx = g0 + offs_g
        mask = (g_idx < G_PER_E)[:, None] & mc[None, :]
        poff = (base_g + g_idx)[:, None] * M + offs_c[None, :]
        sdw += tl.sum(tl.load(PDW_ptr + poff, mask=mask, other=0.0), axis=0)
        if HAS_DB:
            sdb += tl.sum(tl.load(PDB_ptr + poff, mask=mask, other=0.0), axis=0)
    w0 = e * (2 * M) + offs_c
    w1 = w0 + M
    tl.store(DW_ptr + w0, tl.load(DW_ptr + w0, mask=mc, other=0.0) + sdw, mask=mc)
    tl.store(DW_ptr + w1, tl.load(DW_ptr + w1, mask=mc, other=0.0) + sdw, mask=mc)
    if HAS_DB:
        tl.store(DB_ptr + w0, tl.load(DB_ptr + w0, mask=mc, other=0.0) + sdb, mask=mc)
        tl.store(DB_ptr + w1, tl.load(DB_ptr + w1, mask=mc, other=0.0) + sdb, mask=mc)


def unit_ln_fwd_sym(
    z_pm: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    y_pm: torch.Tensor,
    mean_out: torch.Tensor | None,
    rstd_out: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    act_silu: bool = True,
    res_pm: torch.Tensor | None = None,
) -> None:
    if z_pm.ndim == 4:
        e_num, _, b_rows, m = z_pm.shape
        sz_e, sz_pm = int(z_pm.stride(0)), int(z_pm.stride(1))
        sy_e, sy_pm = int(y_pm.stride(0)), int(y_pm.stride(1))
        sr_e, sr_pm = (int(res_pm.stride(0)), int(res_pm.stride(1))) if res_pm is not None else (sz_e, sz_pm)
    else:
        e_num, b_rows, m = 1, int(z_pm.shape[1]), int(z_pm.shape[2])
        sz_e, sz_pm = 0, int(z_pm.stride(0))
        sy_e, sy_pm = 0, int(y_pm.stride(0))
        sr_e, sr_pm = (0, int(res_pm.stride(0))) if res_pm is not None else (0, sz_pm)
    bm = _next_pow2(m)
    save_s = (mean_out is not None) and (rstd_out is not None)
    _unit_ln_fwd_sym_kernel[(e_num * b_rows,)](
        z_pm, w, b,
        res_pm if res_pm is not None else z_pm,
        y_pm,
        mean_out if save_s else w,
        rstd_out if save_s else w,
        b_rows, m,
        sz_e, sz_pm, sy_e, sy_pm, sr_e, sr_pm,
        float(eps),
        ACT_SILU=act_silu,
        ADD_RES=(res_pm is not None),
        SAVE_STATS=save_s,
        BLOCK_M=bm,
        num_warps=_warps_sym(bm),
    )


def unit_ln_bwd_sym(
    gy_pm: torch.Tensor,
    z_pm: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    gz_pm_out: torch.Tensor,
    dw_out: torch.Tensor | None = None,
    db_out: torch.Tensor | None = None,
    *,
    act_silu: bool = True,
    partial_dw: torch.Tensor | None = None,
    partial_db: torch.Tensor | None = None,
    partial_accum: bool = False,
    partial_grid: int = 0,
) -> None:
    if gy_pm.ndim == 4:
        e_num, _, b_rows, m = gy_pm.shape
        sgy_e, sgy_pm = int(gy_pm.stride(0)), int(gy_pm.stride(1))
        sz_e, sz_pm = int(z_pm.stride(0)), int(z_pm.stride(1))
        sgz_e, sgz_pm = int(gz_pm_out.stride(0)), int(gz_pm_out.stride(1))
    else:
        e_num, b_rows, m = 1, int(gy_pm.shape[1]), int(gy_pm.shape[2])
        sgy_e, sgy_pm = 0, int(gy_pm.stride(0))
        sz_e, sz_pm = 0, int(z_pm.stride(0))
        sgz_e, sgz_pm = 0, int(gz_pm_out.stride(0))
    bm = _next_pow2(m)
    do_partial = (partial_dw is not None) and (partial_db is not None)
    do_atomic = (not do_partial) and (dw_out is not None) and (db_out is not None)
    mode = (3 if partial_accum else 2) if do_partial else (1 if do_atomic else 0)
    sm_c = _get_sm_count(gy_pm.device)
    if do_partial:
        g_per_e = int(partial_grid) if partial_grid > 0 else (int(partial_dw.shape[0]) // e_num)  # type: ignore[union-attr]
        nw = 2 if bm >= 1024 else 4
    elif mode == 1:
        # On sm_120 under overlapped streams, nw=4 cuts regs from 168 -> ~80 for double occupancy!
        g_per_e = min(b_rows, max(1, (4 * sm_c) // e_num))
        nw = 4
    else:
        g_per_e = min(b_rows, max(1, (4 * sm_c) // e_num))
        nw = 2 if bm >= 1024 else 4
    _unit_ln_bwd_sym_kernel[(e_num * g_per_e,)](
        gy_pm, z_pm, w, b, mean, rstd, gz_pm_out,
        dw_out if do_atomic else w,
        db_out if do_atomic else b,
        partial_dw if do_partial else w,
        partial_db if do_partial else b,
        b_rows, m,
        sgy_e, sgy_pm, sz_e, sz_pm, sgz_e, sgz_pm,
        ACT_SILU=act_silu,
        MODE=mode,
        GRID_PER_E=g_per_e,
        BLOCK_M=bm,
        num_warps=nw,
    )


def reduce_partial_dw_db_sym(
    pdw: torch.Tensor,
    pdb: torch.Tensor | None,
    dw_out: torch.Tensor,
    db_out: torch.Tensor | None = None,
    *,
    e_num: int = 1,
    g_per_e: int | None = None,
) -> None:
    m = int(pdw.shape[-1])
    g = int(g_per_e) if g_per_e is not None else (int(pdw.shape[0]) // e_num)
    has_db = (pdb is not None) and (db_out is not None)
    bc = 32
    bg = 64 if g >= 64 else max(16, int(triton.next_power_of_2(g)))
    _reduce_partial_dw_db_sym_kernel[(triton.cdiv(m, bc), e_num)](
        pdw,
        pdb if has_db else pdw,
        dw_out,
        db_out if has_db else dw_out,
        G_PER_E=g, M=m, HAS_DB=has_db, BLOCK_G=bg, BLOCK_C=bc, num_warps=4,
    )


# ============================================================================
# 3. Fused Post-RMSNorm (Hadamard <-> Primal for Actor Head; Hadamard Scalar for Critic)
# ============================================================================


@triton.jit
def _unit_rms_fwd_sym_to_primal_kernel(
    HPM_ptr,     # [2, B, M] BF16 (supports strided pm plane!)
    W_ptr,       # [2M] FP32 (symmetric: W[0:M] == W[M:2M])
    Y_ptr,       # [B, 2M] BF16 primal out
    RRMS_ptr,    # [B] FP32
    B_rows,
    M,
    STRIDE_H_PM,
    eps,
    BLOCK_M: tl.constexpr,
):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    hp = tl.load(HPM_ptr + r * M + offs, mask=mask, other=0.0).to(tl.float32)
    hm = tl.load(HPM_ptr + STRIDE_H_PM + r * M + offs, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt((tl.sum(hp * hp, axis=0) + tl.sum(hm * hm, axis=0)) * (0.5 / M) + eps)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sc = rrms * w * _INV_SQRT2
    y0 = (hp + hm) * sc
    y1 = (hp - hm) * sc
    tl.store(RRMS_ptr + r, rrms)
    y_base = r * (2 * M)
    tl.store(Y_ptr + y_base + offs, y0.to(tl.bfloat16), mask=mask)
    tl.store(Y_ptr + y_base + M + offs, y1.to(tl.bfloat16), mask=mask)


@triton.jit
def _unit_rms_bwd_primal_to_sym_kernel(
    GY_ptr,      # [B, 2M] BF16 primal in
    HPM_ptr,     # [2, B, M] BF16 saved
    W_ptr,       # [2M] FP32
    RRMS_ptr,    # [B] FP32
    GHPM_ptr,    # [2, B, M] BF16 out
    DW_ptr,      # [2M] FP32 atomic (MODE=1)
    PDW_ptr,     # [GRID, M] FP32 partial (MODE=2/3)
    B_rows,
    M,
    STRIDE_H_PM,
    STRIDE_GH_PM,
    MODE: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if MODE > 0:
        dw_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    inv_d = 0.5 / M

    r = pid
    while r < B_rows:
        gy_base = r * (2 * M)
        gy0 = tl.load(GY_ptr + gy_base + offs, mask=mask, other=0.0).to(tl.float32)
        gy1 = tl.load(GY_ptr + gy_base + M + offs, mask=mask, other=0.0).to(tl.float32)
        hp = tl.load(HPM_ptr + r * M + offs, mask=mask, other=0.0).to(tl.float32)
        hm = tl.load(HPM_ptr + STRIDE_H_PM + r * M + offs, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.load(RRMS_ptr + r)

        xh0 = tl.where(mask, _INV_SQRT2 * (hp + hm) * rrms, 0.0)
        xh1 = tl.where(mask, _INV_SQRT2 * (hp - hm) * rrms, 0.0)
        gy0_m = tl.where(mask, gy0, 0.0)
        gy1_m = tl.where(mask, gy1, 0.0)
        if MODE > 0:
            dw_acc += 0.5 * (gy0_m * xh0 + gy1_m * xh1)

        gxh0 = gy0_m * w
        gxh1 = gy1_m * w
        c2 = (tl.sum(gxh0 * xh0, axis=0) + tl.sum(gxh1 * xh1, axis=0)) * inv_d
        gx0 = rrms * (gxh0 - xh0 * c2)
        gx1 = rrms * (gxh1 - xh1 * c2)
        gxp = _INV_SQRT2 * (gx0 + gx1)
        gxm = _INV_SQRT2 * (gx0 - gx1)
        tl.store(GHPM_ptr + r * M + offs, gxp.to(tl.bfloat16), mask=mask)
        tl.store(GHPM_ptr + STRIDE_GH_PM + r * M + offs, gxm.to(tl.bfloat16), mask=mask)
        r += GRID

    if MODE == 1:
        tl.atomic_add(DW_ptr + offs, dw_acc, mask=mask)
        tl.atomic_add(DW_ptr + M + offs, dw_acc, mask=mask)
    elif MODE == 2:
        tl.store(PDW_ptr + pid * M + offs, dw_acc, mask=mask)
    elif MODE == 3:
        poff = pid * M + offs
        dw_acc += tl.load(PDW_ptr + poff, mask=mask, other=0.0)
        tl.store(PDW_ptr + poff, dw_acc, mask=mask)


def unit_rms_fwd_sym_to_primal(
    h_pm: torch.Tensor, w: torch.Tensor, y_primal_out: torch.Tensor, rrms_out: torch.Tensor, *, eps: float = 1e-6
) -> None:
    b_rows, m = int(h_pm.shape[1]), int(h_pm.shape[2])
    bm = _next_pow2(m)
    _unit_rms_fwd_sym_to_primal_kernel[(b_rows,)](
        h_pm, w, y_primal_out, rrms_out, b_rows, m, int(h_pm.stride(0)), float(eps),
        BLOCK_M=bm, num_warps=_warps_sym(bm),
    )


def unit_rms_bwd_primal_to_sym(
    gy_primal: torch.Tensor,
    h_pm: torch.Tensor,
    w: torch.Tensor,
    rrms: torch.Tensor,
    gh_pm_out: torch.Tensor,
    dw_out: torch.Tensor | None = None,
    *,
    partial_dw: torch.Tensor | None = None,
    partial_accum: bool = False,
    partial_grid: int = 0,
) -> None:
    b_rows, m = int(h_pm.shape[1]), int(h_pm.shape[2])
    bm = _next_pow2(m)
    do_partial = partial_dw is not None
    do_atomic = (not do_partial) and (dw_out is not None)
    mode = (3 if partial_accum else 2) if do_partial else (1 if do_atomic else 0)
    sm_c = _get_sm_count(gy_primal.device)
    grid = int(partial_grid) if (do_partial and partial_grid > 0) else min(b_rows, 2 * sm_c)
    _unit_rms_bwd_primal_to_sym_kernel[(grid,)](
        gy_primal, h_pm, w, rrms, gh_pm_out,
        dw_out if do_atomic else w,
        partial_dw if do_partial else w,
        b_rows, m, int(h_pm.stride(0)), int(gh_pm_out.stride(0)),
        MODE=mode, GRID=grid, BLOCK_M=bm, num_warps=_warps_sym(bm),
    )


# --- Critic Hadamard Post-RMSNorm + Scalar Value Head (ZERO reconstruction!) ---


@triton.jit
def _fused_post_rms_scalar_head_sym_fwd_kernel(
    HPM_ptr,     # [E, 2, B, M] BF16
    PW_ptr,      # [E, 2M] FP32 (symmetric)
    HW_ptr,      # [E, 1, 2M] FP32 (invariant: HW[0:M] == HW[M:2M])
    HB_ptr,      # [E, 1] FP32
    V_ptr,       # [E, B] FP32 out
    RRMS_ptr,    # [E, B] FP32 optional saved
    B_rows,
    M,
    eps,
    SAVE_RRMS: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused Critic post-RMSNorm + invariant scalar value head directly on Hadamard [E, 2, B, M]!"""
    pid_r = tl.program_id(0)
    e = tl.program_id(1)
    offs_r = pid_r * TILE_R + tl.arange(0, TILE_R)
    offs_m = tl.arange(0, BLOCK_M)
    mask_r = offs_r < B_rows
    mask_m = offs_m < M
    mask = mask_r[:, None] & mask_m[None, :]

    w_off = e * (2 * M) + offs_m
    pw = tl.load(PW_ptr + w_off, mask=mask_m, other=0.0).to(tl.float32)
    hw = tl.load(HW_ptr + w_off, mask=mask_m, other=0.0).to(tl.float32)
    phw = pw * hw
    hb = tl.load(HB_ptr + e).to(tl.float32)

    p_ebase = (e * 2) * B_rows
    m_ebase = (e * 2 + 1) * B_rows
    hp = tl.load(HPM_ptr + (p_ebase + offs_r)[:, None] * M + offs_m[None, :], mask=mask, other=0.0).to(tl.float32)
    hm = tl.load(HPM_ptr + (m_ebase + offs_r)[:, None] * M + offs_m[None, :], mask=mask, other=0.0).to(tl.float32)

    # Exact: ||h||^2 / (2M) = (||hp||^2 + ||hm||^2) / (2M)
    # Exact: sum_{j=0..2M-1} (h_j * rrms * pw_j) * hw_j = sqrt(2) * rrms * sum_{m=0..M-1} hp_m * pw_m * hw_m!
    sq = tl.sum(hp * hp, axis=1) + tl.sum(hm * hm, axis=1)
    rrms = tl.rsqrt(sq * (0.5 / M) + eps)
    v = tl.sum(tl.where(mask, hp * phw[None, :], 0.0), axis=1) * (rrms * _SQRT2) + hb
    ebase = e * B_rows
    tl.store(V_ptr + ebase + offs_r, v, mask=mask_r)
    if SAVE_RRMS:
        tl.store(RRMS_ptr + ebase + offs_r, rrms, mask=mask_r)


@triton.jit
def _fused_post_rms_scalar_head_sym_bwd_kernel(
    DVAL_ptr,    # [E, B] FP32 (when HAS_DVAL)
    HPM_ptr,     # [E, 2, B, M] BF16
    PW_ptr,      # [E, 2M] FP32
    HW_ptr,      # [E, 1, 2M] FP32
    RRMS_ptr,    # [E, B] FP32
    GHPM_ptr,    # [E, 2, B, M] BF16 out (cotangent w.r.t. HPM!)
    DPW_ptr,     # [E, 2M] FP32 atomic out (when DO_DW)
    DHW_ptr,     # [E, 1, 2M] FP32 atomic out (when DO_DW)
    DHB_ptr,     # [E, 1] FP32 atomic out (when DO_DW)
    B_rows,
    M,
    CONST_SCALE,
    HAS_DVAL: tl.constexpr,
    DO_DW: tl.constexpr,
    GRID_PER_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-kernel fused Scalar Head + Post-RMSNorm backward DIRECTLY in Hadamard [E, 2, B, M]!"""
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    w_off = e * (2 * M) + offs
    pw = tl.load(PW_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    hw = tl.load(HW_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    phw = pw * hw

    if DO_DW:
        dpw_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dhw_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dhb_acc = 0.0

    p_ebase = (e * 2) * B_rows * M
    m_ebase = (e * 2 + 1) * B_rows * M
    ebase = e * B_rows
    inv_d = 0.5 / M

    r = local_pid
    while r < B_rows:
        dv = tl.load(DVAL_ptr + ebase + r).to(tl.float32) if HAS_DVAL else CONST_SCALE
        rrms = tl.load(RRMS_ptr + ebase + r)
        row_off = r * M + offs
        hp = tl.load(HPM_ptr + p_ebase + row_off, mask=mask, other=0.0).to(tl.float32)
        hm = tl.load(HPM_ptr + m_ebase + row_off, mask=mask, other=0.0).to(tl.float32)

        # In primal coords: gy0 = gy1 = dv * hw (pure even!), xhat_p = hp * rrms, xhat_m = hm * rrms
        # Exact d(hw): 0.5*(dv*h_post0 + dv*h_post1) = dv * (1/sqrt(2)) * hp * rrms * pw!
        # Exact d(pw): 0.5*(gy0*xh0 + gy1*xh1) = dv * hw * (1/sqrt(2)) * hp * rrms!
        xhp = tl.where(mask, hp * rrms, 0.0)
        xhm = tl.where(mask, hm * rrms, 0.0)
        if DO_DW:
            s_dv = dv * _INV_SQRT2
            dpw_acc += s_dv * hw * xhp
            dhw_acc += s_dv * pw * xhp
            dhb_acc += dv

        # Exact gh_pm:
        #   gxh_p = sqrt(2) * dv * phw, gxh_m = 0!
        #   c2 = sum(gxh_p * xhp) / (2M) = (sqrt(2) * dv * sum(phw * xhp)) * inv_d
        #   ghp = rrms * (gxh_p - xhp * c2)
        #   ghm = rrms * (0     - xhm * c2)
        gxhp = tl.where(mask, (_SQRT2 * dv) * phw, 0.0)
        c2 = tl.sum(gxhp * xhp, axis=0) * inv_d
        ghp = rrms * (gxhp - xhp * c2)
        ghm = rrms * (-xhm * c2)
        tl.store(GHPM_ptr + p_ebase + row_off, ghp.to(tl.bfloat16), mask=mask)
        tl.store(GHPM_ptr + m_ebase + row_off, ghm.to(tl.bfloat16), mask=mask)
        r += GRID_PER_E

    if DO_DW:
        tl.atomic_add(DPW_ptr + w_off, dpw_acc, mask=mask)
        tl.atomic_add(DPW_ptr + w_off + M, dpw_acc, mask=mask)
        tl.atomic_add(DHW_ptr + w_off, dhw_acc, mask=mask)
        tl.atomic_add(DHW_ptr + w_off + M, dhw_acc, mask=mask)
        tl.atomic_add(DHB_ptr + e, dhb_acc)


def fused_post_rms_scalar_head_sym_fwd(
    h_pm: torch.Tensor,
    post_w: torch.Tensor,
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    v_out: torch.Tensor,
    *,
    rrms_out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    e_num, _, b_rows, m = h_pm.shape
    bm = _next_pow2(m)
    tile_r = 8 if m <= 256 else 4
    save_rrms = rrms_out is not None
    _fused_post_rms_scalar_head_sym_fwd_kernel[(triton.cdiv(b_rows, tile_r), e_num)](
        h_pm, post_w, head_w, head_b, v_out,
        rrms_out if rrms_out is not None else v_out,
        b_rows, m, float(eps),
        SAVE_RRMS=save_rrms,
        TILE_R=tile_r,
        BLOCK_M=bm,
        num_warps=_warps_sym(bm),
    )


def fused_post_rms_scalar_head_sym_bwd(
    h_pm: torch.Tensor,
    post_w: torch.Tensor,
    head_w: torch.Tensor,
    rrms: torch.Tensor,
    gh_pm_out: torch.Tensor,
    dpw_out: torch.Tensor | None,
    dhw_out: torch.Tensor | None,
    dhb_out: torch.Tensor | None,
    *,
    dval: torch.Tensor | None = None,
    const_scale: float = 1.0,
    do_dw: bool = True,
) -> None:
    e_num, _, b_rows, m = h_pm.shape
    bm = _next_pow2(m)
    sm_c = _get_sm_count(h_pm.device)
    g_per_e = min(b_rows, max(1, (2 * sm_c) // e_num))
    _fused_post_rms_scalar_head_sym_bwd_kernel[(e_num * g_per_e,)](
        dval if dval is not None else rrms,
        h_pm, post_w, head_w, rrms, gh_pm_out,
        dpw_out if (do_dw and dpw_out is not None) else post_w,
        dhw_out if (do_dw and dhw_out is not None) else head_w,
        dhb_out if (do_dw and dhb_out is not None) else head_w,
        b_rows, m, float(const_scale),
        HAS_DVAL=(dval is not None),
        DO_DW=do_dw,
        GRID_PER_E=g_per_e,
        BLOCK_M=bm,
        num_warps=_warps_sym(bm),
    )


# --- KDA v3: Exact Sym-Hadamard Categorical (HL-Gauss / C51) Even-Head Kernels ---


@triton.jit
def _pack_sym_weight_even_half_kernel(
    W_ptr,       # [E, K, 2M] FP32 (even-symmetric: W[:,:,:M] == W[:,:,M:])
    WH_ptr,      # [E, K, M] BF16 out (= sqrt(2) * W[:,:,:M])
    M,
    BLOCK_M: tl.constexpr,
):
    ek = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    w = tl.load(W_ptr + ek * (2 * M) + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(WH_ptr + ek * M + offs, (w * _SQRT2).to(tl.bfloat16), mask=mask)


@triton.jit
def _add_sym_dw_even_half_kernel(
    DWH_ptr,     # [E, K, M] BF16 in (= dlogits^T @ h_post_p)
    G32_ptr,     # [E, K, 2M] FP32 in/out (+= (1/sqrt(2)) * dwh on both :M and M:)
    M,
    BLOCK_M: tl.constexpr,
):
    ek = tl.program_id(0)
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    d = tl.load(DWH_ptr + ek * M + offs, mask=mask, other=0.0).to(tl.float32) * _INV_SQRT2
    base = ek * (2 * M) + offs
    tl.store(G32_ptr + base, tl.load(G32_ptr + base, mask=mask, other=0.0) + d, mask=mask)
    tl.store(G32_ptr + base + M, tl.load(G32_ptr + base + M, mask=mask, other=0.0) + d, mask=mask)


def pack_sym_weight_even_half(w: torch.Tensor, wh_out: torch.Tensor) -> None:
    e_num, k_bins, two_m = w.shape
    m = two_m // 2
    bm = _next_pow2(m)
    _pack_sym_weight_even_half_kernel[(e_num * k_bins,)](
        w, wh_out, m, BLOCK_M=bm, num_warps=_warps_sym(bm),
    )


def add_sym_dw_even_half(dw_half: torch.Tensor, g32_out: torch.Tensor) -> None:
    e_num, k_bins, m = dw_half.shape
    bm = _next_pow2(m)
    _add_sym_dw_even_half_kernel[(e_num * k_bins,)](
        dw_half, g32_out, m, BLOCK_M=bm, num_warps=_warps_sym(bm),
    )


@triton.jit
def _fused_post_rms_sym_even_fwd_kernel(
    HPM_ptr,     # [E, 2, B, M] BF16
    PW_ptr,      # [E, 2M] FP32 (even-symmetric: PW[e,:M] == PW[e,M:])
    HP_OUT_ptr,  # [E, B, M] BF16 out (= rrms * pw * hp)
    RRMS_ptr,    # [E, B] FP32 out (when SAVE_RRMS)
    B_rows,
    M,
    eps,
    SAVE_RRMS: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused Post-RMSNorm directly in Hadamard [E, 2, B, M] -> even-subspace h_post_p [E, B, M] BF16."""
    pid_r = tl.program_id(0)
    e = tl.program_id(1)
    offs_r = pid_r * TILE_R + tl.arange(0, TILE_R)
    offs_m = tl.arange(0, BLOCK_M)
    mask_r = offs_r < B_rows
    mask_m = offs_m < M
    mask = mask_r[:, None] & mask_m[None, :]

    pw = tl.load(PW_ptr + e * (2 * M) + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    p_ebase = (e * 2) * B_rows
    m_ebase = (e * 2 + 1) * B_rows
    hp = tl.load(HPM_ptr + (p_ebase + offs_r)[:, None] * M + offs_m[None, :], mask=mask, other=0.0).to(tl.float32)
    hm = tl.load(HPM_ptr + (m_ebase + offs_r)[:, None] * M + offs_m[None, :], mask=mask, other=0.0).to(tl.float32)

    sq = tl.sum(hp * hp, axis=1) + tl.sum(hm * hm, axis=1)
    rrms = tl.rsqrt(sq * (0.5 / M) + eps)
    y = hp * (rrms[:, None] * pw[None, :])
    ebase = e * B_rows
    tl.store(HP_OUT_ptr + (ebase + offs_r)[:, None] * M + offs_m[None, :], y.to(tl.bfloat16), mask=mask)
    if SAVE_RRMS:
        tl.store(RRMS_ptr + ebase + offs_r, rrms, mask=mask_r)


def fused_post_rms_sym_even_fwd(
    h_pm: torch.Tensor,
    post_w: torch.Tensor,
    h_post_p_out: torch.Tensor,
    *,
    rrms_out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    e_num, _, b_rows, m = h_pm.shape
    bm = _next_pow2(m)
    tile_r = 8 if m <= 256 else 4
    save_rrms = rrms_out is not None
    _fused_post_rms_sym_even_fwd_kernel[(triton.cdiv(b_rows, tile_r), e_num)](
        h_pm, post_w, h_post_p_out,
        rrms_out if rrms_out is not None else h_post_p_out,
        b_rows, m, float(eps),
        SAVE_RRMS=save_rrms,
        TILE_R=tile_r,
        BLOCK_M=bm,
        num_warps=_warps_sym(bm),
    )


@triton.jit
def _fused_post_rms_sym_even_bwd_kernel(
    GHP_ptr,     # [E, B, M] BF16 (cotangent w.r.t. h_post_p = dlogits @ W_half)
    HPM_ptr,     # [E, 2, B, M] BF16
    PW_ptr,      # [E, 2M] FP32
    RRMS_ptr,    # [E, B] FP32
    GHPM_ptr,    # [E, 2, B, M] BF16 out (cotangent w.r.t. HPM!)
    DPW_ptr,     # [E, 2M] FP32 atomic out (when DO_DW)
    B_rows,
    M,
    DO_DW: tl.constexpr,
    GRID_PER_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Persistent 1-row-per-iter Post-RMSNorm backward from even-subspace cotangent gh_post_p -> gh_pm."""
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs = tl.arange(0, BLOCK_M)
    mask = offs < M
    w_off = e * (2 * M) + offs
    pw = tl.load(PW_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    if DO_DW:
        dpw_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    p_ebase = (e * 2) * B_rows * M
    m_ebase = (e * 2 + 1) * B_rows * M
    ebase = e * B_rows
    g_ebase = e * B_rows * M
    inv_d = 0.5 / M

    r = local_pid
    while r < B_rows:
        rrms = tl.load(RRMS_ptr + ebase + r)
        row_off = r * M + offs
        gh_p_in = tl.load(GHP_ptr + g_ebase + row_off, mask=mask, other=0.0).to(tl.float32)
        hp = tl.load(HPM_ptr + p_ebase + row_off, mask=mask, other=0.0).to(tl.float32)
        hm = tl.load(HPM_ptr + m_ebase + row_off, mask=mask, other=0.0).to(tl.float32)

        xhp = tl.where(mask, hp * rrms, 0.0)
        xhm = tl.where(mask, hm * rrms, 0.0)
        if DO_DW:
            dpw_acc += (0.5 * gh_p_in) * xhp

        gxhp = tl.where(mask, gh_p_in * pw, 0.0)
        c2 = tl.sum(gxhp * xhp, axis=0) * inv_d
        ghp = rrms * (gxhp - xhp * c2)
        ghm = rrms * (-xhm * c2)
        tl.store(GHPM_ptr + p_ebase + row_off, ghp.to(tl.bfloat16), mask=mask)
        tl.store(GHPM_ptr + m_ebase + row_off, ghm.to(tl.bfloat16), mask=mask)
        r += GRID_PER_E

    if DO_DW:
        tl.atomic_add(DPW_ptr + w_off, dpw_acc, mask=mask)
        tl.atomic_add(DPW_ptr + w_off + M, dpw_acc, mask=mask)


def fused_post_rms_sym_even_bwd(
    gh_post_p: torch.Tensor,
    h_pm: torch.Tensor,
    post_w: torch.Tensor,
    rrms: torch.Tensor,
    gh_pm_out: torch.Tensor,
    dpw_out: torch.Tensor | None,
) -> None:
    e_num, _, b_rows, m = h_pm.shape
    bm = _next_pow2(m)
    sm_c = _get_sm_count(h_pm.device)
    g_per_e = min(b_rows, max(1, (2 * sm_c) // e_num))
    do_dw = dpw_out is not None
    _fused_post_rms_sym_even_bwd_kernel[(e_num * g_per_e,)](
        gh_post_p, h_pm, post_w, rrms, gh_pm_out,
        dpw_out if do_dw else post_w,
        b_rows, m,
        DO_DW=do_dw,
        GRID_PER_E=g_per_e,
        BLOCK_M=bm,
        num_warps=_warps_sym(bm),
    )


@triton.jit
def _fused_logits_bias_to_val_kernel(
    LOGITS_ptr,  # [E, B, K] BF16 (pre-bias logits from bmm)
    BIAS_ptr,    # [E, K] FP32
    SUPP_ptr,    # [K] FP32
    V_OUT_ptr,   # [E, B] FP32 out
    B_rows,
    K: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-launch bias + softmax + E[support] directly from BF16 logits (zero FP32 prob HBM traffic!)."""
    pid_r = tl.program_id(0)
    e = tl.program_id(1)
    offs_r = pid_r * TILE_R + tl.arange(0, TILE_R)
    offs_k = tl.arange(0, BLOCK_K)
    mask_r = offs_r < B_rows
    mask_k = offs_k < K
    mask = mask_r[:, None] & mask_k[None, :]

    bias = tl.load(BIAS_ptr + e * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    supp = tl.load(SUPP_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    ebase = e * B_rows
    z = tl.load(LOGITS_ptr + (ebase + offs_r)[:, None] * K + offs_k[None, :], mask=mask, other=-1e9).to(tl.float32)
    z = tl.where(mask, z + bias[None, :], -1e9)
    zm = tl.max(z, axis=1)
    ez = tl.where(mask, tl.exp(z - zm[:, None]), 0.0)
    v = tl.sum(ez * supp[None, :], axis=1) / tl.sum(ez, axis=1)
    tl.store(V_OUT_ptr + ebase + offs_r, v, mask=mask_r)


def fused_logits_bias_to_val(
    logits_nobias: torch.Tensor,
    bias: torch.Tensor,
    support: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    e_num, b_rows, k_bins = logits_nobias.shape
    bk = max(32, int(triton.next_power_of_2(k_bins)))
    tile_r = 8 if bk <= 64 else 4
    _fused_logits_bias_to_val_kernel[(triton.cdiv(b_rows, tile_r), e_num)](
        logits_nobias, bias, support, v_out,
        b_rows, K=k_bins, TILE_R=tile_r, BLOCK_K=bk,
        num_warps=4,
    )


# ============================================================================
# 4. General Involution Input Norm Fwd & Bwd (Critic cobs + Actor Goal & Emb)
# ============================================================================


@triton.jit
def _fused_obs_norm_ens_rms_sym_fwd_kernel(
    COBS_ptr,           # [B, D]
    OBS_MEAN_ptr,       # [D]
    OBS_ISTD_ptr,       # [D]
    W_ptr,              # [E, D] FP32 (unsigned-symmetric)
    PA_ptr, PB_ptr, XCA_ptr, XCB_ptr,  # [Dp]
    MA_ptr, MB_ptr, MCA_ptr, MCB_ptr,  # [Dm]
    COBS_NORM_OUT_ptr,  # [B, D] BF16 (when SAVE_COBS_NORM)
    XP_OUT_ptr,         # [E, B, Dp_pad] BF16
    XM_OUT_ptr,         # [E, B, Dm_pad] BF16
    RSTD_OUT_ptr,       # [E, B] FP32 (when SAVE_STATS)
    B_rows,
    D: tl.constexpr,
    Dp: tl.constexpr,
    Dm: tl.constexpr,
    Dp_pad: tl.constexpr,
    Dm_pad: tl.constexpr,
    obs_clip,
    norm_eps,
    E_NUM: tl.constexpr,
    HAS_OBS_NORM: tl.constexpr,
    SAVE_COBS_NORM: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-launch Critic obs_norm + RMSNorm + SymEigenBasis split -> (XP [E,B,Dp_pad], XM [E,B,Dm_pad])!"""
    row = tl.program_id(0)
    # 1. Compute BF16 obs_norm and row rrms (shared across E!)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    x = tl.load(COBS_ptr + row * D + offs_d, mask=md, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        mu = tl.load(OBS_MEAN_ptr + offs_d, mask=md, other=0.0).to(tl.float32)
        istd = tl.load(OBS_ISTD_ptr + offs_d, mask=md, other=1.0).to(tl.float32)
        x = tl.minimum(tl.maximum((x - mu) * istd, -obs_clip), obs_clip)
    x_bf16 = x.to(tl.bfloat16)
    if SAVE_COBS_NORM:
        tl.store(COBS_NORM_OUT_ptr + row * D + offs_d, x_bf16, mask=md)
    xf = x_bf16.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + norm_eps)

    # 2. Directly gather paired elements from COBS (or x_bf16 via obs_norm re-eval on gathers?
    #    No: we already have COBS in L1 cache — compute obs_norm on gathered (a, b) with zero SMEM!)
    offs_p = tl.arange(0, BLOCK_P)
    mp = offs_p < Dp
    mp_pad = offs_p < Dp_pad
    pa = tl.load(PA_ptr + offs_p, mask=mp, other=0)
    pb = tl.load(PB_ptr + offs_p, mask=mp, other=0)
    pca = tl.load(XCA_ptr + offs_p, mask=mp, other=0.0)
    pcb = tl.load(XCB_ptr + offs_p, mask=mp, other=0.0)

    xa_p = tl.load(COBS_ptr + row * D + pa, mask=mp, other=0.0).to(tl.float32)
    xb_p = tl.load(COBS_ptr + row * D + pb, mask=mp, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xa_p = tl.minimum(tl.maximum((xa_p - tl.load(OBS_MEAN_ptr + pa, mask=mp, other=0.0)) * tl.load(OBS_ISTD_ptr + pa, mask=mp, other=1.0), -obs_clip), obs_clip)
        xb_p = tl.minimum(tl.maximum((xb_p - tl.load(OBS_MEAN_ptr + pb, mask=mp, other=0.0)) * tl.load(OBS_ISTD_ptr + pb, mask=mp, other=1.0), -obs_clip), obs_clip)
    xa_p = xa_p.to(tl.bfloat16).to(tl.float32)
    xb_p = xb_p.to(tl.bfloat16).to(tl.float32)

    offs_m = tl.arange(0, BLOCK_M)
    mm = offs_m < Dm
    mm_pad = offs_m < Dm_pad
    ma = tl.load(MA_ptr + offs_m, mask=mm, other=0)
    mb = tl.load(MB_ptr + offs_m, mask=mm, other=0)
    mca = tl.load(MCA_ptr + offs_m, mask=mm, other=0.0)
    mcb = tl.load(MCB_ptr + offs_m, mask=mm, other=0.0)

    xa_m = tl.load(COBS_ptr + row * D + ma, mask=mm, other=0.0).to(tl.float32)
    xb_m = tl.load(COBS_ptr + row * D + mb, mask=mm, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xa_m = tl.minimum(tl.maximum((xa_m - tl.load(OBS_MEAN_ptr + ma, mask=mm, other=0.0)) * tl.load(OBS_ISTD_ptr + ma, mask=mm, other=1.0), -obs_clip), obs_clip)
        xb_m = tl.minimum(tl.maximum((xb_m - tl.load(OBS_MEAN_ptr + mb, mask=mm, other=0.0)) * tl.load(OBS_ISTD_ptr + mb, mask=mm, other=1.0), -obs_clip), obs_clip)
    xa_m = xa_m.to(tl.bfloat16).to(tl.float32)
    xb_m = xb_m.to(tl.bfloat16).to(tl.float32)

    # Because emb_ln_w is UNSIGNED symmetric (w[pa] == w[pb]!), w factors cleanly outside (ca*xa + cb*xb)!
    xp_base = (pca * xa_p + pcb * xb_p) * rstd
    xm_base = (mca * xa_m + mcb * xb_m) * rstd

    for e in tl.static_range(E_NUM):
        wp = tl.load(W_ptr + e * D + pa, mask=mp, other=0.0).to(tl.float32)
        wm = tl.load(W_ptr + e * D + ma, mask=mm, other=0.0).to(tl.float32)
        yp = tl.where(mp, xp_base * wp, 0.0).to(tl.bfloat16)
        ym = tl.where(mm, xm_base * wm, 0.0).to(tl.bfloat16)
        tl.store(XP_OUT_ptr + (e * B_rows + row) * Dp_pad + offs_p, yp, mask=mp_pad)
        tl.store(XM_OUT_ptr + (e * B_rows + row) * Dm_pad + offs_m, ym, mask=mm_pad)
        if SAVE_STATS:
            tl.store(RSTD_OUT_ptr + e * B_rows + row, rstd)


def fused_obs_norm_ens_rms_sym_fwd(
    cobs: torch.Tensor,
    obs_norm: FastRunningNorm | None,
    emb_w: torch.Tensor,
    basis: SymEigenBasis,
    xp_out: torch.Tensor,
    xm_out: torch.Tensor,
    *,
    cobs_norm_out: torch.Tensor | None = None,
    rstd_out: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> None:
    b_rows, d = int(cobs.shape[0]), int(cobs.shape[1])
    e_num = int(emb_w.shape[0])
    bd = _next_pow2(d)
    bp = _next_pow2(basis.d_plus_pad)
    bm = _next_pow2(basis.d_minus_pad)
    has_on = obs_norm is not None
    _fused_obs_norm_ens_rms_sym_fwd_kernel[(b_rows,)](
        cobs,
        obs_norm.mean if has_on else emb_w,
        obs_norm.inv_std if has_on else emb_w,
        emb_w,
        basis.plus_a, basis.plus_b, basis.x_plus_ca, basis.x_plus_cb,
        basis.minus_a, basis.minus_b, basis.x_minus_ca, basis.x_minus_cb,
        cobs_norm_out if cobs_norm_out is not None else xp_out,
        xp_out, xm_out,
        rstd_out if rstd_out is not None else emb_w,
        b_rows,
        D=d, Dp=basis.d_plus, Dm=basis.d_minus,
        Dp_pad=basis.d_plus_pad, Dm_pad=basis.d_minus_pad,
        obs_clip=obs_norm.clip if has_on else 10.0,
        norm_eps=float(eps),
        E_NUM=e_num,
        HAS_OBS_NORM=has_on,
        SAVE_COBS_NORM=(cobs_norm_out is not None),
        SAVE_STATS=(rstd_out is not None),
        BLOCK_D=bd, BLOCK_P=bp, BLOCK_M=bm,
        num_warps=_warps_for_block(bd),
    )


@triton.jit
def _unit_rms_bwd_sym_gen_kernel(
    GYP_ptr,     # [E, B, Dp_pad] BF16
    GYM_ptr,     # [E, B, Dm_pad] BF16
    X_ptr,       # [B, D] BF16 (SHARED_X=True) or [E, B, D]
    W_ptr,       # [E, D] FP32
    RRMS_ptr,    # [E, B] FP32
    RKP_ptr, RKM_ptr, RCP_ptr, RCM_ptr,  # [D]
    GX_ptr,      # [E, B, D] FP32 out (when DO_GX)
    OBS_ISTD_ptr,# [D] FP32 (when FUSE_OBS_BWD)
    DW_ptr,      # [E, D] FP32 atomic (MODE=1)
    PDW_ptr,     # [E*GRID_PER_E, D] FP32 partial (MODE=2/3)
    B_rows,
    D: tl.constexpr,
    Dp_pad: tl.constexpr,
    Dm_pad: tl.constexpr,
    obs_clip_lim,
    gx_scale,
    MODE: tl.constexpr,
    DO_GX: tl.constexpr,
    SHARED_X: tl.constexpr,
    FUSE_OBS_BWD: tl.constexpr,
    HAS_GX_SCALE: tl.constexpr,
    GRID_PER_E: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Low-reg persistent RMSNorm bwd from SymEigenBasis (GYP, GYM) -> primal GX (+ fused obs_norm bwd)!"""
    pid = tl.program_id(0)
    e = pid // GRID_PER_E
    local_pid = pid - e * GRID_PER_E

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    kp = tl.load(RKP_ptr + offs, mask=mask, other=0)
    km = tl.load(RKM_ptr + offs, mask=mask, other=0)
    cp = tl.load(RCP_ptr + offs, mask=mask, other=0.0)
    cm = tl.load(RCM_ptr + offs, mask=mask, other=0.0)
    w_off = e * D + offs
    if DO_GX:
        w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
        if FUSE_OBS_BWD:
            istd = tl.load(OBS_ISTD_ptr + offs, mask=mask, other=1.0).to(tl.float32)

    if MODE > 0:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    ebase = e * B_rows
    x_ebase = 0 if SHARED_X else ebase

    r = local_pid
    while r < B_rows:
        p_row = (ebase + r) * Dp_pad
        m_row = (ebase + r) * Dm_pad
        gyp = tl.load(GYP_ptr + p_row + kp, mask=mask, other=0.0).to(tl.float32)
        gym = tl.load(GYM_ptr + m_row + km, mask=mask, other=0.0).to(tl.float32)
        gy = tl.where(mask, cp * gyp + cm * gym, 0.0)

        x = tl.load(X_ptr + (x_ebase + r) * D + offs, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.load(RRMS_ptr + ebase + r)
        xhat = tl.where(mask, x * rrms, 0.0)

        if MODE > 0:
            dw_acc += gy * xhat

        if DO_GX:
            gxhat = gy * w
            c2 = tl.sum(gxhat * xhat, axis=0) / D
            gx = rrms * (gxhat - xhat * c2)
            if FUSE_OBS_BWD:
                gx = tl.where(tl.abs(x) < obs_clip_lim, gx * istd, 0.0)
            if HAS_GX_SCALE:
                gx = gx * gx_scale
            tl.store(GX_ptr + (ebase + r) * D + offs, gx, mask=mask)
        r += GRID_PER_E

    if MODE == 1:
        tl.atomic_add(DW_ptr + w_off, dw_acc, mask=mask)
    elif MODE == 2:
        tl.store(PDW_ptr + pid * D + offs, dw_acc, mask=mask)
    elif MODE == 3:
        poff = pid * D + offs
        dw_acc += tl.load(PDW_ptr + poff, mask=mask, other=0.0)
        tl.store(PDW_ptr + poff, dw_acc, mask=mask)


def unit_rms_bwd_sym_gen(
    gyp: torch.Tensor,
    gym: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    rrms: torch.Tensor,
    basis: SymEigenBasis,
    gx_out: torch.Tensor | None,
    dw_out: torch.Tensor | None = None,
    *,
    obs_norm: FastRunningNorm | None = None,
    partial_dw: torch.Tensor | None = None,
    partial_accum: bool = False,
    partial_grid: int = 0,
    gx_scale: float = 1.0,
    shared_x: bool = False,
) -> None:
    if gyp.ndim == 3:
        e_num, b_rows = int(gyp.shape[0]), int(gyp.shape[1])
    else:
        e_num, b_rows = 1, int(gyp.shape[0])
    d = basis.dim
    bd = _next_pow2(d)
    do_partial = partial_dw is not None
    do_atomic = (not do_partial) and (dw_out is not None)
    mode = (3 if partial_accum else 2) if do_partial else (1 if do_atomic else 0)
    do_gx = gx_out is not None
    sm_c = _get_sm_count(gyp.device)
    if do_partial:
        g_per_e = int(partial_grid) if partial_grid > 0 else (int(partial_dw.shape[0]) // e_num)  # type: ignore[union-attr]
    else:
        g_per_e = min(b_rows, max(1, (2 * sm_c) // e_num))
    fuse_on = do_gx and (obs_norm is not None)
    _unit_rms_bwd_sym_gen_kernel[(e_num * g_per_e,)](
        gyp, gym, x, w, rrms,
        basis.rev_kp, basis.rev_km, basis.rev_cp, basis.rev_cm,
        gx_out if do_gx else x,
        obs_norm.inv_std if fuse_on else w,  # type: ignore[union-attr]
        dw_out if do_atomic else w,
        partial_dw if do_partial else w,
        b_rows,
        D=d, Dp_pad=basis.d_plus_pad, Dm_pad=basis.d_minus_pad,
        obs_clip_lim=(obs_norm.clip - 1e-3) if fuse_on else 1e9,  # type: ignore[union-attr]
        gx_scale=float(gx_scale),
        MODE=mode,
        DO_GX=do_gx,
        SHARED_X=shared_x,
        FUSE_OBS_BWD=fuse_on,
        HAS_GX_SCALE=(gx_scale != 1.0),
        GRID_PER_E=g_per_e,
        BLOCK_D=bd,
        num_warps=_warps_for_block(bd),
    )


# ============================================================================
# 5. Actor Fused Goal-Split + Emb-RMS Sym Forward & Hoisted-Goal Emb-RMS Backward
# ============================================================================


@triton.jit
def _fused_obs_norm_split_ge_rms_sym_fwd_kernel(
    OBS_ptr,          # [B, IN_DIM]
    OBS_MEAN_ptr,     # [IN_DIM]
    OBS_ISTD_ptr,     # [IN_DIM]
    GE_W_ptr,         # [GOAL_DIM]
    PA_ptr, PB_ptr, XCA_ptr, XCB_ptr,  # [Dp]
    MA_ptr, MB_ptr, MCA_ptr, MCB_ptr,  # [Dm]
    X_IN_ptr,         # [B, TRUNK_IN_DIM] BF16 (writes [:, :DIRECT_DIM])
    G_X_IN_ptr,       # [B, GOAL_DIM] BF16
    G_IN_P_ptr,       # [B, Dp_pad] BF16
    G_IN_M_ptr,       # [B, Dm_pad] BF16
    G_IN_R_ptr,       # [B] FP32
    IN_DIM: tl.constexpr,
    PROP_DIM: tl.constexpr,
    DIRECT_DIM: tl.constexpr,
    GOAL_DIM: tl.constexpr,
    TRUNK_IN_DIM: tl.constexpr,
    Dp: tl.constexpr,
    Dm: tl.constexpr,
    Dp_pad: tl.constexpr,
    Dm_pad: tl.constexpr,
    obs_clip,
    rms_eps,
    HAS_OBS_NORM: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_GP: tl.constexpr,
    BLOCK_GM: tl.constexpr,
):
    """Fuses Actor obs_norm + direct(proprio+pi_skip) store + Goal input RMSNorm + Goal SymEigenBasis split in 1 launch!"""
    row = tl.program_id(0)
    in_base = row * IN_DIM

    # 1. Direct slice (proprio + optional pi_skip goal frames) -> X_IN[:, :DIRECT_DIM]
    offs_p = tl.arange(0, BLOCK_P)
    mp = offs_p < DIRECT_DIM
    xp = tl.load(OBS_ptr + in_base + offs_p, mask=mp, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xp = tl.minimum(tl.maximum((xp - tl.load(OBS_MEAN_ptr + offs_p, mask=mp, other=0.0)) * tl.load(OBS_ISTD_ptr + offs_p, mask=mp, other=1.0), -obs_clip), obs_clip)
    tl.store(X_IN_ptr + row * TRUNK_IN_DIM + offs_p, xp.to(tl.bfloat16), mask=mp)

    # 2. Goal slice -> G_X_IN + rrms
    offs_g = tl.arange(0, BLOCK_G)
    mg = offs_g < GOAL_DIM
    g_src = PROP_DIM + offs_g
    xg = tl.load(OBS_ptr + in_base + g_src, mask=mg, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xg = tl.minimum(tl.maximum((xg - tl.load(OBS_MEAN_ptr + g_src, mask=mg, other=0.0)) * tl.load(OBS_ISTD_ptr + g_src, mask=mg, other=1.0), -obs_clip), obs_clip)
    xg_bf16 = xg.to(tl.bfloat16)
    tl.store(G_X_IN_ptr + row * GOAL_DIM + offs_g, xg_bf16, mask=mg)
    xg_f = xg_bf16.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(xg_f * xg_f, axis=0) / GOAL_DIM + rms_eps)
    tl.store(G_IN_R_ptr + row, rrms)

    # 3. Direct Goal SymEigenBasis (G_IN_P, G_IN_M) reading L1-resident G_X_IN (saves 8 global loads + 4 norm chains!)
    tl.debug_barrier()
    g_row = row * GOAL_DIM
    ogp = tl.arange(0, BLOCK_GP)
    mgp = ogp < Dp
    mgp_pad = ogp < Dp_pad
    pa = tl.load(PA_ptr + ogp, mask=mgp, other=0)
    pb = tl.load(PB_ptr + ogp, mask=mgp, other=0)
    pca = tl.load(XCA_ptr + ogp, mask=mgp, other=0.0)
    pcb = tl.load(XCB_ptr + ogp, mask=mgp, other=0.0)
    ga = tl.load(G_X_IN_ptr + g_row + pa, mask=mgp, other=0.0).to(tl.float32)
    gb = tl.load(G_X_IN_ptr + g_row + pb, mask=mgp, other=0.0).to(tl.float32)
    gw_p = tl.load(GE_W_ptr + pa, mask=mgp, other=0.0).to(tl.float32)
    yp = tl.where(mgp, (pca * ga + pcb * gb) * rrms * gw_p, 0.0).to(tl.bfloat16)
    tl.store(G_IN_P_ptr + row * Dp_pad + ogp, yp, mask=mgp_pad)

    ogm = tl.arange(0, BLOCK_GM)
    mgm = ogm < Dm
    mgm_pad = ogm < Dm_pad
    ma = tl.load(MA_ptr + ogm, mask=mgm, other=0)
    mb = tl.load(MB_ptr + ogm, mask=mgm, other=0)
    mca = tl.load(MCA_ptr + ogm, mask=mgm, other=0.0)
    mcb = tl.load(MCB_ptr + ogm, mask=mgm, other=0.0)
    gma = tl.load(G_X_IN_ptr + g_row + ma, mask=mgm, other=0.0).to(tl.float32)
    gmb = tl.load(G_X_IN_ptr + g_row + mb, mask=mgm, other=0.0).to(tl.float32)
    gw_m = tl.load(GE_W_ptr + ma, mask=mgm, other=0.0).to(tl.float32)
    ym = tl.where(mgm, (mca * gma + mcb * gmb) * rrms * gw_m, 0.0).to(tl.bfloat16)
    tl.store(G_IN_M_ptr + row * Dm_pad + ogm, ym, mask=mgm_pad)


def fused_obs_norm_split_ge_rms_sym_fwd(
    obs: torch.Tensor,
    obs_norm: FastRunningNorm | None,
    ge_in_w: torch.Tensor,
    goal_basis: SymEigenBasis,
    x_in_out: torch.Tensor,
    g_x_in_out: torch.Tensor,
    g_in_p_out: torch.Tensor,
    g_in_m_out: torch.Tensor,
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
    bgp = _next_pow2(goal_basis.d_plus_pad)
    bgm = _next_pow2(goal_basis.d_minus_pad)
    has_on = obs_norm is not None
    _fused_obs_norm_split_ge_rms_sym_fwd_kernel[(b,)](
        obs,
        obs_norm.mean if has_on else ge_in_w,
        obs_norm.inv_std if has_on else ge_in_w,
        ge_in_w,
        goal_basis.plus_a, goal_basis.plus_b, goal_basis.x_plus_ca, goal_basis.x_plus_cb,
        goal_basis.minus_a, goal_basis.minus_b, goal_basis.x_minus_ca, goal_basis.x_minus_cb,
        x_in_out, g_x_in_out, g_in_p_out, g_in_m_out, g_in_r_out,
        IN_DIM=in_dim, PROP_DIM=prop_dim, DIRECT_DIM=ddim, GOAL_DIM=goal_dim, TRUNK_IN_DIM=trunk_in_dim,
        Dp=goal_basis.d_plus, Dm=goal_basis.d_minus,
        Dp_pad=goal_basis.d_plus_pad, Dm_pad=goal_basis.d_minus_pad,
        obs_clip=obs_norm.clip if has_on else 10.0,
        rms_eps=float(rms_eps),
        HAS_OBS_NORM=has_on,
        BLOCK_P=bp, BLOCK_G=bg, BLOCK_GP=bgp, BLOCK_GM=bgm,
        num_warps=_warps_for_block(max(bp, bg)),
    )


@triton.jit
def _fused_goal_tanh_emb_rms_sym_fwd_kernel(
    ZRAW_PM_ptr,  # [2, B, Z_HALF] BF16 (from GoalEnc out sym GEMM!)
    ZB_ptr,       # [Z_DIM] FP32 (symmetric: ZB[0:Z_HALF] == ZB[Z_HALF:Z_DIM])
    EMB_W_ptr,    # [TRUNK_IN_DIM] FP32
    PA_ptr, PB_ptr, XCA_ptr, XCB_ptr,  # [Dp] for trunk_in_map
    MA_ptr, MB_ptr, MCA_ptr, MCB_ptr,  # [Dm] for trunk_in_map
    Z_FP32_ptr,   # [B, Z_DIM] FP32 out
    X_IN_ptr,     # [B, TRUNK_IN_DIM] BF16 (reads [:PROP_DIM], writes [PROP_DIM:])
    XP_OUT_ptr,   # [B, Dp_pad] BF16 out
    XM_OUT_ptr,   # [B, Dm_pad] BF16 out
    EMB_R_ptr,    # [B] FP32 out
    B_rows,
    PROP_DIM: tl.constexpr,
    Z_HALF: tl.constexpr,
    TRUNK_IN_DIM: tl.constexpr,
    Dp: tl.constexpr,
    Dm: tl.constexpr,
    Dp_pad: tl.constexpr,
    Dm_pad: tl.constexpr,
    rms_eps,
    BLOCK_P: tl.constexpr,
    BLOCK_ZH: tl.constexpr,
    BLOCK_TP: tl.constexpr,
    BLOCK_TM: tl.constexpr,
):
    """Fuses Goal tanh (from Hadamard z_raw_pm) + X_IN concat + Trunk Emb RMSNorm + Trunk SymEigenBasis split!"""
    row = tl.program_id(0)
    x_row = row * TRUNK_IN_DIM

    # 1. Reconstruct z_raw0/z_raw1 from Hadamard ZRAW_PM, apply bias+tanh, store Z_FP32 & X_IN[PROP_DIM:]
    oz = tl.arange(0, BLOCK_ZH)
    mz = oz < Z_HALF
    zrp = tl.load(ZRAW_PM_ptr + row * Z_HALF + oz, mask=mz, other=0.0).to(tl.float32)
    zrm = tl.load(ZRAW_PM_ptr + (B_rows + row) * Z_HALF + oz, mask=mz, other=0.0).to(tl.float32)
    zb = tl.load(ZB_ptr + oz, mask=mz, other=0.0).to(tl.float32)
    z0 = tl.extra.cuda.libdevice.tanh(_INV_SQRT2 * (zrp + zrm) + zb)
    z1 = tl.extra.cuda.libdevice.tanh(_INV_SQRT2 * (zrp - zrm) + zb)
    z_base = row * (2 * Z_HALF)
    tl.store(Z_FP32_ptr + z_base + oz, z0, mask=mz)
    tl.store(Z_FP32_ptr + z_base + Z_HALF + oz, z1, mask=mz)
    z0_bf = z0.to(tl.bfloat16)
    z1_bf = z1.to(tl.bfloat16)
    tl.store(X_IN_ptr + x_row + PROP_DIM + oz, z0_bf, mask=mz)
    tl.store(X_IN_ptr + x_row + PROP_DIM + Z_HALF + oz, z1_bf, mask=mz)
    z0f = tl.where(mz, z0_bf.to(tl.float32), 0.0)
    z1f = tl.where(mz, z1_bf.to(tl.float32), 0.0)

    # 2. Compute exact rrms over X_IN[0..TRUNK_IN_DIM)
    op = tl.arange(0, BLOCK_P)
    mp = op < PROP_DIM
    xp = tl.load(X_IN_ptr + x_row + op, mask=mp, other=0.0).to(tl.float32)
    sq = tl.sum(xp * xp, axis=0) + tl.sum(z0f * z0f, axis=0) + tl.sum(z1f * z1f, axis=0)
    rrms = tl.rsqrt(sq / TRUNK_IN_DIM + rms_eps)
    tl.store(EMB_R_ptr + row, rrms)

    # 3. Ensure stores to X_IN[PROP_DIM:] are visible within this CTA (same thread / warp-level? No, cross-thread!)
    tl.debug_barrier()

    # 4. Direct Trunk SymEigenBasis split -> XP_OUT, XM_OUT
    otp = tl.arange(0, BLOCK_TP)
    mtp = otp < Dp
    mtp_pad = otp < Dp_pad
    pa = tl.load(PA_ptr + otp, mask=mtp, other=0)
    pb = tl.load(PB_ptr + otp, mask=mtp, other=0)
    pca = tl.load(XCA_ptr + otp, mask=mtp, other=0.0)
    pcb = tl.load(XCB_ptr + otp, mask=mtp, other=0.0)
    xa = tl.load(X_IN_ptr + x_row + pa, mask=mtp, other=0.0).to(tl.float32)
    xb = tl.load(X_IN_ptr + x_row + pb, mask=mtp, other=0.0).to(tl.float32)
    wp = tl.load(EMB_W_ptr + pa, mask=mtp, other=0.0).to(tl.float32)
    yp = tl.where(mtp, (pca * xa + pcb * xb) * rrms * wp, 0.0).to(tl.bfloat16)
    tl.store(XP_OUT_ptr + row * Dp_pad + otp, yp, mask=mtp_pad)

    otm = tl.arange(0, BLOCK_TM)
    mtm = otm < Dm
    mtm_pad = otm < Dm_pad
    ma = tl.load(MA_ptr + otm, mask=mtm, other=0)
    mb = tl.load(MB_ptr + otm, mask=mtm, other=0)
    mca = tl.load(MCA_ptr + otm, mask=mtm, other=0.0)
    mcb = tl.load(MCB_ptr + otm, mask=mtm, other=0.0)
    xma = tl.load(X_IN_ptr + x_row + ma, mask=mtm, other=0.0).to(tl.float32)
    xmb = tl.load(X_IN_ptr + x_row + mb, mask=mtm, other=0.0).to(tl.float32)
    wm = tl.load(EMB_W_ptr + ma, mask=mtm, other=0.0).to(tl.float32)
    ym = tl.where(mtm, (mca * xma + mcb * xmb) * rrms * wm, 0.0).to(tl.bfloat16)
    tl.store(XM_OUT_ptr + row * Dm_pad + otm, ym, mask=mtm_pad)


def fused_goal_tanh_emb_rms_sym_fwd(
    z_raw_pm: torch.Tensor,
    z_b: torch.Tensor,
    emb_w: torch.Tensor,
    trunk_basis: SymEigenBasis,
    z_fp32_out: torch.Tensor,
    x_in_inout: torch.Tensor,
    xp_out: torch.Tensor,
    xm_out: torch.Tensor,
    emb_r_out: torch.Tensor,
    *,
    prop_dim: int,
    z_dim: int,
    trunk_in_dim: int,
    rms_eps: float = 1e-6,
) -> None:
    b = int(z_raw_pm.shape[1])
    z_half = z_dim // 2
    bp = _next_pow2(prop_dim)
    bzh = max(32, int(triton.next_power_of_2(z_half)))
    btp = _next_pow2(trunk_basis.d_plus_pad)
    btm = _next_pow2(trunk_basis.d_minus_pad)
    _fused_goal_tanh_emb_rms_sym_fwd_kernel[(b,)](
        z_raw_pm, z_b, emb_w,
        trunk_basis.plus_a, trunk_basis.plus_b, trunk_basis.x_plus_ca, trunk_basis.x_plus_cb,
        trunk_basis.minus_a, trunk_basis.minus_b, trunk_basis.x_minus_ca, trunk_basis.x_minus_cb,
        z_fp32_out, x_in_inout, xp_out, xm_out, emb_r_out,
        b,
        PROP_DIM=prop_dim, Z_HALF=z_half, TRUNK_IN_DIM=trunk_in_dim,
        Dp=trunk_basis.d_plus, Dm=trunk_basis.d_minus,
        Dp_pad=trunk_basis.d_plus_pad, Dm_pad=trunk_basis.d_minus_pad,
        rms_eps=float(rms_eps),
        BLOCK_P=bp, BLOCK_ZH=bzh, BLOCK_TP=btp, BLOCK_TM=btm,
        num_warps=_warps_for_block(bp),
    )


# --- V2.2: Fused Emb-RMS Sym Backward + Proprio-Only d_obs + Hoisted Goal gz_post capture! ---


@triton.jit
def _actor_emb_rms_bwd_sym_hoist_kernel(
    GYP_ptr,        # [B, Dp_pad] BF16
    GYM_ptr,        # [B, Dm_pad] BF16
    X_IN_ptr,       # [B, D] BF16 (D = PROP_DIM + Z_DIM)
    W_ptr,          # [D] FP32
    RRMS_ptr,       # [B] FP32
    RKP_ptr, RKM_ptr, RCP_ptr, RCM_ptr,  # [D]
    OBS_ISTD_ptr,   # [IN_DIM] FP32 (reads [:PROP_DIM] when FUSE_OBS_BWD)
    D_OBS_OUT_ptr,  # [B, D_OBS_STRIDE] FP32 (writes [:PROP_DIM] when WRITE_D_OBS)
    GZ_POST_ptr,    # [B, Z_DIM] FP32 out (captured for hoisted batched GoalEnc bwd!)
    DW_ptr,         # [D] FP32 atomic (MODE=1)
    PDW_ptr,        # [GRID, D] FP32 partial (MODE=2/3)
    B_rows,
    D: tl.constexpr,
    PROP_DIM: tl.constexpr,
    DIRECT_DIM: tl.constexpr,
    Z_DIM: tl.constexpr,
    Dp_pad: tl.constexpr,
    Dm_pad: tl.constexpr,
    D_OBS_STRIDE: tl.constexpr,
    obs_clip_lim,
    inv_g_scale,
    MODE: tl.constexpr,
    WRITE_D_OBS: tl.constexpr,
    FUSE_OBS_BWD: tl.constexpr,
    HAS_INV_SCALE: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fuses Trunk Emb-RMS sym bwd + proprio-only d_obs_out (+obs_norm bwd + inv_scale) + gz_post capture!

    Eliminates 23x `_fused_obs_norm_combine_bwd_kernel` AND removes GoalEncoder bwd from the 24-step loop!
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    kp = tl.load(RKP_ptr + offs, mask=mask, other=0)
    km = tl.load(RKM_ptr + offs, mask=mask, other=0)
    cp = tl.load(RCP_ptr + offs, mask=mask, other=0.0)
    cm = tl.load(RCM_ptr + offs, mask=mask, other=0.0)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m_prop = offs < PROP_DIM
    m_z = (offs >= DIRECT_DIM) & mask
    if WRITE_D_OBS and FUSE_OBS_BWD:
        istd = tl.load(OBS_ISTD_ptr + offs, mask=m_prop, other=1.0).to(tl.float32)

    if MODE > 0:
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    r = pid
    while r < B_rows:
        gyp = tl.load(GYP_ptr + r * Dp_pad + kp, mask=mask, other=0.0).to(tl.float32)
        gym = tl.load(GYM_ptr + r * Dm_pad + km, mask=mask, other=0.0).to(tl.float32)
        gy = tl.where(mask, cp * gyp + cm * gym, 0.0)

        x = tl.load(X_IN_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.load(RRMS_ptr + r)
        xhat = tl.where(mask, x * rrms, 0.0)

        if MODE > 0:
            dw_acc += gy * xhat

        gxhat = gy * w
        c2 = tl.sum(gxhat * xhat, axis=0) / D
        gx = rrms * (gxhat - xhat * c2)

        # Save goal latent cotangent gx[:, DIRECT_DIM:DIRECT_DIM+Z_DIM] for batched GoalEnc bwd!
        tl.store(GZ_POST_ptr + r * Z_DIM + (offs - DIRECT_DIM), gx, mask=m_z)

        if WRITE_D_OBS:
            gp = gx
            if FUSE_OBS_BWD:
                gp = tl.where(tl.abs(x) < obs_clip_lim, gp * istd, 0.0)
            if HAS_INV_SCALE:
                gp = gp * inv_g_scale
            tl.store(D_OBS_OUT_ptr + r * D_OBS_STRIDE + offs, gp, mask=m_prop)
        r += GRID

    if MODE == 1:
        tl.atomic_add(DW_ptr + offs, dw_acc, mask=mask)
    elif MODE == 2:
        tl.store(PDW_ptr + pid * D + offs, dw_acc, mask=mask)
    elif MODE == 3:
        poff = pid * D + offs
        dw_acc += tl.load(PDW_ptr + poff, mask=mask, other=0.0)
        tl.store(PDW_ptr + poff, dw_acc, mask=mask)


def actor_emb_rms_bwd_sym_hoist(
    gyp: torch.Tensor,
    gym: torch.Tensor,
    x_in: torch.Tensor,
    w: torch.Tensor,
    rrms: torch.Tensor,
    trunk_basis: SymEigenBasis,
    gz_post_out: torch.Tensor,
    *,
    prop_dim: int,
    z_dim: int,
    direct_dim: int | None = None,
    d_obs_out: torch.Tensor | None = None,
    obs_norm: FastRunningNorm | None = None,
    inv_g_scale: float = 1.0,
    dw_out: torch.Tensor | None = None,
    partial_dw: torch.Tensor | None = None,
    partial_accum: bool = False,
    partial_grid: int = 0,
) -> None:
    b_rows = int(gyp.shape[0])
    d = trunk_basis.dim
    ddim = int(prop_dim if direct_dim is None else direct_dim)
    bd = _next_pow2(d)
    do_partial = partial_dw is not None
    do_atomic = (not do_partial) and (dw_out is not None)
    mode = (3 if partial_accum else 2) if do_partial else (1 if do_atomic else 0)
    sm_c = _get_sm_count(gyp.device)
    grid = int(partial_grid) if (do_partial and partial_grid > 0) else min(b_rows, 2 * sm_c)
    write_dobs = d_obs_out is not None
    fuse_on = write_dobs and (obs_norm is not None)
    d_obs_stride = int(d_obs_out.stride(0)) if write_dobs else prop_dim  # type: ignore[union-attr]
    _actor_emb_rms_bwd_sym_hoist_kernel[(grid,)](
        gyp, gym, x_in, w, rrms,
        trunk_basis.rev_kp, trunk_basis.rev_km, trunk_basis.rev_cp, trunk_basis.rev_cm,
        obs_norm.inv_std if fuse_on else w,  # type: ignore[union-attr]
        d_obs_out if write_dobs else gz_post_out,
        gz_post_out,
        dw_out if do_atomic else w,
        partial_dw if do_partial else w,
        b_rows,
        D=d, PROP_DIM=prop_dim, DIRECT_DIM=ddim, Z_DIM=z_dim,
        Dp_pad=trunk_basis.d_plus_pad, Dm_pad=trunk_basis.d_minus_pad,
        D_OBS_STRIDE=d_obs_stride,
        obs_clip_lim=(obs_norm.clip - 1e-3) if fuse_on else 1e9,  # type: ignore[union-attr]
        inv_g_scale=float(inv_g_scale),
        MODE=mode,
        WRITE_D_OBS=write_dobs,
        FUSE_OBS_BWD=fuse_on,
        HAS_INV_SCALE=(inv_g_scale != 1.0),
        GRID=grid,
        BLOCK_D=bd,
        num_warps=_warps_for_block(bd),
    )


# --- Batched Goal Tanh Bwd (Hadamard out [2, M, Z_HALF] + direct sym bias grad!) ---


@triton.jit
def _goal_tanh_bwd_sym_batched_kernel(
    GZ_POST_ptr,  # [M, 2*Z_HALF] FP32
    Z_FP32_ptr,   # [M, 2*Z_HALF] FP32
    DZ_PM_ptr,    # [2, M, Z_HALF] BF16 out (supports strided pm plane!)
    DZB_ptr,      # [2*Z_HALF] FP32 atomic out (when DO_DB)
    M_rows,
    STRIDE_DZ_PM,
    Z_HALF: tl.constexpr,
    DO_DB: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK_ZH: tl.constexpr,
):
    """Saturated batched Goal tanh bwd over M=H*B rows -> Hadamard [2, M, Z_HALF] + sym bias grad!"""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_ZH)
    mask = offs < Z_HALF
    if DO_DB:
        db_acc = tl.zeros((BLOCK_ZH,), dtype=tl.float32)
    r = pid
    while r < M_rows:
        base = r * (2 * Z_HALF)
        g0 = tl.load(GZ_POST_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        g1 = tl.load(GZ_POST_ptr + base + Z_HALF + offs, mask=mask, other=0.0).to(tl.float32)
        z0 = tl.load(Z_FP32_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        z1 = tl.load(Z_FP32_ptr + base + Z_HALF + offs, mask=mask, other=0.0).to(tl.float32)
        dz0 = g0 * (1.0 - z0 * z0)
        dz1 = g1 * (1.0 - z1 * z1)
        if DO_DB:
            db_acc += 0.5 * (dz0 + dz1)
        dzp = _INV_SQRT2 * (dz0 + dz1)
        dzm = _INV_SQRT2 * (dz0 - dz1)
        tl.store(DZ_PM_ptr + r * Z_HALF + offs, dzp.to(tl.bfloat16), mask=mask)
        tl.store(DZ_PM_ptr + STRIDE_DZ_PM + r * Z_HALF + offs, dzm.to(tl.bfloat16), mask=mask)
        r += GRID
    if DO_DB:
        tl.atomic_add(DZB_ptr + offs, db_acc, mask=mask)
        tl.atomic_add(DZB_ptr + Z_HALF + offs, db_acc, mask=mask)


def goal_tanh_bwd_sym_batched(
    gz_post: torch.Tensor,
    z_fp32: torch.Tensor,
    dz_pm_out: torch.Tensor,
    dzb_out: torch.Tensor | None = None,
) -> None:
    m_rows = int(gz_post.shape[0])
    z_half = int(dz_pm_out.shape[-1])
    bzh = max(32, int(triton.next_power_of_2(z_half)))
    sm_c = _get_sm_count(gz_post.device)
    grid = min(m_rows, 2 * sm_c)
    do_db = dzb_out is not None
    _goal_tanh_bwd_sym_batched_kernel[(grid,)](
        gz_post, z_fp32, dz_pm_out,
        dzb_out if do_db else gz_post,
        m_rows, int(dz_pm_out.stride(0)), Z_HALF=z_half, DO_DB=do_db, GRID=grid, BLOCK_ZH=bzh, num_warps=2,
    )


# ============================================================================
# 6. Blackwell sm_120 FP8 Dynamic Row/Tensor Scale Quantization Helper (V2.6)
# ============================================================================

_FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _quant_bf16_to_fp8_tensor_kernel(
    X_ptr,
    Y_ptr,
    SCALE_ptr,    # [1] FP32 (= amax / 448.0)
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    sc = tl.load(SCALE_ptr)
    inv_sc = 1.0 / tl.maximum(sc, 1e-12)
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.minimum(tl.maximum(x * inv_sc, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Y_ptr + offs, q, mask=mask)


@triton.jit
def _amax_reduce_kernel(X_ptr, OUT_SCALE_ptr, N, NUM_BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = NUM_BLOCKS * BLOCK
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mx = tl.zeros((BLOCK,), dtype=tl.float32)
    while tl.min(idx, axis=0) < N:
        m = idx < N
        v = tl.abs(tl.load(X_ptr + idx, mask=m, other=0.0).to(tl.float32))
        mx = tl.maximum(mx, v)
        idx += stride
    bmax = tl.max(mx, axis=0)
    # Atomic max via int bitcast (non-negative FP32 is order-preserving!)
    tl.atomic_max(OUT_SCALE_ptr, bmax / 448.0)


def quant_bf16_to_fp8_tensor(x: torch.Tensor, out_fp8: torch.Tensor, scale_t: torch.Tensor) -> None:
    n = x.numel()
    scale_t.fill_(1e-12)
    n_red = 170
    _amax_reduce_kernel[(n_red,)](x, scale_t, n, NUM_BLOCKS=n_red, BLOCK=1024, num_warps=8)
    _quant_bf16_to_fp8_tensor_kernel[(triton.cdiv(n, 1024),)](x, out_fp8, scale_t, n, BLOCK=1024, num_warps=4)


# --- Rowwise FP8 (scale [R, 1] x [1, N]) Fused Kernels for Blackwell sm_120 Pure-Inference v_mid ---


@triton.jit
def _quant_rows_fp8_kernel(
    X_ptr,        # [R, K] BF16/FP32
    Y_ptr,        # [R, K] FP8 e4m3fn out
    S_ptr,        # [R] FP32 out (= max(amax/448, 1e-12))
    R_rows,
    K: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = pid * TILE_R + tl.arange(0, TILE_R)
    offs_k = tl.arange(0, BLOCK_K)
    mr = offs_r < R_rows
    mk = offs_k < K
    mask = mr[:, None] & mk[None, :]
    x = tl.load(X_ptr + offs_r[:, None] * K + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    sc = tl.maximum(amax / 448.0, 1e-12)
    q = tl.minimum(tl.maximum(x / sc[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Y_ptr + offs_r[:, None] * K + offs_k[None, :], q, mask=mask)
    tl.store(S_ptr + offs_r, sc, mask=mr)


def quant_rows_to_fp8(x: torch.Tensor, y_fp8_out: torch.Tensor, scale_out: torch.Tensor) -> None:
    """Rowwise dynamic FP8 quantization along last axis K for arbitrary leading batch dims."""
    k = int(x.shape[-1])
    r = x.numel() // k
    bk = _next_pow2(k)
    tile_r = 8 if bk <= 256 else (4 if bk <= 512 else 2)
    _quant_rows_fp8_kernel[(triton.cdiv(r, tile_r),)](
        x, y_fp8_out, scale_out, r, K=k, TILE_R=tile_r, BLOCK_K=bk, num_warps=_warps_sym(bk)
    )


@triton.jit
def _fused_obs_norm_ens_rms_sym_fp8_fwd_kernel(
    COBS_ptr,           # [B, D]
    OBS_MEAN_ptr,       # [D]
    OBS_ISTD_ptr,       # [D]
    W_ptr,              # [E, D] FP32
    PA_ptr, PB_ptr, XCA_ptr, XCB_ptr,  # [Dp]
    MA_ptr, MB_ptr, MCA_ptr, MCB_ptr,  # [Dm]
    XP_FP8_ptr,         # [E, B, Dp_pad] FP8
    XM_FP8_ptr,         # [E, B, Dm_pad] FP8
    SP_ptr,             # [E, B, 1] FP32
    SM_ptr,             # [E, B, 1] FP32
    B_rows,
    D: tl.constexpr,
    Dp: tl.constexpr,
    Dm: tl.constexpr,
    Dp_pad: tl.constexpr,
    Dm_pad: tl.constexpr,
    obs_clip,
    norm_eps,
    E_NUM: tl.constexpr,
    HAS_OBS_NORM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-launch Critic obs_norm + RMSNorm + SymEigenBasis split -> Rowwise FP8 (zero extra pass!)."""
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    x = tl.load(COBS_ptr + row * D + offs_d, mask=md, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        mu = tl.load(OBS_MEAN_ptr + offs_d, mask=md, other=0.0).to(tl.float32)
        istd = tl.load(OBS_ISTD_ptr + offs_d, mask=md, other=1.0).to(tl.float32)
        x = tl.minimum(tl.maximum((x - mu) * istd, -obs_clip), obs_clip)
    xf = x.to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + norm_eps)

    offs_p = tl.arange(0, BLOCK_P)
    mp = offs_p < Dp
    mp_pad = offs_p < Dp_pad
    pa = tl.load(PA_ptr + offs_p, mask=mp, other=0)
    pb = tl.load(PB_ptr + offs_p, mask=mp, other=0)
    pca = tl.load(XCA_ptr + offs_p, mask=mp, other=0.0)
    pcb = tl.load(XCB_ptr + offs_p, mask=mp, other=0.0)
    xa_p = tl.load(COBS_ptr + row * D + pa, mask=mp, other=0.0).to(tl.float32)
    xb_p = tl.load(COBS_ptr + row * D + pb, mask=mp, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xa_p = tl.minimum(tl.maximum((xa_p - tl.load(OBS_MEAN_ptr + pa, mask=mp, other=0.0)) * tl.load(OBS_ISTD_ptr + pa, mask=mp, other=1.0), -obs_clip), obs_clip)
        xb_p = tl.minimum(tl.maximum((xb_p - tl.load(OBS_MEAN_ptr + pb, mask=mp, other=0.0)) * tl.load(OBS_ISTD_ptr + pb, mask=mp, other=1.0), -obs_clip), obs_clip)
    xa_p = xa_p.to(tl.bfloat16).to(tl.float32)
    xb_p = xb_p.to(tl.bfloat16).to(tl.float32)

    offs_m = tl.arange(0, BLOCK_M)
    mm = offs_m < Dm
    mm_pad = offs_m < Dm_pad
    ma = tl.load(MA_ptr + offs_m, mask=mm, other=0)
    mb = tl.load(MB_ptr + offs_m, mask=mm, other=0)
    mca = tl.load(MCA_ptr + offs_m, mask=mm, other=0.0)
    mcb = tl.load(MCB_ptr + offs_m, mask=mm, other=0.0)
    xa_m = tl.load(COBS_ptr + row * D + ma, mask=mm, other=0.0).to(tl.float32)
    xb_m = tl.load(COBS_ptr + row * D + mb, mask=mm, other=0.0).to(tl.float32)
    if HAS_OBS_NORM:
        xa_m = tl.minimum(tl.maximum((xa_m - tl.load(OBS_MEAN_ptr + ma, mask=mm, other=0.0)) * tl.load(OBS_ISTD_ptr + ma, mask=mm, other=1.0), -obs_clip), obs_clip)
        xb_m = tl.minimum(tl.maximum((xb_m - tl.load(OBS_MEAN_ptr + mb, mask=mm, other=0.0)) * tl.load(OBS_ISTD_ptr + mb, mask=mm, other=1.0), -obs_clip), obs_clip)
    xa_m = xa_m.to(tl.bfloat16).to(tl.float32)
    xb_m = xb_m.to(tl.bfloat16).to(tl.float32)

    xp_base = (pca * xa_p + pcb * xb_p) * rstd
    xm_base = (mca * xa_m + mcb * xb_m) * rstd

    for e in tl.static_range(E_NUM):
        wp = tl.load(W_ptr + e * D + pa, mask=mp, other=0.0).to(tl.float32)
        wm = tl.load(W_ptr + e * D + ma, mask=mm, other=0.0).to(tl.float32)
        yp = tl.where(mp, xp_base * wp, 0.0)
        ym = tl.where(mm, xm_base * wm, 0.0)
        sp = tl.maximum(tl.max(tl.abs(yp), axis=0) / 448.0, 1e-12)
        sm = tl.maximum(tl.max(tl.abs(ym), axis=0) / 448.0, 1e-12)
        yp_q = tl.minimum(tl.maximum(yp / sp, -448.0), 448.0).to(tl.float8e4nv)
        ym_q = tl.minimum(tl.maximum(ym / sm, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(XP_FP8_ptr + (e * B_rows + row) * Dp_pad + offs_p, yp_q, mask=mp_pad)
        tl.store(XM_FP8_ptr + (e * B_rows + row) * Dm_pad + offs_m, ym_q, mask=mm_pad)
        tl.store(SP_ptr + e * B_rows + row, sp)
        tl.store(SM_ptr + e * B_rows + row, sm)


def fused_obs_norm_ens_rms_sym_fp8_fwd(
    cobs: torch.Tensor,
    obs_norm: FastRunningNorm | None,
    emb_w: torch.Tensor,
    basis: SymEigenBasis,
    xp_fp8_out: torch.Tensor,
    xm_fp8_out: torch.Tensor,
    sp_out: torch.Tensor,
    sm_out: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    b_rows, d = int(cobs.shape[0]), int(cobs.shape[1])
    e_num = int(emb_w.shape[0])
    bd = _next_pow2(d)
    bp = _next_pow2(basis.d_plus_pad)
    bm = _next_pow2(basis.d_minus_pad)
    has_on = obs_norm is not None
    _fused_obs_norm_ens_rms_sym_fp8_fwd_kernel[(b_rows,)](
        cobs,
        obs_norm.mean if has_on else emb_w,
        obs_norm.inv_std if has_on else emb_w,
        emb_w,
        basis.plus_a, basis.plus_b, basis.x_plus_ca, basis.x_plus_cb,
        basis.minus_a, basis.minus_b, basis.x_minus_ca, basis.x_minus_cb,
        xp_fp8_out, xm_fp8_out, sp_out, sm_out,
        b_rows,
        D=d, Dp=basis.d_plus, Dm=basis.d_minus,
        Dp_pad=basis.d_plus_pad, Dm_pad=basis.d_minus_pad,
        obs_clip=obs_norm.clip if has_on else 10.0,
        norm_eps=float(eps),
        E_NUM=e_num,
        HAS_OBS_NORM=has_on,
        BLOCK_D=bd, BLOCK_P=bp, BLOCK_M=bm,
        num_warps=_warps_for_block(bd),
    )


@triton.jit
def _unit_ln_fwd_sym_fp8_kernel(
    ZPM_ptr,       # [E, 2, B, M] BF16
    W_ptr,         # [E, 2M] FP32
    B_ptr,         # [E, 2M] FP32
    RESPM_ptr,     # [E, 2, B, M] BF16 (optional)
    YPM_FP8_ptr,   # [E, 2, B, M] FP8 out
    SPM_ptr,       # [E, 2, B, 1] FP32 out
    YPM_BF16_ptr,  # [E, 2, B, M] BF16 optional out (for residual carry / BPTT bwd!)
    MEAN_ptr,      # [E, B] FP32 optional out
    RSTD_ptr,      # [E, B] FP32 optional out
    B_rows,
    M,
    eps,
    ACT_SILU: tl.constexpr,
    ADD_RES: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused Sym-Butterfly UnitLN + SiLU (+res) -> Rowwise FP8 (cuts output HBM writes 2x!)."""
    row = tl.program_id(0)
    e = row // B_rows
    r = row - e * B_rows
    offs = tl.arange(0, BLOCK_M)
    mask = offs < M

    p_off = ((e * 2) * B_rows + r) * M + offs
    m_off = ((e * 2 + 1) * B_rows + r) * M + offs
    zp = tl.load(ZPM_ptr + p_off, mask=mask, other=0.0).to(tl.float32)
    zm = tl.load(ZPM_ptr + m_off, mask=mask, other=0.0).to(tl.float32)

    x0 = _INV_SQRT2 * (zp + zm)
    x1 = _INV_SQRT2 * (zp - zm)
    inv_d = 0.5 / M
    mean = (tl.sum(tl.where(mask, x0, 0.0), axis=0) + tl.sum(tl.where(mask, x1, 0.0), axis=0)) * inv_d
    xc0 = tl.where(mask, x0 - mean, 0.0)
    xc1 = tl.where(mask, x1 - mean, 0.0)
    var = (tl.sum(xc0 * xc0, axis=0) + tl.sum(xc1 * xc1, axis=0)) * inv_d
    rstd = tl.rsqrt(var + eps)
    if SAVE_STATS:
        tl.store(MEAN_ptr + e * B_rows + r, mean)
        tl.store(RSTD_ptr + e * B_rows + r, rstd)

    w_off = e * (2 * M) + offs
    w = tl.load(W_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + w_off, mask=mask, other=0.0).to(tl.float32)

    u0 = (xc0 * rstd) * w + b
    u1 = (xc1 * rstd) * w + b
    if ACT_SILU:
        a0 = u0 * tl.sigmoid(u0)
        a1 = u1 * tl.sigmoid(u1)
    else:
        a0 = u0
        a1 = u1

    yp = tl.where(mask, _INV_SQRT2 * (a0 + a1), 0.0)
    ym = tl.where(mask, _INV_SQRT2 * (a0 - a1), 0.0)
    if ADD_RES:
        yp = yp + tl.load(RESPM_ptr + p_off, mask=mask, other=0.0).to(tl.float32)
        ym = ym + tl.load(RESPM_ptr + m_off, mask=mask, other=0.0).to(tl.float32)

    if WRITE_BF16:
        tl.store(YPM_BF16_ptr + p_off, yp.to(tl.bfloat16), mask=mask)
        tl.store(YPM_BF16_ptr + m_off, ym.to(tl.bfloat16), mask=mask)

    sp = tl.maximum(tl.max(tl.abs(yp), axis=0) / 448.0, 1e-12)
    sm = tl.maximum(tl.max(tl.abs(ym), axis=0) / 448.0, 1e-12)
    tl.store(YPM_FP8_ptr + p_off, tl.minimum(tl.maximum(yp / sp, -448.0), 448.0).to(tl.float8e4nv), mask=mask)
    tl.store(YPM_FP8_ptr + m_off, tl.minimum(tl.maximum(ym / sm, -448.0), 448.0).to(tl.float8e4nv), mask=mask)
    tl.store(SPM_ptr + (e * 2) * B_rows + r, sp)
    tl.store(SPM_ptr + (e * 2 + 1) * B_rows + r, sm)


def unit_ln_fwd_sym_fp8(
    z_pm: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    y_pm_fp8_out: torch.Tensor,
    s_pm_out: torch.Tensor,
    *,
    y_pm_bf16_out: torch.Tensor | None = None,
    res_pm: torch.Tensor | None = None,
    mean_out: torch.Tensor | None = None,
    rstd_out: torch.Tensor | None = None,
    eps: float = 1e-5,
    act_silu: bool = True,
) -> None:
    e_num, _, b_rows, m = z_pm.shape
    bm = _next_pow2(m)
    save_stats = (mean_out is not None) and (rstd_out is not None)
    _unit_ln_fwd_sym_fp8_kernel[(e_num * b_rows,)](
        z_pm, w, b,
        res_pm if res_pm is not None else z_pm,
        y_pm_fp8_out, s_pm_out,
        y_pm_bf16_out if y_pm_bf16_out is not None else z_pm,
        mean_out if save_stats else s_pm_out,
        rstd_out if save_stats else s_pm_out,
        b_rows, m, float(eps),
        ACT_SILU=act_silu,
        ADD_RES=(res_pm is not None),
        WRITE_BF16=(y_pm_bf16_out is not None),
        SAVE_STATS=save_stats,
        BLOCK_M=bm,
        num_warps=_warps_sym(bm),
    )
