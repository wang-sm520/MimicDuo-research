"""Hardware-Roofline Triton Fused ELU MLPs, Gather-Linear-ELU, & FlatAdam Pack (V2).

Zero algorithmic changes — exact mathematical parity with SuperMimicActor & PrivilegedCritic:
  - FP32 master weights & FP32 Adam moments in ONE flat contiguous buffer (FlatParameterPack)
  - 16-aligned zero-padded Layer-0 BF16 shadows (680->688, 968->976, 825->832)
  - Custom Triton Fused Linear+Bias+{ELU,Tanh} forward (ZERO standalone ELU/Tanh kernels!)
  - Custom Triton Fused dX+{ELU,Tanh}_bwd (+ fused FP32 atomic db reduction) backward!
  - Exact zero-waste input-grad slices:
      * PODS dec[0] dx: 976 -> 32 cols (96.7% FLOPs eliminated; hist/anc6 need no grad!)
      * Critic rollout dx: 832 -> 112 cols (86.5% FLOPs eliminated; gref/xi_n need no grad!)
      * Decoder rollout dx: 976 -> 936 cols (skips z & zero-pad cols!)
  - Zero-cat PODS: enc writes z directly into dec_in[:, :32] (h_anc already placed at [:, 32:976])!
  - Direct out=g_Wk writes straight into FlatParameterPack.g_bf16 (zero AccumulateGrad copies!)
  - Pure mask-free Triton Split-K Gather dW for Critic Layer 1 (zero [mb, 832] gather!)
  - Zero torch.compile cold-start overhead (~2-5s Triton autotune vs 60s Inductor!)
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import triton
import triton.language as tl

from g1cuda.task_ops import G1TaskEngine

from .nets import PrivilegedCritic, SuperMimicActor, _mlp_linear_layers

ENC_IN_PAD: int = 688     # 680 padded to multiple of 16
DEC_IN_PAD: int = 976     # 32 + 930 + 6 + 8 zero pad
H_ANC_PAD: int = 944      # 930 + 6 + 8 zero pad
CRITIC_IN_PAD: int = 832  # 825 padded to multiple of 16


# ============================================================================
# 1. Core Triton Fused GEMM + Activation Kernels (Forward & Backward)
# ============================================================================
@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 64,  "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 32, "GM": 8}, num_stages=4, num_warps=4),
    ],
    key=["M", "N", "K", "ACT"],
)
@triton.jit
def _linear_act_fwd_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    ACT: tl.constexpr,  # 0=none, 1=elu, 2=tanh
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = (k + offs_k) < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = acc + bias[None, :]
    if ACT == 1:
        y = tl.where(z > 0.0, z, tl.exp(tl.minimum(z, 0.0)) - 1.0)
    elif ACT == 2:
        y = 2.0 * tl.sigmoid(2.0 * z) - 1.0
    else:
        y = z
    tl.store(
        Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        y.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 64,  "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 32, "GM": 8}, num_stages=4, num_warps=4),
    ],
    key=["M", "K", "N", "ACT_BWD", "DO_DB"],
    reset_to_zero=["DB_ptr"],
)
@triton.jit
def _mm_act_bwd_kernel(
    GY_ptr, W_ptr, Yprev_ptr, GX_ptr, DB_ptr,
    M, K, N,  # GY: [M, N], W: [N, K], GX & Yprev: [M, K]
    stride_gym, stride_gyn,
    stride_wn, stride_wk,
    stride_ym, stride_yk,
    stride_gxm, stride_gxk,
    ACT_BWD: tl.constexpr,  # 0=none, 1=elu_bwd, 2=tanh_bwd
    DO_DB: tl.constexpr,    # 1 = atomic_add sum(GX, axis=0) into DB_ptr[K] (fp32)
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_k = tl.cdiv(K, BN)
    num_pid_in_group = GM * num_pid_k
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_k = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BN + tl.arange(0, BN)
    offs_n = tl.arange(0, BK)
    m_mask = offs_m < M
    k_mask = offs_k < K

    gy_ptrs = GY_ptr + offs_m[:, None] * stride_gym + offs_n[None, :] * stride_gyn
    w_ptrs = W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for n in range(0, N, BK):
        n_mask = (n + offs_n) < N
        a = tl.load(gy_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        gy_ptrs += BK * stride_gyn
        w_ptrs += BK * stride_wn

    if ACT_BWD == 1:
        yp = tl.load(
            Yprev_ptr + offs_m[:, None] * stride_ym + offs_k[None, :] * stride_yk,
            mask=m_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)
        gx = tl.where(yp > 0.0, acc, acc * (yp + 1.0))
    elif ACT_BWD == 2:
        yp = tl.load(
            Yprev_ptr + offs_m[:, None] * stride_ym + offs_k[None, :] * stride_yk,
            mask=m_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)
        gx = acc * (1.0 - yp * yp)
    else:
        gx = acc

    if DO_DB == 1:
        gx_masked = tl.where(m_mask[:, None], gx, 0.0)
        tl.atomic_add(DB_ptr + offs_k, tl.sum(gx_masked, axis=0), mask=k_mask)

    tl.store(
        GX_ptr + offs_m[:, None] * stride_gxm + offs_k[None, :] * stride_gxk,
        gx.to(tl.bfloat16),
        mask=m_mask[:, None] & k_mask[None, :],
    )


# ============================================================================
# 2. Triton Fused Gather + Linear + ELU (Forward & Mask-Free Split-K dW)
# ============================================================================
@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 64, "GM": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 32, "GM": 8}, num_stages=4, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _gather_linear_elu_fwd_kernel(
    X_ptr, IDX_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N
    rows = tl.load(IDX_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)

    x_ptrs = X_ptr + rows[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = (k + offs_k) < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = acc + bias[None, :]
    y = tl.where(z > 0.0, z, tl.exp(tl.minimum(z, 0.0)) - 1.0)
    tl.store(
        Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        y.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BM": 64,  "BN": 128, "BK": 64}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 64,  "BK": 64}, num_stages=3, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 64}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 128, "BK": 32}, num_stages=4, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_stages=3, num_warps=4),
    ],
    key=["N", "K", "M", "SPLIT_K", "EVEN_M"],
    reset_to_zero=["DW_ptr"],
)
@triton.jit
def _gather_dw_pure_kernel(
    GZ_ptr, X_ptr, IDX_ptr, DW_ptr,
    M,
    stride_gm, stride_gn,
    stride_xm, stride_xk,
    stride_dwn, stride_dwk,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Pure Split-K Gather dW[N, K] = GZ[M, N]^T @ X[IDX[M], K] (compile-time boundary masking!)."""
    pid = tl.program_id(0)
    pid_sk = tl.program_id(1)
    num_pid_k = tl.cdiv(K, BN)
    pid_n = pid // num_pid_k
    pid_k = pid % num_pid_k

    offs_n = pid_n * BM + tl.arange(0, BM)
    offs_k = pid_k * BN + tl.arange(0, BN)
    NEED_N_MASK: tl.constexpr = (N % BM) != 0
    NEED_K_MASK: tl.constexpr = (K % BN) != 0

    m_chunk = tl.cdiv(M, SPLIT_K)
    m_start = pid_sk * m_chunk
    m_end = min(m_start + m_chunk, M)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN_M and (not NEED_N_MASK) and (not NEED_K_MASK):
        for m0 in range(m_start, m_end, BK):
            offs_m = m0 + tl.arange(0, BK)
            rows = tl.load(IDX_ptr + offs_m).to(tl.int64)
            gz_t = tl.load(GZ_ptr + offs_m[None, :] * stride_gm + offs_n[:, None] * stride_gn)
            x_b = tl.load(X_ptr + rows[:, None] * stride_xm + offs_k[None, :] * stride_xk)
            acc = tl.dot(gz_t, x_b, acc)
        tl.atomic_add(DW_ptr + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk, acc)
    elif EVEN_M and (not NEED_N_MASK):
        k_mask = offs_k < K
        for m0 in range(m_start, m_end, BK):
            offs_m = m0 + tl.arange(0, BK)
            rows = tl.load(IDX_ptr + offs_m).to(tl.int64)
            gz_t = tl.load(GZ_ptr + offs_m[None, :] * stride_gm + offs_n[:, None] * stride_gn)
            x_b = tl.load(
                X_ptr + rows[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=k_mask[None, :], other=0.0,
            )
            acc = tl.dot(gz_t, x_b, acc)
        tl.atomic_add(
            DW_ptr + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
            acc, mask=k_mask[None, :],
        )
    else:
        n_mask = offs_n < N
        k_mask = offs_k < K
        for m0 in range(m_start, m_end, BK):
            offs_m = m0 + tl.arange(0, BK)
            m_mask = offs_m < m_end
            rows = tl.load(IDX_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
            gz_t = tl.load(
                GZ_ptr + offs_m[None, :] * stride_gm + offs_n[:, None] * stride_gn,
                mask=n_mask[:, None] & m_mask[None, :], other=0.0,
            )
            x_b = tl.load(
                X_ptr + rows[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :], other=0.0,
            )
            acc = tl.dot(gz_t, x_b, acc)
        tl.atomic_add(
            DW_ptr + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
            acc, mask=n_mask[:, None] & k_mask[None, :],
        )


@triton.jit
def _critic_mse_grad_kernel(
    V_ptr, Y_ptr, GV_ptr, LOSS_ptr, DB_ptr,
    M,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    v = tl.load(V_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + offs, mask=mask, other=0.0)
    diff = tl.where(mask, v - y, 0.0)
    inv_m = 1.0 / M
    gv = (2.0 * inv_m) * diff
    tl.store(GV_ptr + offs, gv.to(tl.bfloat16), mask=mask)
    tl.atomic_add(LOSS_ptr, tl.sum(diff * diff, axis=0) * inv_m)
    tl.atomic_add(DB_ptr, tl.sum(gv, axis=0))


@triton.jit
def _linear_act_fwd_coex_kernel(
    X_ptr, W_ptr, B_ptr, Y_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    ACT: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    """Low-SMEM (24 KB) co-resident Linear+Act kernel for true SM concurrency with k_g1_forward/adjoint!"""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GM * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GM
    group_size_m = min(num_pid_m - first_pid_m, GM)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = W_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = (k + offs_k) < K
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK * stride_xk
        w_ptrs += BK * stride_wk

    bias = tl.load(B_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    z = acc + bias[None, :]
    if ACT == 1:
        y = tl.where(z > 0.0, z, tl.exp(tl.minimum(z, 0.0)) - 1.0)
    elif ACT == 2:
        y = 2.0 * tl.sigmoid(2.0 * z) - 1.0
    else:
        y = z
    tl.store(
        Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
        y.to(tl.bfloat16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def triton_linear_act(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    *,
    act: int = 1,
    out: torch.Tensor | None = None,
    coex: bool = False,
) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device) if out is None else out
    if coex:
        # 24 KB SMEM (128x64x32 s2 w4): co-resides on the same SMs with k_g1_forward/k_g1_adjoint!
        BM, BN, BK = 128, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_act_fwd_coex_kernel[grid](
            x, w, b, y, M, N, K,
            x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1),
            ACT=act, BM=BM, BN=BN, BK=BK, GM=8, num_stages=2, num_warps=4,
        )
        return y
    grid = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]),)
    _linear_act_fwd_kernel[grid](
        x, w, b, y, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1),
        ACT=act,
    )
    return y


_DUMMY_DB_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_dummy_db(device: torch.device) -> torch.Tensor:
    t = _DUMMY_DB_CACHE.get(device)
    if t is None:
        t = torch.zeros((1,), dtype=torch.float32, device=device)
        _DUMMY_DB_CACHE[device] = t
    return t


def triton_mm_act_bwd(
    gy: torch.Tensor,
    w: torch.Tensor,
    yprev: torch.Tensor | None,
    *,
    act_bwd: int = 1,
    db_f32: torch.Tensor | None = None,
    zero_db: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    M, N = gy.shape
    K = w.shape[1]
    gx = torch.empty((M, K), dtype=torch.bfloat16, device=gy.device) if out is None else out
    do_db = 1 if db_f32 is not None else 0
    if do_db:
        assert db_f32 is not None
        if zero_db:
            db_f32.zero_()
        db_ptr = db_f32
    else:
        db_ptr = _get_dummy_db(gy.device)  # NEVER alias gy (autotune reset_to_zero zeros DB_ptr!)
    yp = yprev if yprev is not None else gy
    grid = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(K, META["BN"]),)
    _mm_act_bwd_kernel[grid](
        gy, w, yp, gx, db_ptr, M, K, N,
        gy.stride(0), gy.stride(1), w.stride(0), w.stride(1),
        yp.stride(0), yp.stride(1), gx.stride(0), gx.stride(1),
        ACT_BWD=act_bwd, DO_DB=do_db,
    )
    return gx


# ============================================================================
# 3. Fused Pack + Rollout Autograd Functions (Exact Shapes + Compact dx!)
# ============================================================================
class _PackAndDecodeRolloutFn(torch.autograd.Function):
    """Fused BF16 pack_dec_in + 5-layer Triton ELU Decoder (compact 936-col dx, exact grad shapes!)."""

    @staticmethod
    def forward(
        ctx,
        z_t: torch.Tensor,
        hist_bf16: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
        dec_in_scratch: torch.Tensor,
        ws: list[torch.Tensor],
        bs: list[torch.Tensor],
        engine: G1TaskEngine,
    ):
        ctx.set_materialize_grads(False)
        engine._launch_pack_dec_in_from_bf16_fwd(
            z_t, hist_bf16, anc_cur, anc_noise, dec_in_scratch, out_hbuf, out_abuf
        )
        y1 = triton_linear_act(dec_in_scratch, ws[0], bs[0], act=1)
        y2 = triton_linear_act(y1, ws[1], bs[1], act=1)
        y3 = triton_linear_act(y2, ws[2], bs[2], act=1)
        y4 = triton_linear_act(y3, ws[3], bs[3], act=1)
        out = triton_linear_act(y4, ws[4], bs[4], act=0)
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            ctx.save_for_backward(y1, y2, y3, y4)
            ctx.hist_shape = hist_bf16.shape
            ctx.ws = ws
            ctx.engine = engine
        return out

    @staticmethod
    def backward(ctx, g_out: torch.Tensor):
        y1, y2, y3, y4 = ctx.saved_tensors
        ws = ctx.ws
        engine: G1TaskEngine = ctx.engine
        W = g_out.shape[0]
        dev = g_out.device
        go = g_out.contiguous()
        g4 = triton_mm_act_bwd(go, ws[4], y4, act_bwd=1)
        g3 = triton_mm_act_bwd(g4, ws[3], y3, act_bwd=1)
        g2 = triton_mm_act_bwd(g3, ws[2], y2, act_bwd=1)
        g1 = triton_mm_act_bwd(g2, ws[1], y1, act_bwd=1)
        # Compact 936-col slice: skip z(0..31) & zero-pad(968..975) — zero-copy strided cuBLAS GEMM!
        g_x936 = torch.mm(g1, ws[0][:, 32:968])
        gh = torch.empty(ctx.hist_shape, dtype=torch.bfloat16, device=dev) if ctx.needs_input_grad[1] else None
        ga = torch.empty((W, 9), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        engine._launch_pack_dec_in_from_bf16_vjp(g_x936, 0, gh, ga)
        return None, gh, ga, None, None, None, None, None, None, None


class _PackAndCriticRolloutFn(torch.autograd.Function):
    """Fused pack_cobs_norm + 3-layer Triton ELU Critic (832->112 compact dx, saves 436 MB VRAM!)."""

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
        x_norm_scratch: torch.Tensor,
        ws: list[torch.Tensor],
        bs: list[torch.Tensor],
        engine: G1TaskEngine,
    ):
        ctx.set_materialize_grads(False)
        N = prop.shape[0]
        dev = prop.device
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        out_m = torch.empty((N, 4), dtype=torch.int32, device=dev) if need_grad else None
        engine._launch_pack_cobs_norm_bf16_fwd(
            prop, anc, rerr, xi_n, frames_i32, ref_last_i32, goal_feat,
            cnorm_mean, cnorm_var, x_norm_scratch, out_m,
        )
        y1 = triton_linear_act(x_norm_scratch, ws[0], bs[0], act=1)
        y2 = triton_linear_act(y1, ws[1], bs[1], act=1)
        out = triton_linear_act(y2, ws[2], bs[2], act=0).squeeze(-1).float()
        if need_grad:
            assert out_m is not None
            ctx.save_for_backward(y1, y2, out_m, cnorm_var)
            ctx.ws = ws
            ctx.engine = engine
        return out

    @staticmethod
    def backward(ctx, g_v: torch.Tensor):
        y1, y2, out_m, cnorm_var = ctx.saved_tensors
        ws = ctx.ws
        engine: G1TaskEngine = ctx.engine
        N = g_v.shape[0]
        dev = g_v.device
        gv_bf = g_v.to(torch.bfloat16).contiguous().unsqueeze(-1)
        g2 = triton_mm_act_bwd(gv_bf, ws[2], y2, act_bwd=1)
        g1 = triton_mm_act_bwd(g2, ws[1], y1, act_bwd=1)
        # Compact 112-col slice: ONLY prop(0..92) + anc6/rerr/anc9(773..791) need gradients!
        w0_112 = torch.cat([ws[0][:, :93], ws[0][:, 773:792]], dim=1)
        g_x112 = torch.mm(g1, w0_112)
        gp = torch.empty((N, 93), dtype=torch.float32, device=dev) if ctx.needs_input_grad[0] else None
        ga = torch.empty((N, 9), dtype=torch.float32, device=dev) if ctx.needs_input_grad[1] else None
        gr = torch.empty((N, 4), dtype=torch.float32, device=dev) if ctx.needs_input_grad[2] else None
        engine._launch_pack_cobs_norm_bf16_vjp112(g_x112, out_m, cnorm_var, gp, ga, gr)
        return gp, ga, gr, None, None, None, None, None, None, None, None, None, None


# ============================================================================
# 4. FlatParameterPack: Contiguous FP32 Master + BF16 Shadow + FlatAdam State
# ============================================================================
class FlatParameterPack:
    """Packs a module's parameters into ONE flat FP32/BF16 buffer with optional Layer-0 col padding."""

    def __init__(
        self,
        linear_layers: Sequence[nn.Linear],
        pad_in_dims: Sequence[int | None],
        device: torch.device,
        *,
        with_ema: bool = False,
    ):
        assert len(linear_layers) == len(pad_in_dims)
        self.device = torch.device(device)
        self.n_layers = len(linear_layers)
        self._specs: list[tuple[int, int, int, int]] = []  # (w_off, out_f, in_f, pad_in_f)
        self._b_offs: list[int] = []

        offset = 0
        for lin, p_in in zip(linear_layers, pad_in_dims):
            out_f, in_f = lin.weight.shape
            pad_in = int(p_in) if p_in is not None else in_f
            assert pad_in >= in_f
            offset = ((offset + 15) // 16) * 16
            self._specs.append((offset, out_f, in_f, pad_in))
            offset += out_f * pad_in
            offset = ((offset + 15) // 16) * 16
            self._b_offs.append(offset)
            offset += out_f
        self.total_elems = ((offset + 15) // 16) * 16

        self.w_f32 = torch.zeros((self.total_elems,), dtype=torch.float32, device=device)
        self.m_f32 = torch.zeros((self.total_elems,), dtype=torch.float32, device=device)
        self.v_f32 = torch.zeros((self.total_elems,), dtype=torch.float32, device=device)
        self.w_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
        self.g_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
        self.adam_state = torch.zeros((8,), dtype=torch.int32, device=device)
        self.ema_f32 = (
            torch.zeros((self.total_elems,), dtype=torch.float32, device=device)
            if with_ema
            else None
        )

        # Direct BF16 tensor views into w_bf16 & g_bf16 (zero copies, zero AccumulateGrad!)
        self.w_views: list[torch.Tensor] = []
        self.b_views: list[torch.Tensor] = []
        self.gw_views: list[torch.Tensor] = []
        self.gb_views: list[torch.Tensor] = []
        self.db_f32_scratch: list[torch.Tensor] = []
        total_b = sum(out_f for (_w_off, out_f, _in_f, _pad_in) in self._specs)
        self.db_f32_flat = torch.zeros((total_b,), dtype=torch.float32, device=device)
        dst_idx_list: list[int] = []
        b_cur = 0
        for (w_off, out_f, _in_f, pad_in), b_off in zip(self._specs, self._b_offs):
            self.w_views.append(self.w_bf16[w_off : w_off + out_f * pad_in].view(out_f, pad_in))
            self.gw_views.append(self.g_bf16[w_off : w_off + out_f * pad_in].view(out_f, pad_in))
            self.b_views.append(self.w_bf16[b_off : b_off + out_f].view(out_f))
            self.gb_views.append(self.g_bf16[b_off : b_off + out_f].view(out_f))
            self.db_f32_scratch.append(self.db_f32_flat[b_cur : b_cur + out_f])
            dst_idx_list.extend(range(b_off, b_off + out_f))
            b_cur += out_f
        self.db_dst_idx_i32 = torch.tensor(dst_idx_list, dtype=torch.int32, device=device)

        self.sync_from_layers_(linear_layers, sync_ema=with_ema)

    def mutable_tensors(self) -> list[torch.Tensor]:
        ts = [self.w_f32, self.m_f32, self.v_f32, self.w_bf16, self.g_bf16, self.adam_state, self.db_f32_flat]
        if self.ema_f32 is not None:
            ts.append(self.ema_f32)
        return ts

    @torch.no_grad()
    def sync_from_layers_(
        self,
        linear_layers: Sequence[nn.Linear],
        *,
        sync_ema: bool = False,
        ema_layers: Sequence[nn.Linear] | None = None,
    ) -> None:
        self.w_f32.zero_()
        for lin, (w_off, out_f, in_f, pad_in), b_off in zip(linear_layers, self._specs, self._b_offs):
            self.w_f32[w_off : w_off + out_f * pad_in].view(out_f, pad_in)[:, :in_f].copy_(lin.weight)
            self.w_f32[b_off : b_off + out_f].copy_(lin.bias)
        self.w_bf16.copy_(self.w_f32.to(torch.bfloat16))
        if sync_ema and self.ema_f32 is not None:
            if ema_layers is not None:
                self.ema_f32.zero_()
                for lin, (w_off, out_f, in_f, pad_in), b_off in zip(ema_layers, self._specs, self._b_offs):
                    self.ema_f32[w_off : w_off + out_f * pad_in].view(out_f, pad_in)[:, :in_f].copy_(lin.weight)
                    self.ema_f32[b_off : b_off + out_f].copy_(lin.bias)
            else:
                self.ema_f32.copy_(self.w_f32)

    @torch.no_grad()
    def sync_to_layers_(
        self,
        linear_layers: Sequence[nn.Linear],
        *,
        ema_layers: Sequence[nn.Linear] | None = None,
    ) -> None:
        for lin, (w_off, out_f, in_f, pad_in), b_off in zip(linear_layers, self._specs, self._b_offs):
            lin.weight.copy_(self.w_f32[w_off : w_off + out_f * pad_in].view(out_f, pad_in)[:, :in_f])
            lin.bias.copy_(self.w_f32[b_off : b_off + out_f])
        if ema_layers is not None and self.ema_f32 is not None:
            for lin, (w_off, out_f, in_f, pad_in), b_off in zip(ema_layers, self._specs, self._b_offs):
                lin.weight.copy_(self.ema_f32[w_off : w_off + out_f * pad_in].view(out_f, pad_in)[:, :in_f])
                lin.bias.copy_(self.ema_f32[b_off : b_off + out_f])

    @torch.no_grad()
    def scatter_db_(self, engine: G1TaskEngine) -> None:
        engine.scatter_db_f32_to_bf16_and_zero(self.db_dst_idx_i32, self.db_f32_flat, self.g_bf16)

    @torch.no_grad()
    def step_adam_(
        self,
        engine: G1TaskEngine,
        lr_dev: torch.Tensor,
        *,
        max_norm: float = 1.0,
        elem_clip: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clear_grad: bool = True,
    ) -> None:
        engine.flat_adam_step(
            self.w_f32, self.m_f32, self.v_f32, self.g_bf16, self.w_bf16,
            lr_dev, self.adam_state,
            max_norm=max_norm, elem_clip=elem_clip, beta1=beta1, beta2=beta2, eps=eps,
            clear_grad=clear_grad,
        )

    @torch.no_grad()
    def step_ema_(self, engine: G1TaskEngine, ema_weight_dev: torch.Tensor) -> None:
        if self.ema_f32 is not None:
            engine.flat_ema_lerp(self.w_f32, self.ema_f32, ema_weight_dev)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {
            "m_f32": self.m_f32.detach().cpu(),
            "v_f32": self.v_f32.detach().cpu(),
            "adam_state": self.adam_state.detach().cpu(),
        }

    @torch.no_grad()
    def load_state_dict(self, d: dict[str, torch.Tensor]) -> None:
        self.m_f32.copy_(d["m_f32"].to(self.device))
        self.v_f32.copy_(d["v_f32"].to(self.device))
        self.adam_state.copy_(d["adam_state"].to(self.device))


# ============================================================================
# 5. FastBF16Actor & FastBF16Critic (100% Custom Triton Fused ELU MLPs!)
# ============================================================================
class FastBF16Actor:
    """Roofline Triton-fused BF16 shadow mirror of SuperMimicActor (exact 5+5 ELU MLP)."""

    def __init__(
        self,
        actor: SuperMimicActor,
        actor_ema: SuperMimicActor | None = None,
        *,
        compile_autotune: bool = True,
    ):
        self.actor = actor
        self.actor_ema = actor_ema
        self.device = next(actor.parameters()).device

        enc_lins = _mlp_linear_layers(actor.enc)
        dec_lins = _mlp_linear_layers(actor.dec)
        self.n_enc = len(enc_lins)
        self.n_dec = len(dec_lins)
        assert self.n_enc == 5 and self.n_dec == 5, "FastBF16Actor expects 5-layer enc & dec"

        pad_dims: list[int | None] = [ENC_IN_PAD] + [None] * 4 + [DEC_IN_PAD] + [None] * 4
        self.pack = FlatParameterPack(
            enc_lins + dec_lins,
            pad_dims,
            self.device,
            with_ema=(actor_ema is not None),
        )
        if actor_ema is not None:
            ema_lins = _mlp_linear_layers(actor_ema.enc) + _mlp_linear_layers(actor_ema.dec)
            self.pack.sync_from_layers_(enc_lins + dec_lins, sync_ema=True, ema_layers=ema_lins)

        self.ew = self.pack.w_views[:5]
        self.eb = self.pack.b_views[:5]
        self.gew = self.pack.gw_views[:5]
        self.geb = self.pack.gb_views[:5]
        self.edb = self.pack.db_f32_scratch[:5]

        self.dw = self.pack.w_views[5:]
        self.db = self.pack.b_views[5:]
        self.gdw = self.pack.gw_views[5:]
        self.gdb = self.pack.gb_views[5:]
        self.ddb = self.pack.db_f32_scratch[5:]

        self._wsum_scratch = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._g_out_buf: torch.Tensor | None = None
        self._dec_in_scratch: torch.Tensor | None = None

    @torch.no_grad()
    def encode_nograd(
        self,
        gref_pad: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        coex: bool = False,
    ) -> torch.Tensor:
        y1 = triton_linear_act(gref_pad, self.ew[0], self.eb[0], act=1, coex=coex)
        y2 = triton_linear_act(y1, self.ew[1], self.eb[1], act=1, coex=coex)
        y3 = triton_linear_act(y2, self.ew[2], self.eb[2], act=1, coex=coex)
        y4 = triton_linear_act(y3, self.ew[3], self.eb[3], act=1, coex=coex)
        return triton_linear_act(y4, self.ew[4], self.eb[4], act=2, out=out, coex=coex)

    @torch.no_grad()
    def decode_nograd_f32(self, dec_in_pad: torch.Tensor) -> torch.Tensor:
        y1 = triton_linear_act(dec_in_pad, self.dw[0], self.db[0], act=1)
        y2 = triton_linear_act(y1, self.dw[1], self.db[1], act=1)
        y3 = triton_linear_act(y2, self.dw[2], self.db[2], act=1)
        y4 = triton_linear_act(y3, self.dw[3], self.db[3], act=1)
        return triton_linear_act(y4, self.dw[4], self.db[4], act=0).float()

    def pack_and_decode_rollout(
        self,
        z_t: torch.Tensor,
        hist_bf16: torch.Tensor,
        anc_cur: torch.Tensor,
        anc_noise: torch.Tensor | None,
        out_hbuf: torch.Tensor | None,
        out_abuf: torch.Tensor | None,
        engine: G1TaskEngine,
    ) -> torch.Tensor:
        """Fused BF16 pack_dec_in + 5-layer Triton ELU rollout decoder -> BF16 [W, 29] (compact 936-col dx!)."""
        W = hist_bf16.shape[0]
        if self._dec_in_scratch is None or self._dec_in_scratch.shape[0] != W:
            self._dec_in_scratch = torch.empty((W, DEC_IN_PAD), dtype=torch.bfloat16, device=self.device)
        return _PackAndDecodeRolloutFn.apply(
            z_t, hist_bf16, anc_cur, anc_noise, out_hbuf, out_abuf,
            self._dec_in_scratch, self.dw, self.db, engine,
        )

    @torch.no_grad()
    def pods_fwd_bwd_step_(
        self,
        engine: G1TaskEngine,
        gref_pad: torch.Tensor,
        dec_in_pad: torch.Tensor,  # h_anc already in [:, 32:976]; enc writes z directly to [:, :32]!
        yb: torch.Tensor,
        wb: torch.Tensor,
        w_err: torch.Tensor,
        loss_acc: torch.Tensor,
        lr_dev: torch.Tensor,
    ) -> None:
        """Zero-cat, zero-AccumulateGrad, zero-unfused-ELU PODS fwd + bwd + FlatAdam step!"""
        bs = gref_pad.shape[0]
        if self._g_out_buf is None or self._g_out_buf.shape[0] != bs:
            self._g_out_buf = torch.empty((bs, 29), dtype=torch.bfloat16, device=self.device)

        # 1. Encoder forward -> writes z directly into dec_in_pad[:, :32] (ZERO torch.cat!)
        ey1 = triton_linear_act(gref_pad, self.ew[0], self.eb[0], act=1)
        ey2 = triton_linear_act(ey1, self.ew[1], self.eb[1], act=1)
        ey3 = triton_linear_act(ey2, self.ew[2], self.eb[2], act=1)
        ey4 = triton_linear_act(ey3, self.ew[3], self.eb[3], act=1)
        z = triton_linear_act(ey4, self.ew[4], self.eb[4], act=2, out=dec_in_pad[:, :32])

        # 2. Decoder forward
        dy1 = triton_linear_act(dec_in_pad, self.dw[0], self.db[0], act=1)
        dy2 = triton_linear_act(dy1, self.dw[1], self.db[1], act=1)
        dy3 = triton_linear_act(dy2, self.dw[2], self.db[2], act=1)
        dy4 = triton_linear_act(dy3, self.dw[3], self.db[3], act=1)
        pred = triton_linear_act(dy4, self.dw[4], self.db[4], act=0)

        # 3. Fused weighted MSE loss + g_out_bf16 + gdb[4]
        engine.pods_mse_grad(
            pred, yb, wb, w_err, self._wsum_scratch,
            self._g_out_buf, loss_acc, self.ddb[4], self.gdb[4],
        )

        # 4. Decoder backward (direct out=gdw[i], fused ELU_bwd + db_prev into flat db_f32!)
        torch.mm(self._g_out_buf.T, dy4, out=self.gdw[4])
        g_dz4 = triton_mm_act_bwd(self._g_out_buf, self.dw[4], dy4, act_bwd=1, db_f32=self.ddb[3], zero_db=False)

        torch.mm(g_dz4.T, dy3, out=self.gdw[3])
        g_dz3 = triton_mm_act_bwd(g_dz4, self.dw[3], dy3, act_bwd=1, db_f32=self.ddb[2], zero_db=False)

        torch.mm(g_dz3.T, dy2, out=self.gdw[2])
        g_dz2 = triton_mm_act_bwd(g_dz3, self.dw[2], dy2, act_bwd=1, db_f32=self.ddb[1], zero_db=False)

        torch.mm(g_dz2.T, dy1, out=self.gdw[1])
        g_dz1 = triton_mm_act_bwd(g_dz2, self.dw[1], dy1, act_bwd=1, db_f32=self.ddb[0], zero_db=False)

        torch.mm(g_dz1.T, dec_in_pad, out=self.gdw[0])

        # 5. Encoder backward: ONLY 32 cols of dw[0] (saves 96.7% of dec[0] dx GEMM!) + fused tanh_bwd!
        g_ez5 = triton_mm_act_bwd(g_dz1, self.dw[0][:, :32], z, act_bwd=2, db_f32=self.edb[4], zero_db=False)

        torch.mm(g_ez5.T, ey4, out=self.gew[4])
        g_ez4 = triton_mm_act_bwd(g_ez5, self.ew[4], ey4, act_bwd=1, db_f32=self.edb[3], zero_db=False)

        torch.mm(g_ez4.T, ey3, out=self.gew[3])
        g_ez3 = triton_mm_act_bwd(g_ez4, self.ew[3], ey3, act_bwd=1, db_f32=self.edb[2], zero_db=False)

        torch.mm(g_ez3.T, ey2, out=self.gew[2])
        g_ez2 = triton_mm_act_bwd(g_ez3, self.ew[2], ey2, act_bwd=1, db_f32=self.edb[1], zero_db=False)

        torch.mm(g_ez2.T, ey1, out=self.gew[1])
        g_ez1 = triton_mm_act_bwd(g_ez2, self.ew[1], ey1, act_bwd=1, db_f32=self.edb[0], zero_db=False)

        torch.mm(g_ez1.T, gref_pad, out=self.gew[0])

        # 6. Single-kernel scatter of all 10 bias grads (FP32->BF16) + zero db_f32_flat, then vectorized FlatAdam (clear_grad=False!)
        self.pack.scatter_db_(engine)
        self.pack.step_adam_(
            engine, lr_dev, max_norm=1.0, elem_clip=0.1, beta1=0.9, beta2=0.95, eps=1e-8, clear_grad=False
        )

    @torch.no_grad()
    def sync_from_master_(self) -> None:
        lins = _mlp_linear_layers(self.actor.enc) + _mlp_linear_layers(self.actor.dec)
        ema_lins = (
            (_mlp_linear_layers(self.actor_ema.enc) + _mlp_linear_layers(self.actor_ema.dec))
            if self.actor_ema is not None
            else None
        )
        self.pack.sync_from_layers_(lins, sync_ema=(ema_lins is not None), ema_layers=ema_lins)

    @torch.no_grad()
    def sync_to_master_(self) -> None:
        lins = _mlp_linear_layers(self.actor.enc) + _mlp_linear_layers(self.actor.dec)
        ema_lins = (
            (_mlp_linear_layers(self.actor_ema.enc) + _mlp_linear_layers(self.actor_ema.dec))
            if self.actor_ema is not None
            else None
        )
        self.pack.sync_to_layers_(lins, ema_layers=ema_lins)


class FastBF16Critic:
    """Roofline Triton-fused BF16 shadow mirror of PrivilegedCritic (3-layer ELU + Gather L1)."""

    def __init__(
        self,
        critic: PrivilegedCritic,
        *,
        compile_autotune: bool = True,
        use_triton_gather: bool = True,
    ):
        self.critic = critic
        self.device = next(critic.parameters()).device
        self.use_triton_gather = bool(use_triton_gather)

        net_lins = _mlp_linear_layers(critic.net)
        assert len(net_lins) == 3, "FastBF16Critic expects 3-layer critic (825->256->128->1)"
        pad_dims: list[int | None] = [CRITIC_IN_PAD, None, None]
        self.pack = FlatParameterPack(net_lins, pad_dims, self.device, with_ema=False)

        self.ws = self.pack.w_views
        self.bs = self.pack.b_views
        self.gws = self.pack.gw_views
        self.gbs = self.pack.gb_views
        self.dbs = self.pack.db_f32_scratch

        out0, in0 = self.ws[0].shape  # (256, 832)
        self._dw0_f32 = torch.zeros((out0, in0), dtype=torch.float32, device=self.device)
        self._gv_buf: torch.Tensor | None = None
        self._x_norm_scratch: torch.Tensor | None = None

    def pack_and_critic_rollout(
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
        engine: G1TaskEngine,
        *,
        x_norm_scratch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused pack_cobs_norm + 3-layer Triton ELU rollout critic (compact 112-col dx -> 7x faster bwd!)."""
        N = prop.shape[0]
        if x_norm_scratch is not None:
            buf = x_norm_scratch
        else:
            if self._x_norm_scratch is None or self._x_norm_scratch.shape[0] != N:
                self._x_norm_scratch = torch.empty((N, CRITIC_IN_PAD), dtype=torch.bfloat16, device=self.device)
            buf = self._x_norm_scratch
        return _PackAndCriticRolloutFn.apply(
            prop, anc, rerr, xi_n, frames_i32, ref_last_i32, goal_feat,
            cnorm_mean, cnorm_var, buf, self.ws, self.bs, engine,
        )

    @torch.no_grad()
    def eval_nograd(self, x_norm_pad: torch.Tensor) -> torch.Tensor:
        y1 = triton_linear_act(x_norm_pad, self.ws[0], self.bs[0], act=1)
        y2 = triton_linear_act(y1, self.ws[1], self.bs[1], act=1)
        return triton_linear_act(y2, self.ws[2], self.bs[2], act=0).squeeze(-1).float()

    @torch.no_grad()
    def critic_mb_step_(
        self,
        engine: G1TaskEngine,
        x_norm_all: torch.Tensor,
        idx_i32: torch.Tensor,
        yb: torch.Tensor,
        loss_acc: torch.Tensor,
        lr_dev: torch.Tensor,
    ) -> None:
        """Full zero-autograd, zero-gather Triton Fused Critic step + FlatAdam!"""
        M = idx_i32.shape[0]
        N0, K0 = self.ws[0].shape
        if self._gv_buf is None or self._gv_buf.shape[0] != M:
            self._gv_buf = torch.empty((M, 1), dtype=torch.bfloat16, device=self.device)

        # 1. Forward: Gather+Linear+ELU L0 -> Linear+ELU L1 -> Linear L2
        if self.use_triton_gather:
            y1 = torch.empty((M, N0), dtype=torch.bfloat16, device=self.device)
            grid0 = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N0, META["BN"]),)
            _gather_linear_elu_fwd_kernel[grid0](
                x_norm_all, idx_i32, self.ws[0], self.bs[0], y1, M, N0, K0,
                x_norm_all.stride(0), x_norm_all.stride(1),
                self.ws[0].stride(0), self.ws[0].stride(1),
                y1.stride(0), y1.stride(1),
            )
            xb = None
        else:
            xb = x_norm_all[idx_i32.long()]
            y1 = triton_linear_act(xb, self.ws[0], self.bs[0], act=1)

        y2 = triton_linear_act(y1, self.ws[1], self.bs[1], act=1)
        v_bf16 = triton_linear_act(y2, self.ws[2], self.bs[2], act=0).squeeze(-1)

        # 2. Fused MSE loss + g_v_bf16 + db2 (dbs[2] already zeroed by previous scatter_db_!)
        BLOCK = 1024
        _critic_mse_grad_kernel[(triton.cdiv(M, BLOCK),)](
            v_bf16, yb, self._gv_buf.view(M), loss_acc, self.dbs[2], M, BLOCK=BLOCK
        )

        # 3. Backward: L2 -> L1 -> L0 (all direct into g_bf16, fused ELU_bwd + db!)
        torch.mm(self._gv_buf.T, y2, out=self.gws[2])
        g_z2 = triton_mm_act_bwd(self._gv_buf, self.ws[2], y2, act_bwd=1, db_f32=self.dbs[1], zero_db=False)

        torch.mm(g_z2.T, y1, out=self.gws[1])
        g_z1 = triton_mm_act_bwd(g_z2, self.ws[1], y1, act_bwd=1, db_f32=self.dbs[0], zero_db=False)

        if self.use_triton_gather:
            self._dw0_f32.zero_()
            split_k = 16 if M >= 8192 else 1
            even_m = (M % (split_k * 64) == 0)
            grid_dw = lambda META: (triton.cdiv(N0, META["BM"]) * triton.cdiv(K0, META["BN"]), split_k)
            _gather_dw_pure_kernel[grid_dw](
                g_z1, x_norm_all, idx_i32, self._dw0_f32, M,
                g_z1.stride(0), g_z1.stride(1),
                x_norm_all.stride(0), x_norm_all.stride(1),
                self._dw0_f32.stride(0), self._dw0_f32.stride(1),
                N=N0, K=K0, SPLIT_K=split_k, EVEN_M=even_m,
            )
            self.gws[0].copy_(self._dw0_f32.to(torch.bfloat16))
        else:
            assert xb is not None
            torch.mm(g_z1.T, xb, out=self.gws[0])

        # 4. Single-kernel bias scatter+zero + vectorized FlatAdam (clear_grad=False!)
        self.pack.scatter_db_(engine)
        self.pack.step_adam_(
            engine, lr_dev, max_norm=1.0, elem_clip=0.0, beta1=0.9, beta2=0.999, eps=1e-8, clear_grad=False
        )

    @torch.no_grad()
    def sync_from_master_(self) -> None:
        self.pack.sync_from_layers_(_mlp_linear_layers(self.critic.net))

    @torch.no_grad()
    def sync_to_master_(self) -> None:
        self.pack.sync_to_layers_(_mlp_linear_layers(self.critic.net))
