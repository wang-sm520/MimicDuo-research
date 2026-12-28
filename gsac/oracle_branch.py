"""G1CUDA Oracle-WM Off-State Parallel Branching: Zero-Sync GPU State Pool, Pre-Failure Trail & Hybrid Manager.

With G1CUDA (0.3 ms/step exact differentiable physics accepting arbitrary `set_state(q, v)`), we do NOT
need a neural world model to get MimicNow-style off-state branching leverage: G1CUDA *is* an exact,
zero-hallucination differentiable Oracle World Model.

This module provides three 100% CUDA-Graph-safe, zero-host-sync GPU components (< 150 MB total VRAM):
  1. `OracleStatePool`: Dual-partition GPU ring buffer (`carried` + `hard` pre-failure/exam partitions)
     holding `(q36, v35, frame_idx, a_prev, obs_hist[fp16], is_hard, clip_id)` with O(1) prefix-sum
     compaction writes and exact `hard_frac` sampling (zero `nonzero`, zero host sync).
  2. `PreFailureTrail`: Per-env circular trail over persistent online lanes capturing exact real-physics
     pre-failure window states `[t_fail - lead_max .. t_fail - lead_min]` (with bit-exact multi-frame
     `obs_hist` reconstruction clamped to episode start) directly into `OracleStatePool` on termination.
  3. `OracleBranchManager`: Orchestrates BOTH:
     - Hybrid `W_online + W_branch` inside a single `W=4096` G1CUDA CUDA graph: lanes `[0..W_online-1]`
       run persistent continuous online episodes feeding `OracleStatePool`, while lanes `[W_online..W-1]`
       branch fresh every iteration directly from `OracleStatePool` without disrupting online rollouts.
     - Alternating full-width off-state Actor-only BPTT micro-steps (`sample_offstate_batch` / `start_idx=0`).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from g1cuda.sim import G1_NQ, G1_NU, G1_NV
from g1cuda.task_ops import BM_PROPRIO_DIM

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _next_pow2(n: int) -> int:
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _as_hw_view(seq: Sequence[torch.Tensor] | torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    """Return a [H, W, ...] view with ZERO copy when `seq` is already contiguous or uniform-strided slices."""
    if seq is None:
        return None
    if isinstance(seq, torch.Tensor):
        t = seq if seq.device == device else seq.to(device=device)
        if t.stride(-1) != 1:
            t = t.contiguous()
        return t
    n = len(seq)
    if n == 0:
        return None
    t0 = seq[0]
    if t0.device != device or t0.stride(-1) != 1:
        return torch.stack([x.to(device=device).contiguous() for x in seq], dim=0)
    if n == 1:
        return t0.unsqueeze(0)
    stor0 = t0.untyped_storage().data_ptr()
    ptr0 = t0.data_ptr()
    dt0 = t0.dtype
    sh0 = t0.shape
    st0 = t0.stride()
    esz = t0.element_size()
    step_bytes = seq[1].data_ptr() - ptr0
    if step_bytes > 0 and (step_bytes % esz) == 0:
        uniform = True
        for k in range(1, n):
            tk = seq[k]
            if (
                tk.device != device
                or tk.dtype != dt0
                or tk.shape != sh0
                or tk.stride() != st0
                or tk.untyped_storage().data_ptr() != stor0
                or (tk.data_ptr() - ptr0) != k * step_bytes
            ):
                uniform = False
                break
        if uniform:
            step_elems = step_bytes // esz
            return t0.as_strided((n,) + sh0, (step_elems,) + st0, storage_offset=t0.storage_offset())
    return torch.stack([x.to(device=device).contiguous() for x in seq], dim=0)


if _HAS_TRITON:

    @triton.jit
    def _pool_scatter_write_kernel(
        VALID_ptr,        # [B] uint8
        SLOT_ptr,         # [B] int64
        IN_Q_ptr,         # [B, 36] fp32
        IN_V_ptr,         # [B, 35] fp32
        IN_PA_ptr,        # [B, 29] fp32
        IN_F_ptr,         # [B] int32
        IN_CLIP_ptr,      # [B] int32
        IN_HARD_ptr,      # [B] uint8
        IN_HIST_ptr,      # [B, HIST_ELEMS] fp16/bf16/fp32 (unused when HAS_HIST == 0)
        OUT_Q_ptr,        # [C+1, 36] fp32
        OUT_V_ptr,        # [C+1, 35] fp32 or fp16
        OUT_PA_ptr,       # [C+1, 29] fp32 or fp16
        OUT_F_ptr,        # [C+1] int32
        OUT_CLIP_ptr,     # [C+1] int32
        OUT_HARD_ptr,     # [C+1] uint8
        OUT_HAS_HIST_ptr, # [C+1] uint8
        OUT_HIST_ptr,     # [C+1, HIST_ELEMS] fp16
        HIST_ELEMS: tl.constexpr,
        HAS_HIST: tl.constexpr,
        HIST_BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        v = tl.load(VALID_ptr + b)
        if v == 0:
            return

        slot = tl.load(SLOT_ptr + b).to(tl.int64)
        b64 = b.to(tl.int64)

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        q_val = tl.load(IN_Q_ptr + b64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        tl.store(OUT_Q_ptr + slot * 36 + o64, q_val, mask=m36)

        m35 = o64 < 35
        v_val = tl.load(IN_V_ptr + b64 * 35 + o64, mask=m35, other=0.0).to(OUT_V_ptr.dtype.element_ty)
        tl.store(OUT_V_ptr + slot * 35 + o64, v_val, mask=m35)

        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        pa_val = tl.load(IN_PA_ptr + b64 * 29 + o32, mask=m29, other=0.0).to(OUT_PA_ptr.dtype.element_ty)
        tl.store(OUT_PA_ptr + slot * 29 + o32, pa_val, mask=m29)

        tl.store(OUT_F_ptr + slot, tl.load(IN_F_ptr + b64))
        tl.store(OUT_CLIP_ptr + slot, tl.load(IN_CLIP_ptr + b64))
        tl.store(OUT_HARD_ptr + slot, tl.load(IN_HARD_ptr + b64))
        tl.store(OUT_HAS_HIST_ptr + slot, tl.full((), HAS_HIST, tl.uint8))

        base_dst = slot * HIST_ELEMS
        base_src = b64 * HIST_ELEMS
        for off in tl.static_range(0, HIST_ELEMS, HIST_BLOCK):
            idx = off + tl.arange(0, HIST_BLOCK)
            m = idx < HIST_ELEMS
            if HAS_HIST:
                h_f32 = tl.load(IN_HIST_ptr + base_src + idx, mask=m, other=0.0).to(tl.float32)
                h_f32 = tl.minimum(tl.maximum(h_f32, -65000.0), 65000.0)
                h_val = h_f32.to(tl.float16)
            else:
                h_val = tl.zeros((HIST_BLOCK,), dtype=tl.float16)
            tl.store(OUT_HIST_ptr + base_dst + idx, h_val, mask=m)

    @triton.jit
    def _pool_gather_sample_kernel(
        SLOT_ptr,        # [N] int64
        IN_Q_ptr,        # [C+1, 36] fp32
        IN_V_ptr,        # [C+1, 35] fp32 or fp16
        IN_PA_ptr,       # [C+1, 29] fp32 or fp16
        IN_F_ptr,        # [C+1] int32
        IN_CLIP_ptr,     # [C+1] int32
        IN_HARD_ptr,     # [C+1] uint8
        IN_HAS_HIST_ptr, # [C+1] uint8
        IN_HIST_ptr,     # [C+1, HIST_ELEMS] fp16
        OUT_Q_ptr,       # [N, 36] fp32
        OUT_V_ptr,       # [N, 35] fp32
        OUT_PA_ptr,      # [N, 29] fp32
        OUT_F_ptr,       # [N] int32
        OUT_CLIP_ptr,    # [N] int32
        OUT_HARD_ptr,    # [N] uint8
        OUT_HAS_HIST_ptr,# [N] uint8
        OUT_HIST_ptr,    # [N, HIST_ELEMS] fp16/bf16/fp32
        HIST_ELEMS: tl.constexpr,
        HIST_BLOCK: tl.constexpr,
    ):
        n = tl.program_id(0)
        n64 = n.to(tl.int64)
        slot = tl.load(SLOT_ptr + n64).to(tl.int64)

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        q_val = tl.load(IN_Q_ptr + slot * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        tl.store(OUT_Q_ptr + n64 * 36 + o64, q_val, mask=m36)

        m35 = o64 < 35
        v_val = tl.load(IN_V_ptr + slot * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        tl.store(OUT_V_ptr + n64 * 35 + o64, v_val, mask=m35)

        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        pa_val = tl.load(IN_PA_ptr + slot * 29 + o32, mask=m29, other=0.0).to(tl.float32)
        tl.store(OUT_PA_ptr + n64 * 29 + o32, pa_val, mask=m29)

        tl.store(OUT_F_ptr + n64, tl.load(IN_F_ptr + slot))
        tl.store(OUT_CLIP_ptr + n64, tl.load(IN_CLIP_ptr + slot))
        tl.store(OUT_HARD_ptr + n64, tl.load(IN_HARD_ptr + slot))
        tl.store(OUT_HAS_HIST_ptr + n64, tl.load(IN_HAS_HIST_ptr + slot))

        base_src = slot * HIST_ELEMS
        base_dst = n64 * HIST_ELEMS
        for off in tl.static_range(0, HIST_ELEMS, HIST_BLOCK):
            idx = off + tl.arange(0, HIST_BLOCK)
            m = idx < HIST_ELEMS
            h_val = tl.load(IN_HIST_ptr + base_src + idx, mask=m, other=0.0).to(OUT_HIST_ptr.dtype.element_ty)
            tl.store(OUT_HIST_ptr + base_dst + idx, h_val, mask=m)

    @triton.jit
    def _trail_write_step_kernel(
        VMASK_ptr,      # [W] uint8 (optional env valid mask; ignored when HAS_VMASK == 0)
        IN_Q_ptr,       # [W, 36] fp32
        IN_V_ptr,       # [W, 35] fp32
        IN_PA_ptr,      # [W, 29] fp32
        IN_F_ptr,       # [W] int32
        IN_CLIP_ptr,    # [W] int32 (ignored when HAS_CLIP == 0)
        IN_PROP_ptr,    # [W, ...] fp16/bf16/fp32 (ignored when HAS_PROP == 0)
        PROP_STRIDE0,   # int64 stride along W for IN_PROP_ptr
        PROP_OFFSET,    # int64 element offset within row (e.g. (H_OBS-1)*PROPRIO_DIM for 3D hist)
        WPOS_ptr,       # [W] int32 (updated in-place)
        ELEN_ptr,       # [W] int32 (updated in-place)
        T_Q_ptr,        # [W, TRAIL_LEN, 36] fp32
        T_V_ptr,        # [W, TRAIL_LEN, 35] fp32/fp16
        T_PA_ptr,       # [W, TRAIL_LEN, 29] fp32/fp16
        T_F_ptr,        # [W, TRAIL_LEN] int32
        T_CLIP_ptr,     # [W, TRAIL_LEN] int32
        T_PROP_ptr,     # [W, TRAIL_LEN, PROPRIO_DIM] fp16
        TRAIL_LEN: tl.constexpr,
        PROPRIO_DIM: tl.constexpr,
        HAS_VMASK: tl.constexpr,
        HAS_CLIP: tl.constexpr,
        HAS_PROP: tl.constexpr,
        PROP_BLOCK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        if HAS_VMASK:
            if tl.load(VMASK_ptr + w64) == 0:
                tl.store(ELEN_ptr + w64, tl.full((), 0, tl.int32))
                return

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        q_val = tl.load(IN_Q_ptr + w64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        m35 = o64 < 35
        v_val = tl.load(IN_V_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        pa_val = tl.load(IN_PA_ptr + w64 * 29 + o32, mask=m29, other=0.0).to(tl.float32)

        # In-register finite check (eliminates 6 separate PyTorch kernels per step!)
        q_bad = tl.sum((~((q_val == q_val) & (tl.abs(q_val) < 1.0e38))).to(tl.int32), axis=0)
        v_bad = tl.sum((~((v_val == v_val) & (tl.abs(v_val) < 1.0e38))).to(tl.int32), axis=0)
        pa_bad = tl.sum((~((pa_val == pa_val) & (tl.abs(pa_val) < 1.0e38))).to(tl.int32), axis=0)
        if (q_bad + v_bad + pa_bad) != 0:
            tl.store(ELEN_ptr + w64, tl.full((), 0, tl.int32))
            return

        wpos = tl.load(WPOS_ptr + w64)
        elen = tl.load(ELEN_ptr + w64)
        slot = (wpos & (TRAIL_LEN - 1)).to(tl.int64)
        row = w64 * TRAIL_LEN + slot

        tl.store(T_Q_ptr + row * 36 + o64, q_val, mask=m36)
        tl.store(T_V_ptr + row * 35 + o64, v_val.to(T_V_ptr.dtype.element_ty), mask=m35)
        tl.store(T_PA_ptr + row * 29 + o32, pa_val.to(T_PA_ptr.dtype.element_ty), mask=m29)
        tl.store(T_F_ptr + row, tl.load(IN_F_ptr + w64))
        if HAS_CLIP:
            tl.store(T_CLIP_ptr + row, tl.load(IN_CLIP_ptr + w64))
        else:
            tl.store(T_CLIP_ptr + row, tl.full((), -1, tl.int32))

        if HAS_PROP:
            p_dst = row * PROPRIO_DIM
            p_src = w64 * PROP_STRIDE0 + PROP_OFFSET
            for off in tl.static_range(0, PROPRIO_DIM, PROP_BLOCK):
                idx = off + tl.arange(0, PROP_BLOCK)
                m = idx < PROPRIO_DIM
                pv = tl.load(IN_PROP_ptr + p_src + idx, mask=m, other=0.0).to(tl.float32)
                pv = tl.minimum(tl.maximum(pv, -65000.0), 65000.0).to(tl.float16)
                tl.store(T_PROP_ptr + p_dst + idx, pv, mask=m)

        tl.store(WPOS_ptr + w64, wpos + 1)
        tl.store(ELEN_ptr + w64, tl.minimum(elen + 1, TRAIL_LEN))

    @triton.jit
    def _trail_capture_to_pool_kernel(
        VALID_FAIL_ptr,   # [W] uint8
        OFF_HARD_ptr,     # [W] int64 (inclusive cumsum of valid_fail)
        HARD_PTR_ptr,     # [1] int64 (pool.hard_ptr)
        WPOS_ptr,         # [W] int32
        ELEN_ptr,         # [W] int32
        T_Q_ptr,          # [W, TRAIL_LEN, 36] fp32
        T_V_ptr,          # [W, TRAIL_LEN, 35] fp32/fp16
        T_PA_ptr,         # [W, TRAIL_LEN, 29] fp32/fp16
        T_F_ptr,          # [W, TRAIL_LEN] int32
        T_CLIP_ptr,       # [W, TRAIL_LEN] int32
        T_PROP_ptr,       # [W, TRAIL_LEN, PROPRIO_DIM] fp16
        OUT_Q_ptr,        # [C+1, 36] fp32
        OUT_V_ptr,        # [C+1, 35] fp32/fp16
        OUT_PA_ptr,       # [C+1, 29] fp32/fp16
        OUT_F_ptr,        # [C+1] int32
        OUT_CLIP_ptr,     # [C+1] int32
        OUT_HARD_ptr,     # [C+1] uint8
        OUT_HAS_HIST_ptr, # [C+1] uint8
        OUT_HIST_ptr,     # [C+1, H_OBS * PROPRIO_DIM] fp16
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
        TRAIL_LEN: tl.constexpr,
        H_OBS: tl.constexpr,
        PROPRIO_DIM: tl.constexpr,
        SUB_LO: tl.constexpr,
        SUB_HI: tl.constexpr,
        MAX_SAFE_D: tl.constexpr,
        SALT: tl.constexpr,
        HAS_PROP: tl.constexpr,
        PROP_BLOCK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        vf = tl.load(VALID_FAIL_ptr + w64)
        if vf == 0:
            return

        off_h = tl.load(OFF_HARD_ptr + w64)
        hptr = tl.load(HARD_PTR_ptr)
        dst_slot = EASY_CAP + ((hptr + (off_h - 1)) % HARD_CAP)

        wpos = tl.load(WPOS_ptr + w64)
        elen = tl.load(ELEN_ptr + w64)

        # In-kernel lead sampling in [lo_d, hi_d] via canonical 32-bit bijective hash (zero torch.rand launch!)
        avail_hi = tl.maximum(tl.minimum(elen, MAX_SAFE_D), 1)
        hi_d = tl.maximum(tl.minimum(avail_hi, SUB_HI), 1)
        lo_d = tl.maximum(tl.minimum(hi_d, SUB_LO), 1)
        span = (hi_d - lo_d + 1).to(tl.int64)
        u = (w64 * 747796405 + wpos.to(tl.int64) * 2891336453 + SALT) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = ((u >> 16) ^ u) & 0xFFFFFFFF
        d = lo_d + (u % span).to(tl.int32)

        t_pick = wpos - d
        ep_start = wpos - elen
        t_slot = (t_pick & (TRAIL_LEN - 1)).to(tl.int64)
        row_src = w64 * TRAIL_LEN + t_slot

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        tl.store(OUT_Q_ptr + dst_slot * 36 + o64, tl.load(T_Q_ptr + row_src * 36 + o64, mask=m36, other=0.0).to(tl.float32), mask=m36)

        m35 = o64 < 35
        tl.store(
            OUT_V_ptr + dst_slot * 35 + o64,
            tl.load(T_V_ptr + row_src * 35 + o64, mask=m35, other=0.0).to(OUT_V_ptr.dtype.element_ty),
            mask=m35,
        )

        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        tl.store(
            OUT_PA_ptr + dst_slot * 29 + o32,
            tl.load(T_PA_ptr + row_src * 29 + o32, mask=m29, other=0.0).to(OUT_PA_ptr.dtype.element_ty),
            mask=m29,
        )

        tl.store(OUT_F_ptr + dst_slot, tl.load(T_F_ptr + row_src))
        tl.store(OUT_CLIP_ptr + dst_slot, tl.load(T_CLIP_ptr + row_src))
        tl.store(OUT_HARD_ptr + dst_slot, tl.full((), 1, tl.uint8))
        tl.store(OUT_HAS_HIST_ptr + dst_slot, tl.full((), HAS_PROP, tl.uint8))

        hist_base = dst_slot * (H_OBS * PROPRIO_DIM)
        for j in tl.static_range(0, H_OBS):
            lag = (H_OBS - 1) - j
            t_j = tl.maximum(t_pick - lag, ep_start)
            slot_j = (t_j & (TRAIL_LEN - 1)).to(tl.int64)
            prop_src = (w64 * TRAIL_LEN + slot_j) * PROPRIO_DIM
            prop_dst = hist_base + j * PROPRIO_DIM
            for off in tl.static_range(0, PROPRIO_DIM, PROP_BLOCK):
                idx = off + tl.arange(0, PROP_BLOCK)
                m = idx < PROPRIO_DIM
                if HAS_PROP:
                    pv = tl.load(T_PROP_ptr + prop_src + idx, mask=m, other=0.0)
                else:
                    pv = tl.zeros((PROP_BLOCK,), dtype=tl.float16)
                tl.store(OUT_HIST_ptr + prop_dst + idx, pv, mask=m)

    @triton.jit
    def _oracle_pool_commit_ptrs_kernel(
        EASY_DELTA_ptr,  # [1] int32 (reset to 0)
        HARD_DELTA_ptr,  # [1] int32 (reset to 0)
        RNG_STEP_ptr,    # [1] int32 (incremented by 1)
        EASY_PTR_ptr,    # [1] int64
        EASY_CNT_ptr,    # [1] int64
        EASY_TOT_ptr,    # [1] int64
        HARD_PTR_ptr,    # [1] int64
        HARD_CNT_ptr,    # [1] int64
        HARD_TOT_ptr,    # [1] int64
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
    ):
        dn_e = tl.load(EASY_DELTA_ptr).to(tl.int64)
        dn_h = tl.load(HARD_DELTA_ptr).to(tl.int64)
        if dn_e > 0:
            ep = tl.load(EASY_PTR_ptr)
            ec = tl.load(EASY_CNT_ptr)
            et = tl.load(EASY_TOT_ptr)
            tl.store(EASY_PTR_ptr, (ep + dn_e) % EASY_CAP)
            tl.store(EASY_CNT_ptr, tl.minimum(ec + dn_e, EASY_CAP))
            tl.store(EASY_TOT_ptr, et + dn_e)
            tl.store(EASY_DELTA_ptr, tl.full((), 0, tl.int32))
        if dn_h > 0:
            hp = tl.load(HARD_PTR_ptr)
            hc = tl.load(HARD_CNT_ptr)
            ht = tl.load(HARD_TOT_ptr)
            tl.store(HARD_PTR_ptr, (hp + dn_h) % HARD_CAP)
            tl.store(HARD_CNT_ptr, tl.minimum(hc + dn_h, HARD_CAP))
            tl.store(HARD_TOT_ptr, ht + dn_h)
            tl.store(HARD_DELTA_ptr, tl.full((), 0, tl.int32))
        rs = tl.load(RNG_STEP_ptr)
        tl.store(RNG_STEP_ptr, rs + 1)

    @triton.jit
    def _oracle_trail_rollout_fused_kernel(
        # Rollout [H, W, ...] inputs (read via stride_k, stride_w -> zero-copy on [:W_on] slices!)
        Q_ptr, Q_SK, Q_SW,
        V_ptr, V_SK, V_SW,
        PA_ptr, PA_SK, PA_SW,
        F_ptr, F_SK, F_SW,
        TERM_ptr, TERM_SK, TERM_SW,
        DONE_ptr, DONE_SK, DONE_SW,
        PROP_ptr, PROP_SK, PROP_SW, PROP_OFF,
        CLIP_ptr, CLIP_SK, CLIP_SW,
        BONES_CLIP_ptr,
        VMASK_ptr,
        # Trail state
        WPOS_ptr,
        ELEN_ptr,
        T_Q_ptr,
        T_V_ptr,
        T_PA_ptr,
        T_F_ptr,
        T_CLIP_ptr,
        T_PROP_ptr,
        # Pool hard partition outputs + atomic delta
        HARD_PTR_ptr,
        HARD_DELTA_ptr,
        HARD_OFF_ptr,
        OUT_Q_ptr,
        OUT_V_ptr,
        OUT_PA_ptr,
        OUT_F_ptr,
        OUT_CLIP_ptr,
        OUT_HARD_ptr,
        OUT_HAS_HIST_ptr,
        OUT_HIST_ptr,
        H_STEPS,
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
        TRAIL_LEN: tl.constexpr,
        H_OBS: tl.constexpr,
        PROPRIO_DIM: tl.constexpr,
        LEAD_MIN: tl.constexpr,
        LEAD_MAX: tl.constexpr,
        MIN_EP_LEN: tl.constexpr,
        SAMPLES_PER_FAIL: tl.constexpr,
        HAS_VMASK: tl.constexpr,
        HAS_CLIP_T: tl.constexpr,
        HAS_BONES_CLIP: tl.constexpr,
        HAS_PROP: tl.constexpr,
        USE_DET_OFF: tl.constexpr,
        PROP_BLOCK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        vmask_ok = 1
        if HAS_VMASK:
            vmask_ok = tl.load(VMASK_ptr + w64).to(tl.int32)
            if vmask_ok == 0:
                tl.store(ELEN_ptr + w64, tl.full((), 0, tl.int32))
                return

        wpos = tl.load(WPOS_ptr + w64)
        elen = tl.load(ELEN_ptr + w64)
        hptr_base = tl.load(HARD_PTR_ptr)
        det_h_off = tl.load(HARD_OFF_ptr + w64).to(tl.int64) if USE_DET_OFF else tl.full((), 0, tl.int64)

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        max_safe_d = TRAIL_LEN - (H_OBS - 1)
        span_tot = (LEAD_MAX - LEAD_MIN + 1) if (LEAD_MAX >= LEAD_MIN) else 1

        for k in range(0, H_STEPS):
            k64 = k.to(tl.int64)
            q_val = tl.load(Q_ptr + k64 * Q_SK + w64 * Q_SW + o64, mask=m36, other=0.0).to(tl.float32)
            v_val = tl.load(V_ptr + k64 * V_SK + w64 * V_SW + o64, mask=m35, other=0.0).to(tl.float32)
            pa_val = tl.load(PA_ptr + k64 * PA_SK + w64 * PA_SW + o32, mask=m29, other=0.0).to(tl.float32)

            q_bad = tl.sum(tl.where(m36, (~((q_val == q_val) & (tl.abs(q_val) < 1.0e38))).to(tl.int32), 0), axis=0)
            v_bad = tl.sum(tl.where(m35, (~((v_val == v_val) & (tl.abs(v_val) < 1.0e38))).to(tl.int32), 0), axis=0)
            pa_bad = tl.sum(tl.where(m29, (~((pa_val == pa_val) & (tl.abs(pa_val) < 1.0e38))).to(tl.int32), 0), axis=0)

            if (q_bad + v_bad + pa_bad) == 0:
                slot = (wpos & (TRAIL_LEN - 1)).to(tl.int64)
                row = w64 * TRAIL_LEN + slot
                f_k = tl.load(F_ptr + k64 * F_SK + w64 * F_SW)
                tl.store(T_Q_ptr + row * 36 + o64, q_val, mask=m36)
                tl.store(T_V_ptr + row * 35 + o64, v_val.to(T_V_ptr.dtype.element_ty), mask=m35)
                tl.store(T_PA_ptr + row * 29 + o32, pa_val.to(T_PA_ptr.dtype.element_ty), mask=m29)
                tl.store(T_F_ptr + row, f_k)
                if HAS_CLIP_T:
                    c_k = tl.load(CLIP_ptr + k64 * CLIP_SK + w64 * CLIP_SW)
                    tl.store(T_CLIP_ptr + row, c_k)
                elif HAS_BONES_CLIP:
                    c_k = tl.load(BONES_CLIP_ptr + f_k.to(tl.int64))
                    tl.store(T_CLIP_ptr + row, c_k)
                else:
                    tl.store(T_CLIP_ptr + row, tl.full((), -1, tl.int32))
                if HAS_PROP:
                    p_dst = row * PROPRIO_DIM
                    p_src = k64 * PROP_SK + w64 * PROP_SW + PROP_OFF
                    for off in tl.static_range(0, PROPRIO_DIM, PROP_BLOCK):
                        idx = off + tl.arange(0, PROP_BLOCK)
                        mp = idx < PROPRIO_DIM
                        pv = tl.load(PROP_ptr + p_src + idx, mask=mp, other=0.0).to(tl.float32)
                        pv = tl.minimum(tl.maximum(pv, -65000.0), 65000.0).to(tl.float16)
                        tl.store(T_PROP_ptr + p_dst + idx, pv, mask=mp)
                wpos = wpos + 1
                elen = tl.minimum(elen + 1, TRAIL_LEN)
            else:
                elen = tl.full((), 0, tl.int32)

            tk = tl.load(TERM_ptr + k64 * TERM_SK + w64 * TERM_SW) != 0
            if tk & (elen >= MIN_EP_LEN):
                # Ensure all warps in CTA see just-stored trail row before gathering history
                tl.debug_barrier()
                avail_hi = tl.maximum(tl.minimum(elen, max_safe_d), 1)
                ep_start = wpos - elen
                for s_i in tl.static_range(0, SAMPLES_PER_FAIL):
                    sub_lo = LEAD_MIN + (s_i * span_tot) // SAMPLES_PER_FAIL
                    sub_hi_raw = LEAD_MIN + ((s_i + 1) * span_tot) // SAMPLES_PER_FAIL - 1
                    sub_hi = sub_hi_raw if sub_hi_raw >= sub_lo else sub_lo
                    salt = ((s_i + 1) * 0x9E3779B1) & 0xFFFFFFFF

                    hi_d = tl.maximum(tl.minimum(avail_hi, sub_hi), 1)
                    lo_d = tl.maximum(tl.minimum(hi_d, sub_lo), 1)
                    span = (hi_d - lo_d + 1).to(tl.int64)
                    u = (w64 * 747796405 + wpos.to(tl.int64) * 2891336453 + salt) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = ((u >> 16) ^ u) & 0xFFFFFFFF
                    d = lo_d + (u % span).to(tl.int32)

                    if USE_DET_OFF:
                        ticket = det_h_off
                        det_h_off = det_h_off + 1
                    else:
                        ticket = tl.atomic_add(HARD_DELTA_ptr, 1).to(tl.int64)
                    dst_slot = EASY_CAP + ((hptr_base + ticket) % HARD_CAP)

                    t_pick = wpos - d
                    t_slot = (t_pick & (TRAIL_LEN - 1)).to(tl.int64)
                    row_src = w64 * TRAIL_LEN + t_slot

                    tl.store(
                        OUT_Q_ptr + dst_slot * 36 + o64,
                        tl.load(T_Q_ptr + row_src * 36 + o64, mask=m36, other=0.0).to(tl.float32),
                        mask=m36,
                    )
                    tl.store(
                        OUT_V_ptr + dst_slot * 35 + o64,
                        tl.load(T_V_ptr + row_src * 35 + o64, mask=m35, other=0.0).to(OUT_V_ptr.dtype.element_ty),
                        mask=m35,
                    )
                    tl.store(
                        OUT_PA_ptr + dst_slot * 29 + o32,
                        tl.load(T_PA_ptr + row_src * 29 + o32, mask=m29, other=0.0).to(OUT_PA_ptr.dtype.element_ty),
                        mask=m29,
                    )
                    tl.store(OUT_F_ptr + dst_slot, tl.load(T_F_ptr + row_src))
                    tl.store(OUT_CLIP_ptr + dst_slot, tl.load(T_CLIP_ptr + row_src))
                    tl.store(OUT_HARD_ptr + dst_slot, tl.full((), 1, tl.uint8))
                    tl.store(OUT_HAS_HIST_ptr + dst_slot, tl.full((), HAS_PROP, tl.uint8))

                    hist_base = dst_slot * (H_OBS * PROPRIO_DIM)
                    for j in tl.static_range(0, H_OBS):
                        lag = (H_OBS - 1) - j
                        t_j = tl.maximum(t_pick - lag, ep_start)
                        slot_j = (t_j & (TRAIL_LEN - 1)).to(tl.int64)
                        prop_src = (w64 * TRAIL_LEN + slot_j) * PROPRIO_DIM
                        prop_dst = hist_base + j * PROPRIO_DIM
                        for off in tl.static_range(0, PROPRIO_DIM, PROP_BLOCK):
                            idx = off + tl.arange(0, PROP_BLOCK)
                            mp = idx < PROPRIO_DIM
                            if HAS_PROP:
                                pv = tl.load(T_PROP_ptr + prop_src + idx, mask=mp, other=0.0)
                            else:
                                pv = tl.zeros((PROP_BLOCK,), dtype=tl.float16)
                            tl.store(OUT_HIST_ptr + prop_dst + idx, pv, mask=mp)

            dk = tl.load(DONE_ptr + k64 * DONE_SK + w64 * DONE_SW) != 0
            if dk:
                elen = tl.full((), 0, tl.int32)

        tl.store(WPOS_ptr + w64, wpos)
        tl.store(ELEN_ptr + w64, elen)

    @triton.jit
    def _oracle_carried_rollout_fused_kernel(
        # Pre-step tensors (for f_pre and strided capture at k_pick = H // 2)
        Q_PRE_ptr, QPRE_SK, QPRE_SW,
        V_PRE_ptr, VPRE_SK, VPRE_SW,
        PA_PRE_ptr, PAPRE_SK, PAPRE_SW,
        F_PRE_ptr, FPRE_SK, FPRE_SW,
        H_PRE_ptr, HPRE_SK, HPRE_SW,
        # Post-step tensors (for bin-crossing capture)
        Q_POST_ptr, QPO_SK, QPO_SW,
        V_POST_ptr, VPO_SK, VPO_SW,
        PA_POST_ptr, PAPO_SK, PAPO_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        H_POST_ptr, HPO_SK, HPO_SW,
        # Masks & metadata
        TERM_ptr, TERM_SK, TERM_SW,
        DONE_ptr, DONE_SK, DONE_SW,
        EFS_ptr, EFS_SK, EFS_SW,
        CLIP_H_ptr, CLIPH_SK, CLIPH_SW,
        # BONES geometry tables (unused when HAS_BONES == 0)
        BONES_CLIP_ptr,
        BONES_STARTS_ptr,
        BONES_CBOFF_ptr,
        BONES_LAST_ptr,
        # Pool easy partition outputs + atomic delta + rng_step
        EASY_PTR_ptr,
        EASY_DELTA_ptr,
        EASY_OFF_ptr,
        RNG_STEP_ptr,
        OUT_Q_ptr,
        OUT_V_ptr,
        OUT_PA_ptr,
        OUT_F_ptr,
        OUT_CLIP_ptr,
        OUT_HARD_ptr,
        OUT_HAS_HIST_ptr,
        OUT_HIST_ptr,
        H_STEPS,
        CARRY_STRIDE_PROB,
        EASY_CAP: tl.constexpr,
        HIST_ELEMS: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        DO_BIN_CROSS: tl.constexpr,
        DO_STRIDED: tl.constexpr,
        HAS_BONES: tl.constexpr,
        HAS_EFS: tl.constexpr,
        HAS_CLIP_H: tl.constexpr,
        HAS_HIST_POST: tl.constexpr,
        HAS_HIST_PRE: tl.constexpr,
        USE_DET_OFF: tl.constexpr,
        HIST_BLOCK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        eptr_base = tl.load(EASY_PTR_ptr)
        det_e_off = tl.load(EASY_OFF_ptr + w64).to(tl.int64) if USE_DET_OFF else tl.full((), 0, tl.int64)

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        # Part A: Clean bin-crossing carried capture across all H steps
        if DO_BIN_CROSS:
            for k in range(0, H_STEPS):
                k64 = k.to(tl.int64)
                tk = tl.load(TERM_ptr + k64 * TERM_SK + w64 * TERM_SW) != 0
                dk = tl.load(DONE_ptr + k64 * DONE_SK + w64 * DONE_SW) != 0
                ok = (~tk) & (~dk)
                if HAS_EFS:
                    ok = ok & (tl.load(EFS_ptr + k64 * EFS_SK + w64 * EFS_SW) != 0)
                if ok:
                    f_pre = tl.load(F_PRE_ptr + k64 * FPRE_SK + w64 * FPRE_SW)
                    f_post = tl.load(F_POST_ptr + k64 * FPO_SK + w64 * FPO_SW)
                    c_end = tl.load(BONES_LAST_ptr + f_post.to(tl.int64))
                    if f_post < c_end:
                        c_pre = tl.load(BONES_CLIP_ptr + f_pre.to(tl.int64))
                        c_post = tl.load(BONES_CLIP_ptr + f_post.to(tl.int64))
                        b_pre = tl.load(BONES_CBOFF_ptr + c_pre.to(tl.int64)) + (f_pre - tl.load(BONES_STARTS_ptr + c_pre.to(tl.int64))) // BIN_SIZE_C
                        b_post = tl.load(BONES_CBOFF_ptr + c_post.to(tl.int64)) + (f_post - tl.load(BONES_STARTS_ptr + c_post.to(tl.int64))) // BIN_SIZE_C
                        if b_post != b_pre:
                            qv = tl.load(Q_POST_ptr + k64 * QPO_SK + w64 * QPO_SW + o64, mask=m36, other=0.0).to(tl.float32)
                            vv = tl.load(V_POST_ptr + k64 * VPO_SK + w64 * VPO_SW + o64, mask=m35, other=0.0).to(tl.float32)
                            pv = tl.load(PA_POST_ptr + k64 * PAPO_SK + w64 * PAPO_SW + o32, mask=m29, other=0.0).to(tl.float32)
                            qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
                            vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
                            pb = tl.sum(tl.where(m29, (~((pv == pv) & (tl.abs(pv) < 1.0e38))).to(tl.int32), 0), axis=0)
                            if (qb + vb + pb) == 0:
                                if USE_DET_OFF:
                                    ticket = det_e_off
                                    det_e_off = det_e_off + 1
                                else:
                                    ticket = tl.atomic_add(EASY_DELTA_ptr, 1).to(tl.int64)
                                dst = (eptr_base + ticket) % EASY_CAP
                                tl.store(OUT_Q_ptr + dst * 36 + o64, qv, mask=m36)
                                tl.store(OUT_V_ptr + dst * 35 + o64, vv.to(OUT_V_ptr.dtype.element_ty), mask=m35)
                                tl.store(OUT_PA_ptr + dst * 29 + o32, pv.to(OUT_PA_ptr.dtype.element_ty), mask=m29)
                                tl.store(OUT_F_ptr + dst, f_post)
                                tl.store(OUT_CLIP_ptr + dst, c_post)
                                tl.store(OUT_HARD_ptr + dst, tl.full((), 0, tl.uint8))
                                tl.store(OUT_HAS_HIST_ptr + dst, tl.full((), HAS_HIST_POST, tl.uint8))
                                base_dst = dst * HIST_ELEMS
                                base_src = k64 * HPO_SK + w64 * HPO_SW
                                for off in tl.static_range(0, HIST_ELEMS, HIST_BLOCK):
                                    idx = off + tl.arange(0, HIST_BLOCK)
                                    mh = idx < HIST_ELEMS
                                    if HAS_HIST_POST:
                                        hv = tl.load(H_POST_ptr + base_src + idx, mask=mh, other=0.0).to(tl.float32)
                                        hv = tl.minimum(tl.maximum(hv, -65000.0), 65000.0).to(tl.float16)
                                    else:
                                        hv = tl.zeros((HIST_BLOCK,), dtype=tl.float16)
                                    tl.store(OUT_HIST_ptr + base_dst + idx, hv, mask=mh)

    @triton.jit
    def _oracle_det_count_kernel(
        Q_PRE_ptr, QPRE_SK, QPRE_SW,
        V_PRE_ptr, VPRE_SK, VPRE_SW,
        PA_PRE_ptr, PAPRE_SK, PAPRE_SW,
        F_PRE_ptr, FPRE_SK, FPRE_SW,
        Q_POST_ptr, QPO_SK, QPO_SW,
        V_POST_ptr, VPO_SK, VPO_SW,
        PA_POST_ptr, PAPO_SK, PAPO_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        TERM_ptr, TERM_SK, TERM_SW,
        DONE_ptr, DONE_SK, DONE_SW,
        EFS_ptr, EFS_SK, EFS_SW,
        ELEN_ptr,
        BONES_CLIP_ptr,
        BONES_STARTS_ptr,
        BONES_CBOFF_ptr,
        BONES_LAST_ptr,
        RNG_STEP_ptr,
        OUT_HARD_CNT_ptr,
        OUT_EASY_CNT_ptr,
        H_STEPS,
        CARRY_STRIDE_PROB,
        TRAIL_LEN: tl.constexpr,
        MIN_EP_LEN: tl.constexpr,
        SAMPLES_PER_FAIL: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        DO_BIN_CROSS: tl.constexpr,
        DO_STRIDED: tl.constexpr,
        HAS_BONES: tl.constexpr,
        HAS_EFS: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        elen = tl.load(ELEN_ptr + w64)
        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        h_cnt = tl.full((), 0, tl.int32)
        e_cnt = tl.full((), 0, tl.int32)
        for k in range(0, H_STEPS):
            k64 = k.to(tl.int64)
            qv = tl.load(Q_PRE_ptr + k64 * QPRE_SK + w64 * QPRE_SW + o64, mask=m36, other=0.0).to(tl.float32)
            vv = tl.load(V_PRE_ptr + k64 * VPRE_SK + w64 * VPRE_SW + o64, mask=m35, other=0.0).to(tl.float32)
            pv = tl.load(PA_PRE_ptr + k64 * PAPRE_SK + w64 * PAPRE_SW + o32, mask=m29, other=0.0).to(tl.float32)
            qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
            vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
            pb = tl.sum(tl.where(m29, (~((pv == pv) & (tl.abs(pv) < 1.0e38))).to(tl.int32), 0), axis=0)
            if (qb + vb + pb) == 0:
                elen = tl.minimum(elen + 1, TRAIL_LEN)
            else:
                elen = tl.full((), 0, tl.int32)

            tk = tl.load(TERM_ptr + k64 * TERM_SK + w64 * TERM_SW) != 0
            dk = tl.load(DONE_ptr + k64 * DONE_SK + w64 * DONE_SW) != 0
            if tk & (elen >= MIN_EP_LEN):
                h_cnt = h_cnt + SAMPLES_PER_FAIL
            if dk:
                elen = tl.full((), 0, tl.int32)

            if DO_BIN_CROSS:
                ok_c = (~tk) & (~dk)
                if HAS_EFS:
                    ok_c = ok_c & (tl.load(EFS_ptr + k64 * EFS_SK + w64 * EFS_SW) != 0)
                if ok_c:
                    f_pre = tl.load(F_PRE_ptr + k64 * FPRE_SK + w64 * FPRE_SW)
                    f_post = tl.load(F_POST_ptr + k64 * FPO_SK + w64 * FPO_SW)
                    c_end = tl.load(BONES_LAST_ptr + f_post.to(tl.int64))
                    if f_post < c_end:
                        c_pre = tl.load(BONES_CLIP_ptr + f_pre.to(tl.int64))
                        c_post = tl.load(BONES_CLIP_ptr + f_post.to(tl.int64))
                        b_pre = tl.load(BONES_CBOFF_ptr + c_pre.to(tl.int64)) + (f_pre - tl.load(BONES_STARTS_ptr + c_pre.to(tl.int64))) // BIN_SIZE_C
                        b_post = tl.load(BONES_CBOFF_ptr + c_post.to(tl.int64)) + (f_post - tl.load(BONES_STARTS_ptr + c_post.to(tl.int64))) // BIN_SIZE_C
                        if b_post != b_pre:
                            qpo = tl.load(Q_POST_ptr + k64 * QPO_SK + w64 * QPO_SW + o64, mask=m36, other=0.0).to(tl.float32)
                            vpo = tl.load(V_POST_ptr + k64 * VPO_SK + w64 * VPO_SW + o64, mask=m35, other=0.0).to(tl.float32)
                            ppo = tl.load(PA_POST_ptr + k64 * PAPO_SK + w64 * PAPO_SW + o32, mask=m29, other=0.0).to(tl.float32)
                            qpb = tl.sum(tl.where(m36, (~((qpo == qpo) & (tl.abs(qpo) < 1.0e38))).to(tl.int32), 0), axis=0)
                            vpb = tl.sum(tl.where(m35, (~((vpo == vpo) & (tl.abs(vpo) < 1.0e38))).to(tl.int32), 0), axis=0)
                            ppb = tl.sum(tl.where(m29, (~((ppo == ppo) & (tl.abs(ppo) < 1.0e38))).to(tl.int32), 0), axis=0)
                            if (qpb + vpb + ppb) == 0:
                                e_cnt = e_cnt + 1

        if DO_STRIDED:
            kp64 = tl.full((), H_STEPS // 2, tl.int64)
            tk_s = tl.load(TERM_ptr + kp64 * TERM_SK + w64 * TERM_SW) != 0
            dk_s = tl.load(DONE_ptr + kp64 * DONE_SK + w64 * DONE_SW) != 0
            if (~tk_s) & (~dk_s):
                f_s = tl.load(F_PRE_ptr + kp64 * FPRE_SK + w64 * FPRE_SW)
                alive_s = True
                if HAS_BONES:
                    alive_s = f_s < tl.load(BONES_LAST_ptr + f_s.to(tl.int64))
                if alive_s:
                    rstep = tl.load(RNG_STEP_ptr).to(tl.int64)
                    u = (w64 * 747796405 + rstep * 2891336453 + 0xA511E9B3) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = ((u >> 16) ^ u) & 0xFFFFFFFF
                    u_f = (u & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                    if u_f < CARRY_STRIDE_PROB:
                        qv = tl.load(Q_PRE_ptr + kp64 * QPRE_SK + w64 * QPRE_SW + o64, mask=m36, other=0.0).to(tl.float32)
                        vv = tl.load(V_PRE_ptr + kp64 * VPRE_SK + w64 * VPRE_SW + o64, mask=m35, other=0.0).to(tl.float32)
                        pv = tl.load(PA_PRE_ptr + kp64 * PAPRE_SK + w64 * PAPRE_SW + o32, mask=m29, other=0.0).to(tl.float32)
                        qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        pb = tl.sum(tl.where(m29, (~((pv == pv) & (tl.abs(pv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        if (qb + vb + pb) == 0:
                            e_cnt = e_cnt + 1

        tl.store(OUT_HARD_CNT_ptr + w64, h_cnt)
        tl.store(OUT_EASY_CNT_ptr + w64, e_cnt)

    @triton.jit
    def _oracle_det_prefix_kernel(
        HARD_CNT_ptr,
        EASY_CNT_ptr,
        HARD_OFF_ptr,
        EASY_OFF_ptr,
        HARD_DELTA_ptr,
        EASY_DELTA_ptr,
        W_ON,
        BLOCK_W: tl.constexpr,
    ):
        rh = tl.full((), 0, tl.int32)
        re = tl.full((), 0, tl.int32)
        base = 0
        while base < W_ON:
            offs = base + tl.arange(0, BLOCK_W)
            m = offs < W_ON
            hc = tl.load(HARD_CNT_ptr + offs.to(tl.int64), mask=m, other=0)
            ec = tl.load(EASY_CNT_ptr + offs.to(tl.int64), mask=m, other=0)
            h_cs = tl.cumsum(hc, axis=0)
            e_cs = tl.cumsum(ec, axis=0)
            tl.store(HARD_OFF_ptr + offs.to(tl.int64), rh + h_cs - hc, mask=m)
            tl.store(EASY_OFF_ptr + offs.to(tl.int64), re + e_cs - ec, mask=m)
            rh = rh + tl.sum(hc, axis=0)
            re = re + tl.sum(ec, axis=0)
            base += BLOCK_W
        tl.store(HARD_DELTA_ptr, rh)
        tl.store(EASY_DELTA_ptr, re)

        # Part B: Strided mid-rollout carried capture at k_pick = H // 2
        if DO_STRIDED:
            kp64 = tl.full((), H_STEPS // 2, tl.int64)
            tk_s = tl.load(TERM_ptr + kp64 * TERM_SK + w64 * TERM_SW) != 0
            dk_s = tl.load(DONE_ptr + kp64 * DONE_SK + w64 * DONE_SW) != 0
            if (~tk_s) & (~dk_s):
                f_s = tl.load(F_PRE_ptr + kp64 * FPRE_SK + w64 * FPRE_SW)
                alive_s = True
                if HAS_BONES:
                    alive_s = f_s < tl.load(BONES_LAST_ptr + f_s.to(tl.int64))
                if alive_s:
                    rstep = tl.load(RNG_STEP_ptr).to(tl.int64)
                    u = (w64 * 747796405 + rstep * 2891336453 + 0xA511E9B3) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = ((u >> 16) ^ u) & 0xFFFFFFFF
                    u_f = (u & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                    if u_f < CARRY_STRIDE_PROB:
                        qv = tl.load(Q_PRE_ptr + kp64 * QPRE_SK + w64 * QPRE_SW + o64, mask=m36, other=0.0).to(tl.float32)
                        vv = tl.load(V_PRE_ptr + kp64 * VPRE_SK + w64 * VPRE_SW + o64, mask=m35, other=0.0).to(tl.float32)
                        pv = tl.load(PA_PRE_ptr + kp64 * PAPRE_SK + w64 * PAPRE_SW + o32, mask=m29, other=0.0).to(tl.float32)
                        qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        pb = tl.sum(tl.where(m29, (~((pv == pv) & (tl.abs(pv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        if (qb + vb + pb) == 0:
                            if USE_DET_OFF:
                                ticket = det_e_off
                                det_e_off = det_e_off + 1
                            else:
                                ticket = tl.atomic_add(EASY_DELTA_ptr, 1).to(tl.int64)
                            dst = (eptr_base + ticket) % EASY_CAP
                            tl.store(OUT_Q_ptr + dst * 36 + o64, qv, mask=m36)
                            tl.store(OUT_V_ptr + dst * 35 + o64, vv.to(OUT_V_ptr.dtype.element_ty), mask=m35)
                            tl.store(OUT_PA_ptr + dst * 29 + o32, pv.to(OUT_PA_ptr.dtype.element_ty), mask=m29)
                            tl.store(OUT_F_ptr + dst, f_s)
                            if HAS_BONES:
                                tl.store(OUT_CLIP_ptr + dst, tl.load(BONES_CLIP_ptr + f_s.to(tl.int64)))
                            elif HAS_CLIP_H:
                                tl.store(OUT_CLIP_ptr + dst, tl.load(CLIP_H_ptr + kp64 * CLIPH_SK + w64 * CLIPH_SW))
                            else:
                                tl.store(OUT_CLIP_ptr + dst, tl.full((), -1, tl.int32))
                            tl.store(OUT_HARD_ptr + dst, tl.full((), 0, tl.uint8))
                            tl.store(OUT_HAS_HIST_ptr + dst, tl.full((), HAS_HIST_PRE, tl.uint8))
                            base_dst = dst * HIST_ELEMS
                            base_src = kp64 * HPRE_SK + w64 * HPRE_SW
                            for off in tl.static_range(0, HIST_ELEMS, HIST_BLOCK):
                                idx = off + tl.arange(0, HIST_BLOCK)
                                mh = idx < HIST_ELEMS
                                if HAS_HIST_PRE:
                                    hv = tl.load(H_PRE_ptr + base_src + idx, mask=mh, other=0.0).to(tl.float32)
                                    hv = tl.minimum(tl.maximum(hv, -65000.0), 65000.0).to(tl.float16)
                                else:
                                    hv = tl.zeros((HIST_BLOCK,), dtype=tl.float16)
                                tl.store(OUT_HIST_ptr + base_dst + idx, hv, mask=mh)

    @triton.jit
    def _oracle_det_count_kernel(
        Q_PRE_ptr, QPRE_SK, QPRE_SW,
        V_PRE_ptr, VPRE_SK, VPRE_SW,
        PA_PRE_ptr, PAPRE_SK, PAPRE_SW,
        F_PRE_ptr, FPRE_SK, FPRE_SW,
        Q_POST_ptr, QPO_SK, QPO_SW,
        V_POST_ptr, VPO_SK, VPO_SW,
        PA_POST_ptr, PAPO_SK, PAPO_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        TERM_ptr, TERM_SK, TERM_SW,
        DONE_ptr, DONE_SK, DONE_SW,
        EFS_ptr, EFS_SK, EFS_SW,
        ELEN_ptr,
        BONES_CLIP_ptr,
        BONES_STARTS_ptr,
        BONES_CBOFF_ptr,
        BONES_LAST_ptr,
        RNG_STEP_ptr,
        OUT_HARD_CNT_ptr,
        OUT_EASY_CNT_ptr,
        H_STEPS,
        CARRY_STRIDE_PROB,
        TRAIL_LEN: tl.constexpr,
        MIN_EP_LEN: tl.constexpr,
        SAMPLES_PER_FAIL: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        DO_BIN_CROSS: tl.constexpr,
        DO_STRIDED: tl.constexpr,
        HAS_BONES: tl.constexpr,
        HAS_EFS: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        elen = tl.load(ELEN_ptr + w64)
        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        h_cnt = tl.full((), 0, tl.int32)
        e_cnt = tl.full((), 0, tl.int32)
        for k in range(0, H_STEPS):
            k64 = k.to(tl.int64)
            qv = tl.load(Q_PRE_ptr + k64 * QPRE_SK + w64 * QPRE_SW + o64, mask=m36, other=0.0).to(tl.float32)
            vv = tl.load(V_PRE_ptr + k64 * VPRE_SK + w64 * VPRE_SW + o64, mask=m35, other=0.0).to(tl.float32)
            pv = tl.load(PA_PRE_ptr + k64 * PAPRE_SK + w64 * PAPRE_SW + o32, mask=m29, other=0.0).to(tl.float32)
            qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
            vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
            pb = tl.sum(tl.where(m29, (~((pv == pv) & (tl.abs(pv) < 1.0e38))).to(tl.int32), 0), axis=0)
            if (qb + vb + pb) == 0:
                elen = tl.minimum(elen + 1, TRAIL_LEN)
            else:
                elen = tl.full((), 0, tl.int32)

            tk = tl.load(TERM_ptr + k64 * TERM_SK + w64 * TERM_SW) != 0
            dk = tl.load(DONE_ptr + k64 * DONE_SK + w64 * DONE_SW) != 0
            if tk & (elen >= MIN_EP_LEN):
                h_cnt = h_cnt + SAMPLES_PER_FAIL
            if dk:
                elen = tl.full((), 0, tl.int32)

            if DO_BIN_CROSS:
                ok_c = (~tk) & (~dk)
                if HAS_EFS:
                    ok_c = ok_c & (tl.load(EFS_ptr + k64 * EFS_SK + w64 * EFS_SW) != 0)
                if ok_c:
                    f_pre = tl.load(F_PRE_ptr + k64 * FPRE_SK + w64 * FPRE_SW)
                    f_post = tl.load(F_POST_ptr + k64 * FPO_SK + w64 * FPO_SW)
                    c_end = tl.load(BONES_LAST_ptr + f_post.to(tl.int64))
                    if f_post < c_end:
                        c_pre = tl.load(BONES_CLIP_ptr + f_pre.to(tl.int64))
                        c_post = tl.load(BONES_CLIP_ptr + f_post.to(tl.int64))
                        b_pre = tl.load(BONES_CBOFF_ptr + c_pre.to(tl.int64)) + (f_pre - tl.load(BONES_STARTS_ptr + c_pre.to(tl.int64))) // BIN_SIZE_C
                        b_post = tl.load(BONES_CBOFF_ptr + c_post.to(tl.int64)) + (f_post - tl.load(BONES_STARTS_ptr + c_post.to(tl.int64))) // BIN_SIZE_C
                        if b_post != b_pre:
                            qpo = tl.load(Q_POST_ptr + k64 * QPO_SK + w64 * QPO_SW + o64, mask=m36, other=0.0).to(tl.float32)
                            vpo = tl.load(V_POST_ptr + k64 * VPO_SK + w64 * VPO_SW + o64, mask=m35, other=0.0).to(tl.float32)
                            ppo = tl.load(PA_POST_ptr + k64 * PAPO_SK + w64 * PAPO_SW + o32, mask=m29, other=0.0).to(tl.float32)
                            qpb = tl.sum(tl.where(m36, (~((qpo == qpo) & (tl.abs(qpo) < 1.0e38))).to(tl.int32), 0), axis=0)
                            vpb = tl.sum(tl.where(m35, (~((vpo == vpo) & (tl.abs(vpo) < 1.0e38))).to(tl.int32), 0), axis=0)
                            ppb = tl.sum(tl.where(m29, (~((ppo == ppo) & (tl.abs(ppo) < 1.0e38))).to(tl.int32), 0), axis=0)
                            if (qpb + vpb + ppb) == 0:
                                e_cnt = e_cnt + 1

        if DO_STRIDED:
            kp64 = tl.full((), H_STEPS // 2, tl.int64)
            tk_s = tl.load(TERM_ptr + kp64 * TERM_SK + w64 * TERM_SW) != 0
            dk_s = tl.load(DONE_ptr + kp64 * DONE_SK + w64 * DONE_SW) != 0
            if (~tk_s) & (~dk_s):
                f_s = tl.load(F_PRE_ptr + kp64 * FPRE_SK + w64 * FPRE_SW)
                alive_s = True
                if HAS_BONES:
                    alive_s = f_s < tl.load(BONES_LAST_ptr + f_s.to(tl.int64))
                if alive_s:
                    rstep = tl.load(RNG_STEP_ptr).to(tl.int64)
                    u = (w64 * 747796405 + rstep * 2891336453 + 0xA511E9B3) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                    u = ((u >> 16) ^ u) & 0xFFFFFFFF
                    u_f = (u & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                    if u_f < CARRY_STRIDE_PROB:
                        qv = tl.load(Q_PRE_ptr + kp64 * QPRE_SK + w64 * QPRE_SW + o64, mask=m36, other=0.0).to(tl.float32)
                        vv = tl.load(V_PRE_ptr + kp64 * VPRE_SK + w64 * VPRE_SW + o64, mask=m35, other=0.0).to(tl.float32)
                        pv = tl.load(PA_PRE_ptr + kp64 * PAPRE_SK + w64 * PAPRE_SW + o32, mask=m29, other=0.0).to(tl.float32)
                        qb = tl.sum(tl.where(m36, (~((qv == qv) & (tl.abs(qv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        vb = tl.sum(tl.where(m35, (~((vv == vv) & (tl.abs(vv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        pb = tl.sum(tl.where(m29, (~((pv == pv) & (tl.abs(pv) < 1.0e38))).to(tl.int32), 0), axis=0)
                        if (qb + vb + pb) == 0:
                            e_cnt = e_cnt + 1

        tl.store(OUT_HARD_CNT_ptr + w64, h_cnt)
        tl.store(OUT_EASY_CNT_ptr + w64, e_cnt)

    @triton.jit
    def _oracle_det_prefix_kernel(
        HARD_CNT_ptr,
        EASY_CNT_ptr,
        HARD_OFF_ptr,
        EASY_OFF_ptr,
        HARD_DELTA_ptr,
        EASY_DELTA_ptr,
        W_ON,
        BLOCK_W: tl.constexpr,
    ):
        rh = tl.full((), 0, tl.int32)
        re = tl.full((), 0, tl.int32)
        base = 0
        while base < W_ON:
            offs = base + tl.arange(0, BLOCK_W)
            m = offs < W_ON
            hc = tl.load(HARD_CNT_ptr + offs.to(tl.int64), mask=m, other=0)
            ec = tl.load(EASY_CNT_ptr + offs.to(tl.int64), mask=m, other=0)
            h_cs = tl.cumsum(hc, axis=0)
            e_cs = tl.cumsum(ec, axis=0)
            tl.store(HARD_OFF_ptr + offs.to(tl.int64), rh + h_cs - hc, mask=m)
            tl.store(EASY_OFF_ptr + offs.to(tl.int64), re + e_cs - ec, mask=m)
            rh = rh + tl.sum(hc, axis=0)
            re = re + tl.sum(ec, axis=0)
            base += BLOCK_W
        tl.store(HARD_DELTA_ptr, rh)
        tl.store(EASY_DELTA_ptr, re)

    @triton.jit
    def _restore_branch_hist_kernel(
        MASK_ptr,       # [N] uint8
        SRC_HIST_ptr,   # [N, HIST_ELEMS] fp16
        DST_HIST_ptr,   # [N, HIST_ELEMS] bf16/fp16/fp32
        DST_AOBS_ptr,   # [N, AOBS_STRIDE] bf16/fp16/fp32 (unused when HAS_AOBS == 0)
        AOBS_STRIDE,
        HIST_ELEMS: tl.constexpr,
        HAS_AOBS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        if tl.load(MASK_ptr + n) == 0:
            return
        src_base = n * HIST_ELEMS
        dst_h_base = n * HIST_ELEMS
        dst_a_base = n * AOBS_STRIDE
        for off in tl.static_range(0, HIST_ELEMS, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < HIST_ELEMS
            hv = tl.load(SRC_HIST_ptr + src_base + idx, mask=m, other=0.0)
            tl.store(DST_HIST_ptr + dst_h_base + idx, hv.to(DST_HIST_ptr.dtype.element_ty), mask=m)
            if HAS_AOBS:
                tl.store(DST_AOBS_ptr + dst_a_base + idx, hv.to(DST_AOBS_ptr.dtype.element_ty), mask=m)


class OracleStatePool:
    """100% CUDA-Graph-safe, zero-host-sync, dual-partition GPU ring buffer of real-physics states.

    Stores `capacity` states split into two contiguous ring partitions inside fixed-address GPU buffers:
      - `[0 .. easy_capacity - 1]`: diverse carried states from online rollouts & exams (`is_hard=False`).
      - `[easy_capacity .. capacity - 1]`: pre-failure window & exam-fall hard states (`is_hard=True`).

    Dual-partitioning guarantees:
      1. High-rate carried pushes NEVER evict rare high-value pre-failure / exam-fall states.
      2. `sample_branch_starts(n_branch, hard_frac)` achieves exact `hard_frac` mixing in O(1) GPU time
         with ZERO `torch.nonzero` and ZERO host synchronization (100% CUDA-Graph capturable).
      3. Compact VRAM: `capacity=65536, obs_hist=5, proprio_dim=93` with exact fp32 `(q36, v35, a_prev)`
         and fp16 `obs_hist` takes only ~88 MB VRAM (`< 150 MB` even with a 2048-env `PreFailureTrail`).
    """

    def __init__(
        self,
        capacity: int = 65536,
        *,
        obs_hist: int = 5,
        proprio_dim: int = BM_PROPRIO_DIM,
        hard_capacity_frac: float = 0.5,
        default_hard_frac: float = 0.5,
        vel_dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cuda",
        use_triton: bool = True,
    ):
        assert capacity >= 2, f"capacity must be >= 2, got {capacity}"
        assert 0.0 < hard_capacity_frac < 1.0, f"hard_capacity_frac must be in (0, 1), got {hard_capacity_frac}"
        assert obs_hist >= 1 and proprio_dim >= 1
        assert vel_dtype in (torch.float32, torch.float16), f"unsupported vel_dtype: {vel_dtype}"

        self.device = torch.device(device)
        dev = self.device
        self.capacity = int(capacity)
        self.hist_len = int(obs_hist)
        self.obs_hist_len = self.hist_len
        self.proprio_dim = int(proprio_dim)
        self.hist_elems = self.hist_len * self.proprio_dim
        self.vel_dtype = vel_dtype
        self.use_triton = bool(use_triton and _HAS_TRITON and dev.type == "cuda")

        hard_cap = max(1, min(self.capacity - 1, int(round(self.capacity * float(hard_capacity_frac)))))
        self.hard_capacity = int(hard_cap)
        self.easy_capacity = int(self.capacity - self.hard_capacity)

        # Allocate capacity + 1 rows (row `capacity` is spare absorption slot for non-Triton fallback)
        # and expose exact `[capacity, ...]` zero-copy views on public attributes.
        rows = self.capacity + 1
        self._q36_buf = torch.zeros((rows, G1_NQ), dtype=torch.float32, device=dev)
        self._v35_buf = torch.zeros((rows, G1_NV), dtype=vel_dtype, device=dev)
        self._frame_idx_buf = torch.zeros((rows,), dtype=torch.int32, device=dev)
        self._a_prev_buf = torch.zeros((rows, G1_NU), dtype=vel_dtype, device=dev)
        self._obs_hist_buf = torch.zeros((rows, self.hist_len, self.proprio_dim), dtype=torch.float16, device=dev)
        self._is_hard_buf = torch.zeros((rows,), dtype=torch.bool, device=dev)
        self._clip_id_buf = torch.full((rows,), -1, dtype=torch.int32, device=dev)
        self._has_obs_hist_buf = torch.zeros((rows,), dtype=torch.bool, device=dev)

        # Exact-capacity public views: q36 [C,36], v35 [C,35], frame_idx [C], a_prev [C,29],
        # obs_hist [C, hist, proprio_dim] fp16, is_hard [C] bool, clip_id [C] int32
        self.q36 = self._q36_buf[: self.capacity]
        self.v35 = self._v35_buf[: self.capacity]
        self.frame_idx = self._frame_idx_buf[: self.capacity]
        self.a_prev = self._a_prev_buf[: self.capacity]
        self.obs_hist = self._obs_hist_buf[: self.capacity]
        self.obs_hist_buf = self.obs_hist
        self.is_hard = self._is_hard_buf[: self.capacity]
        self.clip_id = self._clip_id_buf[: self.capacity]
        self.has_obs_hist = self._has_obs_hist_buf[: self.capacity]

        # Fixed-address GPU ring cursors & counters (100% CUDA-Graph-safe)
        self.easy_ptr = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.easy_count = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.hard_ptr = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.hard_count = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.total_pushed_easy = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.total_pushed_hard = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._easy_delta = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._hard_delta = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._rng_step = torch.zeros((1,), dtype=torch.int32, device=dev)

        self._hard_frac_val = float(min(max(default_hard_frac, 0.0), 1.0))
        self.default_hard_frac_t = torch.tensor([self._hard_frac_val], dtype=torch.float32, device=dev)
        self._spare_slot_t = torch.tensor([self.capacity], dtype=torch.int64, device=dev)
        self._dummy_hist = torch.empty((1,), dtype=torch.float16, device=dev)
        self._dummy_f32 = torch.empty((1,), dtype=torch.float32, device=dev)
        self._dummy_i32 = torch.empty((1,), dtype=torch.int32, device=dev)
        self._dummy_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)

    @property
    def obs_hist_tensor(self) -> torch.Tensor:
        """Alias to `[C, obs_hist, proprio_dim]` fp16 tensor."""
        return self.obs_hist_buf

    def memory_bytes(self) -> int:
        tensors = (
            self._q36_buf,
            self._v35_buf,
            self._frame_idx_buf,
            self._a_prev_buf,
            self._obs_hist_buf,
            self._is_hard_buf,
            self._clip_id_buf,
            self._has_obs_hist_buf,
            self.easy_ptr,
            self.easy_count,
            self.hard_ptr,
            self.hard_count,
            self.total_pushed_easy,
            self.total_pushed_hard,
            self.default_hard_frac_t,
            self._spare_slot_t,
        )
        return int(sum(t.numel() * t.element_size() for t in tensors))

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    @torch.no_grad()
    def set_hard_frac(self, hard_frac: float) -> None:
        """Update default sampling `hard_frac` in-place on GPU (live inside captured CUDA graphs!)."""
        val = float(min(max(hard_frac, 0.0), 1.0))
        self._hard_frac_val = val
        self.default_hard_frac_t.fill_(val)

    @torch.no_grad()
    def clear(self) -> None:
        """Reset pool cursors and fill counts in-place (zero host sync, CUDA-Graph-safe)."""
        self.easy_ptr.zero_()
        self.easy_count.zero_()
        self.hard_ptr.zero_()
        self.hard_count.zero_()
        self._easy_delta.zero_()
        self._hard_delta.zero_()

    @torch.no_grad()
    def commit_atomic_deltas(self) -> None:
        """Commit accumulated GPU atomic push deltas into ring pointers & reset deltas (1 launch)."""
        if self.use_triton:
            _oracle_pool_commit_ptrs_kernel[(1,)](
                self._easy_delta,
                self._hard_delta,
                self._rng_step,
                self.easy_ptr,
                self.easy_count,
                self.total_pushed_easy,
                self.hard_ptr,
                self.hard_count,
                self.total_pushed_hard,
                EASY_CAP=self.easy_capacity,
                HARD_CAP=self.hard_capacity,
                num_warps=1,
            )
        else:
            dn_e = self._easy_delta.to(torch.int64)
            dn_h = self._hard_delta.to(torch.int64)
            self.easy_ptr.add_(dn_e).remainder_(self.easy_capacity)
            self.easy_count.add_(dn_e).clamp_max_(self.easy_capacity)
            self.total_pushed_easy.add_(dn_e)
            self.hard_ptr.add_(dn_h).remainder_(self.hard_capacity)
            self.hard_count.add_(dn_h).clamp_max_(self.hard_capacity)
            self.total_pushed_hard.add_(dn_h)
            self._easy_delta.zero_()
            self._hard_delta.zero_()
            self._rng_step.add_(1)

    @torch.no_grad()
    def _push_chunk(
        self,
        q36: torch.Tensor,
        v35: torch.Tensor,
        frame_idx: torch.Tensor,
        a_prev: torch.Tensor,
        obs_hist: torch.Tensor | None,
        is_hard: torch.Tensor | bool,
        clip_id: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        check_finite: bool,
    ) -> None:
        B = int(q36.shape[0])
        if B == 0:
            return
        dev = self.device

        q_c = q36.to(device=dev, dtype=torch.float32).contiguous()
        v_c = v35.to(device=dev, dtype=torch.float32).contiguous()
        pa_c = a_prev.to(device=dev, dtype=torch.float32).contiguous()
        f_c = frame_idx.to(device=dev, dtype=torch.int32).contiguous()
        if clip_id is None:
            clip_c = torch.full((B,), -1, dtype=torch.int32, device=dev)
        else:
            clip_c = clip_id.to(device=dev, dtype=torch.int32).contiguous()

        if check_finite:
            fin = torch.isfinite(q_c).all(dim=-1) & torch.isfinite(v_c).all(dim=-1) & torch.isfinite(pa_c).all(dim=-1)
            valid = fin if valid_mask is None else (valid_mask.to(device=dev, dtype=torch.bool) & fin)
        else:
            valid = torch.ones((B,), dtype=torch.bool, device=dev) if valid_mask is None else valid_mask.to(device=dev, dtype=torch.bool)
        valid = valid.contiguous()

        if isinstance(is_hard, bool):
            hard_b = torch.full((B,), is_hard, dtype=torch.bool, device=dev)
            if is_hard:
                off_h = torch.cumsum(valid.to(torch.int64), dim=0)
                n_h = off_h[-1:]
                slot = torch.where(
                    valid,
                    self.easy_capacity + ((self.hard_ptr + (off_h - 1)) % self.hard_capacity),
                    self._spare_slot_t,
                )
                n_e = None
            else:
                off_e = torch.cumsum(valid.to(torch.int64), dim=0)
                n_e = off_e[-1:]
                slot = torch.where(
                    valid,
                    (self.easy_ptr + (off_e - 1)) % self.easy_capacity,
                    self._spare_slot_t,
                )
                n_h = None
        else:
            hard_b = is_hard.to(device=dev, dtype=torch.bool).contiguous()
            m_easy = valid & (~hard_b)
            m_hard = valid & hard_b
            off_e = torch.cumsum(m_easy.to(torch.int64), dim=0)
            off_h = torch.cumsum(m_hard.to(torch.int64), dim=0)
            n_e = off_e[-1:]
            n_h = off_h[-1:]
            idx_e = (self.easy_ptr + (off_e - 1)) % self.easy_capacity
            idx_h = self.easy_capacity + ((self.hard_ptr + (off_h - 1)) % self.hard_capacity)
            slot = torch.where(m_easy, idx_e, torch.where(m_hard, idx_h, self._spare_slot_t))

        has_hist = obs_hist is not None
        if self.use_triton:
            if has_hist:
                assert obs_hist is not None
                h_in = obs_hist.to(device=dev).contiguous().view(B, self.hist_elems)
            else:
                h_in = self._dummy_hist
            _pool_scatter_write_kernel[(B,)](
                valid.view(torch.uint8),
                slot.contiguous(),
                q_c,
                v_c,
                pa_c,
                f_c,
                clip_c,
                hard_b.view(torch.uint8),
                h_in,
                self._q36_buf,
                self._v35_buf,
                self._a_prev_buf,
                self._frame_idx_buf,
                self._clip_id_buf,
                self._is_hard_buf.view(torch.uint8),
                self._has_obs_hist_buf.view(torch.uint8),
                self._obs_hist_buf.view(self.capacity + 1, self.hist_elems),
                HIST_ELEMS=self.hist_elems,
                HAS_HIST=1 if has_hist else 0,
                HIST_BLOCK=128,
            )
        else:
            self._q36_buf.index_copy_(0, slot, q_c)
            self._v35_buf.index_copy_(0, slot, v_c.to(self.vel_dtype))
            self._a_prev_buf.index_copy_(0, slot, pa_c.to(self.vel_dtype))
            self._frame_idx_buf.index_copy_(0, slot, f_c)
            self._clip_id_buf.index_copy_(0, slot, clip_c)
            self._is_hard_buf.index_copy_(0, slot, hard_b)
            self._has_obs_hist_buf.index_copy_(0, slot, torch.full((B,), has_hist, dtype=torch.bool, device=dev))
            if has_hist:
                assert obs_hist is not None
                h_f16 = obs_hist.to(device=dev, dtype=torch.float32).clamp(-65000.0, 65000.0).to(torch.float16)
                self._obs_hist_buf.index_copy_(0, slot, h_f16)
            else:
                self._obs_hist_buf.index_copy_(
                    0, slot, torch.zeros((B, self.hist_len, self.proprio_dim), dtype=torch.float16, device=dev)
                )

        if n_e is not None:
            self.easy_ptr.add_(n_e).remainder_(self.easy_capacity)
            self.easy_count.add_(n_e).clamp_max_(self.easy_capacity)
            self.total_pushed_easy.add_(n_e)
        if n_h is not None:
            self.hard_ptr.add_(n_h).remainder_(self.hard_capacity)
            self.hard_count.add_(n_h).clamp_max_(self.hard_capacity)
            self.total_pushed_hard.add_(n_h)

    @torch.no_grad()
    def push_states(
        self,
        q36: torch.Tensor,
        v35: torch.Tensor,
        frame_idx: torch.Tensor,
        a_prev: torch.Tensor,
        obs_hist: torch.Tensor | None = None,
        *,
        is_hard: torch.Tensor | bool = False,
        clip_id: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        check_finite: bool = True,
    ) -> None:
        """Push a batch of real-physics states into the ring buffer (100% CUDA-Graph-safe, zero host sync!)."""
        B = int(q36.shape[0])
        if B == 0:
            return
        max_chunk = min(self.easy_capacity, self.hard_capacity)
        if B <= max_chunk:
            self._push_chunk(q36, v35, frame_idx, a_prev, obs_hist, is_hard, clip_id, valid_mask, check_finite)
            return
        for s in range(0, B, max_chunk):
            e = min(s + max_chunk, B)
            self._push_chunk(
                q36[s:e],
                v35[s:e],
                frame_idx[s:e],
                a_prev[s:e],
                obs_hist[s:e] if obs_hist is not None else None,
                is_hard[s:e] if isinstance(is_hard, torch.Tensor) else is_hard,
                clip_id[s:e] if clip_id is not None else None,
                valid_mask[s:e] if valid_mask is not None else None,
                check_finite,
            )

    @torch.no_grad()
    def sample_branch_starts(
        self,
        n_branch: int,
        hard_frac: float | torch.Tensor | None = None,
        *,
        out_q36: torch.Tensor | None = None,
        out_v35: torch.Tensor | None = None,
        out_frame_idx: torch.Tensor | None = None,
        out_a_prev: torch.Tensor | None = None,
        out_obs_hist: torch.Tensor | None = None,
        out_is_hard: torch.Tensor | None = None,
        out_clip_id: torch.Tensor | None = None,
        out_has_obs_hist: torch.Tensor | None = None,
        out_valid: torch.Tensor | None = None,
        obs_hist_dtype: torch.dtype = torch.float16,
    ) -> dict[str, torch.Tensor]:
        """Sample `n_branch` independent starting states mixing `hard_frac` hard + `(1 - hard_frac)` carried.

        100% CUDA-Graph-safe and zero-host-sync. When `hard_frac is None`, reads live `self.default_hard_frac_t`
        on GPU so annealing `set_hard_frac(...)` takes effect immediately inside a captured CUDA graph.
        """
        dev = self.device
        N = int(n_branch)
        assert N > 0, f"n_branch must be > 0, got {N}"

        q_out = out_q36 if out_q36 is not None else torch.empty((N, G1_NQ), dtype=torch.float32, device=dev)
        v_out = out_v35 if out_v35 is not None else torch.empty((N, G1_NV), dtype=torch.float32, device=dev)
        f_out = out_frame_idx if out_frame_idx is not None else torch.empty((N,), dtype=torch.int32, device=dev)
        pa_out = out_a_prev if out_a_prev is not None else torch.empty((N, G1_NU), dtype=torch.float32, device=dev)
        h_out = (
            out_obs_hist
            if out_obs_hist is not None
            else torch.empty((N, self.hist_len, self.proprio_dim), dtype=obs_hist_dtype, device=dev)
        )
        hard_out = out_is_hard if out_is_hard is not None else torch.empty((N,), dtype=torch.bool, device=dev)
        clip_out = out_clip_id if out_clip_id is not None else torch.empty((N,), dtype=torch.int32, device=dev)
        has_h_out = out_has_obs_hist if out_has_obs_hist is not None else torch.empty((N,), dtype=torch.bool, device=dev)
        val_out = out_valid if out_valid is not None else torch.empty((N,), dtype=torch.bool, device=dev)

        has_easy = self.easy_count[0] > 0
        has_hard = self.hard_count[0] > 0
        pool_ready = has_easy | has_hard

        if hard_frac is None:
            hf = self.default_hard_frac_t[0]
        elif isinstance(hard_frac, torch.Tensor):
            hf = hard_frac.to(device=dev, dtype=torch.float32).reshape(())
        else:
            hf = float(min(max(hard_frac, 0.0), 1.0))

        u_part = torch.rand((N,), dtype=torch.float32, device=dev)
        want_hard = u_part < hf
        # Gracefully fall back if only one partition is populated yet
        use_hard = (want_hard & has_hard) | ((~has_easy) & has_hard)

        ec_clamped = self.easy_count[0].clamp_min(1)
        hc_clamped = self.hard_count[0].clamp_min(1)
        idx_e = torch.minimum(
            torch.floor(torch.rand((N,), dtype=torch.float64, device=dev) * ec_clamped.to(torch.float64)).to(torch.int64),
            ec_clamped - 1,
        )
        idx_h = self.easy_capacity + torch.minimum(
            torch.floor(torch.rand((N,), dtype=torch.float64, device=dev) * hc_clamped.to(torch.float64)).to(torch.int64),
            hc_clamped - 1,
        )
        slot = torch.where(use_hard, idx_h, idx_e).contiguous()

        if self.use_triton and q_out.is_contiguous() and v_out.is_contiguous() and pa_out.is_contiguous() and h_out.is_contiguous():
            _pool_gather_sample_kernel[(N,)](
                slot,
                self._q36_buf,
                self._v35_buf,
                self._a_prev_buf,
                self._frame_idx_buf,
                self._clip_id_buf,
                self._is_hard_buf.view(torch.uint8),
                self._has_obs_hist_buf.view(torch.uint8),
                self._obs_hist_buf.view(self.capacity + 1, self.hist_elems),
                q_out,
                v_out,
                pa_out,
                f_out,
                clip_out,
                hard_out.view(torch.uint8),
                has_h_out.view(torch.uint8),
                h_out.view(N, self.hist_elems),
                HIST_ELEMS=self.hist_elems,
                HIST_BLOCK=128,
            )
        else:
            q_out.copy_(self._q36_buf.index_select(0, slot))
            v_out.copy_(self._v35_buf.index_select(0, slot).to(torch.float32))
            pa_out.copy_(self._a_prev_buf.index_select(0, slot).to(torch.float32))
            f_out.copy_(self._frame_idx_buf.index_select(0, slot))
            clip_out.copy_(self._clip_id_buf.index_select(0, slot))
            hard_out.copy_(self._is_hard_buf.index_select(0, slot))
            has_h_out.copy_(self._has_obs_hist_buf.index_select(0, slot))
            h_out.copy_(self._obs_hist_buf.index_select(0, slot).to(h_out.dtype))

        val_out.copy_(pool_ready.expand(N))
        return {
            "q36": q_out,
            "v35": v_out,
            "frame_idx": f_out,
            "a_prev": pa_out,
            "obs_hist": h_out,
            "is_hard": hard_out,
            "clip_id": clip_out,
            "has_obs_hist": has_h_out,
            "valid": val_out,
        }

    @torch.no_grad()
    def stats(self) -> dict[str, int | float]:
        """Read pool fill/push statistics (call OUTSIDE CUDA graph)."""
        ec = int(self.easy_count.item())
        hc = int(self.hard_count.item())
        return {
            "easy_count": ec,
            "hard_count": hc,
            "total_count": ec + hc,
            "easy_capacity": self.easy_capacity,
            "hard_capacity": self.hard_capacity,
            "total_pushed_easy": int(self.total_pushed_easy.item()),
            "total_pushed_hard": int(self.total_pushed_hard.item()),
            "hard_frac": float(self.default_hard_frac_t.item()),
            "memory_mb": round(self.memory_mb(), 2),
        }


class PreFailureTrail:
    """Per-env rolling GPU trail that captures exact `[t_fail - lead_max .. t_fail - lead_min]` pre-failure states.

    Records pre-step `(q36, v35, a_prev, frame_idx, clip_id, proprio_fp16)` for `num_envs` persistent online
    lanes into a power-of-2 circular trail of length `trail_len` (default 32). Whenever an env terminates
    (`term_k == True`), reconstructs the EXACT `obs_hist`-frame proprio history clamped to episode start
    and pushes `samples_per_fail` pre-failure states directly into `OracleStatePool`'s `hard` partition in
    ONE fused Triton kernel (zero host sync, 100% CUDA-Graph-safe).
    """

    def __init__(
        self,
        num_envs: int,
        *,
        trail_len: int = 32,
        lead_min: int = 5,
        lead_max: int = 25,
        obs_hist: int = 5,
        proprio_dim: int = BM_PROPRIO_DIM,
        min_ep_len: int = 1,
        samples_per_fail: int = 1,
        vel_dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cuda",
        use_triton: bool = True,
    ):
        assert num_envs >= 1
        assert 1 <= lead_min <= lead_max
        assert obs_hist >= 1 and proprio_dim >= 1
        assert samples_per_fail >= 1

        req_len = max(int(trail_len), int(lead_max) + int(obs_hist))
        t_len = _next_pow2(req_len)
        self.num_envs = int(num_envs)
        self.trail_len = int(t_len)
        self.trail_mask = self.trail_len - 1
        self.lead_min = int(lead_min)
        self.lead_max = int(lead_max)
        self.obs_hist = int(obs_hist)
        self.proprio_dim = int(proprio_dim)
        self.min_ep_len = int(max(min_ep_len, 1))
        self.samples_per_fail = int(samples_per_fail)
        self.vel_dtype = vel_dtype
        self.device = torch.device(device)
        self.use_triton = bool(use_triton and _HAS_TRITON and self.device.type == "cuda")

        dev = self.device
        W, T = self.num_envs, self.trail_len
        self.q36 = torch.zeros((W, T, G1_NQ), dtype=torch.float32, device=dev)
        self.v35 = torch.zeros((W, T, G1_NV), dtype=vel_dtype, device=dev)
        self.a_prev = torch.zeros((W, T, G1_NU), dtype=vel_dtype, device=dev)
        self.frame_idx = torch.zeros((W, T), dtype=torch.int32, device=dev)
        self.clip_id = torch.full((W, T), -1, dtype=torch.int32, device=dev)
        self.proprio = torch.zeros((W, T, self.proprio_dim), dtype=torch.float16, device=dev)

        self.write_pos = torch.zeros((W,), dtype=torch.int32, device=dev)
        self.ep_len = torch.zeros((W,), dtype=torch.int32, device=dev)
        self._env_iota = torch.arange(W, dtype=torch.int64, device=dev)
        self._dummy_prop = torch.empty((1,), dtype=torch.float16, device=dev)
        self._dummy_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
        self._dummy_i32 = torch.empty((1,), dtype=torch.int32, device=dev)

    def memory_bytes(self) -> int:
        tensors = (
            self.q36,
            self.v35,
            self.a_prev,
            self.frame_idx,
            self.clip_id,
            self.proprio,
            self.write_pos,
            self.ep_len,
            self._env_iota,
        )
        return int(sum(t.numel() * t.element_size() for t in tensors))

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    @torch.no_grad()
    def reset(self, env_mask: torch.Tensor | None = None) -> None:
        """Reset episode length tracking (all envs or masked subset). CUDA-Graph-safe."""
        if env_mask is None:
            self.ep_len.zero_()
        else:
            self.ep_len.masked_fill_(env_mask.to(device=self.device, dtype=torch.bool), 0)

    @torch.no_grad()
    def _write_step_impl(
        self,
        q_in: torch.Tensor,
        v_in: torch.Tensor,
        pa_in: torch.Tensor,
        f_in: torch.Tensor,
        prop_or_hist_in: torch.Tensor | None,
        clip_id_in: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
    ) -> None:
        W = self.num_envs
        dev = self.device
        q_c = q_in if (q_in.device == dev and q_in.dtype == torch.float32 and q_in.is_contiguous()) else q_in.to(device=dev, dtype=torch.float32).contiguous()
        v_c = v_in if (v_in.device == dev and v_in.dtype == torch.float32 and v_in.is_contiguous()) else v_in.to(device=dev, dtype=torch.float32).contiguous()
        pa_c = pa_in if (pa_in.device == dev and pa_in.dtype == torch.float32 and pa_in.is_contiguous()) else pa_in.to(device=dev, dtype=torch.float32).contiguous()
        f_c = f_in if (f_in.device == dev and f_in.dtype == torch.int32 and f_in.is_contiguous()) else f_in.to(device=dev, dtype=torch.int32).contiguous()

        has_clip = clip_id_in is not None
        if has_clip:
            assert clip_id_in is not None
            clip_c = clip_id_in if (clip_id_in.device == dev and clip_id_in.dtype == torch.int32 and clip_id_in.is_contiguous()) else clip_id_in.to(device=dev, dtype=torch.int32).contiguous()
        else:
            clip_c = self._dummy_i32

        has_prop = prop_or_hist_in is not None
        if has_prop:
            assert prop_or_hist_in is not None
            p_raw = prop_or_hist_in if prop_or_hist_in.device == dev else prop_or_hist_in.to(device=dev)
            if p_raw.ndim == 3 and p_raw.stride(-1) == 1 and p_raw.stride(1) == self.proprio_dim:
                prop_ptr_t = p_raw
                prop_stride0 = int(p_raw.stride(0))
                prop_offset = int((p_raw.shape[1] - 1) * self.proprio_dim)
            elif p_raw.ndim == 2 and p_raw.stride(-1) == 1:
                prop_ptr_t = p_raw
                prop_stride0 = int(p_raw.stride(0))
                prop_offset = 0
            else:
                p_c = (p_raw[:, -1, :] if p_raw.ndim == 3 else p_raw).contiguous()
                prop_ptr_t = p_c
                prop_stride0 = int(p_c.stride(0))
                prop_offset = 0
        else:
            prop_ptr_t = self._dummy_prop
            prop_stride0 = 0
            prop_offset = 0

        has_vmask = valid_mask is not None
        if has_vmask:
            assert valid_mask is not None
            vm_c = valid_mask if (valid_mask.device == dev and valid_mask.dtype == torch.bool and valid_mask.is_contiguous()) else valid_mask.to(device=dev, dtype=torch.bool).contiguous()
            vm_ptr_t = vm_c.view(torch.uint8)
        else:
            vm_ptr_t = self._dummy_u8

        if self.use_triton:
            _trail_write_step_kernel[(W,)](
                vm_ptr_t,
                q_c,
                v_c,
                pa_c,
                f_c,
                clip_c,
                prop_ptr_t,
                prop_stride0,
                prop_offset,
                self.write_pos,
                self.ep_len,
                self.q36,
                self.v35,
                self.a_prev,
                self.frame_idx,
                self.clip_id,
                self.proprio,
                TRAIL_LEN=self.trail_len,
                PROPRIO_DIM=self.proprio_dim,
                HAS_VMASK=1 if has_vmask else 0,
                HAS_CLIP=1 if has_clip else 0,
                HAS_PROP=1 if has_prop else 0,
                PROP_BLOCK=128,
            )
        else:
            fin = (
                (q_c == q_c).all(dim=-1) & (q_c.abs() < 1.0e38).all(dim=-1)
                & (v_c == v_c).all(dim=-1) & (v_c.abs() < 1.0e38).all(dim=-1)
                & (pa_c == pa_c).all(dim=-1) & (pa_c.abs() < 1.0e38).all(dim=-1)
            )
            if has_vmask:
                assert valid_mask is not None
                fin = fin & valid_mask.to(device=dev, dtype=torch.bool)
            slot = (self.write_pos & self.trail_mask).long()
            e_idx = self._env_iota
            fin2 = fin.unsqueeze(-1)
            self.q36[e_idx, slot] = torch.where(fin2, q_c, self.q36[e_idx, slot])
            self.v35[e_idx, slot] = torch.where(fin2, v_c.to(self.vel_dtype), self.v35[e_idx, slot])
            self.a_prev[e_idx, slot] = torch.where(fin2, pa_c.to(self.vel_dtype), self.a_prev[e_idx, slot])
            self.frame_idx[e_idx, slot] = torch.where(fin, f_c, self.frame_idx[e_idx, slot])
            clip_vals = clip_c if has_clip else torch.full((W,), -1, dtype=torch.int32, device=dev)
            self.clip_id[e_idx, slot] = torch.where(fin, clip_vals, self.clip_id[e_idx, slot])
            if has_prop:
                assert prop_or_hist_in is not None
                p_slice = prop_or_hist_in[:, -1, :] if prop_or_hist_in.ndim == 3 else prop_or_hist_in
                p_f16 = p_slice.to(device=dev, dtype=torch.float32).clamp(-65000.0, 65000.0).to(torch.float16)
                self.proprio[e_idx, slot] = torch.where(fin2, p_f16, self.proprio[e_idx, slot])
            self.write_pos.add_(fin.to(torch.int32))
            next_elen = (self.ep_len + 1).clamp_max(self.trail_len)
            torch.where(fin, next_elen, torch.zeros_like(self.ep_len), out=self.ep_len)

    @torch.no_grad()
    def _capture_fail_impl(
        self,
        term_b: torch.Tensor,
        pool: OracleStatePool,
        *,
        has_prop: bool,
        valid_env_mask: torch.Tensor | None,
    ) -> None:
        W = self.num_envs
        dev = self.device
        valid_fail = term_b & (self.ep_len >= self.min_ep_len)
        if valid_env_mask is not None:
            valid_fail = valid_fail & valid_env_mask.to(device=dev, dtype=torch.bool)
        valid_fail = valid_fail.contiguous()

        off_h = torch.cumsum(valid_fail.to(torch.int64), dim=0)
        n_h = off_h[-1:]
        max_safe_d = self.trail_len - (self.obs_hist - 1)
        n_s = self.samples_per_fail
        span_total = max(self.lead_max - self.lead_min + 1, 1)

        for s_i in range(n_s):
            sub_lo = self.lead_min + (s_i * span_total) // n_s
            sub_hi = max(self.lead_min + ((s_i + 1) * span_total) // n_s - 1, sub_lo)
            salt = int((s_i + 1) * 0x9E3779B1) & 0xFFFFFFFF

            if self.use_triton and pool.use_triton:
                _trail_capture_to_pool_kernel[(W,)](
                    valid_fail.view(torch.uint8),
                    off_h,
                    pool.hard_ptr,
                    self.write_pos,
                    self.ep_len,
                    self.q36,
                    self.v35,
                    self.a_prev,
                    self.frame_idx,
                    self.clip_id,
                    self.proprio,
                    pool._q36_buf,
                    pool._v35_buf,
                    pool._a_prev_buf,
                    pool._frame_idx_buf,
                    pool._clip_id_buf,
                    pool._is_hard_buf.view(torch.uint8),
                    pool._has_obs_hist_buf.view(torch.uint8),
                    pool._obs_hist_buf.view(pool.capacity + 1, pool.hist_elems),
                    EASY_CAP=pool.easy_capacity,
                    HARD_CAP=pool.hard_capacity,
                    TRAIL_LEN=self.trail_len,
                    H_OBS=self.obs_hist,
                    PROPRIO_DIM=self.proprio_dim,
                    SUB_LO=sub_lo,
                    SUB_HI=sub_hi,
                    MAX_SAFE_D=max_safe_d,
                    SALT=salt,
                    HAS_PROP=1 if has_prop else 0,
                    PROP_BLOCK=128,
                )
            else:
                avail_hi = self.ep_len.clamp(1, max_safe_d)
                hi_d = avail_hi.clamp_max(sub_hi).clamp_min(1)
                lo_d = hi_d.clamp_max(sub_lo).clamp_min(1)
                span = (hi_d - lo_d + 1).to(torch.int64)
                u = (self._env_iota * 747796405 + self.write_pos.to(torch.int64) * 2891336453 + salt) & 0xFFFFFFFF
                u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
                u = ((u >> 16) ^ u) & 0xFFFFFFFF
                lead_d = lo_d + (u % span).to(torch.int32)

                dst_slot = torch.where(
                    valid_fail,
                    pool.easy_capacity + ((pool.hard_ptr + (off_h - 1)) % pool.hard_capacity),
                    pool._spare_slot_t,
                )
                t_pick = self.write_pos - lead_d
                ep_start = self.write_pos - self.ep_len
                t_slot = (t_pick & self.trail_mask).long()
                e_idx = self._env_iota
                pool._q36_buf.index_copy_(0, dst_slot, self.q36[e_idx, t_slot])
                pool._v35_buf.index_copy_(0, dst_slot, self.v35[e_idx, t_slot].to(pool.vel_dtype))
                pool._a_prev_buf.index_copy_(0, dst_slot, self.a_prev[e_idx, t_slot].to(pool.vel_dtype))
                pool._frame_idx_buf.index_copy_(0, dst_slot, self.frame_idx[e_idx, t_slot])
                pool._clip_id_buf.index_copy_(0, dst_slot, self.clip_id[e_idx, t_slot])
                pool._is_hard_buf.index_copy_(0, dst_slot, torch.ones((W,), dtype=torch.bool, device=dev))
                pool._has_obs_hist_buf.index_copy_(0, dst_slot, torch.full((W,), has_prop, dtype=torch.bool, device=dev))
                if has_prop:
                    hist_rec = torch.empty((W, self.obs_hist, self.proprio_dim), dtype=torch.float16, device=dev)
                    for j in range(self.obs_hist):
                        lag = (self.obs_hist - 1) - j
                        t_j = torch.maximum(t_pick - lag, ep_start)
                        slot_j = (t_j & self.trail_mask).long()
                        hist_rec[:, j, :] = self.proprio[e_idx, slot_j]
                    pool._obs_hist_buf.index_copy_(0, dst_slot, hist_rec)
                else:
                    pool._obs_hist_buf.index_copy_(
                        0, dst_slot, torch.zeros((W, self.obs_hist, self.proprio_dim), dtype=torch.float16, device=dev)
                    )

            pool.hard_ptr.add_(n_h).remainder_(pool.hard_capacity)
            pool.hard_count.add_(n_h).clamp_max_(pool.hard_capacity)
            pool.total_pushed_hard.add_(n_h)

    @torch.no_grad()
    def step_record_and_capture(
        self,
        q_pre: torch.Tensor,
        v_pre: torch.Tensor,
        a_prev_pre: torch.Tensor,
        frame_pre: torch.Tensor,
        term_k: torch.Tensor,
        done_k: torch.Tensor,
        pool: OracleStatePool,
        *,
        prop_or_hist_pre: torch.Tensor | None = None,
        clip_id_pre: torch.Tensor | None = None,
        valid_env_mask: torch.Tensor | None = None,
    ) -> None:
        """Record pre-step state `s_k`, capture pre-failure states on `term_k` into `pool`, and clear `ep_len` on `done_k`."""
        assert int(q_pre.shape[0]) == self.num_envs, f"expected {self.num_envs} envs, got {int(q_pre.shape[0])}"
        dev = self.device
        self._write_step_impl(q_pre, v_pre, a_prev_pre, frame_pre, prop_or_hist_pre, clip_id_pre, valid_env_mask)
        term_b = term_k if (term_k.device == dev and term_k.dtype == torch.bool) else term_k.to(device=dev, dtype=torch.bool)
        done_b = done_k if (done_k.device == dev and done_k.dtype == torch.bool) else done_k.to(device=dev, dtype=torch.bool)
        self._capture_fail_impl(term_b, pool, has_prop=(prop_or_hist_pre is not None), valid_env_mask=valid_env_mask)
        self.ep_len.masked_fill_(done_b, 0)

    @torch.no_grad()
    def step_capture_then_record_post(
        self,
        q_post: torch.Tensor,
        v_post: torch.Tensor,
        a_prev_post: torch.Tensor,
        frame_post: torch.Tensor,
        term_k: torch.Tensor,
        done_k: torch.Tensor,
        pool: OracleStatePool,
        *,
        prop_or_hist_post: torch.Tensor | None = None,
        clip_id_post: torch.Tensor | None = None,
        valid_env_mask: torch.Tensor | None = None,
    ) -> None:
        """Fallback step when only post-step states are available: captures on `term_k` from prior valid
        steps in the trail, resets `ep_len` on `done_k`, then records non-terminal post-step states."""
        assert int(q_post.shape[0]) == self.num_envs, f"expected {self.num_envs} envs, got {int(q_post.shape[0])}"
        dev = self.device
        term_b = term_k if (term_k.device == dev and term_k.dtype == torch.bool) else term_k.to(device=dev, dtype=torch.bool)
        done_b = done_k if (done_k.device == dev and done_k.dtype == torch.bool) else done_k.to(device=dev, dtype=torch.bool)
        self._capture_fail_impl(term_b, pool, has_prop=(prop_or_hist_post is not None), valid_env_mask=valid_env_mask)
        self.ep_len.masked_fill_(done_b, 0)
        alive = (~done_b) & (~term_b)
        if valid_env_mask is not None:
            alive = alive & valid_env_mask.to(device=dev, dtype=torch.bool)
        self._write_step_impl(q_post, v_post, a_prev_post, frame_post, prop_or_hist_post, clip_id_post, alive)

    @torch.no_grad()
    def observe_rollout(
        self,
        q_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        v_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        a_prev_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        frame_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        term_h: Sequence[torch.Tensor] | torch.Tensor,
        done_h: Sequence[torch.Tensor] | torch.Tensor,
        pool: OracleStatePool,
        *,
        prop_or_hist_pre_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        clip_id_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        valid_env_mask: torch.Tensor | None = None,
    ) -> None:
        """Process a full `H`-step online rollout through the circular trail (100% CUDA-Graph-safe)."""
        H = len(q_pre_h) if isinstance(q_pre_h, Sequence) else int(q_pre_h.shape[0])
        for k in range(H):
            self.step_record_and_capture(
                q_pre_h[k],
                v_pre_h[k],
                a_prev_pre_h[k],
                frame_pre_h[k],
                term_h[k],
                done_h[k],
                pool,
                prop_or_hist_pre=prop_or_hist_pre_h[k] if prop_or_hist_pre_h is not None else None,
                clip_id_pre=clip_id_h[k] if clip_id_h is not None else None,
                valid_env_mask=valid_env_mask,
            )


class OracleBranchManager:
    """Hybrid `W_online + W_branch` (or alternating full-width) G1CUDA Oracle-WM Branching Orchestrator.

    Hybrid CUDA-Graph architecture (`W = W_online + W_branch`, e.g., `2048 + 2048 = 4096`):
      - Lanes `[0 .. W_online - 1]`: persistent continuous online rollouts. Never disrupted by branching;
        continuously populate `OracleStatePool` with both carried states (clean bin crossings + strided
        samples) and exact `[t_fail - lead_max .. t_fail - lead_min]` pre-failure window states.
      - Lanes `[W_online .. W - 1]`: freshly reset EVERY single iteration directly from `OracleStatePool`
        via `inject_branch_starts_inplace(...)` + `restore_branch_obs_hist_inplace(...)`, running exact
        differentiable `H`-step G1CUDA rollouts from pre-failure/exam-fall & diverse carried states.
    """

    def __init__(
        self,
        total_envs: int,
        w_online: int,
        *,
        branch_start: int | None = None,
        branch_count: int | None = None,
        pool: OracleStatePool | None = None,
        capacity: int = 65536,
        obs_hist: int = 5,
        proprio_dim: int = BM_PROPRIO_DIM,
        hard_capacity_frac: float = 0.5,
        hard_frac: float = 0.5,
        hard_frac_end: float | None = None,
        lead_min: int = 5,
        lead_max: int = 25,
        trail_len: int = 32,
        samples_per_fail: int = 1,
        carry_stride_prob: float = 0.25,
        branch_clean_physics: bool = True,
        vel_dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cuda",
        use_triton: bool = True,
    ):
        assert total_envs >= 1
        assert 0 <= w_online <= total_envs, f"w_online={w_online} must be in [0, {total_envs}]"

        self.device = torch.device(device)
        dev = self.device
        self.total_envs = int(total_envs)
        self.w_online = int(w_online)
        self.branch_start = self.w_online if branch_start is None else int(branch_start)
        self.w_branch = (
            int(total_envs - self.branch_start) if branch_count is None else int(branch_count)
        )
        assert self.branch_start >= self.w_online, (
            f"branch_start={self.branch_start} must be >= w_online={self.w_online}"
        )
        assert self.w_branch >= 0 and (self.branch_start + self.w_branch) <= self.total_envs, (
            f"branch range [{self.branch_start}, {self.branch_start + self.w_branch}) exceeds total_envs={self.total_envs}"
        )
        self.obs_hist = int(obs_hist)
        self.proprio_dim = int(proprio_dim)
        self.carry_stride_prob = float(min(max(carry_stride_prob, 0.0), 1.0))
        self.branch_clean_physics = bool(branch_clean_physics)

        self.hard_frac_init = float(min(max(hard_frac, 0.0), 1.0))
        self.hard_frac_end = self.hard_frac_init if hard_frac_end is None else float(min(max(hard_frac_end, 0.0), 1.0))

        if pool is not None:
            self.pool = pool
            self._owns_pool = False
            assert self.pool.hist_len == self.obs_hist and self.pool.proprio_dim == self.proprio_dim
        else:
            self.pool = OracleStatePool(
                capacity=capacity,
                obs_hist=obs_hist,
                proprio_dim=proprio_dim,
                hard_capacity_frac=hard_capacity_frac,
                default_hard_frac=self.hard_frac_init,
                vel_dtype=vel_dtype,
                device=dev,
                use_triton=use_triton,
            )
            self._owns_pool = True

        self.trail: PreFailureTrail | None = (
            PreFailureTrail(
                self.w_online,
                trail_len=trail_len,
                lead_min=lead_min,
                lead_max=lead_max,
                obs_hist=obs_hist,
                proprio_dim=proprio_dim,
                samples_per_fail=samples_per_fail,
                vel_dtype=vel_dtype,
                device=dev,
                use_triton=use_triton,
            )
            if self.w_online > 0
            else None
        )

        # Static lane slices & masks
        self.online_slice = slice(0, self.w_online)
        self.branch_slice = slice(self.branch_start, self.branch_start + self.w_branch)
        _lane_idx = torch.arange(self.total_envs, device=dev)
        self.online_mask = _lane_idx < self.w_online
        self.branch_mask = (_lane_idx >= self.branch_start) & (_lane_idx < self.branch_start + self.w_branch)

        # Pre-allocated fixed-address scratch for zero-allocation CUDA-Graph branch injection
        self._scratch_cap = 0
        self._ensure_scratch(max(self.w_branch, 1))
        n_on = max(self.w_online, 1)
        self._det_hard_cnt = torch.zeros((n_on,), dtype=torch.int32, device=dev)
        self._det_easy_cnt = torch.zeros((n_on,), dtype=torch.int32, device=dev)
        self._det_hard_off = torch.zeros((n_on,), dtype=torch.int32, device=dev)
        self._det_easy_off = torch.zeros((n_on,), dtype=torch.int32, device=dev)

    def _ensure_scratch(self, n_br: int) -> None:
        if n_br <= self._scratch_cap:
            return
        dev = self.device
        nb = int(n_br)
        self._scratch_cap = nb
        self._br_q36 = torch.empty((nb, G1_NQ), dtype=torch.float32, device=dev)
        self._br_v35 = torch.empty((nb, G1_NV), dtype=torch.float32, device=dev)
        self._br_pa = torch.empty((nb, G1_NU), dtype=torch.float32, device=dev)
        self._br_frame = torch.empty((nb,), dtype=torch.int32, device=dev)
        self._br_clip = torch.empty((nb,), dtype=torch.int32, device=dev)
        self._br_hard = torch.empty((nb,), dtype=torch.bool, device=dev)
        self._br_has_hist = torch.empty((nb,), dtype=torch.bool, device=dev)
        self._br_valid = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self._br_hist_f16 = torch.empty((nb, self.obs_hist, self.proprio_dim), dtype=torch.float16, device=dev)
        self._zero_ws = torch.zeros((nb, G1_NV), dtype=torch.float32, device=dev)
        self._zero_ep = torch.zeros((nb,), dtype=torch.int32, device=dev)
        self._zero_fresh = torch.zeros((nb,), dtype=torch.uint8, device=dev)
        self._one_fric = torch.ones((nb,), dtype=torch.float32, device=dev)
        self._zero_enc = torch.zeros((nb, G1_NU), dtype=torch.float32, device=dev)
        self._zero_com = torch.zeros((nb, 3), dtype=torch.float32, device=dev)

    def memory_bytes(self) -> int:
        total = self.pool.memory_bytes()
        if self.trail is not None:
            total += self.trail.memory_bytes()
        scratch = (
            self._br_q36,
            self._br_v35,
            self._br_pa,
            self._br_frame,
            self._br_clip,
            self._br_hard,
            self._br_has_hist,
            self._br_valid,
            self._br_hist_f16,
            self._zero_ws,
            self._zero_ep,
            self._zero_fresh,
            self._one_fric,
            self._zero_enc,
            self._zero_com,
        )
        total += int(sum(t.numel() * t.element_size() for t in scratch))
        return total

    def memory_mb(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)

    @torch.no_grad()
    def update_schedule(
        self,
        *,
        progress: float | None = None,
        wall_s: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
        stage2_start_frac: float = 0.5,
        stage2_start_s: float | None = None,
        stage2_start_iter: int = -1,
        stage2_ramp_iters: int = -1,
        total_wall_s: float | None = None,
    ) -> float:
        """Linearly anneal `hard_frac` in-place on GPU (live inside captured CUDA graphs!)."""
        alpha = 0.0
        if current_iter is not None and stage2_start_iter >= 0:
            if int(current_iter) >= stage2_start_iter:
                ramp_i = int(stage2_ramp_iters) if int(stage2_ramp_iters) > 0 else max(int((total_iters or 1) - stage2_start_iter), 1)
                alpha = 1.0 if ramp_i <= 0 else min(max(float(int(current_iter) - stage2_start_iter) / float(ramp_i), 0.0), 1.0)
        elif wall_s is not None and stage2_start_s is not None:
            if wall_s >= stage2_start_s:
                ramp = (total_wall_s - stage2_start_s) if total_wall_s is not None else max(stage2_start_s, 0.0)
                alpha = 1.0 if ramp <= 0.0 else min(max((wall_s - stage2_start_s) / ramp, 0.0), 1.0)
        else:
            p = progress
            if p is None and wall_s is not None and total_wall_s is not None and total_wall_s > 0.0:
                p = wall_s / total_wall_s
            elif p is None and current_iter is not None and total_iters is not None and total_iters > 0:
                p = float(current_iter) / float(total_iters)
            if p is not None and p >= stage2_start_frac:
                denom = max(1.0 - stage2_start_frac, 0.0)
                alpha = 1.0 if denom <= 0.0 else min(max((p - stage2_start_frac) / denom, 0.0), 1.0)

        cur_hf = self.hard_frac_init + alpha * (self.hard_frac_end - self.hard_frac_init)
        self.pool.set_hard_frac(cur_hf)
        return cur_hf

    @torch.no_grad()
    def inject_branch_starts_inplace(
        self,
        q_0: torch.Tensor,
        v_0: torch.Tensor,
        ws_0: torch.Tensor,
        pa_0: torch.Tensor,
        frame_0: torch.Tensor,
        *,
        ep_0: torch.Tensor | None = None,
        fresh_0: torch.Tensor | None = None,
        hist_0: torch.Tensor | None = None,
        fric_0: torch.Tensor | None = None,
        enc_0: torch.Tensor | None = None,
        com_0: torch.Tensor | None = None,
        hard_frac: float | torch.Tensor | None = None,
        start_idx: int | None = None,
        count: int | None = None,
    ) -> torch.Tensor:
        """Inject fresh Oracle-WM branch starts into lanes `[start_idx : start_idx + count]` (100% CUDA-Graph-safe!).

        Defaults to `[w_online : total_envs]` for hybrid mode. Passing `start_idx=0, count=total_envs`
        supports alternating full-width off-state Actor-only BPTT micro-steps.
        No-op (keeps existing states untouched) when the pool is empty on iteration 0.
        """
        s_idx = self.branch_start if start_idx is None else int(start_idx)
        n_br = self.w_branch if count is None else int(count)
        if n_br <= 0:
            return self._br_valid[:0]

        self._ensure_scratch(n_br)
        br = self.pool.sample_branch_starts(
            n_br,
            hard_frac=hard_frac,
            out_q36=self._br_q36[:n_br],
            out_v35=self._br_v35[:n_br],
            out_frame_idx=self._br_frame[:n_br],
            out_a_prev=self._br_pa[:n_br],
            out_obs_hist=self._br_hist_f16[:n_br],
            out_is_hard=self._br_hard[:n_br],
            out_clip_id=self._br_clip[:n_br],
            out_has_obs_hist=self._br_has_hist[:n_br],
            out_valid=self._br_valid[:n_br],
        )
        z_ws = self._zero_ws[:n_br]
        z_ep = self._zero_ep[:n_br]
        z_fr = self._zero_fresh[:n_br]
        o_fric = self._one_fric[:n_br]
        z_enc = self._zero_enc[:n_br]
        z_com = self._zero_com[:n_br]

        sl = slice(s_idx, s_idx + n_br)
        v1 = br["valid"]
        v2 = v1.unsqueeze(-1)
        v3 = v2.unsqueeze(-1)

        torch.where(v2, br["q36"], q_0[sl], out=q_0[sl])
        torch.where(v2, br["v35"], v_0[sl], out=v_0[sl])
        torch.where(v2, z_ws, ws_0[sl], out=ws_0[sl])
        torch.where(v2, br["a_prev"], pa_0[sl], out=pa_0[sl])
        torch.where(v1, br["frame_idx"], frame_0[sl], out=frame_0[sl])

        if ep_0 is not None:
            torch.where(v1, z_ep, ep_0[sl], out=ep_0[sl])
        if fresh_0 is not None:
            # Carried / pre-failure states have real a_prev -> is_fresh = 0 for smooth action-rate penalty
            torch.where(v1, z_fr, fresh_0[sl], out=fresh_0[sl])
        if hist_0 is not None:
            use_h = (v1 & br["has_obs_hist"]).unsqueeze(-1).unsqueeze(-1)
            torch.where(use_h, br["obs_hist"].to(hist_0.dtype), hist_0[sl], out=hist_0[sl])
        if self.branch_clean_physics:
            if fric_0 is not None:
                torch.where(v1, o_fric, fric_0[sl], out=fric_0[sl])
            if enc_0 is not None:
                torch.where(v2, z_enc, enc_0[sl], out=enc_0[sl])
            if com_0 is not None:
                torch.where(v2, z_com, com_0[sl], out=com_0[sl])

        return v1

    @torch.no_grad()
    def restore_branch_obs_hist_inplace(
        self,
        hist_0: torch.Tensor,
        aobs_0: torch.Tensor | None = None,
        *,
        start_idx: int | None = None,
        count: int | None = None,
        valid_mask_override: torch.Tensor | None = None,
    ) -> None:
        """Restore true multi-frame `obs_hist` onto branch lanes after recomputing `cobs_0`/`anc_a`/`goal_ref`.

        Call immediately after `_obs_from_reset(...)` on step 0 so branch lanes keep their true real-physics
        multi-frame proprio history wherever `has_obs_hist` is True (100% CUDA-Graph-safe).
        """
        s_idx = self.branch_start if start_idx is None else int(start_idx)
        n_br = self.w_branch if count is None else int(count)
        if n_br <= 0:
            return
        assert n_br <= self._br_valid.shape[0], "restore_branch_obs_hist_inplace requires count <= w_branch"
        sl = slice(s_idx, s_idx + n_br)
        base_v = self._br_valid[:n_br] if valid_mask_override is None else valid_mask_override[:n_br]
        use_h = (base_v & self._br_has_hist[:n_br]).contiguous()
        h_off = self.obs_hist * self.proprio_dim
        if (
            self.pool.use_triton
            and hist_0[sl].is_contiguous()
            and (aobs_0 is None or aobs_0[sl].stride(-1) == 1)
        ):
            _restore_branch_hist_kernel[(n_br,)](
                use_h.view(torch.uint8),
                self._br_hist_f16[:n_br].view(n_br, h_off),
                hist_0[sl].view(n_br, h_off),
                aobs_0[sl] if aobs_0 is not None else self.pool._dummy_hist,
                int(aobs_0.stride(0)) if aobs_0 is not None else 0,
                HIST_ELEMS=h_off,
                HAS_AOBS=1 if aobs_0 is not None else 0,
                BLOCK=128,
                num_warps=4,
            )
            return
        h_cast = self._br_hist_f16[:n_br].to(hist_0.dtype)
        torch.where(use_h.unsqueeze(-1).unsqueeze(-1), h_cast, hist_0[sl], out=hist_0[sl])
        if aobs_0 is not None:
            torch.where(
                use_h.unsqueeze(-1),
                h_cast.to(aobs_0.dtype).reshape(n_br, h_off),
                aobs_0[sl, :h_off],
                out=aobs_0[sl, :h_off],
            )

    @torch.no_grad()
    def observe_online_rollout(
        self,
        q_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        v_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        pa_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        frame_pre_h: Sequence[torch.Tensor] | torch.Tensor,
        term_h: Sequence[torch.Tensor] | torch.Tensor,
        done_h: Sequence[torch.Tensor] | torch.Tensor,
        *,
        hist_pre_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        prop_pre_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        clip_id_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        frame_post_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        q_post_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        v_post_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        pa_post_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        hist_post_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
        bones_lib: Any | None = None,
        env_from_start_h: Sequence[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        """Feed online lanes `[0..W_online-1]` into `PreFailureTrail` (hard) + carried capture (easy).

        Accepts either `[H, W_total, ...]` or `[H, W_online, ...]` (or `list[Tensor]` of length `H`),
        automatically slicing `[:W_online]` so off-state branch lanes NEVER pollute the pool.
        100% CUDA-Graph-safe and zero-host-sync (fused 3-kernel Triton path collapses 1,818 -> 3 nodes!).
        """
        if self.w_online <= 0 or self.trail is None:
            return
        W_on = self.w_online
        H = len(q_pre_h) if isinstance(q_pre_h, Sequence) else int(q_pre_h.shape[0])
        if H == 0:
            return
        dev = self.device

        if self.trail.use_triton and self.pool.use_triton:
            q_pre_t = _as_hw_view(q_pre_h, dev)
            v_pre_t = _as_hw_view(v_pre_h, dev)
            pa_pre_t = _as_hw_view(pa_pre_h, dev)
            f_pre_t = _as_hw_view(frame_pre_h, dev)
            term_t = _as_hw_view(term_h, dev)
            done_t = _as_hw_view(done_h, dev)
            assert (
                q_pre_t is not None and v_pre_t is not None and pa_pre_t is not None
                and f_pre_t is not None and term_t is not None and done_t is not None
            )
            if f_pre_t.dtype != torch.int32:
                f_pre_t = f_pre_t.to(torch.int32)
            if term_t.dtype != torch.bool:
                term_t = term_t.to(torch.bool)
            if done_t.dtype != torch.bool:
                done_t = done_t.to(torch.bool)

            hist_pre_t = _as_hw_view(hist_pre_h, dev) if hist_pre_h is not None else None
            prop_pre_t = _as_hw_view(prop_pre_h, dev) if prop_pre_h is not None else None
            clip_t = _as_hw_view(clip_id_h, dev) if clip_id_h is not None else None
            if clip_t is not None and clip_t.dtype != torch.int32:
                clip_t = clip_t.to(torch.int32)

            p_src_t = hist_pre_t if hist_pre_t is not None else prop_pre_t
            has_prop = p_src_t is not None
            if has_prop:
                assert p_src_t is not None
                if p_src_t.ndim == 4:
                    if p_src_t.stride(2) != self.proprio_dim or p_src_t.stride(3) != 1:
                        p_src_t = p_src_t.contiguous()
                    p_sk, p_sw = int(p_src_t.stride(0)), int(p_src_t.stride(1))
                    p_off = int((p_src_t.shape[2] - 1) * self.proprio_dim)
                else:
                    if p_src_t.stride(2) != 1:
                        p_src_t = p_src_t.contiguous()
                    p_sk, p_sw, p_off = int(p_src_t.stride(0)), int(p_src_t.stride(1)), 0
            else:
                p_src_t = self.pool._dummy_hist
                p_sk = p_sw = p_off = 0

            has_clip_t = clip_t is not None
            has_bones = bones_lib is not None
            if not has_clip_t:
                clip_t = self.pool._dummy_i32
                c_sk = c_sw = 0
            else:
                assert clip_t is not None
                c_sk, c_sw = int(clip_t.stride(0)), int(clip_t.stride(1))

            do_bin_cross = (
                frame_post_h is not None
                and q_post_h is not None
                and v_post_h is not None
                and pa_post_h is not None
                and bones_lib is not None
            )
            do_strided = self.carry_stride_prob > 0.0
            if do_bin_cross:
                q_po_t = _as_hw_view(q_post_h, dev)
                v_po_t = _as_hw_view(v_post_h, dev)
                pa_po_t = _as_hw_view(pa_post_h, dev)
                f_po_t = _as_hw_view(frame_post_h, dev)
                assert q_po_t is not None and v_po_t is not None and pa_po_t is not None and f_po_t is not None
                if f_po_t.dtype != torch.int32:
                    f_po_t = f_po_t.to(torch.int32)
                qpo_sk, qpo_sw = int(q_po_t.stride(0)), int(q_po_t.stride(1))
                vpo_sk, vpo_sw = int(v_po_t.stride(0)), int(v_po_t.stride(1))
                papo_sk, papo_sw = int(pa_po_t.stride(0)), int(pa_po_t.stride(1))
                fpo_sk, fpo_sw = int(f_po_t.stride(0)), int(f_po_t.stride(1))
                h_po_t = _as_hw_view(hist_post_h, dev) if hist_post_h is not None else None
                if h_po_t is not None:
                    if h_po_t.ndim == 4 and (h_po_t.stride(2) != self.proprio_dim or h_po_t.stride(3) != 1):
                        h_po_t = h_po_t.contiguous()
                    hpo_sk, hpo_sw = int(h_po_t.stride(0)), int(h_po_t.stride(1))
                else:
                    h_po_t = self.pool._dummy_hist
                    hpo_sk = hpo_sw = 0
            else:
                q_po_t = v_po_t = pa_po_t = self.pool._dummy_f32
                f_po_t = self.pool._dummy_i32
                h_po_t = self.pool._dummy_hist
                qpo_sk = qpo_sw = vpo_sk = vpo_sw = papo_sk = papo_sw = fpo_sk = fpo_sw = hpo_sk = hpo_sw = 0

            if hist_pre_t is not None:
                if hist_pre_t.ndim == 4 and (hist_pre_t.stride(2) != self.proprio_dim or hist_pre_t.stride(3) != 1):
                    hist_pre_t = hist_pre_t.contiguous()
                hpre_t = hist_pre_t
                hpre_sk, hpre_sw = int(hpre_t.stride(0)), int(hpre_t.stride(1))
                has_hist_pre = True
            else:
                hpre_t = self.pool._dummy_hist
                hpre_sk = hpre_sw = 0
                has_hist_pre = False

            efs_t = _as_hw_view(env_from_start_h, dev) if env_from_start_h is not None else None
            if efs_t is not None:
                if efs_t.dtype != torch.bool:
                    efs_t = efs_t.to(torch.bool)
                efs_u8 = efs_t.view(torch.uint8)
                efs_sk, efs_sw = int(efs_t.stride(0)), int(efs_t.stride(1))
                has_efs = True
            else:
                efs_u8 = self.pool._dummy_u8
                efs_sk = efs_sw = 0
                has_efs = False

            # Kernel 0a + 0b: Deterministic per-env count + exclusive prefix scan (ZERO atomic slot-order race!)
            _oracle_det_count_kernel[(W_on,)](
                q_pre_t, int(q_pre_t.stride(0)), int(q_pre_t.stride(1)),
                v_pre_t, int(v_pre_t.stride(0)), int(v_pre_t.stride(1)),
                pa_pre_t, int(pa_pre_t.stride(0)), int(pa_pre_t.stride(1)),
                f_pre_t, int(f_pre_t.stride(0)), int(f_pre_t.stride(1)),
                q_po_t, qpo_sk, qpo_sw,
                v_po_t, vpo_sk, vpo_sw,
                pa_po_t, papo_sk, papo_sw,
                f_po_t, fpo_sk, fpo_sw,
                term_t.view(torch.uint8), int(term_t.stride(0)), int(term_t.stride(1)),
                done_t.view(torch.uint8), int(done_t.stride(0)), int(done_t.stride(1)),
                efs_u8, efs_sk, efs_sw,
                self.trail.ep_len,
                bones_lib.clip_id_i32 if has_bones else self.pool._dummy_i32,
                bones_lib.starts_i32 if has_bones else self.pool._dummy_i32,
                bones_lib.clip_bin_offset_i32 if has_bones else self.pool._dummy_i32,
                bones_lib.last_i32 if has_bones else self.pool._dummy_i32,
                self.pool._rng_step,
                self._det_hard_cnt,
                self._det_easy_cnt,
                H,
                float(self.carry_stride_prob),
                TRAIL_LEN=self.trail.trail_len,
                MIN_EP_LEN=self.trail.min_ep_len,
                SAMPLES_PER_FAIL=self.trail.samples_per_fail,
                BIN_SIZE_C=50,
                DO_BIN_CROSS=1 if do_bin_cross else 0,
                DO_STRIDED=1 if do_strided else 0,
                HAS_BONES=1 if has_bones else 0,
                HAS_EFS=1 if has_efs else 0,
                num_warps=2,
            )
            _oracle_det_prefix_kernel[(1,)](
                self._det_hard_cnt,
                self._det_easy_cnt,
                self._det_hard_off,
                self._det_easy_off,
                self.pool._hard_delta,
                self.pool._easy_delta,
                W_on,
                BLOCK_W=2048,
                num_warps=8,
            )

            # Kernel 1: Fused H-step PreFailureTrail update + deterministic hard-partition capture
            _oracle_trail_rollout_fused_kernel[(W_on,)](
                q_pre_t, int(q_pre_t.stride(0)), int(q_pre_t.stride(1)),
                v_pre_t, int(v_pre_t.stride(0)), int(v_pre_t.stride(1)),
                pa_pre_t, int(pa_pre_t.stride(0)), int(pa_pre_t.stride(1)),
                f_pre_t, int(f_pre_t.stride(0)), int(f_pre_t.stride(1)),
                term_t.view(torch.uint8), int(term_t.stride(0)), int(term_t.stride(1)),
                done_t.view(torch.uint8), int(done_t.stride(0)), int(done_t.stride(1)),
                p_src_t, p_sk, p_sw, p_off,
                clip_t, c_sk, c_sw,
                bones_lib.clip_id_i32 if has_bones else self.pool._dummy_i32,
                self.pool._dummy_u8,
                self.trail.write_pos,
                self.trail.ep_len,
                self.trail.q36,
                self.trail.v35,
                self.trail.a_prev,
                self.trail.frame_idx,
                self.trail.clip_id,
                self.trail.proprio,
                self.pool.hard_ptr,
                self.pool._hard_delta,
                self._det_hard_off,
                self.pool._q36_buf,
                self.pool._v35_buf,
                self.pool._a_prev_buf,
                self.pool._frame_idx_buf,
                self.pool._clip_id_buf,
                self.pool._is_hard_buf.view(torch.uint8),
                self.pool._has_obs_hist_buf.view(torch.uint8),
                self.pool._obs_hist_buf.view(self.pool.capacity + 1, self.pool.hist_elems),
                H,
                EASY_CAP=self.pool.easy_capacity,
                HARD_CAP=self.pool.hard_capacity,
                TRAIL_LEN=self.trail.trail_len,
                H_OBS=self.trail.obs_hist,
                PROPRIO_DIM=self.trail.proprio_dim,
                LEAD_MIN=self.trail.lead_min,
                LEAD_MAX=self.trail.lead_max,
                MIN_EP_LEN=self.trail.min_ep_len,
                SAMPLES_PER_FAIL=self.trail.samples_per_fail,
                HAS_VMASK=0,
                HAS_CLIP_T=1 if has_clip_t else 0,
                HAS_BONES_CLIP=1 if (has_bones and not has_clip_t) else 0,
                HAS_PROP=1 if has_prop else 0,
                USE_DET_OFF=1,
                PROP_BLOCK=128,
                num_warps=4,
            )

            # Kernel 2: Fused H-step bin-crossing carried capture + strided mid-rollout carried capture
            if do_bin_cross or do_strided:
                _oracle_carried_rollout_fused_kernel[(W_on,)](
                    q_pre_t, int(q_pre_t.stride(0)), int(q_pre_t.stride(1)),
                    v_pre_t, int(v_pre_t.stride(0)), int(v_pre_t.stride(1)),
                    pa_pre_t, int(pa_pre_t.stride(0)), int(pa_pre_t.stride(1)),
                    f_pre_t, int(f_pre_t.stride(0)), int(f_pre_t.stride(1)),
                    hpre_t, hpre_sk, hpre_sw,
                    q_po_t, qpo_sk, qpo_sw,
                    v_po_t, vpo_sk, vpo_sw,
                    pa_po_t, papo_sk, papo_sw,
                    f_po_t, fpo_sk, fpo_sw,
                    h_po_t, hpo_sk, hpo_sw,
                    term_t.view(torch.uint8), int(term_t.stride(0)), int(term_t.stride(1)),
                    done_t.view(torch.uint8), int(done_t.stride(0)), int(done_t.stride(1)),
                    efs_u8, efs_sk, efs_sw,
                    clip_t, c_sk, c_sw,
                    bones_lib.clip_id_i32 if has_bones else self.pool._dummy_i32,
                    bones_lib.starts_i32 if has_bones else self.pool._dummy_i32,
                    bones_lib.clip_bin_offset_i32 if has_bones else self.pool._dummy_i32,
                    bones_lib.last_i32 if has_bones else self.pool._dummy_i32,
                    self.pool.easy_ptr,
                    self.pool._easy_delta,
                    self._det_easy_off,
                    self.pool._rng_step,
                    self.pool._q36_buf,
                    self.pool._v35_buf,
                    self.pool._a_prev_buf,
                    self.pool._frame_idx_buf,
                    self.pool._clip_id_buf,
                    self.pool._is_hard_buf.view(torch.uint8),
                    self.pool._has_obs_hist_buf.view(torch.uint8),
                    self.pool._obs_hist_buf.view(self.pool.capacity + 1, self.pool.hist_elems),
                    H,
                    float(self.carry_stride_prob),
                    EASY_CAP=self.pool.easy_capacity,
                    HIST_ELEMS=self.pool.hist_elems,
                    BIN_SIZE_C=50,
                    DO_BIN_CROSS=1 if do_bin_cross else 0,
                    DO_STRIDED=1 if do_strided else 0,
                    HAS_BONES=1 if has_bones else 0,
                    HAS_EFS=1 if has_efs else 0,
                    HAS_CLIP_H=1 if has_clip_t else 0,
                    HAS_HIST_POST=1 if (do_bin_cross and hist_post_h is not None) else 0,
                    HAS_HIST_PRE=1 if has_hist_pre else 0,
                    USE_DET_OFF=1,
                    HIST_BLOCK=128,
                    num_warps=4,
                )

            # Kernel 3: Commit deltas to ring pointers & counters
            self.pool.commit_atomic_deltas()
            return

        # 1. Record rolling pre-failure trail and push pre-failure window states on termination
        for k in range(H):
            fk_pre = frame_pre_h[k][:W_on]
            if clip_id_h is not None:
                ck = clip_id_h[k][:W_on]
            elif bones_lib is not None:
                ck = bones_lib.clip_id_i32[fk_pre.long()]
            else:
                ck = None

            ph_k = None
            if hist_pre_h is not None:
                ph_k = hist_pre_h[k][:W_on]
            elif prop_pre_h is not None:
                ph_k = prop_pre_h[k][:W_on]

            self.trail.step_record_and_capture(
                q_pre_h[k][:W_on],
                v_pre_h[k][:W_on],
                pa_pre_h[k][:W_on],
                fk_pre,
                term_h[k][:W_on],
                done_h[k][:W_on],
                self.pool,
                prop_or_hist_pre=ph_k,
                clip_id_pre=ck,
            )

        # 2. Push carried states from clean online bin transitions (and/or strided random valid step)
        if frame_post_h is not None and q_post_h is not None and v_post_h is not None and pa_post_h is not None and bones_lib is not None:
            for k in range(H):
                fk_pre = frame_pre_h[k][:W_on]
                fk_post = frame_post_h[k][:W_on]
                b_pre = bones_lib.frame_to_bin(fk_pre)
                b_post = bones_lib.frame_to_bin(fk_post)
                c_end = bones_lib.last_i32[fk_post.long()]
                cap = (b_post != b_pre) & (~term_h[k][:W_on]) & (~done_h[k][:W_on]) & (fk_post < c_end)
                if env_from_start_h is not None:
                    cap = cap & env_from_start_h[k][:W_on]
                ck_post = bones_lib.clip_id_i32[fk_post.long()]
                self.pool.push_states(
                    q_post_h[k][:W_on],
                    v_post_h[k][:W_on],
                    fk_post,
                    pa_post_h[k][:W_on],
                    hist_post_h[k][:W_on] if hist_post_h is not None else None,
                    is_hard=False,
                    clip_id=ck_post,
                    valid_mask=cap,
                )

        # Strided mid-rollout carried capture (ensures short <50-frame clips also populate carried pool!)
        if self.carry_stride_prob > 0.0:
            k_pick = H // 2
            fk_s = frame_pre_h[k_pick][:W_on]
            alive_s = (~term_h[k_pick][:W_on]) & (~done_h[k_pick][:W_on])
            if bones_lib is not None:
                alive_s = alive_s & (fk_s < bones_lib.last_i32[fk_s.long()])
                ck_s = bones_lib.clip_id_i32[fk_s.long()]
            elif clip_id_h is not None:
                ck_s = clip_id_h[k_pick][:W_on]
            else:
                ck_s = None
            keep_s = alive_s & (torch.rand((W_on,), device=dev) < self.carry_stride_prob)
            self.pool.push_states(
                q_pre_h[k_pick][:W_on],
                v_pre_h[k_pick][:W_on],
                fk_s,
                pa_pre_h[k_pick][:W_on],
                hist_pre_h[k_pick][:W_on] if hist_pre_h is not None else None,
                is_hard=False,
                clip_id=ck_s,
                valid_mask=keep_s,
            )

    @torch.no_grad()
    def sample_offstate_batch(
        self,
        n_branch: int | None = None,
        hard_frac: float | torch.Tensor | None = None,
        *,
        obs_hist_dtype: torch.dtype = torch.float16,
    ) -> dict[str, torch.Tensor]:
        """Convenience sampler for alternating off-state Actor-only BPTT micro-steps."""
        n = self.total_envs if n_branch is None else int(n_branch)
        return self.pool.sample_branch_starts(n, hard_frac=hard_frac, obs_hist_dtype=obs_hist_dtype)

    @torch.no_grad()
    def stats(self) -> dict[str, Any]:
        st = self.pool.stats()
        st.update(
            {
                "total_envs": self.total_envs,
                "w_online": self.w_online,
                "branch_start": self.branch_start,
                "w_branch": self.w_branch,
                "total_memory_mb": round(self.memory_mb(), 2),
                "trail_memory_mb": round(self.trail.memory_mb(), 2) if self.trail is not None else 0.0,
            }
        )
        return st
