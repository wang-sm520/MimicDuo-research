"""G1CUDA Full-Library Real-Physics Exam, Beta-Thompson Failure Curriculum, Reverse Bisection & Carried States.

Adapted from MimicNow (`wm_screen.py`, `failure_segment_reset.py`, `masked_reset.py`) for SymSAPO (G1CUDA)
WITHOUT a World Model, LocalSearch, or ReplayArchive:
  1. `G1CudaFullLibraryExam`: sweeps ALL 129,487 BONES-SEED clips in REAL G1CUDA physics (4x5ms, zero noise,
     nominal friction=1.0, frame 0, deterministic policy) in ~12-16s on RTX 5090 (0.66 GB VRAM!).
     Records per-clip peak termination margin, anchored 14-body error peak, peak frame, per-bin peak margin,
     AND harvests real-physics carried states for every crossed 1s bin!
  2. `BonesFailureCurriculum`: 100% CUDA-Graph-capture-safe reset & evidence curriculum combining:
     - 1,024-cluster reference-rarity type-balanced base coverage (anti-forgetting across all 129k clips),
     - Beta-Thompson sampling over exam-flagged & recently-fallen bins with mirror-twin pooling (64,722 pairs),
       where ONLY frame-0 episodes count as valid passes and 50% of review resets start from frame 0,
     - Parallel reverse bisection `[lo, hi]` over run-up lead bins `[0..8]`,
     - Near-miss fractional hazard (`margin > 0.5`), target-window episode truncation, and real-physics carried states.
"""
from __future__ import annotations

import ctypes
import inspect
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import BM_ANCHOR_DIM, BM_NUM_BODIES, BM_PROPRIO_DIM, BM_ROOT_ERR_DIM, G1TaskEngine
from gsac.oracle_branch import OracleStatePool, PreFailureTrail, _as_hw_view
from gsac.pi_body import PI_BODY_DIM, launch_pi_body_fwd
from nablamimic_pt.bones_motion import verify_names_sha256
from nablamimic_pt.motion import BIN_SIZE, MAX_REWARD

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

TERM_HEIGHT = 0.25
TERM_TILT = 0.80
STRICT_ORI_RAD = math.radians(57.0)  # matches scripts/eval_bones_unified.py:118
STRICT_ORI_MAX_BAD_STEPS = 10        # matches scripts/eval_bones_unified.py:119
COS_HALF_STRICT_ORI = math.cos(STRICT_ORI_RAD * 0.5)  # cos(28.5 deg) ~= 0.8788171127
NEAR_MISS_START = 0.50
FALLS_TO_JOIN = 2.0
PREDECESSOR_PROB = 0.50
CARRY_SLOTS = 1 << 17  # 131,072 hashed bin slots (~27 MB VRAM!)
KD_OVER_KP_G1 = 2.0 / (10.0 * math.pi)  # exact G1 motor constant: 0.06366198


if _HAS_TRITON:

    # ========================================================================
    # K3.1: Fused BonesFailureCurriculum.observe_rollout_graph Kernels
    # ========================================================================

    @triton.jit
    def _curr_decay_and_zero_kernel(
        FAILURES_ptr,
        VISITS_ptr,
        DEFICITS_ptr,
        NEAR_ptr,
        SIM_FAIL_ptr,
        FS_VISITS_ptr,
        FS_FAIL_ptr,
        RET_SUM_ptr,
        RET_CNT_ptr,
        FELL_CNT_ptr,
        CARRY_WIN_ptr,
        dec_h,
        N_BINS,
        CARRY_SLOTS_C: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mb = offs < N_BINS
        tl.store(FAILURES_ptr + offs, tl.load(FAILURES_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(VISITS_ptr + offs, tl.load(VISITS_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(DEFICITS_ptr + offs, tl.load(DEFICITS_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(NEAR_ptr + offs, tl.load(NEAR_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(SIM_FAIL_ptr + offs, tl.load(SIM_FAIL_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(FS_VISITS_ptr + offs, tl.load(FS_VISITS_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(FS_FAIL_ptr + offs, tl.load(FS_FAIL_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        z = tl.zeros((BLOCK,), dtype=tl.float32)
        tl.store(RET_SUM_ptr + offs, z, mask=mb)
        tl.store(RET_CNT_ptr + offs, z, mask=mb)
        tl.store(FELL_CNT_ptr + offs, z, mask=mb)
        if HAS_CARRY:
            mc = offs < CARRY_SLOTS_C
            tl.store(CARRY_WIN_ptr + offs, tl.full((BLOCK,), -1, dtype=tl.int32), mask=mc)

    @triton.jit
    def _curr_env_rollout_fused_kernel(
        # Rollout [H, W, ...] inputs
        F_PRE_ptr, FP_SK, FP_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        Q_POST_ptr, Q_SK, Q_SW,
        RQ_ptr, RQ_SK, RQ_SW,
        REW_ptr, REW_SK, REW_SW,
        TERM_ptr, TERM_SK, TERM_SW,
        DONE_ptr, DONE_SK, DONE_SW,
        # Reset pool replacements [W]
        RST_FS_ptr,
        RST_RV_T_ptr,
        RST_REV_T_ptr,
        RST_REV_L_ptr,
        RST_MEP_ptr,
        # Live per-env state [W] (in-place)
        ENV_FS_ptr,
        ENV_RV_T_ptr,
        ENV_REV_T_ptr,
        ENV_REV_L_ptr,
        MAX_EP_ptr,
        # Reverse bisection [N_BINS+1] (in-place)
        LO_ptr,
        HI_ptr,
        # BONES geometry tables
        CLIP_ID_ptr,
        STARTS_ptr,
        CLIP_END_ptr,
        CBOFF_ptr,
        LAST_ptr,
        BIN_CLIP_ptr,
        BIN_START_ptr,
        # Per-bin evidence buffers (atomic_add)
        FAILURES_ptr,
        VISITS_ptr,
        SIM_FAIL_ptr,
        FS_VISITS_ptr,
        FS_FAIL_ptr,
        FLAG_VISITS_ptr,
        DEFICITS_ptr,
        NEAR_ptr,
        RET_SUM_ptr,
        RET_CNT_ptr,
        RV_FALLS_ptr,
        RV_SAFE_ptr,
        FELL_CNT_ptr,
        # Carry bank coordination
        CAP_BIN_ptr,
        CARRY_WIN_ptr,
        H_STEPS,
        W_ENVS,
        TOP_LEAD: tl.constexpr,
        CARRY_MASK: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        INV_MAX_REW: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_W + tl.arange(0, BLOCK_W)
        mw = offs < W_ENVS
        offs64 = offs.to(tl.int64)

        env_fs = tl.load(ENV_FS_ptr + offs, mask=mw, other=0) != 0
        env_rv_t = tl.load(ENV_RV_T_ptr + offs, mask=mw, other=-1)
        env_rev_t = tl.load(ENV_REV_T_ptr + offs, mask=mw, other=-1)
        env_rev_l = tl.load(ENV_REV_L_ptr + offs, mask=mw, other=0)
        env_mep = tl.load(MAX_EP_ptr + offs, mask=mw, other=500)

        rst_fs = tl.load(RST_FS_ptr + offs, mask=mw, other=0) != 0
        rst_rv_t = tl.load(RST_RV_T_ptr + offs, mask=mw, other=-1)
        rst_rev_t = tl.load(RST_REV_T_ptr + offs, mask=mw, other=-1)
        rst_rev_l = tl.load(RST_REV_L_ptr + offs, mask=mw, other=0)
        rst_mep = tl.load(RST_MEP_ptr + offs, mask=mw, other=500)

        inv_bin = 1.0 / BIN_SIZE_C

        for k in range(0, H_STEPS):
            k64 = k.to(tl.int64)
            fk_pre = tl.load(F_PRE_ptr + k64 * FP_SK + offs64 * FP_SW, mask=mw, other=0)
            fk_post = tl.load(F_POST_ptr + k64 * FPO_SK + offs64 * FPO_SW, mask=mw, other=0)
            tk = tl.load(TERM_ptr + k64 * TERM_SK + offs64 * TERM_SW, mask=mw, other=0) != 0
            dk = tl.load(DONE_ptr + k64 * DONE_SK + offs64 * DONE_SW, mask=mw, other=0) != 0
            rew = tl.load(REW_ptr + k64 * REW_SK + offs64 * REW_SW, mask=mw, other=0.0).to(tl.float32)

            c_pre = tl.load(CLIP_ID_ptr + fk_pre.to(tl.int64), mask=mw, other=0)
            c_post = tl.load(CLIP_ID_ptr + fk_post.to(tl.int64), mask=mw, other=0)
            b_pre = tl.load(CBOFF_ptr + c_pre.to(tl.int64), mask=mw, other=0) + (
                fk_pre - tl.load(STARTS_ptr + c_pre.to(tl.int64), mask=mw, other=0)
            ) // BIN_SIZE_C
            b_post = tl.load(CBOFF_ptr + c_post.to(tl.int64), mask=mw, other=0) + (
                fk_post - tl.load(STARTS_ptr + c_post.to(tl.int64), mask=mw, other=0)
            ) // BIN_SIZE_C

            # 1. Reverse bisection pass/fail update
            rev_act = mw & (env_rev_t >= 0)
            t_c = tl.maximum(env_rev_t, 0)
            t_c64 = t_c.to(tl.int64)
            t_clip = tl.load(BIN_CLIP_ptr + t_c64, mask=rev_act, other=0).to(tl.int64)
            t_bstart = tl.load(BIN_START_ptr + t_c64, mask=rev_act, other=0)
            t_cend = tl.load(CLIP_END_ptr + t_clip, mask=rev_act, other=0)
            t_pass_f = tl.minimum(t_bstart + BIN_SIZE_C, t_cend)
            passed = rev_act & (fk_post >= t_pass_f) & (~tk)
            failed = rev_act & tk & (~passed)
            pf = passed | failed
            lo = tl.load(LO_ptr + t_c64, mask=pf, other=-1)
            hi = tl.minimum(tl.load(HI_ptr + t_c64, mask=pf, other=TOP_LEAD), TOP_LEAD)
            room = t_c - tl.load(CBOFF_ptr + t_clip, mask=passed, other=0)
            lo_p = tl.maximum(lo, env_rev_l)
            hi_p = tl.where(hi <= lo_p, tl.where(env_rev_l >= room, lo_p + 1, TOP_LEAD), hi)
            hi_f = tl.minimum(hi, env_rev_l)
            lo_f = tl.where(lo >= hi_f, hi_f - 1, lo)
            tl.store(LO_ptr + t_c64, lo_p, mask=passed)
            tl.store(HI_ptr + t_c64, hi_p, mask=passed)
            tl.store(LO_ptr + t_c64, lo_f, mask=failed)
            tl.store(HI_ptr + t_c64, hi_f, mask=failed)
            env_rev_t = tl.where(pf, -1, env_rev_t)

            # 2. Carried-state capture candidate (race-free winner election!)
            if HAS_CARRY:
                c_end_p = tl.load(LAST_ptr + fk_post.to(tl.int64), mask=mw, other=0)
                cap = mw & env_fs & (b_post != b_pre) & (~tk) & (~dk) & (fk_post < c_end_p)
                kw_id = k * W_ENVS + offs
                tl.store(CAP_BIN_ptr + kw_id, tl.where(cap, b_post, -1), mask=mw)
                slot = (b_post & CARRY_MASK).to(tl.int64)
                tl.atomic_max(CARRY_WIN_ptr + slot, kw_id, mask=cap)

            # 3. Near-miss margin & per-bin evidence atomic_adds
            q_base = k64 * Q_SK + offs64 * Q_SW
            rq_base = k64 * RQ_SK + offs64 * RQ_SW
            qz = tl.load(Q_POST_ptr + q_base + 2, mask=mw, other=0.0).to(tl.float32)
            qx = tl.load(Q_POST_ptr + q_base + 3, mask=mw, other=0.0).to(tl.float32)
            qy = tl.load(Q_POST_ptr + q_base + 4, mask=mw, other=0.0).to(tl.float32)
            rqz = tl.load(RQ_ptr + rq_base + 2, mask=mw, other=0.0).to(tl.float32)
            rqx = tl.load(RQ_ptr + rq_base + 3, mask=mw, other=0.0).to(tl.float32)
            rqy = tl.load(RQ_ptr + rq_base + 4, mask=mw, other=0.0).to(tl.float32)

            dz = tl.abs(rqz - qz)
            rzz_sim = 1.0 - 2.0 * (qx * qx + qy * qy)
            rzz_ref = 1.0 - 2.0 * (rqx * rqx + rqy * rqy)
            dtilt = tl.abs(rzz_ref - rzz_sim)
            margin = tl.maximum(dz * 4.0, dtilt * 1.25)  # /0.25, /0.80
            near_v = tl.minimum(tl.maximum((margin - 0.5) * 2.0, 0.0), 1.0)

            norm_r = tl.minimum(tl.maximum(rew * INV_MAX_REW, 0.0), 1.0)
            def_v = tl.minimum(tl.maximum(1.0 - rew * INV_MAX_REW, 0.0), 1.0)

            b64 = b_post.to(tl.int64)
            m_hard = mw & tk
            m_not_hard = mw & (~tk)
            m_fs = mw & env_fs
            m_fs_hard = m_hard & env_fs
            m_near = m_not_hard & (near_v > 0.0)

            ones_f = tl.full((BLOCK_W,), 1.0, dtype=tl.float32)
            tl.atomic_add(VISITS_ptr + b64, ones_f, mask=mw)
            tl.atomic_add(FLAG_VISITS_ptr + b64, ones_f, mask=mw)
            tl.atomic_add(DEFICITS_ptr + b64, def_v, mask=mw)
            tl.atomic_add(RET_CNT_ptr + b64, ones_f, mask=mw)
            tl.atomic_add(RET_SUM_ptr + b64, norm_r, mask=m_not_hard)
            tl.atomic_add(RV_SAFE_ptr + b64, tl.full((BLOCK_W,), inv_bin, dtype=tl.float32), mask=m_not_hard)
            tl.atomic_add(FAILURES_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(SIM_FAIL_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(RV_FALLS_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(FELL_CNT_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(FS_VISITS_ptr + b64, ones_f, mask=m_fs)
            tl.atomic_add(FS_FAIL_ptr + b64, ones_f, mask=m_fs_hard)
            tl.atomic_add(NEAR_ptr + b64, near_v, mask=m_near)

            # 4. Update per-env state on episode reset
            env_fs = tl.where(dk, rst_fs, env_fs)
            env_rv_t = tl.where(dk, rst_rv_t, env_rv_t)
            env_rev_t = tl.where(dk, rst_rev_t, env_rev_t)
            env_rev_l = tl.where(dk, rst_rev_l, env_rev_l)
            env_mep = tl.where(dk, rst_mep, env_mep)

        tl.store(ENV_FS_ptr + offs, env_fs.to(tl.uint8), mask=mw)
        tl.store(ENV_RV_T_ptr + offs, env_rv_t, mask=mw)
        tl.store(ENV_REV_T_ptr + offs, env_rev_t, mask=mw)
        tl.store(ENV_REV_L_ptr + offs, env_rev_l, mask=mw)
        tl.store(MAX_EP_ptr + offs, env_mep, mask=mw)

    @triton.jit
    def _curr_carry_write_kernel(
        CAP_BIN_ptr,     # [H, W] int32 (-1 if inactive)
        CARRY_WIN_ptr,   # [CARRY_SLOTS] int32 (winning k*W + w)
        Q_POST_ptr, Q_SK, Q_SW,
        V_POST_ptr, V_SK, V_SW,
        PA_POST_ptr, PA_SK, PA_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        CB_P_ptr,        # [CARRY_SLOTS+1, 3] fp32
        CB_STATE_ptr,    # [CARRY_SLOTS+1, 97] fp16
        CB_F_ptr,        # [CARRY_SLOTS+1] int32
        CB_B_ptr,        # [CARRY_SLOTS+1] int32
        H_STEPS,
        W_ENVS,
        CARRY_MASK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        o64 = tl.arange(0, 64)
        m3 = o64 < 3
        m33 = o64 < 33
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        for k in range(0, H_STEPS):
            kw = k * W_ENVS + w
            b = tl.load(CAP_BIN_ptr + kw)
            if b >= 0:
                slot = (b & CARRY_MASK).to(tl.int64)
                if tl.load(CARRY_WIN_ptr + slot) == kw:
                    k64 = k.to(tl.int64)
                    q_base = k64 * Q_SK + w64 * Q_SW
                    v_base = k64 * V_SK + w64 * V_SW
                    pa_base = k64 * PA_SK + w64 * PA_SW
                    p3 = tl.load(Q_POST_ptr + q_base + o64, mask=m3, other=0.0).to(tl.float32)
                    q33 = tl.load(Q_POST_ptr + q_base + 3 + o64, mask=m33, other=0.0).to(tl.float16)
                    v35 = tl.load(V_POST_ptr + v_base + o64, mask=m35, other=0.0).to(tl.float16)
                    pa29 = tl.load(PA_POST_ptr + pa_base + o32, mask=m29, other=0.0).to(tl.float16)
                    f_val = tl.load(F_POST_ptr + k64 * FPO_SK + w64 * FPO_SW)

                    tl.store(CB_P_ptr + slot * 3 + o64, p3, mask=m3)
                    st_base = slot * 97
                    tl.store(CB_STATE_ptr + st_base + o64, q33, mask=m33)
                    tl.store(CB_STATE_ptr + st_base + 33 + o64, v35, mask=m35)
                    tl.store(CB_STATE_ptr + st_base + 68 + o32, pa29, mask=m29)
                    tl.store(CB_F_ptr + slot, f_val)
                    tl.store(CB_B_ptr + slot, b)

    @triton.jit
    def _curr_bin_post_update_kernel(
        RET_SUM_ptr,
        RET_CNT_ptr,
        BIN_RET_ptr,
        FELL_CNT_ptr,
        RV_FALLS_ptr,
        RV_SAFE_ptr,
        RV_MEM_ptr,
        RV_LVL_ptr,
        NONEMPTY_ptr,
        MBIN_ptr,
        MHAS_ptr,
        N_BINS,
        FALLS_TO_JOIN_F: tl.constexpr,
        RV_LEVELS_F: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid * BLOCK + tl.arange(0, BLOCK)
        mb = b < N_BINS
        b64 = b.to(tl.int64)

        rcnt = tl.load(RET_CNT_ptr + b64, mask=mb, other=0.0)
        has_r = mb & (rcnt > 0.0)
        rsum = tl.load(RET_SUM_ptr + b64, mask=has_r, other=0.0)
        old_ret = tl.load(BIN_RET_ptr + b64, mask=has_r, other=1.0)
        mean_r = rsum / tl.maximum(rcnt, 1.0)
        tl.store(BIN_RET_ptr + b64, 0.9 * old_ret + 0.1 * mean_r, mask=has_r)

        fell = tl.load(FELL_CNT_ptr + b64, mask=mb, other=0.0) > 0.0
        rv_safe = tl.where(fell, 0.0, tl.load(RV_SAFE_ptr + b64, mask=mb, other=0.0))
        rv_mem = tl.load(RV_MEM_ptr + b64, mask=mb, other=0) != 0
        rv_lvl = tl.load(RV_LVL_ptr + b64, mask=mb, other=0.0)
        ne = tl.load(NONEMPTY_ptr + b64, mask=mb, other=0) != 0

        falls = tl.load(RV_FALLS_ptr + b64, mask=mb, other=0.0)
        mbin = tl.load(MBIN_ptr + b64, mask=mb, other=0).to(tl.int64)
        mhas = tl.load(MHAS_ptr + b64, mask=mb, other=0.0) > 0.0
        falls_tw = tl.load(RV_FALLS_ptr + mbin, mask=mb & mhas, other=0.0)

        join = ((falls >= FALLS_TO_JOIN_F) | (mhas & (falls_tw >= FALLS_TO_JOIN_F))) & (~rv_mem) & ne
        new_mem = rv_mem | join
        rv_safe = tl.where(join, 0.0, rv_safe)
        new_lvl = tl.where(join | (fell & new_mem), 1.0, rv_lvl)
        up = new_mem & (rv_safe >= (1.0 - 1.0e-4))
        up_f = tl.where(up, 1.0, 0.0)
        new_lvl = tl.minimum(new_lvl + up_f, RV_LEVELS_F)
        rv_safe = tl.maximum(rv_safe - up_f, 0.0)

        tl.store(RV_MEM_ptr + b64, new_mem.to(tl.uint8), mask=mb)
        tl.store(RV_LVL_ptr + b64, new_lvl, mask=mb)
        tl.store(RV_SAFE_ptr + b64, rv_safe, mask=mb)

    # ========================================================================
    # K3.3: Fused CarryBank lookup_and_apply & sample_reset_pool Kernels
    # ========================================================================

    @triton.jit
    def _carry_bank_lookup_apply_kernel(
        RST_F_ptr,
        RST_B_ptr,
        AT_START_ptr,
        RST_Q_ptr,
        RST_V_ptr,
        RST_PA_ptr,
        OUT_USE_ptr,
        CB_P_ptr,
        CB_STATE_ptr,
        CB_F_ptr,
        CB_B_ptr,
        CARRY_MASK: tl.constexpr,
    ):
        w = tl.program_id(0).to(tl.int64)
        at_s = tl.load(AT_START_ptr + w) != 0
        if at_s:
            tl.store(OUT_USE_ptr + w, tl.full((), 0, tl.uint8))
            return
        rb = tl.load(RST_B_ptr + w)
        rf = tl.load(RST_F_ptr + w)
        slot = (rb & CARRY_MASK).to(tl.int64)
        cb = tl.load(CB_B_ptr + slot)
        cf = tl.load(CB_F_ptr + slot)
        use = (cb == rb) & (cf >= 0) & (cf <= rf)
        tl.store(OUT_USE_ptr + w, tl.where(use, 1, 0).to(tl.uint8))
        if use:
            o64 = tl.arange(0, 64)
            m3 = o64 < 3
            m33 = o64 < 33
            m35 = o64 < 35
            o32 = tl.arange(0, 32)
            m29 = o32 < 29
            st_base = slot * 97
            tl.store(RST_Q_ptr + w * 36 + o64, tl.load(CB_P_ptr + slot * 3 + o64, mask=m3, other=0.0), mask=m3)
            tl.store(RST_Q_ptr + w * 36 + 3 + o64, tl.load(CB_STATE_ptr + st_base + o64, mask=m33, other=0.0).to(tl.float32), mask=m33)
            tl.store(RST_V_ptr + w * 35 + o64, tl.load(CB_STATE_ptr + st_base + 33 + o64, mask=m35, other=0.0).to(tl.float32), mask=m35)
            tl.store(RST_PA_ptr + w * 29 + o32, tl.load(CB_STATE_ptr + st_base + 68 + o32, mask=m29, other=0.0).to(tl.float32), mask=m29)
            tl.store(RST_F_ptr + w, cf)

    @triton.jit
    def _hash_u32_dev(idx64, st64, salt):
        u = (idx64 * 747796405 + st64 * 2891336453 + salt) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = ((u >> 16) ^ u) & 0xFFFFFFFF
        return u

    @triton.jit
    def _curr_sample_reset_pool_fused_kernel(
        # RNG seed counter [1] int32
        RNG_STEP_ptr,
        # Base clusters
        C_OFF_ptr,       # [N_CLUSTERS] int64
        C_SIZE_ptr,      # [N_CLUSTERS] int64
        C_ORDER_ptr,     # [N_VALID] int32
        # Compact review CDF
        RV_CDF_ptr,      # [RV_CAP] fp64
        RV_BINS_ptr,     # [RV_CAP] int32
        RV_LEN_ptr,      # [1] int32
        RV_ACT_ptr,      # [1] uint8
        # Reverse bisection set
        REV_SET_ptr,     # [REV_TOPK] int32
        REV_LEN_ptr,     # [1] int32
        LO_ptr,          # [N_BINS+1] int32
        HI_ptr,          # [N_BINS+1] int32
        # Frontier CDF
        FR_CDF_ptr,      # [N_BINS] fp64
        FR_LO_F_ptr,     # [N_CLIPS] int32
        FR_ACT_ptr,      # [1] uint8
        # Live GPU shares
        FR_SHARE_ptr,    # [1] fp32
        RV_SHARE_ptr,    # [1] fp32
        RV_P_REV_ptr,    # [1] fp32
        # Tier-1 #1 risky moments & rare postures GPU CSR tables (unused when HAS_TIER1 == 0)
        T1_MOM_OFF_ptr,     # [8] int32
        T1_MOM_CLIP_ptr,    # [N_M] int32
        T1_MOM_FIRST_ptr,   # [N_M] int32
        T1_MOM_LAST_ptr,    # [N_M] int32
        T1_MOM_KINDS_ptr,   # [8] int32
        T1_POST_OFF_ptr,    # [N_P+1] int32
        T1_POST_CLIP_ptr,   # [N_PV] int32
        T1_POST_FIRST_ptr,  # [N_PV] int32
        T1_POST_LAST_ptr,   # [N_PV] int32
        T1_MOM_SHARE_ptr,   # [1] fp32
        T1_POST_SHARE_ptr,  # [1] fp32
        # Bin / clip geometry
        BIN_START_ptr,
        BIN_VLEN_ptr,
        BIN_CLIP_ptr,
        STARTS_ptr,
        CLIP_END_ptr,
        CBOFF_ptr,
        CLIP_ID_ptr,
        # Outputs [W]
        OUT_F_ptr,
        OUT_B_ptr,
        OUT_MEP_ptr,
        OUT_ATS_ptr,
        OUT_RVT_ptr,
        OUT_REVT_ptr,
        OUT_REVL_ptr,
        OUT_HARD_ptr,
        W_ENVS,
        N_CLUSTERS,
        N_BINS,
        MAX_EP_STEPS,
        WINDOW_BINS,
        REV_MAX_LEAD,
        REV_TOPK,
        T1_MOM_NKINDS,
        T1_N_POSTURES,
        T1_LEAD_MIN,
        T1_LEAD_MAX,
        BIN_SIZE_C: tl.constexpr,
        PRED_PROB: tl.constexpr,
        FR_BS_ITERS: tl.constexpr,
        RV_BS_ITERS: tl.constexpr,
        HAS_TIER1: tl.constexpr,
        TIER1_AFTER_HARD: tl.constexpr = 0,
    ):
        w = tl.program_id(0)
        if w >= W_ENVS:
            return
        w64 = w.to(tl.int64)
        step = tl.load(RNG_STEP_ptr).to(tl.int64)

        u0 = _hash_u32_dev(w64, step, 0x13579BDF)
        u1 = _hash_u32_dev(w64, step, 0x2468ACE1)
        u2 = _hash_u32_dev(w64, step, 0x369CF258)
        u3 = _hash_u32_dev(w64, step, 0x48BF36A5)
        u4 = _hash_u32_dev(w64, step, 0x5AD047B6)
        u5 = _hash_u32_dev(w64, step, 0x6BE158C7)

        r_fr = (u0 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        r_mode = (u1 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)

        fr_on = tl.load(FR_ACT_ptr) != 0
        fr_s = tl.load(FR_SHARE_ptr)
        rv_on = tl.load(RV_ACT_ptr) != 0
        rev_len = tl.load(REV_LEN_ptr)
        has_rev = rev_len > 0
        rv_s = tl.load(RV_SHARE_ptr)
        rv_plus_rev = tl.load(RV_P_REV_ptr)

        sel_mom = tl.full((), False, tl.int1)
        sel_post = tl.full((), False, tl.int1)
        u7 = tl.full((), 0, tl.int64)
        if TIER1_AFTER_HARD:
            sel_fr = fr_on & (r_fr < fr_s)
            sel_rv = (~sel_fr) & rv_on & (r_mode < rv_s)
            sel_rev = (~sel_fr) & rv_on & has_rev & (r_mode >= rv_s) & (r_mode < rv_plus_rev)
            is_hard = sel_fr | sel_rv | sel_rev
            if HAS_TIER1:
                u6 = _hash_u32_dev(w64, step, 0x7CF269D8)
                u7 = _hash_u32_dev(w64, step, 0x8D037AE9).to(tl.int64)
                r_t1 = (u6 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                m_s = tl.load(T1_MOM_SHARE_ptr)
                p_s = tl.load(T1_POST_SHARE_ptr)
                sel_mom = (~is_hard) & (T1_MOM_NKINDS > 0) & (r_t1 < m_s)
                sel_post = (~is_hard) & (~sel_mom) & (T1_N_POSTURES > 0) & (r_t1 < (m_s + p_s))
        else:
            if HAS_TIER1:
                u6 = _hash_u32_dev(w64, step, 0x7CF269D8)
                u7 = _hash_u32_dev(w64, step, 0x8D037AE9).to(tl.int64)
                r_t1 = (u6 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                m_s = tl.load(T1_MOM_SHARE_ptr)
                p_s = tl.load(T1_POST_SHARE_ptr)
                sel_mom = (T1_MOM_NKINDS > 0) & (r_t1 < m_s)
                sel_post = (~sel_mom) & (T1_N_POSTURES > 0) & (r_t1 < (m_s + p_s))
            sel_t1 = sel_mom | sel_post
            sel_fr = (~sel_t1) & fr_on & (r_fr < fr_s)
            sel_rv = (~sel_t1) & (~sel_fr) & rv_on & (r_mode < rv_s)
            sel_rev = (~sel_t1) & (~sel_fr) & rv_on & has_rev & (r_mode >= rv_s) & (r_mode < rv_plus_rev)
            is_hard = sel_fr | sel_rv | sel_rev

        frame_out = tl.full((), 0, tl.int32)
        bin_out = tl.full((), 0, tl.int32)
        max_ep_out = tl.full((), MAX_EP_STEPS, tl.int32)
        rv_tgt_out = tl.full((), -1, tl.int32)
        rev_tgt_out = tl.full((), -1, tl.int32)
        rev_lead_out = tl.full((), 0, tl.int32)

        if sel_mom:
            ks = (u2 % tl.maximum(T1_MOM_NKINDS, 1).to(tl.int64)).to(tl.int32)
            kind = tl.load(T1_MOM_KINDS_ptr + ks.to(tl.int64))
            k_lo = tl.load(T1_MOM_OFF_ptr + kind.to(tl.int64))
            k_hi = tl.load(T1_MOM_OFF_ptr + (kind + 1).to(tl.int64))
            k_cnt = tl.maximum(k_hi - k_lo, 1)
            m_idx = (k_lo + (u3 % k_cnt.to(tl.int64)).to(tl.int32)).to(tl.int64)
            mc = tl.load(T1_MOM_CLIP_ptr + m_idx).to(tl.int64)
            m_first = tl.load(T1_MOM_FIRST_ptr + m_idx)
            m_last = tl.load(T1_MOM_LAST_ptr + m_idx)
            # XMimic v6 ON_FLOOR (0-indexed kind 3): 50% late-end bias
            m_first = tl.where((kind == 3) & ((u4 & 1) == 1), tl.maximum(m_first, m_last - 49), m_first)
            m_span = tl.maximum(m_last - m_first + 1, 1)
            m_step = m_first + (u5 % m_span.to(tl.int64)).to(tl.int32)
            lead_span = tl.maximum(T1_LEAD_MAX - T1_LEAD_MIN + 1, 1)
            lead = T1_LEAD_MIN + (u7 % lead_span.to(tl.int64)).to(tl.int32)
            local_f = tl.maximum(m_step - lead, 0)
            c_start_m = tl.load(STARTS_ptr + mc)
            c_end_m = tl.load(CLIP_END_ptr + mc)
            frame_out = tl.minimum(c_start_m + local_f, tl.maximum(c_end_m - 1, c_start_m))
            bin_out = tl.load(CBOFF_ptr + mc) + (frame_out - c_start_m) // BIN_SIZE_C
        elif sel_post:
            p_id = (u2 % tl.maximum(T1_N_POSTURES, 1).to(tl.int64)).to(tl.int32)
            p_lo = tl.load(T1_POST_OFF_ptr + p_id.to(tl.int64))
            p_hi = tl.load(T1_POST_OFF_ptr + (p_id + 1).to(tl.int64))
            p_cnt = tl.maximum(p_hi - p_lo, 1)
            p_idx = (p_lo + (u3 % p_cnt.to(tl.int64)).to(tl.int32)).to(tl.int64)
            pc = tl.load(T1_POST_CLIP_ptr + p_idx).to(tl.int64)
            p_first = tl.load(T1_POST_FIRST_ptr + p_idx)
            p_last = tl.load(T1_POST_LAST_ptr + p_idx)
            p_span = tl.maximum(p_last - p_first + 1, 1)
            p_step = p_first + (u4 % p_span.to(tl.int64)).to(tl.int32)
            lead = (u5 % tl.maximum(T1_LEAD_MAX + 1, 1).to(tl.int64)).to(tl.int32)
            local_f = tl.maximum(p_step - lead, 0)
            c_start_p = tl.load(STARTS_ptr + pc)
            c_end_p = tl.load(CLIP_END_ptr + pc)
            frame_out = tl.minimum(c_start_p + local_f, tl.maximum(c_end_p - 1, c_start_p))
            bin_out = tl.load(CBOFF_ptr + pc) + (frame_out - c_start_p) // BIN_SIZE_C
        elif sel_fr:
            # Binary search over frontier_cdf [0 .. N_BINS - 1]
            u_f64 = ((u2.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)) * (1.0 - 1.0e-12)
            lo_b = tl.full((), 0, tl.int32)
            hi_b = tl.full((), N_BINS - 1, tl.int32)
            for _ in tl.static_range(0, FR_BS_ITERS):
                mid = (lo_b + hi_b) >> 1
                cdf_m = tl.load(FR_CDF_ptr + mid.to(tl.int64))
                lo_b = tl.where(cdf_m <= u_f64, tl.minimum(mid + 1, N_BINS - 1), lo_b)
                hi_b = tl.where(cdf_m <= u_f64, hi_b, mid)
            fr_bin = lo_b
            fr_clip = tl.load(BIN_CLIP_ptr + fr_bin.to(tl.int64)).to(tl.int64)
            b_lo = tl.load(BIN_START_ptr + fr_bin.to(tl.int64))
            vlen = tl.maximum(tl.load(BIN_VLEN_ptr + fr_bin.to(tl.int64)), 1)
            b_hi = b_lo + vlen
            fl_c = tl.load(FR_LO_F_ptr + fr_clip)
            fr_lo = tl.minimum(tl.maximum(b_lo, fl_c), tl.maximum(b_hi - 1, b_lo))
            fr_span = tl.maximum(b_hi - fr_lo, 1)
            foff = (u3 % fr_span.to(tl.int64)).to(tl.int32)
            frame_out = fr_lo + foff
            bin_out = fr_bin
        elif sel_rv:
            # Binary search over compact review_cdf [0 .. rv_len - 1] (L1-resident!)
            rv_len = tl.maximum(tl.load(RV_LEN_ptr), 1)
            u_f64 = ((u2.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)) * (1.0 - 1.0e-12)
            lo_i = tl.full((), 0, tl.int32)
            hi_i = rv_len - 1
            for _ in tl.static_range(0, RV_BS_ITERS):
                mid = (lo_i + hi_i) >> 1
                cdf_m = tl.load(RV_CDF_ptr + mid.to(tl.int64))
                lo_i = tl.where(cdf_m <= u_f64, tl.minimum(mid + 1, rv_len - 1), lo_i)
                hi_i = tl.where(cdf_m <= u_f64, hi_i, mid)
            picked = tl.load(RV_BINS_ptr + lo_i.to(tl.int64))
            rv_clip = tl.load(BIN_CLIP_ptr + picked.to(tl.int64)).to(tl.int64)
            r_head = (u3 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            rv_head = r_head < 0.5
            if rv_head:
                frame_out = tl.load(STARTS_ptr + rv_clip)
                bin_out = tl.load(CBOFF_ptr + rv_clip)
            else:
                prev_b = tl.maximum(picked - 1, 0)
                same_clip = tl.load(BIN_CLIP_ptr + prev_b.to(tl.int64)) == rv_clip.to(tl.int32)
                prev_vl = tl.load(BIN_VLEN_ptr + prev_b.to(tl.int64))
                r_pred = (u4 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                go_back = (r_pred < PRED_PROB) & same_clip & (prev_vl > 0)
                rv_b_mid = tl.where(go_back, prev_b, picked)
                rv_vl = tl.maximum(tl.load(BIN_VLEN_ptr + rv_b_mid.to(tl.int64)), 1)
                foff = (u5 % rv_vl.to(tl.int64)).to(tl.int32)
                f_mid = tl.load(BIN_START_ptr + rv_b_mid.to(tl.int64)) + foff
                tgt_end = tl.minimum(
                    tl.load(BIN_START_ptr + picked.to(tl.int64)) + BIN_SIZE_C * (1 + WINDOW_BINS),
                    tl.load(CLIP_END_ptr + rv_clip),
                )
                mid_ep = tl.minimum(tl.maximum(tgt_end - f_mid, BIN_SIZE_C), MAX_EP_STEPS)
                frame_out = f_mid
                bin_out = rv_b_mid
                max_ep_out = mid_ep
                rv_tgt_out = picked
        elif sel_rev:
            r_idx = tl.minimum((u2 % tl.maximum(rev_len, 1).to(tl.int64)).to(tl.int32), REV_TOPK - 1)
            rev_tgt = tl.load(REV_SET_ptr + r_idx.to(tl.int64))
            rev_clip = tl.load(BIN_CLIP_ptr + rev_tgt.to(tl.int64)).to(tl.int64)
            first_bin = tl.load(CBOFF_ptr + rev_clip)
            top = REV_MAX_LEAD + 1
            lo = tl.load(LO_ptr + rev_tgt.to(tl.int64))
            hi = tl.minimum(tl.load(HI_ptr + rev_tgt.to(tl.int64)), top)
            lead = tl.where((hi - lo) > 1, (lo + hi) >> 1, hi)
            lead = tl.minimum(tl.maximum(lead, 0), REV_MAX_LEAD)
            rev_sb = tl.maximum(rev_tgt - lead, first_bin)
            f_rev = tl.load(BIN_START_ptr + rev_sb.to(tl.int64))
            tgt_end = tl.minimum(
                tl.load(BIN_START_ptr + rev_tgt.to(tl.int64)) + BIN_SIZE_C * (1 + WINDOW_BINS),
                tl.load(CLIP_END_ptr + rev_clip),
            )
            rev_ep = tl.minimum(tl.maximum(tgt_end - f_rev, BIN_SIZE_C), MAX_EP_STEPS)
            frame_out = f_rev
            bin_out = rev_sb
            max_ep_out = rev_ep
            rev_tgt_out = rev_tgt
            rev_lead_out = rev_tgt - rev_sb
        else:
            c_idx = (u2 % N_CLUSTERS).to(tl.int64)
            c_sz = tl.load(C_SIZE_ptr + c_idx)
            c_off = tl.load(C_OFF_ptr + c_idx)
            off = (u3 % tl.maximum(c_sz, 1)).to(tl.int64)
            base_bin = tl.load(C_ORDER_ptr + c_off + off)
            vlen = tl.maximum(tl.load(BIN_VLEN_ptr + base_bin.to(tl.int64)), 1)
            foff = (u4 % vlen.to(tl.int64)).to(tl.int32)
            frame_out = tl.load(BIN_START_ptr + base_bin.to(tl.int64)) + foff
            bin_out = base_bin

        # Clamp strictly non-terminal (< clip_end)
        f_clip = tl.load(CLIP_ID_ptr + frame_out.to(tl.int64)).to(tl.int64)
        c_end = tl.load(CLIP_END_ptr + f_clip)
        c_start = tl.load(STARTS_ptr + f_clip)
        frame_out = tl.minimum(frame_out, tl.maximum(c_end - 1, c_start))
        at_start = frame_out == c_start

        tl.store(OUT_F_ptr + w64, frame_out)
        tl.store(OUT_B_ptr + w64, bin_out)
        tl.store(OUT_MEP_ptr + w64, max_ep_out)
        tl.store(OUT_ATS_ptr + w64, at_start.to(tl.uint8))
        tl.store(OUT_RVT_ptr + w64, rv_tgt_out)
        tl.store(OUT_REVT_ptr + w64, rev_tgt_out)
        tl.store(OUT_REVL_ptr + w64, rev_lead_out)
        tl.store(OUT_HARD_ptr + w64, is_hard.to(tl.uint8))

    # ========================================================================
    # K3.5: Bit-Exact 3-Pass IEEE-754 Radix Quantile + Fused Hazard Kernel
    # ========================================================================

    @triton.jit
    def _radix_q_hist_p1_kernel(
        VALS_ptr,
        MASK_ptr,
        HIST1_ptr,   # [2048] int32 (pre-zeroed)
        N_ELEMS,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        step = n_progs * BLOCK
        base = pid * BLOCK
        ones = tl.full((BLOCK,), 1, tl.int32)
        zero_cnt = tl.full((), 0, tl.int32)
        while base < N_ELEMS:
            offs = base + tl.arange(0, BLOCK)
            m = offs < N_ELEMS
            if HAS_MASK:
                m = m & (tl.load(MASK_ptr + offs, mask=m, other=0) != 0)
            x = tl.load(VALS_ptr + offs, mask=m, other=0.0).to(tl.float32)
            bits = x.to(tl.uint32, bitcast=True)
            smask = tl.where((bits & 0x80000000) != 0, tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32), tl.full((BLOCK,), 0x80000000, tl.uint32))
            key = bits ^ smask
            b1 = (key >> 21).to(tl.int32)
            is_z = m & (b1 == 1024)
            zero_cnt = zero_cnt + tl.sum(tl.where(is_z, 1, 0), axis=0)
            tl.atomic_add(HIST1_ptr + b1, ones, mask=m & (~is_z))
            base += step
        if zero_cnt > 0:
            tl.atomic_add(HIST1_ptr + 1024, zero_cnt)

    @triton.jit
    def _radix_q_scan_p1_kernel(
        HIST1_ptr,     # [2048] int32
        HIST2_LO_ptr,  # [2048] int32 (zeroed here)
        HIST2_HI_ptr,  # [2048] int32 (zeroed here)
        STATE_ptr,     # [10] int32: [total, p1_lo, rem1_lo, p1_hi, rem1_hi, ...]
        FRAC_ptr,      # [1] fp32
        Q_F64_ptr,     # [1] fp64
    ):
        idx = tl.arange(0, 2048)
        c = tl.load(HIST1_ptr + idx)
        z = tl.zeros((2048,), dtype=tl.int32)
        tl.store(HIST2_LO_ptr + idx, z)
        tl.store(HIST2_HI_ptr + idx, z)

        total = tl.sum(c, axis=0)
        cs = tl.cumsum(c, axis=0)
        q_f64 = tl.load(Q_F64_ptr)
        pos = q_f64 * tl.maximum((total - 1).to(tl.float64), 0.0)
        r_lo_f = tl.floor(pos)
        r_lo = tl.minimum(tl.maximum(r_lo_f.to(tl.int32), 0), tl.maximum(total - 1, 0))
        r_hi = tl.minimum(tl.maximum(tl.ceil(pos).to(tl.int32), 0), tl.maximum(total - 1, 0))
        frac = (pos - r_lo_f).to(tl.float32)

        b_lo = tl.min(tl.where(cs > r_lo, idx, 2047), axis=0)
        b_hi = tl.min(tl.where(cs > r_hi, idx, 2047), axis=0)
        pre_lo = tl.sum(tl.where(idx < b_lo, c, 0), axis=0)
        pre_hi = tl.sum(tl.where(idx < b_hi, c, 0), axis=0)

        tl.store(STATE_ptr + 0, total)
        tl.store(STATE_ptr + 1, b_lo)
        tl.store(STATE_ptr + 2, r_lo - pre_lo)
        tl.store(STATE_ptr + 3, b_hi)
        tl.store(STATE_ptr + 4, r_hi - pre_hi)
        tl.store(FRAC_ptr, frac)

    @triton.jit
    def _radix_q_hist_p2_kernel(
        VALS_ptr,
        MASK_ptr,
        STATE_ptr,
        HIST2_LO_ptr,
        HIST2_HI_ptr,
        N_ELEMS,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        total = tl.load(STATE_ptr + 0)
        if total <= 0:
            return
        p1_lo = tl.load(STATE_ptr + 1)
        p1_hi = tl.load(STATE_ptr + 3)
        diff = p1_hi != p1_lo

        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        step = n_progs * BLOCK
        base = pid * BLOCK
        ones = tl.full((BLOCK,), 1, tl.int32)
        z_lo = tl.full((), 0, tl.int32)
        z_hi = tl.full((), 0, tl.int32)
        while base < N_ELEMS:
            offs = base + tl.arange(0, BLOCK)
            m = offs < N_ELEMS
            if HAS_MASK:
                m = m & (tl.load(MASK_ptr + offs, mask=m, other=0) != 0)
            x = tl.load(VALS_ptr + offs, mask=m, other=0.0).to(tl.float32)
            bits = x.to(tl.uint32, bitcast=True)
            smask = tl.where((bits & 0x80000000) != 0, tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32), tl.full((BLOCK,), 0x80000000, tl.uint32))
            key = bits ^ smask
            b1 = (key >> 21).to(tl.int32)
            b2 = ((key >> 10) & 0x7FF).to(tl.int32)
            m_lo = m & (b1 == p1_lo)
            iz_lo = m_lo & (b2 == 0)
            z_lo = z_lo + tl.sum(tl.where(iz_lo, 1, 0), axis=0)
            tl.atomic_add(HIST2_LO_ptr + b2, ones, mask=m_lo & (~iz_lo))
            if diff:
                m_hi = m & (b1 == p1_hi)
                iz_hi = m_hi & (b2 == 0)
                z_hi = z_hi + tl.sum(tl.where(iz_hi, 1, 0), axis=0)
                tl.atomic_add(HIST2_HI_ptr + b2, ones, mask=m_hi & (~iz_hi))
            base += step
        if z_lo > 0:
            tl.atomic_add(HIST2_LO_ptr, z_lo)
        if diff & (z_hi > 0):
            tl.atomic_add(HIST2_HI_ptr, z_hi)

    @triton.jit
    def _radix_q_scan_p2_kernel(
        HIST2_LO_ptr,
        HIST2_HI_ptr,
        HIST3_LO_ptr,  # [1024] int32 (zeroed here)
        HIST3_HI_ptr,  # [1024] int32 (zeroed here)
        STATE_ptr,     # [10] int32
    ):
        idx1k = tl.arange(0, 1024)
        z1k = tl.zeros((1024,), dtype=tl.int32)
        tl.store(HIST3_LO_ptr + idx1k, z1k)
        tl.store(HIST3_HI_ptr + idx1k, z1k)

        total = tl.load(STATE_ptr + 0)
        if total <= 0:
            return
        p1_lo = tl.load(STATE_ptr + 1)
        rem1_lo = tl.load(STATE_ptr + 2)
        p1_hi = tl.load(STATE_ptr + 3)
        rem1_hi = tl.load(STATE_ptr + 4)

        idx = tl.arange(0, 2048)
        c_lo = tl.load(HIST2_LO_ptr + idx)
        cs_lo = tl.cumsum(c_lo, axis=0)
        p2_lo = tl.min(tl.where(cs_lo > rem1_lo, idx, 2047), axis=0)
        pre2_lo = tl.sum(tl.where(idx < p2_lo, c_lo, 0), axis=0)

        if p1_hi == p1_lo:
            p2_hi = tl.min(tl.where(cs_lo > rem1_hi, idx, 2047), axis=0)
            pre2_hi = tl.sum(tl.where(idx < p2_hi, c_lo, 0), axis=0)
        else:
            c_hi = tl.load(HIST2_HI_ptr + idx)
            cs_hi = tl.cumsum(c_hi, axis=0)
            p2_hi = tl.min(tl.where(cs_hi > rem1_hi, idx, 2047), axis=0)
            pre2_hi = tl.sum(tl.where(idx < p2_hi, c_hi, 0), axis=0)

        tl.store(STATE_ptr + 5, (p1_lo << 11) | p2_lo)
        tl.store(STATE_ptr + 6, rem1_lo - pre2_lo)
        tl.store(STATE_ptr + 7, (p1_hi << 11) | p2_hi)
        tl.store(STATE_ptr + 8, rem1_hi - pre2_hi)

    @triton.jit
    def _radix_q_hist_p3_kernel(
        VALS_ptr,
        MASK_ptr,
        STATE_ptr,
        HIST3_LO_ptr,
        HIST3_HI_ptr,
        N_ELEMS,
        HAS_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        total = tl.load(STATE_ptr + 0)
        if total <= 0:
            return
        pre22_lo = tl.load(STATE_ptr + 5)
        pre22_hi = tl.load(STATE_ptr + 7)
        diff = pre22_hi != pre22_lo

        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        step = n_progs * BLOCK
        base = pid * BLOCK
        ones = tl.full((BLOCK,), 1, tl.int32)
        z_lo = tl.full((), 0, tl.int32)
        z_hi = tl.full((), 0, tl.int32)
        while base < N_ELEMS:
            offs = base + tl.arange(0, BLOCK)
            m = offs < N_ELEMS
            if HAS_MASK:
                m = m & (tl.load(MASK_ptr + offs, mask=m, other=0) != 0)
            x = tl.load(VALS_ptr + offs, mask=m, other=0.0).to(tl.float32)
            bits = x.to(tl.uint32, bitcast=True)
            smask = tl.where((bits & 0x80000000) != 0, tl.full((BLOCK,), 0xFFFFFFFF, tl.uint32), tl.full((BLOCK,), 0x80000000, tl.uint32))
            key = bits ^ smask
            pre22 = (key >> 10).to(tl.int32)
            b3 = (key & 0x3FF).to(tl.int32)
            m_lo = m & (pre22 == pre22_lo)
            iz_lo = m_lo & (b3 == 0)
            z_lo = z_lo + tl.sum(tl.where(iz_lo, 1, 0), axis=0)
            tl.atomic_add(HIST3_LO_ptr + b3, ones, mask=m_lo & (~iz_lo))
            if diff:
                m_hi = m & (pre22 == pre22_hi)
                iz_hi = m_hi & (b3 == 0)
                z_hi = z_hi + tl.sum(tl.where(iz_hi, 1, 0), axis=0)
                tl.atomic_add(HIST3_HI_ptr + b3, ones, mask=m_hi & (~iz_hi))
            base += step
        if z_lo > 0:
            tl.atomic_add(HIST3_LO_ptr, z_lo)
        if diff & (z_hi > 0):
            tl.atomic_add(HIST3_HI_ptr, z_hi)

    @triton.jit
    def _radix_q_finish_p3_kernel(
        HIST1_ptr,     # [2048] int32 (re-zeroed here for next call!)
        HIST3_LO_ptr,  # [1024] int32
        HIST3_HI_ptr,  # [1024] int32
        STATE_ptr,     # [10] int32
        FRAC_ptr,      # [1] fp32
        OUT_Q_ptr,     # [1] fp32
    ):
        idx2k = tl.arange(0, 2048)
        tl.store(HIST1_ptr + idx2k, tl.zeros((2048,), dtype=tl.int32))

        total = tl.load(STATE_ptr + 0)
        if total <= 0:
            tl.store(OUT_Q_ptr, tl.full((), 0.0, tl.float32))
            return
        pre22_lo = tl.load(STATE_ptr + 5)
        rem2_lo = tl.load(STATE_ptr + 6)
        pre22_hi = tl.load(STATE_ptr + 7)
        rem2_hi = tl.load(STATE_ptr + 8)
        frac = tl.load(FRAC_ptr)

        idx = tl.arange(0, 1024)
        c_lo = tl.load(HIST3_LO_ptr + idx)
        cs_lo = tl.cumsum(c_lo, axis=0)
        p3_lo = tl.min(tl.where(cs_lo > rem2_lo, idx, 1023), axis=0)
        if pre22_hi == pre22_lo:
            p3_hi = tl.min(tl.where(cs_lo > rem2_hi, idx, 1023), axis=0)
        else:
            c_hi = tl.load(HIST3_HI_ptr + idx)
            cs_hi = tl.cumsum(c_hi, axis=0)
            p3_hi = tl.min(tl.where(cs_hi > rem2_hi, idx, 1023), axis=0)

        key_lo = (pre22_lo.to(tl.uint32) << 10) | p3_lo.to(tl.uint32)
        key_hi = (pre22_hi.to(tl.uint32) << 10) | p3_hi.to(tl.uint32)
        m_lo = tl.where((key_lo & 0x80000000) != 0, tl.full((), 0x80000000, tl.uint32), tl.full((), 0xFFFFFFFF, tl.uint32))
        m_hi = tl.where((key_hi & 0x80000000) != 0, tl.full((), 0x80000000, tl.uint32), tl.full((), 0xFFFFFFFF, tl.uint32))
        v_lo = (key_lo ^ m_lo).to(tl.float32, bitcast=True)
        v_hi = (key_hi ^ m_hi).to(tl.float32, bitcast=True)
        tl.store(OUT_Q_ptr, v_lo + frac * (v_hi - v_lo))

    @triton.jit
    def _curr_compute_hazard_kernel(
        FAILURES_ptr,
        VISITS_ptr,
        DEFICITS_ptr,
        NEAR_ptr,
        MBIN_ptr,
        MHAS_ptr,
        NONEMPTY_ptr,
        MEAN_DEF_ptr,   # [1] fp32
        OUT_HAZ_ptr,    # [N_BINS] fp32
        N_BINS,
        DEF_W,
        NM_W,
        SEV_POW,
        SEV_POW_IS_2: tl.constexpr,
        BIN_SIZE_F: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid * BLOCK + tl.arange(0, BLOCK)
        mb = b < N_BINS
        b64 = b.to(tl.int64)

        ne = tl.load(NONEMPTY_ptr + b64, mask=mb, other=0) != 0
        mbin = tl.load(MBIN_ptr + b64, mask=mb, other=0).to(tl.int64)
        mhas = tl.load(MHAS_ptr + b64, mask=mb, other=0.0)
        m_tw = mb & (mhas > 0.0)

        f = tl.load(FAILURES_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(FAILURES_ptr + mbin, mask=m_tw, other=0.0)
        v = tl.load(VISITS_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(VISITS_ptr + mbin, mask=m_tw, other=0.0)
        d = tl.load(DEFICITS_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(DEFICITS_ptr + mbin, mask=m_tw, other=0.0)
        nr = tl.load(NEAR_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(NEAR_ptr + mbin, mask=m_tw, other=0.0)

        mean_def = tl.load(MEAN_DEF_ptr)
        inv_bs = 1.0 / BIN_SIZE_F
        denom = v * inv_bs + 1.0
        h = f / denom
        excess = tl.maximum(d - mean_def * v, 0.0) / (v + BIN_SIZE_F)
        h = h + DEF_W * excess + NM_W * (nr * inv_bs) / denom
        if SEV_POW_IS_2:
            hp = h * h
        else:
            hp = tl.where(h > 0.0, tl.exp(tl.log(tl.maximum(h, 1.0e-38)) * SEV_POW), 0.0)
        h = tl.where(ne, hp, 0.0)
        tl.store(OUT_HAZ_ptr + b64, h, mask=mb)

    # ========================================================================
    # K3.6: Fused G1CudaFullLibraryExam Kernels (Zero Per-Step .nonzero()!)
    # ========================================================================

    @triton.jit
    def _exam_action_to_ctrl_kernel(
        F_CUR_ptr,
        END_CUR_ptr,
        A_TANH_ptr,
        REF_ptr,         # [N_FRAMES, 71] fp16/fp32
        ALPHA_ptr,       # [29] fp32
        Q0_ptr,          # [29] fp32
        CTRL_LO_ptr,     # [29] fp32
        CTRL_HI_ptr,     # [29] fp32
        PRIOR_C_ptr,     # [29] fp32
        OUT_F_NEXT_ptr,
        OUT_A_NM_ptr,
        OUT_CTRL_ptr,
        ACTION_RANGE,
        RESIDUAL_ACTION: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
    ):
        w = tl.program_id(0).to(tl.int64)
        f_cur = tl.load(F_CUR_ptr + w)
        e_cur = tl.load(END_CUR_ptr + w)
        f_next = tl.minimum(f_cur + 1, e_cur)
        tl.store(OUT_F_NEXT_ptr + w, f_next)

        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        a_nm = tl.load(A_TANH_ptr + w * 29 + o32, mask=m29, other=0.0).to(tl.float32) * ACTION_RANGE
        fn64 = f_next.to(tl.int64)
        if HAS_PRIOR:
            ref_qd = tl.load(REF_ptr + fn64 * 71 + 42 + o32, mask=m29, other=0.0).to(tl.float32)
            a_nm = a_nm + ref_qd * tl.load(PRIOR_C_ptr + o32, mask=m29, other=0.0)
        tl.store(OUT_A_NM_ptr + w * 29 + o32, a_nm, mask=m29)

        if RESIDUAL_ACTION:
            base_q = tl.load(REF_ptr + fn64 * 71 + 7 + o32, mask=m29, other=0.0).to(tl.float32)
        else:
            base_q = tl.load(Q0_ptr + o32, mask=m29, other=0.0)
        alpha = tl.load(ALPHA_ptr + o32, mask=m29, other=0.0)
        lo = tl.load(CTRL_LO_ptr + o32, mask=m29, other=-1.0e9)
        hi = tl.load(CTRL_HI_ptr + o32, mask=m29, other=1.0e9)
        ctrl = tl.minimum(tl.maximum(base_q + alpha * a_nm, lo), hi)
        tl.store(OUT_CTRL_ptr + w * 29 + o32, ctrl, mask=m29)

    @triton.jit
    def _exam_norm_act_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        POST_W_ptr,
        RES_ptr,
        OBS_MEAN_ptr,
        OBS_ISTD_ptr,
        Y_ptr,
        stride_x,
        stride_y,
        x_col_off,
        OBS_CLIP,
        D: tl.constexpr,
        EPS: tl.constexpr,
        POST_EPS: tl.constexpr,
        NORM_TYPE: tl.constexpr,     # 0=rms, 1=ln
        ACT_TYPE: tl.constexpr,      # 0=none, 1=silu, 2=relu, 3=elu
        HAS_POST_RMS: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        HAS_OBS_NORM: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * stride_x + x_col_off + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_OBS_NORM:
            mu = tl.load(OBS_MEAN_ptr + x_col_off + offs, mask=mask, other=0.0).to(tl.float32)
            istd = tl.load(OBS_ISTD_ptr + x_col_off + offs, mask=mask, other=1.0).to(tl.float32)
            x = tl.minimum(tl.maximum((x - mu) * istd, -OBS_CLIP), OBS_CLIP)
            x = tl.where(mask, x, 0.0)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if NORM_TYPE == 0:
            msq = tl.sum(x * x, axis=0) * (1.0 / D)
            y = x * tl.rsqrt(msq + EPS) * w
        else:
            mean = tl.sum(x, axis=0) * (1.0 / D)
            xc = tl.where(mask, x - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) * (1.0 / D)
            b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = xc * tl.rsqrt(var + EPS) * w + b
        if ACT_TYPE == 1:
            y = y * tl.sigmoid(y)
        elif ACT_TYPE == 2:
            y = tl.maximum(y, 0.0)
        elif ACT_TYPE == 3:
            y = tl.where(y > 0.0, y, tl.exp(tl.minimum(y, 0.0)) - 1.0)
        if HAS_RESIDUAL:
            res = tl.load(RES_ptr + row * stride_y + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + res
        if HAS_POST_RMS:
            pw = tl.load(POST_W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y_m = tl.where(mask, y, 0.0)
            msq2 = tl.sum(y_m * y_m, axis=0) * (1.0 / D)
            y = y_m * tl.rsqrt(msq2 + POST_EPS) * pw
        if OUT_BF16:
            tl.store(Y_ptr + row * stride_y + offs, y.to(tl.bfloat16), mask=mask)
        else:
            tl.store(Y_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _exam_goal_concat_emb_norm_kernel(
        AOBS_ptr,
        ZPRE_ptr,
        ZBIAS_ptr,
        NW_ptr,
        NB_ptr,
        OBS_MEAN_ptr,
        OBS_ISTD_ptr,
        OUT_ptr,
        stride_aobs,
        stride_z,
        stride_out,
        OBS_CLIP,
        PROP_DIM: tl.constexpr,
        ENC_DIM: tl.constexpr,
        TRUNK_DIM: tl.constexpr,
        EPS: tl.constexpr,
        NORM_TYPE: tl.constexpr,
        HAS_OBS_NORM: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m_all = offs < TRUNK_DIM
        m_prop = offs < PROP_DIM
        m_enc = (offs >= PROP_DIM) & m_all
        xp = tl.load(AOBS_ptr + row * stride_aobs + offs, mask=m_prop, other=0.0).to(tl.float32)
        if HAS_OBS_NORM:
            mu = tl.load(OBS_MEAN_ptr + offs, mask=m_prop, other=0.0).to(tl.float32)
            istd = tl.load(OBS_ISTD_ptr + offs, mask=m_prop, other=1.0).to(tl.float32)
            xp = tl.minimum(tl.maximum((xp - mu) * istd, -OBS_CLIP), OBS_CLIP)
        z_idx = offs - PROP_DIM
        zp = tl.load(ZPRE_ptr + row * stride_z + z_idx, mask=m_enc, other=0.0).to(tl.float32)
        zb = tl.load(ZBIAS_ptr + z_idx, mask=m_enc, other=0.0).to(tl.float32)
        zu = zp + zb
        e2 = tl.exp(-2.0 * tl.abs(zu))
        t_abs = (1.0 - e2) / (1.0 + e2)
        z = tl.where(zu >= 0.0, t_abs, -t_abs)
        if OUT_BF16:
            z = z.to(tl.bfloat16).to(tl.float32)
        x = tl.where(m_prop, xp, tl.where(m_enc, z, 0.0))
        nw = tl.load(NW_ptr + offs, mask=m_all, other=0.0).to(tl.float32)
        if NORM_TYPE == 0:
            msq = tl.sum(x * x, axis=0) * (1.0 / TRUNK_DIM)
            y = x * tl.rsqrt(msq + EPS) * nw
        else:
            mean = tl.sum(x, axis=0) * (1.0 / TRUNK_DIM)
            xc = tl.where(m_all, x - mean, 0.0)
            var = tl.sum(xc * xc, axis=0) * (1.0 / TRUNK_DIM)
            nb = tl.load(NB_ptr + offs, mask=m_all, other=0.0).to(tl.float32)
            y = xc * tl.rsqrt(var + EPS) * nw + nb
        if OUT_BF16:
            tl.store(OUT_ptr + row * stride_out + offs, y.to(tl.bfloat16), mask=m_all)
        else:
            tl.store(OUT_ptr + row * stride_out + offs, y, mask=m_all)

    @triton.jit
    def _exam_head_action_to_ctrl_kernel(
        F_CUR_ptr,
        END_CUR_ptr,
        RAW_MM_ptr,      # [W, 29] bf16/fp32 (h @ mean_w^T)
        MEAN_BIAS_ptr,   # [29] fp32
        REF_ptr,         # [N_FRAMES, 71] fp16/fp32
        ALPHA_ptr,       # [29] fp32
        Q0_ptr,          # [29] fp32
        CTRL_LO_ptr,     # [29] fp32
        CTRL_HI_ptr,     # [29] fp32
        PRIOR_C_ptr,     # [29] fp32
        OUT_F_NEXT_ptr,
        OUT_A_NM_ptr,
        OUT_CTRL_ptr,
        MEAN_SCALE,
        HEAD_BETA,
        ACTION_RANGE,
        RESIDUAL_ACTION: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
    ):
        w = tl.program_id(0).to(tl.int64)
        f_cur = tl.load(F_CUR_ptr + w)
        e_cur = tl.load(END_CUR_ptr + w)
        f_next = tl.minimum(f_cur + 1, e_cur)
        tl.store(OUT_F_NEXT_ptr + w, f_next)

        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        raw = tl.load(RAW_MM_ptr + w * 29 + o32, mask=m29, other=0.0).to(tl.float32)
        mb = tl.load(MEAN_BIAS_ptr + o32, mask=m29, other=0.0)
        mean = raw * MEAN_SCALE + mb
        if HEAD_BETA == 1.0:
            a_sq = mean
        else:
            e2 = tl.exp(-2.0 * tl.abs(mean))
            t_abs = (1.0 - e2) / (1.0 + e2)
            th = tl.where(mean >= 0.0, t_abs, -t_abs)
            if HEAD_BETA == 0.0:
                a_sq = th
            else:
                a_sq = (1.0 - HEAD_BETA) * th + HEAD_BETA * mean
        a_nm = a_sq * ACTION_RANGE
        fn64 = f_next.to(tl.int64)
        if HAS_PRIOR:
            ref_qd = tl.load(REF_ptr + fn64 * 71 + 42 + o32, mask=m29, other=0.0).to(tl.float32)
            a_nm = a_nm + ref_qd * tl.load(PRIOR_C_ptr + o32, mask=m29, other=0.0)
        tl.store(OUT_A_NM_ptr + w * 29 + o32, a_nm, mask=m29)

        if RESIDUAL_ACTION:
            base_q = tl.load(REF_ptr + fn64 * 71 + 7 + o32, mask=m29, other=0.0).to(tl.float32)
        else:
            base_q = tl.load(Q0_ptr + o32, mask=m29, other=0.0)
        alpha = tl.load(ALPHA_ptr + o32, mask=m29, other=0.0)
        lo = tl.load(CTRL_LO_ptr + o32, mask=m29, other=-1.0e9)
        hi = tl.load(CTRL_HI_ptr + o32, mask=m29, other=1.0e9)
        ctrl = tl.minimum(tl.maximum(base_q + alpha * a_nm, lo), hi)
        tl.store(OUT_CTRL_ptr + w * 29 + o32, ctrl, mask=m29)

    @triton.jit
    def _exam_step_bookkeeping_kernel(
        # Step counter on GPU [1] int32
        STEP_IDX_ptr,
        # Post-step physics & kinematics
        Q_N_ptr,          # [W, 36] fp32
        V_N_ptr,          # [W, 35] fp32
        WS_N_ptr,         # [W, 35] fp32
        A_NM_ptr,         # [W, 29] fp32
        XPOS_N_ptr,       # [W, 32, 3] fp32
        PROP_N_ptr,       # [W, 93] fp32
        ANC_N_ptr,        # [W, ANC_STRIDE] fp32 (anc6 at offset 3..9)
        GL_N_ptr,         # [W, GOAL_DIM] fp32/bf16
        REF_QP_ptr,       # [W, 36] fp32
        REF_BP_ptr,       # [W, 14, 3] fp32
        BM_LINK_IDS_ptr,  # [14] int32
        # Live slot state (updated in-place)
        F_CUR_ptr,        # [W] int32
        F_NEXT_ptr,       # [W] int32
        END_CUR_ptr,      # [W] int32
        SLOT_CLIP_ptr,    # [W] int32 (clip_id of slot)
        Q_CUR_ptr,        # [W, 36] fp32
        V_CUR_ptr,        # [W, 35] fp32
        WS_CUR_ptr,       # [W, 35] fp32
        PA_CUR_ptr,       # [W, 29] fp32
        AOBS_ptr,         # [W, AOBS_DIM] fp32 or bf16 (first H_HIST*93 IS obs_hist!)
        SPEAK_ptr,        # [W] fp32
        SDANGER_ptr,      # [W] fp32
        SBODY_ptr,        # [W] fp32
        SPF_ptr,          # [W] int64
        SFF_ptr,          # [W] int32
        SORI_ptr,         # [W] int32 (SO(3) root orientation exceedance step counter)
        DONE_ptr,         # [W] uint8
        ACTIVE_ptr,       # [W] uint8
        # BONES geometry + bin_peak
        CLIP_ID_ptr,
        STARTS_ptr,
        CBOFF_ptr,
        BIN_PEAK_I32_ptr, # [N_BINS] int32 view of non-negative fp32 bin_peak!
        # Carry bank coordination
        CAP_BIN_ptr,      # [W] int32 (-1 if inactive)
        CARRY_WIN_ptr,    # [CARRY_SLOTS] int32
        # Checkpoint ring for OracleStatePool
        CK_Q_ptr,         # [W, CK_SLOTS, 36] fp32
        CK_V_ptr,         # [W, CK_SLOTS, 35] fp32
        CK_PA_ptr,        # [W, CK_SLOTS, 29] fp32
        CK_F_ptr,         # [W, CK_SLOTS] int32
        CK_CLIP_ptr,      # [W, CK_SLOTS] int32
        CK_VALID_ptr,     # [W, CK_SLOTS] uint8
        CK_HIST_ptr,      # [W, CK_SLOTS, H_HIST*93] fp16
        # OracleStatePool atomic push outputs
        POOL_EPTR_ptr,
        POOL_EDELTA_ptr,
        POOL_HPTR_ptr,
        POOL_HDELTA_ptr,
        POOL_Q_ptr,
        POOL_V_ptr,
        POOL_PA_ptr,
        POOL_F_ptr,
        POOL_CLIP_ptr,
        POOL_HARD_ptr,
        POOL_HHIST_ptr,
        POOL_HIST_ptr,
        EX_HARD_CNT_ptr,  # [1] int32
        EX_CARRY_CNT_ptr, # [1] int32
        ROUND_SEED_ptr,   # [1] int32
        ORACLE_CARRY_PROB,
        ORACLE_LEAD_MIN,
        ORACLE_LEAD_MAX,
        # Compile-time constants
        H_HIST: tl.constexpr,
        HIST_DIM: tl.constexpr,
        OBS_ORI_HIST: tl.constexpr,
        GOAL_DIM: tl.constexpr,
        AOBS_DIM: tl.constexpr,
        ANC_STRIDE: tl.constexpr,
        BODY_EVERY: tl.constexpr,
        CK_STRIDE: tl.constexpr,
        CK_SLOTS: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        CARRY_MASK: tl.constexpr,
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        HAS_ORACLE: tl.constexpr,
        USE_ORACLE_HIST: tl.constexpr,
        COPY_GOAL: tl.constexpr,
        TRACK_ORI_BAD: tl.constexpr,
        COS_HALF_ORI: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        active = tl.load(ACTIVE_ptr + w64) != 0
        done_old = tl.load(DONE_ptr + w64) != 0
        if (not active) | done_old:
            if HAS_CARRY:
                tl.store(CAP_BIN_ptr + w64, tl.full((), -1, tl.int32))
            return

        step = tl.load(STEP_IDX_ptr)

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        qn = tl.load(Q_N_ptr + w64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        vn = tl.load(V_N_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        wsn = tl.load(WS_N_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        anm = tl.load(A_NM_ptr + w64 * 29 + o32, mask=m29, other=0.0).to(tl.float32)

        q_bad = tl.sum(tl.where(m36, (~((qn == qn) & (tl.abs(qn) < 1.0e38))).to(tl.int32), 0), axis=0)
        v_bad = tl.sum(tl.where(m35, (~((vn == vn) & (tl.abs(vn) < 1.0e38))).to(tl.int32), 0), axis=0)
        nonfin = (q_bad + v_bad) != 0

        # Scalar root components for exact termination margin
        qz = tl.load(Q_N_ptr + w64 * 36 + 2)
        qx = tl.load(Q_N_ptr + w64 * 36 + 3)
        qy = tl.load(Q_N_ptr + w64 * 36 + 4)
        rqz = tl.load(REF_QP_ptr + w64 * 36 + 2)
        rqx = tl.load(REF_QP_ptr + w64 * 36 + 3)
        rqy = tl.load(REF_QP_ptr + w64 * 36 + 4)

        dz = tl.abs(rqz - qz)
        rzz_sim = 1.0 - 2.0 * (qx * qx + qy * qy)
        rzz_ref = 1.0 - 2.0 * (rqx * rqx + rqy * rqy)
        dtilt = tl.abs(rzz_ref - rzz_sim)
        m_raw = tl.maximum(dz * 4.0, dtilt * 1.25)
        m = tl.where(nonfin, 1.0, m_raw)
        m_c = tl.minimum(tl.maximum(m, 0.0), 1.0)
        fell_now = (m > 1.0) | nonfin
        m_danger = tl.where(fell_now, tl.maximum(m, 1.0), m)

        f_cur = tl.load(F_CUR_ptr + w64)
        f_next = tl.load(F_NEXT_ptr + w64)
        end_cur = tl.load(END_CUR_ptr + w64)

        sp_old = tl.load(SPEAK_ptr + w64)
        if m_c > sp_old:
            tl.store(SPF_ptr + w64, f_next.to(tl.int64))
            tl.store(SPEAK_ptr + w64, m_c)
        sd_old = tl.load(SDANGER_ptr + w64)
        if m_danger > sd_old:
            tl.store(SDANGER_ptr + w64, m_danger)
        sff_old = tl.load(SFF_ptr + w64)
        if fell_now & (sff_old < 0):
            tl.store(SFF_ptr + w64, f_next)

        if TRACK_ORI_BAD:
            qzz_o = tl.load(Q_N_ptr + w64 * 36 + 5)
            qw_o = tl.load(Q_N_ptr + w64 * 36 + 6)
            rqzz_o = tl.load(REF_QP_ptr + w64 * 36 + 5)
            rqw_o = tl.load(REF_QP_ptr + w64 * 36 + 6)
            q_dot = tl.abs(qx * rqx + qy * rqy + qzz_o * rqzz_o + qw_o * rqw_o)
            nq_o = tl.sqrt(tl.maximum(qx * qx + qy * qy + qzz_o * qzz_o + qw_o * qw_o, 1.0e-12))
            nrq_o = tl.sqrt(tl.maximum(rqx * rqx + rqy * rqy + rqzz_o * rqzz_o + rqw_o * rqw_o, 1.0e-12))
            ori_bad_now = nonfin | ((q_dot / (nq_o * nrq_o)) < COS_HALF_ORI)
            if ori_bad_now:
                tl.store(SORI_ptr + w64, tl.load(SORI_ptr + w64) + 1)

        # Anchored 14-body RMS position error every BODY_EVERY steps (exact in-register!)
        if (step % BODY_EVERY) == 0:
            if nonfin:
                berr = tl.full((), 1.0, tl.float32)
            else:
                px = tl.load(Q_N_ptr + w64 * 36 + 0)
                py = tl.load(Q_N_ptr + w64 * 36 + 1)
                qzz = tl.load(Q_N_ptr + w64 * 36 + 5)
                qw = tl.load(Q_N_ptr + w64 * 36 + 6)
                fx = 1.0 - 2.0 * (qy * qy + qzz * qzz)
                fy = 2.0 * (qx * qy + qw * qzz)
                inv_n1 = 1.0 / tl.sqrt(fx * fx + fy * fy + 1.0e-9)
                c1 = fx * inv_n1
                s1 = fy * inv_n1

                rpx = tl.load(REF_QP_ptr + w64 * 36 + 0)
                rpy = tl.load(REF_QP_ptr + w64 * 36 + 1)
                rqzz = tl.load(REF_QP_ptr + w64 * 36 + 5)
                rqw = tl.load(REF_QP_ptr + w64 * 36 + 6)
                rfx = 1.0 - 2.0 * (rqy * rqy + rqzz * rqzz)
                rfy = 2.0 * (rqx * rqy + rqw * rqzz)
                inv_n2 = 1.0 / tl.sqrt(rfx * rfx + rfy * rfy + 1.0e-9)
                c2 = rfx * inv_n2
                s2 = rfy * inv_n2

                cd = c1 * c2 + s1 * s2
                sd = s1 * c2 - c1 * s2

                o16 = tl.arange(0, 16)
                m14 = o16 < 14
                lids = tl.load(BM_LINK_IDS_ptr + o16, mask=m14, other=0).to(tl.int64)
                xp_base = w64 * 96 + lids * 3
                xp_x = tl.load(XPOS_N_ptr + xp_base + 0, mask=m14, other=0.0)
                xp_y = tl.load(XPOS_N_ptr + xp_base + 1, mask=m14, other=0.0)
                xp_z = tl.load(XPOS_N_ptr + xp_base + 2, mask=m14, other=0.0)

                rb_base = w64 * 42 + o16.to(tl.int64) * 3
                rb_x = tl.load(REF_BP_ptr + rb_base + 0, mask=m14, other=0.0) - rpx
                rb_y = tl.load(REF_BP_ptr + rb_base + 1, mask=m14, other=0.0) - rpy
                rb_z = tl.load(REF_BP_ptr + rb_base + 2, mask=m14, other=0.0)  # rel_z + rp_z = rb_z_orig!
                ex = (cd * rb_x - sd * rb_y + px) - xp_x
                ey = (sd * rb_x + cd * rb_y + py) - xp_y
                ez = rb_z - xp_z
                sq_sum = tl.sum(tl.where(m14, ex * ex + ey * ey + ez * ez, 0.0), axis=0)
                berr = tl.sqrt(sq_sum * (1.0 / 14.0))
            sb_old = tl.load(SBODY_ptr + w64)
            if berr > sb_old:
                tl.store(SBODY_ptr + w64, berr)

        # Bin peak update (exact non-negative FP32 atomic max via int32 bitcast!)
        c_cur = tl.load(CLIP_ID_ptr + f_cur.to(tl.int64)).to(tl.int64)
        c_next = tl.load(CLIP_ID_ptr + f_next.to(tl.int64)).to(tl.int64)
        b_cur = tl.load(CBOFF_ptr + c_cur) + (f_cur - tl.load(STARTS_ptr + c_cur)) // BIN_SIZE_C
        b_next = tl.load(CBOFF_ptr + c_next) + (f_next - tl.load(STARTS_ptr + c_next)) // BIN_SIZE_C
        tl.atomic_max(BIN_PEAK_I32_ptr + b_next.to(tl.int64), m_c.to(tl.int32, bitcast=True))

        end_now = f_next >= end_cur
        cap_bin = (b_next != b_cur) & (~fell_now) & (~end_now)
        if HAS_CARRY:
            tl.store(CAP_BIN_ptr + w64, tl.where(cap_bin, b_next, -1))
            if cap_bin:
                tl.atomic_max(CARRY_WIN_ptr + (b_next & CARRY_MASK).to(tl.int64), w)

        # Zero-sync pre-failure checkpoint push directly into OracleStatePool on fall!
        clip_w = tl.load(SLOT_CLIP_ptr + w64)
        h_off: tl.constexpr = H_HIST * HIST_DIM
        if HAS_ORACLE:
            if fell_now:
                hptr_base = tl.load(POOL_HPTR_ptr)
                has_win = tl.full((), 0, tl.int1)
                best_fb_age = tl.full((), -1, tl.int32)
                best_fb_s = tl.full((), 0, tl.int32)
                for s in tl.static_range(0, CK_SLOTS):
                    ck_idx = w64 * CK_SLOTS + s
                    ck_v = tl.load(CK_VALID_ptr + ck_idx) != 0
                    ck_c = tl.load(CK_CLIP_ptr + ck_idx)
                    ck_f = tl.load(CK_F_ptr + ck_idx)
                    age = f_next - ck_f
                    ok = ck_v & (ck_c == clip_w) & (age >= 1)
                    in_w = ok & (age >= ORACLE_LEAD_MIN) & (age <= ORACLE_LEAD_MAX)
                    has_win = has_win | in_w
                    better_fb = ok & (age > best_fb_age)
                    best_fb_age = tl.where(better_fb, age, best_fb_age)
                    best_fb_s = tl.where(better_fb, s, best_fb_s)

                for s in tl.static_range(0, CK_SLOTS):
                    ck_idx = w64 * CK_SLOTS + s
                    ck_v = tl.load(CK_VALID_ptr + ck_idx) != 0
                    ck_c = tl.load(CK_CLIP_ptr + ck_idx)
                    ck_f = tl.load(CK_F_ptr + ck_idx)
                    age = f_next - ck_f
                    ok = ck_v & (ck_c == clip_w) & (age >= 1)
                    in_w = ok & (age >= ORACLE_LEAD_MIN) & (age <= ORACLE_LEAD_MAX)
                    sel = tl.where(has_win, in_w, (best_fb_age >= 0) & (s == best_fb_s))
                    if sel:
                        ticket = tl.atomic_add(POOL_HDELTA_ptr, 1).to(tl.int64)
                        dst = EASY_CAP + ((hptr_base + ticket) % HARD_CAP)
                        tl.store(POOL_Q_ptr + dst * 36 + o64, tl.load(CK_Q_ptr + ck_idx * 36 + o64, mask=m36, other=0.0), mask=m36)
                        tl.store(POOL_V_ptr + dst * 35 + o64, tl.load(CK_V_ptr + ck_idx * 35 + o64, mask=m35, other=0.0).to(POOL_V_ptr.dtype.element_ty), mask=m35)
                        tl.store(POOL_PA_ptr + dst * 29 + o32, tl.load(CK_PA_ptr + ck_idx * 29 + o32, mask=m29, other=0.0).to(POOL_PA_ptr.dtype.element_ty), mask=m29)
                        tl.store(POOL_F_ptr + dst, ck_f)
                        tl.store(POOL_CLIP_ptr + dst, ck_c)
                        tl.store(POOL_HARD_ptr + dst, tl.full((), 1, tl.uint8))
                        tl.store(POOL_HHIST_ptr + dst, tl.full((), 1 if USE_ORACLE_HIST else 0, tl.uint8))
                        if USE_ORACLE_HIST:
                            src_h = ck_idx * h_off
                            dst_h = dst * h_off
                            for off in tl.static_range(0, h_off, BLOCK_G):
                                idx = off + tl.arange(0, BLOCK_G)
                                mh = idx < h_off
                                tl.store(POOL_HIST_ptr + dst_h + idx, tl.load(CK_HIST_ptr + src_h + idx, mask=mh, other=0.0), mask=mh)
                        tl.atomic_add(EX_HARD_CNT_ptr, 1)

        done_new = fell_now | end_now
        tl.store(DONE_ptr + w64, done_new.to(tl.uint8))

        # Update live state
        rq_vec = tl.load(REF_QP_ptr + w64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        q_save = tl.where(nonfin, rq_vec, qn)
        v_save = tl.where(nonfin, 0.0, vn)
        ws_save = tl.where(nonfin, 0.0, wsn)
        tl.store(Q_CUR_ptr + w64 * 36 + o64, q_save, mask=m36)
        tl.store(V_CUR_ptr + w64 * 35 + o64, v_save, mask=m35)
        tl.store(WS_CUR_ptr + w64 * 35 + o64, ws_save, mask=m35)
        tl.store(PA_CUR_ptr + w64 * 29 + o32, anm, mask=m29)
        tl.store(F_CUR_ptr + w64, f_next)

        # In-place shift obs_hist directly inside AOBS_ptr (ZERO 55MB clone, ZERO 61MB copy!)
        o128 = tl.arange(0, 128)
        m93 = o128 < 93
        m_hd = o128 < HIST_DIM
        aobs_base = w64 * AOBS_DIM
        for j in tl.static_range(0, H_HIST - 1):
            h_next = tl.load(AOBS_ptr + aobs_base + (j + 1) * HIST_DIM + o128, mask=m_hd, other=0.0)
            tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + o128, h_next, mask=m_hd)
        p_new = tl.load(PROP_N_ptr + w64 * 93 + o128, mask=m93, other=0.0).to(AOBS_ptr.dtype.element_ty)
        tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + o128, p_new, mask=m93)

        o8 = tl.arange(0, 8)
        m6 = o8 < 6
        anc6 = tl.load(ANC_N_ptr + w64 * ANC_STRIDE + 3 + o8, mask=m6, other=0.0).to(AOBS_ptr.dtype.element_ty)
        if OBS_ORI_HIST:
            tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + 93 + o8, anc6, mask=m6)
        else:
            tl.store(AOBS_ptr + aobs_base + h_off + o8, anc6, mask=m6)
        g_off_rel: tl.constexpr = AOBS_DIM - GOAL_DIM

        if COPY_GOAL:
            g_base = aobs_base + g_off_rel
            for off in tl.static_range(0, GOAL_DIM, BLOCK_G):
                idx = off + tl.arange(0, BLOCK_G)
                mg = idx < GOAL_DIM
                gv = tl.load(GL_N_ptr + w64 * GOAL_DIM + idx, mask=mg, other=0.0).to(AOBS_ptr.dtype.element_ty)
                tl.store(AOBS_ptr + g_base + idx, gv, mask=mg)

        # Zero-sync subsampled carried-state push into OracleStatePool (reads post-step shifted hist!)
        if HAS_ORACLE:
            r_seed = tl.load(ROUND_SEED_ptr).to(tl.int64)
            u = _hash_u32_dev(w64, step.to(tl.int64), r_seed)
            u_f = (u & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            need_carry_push = cap_bin & (u_f < ORACLE_CARRY_PROB)
            need_ckpt_write = (((step + 1) % CK_STRIDE) == 0) & (~done_new)
            if need_carry_push | need_ckpt_write:
                tl.debug_barrier()

            if need_carry_push:
                eptr_base = tl.load(POOL_EPTR_ptr)
                ticket = tl.atomic_add(POOL_EDELTA_ptr, 1).to(tl.int64)
                dst = (eptr_base + ticket) % EASY_CAP
                tl.store(POOL_Q_ptr + dst * 36 + o64, q_save, mask=m36)
                tl.store(POOL_V_ptr + dst * 35 + o64, v_save.to(POOL_V_ptr.dtype.element_ty), mask=m35)
                tl.store(POOL_PA_ptr + dst * 29 + o32, anm.to(POOL_PA_ptr.dtype.element_ty), mask=m29)
                tl.store(POOL_F_ptr + dst, f_next)
                tl.store(POOL_CLIP_ptr + dst, clip_w)
                tl.store(POOL_HARD_ptr + dst, tl.full((), 0, tl.uint8))
                tl.store(POOL_HHIST_ptr + dst, tl.full((), 1 if USE_ORACLE_HIST else 0, tl.uint8))
                if USE_ORACLE_HIST:
                    dst_h = dst * h_off
                    for off in tl.static_range(0, h_off, BLOCK_G):
                        idx = off + tl.arange(0, BLOCK_G)
                        mh = idx < h_off
                        hv = tl.load(AOBS_ptr + aobs_base + idx, mask=mh, other=0.0).to(tl.float32)
                        hv = tl.minimum(tl.maximum(hv, -65000.0), 65000.0).to(tl.float16)
                        tl.store(POOL_HIST_ptr + dst_h + idx, hv, mask=mh)
                tl.atomic_add(EX_CARRY_CNT_ptr, 1)

            if need_ckpt_write:
                ck_s = ((step + 1) // CK_STRIDE) % CK_SLOTS
                ck_idx = w64 * CK_SLOTS + ck_s.to(tl.int64)
                tl.store(CK_Q_ptr + ck_idx * 36 + o64, q_save, mask=m36)
                tl.store(CK_V_ptr + ck_idx * 35 + o64, v_save, mask=m35)
                tl.store(CK_PA_ptr + ck_idx * 29 + o32, anm, mask=m29)
                tl.store(CK_F_ptr + ck_idx, f_next)
                tl.store(CK_CLIP_ptr + ck_idx, clip_w)
                tl.store(CK_VALID_ptr + ck_idx, tl.full((), 1, tl.uint8))
                if USE_ORACLE_HIST:
                    dst_ck = ck_idx * h_off
                    for off in tl.static_range(0, h_off, BLOCK_G):
                        idx = off + tl.arange(0, BLOCK_G)
                        mh = idx < h_off
                        hv = tl.load(AOBS_ptr + aobs_base + idx, mask=mh, other=0.0).to(tl.float32)
                        hv = tl.minimum(tl.maximum(hv, -65000.0), 65000.0).to(tl.float16)
                        tl.store(CK_HIST_ptr + dst_ck + idx, hv, mask=mh)

    @triton.jit
    def _exam_carry_commit_kernel(
        CAP_BIN_ptr,
        CARRY_WIN_ptr,
        Q_N_ptr,
        V_N_ptr,
        A_NM_ptr,
        F_NEXT_ptr,
        CB_P_ptr,
        CB_STATE_ptr,
        CB_F_ptr,
        CB_B_ptr,
        CARRY_MASK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        b = tl.load(CAP_BIN_ptr + w64)
        if b < 0:
            return
        slot = (b & CARRY_MASK).to(tl.int64)
        if tl.load(CARRY_WIN_ptr + slot) != w:
            return
        o64 = tl.arange(0, 64)
        m3 = o64 < 3
        m33 = o64 < 33
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        tl.store(CB_P_ptr + slot * 3 + o64, tl.load(Q_N_ptr + w64 * 36 + o64, mask=m3, other=0.0), mask=m3)
        st_base = slot * 97
        tl.store(CB_STATE_ptr + st_base + o64, tl.load(Q_N_ptr + w64 * 36 + 3 + o64, mask=m33, other=0.0).to(tl.float16), mask=m33)
        tl.store(CB_STATE_ptr + st_base + 33 + o64, tl.load(V_N_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float16), mask=m35)
        tl.store(CB_STATE_ptr + st_base + 68 + o32, tl.load(A_NM_ptr + w64 * 29 + o32, mask=m29, other=0.0).to(tl.float16), mask=m29)
        tl.store(CB_F_ptr + slot, tl.load(F_NEXT_ptr + w64))
        tl.store(CB_B_ptr + slot, b)
        # Reset carry winner slot right after committing so zero full-array clear is needed next step!
        tl.store(CARRY_WIN_ptr + slot, tl.full((), -1, tl.int32))

    @triton.jit
    def _exam_step_commit_kernel(
        STEP_IDX_ptr,
        EASY_DELTA_ptr,
        HARD_DELTA_ptr,
        EASY_PTR_ptr,
        EASY_CNT_ptr,
        EASY_TOT_ptr,
        HARD_PTR_ptr,
        HARD_CNT_ptr,
        HARD_TOT_ptr,
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
        HAS_ORACLE: tl.constexpr,
    ):
        tl.store(STEP_IDX_ptr, tl.load(STEP_IDX_ptr) + 1)
        if HAS_ORACLE:
            dn_e = tl.load(EASY_DELTA_ptr).to(tl.int64)
            dn_h = tl.load(HARD_DELTA_ptr).to(tl.int64)
            if dn_e > 0:
                tl.store(EASY_PTR_ptr, (tl.load(EASY_PTR_ptr) + dn_e) % EASY_CAP)
                tl.store(EASY_CNT_ptr, tl.minimum(tl.load(EASY_CNT_ptr) + dn_e, EASY_CAP))
                tl.store(EASY_TOT_ptr, tl.load(EASY_TOT_ptr) + dn_e)
                tl.store(EASY_DELTA_ptr, tl.full((), 0, tl.int32))
            if dn_h > 0:
                tl.store(HARD_PTR_ptr, (tl.load(HARD_PTR_ptr) + dn_h) % HARD_CAP)
                tl.store(HARD_CNT_ptr, tl.minimum(tl.load(HARD_CNT_ptr) + dn_h, HARD_CAP))
                tl.store(HARD_TOT_ptr, tl.load(HARD_TOT_ptr) + dn_h)
                tl.store(HARD_DELTA_ptr, tl.full((), 0, tl.int32))

    @triton.jit
    def _exam_collect_fin_kernel(
        FIN_ptr,           # [N_FIN] int64 slot indices
        SLOT_CLIP_ptr,     # [W] int32 clip ids
        SPEAK_ptr,         # [W] fp32 (>= 0)
        SDANGER_ptr,       # [W] fp32 (>= 0)
        SBODY_ptr,         # [W] fp32 (>= 0)
        SFF_ptr,           # [W] int32 (-1 if passed)
        SORI_ptr,          # [W] int32 SO(3) exceedance steps
        CLIP_RISK_I32_ptr, # [N_CLIPS] int32 view of non-negative fp32
        CLIP_DANG_I32_ptr, # [N_CLIPS] int32 view of non-negative fp32
        CLIP_BODY_I32_ptr, # [N_CLIPS] int32 view of non-negative fp32
        FF_MIN_ptr,        # [N_CLIPS] int32
        CLIP_ORI_BAD_ptr,  # [N_CLIPS] int32
        N_FIN,
        TRACK_ORI_BAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_FIN
        idx = tl.load(FIN_ptr + offs, mask=m, other=0).to(tl.int64)
        c = tl.load(SLOT_CLIP_ptr + idx, mask=m, other=0).to(tl.int64)
        sp = tl.maximum(tl.load(SPEAK_ptr + idx, mask=m, other=0.0), 0.0)
        sd = tl.maximum(tl.load(SDANGER_ptr + idx, mask=m, other=0.0), 0.0)
        sb = tl.maximum(tl.load(SBODY_ptr + idx, mask=m, other=0.0), 0.0)
        ff = tl.load(SFF_ptr + idx, mask=m, other=-1)
        tl.atomic_max(CLIP_RISK_I32_ptr + c, sp.to(tl.int32, bitcast=True), mask=m)
        tl.atomic_max(CLIP_DANG_I32_ptr + c, sd.to(tl.int32, bitcast=True), mask=m)
        tl.atomic_max(CLIP_BODY_I32_ptr + c, sb.to(tl.int32, bitcast=True), mask=m)
        tl.atomic_min(FF_MIN_ptr + c, ff, mask=m & (ff >= 0))
        if TRACK_ORI_BAD:
            sori = tl.load(SORI_ptr + idx, mask=m, other=0)
            tl.atomic_add(CLIP_ORI_BAD_ptr + c, sori, mask=m & (sori > 0))

    @triton.jit
    def _exam_peak_frame_fin_kernel(
        FIN_ptr,           # [N_FIN] int64 slot indices
        SLOT_CLIP_ptr,     # [W] int32 clip ids
        SPEAK_ptr,         # [W] fp32
        SPF_ptr,           # [W] int64
        CLIP_RISK_ptr,     # [N_CLIPS] fp32
        PEAK_FRAME_ptr,    # [N_CLIPS] int64
        N_FIN,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_FIN
        idx = tl.load(FIN_ptr + offs, mask=m, other=0).to(tl.int64)
        c = tl.load(SLOT_CLIP_ptr + idx, mask=m, other=0).to(tl.int64)
        sp = tl.load(SPEAK_ptr + idx, mask=m, other=0.0)
        cr = tl.load(CLIP_RISK_ptr + c, mask=m, other=0.0)
        pf = tl.load(SPF_ptr + idx, mask=m, other=0)
        tl.store(PEAK_FRAME_ptr + c, pf, mask=m & (sp >= cr))

    @triton.jit
    def _exam_refill_scatter_kernel(
        IDS_ptr,          # [TAKE] int64 destination slot ids (unused if DIRECT_SEQ=1)
        F0_ptr,           # [TAKE] int32 start frames
        END0_ptr,         # [TAKE] int32 end frames
        CLIP0_ptr,        # [TAKE] int32 clip ids
        Q0_ptr,           # [TAKE, 36] fp32
        V0_ptr,           # [TAKE, 35] fp32
        PROP0_ptr,        # [TAKE, 93] fp32
        ANC0_ptr,         # [TAKE, ANC_STRIDE] fp32 (anc6 at offset 3..9)
        GL0_ptr,          # [TAKE, GOAL_DIM] fp32/bf16
        # Destination live slot buffers
        F_CUR_ptr,
        END_CUR_ptr,
        SLOT_CLIP_ptr,
        Q_CUR_ptr,
        V_CUR_ptr,
        WS_CUR_ptr,
        PA_CUR_ptr,
        AOBS_ptr,
        SPEAK_ptr,
        SDANGER_ptr,
        SBODY_ptr,
        SPF_ptr,
        SFF_ptr,
        SORI_ptr,
        DONE_ptr,
        # Optional Oracle checkpoint ring buffers
        CK_Q_ptr,
        CK_V_ptr,
        CK_PA_ptr,
        CK_F_ptr,
        CK_CLIP_ptr,
        CK_VALID_ptr,
        CK_HIST_ptr,
        H_HIST: tl.constexpr,
        HIST_DIM: tl.constexpr,
        OBS_ORI_HIST: tl.constexpr,
        GOAL_DIM: tl.constexpr,
        AOBS_DIM: tl.constexpr,
        ANC_STRIDE: tl.constexpr,
        CK_SLOTS: tl.constexpr,
        HAS_ORACLE: tl.constexpr,
        USE_ORACLE_HIST: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64)
        dst = tl.load(IDS_ptr + i).to(tl.int64)

        f0 = tl.load(F0_ptr + i)
        e0 = tl.load(END0_ptr + i)
        c0 = tl.load(CLIP0_ptr + i)
        tl.store(F_CUR_ptr + dst, f0)
        tl.store(END_CUR_ptr + dst, e0)
        tl.store(SLOT_CLIP_ptr + dst, c0)
        tl.store(SPEAK_ptr + dst, tl.full((), 0.0, tl.float32))
        tl.store(SDANGER_ptr + dst, tl.full((), 0.0, tl.float32))
        tl.store(SBODY_ptr + dst, tl.full((), 0.0, tl.float32))
        tl.store(SPF_ptr + dst, f0.to(tl.int64))
        tl.store(SFF_ptr + dst, tl.full((), -1, tl.int32))
        tl.store(SORI_ptr + dst, tl.full((), 0, tl.int32))
        tl.store(DONE_ptr + dst, tl.full((), 0, tl.uint8))

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        q0 = tl.load(Q0_ptr + i * 36 + o64, mask=m36, other=0.0)
        v0 = tl.load(V0_ptr + i * 35 + o64, mask=m35, other=0.0)
        z35 = tl.zeros((64,), dtype=tl.float32)
        z29 = tl.zeros((32,), dtype=tl.float32)
        tl.store(Q_CUR_ptr + dst * 36 + o64, q0, mask=m36)
        tl.store(V_CUR_ptr + dst * 35 + o64, v0, mask=m35)
        tl.store(WS_CUR_ptr + dst * 35 + o64, z35, mask=m35)
        tl.store(PA_CUR_ptr + dst * 29 + o32, z29, mask=m29)

        # Tile obs history + anc6 + goal directly into AOBS_ptr[dst]
        o128 = tl.arange(0, 128)
        m93 = o128 < 93
        p0 = tl.load(PROP0_ptr + i * 93 + o128, mask=m93, other=0.0)
        o8 = tl.arange(0, 8)
        m6 = o8 < 6
        a6 = tl.load(ANC0_ptr + i * ANC_STRIDE + 3 + o8, mask=m6, other=0.0)

        h_off: tl.constexpr = H_HIST * HIST_DIM
        aobs_base = dst * AOBS_DIM
        p0_out = p0.to(AOBS_ptr.dtype.element_ty)
        a6_out = a6.to(AOBS_ptr.dtype.element_ty)
        for j in range(0, H_HIST):
            tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + o128, p0_out, mask=m93)
            if OBS_ORI_HIST:
                tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + 93 + o8, a6_out, mask=m6)
        if not OBS_ORI_HIST:
            tl.store(AOBS_ptr + aobs_base + h_off + o8, a6_out, mask=m6)
        g_off_rel: tl.constexpr = AOBS_DIM - GOAL_DIM

        g_base = aobs_base + g_off_rel
        for off in range(0, GOAL_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            mg = idx < GOAL_DIM
            gv = tl.load(GL0_ptr + i * GOAL_DIM + idx, mask=mg, other=0.0).to(AOBS_ptr.dtype.element_ty)
            tl.store(AOBS_ptr + g_base + idx, gv, mask=mg)

        if HAS_ORACLE:
            for s_idx in range(0, CK_SLOTS):
                tl.store(CK_VALID_ptr + dst * CK_SLOTS + s_idx, tl.where(s_idx == 0, 1, 0).to(tl.uint8))
            ck0 = dst * CK_SLOTS
            tl.store(CK_Q_ptr + ck0 * 36 + o64, q0, mask=m36)
            tl.store(CK_V_ptr + ck0 * 35 + o64, v0, mask=m35)
            tl.store(CK_PA_ptr + ck0 * 29 + o32, z29, mask=m29)
            tl.store(CK_F_ptr + ck0, f0)
            tl.store(CK_CLIP_ptr + ck0, c0)
            if USE_ORACLE_HIST:
                p0_h = tl.minimum(tl.maximum(p0, -65000.0), 65000.0).to(tl.float16)
                a6_h = tl.minimum(tl.maximum(a6, -65000.0), 65000.0).to(tl.float16)
                ck_hbase = ck0 * h_off
                for j in range(0, H_HIST):
                    tl.store(CK_HIST_ptr + ck_hbase + j * HIST_DIM + o128, p0_h, mask=m93)
                    if OBS_ORI_HIST:
                        tl.store(CK_HIST_ptr + ck_hbase + j * HIST_DIM + 93 + o8, a6_h, mask=m6)


_RADIX_Q_SCRATCH: dict[torch.device, dict[str, torch.Tensor]] = {}


def _get_radix_q_scratch(device: torch.device) -> dict[str, torch.Tensor]:
    sc = _RADIX_Q_SCRATCH.get(device)
    if sc is None:
        sc = {
            "h1": torch.zeros((2048,), dtype=torch.int32, device=device),
            "h2_lo": torch.zeros((2048,), dtype=torch.int32, device=device),
            "h2_hi": torch.zeros((2048,), dtype=torch.int32, device=device),
            "h3_lo": torch.zeros((1024,), dtype=torch.int32, device=device),
            "h3_hi": torch.zeros((1024,), dtype=torch.int32, device=device),
            "state": torch.zeros((10,), dtype=torch.int32, device=device),
            "frac": torch.zeros((1,), dtype=torch.float32, device=device),
            "q_f64": torch.zeros((1,), dtype=torch.float64, device=device),
            "out": torch.zeros((1,), dtype=torch.float32, device=device),
            "dummy_u8": torch.zeros((1,), dtype=torch.uint8, device=device),
        }
        _RADIX_Q_SCRATCH[device] = sc
    return sc


@torch.no_grad()
def _gpu_radix_quantile_masked(vals: torch.Tensor, q: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Bit-exact 3-pass IEEE-754 radix quantile on GPU (~0.06ms on 1M bins, ZERO host sync!)."""
    v_flat = vals.reshape(-1)
    if v_flat.dtype != torch.float32 or not v_flat.is_contiguous():
        v_flat = v_flat.float().contiguous()
    n = int(v_flat.numel())
    if n <= 0:
        return torch.zeros((), dtype=vals.dtype, device=vals.device)
    qf = float(min(max(q, 0.0), 1.0))
    if (not _HAS_TRITON) or v_flat.device.type != "cuda" or n < 4096:
        vv = v_flat[mask.reshape(-1)] if mask is not None else v_flat
        nn = int(vv.numel())
        if nn <= 0:
            return torch.zeros((), dtype=vals.dtype, device=vals.device)
        if nn == 1:
            return vv[0]
        pos = qf * float(nn - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        v_lo = torch.kthvalue(vv, lo + 1).values
        if hi == lo:
            return v_lo
        v_hi = torch.kthvalue(vv, hi + 1).values
        return v_lo + (pos - float(lo)) * (v_hi - v_lo)

    sc = _get_radix_q_scratch(v_flat.device)
    has_m = mask is not None
    if has_m:
        assert mask is not None
        m_u8 = mask.reshape(-1).to(device=v_flat.device, dtype=torch.bool).contiguous().view(torch.uint8)
    else:
        m_u8 = sc["dummy_u8"]

    sc["q_f64"].fill_(qf)
    block = 1024
    grid = (min(256, triton.cdiv(n, block)),)
    _radix_q_hist_p1_kernel[grid](v_flat, m_u8, sc["h1"], n, HAS_MASK=1 if has_m else 0, BLOCK=block, num_warps=4)
    _radix_q_scan_p1_kernel[(1,)](sc["h1"], sc["h2_lo"], sc["h2_hi"], sc["state"], sc["frac"], sc["q_f64"], num_warps=8)
    _radix_q_hist_p2_kernel[grid](v_flat, m_u8, sc["state"], sc["h2_lo"], sc["h2_hi"], n, HAS_MASK=1 if has_m else 0, BLOCK=block, num_warps=4)
    _radix_q_scan_p2_kernel[(1,)](sc["h2_lo"], sc["h2_hi"], sc["h3_lo"], sc["h3_hi"], sc["state"], num_warps=8)
    _radix_q_hist_p3_kernel[grid](v_flat, m_u8, sc["state"], sc["h3_lo"], sc["h3_hi"], n, HAS_MASK=1 if has_m else 0, BLOCK=block, num_warps=4)
    _radix_q_finish_p3_kernel[(1,)](sc["h1"], sc["h3_lo"], sc["h3_hi"], sc["state"], sc["frac"], sc["out"], num_warps=8)
    return sc["out"][0].to(vals.dtype)


def _quat_wxyz_to_grav_and_wb(q_wxyz: torch.Tensor, w_world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From unit quat (w, x, y, z) and world angular velocity, return (R[2,:], R^T @ w_world)."""
    qn = q_wxyz / q_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    qw, qx, qy, qz = qn.unbind(-1)
    # Third row of R: R[2, :] = [2(xz - wy), 2(yz + wx), 1 - 2(x^2 + y^2)]
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    grav = torch.stack((r20, r21, r22), dim=-1)
    # R^T @ v = rotate v by conjugate(q) = (qw, -qx, -qy, -qz)
    q_xyz = torch.stack((-qx, -qy, -qz), dim=-1)
    t = 2.0 * torch.cross(q_xyz, w_world, dim=-1)
    wb = w_world + qw.unsqueeze(-1) * t + torch.cross(q_xyz, t, dim=-1)
    return grav, wb


@torch.no_grad()
def compute_bones_reference_clusters(
    bones_lib: Any,
    *,
    clusters: int = 1024,
    iters: int = 12,
    seed: int = 0,
    frame_chunk: int = 2_000_000,
    bin_chunk: int = 200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU k-means over per-bin reference kinematic features (MimicNow reference_rarity).

    Returns `(cluster_offset [K], cluster_size [K], cluster_order [N_valid_bins])` on GPU.
    """
    dev = bones_lib.device
    n_frames = int(bones_lib.n_frames)
    n_bins = int(bones_lib.n_bins)
    feat_dim = 1 + 3 + 1 + 1 + 3 + 29  # 38D

    sum_x = torch.zeros((n_bins, feat_dim), dtype=torch.float32, device=dev)
    cnt_x = torch.zeros((n_bins,), dtype=torch.float32, device=dev)

    for s in range(0, n_frames, frame_chunk):
        e = min(s + frame_chunk, n_frames)
        f_idx = torch.arange(s, e, dtype=torch.int64, device=dev)
        b_idx = bones_lib.frame_to_bin(f_idx)
        row = bones_lib.ref[s:e].float()
        pz = row[:, 2:3]
        grav, wb = _quat_wxyz_to_grav_and_wb(row[:, 3:7], row[:, 39:42])
        vh = row[:, 36:38].norm(dim=-1, keepdim=True)
        vz = row[:, 38:39]
        q = row[:, 7:36]
        feat = torch.cat((pz, grav, vh, vz, wb, q), dim=-1)
        sum_x.index_add_(0, b_idx, feat)
        cnt_x.index_add_(0, b_idx, torch.ones((e - s,), dtype=torch.float32, device=dev))

    valid_bins = (bones_lib.bin_valid_len_i32 > 0).nonzero(as_tuple=False).flatten()
    x = sum_x[valid_bins] / cnt_x[valid_bins].clamp_min(1.0).unsqueeze(-1)
    del sum_x, cnt_x
    x = (x - x.mean(dim=0)) / x.std(dim=0).clamp_min(1e-6)
    x[:, :9] *= 2.0  # exact MimicNow x2 root feature weight

    nv = int(valid_bins.shape[0])
    k = min(int(clusters), nv)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    init_idx = torch.randperm(nv, generator=gen)[:k].to(dev)
    c = x[init_idx].clone()
    lab = torch.empty((nv,), dtype=torch.long, device=dev)
    for _ in range(iters):
        for i in range(0, nv, bin_chunk):
            j = min(i + bin_chunk, nv)
            lab[i:j] = torch.cdist(x[i:j], c).argmin(dim=1)
        n_c = torch.bincount(lab, minlength=k).float()
        c.zero_().index_add_(0, lab, x)
        c.div_(n_c.clamp_min(1.0).unsqueeze(-1))
        empty = n_c == 0
        if bool(empty.any()):
            n_emp = int(empty.sum().item())
            c[empty] = x[torch.randint(nv, (n_emp,), generator=gen).to(dev)]

    order_local = torch.argsort(lab)
    size = torch.bincount(lab, minlength=k)
    keep = size > 0
    size_k = size[keep].to(torch.int64).contiguous()
    offset_k = (torch.cumsum(size_k, dim=0) - size_k).contiguous()
    order_bins = valid_bins[order_local].to(torch.int32).contiguous()
    del x, c, lab
    return offset_k, size_k, order_bins


def build_mirror_clip_groups(names: list[str]) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray]:
    """Group clips by real `_M` suffix mirror pairs; unpaired singletons form their own 1-clip group.

    Returns:
      - `groups`: list of clip-index tuples (2-tuples for real mirror pairs, 1-tuples for singletons)
      - `group_id`: `int64 [n_clips]` deterministic group index (same for both members of every mirror pair!)
      - `twin`: `int64 [n_clips]` mirror-twin clip index (`twin[s] == s` for singletons)
    """
    n_clips = len(names)
    idx_map = {n: i for i, n in enumerate(names)}
    seen = np.zeros((n_clips,), dtype=bool)
    group_id = np.empty((n_clips,), dtype=np.int64)
    twin = np.arange(n_clips, dtype=np.int64)
    groups: list[tuple[int, ...]] = []
    for i, nm in enumerate(names):
        if seen[i]:
            continue
        j = -1
        cand_m = f"{nm}_M"
        if cand_m in idx_map:
            cand_idx = idx_map[cand_m]
            if cand_idx != i and not seen[cand_idx]:
                j = cand_idx
        elif nm.endswith("_M"):
            base_nm = nm[:-2]
            if base_nm in idx_map:
                cand_idx = idx_map[base_nm]
                if cand_idx != i and not seen[cand_idx]:
                    j = cand_idx
        g_idx = len(groups)
        if j >= 0:
            grp = (i, j) if i < j else (j, i)
            groups.append(grp)
            seen[i] = True
            seen[j] = True
            group_id[i] = g_idx
            group_id[j] = g_idx
            twin[i] = j
            twin[j] = i
        else:
            groups.append((i,))
            seen[i] = True
            group_id[i] = g_idx
            twin[i] = i
    return groups, group_id, twin


@torch.no_grad()
def build_mirror_bin_map(bones_lib: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build mirror-twin bin mapping for `_M` clip pairs (64,722 pairs on BONES-SEED)."""
    dev = bones_lib.device
    names = bones_lib.names
    idx_map = {n: i for i, n in enumerate(names)}
    twin = torch.arange(len(names), dtype=torch.long, device=dev)
    pairs = [(idx_map[n[:-2]], i) for i, n in enumerate(names) if n.endswith("_M") and n[:-2] in idx_map]
    if pairs:
        p_t = torch.tensor(pairs, dtype=torch.long, device=dev)
        twin[p_t[:, 0]] = p_t[:, 1]
        twin[p_t[:, 1]] = p_t[:, 0]

    first_bin = bones_lib.clip_bin_offset_i32.long()
    last_bin = (first_bin + bones_lib.bins_per_clip_i32.long() - 1).clamp_min(0)
    b_clip = bones_lib.bin_clip_i32.long()
    local = torch.arange(bones_lib.n_bins, dtype=torch.long, device=dev) - first_bin[b_clip]
    other = twin[b_clip]
    m_bin = first_bin[other] + torch.minimum(local, last_bin[other] - first_bin[other])
    m_has = (other != b_clip).float()
    return m_bin.contiguous(), m_has.contiguous(), len(pairs)


def save_curriculum_cache(
    bones_lib: Any,
    out_path: str | Path,
    *,
    seed: int = 0,
    clusters: int = 1024,
    iters: int = 12,
) -> Path:
    """Precompute and save exact bit-identical reference clusters & mirror-twin map for instant startup."""
    if hasattr(bones_lib, "wait_ref_ready"):
        bones_lib.wait_ref_ready()
    c_off, c_size, c_ord = compute_bones_reference_clusters(bones_lib, clusters=clusters, iters=iters, seed=seed)
    m_bin, m_has, n_pairs = build_mirror_bin_map(bones_lib)
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "bones_curr_cache_v1",
        "n_clips": int(bones_lib.n_clips),
        "n_bins": int(bones_lib.n_bins),
        "n_frames": int(bones_lib.n_frames),
        "names_sha256": str(getattr(bones_lib, "names_sha256", "")),
        "seed": int(seed),
        "clusters": int(clusters),
        "iters": int(iters),
        "cluster_offset": c_off.cpu(),
        "cluster_size": c_size.cpu(),
        "cluster_order": c_ord.cpu(),
        "mirror_bin": m_bin.cpu(),
        "mirror_has": m_has.cpu(),
        "n_mirror_pairs": int(n_pairs),
    }
    tmp = p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


class RealPhysicsCarryBank:
    """Compact hashed per-bin real-physics carried-state bank (~27 MB VRAM, 100% CUDA-Graph-safe)."""

    def __init__(self, device: torch.device, slots: int = CARRY_SLOTS):
        assert (slots & (slots - 1)) == 0, "slots must be power of two"
        self.device = device
        self.slots = int(slots)
        self.mask = self.slots - 1
        # Extra spare slot at index `slots` absorbs inactive writes cleanly!
        rows = self.slots + 1
        self.p_f32 = torch.zeros((rows, 3), dtype=torch.float32, device=device)
        # q_rest(33) + v(35) + pa(29) = 97 fp16 values
        self.state_f16 = torch.zeros((rows, 97), dtype=torch.float16, device=device)
        self.frame_i32 = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.bin_i32 = torch.full((rows,), -1, dtype=torch.int32, device=device)

    @torch.no_grad()
    def write_batch(
        self,
        q36: torch.Tensor,
        v35: torch.Tensor,
        pa29: torch.Tensor,
        frames_i32: torch.Tensor,
        bins_i32: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        """Write carried states into hashed slots (last writer wins cleanly, zero host sync!)."""
        slot = torch.where(
            valid_mask,
            (bins_i32.long() & self.mask),
            torch.full_like(bins_i32, self.slots, dtype=torch.long),
        )
        self.p_f32.index_copy_(0, slot, q36[:, :3].float())
        packed = torch.cat((q36[:, 3:], v35, pa29), dim=-1).to(torch.float16)
        self.state_f16.index_copy_(0, slot, packed)
        self.frame_i32.index_copy_(0, slot, frames_i32.to(torch.int32))
        self.bin_i32.index_copy_(0, slot, bins_i32.to(torch.int32))
        # Keep spare slot permanently invalid (pure GPU fill -> CUDA-Graph-safe!)
        self.bin_i32[self.slots : self.slots + 1].fill_(-1)
        self.frame_i32[self.slots : self.slots + 1].fill_(-1)

    @torch.no_grad()
    def lookup_and_apply(
        self,
        rst_frames: torch.Tensor,
        rst_bins: torch.Tensor,
        at_start: torch.Tensor,
        rst_q: torch.Tensor,
        rst_v: torch.Tensor,
        rst_pa: torch.Tensor,
    ) -> torch.Tensor:
        """Overwrite mid-clip reset states where a matching real-physics carried state exists."""
        if (
            _HAS_TRITON
            and self.device.type == "cuda"
            and rst_q.is_contiguous()
            and rst_v.is_contiguous()
            and rst_pa.is_contiguous()
            and rst_frames.dtype == torch.int32
            and rst_bins.dtype == torch.int32
        ):
            W = int(rst_frames.shape[0])
            out_use = torch.empty((W,), dtype=torch.bool, device=self.device)
            _carry_bank_lookup_apply_kernel[(W,)](
                rst_frames,
                rst_bins,
                at_start.view(torch.uint8),
                rst_q,
                rst_v,
                rst_pa,
                out_use.view(torch.uint8),
                self.p_f32,
                self.state_f16,
                self.frame_i32,
                self.bin_i32,
                CARRY_MASK=self.mask,
                num_warps=4,
            )
            return out_use
        slot = rst_bins.long() & self.mask
        cb = self.bin_i32[slot]
        cf = self.frame_i32[slot]
        use = (~at_start) & (cb == rst_bins) & (cf >= 0) & (cf <= rst_frames)
        u2 = use.unsqueeze(-1)
        p_c = self.p_f32[slot]
        rest = self.state_f16[slot].float()
        q_c = torch.cat((p_c, rest[:, :33]), dim=-1)
        v_c = rest[:, 33:68]
        pa_c = rest[:, 68:97]
        torch.where(u2, q_c, rst_q, out=rst_q)
        torch.where(u2, v_c, rst_v, out=rst_v)
        torch.where(u2, pa_c, rst_pa, out=rst_pa)
        torch.where(use, cf, rst_frames, out=rst_frames)
        return use


class BonesFailureCurriculum:
    """MimicNow-inspired Failure Review + Reverse Bisection + Type-Balanced Base Curriculum for SymSAPO."""

    def __init__(
        self,
        bones_lib: Any,
        num_envs: int,
        max_episode_steps: int,
        *,
        review_share: float = 0.60,
        reverse_share: float = 0.20,
        start_iters: int = 40,
        review_capacity: int = 1024,
        review_levels: int = 2,
        review_recent: int = 3,
        reverse_max_lead: int = 8,
        reverse_top_k: int = 512,
        window_bins: int = 1,
        decay_per_step: float = 0.9995,
        deficit_weight: float = 0.5,
        near_miss_weight: float = 1.0,
        severity_power: float = 2.0,
        unverified_steps: float = 100.0,
        use_carried_states: bool = True,
        seed: int = 0,
        # 2-stage / linearly annealed curriculum schedule (100% backwards-compatible defaults)
        review_share_end: float | None = None,
        reverse_share_end: float | None = None,
        stage2_start_frac: float = 0.5,
        stage2_start_s: float | None = None,
        total_wall_s: float | None = None,
        stage2_ramp_s: float | None = None,
        stage2_ramp_frac: float | None = None,
        exam_every_s: float = 300.0,
        exam_every_s_stage2: float | None = None,
        # Pure real-fall priority mode (laser-focus on actual real-physics exam falls, strip fail_risk noise)
        real_falls_only: bool = False,
        stage2_real_falls_only: bool = True,
        real_fall_top_k: int = 0,
        real_fall_fallback_top_k: int = 64,
        real_fall_mirror_twins: bool = True,
        # Stage-2 Pure Frontier Practice + quantile outlier clamp (NablaPO exams.py / reset.py)
        frontier_share: float = 0.0,
        frontier_share_end: float | None = None,
        frontier_win_frames: int = 50,
        hard_floor_q: float = 0.0,
        # Carried-state & pre-failure GPU ring buffer upgrade (ready for OracleBranchManager)
        enable_oracle_pool: bool = False,
        oracle_pool: OracleStatePool | None = None,
        oracle_pool_capacity: int = 65536,
        oracle_obs_hist: int = 5,
        oracle_proprio_dim: int = BM_PROPRIO_DIM,
        oracle_lead_min: int = 5,
        oracle_lead_max: int = 25,
        oracle_trail_len: int = 32,
        oracle_online_envs: int | None = None,
        # Tier-1 #1: Offline 7-class risky moments + rare postures sampling (opt-in, zero change when OFF)
        tier1_tables_pt: str | None = None,
        tier1_moments_share: float = 0.0,
        tier1_moments_late_share: float | None = None,
        tier1_postures_share: float = 0.0,
        tier1_postures_late_share: float | None = None,
        tier1_lead_min: int = 75,
        tier1_lead_max: int = 145,
        tier1_after_hard: bool = False,
        tier1_stage2_scale: float = 1.0,
        stage2_start_iter: int = -1,
        stage2_ramp_iters: int = -1,
        curriculum_cache_pt: str | Path | None = None,
    ):
        self.lib = bones_lib
        self.device = bones_lib.device
        dev = self.device
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.n_bins = int(bones_lib.n_bins)
        self.n_clips = int(bones_lib.n_clips)

        # 2-stage / linearly annealed share schedule backed by fixed-address GPU scalars (zero CUDA-graph recapture!)
        self.review_share_init = float(min(max(review_share, 0.0), 1.0))
        self.reverse_share_init = float(min(max(reverse_share, 0.0), max(0.0, 1.0 - self.review_share_init)))
        self.review_share_end = (
            self.review_share_init if review_share_end is None else float(min(max(review_share_end, 0.0), 1.0))
        )
        self.reverse_share_end = (
            self.reverse_share_init
            if reverse_share_end is None
            else float(min(max(reverse_share_end, 0.0), max(0.0, 1.0 - self.review_share_end)))
        )
        self.stage2_start_frac = float(min(max(stage2_start_frac, 0.0), 1.0))
        self.stage2_start_s = None if stage2_start_s is None else float(stage2_start_s)
        self.total_wall_s = None if total_wall_s is None else float(total_wall_s)
        self.stage2_ramp_s = None if stage2_ramp_s is None else float(max(stage2_ramp_s, 0.0))
        self.stage2_ramp_frac = None if stage2_ramp_frac is None else float(max(stage2_ramp_frac, 0.0))
        self.exam_every_s_stage1 = float(exam_every_s)
        self.exam_every_s_stage2 = (
            self.exam_every_s_stage1 if exam_every_s_stage2 is None else float(exam_every_s_stage2)
        )
        self.in_stage2 = False
        self.stage2_alpha = 0.0

        self._review_share = self.review_share_init
        self._reverse_share = self.reverse_share_init
        self.review_share_t = torch.tensor([self._review_share], dtype=torch.float32, device=dev)
        self.reverse_share_t = torch.tensor([self._reverse_share], dtype=torch.float32, device=dev)
        self.review_plus_rev_t = torch.tensor(
            [min(self._review_share + self._reverse_share, 1.0)], dtype=torch.float32, device=dev
        )

        # Stage-2 Frontier Practice + hard_floor_q quantile clamp (100% backwards-compatible defaults!)
        self.frontier_share_init = float(min(max(frontier_share, 0.0), 1.0))
        self.frontier_share_end = (
            self.frontier_share_init if frontier_share_end is None else float(min(max(frontier_share_end, 0.0), 1.0))
        )
        self.frontier_win_frames = max(int(frontier_win_frames), 1)
        self._frontier_share = self.frontier_share_init
        self.frontier_share_t = torch.tensor([self._frontier_share], dtype=torch.float32, device=dev)
        if not (0.0 <= float(hard_floor_q) < 0.5):
            raise ValueError(f"hard_floor_q must be in [0.0, 0.5), got {hard_floor_q}")
        self.hard_floor_q = float(hard_floor_q)

        # Pure real-fall priority configuration
        self.real_falls_only = bool(real_falls_only)
        self.stage2_real_falls_only = bool(stage2_real_falls_only)
        self.real_fall_top_k = int(max(real_fall_top_k, 0))
        self.real_fall_fallback_top_k = int(max(real_fall_fallback_top_k, 0))
        self.real_fall_mirror_twins = bool(real_fall_mirror_twins)
        self.exam_count = 0

        self.start_iters = int(start_iters)
        self.rv_capacity = int(review_capacity)
        self.rv_levels = int(review_levels)
        self.review_recent = int(review_recent)
        self.reverse_max_lead = int(reverse_max_lead)
        self.reverse_top_k = int(reverse_top_k)
        self.window_bins = int(window_bins)
        self.decay_per_step = float(decay_per_step)
        self.deficit_weight = float(deficit_weight)
        self.near_miss_weight = float(near_miss_weight)
        self.severity_power = float(severity_power)
        self.unverified_steps = float(unverified_steps)
        self.use_carried_states = bool(use_carried_states)

        # Bin geometry shortcuts
        self.bin_start = bones_lib.bin_start_i32
        self.bin_valid_len = bones_lib.bin_valid_len_i32
        self.bin_clip = bones_lib.bin_clip_i32
        self.nonempty = self.bin_valid_len > 0

        # 1 & 2. Type-balanced 1024-cluster base coverage + Mirror-twin pooling (fast cached load with strict validation!)
        t0 = time.perf_counter()
        cache_p: Path | None = None
        if curriculum_cache_pt:
            cand = Path(curriculum_cache_pt)
            if not cand.is_file():
                raise FileNotFoundError(f"Explicit curriculum_cache_pt not found: {cand}")
            cache_p = cand
        elif getattr(bones_lib, "source_dir", None) is not None:
            cand = Path(bones_lib.source_dir) / f"curr_cache_seed{int(seed)}.pt"
            if cand.is_file():
                cache_p = cand

        loaded_cache = False
        if cache_p is not None:
            cc = torch.load(cache_p, map_location="cpu", weights_only=False)
            if not isinstance(cc, dict) or cc.get("format") != "bones_curr_cache_v1":
                raise ValueError(f"Stale or unsupported curriculum cache format in {cache_p}: {cc.get('format') if isinstance(cc, dict) else type(cc)}")
            if int(cc.get("n_clips", -1)) != self.n_clips:
                raise ValueError(f"Curriculum cache n_clips={cc.get('n_clips')} != catalog n_clips={self.n_clips} ({cache_p})")
            if int(cc.get("n_bins", -1)) != self.n_bins:
                raise ValueError(f"Curriculum cache n_bins={cc.get('n_bins')} != catalog n_bins={self.n_bins} ({cache_p})")
            if cc.get("n_frames") is not None and int(cc["n_frames"]) != int(bones_lib.n_frames):
                raise ValueError(f"Curriculum cache n_frames={cc.get('n_frames')} != catalog n_frames={bones_lib.n_frames} ({cache_p})")
            if int(cc.get("seed", -1)) != int(seed):
                raise ValueError(f"Curriculum cache seed={cc.get('seed')} != requested seed={seed} ({cache_p})")
            if int(cc.get("clusters", -1)) != 1024 or int(cc.get("iters", -1)) != 12:
                raise ValueError(
                    f"Curriculum cache clusters/iters=({cc.get('clusters')},{cc.get('iters')}) != (1024,12) ({cache_p})"
                )
            verify_names_sha256(
                cc.get("names_sha256"),
                bones_lib.names,
                label=str(cache_p),
                expected_sha=getattr(bones_lib, "names_sha256", None),
            )
            self.cluster_offset = cc["cluster_offset"].to(dev).contiguous()
            self.cluster_size = cc["cluster_size"].to(dev).contiguous()
            self.cluster_order = cc["cluster_order"].to(dev).contiguous()
            self.n_clusters = int(self.cluster_size.shape[0])
            self.cluster_size_f = self.cluster_size.float()
            self.mirror_bin = cc["mirror_bin"].to(dev).contiguous()
            self.mirror_has = cc["mirror_has"].to(dev).contiguous()
            self.n_mirror_pairs = int(cc["n_mirror_pairs"])
            loaded_cache = True
            print(
                f"[BonesFailureCurriculum] loaded cached {self.n_clusters} clusters & {self.n_mirror_pairs} mirror pairs "
                f"across {self.n_bins:,} bins in {time.perf_counter() - t0:.3f}s ({cache_p.name})",
                flush=True,
            )

        if not loaded_cache:
            if hasattr(bones_lib, "wait_ref_ready"):
                bones_lib.wait_ref_ready()
            self.cluster_offset, self.cluster_size, self.cluster_order = compute_bones_reference_clusters(
                bones_lib, clusters=1024, iters=12, seed=seed
            )
            self.n_clusters = int(self.cluster_size.shape[0])
            self.cluster_size_f = self.cluster_size.float()
            self.mirror_bin, self.mirror_has, self.n_mirror_pairs = build_mirror_bin_map(bones_lib)
            print(
                f"[BonesFailureCurriculum] built {self.n_clusters} reference clusters & {self.n_mirror_pairs} mirror pairs "
                f"across {self.n_bins:,} bins in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        # 3. Decayed per-bin evidence tensors (~55 MB VRAM)
        nb = self.n_bins
        self.failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.visits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.deficits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.near = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.sim_failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.fs_visits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.fs_failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.flag_visits = torch.full((nb,), float("inf"), dtype=torch.float32, device=dev)
        self.last_hazard = torch.zeros((nb,), dtype=torch.float32, device=dev)

        # Exam flags & review graduation levels
        self.ucb_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.exam_real_fall_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.exam_real_fall_severity = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.exam_worst_margin_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.exam_worst_margin_severity = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.recent_flags: list[torch.Tensor] = []
        self.rv_member = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.rv_level = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.rv_falls = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.rv_safe = torch.zeros((nb,), dtype=torch.float32, device=dev)

        # Reverse bisection [lo, hi] per bin (spare slot at nb absorbs inactive writes!)
        self.lo = torch.full((nb + 1,), -1, dtype=torch.int32, device=dev)
        self.hi = torch.full((nb + 1,), self.reverse_max_lead + 1, dtype=torch.int32, device=dev)

        # Fixed-address caches refreshed OUTSIDE the CUDA graph every 10 iters!
        self.review_cdf = torch.zeros((nb,), dtype=torch.float64, device=dev)
        self.review_cdf_compact = torch.zeros((self.rv_capacity,), dtype=torch.float64, device=dev)
        self.review_bins_compact = torch.zeros((self.rv_capacity,), dtype=torch.int32, device=dev)
        self.review_len = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.review_active = torch.zeros((1,), dtype=torch.bool, device=dev)
        self.reverse_set = torch.zeros((self.reverse_top_k,), dtype=torch.int32, device=dev)
        self.reverse_len = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._reverse_len_host: int = 0

        # Stage-2 Frontier Practice fixed-address GPU caches + per-bin return EMA (for hard_floor_q softmax)
        self.clip_fail_frame = torch.full((self.n_clips,), -1, dtype=torch.int32, device=dev)
        self.frontier_lo_frame = bones_lib.starts_i32.clone()
        self.frontier_masses = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.frontier_cdf = torch.zeros((nb,), dtype=torch.float64, device=dev)
        self.frontier_active = torch.zeros((1,), dtype=torch.bool, device=dev)
        self.n_frontier_clips: int = 0
        self.bin_return_stat = torch.ones((nb,), dtype=torch.float32, device=dev)
        self._ret_sum_buf = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self._ret_cnt_buf = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self._fell_cnt_buf = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self._mean_def_buf = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._sample_rng_step = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._carry_winner = torch.full((CARRY_SLOTS,), -1, dtype=torch.int32, device=dev)
        self._cap_bin_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._exam_real_fall_idx: torch.Tensor = torch.empty((0,), dtype=torch.int64, device=dev)
        self._exam_worst_margin_idx: torch.Tensor = torch.empty((0,), dtype=torch.int64, device=dev)
        self._exam_idx_cached: bool = False
        self._use_triton: bool = bool(_HAS_TRITON and dev.type == "cuda")
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)

        # Per-env live state tracking (fixed-shape [W] for CUDA graph!)
        W = self.num_envs
        self.env_from_start = torch.ones((W,), dtype=torch.bool, device=dev)
        self.env_rv_target = torch.full((W,), -1, dtype=torch.int32, device=dev)
        self.env_rev_target = torch.full((W,), -1, dtype=torch.int32, device=dev)
        self.env_rev_lead = torch.zeros((W,), dtype=torch.int32, device=dev)
        self.last_rst_is_hard = torch.zeros((W,), dtype=torch.bool, device=dev)

        # Carried-state bank (hashed per-bin) + optional GPU ring buffer for OracleBranchManager
        self.carry_bank: RealPhysicsCarryBank | None = RealPhysicsCarryBank(dev) if self.use_carried_states else None
        self.oracle_online_envs = self.num_envs if oracle_online_envs is None else int(min(max(oracle_online_envs, 0), self.num_envs))
        self.oracle_pool: OracleStatePool | None = None
        self.pre_fail_trail: PreFailureTrail | None = None
        if oracle_pool is not None:
            self.attach_oracle_pool(
                oracle_pool,
                online_envs=self.oracle_online_envs,
                lead_min=oracle_lead_min,
                lead_max=oracle_lead_max,
                trail_len=oracle_trail_len,
            )
        elif enable_oracle_pool:
            pool = OracleStatePool(
                capacity=oracle_pool_capacity,
                obs_hist=oracle_obs_hist,
                proprio_dim=oracle_proprio_dim,
                device=dev,
            )
            self.attach_oracle_pool(
                pool,
                online_envs=self.oracle_online_envs,
                lead_min=oracle_lead_min,
                lead_max=oracle_lead_max,
                trail_len=oracle_trail_len,
            )

        # Preallocated scratch for fixed-shape observe_rollout_graph
        self._ones_cache: dict[int, torch.Tensor] = {}
        self.iter_count = 0

        # Tier-1 #1: Offline 7-class risky moments + rare postures CSR tables on GPU
        self.tier1_moments_share_init = float(min(max(tier1_moments_share, 0.0), 1.0))
        self.tier1_moments_share_end = (
            self.tier1_moments_share_init
            if (tier1_moments_late_share is None or float(tier1_moments_late_share) < 0.0)
            else float(min(max(tier1_moments_late_share, 0.0), 1.0))
        )
        self.tier1_postures_share_init = float(min(max(tier1_postures_share, 0.0), 1.0))
        self.tier1_postures_share_end = (
            self.tier1_postures_share_init
            if (tier1_postures_late_share is None or float(tier1_postures_late_share) < 0.0)
            else float(min(max(tier1_postures_late_share, 0.0), 1.0))
        )
        self._tier1_mom_share = self.tier1_moments_share_init
        self._tier1_post_share = self.tier1_postures_share_init
        self.tier1_mom_share_t = torch.tensor([self._tier1_mom_share], dtype=torch.float32, device=dev)
        self.tier1_post_share_t = torch.tensor([self._tier1_post_share], dtype=torch.float32, device=dev)
        self.tier1_lead_min = max(int(tier1_lead_min), 0)
        self.tier1_lead_max = max(int(tier1_lead_max), self.tier1_lead_min)
        self.tier1_after_hard = bool(tier1_after_hard)
        self.tier1_stage2_scale = float(min(max(tier1_stage2_scale, 0.0), 1.0))
        self.stage2_start_iter = int(stage2_start_iter)
        self.stage2_ramp_iters = int(stage2_ramp_iters)
        self.has_tier1 = False
        self.t1_mom_nkinds = 0
        self.t1_n_postures = 0
        self.t1_mom_off = torch.zeros((8,), dtype=torch.int32, device=dev)
        self.t1_mom_clip = self._dummy_i32
        self.t1_mom_first = self._dummy_i32
        self.t1_mom_last = self._dummy_i32
        self.t1_mom_kinds = torch.zeros((8,), dtype=torch.int32, device=dev)
        self.t1_post_off = torch.zeros((2,), dtype=torch.int32, device=dev)
        self.t1_post_clip = self._dummy_i32
        self.t1_post_first = self._dummy_i32
        self.t1_post_last = self._dummy_i32
        need_tier1 = (
            self.tier1_moments_share_init > 0.0
            or self.tier1_moments_share_end > 0.0
            or self.tier1_postures_share_init > 0.0
            or self.tier1_postures_share_end > 0.0
        )
        if need_tier1 and not tier1_tables_pt:
            raise ValueError(
                "Tier-1 moments/postures shares are > 0, but tier1_tables_pt was not provided! "
                "Pass --tier1-tables <path> or zero out --tier1-*-share for a no-Tier-1 ablation."
            )
        if tier1_tables_pt and need_tier1:
            t1_path = Path(str(tier1_tables_pt))
            if not t1_path.is_file():
                raise FileNotFoundError(f"Tier-1 tables file not found: {t1_path}")
            t1 = torch.load(str(t1_path), map_location="cpu", weights_only=False)
            t1_n_clips = int(t1.get("n_clips", -1))
            if t1_n_clips != self.n_clips:
                raise ValueError(f"tier1_tables n_clips={t1_n_clips} != bones_lib.n_clips={self.n_clips} ({t1_path})")
            verify_names_sha256(
                t1.get("names_sha256") or t1.get("motion_names_sha256"),
                bones_lib.names,
                label=str(t1_path),
                expected_sha=getattr(bones_lib, "names_sha256", None),
            )
            self.tier1_tables_path = str(t1_path.resolve())
            self.t1_mom_off = torch.as_tensor(t1["mom_off"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_clip = torch.as_tensor(t1["mom_clip"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_first = torch.as_tensor(t1["mom_first"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_last = torch.as_tensor(t1["mom_last"], dtype=torch.int32, device=dev).contiguous()
            active_k = torch.as_tensor(t1["mom_active_kinds"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_nkinds = int(active_k.numel())
            self.t1_mom_kinds = torch.zeros((8,), dtype=torch.int32, device=dev)
            if self.t1_mom_nkinds > 0:
                self.t1_mom_kinds[: self.t1_mom_nkinds].copy_(active_k[:8])
            if self.t1_mom_clip.numel() == 0:
                self.t1_mom_clip = self._dummy_i32
                self.t1_mom_first = self._dummy_i32
                self.t1_mom_last = self._dummy_i32
            self.t1_post_off = torch.as_tensor(t1["post_off"], dtype=torch.int32, device=dev).contiguous()
            self.t1_post_clip = torch.as_tensor(t1["post_clip"], dtype=torch.int32, device=dev).contiguous()
            self.t1_post_first = torch.as_tensor(t1["post_first"], dtype=torch.int32, device=dev).contiguous()
            self.t1_post_last = torch.as_tensor(t1["post_last"], dtype=torch.int32, device=dev).contiguous()
            self.t1_n_postures = max(int(self.t1_post_off.numel()) - 1, 0)
            if self.t1_post_clip.numel() == 0:
                self.t1_post_clip = self._dummy_i32
                self.t1_post_first = self._dummy_i32
                self.t1_post_last = self._dummy_i32
                self.t1_n_postures = 0
            self.has_tier1 = (self.t1_mom_nkinds > 0) or (self.t1_n_postures > 0)
            print(
                f"[BonesFailureCurriculum] Tier-1 #1 tables loaded: moments={int(self.t1_mom_clip.numel()):,} "
                f"({self.t1_mom_nkinds} kinds, share={self.tier1_moments_share_init:.2f}->{self.tier1_moments_share_end:.2f}), "
                f"postures={self.t1_n_postures} classes / {int(self.t1_post_clip.numel()):,} visits "
                f"(share={self.tier1_postures_share_init:.2f}->{self.tier1_postures_share_end:.2f})",
                flush=True,
            )

    @property
    def review_share(self) -> float:
        return self._review_share

    @review_share.setter
    def review_share(self, val: float) -> None:
        v = float(min(max(val, 0.0), 1.0))
        self._review_share = v
        self.review_share_t.fill_(v)
        self.review_plus_rev_t.fill_(min(self._review_share + self._reverse_share, 1.0))

    @property
    def reverse_share(self) -> float:
        return self._reverse_share

    @reverse_share.setter
    def reverse_share(self, val: float) -> None:
        v = float(min(max(val, 0.0), max(0.0, 1.0 - self._review_share)))
        self._reverse_share = v
        self.reverse_share_t.fill_(v)
        self.review_plus_rev_t.fill_(min(self._review_share + self._reverse_share, 1.0))

    @property
    def frontier_share(self) -> float:
        return self._frontier_share

    @frontier_share.setter
    def frontier_share(self, val: float) -> None:
        v = float(min(max(val, 0.0), 1.0))
        self._frontier_share = v
        self.frontier_share_t.fill_(v)

    @property
    def is_real_falls_only_active(self) -> bool:
        """True when Pure Real-Fall Priority Mode is enabled explicitly or via Stage-2 transition."""
        return bool(self.real_falls_only or (self.in_stage2 and self.stage2_real_falls_only))

    def attach_oracle_pool(
        self,
        pool: OracleStatePool,
        *,
        online_envs: int | None = None,
        lead_min: int = 5,
        lead_max: int = 25,
        trail_len: int = 32,
        samples_per_fail: int = 1,
    ) -> OracleStatePool:
        """Attach a GPU-resident `OracleStatePool` (and matching `PreFailureTrail`) to receive live & exam states."""
        self.oracle_pool = pool
        if online_envs is not None:
            self.oracle_online_envs = int(min(max(online_envs, 0), self.num_envs))
        if self.oracle_online_envs > 0:
            self.pre_fail_trail = PreFailureTrail(
                self.oracle_online_envs,
                trail_len=trail_len,
                lead_min=lead_min,
                lead_max=lead_max,
                obs_hist=pool.hist_len,
                proprio_dim=pool.proprio_dim,
                samples_per_fail=samples_per_fail,
                vel_dtype=pool.vel_dtype,
                device=self.device,
                use_triton=pool.use_triton,
            )
        else:
            self.pre_fail_trail = None
        return pool

    def get_oracle_pool(self) -> OracleStatePool | None:
        """Return the attached GPU-resident `OracleStatePool` (if enabled/attached), ready for `OracleBranchManager`."""
        return self.oracle_pool

    def trigger_stage2_now(self, current_iter: int) -> bool:
        """Online Anytime convergence trigger: start Stage-2 immediately at `current_iter`."""
        it_i = int(current_iter)
        if self.stage2_start_iter >= 0 and self.stage2_start_iter <= it_i:
            return False
        self.stage2_start_iter = it_i
        if self.stage2_ramp_iters <= 0:
            self.stage2_ramp_iters = 2500
        return True

    def _eval_stage2(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> tuple[bool, float]:
        if current_iter is not None and self.stage2_start_iter >= 0:
            if int(current_iter) < self.stage2_start_iter:
                return False, 0.0
            ramp_i = self.stage2_ramp_iters if self.stage2_ramp_iters > 0 else max(int((total_iters or 1) * (self.stage2_ramp_frac or 0.1)), 1)
            alpha = 1.0 if ramp_i <= 0 else min(max(float(int(current_iter) - self.stage2_start_iter) / float(ramp_i), 0.0), 1.0)
            return True, alpha

        if wall_s is not None and self.stage2_start_s is not None:
            in_s2 = float(wall_s) >= self.stage2_start_s
            if not in_s2:
                return False, 0.0
            if self.stage2_ramp_s is not None:
                ramp = self.stage2_ramp_s
            elif self.total_wall_s is not None:
                ramp = max(self.total_wall_s - self.stage2_start_s, 0.0)
            else:
                ramp = max(self.stage2_start_s, 0.0)
            alpha = 1.0 if ramp <= 0.0 else min(max((float(wall_s) - self.stage2_start_s) / ramp, 0.0), 1.0)
            return True, alpha

        p: float | None = None
        if progress is not None:
            p = float(progress)
        elif wall_s is not None and self.total_wall_s is not None and self.total_wall_s > 0.0:
            p = float(wall_s) / self.total_wall_s
        elif current_iter is not None and total_iters is not None and total_iters > 0:
            p = float(current_iter) / float(total_iters)

        if p is None:
            return self.in_stage2, self.stage2_alpha

        in_s2 = p >= self.stage2_start_frac
        if not in_s2:
            return False, 0.0
        ramp_f = self.stage2_ramp_frac if self.stage2_ramp_frac is not None else max(1.0 - self.stage2_start_frac, 0.0)
        alpha = 1.0 if ramp_f <= 0.0 else min(max((p - self.stage2_start_frac) / ramp_f, 0.0), 1.0)
        return True, alpha

    def current_exam_every_s(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> float:
        """Return dynamic exam cadence in seconds (`exam_every_s` in Stage 1 -> `exam_every_s_stage2` in Stage 2)."""
        in_s2, _ = self._eval_stage2(
            wall_s=wall_s, progress=progress, current_iter=current_iter, total_iters=total_iters
        )
        return self.exam_every_s_stage2 if in_s2 else self.exam_every_s_stage1

    @torch.no_grad()
    def update_schedule(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> dict[str, float | bool]:
        """Update 2-stage / linearly annealed shares in-place on GPU (ZERO CUDA-graph recapture required!)."""
        in_s2, alpha = self._eval_stage2(
            wall_s=wall_s, progress=progress, current_iter=current_iter, total_iters=total_iters
        )
        self.in_stage2 = bool(in_s2)
        self.stage2_alpha = float(alpha)

        cur_rv = self.review_share_init + alpha * (self.review_share_end - self.review_share_init)
        cur_rev = self.reverse_share_init + alpha * (self.reverse_share_end - self.reverse_share_init)
        cur_fr = self.frontier_share_init + alpha * (self.frontier_share_end - self.frontier_share_init)
        cur_rv = float(min(max(cur_rv, 0.0), 1.0))
        cur_rev = float(min(max(cur_rev, 0.0), max(0.0, 1.0 - cur_rv)))
        cur_fr = float(min(max(cur_fr, 0.0), 1.0))

        self._review_share = cur_rv
        self._reverse_share = cur_rev
        self._frontier_share = cur_fr
        self.review_share_t.fill_(cur_rv)
        self.reverse_share_t.fill_(cur_rev)
        self.review_plus_rev_t.fill_(min(cur_rv + cur_rev, 1.0))
        self.frontier_share_t.fill_(cur_fr)

        t1_s2_mult = 1.0 + alpha * (self.tier1_stage2_scale - 1.0)
        cur_t1_m = float(
            min(max((self.tier1_moments_share_init + alpha * (self.tier1_moments_share_end - self.tier1_moments_share_init)) * t1_s2_mult, 0.0), 1.0)
        )
        cur_t1_p = float(
            min(max((self.tier1_postures_share_init + alpha * (self.tier1_postures_share_end - self.tier1_postures_share_init)) * t1_s2_mult, 0.0), max(0.0, 1.0 - cur_t1_m))
        )
        self._tier1_mom_share = cur_t1_m
        self._tier1_post_share = cur_t1_p
        self.tier1_mom_share_t.fill_(cur_t1_m)
        self.tier1_post_share_t.fill_(cur_t1_p)

        return {
            "in_stage2": self.in_stage2,
            "stage2_alpha": self.stage2_alpha,
            "review_share": self._review_share,
            "reverse_share": self._reverse_share,
            "frontier_share": self._frontier_share,
            "tier1_moments_share": self._tier1_mom_share,
            "tier1_postures_share": self._tier1_post_share,
            "exam_every_s": self.exam_every_s_stage2 if self.in_stage2 else self.exam_every_s_stage1,
            "real_falls_only_active": self.is_real_falls_only_active,
        }

    @staticmethod
    def _gpu_quantile(vals: torch.Tensor, q: float, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Bit-exact parallel radix-select quantile on GPU (~0.06 ms on 1M bins, zero host sync!)."""
        return _gpu_radix_quantile_masked(vals, q, mask=mask)

    @torch.no_grad()
    def compute_return_softmax_weights(
        self,
        stat: torch.Tensor | None = None,
        *,
        temperature: float = 25.0,
        hard_floor_q: float | None = None,
    ) -> torch.Tensor:
        """Return-weighted softmax per bin with optional `hard_floor_q` quantile floor clamp (NablaPO reset.py)."""
        s = self.bin_return_stat if stat is None else stat.to(device=self.device, dtype=torch.float32)
        q = self.hard_floor_q if hard_floor_q is None else float(hard_floor_q)
        if q > 0.0:
            floor_v = self._gpu_quantile(s, q, mask=self.nonempty)
            s = torch.maximum(s, floor_v)
        neg_inf = torch.full_like(s, -1e9)
        logits = torch.where(self.nonempty, -float(temperature) * s, neg_inf)
        w = torch.where(self.nonempty, torch.softmax(logits, dim=0), torch.zeros_like(s))
        return w / w.sum().clamp_min(1e-30)

    @torch.no_grad()
    def rebuild_frontier_cdf(self) -> int:
        """Vectorized GPU Frontier Practice bin masses: equal total mass per failing clip (`fail_frame >= 0`),
        spread uniformly over valid frames in `[max(clip_start, fail_frame - frontier_win_frames), clip_end)`."""
        ff = self.clip_fail_frame
        is_fail_c = ff >= 0
        n_fail = int(is_fail_c.sum().item())
        self.n_frontier_clips = n_fail
        if n_fail == 0:
            self.frontier_masses.zero_()
            self.frontier_cdf.zero_()
            self.frontier_lo_frame.copy_(self.lib.starts_i32)
            self.frontier_active.fill_(False)
            return 0

        c_start = self.lib.starts_i32
        c_end = self.lib.clip_end_i32
        lo_c = torch.maximum(c_start, ff - self.frontier_win_frames)
        # Ensure lo_c <= clip_end - 1 so every failing clip covers at least 1 valid non-terminal frame
        lo_c = torch.minimum(lo_c, (c_end - 1).clamp_min(c_start))
        hi_c = torch.maximum(c_end, lo_c + 1)
        span_c = (hi_c - lo_c).to(torch.float64).clamp_min(1.0)
        self.frontier_lo_frame.copy_(torch.where(is_fail_c, lo_c, c_start))

        b_clip = self.bin_clip.long()
        b_fail = is_fail_c[b_clip] & self.nonempty
        b_lo = self.bin_start
        b_hi = self.bin_start + self.bin_valid_len
        ov_lo = torch.maximum(b_lo, lo_c[b_clip])
        ov_hi = torch.minimum(b_hi, hi_c[b_clip])
        overlap = (ov_hi - ov_lo).clamp_min(0).to(torch.float64)
        mass_b = torch.where(b_fail, overlap / span_c[b_clip], torch.zeros_like(overlap))

        tot = mass_b.sum()
        if float(tot.item()) <= 0.0:
            self.frontier_masses.zero_()
            self.frontier_cdf.zero_()
            self.frontier_active.fill_(False)
            self.n_frontier_clips = 0
            return 0

        norm_m = mass_b / tot
        self.frontier_masses.copy_(norm_m.to(torch.float32))
        torch.cumsum(norm_m, dim=0, out=self.frontier_cdf)
        self.frontier_cdf.div_(self.frontier_cdf[-1].clamp_min(1e-30))
        self.frontier_cdf[-1].fill_(1.0)
        self.frontier_active.fill_(True)
        return n_fail

    @torch.no_grad()
    def set_frontier_fail_frames(self, fail_frame: torch.Tensor) -> dict[str, int]:
        """Set per-clip failure frames (`-1` if passed, else global fail frame) and rebuild Frontier CDF on GPU."""
        self.clip_fail_frame.copy_(fail_frame.to(device=self.device, dtype=torch.int32))
        n_fail = self.rebuild_frontier_cdf()
        return {
            "n_frontier_clips": int(n_fail),
            "n_frontier_bins": int((self.frontier_masses > 0.0).sum().item()),
        }

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mirror_has * x[self.mirror_bin]

    def _with_twins(self, mask: torch.Tensor) -> torch.Tensor:
        return mask | (mask[self.mirror_bin] & (self.mirror_has > 0.0))

    @torch.no_grad()
    def sample_reset_pool(
        self,
        out_frames: torch.Tensor,
        out_bins: torch.Tensor,
        out_max_ep: torch.Tensor,
        out_at_start: torch.Tensor,
        out_rv_target: torch.Tensor,
        out_rev_target: torch.Tensor,
        out_rev_lead: torch.Tensor,
    ) -> None:
        """100% CUDA-Graph-safe branchless reset pool generator (base + review + reverse bisection + frontier)."""
        dev = self.device
        W = int(out_frames.shape[0])

        if (
            self._use_triton
            and out_frames.dtype == torch.int32
            and out_bins.dtype == torch.int32
            and out_max_ep.dtype == torch.int32
            and out_at_start.dtype == torch.bool
            and W == self.num_envs
        ):
            torch.randint(0, 0x7FFFFFFF, (1,), dtype=torch.int32, device=dev, out=self._sample_rng_step)
            fr_bs = max(1, int(self.n_bins).bit_length())
            rv_bs = max(1, int(self.rv_capacity).bit_length())
            _curr_sample_reset_pool_fused_kernel[(W,)](
                self._sample_rng_step,
                self.cluster_offset,
                self.cluster_size,
                self.cluster_order,
                self.review_cdf_compact,
                self.review_bins_compact,
                self.review_len,
                self.review_active.view(torch.uint8),
                self.reverse_set,
                self.reverse_len,
                self.lo,
                self.hi,
                self.frontier_cdf,
                self.frontier_lo_frame,
                self.frontier_active.view(torch.uint8),
                self.frontier_share_t,
                self.review_share_t,
                self.review_plus_rev_t,
                self.t1_mom_off,
                self.t1_mom_clip,
                self.t1_mom_first,
                self.t1_mom_last,
                self.t1_mom_kinds,
                self.t1_post_off,
                self.t1_post_clip,
                self.t1_post_first,
                self.t1_post_last,
                self.tier1_mom_share_t,
                self.tier1_post_share_t,
                self.bin_start,
                self.bin_valid_len,
                self.bin_clip,
                self.lib.starts_i32,
                self.lib.clip_end_i32,
                self.lib.clip_bin_offset_i32,
                self.lib.clip_id_i32,
                out_frames,
                out_bins,
                out_max_ep,
                out_at_start.view(torch.uint8),
                out_rv_target,
                out_rev_target,
                out_rev_lead,
                self.last_rst_is_hard.view(torch.uint8),
                W,
                self.n_clusters,
                self.n_bins,
                self.max_episode_steps,
                self.window_bins,
                self.reverse_max_lead,
                self.reverse_top_k,
                self.t1_mom_nkinds,
                self.t1_n_postures,
                self.tier1_lead_min,
                self.tier1_lead_max,
                BIN_SIZE_C=BIN_SIZE,
                PRED_PROB=PREDECESSOR_PROB,
                FR_BS_ITERS=fr_bs,
                RV_BS_ITERS=rv_bs,
                HAS_TIER1=1 if self.has_tier1 else 0,
                TIER1_AFTER_HARD=1 if self.tier1_after_hard else 0,
                num_warps=1,
            )
            return

        # Fallback non-Triton path
        # 1. Base type-balanced cluster draw (always valid non-empty bin)
        c_idx = torch.randint(0, self.n_clusters, (W,), device=dev)
        off = torch.floor(torch.rand((W,), device=dev) * self.cluster_size_f[c_idx]).long()
        off = torch.minimum(off, self.cluster_size[c_idx] - 1)
        base_bins = self.cluster_order[self.cluster_offset[c_idx] + off]
        base_vlen = self.bin_valid_len[base_bins.long()].clamp_min(1)
        base_foff = torch.floor(torch.rand((W,), device=dev) * base_vlen.float()).to(torch.int32)
        base_foff = torch.minimum(base_foff, base_vlen - 1)
        base_frames = self.bin_start[base_bins.long()] + base_foff

        # 2. Beta-Thompson review candidate draw (from pre-built review_cdf)
        u_rv = torch.rand((W,), dtype=torch.float64, device=dev) * (1.0 - 1e-12)
        picked = torch.searchsorted(self.review_cdf, u_rv, right=True).clamp(0, self.n_bins - 1).to(torch.int32)
        prev_b = (picked - 1).clamp_min(0)
        same_clip = self.bin_clip[prev_b.long()] == self.bin_clip[picked.long()]
        go_back = (torch.rand((W,), device=dev) < PREDECESSOR_PROB) & same_clip & (self.bin_valid_len[prev_b.long()] > 0)
        rv_bins_mid = torch.where(go_back, prev_b, picked)
        rv_vlen = self.bin_valid_len[rv_bins_mid.long()].clamp_min(1)
        rv_foff = torch.floor(torch.rand((W,), device=dev) * rv_vlen.float()).to(torch.int32)
        rv_foff = torch.minimum(rv_foff, rv_vlen - 1)
        rv_frames_mid = self.bin_start[rv_bins_mid.long()] + rv_foff

        # 50% of review draws start at clip frame 0 (matching evaluator protocol!)
        rv_head = torch.rand((W,), device=dev) < 0.5
        rv_clips = self.bin_clip[picked.long()].long()
        rv_starts = self.lib.starts_i32[rv_clips]
        rv_start_bins = self.lib.clip_bin_offset_i32[rv_clips]
        rv_frames = torch.where(rv_head, rv_starts, rv_frames_mid)
        rv_bins = torch.where(rv_head, rv_start_bins, rv_bins_mid)
        # Target-window episode length for mid-clip review resets (1 bin after target)
        rv_tgt_end = torch.minimum(
            self.bin_start[picked.long()] + BIN_SIZE * (1 + self.window_bins),
            self.lib.clip_end_i32[rv_clips],
        )
        rv_mid_ep = (rv_tgt_end - rv_frames_mid).clamp(min=BIN_SIZE, max=self.max_episode_steps)

        # 3. Parallel reverse bisection run-up draw (from pre-built reverse_set)
        rlen_f = self.reverse_len[0].float().clamp_min(1.0)
        r_idx = torch.floor(torch.rand((W,), device=dev) * rlen_f).long().clamp(0, self.reverse_top_k - 1)
        rev_tgt = self.reverse_set[r_idx]
        rev_clip = self.bin_clip[rev_tgt.long()].long()
        first_bin = self.lib.clip_bin_offset_i32[rev_clip]
        top = self.reverse_max_lead + 1
        lo = self.lo[rev_tgt.long()]
        hi = self.hi[rev_tgt.long()].clamp_max(top)
        lead = torch.where((hi - lo) > 1, (lo + hi) // 2, hi).clamp(0, self.reverse_max_lead)
        rev_start_bin = torch.maximum(rev_tgt - lead, first_bin)
        rev_frames = self.bin_start[rev_start_bin.long()]
        rev_actual_lead = (rev_tgt - rev_start_bin).to(torch.int32)
        rev_tgt_end = torch.minimum(
            self.bin_start[rev_tgt.long()] + BIN_SIZE * (1 + self.window_bins),
            self.lib.clip_end_i32[rev_clip],
        )
        rev_ep = (rev_tgt_end - rev_frames).clamp(min=BIN_SIZE, max=self.max_episode_steps)

        # 3b. Stage-2 Frontier Practice candidate draw (equal mass per failing clip over [max(start, ff-win), clip_end))
        u_fr = torch.rand((W,), dtype=torch.float64, device=dev) * (1.0 - 1e-12)
        fr_bins = torch.searchsorted(self.frontier_cdf, u_fr, right=True).clamp(0, self.n_bins - 1).to(torch.int32)
        fr_clips = self.bin_clip[fr_bins.long()].long()
        fr_b_lo = self.bin_start[fr_bins.long()]
        fr_b_hi = fr_b_lo + self.bin_valid_len[fr_bins.long()].clamp_min(1)
        fr_lo = torch.maximum(fr_b_lo, self.frontier_lo_frame[fr_clips])
        fr_lo = torch.minimum(fr_lo, (fr_b_hi - 1).clamp_min(fr_b_lo))
        fr_span = (fr_b_hi - fr_lo).clamp_min(1)
        fr_foff = torch.floor(torch.rand((W,), device=dev) * fr_span.float()).to(torch.int32)
        fr_foff = torch.minimum(fr_foff, fr_span - 1)
        fr_frames = fr_lo + fr_foff

        # 4. Combine Tier-1 (Moments/Postures) + Frontier + (Review, Reverse, Base) branchlessly via GPU share scalars!
        sel_t1_m = torch.zeros((W,), dtype=torch.bool, device=dev)
        sel_t1_p = torch.zeros((W,), dtype=torch.bool, device=dev)
        t1_m_frames = base_frames
        t1_m_bins = base_bins
        t1_p_frames = base_frames
        t1_p_bins = base_bins
        if self.has_tier1:
            r_t1 = torch.rand((W,), device=dev)
            m_s = self.tier1_mom_share_t[0]
            p_s = self.tier1_post_share_t[0]
            if self.t1_mom_nkinds > 0:
                sel_t1_m = r_t1 < m_s
                ks = torch.randint(0, self.t1_mom_nkinds, (W,), device=dev)
                kind = self.t1_mom_kinds[ks].long()
                k_lo = self.t1_mom_off[kind]
                k_cnt = (self.t1_mom_off[kind + 1] - k_lo).clamp_min(1)
                m_idx = (k_lo + (torch.floor(torch.rand((W,), device=dev) * k_cnt.float()).to(torch.int32) % k_cnt)).long()
                mc = self.t1_mom_clip[m_idx].long()
                mf = self.t1_mom_first[m_idx]
                ml = self.t1_mom_last[m_idx]
                mf = torch.where((kind == 3) & (torch.rand((W,), device=dev) < 0.5), torch.maximum(mf, ml - 49), mf)
                m_span = (ml - mf + 1).clamp_min(1)
                m_step = mf + (torch.floor(torch.rand((W,), device=dev) * m_span.float()).to(torch.int32) % m_span)
                lead = torch.randint(self.tier1_lead_min, self.tier1_lead_max + 1, (W,), dtype=torch.int32, device=dev)
                local_f = (m_step - lead).clamp_min(0)
                c_sm = self.lib.starts_i32[mc]
                c_em = self.lib.clip_end_i32[mc]
                t1_m_frames = torch.minimum(c_sm + local_f, (c_em - 1).clamp_min(c_sm))
                t1_m_bins = self.lib.clip_bin_offset_i32[mc] + (t1_m_frames - c_sm) // BIN_SIZE
            if self.t1_n_postures > 0:
                sel_t1_p = (~sel_t1_m) & (r_t1 < (m_s + p_s))
                pid = torch.randint(0, self.t1_n_postures, (W,), device=dev)
                p_lo = self.t1_post_off[pid]
                p_cnt = (self.t1_post_off[pid + 1] - p_lo).clamp_min(1)
                p_idx = (p_lo + (torch.floor(torch.rand((W,), device=dev) * p_cnt.float()).to(torch.int32) % p_cnt)).long()
                pc = self.t1_post_clip[p_idx].long()
                pf = self.t1_post_first[p_idx]
                pl = self.t1_post_last[p_idx]
                p_span = (pl - pf + 1).clamp_min(1)
                p_step = pf + (torch.floor(torch.rand((W,), device=dev) * p_span.float()).to(torch.int32) % p_span)
                lead_p = torch.randint(0, self.tier1_lead_max + 1, (W,), dtype=torch.int32, device=dev)
                local_fp = (p_step - lead_p).clamp_min(0)
                c_sp = self.lib.starts_i32[pc]
                c_ep = self.lib.clip_end_i32[pc]
                t1_p_frames = torch.minimum(c_sp + local_fp, (c_ep - 1).clamp_min(c_sp))
                t1_p_bins = self.lib.clip_bin_offset_i32[pc] + (t1_p_frames - c_sp) // BIN_SIZE
        sel_t1 = sel_t1_m | sel_t1_p

        fr_on = self.frontier_active[0]
        fr_s = self.frontier_share_t[0]
        draw = torch.rand((W,), device=dev)
        rev_on = self.review_active[0]
        has_rev = self.reverse_len[0] > 0
        rv_s = self.review_share_t[0]
        rv_plus_rev = self.review_plus_rev_t[0]
        if self.tier1_after_hard:
            sel_fr = fr_on & (torch.rand((W,), device=dev) < fr_s)
            sel_rv = (~sel_fr) & rev_on & (draw < rv_s)
            sel_rev = (~sel_fr) & rev_on & has_rev & (draw >= rv_s) & (draw < rv_plus_rev)
            is_hard = sel_fr | sel_rv | sel_rev
            sel_t1_m = sel_t1_m & (~is_hard)
            sel_t1_p = sel_t1_p & (~is_hard)
            self.last_rst_is_hard.copy_(is_hard)
        else:
            sel_fr = (~sel_t1) & fr_on & (torch.rand((W,), device=dev) < fr_s)
            sel_rv = (~sel_t1) & (~sel_fr) & rev_on & (draw < rv_s)
            sel_rev = (~sel_t1) & (~sel_fr) & rev_on & has_rev & (draw >= rv_s) & (draw < rv_plus_rev)
            self.last_rst_is_hard.copy_(sel_fr | sel_rv | sel_rev)

        frames = torch.where(
            sel_t1_m,
            t1_m_frames,
            torch.where(
                sel_t1_p,
                t1_p_frames,
                torch.where(sel_fr, fr_frames, torch.where(sel_rv, rv_frames, torch.where(sel_rev, rev_frames, base_frames))),
            ),
        )
        bins = torch.where(
            sel_t1_m,
            t1_m_bins,
            torch.where(
                sel_t1_p,
                t1_p_bins,
                torch.where(sel_fr, fr_bins, torch.where(sel_rv, rv_bins, torch.where(sel_rev, rev_start_bin, base_bins))),
            ),
        )
        # Ensure frame is strictly non-terminal (< clip_end)
        f_clip = self.lib.clip_id_i32[frames.long()].long()
        c_end = self.lib.clip_end_i32[f_clip]
        c_start = self.lib.starts_i32[f_clip]
        frames = torch.minimum(frames, (c_end - 1).clamp_min(c_start))

        base_ep = torch.full((W,), self.max_episode_steps, dtype=torch.int32, device=dev)
        max_ep = torch.where(sel_rv & (~rv_head), rv_mid_ep, torch.where(sel_rev, rev_ep, base_ep))
        at_start = frames == c_start
        neg1 = torch.full((W,), -1, dtype=torch.int32, device=dev)
        rv_tgt_out = torch.where(sel_rv & (~rv_head), picked, neg1)
        rev_tgt_out = torch.where(sel_rev, rev_tgt, neg1)

        out_frames.copy_(frames)
        out_bins.copy_(bins)
        out_max_ep.copy_(max_ep)
        out_at_start.copy_(at_start)
        out_rv_target.copy_(rv_tgt_out)
        out_rev_target.copy_(rev_tgt_out)
        out_rev_lead.copy_(torch.where(sel_rev, rev_actual_lead, torch.zeros_like(rev_actual_lead)))

    @torch.no_grad()
    def observe_rollout_graph(
        self,
        frames_pre_h: torch.Tensor,     # [H, W] int32
        frames_post_h: torch.Tensor,    # [H, W] int32
        q_post_h: list[torch.Tensor],   # list of H tensors [W, 36]
        v_post_h: list[torch.Tensor],   # list of H tensors [W, 35]
        pa_post_h: list[torch.Tensor],  # list of H tensors [W, 29]
        ref_qpos_h: torch.Tensor,       # [H, 2*W, 36] (index 0..W is f_post!)
        rew_pure_h: torch.Tensor,       # [H, W] f32
        term_h: torch.Tensor,           # [H, W] bool
        done_h: torch.Tensor,           # [H, W] bool
        max_ep_per_env: torch.Tensor,   # [W] int32 (updated in-place on done!)
        rst_from_start: torch.Tensor,   # [W] bool (at_start | used_carry)
        rst_rv_target: torch.Tensor,    # [W] int32
        rst_rev_target: torch.Tensor,   # [W] int32
        rst_rev_lead: torch.Tensor,     # [W] int32
        rst_max_ep: torch.Tensor,       # [W] int32
        *,
        q_pre_h: list[torch.Tensor] | torch.Tensor | None = None,
        v_pre_h: list[torch.Tensor] | torch.Tensor | None = None,
        pa_pre_h: list[torch.Tensor] | torch.Tensor | None = None,
        hist_pre_h: list[torch.Tensor] | torch.Tensor | None = None,
        hist_post_h: list[torch.Tensor] | torch.Tensor | None = None,
        online_envs: int | None = None,
    ) -> None:
        """Update all per-bin failure/near-miss/deficit/bisection/carry stats inside the CUDA graph."""
        H, W = int(frames_post_h.shape[0]), int(frames_post_h.shape[1])
        dev = self.device
        w_on_pool = (
            (self.oracle_online_envs if online_envs is None else min(int(online_envs), W))
            if self.oracle_pool is not None
            else 0
        )
        need_inline_oracle = (self.oracle_pool is not None) and (w_on_pool > 0 or self.pre_fail_trail is not None)

        if self._use_triton and (not need_inline_oracle):
            q_po_t = _as_hw_view(q_post_h, dev)
            v_po_t = _as_hw_view(v_post_h, dev)
            pa_po_t = _as_hw_view(pa_post_h, dev)
            assert q_po_t is not None and v_po_t is not None and pa_po_t is not None
            f_pre_t = frames_pre_h if frames_pre_h.dtype == torch.int32 else frames_pre_h.to(torch.int32)
            f_po_t = frames_post_h if frames_post_h.dtype == torch.int32 else frames_post_h.to(torch.int32)
            term_t = term_h if term_h.dtype == torch.bool else term_h.to(torch.bool)
            done_t = done_h if done_h.dtype == torch.bool else done_h.to(torch.bool)
            rew_t = rew_pure_h if rew_pure_h.dtype == torch.float32 else rew_pure_h.float()
            rq_t = ref_qpos_h

            has_carry = self.carry_bank is not None
            cap_bin_buf = self._cap_bin_cache.get((H, W))
            if has_carry and cap_bin_buf is None:
                cap_bin_buf = torch.empty((H, W), dtype=torch.int32, device=dev)
                self._cap_bin_cache[(H, W)] = cap_bin_buf

            dec_h = self.decay_per_step ** H
            n_max_dz = max(self.n_bins, CARRY_SLOTS if has_carry else 0)
            block_dz = 1024
            _curr_decay_and_zero_kernel[(triton.cdiv(n_max_dz, block_dz),)](
                self.failures,
                self.visits,
                self.deficits,
                self.near,
                self.sim_failures,
                self.fs_visits,
                self.fs_failures,
                self._ret_sum_buf,
                self._ret_cnt_buf,
                self._fell_cnt_buf,
                self._carry_winner,
                float(dec_h),
                self.n_bins,
                CARRY_SLOTS_C=CARRY_SLOTS,
                HAS_CARRY=1 if has_carry else 0,
                BLOCK=block_dz,
                num_warps=4,
            )

            block_w = 4
            _curr_env_rollout_fused_kernel[(triton.cdiv(W, block_w),)](
                f_pre_t, int(f_pre_t.stride(0)), int(f_pre_t.stride(1)),
                f_po_t, int(f_po_t.stride(0)), int(f_po_t.stride(1)),
                q_po_t, int(q_po_t.stride(0)), int(q_po_t.stride(1)),
                rq_t, int(rq_t.stride(0)), int(rq_t.stride(1)),
                rew_t, int(rew_t.stride(0)), int(rew_t.stride(1)),
                term_t.view(torch.uint8), int(term_t.stride(0)), int(term_t.stride(1)),
                done_t.view(torch.uint8), int(done_t.stride(0)), int(done_t.stride(1)),
                rst_from_start.view(torch.uint8),
                rst_rv_target,
                rst_rev_target,
                rst_rev_lead,
                rst_max_ep,
                self.env_from_start.view(torch.uint8),
                self.env_rv_target,
                self.env_rev_target,
                self.env_rev_lead,
                max_ep_per_env,
                self.lo,
                self.hi,
                self.lib.clip_id_i32,
                self.lib.starts_i32,
                self.lib.clip_end_i32,
                self.lib.clip_bin_offset_i32,
                self.lib.last_i32,
                self.bin_clip,
                self.bin_start,
                self.failures,
                self.visits,
                self.sim_failures,
                self.fs_visits,
                self.fs_failures,
                self.flag_visits,
                self.deficits,
                self.near,
                self._ret_sum_buf,
                self._ret_cnt_buf,
                self.rv_falls,
                self.rv_safe,
                self._fell_cnt_buf,
                cap_bin_buf if has_carry else self._dummy_i32,
                self._carry_winner,
                H,
                W,
                TOP_LEAD=self.reverse_max_lead + 1,
                CARRY_MASK=self.carry_bank.mask if has_carry else 0,
                BIN_SIZE_C=BIN_SIZE,
                INV_MAX_REW=1.0 / float(MAX_REWARD),
                HAS_CARRY=1 if has_carry else 0,
                BLOCK_W=block_w,
                num_warps=1,
            )

            if has_carry:
                assert self.carry_bank is not None and cap_bin_buf is not None
                _curr_carry_write_kernel[(W,)](
                    cap_bin_buf,
                    self._carry_winner,
                    q_po_t, int(q_po_t.stride(0)), int(q_po_t.stride(1)),
                    v_po_t, int(v_po_t.stride(0)), int(v_po_t.stride(1)),
                    pa_po_t, int(pa_po_t.stride(0)), int(pa_po_t.stride(1)),
                    f_po_t, int(f_po_t.stride(0)), int(f_po_t.stride(1)),
                    self.carry_bank.p_f32,
                    self.carry_bank.state_f16,
                    self.carry_bank.frame_i32,
                    self.carry_bank.bin_i32,
                    H,
                    W,
                    CARRY_MASK=self.carry_bank.mask,
                    num_warps=4,
                )

            _curr_bin_post_update_kernel[(triton.cdiv(self.n_bins, 1024),)](
                self._ret_sum_buf,
                self._ret_cnt_buf,
                self.bin_return_stat,
                self._fell_cnt_buf,
                self.rv_falls,
                self.rv_safe,
                self.rv_member.view(torch.uint8),
                self.rv_level,
                self.nonempty.view(torch.uint8),
                self.mirror_bin,
                self.mirror_has,
                self.n_bins,
                FALLS_TO_JOIN_F=float(FALLS_TO_JOIN),
                RV_LEVELS_F=float(self.rv_levels),
                BLOCK=1024,
                num_warps=4,
            )
            return

        n_hw = H * W
        ones = self._ones_cache.get(n_hw)
        if ones is None:
            ones = torch.ones((n_hw,), dtype=torch.float32, device=dev)
            self._ones_cache[n_hw] = ones

        # Apply H-step exponential decay once per rollout (exact match to DECAY^H!)
        dec_h = self.decay_per_step ** H
        self.failures.mul_(dec_h)
        self.visits.mul_(dec_h)
        self.deficits.mul_(dec_h)
        self.near.mul_(dec_h)
        self.sim_failures.mul_(dec_h)
        self.fs_visits.mul_(dec_h)
        self.fs_failures.mul_(dec_h)

        # Track per-step env_from_start, reverse-bisection updates, and carried-state capture
        fs_mask_h = torch.empty((H, W), dtype=torch.float32, device=dev)
        dummy_bin = torch.full((W,), self.n_bins, dtype=torch.long, device=dev)
        top = self.reverse_max_lead + 1
        neg1 = torch.full((W,), -1, dtype=torch.int32, device=dev)

        for k in range(H):
            fk_pre = frames_pre_h[k]
            fk_post = frames_post_h[k]
            tk = term_h[k]
            dk = done_h[k]
            fs_mask_h[k].copy_(self.env_from_start.float())

            # Reverse bisection pass/fail update
            rev_t = self.env_rev_target
            rev_act = rev_t >= 0
            t_c = rev_t.clamp_min(0).long()
            t_clip = self.bin_clip[t_c].long()
            t_pass_frame = torch.minimum(self.bin_start[t_c] + BIN_SIZE, self.lib.clip_end_i32[t_clip])
            passed = rev_act & (fk_post >= t_pass_frame) & (~tk)
            failed = rev_act & tk & (~passed)

            lead = self.env_rev_lead
            lo = self.lo[t_c]
            hi = self.hi[t_c].clamp_max(top)
            room = (t_c - self.lib.clip_bin_offset_i32[t_clip].long()).to(torch.int32)
            lo_p = torch.maximum(lo, lead)
            hi_p = torch.where(hi <= lo_p, torch.where(lead >= room, lo_p + 1, torch.full_like(hi, top)), hi)
            hi_f = torch.minimum(hi, lead)
            lo_f = torch.where(lo >= hi_f, hi_f - 1, lo)

            idx_p = torch.where(passed, t_c, dummy_bin)
            idx_f = torch.where(failed, t_c, dummy_bin)
            self.lo.scatter_(0, idx_p, lo_p)
            self.hi.scatter_(0, idx_p, hi_p)
            self.lo.scatter_(0, idx_f, lo_f)
            self.hi.scatter_(0, idx_f, hi_f)
            self.env_rev_target.copy_(torch.where(passed | failed, neg1, self.env_rev_target))

            # Capture carried states when a frame-0 episode crosses into a new 1s bin cleanly!
            need_bin_cap = (self.carry_bank is not None) or (self.oracle_pool is not None)
            if need_bin_cap:
                b_pre = self.lib.frame_to_bin(fk_pre).to(torch.int32)
                b_post = self.lib.frame_to_bin(fk_post).to(torch.int32)
                c_end = self.lib.last_i32[fk_post.long()]
                cap = self.env_from_start & (b_post != b_pre) & (~tk) & (~dk) & (fk_post < c_end)
                if self.carry_bank is not None:
                    self.carry_bank.write_batch(q_post_h[k], v_post_h[k], pa_post_h[k], fk_post, b_post, cap)
                if self.oracle_pool is not None:
                    w_on = self.oracle_online_envs if online_envs is None else min(int(online_envs), W)
                    if w_on > 0:
                        self.oracle_pool.push_states(
                            q_post_h[k][:w_on],
                            v_post_h[k][:w_on],
                            fk_post[:w_on],
                            pa_post_h[k][:w_on],
                            hist_post_h[k][:w_on] if hist_post_h is not None else None,
                            is_hard=False,
                            clip_id=self.lib.clip_id_i32[fk_post[:w_on].long()],
                            valid_mask=cap[:w_on],
                        )

            # Capture exact pre-failure window states [t_fail - lead_max .. t_fail - lead_min] into OracleStatePool
            if self.oracle_pool is not None and self.pre_fail_trail is not None:
                w_on = self.pre_fail_trail.num_envs
                if w_on <= W:
                    if q_pre_h is not None and v_pre_h is not None and pa_pre_h is not None:
                        self.pre_fail_trail.step_record_and_capture(
                            q_pre_h[k][:w_on],
                            v_pre_h[k][:w_on],
                            pa_pre_h[k][:w_on],
                            fk_pre[:w_on],
                            tk[:w_on],
                            dk[:w_on],
                            self.oracle_pool,
                            prop_or_hist_pre=hist_pre_h[k][:w_on] if hist_pre_h is not None else None,
                            clip_id_pre=self.lib.clip_id_i32[fk_pre[:w_on].long()],
                        )
                    else:
                        self.pre_fail_trail.step_capture_then_record_post(
                            q_post_h[k][:w_on],
                            v_post_h[k][:w_on],
                            pa_post_h[k][:w_on],
                            fk_post[:w_on],
                            tk[:w_on],
                            dk[:w_on],
                            self.oracle_pool,
                            prop_or_hist_post=hist_post_h[k][:w_on] if hist_post_h is not None else None,
                            clip_id_post=self.lib.clip_id_i32[fk_post[:w_on].long()],
                        )

            # Update per-env state on episode reset
            torch.where(dk, rst_from_start, self.env_from_start, out=self.env_from_start)
            torch.where(dk, rst_rv_target, self.env_rv_target, out=self.env_rv_target)
            torch.where(dk, rst_rev_target, self.env_rev_target, out=self.env_rev_target)
            torch.where(dk, rst_rev_lead, self.env_rev_lead, out=self.env_rev_lead)
            torch.where(dk, rst_max_ep, max_ep_per_env, out=max_ep_per_env)

        # Batched scatter-add of all H*W steps into per-bin stats (fast single sweep!)
        bins_hw = self.lib.frame_to_bin(frames_post_h.reshape(-1))
        hard_hw = term_h.reshape(-1).float()
        fs_hw = fs_mask_h.reshape(-1)
        deficit_hw = (1.0 - rew_pure_h.reshape(-1) / MAX_REWARD).clamp(0.0, 1.0)

        # Exact near-miss margin from q_post & ref_qpos (xyzw quaternion: R_zz = 1 - 2*(qx^2 + qy^2)!)
        q_stack = torch.stack(q_post_h, dim=0)            # [H, W, 36]
        rq_stack = ref_qpos_h[:, :W, :]                   # [H, W, 36]
        dz = (rq_stack[..., 2] - q_stack[..., 2]).abs()
        rzz_sim = 1.0 - 2.0 * (q_stack[..., 3] ** 2 + q_stack[..., 4] ** 2)
        rzz_ref = 1.0 - 2.0 * (rq_stack[..., 3] ** 2 + rq_stack[..., 4] ** 2)
        dtilt = (rzz_ref - rzz_sim).abs()
        margin = torch.maximum(dz / TERM_HEIGHT, dtilt / TERM_TILT).reshape(-1)
        near_hw = ((margin - NEAR_MISS_START) / (1.0 - NEAR_MISS_START)).clamp(0.0, 1.0) * (1.0 - hard_hw)

        self.failures.scatter_add_(0, bins_hw, hard_hw)
        self.visits.scatter_add_(0, bins_hw, ones)
        self.sim_failures.scatter_add_(0, bins_hw, hard_hw)
        self.fs_visits.scatter_add_(0, bins_hw, fs_hw)
        self.fs_failures.scatter_add_(0, bins_hw, hard_hw * fs_hw)
        self.flag_visits.scatter_add_(0, bins_hw, ones)
        self.deficits.scatter_add_(0, bins_hw, deficit_hw)
        self.near.scatter_add_(0, bins_hw, near_hw)

        # Update per-bin normalized return EMA (rate=0.1) for hard_floor_q return-softmax
        norm_ret_hw = (rew_pure_h.reshape(-1) / MAX_REWARD).clamp(0.0, 1.0) * (1.0 - hard_hw)
        self._ret_sum_buf.zero_()
        self._ret_cnt_buf.zero_()
        self._ret_sum_buf.scatter_add_(0, bins_hw, norm_ret_hw)
        self._ret_cnt_buf.scatter_add_(0, bins_hw, ones)
        has_r = self._ret_cnt_buf > 0.0
        mean_r = self._ret_sum_buf / self._ret_cnt_buf.clamp_min(1.0)
        self.bin_return_stat.copy_(torch.where(has_r, 0.9 * self.bin_return_stat + 0.1 * mean_r, self.bin_return_stat))

        # Review levels tracking
        self.rv_falls.scatter_add_(0, bins_hw, hard_hw)
        self.rv_safe.scatter_add_(0, bins_hw, (1.0 - hard_hw) * (1.0 / float(BIN_SIZE)))
        # Reset rv_safe where a fall occurred
        fell_cnt = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        fell_cnt.scatter_add_(0, bins_hw, hard_hw)
        fell = fell_cnt > 0.0
        self.rv_safe.masked_fill_(fell, 0.0)
        join = self._with_twins(self.rv_falls >= FALLS_TO_JOIN) & (~self.rv_member) & self.nonempty
        self.rv_member.logical_or_(join)
        self.rv_safe.masked_fill_(join, 0.0)
        self.rv_level.copy_(torch.where(join | (fell & self.rv_member), torch.ones_like(self.rv_level), self.rv_level))
        up = self.rv_member & (self.rv_safe >= 1.0 - 1e-4)
        self.rv_level.add_(up.float()).clamp_(max=float(self.rv_levels))
        self.rv_safe.sub_(up.float()).clamp_min_(0.0)

    @torch.no_grad()
    def refresh_caches(
        self,
        current_iter: int,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        total_iters: int | None = None,
    ) -> None:
        """Called OUTSIDE CUDA graph every 10 iterations: updates schedule, hazard, Beta-Thompson CDF & reverse set."""
        self.iter_count = int(current_iter)
        if wall_s is not None or progress is not None or total_iters is not None:
            self.update_schedule(
                wall_s=wall_s,
                progress=progress,
                current_iter=current_iter,
                total_iters=total_iters,
            )

        if current_iter < self.start_iters:
            self.review_active.fill_(False)
            return

        # 1. Per-bin failure hazard (mirror-pooled, fused 1-kernel Triton + bit-exact 0.06ms radix quantile!)
        if self._use_triton:
            self._mean_def_buf[0].copy_(self.deficits.sum() / self.visits.sum().clamp_min(1e-30))
            _curr_compute_hazard_kernel[(triton.cdiv(self.n_bins, 1024),)](
                self.failures,
                self.visits,
                self.deficits,
                self.near,
                self.mirror_bin,
                self.mirror_has,
                self.nonempty.view(torch.uint8),
                self._mean_def_buf,
                self.last_hazard,
                self.n_bins,
                float(self.deficit_weight),
                float(self.near_miss_weight),
                float(self.severity_power),
                SEV_POW_IS_2=(abs(self.severity_power - 2.0) < 1e-9),
                BIN_SIZE_F=float(BIN_SIZE),
                BLOCK=1024,
                num_warps=4,
            )
            hazard = self.last_hazard
            if self.hard_floor_q > 0.0:
                cap_h = self._gpu_quantile(hazard, 1.0 - self.hard_floor_q, mask=self.nonempty)
                torch.minimum(hazard, cap_h, out=hazard)
        else:
            failures = self._pool(self.failures)
            visits = self._pool(self.visits)
            hazard = failures / (visits / float(BIN_SIZE) + 1.0)
            deficits = self._pool(self.deficits)
            mean_def = self.deficits.sum() / self.visits.sum().clamp_min(1e-30)
            excess = (deficits - mean_def * visits).clamp_min(0.0) / (visits + float(BIN_SIZE))
            hazard = hazard + self.deficit_weight * excess
            hazard = hazard + self.near_miss_weight * (self._pool(self.near) / float(BIN_SIZE)) / (visits / float(BIN_SIZE) + 1.0)
            hazard = torch.where(self.nonempty, hazard.pow(self.severity_power), torch.zeros_like(hazard))
            if self.hard_floor_q > 0.0:
                cap_h = self._gpu_quantile(hazard, 1.0 - self.hard_floor_q, mask=self.nonempty)
                hazard = torch.minimum(hazard, cap_h)
            self.last_hazard.copy_(hazard)

        rf_mode = self.is_real_falls_only_active
        sf = self.sim_failures

        # Helper to write compact [<=rv_capacity] review CDF (zero 1M-bin fp64 cumsum!)
        def _commit_review_cdf(top_idx: torch.Tensor, weights_f64: torch.Tensor) -> None:
            k = int(top_idx.numel())
            self.review_bins_compact[:k].copy_(top_idx.to(torch.int32))
            if k < self.rv_capacity:
                self.review_bins_compact[k:].copy_(top_idx[0].to(torch.int32))
            cdf_k = torch.cumsum(weights_f64, dim=0)
            cdf_k.div_(cdf_k[-1].clamp_min(1e-30))
            cdf_k[-1].fill_(1.0)
            self.review_cdf_compact[:k].copy_(cdf_k)
            if k < self.rv_capacity:
                self.review_cdf_compact[k:].fill_(1.0)
            self.review_len.fill_(k)
            self.review_active.fill_(True)
            if not self._use_triton:
                w_full = torch.zeros((self.n_bins,), dtype=torch.float64, device=self.device)
                w_full[top_idx] = weights_f64
                torch.cumsum(w_full, dim=0, out=self.review_cdf)
                self.review_cdf.div_(self.review_cdf[-1].clamp_min(1e-30))
                self.review_cdf[-1].fill_(1.0)

        # 2. Beta-Thompson sampling over review candidates
        rf_idx_cached: torch.Tensor | None = None
        rf_sev_cached: torch.Tensor | None = None
        rf_cand_mask: torch.Tensor | None = None
        if rf_mode:
            # Pure Real-Fall Priority Mode: use exam-cached indices (zero 1M-bin .nonzero() every 10 iters!)
            if self._exam_idx_cached and self._exam_real_fall_idx.numel() > 0:
                idx = self._exam_real_fall_idx
                sev_vec = self.exam_real_fall_severity
                rf_cand_mask = self.exam_real_fall_flag
            elif self._exam_idx_cached and self.exam_count > 0 and self._exam_worst_margin_idx.numel() > 0:
                idx = self._exam_worst_margin_idx
                sev_vec = self.exam_worst_margin_severity
                rf_cand_mask = self.exam_worst_margin_flag
            elif (not self._exam_idx_cached) and bool(self.exam_real_fall_flag.any()):
                cand = self.exam_real_fall_flag & self.nonempty
                idx = cand.nonzero(as_tuple=False).flatten()
                sev_vec = self.exam_real_fall_severity
                rf_cand_mask = cand
            elif (not self._exam_idx_cached) and self.exam_count > 0 and bool(self.exam_worst_margin_flag.any()):
                cand = self.exam_worst_margin_flag & self.nonempty
                idx = cand.nonzero(as_tuple=False).flatten()
                sev_vec = self.exam_worst_margin_severity
                rf_cand_mask = cand
            else:
                cand = (sf >= 1.0) & self.nonempty
                idx = cand.nonzero(as_tuple=False).flatten()
                sev_vec = sf
                rf_cand_mask = cand
            rf_idx_cached = idx
            rf_sev_cached = sev_vec

            if idx.numel() > 0:
                f = sf[idx] + 1.0  # +1 real-physics exam fall prior
                n = self.fs_visits[idx] / float(BIN_SIZE) + (sf[idx] - self.fs_failures[idx]).clamp_min(0.0) + 1.0
                m = (f.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1.0 - 1e-4)
                a = (f + m).clamp_min(1e-3)
                b = ((n + 1.0 - f).clamp_min(0.0) + (1.0 - m)).clamp_min(1e-3)
                draw = torch.distributions.Beta(a, b, validate_args=False).sample()
                k = min(self.rv_capacity, int(idx.numel()))
                top_vals, top_pos = torch.topk(draw, k)
                top_idx = idx[top_pos]
                sev_mult = 1.0 + 0.25 * sev_vec[top_idx].clamp(0.0, 4.0)
                _commit_review_cdf(top_idx, (top_vals.clamp_min(0.05) * sev_mult).to(torch.float64))
            else:
                self.review_active.fill_(False)
        else:
            cand = (self.ucb_flag | (sf >= 0.5)) & self.nonempty
            idx = cand.nonzero(as_tuple=False).flatten()
            if idx.numel() > 0:
                f = sf[idx]
                n = self.fs_visits[idx] / float(BIN_SIZE) + (f - self.fs_failures[idx]).clamp_min(0.0)
                m = (f.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1.0 - 1e-4)
                a = (f + m).clamp_min(1e-3)
                b = ((n + 1.0 - f).clamp_min(0.0) + (1.0 - m)).clamp_min(1e-3)
                draw = torch.distributions.Beta(a, b, validate_args=False).sample()
                k = min(self.rv_capacity, int(idx.numel()))
                top_idx = idx[torch.topk(draw, k).indices]
                _commit_review_cdf(top_idx, torch.ones((k,), dtype=torch.float64, device=self.device))
            else:
                self.review_active.fill_(False)

        # 3. Reverse-bisection target set (sparse topk over active candidates instead of 1M-bin topk!)
        k_rev = min(self.reverse_top_k, self.n_bins)
        if rf_mode:
            assert rf_idx_cached is not None and rf_sev_cached is not None
            n_cand = int(rf_idx_cached.numel())
            k_eff = min(k_rev, n_cand)
            if k_eff <= 0:
                self.reverse_len.fill_(0)
                self._reverse_len_host = 0
                return
            cur_len = self._reverse_len_host
            if cur_len > 0:
                prev = self.reverse_set[:cur_len].long()
                top = self.reverse_max_lead + 1
                lo_p, hi_p = self.lo[prev], self.hi[prev].clamp_max(top)
                started = (lo_p >= 0) | (hi_p < top)
                keep_mask = started & ((hi_p - lo_p) > 1)
                if rf_cand_mask is not None:
                    keep_mask = keep_mask & rf_cand_mask[prev]
                keep = prev[keep_mask][: max(k_eff // 2, 1)]
            else:
                keep = torch.zeros((0,), dtype=torch.long, device=self.device)
            n_need = k_eff - int(keep.numel())
            sc_cand = (
                (rf_sev_cached[rf_idx_cached] + 0.1 * sf[rf_idx_cached] + 1e-6)
                if rf_sev_cached is not sf
                else (sf[rf_idx_cached] + 1e-6)
            )
            k_pick = min(k_eff + int(keep.numel()), n_cand)
            cand_r = rf_idx_cached[torch.topk(sc_cand, k_pick, sorted=True).indices]
            if keep.numel() > 0:
                cand_r = cand_r[~torch.isin(cand_r, keep)]
            chosen = torch.cat((keep, cand_r[:n_need]))
            n_ch = int(chosen.numel())
            if n_ch > 0:
                self.reverse_set[:n_ch].copy_(chosen.to(torch.int32))
                if n_ch < self.reverse_top_k:
                    self.reverse_set[n_ch:].copy_(chosen[0].to(torch.int32))
            self.reverse_len.fill_(n_ch)
            self._reverse_len_host = n_ch
            return

        sim = self.sim_failures
        if bool((sim >= 1.0).any()):
            unver = (self.flag_visits < self.unverified_steps) & (sim < 1.0) & self.nonempty
            h_rev = torch.where(
                sim >= 1.0,
                sim + hazard.max() + 1.0,
                torch.where(unver, hazard.clamp_min(1e-12), torch.zeros_like(hazard)),
            )
            n_elig = int(((sim >= 1.0) | unver).sum().item())
            k_eff = min(k_rev, max(n_elig, 0))
        else:
            h_rev = hazard
            k_eff = min(k_rev, int((hazard > 0.0).sum().item()))

        if k_eff <= 0:
            self.reverse_len.fill_(0)
            self._reverse_len_host = 0
            return

        cur_len = self._reverse_len_host
        if cur_len > 0:
            prev = self.reverse_set[:cur_len].long()
            top = self.reverse_max_lead + 1
            lo_p, hi_p = self.lo[prev], self.hi[prev].clamp_max(top)
            started = (lo_p >= 0) | (hi_p < top)
            keep_mask = started & ((hi_p - lo_p) > 1)
            keep = prev[keep_mask][: max(k_eff // 2, 1)]
        else:
            keep = torch.zeros((0,), dtype=torch.long, device=self.device)

        n_need = k_eff - int(keep.numel())
        cand_r = torch.topk(h_rev, min(k_eff + int(keep.numel()), self.n_bins), sorted=True).indices
        if keep.numel() > 0:
            cand_r = cand_r[~torch.isin(cand_r, keep)]
        chosen = torch.cat((keep, cand_r[:n_need]))
        n_ch = int(chosen.numel())
        if n_ch > 0:
            self.reverse_set[:n_ch].copy_(chosen.to(torch.int32))
            if n_ch < self.reverse_top_k:
                self.reverse_set[n_ch:].copy_(chosen[0].to(torch.int32))
        self.reverse_len.fill_(n_ch)
        self._reverse_len_host = n_ch

    @torch.no_grad()
    def observe_exam(
        self,
        bin_peak: torch.Tensor,
        clip_risk: torch.Tensor,
        clip_body_peak: torch.Tensor,
        peak_frame: torch.Tensor,
        *,
        fail_frame: torch.Tensor | None = None,
        swept_this_round: torch.Tensor | None = None,
        clip_ori_bad_steps: torch.Tensor | None = None,
        ori_bad_thresh: int = STRICT_ORI_MAX_BAD_STEPS,
        track_ori_bad: bool = False,
        risk_thresh: float = 0.60,
        fall_boost: float = 0.0,
        real_falls_only: bool | None = None,
        top_k_worst: int | None = None,
    ) -> dict[str, int | bool]:
        """Integrate a G1CUDA full-library real-physics exam into failure review & reverse bisection.

        When `swept_this_round` is provided (incremental sweeps), ONLY clips verified clean in THIS round
        (swept_this_round & ~real_falls [& ~ori_fail_clips]) can graduate out of the review pool; unswept
        clips retain historical risk for ranking only and are never prematurely cleared. Unselected real
        falls outside `top_k_worst` also never exit the review pool.
        """
        self.exam_count += 1
        dev = self.device

        if swept_this_round is None:
            swept_mask = torch.ones((self.n_clips,), dtype=torch.bool, device=dev)
        else:
            swept_mask = swept_this_round.to(device=dev, dtype=torch.bool)

        # Opt-in independent SO(3) root-orientation exceedance signal (> 57 deg for > ori_bad_thresh steps)
        if track_ori_bad and clip_ori_bad_steps is not None:
            ori_steps = clip_ori_bad_steps.to(device=dev, dtype=torch.int32)
            ori_fail_clips = ori_steps > int(ori_bad_thresh)
            ori_sev = (ori_steps.float() / float(max(int(ori_bad_thresh), 1))).clamp_min(1.0)
        else:
            ori_fail_clips = torch.zeros((self.n_clips,), dtype=torch.bool, device=dev)
            ori_sev = torch.zeros((self.n_clips,), dtype=torch.float32, device=dev)
        n_ori_bad = int(ori_fail_clips.sum().item())

        # Compute exam scores & real falls unconditionally (stored even in Stage 1 so Stage 2 switches seamlessly!)
        score = clip_risk + clip_body_peak / TERM_HEIGHT
        real_falls = clip_risk >= 1.0
        fail_clips = (score > float(risk_thresh)) | real_falls | ori_fail_clips
        n_real = int(real_falls.sum().item())

        eff_top_k = self.real_fall_top_k if top_k_worst is None else int(max(top_k_worst, 0))
        if eff_top_k > 0 and n_real > eff_top_k:
            rf_scores = torch.where(real_falls, score, torch.full_like(score, -1.0))
            top_c = torch.topk(rf_scores, eff_top_k).indices
            rf_clips = torch.zeros_like(real_falls)
            rf_clips[top_c] = True
        else:
            rf_clips = real_falls

        # Pure real-fall (+ opt-in independent SO(3) exceedance) bin map + severity
        rf_issue_clips = rf_clips | ori_fail_clips
        rf_issue_score = torch.where(ori_fail_clips, torch.maximum(score, ori_sev), score)
        rf_flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=dev)
        rf_sev = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        if bool(rf_issue_clips.any()):
            rf_pf = peak_frame[rf_issue_clips]
            rf_fb = self.lib.frame_to_bin(rf_pf)
            rf_flag[rf_fb] = True
            rf_sev.scatter_reduce_(0, rf_fb, rf_issue_score[rf_issue_clips].float(), reduce="amax", include_self=True)
        if self.real_fall_mirror_twins:
            rf_flag = self._with_twins(rf_flag)
            rf_sev = torch.maximum(rf_sev, self.mirror_has * rf_sev[self.mirror_bin])
        rf_flag = rf_flag & self.nonempty
        self.exam_real_fall_flag.copy_(rf_flag)
        self.exam_real_fall_severity.copy_(torch.where(rf_flag, rf_sev, torch.zeros_like(rf_sev)))
        self._exam_real_fall_idx = rf_flag.nonzero(as_tuple=False).flatten()

        # Worst-margin top-K fallback (used ONLY if 0 clips fell in Pure Real-Fall mode so review never starves!)
        k_fb = eff_top_k if eff_top_k > 0 else self.real_fall_fallback_top_k
        wm_flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=dev)
        wm_sev = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        if k_fb > 0 and self.n_clips > 0:
            n_pos = int((score > 0.0).sum().item())
            k_sel = min(k_fb, n_pos)
            if k_sel > 0:
                top_wm = torch.topk(score, k_sel).indices
                wm_fb = self.lib.frame_to_bin(peak_frame[top_wm])
                wm_flag[wm_fb] = True
                wm_sev.scatter_reduce_(0, wm_fb, score[top_wm].float(), reduce="amax", include_self=True)
                if self.real_fall_mirror_twins:
                    wm_flag = self._with_twins(wm_flag)
                    wm_sev = torch.maximum(wm_sev, self.mirror_has * wm_sev[self.mirror_bin])
                wm_flag = wm_flag & self.nonempty
        self.exam_worst_margin_flag.copy_(wm_flag)
        self.exam_worst_margin_severity.copy_(torch.where(wm_flag, wm_sev, torch.zeros_like(wm_sev)))
        self._exam_worst_margin_idx = wm_flag.nonzero(as_tuple=False).flatten()
        self._exam_idx_cached = True

        rf_mode = self.is_real_falls_only_active if real_falls_only is None else bool(real_falls_only)

        if rf_mode:
            # Pure Real-Fall Priority Mode (+ opt-in SO(3) exceedance): laser-focus strictly on actual exam issues
            active_flag = rf_flag if bool(rf_flag.any()) else wm_flag
            self.ucb_flag.copy_(active_flag)
            self._burst_join(active_flag)
            eff_boost = float(fall_boost) if float(fall_boost) > 0.0 else 2.0
            if bool(active_flag.any()):
                boost_t = torch.full_like(self.sim_failures, eff_boost)
                self.sim_failures.copy_(torch.where(active_flag, torch.maximum(self.sim_failures, boost_t), self.sim_failures))
                self.fs_visits.copy_(torch.where(active_flag, self.fs_visits * 0.25, self.fs_visits))

            # Strictly require swept_this_round AND clean on ALL real_falls (even outside top-k) & SO(3)!
            verified_clean_clips = swept_mask & (~real_falls) & (~ori_fail_clips)
            clean_bins = verified_clean_clips[self.bin_clip.long()]
            leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
            self.rv_member.logical_and_(~leave)
            self.rv_falls.masked_fill_(leave, 0.0)
            self.rv_level.masked_fill_(leave, 0.0)
            self.rv_safe.masked_fill_(leave, 0.0)
        else:
            # Stage-1 / legacy behavior: fractional near-miss + risk_thresh flags + multi-exam union
            near = ((bin_peak - NEAR_MISS_START) / (1.0 - NEAR_MISS_START)).clamp(0.0, 1.0)
            self.failures.add_(near)
            near_bins = self._with_twins(bin_peak > NEAR_MISS_START) & self.nonempty
            self._burst_join(near_bins)

            flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=dev)
            if bool(fail_clips.any()):
                pf = peak_frame[fail_clips]
                fb = self.lib.frame_to_bin(pf)
                flag[fb] = True
            flag = self._with_twins(flag) & self.nonempty

            if float(fall_boost) > 0.0 and bool(rf_issue_clips.any()):
                boost_t = torch.full_like(self.sim_failures, float(fall_boost))
                self.sim_failures.copy_(torch.where(rf_flag, torch.maximum(self.sim_failures, boost_t), self.sim_failures))
                self.fs_visits.copy_(torch.where(rf_flag, self.fs_visits * 0.25, self.fs_visits))

            self.recent_flags.append(flag.clone())
            if len(self.recent_flags) > self.review_recent:
                del self.recent_flags[:-self.review_recent]
            union_flag = flag.clone()
            for prev_f in self.recent_flags[:-1]:
                union_flag.logical_or_(prev_f)
            self.ucb_flag.copy_(union_flag)
            self._burst_join(flag)

            verified_clean_clips = swept_mask & (~fail_clips) & (~ori_fail_clips)
            clean_bins = verified_clean_clips[self.bin_clip.long()]
            leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
            self.rv_member.logical_and_(~leave)
            self.rv_falls.masked_fill_(leave, 0.0)
            self.rv_level.masked_fill_(leave, 0.0)
            self.rv_safe.masked_fill_(leave, 0.0)

        # Update per-clip real failure frames (preserving historical frames for unswept clips) and rebuild Frontier CDF
        if fail_frame is not None:
            ff_in = fail_frame.to(device=dev, dtype=torch.int32)
            self.clip_fail_frame.copy_(torch.where(swept_mask, ff_in, self.clip_fail_frame))
        else:
            neg1_c = torch.full((self.n_clips,), -1, dtype=torch.int32, device=dev)
            ff_in = torch.where(real_falls, peak_frame.to(torch.int32), neg1_c)
            self.clip_fail_frame.copy_(torch.where(swept_mask, ff_in, self.clip_fail_frame))
        self.rebuild_frontier_cdf()

        return {
            "n_fail_risk": int(fail_clips.sum().item()),
            "n_real_falls": n_real,
            "n_ori_bad_clips": n_ori_bad,
            "n_swept_clips": int(swept_mask.sum().item()),
            "n_real_fall_bins": int(rf_flag.sum().item()),
            "n_cand_bins": int(self.ucb_flag.sum().item()),
            "n_review_bins": int(self.rv_member.sum().item()),
            "n_graduated": int(leave.sum().item()),
            "n_frontier_clips": int(self.n_frontier_clips),
            "real_falls_only_active": bool(rf_mode),
        }

    def _burst_join(self, j: torch.Tensor) -> None:
        self.flag_visits.masked_fill_(j, 0.0)
        new_j = j & (~self.rv_member)
        self.rv_member.logical_or_(new_j)
        self.rv_safe.masked_fill_(new_j, 0.0)
        self.rv_level.masked_fill_(new_j, 1.0)


def _exam_norm_type_id(mod: Any) -> int | None:
    cname = type(mod).__name__
    if cname == "UnitRMSNorm":
        return 0
    if cname == "UnitLayerNorm":
        return 1
    return None


def _exam_act_type_id(act: str) -> int | None:
    if act == "silu":
        return 1
    if act == "relu":
        return 2
    if act == "elu":
        return 3
    return None


def _exam_block_and_warps(dim: int) -> tuple[int, int]:
    bd = max(64, 1 << (int(dim) - 1).bit_length())
    warps = {64: 2, 128: 2, 256: 2, 512: 4, 1024: 4, 2048: 8, 4096: 16}.get(bd, 4)
    return bd, warps


class _ExamFastActor:
    """Fixed-address fused BF16/FP32 Triton+cuBLAS inference runner for `FlashSACActor` in Exam.

    Pre-transposes weights ONCE per `run_exam` into fixed-address GPU buffers (keeping the
    Exam CUDA Graph valid across rounds), fuses every `UnitRMSNorm`/`UnitLayerNorm + Act`,
    fuses `goal_out_tanh + concat + embedder.norm`, fuses `last_pyramid_norm_act + post_norm`,
    and skips the unused `std` head when `deterministic=True` (~4.1x faster than eager autocast).
    """

    @staticmethod
    def can_accelerate(actor_mod: Any) -> bool:
        if not _HAS_TRITON:
            return False
        if not (hasattr(actor_mod, "embedder") and hasattr(actor_mod, "post_norm") and hasattr(actor_mod, "predictor")):
            return False
        if _exam_act_type_id(str(getattr(actor_mod, "act", ""))) is None:
            return False
        if _exam_norm_type_id(actor_mod.post_norm) != 0:
            return False
        if _exam_norm_type_id(actor_mod.embedder.norm) is None:
            return False
        max_d = max(int(actor_mod.input_dim), int(actor_mod.trunk_in_dim), int(actor_mod.hidden_dim), int(actor_mod.out_hidden_dim))
        ge = getattr(actor_mod, "goal_enc", None)
        if ge is not None:
            if _exam_norm_type_id(ge.in_norm) is None:
                return False
            for nrm in ge.norms:
                if _exam_norm_type_id(nrm) is None:
                    return False
            max_d = max(max_d, int(ge.goal_dim), *(int(h) for h in ge.hidden_dims))
        if getattr(actor_mod, "is_pyramid", False):
            if _exam_norm_type_id(actor_mod.emb_act_norm) is None:
                return False
            for ly in actor_mod.pyramid:
                if _exam_norm_type_id(ly.norm) is None:
                    return False
                max_d = max(max_d, int(ly.output_dim))
        else:
            for blk in actor_mod.encoder:
                if _exam_norm_type_id(blk.norm1) is None or _exam_norm_type_id(blk.norm2) is None:
                    return False
                max_d = max(max_d, int(blk.w1.w.weight.shape[0]), int(blk.w2.w.weight.shape[0]))
        return max_d <= 4096

    @staticmethod
    def arch_signature(actor_mod: Any, W: int, use_bf16: bool) -> tuple[Any, ...]:
        ge = getattr(actor_mod, "goal_enc", None)
        ge_sig = (
            (int(actor_mod.prop_dim), int(getattr(actor_mod, "direct_dim", actor_mod.prop_dim)), int(ge.goal_dim), tuple(int(h) for h in ge.hidden_dims), int(ge.enc_dim), _exam_norm_type_id(ge.in_norm), tuple(_exam_norm_type_id(n) for n in ge.norms))
            if ge is not None
            else None
        )
        if getattr(actor_mod, "is_pyramid", False):
            tr_sig = ("pyr", int(actor_mod.hidden_dim), tuple(int(ly.output_dim) for ly in actor_mod.pyramid), _exam_norm_type_id(actor_mod.emb_act_norm), tuple(_exam_norm_type_id(ly.norm) for ly in actor_mod.pyramid))
        else:
            tr_sig = ("simba", int(actor_mod.hidden_dim), tuple((int(b.w1.w.weight.shape[0]), _exam_norm_type_id(b.norm1), _exam_norm_type_id(b.norm2)) for b in actor_mod.encoder))
        return (
            int(W),
            bool(use_bf16),
            int(actor_mod.input_dim),
            int(actor_mod.action_dim),
            str(actor_mod.act),
            _exam_norm_type_id(actor_mod.embedder.norm),
            ge_sig,
            tr_sig,
        )

    def __init__(self, actor_mod: Any, W: int, use_bf16: bool, device: torch.device):
        self.W = int(W)
        self.use_bf16 = bool(use_bf16)
        self.dt = torch.bfloat16 if self.use_bf16 else torch.float32
        self.device = device
        self.sig = self.arch_signature(actor_mod, W, use_bf16)
        self.act_id = int(_exam_act_type_id(str(actor_mod.act)) or 1)
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        self.dummy_dt = torch.zeros((1,), dtype=self.dt, device=device)

        def _alloc_norm(nrm: Any) -> dict[str, Any]:
            nt = int(_exam_norm_type_id(nrm) or 0)
            d = int(nrm.weight.shape[0])
            bd, nw = _exam_block_and_warps(d)
            return {
                "type": nt,
                "dim": d,
                "eps": float(getattr(nrm, "eps", 1e-6 if nt == 0 else 1e-5)),
                "bd": bd,
                "nw": nw,
                "w": torch.empty((d,), dtype=torch.float32, device=device),
                "b": torch.empty((d,), dtype=torch.float32, device=device) if nt == 1 else self.dummy_f32,
            }

        def _alloc_lin(lin: Any) -> torch.Tensor:
            out_d, in_d = int(lin.w.weight.shape[0]), int(lin.w.weight.shape[1])
            return torch.empty((in_d, out_d), dtype=self.dt, device=device)

        ge = getattr(actor_mod, "goal_enc", None)
        self.has_goal = ge is not None
        if ge is not None:
            self.prop_dim = int(actor_mod.prop_dim)
            self.direct_dim = int(getattr(actor_mod, "direct_dim", self.prop_dim))
            self.goal_dim = int(ge.goal_dim)
            self.enc_dim = int(ge.enc_dim)
            self.trunk_in_dim = int(actor_mod.trunk_in_dim)
            self.ge_in_norm = _alloc_norm(ge.in_norm)
            self.ge_in_buf = torch.empty((W, self.goal_dim), dtype=self.dt, device=device)
            self.ge_layers: list[tuple[torch.Tensor, dict[str, Any], torch.Tensor]] = []
            for lin, nrm in zip(ge.layers, ge.norms, strict=True):
                h_d = int(lin.w.weight.shape[0])
                self.ge_layers.append((_alloc_lin(lin), _alloc_norm(nrm), torch.empty((W, h_d), dtype=self.dt, device=device)))
            self.ge_out_w = _alloc_lin(ge.out_w)
            self.ge_out_b = torch.empty((self.enc_dim,), dtype=torch.float32, device=device)
            self.ge_z_buf = torch.empty((W, self.enc_dim), dtype=self.dt, device=device)
        else:
            self.prop_dim = int(actor_mod.input_dim)
            self.goal_dim = 0
            self.enc_dim = 0
            self.trunk_in_dim = int(actor_mod.input_dim)

        self.emb_norm = _alloc_norm(actor_mod.embedder.norm)
        self.emb_in_buf = torch.empty((W, self.trunk_in_dim), dtype=self.dt, device=device)
        self.emb_w = _alloc_lin(actor_mod.embedder.w)
        self.emb_out_dim = int(actor_mod.hidden_dim)
        self.emb_out_buf = torch.empty((W, self.emb_out_dim), dtype=self.dt, device=device)

        self.is_pyramid = bool(getattr(actor_mod, "is_pyramid", False))
        self.post_norm = _alloc_norm(actor_mod.post_norm)
        if self.is_pyramid:
            self.emb_act_norm = _alloc_norm(actor_mod.emb_act_norm)
            self.pyr_layers: list[tuple[torch.Tensor, dict[str, Any], torch.Tensor]] = []
            for ly in actor_mod.pyramid:
                d_out = int(ly.output_dim)
                self.pyr_layers.append((_alloc_lin(ly.w), _alloc_norm(ly.norm), torch.empty((W, d_out), dtype=self.dt, device=device)))
            self.enc_blocks = []
        else:
            self.emb_act_norm = None
            self.pyr_layers = []
            self.enc_blocks: list[tuple[torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor]] = []
            for blk in actor_mod.encoder:
                d_mid = int(blk.w1.w.weight.shape[0])
                d_out = int(blk.w2.w.weight.shape[0])
                self.enc_blocks.append((
                    _alloc_lin(blk.w1),
                    _alloc_norm(blk.norm1),
                    torch.empty((W, d_mid), dtype=self.dt, device=device),
                    _alloc_lin(blk.w2),
                    _alloc_norm(blk.norm2),
                    torch.empty((W, d_out), dtype=self.dt, device=device),
                ))

        self.mean_w = _alloc_lin(actor_mod.predictor.mean_w)
        self.mean_bias = torch.empty((int(actor_mod.action_dim),), dtype=torch.float32, device=device)
        self.mean_scale = float(actor_mod.predictor.mean_scale)
        self.action_head_beta = float(actor_mod.action_head_beta)
        self.raw_out_buf = torch.empty((W, int(actor_mod.action_dim)), dtype=self.dt, device=device)
        # Fixed-address obs_norm buffers so obs_norm fuses directly into input norm kernels!
        in_d = int(actor_mod.input_dim)
        self.obs_mean = torch.zeros((in_d,), dtype=torch.float32, device=device)
        self.obs_inv_std = torch.ones((in_d,), dtype=torch.float32, device=device)
        self.obs_clip = 1.0e9
        self.has_obs_norm = False
        self.sync_weights(actor_mod, obs_norm=None)

    @torch.no_grad()
    def sync_weights(self, actor_mod: Any, obs_norm: Any | None = None) -> None:
        def _copy_norm(dst: dict[str, Any], nrm: Any) -> None:
            dst["w"].copy_(nrm.weight.detach().float())
            if dst["type"] == 1:
                dst["b"].copy_(nrm.bias.detach().float())

        def _copy_lin(dst: torch.Tensor, lin: Any) -> None:
            dst.copy_(lin.w.weight.detach().to(self.dt).t())

        if self.has_goal:
            ge = actor_mod.goal_enc
            _copy_norm(self.ge_in_norm, ge.in_norm)
            for (wt, nd, _), lin, nrm in zip(self.ge_layers, ge.layers, ge.norms, strict=True):
                _copy_lin(wt, lin)
                _copy_norm(nd, nrm)
            _copy_lin(self.ge_out_w, ge.out_w)
            self.ge_out_b.copy_(ge.out_bias.detach().float())
        _copy_norm(self.emb_norm, actor_mod.embedder.norm)
        _copy_lin(self.emb_w, actor_mod.embedder.w)
        if self.is_pyramid:
            assert self.emb_act_norm is not None
            _copy_norm(self.emb_act_norm, actor_mod.emb_act_norm)
            for (wt, nd, _), ly in zip(self.pyr_layers, actor_mod.pyramid, strict=True):
                _copy_lin(wt, ly.w)
                _copy_norm(nd, ly.norm)
        else:
            for (w1t, n1d, _, w2t, n2d, _), blk in zip(self.enc_blocks, actor_mod.encoder, strict=True):
                _copy_lin(w1t, blk.w1)
                _copy_norm(n1d, blk.norm1)
                _copy_lin(w2t, blk.w2)
                _copy_norm(n2d, blk.norm2)
        _copy_norm(self.post_norm, actor_mod.post_norm)
        _copy_lin(self.mean_w, actor_mod.predictor.mean_w)
        self.mean_bias.copy_(actor_mod.predictor.mean_bias.detach().float())
        self.mean_scale = float(actor_mod.predictor.mean_scale)
        self.action_head_beta = float(actor_mod.action_head_beta)
        if (
            obs_norm is not None
            and hasattr(obs_norm, "mean")
            and hasattr(obs_norm, "inv_std")
            and hasattr(obs_norm, "clip")
        ):
            self.obs_mean.copy_(obs_norm.mean.detach().float())
            self.obs_inv_std.copy_(obs_norm.inv_std.detach().float())
            self.obs_clip = float(obs_norm.clip)
            self.has_obs_norm = True
        else:
            self.has_obs_norm = False

    @torch.no_grad()
    def forward_raw_mean(self, x_in: torch.Tensor) -> torch.Tensor:
        """Compute `h_post @ mean_w^T` into fixed-address `self.raw_out_buf[:M]`."""
        M = int(x_in.shape[0])
        out_bf16 = 1 if self.use_bf16 else 0
        stride_x = int(x_in.stride(0))
        has_on = 1 if self.has_obs_norm else 0
        on_clip = float(self.obs_clip)

        if self.has_goal:
            n0 = self.ge_in_norm
            _exam_norm_act_kernel[(M,)](
                x_in, n0["w"], n0["b"], self.dummy_f32, self.dummy_dt, self.obs_mean, self.obs_inv_std, self.ge_in_buf[:M],
                stride_x, self.goal_dim, self.prop_dim, on_clip,
                D=self.goal_dim, EPS=n0["eps"], POST_EPS=1e-6,
                NORM_TYPE=n0["type"], ACT_TYPE=0, HAS_POST_RMS=0, HAS_RESIDUAL=0, HAS_OBS_NORM=has_on,
                OUT_BF16=out_bf16, BLOCK_D=n0["bd"], num_warps=n0["nw"],
            )
            h_g = self.ge_in_buf[:M]
            for wt, nd, h_buf in self.ge_layers:
                out_h = h_buf[:M]
                torch.mm(h_g, wt, out=out_h)
                _exam_norm_act_kernel[(M,)](
                    out_h, nd["w"], nd["b"], self.dummy_f32, self.dummy_dt, self.dummy_f32, self.dummy_f32, out_h,
                    nd["dim"], nd["dim"], 0, on_clip,
                    D=nd["dim"], EPS=nd["eps"], POST_EPS=1e-6,
                    NORM_TYPE=nd["type"], ACT_TYPE=self.act_id, HAS_POST_RMS=0, HAS_RESIDUAL=0, HAS_OBS_NORM=0,
                    OUT_BF16=out_bf16, BLOCK_D=nd["bd"], num_warps=nd["nw"],
                )
                h_g = out_h
            z_pre = self.ge_z_buf[:M]
            torch.mm(h_g, self.ge_out_w, out=z_pre)
            en = self.emb_norm
            _exam_goal_concat_emb_norm_kernel[(M,)](
                x_in, z_pre, self.ge_out_b, en["w"], en["b"], self.obs_mean, self.obs_inv_std, self.emb_in_buf[:M],
                stride_x, self.enc_dim, self.trunk_in_dim, on_clip,
                PROP_DIM=self.direct_dim, ENC_DIM=self.enc_dim, TRUNK_DIM=self.trunk_in_dim,
                EPS=en["eps"], NORM_TYPE=en["type"], HAS_OBS_NORM=has_on, OUT_BF16=out_bf16,
                BLOCK_D=en["bd"], num_warps=en["nw"],
            )
        else:
            en = self.emb_norm
            _exam_norm_act_kernel[(M,)](
                x_in, en["w"], en["b"], self.dummy_f32, self.dummy_dt, self.obs_mean, self.obs_inv_std, self.emb_in_buf[:M],
                stride_x, self.trunk_in_dim, 0, on_clip,
                D=self.trunk_in_dim, EPS=en["eps"], POST_EPS=1e-6,
                NORM_TYPE=en["type"], ACT_TYPE=0, HAS_POST_RMS=0, HAS_RESIDUAL=0, HAS_OBS_NORM=has_on,
                OUT_BF16=out_bf16, BLOCK_D=en["bd"], num_warps=en["nw"],
            )

        h = self.emb_out_buf[:M]
        torch.mm(self.emb_in_buf[:M], self.emb_w, out=h)
        if self.is_pyramid:
            assert self.emb_act_norm is not None
            ean = self.emb_act_norm
            n_pyr = len(self.pyr_layers)
            _exam_norm_act_kernel[(M,)](
                h, ean["w"], ean["b"], self.post_norm["w"] if n_pyr == 0 else self.dummy_f32, self.dummy_dt, self.dummy_f32, self.dummy_f32, h,
                ean["dim"], ean["dim"], 0, on_clip,
                D=ean["dim"], EPS=ean["eps"], POST_EPS=self.post_norm["eps"],
                NORM_TYPE=ean["type"], ACT_TYPE=self.act_id, HAS_POST_RMS=1 if n_pyr == 0 else 0, HAS_RESIDUAL=0, HAS_OBS_NORM=0,
                OUT_BF16=out_bf16, BLOCK_D=ean["bd"], num_warps=ean["nw"],
            )
            for idx_p, (wt, nd, h_buf) in enumerate(self.pyr_layers):
                out_h = h_buf[:M]
                torch.mm(h, wt, out=out_h)
                is_last = idx_p == (n_pyr - 1)
                _exam_norm_act_kernel[(M,)](
                    out_h, nd["w"], nd["b"], self.post_norm["w"] if is_last else self.dummy_f32, self.dummy_dt, self.dummy_f32, self.dummy_f32, out_h,
                    nd["dim"], nd["dim"], 0, on_clip,
                    D=nd["dim"], EPS=nd["eps"], POST_EPS=self.post_norm["eps"],
                    NORM_TYPE=nd["type"], ACT_TYPE=self.act_id, HAS_POST_RMS=1 if is_last else 0, HAS_RESIDUAL=0, HAS_OBS_NORM=0,
                    OUT_BF16=out_bf16, BLOCK_D=nd["bd"], num_warps=nd["nw"],
                )
                h = out_h
        else:
            n_blk = len(self.enc_blocks)
            for idx_b, (w1t, n1d, h1_buf, w2t, n2d, h2_buf) in enumerate(self.enc_blocks):
                h1 = h1_buf[:M]
                torch.mm(h, w1t, out=h1)
                _exam_norm_act_kernel[(M,)](
                    h1, n1d["w"], n1d["b"], self.dummy_f32, self.dummy_dt, self.dummy_f32, self.dummy_f32, h1,
                    n1d["dim"], n1d["dim"], 0, on_clip,
                    D=n1d["dim"], EPS=n1d["eps"], POST_EPS=1e-6,
                    NORM_TYPE=n1d["type"], ACT_TYPE=self.act_id, HAS_POST_RMS=0, HAS_RESIDUAL=0, HAS_OBS_NORM=0,
                    OUT_BF16=out_bf16, BLOCK_D=n1d["bd"], num_warps=n1d["nw"],
                )
                h2 = h2_buf[:M]
                torch.mm(h1, w2t, out=h2)
                is_last = idx_b == (n_blk - 1)
                _exam_norm_act_kernel[(M,)](
                    h2, n2d["w"], n2d["b"], self.post_norm["w"] if is_last else self.dummy_f32, h, self.dummy_f32, self.dummy_f32, h2,
                    n2d["dim"], n2d["dim"], 0, on_clip,
                    D=n2d["dim"], EPS=n2d["eps"], POST_EPS=self.post_norm["eps"],
                    NORM_TYPE=n2d["type"], ACT_TYPE=self.act_id, HAS_POST_RMS=1 if is_last else 0, HAS_RESIDUAL=1, HAS_OBS_NORM=0,
                    OUT_BF16=out_bf16, BLOCK_D=n2d["bd"], num_warps=n2d["nw"],
                )
                h = h2
            if n_blk == 0:
                pn = self.post_norm
                _exam_norm_act_kernel[(M,)](
                    h, pn["w"], pn["b"], self.dummy_f32, self.dummy_dt, self.dummy_f32, self.dummy_f32, h,
                    pn["dim"], pn["dim"], 0, on_clip,
                    D=pn["dim"], EPS=pn["eps"], POST_EPS=1e-6,
                    NORM_TYPE=pn["type"], ACT_TYPE=0, HAS_POST_RMS=0, HAS_RESIDUAL=0, HAS_OBS_NORM=0,
                    OUT_BF16=out_bf16, BLOCK_D=pn["bd"], num_warps=pn["nw"],
                )

        raw = self.raw_out_buf[:M]
        torch.mm(h, self.mean_w, out=raw)
        return raw


class _ExamSymFastActor:
    """KDA-v4 Exact 2x Half-Width Sym-Hadamard (+ optional Rowwise Sym-FP8 @ M>=8192) Exam Actor.

    Uses `FastActor`'s exact `SymEigenBasis` & `Sym-Hadamard` weight layout to cut Exam neural
    FLOPs 2.0x in BF16 (exact math identity) and up to 2.9x with hybrid Rowwise Sym-FP8 on large
    buckets (`M >= 8192`, `emb/pyr0/pyr1` in FP8 + `pyr2` in BF16). Fixed-address buffers keep
    all bucketed Exam CUDA graphs valid across rounds.
    """

    @staticmethod
    def can_accelerate(fast_actor: Any | None) -> bool:
        return bool(
            _HAS_TRITON
            and fast_actor is not None
            and getattr(fast_actor, "use_sym_fast_gemm", False)
            and getattr(fast_actor, "is_pyramid", False)
            and getattr(fast_actor, "has_goal_enc", False)
            and getattr(fast_actor, "_trunk_basis", None) is not None
            and getattr(fast_actor, "_goal_basis", None) is not None
            and len(getattr(fast_actor, "_ge_idx", ())) > 0
        )

    @staticmethod
    def arch_signature(fast_actor: Any, W: int, use_fp8: bool) -> tuple[Any, ...]:
        return (
            "sym_exam_v4",
            int(W),
            bool(use_fp8),
            int(fast_actor.in_dim),
            int(fast_actor.trunk_in_dim),
            int(fast_actor.goal_dim),
            int(fast_actor.goal_enc_dim),
            tuple(int(d) for d in fast_actor.goal_enc_hidden),
            tuple(int(d) for d in (fast_actor.hidden_dims or ())),
            int(fast_actor.a_dim),
        )

    def __init__(self, fast_actor: Any, W: int, use_fp8: bool, device: torch.device):
        from .sym_fast_ops import (
            fused_goal_tanh_emb_rms_sym_fwd,
            fused_obs_norm_split_ge_rms_sym_fwd,
            quant_rows_to_fp8,
            unit_ln_fwd_sym,
            unit_ln_fwd_sym_fp8,
            unit_rms_fwd_sym_to_primal,
        )

        self._fn_split_ge = fused_obs_norm_split_ge_rms_sym_fwd
        self._fn_gt_emb = fused_goal_tanh_emb_rms_sym_fwd
        self._fn_uln = unit_ln_fwd_sym
        self._fn_uln_fp8 = unit_ln_fwd_sym_fp8
        self._fn_post_rms = unit_rms_fwd_sym_to_primal
        self._fn_qrows = quant_rows_to_fp8

        self.W = int(W)
        self.device = device
        _cc_ok = (
            device.type == "cuda"
            and hasattr(torch, "float8_e4m3fn")
            and hasattr(torch, "_scaled_mm")
            and torch.cuda.get_device_capability(device) >= (8, 9)
        )
        self.use_fp8 = bool(use_fp8 and _cc_ok)
        self.sig = self.arch_signature(fast_actor, W, self.use_fp8)
        self.tb = fast_actor._trunk_basis
        self.gb = fast_actor._goal_basis
        self.prop_dim = int(fast_actor.prop_dim)
        self.direct_dim = int(fast_actor.direct_dim)
        self.goal_dim = int(fast_actor.goal_dim)
        self.goal_enc_dim = int(fast_actor.goal_enc_dim)
        self.trunk_in_dim = int(fast_actor.trunk_in_dim)
        self.hidden_dims = tuple(int(d) for d in fast_actor.hidden_dims)
        self.goal_enc_hidden = tuple(int(d) for d in fast_actor.goal_enc_hidden)
        self.a_dim = int(fast_actor.a_dim)
        self.has_obs_norm = True  # fused directly inside _fn_split_ge!

        # Fixed-address inference buffers (1D-backed slices -> 100% contiguous [2, M, d//2] for EVERY bucket M <= W!)
        self.x_in = torch.empty((W, self.trunk_in_dim), dtype=torch.bfloat16, device=device)
        self.g_x_in = torch.empty((W, self.goal_dim), dtype=torch.bfloat16, device=device)
        self.g_in_p = torch.empty((W, self.gb.d_plus_pad), dtype=torch.bfloat16, device=device)
        self.g_in_m = torch.empty((W, self.gb.d_minus_pad), dtype=torch.bfloat16, device=device)
        self.g_in_r = torch.empty((W,), dtype=torch.float32, device=device)
        self._g_z_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.goal_enc_hidden]
        self._g_a_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.goal_enc_hidden]
        self._z_raw_flat = torch.empty((2 * W * (self.goal_enc_dim // 2),), dtype=torch.bfloat16, device=device)
        self.z_fp32 = torch.empty((W, self.goal_enc_dim), dtype=torch.float32, device=device)

        self.x_p = torch.empty((W, self.tb.d_plus_pad), dtype=torch.bfloat16, device=device)
        self.x_m = torch.empty((W, self.tb.d_minus_pad), dtype=torch.bfloat16, device=device)
        self.emb_r = torch.empty((W,), dtype=torch.float32, device=device)
        self._p_z_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.hidden_dims]
        self._p_a_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.hidden_dims]
        self.h_post = torch.empty((W, self.hidden_dims[-1]), dtype=torch.bfloat16, device=device)
        self.raw_out_buf = torch.empty((W, self.a_dim), dtype=torch.bfloat16, device=device)
        self.mean_w = torch.empty((self.hidden_dims[-1], self.a_dim), dtype=torch.bfloat16, device=device)
        self.mean_bias = torch.empty((self.a_dim,), dtype=torch.float32, device=device)
        self.mean_scale = float(fast_actor.mean_scale)
        self.action_head_beta = float(fast_actor.action_head_beta)

        # Fixed-address FP8 buffers (used only on large buckets M >= 8192 for emb, pyr0, pyr1!)
        if self.use_fp8:
            self.xp_fp8 = torch.empty((W, self.tb.d_plus_pad), dtype=torch.float8_e4m3fn, device=device)
            self.xm_fp8 = torch.empty((W, self.tb.d_minus_pad), dtype=torch.float8_e4m3fn, device=device)
            self.s_xp = torch.empty((W, 1), dtype=torch.float32, device=device)
            self.s_xm = torch.empty((W, 1), dtype=torch.float32, device=device)
            self._pa_fp8_flat = [
                torch.empty((2 * W * (d // 2),), dtype=torch.float8_e4m3fn, device=device)
                for d in self.hidden_dims[:-1]
            ]
            self._s_pa_flat = [torch.empty((2 * W,), dtype=torch.float32, device=device) for _ in self.hidden_dims[:-1]]
            self.emb_wp_fp8 = torch.empty_like(fast_actor._emb_wp, dtype=torch.float8_e4m3fn)
            self.emb_wm_fp8 = torch.empty_like(fast_actor._emb_wm, dtype=torch.float8_e4m3fn)
            self.emb_sp = torch.ones((1, fast_actor._emb_wp.shape[0]), dtype=torch.float32, device=device)
            self.emb_sm = torch.ones((1, fast_actor._emb_wm.shape[0]), dtype=torch.float32, device=device)
            self.pyr_w_fp8 = [torch.empty_like(t, dtype=torch.float8_e4m3fn) for t in fast_actor._pyr_w_pm]
            self.pyr_ws = [
                torch.ones((2, 1, t.shape[1]), dtype=torch.float32, device=device) for t in fast_actor._pyr_w_pm
            ]

        self._fa = fast_actor
        self._obs_norm: Any | None = None
        self.sync_weights(fast_actor, obs_norm=fast_actor.obs_norm)

    @torch.no_grad()
    def sync_weights(self, fast_actor: Any, obs_norm: Any | None = None) -> None:
        self._fa = fast_actor
        self._obs_norm = obs_norm if obs_norm is not None else fast_actor.obs_norm
        w32 = fast_actor.pack.param_views_fp32
        w16 = fast_actor.pack.param_views_bf16
        self.mean_w.copy_(w16[fast_actor._i_mean_w].t())
        self.mean_bias.copy_(w32[fast_actor._i_mean_b])
        self.mean_scale = float(fast_actor.mean_scale)
        self.action_head_beta = float(fast_actor.action_head_beta)
        if self.use_fp8:
            self._fn_qrows(fast_actor._emb_wp, self.emb_wp_fp8, self.emb_sp)
            self._fn_qrows(fast_actor._emb_wm, self.emb_wm_fp8, self.emb_sm)
            for k in range(len(fast_actor._pyr_w_pm)):
                self._fn_qrows(fast_actor._pyr_w_pm[k], self.pyr_w_fp8[k], self.pyr_ws[k])

    @torch.no_grad()
    def forward_raw_mean(self, x_in: torch.Tensor) -> torch.Tensor:
        M = int(x_in.shape[0])
        fa = self._fa
        w32 = fa.pack.param_views_fp32
        self._fn_split_ge(
            x_in,
            self._obs_norm,
            w32[fa._i_ge_in_w],
            self.gb,
            self.x_in[:M],
            self.g_x_in[:M],
            self.g_in_p[:M],
            self.g_in_m[:M],
            self.g_in_r[:M],
            prop_dim=self.prop_dim,
            direct_dim=self.direct_dim,
            goal_dim=self.goal_dim,
            trunk_in_dim=self.trunk_in_dim,
        )
        g_z0 = self._g_z_flat[0][: 2 * M * (self.goal_enc_hidden[0] // 2)].view(2, M, self.goal_enc_hidden[0] // 2)
        g_a_prev = self._g_a_flat[0][: 2 * M * (self.goal_enc_hidden[0] // 2)].view(2, M, self.goal_enc_hidden[0] // 2)
        torch.mm(self.g_in_p[:M], fa._ge0_wp.t(), out=g_z0[0])
        torch.mm(self.g_in_m[:M], fa._ge0_wm.t(), out=g_z0[1])
        ge0 = fa._ge_idx[0]
        self._fn_uln(g_z0, w32[ge0["ln_w"]], w32[ge0["ln_b"]], g_a_prev, None, None, act_silu=True)
        for i in range(1, len(fa._ge_idx)):
            ge = fa._ge_idx[i]
            hd = self.goal_enc_hidden[i] // 2
            g_zi = self._g_z_flat[i][: 2 * M * hd].view(2, M, hd)
            g_ai = self._g_a_flat[i][: 2 * M * hd].view(2, M, hd)
            torch.bmm(g_a_prev, fa._ge_w_pm[i - 1].transpose(1, 2), out=g_zi)
            self._fn_uln(g_zi, w32[ge["ln_w"]], w32[ge["ln_b"]], g_ai, None, None, act_silu=True)
            g_a_prev = g_ai
        z_raw_pm = self._z_raw_flat[: 2 * M * (self.goal_enc_dim // 2)].view(2, M, self.goal_enc_dim // 2)
        torch.bmm(g_a_prev, fa._ge_out_w_pm.transpose(1, 2), out=z_raw_pm)
        self._fn_gt_emb(
            z_raw_pm,
            w32[fa._i_ge_out_b],
            w32[fa._i_emb_ln_w],
            self.tb,
            self.z_fp32[:M],
            self.x_in[:M],
            self.x_p[:M],
            self.x_m[:M],
            self.emb_r[:M],
            prop_dim=self.direct_dim,
            z_dim=self.goal_enc_dim,
            trunk_in_dim=self.trunk_in_dim,
        )

        # Hybrid FP8 strictly when M >= 8192 (where sm_120 FP8 TC beats BF16; pyr2 256x128 stays BF16!)
        n_pyr = len(fa._pyr_idx)
        hd0 = self.hidden_dims[0] // 2
        pz0 = self._p_z_flat[0][: 2 * M * hd0].view(2, M, hd0)
        if self.use_fp8 and M >= 8192:
            self._fn_qrows(self.x_p[:M], self.xp_fp8[:M], self.s_xp[:M])
            self._fn_qrows(self.x_m[:M], self.xm_fp8[:M], self.s_xm[:M])
            torch._scaled_mm(
                self.xp_fp8[:M], self.emb_wp_fp8.t(), scale_a=self.s_xp[:M], scale_b=self.emb_sp,
                out_dtype=torch.bfloat16, use_fast_accum=True, out=pz0[0],
            )
            torch._scaled_mm(
                self.xm_fp8[:M], self.emb_wm_fp8.t(), scale_a=self.s_xm[:M], scale_b=self.emb_sm,
                out_dtype=torch.bfloat16, use_fast_accum=True, out=pz0[1],
            )
            cur_is_fp8 = True
            pa_fp8_cur = self._pa_fp8_flat[0][: 2 * M * hd0].view(2, M, hd0)
            spa_cur = self._s_pa_flat[0][: 2 * M].view(2, M, 1)
            pa_bf16_cur = self._p_a_flat[0][: 2 * M * hd0].view(2, M, hd0)
            self._fn_uln_fp8(
                pz0.unsqueeze(0),
                w32[fa._i_emb_act_ln_w].unsqueeze(0),
                w32[fa._i_emb_act_ln_b].unsqueeze(0),
                pa_fp8_cur.unsqueeze(0),
                spa_cur.unsqueeze(0),
                act_silu=True,
            )
            for k, pi in enumerate(fa._pyr_idx):
                hd_next = self.hidden_dims[k + 1] // 2
                pz_next = self._p_z_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
                if cur_is_fp8:
                    for pm in (0, 1):
                        torch._scaled_mm(
                            pa_fp8_cur[pm], self.pyr_w_fp8[k][pm].t(),
                            scale_a=spa_cur[pm], scale_b=self.pyr_ws[k][pm],
                            out_dtype=torch.bfloat16, use_fast_accum=True, out=pz_next[pm],
                        )
                else:
                    torch.bmm(pa_bf16_cur, fa._pyr_w_pm[k].transpose(1, 2), out=pz_next)
                next_use_fp8 = (k + 1 < n_pyr) and (self.hidden_dims[k + 1] >= 1024)
                if next_use_fp8:
                    pa_fp8_cur = self._pa_fp8_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
                    spa_cur = self._s_pa_flat[k + 1][: 2 * M].view(2, M, 1)
                    self._fn_uln_fp8(
                        pz_next.unsqueeze(0),
                        w32[pi["ln_w"]].unsqueeze(0),
                        w32[pi["ln_b"]].unsqueeze(0),
                        pa_fp8_cur.unsqueeze(0),
                        spa_cur.unsqueeze(0),
                        act_silu=True,
                    )
                    cur_is_fp8 = True
                else:
                    pa_bf16_cur = self._p_a_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
                    self._fn_uln(pz_next, w32[pi["ln_w"]], w32[pi["ln_b"]], pa_bf16_cur, None, None, act_silu=True)
                    cur_is_fp8 = False
            pa_last = pa_bf16_cur
        else:
            torch.mm(self.x_p[:M], fa._emb_wp.t(), out=pz0[0])
            torch.mm(self.x_m[:M], fa._emb_wm.t(), out=pz0[1])
            pa_cur = self._p_a_flat[0][: 2 * M * hd0].view(2, M, hd0)
            self._fn_uln(pz0, w32[fa._i_emb_act_ln_w], w32[fa._i_emb_act_ln_b], pa_cur, None, None, act_silu=True)
            for k, pi in enumerate(fa._pyr_idx):
                hd_next = self.hidden_dims[k + 1] // 2
                pz_next = self._p_z_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
                pa_next = self._p_a_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
                torch.bmm(pa_cur, fa._pyr_w_pm[k].transpose(1, 2), out=pz_next)
                self._fn_uln(pz_next, w32[pi["ln_w"]], w32[pi["ln_b"]], pa_next, None, None, act_silu=True)
                pa_cur = pa_next
            pa_last = pa_cur

        self._fn_post_rms(pa_last, w32[fa._i_post_w], self.h_post[:M], self.emb_r[:M])
        raw = self.raw_out_buf[:M]
        torch.mm(self.h_post[:M], self.mean_w, out=raw)
        return raw


class G1CudaFullLibraryExam:
    """Real-physics full-129,487-clip exam using G1CUDA (4x5ms, zero noise, nominal friction, frame 0)."""

    def __init__(
        self,
        bones_lib: Any,
        task: Any,
        *,
        width: int = 16384,
        dt: float = 0.005,
        substeps: int = 4,
        max_iters: int = 12,
        floor_friction: float = 1.0,
        model_path: str | Any = None,
        residual_action: bool = True,
        action_range: float = 2.0,
        action_prior_rho: float = 0.0,
        obs_hist: int = 5,
        goal_steps: int = 4,
        refill_every: int = 8,
        body_every: int = 4,
        segment: int = 0,
        runup: int = 0,
        leg_separator: Any | None = None,
        # Incremental margin-filtered real-physics exam (100% backwards-compatible defaults!)
        incremental: bool = False,
        near_thresh: float = 0.35,
        rot_period: int = 8,
        first_frac: float = 1.0,
        reexam_include_mirror: bool = True,
        legacy_idx_shard: bool = False,
        track_ori_bad: bool = False,
        anchor_pelvis: bool | None = None,
        obs_ori_hist: bool | None = None,
        goal_rel_pos_full6d: bool | None = None,
    ):
        self.lib = bones_lib
        self.task = task
        self.device = bones_lib.device
        self.width = int(width)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.action_prior_rho = float(action_prior_rho)
        self.obs_hist = int(obs_hist)
        self.goal_steps = int(goal_steps)
        self.obs_ori_hist = bool(
            getattr(task, "obs_ori_hist", False) if obs_ori_hist is None else obs_ori_hist
        )
        self.goal_rel_pos_full6d = bool(
            getattr(task, "goal_rel_pos_full6d", False) if goal_rel_pos_full6d is None else goal_rel_pos_full6d
        )
        self.anchor_pelvis = bool(
            getattr(task, "anchor_pelvis", False) if anchor_pelvis is None else anchor_pelvis
        )
        self.hist_frame_dim = (BM_PROPRIO_DIM + 6) if self.obs_ori_hist else BM_PROPRIO_DIM
        self.goal_frame_dim = 73 if self.goal_rel_pos_full6d else 68
        self.use_pi_body = bool(getattr(task, "use_pi_body", False))
        self.pi_body_dim = PI_BODY_DIM if self.use_pi_body else 0
        self.prop_off = (self.obs_hist - 1) * self.hist_frame_dim
        self.pi_off = self.obs_hist * self.hist_frame_dim + (0 if self.obs_ori_hist else 6)
        self.refill_every = int(refill_every)
        self.body_every = int(body_every)
        self.segment = int(segment)
        self.runup = int(runup)
        self.leg_separator = leg_separator
        self.incremental = bool(incremental)
        self.near_thresh = float(near_thresh)
        self.rot_period = max(int(rot_period), 1)
        self.first_frac = float(min(max(first_frac, 0.05), 1.0))
        self.first_k_slices = 1 if self.first_frac >= 0.999 else max(2, int(round(1.0 / self.first_frac)))
        self.reexam_include_mirror = bool(reexam_include_mirror)
        self.legacy_idx_shard = bool(legacy_idx_shard)
        self.track_ori_bad = bool(track_ori_bad)
        self.exam_round: int = 0
        self._clip_group_id: torch.Tensor | None = None
        self._clip_twin: torch.Tensor | None = None
        self._n_mirror_groups: int = 0
        self._engine_supports_anchor_pelvis = (
            "anchor_pelvis" in inspect.signature(G1TaskEngine.__init__).parameters
        )
        self._need_pelvis_ori_fallback = bool(self.anchor_pelvis and (not self._engine_supports_anchor_pelvis))

        sim_kw: dict[str, Any] = dict(
            max_horizon=0,
            substeps=substeps,
            dt=dt,
            max_iterations=max_iters,
            solver_tol=1e-4,
            floor_friction=float(floor_friction),
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=self.device,
            model_path=model_path,
            residual_action=residual_action,
            action_rate_setpoint=True,
            tp_w=0.0,
        )
        if self._engine_supports_anchor_pelvis:
            sim_kw["anchor_pelvis"] = self.anchor_pelvis
        self.sim = G1TaskEngine(self.width, **sim_kw)
        self.sim.warmup()

        dev = self.device
        n_clips = int(bones_lib.n_clips)
        n_bins = int(bones_lib.n_bins)
        self.alpha = task.action_scale.to(dev).float()
        self.q0 = task.q0.to(dev).float()
        self.ctrl_lo = task.ctrl_lo.to(dev).float()
        self.ctrl_hi = task.ctrl_hi.to(dev).float()
        self.bm_link_ids = task.bm_link_ids.to(dev).long()
        self.bm_link_ids_i32 = self.bm_link_ids.to(torch.int32).contiguous()
        self.prior_vel_coeff = (self.action_prior_rho * KD_OVER_KP_G1) / self.alpha  # [29]
        self.aobs_dim = int(task.actor_obs_dim)
        self._use_triton: bool = bool(_HAS_TRITON and dev.type == "cuda")

        # Persistent per-clip running exam state for incremental margin-filtered sweeps (~2 MB VRAM!)
        self.clip_danger_ratio = torch.full((n_clips,), -1.0, dtype=torch.float32, device=dev)
        self.clip_seen = torch.zeros((n_clips,), dtype=torch.bool, device=dev)
        self.fail_frame = torch.full((n_clips,), -1, dtype=torch.int32, device=dev)
        self._pers_clip_risk = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
        self._pers_clip_body_peak = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
        self._pers_peak_frame = bones_lib.starts_i32.clone().long()
        self._pers_bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
        self._pers_clip_ori_bad = torch.zeros((n_clips,), dtype=torch.int32, device=dev)
        self._ensure_mirror_groups()

        # Lazily allocated fixed-address exam workspace & cached refill_every-step CUDA graph
        self._ws_cache: dict[str, Any] | None = None
        self._fast_actor_cache: _ExamFastActor | None = None
        self._sym_fast_actor_cache: _ExamSymFastActor | None = None
        self._exam_graph: torch.cuda.CUDAGraph | None = None
        self._exam_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._exam_buckets: list[int] = []
        self._exam_graph_key: tuple[Any, ...] | None = None
        self._exam_mat_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        )
        self._ev_fnext: torch.cuda.Event | None = torch.cuda.Event() if dev.type == "cuda" else None
        self._ev_mat_done: torch.cuda.Event | None = torch.cuda.Event() if dev.type == "cuda" else None
        self._carry_winner = torch.full((CARRY_SLOTS,), -1, dtype=torch.int32, device=dev)
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._dummy_f16 = torch.zeros((1,), dtype=torch.float16, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)

    def _get_exam_workspace(self, W: int, ck_slots: int, use_bf16_actor: bool, has_oracle: bool, use_oracle_hist: bool) -> dict[str, Any]:
        """Lazily allocate fixed-address GPU workspace for width `W` (enables zero-alloc CUDA-Graph Exam!)."""
        dev = self.device
        # Keep aobs_buf & m_goal strictly FP32 so obs_norm & history shifting match eager reference bit-for-bit!
        aobs_dt = torch.float32
        n_bins = int(self.lib.n_bins)
        if (
            self._ws_cache is not None
            and self._ws_cache["W"] == W
            and self._ws_cache["aobs_dt"] == aobs_dt
            and self._ws_cache["ck_slots"] >= ck_slots
            and (not has_oracle or self._ws_cache["ck_q"] is not None)
            and (not use_oracle_hist or self._ws_cache["ck_hist"] is not None)
        ):
            return self._ws_cache

        from g1cuda.sim import G1_NUM_LINKS

        self._exam_graph = None
        self._exam_graphs = {}
        self._exam_buckets = []
        self._exam_graph_key = None
        ws: dict[str, Any] = {
            "W": W,
            "aobs_dt": aobs_dt,
            "ck_slots": ck_slots,
            "q_cur": torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            "v_cur": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "ws_cur": torch.zeros((W, G1_NV), dtype=torch.float32, device=dev),
            "pa_cur": torch.zeros((W, G1_NU), dtype=torch.float32, device=dev),
            "f_cur": torch.zeros((W,), dtype=torch.int32, device=dev),
            "f_next": torch.zeros((W,), dtype=torch.int32, device=dev),
            "end_cur": torch.zeros((W,), dtype=torch.int32, device=dev),
            "slot_clip_cur": torch.zeros((W,), dtype=torch.int32, device=dev),
            "aobs_buf": torch.empty((W, self.aobs_dim), dtype=aobs_dt, device=dev),
            "aobs_norm_buf": torch.empty((W, self.aobs_dim), dtype=aobs_dt, device=dev),
            "a_tanh_buf": torch.empty((W, G1_NU), dtype=torch.float32, device=dev),
            "a_nm_buf": torch.empty((W, G1_NU), dtype=torch.float32, device=dev),
            "ctrl_buf": torch.empty((W, G1_NU), dtype=torch.float32, device=dev),
            # Fixed-address physics step outputs (zero alloc!)
            "q_n": torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            "v_n": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "ws_n": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "xpos_n": torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev),
            "xquat_n": torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev),
            "cvel_n": torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev),
            # Materialization & kin_bm scratch
            "m_qpos": torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            "m_qvel": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "m_bpos": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "m_bquat": torch.empty((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev),
            "m_blin": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "m_bang": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "m_goal": torch.empty((W, self.goal_steps * self.goal_frame_dim), dtype=aobs_dt, device=dev),
            "zero_eb": torch.zeros((W, G1_NU), dtype=torch.float32, device=dev),
            "zero_u8": torch.zeros((W,), dtype=torch.uint8, device=dev),
            "idx_iota": torch.arange(W, dtype=torch.int32, device=dev),
            "out_rew": torch.empty((W,), dtype=torch.float32, device=dev),
            "out_term": torch.empty((W,), dtype=torch.float32, device=dev),
            "out_prop": torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev),
            "out_anc": torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev),
            "out_rerr": torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev),
            # Per-slot tracking
            "speak": torch.zeros((W,), dtype=torch.float32, device=dev),
            "sdanger": torch.zeros((W,), dtype=torch.float32, device=dev),
            "sbody": torch.zeros((W,), dtype=torch.float32, device=dev),
            "spf": torch.zeros((W,), dtype=torch.int64, device=dev),
            "sff": torch.full((W,), -1, dtype=torch.int32, device=dev),
            "sori": torch.zeros((W,), dtype=torch.int32, device=dev),
            "done": torch.zeros((W,), dtype=torch.bool, device=dev),
            "active": torch.zeros((W,), dtype=torch.bool, device=dev),
            "cap_bin": torch.full((W,), -1, dtype=torch.int32, device=dev),
            # Fixed-address bin_peak & GPU counters
            "bin_peak": torch.zeros((n_bins,), dtype=torch.float32, device=dev),
            "step_idx_t": torch.zeros((1,), dtype=torch.int32, device=dev),
            "round_seed_t": torch.zeros((1,), dtype=torch.int32, device=dev),
            "ex_hard_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            "ex_carry_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            "ck_q": torch.empty((W, ck_slots, G1_NQ), dtype=torch.float32, device=dev) if has_oracle else None,
            "ck_v": torch.empty((W, ck_slots, G1_NV), dtype=torch.float32, device=dev) if has_oracle else None,
            "ck_pa": torch.empty((W, ck_slots, G1_NU), dtype=torch.float32, device=dev) if has_oracle else None,
            "ck_f": torch.zeros((W, ck_slots), dtype=torch.int32, device=dev) if has_oracle else None,
            "ck_clip": torch.full((W, ck_slots), -1, dtype=torch.int32, device=dev) if has_oracle else None,
            "ck_valid": torch.zeros((W, ck_slots), dtype=torch.bool, device=dev) if has_oracle else None,
            "ck_hist": (
                torch.empty((W, ck_slots, self.obs_hist, self.hist_frame_dim), dtype=torch.float16, device=dev)
                if (has_oracle and use_oracle_hist)
                else None
            ),
        }
        # Ensure scom scratch is pre-allocated before any CUDA graph capture
        self.sim._get_scom_scratch(W, dev)
        self._ws_cache = ws
        return ws

    def _ensure_mirror_groups(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Build/return cached real name-mapped mirror group IDs and twin indices on GPU."""
        gid = getattr(self, "_clip_group_id", None)
        twin = getattr(self, "_clip_twin", None)
        n_clips = int(self.lib.n_clips)
        if gid is not None and twin is not None and int(gid.numel()) == n_clips:
            return gid, twin
        dev = self.device
        names = getattr(self.lib, "names", None)
        if names is not None and len(names) == n_clips:
            groups, gid_np, twin_np = build_mirror_clip_groups(list(names))
            self._n_mirror_groups = len(groups)
            gid = torch.from_numpy(gid_np).to(dev)
            twin = torch.from_numpy(twin_np).to(dev)
        else:
            # Minimal fallback for synthetic mocks without `.names`
            all_c = torch.arange(n_clips, dtype=torch.int64, device=dev)
            gid = all_c // 2
            twin = (all_c ^ 1).clamp_max(max(n_clips - 1, 0))
            self._n_mirror_groups = int(gid.max().item()) + 1 if n_clips > 0 else 0
        self._clip_group_id = gid
        self._clip_twin = twin
        return gid, twin

    @torch.no_grad()
    def reset_exam_state(self) -> None:
        """Reset persistent running danger ratio, failure frames, SO(3) exceedance counts, and exam round counter."""
        self.exam_round = 0
        self.clip_danger_ratio.fill_(-1.0)
        self.clip_seen.fill_(False)
        self.fail_frame.fill_(-1)
        self._pers_clip_risk.zero_()
        self._pers_clip_body_peak.zero_()
        self._pers_peak_frame.copy_(self.lib.starts_i32.long())
        self._pers_bin_peak.zero_()
        if hasattr(self, "_pers_clip_ori_bad"):
            self._pers_clip_ori_bad.zero_()

    @torch.no_grad()
    def select_clips_for_round(
        self,
        round_idx: int | None = None,
        *,
        incremental: bool | None = None,
        force_full: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Select clip indices to sweep for `round_idx`.

        Uses real `_M` suffix name-based mirror groups (`build_mirror_clip_groups`) so mirror pairs
        are NEVER split across shards (`0` split pairs) and unpaired singletons form their own groups.
        When `reexam_include_mirror=True` (default), re-examining a flagged dangerous clip also includes
        its mirror twin. Set `legacy_idx_shard=True` only to reproduce commit 6290208 bit-for-bit.
        """
        dev = self.device
        n_clips = int(self.lib.n_clips)
        r = self.exam_round if round_idx is None else int(round_idx)
        use_inc = self.incremental if incremental is None else bool(incremental)
        all_clips = torch.arange(n_clips, dtype=torch.int64, device=dev)
        if (not use_inc) or force_full:
            return all_clips, False

        legacy = bool(getattr(self, "legacy_idx_shard", False))
        inc_mirror = bool(getattr(self, "reexam_include_mirror", True))
        if legacy:
            danger_mask = self.clip_danger_ratio >= self.near_thresh
            if self.first_k_slices > 1 and (r == 0 or (not bool(self.clip_seen.all().item()))):
                k_sl = self.first_k_slices
                slice_mask = ((all_clips // 2) % k_sl) == (r % k_sl)
                if r == 0:
                    todo = all_clips[slice_mask]
                    return (todo, False) if todo.numel() > 0 else (all_clips, False)
                todo = all_clips[slice_mask | danger_mask]
                return (todo, True) if todo.numel() > 0 else (all_clips, True)
            if (r == 0) or (not bool(self.clip_seen.all().item())):
                return all_clips, False
            todo_mask = danger_mask | ((all_clips % self.rot_period) == (r % self.rot_period))
            todo = all_clips[todo_mask]
            return (todo, True) if todo.numel() > 0 else (all_clips, False)

        group_id, twin = self._ensure_mirror_groups()
        danger_mask = self.clip_danger_ratio >= self.near_thresh
        if inc_mirror and bool(danger_mask.any().item()):
            danger_mask = danger_mask | danger_mask[twin]

        if self.first_k_slices > 1 and (r == 0 or (not bool(self.clip_seen.all().item()))):
            k_sl = self.first_k_slices
            slice_mask = (group_id % k_sl) == (r % k_sl)
            if r == 0:
                todo = all_clips[slice_mask]
                return (todo, False) if todo.numel() > 0 else (all_clips, False)
            todo = all_clips[slice_mask | danger_mask]
            return (todo, True) if todo.numel() > 0 else (all_clips, True)
        if (r == 0) or (not bool(self.clip_seen.all().item())):
            return all_clips, False
        todo_mask = danger_mask | ((group_id % self.rot_period) == (r % self.rot_period))
        todo = all_clips[todo_mask]
        if todo.numel() == 0:
            return all_clips, False
        return todo, True

    @staticmethod
    def _anchored_body_rms_err(
        q_sim: torch.Tensor,
        xpos_14: torch.Tensor,
        ref_qpos: torch.Tensor,
        ref_bpos_14: torch.Tensor,
    ) -> torch.Tensor:
        """Exact anchored 14-body RMS position error [m] matching eval_bones_unified & MimicNow."""
        p = q_sim[:, 0:3]
        rp = ref_qpos[:, 0:3]
        # Heading yaw from xyzw quats: forward x-axis of R is [1 - 2(y^2+z^2), 2(xy + wz)]
        qx, qy, qz, qw = q_sim[:, 3], q_sim[:, 4], q_sim[:, 5], q_sim[:, 6]
        fx, fy = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)
        n1 = torch.sqrt(fx * fx + fy * fy + 1e-9)
        c1, s1 = fx / n1, fy / n1

        rqx, rqy, rqz, rqw = ref_qpos[:, 3], ref_qpos[:, 4], ref_qpos[:, 5], ref_qpos[:, 6]
        rfx, rfy = 1.0 - 2.0 * (rqy * rqy + rqz * rqz), 2.0 * (rqx * rqy + rqw * rqz)
        n2 = torch.sqrt(rfx * rfx + rfy * rfy + 1e-9)
        c2, s2 = rfx / n2, rfy / n2

        # delta yaw = yaw1 - yaw2: cos = c1*c2 + s1*s2, sin = s1*c2 - c1*s2
        cd = c1 * c2 + s1 * s2
        sd = s1 * c2 - c1 * s2
        rel = ref_bpos_14 - rp.unsqueeze(1)  # [W, 14, 3]
        rx = cd.unsqueeze(1) * rel[..., 0] - sd.unsqueeze(1) * rel[..., 1] + p[:, 0:1]
        ry = sd.unsqueeze(1) * rel[..., 0] + cd.unsqueeze(1) * rel[..., 1] + p[:, 1:2]
        rz = rel[..., 2] + rp[:, 2:3]
        ref_re = torch.stack((rx, ry, rz), dim=-1)
        return ((ref_re - xpos_14) ** 2).sum(dim=-1).mean(dim=-1).sqrt()

    @torch.no_grad()
    def run_exam(
        self,
        actor_mod: Any,
        obs_norm: Any | None,
        *,
        carry_bank: RealPhysicsCarryBank | None = None,
        oracle_pool: OracleStatePool | None = None,
        oracle_lead_min: int = 5,
        oracle_lead_max: int = 25,
        oracle_carry_target: int = 16384,
        use_bf16_actor: bool = True,
        incremental: bool | None = None,
        force_full: bool = False,
        fast_actor: Any | None = None,
        use_fp8_actor: bool = False,
    ) -> dict[str, Any]:
        """Run full or incremental margin-filtered real-physics exam in G1CUDA.

        Returns peak risk, body_peak, bin_peak, peak_frame, running `clip_danger_ratio`,
        exact per-clip `fail_frame` (`-1` if passed, else first real failure frame),
        and sweep metadata (`exam_round`, `n_swept_clips`, `incremental`).

        When `oracle_pool` is provided, also harvests:
          1. Exact real-physics pre-failure window states `[t_fail - oracle_lead_max .. t_fail - oracle_lead_min]`
             (with exact multi-frame `obs_hist`) for EVERY failing clip -> `oracle_pool` (`is_hard=True`).
          2. Diverse frame-0-reached carried states across clean 1s bin transitions -> `oracle_pool` (`is_hard=False`).
        """
        t0 = time.perf_counter()
        dev = self.device
        lib = self.lib
        n_clips = int(lib.n_clips)
        n_bins = int(lib.n_bins)

        cur_round = self.exam_round
        todo_clips, is_inc_sweep = self.select_clips_for_round(
            cur_round, incremental=incremental, force_full=force_full
        )
        n_swept = int(todo_clips.numel())

        if self.segment > 0:
            pieces = (lib.lengths_i32[todo_clips].long() + self.segment - 1) // self.segment
            seg_clip = torch.repeat_interleave(todo_clips, pieces)
            first = torch.cumsum(pieces, dim=0) - pieces
            k_idx = torch.arange(seg_clip.shape[0], dtype=torch.int64, device=dev) - torch.repeat_interleave(first, pieces)
            seg_start = torch.clamp(
                lib.starts_i32[seg_clip].long() + k_idx * self.segment - self.runup,
                min=lib.starts_i32[seg_clip].long(),
            ).to(torch.int32)
            seg_end = torch.minimum(
                lib.clip_end_i32[seg_clip].long(),
                lib.starts_i32[seg_clip].long() + (k_idx + 1) * self.segment - 1,
            ).to(torch.int32)
        else:
            seg_clip = todo_clips
            seg_start = lib.starts_i32[todo_clips].clone()
            seg_end = lib.clip_end_i32[todo_clips].clone()

        order = torch.argsort((seg_end - seg_start).long(), descending=True, stable=True)
        total_segs = int(order.shape[0])
        W_live = min(self.width, total_segs)
        # Keep workspace & bucketed CUDA graphs pinned to self.width whenever self.width >= 256 and already allocated (or total_segs >= 256)
        W = self.width if (self._use_triton and self.width >= 256 and (total_segs >= 256 or (self._ws_cache is not None and self._ws_cache["W"] == self.width))) else W_live

        swept_this_round = torch.zeros((n_clips,), dtype=torch.bool, device=dev)
        swept_this_round[todo_clips] = True
        unique_swept_this_round = int(swept_this_round.sum().item())

        if is_inc_sweep:
            clip_risk = self._pers_clip_risk.clone()
            clip_body_peak = self._pers_clip_body_peak.clone()
            peak_frame = self._pers_peak_frame.clone()
            bin_peak = self._pers_bin_peak.clone()
            clip_danger = self.clip_danger_ratio.clone()
            clip_ori_bad = self._pers_clip_ori_bad.clone()
            clip_risk[todo_clips] = 0.0
            clip_body_peak[todo_clips] = 0.0
            peak_frame[todo_clips] = lib.starts_i32[todo_clips].long()
            clip_danger[todo_clips] = 0.0
            clip_ori_bad[todo_clips] = 0
            bin_peak.masked_fill_(swept_this_round[lib.bin_clip_i32.long()], 0.0)
        else:
            clip_risk = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
            clip_body_peak = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
            peak_frame = lib.starts_i32.clone().long()
            bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
            clip_danger = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
            clip_ori_bad = torch.zeros((n_clips,), dtype=torch.int32, device=dev)

        _INF_FRAME = 2_000_000_000
        ff_min_tmp = torch.full((n_clips,), _INF_FRAME, dtype=torch.int32, device=dev)

        use_oracle_hist = (
            oracle_pool is not None
            and oracle_pool.hist_len == self.obs_hist
            and oracle_pool.proprio_dim == self.hist_frame_dim
        )
        ck_stride = 5
        ck_slots = max(2, (int(oracle_lead_max) // ck_stride) + 2)
        oracle_carry_prob = min(1.0, float(max(oracle_carry_target, 0)) / max(float(n_bins), 1.0))

        # Fast Fused Triton + CUDA-Graph-Chunked Path (zero per-step .nonzero() syncs, zero hist_cur clone!)
        if self._use_triton and (oracle_pool is None or oracle_pool.use_triton):
            ws = self._get_exam_workspace(W, ck_slots, use_bf16_actor, oracle_pool is not None, use_oracle_hist)
            ws["bin_peak"].copy_(bin_peak)
            bin_peak_ws = ws["bin_peak"]
            q_cur = ws["q_cur"]
            v_cur = ws["v_cur"]
            ws_cur = ws["ws_cur"]
            pa_cur = ws["pa_cur"]
            f_cur = ws["f_cur"]
            f_next = ws["f_next"]
            end_cur = ws["end_cur"]
            slot_clip_cur = ws["slot_clip_cur"]
            aobs_buf = ws["aobs_buf"]
            aobs_norm_buf = ws["aobs_norm_buf"]
            a_tanh_buf = ws["a_tanh_buf"]
            a_nm_buf = ws["a_nm_buf"]
            ctrl_buf = ws["ctrl_buf"]
            q_n_buf = ws["q_n"]
            v_n_buf = ws["v_n"]
            ws_n_buf = ws["ws_n"]
            xpos_n_buf = ws["xpos_n"]
            xquat_n_buf = ws["xquat_n"]
            cvel_n_buf = ws["cvel_n"]
            m_qpos = ws["m_qpos"]
            m_qvel = ws["m_qvel"]
            m_bpos = ws["m_bpos"]
            m_bquat = ws["m_bquat"]
            m_blin = ws["m_blin"]
            m_bang = ws["m_bang"]
            m_goal = ws["m_goal"]
            zero_eb = ws["zero_eb"]
            zero_u8 = ws["zero_u8"]
            idx_iota = ws["idx_iota"]
            out_rew = ws["out_rew"]
            out_term = ws["out_term"]
            out_prop = ws["out_prop"]
            out_anc = ws["out_anc"]
            out_rerr = ws["out_rerr"]
            speak = ws["speak"]
            sdanger = ws["sdanger"]
            sbody = ws["sbody"]
            spf = ws["spf"]
            sff = ws["sff"]
            sori = ws["sori"]
            done = ws["done"]
            active = ws["active"]
            cap_bin = ws["cap_bin"]
            step_idx_t = ws["step_idx_t"]
            round_seed_t = ws["round_seed_t"]
            ex_hard_cnt = ws["ex_hard_cnt"]
            ex_carry_cnt = ws["ex_carry_cnt"]
            ck_slots_ws = ws["ck_slots"]
            ck_q = ws["ck_q"]
            ck_v = ws["ck_v"]
            ck_pa = ws["ck_pa"]
            ck_f = ws["ck_f"]
            ck_clip = ws["ck_clip"]
            ck_valid = ws["ck_valid"]
            ck_hist = ws["ck_hist"]

            aobs_dt = ws["aobs_dt"]
            tcfg = self.sim._make_task_cfg()
            h_off = self.obs_hist * self.hist_frame_dim
            goal_dim = self.goal_steps * self.goal_frame_dim
            g_off_aobs = self.aobs_dim - goal_dim
            has_sparse_go = bool(getattr(self.task, "has_sparse_goal_offsets", False)) or self.goal_rel_pos_full6d
            has_carry = carry_bank is not None
            has_oracle = oracle_pool is not None
            round_seed = int(((cur_round + 1) * 0x9E3779B1) & 0x7FFFFFFF)
            round_seed_t.fill_(round_seed)
            scom_full = self.sim._get_scom_scratch(W, dev)

            if has_carry:
                self._carry_winner.fill_(-1)
            ex_hard_cnt.zero_()
            ex_carry_cnt.zero_()
            step_idx_t.zero_()

            # Prepare fixed-address fused Exam Actor:
            # Prefer KDA-v4 Exact Sym-Hadamard (+ optional Rowwise Sym-FP8 @ M>=8192) when fast_actor is passed!
            exam_actor: Any | None = None
            if use_bf16_actor and _ExamSymFastActor.can_accelerate(fast_actor):
                sym_sig = _ExamSymFastActor.arch_signature(fast_actor, W, bool(use_fp8_actor))
                if self._sym_fast_actor_cache is None or self._sym_fast_actor_cache.sig != sym_sig:
                    self._sym_fast_actor_cache = _ExamSymFastActor(fast_actor, W, bool(use_fp8_actor), dev)
                    self._exam_graph = None
                    self._exam_graphs = {}
                    self._exam_buckets = []
                    self._exam_graph_key = None
                self._sym_fast_actor_cache.sync_weights(fast_actor, obs_norm=obs_norm)
                exam_actor = self._sym_fast_actor_cache
            elif _ExamFastActor.can_accelerate(actor_mod):
                fa_sig = _ExamFastActor.arch_signature(actor_mod, W, bool(use_bf16_actor))
                if self._fast_actor_cache is None or self._fast_actor_cache.sig != fa_sig:
                    self._fast_actor_cache = _ExamFastActor(actor_mod, W, bool(use_bf16_actor), dev)
                    self._exam_graph = None
                    self._exam_graphs = {}
                    self._exam_buckets = []
                    self._exam_graph_key = None
                self._fast_actor_cache.sync_weights(actor_mod, obs_norm=obs_norm)
                exam_actor = self._fast_actor_cache
            fast_actor = exam_actor

            def _materialize_ref_fast(f_s: torch.Tensor, *, direct_goal_into_aobs: bool = False) -> None:
                n_w_loc = int(f_s.shape[0])
                qp = m_qpos[:n_w_loc]
                bp = m_bpos[:n_w_loc]
                bq = m_bquat[:n_w_loc]
                bl = m_blin[:n_w_loc]
                ba = m_bang[:n_w_loc]
                if has_sparse_go:
                    lib.materialize(
                        f_s, goal_steps=0,
                        out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba,
                        engine=self.sim,
                    )
                    if direct_goal_into_aobs:
                        self.task.actor_goal_ref_into(f_s, aobs_buf[:n_w_loc], out_gref_off=g_off_aobs)
                    else:
                        self.task.actor_goal_ref_into(f_s, m_goal[:n_w_loc])
                else:
                    lib.materialize(
                        f_s, goal_steps=self.goal_steps,
                        out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba, out_goal_f32=m_goal[:n_w_loc],
                        engine=self.sim,
                    )

            def _kin_obs_fast(
                q_s: torch.Tensor, v_s: torch.Tensor, pa_s: torch.Tensor, n_w_loc: int, f_s: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                qp = m_qpos[:n_w_loc]
                bp = m_bpos[:n_w_loc]
                bq = m_bquat[:n_w_loc]
                bl = m_blin[:n_w_loc]
                ba = m_bang[:n_w_loc]
                st_cur = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
                rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
                    ctypes.byref(tcfg), n_w_loc, 0,
                    _ptr(q_s), _ptr(v_s), _ptr(pa_s), _ptr(pa_s), _ptr(zero_eb[:n_w_loc]),
                    _ptr(qp), _ptr(bp), _ptr(bq), _ptr(bl), _ptr(ba),
                    _ptr(idx_iota[:n_w_loc]), _ptr(idx_iota[:n_w_loc]), _ptr(zero_u8[:n_w_loc]),
                    _ptr(out_rew[:n_w_loc]), _ptr(out_term[:n_w_loc]),
                    _ptr(out_prop[:n_w_loc]), _ptr(out_anc[:n_w_loc]), _ptr(out_rerr[:n_w_loc]),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), st_cur,
                )
                if rc != 0:
                    raise RuntimeError(f"exam kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")
                if self._need_pelvis_ori_fallback and f_s is not None:
                    out_anc[:n_w_loc, 3:9].copy_(self.task.compute_pelvis_ori6d(q_s, f_s))
                return out_prop[:n_w_loc], out_anc[:n_w_loc, 3:9], m_goal[:n_w_loc], qp, bp

            def _compute_prop_anc_goal_fast(
                q_s: torch.Tensor, v_s: torch.Tensor, pa_s: torch.Tensor, f_s: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                _materialize_ref_fast(f_s, direct_goal_into_aobs=False)
                return _kin_obs_fast(q_s, v_s, pa_s, int(f_s.shape[0]), f_s=f_s)

            def _fill_slots_fused(sg: torch.Tensor, dst_ids: torch.Tensor | None, n_w_scope: int | None = None) -> None:
                n_w_loc = int(sg.shape[0])
                f0 = seg_start[sg]
                e0 = seg_end[sg]
                c0 = seg_clip[sg].to(torch.int32)
                # Reuse fixed-address q_n_buf / v_n_buf / zero_eb scratch (zero dynamic allocs!)
                q0_s = q_n_buf[:n_w_loc]
                v0_s = v_n_buf[:n_w_loc]
                lib.decode_qpos_qvel(f0, out_qpos=q0_s, out_qvel=v0_s, engine=self.sim)
                if self.leg_separator is not None:
                    is_first = f0 == lib.starts_i32[seg_clip[sg]]
                    self.leg_separator.separate_inplace(q0_s, active_mask=is_first)
                _compute_prop_anc_goal_fast(q0_s, v0_s, zero_eb[:n_w_loc], f0)
                _exam_refill_scatter_kernel[(n_w_loc,)](
                    dst_ids if dst_ids is not None else idx_iota[:n_w_loc],
                    f0, e0, c0,
                    q0_s, v0_s,
                    out_prop[:n_w_loc], out_anc[:n_w_loc], m_goal[:n_w_loc],
                    f_cur, end_cur, slot_clip_cur,
                    q_cur, v_cur, ws_cur, pa_cur, aobs_buf,
                    speak, sdanger, sbody, spf, sff, sori, done.view(torch.uint8),
                    ck_q if has_oracle else self._dummy_f32,
                    ck_v if has_oracle else self._dummy_f32,
                    ck_pa if has_oracle else self._dummy_f32,
                    ck_f if has_oracle else self._dummy_i32,
                    ck_clip if has_oracle else self._dummy_i32,
                    ck_valid.view(torch.uint8) if has_oracle else self._dummy_u8,
                    ck_hist.view(W, ck_slots_ws, h_off) if (has_oracle and ck_hist is not None) else self._dummy_f16,
                    H_HIST=self.obs_hist,
                    HIST_DIM=self.hist_frame_dim,
                    OBS_ORI_HIST=1 if self.obs_ori_hist else 0,
                    GOAL_DIM=goal_dim,
                    AOBS_DIM=self.aobs_dim,
                    ANC_STRIDE=BM_ANCHOR_DIM,
                    CK_SLOTS=ck_slots_ws,
                    HAS_ORACLE=1 if has_oracle else 0,
                    USE_ORACLE_HIST=1 if use_oracle_hist else 0,
                    BLOCK_G=128,
                    num_warps=4,
                )
                if self.use_pi_body:
                    m_pi = n_w_loc if dst_ids is None else (int(n_w_scope) if n_w_scope is not None else W)
                    launch_pi_body_fwd(
                        self.sim,
                        aobs_buf[:m_pi],
                        f_cur[:m_pi],
                        lib.last_i32,
                        prop_off=self.prop_off,
                        pi_off=self.pi_off,
                        bones_ref=lib.ref,
                        bones_is_fp16=bool(lib.is_fp16),
                        skip_mask_u8=done[:m_pi].view(torch.uint8),
                    )

            mat_stream = self._exam_mat_stream
            ev_fnext = self._ev_fnext
            ev_mat_done = self._ev_mat_done
            use_mat_overlap = (mat_stream is not None) and (ev_fnext is not None) and (ev_mat_done is not None)

            def _exam_one_step(n_w_loc: int) -> None:
                cur_s = torch.cuda.current_stream(dev)
                st_cur = ctypes.c_void_p(cur_s.cuda_stream)
                if fast_actor is not None:
                    if obs_norm is not None and not fast_actor.has_obs_norm:
                        obs_norm.apply_fwd(aobs_buf[:n_w_loc], aobs_norm_buf[:n_w_loc])
                        aobs_in = aobs_norm_buf[:n_w_loc]
                    else:
                        aobs_in = aobs_buf[:n_w_loc]
                    raw_mm = fast_actor.forward_raw_mean(aobs_in)
                    _exam_head_action_to_ctrl_kernel[(n_w_loc,)](
                        f_cur[:n_w_loc],
                        end_cur[:n_w_loc],
                        raw_mm,
                        fast_actor.mean_bias,
                        lib.ref,
                        self.alpha,
                        self.q0,
                        self.ctrl_lo,
                        self.ctrl_hi,
                        self.prior_vel_coeff,
                        f_next[:n_w_loc],
                        a_nm_buf[:n_w_loc],
                        ctrl_buf[:n_w_loc],
                        float(fast_actor.mean_scale),
                        float(fast_actor.action_head_beta),
                        float(self.action_range),
                        RESIDUAL_ACTION=1 if self.residual_action else 0,
                        HAS_PRIOR=1 if (self.action_prior_rho != 0.0) else 0,
                        num_warps=1,
                    )
                else:
                    if obs_norm is not None:
                        obs_norm.apply_fwd(aobs_buf[:n_w_loc], aobs_norm_buf[:n_w_loc])
                        aobs_in = aobs_norm_buf[:n_w_loc]
                    else:
                        aobs_in = aobs_buf[:n_w_loc]
                    actor_mod.explore_in_place(aobs_in, a_tanh_buf[:n_w_loc], deterministic=True, use_amp=use_bf16_actor)
                    _exam_action_to_ctrl_kernel[(n_w_loc,)](
                        f_cur[:n_w_loc],
                        end_cur[:n_w_loc],
                        a_tanh_buf[:n_w_loc],
                        lib.ref,
                        self.alpha,
                        self.q0,
                        self.ctrl_lo,
                        self.ctrl_hi,
                        self.prior_vel_coeff,
                        f_next[:n_w_loc],
                        a_nm_buf[:n_w_loc],
                        ctrl_buf[:n_w_loc],
                        float(self.action_range),
                        RESIDUAL_ACTION=1 if self.residual_action else 0,
                        HAS_PRIOR=1 if (self.action_prior_rho != 0.0) else 0,
                        num_warps=1,
                    )

                # Overlap reference materialization + direct goal_ref write on side stream with physics!
                if use_mat_overlap:
                    assert mat_stream is not None and ev_fnext is not None and ev_mat_done is not None
                    ev_fnext.record(cur_s)
                    with torch.cuda.stream(mat_stream):
                        mat_stream.wait_event(ev_fnext)
                        _materialize_ref_fast(f_next[:n_w_loc], direct_goal_into_aobs=has_sparse_go)
                        ev_mat_done.record(mat_stream)

                scfg = self.sim._make_sim_cfg(n_w_loc, record_tape=False)
                wpb_use = 4 if n_w_loc >= 4096 else int(self.sim.fwd_wpb)
                rc = self.sim._lib.g1_launch_step_kin_fwd(
                    ctypes.byref(scfg),
                    _ptr(q_cur[:n_w_loc]),
                    _ptr(v_cur[:n_w_loc]),
                    _ptr(ws_cur[:n_w_loc]),
                    _ptr(ctrl_buf[:n_w_loc]),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    _ptr(q_n_buf[:n_w_loc]),
                    _ptr(v_n_buf[:n_w_loc]),
                    _ptr(ws_n_buf[:n_w_loc]),
                    0,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    wpb_use,
                    _ptr(xpos_n_buf[:n_w_loc]),
                    _ptr(xquat_n_buf[:n_w_loc]),
                    _ptr(cvel_n_buf[:n_w_loc]),
                    _ptr(scom_full[:n_w_loc]),
                    st_cur,
                )
                if rc != 0:
                    raise RuntimeError(f"exam g1_launch_step_kin_fwd failed ({rc})")

                if use_mat_overlap:
                    assert ev_mat_done is not None
                    cur_s.wait_event(ev_mat_done)
                else:
                    _materialize_ref_fast(f_next[:n_w_loc], direct_goal_into_aobs=has_sparse_go)

                prop_n, _, gl_n, ref_qp_n, ref_bp_n = _kin_obs_fast(
                    q_n_buf[:n_w_loc], v_n_buf[:n_w_loc], a_nm_buf[:n_w_loc], n_w_loc, f_s=f_next[:n_w_loc]
                )

                _exam_step_bookkeeping_kernel[(n_w_loc,)](
                    step_idx_t,
                    q_n_buf[:n_w_loc],
                    v_n_buf[:n_w_loc],
                    ws_n_buf[:n_w_loc],
                    a_nm_buf[:n_w_loc],
                    xpos_n_buf[:n_w_loc],
                    prop_n,
                    out_anc[:n_w_loc],
                    gl_n,
                    ref_qp_n,
                    ref_bp_n,
                    self.bm_link_ids_i32,
                    f_cur[:n_w_loc],
                    f_next[:n_w_loc],
                    end_cur[:n_w_loc],
                    slot_clip_cur[:n_w_loc],
                    q_cur[:n_w_loc],
                    v_cur[:n_w_loc],
                    ws_cur[:n_w_loc],
                    pa_cur[:n_w_loc],
                    aobs_buf[:n_w_loc],
                    speak[:n_w_loc],
                    sdanger[:n_w_loc],
                    sbody[:n_w_loc],
                    spf[:n_w_loc],
                    sff[:n_w_loc],
                    sori[:n_w_loc],
                    done[:n_w_loc].view(torch.uint8),
                    active[:n_w_loc].view(torch.uint8),
                    lib.clip_id_i32,
                    lib.starts_i32,
                    lib.clip_bin_offset_i32,
                    bin_peak_ws.view(torch.int32),
                    cap_bin[:n_w_loc],
                    self._carry_winner,
                    ck_q if has_oracle else self._dummy_f32,
                    ck_v if has_oracle else self._dummy_f32,
                    ck_pa if has_oracle else self._dummy_f32,
                    ck_f if has_oracle else self._dummy_i32,
                    ck_clip if has_oracle else self._dummy_i32,
                    ck_valid.view(torch.uint8) if has_oracle else self._dummy_u8,
                    ck_hist.view(W, ck_slots_ws, h_off) if (has_oracle and ck_hist is not None) else self._dummy_f16,
                    oracle_pool.easy_ptr if has_oracle else self._dummy_i64,
                    oracle_pool._easy_delta if has_oracle else self._dummy_i32,
                    oracle_pool.hard_ptr if has_oracle else self._dummy_i64,
                    oracle_pool._hard_delta if has_oracle else self._dummy_i32,
                    oracle_pool._q36_buf if has_oracle else self._dummy_f32,
                    oracle_pool._v35_buf if has_oracle else self._dummy_f32,
                    oracle_pool._a_prev_buf if has_oracle else self._dummy_f32,
                    oracle_pool._frame_idx_buf if has_oracle else self._dummy_i32,
                    oracle_pool._clip_id_buf if has_oracle else self._dummy_i32,
                    oracle_pool._is_hard_buf.view(torch.uint8) if has_oracle else self._dummy_u8,
                    oracle_pool._has_obs_hist_buf.view(torch.uint8) if has_oracle else self._dummy_u8,
                    oracle_pool._obs_hist_buf.view(oracle_pool.capacity + 1, oracle_pool.hist_elems) if has_oracle else self._dummy_f16,
                    ex_hard_cnt,
                    ex_carry_cnt,
                    round_seed_t,
                    float(oracle_carry_prob),
                    int(oracle_lead_min),
                    int(oracle_lead_max),
                    H_HIST=self.obs_hist,
                    HIST_DIM=self.hist_frame_dim,
                    OBS_ORI_HIST=1 if self.obs_ori_hist else 0,
                    GOAL_DIM=goal_dim,
                    AOBS_DIM=self.aobs_dim,
                    ANC_STRIDE=BM_ANCHOR_DIM,
                    BODY_EVERY=self.body_every,
                    CK_STRIDE=ck_stride,
                    CK_SLOTS=ck_slots_ws,
                    BIN_SIZE_C=BIN_SIZE,
                    CARRY_MASK=carry_bank.mask if has_carry else 0,
                    EASY_CAP=oracle_pool.easy_capacity if has_oracle else 1,
                    HARD_CAP=oracle_pool.hard_capacity if has_oracle else 1,
                    HAS_CARRY=1 if has_carry else 0,
                    HAS_ORACLE=1 if has_oracle else 0,
                    USE_ORACLE_HIST=1 if use_oracle_hist else 0,
                    COPY_GOAL=0 if has_sparse_go else 1,
                    TRACK_ORI_BAD=1 if self.track_ori_bad else 0,
                    COS_HALF_ORI=float(COS_HALF_STRICT_ORI),
                    BLOCK_G=128,
                    num_warps=4,
                )

                if self.use_pi_body:
                    launch_pi_body_fwd(
                        self.sim,
                        aobs_buf[:n_w_loc],
                        f_cur[:n_w_loc],
                        lib.last_i32,
                        prop_off=self.prop_off,
                        pi_off=self.pi_off,
                        bones_ref=lib.ref,
                        bones_is_fp16=bool(lib.is_fp16),
                        skip_mask_u8=done[:n_w_loc].view(torch.uint8),
                    )

                if has_carry:
                    assert carry_bank is not None
                    _exam_carry_commit_kernel[(n_w_loc,)](
                        cap_bin[:n_w_loc],
                        self._carry_winner,
                        q_n_buf[:n_w_loc],
                        v_n_buf[:n_w_loc],
                        a_nm_buf[:n_w_loc],
                        f_next[:n_w_loc],
                        carry_bank.p_f32,
                        carry_bank.state_f16,
                        carry_bank.frame_i32,
                        carry_bank.bin_i32,
                        CARRY_MASK=carry_bank.mask,
                        num_warps=4,
                    )

                _exam_step_commit_kernel[(1,)](
                    step_idx_t,
                    oracle_pool._easy_delta if has_oracle else self._dummy_i32,
                    oracle_pool._hard_delta if has_oracle else self._dummy_i32,
                    oracle_pool.easy_ptr if has_oracle else self._dummy_i64,
                    oracle_pool.easy_count if has_oracle else self._dummy_i64,
                    oracle_pool.total_pushed_easy if has_oracle else self._dummy_i64,
                    oracle_pool.hard_ptr if has_oracle else self._dummy_i64,
                    oracle_pool.hard_count if has_oracle else self._dummy_i64,
                    oracle_pool.total_pushed_hard if has_oracle else self._dummy_i64,
                    EASY_CAP=oracle_pool.easy_capacity if has_oracle else 1,
                    HARD_CAP=oracle_pool.hard_capacity if has_oracle else 1,
                    HAS_ORACLE=1 if has_oracle else 0,
                    num_warps=1,
                )

            # KDA-v2: Lazily capture shared-pool bucketed CUDA Graphs (W down to 64) BEFORE initializing live state!
            # Eliminates the ~900-step ungraphed eager tail (~1.04s CPU overhead per incremental exam!).
            use_graph_chunk = (W >= 256) and (self.refill_every >= 1)
            if use_graph_chunk:
                if fast_actor is not None:
                    actor_key: Any = ("fast", id(fast_actor), fast_actor.sig, bool(fast_actor.has_obs_norm))
                else:
                    actor_key = ("mod", id(actor_mod), tuple(p.data_ptr() for p in actor_mod.parameters()))
                g_key = (
                    actor_key,
                    id(obs_norm),
                    id(carry_bank),
                    id(oracle_pool),
                    W,
                    self.refill_every,
                    int(oracle_lead_min),
                    int(oracle_lead_max),
                    round(oracle_carry_prob, 8),
                    bool(use_bf16_actor),
                    bool(self.track_ori_bad),
                )
                was_training_cap = actor_mod.training
                actor_mod.eval()
                try:
                    if self._exam_graph is None or self._exam_graph_key != g_key:
                        # Safe zero-initialized inputs + active=False guarantees 0 mutations to persistent state!
                        active.zero_()
                        done.fill_(True)
                        f_cur.zero_()
                        end_cur.zero_()
                        q_cur.zero_()
                        q_cur[:, 2] = 0.78
                        q_cur[:, 6] = 1.0
                        v_cur.zero_()
                        ws_cur.zero_()
                        pa_cur.zero_()
                        aobs_buf.zero_()
                        buckets = [W]
                        for _b in (24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256, 128, 64):
                            if _b < W and _b not in buckets:
                                buckets.append(_b)
                        torch.cuda.synchronize(dev)
                        s_wu = torch.cuda.Stream(device=dev)
                        s_wu.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(s_wu):
                            for _b in buckets:
                                _exam_one_step(_b)
                        torch.cuda.current_stream(dev).wait_stream(s_wu)
                        torch.cuda.synchronize(dev)
                        graphs_map: dict[int, torch.cuda.CUDAGraph] = {}
                        g_full = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_full):
                            for _ in range(self.refill_every):
                                _exam_one_step(W)
                        graphs_map[W] = g_full
                        shared_pool = g_full.pool()
                        for _b in buckets[1:]:
                            g_b = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_b, pool=shared_pool):
                                for _ in range(self.refill_every):
                                    _exam_one_step(_b)
                            graphs_map[_b] = g_b
                        torch.cuda.synchronize(dev)
                        self._exam_graph = g_full
                        self._exam_graphs = graphs_map
                        self._exam_buckets = buckets
                        self._exam_graph_key = g_key
                        step_idx_t.zero_()
                finally:
                    if was_training_cap:
                        actor_mod.train()

            def _pad_inactive_slots(start_i: int, end_i: int) -> None:
                if start_i < end_i:
                    active[start_i:end_i].zero_()
                    done[start_i:end_i].fill_(True)
                    f_cur[start_i:end_i].zero_()
                    end_cur[start_i:end_i].zero_()
                    q_cur[start_i:end_i].zero_()
                    q_cur[start_i:end_i, 2] = 0.78
                    q_cur[start_i:end_i, 6] = 1.0
                    v_cur[start_i:end_i].zero_()
                    ws_cur[start_i:end_i].zero_()
                    pa_cur[start_i:end_i].zero_()
                    aobs_buf[start_i:end_i].zero_()

            def _pick_bucket(n_alive: int) -> int:
                if not use_graph_chunk or not self._exam_buckets:
                    return n_alive
                chosen = self._exam_buckets[0]
                for _b in self._exam_buckets:
                    if _b >= n_alive:
                        chosen = _b
                    else:
                        break
                return chosen

            n_init = min(W, total_segs)
            n_w = _pick_bucket(n_init) if n_init < W else W
            slot_seg = order[:n_init].clone()
            _fill_slots_fused(slot_seg, None)
            active[:n_init].fill_(True)
            _pad_inactive_slots(n_init, n_w)

            nxt = n_init
            steps = 0
            was_training = actor_mod.training
            actor_mod.eval()
            try:
                while True:
                    g_cur = self._exam_graphs.get(n_w) if use_graph_chunk else None
                    if g_cur is not None:
                        # During pure tail draining (nxt >= total_segs), replay small bucket graphs 2x/4x
                        # between .nonzero() syncs (100% bit-exact since done/inactive slots are strict no-ops!)
                        n_rep = (4 if n_w <= 256 else (2 if n_w <= 1024 else 1)) if (nxt >= total_segs) else 1
                        for _ in range(n_rep):
                            g_cur.replay()
                        steps += self.refill_every * n_rep
                    else:
                        for _ in range(self.refill_every):
                            _exam_one_step(n_w)
                            steps += 1

                    fin = (done[:n_w] & active[:n_w]).nonzero(as_tuple=False).flatten()
                    n_fin = int(fin.numel())
                    if n_fin > 0:
                        _grid_fin = (triton.cdiv(n_fin, 256),)
                        _exam_collect_fin_kernel[_grid_fin](
                            fin,
                            slot_clip_cur,
                            speak,
                            sdanger,
                            sbody,
                            sff,
                            sori,
                            clip_risk.view(torch.int32),
                            clip_danger.view(torch.int32),
                            clip_body_peak.view(torch.int32),
                            ff_min_tmp,
                            clip_ori_bad,
                            n_fin,
                            TRACK_ORI_BAD=1 if self.track_ori_bad else 0,
                            BLOCK=256,
                            num_warps=4,
                        )
                        _exam_peak_frame_fin_kernel[_grid_fin](
                            fin,
                            slot_clip_cur,
                            speak,
                            spf,
                            clip_risk,
                            peak_frame,
                            n_fin,
                            BLOCK=256,
                            num_warps=4,
                        )

                        take = min(n_fin, total_segs - nxt)
                        if take > 0:
                            ids = fin[:take]
                            sg = order[nxt : nxt + take]
                            nxt += take
                            slot_seg[ids] = sg
                            _fill_slots_fused(sg, ids, n_w_scope=n_w)
                        if take < n_fin:
                            active[fin[take:]] = False

                    if nxt >= total_segs:
                        alive = active[:n_w].nonzero(as_tuple=False).flatten()
                        n_al = int(alive.numel())
                        if n_al == 0:
                            break
                        next_w = _pick_bucket(n_al)
                        should_compact = (next_w < n_w) if use_graph_chunk else (n_al <= max(n_w // 2, 1))
                        if should_compact:
                            # Compact live slots in-place into [:n_al] and pad [n_al:next_w] for bucketed CUDA Graph!
                            f_cur[:n_al].copy_(f_cur[alive])
                            q_cur[:n_al].copy_(q_cur[alive])
                            v_cur[:n_al].copy_(v_cur[alive])
                            ws_cur[:n_al].copy_(ws_cur[alive])
                            pa_cur[:n_al].copy_(pa_cur[alive])
                            aobs_buf[:n_al].copy_(aobs_buf[alive])
                            end_cur[:n_al].copy_(end_cur[alive])
                            slot_seg = slot_seg[alive]
                            slot_clip_cur[:n_al].copy_(slot_clip_cur[alive])
                            speak[:n_al].copy_(speak[alive])
                            sdanger[:n_al].copy_(sdanger[alive])
                            sbody[:n_al].copy_(sbody[alive])
                            spf[:n_al].copy_(spf[alive])
                            sff[:n_al].copy_(sff[alive])
                            sori[:n_al].copy_(sori[alive])
                            done[:n_al].copy_(done[alive])
                            active[:n_al].copy_(active[alive])
                            if has_oracle:
                                assert ck_q is not None and ck_v is not None and ck_pa is not None
                                assert ck_f is not None and ck_clip is not None and ck_valid is not None
                                ck_q[:n_al].copy_(ck_q[alive])
                                ck_v[:n_al].copy_(ck_v[alive])
                                ck_pa[:n_al].copy_(ck_pa[alive])
                                ck_f[:n_al].copy_(ck_f[alive])
                                ck_clip[:n_al].copy_(ck_clip[alive])
                                ck_valid[:n_al].copy_(ck_valid[alive])
                                if ck_hist is not None:
                                    ck_hist[:n_al].copy_(ck_hist[alive])
                            _pad_inactive_slots(n_al, next_w)
                            n_w = next_w
            finally:
                if was_training:
                    actor_mod.train()

            bin_peak = bin_peak_ws.clone()
            oracle_hard_pushed = int(ex_hard_cnt[0].item())
            oracle_carry_pushed = int(ex_carry_cnt[0].item())

            ff_swept = torch.where(
                ff_min_tmp[todo_clips] < _INF_FRAME,
                ff_min_tmp[todo_clips],
                torch.full((n_swept,), -1, dtype=torch.int32, device=dev),
            )
            self.fail_frame[todo_clips] = ff_swept
            self.clip_danger_ratio.copy_(clip_danger)
            self.clip_seen[todo_clips] = True
            self._pers_clip_risk.copy_(clip_risk)
            self._pers_clip_body_peak.copy_(clip_body_peak)
            self._pers_peak_frame.copy_(peak_frame)
            self._pers_bin_peak.copy_(bin_peak)
            self._pers_clip_ori_bad.copy_(clip_ori_bad)
            cumulative_unique_coverage = int(self.clip_seen.sum().item())
            self.exam_round += 1

            torch.cuda.synchronize(dev)
            exam_s = time.perf_counter() - t0
            return {
                "bin_peak": bin_peak,
                "clip_risk": clip_risk,
                "clip_body_peak": clip_body_peak,
                "peak_frame": peak_frame,
                "clip_danger_ratio": self.clip_danger_ratio.clone(),
                "fail_frame": self.fail_frame.clone(),
                "clip_ori_bad_steps": clip_ori_bad.clone(),
                "swept_this_round": swept_this_round,
                "unique_swept_this_round": unique_swept_this_round,
                "cumulative_unique_coverage": cumulative_unique_coverage,
                "reexam_include_mirror": bool(self.reexam_include_mirror),
                "exam_round": cur_round,
                "n_swept_clips": n_swept,
                "incremental": is_inc_sweep,
                "exam_s": exam_s,
                "steps": steps,
                "oracle_hard_pushed": oracle_hard_pushed,
                "oracle_carry_pushed": oracle_carry_pushed,
            }

        # Pre-allocate exam buffers (reused across shrinking batches!)
        q_cur = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        v_cur = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        ws_cur = torch.zeros((W, G1_NV), dtype=torch.float32, device=dev)
        pa_cur = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        hist_cur = torch.empty((W, self.obs_hist, self.hist_frame_dim), dtype=torch.float32, device=dev)
        aobs_buf = torch.empty((W, self.aobs_dim), dtype=torch.float32, device=dev)
        a_tanh_buf = torch.empty((W, G1_NU), dtype=torch.float32, device=dev)

        # Materialization scratch for ref states
        m_qpos = torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        m_qvel = torch.empty((W, G1_NV), dtype=torch.float32, device=dev)
        m_bpos = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        m_bquat = torch.empty((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
        m_blin = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        m_bang = torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        m_goal = torch.empty((W, self.goal_steps * self.goal_frame_dim), dtype=torch.float32, device=dev)

        zero_eb = torch.zeros((W, G1_NU), dtype=torch.float32, device=dev)
        zero_u8 = torch.zeros((W,), dtype=torch.uint8, device=dev)
        idx_iota = torch.arange(W, dtype=torch.int32, device=dev)
        out_rew = torch.empty((W,), dtype=torch.float32, device=dev)
        out_term = torch.empty((W,), dtype=torch.float32, device=dev)
        out_prop = torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        out_anc = torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        out_rerr = torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)

        tcfg = self.sim._make_task_cfg()
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        h_off = self.obs_hist * self.hist_frame_dim

        def _compute_prop_anc_goal(
            q_s: torch.Tensor, v_s: torch.Tensor, pa_s: torch.Tensor, f_s: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n_w = int(f_s.shape[0])
            qp, bp, bq, bl, ba, gl = m_qpos[:n_w], m_bpos[:n_w], m_bquat[:n_w], m_blin[:n_w], m_bang[:n_w], m_goal[:n_w]
            if getattr(self.task, "has_sparse_goal_offsets", False) or self.goal_rel_pos_full6d:
                lib.materialize(
                    f_s, goal_steps=0,
                    out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba,
                    engine=self.sim,
                )
                self.task.actor_goal_ref_into(f_s, gl)
            else:
                lib.materialize(
                    f_s, goal_steps=self.goal_steps,
                    out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba, out_goal_f32=gl,
                    engine=self.sim,
                )
            rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
                ctypes.byref(tcfg), n_w, 0,
                _ptr(q_s), _ptr(v_s), _ptr(pa_s), _ptr(pa_s), _ptr(zero_eb[:n_w]),
                _ptr(qp), _ptr(bp), _ptr(bq), _ptr(bl), _ptr(ba),
                _ptr(idx_iota[:n_w]), _ptr(idx_iota[:n_w]), _ptr(zero_u8[:n_w]),
                _ptr(out_rew[:n_w]), _ptr(out_term[:n_w]),
                _ptr(out_prop[:n_w]), _ptr(out_anc[:n_w]), _ptr(out_rerr[:n_w]),
                ctypes.c_void_p(0), ctypes.c_void_p(0), stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"exam kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")
            if self._need_pelvis_ori_fallback:
                out_anc[:n_w, 3:9].copy_(self.task.compute_pelvis_ori6d(q_s, f_s))
            return out_prop[:n_w], out_anc[:n_w, 3:9], gl, qp, bp

        def _init_slots(sg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n_w = int(sg.shape[0])
            f0 = seg_start[sg]
            qp, qv, _ = lib.decode_qpos_qvel(f0, out_qpos=m_qpos[:n_w], out_qvel=m_qvel[:n_w], engine=self.sim)
            q0_s = qp.clone()
            v0_s = qv.clone()
            if self.leg_separator is not None:
                is_first = f0 == lib.starts_i32[seg_clip[sg]]
                self.leg_separator.separate_inplace(q0_s, active_mask=is_first)
            pa0_s = torch.zeros((n_w, G1_NU), dtype=torch.float32, device=dev)
            prop0, anc6_0, gl0, _, _ = _compute_prop_anc_goal(q0_s, v0_s, pa0_s, f0)
            fr0 = torch.cat((prop0, anc6_0), dim=-1) if self.obs_ori_hist else prop0
            h0 = fr0.unsqueeze(1).expand(n_w, self.obs_hist, self.hist_frame_dim).clone()
            ao0 = torch.empty((n_w, self.aobs_dim), dtype=torch.float32, device=dev)
            ao0[:, :h_off].copy_(h0.reshape(n_w, h_off))
            if not self.obs_ori_hist:
                ao0[:, h_off : h_off + 6].copy_(anc6_0)
            ao0[:, self.aobs_dim - gl0.shape[1] :].copy_(gl0)
            if self.use_pi_body:
                launch_pi_body_fwd(
                    self.sim,
                    ao0,
                    f0,
                    lib.last_i32,
                    prop_off=self.prop_off,
                    pi_off=self.pi_off,
                    bones_ref=lib.ref,
                    bones_is_fp16=bool(lib.is_fp16),
                )
            return f0, q0_s, v0_s, pa0_s, h0, ao0

        slot_seg = order[:W].clone()
        f_cur, q0, v0, pa0, h0, ao0 = _init_slots(slot_seg)
        q_cur.copy_(q0)
        v_cur.copy_(v0)
        pa_cur.copy_(pa0)
        hist_cur.copy_(h0)
        aobs_buf.copy_(ao0)
        end_cur = seg_end[slot_seg].clone()
        speak = torch.zeros((W,), dtype=torch.float32, device=dev)
        sdanger = torch.zeros((W,), dtype=torch.float32, device=dev)
        sbody = torch.zeros((W,), dtype=torch.float32, device=dev)
        spf = f_cur.clone().long()
        sff = torch.full((W,), -1, dtype=torch.int32, device=dev)
        sori = torch.zeros((W,), dtype=torch.int32, device=dev)
        done = torch.zeros((W,), dtype=torch.bool, device=dev)
        active = torch.ones((W,), dtype=torch.bool, device=dev)

        # Optional strided checkpoint ring for harvesting exact pre-failure exam states into OracleStatePool
        oracle_hard_pushed = 0
        oracle_carry_pushed = 0
        use_oracle_hist = (
            oracle_pool is not None
            and oracle_pool.hist_len == self.obs_hist
            and oracle_pool.proprio_dim == self.hist_frame_dim
        )
        ck_stride = 5
        ck_slots = max(2, (int(oracle_lead_max) // ck_stride) + 2)
        oracle_carry_prob = min(1.0, float(max(oracle_carry_target, 0)) / max(float(n_bins), 1.0))
        if oracle_pool is not None:
            ck_q = torch.empty((W, ck_slots, G1_NQ), dtype=torch.float32, device=dev)
            ck_v = torch.empty((W, ck_slots, G1_NV), dtype=torch.float32, device=dev)
            ck_pa = torch.empty((W, ck_slots, G1_NU), dtype=torch.float32, device=dev)
            ck_f = torch.zeros((W, ck_slots), dtype=torch.int32, device=dev)
            ck_clip = torch.full((W, ck_slots), -1, dtype=torch.int32, device=dev)
            ck_valid = torch.zeros((W, ck_slots), dtype=torch.bool, device=dev)
            ck_hist = (
                torch.empty((W, ck_slots, self.obs_hist, self.hist_frame_dim), dtype=torch.float16, device=dev)
                if use_oracle_hist
                else None
            )
            ck_q[:, 0].copy_(q0)
            ck_v[:, 0].copy_(v0)
            ck_pa[:, 0].copy_(pa0)
            ck_f[:, 0].copy_(f_cur)
            ck_clip[:, 0].copy_(seg_clip[slot_seg].to(torch.int32))
            ck_valid[:, 0].fill_(True)
            if ck_hist is not None:
                ck_hist[:, 0].copy_(h0.clamp(-65000.0, 65000.0).to(torch.float16))
        else:
            ck_q = ck_v = ck_pa = ck_f = ck_clip = ck_valid = ck_hist = None

        nxt = W
        steps = 0
        was_training = actor_mod.training
        actor_mod.eval()
        try:
            while True:
                n_w = int(f_cur.shape[0])
                if oracle_pool is not None and (steps % ck_stride) == 0 and steps > 0:
                    assert ck_q is not None and ck_v is not None and ck_pa is not None
                    assert ck_f is not None and ck_clip is not None and ck_valid is not None
                    ck_s = (steps // ck_stride) % ck_slots
                    live_pre = active & (~done)
                    lp2 = live_pre.unsqueeze(-1)
                    torch.where(lp2, q_cur[:n_w], ck_q[:n_w, ck_s], out=ck_q[:n_w, ck_s])
                    torch.where(lp2, v_cur[:n_w], ck_v[:n_w, ck_s], out=ck_v[:n_w, ck_s])
                    torch.where(lp2, pa_cur[:n_w], ck_pa[:n_w, ck_s], out=ck_pa[:n_w, ck_s])
                    torch.where(live_pre, f_cur, ck_f[:n_w, ck_s], out=ck_f[:n_w, ck_s])
                    torch.where(live_pre, seg_clip[slot_seg].to(torch.int32), ck_clip[:n_w, ck_s], out=ck_clip[:n_w, ck_s])
                    ck_valid[:n_w, ck_s].copy_(live_pre)
                    if ck_hist is not None:
                        torch.where(
                            lp2.unsqueeze(-1),
                            hist_cur[:n_w].clamp(-65000.0, 65000.0).to(torch.float16),
                            ck_hist[:n_w, ck_s],
                            out=ck_hist[:n_w, ck_s],
                        )
                aobs_in = obs_norm.apply_fwd_copy(aobs_buf[:n_w]) if obs_norm is not None else aobs_buf[:n_w]
                actor_mod.explore_in_place(aobs_in, a_tanh_buf[:n_w], deterministic=True, use_amp=use_bf16_actor)
                a_nm = a_tanh_buf[:n_w] * self.action_range

                f_next = torch.minimum(f_cur + 1, end_cur)
                if self.action_prior_rho != 0.0:
                    ref_qd = lib.ref[f_next.long(), 42:71].float()
                    a_nm = a_nm + ref_qd * self.prior_vel_coeff.unsqueeze(0)

                if self.residual_action:
                    base_q = lib.ref[f_next.long(), 7:36].float()
                else:
                    base_q = self.q0.unsqueeze(0)
                ctrl = torch.clamp(base_q + self.alpha.unsqueeze(0) * a_nm, self.ctrl_lo, self.ctrl_hi)

                q_n, v_n, ws_n, xpos_n, _, _ = self.sim.step_kin_notape(
                    q_cur[:n_w], v_cur[:n_w], ws_cur[:n_w], ctrl, None, None
                )
                prop_n, anc6_n, gl_n, ref_qp_n, ref_bp_n = _compute_prop_anc_goal(q_n, v_n, a_nm, f_next)

                # Exact termination margin (height/0.25, tilt/0.80) + nonfinite guard
                nonfin = (~torch.isfinite(q_n).all(dim=-1)) | (~torch.isfinite(v_n).all(dim=-1))
                dz = (ref_qp_n[:, 2] - q_n[:, 2]).abs()
                rzz_sim = 1.0 - 2.0 * (q_n[:, 3] ** 2 + q_n[:, 4] ** 2)
                rzz_ref = 1.0 - 2.0 * (ref_qp_n[:, 3] ** 2 + ref_qp_n[:, 4] ** 2)
                dtilt = (rzz_ref - rzz_sim).abs()
                m = torch.where(nonfin, torch.ones_like(dz), torch.maximum(dz / TERM_HEIGHT, dtilt / TERM_TILT))
                m_c = m.clamp(0.0, 1.0)
                fell_now = (m > 1.0) | nonfin
                m_danger = torch.where(fell_now, torch.maximum(m, torch.ones_like(m)), m)

                live = active & (~done)
                better_peak = live & (m_c > speak)
                spf = torch.where(better_peak, f_next.long(), spf)
                speak = torch.where(live, torch.maximum(speak, m_c), speak)
                sdanger = torch.where(live, torch.maximum(sdanger, m_danger), sdanger)
                first_fail = live & fell_now & (sff < 0)
                sff = torch.where(first_fail, f_next.to(torch.int32), sff)
                if self.track_ori_bad:
                    q_sim4 = q_n[:, 3:7]
                    q_ref4 = ref_qp_n[:, 3:7]
                    q_dot = (q_sim4 * q_ref4).sum(dim=-1).abs()
                    nq_s = q_sim4.norm(dim=-1).clamp_min(1.0e-6)
                    nq_r = q_ref4.norm(dim=-1).clamp_min(1.0e-6)
                    ori_bad_now = nonfin | ((q_dot / (nq_s * nq_r)) < COS_HALF_STRICT_ORI)
                    sori = sori + (live & ori_bad_now).to(torch.int32)

                if (steps % self.body_every) == 0:
                    xpos_14 = xpos_n[:, self.bm_link_ids, :]
                    berr = torch.where(nonfin, torch.full_like(dz, 1.0), self._anchored_body_rms_err(q_n, xpos_14, ref_qp_n, ref_bp_n))
                    sbody = torch.where(live, torch.maximum(sbody, berr), sbody)

                b_cur = lib.frame_to_bin(f_cur).to(torch.int32)
                b_next = lib.frame_to_bin(f_next).to(torch.int32)
                bin_peak.scatter_reduce_(0, b_next.long(), torch.where(live, m_c, torch.zeros_like(m_c)), reduce="amax", include_self=True)

                end_now = f_next >= end_cur
                cap_bin = live & (b_next != b_cur) & (~fell_now) & (~end_now)
                if carry_bank is not None:
                    # Harvest real-physics carried states on every clean bin transition from frame-0 exam rollouts!
                    carry_bank.write_batch(q_n, v_n, a_nm, f_next, b_next, cap_bin)

                # Harvest exact real-physics pre-failure checkpoints for every falling exam clip!
                if oracle_pool is not None:
                    fell_idx = (live & fell_now).nonzero(as_tuple=False).flatten()
                    if fell_idx.numel() > 0:
                        assert ck_q is not None and ck_v is not None and ck_pa is not None
                        assert ck_f is not None and ck_clip is not None and ck_valid is not None
                        c_f = seg_clip[slot_seg[fell_idx]].to(torch.int32)  # [M]
                        ff = f_next[fell_idx]                                # [M]
                        age = ff.unsqueeze(1) - ck_f[fell_idx]               # [M, S]
                        ok = ck_valid[fell_idx] & (ck_clip[fell_idx] == c_f.unsqueeze(1)) & (age >= 1)
                        in_win = ok & (age >= int(oracle_lead_min)) & (age <= int(oracle_lead_max))
                        has_win = in_win.any(dim=1)
                        # Fallback to earliest valid checkpoint of this clip if clip fell in < oracle_lead_min steps
                        fb_score = torch.where(ok, age, torch.full_like(age, -1))
                        fb_s = fb_score.argmax(dim=1)
                        fb_ok = ok.any(dim=1) & (~has_win)
                        sel_mask = in_win.clone()
                        if bool(fb_ok.any()):
                            rows_fb = fb_ok.nonzero(as_tuple=False).flatten()
                            sel_mask[rows_fb, fb_s[rows_fb]] = True
                        pairs = sel_mask.nonzero(as_tuple=False)
                        if pairs.numel() > 0:
                            env_p = fell_idx[pairs[:, 0]]
                            slot_p = pairs[:, 1]
                            oracle_pool.push_states(
                                ck_q[env_p, slot_p],
                                ck_v[env_p, slot_p],
                                ck_f[env_p, slot_p],
                                ck_pa[env_p, slot_p],
                                ck_hist[env_p, slot_p] if ck_hist is not None else None,
                                is_hard=True,
                                clip_id=ck_clip[env_p, slot_p],
                            )
                            oracle_hard_pushed += int(pairs.shape[0])

                done = done | (live & (fell_now | end_now))

                # Update live state & observation history
                q_cur[:n_w].copy_(torch.where(nonfin.unsqueeze(-1), ref_qp_n, q_n))
                v_cur[:n_w].copy_(torch.where(nonfin.unsqueeze(-1), torch.zeros_like(v_n), v_n))
                ws_cur[:n_w].copy_(torch.where(nonfin.unsqueeze(-1), torch.zeros_like(ws_n), ws_n))
                pa_cur[:n_w].copy_(a_nm)
                f_cur.copy_(f_next)
                fr_n = torch.cat((prop_n, anc6_n), dim=-1) if self.obs_ori_hist else prop_n
                if self.obs_hist > 1:
                    hist_cur[:n_w, :-1, :].copy_(hist_cur[:n_w, 1:, :].clone())
                    hist_cur[:n_w, -1, :].copy_(fr_n)
                else:
                    hist_cur[:n_w, 0, :].copy_(fr_n)
                aobs_buf[:n_w, :h_off].copy_(hist_cur[:n_w].reshape(n_w, h_off))
                if not self.obs_ori_hist:
                    aobs_buf[:n_w, h_off : h_off + 6].copy_(anc6_n)
                aobs_buf[:n_w, self.aobs_dim - gl_n.shape[1] :].copy_(gl_n)
                if self.use_pi_body:
                    launch_pi_body_fwd(
                        self.sim,
                        aobs_buf[:n_w],
                        f_cur,
                        lib.last_i32,
                        prop_off=self.prop_off,
                        pi_off=self.pi_off,
                        bones_ref=lib.ref,
                        bones_is_fp16=bool(lib.is_fp16),
                        skip_mask_u8=done[:n_w].view(torch.uint8),
                    )

                # Subsampled frame-0 carried states into OracleStatePool (with freshly updated post-step obs_hist!)
                if oracle_pool is not None and oracle_carry_prob > 0.0:
                    cap_sel = cap_bin & (torch.rand((n_w,), device=dev) < oracle_carry_prob)
                    c_idx = cap_sel.nonzero(as_tuple=False).flatten()
                    if c_idx.numel() > 0:
                        oracle_pool.push_states(
                            q_cur[c_idx],
                            v_cur[c_idx],
                            f_cur[c_idx],
                            pa_cur[c_idx],
                            hist_cur[c_idx] if use_oracle_hist else None,
                            is_hard=False,
                            clip_id=seg_clip[slot_seg[c_idx]].to(torch.int32),
                        )
                        oracle_carry_pushed += int(c_idx.numel())

                steps += 1
                if (steps % self.refill_every) != 0:
                    continue

                fin = (done & active).nonzero(as_tuple=False).flatten()
                if fin.numel() > 0:
                    c_fin = seg_clip[slot_seg[fin]]
                    clip_risk.scatter_reduce_(0, c_fin, speak[fin], reduce="amax", include_self=True)
                    clip_danger.scatter_reduce_(0, c_fin, sdanger[fin], reduce="amax", include_self=True)
                    clip_body_peak.scatter_reduce_(0, c_fin, sbody[fin], reduce="amax", include_self=True)
                    top_m = speak[fin] >= clip_risk[c_fin]
                    if bool(top_m.any()):
                        peak_frame.index_put_((c_fin[top_m],), spf[fin][top_m])
                    ff_ok = sff[fin] >= 0
                    if bool(ff_ok.any()):
                        ff_min_tmp.scatter_reduce_(0, c_fin[ff_ok], sff[fin][ff_ok], reduce="amin", include_self=True)
                    if self.track_ori_bad:
                        ori_pos = sori[fin] > 0
                        if bool(ori_pos.any()):
                            clip_ori_bad.index_add_(0, c_fin[ori_pos], sori[fin][ori_pos])

                    take = min(int(fin.numel()), total_segs - nxt)
                    if take > 0:
                        ids = fin[:take]
                        sg = order[nxt : nxt + take]
                        nxt += take
                        f0_r, q0_r, v0_r, pa0_r, h0_r, ao0_r = _init_slots(sg)
                        f_cur[ids] = f0_r
                        q_cur[ids] = q0_r
                        v_cur[ids] = v0_r
                        ws_cur[ids] = 0.0
                        pa_cur[ids] = pa0_r
                        hist_cur[ids] = h0_r
                        aobs_buf[ids] = ao0_r
                        end_cur[ids] = seg_end[sg]
                        slot_seg[ids] = sg
                        speak[ids] = 0.0
                        sdanger[ids] = 0.0
                        sbody[ids] = 0.0
                        spf[ids] = f0_r.long()
                        sff[ids] = -1
                        sori[ids] = 0
                        done[ids] = False
                        if oracle_pool is not None:
                            assert ck_q is not None and ck_v is not None and ck_pa is not None
                            assert ck_f is not None and ck_clip is not None and ck_valid is not None
                            ck_valid[ids] = False
                            ck_q[ids, 0] = q0_r
                            ck_v[ids, 0] = v0_r
                            ck_pa[ids, 0] = pa0_r
                            ck_f[ids, 0] = f0_r
                            ck_clip[ids, 0] = seg_clip[sg].to(torch.int32)
                            ck_valid[ids, 0] = True
                            if ck_hist is not None:
                                ck_hist[ids, 0] = h0_r.clamp(-65000.0, 65000.0).to(torch.float16)
                    if take < int(fin.numel()):
                        active[fin[take:]] = False

                if nxt >= total_segs:
                    alive = active.nonzero(as_tuple=False).flatten()
                    n_al = int(alive.numel())
                    if n_al == 0:
                        break
                    if n_al <= max(n_w // 2, 1):
                        f_cur = f_cur[alive]
                        q_cur = q_cur[alive]
                        v_cur = v_cur[alive]
                        ws_cur = ws_cur[alive]
                        pa_cur = pa_cur[alive]
                        hist_cur = hist_cur[alive]
                        aobs_buf = aobs_buf[alive]
                        end_cur = end_cur[alive]
                        slot_seg = slot_seg[alive]
                        speak = speak[alive]
                        sdanger = sdanger[alive]
                        sbody = sbody[alive]
                        spf = spf[alive]
                        sff = sff[alive]
                        sori = sori[alive]
                        done = done[alive]
                        active = active[alive]
                        if oracle_pool is not None:
                            assert ck_q is not None and ck_v is not None and ck_pa is not None
                            assert ck_f is not None and ck_clip is not None and ck_valid is not None
                            ck_q = ck_q[alive]
                            ck_v = ck_v[alive]
                            ck_pa = ck_pa[alive]
                            ck_f = ck_f[alive]
                            ck_clip = ck_clip[alive]
                            ck_valid = ck_valid[alive]
                            if ck_hist is not None:
                                ck_hist = ck_hist[alive]
        finally:
            if was_training:
                actor_mod.train()

        # Persist updated running exam state for subsequent incremental sweeps
        ff_swept = torch.where(
            ff_min_tmp[todo_clips] < _INF_FRAME,
            ff_min_tmp[todo_clips],
            torch.full((n_swept,), -1, dtype=torch.int32, device=dev),
        )
        self.fail_frame[todo_clips] = ff_swept
        self.clip_danger_ratio.copy_(clip_danger)
        self.clip_seen[todo_clips] = True
        self._pers_clip_risk.copy_(clip_risk)
        self._pers_clip_body_peak.copy_(clip_body_peak)
        self._pers_peak_frame.copy_(peak_frame)
        self._pers_bin_peak.copy_(bin_peak)
        self._pers_clip_ori_bad.copy_(clip_ori_bad)
        cumulative_unique_coverage = int(self.clip_seen.sum().item())
        self.exam_round += 1

        torch.cuda.synchronize(dev)
        exam_s = time.perf_counter() - t0
        return {
            "bin_peak": bin_peak,
            "clip_risk": clip_risk,
            "clip_body_peak": clip_body_peak,
            "peak_frame": peak_frame,
            "clip_danger_ratio": self.clip_danger_ratio.clone(),
            "fail_frame": self.fail_frame.clone(),
            "clip_ori_bad_steps": clip_ori_bad.clone(),
            "swept_this_round": swept_this_round,
            "unique_swept_this_round": unique_swept_this_round,
            "cumulative_unique_coverage": cumulative_unique_coverage,
            "reexam_include_mirror": bool(self.reexam_include_mirror),
            "exam_round": cur_round,
            "n_swept_clips": n_swept,
            "incremental": is_inc_sweep,
            "exam_s": exam_s,
            "steps": steps,
            "oracle_hard_pushed": oracle_hard_pushed,
            "oracle_carry_pushed": oracle_carry_pushed,
        }
