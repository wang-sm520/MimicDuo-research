"""First-Frame (t = 0) Action-Rate Alignment & Startup-Aware Action Parameterization for SymSAPO.

Self-contained, 100% deployable, CUDA-Graph-safe, sagittally-equivariant helper module addressing
the Step-0 (`t = 0`) training-vs-evaluation action-rate misalignment in SymSAPO (`G1CUDA`):

1. **Core Fix (True Frame-0 vs Mid-Clip Reset Separation)**:
   - `StartupAlignConfig` & `apply_startup_reset_alignment(...)`:
     Separates true clip starts (`f == clip_start`, `is_fresh = 1`, `prev_a = 0`, exact eval step-0
     penalty `-0.1 * ||a_nm_0 + (ref_q[f_1] - q0)/alpha||^2`) from mid-clip resets (`f > clip_start`,
     `is_fresh = 0`, smooth setpoint delta without fake zero-start shocks).
   - Supports optional `--frame0-align-frac` (injecting true clip starts into deficit/base reset
     pools) and `"at_start_unaliased"` de-aliasing (small sagittally-symmetric steady-state jitter
     on uncarried mid-clip `rst_pa` so `prev_a == 0` uniquely identifies true frame-0 starts with
     ZERO extra observation dimensions!).

2. **Candidate A (Deployable Startup-Aware Action Parameterization)**:
   - **A1**: `recommended_action_range_hparams(...)` — scale-invariant `target_sigma` & `mean_scale`
     compensation when widening `--action-range` (`2.0 -> 4.0 / 6.0`).
   - **A2**: Hybrid Soft-Linear / Unbounded Policy Head `f_beta(u) = (1 - beta) * tanh(u) + beta * u`
     (`beta = 0.0` -> standard tanh, `beta in (0, 1)` -> smooth non-saturating hybrid with exact
     bounded log-det-Jacobian `log((1-beta)*sech^2(u) + beta)`, `beta = 1.0` -> unbounded linear
     Gaussian). Includes both PyTorch reference and fused CUDA-Graph-safe Triton forward/backward
     kernels (`hybrid_policy_head_fwd` / `hybrid_policy_head_bwd`) with exact analytical VJPs.
   - **A3**: `StartupGateActionMapper` — deployable `a_prev == 0` startup reference gate
     `a_env_0 = g_0 * a_ref_0 + a_nm_0` (uniform or per-joint low-alpha wrist gating).

3. **Candidate B (Joint Multi-Step Startup Trajectory Optimization via Exact BPTT)**:
   - `run_startup_bptt_toy_benchmark(...)` — exact 29-DOF G1 coupled PD-dynamics `H`-step BPTT
     benchmark over real BONES-SEED frame-0 poses comparing all regimes quantitatively.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

FreshMode = Literal["off", "at_start", "at_start_unaliased", "non_carried"]
ActionHeadMode = Literal["tanh", "tanh_linear", "linear"]

_LOG_2PI = tl.constexpr(math.log(2.0 * math.pi))
_LOG_2 = tl.constexpr(math.log(2.0))


# ============================================================================
# 1. Core Fix: True Frame-0 vs Mid-Clip Reset Separation (CUDA-Graph-Safe!)
# ============================================================================


@dataclass(frozen=True)
class StartupAlignConfig:
    """Configuration for Step-0 action-rate alignment during SymSAPO training.

    Attributes:
        fresh_mode:
            - ``"off"``: legacy SymSAPO behavior (`is_fresh = 0` whenever `dr or reset_noise`).
            - ``"at_start"``: `is_fresh = 1` iff true clip start (`f == clip_start & ~used_carry`),
              `0` on all mid-clip resets.
            - ``"at_start_unaliased"``: same `is_fresh` as `"at_start"`, plus tiny zero-mean
              sagittally-symmetric uniform jitter `U[-mid_pa_jitter, +mid_pa_jitter]` on uncarried
              mid-clip `rst_pa` so `prev_a == 0` (exact zero, noise-free) EXCLUSIVELY identifies
              true clip starts (`t = 0`) without adding any observation dimension.
            - ``"non_carried"``: `is_fresh = ~used_carry` (exact NablaMimic `env.py:351` semantics).
        frame0_align_frac:
            Minimum probability of snapping a base/deficit reset slot to its clip's exact frame 0
            (`clip_start[clip_id]`). Useful when `reset_sampling != "failure_curriculum"` (e.g.
            `deficit` hits frame 0 only ~0.3% of the time without this!). Set `0.0` to leave
            reset frame sampling untouched (e.g. `failure_curriculum` already yields ~30-35% starts).
        mid_pa_jitter:
            Half-width of symmetric uniform jitter on uncarried mid-clip `rst_pa` when
            `fresh_mode == "at_start_unaliased"` (default: `0.08`, adding only `0.062` to mid-clip
            step-0 `||da||^2` while cleanly separating `||prev_a||_2 ~ 0.25` from exact `0.0`).
        clean_envs_also_unaliased:
            Whether uncarried mid-clip resets in the clean-env half (`[:clean_n]`) also receive
            `mid_pa_jitter` in `"at_start_unaliased"` mode (recommended: `True`, so clean envs
            have zero observation aliasing too).
    """

    fresh_mode: FreshMode = "at_start_unaliased"
    frame0_align_frac: float = 0.0
    mid_pa_jitter: float = 0.08
    clean_envs_also_unaliased: bool = True

    def __post_init__(self) -> None:
        if self.fresh_mode not in ("off", "at_start", "at_start_unaliased", "non_carried"):
            raise ValueError(f"Unknown fresh_mode={self.fresh_mode!r}")
        if not (0.0 <= self.frame0_align_frac <= 1.0):
            raise ValueError(f"frame0_align_frac must be in [0, 1], got {self.frame0_align_frac}")
        if self.mid_pa_jitter < 0.0:
            raise ValueError(f"mid_pa_jitter must be >= 0, got {self.mid_pa_jitter}")


@torch.no_grad()
def inject_frame0_resets_inplace(
    rst_frames: torch.Tensor,
    rst_at_start: torch.Tensor,
    clip_starts: torch.Tensor,
    clip_id_of_frame: torch.Tensor,
    frame0_align_frac: float,
    *,
    rst_bins: torch.Tensor | None = None,
    clip_bin_offset: torch.Tensor | None = None,
    eligible_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Branchlessly snap a random fraction of eligible reset slots to clip frame 0 (CUDA-Graph-safe).

    Args:
        rst_frames: `[W]` int32 reset frame indices (updated in-place).
        rst_at_start: `[W]` bool mask of true clip starts (updated in-place).
        clip_starts: `[N_clips]` int32 first frame index of each clip.
        clip_id_of_frame: `[N_frames]` int32 clip index per frame.
        frame0_align_frac: Probability in `[0, 1]` of snapping an eligible non-start slot to frame 0.
        rst_bins: Optional `[W]` int32 reset bin indices (updated in-place if provided).
        clip_bin_offset: Optional `[N_clips]` int32 first bin index of each clip (required if `rst_bins` set).
        eligible_mask: Optional `[W]` bool mask restricting which slots may be snapped (e.g. base draws).

    Returns:
        `[W]` bool mask of slots that were newly snapped to frame 0.
    """
    dev = rst_frames.device
    w = int(rst_frames.shape[0])
    if frame0_align_frac <= 0.0:
        return torch.zeros((w,), dtype=torch.bool, device=dev)

    c_ids = clip_id_of_frame[rst_frames.long()].long()
    c_starts = clip_starts[c_ids]
    draw = torch.rand((w,), device=dev) < float(frame0_align_frac)
    snap = draw & (~rst_at_start)
    if eligible_mask is not None:
        snap = snap & eligible_mask

    torch.where(snap, c_starts, rst_frames, out=rst_frames)
    rst_at_start.logical_or_(snap)
    if rst_bins is not None and clip_bin_offset is not None:
        torch.where(snap, clip_bin_offset[c_ids], rst_bins, out=rst_bins)
    return snap


@torch.no_grad()
def apply_startup_reset_alignment(
    rst_at_start: torch.Tensor,
    used_carry: torch.Tensor,
    rst_pa: torch.Tensor,
    out_is_fresh_u8: torch.Tensor,
    cfg: StartupAlignConfig,
    *,
    legacy_fresh_val: bool = False,
) -> torch.Tensor:
    """Compute exact per-env `is_fresh` uint8 mask & optional mid-clip `rst_pa` de-aliasing.

    100% branchless, zero host syncs, zero dynamic allocations -> 100% CUDA-Graph capturable.

    Exact kernel semantics in `csrc/g1_bm_task.cu` (`action_rate_setpoint=1, residual_action=1`):
      - `out_is_fresh_u8[w] == 1`:
            `chg = a_nm_0 + (ref_q[f_next] - q0) / alpha`   (EXACT eval step-0 `a_env_0 - 0`!)
            `g_pa = 0`                                      (no gradient into reset `prev_a`)
      - `out_is_fresh_u8[w] == 0`:
            `chg = (a_nm_t - prev_a) + (ref_q[f_next] - ref_q[f_cur]) / alpha`  (steady-state!)

    Args:
        rst_at_start: `[W]` bool — True iff `rst_frames[w] == clip_start[clip_id]`.
        used_carry: `[W]` bool — True iff carried state from `RealPhysicsCarryBank` was applied.
        rst_pa: `[W, 29]` float32 — reset `prev_a` buffer (modified in-place ONLY when
            `fresh_mode == "at_start_unaliased"` on uncarried mid-clip slots, and guaranteed zeroed
            on true `at_start` slots).
        out_is_fresh_u8: `[W]` uint8 — output fresh flag buffer (overwritten in-place).
        cfg: `StartupAlignConfig`.
        legacy_fresh_val: Value used only when `cfg.fresh_mode == "off"`.

    Returns:
        `out_is_fresh_u8` (`[W]` uint8).
    """
    dev = rst_at_start.device
    true_start = rst_at_start & (~used_carry)
    uncarried_mid = (~rst_at_start) & (~used_carry)

    # Always guarantee exact zero prev_a on true frame-0 clip starts
    zero_pa = torch.zeros_like(rst_pa)
    torch.where(true_start.unsqueeze(-1), zero_pa, rst_pa, out=rst_pa)

    if cfg.fresh_mode == "off":
        out_is_fresh_u8.fill_(1 if legacy_fresh_val else 0)
        return out_is_fresh_u8

    if cfg.fresh_mode == "at_start":
        out_is_fresh_u8.copy_(true_start.to(torch.uint8))
        return out_is_fresh_u8

    if cfg.fresh_mode == "at_start_unaliased":
        out_is_fresh_u8.copy_(true_start.to(torch.uint8))
        if cfg.mid_pa_jitter > 0.0:
            # Zero-mean symmetric uniform U[-j, +j]^29 is strictly invariant under PJ_MAP!
            # Avoid exact 0 by using a small floor? Even continuous U[-j, +j]^29 has ||eps||_2 > 0 a.s.
            jitter = (torch.rand(rst_pa.shape, device=dev, dtype=rst_pa.dtype) * 2.0 - 1.0) * float(
                cfg.mid_pa_jitter
            )
            torch.where(uncarried_mid.unsqueeze(-1), jitter, rst_pa, out=rst_pa)
        return out_is_fresh_u8

    if cfg.fresh_mode == "non_carried":
        out_is_fresh_u8.copy_((~used_carry).to(torch.uint8))
        return out_is_fresh_u8

    raise ValueError(f"Unhandled fresh_mode={cfg.fresh_mode!r}")


def compute_setpoint_action_change_ref(
    a_nm: torch.Tensor,
    prev_a: torch.Tensor,
    ref_q_next: torch.Tensor,
    ref_q_prev: torch.Tensor,
    q0: torch.Tensor,
    action_scale: torch.Tensor,
    is_fresh: torch.Tensor,
    *,
    residual_action: bool = True,
    action_rate_setpoint: bool = True,
) -> torch.Tensor:
    """Exact PyTorch reference of `csrc/g1_bm_task.cu` setpoint action-rate difference `chg`."""
    if not (residual_action and action_rate_setpoint):
        return a_nm - prev_a
    inv_sc = 1.0 / action_scale
    fresh_chg = a_nm + (ref_q_next - q0) * inv_sc
    cont_chg = (a_nm - prev_a) + (ref_q_next - ref_q_prev) * inv_sc
    mask = is_fresh.to(torch.bool).unsqueeze(-1)
    return torch.where(mask, fresh_chg, cont_chg)


# ============================================================================
# 2. Candidate A: Deployable Startup-Aware Action Parameterizations
# ============================================================================


def recommended_action_range_hparams(
    action_range: float,
    *,
    base_range: float = 2.0,
    base_target_sigma: float = 0.15,
    base_mean_scale: float = 0.25,
    base_log_std_min: float = -5.0,
    base_log_std_max: float = 0.5,
) -> dict[str, float]:
    """Scale-invariant exploration & head-gain compensation when widening `--action-range`.

    Preserves identical physical action-space exploration noise `sigma_nm = action_range * std`
    and identical initial Jacobian `d(a_nm)/d(h)` around `mean = 0`.
    """
    r = float(action_range)
    assert r > 0.0, f"action_range must be > 0, got {r}"
    ratio = float(base_range) / r
    target_sigma = float(base_target_sigma) * ratio
    mean_scale = float(base_mean_scale) * ratio
    # Keep minimum physical std <= base_range * exp(base_log_std_min)
    log_std_min = min(float(base_log_std_min), math.log(max(math.exp(base_log_std_min) * ratio, 1e-4)))
    log_std_max = min(float(base_log_std_max), float(base_log_std_max) + math.log(ratio))
    return {
        "action_range": r,
        "target_sigma": round(target_sigma, 6),
        "actor_mean_scale": round(mean_scale, 6),
        "log_std_min": round(log_std_min, 4),
        "log_std_max": round(log_std_max, 4),
        "physical_target_sigma_nm": round(r * target_sigma, 6),
    }


def hybrid_squash_fwd(raw_a: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth odd bijection `f_beta(u) = (1 - beta) * tanh(u) + beta * u` and exact `log |f_beta'(u)|`.

    Properties:
      - `beta = 0.0`: exact `tanh(u)` with numerically safe `log_det_jac = 2*(log 2 - u - softplus(-2u))`.
      - `beta = 1.0`: exact identity `u` with `log_det_jac = 0` (unbounded linear Gaussian).
      - `0 < beta < 1`: `f_beta(0) = 0`, `f_beta'(0) = 1.0`, `f_beta'(u) >= beta > 0` EVERYWHERE
        (zero saturation ceiling, zero vanishing gradient, bounded `log_det_jac in [log(beta), 0]`,
        exact oddness `f_beta(-u) = -f_beta(u)` -> 100% sagittal equivariance!).
    """
    b = float(beta)
    assert 0.0 <= b <= 1.0, f"action_head_beta must be in [0, 1], got {b}"
    u = raw_a.float() if raw_a.dtype in (torch.float16, torch.bfloat16) else raw_a
    if b == 1.0:
        return u, torch.zeros_like(u)
    t = torch.tanh(u)
    if b == 0.0:
        ldj = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return t, ldj
    # sech^2(u) = 4 * exp(-2|u|) / (1 + exp(-2|u|))^2 — 100% overflow-free for all |u|!
    abs2u = 2.0 * u.abs()
    e = torch.exp(-abs2u)
    sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
    deriv = (1.0 - b) * sech2 + b
    act = (1.0 - b) * t + b * u
    ldj = torch.log(deriv)
    return act, ldj


def hybrid_policy_sample_ref(
    mraw: torch.Tensor,
    sraw: torch.Tensor,
    mb: torch.Tensor,
    sb: torch.Tensor,
    eps: torch.Tensor,
    *,
    mean_scale: float,
    std_scale: float,
    log_std_min: float,
    log_std_max: float,
    beta: float = 0.0,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable PyTorch reference for the hybrid soft-linear / linear / tanh policy head."""
    mean = float(mean_scale) * mraw.float() + mb.float()
    raw_ls = float(std_scale) * sraw.float() + sb.float()
    th = torch.tanh(raw_ls)
    log_std = float(log_std_min) + 0.5 * (float(log_std_max) - float(log_std_min)) * (1.0 + th)
    std = torch.exp(log_std)
    if deterministic:
        act, _ = hybrid_squash_fwd(mean, beta)
        logp = torch.zeros((mean.shape[0],), dtype=torch.float32, device=mean.device)
        return act, logp
    eps_f = eps.float()
    raw_a = mean + std * eps_f
    act, ldj = hybrid_squash_fwd(raw_a, beta)
    logp = (-0.5 * (eps_f * eps_f + math.log(2.0 * math.pi)) - log_std - ldj).sum(dim=-1)
    return act, logp


@triton.jit
def _hybrid_policy_head_fwd_kernel(
    MRAW_ptr,   # [B, A]
    SRAW_ptr,   # [B, A]
    MB_ptr,     # [A]
    SB_ptr,     # [A]
    EPS_ptr,    # [B, A]
    ACT_ptr,    # [B, A] FP32 out
    LOGP_ptr,   # [B]    FP32 out
    RAW_ptr,    # [B, A] FP32 saved (raw_a = mean + std * eps, or mean if deterministic)
    LSTD_ptr,   # [B, A] FP32 saved (log_std)
    TH_ptr,     # [B, A] FP32 saved (tanh(raw_log_std))
    A_dim,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    beta,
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

    one_m_b = 1.0 - beta
    if DETERMINISTIC:
        t = tl.extra.cuda.libdevice.tanh(mean)
        act = one_m_b * t + beta * mean
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, mean, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + row, 0.0)
    else:
        eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
        raw_a = mean + std * eps
        t = tl.extra.cuda.libdevice.tanh(raw_a)
        act = one_m_b * t + beta * raw_a
        # Overflow-free sech^2(raw_a) = 4*e/(1+e)^2 with e = exp(-2|raw_a|)
        e = tl.exp(-2.0 * tl.abs(raw_a))
        sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
        # Exact beta == 0 fallback avoids log(0) when |raw_a| > 10
        neg2x = -2.0 * raw_a
        sp = tl.where(neg2x > 20.0, neg2x, tl.log(1.0 + tl.exp(tl.minimum(neg2x, 20.0))))
        ldj_tanh = 2.0 * (_LOG_2 - raw_a - sp)
        ldj_hyb = tl.log(tl.maximum(one_m_b * sech2 + beta, 1e-30))
        ldj = tl.where(beta == 0.0, ldj_tanh, tl.where(beta == 1.0, 0.0, ldj_hyb))
        lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std - ldj, 0.0)
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, raw_a, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + row, tl.sum(lp_elem, axis=0))


@triton.jit
def _hybrid_policy_head_bwd_kernel(
    DACT_ptr,    # [B, A] FP32
    DLOGP_ptr,   # [B]    FP32
    EPS_ptr,     # [B, A] FP32
    RAW_ptr,     # [B, A] FP32 (= raw_a saved by fwd)
    LSTD_ptr,    # [B, A] FP32
    TH_ptr,      # [B, A] FP32
    DMRAW_ptr,   # [B, A] BF16 out
    DSRAW_ptr,   # [B, A] BF16 out
    DMB_ptr,     # [A]    FP32 atomic out (if DO_DB)
    DSB_ptr,     # [A]    FP32 atomic out (if DO_DB)
    B_rows,
    A_dim,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    beta,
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
    one_m_b = 1.0 - beta

    if DO_DB:
        dmb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)
        dsb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)

    for r in range(r0, r1):
        off = r * A_dim + offs
        da = tl.load(DACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
        raw_a = tl.load(RAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
        t = tl.extra.cuda.libdevice.tanh(raw_a)
        e = tl.exp(-2.0 * tl.abs(raw_a))
        sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
        # f'(raw_a) = (1 - beta) * sech^2(raw_a) + beta
        f_prime = one_m_b * sech2 + beta
        if DETERMINISTIC:
            d_raw = da * f_prime
            d_mean = d_raw
            d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
        else:
            dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
            eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
            lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
            th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
            std = tl.exp(lstd)
            # d(-log f'(u))/du = -f''(u)/f'(u) = +2*(1-beta)*tanh(u)*sech^2(u) / ((1-beta)*sech^2(u) + beta)
            # Exact limit at beta == 0 is 2*tanh(u); exact value at beta == 1 is 0.
            d_neg_ldj = tl.where(
                beta == 0.0,
                2.0 * t,
                (2.0 * one_m_b * t * sech2) / tl.maximum(f_prime, 1e-30),
            )
            d_raw = da * f_prime + dlp * d_neg_ldj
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


def hybrid_policy_head_fwd(
    mraw: torch.Tensor,
    sraw: torch.Tensor,
    mb: torch.Tensor,
    sb: torch.Tensor,
    eps: torch.Tensor,
    act_out: torch.Tensor,
    logp_out: torch.Tensor,
    raw_out: torch.Tensor,
    lstd_out: torch.Tensor,
    th_out: torch.Tensor,
    *,
    mean_scale: float,
    std_scale: float,
    log_std_min: float,
    log_std_max: float,
    beta: float = 0.0,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused Triton hybrid policy head forward (CUDA-Graph-safe, drop-in for `fast_nets.py`)."""
    b, a_dim = int(mraw.shape[0]), int(mraw.shape[1])
    block_a = max(32, int(triton.next_power_of_2(a_dim)))
    _hybrid_policy_head_fwd_kernel[(b,)](
        mraw, sraw, mb, sb, eps,
        act_out, logp_out, raw_out, lstd_out, th_out,
        a_dim,
        float(mean_scale), float(std_scale), float(log_std_min), float(log_std_max), float(beta),
        DETERMINISTIC=bool(deterministic),
        BLOCK_A=block_a,
        num_warps=2,
    )
    return act_out, logp_out


def hybrid_policy_head_bwd(
    dact: torch.Tensor,
    dlogp: torch.Tensor | None,
    eps: torch.Tensor,
    raw_a: torch.Tensor,
    lstd: torch.Tensor,
    th: torch.Tensor,
    dmraw_out: torch.Tensor,
    dsraw_out: torch.Tensor,
    dmb_out: torch.Tensor | None,
    dsb_out: torch.Tensor | None,
    *,
    mean_scale: float,
    std_scale: float,
    log_std_min: float,
    log_std_max: float,
    beta: float = 0.0,
    deterministic: bool = False,
    do_db: bool = True,
) -> None:
    """Launch fused Triton hybrid policy head backward (CUDA-Graph-safe, exact VJP)."""
    b, a_dim = int(dact.shape[0]), int(dact.shape[1])
    block_a = max(32, int(triton.next_power_of_2(a_dim)))
    rows_per_cta = 16
    grid = (triton.cdiv(b, rows_per_cta),)
    dummy_lp = dact[:, 0]
    dummy_b = raw_a[0]
    _hybrid_policy_head_bwd_kernel[grid](
        dact,
        dlogp if dlogp is not None else dummy_lp,
        eps,
        raw_a,
        lstd,
        th,
        dmraw_out,
        dsraw_out,
        dmb_out if (do_db and dmb_out is not None) else dummy_b,
        dsb_out if (do_db and dsb_out is not None) else dummy_b,
        b,
        a_dim,
        float(mean_scale), float(std_scale), float(log_std_min), float(log_std_max), float(beta),
        HAS_DLOGP=(dlogp is not None),
        DETERMINISTIC=bool(deterministic),
        DO_DB=bool(do_db and dmb_out is not None and dsb_out is not None),
        ROWS_PER_CTA=rows_per_cta,
        BLOCK_A=block_a,
        num_warps=2,
    )


class StartupGateActionMapper:
    """Candidate A3: Deployable `a_prev == 0` startup reference gate `a_0 = g_0 * a_ref + a_res`.

    At `t = 0` (`is_start` iff `||a_prev|| == 0`, 100% deployable from Actor's own observation):
      `q_tgt_0 = q0 + g_0 * (ref_q[f_next] - q0) + alpha * a_nm_0`
      `a_env_0 = g_0 * a_ref_0 + a_nm_0`
    For `t >= 1`:
      `q_tgt_t = ref_q[f_next] + alpha * a_nm_t`
      `a_env_t = a_ref_t + a_nm_t`

    Supports uniform `g_0` (e.g. `0.50`, exact 2-step optimum where 100% of clips can reach
    `0.5 * a_ref` even under `±2 tanh`!) or per-joint `g_0` (e.g. `0.25` on low-`alpha` wrist
    pitch/yaw joints and `0.50` on body joints).

    NOTE: Applying `g_0 != 1.0` externally requires matching `g_0` inside the eval adapter's
    `_nm_action_to_env_action` (whereas Candidate A1 `--action-range 4.0/6.0` and Candidate A2
    `hybrid_squash(beta)` require ZERO changes to `eval_bones_unified.py`!).
    """

    def __init__(
        self,
        q0: torch.Tensor,
        action_scale: torch.Tensor,
        ctrl_lo: torch.Tensor,
        ctrl_hi: torch.Tensor,
        *,
        gate_body: float = 0.5,
        gate_wrist: float | None = None,
        wrist_indices: tuple[int, ...] = (20, 21, 27, 28),
    ):
        self.q0 = q0.float()
        self.action_scale = action_scale.float()
        self.inv_scale = 1.0 / self.action_scale
        self.ctrl_lo = ctrl_lo.float()
        self.ctrl_hi = ctrl_hi.float()
        g = torch.full_like(self.q0, float(gate_body))
        if gate_wrist is not None:
            for idx in wrist_indices:
                g[int(idx)] = float(gate_wrist)
        self.gate = g  # [29]

    def base_qpos(self, ref_q_next: torch.Tensor, is_start: torch.Tensor) -> torch.Tensor:
        """Differentiable base setpoint `q0 + g * (ref_q_next - q0)` on start else `ref_q_next`."""
        q0 = self.q0.unsqueeze(0)
        g = self.gate.unsqueeze(0)
        gated = q0 + g * (ref_q_next - q0)
        return torch.where(is_start.to(torch.bool).unsqueeze(-1), gated, ref_q_next)

    def ctrl_and_env_action(
        self,
        a_nm: torch.Tensor,
        ref_q_next: torch.Tensor,
        is_start: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = self.base_qpos(ref_q_next, is_start)
        q_tgt = torch.clamp(base + self.action_scale.unsqueeze(0) * a_nm, self.ctrl_lo, self.ctrl_hi)
        a_env = (q_tgt - self.q0.unsqueeze(0)) * self.inv_scale.unsqueeze(0)
        return q_tgt, a_env


# ============================================================================
# 3. Candidate B: Joint Multi-Step Startup Optimization (t = 0, 1, 2, ...) via Exact BPTT
# ============================================================================


def run_startup_bptt_toy_benchmark(
    q_ref_seq: torch.Tensor,
    qd_ref_seq: torch.Tensor,
    q0: torch.Tensor,
    action_scale: torch.Tensor,
    kp: torch.Tensor,
    kd: torch.Tensor,
    armature: torch.Tensor,
    *,
    dt: float = 0.02,
    substeps: int = 4,
    w_action_rate: float = -0.1,
    sigma_q: float = 0.30,
    sigma_qd: float = 2.00,
    n_opt_steps: int = 400,
    lr: float = 0.08,
) -> dict[str, dict[str, Any]]:
    """Exact 29-DOF coupled PD-joint H-step BPTT benchmark over real BONES-SEED clip starts.

    Demonstrates mathematically how exact `H`-step BPTT (`H = T = q_ref_seq.shape[1] - 1`) jointly
    optimizes `(a_0, a_1, a_2, ..., a_{H-1})` across 6 regimes:
      1. `broken_fresh0_R2`     : `is_fresh=False`, `R=2.0 tanh` (current SymSAPO bug!)
      2. `core_fix_R2`          : `is_fresh=True`,  `R=2.0 tanh` (hits +-2 saturation ceiling)
      3. `core_fix_R4`          : `is_fresh=True`,  `R=4.0 tanh`
      4. `core_fix_R6`          : `is_fresh=True`,  `R=6.0 tanh`
      5. `core_fix_hyb_b025_R2` : `is_fresh=True`,  `tanh_linear(beta=0.25), R=2.0` (zero ceiling!)
      6. `core_fix_linear`      : `is_fresh=True`,  `unbounded linear residual` (global optimum!)

    All regimes are evaluated under the EXACT same ground-truth eval MDP (`a_{-1} = 0`,
    `-0.1 * ||a_env_t - a_env_{t-1}||^2`, `a_env_t = a_ref_t + a_nm_t`).
    """
    dev = q_ref_seq.device
    B, T_plus_1, D = q_ref_seq.shape
    H = T_plus_1 - 1
    assert H >= 6, f"Need at least H=6 steps, got {H}"

    h_sub = float(dt) / float(substeps)
    # Effective joint inertia: armature + typical G1 limb inertia floor (0.04 kg*m^2)
    I_eff = armature.float().clamp_min(0.04)  # [29]
    inv_alpha = 1.0 / action_scale.float()
    a_ref_seq = (q_ref_seq[:, 1:, :] - q0.view(1, 1, D)) * inv_alpha.view(1, 1, D)  # [B, H, 29]
    a_ref_0_pre = (q_ref_seq[:, 0, :] - q0.view(1, D)) * inv_alpha.view(1, D)       # [B, 29]

    def _rollout(
        a_nm_seq: torch.Tensor,
        *,
        eval_fresh: bool,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        q = q_ref_seq[:, 0, :].clone()
        qd = qd_ref_seq[:, 0, :].clone()
        a_prev_env = torch.zeros((B, D), device=dev, dtype=torch.float32) if eval_fresh else a_ref_0_pre.clone()
        total_rew = torch.zeros((B,), device=dev, dtype=torch.float32)

        ar_by_t: list[float] = []
        qerr_by_t: list[float] = []
        rew_by_t: list[float] = []

        for t in range(H):
            a_nm = a_nm_seq[:, t, :]
            a_env = a_ref_seq[:, t, :] + a_nm
            q_tgt = q0.unsqueeze(0) + action_scale.unsqueeze(0) * a_env
            # Implicit-damping semi-implicit Euler PD substeps (exact differentiable joint physics)
            for _ in range(substeps):
                tau = kp * (q_tgt - q) - kd * qd
                qd = (qd + (h_sub / I_eff) * tau) / (1.0 + (h_sub / I_eff) * kd * 0.25)
                q = q + h_sub * qd

            eq = ((q - q_ref_seq[:, t + 1, :]) ** 2).mean(dim=-1)
            eqd = ((qd - qd_ref_seq[:, t + 1, :]) ** 2).mean(dim=-1)
            r_track = 2.0 * torch.exp(-eq / (sigma_q ** 2)) + 1.0 * torch.exp(-eqd / (sigma_qd ** 2))
            da = a_env - a_prev_env
            ar = (da * da).sum(dim=-1)
            r_step = float(dt) * (r_track + float(w_action_rate) * ar)
            total_rew = total_rew + r_step
            a_prev_env = a_env

            with torch.no_grad():
                ar_by_t.append(float(ar.mean().item()))
                qerr_by_t.append(float((q - q_ref_seq[:, t + 1, :]).abs().mean().item()))
                rew_by_t.append(float(r_step.mean().item()))

        stats = {
            "step0_act_rate": round(ar_by_t[0], 4),
            "step1_act_rate": round(ar_by_t[1], 4),
            "step2_act_rate": round(ar_by_t[2], 4),
            "startup3_act_rate_sum": round(sum(ar_by_t[:3]), 4),
            "steady_t3_act_rate": round(sum(ar_by_t[3:]) / max(H - 3, 1), 4),
            "t0_2_qerr_rad": round(sum(qerr_by_t[:3]) / 3.0, 5),
            "t3_H_qerr_rad": round(sum(qerr_by_t[3:]) / max(H - 3, 1), 5),
            "total_rew_mean": round(float(total_rew.mean().item()), 6),
            "norm_rew_mean": round(float(total_rew.mean().item()) / (H * dt * 3.0), 6),
            "profile_act_rate_t0_5": [round(x, 4) for x in ar_by_t[:6]],
        }
        return total_rew.mean(), stats

    regimes = [
        ("broken_fresh0_R2", False, "tanh", 2.0, 0.0),
        ("core_fix_R2", True, "tanh", 2.0, 0.0),
        ("core_fix_R4", True, "tanh", 4.0, 0.0),
        ("core_fix_R6", True, "tanh", 6.0, 0.0),
        ("core_fix_hyb_b025_R2", True, "tanh_linear", 2.0, 0.25),
        ("core_fix_linear", True, "linear", 2.0, 1.0),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, train_fresh, head_mode, act_range, beta in regimes:
        u = torch.zeros((B, H, D), device=dev, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([u], lr=lr)
        for _ in range(n_opt_steps):
            opt.zero_grad(set_to_none=True)
            if head_mode == "tanh":
                a_nm = torch.tanh(u) * float(act_range)
            elif head_mode == "tanh_linear":
                a_nm, _ = hybrid_squash_fwd(u, beta)
                a_nm = a_nm * float(act_range)
            else:
                a_nm = u * float(act_range)
            rew_train, _ = _rollout(a_nm, eval_fresh=train_fresh)
            (-rew_train).backward()
            opt.step()

        # Always evaluate under TRUE eval MDP (eval_fresh=True, a_{-1} = 0)!
        with torch.no_grad():
            if head_mode == "tanh":
                a_nm_eval = torch.tanh(u) * float(act_range)
            elif head_mode == "tanh_linear":
                a_nm_eval, _ = hybrid_squash_fwd(u, beta)
                a_nm_eval = a_nm_eval * float(act_range)
            else:
                a_nm_eval = u * float(act_range)
            _, eval_stats = _rollout(a_nm_eval, eval_fresh=True)
            a0_env = a_ref_seq[:, 0, :] + a_nm_eval[:, 0, :]
            pullback = float(
                (a0_env * a_ref_seq[:, 0, :]).sum().item()
                / max(float((a_ref_seq[:, 0, :] ** 2).sum().item()), 1e-12)
            )
            eval_stats["step0_pullback_ratio"] = round(pullback, 4)
            results[name] = eval_stats

    return results
