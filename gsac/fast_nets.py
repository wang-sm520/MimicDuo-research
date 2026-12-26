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
    c51_jvp_bwd,
    c51_td_loss_and_dlogits,
    c51_val_and_dlogits,
    hlg_target_val_loss_and_dlogits,
    hlg_td_loss_and_dlogits,
    unit_ln_bwd,
    unit_ln_fwd,
    unit_ln_jvp_bwd,
    unit_ln_jvp_fwd,
    unit_rms_bwd,
    unit_rms_fwd,
    unit_rms_jvp_bwd,
    unit_rms_jvp_fwd,
)
from .layers import EnsembleCategoricalValue, RowRenormalizer, fused_explore_step
from .networks import FlashSACActor, FlashSACDoubleCritic
from .sym import FlatSymProjector, SymMap, build_actor_sym_specs, build_critic_sym_specs

_LOG_2PI = tl.constexpr(math.log(2.0 * math.pi))
_LOG_2 = tl.constexpr(math.log(2.0))


# ============================================================================
# Fused Triton NormalTanhPolicy Head (Fwd & Bwd) + Scaled Sobolev Huber Cotangent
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
# FastActor (FlatGSACPack-backed, BF16 Tensor Core, Zero-Autograd, Graph-Safe)
# ============================================================================


class _ActorWorkspace:
    def __init__(self, batch: int, in_dim: int, h_dim: int, a_dim: int, n_blocks: int, dev: torch.device):
        self.batch = batch
        self.x_in = torch.empty((batch, in_dim), dtype=torch.bfloat16, device=dev)
        self.x_ln = torch.empty((batch, in_dim), dtype=torch.bfloat16, device=dev)
        self.emb_m = torch.empty((batch,), dtype=torch.float32, device=dev)
        self.emb_r = torch.empty((batch,), dtype=torch.float32, device=dev)
        # h_in[k] = input to block k; h_in[n_blocks] = post-blocks trunk
        self.h_in = [torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks + 1)]
        self.z1 = [torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.a1 = [torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.m1 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.r1 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.z2 = [torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.m2 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.r2 = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in range(n_blocks)]

        self.h_post = torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.post_r = torch.empty((batch,), dtype=torch.float32, device=dev)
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
        self.dmraw = torch.empty((batch, a_dim), dtype=torch.bfloat16, device=dev)
        self.dsraw = torch.empty((batch, a_dim), dtype=torch.bfloat16, device=dev)
        self.gh = torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.gh_tmp = torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.gz2 = torch.empty((batch, h_dim), dtype=torch.bfloat16, device=dev)
        self.ga1 = torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev)
        self.gz1 = torch.empty((batch, 4 * h_dim), dtype=torch.bfloat16, device=dev)
        self.gx_ln = torch.empty((batch, in_dim), dtype=torch.bfloat16, device=dev)
        # FP32 staging buffers for mm(out=) -> add_ into pack.g_fp32 (zero temp allocs!)
        self.gw_emb = torch.empty((h_dim, in_dim), dtype=torch.float32, device=dev)
        self.gw1_tmp = torch.empty((4 * h_dim, h_dim), dtype=torch.float32, device=dev)
        self.gw2_tmp = torch.empty((h_dim, 4 * h_dim), dtype=torch.float32, device=dev)
        self.gw_head = torch.empty((a_dim, h_dim), dtype=torch.float32, device=dev)


class FastActor:
    """Hardware-roofline BF16 Tensor-Core executor bound directly to a FlashSACActor."""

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
        opt_type: str = "adam",
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        obs_norm: FastRunningNorm | None = None,
        sym_in_map: SymMap | None = None,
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
        self.a_dim = int(actor.action_dim)
        self.n_blocks = len(actor.encoder)
        self.emb_is_rms = (actor.emb_norm_type == "rms")
        self.obs_norm = obs_norm
        self.mean_scale = float(actor.predictor.mean_scale)
        self.std_scale = float(actor.predictor.std_scale)
        self.log_std_min = float(actor.predictor.log_std_min)
        self.log_std_max = float(actor.predictor.log_std_max)

        # Ordered parameter list for FlatGSACPack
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
        self._i_emb_ln_w = _reg(actor.embedder.norm.weight, ea.embedder.norm.weight if ea else None)
        self._i_emb_ln_b = (
            -1
            if self.emb_is_rms
            else _reg(actor.embedder.norm.bias, ea.embedder.norm.bias if ea else None)
        )
        self._i_emb_w = _reg(actor.embedder.w.w.weight, ea.embedder.w.w.weight if ea else None)
        self._blk_idx: list[dict[str, int]] = []
        muon_indices: list[int] = []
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
        self._i_post_w = _reg(actor.post_norm.weight, ea.post_norm.weight if ea else None)
        self._i_mean_w = _reg(actor.predictor.mean_w.w.weight, ea.predictor.mean_w.w.weight if ea else None)
        self._i_mean_b = _reg(actor.predictor.mean_bias, ea.predictor.mean_bias if ea else None)
        self._i_std_w = _reg(actor.predictor.std_w.w.weight, ea.predictor.std_w.w.weight if ea else None)
        self._i_std_b = _reg(actor.predictor.std_bias, ea.predictor.std_bias if ea else None)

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
            opt_type=opt_type,
            muon_indices=muon_indices,
            muon_lr_mult=muon_lr_mult,
            muon_steps=muon_steps,
            muon_sym_block=(sym_in_map is not None),
            sym_proj=None,
        )
        if sym_in_map is not None:
            specs = build_actor_sym_specs(sym_in_map, self.h_dim, self.n_blocks, emb_is_rms=self.emb_is_rms)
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

        # Convenience snapshot buffer for concurrent multi-stream Sobolev rollout!
        self.snap_fp32 = self.pack.w_fp32.clone()
        self.snap_bf16 = self.pack.w_bf16.clone()
        self._snap_views_fp32 = [self.snap_fp32[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._snap_views_bf16 = [self.snap_bf16[s:e].view(shp) for s, e, shp in self.pack.offsets]

        self._ws_cache: dict[tuple[int, int], _ActorWorkspace] = {}
        self._block_a = max(32, int(triton.next_power_of_2(self.a_dim)))

    def get_workspace(self, batch: int, slot: int = 0) -> _ActorWorkspace:
        key = (int(batch), int(slot))
        ws = self._ws_cache.get(key)
        if ws is None:
            ws = _ActorWorkspace(int(batch), self.in_dim, self.h_dim, self.a_dim, self.n_blocks, self.device)
            self._ws_cache[key] = ws
        return ws

    @torch.no_grad()
    def snapshot_for_sobolev(self) -> None:
        """Copy current online weights into snapshot buffers for race-free stream_phys overlap."""
        self.snap_fp32.copy_(self.pack.w_fp32)
        self.snap_bf16.copy_(self.pack.w_bf16)

    def alloc_grad_buffer(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Allocate a separate contiguous FP32 grad buffer + views matching pack.offsets (for V6)."""
        buf = torch.zeros_like(self.pack.g_fp32)
        views = [buf[s:e].view(shp) for s, e, shp in self.pack.offsets]
        return buf, views

    def _views(self, use_snapshot: bool) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if use_snapshot:
            return self._snap_views_fp32, self._snap_views_bf16
        return self.pack.param_views_fp32, self.pack.param_views_bf16

    @torch.no_grad()
    def _trunk_fwd(
        self,
        obs: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        use_snapshot: bool = False,
    ) -> None:
        w32, w16 = self._views(use_snapshot)
        if self.obs_norm is not None:
            self.obs_norm.apply_fwd(obs, ws.x_in)
        elif obs.dtype == torch.bfloat16:
            ws.x_in.copy_(obs)
        else:
            ws.x_in.copy_(obs.to(torch.bfloat16))
        if self.emb_is_rms:
            unit_rms_fwd(ws.x_in, w32[self._i_emb_ln_w], ws.x_ln, ws.emb_r)
        else:
            unit_ln_fwd(ws.x_in, w32[self._i_emb_ln_w], w32[self._i_emb_ln_b], ws.x_ln, ws.emb_m, ws.emb_r, act_silu=False)
        torch.mm(ws.x_ln, w16[self._i_emb_w].t(), out=ws.h_in[0])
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
        unit_rms_fwd(ws.h_in[self.n_blocks], w32[self._i_post_w], ws.h_post, ws.post_r)
        torch.mm(ws.h_post, w16[self._i_mean_w].t(), out=ws.mraw)
        torch.mm(ws.h_post, w16[self._i_std_w].t(), out=ws.sraw)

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
        _policy_mean_std_kernel[(b,)](
            ws.mraw,
            ws.sraw,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            ws.mean_buf,
            ws.std_buf,
            self.a_dim,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            BLOCK_A=self._block_a,
            num_warps=2,
        )
        m = self.module
        m._ensure_exploration_state(b, self.a_dim, out_action.device, torch.float32)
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
        _policy_head_fwd_kernel[(b,)](
            ws.mraw,
            ws.sraw,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            eps,
            ws.act,
            ws.logp,
            ws.raw_a,
            ws.lstd,
            ws.th,
            self.a_dim,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            DETERMINISTIC=deterministic,
            BLOCK_A=self._block_a,
            num_warps=2,
        )
        return ws.act, ws.logp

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
    ) -> None:
        b = ws.batch
        w32, w16 = self._views(use_snapshot)
        g32 = (grad_views if grad_views is not None else self.pack.grad_views_fp32) if do_dw else None

        rows_per_cta = 16 if do_dw else 4
        _policy_head_bwd_kernel[(triton.cdiv(b, rows_per_cta),)](
            d_act,
            d_logp if d_logp is not None else ws.logp,
            eps,
            ws.act,
            ws.lstd,
            ws.th,
            ws.dmraw,
            ws.dsraw,
            g32[self._i_mean_b] if g32 is not None else w32[self._i_mean_b],
            g32[self._i_std_b] if g32 is not None else w32[self._i_std_b],
            b,
            self.a_dim,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            HAS_DLOGP=(d_logp is not None),
            DETERMINISTIC=deterministic,
            DO_DB=do_dw,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_A=self._block_a,
            num_warps=2,
        )

        # Head linear bwd: gh_post = dmraw @ mean_w + dsraw @ std_w
        torch.mm(ws.dmraw, w16[self._i_mean_w], out=ws.gh)
        if not deterministic:
            torch.addmm(ws.gh, ws.dsraw, w16[self._i_std_w], out=ws.gh)
        if do_dw:
            assert g32 is not None
            # Accumulate dW in FP32 via BF16 matmul -> FP32 add_
            g32[self._i_mean_w].add_(torch.mm(ws.dmraw.t(), ws.h_post).float())
            if not deterministic:
                g32[self._i_std_w].add_(torch.mm(ws.dsraw.t(), ws.h_post).float())

        # Post RMSNorm bwd -> ws.gh_tmp
        unit_rms_bwd(
            ws.gh,
            ws.h_in[self.n_blocks],
            w32[self._i_post_w],
            ws.post_r,
            ws.gh_tmp,
            g32[self._i_post_w] if g32 is not None else None,
        )
        # Swap gh <-> gh_tmp conceptually: gh holds grad w.r.t. h_in[k+1]
        gh_cur = ws.gh_tmp
        gh_other = ws.gh

        for k in range(self.n_blocks - 1, -1, -1):
            bi = self._blk_idx[k]
            # Block residual: h_{k+1} = h_k + SiLU(LN2(z2))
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
            torch.mm(ws.gz2, w16[bi["w2"]], out=ws.ga1)
            if do_dw:
                assert g32 is not None
                g32[bi["w2"]].add_(torch.mm(ws.gz2.t(), ws.a1[k]).float())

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
            # gh_other = gh_cur (residual!) + gz1 @ w1
            torch.addmm(gh_cur, ws.gz1, w16[bi["w1"]], out=gh_other)
            if do_dw:
                assert g32 is not None
                g32[bi["w1"]].add_(torch.mm(ws.gz1.t(), ws.h_in[k]).float())
            gh_cur, gh_other = gh_other, gh_cur

        # Embedder bwd: h_in[0] = x_ln @ emb_w^T
        if do_dw:
            assert g32 is not None
            g32[self._i_emb_w].add_(torch.mm(gh_cur.t(), ws.x_ln).float())
        if do_dw or d_obs_out is not None:
            torch.mm(gh_cur, w16[self._i_emb_w], out=ws.gx_ln)
            gx_dst = d_obs_out if d_obs_out is not None else ws.x_in  # reuse x_in only if discarding
            if self.emb_is_rms:
                unit_rms_bwd(
                    ws.gx_ln,
                    ws.x_in,
                    w32[self._i_emb_ln_w],
                    ws.emb_r,
                    gx_dst,
                    g32[self._i_emb_ln_w] if g32 is not None else None,
                )
            else:
                unit_ln_bwd(
                    ws.gx_ln,
                    ws.x_in,
                    w32[self._i_emb_ln_w],
                    w32[self._i_emb_ln_b],
                    ws.emb_m,
                    ws.emb_r,
                    gx_dst,
                    g32[self._i_emb_ln_w] if g32 is not None else None,
                    g32[self._i_emb_ln_b] if g32 is not None else None,
                    act_silu=False,
                )
            if d_obs_out is not None and self.obs_norm is not None:
                self.obs_norm.apply_bwd_inplace(d_obs_out, ws.x_in)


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
    ):
        self.e_num = e_num
        self.batch = batch
        in_dim = cobs_dim + a_dim
        self.in_dim = in_dim
        self.cobs_dim = cobs_dim
        self.a_dim = a_dim

        self.cobs_norm = torch.empty((batch, cobs_dim), dtype=torch.bfloat16, device=dev)
        self.x_in = torch.empty((e_num, batch, in_dim), dtype=torch.bfloat16, device=dev)
        self.x_ln = torch.empty((e_num, batch, in_dim), dtype=torch.bfloat16, device=dev)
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
        self.gx_ln = torch.empty((e_num, batch, in_dim), dtype=torch.bfloat16, device=dev)
        self.gx_in = torch.empty((e_num, batch, in_dim), dtype=torch.float32, device=dev)
        self.v_out = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.targ_probs = torch.empty((batch, num_bins), dtype=torch.float32, device=dev)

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
    """Hardware-roofline BF16 Tensor-Core Double C51 Critic with exact Dual-Number Sobolev."""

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
        opt_type: str = "adam",
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        obs_norm: FastRunningNorm | None = None,
        sym_cobs_map: SymMap | None = None,
    ):
        assert critic.norm_type == "ln" and critic.act == "silu" and critic.critic_type == "c51"
        assert critic.emb_norm_type in ("ln", "rms"), f"Unsupported emb_norm_type={critic.emb_norm_type}"
        assert isinstance(critic.predictor, EnsembleCategoricalValue)
        self.module = critic
        self.target_module = target_critic
        self.device = next(critic.parameters()).device
        self.e_num = int(critic.num_qs)
        self.cobs_dim = int(cobs_dim)
        self.a_dim = int(action_dim)
        self.in_dim = self.cobs_dim + self.a_dim
        self.h_dim = int(critic.hidden_dim)
        self.n_blocks = len(critic.encoder)
        self.emb_is_rms = (critic.emb_norm_type == "rms")
        self.critic_dist = str(critic_dist)
        self.hlg_sigma_ratio = float(hlg_sigma_ratio)
        self.obs_norm = obs_norm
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

        # Target snapshot buffer for race-free stream_phys overlap
        self.tgt_snap_fp32 = self.pack.tgt_fp32.clone()
        self.tgt_snap_bf16 = self.pack.tgt_bf16.clone()
        self._tgt_snap_views_fp32 = [self.tgt_snap_fp32[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._tgt_snap_views_bf16 = [self.tgt_snap_bf16[s:e].view(shp) for s, e, shp in self.pack.offsets]

        self._ws_cache: dict[tuple[int, int], _CriticWorkspace] = {}
        self._dir_ws_cache: dict[tuple[int, int, int], dict[str, Any]] = {}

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
            )
            self._ws_cache[key] = ws
        return ws

    @torch.no_grad()
    def snapshot_target_for_sobolev(self) -> None:
        self.tgt_snap_fp32.copy_(self.pack.tgt_fp32)
        self.tgt_snap_bf16.copy_(self.pack.tgt_bf16)

    def _views(self, use_target: bool, use_snapshot: bool) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if use_target and use_snapshot:
            return self._tgt_snap_views_fp32, self._tgt_snap_views_bf16
        if use_target:
            return self.pack.tgt_views_fp32, self.pack.tgt_views_bf16
        return self.pack.param_views_fp32, self.pack.param_views_bf16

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
    def forward_logits(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
    ) -> torch.Tensor:
        w32, w16 = self._views(use_target, use_snapshot)
        self._pack_input(cobs, act, ws)
        if self.emb_is_rms:
            unit_rms_fwd(ws.x_in, w32[self._i_emb_ln_w], ws.x_ln, ws.emb_r)
        else:
            unit_ln_fwd(ws.x_in, w32[self._i_emb_ln_w], w32[self._i_emb_ln_b], ws.x_ln, ws.emb_m, ws.emb_r, act_silu=False)
        torch.bmm(ws.x_ln, w16[self._i_emb_w].transpose(1, 2), out=ws.h_in[0])
        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            torch.bmm(ws.h_in[k], w16[bi["w1"]].transpose(1, 2), out=ws.z1[k])
            unit_ln_fwd(ws.z1[k], w32[bi["ln1_w"]], w32[bi["ln1_b"]], ws.a1[k], ws.m1[k], ws.r1[k], act_silu=True)
            torch.bmm(ws.a1[k], w16[bi["w2"]].transpose(1, 2), out=ws.z2[k])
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
        unit_rms_fwd(ws.h_in[self.n_blocks], w32[self._i_post_w], ws.h_post, ws.post_r)
        torch.bmm(ws.h_post, w16[self._i_logit_w].transpose(1, 2), out=ws.logits)
        ws.logits.add_(w16[self._i_logit_b].unsqueeze(1))
        return ws.logits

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

        # Head bwd
        torch.bmm(ws.dlogits, w16[self._i_logit_w], out=ws.gh)
        if do_dw:
            assert g32 is not None
            g32[self._i_logit_w].add_(torch.bmm(ws.dlogits.transpose(1, 2), ws.h_post).float())
            g32[self._i_logit_b].add_(ws.dlogits.float().sum(dim=1))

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
            torch.bmm(ws.gz2, w16[bi["w2"]], out=ws.ga1)
            if do_dw:
                assert g32 is not None
                g32[bi["w2"]].add_(torch.bmm(ws.gz2.transpose(1, 2), ws.a1[k]).float())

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
            torch.bmm(ws.gz1, w16[bi["w1"]], out=gh_other)
            gh_other.add_(gh_cur)
            if do_dw:
                assert g32 is not None
                g32[bi["w1"]].add_(torch.bmm(ws.gz1.transpose(1, 2), ws.h_in[k]).float())
            gh_cur, gh_other = gh_other, gh_cur

        # Embedder bwd
        if do_dw:
            assert g32 is not None
            g32[self._i_emb_w].add_(torch.bmm(gh_cur.transpose(1, 2), ws.x_ln).float())
        if do_dw or do_dx:
            torch.bmm(gh_cur, w16[self._i_emb_w], out=ws.gx_ln)
            if self.emb_is_rms:
                unit_rms_bwd(
                    ws.gx_ln,
                    ws.x_in,
                    w32[self._i_emb_ln_w],
                    ws.emb_r,
                    ws.gx_in,
                    g32[self._i_emb_ln_w] if g32 is not None else None,
                )
            else:
                unit_ln_bwd(
                    ws.gx_ln,
                    ws.x_in,
                    w32[self._i_emb_ln_w],
                    w32[self._i_emb_ln_b],
                    ws.emb_m,
                    ws.emb_r,
                    ws.gx_in,
                    g32[self._i_emb_ln_w] if g32 is not None else None,
                    g32[self._i_emb_ln_b] if g32 is not None else None,
                    act_silu=False,
                )
            if do_dx and self.obs_norm is not None:
                self.obs_norm.apply_bwd_inplace(ws.gx_in[:, :, : self.cobs_dim], ws.cobs_norm)

    @torch.no_grad()
    def forward_values(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        use_target: bool = True,
        use_snapshot: bool = False,
    ) -> torch.Tensor:
        """Fast expected value E[Q(cobs, act)] -> [E, B] FP32 without backward pass."""
        logits = self.forward_logits(cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot)
        probs = torch.softmax(logits.float(), dim=-1)
        torch.sum(probs * self.support.view(1, 1, -1), dim=-1, out=ws.v_out)
        return ws.v_out

    @torch.no_grad()
    def td_fwd_bwd(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor,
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
        act: torch.Tensor,
        target_vals: torch.Tensor,
        loss_out: torch.Tensor,
        qmean_out: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        loss_weight: float = 1.0,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Direct multi-step scalar target (e.g. Soft-TD(lambda)) HL-Gauss fwd+bwd accumulating into pack.g_fp32."""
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
        act: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        scale: torch.Tensor | None = None,
        const_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (v_out [E, B], d_cobs [E, B, C], d_act [E, B, A]) without touching dW!"""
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

        # 3. Single ordinary 1st-order Critic forward -> expected HLG-32 values [E, K, 2, B]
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
        torch.bmm(ws.dx_ln, w16[self._i_emb_w].transpose(1, 2), out=ws.dh_in[0])

        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            torch.bmm(ws.dh_in[k], w16[bi["w1"]].transpose(1, 2), out=ws.dz1[k])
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
            torch.bmm(ws.da1[k], w16[bi["w2"]].transpose(1, 2), out=ws.dz2[k])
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
        torch.bmm(ws.dh_post, w16[self._i_logit_w].transpose(1, 2), out=ws.d_logits)
        ws.d_logits[:, :b, :].add_(w16[self._i_logit_b].unsqueeze(1))

        # 4. Exact JVP-Adjoint Reverse Pass accumulating exact 2nd-order dW directly into g32!
        c51_jvp_bwd(
            ws.d_logits[:, :b, :],
            ws.d_logits[:, b:, :],
            self.support,
            ws.dg_logits[:, :b, :],
            ws.dg_logits[:, b:, :],
        )

        # Head linear JVP-adjoint: single stacked bmm for both dx & dW!
        torch.bmm(ws.dg_logits, w16[self._i_logit_w], out=ws.dg_h)
        g32[self._i_logit_w].add_(torch.bmm(ws.dg_logits.transpose(1, 2), ws.dh_post).float())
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
            torch.bmm(ws.dg_z2, w16[bi["w2"]], out=ws.dg_a1)
            g32[bi["w2"]].add_(torch.bmm(ws.dg_z2.transpose(1, 2), ws.da1[k]).float())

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
            torch.bmm(ws.dg_z1, w16[bi["w1"]], out=dg_other)
            dg_other.add_(dg_cur)
            g32[bi["w1"]].add_(torch.bmm(ws.dg_z1.transpose(1, 2), ws.dh_in[k]).float())
            dg_cur, dg_other = dg_other, dg_cur

        # Embedder JVP-adjoint
        g32[self._i_emb_w].add_(torch.bmm(dg_cur.transpose(1, 2), ws.dx_ln).float())
        torch.bmm(dg_cur, w16[self._i_emb_w], out=ws.dg_xln)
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
