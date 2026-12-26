"""Faithful UniLab 1.8.0 FlashSAC layers with exact second-order differentiability for GSAC.

Every normalization and linear layer in this module is implemented using pure PyTorch
differentiable primitives so ``torch.autograd.grad(..., create_graph=True)`` double-backward
works cleanly and deterministically in FP32 without cuDNN BatchNorm restrictions.

Post-step hyperspherical weight renormalization and Zeta-repeat exploration provide fused
single-launch Triton CUDA kernels (zero host sync, CUDA-graph-safe) with exact PyTorch
fallbacks on CPU or oversized rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_RENORM_EPS = 1e-8
_MAX_TRITON_ROW = 4096
_TRITON_WARPS = {64: 2, 128: 2, 256: 2, 512: 4, 1024: 4, 2048: 8, 4096: 16}


def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Stable, C-infinity log|det J_tanh(x)| = 2 * (log 2 - x - softplus(-2x))."""
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


def apply_activation(x: torch.Tensor, act: str) -> torch.Tensor:
    """Apply configurable activation: 'relu' (vanilla FlashSAC), 'silu', or 'elu' (GSAC smooth)."""
    if act == "relu":
        return F.relu(x)
    if act == "silu":
        return F.silu(x)
    if act == "elu":
        return F.elu(x)
    raise ValueError(f"Unsupported activation {act!r}; expected 'relu', 'silu', or 'elu'")


# ---------------------------------------------------------------------------
# Single-stream (Actor) Unit-Norm Layers
# ---------------------------------------------------------------------------


class UnitLinear(nn.Module):
    """Bias-free linear layer with orthogonal init (gain=1) and row L2 projection."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.w(x))

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=_RENORM_EPS))


class UnitBatchNorm(nn.Module):
    """Pure-PyTorch BatchNorm with joint affine renorm (100% create_graph=True safe)."""

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(self, input_dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("running_mean", torch.zeros(input_dim))
        self.register_buffer("running_var", torch.ones(input_dim))
        self.momentum = float(momentum)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        xf = x.float()
        if training:
            mean = xf.mean(dim=0)
            # Explicit second-order-safe variance (var with correction=0)
            xc = xf - mean
            var = (xc * xc).mean(dim=0)
            with torch.no_grad():
                b = max(int(x.shape[0]), 1)
                corr = float(b) / float(max(b - 1, 1))
                self.running_mean.lerp_(mean.detach(), self.momentum)
                self.running_var.lerp_(var.detach() * corr, self.momentum)
            rstd = torch.rsqrt(var + self.eps)
            out = xc * rstd * self.weight.float() + self.bias.float()
        else:
            rstd = torch.rsqrt(self.running_var.float() + self.eps)
            out = (xf - self.running_mean.float()) * rstd * self.weight.float() + self.bias.float()
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight + self.bias * self.bias, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class UnitLayerNorm(nn.Module):
    """Pure-PyTorch LayerNorm with joint affine renorm (create_graph=True safe, batch-independent)."""

    def __init__(self, input_dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        xc = xf - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        out = xc * torch.rsqrt(var + self.eps) * self.weight.float() + self.bias.float()
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight + self.bias * self.bias, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class UnitRMSNorm(nn.Module):
    """Pure-PyTorch RMSNorm with unit-length scale vector (create_graph=True safe)."""

    def __init__(self, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rrms * self.weight.float()
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight, dim=-1)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)


def make_unit_norm(input_dim: int, norm_type: str = "bn") -> nn.Module:
    if norm_type == "bn":
        return UnitBatchNorm(input_dim)
    if norm_type == "ln":
        return UnitLayerNorm(input_dim)
    if norm_type == "rms":
        return UnitRMSNorm(input_dim)
    raise ValueError(f"Unsupported norm_type {norm_type!r}; expected 'bn', 'ln', or 'rms'")


class FlashSACEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, norm_type: str = "bn"):
        super().__init__()
        self.norm = make_unit_norm(input_dim, norm_type=norm_type)
        self.w = UnitLinear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class FlashSACBlock(nn.Module):
    """SimBaV2 / FlashSAC residual block: x + act(Norm(W2(act(Norm(W1(x))))))."""

    def __init__(
        self,
        hidden_dim: int,
        expansion: int = 4,
        norm_type: str = "bn",
        act: str = "relu",
    ):
        super().__init__()
        self.act = act
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.norm1 = make_unit_norm(hidden_dim * expansion, norm_type=norm_type)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm2 = make_unit_norm(hidden_dim, norm_type=norm_type)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        residual = x
        h = self.w1(x)
        h = self.norm1(h, training=training)
        h = apply_activation(h, self.act)
        h = self.w2(h)
        h = self.norm2(h, training=training)
        h = apply_activation(h, self.act)
        return h + residual


class NormalTanhPolicy(nn.Module):
    """Squashed Gaussian policy head with bounded tanh log_std and deterministic eps sampling."""

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        mean_scale: float = 0.25,
        std_scale: float = 0.25,
        std_bias_init: float = 0.4,
    ):
        super().__init__()
        self.mean_w = UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.std_w = UnitLinear(hidden_dim, action_dim)
        self.std_bias = nn.Parameter(torch.full((action_dim,), float(std_bias_init)))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mean_scale = float(mean_scale)
        self.std_scale = float(std_scale)

    def get_mean_and_log_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_scale * F.linear(x, self.mean_w.w.weight.to(x.dtype)) + self.mean_bias.to(x.dtype)
        raw_log_std = self.std_scale * F.linear(x, self.std_w.w.weight.to(x.dtype)) + self.std_bias.to(x.dtype)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std)
        )
        return mean, log_std

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.get_mean_and_log_std(x)
        return mean, torch.exp(log_std)

    def sample_with_eps(
        self, x: torch.Tensor, eps: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Reparameterized sampling with caller-provided noise ``eps`` (exact for Sobolev VJP)."""
        mean, log_std = self.get_mean_and_log_std(x)
        mean_f = mean.float()
        log_std_f = log_std.float()
        std_f = torch.exp(log_std_f)
        eps_f = eps.float()
        raw_action = mean_f + std_f * eps_f
        tanh_action = torch.tanh(raw_action)
        # Note: (raw_action - mean) / std == eps identically, so avoiding subtraction
        # eliminates 0/0 cancellation while preserving exact pathwise derivatives!
        log_prob = (
            -0.5 * (eps_f * eps_f + math.log(2.0 * math.pi))
            - log_std_f
            - safe_tanh_log_det_jacobian(raw_action)
        ).sum(dim=-1)
        return tanh_action, {
            "log_prob": log_prob,
            "mean": mean_f,
            "std": std_f,
            "raw_action": raw_action,
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mean, log_std = self.get_mean_and_log_std(x)
        eps = torch.randn_like(mean, dtype=torch.float32)
        mean_f = mean.float()
        log_std_f = log_std.float()
        std_f = torch.exp(log_std_f)
        raw_action = mean_f + std_f * eps
        tanh_action = torch.tanh(raw_action)
        log_prob = (
            -0.5 * (eps * eps + math.log(2.0 * math.pi))
            - log_std_f
            - safe_tanh_log_det_jacobian(raw_action)
        ).sum(dim=-1)
        return tanh_action, {"log_prob": log_prob, "mean": mean_f, "std": std_f}


# ---------------------------------------------------------------------------
# Ensemble (Double Critic) Unit-Norm Layers
# ---------------------------------------------------------------------------


class EnsembleUnitLinear(nn.Module):
    """Bias-free batched ensemble linear layer (bmm, orthogonal init gain=1, double-bwd safe)."""

    def __init__(self, num_ensemble: int, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ensemble, output_dim, input_dim))
        for idx in range(num_ensemble):
            nn.init.orthogonal_(self.weight[idx], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) if self.weight.dtype != x.dtype else self.weight
        return torch.bmm(x, w.transpose(1, 2))

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            self.weight.copy_(F.normalize(self.weight, dim=-1, eps=_RENORM_EPS))


class EnsembleUnitBatchNorm(nn.Module):
    """Pure-PyTorch 3D [E, B, D] BatchNorm with joint affine renorm (create_graph=True safe)."""

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        momentum: float = 0.01,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, input_dim))
        self.register_buffer("running_mean", torch.zeros(num_ensemble, input_dim))
        self.register_buffer("running_var", torch.ones(num_ensemble, input_dim))
        self.momentum = float(momentum)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        xf = x.float()
        w = self.weight.float().unsqueeze(1)
        b = self.bias.float().unsqueeze(1)
        if training:
            mean = xf.mean(dim=1)
            xc = xf - mean.unsqueeze(1)
            var = (xc * xc).mean(dim=1)
            with torch.no_grad():
                bs = max(int(x.shape[1]), 1)
                corr = float(bs) / float(max(bs - 1, 1))
                self.running_mean.lerp_(mean.detach(), self.momentum)
                self.running_var.lerp_(var.detach() * corr, self.momentum)
            rstd = torch.rsqrt(var + self.eps).unsqueeze(1)
            out = xc * rstd * w + b
        else:
            rstd = torch.rsqrt(self.running_var.float() + self.eps).unsqueeze(1)
            out = (xf - self.running_mean.float().unsqueeze(1)) * rstd * w + b
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(
                self.weight * self.weight + self.bias * self.bias, dim=-1, keepdim=True
            )
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class EnsembleUnitLayerNorm(nn.Module):
    """Pure-PyTorch 3D [E, B, D] LayerNorm with joint affine renorm (create_graph=True safe)."""

    def __init__(self, num_ensemble: int, input_dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        xc = xf - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        out = (
            xc * torch.rsqrt(var + self.eps) * self.weight.float().unsqueeze(1)
            + self.bias.float().unsqueeze(1)
        )
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(
                self.weight * self.weight + self.bias * self.bias, dim=-1, keepdim=True
            )
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)
            self.bias.mul_(norm_factor)


class EnsembleUnitRMSNorm(nn.Module):
    """Pure-PyTorch 3D [E, B, D] RMSNorm with unit-length scale vector."""

    def __init__(self, num_ensemble: int, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        del training
        xf = x.float()
        rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        out = xf * rrms * self.weight.float().unsqueeze(1)
        return out.to(x.dtype)

    def normalize_parameters(self) -> None:
        with torch.no_grad():
            sqsum = torch.sum(self.weight * self.weight, dim=-1, keepdim=True)
            norm_factor = math.sqrt(float(self.weight.shape[-1])) * torch.rsqrt(sqsum + _RENORM_EPS)
            self.weight.mul_(norm_factor)


def make_ensemble_unit_norm(num_ensemble: int, input_dim: int, norm_type: str = "bn") -> nn.Module:
    if norm_type == "bn":
        return EnsembleUnitBatchNorm(num_ensemble, input_dim)
    if norm_type == "ln":
        return EnsembleUnitLayerNorm(num_ensemble, input_dim)
    if norm_type == "rms":
        return EnsembleUnitRMSNorm(num_ensemble, input_dim)
    raise ValueError(f"Unsupported norm_type {norm_type!r}; expected 'bn', 'ln', or 'rms'")


class EnsembleEmbedder(nn.Module):
    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        hidden_dim: int,
        norm_type: str = "bn",
    ):
        super().__init__()
        self.norm = make_ensemble_unit_norm(num_ensemble, input_dim, norm_type=norm_type)
        self.w = EnsembleUnitLinear(num_ensemble, input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return cast(torch.Tensor, self.w(self.norm(x, training=training)))


class EnsembleBlock(nn.Module):
    """Ensemble SimBaV2 / FlashSAC residual block with configurable norm and activation."""

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        expansion: int = 4,
        norm_type: str = "bn",
        act: str = "relu",
    ):
        super().__init__()
        self.act = act
        self.w1 = EnsembleUnitLinear(num_ensemble, hidden_dim, hidden_dim * expansion)
        self.norm1 = make_ensemble_unit_norm(num_ensemble, hidden_dim * expansion, norm_type=norm_type)
        self.w2 = EnsembleUnitLinear(num_ensemble, hidden_dim * expansion, hidden_dim)
        self.norm2 = make_ensemble_unit_norm(num_ensemble, hidden_dim, norm_type=norm_type)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        residual = x
        h = self.w1(x)
        h = self.norm1(h, training=training)
        h = apply_activation(h, self.act)
        h = self.w2(h)
        h = self.norm2(h, training=training)
        h = apply_activation(h, self.act)
        return h + residual


class EnsembleCategoricalValue(nn.Module):
    """Distributional Q-value head (C51 or HL-Gauss, smooth & twice-differentiable)."""

    support: torch.Tensor

    def __init__(
        self,
        num_ensemble: int,
        hidden_dim: int,
        num_bins: int = 101,
        min_v: float = -5.0,
        max_v: float = 5.0,
        *,
        dist_type: str = "c51",
        zero_init: bool = False,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.min_v = float(min_v)
        self.max_v = float(max_v)
        self.dist_type = str(dist_type)
        self.zero_init = bool(zero_init)
        self.logit_w = EnsembleUnitLinear(num_ensemble, hidden_dim, self.num_bins)
        self.logit_bias = nn.Parameter(torch.zeros(num_ensemble, self.num_bins))
        if self.zero_init:
            with torch.no_grad():
                self.logit_w.weight.zero_()
                self.logit_bias.zero_()
            self.logit_w._skip_renorm = True  # type: ignore[attr-defined]
        if self.dist_type == "hlg":
            bin_w = (self.max_v - self.min_v) / float(self.num_bins)
            centers = self.min_v + (torch.arange(self.num_bins, dtype=torch.float32) + 0.5) * bin_w
            self.register_buffer("support", centers)
        else:
            self.register_buffer("support", torch.linspace(self.min_v, self.max_v, self.num_bins))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit_w(x) + self.logit_bias.to(x.dtype).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits = self.forward_logits(x).float()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        support = self.support.float().view(1, 1, -1)
        values = torch.sum(probs * support, dim=-1)
        return values, {"log_prob": log_probs}

    def forward_values(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(x).float()
        probs = F.softmax(logits, dim=-1)
        support = self.support.float().view(1, 1, -1)
        return torch.sum(probs * support, dim=-1)


class EnsembleScalarValue(nn.Module):
    """Optional scalar Q head for C51 vs scalar critic ablation."""

    def __init__(self, num_ensemble: int, hidden_dim: int):
        super().__init__()
        self.value_w = EnsembleUnitLinear(num_ensemble, hidden_dim, 1)
        self.value_bias = nn.Parameter(torch.zeros(num_ensemble, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values = self.forward_values(x)
        return values, {}

    def forward_values(self, x: torch.Tensor) -> torch.Tensor:
        out = self.value_w(x).float() + self.value_bias.float().unsqueeze(1)
        return out.squeeze(-1)


# ---------------------------------------------------------------------------
# Fused Triton RowRenormalizer & Zeta-Repeat Exploration (Zero-Sync, CUDA-Graph-Safe)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    _CLAMP_MODE = tl.constexpr(1)
    _JOINT_MODE = 0

    @triton.jit
    def _renorm_rows_kernel(
        base,
        joint,
        len_a,
        len_b,
        gain,
        eps,
        mode,
        group,
        row,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = tl.load(group + pid)
        r = tl.load(row + pid)
        la = tl.load(len_a + g)
        lb = tl.load(len_b + g)
        total_len = la + lb
        a_ptr = tl.load(base + g).to(tl.pointer_type(tl.float32)) + r * la
        b_ptr = tl.load(joint + g).to(tl.pointer_type(tl.float32)) + r * lb
        e = tl.load(eps + g)
        gain_val = tl.load(gain + g)
        is_clamp = tl.load(mode + g) == _CLAMP_MODE
        tile = tl.arange(0, BLOCK)

        if total_len <= BLOCK:
            in_a = tile < la
            in_b = (tile >= la) & (tile < total_len)
            a = tl.load(a_ptr + tile, mask=in_a, other=0.0)
            b = tl.load(b_ptr + tile - la, mask=in_b, other=0.0)
            total = tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
            denom = tl.maximum(tl.sqrt_rn(total), e)
            factor = gain_val * tl.rsqrt(total + e)
            tl.store(
                a_ptr + tile,
                tl.where(is_clamp, tl.math.div_rn(a, denom), a * factor),
                mask=in_a,
            )
            tl.store(
                b_ptr + tile - la,
                tl.where(is_clamp, tl.math.div_rn(b, denom), b * factor),
                mask=in_b,
            )
        else:
            total = tl.zeros((), dtype=tl.float32)
            off = 0
            while off < total_len:
                offs = off + tile
                in_a = offs < la
                in_b = (offs >= la) & (offs < total_len)
                a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
                b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
                total += tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
                off += BLOCK
            denom = tl.maximum(tl.sqrt_rn(total), e)
            factor = gain_val * tl.rsqrt(total + e)
            off = 0
            while off < total_len:
                offs = off + tile
                in_a = offs < la
                in_b = (offs >= la) & (offs < total_len)
                a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
                b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
                tl.store(
                    a_ptr + offs,
                    tl.where(is_clamp, tl.math.div_rn(a, denom), a * factor),
                    mask=in_a,
                )
                tl.store(
                    b_ptr + offs - la,
                    tl.where(is_clamp, tl.math.div_rn(b, denom), b * factor),
                    mask=in_b,
                )
                off += BLOCK

    @triton.jit
    def _explore_step_kernel(
        mean_ptr,
        std_ptr,
        dones_ptr,
        zeta_cdf_ptr,
        noise_ptr,
        repeat_count_ptr,
        repeat_target_ptr,
        rng_counter_ptr,
        out_action_ptr,
        seed,
        action_dim,
        HAS_DONES: tl.constexpr,
        ZETA_MAX: tl.constexpr,
        BLOCK_A: tl.constexpr,
        BLOCK_Z: tl.constexpr,
    ):
        row = tl.program_id(0)
        step = tl.load(rng_counter_ptr)
        step_lo = (step & 0xFFFFFFFF).to(tl.int32)
        step_hi = ((step >> 32) & 0xFFFFFFFF).to(tl.int32)
        step_seed = seed ^ (step_lo * 1664525 + 1013904223) ^ (step_hi * 22695477 + 1)

        if HAS_DONES:
            done_flag = tl.load(dones_ptr + row).to(tl.float32) > 0.5
        else:
            done_flag = False

        rc = tl.load(repeat_count_ptr + row)
        rt = tl.load(repeat_target_ptr + row)
        reinit = done_flag | (rc <= 0) | (rc >= rt)

        u = tl.rand(step_seed ^ 0x517CC1B7, row)
        z_offs = tl.arange(0, BLOCK_Z)
        z_mask = z_offs < ZETA_MAX
        cdf = tl.load(zeta_cdf_ptr + z_offs, mask=z_mask, other=2.0)
        idx = tl.sum((z_mask & (cdf < u)).to(tl.int32), axis=0)
        new_target = tl.minimum(idx + 1, ZETA_MAX)

        offs = tl.arange(0, BLOCK_A)
        mask = offs < action_dim
        row_off = row * action_dim + offs

        new_noise = tl.randn(step_seed, row_off)
        cur_noise = tl.load(noise_ptr + row_off, mask=mask, other=0.0)
        noise = tl.where(reinit, new_noise, cur_noise)
        tl.store(noise_ptr + row_off, noise, mask=mask)

        tl.store(repeat_target_ptr + row, tl.where(reinit, new_target, rt))
        tl.store(repeat_count_ptr + row, tl.where(reinit, 1, rc + 1))

        mean = tl.load(mean_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        std = tl.load(std_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        act = tl.extra.cuda.libdevice.tanh(mean + std * noise)
        tl.store(out_action_ptr + row_off, act, mask=mask)


def _collect_renorm_groups(
    module: nn.Module,
) -> list[tuple[torch.Tensor, torch.Tensor | None, int, float]]:
    out: list[tuple[torch.Tensor, torch.Tensor | None, int, float]] = []
    for child in module.modules():
        if child is module or not callable(getattr(child, "normalize_parameters", None)):
            continue
        if getattr(child, "_skip_renorm", False):
            continue
        if isinstance(child, UnitLinear):
            out.append((child.w.weight, None, 1, 1.0))
        elif isinstance(child, EnsembleUnitLinear):
            out.append((child.weight, None, 1, 1.0))
        elif isinstance(
            child,
            (UnitBatchNorm, EnsembleUnitBatchNorm, UnitLayerNorm, EnsembleUnitLayerNorm),
        ):
            out.append((child.weight, child.bias, 0, math.sqrt(float(child.weight.shape[-1]))))
        elif isinstance(child, (UnitRMSNorm, EnsembleUnitRMSNorm)):
            out.append((child.weight, None, 0, math.sqrt(float(child.weight.shape[-1]))))
    return out


class RowRenormalizer:
    """Single-kernel batched post-step weight projection (zero-sync, CUDA-graph-safe).

    Falls back automatically to eager module-tree walk on CPU or when Triton is unavailable.
    """

    def __init__(self, module: nn.Module):
        self._module = module
        self._use_triton = False
        groups = _collect_renorm_groups(module)
        if not groups or not _HAS_TRITON:
            return
        device = groups[0][0].device
        if device.type != "cuda":
            return
        for first, joint, _m, _g in groups:
            width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
            if (
                first.device != device
                or first.dtype != torch.float32
                or not first.is_contiguous()
                or int(triton.next_power_of_2(width)) > _MAX_TRITON_ROW
            ):
                return
            if joint is not None and (
                joint.device != device
                or joint.dtype != torch.float32
                or joint.shape != first.shape
                or not joint.is_contiguous()
            ):
                return

        def _col(vals: list[Any], dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(vals, dtype=dtype, device=device)

        self._tables = (
            _col([f.data_ptr() for f, _j, _m, _g in groups], torch.int64),
            _col([(j if j is not None else f).data_ptr() for f, j, _m, _g in groups], torch.int64),
            _col([f.shape[-1] for f, _j, _m, _g in groups], torch.int32),
            _col([j.shape[-1] if j is not None else 0 for _f, j, _m, _g in groups], torch.int32),
            _col([g for _f, _j, _m, g in groups], torch.float32),
            _col([_RENORM_EPS] * len(groups), torch.float32),
            _col([m for _f, _j, m, _g in groups], torch.int32),
        )
        items: list[tuple[int, int]] = []
        max_width = 0
        for idx, (first, joint, _m, _g) in enumerate(groups):
            width = first.shape[-1] + (joint.shape[-1] if joint is not None else 0)
            max_width = max(max_width, width)
            rows = first.numel() // first.shape[-1]
            items.extend((idx, r) for r in range(rows))
        block = min(512, max(64, int(triton.next_power_of_2(max_width))))
        self._group_ids = _col([g for g, _r in items], torch.int32)
        self._row_ids = _col([r for _g, r in items], torch.int32)
        self._block = block
        self._num_rows = int(self._row_ids.numel())
        self._use_triton = True

    @torch.no_grad()
    def __call__(self) -> None:
        if self._use_triton:
            base, joint, len_a, len_b, gain, eps, mode = self._tables
            _renorm_rows_kernel[(self._num_rows,)](
                base,
                joint,
                len_a,
                len_b,
                gain,
                eps,
                mode,
                self._group_ids,
                self._row_ids,
                BLOCK=self._block,
                num_warps=_TRITON_WARPS.get(self._block, 4),
            )
            return
        for child in self._module.modules():
            if child is self._module:
                continue
            fn = getattr(child, "normalize_parameters", None)
            if callable(fn):
                fn()


def fused_explore_step(
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    dones: torch.Tensor | None,
    zeta_cdf: torch.Tensor,
    noise: torch.Tensor,
    repeat_count: torch.Tensor,
    repeat_target: torch.Tensor,
    rng_counter: torch.Tensor,
    out_action: torch.Tensor,
    seed: int,
) -> bool:
    """Single-kernel CUDA-graph-safe Zeta-repeat exploration. Returns True if Triton ran."""
    if not (
        _HAS_TRITON
        and out_action.device.type == "cuda"
        and out_action.dtype == torch.float32
        and out_action.is_contiguous()
        and mean.is_contiguous()
        and std.is_contiguous()
    ):
        return False
    batch_size, action_dim = mean.shape
    zeta_max = int(zeta_cdf.numel())
    block_a = max(16, int(triton.next_power_of_2(action_dim)))
    block_z = max(16, int(triton.next_power_of_2(zeta_max)))
    has_dones = dones is not None
    dones_arg = dones.reshape(-1).contiguous() if dones is not None else repeat_count
    _explore_step_kernel[(batch_size,)](
        mean,
        std,
        dones_arg,
        zeta_cdf,
        noise,
        repeat_count,
        repeat_target,
        rng_counter,
        out_action,
        int(seed) & 0x7FFFFFFF,
        action_dim,
        HAS_DONES=has_dones,
        ZETA_MAX=zeta_max,
        BLOCK_A=block_a,
        BLOCK_Z=block_z,
        num_warps=2 if block_a <= 64 else 4,
    )
    rng_counter.add_(1)
    return True


# ---------------------------------------------------------------------------
# RewardNormalizer & Polyak Target Updater (Zero-Sync Device Buffers)
# ---------------------------------------------------------------------------


@dataclass
class RunningMeanStd:
    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor

    @classmethod
    def create(cls, device: torch.device) -> "RunningMeanStd":
        return cls(
            mean=torch.zeros(1, device=device, dtype=torch.float32),
            var=torch.ones(1, device=device, dtype=torch.float32),
            count=torch.tensor(1e-4, device=device, dtype=torch.float32),
        )

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        xf = x.reshape(-1).to(dtype=torch.float32)
        if xf.numel() == 0:
            return
        batch_mean = xf.mean()
        batch_var = xf.var(unbiased=False)
        batch_count = float(xf.numel())

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        correction = delta.pow(2) * self.count * batch_count / total_count
        new_var = (m_a + m_b + correction) / total_count

        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(total_count)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.mean.copy_(state_dict["mean"])
        self.var.copy_(state_dict["var"])
        self.count.copy_(state_dict["count"])


class RewardNormalizer:
    """Exact UniLab FlashSAC RewardNormalizer with discounted return variance + G_max bound."""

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
        self.rms = RunningMeanStd.create(self.device)
        self.g_r = torch.zeros(0, device=self.device, dtype=torch.float32)
        self.g_r_max = torch.tensor(0.0, device=self.device, dtype=torch.float32)

    def _ensure_g_r_shape(self, num_envs: int) -> None:
        if self.g_r.shape == (num_envs,):
            return
        self.g_r = torch.zeros(num_envs, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def update_from_transitions(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        rew = rewards.to(device=self.device, dtype=torch.float32)
        dn = dones.to(device=self.device, dtype=torch.float32)
        if rew.ndim == 1:
            rew = rew.unsqueeze(0)
            dn = dn.unsqueeze(0)
        if rew.numel() == 0:
            return
        self._ensure_g_r_shape(int(rew.shape[-1]))
        done = torch.clamp(dn, min=0.0, max=1.0)
        for step in range(rew.shape[0]):
            self.g_r.mul_(self.gamma * (1.0 - done[step])).add_(rew[step])
            self.g_r_max.copy_(torch.maximum(self.g_r_max, self.g_r.abs().max()))
            self.rms.update(self.g_r)

    def get_denominator(self) -> torch.Tensor:
        return torch.maximum(
            torch.sqrt(self.rms.var + self.eps),
            self.g_r_max / max(self.g_max, self.eps),
        ).squeeze()

    def get_scale(self) -> torch.Tensor:
        """Return detached scalar multiplier ``1 / denominator`` (exact match to normalize())."""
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


class PolyakUpdater:
    """Zero-sync fused ``_foreach_lerp_`` target updater for parameters (+ optional BN buffers)."""

    def __init__(
        self,
        target: nn.Module,
        source: nn.Module,
        *,
        sync_bn_buffers: bool = True,
    ):
        self._tgt_params = [p.data for p in target.parameters()]
        self._src_params = [p.data for p in source.parameters()]
        self._tgt_bufs: list[torch.Tensor] = []
        self._src_bufs: list[torch.Tensor] = []
        if sync_bn_buffers:
            for (tn, tb), (sn, sb) in zip(
                target.named_buffers(), source.named_buffers(), strict=True
            ):
                assert tn == sn
                if "running_mean" in tn or "running_var" in tn:
                    self._tgt_bufs.append(tb)
                    self._src_bufs.append(sb)

    @torch.no_grad()
    def step(self, tau: float) -> None:
        if self._tgt_params:
            torch._foreach_lerp_(self._tgt_params, self._src_params, float(tau))
        if self._tgt_bufs:
            torch._foreach_copy_(self._tgt_bufs, self._src_bufs)
