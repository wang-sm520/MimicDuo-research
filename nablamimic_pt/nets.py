"""Exact NablaMimic v0.2.0 Actor, Privileged Critic, Precision, TD(lambda), & JAX Checkpoint Bridge.

Matches third_party/NablaMimic/src/nablamimic/nets.py 1:1:
  - SuperMimicActor:
      enc: 680 -> 2048 -> 1024 -> 512 -> 256 -> 32 + tanh (ELU, orthogonal init gain=sqrt(2))
      dec: 968 -> 2048 -> 1024 -> 512 -> 256 -> 29        (ELU, orthogonal init gain=sqrt(2), out_scale=0.01)
      NO LayerNorm, NO final tanh.
  - PrivilegedCritic:
      net: 825 -> 256 -> 128 -> 1 (ELU, orthogonal init gain=sqrt(2), NO LayerNorm)
      cnorm: running mean / var updated via EMA (0.99 / 0.01) AFTER critic step on post-transition cobs.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from .motion import CRITIC_DIM, G1_NU, GOAL_ANC_DIM, GOAL_REF_DIM, HIST_DIM, MotionLibGPU

ACTOR_HIDDEN: tuple[int, ...] = (2048, 1024, 512, 256)
ACTOR_LATENT: int = 32
CRITIC_HIDDEN: tuple[int, ...] = (256, 128)


@dataclass(frozen=True)
class PrecisionConfig:
    mode: str = "bf16"  # "fp32" | "tf32" | "bf16"

    @property
    def amp_dtype(self) -> torch.dtype | None:
        if self.mode == "bf16":
            return torch.bfloat16
        return None

    @property
    def buf_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.mode == "bf16" else torch.float32

    def configure_cuda(self) -> None:
        if self.mode not in ("fp32", "tf32", "bf16"):
            raise ValueError(f"Unsupported precision mode: {self.mode}")
        allow_tf32 = self.mode in ("tf32", "bf16")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    def autocast(self, device_type: str = "cuda"):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.amp.autocast(device_type=device_type, dtype=self.amp_dtype)


def _make_elu_mlp(sizes: Sequence[int], out_scale: float = 1.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    n_lin = len(sizes) - 1
    for i in range(n_lin):
        lin = nn.Linear(int(sizes[i]), int(sizes[i + 1]))
        gain = math.sqrt(2.0) * (out_scale if i == n_lin - 1 else 1.0)
        nn.init.orthogonal_(lin.weight, gain=gain)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < n_lin - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def _mlp_linear_layers(seq: nn.Sequential) -> list[nn.Linear]:
    return [m for m in seq if isinstance(m, nn.Linear)]


class SuperMimicActor(nn.Module):
    """Exact SuperMimic encoder-decoder actor (--anchor-to-decoder)."""

    def __init__(
        self,
        hidden: Sequence[int] = ACTOR_HIDDEN,
        latent: int = ACTOR_LATENT,
        goal_ref_dim: int = GOAL_REF_DIM,
        hist_dim: int = HIST_DIM,
        anchor_dim: int = GOAL_ANC_DIM,
        action_dim: int = G1_NU,
    ):
        super().__init__()
        self.hidden = tuple(int(h) for h in hidden)
        self.latent = int(latent)
        self.goal_ref_dim = int(goal_ref_dim)
        self.hist_dim = int(hist_dim)
        self.anchor_dim = int(anchor_dim)
        self.action_dim = int(action_dim)

        self.enc = _make_elu_mlp([self.goal_ref_dim, *self.hidden, self.latent], out_scale=1.0)
        self.dec = _make_elu_mlp(
            [self.latent + self.hist_dim + self.anchor_dim, *self.hidden, self.action_dim],
            out_scale=0.01,
        )
        # Optionally compiled callables (set via compile_blocks); keep nn.Sequential intact for state_dict!
        self._enc_fn = self.enc
        self._dec_fn = self.dec

    def compile_blocks(self, enabled: bool = True) -> None:
        if not enabled:
            self._enc_fn = self.enc
            self._dec_fn = self.dec
            return
        # Disable Triton's internal CUDA graphs so outer explicit CUDA graphs never conflict!
        opts = {"triton.cudagraphs": False}
        self._enc_fn = torch.compile(self.enc, dynamic=False, options=opts)
        self._dec_fn = torch.compile(self.dec, dynamic=False, options=opts)

    def encode(self, goal_ref: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self._enc_fn(goal_ref))

    def decode(self, z: torch.Tensor, hist_flat: torch.Tensor, anchor6: torch.Tensor) -> torch.Tensor:
        return self._dec_fn(torch.cat([z, hist_flat, anchor6], dim=-1))

    def forward(self, hist_flat: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = self.encode(goal[..., : self.goal_ref_dim])
        return self.decode(z, hist_flat, goal[..., self.goal_ref_dim :])

    @torch.no_grad()
    def encode_all_frames_into(
        self,
        lib: MotionLibGPU,
        z_out: torch.Tensor,
        *,
        chunk_size: int = 65536,
        amp_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Unique-frame encoder hoisting: encode all F motion frames once into z_out[F, latent].

        Static loop bounds and fixed-address tensors -> 100% CUDA-graph capturable, saves
        ~16% FLOPs & 1.43 GB scattered gathers vs per-window (z_cont, z_rst), and feeds collector too.
        """
        n_frames = lib.n_frames
        ctx = (
            torch.amp.autocast(device_type=z_out.device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        fut = lib.future_offsets
        last = lib.last
        gfeat = lib.goal_feat_bf16 if amp_dtype == torch.bfloat16 else lib.goal_feat
        # Static-chunk loop over frame indices (no host-device sync)
        for off in range(0, n_frames, chunk_size):
            end = min(off + chunk_size, n_frames)
            f_idx = torch.arange(off, end, dtype=torch.long, device=z_out.device)
            idx = torch.minimum(f_idx.unsqueeze(1) + fut.unsqueeze(0), last[f_idx].unsqueeze(1))
            gref = gfeat[idx].reshape(end - off, self.goal_ref_dim)
            with ctx:
                z_chunk = self.encode(gref)
            z_out[off:end].copy_(z_chunk)
        return z_out

    def to_jax_dict(self) -> dict[str, Any]:
        """Export to exact official NablaMimic JAX checkpoint dict format."""
        enc_list = [
            (lin.weight.detach().cpu().float().numpy().T.copy(), lin.bias.detach().cpu().float().numpy().copy())
            for lin in _mlp_linear_layers(self.enc)
        ]
        dec_list = [
            (lin.weight.detach().cpu().float().numpy().T.copy(), lin.bias.detach().cpu().float().numpy().copy())
            for lin in _mlp_linear_layers(self.dec)
        ]
        return {
            "enc": enc_list,
            "dec": dec_list,
            "anchor_dec": np.zeros((self.anchor_dim,), dtype=np.float32),
        }

    @torch.no_grad()
    def from_jax_dict_(self, d: dict[str, Any]) -> None:
        """Load weights in-place from an official NablaMimic JAX checkpoint dict."""
        enc_layers = _mlp_linear_layers(self.enc)
        dec_layers = _mlp_linear_layers(self.dec)
        assert len(d["enc"]) == len(enc_layers), f"enc depth mismatch: {len(d['enc'])} vs {len(enc_layers)}"
        assert len(d["dec"]) == len(dec_layers), f"dec depth mismatch: {len(d['dec'])} vs {len(dec_layers)}"
        for lin, (w_np, b_np) in zip(enc_layers, d["enc"]):
            lin.weight.copy_(torch.as_tensor(np.asarray(w_np, dtype=np.float32).T, device=lin.weight.device))
            lin.bias.copy_(torch.as_tensor(np.asarray(b_np, dtype=np.float32), device=lin.bias.device))
        for lin, (w_np, b_np) in zip(dec_layers, d["dec"]):
            lin.weight.copy_(torch.as_tensor(np.asarray(w_np, dtype=np.float32).T, device=lin.weight.device))
            lin.bias.copy_(torch.as_tensor(np.asarray(b_np, dtype=np.float32), device=lin.bias.device))


class PrivilegedCritic(nn.Module):
    """Exact NablaMimic privileged critic (825 -> 256 -> 128 -> 1, ELU) + EMA cnorm."""

    def __init__(
        self,
        critic_dim: int = CRITIC_DIM,
        hidden: Sequence[int] = CRITIC_HIDDEN,
    ):
        super().__init__()
        self.critic_dim = int(critic_dim)
        self.hidden = tuple(int(h) for h in hidden)
        self.net = _make_elu_mlp([self.critic_dim, *self.hidden, 1], out_scale=1.0)
        self.register_buffer("cnorm_mean", torch.zeros(self.critic_dim, dtype=torch.float32))
        self.register_buffer("cnorm_var", torch.ones(self.critic_dim, dtype=torch.float32))
        self._net_fn = self.net

    def compile_blocks(self, enabled: bool = True) -> None:
        if not enabled:
            self._net_fn = self.net
            return
        self._net_fn = torch.compile(self.net, dynamic=False, options={"triton.cudagraphs": False})

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Exact nets.normalize(cnorm, x) in FP32."""
        return ((x - self.cnorm_mean) * torch.rsqrt(self.cnorm_var + 1e-5)).clamp(-10.0, 10.0)

    def forward_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Apply critic MLP to already-normalized input (for pre-norm BF16 critic loop)."""
        return self._net_fn(x_norm).squeeze(-1)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.forward_normalized(self.normalize(x_raw))

    @torch.no_grad()
    def update_cnorm_from_moments_(self, mean_batch: torch.Tensor, sq_batch: torch.Tensor) -> None:
        """Exact train.py stats_step EMA 0.99/0.01 update (in-place, zero-sync, graph-capturable)."""
        var_batch = (sq_batch - mean_batch * mean_batch).clamp_min(1e-6)
        self.cnorm_mean.mul_(0.99).add_(mean_batch, alpha=0.01)
        self.cnorm_var.mul_(0.99).add_(var_batch, alpha=0.01)

    def to_jax_dict(self) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
        """Export (critic_layers, (cnorm_mean, cnorm_var)) matching official NablaMimic JAX format."""
        layers = [
            (lin.weight.detach().cpu().float().numpy().T.copy(), lin.bias.detach().cpu().float().numpy().copy())
            for lin in _mlp_linear_layers(self.net)
        ]
        cnorm = (
            self.cnorm_mean.detach().cpu().float().numpy().copy(),
            self.cnorm_var.detach().cpu().float().numpy().copy(),
        )
        return layers, cnorm

    @torch.no_grad()
    def from_jax_dict_(
        self,
        layers_list: list[tuple[np.ndarray, np.ndarray]],
        cnorm: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        net_layers = _mlp_linear_layers(self.net)
        assert len(layers_list) == len(net_layers)
        for lin, (w_np, b_np) in zip(net_layers, layers_list):
            lin.weight.copy_(torch.as_tensor(np.asarray(w_np, dtype=np.float32).T, device=lin.weight.device))
            lin.bias.copy_(torch.as_tensor(np.asarray(b_np, dtype=np.float32), device=lin.bias.device))
        if cnorm is not None:
            self.cnorm_mean.copy_(torch.as_tensor(np.asarray(cnorm[0], dtype=np.float32), device=self.cnorm_mean.device))
            self.cnorm_var.copy_(torch.as_tensor(np.asarray(cnorm[1], dtype=np.float32), device=self.cnorm_var.device))


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    """Toggle requires_grad on every parameter of module (skipping dW GEMMs during BPTT rollout)."""
    for p in module.parameters():
        p.requires_grad_(enabled)


def alloc_persistent_grads(params: Sequence[nn.Parameter]) -> list[torch.Tensor]:
    """Ensure every parameter has a persistent .grad buffer (required for CUDA Graph capture)."""
    grads: list[torch.Tensor] = []
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        grads.append(p.grad)
    return grads


@torch.no_grad()
def td_lambda_scan(
    r: torch.Tensor,
    term: torch.Tensor,
    done: torch.Tensor,
    v2: torch.Tensor,
    gamma: float,
    lam: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact reverse TD(lambda) scan in FP32 matching third_party/NablaMimic/src/nablamimic/nets.py.

    r, term, done, v2: shape (H, W). v2 is value of the pre-reset next state.
    """
    H = r.shape[0]
    td_tgt = torch.empty_like(r) if out is None else out
    g_next = v2[-1]
    not_term = (~term).to(r.dtype)
    one_m_lam = 1.0 - lam
    for t in range(H - 1, -1, -1):
        v2_t = v2[t]
        boot = one_m_lam * v2_t + lam * torch.where(done[t], v2_t, g_next)
        g_next = r[t] + gamma * not_term[t] * boot
        td_tgt[t].copy_(g_next)
    return td_tgt


@torch.no_grad()
def clip_grads_dual_(
    grads: list[torch.Tensor],
    max_norm: float = 1.0,
    elem_clip: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync dual gradient clipping: global L2 norm -> 1.0, then element-wise [-0.1, 0.1].

    Matches optax.chain(optax.clip_by_global_norm(1.0), optax.clip(0.1)).
    If total_norm is non-finite, zeroes all gradients safely without host sync.
    Returns (total_norm, found_inf_f32).
    """
    norms = torch._foreach_norm(grads)
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    finite = torch.isfinite(total_norm)
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    safe_coef = torch.where(finite, clip_coef, torch.zeros_like(clip_coef))
    torch._foreach_mul_(grads, safe_coef)
    if elem_clip > 0.0:
        torch._foreach_clamp_min_(grads, -elem_clip)
        torch._foreach_clamp_max_(grads, elem_clip)
    return total_norm, (~finite).to(torch.float32)


@torch.no_grad()
def clip_grads_norm_(
    grads: list[torch.Tensor],
    max_norm: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync global L2 norm clipping (for critic, matching optax.clip_by_global_norm(1.0))."""
    return clip_grads_dual_(grads, max_norm=max_norm, elem_clip=0.0)


def warmup_cosine_lr_scale(
    opt_step: float,
    warmup_opt_steps: float,
    decay_opt_steps: float,
    decay_to: float,
) -> float:
    """Exact optax warmup_cosine_decay_schedule scale factor in [0, 1]."""
    if decay_opt_steps <= 0:
        return 1.0
    if warmup_opt_steps > 0 and opt_step < warmup_opt_steps:
        return float(opt_step) / float(warmup_opt_steps)
    denom = max(float(decay_opt_steps - warmup_opt_steps), 1.0)
    prog = min(max(float(opt_step - warmup_opt_steps) / denom, 0.0), 1.0)
    return decay_to + (1.0 - decay_to) * 0.5 * (1.0 + math.cos(math.pi * prog))
