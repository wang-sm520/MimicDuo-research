"""FlashSAC/GSAC G1 Motion-Tracking Actor, Critic, Temperature, and Differentiable G1 Task.

Provides:
- ``FlashSACActor``: Faithful UniLab 1.8.0 FlashSAC actor with Zeta-repeat exploration
  and deterministic ``sample_with_eps`` for exact Sobolev target differentiation.
- ``FlashSACDoubleCritic``: Faithful UniLab 1.8.0 C51 (or scalar) double critic with
  ``forward_values_per_member`` so both ensemble members' action gradients are obtained
  in a single forward and single ``create_graph=True`` backward pass.
- ``FlashSACTemperature``: Learnable entropy temperature.
- ``G1TrackingTask``: Exact NablaMimic G1 40-clip LAFAN1 tracking task (obs, reward,
  termination, DR, resets) implemented with 100% differentiable PyTorch operations matched
  to ``G1CudaSim`` (``q[:, 3:7]`` in ``xyzw``, ``kin.xquat_wxyz`` in ``wxyz``,
  ``kin.cvel`` = ``[ang_w, lin_origin_w]``).
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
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

from .layers import (
    EnsembleBlock,
    EnsembleCategoricalValue,
    EnsembleEmbedder,
    EnsembleScalarValue,
    EnsembleUnitRMSNorm,
    FlashSACBlock,
    FlashSACEmbedder,
    NormalTanhPolicy,
    RowRenormalizer,
    UnitLinear,
    UnitRMSNorm,
    apply_activation,
    fused_explore_step,
    make_unit_norm,
)
from .startup_align import hybrid_squash_fwd

GSAC_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NABLA_DIR = GSAC_ROOT / "third_party" / "NablaMimic"
DEFAULT_BAKED_NABLA = GSAC_ROOT / "baked" / "g1_supermimic.bin"

# Exact NablaMimic / BeyondMimic G1 tracking constants
BM_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
ANCHOR_BODY = "torso_link"
ANCHOR_K = BM_BODIES.index(ANCHOR_BODY)  # 7
DT = 0.02
PROPRIO_DIM = 93
GOAL_FRAME_DIM = 68
GOAL_FRAME_DIM_73 = 73
ANCHOR_DIM = 9
ANCHOR_ORI_DIM = 6
ROOT_ERR_DIM = 4
XI_DIM = 33
OMEGA = 10.0 * 2.0 * math.pi
Q0_MAP = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "elbow": 0.6,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "shoulder_pitch": 0.2,
}
REW_STD = {
    "body_pos": 0.3,
    "body_ori": 0.4,
    "body_lin_vel": 1.0,
    "body_ang_vel": 3.14,
    "root_pos": 0.3,
    "root_ori": 0.4,
}
REW_W = {
    "body_pos": 1.0,
    "body_ori": 1.0,
    "body_lin_vel": 1.0,
    "body_ang_vel": 1.0,
    "root_pos": 0.5,
    "root_ori": 0.5,
    "action_rate": -0.1,
    "joint_limit": -2.0,
}
REW_TERMS = tuple(REW_W.keys())
MAX_REWARD = DT * (
    REW_W["body_pos"]
    + REW_W["body_ori"]
    + REW_W["body_lin_vel"]
    + REW_W["body_ang_vel"]
    + REW_W["root_pos"]
    + REW_W["root_ori"]
)  # 0.10
NOISE_LIM = {
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "ang_vel": 0.2,
    "gravity": 0.05,
}
OBS_SCALE = {"joint_vel": 1.0 / 5.0, "ang_vel": 1.0 / 2.0}


# ---------------------------------------------------------------------------
# FlashSAC / GSAC Networks
# ---------------------------------------------------------------------------


def _normalize_int_tuple(val: int | Sequence[int] | str | None) -> tuple[int, ...]:
    if val is None:
        return ()
    if isinstance(val, int):
        return (int(val),) if int(val) > 0 else ()
    if isinstance(val, str):
        return tuple(int(tok.strip()) for tok in val.split(",") if tok.strip() and int(tok.strip()) > 0)
    return tuple(int(v) for v in val if int(v) > 0)


class GoalBottleneckEncoder(nn.Module):
    """Sagittal-equivariant goal-compression bottleneck: RMSNorm -> SiLU MLP -> tanh(z).

    When ``emb_norm_type="rms"`` and every hidden width / ``enc_dim`` is even, pairing with
    ``FlatSymProjector`` (``swap_map`` on hidden & latent ``z``) yields exact single-pass
    sagittal equivariance: ``z(P_goal g) = S_z z(g)`` with zero 2x forward overhead.
    """

    def __init__(
        self,
        goal_dim: int,
        hidden_dims: Sequence[int],
        enc_dim: int,
        *,
        emb_norm_type: str = "rms",
        norm_type: str = "ln",
        act: str = "silu",
    ):
        super().__init__()
        self.goal_dim = int(goal_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.enc_dim = int(enc_dim)
        self.emb_norm_type = str(emb_norm_type)
        self.norm_type = str(norm_type)
        self.act = str(act)

        self.in_norm = make_unit_norm(self.goal_dim, norm_type=self.emb_norm_type)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        d_prev = self.goal_dim
        for h_d in self.hidden_dims:
            self.layers.append(UnitLinear(d_prev, h_d))
            self.norms.append(make_unit_norm(h_d, norm_type=self.norm_type))
            d_prev = h_d
        self.out_w = UnitLinear(d_prev, self.enc_dim)
        self.out_bias = nn.Parameter(torch.zeros(self.enc_dim))

    def forward(self, x_goal: torch.Tensor, training: bool = True) -> torch.Tensor:
        h = self.in_norm(x_goal, training=training)
        for lin, norm in zip(self.layers, self.norms, strict=True):
            h = apply_activation(norm(lin(h), training=training), self.act)
        z_pre = self.out_w(h) + self.out_bias.to(h.dtype)
        return torch.tanh(z_pre.float()).to(h.dtype)


class PyramidLayer(nn.Module):
    """Feedforward pyramid decoder layer: UnitLinear -> UnitNorm -> Activation."""

    def __init__(self, input_dim: int, output_dim: int, norm_type: str = "ln", act: str = "silu"):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.act = str(act)
        self.w = UnitLinear(self.input_dim, self.output_dim)
        self.norm = make_unit_norm(self.output_dim, norm_type=norm_type)

    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        return apply_activation(self.norm(self.w(x), training=training), self.act)


class FlashSACActor(nn.Module):
    """Faithful UniLab 1.8.0 FlashSAC Actor with optional GoalBottleneck & Pyramid/Wide Trunk.

    Backwards compatible: when ``goal_enc_dim == 0`` and ``hidden_dims is None``, parameter
    layout and ``state_dict`` keys are 100% identical to original ``FlashSACActor``.
    """

    zeta_cdf: torch.Tensor
    _noise: torch.Tensor
    _repeat_count: torch.Tensor
    _repeat_target: torch.Tensor
    _rng_counter: torch.Tensor

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        *,
        norm_type: str = "bn",
        emb_norm_type: str | None = None,
        act: str = "relu",
        noise_zeta_mu: float = 2.0,
        noise_zeta_max: int = 16,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        mean_scale: float = 0.25,
        std_bias_init: float = 0.4,
        goal_dim: int = 0,
        goal_enc_dim: int = 0,
        goal_enc_hidden: int | Sequence[int] | str = 256,
        goal_skip_dim: int = 0,
        hidden_dims: Sequence[int] | str | None = None,
        action_head_beta: float = 0.0,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.norm_type = norm_type
        self.emb_norm_type = norm_type if emb_norm_type is None else str(emb_norm_type)
        self.act = act
        self.action_head_beta = float(action_head_beta)
        if not (0.0 <= self.action_head_beta <= 1.0):
            raise ValueError(f"action_head_beta must be in [0, 1], got {self.action_head_beta}")

        # Build submodules directly on target `device` so nn.init.orthogonal_ runs on GPU (~5x faster startup!)
        _target_dev = torch.device(device)
        with torch.device(_target_dev):
            # Optional Goal-Encoder Bottleneck: splits aobs = [proprio_part, goal_part]
            # Optional direct goal skip (`goal_skip_dim > 0`): feeds leading goal frames directly alongside z!
            self.goal_enc_dim = int(goal_enc_dim)
            if self.goal_enc_dim > 0:
                self.goal_dim = int(goal_dim)
                assert 0 < self.goal_dim < self.input_dim, (
                    f"goal_dim={self.goal_dim} must satisfy 0 < goal_dim < input_dim ({self.input_dim}) "
                    f"when goal_enc_dim={self.goal_enc_dim}"
                )
                self.prop_dim = self.input_dim - self.goal_dim
                self.goal_skip_dim = int(goal_skip_dim)
                assert 0 <= self.goal_skip_dim <= self.goal_dim, (
                    f"goal_skip_dim={self.goal_skip_dim} must be in [0, goal_dim={self.goal_dim}]"
                )
                self.direct_dim = self.prop_dim + self.goal_skip_dim
                self.goal_enc_hidden = _normalize_int_tuple(goal_enc_hidden)
                self.goal_enc: GoalBottleneckEncoder | None = GoalBottleneckEncoder(
                    goal_dim=self.goal_dim,
                    hidden_dims=self.goal_enc_hidden,
                    enc_dim=self.goal_enc_dim,
                    emb_norm_type=self.emb_norm_type,
                    norm_type=norm_type,
                    act=act,
                )
                self.trunk_in_dim = self.direct_dim + self.goal_enc_dim
            else:
                self.goal_dim = 0
                self.goal_skip_dim = 0
                self.goal_enc_hidden = ()
                self.prop_dim = self.input_dim
                self.direct_dim = self.input_dim
                self.goal_enc = None
                self.trunk_in_dim = self.input_dim

            # Trunk: classic SimBa ResNet OR Asymmetric Pyramid MLP (e.g. [2048, 1024, 512, 256])
            hd_tuple = _normalize_int_tuple(hidden_dims) if hidden_dims is not None else ()
            if hd_tuple:
                self.is_pyramid = True
                self.hidden_dims: tuple[int, ...] | None = hd_tuple
                self.hidden_dim = int(hd_tuple[0])
                self.out_hidden_dim = int(hd_tuple[-1])
                self.embedder = FlashSACEmbedder(self.trunk_in_dim, self.hidden_dim, norm_type=self.emb_norm_type)
                self.emb_act_norm: nn.Module | None = make_unit_norm(self.hidden_dim, norm_type=norm_type)
                self.encoder = nn.ModuleList([])
                self.pyramid: nn.ModuleList | None = nn.ModuleList(
                    [
                        PyramidLayer(hd_tuple[i], hd_tuple[i + 1], norm_type=norm_type, act=act)
                        for i in range(len(hd_tuple) - 1)
                    ]
                )
            else:
                self.is_pyramid = False
                self.hidden_dims = None
                self.hidden_dim = int(hidden_dim)
                self.out_hidden_dim = int(hidden_dim)
                self.embedder = FlashSACEmbedder(self.trunk_in_dim, self.hidden_dim, norm_type=self.emb_norm_type)
                self.emb_act_norm = None
                self.encoder = nn.ModuleList(
                    [FlashSACBlock(self.hidden_dim, norm_type=norm_type, act=act) for _ in range(num_blocks)]
                )
                self.pyramid = None

            self.post_norm = UnitRMSNorm(self.out_hidden_dim)
            self.predictor = NormalTanhPolicy(
                hidden_dim=self.out_hidden_dim,
                action_dim=action_dim,
                log_std_min=log_std_min,
                log_std_max=log_std_max,
                mean_scale=mean_scale,
                std_bias_init=std_bias_init,
            )

            self.noise_zeta_mu = float(noise_zeta_mu)
            self.noise_zeta_max = int(noise_zeta_max)
            ns = torch.arange(1, self.noise_zeta_max + 1, dtype=torch.float32)
            pmf = ns.pow(-self.noise_zeta_mu)
            self.register_buffer("zeta_cdf", torch.cumsum(pmf / pmf.sum(), dim=0))
            self.register_buffer("_noise", torch.zeros(0), persistent=False)
            self.register_buffer("_repeat_count", torch.zeros(0, dtype=torch.int32), persistent=False)
            self.register_buffer("_repeat_target", torch.zeros(0, dtype=torch.int32), persistent=False)
            self.register_buffer("_rng_counter", torch.zeros(1, dtype=torch.int64), persistent=False)
        self._rng_seed: int = 0
        self._weight_sync_cache: tuple[int, list[torch.Tensor], list[torch.Tensor]] | None = None
        self._renormalizer: RowRenormalizer | None = None

        self.to(device)
        self.rebuild_renormalizer()
        self.normalize_parameters()

    def arch_config(self) -> dict[str, Any]:
        """Return self-describing architecture metadata for checkpoint ``cfg`` / export."""
        return {
            "norm_type": self.norm_type,
            "emb_norm_type": self.emb_norm_type,
            "actor_act": self.act,
            "actor_input_dim": self.input_dim,
            "actor_num_blocks": len(self.encoder),
            "actor_hidden": self.hidden_dim,
            "actor_hidden_dims": list(self.hidden_dims) if self.hidden_dims is not None else None,
            "goal_dim": self.goal_dim,
            "goal_enc_dim": self.goal_enc_dim,
            "goal_enc_hidden": list(self.goal_enc_hidden),
            "goal_skip_dim": self.goal_skip_dim,
            "actor_mean_scale": float(self.predictor.mean_scale),
            "log_std_min": float(self.predictor.log_std_min),
            "log_std_max": float(self.predictor.log_std_max),
            "action_head_beta": float(self.action_head_beta),
            "noise_zeta_mu": self.noise_zeta_mu,
            "noise_zeta_max": self.noise_zeta_max,
        }

    @classmethod
    def from_checkpoint(
        cls,
        state_dict: Mapping[str, torch.Tensor],
        *,
        cfg: Mapping[str, Any] | None = None,
        cargs: Mapping[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> "FlashSACActor":
        """Reconstruct and load any FlashSACActor (SimBa, Wide, GoalBottleneck, Pyramid) from state_dict."""
        cfg_m = cfg or {}
        args_m = cargs or {}

        trunk_in_dim = int(state_dict["embedder.w.w.weight"].shape[1])
        d0 = int(state_dict["embedder.w.w.weight"].shape[0])
        action_dim = int(state_dict["predictor.mean_bias"].shape[0])

        # Auto-infer GoalBottleneckEncoder directly from state_dict keys
        if "goal_enc.in_norm.weight" in state_dict:
            goal_dim = int(state_dict["goal_enc.in_norm.weight"].shape[0])
            goal_enc_dim = int(state_dict["goal_enc.out_bias"].shape[0])
            ge_ids = sorted(
                {
                    int(k.split(".")[2])
                    for k in state_dict.keys()
                    if k.startswith("goal_enc.layers.") and k.split(".")[2].isdigit()
                }
            )
            goal_enc_hidden: tuple[int, ...] = tuple(
                int(state_dict[f"goal_enc.layers.{i}.w.weight"].shape[0]) for i in ge_ids
            )
            goal_skip_dim = int(cfg_m.get("goal_skip_dim", 0))
            input_dim = trunk_in_dim - goal_enc_dim - goal_skip_dim + goal_dim
        else:
            goal_dim = 0
            goal_enc_dim = 0
            goal_enc_hidden = ()
            goal_skip_dim = 0
            input_dim = trunk_in_dim

        # Auto-infer Pyramid vs SimBa trunk directly from state_dict keys
        if "emb_act_norm.weight" in state_dict:
            pyr_ids = sorted(
                {
                    int(k.split(".")[1])
                    for k in state_dict.keys()
                    if k.startswith("pyramid.") and k.split(".")[1].isdigit()
                }
            )
            hidden_dims: tuple[int, ...] | None = (d0,) + tuple(
                int(state_dict[f"pyramid.{i}.w.w.weight"].shape[0]) for i in pyr_ids
            )
            num_blocks = 0
        else:
            hidden_dims = None
            block_ids = {
                int(k.split(".")[1])
                for k in state_dict.keys()
                if k.startswith("encoder.") and k.split(".")[1].isdigit()
            }
            num_blocks = (max(block_ids) + 1) if block_ids else int(
                cfg_m.get("actor_num_blocks", args_m.get("actor_blocks", 2))
            )

        norm_type = str(cfg_m.get("norm_type", "ln"))
        emb_norm = "rms" if "embedder.norm.bias" not in state_dict else norm_type
        algo = str(cfg_m.get("algo", "symsapo"))
        act_fn = str(cfg_m.get("actor_act", "auto"))
        if act_fn == "auto":
            act_fn = "silu" if algo in ("gsac", "symsapo", "sapo") else "relu"

        actor = cls(
            num_blocks=num_blocks,
            input_dim=input_dim,
            hidden_dim=d0,
            action_dim=action_dim,
            norm_type=norm_type,
            emb_norm_type=emb_norm,
            act=act_fn,
            noise_zeta_mu=float(cfg_m.get("noise_zeta_mu", 2.0)),
            noise_zeta_max=int(cfg_m.get("noise_zeta_max", 16)),
            log_std_min=float(cfg_m.get("log_std_min", args_m.get("log_std_min", -5.0))),
            log_std_max=float(cfg_m.get("log_std_max", args_m.get("log_std_max", 0.5))),
            mean_scale=float(cfg_m.get("actor_mean_scale", args_m.get("actor_mean_scale", 0.25))),
            goal_dim=goal_dim,
            goal_enc_dim=goal_enc_dim,
            goal_enc_hidden=goal_enc_hidden,
            goal_skip_dim=goal_skip_dim,
            hidden_dims=hidden_dims,
            action_head_beta=float(cfg_m.get("action_head_beta", args_m.get("action_head_beta", 0.0))),
            device=device,
        ).to(device)
        actor.load_state_dict(state_dict, strict=True)
        return actor

    def rebuild_renormalizer(self) -> None:
        self._renormalizer = RowRenormalizer(self)

    def normalize_parameters(self) -> None:
        if self._renormalizer is not None:
            self._renormalizer()
            return
        with torch.no_grad():
            for child in self.modules():
                if child is self:
                    continue
                fn = getattr(child, "normalize_parameters", None)
                if callable(fn):
                    fn()

    def _encode_trunk(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        if self.goal_enc is not None:
            x_direct = observations[..., : self.direct_dim]
            x_goal = observations[..., self.prop_dim :]
            z = self.goal_enc(x_goal, training=training)
            x = torch.cat((x_direct, z), dim=-1)
        else:
            x = observations
        x = self.embedder(x, training=training)
        if self.is_pyramid:
            assert self.emb_act_norm is not None and self.pyramid is not None
            x = apply_activation(self.emb_act_norm(x, training=training), self.act)
            for layer in self.pyramid:
                x = layer(x, training=training)
        else:
            for block in self.encoder:
                x = block(x, training=training)
        return cast(torch.Tensor, x)

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(torch.Tensor, self.post_norm(self._encode_trunk(observations, training)))

    def get_mean_and_std(
        self, observations: torch.Tensor, training: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self._encode(observations, training=training)
        return self.predictor.get_mean_and_std(encoded)

    def _apply_head_squash(
        self, raw: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply exact odd policy head squash `f_beta(u) = (1 - beta) * tanh(u) + beta * u`."""
        b = self.action_head_beta
        if b == 0.0:
            if out is None:
                return torch.tanh(raw)
            if raw.dtype == out.dtype:
                torch.tanh(raw, out=out)
            else:
                out.copy_(torch.tanh(raw).to(out.dtype))
            return out
        if b == 1.0:
            if out is None:
                return raw
            out.copy_(raw if raw.dtype == out.dtype else raw.to(out.dtype))
            return out
        rf = raw.float()
        res = (1.0 - b) * torch.tanh(rf) + b * rf
        if out is None:
            return res.to(raw.dtype)
        out.copy_(res if res.dtype == out.dtype else res.to(out.dtype))
        return out

    def _sample_from_encoded(
        self, encoded: torch.Tensor, eps: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.action_head_beta == 0.0:
            if eps is None:
                return self.predictor(encoded)
            return self.predictor.sample_with_eps(encoded, eps)
        mean, log_std = self.predictor.get_mean_and_log_std(encoded)
        mean_f = mean.float()
        log_std_f = log_std.float()
        std_f = torch.exp(log_std_f)
        eps_f = torch.randn_like(mean_f, dtype=torch.float32) if eps is None else eps.float()
        raw_action = mean_f + std_f * eps_f
        action, ldj = hybrid_squash_fwd(raw_action, self.action_head_beta)
        log_prob = (
            -0.5 * (eps_f * eps_f + math.log(2.0 * math.pi))
            - log_std_f
            - ldj
        ).sum(dim=-1)
        info = {"log_prob": log_prob, "mean": mean_f, "std": std_f}
        if eps is not None:
            info["raw_action"] = raw_action
        return action, info

    def sample_with_eps(
        self,
        observations: torch.Tensor,
        eps: torch.Tensor,
        *,
        training: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Deterministic reparameterized sampling given fixed ``eps`` (for Sobolev targets)."""
        encoded = self._encode(observations, training=training)
        return self._sample_from_encoded(encoded, eps)

    def forward(
        self, observations: torch.Tensor, training: bool = True
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = self._encode(observations, training=training)
        return self._sample_from_encoded(encoded)

    def forward_prefix(
        self, observations: torch.Tensor, *, training: bool, output_rows: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Joint-batch trunk (BN over all rows) and policy head on ``[:output_rows]``."""
        trunk = self._encode_trunk(observations, training=training)
        encoded = self.post_norm(trunk[:output_rows])
        return self._sample_from_encoded(encoded)

    def seed_exploration(self, seed: int) -> None:
        self._rng_seed = int(seed) & 0x7FFFFFFF
        self._rng_counter.zero_()

    def prepare_exploration_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        target_device = device if device is not None else self.zeta_cdf.device
        self._ensure_exploration_state(int(batch_size), self.action_dim, target_device, dtype)
        self.reset_exploration_state()

    def reset_exploration_state(self) -> None:
        self._noise.zero_()
        self._repeat_count.zero_()
        self._repeat_target.zero_()

    def _ensure_exploration_state(
        self, batch_size: int, action_dim: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        if (
            self._noise.shape == (batch_size, action_dim)
            and self._noise.device == device
            and self._noise.dtype == dtype
            and self._repeat_count.shape == (batch_size,)
            and self._repeat_count.device == device
            and self._repeat_target.shape == (batch_size,)
            and self._repeat_target.device == device
            and self._rng_counter.device == device
        ):
            return
        self._noise = torch.zeros(batch_size, action_dim, device=device, dtype=dtype)
        self._repeat_count = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self._repeat_target = torch.zeros(batch_size, device=device, dtype=torch.int32)
        self._rng_counter = torch.zeros(1, device=device, dtype=torch.int64)

    def _sample_repeat_targets(self, batch_size: int, device: torch.device) -> torch.Tensor:
        draws = torch.rand(batch_size, device=device)
        cdf = self.zeta_cdf.to(device)
        return (
            torch.searchsorted(cdf, draws).to(torch.int32).add_(1).clamp_(max=self.noise_zeta_max)
        )

    @torch.no_grad()
    def explore_in_place(
        self,
        obs: torch.Tensor,
        out_action: torch.Tensor,
        dones: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Branchless, fixed-address, CUDA-graph-capturable Zeta-repeat exploration."""
        if use_amp and obs.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                mean, std = self.get_mean_and_std(obs, training=False)
        else:
            mean, std = self.get_mean_and_std(obs, training=False)

        if deterministic:
            mean_out = mean if mean.dtype == out_action.dtype else mean.to(out_action.dtype)
            self._apply_head_squash(mean_out, out=out_action)
            return out_action

        batch_size, action_dim = mean.shape
        self._ensure_exploration_state(batch_size, action_dim, out_action.device, torch.float32)

        dones_dev = (
            dones.to(device=out_action.device)
            if dones is not None and dones.device != out_action.device
            else dones
        )
        if self.action_head_beta == 0.0 and fused_explore_step(
            mean=mean.contiguous(),
            std=std.contiguous(),
            dones=dones_dev,
            zeta_cdf=self.zeta_cdf,
            noise=self._noise,
            repeat_count=self._repeat_count,
            repeat_target=self._repeat_target,
            rng_counter=self._rng_counter,
            out_action=out_action,
            seed=self._rng_seed,
        ):
            return out_action

        if dones_dev is None:
            done_mask = torch.zeros(batch_size, device=out_action.device, dtype=torch.bool)
        elif dones_dev.dtype == torch.bool:
            done_mask = dones_dev.reshape(-1)
        else:
            done_mask = dones_dev.reshape(-1) > 0.5

        reinit = done_mask | (self._repeat_count <= 0) | (self._repeat_count >= self._repeat_target)
        new_noise = torch.randn(
            batch_size, action_dim, device=out_action.device, dtype=torch.float32
        )
        new_target = self._sample_repeat_targets(batch_size, out_action.device)
        self._noise.copy_(torch.where(reinit.unsqueeze(-1), new_noise, self._noise))
        self._repeat_target.copy_(torch.where(reinit, new_target, self._repeat_target))
        self._repeat_count.copy_(
            torch.where(reinit, torch.ones_like(self._repeat_count), self._repeat_count + 1)
        )
        pre_action = mean.float() + std.float() * self._noise
        self._apply_head_squash(pre_action, out=out_action)
        return out_action

    @torch.no_grad()
    def explore(
        self,
        obs: torch.Tensor,
        dones: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        out = torch.empty((obs.shape[0], self.action_dim), device=obs.device, dtype=torch.float32)
        return self.explore_in_place(obs, out, dones=dones, deterministic=deterministic)

    @torch.no_grad()
    def sync_rollout_actor_from(self, source: "FlashSACActor") -> None:
        source_id = id(source)
        cache = self._weight_sync_cache
        if cache is None or cache[0] != source_id:
            dst_t: list[torch.Tensor] = []
            src_t: list[torch.Tensor] = []
            for dp, sp in zip(self.parameters(), source.parameters(), strict=True):
                dst_t.append(dp.data)
                src_t.append(sp.data)
            for (dn, db), (sn, sb) in zip(
                self.named_buffers(), source.named_buffers(), strict=True
            ):
                assert dn == sn
                if dn in ("_noise", "_repeat_count", "_repeat_target", "_rng_counter"):
                    continue
                dst_t.append(db)
                src_t.append(sb)
            cache = (source_id, dst_t, src_t)
            self._weight_sync_cache = cache
        torch._foreach_copy_(cache[1], cache[2])

    def build_rollout_copy(self) -> "FlashSACActor":
        rollout = copy.deepcopy(self)
        rollout.eval()
        for p in rollout.parameters():
            p.requires_grad_(False)
        rollout._weight_sync_cache = None
        return rollout


class GoalBottleneckActor(FlashSACActor):
    """Sagittal-equivariant Goal-Bottleneck Actor (SimBa ResNet or Pyramid MLP decoder)."""

    def __init__(
        self,
        input_dim: int,
        goal_dim: int,
        action_dim: int,
        *,
        goal_enc_dim: int = 64,
        goal_enc_hidden: int | Sequence[int] | str = (512, 256),
        num_blocks: int = 2,
        hidden_dim: int = 768,
        hidden_dims: Sequence[int] | str | None = None,
        norm_type: str = "ln",
        emb_norm_type: str = "rms",
        act: str = "silu",
        noise_zeta_mu: float = 2.0,
        noise_zeta_max: int = 16,
        log_std_min: float = -5.0,
        log_std_max: float = 0.5,
        mean_scale: float = 0.25,
        std_bias_init: float = 0.0,
        device: str | torch.device = "cpu",
    ):
        super().__init__(
            num_blocks=num_blocks,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            action_dim=action_dim,
            norm_type=norm_type,
            emb_norm_type=emb_norm_type,
            act=act,
            noise_zeta_mu=noise_zeta_mu,
            noise_zeta_max=noise_zeta_max,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            mean_scale=mean_scale,
            std_bias_init=std_bias_init,
            goal_dim=goal_dim,
            goal_enc_dim=goal_enc_dim,
            goal_enc_hidden=goal_enc_hidden,
            goal_skip_dim=goal_skip_dim,
            hidden_dims=hidden_dims,
            action_head_beta=float(cfg_m.get("action_head_beta", args_m.get("action_head_beta", 0.0))),
            device=device,
        )


class FlashSACDoubleCritic(nn.Module):
    """Faithful UniLab 1.8.0 FlashSAC Double Critic (C51, HL-Gauss, or Scalar Huber/MSE)."""

    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        *,
        num_bins: int = 101,
        min_v: float = -5.0,
        max_v: float = 5.0,
        num_qs: int = 2,
        norm_type: str = "bn",
        emb_norm_type: str | None = None,
        act: str = "relu",
        critic_type: str = "c51",
        critic_dist: str = "c51",
        zero_init_head: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.num_qs = int(num_qs)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.norm_type = norm_type
        self.emb_norm_type = norm_type if emb_norm_type is None else str(emb_norm_type)
        self.act = act
        self.critic_dist = str(critic_dist)
        if self.critic_dist in ("scalar", "scalar_huber", "scalar_mse"):
            critic_type = "scalar"
        self.critic_type = str(critic_type)
        self.zero_init_head = bool(zero_init_head)

        _target_dev = torch.device(device)
        with torch.device(_target_dev):
            self.embedder = EnsembleEmbedder(num_qs, input_dim, hidden_dim, norm_type=self.emb_norm_type)
            self.encoder = nn.ModuleList(
                [
                    EnsembleBlock(num_qs, hidden_dim, norm_type=norm_type, act=act)
                    for _ in range(num_blocks)
                ]
            )
            self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
            if self.critic_type == "c51":
                self.predictor: nn.Module = EnsembleCategoricalValue(
                    num_ensemble=num_qs,
                    hidden_dim=hidden_dim,
                    num_bins=num_bins,
                    min_v=min_v,
                    max_v=max_v,
                    dist_type=self.critic_dist,
                    zero_init=self.zero_init_head,
                )
            elif self.critic_type == "scalar":
                self.predictor = EnsembleScalarValue(num_ensemble=num_qs, hidden_dim=hidden_dim)
                if self.zero_init_head:
                    with torch.no_grad():
                        self.predictor.value_w.weight.zero_()
                        self.predictor.value_bias.zero_()
                    self.predictor.value_w._skip_renorm = True  # type: ignore[attr-defined]
            else:
                raise ValueError(f"Unsupported critic_type {self.critic_type!r}; expected 'c51' or 'scalar'")

        self._renormalizer: RowRenormalizer | None = None
        self.to(device)
        self.rebuild_renormalizer()
        self.normalize_parameters()

    def rebuild_renormalizer(self) -> None:
        self._renormalizer = RowRenormalizer(self)

    def normalize_parameters(self) -> None:
        if self._renormalizer is not None:
            self._renormalizer()
            return
        with torch.no_grad():
            for child in self.modules():
                if child is self:
                    continue
                fn = getattr(child, "normalize_parameters", None)
                if callable(fn):
                    fn()

    def _encode_trunk_ens(self, x_ens: torch.Tensor, training: bool) -> torch.Tensor:
        x = self.embedder(x_ens, training=training)
        for block in self.encoder:
            x = block(x, training=training)
        return cast(torch.Tensor, x)

    def _encode_trunk(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> torch.Tensor:
        x = torch.cat((observations, actions), dim=-1)
        x_ens = x.unsqueeze(0).expand(self.num_qs, -1, -1)
        return self._encode_trunk_ens(x_ens, training=training)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.post_norm(self._encode_trunk(observations, actions, training=training))
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(x))

    def forward_slice(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool,
        start_row: int,
        end_row: int,
        return_values: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Run joint-batch trunk (BN over all rows) and predict C51 on ``[start_row:end_row]``."""
        assert self.critic_type == "c51"
        x = self._encode_trunk(observations, actions, training=training)
        x = self.post_norm(x[:, start_row:end_row, :])
        pred = cast(EnsembleCategoricalValue, self.predictor)
        logits = pred.forward_logits(x).float()
        log_probs = F.log_softmax(logits, dim=-1)
        if not return_values:
            return None, log_probs
        probs = log_probs.exp()
        support = pred.support.float().view(1, 1, -1)
        values = torch.sum(probs * support, dim=-1)
        return values, log_probs

    def forward_values(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Compute expected Q values ``[E, B]`` (smooth & twice-differentiable)."""
        x = self.post_norm(self._encode_trunk(observations, actions, training=training))
        return cast(torch.Tensor, cast(Any, self.predictor).forward_values(x))

    def forward_values_per_member(
        self,
        observations: torch.Tensor,
        actions_ens: torch.Tensor,
        *,
        training: bool = False,
    ) -> torch.Tensor:
        """Compute expected Q values ``[E, B]`` with per-member action inputs ``[E, B, D_a]``.

        Because member ``e`` depends ONLY on ``actions_ens[e]``, a single call to
        ``autograd.grad(q_vals.sum(), actions_ens, create_graph=True)[0]`` returns the exact
        action gradients ``[E, B, D_a]`` for all ensemble members in one forward + one backward.
        """
        obs_ens = observations.unsqueeze(0).expand(self.num_qs, -1, -1)
        x_ens = torch.cat((obs_ens, actions_ens), dim=-1)
        x = self.post_norm(self._encode_trunk_ens(x_ens, training=training))
        return cast(torch.Tensor, cast(Any, self.predictor).forward_values(x))


class FlashSACTemperature(nn.Module):
    def __init__(self, initial_value: float = 0.01):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([math.log(initial_value)], dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)


# ---------------------------------------------------------------------------
# Differentiable Quaternion & G1 Tracking Task Helpers (Exact NablaMimic Math)
# ---------------------------------------------------------------------------


def quat_norm_wxyz(q: torch.Tensor) -> torch.Tensor:
    return q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12))


def quat_inv_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_rot_wxyz(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotate 3-vector ``v`` by unit quaternion ``q = (w, x, y, z)``: ``R(q) @ v``."""
    w = q[..., 0:1]
    u = q[..., 1:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_to_mat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack((r00, r01, r02), dim=-1)
    row1 = torch.stack((r10, r11, r12), dim=-1)
    row2 = torch.stack((r20, r21, r22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def yaw_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(dim=-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def quat_angle_sq_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Squared rotation angle between unit quaternions with finite smooth grad at 0."""
    e = quat_mul_wxyz(q1, quat_inv_wxyz(q2))
    vn = torch.sqrt((e[..., 1:] ** 2).sum(dim=-1) + 1e-12)
    return (2.0 * torch.atan2(vn, torch.abs(e[..., 0]))) ** 2


def gravity_b_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Body-frame gravity ``R(q)^T @ [0, 0, -1]``."""
    w, x, y, z = q.unbind(dim=-1)
    # Third row of R(q) negated == R(q)^T @ [0, 0, -1]
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return torch.stack((gx, gy, gz), dim=-1)


def _axis_angle_to_quat_wxyz(vec: torch.Tensor) -> torch.Tensor:
    ang = torch.linalg.norm(vec, dim=-1, keepdim=True)
    axis = vec / (ang + 1e-9)
    half = 0.5 * ang
    return torch.cat((torch.cos(half), axis * torch.sin(half)), dim=-1)


def _np_rotate_inv_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )
    return np.einsum("...ji,...j->...i", r, v)


def _load_lafan1_cache(
    nablamimic_dir: Path,
    clips: list[str] | None = None,
) -> dict[str, Any]:
    """Load 40-clip LAFAN1 reference data directly from cached npz (or sibling/MuJoCo fallback)."""
    # Prefer sibling nablamimic_pt.motion if present and compatible
    try:
        from nablamimic_pt.motion import load_library as pt_load_lib  # type: ignore

        if clips is None or clips == ["all"]:
            from nablamimic_pt.motion import all_clip_names as pt_all_clips  # type: ignore

            names = pt_all_clips()
        else:
            names = list(clips)
        lib = pt_load_lib(names, bodies=BM_BODIES)
        return {
            "qpos": np.asarray(lib.qpos, dtype=np.float32),
            "qvel": np.asarray(lib.qvel, dtype=np.float32),
            "body_pos": np.asarray(lib.body_pos, dtype=np.float32),
            "body_quat": np.asarray(lib.body_quat, dtype=np.float32),
            "body_lin_vel": np.asarray(lib.body_lin_vel, dtype=np.float32),
            "body_ang_vel": np.asarray(lib.body_ang_vel, dtype=np.float32),
            "last": np.asarray(lib.last, dtype=np.int64),
            "starts": np.asarray(lib.starts, dtype=np.int64),
            "names": list(lib.names),
        }
    except Exception:
        pass

    lafan_dir = Path(os.environ.get("LAFAN1_G1_DIR") or (nablamimic_dir / "data" / "lafan1_g1"))
    cache_dir = Path(os.environ.get("MOTION_CACHE_DIR") or (nablamimic_dir / "data" / "cache"))
    tag = "50hz_" + hashlib.md5(",".join(BM_BODIES).encode()).hexdigest()[:8]

    if clips is None or clips == ["all"]:
        names = sorted(p.stem for p in lafan_dir.glob("*.csv"))
        if not names:
            # Fallback to cached npz filenames
            suffix = f"_{tag}.npz"
            names = sorted(p.name[: -len(suffix)] for p in cache_dir.glob(f"*{suffix}"))
    else:
        names = list(clips)
    assert names, f"No LAFAN1 clips found in {lafan_dir} or {cache_dir}"

    parts: list[tuple[np.ndarray, ...]] = []
    starts: list[int] = []
    last: list[np.ndarray] = []
    offset = 0
    for name in names:
        cpath = cache_dir / f"{name}_{tag}.npz"
        if cpath.exists():
            z = np.load(cpath)
            part = tuple(
                np.asarray(z[k], dtype=np.float32)
                for k in ("qpos", "qvel", "body_pos", "body_quat", "body_lin_vel", "body_ang_vel")
            )
        else:
            # Build cache via third_party/NablaMimic/src/nablamimic/motion.py (pure MuJoCo/NumPy)
            nm_src = str(nablamimic_dir / "src")
            if nm_src not in sys.path:
                sys.path.insert(0, nm_src)
            from nablamimic import motion as nm_motion  # type: ignore

            lib = nm_motion.load_library([name], bodies=BM_BODIES)
            part = (
                np.asarray(lib.qpos, dtype=np.float32),
                np.asarray(lib.qvel, dtype=np.float32),
                np.asarray(lib.body_pos, dtype=np.float32),
                np.asarray(lib.body_quat, dtype=np.float32),
                np.asarray(lib.body_lin_vel, dtype=np.float32),
                np.asarray(lib.body_ang_vel, dtype=np.float32),
            )
        n_f = int(part[0].shape[0])
        parts.append(part)
        starts.append(offset)
        last.append(np.full(n_f, offset + n_f - 1, dtype=np.int64))
        offset += n_f

    return {
        "qpos": np.concatenate([p[0] for p in parts], axis=0).astype(np.float32),
        "qvel": np.concatenate([p[1] for p in parts], axis=0).astype(np.float32),
        "body_pos": np.concatenate([p[2] for p in parts], axis=0).astype(np.float32),
        "body_quat": np.concatenate([p[3] for p in parts], axis=0).astype(np.float32),
        "body_lin_vel": np.concatenate([p[4] for p in parts], axis=0).astype(np.float32),
        "body_ang_vel": np.concatenate([p[5] for p in parts], axis=0).astype(np.float32),
        "last": np.concatenate(last, axis=0),
        "starts": np.asarray(starts, dtype=np.int64),
        "names": names,
    }


def _extract_mjlab_g1_constants(nablamimic_dir: Path, baked_path: Path | None = None) -> dict[str, np.ndarray]:
    """Extract exact mjlab G1 joint/actuator/body constants matching NablaMimic TrackingEnv.

    Falls back to reading directly from ``baked/g1_nablamimic.bin`` via ``nablamimic_pt.motion``
    so remote hosts need zero MuJoCo XML or NablaMimic source dependencies.
    """
    try:
        from nablamimic_pt.motion import G1RobotConst

        bp = baked_path or DEFAULT_BAKED_NABLA
        if Path(bp).exists():
            rc = G1RobotConst(device="cpu", model_path=bp)
            return {
                "q0": rc.q0.numpy().astype(np.float32),
                "action_scale": rc.action_scale.numpy().astype(np.float32),
                "ctrl_lo": rc.ctrl_lo.numpy().astype(np.float32),
                "ctrl_hi": rc.ctrl_hi.numpy().astype(np.float32),
                "soft_lo": rc.soft_lo.numpy().astype(np.float32),
                "soft_hi": rc.soft_hi.numpy().astype(np.float32),
                "bm_link_ids": np.array([2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31], dtype=np.int64),
                "torso_link_id": np.array(17, dtype=np.int64),
            }
    except Exception:
        pass

    nm_src = str(nablamimic_dir / "src")
    if nm_src not in sys.path:
        sys.path.insert(0, nm_src)
    from nablamimic import robot as nm_robot  # type: ignore

    scene = (
        Path(os.environ.get("MENAGERIE_DIR") or (nablamimic_dir / "third_party" / "mujoco_menagerie"))
        / "unitree_g1"
        / "scene_mjx.xml"
    )
    m = nm_robot.build(scene)
    kp = np.empty(m.nu, dtype=np.float64)
    for i in range(m.nu):
        dof = m.jnt_dofadr[m.actuator_trnid[i, 0]]
        kp[i] = m.dof_armature[dof] * (OMEGA**2)
    nm_robot.widen_ctrlrange(m, kp)

    jnames = [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)]
    q0 = np.zeros(m.nu, dtype=np.float32)
    for i, name in enumerate(jnames):
        for k, v in Q0_MAP.items():
            if k in name:
                q0[i] = float(v)
    effort = np.array([m.jnt_actfrcrange[m.actuator_trnid[i, 0], 1] for i in range(m.nu)], dtype=np.float64)
    action_scale = (0.25 * effort / kp).astype(np.float32)
    ctrl_lo = m.actuator_ctrlrange[:, 0].astype(np.float32)
    ctrl_hi = m.actuator_ctrlrange[:, 1].astype(np.float32)
    jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(m.nu)], dtype=np.float64)
    mid = jr.mean(axis=1)
    half = 0.5 * (jr[:, 1] - jr[:, 0]) * 0.9
    soft_lo = (mid - half).astype(np.float32)
    soft_hi = (mid + half).astype(np.float32)

    # G1Cuda 32-link layout: link = mj_body_id + 1 (since link 0=world, 1=vtrans, 2..31=mj 1..30)
    bm_link_ids = np.array([m.body(n).id + 1 for n in BM_BODIES], dtype=np.int64)
    torso_link_id = int(m.body(ANCHOR_BODY).id + 1)
    return {
        "q0": q0,
        "action_scale": action_scale,
        "ctrl_lo": ctrl_lo,
        "ctrl_hi": ctrl_hi,
        "soft_lo": soft_lo,
        "soft_hi": soft_hi,
        "bm_link_ids": bm_link_ids,
        "torso_link_id": np.array(torso_link_id, dtype=np.int64),
    }


def _compute_goal_features_np(
    ref_qpos: np.ndarray, ref_qvel: np.ndarray, q0: np.ndarray
) -> np.ndarray:
    q = ref_qpos[:, 3:7]  # wxyz
    grav = _np_rotate_inv_wxyz(q, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    qy = np.stack([np.cos(0.5 * yaw), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(0.5 * yaw)], axis=-1)
    lin_h = _np_rotate_inv_wxyz(qy, ref_qvel[:, :3])
    return np.concatenate(
        [
            ref_qpos[:, 7:] - q0[None, :],
            ref_qvel[:, 6:] * OBS_SCALE["joint_vel"],
            grav,
            ref_qvel[:, 3:6] * OBS_SCALE["ang_vel"],
            lin_h,
            ref_qpos[:, 2:3],
        ],
        axis=1,
    ).astype(np.float32)


if _HAS_TRITON:

    @triton.jit
    def _fill_sparse_goal_73d_kernel(
        FRAME_ptr,        # [B] int32
        REF_LAST_ptr,     # [F] int32
        REF_BONES_ptr,    # [F, 71] fp16/fp32 (used when IS_BONES)
        REF_QPOS_ptr,     # [F, 36] fp32 wxyz (used when not IS_BONES)
        REF_QVEL_ptr,     # [F, 35] fp32 [v_w(3), w_b(3), qd(29)] (used when not IS_BONES)
        GOAL_OFFSETS_ptr, # [GOAL_STEPS] int32
        Q0_ptr,           # [29] fp32
        OUT_ptr,          # [B, OUT_STRIDE] bf16 or fp32
        OUT_STRIDE: tl.constexpr,
        OUT_GREF_OFF: tl.constexpr,
        GOAL_STEPS: tl.constexpr,
        IS_BONES: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Fused single-launch 73D future goal kernel:
        [dp3=H_t(p_k-p_f), rot6d=col6d(H_t R_k), v_local3, 0.5*w_local3, q_k-q0, 0.2*qd_k].
        Matches eval_bones_unified._NablaStyleBaseAdapter._compute_goal_ref_73d to <1e-6!
        """
        b = tl.program_id(0).to(tl.int64)
        f0 = tl.load(FRAME_ptr + b)
        flast = tl.load(REF_LAST_ptr + f0.to(tl.int64))

        # Current frame f0 root pos & heading inverse H_t = R_yaw(R_f0)^T
        if IS_BONES:
            r0 = f0.to(tl.int64) * 71
            pfx = tl.load(REF_BONES_ptr + r0 + 0).to(tl.float32)
            pfy = tl.load(REF_BONES_ptr + r0 + 1).to(tl.float32)
            pfz = tl.load(REF_BONES_ptr + r0 + 2).to(tl.float32)
            fw = tl.load(REF_BONES_ptr + r0 + 3).to(tl.float32)
            fx = tl.load(REF_BONES_ptr + r0 + 4).to(tl.float32)
            fy = tl.load(REF_BONES_ptr + r0 + 5).to(tl.float32)
            fz = tl.load(REF_BONES_ptr + r0 + 6).to(tl.float32)
        else:
            r0 = f0.to(tl.int64) * 36
            pfx = tl.load(REF_QPOS_ptr + r0 + 0).to(tl.float32)
            pfy = tl.load(REF_QPOS_ptr + r0 + 1).to(tl.float32)
            pfz = tl.load(REF_QPOS_ptr + r0 + 2).to(tl.float32)
            fw = tl.load(REF_QPOS_ptr + r0 + 3).to(tl.float32)
            fx = tl.load(REF_QPOS_ptr + r0 + 4).to(tl.float32)
            fy = tl.load(REF_QPOS_ptr + r0 + 5).to(tl.float32)
            fz = tl.load(REF_QPOS_ptr + r0 + 6).to(tl.float32)

        inv_fn = tl.extra.cuda.libdevice.rsqrt(tl.maximum(fw * fw + fx * fx + fy * fy + fz * fz, 1e-12))
        fw = fw * inv_fn
        fx = fx * inv_fn
        fy = fy * inv_fn
        fz = fz * inv_fn
        h_fx = 1.0 - 2.0 * (fy * fy + fz * fz)
        h_fy = 2.0 * (fx * fy + fw * fz)
        inv_hn = tl.extra.cuda.libdevice.rsqrt(h_fx * h_fx + h_fy * h_fy + 1.0e-9)
        ch = h_fx * inv_hn
        sh = h_fy * inv_hn

        offs = tl.arange(0, 128)
        m73 = offs < 73
        j_idx = tl.where(offs < 44, offs - 15, offs - 44)
        m_q = (offs >= 15) & (offs < 44)
        m_qd = (offs >= 44) & (offs < 73)
        q0_v = tl.load(Q0_ptr + j_idx, mask=m_q, other=0.0).to(tl.float32)

        base_out = b * OUT_STRIDE + OUT_GREF_OFF
        for g in tl.static_range(0, GOAL_STEPS):
            off_g = tl.load(GOAL_OFFSETS_ptr + g)
            fg = tl.minimum(f0 + off_g, flast).to(tl.int64)
            dst_off = base_out + g * 73

            if IS_BONES:
                rk = fg * 71
                pkx = tl.load(REF_BONES_ptr + rk + 0).to(tl.float32)
                pky = tl.load(REF_BONES_ptr + rk + 1).to(tl.float32)
                pkz = tl.load(REF_BONES_ptr + rk + 2).to(tl.float32)
                qw = tl.load(REF_BONES_ptr + rk + 3).to(tl.float32)
                qx = tl.load(REF_BONES_ptr + rk + 4).to(tl.float32)
                qy = tl.load(REF_BONES_ptr + rk + 5).to(tl.float32)
                qz = tl.load(REF_BONES_ptr + rk + 6).to(tl.float32)
                vx = tl.load(REF_BONES_ptr + rk + 36).to(tl.float32)
                vy = tl.load(REF_BONES_ptr + rk + 37).to(tl.float32)
                vz = tl.load(REF_BONES_ptr + rk + 38).to(tl.float32)
                wx = tl.load(REF_BONES_ptr + rk + 39).to(tl.float32)
                wy = tl.load(REF_BONES_ptr + rk + 40).to(tl.float32)
                wz = tl.load(REF_BONES_ptr + rk + 41).to(tl.float32)
                qj = tl.load(REF_BONES_ptr + rk + 7 + j_idx, mask=m_q, other=0.0).to(tl.float32)
                qd = tl.load(REF_BONES_ptr + rk + 42 + j_idx, mask=m_qd, other=0.0).to(tl.float32)
            else:
                rk_q = fg * 36
                rk_v = fg * 35
                pkx = tl.load(REF_QPOS_ptr + rk_q + 0).to(tl.float32)
                pky = tl.load(REF_QPOS_ptr + rk_q + 1).to(tl.float32)
                pkz = tl.load(REF_QPOS_ptr + rk_q + 2).to(tl.float32)
                qw = tl.load(REF_QPOS_ptr + rk_q + 3).to(tl.float32)
                qx = tl.load(REF_QPOS_ptr + rk_q + 4).to(tl.float32)
                qy = tl.load(REF_QPOS_ptr + rk_q + 5).to(tl.float32)
                qz = tl.load(REF_QPOS_ptr + rk_q + 6).to(tl.float32)
                vx = tl.load(REF_QVEL_ptr + rk_v + 0).to(tl.float32)
                vy = tl.load(REF_QVEL_ptr + rk_v + 1).to(tl.float32)
                vz = tl.load(REF_QVEL_ptr + rk_v + 2).to(tl.float32)
                wx = tl.load(REF_QVEL_ptr + rk_v + 3).to(tl.float32)
                wy = tl.load(REF_QVEL_ptr + rk_v + 4).to(tl.float32)
                wz = tl.load(REF_QVEL_ptr + rk_v + 5).to(tl.float32)
                qj = tl.load(REF_QPOS_ptr + rk_q + 7 + j_idx, mask=m_q, other=0.0).to(tl.float32)
                qd = tl.load(REF_QVEL_ptr + rk_v + 6 + j_idx, mask=m_qd, other=0.0).to(tl.float32)

            inv_kn = tl.extra.cuda.libdevice.rsqrt(tl.maximum(qw * qw + qx * qx + qy * qy + qz * qz, 1e-12))
            qw = qw * inv_kn
            qx = qx * inv_kn
            qy = qy * inv_kn
            qz = qz * inv_kn

            dx = pkx - pfx
            dy = pky - pfy
            dz = pkz - pfz
            dp0 = ch * dx + sh * dy
            dp1 = -sh * dx + ch * dy
            dp2 = dz

            r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
            r10 = 2.0 * (qx * qy + qw * qz)
            r20 = 2.0 * (qx * qz - qw * qy)
            r01 = 2.0 * (qx * qy - qw * qz)
            r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            r21 = 2.0 * (qy * qz + qw * qx)
            m00 = ch * r00 + sh * r10
            m10 = -sh * r00 + ch * r10
            m20 = r20
            m01 = ch * r01 + sh * r11
            m11 = -sh * r01 + ch * r11
            m21 = r21

            tvx = 2.0 * ((-qy) * vz - (-qz) * vy)
            tvy = 2.0 * ((-qz) * vx - (-qx) * vz)
            tvz = 2.0 * ((-qx) * vy - (-qy) * vx)
            vlx = vx + qw * tvx + ((-qy) * tvz - (-qz) * tvy)
            vly = vy + qw * tvy + ((-qz) * tvx - (-qx) * tvz)
            vlz = vz + qw * tvz + ((-qx) * tvy - (-qy) * tvx)

            if IS_BONES:
                twx = 2.0 * ((-qy) * wz - (-qz) * wy)
                twy = 2.0 * ((-qz) * wx - (-qx) * wz)
                twz = 2.0 * ((-qx) * wy - (-qy) * wx)
                wlx = 0.5 * (wx + qw * twx + ((-qy) * twz - (-qz) * twy))
                wly = 0.5 * (wy + qw * twy + ((-qz) * twx - (-qx) * twz))
                wlz = 0.5 * (wz + qw * twz + ((-qx) * twy - (-qy) * twx))
            else:
                wlx = 0.5 * wx
                wly = 0.5 * wy
                wlz = 0.5 * wz

            val = tl.where(m_q, qj - q0_v, qd * 0.2)
            val = tl.where(offs == 0, dp0, val)
            val = tl.where(offs == 1, dp1, val)
            val = tl.where(offs == 2, dp2, val)
            val = tl.where(offs == 3, m00, val)
            val = tl.where(offs == 4, m10, val)
            val = tl.where(offs == 5, m20, val)
            val = tl.where(offs == 6, m01, val)
            val = tl.where(offs == 7, m11, val)
            val = tl.where(offs == 8, m21, val)
            val = tl.where(offs == 9, vlx, val)
            val = tl.where(offs == 10, vly, val)
            val = tl.where(offs == 11, vlz, val)
            val = tl.where(offs == 12, wlx, val)
            val = tl.where(offs == 13, wly, val)
            val = tl.where(offs == 14, wlz, val)

            if OUT_BF16:
                tl.store(OUT_ptr + dst_off + offs, val.to(tl.bfloat16), mask=m73)
            else:
                tl.store(OUT_ptr + dst_off + offs, val, mask=m73)


@torch.no_grad()
def compute_goal_73d_torch(
    frame_i32: torch.Tensor,
    ref_last_i32: torch.Tensor,
    goal_offsets_i32: torch.Tensor,
    q0: torch.Tensor,
    *,
    bones_ref: torch.Tensor | None = None,
    ref_qpos: torch.Tensor | None = None,
    ref_qvel: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for 73D future goal frames (CPU/CUDA, FP32)."""
    f0 = frame_i32.long()
    flast = ref_last_i32[f0].long()
    idx = torch.minimum(f0.unsqueeze(-1) + goal_offsets_i32.long().unsqueeze(0), flast.unsqueeze(-1))
    B, K = idx.shape
    if bones_ref is not None:
        r0 = bones_ref[f0].float()
        rk = bones_ref[idx.reshape(-1)].float().reshape(B, K, 71)
        p_f = r0[:, 0:3]
        q_f = quat_norm_wxyz(r0[:, 3:7])
        p_k = rk[..., 0:3]
        q_k = quat_norm_wxyz(rk[..., 3:7])
        v_k = rk[..., 36:39]
        w_k_w = rk[..., 39:42]
        jpos_k = rk[..., 7:36]
        jvel_k = rk[..., 42:71]
        R_k = quat_to_mat_wxyz(q_k)
        Rt_k = R_k.transpose(-1, -2)
        v_loc = torch.matmul(Rt_k, v_k.unsqueeze(-1)).squeeze(-1)
        w_loc = torch.matmul(Rt_k, w_k_w.unsqueeze(-1)).squeeze(-1) * OBS_SCALE["ang_vel"]
    else:
        assert ref_qpos is not None and ref_qvel is not None
        r0 = ref_qpos[f0].float()
        rk_q = ref_qpos[idx.reshape(-1)].float().reshape(B, K, 36)
        rk_v = ref_qvel[idx.reshape(-1)].float().reshape(B, K, 35)
        p_f = r0[:, 0:3]
        q_f = quat_norm_wxyz(r0[:, 3:7])
        p_k = rk_q[..., 0:3]
        q_k = quat_norm_wxyz(rk_q[..., 3:7])
        v_k = rk_v[..., 0:3]
        w_loc = rk_v[..., 3:6] * OBS_SCALE["ang_vel"]
        jpos_k = rk_q[..., 7:36]
        jvel_k = rk_v[..., 6:35]
        R_k = quat_to_mat_wxyz(q_k)
        Rt_k = R_k.transpose(-1, -2)
        v_loc = torch.matmul(Rt_k, v_k.unsqueeze(-1)).squeeze(-1)

    R_f = quat_to_mat_wxyz(q_f)
    fx, fy = R_f[:, 0, 0], R_f[:, 1, 0]
    inv_n = torch.rsqrt(fx * fx + fy * fy + 1.0e-9)
    ch, sh = fx * inv_n, fy * inv_n
    z0 = torch.zeros_like(ch)
    o1 = torch.ones_like(ch)
    H_t = torch.stack((ch, sh, z0, -sh, ch, z0, z0, z0, o1), dim=-1).reshape(B, 1, 3, 3)

    dp3 = torch.matmul(H_t, (p_k - p_f.unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
    R_rel = torch.matmul(H_t, R_k)
    rot6d = torch.cat((R_rel[..., :, 0], R_rel[..., :, 1]), dim=-1)
    feat = torch.cat(
        (dp3, rot6d, v_loc, w_loc, jpos_k - q0.view(1, 1, 29), jvel_k * OBS_SCALE["joint_vel"]),
        dim=-1,
    )
    return feat.reshape(B, K * GOAL_FRAME_DIM_73)


@torch.no_grad()
def fill_sparse_goal_73d_inplace(
    frame_i32: torch.Tensor,
    ref_last_i32: torch.Tensor,
    goal_offsets_i32: torch.Tensor,
    q0: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    out_gref_off: int = 0,
    bones_ref: torch.Tensor | None = None,
    ref_qpos: torch.Tensor | None = None,
    ref_qvel: torch.Tensor | None = None,
) -> None:
    """Single-launch CUDA-Graph-safe Triton kernel filling 73D future goals (<25 us for W=2048, K=8!)."""
    f_i32 = frame_i32 if frame_i32.dtype == torch.int32 else frame_i32.to(torch.int32)
    b = int(f_i32.shape[0])
    g_steps = int(goal_offsets_i32.shape[0])
    if _HAS_TRITON and out_buf.is_cuda and out_buf.dtype in (torch.bfloat16, torch.float32) and out_buf.is_contiguous():
        is_bones = bones_ref is not None
        out_bf16 = out_buf.dtype == torch.bfloat16
        dummy = bones_ref if is_bones else ref_qpos
        assert dummy is not None
        _fill_sparse_goal_73d_kernel[(b,)](
            f_i32,
            ref_last_i32,
            bones_ref if is_bones else dummy,
            ref_qpos if (not is_bones and ref_qpos is not None) else dummy,
            ref_qvel if (not is_bones and ref_qvel is not None) else dummy,
            goal_offsets_i32,
            q0,
            out_buf,
            OUT_STRIDE=int(out_buf.shape[1]),
            OUT_GREF_OFF=int(out_gref_off),
            GOAL_STEPS=g_steps,
            IS_BONES=is_bones,
            OUT_BF16=out_bf16,
            num_warps=2,
        )
        return
    feat = compute_goal_73d_torch(
        f_i32,
        ref_last_i32,
        goal_offsets_i32,
        q0,
        bones_ref=bones_ref,
        ref_qpos=ref_qpos,
        ref_qvel=ref_qvel,
    )
    out_buf[:, out_gref_off : out_gref_off + g_steps * GOAL_FRAME_DIM_73].copy_(feat.to(out_buf.dtype))


class G1TrackingTask:
    """Differentiable PyTorch G1 40-clip LAFAN1 Tracking Task matched to NablaMimic & G1Cuda.

    All physical observation and reward computations are 100% differentiable w.r.t.
    ``(q_xyzw, v, xpos, xquat_wxyz, cvel, action_nm, prev_a_nm)`` for exact GSAC Sobolev
    target gradients through ``G1CudaSim``.
    """

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda:0",
        nablamimic_dir: str | Path = DEFAULT_NABLA_DIR,
        clips: list[str] | None = None,
        bones_pt: str | Path | None = None,
        goal_steps: int = 4,
        goal_offsets: Sequence[int] | str | None = None,
        residual_action: bool = True,
        action_range: float = 2.0,
        action_rate_space: str = "setpoint",
        smooth_reset_action_rate: bool = True,
        term_height: float = 0.25,
        term_tilt: float = 0.8,
        term_penalty: tuple[float, float, float] | None = (2.0, 0.08, 0.10),
        max_episode_steps: int = 500,
        actor_obs_mode: str = "full",
        obs_hist: int = 1,
        use_mberr: bool = False,
        ori_mode: str = "full6d",
        baked_path: str | Path | None = None,
        anchor_pelvis: bool = False,
        obs_ori_hist: bool = False,
        goal_rel_pos_full6d: bool = False,
        use_pi_body: bool = False,
        async_ref_h2d: bool = False,
    ):
        self.device = torch.device(device)
        self.nablamimic_dir = Path(nablamimic_dir).resolve()
        parsed_go: tuple[int, ...] | None = None
        if goal_offsets is not None:
            if isinstance(goal_offsets, str):
                toks = [t.strip() for t in goal_offsets.split(",") if t.strip()]
                parsed_go = tuple(int(t) for t in toks) if toks else None
            else:
                parsed_go = tuple(int(x) for x in goal_offsets) or None
            if parsed_go is not None and any(x < 0 for x in parsed_go):
                raise ValueError(f"goal_offsets must be non-negative integers, got {parsed_go}")
        self.goal_offsets: tuple[int, ...] | None = parsed_go
        self.goal_steps = int(len(parsed_go)) if parsed_go is not None else int(goal_steps)
        self.has_sparse_goal_offsets: bool = (
            parsed_go is not None and parsed_go != tuple(range(self.goal_steps))
        )
        self.obs_hist = max(int(obs_hist), 1)
        self.use_mberr = bool(use_mberr)
        assert ori_mode in ("full6d", "tilt_only"), f"unknown ori_mode={ori_mode}"
        self.ori_mode = str(ori_mode)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.action_rate_space = str(action_rate_space)
        self.smooth_reset_action_rate = bool(smooth_reset_action_rate)
        self.term_height = float(term_height)
        self.term_tilt = float(term_tilt)
        self.term_penalty = term_penalty
        self.max_episode_steps = int(max_episode_steps)
        assert actor_obs_mode in ("full", "deployable"), f"unknown actor_obs_mode={actor_obs_mode}"
        self.actor_obs_mode = str(actor_obs_mode)
        self.anchor_pelvis = bool(anchor_pelvis)
        self.obs_ori_hist = bool(obs_ori_hist)
        self.goal_rel_pos_full6d = bool(goal_rel_pos_full6d)
        self.use_pi_body = bool(use_pi_body)
        self.pi_body_dim = 224 if self.use_pi_body else 0
        self.hist_frame_dim = (PROPRIO_DIM + ANCHOR_ORI_DIM) if self.obs_ori_hist else PROPRIO_DIM
        self.actor_goal_frame_dim = GOAL_FRAME_DIM_73 if self.goal_rel_pos_full6d else GOAL_FRAME_DIM

        bp_opt = Path(baked_path) if baked_path is not None else None
        consts = _extract_mjlab_g1_constants(self.nablamimic_dir, baked_path=bp_opt)

        self.nu = 29
        self.action_dim = 29
        self.q0 = torch.as_tensor(consts["q0"], device=self.device, dtype=torch.float32)
        self.action_scale = torch.as_tensor(
            consts["action_scale"], device=self.device, dtype=torch.float32
        )
        self.ctrl_lo = torch.as_tensor(consts["ctrl_lo"], device=self.device, dtype=torch.float32)
        self.ctrl_hi = torch.as_tensor(consts["ctrl_hi"], device=self.device, dtype=torch.float32)
        self.soft_lo = torch.as_tensor(consts["soft_lo"], device=self.device, dtype=torch.float32)
        self.soft_hi = torch.as_tensor(consts["soft_hi"], device=self.device, dtype=torch.float32)
        self.bm_link_ids = torch.as_tensor(
            consts["bm_link_ids"], device=self.device, dtype=torch.long
        )
        self.torso_link_id = int(consts["torso_link_id"])
        self.anchor_k = 0 if self.anchor_pelvis else ANCHOR_K
        self.anchor_link_id = int(consts["bm_link_ids"][0]) if self.anchor_pelvis else self.torso_link_id

        if bones_pt is not None:
            from nablamimic_pt.bones_motion import BonesMotionLibGPU

            self.bones_lib: Any = BonesMotionLibGPU(
                bones_pt, device=self.device, q0_np=consts["q0"], async_ref_h2d=bool(async_ref_h2d)
            )
            self.is_bones = True
            self.clip_names: list[str] = self.bones_lib.names
            self.starts_np = self.bones_lib.starts_np
            self.lengths_np = self.bones_lib.lengths_np
            self.n_frames = int(self.bones_lib.n_frames)
            self.n_clips = int(self.bones_lib.n_clips)
            self.ref_last_i32 = self.bones_lib.last_i32
            self.ref_last = self.bones_lib.last_i32  # int32 alias (saves 379 MB vs int64!)
            self.ref_qpos = None
            self.ref_qpos_xyzw = None
            self.ref_qvel = None
            self.ref_body_pos = None
            self.ref_body_quat = None
            self.ref_body_lin = None
            self.ref_body_ang = None
            self.valid_frames = None
            self.ref_grav_z = None
            self.goal_feat = self.bones_lib.ref  # [F, 71] fp16/fp32 dispatched by shape[-1]==71!
            self._goal_offsets = (
                torch.tensor(self.goal_offsets, device=self.device, dtype=torch.long)
                if self.goal_offsets is not None
                else torch.arange(self.goal_steps, device=self.device, dtype=torch.long)
            )
            self.goal_offsets_i32 = self._goal_offsets.to(torch.int32).contiguous()
        else:
            self.bones_lib = None
            self.is_bones = False
            lib = _load_lafan1_cache(self.nablamimic_dir, clips=clips)

            # Reference motion tables on GPU
            self.clip_names = lib["names"]
            self.starts_np = np.asarray(lib["starts"], dtype=np.int64)
            self.lengths_np = np.asarray([lib["last"][s] - s + 1 for s in self.starts_np], dtype=np.int64)
            self.n_frames = int(lib["last"].shape[0])
            self.n_clips = int(len(self.clip_names))

            self.ref_qpos = torch.as_tensor(lib["qpos"], device=self.device, dtype=torch.float32)
            ref_qpos_xyzw = self.ref_qpos.clone()
            ref_qpos_xyzw[:, 3] = self.ref_qpos[:, 4]
            ref_qpos_xyzw[:, 4] = self.ref_qpos[:, 5]
            ref_qpos_xyzw[:, 5] = self.ref_qpos[:, 6]
            ref_qpos_xyzw[:, 6] = self.ref_qpos[:, 3]
            self.ref_qpos_xyzw = ref_qpos_xyzw.contiguous()
            self.ref_qvel = torch.as_tensor(lib["qvel"], device=self.device, dtype=torch.float32)
            self.ref_body_pos = torch.as_tensor(lib["body_pos"], device=self.device, dtype=torch.float32)
            self.ref_body_quat = torch.as_tensor(lib["body_quat"], device=self.device, dtype=torch.float32)
            self.ref_body_lin = torch.as_tensor(lib["body_lin_vel"], device=self.device, dtype=torch.float32)
            self.ref_body_ang = torch.as_tensor(lib["body_ang_vel"], device=self.device, dtype=torch.float32)
            self.ref_last = torch.as_tensor(lib["last"], device=self.device, dtype=torch.long)
            self.ref_last_i32 = self.ref_last.to(torch.int32).contiguous()
            self.valid_frames = torch.arange(self.n_frames, device=self.device) < self.ref_last
            self.ref_grav_z = gravity_b_wxyz(self.ref_qpos[:, 3:7])[:, 2].contiguous()

            goal_feat_np = _compute_goal_features_np(lib["qpos"], lib["qvel"], consts["q0"])
            self.goal_feat = torch.as_tensor(goal_feat_np, device=self.device, dtype=torch.float32)
            self._goal_offsets = (
                torch.tensor(self.goal_offsets, device=self.device, dtype=torch.long)
                if self.goal_offsets is not None
                else torch.arange(self.goal_steps, device=self.device, dtype=torch.long)
            )
            self.goal_offsets_i32 = self._goal_offsets.to(torch.int32).contiguous()

        # Proprio noise limits (Table A.1)
        self._proprio_noise_lim = torch.cat(
            [
                torch.full((self.nu,), NOISE_LIM["joint_pos"], device=self.device),
                torch.full(
                    (self.nu,), NOISE_LIM["joint_vel"] * OBS_SCALE["joint_vel"], device=self.device
                ),
                torch.full((3,), NOISE_LIM["ang_vel"] * OBS_SCALE["ang_vel"], device=self.device),
                torch.full((3,), NOISE_LIM["gravity"], device=self.device),
                torch.zeros((self.nu,), device=self.device),
            ]
        )
        self._reset_pos_lim = torch.tensor([0.05, 0.05, 0.01], device=self.device)
        self._reset_rpy_lim = torch.tensor([0.1, 0.1, 0.2], device=self.device)
        self._reset_vel_lim = torch.tensor([0.5, 0.5, 0.2, 0.52, 0.52, 0.78], device=self.device)
        self._dr_com_lim = torch.tensor([0.025, 0.05, 0.05], device=self.device)

        self._anchor_noise_lim = torch.tensor(
            [0.02, 0.02, 0.02, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], device=self.device
        )
        self._root_err_noise_lim = torch.tensor([0.01, 0.10, 0.10, 0.10], device=self.device)
        self.goal_ref_dim = self.goal_steps * GOAL_FRAME_DIM
        self.actor_goal_ref_dim = self.goal_steps * self.actor_goal_frame_dim
        self.mberr_dim = 239 if self.use_mberr else 0
        # Full Markovian actor obs:
        #   proprio_hist(H*hist_frame_dim) + anchor_rel(9) + root_err(4) + g_ref
        # Strictly deployable actor obs (matching Original NablaMimic, NO anchor_pos / root_err):
        #   legacy:       proprio_hist(H*93) + anchor_ori(6) + g_ref
        #   obs_ori_hist: proprio_ori_hist(H*99) + g_ref (exact XMimic v4 parity!)
        if self.actor_obs_mode == "deployable":
            if self.obs_ori_hist:
                self.actor_obs_dim = self.obs_hist * self.hist_frame_dim + self.pi_body_dim + self.actor_goal_ref_dim
            else:
                self.actor_obs_dim = self.obs_hist * PROPRIO_DIM + 6 + self.pi_body_dim + self.actor_goal_ref_dim
        else:
            self.actor_obs_dim = (
                self.obs_hist * self.hist_frame_dim + ANCHOR_DIM + ROOT_ERR_DIM + self.pi_body_dim + self.actor_goal_ref_dim
            )
        self.critic_obs_dim = (
            PROPRIO_DIM + ANCHOR_DIM + ROOT_ERR_DIM + self.mberr_dim + self.goal_ref_dim + XI_DIM
        )
        self.max_reward = MAX_REWARD

        # Optional sibling g1cuda.task_ops hook (kept clean if unavailable)
        self._task_ops = None
        try:
            import g1cuda.task_ops as task_ops  # type: ignore

            self._task_ops = task_ops
        except Exception:
            self._task_ops = None

    def policy_to_nm_action(self, a_tanh: torch.Tensor) -> torch.Tensor:
        """Scale FlashSAC tanh output ``a in [-1, 1]`` to NablaMimic action units."""
        return a_tanh * self.action_range

    def action_base(self, frame: torch.Tensor) -> torch.Tensor:
        if self.residual_action:
            if self.is_bones:
                next_f = torch.minimum(frame + 1, self.bones_lib.frame_last(frame))
                return self.bones_lib.decode_joints(next_f)
            next_f = torch.minimum(frame + 1, self.ref_last[frame])
            return self.ref_qpos[next_f, 7:]
        return self.q0.unsqueeze(0).expand(frame.shape[0], -1)

    def ctrl_of(self, action_nm: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """Differentiable joint setpoint ``clip(base + action_scale * action_nm, lo, hi)``."""
        sp = self.action_base(frame) + self.action_scale.unsqueeze(0) * action_nm
        return torch.clamp(sp, self.ctrl_lo.unsqueeze(0), self.ctrl_hi.unsqueeze(0))

    def action_change(
        self,
        action_nm: torch.Tensor,
        prev_a_nm: torch.Tensor,
        frame_pre: torch.Tensor,
        is_fresh: torch.Tensor,
    ) -> torch.Tensor:
        """Exact NablaMimic setpoint-space (or raw-space) action-rate difference."""
        if not (self.residual_action and self.action_rate_space == "setpoint"):
            return action_nm - prev_a_nm
        base = self.action_base(frame_pre)
        inv_scale = (1.0 / self.action_scale).unsqueeze(0)
        fresh_da = action_nm + (base - self.q0.unsqueeze(0)) * inv_scale
        cont_da = action_nm - prev_a_nm + (base - self.ref_qpos[frame_pre, 7:]) * inv_scale
        return torch.where(is_fresh.unsqueeze(-1), fresh_da, cont_da)

    def goal_ref_into(self, frame: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Gather future reference goal features ``[W, goal_steps * 68]`` directly into ``out`` (FP32 or BF16)."""
        if self.has_sparse_goal_offsets:
            from .fast_kernels import fill_sparse_goal_inplace

            fill_sparse_goal_inplace(
                frame,
                self.ref_last_i32,
                self.goal_feat,
                self.goal_offsets_i32,
                aobs_buf=out,
                a_gref_off=0,
                q0=self.q0,
            )
            return out
        if self.is_bones:
            if out.dtype == torch.bfloat16:
                self.bones_lib.materialize(frame, goal_steps=self.goal_steps, out_goal_bf16=out)
            else:
                self.bones_lib.materialize(frame, goal_steps=self.goal_steps, out_goal_f32=out)
            return out
        f_l = frame if frame.dtype == torch.long else frame.long()
        last_f = self.ref_last[f_l].unsqueeze(-1)
        idx = torch.minimum(f_l.unsqueeze(-1) + self._goal_offsets.unsqueeze(0), last_f)
        out.copy_(self.goal_feat[idx].reshape(f_l.shape[0], self.goal_ref_dim))
        return out

    def goal_ref_73d_into(
        self, frame: torch.Tensor, out: torch.Tensor, *, out_gref_off: int = 0
    ) -> torch.Tensor:
        """Gather 73D future goal features ``[W, goal_steps * 73]`` directly into ``out`` (FP32 or BF16)."""
        fill_sparse_goal_73d_inplace(
            frame,
            self.ref_last_i32,
            self.goal_offsets_i32,
            self.q0,
            out,
            out_gref_off=out_gref_off,
            bones_ref=self.bones_lib.ref if (self.is_bones and self.bones_lib is not None) else None,
            ref_qpos=None if self.is_bones else self.ref_qpos,
            ref_qvel=None if self.is_bones else self.ref_qvel,
        )
        return out

    def goal_ref_73d(self, frame: torch.Tensor) -> torch.Tensor:
        """Reference 73D future goal features ``[W, goal_steps * 73]``."""
        out = torch.empty(
            (int(frame.shape[0]), self.goal_steps * GOAL_FRAME_DIM_73),
            dtype=torch.float32,
            device=self.device,
        )
        return self.goal_ref_73d_into(frame, out, out_gref_off=0)

    def actor_goal_ref_into(
        self, frame: torch.Tensor, out: torch.Tensor, *, out_gref_off: int = 0
    ) -> torch.Tensor:
        """Gather actor future goal features (73D if goal_rel_pos_full6d else 68D) into ``out``."""
        if self.goal_rel_pos_full6d:
            return self.goal_ref_73d_into(frame, out, out_gref_off=out_gref_off)
        if out_gref_off == 0 and int(out.shape[1]) == self.goal_ref_dim:
            return self.goal_ref_into(frame, out)
        if self.has_sparse_goal_offsets:
            from .fast_kernels import fill_sparse_goal_inplace

            fill_sparse_goal_inplace(
                frame,
                self.ref_last_i32,
                self.goal_feat,
                self.goal_offsets_i32,
                aobs_buf=out,
                a_gref_off=out_gref_off,
                q0=self.q0,
            )
            return out
        dst = out[:, out_gref_off : out_gref_off + self.goal_ref_dim]
        dst.copy_(self.goal_ref(frame.long()).to(out.dtype))
        return out

    def goal_ref(self, frame: torch.Tensor) -> torch.Tensor:
        """Reference future goal features ``[W, goal_steps * 68]``."""
        if self.is_bones:
            if self.has_sparse_goal_offsets:
                out = torch.empty((frame.shape[0], self.goal_ref_dim), dtype=torch.float32, device=self.device)
                return self.goal_ref_into(frame, out)
            return self.bones_lib.goal_ref(frame, goal_steps=self.goal_steps)
        last_f = self.ref_last[frame].unsqueeze(-1)
        idx = torch.minimum(frame.unsqueeze(-1) + self._goal_offsets.unsqueeze(0), last_f)
        return self.goal_feat[idx].reshape(frame.shape[0], self.goal_ref_dim)

    def compute_obs_diff(
        self,
        q_xyzw: torch.Tensor,
        v: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        prev_a_nm: torch.Tensor,
        frame: torch.Tensor,
        friction: torch.Tensor,
        enc_bias: torch.Tensor,
        com: torch.Tensor,
        *,
        add_obs_noise: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable ``(actor_obs, critic_obs)`` from G1Cuda state + kinematics.

        Every physical component of ``actor_obs`` and ``critic_obs`` is differentiable w.r.t.
        ``(q_xyzw, v, xpos, xquat_wxyz, prev_a_nm)``.
        """
        # Root quaternion: G1Cuda q[:, 3:7] is xyzw -> convert to unit wxyz
        q_root = quat_norm_wxyz(torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1))

        # Proprioception (93D)
        proprio_clean = torch.cat(
            (
                q_xyzw[:, 7:] - self.q0.unsqueeze(0) + enc_bias,
                v[:, 6:] * OBS_SCALE["joint_vel"],
                v[:, 3:6] * OBS_SCALE["ang_vel"],
                gravity_b_wxyz(q_root),
                prev_a_nm,
            ),
            dim=-1,
        )

        # Anchor-relative reference pose in robot anchor frame (9D: pos3 + rot_col0 + rot_col1)
        ra_p = xpos[:, self.anchor_link_id, :]
        ra_q = quat_norm_wxyz(xquat_wxyz[:, self.anchor_link_id, :])
        ma_p = self.ref_body_pos[frame, self.anchor_k, :]
        ma_q = self.ref_body_quat[frame, self.anchor_k, :]
        ra_q_inv = quat_inv_wxyz(ra_q)
        anc_pos = quat_rot_wxyz(ma_p - ra_p, ra_q_inv)
        anc_rot = quat_to_mat_wxyz(quat_mul_wxyz(ra_q_inv, ma_q))
        anchor_rel = torch.cat((anc_pos, anc_rot[:, :, 0], anc_rot[:, :, 1]), dim=-1)

        # Root error (4D): [z - z_ref, yaw-frame root lin vel]
        rq_z = self.ref_qpos[frame, 2:3]
        qy_inv = quat_inv_wxyz(yaw_quat_wxyz(q_root))
        root_err = torch.cat((q_xyzw[:, 2:3] - rq_z, quat_rot_wxyz(v[:, :3], qy_inv)), dim=-1)

        # Reference future goal (goal_steps * 68D)
        g_ref = self.goal_ref(frame)

        # Normalized DR context (33D)
        xi_n = torch.cat(
            (
                ((friction - 0.75) / 0.45).unsqueeze(-1),
                enc_bias / 0.01,
                com / 0.05,
            ),
            dim=-1,
        )

        # Critic obs (clean, privileged, 100% differentiable!)
        critic_obs = torch.cat((proprio_clean, anchor_rel, root_err, g_ref, xi_n), dim=-1)

        # Actor obs (full Markovian or deployable NablaMimic-style without anchor_pos/root_err)
        if add_obs_noise:
            w = q_xyzw.shape[0]
            p_noise = (torch.rand((w, PROPRIO_DIM), device=q_xyzw.device) * 2.0 - 1.0) * self._proprio_noise_lim
            a_noise = (torch.rand((w, ANCHOR_DIM), device=q_xyzw.device) * 2.0 - 1.0) * self._anchor_noise_lim
            if self.actor_obs_mode == "deployable":
                actor_obs = torch.cat(
                    (proprio_clean + p_noise, (anchor_rel + a_noise)[:, 3:9], g_ref), dim=-1
                )
            else:
                r_noise = (torch.rand((w, ROOT_ERR_DIM), device=q_xyzw.device) * 2.0 - 1.0) * self._root_err_noise_lim
                actor_obs = torch.cat(
                    (proprio_clean + p_noise, anchor_rel + a_noise, root_err + r_noise, g_ref), dim=-1
                )
        else:
            if self.actor_obs_mode == "deployable":
                actor_obs = torch.cat((proprio_clean, anchor_rel[:, 3:9], g_ref), dim=-1)
            else:
                actor_obs = torch.cat((proprio_clean, anchor_rel, root_err, g_ref), dim=-1)

        return actor_obs, critic_obs

    def compute_pelvis_ori6d(self, q_xyzw: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """Differentiable pelvis-anchored relative rot6d [W, 6] (col-major R_pelvis^T @ R_ref_pelvis)."""
        q_root = quat_norm_wxyz(
            torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1)
        )
        if self.is_bones:
            rq_root = quat_norm_wxyz(self.bones_lib.ref[frame.long(), 3:7].float())
        else:
            rq_root = quat_norm_wxyz(self.ref_qpos[frame.long(), 3:7])
        rel = quat_mul_wxyz(quat_inv_wxyz(q_root), rq_root)
        r_mat = quat_to_mat_wxyz(rel)
        return torch.cat((r_mat[:, :, 0], r_mat[:, :, 1]), dim=-1)

    def compute_tilt_ori6d(self, q_xyzw: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """Differentiable yaw-cancelled IMU-only relative tilt rot6d [W, 6] (column-major)."""
        q_root = quat_norm_wxyz(
            torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1)
        )
        if self.is_bones:
            rq_root = quat_norm_wxyz(self.bones_lib.ref[frame.long(), 3:7].float())
        else:
            rq_root = self.ref_qpos[frame, 3:7]
        q_tilt = quat_mul_wxyz(quat_inv_wxyz(yaw_quat_wxyz(q_root)), q_root)
        rq_tilt = quat_mul_wxyz(quat_inv_wxyz(yaw_quat_wxyz(rq_root)), rq_root)
        rel_tilt = quat_mul_wxyz(quat_inv_wxyz(q_tilt), rq_tilt)
        r_mat = quat_to_mat_wxyz(rel_tilt)
        return torch.cat((r_mat[:, :, 0], r_mat[:, :, 1]), dim=-1)

    def build_obs_from_bm_parts(
        self,
        proprio_clean: torch.Tensor,
        anchor_rel: torch.Tensor,
        root_err: torch.Tensor,
        frame: torch.Tensor,
        friction: torch.Tensor,
        enc_bias: torch.Tensor,
        com: torch.Tensor,
        *,
        add_obs_noise: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble differentiable ``(actor_obs, critic_obs)`` from fused ``bm_obs_rew_diff`` outputs."""
        g_ref = self.goal_ref(frame)
        xi_n = torch.cat(
            (
                ((friction - 0.75) / 0.45).unsqueeze(-1),
                enc_bias / 0.01,
                com / 0.05,
            ),
            dim=-1,
        )
        critic_obs = torch.cat((proprio_clean, anchor_rel, root_err, g_ref, xi_n), dim=-1)
        if add_obs_noise:
            w = proprio_clean.shape[0]
            p_noise = (
                torch.rand((w, PROPRIO_DIM), device=proprio_clean.device) * 2.0 - 1.0
            ) * self._proprio_noise_lim
            a_noise = (
                torch.rand((w, ANCHOR_DIM), device=proprio_clean.device) * 2.0 - 1.0
            ) * self._anchor_noise_lim
            if self.actor_obs_mode == "deployable":
                actor_obs = torch.cat(
                    (proprio_clean + p_noise, (anchor_rel + a_noise)[:, 3:9], g_ref), dim=-1
                )
            else:
                r_noise = (
                    torch.rand((w, ROOT_ERR_DIM), device=proprio_clean.device) * 2.0 - 1.0
                ) * self._root_err_noise_lim
                actor_obs = torch.cat(
                    (proprio_clean + p_noise, anchor_rel + a_noise, root_err + r_noise, g_ref), dim=-1
                )
        else:
            if self.actor_obs_mode == "deployable":
                actor_obs = torch.cat((proprio_clean, anchor_rel[:, 3:9], g_ref), dim=-1)
            else:
                actor_obs = torch.cat((proprio_clean, anchor_rel, root_err, g_ref), dim=-1)
        return actor_obs, critic_obs

    def compute_reward_diff(
        self,
        q_xyzw: torch.Tensor,
        xpos: torch.Tensor,
        xquat_wxyz: torch.Tensor,
        cvel: torch.Tensor,
        action_nm: torch.Tensor,
        prev_a_nm: torch.Tensor,
        frame_pre: torch.Tensor,
        frame_post: torch.Tensor,
        is_fresh: torch.Tensor,
        *,
        term_penalty: tuple[float, float, float] | None = None,
        return_terms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Differentiable BeyondMimic Table A.2 reward + optional smooth termination penalty."""
        pos = xpos[:, self.bm_link_ids, :]          # [W, 14, 3]
        quat = quat_norm_wxyz(xquat_wxyz[:, self.bm_link_ids, :])  # [W, 14, 4] wxyz
        ang = cvel[:, self.bm_link_ids, :3]         # [W, 14, 3] world ang vel
        lin = cvel[:, self.bm_link_ids, 3:]         # [W, 14, 3] world body-origin lin vel

        rp = self.ref_body_pos[frame_post]          # [W, 14, 3]
        rq = self.ref_body_quat[frame_post]         # [W, 14, 4] wxyz
        ref_lin = self.ref_body_lin[frame_post]     # [W, 14, 3]
        ref_ang = self.ref_body_ang[frame_post]     # [W, 14, 3]

        k = self.anchor_k
        ra_p, ra_q = pos[:, k, :], quat[:, k, :]
        ma_p, ma_q = rp[:, k, :], rq[:, k, :]

        d_pos = torch.cat((ra_p[:, :2], ma_p[:, 2:3]), dim=-1)  # [W, 3]
        d_ori = yaw_quat_wxyz(quat_mul_wxyz(ra_q, quat_inv_wxyz(ma_q)))  # [W, 4]
        d_ori_exp = d_ori.unsqueeze(1).expand_as(rq)
        rel_p = d_pos.unsqueeze(1) + quat_rot_wxyz(rp - ma_p.unsqueeze(1), d_ori_exp)
        rel_q = quat_mul_wxyz(d_ori_exp, rq)

        err_root_pos = ((ma_p - ra_p) ** 2).sum(dim=-1)
        err_root_ori = quat_angle_sq_wxyz(ma_q, ra_q)
        err_body_pos = ((rel_p - pos) ** 2).sum(dim=-1).mean(dim=-1)
        err_body_ori = quat_angle_sq_wxyz(rel_q, quat).mean(dim=-1)
        err_body_lin = ((ref_lin - lin) ** 2).sum(dim=-1).mean(dim=-1)
        err_body_ang = ((ref_ang - ang) ** 2).sum(dim=-1).mean(dim=-1)

        t_root_pos = (DT * REW_W["root_pos"]) * torch.exp(-err_root_pos / (REW_STD["root_pos"] ** 2))
        t_root_ori = (DT * REW_W["root_ori"]) * torch.exp(-err_root_ori / (REW_STD["root_ori"] ** 2))
        t_body_pos = (DT * REW_W["body_pos"]) * torch.exp(-err_body_pos / (REW_STD["body_pos"] ** 2))
        t_body_ori = (DT * REW_W["body_ori"]) * torch.exp(-err_body_ori / (REW_STD["body_ori"] ** 2))
        t_body_lin = (DT * REW_W["body_lin_vel"]) * torch.exp(
            -err_body_lin / (REW_STD["body_lin_vel"] ** 2)
        )
        t_body_ang = (DT * REW_W["body_ang_vel"]) * torch.exp(
            -err_body_ang / (REW_STD["body_ang_vel"] ** 2)
        )

        da = self.action_change(action_nm, prev_a_nm, frame_pre, is_fresh)
        t_act_rate = (DT * REW_W["action_rate"]) * (da * da).sum(dim=-1)

        qj = q_xyzw[:, 7:]
        t_jlim = (DT * REW_W["joint_limit"]) * (
            F.relu(qj - self.soft_hi.unsqueeze(0)) + F.relu(self.soft_lo.unsqueeze(0) - qj)
        ).sum(dim=-1)

        total = (
            t_root_pos
            + t_root_ori
            + t_body_pos
            + t_body_ori
            + t_body_lin
            + t_body_ang
            + t_act_rate
            + t_jlim
        )

        t_pen = None
        if term_penalty is not None:
            pw, dz0, dg0 = term_penalty
            q_root = quat_norm_wxyz(
                torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1)
            )
            dz = torch.abs(q_xyzw[:, 2] - self.ref_qpos[frame_post, 2])
            dg = torch.abs(gravity_b_wxyz(q_root)[:, 2] - self.ref_grav_z[frame_post])
            t_pen = (-pw * DT) * (
                (F.relu(dz - dz0) / (self.term_height - dz0)) ** 2
                + (F.relu(dg - dg0) / (self.term_tilt - dg0)) ** 2
            )
            total = total + t_pen

        if not return_terms:
            return total

        terms: dict[str, torch.Tensor] = {
            "body_pos": t_body_pos,
            "body_ori": t_body_ori,
            "body_lin_vel": t_body_lin,
            "body_ang_vel": t_body_ang,
            "root_pos": t_root_pos,
            "root_ori": t_root_ori,
            "action_rate": t_act_rate,
            "joint_limit": t_jlim,
        }
        if t_pen is not None:
            terms["term_pen"] = t_pen
        return total, terms

    @torch.no_grad()
    def compute_terminated(
        self, q_xyzw: torch.Tensor, v: torch.Tensor, frame: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_root = quat_norm_wxyz(
            torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1)
        )
        dz = torch.abs(q_xyzw[:, 2] - self.ref_qpos[frame, 2])
        dg = torch.abs(gravity_b_wxyz(q_root)[:, 2] - self.ref_grav_z[frame])
        bad = (~torch.isfinite(q_xyzw).all(dim=-1)) | (~torch.isfinite(v).all(dim=-1))
        term = (dz > self.term_height) | (dg > self.term_tilt) | bad
        return term, dz, dg

    @torch.no_grad()
    def clip_ended(self, frame: torch.Tensor) -> torch.Tensor:
        return frame >= self.ref_last[frame]

    @torch.no_grad()
    def sample_reset_states(
        self,
        frames: torch.Tensor,
        *,
        dr: bool = True,
        reset_noise: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Generate G1Cuda reset states (q in xyzw!) for a batch of reference ``frames``."""
        w = int(frames.shape[0])
        dev = self.device
        if self.is_bones:
            q_xyzw, v, _ = self.bones_lib.decode_qpos_qvel(frames, need_qvel=True)
            assert v is not None
            if reset_noise:
                u_pos = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._reset_pos_lim
                q_xyzw[:, :3].add_(u_pos)
                u_rpy = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._reset_rpy_lim
                dq = _axis_angle_to_quat_wxyz(u_rpy)
                q_w = torch.stack((q_xyzw[:, 6], q_xyzw[:, 3], q_xyzw[:, 4], q_xyzw[:, 5]), dim=-1)
                q_w = quat_mul_wxyz(dq, q_w)
                q_xyzw[:, 3] = q_w[:, 1]
                q_xyzw[:, 4] = q_w[:, 2]
                q_xyzw[:, 5] = q_w[:, 3]
                q_xyzw[:, 6] = q_w[:, 0]
                u_vel = (torch.rand((w, 6), device=dev) * 2.0 - 1.0) * self._reset_vel_lim
                v[:, :6].add_(u_vel)
                u_j = (torch.rand((w, self.nu), device=dev) * 2.0 - 1.0) * 0.1
                q_xyzw[:, 7:] = torch.clamp(
                    q_xyzw[:, 7:] + u_j, self.soft_lo.unsqueeze(0), self.soft_hi.unsqueeze(0)
                )
        else:
            q_wxyz = self.ref_qpos[frames].clone()
            v = self.ref_qvel[frames].clone()

            if reset_noise:
                u_pos = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._reset_pos_lim
                q_wxyz[:, :3].add_(u_pos)
                u_rpy = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._reset_rpy_lim
                dq = _axis_angle_to_quat_wxyz(u_rpy)
                q_wxyz[:, 3:7] = quat_mul_wxyz(dq, q_wxyz[:, 3:7])
                u_vel = (torch.rand((w, 6), device=dev) * 2.0 - 1.0) * self._reset_vel_lim
                v[:, :6].add_(u_vel)
                u_j = (torch.rand((w, self.nu), device=dev) * 2.0 - 1.0) * 0.1
                q_wxyz[:, 7:] = torch.clamp(
                    q_wxyz[:, 7:] + u_j, self.soft_lo.unsqueeze(0), self.soft_hi.unsqueeze(0)
                )

            # Convert root quat wxyz -> G1Cuda xyzw
            q_xyzw = q_wxyz.clone()
            q_xyzw[:, 3] = q_wxyz[:, 4]
            q_xyzw[:, 4] = q_wxyz[:, 5]
            q_xyzw[:, 5] = q_wxyz[:, 6]
            q_xyzw[:, 6] = q_wxyz[:, 3]

        if dr:
            mu_lo = float(getattr(self, "_dr_mu_lo", 0.3))
            mu_hi = float(getattr(self, "_dr_mu_hi", 1.2))
            friction = mu_lo + (mu_hi - mu_lo) * torch.rand((w,), device=dev)
            enc_bias = (torch.rand((w, self.nu), device=dev) * 2.0 - 1.0) * 0.01
            com = (torch.rand((w, 3), device=dev) * 2.0 - 1.0) * self._dr_com_lim
        else:
            friction = torch.ones((w,), device=dev)
            enc_bias = torch.zeros((w, self.nu), device=dev)
            com = torch.zeros((w, 3), device=dev)

        return {
            "q": q_xyzw,
            "v": v,
            "prev_a": torch.zeros((w, self.nu), device=dev),
            "frame": frames.to(device=dev, dtype=torch.long),
            "ep": torch.zeros((w,), device=dev, dtype=torch.long),
            "is_fresh": torch.full(
                (w,),
                not (self.smooth_reset_action_rate and (dr or reset_noise)),
                device=dev,
                dtype=torch.bool,
            ),
            "friction": friction,
            "enc_bias": enc_bias,
            "com": com,
        }
