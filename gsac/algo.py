"""Unified FlashSAC & GSAC (Gradient-Supervised Actor-Critic) Learner.

Implements BOTH:
1. Faithful UniLab 1.8.0 FlashSAC (``algo='flashsac'``, ``lambda_a=0``): SimBaV2 / unit-norm
   networks, C51 distributional double critic (101 atoms on [-5, 5]), RewardNormalizer,
   Zeta-repeat exploration, fused CUDA Adam + cosine LR + Triton RowRenormalizer + BF16 AMP.
2. GSAC (``algo='gsac'``, ``lambda_a > 0``): augments the C51 critic objective with exact
   first-order Sobolev Bellman gradient supervision computed via ``G1CudaSim`` (1-step or
   multi-step K=2,4,8) in FP32 with ``create_graph=True``.
"""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from g1cuda.sim import G1CudaSim

from .layers import EnsembleCategoricalValue, PolyakUpdater, RewardNormalizer
from .networks import FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature, G1TrackingTask
from .sobolev import compute_sobolev_critic_loss, compute_sobolev_target_grad


# ---------------------------------------------------------------------------
# Faithful UniLab 1.8.0 FlashSAC Objective Helpers
# ---------------------------------------------------------------------------


def build_lr_lambda(
    init_lr: float,
    peak_lr: float,
    end_lr: float,
    warmup_steps: int,
    decay_steps: int,
):
    init_ratio = init_lr / peak_lr if peak_lr > 0 else 1.0
    end_ratio = end_lr / peak_lr if peak_lr > 0 else 1.0
    wu = max(int(warmup_steps), 0)
    dec = max(int(decay_steps), wu + 1)

    def schedule(step: int) -> float:
        if wu > 0 and step < wu:
            progress = float(step) / float(max(wu, 1))
            return init_ratio + (1.0 - init_ratio) * progress
        progress = min(max((step - wu) / float(dec - wu), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_ratio + (1.0 - end_ratio) * cosine

    return schedule


def select_min_q_log_probs(
    next_q_values: torch.Tensor,
    next_q_log_probs: torch.Tensor,
) -> torch.Tensor:
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_q_values.argmin(dim=0)
    gather_index = min_indices[None, :, None].expand(1, -1, num_bins)
    return torch.gather(next_q_log_probs, dim=0, index=gather_index)[0]


def compute_categorical_td_target(
    support: torch.Tensor,
    target_log_probs: torch.Tensor,
    reward: torch.Tensor,
    dones: torch.Tensor,
    truncated: torch.Tensor,
    actor_entropy: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    batch_size, num_bins = target_log_probs.shape
    support_f = support.float().view(1, -1)
    reward_f = reward.float().view(-1, 1)
    dones_f = dones.float().view(-1, 1)
    trunc_f = truncated.float().view(-1, 1)
    ent_f = actor_entropy.float().view(-1, 1)

    # Timeout/clip-end bootstrap mask (truncated & ~terminated); terminated never bootstraps.
    bootstrap = torch.clamp(1.0 - dones_f + trunc_f, 0.0, 1.0)
    target_bin_values = reward_f + bootstrap * float(gamma) * (support_f - ent_f)
    support_min = support_f[..., :1]
    support_max = support_f[..., -1:]
    target_bin_values = torch.maximum(torch.minimum(target_bin_values, support_max), support_min)

    bin_width = (support_f[..., 1:2] - support_min).clamp_min(1e-8)
    offsets = (target_bin_values - support_min) / bin_width
    lower = torch.floor(offsets).long().clamp(0, num_bins - 1)
    upper = torch.ceil(offsets).long().clamp(0, num_bins - 1)
    frac = offsets - lower.float()

    probs = target_log_probs.float().exp()
    target_probs = torch.zeros(batch_size, num_bins, dtype=torch.float32, device=probs.device)
    target_probs.scatter_add_(1, lower, probs * (1.0 - frac))
    target_probs.scatter_add_(1, upper, probs * frac)
    return target_probs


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


# ---------------------------------------------------------------------------
# Configuration & Unified Learner
# ---------------------------------------------------------------------------


@dataclass
class GSACConfig:
    algo: str = "gsac"  # "flashsac" or "gsac"
    gamma: float = 0.99
    tau: float = 0.01
    lr_init: float = 3e-4
    lr_peak: float = 3e-4
    lr_end: float = 1.5e-4
    lr_warmup_steps: int = 0
    lr_decay_steps: int = 140000

    actor_hidden: int = 256
    critic_hidden: int = 512
    actor_num_blocks: int = 2
    critic_num_blocks: int = 2
    num_atoms: int = 101
    critic_min_v: float = -5.0
    critic_max_v: float = 5.0
    critic_type: str = "c51"  # "c51" or "scalar"
    norm_type: str = "bn"  # "bn", "ln", "rms"
    actor_act: str = "auto"  # "auto" -> relu for flashsac, silu for gsac
    critic_act: str = "auto"  # "auto" -> relu for flashsac, silu for gsac

    temp_initial_value: float = 0.01
    temp_target_sigma: float = 0.15
    temp_target_entropy: float | None = None
    noise_zeta_mu: float = 2.0
    noise_zeta_max: int = 16
    normalize_reward: bool = True
    normalized_g_max: float = 5.0

    policy_frequency: int = 1
    target_frequency: int = 1
    policy_before_critic: bool = True

    use_amp: bool = True
    use_compile: bool = False
    actor_normalize_parameters: bool = True
    critic_normalize_parameters: bool = True
    actor_mean_scale: float = 0.25
    critic_grad_clip: float = 0.0  # > 0 clips critic grad norm (recommended ~10.0 for gsac)
    actor_grad_clip: float = 0.0

    # GSAC Sobolev hyperparameters
    lambda_a: float = 1.0  # forced to 0.0 when algo == "flashsac"
    sobolev_warmup_updates: int = 0
    sobolev_horizon: int = 1
    sobolev_freq: int = 1
    sobolev_batch: int = 512
    sobolev_loss: str = "huber_cos"  # "mse", "huber", "huber_cos"
    sobolev_huber_delta: float = 1.0
    sobolev_cos_weight: float = 0.25
    grad_q_agg: str = "mean"  # "mean" (SAPO) or "min"
    actor_q_agg: str = "min"  # "min" (FlashSAC) or "mean" (SAPO smooth actor grad)
    sobolev_action: str = "replay"  # "replay", "policy", or "mix" (50/50 on-policy + replay)
    sobolev_rel_norm: bool = False  # detached EMA RMS normalization for scale-invariant Sobolev
    actor_ema_tau: float = 0.0  # > 0 keeps Polyak EMA shadow actor for jitter-free eval
    sobolev_kappa: float = 3.0
    sobolev_bn_train: bool = False
    deterministic_target_actor: bool = False

    def resolved_actor_act(self) -> str:
        if self.actor_act != "auto":
            return self.actor_act
        return "relu" if self.algo == "flashsac" else "silu"

    def resolved_critic_act(self) -> str:
        if self.critic_act != "auto":
            return self.critic_act
        return "relu" if self.algo == "flashsac" else "silu"

    def resolved_lambda_a(self) -> float:
        return 0.0 if self.algo == "flashsac" else float(self.lambda_a)


class GSACLearner:
    """Unified FlashSAC (lambda_a=0) and GSAC (lambda_a>0) learner."""

    def __init__(
        self,
        aobs_dim: int,
        cobs_dim: int,
        action_dim: int,
        cfg: GSACConfig,
        *,
        device: str | torch.device = "cuda:0",
    ):
        self.aobs_dim = int(aobs_dim)
        self.cobs_dim = int(cobs_dim)
        self.action_dim = int(action_dim)
        self.cfg = cfg
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.use_amp = bool(cfg.use_amp and self.use_cuda)

        actor_act = cfg.resolved_actor_act()
        critic_act = cfg.resolved_critic_act()
        self._base_lambda_a = cfg.resolved_lambda_a()

        self.actor = FlashSACActor(
            num_blocks=cfg.actor_num_blocks,
            input_dim=self.aobs_dim,
            hidden_dim=cfg.actor_hidden,
            action_dim=self.action_dim,
            norm_type=cfg.norm_type,
            act=actor_act,
            noise_zeta_mu=cfg.noise_zeta_mu,
            noise_zeta_max=cfg.noise_zeta_max,
            mean_scale=cfg.actor_mean_scale,
            device=self.device,
        )
        self.critic = FlashSACDoubleCritic(
            num_blocks=cfg.critic_num_blocks,
            input_dim=self.cobs_dim + self.action_dim,
            hidden_dim=cfg.critic_hidden,
            num_bins=cfg.num_atoms,
            min_v=cfg.critic_min_v,
            max_v=cfg.critic_max_v,
            num_qs=2,
            norm_type=cfg.norm_type,
            act=critic_act,
            critic_type=cfg.critic_type,
            device=self.device,
        )
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_critic.eval()
        for p in self.target_critic.parameters():
            p.requires_grad_(False)

        self.temperature = FlashSACTemperature(cfg.temp_initial_value).to(self.device)
        self.target_entropy = resolve_target_entropy(
            action_dim=self.action_dim,
            target_sigma=cfg.temp_target_sigma,
            target_entropy=cfg.temp_target_entropy,
        )
        self.reward_normalizer: RewardNormalizer | None = (
            RewardNormalizer(gamma=cfg.gamma, g_max=cfg.normalized_g_max, device=self.device)
            if cfg.normalize_reward
            else None
        )
        self.polyak = PolyakUpdater(
            self.target_critic,
            self.critic,
            sync_bn_buffers=True,
        )
        self.eval_actor: FlashSACActor | None = None
        self._actor_ema_polyak: PolyakUpdater | None = None
        if float(cfg.actor_ema_tau) > 0.0:
            self.eval_actor = copy.deepcopy(self.actor).to(self.device)
            self.eval_actor.eval()
            for p in self.eval_actor.parameters():
                p.requires_grad_(False)
            self._actor_ema_polyak = PolyakUpdater(
                self.eval_actor, self.actor, sync_bn_buffers=True
            )
        self._sob_grad_rms = torch.tensor(0.05, device=self.device, dtype=torch.float32)
        self._sob_rms_init = False

        # Fused CUDA Adam optimizers
        opt_kwargs: dict[str, Any] = {"fused": True} if self.use_cuda else {}
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=cfg.lr_peak, **opt_kwargs)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=cfg.lr_peak, **opt_kwargs)
        self.temperature_optimizer = optim.Adam(
            self.temperature.parameters(), lr=cfg.lr_peak, **opt_kwargs
        )

        sched_fn = build_lr_lambda(
            init_lr=cfg.lr_init,
            peak_lr=cfg.lr_peak,
            end_lr=cfg.lr_end,
            warmup_steps=cfg.lr_warmup_steps,
            decay_steps=cfg.lr_decay_steps,
        )
        self.actor_scheduler = optim.lr_scheduler.LambdaLR(self.actor_optimizer, sched_fn)
        self.critic_scheduler = optim.lr_scheduler.LambdaLR(self.critic_optimizer, sched_fn)
        self.temperature_scheduler = optim.lr_scheduler.LambdaLR(
            self.temperature_optimizer, sched_fn
        )

        self.critic_updates = 0
        self.actor_updates = 0
        self.total_updates = 0
        self._one_t = torch.ones((), device=self.device, dtype=torch.float32)

        # Keep last Sobolev metrics so steps skipped by sobolev_freq still log cleanly
        self._last_sob_metrics: dict[str, torch.Tensor] = {}

        if cfg.use_compile and self.use_cuda:
            compile_opts = {"triton.cudagraphs": False}
            self._td_critic_obj = torch.compile(  # type: ignore[method-assign]
                self._td_critic_obj, dynamic=False, options=compile_opts
            )
            self._actor_obj = torch.compile(  # type: ignore[method-assign]
                self._actor_obj, dynamic=False, options=compile_opts
            )

    def _autocast(self):
        if self.use_amp:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        return nullcontext()

    def effective_lambda_a(self) -> float:
        if self._base_lambda_a <= 0.0:
            return 0.0
        wu = int(self.cfg.sobolev_warmup_updates)
        if wu <= 0 or self.critic_updates >= wu:
            return self._base_lambda_a
        return self._base_lambda_a * (float(self.critic_updates + 1) / float(wu))

    def get_reward_scale(self) -> torch.Tensor:
        if self.reward_normalizer is None:
            return self._one_t
        return self.reward_normalizer.get_scale()

    def update_reward_stats(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        if self.reward_normalizer is not None:
            self.reward_normalizer.update_from_transitions(rewards, dones)

    def _td_critic_obj(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_aobs: torch.Tensor,
        dones: torch.Tensor,
        trunc_boot: torch.Tensor,
        cobs: torch.Tensor,
        next_cobs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(cobs.shape[0])
        if self.reward_normalizer is not None:
            rewards = self.reward_normalizer.normalize(rewards)

        if self.cfg.critic_type == "c51":
            obs_all = torch.cat((cobs, next_cobs), dim=0)
            with torch.no_grad():
                with self._autocast():
                    next_actions, actor_info = self.actor(next_aobs, training=False)
                    actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                    act_all = torch.cat((actions, next_actions), dim=0)
                    next_q_values, next_q_log_probs_full = self.target_critic.forward_slice(
                        obs_all,
                        act_all,
                        training=True,
                        start_row=batch_size,
                        end_row=2 * batch_size,
                        return_values=True,
                    )
                    assert next_q_values is not None
                    support = cast(EnsembleCategoricalValue, self.target_critic.predictor).support
                    next_q_log_probs = select_min_q_log_probs(next_q_values, next_q_log_probs_full)
                    target_probs = compute_categorical_td_target(
                        support=support,
                        target_log_probs=next_q_log_probs,
                        reward=rewards,
                        dones=dones,
                        truncated=trunc_boot,
                        actor_entropy=actor_entropy,
                        gamma=self.cfg.gamma,
                    )
            with self._autocast():
                pred_values, pred_log_probs = self.critic.forward_slice(
                    obs_all,
                    act_all,
                    training=True,
                    start_row=0,
                    end_row=batch_size,
                    return_values=True,
                )
                assert pred_values is not None
                loss_td = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean()
                q_mean = pred_values.detach().mean()
            return loss_td, q_mean

        # Scalar critic ablation path
        with torch.no_grad():
            with self._autocast():
                next_actions, actor_info = self.actor(next_aobs, training=False)
                actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                next_q_vals = self.target_critic.forward_values(
                    next_cobs, next_actions, training=False
                )
                min_next_q = torch.minimum(next_q_vals[0], next_q_vals[1])
                bootstrap = torch.clamp(1.0 - dones + trunc_boot, 0.0, 1.0)
                y_targ = rewards + bootstrap * self.cfg.gamma * (min_next_q - actor_entropy)
        with self._autocast():
            pred_values = self.critic.forward_values(cobs, actions, training=True)
            loss_td = F.mse_loss(pred_values, y_targ.unsqueeze(0).expand_as(pred_values))
            q_mean = pred_values.detach().mean()
        return loss_td, q_mean

    def _actor_obj(
        self,
        aobs: torch.Tensor,
        next_aobs: torch.Tensor,
        cobs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = int(aobs.shape[0])
        obs_all = torch.cat((aobs, next_aobs), dim=0)
        with self._autocast():
            actions, info = self.actor.forward_prefix(
                obs_all, training=True, output_rows=batch_size
            )
            log_probs = info["log_prob"]
            q_values = self.critic.forward_values(cobs, actions, training=False)
            if self.cfg.actor_q_agg == "mean":
                actor_q_val = 0.5 * (q_values[0] + q_values[1])
            else:
                actor_q_val = torch.minimum(q_values[0], q_values[1])
            actor_loss = (self.temperature().detach() * log_probs - actor_q_val).mean()
            entropy = -log_probs.detach().mean()
        return actor_loss, entropy, actor_q_val.detach().mean()

    def update_critic(
        self,
        batch: dict[str, torch.Tensor],
        *,
        sob_batch: dict[str, torch.Tensor] | None = None,
        sim_sob: Any | None = None,
        task: G1TrackingTask | None = None,
        term_penalty: tuple[float, float, float] | None = None,
        max_episode_steps: int = 500,
    ) -> dict[str, torch.Tensor]:
        loss_td, q_mean = self._td_critic_obj(
            batch["action"],
            batch["reward"],
            batch["next_aobs"],
            batch["done"],
            batch["trunc_boot"],
            batch["cobs"],
            batch["next_cobs"],
        )

        total_loss = loss_td
        metrics: dict[str, torch.Tensor] = {
            "critic_loss": loss_td.detach(),
            "q_mean": q_mean.detach(),
        }

        lambda_a_eff = self.effective_lambda_a()
        run_sobolev = (
            lambda_a_eff > 0.0
            and sob_batch is not None
            and sim_sob is not None
            and task is not None
            and (self.critic_updates % max(int(self.cfg.sobolev_freq), 1) == 0)
        )
        if run_sobolev:
            assert sob_batch is not None and sim_sob is not None and task is not None
            if self.cfg.sobolev_action == "policy":
                with torch.no_grad():
                    a_0_sob, _ = self.actor(sob_batch["aobs"].float(), training=False)
                    a_0_sob = a_0_sob.detach().float()
            elif self.cfg.sobolev_action == "mix":
                with torch.no_grad():
                    b_sob = int(sob_batch["action"].shape[0])
                    half = b_sob // 2
                    a_pi, _ = self.actor(sob_batch["aobs"][:half].float(), training=False)
                    a_0_sob = torch.cat(
                        (a_pi.detach().float(), sob_batch["action"][half:].detach().float()),
                        dim=0,
                    )
            else:
                a_0_sob = sob_batch["action"]

            g_a_targ, valid_mask, targ_stats = compute_sobolev_target_grad(
                sim_sob=sim_sob,
                task=task,
                actor=self.actor,
                target_critic=self.target_critic,
                alpha=self.temperature().detach(),
                reward_scale=self.get_reward_scale(),
                phys_batch=sob_batch,
                a_0_override=a_0_sob,
                gamma=self.cfg.gamma,
                sobolev_horizon=self.cfg.sobolev_horizon,
                grad_q_agg=self.cfg.grad_q_agg,
                kappa=self.cfg.sobolev_kappa,
                term_penalty=term_penalty,
                max_episode_steps=max_episode_steps,
                deterministic_target_actor=self.cfg.deterministic_target_actor,
            )
            grad_scale = None
            if self.cfg.sobolev_rel_norm:
                with torch.no_grad():
                    w_v = valid_mask.float()
                    denom_v = w_v.sum().clamp_min(1.0)
                    sq_n = (g_a_targ * g_a_targ).sum(dim=-1)
                    batch_rms = torch.sqrt((sq_n * w_v).sum() / denom_v + 1e-10)
                    has_v = w_v.sum() > 0.5
                    if not self._sob_rms_init:
                        self._sob_grad_rms = torch.where(has_v, batch_rms, self._sob_grad_rms)
                        self._sob_rms_init = True
                    else:
                        self._sob_grad_rms = torch.where(
                            has_v,
                            0.98 * self._sob_grad_rms + 0.02 * batch_rms,
                            self._sob_grad_rms,
                        )
                grad_scale = self._sob_grad_rms

            loss_sob, sob_stats = compute_sobolev_critic_loss(
                self.critic,
                sob_batch["cobs"],
                a_0_sob,
                g_a_targ,
                valid_mask,
                loss_type=self.cfg.sobolev_loss,
                huber_delta=self.cfg.sobolev_huber_delta,
                cos_weight=self.cfg.sobolev_cos_weight,
                bn_train=self.cfg.sobolev_bn_train,
                grad_scale=grad_scale,
            )
            total_loss = loss_td + lambda_a_eff * loss_sob
            sob_all = {**targ_stats, **sob_stats}
            self._last_sob_metrics = sob_all
            metrics.update(sob_all)
        elif self._last_sob_metrics:
            metrics.update(self._last_sob_metrics)

        metrics["critic_total_loss"] = total_loss.detach()

        self.critic_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()

        # Device-side finite guard on fused CUDA Adam (zero host sync!)
        if self.use_cuda:
            found_inf = (~torch.isfinite(total_loss.detach())).float().reshape(())
            if self.cfg.critic_grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), max_norm=float(self.cfg.critic_grad_clip)
                )
            setattr(self.critic_optimizer, "grad_scale", self._one_t)
            setattr(self.critic_optimizer, "found_inf", found_inf)
            self.critic_optimizer.step()
        else:
            if torch.isfinite(total_loss.detach()).all():
                if self.cfg.critic_grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(), max_norm=float(self.cfg.critic_grad_clip)
                    )
                self.critic_optimizer.step()

        self.critic_scheduler.step()
        if self.cfg.critic_normalize_parameters:
            self.critic.normalize_parameters()
        self.critic_updates += 1
        return metrics

    def update_actor(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        critic_params = list(self.critic.parameters())
        prev_req = [p.requires_grad for p in critic_params]
        for p in critic_params:
            p.requires_grad_(False)
        try:
            actor_loss, entropy, actor_q = self._actor_obj(
                batch["aobs"], batch["next_aobs"], batch["cobs"]
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
        finally:
            for p, flag in zip(critic_params, prev_req, strict=True):
                p.requires_grad_(flag)

        if self.use_cuda:
            found_inf = (~torch.isfinite(actor_loss.detach())).float().reshape(())
            if self.cfg.actor_grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), max_norm=float(self.cfg.actor_grad_clip)
                )
            setattr(self.actor_optimizer, "grad_scale", self._one_t)
            setattr(self.actor_optimizer, "found_inf", found_inf)
            self.actor_optimizer.step()
        else:
            if torch.isfinite(actor_loss.detach()).all():
                if self.cfg.actor_grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.actor.parameters(), max_norm=float(self.cfg.actor_grad_clip)
                    )
                self.actor_optimizer.step()

        self.actor_scheduler.step()
        if self.cfg.actor_normalize_parameters:
            self.actor.normalize_parameters()
        if self._actor_ema_polyak is not None:
            self._actor_ema_polyak.step(self.cfg.actor_ema_tau)

        # Temperature update
        temp_val = self.temperature()
        temp_loss = (temp_val * (entropy - self.target_entropy)).squeeze()
        self.temperature_optimizer.zero_grad(set_to_none=True)
        temp_loss.backward()
        if self.use_cuda:
            found_inf_t = (~torch.isfinite(temp_loss.detach())).float().reshape(())
            setattr(self.temperature_optimizer, "grad_scale", self._one_t)
            setattr(self.temperature_optimizer, "found_inf", found_inf_t)
            self.temperature_optimizer.step()
        else:
            if torch.isfinite(temp_loss.detach()).all():
                self.temperature_optimizer.step()
        self.temperature_scheduler.step()

        self.actor_updates += 1
        return {
            "actor_loss": actor_loss.detach(),
            "entropy": entropy.detach(),
            "alpha": self.temperature().detach().squeeze(),
            "temp_loss": temp_loss.detach(),
            "actor_q": actor_q.detach(),
        }

    def soft_update_target(self) -> None:
        self.polyak.step(self.cfg.tau)

    def update_step(
        self,
        batch: dict[str, torch.Tensor],
        *,
        sob_batch: dict[str, torch.Tensor] | None = None,
        sim_sob: Any | None = None,
        task: G1TrackingTask | None = None,
        term_penalty: tuple[float, float, float] | None = None,
        max_episode_steps: int = 500,
    ) -> dict[str, torch.Tensor]:
        """Run one complete off-policy update step (critic + optional actor + Polyak target)."""
        idx = self.total_updates
        do_actor = (idx % max(int(self.cfg.policy_frequency), 1)) == 0
        do_target = (idx % max(int(self.cfg.target_frequency), 1)) == 0
        metrics: dict[str, torch.Tensor] = {}

        if self.cfg.policy_before_critic and do_actor:
            metrics.update(self.update_actor(batch))

        metrics.update(
            self.update_critic(
                batch,
                sob_batch=sob_batch,
                sim_sob=sim_sob,
                task=task,
                term_penalty=term_penalty,
                max_episode_steps=max_episode_steps,
            )
        )

        if (not self.cfg.policy_before_critic) and do_actor:
            metrics.update(self.update_actor(batch))

        if do_target:
            self.soft_update_target()

        self.total_updates += 1
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "temperature": self.temperature.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temperature_optimizer": self.temperature_optimizer.state_dict(),
            "actor_scheduler": self.actor_scheduler.state_dict(),
            "critic_scheduler": self.critic_scheduler.state_dict(),
            "temperature_scheduler": self.temperature_scheduler.state_dict(),
            "reward_normalizer": (
                self.reward_normalizer.state_dict() if self.reward_normalizer is not None else None
            ),
            "eval_actor": self.eval_actor.state_dict() if self.eval_actor is not None else None,
            "sob_grad_rms": float(self._sob_grad_rms.item()),
            "sob_rms_init": bool(self._sob_rms_init),
            "critic_updates": self.critic_updates,
            "actor_updates": self.actor_updates,
            "total_updates": self.total_updates,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.target_critic.load_state_dict(sd["target_critic"])
        self.temperature.load_state_dict(sd["temperature"])
        self.actor_optimizer.load_state_dict(sd["actor_optimizer"])
        self.critic_optimizer.load_state_dict(sd["critic_optimizer"])
        self.temperature_optimizer.load_state_dict(sd["temperature_optimizer"])
        self.actor_scheduler.load_state_dict(sd["actor_scheduler"])
        self.critic_scheduler.load_state_dict(sd["critic_scheduler"])
        self.temperature_scheduler.load_state_dict(sd["temperature_scheduler"])
        if self.reward_normalizer is not None and sd.get("reward_normalizer") is not None:
            self.reward_normalizer.load_state_dict(sd["reward_normalizer"])
        if self.eval_actor is not None and sd.get("eval_actor") is not None:
            self.eval_actor.load_state_dict(sd["eval_actor"])
        if "sob_grad_rms" in sd:
            self._sob_grad_rms.fill_(float(sd["sob_grad_rms"]))
            self._sob_rms_init = bool(sd.get("sob_rms_init", True))
        self.critic_updates = int(sd.get("critic_updates", 0))
        self.actor_updates = int(sd.get("actor_updates", 0))
        self.total_updates = int(sd.get("total_updates", 0))
