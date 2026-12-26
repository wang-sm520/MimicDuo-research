"""Exact First-Order Differentiable Bellman Target Gradients & Sobolev Critic Losses for GSAC.

Computes exact analytical action gradients ``grad_{a_0} y_soft`` through ``G1CudaSim``,
``G1TrackingTask``, frozen ``actor`` (reparameterized fixed noise), and frozen ``target_critic``
for both 1-step (Schramm et al., arXiv:2511.19165) and multi-step (K = 2, 4, 8; SAPO / NablaPO
bridge) differentiable rollouts, with NablaPO per-sample median-relative cotangent clipping.

Also computes the second-order differentiable (``create_graph=True``) Sobolev critic matching
loss (``mse``, ``huber``, or ``huber_cos``) in FP32 using single-pass batched ensemble autograd.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from g1cuda.sim import G1CudaSim

from .networks import FlashSACActor, FlashSACDoubleCritic, G1TrackingTask


# ---------------------------------------------------------------------------
# Zero-Sync NablaPO Per-Sample Median-Relative Cotangent Clipping
# ---------------------------------------------------------------------------


def clip_grad_rows_to_median(
    g: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    kappa: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero non-finite rows and clip each valid row's L2 norm to ``kappa * median_live_norm``.

    Strictly zero-sync on GPU (uses ``torch.nanmedian`` instead of boolean masking).

    Returns:
        ``(g_clipped, eff_valid_mask, clip_frac, nonfinite_frac)``
    """
    finite_row = torch.isfinite(g).all(dim=-1)
    eff_valid = valid_mask.bool() & finite_row
    g_safe = torch.where(eff_valid.unsqueeze(-1), g, torch.zeros_like(g))

    nrm = torch.linalg.norm(g_safe, dim=-1)
    live = eff_valid & (nrm > 0.0)
    nonfin_frac = (~finite_row).float().mean()

    if kappa <= 0.0:
        return g_safe, eff_valid, torch.zeros((), device=g.device, dtype=torch.float32), nonfin_frac

    nan_buf = torch.full_like(nrm, float("nan"))
    med = torch.nanmedian(torch.where(live, nrm, nan_buf))
    thr = torch.where(
        torch.isfinite(med) & (med > 0.0),
        float(kappa) * med,
        torch.full_like(med, float("inf")),
    )
    scale = torch.minimum(torch.ones_like(nrm), thr / (nrm + 1e-30))
    g_out = g_safe * scale.unsqueeze(-1)

    nlive = live.float().sum().clamp_min(1.0)
    clip_frac = (live & (scale < 1.0)).float().sum() / nlive
    return g_out, eff_valid, clip_frac, nonfin_frac


class _ClipRowsToMedianFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, kappa: float) -> torch.Tensor:
        ctx.kappa = float(kappa)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        valid = torch.ones((grad_out.shape[0],), dtype=torch.bool, device=grad_out.device)
        g_clipped, _, _, _ = clip_grad_rows_to_median(grad_out, valid, kappa=ctx.kappa)
        return g_clipped, None


def clip_rows_to_median(x: torch.Tensor, kappa: float = 3.0) -> torch.Tensor:
    """Identity in forward; clips each row's cotangent to ``kappa * median`` in backward."""
    if kappa <= 0.0:
        return x
    return _ClipRowsToMedianFn.apply(x, float(kappa))


# ---------------------------------------------------------------------------
# Differentiable 1-Step & K-Step Soft Bellman Target Evaluation + Exact VJP
# ---------------------------------------------------------------------------


def evaluate_sobolev_target_value(
    a_0: torch.Tensor,
    *,
    sim_sob: Any,
    task: G1TrackingTask,
    actor: FlashSACActor,
    target_critic: FlashSACDoubleCritic,
    alpha: torch.Tensor,
    reward_scale: torch.Tensor,
    phys_batch: dict[str, torch.Tensor],
    gamma: float = 0.99,
    sobolev_horizon: int = 1,
    grad_q_agg: str = "mean",
    kappa: float = 3.0,
    term_penalty: tuple[float, float, float] | None = None,
    max_episode_steps: int = 500,
    deterministic_target_actor: bool = False,
    eps_list: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll ``sobolev_horizon`` differentiable physics steps from replayed states and return target.

    Supports both fused ``G1TaskEngine`` (``step_kin_diff`` + ``bm_obs_rew_diff``) and
    standalone ``G1CudaSim`` + PyTorch fallback. Evaluates the soft Bellman target source
    ``y_grad_src`` as an explicit differentiable function of ``a_0`` in policy tanh space ``[-1, 1]``.

    Returns:
        ``(y_grad_src [B], term_0 [B], early_ok [B], sim_failed [B])``
    """
    k_steps = int(sobolev_horizon)
    assert k_steps >= 1
    assert grad_q_agg in ("mean", "min"), f"Unknown grad_q_agg={grad_q_agg!r}"

    b = int(a_0.shape[0])
    dev = a_0.device
    is_task_engine = hasattr(sim_sob, "step_kin_diff") and hasattr(sim_sob, "bm_obs_rew_diff")
    if is_task_engine:
        assert b <= int(sim_sob.num_envs), f"batch ({b}) > sim_sob.num_envs ({sim_sob.num_envs})"
    else:
        assert int(sim_sob.num_worlds) == b, f"sim_sob.num_worlds ({sim_sob.num_worlds}) != batch ({b})"

    q = phys_batch["q_t"].detach().float()
    v = phys_batch["v_t"].detach().float()
    ws = phys_batch["ws_t"].detach().float()
    prev_a = phys_batch["prev_a_t"].detach().float()
    frame = phys_batch["frame_t"].detach().long()
    ep = phys_batch["ep_t"].detach().long()
    is_fresh = phys_batch["is_fresh_t"].detach().bool()
    friction = phys_batch["friction_t"].detach().float()
    enc_bias = phys_batch["enc_bias_t"].detach().float()
    com = phys_batch["com_t"].detach().float()

    if not is_task_engine:
        sim_sob._ws_v.copy_(ws)
        sim_sob._failed.zero_()
        sim_sob._adj_failed.zero_()
        sim_sob.set_friction(friction)
        sim_sob.set_torso_com_offset(com)

    alpha_f = alpha.detach().float().reshape(())
    rscale_f = reward_scale.detach().float().reshape(())

    acc_ret = torch.zeros((b,), device=dev, dtype=torch.float32)
    discount = 1.0
    alive = torch.ones((b,), device=dev, dtype=torch.bool)
    early_ok = torch.ones((b,), device=dev, dtype=torch.bool)
    sim_failed = torch.zeros((b,), device=dev, dtype=torch.bool)
    term_0 = torch.zeros((b,), device=dev, dtype=torch.bool)
    boot_mask = torch.ones((b,), device=dev, dtype=torch.bool)

    kin = None
    bm_parts: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    ws_cur = ws

    for step_idx in range(k_steps):
        if step_idx == 0:
            a_k = a_0
            ent_bonus = None
        else:
            if is_task_engine:
                assert bm_parts is not None
                aobs_k, _ = task.build_obs_from_bm_parts(
                    bm_parts[0],
                    bm_parts[1],
                    bm_parts[2],
                    frame,
                    friction,
                    enc_bias,
                    com,
                    add_obs_noise=False,
                )
            else:
                assert kin is not None
                aobs_k, _ = task.compute_obs_diff(
                    q,
                    v,
                    kin.xpos,
                    kin.xquat_wxyz,
                    prev_a,
                    frame,
                    friction,
                    enc_bias,
                    com,
                    add_obs_noise=False,
                )
            if deterministic_target_actor:
                mean_k, _ = actor.get_mean_and_std(aobs_k, training=False)
                a_k = torch.tanh(mean_k.float())
                ent_bonus = None
            else:
                eps_k = (
                    eps_list[step_idx - 1]
                    if eps_list is not None
                    else torch.randn((b, task.action_dim), device=dev, dtype=torch.float32)
                )
                a_k, info_k = actor.sample_with_eps(aobs_k, eps_k, training=False)
                ent_bonus = -alpha_f * info_k["log_prob"]
            # NablaPO per-step median cotangent clip for multi-step stability
            if kappa > 0.0:
                a_k = (
                    sim_sob.clip_rows_to_median(a_k, kappa=kappa)
                    if is_task_engine
                    else clip_rows_to_median(a_k, kappa=kappa)
                )

        a_nm = task.policy_to_nm_action(a_k)
        frame_next = torch.minimum(frame + 1, task.ref_last[frame])
        ep_next = ep + 1

        if is_task_engine:
            base = task.action_base(frame)
            ctrl = sim_sob.ctrl_of(a_nm, base)
            slot = step_idx if step_idx < int(sim_sob.max_horizon) else -1
            q_next, v_next, ws_next, xpos, xquat_wxyz, cvel = sim_sob.step_kin_diff(
                q, v, ws_cur, ctrl, friction, com, slot=slot
            )
            rew_cu, tp_cu, term_f, prop, anc, rerr = sim_sob.bm_obs_rew_diff(
                q_next,
                v_next,
                xpos,
                xquat_wxyz,
                cvel,
                a_nm,
                prev_a,
                enc_bias,
                task.ref_qpos_xyzw[frame_next],
                task.ref_qpos_xyzw[frame],
                base,
                task.ref_body_pos[frame_next],
                task.ref_body_quat[frame_next],
                task.ref_body_lin[frame_next],
                task.ref_body_ang[frame_next],
                is_fresh,
            )
            r_raw = (rew_cu + tp_cu) if term_penalty is not None else rew_cu
            bm_parts = (prop, anc, rerr)
            ws_cur = ws_next
            with torch.no_grad():
                bad_k = (~torch.isfinite(q_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1))
                sim_failed = sim_failed | bad_k
                term_k = (term_f > 0.5) | bad_k
        else:
            ctrl = task.ctrl_of(a_nm, frame)
            q_next, v_next = sim_sob.step(q, v, ctrl, clear_ws=False)
            kin_next = sim_sob.kinematics(q_next, v_next)
            r_raw = task.compute_reward_diff(
                q_next,
                kin_next.xpos,
                kin_next.xquat_wxyz,
                kin_next.cvel,
                a_nm,
                prev_a,
                frame,
                frame_next,
                is_fresh,
                term_penalty=term_penalty,
                return_terms=False,
            )
            assert isinstance(r_raw, torch.Tensor)
            kin = kin_next
            with torch.no_grad():
                term_k, _, _ = task.compute_terminated(q_next, v_next, frame_next)
                fail_k = sim_sob.failed_mask
                sim_failed = sim_failed | fail_k
                term_k = term_k | fail_k

        step_val = r_raw * rscale_f
        if ent_bonus is not None:
            step_val = step_val + ent_bonus

        with torch.no_grad():
            cend_k = task.clip_ended(frame_next)
            tout_k = ep_next >= int(max_episode_steps)
            done_k = term_k | cend_k | tout_k
            if step_idx == 0:
                term_0 = term_k
            if step_idx < k_steps - 1:
                early_ok = early_ok & (~(alive & done_k))
            else:
                boot_mask = alive & (~term_k)

        acc_ret = acc_ret + torch.where(alive, discount * step_val, torch.zeros_like(step_val))
        discount *= float(gamma)

        # Advance differentiable state
        q, v = q_next, v_next
        prev_a = a_nm
        frame, ep = frame_next, ep_next
        is_fresh = torch.zeros_like(is_fresh)
        alive = alive & (~done_k)

    # Terminal step K bootstrap through frozen actor + frozen target_critic (training=False!)
    if is_task_engine:
        assert bm_parts is not None
        next_aobs_k, next_cobs_k = task.build_obs_from_bm_parts(
            bm_parts[0],
            bm_parts[1],
            bm_parts[2],
            frame,
            friction,
            enc_bias,
            com,
            add_obs_noise=False,
        )
    else:
        assert kin is not None
        next_aobs_k, next_cobs_k = task.compute_obs_diff(
            q,
            v,
            kin.xpos,
            kin.xquat_wxyz,
            prev_a,
            frame,
            friction,
            enc_bias,
            com,
            add_obs_noise=False,
        )
    if deterministic_target_actor:
        mean_next, _ = actor.get_mean_and_std(next_aobs_k, training=False)
        a_next = torch.tanh(mean_next.float())
        logp_next = None
    else:
        eps_final = (
            eps_list[k_steps - 1]
            if eps_list is not None
            else torch.randn((b, task.action_dim), device=dev, dtype=torch.float32)
        )
        a_next, info_next = actor.sample_with_eps(next_aobs_k, eps_final, training=False)
        logp_next = info_next["log_prob"]

    q_next_vals = target_critic.forward_values(next_cobs_k, a_next, training=False)  # [2, B]
    if grad_q_agg == "mean":
        q_grad = 0.5 * (q_next_vals[0] + q_next_vals[1])
    else:
        q_grad = torch.minimum(q_next_vals[0], q_next_vals[1])

    v_soft_k = q_grad if logp_next is None else (q_grad - alpha_f * logp_next)
    y_grad_src = acc_ret + torch.where(boot_mask, discount * v_soft_k, torch.zeros_like(v_soft_k))
    return y_grad_src, term_0, early_ok, sim_failed


def compute_sobolev_target_grad(
    *,
    sim_sob: Any,
    task: G1TrackingTask,
    actor: FlashSACActor,
    target_critic: FlashSACDoubleCritic,
    alpha: torch.Tensor,
    reward_scale: torch.Tensor,
    phys_batch: dict[str, torch.Tensor],
    a_0_override: torch.Tensor | None = None,
    gamma: float = 0.99,
    sobolev_horizon: int = 1,
    grad_q_agg: str = "mean",
    kappa: float = 3.0,
    term_penalty: tuple[float, float, float] | None = None,
    max_episode_steps: int = 500,
    deterministic_target_actor: bool = False,
    eps_list: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute stabilized exact analytical Sobolev target gradients ``grad_{a_0} y_soft``.

    Temporarily freezes actor parameters so autograd computes ONLY ``d y_soft / d a_0``
    (zero wasted weight-gradient GEMMs on actor or target_critic). Runs strictly in FP32.

    Returns:
        ``(g_a_targ [B, D_a], valid_mask [B], stats_dict)``
    """
    actor_params = list(actor.parameters())
    actor_req = [p.requires_grad for p in actor_params]
    tgt_params = list(target_critic.parameters())
    tgt_req = [p.requires_grad for p in tgt_params]
    for p in actor_params:
        p.requires_grad_(False)
    for p in tgt_params:
        p.requires_grad_(False)

    try:
        with torch.amp.autocast("cuda", enabled=False):
            a_src = phys_batch["action"] if a_0_override is None else a_0_override
            a_0 = a_src.detach().float().clone().requires_grad_(True)
            y_grad_src, term_0, early_ok, sim_failed = evaluate_sobolev_target_value(
                a_0,
                sim_sob=sim_sob,
                task=task,
                actor=actor,
                target_critic=target_critic,
                alpha=alpha,
                reward_scale=reward_scale,
                phys_batch=phys_batch,
                gamma=gamma,
                sobolev_horizon=sobolev_horizon,
                grad_q_agg=grad_q_agg,
                kappa=kappa,
                term_penalty=term_penalty,
                max_episode_steps=max_episode_steps,
                deterministic_target_actor=deterministic_target_actor,
                eps_list=eps_list,
            )
            g_a_raw = torch.autograd.grad(y_grad_src.sum(), a_0, create_graph=False)[0]
    finally:
        for p, flag in zip(actor_params, actor_req, strict=True):
            p.requires_grad_(flag)
        for p, flag in zip(tgt_params, tgt_req, strict=True):
            p.requires_grad_(flag)

    with torch.no_grad():
        adj_failed = getattr(sim_sob, "adj_failed_mask", None)
        adj_ok = (~adj_failed) if adj_failed is not None else torch.ones_like(term_0)
        base_valid = (~term_0) & early_ok & (~sim_failed) & adj_ok
        finite_row = torch.isfinite(g_a_raw).all(dim=-1)
        valid_mask = base_valid & finite_row
        nonfin_frac = (~finite_row).float().mean()

        if hasattr(sim_sob, "median_clip_inplace") and kappa > 0.0:
            g_a_targ = torch.where(
                valid_mask.unsqueeze(-1), g_a_raw.detach(), torch.zeros_like(g_a_raw)
            ).contiguous()
            clip_stats = torch.zeros((2,), device=g_a_targ.device, dtype=torch.float32)
            sim_sob.median_clip_inplace(g_a_targ, kappa=kappa, stats_out=clip_stats)
            clip_frac = clip_stats[0]
        else:
            g_a_targ, valid_mask, clip_frac, nonfin_frac = clip_grad_rows_to_median(
                g_a_raw.detach(), base_valid, kappa=kappa
            )

        targ_norms = torch.linalg.norm(g_a_targ, dim=-1)
        denom = valid_mask.float().sum().clamp_min(1.0)
        mean_targ_norm = (targ_norms * valid_mask.float()).sum() / denom
        stats = {
            "sobolev_clip_frac": clip_frac.detach(),
            "sobolev_nonfin_frac": nonfin_frac.detach(),
            "sobolev_valid_frac": valid_mask.float().mean().detach(),
            "sobolev_grad_norm_targ": mean_targ_norm.detach(),
        }
    return g_a_targ.detach(), valid_mask.detach(), stats


# ---------------------------------------------------------------------------
# Second-Order Differentiable Sobolev Critic Loss (FP32, create_graph=True)
# ---------------------------------------------------------------------------


def compute_sobolev_critic_loss(
    critic: FlashSACDoubleCritic,
    cobs: torch.Tensor,
    actions: torch.Tensor,
    g_a_targ: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    loss_type: str = "huber_cos",
    huber_delta: float = 1.0,
    cos_weight: float = 0.25,
    bn_train: bool = False,
    grad_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute second-order differentiable Sobolev critic loss matching ``grad_a Q_phi`` to ``g_a_targ``.

    Uses ``critic.forward_values_per_member`` so both ensemble members' action gradients
    are computed in a single forward + single ``autograd.grad(..., create_graph=True)`` call.
    Always runs in FP32 for exact second-order curvature gradients.

    When ``grad_scale`` (a detached running scalar RMS of ``||g_a_targ||_2``) is provided,
    both predicted and target gradients are scaled by ``1 / max(grad_scale, 1e-4)`` so the
    Sobolev objective remains O(1) invariant to RewardNormalizer scale shifts without any
    per-sample ``1 / ||g_pred||`` flat-Q collapse.
    """
    if loss_type not in ("mse", "huber", "huber_cos"):
        raise ValueError(f"Unknown sobolev loss_type={loss_type!r}; expected mse, huber, huber_cos")

    with torch.amp.autocast("cuda", enabled=False):
        cobs_f = cobs.detach().float()
        e_num = critic.num_qs
        a_ens = (
            actions.detach()
            .float()
            .unsqueeze(0)
            .expand(e_num, -1, -1)
            .clone()
            .requires_grad_(True)
        )
        q_vals = critic.forward_values_per_member(cobs_f, a_ens, training=bn_train)  # [E, B]
        g_a_pred = torch.autograd.grad(q_vals.sum(), a_ens, create_graph=True)[0]  # [E, B, D_a]

        g_targ = g_a_targ.detach().float().unsqueeze(0)  # [1, B, D_a]
        w = valid_mask.detach().float()  # [B]
        denom = w.sum().clamp_min(1.0)

        if grad_scale is not None:
            inv_s = 1.0 / grad_scale.detach().float().clamp_min(1e-4)
            g_pred_s = g_a_pred * inv_s
            g_targ_s = g_targ * inv_s
        else:
            g_pred_s = g_a_pred
            g_targ_s = g_targ

        if loss_type == "mse":
            # Exact arXiv:2511.19165 Eq. (5) squared L2 norm ||grad_a Q - grad_a y||_2^2
            per_row = ((g_pred_s - g_targ_s) ** 2).sum(dim=-1)  # [E, B]
            loss_mag = (per_row * w.unsqueeze(0)).sum(dim=-1).mean() / denom
            loss = loss_mag
        elif loss_type == "huber":
            per_row = F.huber_loss(
                g_pred_s,
                g_targ_s.expand_as(g_pred_s),
                reduction="none",
                delta=float(huber_delta),
            ).sum(dim=-1)
            loss_mag = (per_row * w.unsqueeze(0)).sum(dim=-1).mean() / denom
            loss = loss_mag
        else:  # huber_cos (magnitude-weighted cosine avoids 1/||gP|| flat-Q collapse!)
            per_row = F.huber_loss(
                g_pred_s,
                g_targ_s.expand_as(g_pred_s),
                reduction="none",
                delta=float(huber_delta),
            ).sum(dim=-1)
            loss_mag = (per_row * w.unsqueeze(0)).sum(dim=-1).mean() / denom

            pred_norm = torch.sqrt((g_pred_s * g_pred_s).sum(dim=-1) + 1e-8)  # [E, B]
            targ_norm = torch.sqrt((g_targ_s * g_targ_s).sum(dim=-1) + 1e-8)  # [1, B]
            cos = (g_pred_s * g_targ_s).sum(dim=-1) / (pred_norm * targ_norm)  # [E, B]
            cos_w = (valid_mask.detach() & (targ_norm.squeeze(0) > 1e-5)).float() * targ_norm.squeeze(0).detach()
            loss_cos = ((1.0 - cos) * cos_w.unsqueeze(0)).sum(dim=-1).mean() / denom
            loss = loss_mag + float(cos_weight) * loss_cos

    with torch.no_grad():
        pred_n = torch.linalg.norm(g_a_pred.detach(), dim=-1)  # [E, B]
        targ_n = torch.linalg.norm(g_a_targ.detach().float(), dim=-1)  # [B]
        cos_mask = (valid_mask & (targ_n > 1e-5)).float()
        cos_d = cos_mask.sum().clamp_min(1.0)
        cos_sim = (
            ((g_a_pred.detach() * g_a_targ.detach().float().unsqueeze(0)).sum(dim=-1))
            / (pred_n.clamp_min(1e-8) * targ_n.unsqueeze(0).clamp_min(1e-8))
        )
        mean_cos = (cos_sim * cos_mask.unsqueeze(0)).sum(dim=-1).mean() / cos_d
        mean_pred_norm = (pred_n * w.unsqueeze(0)).sum(dim=-1).mean() / denom
        mean_targ_norm = (targ_n * w).sum() / denom
        metrics = {
            "sobolev_loss": loss.detach(),
            "sobolev_cos_sim": mean_cos.detach(),
            "sobolev_grad_norm_pred": mean_pred_norm.detach(),
            "sobolev_grad_norm_targ": mean_targ_norm.detach(),
        }
    return loss, metrics


def compute_sobolev_loss_sa(
    critic: FlashSACDoubleCritic,
    obs: torch.Tensor,
    actions: torch.Tensor,
    g_s_targ: torch.Tensor | None,
    g_a_targ: torch.Tensor | None,
    *,
    lambda_s: float = 0.0,
    lambda_a: float = 1.0,
    bn_train: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """General state+action Sobolev MSE loss (used for exact 2511.19165 1D toy benchmark)."""
    with torch.amp.autocast("cuda", enabled=False):
        e_num = critic.num_qs
        s_ens = obs.detach().float().unsqueeze(0).expand(e_num, -1, -1).clone().requires_grad_(True)
        a_ens = actions.detach().float().unsqueeze(0).expand(e_num, -1, -1).clone().requires_grad_(True)
        x_ens = torch.cat((s_ens, a_ens), dim=-1)
        x = critic.post_norm(critic._encode_trunk_ens(x_ens, training=bn_train))
        q_vals = critic.predictor.forward_values(x)  # type: ignore[union-attr]
        g_s_pred, g_a_pred = torch.autograd.grad(
            q_vals.sum(), (s_ens, a_ens), create_graph=True
        )
        loss = torch.zeros((), device=obs.device, dtype=torch.float32)
        info: dict[str, torch.Tensor] = {}
        if lambda_s > 0.0 and g_s_targ is not None:
            ls = ((g_s_pred - g_s_targ.detach().float().unsqueeze(0)) ** 2).mean()
            loss = loss + float(lambda_s) * ls
            info["sobolev_s_mse"] = ls.detach()
        if lambda_a > 0.0 and g_a_targ is not None:
            la = ((g_a_pred - g_a_targ.detach().float().unsqueeze(0)) ** 2).mean()
            loss = loss + float(lambda_a) * la
            info["sobolev_a_mse"] = la.detach()
    return loss, info
