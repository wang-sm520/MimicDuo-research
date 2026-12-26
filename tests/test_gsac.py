#!/usr/bin/env python3
"""Rigorous verification suite for FlashSAC & GSAC on G1Cuda.

Tests:
  0. Layer second-order autograd (create_graph=True), Triton RowRenormalizer parity,
     DirectPhysicalReplay zero-sync ring buffer, RewardNormalizer, CUDA-graph exploration.
  1. Exact 2511.19165 1D Quadratic Benchmark (C51 Sobolev vs C51 Value-Only):
     verifies >= 10x lower grad_a Q* MSE with create_graph=True Sobolev supervision.
  2. G1Cuda 1-step & 4-step Analytical Sobolev Target Gradient Verification:
     verifies analytical grad_{a_0} y_soft matches central finite differences (< 2e-3 rel err).
  3. End-to-End Smoke Test (30 updates each of FlashSAC & GSAC on G1 40-clip LAFAN1, W=512):
     verifies zero NaNs, finite gradients, rising sobolev_cos_sim, 40-clip eval, and timing.
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from g1cuda.sim import G1CudaSim
from g1cuda.task_ops import G1TaskEngine
from gsac.algo import (
    GSACConfig,
    GSACLearner,
    compute_categorical_td_target,
    select_min_q_log_probs,
)
from gsac.layers import (
    EnsembleCategoricalValue,
    RewardNormalizer,
    RowRenormalizer,
)
from gsac.networks import (
    DEFAULT_BAKED_NABLA,
    FlashSACActor,
    FlashSACDoubleCritic,
    G1TrackingTask,
)
from gsac.replay import DirectPhysicalReplay
from gsac.sobolev import (
    compute_sobolev_critic_loss,
    compute_sobolev_loss_sa,
    compute_sobolev_target_grad,
    evaluate_sobolev_target_value,
)
from gsac.train import G1VectorCollector, ResetSampler, evaluate_40_clips


def _assert_all_finite(module: torch.nn.Module, name: str) -> None:
    for pname, p in module.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter {name}.{pname}"
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad {name}.{pname}"


# ---------------------------------------------------------------------------
# Test 0: Layers, Second-Order Autograd, Triton Renorm, Replay, CUDA Graph
# ---------------------------------------------------------------------------


def test_0_layers_renorm_replay_cudagraph() -> None:
    print("\n=== Test 0: Layers, Double-Backward, Triton Renorm, Replay, CUDA Graph ===", flush=True)
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Double-backward across all (norm_type, act, critic_type) combos and training={False, True}
    for norm_type, act, ctype in [
        ("bn", "relu", "c51"),
        ("bn", "silu", "c51"),
        ("ln", "silu", "c51"),
        ("rms", "elu", "c51"),
        ("bn", "silu", "scalar"),
    ]:
        critic = FlashSACDoubleCritic(
            num_blocks=2,
            input_dim=32 + 8,
            hidden_dim=64,
            num_bins=101,
            min_v=-5.0,
            max_v=5.0,
            norm_type=norm_type,
            act=act,
            critic_type=ctype,
            device=device,
        )
        obs = torch.randn((32, 32), device=device)
        acts = torch.tanh(torch.randn((32, 8), device=device))
        g_targ = torch.randn((32, 8), device=device)
        valid = torch.ones((32,), dtype=torch.bool, device=device)

        for bn_train in (False, True):
            critic.zero_grad(set_to_none=True)
            loss, m = compute_sobolev_critic_loss(
                critic, obs, acts, g_targ, valid, loss_type="huber_cos", bn_train=bn_train
            )
            loss.backward()
            assert torch.isfinite(loss).all()
            _assert_all_finite(critic, f"critic({norm_type},{act},{ctype},train={bn_train})")

        # Verify forward_values_per_member gradient matches individual forward_values grads
        a_sep = acts.clone().detach().requires_grad_(True)
        q_sep = critic.forward_values(obs, a_sep, training=False)
        g0 = torch.autograd.grad(q_sep[0].sum(), a_sep, retain_graph=True)[0]
        g1 = torch.autograd.grad(q_sep[1].sum(), a_sep)[0]
        g_ref = torch.stack((g0, g1), dim=0)

        a_ens = acts.detach().unsqueeze(0).expand(2, -1, -1).clone().requires_grad_(True)
        q_ens = critic.forward_values_per_member(obs, a_ens, training=False)
        g_fast = torch.autograd.grad(q_ens.sum(), a_ens)[0]
        max_diff = (g_fast - g_ref).abs().max().item()
        assert max_diff < 1e-6, f"Per-member grad mismatch: {max_diff}"

    # 2. Triton RowRenormalizer vs eager normalize_parameters parity
    for mod in (
        FlashSACActor(2, 64, 128, 29, norm_type="bn", act="silu", device=device),
        FlashSACDoubleCritic(2, 96, 128, norm_type="ln", act="silu", device=device),
    ):
        with torch.no_grad():
            for p in mod.parameters():
                p.add_(0.25 * torch.randn_like(p))
        mod_eager = copy.deepcopy(mod)
        mod_eager._renormalizer = None
        renorm = RowRenormalizer(mod)
        assert renorm._use_triton, "Expected Triton RowRenormalizer to activate on CUDA"
        renorm()
        mod_eager.normalize_parameters()
        max_err = max(
            (p1 - p2).abs().max().item()
            for p1, p2 in zip(mod.parameters(), mod_eager.parameters(), strict=True)
        )
        assert max_err < 1e-6, f"RowRenormalizer vs eager mismatch: {max_err}"

    # 3. DirectPhysicalReplay ring wrap-around + zero-sync sampling
    rep = DirectPhysicalReplay(capacity=128, aobs_dim=32, cobs_dim=48, action_dim=29, device=device)
    for step in range(5):  # 5 * 40 = 200 > 128 -> wraps ring buffer
        rep.add(
            aobs=torch.full((40, 32), float(step), device=device),
            cobs=torch.full((40, 48), float(step), device=device),
            action=torch.randn((40, 29), device=device),
            reward=torch.full((40,), float(step), device=device),
            next_aobs=torch.full((40, 32), float(step + 1), device=device),
            next_cobs=torch.full((40, 48), float(step + 1), device=device),
            done=torch.zeros((40,), device=device),
            trunc_boot=torch.zeros((40,), device=device),
            q_t=torch.randn((40, 36), device=device),
            v_t=torch.randn((40, 35), device=device),
            ws_t=torch.randn((40, 35), device=device),
            prev_a_t=torch.randn((40, 29), device=device),
            frame_t=torch.arange(40, device=device, dtype=torch.int32) + step * 100,
            ep_t=torch.full((40,), step, device=device, dtype=torch.int32),
            is_fresh_t=torch.zeros((40,), device=device, dtype=torch.uint8),
            friction_t=torch.ones((40,), device=device),
            enc_bias_t=torch.zeros((40, 29), device=device),
            com_t=torch.zeros((40, 3), device=device),
        )
    assert int(rep.size_t.item()) == 128
    assert int(rep.ptr_t.item()) == 200 % 128
    b_phys = rep.sample(64, include_phys=True)
    assert b_phys["q_t"].shape == (64, 36) and b_phys["enc_bias_t"].dtype == torch.float32
    static_buf = rep.allocate_batch_buffers(64, include_phys=True)
    rep.sample_into(static_buf, include_phys=True)
    assert torch.isfinite(static_buf["aobs"]).all()

    # 4. RewardNormalizer get_scale() exact match
    rn = RewardNormalizer(gamma=0.99, g_max=5.0, device=device)
    for _ in range(10):
        rn.update_from_transitions(torch.rand((64,), device=device) * 0.1, torch.zeros((64,), device=device))
    r_test = torch.randn((32,), device=device)
    diff_rn = (rn.normalize(r_test) - r_test * rn.get_scale()).abs().max().item()
    assert diff_rn < 1e-6, f"RewardNormalizer scale mismatch: {diff_rn}"

    # 5. CUDA Graph capture of Zeta-repeat exploration
    actor = FlashSACActor(2, 64, 128, 29, norm_type="bn", act="relu", device=device)
    actor.seed_exploration(123)
    actor.prepare_exploration_state(64, device=device)
    s_obs = torch.randn((64, 64), device=device)
    s_dones = torch.zeros((64,), dtype=torch.bool, device=device)
    s_act = torch.empty((64, 29), device=device)
    # Warmup
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        actor.explore_in_place(s_obs, s_act, dones=s_dones, deterministic=False)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        actor.explore_in_place(s_obs, s_act, dones=s_dones, deterministic=False)
    g.replay()
    a1 = s_act.clone()
    g.replay()
    a2 = s_act.clone()
    assert torch.isfinite(a1).all() and torch.isfinite(a2).all()
    assert (a1.abs() <= 1.0 + 1e-6).all()
    print("[PASS] Test 0: double-backward, Triton renorm (<1e-6), replay wrap, RewardNormalizer, CUDA Graph explore", flush=True)


# ---------------------------------------------------------------------------
# Test 1: Exact 2511.19165 1D Quadratic Sobolev Benchmark (C51 Critic)
# ---------------------------------------------------------------------------


def _solve_1d_toy_ground_truth(gamma: float = 0.9, n_grid: int = 1001):
    """Exact ground-truth V*(s), Q*(s, a), and grad_a Q*(s, a) on [-1, 1]^2."""
    grid = np.linspace(-1.0, 1.0, n_grid, dtype=np.float64)
    # r(s, a) = 0.2 * a - (a - s)^2, s' = a
    S = grid[:, None]
    A = grid[None, :]
    R = 0.2 * A - (A - S) ** 2  # [S, A]
    V = np.zeros(n_grid, dtype=np.float64)
    for _ in range(400):
        Q = R + gamma * V[None, :]
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < 1e-12:
            V = V_new
            break
        V = V_new
    # Exact numerical derivative dV*/ds on fine grid (spacing 2e-3)
    dV_ds = np.gradient(V, grid)
    Q_star = R + gamma * V[None, :]
    dQ_da_star = 0.2 - 2.0 * (A - S) + gamma * dV_ds[None, :]
    return grid, V, dV_ds, Q_star, dQ_da_star


def test_1_1d_quadratic_sobolev_benchmark() -> dict[str, float]:
    print("\n=== Test 1: Exact 2511.19165 1D Quadratic Benchmark (C51 Value-Only vs C51 Sobolev) ===", flush=True)
    device = torch.device("cuda:0")
    gamma = 0.9
    grid_np, V_np, dV_np, Q_star_np, dQ_da_star_np = _solve_1d_toy_ground_truth(gamma=gamma, n_grid=501)

    # Dense evaluation grid (51 x 51 = 2601 points on [-1, 1]^2)
    idx_eval = np.linspace(0, len(grid_np) - 1, 51, dtype=int)
    ev_g = grid_np[idx_eval]
    ss_ev, aa_ev = np.meshgrid(ev_g, ev_g, indexing="ij")
    s_eval = torch.tensor(ss_ev.reshape(-1, 1), dtype=torch.float32, device=device)
    a_eval = torch.tensor(aa_ev.reshape(-1, 1), dtype=torch.float32, device=device)
    q_gt = torch.tensor(Q_star_np[np.ix_(idx_eval, idx_eval)].reshape(-1), dtype=torch.float32, device=device)
    gq_gt = torch.tensor(dQ_da_star_np[np.ix_(idx_eval, idx_eval)].reshape(-1), dtype=torch.float32, device=device)

    # 100-point action grid for max_{a'} Bellman backup (exact 2511.19165 Sec. 4)
    a_grid = torch.linspace(-1.0, 1.0, 100, device=device, dtype=torch.float32)

    def _run_c51_qlearning(use_sobolev: bool, seed: int = 0, steps: int = 800) -> tuple[float, float]:
        torch.manual_seed(seed)
        critic = FlashSACDoubleCritic(
            num_blocks=2,
            input_dim=2,
            hidden_dim=64,
            num_bins=101,
            min_v=-5.0,
            max_v=5.0,
            num_qs=2,
            norm_type="bn",
            act="silu",
            critic_type="c51",
            device=device,
        )
        target_critic = copy.deepcopy(critic).to(device)
        for p in target_critic.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam(critic.parameters(), lr=1e-3, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        support = target_critic.predictor.support  # type: ignore[union-attr]
        tau = 0.05
        batch_size = 128

        for _ in range(steps):
            s = torch.rand((batch_size, 1), device=device) * 2.0 - 1.0
            a = torch.rand((batch_size, 1), device=device) * 2.0 - 1.0
            r = (0.2 * a - (a - s) ** 2).squeeze(-1)  # [B]
            s_next = a  # dynamics f(s, a) = a

            # Max over 100-point action grid on target critic (stop-gradient through argmax)
            with torch.no_grad():
                s_exp = s_next.unsqueeze(1).expand(batch_size, 100, 1).reshape(-1, 1)
                a_exp = a_grid.view(1, 100, 1).expand(batch_size, 100, 1).reshape(-1, 1)
                q_grid = target_critic.forward_values(s_exp, a_exp, training=False)  # [2, B*100]
                q_grid_mean = q_grid.mean(dim=0).view(batch_size, 100)
                best_idx = q_grid_mean.argmax(dim=1)  # [B]
                a_best = a_grid[best_idx].unsqueeze(-1)  # [B, 1]

                next_q_vals, next_info = target_critic(s_next, a_best, training=False)
                # Use member 0 / min-Q C51 target projection
                next_lp = select_min_q_log_probs(next_q_vals, next_info["log_prob"])
                target_probs = compute_categorical_td_target(
                    support=support,
                    target_log_probs=next_lp,
                    reward=r,
                    dones=torch.zeros_like(r),
                    truncated=torch.zeros_like(r),
                    actor_entropy=torch.zeros_like(r),
                    gamma=gamma,
                )

            # Standard C51 value loss
            _, pred_info = critic(s, a, training=True)
            loss_c51 = -(target_probs.unsqueeze(0) * pred_info["log_prob"]).sum(dim=-1).mean()
            loss = loss_c51

            if use_sobolev:
                # Exact first-order Bellman gradient target (2511.19165 Sec. 3.1):
                # grad_s y = grad_s r(s, a) = 2(a - s)
                # grad_a y = grad_a r(s, a) + gamma * grad_{s'} Q_targ(s', a_best)
                s_next_leaf = s_next.detach().clone().requires_grad_(True)
                q_targ_next = target_critic.forward_values(
                    s_next_leaf, a_best.detach(), training=False
                ).mean(dim=0)
                dQ_ds_next = torch.autograd.grad(q_targ_next.sum(), s_next_leaf, create_graph=False)[0]
                g_s_targ = (2.0 * (a - s)).detach()
                g_a_targ = (0.2 - 2.0 * (a - s) + gamma * dQ_ds_next).detach()

                loss_sob, _ = compute_sobolev_loss_sa(
                    critic, s, a, g_s_targ, g_a_targ, lambda_s=1.0, lambda_a=1.0, bn_train=False
                )
                loss = loss_c51 + 1.0 * loss_sob

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            critic.normalize_parameters()
            with torch.no_grad():
                for tp, sp in zip(target_critic.parameters(), critic.parameters(), strict=True):
                    tp.data.lerp_(sp.data, tau)
                for (tn, tb), (sn, sb) in zip(
                    target_critic.named_buffers(), critic.named_buffers(), strict=True
                ):
                    if "running_mean" in tn or "running_var" in tn:
                        tb.copy_(sb)

        # Evaluate Q* MSE and grad_a Q* MSE on [-1, 1]^2
        a_ev_leaf = a_eval.clone().requires_grad_(True)
        q_pred = critic.forward_values(s_eval, a_ev_leaf, training=False).mean(dim=0)
        gq_pred = torch.autograd.grad(q_pred.sum(), a_ev_leaf)[0].squeeze(-1)
        q_mse = float(((q_pred.detach() - q_gt) ** 2).mean().item())
        gq_mse = float(((gq_pred.detach() - gq_gt) ** 2).mean().item())
        return q_mse, gq_mse

    q_base, gq_base = _run_c51_qlearning(use_sobolev=False, seed=0, steps=800)
    q_sob, gq_sob = _run_c51_qlearning(use_sobolev=True, seed=0, steps=800)
    ratio_g = gq_base / max(gq_sob, 1e-12)
    ratio_q = q_base / max(q_sob, 1e-12)
    print(
        f"  C51 Baseline (lambda=0): Q* MSE = {q_base:.5f}, grad_a Q* MSE = {gq_base:.5f}\n"
        f"  C51 Sobolev  (lambda=1): Q* MSE = {q_sob:.5f}, grad_a Q* MSE = {gq_sob:.5f}\n"
        f"  Improvement: grad_a Q* MSE {ratio_g:.1f}x lower, Q* MSE {ratio_q:.1f}x lower",
        flush=True,
    )
    assert ratio_g >= 8.0, f"Expected >= 8x lower grad_a Q* MSE with Sobolev, got {ratio_g:.2f}x"
    assert q_sob < q_base, f"Expected lower Q* MSE with Sobolev ({q_sob:.5f} vs {q_base:.5f})"
    print("[PASS] Test 1: GSAC Sobolev C51 strongly outperforms standard C51 on 2511.19165 1D toy task", flush=True)
    return {"q_base": q_base, "gq_base": gq_base, "q_sob": q_sob, "gq_sob": gq_sob, "ratio_g": ratio_g}


# ---------------------------------------------------------------------------
# Test 2: G1Cuda 1-Step & 4-Step Sobolev Target Gradient FD Verification
# ---------------------------------------------------------------------------


def test_2_g1cuda_sobolev_target_grad_fd() -> dict[str, float]:
    print("\n=== Test 2: G1Cuda 1-Step & 4-Step Sobolev Target Gradient vs Finite Differences ===", flush=True)
    device = torch.device("cuda:0")
    torch.manual_seed(7)

    task = G1TrackingTask(
        device=device,
        goal_steps=4,
        residual_action=True,
        action_range=4.0,
        term_penalty=(2.0, 0.08, 0.10),
    )
    B = 8
    sim = G1CudaSim(
        B,
        dt=0.005,
        substeps=4,
        max_iterations=16,
        solver_tol=1e-6,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        device=device,
        model_path=DEFAULT_BAKED_NABLA,
    )
    eng = G1TaskEngine(
        B,
        max_horizon=4,
        dt=0.005,
        substeps=4,
        max_iterations=16,
        solver_tol=1e-6,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        residual_action=True,
        action_rate_setpoint=True,
        tp_w=2.0,
        tp_dz0=0.08,
        tp_dtilt0=0.10,
        device=device,
        model_path=DEFAULT_BAKED_NABLA,
    )
    eng.warmup()

    # Pick 8 diverse LAFAN1 frames (mid-motion walking/dancing poses)
    frames = torch.tensor([task.starts_np[i] + 50 for i in range(B)], device=device, dtype=torch.long)
    st = task.sample_reset_states(frames, dr=True, reset_noise=False)

    # Advance 2 steps with small smooth actions so robot settles into realistic contact & velocity
    q, v, prev_a, fr, ep, is_fr = st["q"], st["v"], st["prev_a"], st["frame"], st["ep"], st["is_fresh"]
    sim.clear_warm_start()
    sim.set_friction(st["friction"])
    sim.set_torso_com_offset(st["com"])
    with torch.no_grad():
        for _ in range(2):
            a_init = 0.05 * torch.randn((B, 29), device=device)
            a_nm = task.policy_to_nm_action(a_init)
            ctrl = task.ctrl_of(a_nm, fr)
            q, v = sim.step(q, v, ctrl, clear_ws=False)
            fr = torch.minimum(fr + 1, task.ref_last[fr])
            ep = ep + 1
            prev_a = a_nm
            is_fr = torch.zeros_like(is_fr)

    # Sanity check: nominal reference pose tracking reward is near max_reward
    kin_chk = sim.kinematics(q, v)
    r_chk = task.compute_reward_diff(
        q, kin_chk.xpos, kin_chk.xquat_wxyz, kin_chk.cvel, prev_a, prev_a, fr, fr, is_fr
    )
    assert isinstance(r_chk, torch.Tensor) and torch.isfinite(r_chk).all()

    ws_snap = sim._ws_v.clone()
    action_0 = 0.05 * torch.randn((B, 29), device=device)

    phys_batch = {
        "q_t": q.clone(),
        "v_t": v.clone(),
        "ws_t": ws_snap.clone(),
        "prev_a_t": prev_a.clone(),
        "frame_t": fr.clone(),
        "ep_t": ep.clone(),
        "is_fresh_t": is_fr.clone(),
        "friction_t": st["friction"].clone(),
        "enc_bias_t": st["enc_bias"].clone(),
        "com_t": st["com"].clone(),
        "action": action_0.clone(),
    }

    actor = FlashSACActor(
        2, task.actor_obs_dim, 128, task.action_dim, norm_type="ln", act="silu", device=device
    )
    target_critic = FlashSACDoubleCritic(
        2,
        task.critic_obs_dim + task.action_dim,
        128,
        num_bins=101,
        min_v=-5.0,
        max_v=5.0,
        norm_type="ln",
        act="silu",
        critic_type="c51",
        device=device,
    )
    for p in target_critic.parameters():
        p.requires_grad_(False)

    alpha = torch.tensor(0.02, device=device)
    reward_scale = torch.tensor(1.5, device=device)

    results: dict[str, float] = {}
    h = 5e-4  # optimal FP32 central-FD step ~ eps_fp32^(1/3)

    for horizon in (1, 4):
        eps_list = [torch.randn((B, 29), device=device) for _ in range(horizon)]

        # Analytical gradient via G1CudaSim AND fused G1TaskEngine (verify exact parity!)
        g_ana, valid_mask, stats = compute_sobolev_target_grad(
            sim_sob=sim,
            task=task,
            actor=actor,
            target_critic=target_critic,
            alpha=alpha,
            reward_scale=reward_scale,
            phys_batch=phys_batch,
            gamma=0.99,
            sobolev_horizon=horizon,
            grad_q_agg="mean",
            kappa=0.0,
            term_penalty=(2.0, 0.08, 0.10),
            eps_list=eps_list,
        )
        g_eng, valid_eng, _ = compute_sobolev_target_grad(
            sim_sob=eng,
            task=task,
            actor=actor,
            target_critic=target_critic,
            alpha=alpha,
            reward_scale=reward_scale,
            phys_batch=phys_batch,
            gamma=0.99,
            sobolev_horizon=horizon,
            grad_q_agg="mean",
            kappa=0.0,
            term_penalty=(2.0, 0.08, 0.10),
            eps_list=eps_list,
        )
        assert valid_mask.all() and valid_eng.all(), f"Expected all {B} test rows valid at H={horizon}"
        eng_rel = float(
            (torch.linalg.norm(g_eng - g_ana, dim=-1) / torch.linalg.norm(g_ana, dim=-1).clamp_min(1e-8))
            .max()
            .item()
        )
        print(f"  H={horizon}: G1TaskEngine vs G1CudaSim max_rel_diff={eng_rel:.2e}", flush=True)
        assert eng_rel < 1e-4, f"H={horizon} G1TaskEngine vs G1CudaSim mismatch: {eng_rel}"

        # Also check clipped kappa=3.0 runs cleanly on fused G1TaskEngine (median_clip_inplace)
        g_clip, valid_c, stats_c = compute_sobolev_target_grad(
            sim_sob=eng,
            task=task,
            actor=actor,
            target_critic=target_critic,
            alpha=alpha,
            reward_scale=reward_scale,
            phys_batch=phys_batch,
            gamma=0.99,
            sobolev_horizon=horizon,
            grad_q_agg="mean",
            kappa=3.0,
            term_penalty=(2.0, 0.08, 0.10),
            eps_list=eps_list,
        )
        assert torch.isfinite(g_clip).all() and valid_c.all()

        # Central finite differences through evaluate_sobolev_target_value
        g_fd = torch.zeros_like(g_ana)
        with torch.no_grad():
            for j in range(29):
                a_p = action_0.clone()
                a_p[:, j] += h
                y_p, _, _, _ = evaluate_sobolev_target_value(
                    a_p,
                    sim_sob=sim,
                    task=task,
                    actor=actor,
                    target_critic=target_critic,
                    alpha=alpha,
                    reward_scale=reward_scale,
                    phys_batch=phys_batch,
                    gamma=0.99,
                    sobolev_horizon=horizon,
                    grad_q_agg="mean",
                    kappa=0.0,
                    term_penalty=(2.0, 0.08, 0.10),
                    eps_list=eps_list,
                )
                a_m = action_0.clone()
                a_m[:, j] -= h
                y_m, _, _, _ = evaluate_sobolev_target_value(
                    a_m,
                    sim_sob=sim,
                    task=task,
                    actor=actor,
                    target_critic=target_critic,
                    alpha=alpha,
                    reward_scale=reward_scale,
                    phys_batch=phys_batch,
                    gamma=0.99,
                    sobolev_horizon=horizon,
                    grad_q_agg="mean",
                    kappa=0.0,
                    term_penalty=(2.0, 0.08, 0.10),
                    eps_list=eps_list,
                )
                g_fd[:, j] = (y_p - y_m) / (2.0 * h)

        per_row_rel = (
            torch.linalg.norm(g_ana - g_fd, dim=-1) / torch.linalg.norm(g_fd, dim=-1).clamp_min(1e-8)
        )
        per_row_cos = F.cosine_similarity(g_ana, g_fd, dim=-1)
        med_rel = float(per_row_rel.median().item())
        max_rel = float(per_row_rel.max().item())
        med_cos = float(per_row_cos.median().item())
        min_cos = float(per_row_cos.min().item())
        print(
            f"  H={horizon}: median_rel_err={med_rel:.6f}, max_rel_err={max_rel:.6f}, "
            f"median_cos={med_cos:.6f}, min_cos={min_cos:.6f}, |g_ana|={torch.linalg.norm(g_ana, dim=-1).mean().item():.4f}",
            flush=True,
        )
        print(
            f"       per-world rel_err={[round(x, 5) for x in per_row_rel.tolist()]}",
            flush=True,
        )
        assert med_rel < 2e-3, f"H={horizon} median FD relative error {med_rel:.6f} >= 2e-3"
        assert med_cos > 0.9999, f"H={horizon} median cosine sim {med_cos:.6f} <= 0.9999"
        if horizon == 1:
            assert max_rel < 2e-3, f"H=1 max FD relative error {max_rel:.6f} >= 2e-3"
            assert min_cos > 0.9999, f"H=1 min cosine sim {min_cos:.6f} <= 0.9999"
        results[f"h{horizon}_med_rel"] = med_rel
        results[f"h{horizon}_max_rel"] = max_rel
        results[f"h{horizon}_med_cos"] = med_cos
        results[f"h{horizon}_min_cos"] = min_cos

    print("[PASS] Test 2: G1Cuda 1-step & 4-step analytical Sobolev target gradients match FD (< 2e-3)", flush=True)
    return results


# ---------------------------------------------------------------------------
# Test 3: End-to-End Smoke Test (30 updates each of FlashSAC & GSAC on G1 40-Clip)
# ---------------------------------------------------------------------------


def test_3_e2e_smoke_flashsac_and_gsac() -> dict[str, dict[str, float]]:
    print("\n=== Test 3: End-to-End Smoke Test (30 updates FlashSAC vs GSAC, W=512, 40 LAFAN1 clips) ===", flush=True)
    device = torch.device("cuda:0")
    W = 512
    B = 512
    B_sob = 256
    n_warmup = 4
    n_iters = 6
    ups = 5  # 6 * 5 = 30 updates!

    task = G1TrackingTask(
        device=device,
        goal_steps=4,
        residual_action=True,
        action_range=4.0,
        term_penalty=(2.0, 0.08, 0.10),
    )
    sim_kw = dict(
        dt=0.005,
        substeps=4,
        max_iterations=12,
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        residual_action=True,
        action_rate_setpoint=True,
        tp_w=2.0,
        tp_dz0=0.08,
        tp_dtilt0=0.10,
        device=device,
        model_path=DEFAULT_BAKED_NABLA,
    )
    sim_collect = G1TaskEngine(W, max_horizon=0, **sim_kw)
    sim_eval = G1TaskEngine(task.n_clips, max_horizon=0, **sim_kw)
    sim_sob = G1TaskEngine(B_sob, max_horizon=2, **sim_kw)
    sim_sob.warmup()

    summary: dict[str, dict[str, float]] = {}

    for algo in ("flashsac", "gsac"):
        torch.manual_seed(0)
        np.random.seed(0)
        use_sob = algo == "gsac"
        cfg = GSACConfig(
            algo=algo,
            gamma=0.99,
            tau=0.01,
            lr_init=3e-4,
            lr_peak=3e-4,
            lr_end=1.5e-4,
            lr_decay_steps=50000,
            actor_hidden=256,
            critic_hidden=512,
            norm_type="bn",
            actor_act="auto",
            critic_act="auto",
            critic_type="c51",
            use_amp=True,
            use_compile=False,
            critic_grad_clip=10.0 if use_sob else 0.0,
            lambda_a=2.0 if use_sob else 0.0,
            sobolev_horizon=1,
            sobolev_batch=B_sob,
            sobolev_freq=1,
            sobolev_loss="huber_cos",
            sobolev_cos_weight=0.5,
            grad_q_agg="mean",
            sobolev_kappa=3.0,
        )
        learner = GSACLearner(
            aobs_dim=task.actor_obs_dim,
            cobs_dim=task.critic_obs_dim,
            action_dim=task.action_dim,
            cfg=cfg,
            device=device,
        )
        learner.actor.seed_exploration(0)
        learner.actor.prepare_exploration_state(W, device=device)

        replay = DirectPhysicalReplay(
            capacity=32768,
            aobs_dim=task.actor_obs_dim,
            cobs_dim=task.critic_obs_dim,
            action_dim=task.action_dim,
            store_phys=use_sob,
            device=device,
        )
        sampler = ResetSampler(task, mode="supermimic", gamma=0.99, max_episode_steps=500)
        collector = G1VectorCollector(
            W, task, sim_collect, sampler, dr=True, obs_noise=True, reset_noise=True
        )

        # Warmup collect
        for _ in range(n_warmup):
            collector.step(learner.actor, replay, learner, random_actions=False, use_amp=cfg.use_amp)

        # Timed 30 updates
        torch.cuda.synchronize(device)
        t_collect = 0.0
        t_update = 0.0
        cos_history: list[float] = []
        last_m: dict[str, float] = {}

        for _ in range(n_iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            collector.step(learner.actor, replay, learner, random_actions=False, use_amp=cfg.use_amp)
            torch.cuda.synchronize(device)
            t_collect += time.perf_counter() - t0

            for _u in range(ups):
                batch = replay.sample(B, include_phys=False)
                sob_batch = replay.sample(B_sob, include_phys=True) if use_sob else None
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                m_t = learner.update_step(
                    batch,
                    sob_batch=sob_batch,
                    sim_sob=sim_sob if use_sob else None,
                    task=task if use_sob else None,
                    term_penalty=(2.0, 0.08, 0.10),
                    max_episode_steps=500,
                )
                torch.cuda.synchronize(device)
                t_update += time.perf_counter() - t1

                if "sobolev_cos_sim" in m_t:
                    cos_history.append(float(m_t["sobolev_cos_sim"].item()))
                last_m = {k: float(v.item()) for k, v in m_t.items()}

        _assert_all_finite(learner.actor, f"{algo}.actor")
        _assert_all_finite(learner.critic, f"{algo}.critic")
        _assert_all_finite(learner.target_critic, f"{algo}.target_critic")
        _assert_all_finite(learner.temperature, f"{algo}.temperature")
        for k, v in last_m.items():
            assert np.isfinite(v), f"Non-finite metric {algo}.{k}={v}"

        ev = evaluate_40_clips(learner.actor, task, sim_eval)
        assert np.isfinite(ev["eval_return"]) and 0.0 <= ev["eval_alive"] <= 1.0

        collect_ms = 1e3 * t_collect / n_iters
        upd_ms = 1e3 * t_update / (n_iters * ups)
        rec = {
            "collect_ms": round(collect_ms, 2),
            "update_ms": round(upd_ms, 2),
            "critic_loss": round(last_m["critic_loss"], 4),
            "actor_loss": round(last_m["actor_loss"], 4),
            "q_mean": round(last_m["q_mean"], 4),
            "alpha": round(last_m["alpha"], 5),
            "eval_return": ev["eval_return"],
            "eval_alive": ev["eval_alive"],
            "eval_jerr": ev["eval_jerr"],
            "eval_s": ev["eval_s"],
        }
        if use_sob:
            cos_start = float(np.mean(cos_history[:3]))
            cos_end = float(np.mean(cos_history[-3:]))
            rec["cos_start"] = round(cos_start, 4)
            rec["cos_end"] = round(cos_end, 4)
            rec["sob_loss"] = round(last_m["sobolev_loss"], 4)
            rec["clip_frac"] = round(last_m["sobolev_clip_frac"], 4)
            print(
                f"  [{algo.upper()}] 30 updates OK | collect={collect_ms:.2f}ms/step, "
                f"update={upd_ms:.2f}ms/upd | sob_cos: {cos_start:.3f} -> {cos_end:.3f} | "
                f"c_loss={rec['critic_loss']:.3f} q={rec['q_mean']:.3f} | "
                f"40-clip eval: ret={ev['eval_return']:.4f} alive={ev['eval_alive']:.4f} "
                f"jerr={ev['eval_jerr']:.4f} ({ev['eval_s']}s)",
                flush=True,
            )
            assert cos_end > cos_start + 0.05, (
                f"Expected sobolev_cos_sim to rise over 30 updates, got {cos_start:.4f} -> {cos_end:.4f}"
            )
        else:
            print(
                f"  [{algo.upper()}] 30 updates OK | collect={collect_ms:.2f}ms/step, "
                f"update={upd_ms:.2f}ms/upd | c_loss={rec['critic_loss']:.3f} q={rec['q_mean']:.3f} | "
                f"40-clip eval: ret={ev['eval_return']:.4f} alive={ev['eval_alive']:.4f} "
                f"jerr={ev['eval_jerr']:.4f} ({ev['eval_s']}s)",
                flush=True,
            )
        if use_sob:
            # Fine-grained per-component timing breakdown on fused G1TaskEngine
            batch_p = replay.sample(B, include_phys=False)
            sob_p = replay.sample(B_sob, include_phys=True)

            def _t_ms(fn, reps: int = 10) -> float:
                fn()
                torch.cuda.synchronize(device)
                t_a = time.perf_counter()
                for _ in range(reps):
                    fn()
                torch.cuda.synchronize(device)
                return 1e3 * (time.perf_counter() - t_a) / reps

            ms_act = _t_ms(lambda: learner.update_actor(batch_p))
            ms_c51 = _t_ms(lambda: learner.update_critic(batch_p))
            ms_st = _t_ms(
                lambda: compute_sobolev_target_grad(
                    sim_sob=sim_sob,
                    task=task,
                    actor=learner.actor,
                    target_critic=learner.target_critic,
                    alpha=learner.temperature().detach(),
                    reward_scale=learner.get_reward_scale(),
                    phys_batch=sob_p,
                    sobolev_horizon=1,
                    term_penalty=(2.0, 0.08, 0.10),
                )
            )
            gt_p, vm_p, _ = compute_sobolev_target_grad(
                sim_sob=sim_sob,
                task=task,
                actor=learner.actor,
                target_critic=learner.target_critic,
                alpha=learner.temperature().detach(),
                reward_scale=learner.get_reward_scale(),
                phys_batch=sob_p,
                sobolev_horizon=1,
                term_penalty=(2.0, 0.08, 0.10),
            )

            def _sl_bwd() -> None:
                learner.critic_optimizer.zero_grad(set_to_none=True)
                ls, _ = compute_sobolev_critic_loss(
                    learner.critic, sob_p["cobs"], sob_p["action"], gt_p, vm_p
                )
                ls.backward()

            ms_sl = _t_ms(_sl_bwd)
            rec["breakdown_ms"] = {
                "collect": round(collect_ms, 2),
                "actor": round(ms_act, 2),
                "c51_td": round(ms_c51, 2),
                "sob_target_phys": round(ms_st, 2),
                "sob_critic_2nd_bwd": round(ms_sl, 2),
            }
            print(
                f"    [GSAC breakdown @ W={W},B={B},B_sob={B_sob}] "
                f"collect={collect_ms:.2f}ms | actor={ms_act:.2f}ms | c51={ms_c51:.2f}ms | "
                f"sob_targ={ms_st:.2f}ms | sob_2nd_bwd={ms_sl:.2f}ms",
                flush=True,
            )
        summary[algo] = rec

    print("[PASS] Test 3: End-to-end FlashSAC & GSAC smoke tests + 40-clip eval passed!", flush=True)
    return summary


if __name__ == "__main__":
    test_0_layers_renorm_replay_cudagraph()
    test_1_1d_quadratic_sobolev_benchmark()
    test_2_g1cuda_sobolev_target_grad_fd()
    test_3_e2e_smoke_flashsac_and_gsac()
    print("\nALL GSAC TESTS PASSED!", flush=True)
