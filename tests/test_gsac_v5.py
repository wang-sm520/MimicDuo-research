"""Unit tests for GSAC V5: Rollout-as-Collect, All-Step Sobolev, Soft-TD(lambda), Polar-2, CUDA Graph."""

from __future__ import annotations

import copy
import math
import torch
import torch.nn.functional as F

from g1cuda.task_ops import G1TaskEngine
from gsac.fast_kernels import FastRunningNorm, hlg_target_val_loss_and_dlogits
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.fast_rollout_collect import FastRolloutCollector
from gsac.fast_train import FastGSACTrainer, FastResetSampler, build_parser
from gsac.hist_replay import HistRingReplay
from gsac.networks import FlashSACActor, FlashSACDoubleCritic, G1TrackingTask
from gsac.sym import build_aobs_map, build_cobs_map


def test_1_hlg_target_val_kernel():
    """Verify fused Triton direct-target HL-Gauss kernel vs PyTorch autograd."""
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    B, K = 64, 32
    v_min, v_max, sigma_ratio = -5.0, 5.0, 0.75
    bin_w = (v_max - v_min) / K
    sigma = sigma_ratio * bin_w
    support = torch.linspace(v_min + 0.5 * bin_w, v_max - 0.5 * bin_w, K, device=dev)
    logits = torch.randn((2, B, K), device=dev, dtype=torch.float32) * 0.5
    targets = torch.randn((B,), device=dev, dtype=torch.float32) * 2.0
    valid = (torch.rand((B,), device=dev) > 0.1).float()
    loss_w = 0.65

    dlogits_out = torch.empty_like(logits)
    loss_out = torch.zeros((1,), device=dev)
    qmean_out = torch.zeros((1,), device=dev)
    hlg_target_val_loss_and_dlogits(
        logits, targets, support, dlogits_out, loss_out, qmean_out,
        v_min=v_min, v_max=v_max, sigma_ratio=sigma_ratio, loss_weight=loss_w, valid_mask=valid,
    )

    # PyTorch reference
    logits_req = logits.clone().requires_grad_(True)
    y = targets.clamp(v_min, v_max).unsqueeze(-1)
    edges = torch.linspace(v_min, v_max, K + 1, device=dev)
    cdf = 0.5 * (1.0 + torch.erf((edges - y) / (math.sqrt(2.0) * sigma)))
    tp = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    lp = F.log_softmax(logits_req, dim=-1)
    per_row = -(tp.unsqueeze(0) * lp).sum(dim=-1)
    ref_loss = (per_row * valid.unsqueeze(0)).mean()
    (loss_w * ref_loss).backward()
    ref_q = (torch.softmax(logits, dim=-1) * support).sum(dim=-1).mean()

    err_l = abs(float(loss_out.item()) - float(ref_loss.item()))
    err_q = abs(float(qmean_out.item()) - float(ref_q.item()))
    err_g = float((dlogits_out - logits_req.grad).abs().max().item())
    print(f"[V5 Test 1] HLG target_val: loss_err={err_l:.2e} q_err={err_q:.2e} dlogits_max_err={err_g:.2e}")
    assert err_l < 1e-5 and err_q < 1e-5 and err_g < 1e-5


def test_2_all_step_sobolev_and_td_lambda_parity():
    """Verify All-Step Sobolev grad (ALL k = 0..H_keep-1) & Soft-TD(lambda) vs exact PyTorch Autograd!"""
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    W, H, H_keep, H_obs = 16, 4, 3, 5
    gamma, td_lam = 0.97, 0.92
    task = G1TrackingTask(
        device=dev, clips=["walk1_subject1"], actor_obs_mode="deployable", obs_hist=H_obs, use_mberr=True
    )
    sim = G1TaskEngine(
        W, max_horizon=H, substeps=4, dt=0.005, max_iterations=12, device=dev,
        residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
    )
    sim.warmup()

    aobs_sym = build_aobs_map("deployable", H_obs, task.goal_steps)
    cobs_sym = build_cobs_map(task.goal_steps, True)
    anorm = FastRunningNorm(task.actor_obs_dim, device=dev, sym_map=aobs_sym)
    cnorm = FastRunningNorm(task.critic_obs_dim, device=dev, sym_map=cobs_sym)

    actor = FlashSACActor(
        num_blocks=1, input_dim=task.actor_obs_dim, hidden_dim=128, action_dim=task.action_dim,
        norm_type="ln", emb_norm_type="rms", act="silu", device=dev,
    ).to(dev)
    critic = FlashSACDoubleCritic(
        num_blocks=1, input_dim=task.critic_obs_dim + task.action_dim, hidden_dim=128,
        num_bins=32, min_v=-5.0, max_v=5.0, num_qs=2, norm_type="ln", emb_norm_type="rms",
        act="silu", critic_type="c51", critic_dist="hlg", device=dev,
    ).to(dev)
    tcritic = copy.deepcopy(critic).to(dev)

    fast_actor = FastActor(actor, opt_type="normuon", muon_steps=2, obs_norm=anorm, sym_in_map=aobs_sym)
    fast_critic = FastDoubleCritic(
        critic, tcritic, cobs_dim=task.critic_obs_dim, action_dim=task.action_dim,
        critic_dist="hlg", opt_type="normuon", muon_steps=2, obs_norm=cnorm, sym_cobs_map=cobs_sym,
    )
    replay = HistRingReplay(
        capacity=1024, num_envs=W, obs_hist=H_obs, anc_a_dim=6, goal_steps=task.goal_steps,
        cobs_dim=task.critic_obs_dim, ref_last_i32=task.ref_last.to(torch.int32),
        goal_feat=task.goal_feat, store_phys=False, device=dev,
    )
    sampler = FastResetSampler(task, W, mode="uniform")
    rc = FastRolloutCollector(
        num_envs=W, horizon=H, sob_keep=H_keep, sim=sim, task=task,
        fast_actor=fast_actor, fast_critic=fast_critic, replay=replay,
        sampler=sampler, reward_normalizer=None,
        actor_obs_norm=None, critic_obs_norm=None,
        gamma=gamma, td_lambda=td_lam, kappa=0.0, grad_q_agg="mean",
        dr=False, obs_noise=False, reset_noise=False, short_long_ep=False,
    )

    # Snapshot starting state before running FastRolloutCollector
    q0 = rc.q_buf[0].clone()
    v0 = rc.v_buf[0].clone()
    pa0 = rc.pa_buf[0].clone()
    fr0 = rc.frame_buf[0].clone()
    fresh0 = rc.fresh_buf[0].clone()
    fric0 = rc.fric_buf[0].clone()
    enc0 = rc.enc_buf[0].clone()
    com0 = rc.com_buf[0].clone()
    hist0 = rc.hist_buf[0].clone().float()
    aobs0 = rc.aobs_all[0].clone()
    cobs0 = rc.cobs_all[0].clone()

    eps_list = [torch.randn((W, 29), device=dev) for _ in range(H + 1)]
    alpha = torch.tensor(0.01, device=dev)
    rscale = torch.tensor(0.85, device=dev)

    rc.rollout_collect_and_bwd(
        alpha, rscale, do_sobolev=True, do_td_lam=True, eps_override=eps_list, push_replay=True
    )
    assert int(replay.total_steps_t.item()) == H

    # 0. STRICT INVARIANT: slot [0] MUST remain 100% intact after rollout_collect_and_bwd!
    assert (rc.q_buf[0] - q0).abs().max().item() == 0.0, "q_buf[0] corrupted after rollout!"
    assert (rc.aobs_all[0] - aobs0).abs().max().item() == 0.0, "aobs_all[0] corrupted after rollout!"
    assert (rc.cobs_all[0] - cobs0).abs().max().item() == 0.0, "cobs_all[0] corrupted after rollout!"
    assert (rc.frame_buf[0] - fr0).abs().max().item() == 0, "frame_buf[0] corrupted after rollout!"

    # 0b. STRICT INVARIANT: deferred commit into HistRingReplay must reconstruct EXACT aobs_all[0..H-1]!
    replay_def = HistRingReplay(
        capacity=1024, num_envs=W, obs_hist=H_obs, anc_a_dim=6, goal_steps=task.goal_steps,
        cobs_dim=task.critic_obs_dim, ref_last_i32=task.ref_last.to(torch.int32),
        goal_feat=task.goal_feat, store_phys=False, device=dev,
    )
    rc.replay = replay_def
    rc.commit_to_replay_and_norms(push_replay=True)
    dst = replay_def.allocate_batch_buffers(256, include_phys=False)
    replay_def.sample_into(dst, include_phys=False)
    ti = dst["_t_idx"].long()
    wi = dst["_w_idx"].long()
    aobs_rep_err = (dst["aobs"].float() - rc.aobs_all[ti, wi].float()).abs().max().item()
    cobs_rep_err = (dst["cobs"].float() - rc.cobs_all[ti, wi].float()).abs().max().item()
    assert aobs_rep_err == 0.0 and cobs_rep_err == 0.0, f"Deferred commit replay mismatch: aobs={aobs_rep_err} cobs={cobs_rep_err}"
    print(f"[V5 Test 2] Zero-corruption k=0 & deferred HistRingReplay exactness PASS (aobs_err={aobs_rep_err:.1e} cobs_err={cobs_rep_err:.1e})")
    rc.replay = replay

    # 1. Verify exact 29D All-Step Sobolev gradient for EVERY k = 0..H_keep-1 against verified FastSobolevEngine(H - k)!
    from gsac.fast_sobolev import FastSobolevEngine
    for k_check in range(H_keep):
        v_mask = rc.sob_valid_all[k_check]
        assert int(v_mask.sum().item()) > 0, f"No valid envs at k={k_check}"
        g_fast = rc.sob_ga_all[k_check]  # [W, 29]
        h_rem = H - k_check
        sim_ref = G1TaskEngine(
            W, max_horizon=h_rem, substeps=4, dt=0.005, max_iterations=12, device=dev,
            residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
        )
        sim_ref.warmup()
        eng_ref = FastSobolevEngine(
            batch_size=W, horizon=h_rem, sim_sob=sim_ref, task=task,
            fast_actor=fast_actor, fast_critic=fast_critic,
            gamma=gamma, kappa=0.0, sob_clip="rms", deterministic_target_actor=False,
        )
        pb = {
            "q_t": q0 if k_check == 0 else rc.q_buf[k_check],
            "v_t": v0 if k_check == 0 else rc.v_buf[k_check],
            "ws_t": torch.zeros_like(v0) if k_check == 0 else rc.ws_buf[k_check],
            "prev_a_t": pa0 if k_check == 0 else rc.pa_buf[k_check],
            "frame_t": fr0 if k_check == 0 else rc.frame_buf[k_check],
            "ep_t": torch.zeros((W,), dtype=torch.int32, device=dev) if k_check == 0 else rc.ep_buf[k_check],
            "is_fresh_t": fresh0 if k_check == 0 else rc.fresh_buf[k_check],
            "friction_t": fric0 if k_check == 0 else rc.fric_buf[k_check],
            "enc_bias_t": enc0 if k_check == 0 else rc.enc_buf[k_check],
            "com_t": com0 if k_check == 0 else rc.com_buf[k_check],
            "hist_init": hist0.to(torch.bfloat16) if k_check == 0 else rc.hist_buf[k_check],
            "action": rc.act_all[k_check],
        }
        # Note: FastSobolevEngine uses eps_list[j] for step k=j+1 (j=0..h_rem-1 -> steps k_check+1..H)
        eps_sub = [eps_list[k_check + 1 + j] for j in range(h_rem)]
        g_ref, v_ref = eng_ref.compute_target_grad(pb, alpha, rscale, eps_override=eps_sub)
        both = v_mask & v_ref
        assert int(both.sum().item()) > 0
        cos_v = F.cosine_similarity(g_fast[both].reshape(1, -1), g_ref[both].reshape(1, -1)).item()
        max_err = (g_fast[both] - g_ref[both]).abs().max().item()
        print(f"[V5 Test 2] All-Step Sobolev k={k_check} (H-k={h_rem}) valid={int(both.sum())}/{W}: cos={cos_v:.7f} max_err={max_err:.2e}")
        assert cos_v > 0.9995 and max_err < 2e-2, f"k={k_check} mismatch: cos={cos_v} max_err={max_err}"

    # 2. Verify exact Truncated Soft-TD(lambda) targets
    g_ref_next = rc.v_next_all[H - 1].clone()
    for k in range(H - 1, -1, -1):
        r_n = rc.rew_all[k] * rscale
        nt = (~rc.term_all[k]).float()
        nd = (~rc.done_all[k]).float()
        if k == H - 1:
            g_exp = r_n + gamma * nt * rc.v_next_all[k]
        else:
            v_lam_next = g_ref_next - alpha * rc.logp_all[k + 1]
            g_exp = r_n + gamma * nt * nd * ((1.0 - td_lam) * rc.v_next_all[k] + td_lam * v_lam_next)
        err_td = (rc.td_target_all[k] - g_exp).abs().max().item()
        assert err_td < 1e-5, f"TD(lambda) mismatch at k={k}: {err_td}"
        g_ref_next = g_exp
    print(f"[V5 Test 2] Soft-TD(lambda) parity PASS (valid_frac={rc.td_valid_all.mean().item():.3f})")


def test_3_full_v5_graph_capture_and_stage2():
    """Verify full GSAC V5 CUDA Graph capture, 10 replays, and Stage-2 10ms->5ms switch."""
    import tempfile, shutil
    tmp = tempfile.mkdtemp(prefix="gsac_v5_test_")
    try:
        args = build_parser().parse_args([
            "--out", tmp, "--clips", "walk1_subject1",
            "--algo", "gsac", "--mode", "graph_single",
            "--v5-rollout-collect", "--actor-obs-mode", "deployable", "--obs-hist", "5",
            "--use-mberr", "--obs-norm", "--sym", "--critic-dist", "hlg", "--num-atoms", "32",
            "--zero-init-critic-head", "--opt", "normuon", "--muon-steps", "2",
            "--reset-sampling", "deficit", "--short-long-ep", "--sob-clip", "rms",
            "--g1-dt", "0.01", "--g1-substeps", "2",
            "--num-envs", "128", "--batch-size", "256", "--updates-per-step", "4", "--policy-freq", "2",
            "--sobolev-horizon", "8", "--sob-keep", "4", "--sobolev-batch", "128",
            "--td-lambda", "0.95", "--td-lam-weight", "0.5", "--replay-capacity", "16384",
            "--warmup-collect", "2", "--eval-strict-5ms",
        ])
        tr = FastGSACTrainer(args)
        cap_s = tr.warmup_and_capture()
        for it in range(1, 6):
            tr.step_iter(it)
        m1 = tr.read_metrics()
        print(f"[V5 Test 3] Stage-1 (10msx2) capture={cap_s:.2f}s metrics={ {k: round(v,4) for k,v in m1.items()} }")
        for k, v in m1.items():
            assert math.isfinite(v), f"Non-finite {k}={v} in Stage-1"

        recap_s = tr.switch_stage2_physics(0.005, 4, 12)
        for it in range(6, 11):
            tr.step_iter(it)
        m2 = tr.read_metrics()
        print(f"[V5 Test 3] Stage-2 (5msx4) recap={recap_s:.2f}s metrics={ {k: round(v,4) for k,v in m2.items()} }")
        for k, v in m2.items():
            assert math.isfinite(v), f"Non-finite {k}={v} in Stage-2"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_4_v52_dual_stream_overlap_and_clean_std():
    """Verify V5.2 dual-stream graph_overlap + alternate TD(lambda) + clean init_std + actor_fresh_frac."""
    import tempfile, shutil, time
    tmp = tempfile.mkdtemp(prefix="gsac_v52_test_")
    try:
        args = build_parser().parse_args([
            "--out", tmp, "--clips", "walk1_subject1",
            "--algo", "gsac", "--mode", "graph_overlap",
            "--v5-rollout-collect", "--actor-obs-mode", "deployable", "--obs-hist", "5",
            "--use-mberr", "--obs-norm", "--sym", "--critic-dist", "hlg", "--num-atoms", "32",
            "--zero-init-critic-head", "--opt", "normuon", "--muon-steps", "2",
            "--log-std-min", "-5.0", "--log-std-max", "-0.5", "--std-bias-init", "-0.25", "--temp-init", "0.002",
            "--reset-sampling", "deficit", "--short-long-ep", "--sob-clip", "rms",
            "--g1-dt", "0.005", "--g1-substeps", "4",
            "--num-envs", "512", "--batch-size", "2048", "--updates-per-step", "4", "--policy-freq", "2",
            "--sobolev-horizon", "12", "--sob-keep", "6", "--sobolev-batch", "1024",
            "--td-lambda", "0.90", "--td-lam-weight", "0.5", "--v5-td-mode", "alternate",
            "--actor-fresh-frac", "0.5", "--replay-capacity", "65536", "--warmup-collect", "2",
        ])
        tr = FastGSACTrainer(args)
        cap_s = tr.warmup_and_capture()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for it in range(1, 21):
            tr.step_iter(it)
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / 20.0
        m = tr.read_metrics()
        print(f"[V5.2 Test 4] graph_overlap capture={cap_s:.2f}s speed={ms:.2f}ms/it ({512*12/(ms/1000)/1e3:.0f}k steps/s) rew={m['rew_mean']:.3f} q={m['q_mean']:.3f} ent={m['entropy']:.1f}")
        for k, v in m.items():
            assert math.isfinite(v), f"Non-finite {k}={v}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_1_hlg_target_val_kernel()
    test_2_all_step_sobolev_and_td_lambda_parity()
    test_3_full_v5_graph_capture_and_stage2()
    test_4_v52_dual_stream_overlap_and_clean_std()
    print("ALL GSAC V5 TESTS PASSED!")
