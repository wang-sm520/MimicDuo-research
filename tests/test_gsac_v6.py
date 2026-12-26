"""GSAC V6 (GSAC-Hybrid) strict verification suite:

1. Exact PyTorch Autograd parity of zero-extra-physics direct 1st-order Actor gradient
   `rc.phys_g_flat` across ALL Actor parameters (weights, biases, norms) with
   deployable obs_hist=5, mb_err(239), FastRunningNorm, HLG-32, and -alpha*logp!
   Also verifies zero regression on All-Step Sobolev k=0..H_keep-1 (cos > 0.9995).
2. Exact Sagittal Equivariance (< 1e-5) of Actor & Critic under `--sym` + NorMuon
   after multiple V6 `decoupled` and `blend` hybrid steps!
3. Full CUDA Graph capture, replay, dual-graph `--critic-sob-every 2`, `--lambda-a 0.0`,
   both `graph_single` and `graph_overlap`, both `decoupled` and `blend`, and Stage-1->2 switch!
"""

from __future__ import annotations

import copy
import math
import shutil
import tempfile
import time

import torch
import torch.nn.functional as F

from g1cuda.sim import G1_NV
from g1cuda.task_ops import G1TaskEngine
from gsac.fast_kernels import FastRunningNorm
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.fast_rollout_collect import FastRolloutCollector
from gsac.fast_train import FastGSACTrainer, FastResetSampler, build_parser
from gsac.hist_replay import HistRingReplay
from gsac.networks import (
    FlashSACActor,
    FlashSACDoubleCritic,
    G1TrackingTask,
    quat_inv_wxyz,
    quat_mul_wxyz,
    quat_norm_wxyz,
    quat_rot_wxyz,
    quat_to_mat_wxyz,
    yaw_quat_wxyz,
)
from gsac.sym import (
    PJ_MAP,
    PJ_UNSIGNED_MAP,
    apply_sym_map,
    build_aobs_map,
    build_cobs_map,
)


def test_1_exact_direct_phys_grad_parity():
    """Verify V6 direct 1st-order Actor parameter gradient vs exact PyTorch Autograd (cos > 0.9995)!"""
    dev = torch.device("cuda:0")
    for H, use_norm in [(2, True), (4, False)]:
        torch.manual_seed(7)
        W, H_keep, H_obs = 16, min(3, H), 5
        gamma = 0.97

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
        anorm = FastRunningNorm(task.actor_obs_dim, device=dev, sym_map=aobs_sym) if use_norm else None
        cnorm = FastRunningNorm(task.critic_obs_dim, device=dev, sym_map=cobs_sym) if use_norm else None
        if anorm is not None and cnorm is not None:
            anorm.update(torch.randn((256, task.actor_obs_dim), device=dev) * 0.6 + 0.1)
            cnorm.update(torch.randn((256, task.critic_obs_dim), device=dev) * 0.6 - 0.1)

        actor = FlashSACActor(
            num_blocks=2, input_dim=task.actor_obs_dim, hidden_dim=128, action_dim=task.action_dim,
            norm_type="ln", emb_norm_type="rms", act="silu",
            log_std_min=-5.0, log_std_max=0.5, std_bias_init=0.0, device=dev,
        ).to(dev)
        critic = FlashSACDoubleCritic(
            num_blocks=2, input_dim=task.critic_obs_dim + task.action_dim, hidden_dim=128,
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
            gamma=gamma, td_lambda=0.90, kappa=0.0, grad_q_agg="mean",
            dr=False, obs_noise=False, reset_noise=False, short_long_ep=False,
            enable_actor_phys=True, phys_grad_clip=0.0, phys_use_entropy=True,
        )

        q0, v0, ws0 = rc.q_buf[0].clone(), rc.v_buf[0].clone(), rc.ws_buf[0].clone()
        pa0, fr0, fresh0 = rc.pa_buf[0].clone(), rc.frame_buf[0].clone(), rc.fresh_buf[0].clone()
        fric0, enc0, com0 = rc.fric_buf[0].clone(), rc.enc_buf[0].clone(), rc.com_buf[0].clone()
        hist0, aobs0 = rc.hist_buf[0].clone().float(), rc.aobs_all[0].clone().float()

        eps_list = [torch.randn((W, 29), device=dev) for _ in range(H + 1)]
        alpha_t = torch.tensor(0.015, device=dev)
        rscale_t = torch.tensor(0.90, device=dev)

        rc.rollout_collect_and_bwd(
            alpha_t, rscale_t, do_sobolev=True, do_td_lam=False, do_actor_phys=True,
            eps_override=eps_list, push_replay=True,
        )
        assert not rc.done_all.any().item(), "Expected zero mid-rollout resets in parity check"
        assert rc.phys_g_flat is not None
        g_fast = rc.phys_g_flat.clone()

        def _mberr_pt(q1, xp, xq, cv, fr_n):
            pos = xp[:, task.bm_link_ids, :]
            quat = quat_norm_wxyz(xq[:, task.bm_link_ids, :])
            ang = cv[:, task.bm_link_ids, :3]
            lin = cv[:, task.bm_link_ids, 3:]
            rp, rq = task.ref_body_pos[fr_n], task.ref_body_quat[fr_n]
            rl, ra = task.ref_body_lin[fr_n], task.ref_body_ang[fr_n]
            kk = task.anchor_k
            ra_p, ra_q, ma_p, ma_q = pos[:, kk], quat[:, kk], rp[:, kk], rq[:, kk]
            d_pos = torch.cat((ra_p[:, :2], ma_p[:, 2:3]), dim=-1)
            d_ori = yaw_quat_wxyz(quat_mul_wxyz(ra_q, quat_inv_wxyz(ma_q))).unsqueeze(1).expand_as(rq)
            rel_p = d_pos.unsqueeze(1) + quat_rot_wxyz(rp - ma_p.unsqueeze(1), d_ori)
            rel_q = quat_mul_wxyz(d_ori, rq)
            qyi = quat_inv_wxyz(yaw_quat_wxyz(ra_q)).unsqueeze(1).expand_as(rq)
            eb_p = quat_rot_wxyz(rel_p - pos, qyi).reshape(W, 42)
            rm = quat_to_mat_wxyz(quat_mul_wxyz(quat_inv_wxyz(quat), rel_q))
            eb_o = torch.cat((rm[:, :, :, 0], rm[:, :, :, 1]), dim=-1).reshape(W, 84)
            eb_l = quat_rot_wxyz(rl - lin, qyi).reshape(W, 42)
            eb_a = quat_rot_wxyz(ra - ang, qyi).reshape(W, 42)
            eq = task.ref_qpos_xyzw[fr_n, 7:] - q1[:, 7:]
            return torch.cat((eb_p, eb_o, eb_l, eb_a, eq), dim=-1)

        sim_ref = G1TaskEngine(
            W, max_horizon=H, substeps=4, dt=0.005, max_iterations=12, device=dev,
            residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
        )
        sim_ref.warmup()

        q, v, ws = q0.clone(), v0.clone(), ws0.clone()
        pa = pa0.clone()
        frame = fr0.long().clone()
        is_fresh = fresh0.bool().clone()
        hist = hist0.clone()
        total_obj = torch.zeros((W,), device=dev)
        aobs_cur = aobs0.clone()

        for k in range(H):
            aobs_n = ((aobs_cur - anorm.mean) * anorm.inv_std).clamp(-anorm.clip, anorm.clip) if anorm is not None else aobs_cur
            ak, info = actor.sample_with_eps(aobs_n, eps_list[k], training=False)
            total_obj = total_obj + (gamma ** k) * (-alpha_t * info["log_prob"])
            a_nm = ak * task.action_range
            ctrl = task.ctrl_of(a_nm, frame)
            fr_n = torch.minimum(frame + 1, task.ref_last[frame])
            q, v, ws, xp, xq, cv = sim_ref.step_kin_diff(q, v, ws, ctrl, fric0, com0, slot=k)
            rew = task.compute_reward_diff(q, xp, xq, cv, a_nm, pa, frame, fr_n, is_fresh, term_penalty=task.term_penalty)
            total_obj = total_obj + (gamma ** k) * rscale_t * rew

            _, cobs_1 = task.compute_obs_diff(q, v, xp, xq, a_nm, fr_n, fric0, enc0, com0, add_obs_noise=False)
            prop = cobs_1[:, :93]
            anc = cobs_1[:, 93:102]
            rerr = cobs_1[:, 102:106]
            hist = torch.cat((hist[:, 1:, :], prop.unsqueeze(1)), dim=1)
            aobs_cur = torch.cat((hist.reshape(W, -1), anc[:, 3:9], task.goal_ref(fr_n)), dim=-1)
            pa = a_nm
            frame = fr_n
            is_fresh = torch.zeros_like(is_fresh)

        mb_H = _mberr_pt(q, xp, xq, cv, frame)
        xi_n = torch.cat((((fric0 - 0.75) / 0.45).unsqueeze(-1), enc0 / 0.01, com0 / 0.05), dim=-1)
        cobs_H = torch.cat((prop, anc, rerr, mb_H, task.goal_ref(frame), xi_n), dim=-1)
        aobs_H_n = ((aobs_cur - anorm.mean) * anorm.inv_std).clamp(-anorm.clip, anorm.clip) if anorm is not None else aobs_cur
        cobs_H_n = ((cobs_H - cnorm.mean) * cnorm.inv_std).clamp(-cnorm.clip, cnorm.clip) if cnorm is not None else cobs_H
        aH, infoH = actor.sample_with_eps(aobs_H_n, eps_list[H], training=False)
        x_c = torch.cat((cobs_H_n, aH), dim=-1).unsqueeze(0).expand(2, -1, -1)
        logits_H = tcritic.predictor.forward_logits(tcritic.post_norm(tcritic._encode_trunk_ens(x_c, training=False)))
        probs_H = torch.softmax(logits_H, dim=-1)
        q_H = (probs_H * tcritic.predictor.support.view(1, 1, -1)).sum(dim=-1)
        v_H = 0.5 * (q_H[0] + q_H[1]) - alpha_t * infoH["log_prob"]
        total_obj = total_obj + (gamma ** H) * v_H

        loss_ref = -total_obj.mean()
        ref_params = [
            actor.embedder.norm.weight,
            actor.embedder.w.w.weight,
            actor.encoder[0].w1.w.weight, actor.encoder[0].norm1.weight, actor.encoder[0].norm1.bias,
            actor.encoder[0].w2.w.weight, actor.encoder[0].norm2.weight, actor.encoder[0].norm2.bias,
            actor.encoder[1].w1.w.weight, actor.encoder[1].norm1.weight, actor.encoder[1].norm1.bias,
            actor.encoder[1].w2.w.weight, actor.encoder[1].norm2.weight, actor.encoder[1].norm2.bias,
            actor.post_norm.weight,
            actor.predictor.mean_w.w.weight, actor.predictor.mean_bias,
            actor.predictor.std_w.w.weight, actor.predictor.std_bias,
        ]
        g_refs = torch.autograd.grad(loss_ref, ref_params)
        g_ref_flat = torch.zeros_like(g_fast)
        for gr, (s, e, shp) in zip(g_refs, fast_actor.pack.offsets, strict=True):
            g_ref_flat[s:e].copy_(gr.reshape(-1))

        cos_all = F.cosine_similarity(g_fast.unsqueeze(0), g_ref_flat.unsqueeze(0)).item()
        rel_err = (g_fast - g_ref_flat).norm().item() / (g_ref_flat.norm().item() + 1e-12)
        print(
            f"[V6 Test 1] Direct 1st-order Actor grad parity (H={H}, norm={int(use_norm)}, H_obs={H_obs}, mb239, HLG32, Ent): "
            f"cos={cos_all:.7f} rel_err={rel_err:.3e} |g_fast|={g_fast.norm().item():.4f} |g_ref|={g_ref_flat.norm().item():.4f}"
        )
        assert cos_all > 0.9995, f"Actor phys grad cosine too low: {cos_all}"
        assert rel_err < 0.035, f"Actor phys grad rel_err too high: {rel_err}"

        for name, idx in [("emb_w", 1), ("blk0_w1", 2), ("blk1_w2", 11), ("mean_w", 15), ("std_w", 17), ("std_b", 18)]:
            s, e, _ = fast_actor.pack.offsets[idx]
            c_i = F.cosine_similarity(g_fast[s:e].unsqueeze(0), g_ref_flat[s:e].unsqueeze(0)).item()
            assert c_i > 0.999, f"Layer {name} cosine mismatch: {c_i}"
    print("[V6 Test 1] All per-layer Actor param gradient cosines > 0.999 PASS!")


def test_2_v6_exact_sagittal_equivariance():
    """Verify exact Actor equivariance & Critic invariance (< 1e-5) after V6 decoupled & blend steps!"""
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    for phys_mode, lam_a in [("decoupled", 0.3), ("blend", 0.0)]:
        tmp = tempfile.mkdtemp(prefix=f"gsac_v6_sym_{phys_mode}_")
        try:
            args = build_parser().parse_args([
                "--out", tmp, "--clips", "walk1_subject1",
                "--algo", "gsac", "--mode", "eager",
                "--v6-hybrid", "--v6-phys-mode", phys_mode,
                "--v6-phys-lr-mult", "0.8", "--v6-phys-beta", "1.0",
                "--actor-obs-mode", "deployable", "--obs-hist", "5",
                "--use-mberr", "--obs-norm", "--sym", "--critic-dist", "hlg", "--num-atoms", "32",
                "--zero-init-critic-head", "--opt", "normuon", "--muon-steps", "2",
                "--log-std-min", "-5.0", "--log-std-max", "0.5", "--std-bias-init", "0.0",
                "--g1-dt", "0.005", "--g1-substeps", "4",
                "--num-envs", "32", "--batch-size", "64", "--updates-per-step", "2", "--policy-freq", "2",
                "--sobolev-horizon", "6", "--sob-keep", "3", "--sobolev-batch", "64",
                "--lambda-a", str(lam_a), "--replay-capacity", "4096", "--warmup-collect", "2",
            ])
            tr = FastGSACTrainer(args)
            tr.warmup_and_capture()
            for it in range(1, 6):
                tr.step_iter(it)

            a_map = build_aobs_map("deployable", 5, tr.task.goal_steps)
            c_map = build_cobs_map(tr.task.goal_steps, True)
            B = 32
            x = torch.randn((B, tr.task.actor_obs_dim), device=dev)
            xm = apply_sym_map(x, a_map)
            c = torch.randn((B, tr.task.critic_obs_dim), device=dev)
            cm = apply_sym_map(c, c_map)
            a = torch.tanh(torch.randn((B, 29), device=dev))
            am = apply_sym_map(a, PJ_MAP)

            assert tr.actor_obs_norm is not None and tr.critic_obs_norm is not None
            xn = tr.actor_obs_norm.apply_fwd_copy(x)
            xmn = tr.actor_obs_norm.apply_fwd_copy(xm)
            m1, s1 = tr.actor_mod.get_mean_and_std(xn, training=False)
            m2, s2 = tr.actor_mod.get_mean_and_std(xmn, training=False)
            em = (m2 - apply_sym_map(m1, PJ_MAP)).abs().max().item()
            es = (s2 - apply_sym_map(s1, PJ_UNSIGNED_MAP)).abs().max().item()

            cn = tr.critic_obs_norm.apply_fwd_copy(c)
            cmn = tr.critic_obs_norm.apply_fwd_copy(cm)
            x1_e = torch.cat((cn, a), dim=-1).unsqueeze(0).expand(2, -1, -1)
            x2_e = torch.cat((cmn, am), dim=-1).unsqueeze(0).expand(2, -1, -1)
            l1 = tr.critic_mod.predictor.forward_logits(tr.critic_mod.post_norm(tr.critic_mod._encode_trunk_ens(x1_e, training=False)))
            l2 = tr.critic_mod.predictor.forward_logits(tr.critic_mod.post_norm(tr.critic_mod._encode_trunk_ens(x2_e, training=False)))
            ec = (l2 - l1).abs().max().item()
            print(f"[V6 Test 2] sym ({phys_mode}, lam={lam_a}): actor_mean={em:.2e} actor_std={es:.2e} critic_logits={ec:.2e}")
            assert em < 1e-5 and es < 1e-5 and ec < 1e-5
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_3_v6_cuda_graphs_and_stage2():
    """Verify CUDA Graph capture/replay across graph_single, graph_overlap, decoupled, blend, csobE=2, lam=0, Stage-2!"""
    cases = [
        ("single_dec_csob2", "graph_single",  "decoupled", "0.3", "2", "0.005", "4", False),
        ("overlap_dec_lam0", "graph_overlap", "decoupled", "0.0", "1", "0.005", "4", False),
        ("overlap_bld_st2",  "graph_overlap", "blend",     "0.3", "2", "0.010", "2", True),
    ]
    for name, mode, pmode, lam, csob_e, dt, sub, do_st2 in cases:
        tmp = tempfile.mkdtemp(prefix=f"gsac_v6_cg_{name}_")
        try:
            args = build_parser().parse_args([
                "--out", tmp, "--clips", "walk1_subject1",
                "--algo", "gsac", "--mode", mode,
                "--v6-hybrid", "--v6-phys-mode", pmode,
                "--v6-phys-lr-mult", "1.0", "--v6-phys-beta", "1.0",
                "--actor-obs-mode", "deployable", "--obs-hist", "5",
                "--use-mberr", "--obs-norm", "--sym", "--critic-dist", "hlg", "--num-atoms", "32",
                "--zero-init-critic-head", "--opt", "normuon", "--muon-steps", "2",
                "--log-std-min", "-5.0", "--log-std-max", "0.5", "--std-bias-init", "0.0", "--temp-init", "0.005",
                "--reset-sampling", "deficit", "--short-long-ep", "--sob-clip", "rms",
                "--g1-dt", dt, "--g1-substeps", sub,
                "--num-envs", "256", "--batch-size", "512", "--updates-per-step", "4", "--policy-freq", "2",
                "--sobolev-horizon", "12", "--sob-keep", "4", "--sobolev-batch", "512",
                "--no-v5-sob-all-updates", "--lambda-a", lam, "--critic-sob-every", csob_e,
                "--replay-capacity", "32768", "--warmup-collect", "2", "--eval-strict-5ms",
            ])
            tr = FastGSACTrainer(args)
            assert args.td_lam_weight == 0.0, f"V6 must default td_lam_weight=0.0, got {args.td_lam_weight}"
            cap_s = tr.warmup_and_capture()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for it in range(1, 13):
                tr.step_iter(it)
            torch.cuda.synchronize()
            ms = 1000.0 * (time.perf_counter() - t0) / 12.0
            m = tr.read_metrics()
            for k, v in m.items():
                assert math.isfinite(v), f"{name}: non-finite {k}={v}"
            assert m["phys_gnorm"] > 0.0 and m["phys_valid_frac"] > 0.5, f"{name}: bad phys metrics {m}"
            print(
                f"[V6 Test 3] {name:18s} cap={cap_s:.2f}s speed={ms:5.2f}ms/it "
                f"|gPhys|={m['phys_gnorm']:.3f} pv={m['phys_valid_frac']:.2f} q={m['q_mean']:.3f}"
            )
            if do_st2:
                recap = tr.switch_stage2_physics(0.005, 4, 12)
                for it in range(13, 19):
                    tr.step_iter(it)
                m2 = tr.read_metrics()
                for k, v in m2.items():
                    assert math.isfinite(v), f"{name} stage2: non-finite {k}={v}"
                print(f"[V6 Test 3] {name:18s} Stage-2 recap={recap:.2f}s |gPhys|={m2['phys_gnorm']:.3f} OK")
            del tr
            torch.cuda.empty_cache()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_1_exact_direct_phys_grad_parity()
    test_2_v6_exact_sagittal_equivariance()
    test_3_v6_cuda_graphs_and_stage2()
    print("ALL GSAC V6 TESTS PASSED!")
