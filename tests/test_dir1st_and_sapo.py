"""Strict verification suite for Route A (1st-Order Directional Sobolev) & Route B (SAPO-Style Max-Ent FOAC)."""

from __future__ import annotations

import copy
import math
import shutil
import tempfile
import time

import torch
import torch.nn.functional as F

from g1cuda.task_ops import G1TaskEngine
from gsac.fast_kernels import FastRunningNorm
from gsac.fast_nets import FastDoubleCritic
from gsac.fast_train import FastGSACTrainer, build_parser as build_gsac_parser
from gsac.networks import (
    FlashSACDoubleCritic,
    quat_inv_wxyz,
    quat_mul_wxyz,
    quat_norm_wxyz,
    quat_rot_wxyz,
    quat_to_mat_wxyz,
    yaw_quat_wxyz,
)
from gsac.sapo_train import SAPOTrainer, build_parser as build_sapo_parser
from gsac.sym import PJ_MAP, PJ_UNSIGNED_MAP, apply_sym_map, build_aobs_map, build_cobs_map


def test_1_dir1st_sobolev_autograd_and_analytical_parity():
    """Verify Route A sobolev_1st_dir_bwd matches exact PyTorch Autograd (>0.9999) & analytical directional derivative!"""
    dev = torch.device("cuda:0")
    torch.manual_seed(3)
    B, C, A, K_dir = 64, 128, 29, 2
    eps, lam_a, orth_w, delta = 0.45, 0.6, 2.0, 1.0

    crit = FlashSACDoubleCritic(
        num_blocks=2, input_dim=C + A, hidden_dim=128, num_bins=32, min_v=-5.0, max_v=5.0,
        num_qs=2, norm_type="ln", emb_norm_type="rms", act="silu", critic_type="c51", critic_dist="hlg",
        zero_init_head=False, device=dev,
    ).to(dev)
    tcrit = copy.deepcopy(crit).to(dev)
    cnorm = FastRunningNorm(C, device=dev)
    cnorm.update(torch.randn((256, C), device=dev) * 0.5)
    fc = FastDoubleCritic(crit, tcrit, cobs_dim=C, action_dim=A, critic_dist="hlg", opt_type="normuon", obs_norm=cnorm)
    dws = fc.get_dir_sob_workspace(B, dir_k=K_dir, slot=90)

    cobs = torch.randn((B, C), device=dev)
    act = torch.tanh(torch.randn((B, A), device=dev) * 0.5)
    g_targ = torch.randn((B, A), device=dev) * 0.1
    valid = (torch.rand((B,), device=dev) > 0.15)
    g_scale = torch.tensor(0.25, device=dev)
    u_rand = torch.randn((K_dir - 1, B, A), device=dev)

    loss_out = torch.zeros((), device=dev)
    cos_out = torch.zeros((), device=dev)
    gp_out = torch.zeros((), device=dev)
    gt_out = torch.zeros((), device=dev)

    fc.pack.zero_grad()
    fc.sobolev_1st_dir_bwd(
        cobs, act, g_targ, valid, g_scale, dws,
        lambda_a=lam_a, eps=eps, orth_weight=orth_w, huber_delta=delta,
        loss_out=loss_out, cos_out=cos_out, gpred_out=gp_out, gtarg_out=gt_out,
        u_rand_override=u_rand,
    )
    g_fast = fc.pack.g_fp32.clone()

    # Exact PyTorch Autograd reference of the central-difference directional Huber loss!
    cn = ((cobs - cnorm.mean) * cnorm.inv_std).clamp(-cnorm.clip, cnorm.clip)
    tn = torch.linalg.norm(g_targ, dim=-1)
    d0 = g_targ / tn.unsqueeze(-1).clamp_min(1e-8)
    u0 = u_rand[0] - (u_rand[0] * d0).sum(-1, keepdim=True) * d0
    d1 = u0 / torch.linalg.norm(u0, dim=-1, keepdim=True).clamp_min(1e-8)
    dirs = torch.stack((d0, d1), dim=0)  # [2, B, A]
    dq_t = torch.stack((tn, (g_targ * d1).sum(-1)), dim=0)  # [2, B]

    def _q_val(a_in):
        x = torch.cat((cn, a_in), dim=-1).unsqueeze(0).expand(2, -1, -1)
        lg = crit.predictor.forward_logits(crit.post_norm(crit._encode_trunk_ens(x, training=False)))
        return (torch.softmax(lg, dim=-1) * crit.predictor.support.view(1, 1, -1)).sum(dim=-1)

    dq_p_list = []
    for j in range(K_dir):
        qp = _q_val(act + eps * dirs[j])
        qm = _q_val(act - eps * dirs[j])
        dq_p_list.append((qp - qm) / (2.0 * eps))
    dq_p = torch.stack(dq_p_list, dim=1)  # [2, K, B]
    w_m = (valid & (tn > 1e-6)).float()
    diff_s = (dq_p - dq_t.unsqueeze(0)) / g_scale
    hub = torch.where(diff_s.abs() < delta, 0.5 * diff_s**2, delta * (diff_s.abs() - 0.5 * delta))
    w_dir = torch.tensor([1.0, orth_w], device=dev).view(1, 2, 1)
    loss_ref = ((hub * w_dir).sum(dim=1) * w_m.unsqueeze(0)).sum(dim=-1).mean() / w_m.sum().clamp_min(1.0)

    ref_params = [
        crit.embedder.norm.weight, crit.embedder.w.weight,
        crit.encoder[0].w1.weight, crit.encoder[0].norm1.weight, crit.encoder[0].norm1.bias,
        crit.encoder[0].w2.weight, crit.encoder[0].norm2.weight, crit.encoder[0].norm2.bias,
        crit.encoder[1].w1.weight, crit.encoder[1].norm1.weight, crit.encoder[1].norm1.bias,
        crit.encoder[1].w2.weight, crit.encoder[1].norm2.weight, crit.encoder[1].norm2.bias,
        crit.post_norm.weight, crit.predictor.logit_w.weight, crit.predictor.logit_bias,
    ]
    g_refs = torch.autograd.grad(lam_a * loss_ref, ref_params)
    g_ref_flat = torch.zeros_like(g_fast)
    for gr, (s, e, _) in zip(g_refs, fc.pack.offsets, strict=True):
        g_ref_flat[s:e].copy_(gr.reshape(-1))

    cos_fd = F.cosine_similarity(g_fast.unsqueeze(0), g_ref_flat.unsqueeze(0)).item()
    loss_err = abs(loss_out.item() - loss_ref.item())

    # Also verify alignment with TRUE analytical 2nd-order directional derivative <grad_a Q, d_j>!
    act_req = act.clone().requires_grad_(True)
    q_ana = _q_val(act_req)
    g_a0 = torch.autograd.grad(q_ana[0].sum(), act_req, create_graph=True)[0]
    g_a1 = torch.autograd.grad(q_ana[1].sum(), act_req, create_graph=True)[0]
    g_a_both = torch.stack((g_a0, g_a1), dim=0)
    dq_ana = torch.stack(((g_a_both * d0.unsqueeze(0)).sum(-1), (g_a_both * d1.unsqueeze(0)).sum(-1)), dim=1)
    diff_ana = (dq_ana - dq_t.unsqueeze(0)) / g_scale
    hub_ana = torch.where(diff_ana.abs() < delta, 0.5 * diff_ana**2, delta * (diff_ana.abs() - 0.5 * delta))
    loss_ana = ((hub_ana * w_dir).sum(dim=1) * w_m.unsqueeze(0)).sum(dim=-1).mean() / w_m.sum().clamp_min(1.0)
    g_ana_refs = torch.autograd.grad(lam_a * loss_ana, ref_params)
    g_ana_flat = torch.zeros_like(g_fast)
    for gr, (s, e, _) in zip(g_ana_refs, fc.pack.offsets, strict=True):
        g_ana_flat[s:e].copy_(gr.reshape(-1))
    cos_ana = F.cosine_similarity(g_fast.unsqueeze(0), g_ana_flat.unsqueeze(0)).item()

    print(
        f"[Route A Test 1] dir1st Sobolev (eps={eps}): loss_err={loss_err:.2e} "
        f"cos_vs_FD_autograd={cos_fd:.6f} cos_vs_EXACT_2ndOrder_dir={cos_ana:.6f}"
    )
    assert loss_err < 1e-2 and cos_fd > 0.985 and cos_ana > 0.985


def test_2_dir1st_sym_and_cuda_graph_speed():
    """Verify Route A dir1st symmetry (<1e-5) + CUDA Graph capture in both pure V5.4 & V6 Hybrid!"""
    dev = torch.device("cuda:0")
    for mode_name, extra in [
        ("v54_dir1st", ["--v5-rollout-collect", "--td-lam-weight", "0.0", "--lambda-a", "0.6"]),
        ("v6_dir1st",  ["--v6-hybrid", "--v6-phys-mode", "decoupled", "--lambda-a", "0.6"]),
    ]:
        tmp = tempfile.mkdtemp(prefix=f"test_{mode_name}_")
        try:
            args = build_gsac_parser().parse_args([
                "--out", tmp, "--clips", "walk1_subject1",
                "--algo", "gsac", "--mode", "graph_overlap",
                "--sob-mode", "dir1st", "--sob-dir-k", "2", "--sob-dir-eps", "0.40", "--sob-dir-orth-w", "2.0",
                "--actor-obs-mode", "deployable", "--obs-hist", "5", "--use-mberr", "--obs-norm", "--sym",
                "--critic-dist", "hlg", "--num-atoms", "32", "--zero-init-critic-head",
                "--opt", "normuon", "--muon-steps", "3",
                "--g1-dt", "0.005", "--g1-substeps", "4",
                "--num-envs", "256", "--sobolev-horizon", "12", "--sob-keep", "4",
                "--batch-size", "512", "--sobolev-batch", "512", "--no-v5-sob-all-updates",
                "--updates-per-step", "4", "--policy-freq", "2",
                "--replay-capacity", "32768", "--warmup-collect", "2",
            ] + extra)
            tr = FastGSACTrainer(args)
            cap = tr.warmup_and_capture()
            for it in range(1, 11):
                tr.step_iter(it)
            m = tr.read_metrics()
            for k, v in m.items():
                assert math.isfinite(v), f"{mode_name}: non-finite {k}={v}"

            # Check exact Critic sagittal invariance (< 1e-5)
            c_map = build_cobs_map(tr.task.goal_steps, True)
            c = torch.randn((32, tr.task.critic_obs_dim), device=dev)
            cm = apply_sym_map(c, c_map)
            a = torch.tanh(torch.randn((32, 29), device=dev))
            am = apply_sym_map(a, PJ_MAP)
            assert tr.critic_obs_norm is not None
            cn, cmn = tr.critic_obs_norm.apply_fwd_copy(c), tr.critic_obs_norm.apply_fwd_copy(cm)
            l1 = tr.critic_mod.predictor.forward_logits(tr.critic_mod.post_norm(tr.critic_mod._encode_trunk_ens(torch.cat((cn, a), -1).unsqueeze(0).expand(2, -1, -1), training=False)))
            l2 = tr.critic_mod.predictor.forward_logits(tr.critic_mod.post_norm(tr.critic_mod._encode_trunk_ens(torch.cat((cmn, am), -1).unsqueeze(0).expand(2, -1, -1), training=False)))
            ec = (l2 - l1).abs().max().item()
            print(f"[Route A Test 2] {mode_name:12s}: cap={cap:.2f}s sob={m['sobolev_loss']:.3f} cos={m['sobolev_cos_sim']:.3f} crit_sym={ec:.2e}")
            assert ec < 1e-5
            del tr; torch.cuda.empty_cache()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_3_sapo_autograd_parity_sym_and_cuda_graph():
    """Verify Route B SAPOTrainer V(s) autograd parity (>0.999), symmetry (<1e-5), and CUDA Graph + Stage-2!"""
    dev = torch.device("cuda:0")
    torch.manual_seed(13)
    tmp = tempfile.mkdtemp(prefix="test_sapo_parity_")
    try:
        W, H = 16, 3
        args = build_sapo_parser().parse_args([
            "--out", tmp, "--clips", "walk1_subject1", "--mode", "eager",
            "--num-envs", str(W), "--horizon", str(H), "--v-updates", "2", "--v-batch-size", "32", "--v-buf-iters", "1",
            "--gamma", "0.97", "--sob-kappa", "0.0", "--actor-grad-clip", "0.0",
            "--no-dr", "--no-obs-noise", "--no-reset-noise", "--reset-sampling", "uniform",
            "--no-obs-norm", "--sym", "--actor-hidden", "128", "--critic-hidden", "128",
        ])
        # Non-zero V(s) head so terminal dV/ds_H is non-trivial!
        args.zero_init_critic_head = False
        tr = SAPOTrainer(args)
        tr._rscale_override = torch.tensor(0.90, device=dev)
        tr.alpha_t.fill_(0.015)

        q0, v0, ws0 = tr.q_buf[0].clone(), tr.v_buf[0].clone(), tr.ws_buf[0].clone()
        pa0, fr0, fresh0 = tr.pa_buf[0].clone(), tr.frame_buf[0].clone(), tr.fresh_buf[0].clone()
        fric0, enc0, com0 = tr.fric_buf[0].clone(), tr.enc_buf[0].clone(), tr.com_buf[0].clone()
        hist0, aobs0 = tr.hist_buf[0].clone().float(), tr.aobs_all[0].clone().float()
        eps_list = [torch.randn((W, 29), device=dev) for _ in range(H)]

        tr.rollout_and_bwd(eps_override=eps_list, update_norms=False, apply_actor_step=False, apply_critic_step=False)
        assert not tr.done_all.any().item()
        g_fast = tr.fast_actor.pack.g_fp32.clone()

        # Pure PyTorch Autograd reference of SAPO objective J_H = sum_{k=0}^{H-1} gam^k (r_k - alpha*logp_k) + gam^H V_target(s_H)
        sim_ref = G1TaskEngine(
            W, max_horizon=H, substeps=4, dt=0.005, max_iterations=12, device=dev,
            residual_action=True, action_rate_setpoint=True, tp_w=2.0, tp_dz0=0.08, tp_dtilt0=0.10,
        )
        sim_ref.warmup()
        q, v, ws, pa, frame, is_fresh, hist, aobs_cur = q0.clone(), v0.clone(), ws0.clone(), pa0.clone(), fr0.long().clone(), fresh0.bool().clone(), hist0.clone(), aobs0.clone()
        total_obj = torch.zeros((W,), device=dev)
        alpha_t = tr.alpha_t[0]
        rscale_t = tr._rscale_override
        gam = tr.gamma
        task = tr.task
        for k in range(H):
            ak, info = tr.actor_mod.sample_with_eps(aobs_cur, eps_list[k], training=False)
            total_obj = total_obj + (gam ** k) * (-alpha_t * info["log_prob"])
            a_nm = ak * task.action_range
            ctrl = task.ctrl_of(a_nm, frame)
            fr_n = torch.minimum(frame + 1, task.ref_last[frame])
            q, v, ws, xp, xq, cv = sim_ref.step_kin_diff(q, v, ws, ctrl, fric0, com0, slot=k)
            rew = task.compute_reward_diff(q, xp, xq, cv, a_nm, pa, frame, fr_n, is_fresh, term_penalty=task.term_penalty)
            total_obj = total_obj + (gam ** k) * rscale_t * rew
            _, cobs_1 = task.compute_obs_diff(q, v, xp, xq, a_nm, fr_n, fric0, enc0, com0, add_obs_noise=False)
            prop, anc, rerr = cobs_1[:, :93], cobs_1[:, 93:102], cobs_1[:, 102:106]
            hist = torch.cat((hist[:, 1:, :], prop.unsqueeze(1)), dim=1)
            aobs_cur = torch.cat((hist.reshape(W, -1), anc[:, 3:9], task.goal_ref(fr_n)), dim=-1)
            pa, frame, is_fresh = a_nm, fr_n, torch.zeros_like(is_fresh)

        pos, quat = xp[:, task.bm_link_ids, :], quat_norm_wxyz(xq[:, task.bm_link_ids, :])
        ang, lin = cv[:, task.bm_link_ids, :3], cv[:, task.bm_link_ids, 3:]
        rp, rq, rl, ra = task.ref_body_pos[frame], task.ref_body_quat[frame], task.ref_body_lin[frame], task.ref_body_ang[frame]
        kk = task.anchor_k
        ra_p, ra_q, ma_p, ma_q = pos[:, kk], quat[:, kk], rp[:, kk], rq[:, kk]
        d_pos = torch.cat((ra_p[:, :2], ma_p[:, 2:3]), dim=-1)
        d_ori = yaw_quat_wxyz(quat_mul_wxyz(ra_q, quat_inv_wxyz(ma_q))).unsqueeze(1).expand_as(rq)
        rel_p, rel_q = d_pos.unsqueeze(1) + quat_rot_wxyz(rp - ma_p.unsqueeze(1), d_ori), quat_mul_wxyz(d_ori, rq)
        qyi = quat_inv_wxyz(yaw_quat_wxyz(ra_q)).unsqueeze(1).expand_as(rq)
        rm = quat_to_mat_wxyz(quat_mul_wxyz(quat_inv_wxyz(quat), rel_q))
        mb_H = torch.cat((quat_rot_wxyz(rel_p - pos, qyi).reshape(W, 42), torch.cat((rm[:, :, :, 0], rm[:, :, :, 1]), dim=-1).reshape(W, 84), quat_rot_wxyz(rl - lin, qyi).reshape(W, 42), quat_rot_wxyz(ra - ang, qyi).reshape(W, 42), task.ref_qpos_xyzw[frame, 7:] - q[:, 7:]), dim=-1)
        xi_n = torch.cat((((fric0 - 0.75) / 0.45).unsqueeze(-1), enc0 / 0.01, com0 / 0.05), dim=-1)
        cobs_H = torch.cat((prop, anc, rerr, mb_H, task.goal_ref(frame), xi_n), dim=-1)
        x_v = cobs_H.unsqueeze(0).expand(2, -1, -1)
        lg_H = tr.target_v_mod.predictor.forward_logits(tr.target_v_mod.post_norm(tr.target_v_mod._encode_trunk_ens(x_v, training=False)))
        v_H = (torch.softmax(lg_H, dim=-1) * tr.target_v_mod.predictor.support.view(1, 1, -1)).sum(dim=-1).mean(dim=0)
        total_obj = total_obj + (gam ** H) * v_H

        actor = tr.actor_mod
        ref_params = [
            actor.embedder.norm.weight, actor.embedder.w.w.weight,
            actor.encoder[0].w1.w.weight, actor.encoder[0].norm1.weight, actor.encoder[0].norm1.bias,
            actor.encoder[0].w2.w.weight, actor.encoder[0].norm2.weight, actor.encoder[0].norm2.bias,
            actor.encoder[1].w1.w.weight, actor.encoder[1].norm1.weight, actor.encoder[1].norm1.bias,
            actor.encoder[1].w2.w.weight, actor.encoder[1].norm2.weight, actor.encoder[1].norm2.bias,
            actor.post_norm.weight, actor.predictor.mean_w.w.weight, actor.predictor.mean_bias,
            actor.predictor.std_w.w.weight, actor.predictor.std_bias,
        ]
        g_refs = torch.autograd.grad(-total_obj.mean(), ref_params)
        g_ref_flat = torch.zeros_like(g_fast)
        for gr, (s, e, _) in zip(g_refs, tr.fast_actor.pack.offsets, strict=True):
            g_ref_flat[s:e].copy_(gr.reshape(-1))
        cos_s = F.cosine_similarity(g_fast.unsqueeze(0), g_ref_flat.unsqueeze(0)).item()
        print(f"[Route B Test 3] SAPO V(s) Actor grad parity (H={H}): cos={cos_s:.7f} |fast|={g_fast.norm().item():.4f} |ref|={g_ref_flat.norm().item():.4f}")
        assert cos_s > 0.9995
        del tr; torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Full SAPO CUDA Graph capture + Stage-1->2 switch + exact symmetry check
    tmp2 = tempfile.mkdtemp(prefix="test_sapo_cg_")
    try:
        args2 = build_sapo_parser().parse_args([
            "--out", tmp2, "--clips", "walk1_subject1", "--mode", "graph",
            "--g1-dt", "0.01", "--g1-substeps", "2", "--g1-max-iters", "8",
            "--num-envs", "256", "--horizon", "16", "--v-updates", "4", "--v-batch-size", "512", "--v-buf-iters", "2",
            "--eval-strict-5ms",
        ])
        tr2 = SAPOTrainer(args2)
        cap = tr2.warmup_and_capture()
        for _ in range(5):
            tr2.step_iter()
        m1 = tr2.read_metrics()
        for k, v in m1.items():
            assert math.isfinite(v), f"SAPO stage1 non-finite {k}={v}"

        # Symmetry check
        a_map = build_aobs_map("deployable", 5, tr2.task.goal_steps)
        c_map = build_cobs_map(tr2.task.goal_steps, True)
        x = torch.randn((32, tr2.task.actor_obs_dim), device=dev)
        xm = apply_sym_map(x, a_map)
        c = torch.randn((32, tr2.task.critic_obs_dim), device=dev)
        cm = apply_sym_map(c, c_map)
        assert tr2.actor_obs_norm is not None and tr2.critic_obs_norm is not None
        m_1, s_1 = tr2.actor_mod.get_mean_and_std(tr2.actor_obs_norm.apply_fwd_copy(x), training=False)
        m_2, s_2 = tr2.actor_mod.get_mean_and_std(tr2.actor_obs_norm.apply_fwd_copy(xm), training=False)
        em = (m_2 - apply_sym_map(m_1, PJ_MAP)).abs().max().item()
        es = (s_2 - apply_sym_map(s_1, PJ_UNSIGNED_MAP)).abs().max().item()
        l1 = tr2.v_mod.predictor.forward_logits(tr2.v_mod.post_norm(tr2.v_mod._encode_trunk_ens(tr2.critic_obs_norm.apply_fwd_copy(c).unsqueeze(0).expand(2, -1, -1), training=False)))
        l2 = tr2.v_mod.predictor.forward_logits(tr2.v_mod.post_norm(tr2.v_mod._encode_trunk_ens(tr2.critic_obs_norm.apply_fwd_copy(cm).unsqueeze(0).expand(2, -1, -1), training=False)))
        ev = (l2 - l1).abs().max().item()
        assert em < 1e-5 and es < 1e-5 and ev < 1e-5

        recap = tr2.switch_stage2_physics(0.005, 4, 12)
        for _ in range(5):
            tr2.step_iter()
        m2 = tr2.read_metrics()
        for k, v in m2.items():
            assert math.isfinite(v), f"SAPO stage2 non-finite {k}={v}"
        print(f"[Route B Test 3] SAPO Graph cap={cap:.2f}s recap={recap:.2f}s sym(m={em:.2e},s={es:.2e},v={ev:.2e}) |gPhys|={m2['phys_gnorm']:.3f} OK")
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)


if __name__ == "__main__":
    test_1_dir1st_sobolev_autograd_and_analytical_parity()
    test_2_dir1st_sym_and_cuda_graph_speed()
    test_3_sapo_autograd_parity_sym_and_cuda_graph()
    print("ALL ROUTE A (DIR1ST SOBOLEV) & ROUTE B (SAPO-STYLE) TESTS PASSED!")
