#!/usr/bin/env python3
"""Comprehensive unit & parity test suite for GSAC V4.

Verifies:
  1. Exact 3D sagittal mirror geometry of proprio(93), anchor_rel(9), root_err(4),
     mb_err(239), goal_feat(68), xi_n(33), and tilt_ori6d(6) directly through CUDA!
  2. Exact Actor equivariance & Critic invariance under --sym + RMS embedder +
     mirror-pooled FastRunningNorm + Polar-3 NorMuon + RowRenormalizer (init & post-step)!
  3. 32-atom HL-Gauss TD loss/dLogits parity + Dual-Number Sobolev 2nd-order parity
     with RMS embedder & FastRunningNorm!
  4. HistRingReplay exact episode-boundary & ring-wraparound history reconstruction!
  5. Differentiable H_obs=5 + mb_err(239) + FastRunningNorm + dense_track_w FastSobolevEngine
     vs pure PyTorch autograd!
  6. Full GSAC V4 graph_overlap CUDA Graph capture + replay + zero-NaN smoke test!
"""

from __future__ import annotations

import ctypes
import math
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from g1cuda.sim import G1_NQ, G1_NU, G1_NV, _ptr
from g1cuda.task_ops import (
    BM_ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
)
from gsac.fast_kernels import FastRunningNorm, hlg_td_loss_and_dlogits
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.fast_sobolev import FastSobolevEngine, dense_track_bonus_fwd, pack_gsac_obs_bf16
from gsac.fast_train import FastGSACTrainer, build_parser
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
    ANCHOR_REL_MAP,
    BM_BODY_PERM,
    G1_JOINT_PERM,
    G1_JOINT_SIGN,
    GOAL_FRAME_MAP,
    MBERR_MAP,
    PJ_MAP,
    PJ_UNSIGNED_MAP,
    PROPRIO_MAP,
    R6_COL_MAP,
    ROOT_ERR_MAP,
    XI_MAP,
    apply_sym_map,
    build_aobs_map,
    build_cobs_map,
)


def _mirror_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    # Under M = diag(1, -1, 1), rotation matrix M R(q) M corresponds to q' = (w, -x, +y, -z)
    out = q.clone()
    out[..., 1].neg_()
    out[..., 3].neg_()
    return out


def _mirror_quat_xyzw(q: torch.Tensor) -> torch.Tensor:
    # q_xyzw -> (-x, +y, -z, w)
    out = q.clone()
    out[..., 0].neg_()
    out[..., 2].neg_()
    return out


def test_1_3d_mirror_geometry() -> None:
    print("[Test 1] 3D sagittal mirror geometry through G1Cuda V4 obs/mberr...")
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    task = G1TrackingTask(device=dev, clips=["walk1_subject1"], actor_obs_mode="deployable", obs_hist=1, use_mberr=True)
    B = 16
    sim = G1TaskEngine(B, max_horizon=0, device=dev)

    fr = torch.randint(0, task.n_frames - 10, (B,), device=dev)
    st = task.sample_reset_states(fr, dr=True, reset_noise=True)
    q, v = st["q"], st["v"]
    pa = 0.25 * torch.randn((B, G1_NU), device=dev)
    a_nm = 0.25 * torch.randn((B, G1_NU), device=dev)
    eb, com, fric = st["enc_bias"], st["com"], st["friction"]

    # Build mirrored 3D robot & reference states!
    jp = torch.as_tensor(G1_JOINT_PERM, dtype=torch.long, device=dev)
    js = torch.as_tensor(G1_JOINT_SIGN, dtype=torch.float32, device=dev)
    bp = torch.as_tensor(BM_BODY_PERM, dtype=torch.long, device=dev)
    m_v = torch.tensor([1.0, -1.0, 1.0], device=dev)
    m_w = torch.tensor([-1.0, 1.0, -1.0], device=dev)

    qm = q.clone()
    qm[:, :3] = q[:, :3] * m_v
    qm[:, 3:7] = _mirror_quat_xyzw(q[:, 3:7])
    qm[:, 7:] = q[:, 7:].index_select(-1, jp) * js
    vm = v.clone()
    vm[:, :3] = v[:, :3] * m_v
    vm[:, 3:6] = v[:, 3:6] * m_w
    vm[:, 6:] = v[:, 6:].index_select(-1, jp) * js
    am = a_nm.index_select(-1, jp) * js
    pam = pa.index_select(-1, jp) * js
    ebm = eb.index_select(-1, jp) * js
    comm = com * m_v

    # Mirror reference frame slices [B, ...]
    rq_cur = task.ref_qpos_xyzw[fr]
    rq_m = rq_cur.clone()
    rq_m[:, :3] = rq_cur[:, :3] * m_v
    rq_m[:, 3:7] = _mirror_quat_xyzw(rq_cur[:, 3:7])
    rq_m[:, 7:] = rq_cur[:, 7:].index_select(-1, jp) * js
    rbp = task.ref_body_pos[fr]
    rbq = task.ref_body_quat[fr]
    rbl = task.ref_body_lin[fr]
    rba = task.ref_body_ang[fr]
    rbp_m = rbp.index_select(1, bp) * m_v
    rbq_m = _mirror_quat_wxyz(rbq.index_select(1, bp))
    rbl_m = rbl.index_select(1, bp) * m_v
    rba_m = rba.index_select(1, bp) * m_w

    idx_id = torch.arange(B, dtype=torch.int32, device=dev)
    zero_u8 = torch.zeros((B,), dtype=torch.uint8, device=dev)
    tcfg = sim._make_task_cfg()
    s = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    def _run(qi, vi, ai, pai, ebi, rqi, rbpi, rbqi, rbli, rbai):
        rew = torch.empty((B,), device=dev)
        term = torch.empty((B,), device=dev)
        prop = torch.empty((B, BM_PROPRIO_DIM), device=dev)
        anc = torch.empty((B, BM_ANCHOR_DIM), device=dev)
        rerr = torch.empty((B, BM_ROOT_ERR_DIM), device=dev)
        mb = torch.empty((B, BM_MBERR_DIM), device=dev)
        rc = sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg), B, 1,
            _ptr(qi), _ptr(vi), _ptr(ai), _ptr(pai), _ptr(ebi),
            _ptr(rqi.contiguous()), _ptr(rbpi.contiguous()), _ptr(rbqi.contiguous()),
            _ptr(rbli.contiguous()), _ptr(rbai.contiguous()),
            _ptr(idx_id), _ptr(idx_id), _ptr(zero_u8),
            _ptr(rew), _ptr(term), _ptr(prop), _ptr(anc), _ptr(rerr),
            ctypes.c_void_p(0), _ptr(mb), s,
        )
        assert rc == 0, rc
        return rew, prop, anc, rerr, mb

    rew1, prop1, anc1, rerr1, mb1 = _run(q, v, a_nm, pa, eb, rq_cur, rbp, rbq, rbl, rba)
    rew2, prop2, anc2, rerr2, mb2 = _run(qm, vm, am, pam, ebm, rq_m, rbp_m, rbq_m, rbl_m, rba_m)

    # Verify reward invariance & every obs component equivariance!
    e_rew = (rew2 - rew1).abs().max().item()
    e_prop = (prop2 - apply_sym_map(prop1, PROPRIO_MAP)).abs().max().item()
    e_anc = (anc2 - apply_sym_map(anc1, ANCHOR_REL_MAP)).abs().max().item()
    e_rerr = (rerr2 - apply_sym_map(rerr1, ROOT_ERR_MAP)).abs().max().item()
    e_mb = (mb2 - apply_sym_map(mb1, MBERR_MAP)).abs().max().item()

    # Also verify tilt_only ori6d equivariance!
    q_root1 = quat_norm_wxyz(torch.stack((q[:, 6], q[:, 3], q[:, 4], q[:, 5]), dim=-1))
    q_root2 = quat_norm_wxyz(torch.stack((qm[:, 6], qm[:, 3], qm[:, 4], qm[:, 5]), dim=-1))
    rq1 = quat_norm_wxyz(torch.stack((rq_cur[:, 6], rq_cur[:, 3], rq_cur[:, 4], rq_cur[:, 5]), dim=-1))
    rq2 = quat_norm_wxyz(torch.stack((rq_m[:, 6], rq_m[:, 3], rq_m[:, 4], rq_m[:, 5]), dim=-1))
    def _tilt6(qr, rqr):
        qt = quat_mul_wxyz(quat_inv_wxyz(yaw_quat_wxyz(qr)), qr)
        rqt = quat_mul_wxyz(quat_inv_wxyz(yaw_quat_wxyz(rqr)), rqr)
        rm = quat_to_mat_wxyz(quat_mul_wxyz(quat_inv_wxyz(qt), rqt))
        return torch.cat((rm[:, :, 0], rm[:, :, 1]), dim=-1)
    e_tilt = (_tilt6(q_root2, rq2) - apply_sym_map(_tilt6(q_root1, rq1), R6_COL_MAP)).abs().max().item()

    # Verify xi_n equivariance!
    xi1 = torch.cat((((fric - 0.75) / 0.45).unsqueeze(-1), eb / 0.01, com / 0.05), dim=-1)
    xi2 = torch.cat((((fric - 0.75) / 0.45).unsqueeze(-1), ebm / 0.01, comm / 0.05), dim=-1)
    e_xi = (xi2 - apply_sym_map(xi1, XI_MAP)).abs().max().item()

    print(
        f"  rew={e_rew:.2e} prop={e_prop:.2e} anc={e_anc:.2e} rerr={e_rerr:.2e} "
        f"mb239={e_mb:.2e} tilt6={e_tilt:.2e} xi={e_xi:.2e}"
    )
    assert max(e_rew, e_prop, e_anc, e_rerr, e_mb, e_tilt, e_xi) < 1e-4


def test_2_sym_equivariance_and_normuon() -> None:
    print("[Test 2] Exact Actor equivariance & Critic invariance (--sym + FastRunningNorm + Polar-3 NorMuon)...")
    dev = torch.device("cuda:0")
    torch.manual_seed(1)
    obs_hist, goal_steps = 10, 4
    a_map = build_aobs_map("deployable", obs_hist, goal_steps)
    c_map = build_cobs_map(goal_steps, use_mberr=True)
    a_dim = len(a_map[0])
    c_dim = len(c_map[0])
    assert a_dim == 1208 and c_dim == 650

    a_norm = FastRunningNorm(a_dim, device=dev, sym_map=a_map)
    c_norm = FastRunningNorm(c_dim, device=dev, sym_map=c_map)
    # Feed asymmetric random data -> mirror pooling MUST still preserve exact symmetry!
    a_norm.update(torch.randn((512, a_dim), device=dev) * 2.5 + 0.7)
    c_norm.update(torch.randn((512, c_dim), device=dev) * 3.0 - 0.4)

    actor_m = FlashSACActor(2, a_dim, 256, 29, norm_type="ln", emb_norm_type="rms", act="silu", device=dev).to(dev)
    eval_m = FlashSACActor(2, a_dim, 256, 29, norm_type="ln", emb_norm_type="rms", act="silu", device=dev).to(dev)
    crit_m = FlashSACDoubleCritic(
        2, c_dim + 29, 256, num_bins=32, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_dist="hlg", zero_init_head=False, device=dev,
    ).to(dev)
    tcrit_m = FlashSACDoubleCritic(
        2, c_dim + 29, 256, num_bins=32, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_dist="hlg", zero_init_head=False, device=dev,
    ).to(dev)

    fa = FastActor(
        actor_m, eval_actor=eval_m, opt_type="normuon", obs_norm=a_norm, sym_in_map=a_map,
        ema_tau=0.005, ema_tau_start=0.08, ema_ramp_steps=100,
    )
    fc = FastDoubleCritic(
        crit_m, tcrit_m, cobs_dim=c_dim, action_dim=29, critic_dist="hlg",
        opt_type="normuon", obs_norm=c_norm, sym_cobs_map=c_map,
    )

    B = 32
    x = torch.randn((B, a_dim), device=dev)
    xm = apply_sym_map(x, a_map)
    c = torch.randn((B, c_dim), device=dev)
    cm = apply_sym_map(c, c_map)
    a = torch.tanh(torch.randn((B, 29), device=dev))
    am = apply_sym_map(a, PJ_MAP)

    ws_a = fa.get_workspace(B, slot=0)
    ws_c = fc.get_workspace(B, slot=0)

    def _check(tag: str) -> None:
        # Check in FP32 via canonical PyTorch modules (no BF16 rounding noise!)
        xn = a_norm.apply_fwd_copy(x)
        xmn = a_norm.apply_fwd_copy(xm)
        m1, s1 = actor_m.get_mean_and_std(xn, training=False)
        m2, s2 = actor_m.get_mean_and_std(xmn, training=False)
        em = (m2 - apply_sym_map(m1, PJ_MAP)).abs().max().item()
        es = (s2 - apply_sym_map(s1, PJ_UNSIGNED_MAP)).abs().max().item()

        cn = c_norm.apply_fwd_copy(c)
        cmn = c_norm.apply_fwd_copy(cm)
        x1_e = torch.cat((cn, a), dim=-1).unsqueeze(0).expand(2, -1, -1)
        x2_e = torch.cat((cmn, am), dim=-1).unsqueeze(0).expand(2, -1, -1)
        l1 = crit_m.predictor.forward_logits(crit_m.post_norm(crit_m._encode_trunk_ens(x1_e, training=False)))
        l2 = crit_m.predictor.forward_logits(crit_m.post_norm(crit_m._encode_trunk_ens(x2_e, training=False)))
        ec = (l2 - l1).abs().max().item()
        print(f"  [{tag}] actor_mean={em:.2e} actor_std={es:.2e} critic_logits={ec:.2e}")
        assert em < 2e-5 and es < 2e-5 and ec < 2e-5

    _check("init")

    # Run 3 real asymmetric gradient + Polar-3 NorMuon + RowRenormalizer steps!
    eps = torch.randn((B, 29), device=dev)
    for _ in range(3):
        fa.pack.zero_grad()
        act_out, _ = fa.sample_fwd(x, eps, ws_a)
        fa.sample_bwd(torch.randn_like(act_out), torch.randn((B,), device=dev) * 0.01, eps, ws_a, do_dw=True)
        fa.pack.step(do_renorm=True, do_polyak=True)

        fc.pack.zero_grad()
        fc.forward_logits(c, a, ws_c)
        ws_c.dlogits.copy_(torch.randn_like(ws_c.dlogits) * 0.01)
        fc._backward_from_dlogits(ws_c, do_dw=True, do_dx=False)
        fc.pack.step(do_renorm=True, do_polyak=True)

    _check("after 3 NorMuon+Renorm steps")


def test_3_hlg_and_dual_sobolev_parity() -> None:
    print("[Test 3] HL-Gauss 32-atom TD parity & Dual-Number Sobolev parity (RMS emb + FastRunningNorm)...")
    dev = torch.device("cuda:0")
    torch.manual_seed(2)
    B, C, A, K = 64, 128, 29, 32
    v_min, v_max, gamma, sigma_ratio = -5.0, 5.0, 0.99, 0.75

    bin_w = (v_max - v_min) / K
    support = v_min + (torch.arange(K, dtype=torch.float32, device=dev) + 0.5) * bin_w
    edges = v_min + torch.arange(K + 1, dtype=torch.float32, device=dev) * bin_w
    sigma = sigma_ratio * bin_w

    next_logits = torch.randn((2, B, K), device=dev)
    pred_logits = torch.randn((2, B, K), device=dev, requires_grad=True)
    rew = torch.randn((B,), device=dev) * 0.05
    done = (torch.rand((B,), device=dev) < 0.1).float()
    trunc = (torch.rand((B,), device=dev) < 0.05).float() * done
    ent = torch.randn((B,), device=dev) * 0.02
    inv_den = torch.tensor([1.5], device=dev)

    # PyTorch reference HL-Gauss
    with torch.no_grad():
        np0 = F.softmax(next_logits[0], dim=-1)
        np1 = F.softmax(next_logits[1], dim=-1)
        qmin = torch.minimum((np0 * support).sum(-1), (np1 * support).sum(-1))
        boot = (1.0 - done + trunc).clamp(0.0, 1.0)
        y = (rew * inv_den[0] + boot * gamma * (qmin - ent)).clamp(v_min, v_max)
        cdf = torch.special.erf((edges.unsqueeze(0) - y.unsqueeze(1)) / (math.sqrt(2.0) * sigma))
        tp = (0.5 * (cdf[:, 1:] - cdf[:, :-1])).clamp_min(0.0)
        tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    lp = F.log_softmax(pred_logits, dim=-1)
    loss_ref = -(tp.unsqueeze(0) * lp).sum(dim=-1).mean()
    qmean_ref = (lp.exp() * support.view(1, 1, -1)).sum(dim=-1).mean()
    (dz_ref,) = torch.autograd.grad(loss_ref, pred_logits)

    dz_tri = torch.empty((2, B, K), dtype=torch.float32, device=dev)
    loss_tri = torch.zeros((1,), device=dev)
    qmean_tri = torch.zeros((1,), device=dev)
    hlg_td_loss_and_dlogits(
        next_logits, pred_logits.detach(), rew, done, trunc, ent, inv_den, support,
        dz_tri, loss_tri, qmean_tri, gamma=gamma, v_min=v_min, v_max=v_max, sigma_ratio=sigma_ratio,
    )
    e_l = abs(loss_tri.item() - loss_ref.item())
    e_q = abs(qmean_tri.item() - qmean_ref.item())
    e_dz = (dz_tri - dz_ref).abs().max().item()
    print(f"  HL-Gauss TD: d_loss={e_l:.2e} d_qmean={e_q:.2e} d_dlogits={e_dz:.2e}")
    assert e_l < 1e-5 and e_q < 1e-5 and e_dz < 1e-5

    # Dual-Number Sobolev 2nd-order parity with RMS embedder + FastRunningNorm + HL-Gauss-32!
    c_norm = FastRunningNorm(C, device=dev)
    c_norm.update(torch.randn((256, C), device=dev) * 2.0 + 0.5)
    cm = FlashSACDoubleCritic(
        2, C + A, 128, num_bins=K, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_dist="hlg", zero_init_head=False, device=dev,
    ).to(dev)
    tm = FlashSACDoubleCritic(
        2, C + A, 128, num_bins=K, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_dist="hlg", zero_init_head=False, device=dev,
    ).to(dev)
    fc = FastDoubleCritic(cm, tm, cobs_dim=C, action_dim=A, critic_dist="hlg", obs_norm=c_norm)
    ws = fc.get_workspace(B, slot=0, alloc_dual=True)

    cobs = torch.randn((B, C), device=dev)
    act = torch.tanh(torch.randn((B, A), device=dev)).requires_grad_(True)
    gtarg = torch.randn((B, A), device=dev) * 0.2
    vmask = torch.ones((B,), dtype=torch.bool, device=dev)
    gscale = torch.tensor(0.25, device=dev)

    # PyTorch create_graph=True reference
    c_in_ref = c_norm.apply_fwd_copy(cobs)
    q_ref = cm.forward_values_per_member(c_in_ref, act.unsqueeze(0).expand(2, -1, -1), training=False)
    ga_ref = torch.stack(
        [torch.autograd.grad(q_ref[e].sum(), act, create_graph=True)[0] for e in range(2)], dim=0
    )
    diff_s = (ga_ref - gtarg.unsqueeze(0)) / gscale
    loss_sob_ref = F.huber_loss(diff_s, torch.zeros_like(diff_s), reduction="none", delta=1.0).sum(-1).mean()
    params_list = list(cm.parameters())
    grads_ref = torch.autograd.grad(0.5 * loss_sob_ref, params_list)
    grad_by_ptr = {p.data_ptr(): g for p, g in zip(params_list, grads_ref, strict=True)}
    flat_ref = torch.cat([grad_by_ptr[w.data_ptr()].flatten() for w in fc.pack.param_views_fp32])

    # FastDoubleCritic Dual-Number Sobolev
    fc.pack.zero_grad()
    lo = torch.zeros((), device=dev)
    co = torch.zeros((), device=dev)
    gp = torch.zeros((), device=dev)
    gt = torch.zeros((), device=dev)
    fc.sobolev_huber_bwd(
        cobs, act.detach(), gtarg, vmask, gscale, ws, lambda_a=0.5, huber_delta=1.0,
        loss_out=lo, cos_out=co, gpred_out=gp, gtarg_out=gt,
    )
    flat_fast = torch.cat([g.flatten() for g in fc.pack.grad_views_fp32])
    cos_w = F.cosine_similarity(flat_fast, flat_ref, dim=0).item()
    print(f"  Dual-Number Sobolev (RMS+Norm+HLG32): loss_err={abs(lo.item()-loss_sob_ref.item()):.2e} weight_grad_cos={cos_w:.6f}")
    assert cos_w > 0.999


def test_4_hist_ring_replay() -> None:
    print("[Test 4] HistRingReplay episode-boundary & wraparound exact reconstruction...")
    dev = torch.device("cuda:0")
    torch.manual_seed(3)
    W, T_ring, H_obs, G = 16, 16, 10, 4
    n_f = 500
    ref_last = torch.full((n_f,), n_f - 1, dtype=torch.int32, device=dev)
    goal_feat = torch.randn((n_f, 68), device=dev)
    rep = HistRingReplay(
        capacity=W * T_ring, num_envs=W, obs_hist=H_obs, anc_a_dim=6, goal_steps=G,
        cobs_dim=32, ref_last_i32=ref_last, goal_feat=goal_feat, store_phys=True, device=dev,
    )

    # Simulate 25 steps (> T_ring=16 to force ring wraparound!) with random resets
    hist_gt = torch.zeros((W, H_obs, 93), dtype=torch.bfloat16, device=dev)
    ep = torch.zeros((W,), dtype=torch.int32, device=dev)
    frame = torch.randint(0, 200, (W,), dtype=torch.int32, device=dev)
    prop = torch.randn((W, 93), device=dev).to(torch.bfloat16)
    hist_gt.copy_(prop.unsqueeze(1).expand(W, H_obs, 93))

    # Keep ground-truth snapshots indexed by ring slot!
    gt_aobs = torch.zeros((T_ring, W, rep.aobs_dim), dtype=torch.bfloat16, device=dev)
    gt_naobs = torch.zeros((T_ring, W, rep.aobs_dim), dtype=torch.bfloat16, device=dev)
    gt_hist = torch.zeros((T_ring, W, H_obs, 93), dtype=torch.bfloat16, device=dev)

    for step in range(25):
        anc = torch.randn((W, 6), device=dev).to(torch.bfloat16)
        nprop = torch.randn((W, 93), device=dev).to(torch.bfloat16)
        nanc = torch.randn((W, 6), device=dev).to(torch.bfloat16)
        nframe = torch.minimum(frame + 1, ref_last[frame.long()])
        done = (torch.rand((W,), device=dev) < 0.2)

        nhist = torch.cat((hist_gt[:, 1:, :], nprop.unsqueeze(1)), dim=1)
        g_cur = torch.cat([goal_feat[torch.minimum(frame + g, ref_last[frame.long()]).long()] for g in range(G)], dim=-1).to(torch.bfloat16)
        g_nxt = torch.cat([goal_feat[torch.minimum(nframe + g, ref_last[nframe.long()]).long()] for g in range(G)], dim=-1).to(torch.bfloat16)

        slot = step % T_ring
        gt_aobs[slot] = torch.cat((hist_gt.reshape(W, -1), anc, g_cur), dim=-1)
        gt_naobs[slot] = torch.cat((nhist.reshape(W, -1), nanc, g_nxt), dim=-1)
        gt_hist[slot] = hist_gt

        rep.add(
            prop_noisy=prop, next_prop_noisy=nprop, anc_noisy=anc, next_anc_noisy=nanc,
            cobs=torch.zeros((W, 32), dtype=torch.bfloat16, device=dev),
            next_cobs=torch.zeros((W, 32), dtype=torch.bfloat16, device=dev),
            action=torch.zeros((W, 29), device=dev), reward=torch.zeros((W,), device=dev),
            done=done.float(), trunc_boot=torch.zeros((W,), device=dev),
            frame_t=frame, next_frame_t=nframe, ep_t=ep,
            q_t=torch.zeros((W, G1_NQ), device=dev), v_t=torch.zeros((W, G1_NV), device=dev),
            ws_t=torch.zeros((W, G1_NV), device=dev), prev_a_t=torch.zeros((W, G1_NU), device=dev),
            is_fresh_t=torch.zeros((W,), dtype=torch.uint8, device=dev),
            friction_t=torch.ones((W,), device=dev),
            enc_bias_t=torch.zeros((W, G1_NU), device=dev), com_t=torch.zeros((W, 3), device=dev),
        )

        # Advance state with resets
        rst_p = torch.randn((W, 93), device=dev).to(torch.bfloat16)
        rst_h = rst_p.unsqueeze(1).expand(W, H_obs, 93)
        prop = torch.where(done.unsqueeze(-1), rst_p, nprop)
        hist_gt = torch.where(done.unsqueeze(-1).unsqueeze(-1), rst_h, nhist)
        ep = torch.where(done, torch.zeros_like(ep), ep + 1)
        frame = torch.where(done, torch.randint(0, 200, (W,), dtype=torch.int32, device=dev), nframe)

    # Sample TD batch and verify non-clamped slots (steps 15..24, which have full 10-step ring history!)
    buf = rep.allocate_batch_buffers(256, include_phys=False)
    rep.sample_into(buf, include_phys=False)
    t_i = buf["_t_idx"].long()
    w_i = buf["_w_idx"].long()
    seq_t = rep.step_seq[t_i]
    # Only slots with seq_t >= seq_oldest + H_obs - 1 match uncapped gt_aobs; older wrapped slots clamp safely!
    seq_oldest = 25 - T_ring
    full_avail = (seq_t - seq_oldest) >= (H_obs - 1)
    assert full_avail.any()
    e_a = (buf["aobs"][full_avail] - gt_aobs[t_i[full_avail], w_i[full_avail]]).float().abs().max().item()
    e_na = (buf["next_aobs"][full_avail] - gt_naobs[t_i[full_avail], w_i[full_avail]]).float().abs().max().item()
    print(f"  HistRingReplay exact match (after wraparound): aobs_err={e_a:.2e} next_aobs_err={e_na:.2e}")
    assert e_a == 0.0 and e_na == 0.0


def test_5_sobolev_hist_mberr_parity() -> None:
    print("[Test 5] Differentiable H_obs=5 + mb_err(239) + FastRunningNorm FastSobolevEngine parity...")
    dev = torch.device("cuda:0")
    torch.manual_seed(4)
    B, H, H_obs = 16, 4, 5
    task = G1TrackingTask(
        device=dev, clips=["walk1_subject1"], actor_obs_mode="deployable", obs_hist=H_obs, use_mberr=True
    )
    sim = G1TaskEngine(B, max_horizon=H, device=dev, substeps=4, dt=0.005)
    sim.warmup()

    a_norm = FastRunningNorm(task.actor_obs_dim, device=dev)
    c_norm = FastRunningNorm(task.critic_obs_dim, device=dev)
    a_norm.update(torch.randn((256, task.actor_obs_dim), device=dev) * 0.5)
    c_norm.update(torch.randn((256, task.critic_obs_dim), device=dev) * 0.5)

    actor_m = FlashSACActor(2, task.actor_obs_dim, 128, 29, norm_type="ln", emb_norm_type="rms", act="silu", device=dev).to(dev)
    crit_m = FlashSACDoubleCritic(
        2, task.critic_obs_dim + 29, 128, num_bins=32, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_dist="hlg", zero_init_head=False, device=dev,
    ).to(dev)
    tcrit_m = FlashSACDoubleCritic(
        2, task.critic_obs_dim + 29, 128, num_bins=32, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_dist="hlg", zero_init_head=False, device=dev,
    ).to(dev)
    tcrit_m.load_state_dict(crit_m.state_dict())

    fa = FastActor(actor_m, obs_norm=a_norm)
    fc = FastDoubleCritic(crit_m, tcrit_m, cobs_dim=task.critic_obs_dim, action_dim=29, critic_dist="hlg", obs_norm=c_norm)
    dense_w = torch.tensor(0.3, device=dev)
    eng = FastSobolevEngine(
        batch_size=B, horizon=H, sim_sob=sim, task=task, fast_actor=fa, fast_critic=fc,
        gamma=0.99, kappa=0.0, sob_clip="rms", deterministic_target_actor=False, dense_w_t=dense_w,
    )

    fr = torch.randint(10, task.n_frames - 40, (B,), device=dev)
    st = task.sample_reset_states(fr, dr=True, reset_noise=True)
    a0 = torch.tanh(0.3 * torch.randn((B, 29), device=dev))
    hist_init = (0.1 * torch.randn((B, H_obs, 93), device=dev)).to(torch.bfloat16)
    eps_list = [torch.randn((B, 29), device=dev) for _ in range(H)]
    alpha_t = torch.tensor(0.02, device=dev)
    rscale_t = torch.tensor(1.2, device=dev)

    phys_batch = {
        "q_t": st["q"], "v_t": st["v"], "ws_t": torch.zeros((B, G1_NV), device=dev),
        "prev_a_t": st["prev_a"], "frame_t": st["frame"].to(torch.int32),
        "ep_t": torch.zeros((B,), dtype=torch.int32, device=dev),
        "is_fresh_t": st["is_fresh"].to(torch.uint8),
        "friction_t": st["friction"], "enc_bias_t": st["enc_bias"], "com_t": st["com"],
        "action": a0, "hist_init": hist_init,
    }
    g_fast, vmask = eng.compute_target_grad(phys_batch, alpha_t, rscale_t, eps_override=eps_list)

    # Pure PyTorch autograd reference through step_kin_diff + H_obs sliding history + mb_err(239) + dense_track!
    a0_req = a0.clone().requires_grad_(True)
    q, v, ws = st["q"].clone(), st["v"].clone(), torch.zeros((B, G1_NV), device=dev)
    pa = st["prev_a"].clone()
    frame = st["frame"].clone()
    is_fresh = st["is_fresh"].clone()
    hist = hist_init.float()
    total_obj = torch.zeros((B,), device=dev)
    alive = torch.ones((B,), dtype=torch.bool, device=dev)

    def _mberr_pt(q1, xp, xq, cv, fr_n):
        pos = xp[:, task.bm_link_ids, :]
        quat = quat_norm_wxyz(xq[:, task.bm_link_ids, :])
        ang = cv[:, task.bm_link_ids, :3]
        lin = cv[:, task.bm_link_ids, 3:]
        rp, rq = task.ref_body_pos[fr_n], task.ref_body_quat[fr_n]
        rl, ra = task.ref_body_lin[fr_n], task.ref_body_ang[fr_n]
        k = task.anchor_k
        ra_p, ra_q, ma_p, ma_q = pos[:, k], quat[:, k], rp[:, k], rq[:, k]
        d_pos = torch.cat((ra_p[:, :2], ma_p[:, 2:3]), dim=-1)
        d_ori = yaw_quat_wxyz(quat_mul_wxyz(ra_q, quat_inv_wxyz(ma_q))).unsqueeze(1).expand_as(rq)
        rel_p = d_pos.unsqueeze(1) + quat_rot_wxyz(rp - ma_p.unsqueeze(1), d_ori)
        rel_q = quat_mul_wxyz(d_ori, rq)
        qyi = quat_inv_wxyz(yaw_quat_wxyz(ra_q)).unsqueeze(1).expand_as(rq)
        eb_p = quat_rot_wxyz(rel_p - pos, qyi).reshape(B, 42)
        rm = quat_to_mat_wxyz(quat_mul_wxyz(quat_inv_wxyz(quat), rel_q))
        eb_o = torch.cat((rm[:, :, :, 0], rm[:, :, :, 1]), dim=-1).reshape(B, 84)
        eb_l = quat_rot_wxyz(rl - lin, qyi).reshape(B, 42)
        eb_a = quat_rot_wxyz(ra - ang, qyi).reshape(B, 42)
        eq = task.ref_qpos_xyzw[fr_n, 7:] - q1[:, 7:]
        return torch.cat((eb_p, eb_o, eb_l, eb_a, eq), dim=-1)

    for k in range(H):
        if k == 0:
            a_nm = a0_req * task.action_range
        else:
            aobs_raw = torch.cat((hist.reshape(B, -1), anc[:, 3:9], task.goal_ref(frame)), dim=-1)
            aobs_n = ((aobs_raw - a_norm.mean) * a_norm.inv_std).clamp(-a_norm.clip, a_norm.clip)
            ak, info = actor_m.sample_with_eps(aobs_n, eps_list[k - 1], training=False)
            total_obj = total_obj + alive.float() * (0.99 ** k) * (-alpha_t * info["log_prob"])
            a_nm = ak * task.action_range
            pa = prev_a_nm
        ctrl = task.ctrl_of(a_nm, frame)
        fr_n = torch.minimum(frame + 1, task.ref_last[frame])
        q, v, ws, xp, xq, cv = sim.step_kin_diff(q, v, ws, ctrl, st["friction"], st["com"], slot=k)
        rew = task.compute_reward_diff(q, xp, xq, cv, a_nm, pa, frame, fr_n, is_fresh, term_penalty=task.term_penalty)
        mb = _mberr_pt(q, xp, xq, cv, fr_n)
        # Smooth pseudo-Huber dense aid
        u_p = (mb[:, :42] ** 2).sum(-1) / 14.0
        u_q = (mb[:, 210:239] ** 2).sum(-1) / 29.0
        r_d = -0.02 * dense_w * ((0.25**2) * (torch.sqrt(1.0 + u_p / (0.25**2)) - 1.0) + 0.5 * (0.35**2) * (torch.sqrt(1.0 + u_q / (0.35**2)) - 1.0))
        total_obj = total_obj + alive.float() * (0.99 ** k) * rscale_t * (rew + r_d)

        # Compute clean prop, anc, rerr
        aobs_1, cobs_1 = task.compute_obs_diff(q, v, xp, xq, a_nm, fr_n, st["friction"], st["enc_bias"], st["com"], add_obs_noise=False)
        prop = cobs_1[:, :93]
        anc = cobs_1[:, 93:102]
        rerr = cobs_1[:, 102:106]
        hist = torch.cat((hist[:, 1:, :], prop.unsqueeze(1)), dim=1)
        prev_a_nm = a_nm
        frame = fr_n
        is_fresh = torch.zeros_like(is_fresh)

    # Terminal bootstrap
    aobs_H = torch.cat((hist.reshape(B, -1), anc[:, 3:9], task.goal_ref(frame)), dim=-1)
    aobs_Hn = ((aobs_H - a_norm.mean) * a_norm.inv_std).clamp(-a_norm.clip, a_norm.clip)
    aH, infoH = actor_m.sample_with_eps(aobs_Hn, eps_list[H - 1], training=False)
    xi_n = torch.cat((((st["friction"] - 0.75) / 0.45).unsqueeze(-1), st["enc_bias"] / 0.01, st["com"] / 0.05), dim=-1)
    cobs_H = torch.cat((prop, anc, rerr, mb, task.goal_ref(frame), xi_n), dim=-1)
    cobs_Hn = ((cobs_H - c_norm.mean) * c_norm.inv_std).clamp(-c_norm.clip, c_norm.clip)
    qH = tcrit_m.forward_values_per_member(cobs_Hn, aH.unsqueeze(0).expand(2, -1, -1), training=False).mean(dim=0)
    total_obj = total_obj + (0.99 ** H) * (qH - alpha_t * infoH["log_prob"])
    (g_ref,) = torch.autograd.grad((total_obj * vmask.float()).sum(), a0_req)

    cos_s = F.cosine_similarity(g_fast[vmask].flatten(), g_ref[vmask].flatten(), dim=0).item()
    print(f"  Sobolev H={H} H_obs={H_obs} mb_err+Norm+dense: valid={vmask.sum().item()}/{B} cos={cos_s:.6f}")
    assert vmask.sum().item() > 0 and cos_s > 0.995


def test_6_full_v4_cuda_graph_smoke() -> None:
    print("[Test 6] Full GSAC V4 graph_overlap CUDA Graph capture + 10 replays smoke test...")
    with tempfile.TemporaryDirectory() as tmp:
        argv = [
            "--out", tmp,
            "--clips", "walk1_subject1",
            "--mode", "graph_overlap",
            "--actor-obs-mode", "deployable",
            "--obs-hist", "10",
            "--use-mberr",
            "--obs-norm",
            "--sym",
            "--critic-dist", "hlg",
            "--num-atoms", "32",
            "--zero-init-critic-head",
            "--opt", "normuon",
            "--ema-tau-start", "0.08",
            "--ema-ramp-steps", "5000",
            "--reset-sampling", "deficit",
            "--short-long-ep",
            "--sob-clip", "rms",
            "--sobolev-kappa", "2.0",
            "--dense-track-w", "0.2",
            "--num-envs", "256",
            "--batch-size", "256",
            "--sobolev-batch", "128",
            "--sobolev-horizon", "4",
            "--replay-capacity", "8192",
            "--warmup-collect", "4",
            "--actor-hidden", "256",
            "--critic-hidden", "256",
        ]
        args = build_parser().parse_args(argv)
        tr = FastGSACTrainer(args)
        cap_s = tr.warmup_and_capture()
        for it in range(1, 11):
            tr.step_iter(it)
        m = tr.read_metrics()
        print(
            f"  V4 CUDA Graph captured in {cap_s:.2f}s | 10 replays OK | "
            f"c_loss={m['critic_loss']:.3f} sob_cos={m['sobolev_cos_sim']:.3f} q={m['q_mean']:.3f}"
        )
        for k, v in m.items():
            assert math.isfinite(v), f"Non-finite metric {k}={v}"


if __name__ == "__main__":
    test_1_3d_mirror_geometry()
    test_2_sym_equivariance_and_normuon()
    test_3_hlg_and_dual_sobolev_parity()
    test_4_hist_ring_replay()
    test_5_sobolev_hist_mberr_parity()
    test_6_full_v4_cuda_graph_smoke()
    print("\nALL 6 GSAC V4 TESTS PASSED!")
