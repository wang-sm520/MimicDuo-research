"""Phase 1 Verification: Bit-exact numerical parity & Roofline speedup of V5 fused CUDA step kernels."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gsac.fast_train import FastGSACTrainer, build_parser as gsac_parser
from gsac.sapo_train import SAPOTrainer, build_parser as sapo_parser


def _clone_state_sapo(tr: SAPOTrainer):
    return {
        "q": tr.q_buf[tr.h].clone(),
        "v": tr.v_buf[tr.h].clone(),
        "ws": tr.ws_buf[tr.h].clone(),
        "pa": tr.pa_buf[tr.h].clone(),
        "frame": tr.frame_buf[tr.h].clone(),
        "ep": tr.ep_buf[tr.h].clone(),
        "fresh": tr.fresh_buf[tr.h].clone(),
        "fric": tr.fric_buf[tr.h].clone(),
        "enc": tr.enc_buf[tr.h].clone(),
        "com": tr.com_buf[tr.h].clone(),
        "hist": tr.hist_buf[tr.h].clone(),
        "aobs": tr.aobs_all[tr.h].clone(),
        "cobs": tr.cobs_all[tr.h].clone(),
    }


def _restore_state_sapo(tr: SAPOTrainer, s):
    h = tr.h
    tr.q_buf[h].copy_(s["q"])
    tr.v_buf[h].copy_(s["v"])
    tr.ws_buf[h].copy_(s["ws"])
    tr.pa_buf[h].copy_(s["pa"])
    tr.frame_buf[h].copy_(s["frame"])
    tr.ep_buf[h].copy_(s["ep"])
    tr.fresh_buf[h].copy_(s["fresh"])
    tr.fric_buf[h].copy_(s["fric"])
    tr.enc_buf[h].copy_(s["enc"])
    tr.com_buf[h].copy_(s["com"])
    tr.hist_buf[h].copy_(s["hist"])
    tr.aobs_all[h].copy_(s["aobs"])
    tr.cobs_all[h].copy_(s["cobs"])


def test_sapo_v5_fuse_parity():
    args = sapo_parser().parse_args([
        "--out", "/tmp/test_p1_sapo", "--mode", "eager", "--no-obs-noise", "--no-dr", "--no-reset-noise",
        "--num-envs", "128", "--horizon", "8", "--actor-obs-mode", "deployable", "--obs-hist", "5",
        "--use-mberr", "--obs-norm", "--sym", "--seed", "7",
    ])
    tr = SAPOTrainer(args)
    assert tr.use_v5_fuse is True
    # Run 1 warmup step to populate non-trivial obs_norm & V(s) weights
    tr.rollout_and_bwd(update_norms=True, apply_actor_step=False, apply_critic_step=True)
    snap = _clone_state_sapo(tr)
    eps = [torch.randn((tr.w, 29), device=tr.device) for _ in range(tr.h)]

    # Run unfused v4
    torch.manual_seed(123); torch.cuda.manual_seed_all(123)
    tr.use_v5_fuse = False
    tr.rollout_and_bwd(eps_override=eps, update_norms=False, apply_actor_step=False, apply_critic_step=False)
    g_ref = tr.fast_actor.pack.g_fp32.clone()
    aobs_ref = tr.aobs_all.clone()
    cobs_ref = tr.cobs_all.clone()
    rew_ref = tr.rew_all.clone()
    done_ref = tr.done_all.clone()
    wsum_ref = tr.phys_w_sum.clone()

    # Restore exact state and run fused v5
    _restore_state_sapo(tr, snap)
    torch.manual_seed(123); torch.cuda.manual_seed_all(123)
    tr.use_v5_fuse = True
    tr.rollout_and_bwd(eps_override=eps, update_norms=False, apply_actor_step=False, apply_critic_step=False)
    g_v5 = tr.fast_actor.pack.g_fp32.clone()

    cos = float(F.cosine_similarity(g_ref.unsqueeze(0), g_v5.unsqueeze(0)).item())
    rel = float((g_ref - g_v5).norm().item() / max(g_ref.norm().item(), 1e-8))
    aobs_err = float((aobs_ref.float() - tr.aobs_all.float()).abs().max().item())
    cobs_err = float((cobs_ref.float() - tr.cobs_all.float()).abs().max().item())
    rew_err = float((rew_ref - tr.rew_all).abs().max().item())
    done_diff = int((done_ref != tr.done_all).sum().item())
    wsum_err = float((wsum_ref - tr.phys_w_sum).abs().item())
    print(
        f"[SAPO v4 vs v5] cos={cos:.7f} rel={rel:.2e} aobs_err={aobs_err:.2e} "
        f"cobs_err={cobs_err:.2e} rew_err={rew_err:.2e} done_diff={done_diff} wsum_err={wsum_err:.2e}"
    )
    assert done_diff == 0
    assert aobs_err == 0.0 and cobs_err == 0.0 and rew_err == 0.0
    assert cos > 0.99999 and rel < 1e-4


def test_gsac_v6_v5_fuse_parity():
    args = gsac_parser().parse_args([
        "--out", "/tmp/test_p1_v6", "--algo", "gsac", "--v6-hybrid", "--mode", "eager",
        "--no-obs-noise", "--no-dr", "--no-reset-noise",
        "--num-envs", "128", "--sobolev-horizon", "8", "--sob-keep", "4",
        "--actor-obs-mode", "deployable", "--obs-hist", "5", "--use-mberr", "--obs-norm", "--sym",
        "--critic-dist", "hlg", "--num-atoms", "32", "--td-lam-weight", "0.0", "--sob-clip", "rms", "--seed", "7",
    ])
    tr = FastGSACTrainer(args)
    vc = tr.v5_collector
    assert vc is not None and vc.use_v5_fuse is True
    rscale = tr.reward_normalizer.get_scale()
    vc.rollout_collect_and_bwd(tr.alpha_t[0], rscale, do_sobolev=True, do_td_lam=False, do_actor_phys=True)

    h = vc.h
    snap = {
        "q": vc.q_buf[h].clone(), "v": vc.v_buf[h].clone(), "ws": vc.ws_buf[h].clone(),
        "pa": vc.pa_buf[h].clone(), "frame": vc.frame_buf[h].clone(), "ep": vc.ep_buf[h].clone(),
        "fresh": vc.fresh_buf[h].clone(), "fric": vc.fric_buf[h].clone(), "enc": vc.enc_buf[h].clone(),
        "com": vc.com_buf[h].clone(), "hist": vc.hist_buf[h].clone(), "aobs": vc.aobs_all[h].clone(),
        "cobs": vc.cobs_all[h].clone(), "pn": vc.prop_noisy_buf[h].clone(), "an": vc.anc_a_noisy_buf[h].clone(),
    }
    eps = [torch.randn((vc.w, 29), device=vc.dev) for _ in range(h + 1)]

    def restore():
        vc.q_buf[h].copy_(snap["q"]); vc.v_buf[h].copy_(snap["v"]); vc.ws_buf[h].copy_(snap["ws"])
        vc.pa_buf[h].copy_(snap["pa"]); vc.frame_buf[h].copy_(snap["frame"]); vc.ep_buf[h].copy_(snap["ep"])
        vc.fresh_buf[h].copy_(snap["fresh"]); vc.fric_buf[h].copy_(snap["fric"]); vc.enc_buf[h].copy_(snap["enc"])
        vc.com_buf[h].copy_(snap["com"]); vc.hist_buf[h].copy_(snap["hist"]); vc.aobs_all[h].copy_(snap["aobs"])
        vc.cobs_all[h].copy_(snap["cobs"]); vc.prop_noisy_buf[h].copy_(snap["pn"]); vc.anc_a_noisy_buf[h].copy_(snap["an"])

    torch.manual_seed(456); torch.cuda.manual_seed_all(456)
    vc.use_v5_fuse = False
    vc.rollout_collect_and_bwd(
        tr.alpha_t[0], rscale, do_sobolev=True, do_td_lam=False, do_actor_phys=True,
        eps_override=eps, push_replay=False, defer_commit=True,
    )
    g_ref = vc.phys_g_flat.clone()
    sob_ref = vc.sob_ga_all.clone()
    sval_ref = vc.sob_valid_all.clone()
    aobs_ref = vc.aobs_all.clone()
    cobs_ref = vc.cobs_all.clone()
    aobsH_ref = vc.aobs_H_raw.clone()
    pn_ref = vc.prop_noisy_post_all.clone()

    restore()
    torch.manual_seed(456); torch.cuda.manual_seed_all(456)
    vc.use_v5_fuse = True
    vc.rollout_collect_and_bwd(
        tr.alpha_t[0], rscale, do_sobolev=True, do_td_lam=False, do_actor_phys=True,
        eps_override=eps, push_replay=False, defer_commit=True,
    )
    g_v5 = vc.phys_g_flat.clone()
    cos_p = float(F.cosine_similarity(g_ref.unsqueeze(0), g_v5.unsqueeze(0)).item())
    rel_p = float((g_ref - g_v5).norm().item() / max(g_ref.norm().item(), 1e-8))
    cos_s = float(F.cosine_similarity(sob_ref.reshape(1, -1), vc.sob_ga_all.reshape(1, -1)).item())
    rel_s = float((sob_ref - vc.sob_ga_all).norm().item() / max(sob_ref.norm().item(), 1e-8))
    sval_diff = int((sval_ref != vc.sob_valid_all).sum().item())
    aobs_err = float((aobs_ref.float() - vc.aobs_all.float()).abs().max().item())
    cobs_err = float((cobs_ref.float() - vc.cobs_all.float()).abs().max().item())
    aobsH_err = float((aobsH_ref.float() - vc.aobs_H_raw.float()).abs().max().item())
    pn_err = float((pn_ref.float() - vc.prop_noisy_post_all.float()).abs().max().item())
    print(
        f"[V6   v4 vs v5] phys_cos={cos_p:.7f} phys_rel={rel_p:.2e} sob_cos={cos_s:.7f} sob_rel={rel_s:.2e} "
        f"sval_diff={sval_diff} aobs={aobs_err:.1e} cobs={cobs_err:.1e} aobsH={aobsH_err:.1e} pn={pn_err:.1e}"
    )
    assert sval_diff == 0
    assert aobs_err == 0.0 and cobs_err == 0.0 and aobsH_err == 0.0 and pn_err == 0.0
    assert cos_p > 0.99999 and rel_p < 1e-4
    assert cos_s > 0.99999 and rel_s < 1e-4


def bench_phase1_speedup():
    def measure(fn, n=12):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(n): fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / n

    for dt, ss, mi, w, h in [("0.005", "4", "12", "1024", "24"), ("0.010", "2", "6", "2048", "16")]:
        args = sapo_parser().parse_args([
            "--out", "/tmp/bench_p1_sapo", "--mode", "graph",
            "--g1-dt", dt, "--g1-substeps", ss, "--g1-max-iters", mi, "--num-envs", w, "--horizon", h,
            "--v-updates", "8", "--v-batch-size", "4096",
        ])
        tr = SAPOTrainer(args)
        tr.use_v5_fuse = False
        tr.warmup_and_capture()
        t_v4 = measure(lambda: tr._graph.replay())
        t_v4_r = measure(lambda: tr.rollout_and_bwd(apply_actor_step=True, apply_critic_step=False), 8)
        tr.use_v5_fuse = True
        tr._graph = None
        tr.warmup_and_capture()
        t_v5 = measure(lambda: tr._graph.replay())
        t_v5_r = measure(lambda: tr.rollout_and_bwd(apply_actor_step=True, apply_critic_step=False), 8)
        print(f"[BENCH SAPO W={w} H={h} dt={dt}x{ss}(it{mi})] roll+act: {t_v4_r:.2f}ms -> {t_v5_r:.2f}ms ({t_v4_r/t_v5_r:.2f}x) | GRAPH: {t_v4:.2f}ms -> {t_v5:.2f}ms")
        del tr; torch.cuda.empty_cache()

    for dt, ss, mi, w, h in [("0.005", "4", "12", "1024", "16"), ("0.010", "2", "6", "1024", "16")]:
        args = gsac_parser().parse_args([
            "--out", "/tmp/bench_p1_v6", "--algo", "gsac", "--v6-hybrid", "--mode", "graph_overlap",
            "--g1-dt", dt, "--g1-substeps", ss, "--g1-max-iters", mi, "--num-envs", w, "--sobolev-horizon", h,
            "--critic-sob-every", "2", "--muon-steps", "2", "--td-lam-weight", "0.0", "--no-v5-sob-all-updates",
            "--sob-clip", "rms", "--replay-capacity", "524288",
        ])
        tr = FastGSACTrainer(args)
        vc = tr.v5_collector
        assert vc is not None
        vc.use_v5_fuse = False
        tr.warmup_and_capture()
        t_v4 = measure(lambda: tr.step_iter(1))
        t_v4_r = measure(lambda: vc.rollout_collect_and_bwd(tr.alpha_t[0], tr.reward_normalizer.get_scale(), do_sobolev=True, do_td_lam=False, do_actor_phys=True, push_replay=False, defer_commit=True), 8)
        vc.use_v5_fuse = True
        tr._graph_sob = None; tr._graph_td = None
        tr.warmup_and_capture()
        t_v5 = measure(lambda: tr.step_iter(1))
        t_v5_r = measure(lambda: vc.rollout_collect_and_bwd(tr.alpha_t[0], tr.reward_normalizer.get_scale(), do_sobolev=True, do_td_lam=False, do_actor_phys=True, push_replay=False, defer_commit=True), 8)
        print(f"[BENCH V6   W={w} H={h} dt={dt}x{ss}(it{mi})] roll+bwd: {t_v4_r:.2f}ms -> {t_v5_r:.2f}ms ({t_v4_r/t_v5_r:.2f}x) | GRAPH: {t_v4:.2f}ms -> {t_v5:.2f}ms")
        del tr; torch.cuda.empty_cache()


if __name__ == "__main__":
    test_sapo_v5_fuse_parity()
    test_gsac_v6_v5_fuse_parity()
    bench_phase1_speedup()
    print("PHASE1_ALL_PASS")
