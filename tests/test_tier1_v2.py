"""Unit tests for MimicDuo Tier-1 v2 (Track 1 fixes + Track 2 breakthroughs + fast pi_body)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gsac.bones_curriculum import _ExamFastActor
from gsac.fast_kernels import FastRunningNorm, _polar_ns_sym
from gsac.fast_nets import FastActor
from gsac.networks import FlashSACActor
from gsac.pi_body import G1LocalPiBodyTorch
from gsac.sym import build_aobs_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_running_norm_freeze_slice():
    dev = torch.device("cuda:0")
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    dim = len(aobs_map[0])
    lo, hi = 936, 936 + 224  # exact pi_body slice

    rn = FastRunningNorm(dim, device=dev, eps=1e-2, sym_map=aobs_map, freeze_slice=(lo, hi))
    torch.manual_seed(0)
    for _ in range(5):
        x = torch.randn((256, dim), device=dev) * 5.0 + 3.0
        rn.update(x)

    # Frozen slice must stay exact identity: mean=0, var=1, inv_std=1!
    assert torch.allclose(rn.mean[lo:hi], torch.zeros(hi - lo, device=dev), atol=0.0)
    assert torch.allclose(rn.var[lo:hi], torch.ones(hi - lo, device=dev), atol=0.0)
    assert torch.allclose(rn.inv_std[lo:hi], torch.ones(hi - lo, device=dev), atol=0.0)
    # Non-frozen slices must actually adapt
    assert rn.mean[:lo].abs().mean().item() > 1.0
    assert rn.mean[hi:].abs().mean().item() > 1.0

    # apply_fwd on frozen slice must be exact identity (within clip=10)!
    x_test = torch.randn((32, dim), device=dev) * 2.0
    y = rn.apply_fwd_copy(x_test)
    assert (y[:, lo:hi] - x_test[:, lo:hi]).abs().max().item() < 1e-6

    # state_dict round-trip into a plain FastRunningNorm (as evaluators do!) preserves exact identity
    rn_eval = FastRunningNorm(dim, device=dev, eps=1e-2)
    rn_eval.load_state_dict(rn.state_dict())
    y_eval = rn_eval.apply_fwd_copy(x_test)
    assert (y_eval - y).abs().max().item() < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_normuon_sym_wd_and_head_exempt():
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    in_dim = len(aobs_map[0])
    goal_dim = 8 * 68

    def _make(wd_head: bool, white_in_only: bool):
        torch.manual_seed(42)
        mod = FlashSACActor(
            num_blocks=0,
            input_dim=in_dim,
            hidden_dim=512,
            action_dim=29,
            norm_type="ln",
            emb_norm_type="rms",
            act="silu",
            goal_dim=goal_dim,
            goal_enc_dim=64,
            goal_enc_hidden=(512, 256),
            hidden_dims=(2048, 1024, 512, 256),
            action_head_beta=1.0,
            device=dev,
        )
        fa = FastActor(
            mod,
            lr_init=5e-4,
            lr_peak=5e-4,
            lr_end=5e-4,
            opt_type="normuon",
            pi_muon_in=True,
            pi_white=(0.2 if white_in_only else 0.0),
            pi_white_in_only=white_in_only,
            actor_wd=0.01,
            actor_wd_head=wd_head,
            sym_in_map=aobs_map,
            use_sym_fast_gemm=True,
            hoist_goal_bwd=True,
        )
        return mod, fa

    _, fa_nohd = _make(wd_head=False, white_in_only=False)
    _, fa_whin = _make(wd_head=False, white_in_only=True)

    # 1. Verify pi_white_in_only only whitens input matrices (emb_w + ge0_w), NOT big pyramid layers!
    assert set(fa_whin.pack._white_C.keys()) == {fa_whin._i_emb_w, fa_whin._ge_idx[0]["w"]}
    # 2. Verify head matrices are excluded from _adam_wd_indices when actor_wd_head=False
    assert fa_nohd._i_mean_w not in fa_nohd.pack._adam_wd_indices
    assert fa_nohd._i_std_w not in fa_nohd.pack._adam_wd_indices

    # 3. Verify fused _step_normuon_sym_fused runs WITH wd > 0 and matches reference _polar_ns_sym + WD!
    w_pyr0_before = fa_nohd.pack.param_views_fp32[fa_nohd._pyr_idx[0]["w"]].clone()
    # Set deterministic symmetric gradient on pyr0
    g_raw = torch.randn_like(w_pyr0_before)
    fa_nohd.pack.g_fp32.zero_()
    fa_nohd.pack.grad_views_fp32[fa_nohd._pyr_idx[0]["w"]].copy_(g_raw)
    fa_nohd.sym_proj.project_grad(fa_nohd.pack.g_fp32)
    g_sym = fa_nohd.pack.grad_views_fp32[fa_nohd._pyr_idx[0]["w"]].clone()

    fa_nohd.pack.step(do_renorm=False, do_polyak=False)
    w_pyr0_after = fa_nohd.pack.param_views_fp32[fa_nohd._pyr_idx[0]["w"]].clone()

    # Exact reference computation (first step: m_new = (1-mom)*g, nest = g + mom*(m_new - g))
    mom = fa_nohd.pack.muon_momentum
    m_new = (1.0 - mom) * g_sym
    nest = g_sym + mom * (m_new - g_sym)
    upd = _polar_ns_sym(nest.unsqueeze(0), steps=3)[0]
    rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
    rms_all = torch.sqrt(upd.square().mean() + 1e-12)
    upd = upd * (rms_all / rms_row)
    ratio = 0.2 * (max(w_pyr0_before.shape) ** 0.5)
    lr = 5e-4
    w_ref = w_pyr0_before * (1.0 - lr * 0.01) - (lr * ratio) * upd
    err = (w_pyr0_after - w_ref).abs().max().item()
    assert err < 2e-4, f"Fused sym NorMuon+WD parity failed: max_err={err:.3e}"
    # Verify fused cache was actually created & used (did NOT fall back to eager!)
    assert hasattr(fa_nohd.pack, "_muon_sym_cache") and len(fa_nohd.pack._muon_sym_cache) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pi_skip_parity_symmetry_and_exam():
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    in_dim = len(aobs_map[0])
    goal_frame_dim = 68
    goal_dim = 8 * goal_frame_dim
    goal_skip_dim = 3 * goal_frame_dim  # pi_skip = 3!

    mod = FlashSACActor(
        num_blocks=0,
        input_dim=in_dim,
        hidden_dim=512,
        action_dim=29,
        norm_type="ln",
        emb_norm_type="rms",
        act="silu",
        goal_dim=goal_dim,
        goal_enc_dim=64,
        goal_enc_hidden=(512, 256),
        goal_skip_dim=goal_skip_dim,
        hidden_dims=(1024, 512, 256),
        action_head_beta=1.0,
        device=dev,
    )
    rn = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_map, freeze_slice=(936, 936 + 224))
    rn.update(torch.randn((128, in_dim), device=dev))

    fa = FastActor(
        mod,
        opt_type="normuon",
        obs_norm=rn,
        sym_in_map=aobs_map,
        use_sym_fast_gemm=True,
        hoist_goal_bwd=True,
    )

    # 1. Checkpoint round-trip via FlashSACActor.from_checkpoint!
    sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    mod_rt = FlashSACActor.from_checkpoint(sd, cfg=mod.arch_config(), device=dev)
    assert mod_rt.goal_skip_dim == goal_skip_dim
    assert mod_rt.direct_dim == mod.prop_dim + goal_skip_dim
    assert mod_rt.input_dim == in_dim

    # 2. Forward parity: FastActor (sym_fast_gemm) vs FlashSACActor vs _ExamFastActor
    B = 64
    obs = torch.randn((B, in_dim), device=dev)
    obs_normed = rn.apply_fwd_copy(obs)
    ref_mean, _ = mod_rt.get_mean_and_std(obs_normed, training=False)

    fast_out = torch.empty((B, 29), device=dev)
    fa.eval_det_in_place(obs, fast_out, use_ema=False)
    assert (fast_out - ref_mean).abs().max().item() < 2e-2

    ex_fa = _ExamFastActor(mod_rt, W=B, use_bf16=True, device=dev)
    ex_fa.sync_weights(mod_rt, obs_norm=rn)
    ex_raw = ex_fa.forward_raw_mean(obs).float()
    ex_mean = ex_raw * mod_rt.predictor.mean_scale + mod_rt.predictor.mean_bias
    assert (ex_mean - ref_mean).abs().max().item() < 2e-2

    # 3. Exact Z_2 sagittal equivariance!
    from gsac.sym import G1_JOINT_PERM, G1_JOINT_SIGN

    perm_in = torch.as_tensor(aobs_map[0], dtype=torch.long, device=dev)
    sign_in = torch.as_tensor(aobs_map[1], dtype=torch.float32, device=dev)
    perm_a = torch.as_tensor(G1_JOINT_PERM, dtype=torch.long, device=dev)
    sign_a = torch.as_tensor(G1_JOINT_SIGN, dtype=torch.float32, device=dev)

    obs_m = obs.index_select(1, perm_in) * sign_in
    out_orig = mod_rt.get_mean_and_std(rn.apply_fwd_copy(obs), training=False)[0]
    out_mirr = mod_rt.get_mean_and_std(rn.apply_fwd_copy(obs_m), training=False)[0]
    sym_err = (out_mirr - out_orig.index_select(1, perm_a) * sign_a).abs().max().item()
    assert sym_err < 1e-5, f"Z_2 symmetry violated with pi_skip: max_err={sym_err:.3e}"

    # 4. Backward parity (d_obs_out[:prop_dim] & weight grads in sym_fast_gemm + hoist_goal_bwd!)
    mod_ref = copy.deepcopy(mod_rt).to(dev)
    obs_req = obs.clone().detach().requires_grad_(True)
    x_n = torch.clamp((obs_req - rn.mean) * rn.inv_std, -rn.clip, rn.clip)
    eps_t = torch.randn((B, 29), device=dev)
    mean_r, std_r = mod_ref.get_mean_and_std(x_n, training=True)
    act_r = mean_r + std_r * eps_t
    d_act = torch.randn_like(act_r)
    (act_r * d_act).sum().backward()

    ws_list = fa.get_deferred_workspaces(B, horizon=2, slot_base=60)
    fa.pack.zero_grad()
    act_f, _ = fa.sample_fwd(obs, eps_t, ws_list[0], deterministic=False, use_snapshot=False)
    d_obs_f = torch.zeros_like(obs)
    fa.sample_bwd(
        d_act, None, eps_t, ws_list[0],
        d_obs_out=d_obs_f, deterministic=False,
        defer_dw=True, step_idx=0, is_first_deferred=True,
    )
    fa.finalize_batched_dw(horizon=1, deterministic=False)

    prop_dim = mod.prop_dim
    d_obs_cos = torch.nn.functional.cosine_similarity(
        d_obs_f[:, :prop_dim].flatten(), obs_req.grad[:, :prop_dim].flatten(), dim=0
    ).item()
    assert d_obs_cos > 0.999, f"d_obs proprio grad mismatch with pi_skip: cos={d_obs_cos:.6f}"

    # Sym-Hadamard FastActor outputs exact Z_2-projected weight grads; project mod_ref grads identically!
    ref_flat_g = torch.zeros_like(fa.pack.g_fp32)
    for (s, e, _), p_ref in zip(fa.pack.offsets, _ordered_actor_params(mod_ref), strict=True):
        if p_ref.grad is not None:
            ref_flat_g[s:e].copy_(p_ref.grad.flatten())
    fa.sym_proj.project_grad(ref_flat_g)
    ref_g_views = [ref_flat_g[s:e].view(shp) for s, e, shp in fa.pack.offsets]
    fa.sym_proj.project_grad(fa.pack.g_fp32)

    ge_cos = torch.nn.functional.cosine_similarity(
        fa.pack.grad_views_fp32[fa._i_ge_out_w].flatten(),
        ref_g_views[fa._i_ge_out_w].flatten(),
        dim=0,
    ).item()
    emb_cos = torch.nn.functional.cosine_similarity(
        fa.pack.grad_views_fp32[fa._i_emb_w].flatten(),
        ref_g_views[fa._i_emb_w].flatten(),
        dim=0,
    ).item()
    assert ge_cos > 0.999, f"goal_enc grad mismatch with pi_skip: cos={ge_cos:.6f}"
    assert emb_cos > 0.999, f"embedder grad mismatch with pi_skip: cos={emb_cos:.6f}"


def _ordered_actor_params(actor: FlashSACActor) -> list[torch.nn.Parameter]:
    ps: list[torch.nn.Parameter] = []
    if actor.goal_enc is not None:
        ge = actor.goal_enc
        ps.append(ge.in_norm.weight)
        if getattr(ge.in_norm, "bias", None) is not None:
            ps.append(ge.in_norm.bias)
        for lin, nrm in zip(ge.layers, ge.norms, strict=True):
            ps.extend([lin.w.weight, nrm.weight, nrm.bias])
        ps.extend([ge.out_w.w.weight, ge.out_bias])
    ps.append(actor.embedder.norm.weight)
    if getattr(actor.embedder.norm, "bias", None) is not None:
        ps.append(actor.embedder.norm.bias)
    ps.append(actor.embedder.w.w.weight)
    if actor.is_pyramid:
        ps.extend([actor.emb_act_norm.weight, actor.emb_act_norm.bias])
        for pl in actor.pyramid:
            ps.extend([pl.w.w.weight, pl.norm.weight, pl.norm.bias])
    else:
        for b in actor.encoder:
            ps.extend([b.w1.w.weight, b.norm1.weight, b.norm1.bias, b.w2.w.weight, b.norm2.weight, b.norm2.bias])
    ps.extend([actor.post_norm.weight, actor.predictor.mean_w.w.weight, actor.predictor.mean_bias, actor.predictor.std_w.w.weight, actor.predictor.std_bias])
    return ps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pi_body_torch_compiled_parity():
    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    B = 512
    q_r = torch.randn((B, 29), device=dev) * 0.3
    qd_r = torch.randn((B, 29), device=dev) * 1.0
    w_r = torch.randn((B, 3), device=dev) * 0.5
    up_r = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(B, 3).contiguous()
    q_f = torch.randn((B, 29), device=dev) * 0.3
    qd_f = torch.randn((B, 29), device=dev) * 1.0
    w_f = torch.randn((B, 3), device=dev) * 0.5
    up_f = up_r.clone()

    pb_eager = G1LocalPiBodyTorch(device=dev, compile_inference=False)
    pb_comp = G1LocalPiBodyTorch(device=dev, compile_inference=True)
    with torch.inference_mode():
        y0 = pb_eager.compute(q_r, qd_r, w_r, up_r, q_f, qd_f, w_f, up_f)
        y1 = pb_comp.compute(q_r, qd_r, w_r, up_r, q_f, qd_f, w_f, up_f)
    assert (y0 - y1).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_anytime_two_phase_lr_schedule():
    from gsac.fast_kernels import compute_lr_gscale, eval_lr_schedule_scalar

    dev = torch.device("cuda:0")
    step_t = torch.zeros((1,), dtype=torch.int32, device=dev)
    gn_t = torch.zeros((1,), dtype=torch.float32, device=dev)
    mult_t = torch.ones((1,), dtype=torch.float32, device=dev)
    lr_out = torch.zeros((1,), dtype=torch.float32, device=dev)
    gs_out = torch.zeros((1,), dtype=torch.float32, device=dev)

    for s in (0, 1000, 3500, 7000, 15000, 36000):
        step_t.fill_(s)
        compute_lr_gscale(
            step_t, gn_t, mult_t, lr_out, gs_out,
            lr_init=8e-4, lr_peak=8e-4, lr_end=2e-5,
            warmup_steps=0, decay_steps=36000,
            lr_mid=1.5e-4, lr_mid_step=7000,
        )
        ref = eval_lr_schedule_scalar(
            s, lr_init=8e-4, lr_peak=8e-4, lr_end=2e-5,
            warmup_steps=0, decay_steps=36000,
            lr_mid=1.5e-4, lr_mid_step=7000,
        )
        assert abs(float(lr_out.item()) - ref) < 1e-7, f"step={s}: gpu={lr_out.item()} vs ref={ref}"
    # Verify exact elbow value at step=7000
    assert abs(eval_lr_schedule_scalar(7000, lr_init=8e-4, lr_peak=8e-4, lr_end=2e-5, decay_steps=36000, lr_mid=1.5e-4, lr_mid_step=7000) - 1.5e-4) < 1e-9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave3_two_phase_ema_legacy_and_cuda_graph():
    from gsac.fast_kernels import FlatGSACPack, eval_ema_tau_scalar

    dev = torch.device("cuda:0")

    def _measure_tau(pack: FlatGSACPack, step_before_inc: int, *, use_graph: bool = False) -> float:
        pack.w_fp32.fill_(1.0)
        pack.tgt_fp32.zero_()
        pack.g_fp32.zero_()
        pack.step_t.fill_(step_before_inc)
        if use_graph:
            # Warmup & capture a 1-step Polyak graph, then replay with a fresh step_t
            pack.step(do_renorm=False, do_polyak=True)
            pack.w_fp32.fill_(1.0)
            pack.tgt_fp32.zero_()
            pack.step_t.fill_(step_before_inc)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.graph(g, stream=s):
                pack.step(do_renorm=False, do_polyak=True)
            torch.cuda.current_stream(dev).wait_stream(s)
            pack.w_fp32.fill_(1.0)
            pack.tgt_fp32.zero_()
            pack.step_t.fill_(step_before_inc)
            g.replay()
            torch.cuda.synchronize(dev)
        else:
            pack.step(do_renorm=False, do_polyak=True)
        # Since w=1, tgt_prev=0, grad=0 -> tgt_new = tau_eff(step_before_inc + 1)!
        return float(pack.tgt_fp32[0].item())

    # 1. Legacy-default parity (tau_mid=0.0): exact match to single-phase ramp
    p_leg = [torch.nn.Parameter(torch.ones(64, device=dev))]
    t_leg = [torch.nn.Parameter(torch.zeros(64, device=dev))]
    pack_leg = FlatGSACPack(
        p_leg, target_params=t_leg, lr_init=0.0, lr_peak=0.0, lr_end=0.0,
        tau=0.005, tau_start=0.12, ema_ramp_steps=2200,
    )
    for st in (1, 500, 1100, 2200, 5000):
        got = _measure_tau(pack_leg, st - 1)
        ref = eval_ema_tau_scalar(st, tau=0.005, tau_start=0.12, ema_ramp_steps=2200)
        assert abs(got - ref) < 1e-6, f"legacy step={st}: got={got} vs ref={ref}"

    # 2. 2-Phase Anytime EMA (0.15 -> 0.012 @ 4500 -> 0.004 @ 13000) + CUDA-Graph parity!
    p_2p = [torch.nn.Parameter(torch.ones(64, device=dev))]
    t_2p = [torch.nn.Parameter(torch.zeros(64, device=dev))]
    pack_2p = FlatGSACPack(
        p_2p, target_params=t_2p, lr_init=0.0, lr_peak=0.0, lr_end=0.0,
        tau=0.004, tau_start=0.15, ema_ramp_steps=0,
        tau_mid=0.012, ema_mid_steps=4500, ema_end_steps=13000,
    )
    assert pack_2p.anneal_ema is True
    for st in (1, 1000, 2250, 4500, 8750, 13000, 25000):
        got = _measure_tau(pack_2p, st - 1, use_graph=(st in (4500, 8750)))
        ref = eval_ema_tau_scalar(
            st, tau=0.004, tau_start=0.15, ema_ramp_steps=0,
            tau_mid=0.012, ema_mid_steps=4500, ema_end_steps=13000,
        )
        assert abs(got - ref) < 1e-6, f"2-phase step={st}: got={got} vs ref={ref}"
    # Verify exact elbow & terminal values
    assert abs(eval_ema_tau_scalar(4500, tau=0.004, tau_start=0.15, tau_mid=0.012, ema_mid_steps=4500, ema_end_steps=13000) - 0.012) < 1e-6
    assert abs(eval_ema_tau_scalar(13000, tau=0.004, tau_start=0.15, tau_mid=0.012, ema_mid_steps=4500, ema_end_steps=13000) - 0.004) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave3_reset_push_soft_ramp_and_cli_defaults():
    from types import SimpleNamespace
    from gsac.sapo_train import SAPOTrainer, build_parser

    dev = torch.device("cuda:0")
    # 1. Verify legacy CLI defaults (100% backwards-compatible!)
    args = build_parser().parse_args(["--out", "/tmp/test_w3_dummy"])
    assert args.real_fall_fallback_top_k == 64
    assert args.ema_tau_mid == 0.0
    assert args.ema_mid_steps == 0
    assert args.ema_end_steps == 0
    assert args.reset_push_ramp_iters == 0
    assert args.reset_push_init_scale == 0.25

    # 2. Verify soft ramp math & CUDA-Graph live GPU scalar update (zero recapture!)
    dummy = SimpleNamespace(
        reset_push_ramp_iters=2500,
        reset_push_init_scale=0.25,
        _reset_push_scale_t=torch.tensor([0.0], dtype=torch.float32, device=dev),
    )
    out_buf = torch.empty((1,), dtype=torch.float32, device=dev)
    lim_t = torch.tensor([1.6], dtype=torch.float32, device=dev)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.graph(g, stream=s):
        torch.mul(lim_t, dummy._reset_push_scale_t, out=out_buf)
    torch.cuda.current_stream(dev).wait_stream(s)

    for it, exp in ((2000, 0.25), (3250, 0.625), (4500, 1.0), (9000, 1.0)):
        got = SAPOTrainer.update_reset_push_scale(dummy, it, 2000)
        assert abs(got - exp) < 1e-6
        g.replay()
        torch.cuda.synchronize(dev)
        assert abs(float(out_buf.item()) - 1.6 * exp) < 1e-5

    # 3. Verify legacy ramp_iters=0 snaps straight to 1.0
    dummy.reset_push_ramp_iters = 0
    assert SAPOTrainer.update_reset_push_scale(dummy, 2000, 2000) == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave3_real_fall_fallback_top_k_zero_fall_expansion():
    from types import SimpleNamespace
    from gsac.bones_curriculum import BonesFailureCurriculum

    dev = torch.device("cuda:0")
    n_clips = 2500
    n_bins = 5000
    # Lightweight fake curriculum stub exercising real `observe_exam` logic on GPU!
    bin_clip = torch.arange(n_bins, dtype=torch.int32, device=dev) // 2
    curr = object.__new__(BonesFailureCurriculum)
    curr.device = dev
    curr.n_clips = n_clips
    curr.n_bins = n_bins
    curr.exam_count = 0
    curr.real_falls_only = True
    curr.stage2_real_falls_only = True
    curr.in_stage2 = True
    curr.real_fall_top_k = 0
    curr.real_fall_fallback_top_k = 2048
    curr.real_fall_mirror_twins = False
    curr.rv_levels = 2
    curr.nonempty = torch.ones((n_bins,), dtype=torch.bool, device=dev)
    curr.bin_clip = bin_clip
    curr.bin_start = torch.arange(n_bins, dtype=torch.int32, device=dev) * 50
    curr.bin_valid_len = torch.full((n_bins,), 50, dtype=torch.int32, device=dev)
    curr.mirror_bin = torch.arange(n_bins, dtype=torch.int64, device=dev)
    curr.mirror_has = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.exam_real_fall_flag = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.exam_real_fall_severity = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.exam_worst_margin_flag = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.exam_worst_margin_severity = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.ucb_flag = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.sim_failures = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.fs_visits = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.flag_visits = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.rv_member = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.rv_level = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.rv_falls = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.rv_safe = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.clip_fail_frame = torch.full((n_clips,), -1, dtype=torch.int32, device=dev)
    curr.frontier_lo_frame = torch.zeros((n_clips,), dtype=torch.int32, device=dev)
    curr.frontier_masses = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.frontier_cdf = torch.zeros((n_bins,), dtype=torch.float64, device=dev)
    curr.frontier_active = torch.zeros((1,), dtype=torch.bool, device=dev)
    curr.frontier_win_frames = 50
    curr.n_frontier_clips = 0
    curr.lib = SimpleNamespace(
        starts_i32=torch.arange(n_clips, dtype=torch.int32, device=dev) * 100,
        clip_end_i32=(torch.arange(n_clips, dtype=torch.int32, device=dev) + 1) * 100,
        frame_to_bin=lambda f: (f // 50).long().clamp(0, n_bins - 1),
    )

    bin_peak = torch.full((n_bins,), 0.2, device=dev)
    clip_risk = torch.linspace(0.05, 0.90, n_clips, device=dev)  # 0 real falls!
    clip_body_peak = torch.linspace(0.01, 0.15, n_clips, device=dev)
    peak_frame = curr.lib.starts_i32 + 10
    st = curr.observe_exam(bin_peak, clip_risk, clip_body_peak, peak_frame)
    assert st["n_real_falls"] == 0
    assert st["real_falls_only_active"] is True
    # Zero falls -> must activate ALL 2048 fallback bins (not capped at 64!)
    assert st["n_cand_bins"] == 2048

    # Now introduce 3 real falls -> must snap IMMEDIATELY to ONLY those 3 real-fall bins!
    clip_risk_fall = clip_risk.clone()
    clip_risk_fall[:3] = 1.0
    st2 = curr.observe_exam(bin_peak, clip_risk_fall, clip_body_peak, peak_frame)
    assert st2["n_real_falls"] == 3
    assert st2["n_cand_bins"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda3_hlg_sym_hadamard_critic_parity():
    """KDA-v3 OPT-2: Exact Sym-Hadamard + Fused Even-Head parity for HL-Gauss 32-atom FastDoubleCritic."""
    from gsac.fast_nets import FastDoubleCritic
    from gsac.networks import FlashSACDoubleCritic
    from gsac.sym import build_cobs_map

    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)
    cobs_dim = len(cobs_map[0])

    c_ref = FlashSACDoubleCritic(
        num_qs=2, num_blocks=2, input_dim=cobs_dim, hidden_dim=384,
        num_bins=32, min_v=-5.0, max_v=5.0, norm_type="ln", emb_norm_type="rms",
        act="silu", critic_type="c51", zero_init_head=False, device=dev,
    )
    t_ref = copy.deepcopy(c_ref)
    c_sym, t_sym = copy.deepcopy(c_ref), copy.deepcopy(t_ref)
    rn = FastRunningNorm(cobs_dim, device=dev, eps=1e-2, sym_map=cobs_map)
    rn.update(torch.randn((256, cobs_dim), device=dev))

    fc_ref = FastDoubleCritic(
        c_ref, t_ref, cobs_dim=cobs_dim, action_dim=0, critic_dist="hlg",
        obs_norm=rn, sym_cobs_map=cobs_map, use_sym_fast_gemm=False, opt_type="normuon",
    )
    fc_sym = FastDoubleCritic(
        c_sym, t_sym, cobs_dim=cobs_dim, action_dim=0, critic_dist="hlg",
        obs_norm=rn, sym_cobs_map=cobs_map, use_sym_fast_gemm=True, opt_type="normuon",
    )
    assert (not fc_ref.use_sym_fast_gemm) and fc_sym.use_sym_fast_gemm
    fc_sym.pack.w_fp32.copy_(fc_ref.pack.w_fp32)
    fc_sym.pack.tgt_fp32.copy_(fc_ref.pack.tgt_fp32)
    fc_sym.pack.sync_bf16_shadows()
    fc_sym.snapshot_target_for_sobolev()
    fc_ref.snapshot_target_for_sobolev()

    cobs = torch.randn((512, cobs_dim), dtype=torch.bfloat16, device=dev)
    ws_r = fc_ref.get_workspace(512, slot=0)
    ws_s = fc_sym.get_workspace(512, slot=0)

    # 1. Forward logits & values parity
    lg_r = fc_ref.forward_logits(cobs, None, ws_r, use_target=False)
    lg_s = fc_sym.forward_logits(cobs, None, ws_s, use_target=False)
    assert torch.nn.functional.cosine_similarity(lg_r.float().flatten(), lg_s.float().flatten(), dim=0).item() > 0.9999
    v_r = fc_ref.forward_values(cobs, None, ws_r, use_target=True, use_snapshot=True)
    v_s = fc_sym.forward_values(cobs, None, ws_s, use_target=True, use_snapshot=True)
    assert (v_r - v_s).abs().mean().item() < 5e-3

    # 2. Terminal value_and_grad_input (v_H) parity
    sc = torch.rand((2, 512), device=dev)
    vh_r, dx_r, _ = fc_ref.value_and_grad_input(cobs, None, ws_r, use_target=True, use_snapshot=True, scale=sc)
    vh_s, dx_s, _ = fc_sym.value_and_grad_input(cobs, None, ws_s, use_target=True, use_snapshot=True, scale=sc)
    assert (vh_r - vh_s).abs().mean().item() < 5e-3
    assert torch.nn.functional.cosine_similarity(dx_r.flatten(), dx_s.flatten(), dim=0).item() > 0.9998

    # 3. HL-Gauss target_val_fwd_bwd loss & ALL parameter gradient parity
    targ = torch.randn((512,), device=dev) * 2.0
    valid = (torch.rand((512,), device=dev) > 0.1).float()
    lr_out, qr_out = torch.zeros((1,), device=dev), torch.zeros((1,), device=dev)
    ls_out, qs_out = torch.zeros((1,), device=dev), torch.zeros((1,), device=dev)
    fc_ref.pack.zero_grad()
    fc_sym.pack.zero_grad()
    fc_ref.target_val_fwd_bwd(cobs, None, targ, lr_out, qr_out, ws_r, valid_mask=valid)
    fc_sym.target_val_fwd_bwd(cobs, None, targ, ls_out, qs_out, ws_s, valid_mask=valid)
    fc_ref.sym_proj.project_grad(fc_ref.pack.g_fp32)
    fc_sym.sym_proj.project_grad(fc_sym.pack.g_fp32)
    assert (lr_out - ls_out).abs().item() < 2e-4
    assert (fc_ref.pack.g_fp32 - fc_sym.pack.g_fp32).abs().max().item() < 3e-4
    assert torch.nn.functional.cosine_similarity(fc_ref.pack.g_fp32, fc_sym.pack.g_fp32, dim=0).item() > 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda3_fused_eigenblock_whitened_normuon_and_graph_refresh_parity():
    """KDA-v3 OPT-1 + OPT-3: Exact Z_2 eigenblock Whitened NorMuon (sym-swap & SymEigenBasis) + CUDA-Graph refresh."""
    import math
    from gsac.fast_kernels import _polar_ns_batched

    dev = torch.device("cuda:0")
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    in_dim = len(aobs_map[0])
    goal_dim = 8 * 68
    goal_skip_dim = 3 * 68

    for pi_white in (0.0, 0.2):
        torch.manual_seed(42)
        mod = FlashSACActor(
            num_blocks=0, input_dim=in_dim, hidden_dim=512, action_dim=29,
            norm_type="ln", emb_norm_type="rms", act="silu",
            goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
            goal_skip_dim=goal_skip_dim, hidden_dims=(2048, 1024, 512, 256),
            action_head_beta=1.0, device=dev,
        )
        rn = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_map)
        rn.update(torch.randn((256, in_dim), device=dev))
        fa = FastActor(
            mod, lr_init=1e-3, lr_peak=1e-3, lr_end=1e-3, opt_type="normuon",
            muon_steps=3, obs_norm=rn, sym_in_map=aobs_map,
            use_sym_fast_gemm=True, hoist_goal_bwd=True,
            pi_muon_in=True, pi_white=pi_white, pi_white_every=1,
            actor_wd=0.005, actor_wd_head=False,
        )
        assert not fa.pack._has_nonsym_muon
        assert not fa.pack._has_primal_white

        # Exercise eager (it=1) + multi-stream CUDA-Graph capture+replay (it=2) + replay (it=3,4)
        B, H = 64, 4
        ws_list = fa.get_deferred_workspaces(B, H, slot_base=60)
        if pi_white > 0.0:
            for it in range(1, 5):
                obs = torch.randn((H, B, in_dim), dtype=torch.bfloat16, device=dev)
                eps = torch.randn((H, B, 29), device=dev)
                for k in range(H):
                    fa.sample_fwd(obs[k], eps[k], ws_list[k], deterministic=False)
                fa.refresh_whitening(it, horizon=H, stride=1)
            assert len(fa._white_graphs) == 1

        C_full = {}
        if pi_white > 0.0:
            for idx_p, c_pm in fa.pack._white_C_pm.items():
                u, v = c_pm[0], c_pm[1]
                a, b = 0.5 * (u + v), 0.5 * (u - v)
                C_full[idx_p] = torch.cat((torch.cat((a, b), dim=1), torch.cat((b, a), dim=1)), dim=0)
            for idx_p, c_gen in fa.pack._white_C_gen.items():
                basis = fa.pack._muon_gen_bases[idx_p]
                u_p, u_m = FastActor._build_basis_u_mats(basis)
                wp = c_gen[0, : basis.d_plus, : basis.d_plus]
                wm = c_gen[1, : basis.d_minus, : basis.d_minus]
                C_full[idx_p] = (u_p.t() @ (wp @ u_p)) + (u_m.t() @ (wm @ u_m))

        w_ref = [v.clone() for v in fa.pack.param_views_fp32]
        m_ref = [v.clone() for v in fa.pack.mom_views_fp32]
        mom = fa.pack.muon_momentum
        lr = 1e-3
        wd = 0.005
        muon_all = [idx for _, il in fa.pack._muon_groups for idx in il]
        fa.pack.max_norm = 0.0

        for _ in range(2):
            g_raw = torch.randn_like(fa.pack.g_fp32) * 0.1
            fa.pack.g_fp32.copy_(g_raw)
            fa.sym_proj.project_grad(fa.pack.g_fp32)
            g_proj = [v.clone() for v in fa.pack.grad_views_fp32]
            w_got_prev = [v.clone() for v in fa.pack.param_views_fp32]

            fa.pack.g_fp32.copy_(g_raw)
            fa.pack.step(do_renorm=False, do_polyak=False)

            for idx_p in muon_all:
                g = g_proj[idx_p]
                m_new = mom * m_ref[idx_p] + (1.0 - mom) * g
                nest = g + mom * (m_new - g)
                m_ref[idx_p].copy_(m_new)
                if idx_p in C_full:
                    c16 = C_full[idx_p].to(torch.bfloat16)
                    nest = torch.mm(nest.to(torch.bfloat16), c16.t()).float()
                u_k = _polar_ns_batched(nest.unsqueeze(0), steps=3)[0].float()
                if idx_p in C_full:
                    c16 = C_full[idx_p].to(torch.bfloat16)
                    b_k = torch.mm(u_k.to(torch.bfloat16), c16).float()
                    u_n = torch.sqrt(u_k.square().sum() + 1e-30)
                    b_n = torch.sqrt(b_k.square().sum() + 1e-30)
                    upd = b_k * (u_n / b_n)
                else:
                    upd = u_k
                rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
                rms_all = torch.sqrt(upd.square().mean() + 1e-12)
                upd = upd * (rms_all / rms_row)
                ratio = 0.2 * math.sqrt(float(max(g.shape)))
                w_prev = w_ref[idx_p].clone()
                w_ref[idx_p] = w_prev * (1.0 - lr * wd) - (lr * ratio) * upd

                dw_got = fa.pack.param_views_fp32[idx_p] - w_got_prev[idx_p]
                dw_exp = w_ref[idx_p] - w_prev
                assert (dw_got - dw_exp).abs().max().item() < 1e-4
                assert torch.nn.functional.cosine_similarity(dw_got.flatten(), dw_exp.flatten(), dim=0).item() > 0.999

            w_proj = fa.pack.w_fp32.clone()
            fa.sym_proj.project_grad(w_proj)
            assert (fa.pack.w_fp32 - w_proj).abs().max().item() < 1e-6

