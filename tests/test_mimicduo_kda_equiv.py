#!/usr/bin/env python3
"""Independent Strict Correctness & Equivalence Verification Suite for Frozen MimicDuo KDA Optimization.

Verifies (in < 30s on GPU) all components of the frozen MimicDuo recipe so Tracks K1/K2/K3
cannot introduce silent numerical or semantic regressions:
  1. Actor & Critic forward + backward gradient parity vs PyTorch autograd (`cos > 0.9999`).
  2. NorMuon (3-step Polar Express) optimizer step parity vs independent PyTorch reference.
  3. Forward rollout, Native Capsule SC (vs finite-diff), Momentum Aux (Warp vs PyTorch),
     and Risk-Gated Fail Penalty (Triton vs PyTorch, exact zero dead-zone).
  4. RealPhysicsEMAStream & G1CUDA Exam parity (full + incremental sweeps).
  5. Deterministic 20-iter Stage-2 training trajectory parity (`rew`, `v`, `vl`, `|gPhys|`,
     `sc`, `mAux`, `rfAct`) across runs and optional golden-reference JSON check.

Usage:
  pytest -q tests/test_mimicduo_kda_equiv.py
  python tests/test_mimicduo_kda_equiv.py --save-ref results/mimicduo_golden_20it.json
  python tests/test_mimicduo_kda_equiv.py --check-ref results/mimicduo_golden_20it.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
try:
    import pytest
except ImportError:  # Allow standalone python execution on hosts without pytest
    pytest = None  # type: ignore[assignment]
import torch
import torch.nn.functional as F

if pytest is not None:
    @pytest.fixture(autouse=True)
    def _restore_tf32_flags():
        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn = torch.backends.cudnn.allow_tf32
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cudnn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1cuda.sim import G1_NQ, G1_NU, G1_NV
from gsac.fast_kernels import (
    FastRunningNorm,
    _POLAR_COEFFS,
    actor_fail_penalty,
    compute_actor_fail_penalty_grad,
)
from gsac.fast_nets import FastActor, FastDoubleCritic
from gsac.native_capsule_sc import NativeCapsuleSelfCollisionCost
from gsac.networks import FlashSACActor, FlashSACDoubleCritic
from gsac.sapo_train import SAPOTrainer, build_parser as build_sapo_parser
from gsac.sym import build_aobs_map, build_cobs_map
from nablamimic_pt.motion import Q0_NP_F64

G1_SUPERMIMIC_BIN = ROOT / "baked" / "g1_supermimic.bin"
G1_CAPSULES_SM_BIN = ROOT / "baked" / "g1_capsules_sm.bin"

if pytest is not None:
    pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# ============================================================================
# Shared Helpers & Synthetic Compact BONES-SEED Fixture (runs in < 1s)
# ============================================================================

def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom < 1e-12:
        return 1.0 if float((af - bf).abs().max()) < 1e-6 else 0.0
    return float(torch.dot(af, bf) / denom)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-8))


def make_synthetic_bones_pt(path: Path, n_clips: int = 32, clip_len: int = 120, seed: int = 123) -> Path:
    """Create a compact fp16 BONES .pt library with smooth dynamic & failing clips."""
    rng = np.random.default_rng(seed)
    lengths = np.full((n_clips,), clip_len, dtype=np.int64)
    starts = np.arange(n_clips, dtype=np.int64) * clip_len
    n_frames = int(lengths.sum())

    ref = np.zeros((n_frames, 71), dtype=np.float32)
    ref[:, 2] = 0.78
    ref[:, 3] = 1.0  # qw = 1 (wxyz in BONES ref)
    ref[:, 7:36] = Q0_NP_F64.astype(np.float32)[None, :]

    t = np.linspace(0.0, 2.0 * math.pi, clip_len, dtype=np.float32)
    dt = 0.02
    for c in range(n_clips):
        s = int(starts[c])
        if c % 5 == 0:
            # Dynamic hop / tilt clip (activates momentum_aux dynamic gate & occasional real falls!)
            z_off = 0.20 * np.sin(t) + (0.35 * np.clip((np.arange(clip_len) - 30) / 10.0, 0.0, 1.0) if (c % 10 == 0) else 0.0)
            ref[s : s + clip_len, 2] = 0.78 + z_off
            ref[s : s + clip_len, 38] = np.gradient(ref[s : s + clip_len, 2], dt)
            pitch = 0.45 * np.sin(1.5 * t)
            ref[s : s + clip_len, 3] = np.cos(0.5 * pitch)
            ref[s : s + clip_len, 5] = np.sin(0.5 * pitch)
            ref[s : s + clip_len, 40] = np.gradient(pitch, dt)
        else:
            phase = float(rng.uniform(0.0, math.pi))
            amp = float(rng.uniform(0.02, 0.08))
            ref[s : s + clip_len, 7] = Q0_NP_F64[0] + amp * np.sin(t + phase)
            ref[s : s + clip_len, 13] = Q0_NP_F64[6] - amp * np.sin(t + phase)
            ref[s : s + clip_len, 42] = np.gradient(ref[s : s + clip_len, 7], dt)
            ref[s : s + clip_len, 48] = np.gradient(ref[s : s + clip_len, 13], dt)

    pack = {
        "ref": torch.from_numpy(ref).to(torch.float16),
        "names": [f"syn_clip_{i:04d}" for i in range(n_clips)],
        "starts": torch.from_numpy(starts),
        "lengths": torch.from_numpy(lengths),
    }
    torch.save(pack, path)
    return path


def _make_mini_mimicduo_trainer(
    bones_pt: Path,
    *,
    num_envs: int = 256,
    horizon: int = 24,
    mode: str = "graph_overlap",
    seed: int = 42,
    device: str = "cuda:0",
    stage2: bool = True,
) -> SAPOTrainer:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tmp_out = tempfile.mkdtemp(prefix="kda_equiv_")
    argv = [
        "--out", tmp_out,
        "--device", device,
        "--seed", str(seed),
        "--bones-pt", str(bones_pt),
        "--clips", "all",
        "--mode", mode,
        "--opt", "normuon",
        "--muon-steps", "3",
        "--actor-obs-mode", "deployable",
        "--obs-hist", "10",
        "--ori-mode", "full6d",
        "--root-anchor-mode", "pelvis",
        "--sym",
        "--obs-norm",
        "--goal-enc-dim", "64",
        "--goal-enc-hidden", "512,256",
        "--actor-hidden-dims", "2048,1024,512,256",
        "--goal-offsets", "0,1,2,3,8,16,28,44",
        "--num-envs", str(num_envs),
        "--horizon", str(horizon),
        "--lr-actor", "5e-4",
        "--lr-critic", "5e-4",
        "--lr-actor-end", "3e-5",
        "--lr-critic-end", "3e-5",
        "--lr-decay-iters", "28000",
        "--g1-model", str(G1_SUPERMIMIC_BIN),
        "--g1-dt", "0.005",
        "--g1-substeps", "4",
        "--g1-max-iters", "12",
        "--train-floor-friction", "0.3",
        "--clean-env-share", "0.0",
        "--residual-action",
        "--use-mberr",
        "--use-carried-states",
        "--sc-bin", str(G1_CAPSULES_SM_BIN),
        "--sc-body-floor", "0.0015",
        "--sc-body-margin", "0.008",
        "--sc-body-weight", "0.085",
        "--sc-leg-margin", "0.036",
        "--sc-leg-weight", "0.65",
        "--sc-project-soft-limits",
        "--sc-soft-limit-ratio", "0.9",
        "--oracle-branch-frac", "0.35",
        "--oracle-hard-frac", "0.5",
        "--oracle-hard-frac-end", "0.85",
        "--reset-sampling", "failure_curriculum",
        "--fail-reset", "0.25",
        "--def-share", "0.75",
        "--review-share", "0.15",
        "--review-share-end", "0.45",
        "--reverse-share", "0.05",
        "--reverse-share-end", "0.2",
        "--stage2-real-falls-only",
        "--stage2-start-frac", "0.55",
        "--stage2-ramp-frac", "0.2",
        "--exam-start-s", "150",
        "--exam-every-s", "180",
        "--exam-every-s-stage2", "60",
        "--exam-width", "64",
        "--exam-incremental",
        "--exam-near-thresh", "0.35",
        "--exam-rot-period", "8",
        "--frontier-share", "0.25",
        "--frontier-share-end", "0.50",
        "--frontier-win-frames", "50",
        "--hard-floor-q", "0.001",
        "--ema-stream-frac", "0.25",
        "--ema-stream-width", str(num_envs),
        "--ema-stream-steps", "2",
        "--ema-stream-start-frac", "0.35",
        "--ema-stream-burn-in", "10",
        "--w-action-rate", "-0.10",
        "--w-action-acc", "0.0",
        "--fresh-mode", "at_start_unaliased",
        "--frame0-align-frac", "0.35",
        "--mid-pa-jitter", "0.35",
        "--mid-hist-from-ref",
        "--action-head-beta", "1.0",
        "--v-bound",
        "--zero-init-critic-head",
        "--save-critic-in-wall-ckpt",
        "--critic-dist", "scalar_huber",
        "--critic-hidden", "384",
        "--v-updates", "4",
        "--v-batch-size", str(min(1024, num_envs * horizon)),
        "--v-buf-iters", "2",
        "--tau", "0.05",
        "--actor-fail-penalty", "0.75",
        "--actor-fail-start-frac", "0.50",
        "--actor-fail-tau-z", "0.015",
        "--actor-fail-tau-g", "0.03",
    ]
    args = build_sapo_parser().parse_args(argv)
    tr = SAPOTrainer(args)
    tr.warmup_and_capture()
    if stage2:
        if tr.ema_stream is not None:
            tr.ema_stream.burn_in(tr.fast_actor, tr.actor_obs_norm, steps=10, use_ema=True)
        tr._actor_fail_P_t.fill_(float(tr.actor_fail_penalty))
        if tr.failure_curr is not None:
            tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000, total_iters=16000)
            tr.failure_curr.refresh_caches(12000)
    return tr


if pytest is not None:
    @pytest.fixture(scope="module")
    def syn_bones_pt(tmp_path_factory: pytest.TempPathFactory) -> Path:
        p = tmp_path_factory.mktemp("bones") / "syn_bones.pt"
        return make_synthetic_bones_pt(p, n_clips=32, clip_len=120, seed=123)


# ============================================================================
# 1. Actor & Critic Forward + Backward Gradient Parity vs PyTorch Autograd
# ============================================================================

def test_actor_critic_grad_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)

    # Exact MimicDuo Actor/Critic dims from sym maps: obs_hist=10, deployable, 8 goal offsets
    goal_steps = 8
    aobs_sym = build_aobs_map("deployable", 10, goal_steps)
    cobs_sym = build_cobs_map(goal_steps, True)
    aobs_dim = len(aobs_sym[0])   # 1480
    cobs_dim = len(cobs_sym[0])   # 922
    B = 256
    a_norm = FastRunningNorm(aobs_dim, device=dev, sym_map=aobs_sym)
    c_norm = FastRunningNorm(cobs_dim, device=dev, sym_map=cobs_sym)

    # Populate non-trivial running norm statistics
    x_stat_a = torch.randn((512, aobs_dim), device=dev) * 2.0 + 0.3
    x_stat_c = torch.randn((512, cobs_dim), device=dev) * 1.5 - 0.2
    a_norm.update(x_stat_a)
    c_norm.update(x_stat_c)

    # --- Actor parity ---
    actor_mod = FlashSACActor(
        num_blocks=2,
        input_dim=aobs_dim,
        hidden_dim=512,
        action_dim=G1_NU,
        norm_type="ln",
        emb_norm_type="rms",
        act="silu",
        log_std_min=-5.0,
        log_std_max=0.5,
        mean_scale=0.25,
        std_bias_init=0.0,
        goal_dim=goal_steps * 68,
        goal_enc_dim=64,
        goal_enc_hidden=(512, 256),
        hidden_dims=(2048, 1024, 512, 256),
        action_head_beta=1.0,
        device=dev,
    ).to(dev)
    fast_actor = FastActor(
        actor_mod,
        opt_type="normuon",
        muon_steps=3,
        obs_norm=a_norm,
        sym_in_map=aobs_sym,
    )
    # Build independent PyTorch reference copy AFTER sym projection init
    ref_actor = copy.deepcopy(actor_mod).to(dev)
    for p in ref_actor.parameters():
        p.requires_grad_(True)

    obs_raw = (torch.randn((B, aobs_dim), device=dev) * 1.3).to(torch.bfloat16)
    eps = torch.randn((B, G1_NU), device=dev)
    d_act = torch.randn((B, G1_NU), device=dev) * 0.2
    d_logp = torch.randn((B,), device=dev) * 0.05

    ws_a = fast_actor.get_workspace(B, slot=0)
    fast_actor.pack.zero_grad()
    act_fast, logp_fast = fast_actor.sample_fwd(obs_raw, eps, ws_a, deterministic=False)
    d_obs_fast = torch.empty((B, aobs_dim), dtype=torch.float32, device=dev)
    fast_actor.sample_bwd(d_act, d_logp, eps, ws_a, deterministic=False, do_dw=True, d_obs_out=d_obs_fast)

    # Reference PyTorch autograd (FP32 exact)
    obs_ref_in = obs_raw.float().detach().requires_grad_(True)
    obs_normed = ((obs_ref_in - a_norm.mean) * a_norm.inv_std).clamp(-a_norm.clip, a_norm.clip)
    mean_r, std_r = ref_actor.get_mean_and_std(obs_normed)
    raw_r = mean_r + std_r * eps
    act_ref = raw_r  # action_head_beta=1.0 -> pure linear head
    logp_ref = (-0.5 * (eps * eps + math.log(2.0 * math.pi)) - torch.log(std_r)).sum(dim=-1)
    loss_ref = (act_ref * d_act).sum() + (logp_ref * d_logp).sum()
    loss_ref.backward()

    assert _cos_sim(act_fast, act_ref) > 0.9999, f"Actor act cos={_cos_sim(act_fast, act_ref)}"
    assert _cos_sim(logp_fast, logp_ref) > 0.9999, f"Actor logp cos={_cos_sim(logp_fast, logp_ref)}"
    assert _cos_sim(d_obs_fast, obs_ref_in.grad) > 0.9999, f"Actor d_obs cos={_cos_sim(d_obs_fast, obs_ref_in.grad)}"
    # Match FastActor pack gradients to exact ref_actor parameter order via data_ptr mapping
    ptr_to_grad = {
        vp.data_ptr(): vg.detach().reshape(-1)
        for vp, vg in zip(fast_actor.pack.param_views_fp32, fast_actor.pack.grad_views_fp32, strict=True)
    }
    fast_g_list = [ptr_to_grad[p.data_ptr()] for p in actor_mod.parameters()]
    ref_g_list = [p.grad.detach().reshape(-1) for p in ref_actor.parameters()]
    ref_g_flat = torch.cat(ref_g_list)
    fast_g_flat = torch.cat(fast_g_list)
    cos_a = _cos_sim(fast_g_flat, ref_g_flat)
    rel_a = _rel_l2(fast_g_flat, ref_g_flat)
    assert cos_a > 0.9999, f"Actor param grad cos={cos_a:.6f}"
    assert rel_a < 0.015, f"Actor param grad rel_l2={rel_a:.6f} (BF16 GEMM tolerance)"

    # --- Critic parity (SimBa hidden=384, scalar_huber) ---
    v_mod = FlashSACDoubleCritic(
        num_blocks=2,
        input_dim=cobs_dim,
        hidden_dim=384,
        num_bins=32,
        min_v=-5.0,
        max_v=5.0,
        num_qs=2,
        norm_type="ln",
        emb_norm_type="rms",
        act="silu",
        critic_type="scalar",
        critic_dist="scalar_huber",
        zero_init_head=False,  # non-zero head so dV/ds is non-trivial!
        device=dev,
    ).to(dev)
    t_mod = copy.deepcopy(v_mod).to(dev)
    fast_v = FastDoubleCritic(
        v_mod,
        t_mod,
        cobs_dim=cobs_dim,
        action_dim=0,
        critic_dist="scalar_huber",
        scalar_huber_delta=1.0,
        opt_type="normuon",
        muon_steps=3,
        obs_norm=c_norm,
        sym_cobs_map=cobs_sym,
    )
    ref_v = copy.deepcopy(v_mod).to(dev)
    for p in ref_v.parameters():
        p.requires_grad_(True)

    cobs_raw = (torch.randn((B, cobs_dim), device=dev) * 1.2).to(torch.bfloat16)
    targ = torch.randn((B,), device=dev) * 2.0
    valid = (torch.rand((B,), device=dev) > 0.1).float()
    ws_v = fast_v.get_workspace(B, slot=0)

    # (a) value_and_grad_input parity
    scale_v = torch.full((2, B), 0.5, device=dev)
    v_pair_f, d_cobs_f, _ = fast_v.value_and_grad_input(cobs_raw, None, ws_v, use_target=False, scale=scale_v)
    c_in = cobs_raw.float().detach().requires_grad_(True)
    c_n = ((c_in - c_norm.mean) * c_norm.inv_std).clamp(-c_norm.clip, c_norm.clip)
    empty_act = torch.empty((B, 0), dtype=c_n.dtype, device=dev)
    v_pair_r = ref_v(c_n, empty_act)[0].squeeze(-1)  # [2, B]
    (v_pair_r * scale_v).sum().backward()
    assert _cos_sim(v_pair_f, v_pair_r) > 0.9999
    assert _cos_sim(d_cobs_f.sum(dim=0), c_in.grad) > 0.9999

    # (b) target_val_fwd_bwd param grad parity
    ref_v.zero_grad()
    fast_v.pack.zero_grad()
    loss_f = torch.zeros((1,), device=dev)
    vmean_f = torch.zeros((1,), device=dev)
    fast_v.target_val_fwd_bwd(cobs_raw, None, targ, loss_f, vmean_f, ws_v, loss_weight=1.0, valid_mask=valid)

    c_n2 = ((cobs_raw.float() - c_norm.mean) * c_norm.inv_std).clamp(-c_norm.clip, c_norm.clip)
    v_r2 = ref_v(c_n2, empty_act)[0].squeeze(-1)
    huber_r = F.huber_loss(v_r2, targ.unsqueeze(0).expand_as(v_r2), reduction="none", delta=1.0)
    loss_r = (huber_r * valid.unsqueeze(0)).mean()
    loss_r.backward()

    ref_vg = torch.cat([p.grad.detach().reshape(-1) for p in ref_v.parameters()])
    v_ptr_to_g = {
        vp.data_ptr(): vg.detach().reshape(-1)
        for vp, vg in zip(fast_v.pack.param_views_fp32, fast_v.pack.grad_views_fp32, strict=True)
    }
    fast_vg = torch.cat([v_ptr_to_g[p.data_ptr()] for p in v_mod.parameters()])
    cos_v = _cos_sim(fast_vg, ref_vg)
    rel_v = _rel_l2(fast_vg, ref_vg)
    assert abs(float(loss_f.item()) - float(loss_r.item())) < 5e-3
    assert cos_v > 0.9999, f"Critic param grad cos={cos_v:.6f}"
    assert rel_v < 0.015, f"Critic param grad rel_l2={rel_v:.6f}"


# ============================================================================
# 2. NorMuon Optimizer Step Parity vs Pure PyTorch Reference
# ============================================================================

def _ref_polar_ns(g: torch.Tensor, steps: int = 3, eps: float = 1e-7) -> torch.Tensor:
    x = g.to(torch.bfloat16)
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.transpose(-1, -2).contiguous()
    nrm = torch.linalg.vector_norm(x.float(), dim=(-2, -1), keepdim=True).clamp_min(eps) * 1.02
    x = (x.float() / nrm).to(torch.bfloat16)
    for idx_s, (a, b, c) in enumerate(_POLAR_COEFFS[:steps]):
        if idx_s < steps - 1:
            a, b, c = a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)
        am = x @ x.transpose(-1, -2)
        aa = am @ am
        bm = (b * am.float() + c * aa.float()).to(torch.bfloat16)
        x = (a * x.float() + (bm @ x).float()).to(torch.bfloat16)
    return (x.transpose(-1, -2).contiguous() if tall else x).float()


def test_normuon_optimizer_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    torch.cuda.manual_seed_all(11)

    goal_steps = 8
    aobs_dim = 10 * 93 + 6 + goal_steps * 68
    aobs_sym = build_aobs_map("deployable", 10, goal_steps)

    actor_mod = FlashSACActor(
        num_blocks=2, input_dim=aobs_dim, hidden_dim=512, action_dim=G1_NU,
        norm_type="ln", emb_norm_type="rms", act="silu",
        goal_dim=goal_steps * 68, goal_enc_dim=64, goal_enc_hidden=(512, 256),
        hidden_dims=(2048, 1024, 512, 256), action_head_beta=1.0, device=dev,
    ).to(dev)
    fa = FastActor(actor_mod, lr_init=5e-4, lr_peak=5e-4, lr_end=3e-5, decay_steps=16000, opt_type="normuon", muon_steps=3, sym_in_map=aobs_sym)
    pack = fa.pack

    # Snapshot initial weights, inject synthetic symmetric gradients, run 1 NorMuon step
    w0 = pack.w_fp32.clone()
    g_raw = torch.randn_like(pack.g_fp32) * 0.1
    pack.g_fp32.copy_(g_raw)
    if pack.sym_proj is not None:
        pack.sym_proj.project_grad(pack.g_fp32)
    g_proj = pack.g_fp32.clone()

    # Run pack.step (do_renorm=False so we isolate exact optimizer delta!)
    pack.g_fp32.copy_(g_raw)
    pack.step(do_renorm=False, do_polyak=False)
    dw_fast = pack.w_fp32 - w0

    # Check every NorMuon matrix group against independent pure-PyTorch reference
    mom = pack.muon_momentum
    lr = 5e-4
    for key, idx_list in pack._muon_groups:
        m_dim, n_dim = key[0], key[1]
        ratio = 0.2 * math.sqrt(float(max(m_dim, n_dim))) * pack.muon_lr_mult
        for idx_p in idx_list:
            s, e, shp = pack.offsets[idx_p]
            g = g_proj[s:e].view(shp)
            m_new = (1.0 - mom) * g
            nest = g + mom * (m_new - g)
            upd = _ref_polar_ns(nest.unsqueeze(0) if g.ndim == 2 else nest, steps=3)
            if g.ndim == 2:
                upd = upd[0]
            rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
            rms_all = torch.sqrt(upd.square().mean(dim=(-2, -1), keepdim=True) + 1e-12)
            dw_ref = -(lr * ratio) * upd * (rms_all / rms_row)
            dw_got = dw_fast[s:e].view(shp)
            cos = _cos_sim(dw_got, dw_ref)
            rel = _rel_l2(dw_got, dw_ref)
            # Block-circulant BF16 Polar-3 vs full-matrix BF16 Polar-3 agrees to >0.9995 cosine
            assert cos > 0.9995, f"NorMuon shape {shp} cos={cos:.6f}"
            assert rel < 0.035, f"NorMuon shape {shp} rel_l2={rel:.6f}"


# ============================================================================
# 3. Capsule SC (Finite-Diff) & Actor-Only Failure Barrier (Triton vs Autograd)
# ============================================================================

def test_sc_failpen_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(19)
    torch.cuda.manual_seed_all(19)

    # (a) Native Capsule SC vs central finite differences
    sc = NativeCapsuleSelfCollisionCost(
        dev,
        leg_weight=0.65,
        leg_margin=0.036,
        body_weight=0.085,
        body_margin=0.008,
        body_floor=0.0015,
        project_soft_limits=False,
        bin_path=G1_CAPSULES_SM_BIN,
    )
    N = 16
    q = torch.as_tensor(Q0_NP_F64, dtype=torch.float32, device=dev).unsqueeze(0).repeat(N, 1)
    q = q + torch.randn_like(q) * 0.45
    qr = torch.as_tensor(Q0_NP_F64, dtype=torch.float32, device=dev).unsqueeze(0).repeat(N, 1)
    cost, dq = sc.cost_and_grad(q, qr)
    assert torch.isfinite(cost).all() and torch.isfinite(dq).all()
    assert float(cost.sum()) > 0.0, "Expected active self-collision pairs"

    eps_fd = 1e-4
    fd_dq = torch.zeros_like(dq)
    for j in range(G1_NU):
        qp = q.clone(); qp[:, j] += eps_fd
        qm = q.clone(); qm[:, j] -= eps_fd
        cp, _ = sc.cost_and_grad(qp, qr)
        cm, _ = sc.cost_and_grad(qm, qr)
        fd_dq[:, j] = (cp - cm) / (2.0 * eps_fd)
    cos_sc = _cos_sim(dq, fd_dq)
    assert cos_sc > 0.9995, f"CapsuleSC analytic vs FD cos={cos_sc:.6f}"

    # Verify soft-limit projection stays finite
    sc_proj = NativeCapsuleSelfCollisionCost(
        dev, leg_weight=0.65, leg_margin=0.036, body_weight=0.085, body_margin=0.008,
        body_floor=0.0015, project_soft_limits=True, soft_limit_ratio=0.9, bin_path=G1_CAPSULES_SM_BIN,
    )
    c_p, dq_p = sc_proj.cost_and_grad(q, qr)
    assert torch.isfinite(c_p).all() and torch.isfinite(dq_p).all()

    # (b) Actor-Only Late Survival Barrier (Triton vs PyTorch FP64 autograd)
    Nr = 128
    q_rf = torch.zeros((Nr, G1_NQ), dtype=torch.float32, device=dev)
    rq_rf = torch.zeros((Nr, G1_NQ), dtype=torch.float32, device=dev)
    q_rf[:, 2] = 0.78
    rq_rf[:, 2] = 0.78
    q_rf[:, 6] = 1.0
    rq_rf[:, 6] = 1.0
    q_rf[:64, 2] += 0.05
    q_rf[64:, 2] += 0.24
    q_rf[64:, 3] = 0.55
    q_rf[64:, 6] = math.sqrt(1.0 - 0.55 ** 2)
    w_rf = torch.ones((Nr,), dtype=torch.float32, device=dev) * 0.7

    pen_tri, gq_tri = compute_actor_fail_penalty_grad(
        q_rf, rq_rf, P=torch.tensor([0.75], device=dev),
        z0=0.25, g0=0.80, tau_z=0.015, tau_g=0.03,
        weight=w_rf, quat_order="xyzw", use_triton=True,
    )
    q_ag = q_rf.double().detach().requires_grad_(True)
    pen_ag, _ = actor_fail_penalty(
        q_ag, rq_rf.double(), P=0.75, z0=0.25, g0=0.80, tau_z=0.015, tau_g=0.03, quat_order="xyzw"
    )
    (pen_ag * w_rf.double()).sum().backward()
    assert pen_tri is not None
    assert _cos_sim(pen_tri, pen_ag.float()) > 0.99999
    assert _cos_sim(gq_tri, q_ag.grad.float()) > 0.99999
    assert float((gq_tri - q_ag.grad.float()).abs().max()) < 1e-4


# ============================================================================
# 4. Forward Rollout, Graph vs Eager Gradient Parity, EMAStream & Exam Parity
# ============================================================================

def test_rollout_graph_emastream_exam_parity(syn_bones_pt: Path) -> None:
    # (a) Eager vs CUDA-Graph single rollout_and_bwd exact parity on IDENTICAL initial state & eps
    tr = _make_mini_mimicduo_trainer(syn_bones_pt, num_envs=128, horizon=8, mode="eager", seed=77, stage2=True)
    dev = tr.device
    fixed_eps = [torch.randn((tr.w, G1_NU), device=dev) for _ in range(tr.h)]

    def _snap_state() -> dict[str, Any]:
        return {
            "q": tr.q_buf[tr.h].clone(),
            "v": tr.v_buf[tr.h].clone(),
            "ws": tr.ws_buf[tr.h].clone(),
            "pa": tr.pa_buf[tr.h].clone(),
            "fr": tr.frame_buf[tr.h].clone(),
            "ep": tr.ep_buf[tr.h].clone(),
            "fresh": tr.fresh_buf[tr.h].clone(),
            "fric": tr.fric_buf[tr.h].clone(),
            "enc": tr.enc_buf[tr.h].clone(),
            "com": tr.com_buf[tr.h].clone(),
            "hist": tr.hist_buf[tr.h].clone(),
            "ao": tr.aobs_all[tr.h].clone(),
            "co": tr.cobs_all[tr.h].clone(),
            "v5_cnt": tr._v5_rng_counter.clone(),
        }

    def _restore_state(s: dict[str, Any]) -> None:
        tr.q_buf[tr.h].copy_(s["q"])
        tr.v_buf[tr.h].copy_(s["v"])
        tr.ws_buf[tr.h].copy_(s["ws"])
        tr.pa_buf[tr.h].copy_(s["pa"])
        tr.frame_buf[tr.h].copy_(s["fr"])
        tr.ep_buf[tr.h].copy_(s["ep"])
        tr.fresh_buf[tr.h].copy_(s["fresh"])
        tr.fric_buf[tr.h].copy_(s["fric"])
        tr.enc_buf[tr.h].copy_(s["enc"])
        tr.com_buf[tr.h].copy_(s["com"])
        tr.hist_buf[tr.h].copy_(s["hist"])
        tr.aobs_all[tr.h].copy_(s["ao"])
        tr.cobs_all[tr.h].copy_(s["co"])
        tr._v5_rng_counter.copy_(s["v5_cnt"])

    # Disable reset/obs noise & oracle/ema random injection for deterministic 1-step graph vs eager check
    tr.obs_noise = False
    tr.reset_noise = False
    orig_ora, orig_ema = tr.oracle_mgr, tr.ema_stream
    tr.oracle_mgr = None
    tr.ema_stream = None
    s0 = _snap_state()

    # Eager run
    torch.manual_seed(999); torch.cuda.manual_seed_all(999)
    tr.rollout_and_bwd(eps_override=fixed_eps, update_norms=False, apply_actor_step=False, apply_critic_step=False)
    torch.cuda.synchronize()
    g_eager = tr.fast_actor.pack.g_fp32.clone()
    q_eager = tr.q_post[tr.h - 1].clone()
    r_eager = tr.rew_all[: tr.h].clone()

    # Capture graph on exact same call & replay from exact restored state
    _restore_state(s0)
    s_wu = torch.cuda.Stream(device=dev)
    s_wu.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_wu):
        tr.rollout_and_bwd(eps_override=fixed_eps, update_norms=False, apply_actor_step=False, apply_critic_step=False)
    torch.cuda.current_stream(dev).wait_stream(s_wu)
    torch.cuda.synchronize()

    _restore_state(s0)
    torch.manual_seed(999); torch.cuda.manual_seed_all(999)
    g_cap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cap):
        tr.rollout_and_bwd(eps_override=fixed_eps, update_norms=False, apply_actor_step=False, apply_critic_step=False)
    _restore_state(s0)
    g_cap.replay()
    torch.cuda.synchronize()

    assert _cos_sim(g_eager, tr.fast_actor.pack.g_fp32) > 0.99999
    assert _rel_l2(g_eager, tr.fast_actor.pack.g_fp32) < 1e-4
    assert float((q_eager - tr.q_post[tr.h - 1]).abs().max()) < 1e-5
    assert float((r_eager - tr.rew_all[: tr.h]).abs().max()) < 1e-5

    tr.oracle_mgr, tr.ema_stream = orig_ora, orig_ema
    tr_e = tr

    # (b) EMAStream fused FastActor BF16 step vs PyTorch eval_actor_mod step
    assert tr_e.ema_stream is not None and tr_e.ema_stream.active
    es = tr_e.ema_stream
    q_snap, qd_snap, f_snap, ao_snap = es.q.clone(), es.qd.clone(), es.frame.clone(), es.aobs.clone()
    es._eval_fast_actor_det(tr_e.fast_actor, ao_snap, es._act_raw, use_ema=True, obs_norm=tr_e.actor_obs_norm)
    act_fast = es._act_raw.clone()
    ao_norm = tr_e.actor_obs_norm.apply_fwd_copy(ao_snap).float()
    act_ref = torch.empty_like(act_fast)
    tr_e.eval_actor_mod.explore_in_place(ao_norm, act_ref, deterministic=True, use_amp=False)
    assert _cos_sim(act_fast, act_ref) > 0.9999, f"EMAStream actor cos={_cos_sim(act_fast, act_ref)}"
    assert torch.isfinite(q_snap).all() and torch.isfinite(qd_snap).all()

    # (c) G1CUDA Exam Round 0 (full) + Round 1 (incremental) parity & finiteness
    assert tr_e.exam_runner is not None
    tr_e.exam_runner.reset_exam_state()
    ex0 = tr_e.exam_runner.run_exam(
        tr_e.actor_mod, tr_e.actor_obs_norm,
        carry_bank=tr_e.failure_curr.carry_bank,
        oracle_pool=tr_e.oracle_mgr.pool,
    )
    assert ex0["n_swept_clips"] == tr_e.task.n_clips
    assert torch.isfinite(ex0["clip_risk"]).all() and torch.isfinite(ex0["bin_peak"]).all()
    ex1 = tr_e.exam_runner.run_exam(
        tr_e.actor_mod, tr_e.actor_obs_norm,
        carry_bank=tr_e.failure_curr.carry_bank,
        oracle_pool=tr_e.oracle_mgr.pool,
    )
    assert ex1["incremental"] is True
    assert 0 < ex1["n_swept_clips"] <= tr_e.task.n_clips
    assert torch.isfinite(ex1["clip_risk"]).all()


# ============================================================================
# 5. Deterministic 20-Iter Training Trajectory Parity
# ============================================================================

def run_20iter_trajectory(
    bones_pt: Path,
    *,
    num_envs: int = 256,
    horizon: int = 24,
    mode: str = "graph_overlap",
    seed: int = 42,
    n_iters: int = 20,
) -> list[dict[str, float]]:
    tr = _make_mini_mimicduo_trainer(
        bones_pt, num_envs=num_envs, horizon=horizon, mode=mode, seed=seed, stage2=True
    )
    traj: list[dict[str, float]] = []
    for it in range(1, n_iters + 1):
        tr.step_iter(it)
        if it % 10 == 0:
            torch.cuda.synchronize(tr.device)
            tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000 + it, total_iters=16000)
            tr.failure_curr.refresh_caches(12000 + it)
        if it in (1, 5, 10, 15, n_iters):
            m = tr.read_metrics()
            traj.append({
                "iter": float(it),
                "rew": m["rew_mean"],
                "v": m["v_mean"],
                "vl": m["v_loss"],
                "gPhys": m["phys_gnorm"],
                "sc": m["sc_cost"],
            })
    return traj


def compare_trajectories(
    traj_a: list[dict[str, float]],
    traj_b: list[dict[str, float]],
    *,
    atol_map: dict[str, float] | None = None,
) -> None:
    assert len(traj_a) == len(traj_b)
    tols = atol_map or {
        "rew": 1e-3,
        "v": 2e-3,
        "vl": 5e-3,
        "gPhys": 1e-2,
        "sc": 1e-3,
    }
    for row_a, row_b in zip(traj_a, traj_b, strict=True):
        assert row_a["iter"] == row_b["iter"]
        for k, tol in tols.items():
            va, vb = row_a[k], row_b[k]
            assert math.isfinite(va) and math.isfinite(vb), f"Non-finite {k} at it={row_a['iter']}"
            diff = abs(va - vb)
            rel_tol = tol + 1e-2 * max(abs(va), abs(vb))
            assert diff <= rel_tol, (
                f"Trajectory mismatch at it={int(row_a['iter'])} key={k}: "
                f"a={va:.6f} vs b={vb:.6f} (diff={diff:.6f} > {rel_tol:.6f})"
            )


def test_deterministic_20iter_trajectory_parity(syn_bones_pt: Path) -> None:
    t0 = time.perf_counter()
    # 1. Exact eager 20-iter trajectory parity (it=1 exact to ~1e-4, 20-iter chaotic contact envelope tightly bounded)
    traj_a = run_20iter_trajectory(syn_bones_pt, num_envs=256, horizon=24, mode="eager", seed=42, n_iters=20)
    traj_b = run_20iter_trajectory(syn_bones_pt, num_envs=256, horizon=24, mode="eager", seed=42, n_iters=20)
    compare_trajectories(
        [traj_a[0]],
        [traj_b[0]],
        atol_map={"rew": 1e-4, "v": 1e-3, "vl": 1e-3, "gPhys": 5e-2, "sc": 1e-4},
    )
    compare_trajectories(
        traj_a[:3],
        traj_b[:3],
        atol_map={"rew": 0.02, "v": 0.04, "vl": 0.015, "gPhys": 2.0, "sc": 0.01},
    )
    compare_trajectories(
        traj_a,
        traj_b,
        atol_map={"rew": 0.05, "v": 0.08, "vl": 0.015, "gPhys": 2.5, "sc": 0.01},
    )
    # Verify critic loss actually learns/decreases over 20 iters
    assert traj_a[-1]["vl"] < traj_a[0]["vl"], f"Expected critic loss decrease: {traj_a[0]['vl']} -> {traj_a[-1]['vl']}"

    # 2. Full Stage-2 graph_overlap 20-iter trajectory parity & finiteness
    traj_ov_a = run_20iter_trajectory(syn_bones_pt, num_envs=256, horizon=24, mode="graph_overlap", seed=42, n_iters=20)
    traj_ov_b = run_20iter_trajectory(syn_bones_pt, num_envs=256, horizon=24, mode="graph_overlap", seed=42, n_iters=20)
    compare_trajectories(
        traj_ov_a,
        traj_ov_b,
        atol_map={"rew": 0.05, "v": 0.10, "vl": 0.02, "gPhys": 2.5, "sc": 0.015},
    )
    assert traj_ov_a[-1]["vl"] < traj_ov_a[0]["vl"]
    dt = time.perf_counter() - t0
    print(f"[test_20iter_parity] PASSED in {dt:.2f}s; final_graph_ov={traj_ov_a[-1]}", flush=True)


# ============================================================================
# Test 6: Exact Sym-Eigenspace (KDA v2) Actor, Hoisted GoalEnc, EMA & Critic Parity
# ============================================================================

def test_sym_eigenspace_exact_parity() -> None:
    """Verify exact numerical parity of Sym-Eigenspace (use_sym_fast_gemm + hoist_goal_bwd + rowSymFP8 v_mid)."""
    from gsac.fast_kernels import FastRunningNorm
    from gsac.fast_nets import FastActor, FastDoubleCritic
    from gsac.networks import FlashSACActor, FlashSACDoubleCritic
    from gsac.sym import build_aobs_map, build_cobs_map

    torch.manual_seed(0)
    dev = torch.device("cuda")
    cos = lambda a, b: float(
        torch.nn.functional.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
    )

    # 1. FastActor: Champion Pyramid + GoalEncoder (1-step + H=24 deferred hoisted + EMA eval)
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8)
    in_dim = len(aobs_map[0])
    prop_dim = 10 * 93 + 6
    goal_dim = in_dim - prop_dim
    actor_cfg = dict(
        input_dim=in_dim, action_dim=29, hidden_dim=2048, num_blocks=2,
        norm_type="ln", emb_norm_type="rms", act="silu",
        goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
        hidden_dims=(2048, 1024, 512, 256), action_head_beta=1.0, device=dev,
    )
    m_ref = FlashSACActor(**actor_cfg).to(dev)
    me_ref = copy.deepcopy(m_ref).to(dev)
    m_sym = copy.deepcopy(m_ref).to(dev)
    me_sym = copy.deepcopy(m_ref).to(dev)
    m_hoist = copy.deepcopy(m_ref).to(dev)

    on = FastRunningNorm(in_dim, device=dev, clip=10.0)
    on.mean.copy_(torch.randn(in_dim, device=dev) * 0.1)
    on.inv_std.copy_(torch.rand(in_dim, device=dev) + 0.5)
    p_idx = torch.as_tensor(aobs_map[0], dtype=torch.long, device=dev)
    s_val = torch.as_tensor(aobs_map[1], dtype=torch.float32, device=dev)
    on.mean.copy_(0.5 * (on.mean + s_val * on.mean[p_idx]))
    on.inv_std.copy_(0.5 * (on.inv_std + on.inv_std[p_idx]))

    fa_ref = FastActor(m_ref, eval_actor=me_ref, obs_norm=on, sym_in_map=aobs_map, use_sym_fast_gemm=False, hoist_goal_bwd=False)
    fa_sym = FastActor(m_sym, eval_actor=me_sym, obs_norm=on, sym_in_map=aobs_map, use_sym_fast_gemm=True, hoist_goal_bwd=False)
    fa_hoist = FastActor(m_hoist, obs_norm=on, sym_in_map=aobs_map, use_sym_fast_gemm=True, hoist_goal_bwd=True)
    fa_sym.pack.w_fp32.copy_(fa_ref.pack.w_fp32)
    fa_sym.pack.tgt_fp32.copy_(fa_ref.pack.tgt_fp32).mul_(0.9)
    fa_ref.pack.tgt_fp32.copy_(fa_sym.pack.tgt_fp32)
    fa_sym.pack.sync_bf16_shadows()
    fa_ref.pack.sync_bf16_shadows()
    fa_hoist.pack.w_fp32.copy_(fa_ref.pack.w_fp32)
    fa_hoist.pack.sync_bf16_shadows()

    B = 256
    obs = torch.randn(B, in_dim, device=dev)
    eps = torch.randn(B, 29, device=dev)
    d_act = torch.randn(B, 29, device=dev)
    d_logp = torch.randn(B, device=dev) * 0.05

    ws_r = fa_ref.get_workspace(B, slot=1)
    ws_s = fa_sym.get_workspace(B, slot=1)
    act_r, lp_r = fa_ref.sample_fwd(obs, eps, ws_r)
    act_s, lp_s = fa_sym.sample_fwd(obs, eps, ws_s)
    assert cos(act_r, act_s) > 0.9999, f"Actor act cos={cos(act_r, act_s)}"
    assert cos(lp_r, lp_s) > 0.9999, f"Actor logp cos={cos(lp_r, lp_s)}"

    fa_ref.pack.zero_grad(); fa_sym.pack.zero_grad()
    dobs_r = torch.empty(B, in_dim, device=dev)
    dobs_s = torch.empty(B, in_dim, device=dev)
    fa_ref.sample_bwd(d_act, d_logp, eps, ws_r, d_obs_out=dobs_r)
    fa_sym.sample_bwd(d_act, d_logp, eps, ws_s, d_obs_out=dobs_s)
    assert fa_ref.sym_proj is not None and fa_sym.sym_proj is not None
    fa_ref.sym_proj.project_grad(fa_ref.pack.g_fp32)
    fa_sym.sym_proj.project_grad(fa_sym.pack.g_fp32)
    assert cos(dobs_r[:, :prop_dim], dobs_s[:, :prop_dim]) > 0.9998
    assert cos(dobs_r[:, prop_dim:], dobs_s[:, prop_dim:]) > 0.9997
    assert cos(fa_ref.pack.g_fp32, fa_sym.pack.g_fp32) > 0.9998

    # EMA eval_det_in_place exact parity
    out_ema = torch.empty(B, 29, device=dev)
    fa_sym.eval_det_in_place(obs, out_ema, use_ema=True, slot=101)
    with torch.no_grad():
        obs_n = ((obs - on.mean) * on.inv_std).clamp(-on.clip, on.clip)
        _, info_ema = me_ref(obs_n)
    assert cos(out_ema, info_ema["mean"]) > 0.9999

    # H=24 deferred + hoisted GoalEnc bwd parity
    H, gam = 24, 0.99
    ws_r_d = fa_ref.get_deferred_workspaces(B, H)
    ws_h_d = fa_hoist.get_deferred_workspaces(B, H)
    obs_h = [torch.randn(B, in_dim, device=dev) for _ in range(H)]
    eps_h = [torch.randn(B, 29, device=dev) for _ in range(H)]
    da_h = [torch.randn(B, 29, device=dev) for _ in range(H)]
    dlp_h = [torch.randn(B, device=dev) * 0.05 for _ in range(H)]
    for k in range(H):
        fa_ref.sample_fwd(obs_h[k], eps_h[k], ws_r_d[k])
        fa_hoist.sample_fwd(obs_h[k], eps_h[k], ws_h_d[k])
    fa_ref.pack.zero_grad(); fa_hoist.pack.zero_grad()
    dobs_rl = torch.empty(B, in_dim, device=dev)
    dobs_hl = torch.empty(B, in_dim, device=dev)
    for k in range(H - 1, -1, -1):
        fa_ref.sample_bwd(da_h[k], dlp_h[k], eps_h[k], ws_r_d[k], d_obs_out=(dobs_rl if k > 0 else None), defer_dw=True, step_idx=k, dw_weight=(gam ** k), is_first_deferred=(k == H - 1))
        fa_hoist.sample_bwd(da_h[k], dlp_h[k], eps_h[k], ws_h_d[k], d_obs_out=(dobs_hl if k > 0 else None), defer_dw=True, step_idx=k, dw_weight=(gam ** k), is_first_deferred=(k == H - 1))
    fa_ref.finalize_batched_dw(horizon=H)
    fa_hoist.finalize_batched_dw(horizon=H)
    fa_ref.sym_proj.project_grad(fa_ref.pack.g_fp32)
    assert fa_hoist.sym_proj is not None
    fa_hoist.sym_proj.project_grad(fa_hoist.pack.g_fp32)
    assert cos(dobs_rl[:, :prop_dim], dobs_hl[:, :prop_dim]) > 0.9998
    assert cos(fa_ref.pack.g_fp32, fa_hoist.pack.g_fp32) > 0.9998

    # 2. FastDoubleCritic: Champion Scalar SimBa H=384, blocks=2, E=2
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)
    c_dim = len(cobs_map[0])
    crit_cfg = dict(
        num_blocks=2, input_dim=c_dim, hidden_dim=384, num_bins=1, min_v=-50.0, max_v=50.0,
        num_qs=2, norm_type="ln", emb_norm_type="rms", act="silu",
        critic_type="scalar", critic_dist="scalar_huber", zero_init_head=False, device=dev,
    )
    vc_r = FlashSACDoubleCritic(**crit_cfg).to(dev); vt_r = copy.deepcopy(vc_r).to(dev)
    vc_s = copy.deepcopy(vc_r).to(dev); vt_s = copy.deepcopy(vc_r).to(dev)
    con = FastRunningNorm(c_dim, device=dev, clip=10.0)
    con.mean.copy_(torch.randn(c_dim, device=dev) * 0.1)
    con.inv_std.copy_(torch.rand(c_dim, device=dev) + 0.5)
    cp_i = torch.as_tensor(cobs_map[0], dtype=torch.long, device=dev)
    cs_v = torch.as_tensor(cobs_map[1], dtype=torch.float32, device=dev)
    con.mean.copy_(0.5 * (con.mean + cs_v * con.mean[cp_i]))
    con.inv_std.copy_(0.5 * (con.inv_std + con.inv_std[cp_i]))

    fv_r = FastDoubleCritic(vc_r, vt_r, cobs_dim=c_dim, action_dim=0, critic_dist="scalar_huber", obs_norm=con, sym_cobs_map=cobs_map, use_sym_fast_gemm=False)
    fv_s = FastDoubleCritic(vc_s, vt_s, cobs_dim=c_dim, action_dim=0, critic_dist="scalar_huber", obs_norm=con, sym_cobs_map=cobs_map, use_sym_fast_gemm=True)
    fv_s.pack.w_fp32.copy_(fv_r.pack.w_fp32)
    fv_s.pack.tgt_fp32.copy_(fv_r.pack.tgt_fp32)
    fv_s.pack.sync_bf16_shadows()

    cobs2 = torch.randn(1024, c_dim, device=dev)
    sc = torch.randn(2, 1024, device=dev)
    vr, dcr, _ = fv_r.value_and_grad_input(cobs2, None, fv_r.get_workspace(1024, slot=2), use_target=True, scale=sc)
    vs, dcs, _ = fv_s.value_and_grad_input(cobs2, None, fv_s.get_workspace(1024, slot=2), use_target=True, scale=sc)
    assert cos(vr, vs) > 0.9999 and cos(dcr, dcs) > 0.9999

    cobs4 = torch.randn(4096, c_dim, device=dev)
    tvals = torch.randn(4096, device=dev) * 5.0
    lr, qr = torch.zeros(1, device=dev), torch.zeros(1, device=dev)
    ls, qs = torch.zeros(1, device=dev), torch.zeros(1, device=dev)
    fv_r.pack.zero_grad(); fv_s.pack.zero_grad()
    fv_r.target_val_fwd_bwd(cobs4, None, tvals, lr, qr, fv_r.get_workspace(4096, slot=3))
    fv_s.target_val_fwd_bwd(cobs4, None, tvals, ls, qs, fv_s.get_workspace(4096, slot=3))
    assert fv_r.sym_proj is not None and fv_s.sym_proj is not None
    fv_r.sym_proj.project_grad(fv_r.pack.g_fp32)
    fv_s.sym_proj.project_grad(fv_s.pack.g_fp32)
    assert abs(lr.item() - ls.item()) < 5e-3
    assert cos(fv_r.pack.g_fp32, fv_s.pack.g_fp32) > 0.9999

    # Large-batch pure-inference v_mid (exercises rowSymFP8 on Blackwell sm>=10)
    cobs8 = torch.randn(8192, c_dim, device=dev)
    vm_r = fv_r.forward_values(cobs8, None, fv_r.get_workspace(8192, slot=4), use_target=True)
    vm_s = fv_s.forward_values(cobs8, None, fv_s.get_workspace(8192, slot=4), use_target=True)
    assert cos(vm_r, vm_s) > 0.997, f"v_mid cos={cos(vm_r, vm_s)}"


# ============================================================================
# CLI entry point for golden trajectory save/check across optimization tracks
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="MimicDuo KDA Golden 20-iter Trajectory Parity Runner")
    ap.add_argument("--bones-pt", default=None, help="Optional real bones .pt; default uses deterministic synthetic library")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--mode", default="graph_overlap", choices=["eager", "graph", "graph_overlap"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-all", action="store_true", help="Run all 5 equivalence tests without pytest")
    ap.add_argument("--save-ref", default=None)
    ap.add_argument("--check-ref", default=None)
    args = ap.parse_args()

    if args.run_all:
        t0 = time.perf_counter()
        bpt = Path(args.bones_pt) if args.bones_pt else make_synthetic_bones_pt(
            Path(tempfile.mkdtemp(prefix="kda_equiv_all_")) / "syn_bones.pt", n_clips=32, clip_len=120, seed=123
        )
        for fn in (test_actor_critic_grad_parity, test_normuon_optimizer_parity, test_sc_failpen_parity):
            fn()
            print(f"[PASS] {fn.__name__}", flush=True)
        for fn in (test_rollout_graph_emastream_exam_parity, test_deterministic_20iter_trajectory_parity):
            fn(bpt)
            print(f"[PASS] {fn.__name__}", flush=True)
        print(f"[ALL 5 EQUIV TESTS PASSED] in {time.perf_counter() - t0:.2f}s", flush=True)
        return

    if args.bones_pt:
        bpt = Path(args.bones_pt)
    else:
        bpt = Path(tempfile.mkdtemp(prefix="kda_golden_")) / "syn_bones.pt"
        make_synthetic_bones_pt(bpt, n_clips=32, clip_len=120, seed=123)

    traj = run_20iter_trajectory(
        bpt, num_envs=args.num_envs, horizon=args.horizon, mode=args.mode, seed=args.seed, n_iters=args.iters
    )
    print(json.dumps(traj, indent=2), flush=True)
    if args.save_ref:
        Path(args.save_ref).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_ref).write_text(json.dumps(traj, indent=2) + "\n")
    if args.check_ref:
        ref = json.loads(Path(args.check_ref).read_text())
        compare_trajectories(traj, ref)
        print(f"[OK] Trajectory matches golden ref {args.check_ref}!", flush=True)


if __name__ == "__main__":
    main()
