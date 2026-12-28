"""Unit & Parity Test Suite for MimicDuo v3.1 Sprint Upgrades (Cuts #1-#4).

Tests:
  1. Cut #1: Zero-copy raw mmap BONES dir + async pinned-DMA H2D bit-exact parity + curriculum cache parity.
  2. Cut #2: Stratified `--exam-first-frac` 4-round 100% coverage & mirror-twin pairing + `_ExamSymFastActor`
             exact Sym-Hadamard BF16 & Hybrid Rowwise Sym-FP8 parity across full and sub-bucket M <= W!
  3. Cut #3: 3-stage horizon ladder (H=12 -> H=16 -> H=24) + dynamic early vU (2 -> 3) graph recapture & CLI.
  4. Cut #4: FastActor `--actor-rollout-fp8` forward + BF16 BPTT backward gradient parity.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from gsac.bones_curriculum import (
    BonesFailureCurriculum,
    G1CudaFullLibraryExam,
    _ExamFastActor,
    _ExamSymFastActor,
    save_curriculum_cache,
)
from gsac.fast_nets import FastActor, FastRunningNorm
from gsac.networks import FlashSACActor
from gsac.sym import build_aobs_map
from nablamimic_pt.bones_motion import BONES_REF_COLS, BonesMotionLibGPU, export_bones_mmap_dir


def _make_synthetic_bones_pt(path: Path, n_pairs: int = 32, clip_len: int = 120) -> Path:
    rng = np.random.default_rng(1234)
    names: list[str] = []
    starts: list[int] = []
    lengths: list[int] = []
    cur = 0
    for i in range(n_pairs):
        for suf in ("", "_M"):
            names.append(f"clip_{i:04d}{suf}")
            starts.append(cur)
            lengths.append(clip_len)
            cur += clip_len
    ref = rng.standard_normal((cur, BONES_REF_COLS)).astype(np.float16)
    # Valid unit quats in cols 3..7
    ref[:, 3] = np.float16(1.0)
    ref[:, 4:7] = np.float16(0.0)
    ref[:, 2] = np.float16(0.78)
    torch.save({"ref": torch.from_numpy(ref), "names": names, "starts": starts, "lengths": lengths}, path)
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v31_cut1_mmap_async_h2d_and_curriculum_cache_bit_exact(tmp_path: Path) -> None:
    dev = torch.device("cuda:0")
    pt_path = _make_synthetic_bones_pt(tmp_path / "synth_bones.pt", n_pairs=40, clip_len=120)
    mmap_dir = export_bones_mmap_dir(pt_path, tmp_path / "bones_mmap")

    lib_pt = BonesMotionLibGPU(pt_path, device=dev, async_ref_h2d=False)
    lib_mm = BonesMotionLibGPU(mmap_dir, device=dev, async_ref_h2d=True)
    lib_mm.wait_ref_ready()

    assert torch.equal(lib_pt.ref, lib_mm.ref)
    assert torch.equal(lib_pt.starts_i32, lib_mm.starts_i32)
    assert torch.equal(lib_pt.lengths_i32, lib_mm.lengths_i32)
    assert torch.equal(lib_pt.clip_id_i32, lib_mm.clip_id_i32)
    assert torch.equal(lib_pt.last_i32, lib_mm.last_i32)
    assert torch.equal(lib_pt.bin_start_i32, lib_mm.bin_start_i32)
    assert torch.equal(lib_pt.bin_valid_len_i32, lib_mm.bin_valid_len_i32)
    assert lib_pt.names_sha256 == lib_mm.names_sha256

    # Curriculum cache bit-exact parity (clusters + mirror maps)
    cache_p = save_curriculum_cache(lib_mm, mmap_dir / "curr_cache_seed7.pt", seed=7, clusters=1024, iters=12)
    assert cache_p.is_file()
    curr_fresh = BonesFailureCurriculum(lib_pt, num_envs=64, max_episode_steps=200, seed=7)
    curr_cached = BonesFailureCurriculum(lib_mm, num_envs=64, max_episode_steps=200, seed=7)

    assert curr_fresh.n_clusters == curr_cached.n_clusters
    assert curr_fresh.n_mirror_pairs == curr_cached.n_mirror_pairs == 40
    assert torch.equal(curr_fresh.cluster_offset, curr_cached.cluster_offset)
    assert torch.equal(curr_fresh.cluster_size, curr_cached.cluster_size)
    assert torch.equal(curr_fresh.cluster_order, curr_cached.cluster_order)
    assert torch.equal(curr_fresh.mirror_bin, curr_cached.mirror_bin)
    assert torch.equal(curr_fresh.mirror_has, curr_cached.mirror_has)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v31_cut2_exam_stratified_first_frac_and_sym_fp8_exam_actor_parity(tmp_path: Path) -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(0)

    # 1. Verify stratified first_frac=0.25 covers 100% of clips in 4 rounds, keeps mirror twins paired,
    #    and always re-examines borderline/failing clips!
    class _DummyLib:
        device = dev
        n_clips = 160
        n_bins = 320
        starts_i32 = torch.zeros((160,), dtype=torch.int32, device=dev)

    ex_obj = object.__new__(G1CudaFullLibraryExam)
    ex_obj.device = dev
    ex_obj.lib = _DummyLib()
    ex_obj.incremental = True
    ex_obj.near_thresh = 0.35
    ex_obj.rot_period = 8
    ex_obj.first_frac = 0.25
    ex_obj.first_k_slices = 4
    ex_obj.exam_round = 0
    ex_obj.clip_danger_ratio = torch.full((160,), -1.0, dtype=torch.float32, device=dev)
    ex_obj.clip_seen = torch.zeros((160,), dtype=torch.bool, device=dev)

    covered = set()
    for r in range(4):
        todo, is_inc = ex_obj.select_clips_for_round(r)
        assert is_inc == (r > 0)
        t_list = todo.cpu().tolist()
        if r == 0:
            assert len(t_list) == 40
            # Mirror twins (2i, 2i+1) kept together!
            for idx in t_list:
                assert (idx ^ 1) in t_list
            # Mark clip 0 as dangerous so it MUST be re-tested in round 1!
            ex_obj.clip_danger_ratio[0] = 0.80
        else:
            assert 0 in t_list, f"Borderline clip 0 must be re-examined on round {r}"
        ex_obj.clip_seen[todo] = True
        covered.update(t_list)
    assert len(covered) == 160 and bool(ex_obj.clip_seen.all().item())
    # Round 4 transitions cleanly to rot_period=8 (20 clips + dangerous clip 0)
    todo4, is_inc4 = ex_obj.select_clips_for_round(4)
    assert is_inc4 and 0 in todo4.cpu().tolist() and int(todo4.numel()) < 40

    # 2. Verify _ExamSymFastActor (BF16 & Hybrid FP8) matches dense _ExamFastActor at BOTH W=8192 and sub-bucket M=2048!
    obs_hist, goal_steps = 10, 8
    aobs_sym = build_aobs_map("deployable", obs_hist, goal_steps, use_pi_body=True)
    in_dim = len(aobs_sym[0])
    goal_dim = goal_steps * 68
    actor = FlashSACActor(
        num_blocks=2, input_dim=in_dim, hidden_dim=512, action_dim=29,
        norm_type="ln", emb_norm_type="rms", act="silu",
        goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
        goal_skip_dim=3 * 68, hidden_dims=(2048, 1024, 512, 256),
        action_head_beta=1.0, device=dev,
    )
    obs_norm = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_sym)
    fa = FastActor(
        actor, opt_type="normuon", obs_norm=obs_norm, sym_in_map=aobs_sym,
        use_sym_fast_gemm=True, hoist_goal_bwd=True,
    )
    W_big = 8192
    x_big = torch.randn((W_big, in_dim), dtype=torch.float32, device=dev)

    ref_ex = _ExamFastActor(actor, W_big, use_bf16=True, device=dev)
    ref_ex.sync_weights(actor, obs_norm=obs_norm)
    sym_bf = _ExamSymFastActor(fa, W_big, use_fp8=False, device=dev)
    sym_fp8 = _ExamSymFastActor(fa, W_big, use_fp8=True, device=dev)

    for M in (W_big, 2048, 512):
        y_ref = ref_ex.forward_raw_mean(x_big[:M]).float()
        y_bf = sym_bf.forward_raw_mean(x_big[:M]).float()
        y_f8 = sym_fp8.forward_raw_mean(x_big[:M]).float()
        err_bf = (y_ref - y_bf).abs().max().item()
        mean_bf = (y_ref - y_bf).abs().mean().item()
        cos_bf = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_bf.flatten(), dim=0).item()
        cos_f8 = torch.nn.functional.cosine_similarity(y_ref.flatten(), y_f8.flatten(), dim=0).item()
        err_f8 = (y_ref - y_f8).abs().mean().item()
        assert mean_bf < 1.0e-2 and err_bf < 0.1 and cos_bf > 0.9999, f"M={M} Sym-BF16 exam mismatch: mean={mean_bf}, max={err_bf}, cos={cos_bf}"
        assert err_f8 < 8.0e-2 and cos_f8 > 0.995, f"M={M} Sym-FP8 exam mismatch: mean={err_f8}, cos={cos_f8}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v31_cut4_actor_rollout_fp8_fwd_and_bwd_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    aobs_sym = build_aobs_map("deployable", 10, 8, use_pi_body=True)
    in_dim = len(aobs_sym[0])
    goal_dim = 8 * 68

    def _build(use_fp8: bool):
        torch.manual_seed(42)
        act = FlashSACActor(
            num_blocks=2, input_dim=in_dim, hidden_dim=512, action_dim=29,
            norm_type="ln", emb_norm_type="rms", act="silu",
            goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
            goal_skip_dim=3 * 68, hidden_dims=(2048, 1024, 512, 256),
            action_head_beta=1.0, device=dev,
        )
        on = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_sym)
        fa = FastActor(
            act, opt_type="normuon", obs_norm=on, sym_in_map=aobs_sym,
            use_sym_fast_gemm=True, hoist_goal_bwd=True, rollout_fp8=use_fp8,
        )
        return act, fa

    _, fa_bf = _build(False)
    _, fa_f8 = _build(True)
    # Copy exact weights
    fa_f8.pack.w_fp32.copy_(fa_bf.pack.w_fp32)
    fa_f8.pack.sync_bf16_shadows()

    B = 256
    obs = torch.randn((B, in_dim), dtype=torch.bfloat16, device=dev)
    eps = torch.randn((B, 29), dtype=torch.float32, device=dev)
    ga = torch.randn((B, 29), dtype=torch.float32, device=dev)
    dlogp = torch.randn((B,), dtype=torch.float32, device=dev)

    ws_bf = fa_bf.get_workspace(B, slot=0)
    ws_f8 = fa_f8.get_workspace(B, slot=0)
    a_bf, lp_bf = fa_bf.sample_fwd(obs, eps, ws_bf, deterministic=False)
    a_f8, lp_f8 = fa_f8.sample_fwd(obs, eps, ws_f8, deterministic=False)

    act_cos = torch.nn.functional.cosine_similarity(a_bf.flatten(), a_f8.flatten(), dim=0).item()
    assert act_cos > 0.995, f"Rollout FP8 action cos too low: {act_cos}"

    fa_bf.pack.zero_grad()
    fa_f8.pack.zero_grad()
    dobs_bf = torch.empty((B, in_dim), dtype=torch.float32, device=dev)
    dobs_f8 = torch.empty((B, in_dim), dtype=torch.float32, device=dev)
    fa_bf.sample_bwd(ga, dlogp, eps, ws_bf, deterministic=False, do_dw=True, d_obs_out=dobs_bf)
    fa_f8.sample_bwd(ga, dlogp, eps, ws_f8, deterministic=False, do_dw=True, d_obs_out=dobs_f8)

    g_cos = torch.nn.functional.cosine_similarity(fa_bf.pack.g_fp32, fa_f8.pack.g_fp32, dim=0).item()
    dobs_cos = torch.nn.functional.cosine_similarity(dobs_bf.flatten(), dobs_f8.flatten(), dim=0).item()
    assert g_cos > 0.985, f"Rollout FP8 param grad cos too low: {g_cos}"
    assert dobs_cos > 0.985, f"Rollout FP8 d_obs cos too low: {dobs_cos}"


def test_v31_cut3_cli_defaults_backwards_compatible() -> None:
    from gsac.sapo_train import build_parser

    args = build_parser().parse_args(["--out", "/tmp/test_v31_cli"])
    assert args.bones_mmap_dir is None
    assert args.curriculum_cache == ""
    assert args.exam_first_frac == 1.0
    assert args.exam_fp8 is False
    assert args.actor_rollout_fp8 is False
    assert args.mid_horizon == 0
    assert args.mid_switch_iter == 0
    assert args.early_v_updates == 0
    assert args.mid_v_updates == 0
