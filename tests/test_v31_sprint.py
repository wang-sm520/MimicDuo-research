"""Unit, Parity & Issue #4 Regression Test Suite for MimicDuo v3.1 / v3.1.1.

Covers:
  1. Cut #1 + Fix 6.3: Zero-copy raw mmap BONES dir + REAL multi-chunk async double-buffered pinned-DMA
     H2D transfer (asserts async thread started, >= 3 chunks / buffer reuse, non-divisible partial tail,
     exact bit-parity) + curriculum cache parity.
  2. Cut #2 + Fix 4.1: Real name-based mirror-pair sharding (`build_mirror_clip_groups`) on out-of-order
     catalogs with singletons & odd/even cross-shard boundaries (`0` split pairs, 4-round 100% union,
     per-round unique & cumulative coverage, `reexam_include_mirror`, `legacy_idx_shard`) +
     `_ExamSymFastActor` exact Sym-Hadamard BF16 & Hybrid Rowwise Sym-FP8 parity.
  3. Fix 4.2: `swept_this_round` gating in `observe_exam` (unswept clips & unselected real falls outside
     top-k NEVER exit review pool in both early & late branches) + opt-in SO(3) root orientation
     exceedance (`ori_bad_steps > 10` at `> 57 deg`) detection in Triton exam kernels & `observe_exam`.
  4. Fix 6.1: Unified compact-JSON `names_sha256`, explicit `--tier1-tables` path precedence, fail-fast
     rejection of missing/stale/same-count-reordered Tier-1 tables & `curr_cache`, `prepare_v31_fast_cache`
     `--allow-no-tier1` stale cleanup, and `BONES_PT`/`MMAP_DIR` launcher Tier-1 guard.
  5. Fix 6.2: Stateless deterministic per-clip paired push perturbations (`eval_push_robustness.py`)
     bit-exact invariance across `num_envs`, scheduling order, and early terminations.
  6. Cut #3, Cut #4, & Sec 5.1: CLI backwards-compatibility, `FlatParamPack.current_lr()` observability,
     and FastActor `--actor-rollout-fp8` forward/backward parity.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gsac.bones_curriculum import (
    COS_HALF_STRICT_ORI,
    BonesFailureCurriculum,
    G1CudaFullLibraryExam,
    _ExamFastActor,
    _ExamSymFastActor,
    _exam_collect_fin_kernel,
    _exam_step_bookkeeping_kernel,
    build_mirror_clip_groups,
    save_curriculum_cache,
)
from gsac.fast_nets import FastActor, FastRunningNorm
from gsac.networks import FlashSACActor
from gsac.sapo_train import build_parser, resolve_tier1_tables_path
from gsac.sym import build_aobs_map
from nablamimic_pt.bones_motion import (
    BONES_REF_COLS,
    BonesMotionLibGPU,
    compute_legacy_names_sha256,
    compute_names_sha256,
    export_bones_mmap_dir,
)
from scripts.eval_push_robustness import generate_clip_push_table, lookup_clip_push
from scripts.prepare_v31_fast_cache import prepare_fast_cache

GSAC_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_bones_pt(
    path: Path,
    n_pairs: int = 32,
    clip_len: int = 120,
    *,
    names_override: list[str] | None = None,
    lengths_override: list[int] | None = None,
) -> Path:
    rng = np.random.default_rng(1234)
    if names_override is not None:
        names = list(names_override)
    else:
        names = []
        for i in range(n_pairs):
            names.append(f"clip_{i:04d}")
            names.append(f"clip_{i:04d}_M")
    if lengths_override is not None:
        lengths = list(lengths_override)
        assert len(lengths) == len(names)
    else:
        lengths = [int(clip_len)] * len(names)
    starts: list[int] = []
    cur = 0
    for ln in lengths:
        starts.append(cur)
        cur += ln
    ref = rng.standard_normal((cur, BONES_REF_COLS)).astype(np.float16)
    # Valid unit quats (w, x, y, z) in cols 3..7
    ref[:, 3] = np.float16(1.0)
    ref[:, 4:7] = np.float16(0.0)
    ref[:, 2] = np.float16(0.78)
    torch.save({"ref": torch.from_numpy(ref), "names": names, "starts": starts, "lengths": lengths}, path)
    return path


def _make_synthetic_tier1_pt(path: Path, names: list[str], *, sha_override: str | None = None) -> Path:
    n_clips = len(names)
    payload = {
        "format": "mimicduo_tier1_tables_v1",
        "n_clips": int(n_clips),
        "names_sha256": compute_names_sha256(names) if sha_override is None else sha_override,
        "mom_off": torch.tensor([0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32),
        "mom_clip": torch.tensor([0], dtype=torch.int32),
        "mom_first": torch.tensor([0], dtype=torch.int32),
        "mom_last": torch.tensor([10], dtype=torch.int32),
        "mom_active_kinds": torch.tensor([0], dtype=torch.int32),
        "post_off": torch.tensor([0, 1], dtype=torch.int32),
        "post_clip": torch.tensor([0], dtype=torch.int32),
        "post_first": torch.tensor([0], dtype=torch.int32),
        "post_last": torch.tensor([10], dtype=torch.int32),
        "post_raw_ids": torch.tensor([0], dtype=torch.int32),
    }
    torch.save(payload, path)
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v31_cut1_mmap_async_h2d_and_curriculum_cache_bit_exact(tmp_path: Path) -> None:
    """Fix 6.3: Exercise REAL multi-chunk double-buffered pinned-DMA async thread + partial tail chunk."""
    dev = torch.device("cuda:0")
    # 30 clips summing to 3,537 frames (not divisible by 1,000 -> 4 chunks: 1000, 1000, 1000, 537!)
    names: list[str] = []
    for i in range(15):
        names.extend([f"clip_{i:04d}", f"clip_{i:04d}_M"])
    lengths = [118] * 29 + [115]  # 29*118 + 115 = 3537 frames
    assert sum(lengths) == 3537

    pt_path = _make_synthetic_bones_pt(tmp_path / "synth_bones.pt", names_override=names, lengths_override=lengths)
    mmap_dir = export_bones_mmap_dir(pt_path, tmp_path / "bones_mmap")

    # Canonical compact-JSON names_sha256 matches fingerprint format exactly!
    expected_sha = hashlib.sha256(json.dumps(names, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert compute_names_sha256(names) == expected_sha

    # Sync reference load
    lib_pt = BonesMotionLibGPU(pt_path, device=dev, async_ref_h2d=False)
    assert lib_pt._last_async_used is False
    assert lib_pt._last_async_thread_started is False

    # REAL multi-chunk async double-buffered pinned-DMA load (>= 3 chunks + partial trailing chunk!)
    lib_mm = BonesMotionLibGPU(
        mmap_dir,
        device=dev,
        async_ref_h2d=True,
        async_min_frames=100,
        async_chunk_frames=1000,
    )
    lib_mm.wait_ref_ready()

    assert lib_mm._last_async_used is True
    assert lib_mm._last_async_thread_started is True
    assert lib_mm._last_async_chunks == 4, f"Expected 4 chunks (3 full + 1 tail), got {lib_mm._last_async_chunks}"
    assert lib_mm._last_async_buffer_reuses == 2, f"Expected 2 double-buffer reuses, got {lib_mm._last_async_buffer_reuses}"
    assert lib_mm._last_async_tail_rows == 537, f"Expected trailing partial chunk of 537 rows, got {lib_mm._last_async_tail_rows}"

    assert torch.equal(lib_pt.ref, lib_mm.ref)
    assert torch.equal(lib_pt.starts_i32, lib_mm.starts_i32)
    assert torch.equal(lib_pt.lengths_i32, lib_mm.lengths_i32)
    assert torch.equal(lib_pt.clip_id_i32, lib_mm.clip_id_i32)
    assert torch.equal(lib_pt.last_i32, lib_mm.last_i32)
    assert torch.equal(lib_pt.bin_start_i32, lib_mm.bin_start_i32)
    assert torch.equal(lib_pt.bin_valid_len_i32, lib_mm.bin_valid_len_i32)
    assert lib_pt.names_sha256 == lib_mm.names_sha256 == expected_sha

    # Curriculum cache bit-exact parity (clusters + mirror maps)
    cache_p = save_curriculum_cache(lib_mm, mmap_dir / "curr_cache_seed7.pt", seed=7, clusters=1024, iters=12)
    assert cache_p.is_file()
    curr_fresh = BonesFailureCurriculum(lib_pt, num_envs=64, max_episode_steps=200, seed=7)
    curr_cached = BonesFailureCurriculum(lib_mm, num_envs=64, max_episode_steps=200, seed=7)

    assert curr_fresh.n_clusters == curr_cached.n_clusters
    assert curr_fresh.n_mirror_pairs == curr_cached.n_mirror_pairs == 15
    assert torch.equal(curr_fresh.cluster_offset, curr_cached.cluster_offset)
    assert torch.equal(curr_fresh.cluster_size, curr_cached.cluster_size)
    assert torch.equal(curr_fresh.cluster_order, curr_cached.cluster_order)
    assert torch.equal(curr_fresh.mirror_bin, curr_cached.mirror_bin)
    assert torch.equal(curr_fresh.mirror_has, curr_cached.mirror_has)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_issue4_fix41_name_based_mirror_sharding_out_of_order_and_singletons() -> None:
    """Fix 4.1: Out-of-order mirrors, singletons, odd/even cross-shard boundaries -> 0 split pairs & 100% union."""
    dev = torch.device("cuda:0")
    # Deliberately mix singletons, odd/even-shifted pairs (like BONES-SEED 106943/106944!), reversed pairs, and distant pairs
    names = [
        "singleton_head_0",          # idx 0 (singleton -> shifts all following pairs onto odd/even boundaries!)
        "flip_360_001__A415",        # idx 1 \  legacy (1//2)%4=0 vs (2//2)%4=1 -> SPLIT under legacy!
        "flip_360_001__A415_M",      # idx 2 /
        "flip_360_002__A416_M",      # idx 3 \  reversed order (_M first!)
        "flip_360_002__A416",        # idx 4 /
        "distant_clip_A",            # idx 5    paired with idx 14!
        "singleton_mid_1",           # idx 6
        "walk_001",                  # idx 7 \  odd/even boundary
        "walk_001_M",                # idx 8 /
        "jump_001",                  # idx 9 \  odd/even boundary
        "jump_001_M",                # idx 10 /
        "run_001",                   # idx 11 \ odd/even boundary
        "run_001_M",                 # idx 12 /
        "singleton_tail_2",          # idx 13
        "distant_clip_A_M",          # idx 14   paired with idx 5!
        "kick_001",                  # idx 15 \ odd/even boundary
        "kick_001_M",                # idx 16 /
        "backflip_001",              # idx 17 \ odd/even boundary (group 10 -> shard 2)
        "backflip_001_M",            # idx 18 /
        "cartwheel_001",             # idx 19 \ odd/even boundary (group 11 -> shard 3)
        "cartwheel_001_M",           # idx 20 /
        "vault_001",                 # idx 21 \ odd/even boundary (group 12 -> shard 0!)
        "vault_001_M",               # idx 22 /
    ]
    n_clips = len(names)
    idx_map = {n: i for i, n in enumerate(names)}
    real_pairs = [(idx_map[n[:-2]], i) for i, n in enumerate(names) if n.endswith("_M") and n[:-2] in idx_map]
    assert len(real_pairs) == 10

    # Confirm legacy (i // 2) % 4 splits mirror pairs on this catalog!
    legacy_splits = sum(1 for a, b in real_pairs if ((a // 2) % 4) != ((b // 2) % 4))
    assert legacy_splits > 0, "Synthetic catalog should trigger legacy split bug"

    # Fixed name-based grouping has 0 split pairs across 4 shards!
    groups, gid, twin = build_mirror_clip_groups(names)
    assert len(groups) == 10 + 3  # 10 mirror pairs + 3 singletons
    assert sum(1 for a, b in real_pairs if (gid[a] % 4) != (gid[b] % 4)) == 0
    for a, b in real_pairs:
        assert twin[a] == b and twin[b] == a
    for s_nm in ("singleton_head_0", "singleton_mid_1", "singleton_tail_2"):
        si = idx_map[s_nm]
        assert twin[si] == si

    def _make_exam_stub(*, reexam_include_mirror: bool = True, legacy_idx_shard: bool = False) -> G1CudaFullLibraryExam:
        ex_obj = object.__new__(G1CudaFullLibraryExam)
        ex_obj.device = dev
        ex_obj.lib = SimpleNamespace(
            device=dev,
            n_clips=n_clips,
            n_bins=n_clips * 2,
            names=names,
            starts_i32=torch.zeros((n_clips,), dtype=torch.int32, device=dev),
        )
        ex_obj.incremental = True
        ex_obj.near_thresh = 0.35
        ex_obj.rot_period = 8
        ex_obj.first_frac = 0.25
        ex_obj.first_k_slices = 4
        ex_obj.reexam_include_mirror = reexam_include_mirror
        ex_obj.legacy_idx_shard = legacy_idx_shard
        ex_obj.exam_round = 0
        ex_obj.clip_danger_ratio = torch.full((n_clips,), -1.0, dtype=torch.float32, device=dev)
        ex_obj.clip_seen = torch.zeros((n_clips,), dtype=torch.bool, device=dev)
        ex_obj._clip_group_id = None
        ex_obj._clip_twin = None
        return ex_obj

    # 1. Fixed mode with reexam_include_mirror=True
    ex = _make_exam_stub(reexam_include_mirror=True, legacy_idx_shard=False)
    covered: set[int] = set()
    sum_round_sweeps = 0
    for r in range(4):
        todo, is_inc = ex.select_clips_for_round(r)
        assert is_inc == (r > 0)
        t_set = set(todo.cpu().tolist())
        # Zero split mirror pairs in EVERY round (both base slice and re-examined dangerous pairs)!
        for a, b in real_pairs:
            assert (a in t_set) == (b in t_set), f"Round {r} split mirror pair ({names[a]}, {names[b]})!"
        if r == 0:
            # Flag ONLY one side of a pair from round 0 (flip_360 or distant_clip_A or first pair in round 0)
            r0_pair = next((a, b) for a, b in real_pairs if a in t_set)
            ex.clip_danger_ratio[r0_pair[0]] = 0.90  # only side a flagged!
            flagged_a, flagged_b = r0_pair
        else:
            # With reexam_include_mirror=True, BOTH flagged_a AND its mirror twin flagged_b are re-examined!
            assert flagged_a in t_set and flagged_b in t_set
        ex.clip_seen[todo] = True
        sum_round_sweeps += len(t_set)
        covered.update(t_set)
        assert int(ex.clip_seen.sum().item()) == len(covered)
    assert covered == set(range(n_clips))
    assert sum_round_sweeps > n_clips  # overlap proves naive sum != cumulative unique coverage!

    # 2. Fixed mode with reexam_include_mirror=False: flagging ONLY side a does NOT force twin b into round 1!
    ex_nomir = _make_exam_stub(reexam_include_mirror=False, legacy_idx_shard=False)
    todo0, _ = ex_nomir.select_clips_for_round(0)
    t0_set = set(todo0.cpu().tolist())
    r0_pair = next((a, b) for a, b in real_pairs if a in t0_set)
    ex_nomir.clip_danger_ratio[r0_pair[0]] = 0.90
    ex_nomir.clip_seen[todo0] = True
    todo1, _ = ex_nomir.select_clips_for_round(1)
    t1_set = set(todo1.cpu().tolist())
    assert r0_pair[0] in t1_set and r0_pair[1] not in t1_set

    # 3. Legacy fallback explicitly reproduces 6290208 splitting behavior
    ex_leg = _make_exam_stub(reexam_include_mirror=False, legacy_idx_shard=True)
    todo_leg0, _ = ex_leg.select_clips_for_round(0)
    leg0_set = set(todo_leg0.cpu().tolist())
    assert idx_map["flip_360_001__A415"] in leg0_set and idx_map["flip_360_001__A415_M"] not in leg0_set


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_issue4_fix42_swept_mask_and_optin_so3_ori_bad_tracking() -> None:
    """Fix 4.2: Unswept clips & unselected top-k falls NEVER graduate; opt-in SO(3) >57 deg flags review even in rf_only."""
    dev = torch.device("cuda:0")
    n_clips = 8
    n_bins = 16
    bin_clip = torch.arange(n_bins, dtype=torch.int32, device=dev) // 2

    def _make_curr_stub(real_falls_only: bool, top_k: int = 0) -> BonesFailureCurriculum:
        curr = object.__new__(BonesFailureCurriculum)
        curr.device = dev
        curr.n_clips = n_clips
        curr.n_bins = n_bins
        curr.exam_count = 0
        curr.real_falls_only = real_falls_only
        curr.stage2_real_falls_only = real_falls_only
        curr.in_stage2 = real_falls_only
        curr.real_fall_top_k = top_k
        curr.real_fall_fallback_top_k = 4
        curr.real_fall_mirror_twins = False
        curr.rv_levels = 2
        curr.review_recent = 3
        curr.recent_flags = []
        curr.nonempty = torch.ones((n_bins,), dtype=torch.bool, device=dev)
        curr.bin_clip = bin_clip
        curr.bin_start = torch.arange(n_bins, dtype=torch.int32, device=dev) * 50
        curr.bin_valid_len = torch.full((n_bins,), 50, dtype=torch.int32, device=dev)
        curr.mirror_bin = torch.arange(n_bins, dtype=torch.int64, device=dev)
        curr.mirror_has = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
        curr.failures = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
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
        return curr

    # --- Test A: Late branch (`real_falls_only=True`, `top_k=1`) ---
    # Clip 0: unswept (clean-looking risk=0) -> MUST STAY in review pool + keep historical fail_frame!
    # Clip 1: swept & clean -> MUST EXIT review pool!
    # Clip 2: swept & real fall (highest score -> selected in top-k=1) -> MUST STAY!
    # Clip 3: swept & real fall (lower score -> UNSELECTED outside top-k=1!) -> MUST STILL STAY!
    # Clip 4: swept, zero height/tilt error (risk=0.05), BUT SO(3) ori_bad_steps=37 > 10 -> MUST STAY when track_ori_bad=True!
    curr_late = _make_curr_stub(real_falls_only=True, top_k=1)
    for c in (0, 1, 2, 3, 4):
        curr_late.rv_member[2 * c] = True
        curr_late.rv_level[2 * c] = 2.0  # meets graduation threshold!
    curr_late.clip_fail_frame[0] = 42  # historical fail frame on unswept clip 0

    bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    clip_risk = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.05, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    clip_body = torch.tensor([0.0, 0.0, 0.50, 0.10, 0.01, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    peak_frame = curr_late.lib.starts_i32 + 10
    swept = torch.tensor([False, True, True, True, True, False, False, False], dtype=torch.bool, device=dev)
    ori_bad = torch.tensor([0, 0, 0, 0, 37, 0, 0, 0], dtype=torch.int32, device=dev)

    st = curr_late.observe_exam(
        bin_peak,
        clip_risk,
        clip_body,
        peak_frame,
        swept_this_round=swept,
        clip_ori_bad_steps=ori_bad,
        ori_bad_thresh=10,
        track_ori_bad=True,
    )
    assert st["n_graduated"] == 1
    assert st["n_ori_bad_clips"] == 1
    assert bool(curr_late.rv_member[0].item()) is True, "Unswept clip 0 must NOT graduate!"
    assert int(curr_late.clip_fail_frame[0].item()) == 42, "Unswept clip 0 must keep historical fail_frame!"
    assert bool(curr_late.rv_member[2].item()) is False, "Swept clean clip 1 MUST graduate!"
    assert bool(curr_late.rv_member[4].item()) is True, "Selected real-fall clip 2 must NOT graduate!"
    assert bool(curr_late.rv_member[6].item()) is True, "Unselected real-fall clip 3 outside top-k must NOT graduate!"
    assert bool(curr_late.rv_member[8].item()) is True, "SO(3)-failing clip 4 must stay in review even in real_falls_only!"
    assert bool(curr_late.exam_real_fall_flag[8].item()) is True, "SO(3)-failing clip 4 must be active in rf_flag!"

    # --- Test B: Early branch (`real_falls_only=False`) also blocks unswept clips from exiting ---
    curr_early = _make_curr_stub(real_falls_only=False)
    for c in (0, 1):
        curr_early.rv_member[2 * c] = True
        curr_early.rv_level[2 * c] = 2.0
    st_e = curr_early.observe_exam(
        bin_peak,
        torch.zeros((n_clips,), dtype=torch.float32, device=dev),
        torch.zeros((n_clips,), dtype=torch.float32, device=dev),
        peak_frame,
        swept_this_round=torch.tensor([False, True, False, False, False, False, False, False], dtype=torch.bool, device=dev),
        clip_ori_bad_steps=ori_bad,
        track_ori_bad=False,  # opt-in default False ignores ori_bad!
    )
    assert st_e["n_ori_bad_clips"] == 0
    assert st_e["n_graduated"] == 1
    assert bool(curr_early.rv_member[0].item()) is True, "Early branch: unswept clip 0 must NOT graduate!"
    assert bool(curr_early.rv_member[2].item()) is False, "Early branch: swept clean clip 1 MUST graduate!"

    # --- Test C: Real GPU Triton exam bookkeeping + collect kernels detect yaw-flipped (>57 deg) SO(3) exceedance ---
    W = 2
    step_idx_t = torch.zeros((1,), dtype=torch.int32, device=dev)
    q_n = torch.zeros((W, 36), dtype=torch.float32, device=dev)
    q_n[:, 2] = 0.78
    # Slot 0: 180 deg yaw flip (qx=0, qy=0, qz=1, qw=0) vs ref (0, 0, 0, 1) -> dz=0, dtilt=0, SO(3) err = 180 deg!
    q_n[0, 5] = 1.0
    # Slot 1: exact identity match (0, 0, 0, 1) -> 0 deg error!
    q_n[1, 6] = 1.0
    ref_qp = torch.zeros((W, 36), dtype=torch.float32, device=dev)
    ref_qp[:, 2] = 0.78
    ref_qp[:, 6] = 1.0
    v_n = torch.zeros((W, 35), dtype=torch.float32, device=dev)
    ws_n = torch.zeros((W, 35), dtype=torch.float32, device=dev)
    a_nm = torch.zeros((W, 29), dtype=torch.float32, device=dev)
    xpos_n = torch.zeros((W, 32, 3), dtype=torch.float32, device=dev)
    prop_n = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    anc_n = torch.zeros((W, 9), dtype=torch.float32, device=dev)
    gl_n = torch.zeros((W, 68), dtype=torch.float32, device=dev)
    ref_bp = torch.zeros((W, 14, 3), dtype=torch.float32, device=dev)
    bm_lids = torch.arange(14, dtype=torch.int32, device=dev)
    f_cur = torch.tensor([0, 100], dtype=torch.int32, device=dev)
    f_next = torch.tensor([1, 101], dtype=torch.int32, device=dev)
    end_cur = torch.tensor([99, 199], dtype=torch.int32, device=dev)
    slot_clip = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    q_cur = q_n.clone()
    v_cur = v_n.clone()
    ws_cur = ws_n.clone()
    pa_cur = a_nm.clone()
    aobs_dim = 2 * 93 + 6 + 68
    aobs_buf = torch.zeros((W, aobs_dim), dtype=torch.float32, device=dev)
    speak = torch.zeros((W,), dtype=torch.float32, device=dev)
    sdanger = torch.zeros((W,), dtype=torch.float32, device=dev)
    sbody = torch.zeros((W,), dtype=torch.float32, device=dev)
    spf = torch.zeros((W,), dtype=torch.int64, device=dev)
    sff = torch.full((W,), -1, dtype=torch.int32, device=dev)
    sori = torch.zeros((W,), dtype=torch.int32, device=dev)
    done = torch.zeros((W,), dtype=torch.bool, device=dev)
    active = torch.ones((W,), dtype=torch.bool, device=dev)
    clip_id_f = torch.cat([torch.zeros((100,), dtype=torch.int32, device=dev), torch.ones((100,), dtype=torch.int32, device=dev)])
    starts_c = torch.tensor([0, 100], dtype=torch.int32, device=dev)
    cboff = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    bin_peak_ws = torch.zeros((4,), dtype=torch.float32, device=dev)
    cap_bin = torch.full((W,), -1, dtype=torch.int32, device=dev)
    carry_win = torch.full((16,), -1, dtype=torch.int32, device=dev)
    d_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
    d_f16 = torch.zeros((1,), dtype=torch.float16, device=dev)
    d_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
    d_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
    d_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)

    for step_i in range(15):
        step_idx_t.fill_(step_i)
        f_cur.copy_(torch.tensor([step_i, 100 + step_i], dtype=torch.int32, device=dev))
        f_next.copy_(torch.tensor([step_i + 1, 101 + step_i], dtype=torch.int32, device=dev))
        _exam_step_bookkeeping_kernel[(W,)](
            step_idx_t, q_n, v_n, ws_n, a_nm, xpos_n, prop_n, anc_n, gl_n, ref_qp, ref_bp, bm_lids,
            f_cur, f_next, end_cur, slot_clip, q_cur, v_cur, ws_cur, pa_cur, aobs_buf,
            speak, sdanger, sbody, spf, sff, sori, done.view(torch.uint8), active.view(torch.uint8),
            clip_id_f, starts_c, cboff, bin_peak_ws.view(torch.int32),
            cap_bin, carry_win,
            d_f32, d_f32, d_f32, d_i32, d_i32, d_u8, d_f16,
            d_i64, d_i32, d_i64, d_i32, d_f32, d_f32, d_f32, d_i32, d_i32, d_u8, d_u8, d_f16,
            d_i32, d_i32, d_i32, 0.0, 5, 25,
            H_HIST=2, HIST_DIM=93, OBS_ORI_HIST=0, GOAL_DIM=68, AOBS_DIM=aobs_dim,
            ANC_STRIDE=9, BODY_EVERY=4, CK_STRIDE=5, CK_SLOTS=2, BIN_SIZE_C=50,
            CARRY_MASK=15, EASY_CAP=1, HARD_CAP=1, HAS_CARRY=0, HAS_ORACLE=0, USE_ORACLE_HIST=0,
            COPY_GOAL=1, TRACK_ORI_BAD=1, COS_HALF_ORI=float(COS_HALF_STRICT_ORI), BLOCK_G=128, num_warps=4,
        )

    assert float(speak[0].item()) == 0.0 and int(sff[0].item()) == -1, "180-deg yaw flip has zero height/tilt error"
    assert int(sori[0].item()) == 15, f"Expected 15 SO(3) exceedance steps on yaw-flipped slot 0, got {int(sori[0].item())}"
    assert int(sori[1].item()) == 0, f"Expected 0 SO(3) exceedance steps on aligned slot 1, got {int(sori[1].item())}"

    clip_risk_out = torch.zeros((2,), dtype=torch.float32, device=dev)
    clip_dang_out = torch.zeros((2,), dtype=torch.float32, device=dev)
    clip_body_out = torch.zeros((2,), dtype=torch.float32, device=dev)
    ff_min_out = torch.full((2,), 2_000_000_000, dtype=torch.int32, device=dev)
    clip_ori_out = torch.zeros((2,), dtype=torch.int32, device=dev)
    _exam_collect_fin_kernel[(1,)](
        torch.tensor([0, 1], dtype=torch.int64, device=dev),
        slot_clip, speak, sdanger, sbody, sff, sori,
        clip_risk_out.view(torch.int32), clip_dang_out.view(torch.int32), clip_body_out.view(torch.int32),
        ff_min_out, clip_ori_out, 2, TRACK_ORI_BAD=1, BLOCK=256, num_warps=4,
    )
    assert int(clip_ori_out[0].item()) == 15 and int(clip_ori_out[1].item()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_issue4_fix61_tier1_cache_precedence_and_strict_order_validation(tmp_path: Path) -> None:
    """Fix 6.1: Explicit --tier1-tables precedence, same-count reordered table/cache rejection, & launcher guards."""
    dev = torch.device("cuda:0")
    names = [f"motion_{i:02d}{s}" for i in range(6) for s in ("", "_M")]
    pt_path = _make_synthetic_bones_pt(tmp_path / "bones.pt", names_override=names, clip_len=60)
    mmap_dir = export_bones_mmap_dir(pt_path, tmp_path / "mmap")
    lib_mm = BonesMotionLibGPU(mmap_dir, device=dev, async_ref_h2d=False)

    # 1. Explicit --tier1-tables MUST NEVER be overwritten by mmap_dir/tier1_tables.pt!
    cached_t1 = _make_synthetic_tier1_pt(mmap_dir / "tier1_tables.pt", names)
    explicit_t1 = _make_synthetic_tier1_pt(tmp_path / "explicit_tier1.pt", names)
    resolved = resolve_tier1_tables_path(str(explicit_t1), mmap_dir, shares_active=True)
    assert Path(resolved).resolve() == explicit_t1.resolve()

    # Auto-resolve kicks in ONLY when explicit_arg is omitted & shares_active=True
    assert Path(resolve_tier1_tables_path(None, mmap_dir, shares_active=True)).resolve() == cached_t1.resolve()
    # Explicit nonexistent path fails fast with FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve_tier1_tables_path(str(tmp_path / "does_not_exist.pt"), mmap_dir, shares_active=True)
    # Omitted path with shares_active=True and no cached file fails fast with ValueError
    empty_dir = tmp_path / "empty_mmap"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        resolve_tier1_tables_path(None, empty_dir, shares_active=True)

    # 2. Valid Tier-1 loads cleanly; same-count REORDERED Tier-1 raises ValueError!
    curr_ok = BonesFailureCurriculum(
        lib_mm, num_envs=32, max_episode_steps=100, seed=0,
        tier1_tables_pt=str(explicit_t1), tier1_moments_share=0.30,
    )
    assert curr_ok.has_tier1 is True

    reordered_names = list(names)
    reordered_names[0], reordered_names[1] = reordered_names[1], reordered_names[0]
    assert len(reordered_names) == len(names)
    reordered_t1 = _make_synthetic_tier1_pt(tmp_path / "reordered_tier1.pt", reordered_names)
    with pytest.raises(ValueError, match="names_sha256 mismatch"):
        BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=str(reordered_t1), tier1_moments_share=0.30,
        )

    # Missing Tier-1 file fails fast; omitted Tier-1 with positive share fails fast!
    with pytest.raises(FileNotFoundError):
        BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=str(tmp_path / "missing_t1.pt"), tier1_moments_share=0.30,
        )
    with pytest.raises(ValueError, match="tier1_tables_pt was not provided"):
        BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=None, tier1_moments_share=0.30,
        )

    # Legacy newline SHA still loads with explicit DeprecationWarning (while reordered legacy SHA fails!)
    leg_no_nl, _ = compute_legacy_names_sha256(names)
    legacy_t1 = _make_synthetic_tier1_pt(tmp_path / "legacy_tier1.pt", names, sha_override=leg_no_nl)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        curr_leg = BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=str(legacy_t1), tier1_moments_share=0.30,
        )
        assert curr_leg.has_tier1 is True
        assert any(issubclass(w.category, DeprecationWarning) for w in wrec)

    # 3. Stale / reordered curr_cache MUST fail fast (never silently rebuild!)
    cc_path = save_curriculum_cache(lib_mm, tmp_path / "curr_cache_stale.pt", seed=0, clusters=1024, iters=12)
    cc_data = torch.load(cc_path, map_location="cpu", weights_only=False)
    cc_data["names_sha256"] = compute_names_sha256(reordered_names)
    torch.save(cc_data, cc_path)
    with pytest.raises(ValueError, match="names_sha256 mismatch"):
        BonesFailureCurriculum(lib_mm, num_envs=32, max_episode_steps=100, seed=0, curriculum_cache_pt=str(cc_path))
    with pytest.raises(FileNotFoundError):
        BonesFailureCurriculum(lib_mm, num_envs=32, max_episode_steps=100, seed=0, curriculum_cache_pt=str(tmp_path / "no_cc.pt"))

    # 4. prepare_v31_fast_cache: fails without tier1 unless --allow-no-tier1, rejects reordered table, cleans stale table!
    prep_out = tmp_path / "prep_cache"
    with pytest.raises(FileNotFoundError):
        prepare_fast_cache(pt_path, prep_out, tier1_tables=None, allow_no_tier1=False, seeds=[0], device="cuda:0")
    with pytest.raises(ValueError, match="names_sha256 mismatch"):
        prepare_fast_cache(pt_path, prep_out, tier1_tables=reordered_t1, allow_no_tier1=False, seeds=[0], device="cuda:0")
    prepare_fast_cache(pt_path, prep_out, tier1_tables=explicit_t1, allow_no_tier1=False, seeds=[0], device="cuda:0")
    assert (prep_out / "tier1_tables.pt").is_file()
    prepare_fast_cache(pt_path, prep_out, tier1_tables=None, allow_no_tier1=True, seeds=[0], device="cuda:0")
    assert not (prep_out / "tier1_tables.pt").is_file(), "--allow-no-tier1 must remove stale tier1_tables.pt!"

    # 5. Launchers fail fast when BONES_PT is passed without TIER1_TABLES (and without ALLOW_NO_TIER1=1)
    for script_rel in ("configs/run_mimicduo_v31_champ.sh", "configs/run_mimicduo_v31_da_sprint.sh"):
        env = dict(os.environ)
        env.pop("MMAP_DIR", None)
        env.pop("TIER1_TABLES", None)
        env.pop("ALLOW_NO_TIER1", None)
        env["BONES_PT"] = str(pt_path)
        env["OUT_DIR"] = str(tmp_path / "launcher_out")
        res = subprocess.run(["bash", str(GSAC_ROOT / script_rel)], env=env, capture_output=True, text=True)
        assert res.returncode == 2 and "TIER1_TABLES is required" in res.stderr, (
            f"{script_rel} should fail fast without TIER1_TABLES: rc={res.returncode}, stderr={res.stderr}"
        )


def test_issue4_fix62_push_perturbation_paired_invariance() -> None:
    """Fix 6.2: Stateless per-(seed, clip_id, push_idx, profile) push table is bit-exact across num_envs, order, & early terms."""
    num_clips = 24
    clip_lens = [300 + (i % 5) * 125 for i in range(num_clips)]  # 2..6 pushes per clip
    push_every = 125
    max_pushes = max(clip_lens) // push_every + 1

    dv_t, dw_t, sha1 = generate_clip_push_table(
        num_clips, max_pushes, seed=42, profile_name="strong_push", lin_mag=1.0, ang_mag=2.0
    )
    dv_t2, dw_t2, sha2 = generate_clip_push_table(
        num_clips, max_pushes, seed=42, profile_name="strong_push", lin_mag=1.0, ang_mag=2.0
    )
    assert sha1 == sha2 and torch.equal(dv_t, dv_t2) and torch.equal(dw_t, dw_t2)
    assert dv_t.abs().max().item() <= 1.0 + 1e-6 and dw_t.abs().max().item() <= 2.0 + 1e-6

    # Distinct seed or profile produces distinct hash & impulses
    _, _, sha_other_seed = generate_clip_push_table(
        num_clips, max_pushes, seed=43, profile_name="strong_push", lin_mag=1.0, ang_mag=2.0
    )
    _, _, sha_light = generate_clip_push_table(
        num_clips, max_pushes, seed=42, profile_name="light_push", lin_mag=0.5, ang_mag=1.0
    )
    assert sha_other_seed != sha1 and sha_light != sha1

    def _simulate_schedule(num_envs: int, clip_order: list[int], early_term_at: dict[int, int]) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
        assigned = torch.tensor(clip_order[:num_envs], dtype=torch.long)
        ep_step = torch.zeros((num_envs,), dtype=torch.long)
        nxt = num_envs
        recorded: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        while True:
            active = assigned >= 0
            if not bool(active.any().item()):
                break
            due = active & (ep_step > 0) & ((ep_step % push_every) == 0)
            if bool(due.any().item()):
                due_ids = due.nonzero(as_tuple=False).flatten()
                dv, dw = lookup_clip_push(dv_t, dw_t, assigned[due_ids], ep_step[due_ids], push_every)
                for k_i, env_i in enumerate(due_ids.tolist()):
                    cid = int(assigned[env_i].item())
                    st_i = int(ep_step[env_i].item())
                    recorded[(cid, st_i)] = (dv[k_i].clone(), dw[k_i].clone())
            ep_step += active.long()
            for env_i in range(num_envs):
                cid = int(assigned[env_i].item())
                if cid < 0:
                    continue
                lim = min(clip_lens[cid] - 1, early_term_at.get(cid, clip_lens[cid] - 1))
                if int(ep_step[env_i].item()) >= lim:
                    if nxt < len(clip_order):
                        assigned[env_i] = clip_order[nxt]
                        ep_step[env_i] = 0
                        nxt += 1
                    else:
                        assigned[env_i] = -1
                        ep_step[env_i] = 0
        return recorded

    # Run A: num_envs=4, ascending order, full episodes
    rec_a = _simulate_schedule(4, list(range(num_clips)), {})
    # Run B: num_envs=16, reversed + interleaved order, half the clips terminate early at varied steps!
    order_b = list(reversed(range(num_clips)))
    early_b = {c: 150 + (c % 3) * 100 for c in range(0, num_clips, 2)}
    rec_b = _simulate_schedule(16, order_b, early_b)

    shared_keys = set(rec_a.keys()) & set(rec_b.keys())
    assert len(shared_keys) >= 24, f"Expected >= 24 shared (clip_id, step) push events, got {len(shared_keys)}"
    for key in shared_keys:
        assert torch.equal(rec_a[key][0], rec_b[key][0]), f"dv mismatch at {key}"
        assert torch.equal(rec_a[key][1], rec_b[key][1]), f"dw mismatch at {key}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v31_cut2_exam_stratified_first_frac_and_sym_fp8_exam_actor_parity(tmp_path: Path) -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(0)

    # 1. Verify stratified first_frac=0.25 covers 100% of clips in 4 rounds, keeps mirror twins paired,
    #    and always re-examines borderline/failing clips!
    names = [f"c_{i:03d}{s}" for i in range(80) for s in ("", "_M")]

    class _DummyLib:
        device = dev
        n_clips = 160
        n_bins = 320
        starts_i32 = torch.zeros((160,), dtype=torch.int32, device=dev)

    _DummyLib.names = names  # type: ignore[attr-defined]

    ex_obj = object.__new__(G1CudaFullLibraryExam)
    ex_obj.device = dev
    ex_obj.lib = _DummyLib()
    ex_obj.incremental = True
    ex_obj.near_thresh = 0.35
    ex_obj.rot_period = 8
    ex_obj.first_frac = 0.25
    ex_obj.first_k_slices = 4
    ex_obj.reexam_include_mirror = True
    ex_obj.legacy_idx_shard = False
    ex_obj.exam_round = 0
    ex_obj.clip_danger_ratio = torch.full((160,), -1.0, dtype=torch.float32, device=dev)
    ex_obj.clip_seen = torch.zeros((160,), dtype=torch.bool, device=dev)
    ex_obj._clip_group_id = None
    ex_obj._clip_twin = None

    covered = set()
    for r in range(4):
        todo, is_inc = ex_obj.select_clips_for_round(r)
        assert is_inc == (r > 0)
        t_list = todo.cpu().tolist()
        if r == 0:
            assert len(t_list) == 40
            for idx in t_list:
                assert (idx ^ 1) in t_list
            ex_obj.clip_danger_ratio[0] = 0.80
        else:
            assert 0 in t_list and 1 in t_list, f"Borderline clip 0 and its mirror twin 1 must be re-examined on round {r}"
        ex_obj.clip_seen[todo] = True
        covered.update(t_list)
    assert len(covered) == 160 and bool(ex_obj.clip_seen.all().item())
    # Round 4 transitions cleanly to rot_period=8 (20 clips + dangerous pair (0, 1))
    todo4, is_inc4 = ex_obj.select_clips_for_round(4)
    assert is_inc4 and 0 in todo4.cpu().tolist() and 1 in todo4.cpu().tolist() and int(todo4.numel()) < 40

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

    # Section 5.1 observability check: FlatParamPack.current_lr() matches GPU lr_cur_t after step!
    fa_bf.pack.step(do_renorm=False, do_polyak=False)
    torch.cuda.synchronize(dev)
    assert abs(fa_bf.pack.current_lr() - float(fa_bf.pack.lr_cur_t[0].item())) < 1e-9


def test_v31_cut3_cli_defaults_backwards_compatible() -> None:
    args = build_parser().parse_args(["--out", "/tmp/test_v31_cli"])
    assert args.bones_mmap_dir is None
    assert args.curriculum_cache == ""
    assert args.exam_first_frac == 1.0
    assert args.exam_reexam_mirror is True
    assert args.exam_legacy_idx_shard is False
    assert args.exam_track_ori_bad is False
    assert args.exam_ori_bad_thresh == 10
    assert args.exam_fp8 is False
    assert args.actor_rollout_fp8 is False
    assert args.mid_horizon == 0
    assert args.mid_switch_iter == 0
    assert args.early_v_updates == 0
    assert args.mid_v_updates == 0
