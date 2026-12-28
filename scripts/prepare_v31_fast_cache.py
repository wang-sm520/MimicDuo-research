#!/usr/bin/env python3
"""Prepare MimicDuo v3.1 zero-copy mmap dataset + precomputed curriculum caches in /dev/shm.

Creates:
  <out_dir>/ref.bin              (exact raw fp16 (N_frames, 71) bytes)
  <out_dir>/meta.pt              (names, starts, lengths, n_frames, n_clips, canonical compact-JSON names_sha256)
  <out_dir>/curr_cache_seed{s}.pt (bit-exact clusters + mirror maps for each requested seed)
  <out_dir>/tier1_tables.pt      (validated local copy of tier1_tables; required unless --allow-no-tier1 is passed)

Works cleanly from repo root via either:
  python3 scripts/prepare_v31_fast_cache.py ...
  python3 -m scripts.prepare_v31_fast_cache ...
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from gsac.bones_curriculum import save_curriculum_cache
from nablamimic_pt.bones_motion import BonesMotionLibGPU, export_bones_mmap_dir, verify_names_sha256


def prepare_fast_cache(
    bones_pt: str | Path,
    out_dir: str | Path,
    *,
    tier1_tables: str | Path | None = None,
    allow_no_tier1: bool = False,
    seeds: list[int] = [0, 1, 2],
    device: str = "cuda:0",
    verify: bool = True,
) -> Path:
    out_path = Path(out_dir).resolve()
    dst_t1 = out_path / "tier1_tables.pt"

    src_t1: Path | None = None
    if allow_no_tier1:
        if dst_t1.is_file():
            dst_t1.unlink()
            print(f"[prepare_v31] WARNING: --allow-no-tier1 set (ablation mode); removed stale {dst_t1}", flush=True)
        else:
            print("[prepare_v31] WARNING: --allow-no-tier1 set (ablation mode); skipping tier1_tables.pt", flush=True)
    else:
        if not tier1_tables:
            raise FileNotFoundError(
                "Missing --tier1-tables! Exact MimicDuo v3.1 parity requires validated Tier-1 tables "
                "(pass --tier1-tables <path>, or pass --allow-no-tier1 for an explicit no-Tier-1 ablation)."
            )
        src_t1 = Path(tier1_tables).resolve()
        if not src_t1.is_file():
            raise FileNotFoundError(
                f"Tier-1 tables file not found: {src_t1} "
                "(build via scripts/build_tier1_tables_from_xmimic.py or pass --allow-no-tier1 for ablation)."
            )

    t0 = time.perf_counter()
    if (out_path / "ref.bin").is_file() and (out_path / "meta.pt").is_file():
        print(f"[prepare_v31] reusing existing mmap dir {out_path}", flush=True)
    else:
        print(f"[prepare_v31] exporting {bones_pt} -> {out_path} ...", flush=True)
        export_bones_mmap_dir(bones_pt, out_path)
        print(f"[prepare_v31] exported ref.bin + meta.pt in {time.perf_counter() - t0:.2f}s", flush=True)

    t1 = time.perf_counter()
    lib = BonesMotionLibGPU(out_path, device=device, async_ref_h2d=True)
    lib.wait_ref_ready()
    print(
        f"[prepare_v31] loaded BonesMotionLibGPU from mmap dir in {time.perf_counter() - t1:.2f}s "
        f"(clips={lib.n_clips:,}, bins={lib.n_bins:,}, sha={lib.names_sha256[:12]})",
        flush=True,
    )

    if src_t1 is not None:
        t1_pack = torch.load(str(src_t1), map_location="cpu", weights_only=False)
        t1_n_clips = int(t1_pack.get("n_clips", -1))
        if t1_n_clips != lib.n_clips:
            raise ValueError(f"Tier-1 tables n_clips={t1_n_clips} != catalog n_clips={lib.n_clips} ({src_t1})")
        verify_names_sha256(
            t1_pack.get("names_sha256") or t1_pack.get("motion_names_sha256"),
            lib.names,
            label=str(src_t1),
            expected_sha=lib.names_sha256,
        )
        if src_t1 != dst_t1:
            tmp_t1 = out_path / "tier1_tables.pt.tmp"
            shutil.copy2(src_t1, tmp_t1)
            tmp_t1.replace(dst_t1)
            print(f"[prepare_v31] validated & copied tier1_tables.pt -> {dst_t1}", flush=True)

    for s in seeds:
        ts = time.perf_counter()
        cp = save_curriculum_cache(lib, out_path / f"curr_cache_seed{s}.pt", seed=s, clusters=1024, iters=12)
        print(f"[prepare_v31] saved {cp.name} in {time.perf_counter() - ts:.2f}s", flush=True)

    if verify:
        pack = torch.load(bones_pt, map_location="cpu", weights_only=True, mmap=True)
        ref_orig = pack["ref"]
        assert lib.ref.shape == ref_orig.shape and lib.ref.dtype == ref_orig.dtype
        n_check = min(10000, lib.n_frames)
        for sl in (
            slice(0, n_check),
            slice(max(0, lib.n_frames // 2 - n_check // 2), min(lib.n_frames, lib.n_frames // 2 + n_check // 2)),
            slice(max(0, lib.n_frames - n_check), lib.n_frames),
        ):
            assert torch.equal(lib.ref[sl].cpu(), ref_orig[sl]), f"Mismatch on slice {sl}"
        print("[prepare_v31] BIT-EXACT VERIFICATION PASSED!", flush=True)

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bones-pt", required=True, help="Path to bones_seed_paper_129514_compact.pt")
    ap.add_argument("--tier1-tables", default="", help="Path to bones_seed_129514_tier1_tables.pt (required unless --allow-no-tier1)")
    ap.add_argument(
        "--allow-no-tier1",
        action="store_true",
        default=False,
        help="Explicitly allow building a fast cache without tier1_tables.pt (ablation mode; removes any stale tier1_tables.pt)",
    )
    ap.add_argument("--out-dir", default="/dev/shm/mimicduo_bones_v31_cache")
    ap.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds to precompute curriculum caches for")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verify", dest="verify", action="store_true", default=True)
    ap.add_argument("--no-verify", dest="verify", action="store_false")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    prepare_fast_cache(
        args.bones_pt,
        args.out_dir,
        tier1_tables=(args.tier1_tables or None),
        allow_no_tier1=bool(args.allow_no_tier1),
        seeds=seeds,
        device=args.device,
        verify=bool(args.verify),
    )


if __name__ == "__main__":
    main()
