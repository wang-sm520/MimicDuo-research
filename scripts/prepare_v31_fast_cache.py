#!/usr/bin/env python3
"""Prepare MimicDuo v3.1 zero-copy mmap dataset + precomputed curriculum caches (e.g. in /dev/shm).

Creates:
  <out_dir>/ref.bin               (exact raw fp16 (N_frames, 71) bytes)
  <out_dir>/meta.pt               (names, starts, lengths, n_frames, n_clips, names_sha256)
  <out_dir>/curr_cache_seed{s}.pt (bit-exact clusters + mirror maps for each requested seed)
  <out_dir>/tier1_tables.pt       (optional local copy of tier1_tables)
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch

from gsac.bones_curriculum import save_curriculum_cache
from nablamimic_pt.bones_motion import BonesMotionLibGPU, export_bones_mmap_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bones-pt", required=True, help="Path to bones_seed_paper_129514_compact.pt")
    ap.add_argument("--tier1-tables", default="", help="Optional path to bones_seed_129514_tier1_tables.pt")
    ap.add_argument("--out-dir", default="/dev/shm/mimicduo_bones_v31_cache")
    ap.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds to precompute curriculum caches for")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--verify", action="store_true", default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    t0 = time.perf_counter()
    if (out_dir / "ref.bin").is_file() and (out_dir / "meta.pt").is_file():
        print(f"[prepare_v31] reusing existing mmap dir {out_dir}", flush=True)
    else:
        print(f"[prepare_v31] exporting {args.bones_pt} -> {out_dir} ...", flush=True)
        export_bones_mmap_dir(args.bones_pt, out_dir)
        print(f"[prepare_v31] exported ref.bin + meta.pt in {time.perf_counter() - t0:.2f}s", flush=True)

    if args.tier1_tables and Path(args.tier1_tables).is_file():
        dst_t1 = out_dir / "tier1_tables.pt"
        if not dst_t1.is_file():
            shutil.copy2(args.tier1_tables, dst_t1)
            print(f"[prepare_v31] copied tier1_tables.pt -> {dst_t1}", flush=True)

    t1 = time.perf_counter()
    lib = BonesMotionLibGPU(out_dir, device=args.device, async_ref_h2d=True)
    lib.wait_ref_ready()
    print(f"[prepare_v31] loaded BonesMotionLibGPU from mmap dir in {time.perf_counter() - t1:.2f}s (clips={lib.n_clips:,}, bins={lib.n_bins:,})", flush=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    for s in seeds:
        ts = time.perf_counter()
        cp = save_curriculum_cache(lib, out_dir / f"curr_cache_seed{s}.pt", seed=s, clusters=1024, iters=12)
        print(f"[prepare_v31] saved {cp.name} in {time.perf_counter() - ts:.2f}s", flush=True)

    if args.verify:
        pack = torch.load(args.bones_pt, map_location="cpu", weights_only=True, mmap=True)
        ref_orig = pack["ref"]
        assert lib.ref.shape == ref_orig.shape and lib.ref.dtype == ref_orig.dtype
        for sl in (slice(0, 10000), slice(lib.n_frames // 2, lib.n_frames // 2 + 10000), slice(lib.n_frames - 10000, lib.n_frames)):
            assert torch.equal(lib.ref[sl].cpu(), ref_orig[sl]), f"Mismatch on slice {sl}"
        print("[prepare_v31] BIT-EXACT VERIFICATION PASSED!", flush=True)


if __name__ == "__main__":
    main()
