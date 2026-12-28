#!/usr/bin/env python3
"""Pre-warm ALL MimicDuo v3.1 Triton kernels (Training H=12/16/18/24, vU=2/3, Exam Sym-BF16 + optional Sym-FP8).

Eliminates the +8.4s cold Triton compile tax on Exam #1 of the first seed!
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--gsac-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--bones-mmap-dir", required=True, help="Zero-copy mmap cache dir built by prepare_v31_fast_cache.py")
    ap.add_argument("--triton-cache", default="/tmp/mimicduo_triton_v31")
    ap.add_argument("--out-dir", default="/tmp/mimicduo_v31_warmup_run")
    ap.add_argument("--exam-width", type=int, default=16384)
    ap.add_argument("--exam-fp8", action="store_true", default=False)
    args = ap.parse_args()

    gsac_root = Path(args.gsac_root).resolve()
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["TRITON_CACHE_DIR"] = args.triton_cache
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{args.triton_cache}_inductor"
    env["PYTHONPATH"] = str(gsac_root)
    env["PYTHONUNBUFFERED"] = "1"
    Path(args.triton_cache).mkdir(parents=True, exist_ok=True)

    tier1_path = Path(args.bones_mmap_dir) / "tier1_tables.pt"
    tier1_args = (
        ["--tier1-tables", str(tier1_path), "--tier1-moments-share", "0.30", "--tier1-postures-share", "0.15"]
        if tier1_path.is_file()
        else []
    )

    base = [
        args.python, "-m", "gsac.sapo_train",
        "--seed", "0", "--device", "cuda:0",
        "--bones-mmap-dir", args.bones_mmap_dir,
        "--clips", "all", "--mode", "graph_overlap",
        "--opt", "normuon", "--muon-steps", "3",
        "--actor-obs-mode", "deployable", "--obs-hist", "10", "--ori-mode", "full6d", "--root-anchor-mode", "pelvis",
        "--sym", "--obs-norm", "--goal-enc-dim", "64", "--goal-enc-hidden", "512,256",
        "--actor-hidden-dims", "2048,1024,512,256", "--goal-offsets", "0,1,2,3,8,16,28,44",
        "--num-envs", "2048",
        "--g1-model", str(gsac_root / "baked" / "g1_supermimic.bin"),
        "--sc-bin", str(gsac_root / "baked" / "g1_capsules_sm.bin"),
        "--g1-dt", "0.005", "--g1-substeps", "4", "--g1-max-iters", "12",
        "--train-floor-friction", "0.3", "--residual-action", "--use-mberr", "--use-carried-states",
        "--sc-leg-weight", "0.78", "--sc-body-weight", "0.102", "--sc-body-floor", "0.0015",
        "--sc-body-margin", "0.008", "--sc-leg-margin", "0.036", "--sc-project-soft-limits", "--sc-soft-limit-ratio", "0.9",
        "--oracle-branch-frac", "0.35", "--oracle-hard-frac", "0.5", "--oracle-hard-frac-end", "0.65",
        "--reset-sampling", "failure_curriculum", "--fail-reset", "0.25", "--def-share", "0.75",
        "--review-share", "0.15", "--review-share-end", "0.30", "--reverse-share", "0.05", "--reverse-share-end", "0.10",
        "--review-capacity", "4096", "--stage2-real-falls-only", "--real-fall-fallback-top-k", "2048",
        "--frontier-share", "0.25", "--frontier-share-end", "0.45", "--frontier-win-frames", "50", "--hard-floor-q", "0.001",
        "--ema-stream-frac", "0.25", "--ema-stream-width", "2048", "--ema-stream-steps", "2", "--ema-stream-burn-in", "10",
        "--ema-stream-start-iter", "5", "--actor-fail-start-iter", "5",
        "--w-action-rate", "-0.10", "--fresh-mode", "at_start_unaliased", "--frame0-align-frac", "0.35",
        "--mid-pa-jitter", "0.35", "--mid-hist-from-ref", "--action-head-beta", "1.0",
        "--v-bound", "--zero-init-critic-head", "--critic-hidden", "384", "--v-batch-size", "4096", "--v-buf-iters", "2",
        "--critic-dist", "hlg", "--num-atoms", "32", "--tau", "0.05",
        "--actor-pi-body", "--pi-skip", "3", "--pi-muon-in", "--pi-white", "0.2", "--pi-white-every", "10", "--pi-white-in-only",
        "--actor-wd", "0.0", "--no-actor-wd-head",
        *tier1_args,
        "--reset-push", "0.25", "--reset-push-size", "1.6", "--reset-push-no-start", "--reset-push-start-iter", "5",
        "--reset-push-init-scale", "0.25", "--reset-push-ramp-iters", "100",
        "--exam-width", str(args.exam_width), "--exam-incremental", "--exam-near-thresh", "0.35", "--exam-rot-period", "8",
        "--exam-first-frac", "0.25", "--exam-start-iter", "12", "--exam-every-iters", "100",
        "--max-wall-s", "0", "--log-every", "20", "--ckpt-every", "0",
    ]

    # Pass 1: 3-stage H=12 -> 16 -> 24 + vU=2->3 + Exam
    t0 = time.perf_counter()
    c1 = base + [
        "--out", f"{args.out_dir}_1",
        "--horizon", "12", "--mid-horizon", "16", "--mid-switch-iter", "14",
        "--stage2-horizon", "24", "--stage2-switch-iter", "18",
        "--early-v-updates", "2", "--v-updates", "3", "--iters", "22",
    ] + (["--exam-fp8"] if args.exam_fp8 else [])
    print("[warmup_v31] Pass 1: H=12->16->24, vU=2->3, Exam#1 @ it=12 ...", flush=True)
    subprocess.run(c1, cwd=str(gsac_root), env=env, check=True)
    print(f"[warmup_v31] Pass 1 done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Pass 2: H=18 + Sym-BF16 Exam
    t1 = time.perf_counter()
    c2 = base + [
        "--out", f"{args.out_dir}_2",
        "--horizon", "18", "--stage2-horizon", "24", "--stage2-switch-iter", "0",
        "--v-updates", "3", "--iters", "15",
    ]
    print("[warmup_v31] Pass 2: H=18 + Sym-BF16 Exam#1 @ it=12 ...", flush=True)
    subprocess.run(c2, cwd=str(gsac_root), env=env, check=True)
    print(f"[warmup_v31] Pass 2 done in {time.perf_counter() - t1:.1f}s (total={time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
