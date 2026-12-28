#!/usr/bin/env python3
"""KDA-v4 Formal Interleaved Fresh-Process ABBA Benchmark on Clean Solo RTX 5090 (59:g0).

Measures 4 blocks with 5.0s thermal cooldown between legs and 200ms NVML power/clock/throttle telemetry:
  Block 1 (ABBA: A1->B1->B2->A2): External Startup + Steady-State H=12 (v3.0 GFS/vU3 vs v3.1 fast/vU2)
  Block 2 (ABBA: C1->D1->D2->C2): Steady-State H=24 vU=3 (v3.1 BF16 vs --actor-rollout-fp8 negative ROI)
  Block 3 (ABCCBA: E1->F1->G1->G2->F2->E2): Exam #1 on real Stage-3 ckpt_002800.pt
      (v3.0 DenseBF16 100% vs v3.1 SymBF16 100% vs v3.1 SymBF16 25% stratified)

Configure paths via environment variables (PY_V30, GSAC_V30, BONES_PT_V30, TIER1_V30,
PY_V31, GSAC_V31, MMAP_V31, TIER1_V31, CKPT_2800) and --out-root.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
PY_V30 = os.environ.get("PY_V30", sys.executable)
GSAC_V30 = os.environ.get("GSAC_V30", _REPO_ROOT)
BONES_PT_V30 = os.environ.get("BONES_PT_V30", "/dev/shm/bones_seed_129514_compact.pt")
TIER1_V30 = os.environ.get("TIER1_V30", "data/bones_seed_129514_tier1_tables.pt")
TRITON_V30 = os.environ.get("TRITON_V30", "/tmp/mimicduo_triton_v3")

PY_V31 = os.environ.get("PY_V31", sys.executable)
GSAC_V31 = os.environ.get("GSAC_V31", _REPO_ROOT)
MMAP_V31 = os.environ.get("MMAP_V31", "/dev/shm/mimicduo_bones_v31_cache")
TIER1_V31 = os.environ.get("TIER1_V31", str(Path(MMAP_V31) / "tier1_tables.pt"))
TRITON_V31 = os.environ.get("TRITON_V31", "/tmp/mimicduo_triton_v31")

CKPT_2800 = os.environ.get("CKPT_2800", "")
TDP_W = 575.0


def _check_all_gpus_idle() -> tuple[bool, str]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    return (out == ""), out


def _summarize_nvml(csv_path: Path, t_start_epoch: float | None = None, t_end_epoch: float | None = None) -> dict[str, Any]:
    if not csv_path.is_file():
        return {}
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            if r:
                rows.append({k.strip(): (v.strip() if v is not None else "") for k, v in r.items() if k})
    if not rows:
        return {}
    # Filter steady window: if explicit epochs not given, keep samples where power > 250W (active compute)
    def _parse_f(r: dict[str, str], sub: str) -> float | None:
        for k, v in r.items():
            if sub in k:
                m = re.search(r"[-+]?\d*\.?\d+", v)
                return float(m.group(0)) if m else None
        return None

    active = [r for r in rows if (_parse_f(r, "power.draw") or 0.0) >= 220.0]
    if len(active) >= 4:
        # Trim 1 leading & 1 trailing edge sample
        steady = active[1:-1]
    elif active:
        steady = active
    else:
        steady = rows

    def _fvals(sub: str) -> list[float]:
        out = []
        for r in steady:
            v = _parse_f(r, sub)
            if v is not None:
                out.append(v)
        return out

    def _bvals(sub: str) -> list[bool]:
        out = []
        for r in steady:
            for k, v in r.items():
                if sub in k:
                    out.append(v.lower() == "active")
                    break
        return out

    pwr = _fvals("power.draw")
    util = _fvals("utilization.gpu")
    sm = _fvals("clocks.current.sm")
    temp = _fvals("temperature.gpu")
    sw_cap = _bvals("sw_power_cap")
    hw_th = _bvals("hw_thermal_slowdown")
    return {
        "n_samples_steady": len(steady),
        "util_mean_pct": round(sum(util) / len(util), 2) if util else None,
        "power_mean_w": round(sum(pwr) / len(pwr), 2) if pwr else None,
        "power_max_w": round(max(pwr), 2) if pwr else None,
        "tdp_mean_pct": round(100.0 * (sum(pwr) / len(pwr)) / TDP_W, 2) if pwr else None,
        "sm_mean_mhz": round(sum(sm) / len(sm), 1) if sm else None,
        "temp_max_c": round(max(temp), 1) if temp else None,
        "sw_power_cap_pct": round(100.0 * sum(sw_cap) / len(sw_cap), 1) if sw_cap else None,
        "hw_thermal_pct": round(100.0 * sum(hw_th) / len(hw_th), 1) if hw_th else None,
    }


def _common_train_flags(gsac_dir: str, tier1_pt: str) -> list[str]:
    return [
        "--seed", "0",
        "--device", "cuda:0",
        "--tier1-tables", tier1_pt,
        "--clips", "all",
        "--mode", "graph_overlap",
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
        "--num-envs", "2048",
        "--g1-model", f"{gsac_dir}/baked/g1_supermimic.bin",
        "--g1-dt", "0.005",
        "--g1-substeps", "4",
        "--g1-max-iters", "12",
        "--train-floor-friction", "0.3",
        "--clean-env-share", "0.0",
        "--residual-action",
        "--use-mberr",
        "--use-carried-states",
        "--sc-bin", f"{gsac_dir}/baked/g1_capsules_sm.bin",
        "--sc-body-floor", "0.0015",
        "--sc-body-margin", "0.008",
        "--sc-leg-margin", "0.036",
        "--sc-project-soft-limits",
        "--sc-soft-limit-ratio", "0.9",
        "--sc-leg-weight", "0.78",
        "--sc-body-weight", "0.102",
        "--oracle-branch-frac", "0.35",
        "--oracle-hard-frac", "0.5",
        "--oracle-hard-frac-end", "0.65",
        "--reset-sampling", "failure_curriculum",
        "--fail-reset", "0.25",
        "--def-share", "0.75",
        "--review-share", "0.15",
        "--review-share-end", "0.30",
        "--reverse-share", "0.05",
        "--reverse-share-end", "0.10",
        "--review-capacity", "4096",
        "--stage2-real-falls-only",
        "--real-fall-fallback-top-k", "2048",
        "--exam-width", "16384",
        "--exam-incremental",
        "--exam-near-thresh", "0.35",
        "--exam-rot-period", "8",
        "--exam-start-iter", "2000",
        "--exam-every-iters", "1800",
        "--frontier-share", "0.25",
        "--frontier-share-end", "0.45",
        "--frontier-win-frames", "50",
        "--hard-floor-q", "0.001",
        "--ema-stream-frac", "0.25",
        "--ema-stream-width", "2048",
        "--ema-stream-steps", "2",
        "--ema-stream-burn-in", "150",
        "--w-action-rate", "-0.10",
        "--w-action-acc", "0.0",
        "--fresh-mode", "at_start_unaliased",
        "--frame0-align-frac", "0.35",
        "--mid-pa-jitter", "0.35",
        "--mid-hist-from-ref",
        "--action-head-beta", "1.0",
        "--v-bound",
        "--zero-init-critic-head",
        "--critic-hidden", "384",
        "--v-batch-size", "4096",
        "--v-buf-iters", "2",
        "--tau", "0.05",
        "--critic-dist", "hlg",
        "--num-atoms", "32",
        "--v-updates", "3",
        "--actor-fail-penalty", "0.75",
        "--actor-fail-tau-z", "0.015",
        "--actor-fail-tau-g", "0.03",
        "--actor-pi-body",
        "--pi-skip", "3",
        "--pi-muon-in",
        "--pi-white", "0.2",
        "--pi-white-every", "10",
        "--pi-white-in-only",
        "--actor-wd", "0.0",
        "--no-actor-wd-head",
        "--tier1-moments-share", "0.30",
        "--tier1-moments-late-share", "0.20",
        "--tier1-postures-share", "0.15",
        "--tier1-postures-late-share", "0.10",
        "--tier1-stage2-scale", "1.0",
        "--stage2-ramp-iters", "1400",
        "--stage2-real-falls-thresh", "200",
        "--actor-ema-tau", "0.004",
        "--ema-tau-start", "0.18",
        "--ema-tau-mid", "0.007",
        "--ema-mid-steps", "3200",
        "--ema-end-steps", "13000",
        "--lr-actor", "1.25e-3",
        "--lr-actor-mid", "2.1e-4",
        "--lr-actor-end", "2.0e-5",
        "--lr-critic", "1.3e-3",
        "--lr-critic-mid", "3.8e-4",
        "--lr-critic-end", "3.0e-5",
        "--lr-mid-iters", "3800",
        "--lr-decay-iters", "35000",
        "--reset-push", "0.25",
        "--reset-push-size", "1.6",
        "--reset-push-no-start",
        "--reset-push-init-scale", "0.25",
        "--reset-push-ramp-iters", "2500",
        "--iters", "150",
        "--max-wall-s", "0",
        "--log-every", "30",
        "--ckpt-every", "0",
    ]


def run_train_leg(
    leg_id: str,
    arm: str,
    *,
    is_v31: bool,
    extra_flags: list[str],
    out_root: Path,
) -> dict[str, Any]:
    run_dir = out_root / leg_id
    run_dir.mkdir(parents=True, exist_ok=True)
    nvml_csv = run_dir / "nvml.csv"
    log_path = run_dir / "stdout.log"

    py = PY_V31 if is_v31 else PY_V30
    gsac_dir = GSAC_V31 if is_v31 else GSAC_V30
    tier1 = TIER1_V31 if is_v31 else TIER1_V30
    triton_dir = TRITON_V31 if is_v31 else TRITON_V30
    data_flags = ["--bones-mmap-dir", MMAP_V31] if is_v31 else ["--bones-pt", BONES_PT_V30]

    cmd = [py, "-m", "gsac.sapo_train", "--out", str(run_dir)] + data_flags + _common_train_flags(gsac_dir, tier1) + extra_flags

    nvml_f = nvml_csv.open("w", encoding="utf-8")
    nvml_p = subprocess.Popen(
        [
            "nvidia-smi", "--id=0",
            "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.current.sm,"
            "temperature.gpu,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_thermal_slowdown",
            "--format=csv", "-lms", "200",
        ],
        stdout=nvml_f,
        stderr=subprocess.DEVNULL,
    )

    t0 = time.time()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = gsac_dir
    env["TRITON_CACHE_DIR"] = triton_dir
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{triton_dir}_inductor"
    env["MIMICDUO_PROCESS_START_EPOCH"] = f"{t0:.6f}"

    with log_path.open("w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, cwd=gsac_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)

    nvml_p.terminate()
    try:
        nvml_p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        nvml_p.kill()
        nvml_p.wait()
    nvml_f.close()

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").is_file() else {}
    logs = [json.loads(x) for x in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()] if (run_dir / "log.jsonl").is_file() else []
    by_it = {int(r["iter"]): r for r in logs}
    ms_30_150 = None
    if 30 in by_it and 150 in by_it:
        ms_30_150 = round(1000.0 * (float(by_it[150]["wall_s"]) - float(by_it[30]["wall_s"])) / 120.0, 3)

    # Exact external launch -> cap & launch -> it=1 from wall_clock.jsonl
    ext_launch_to_cap = None
    ext_launch_to_it1 = None
    wc_p = run_dir / "wall_clock.jsonl"
    if wc_p.is_file():
        for ln in wc_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("event") == "capture_done" and "epoch_s" in r:
                ext_launch_to_cap = round(float(r["epoch_s"]) - t0, 3)
    if ext_launch_to_cap is None and cfg.get("setup_and_capture_s") is not None:
        ext_launch_to_cap = round(float(cfg["setup_and_capture_s"]), 3)
    if ext_launch_to_cap is not None and 1 in by_it:
        ext_launch_to_it1 = round(ext_launch_to_cap + float(by_it[1]["wall_s"]), 3)

    nvml_sum = _summarize_nvml(nvml_csv)
    res = {
        "leg_id": leg_id,
        "arm": arm,
        "rc": rc,
        "ext_launch_to_cap_s": ext_launch_to_cap,
        "ext_launch_to_it1_s": ext_launch_to_it1,
        "capture_s": cfg.get("capture_s"),
        "ms_it_30_150": ms_30_150,
        "peak_vram_gb": cfg.get("peak_vram_gb"),
        "nvml": nvml_sum,
    }
    print(
        f"[{leg_id:24s}] rc={rc} | start={ext_launch_to_it1}s (cap={cfg.get('capture_s')}s) | "
        f"ms/it={ms_30_150} | pwr={nvml_sum.get('power_mean_w')}W ({nvml_sum.get('tdp_mean_pct')}% TDP, "
        f"sm={nvml_sum.get('sm_mean_mhz')}MHz, cap={nvml_sum.get('sw_power_cap_pct')}%)",
        flush=True,
    )
    return res


def run_exam_worker_main(args: argparse.Namespace) -> None:
    """Fresh-process worker that loads real Stage-3 ckpt_002800.pt and runs Exam #1."""
    import torch
    from gsac.sapo_train import build_parser, SAPOTrainer

    extra = [
        "--out", args.worker_out,
        "--bones-mmap-dir", MMAP_V31,
        "--horizon", "12",
        "--stage2-horizon", "24",
        "--stage2-switch-iter", "2000",
        "--stage2-start-iter", "3000",
        "--ema-stream-start-iter", "1800",
        "--actor-fail-start-iter", "2000",
        "--reset-push-start-iter", "2000",
        "--exam-first-frac", str(args.exam_first_frac),
    ]
    p = build_parser()
    t_args = p.parse_args(_common_train_flags(GSAC_V31, TIER1_V31) + extra)
    tr = SAPOTrainer(t_args)
    ckpt = torch.load(CKPT_2800, map_location="cuda:0", weights_only=False)
    tr.actor_mod.load_state_dict(ckpt["eval_actor"])
    if tr.eval_actor_mod is not None:
        tr.eval_actor_mod.load_state_dict(ckpt["eval_actor"])
    tr.actor_obs_norm.load_state_dict(ckpt["actor_obs_norm"])
    tr.fast_actor.pack.sync_bf16_shadows()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ex = tr.exam_runner.run_exam(
        tr.actor_mod,
        tr.actor_obs_norm,
        carry_bank=(tr.failure_curr.carry_bank if tr.failure_curr is not None else None),
        oracle_pool=(tr.oracle_mgr.pool if tr.oracle_mgr is not None else None),
        fast_actor=(tr.fast_actor if args.use_sym_fast_actor else None),
        use_fp8_actor=False,
    )
    torch.cuda.synchronize()
    dt_exam1 = time.perf_counter() - t0
    rf = int((ex["fail_frame"] >= 0).sum().item())
    out = {
        "exam1_incl_cap_s": round(dt_exam1, 4),
        "n_swept": int(ex["n_swept_clips"]),
        "real_falls": rf,
        "use_sym_fast_actor": bool(args.use_sym_fast_actor),
        "first_frac": float(args.exam_first_frac),
    }
    Path(args.worker_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("EXAM_WORKER_RESULT:", json.dumps(out), flush=True)


def run_exam_leg(
    leg_id: str,
    arm: str,
    *,
    use_sym_fast_actor: bool,
    first_frac: float,
    out_root: Path,
) -> dict[str, Any]:
    run_dir = out_root / leg_id
    run_dir.mkdir(parents=True, exist_ok=True)
    nvml_csv = run_dir / "nvml.csv"
    log_path = run_dir / "stdout.log"
    w_json = run_dir / "exam_res.json"

    cmd = [
        PY_V31, str(Path(__file__).resolve()),
        "--exam-worker",
        "--worker-out", str(run_dir / "tr"),
        "--worker-json", str(w_json),
        "--exam-first-frac", str(first_frac),
    ] + (["--use-sym-fast-actor"] if use_sym_fast_actor else [])

    nvml_f = nvml_csv.open("w", encoding="utf-8")
    nvml_p = subprocess.Popen(
        [
            "nvidia-smi", "--id=0",
            "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.current.sm,"
            "temperature.gpu,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_thermal_slowdown",
            "--format=csv", "-lms", "200",
        ],
        stdout=nvml_f,
        stderr=subprocess.DEVNULL,
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = GSAC_V31
    env["TRITON_CACHE_DIR"] = TRITON_V31
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{TRITON_V31}_inductor"

    with log_path.open("w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, cwd=GSAC_V31, env=env, stdout=lf, stderr=subprocess.STDOUT)

    nvml_p.terminate()
    try:
        nvml_p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        nvml_p.kill()
        nvml_p.wait()
    nvml_f.close()

    ex_d = json.loads(w_json.read_text(encoding="utf-8")) if w_json.is_file() else {}
    nvml_sum = _summarize_nvml(nvml_csv)
    res = {"leg_id": leg_id, "arm": arm, "rc": rc, **ex_d, "nvml": nvml_sum}
    print(
        f"[{leg_id:24s}] rc={rc} | exam1={ex_d.get('exam1_incl_cap_s')}s | swept={ex_d.get('n_swept')} "
        f"rf={ex_d.get('real_falls')} | pwr={nvml_sum.get('power_mean_w')}W ({nvml_sum.get('tdp_mean_pct')}% TDP)",
        flush=True,
    )
    return res


def _agg(legs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [float(x[key]) for x in legs if x.get(key) is not None]
    if not vals:
        return {}
    return {
        "n": len(vals),
        "values": [round(v, 4) for v in vals],
        "mean": round(statistics.mean(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="runs/kda4_abab")
    ap.add_argument("--cooldown-s", type=float, default=5.0)
    ap.add_argument("--exam-worker", action="store_true")
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--worker-json", default="")
    ap.add_argument("--exam-first-frac", type=float, default=1.0)
    ap.add_argument("--use-sym-fast-actor", action="store_true")
    ap.add_argument("--only-block3-merge", action="store_true")
    args = ap.parse_args()

    if args.exam_worker:
        run_exam_worker_main(args)
        return

    ok, apps = _check_all_gpus_idle()
    if not ok:
        raise RuntimeError(f"ABORT: 59 GPUs are NOT 100% idle!\n{apps}")

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    h12_common = [
        "--horizon", "12", "--stage2-horizon", "24", "--stage2-switch-iter", "2000",
        "--stage2-start-iter", "3000", "--ema-stream-start-iter", "1800",
        "--actor-fail-start-iter", "2000", "--reset-push-start-iter", "2000",
    ]
    h24_active = [
        "--horizon", "24", "--stage2-horizon", "24", "--stage2-switch-iter", "0",
        "--stage2-start-iter", "0", "--ema-stream-start-iter", "0",
        "--actor-fail-start-iter", "0", "--reset-push-start-iter", "0",
    ]

    all_legs: list[dict[str, Any]] = []
    out_json = out_root / "abab_v31_59_rtx5090_sm120.json"

    def _cool() -> None:
        if all_legs and args.cooldown_s > 0:
            time.sleep(args.cooldown_s)

    if args.only_block3_merge and out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for lg in prev.get("legs", []):
            if str(lg.get("leg_id", "")).startswith(("B1_", "B2_")):
                # Enrich with exact post-it=60 steady-state ms/it (after curriculum start_iters=50 one-shot init)
                ljp = out_root / lg["leg_id"] / "log.jsonl"
                if ljp.is_file():
                    rows = [json.loads(x) for x in ljp.read_text(encoding="utf-8").splitlines() if x.strip()]
                    by_it = {int(r["iter"]): r for r in rows}
                    if 60 in by_it and 150 in by_it:
                        lg["ms_it_60_150"] = round(1000.0 * (float(by_it[150]["wall_s"]) - float(by_it[60]["wall_s"])) / 90.0, 3)
                all_legs.append(lg)
        print(f"Loaded {len(all_legs)} existing Block 1 & 2 legs from {out_json}", flush=True)
    else:
        print("=== BLOCK 1 (ABBA): Startup + Steady H=12 (v3.0 GFS/vU3 vs v3.1 fast/vU2) ===", flush=True)
        for leg_id, arm, is_v31, extra in [
            ("B1_A1_v30_H12_vU3", "v30_H12_vU3", False, h12_common),
            ("B1_B1_v31_H12_vU2", "v31_H12_vU2", True, h12_common + ["--early-v-updates", "2"]),
            ("B1_B2_v31_H12_vU2", "v31_H12_vU2", True, h12_common + ["--early-v-updates", "2"]),
            ("B1_A2_v30_H12_vU3", "v30_H12_vU3", False, h12_common),
        ]:
            _cool()
            all_legs.append(run_train_leg(leg_id, arm, is_v31=is_v31, extra_flags=extra, out_root=out_root))

        print("\n=== BLOCK 2 (ABBA): Steady H=24 vU=3 (v3.1 BF16 vs --actor-rollout-fp8) ===", flush=True)
        for leg_id, arm, extra in [
            ("B2_C1_v31_H24_vU3_BF16", "v31_H24_vU3_BF16", h24_active),
            ("B2_D1_v31_H24_vU3_FP8", "v31_H24_vU3_FP8", h24_active + ["--actor-rollout-fp8"]),
            ("B2_D2_v31_H24_vU3_FP8", "v31_H24_vU3_FP8", h24_active + ["--actor-rollout-fp8"]),
            ("B2_C2_v31_H24_vU3_BF16", "v31_H24_vU3_BF16", h24_active),
        ]:
            _cool()
            all_legs.append(run_train_leg(leg_id, arm, is_v31=True, extra_flags=extra, out_root=out_root))

    print("\n=== BLOCK 3 (ABCCBA): Exam #1 on Stage-3 ckpt_002800.pt (DenseBF16 100% vs SymBF16 100% vs SymBF16 25%) ===", flush=True)
    for leg_id, arm, use_sym, frac in [
        ("B3_E1_DenseBF16_100", "Exam_v30_DenseBF16_100", False, 1.0),
        ("B3_F1_SymBF16_100", "Exam_v31_SymBF16_100", True, 1.0),
        ("B3_G1_SymBF16_25", "Exam_v31_SymBF16_25", True, 0.25),
        ("B3_G2_SymBF16_25", "Exam_v31_SymBF16_25", True, 0.25),
        ("B3_F2_SymBF16_100", "Exam_v31_SymBF16_100", True, 1.0),
        ("B3_E2_DenseBF16_100", "Exam_v30_DenseBF16_100", False, 1.0),
    ]:
        _cool()
        all_legs.append(run_exam_leg(leg_id, arm, use_sym_fast_actor=use_sym, first_frac=frac, out_root=out_root))

    def _by_arm(name: str) -> list[dict[str, Any]]:
        return [x for x in all_legs if x["arm"] == name]

    summary = {
        "host": "59:g0 clean solo NVIDIA GeForce RTX 5090 (sm_120, 575W TDP)",
        "cooldown_s": args.cooldown_s,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "aggregates": {
            "startup_v30_it1_s": _agg(_by_arm("v30_H12_vU3"), "ext_launch_to_it1_s"),
            "startup_v31_b1_it1_s": _agg(_by_arm("v31_H12_vU2"), "ext_launch_to_it1_s"),
            "startup_v31_all6_it1_s": _agg(
                _by_arm("v31_H12_vU2") + _by_arm("v31_H24_vU3_BF16") + _by_arm("v31_H24_vU3_FP8"),
                "ext_launch_to_it1_s",
            ),
            "h12_v30_vU3_ms_it_30_150": _agg(_by_arm("v30_H12_vU3"), "ms_it_30_150"),
            "h12_v31_vU2_ms_it_30_150": _agg(_by_arm("v31_H12_vU2"), "ms_it_30_150"),
            "h12_v30_vU3_ms_it_60_150": _agg(_by_arm("v30_H12_vU3"), "ms_it_60_150"),
            "h12_v31_vU2_ms_it_60_150": _agg(_by_arm("v31_H12_vU2"), "ms_it_60_150"),
            "h24_v31_bf16_ms_it_30_150": _agg(_by_arm("v31_H24_vU3_BF16"), "ms_it_30_150"),
            "h24_v31_fp8_ms_it_30_150": _agg(_by_arm("v31_H24_vU3_FP8"), "ms_it_30_150"),
            "h24_v31_bf16_ms_it_60_150": _agg(_by_arm("v31_H24_vU3_BF16"), "ms_it_60_150"),
            "h24_v31_fp8_ms_it_60_150": _agg(_by_arm("v31_H24_vU3_FP8"), "ms_it_60_150"),
            "exam_v30_dense100_s": _agg(_by_arm("Exam_v30_DenseBF16_100"), "exam1_incl_cap_s"),
            "exam_v31_sym100_s": _agg(_by_arm("Exam_v31_SymBF16_100"), "exam1_incl_cap_s"),
            "exam_v31_sym25_s": _agg(_by_arm("Exam_v31_SymBF16_25"), "exam1_incl_cap_s"),
        },
        "legs": all_legs,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== KDA-v4 ABBA COMPLETE in {summary['total_wall_s']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
