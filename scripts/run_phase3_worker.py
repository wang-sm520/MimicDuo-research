#!/usr/bin/env python3
"""Parallel Phase-3 unified strict MuJoCo-Warp evaluator for ssh 59 (all 7 methods x 3 seeds).

Features:
  - Dynamic atomic lockfile work-stealing across GPUs in /dev/shm/yufei_phase3_locks/
    (zero load imbalance as GPUs finish training at staggered times).
  - Stale lock auto-reclaim via PID liveness check.
  - Safe guards against in-progress runs (e.g. PartyMimic only schedules t60m/OOD when >=45m).
  - LPT ordering: heavy 129k BONES-SEED evals run first, fast OOD evals fill the tail.
  - Pre-warmed per-GPU /dev/shm caches and /dev/shm/yufei_bones_seed_compact.pt RAM disk.

Usage:
  python scripts/run_phase3_worker.py --gpu 1 --dry-run
  python scripts/run_phase3_worker.py --gpu 1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = "/mnt/gfs/home/yufei/Uni-SuperMimic/.venv/bin/python"
EV = "/mnt/gfs/home/yufei/ws/GSAC/scripts/eval_bones_unified.py"
BONES_SHM = "/dev/shm/yufei_bones_seed_compact.pt"
BONES_NFS = "/mnt/gfs/home/yufei/Uni-SuperMimic/data/library/bones_seed_compact.pt"
OUT_ROOT = Path("/mnt/gfs/home/yufei/ws/GSAC/results/eval_unified")
LOCK_ROOT = Path("/dev/shm/yufei_phase3_locks")


def build_jobs(only_methods: set[str] | None = None) -> list[dict]:
    """Enumerate all Phase-3 evaluation jobs for ready checkpoints on ssh 59."""
    runs = Path("/mnt/gfs/home/yufei/ws/GSAC/runs_boneseed")
    ne_root = Path("/dev/shm/yufei_eval_nabla_engine")
    jobs: list[dict] = []

    def add_job(
        run_name: str,
        method: str,
        ckpt: Path,
        tag: str,
        mode: str,
        dataset: str,
        num_envs: int = 16384,
        priority: int = 1,
    ):
        if only_methods and method not in only_methods and run_name not in only_methods:
            return
        if not ckpt.is_file():
            return
        # Guard against reading a half-written checkpoint (< 3s old)
        if (time.time() - ckpt.stat().st_mtime) < 5.0:
            return
        out_dir = OUT_ROOT / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / f"{dataset}_{tag}_{mode}.json"
        jobs.append({
            "run_name": run_name,
            "method": method,
            "ckpt": str(ckpt),
            "tag": tag,
            "mode": mode,
            "dataset": dataset,
            "num_envs": num_envs,
            "out_json": str(out_json),
            "priority": priority,
        })

    # 1. SuperMimic Orig (s0, s1 already evaluated on local GPU; s2 here!)
    for s in [2]:
        r = runs / f"supermimic_orig_s{s}"
        for t in ["t05m", "t10m", "t15m", "t30m", "t60m"]:
            add_job(f"supermimic_orig_s{s}", "unisupermimic", r / f"ckpt_{t}.pt", t, "ema", "bones_seed", priority=0)
        add_job(f"supermimic_orig_s{s}", "unisupermimic", r / "ckpt_t60m.pt", "t60m", "online", "bones_seed", priority=0)
        for ds in ["lafan1", "parkour16", "php5"]:
            add_job(f"supermimic_orig_s{s}", "unisupermimic", r / "ckpt_t60m.pt", "t60m", "ema", ds, 1024, priority=2)

    # 2. SymSAPO (s0 evaluated locally; s1 & s2 here!)
    for s in [1, 2]:
        r = runs / f"symsapo_s{s}" / "ckpt"
        ck60 = r / "wall_60m.pt" if (r / "wall_60m.pt").is_file() else (r / "final.pt")
        for t_lbl, fn in [("t05m", "wall_5m.pt"), ("t10m", "wall_10m.pt"), ("t15m", "wall_15m.pt"), ("t30m", "wall_30m.pt")]:
            add_job(f"symsapo_s{s}", "symsapo", r / fn, t_lbl, "ema", "bones_seed", priority=0)
        add_job(f"symsapo_s{s}", "symsapo", ck60, "t60m", "ema", "bones_seed", priority=0)
        add_job(f"symsapo_s{s}", "symsapo", ck60, "t60m", "online", "bones_seed", priority=0)
        for ds in ["lafan1", "parkour16", "php5"]:
            add_job(f"symsapo_s{s}", "symsapo", ck60, "t60m", "ema", ds, 1024, priority=2)

    # 3. GSAC (s0, s1, s2)
    for s in [0, 1, 2]:
        r = runs / f"gsac_s{s}" / "ckpt"
        ck60 = r / "wall_60m.pt" if (r / "wall_60m.pt").is_file() else (r / "final.pt")
        for t_lbl, fn in [("t05m", "wall_5m.pt"), ("t10m", "wall_10m.pt"), ("t15m", "wall_15m.pt"), ("t30m", "wall_30m.pt")]:
            add_job(f"gsac_s{s}", "gsac", r / fn, t_lbl, "ema", "bones_seed", priority=0)
        add_job(f"gsac_s{s}", "gsac", ck60, "t60m", "ema", "bones_seed", priority=0)
        add_job(f"gsac_s{s}", "gsac", ck60, "t60m", "online", "bones_seed", priority=0)
        for ds in ["lafan1", "parkour16", "php5"]:
            add_job(f"gsac_s{s}", "gsac", ck60, "t60m", "ema", ds, 1024, priority=2)

    # 4. NablaMimic (G1CUDA) — s0 (5/10/15m before iter-6450 divergence) + s1, s2 (full 60m)
    for s in [0, 1, 2]:
        r = runs / f"nablamimic_g1cuda_s{s}" / "ckpt"
        for t_lbl, fn in [("t05m", "wall_5m.pt"), ("t10m", "wall_10m.pt"), ("t15m", "wall_15m.pt"), ("t30m", "wall_30m.pt"), ("t60m", "wall_60m.pt")]:
            add_job(f"nablamimic_g1cuda_s{s}", "nablamimic_g1cuda", r / fn, t_lbl, "ema", "bones_seed", priority=0)
        if (r / "wall_60m.pt").is_file():
            add_job(f"nablamimic_g1cuda_s{s}", "nablamimic_g1cuda", r / "wall_60m.pt", "t60m", "online", "bones_seed", priority=0)
            for ds in ["lafan1", "parkour16", "php5"]:
                add_job(f"nablamimic_g1cuda_s{s}", "nablamimic_g1cuda", r / "wall_60m.pt", "t60m", "ema", ds, 1024, priority=2)

    # 5. NablaMimic (NablaEngine) — s0, s1, s2 staged in /dev/shm/yufei_eval_nabla_engine
    for s in [0, 1, 2]:
        r = ne_root / f"nablamimic_engine_s{s}"
        for t in ["t05m", "t10m", "t15m", "t30m", "t60m"]:
            add_job(f"nablamimic_engine_s{s}", "nablamimic_jax", r / f"{t}.pkl", t, "ema", "bones_seed", priority=0)
        add_job(f"nablamimic_engine_s{s}", "nablamimic_jax", r / "t60m.pkl", "t60m", "online", "bones_seed", priority=0)
        for ds in ["lafan1", "parkour16", "php5"]:
            add_job(f"nablamimic_engine_s{s}", "nablamimic_jax", r / "t60m.pkl", "t60m", "ema", ds, 1024, priority=2)

    # 6. MimicNow — 60m (s0, s1, s2) + official 15m final (s0, s1, s2)
    for s in [0, 1, 2]:
        r60 = runs / f"mimicnow_60m_s{s}"
        for t_lbl, fn in [("t05m", "at_0300s.pt"), ("t10m", "at_0600s.pt"), ("t15m", "at_0900s.pt"), ("t30m", "at_1800s.pt"), ("t60m", "final.pt")]:
            add_job(f"mimicnow_60m_s{s}", "mimicnow", r60 / fn, t_lbl, "ema", "bones_seed", priority=0)
        add_job(f"mimicnow_60m_s{s}", "mimicnow", r60 / "final_live.pt", "t60m", "online", "bones_seed", priority=0)
        for ds in ["lafan1", "parkour16", "php5"]:
            add_job(f"mimicnow_60m_s{s}", "mimicnow", r60 / "final.pt", "t60m", "ema", ds, 1024, priority=2)
        # Official 15m schedule final
        r15 = runs / f"mimicnow_15m_s{s}"
        add_job(f"mimicnow_15m_s{s}", "mimicnow", r15 / "final.pt", "t15m", "ema", "bones_seed", priority=0)
        add_job(f"mimicnow_15m_s{s}", "mimicnow", r15 / "final_live.pt", "t15m", "online", "bones_seed", priority=0)

    # 7. PartyMimic — s0, s1, s2 (map checkpoints nearest to 5, 10, 15, 30, 60 pure training minutes)
    for s in [0, 1, 2]:
        r = runs / f"partymimic_s{s}"
        csv_p = r / "train_log.csv"
        ckpts = sorted(r.glob("ckpt_*.pt"))
        if not ckpts or not csv_p.is_file():
            continue
        rows = []
        for line in csv_p.read_text().splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 15:
                try:
                    rows.append((int(parts[0]), float(parts[1]), float(parts[14])))
                except ValueError:
                    pass
        if not rows:
            continue
        steady_ips = sorted([x[2] for x in rows if x[2] > 4.0])
        ips = steady_ips[len(steady_ips) // 2] if steady_ips else 8.6
        max_wall_h = max(x[1] for x in rows)
        ck_by_min = []
        for p in ckpts:
            it_str = p.stem.split("_")[-1]
            if it_str.isdigit():
                it_n = int(it_str)
                pure_min = it_n / (ips * 60.0)
                ck_by_min.append((pure_min, it_n, p))
        if not ck_by_min:
            continue
        max_pure_min = max(x[0] for x in ck_by_min)
        for target_m, t_lbl in [(5.0, "t05m"), (10.0, "t10m"), (15.0, "t15m"), (30.0, "t30m")]:
            best = min(ck_by_min, key=lambda x: abs(x[0] - target_m))
            if abs(best[0] - target_m) < 4.5 and max_pure_min >= target_m - 1.0:
                add_job(f"partymimic_s{s}", "partymimic", best[2], t_lbl, "ema", "bones_seed", priority=0)
        # Only schedule final t60m/online/OOD once run reached >= 0.99h wall or >= 45m pure train!
        if max_wall_h >= 0.99 or max_pure_min >= 45.0:
            final_ck = max(ck_by_min, key=lambda x: x[1])[2]
            add_job(f"partymimic_s{s}", "partymimic", final_ck, "t60m", "ema", "bones_seed", priority=0)
            add_job(f"partymimic_s{s}", "partymimic", final_ck, "t60m", "online", "bones_seed", priority=0)
            for ds in ["lafan1", "parkour16", "php5"]:
                add_job(f"partymimic_s{s}", "partymimic", final_ck, "t60m", "ema", ds, 1024, priority=2)

    # LPT order: 129k BONES-SEED (priority=0) first, OOD (priority=2) second
    jobs.sort(key=lambda j: (j["priority"], j["run_name"], j["tag"], j["dataset"], j["mode"]))
    return jobs


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def try_claim_lock(lock_path: Path, gpu: int) -> bool:
    LOCK_ROOT.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} gpu={gpu}\n".encode())
            os.close(fd)
            return True
        except FileExistsError:
            # Check if owning PID is dead -> reclaim stale lock
            try:
                txt = lock_path.read_text().strip()
                owner_pid = int(txt.split()[0])
                if not _pid_alive(owner_pid):
                    lock_path.unlink(missing_ok=True)
                    continue
            except Exception:
                pass
            return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--only", type=str, default="", help="Comma-separated method or run_name filter")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait-polls", type=int, default=0, help="Poll N times (30s each) when queue temporarily empty (waiting for late runs)")
    args = ap.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    all_jobs = build_jobs(only)
    pending = [j for j in all_jobs if not Path(j["out_json"]).is_file()]

    print(f"[GPU {args.gpu}] total_ready={len(all_jobs)} pending={len(pending)}", flush=True)
    if args.dry_run:
        for j in pending:
            print(f"  p={j['priority']} {j['run_name']:24s} {j['dataset']:10s} {j['tag']:4s} {j['mode']:6s} -> {Path(j['ckpt']).name}", flush=True)
        return

    bones_pt = BONES_SHM if Path(BONES_SHM).is_file() else BONES_NFS
    cache_root = Path(f"/dev/shm/yufei_eval_cache_g{args.gpu}")
    for sub in ("warp", "triton", "inductor"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["WARP_CACHE_PATH"] = str(cache_root / "warp")
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")

    done_cnt = 0
    fail_cnt = 0
    empty_polls = 0
    while True:
        all_jobs = build_jobs(only)
        claimed_job = None
        claimed_lock = None
        for j in all_jobs:
            out_p = Path(j["out_json"])
            if out_p.is_file():
                continue
            key = f"{j['run_name']}__{j['dataset']}__{j['tag']}__{j['mode']}.lock"
            lp = LOCK_ROOT / key
            if try_claim_lock(lp, args.gpu):
                # Re-check after lock
                if out_p.is_file():
                    lp.unlink(missing_ok=True)
                    continue
                claimed_job = j
                claimed_lock = lp
                break

        if claimed_job is None:
            if empty_polls < args.wait_polls:
                empty_polls += 1
                time.sleep(30.0)
                continue
            print(f"[GPU {args.gpu}] WORKER DONE | completed={done_cnt} failed={fail_cnt}", flush=True)
            break

        empty_polls = 0
        j = claimed_job
        out_p = Path(j["out_json"])
        log_p = out_p.with_suffix(".log")
        try:
            cmd = [
                PY, "-u", EV,
                "--method", j["method"],
                "--ckpt", j["ckpt"],
                "--policy-mode", j["mode"],
                "--dataset", j["dataset"],
                "--num-envs", str(j["num_envs"]),
                "--out", str(out_p),
            ]
            if j["dataset"] == "bones_seed":
                cmd += ["--motion-pt", bones_pt, "--subset", "0"]
            t0 = time.time()
            with open(log_p, "w") as lf:
                res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            if res.returncode == 0 and out_p.is_file():
                done_cnt += 1
                d = json.loads(out_p.read_text())
                print(
                    f"[GPU {args.gpu} #{done_cnt:2d}] OK {j['run_name']:22s} {j['dataset']:10s} {j['tag']:4s} {j['mode']:6s} | "
                    f"ret={d['norm_return']:.4f} fail={d['n_failed']:5d}/{d['n_clips']} strict={d['strict_success_rate_pct']:6.2f}% "
                    f"mpjpe={d['E_mpjpe_mm']:5.1f}mm Eg={d['E_g_mpjpe_mm']:6.1f}mm jerr={d['jerr_rad']:.4f} sc={d['self_contact_rate_pct']:5.2f}% ({dt:.0f}s)",
                    flush=True,
                )
            else:
                fail_cnt += 1
                print(
                    f"[GPU {args.gpu}] FAIL rc={res.returncode} {j['run_name']} {j['dataset']} {j['tag']} {j['mode']} ({dt:.0f}s) log={log_p}",
                    flush=True,
                )
        finally:
            if claimed_lock is not None:
                claimed_lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
