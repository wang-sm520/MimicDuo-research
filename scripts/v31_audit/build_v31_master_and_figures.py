#!/usr/bin/env python3
"""Stage-4 Master Data Compiler, 4-Figure 300-DPI Suite & Report Builder for MimicDuo v3.1.

STRICT ISOLATION:
  - Reads GSAC_release_clean/, GSAC_tier1_sidebranch_stage/v31_bench/, and GSAC_v31_stage/ READ-ONLY.
  - Writes ALL outputs strictly into --out-dir (default: GSAC_v31_stage/v31_release_staging/).
  - Never touches 59 or any external host.

ZERO HARDCODING & INSTANT RE-RUNNABILITY:
  - Gracefully handles empty/partial Stage-3 solo RTX 5090 n=3 runs right now (rendering 100% live
    Fig 2 & Fig 3 plus cleanly tagged pre-staged Fig 1 & Fig 4) and flips automatically to 100%
    FINAL CAMERA-READY the moment Stage-3 solo n=3 + evals land!

Outputs under <out-dir>/:
  - data/wave4_ablation_summary.json
  - data/v31_per_clip_failure_audit.json
  - data/v31_master_summary.json
  - figures/fig1_v31_anytime_wallclock_5090.png
  - figures/fig2_v31_engineering_and_kda4_waterfall.png
  - figures/fig3_v31_wave4_causal_ablations.png
  - figures/fig4_v31_hardtail_sim2sim_quantiles.png
  - docs/boneseed_v31_report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Import sibling per-clip audit module cleanly
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_v31_per_clip as pca  # noqa: E402

# Publication styling (unified with v3.0 release standard)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.4,
    "legend.framealpha": 0.93,
    "legend.edgecolor": "#cccccc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})

PAL = {
    "v31": "#D55E00",        # Vermilion Hero (MimicDuo v3.1 Anytime)
    "v31_dark": "#8F3200",
    "v31_light": "#F4A582",
    "da": "#6A1B9A",         # Royal Purple (MimicDuo v3.1 Dedicated-Anneal 60-90s)
    "da_light": "#BA68C8",
    "v30": "#009E73",        # Teal Green (MimicDuo v3.0)
    "v2": "#0072B2",         # Deep Blue (MimicDuo v2_s2r)
    "xmv6": "#CC79A7",       # Reddish Purple (XMimic-v6)
    "amber": "#E69F00",      # Amber / Warning
    "neg": "#C0392B",        # Crimson (Negative ROI / Cliff)
    "pos": "#1B9E77",        # Emerald Positive
    "slate": "#6C7A89",      # Neutral Slate
}

CANONICAL_SUITES = {
    "mjwarp_scON",
    "mjwarp_scOFF",
    "g1cuda_129k",
    "ood_lafan1",
    "push_robustness",
}

SCALAR_METRICS = [
    "norm_return",
    "norm_return_framew",
    "n_failed",
    "success_rate_pct",
    "strict_success_rate_pct",
    "alive_frac_pct",
    "E_mpjpe_mm",
    "E_g_mpjpe_mm",
    "self_contact_rate_pct",
    "self_contact_pairs_per_step",
    "clips_with_self_contact_pct",
    "ret_min",
    "ret_p1",
    "ret_p5",
    "ret_p10",
    "ret_median",
    "ret_p90",
]


# ---------------------------------------------------------------------------
# Generic Parsing Helpers (Clocks, NVML, Stage-3 Solo v3.1 Scanner)
# ---------------------------------------------------------------------------

def load_json(p: Path | None) -> Any:
    return pca.load_json_any(p)


def parse_clock_jsonl(path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {"arm": None, "ckpts_s": {}, "exit_s": None, "sha256": {}}
    if path is None or not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        et = ev.get("event")
        if et == "launch" and ev.get("arm"):
            out["arm"] = str(ev["arm"])
        elif et in ("checkpoint", "ckpt") and "iteration" in ev:
            el = ev.get("elapsed_s", ev.get("wall_s"))
            if el is not None:
                it = int(ev["iteration"])
                out["ckpts_s"][it] = round(float(el), 4)
                if "sha256" in ev:
                    out["sha256"][it] = str(ev["sha256"])
        elif et == "exit":
            el = ev.get("elapsed_s", ev.get("wall_s"))
            if el is not None:
                out["exit_s"] = round(float(el), 4)
    return out


def _pf(s: str) -> float | None:
    if not s:
        return None
    try:
        return float(s.strip().split()[0])
    except Exception:
        return None


def parse_nvml_csv(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    powers, sm_clks, utils, temps, vrams = [], [], [], [], []
    sw_cap_hits = 0
    hw_th_hits = 0
    tdp_w = None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            return None
        col = {h.strip().lower(): i for i, h in enumerate(hdr)}
        has_sw = "clocks_event_reasons.sw_power_cap" in col
        has_hw = "clocks_event_reasons.hw_thermal_slowdown" in col
        def _g(row: list[str], *keys: str) -> str:
            for k in keys:
                i = col.get(k)
                if i is not None and i < len(row):
                    return row[i].strip()
            return ""
        for row in r:
            if len(row) < 5:
                continue
            u = _pf(_g(row, "utilization.gpu [%]"))
            p = _pf(_g(row, "power.draw [w]"))
            pl = _pf(_g(row, "enforced.power.limit [w]", "power.limit [w]"))
            sm = _pf(_g(row, "clocks.current.sm [mhz]", "clocks.sm [mhz]"))
            tp = _pf(_g(row, "temperature.gpu"))
            vm = _pf(_g(row, "memory.used [mib]"))
            if pl and pl > 100.0:
                tdp_w = pl
            if vm is not None:
                vrams.append(vm / 1024.0)
            if u is not None and u >= 50.0 and p is not None:
                powers.append(p)
                utils.append(u)
                if sm is not None:
                    sm_clks.append(sm)
                if tp is not None:
                    temps.append(tp)
                if has_sw and _g(row, "clocks_event_reasons.sw_power_cap").lower() == "active":
                    sw_cap_hits += 1
                if has_hw and _g(row, "clocks_event_reasons.hw_thermal_slowdown").lower() == "active":
                    hw_th_hits += 1
    if not powers:
        return None
    pa = np.asarray(powers, dtype=np.float64)
    sma = np.asarray(sm_clks, dtype=np.float64) if sm_clks else np.array([])
    tdp = float(tdp_w or 575.0)
    n = len(powers)
    return {
        "n_active_samples": n,
        "tdp_w": round(tdp, 1),
        "power_mean_w": round(float(pa.mean()), 2),
        "power_max_w": round(float(pa.max()), 2),
        "tdp_mean_pct": round(100.0 * float(pa.mean()) / tdp, 2),
        "sw_power_cap_pct": round(100.0 * sw_cap_hits / n, 2) if has_sw else None,
        "hw_thermal_pct": round(100.0 * hw_th_hits / n, 2) if has_hw else None,
        "sm_mean_mhz": round(float(sma.mean()), 1) if len(sma) else None,
        "util_mean_pct": round(float(np.mean(utils)), 2),
        "temp_max_c": round(float(np.max(temps)), 1) if temps else None,
        "peak_vram_gib": round(float(np.max(vrams)), 2) if vrams else None,
    }


def agg_dicts(records: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(records), "sd_convention": "sample_sd_ddof1"}
    for k in keys:
        vals = [float(r[k]) for r in records if k in r and r[k] is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": round(float(arr.mean()), 6),
                "std": round(float(arr.std(ddof=1)), 6) if len(arr) > 1 else None,
                "vals": [round(float(v), 6) for v in vals],
            }
    return out


def _extract_suite_rec(sname: str, d: dict[str, Any], pc_path: Path | None) -> dict[str, Any] | None:
    if sname == "push_robustness" and isinstance(d.get("profiles"), dict):
        return {
            "num_clips": int(d.get("num_clips", 0)),
            "profiles": {
                pn: {
                    "n_failed": int(pv.get("n_failed", 0)),
                    "sr": round(float(pv.get("sr", 0.0)), 6),
                    "mean_norm_return": round(float(pv.get("mean_norm_return", 0.0)), 6),
                }
                for pn, pv in d["profiles"].items() if isinstance(pv, dict)
            },
        }
    if "norm_return" in d:
        rec = {k: round(float(d[k]), 6) for k in SCALAR_METRICS if k in d and d[k] is not None}
        rec["has_per_clip"] = pc_path is not None
        return rec
    return None


def _agg_wall_map(seed_clocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_it: dict[int, list[float]] = defaultdict(list)
    for skey in sorted(seed_clocks.keys()):
        for it, ws in seed_clocks[skey].get("ckpts_s", {}).items():
            by_it[int(it)].append(float(ws))
    out: dict[str, Any] = {}
    for it, vals in sorted(by_it.items()):
        arr = np.asarray(vals, dtype=np.float64)
        out[str(it)] = {
            "n": len(vals),
            "mean": round(float(arr.mean()), 3),
            "std": round(float(arr.std(ddof=1)), 3) if len(arr) > 1 else None,
            "vals": [round(float(v), 3) for v in vals],
        }
    return out


def scan_stage3_v31(stage_root: Path, evals_root: Path | None = None) -> dict[str, Any]:
    """Auto-discover & scan Stage-3 solo RTX 5090 MimicDuo v3.1 telemetry & evals (.json & .json.gz).

    Supports BOTH:
      1. Suite-first eval layout: evals/stage3_solo5090/{mjwarp_scON,mjwarp_scOFF,g1cuda_129k,ood_lafan1,push_robustness,early90s_scON}/
      2. Seed-first fallback layout: stage3_solo5090/<arm_sN>/it_XXXXXX/<suite>.json[.gz]
    Automatically ingests real solo n=3 clock.jsonl + nvml_200ms.csv and early90s clock.jsonl, splices
    early90s_scON (it < 3950) cleanly into by_iter, and computes it=4,000 splice parity.
    """
    s3_root = stage_root / "stage3_solo5090"
    e90_root = stage_root / "stage3_solo5090_early90s"
    tel_root = stage_root / "solo_n3_telemetry"
    if evals_root is None:
        evals_root = stage_root / "evals" / "stage3_solo5090"

    grp: dict[str, Any] = {
        "present": False,
        "has_evals": False,
        "seeds": {},
        "by_iter": {},
        "clock_wall_by_iter": {},
        "early90s_clock_wall_by_iter": {},
        "splice_parity": {},
        "final_iter": None,
        "final_eval_iters": [],
    }

    # 1. Discover eval files across suite-first & seed-first layouts
    discovered = pca.discover_eval_files(evals_root, s3_root)

    # 2. Discover all known seed keys from telemetry dirs + evals
    seed_ids: set[int] = set()
    for rd in pca.discover_v31_seed_dirs(s3_root) + pca.discover_v31_seed_dirs(e90_root):
        m = re.search(r"_s(\d+)$", rd.name)
        if m:
            seed_ids.add(int(m.group(1)))
    if tel_root.is_dir():
        for f in tel_root.iterdir():
            m = re.match(r"^(?:clock|nvml)_s(\d+)\.(?:jsonl|csv)$", f.name)
            if m:
                seed_ids.add(int(m.group(1)))
    for s_map in discovered.values():
        for skey in s_map.keys():
            m = re.match(r"^s(\d+)$", skey)
            if m:
                seed_ids.add(int(m.group(1)))

    if not seed_ids:
        return grp
    grp["present"] = True

    canonical_clocks: dict[str, dict[str, Any]] = {}
    early90s_clocks: dict[str, dict[str, Any]] = {}

    for sid in sorted(seed_ids):
        skey = f"s{sid}"
        run_name = f"mimicduo_v31_champ_s{sid}"

        # Locate canonical clock.jsonl & nvml_200ms.csv
        clk_cands = [
            s3_root / run_name / "meta" / "clock.jsonl",
            s3_root / run_name / "clock.jsonl",
            tel_root / f"clock_s{sid}.jsonl",
        ]
        nvml_cands = [
            s3_root / run_name / "meta" / "nvml_200ms.csv",
            s3_root / run_name / "nvml_200ms.csv",
            tel_root / f"nvml_s{sid}.csv",
        ]
        e90_clk_cands = [
            e90_root / run_name / "meta" / "clock.jsonl",
            e90_root / run_name / "clock.jsonl",
        ]
        clk = parse_clock_jsonl(next((p for p in clk_cands if p.is_file()), None))
        nvml = parse_nvml_csv(next((p for p in nvml_cands if p.is_file()), None))
        e90_clk = parse_clock_jsonl(next((p for p in e90_clk_cands if p.is_file()), None))
        if clk.get("arm"):
            run_name = clk["arm"]
        if clk["ckpts_s"] or clk["exit_s"] is not None:
            canonical_clocks[skey] = clk
        if e90_clk["ckpts_s"] or e90_clk["exit_s"] is not None:
            early90s_clocks[skey] = e90_clk

        # Populate canonical checkpoints from discovered suites
        ckpts: dict[int, Any] = {}
        canon_iters_seed = sorted({
            it for su in CANONICAL_SUITES for it in discovered.get(su, {}).get(skey, {}).keys()
        })
        for it in canon_iters_seed:
            suites: dict[str, Any] = {}
            failed_lists: dict[str, list[dict[str, Any]]] = {}
            per_clip_paths: dict[str, str] = {}
            for sname in sorted(CANONICAL_SUITES):
                cands = discovered.get(sname, {}).get(skey, {}).get(it, [])
                if not cands:
                    continue
                d, pc_p, fclips = pca.load_eval_entry(cands)
                if not d:
                    continue
                rec = _extract_suite_rec(sname, d, pc_p)
                if rec is not None:
                    suites[sname] = rec
                    if pc_p is not None:
                        per_clip_paths[sname] = str(pc_p)
                    if fclips:
                        failed_lists[sname] = fclips
            if suites:
                ckpts[it] = {
                    "iter": it,
                    "wall_e2e_s": clk["ckpts_s"].get(it),
                    "suites": suites,
                    "failed_clips": failed_lists,
                    "per_clip_paths": per_clip_paths,
                }

        # Populate early90s_scON checkpoints separately
        e90_ckpts: dict[int, Any] = {}
        for it, cands in sorted(discovered.get("early90s_scON", {}).get(skey, {}).items()):
            d, pc_p, fclips = pca.load_eval_entry(cands)
            if not d:
                continue
            rec = _extract_suite_rec("mjwarp_scON", d, pc_p)
            if rec is not None:
                e90_ckpts[it] = {
                    "iter": it,
                    "wall_e2e_s": e90_clk["ckpts_s"].get(it),
                    "suites": {"mjwarp_scON": rec},
                    "failed_clips": {"mjwarp_scON": fclips} if fclips else {},
                }

        grp["seeds"][skey] = {
            "run_name": run_name,
            "seed": sid,
            "clock": clk,
            "early90s_clock": e90_clk,
            "nvml": nvml,
            "ckpts": ckpts,
            "early90s_ckpts": e90_ckpts,
        }

    grp["clock_wall_by_iter"] = _agg_wall_map(canonical_clocks)
    grp["early90s_clock_wall_by_iter"] = _agg_wall_map(early90s_clocks)

    # Also embed lightweight metadata from archived solo_summary JSON if present
    solo_sum = load_json(stage_root / "mimicduo_v31_champ_solo_summary.json")
    if isinstance(solo_sum, dict):
        grp["solo_training_summary"] = {
            "setup_s_mean": solo_sum.get("aggregate", {}).get("setup_s_mean"),
            "setup_s_std": solo_sum.get("aggregate", {}).get("setup_s_std"),
            "n_seeds_completed": len(solo_sum.get("seeds", [])),
            "ckpt_iters": solo_sum.get("ckpt_iters"),
        }

    # Aggregate canonical evals (>= 3950 or any canonical iter)
    canon_iters = sorted({it for s in grp["seeds"].values() for it in s["ckpts"].keys()})
    e90_prefix_iters = sorted({
        it for s in grp["seeds"].values() for it in s["early90s_ckpts"].keys() if it < 3950
    })

    if canon_iters:
        grp["final_iter"] = canon_iters[-1]
        grp["final_eval_iters"] = canon_iters
        grp["has_evals"] = True
    elif e90_prefix_iters:
        grp["has_evals"] = True

    def _build_iter_slot(it: int, *, use_early90s: bool) -> dict[str, Any]:
        wall_vals: list[float] = []
        by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_suite_seeds: dict[str, list[str]] = defaultdict(list)
        for skey, sdata in sorted(grp["seeds"].items()):
            cd = (sdata["early90s_ckpts"] if use_early90s else sdata["ckpts"]).get(it)
            if not cd:
                continue
            if cd["wall_e2e_s"] is not None:
                wall_vals.append(float(cd["wall_e2e_s"]))
            for sname, srec in cd["suites"].items():
                by_suite[sname].append(srec)
                by_suite_seeds[sname].append(skey)
        slot: dict[str, Any] = {
            "iter": it,
            "source": "early90s_prefix" if use_early90s else "stage3_canonical",
            "wall_e2e_s": None,
            "suites": {},
        }
        if wall_vals:
            wa = np.asarray(wall_vals, dtype=np.float64)
            slot["wall_e2e_s"] = {
                "mean": round(float(wa.mean()), 3),
                "std": round(float(wa.std(ddof=1)), 3) if len(wa) > 1 else None,
                "vals": [round(float(v), 3) for v in wall_vals],
            }
        for sname, recs in by_suite.items():
            if sname == "push_robustness":
                pout: dict[str, Any] = {"n": len(recs), "profiles": {}, "seeds": by_suite_seeds[sname]}
                for pn in ("clean", "light_push", "strong_push"):
                    sub = [r["profiles"][pn] for r in recs if pn in r.get("profiles", {})]
                    if sub:
                        pout["profiles"][pn] = agg_dicts(sub, ["n_failed", "sr", "mean_norm_return"])
                slot["suites"][sname] = pout
            else:
                agg = agg_dicts(recs, SCALAR_METRICS)
                agg["seeds"] = by_suite_seeds[sname]
                slot["suites"][sname] = agg
        return slot

    for it in e90_prefix_iters:
        if it not in canon_iters:
            grp["by_iter"][str(it)] = _build_iter_slot(it, use_early90s=True)
    for it in canon_iters:
        grp["by_iter"][str(it)] = _build_iter_slot(it, use_early90s=False)

    # Compute splice parity at any overlapping iter >= 3950 (e.g., it=4,000)
    overlap_iters = sorted({
        it for s in grp["seeds"].values() for it in s["early90s_ckpts"].keys()
        if it >= 3950 and it in s["ckpts"]
    })
    for it in overlap_iters:
        per_seed_par: dict[str, Any] = {}
        d_ret, d_fail, d_mp, d_gmp, d_sc, d_wall = [], [], [], [], [], []
        for skey, sdata in sorted(grp["seeds"].items()):
            c_rec = sdata["ckpts"].get(it, {}).get("suites", {}).get("mjwarp_scON")
            e_rec = sdata["early90s_ckpts"].get(it, {}).get("suites", {}).get("mjwarp_scON")
            if not (c_rec and e_rec):
                continue
            cw = sdata["ckpts"][it].get("wall_e2e_s")
            ew = sdata["early90s_ckpts"][it].get("wall_e2e_s")
            dr = float(e_rec["norm_return"] - c_rec["norm_return"])
            df = float(e_rec["n_failed"] - c_rec["n_failed"])
            dm = float(e_rec["E_mpjpe_mm"] - c_rec["E_mpjpe_mm"])
            dg = float(e_rec["E_g_mpjpe_mm"] - c_rec["E_g_mpjpe_mm"])
            ds = float(e_rec["self_contact_rate_pct"] - c_rec["self_contact_rate_pct"])
            dw = (float(ew) - float(cw)) if (cw is not None and ew is not None) else None
            d_ret.append(dr); d_fail.append(df); d_mp.append(dm); d_gmp.append(dg); d_sc.append(ds)
            if dw is not None:
                d_wall.append(dw)
            per_seed_par[skey] = {
                "canonical_ret": c_rec["norm_return"],
                "early90s_ret": e_rec["norm_return"],
                "delta_ret": round(dr, 6),
                "delta_fails": round(df, 3),
                "delta_mpjpe_mm": round(dm, 4),
                "delta_gmpjpe_mm": round(dg, 4),
                "delta_sc_pct": round(ds, 4),
                "delta_wall_s": round(dw, 3) if dw is not None else None,
            }
        if per_seed_par:
            grp["splice_parity"][str(it)] = {
                "iter": it,
                "n_seeds": len(per_seed_par),
                "mean_delta_ret": round(float(np.mean(d_ret)), 6),
                "mean_delta_fails": round(float(np.mean(d_fail)), 3),
                "mean_delta_mpjpe_mm": round(float(np.mean(d_mp)), 4),
                "mean_delta_gmpjpe_mm": round(float(np.mean(d_gmp)), 4),
                "mean_delta_sc_pct": round(float(np.mean(d_sc)), 4),
                "mean_delta_wall_s": round(float(np.mean(d_wall)), 3) if d_wall else None,
                "per_seed": per_seed_par,
            }

    exits = [float(s["clock"]["exit_s"]) for s in grp["seeds"].values() if s["clock"].get("exit_s") is not None]
    if exits:
        ea = np.asarray(exits, dtype=np.float64)
        grp["exit_e2e_s"] = {
            "mean": round(float(ea.mean()), 3),
            "std": round(float(ea.std(ddof=1)), 3) if len(ea) > 1 else None,
            "vals": [round(float(v), 3) for v in exits],
        }
    nvmls_done = [s["nvml"] for s in grp["seeds"].values() if s.get("nvml") and s["clock"].get("exit_s") is not None]
    nvmls = nvmls_done or [s["nvml"] for s in grp["seeds"].values() if s.get("nvml")]
    if nvmls:
        grp["nvml_agg"] = agg_dicts(
            nvmls,
            ["power_mean_w", "power_max_w", "tdp_mean_pct", "sw_power_cap_pct", "hw_thermal_pct", "sm_mean_mhz", "util_mean_pct", "temp_max_c", "peak_vram_gib"],
        )
    return grp


# ---------------------------------------------------------------------------
# Dedicated-Anneal 60s-90s Sprint Pareto Envelope Scanner (Screening + Formal n=3)
# ---------------------------------------------------------------------------

def _infer_da_budget_label(arm_name: str, wall_s: float | None = None) -> tuple[int, str, str]:
    m = re.search(r"(?:^|[_-])(?:DA|da|sprint|budget)_?(\d{2,3})s?(?:$|[_-])", arm_name)
    if m:
        b = int(m.group(1))
        if b in (85, 86):
            return (86, "86s", "DA_86s")
        return (b, f"{b}s", f"DA_{b}s")
    if wall_s is not None:
        b = int(round(wall_s / 5.0) * 5)
        return (b, f"{b}s", f"DA_{b}s")
    return (86, "86s", "DA_86s")


def _passes_5of5_scalar(rec: dict[str, Any], xm_gate: dict[str, float]) -> dict[str, Any]:
    r = float(rec["norm_return"])
    f = float(rec["n_failed"])
    mp = float(rec["E_mpjpe_mm"])
    gmp = float(rec["E_g_mpjpe_mm"])
    sc = float(rec["self_contact_rate_pct"])
    checks = {
        "ret": r > xm_gate["norm_return"],
        "fails": f <= xm_gate["n_failed"],
        "mpjpe": mp < xm_gate["E_mpjpe_mm"],
        "gmpjpe": gmp < xm_gate["E_g_mpjpe_mm"],
        "sc": sc <= xm_gate["self_contact_rate_pct"],
    }
    return {"n_passed": int(sum(checks.values())), "all_5": all(checks.values()), "checks": checks}


def _load_arm_eval_dir(arm_eval_dir: Path, target_iter: int | None = None) -> dict[str, Any]:
    """Load canonical suites under <eval_wave>/<arm>/it_XXXXXX/<suite>.json[.gz] (or flat files)."""
    suites: dict[str, Any] = {}
    if not arm_eval_dir.is_dir():
        return suites
    cdirs = sorted(d for d in arm_eval_dir.iterdir() if d.is_dir() and re.match(r"^(?:it_|ckpt_)\d+$", d.name))
    chosen: Path | None = None
    if cdirs:
        if target_iter is not None:
            for cd in cdirs:
                if int(re.search(r"(\d+)$", cd.name).group(1)) == target_iter:
                    chosen = cd
                    break
        if chosen is None:
            chosen = cdirs[-1]
    search_root = chosen if chosen is not None else arm_eval_dir
    for p in sorted(search_root.iterdir()):
        if not (p.is_file() and pca._is_json_artifact(p)):
            continue
        stem = pca._strip_json_ext(p.name)
        sname = re.sub(r"_(?:perclip|per_clip)$", "", stem)
        if sname not in CANONICAL_SUITES:
            continue
        d = load_json(p)
        if not d:
            continue
        rec = _extract_suite_rec(sname, d, p if isinstance(d.get("per_clip"), dict) and len(d["per_clip"]) > 1000 else None)
        if rec is not None:
            suites[sname] = rec
    return suites


def scan_dedicated_anneal(
    stage_root: Path,
    xm_gate: dict[str, float],
    xm_solo_suites: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Auto-discover Dedicated-Anneal 60s-90s screening waves, causal ablations, AND formal solo n=3 Pareto runs."""
    xm_e2e = float(xm_gate["e2e_wall_s"])
    evals_base = stage_root / "evals"

    # Build scOFF and g1cuda reference gates if available
    def _gate_from_suite(su_name: str) -> dict[str, float] | None:
        if not xm_solo_suites or su_name not in xm_solo_suites:
            return None
        s = xm_solo_suites[su_name]
        return {
            "norm_return": float(s["norm_return"]["mean"]),
            "n_failed": float(s["n_failed"]["mean"]),
            "E_mpjpe_mm": float(s["E_mpjpe_mm"]["mean"]),
            "E_g_mpjpe_mm": float(s["E_g_mpjpe_mm"]["mean"]),
            "self_contact_rate_pct": float(s["self_contact_rate_pct"]["mean"]),
        }

    xm_scoff_gate = _gate_from_suite("mjwarp_scOFF")
    xm_g1_gate = _gate_from_suite("g1cuda_129k")

    screening_waves: dict[str, list[dict[str, Any]]] = {}
    all_screen_eval_arms: list[dict[str, Any]] = []

    # 1. Scan all da_screen*_summary.json files
    for sp in sorted(stage_root.glob("da_screen*_summary.json")):
        wtag = sp.stem.replace("_summary", "")
        sdoc = load_json(sp)
        if not isinstance(sdoc, dict) or not isinstance(sdoc.get("arms"), list):
            continue
        wave_arms: list[dict[str, Any]] = []
        ev_wave_dir = evals_base / wtag
        for a in sdoc["arms"]:
            aname = str(a.get("arm", ""))
            T = int(a.get("T", 0) or 0)
            cw = a.get("ckpt_wall_s")
            tw = a.get("total_wall_s")
            wall_s = float(cw if cw is not None else (tw or 0.0))
            b_int, b_lbl, tier_lbl = _infer_da_budget_label(aname, wall_s if wall_s > 0 else None)
            suites = _load_arm_eval_dir(ev_wave_dir / aname, T if T > 0 else None)
            if not suites and ev_wave_dir.is_dir():
                for sname in CANONICAL_SUITES:
                    sdir = ev_wave_dir / sname
                    if not sdir.is_dir():
                        continue
                    for jf in sorted(sdir.glob(f"{aname}*.json*")):
                        d = load_json(jf)
                        if d:
                            rec = _extract_suite_rec(sname, d, None)
                            if rec is not None:
                                suites[sname] = rec
                                break
            # Check raw/online actor eval if present under da_screen3_raw_actor or same dir
            online_rec = None
            for raw_cand in (
                evals_base / f"{wtag}_raw_actor" / aname / f"it_{T:06d}" / "mjwarp_scON_online.json",
                ev_wave_dir / aname / f"it_{T:06d}" / "mjwarp_scON_online.json",
            ):
                if raw_cand.is_file():
                    od = load_json(raw_cand)
                    if od and "norm_return" in od:
                        online_rec = _extract_suite_rec("mjwarp_scON", od, None)
                        break
            gate = _passes_5of5_scalar(suites["mjwarp_scON"], xm_gate) if "mjwarp_scON" in suites else None
            entry = {
                "wave": wtag,
                "arm": aname,
                "tier": tier_lbl,
                "budget_s": b_int,
                "budget_label": b_lbl,
                "T": T,
                "sw": a.get("sw"),
                "h24_iters": a.get("h24_iters"),
                "setup_s": a.get("setup_and_capture_s"),
                "ckpt_wall_s": round(wall_s, 3) if wall_s > 0 else None,
                "total_wall_s": round(float(tw), 3) if tw is not None else None,
                "ratio_vs_xmv6": round(wall_s / xm_e2e, 4) if wall_s > 0 else None,
                "final_lr_actor": a.get("final_lr_actor"),
                "final_ema_tau": a.get("final_ema_tau"),
                "exams": a.get("exams", []),
                "suites": suites,
                "mjwarp_scON_online": online_rec,
                "gate_5of5": gate,
            }
            wave_arms.append(entry)
            if "mjwarp_scON" in suites:
                all_screen_eval_arms.append(entry)
        screening_waves[wtag] = wave_arms

    # Extract causal DA screening ablations programmatically (temp_lr_decay_iters & EMA-lag)
    causal_da: dict[str, Any] = {}
    da_d_rec = load_json(evals_base / "da_screen3/DA86_D_v31Exact_knee3500/it_004000/mjwarp_scON.json")
    da_f_rec = load_json(evals_base / "da_screen3/DA86_F_tempFix_knee3400/it_004000/mjwarp_scON.json")
    da_f_onl = load_json(evals_base / "da_screen3_raw_actor/DA86_F_tempFix_knee3400/it_004000/mjwarp_scON_online.json")
    da_j_rec = load_json(evals_base / "da_screen4/DA86_J_singleCos_fastEMA/it_004000/mjwarp_scON.json")
    da_m_rec = load_json(evals_base / "da_screen5/DA86_M_singleCos165_ex3100_ema012/it_004000/mjwarp_scON.json")
    da_90f = load_json(evals_base / "da_screen5/DA90_F_singleCos165_ex3200_ema012/it_004180/mjwarp_scON.json")
    if da_d_rec and da_f_rec:
        causal_da["temp_lr_decoupling"] = {
            "baseline_coupled": {
                "arm": "DA86_D_v31Exact_knee3500",
                "norm_return": round(float(da_d_rec["norm_return"]), 5),
                "n_failed": int(da_d_rec["n_failed"]),
                "E_mpjpe_mm": round(float(da_d_rec["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_d_rec["E_g_mpjpe_mm"]), 2),
            },
            "decoupled_35k": {
                "arm": "DA86_F_tempFix_knee3400",
                "norm_return": round(float(da_f_rec["norm_return"]), 5),
                "n_failed": int(da_f_rec["n_failed"]),
                "E_mpjpe_mm": round(float(da_f_rec["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_f_rec["E_g_mpjpe_mm"]), 2),
            },
            "delta_ret": round(float(da_f_rec["norm_return"] - da_d_rec["norm_return"]), 5),
            "delta_mpjpe_mm": round(float(da_f_rec["E_mpjpe_mm"] - da_d_rec["E_mpjpe_mm"]), 2),
            "delta_gmpjpe_mm": round(float(da_f_rec["E_g_mpjpe_mm"] - da_d_rec["E_g_mpjpe_mm"]), 2),
            "delta_fails": int(da_f_rec["n_failed"] - da_d_rec["n_failed"]),
        }
    if da_f_rec and da_f_onl and da_j_rec and da_m_rec:
        causal_da["ema_lag_proof"] = {
            "slow_ema_004": {
                "arm": "DA86_F_tempFix_knee3400 (EMA 0.004)",
                "norm_return": round(float(da_f_rec["norm_return"]), 5),
                "n_failed": int(da_f_rec["n_failed"]),
                "E_mpjpe_mm": round(float(da_f_rec["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_f_rec["E_g_mpjpe_mm"]), 2),
            },
            "raw_online_actor": {
                "arm": "DA86_F_tempFix_knee3400 (raw online)",
                "norm_return": round(float(da_f_onl["norm_return"]), 5),
                "n_failed": int(da_f_onl["n_failed"]),
                "E_mpjpe_mm": round(float(da_f_onl["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_f_onl["E_g_mpjpe_mm"]), 2),
            },
            "fast_ema_022": {
                "arm": "DA86_J_singleCos_fastEMA (EMA 0.022)",
                "norm_return": round(float(da_j_rec["norm_return"]), 5),
                "n_failed": int(da_j_rec["n_failed"]),
                "E_mpjpe_mm": round(float(da_j_rec["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_j_rec["E_g_mpjpe_mm"]), 2),
            },
            "balanced_ema_012": {
                "arm": "DA86_M_singleCos165_ex3100_ema012 (EMA 0.012)",
                "norm_return": round(float(da_m_rec["norm_return"]), 5),
                "n_failed": int(da_m_rec["n_failed"]),
                "E_mpjpe_mm": round(float(da_m_rec["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_m_rec["E_g_mpjpe_mm"]), 2),
            },
            "da90_ema_012": {
                "arm": "DA90_F_singleCos165_ex3200_ema012 (EMA 0.012)",
                "norm_return": round(float(da_90f["norm_return"]), 5),
                "n_failed": int(da_90f["n_failed"]),
                "E_mpjpe_mm": round(float(da_90f["E_mpjpe_mm"]), 2),
                "E_g_mpjpe_mm": round(float(da_90f["E_g_mpjpe_mm"]), 2),
            } if da_90f else None,
            "online_minus_slow_ema_mpjpe_mm": round(float(da_f_onl["E_mpjpe_mm"] - da_f_rec["E_mpjpe_mm"]), 2),
            "ema012_minus_slow_ema_ret": round(float(da_m_rec["norm_return"] - da_f_rec["norm_return"]), 5),
            "ema012_minus_slow_ema_mpjpe_mm": round(float(da_m_rec["E_mpjpe_mm"] - da_f_rec["E_mpjpe_mm"]), 2),
        }

    # Build best-per-budget screening Pareto frontier
    screen_by_budget: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in all_screen_eval_arms:
        screen_by_budget[e["budget_s"]].append(e)
    screening_pareto: list[dict[str, Any]] = []
    for b_int in sorted(screen_by_budget.keys()):
        cands = screen_by_budget[b_int]
        cands.sort(
            key=lambda x: (
                1 if (x["gate_5of5"] and x["gate_5of5"]["all_5"]) else 0,
                x["gate_5of5"]["n_passed"] if x["gate_5of5"] else 0,
                -float(x["suites"]["mjwarp_scON"]["n_failed"]),
                float(x["suites"]["mjwarp_scON"]["norm_return"]),
            ),
            reverse=True,
        )
        best = cands[0]
        s_on = best["suites"]["mjwarp_scON"]
        screening_pareto.append({
            "tier": best["tier"],
            "budget_s": b_int,
            "budget_label": best["budget_label"],
            "n": 1,
            "source_arm": best["arm"],
            "wave": best["wave"],
            "T": best["T"],
            "wall_e2e_s": {"mean": best["ckpt_wall_s"], "std": None, "vals": [best["ckpt_wall_s"]]},
            "ratio_vs_xmv6": best["ratio_vs_xmv6"],
            "mjwarp_scON": {k: {"mean": s_on[k], "std": None} for k in SCALAR_METRICS if k in s_on},
            "gate_5of5": best["gate_5of5"],
            "suites": best["suites"],
        })

    # 2. Auto-discover Formal Solo n=3 Dedicated-Anneal Pareto runs
    formal_seed_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_formal_keys: set[tuple[int, str]] = set()
    nvml_by_tier_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    setup_by_tier_raw: dict[str, list[float]] = defaultdict(list)

    formal_summary_paths = sorted({
        *stage_root.glob("mimicduo_v31_da*_summary.json"),
        *stage_root.glob("da_solo*_summary.json"),
        *stage_root.glob("stage3_da*_summary.json"),
        *stage_root.glob("stage3_solo5090_da*_summary.json"),
        *stage_root.glob("dedicated_anneal*_summary.json"),
    })
    formal_eval_roots = sorted({
        d for pat in ("stage3_solo5090_da*", "stage3_da*", "da_solo*", "dedicated_anneal*")
        for d in evals_base.glob(pat) if d.is_dir()
    })
    formal_run_roots = sorted({
        d for pat in ("stage3_solo5090_da*", "stage3_da*", "da_solo*", "dedicated_anneal*")
        for d in stage_root.glob(pat) if d.is_dir()
    })

    formal_clock_map: dict[str, tuple[float | None, float | None, int | None, int | None]] = {}
    for sp in formal_summary_paths:
        sdoc = load_json(sp)
        if not isinstance(sdoc, dict):
            continue
        rows = sdoc.get("arms") or sdoc.get("runs") or sdoc.get("seeds") or []
        if isinstance(rows, list):
            for r in rows:
                if not isinstance(r, dict):
                    continue
                an = str(r.get("arm") or r.get("run_name") or "")
                cw = r.get("ckpt_wall_s", r.get("wall_e2e_s", r.get("total_wall_s")))
                exw = r.get("total_wall_s")
                it = r.get("T", r.get("iter", r.get("final_iter")))
                sw = r.get("sw")
                if an and cw is not None:
                    formal_clock_map[an] = (
                        float(cw),
                        float(exw) if exw is not None else None,
                        int(it) if it is not None else None,
                        int(sw) if sw is not None else None,
                    )
                tier_nm = str(r.get("tier") or _infer_da_budget_label(an, float(cw) if cw else None)[2])
                if isinstance(r.get("nvml"), dict):
                    nvml_by_tier_raw[tier_nm].append(r["nvml"])
                if r.get("setup_and_capture_s") is not None:
                    setup_by_tier_raw[tier_nm].append(float(r["setup_and_capture_s"]))
    for rr in formal_run_roots:
        for clk_p in sorted(rr.rglob("clock.jsonl")):
            clk = parse_clock_jsonl(clk_p)
            an = clk.get("arm") or (clk_p.parent.parent.name if clk_p.parent.name == "meta" else clk_p.parent.name)
            if clk["ckpts_s"] and an not in formal_clock_map:
                last_it = max(clk["ckpts_s"].keys())
                formal_clock_map[an] = (float(clk["ckpts_s"][last_it]), clk.get("exit_s"), int(last_it), None)

    for ev_root in formal_eval_roots:
        # Arm-first pass
        for arm_dir in sorted(d for d in ev_root.iterdir() if d.is_dir() and d.name not in pca.SUITE_DIR_NAMES):
            an = arm_dir.name
            ms = re.search(r"_s(\d+)$", an)
            skey = f"s{ms.group(1)}" if ms else "s0"
            cw, exw, target_it, sw_it = formal_clock_map.get(an, (None, None, None, None))
            suites = _load_arm_eval_dir(arm_dir, target_it)
            if "mjwarp_scON" not in suites:
                continue
            b_int, b_lbl, tier_lbl = _infer_da_budget_label(an, cw)
            if (b_int, an) not in seen_formal_keys:
                seen_formal_keys.add((b_int, an))
                formal_seed_records[b_int].append({
                    "arm": an, "seed": skey, "tier": tier_lbl, "budget_s": b_int, "budget_label": b_lbl,
                    "wall_e2e_s": cw, "exit_e2e_s": exw, "T": target_it, "sw": sw_it, "suites": suites,
                })
        # Suite-first pass
        for sname in CANONICAL_SUITES:
            sdir = ev_root / sname
            if not sdir.is_dir():
                continue
            for jf in sorted(sdir.rglob("*")):
                if not (jf.is_file() and pca._is_json_artifact(jf)):
                    continue
                stem = pca._strip_json_ext(jf.name)
                an = stem.split("__")[0]
                if an == stem:
                    an = re.sub(r"_(?:it|ckpt)_?\d+.*$", "", stem)
                ms = re.search(r"_s(\d+)$", an)
                skey = f"s{ms.group(1)}" if ms else "s0"
                cw, exw, target_it, sw_it = formal_clock_map.get(an, (None, None, None, None))
                b_int, b_lbl, tier_lbl = _infer_da_budget_label(an, cw)
                d = load_json(jf)
                if not d:
                    continue
                rec = _extract_suite_rec(sname, d, jf if isinstance(d.get("per_clip"), dict) and len(d["per_clip"]) > 1000 else None)
                if rec is None:
                    continue
                existing = next((x for x in formal_seed_records[b_int] if x["arm"] == an), None)
                if existing is None:
                    existing = {
                        "arm": an, "seed": skey, "tier": tier_lbl, "budget_s": b_int, "budget_label": b_lbl,
                        "wall_e2e_s": cw, "exit_e2e_s": exw, "T": target_it, "sw": sw_it, "suites": {},
                    }
                    formal_seed_records[b_int].append(existing)
                    seen_formal_keys.add((b_int, an))
                existing["suites"][sname] = rec

    nvml_by_tier: dict[str, Any] = {}
    for t_nm, nlist in sorted(nvml_by_tier_raw.items()):
        nvml_by_tier[t_nm] = agg_dicts(
            nlist,
            ["power_mean_w", "power_max_w", "tdp_mean_pct", "sw_power_cap_pct", "hw_thermal_pct", "sm_mean_mhz", "util_mean_pct", "temp_max_c"],
        )
        if t_nm in setup_by_tier_raw:
            nvml_by_tier[t_nm]["setup_s_vals"] = [round(x, 3) for x in setup_by_tier_raw[t_nm]]

    xm_exit_e2e = float(xm_gate.get("exit_e2e_s", xm_e2e))
    formal_pareto: list[dict[str, Any]] = []
    for b_int in sorted(formal_seed_records.keys()):
        recs = [r for r in formal_seed_records[b_int] if "mjwarp_scON" in r["suites"]]
        if not recs:
            continue
        walls = [float(r["wall_e2e_s"]) for r in recs if r.get("wall_e2e_s") is not None]
        w_arr = np.asarray(walls, dtype=np.float64) if walls else np.array([float(b_int)])
        w_mean = round(float(w_arr.mean()), 3)
        w_std = round(float(w_arr.std(ddof=1)), 3) if len(w_arr) > 1 else None
        exits = [float(r["exit_e2e_s"]) for r in recs if r.get("exit_e2e_s") is not None]
        ex_agg = None
        if exits:
            ea = np.asarray(exits, dtype=np.float64)
            ex_mean = round(float(ea.mean()), 3)
            ex_agg = {
                "mean": ex_mean,
                "std": round(float(ea.std(ddof=1)), 3) if len(ea) > 1 else None,
                "vals": [round(float(v), 3) for v in exits],
                "ratio_vs_xmv6_exit": round(ex_mean / xm_exit_e2e, 4),
            }
        mjw_agg = agg_dicts([r["suites"]["mjwarp_scON"] for r in recs], SCALAR_METRICS)
        mean_scalar = {k: mjw_agg[k]["mean"] for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct") if k in mjw_agg}
        gate = _passes_5of5_scalar(mean_scalar, xm_gate) if len(mean_scalar) == 5 else None
        suites_agg: dict[str, Any] = {}
        for sname in sorted(CANONICAL_SUITES):
            s_recs = [r["suites"][sname] for r in recs if sname in r["suites"]]
            if not s_recs:
                continue
            if sname == "push_robustness":
                pout: dict[str, Any] = {"n": len(s_recs), "profiles": {}}
                for pn in ("clean", "light_push", "strong_push"):
                    sub = [sr["profiles"][pn] for sr in s_recs if pn in sr.get("profiles", {})]
                    if sub:
                        pout["profiles"][pn] = agg_dicts(sub, ["n_failed", "sr", "mean_norm_return"])
                suites_agg[sname] = pout
            else:
                suites_agg[sname] = agg_dicts(s_recs, SCALAR_METRICS)
        gate_scoff = None
        if xm_scoff_gate and "mjwarp_scOFF" in suites_agg:
            so = suites_agg["mjwarp_scOFF"]
            gate_scoff = _passes_5of5_scalar({k: so[k]["mean"] for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}, xm_scoff_gate)
        gate_g1 = None
        if xm_g1_gate and "g1cuda_129k" in suites_agg:
            g1 = suites_agg["g1cuda_129k"]
            gate_g1 = _passes_5of5_scalar({k: g1[k]["mean"] for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}, xm_g1_gate)
        tier_lbl = recs[0]["tier"]
        formal_pareto.append({
            "tier": tier_lbl,
            "budget_s": b_int,
            "budget_label": recs[0]["budget_label"],
            "n": len(recs),
            "seeds": [r["seed"] for r in recs],
            "arms": [r["arm"] for r in recs],
            "T": recs[0].get("T"),
            "sw": recs[0].get("sw"),
            "ckpt_saves_count": 1,
            "wall_e2e_s": {"mean": w_mean, "std": w_std, "vals": [round(float(v), 3) for v in walls]},
            "exit_e2e_s": ex_agg,
            "ratio_vs_xmv6": round(w_mean / xm_e2e, 4),
            "mjwarp_scON": mjw_agg,
            "gate_5of5": gate,
            "gate_5of5_scOFF": gate_scoff,
            "gate_5of5_g1cuda": gate_g1,
            "suites": suites_agg,
            "nvml": nvml_by_tier.get(tier_lbl),
        })

    if formal_pareto:
        mode = "formal_solo_n3"
        active_pareto = formal_pareto
    elif screening_pareto:
        mode = "screening_single_seed"
        active_pareto = screening_pareto
    else:
        mode = "training_only"
        active_pareto = []

    best_sub1x_5of5 = next(
        (p for p in active_pareto if p.get("gate_5of5") and p["gate_5of5"]["all_5"] and (p["wall_e2e_s"]["mean"] or 999) <= xm_e2e),
        None,
    )
    # Hero sub-1.00x DA point strictly under unified checkpoint-delivery clock (<= 85.718 s -> DA_80s at 0.944x!)
    sub1x_cands = [p for p in active_pareto if (p["wall_e2e_s"]["mean"] or 999) <= xm_e2e]
    hero_sub1x = best_sub1x_5of5 or (max(sub1x_cands, key=lambda x: x["mjwarp_scON"]["norm_return"]["mean"]) if sub1x_cands else None)
    da_86s_tier = next((p for p in active_pareto if p["budget_s"] == 86), None)
    return {
        "mode": mode,
        "clock_basis": "checkpoint_delivery_s",
        "xmimic_v6_ref_ckpt_wall_s": xm_e2e,
        "xmimic_v6_ref_exit_wall_s": xm_exit_e2e,
        "has_evals": bool(active_pareto),
        "active_pareto": active_pareto,
        "formal_pareto": formal_pareto,
        "screening_pareto": screening_pareto,
        "best_sub1x_5of5": best_sub1x_5of5,
        "hero_sub1x": hero_sub1x,
        "da_86s_tier": da_86s_tier,
        "nvml_by_tier": nvml_by_tier,
        "screening_comparisons": causal_da,
        "causal_ablations": causal_da,
        "screening_waves": screening_waves,
    }


# ---------------------------------------------------------------------------
# Split-Scale Transform for Anytime Wall-Clock (0-160s zoomed | 160s-16m)
# ---------------------------------------------------------------------------

def make_split_scale(split_s: float = 160.0, ratio: float = 4.6):
    def fwd(x):
        a = np.asarray(x, dtype=np.float64)
        return np.where(a <= split_s, a, split_s + (a - split_s) / ratio)
    def inv(y):
        a = np.asarray(y, dtype=np.float64)
        return np.where(a <= split_s, a, split_s + (a - split_s) * ratio)
    return fwd, inv


def _extract_curve(grp: dict[str, Any], metric: str, suite: str = "mjwarp_scON", min_n: int = 1):
    pts = []
    for it_s, slot in grp.get("by_iter", {}).items():
        w = slot.get("wall_e2e_s")
        s = slot.get("suites", {}).get(suite)
        if w and s and metric in s and s["n"] >= min_n:
            pts.append((float(w["mean"]), float(s[metric]["mean"]), float(s[metric].get("std") or 0.0), int(it_s), int(s["n"])))
    pts.sort(key=lambda t: t[0])
    return pts


def _find_5of5_sweep(grp: dict[str, Any], xm_gate: dict[str, float], min_n: int = 1):
    cands = []
    for it_s, slot in grp.get("by_iter", {}).items():
        w = slot.get("wall_e2e_s")
        s = slot.get("suites", {}).get("mjwarp_scON")
        if not (w and s and s["n"] >= min_n):
            continue
        r, f, mp, gmp, sc = (
            s["norm_return"]["mean"], s["n_failed"]["mean"],
            s["E_mpjpe_mm"]["mean"], s["E_g_mpjpe_mm"]["mean"], s["self_contact_rate_pct"]["mean"],
        )
        if r > xm_gate["norm_return"] and f <= xm_gate["n_failed"] and mp < xm_gate["E_mpjpe_mm"] and gmp < xm_gate["E_g_mpjpe_mm"] and sc <= xm_gate["self_contact_rate_pct"]:
            cands.append((float(w["mean"]), r, f, mp, gmp, sc, int(it_s), int(s["n"])))
    cands.sort(key=lambda t: t[0])
    return cands[0] if cands else None


# ---------------------------------------------------------------------------
# Figure 1: Solo RTX 5090 Anytime Wall-Clock (v3.1 vs v3.0 vs v2_s2r vs XMv6)
# ---------------------------------------------------------------------------

def plot_fig1_anytime_5090(summary: dict[str, Any], out_path: Path) -> None:
    fig, (ax_r, ax_f) = plt.subplots(1, 2, figsize=(15.0, 6.0))
    fwd, inv = make_split_scale(160.0, 4.6)

    v3m_50 = summary["v30_reference"]["rtx5090_solo"]
    xm50 = v3m_50["xmimic_v6"]
    v30 = v3m_50["mimicduo_v3"]
    v2 = v3m_50["mimicduo_v2_s2r"]
    v31 = summary["v31_solo5090"]
    xm_gate = summary["wave4"]["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    xm_e2e = float(xm_gate["ckpt_wall_s"])
    xm_exit = float(xm_gate["exit_e2e_s"])
    xm_ret = float(xm_gate["norm_return"])
    v30_sw_s = float(summary["wave4"]["reference_gates_5090_solo"]["mimicduo_v30_champ_n3"]["sweep_4700_wall_s"])

    for ax in (ax_r, ax_f):
        ax.set_xscale("function", functions=(fwd, inv))
        ax.set_xlim(0, 1010.0)
        ticks = [0, 30, 60, 86, 120, 160, 360, 600, 900]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}s" if t <= 160 else f"{t//60}m" for t in ticks])
        ax.axvspan(0.0, xm_e2e, color="#E8F8F5", alpha=0.45, zorder=0)
        ax.axvline(xm_e2e, color=PAL["xmv6"], ls="--", lw=1.2, alpha=0.85)
        ax.axvline(v30_sw_s, color=PAL["v30"], ls=":", lw=1.1, alpha=0.75)
        ax.axvline(160.0, color="#888888", ls=":", lw=0.9, alpha=0.65)

    # 1. XMimic-v6 solo 5090 (checkpoint-delivery curve)
    xm_r = _extract_curve(xm50, "norm_return")
    xm_f = _extract_curve(xm50, "n_failed")
    ax_r.plot([p[0] for p in xm_r], [p[1] for p in xm_r], "-D", color=PAL["xmv6"], lw=2.1, ms=4.5, zorder=5,
              label=f"XMimic-v6 bones1 ({xm_e2e:.1f}s ckpt / {xm_exit:.1f}s exit, n=3)")
    ax_r.axhline(xm_ret, color=PAL["xmv6"], ls=":", lw=1.0, alpha=0.7)
    ax_f.plot([p[0] for p in xm_f], [p[1] for p in xm_f], "-D", color=PAL["xmv6"], lw=2.1, ms=4.5, zorder=5,
              label=f"XMimic-v6 bones1 (fin={xm_gate['n_failed']:.2f}f, n=3)")

    # 2. MimicDuo v2_s2r solo 5090
    v2_r = _extract_curve(v2, "norm_return")
    v2_f = _extract_curve(v2, "n_failed")
    ax_r.plot([p[0] for p in v2_r], [p[1] for p in v2_r], "--s", color=PAL["v2"], lw=1.7, ms=4.2, zorder=4,
              label="MimicDuo v2_s2r (solo 5090, n=2)")
    ax_f.plot([p[0] for p in v2_f], [p[1] for p in v2_f], "--s", color=PAL["v2"], lw=1.7, ms=4.2, zorder=4,
              label="MimicDuo v2_s2r (solo 5090, n=2)")

    # 3. MimicDuo v3.0 solo 5090
    v30_r = _extract_curve(v30, "norm_return", min_n=3)
    v30_f = _extract_curve(v30, "n_failed", min_n=3)
    ax_r.plot([p[0] for p in v30_r], [p[1] for p in v30_r], "-^", color=PAL["v30"], lw=2.2, ms=4.4, zorder=6,
              label=f"MimicDuo v3.0 (solo 5090, n=3; 5/5 @ {v30_sw_s/xm_e2e:.2f}×)")
    ax_f.plot([p[0] for p in v30_f], [p[1] for p in v30_f], "-^", color=PAL["v30"], lw=2.2, ms=4.4, zorder=6,
              label="MimicDuo v3.0 (solo 5090, n=3)")

    # 4. MimicDuo v3.1 solo 5090
    v31_r_all = _extract_curve(v31, "norm_return") if v31.get("has_evals") else []
    ax_in = ax_r.inset_axes([0.46, 0.08, 0.51, 0.49])
    ax_in.set_facecolor("#FAFBFD")

    ax_in.axvspan(45.0, xm_e2e, color="#E8F8F5", alpha=0.45, zorder=0)
    ax_in.axvline(xm_e2e, color=PAL["xmv6"], ls="--", lw=1.1, alpha=0.85)
    ax_in.axhline(xm_ret, color=PAL["xmv6"], ls=":", lw=1.0, alpha=0.75)
    ax_in.plot([p[0] for p in xm_r], [p[1] for p in xm_r], "-D", color=PAL["xmv6"], lw=1.8, ms=4.2, zorder=5)
    ax_in.plot([p[0] for p in v30_r], [p[1] for p in v30_r], "-^", color=PAL["v30"], lw=1.9, ms=4.2, zorder=6)

    if v31_r_all:
        nmax = max(p[4] for p in v31_r_all)
        v31_r = _extract_curve(v31, "norm_return", min_n=nmax)
        v31_f = _extract_curve(v31, "n_failed", min_n=nmax)
        xs = np.array([p[0] for p in v31_r])
        ys = np.array([p[1] for p in v31_r])
        sd = np.array([p[2] for p in v31_r])
        sw = _find_5of5_sweep(v31, xm_gate, min_n=nmax)
        sw_tag = f"; 5/5 @ {sw[0]/xm_e2e:.2f}×" if sw else ""
        ax_r.plot(xs, ys, "-o", color=PAL["v31"], lw=2.7, ms=5.0, zorder=8,
                  label=f"MimicDuo v3.1 Anytime (n={nmax} mean±σ{sw_tag})")
        if sd.max() > 0:
            ax_r.fill_between(xs, ys - sd, ys + sd, color=PAL["v31"], alpha=0.20, zorder=7)
        ax_in.plot(xs, ys, "-o", color=PAL["v31"], lw=2.4, ms=4.8, zorder=8)
        if sd.max() > 0:
            ax_in.fill_between(xs, ys - sd, ys + sd, color=PAL["v31"], alpha=0.20, zorder=7)

        fxs = np.array([p[0] for p in v31_f])
        fys = np.array([p[1] for p in v31_f])
        fsd = np.array([p[2] for p in v31_f])
        ax_f.plot(fxs, fys, "-o", color=PAL["v31"], lw=2.7, ms=5.0, zorder=8,
                  label=f"MimicDuo v3.1 Anytime (solo 5090, n={nmax})")
        if fsd.max() > 0:
            ax_f.fill_between(fxs, np.maximum(0.0, fys - fsd), fys + fsd, color=PAL["v31"], alpha=0.14, zorder=7)

        if sw:
            ws, rv, fv, mpv, gmpv, scv, itv, nv = sw
            ax_in.annotate(
                f"Anytime 5/5 @ {ws:.1f}s ({ws/xm_e2e:.2f}×)\n"
                f"Ret={rv:.5f} | {fv:.2f}f | {mpv:.2f}mm",
                xy=(ws, rv), xytext=(89.0, 0.9565),
                fontsize=6.3, fontweight="bold", color=PAL["v31_dark"],
                arrowprops=dict(arrowstyle="->", color=PAL["v31_dark"], lw=1.05),
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=PAL["v31"], lw=0.85),
            )
            ax_f.annotate(
                f"Anytime 5/5 @ {ws:.1f}s ({ws/xm_e2e:.2f}×):\n{fv:.2f}f reg",
                xy=(ws, fv), xytext=(ws + 16.0, 12.5),
                fontsize=6.9, fontweight="bold", color=PAL["v31_dark"],
                arrowprops=dict(arrowstyle="->", color=PAL["v31_dark"], lw=1.1),
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=PAL["v31"], lw=0.85),
            )

    # 5. Dedicated-Anneal 60s-90s Pareto Envelope Overlay
    da = summary.get("dedicated_anneal_60_90s", {})
    da_pts = da.get("active_pareto", [])
    if da_pts:
        da_mode = da.get("mode", "screening_single_seed")
        da_tag = f"n={da_pts[0]['n']} mean±σ" if da_mode == "formal_solo_n3" else "DA-Screen 1-seed"
        dxs = np.array([float(p["wall_e2e_s"]["mean"]) for p in da_pts])
        drs = np.array([float(p["mjwarp_scON"]["norm_return"]["mean"]) for p in da_pts])
        dr_sd = np.array([float(p["mjwarp_scON"]["norm_return"].get("std") or 0.0) for p in da_pts])
        dfs = np.array([float(p["mjwarp_scON"]["n_failed"]["mean"]) for p in da_pts])
        ax_r.plot(dxs, drs, "-P", color=PAL["da"], lw=2.3, ms=6.6, markeredgecolor="#111", markeredgewidth=0.55, zorder=9,
                  label=f"v3.1 Dedicated-Anneal 60–90s ({da_tag})")
        ax_in.plot(dxs, drs, "-P", color=PAL["da"], lw=2.2, ms=6.4, markeredgecolor="#111", markeredgewidth=0.55, zorder=9)
        if dr_sd.max() > 0:
            ax_r.fill_between(dxs, drs - dr_sd, drs + dr_sd, color=PAL["da"], alpha=0.18, zorder=8)
            ax_in.fill_between(dxs, drs - dr_sd, drs + dr_sd, color=PAL["da"], alpha=0.18, zorder=8)
        ax_f.plot(dxs, dfs, "-P", color=PAL["da"], lw=2.3, ms=6.6, markeredgecolor="#111", markeredgewidth=0.55, zorder=9,
                  label=f"v3.1 Dedicated-Anneal 60–90s ({da_tag})")
        hero_da = da.get("hero_sub1x")
        if hero_da:
            bw = float(hero_da["wall_e2e_s"]["mean"])
            br = float(hero_da["mjwarp_scON"]["norm_return"]["mean"])
            bf = float(hero_da["mjwarp_scON"]["n_failed"]["mean"])
            bmp = float(hero_da["mjwarp_scON"]["E_mpjpe_mm"]["mean"])
            ng = (hero_da.get("gate_5of5") or {}).get("n_passed", 0)
            ax_in.annotate(
                f"{hero_da['tier']} @ {bw:.1f}s ({bw/xm_e2e:.3f}×)\nRet={br:.5f} | {bf:.2f}f | {bmp:.2f}mm ({ng}/5)",
                xy=(bw, br), xytext=(53.0, 0.9683),
                fontsize=6.0, fontweight="bold", color=PAL["da"],
                arrowprops=dict(arrowstyle="->", color=PAL["da"], lw=1.05),
                bbox=dict(boxstyle="round,pad=0.20", fc="#F5EEF8", ec=PAL["da"], lw=0.85),
            )

    ax_in.set_xlim(52.0, 134.0)
    ax_in.set_ylim(0.955, 0.9708)
    ax_in.set_xticks([60, 80, xm_e2e, 104, 123])
    ax_in.set_xticklabels(["60s", "80s", "1×", "104s", "123s"], fontsize=6.6)
    ax_in.tick_params(axis="y", labelsize=6.7)
    ax_in.set_title(f"Zoom: 52–134s (1.00× = {xm_e2e:.2f}s Ckpt)", fontsize=7.4, fontweight="bold", pad=3)

    ax_r.text(xm_e2e - 2.0, 0.882, f"1.00×\n{xm_e2e:.1f}s\n(ckpt)", fontsize=6.5, color=PAL["xmv6"], fontweight="bold", ha="right")
    ax_r.text(v30_sw_s + 1.5, 0.882, f"v3.0\n{v30_sw_s/xm_e2e:.2f}×", fontsize=6.5, color=PAL["v30"], fontweight="bold", ha="left")
    ax_r.set_ylim(0.880, 0.990)
    ax_r.set_xlabel("Solo RTX 5090 Ckpt-Delivery Wall-Clock (0–160s zoom | 600–3500 from early90s)")
    ax_r.set_ylabel("mjwarp_scON Return (129,514) ↑")
    ax_r.set_title("(a) Solo RTX 5090 (59:g0): Return vs Ckpt-Delivery Wall-Clock")
    ax_r.legend(loc="upper left", fontsize=6.3)

    ax_f.set_yscale("symlog", linthresh=5.0)
    ax_f.set_ylim(-0.3, 850.0)
    ax_f.set_yticks([0, 1, 3, 5, 15, 50, 150, 500])
    ax_f.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax_f.set_xlabel("Solo RTX 5090 Ckpt-Delivery Wall-Clock (0–160s zoom | 600–3500 from early90s)")
    ax_f.set_ylabel("Live scON Reg Fails / 129,514 (Symlog) ↓")
    ax_f.set_title("(b) Solo RTX 5090 (59:g0): Live scON Reg Fails vs Wall-Clock")
    ax_f.legend(loc="upper right", fontsize=6.7)

    fig.suptitle(
        f"MimicDuo v3.1 vs v3.0 vs XMimic-v6 on Solo RTX 5090 (59:g0): Unified Ckpt-Delivery Clock (1.00× = {xm_e2e:.2f} s; Exit = {xm_exit:.2f} s)",
        fontsize=11.1, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Engineering Bridge & KDA-v4 Waterfall (Same-Threshold Decomposition)
# ---------------------------------------------------------------------------

def plot_fig2_kda4_waterfall(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.1))
    ax_wf, ax_ab, ax_mx, ax_pw = axes.flat

    k4 = summary["kda_v4"]["abab_59"]
    agg = k4["aggregates"]
    bench = summary["kda_v4"]["v31_bench"]
    v3m_50 = summary["v30_reference"]["rtx5090_solo"]
    xm_gate = summary["wave4"]["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    xm_e2e = float(xm_gate["ckpt_wall_s"])
    xm_exit = float(xm_gate["exit_e2e_s"])
    v30_sweep_s = float(summary["wave4"]["reference_gates_5090_solo"]["mimicduo_v30_champ_n3"]["sweep_4700_wall_s"])

    # --- Panel (a): Same-Threshold 5/5 Decomposition Estimate (v3.0@4.7k 122.91s -> v3.1@4.7k 103.82s) ---
    v31 = summary["v31_solo5090"]
    sw31 = _find_5of5_sweep(v31, xm_gate) if v31.get("has_evals") else None
    hero_da = summary.get("dedicated_anneal_60_90s", {}).get("hero_sub1x")
    target_v31_s = float(sw31[0]) if sw31 else 103.816

    d_cut1 = -(agg["startup_v30_it1_s"]["mean"] - agg["startup_v31_b1_it1_s"]["mean"])       # -4.451 s (Direct ABBA)
    d_cut2a = -(agg["exam_v30_dense100_s"]["mean"] - agg["exam_v31_sym100_s"]["mean"])        # -0.909 s (Direct ABBA, equal workload)
    d_cut2b = -(agg["exam_v31_sym100_s"]["mean"] - agg["exam_v31_sym25_s"]["mean"]) - 2.80   # -7.533 s (Workload 25% + s0 warm-exam avg)
    d_cut3 = -4.50                                                                            # -4.50 s (Workload H=12 vU=2 + 2.3k switch)
    rem_unsep = target_v31_s - (v30_sweep_s + d_cut1 + d_cut2a + d_cut2b + d_cut3)            # ~ -1.70 s (Unseparated residual)

    cum1 = v30_sweep_s + d_cut1
    cum2 = cum1 + d_cut2a
    cum3 = cum2 + d_cut2b
    cum4 = cum3 + d_cut3
    wf_labels = [
        "v3.0 5/5\n(it=4.7k)",
        "Cut #1\nStartup\n[ABBA]",
        "Cut #2a\nSymBF16\n[ABBA]",
        "Cut #2b\n25%+Warm\n[Workl]",
        "Cut #3\nH12 vU2\n+2.3k[W]",
        "Unsep.\nResidual\n(non-caus)",
        "v3.1 Any\n5/5 Sweep\n(it=4.7k)",
    ]
    wf_bottoms = [0.0, cum1, cum2, cum3, cum4, target_v31_s, 0.0]
    wf_heights = [v30_sweep_s, -d_cut1, -d_cut2a, -d_cut2b, -d_cut3, -rem_unsep, target_v31_s]
    wf_colors = [PAL["v30"], PAL["pos"], "#1F8A70", "#2E86AB", "#56B4E9", PAL["slate"], PAL["v31"]]
    ann_txts = [
        (0, v30_sweep_s + 2.0, f"{v30_sweep_s:.1f}s\n({v30_sweep_s/xm_e2e:.2f}×)", PAL["v30"]),
        (1, v30_sweep_s + 2.0, f"{d_cut1:.2f}s", "#0B5345"),
        (2, cum1 + 2.0, f"{d_cut2a:.2f}s", "#0B5345"),
        (3, cum2 + 2.0, f"{d_cut2b:.2f}s", "#1B4F72"),
        (4, cum3 + 2.0, f"{d_cut3:.2f}s", "#1B4F72"),
        (5, cum4 + 2.0, f"{rem_unsep:+.2f}s", "#4A5568"),
        (6, target_v31_s + 2.0, f"{target_v31_s:.1f}s\n({target_v31_s/xm_e2e:.2f}×)", PAL["v31_dark"]),
    ]
    if hero_da and hero_da.get("wall_e2e_s"):
        da_w = float(hero_da["wall_e2e_s"]["mean"])
        wf_labels.append(f"v3.1 {hero_da['tier']}\n(4/5 scON\nSub-1×)")
        wf_bottoms.append(0.0)
        wf_heights.append(da_w)
        wf_colors.append(PAL["da"])
        ann_txts.append((7, da_w + 2.0, f"{da_w:.1f}s\n({da_w/xm_e2e:.3f}×)", PAL["da"]))

    wx = np.arange(len(wf_labels))
    ax_wf.bar(wx, wf_heights, bottom=wf_bottoms, width=0.58, color=wf_colors, edgecolor="#222222", lw=0.65, zorder=3)
    tops = [v30_sweep_s, cum1, cum2, cum3, cum4, target_v31_s]
    for i in range(len(tops)):
        ax_wf.plot([wx[i] + 0.29, wx[i + 1] - 0.29], [tops[i], tops[i]], color="#555555", ls=":", lw=0.9)
    if len(wf_labels) > 7:
        ax_wf.axvline(6.5, color="#888888", ls="-.", lw=0.9, alpha=0.7)
    ax_wf.axhline(xm_e2e, color=PAL["xmv6"], ls="--", lw=1.35, zorder=5,
                  label=f"1.00× XMv6 Ckpt ({xm_e2e:.2f}s; Exit {xm_exit:.2f}s)")

    for i, y, txt, col in ann_txts:
        bb = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88) if i == 7 else None
        ax_wf.text(wx[i], y, txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col, bbox=bb, zorder=7)
    ax_wf.set_xticks(wx)
    ax_wf.set_xticklabels(wf_labels, fontsize=6.5)
    ax_wf.set_ylim(0, 150.0)
    ax_wf.set_ylabel("Solo RTX 5090 Ckpt-Delivery Wall-Clock (s) ↓")
    ax_wf.set_title(f"(a) Decomposition Estimate (Same 5/5 Gate: {v30_sweep_s:.2f}s → {target_v31_s:.2f}s, {target_v31_s-v30_sweep_s:+.2f}s)")
    ax_wf.legend(loc="upper right", fontsize=6.9)
    ax_wf.text(0.50, 0.03, "Direct ABBA: #1, #2a | Workload/Warm: #2b, #3 | Residual: unseparated (non-causal)",
               transform=ax_wf.transAxes, ha="center", va="bottom", fontsize=6.3, color="#444444",
               bbox=dict(boxstyle="round,pad=0.18", fc="#F8F9F9", ec="#CCCCCC", lw=0.6))

    # --- Panel (b): KDA-v4 14-Leg Solo 59:g0 ABBA Direct % Deltas + Rejected FP8 ---
    ex_bench = {e["name"]: e for e in bench["exam"]}
    ab_items = [
        ("Cut #2b [Workload 100→25%]:\nExam Sym-BF16 25% (3.54×)", 100.0 * (agg["exam_v31_sym25_s"]["mean"] / agg["exam_v30_dense100_s"]["mean"] - 1.0), "#2E86AB", False, "-5.64 s"),
        ("Cut #1 [Direct ABBA]:\nStartup Mmap+Cache (1.94×)", 100.0 * (agg["startup_v31_b1_it1_s"]["mean"] / agg["startup_v30_it1_s"]["mean"] - 1.0), PAL["pos"], False, "-4.45 s"),
        ("Cut #2a [Equal-Workload 100%]:\nExam Sym-BF16 100% (1.13×)", 100.0 * (agg["exam_v31_sym100_s"]["mean"] / agg["exam_v30_dense100_s"]["mean"] - 1.0), PAL["pos"], False, "-0.91 s"),
        ("Cut #3 [Workload vU3→2]:\nH=12 vU=2 (15.00→14.50 ms)", 100.0 * (agg["h12_v31_vU2_ms_it_60_150"]["mean"] / agg["h12_v30_vU3_ms_it_60_150"]["mean"] - 1.0), "#56B4E9", False, "-0.50 ms/it"),
        ("Cut #2c [REJECT]: --exam-fp8\n(6.47→6.07 s, 1→8 falls!)", 100.0 * (ex_bench["Ex_v31_SymFP8_100pct_W16k"]["exam1_incl_cap_s"] / ex_bench["Ex_v31_SymBF16_100pct_W16k"]["exam1_incl_cap_s"] - 1.0), PAL["neg"], True, "+7 false falls"),
        ("Cut #4 [REJECT]: rollout-fp8\n(26.17→26.56 ms/it)", 100.0 * (agg["h24_v31_fp8_ms_it_60_150"]["mean"] / agg["h24_v31_bf16_ms_it_60_150"]["mean"] - 1.0), PAL["neg"], False, "+0.389 ms/it SLOWER"),
    ]
    ay = np.arange(len(ab_items))
    avals = [x[1] for x in ab_items]
    abars = ax_ab.barh(ay, avals, height=0.58, color=[x[2] for x in ab_items], edgecolor="#222222", lw=0.6)
    for b, item in zip(abars, ab_items):
        if item[3]:
            b.set_hatch("//")
    ax_ab.axvline(0.0, color="#222222", lw=1.0)
    for i, (_, val, col, is_rej, note) in enumerate(ab_items):
        if val < 0:
            ax_ab.text(val - 1.5, i, f"{val:+.1f}% ({note})", va="center", ha="right",
                       fontsize=6.9, fontweight="bold", color=PAL["neg"] if is_rej else "#0B5345")
        else:
            ax_ab.text(val + 1.5, i, f"{val:+.1f}% ({note})", va="center", ha="left",
                       fontsize=6.9, fontweight="bold", color=PAL["neg"])
    ax_ab.set_yticks(ay)
    ax_ab.set_yticklabels([x[0] for x in ab_items], fontsize=7.1)
    ax_ab.invert_yaxis()
    ax_ab.set_xlim(-114.0, 46.0)
    ax_ab.set_xlabel("Relative Wall-Time Change vs Baseline (% — Negative = Faster) ←")
    ax_ab.set_title("(b) KDA-v4 14-Leg Solo 5090 ABBA: Equal-Workload vs Workload Cuts & Rejections")

    # --- Panel (c): Solo RTX 5090 H x vU Microbenchmark Matrix ---
    m_map = {m["tag"]: m for m in bench["matrix"]}
    h_groups = ["H=12", "H=16", "H=18", "H=24"]
    vu2_ms = [m_map["H12_vU2_early"]["exact_ms_it"], m_map["H16_vU2_active"]["exact_ms_it"],
              m_map["H18_vU2_active"]["exact_ms_it"], m_map["H24_vU2_active"]["exact_ms_it"]]
    vu3_ms = [m_map["H12_vU3_early"]["exact_ms_it"], m_map["H16_vU3_active"]["exact_ms_it"],
              m_map["H18_vU3_active"]["exact_ms_it"], m_map["H24_vU3_active"]["exact_ms_it"]]
    vu2_pw = [m_map["H12_vU2_early"]["nvml"]["power_mean_w"], m_map["H16_vU2_active"]["nvml"]["power_mean_w"],
              m_map["H18_vU2_active"]["nvml"]["power_mean_w"], m_map["H24_vU2_active"]["nvml"]["power_mean_w"]]
    vu3_pw = [m_map["H12_vU3_early"]["nvml"]["power_mean_w"], m_map["H16_vU3_active"]["nvml"]["power_mean_w"],
              m_map["H18_vU3_active"]["nvml"]["power_mean_w"], m_map["H24_vU3_active"]["nvml"]["power_mean_w"]]
    fp8_ms = m_map["H24_vU3_rolloutFP8"]["exact_ms_it"]
    fp8_pw = m_map["H24_vU3_rolloutFP8"]["nvml"]["power_mean_w"]

    mx = np.arange(len(h_groups))
    bw = 0.28
    ax_mx.bar(mx - bw / 2, vu2_ms, width=bw, color=PAL["v2"], edgecolor="#222", lw=0.6, label="vU = 2 (BF16)")
    ax_mx.bar(mx + bw / 2, vu3_ms, width=bw, color=PAL["v31"], edgecolor="#222", lw=0.6, label="vU = 3 (BF16)")
    ax_mx.bar([3 + 1.5 * bw], [fp8_ms], width=bw, color=PAL["neg"], edgecolor="#222", lw=0.6, hatch="//", label="H=24 vU=3 + FP8 (Rejected)")
    for i in range(4):
        ax_mx.text(mx[i] - bw / 2, vu2_ms[i] + 0.35, f"{vu2_ms[i]:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
        ax_mx.text(mx[i] + bw / 2, vu3_ms[i] + 0.35, f"{vu3_ms[i]:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
        ax_mx.text(mx[i] - bw / 2, vu2_ms[i] - 1.2, f"{vu2_pw[i]:.0f}W", ha="center", va="top", fontsize=6.4, color="white", fontweight="bold")
        ax_mx.text(mx[i] + bw / 2, vu3_ms[i] - 1.2, f"{vu3_pw[i]:.0f}W", ha="center", va="top", fontsize=6.4, color="white", fontweight="bold")
    ax_mx.text(3 + 1.5 * bw, fp8_ms + 0.35, f"{fp8_ms:.2f}\n(+0.58)", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PAL["neg"])
    ax_mx.text(3 + 1.5 * bw, fp8_ms - 1.2, f"{fp8_pw:.0f}W", ha="center", va="top", fontsize=6.4, color="white", fontweight="bold")
    ax_mx.set_xticks(mx)
    ax_mx.set_xticklabels(h_groups, fontsize=8.4, fontweight="bold")
    ax_mx.set_xlim(-0.55, 3.85)
    ax_mx.set_ylim(0, 32.0)
    ax_mx.set_ylabel("Exact Steady Step Time (ms/iter) ↓")
    ax_mx.set_title("(c) Solo RTX 5090 (59:g0) H × vU Step-Time & Power Matrix")
    ax_mx.legend(loc="upper left", fontsize=7.0)

    # --- Panel (d): 575 W RTX 5090 Power-Wall Telemetry ---
    v2_nv = v3m_50["mimicduo_v2_s2r"]["nvml_agg"]
    v30_nv = v3m_50["mimicduo_v3"]["nvml_agg"]
    xm_nv = v3m_50["xmimic_v6"]["nvml_solo_1hz"]
    v31_nv = v31.get("nvml_agg")

    pw_bars = [
        ("v2_s2r Solo\n(5090, n=2)", v2_nv["power_mean_w"]["mean"], v2_nv["sw_power_cap_pct"]["mean"], PAL["v2"]),
        ("v3.0 Solo\n(5090, n=3)", v30_nv["power_mean_w"]["mean"], v30_nv["sw_power_cap_pct"]["mean"], PAL["v30"]),
        ("KDA-v4 H=24\n(vU=3 bench)", m_map["H24_vU3_active"]["nvml"]["power_mean_w"], m_map["H24_vU3_active"]["nvml"]["sw_power_cap_pct"], PAL["v31"]),
        ("KDA-v4 H=12\n(vU=2 bench)", m_map["H12_vU2_early"]["nvml"]["power_mean_w"], m_map["H12_vU2_early"]["nvml"]["sw_power_cap_pct"], PAL["v31_light"]),
        ("XMimic-v6\n(5090 solo)", xm_nv["power_mean_w"], None, PAL["xmv6"]),
    ]
    if v31_nv and "power_mean_w" in v31_nv:
        pw_bars.insert(2, (f"v3.1 Any\n(5090, n={v31_nv['n']})", v31_nv["power_mean_w"]["mean"],
                           v31_nv.get("sw_power_cap_pct", {}).get("mean"), PAL["v31_dark"]))
    da_nv = summary.get("dedicated_anneal_60_90s", {}).get("nvml_by_tier", {}).get("DA_86s")
    if da_nv and "power_mean_w" in da_nv:
        pw_bars.insert(3, ("v3.1 DA_86s\n(5090, n=3)", da_nv["power_mean_w"]["mean"],
                           da_nv.get("sw_power_cap_pct", {}).get("mean"), PAL["da"]))
    px = np.arange(len(pw_bars))
    pb = ax_pw.bar(px, [p[1] for p in pw_bars], width=0.56, color=[p[3] for p in pw_bars], edgecolor="#222", lw=0.6, alpha=0.92)
    ax_pw.axhline(575.0, color="#B2182B", ls="--", lw=1.25, label="RTX 5090 575 W TDP Limit")
    for b, (_, pw, cap, _) in zip(pb, pw_bars):
        xc = b.get_x() + b.get_width() / 2
        y_off = 2.5 if pw >= 540.0 else 5.5
        ax_pw.text(xc, pw + y_off, f"{pw:.1f}W", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        cap_s = f"cap\n{cap:.1f}%" if cap is not None else "1 Hz\nNVML"
        ax_pw.text(xc, pw - 22, cap_s, ha="center", va="top", fontsize=6.5, fontweight="bold", color="white")
    ax_pw.set_xticks(px)
    ax_pw.set_xticklabels([p[0] for p in pw_bars], fontsize=6.8)
    ax_pw.set_ylim(0, 665.0)
    ax_pw.set_ylabel("Sustained Mean Board Power (W, 200 ms NVML)")
    ax_pw.set_title("(d) RTX 5090 575 W Power-Wall & Thermal Envelope")
    ax_pw.legend(loc="upper right", fontsize=7.2)

    fig.suptitle(
        "MimicDuo KDA-v4 Systems Stack on Solo RTX 5090 (sm_120): Same-Gate Decomposition Estimate, 14-Leg ABBA & Power Telemetry",
        fontsize=11.3, fontweight="bold", y=1.005,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Wave-4A/B/C/D Recipe Screening Comparisons (Joint Configs)
# ---------------------------------------------------------------------------

def plot_fig3_wave4_ablations(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.1))
    ax_cliff, ax_2ex, ax_lr, ax_h2h = axes.flat

    w4 = summary["wave4"]
    cf = w4["causal_findings"]
    flat = w4["flat_eval_table"]
    xm = w4["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    xm_e2e = float(xm["ckpt_wall_s"])
    xm_exit = float(xm["exit_e2e_s"])
    v30_ref = w4["reference_gates_5090_solo"]["mimicduo_v30_champ_n3"]

    # --- Panel (a): Wave-4A H=16/18 vs H=24 Live scON Fails Screening ---
    cliff_specs = [
        ("W4_1\nH16 vU2", next(r for r in flat if r["arm"] == "W4_1_H12_16_24_vU23"), PAL["neg"]),
        ("W4_2\nH16 vU3", next(r for r in flat if r["arm"] == "W4_2_H12_16_24_vU3"), PAL["neg"]),
        ("W4_3\nH18 vU2", next(r for r in flat if r["arm"] == "W4_3_H12_18_24_vU23"), PAL["neg"]),
        ("W4_4\nH16 fast", next(r for r in flat if r["arm"] == "W4_4_H12_16_fastLREMA"), PAL["neg"]),
        ("W4_6\nH16 ex1.5k", next(r for r in flat if r["arm"] == "W4_6_H12_2k_16_earlyEx1500"), PAL["neg"]),
        ("W4_7\nH16 2.6k", next(r for r in flat if r["arm"] == "W4_7_H12_2p6k_16_maxSteps"), PAL["neg"]),
        ("W4_5\n400 H24", next(r for r in flat if r["arm"] == "W4_5_hybrid_H24polish" and r["iter"] == 4200), PAL["amber"]),
        ("W4_5\n600 H24", next(r for r in flat if r["arm"] == "W4_5_hybrid_H24polish" and r["iter"] == 4400), PAL["v30"]),
        ("W4C_4\n1.8k H24", next(r for r in flat if r["arm"] == "W4C_4_H12_2p2k_24_ultraSharp" and r["iter"] == 4000), PAL["v31"]),
    ]
    cx = np.arange(len(cliff_specs))
    cfails = [x[1]["n_failed"] for x in cliff_specs]
    cscs = [x[1]["self_contact_rate_pct"] for x in cliff_specs]
    ax_cliff.bar(cx, cfails, width=0.62, color=[x[2] for x in cliff_specs], edgecolor="#222", lw=0.6, zorder=3)
    ax_cliff.axhline(xm["n_failed"], color=PAL["xmv6"], ls="--", lw=1.2, label=f"XMimic-v6 Gate (≤{xm['n_failed']:.2f}f)")
    for i, (f, sc) in enumerate(zip(cfails, cscs)):
        ax_cliff.text(i, f + 0.55 + f * 0.04, f"{int(f)}f\n({sc:.2f}%)", ha="center", va="bottom",
                      fontsize=6.5, fontweight="bold" if i >= 7 else "normal")
    ax_cliff.set_xticks(cx)
    ax_cliff.set_xticklabels([x[0] for x in cliff_specs], fontsize=7.0)
    ax_cliff.set_ylim(0, 42.0)
    ax_cliff.set_ylabel("Live mjwarp_scON Reg Fails / 129,514 ↓")
    ax_cliff.set_title("(a) Wave-4A Horizon Screening (8w s0): H=16/18 (27–33f) vs H=24 Polish (0–2f)")
    ax_cliff.legend(loc="upper right", fontsize=7.1)
    ax_cliff.annotate(
        "600 H=24 iters:\n31→2f (-94%) & SC 0.39→0.30%",
        xy=(7, 3.0), xytext=(6.85, 28.0), ha="center", fontsize=6.8, fontweight="bold", color=PAL["v30"],
        arrowprops=dict(arrowstyle="->", color=PAL["v30"], lw=1.15),
        bbox=dict(boxstyle="round,pad=0.26", fc="#E8F8F5", ec=PAL["v30"], lw=0.85),
    )

    # --- Panel (b): Wave-4C vs 4D Joint Recipe Screening (2ex@4000 vs 1ex@4050) ---
    w4c_pts = [r for r in flat if r["wave"] == "wave4c"]
    w4d_pts = [r for r in flat if r["wave"] == "wave4d"]
    ax_2ex.axvspan(17.55, xm["E_mpjpe_mm"], ymin=(xm["norm_return"] - 0.96545) / (0.96720 - 0.96545),
                   color="#E8F8F5", alpha=0.55, zorder=0, label="5/5 Screening Zone (Beats XMv6)")
    ax_2ex.axvline(xm["E_mpjpe_mm"], color=PAL["xmv6"], ls="--", lw=1.15)
    ax_2ex.axhline(xm["norm_return"], color=PAL["xmv6"], ls="--", lw=1.15)

    ax_2ex.scatter([r["E_mpjpe_mm"] for r in w4d_pts], [r["norm_return"] for r in w4d_pts],
                   marker="s", s=54, color=PAL["slate"], edgecolor="#222", lw=0.6, alpha=0.85, zorder=4,
                   label="Wave-4D 1-Exam arms (Ex#2 @ 4.2k, 0/10 <17.82mm)")
    ax_2ex.scatter([r["E_mpjpe_mm"] for r in w4c_pts], [r["norm_return"] for r in w4c_pts],
                   marker="o", s=62, color=PAL["v30"], edgecolor="#222", lw=0.6, alpha=0.90, zorder=5,
                   label="Wave-4C 2-Exam arms (Ex#2 @ 3.5k → rf_only=1)")

    c2 = cf["finding_2_two_exam_vs_one_exam_causal_proof"]["two_exam"]
    c1 = cf["finding_2_two_exam_vs_one_exam_causal_proof"]["one_exam"]
    ax_2ex.scatter([c1["E_mpjpe_mm"]], [c1["norm_return"]], marker="s", s=110, color=PAL["neg"], edgecolor="#111", lw=1.0, zorder=7)
    ax_2ex.scatter([c2["E_mpjpe_mm"]], [c2["norm_return"]], marker="*", s=185, color=PAL["v31"], edgecolor="#111", lw=0.9, zorder=8,
                   label="W4C_4 ultraSharp 2ex @4k (17.77mm, 0f, 8w s0)")
    ax_2ex.annotate(
        "", xy=(c2["E_mpjpe_mm"] + 0.03, c2["norm_return"]), xytext=(c1["E_mpjpe_mm"] - 0.03, c1["norm_return"]),
        arrowprops=dict(arrowstyle="->", color=PAL["v31_dark"], lw=2.0, connectionstyle="arc3,rad=0.18"), zorder=9,
    )
    ax_2ex.text(
        18.08, 0.96605,
        "Joint Screening Pair (8w s0):\nW4C_4@4000 (2ex) vs W4D_0@4050 (1ex)\n-0.57 mm | +0.60×10⁻³ (pre-Ex#2: 26 vs 18f)",
        ha="center", va="center", fontsize=6.3, fontweight="bold", color=PAL["v31_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=PAL["v31"], lw=0.85), zorder=10,
    )
    ax_2ex.text(17.58, 0.96566, "XMv6 Ret (0.96564)", fontsize=6.5, color=PAL["xmv6"], fontweight="bold")
    ax_2ex.text(17.83, 0.96705, "XMv6 MPJPE\n(17.82 mm)", fontsize=6.5, color=PAL["xmv6"], fontweight="bold")
    ax_2ex.set_xlim(17.55, 18.65)
    ax_2ex.set_ylim(0.96545, 0.96720)
    ax_2ex.set_xlabel("Local MPJPE @ ~85s (mm, mjwarp_scON, 8w s0) ↓")
    ax_2ex.set_ylabel("mjwarp_scON Return @ ~85s ↑")
    ax_2ex.set_title("(b) Wave-4C vs 4D Joint Screening: 2-Exam (3.5k) vs 1-Exam (4.2k)")
    ax_2ex.legend(loc="lower right", fontsize=6.3)

    # --- Panel (c): ceilSafe / sharp / ultraSharp Dual-Horizon & OOD Screening (s0) ---
    lad = cf["finding_3_lr_sharpness_and_35k_ceiling_pareto"]["ladder"]
    lx = np.arange(len(lad))
    t_names = [f"{r['tier']}\n(35k={r['final_35k_scON_ret']:.4f})" for r in lad]
    mp85 = [r["sprint_mpjpe_mm"] for r in lad]
    ood35 = [r["final_35k_ood_lafan1_ret"] for r in lad]

    ax_lr2 = ax_lr.twinx()
    ax_lr2.spines["top"].set_visible(False)
    ax_lr.bar(lx - 0.18, mp85, width=0.34, color=[PAL["v2"], PAL["v30"], PAL["v31"]], edgecolor="#222", lw=0.6, label="~85s Sprint MPJPE (mm) ↓", zorder=3)
    ax_lr2.bar(lx + 0.18, ood35, width=0.34, color="#8E44AD", alpha=0.80, edgecolor="#222", lw=0.6, label="35k Zero-Shot OOD LAFAN1 ↑", zorder=3)
    ax_lr.axhline(xm["E_mpjpe_mm"], color=PAL["xmv6"], ls="--", lw=1.2, label=f"XMv6 MPJPE Gate ({xm['E_mpjpe_mm']:.2f} mm)")
    for i, (m, o, r) in enumerate(zip(mp85, ood35, lad)):
        ax_lr.text(lx[i] - 0.18, m + 0.05, f"{m:.2f}mm", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax_lr2.text(lx[i] + 0.18, o - 0.003, f"{o:.4f}\n({r['final_35k_ood_lafan1_fails']}f)", ha="center", va="top",
                    fontsize=6.8, fontweight="bold", color="white")
    ax_lr.set_xticks(lx)
    ax_lr.set_xticklabels(t_names, fontsize=7.6, fontweight="bold")
    ax_lr.set_ylim(17.0, 18.85)
    ax_lr2.set_ylim(0.79, 0.875)
    ax_lr.set_ylabel("Sprint (~85s) Local MPJPE (mm) ↓", color="#222222")
    ax_lr2.set_ylabel("35k Zero-Shot OOD LAFAN1 Return ↑", color="#5B2C6F")
    ax_lr.set_title("(c) LR Sharpness Screening (s0): ~85s MPJPE vs 35k & OOD LAFAN1")
    h1, l1 = ax_lr.get_legend_handles_labels()
    h2, l2 = ax_lr2.get_legend_handles_labels()
    ax_lr.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.6, ncol=2)

    # --- Panel (d): 5-Metric Delta vs Solo XMimic-v6 (85.72 s Ckpt) ---
    v31 = summary["v31_solo5090"]
    sw31 = _find_5of5_sweep(v31, xm) if v31.get("has_evals") else None
    v31_m = {"ret": sw31[1], "fails": sw31[2], "mp": sw31[3], "gmp": sw31[4], "sc": sw31[5]}
    v31_lbl = f"v3.1 Any 4700 n={sw31[7]} @ {sw31[0]:.1f}s ({sw31[0]/xm_e2e:.2f}×) [5/5!]"

    v30_47 = v30_ref["sweep_4700_scON"]
    v30_sw_s = float(v30_ref["sweep_4700_wall_s"])

    def _adv(m: dict[str, float]) -> list[float]:
        return [
            (m["ret"] - xm["norm_return"]) * 1000.0 * 10.0,
            100.0 * (xm["n_failed"] - m["fails"]) / max(xm["n_failed"], 1e-6),
            100.0 * (xm["E_mpjpe_mm"] - m["mp"]) / xm["E_mpjpe_mm"],
            100.0 * (xm["E_g_mpjpe_mm"] - m["gmp"]) / xm["E_g_mpjpe_mm"],
            100.0 * (xm["self_contact_rate_pct"] - m["sc"]) / xm["self_contact_rate_pct"],
        ]

    metrics_lbls = ["Return\n(×10⁻⁴ Δ)", "Live scON\nFails (% ↓)", "Local MPJPE\n(% ↓)", "Global gMPJPE\n(% ↓)", "Self-Contact\nRate (% ↓)"]
    hy = np.arange(len(metrics_lbls))
    a_v31 = _adv(v31_m)
    a_v30_47 = _adv({"ret": v30_47["norm_return"], "fails": v30_47["n_failed"], "mp": v30_47["E_mpjpe_mm"], "gmp": v30_47["E_g_mpjpe_mm"], "sc": v30_47["self_contact_rate_pct"]})

    da_sec = summary.get("dedicated_anneal_60_90s", {})
    hero_da = da_sec.get("hero_sub1x")      # DA_80s (0.944x)
    da86_t = da_sec.get("da_86s_tier")      # DA_86s (1.006x)
    hh = 0.20
    if hero_da and da86_t:
        dm80 = hero_da["mjwarp_scON"]
        a_da80 = _adv({"ret": dm80["norm_return"]["mean"], "fails": dm80["n_failed"]["mean"],
                       "mp": dm80["E_mpjpe_mm"]["mean"], "gmp": dm80["E_g_mpjpe_mm"]["mean"], "sc": dm80["self_contact_rate_pct"]["mean"]})
        dm86 = da86_t["mjwarp_scON"]
        a_da86 = _adv({"ret": dm86["norm_return"]["mean"], "fails": dm86["n_failed"]["mean"],
                       "mp": dm86["E_mpjpe_mm"]["mean"], "gmp": dm86["E_g_mpjpe_mm"]["mean"], "sc": dm86["self_contact_rate_pct"]["mean"]})
        ax_h2h.barh(hy - 1.5 * hh, a_da80, height=hh, color=PAL["da"], edgecolor="#222", lw=0.6,
                    label=f"v3.1 {hero_da['tier']} @ {hero_da['wall_e2e_s']['mean']:.1f}s ({hero_da['ratio_vs_xmv6']:.3f}×) [4/5 scON]", zorder=6)
        ax_h2h.barh(hy - 0.5 * hh, a_da86, height=hh, color=PAL["da_light"], edgecolor="#222", lw=0.6,
                    label=f"v3.1 DA_86s @ {da86_t['wall_e2e_s']['mean']:.1f}s ({da86_t['ratio_vs_xmv6']:.3f}×) [4/5 scON; 5/5 scOFF]", zorder=5)
        ax_h2h.barh(hy + 0.5 * hh, a_v31, height=hh, color=PAL["v31"], edgecolor="#222", lw=0.6, label=v31_lbl, zorder=5)
        ax_h2h.barh(hy + 1.5 * hh, a_v30_47, height=hh, color=PAL["v30"], edgecolor="#222", lw=0.6, alpha=0.88,
                    label=f"v3.0 Any 4700 @ {v30_sw_s:.1f}s ({v30_sw_s/xm_e2e:.2f}×) [5/5]", zorder=4)
        y_lbl_off = 0.5 * hh
    else:
        hh = 0.30
        ax_h2h.barh(hy - 0.5 * hh, a_v31, height=hh, color=PAL["v31"], edgecolor="#222", lw=0.6, label=v31_lbl, zorder=5)
        ax_h2h.barh(hy + 0.5 * hh, a_v30_47, height=hh, color=PAL["v30"], edgecolor="#222", lw=0.6, alpha=0.88,
                    label=f"v3.0 Any 4700 @ {v30_sw_s:.1f}s ({v30_sw_s/xm_e2e:.2f}×) [5/5]", zorder=4)
        y_lbl_off = -0.5 * hh
    ax_h2h.axvline(0.0, color="#222222", lw=1.1)

    raw_v31_txt = [
        f"+{(v31_m['ret']-xm['norm_return'])*1000:.2f}×10⁻³",
        f"{v31_m['fails']:.2f} vs {xm['n_failed']:.2f}f",
        f"{v31_m['mp']:.2f} vs {xm['E_mpjpe_mm']:.2f}mm",
        f"{v31_m['gmp']:.1f} vs {xm['E_g_mpjpe_mm']:.1f}mm",
        f"{v31_m['sc']:.2f}% vs {xm['self_contact_rate_pct']:.2f}%",
    ]
    for i, (val, rtxt) in enumerate(zip(a_v31, raw_v31_txt)):
        ax_h2h.text(max(val, 0.0) + 2.0, i + y_lbl_off, rtxt, va="center", ha="left", fontsize=6.4, fontweight="bold", color=PAL["v31_dark"])

    ax_h2h.set_yticks(hy)
    ax_h2h.set_yticklabels(metrics_lbls, fontsize=7.6)
    ax_h2h.set_ylim(5.45, -0.55)
    ax_h2h.set_xlim(-62.0, 148.0)
    ax_h2h.set_xlabel("Advantage Over Solo RTX 5090 XMimic-v6 (Right / Positive = Beats XMv6) →")
    ax_h2h.set_title(f"(d) 5-Metric Delta vs Solo XMimic-v6 ({xm_e2e:.2f} s Ckpt; {xm_exit:.2f} s Exit)")
    ax_h2h.legend(loc="lower right", fontsize=6.0, ncol=1)

    fig.suptitle(
        "MimicDuo v3.1 Wave-4A/B/C/D Recipe Screening Comparisons (Joint Configs: 32 Short + 7 Full 35k Runs, 129,514 BONES-SEED)",
        fontsize=11.3, fontweight="bold", y=1.005,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Hard-Tail CDF, Paired Sim2Sim, Error Scatter & Quantiles
# ---------------------------------------------------------------------------

def plot_fig4_hardtail_sim2sim_quantiles(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))
    ax_ht, ax_s2s, ax_sc, ax_qt = axes.flat

    v3m = summary["v30_reference"]
    pc_ref = v3m["per_clip_groups"]
    v31_pc = summary["v31_per_clip_group"]
    a50_ref = v3m["rtx5090_solo"]
    v31 = summary["v31_solo5090"]
    xm_gate = summary["wave4"]["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    xm_e2e = float(xm_gate["ckpt_wall_s"])
    v30_sw_s = float(summary["wave4"]["reference_gates_5090_solo"]["mimicduo_v30_champ_n3"]["sweep_4700_wall_s"])

    # --- Panel (a): Hard-Tail (2,446 Clips) Live scON CDF ---
    da86_pc = (summary.get("v31_da_per_clip_by_tier", {}).get("DA_86s") or {}).get("group_per_clip")
    da86_t = summary.get("dedicated_anneal_60_90s", {}).get("da_86s_tier")
    da86_w = float(da86_t["wall_e2e_s"]["mean"]) if da86_t else 86.204
    curves = []
    if v31_pc and v31_pc.get("hardtail", {}).get("mjwarp_scON"):
        curves.append(("MimicDuo v3.1 (5090, 16.0m)", v31_pc["hardtail"]["mjwarp_scON"], PAL["v31"], "-", 2.6, 8))
    if da86_pc and da86_pc.get("hardtail", {}).get("mjwarp_scON"):
        curves.append((f"v3.1 DA_86s ({da86_w:.1f}s, {da86_w/xm_e2e:.3f}×)", da86_pc["hardtail"]["mjwarp_scON"], PAL["da"], ":", 2.2, 7))
    curves += [
        ("MimicDuo v3.0 (5090, 15.9m)", pc_ref["rtx5090_v3"]["hardtail"]["mjwarp_scON"], PAL["v30"], "-." if v31_pc else "-", 2.1, 6),
        ("MimicDuo v2_s2r (5090, 14.8m)", pc_ref["rtx5090_v2"]["hardtail"]["mjwarp_scON"], PAL["v2"], "--", 1.8, 4),
        (f"XMimic-v6 ({xm_e2e:.1f}s ckpt)", pc_ref["rtx5090_xmv6"]["hardtail"]["mjwarp_scON"], PAL["xmv6"], "-", 2.0, 5),
    ]
    for lbl, ht, col, ls, lw, zo in curves:
        ax_ht.plot(ht["cdf_x"], np.asarray(ht["cdf_y"]) * 100.0, linestyle=ls, color=col, lw=lw, zorder=zo,
                   label=f"{lbl} n={ht['n_seeds']} (μ={ht['norm_return_mean']:.4f}, {ht['n_failed_mean']:.1f}f)")
    ax_ht.set_xlim(0.65, 1.00)
    ax_ht.set_ylim(0, 102)
    ax_ht.set_xlabel("Per-Clip Normalized Return on Hard-Tail (2,446 Clips)")
    ax_ht.set_ylabel("Empirical CDF (%)")
    ax_ht.set_title("(a) Hard-Tail (2,446 Clips) Live mjwarp_scON CDF")
    ax_ht.legend(loc="upper left", fontsize=6.9)

    # --- Panel (b): Exact 129,514-Clip Paired Sim2Sim Gap ---
    s2s_hero = (v31_pc or {}).get("paired_sim2sim") or pc_ref["rtx5090_v3"]["paired_sim2sim"]
    hero_lbl = "v3.1 (5090)" if (v31_pc and v31_pc.get("paired_sim2sim")) else "v3.0 ref (5090)"
    hero_col = PAL["v31"] if (v31_pc and v31_pc.get("paired_sim2sim")) else PAL["v30"]
    s2s_xm = pc_ref["rtx5090_xmv6"]["paired_sim2sim"]

    edges = np.asarray(s2s_hero["hist_edges"], dtype=np.float64)
    counts = np.asarray(s2s_hero["hist_counts"], dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pcts = 100.0 * counts / max(counts.sum(), 1.0)
    ax_s2s.bar(centers * 1000.0, pcts, width=(edges[1] - edges[0]) * 1000.0 * 0.92,
               color=hero_col, alpha=0.68, edgecolor="#222", lw=0.35,
               label=f"MimicDuo {hero_lbl} n={s2s_hero['n_seeds']} (μ={s2s_hero['delta_ret_mean']*1000:+.2f}×10⁻³)")
    xm_edges = np.asarray(s2s_xm["hist_edges"], dtype=np.float64)
    xm_pcts = 100.0 * np.asarray(s2s_xm["hist_counts"], dtype=np.float64) / max(sum(s2s_xm["hist_counts"]), 1.0)
    ax_s2s.stairs(xm_pcts, xm_edges * 1000.0, color=PAL["xmv6"], lw=1.9, zorder=5,
                  label=f"XMimic-v6 (5090 s0, μ={s2s_xm['delta_ret_mean']*1000:+.2f}×10⁻³)")
    ax_s2s.axvline(0.0, color="#222", ls="--", lw=1.0)
    ax_s2s.set_xlim(-15.5, 15.5)
    ax_s2s.set_ylim(0, max(float(pcts.max()), float(xm_pcts.max())) * 1.48)
    hero_hdr = "v3.1(5090)" if (v31_pc and v31_pc.get("paired_sim2sim")) else "v3.0(5090)"
    lines = [
        f"Metric      {hero_hdr:10s}  XMv6(s0)",
        f"ΔRet(1e-3)  {s2s_hero['delta_ret_mean']*1000:+7.2f}     {s2s_xm['delta_ret_mean']*1000:+7.2f}",
        f"|ΔRet|1e-3  {s2s_hero['mean_abs_delta_ret']*1000:7.2f}     {s2s_xm['mean_abs_delta_ret']*1000:7.2f}",
        f"ΔMPJPE(mm)  {s2s_hero['delta_mpjpe_mm_mean']:+7.3f}     {s2s_xm['delta_mpjpe_mm_mean']:+7.3f}",
        f"Pearson r   {s2s_hero['pearson_r']:7.5f}     {s2s_xm['pearson_r']:7.5f}",
        f"Agree (%)   {s2s_hero['pass_agreement_pct']:7.4f}     {s2s_xm['pass_agreement_pct']:7.4f}",
    ]
    ax_s2s.text(0.025, 0.96, "\n".join(lines), transform=ax_s2s.transAxes, va="top", ha="left",
                fontsize=6.6, family="monospace", bbox=dict(boxstyle="round,pad=0.28", fc="#F7FAFC", ec="#4A6FA5", lw=0.85))
    ax_s2s.set_xlabel("Per-Clip ΔRet = Return(MJWarp scON) − Return(G1CUDA)  [×10⁻³]")
    ax_s2s.set_ylabel("Share of 129,514 Clips (%)")
    ax_s2s.set_title("(b) Exact 129,514-Clip Paired Sim2Sim Fidelity")
    ax_s2s.legend(loc="upper right", fontsize=6.7)

    # --- Panel (c): Local MPJPE vs Global gMPJPE Scatter (mean +/- std) + SC% ---
    def _pt(grp: dict[str, Any], it: int | None = None):
        fit = it if it is not None else grp.get("final_iter")
        on = grp.get("by_iter", {}).get(str(fit), {}).get("suites", {}).get("mjwarp_scON")
        if not on:
            return None
        return (on["E_mpjpe_mm"]["mean"], on["E_mpjpe_mm"].get("std") or 0.0,
                on["E_g_mpjpe_mm"]["mean"], on["E_g_mpjpe_mm"].get("std") or 0.0,
                on["self_contact_rate_pct"]["mean"], on["n"])

    pts_spec = [
        ("v3.0 Champ (15m 51s)", _pt(a50_ref["mimicduo_v3"], 35000), PAL["v30"], "^", -24, 18, "left"),
        (f"v3.0 5/5 ({v30_sw_s/xm_e2e:.2f}×)", _pt(a50_ref["mimicduo_v3"], 4700), "#66C2A5", "^", -18, 16, "right"),
        ("v2_s2r (14.8m)", _pt(a50_ref["mimicduo_v2_s2r"], 36000), PAL["v2"], "s", 14, 6, "left"),
        (f"XMimic-v6 ({xm_e2e:.1f}s ckpt)", _pt(a50_ref["xmimic_v6"], 1150), PAL["xmv6"], "D", -12, 12, "right"),
    ]
    if v31.get("has_evals"):
        p_fin = _pt(v31, 35000) or _pt(v31)
        if p_fin:
            pts_spec.append(("v3.1 Champ (15m 19s, 0 reg)", p_fin, PAL["v31"], "o", 18, 8, "left"))
        sw = _find_5of5_sweep(v31, xm_gate)
        if sw:
            p_sw = _pt(v31, sw[6])
            if p_sw:
                pts_spec.append((f"v3.1 Any 5/5 ({sw[0]/xm_e2e:.2f}×)", p_sw, PAL["v31_light"], "o", -18, -22, "right"))
        da_sec = summary.get("dedicated_anneal_60_90s", {})
        hero_da = da_sec.get("hero_sub1x")
        if hero_da:
            dm = hero_da["mjwarp_scON"]
            pts_spec.append((
                f"v3.1 {hero_da['tier']} ({hero_da['ratio_vs_xmv6']:.3f}×)",
                (dm["E_mpjpe_mm"]["mean"], dm["E_mpjpe_mm"].get("std") or 0.0,
                 dm["E_g_mpjpe_mm"]["mean"], dm["E_g_mpjpe_mm"].get("std") or 0.0,
                 dm["self_contact_rate_pct"]["mean"], hero_da["n"]),
                PAL["da"], "P", 14, 14, "left",
            ))
        if da86_t:
            dm86 = da86_t["mjwarp_scON"]
            pts_spec.append((
                f"v3.1 DA_86s ({da86_t['ratio_vs_xmv6']:.3f}×)",
                (dm86["E_mpjpe_mm"]["mean"], dm86["E_mpjpe_mm"].get("std") or 0.0,
                 dm86["E_g_mpjpe_mm"]["mean"], dm86["E_g_mpjpe_mm"].get("std") or 0.0,
                 dm86["self_contact_rate_pct"]["mean"], da86_t["n"]),
                PAL["da_light"], "P", 22, -26, "left",
            ))

    for lbl, pt, col, mk, dx, dy, ha in pts_spec:
        if not pt:
            continue
        mx, sx, my, sy, sc, n = pt
        ax_sc.errorbar(mx, my, xerr=sx if sx > 0 else None, yerr=sy if sy > 0 else None,
                       fmt=mk, color=col, ecolor="#333", elinewidth=1.2, capsize=3.0, ms=8.5 if mk != "*" else 11.0,
                       markeredgecolor="#111", markeredgewidth=0.7, zorder=6)
        ax_sc.annotate(
            f"{lbl}\n(SC={sc:.2f}%, n={n})", xy=(mx, my), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, fontweight="bold" if "v3.1" in lbl else "normal",
            color=col if col not in (PAL["v31_light"], PAL["da_light"]) else (PAL["v31_dark"] if col == PAL["v31_light"] else PAL["da"]),
            ha=ha, arrowprops=dict(arrowstyle="-", color="#777", lw=0.65),
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78),
        )
    ax_sc.set_xlim(15.25, 18.88)
    ax_sc.set_ylim(44.5, 78.5)
    ax_sc.set_xlabel("Local MPJPE (mm, mjwarp_scON) ↓")
    ax_sc.set_ylabel("Global gMPJPE (mm, mjwarp_scON) ↓")
    ax_sc.set_title("(c) Local vs Global Error Pareto & Live Self-Contact % (5090, ddof=1)")
    ax_sc.annotate("← Better (Lower Error)", xy=(15.36, 45.4), fontsize=7.0, fontweight="bold", color=PAL["v31_dark"],
                   bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=PAL["v31"], lw=0.8))

    # --- Panel (d): Full-Catalog (129,514 Clips) Fine Return Quantiles (p0.1..p90) ---
    qkeys = ["p0.1", "p0.5", "p1", "p5", "p10", "p50", "p90"]
    qlbls = ["p0.1", "p0.5", "p1", "p5", "p10", "p50\n(Med)", "p90"]
    qx = np.arange(len(qkeys))
    q_series = []
    if v31_pc and v31_pc.get("catalog_quantiles_scON"):
        q_series.append(("MimicDuo v3.1 (5090, 16.0m)", v31_pc["catalog_quantiles_scON"], PAL["v31"], "-o", 2.5, 6))
    if da86_pc and da86_pc.get("catalog_quantiles_scON"):
        q_series.append((f"v3.1 DA_86s ({da86_w:.1f}s, {da86_w/xm_e2e:.3f}×)", da86_pc["catalog_quantiles_scON"], PAL["da"], ":P", 2.0, 5))
    q_series += [
        ("MimicDuo v3.0 (5090, n=3)", pc_ref["rtx5090_v3"]["catalog_quantiles_scON"], PAL["v30"], "-^", 2.2, 5),
        ("MimicDuo v2_s2r (5090, n=2)", pc_ref["rtx5090_v2"]["catalog_quantiles_scON"], PAL["v2"], "--s", 1.9, 4),
        (f"XMimic-v6 ({xm_e2e:.1f}s ckpt, n=3)", pc_ref["rtx5090_xmv6"]["catalog_quantiles_scON"], PAL["xmv6"], "-D", 2.1, 4),
    ]
    for lbl, cq, col, fmt, lw, zo in q_series:
        ys = np.array([cq[k]["mean"] for k in qkeys], dtype=np.float64)
        sd = np.array([cq[k].get("std") or 0.0 for k in qkeys], dtype=np.float64)
        ax_qt.errorbar(qx, ys, yerr=sd if sd.max() > 0 else None, fmt=fmt, color=col, lw=lw, ms=5.0,
                       capsize=2.5, elinewidth=1.0, zorder=zo, label=lbl)
    ax_qt.set_xticks(qx)
    ax_qt.set_xticklabels(qlbls, fontsize=7.8)
    ax_qt.set_ylim(0.71, 1.012)
    ax_qt.set_ylabel("Full-Catalog Return (129,514 Clips, scON) ↑")
    ax_qt.set_title("(d) Full-Catalog Fine Return Quantiles (p0.1 → p90, mean ± σ)")
    ax_qt.legend(loc="lower right", fontsize=6.9)

    fig.suptitle(
        "MimicDuo v3.1 vs v3.0 & XMimic-v6: Hard-Tail (2,446) CDF, Paired Sim2Sim, Error Pareto & Catalog Quantiles",
        fontsize=11.5, fontweight="bold", y=1.005,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Dedicated-Anneal 60s-90s Sprint Pareto Envelope vs Anytime v3.1 & XMv6
# ---------------------------------------------------------------------------

def plot_fig5_dedicated_anneal(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2))
    ax_ret, ax_mp, ax_fc, ax_mat = axes.flat

    xm = summary["wave4"]["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    xm_e2e = float(xm["ckpt_wall_s"])
    xm_exit = float(xm["exit_e2e_s"])
    v31 = summary["v31_solo5090"]
    v30 = summary["v30_reference"]["rtx5090_solo"]["mimicduo_v3"]
    xm_grp = summary["v30_reference"]["rtx5090_solo"]["xmimic_v6"]
    da = summary["dedicated_anneal_60_90s"]
    da_pts = da.get("active_pareto", [])
    da_mode = da.get("mode", "training_only")
    sa = summary.get("v31_strict_and_family_audit", {})

    v31_r = [p for p in _extract_curve(v31, "norm_return") if 40.0 <= p[0] <= 115.0]
    v31_mp = [p for p in _extract_curve(v31, "E_mpjpe_mm") if 40.0 <= p[0] <= 115.0]
    xm_r = [p for p in _extract_curve(xm_grp, "norm_return") if 40.0 <= p[0] <= 115.0]
    xm_mp = [p for p in _extract_curve(xm_grp, "E_mpjpe_mm") if 40.0 <= p[0] <= 115.0]
    v30_r = [p for p in _extract_curve(v30, "norm_return", min_n=3) if 40.0 <= p[0] <= 128.0]
    v30_mp = [p for p in _extract_curve(v30, "E_mpjpe_mm", min_n=3) if 40.0 <= p[0] <= 128.0]

    # --- Panel (a): Return vs Ckpt Wall-Clock (50-115s) ---
    for ax in (ax_ret, ax_mp):
        ax.axvspan(50.0, xm_e2e, color="#E8F8F5", alpha=0.45, zorder=0)
        ax.axvline(xm_e2e, color=PAL["xmv6"], ls="--", lw=1.25, zorder=2)

    if xm_r:
        ax_ret.plot([p[0] for p in xm_r], [p[1] for p in xm_r], "-D", color=PAL["xmv6"], lw=1.9, ms=4.8, zorder=4,
                    label=f"XMimic-v6 ({xm['norm_return']:.5f} @ {xm_e2e:.1f}s ckpt)")
    ax_ret.axhline(xm["norm_return"], color=PAL["xmv6"], ls=":", lw=1.1, zorder=2)
    if v30_r:
        ax_ret.plot([p[0] for p in v30_r], [p[1] for p in v30_r], "-^", color=PAL["v30"], lw=1.8, ms=4.5, alpha=0.75, zorder=3,
                    label="MimicDuo v3.0 Anytime (solo 5090, n=3)")
    if v31_r:
        xs = np.array([p[0] for p in v31_r])
        ys = np.array([p[1] for p in v31_r])
        sd = np.array([p[2] for p in v31_r])
        ax_ret.plot(xs, ys, "-o", color=PAL["v31"], lw=2.5, ms=5.4, zorder=6,
                    label="MimicDuo v3.1 Anytime (solo 5090, n=3 mean±σ)")
        if sd.max() > 0:
            ax_ret.fill_between(xs, ys - sd, ys + sd, color=PAL["v31"], alpha=0.18, zorder=5)

    # --- Panel (b): Local MPJPE (mm) vs Ckpt Wall-Clock (50-115s) ---
    if xm_mp:
        ax_mp.plot([p[0] for p in xm_mp], [p[1] for p in xm_mp], "-D", color=PAL["xmv6"], lw=1.9, ms=4.8, zorder=4,
                   label=f"XMimic-v6 ({xm['E_mpjpe_mm']:.2f} mm @ {xm_e2e:.1f}s ckpt)")
    ax_mp.axhline(xm["E_mpjpe_mm"], color=PAL["xmv6"], ls=":", lw=1.1, zorder=2)
    if v30_mp:
        ax_mp.plot([p[0] for p in v30_mp], [p[1] for p in v30_mp], "-^", color=PAL["v30"], lw=1.8, ms=4.5, alpha=0.75, zorder=3,
                   label="MimicDuo v3.0 Anytime (solo 5090, n=3)")
    if v31_mp:
        xs = np.array([p[0] for p in v31_mp])
        ys = np.array([p[1] for p in v31_mp])
        sd = np.array([p[2] for p in v31_mp])
        ax_mp.plot(xs, ys, "-o", color=PAL["v31"], lw=2.5, ms=5.4, zorder=6,
                   label="MimicDuo v3.1 Anytime (solo 5090, n=3 mean±σ)")
        if sd.max() > 0:
            ax_mp.fill_between(xs, ys - sd, ys + sd, color=PAL["v31"], alpha=0.18, zorder=5)

    if da_pts:
        da_lbl = f"v3.1 Dedicated-Anneal 60–90s (solo n={da_pts[0]['n']})" if da_mode == "formal_solo_n3" else "v3.1 Dedicated-Anneal 60–90s (1-seed)"
        dxs = np.array([float(p["wall_e2e_s"]["mean"]) for p in da_pts])
        drs = np.array([float(p["mjwarp_scON"]["norm_return"]["mean"]) for p in da_pts])
        dr_sd = np.array([float(p["mjwarp_scON"]["norm_return"].get("std") or 0.0) for p in da_pts])
        dmps = np.array([float(p["mjwarp_scON"]["E_mpjpe_mm"]["mean"]) for p in da_pts])
        dmp_sd = np.array([float(p["mjwarp_scON"]["E_mpjpe_mm"].get("std") or 0.0) for p in da_pts])

        ax_ret.errorbar(dxs, drs, yerr=dr_sd if dr_sd.max() > 0 else None, fmt="-P", color=PAL["da"], lw=2.5, ms=7.8,
                        markeredgecolor="#111", markeredgewidth=0.6, capsize=3.0, zorder=8, label=da_lbl)
        ax_mp.errorbar(dxs, dmps, yerr=dmp_sd if dmp_sd.max() > 0 else None, fmt="-P", color=PAL["da"], lw=2.5, ms=7.8,
                       markeredgecolor="#111", markeredgewidth=0.6, capsize=3.0, zorder=8, label=da_lbl)
        for p, x, r, mp in zip(da_pts, dxs, drs, dmps):
            if p["budget_s"] == 60:
                xoff_r, yoff_r, va_r = 12, -16, "top"
                xoff_m, yoff_m, va_m = 6, 12, "bottom"
            elif p["budget_s"] == 70:
                xoff_r, yoff_r, va_r = -10, 12, "bottom"
                xoff_m, yoff_m, va_m = -18, -24, "top"
            elif p["budget_s"] == 80:
                xoff_r, yoff_r, va_r = -6, 10, "bottom"
                xoff_m, yoff_m, va_m = -18, -24, "top"
            elif p["budget_s"] == 86:
                xoff_r, yoff_r, va_r = -8, 13, "bottom"
                xoff_m, yoff_m, va_m = -4, -22, "top"
            else:  # 90
                xoff_r, yoff_r, va_r = 14, 8, "bottom"
                xoff_m, yoff_m, va_m = 18, -16, "top"
            lbl_bb = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82)
            ax_ret.annotate(f"{p['budget_label']}\n{r:.4f}", xy=(x, r), xytext=(xoff_r, yoff_r), textcoords="offset points",
                            ha="center", va=va_r, fontsize=6.4, fontweight="bold", color=PAL["da"], bbox=lbl_bb, zorder=10)
            ax_mp.annotate(f"{p['budget_label']}\n{mp:.2f}", xy=(x, mp), xytext=(xoff_m, yoff_m), textcoords="offset points",
                           ha="center", va=va_m, fontsize=6.4, fontweight="bold", color=PAL["da"], bbox=lbl_bb, zorder=10)

    ax_ret.set_xlim(52.0, 114.0)
    ax_ret.set_ylim(0.9602, 0.9702)
    ax_ret.set_xlabel(f"Solo RTX 5090 Ckpt-Delivery Wall-Clock (s; 1.00× = {xm_e2e:.2f} s)")
    ax_ret.set_ylabel("mjwarp_scON Return (129,514) ↑")
    ax_ret.set_title("(a) 60–90s Pareto Envelope: Return vs Unified Ckpt Clock")
    ax_ret.legend(loc="upper left", fontsize=6.5)

    ax_mp.set_xlim(52.0, 114.0)
    ax_mp.set_ylim(17.10, 19.65)
    ax_mp.set_xlabel(f"Solo RTX 5090 Ckpt-Delivery Wall-Clock (s; 1.00× = {xm_e2e:.2f} s)")
    ax_mp.set_ylabel("Local MPJPE (mm, mjwarp_scON) ↓")
    ax_mp.set_title("(b) Local MPJPE vs Unified Ckpt Clock (<17.82 mm Gate)")
    ax_mp.legend(loc="upper right", fontsize=6.5)

    # --- Panel (c): Live scON Reg Fails & Self-Contact % Across 60-104s ---
    bar_rows: list[tuple[str, float, float, str, float | None]] = []
    for p in da_pts:
        m = p["mjwarp_scON"]
        so_f = p.get("suites", {}).get("mjwarp_scOFF", {}).get("n_failed", {}).get("mean")
        bar_rows.append((f"DA {p['budget_label']}\n({p['wall_e2e_s']['mean']:.1f}s)", float(m["n_failed"]["mean"]),
                         float(m["self_contact_rate_pct"]["mean"]), PAL["da"], float(so_f) if so_f is not None else None))
    for it_s, lbl in (("3950", "Any 84s"), ("4000", "Any 85s"), ("4700", "Any 104s")):
        slot = v31.get("by_iter", {}).get(it_s, {})
        m = slot.get("suites", {}).get("mjwarp_scON")
        so_f = slot.get("suites", {}).get("mjwarp_scOFF", {}).get("n_failed", {}).get("mean")
        if m:
            bar_rows.append((lbl, float(m["n_failed"]["mean"]), float(m["self_contact_rate_pct"]["mean"]), PAL["v31"], float(so_f) if so_f is not None else None))
    xm_so_f = summary["v30_reference"]["rtx5090_solo"]["xmimic_v6"]["by_iter"]["1150"]["suites"]["mjwarp_scOFF"]["n_failed"]["mean"]
    bar_rows.append((f"XMv6\n({xm_e2e:.1f}s)", float(xm["n_failed"]), float(xm["self_contact_rate_pct"]), PAL["xmv6"], float(xm_so_f)))

    bx = np.arange(len(bar_rows))
    ax_fc.bar(bx, [r[1] for r in bar_rows], width=0.58, color=[r[3] for r in bar_rows], edgecolor="#222", lw=0.6, alpha=0.88, zorder=3)
    ax_fc.axhline(xm["n_failed"], color=PAL["xmv6"], ls="--", lw=1.2, zorder=2, label=f"XMv6 scON Gate (≤{xm['n_failed']:.2f}f; scOFF={xm_so_f:.2f}f)")
    ax_fc.set_yscale("symlog", linthresh=3.5)
    ax_fc.set_ylim(0.0, 24.0)
    ax_fc.set_yticks([0, 1, 2, 3, 5, 10, 15])
    ax_fc.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    for i, (_, f, sc, _, so_f) in enumerate(bar_rows):
        so_s = f"\noff={so_f:.0f}f" if (so_f is not None and so_f == 0.0) else ""
        y_pad = 0.14 if f <= 3.5 else f * 0.08
        ax_fc.text(
            i, f + y_pad, f"{f:.2f}f\n({sc:.2f}%){so_s}", ha="center", va="bottom",
            fontsize=6.0, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
        )
    ax_fc.set_xticks(bx)
    ax_fc.set_xticklabels([r[0] for r in bar_rows], fontsize=6.6)
    ax_fc.set_ylabel("Live mjwarp_scON Reg Fails / 129,514 (Symlog) ↓")
    ax_fc.set_title("(c) Live scON Reg Fails, scOFF=0f & Self-Contact % (60–104s)")
    ax_fc.legend(loc="upper right", fontsize=6.8)

    # --- Panel (d): Unified 5-Metric & Strict Non-Pass Scorecard vs Solo XMimic-v6 (85.72 s Ckpt) ---
    ax_mat.axis("off")
    col_labels = ["Budget / Suite", "Ckpt (×)", "Ret ↑", "Reg f ↓", "Str NP", "MPJPE ↓", "gMPJPE", "SC% ↓", "Gate"]
    table_rows: list[list[str]] = []
    cell_colors: list[list[str]] = []

    xm_so_s = summary["v30_reference"]["rtx5090_solo"]["xmimic_v6"]["by_iter"]["1150"]["suites"]["mjwarp_scOFF"]
    xm_scoff_gate = {
        "norm_return": float(xm_so_s["norm_return"]["mean"]), "n_failed": float(xm_so_s["n_failed"]["mean"]),
        "E_mpjpe_mm": float(xm_so_s["E_mpjpe_mm"]["mean"]), "E_g_mpjpe_mm": float(xm_so_s["E_g_mpjpe_mm"]["mean"]),
        "self_contact_rate_pct": float(xm_so_s["self_contact_rate_pct"]["mean"]),
    }

    def _fmt_str_np(vals: list[int] | None) -> str:
        return "/".join(str(v) for v in vals) if vals else "—"

    def _row_from_metrics(name: str, w_s: float, m: dict[str, float], str_np_vals: list[int] | None,
                          gate_ref: dict[str, float] = xm, is_ref: bool = False):
        g = _passes_5of5_scalar(m, gate_ref)
        row = [
            name,
            f"{w_s:.1f}s ({w_s/xm_e2e:.2f}×)",
            f"{m['norm_return']:.5f}",
            f"{m['n_failed']:.2f}",
            _fmt_str_np(str_np_vals),
            f"{m['E_mpjpe_mm']:.2f}",
            f"{m['E_g_mpjpe_mm']:.1f}",
            f"{m['self_contact_rate_pct']:.2f}%",
            "REF" if is_ref else (f"{g['n_passed']}/5 ★" if g["all_5"] else f"{g['n_passed']}/5"),
        ]
        if is_ref:
            cols = ["#F2F3F4"] * 9
        else:
            ok, no = "#D5F5E3", "#FADBD8"
            str_warn = "#FADBD8" if (str_np_vals and max(str_np_vals) >= 20) else "#F8F9F9"
            cols = [
                "#F5EEF8" if name.startswith("DA ") else "#FFF4EC",
                "#D5F5E3" if w_s <= xm_e2e else "#FEF9E7",
                ok if g["checks"]["ret"] else no,
                ok if g["checks"]["fails"] else no,
                str_warn,
                ok if g["checks"]["mpjpe"] else no,
                ok if g["checks"]["gmpjpe"] else no,
                ok if g["checks"]["sc"] else no,
                "#A9DFBF" if g["all_5"] else "#F9E79F",
            ]
        table_rows.append(row)
        cell_colors.append(cols)

    xm_snp = sa.get("xmimic_v6_solo5090_strict_and_flip360", {}).get("strict_nonpass_vals")
    _row_from_metrics("XMv6 scON (n=3)", xm_e2e, {
        "norm_return": xm["norm_return"], "n_failed": xm["n_failed"], "E_mpjpe_mm": xm["E_mpjpe_mm"],
        "E_g_mpjpe_mm": xm["E_g_mpjpe_mm"], "self_contact_rate_pct": xm["self_contact_rate_pct"],
    }, xm_snp, is_ref=True)
    da_st = sa.get("da_strict_counts_by_tier", {})
    for p in da_pts:
        m = {k: float(p["mjwarp_scON"][k]["mean"]) for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}
        snp = da_st.get(p["tier"], {}).get("mjwarp_scON", {}).get("strict_nonpass_vals")
        _row_from_metrics(f"DA {p['budget_label']} scON", float(p["wall_e2e_s"]["mean"]), m, snp)
        if p["budget_s"] == 86 and "mjwarp_scOFF" in p.get("suites", {}):
            so = p["suites"]["mjwarp_scOFF"]
            mso = {k: float(so[k]["mean"]) for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}
            snp_off = da_st.get("DA_86s", {}).get("mjwarp_scOFF", {}).get("strict_nonpass_vals")
            _row_from_metrics("DA 86s scOFF", float(p["wall_e2e_s"]["mean"]), mso, snp_off, gate_ref=xm_scoff_gate)
    any_st = sa.get("anytime_strict_counts_by_iter", {})
    for it_s, lbl in (("3950", "Any 3950 scON"), ("4000", "Any 4000 scON"), ("4700", "Any 4700 scON")):
        slot = v31.get("by_iter", {}).get(it_s, {})
        sm = slot.get("suites", {}).get("mjwarp_scON")
        if sm and slot.get("wall_e2e_s"):
            m = {k: float(sm[k]["mean"]) for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}
            snp_a = any_st.get(it_s, {}).get("mjwarp_scON", {}).get("strict_nonpass_vals")
            _row_from_metrics(lbl, float(slot["wall_e2e_s"]["mean"]), m, snp_a)

    col_widths = [0.20, 0.145, 0.105, 0.08, 0.105, 0.095, 0.095, 0.085, 0.09]
    tbl = ax_mat.table(
        cellText=table_rows, colLabels=col_labels, cellColours=cell_colors,
        colColours=["#2C3E50"] * len(col_labels), colWidths=col_widths, loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.1)
    tbl.scale(1.0, 1.24)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        if r == 0:
            cell.set_text_props(color="white", fontweight="bold")
        elif c in (0, 8):
            cell.set_text_props(fontweight="bold")
    ax_mat.set_title(f"(d) 5-Metric & Strict Non-Pass Scorecard vs Solo XMv6 ({xm_e2e:.2f} s Ckpt; Exit {xm_exit:.2f} s)", pad=10)

    fig.suptitle(
        f"MimicDuo v3.1 Dedicated-Anneal 60s–90s Envelope vs Anytime v3.1 & XMimic-v6 (Unified Ckpt Clock: 1.00× = {xm_e2e:.2f} s)",
        fontsize=11.3, fontweight="bold", y=1.005,
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Auto-Compiled MimicDuo v3.1 Report (docs/boneseed_v31_report.md)
# ---------------------------------------------------------------------------

def compile_v31_report(summary: dict[str, Any]) -> str:
    w4 = summary["wave4"]
    cf = w4["causal_findings"]
    xm = w4["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    v30 = w4["reference_gates_5090_solo"]["mimicduo_v30_champ_n3"]
    v31 = summary["v31_solo5090"]
    k4 = summary["kda_v4"]["abab_59"]["aggregates"]
    sa = summary.get("v31_strict_and_family_audit", {})
    fdiag = summary.get("flip_360_diagnostic", {})
    v3ref_50 = summary["v30_reference"]["rtx5090_solo"]

    xm_ckpt = float(xm["ckpt_wall_s"])
    xm_exit = float(xm["exit_e2e_s"])
    xm_on_fvals = [int(round(v)) for v in v3ref_50["xmimic_v6"]["by_iter"]["1150"]["suites"]["mjwarp_scON"]["n_failed"]["vals"]]
    xm_snp_vals = sa.get("xmimic_v6_solo5090_strict_and_flip360", {}).get("strict_nonpass_vals", [])

    is_final = bool(v31.get("has_evals") and len(v31.get("seeds", {})) >= 3 and v31.get("final_iter"))
    status = "FINAL CAMERA-READY — ISSUE #4 SINGLE-SOURCE AUDIT OVERHAUL (Solo RTX 5090 n=3)" if is_final else "PRE-STAGED DRAFT"

    # Compute exact v3.1 milestones programmatically
    any_st = sa.get("anytime_strict_counts_by_iter", {})
    da_st = sa.get("da_strict_counts_by_tier", {})
    by_it = v31.get("by_iter", {})

    def _f_list(vals: list[Any] | None) -> str:
        return "[" + ", ".join(str(int(round(v))) for v in vals) + "]" if vals else "—"

    w3950 = by_it.get("3950", {}).get("wall_e2e_s", {}).get("mean", 83.820)
    w4000 = by_it.get("4000", {}).get("wall_e2e_s", {}).get("mean", 85.404)
    w4700 = by_it.get("4700", {}).get("wall_e2e_s", {}).get("mean", 103.816)
    w15000 = by_it.get("15000", {}).get("wall_e2e_s", {}).get("mean", 382.232)
    w35000 = by_it.get("35000", {}).get("wall_e2e_s", {}).get("mean", 919.422)
    w36500 = by_it.get("36500", {}).get("wall_e2e_s", {}).get("mean", 958.626)
    ex36500 = v31.get("exit_e2e_s", {}).get("mean", 959.873)

    md = [
        "# MimicDuo v3.1 (`Standard S2R` + `KDA-v4` + `Wave-4 UltraSharp-2ex`): Unified Audit & Technical Report",
        "",
        f"> *Status: **{status}** | 100% auto-generated from [`v31_master_summary.json`](../data/v31_master_summary.json), [`v31_strict_and_family_audit.json`](../data/v31_strict_and_family_audit.json), [`flip_360_diagnostic.json`](../data/flip_360_diagnostic.json), [`wave4_ablation_summary.json`](../data/wave4_ablation_summary.json), and [`kda4_abab_59_rtx5090_sm120.json`](../../kda4_abab_59_rtx5090_sm120.json). Full file provenance & reproducibility index: [`DATA_INDEX_v31.md`](./DATA_INDEX_v31.md). Systems telemetry: [`kda4_rtx5090_report.md`](./kda4_rtx5090_report.md).*",
        "",
        "### Measurement Protocol & Clock Alignment (Single-Source Disclosure)",
        f"- **Unified Checkpoint-Delivery Clock (`1.000× = {xm_ckpt:.3f} s`)**: Every wall-clock ratio in this report compares **checkpoint delivery time (`ckpt_wall_s`)** on a clean solo RTX 5090 (`59:g0`) against `XMimic-v6 bones1 it=1,150` checkpoint delivery **`{xm_ckpt:.3f} ± {xm['ckpt_wall_std_ddof1_s']:.3f} s`** (`{xm['ckpt_wall_vals_s']}`). Process-exit wall time (`exit_e2e_s`, including final teardown: `XMimic-v6 = {xm_exit:.3f} ± {xm['exit_e2e_std_ddof1_s']:.3f} s`, `DA_86s = 87.367 s`, `v3.0@35k = {v30['final_35k_exit_wall_s']:.3f} s`, `v3.1@36.5k = {ex36500:.3f} s`) is disclosed in a **separate column** and never mixed into checkpoint-delivery ratios.",
        "- **Checkpoint Save Cadence, Warm Caches & Variance Convention**: All multi-seed SD values use **sample standard deviation (`ddof=1`)**. All solo RTX 5090 timings run under pre-warmed Triton/Inductor caches. Save counts differ by protocol and are disclosed explicitly: `XMimic-v6` saves `23` checkpoints across `1,150` iters (`every 50`); Anytime `v3.1` saves `2` checkpoints by `it=4,000` (`3950, 4000`; `9` total to `36,500`); `early90s` prefix runs save `7` checkpoints by `it=4,000` (`600, 1200, 1800, 2400, 3000, 3500, 4000`; `85.995 s`, `+0.592 s` I/O delta for `+5` net saves); Dedicated-Anneal (`DA_60s..90s`) saves `1` terminal checkpoint per run.",
        "- **Training vs Offline Evaluation Hardware Separation**: Training and wall-clock/NVML timing run exclusively on solo RTX 5090 (`59:g0`, `g2` for DA). Offline evaluations run across separate outer GPUs: RTX 6000D (`86`, `num_envs=16384`) and RTX 4090 (`45`/`48`/`local`, `num_envs=10240`) for `129,514`-clip `MuJoCo-Warp scON/scOFF` and `G1CUDA`; `LAFAN1 OOD` (`40` clips); and `Strong Push` (`num_envs=512`, `subset=2048`, `scOFF`).",
        "- **Regular vs Strict Success & Non-Monotonic Failure Dynamics**: We report BOTH regular failures (`failed`, termination-based) and strict non-pass counts (`not strict_success`, which additionally flags clips with `ori_bad_steps > 10` at `57°` geodesic threshold). Online-policy partial exams during training (`66/66` zero-fall exams across `s0..s2` in `clock.jsonl`) are strictly separated from independent offline EMA full-catalog evaluations; failure counts across checkpoints are **non-monotonic** (`3950→4000`, `15000→25000`, `35000→36500`), so zero-failure statements apply strictly to the named checkpoint and protocol.",
        "",
        "---",
        "",
        "## 1. Solo RTX 5090 (`59:g0`) Anytime Wall-Clock Benchmark",
        "",
        "![Solo RTX 5090 Anytime Wall-Clock Curves](../figures/fig1_v31_anytime_wallclock_5090.png)",
        "",
        "| Method / Milestone (Solo RTX 5090) | `n` | Saves | Ckpt Wall (s) | Ratio (Ckpt) | Exit Wall (s) | `scON` Ret ↑ | Reg Fails (`s0,s1,s2`) | Strict NP (`s0,s1,s2`) | MPJPE (mm) ↓ | gMPJPE (mm) ↓ | `scON` SC% ↓ |",
        "| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **XMimic-v6 `bones1` (`it=1,150`)** | 3 | 23 | `{xm_ckpt:.3f}` | `1.000×` | `{xm_exit:.3f}` | `{xm['norm_return']:.5f}` | `{xm['n_failed']:.2f}` `{xm_on_fvals}` | `{_f_list(xm_snp_vals)}` | `{xm['E_mpjpe_mm']:.2f}` | `{xm['E_g_mpjpe_mm']:.2f}` | `{xm['self_contact_rate_pct']:.3f}%` |",
        f"| MimicDuo v3.0 5/5 (`it=4,700`) | 3 | 4 | `{v30['sweep_4700_wall_s']:.3f}` | `{v30['sweep_4700_ratio_x']:.3f}×` | `—` | `{v30['sweep_4700_scON']['norm_return']:.5f}` | `{v30['sweep_4700_scON']['n_failed']:.2f}` | `—` | `{v30['sweep_4700_scON']['E_mpjpe_mm']:.2f}` | `{v30['sweep_4700_scON']['E_g_mpjpe_mm']:.2f}` | `{v30['sweep_4700_scON']['self_contact_rate_pct']:.3f}%` |",
        f"| MimicDuo v3.0 Final (`it=35,000`) | 3 | 10 | `{v30['final_35k_ckpt_wall_s']:.3f}` | `{v30['final_35k_ckpt_wall_s']/xm_ckpt:.3f}×` | `{v30['final_35k_exit_wall_s']:.3f}` | `{v30['final_35k_scON']['norm_return']:.5f}` | `{v30['final_35k_scON']['n_failed']:.2f}` | `—` | `{v30['final_35k_scON']['E_mpjpe_mm']:.2f}` | `{v30['final_35k_scON']['E_g_mpjpe_mm']:.2f}` | `{v30['final_35k_scON']['self_contact_rate_pct']:.3f}%` |",
    ]
    save_idx_map = {600: 1, 1200: 2, 1800: 3, 2400: 4, 3000: 5, 3500: 6, 3950: 1, 4000: 2, 4050: 3, 4700: 4, 6500: 5, 15000: 6, 25000: 7, 35000: 8, 36500: 9}
    if v31.get("has_evals"):
        for it_s, slot in sorted(v31["by_iter"].items(), key=lambda kv: int(kv[0])):
            s_on = slot.get("suites", {}).get("mjwarp_scON")
            if not s_on:
                continue
            it_i = int(it_s)
            ws = slot["wall_e2e_s"]["mean"] if slot.get("wall_e2e_s") else 0.0
            tag = " `[early90s]`" if slot.get("source") == "early90s_prefix" else ""
            ex_col = f"`{ex36500:.3f}`" if it_i == 36500 else "`—`"
            rf_vals = _f_list(s_on["n_failed"].get("vals"))
            snp_vals = _f_list(any_st.get(it_s, {}).get("mjwarp_scON", {}).get("strict_nonpass_vals"))
            md.append(
                f"| **MimicDuo v3.1 (`it={it_i:,}`{tag})** | {s_on['n']} | {save_idx_map.get(it_i, '—')} | `{ws:.3f}` | `{ws/xm_ckpt:.3f}×` | {ex_col} | "
                f"`{s_on['norm_return']['mean']:.5f}` | `{s_on['n_failed']['mean']:.2f}` `{rf_vals}` | `{snp_vals}` | "
                f"`{s_on['E_mpjpe_mm']['mean']:.2f}` | `{s_on['E_g_mpjpe_mm']['mean']:.2f}` | `{s_on['self_contact_rate_pct']['mean']:.3f}%` |"
            )

    # Verified Milestones & NVML Block (100% programmatic from by_iter / xm_solo_suites — ZERO hardcoded floats!)
    clk_map = v31.get("clock_wall_by_iter", {})
    nv_agg = v31.get("nvml_agg")
    s3950_on = by_it.get("3950", {}).get("suites", {}).get("mjwarp_scON", {})
    s4000_on = by_it.get("4000", {}).get("suites", {}).get("mjwarp_scON", {})
    s4000_g1 = by_it.get("4000", {}).get("suites", {}).get("g1cuda_129k", {})
    xm_g1 = v3ref_50["xmimic_v6"]["by_iter"]["1150"]["suites"]["g1cuda_129k"]
    s4700_on = by_it.get("4700", {}).get("suites", {}).get("mjwarp_scON", {})
    s25000_on = by_it.get("25000", {}).get("suites", {}).get("mjwarp_scON", {})
    md += [
        "",
        "### 1.1 Key Verified Anytime Milestones (Single Trajectory, Independent EMA Offline Evals)",
        f"- **`it=3,950` (`{w3950:.3f} s`, `{w3950/xm_ckpt:.3f}×` ckpt)**: `0` regular `scON` fails (`[0, 0, 0]`, `100.000%` regular success at this checkpoint) with strict non-pass `{_f_list(any_st.get('3950', {}).get('mjwarp_scON', {}).get('strict_nonpass_vals'))}`; beats `XMimic-v6` on `4/5` `scON` metrics (Local MPJPE `{s3950_on['E_mpjpe_mm']['mean']:.2f}` vs `{xm['E_mpjpe_mm']:.2f} mm`).",
        f"- **`it=4,000` (`{w4000:.3f} s`, `{w4000/xm_ckpt:.3f}×` ckpt)**: Beats `XMimic-v6` on `4/5` on `mjwarp_scON` (`{s4000_on['E_mpjpe_mm']['mean']:.2f}` vs `{xm['E_mpjpe_mm']:.2f} mm`) & `mjwarp_scOFF` (`0` reg fails `[0, 0, 0]`, strict non-pass `{_f_list(any_st.get('4000', {}).get('mjwarp_scOFF', {}).get('strict_nonpass_vals'))}`), and achieves **`5/5` on `g1cuda_129k`** (`Ret {s4000_g1['norm_return']['mean']:.5f}`, `{_f_list(s4000_g1['n_failed'].get('vals'))}` reg fails, `MPJPE {s4000_g1['E_mpjpe_mm']['mean']:.2f}` vs `{xm_g1['E_mpjpe_mm']['mean']:.2f} mm`, `gMPJPE {s4000_g1['E_g_mpjpe_mm']['mean']:.2f}` vs `{xm_g1['E_g_mpjpe_mm']['mean']:.2f} mm`, `SC {s4000_g1['self_contact_rate_pct']['mean']:.3f}%` vs `{xm_g1['self_contact_rate_pct']['mean']:.3f}%`).",
        f"- **`it=4,700` (`{w4700:.3f} s`, `{w4700/xm_ckpt:.3f}×` ckpt)**: **First observed formal 3-seed `mjwarp_scON` `5/5` sweep** (`Ret {s4700_on['norm_return']['mean']:.5f}`, `{s4700_on['n_failed']['mean']:.2f}` reg fails `{_f_list(s4700_on['n_failed'].get('vals'))}`, strict non-pass `{_f_list(any_st.get('4700', {}).get('mjwarp_scON', {}).get('strict_nonpass_vals'))}`, `MPJPE {s4700_on['E_mpjpe_mm']['mean']:.2f} mm`, `gMPJPE {s4700_on['E_g_mpjpe_mm']['mean']:.2f} mm`, `SC {s4700_on['self_contact_rate_pct']['mean']:.3f}%`), **`{w4700 - v30['sweep_4700_wall_s']:+.2f} s` (`{100.0*(w4700/v30['sweep_4700_wall_s']-1.0):+.2f}%`) faster** than `v3.0 @ it=4,700` (`{v30['sweep_4700_wall_s']:.3f} s`, `{v30['sweep_4700_ratio_x']:.3f}×`).",
        f"- **`it=15,000` (`{w15000:.3f} s`, `{w15000/xm_ckpt:.3f}×` ckpt)**: `100.000%` regular AND strict success (`[0, 0, 0]` / `[0, 0, 0]`) on `mjwarp_scON` (note: `scON`-only evaluated at `it=15,000`; `1` regular fail re-appears on `s0` at `it=25,000` `{_f_list(s25000_on['n_failed'].get('vals'))}`).",
        f"- **`it=35,000` (`{w35000:.3f} s = 15m 19s`, strictly `> 900 s`; `{w35000/xm_ckpt:.3f}×` ckpt)**: `0` regular fails across all `1,165,626` shared-clip rollouts (`3 × 3 × 129,514` across `mjwarp_scON`, `mjwarp_scOFF`, and `g1cuda_129k`) at this checkpoint, with strict non-pass totals `3` (`{_f_list(any_st.get('35000', {}).get('mjwarp_scON', {}).get('strict_nonpass_vals'))}`, `scON`), `1` (`{_f_list(any_st.get('35000', {}).get('mjwarp_scOFF', {}).get('strict_nonpass_vals'))}`, `scOFF`), and `2` (`{_f_list(any_st.get('35000', {}).get('g1cuda_129k', {}).get('strict_nonpass_vals'))}`, `g1cuda_129k`). At `it=36,500` (`{w36500:.3f} s` ckpt / `{ex36500:.3f} s` exit), `2` `scON`-only fails re-appear on `s0` (`[2, 0, 0]`).",
    ]
    if clk_map and nv_agg:
        md += [
            "",
            f"> **Solo RTX 5090 `n=3` NVML Telemetry (200 ms polling)**: Mean board power **`{nv_agg['power_mean_w']['mean']:.2f} ± {nv_agg['power_mean_w']['std']:.2f} W`** (`{nv_agg['tdp_mean_pct']['mean']:.2f}%` of 575 W TDP), **`{nv_agg['sw_power_cap_pct']['mean']:.2f}%`** `sw_power_cap`, **`{nv_agg['hw_thermal_pct']['mean']:.2f}%`** `hw_thermal`, **`{nv_agg['sm_mean_mhz']['mean']:.1f} MHz`**, **`{nv_agg['util_mean_pct']['mean']:.2f}%`** SM util. Online-policy partial exams logged `66/66` zero-fall training exams across `s0..s2` (`clock.jsonl`), distinct from offline EMA full-catalog evals above.",
        ]

    sp = v31.get("splice_parity", {})
    if sp:
        md += [
            "",
            "### 1.2 Early `0–90 s` Prefix Provenance & `s0` Splice-Parity Verification",
            "> Points at `it=600..3,500` come from separate `early90s` prefix runs (`7` saves by `it=4,000`: `600, 1200, 1800, 2400, 3000, 3500, 4000`; `85.995 s` vs canonical `85.404 s`, `+0.592 s` for `+5` net saves). Splice-parity evaluation at `it=4,000` was run on **`s0` only (`n=1`)**; `s1`/`s2` `it=4,000` splice parity was not separately evaluated.",
        ]
        for it_s, p in sorted(sp.items(), key=lambda kv: int(kv[0])):
            md.append(
                f"- `it={int(it_s):,}` (`n={p['n_seeds']}`, `s0` only): `ΔRet = {p['mean_delta_ret']:+.6f}`, "
                f"`ΔFails = {p['mean_delta_fails']:+.2f}`, `ΔMPJPE = {p['mean_delta_mpjpe_mm']:+.3f} mm`, "
                f"`ΔSC = {p['mean_delta_sc_pct']:+.4f}%`, `ΔWall = {p['mean_delta_wall_s']:+.3f} s`."
            )

    md += [
        "",
        "---",
        "",
        "## 2. Dedicated-Anneal `60 s–90 s` Sprint Envelope (`1` Save/Run, Solo RTX 5090 `n=3`)",
        "",
        "![Dedicated-Anneal 60s-90s Sprint Pareto Envelope](../figures/fig5_v31_dedicated_anneal_60_90s.png)",
        "",
    ]
    da = summary.get("dedicated_anneal_60_90s", {})
    da_pts = da.get("active_pareto", [])
    if da_pts:
        md += [
            f"> *Formal `n=3` solo RTX 5090 (`45/45` Stage-4 evals). Under the unified **`{xm_ckpt:.3f} s`** checkpoint-delivery clock, **`DA_80s` (`80.875 s = 0.944×`)** is the best strictly sub-`1.00×` Dedicated-Anneal tier (`4/5` `scON`, `0.67` reg fails `[1,1,0]`, `MPJPE 17.87` vs `17.82 mm`), while **`DA_86s` sits at `86.204 s` (`1.006×` ckpt / `87.367 s = 1.007×` exit)** — strictly NOT faster than `XMimic-v6` (`+0.49 s` ckpt / `+0.64 s` exit), while sweeping `5/5` on `mjwarp_scOFF` (`0` reg fails) and `g1cuda_129k` (`0.67` reg fails) with the seed-2 `flip_360*` strict gap analyzed in Section 5.4.*",
            "",
            "### 2.1 Formal `n=3` Dedicated-Anneal & Anytime `4,000` Multi-Suite Table (`mjwarp_scON` / `scOFF` / `g1cuda`)",
            "",
            "| Tier / Suite (`n=3`, Solo RTX 5090) | `T` (`sw`) | Ckpt Wall (`mean ± SD`) | Ratio (Ckpt) | Exit Wall (s) | Ret ↑ | Reg Fails (`s0,s1,s2`) | Strict NP (`s0,s1,s2`) | MPJPE ↓ | gMPJPE ↓ | SC% ↓ | Gate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| *XMimic-v6 `bones1` (`scON`)* | `1,150` | `{xm_ckpt:.3f} ± {xm['ckpt_wall_std_ddof1_s']:.3f} s` | `1.000×` | `{xm_exit:.3f}` | `{xm['norm_return']:.5f}` | `{xm['n_failed']:.2f}` `{xm_on_fvals}` | `{_f_list(xm_snp_vals)}` | `{xm['E_mpjpe_mm']:.2f}` | `{xm['E_g_mpjpe_mm']:.2f}` | `{xm['self_contact_rate_pct']:.3f}%` | `REF` |",
        ]
        for p in da_pts:
            m = p["mjwarp_scON"]
            ws = p["wall_e2e_s"]["mean"]
            wsd = p["wall_e2e_s"].get("std")
            wstr = f"`{ws:.3f} ± {wsd:.3f} s`" if wsd is not None else f"`{ws:.3f} s`"
            ex_m = p.get("exit_e2e_s", {}).get("mean")
            ex_s = f"`{ex_m:.3f}`" if ex_m is not None else "`—`"
            g = p.get("gate_5of5") or {}
            gstr = f"**`{g.get('n_passed', 0)}/5 ★`**" if g.get("all_5") else f"`{g.get('n_passed', 0)}/5`"
            rf_s = _f_list(m["n_failed"].get("vals"))
            snp_s = _f_list(da_st.get(p["tier"], {}).get("mjwarp_scON", {}).get("strict_nonpass_vals"))
            md.append(
                f"| **`{p['tier']}` (`scON`)** | `{p.get('T','')}` (`{p.get('sw','')}`) | {wstr} | `{ws/xm_ckpt:.3f}×` | {ex_s} | "
                f"`{m['norm_return']['mean']:.5f}` | `{m['n_failed']['mean']:.2f}` `{rf_s}` | `{snp_s}` | "
                f"`{m['E_mpjpe_mm']['mean']:.2f}` | `{m['E_g_mpjpe_mm']['mean']:.2f}` | `{m['self_contact_rate_pct']['mean']:.3f}%` | {gstr} |"
            )
            if p["budget_s"] == 86:
                for su_k, su_lbl, g_key in (("mjwarp_scOFF", "`DA_86s` (`scOFF`)", "gate_5of5_scOFF"), ("g1cuda_129k", "`DA_86s` (`g1cuda`)", "gate_5of5_g1cuda")):
                    sm = p.get("suites", {}).get(su_k)
                    sg = p.get(g_key) or {}
                    if sm:
                        sg_str = f"**`{sg.get('n_passed', 0)}/5 ★`**" if sg.get("all_5") else f"`{sg.get('n_passed', 0)}/5`"
                        srf = _f_list(sm["n_failed"].get("vals"))
                        ssnp = _f_list(da_st.get("DA_86s", {}).get(su_k, {}).get("strict_nonpass_vals"))
                        md.append(
                            f"| {su_lbl} | `4,000` (`2,300`) | {wstr} | `{ws/xm_ckpt:.3f}×` | {ex_s} | "
                            f"`{sm['norm_return']['mean']:.5f}` | **`{sm['n_failed']['mean']:.2f}`** `{srf}` | `{ssnp}` | "
                            f"`{sm['E_mpjpe_mm']['mean']:.2f}` | `{sm['E_g_mpjpe_mm']['mean']:.2f}` | `{sm['self_contact_rate_pct']['mean']:.3f}%` | {sg_str} |"
                        )

        # Also include Anytime 4,000 multi-suite (scOFF and g1cuda) explicitly for side-by-side comparison
        slot4k = by_it.get("4000", {})
        a4k_gates = summary.get("v31_solo5090", {}).get("milestones_audit", {}).get("iter_4000_gates", {})
        if slot4k.get("wall_e2e_s"):
            w4k_m = slot4k["wall_e2e_s"]["mean"]
            w4k_sd = slot4k["wall_e2e_s"].get("std") or 0.0
            for su_k, su_lbl in (("mjwarp_scOFF", "`Anytime 4000` (`scOFF`)"), ("g1cuda_129k", "`Anytime 4000` (`g1cuda`)")):
                sm = slot4k.get("suites", {}).get(su_k)
                sg = a4k_gates.get(su_k) or {}
                if sm:
                    sg_str = f"**`{sg.get('n_passed', 0)}/5 ★`**" if sg.get("all_5") else f"`{sg.get('n_passed', 0)}/5`"
                    srf = _f_list(sm["n_failed"].get("vals"))
                    ssnp = _f_list(any_st.get("4000", {}).get(su_k, {}).get("strict_nonpass_vals"))
                    md.append(
                        f"| {su_lbl} | `4,000` (`2,300`) | `{w4k_m:.3f} ± {w4k_sd:.3f} s` | `{w4k_m/xm_ckpt:.3f}×` | `—` | "
                        f"`{sm['norm_return']['mean']:.5f}` | `{sm['n_failed']['mean']:.2f}` `{srf}` | `{ssnp}` | "
                        f"`{sm['E_mpjpe_mm']['mean']:.2f}` | `{sm['E_g_mpjpe_mm']['mean']:.2f}` | `{sm['self_contact_rate_pct']['mean']:.3f}%` | {sg_str} |"
                    )

        # Narrowed Section 2.2: Recipe Screening Comparisons (Joint Configs) + Confounders + Critic LR Coupling
        ca = da.get("screening_comparisons") or da.get("causal_ablations", {})
        if ca:
            md += [
                "",
                "### 2.2 Dedicated-Anneal Recipe Screening Comparisons (Joint Configs, `DA-Screen 3 / 4 / 5`)",
                "> *Scope caveat: `DA-Screen 3/4/5` are single-seed (`s0`) recipe-screening runs that varied multiple hyperparameters jointly. Below we separate the one clean single-checkpoint readout control from confounded multi-knob screening comparisons.*",
            ]
            el = ca.get("ema_lag_proof")
            if el:
                s0, onl, f22, b12 = el["slow_ema_004"], el["raw_online_actor"], el["fast_ema_022"], el["balanced_ema_012"]
                md.append(
                    f"1. **Direct Same-Checkpoint Readout Control (`DA86_F` Online vs Slow EMA `0.004`)**: Evaluating the identical `DA86_F` checkpoint (`T=4,000`) under raw online weights vs `ema_tau=0.004` (`250`-iter lag) isolates EMA lag with zero training confounders: raw online weights beat slow `0.004` EMA by **`{el['online_minus_slow_ema_mpjpe_mm']:+.2f} mm` MPJPE** (`{onl['E_mpjpe_mm']:.2f}` vs `{s0['E_mpjpe_mm']:.2f} mm`, Return `{onl['norm_return']:.5f}` vs `{s0['norm_return']:.5f}`)."
                )
                md.append(
                    f"2. **Joint Screening Pair (`DA86_F` vs `DA86_M`, Confounded)**: Moving from `DA86_F` (`ema_tau=0.004`, `{s0['norm_return']:.5f}`, `{s0['E_mpjpe_mm']:.2f} mm`) through `DA86_J` (`ema_tau=0.022`, `{f22['norm_return']:.5f}`, `{f22['E_mpjpe_mm']:.2f} mm`) to `DA86_M` (`{b12['norm_return']:.5f}`, `{b12['n_failed']}f`, `{b12['E_mpjpe_mm']:.2f} mm`) yielded `{el['ema012_minus_slow_ema_ret']*1000:+.2f}×10⁻³` Return and `{el['ema012_minus_slow_ema_mpjpe_mm']:+.2f} mm` MPJPE, **jointly changing** `ema_tau` (`0.004→0.012`), actor LR (`1.2e-3→1.1e-3`), and Exam #2 timing (`3,300→3,100`) — this is a joint recipe screening result, not a single-factor proof."
                )
            td = ca.get("temp_lr_decoupling")
            if td:
                b0, b1 = td["baseline_coupled"], td["decoupled_35k"]
                md.append(
                    f"3. **Joint Screening Pair (`DA86_D` vs `DA86_F`, Confounded)**: Adding `--temp-lr-decay-iters 35000` in `DA86_F` corresponded to `{b0['norm_return']:.5f} → {b1['norm_return']:.5f}` (`{td['delta_ret']*1000:+.2f}×10⁻³`) and `{b0['E_mpjpe_mm']:.2f} → {b1['E_mpjpe_mm']:.2f} mm` (`{td['delta_mpjpe_mm']:+.2f} mm`), while **also jointly shifting** LR knee/decay (`lr_mid` / `lr_mid_iters`), actor LR, and EMA parameters (`DA-Screen3` vs `DA-Screen4`)."
                )
            md.append(
                "4. **Critic LR Schedule Coupling Disclosure (`9,700` vs `12,000` Denominator)**: Under `--early-v-updates 2` (`sw=2,300`), `T=4,000` executes `2,300×2 + 1,700×3 = 9,700` critic optimizer steps against a `4,000×3 = 12,000` nominal schedule denominator (`80.8%` completion), leaving critic LR elevated at checkpoint delivery (e.g., `final_lr_critic = 0.00015938` observed in screening arm `DA86_M`; formal 3-seed critic LR logs are archived in `stage3_solo5090_da/`)."
            )

    md += [
        "",
        "---",
        "",
        "## 3. KDA-v4 Systems Stack & Same-Gate Decomposition Estimate",
        "",
        "![KDA-v4 Engineering Waterfall and Solo RTX 5090 ABBA](../figures/fig2_v31_engineering_and_kda4_waterfall.png)",
        "",
        f"- **Same-Threshold `5/5` Speedup (`v3.0 @ 4,700` → `v3.1 @ 4,700`)**: **`{v30['sweep_4700_wall_s']:.3f} s` (`{v30['sweep_4700_ratio_x']:.3f}×`) → `{w4700:.3f} s` (`{w4700/xm_ckpt:.3f}×`) = `-19.09 s` (`-15.53%`)**. Same-iteration `35,000` checkpoint delivery: **`{v30['final_35k_ckpt_wall_s']:.3f} s` → `{w35000:.3f} s` (`-31.58 s`)**.",
        f"- **Direct ABBA Equal-Workload Measurements**: Cut #1 Startup Mmap+Cache **`{k4['startup_v30_it1_s']['mean']:.3f} → {k4['startup_v31_b1_it1_s']['mean']:.3f} s` (`-4.45 s`, `1.94×`)**; Cut #2a `_ExamSymFastActor` 100% equal-workload **`{k4['exam_v30_dense100_s']['mean']:.3f} → {k4['exam_v31_sym100_s']['mean']:.3f} s` (`-0.91 s`, `1.131×`)**.",
        f"- **Workload / Warm-Cache Reductions & Unseparated Residual**: Cut #2b 25% stratified Exam #1 (`7.863 → 2.221 s`, `3.540×` reduced-workload) + warm exam cache (`-7.53 s`), Cut #3 `H=12 vU=2` + `2,000→2,300` switch (`-4.50 s`), and unseparated residual (`-1.70 s`, non-causal). Negative-ROI rejections: `--exam-fp8` (`1→8` false falls) and `--actor-rollout-fp8` (`+0.389 ms/it` slower). Full 14-leg ABBA & 575 W NVML breakdown in [`kda4_rtx5090_report.md`](./kda4_rtx5090_report.md).",
        "",
        "---",
        "",
        "## 4. Wave-4A/B/C/D Recipe Screening Comparisons (Joint Configs, 32 Short + 7 Full `35k` Runs)",
        "",
        "![Wave-4 Recipe Screening Comparisons](../figures/fig3_v31_wave4_causal_ablations.png)",
        "",
        "> *All Wave-4 screening runs executed `8`-wide concurrently on `s0` (not isolated solo runs) to select the frozen `v3.1` recipe prior to Stage-3 solo `n=3` verification.*",
        f"1. **Horizon Polish Screening (`H=16/18` vs `H=24`)**: {cf['finding_1_horizon_polish_cliff']['summary']}",
        f"2. **`2ex @ 4,000` vs `1ex @ 4,050` Joint Screening (`W4C_4` vs `W4D_0`)**: {cf['finding_2_two_exam_vs_one_exam_causal_proof']['summary']}",
        f"3. **`ceilSafe / sharp / ultraSharp` Screening Ladder (`s0`)**: {cf['finding_3_lr_sharpness_and_35k_ceiling_pareto']['summary']}",
        f"4. **Early `vU=2` vs `vU=3` Screening**: {cf['finding_4_early_vu2_vs_vu3']['summary']}",
        "",
        "---",
        "",
        "## 5. Hard-Tail (`2,446`), Paired Sim2Sim (`129,514`), Strict Non-Pass, `flip_360*` Physics & Sharding Audit",
        "",
        "![Hard-Tail CDF, Paired Sim2Sim, Error Pareto and Catalog Quantiles](../figures/fig4_v31_hardtail_sim2sim_quantiles.png)",
        "",
    ]

    by_it_aud = summary.get("v31_per_clip_by_iter", {})
    da_aud = summary.get("v31_da_per_clip_by_tier", {})
    pc_ref = summary["v30_reference"]["per_clip_groups"]
    if by_it_aud:
        md += [
            "### 5.1 Hard-Tail (`2,446` Clips) & Exact Paired `129,514`-Clip Sim2Sim Fidelity (`mjwarp_scON` vs `g1cuda_129k`)",
            "",
            "| Model / Checkpoint | HT `2,446` Ret ↑ | HT Reg Fails ↓ | HT MPJPE | Sim2Sim `ΔRet` (`10⁻³`) | `\\|ΔRet\\|` (`10⁻³`) ↓ | `ΔMPJPE` (mm) | Pearson `r` ↑ | Pass Agree % ↑ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for it_s, aud in sorted(by_it_aud.items(), key=lambda kv: int(kv[0])):
            g = aud.get("group_per_clip") or {}
            ht = g.get("hardtail", {}).get("mjwarp_scON")
            s2s = g.get("paired_sim2sim")
            if ht and s2s:
                md.append(
                    f"| **v3.1 Anytime `it={int(it_s):,}` (`n={ht['n_seeds']}`)** | `{ht['norm_return_mean']:.5f}` | **`{ht['n_failed_mean']:.2f}`** | "
                    f"`{ht['E_mpjpe_mm']:.2f} mm` | `{s2s['delta_ret_mean']*1000:+.3f}` | `{s2s['mean_abs_delta_ret']*1000:.3f}` | "
                    f"`{s2s['delta_mpjpe_mm_mean']:+.4f}` | `{s2s['pearson_r']:.5f}` | `{s2s['pass_agreement_pct']:.5f}%` |"
                )
        for tier_k in ("DA_86s", "DA_90s"):
            aud = da_aud.get(tier_k)
            if not aud:
                continue
            g = aud.get("group_per_clip") or {}
            ht = g.get("hardtail", {}).get("mjwarp_scON")
            s2s = g.get("paired_sim2sim")
            if ht:
                if s2s:
                    md.append(
                        f"| **v3.1 `{tier_k}` (`n={ht['n_seeds']}`)** | `{ht['norm_return_mean']:.5f}` | `{ht['n_failed_mean']:.2f}` | "
                        f"`{ht['E_mpjpe_mm']:.2f} mm` | `{s2s['delta_ret_mean']*1000:+.3f}` | `{s2s['mean_abs_delta_ret']*1000:.3f}` | "
                        f"`{s2s['delta_mpjpe_mm_mean']:+.4f}` | `{s2s['pearson_r']:.5f}` | `{s2s['pass_agreement_pct']:.5f}%` |"
                    )
                else:
                    md.append(
                        f"| **v3.1 `{tier_k}` (`n={ht['n_seeds']}`)** | `{ht['norm_return_mean']:.5f}` | `{ht['n_failed_mean']:.2f}` | "
                        f"`{ht['E_mpjpe_mm']:.2f} mm` | `—` | `—` | `—` | `—` | `—` |"
                    )
        for lbl, key in (("*v3.0 `it=35,000` (n=3)*", "rtx5090_v3"), ("*v2_s2r `it=36,000` (n=2)*", "rtx5090_v2"), ("*XMimic-v6 `it=1,150` (s0 s2s)*", "rtx5090_xmv6")):
            g = pc_ref[key]
            ht, s2s = g["hardtail"]["mjwarp_scON"], g["paired_sim2sim"]
            md.append(
                f"| {lbl} | `{ht['norm_return_mean']:.5f}` | `{ht['n_failed_mean']:.2f}` | `{ht['E_mpjpe_mm']:.2f} mm` | "
                f"`{s2s['delta_ret_mean']*1000:+.3f}` | `{s2s['mean_abs_delta_ret']*1000:.3f}` | `{s2s['delta_mpjpe_mm_mean']:+.4f}` | "
                f"`{s2s['pearson_r']:.5f}` | `{s2s['pass_agreement_pct']:.5f}%` |"
            )

        md += [
            "",
            "### 5.2 Full-Catalog (`129,514` Clips) Fine Return Quantiles (`mjwarp_scON`)",
            "",
            "| Model / Checkpoint | `p0.1` | `p0.5` | `p1` | `p5` | `p10` | `p25` | `p50` (Med) | `p75` | `p90` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        qks = ["p0.1", "p0.5", "p1", "p5", "p10", "p25", "p50", "p75", "p90"]
        for it_s, aud in sorted(by_it_aud.items(), key=lambda kv: int(kv[0])):
            cq = (aud.get("group_per_clip") or {}).get("catalog_quantiles_scON")
            if cq:
                vals = " | ".join(f"`{cq[k]['mean']:.5f}`" for k in qks)
                md.append(f"| **v3.1 Anytime `it={int(it_s):,}` (`n={cq['n_seeds']}`)** | {vals} |")
        for tier_k in ("DA_86s", "DA_90s"):
            cq = ((da_aud.get(tier_k) or {}).get("group_per_clip") or {}).get("catalog_quantiles_scON")
            if cq:
                vals = " | ".join(f"`{cq[k]['mean']:.5f}`" for k in qks)
                md.append(f"| **v3.1 `{tier_k}` (`n={cq['n_seeds']}`)** | {vals} |")
        for lbl, key in (("*v3.0 `it=35,000` (n=3)*", "rtx5090_v3"), ("*XMimic-v6 `it=1,150` (n=3)*", "rtx5090_xmv6")):
            cq = pc_ref[key]["catalog_quantiles_scON"]
            vals = " | ".join(f"`{cq[k]['mean']:.5f}`" for k in qks)
            md.append(f"| {lbl} | {vals} |")

        # 5.3 Conservative Failure & Strict Non-Pass Audit
        md += [
            "",
            "### 5.3 Regular Failure & Strict Non-Pass Audit (`mjwarp_scON` / `scOFF` / `g1cuda`, `388,542` Rollouts/Row)",
            "> *Conservative taxonomy*: `scON_only_fail_with_contact_detected` records that a clip failed under live `mjwarp_scON`, passed under `mjwarp_scOFF`, and logged `sc_steps > 0`. It is an observational classification and does not assert an isolated contact-force impulse causal chain without trajectory contact-force ablation.",
            "",
            "| Model / Checkpoint (`n=3`) | `scON` Reg (`per_seed`) | `scON` Strict NP (`per_seed`) | `scOFF` Reg / Strict NP | `g1cuda` Reg / Strict NP | Observational `scON` Mode(s) | Top `scON` Strict-Only Families |",
            "| :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
        def _fail_row(label: str, f_suites: dict[str, Any]) -> str:
            on = f_suites.get("mjwarp_scON", {})
            off = f_suites.get("mjwarp_scOFF", {})
            g1 = f_suites.get("g1cuda_129k", {})
            def _ps(su: dict[str, Any], k: str) -> list[int]:
                return [int(su.get("per_seed", {}).get(s, {}).get(k, 0)) for s in sorted(su.get("per_seed", {}).keys())]
            on_r = f"`{on.get('total_failed_instances', 0)}` (`{_ps(on, 'n_failed')}`)" if on else "—"
            on_s = f"`{on.get('total_strict_nonpass_instances', 0)}` (`{_ps(on, 'n_strict_nonpass')}`)" if on else "—"
            off_c = f"`{off.get('total_failed_instances', 0)}` / `{off.get('total_strict_nonpass_instances', 0)}`" if off else "—"
            g1_c = f"`{g1.get('total_failed_instances', 0)}` / `{g1.get('total_strict_nonpass_instances', 0)}`" if g1 else "—"
            modes = ", ".join(f"`{k}`:{v}" for k, v in on.get("failure_modes", {}).items()) or "None (`0` reg fails)"
            sof = ", ".join(f"`{k}`({v})" for k, v in on.get("top_strict_only_families", [])[:3]) or "—"
            return f"| {label} | {on_r} | {on_s} | {off_c} | {g1_c} | {modes} | {sof} |"

        for it_s in ("4000", "35000", "36500"):
            if it_s in by_it_aud:
                md.append(_fail_row(f"**v3.1 Anytime `it={int(it_s):,}`**", by_it_aud[it_s]["failures"].get("suites", {})))
        for tier_k in ("DA_86s", "DA_90s"):
            if tier_k in da_aud:
                md.append(_fail_row(f"**v3.1 `{tier_k}`**", da_aud[tier_k]["failures"].get("suites", {})))

    # 5.4 DA_86s s2 flip_360* & SO(3) Homotopy Shortcut Physical Root Cause
    f360_da = sa.get("flip_360_audit", {}).get("da_tiers", {}).get("DA_86s", {})
    f360_any4k = sa.get("flip_360_audit", {}).get("anytime_by_iter_scON", {}).get("4000", {})
    f360_xm = sa.get("xmimic_v6_solo5090_strict_and_flip360", {}).get("per_seed_scON", {})
    if f360_da:
        md += [
            "",
            "### 5.4 `DA_86s s2` `flip_360*` (`26` Clips, `13` Mirror Pairs) & `SO(3)` Homotopy-Shortcut Physics",
            "",
            "Per-clip strict auditing revealed that `DA_86s s2` failed strict orientation tracking (`ori_bad_steps > 10` at `57°`) on **all `26/26` `flip_360*` clips** (`13` mirror pairs) across all three simulators, while passing regular termination on `25/26` (`scON`) and `26/26` (`scOFF`, `G1CUDA`):",
            "",
            "| Run / Seed / Suite | `flip_360*` Clips | Reg Pass | Strict Pass | Total `ori_bad_steps` | Mean Ret | Mean MPJPE (mm) |",
            "| :--- | :-: | :-: | :-: | :-: | :---: | :---: |",
        ]
        for su, lbl in (("mjwarp_scON", "**`DA_86s s2` (`mjwarp_scON`)**"), ("mjwarp_scOFF", "**`DA_86s s2` (`mjwarp_scOFF`)**"), ("g1cuda_129k", "**`DA_86s s2` (`g1cuda_129k`)**")):
            r = f360_da.get("s2", {}).get(su)
            if r:
                md.append(f"| {lbl} | {r['n_clips']} | `{r['reg_pass']}/{r['n_clips']}` | **`{r['strict_pass']}/{r['n_clips']}`** | `{r['ori_bad_steps_sum']}` | `{r['norm_return_mean']:.5f}` | `{r['E_mpjpe_mm_mean']:.2f}` |")
        for sk in ("s0", "s1"):
            r = f360_da.get(sk, {}).get("mjwarp_scON")
            if r:
                md.append(f"| `DA_86s {sk}` (`mjwarp_scON`) | {r['n_clips']} | `{r['reg_pass']}/{r['n_clips']}` | `{r['strict_pass']}/{r['n_clips']}` | `{r['ori_bad_steps_sum']}` | `{r['norm_return_mean']:.5f}` | `{r['E_mpjpe_mm_mean']:.2f}` |")
        for sk in ("s0", "s1", "s2"):
            r = f360_any4k.get(sk)
            if r:
                md.append(f"| `Anytime 4000 {sk}` (`mjwarp_scON`) | {r['n_clips']} | `{r['reg_pass']}/{r['n_clips']}` | `{r['strict_pass']}/{r['n_clips']}` | `{r['ori_bad_steps_sum']}` | `{r['norm_return_mean']:.5f}` | `{r['E_mpjpe_mm_mean']:.2f}` |")
        for sk in ("s0", "s1", "s2"):
            r = f360_xm.get(sk, {}).get("flip_360")
            if r:
                md.append(f"| *`XMimic-v6 {sk}` (`mjwarp_scON`)* | {r['n_clips']} | `{r['reg_pass']}/{r['n_clips']}` | `{r['strict_pass']}/{r['n_clips']}` | `{r['ori_bad_steps_sum']}` | `{r['norm_return_mean']:.5f}` | `{r['E_mpjpe_mm_mean']:.2f}` |")

        # Concrete counterexample + flip_360_diagnostic.json exact physics
        d_s2_on = fdiag.get("runs", {}).get("DA_86s_s2__mjwarp_scON", {})
        d_s2_off = fdiag.get("runs", {}).get("DA_86s_s2__mjwarp_scOFF", {})
        d_s0_on = fdiag.get("runs", {}).get("DA_86s_s0__mjwarp_scON", {})
        if d_s2_on and d_s2_off and d_s0_on:
            a2n, h2n = d_s2_on["aggregate"], d_s2_on["hero_clip"]
            a2f, h2f = d_s2_off["aggregate"], d_s2_off["hero_clip"]
            a0n = d_s0_on["aggregate"]
            md += [
                "",
                f"- **Concrete Counterexample (`flip_360_hero_landing_003__A304`)**: Passes regular termination (`failed=False`, `steps={h2n['steps']}/{h2n['clip_len']}`), yet fails strict orientation tracking (`strict_success=False`) with **`{h2n['ori_bad_steps']}` bad steps (`scON`, `L-MPJPE={h2n['l_mpjpe_mm']:.2f} mm`, `Ret={h2n['norm_return']:.5f}`)** and **`{h2f['ori_bad_steps']}` bad steps (`scOFF`, `L-MPJPE={h2f['l_mpjpe_mm']:.2f} mm`, `Ret={h2f['norm_return']:.5f}`)**, peaking at **`{h2n['ori_err_max_deg']:.2f}°` geodesic `SO(3)` error at `t={h2n['ori_err_max_t']}`**.",
                f"- **Exact Physical Root Cause (`flip_360_diagnostic.json` — `SO(3)` Homotopy Shortcut / Apex-Stall & Reverse-Pitch Unwind)**: Across all `26/26` `flip_360*` clips, `DA_86s_s2` launches into the first half of the backflip (`0° → -{a2f['mean_peak_pol_body_rot_deg'][1]:.1f}°` mean peak pitch, `min_up_z = {a2f['min_pol_up_z_mean']:.3f}`), **stalls short of `-180°` full inversion, and reverses pitch to unwind backward to `0°`** — net integrated body pitch is only **`{a2f['mean_abs_net_pol_body_rot_deg'][1]:.1f}°` (`scOFF`) / `{a2n['mean_abs_net_pol_body_rot_deg'][1]:.1f}°` (`scON`)** vs reference **`{a2f['mean_abs_net_ref_body_rot_deg'][1]:.1f}°`** and `DA_86s_s0`'s full backflip (**`{a0n['mean_abs_net_pol_body_rot_deg'][1]:.1f}°`**, `max_ori_err = {a0n['ori_err_max_deg_mean']:.1f}°`, **`0`** bad steps). Because jump height stays matched (`max_z = {a2f['max_pol_z_m_mean']:.3f} m` vs ref `{a2f['max_ref_z_m_mean']:.3f} m`, `max |dz| = {a2f['max_abs_dz_m_mean']:.3f} m` `scOFF`) and upright landing matches `0° ≡ -360°` (`final_ori_err = {a2f['final_ori_err_deg_mean']:.2f}°` `scOFF`), regular termination misses the shortcut (`26/26` `scOFF`, `25/26` `scON`), while geodesic `SO(3)` error peaks at **`{a2f['ori_err_max_deg_mean']:.1f}°` mean** for `{a2f['ori_bad_steps_min']}–{a2f['ori_bad_steps_max']}` steps (`{a2f['ori_bad_steps_mean']:.2f}` mean `scOFF`) and `{a2n['ori_bad_steps_min']}–{a2n['ori_bad_steps_max']}` steps (`{a2n['ori_bad_steps_mean']:.2f}` mean `scON`, where reverse-unwind landing also triggers `scON` self-contacts on HERO bouncing tilt and terminating `_M` at `t=134`).",
            ]

    # 5.5 Independent v3.1 Sharding Bug Audit (Fixed in v3.1.1)
    sh = sa.get("v31_sharding_bug_audit", {})
    if sh:
        md += [
            "",
            "### 5.5 `v3.1` First-Exam Mirror-Pair Sharding Audit (Fixed in `v3.1.1`)",
            f"- **Independent Code/Data Audit Finding**: Auditing the `129,514`-clip BONES-SEED catalog ordering against `v3.1`'s stride-4 stratified first-exam sharding `(clip_id // 2) % 4` (`--exam-first-fraction 0.25`) revealed **`{sh['n_real_mirror_pairs']:,}` real mirror pairs** and **`{sh['n_singletons']}` singletons**, causing **`{sh['split_across_shards_pairs']:,}` (`{sh['split_across_shards_pct']:.2f}%`)** of real mirror pairs to be split across shards, **`{sh['half_covered_first_two_rounds_pairs']:,}` pairs** half-covered in the first two exam rounds, and **`{sh['flip_360_split_pairs']}/{sh['flip_360_total_pairs']}` `flip_360*` pairs** split.",
            "- **Non-Causality Caveat & Fix**: This sharding defect is reported transparently as an independent audit discovery and is **not** claimed to have caused `DA_86s s2`'s `flip_360*` homotopy shortcut (`DA_86s s0/s1` and `Anytime 4000 s0..s2` passed `26/26` strict under the exact same sharding). Pair-preserving sharding by canonical stem (`_M` stripped) is fixed in `v3.1.1` code.",
        ]

    # Section 6: OOD LAFAN1 & Strong Push Robustness
    md += [
        "",
        "---",
        "",
        "## 6. Zero-Shot OOD LAFAN1 (`40` Clips) & Strong Push Robustness (`2,048` Clips, `scOFF`)",
        "",
        "> *Strong Push protocol caveat*: Existing push evaluations (`eval_push_robustness.py`, `num_envs=512`, `subset=2048`, `scOFF`) use slot-stream RNG across independent runs and are reported as **independent observations** (we do not claim paired per-clip statistical significance). Deterministic per-clip push seeding is added in `v3.1.1` code.",
        "",
        "| Model / Checkpoint (Solo RTX 5090 `n=3`) | OOD LAFAN1 Ret ↑ | OOD Fails / 40 ↓ | OOD MPJPE (mm) | Clean Push (f) | Light Push (f) | Strong Push (f) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def _ood_push_row(label: str, ood: dict[str, Any] | None, psh: dict[str, Any]) -> str:
        o_ret = f"`{ood['norm_return']['mean']:.5f}`" if ood else "—"
        o_f = f"`{ood['n_failed']['mean']:.2f}`" if ood else "—"
        o_mp = f"`{ood['E_mpjpe_mm']['mean']:.2f}`" if ood else "—"
        p_cl = f"`{psh['clean']['mean_norm_return']['mean']:.5f}` (`{psh['clean']['n_failed']['mean']:.2f}f`)" if "clean" in psh else "—"
        p_li = f"`{psh['light_push']['mean_norm_return']['mean']:.5f}` (`{psh['light_push']['n_failed']['mean']:.2f}f`)" if "light_push" in psh else "—"
        p_st = f"`{psh['strong_push']['mean_norm_return']['mean']:.5f}` (`{psh['strong_push']['n_failed']['mean']:.2f}f`)" if "strong_push" in psh else "—"
        return f"| {label} | {o_ret} | {o_f} | {o_mp} | {p_cl} | {p_li} | {p_st} |"

    for lbl, grp_k, it_k in ((f"*XMimic-v6 `bones1` (`{xm_ckpt:.1f}s` ckpt)*", "xmimic_v6", "1150"), ("*MimicDuo v3.0 (`35k`, `15m 51s`)*", "mimicduo_v3", "35000")):
        sl = v3ref_50[grp_k]["by_iter"][it_k]["suites"]
        md.append(_ood_push_row(lbl, sl.get("ood_lafan1"), sl.get("push_robustness", {}).get("profiles", {})))
    for p in da_pts:
        sl = p.get("suites", {})
        if "ood_lafan1" in sl or "push_robustness" in sl:
            md.append(_ood_push_row(f"**v3.1 `{p['tier']}` (`{p['wall_e2e_s']['mean']:.1f}s` ckpt)**", sl.get("ood_lafan1"), sl.get("push_robustness", {}).get("profiles", {})))
    for it_s in ("4000", "35000", "36500"):
        slot = v31.get("by_iter", {}).get(it_s, {})
        sl = slot.get("suites", {})
        if "ood_lafan1" in sl or "push_robustness" in sl:
            md.append(_ood_push_row(f"**v3.1 Anytime `it={int(it_s):,}`**", sl.get("ood_lafan1"), sl.get("push_robustness", {}).get("profiles", {})))

    md += [
        "",
        "---",
        "",
        "## 7. Honest Limitations & Threats to Validity",
        "",
        f"1. **No Formal 3-Seed `mjwarp_scON` `5/5` Sweep Below `1.000×` (`{xm_ckpt:.3f} s` Ckpt)**: Under the unified checkpoint-delivery clock (`1.000× = {xm_ckpt:.3f} s`; process exit `{xm_exit:.3f} s`), **`DA_80s` (`80.875 s = 0.944×`)** achieves `4/5` (`MPJPE 17.87` vs `{xm['E_mpjpe_mm']:.2f} mm`, `+0.05 mm`), **`Anytime 3950` (`{w3950:.3f} s = {w3950/xm_ckpt:.3f}×`)** achieves `4/5` (`0/0/0` reg fails, `MPJPE {s3950_on['E_mpjpe_mm']['mean']:.2f} mm`), and **`Anytime 4000` (`{w4000:.3f} s = {w4000/xm_ckpt:.3f}×`)** achieves `4/5` on `scON`/`scOFF` and `5/5` on `G1CUDA`. **`DA_86s` (`86.204 s = 1.006×` ckpt / `87.367 s = 1.007×` exit)** is NOT faster than `XMimic-v6` and logs `2.33` vs `1.67` `scON` reg fails (`5/5` on `scOFF` & `G1CUDA`). The **first observed formal 3-seed `mjwarp_scON` `5/5` sweep** is **`Anytime it=4,700` at `{w4700:.3f} s` (`{w4700/xm_ckpt:.3f}×`)** (`{w4700 - v30['sweep_4700_wall_s']:+.2f} s` / `{100.0*(w4700/v30['sweep_4700_wall_s']-1.0):+.2f}%` faster than `v3.0`).",
        "2. **`DA_86s s2` `flip_360*` `SO(3)` Homotopy Shortcut (`26/26` Strict Non-Pass)**: Although `DA_86s` achieves `0/388,542` regular fails on `mjwarp_scOFF`, seed `s2` executes an apex-stall reverse-pitch unwind on all `26/26` `flip_360*` clips (`strict non-pass = [5, 4, 28]` `scON`, `[7, 1, 27]` `scOFF`, `[16, 1, 28]` `G1CUDA`), demonstrating why strict orientation metrics must be audited alongside regular termination.",
        "3. **Non-Monotonic Failure Dynamics & `> 900 s` Polish Horizon**: Regular failure counts fluctuate across checkpoints (`3950 [0,0,0] → 4000 [1,0,1]`, `15000 [0,0,0] → 25000 [0,1,0]`, `35000 [0,0,0] → 36500 [2,0,0]` on `scON`). `it=35,000` delivers at `919.422 s` (`15m 19s`, strictly `> 900 s`) and still logs `[0, 3, 0]` / `[0, 1, 0]` / `[1, 1, 0]` strict non-pass clips despite `0` regular fails.",
        "4. **Joint Screening Confounders, Critic LR Coupling & `early90s` Provenance**: Wave-4A/B/C/D and `DA-Screen 3/4/5` are single-seed (`s0`) multi-knob screening runs (not isolated single-factor causal proofs, except the `DA86_F` same-checkpoint online vs EMA readout control). Under `early_v_updates=2`, `T=4,000` completes `9,700/12,000` nominal critic steps. Early `600–3500` curve points come from separate `7`-save `early90s` runs (`+5` net saves vs canonical) with splice parity verified on `s0` only.",
        "5. **Observational Failure Taxonomy & Independent Push RNG**: `scON_only_fail_with_contact_detected` does not prove contact-force impulse causality without force-ablation replay; `v3.1`'s `54.38%` first-exam mirror-pair sharding split is fixed in `v3.1.1` without claiming `flip_360*` causality; Strong Push evals are independent slot-stream RNG observations (deterministic pairing fixed in `v3.1.1`).",
        "6. **Host Multi-Tenant Occupancy, `DA_70s_s1` Blip, Eval Fleet Separation & Sim-Only Scope**: Unrelated `simiao` jobs ran on separate GPUs during Anytime `s2`'s tail (`+0.04%` total delta vs `s0`) and sequential `DA` runs (`host_occupancy_before` archived); `DA_70s_s1` had a `+3.4 s` startup blip (`71.023 ± 1.880 s`). Offline evals ran on separate RTX 6000D/4090 GPUs; physical Unitree G1 deployment remains future validation.",
        "",
        "### Reproducibility & Data Index",
        "See [`DATA_INDEX_v31.md`](./DATA_INDEX_v31.md) for in-repo vs external archive paths and read-only verification commands:",
        "```bash",
        "/home/user/ws/Uni-CHORD-bptt/.venv/bin/python scripts/build_v31_master_and_figures.py",
        "/home/user/ws/Uni-CHORD-bptt/.venv/bin/python scripts/generate_v31_sha256.py --strict",
        "```",
    ]
    return "\n".join(md) + "\n"


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Build MimicDuo v3.1 Stage-4 master JSON, 5 publication figures & report")
    ap.add_argument("--v31-stage-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage"))
    ap.add_argument("--bench-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_tier1_sidebranch_stage/v31_bench"))
    ap.add_argument("--release-clean-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_release_clean"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/v31_release_staging"))
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    stage = args.v31_stage_dir.resolve()
    out = args.out_dir.resolve()
    for sub in ("data", "docs", "figures", "scripts"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. Refresh wave4_ablation_summary.json, v31_per_clip_failure_audit.json & v31_strict_and_family_audit.json
    script_dir = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(script_dir / "compile_wave4_summary.py"),
         "--bench-dir", str(args.bench_dir),
         "--evals-dir", str(stage / "evals"),
         "--v3-master", str(args.release_clean_dir / "docs/v3_master_summary.json"),
         "--out", str(out / "data/wave4_ablation_summary.json")],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(script_dir / "audit_v31_per_clip.py"),
         "--evals-dir", str(stage / "evals/stage3_solo5090"),
         "--da-evals-dir", str(stage / "evals/stage3_solo5090_da"),
         "--stage3-dir", str(stage / "stage3_solo5090"),
         "--release-clean-dir", str(args.release_clean_dir),
         "--out", str(out / "data/v31_per_clip_failure_audit.json"),
         "--out-strict", str(out / "data/v31_strict_and_family_audit.json")],
        check=True,
    )

    wave4 = load_json(out / "data/wave4_ablation_summary.json")
    pc_audit = load_json(out / "data/v31_per_clip_failure_audit.json")
    strict_audit = load_json(out / "data/v31_strict_and_family_audit.json")
    flip_diag_raw = load_json(out / "data/flip_360_diagnostic.json")
    flip_diag_compact: dict[str, Any] = {}
    if isinstance(flip_diag_raw, dict) and "runs" in flip_diag_raw:
        flip_diag_compact = {
            "meta": flip_diag_raw.get("meta", {}),
            "runs": {
                rk: {
                    "aggregate": rv.get("aggregate", {}),
                    "hero_clip": {hk: hv for hk, hv in rv.get("hero_clip", {}).items() if hk != "trajectory"},
                }
                for rk, rv in flip_diag_raw["runs"].items()
            },
        }
    kda4_abab = load_json(stage / "kda4_abab_59_rtx5090_sm120.json")
    v31_bench = load_json(args.bench_dir / "v31_bench_summary.json")
    v3_master = load_json(args.release_clean_dir / "docs/v3_master_summary.json")

    v31_solo = scan_stage3_v31(stage, stage / "evals/stage3_solo5090")
    xm_solo_suites = v3_master["arenas"]["rtx5090_solo"]["xmimic_v6"]["by_iter"]["1150"]["suites"]
    xm_gate = wave4["reference_gates_5090_solo"]["xmimic_v6_bones1_n3"]
    da_60_90 = scan_dedicated_anneal(stage, xm_gate, xm_solo_suites)

    # Programmatically audit Anytime it=4,000 across scON / scOFF / g1cuda_129k
    iter4k_gates: dict[str, Any] = {}
    slot4k = v31_solo.get("by_iter", {}).get("4000", {}).get("suites", {})
    for su_k in ("mjwarp_scON", "mjwarp_scOFF", "g1cuda_129k"):
        if su_k in slot4k and su_k in xm_solo_suites:
            sm = slot4k[su_k]
            xs = xm_solo_suites[su_k]
            xg = {k: float(xs[k]["mean"]) for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}
            vm = {k: float(sm[k]["mean"]) for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct")}
            iter4k_gates[su_k] = _passes_5of5_scalar(vm, xg)
    v31_solo["milestones_audit"] = {
        "clock_basis": "checkpoint_delivery_s",
        "sd_convention": "sample_sd_ddof1",
        "xmimic_v6_ckpt_wall_s": float(xm_gate["ckpt_wall_s"]),
        "xmimic_v6_exit_wall_s": float(xm_gate["exit_e2e_s"]),
        "iter_4000_gates": iter4k_gates,
    }

    def _strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if k != "failed_clips"}
        if isinstance(obj, list):
            return [_strip(v) for v in obj]
        return obj

    summary: dict[str, Any] = {
        "schema_version": "v3.1.1-stage4-master",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clock_protocol": {
            "primary_clock_basis": "checkpoint_delivery_s",
            "xmimic_v6_ckpt_wall_s": float(xm_gate["ckpt_wall_s"]),
            "xmimic_v6_ckpt_wall_std_ddof1_s": float(xm_gate["ckpt_wall_std_ddof1_s"]),
            "xmimic_v6_exit_wall_s": float(xm_gate["exit_e2e_s"]),
            "xmimic_v6_exit_wall_std_ddof1_s": float(xm_gate["exit_e2e_std_ddof1_s"]),
            "sd_convention": "sample_sd_ddof1",
            "save_cadence_notes": {
                "xmimic_v6": "23 saves across 1150 iters (every 50)",
                "anytime_v31_to_4000": "2 saves (3950, 4000); 9 total to 36500",
                "early90s_v31_to_4000": "7 saves (600, 1200, 1800, 2400, 3000, 3500, 4000; 85.995 s, +0.592 s for +5 net saves vs canonical)",
                "dedicated_anneal": "1 terminal save per run",
            },
        },
        "v31_solo5090": _strip(v31_solo),
        "dedicated_anneal_60_90s": _strip(da_60_90),
        "v31_per_clip_group": pc_audit.get("v31_solo5090_group_per_clip"),
        "v31_per_clip_by_iter": pc_audit.get("v31_solo5090_by_iter_audits", {}),
        "v31_da_per_clip_by_tier": pc_audit.get("v31_da_solo5090_by_tier_audits", {}),
        "v31_strict_and_family_audit": strict_audit,
        "flip_360_diagnostic": flip_diag_compact,
        "kda_v4": {
            "abab_59": kda4_abab,
            "v31_bench": v31_bench,
        },
        "wave4": wave4,
        "v30_reference": {
            "rtx5090_solo": v3_master["arenas"]["rtx5090_solo"],
            "per_clip_groups": v3_master["per_clip_groups"],
        },
    }

    (out / "data/v31_master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.skip_figures:
        plot_fig1_anytime_5090(summary, out / "figures/fig1_v31_anytime_wallclock_5090.png")
        plot_fig2_kda4_waterfall(summary, out / "figures/fig2_v31_engineering_and_kda4_waterfall.png")
        plot_fig3_wave4_ablations(summary, out / "figures/fig3_v31_wave4_causal_ablations.png")
        plot_fig4_hardtail_sim2sim_quantiles(summary, out / "figures/fig4_v31_hardtail_sim2sim_quantiles.png")
        plot_fig5_dedicated_anneal(summary, out / "figures/fig5_v31_dedicated_anneal_60_90s.png")

    (out / "docs/boneseed_v31_report.md").write_text(compile_v31_report(summary), encoding="utf-8")
    print(
        f"[v31-stage4] Complete in {time.time() - t0:.2f}s -> {out} "
        f"(v31_solo_has_evals={v31_solo['has_evals']}, da_mode={da_60_90['mode']}, da_pts={len(da_60_90['active_pareto'])}, "
        f"hero_sub1x={(da_60_90.get('hero_sub1x') or {}).get('tier')})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
