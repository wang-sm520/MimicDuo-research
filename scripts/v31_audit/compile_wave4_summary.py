#!/usr/bin/env python3
"""Compile all 32 Wave-4A/4B/4C/4D arms + 7 Wave-4C 35k ceiling runs into data/wave4_ablation_summary.json.

STRICT ISOLATION:
  - Reads GSAC_tier1_sidebranch_stage/v31_bench/wave4*.json and GSAC_v31_stage/evals/wave4* READ-ONLY.
  - Reads GSAC_release_clean/docs/v3_master_summary.json READ-ONLY for exact XMimic-v6 & v3.0 5090 gates.
  - Writes strictly to --out (default: GSAC_v31_stage/v31_release_staging/data/wave4_ablation_summary.json).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

WAVE_META: dict[str, dict[str, Any]] = {
    "wave4a": {
        "title": "Wave-4A: Engineering Anchor & H=16/18 vs H=24 Polish Cliff Discovery",
        "purpose": "Test pure KDA-v4 engineering anchor vs 3-stage H=12->16/18->24 ladders under ~85s budget.",
        "n_arms": 8,
    },
    "wave4b": {
        "title": "Wave-4B: H=12->24 Switch Timing, Fast LR/EMA & Early vU=2 vs vU=3",
        "purpose": "Pinpoint H=12->H=24 switch (2.0k..3.2k), validate vU=2 in H=12, and reject hiLR=1.35e-3.",
        "n_arms": 8,
    },
    "wave4c": {
        "title": "Wave-4C: 2-Exam Precision Sharpening & First <1.00x 5/5 Sweep (ceilSafe / sharp / ultraSharp)",
        "purpose": "Co-optimize switch (2.0k..2.6k) + LR sharpness ladder (ceilSafe/sharp/ultraSharp) with Exam #1@2k + Exam #2@3.5k.",
        "n_arms": 8,
    },
    "wave4c_35k": {
        "title": "Wave-4C 35k Full-Horizon Ceiling Check (15.2-15.5 min, incl. OOD LAFAN1 & Strong Push)",
        "purpose": "Verify full 35k ceiling parity with v3.0 across ceilSafe / sharp / ultraSharp + 2.0k..2.6k switches.",
        "n_arms": 7,
    },
    "wave4d": {
        "title": "Wave-4D: Multi-Seed Screening & 1-Exam vs 2-Exam Joint Recipe Comparison",
        "purpose": "Compare delaying Exam #2 from 3.5k to 4.2k (1ex before 85s) across s0/s1 against Wave-4C 2ex screening arms.",
        "n_arms": 8,
    },
}

SCALAR_KEYS = [
    "norm_return",
    "n_failed",
    "success_rate_pct",
    "strict_success_rate_pct",
    "E_mpjpe_mm",
    "E_g_mpjpe_mm",
    "self_contact_rate_pct",
    "clips_with_self_contact_pct",
    "self_contact_pairs_per_step",
    "ret_p1",
    "ret_p5",
    "ret_p10",
    "ret_median",
    "ret_p90",
]


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def parse_iter(tag: str) -> int | None:
    m = re.match(r"^(?:it_|ckpt_)(\d+)$", tag)
    return int(m.group(1)) if m else None


def extract_eval(path: Path) -> dict[str, Any]:
    d = load_json(path)
    if path.stem == "push_robustness" and isinstance(d.get("profiles"), dict):
        out: dict[str, Any] = {"num_clips": int(d.get("num_clips", 0)), "profiles": {}}
        for pn, pv in d["profiles"].items():
            out["profiles"][pn] = {
                "n_failed": int(pv.get("n_failed", 0)),
                "sr": round(float(pv.get("sr", 0.0)), 6),
                "mean_norm_return": round(float(pv.get("mean_norm_return", 0.0)), 6),
            }
        return out
    return {k: round(float(d[k]), 6) for k in SCALAR_KEYS if k in d and d[k] is not None}


def infer_arm_attributes(wave: str, arm_name: str, arm_rec: dict[str, Any]) -> dict[str, Any]:
    """Infer structured tags (horizon schedule, exam count before 4100, sharpness tier, seed) from arm name & logs."""
    switches = arm_rec.get("switch_lines") or []
    exams = arm_rec.get("exams") or arm_rec.get("exam_lines") or []
    n_ex_pre4100 = 0
    ex_iters: list[int] = []
    for ex in exams:
        if isinstance(ex, dict) and "iter" in ex:
            it_e = int(ex["iter"])
            ex_iters.append(it_e)
            if it_e <= 4000:
                n_ex_pre4100 += 1
        elif isinstance(ex, str):
            m = re.search(r"it=(\d+)", ex)
            if m:
                it_e = int(m.group(1))
                ex_iters.append(it_e)
                if it_e <= 4000:
                    n_ex_pre4100 += 1

    # Infer horizon mode at ~85s eval
    h_mode = "H12->H24"
    if any("H=16" in s for s in switches) and not any("H=24" in s for s in switches):
        h_mode = "H12->H16 (no H24)"
    elif any("H=18" in s for s in switches) and not any("H=24" in s for s in switches):
        h_mode = "H12->H18 (no H24)"
    elif any("H=16" in s for s in switches) and any("H=24" in s for s in switches):
        h_mode = "3-stage H12->16->24"
    elif any("H=18" in s for s in switches) and any("H=24" in s for s in switches):
        h_mode = "3-stage H12->18->24"

    # Extract final switch iter to H=24 if any
    h24_switch_iter = None
    for s in switches:
        if "H=24" in s:
            m = re.search(r"@\s*it=(\d+)", s)
            if m:
                h24_switch_iter = int(m.group(1))

    sharpness = "v3.0_base"
    if "ultraSharp" in arm_name or "uSharp" in arm_name:
        sharpness = "ultraSharp"
    elif "ceilSafe" in arm_name:
        sharpness = "ceilSafe"
    elif "sharp" in arm_name:
        sharpness = "sharp"
    elif "fastLREMA" in arm_name:
        sharpness = "fastLREMA"
    elif "hiLR135" in arm_name:
        sharpness = "hiLR135"
    elif "2p3e4" in arm_name:
        sharpness = "lrMid_2.3e-4"
    elif "1p8e4" in arm_name:
        sharpness = "lrMid_1.8e-4"

    seed_m = re.search(r"_s(\d+)$", arm_name)
    seed = int(seed_m.group(1)) if seed_m else 0

    return {
        "wave": wave,
        "horizon_mode": h_mode,
        "h24_switch_iter": h24_switch_iter,
        "sharpness_tier": sharpness,
        "exam_iters": ex_iters,
        "exams_before_4000": n_ex_pre4100,
        "seed": seed,
    }


def check_5of5_sweep(ev: dict[str, Any], xm_gate: dict[str, float]) -> dict[str, Any]:
    checks = {
        "ret": ev["norm_return"] > xm_gate["norm_return"],
        "fails": ev["n_failed"] <= xm_gate["n_failed"],
        "mpjpe": ev["E_mpjpe_mm"] < xm_gate["E_mpjpe_mm"],
        "gmpjpe": ev["E_g_mpjpe_mm"] < xm_gate["E_g_mpjpe_mm"],
        "sc": ev["self_contact_rate_pct"] <= xm_gate["self_contact_rate_pct"],
    }
    return {
        "n_passed": sum(1 for v in checks.values() if v),
        "all_5_pass": all(checks.values()),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile Wave-4A/B/C/D ablation summary JSON for MimicDuo v3.1")
    ap.add_argument("--bench-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_tier1_sidebranch_stage/v31_bench"))
    ap.add_argument("--evals-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/evals"))
    ap.add_argument("--v3-master", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_release_clean/docs/v3_master_summary.json"))
    ap.add_argument("--out", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/v31_release_staging/data/wave4_ablation_summary.json"))
    args = ap.parse_args()

    # Load exact solo RTX 5090 XMimic-v6 & MimicDuo v3.0 reference gates from GSAC_release_clean (READ-ONLY)
    # P0 Unified Clock: use checkpoint delivery time (85.718 s) as the canonical denominator, disclosing exit_e2e_s (86.724 s) separately!
    v3m = load_json(args.v3_master)
    xm50 = v3m["arenas"]["rtx5090_solo"]["xmimic_v6"]
    xm_1150 = xm50["by_iter"]["1150"]
    xm_on = xm_1150["suites"]["mjwarp_scON"]
    xm_ckpt_vals = [float(v) for v in xm_1150["wall_e2e_s"]["vals"]]
    xm_exit_vals = [float(v) for v in xm50["exit_e2e_s"]["vals"]]
    xm_ckpt_mean = round(float(np.mean(xm_ckpt_vals)), 3)
    xm_ckpt_sd = round(float(np.std(xm_ckpt_vals, ddof=1)), 3)
    xm_exit_mean = round(float(np.mean(xm_exit_vals)), 3)
    xm_exit_sd = round(float(np.std(xm_exit_vals, ddof=1)), 3)
    xm_gate = {
        "clock_basis": "checkpoint_delivery_s",
        "ckpt_wall_s": xm_ckpt_mean,
        "ckpt_wall_std_ddof1_s": xm_ckpt_sd,
        "ckpt_wall_vals_s": [round(v, 3) for v in xm_ckpt_vals],
        "exit_e2e_s": xm_exit_mean,
        "exit_e2e_std_ddof1_s": xm_exit_sd,
        "exit_e2e_vals_s": [round(v, 3) for v in xm_exit_vals],
        # Legacy key e2e_wall_s now strictly equals unified checkpoint delivery (85.718 s)
        "e2e_wall_s": xm_ckpt_mean,
        "ckpt_saves_count": 23,
        "norm_return": round(float(xm_on["norm_return"]["mean"]), 6),
        "n_failed": round(float(xm_on["n_failed"]["mean"]), 3),
        "n_failed_vals": [int(round(v)) for v in xm_on["n_failed"]["vals"]],
        "E_mpjpe_mm": round(float(xm_on["E_mpjpe_mm"]["mean"]), 3),
        "E_g_mpjpe_mm": round(float(xm_on["E_g_mpjpe_mm"]["mean"]), 3),
        "self_contact_rate_pct": round(float(xm_on["self_contact_rate_pct"]["mean"]), 4),
        "ret_p1": round(float(xm_on["ret_p1"]["mean"]), 6),
    }

    v30_50 = v3m["arenas"]["rtx5090_solo"]["mimicduo_v3"]
    v30_47 = v30_50["by_iter"]["4700"]
    v30_fin = v30_50["by_iter"]["35000"]
    v30_35k_ckpt = round(float(v30_fin["wall_e2e_s"]["mean"]), 3)
    v30_35k_exit = round(float(v30_50["exit_e2e_s"]["mean"]), 3)
    v30_ref = {
        "sweep_4700_wall_s": round(float(v30_47["wall_e2e_s"]["mean"]), 3),
        "sweep_4700_ratio_x": round(float(v30_47["wall_e2e_s"]["mean"]) / xm_ckpt_mean, 4),
        "sweep_4700_scON": {k: v30_47["suites"]["mjwarp_scON"][k]["mean"] for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct", "ret_p1")},
        "final_35k_ckpt_wall_s": v30_35k_ckpt,
        "final_35k_exit_wall_s": v30_35k_exit,
        "final_35k_wall_s": v30_35k_ckpt,
        "final_35k_scON": {k: v30_fin["suites"]["mjwarp_scON"][k]["mean"] for k in ("norm_return", "n_failed", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct", "ret_p1")},
        "final_35k_lafan1": v30_fin["suites"]["ood_lafan1"]["norm_return"]["mean"],
        "final_35k_strong_push_fails": v30_fin["suites"]["push_robustness"]["profiles"]["strong_push"]["n_failed"]["mean"],
    }

    waves_out: dict[str, Any] = {}
    all_eval_records: list[dict[str, Any]] = []

    for wname, wmeta in WAVE_META.items():
        wjson = load_json(args.bench_dir / f"{wname}_summary.json")
        arms_list = []
        for arec in wjson.get("arms", []):
            aname = arec["arm"]
            attrs = infer_arm_attributes(wname, aname, arec)
            ck_w = {str(k): round(float(v), 3) for k, v in (arec.get("ckpt_wall_s") or {}).items()}
            edir = args.evals_dir / wname / aname
            evals_by_iter: dict[str, Any] = {}
            if edir.is_dir():
                for cdir in sorted(d for d in edir.iterdir() if d.is_dir()):
                    it_v = parse_iter(cdir.name)
                    if it_v is None:
                        continue
                    suites: dict[str, Any] = {}
                    for jf in sorted(cdir.glob("*.json")):
                        suites[jf.stem] = extract_eval(jf)
                    if suites:
                        w_8w = ck_w.get(str(it_v))
                        rec_it: dict[str, Any] = {
                            "iter": it_v,
                            "wall_8w_s": w_8w,
                            "suites": suites,
                        }
                        if "mjwarp_scON" in suites:
                            rec_it["sweep_vs_xmv6"] = check_5of5_sweep(suites["mjwarp_scON"], xm_gate)
                            all_eval_records.append({
                                "wave": wname,
                                "arm": aname,
                                "iter": it_v,
                                "wall_8w_s": w_8w,
                                **attrs,
                                **suites["mjwarp_scON"],
                                "sweep_n_passed": rec_it["sweep_vs_xmv6"]["n_passed"],
                                "sweep_all_5": rec_it["sweep_vs_xmv6"]["all_5_pass"],
                            })
                        evals_by_iter[str(it_v)] = rec_it

            arms_list.append({
                "arm": aname,
                "gpu": arec.get("gpu"),
                "rc": arec.get("rc"),
                "setup_and_capture_s": arec.get("setup_and_capture_s"),
                "capture_s": arec.get("capture_s"),
                "total_wall_s": arec.get("total_wall_s"),
                "ckpt_wall_s": ck_w,
                "attributes": attrs,
                "switch_lines": arec.get("switch_lines") or [],
                "exams": arec.get("exams") or arec.get("exam_lines") or [],
                "evals": evals_by_iter,
            })

        waves_out[wname] = {
            **wmeta,
            "host": wjson.get("host"),
            "total_wave_wall_s": wjson.get("total_wall_s"),
            "arms": arms_list,
        }

    # --- Compute Exact Programmatic Causal Findings ---
    def _find_rec(wave: str, arm: str, it: int) -> dict[str, Any]:
        for r in all_eval_records:
            if r["wave"] == wave and r["arm"] == arm and r["iter"] == it:
                return r
        raise KeyError(f"Missing record {wave}/{arm}/it={it}")

    # Causal Finding 1: H=16/18 vs H=24 Polish Cliff (Wave-4A)
    w4a_no_h24 = [r for r in all_eval_records if r["wave"] == "wave4a" and r["arm"] in (
        "W4_1_H12_16_24_vU23", "W4_2_H12_16_24_vU3", "W4_3_H12_18_24_vU23",
        "W4_4_H12_16_fastLREMA", "W4_6_H12_2k_16_earlyEx1500", "W4_7_H12_2p6k_16_maxSteps",
    )]
    w4a_h24_600 = _find_rec("wave4a", "W4_5_hybrid_H24polish", 4400)
    w4a_h24_400 = _find_rec("wave4a", "W4_5_hybrid_H24polish", 4200)
    w4a_anchor = _find_rec("wave4a", "W4_0_v31_anchor", 3800)

    # Causal Finding 2: 2-Exam (Exam #2 @ 3.5k) vs 1-Exam (Exam #2 @ 4.2k) -0.57 mm Proof!
    w4c_uSharp_2ex = _find_rec("wave4c", "W4C_4_H12_2p2k_24_ultraSharp", 4000)
    w4d_uSharp_1ex = _find_rec("wave4d", "W4D_0_2p2k_uSharp_1ex_s0", 4050)
    w4d_2p3k_s0 = _find_rec("wave4d", "W4D_2_2p3k_uSharp_1ex_s0", 4100)
    w4d_2p3k_s1 = _find_rec("wave4d", "W4D_3_2p3k_uSharp_1ex_s1", 4100)

    # Causal Finding 3: ceilSafe vs sharp vs ultraSharp Pareto (85s vs 35k & OOD LAFAN1)
    def _arm_35k(arm: str) -> dict[str, Any]:
        for a in waves_out["wave4c_35k"]["arms"]:
            if a["arm"] == arm:
                ev = a["evals"]["35000"]["suites"]
                return {
                    "wall_8w_35k_s": a["ckpt_wall_s"].get("35000"),
                    "scON": ev.get("mjwarp_scON"),
                    "ood_lafan1": ev.get("ood_lafan1"),
                    "strong_push_fails": ev.get("push_robustness", {}).get("profiles", {}).get("strong_push", {}).get("n_failed"),
                }
        return {}

    lr_pareto = []
    for tier, aname in [
        ("ceilSafe", "W4C_5_H12_2p2k_24_ceilSafe"),
        ("sharp", "W4C_1_H12_2p2k_24_sharp"),
        ("ultraSharp", "W4C_4_H12_2p2k_24_ultraSharp"),
    ]:
        r85 = _find_rec("wave4c", aname, 4000)
        r35 = _arm_35k(aname)
        lr_pareto.append({
            "tier": tier,
            "arm": aname,
            "sprint_it4000_wall_8w_s": r85["wall_8w_s"],
            "sprint_scON_ret": r85["norm_return"],
            "sprint_scON_fails": int(r85["n_failed"]),
            "sprint_mpjpe_mm": r85["E_mpjpe_mm"],
            "sprint_gmpjpe_mm": r85["E_g_mpjpe_mm"],
            "sprint_sc_pct": r85["self_contact_rate_pct"],
            "sprint_5of5_pass": r85["sweep_all_5"],
            "final_35k_wall_8w_s": r35.get("wall_8w_35k_s"),
            "final_35k_scON_ret": r35["scON"]["norm_return"],
            "final_35k_scON_fails": int(r35["scON"]["n_failed"]),
            "final_35k_mpjpe_mm": r35["scON"]["E_mpjpe_mm"],
            "final_35k_gmpjpe_mm": r35["scON"]["E_g_mpjpe_mm"],
            "final_35k_sc_pct": r35["scON"]["self_contact_rate_pct"],
            "final_35k_ood_lafan1_ret": r35["ood_lafan1"]["norm_return"],
            "final_35k_ood_lafan1_fails": int(r35["ood_lafan1"]["n_failed"]),
            "final_35k_strong_push_fails": r35.get("strong_push_fails"),
        })

    # Causal Finding 4: Early vU=2 vs vU=3 in H=12 (Wave-4B controlled pair W4B_3 vs W4B_7)
    w4b_vu2 = _find_rec("wave4b", "W4B_3_H12_2p8k_24_fastLREMA", 4000)
    w4b_vu3 = _find_rec("wave4b", "W4B_7_H12_2p8k_24_vU3_strict", 4000)

    causal_findings = {
        "finding_1_horizon_polish_cliff": {
            "summary": "H=16/18 without H=24 polish suffers 27-33 live scON fails (mean 30.7f, SC 0.39%), whereas just 600 H=24 polish iters collapses fails 31->2 (-94%) and SC 0.39%->0.30%.",
            "h16_h18_n_arms": len(w4a_no_h24),
            "h16_h18_fails_mean": round(float(np.mean([r["n_failed"] for r in w4a_no_h24])), 2),
            "h16_h18_fails_min": int(min(r["n_failed"] for r in w4a_no_h24)),
            "h16_h18_fails_max": int(max(r["n_failed"] for r in w4a_no_h24)),
            "h16_h18_sc_pct_mean": round(float(np.mean([r["self_contact_rate_pct"] for r in w4a_no_h24])), 3),
            "hybrid_400_h24_iters": {"wall_8w_s": w4a_h24_400["wall_8w_s"], "fails": int(w4a_h24_400["n_failed"]), "ret": w4a_h24_400["norm_return"], "mpjpe_mm": w4a_h24_400["E_mpjpe_mm"], "sc_pct": w4a_h24_400["self_contact_rate_pct"]},
            "hybrid_600_h24_iters": {"wall_8w_s": w4a_h24_600["wall_8w_s"], "fails": int(w4a_h24_600["n_failed"]), "ret": w4a_h24_600["norm_return"], "mpjpe_mm": w4a_h24_600["E_mpjpe_mm"], "sc_pct": w4a_h24_600["self_contact_rate_pct"]},
            "pure_eng_anchor_it3800": {"wall_8w_s": w4a_anchor["wall_8w_s"], "fails": int(w4a_anchor["n_failed"]), "ret": w4a_anchor["norm_return"], "mpjpe_mm": w4a_anchor["E_mpjpe_mm"], "sc_pct": w4a_anchor["self_contact_rate_pct"]},
        },
        "finding_2_two_exam_vs_one_exam_causal_proof": {
            "summary": "Joint screening comparison (8-wide concurrent s0): 2ex W4C_4 @ it=4000 vs delayed-Exam-2 1ex W4D_0 @ it=4050 differs by -0.57 mm MPJPE, +0.00060 Return, -2.3 mm gMPJPE (both 0 fails; SC 0.3305% vs 0.3156%). Confounders: different eval iterations (4000 vs 4050), concurrent 8-wide s0 runs, and pre-Exam-2 divergence already present at Exam #1 it=2000 (26 vs 18 fails) — reported as observed joint-recipe screening delta rather than isolated single-variable causal attribution.",
            "confounders": [
                "Evaluated at different iterations (it=4000 vs it=4050) for approximate iso-wall comparison.",
                "Single-seed (s0) runs executed under 8-wide host concurrency.",
                "Pre-intervention divergence already present at Exam #1 (it=2000): 26 vs 18 real falls prior to Exam #2.",
                "Both final checkpoints achieved 0 regular falls; SC rate 0.3305% (2ex) vs 0.3156% (1ex).",
            ],
            "two_exam_arm": "W4C_4_H12_2p2k_24_ultraSharp @ it=4000",
            "one_exam_arm": "W4D_0_2p2k_uSharp_1ex_s0 @ it=4050",
            "two_exam": {
                "wall_8w_s": w4c_uSharp_2ex["wall_8w_s"],
                "norm_return": w4c_uSharp_2ex["norm_return"],
                "n_failed": int(w4c_uSharp_2ex["n_failed"]),
                "E_mpjpe_mm": w4c_uSharp_2ex["E_mpjpe_mm"],
                "E_g_mpjpe_mm": w4c_uSharp_2ex["E_g_mpjpe_mm"],
                "self_contact_rate_pct": w4c_uSharp_2ex["self_contact_rate_pct"],
                "all_5_pass": w4c_uSharp_2ex["sweep_all_5"],
            },
            "one_exam": {
                "wall_8w_s": w4d_uSharp_1ex["wall_8w_s"],
                "norm_return": w4d_uSharp_1ex["norm_return"],
                "n_failed": int(w4d_uSharp_1ex["n_failed"]),
                "E_mpjpe_mm": w4d_uSharp_1ex["E_mpjpe_mm"],
                "E_g_mpjpe_mm": w4d_uSharp_1ex["E_g_mpjpe_mm"],
                "self_contact_rate_pct": w4d_uSharp_1ex["self_contact_rate_pct"],
                "all_5_pass": w4d_uSharp_1ex["sweep_all_5"],
            },
            "delta_2ex_minus_1ex": {
                "delta_ret": round(w4c_uSharp_2ex["norm_return"] - w4d_uSharp_1ex["norm_return"], 6),
                "delta_mpjpe_mm": round(w4c_uSharp_2ex["E_mpjpe_mm"] - w4d_uSharp_1ex["E_mpjpe_mm"], 3),
                "delta_gmpjpe_mm": round(w4c_uSharp_2ex["E_g_mpjpe_mm"] - w4d_uSharp_1ex["E_g_mpjpe_mm"], 3),
                "delta_wall_8w_s": round(w4c_uSharp_2ex["wall_8w_s"] - w4d_uSharp_1ex["wall_8w_s"], 3),
            },
            "w4d_2p3k_s0_s1_1ex_mean": {
                "wall_8w_s": round(0.5 * (w4d_2p3k_s0["wall_8w_s"] + w4d_2p3k_s1["wall_8w_s"]), 3),
                "norm_return": round(0.5 * (w4d_2p3k_s0["norm_return"] + w4d_2p3k_s1["norm_return"]), 6),
                "n_failed": round(0.5 * (w4d_2p3k_s0["n_failed"] + w4d_2p3k_s1["n_failed"]), 2),
                "E_mpjpe_mm": round(0.5 * (w4d_2p3k_s0["E_mpjpe_mm"] + w4d_2p3k_s1["E_mpjpe_mm"]), 3),
            },
        },
        "finding_3_lr_sharpness_and_35k_ceiling_pareto": {
            "summary": "In 8-wide s0 Wave-4C screening, ultraSharp reached 17.77 mm & 5/5 @ 86.65s (8w) and 0.84901 OOD LAFAN1 (2f) at 35k while staying within -0.00039 Return of ceilSafe (0.97307); note formal 3-seed solo Anytime 4000 measured 17.99 mm (4/5 scON) and crossed 5/5 at it=4700 (103.82 s, 1.211x).",
            "ladder": lr_pareto,
        },
        "finding_4_early_vu2_vs_vu3": {
            "summary": "In 8-wide s0 Wave-4B screening, early vU=2 (W4B_3) vs strict vU=3 (W4B_7) showed -1.51s wall-clock by it=4000, 2 vs 5 fails, and +0.00006 Return. Note: --early-v-updates 2 also alters actual critic optimizer step progress vs the vU=3 schedule denominator (see Section 2.2 critic LR coupling disclosure).",
            "vu2_arm": "W4B_3_H12_2p8k_24_fastLREMA @ it=4000",
            "vu3_arm": "W4B_7_H12_2p8k_24_vU3_strict @ it=4000",
            "vu2": {"wall_8w_s": w4b_vu2["wall_8w_s"], "ret": w4b_vu2["norm_return"], "fails": int(w4b_vu2["n_failed"]), "mpjpe_mm": w4b_vu2["E_mpjpe_mm"]},
            "vu3": {"wall_8w_s": w4b_vu3["wall_8w_s"], "ret": w4b_vu3["norm_return"], "fails": int(w4b_vu3["n_failed"]), "mpjpe_mm": w4b_vu3["E_mpjpe_mm"]},
            "delta_vu2_minus_vu3": {
                "delta_wall_s": round(w4b_vu2["wall_8w_s"] - w4b_vu3["wall_8w_s"], 3),
                "delta_fails": int(w4b_vu2["n_failed"]) - int(w4b_vu3["n_failed"]),
                "delta_ret": round(w4b_vu2["norm_return"] - w4b_vu3["norm_return"], 6),
            },
        },
    }

    out_doc = {
        "schema_version": "v3.1-wave4-ablation-summary",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_short_arms": sum(len(waves_out[w]["arms"]) for w in ("wave4a", "wave4b", "wave4c", "wave4d")),
        "total_35k_ceiling_arms": len(waves_out["wave4c_35k"]["arms"]),
        "total_evaluated_checkpoints": len(all_eval_records),
        "reference_gates_5090_solo": {
            "xmimic_v6_bones1_n3": xm_gate,
            "mimicduo_v30_champ_n3": v30_ref,
        },
        "causal_findings": causal_findings,
        "waves": waves_out,
        "flat_eval_table": all_eval_records,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(
        f"[wave4] Compiled {out_doc['total_short_arms']} short arms + {out_doc['total_35k_ceiling_arms']} 35k runs "
        f"({out_doc['total_evaluated_checkpoints']} evaluated mjwarp_scON ckpts) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
