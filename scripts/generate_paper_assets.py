#!/usr/bin/env python3
"""Aggregate ALL Part A + Part B + OOD + Sim2Sim + Tuning results into paper_summary.json,
generate publication-grade Figures 2-5 (300 DPI, Okabe-Ito), and emit copy-paste LaTeX tables.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path("/home/user/ws/locomotion/mbrl/GSAC")
EVAL_DIR = ROOT / "results" / "eval_unified"
TUNE_DIR = ROOT / "results" / "tune_eval"
SIM2SIM_DIR = ROOT / "results" / "sim2sim_gap"
SC_CTRL_DIR = ROOT / "results" / "sc_physics_control"
META_DIR = ROOT / "results" / "train_meta"
TBL_DIR = ROOT / "tables"
ART_DIR = Path("/home/user/.gemini/antigravity/brain/5526d22e-10e3-4c96-af57-63bfffc99967")
TBL_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication matplotlib styling (matching Fig 1)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

# Okabe-Ito colorblind-safe palette & visual grammar across all figures
METHOD_SPECS: list[dict[str, Any]] = [
    {
        "key": "symsapo",
        "label": "SymSAPO (G1CUDA)",
        "short": "SymSAPO",
        "runs": ["symsapo_s0", "symsapo_s1", "symsapo_s2"],
        "color": "#0072B2",
        "marker": "o",
        "ls": "-",
        "lw": 2.4,
        "vram_gb": 19.41,
        "steps_60m_B": 2.46,
        "gpu": "RTX 5090",
    },
    {
        "key": "mimicnow_60m",
        "label": "MimicNow (60m)",
        "short": "MimicNow",
        "runs": ["mimicnow_60m_s0", "mimicnow_60m_s1", "mimicnow_60m_s2"],
        "color": "#D55E00",
        "marker": "s",
        "ls": "-",
        "lw": 2.3,
        "vram_gb": 31.9,
        "steps_60m_B": 0.16,
        "gpu": "RTX 5090",
    },
    {
        "key": "partymimic",
        "label": "PartyMimic",
        "short": "PartyMimic",
        "runs": ["partymimic_s0", "partymimic_s1", "partymimic_s2"],
        "color": "#009E73",
        "marker": "^",
        "ls": "-",
        "lw": 2.1,
        "vram_gb": 32.0,
        "steps_60m_B": 0.28,
        "gpu": "RTX 5090",
    },
    {
        "key": "nablamimic_g1cuda",
        "label": "NablaMimic (G1CUDA)",
        "short": "Nabla (G1CUDA)",
        "runs": ["nablamimic_g1cuda_s0", "nablamimic_g1cuda_s1", "nablamimic_g1cuda_s2"],
        "color": "#CC79A7",
        "marker": "D",
        "ls": "-",
        "lw": 2.1,
        "vram_gb": 23.48,
        "steps_60m_B": 5.33,
        "gpu": "RTX 5090",
    },
    {
        "key": "gsac",
        "label": "GSAC (G1CUDA)",
        "short": "GSAC",
        "runs": ["gsac_s0", "gsac_s1", "gsac_s2"],
        "color": "#E69F00",
        "marker": "P",
        "ls": "-",
        "lw": 2.1,
        "vram_gb": 18.33,
        "steps_60m_B": 1.93,
        "gpu": "RTX 5090",
    },
    {
        "key": "supermimic_orig",
        "label": "SuperMimic (Orig MLP)",
        "short": "SuperMimic",
        "runs": ["supermimic_orig_s0", "supermimic_orig_s1", "supermimic_orig_s2"],
        "color": "#56B4E9",
        "marker": "v",
        "ls": "--",
        "lw": 2.0,
        "vram_gb": 15.09,
        "steps_60m_B": 0.37,
        "gpu": "RTX 5090",
    },
    {
        "key": "nablamimic_engine",
        "label": "NablaMimic (NablaEngine, 6000D*)",
        "short": "Nabla (Engine*)",
        "runs": ["nablamimic_engine_s0", "nablamimic_engine_s1", "nablamimic_engine_s2"],
        "color": "#4D4D4D",
        "marker": "X",
        "ls": "-.",
        "lw": 2.0,
        "vram_gb": 54.26,
        "steps_60m_B": 1.79,
        "gpu": "RTX 6000D*",
    },
]
SPEC_BY_KEY = {s["key"]: s for s in METHOD_SPECS}

TIMES = [5, 10, 15, 30, 60]
TIME_TAGS = {
    5: ("t05m", "t5m"),
    10: ("t10m",),
    15: ("t15m",),
    30: ("t30m",),
    60: ("t60m",),
}
METRICS = [
    "norm_return",
    "norm_return_framew",
    "n_failed",
    "success_rate_pct",
    "strict_success_rate_pct",
    "alive_frac_pct",
    "E_mpjpe_mm",
    "E_g_mpjpe_mm",
    "jerr_rad",
    "E_ori_body_deg",
    "E_ori_root_deg",
    "E_vel_mps",
    "E_acc_mps2",
    "self_contact_rate_pct",
    "self_contact_pairs_per_step",
    "clips_with_self_contact_pct",
    "action_rate",
    "joint_limit_viol_rate_pct",
    "torque_sat_rate_pct",
    "ret_min",
    "ret_p1",
    "ret_p5",
    "ret_p10",
    "ret_median",
    "ret_p90",
]


def load_eval_json(run_name: str, dataset: str, t_min: int, mode: str) -> dict[str, Any] | None:
    """Resolve both naming conventions (bones_seed_t05m_ema.json and bones129k_t5m_ema.json)."""
    d = EVAL_DIR / run_name
    if not d.is_dir():
        return None
    ds_aliases = ["bones_seed", "bones129k"] if dataset == "bones_seed" else [dataset]
    for ds in ds_aliases:
        for tg in TIME_TAGS[t_min]:
            p = d / f"{ds}_{tg}_{mode}.json"
            if p.is_file():
                return json.loads(p.read_text())
    return None


def mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def agg_dicts(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_seeds": len(items)}
    for k in METRICS:
        vals = [float(x[k]) for x in items if k in x and x[k] is not None]
        if vals:
            mu, sd = mean_std(vals)
            out[k] = {"mean": round(mu, 6), "std": round(sd, 6), "vals": [round(v, 6) for v in vals]}
    return out


def collect_all_data() -> dict[str, Any]:
    summary: dict[str, Any] = {
        "methods": {},
        "mimicnow_15m": {},
        "official_anchors": {},
        "sim2sim_gap": {},
        "sc_physics_control": {},
        "tuning_pro6000d": {},
        "missing_files": [],
    }

    # Pull training metadata for exact PartyMimic wall-clock times
    runs_59 = json.loads((META_DIR / "runs_59.json").read_text()) if (META_DIR / "runs_59.json").is_file() else {}
    pm_final_mins: list[float] = []
    for s in [0, 1, 2]:
        pm = runs_59.get(f"partymimic_s{s}", {}).get("partymimic_csv")
        if pm:
            pm_final_mins.append(float(pm["est_final_pure_min"]))
    pm_mean_final_min = float(np.mean(pm_final_mins)) if pm_final_mins else 53.6
    summary["partymimic_final_pure_mins"] = pm_final_mins
    summary["partymimic_mean_final_pure_min"] = round(pm_mean_final_min, 2)

    # 1. All 7 main methods
    for spec in METHOD_SPECS:
        mkey = spec["key"]
        mrec: dict[str, Any] = {
            "label": spec["label"],
            "runs": spec["runs"],
            "vram_gb": spec["vram_gb"],
            "steps_60m_B": spec["steps_60m_B"],
            "gpu": spec["gpu"],
            "bones_ema": {},
            "bones_online_60m": {},
            "ood_60m_ema": {},
            "per_run_60m_ema": {},
        }
        for t in TIMES:
            items = []
            for rn in spec["runs"]:
                d = load_eval_json(rn, "bones_seed", t, "ema")
                if d is not None:
                    items.append(d)
                else:
                    # Expected missing: nablamimic_g1cuda_s0 diverged at iter 6450 (~19m)
                    if not (rn == "nablamimic_g1cuda_s0" and t >= 30):
                        summary["missing_files"].append(f"{rn}/bones_seed_t{t:02d}m_ema.json")
            mrec["bones_ema"][str(t)] = agg_dicts(items)

        # 60m Online & per-run 60m EMA
        onl_items = []
        ema60_items_noncollapsed = []
        for rn in spec["runs"]:
            d_ema = load_eval_json(rn, "bones_seed", 60, "ema")
            d_onl = load_eval_json(rn, "bones_seed", 60, "online")
            if d_ema is not None:
                mrec["per_run_60m_ema"][rn] = {k: d_ema[k] for k in METRICS if k in d_ema}
                if float(d_ema["norm_return"]) > 0.80:
                    ema60_items_noncollapsed.append(d_ema)
            if d_onl is not None:
                onl_items.append(d_onl)
            elif rn != "nablamimic_g1cuda_s0":
                summary["missing_files"].append(f"{rn}/bones_seed_t60m_online.json")
        mrec["bones_online_60m"] = agg_dicts(onl_items)
        if mkey == "gsac":
            mrec["bones_ema_60m_noncollapsed"] = agg_dicts(ema60_items_noncollapsed)
            onl_ok = [x for x in onl_items if float(x["norm_return"]) > 0.80]
            mrec["bones_online_60m_noncollapsed"] = agg_dicts(onl_ok)

        # OOD at 60m EMA
        for ds in ["lafan1", "parkour16", "php5"]:
            ds_items = []
            ds_ok = []
            for rn in spec["runs"]:
                d = load_eval_json(rn, ds, 60, "ema")
                if d is not None:
                    ds_items.append(d)
                    if mkey != "gsac" or rn != "gsac_s0":
                        ds_ok.append(d)
                elif rn != "nablamimic_g1cuda_s0":
                    summary["missing_files"].append(f"{rn}/{ds}_t60m_ema.json")
            mrec["ood_60m_ema"][ds] = agg_dicts(ds_items)
            if mkey == "gsac":
                mrec["ood_60m_ema_noncollapsed"] = mrec.get("ood_60m_ema_noncollapsed", {})
                mrec["ood_60m_ema_noncollapsed"][ds] = agg_dicts(ds_ok)

        summary["methods"][mkey] = mrec

    # 2. Official MimicNow 15m schedule (3 seeds)
    mn15_ema, mn15_onl = [], []
    for s in [0, 1, 2]:
        d1 = load_eval_json(f"mimicnow_15m_s{s}", "bones_seed", 15, "ema")
        d2 = load_eval_json(f"mimicnow_15m_s{s}", "bones_seed", 15, "online")
        if d1:
            mn15_ema.append(d1)
        if d2:
            mn15_onl.append(d2)
    summary["mimicnow_15m"] = {"ema": agg_dicts(mn15_ema), "online": agg_dicts(mn15_onl)}

    # 3. Official Pre-Trained Reference Anchors
    anc_dir = EVAL_DIR / "official_anchors"
    if anc_dir.is_dir():
        for tag in ["mimicnow_official_s0", "partymimic_official"]:
            summary["official_anchors"][tag] = {}
            for ds in ["bones129k", "lafan1", "parkour16", "php5"]:
                p = anc_dir / f"{tag}_{ds}.json"
                if p.is_file():
                    d = json.loads(p.read_text())
                    summary["official_anchors"][tag][ds] = {k: d[k] for k in METRICS if k in d}

    # 4. Sim2Sim Gap (G1CUDA vs MJWarp, N=2048)
    if SIM2SIM_DIR.is_dir():
        for p in sorted(SIM2SIM_DIR.glob("*.json")):
            summary["sim2sim_gap"][p.stem] = json.loads(p.read_text())

    # 4b. Live Self-Collision Physics Sensitivity Control (N=2,048)
    if SC_CTRL_DIR.is_dir():
        for tag in ["symsapo_s0", "mimicnow_60m_s0", "partymimic_s0", "nablamimic_g1cuda_s1",
                    "gsac_s1", "supermimic_orig_s0", "nablamimic_engine_s0"]:
            p_off = SC_CTRL_DIR / f"{tag}_scOFF.json"
            p_on = SC_CTRL_DIR / f"{tag}_scON.json"
            if p_off.is_file() and p_on.is_file():
                a, b = json.loads(p_off.read_text()), json.loads(p_on.read_text())
                summary["sc_physics_control"][tag] = {
                    "sc_off": {k: a[k] for k in ("norm_return", "n_failed", "strict_success_rate_pct", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct", "action_rate")},
                    "sc_on": {k: b[k] for k in ("norm_return", "n_failed", "strict_success_rate_pct", "E_mpjpe_mm", "E_g_mpjpe_mm", "self_contact_rate_pct", "action_rate")},
                    "delta_on_minus_off": {
                        "norm_return": round(b["norm_return"] - a["norm_return"], 5),
                        "n_failed": int(b["n_failed"] - a["n_failed"]),
                        "E_mpjpe_mm": round(b["E_mpjpe_mm"] - a["E_mpjpe_mm"], 3),
                        "self_contact_rate_pct": round(b["self_contact_rate_pct"] - a["self_contact_rate_pct"], 3),
                    },
                }

    # 5. Pro 6000D Tuning Ablations (N=2048)
    if TUNE_DIR.is_dir():
        for p in sorted(TUNE_DIR.glob("*.json")):
            if p.stem.endswith("_g0"):
                continue
            d = json.loads(p.read_text())
            summary["tuning_pro6000d"][p.stem] = {
                k: d[k] for k in ("norm_return", "n_failed", "success_rate_pct", "strict_success_rate_pct",
                                  "E_mpjpe_mm", "E_g_mpjpe_mm", "jerr_rad", "self_contact_rate_pct", "action_rate")
                if k in d
            }

    out_p = ROOT / "results" / "boneseed_paper_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ============================================================================
# FIGURE 2: 7-Method BONES-SEED (129,487 clips) Wall-Clock Learning Curves
# ============================================================================

def plot_fig2(summary: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.7))
    pm_final_x = summary["partymimic_mean_final_pure_min"]

    for spec in METHOD_SPECS:
        mk = spec["key"]
        mrec = summary["methods"][mk]["bones_ema"]
        xs, ys_ret, sd_ret, ys_fail, sd_fail = [], [], [], [], []
        for t in TIMES:
            rec = mrec.get(str(t), {})
            if "norm_return" not in rec:
                continue
            x_val = pm_final_x if (mk == "partymimic" and t == 60) else float(t)
            # For GSAC at 60m, plot surviving s1/s2 solid and all-3-seed mean as hollow annotation
            if mk == "gsac" and t == 60 and "norm_return" in summary["methods"]["gsac"].get("bones_ema_60m_noncollapsed", {}):
                nc = summary["methods"]["gsac"]["bones_ema_60m_noncollapsed"]
                xs.append(x_val)
                ys_ret.append(nc["norm_return"]["mean"])
                sd_ret.append(nc["norm_return"]["std"])
                ys_fail.append(nc["n_failed"]["mean"])
                sd_fail.append(nc["n_failed"]["std"])
            else:
                xs.append(x_val)
                ys_ret.append(rec["norm_return"]["mean"])
                sd_ret.append(rec["norm_return"]["std"])
                ys_fail.append(rec["n_failed"]["mean"])
                sd_fail.append(rec["n_failed"]["std"])
        if not xs:
            continue
        x_arr = np.array(xs)
        y_arr = np.array(ys_ret)
        s_arr = np.array(sd_ret)
        ax1.plot(x_arr, y_arr, label=spec["label"], color=spec["color"], marker=spec["marker"],
                 linestyle=spec["ls"], linewidth=spec["lw"], markersize=6.2, zorder=4)
        ax1.fill_between(x_arr, y_arr - s_arr, np.minimum(1.0, y_arr + s_arr),
                         color=spec["color"], alpha=0.14, zorder=2)

        f_arr = np.array(ys_fail)
        fs_arr = np.array(sd_fail)
        ax2.plot(x_arr, f_arr, label=spec["label"], color=spec["color"], marker=spec["marker"],
                 linestyle=spec["ls"], linewidth=spec["lw"], markersize=6.2, zorder=4)
        ax2.fill_between(x_arr, np.maximum(0.0, f_arr - fs_arr), f_arr + fs_arr,
                         color=spec["color"], alpha=0.14, zorder=2)

    # Overlay GSAC all-3-seed mean at 60m (including s0 55.9m collapse) honestly!
    gsac60_all = summary["methods"]["gsac"]["bones_ema"].get("60", {})
    if "norm_return" in gsac60_all and gsac60_all.get("n_seeds", 0) == 3:
        g_all_r = gsac60_all["norm_return"]["mean"]
        g_all_f = gsac60_all["n_failed"]["mean"]
        ax1.scatter([60.0], [g_all_r], facecolors="white", edgecolors="#E69F00", marker="P", s=82, lw=1.9, zorder=6)
        ax1.annotate(
            f"GSAC all-3: {g_all_r:.3f}\n(s0 @ 55.9m)",
            xy=(60.0, g_all_r), xytext=(62.5, g_all_r - 0.004),
            fontsize=7.6, color="#9A6700", va="center",
            arrowprops=dict(arrowstyle="->", color="#E69F00", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF5", ec="#E69F00", alpha=0.95),
        )
        ax2.scatter([60.0], [g_all_f], facecolors="white", edgecolors="#E69F00", marker="P", s=82, lw=1.9, zorder=6)
        ax2.annotate(
            "GSAC all-3\n(incl. s0)",
            xy=(60.0, g_all_f), xytext=(45.5, 4200),
            fontsize=7.5, color="#9A6700", ha="center",
            arrowprops=dict(arrowstyle="->", color="#E69F00", lw=1.0),
        )

    # Overlay MimicNow official 15m schedule marker
    mn15 = summary["mimicnow_15m"].get("ema", {})
    if "norm_return" in mn15:
        ax1.scatter([15.0], [mn15["norm_return"]["mean"]], facecolors="white", edgecolors="#D55E00",
                    marker="s", s=72, lw=1.9, zorder=6, label="MimicNow (official 15m sched)")
        ax2.scatter([15.0], [mn15["n_failed"]["mean"]], facecolors="white", edgecolors="#D55E00",
                    marker="s", s=72, lw=1.9, zorder=6)

    # Official pre-trained anchors as subtle horizontal dotted lines
    anc = summary.get("official_anchors", {})
    if "mimicnow_official_s0" in anc and "bones129k" in anc["mimicnow_official_s0"]:
        v = anc["mimicnow_official_s0"]["bones129k"]["norm_return"]
        ax1.axhline(v, color="#D55E00", ls=":", lw=1.1, alpha=0.65)
        ax1.text(61.5, v - 0.001, f"Official MimicNow ({v:.4f})", fontsize=7.5, color="#A84A00", va="top", ha="left")
    if "partymimic_official" in anc and "bones129k" in anc["partymimic_official"]:
        v = anc["partymimic_official"]["bones129k"]["norm_return"]
        ax1.axhline(v, color="#009E73", ls=":", lw=1.1, alpha=0.65)
        ax1.text(61.5, v + 0.0015, f"Official PartyMimic ({v:.4f})", fontsize=7.5, color="#006D4F", va="bottom", ha="left")

    # Inset zooming into 5-15m fast-start region cleanly in bottom-center (zero overlap with x=60!)
    axins = ax1.inset_axes([0.24, 0.09, 0.44, 0.39])
    for spec in METHOD_SPECS:
        mk = spec["key"]
        mrec = summary["methods"][mk]["bones_ema"]
        xs_i, ys_i = [], []
        for t in [5, 10, 15]:
            rec = mrec.get(str(t), {})
            if "norm_return" in rec:
                xs_i.append(float(t))
                ys_i.append(rec["norm_return"]["mean"])
        if xs_i:
            axins.plot(xs_i, ys_i, color=spec["color"], marker=spec["marker"],
                       linestyle=spec["ls"], linewidth=1.7, markersize=4.5)
    axins.set_xlim(4.2, 15.8)
    axins.set_ylim(0.82, 0.965)
    axins.set_xticks([5, 10, 15])
    axins.set_title("Early 5–15 min Zoom", fontsize=8.2, fontweight="bold", pad=2)
    axins.tick_params(labelsize=7.5)
    axins.grid(True, alpha=0.25, linestyle="--")

    ax1.set_title("(a) Normalized Tracking Return vs. Pure Training Wall-Clock")
    ax1.set_xlabel("Pure Training Wall-Clock (minutes)")
    ax1.set_ylabel("Mean Normalized Return (129,487 Clips)")
    ax1.set_xlim(2, 79)
    ax1.set_ylim(0.815, 0.972)
    ax1.set_xticks([5, 10, 15, 30, 45, 60])

    ax2.set_title("(b) Failed Clips out of 129,487 (Symlog Scale, Lower is Better)")
    ax2.set_xlabel("Pure Training Wall-Clock (minutes)")
    ax2.set_ylabel("Failed Clips / 129,487")
    ax2.set_yscale("symlog", linthresh=5.0)
    ax2.set_xlim(2, 63)
    ax2.set_ylim(-0.3, 9500)
    ax2.set_xticks([5, 10, 15, 30, 45, 60])
    ax2.set_yticks([0, 2, 5, 20, 100, 500, 2000, 5000])
    ax2.get_yaxis().set_major_formatter(FuncFormatter(lambda y, _: f"{int(round(y)):,}" if y >= 0 else ""))

    # Annotate MimicNow 0-fail achievement cleanly in open white space (y=24)
    mn60 = summary["methods"]["mimicnow_60m"]["bones_ema"].get("60", {})
    if "n_failed" in mn60:
        ax2.annotate(
            f"MimicNow 60m: {mn60['n_failed']['mean']:.1f} / 129,487 fail\n(100.0% succ / 99.99% strict)",
            xy=(60.0, mn60["n_failed"]["mean"]), xytext=(24.0, 22.0),
            fontsize=7.9, color="#A84A00", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2, connectionstyle="arc3,rad=0.12"),
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7F0", ec="#D55E00", alpha=0.95),
        )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=True,
               facecolor="white", edgecolor="#DDDDDD")
    fig.text(
        0.5, -0.04,
        "Strict unified deterministic MuJoCo-Warp (4×5ms, zero noise/DR, 100% deployable EMA Actor) over all 129,487 BONES-SEED clips (mean ± 1σ, 3 seeds). "
        "*NablaEngine OOMed on RTX 5090 (54.3 GB > 32.6 GB) → RTX 6000D fallback. NablaMimic(G1CUDA) s0 diverged @ 19m (30/60m = s1,s2); GSAC solid 60m = non-collapsed s1,s2.",
        ha="center", fontsize=8.0, color="#444444", style="italic",
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.94])
    out = ART_DIR / "fig2_boneseed_wallclock_curves.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ============================================================================
# FIGURE 3: 60-Min Multi-Axis Quality / Self-Contact / Smoothness Pareto
# ============================================================================

def plot_fig3(summary: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1))

    # Helper to fetch 60m EMA stats (non-collapsed for GSAC + separate all-3 hollow marker)
    pts = []
    for spec in METHOD_SPECS:
        mk = spec["key"]
        rec = (
            summary["methods"]["gsac"].get("bones_ema_60m_noncollapsed", {})
            if mk == "gsac"
            else summary["methods"][mk]["bones_ema"].get("60", {})
        )
        if "norm_return" not in rec:
            continue
        pts.append((spec, rec))

    # Panel (a): E_mpjpe_mm (x, lower better) vs norm_return (y, higher better)
    ax = axes[0]
    for spec, rec in pts:
        x, xs = rec["E_mpjpe_mm"]["mean"], rec["E_mpjpe_mm"]["std"]
        y, ys = rec["norm_return"]["mean"], rec["norm_return"]["std"]
        ax.errorbar(x, y, xerr=xs, yerr=ys, fmt=spec["marker"], color=spec["color"],
                    markersize=8.5, capsize=3, lw=1.4, label=spec["short"], zorder=5)
    # Official anchors (hollow)
    anc = summary.get("official_anchors", {})
    if "mimicnow_official_s0" in anc and "bones129k" in anc["mimicnow_official_s0"]:
        a = anc["mimicnow_official_s0"]["bones129k"]
        ax.scatter([a["E_mpjpe_mm"]], [a["norm_return"]], facecolors="none", edgecolors="#D55E00", marker="s", s=85, lw=1.7, zorder=4)
    if "partymimic_official" in anc and "bones129k" in anc["partymimic_official"]:
        a = anc["partymimic_official"]["bones129k"]
        ax.scatter([a["E_mpjpe_mm"]], [a["norm_return"]], facecolors="none", edgecolors="#009E73", marker="^", s=90, lw=1.7, zorder=4)
    ax.set_title("(a) Local Pose Precision vs. Return")
    ax.set_xlabel("Local Body MPJPE $E_{\\mathrm{mpjpe}}$ (mm)  $\\leftarrow$ better")
    ax.set_ylabel("Mean Normalized Return  $\\rightarrow$ better")
    ax.set_xlim(26.5, 12.2)
    ax.set_ylim(0.903, 0.967)

    # Panel (b): self_contact_rate_pct (x, lower better) vs norm_return (y, higher better)
    ax = axes[1]
    for spec, rec in pts:
        x, xs = rec["self_contact_rate_pct"]["mean"], rec["self_contact_rate_pct"]["std"]
        y, ys = rec["norm_return"]["mean"], rec["norm_return"]["std"]
        ax.errorbar(x, y, xerr=xs, yerr=ys, fmt=spec["marker"], color=spec["color"],
                    markersize=8.5, capsize=3, lw=1.4, zorder=5)
    # Draw Pareto segment connecting MimicNow and SymSAPO (label cleanly BELOW dashed line!)
    mn_r = summary["methods"]["mimicnow_60m"]["bones_ema"].get("60", {})
    sp_r = summary["methods"]["symsapo"]["bones_ema"].get("60", {})
    if "norm_return" in mn_r and "norm_return" in sp_r:
        ax.plot(
            [mn_r["self_contact_rate_pct"]["mean"], sp_r["self_contact_rate_pct"]["mean"]],
            [mn_r["norm_return"]["mean"], sp_r["norm_return"]["mean"]],
            color="#333333", ls="--", lw=1.2, alpha=0.65, zorder=3,
        )
        ax.text(
            0.5 * (mn_r["self_contact_rate_pct"]["mean"] + sp_r["self_contact_rate_pct"]["mean"]),
            0.5 * (mn_r["norm_return"]["mean"] + sp_r["norm_return"]["mean"]) - 0.0055,
            "Return vs. Self-Contact\nPareto Frontier",
            fontsize=8.0, ha="center", va="top", color="#333333", style="italic",
        )
    ax.set_title("(b) Self-Contact Rate vs. Return")
    ax.set_xlabel("Self-Contact Frame Rate (%)  $\\leftarrow$ better")
    ax.set_ylabel("Mean Normalized Return  $\\rightarrow$ better")
    ax.set_xlim(27.5, -1.8)
    ax.set_ylim(0.903, 0.967)

    # Panel (c): action_rate (x, lower better) vs E_g_mpjpe_mm (y, lower better)
    ax = axes[2]
    for spec, rec in pts:
        x, xs = rec["action_rate"]["mean"], rec["action_rate"]["std"]
        y, ys = rec["E_g_mpjpe_mm"]["mean"], rec["E_g_mpjpe_mm"]["std"]
        ax.errorbar(x, y, xerr=xs, yerr=ys, fmt=spec["marker"], color=spec["color"],
                    markersize=8.5, capsize=3, lw=1.4, zorder=5)
    ax.set_title("(c) Deployment Smoothness vs. Global Drift")
    ax.set_xlabel("Action Rate $\\|a_t - a_{t-1}\\|_2^2$  $\\leftarrow$ smoother")
    ax.set_ylabel("Global MPJPE $E_g$ (mm)  $\\leftarrow$ less drift")
    ax.set_xlim(0.635, 0.275)
    ax.set_ylim(635, 25)

    # Carefully tuned non-overlapping label offsets (all inside axes bounds!)
    for ax_i, (xk, yk, offsets) in enumerate([
        ("E_mpjpe_mm", "norm_return", {
            "symsapo": (9, -12), "mimicnow_60m": (9, 6), "partymimic": (-10, -14),
            "nablamimic_g1cuda": (9, -12), "gsac": (12, -13),
            "supermimic_orig": (10, 8), "nablamimic_engine": (10, -11),
        }),
        ("self_contact_rate_pct", "norm_return", {
            "symsapo": (8, -14), "mimicnow_60m": (-10, -15), "partymimic": (10, 6),
            "nablamimic_g1cuda": (10, 6), "gsac": (10, -13),
            "supermimic_orig": (10, -12), "nablamimic_engine": (10, -12),
        }),
        ("action_rate", "E_g_mpjpe_mm", {
            "symsapo": (-8, 10), "mimicnow_60m": (0, -18), "partymimic": (10, -12),
            "nablamimic_g1cuda": (10, 4), "gsac": (10, -10),
            "supermimic_orig": (-10, -12), "nablamimic_engine": (6, -18),
        }),
    ]):
        ax = axes[ax_i]
        for spec, rec in pts:
            dx, dy = offsets.get(spec["key"], (8, 8))
            ax.annotate(
                spec["short"],
                xy=(rec[xk]["mean"], rec[yk]["mean"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                color=spec["color"],
                fontweight="bold",
                ha="left" if dx >= 0 else "right",
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=7, frameon=True,
               facecolor="white", edgecolor="#DDDDDD")
    fig.text(
        0.5, -0.04,
        "All axes oriented so top-right = strictly better. Hollow markers in (a) denote official pre-trained MimicNow & PartyMimic checkpoints. "
        "GSAC shows non-collapsed seeds (s1, s2); NablaMimic(G1CUDA) shows surviving seeds (s1, s2).",
        ha="center", fontsize=8.0, color="#444444", style="italic",
    )
    plt.tight_layout(rect=[0, 0.0, 1, 0.94])
    out = ART_DIR / "fig3_pareto_quality_smoothness.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ============================================================================
# FIGURE 4: Engine Speedup vs Algorithm Decoupling + Sim2Sim Transfer
# ============================================================================

def plot_fig4(summary: dict[str, Any]) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.1))
    sub_keys = ["nablamimic_engine", "nablamimic_g1cuda", "gsac", "symsapo"]

    # Panel (a): Wall-clock decoupling curves
    for mk in sub_keys:
        spec = SPEC_BY_KEY[mk]
        mrec = summary["methods"][mk]["bones_ema"]
        xs, ys, sds = [], [], []
        for t in TIMES:
            rec = mrec.get(str(t), {})
            if mk == "gsac" and t == 60 and "norm_return" in summary["methods"]["gsac"].get("bones_ema_60m_noncollapsed", {}):
                rec = summary["methods"]["gsac"]["bones_ema_60m_noncollapsed"]
            if "norm_return" not in rec:
                continue
            xs.append(float(t))
            ys.append(rec["norm_return"]["mean"])
            sds.append(rec["norm_return"]["std"])
        x_a, y_a, s_a = np.array(xs), np.array(ys), np.array(sds)
        ax1.plot(x_a, y_a, label=spec["label"], color=spec["color"], marker=spec["marker"],
                 ls=spec["ls"], lw=2.3, markersize=6.5)
        ax1.fill_between(x_a, y_a - s_a, np.minimum(1.0, y_a + s_a), color=spec["color"], alpha=0.14)

    # Vertical decoupling brackets at 60m
    r_ne = summary["methods"]["nablamimic_engine"]["bones_ema"].get("60", {}).get("norm_return", {}).get("mean")
    r_ng = summary["methods"]["nablamimic_g1cuda"]["bones_ema"].get("60", {}).get("norm_return", {}).get("mean")
    r_sp = summary["methods"]["symsapo"]["bones_ema"].get("60", {}).get("norm_return", {}).get("mean")
    if r_ne and r_ng and r_sp:
        ax1.annotate("", xy=(61.5, r_ng), xytext=(61.5, r_ne),
                     arrowprops=dict(arrowstyle="<->", color="#CC79A7", lw=1.8))
        ax1.text(62.5, 0.5 * (r_ne + r_ng), f"$\\Delta_{{\\mathrm{{Engine}}}}$\n+{r_ng - r_ne:.3f}",
                 fontsize=8.2, color="#8E3B6B", fontweight="bold", va="center")
        ax1.annotate("", xy=(61.5, r_sp), xytext=(61.5, r_ng),
                     arrowprops=dict(arrowstyle="<->", color="#0072B2", lw=1.8))
        ax1.text(62.5, 0.5 * (r_ng + r_sp), f"$\\Delta_{{\\mathrm{{Algo}}}}$\n+{r_sp - r_ng:.3f}",
                 fontsize=8.2, color="#005385", fontweight="bold", va="center")
    ax1.set_title("(a) Engine vs. Algorithm Gain on 129k Clips")
    ax1.set_xlabel("Pure Training Wall-Clock (minutes)")
    ax1.set_ylabel("Mean Normalized Return")
    ax1.set_xlim(2, 72)
    ax1.set_xticks([5, 10, 15, 30, 60])
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # Panel (b): Training VRAM (GB) & 60m Throughput (Billion steps)
    labels_b = ["NablaMimic\n(NablaEngine*)", "NablaMimic\n(G1CUDA)", "GSAC\n(G1CUDA)", "SymSAPO\n(G1CUDA)"]
    vrams = [SPEC_BY_KEY[k]["vram_gb"] for k in sub_keys]
    steps_b = [SPEC_BY_KEY[k]["steps_60m_B"] for k in sub_keys]
    cols = [SPEC_BY_KEY[k]["color"] for k in sub_keys]
    x_pos = np.arange(len(sub_keys))
    w = 0.36
    bars1 = ax2.bar(x_pos - w / 2, vrams, width=w, color=cols, alpha=0.88, edgecolor="#222222", lw=0.7, label="Peak VRAM (GB)")
    ax2.axhline(32.6, color="#C00000", ls="--", lw=1.4, label="RTX 5090 Limit (32.6 GB)")
    ax2.set_ylabel("Peak Training VRAM (GB)")
    ax2.set_ylim(0, 66)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels_b, fontsize=8.3)
    for b, v in zip(bars1, vrams):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}G", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.grid(False)
    bars2 = ax2b.bar(x_pos + w / 2, steps_b, width=w, color=cols, alpha=0.35, hatch="//", edgecolor="#222222", lw=0.7, label="60m Sim Steps (B)")
    ax2b.set_ylabel("60-Min Env Steps (Billions)")
    ax2b.set_ylim(0, 6.8)
    for b, v in zip(bars2, steps_b):
        ax2b.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}B", ha="center", va="bottom", fontsize=7.8)
    ax2.set_title("(b) Training Memory & 60m Throughput")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    # Panel (c): Paired G1CUDA -> MuJoCo-Warp Sim2Sim Fidelity (N=2,048 stratified clips)
    s2s_order = [
        ("sim2sim_nablamimic_engine_s0", "Nabla\n(Engine*)"),
        ("sim2sim_nablamimic_g1cuda_s1", "Nabla\n(G1CUDA)"),
        ("sim2sim_gsac_s1", "GSAC\n(G1CUDA)"),
        ("sim2sim_symsapo_s0", "SymSAPO\n(G1CUDA)"),
    ]
    s2s = summary.get("sim2sim_gap", {})
    g1_vals, mjw_vals, lbls_c, deltas = [], [], [], []
    for key, lbl in s2s_order:
        if key in s2s:
            g1_vals.append(s2s[key]["g1cuda"]["norm_return"])
            mjw_vals.append(s2s[key]["mjwarp"]["norm_return"])
            deltas.append(s2s[key]["delta_mjwarp_minus_g1cuda"]["norm_return"])
            lbls_c.append(lbl)
    if g1_vals:
        xc = np.arange(len(g1_vals))
        wc = 0.35
        b1 = ax3.bar(xc - wc / 2, g1_vals, width=wc, color="#3B82F6", alpha=0.85, edgecolor="#1E3A8A", lw=0.7, label="Native G1CUDA (4×5ms)")
        b2 = ax3.bar(xc + wc / 2, mjw_vals, width=wc, color="#10B981", alpha=0.85, edgecolor="#065F46", lw=0.7, label="Unified MuJoCo-Warp (4×5ms)")
        for i, (vg, vm, dl) in enumerate(zip(g1_vals, mjw_vals, deltas)):
            ax3.text(i, max(vg, vm) + 0.004, f"$\\Delta$={dl:+.4f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#222222")
        ax3.set_xticks(xc)
        ax3.set_xticklabels(lbls_c, fontsize=8.4)
        ax3.set_ylim(0.88, 0.985)
        ax3.set_ylabel("Mean Normalized Return (2,048 Clips)")
        ax3.set_title("(c) Paired Sim2Sim Transfer Fidelity")
        ax3.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    fig.text(
        0.5, -0.04,
        "Left: Replacing NablaEngine with G1CUDA under 100% identical configs/bones.args yields 3.0× steps, 2.3× less VRAM (unblocking RTX 5090), and +0.033 return; "
        "SymSAPO adds further algorithmic gain with 0/3 collapses. Right: G1CUDA-trained policies transfer to MuJoCo-Warp with only -0.0035 to -0.0090 return gap.",
        ha="center", fontsize=8.0, color="#444444", style="italic",
    )
    plt.tight_layout()
    out = ART_DIR / "fig4_engine_vs_algo_decoupling.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ============================================================================
# FIGURE 5: 129k-Clip Hard-Tail Quantiles & Zero-Shot OOD Generalization
# ============================================================================

def plot_fig5(summary: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))

    # Panel (a): 129,487-clip hard-tail quantile profile (p1, p5, p10, median, p90)
    q_keys = ["ret_p1", "ret_p5", "ret_p10", "ret_median", "ret_p90"]
    q_lbls = ["p1\n(Worst 1%)", "p5\n(Worst 5%)", "p10\n(Worst 10%)", "Median\n(p50)", "p90\n(Top 10%)"]
    qx = np.arange(len(q_keys))

    for spec in METHOD_SPECS:
        mk = spec["key"]
        rec = (
            summary["methods"]["gsac"].get("bones_ema_60m_noncollapsed", {})
            if mk == "gsac"
            else summary["methods"][mk]["bones_ema"].get("60", {})
        )
        if "ret_p1" not in rec:
            continue
        ys = [rec[k]["mean"] for k in q_keys]
        sds = [rec[k]["std"] for k in q_keys]
        strict_pct = rec["strict_success_rate_pct"]["mean"]
        lbl = f"{spec['short']} (strict {strict_pct:.2f}%)"
        ax1.plot(qx, ys, label=lbl, color=spec["color"], marker=spec["marker"],
                 ls=spec["ls"], lw=spec["lw"], markersize=6.5)
        ax1.fill_between(qx, np.array(ys) - np.array(sds), np.minimum(1.0, np.array(ys) + np.array(sds)),
                         color=spec["color"], alpha=0.12)

    ax1.set_title("(a) 129,487-Clip Return Quantiles at 60m (Hard-Tail Exposure)")
    ax1.set_xticks(qx)
    ax1.set_xticklabels(q_lbls, fontsize=9.0)
    ax1.set_ylabel("Normalized Tracking Return")
    ax1.set_ylim(0.38, 1.005)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    # Panel (b): Zero-Shot OOD Grouped Bar Chart (LAFAN1, Parkour16, PHP5)
    ood_sets = [("lafan1", "LAFAN1\n(40 long clips)"), ("parkour16", "Parkour16\n(296 clips)"), ("php5", "PHP5\n(30 clips)")]
    x_g = np.arange(len(ood_sets))
    n_m = len(METHOD_SPECS)
    bw = 0.80 / n_m

    for i, spec in enumerate(METHOD_SPECS):
        mk = spec["key"]
        ood_dict = (
            summary["methods"]["gsac"].get("ood_60m_ema_noncollapsed", {})
            if mk == "gsac"
            else summary["methods"][mk]["ood_60m_ema"]
        )
        means, stds = [], []
        for ds, _ in ood_sets:
            r = ood_dict.get(ds, {})
            means.append(r["norm_return"]["mean"] if "norm_return" in r else 0.0)
            stds.append(r["norm_return"]["std"] if "norm_return" in r else 0.0)
        offs = (i - (n_m - 1) / 2.0) * bw
        ax2.bar(x_g + offs, means, width=bw * 0.92, yerr=stds, capsize=2.2,
                color=spec["color"], alpha=0.88, edgecolor="#222222", lw=0.6,
                error_kw=dict(lw=0.9), label=spec["short"])

    # Overlay official pre-trained reference anchors as clean horizontal markers per OOD dataset
    anc = summary.get("official_anchors", {})
    for j, (ds, _) in enumerate(ood_sets):
        if "mimicnow_official_s0" in anc and ds in anc["mimicnow_official_s0"]:
            v = anc["mimicnow_official_s0"][ds]["norm_return"]
            ax2.hlines(v, j - 0.42, j + 0.42, colors="#D55E00", linestyles=":", lw=1.6,
                       label="Official MimicNow" if j == 0 else None)
        if "partymimic_official" in anc and ds in anc["partymimic_official"]:
            v = anc["partymimic_official"][ds]["norm_return"]
            ax2.hlines(v, j - 0.42, j + 0.42, colors="#009E73", linestyles="--", lw=1.5,
                       label="Official PartyMimic" if j == 0 else None)

    ax2.set_title("(b) Zero-Shot Out-of-Distribution (OOD) Generalization (60m EMA)")
    ax2.set_xticks(x_g)
    ax2.set_xticklabels([lbl for _, lbl in ood_sets], fontsize=9.2)
    ax2.set_ylabel("Mean Normalized Return")
    ax2.set_ylim(0.0, 0.92)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white")

    fig.text(
        0.5, -0.04,
        "Left: p1/p5 tail quantiles reveal MimicNow's near-zero catastrophic failure tail alongside SymSAPO's highest median/p90 precision. "
        "Right: Zero-shot transfer from BONES-SEED (no fine-tuning) to unseen long-horizon LAFAN1, Parkour16, and PHP5 benchmarks.",
        ha="center", fontsize=8.0, color="#444444", style="italic",
    )
    plt.tight_layout()
    out = ART_DIR / "fig5_hardtail_cdf_and_ood.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ============================================================================
# COMPLETE COPY-PASTE LATEX TABLES (tables/paper_tables.tex)
# ============================================================================

def _pm(rec: dict[str, Any], k: str, nd: int = 4, scale: float = 1.0) -> str:
    if k not in rec:
        return "--"
    m = rec[k]["mean"] * scale
    s = rec[k]["std"] * scale
    if rec.get("n_seeds", 0) <= 1:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} $\\pm$ {s:.{nd}f}"


def write_latex_tables(summary: dict[str, Any]) -> Path:
    parts: list[str] = []
    parts.append("% Auto-generated by scripts/generate_paper_assets.py — 100% data-backed LaTeX tables\n")

    # Table 1: Part A Engine Benchmark (verbatim from partA_engine_tables.tex)
    pA = TBL_DIR / "partA_engine_tables.tex"
    if pA.is_file():
        parts.append("% ==================== TABLE 1: PHYSICS ENGINE BENCHMARK ====================\n")
        parts.append(pA.read_text().strip() + "\n\n")

    # Table 2: Main 7-Method BONES-SEED (129,487 clips) Table
    lines = [
        "% ==================== TABLE 2: BONES-SEED 129k MAIN BENCHMARK ====================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{\\textbf{7-Method BONES-SEED (129,487 clips / 47.34M frames) Unified Evaluation} under strict deterministic MuJoCo-Warp (4$\\times$5\\,ms, zero noise/DR, 100\\% deployable EMA Actor; mean $\\pm$ std over 3 seeds). "
        "$^*$NablaEngine OOMed on RTX~5090 (54.3\\,GB $>$ 32.6\\,GB) and ran on RTX~6000D. "
        "$^\\dagger$NablaMimic(G1CUDA) s0 diverged at iter 6,450 (19\\,m); 60\\,m row averages surviving s1,s2. "
        "$^\\ddagger$GSAC s0 suffered off-policy collapse at 55.9\\,m; both surviving (s1,s2) and all-3-seed means are reported honestly. "
        "$^\\S$PartyMimic reached 60.2/49.6/51.1\\,m pure train inside 1.02\\,h total budget.}",
        "\\label{tab:boneseed_main}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        "Method (60m Budget) & 15m Ret $\\uparrow$ & 60m Ret (EMA) $\\uparrow$ & 60m Ret (Onl) $\\uparrow$ & Fail / 129k $\\downarrow$ & Strict\\% $\\uparrow$ & $E_{\\mathrm{mpjpe}}$ (mm) $\\downarrow$ & $E_g$ (mm) $\\downarrow$ & $E_q$ (rad) $\\downarrow$ & SC\\% $\\downarrow$ & ActR $\\downarrow$ \\\\",
        "\\midrule",
    ]
    label_tex = {
        "symsapo": "\\textbf{SymSAPO (G1CUDA)}",
        "mimicnow_60m": "\\textbf{MimicNow (60m)}",
        "partymimic": "PartyMimic$^\\S$",
        "nablamimic_g1cuda": "NablaMimic (G1CUDA)$^\\dagger$",
        "gsac": "GSAC (G1CUDA, s1--s2)$^\\ddagger$",
        "supermimic_orig": "SuperMimic (Orig MLP)",
        "nablamimic_engine": "NablaMimic (NablaEngine)$^*$",
    }
    for spec in METHOD_SPECS:
        mk = spec["key"]
        r15 = summary["methods"][mk]["bones_ema"].get("15", {})
        r60 = (
            summary["methods"]["gsac"].get("bones_ema_60m_noncollapsed", {})
            if mk == "gsac"
            else summary["methods"][mk]["bones_ema"].get("60", {})
        )
        r60o = (
            summary["methods"]["gsac"].get("bones_online_60m_noncollapsed", {})
            if mk == "gsac"
            else summary["methods"][mk]["bones_online_60m"]
        )
        lines.append(
            f"{label_tex[mk]} & {_pm(r15, 'norm_return', 4)} & {_pm(r60, 'norm_return', 4)} & "
            f"{_pm(r60o, 'norm_return', 4)} & {_pm(r60, 'n_failed', 1)} & {_pm(r60, 'strict_success_rate_pct', 2)} & "
            f"{_pm(r60, 'E_mpjpe_mm', 1)} & {_pm(r60, 'E_g_mpjpe_mm', 1)} & {_pm(r60, 'jerr_rad', 4)} & "
            f"{_pm(r60, 'self_contact_rate_pct', 2)} & {_pm(r60, 'action_rate', 3)} \\\\"
        )
        if mk == "gsac":
            r60_all = summary["methods"]["gsac"]["bones_ema"].get("60", {})
            r60o_all = summary["methods"]["gsac"]["bones_online_60m"]
            lines.append(
                f"\\quad \\textit{{GSAC (all 3 seeds incl. s0)}} & {_pm(r15, 'norm_return', 4)} & {_pm(r60_all, 'norm_return', 4)} & "
                f"{_pm(r60o_all, 'norm_return', 4)} & {_pm(r60_all, 'n_failed', 1)} & {_pm(r60_all, 'strict_success_rate_pct', 2)} & "
                f"{_pm(r60_all, 'E_mpjpe_mm', 1)} & {_pm(r60_all, 'E_g_mpjpe_mm', 1)} & {_pm(r60_all, 'jerr_rad', 4)} & "
                f"{_pm(r60_all, 'self_contact_rate_pct', 2)} & {_pm(r60_all, 'action_rate', 3)} \\\\"
            )
    # Extra reference rows: MimicNow 15m official schedule + Pretrained Official Anchors
    lines.append("\\midrule")
    mn15e = summary["mimicnow_15m"].get("ema", {})
    mn15o = summary["mimicnow_15m"].get("online", {})
    lines.append(
        f"MimicNow (official 15m sched) & {_pm(mn15e, 'norm_return', 4)} & -- & "
        f"{_pm(mn15o, 'norm_return', 4)} & {_pm(mn15e, 'n_failed', 1)} & {_pm(mn15e, 'strict_success_rate_pct', 2)} & "
        f"{_pm(mn15e, 'E_mpjpe_mm', 1)} & {_pm(mn15e, 'E_g_mpjpe_mm', 1)} & {_pm(mn15e, 'jerr_rad', 4)} & "
        f"{_pm(mn15e, 'self_contact_rate_pct', 2)} & {_pm(mn15e, 'action_rate', 3)} \\\\"
    )
    anc = summary.get("official_anchors", {})
    for akey, albl in [("mimicnow_official_s0", "Official Pre-Trained MimicNow (ref)"),
                       ("partymimic_official", "Official Pre-Trained PartyMimic (ref)")]:
        a = anc.get(akey, {}).get("bones129k")
        if a:
            lines.append(
                f"\\textit{{{albl}}} & -- & {a['norm_return']:.4f} & -- & {int(a['n_failed'])} & "
                f"{a['strict_success_rate_pct']:.2f} & {a['E_mpjpe_mm']:.1f} & {a['E_g_mpjpe_mm']:.1f} & "
                f"{a['jerr_rad']:.4f} & {a['self_contact_rate_pct']:.2f} & {a['action_rate']:.3f} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}\n"]
    parts.append("\n".join(lines) + "\n")

    # Table 3: Zero-Shot OOD Generalization
    lines = [
        "% ==================== TABLE 3: ZERO-SHOT OOD GENERALIZATION ====================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{\\textbf{Zero-Shot Out-of-Distribution Generalization} of 60-minute BONES-SEED EMA Actors on LAFAN1 (40 long clips), Parkour16 (296 clips), and PHP5 (30 clips) under strict deterministic MuJoCo-Warp (mean $\\pm$ std over seeds).}",
        "\\label{tab:ood_generalization}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{LAFAN1 (40 clips)} & \\multicolumn{3}{c}{Parkour16 (296 clips)} & \\multicolumn{3}{c}{PHP5 (30 clips)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
        "Method & Ret $\\uparrow$ & Succ\\% $\\uparrow$ & MPJPE (mm) $\\downarrow$ & Ret $\\uparrow$ & Succ\\% $\\uparrow$ & MPJPE (mm) $\\downarrow$ & Ret $\\uparrow$ & Succ\\% $\\uparrow$ & MPJPE (mm) $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for spec in METHOD_SPECS:
        mk = spec["key"]
        od = summary["methods"]["gsac"].get("ood_60m_ema_noncollapsed", {}) if mk == "gsac" else summary["methods"][mk]["ood_60m_ema"]
        cells = []
        for ds in ["lafan1", "parkour16", "php5"]:
            r = od.get(ds, {})
            cells += [_pm(r, "norm_return", 4), _pm(r, "success_rate_pct", 1), _pm(r, "E_mpjpe_mm", 1)]
        lines.append(f"{label_tex[mk]} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    for akey, albl in [("mimicnow_official_s0", "Official Pre-Trained MimicNow (ref)"),
                       ("partymimic_official", "Official Pre-Trained PartyMimic (ref)")]:
        cells = []
        ok = True
        for ds in ["lafan1", "parkour16", "php5"]:
            a = anc.get(akey, {}).get(ds)
            if not a:
                ok = False
                break
            cells += [f"{a['norm_return']:.4f}", f"{a['success_rate_pct']:.1f}", f"{a['E_mpjpe_mm']:.1f}"]
        if ok:
            lines.append(f"\\textit{{{albl}}} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}\n"]
    parts.append("\n".join(lines) + "\n")

    # Table 4: Paired Sim2Sim Gap (G1CUDA vs MJWarp, N=2,048)
    s2s = summary.get("sim2sim_gap", {})
    if s2s:
        lines = [
            "% ==================== TABLE 4: PAIRED G1CUDA -> MUJOCO-WARP SIM2SIM GAP ====================",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{\\textbf{Paired Sim2Sim Transfer Gap}: Native G1CUDA (4$\\times$5\\,ms) vs. Unified MuJoCo-Warp (4$\\times$5\\,ms) evaluated on the exact same 2,048 length-stratified BONES-SEED clips, deployable Actors, and MDP metrics.}",
            "\\label{tab:sim2sim_gap}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "Checkpoint (60m EMA) & G1CUDA Ret & MJWarp Ret & $\\Delta$Ret & $\\Delta E_{\\mathrm{mpjpe}}$ (mm) & $\\Delta E_g$ (mm) & G1 / MJW Fail & Pearson $r$ & Clip MAE \\\\",
            "\\midrule",
        ]
        for key, lbl in [
            ("sim2sim_symsapo_s0", "SymSAPO (s0)"),
            ("sim2sim_nablamimic_g1cuda_s1", "NablaMimic (G1CUDA, s1)"),
            ("sim2sim_nablamimic_engine_s0", "NablaMimic (NablaEngine, s0)"),
            ("sim2sim_gsac_s1", "GSAC (s1)"),
        ]:
            if key in s2s:
                d = s2s[key]
                g, m, dl, ps = d["g1cuda"], d["mjwarp"], d["delta_mjwarp_minus_g1cuda"], d["paired_stats"]
                lines.append(
                    f"{lbl} & {g['norm_return']:.4f} & {m['norm_return']:.4f} & {dl['norm_return']:+.4f} & "
                    f"{dl['E_mpjpe_mm']:+.2f} & {dl['E_g_mpjpe_mm']:+.2f} & {g['n_failed']} / {m['n_failed']} & "
                    f"{ps['pearson_r_norm_return']:.4f} & {ps['mean_abs_clip_return_diff']:.4f} \\\\"
                )
        lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}\n"]
        parts.append("\n".join(lines) + "\n")

    # Table 5: Pro 6000D Tuning Ablations (<=28GB VRAM)
    tn = summary.get("tuning_pro6000d", {})
    if tn:
        lines = [
            "% ==================== TABLE 5: PRO 6000D HYPERPARAMETER TUNING ABLATION ====================",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{\\textbf{Pro 6000D Tuning Sweep ($\\le$28\\,GB VRAM Cap)} for SymSAPO and GSAC evaluated on 2,048 length-stratified BONES-SEED clips under strict MuJoCo-Warp (EMA). Bold rows denote final configs selected for the 3-seed RTX~5090 paper suite.}",
            "\\label{tab:pro6000d_tuning}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llccccccc}",
            "\\toprule",
            "Run ID & Key Configuration & Budget & Ret $\\uparrow$ & Fail / 2048 $\\downarrow$ & $E_{\\mathrm{mpjpe}}$ (mm) $\\downarrow$ & $E_g$ (mm) $\\downarrow$ & $E_q$ (rad) $\\downarrow$ & ActR $\\downarrow$ \\\\",
            "\\midrule",
        ]
        tune_rows = [
            ("sapo_T1_20m_ema", "\\textbf{SymSAPO T1 (selected*)}", "h512, W=2048, H=24, 5ms$\\times$4, lr=5e-4 (19.4G)", "20m"),
            ("sapo_T2_20m_ema", "SymSAPO T2", "h768, W=2048, H=16, 5ms$\\times$4 (19.6G)", "20m"),
            ("sapo_T3_20m_ema", "SymSAPO T3", "h512, W=4096, H=16, lr=7.5e-4 (23.4G)", "20m"),
            ("sapo_T4_12m_ema", "SymSAPO T4", "h512, W=4096, 10$\\to$5ms @ 180s, std=-0.35 (23.0G)", "12m"),
            ("sapo_T5_12m_ema", "SymSAPO T5", "h512, W=2048, H16$\\to$24, 10$\\to$5ms (24.7G)", "12m"),
            ("gsac_T1_10m_ema", "GSAC T1 (10m peak)", "h512, u=8/pf=4, lr=3e-4, hard=0.35, mult=1.0 (20.0G)", "10m"),
            ("gsac_T1_20m_ema", "GSAC T1 (20m drift)", "same as T1 above (shows 2$\\times$ SAC drift)", "20m"),
            ("gsac_T2_20m_ema", "GSAC T2", "a768/c512, u=8/pf=4, lr=5e-4, hard=0.35 (19.5G)", "20m"),
            ("gsac_T4_12m_ema", "GSAC T4", "h512, progressive 10$\\to$5ms (18.4G)", "12m"),
            ("gsac_T6_20m_ema", "GSAC T6", "h512, u=8/pf=8 (1:1), lr=3e-4, hard=0.15 (18.3G)", "20m"),
            ("gsac_T8_10m_ema", "\\textbf{GSAC T8 (selected, 10m)}", "h512, u=8/pf=4, mult=1.5, hard=0.15, std=-0.35 (18.3G)", "10m"),
            ("gsac_T8_15m_ema", "\\textbf{GSAC T8 (selected, 15m)}", "same as T8 above (2.8$\\times$ lower $E_g$ drift)", "15m"),
        ]
        for k, nm, desc, bud in tune_rows:
            if k in tn:
                r = tn[k]
                lines.append(
                    f"{nm} & {desc} & {bud} & {r['norm_return']:.4f} & {int(r['n_failed'])} & "
                    f"{r['E_mpjpe_mm']:.1f} & {r['E_g_mpjpe_mm']:.1f} & {r['jerr_rad']:.4f} & {r['action_rate']:.3f} \\\\"
                )
        lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}\n"]
        parts.append("\n".join(lines) + "\n")

    # Table 6: Live Self-Collision Physics Sensitivity Control (N=2,048)
    scc = summary.get("sc_physics_control", {})
    if scc:
        lines = [
            "% ==================== TABLE 6: LIVE SELF-COLLISION PHYSICS SENSITIVITY CONTROL ====================",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{\\textbf{Live Self-Collision Physics Sensitivity Control} on 2,048 length-stratified BONES-SEED clips (60m EMA Actors): standard Uni-SuperMimic physics (\\texttt{sc\\_phys=Off}, passive probe) vs. enabling live robot-vs-robot contact forces (\\texttt{sc\\_phys=On}) in MuJoCo-Warp. MimicNow (trained with Newton self-collisions) is invariant ($\\Delta$Ret=$-0.0002$, 0 extra falls) and takes \\#1 under live self-collision physics.}",
            "\\label{tab:sc_physics_control}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "Checkpoint (60m EMA) & Ret (Off) & Ret (On) & $\\Delta$Ret & Fail (Off $\\to$ On) & SC\\% (Off $\\to$ On) & MPJPE Off/On (mm) & $E_g$ Off/On (mm) & ActR Off/On \\\\",
            "\\midrule",
        ]
        sc_labels = [
            ("mimicnow_60m_s0", "\\textbf{MimicNow (60m, s0)}"),
            ("symsapo_s0", "SymSAPO (s0)"),
            ("nablamimic_g1cuda_s1", "NablaMimic (G1CUDA, s1)"),
            ("partymimic_s0", "PartyMimic (s0)"),
            ("supermimic_orig_s0", "SuperMimic (Orig MLP, s0)"),
            ("gsac_s1", "GSAC (s1)"),
            ("nablamimic_engine_s0", "NablaMimic (NablaEngine, s0)"),
        ]
        for k, lbl in sc_labels:
            if k in scc:
                a, b, dl = scc[k]["sc_off"], scc[k]["sc_on"], scc[k]["delta_on_minus_off"]
                lines.append(
                    f"{lbl} & {a['norm_return']:.4f} & {b['norm_return']:.4f} & {dl['norm_return']:+.4f} & "
                    f"{int(a['n_failed'])} $\\to$ {int(b['n_failed'])} ({dl['n_failed']:+d}) & "
                    f"{a['self_contact_rate_pct']:.2f} $\\to$ {b['self_contact_rate_pct']:.2f} & "
                    f"{a['E_mpjpe_mm']:.1f} / {b['E_mpjpe_mm']:.1f} & "
                    f"{a['E_g_mpjpe_mm']:.1f} / {b['E_g_mpjpe_mm']:.1f} & "
                    f"{a['action_rate']:.3f} / {b['action_rate']:.3f} \\\\"
                )
        lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}\n"]
        parts.append("\n".join(lines) + "\n")

    out_tex = TBL_DIR / "paper_tables.tex"
    out_tex.write_text("\n".join(parts), encoding="utf-8")
    return out_tex


def print_console_audit(summary: dict[str, Any]) -> None:
    print(f"\n=== AUDIT: Missing expected eval files = {len(summary['missing_files'])} ===")
    if summary["missing_files"]:
        for m in summary["missing_files"][:25]:
            print("  MISSING:", m)
        if len(summary["missing_files"]) > 25:
            print(f"  ... (+{len(summary['missing_files']) - 25} more)")
    print("\n=== 60m BONES-SEED (129,487 clips) SUMMARY ===")
    hdr = f"{'Method':32s} | {'N':>2s} | {'15m Ret':>12s} | {'60m EMA':>12s} | {'60m Onl':>12s} | {'Fail':>11s} | {'Strict%':>10s} | {'MPJPE':>9s} | {'Eg':>9s} | {'SC%':>9s} | {'ActR':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for spec in METHOD_SPECS:
        mk = spec["key"]
        r15 = summary["methods"][mk]["bones_ema"].get("15", {})
        r60 = summary["methods"]["gsac"].get("bones_ema_60m_noncollapsed", {}) if mk == "gsac" else summary["methods"][mk]["bones_ema"].get("60", {})
        r60o = summary["methods"]["gsac"].get("bones_online_60m_noncollapsed", {}) if mk == "gsac" else summary["methods"][mk]["bones_online_60m"]
        def f1(r, k, nd=4):
            if k not in r: return "--"
            return f"{r[k]['mean']:.{nd}f}±{r[k]['std']:.{nd}f}" if r.get("n_seeds", 0) > 1 else f"{r[k]['mean']:.{nd}f}"
        print(
            f"{spec['label']:32s} | {r60.get('n_seeds', 0):2d} | {f1(r15,'norm_return',4):>12s} | {f1(r60,'norm_return',4):>12s} | "
            f"{f1(r60o,'norm_return',4):>12s} | {f1(r60,'n_failed',1):>11s} | {f1(r60,'strict_success_rate_pct',2):>10s} | "
            f"{f1(r60,'E_mpjpe_mm',1):>9s} | {f1(r60,'E_g_mpjpe_mm',1):>9s} | {f1(r60,'self_contact_rate_pct',2):>9s} | {f1(r60,'action_rate',3):>9s}"
        )


def main() -> None:
    summary = collect_all_data()
    print_console_audit(summary)
    f2 = plot_fig2(summary)
    f3 = plot_fig3(summary)
    f4 = plot_fig4(summary)
    f5 = plot_fig5(summary)
    tex = write_latex_tables(summary)
    print("\nGenerated artifacts:")
    for p in (f2, f3, f4, f5, tex):
        print(" ", p)


if __name__ == "__main__":
    main()
