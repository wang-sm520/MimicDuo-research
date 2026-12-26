"""Unified campaign summary, verification tables, and publication-grade plots.

Reads all verified logs and JSON artifacts under runs/ and bench/ to produce:
  - bench/campaign_summary.json
  - bench/plots/fig1_speedup_roofline.png
  - bench/plots/fig2_bptt_parity.png
  - bench/plots/fig3_gsac_vs_baselines.png
  - bench/plots/fig4_gsac_ablations.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
BENCH = ROOT / "bench"
PLOTS = BENCH / "plots"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def summarize_gsac_run(run_dir: Path) -> dict[str, Any] | None:
    log_path = run_dir / "log.jsonl"
    if not log_path.exists():
        return None
    rows = load_jsonl(log_path)
    if not rows:
        return None
    eval_rows = [r for r in rows if "eval_return" in r]
    last = rows[-1]
    done = (run_dir / "DONE").exists()

    # Handle continued runs by keeping full trajectory
    best_onl = max(eval_rows, key=lambda r: r["eval_return"]) if eval_rows else None
    ema_rows = [r for r in eval_rows if "eval_ema_return" in r]
    best_ema = max(ema_rows, key=lambda r: r["eval_ema_return"]) if ema_rows else None
    last_ev = eval_rows[-1] if eval_rows else None

    # Estimate steady ms/iter (excluding eval overhead) from log entries without eval
    non_eval = [r for r in rows if "eval_return" not in r and r.get("iter", 0) >= 600]
    ms_per_iter = None
    if len(non_eval) >= 3:
        dts = []
        for a, b in zip(non_eval[:-1], non_eval[1:]):
            di = b["iter"] - a["iter"]
            dw = b["wall_s"] - a["wall_s"]
            if di == 200 and 0 < dw < 200:
                dts.append(1000.0 * dw / di)
        if dts:
            ms_per_iter = float(np.median(dts))

    return {
        "name": run_dir.name,
        "done": done,
        "iters": int(last["iter"]),
        "updates": int(last.get("updates", 0)),
        "env_steps_m": round(float(last["env_steps"]) / 1e6, 2),
        "wall_min": round(float(last["wall_s"]) / 60.0, 2),
        "ms_per_iter_med": round(ms_per_iter, 1) if ms_per_iter is not None else None,
        "last_eval": {
            "iter": int(last_ev["iter"]),
            "steps_m": round(float(last_ev["env_steps"]) / 1e6, 2),
            "wall_min": round(float(last_ev["wall_s"]) / 60.0, 2),
            "ret": round(float(last_ev["eval_return"]), 4),
            "alive": round(float(last_ev["eval_alive"]), 4),
            "solved": int(round((1.0 - float(last_ev["eval_failed"])) * 40)),
            "ret_alive": round(float(last_ev["eval_ret_alive"]), 4),
            "jerr": round(float(last_ev["eval_jerr"]), 4),
            "terms": last_ev.get("eval_terms", {}),
            "ema_ret": round(float(last_ev["eval_ema_return"]), 4) if "eval_ema_return" in last_ev else None,
            "ema_alive": round(float(last_ev["eval_ema_alive"]), 4) if "eval_ema_alive" in last_ev else None,
            "ema_solved": int(round((1.0 - float(last_ev["eval_ema_failed"])) * 40)) if "eval_ema_failed" in last_ev else None,
            "ema_jerr": round(float(last_ev["eval_ema_jerr"]), 4) if "eval_ema_jerr" in last_ev else None,
            "cos": round(float(last_ev["sobolev_cos_sim"]), 3) if "sobolev_cos_sim" in last_ev else None,
        } if last_ev else None,
        "best_onl": {
            "iter": int(best_onl["iter"]),
            "steps_m": round(float(best_onl["env_steps"]) / 1e6, 2),
            "ret": round(float(best_onl["eval_return"]), 4),
            "alive": round(float(best_onl["eval_alive"]), 4),
            "solved": int(round((1.0 - float(best_onl["eval_failed"])) * 40)),
            "jerr": round(float(best_onl["eval_jerr"]), 4),
        } if best_onl else None,
        "best_ema": {
            "iter": int(best_ema["iter"]),
            "steps_m": round(float(best_ema["env_steps"]) / 1e6, 2),
            "ret": round(float(best_ema["eval_ema_return"]), 4),
            "alive": round(float(best_ema["eval_ema_alive"]), 4),
            "solved": int(round((1.0 - float(best_ema["eval_ema_failed"])) * 40)),
            "jerr": round(float(best_ema["eval_ema_jerr"]), 4),
        } if best_ema else None,
        "curve": [
            {
                "iter": int(r["iter"]),
                "steps_m": float(r["env_steps"]) / 1e6,
                "wall_min": float(r["wall_s"]) / 60.0,
                "ret": float(r["eval_return"]),
                "ema_ret": float(r["eval_ema_return"]) if "eval_ema_return" in r else float(r["eval_return"]),
                "alive": float(r["eval_alive"]),
                "ema_alive": float(r["eval_ema_alive"]) if "eval_ema_alive" in r else float(r["eval_alive"]),
                "jerr": float(r["eval_jerr"]),
                "ema_jerr": float(r["eval_ema_jerr"]) if "eval_ema_jerr" in r else float(r["eval_jerr"]),
                "cos": float(r["sobolev_cos_sim"]) if "sobolev_cos_sim" in r else None,
            }
            for r in eval_rows
        ],
    }


def summarize_bptt_run(run_dir: Path) -> dict[str, Any] | None:
    log_path = run_dir / "log.jsonl"
    if not log_path.exists():
        return None
    rows = load_jsonl(log_path)
    if not rows:
        return None
    last = rows[-1]
    iters_ms = [float(r["iter_s"]) * 1000.0 for r in rows if r.get("iter", 0) >= 100 and "iter_s" in r]
    steady_ms = float(np.median(iters_ms)) if iters_ms else float(last.get("iter_s", 0.0)) * 1000.0

    # Read eval JSONs
    evals: dict[str, Any] = {}
    for ef in sorted(run_dir.glob("eval*.json")):
        d = json.loads(ef.read_text())
        entries = {}
        for k, v in d.items():
            if isinstance(v, dict) and "full_norm_return" in v:
                entries[k] = {
                    "ret": round(float(v["full_norm_return"]), 4),
                    "alive": round(float(v["alive_frac"]), 4),
                    "solved": int(round((1.0 - float(v["failed_frac"])) * 40)),
                    "ret_alive": round(float(v["return_per_alive_step"]), 4),
                    "jerr": round(float(v.get("mean_joint_err_rad", v.get("jerr", 0.0))), 4)
                    if ("mean_joint_err_rad" in v or "jerr" in v) else None,
                    "terms": {tk: round(float(tv), 4) for tk, tv in v.get("term_frac_alive", {}).items()},
                    "falls": v.get("fall_cause_counts", {}),
                }
                # Check alternate jerr key name
                if entries[k]["jerr"] is None:
                    for jk in ("joint_abs_err_mean", "joint_err_mean_rad", "joint_err_rad", "mean_abs_jerr", "joint_pos_err_rad"):
                        if jk in v:
                            entries[k]["jerr"] = round(float(v[jk]), 4)
                            break
        evals[ef.stem] = entries

    vram = None
    for r in reversed(rows):
        if "gpu_mem_gb" in r and isinstance(r["gpu_mem_gb"], dict):
            vram = r["gpu_mem_gb"].get("peak_allocated")
            break

    return {
        "name": run_dir.name,
        "done": (run_dir / "DONE").exists(),
        "iters": int(last["iter"]),
        "env_steps_m": round(float(last["env_steps"]) / 1e6, 2),
        "steady_ms_iter": round(steady_ms, 2),
        "pure_train_min": round(steady_ms * int(last["iter"]) / 1000.0 / 60.0, 2),
        "total_wall_min": round(float(last["wall_s"]) / 60.0, 2),
        "peak_vram_gb": vram,
        "evals": evals,
    }


def make_plots(summary: dict[str, Any]) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Fig 1: Track 1 & 2 — 8-Stage Speedup & Roofline + VRAM
    # ------------------------------------------------------------------
    sp4090 = summary["speedup"]["rtx4090"]
    sp6000 = summary["speedup"]["rtx6000d"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    stage_order = [
        ("Orig JAX\nNablaMimic", None),
        ("JAX\nG1Cuda", None),
        ("S1: Eager\nFP32", "S1_eager_pt_fp32"),
        ("S2: +CUDA\nTask", "S2_eager_cuda_fp32"),
        ("S3: +BF16\nHoist/Dec", "S3_eager_bf16_hoist"),
        ("S5a: +CUDA\nGraph", "S5a_graph_single_legacy"),
        ("S6a: V3\n1-Stream", "S6a_graph_single_v3"),
        ("S6b: V3\nRoofline", "S6b_graph_multi_v3_overlap"),
    ]

    def _get_ms(sp: dict, cfg: str, sid: str | None, fallback: float | None) -> float:
        if sid is None:
            return float(fallback) if fallback is not None else np.nan
        for st in sp["configs"][cfg]["stages"]:
            if st["stage_id"] == sid:
                return float(st["ms_per_iter"])
        return np.nan

    labels = [x[0] for x in stage_order]
    x = np.arange(len(labels))
    w = 0.36

    # Panel A: RTX 4090 (5msx4 & 10msx2)
    ax = axes[0]
    y_5ms = [_get_ms(sp4090, "5ms4", sid, 565.1 if i == 0 else 546.2) for i, (_, sid) in enumerate(stage_order)]
    y_10ms = [_get_ms(sp4090, "10ms2", sid, np.nan if i == 0 else 485.5) for i, (_, sid) in enumerate(stage_order)]
    b1 = ax.bar(x - w / 2, y_5ms, w, label="5ms×4 substeps", color="#2563eb", alpha=0.9)
    b2 = ax.bar(x + w / 2, np.nan_to_num(y_10ms, nan=0.0), w, label="10ms×2 substeps", color="#10b981", alpha=0.9)
    for rect, val in zip(b1, y_5ms):
        if np.isfinite(val):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 12, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for rect, val in zip(b2, y_10ms):
        if np.isfinite(val):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 12, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5, color="#047857", fontweight="bold")
    ax.axhline(sp4090["configs"]["5ms4"]["roofline"]["sequential_ideal_floor_ms"], ls="--", lw=1.2, color="#1d4ed8", alpha=0.7, label="5ms×4 ideal floor (222 ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=22, ha="right")
    ax.set_ylabel("Iteration Time (ms / iter, lower is better)")
    ax.set_title("(a) RTX 4090 (sm_89): Staged Speedup")
    ax.set_ylim(0, 930)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel B: Blackwell RTX 6000D (5msx4 & 10msx2)
    ax = axes[1]
    stage_6000 = stage_order[2:]
    lbl6 = [s[0] for s in stage_6000]
    x6 = np.arange(len(lbl6))
    y6_5 = [_get_ms(sp6000, "5ms4", sid, None) for _, sid in stage_6000]
    y6_10 = [_get_ms(sp6000, "10ms2", sid, None) for _, sid in stage_6000]
    b1 = ax.bar(x6 - w / 2, y6_5, w, label="5ms×4 (213.8 ms = 1.23M sps)", color="#7c3aed", alpha=0.9)
    b2 = ax.bar(x6 + w / 2, y6_10, w, label="10ms×2 (162.0 ms = 1.62M sps)", color="#f59e0b", alpha=0.9)
    for rect, val in zip(b1, y6_5):
        if np.isfinite(val):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 12, f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for rect, val in zip(b2, y6_10):
        if np.isfinite(val):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 12, f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, color="#b45309", fontweight="bold")
    ax.set_xticks(x6)
    ax.set_xticklabels(lbl6, fontsize=8, rotation=22, ha="right")
    ax.set_ylabel("Iteration Time (ms / iter)")
    ax.set_title("(b) Blackwell RTX 6000D (sm_120): Staged Speedup")
    ax.set_ylim(0, 930)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel C: Throughput & Peak VRAM comparison
    ax = axes[2]
    sys_names = ["Orig JAX\nNablaMimic\n(5ms×4)", "JAX G1Cuda\n(5ms×4)", "PyTorch V3\n4090 (5ms×4)", "PyTorch V3\n4090 (10ms×2)", "PyTorch V3\n6000D (10ms×2)"]
    sps_m = [0.464, 0.480, 1.229, 1.529, 1.662]
    vram_gb = [33.73, 28.24, 10.52, 10.23, 10.23]
    xs = np.arange(len(sys_names))
    ax2 = ax.twinx()
    bars_sps = ax.bar(xs - 0.18, sps_m, 0.34, color="#0ea5e9", label="Throughput (M env-steps/s)")
    bars_mem = ax2.bar(xs + 0.18, vram_gb, 0.34, color="#ef4444", alpha=0.75, label="Peak VRAM (GB)")
    for r, v in zip(bars_sps, sps_m):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.04, f"{v:.2f}M", ha="center", va="bottom", fontsize=7.5, color="#0369a1", fontweight="bold")
    for r, v in zip(bars_mem, vram_gb):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}G", ha="center", va="bottom", fontsize=7.5, color="#b91c1c", fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(sys_names, fontsize=7.5)
    ax.set_ylabel("Env Steps / sec (Millions)", color="#0369a1")
    ax2.set_ylabel("Peak VRAM (GB)", color="#b91c1c")
    ax.set_ylim(0, 2.0)
    ax2.set_ylim(0, 40)
    ax2.grid(False)
    ax.set_title("(c) Throughput vs Peak VRAM (3.5× Speed, 3.3× Less VRAM)")
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, loc="upper center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(PLOTS / "fig1_speedup_roofline.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Track 1 & 2 — 1k/2k BPTT Training Parity (Iter & Wall-Clock)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    bptt_specs = [
        ("nablamimic_1k_orig_5msx4", "eval_own", "engine_5msx4", "Orig JAX NablaMimic (5ms×4, 9.5m)", "#64748b", "--", "o"),
        ("nablamimic_1k_g1cuda_5msx4", "eval_own", "g1cuda_5msx4", "JAX G1Cuda (5ms×4, 9.2m)", "#f59e0b", "-.", "s"),
        ("nablamimic_pt_1k_5msx4", "eval_nominal", "nominal", "PyTorch CUDA/Graph V3 (5ms×4, 4090, 3.6m)", "#2563eb", "-", "^"),
        ("nablamimic_pt_2k_5msx4", "eval_nominal", "nominal", "PyTorch CUDA/Graph V3 2k (5ms×4, 4090, 7.3m)", "#1d4ed8", "-", "D"),
        ("nablamimic_pt_1k_10msx2_rtx6000d", "eval_nominal", "nominal", "PyTorch CUDA/Graph V3 (10ms×2, 6000D, 2.6m)", "#10b981", "-", "v"),
    ]
    for rname, ek, suf, label, col, ls, mk in bptt_specs:
        r = summary["bptt"].get(rname)
        if not r or ek not in r["evals"]:
            continue
        pts = []
        for k, v in r["evals"][ek].items():
            if not k.startswith("it"):
                continue
            it = int(k.split("/")[0][2:])
            pts.append((it, it * r["steady_ms_iter"] / 1000.0 / 60.0, v["ret"]))
        pts.sort()
        if not pts:
            continue
        its = [p[0] for p in pts]
        mins = [p[1] for p in pts]
        rets = [p[2] for p in pts]
        axes[0].plot(its, rets, color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=label)
        axes[1].plot(mins, rets, color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=label)

    axes[0].set_xlabel("Training Iteration (1 iter = 262,144 env steps)")
    axes[0].set_ylabel("40-Clip Nominal Full Normalized Return")
    axes[0].set_title("(a) Algorithmic Parity vs Iterations (Zero Algorithmic Change)")
    axes[0].set_ylim(0.45, 0.88)
    axes[0].legend(loc="lower right", fontsize=8)

    axes[1].set_xlabel("Pure Training Wall-Clock Time (minutes)")
    axes[1].set_ylabel("40-Clip Nominal Full Normalized Return")
    axes[1].set_title("(b) Wall-Clock Convergence (2.6–3.6 min vs 9.5 min)")
    axes[1].set_ylim(0.45, 0.88)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig2_bptt_parity.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Track 3 — GSAC vs FlashSAC vs NablaPO BPTT
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    gsac_runs = summary["gsac"]

    def _stitch(name1: str, name2: str | None = None) -> tuple[list[float], list[float]]:
        pts = []
        for nm in ([name1] + ([name2] if name2 else [])):
            r = gsac_runs.get(nm)
            if not r:
                continue
            for p in r["curve"]:
                pts.append((p["steps_m"], p["ema_ret"]))
        # Deduplicate by steps_m keeping later
        mp = {}
        for s, y in pts:
            mp[round(s, 2)] = y
        xs = sorted(mp.keys())
        return xs, [mp[k] for k in xs]

    ax = axes[0]
    curves = [
        ("gsac_r9_champion_h12_lam065_512x3_35k", None, "GSAC v2 H=12, 512×3 (seed 0)", "#dc2626", "-", 2.4),
        ("gsac_r12_champion_h12_replay_seed1_35k", None, "GSAC v2 H=12, replay (seed 1)", "#f97316", "--", 2.0),
        ("gsac_r7_v21_h8_lam030_relnorm", "gsac_r11_v21_lam030_cont45k", "GSAC v2.1 H=8, 512×2 (seed 0)", "#2563eb", "-", 2.2),
        ("gsac_r12_v21_replay_seed1_30k", None, "GSAC v2.1 H=8, replay (seed 1)", "#0ea5e9", "--", 2.0),
        ("gsac_r13_ablation_sobfreq4_25k", None, "GSAC v2.1 sob_freq=4 (4× dec.)", "#14b8a6", "-.", 1.9),
        ("gsac_r12_ablation_sobfreq8_25k", "gsac_r13_sobfreq8_cont35k", "GSAC v2.1 sob_freq=8 (8× dec.)", "#8b5cf6", "-.", 1.9),
        ("gsac_r13_deployable_no_ancpos_25k", "gsac_r13_deployable_no_ancpos_cont35k", "GSAC Deployable (no anc_pos, 1-fr)", "#16a34a", "-", 2.1),
        ("gsac_r12_flashsac_v2recipe_20k", None, "FlashSAC v2-Recipe Control (0th)", "#111827", "-", 2.2),
        ("gsac_r6_flashsac_512_g10_30k", None, "FlashSAC 512×3 Baseline (0th)", "#6b7280", ":", 1.8),
    ]
    for n1, n2, lbl, col, ls, lw in curves:
        xs, ys = _stitch(n1, n2)
        if xs:
            ax.plot(xs, ys, color=col, ls=ls, lw=lw, label=lbl)

    ax.axhline(0.8204, color="#334155", ls="--", lw=1.4, label="NablaPO BPTT 1k (262.1M steps: 0.8204)")
    ax.axhline(0.8503, color="#0f172a", ls=":", lw=1.6, label="NablaPO BPTT 2k (524.3M steps: 0.8503)")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("40-Clip LAFAN1 Full Normalized Return (EMA)")
    ax.set_title("(a) Sample Efficiency: GSAC vs FlashSAC vs 262M–524M BPTT")
    ax.set_xlim(0, 92)
    ax.set_ylim(0, 0.96)
    ax.legend(loc="lower right", fontsize=7.6, ncol=1)

    # Panel B: Per-Term Tracking Comparison (Fair Observability Breakdown)
    ax = axes[1]
    terms_list = ["body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "root_ori", "root_pos"]
    term_labels = ["Body\nPos", "Body\nOri", "Lin\nVel", "Ang\nVel", "Root\nOri", "Root\nPos*"]

    ce_r9 = summary["cross_eval"].get("r9_h12_on_5msx4", {}).get("ema", {}).get("eval_terms")
    if not ce_r9 and gsac_runs.get("gsac_r9_champion_h12_lam065_512x3_35k"):
        ce_r9 = gsac_runs["gsac_r9_champion_h12_lam065_512x3_35k"]["last_eval"]["terms"]
    t_dep = (
        summary["cross_eval"].get("r13_deployable_35k_on_5msx4", {}).get("ema", {}).get("eval_terms")
        or gsac_runs.get("gsac_r13_deployable_no_ancpos_cont35k", {}).get("last_eval", {}).get("terms")
        or gsac_runs.get("gsac_r13_deployable_no_ancpos_25k", {}).get("last_eval", {}).get("terms", {})
    )
    t_bptt1k = summary["bptt"].get("nablamimic_pt_1k_5msx4", {}).get("evals", {}).get("eval_nominal", {}).get("it1000/nominal", {}).get("terms", {})
    t_bptt2k = summary["bptt"].get("nablamimic_pt_2k_5msx4", {}).get("evals", {}).get("eval_nominal", {}).get("it2000/nominal", {}).get("terms", {})

    xt = np.arange(len(terms_list))
    bw = 0.20
    bars_spec = [
        ("GSAC H=12 (71.7M)", ce_r9 or {}, "#dc2626", -1.5 * bw),
        ("GSAC Deploy. (71.7M)", t_dep, "#16a34a", -0.5 * bw),
        ("BPTT 1k (262M)", t_bptt1k, "#2563eb", 0.5 * bw),
        ("BPTT 2k (524M)", t_bptt2k, "#1e293b", 1.5 * bw),
    ]
    for lbl, td, col, off in bars_spec:
        vals = [float(td.get(k, 0.0)) for k in terms_list]
        b = ax.bar(xt + off, vals, bw, label=lbl, color=col, alpha=0.88)
        for rect, v in zip(b, vals):
            if v > 0.05:
                ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_xticks(xt)
    ax.set_xticklabels(term_labels)
    ax.set_ylabel("Per-Alive-Step Normalized Term Score")
    ax.set_title("(b) Per-Term Tracking Quality (*root_pos uses anchor_pos in GSAC)")
    ax.set_ylim(0, 1.13)
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS / "fig3_gsac_vs_baselines.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Track 3 — Controlled Ablation Suite (4 Panels)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # Panel A: Horizon Scaling Law
    ax = axes[0, 0]
    h_names = ["H=0\n(v2 Ctrl)", "H=1\n(v1)", "H=4\n(v1)", "H=4\n(v2.1)", "H=8\n(v2.1)", "H=12\n(v2)"]
    h_runs = [
        "gsac_r12_flashsac_v2recipe_20k",
        "gsac_r5_gsac_h1_lam50_uni_ln_utd8",
        "gsac_r5_gsac_h4_lam50_uni_ln_utd8",
        "gsac_r13_v21_h4_replay_25k",
        "gsac_r11_v21_lam030_cont45k",
        "gsac_r9_champion_h12_lam065_512x3_35k",
    ]
    h_vals = []
    for rn in h_runs:
        r = gsac_runs.get(rn)
        if not r:
            h_vals.append(0.0)
        elif r["best_ema"]:
            h_vals.append(r["best_ema"]["ret"])
        else:
            h_vals.append(r["best_onl"]["ret"])
    cols = ["#6b7280", "#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8", "#dc2626"]
    bars = ax.bar(np.arange(len(h_names)), h_vals, color=cols, alpha=0.92, width=0.58)
    for b, v in zip(bars, h_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(h_names)))
    ax.set_xticklabels(h_names, fontsize=8.8)
    ax.set_ylabel("Peak 40-Clip Return")
    ax.set_title("(a) Sobolev Horizon Scaling Law (H = 0 -> 12)")
    ax.set_ylim(0, 1.02)

    # Panel B: Causal Controls (Proving Sobolev Gradients = Driver)
    ax = axes[0, 1]
    c_specs = [
        ("FlashSAC\nReLU (v1)", "gsac_r5_flashsac_uni_ln_utd8", "#6b7280"),
        ("FlashSAC\nSiLU (v1)", "gsac_r5_flashsac_silu_uni_ln_utd8", "#9ca3af"),
        ("FlashSAC\n512×3 g10", "gsac_r6_flashsac_512_g10_30k", "#4b5563"),
        ("FlashSAC\nv2-Recipe", "gsac_r12_flashsac_v2recipe_20k", "#1f2937"),
        ("GSAC v1\nH=8 (30M)", "gsac_r5_gsac_h8_lam50_uni_ln_utd8", "#2563eb"),
        ("GSAC v2.1\nH=8 (92M)", "gsac_r11_v21_lam030_cont45k", "#dc2626"),
    ]
    cv = []
    for _, rn, _ in c_specs:
        r = gsac_runs.get(rn)
        if not r or not r["last_eval"]:
            cv.append(0.0)
        else:
            cv.append(r["last_eval"]["ema_ret"] if r["last_eval"]["ema_ret"] is not None else r["last_eval"]["ret"])
    bars = ax.bar(np.arange(len(c_specs)), cv, color=[x[2] for x in c_specs], width=0.58)
    for b, v in zip(bars, cv):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(c_specs)))
    ax.set_xticklabels([x[0] for x in c_specs], fontsize=8.5)
    ax.set_ylabel("Final 40-Clip Return")
    ax.set_title("(b) Causal Control: 0th-Order FlashSAC vs 1st-Order GSAC")
    ax.set_ylim(0, 1.02)

    # Panel C: Controlled v2 Component Ablations at 15k iters (30.75M steps)
    ax = axes[1, 0]

    def _val_at_iter(rn: str, target_it: int) -> float:
        r = gsac_runs.get(rn)
        if not r:
            return 0.0
        best = None
        for p in r["curve"]:
            if p["iter"] == target_it:
                return p["ema_ret"]
            if p["iter"] <= target_it:
                best = p["ema_ret"]
        return float(best) if best is not None else 0.0

    ab_items = [
        ("Full v2.1\n(replay, mean, TP)", _val_at_iter("gsac_r10_ablation_action_replay", 15000), "#10b981"),
        ("Action=mix\n(vs replay)", _val_at_iter("gsac_r7_v21_h8_lam030_relnorm", 15000), "#3b82f6"),
        ("SAPO min\n(vs mean)", _val_at_iter("gsac_r10_ablation_sapo_min", 15000), "#f59e0b"),
        ("No TermPen\n(vs TP)", _val_at_iter("gsac_r10_ablation_no_tp", 15000), "#ef4444"),
        ("Uniform\nSampling", _val_at_iter("gsac_r8_v2_uniform_tp_relnorm_ema", 15000), "#8b5cf6"),
        ("sob_freq=8\n(8× decoup.)", _val_at_iter("gsac_r12_ablation_sobfreq8_25k", 15000), "#06b6d4"),
    ]
    bars = ax.bar(np.arange(len(ab_items)), [x[1] for x in ab_items], color=[x[2] for x in ab_items], width=0.58)
    for b, (_, v, _) in zip(bars, ab_items):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(np.arange(len(ab_items)))
    ax.set_xticklabels([x[0] for x in ab_items], fontsize=8.3)
    ax.set_ylabel("40-Clip Return @ 15k iters (30.75M steps)")
    ax.set_title("(c) Controlled GSAC v2 Component Ablations (Matched 30.75M Steps)")
    ax.set_ylim(0, 0.90)

    # Panel D: Wall-Clock Curves for Decoupling & Step-Size Variants
    ax = axes[1, 1]

    def _stitch_wall(name1: str, name2: str | None = None) -> tuple[list[float], list[float]]:
        pts = []
        for nm in ([name1] + ([name2] if name2 else [])):
            r = gsac_runs.get(nm)
            if not r:
                continue
            for p in r["curve"]:
                pts.append((p["wall_min"], p["ema_ret"]))
        mp = {}
        for t, y in pts:
            mp[round(t, 2)] = y
        xs = sorted(mp.keys())
        return xs, [mp[k] for k in xs]

    wc_curves = [
        ("gsac_r12_ablation_sobfreq8_25k", "gsac_r13_sobfreq8_cont35k", "GSAC sob_freq=8 (8× dec., 74ms/it)", "#8b5cf6", "-"),
        ("gsac_r13_ablation_sobfreq4_25k", None, "GSAC sob_freq=4 (4× dec., 91ms/it)", "#14b8a6", "-"),
        ("gsac_r11_v21_10msx2", None, "GSAC sob_freq=2 (10ms×2, 118ms/it)", "#10b981", "-."),
        ("gsac_r12_v21_replay_seed1_30k", None, "GSAC sob_freq=2 (5ms×4, 124ms/it)", "#2563eb", "-"),
        ("gsac_r9_champion_h12_lam065_512x3_35k", None, "GSAC H=12, 512×3 (166ms/it)", "#dc2626", "-"),
        ("gsac_r12_flashsac_v2recipe_20k", None, "FlashSAC v2-Ctrl (∞ dec., 57ms/it)", "#111827", "--"),
    ]
    for n1, n2, lbl, col, ls in wc_curves:
        xs, ys = _stitch_wall(n1, n2)
        if xs:
            ax.plot(xs, ys, color=col, ls=ls, lw=2.0, label=lbl)
    ax.axhline(0.8204, color="#334155", ls=":", lw=1.3, label="BPTT 1k target (0.8204)")
    ax.set_xlabel("Wall-Clock Time (minutes, RTX 4090 / 6000D)")
    ax.set_ylabel("40-Clip Return (EMA)")
    ax.set_title("(d) Wall-Clock Efficiency: Physics Decoupling & Step-Size Tradeoff")
    ax.set_ylim(0, 0.95)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS / "fig4_gsac_ablations.png")
    plt.close(fig)


def main() -> None:
    summary: dict[str, Any] = {
        "speedup": {
            "rtx4090": json.loads((BENCH / "nablamimic_pt_speedup_rtx4090.json").read_text()),
            "rtx6000d": json.loads((BENCH / "nablamimic_pt_speedup_rtx6000d.json").read_text()),
        },
        "bptt": {},
        "gsac": {},
        "cross_eval": {},
    }

    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("nablamimic"):
            res = summarize_bptt_run(d)
            if res:
                summary["bptt"][d.name] = res
        elif d.name.startswith("gsac"):
            res = summarize_gsac_run(d)
            if res:
                summary["gsac"][d.name] = res

    ce_dir = BENCH / "cross_eval"
    if ce_dir.exists():
        for jf in sorted(ce_dir.glob("*.json")):
            summary["cross_eval"][jf.stem] = json.loads(jf.read_text())

    out_path = BENCH / "campaign_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    make_plots(summary)

    # Print crisp verification summary
    print("=== BPTT RUNS ===")
    for name, r in summary["bptt"].items():
        evs = []
        for ek, entries in r["evals"].items():
            if entries:
                last_k = sorted(entries.keys(), key=lambda x: int(x.split("/")[0][2:]) if x.startswith("it") else 0)[-1]
                e = entries[last_k]
                evs.append(f"{ek}[{last_k}]: ret={e['ret']:.4f} al={e['alive']:.4f} s={e['solved']}/40 jerr={e['jerr']}")
        print(f"  {name:35s} it={r['iters']:4d} {r['steady_ms_iter']:6.1f}ms/it pure={r['pure_train_min']:5.2f}m vram={r['peak_vram_gb']} | {' ; '.join(evs)}")

    print("\n=== GSAC / FLASHSAC RUNS ===")
    for name, r in summary["gsac"].items():
        le = r["last_eval"]
        be = r["best_ema"]
        bo = r["best_onl"]
        st = "DONE" if r["done"] else "RUN "
        if le:
            ema_s = f"EMA={le['ema_ret']:.4f}({le['ema_alive']:.3f},{le['ema_solved']}/40,j={le['ema_jerr']:.4f})" if le["ema_ret"] is not None else "no-EMA"
            b_s = f"peakEMA={be['ret']:.4f}@{be['iter']}" if be else f"peak={bo['ret']:.4f}@{bo['iter']}"
            print(f"  [{st}] {name:42s} it={r['iters']:5d} {r['env_steps_m']:5.1f}M {r['wall_min']:5.1f}m ({str(r['ms_per_iter_med']):>5s}ms) | last={le['ret']:.4f} {ema_s} | {b_s}")

    if summary["cross_eval"]:
        print("\n=== CROSS-EVALS ===")
        for k, v in summary["cross_eval"].items():
            onl = v["online"]
            em = v.get("ema")
            s = f"onl={onl['eval_return']:.4f}(al={onl['eval_alive']:.4f},j={onl['eval_jerr']:.4f})"
            if em:
                s += f" | EMA={em['eval_return']:.4f}(al={em['eval_alive']:.4f},j={em['eval_jerr']:.4f})"
            print(f"  {k:28s}: {s}")


if __name__ == "__main__":
    main()
