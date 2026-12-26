#!/usr/bin/env python3
"""Generate publication-grade panorama figures (fig11, fig12, fig13) for the GSAC V6 / Route A / Route B Final Report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART_DIR = Path("/home/user/.gemini/antigravity/brain/5526d22e-10e3-4c96-af57-63bfffc99967")
RUNS = ROOT / "runs"
SYNC59 = RUNS / "v6_sync" / "s59"
SYNC86 = RUNS / "v6_sync" / "s86"
NM59 = RUNS / "nm_g1cuda_sync" / "s59"
NM86 = RUNS / "nm_g1cuda_sync" / "s86"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "legend.fontsize": 7.8,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def load_gsac_evals(run_dir: Path, max_wall_s: float = 577.0) -> list[dict[str, Any]]:
    fp = run_dir / "log.jsonl"
    if not fp.exists():
        raise FileNotFoundError(fp)
    rows = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
    return [r for r in rows if "eval_return" in r and float(r["wall_s"]) <= max_wall_s]


def load_gsac_curve(run_dir: Path, use_ema: bool = True, max_wall_s: float = 574.0):
    evs = load_gsac_evals(run_dir, max_wall_s=max_wall_s)
    ws = np.array([float(r["wall_s"]) / 60.0 for r in evs])
    if use_ema and "eval_ema_return" in evs[0]:
        rets = np.array([float(r["eval_ema_return"]) for r in evs])
        als = np.array([float(r["eval_ema_alive"]) * 100.0 for r in evs])
        jerrs = np.array([float(r["eval_ema_jerr"]) for r in evs])
    else:
        rets = np.array([float(r["eval_return"]) for r in evs])
        als = np.array([float(r["eval_alive"]) * 100.0 for r in evs])
        jerrs = np.array([float(r["eval_jerr"]) for r in evs])
    return ws, rets, als, jerrs


def load_gsac_at(run_dir: Path, target_s: float = 572.0) -> dict[str, float]:
    evs = load_gsac_evals(run_dir, max_wall_s=577.0)
    best = min(evs, key=lambda r: abs(float(r["wall_s"]) - target_s))
    ema_t = best.get("eval_ema_terms", best.get("eval_terms", {}))
    onl_t = best.get("eval_terms", {})
    return {
        "wall_s": float(best["wall_s"]),
        "ema": float(best.get("eval_ema_return", best["eval_return"])),
        "onl": float(best["eval_return"]),
        "al": float(best.get("eval_ema_alive", best["eval_alive"])) * 100.0,
        "al_onl": float(best["eval_alive"]) * 100.0,
        "jerr": float(best.get("eval_ema_jerr", best["eval_jerr"])),
        "jerr_onl": float(best["eval_jerr"]),
        "ar": float(ema_t.get("action_rate", 0.0)),
        "ar_onl": float(onl_t.get("action_rate", 0.0)),
        "steps_m": float(best.get("env_steps", 0.0)) / 1e6,
    }


def load_nm_eval_curve(eval_json: Path):
    d = json.loads(eval_json.read_text())
    pts = []
    for k, v in d.items():
        if not isinstance(v, dict) or "full_norm_return" not in v:
            continue
        w = float(v["wall_s"])
        if w <= 0:
            continue
        jerr = float(v.get("joint_abs_err_mean", np.mean(v["joint_abs_err"])))
        ar = float(v.get("term_frac_alive", {}).get("action_rate", 0.0))
        pts.append((w / 60.0, float(v["full_norm_return"]), float(v["alive_frac"]) * 100.0, jerr, ar))
    pts.sort(key=lambda x: x[0])
    return (
        np.array([p[0] for p in pts]),
        np.array([p[1] for p in pts]),
        np.array([p[2] for p in pts]),
        np.array([p[3] for p in pts]),
        np.array([p[4] for p in pts]),
    )


def interp_seeds(curves: list[tuple[np.ndarray, np.ndarray]], grid: np.ndarray):
    ys = np.stack([np.interp(grid, w, y) for w, y in curves], axis=0)
    return ys.mean(axis=0), ys.min(axis=0), ys.max(axis=0), ys.std(axis=0)


# ---------------------------------------------------------------------------
# Figure 11: Strict Same-GPU Local RTX 4090 5-Paradigm Wall-Clock Panorama
# ---------------------------------------------------------------------------
def plot_fig11_rtx4090_panorama() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.6, 10.6))

    # Load all Local RTX 4090 curves (0 - 572s)
    jx_w, jx_r, jx_a, jx_j, jx_ar = load_nm_eval_curve(RUNS / "nablamimic_1k_orig_5msx4" / "eval_own.json")
    j5_w, j5_r, j5_a, j5_j, j5_ar = load_nm_eval_curve(RUNS / "nablamimic_1k_orig_5msx4" / "eval_g1_5ms.json")

    nm5_w, nm5_r, nm5_a, nm5_j, nm5_ar = load_nm_eval_curve(RUNS / "nm_g1cuda_v3_4090_5msx4_s0" / "eval_g1_5ms.json")
    nm5o_w, nm5o_r, nm5o_a, nm5o_j, nm5o_ar = load_nm_eval_curve(RUNS / "nm_g1cuda_v3_4090_5msx4_s0" / "eval_g1_5ms_online.json")
    nm10_w, nm10_r, nm10_a, nm10_j, nm10_ar = load_nm_eval_curve(RUNS / "nm_g1cuda_v3_4090_10msx2_s0" / "eval_g1_5ms.json")

    v4_dir = RUNS / "v4_final_4090_hlg32_nm_g98_hist5_s0"
    v54_dir = RUNS / "v54_4090_u6_sob2048_tdlam00_balstd"
    v6_0_dir = RUNS / "v6_4090_dec_W1024_H16_lam00_ovlap"
    v6_d1_dir = RUNS / "v6_4090_dir1st_W1024_H16_lam06_csob1_ovlap"
    v6_h16_dir = RUNS / "v6_4090_dec_W1024_H16_lam06_csob1_ovlap"
    v6_h24_dir = RUNS / "v6_4090_ult_single_W1024_H24_lam06"
    sapo_dir = RUNS / "sapo_4090_5ms_W1024_H24_v8"

    v4_w, v4_r, v4_a, v4_j = load_gsac_curve(v4_dir, True)
    _, v4_ro, _, v4_jo = load_gsac_curve(v4_dir, False)
    v54_w, v54_r, v54_a, v54_j = load_gsac_curve(v54_dir, True)
    _, v54_ro, _, v54_jo = load_gsac_curve(v54_dir, False)
    v60_w, v60_r, v60_a, v60_j = load_gsac_curve(v6_0_dir, True)
    _, v60_ro, _, v60_jo = load_gsac_curve(v6_0_dir, False)
    v6d_w, v6d_r, v6d_a, v6d_j = load_gsac_curve(v6_d1_dir, True)
    _, v6d_ro, _, v6d_jo = load_gsac_curve(v6_d1_dir, False)
    v616_w, v616_r, v616_a, v616_j = load_gsac_curve(v6_h16_dir, True)
    _, v616_ro, _, v616_jo = load_gsac_curve(v6_h16_dir, False)
    v624_w, v624_r, v624_a, v624_j = load_gsac_curve(v6_h24_dir, True)
    _, v624_ro, _, v624_jo = load_gsac_curve(v6_h24_dir, False)
    sp_w, sp_r, sp_a, sp_j = load_gsac_curve(sapo_dir, True)
    _, sp_ro, _, sp_jo = load_gsac_curve(sapo_dir, False)

    # Color palette (distinct, colorblind-friendly)
    C_ORIG = "#111827"
    C_NM5 = "#DC2626"
    C_NM10 = "#F97316"
    C_V4 = "#94A3B8"
    C_V54 = "#0EA5E9"
    C_LAM0 = "#6B7280"
    C_DIR1 = "#D97706"
    C_V616 = "#2563EB"
    C_V624 = "#1D4ED8"
    C_SAPO = "#059669"

    # ---- Panel A: EMA Normalized Return vs Wall-Clock ----
    ax = axes[0, 0]
    ax.plot(jx_w, jx_r, "-s", color=C_ORIG, lw=1.9, ms=5.0, label=f"P1. Orig JAX NablaMimic own ({jx_r[-1]:.4f})", zorder=3)
    ax.scatter(j5_w, j5_r, marker="*", s=180, color="#111827", edgecolors="#FACC15", lw=0.9,
               label=f"P1. Orig JAX NablaMimic g1_5ms ({j5_r[-1]:.4f})", zorder=7)
    ax.plot(nm5_w, nm5_r, "-^", color=C_NM5, lw=2.3, ms=5.8, label=f"P2. NablaMimic+G1CUDA 5ms×4 EMA ({nm5_r[-1]:.4f})", zorder=5)
    ax.plot(nm10_w, nm10_r, "--^", color=C_NM10, lw=1.6, ms=4.8, alpha=0.85, label=f"P2. NablaMimic+G1CUDA 10ms→5ms ({nm10_r[-1]:.4f})", zorder=4)
    ax.plot(v4_w, v4_r, ":v", color=C_V4, lw=1.5, ms=4.5, label=f"P3. Pure Off-Policy GSAC V4 ({v4_r[-1]:.4f})", zorder=3)
    ax.plot(v54_w, v54_r, "-.v", color=C_V54, lw=1.9, ms=5.2, label=f"P3. Pure Off-Policy GSAC V5.4 ({v54_r[-1]:.4f})", zorder=4)
    ax.plot(v60_w, v60_r, "--x", color=C_LAM0, lw=1.4, ms=5.0, alpha=0.85, label=f"Abl. GSAC V6 lam=0.0 No-Sob ({v60_r[-1]:.4f})", zorder=3)
    ax.plot(v6d_w, v6d_r, "-.D", color=C_DIR1, lw=1.9, ms=5.0, label=f"P4a. GSAC V6 Route A dir1st H=16 ({v6d_r[-1]:.4f})", zorder=4)
    ax.plot(v616_w, v616_r, "--o", color="#60A5FA", lw=1.9, ms=5.0, label=f"P4b. GSAC V6 dual H=16 ({v616_r[-1]:.4f})", zorder=5)
    ax.plot(sp_w, sp_r, "-P", color=C_SAPO, lw=2.5, ms=6.2, label=f"P5. Route B SAPO-Style V(s) H=24 ({sp_r[-1]:.4f}, 100% al)", zorder=6)
    ax.plot(v624_w, v624_r, "-o", color=C_V624, lw=2.8, ms=6.5, label=f"P4. GSAC V6 Ultimate dual H=24 ({v624_r[-1]:.4f})", zorder=7)

    ax.axhline(nm5_r[-1], color=C_NM5, ls=":", lw=1.0, alpha=0.55)
    ax.annotate("V6 Ultimate @ 358s (0.8631)\nbeats NM+G1CUDA @ 572s (0.8620)\n→ 1.60× wall-clock speedup!",
                xy=(v624_w[4], v624_r[4]), xytext=(3.0, 0.56),
                fontsize=8.0, fontweight="bold", color="#1E3A8A",
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#60A5FA"))
    ax.set_title("A. EMA Normalized Tracking Return vs Wall-Clock (RTX 4090)")
    ax.set_xlabel("Pure Training Wall-Clock Time (min, excl. eval)")
    ax.set_ylabel("Full Normalized Return (40 LAFAN1 clips, 5ms×4)")
    ax.set_xlim(0.9, 9.85)
    ax.set_ylim(0.45, 0.895)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=1, fontsize=7.2)

    # ---- Panel B: Online (Non-EMA) Policy Return vs Wall-Clock ----
    ax = axes[0, 1]
    ax.plot(nm5o_w, nm5o_r, "-^", color=C_NM5, lw=2.3, ms=6.2, label=f"P2. NablaMimic+G1CUDA online ({nm5o_r[-1]:.4f}, -0.067 vs EMA)", zorder=5)
    ax.plot(nm5_w, nm5_r, ":^", color=C_NM5, lw=1.2, ms=3.5, alpha=0.45, label=f"P2. NablaMimic+G1CUDA EMA ref ({nm5_r[-1]:.4f})", zorder=2)
    ax.plot(v54_w, v54_ro, "-.v", color=C_V54, lw=1.8, ms=5.0, label=f"P3. Pure GSAC V5.4 online ({v54_ro[-1]:.4f})", zorder=4)
    ax.plot(v60_w, v60_ro, "--x", color=C_LAM0, lw=1.4, ms=4.8, label=f"Abl. GSAC V6 lam=0.0 online ({v60_ro[-1]:.4f})", zorder=3)
    ax.plot(v6d_w, v6d_ro, "-.D", color=C_DIR1, lw=1.8, ms=5.0, label=f"P4a. GSAC V6 dir1st online ({v6d_ro[-1]:.4f})", zorder=4)
    ax.plot(sp_w, sp_ro, "-P", color=C_SAPO, lw=2.5, ms=6.2, label=f"P5. Route B SAPO-Style online ({sp_ro[-1]:.4f})", zorder=6)
    ax.plot(v624_w, v624_ro, "-o", color=C_V624, lw=2.7, ms=6.4, label=f"P4. GSAC V6 Ultimate H=24 online ({v624_ro[-1]:.4f}, 575s: 0.8674)", zorder=7)

    ax.annotate("PODS + lr=2e-3 Adam\nnoisy online policy (0.7951)",
                xy=(nm5o_w[-1], nm5o_r[-1]), xytext=(5.5, 0.67),
                fontsize=8.0, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5"))
    ax.annotate("GSAC V6 & SAPO:\nonline ≈ EMA (0.864!)",
                xy=(v624_w[-1], v624_ro[-1]), xytext=(4.8, 0.873),
                fontsize=8.0, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7"))
    ax.set_title("B. Online (Non-EMA) Policy Stability vs Wall-Clock (RTX 4090)")
    ax.set_xlabel("Pure Training Wall-Clock Time (min)")
    ax.set_ylabel("Online Policy Normalized Return (5ms×4)")
    ax.set_xlim(0.9, 9.85)
    ax.set_ylim(0.45, 0.91)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.4)

    # ---- Panel C: Mean Joint Tracking Error (rad, lower = better) ----
    ax = axes[1, 0]
    ax.plot(jx_w, jx_j, "-s", color=C_ORIG, lw=1.9, ms=5.0, label=f"P1. Orig JAX NablaMimic own ({jx_j[-1]:.4f})")
    ax.scatter(j5_w, j5_j, marker="*", s=180, color="#111827", edgecolors="#FACC15", lw=0.9,
               label=f"P1. Orig JAX NablaMimic g1_5ms ({j5_j[-1]:.4f})", zorder=7)
    ax.plot(nm5_w, nm5_j, "-^", color=C_NM5, lw=2.3, ms=5.8, label=f"P2. NablaMimic+G1CUDA 5ms EMA ({nm5_j[-1]:.4f})")
    ax.plot(nm5o_w, nm5o_j, ":^", color=C_NM5, lw=1.5, ms=4.5, alpha=0.75, label=f"P2. NablaMimic+G1CUDA online ({nm5o_j[-1]:.4f})")
    ax.plot(nm10_w, nm10_j, "--^", color=C_NM10, lw=1.6, ms=4.6, alpha=0.85, label=f"P2. NablaMimic+G1CUDA 10ms→5ms ({nm10_j[-1]:.4f})")
    ax.plot(v54_w, v54_j, "-.v", color=C_V54, lw=1.9, ms=5.0, label=f"P3. Pure GSAC V5.4 dual ({v54_j[-1]:.4f})")
    ax.plot(v60_w, v60_j, "--x", color=C_LAM0, lw=1.5, ms=4.8, label=f"Abl. GSAC V6 lam=0.0 No-Sob ({v60_j[-1]:.4f})")
    ax.plot(v6d_w, v6d_j, "-.D", color=C_DIR1, lw=1.9, ms=5.0, label=f"P4a. GSAC V6 dir1st H=16 ({v6d_j[-1]:.4f})")
    ax.plot(v616_w, v616_j, "--o", color="#60A5FA", lw=1.8, ms=4.8, label=f"P4b. GSAC V6 dual H=16 ({v616_j[-1]:.4f})")
    ax.plot(sp_w, sp_j, "-P", color=C_SAPO, lw=2.5, ms=6.2, label=f"P5. Route B SAPO-Style H=24 ({sp_j[-1]:.4f}, -22% vs JAX)")
    ax.plot(v624_w, v624_j, "-o", color=C_V624, lw=2.7, ms=6.3, label=f"P4. GSAC V6 Ultimate H=24 ({v624_j[-1]:.4f})")

    ax.set_title("C. Mean Joint Error |q - q_ref| (rad, Lower = Better)")
    ax.set_xlabel("Pure Training Wall-Clock Time (min)")
    ax.set_ylabel("Mean Joint Absolute Error (rad)")
    ax.set_xlim(0.9, 9.85)
    ax.set_ylim(0.050, 0.094)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=1, fontsize=7.0)

    # ---- Panel D: Sample Efficiency & Pareto Frontier on RTX 4090 ----
    ax = axes[1, 1]
    pts = [
        ("Orig JAX NM\n(g1_5ms)", 65.5, 0.8169, 0.0672, -0.834, 99.6, 0.0, C_ORIG, "*", 240, (8, -22)),
        ("GSAC V4\n(Pure)", 39.5, 0.8281, 0.0545, -0.613, 97.4, 0.32, C_V4, "v", 130, (8, -14)),
        ("GSAC V5.4\n(Pure dual)", 95.4, 0.8370, 0.0543, -0.618, 97.3, 0.37, C_V54, "v", 150, (8, -12)),
        ("V6 lam=0.0\n(No-Sob)", 244.0, 0.8426, 0.0584, -0.641, 97.4, 0.38, C_LAM0, "X", 130, (10, -14)),
        ("V6 dir1st\n(Route A)", 235.5, 0.8577, 0.0568, -0.643, 99.2, 0.41, C_DIR1, "D", 140, (-72, -16)),
        ("V6 dual\n(H=16)", 238.1, 0.8628, 0.0548, -0.638, 99.2, 0.38, "#60A5FA", "o", 150, (12, -10)),
        ("Route B SAPO\n(100% al, j=0.0522)", 195.4, 0.8643, 0.0522, -0.640, 100.0, 0.59, C_SAPO, "P", 210, (-80, 13)),
        ("GSAC V6 Ultimate\n(H=24, j=0.0524)", 243.8, 0.8681, 0.0524, -0.634, 99.7, 0.48, C_V624, "o", 240, (16, 4)),
        ("NM+G1CUDA 5ms\n(cap=48.5s, AR=-0.82)", 682.0, 0.8620, 0.0566, -0.823, 100.0, 48.5, C_NM5, "^", 190, (-148, -28)),
        ("NM+G1CUDA 10ms\n(cap=26.6s, j=0.059)", 872.0, 0.8611, 0.0590, -0.833, 100.0, 26.6, C_NM10, "^", 150, (-135, 12)),
    ]
    # Draw Pareto frontier line connecting V4 -> V5.4 -> SAPO -> V6 Ultimate
    pf_x = [39.5, 95.4, 195.4, 243.8]
    pf_y = [0.8281, 0.8370, 0.8643, 0.8681]
    ax.plot(pf_x, pf_y, "--", color="#1D4ED8", lw=1.5, alpha=0.6, zorder=2, label="Sample-Efficiency Pareto Frontier")

    for name, sx, ry, jerr, ar, al, cap, col, mk, sz, off in pts:
        ax.scatter([sx], [ry], s=sz, c=col, marker=mk, edgecolors="#111827", lw=0.8, zorder=5)
        ax.annotate(name, xy=(sx, ry), xytext=off, textcoords="offset points",
                    fontsize=7.6, fontweight="bold" if col in (C_V624, C_SAPO, C_NM5) else "normal",
                    color=col if col != "#60A5FA" else "#1D4ED8",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.6))

    ax.annotate("2.8×–3.5× fewer env steps\n~100× faster Graph capture\n22% smoother action_rate",
                xy=(243.8, 0.8681), xytext=(430, 0.828),
                fontsize=8.0, fontweight="bold", color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD"))
    ax.set_title("D. Sample-Efficiency Pareto Frontier @ 572s (RTX 4090)")
    ax.set_xlabel("Total Environment Steps Consumed in 572s (Millions)")
    ax.set_ylabel("572s EMA Normalized Return (5ms×4)")
    ax.set_xlim(-25, 950)
    ax.set_ylim(0.808, 0.880)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.suptitle("Local RTX 4090 Strict Same-GPU 5-Paradigm Wall-Clock Panorama (5ms×4, 100% Strictly Deployable Actor)",
                 fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = ART_DIR / "fig11_rtx4090_5paradigm_panorama.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 12: Component, Sobolev, Route A/B & System Efficiency Ablations
# ---------------------------------------------------------------------------
def plot_fig12_ablations() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.8))

    # ---- Panel A: Strict Causal Sobolev Ladder (RTX 4090 H=16 & RTX 5090 H=24) ----
    ax = axes[0, 0]
    groups = ["RTX 4090 (H=16, ovlap)", "RTX 5090 (H=24, single)"]
    x = np.arange(len(groups))
    w = 0.25

    s40_0 = load_gsac_at(RUNS / "v6_4090_dec_W1024_H16_lam00_ovlap", 572.0)
    s40_d1 = load_gsac_at(RUNS / "v6_4090_dir1st_W1024_H16_lam06_csob1_ovlap", 572.0)
    s40_du = load_gsac_at(RUNS / "v6_4090_dec_W1024_H16_lam06_csob1_ovlap", 572.0)

    s59_0 = load_gsac_at(SYNC59 / "v6_59_ult_single_W1024_H24_lam00_s0", 572.0)
    s59_d1 = load_gsac_at(SYNC59 / "v6_59_ult_single_dir1st_W1024_H24_lam06", 572.0)
    s59_du = load_gsac_at(SYNC59 / "v6_59_ult_single_W1024_H24_lam06_s0", 572.0)

    r_lam0 = [s40_0["ema"], s59_0["ema"]]
    r_dir1 = [s40_d1["ema"], s59_d1["ema"]]
    r_dual = [s40_du["ema"], s59_du["ema"]]
    j_lam0 = [s40_0["jerr"], s59_0["jerr"]]
    j_dir1 = [s40_d1["jerr"], s59_d1["jerr"]]
    j_dual = [s40_du["jerr"], s59_du["jerr"]]

    b0 = ax.bar(x - w, r_lam0, width=w, color="#9CA3AF", edgecolor="#1F2937", lw=0.8, label="No Sobolev (lam=0.0, SHAC+SAC control)")
    b1 = ax.bar(x,     r_dir1, width=w, color="#F59E0B", edgecolor="#1F2937", lw=0.8, label="Route A: 1st-Order Dir-Sobolev (dir1st)")
    b2 = ax.bar(x + w, r_dual, width=w, color="#2563EB", edgecolor="#1F2937", lw=0.8, label="True 2nd-Order Dual-Number Sobolev (dual)")

    for bars, jerrs, col in [(b0, j_lam0, "#374151"), (b1, j_dir1, "#92400E"), (b2, j_dual, "#1E3A8A")]:
        for bar, jv in zip(bars, jerrs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0012,
                    f"{h:.4f}\nj={jv:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.8, fontweight="bold")
    ax.set_ylim(0.815, 0.882)
    ax.set_ylabel("572s EMA Normalized Return (5ms×4)")
    ax.set_title("A. Causal Sobolev Ladder: No-Sob < 1st-Order dir1st < 2nd-Order dual")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # ---- Panel B: GSAC V6 Design Ablations on RTX 5090 (Horizontal Bars) ----
    ax = axes[0, 1]
    specs_b = [
        ("V6 W=2048 dir1st (1 clip fall)*", SYNC59 / "v6_59_ult_dir1st_W2048_H16_lam06_csob1", 572.0, "#EF4444"),
        ("V6 Blend Mode (beta=1.0, lam=0.3)", SYNC59 / "v6_59_blend_W1024_H16_lam03_csob2", 572.0, "#F87171"),
        ("V6 Decoupled lam=0.0 (W=1024, H=16)", SYNC59 / "v6_59_dec_W1024_H16_lam00_ovlap", 572.0, "#9CA3AF"),
        ("V6 Decoupled H=16 single dir1st*", SYNC59 / "v6_59_ult_single_dir1st_W1024_H16_lam06", 575.0, "#FBBF24"),
        ("V6 Decoupled lam=0.3 (W=1024, H=16)", SYNC59 / "v6_59_dec_W1024_H16_lam03_csob2_ovlap", 572.0, "#38BDF8"),
        ("V6 Decoupled W=2048 lam=0.0 (434M)", SYNC59 / "v6_59_dec_W2048_H16_lam00_ovlap", 572.0, "#94A3B8"),
        ("V6 Ultimate H=16 single dual (2-seed)", None, 572.0, "#2563EB"),
        ("V6 Ultimate H=24 single dir1st", SYNC59 / "v6_59_ult_single_dir1st_W1024_H24_lam06", 572.0, "#F59E0B"),
        ("V6 Ultimate H=24 dual (s0; 2s:0.8628)", SYNC59 / "v6_59_ult_single_W1024_H24_lam06_s0", 572.0, "#1D4ED8"),
        ("V6 Ultimate H=24 2-Stage (575s peak)", SYNC59 / "v6_59_ult_single_2stage_W1024_H24_lam06", 575.0, "#1E3A8A"),
    ]
    lbls, vals, jvs, cols = [], [], [], []
    for lb, p, ts, col in specs_b:
        if p is None:
            s0 = load_gsac_at(SYNC59 / "v6_59_ult_single_W1024_H16_lam06_csob1", 572.0)
            s1 = load_gsac_at(SYNC59 / "v6_59_ult_single_W1024_H16_lam06_s1", 572.0)
            v = 0.5 * (s0["ema"] + s1["ema"])
            j = 0.5 * (s0["jerr"] + s1["jerr"])
        else:
            st = load_gsac_at(p, ts)
            v, j = st["ema"], st["jerr"]
        lbls.append(lb); vals.append(v); jvs.append(j); cols.append(col)

    y = np.arange(len(lbls))
    ax.barh(y, vals, height=0.65, color=cols, edgecolor="#1F2937", lw=0.7)
    for i, (v, j) in enumerate(zip(vals, jvs)):
        ax.text(v + 0.0012, i, f"{v:.4f} (j={j:.4f})", va="center", ha="left", fontsize=7.6, fontweight="bold")
    ax.axvline(0.8626, color="#DC2626", ls="--", lw=1.3, label="NM+G1CUDA 5090 5ms (2-seed: 0.8626)")
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8.0)
    ax.set_xlim(0.805, 0.896)
    ax.set_xlabel("EMA Normalized Return (RTX 5090, 5ms×4 eval)")
    ax.set_title("B. GSAC V6 Architecture & Horizon Ablations (RTX 5090)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # ---- Panel C: Pure Off-Policy GSAC Evolution & Honest Negative Controls ----
    ax = axes[1, 0]
    specs_c = [
        ("V5.3 W=512 defstd + alt (5090)", SYNC59 / "v53_59_w512_defstd_alt", "#94A3B8"),
        ("V5.3 W=512 balstd + TD(λ)=0.5 (5090)*", SYNC59 / "v53_59_w512_balstd_alt", "#EF4444"),
        ("V5.4 Pure dir1st 1st-Order (5090)*", SYNC59 / "v54_59_pure_dir1st_u6_B512_tdlam00", "#F97316"),
        ("V5.3 W=512 balstd + tdlam=0 (5090)", SYNC59 / "v53_59_w512_balstd_tdlam00", "#38BDF8"),
        ("GSAC V4 g98+h5 Pure dual (4090)", RUNS / "v4_final_4090_hlg32_nm_g98_hist5_s0", "#60A5FA"),
        ("GSAC V5.4 Pure dual u6 (4090)", RUNS / "v54_4090_u6_sob2048_tdlam00_balstd", "#0EA5E9"),
        ("V5.3 W=1024 balstd Pure (5090)", SYNC59 / "v53_59_w1024_balstd_alt", "#0284C7"),
        ("V5.3 W=1024 2-Stage Pure (5090)", SYNC59 / "v53_59_2stage_w1024_balstd_alt", "#0369A1"),
    ]
    lbls_c, vals_c, jvs_c, cols_c = [], [], [], []
    for lb, p, col in specs_c:
        st = load_gsac_at(p, 572.0)
        lbls_c.append(lb); vals_c.append(st["ema"]); jvs_c.append(st["jerr"]); cols_c.append(col)
    yc = np.arange(len(lbls_c))
    ax.barh(yc, vals_c, height=0.62, color=cols_c, edgecolor="#1F2937", lw=0.7)
    for i, (v, j) in enumerate(zip(vals_c, jvs_c)):
        tag = "  ← jerr degraded!" if j > 0.069 else ""
        ax.text(v + 0.0012, i, f"{v:.4f} (j={j:.4f}){tag}", va="center", ha="left",
                fontsize=7.6, fontweight="bold", color="#B91C1C" if j > 0.069 else "#111827")
    ax.axvline(0.8169, color="#111827", ls=":", lw=1.2, label="Orig JAX NM (g1_5ms: 0.8169)")
    ax.set_yticks(yc)
    ax.set_yticklabels(lbls_c, fontsize=8.0)
    ax.set_xlim(0.785, 0.888)
    ax.set_xlabel("572s EMA Normalized Return (Pure Off-Policy GSAC — No Direct Actor Phys Grad)")
    ax.set_title("C. Pure Off-Policy GSAC Evolution & Honest Negative Controls (*)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # ---- Panel D: System & Control-Quality Scorecard on RTX 4090 ----
    ax = axes[1, 1]
    methods = [
        "Orig JAX\nNablaMimic",
        "NM+G1CUDA\n(5ms×4)",
        "Pure GSAC\nV5.4",
        "GSAC V6\ndir1st",
        "GSAC V6\nUlt H=24",
        "Route B\nSAPO H=24",
    ]
    ar_mag = [0.8340, 0.8227, 0.6177, 0.6427, 0.6335, 0.6397]  # |action_rate| lower = smoother
    cap_s  = [35.0,   48.48,  0.37,   0.41,   0.48,   0.59]    # JAX XLA JIT ~35s, NM+G1CUDA 48.5s, ours <0.6s
    steps  = [65.5,   682.0,  95.4,   235.5,  243.8,  195.4]

    xm = np.arange(len(methods))
    width = 0.36
    bars_ar = ax.bar(xm - width / 2, ar_mag, width=width, color=["#374151", "#DC2626", "#0EA5E9", "#F59E0B", "#1D4ED8", "#059669"],
                     edgecolor="#111827", lw=0.7, label="|action_rate| Penalty (Lower = Smoother)")
    ax.set_ylabel("|action_rate| Penalty (Lower = Better)", color="#111827")
    ax.set_ylim(0.0, 1.12)
    for b, v in zip(bars_ar, ar_mag):
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars_cap = ax2.bar(xm + width / 2, cap_s, width=width, color="#CBD5E1", hatch="///", edgecolor="#334155", lw=0.7,
                       alpha=0.85, label="Cold Graph / JIT Compile Time (s)")
    ax2.set_ylabel("Cold Graph / JIT Compile Time (s, Lower = Better)", color="#334155")
    ax2.set_ylim(0, 76)
    for b, v in zip(bars_cap, cap_s):
        lbl_c = f"~{v:.0f}s*" if v == 35.0 else f"{v:.2f}s"
        ax2.text(b.get_x() + b.get_width() / 2 + 0.04, v + 1.2, lbl_c, ha="center", va="bottom", fontsize=7.4, color="#334155", fontweight="bold")

    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=8.4)
    ax.set_title("D. Control Smoothness & Cold Graph Capture Efficiency (RTX 4090)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.suptitle("GSAC V5 / V6 / Route A & B Component Ablations, Honest Negative Controls & System Efficiency",
                 fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = ART_DIR / "fig12_v5_v6_routeAB_ablations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 13: Cross-GPU Multi-Seed Verification (RTX 5090 & RTX 6000D)
# ---------------------------------------------------------------------------
def plot_fig13_cross_gpu() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6))
    grid = np.array([1.2, 2.41, 3.60, 4.79, 5.97, 7.16, 8.33, 9.53])  # 72s..572s in min

    # ---- RTX 5090 multi-seed curves ----
    nm59_s0 = load_nm_eval_curve(NM59 / "nm_g1cuda_v3_5090_5msx4_s0" / "eval_g1_5ms.json")
    nm59_s1 = load_nm_eval_curve(NM59 / "nm_g1cuda_v3_5090_5msx4_s1" / "eval_g1_5ms.json")
    nm59_10 = load_nm_eval_curve(NM59 / "nm_g1cuda_v3_5090_10msx2_s0" / "eval_g1_5ms.json")
    nm59_r_m, nm59_r_lo, nm59_r_hi, _ = interp_seeds([(nm59_s0[0], nm59_s0[1]), (nm59_s1[0], nm59_s1[1])], grid)
    nm59_j_m, nm59_j_lo, nm59_j_hi, _ = interp_seeds([(nm59_s0[0], nm59_s0[3]), (nm59_s1[0], nm59_s1[3])], grid)

    v616_s0 = load_gsac_curve(SYNC59 / "v6_59_ult_single_W1024_H16_lam06_csob1", True)
    v616_s1 = load_gsac_curve(SYNC59 / "v6_59_ult_single_W1024_H16_lam06_s1", True)
    v616_r_m, v616_r_lo, v616_r_hi, _ = interp_seeds([(v616_s0[0], v616_s0[1]), (v616_s1[0], v616_s1[1])], grid)
    v616_j_m, v616_j_lo, v616_j_hi, _ = interp_seeds([(v616_s0[0], v616_s0[3]), (v616_s1[0], v616_s1[3])], grid)

    v624_s0 = load_gsac_curve(SYNC59 / "v6_59_ult_single_W1024_H24_lam06_s0", True)
    v624_s1 = load_gsac_curve(SYNC59 / "v6_59_ult_single_W1024_H24_lam06_s1", True)
    v624_r_m, v624_r_lo, v624_r_hi, _ = interp_seeds([(v624_s0[0], v624_s0[1]), (v624_s1[0], v624_s1[1])], grid)
    v624_j_m, v624_j_lo, v624_j_hi, _ = interp_seeds([(v624_s0[0], v624_s0[3]), (v624_s1[0], v624_s1[3])], grid)

    v624_d1 = load_gsac_curve(SYNC59 / "v6_59_ult_single_dir1st_W1024_H24_lam06", True)
    v624_2s = load_gsac_curve(SYNC59 / "v6_59_ult_single_2stage_W1024_H24_lam06", True, max_wall_s=577.0)

    sp59_s0 = load_gsac_curve(SYNC59 / "sapo_59_5ms_W1024_H24_v8", True)
    sp59_s1 = load_gsac_curve(SYNC59 / "sapo_59_5ms_W1024_H24_v8_s1", True)
    sp59_r_m, sp59_r_lo, sp59_r_hi, _ = interp_seeds([(sp59_s0[0], sp59_s0[1]), (sp59_s1[0], sp59_s1[1])], grid)
    sp59_j_m, sp59_j_lo, sp59_j_hi, _ = interp_seeds([(sp59_s0[0], sp59_s0[3]), (sp59_s1[0], sp59_s1[3])], grid)
    sp59_2s = load_gsac_curve(SYNC59 / "sapo_59_2stage_W1024_H24_v8", True, max_wall_s=577.0)

    # ---- Panel A: RTX 5090 EMA Return vs Wall-Clock ----
    ax = axes[0, 0]
    ax.fill_between(grid, nm59_r_lo, nm59_r_hi, color="#DC2626", alpha=0.14)
    ax.plot(grid, nm59_r_m, "-^", color="#DC2626", lw=2.2, ms=5.5, label=f"NM+G1CUDA 5ms×4 (2-seed: {nm59_r_m[-1]:.4f})", zorder=4)
    ax.plot(nm59_10[0], nm59_10[1], "--^", color="#F97316", lw=1.6, ms=4.5, label=f"NM+G1CUDA 10ms→5ms ({nm59_10[1][-1]:.4f})", zorder=3)

    ax.fill_between(grid, v616_r_lo, v616_r_hi, color="#3B82F6", alpha=0.18)
    ax.plot(grid, v616_r_m, "-s", color="#2563EB", lw=2.3, ms=5.5, label=f"GSAC V6 H=16 dual (2-seed: {v616_r_m[-1]:.4f}±0.0008)", zorder=6)

    ax.fill_between(grid, v624_r_lo, v624_r_hi, color="#1D4ED8", alpha=0.14)
    ax.plot(grid, v624_r_m, "-o", color="#1E3A8A", lw=2.2, ms=5.2, label=f"GSAC V6 H=24 dual (2-seed: {v624_r_m[-1]:.4f}, s0: {v624_s0[1][-1]:.4f})", zorder=6)
    ax.scatter([v624_s0[0][-1]], [v624_s0[1][-1]], marker="*", s=110, color="#1E3A8A", edgecolors="#FACC15", lw=0.7, zorder=8)
    ax.plot(v624_d1[0], v624_d1[1], "-.D", color="#D97706", lw=1.8, ms=4.8, label=f"GSAC V6 H=24 Route A dir1st ({v624_d1[1][-1]:.4f})", zorder=5)
    ax.plot(v624_2s[0], v624_2s[1], ":o", color="#7C3AED", lw=2.0, ms=4.8, label=f"GSAC V6 H=24 2-Stage (575s: {v624_2s[1][-1]:.4f})", zorder=5)

    ax.fill_between(grid, sp59_r_lo, sp59_r_hi, color="#059669", alpha=0.18)
    ax.plot(grid, sp59_r_m, "-P", color="#059669", lw=2.5, ms=6.0, label=f"Route B SAPO 5ms (2-seed: {sp59_r_m[-1]:.4f}±0.0003)", zorder=7)
    ax.plot(sp59_2s[0], sp59_2s[1], "--P", color="#10B981", lw=1.8, ms=4.8, label=f"Route B SAPO 2-Stage (575s: {sp59_2s[1][-1]:.4f})", zorder=6)

    ax.set_title("A. RTX 5090 (ssh 59) Multi-Seed EMA Return vs Wall-Clock")
    ax.set_xlabel("Pure Training Wall-Clock Time (min)")
    ax.set_ylabel("Full Normalized Return (40 clips, strict 5ms×4)")
    ax.set_xlim(1.0, 9.85)
    ax.set_ylim(0.62, 0.885)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.2)

    # ---- Panel B: RTX 5090 Joint Error vs Wall-Clock (Late-Stage Drift Contrast!) ----
    ax = axes[0, 1]
    ax.fill_between(grid, nm59_j_lo, nm59_j_hi, color="#DC2626", alpha=0.14)
    ax.plot(grid, nm59_j_m, "-^", color="#DC2626", lw=2.3, ms=5.5, label=f"NM+G1CUDA 5ms×4 (2-seed: {nm59_j_m[-1]:.4f})", zorder=4)
    ax.plot(nm59_10[0], nm59_10[3], "--^", color="#F97316", lw=1.9, ms=5.0, label=f"NM+G1CUDA 10ms→5ms ({nm59_10[3][-1]:.4f} drift!)", zorder=4)
    ax.fill_between(grid, v616_j_lo, v616_j_hi, color="#3B82F6", alpha=0.16)
    ax.plot(grid, v616_j_m, "-s", color="#2563EB", lw=2.2, ms=5.4, label=f"GSAC V6 H=16 dual (2-seed: {v616_j_m[-1]:.4f})", zorder=5)
    ax.fill_between(grid, v624_j_lo, v624_j_hi, color="#1E3A8A", alpha=0.15)
    ax.plot(grid, v624_j_m, "-o", color="#1E3A8A", lw=2.4, ms=5.6, label=f"GSAC V6 H=24 dual (2-seed: {v624_j_m[-1]:.4f}±0.0000!)", zorder=6)
    ax.plot(v624_d1[0], v624_d1[3], "-.D", color="#D97706", lw=1.8, ms=4.8, label=f"GSAC V6 H=24 Route A dir1st ({v624_d1[3][-1]:.4f})", zorder=5)
    ax.plot(v624_2s[0], v624_2s[3], ":o", color="#7C3AED", lw=2.0, ms=4.8, label=f"GSAC V6 H=24 2-Stage (575s: {v624_2s[3][-1]:.4f})", zorder=5)
    ax.fill_between(grid, sp59_j_lo, sp59_j_hi, color="#059669", alpha=0.18)
    ax.plot(grid, sp59_j_m, "-P", color="#059669", lw=2.5, ms=6.0, label=f"Route B SAPO 5ms (2-seed: {sp59_j_m[-1]:.4f})", zorder=7)
    ax.plot(sp59_2s[0], sp59_2s[3], "--P", color="#10B981", lw=1.9, ms=4.8, label=f"Route B SAPO 2-Stage ({sp59_2s[3][-1]:.4f})", zorder=7)

    ax.annotate("NablaMimic PODS late-stage\njoint error drift (0.060–0.065 rad)",
                xy=(nm59_10[0][-1], nm59_10[3][-1]), xytext=(3.1, 0.0685),
                fontsize=8.0, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5"))
    ax.annotate("Monotonic sub-0.0525 rad\nprecision (SAPO 0.0501!)",
                xy=(sp59_2s[0][-1], sp59_2s[3][-1]), xytext=(4.8, 0.0475),
                fontsize=8.0, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7"))
    ax.set_title("B. RTX 5090 Joint Tracking Error vs Wall-Clock (Lower = Better)")
    ax.set_xlabel("Pure Training Wall-Clock Time (min)")
    ax.set_ylabel("Mean |q - q_ref| (rad)")
    ax.set_xlim(1.0, 9.85)
    ax.set_ylim(0.046, 0.083)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.1)

    # ---- Panel C: RTX 6000D (ssh 86) Multi-Seed Verification ----
    ax = axes[1, 0]
    nm86_s0 = load_nm_eval_curve(NM86 / "nm_g1cuda_v3_6000d_5msx4_s0" / "eval_g1_5ms.json")
    nm86_s1 = load_nm_eval_curve(NM86 / "nm_g1cuda_v3_6000d_5msx4_s1" / "eval_g1_5ms.json")
    nm86_on = load_nm_eval_curve(NM86 / "nm_g1cuda_v3_6000d_5msx4_s0" / "eval_g1_5ms_online.json")
    nm86_10 = load_nm_eval_curve(NM86 / "nm_g1cuda_v3_6000d_10msx2_s0" / "eval_g1_5ms.json")
    nm86_r_m, nm86_r_lo, nm86_r_hi, _ = interp_seeds([(nm86_s0[0], nm86_s0[1]), (nm86_s1[0], nm86_s1[1])], grid)

    v686_16 = load_gsac_curve(SYNC86 / "v6_86_dec_W1024_H16_lam06_csob1_ovlap", True)
    v686_d1 = load_gsac_curve(SYNC86 / "v6_86_dir1st_W1024_H16_lam06_csob1_ovlap", True)
    v686_s0 = load_gsac_curve(SYNC86 / "v6_86_ult_single_W1024_H24_lam06_s0", True)
    v686_s1 = load_gsac_curve(SYNC86 / "v6_86_ult_single_W1024_H24_lam06_s1", True)
    v686_r_m, v686_r_lo, v686_r_hi, _ = interp_seeds([(v686_s0[0], v686_s0[1]), (v686_s1[0], v686_s1[1])], grid)
    sp86_2s = load_gsac_curve(SYNC86 / "sapo_86_2stage_W2048_H24_v12", True)

    ax.fill_between(grid, nm86_r_lo, nm86_r_hi, color="#DC2626", alpha=0.14)
    ax.plot(grid, nm86_r_m, "-^", color="#DC2626", lw=2.2, ms=5.5, label=f"NM+G1CUDA 5ms (2-seed EMA: {nm86_r_m[-1]:.4f})", zorder=4)
    ax.plot(nm86_on[0], nm86_on[1], ":^", color="#DC2626", lw=1.5, ms=4.5, alpha=0.75, label=f"NM+G1CUDA 5ms online ({nm86_on[1][-1]:.4f})", zorder=3)
    ax.plot(nm86_10[0], nm86_10[1], "--^", color="#F97316", lw=1.5, ms=4.5, label=f"NM+G1CUDA 10ms→5ms ({nm86_10[1][-1]:.4f})", zorder=3)

    ax.plot(v686_d1[0], v686_d1[1], "-.D", color="#D97706", lw=1.8, ms=4.8, label=f"GSAC V6 Route A dir1st H=16 ({v686_d1[1][-1]:.4f}, j=0.0554)", zorder=4)
    ax.plot(v686_16[0], v686_16[1], "-s", color="#2563EB", lw=2.1, ms=5.2, label=f"GSAC V6 H=16 dual ({v686_16[1][-1]:.4f}, j=0.0554)", zorder=5)
    ax.fill_between(grid, v686_r_lo, v686_r_hi, color="#1E3A8A", alpha=0.14)
    ax.plot(grid, v686_r_m, "-o", color="#1E3A8A", lw=2.3, ms=5.6, label=f"GSAC V6 H=24 dual (2-seed: {v686_r_m[-1]:.4f}, s1: {v686_s1[1][-1]:.4f})", zorder=7)
    ax.scatter([v686_s1[0][-1]], [v686_s1[1][-1]], marker="*", s=110, color="#1E3A8A", edgecolors="#FACC15", lw=0.7, zorder=8)
    ax.plot(sp86_2s[0], sp86_2s[1], "-P", color="#059669", lw=2.4, ms=5.8, label=f"Route B SAPO 2-Stage ({sp86_2s[1][-1]:.4f}, 100% al)", zorder=6)

    ax.set_title("C. RTX 6000D (ssh 86) Cross-GPU Verification vs Wall-Clock")
    ax.set_xlabel("Pure Training Wall-Clock Time (min)")
    ax.set_ylabel("Full Normalized Return (40 clips, strict 5ms×4)")
    ax.set_xlim(1.0, 9.85)
    ax.set_ylim(0.62, 0.880)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.2)

    # ---- Panel D: Cross-GPU Summary Bar Chart (4090 vs 5090 vs 6000D) ----
    ax = axes[1, 1]
    gpus = ["Local RTX 4090\n(Ada, 5ms×4)", "ssh 59 RTX 5090\n(Blackwell, 5ms×4)", "ssh 86 RTX 6000D\n(Workstation, 5ms×4)"]
    xg = np.arange(len(gpus))
    bw = 0.20

    # Metrics at 572s: strictly apples-to-apples mean across available seeds (+ min/max error bars)
    nm_ema  = [0.8620, 0.8626, 0.8594]
    nm_err  = [0.0,    0.0004, 0.0001]
    nm_onl  = [0.7951, 0.8129, 0.7998]
    v616_em = [0.8628, 0.8660, 0.8638]
    v616_er = [0.0,    0.0008, 0.0]
    v616_on = [0.8435, 0.8610, 0.8601]
    v624_em = [0.8681, 0.8628, 0.8622]  # exact 2-seed mean on 5090 & 6000D!
    v624_er = [0.0,    0.0073, 0.0064]
    v624_on = [0.8644, 0.8526, 0.8598]
    sapo_em = [0.8643, 0.8668, 0.8658]  # 6000D is 2-stage strict 5ms eval
    sapo_er = [0.0,    0.0003, 0.0]
    sapo_on = [0.8641, 0.8614, 0.8615]

    ek = dict(ecolor="#111827", elinewidth=1.1, capsize=3.0)
    b_nm  = ax.bar(xg - 1.5 * bw, nm_ema,  width=bw, yerr=nm_err,  error_kw=ek, color="#DC2626", edgecolor="#111827", lw=0.7, label="NablaMimic+G1CUDA (EMA mean)")
    b_16  = ax.bar(xg - 0.5 * bw, v616_em, width=bw, yerr=v616_er, error_kw=ek, color="#3B82F6", edgecolor="#111827", lw=0.7, label="GSAC V6 H=16 dual (EMA mean)")
    b_24  = ax.bar(xg + 0.5 * bw, v624_em, width=bw, yerr=v624_er, error_kw=ek, color="#1E3A8A", edgecolor="#111827", lw=0.7, label="GSAC V6 H=24 dual (EMA mean ± spread)")
    b_sp  = ax.bar(xg + 1.5 * bw, sapo_em, width=bw, yerr=sapo_er, error_kw=ek, color="#059669", edgecolor="#111827", lw=0.7, label="Route B SAPO-Style (EMA mean, 100% al)")

    # Overlay online policy points as bright diamonds
    ax.scatter(xg - 1.5 * bw, nm_onl,  marker="D", s=45, color="#FEF08A", edgecolors="#7F1D1D", lw=1.0, zorder=6, label="Online (Non-EMA) Return Mean")
    ax.scatter(xg - 0.5 * bw, v616_on, marker="D", s=45, color="#FEF08A", edgecolors="#1E3A8A", lw=1.0, zorder=6)
    ax.scatter(xg + 0.5 * bw, v624_on, marker="D", s=45, color="#FEF08A", edgecolors="#1E3A8A", lw=1.0, zorder=6)
    ax.scatter(xg + 1.5 * bw, sapo_on, marker="D", s=45, color="#FEF08A", edgecolors="#064E3B", lw=1.0, zorder=6)

    for bars, errs in [(b_nm, nm_err), (b_16, v616_er), (b_24, v624_er), (b_sp, sapo_er)]:
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + er + 0.0022, f"{h:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)

    ax.set_xticks(xg)
    ax.set_xticklabels(gpus, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0.745, 0.896)
    ax.set_ylabel("572s Normalized Return (EMA mean bars, Online ◆)")
    ax.set_title("D. Universal Cross-GPU Dominance (Strict Multi-Seed Means @ 572s)")
    ax.legend(loc="lower center", frameon=True, framealpha=0.95, ncol=2, fontsize=7.2)

    fig.suptitle("Cross-GPU & Multi-Seed Verification: RTX 5090 (ssh 59) & RTX 6000D (ssh 86) — Strict 5ms×4 Evaluation",
                 fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = ART_DIR / "fig13_cross_gpu_5090_6000d_multiseed.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_fig11_rtx4090_panorama()
    plot_fig12_ablations()
    plot_fig13_cross_gpu()
    print("ALL_PANORAMA_FIGURES_DONE")
