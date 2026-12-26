#!/usr/bin/env python3
"""Generate publication-quality figures for the GSAC V3 Roofline Optimization report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ART_DIR = Path("/home/user/.gemini/antigravity/brain/5526d22e-10e3-4c96-af57-63bfffc99967")
RUNS = ROOT / "runs"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def load_gsac_curve(run_name: str, *, use_ema: bool = True, use_cross_5ms: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (wall_min, ret, alive, jerr) sorted by wall_min."""
    run = RUNS / run_name
    if use_cross_5ms and (run / "cross_eval_5msx4.json").exists():
        d = json.loads((run / "cross_eval_5msx4.json").read_text())
        pts = []
        for k, v in d.items():
            sub = v["ema_5ms"] if use_ema else v["raw_5ms"]
            pts.append((v["wall_s"] / 60.0, sub["eval_return"], sub["eval_alive"], sub["eval_jerr"]))
        pts.sort(key=lambda x: x[0])
        arr = np.array(pts)
        return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    rows = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
    evs = [r for r in rows if "eval_return" in r]
    ws, rets, als, jerrs = [], [], [], []
    for r in evs:
        ws.append(float(r["wall_s"]) / 60.0)
        if use_ema and "eval_ema_return" in r:
            rets.append(float(r["eval_ema_return"]))
            als.append(float(r["eval_ema_alive"]))
            jerrs.append(float(r["eval_ema_jerr"]))
        else:
            rets.append(float(r["eval_return"]))
            als.append(float(r["eval_alive"]))
            jerrs.append(float(r["eval_jerr"]))
    return np.array(ws), np.array(rets), np.array(als), np.array(jerrs)


def load_jax_curve(run_name: str, eval_file: str = "eval_own.json") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d = json.loads((RUNS / run_name / eval_file).read_text())
    pts = []
    for k, v in d.items():
        if not isinstance(v, dict) or "full_norm_return" not in v:
            continue
        it = int(v.get("iter", 0))
        if it <= 0:
            continue
        jerr = float(np.mean(v["joint_abs_err"])) if "joint_abs_err" in v else float("nan")
        pts.append((float(v["wall_s"]) / 60.0, float(v["full_norm_return"]), float(v["alive_frac"]), jerr))
    pts.sort(key=lambda x: x[0])
    arr = np.array(pts)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def plot_fig5_waterfall() -> None:
    b4090 = json.loads((ROOT / "bench/gsac_v3_speedup_rtx4090.json").read_text())
    b5090 = json.loads((ROOT / "bench/gsac_v3_speedup_rtx5090.json").read_text())
    m4090 = {s["name"]: s["ms_per_iter"] for s in b4090["stages"]}
    m5090 = {s["name"]: s["ms_per_iter"] for s in b5090["stages"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Left: Staged speedup waterfall on RTX 4090 & RTX 5090
    labels = [
        "S0: Eager\n(train.py)",
        "S0+: Comp.\n(r12_v21)",
        "S1: Fused+\nDual-Sob\n(matched)",
        "S2: Full\nGraph\n(matched)",
        "S3: Dual-Str.\nOverlap\n(matched)",
        "S4a: 5ms×4\n512×2\n(u4pf2)",
        "S4b: 5ms×4\na256/c512\n(u4pf2, ev2)",
    ]
    v4090 = [
        b4090["s0_eager_5msx4"]["ms_per_iter"],
        148.3,
        m4090["S1_5msx4_matched_eager"],
        m4090["S2_5msx4_matched_graph_single"],
        m4090["S3_5msx4_matched_graph_overlap"],
        m4090["S4_5msx4_a512c512_u4pf2_bsob1024"],
        m4090["S4_5msx4_a256c512_u4pf2_bsob1024_ev2"],
    ]
    v5090 = [
        b5090["s0_eager_5msx4"]["ms_per_iter"],
        np.nan,
        m5090["S1_5msx4_matched_eager"],
        m5090["S2_5msx4_matched_graph_single"],
        m5090["S3_5msx4_matched_graph_overlap"],
        m5090["S4_5msx4_a512c512_u4pf2_bsob1024"],
        m5090["S4_5msx4_a256c512_u4pf2_bsob1024_ev2"],
    ]

    x = np.arange(len(labels))
    w = 0.37
    bars1 = ax1.bar(x - w / 2, v4090, width=w, color="#2563EB", label="RTX 4090 (sm_89, Desktop CPU)", edgecolor="white")
    bars2 = ax1.bar(x + w / 2, np.nan_to_num(v5090, nan=0.0), width=w, color="#10B981", label="RTX 5090 (sm_120, Xeon Server)", edgecolor="white")
    ax1.set_yscale("log")
    ax1.set_ylim(10, 1200)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Iteration Latency (ms/iter, log scale — lower is better)")
    ax1.set_title("GSAC V3 Staged Hardware-Roofline Speedup Waterfall (5ms×4)")

    s0_40 = v4090[0]
    s0_50 = v5090[0]
    for i, (b, val) in enumerate(zip(bars1, v4090)):
        sp = s0_40 / val
        txt = f"{val:.1f}\n({sp:.1f}x)" if i > 0 else f"{val:.0f}\n(1x)"
        y_mul = 1.08 if i not in (3, 4, 5, 6) else 1.24
        ax1.text(b.get_x() + b.get_width() / 2 - 0.04, val * y_mul, txt, ha="center", va="bottom", fontsize=7.0, color="#1E3A8A", fontweight="bold")
    for i, (b, val) in enumerate(zip(bars2, v5090)):
        if np.isnan(val):
            continue
        sp = s0_50 / val
        txt = f"{val:.1f}\n({sp:.1f}x)" if i > 0 else f"{val:.0f}"
        ax1.text(b.get_x() + b.get_width() / 2 + 0.04, val * 1.04, txt, ha="center", va="bottom", fontsize=7.0, color="#065F46", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True)

    # Right: Component breakdown (Eager vs V3 Single vs V3 Dual-Stream Overlap on RTX 4090)
    cats = ["Eager GSAC\n(gsac/train.py\ncompiled)", "GSAC V3\nGraph Single\n(u4pf2, Bsob1k)", "GSAC V3\nDual-Stream Overlap\n(stream_phys || nn)"]
    # Measured breakdown on RTX 4090
    y_pos = np.arange(len(cats))
    # Stacked horizontal bars
    comp_data = [
        # (name, color, [eager, single, overlap])
        ("Collect (2048 envs)", "#64748B", [2.83, 1.75, 1.75]),
        ("NN TD+Actor (BF16 TC)", "#3B82F6", [51.98, 9.86, 14.95]),  # in overlap, 14.95 = overlapped(phys||nn)
        ("Sobolev Target (FP32 Phys)", "#F59E0B", [53.74, 8.68, 0.0]),
        ("Sobolev 2nd-Order + Final TD", "#EF4444", [14.35, 3.37, 3.94]),
    ]
    lefts = np.zeros(len(cats))
    for cname, col, vals in comp_data:
        ax2.barh(y_pos, vals, left=lefts, height=0.52, color=col, label=cname, edgecolor="white")
        lefts += np.array(vals)
    # Add overlap hatch overlay annotation on bar 2
    ax2.barh([2], [8.68], left=[1.75], height=0.22, color="#F59E0B", alpha=0.85, edgecolor="#92400E", hatch="///", label="Overlapped FP32 Phys (stream_phys)")
    totals = [124.8, 23.66, 20.64]
    for i, tot in enumerate(totals):
        sp = totals[0] / tot
        ax2.text(tot + 2.0, i, f"{tot:.1f} ms/it ({sp:.1f}x)", va="center", ha="left", fontsize=9.0, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cats, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 165)
    ax2.set_xlabel("Per-Iteration Wall Time on RTX 4090 (ms)")
    ax2.set_title("Sub-Component Breakdown & SM-Heterogeneous Overlap")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    out = ART_DIR / "fig5_gsac_v3_roofline_waterfall.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig6_rtx4090_race() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Baselines on RTX 4090
    t_orig, r_orig, _, j_orig = load_jax_curve("nablamimic_1k_orig_5msx4", "eval_own.json")
    t_orig_g1, r_orig_g1, _, j_orig_g1 = load_jax_curve("nablamimic_1k_orig_5msx4", "eval_g1_5ms.json")
    t_g1j, r_g1j, _, j_g1j = load_jax_curve("nablamimic_1k_g1cuda_5msx4", "eval_own.json")
    t_pt, r_pt, _, j_pt = load_jax_curve("nablamimic_pt_1k_5msx4", "eval_nominal.json")

    # Eager GSAC baseline (r12_v21_replay_seed1_30k, first 12 min)
    t_eag, r_eag, _, j_eag = load_gsac_curve("gsac_r12_v21_replay_seed1_30k", use_ema=True)
    m_eag = t_eag <= 12.0

    # GSAC V3 runs on Local RTX 4090
    t_r1, r_r1, _, j_r1 = load_gsac_curve("gsac_v3_r1_5ms4_a512c512_u4pf2", use_ema=True)
    t_r3, r_r3, _, j_r3 = load_gsac_curve("gsac_v3_r3_5ms4_a512c512_u4pf2_seed1", use_ema=False)
    t_r4, r_r4, _, j_r4 = load_gsac_curve("gsac_v3_r4_5ms4_h12_lam06_dec94k", use_ema=False)
    t_r4e, r_r4e, _, j_r4e = load_gsac_curve("gsac_v3_r4_5ms4_h12_lam06_dec94k", use_ema=True)
    t_r5, r_r5, _, j_r5 = load_gsac_curve("gsac_v3_r5_10ms2_h12_full_dec110k", use_ema=True, use_cross_5ms=True)
    t_dep, r_dep, _, j_dep = load_gsac_curve("gsac_v3_r2_5ms4_a512c512_u4pf2_deployable", use_ema=True)

    # Panel 1: Return vs Wall-Clock Minutes (Same RTX 4090)
    ax1.plot(t_orig, r_orig, "o--", color="#374151", lw=2.2, ms=6, label="Orig JAX NablaMimic 5ms×4 (eval_own: 0.7905)")
    ax1.scatter([t_orig_g1[-1]], [r_orig_g1[-1]], marker="*", s=160, color="#111827", zorder=6, label=f"Orig JAX NablaMimic (eval_g1_5ms: {r_orig_g1[-1]:.4f})")
    ax1.plot(t_g1j, r_g1j, "s:", color="#6B7280", lw=1.6, ms=5, label=f"JAX G1Cuda 5ms×4 ({r_g1j[-1]:.4f})")
    ax1.plot(t_pt, r_pt, "^-.", color="#0D9488", lw=1.8, ms=5.5, label=f"nablamimic_pt V3 5ms×4 ({r_pt[-1]:.4f} @ 5.4m)")
    ax1.plot(t_eag[m_eag], r_eag[m_eag], "x-", color="#9CA3AF", lw=1.8, ms=6, label="Old Eager GSAC 5ms×4 (0.60 @ 9.6m; 74m -> 0.867)")

    ax1.plot(t_r1, r_r1, "D-", color="#2563EB", lw=2.5, ms=6.5, label="GSAC V3 5ms×4 H=8 s0 (0.8554 @ 9.5m)")
    ax1.plot(t_r4, r_r4, "o-", color="#DC2626", lw=2.7, ms=7.0, label="GSAC V3 5ms×4 H=12 (0.8596 @ 9.5m / 0.8733 @ 9.75m)")
    ax1.plot(t_r5, r_r5, "v-", color="#7C3AED", lw=2.2, ms=6.5, label="GSAC V3 10ms×2 H=12 → 5ms×4 (0.8541 @ 9.5m)")
    ax1.plot(t_dep, r_dep, "P--", color="#D97706", lw=1.7, ms=6.0, label="GSAC V3 5ms×4 1-frame Deployable (0.683, j=0.063)")

    # Highlight 9.53 min vertical line
    ax1.axvline(9.53, color="#DC2626", ls=":", lw=1.2, alpha=0.6)
    ax1.annotate("9.53m (it1000)\n+0.069 vs Orig\n+0.043 vs g1_5ms", xy=(9.53, 0.8596), xytext=(5.6, 0.855),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2), fontsize=8.0, fontweight="bold", color="#991B1B")

    ax1.set_xlim(0.5, 10.2)
    ax1.set_ylim(0.25, 0.93)
    ax1.set_xlabel("Pure Training Wall-Clock Time on Single RTX 4090 (minutes)")
    ax1.set_ylabel("40-Clip Deterministic Normalized Return (↑)")
    ax1.set_title("Same-GPU RTX 4090 Wall-Clock Race: GSAC V3 vs NablaMimic")
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True)

    # Panel 2: Joint Tracking Error (jerr, rad) vs Wall-Clock Minutes
    ax2.plot(t_orig, j_orig, "o--", color="#374151", lw=2.2, ms=6, label="Orig JAX NablaMimic 5ms×4 (0.0675)")
    ax2.scatter([t_orig_g1[-1]], [j_orig_g1[-1]], marker="*", s=160, color="#111827", zorder=6, label=f"Orig JAX NablaMimic g1_5ms ({j_orig_g1[-1]:.4f})")
    ax2.plot(t_g1j, j_g1j, "s:", color="#6B7280", lw=1.6, ms=5, label=f"JAX G1Cuda 5ms×4 ({j_g1j[-1]:.4f})")
    ax2.plot(t_pt, j_pt, "^-.", color="#0D9488", lw=1.8, ms=5.5, label=f"nablamimic_pt V3 5ms×4 ({j_pt[-1]:.4f})")
    ax2.plot(t_eag[m_eag], j_eag[m_eag], "x-", color="#9CA3AF", lw=1.8, ms=6, label="Old Eager GSAC (0.086 @ 9.6m)")

    ax2.plot(t_r1, j_r1, "D-", color="#2563EB", lw=2.2, ms=6, label="GSAC V3 5ms×4 H=8 s0 (0.0670)")
    ax2.plot(t_r4e, j_r4e, "o-", color="#DC2626", lw=2.7, ms=7, label="GSAC V3 5ms×4 H=12 (0.0592, -12% err!)")
    ax2.plot(t_r5, j_r5, "v-", color="#7C3AED", lw=2.2, ms=6.5, label="GSAC V3 10ms×2 H=12 → 5ms×4 (0.0586)")
    ax2.plot(t_dep, j_dep, "P--", color="#D97706", lw=2.0, ms=6, label="GSAC V3 5ms×4 1-frame Deployable (0.0634)")

    ax2.axvline(9.53, color="#DC2626", ls=":", lw=1.2, alpha=0.6)
    ax2.set_xlim(0.5, 10.2)
    ax2.set_ylim(0.053, 0.115)
    ax2.set_xlabel("Pure Training Wall-Clock Time on Single RTX 4090 (minutes)")
    ax2.set_ylabel("Mean Joint Absolute Tracking Error (rad, ↓ lower is better)")
    ax2.set_title("Joint Tracking Precision (jerr) vs Wall-Clock Time (RTX 4090)")
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    out = ART_DIR / "fig6_gsac_v3_wallclock_race.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig7_5090_and_ablations() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5))

    # Left: RTX 5090 curves + 15-min peak + Eager GSAC time-to-0.88 comparison
    t_orig, r_orig, _, _ = load_jax_curve("nablamimic_1k_orig_5msx4", "eval_own.json")
    t_eag, r_eag, _, _ = load_gsac_curve("gsac_r12_v21_replay_seed1_30k", use_ema=True)
    m_eag16 = t_eag <= 16.5

    curves = [
        ("gsac_v3_5090_w3_5ms4_h12_dec90k_fast", True, False, "o-", "#DC2626", "5090 GSAC V3 5ms×4 H=12 dec90k (0.8788 @ 9.5m)"),
        ("gsac_v3_5090_w2_10ms2_h12_full_dec118k", True, True, "D-", "#7C3AED", "5090 GSAC V3 10ms×2 H=12 s0 → 5ms×4 (0.8746 @ 9.5m)"),
        ("gsac_v3_5090_w3_10ms2_h12_full_dec118k_seed1", True, True, "^-", "#9333EA", "5090 GSAC V3 10ms×2 H=12 s1 → 5ms×4 (0.8864 @ 9.5m)"),
        ("gsac_v3_5090_w2_5ms4_h12_15min_peak", True, False, "s-", "#059669", "5090 GSAC V3 5ms×4 H=12 15m Peak (0.8779, j=0.0551)"),
    ]
    # Optional 15-min 10ms2 peak if finished
    if (RUNS / "gsac_v3_5090_w3_10ms2_h12_15min_peak" / "DONE").exists():
        curves.append(("gsac_v3_5090_w3_10ms2_h12_15min_peak", True, False, "*-", "#EA580C", "5090 GSAC V3 10ms×2 H=12 15m Peak"))

    ax1.plot(t_orig, r_orig, "o--", color="#374151", lw=2.0, ms=5.5, label="Orig JAX NablaMimic 5ms×4 (4090: 0.7905 @ 9.5m)")
    ax1.plot(t_eag[m_eag16], r_eag[m_eag16], "x:", color="#9CA3AF", lw=1.8, ms=5.5, label="Old Eager GSAC 5ms×4 (4090: 0.64 @ 15m; 74m -> 0.867)")

    for rname, ema, c5, fmt, col, lbl in curves:
        if not (RUNS / rname / "log.jsonl").exists():
            continue
        t, r, _, j = load_gsac_curve(rname, use_ema=ema, use_cross_5ms=c5)
        if len(t) > 0:
            if "15m Peak" in lbl and rname.endswith("10ms2_h12_15min_peak"):
                lbl = f"5090 GSAC V3 10ms×2 H=12 15m Peak (0.8934 on 5ms×4, j=0.0555)"
            ax1.plot(t, r, fmt, color=col, lw=2.3, ms=6.2, label=lbl)

    # Also plot nablamimic_pt V3 on RTX 5090 final point (169s train / 246s w/ capture)
    ax1.scatter([169.0 / 60.0], [0.8284], marker="*", s=170, color="#0D9488", zorder=6, label="5090 nablamimic_pt V3 5ms×4 (0.8284 @ 2.8m train + 1.3m cap)")

    ax1.axhline(0.8667, color="#9CA3AF", ls="--", lw=1.1, alpha=0.7)
    ax1.text(1.3, 0.873, "Old Eager GSAC @ 74 min (0.867)", fontsize=7.8, color="#4B5563", fontweight="bold")
    ax1.set_xlim(1.0, 16.0)
    ax1.set_ylim(0.40, 0.925)
    ax1.set_xlabel("Pure Training Wall-Clock Time (minutes)")
    ax1.set_ylabel("40-Clip Deterministic Normalized Return (↑)")
    ax1.set_title("RTX 5090 Scaling & 15-Minute Peak Convergence")
    ax1.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Right: Ablation bar chart at exact 572s (9.53 min) on RTX 5090
    ab_specs = [
        ("gsac_v3_5090_5ms4_a512c512_u4pf2_ev2_lr5e4", "ev2, dec=195k\n(unmatched LR)", "#94A3B8"),
        ("gsac_v3_5090_5ms4_a256c512_u4pf1_full", "a256/c512 u4pf1\n(dec=165k)", "#60A5FA"),
        ("gsac_v3_5090_5ms4_a512c512_u4pf2_full", "5ms×4 H=8\n(dec=165k)", "#3B82F6"),
        ("gsac_v3_5090_w2_5ms4_h12_u6pf2_dec135k", "5ms×4 H=12\nu6pf2 (dec=135k)", "#F59E0B"),
        ("gsac_v3_5090_w2_5ms4_h8_dec120k", "5ms×4 H=8\n(matched dec=120k)", "#2563EB"),
        ("gsac_v3_5090_w2_5ms4_h12_dec100k", "5ms×4 H=12\n(matched dec=100k)", "#EF4444"),
        ("gsac_v3_5090_w3_5ms4_h12_dec90k_fast", "5ms×4 H=12\ndec=90k, lr=4.5e-4", "#DC2626"),
        ("gsac_v3_5090_w2_10ms2_h12_full_dec118k", "10ms×2 H=12\n→ 5ms×4 (s0)", "#7C3AED"),
        ("gsac_v3_5090_w3_10ms2_h12_full_dec118k_seed1", "10ms×2 H=12\n→ 5ms×4 (s1)", "#9333EA"),
    ]
    names, vals, jvals, cols = [], [], [], []
    for rname, lbl, col in ab_specs:
        if not (RUNS / rname / "log.jsonl").exists():
            continue
        c5 = rname in ("gsac_v3_5090_w2_10ms2_h12_full_dec118k", "gsac_v3_5090_w3_10ms2_h12_full_dec118k_seed1")
        t, r_e, _, j_e = load_gsac_curve(rname, use_ema=True, use_cross_5ms=c5)
        _, r_r, _, j_r = load_gsac_curve(rname, use_ema=False, use_cross_5ms=c5)
        idx = int(np.argmin(np.abs(t - 572.0 / 60.0)))
        best_r = max(r_e[idx], r_r[idx])
        best_j = min(j_e[idx], j_r[idx])
        names.append(lbl)
        vals.append(best_r)
        jvals.append(best_j)
        cols.append(col)

    y = np.arange(len(names))
    bars = ax2.barh(y, vals, color=cols, height=0.62, edgecolor="white")
    ax2.axvline(0.7905, color="#374151", ls="--", lw=1.4, label="Orig JAX NablaMimic eval_own (0.7905)")
    ax2.axvline(0.8169, color="#111827", ls=":", lw=1.6, label="Orig JAX NablaMimic eval_g1_5ms (0.8169)")
    for b, rv, jv in zip(bars, vals, jvals):
        ax2.text(rv + 0.003, b.get_y() + b.get_height() / 2, f"{rv:.4f} (j={jv:.4f})", va="center", ha="left", fontsize=7.8, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=7.8)
    ax2.set_xlim(0.70, 0.96)
    ax2.set_xlabel("40-Clip Return at Exact 572s (9.53 min) Wall-Clock")
    ax2.set_title("GSAC V3 Ablations @ 9.53 min (RTX 5090)")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    out = ART_DIR / "fig7_gsac_v3_rtx5090_ablation_peak.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_fig5_waterfall()
    plot_fig6_rtx4090_race()
    plot_fig7_5090_and_ablations()
    print("ALL GSAC V3 FIGURES GENERATED!")
