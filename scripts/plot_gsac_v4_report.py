#!/usr/bin/env python3
"""Generate publication-quality figures (fig8, fig9, fig10) for the GSAC V4 Final Report."""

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
SYNC59 = RUNS / "v4_remote_sync" / "s59"
SYNC86 = RUNS / "v4_remote_sync" / "s86"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def load_gsac_evals(run_dir: Path, max_wall_s: float = 574.0) -> list[dict[str, Any]]:
    fp = run_dir / "log.jsonl"
    if not fp.exists():
        return []
    rows = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
    return [r for r in rows if "eval_return" in r and float(r["wall_s"]) <= max_wall_s]


def load_gsac_curve(run_dir: Path, use_ema: bool = True, max_wall_s: float = 574.0):
    evs = load_gsac_evals(run_dir, max_wall_s=max_wall_s)
    if not evs:
        return np.array([]), np.array([]), np.array([]), np.array([])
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


def get_val_at(run_dir: Path, target_s: float = 572.0, use_ema: bool = True) -> dict[str, Any] | None:
    evs = load_gsac_evals(run_dir, max_wall_s=574.0)
    if not evs:
        return None
    best = min(evs, key=lambda r: abs(float(r["wall_s"]) - target_s))
    if abs(float(best["wall_s"]) - target_s) > 25.0:
        return None
    if use_ema and "eval_ema_return" in best:
        return {
            "wall_s": float(best["wall_s"]),
            "ret": float(best["eval_ema_return"]),
            "onl": float(best["eval_return"]),
            "alive": float(best["eval_ema_alive"]) * 100.0,
            "jerr": float(best["eval_ema_jerr"]),
            "failed": float(best.get("eval_ema_failed", 0.0)),
            "terms": best.get("eval_ema_terms", {}),
        }
    return {
        "wall_s": float(best["wall_s"]),
        "ret": float(best["eval_return"]),
        "onl": float(best["eval_return"]),
        "alive": float(best["eval_alive"]) * 100.0,
        "jerr": float(best["eval_jerr"]),
        "failed": float(best.get("eval_failed", 0.0)),
        "terms": best.get("eval_terms", {}),
    }


def load_jax_curve(eval_file: str = "eval_own.json"):
    d = json.loads((RUNS / "nablamimic_1k_orig_5msx4" / eval_file).read_text())
    pts = []
    for k, v in d.items():
        if not isinstance(v, dict) or "full_norm_return" not in v:
            continue
        it = int(v.get("iter", 0))
        if it <= 0:
            continue
        jerr = float(v.get("joint_abs_err_mean", np.mean(v["joint_abs_err"])))
        pts.append((float(v["wall_s"]) / 60.0, float(v["full_norm_return"]), float(v["alive_frac"]) * 100.0, jerr, v.get("term_frac_alive", {})))
    pts.sort(key=lambda x: x[0])
    ws = np.array([p[0] for p in pts])
    rets = np.array([p[1] for p in pts])
    als = np.array([p[2] for p in pts])
    jerrs = np.array([p[3] for p in pts])
    terms = [p[4] for p in pts]
    return ws, rets, als, jerrs, terms


def plot_fig8_rtx4090_strict_fair() -> None:
    """Fig 8: Strict Same-GPU Local RTX 4090 Wall-Clock Race (100% Strictly Deployable Actor)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    jx_w, jx_r, jx_a, jx_j, _ = load_jax_curve("eval_own.json")
    j5_w, j5_r, j5_a, j5_j, _ = load_jax_curve("eval_g1_5ms.json")
    v3_w, v3_r, v3_a, v3_j = load_gsac_curve(RUNS / "gsac_v3_r2_5ms4_a512c512_u4pf2_deployable", use_ema=True)

    # V4 Champion g97+h10 (2 seeds: s0, s1)
    s0_w, s0_r, s0_a, s0_j = load_gsac_curve(RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s0", use_ema=True)
    s1_w, s1_r, s1_a, s1_j = load_gsac_curve(RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s1", use_ema=True)
    _, s0_onl_r, s0_onl_a, s0_onl_j = load_gsac_curve(RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s0", use_ema=False)
    _, s1_onl_r, s1_onl_a, s1_onl_j = load_gsac_curve(RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s1", use_ema=False)

    mean_w = 0.5 * (s0_w + s1_w)
    mean_r = 0.5 * (s0_r + s1_r)
    mean_a = 0.5 * (s0_a + s1_a)
    mean_j = 0.5 * (s0_j + s1_j)
    mean_onl_r = 0.5 * (s0_onl_r + s1_onl_r)

    # V4 g98+hist5 zero-spike on 4090
    g98_dir = RUNS / "v4_final_4090_hlg32_nm_g98_hist5_s0"
    g98_w, g98_r, g98_a, g98_j = load_gsac_curve(g98_dir, use_ema=True)
    _, g98_onl_r, _, _ = load_gsac_curve(g98_dir, use_ema=False)

    # V4 C51+NorMuon+g97 on 4090
    c51_w, c51_r, c51_a, c51_j = load_gsac_curve(RUNS / "v4_final_4090_c51_normuon_g97_h12_s0", use_ema=True)

    # Panel A: Normalized Return
    ax = axes[0]
    ax.plot(jx_w, jx_r, "-s", color="#111827", lw=2.2, ms=6, label="Orig JAX NablaMimic (eval_own)", zorder=5)
    ax.scatter(j5_w, j5_r, marker="*", s=180, color="#DC2626", edgecolors="#111827", lw=0.8,
               label=f"Orig JAX NablaMimic (g1_5ms: {j5_r[-1]:.4f})", zorder=6)
    ax.plot(v3_w, v3_r, "--^", color="#6B7280", lw=1.6, ms=5.5, label=f"GSAC V3 Deployable (h1: {v3_r[-1]:.4f})")

    ax.fill_between(mean_w, np.minimum(s0_r, s1_r), np.maximum(s0_r, s1_r), color="#2563EB", alpha=0.16)
    ax.plot(mean_w, mean_r, "-o", color="#2563EB", lw=2.5, ms=6.5,
            label=f"GSAC V4 HLG32+NorMuon g97 h10 EMA (2-seed: {mean_r[-1]:.4f})", zorder=5)
    ax.plot(mean_w, mean_onl_r, ":o", color="#2563EB", lw=1.3, ms=4.0, alpha=0.65,
            label=f"GSAC V4 g97 h10 online (145s dip -> {mean_onl_r[-1]:.4f})")

    if len(g98_w) >= 4:
        ax.plot(g98_w, g98_r, "-D", color="#059669", lw=2.2, ms=6.0,
                label=f"GSAC V4 HLG32+NorMuon g98 h5 EMA ({g98_r[-1]:.4f})", zorder=5)
    ax.plot(c51_w, c51_r, "-.^", color="#D97706", lw=1.7, ms=5.5,
            label=f"GSAC V4 C51+NorMuon g97 h10 EMA ({c51_r[-1]:.4f})")

    ax.axhline(jx_r[-1], color="#111827", ls=":", lw=1.0, alpha=0.5)
    ax.axhline(j5_r[-1], color="#DC2626", ls=":", lw=1.0, alpha=0.45)
    ax.annotate(f"430s V4 EMA ({mean_r[2]:.3f})\nbeats 572s NablaMimic own!",
                xy=(mean_w[2], mean_r[2]), xytext=(4.2, 0.37),
                fontsize=8.0, fontweight="bold", color="#1D4ED8",
                arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD"))
    ax.set_title("A. Normalized Tracking Return (RTX 4090)")
    ax.set_xlabel("Wall-Clock Training Time (min)")
    ax.set_ylabel("Full Normalized Return (40 LAFAN1 clips)")
    ax.set_ylim(0.0, 0.90)
    ax.set_xlim(1.8, 10.1)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel B: Alive Fraction (%)
    ax = axes[1]
    ax.plot(jx_w, jx_a, "-s", color="#111827", lw=2.2, ms=6, label=f"Orig JAX NablaMimic own ({jx_a[-1]:.1f}%)")
    ax.scatter(j5_w, j5_a, marker="*", s=180, color="#DC2626", edgecolors="#111827", lw=0.8,
               label=f"Orig JAX NablaMimic g1_5ms ({j5_a[-1]:.1f}%)", zorder=6)
    ax.plot(v3_w, v3_a, "--^", color="#6B7280", lw=1.6, ms=5.5, label=f"GSAC V3 Deployable ({v3_a[-1]:.1f}%)")
    ax.fill_between(mean_w, np.minimum(s0_a, s1_a), np.maximum(s0_a, s1_a), color="#2563EB", alpha=0.16)
    ax.plot(mean_w, mean_a, "-o", color="#2563EB", lw=2.5, ms=6.5,
            label=f"GSAC V4 g97 h10 EMA ({mean_a[-1]:.1f}%)")
    if len(g98_w) >= 4:
        ax.plot(g98_w, g98_a, "-D", color="#059669", lw=2.2, ms=6.0,
                label=f"GSAC V4 g98 h5 EMA ({g98_a[-1]:.1f}%)")
    ax.plot(c51_w, c51_a, "-.^", color="#D97706", lw=1.7, ms=5.5,
            label=f"GSAC V4 C51 g97 h10 EMA ({c51_a[-1]:.1f}%)")
    ax.set_title("B. Survival / Alive Fraction (RTX 4090)")
    ax.set_xlabel("Wall-Clock Training Time (min)")
    ax.set_ylabel("Alive Fraction (%)")
    ax.set_ylim(55, 102)
    ax.set_xlim(1.8, 10.1)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel C: Joint Tracking Error (rad, lower is better)
    ax = axes[2]
    ax.plot(jx_w, jx_j, "-s", color="#111827", lw=2.2, ms=6, label=f"Orig JAX NablaMimic own ({jx_j[-1]:.4f})")
    ax.scatter(j5_w, j5_j, marker="*", s=180, color="#DC2626", edgecolors="#111827", lw=0.8,
               label=f"Orig JAX NablaMimic g1_5ms ({j5_j[-1]:.4f})", zorder=6)
    ax.plot(v3_w, v3_j, "--^", color="#6B7280", lw=1.6, ms=5.5, label=f"GSAC V3 Deployable ({v3_j[-1]:.4f})")
    ax.fill_between(mean_w, np.minimum(s0_j, s1_j), np.maximum(s0_j, s1_j), color="#2563EB", alpha=0.16)
    ax.plot(mean_w, mean_j, "-o", color="#2563EB", lw=2.5, ms=6.5,
            label=f"GSAC V4 g97 h10 EMA ({mean_j[-1]:.4f}, -18.5%)")
    if len(g98_w) >= 4:
        ax.plot(g98_w, g98_j, "-D", color="#059669", lw=2.2, ms=6.0,
                label=f"GSAC V4 g98 h5 EMA ({g98_j[-1]:.4f})")
    ax.plot(c51_w, c51_j, "-.^", color="#D97706", lw=1.7, ms=5.5,
            label=f"GSAC V4 C51 g97 h10 EMA ({c51_j[-1]:.4f})")
    ax.set_title("C. Mean Joint Error (rad, Lower = Better)")
    ax.set_xlabel("Wall-Clock Training Time (min)")
    ax.set_ylabel("Mean |q - q_ref| (rad)")
    ax.set_ylim(0.050, 0.096)
    ax.set_xlim(1.8, 10.1)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle("Strict Same-GPU Wall-Clock Race (Single RTX 4090, 5ms×4, 100% Strictly Deployable Actor)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = ART_DIR / "fig8_gsac_v4_rtx4090_strict_fair.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig9_ablations() -> None:
    """Fig 9: Left = Forward Additive Ladder (ssh 59), Right = Single-Factor LOO (ssh 86)."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # --- Panel A: Forward Additive Ladder on ssh 59 ---
    ax = axes[0]
    ladder_specs = [
        ("1. V3 + Hist10 (Deployable)", SYNC59 / "v4_w1_a1_hist10", "#94A3B8"),
        ("2. + MB-Err(239) + ObsNorm", SYNC59 / "v4_w1_a2_mberr_norm", "#38BDF8"),
        ("3. + Exact Mirror Sym", SYNC59 / "v4_w1_a3_sym", "#0EA5E9"),
        ("4. + HLG-32 (Adam, g99)*", SYNC59 / "v4_w1_a4_hlg32", "#EF4444"),
        ("5. + Polar-3 NorMuon + EMA", SYNC59 / "v4_w1_a5_normuon_ema", "#F59E0B"),
        ("6. + Deficit + Short/Long + RMS", SYNC59 / "v4_w1_a6_full", "#10B981"),
        ("7. + g98 + H=12 (hist5)", SYNC59 / "v4_w3_59_hlg32_normuon_g98_hist5", "#059669"),
    ]
    labels, r572, r430, cols = [], [], [], []
    for lbl, rdir, col in ladder_specs:
        v5 = get_val_at(rdir, 572.0, True)
        v4 = get_val_at(rdir, 430.0, True)
        if v5 is None:
            continue
        labels.append(lbl)
        r572.append(v5["ret"])
        r430.append(v4["ret"] if v4 else 0.0)
        cols.append(col)

    y = np.arange(len(labels))
    h = 0.36
    bars5 = ax.barh(y - h / 2, r572, height=h, color=cols, edgecolor="#1F2937", lw=0.7, label="572s (9.5m) EMA")
    bars4 = ax.barh(y + h / 2, r430, height=h, color=cols, alpha=0.45, edgecolor="#1F2937", lw=0.6, hatch="//", label="430s (7.2m) EMA")
    for i, (v5, v4) in enumerate(zip(r572, r430)):
        delta = "" if i == 0 else f" ({v5 - r572[i-1]:+.3f})"
        ax.text(v5 + 0.005, i - h / 2, f"{v5:.4f}{delta}", va="center", fontsize=8.0, fontweight="bold")
        ax.text(v4 + 0.005, i + h / 2, f"{v4:.4f}", va="center", fontsize=7.4, color="#4B5563")
    ax.axvline(0.7905, color="#111827", ls="--", lw=1.1, label="NablaMimic 4090 own (0.7905)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 0.98)
    ax.set_xlabel("Full Normalized Return (40 LAFAN1 clips, 5ms×4)")
    ax.set_title("A. Forward Additive Ablation Ladder (RTX 5090, seed=0)", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=7.5, frameon=True)
    ax.text(0.55, 1.15, "", transform=ax.transAxes)
    fig.text(0.02, -0.02, "*Honest negative interaction in Panel A: HLG-32 hurts under Adam+g99 (-0.042), but wins (+0.023) when paired with NorMuon+g97/g98 in Panel B.",
             fontsize=8.2, style="italic", color="#B91C1C")

    # --- Panel B: Single-Factor Leave-One-Out from 0.8416 Champion on ssh 86 ---
    ax = axes[1]
    loo_specs = [
        ("Full GSAC V4 Champion", SYNC86 / "v4_w1_86_full_h12_g97", "#2563EB"),
        ("- MB-Err(239) (cobs 650→411)", SYNC86 / "v4_loo_86_no_mberr", "#60A5FA"),
        ("- g97/H12 (revert g99/H8)", SYNC86 / "v4_w1_86_full_h8", "#38BDF8"),
        ("- HLG-32 (revert C51-101)", SYNC86 / "v4_w2_86_c51_g97_h12_normuon", "#818CF8"),
        ("- Exact Mirror Sym", SYNC86 / "v4_loo_86_no_sym", "#A78BFA"),
        ("- Deficit + Short/Long (Adaptive)", SYNC86 / "v4_loo_86_no_deficit", "#F59E0B"),
        ("- FastRunningNorm", SYNC86 / "v4_loo_86_no_obsnorm", "#FB923C"),
        ("- Polar-3 NorMuon (revert Adam)", SYNC86 / "v4_loo_86_no_normuon_adam", "#F97316"),
        ("- Sobolev [FlashSAC V4, λ=0]", SYNC86 / "v4_loo_86_flashsac_nosob", "#DC2626"),
    ]
    l_lbls, l_vals, l_jerrs, l_cols = [], [], [], []
    champ_val = None
    for lbl, rdir, col in loo_specs:
        v5 = get_val_at(rdir, 572.0, True)
        if v5 is None:
            continue
        if champ_val is None:
            champ_val = v5["ret"]
        l_lbls.append(lbl)
        l_vals.append(v5["ret"])
        l_jerrs.append(v5["jerr"])
        l_cols.append(col)

    # Sort all non-champion items descending by value
    if len(l_lbls) > 1:
        rest = sorted(zip(l_lbls[1:], l_vals[1:], l_jerrs[1:], l_cols[1:]), key=lambda x: -x[1])
        l_lbls = [l_lbls[0]] + [x[0] for x in rest]
        l_vals = [l_vals[0]] + [x[1] for x in rest]
        l_jerrs = [l_jerrs[0]] + [x[2] for x in rest]
        l_cols = [l_cols[0]] + [x[3] for x in rest]

    y2 = np.arange(len(l_lbls))
    ax.barh(y2, l_vals, height=0.62, color=l_cols, edgecolor="#1F2937", lw=0.7)
    for i, (v, j) in enumerate(zip(l_vals, l_jerrs)):
        d_str = " (BASE)" if i == 0 else f" ({v - champ_val:+.3f})"
        ax.text(v + 0.005, i, f"{v:.4f}{d_str}  [j={j:.4f}]", va="center", fontsize=8.0,
                fontweight="bold" if i in (0, len(l_vals) - 1) else "normal")
    ax.axvline(champ_val, color="#2563EB", ls=":", lw=1.2, alpha=0.8)
    ax.set_yticks(y2)
    ax.set_yticklabels(l_lbls, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 1.08)
    ax.set_xlabel("Full Normalized Return at 572s (EMA, 5ms×4)")
    ax.set_title("B. Single-Factor Leave-One-Out from Champion (RTX 6000D, seed=0)", pad=26)

    fig.suptitle("GSAC V4 Component Attribution: Forward Additive Ladder vs Leave-One-Out Ablation",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = ART_DIR / "fig9_gsac_v4_ablations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig10_cross_gpu_and_sim2real() -> None:
    """Fig 10: A = Cross-GPU & Multi-Seed Stability, B = Per-Term Breakdown, C = 10ms->5ms & tilt_only."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # --- Panel A: Multi-Seed & Cross-GPU Summary at 572s ---
    ax = axes[0]
    groups = [
        ("RTX 4090\ng97 h10", [
            RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s0",
            RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s1",
        ], "#2563EB"),
        ("RTX 4090\ng98 h5", [
            RUNS / "v4_final_4090_hlg32_nm_g98_hist5_s0",
        ], "#059669"),
        ("RTX 5090\ng97 h10", [
            SYNC59 / "v4_w3_59_hlg32_normuon_g97_h12_s0",
            SYNC59 / "v4_w3_59_hlg32_normuon_g97_h12_s2",
        ], "#3B82F6"),
        ("RTX 5090\ng98 h5", [
            SYNC59 / "v4_w3_59_hlg32_normuon_g98_hist5",
            SYNC59 / "v4_w4_59_hlg32_nm_g98_hist5_s1",
            SYNC59 / "v4_w4_59_hlg32_nm_g98_hist5_s2",
        ], "#10B981"),
        ("RTX 6000D\ng97 h10", [
            SYNC86 / "v4_w1_86_full_h12_g97",
            SYNC86 / "v4_w3_86_hlg32_normuon_s1",
        ], "#7C3AED"),
    ]
    g_names, g_means, g_pts, g_cols = [], [], [], []
    for name, dirs, col in groups:
        vals = [get_val_at(d, 572.0, True)["ret"] for d in dirs if get_val_at(d, 572.0, True) is not None]
        if not vals:
            continue
        g_names.append(f"{name}\n(n={len(vals)})")
        g_means.append(float(np.mean(vals)))
        g_pts.append(vals)
        g_cols.append(col)

    x = np.arange(len(g_names))
    ax.bar(x, g_means, width=0.52, color=g_cols, alpha=0.82, edgecolor="#1F2937", lw=0.8)
    for i, vals in enumerate(g_pts):
        xs = np.linspace(i - 0.12, i + 0.12, len(vals)) if len(vals) > 1 else [i]
        ax.scatter(xs, vals, color="#111827", s=34, zorder=6)
        ax.text(i, max(vals) + 0.008, f"{np.mean(vals):.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.axhline(0.7905, color="#111827", ls="--", lw=1.3, label="Orig JAX NablaMimic 4090 own (0.7905)")
    ax.axhline(0.8169, color="#DC2626", ls=":", lw=1.4, label="Orig JAX NablaMimic 4090 g1_5ms (0.8169)")
    ax.axhline(0.6827, color="#6B7280", ls="-.", lw=1.1, label="GSAC V3 Deployable 4090 (0.6827)")
    ax.set_xticks(x)
    ax.set_xticklabels(g_names, fontsize=8.2)
    ax.set_ylim(0.65, 0.885)
    ax.set_ylabel("572s EMA Normalized Return (5ms×4)")
    ax.set_title("A. Cross-GPU Scaling & Multi-Seed Consistency")
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.92)

    # --- Panel B: Per-Term Reward Breakdown at 572s (RTX 4090 Same-GPU) ---
    ax = axes[1]
    _, _, _, _, jx_terms_all = load_jax_curve("eval_own.json")
    _, _, _, _, j5_terms_all = load_jax_curve("eval_g1_5ms.json")
    t_own = jx_terms_all[-1]
    t_g1 = j5_terms_all[-1]
    t_v4 = get_val_at(RUNS / "v4_final_4090_hlg32_normuon_g97_h12_s0", 572.0, True)["terms"]

    term_keys = ["body_pos", "body_ori", "body_lin_vel", "body_ang_vel", "root_pos", "root_ori", "action_rate"]
    term_lbls = ["body\npos", "body\nori", "body\nlinvel", "body\nangvel", "root\npos", "root\nori", "|action\nrate|↓"]
    v_own = [abs(t_own[k]) for k in term_keys]
    v_g1 = [abs(t_g1[k]) for k in term_keys]
    v_v4 = [abs(t_v4[k]) for k in term_keys]

    xt = np.arange(len(term_keys))
    w = 0.26
    ax.bar(xt - w, v_own, width=w, color="#374151", label="NablaMimic own")
    ax.bar(xt, v_g1, width=w, color="#DC2626", alpha=0.82, label="NablaMimic g1_5ms")
    ax.bar(xt + w, v_v4, width=w, color="#2563EB", label="GSAC V4 4090 (s0)")
    for i in range(len(term_keys)):
        diff = v_v4[i] - v_g1[i]
        c_txt = "#059669" if (diff > 0 if i < 6 else diff < 0) else "#DC2626"
        ax.text(xt[i] + w, v_v4[i] + 0.015, f"{diff:+.2f}", ha="center", fontsize=7.0, fontweight="bold", color=c_txt)
    ax.set_xticks(xt)
    ax.set_xticklabels(term_lbls, fontsize=8.0)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Per-Alive-Step Term Score (|action_rate| lower=smoother)")
    ax.set_title("B. Per-Term Breakdown at 572s (Same RTX 4090)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, frameon=True, framealpha=0.95)

    # --- Panel C: 10ms×2 -> 5ms×4 Cross-Eval & Strict IMU-Only tilt_only ---
    ax = axes[2]
    # Native 10ms curve for v4_w3_59_hlg32_normuon_g97_10ms
    t10_w, t10_r, _, _ = load_gsac_curve(SYNC59 / "v4_w3_59_hlg32_normuon_g97_10ms", use_ema=True)
    # Verified strict 5ms×4 cross-eval from scripts/eval_gsac.py (task-2361)
    c5_w = t10_w[:4]
    c5_r = np.array([0.6210, 0.7688, 0.7834, 0.8411])
    # tilt_only curve
    ti_w, ti_r, ti_a, ti_j = load_gsac_curve(SYNC59 / "v4_w2_59_g97_h12_tilt", use_ema=True)
    # 5ms×4 g98+hist5 reference on same 59
    h5_w, h5_r, _, _ = load_gsac_curve(SYNC59 / "v4_w3_59_hlg32_normuon_g98_hist5", use_ema=True)

    ax.plot(t10_w, t10_r, "--o", color="#7C3AED", lw=1.9, ms=5.5,
            label=f"10ms×2 train → 10ms×2 eval ({t10_r[-1]:.4f})")
    ax.plot(c5_w, c5_r, "-s", color="#2563EB", lw=2.3, ms=6.0,
            label=f"10ms×2 train → strict 5ms×4 eval ({c5_r[-1]:.4f}, Δ=-0.0008!)")
    ax.plot(h5_w, h5_r, "-D", color="#059669", lw=1.8, ms=5.0,
            label=f"5ms×4 train (g98+h5) → 5ms×4 ({h5_r[-1]:.4f})")
    ax.plot(ti_w, ti_r, "-^", color="#EA580C", lw=2.0, ms=6.0,
            label=f"IMU-only tilt_only (ret={ti_r[-1]:.4f}, al={ti_a[-1]:.1f}%, j={ti_j[-1]:.4f})")
    ax.annotate("Yaw-free IMU-only:\n91.1% alive, j=0.0615 rad\n(global yaw drift lowers\nBeyondMimic XY/yaw ret)",
                xy=(ti_w[-1], ti_r[-1]), xytext=(4.85, 0.62),
                fontsize=7.4, color="#9A3412",
                arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.1, connectionstyle="arc3,rad=0.10"),
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#FDBA74"))
    ax.set_title("C. 10ms→5ms Transfer & Strict IMU-Only Boundary")
    ax.set_xlabel("Wall-Clock Training Time (min)")
    ax.set_ylabel("Full Normalized Return (EMA)")
    ax.set_ylim(0.22, 0.90)
    ax.set_xlim(1.8, 10.1)
    ax.legend(loc="lower right", fontsize=7.1, framealpha=0.94)

    fig.suptitle("GSAC V4 Robustness, Reward Structure, Discretization Transfer & Sim2Real Observability Boundary",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = ART_DIR / "fig10_gsac_v4_cross_gpu_and_sim2real.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    plot_fig8_rtx4090_strict_fair()
    plot_fig9_ablations()
    plot_fig10_cross_gpu_and_sim2real()


if __name__ == "__main__":
    main()
