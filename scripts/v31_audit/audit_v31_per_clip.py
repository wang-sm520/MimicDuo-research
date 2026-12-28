#!/usr/bin/env python3
"""Per-Clip Hard-Tail (2,446), Paired Sim2Sim (129,514), Strict-Success, flip_360* & Sharding Audit for MimicDuo v3.1.

STRICT ISOLATION:
  - Reads GSAC_release_clean/ and GSAC_tier1_sidebranch_stage/ READ-ONLY.
  - Writes strictly inside GSAC_v31_stage/v31_release_staging/data/:
      1. data/v31_per_clip_failure_audit.json
      2. data/v31_strict_and_family_audit.json (compact, zero raw motion tensors, commit-ready!)
  - Supports BOTH .json and .json.gz across suite-first and seed-first layouts.
  - Uses conservative failure taxonomy (`scON_only_fail_with_contact_detected`) without asserting
    unverified contact-force impulse causality.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

Q_FINE_SPEC = [
    ("p0.1", 0.001),
    ("p0.5", 0.005),
    ("p1", 0.01),
    ("p5", 0.05),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
]

SUITE_DIR_NAMES = (
    "mjwarp_scON",
    "mjwarp_scOFF",
    "g1cuda_129k",
    "ood_lafan1",
    "push_robustness",
    "early90s_scON",
)

CANONICAL_SUITE_SET = {
    "mjwarp_scON",
    "mjwarp_scOFF",
    "g1cuda_129k",
    "ood_lafan1",
    "push_robustness",
}


def load_json_any(path: Path | None) -> dict[str, Any] | None:
    """Load either plain .json or gzipped .json.gz cleanly."""
    if path is None or not path.is_file():
        return None
    try:
        if path.suffix == ".gz" or path.name.endswith(".json.gz"):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                obj = json.load(f)
        else:
            obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


load_json = load_json_any


def _strip_json_ext(name: str) -> str:
    if name.endswith(".json.gz"):
        return name[:-8]
    if name.endswith(".json"):
        return name[:-5]
    return name


def _is_json_artifact(path: Path) -> bool:
    n = path.name
    if n.startswith(".") or n.endswith(".tmp") or n.endswith(".part"):
        return False
    return n.endswith(".json") or n.endswith(".json.gz")


def parse_seed_and_iter_from_relpath(rel_path: Path, data: dict[str, Any] | None = None) -> tuple[str | None, int | None]:
    """Extract canonical ('s0', 4000) from flexible filenames/subpaths under a suite directory."""
    s = _strip_json_ext(rel_path.as_posix())
    skey: str | None = None
    m_seed = re.search(r"(?:^|[/_.-])s(\d+)(?=$|[/_.-])", s)
    if not m_seed:
        m_seed = re.search(r"(?:^|[/_.-])seed_?(\d+)(?=$|[/_.-])", s, flags=re.IGNORECASE)
    if m_seed:
        skey = f"s{int(m_seed.group(1))}"

    it_val: int | None = None
    m_it = re.search(r"(?:^|[/_.-])(?:it|ckpt)_?(\d+)(?=$|[/_.-])", s, flags=re.IGNORECASE)
    if m_it:
        it_val = int(m_it.group(1))
    else:
        toks = re.findall(r"(?:^|[/_.-])(\d{3,6})(?=$|[/_.-])", s)
        for t in reversed(toks):
            if t not in ("5090", "6000"):
                it_val = int(t)
                break

    if (skey is None or it_val is None) and isinstance(data, dict):
        ckpt_s = str(data.get("ckpt", data.get("checkpoint", data.get("ckpt_path", ""))))
        if skey is None:
            if "seed" in data and data["seed"] is not None:
                try:
                    skey = f"s{int(data['seed'])}"
                except Exception:
                    pass
            if skey is None and ckpt_s:
                ms = re.search(r"(?:^|[/_.-])s(\d+)(?=$|[/_.-])", ckpt_s)
                if ms:
                    skey = f"s{int(ms.group(1))}"
        if it_val is None:
            for k in ("iteration", "iter", "ckpt_iter"):
                if k in data and data[k] is not None:
                    try:
                        it_val = int(data[k])
                        break
                    except Exception:
                        pass
            if it_val is None and ckpt_s:
                mi = re.search(r"(?:it|ckpt)_?(\d+)", ckpt_s)
                if mi:
                    it_val = int(mi.group(1))
    return skey, it_val


def _candidate_sort_key(path: Path) -> tuple[int, int, str]:
    n = path.name.lower()
    is_pc = 1 if ("perclip" in n or "per_clip" in n) else 0
    is_gz = 1 if n.endswith(".json.gz") else 0
    return (is_pc, is_gz, path.as_posix())


def discover_eval_files(
    evals_root: Path | None,
    legacy_stage3_root: Path | None = None,
) -> dict[str, dict[str, dict[int, list[Path]]]]:
    out: dict[str, dict[str, dict[int, list[Path]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen: set[tuple[str, str, int, str]] = set()

    def _add(suite: str, skey: str, it: int, p: Path) -> None:
        rp = str(p.resolve())
        key = (suite, skey, it, rp)
        if key not in seen:
            seen.add(key)
            out[suite][skey][it].append(p)

    if evals_root is not None and evals_root.is_dir():
        for suite in SUITE_DIR_NAMES:
            sdir = evals_root / suite
            if not sdir.is_dir():
                continue
            for p in sorted(sdir.rglob("*")):
                if not (p.is_file() and _is_json_artifact(p)):
                    continue
                rel = p.relative_to(sdir)
                skey, it_val = parse_seed_and_iter_from_relpath(rel)
                if skey is None or it_val is None:
                    d = load_json_any(p)
                    skey, it_val = parse_seed_and_iter_from_relpath(rel, d)
                if skey is not None and it_val is not None:
                    _add(suite, skey, it_val, p)

    roots: list[Path] = []
    if evals_root is not None and evals_root.is_dir():
        roots.append(evals_root)
    if legacy_stage3_root is not None and legacy_stage3_root.is_dir():
        for cand in (legacy_stage3_root / "evals", legacy_stage3_root):
            if cand.is_dir() and cand not in roots:
                roots.append(cand)

    for base in roots:
        for rd in sorted(d for d in base.iterdir() if d.is_dir() and re.search(r"_s\d+$", d.name)):
            if rd.name in SUITE_DIR_NAMES or rd.name in ("meta", "logs"):
                continue
            ms = re.search(r"_s(\d+)$", rd.name)
            if not ms:
                continue
            skey = f"s{int(ms.group(1))}"
            for cdir in sorted(d for d in rd.iterdir() if d.is_dir() and re.match(r"^(?:it_|ckpt_)\d+$", d.name)):
                it_val = int(re.search(r"(\d+)$", cdir.name).group(1))
                for p in sorted(cdir.iterdir()):
                    if not (p.is_file() and _is_json_artifact(p)):
                        continue
                    stem = _strip_json_ext(p.name)
                    base_suite = re.sub(r"_(?:perclip|per_clip)$", "", stem)
                    if base_suite in SUITE_DIR_NAMES:
                        _add(base_suite, skey, it_val, p)

    final: dict[str, dict[str, dict[int, list[Path]]]] = {}
    for suite, s_map in out.items():
        final[suite] = {}
        for skey, it_map in s_map.items():
            final[suite][skey] = {it: sorted(ps, key=_candidate_sort_key) for it, ps in sorted(it_map.items())}
    return final


def load_eval_entry(paths: list[Path]) -> tuple[dict[str, Any] | None, Path | None, list[dict[str, Any]]]:
    summary_doc: dict[str, Any] | None = None
    per_clip_path: Path | None = None
    failed_clips: list[dict[str, Any]] = []

    for p in paths:
        d = load_json_any(p)
        if not d:
            continue
        if summary_doc is None and ("norm_return" in d or isinstance(d.get("profiles"), dict)):
            summary_doc = d
        if isinstance(d.get("failed_clips"), list) and not failed_clips:
            failed_clips = d["failed_clips"]
        if per_clip_path is None and isinstance(d.get("per_clip"), dict) and len(d["per_clip"]) > 1000:
            per_clip_path = p
        if summary_doc is not None and per_clip_path is not None and failed_clips:
            break
    return summary_doc, per_clip_path, failed_clips


def clip_family(name: str) -> str:
    base = re.sub(r"_M$", "", name)
    base = re.sub(r"__A\d+$", "", base)
    base = re.sub(r"_\d{3}$", "", base)
    return base


def mirror_partner_name(name: str) -> str:
    return name[:-2] if name.endswith("_M") else (name + "_M")


def classify_failure_mode(
    clip: dict[str, Any],
    *,
    is_sc_on: bool = False,
    scoff_failed_names: set[str] | None = None,
) -> str:
    """Conservative failure classification — does NOT assert unproven contact-force impulse causality."""
    ori = int(clip.get("ori_bad_steps", 0) or 0)
    sc = int(clip.get("sc_steps", 0) or 0)
    cname = str(clip.get("name", ""))
    if is_sc_on:
        if scoff_failed_names is not None and cname not in scoff_failed_names and sc > 0:
            return "scON_only_fail_with_contact_detected"
        if sc >= 8 and ori < 10:
            return "scON_only_fail_with_contact_detected"
    if sc >= 40 and ori < 15:
        return "sustained_self_contact_limb_crossing"
    if ori >= 10:
        return "orientation_tilt_or_recovery_loss"
    return "dynamic_impact_or_height_termination"


def extract_strict_summary_counts(d: dict[str, Any]) -> dict[str, Any]:
    """Extract exact regular-fail, strict-non-pass, and strict-only counts from per_clip or summary JSON."""
    pc = d.get("per_clip")
    if isinstance(pc, dict) and len(pc) > 1000:
        n_tot = len(pc)
        n_reg = sum(1 for v in pc.values() if bool(v.get("failed")))
        n_str_np = sum(1 for v in pc.values() if not bool(v.get("strict_success")))
        n_str_only = sum(1 for v in pc.values() if (not bool(v.get("failed"))) and (not bool(v.get("strict_success"))))
        return {
            "num_clips": n_tot,
            "n_failed": n_reg,
            "n_strict_nonpass": n_str_np,
            "n_strict_only": n_str_only,
            "source": "per_clip",
        }
    n_tot = int(d.get("num_clips", 129514))
    n_reg = int(d.get("n_failed", 0))
    ssr = d.get("strict_success_rate_pct")
    if ssr is not None:
        n_str_np = int(round(n_tot * (100.0 - float(ssr)) / 100.0))
        n_str_only = max(0, n_str_np - n_reg)
    else:
        n_str_np = n_reg
        n_str_only = 0
    return {
        "num_clips": n_tot,
        "n_failed": n_reg,
        "n_strict_nonpass": n_str_np,
        "n_strict_only": n_str_only,
        "source": "summary_rate",
    }


def extract_strict_only_records(pc: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract detailed records for all strict_only clips (failed=False and strict_success=False) with mirror status."""
    failed_set = {k for k, v in pc.items() if bool(v.get("failed"))}
    strict_np_set = {k for k, v in pc.items() if not bool(v.get("strict_success"))}
    rows = []
    for k, v in pc.items():
        if (not bool(v.get("failed"))) and (not bool(v.get("strict_success"))):
            partner = mirror_partner_name(k)
            rows.append({
                "name": k,
                "family": clip_family(k),
                "is_flip_360": k.startswith("flip_360"),
                "norm_return": round(float(v.get("norm_return", 0.0)), 6),
                "mean_mpjpe_mm": round(float(v.get("mean_mpjpe_mm", 0.0)), 3),
                "steps": int(v.get("steps", 0) or 0),
                "clip_len": int(v.get("clip_len", 0) or 0),
                "ori_bad_steps": int(v.get("ori_bad_steps", 0) or 0),
                "sc_steps": int(v.get("sc_steps", 0) or 0),
                "has_mirror_in_catalog": partner in pc,
                "mirror_failed": partner in failed_set,
                "mirror_strict_nonpass": partner in strict_np_set,
            })
    rows.sort(key=lambda r: (-r["ori_bad_steps"], r["norm_return"]))
    return rows


def analyze_flip360_subset(pc: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact metrics over all flip_360* clips (26 clips, 13 mirror pairs)."""
    fl = [(k, v) for k, v in pc.items() if k.startswith("flip_360")]
    if not fl:
        return {}
    ori_vals = [int(v.get("ori_bad_steps", 0) or 0) for _, v in fl]
    rets = [float(v["norm_return"]) for _, v in fl]
    mps = [float(v["mean_mpjpe_mm"]) for _, v in fl]
    reg_ok = sum(1 for _, v in fl if not bool(v.get("failed")))
    str_ok = sum(1 for _, v in fl if bool(v.get("strict_success")))
    bases = {k[:-2] if k.endswith("_M") else k for k, _ in fl}
    counterex = None
    if "flip_360_hero_landing_003__A304" in pc:
        c = pc["flip_360_hero_landing_003__A304"]
        counterex = {
            "name": "flip_360_hero_landing_003__A304",
            "steps": int(c.get("steps", 0) or 0),
            "clip_len": int(c.get("clip_len", 0) or 0),
            "failed": bool(c.get("failed")),
            "strict_success": bool(c.get("strict_success")),
            "ori_bad_steps": int(c.get("ori_bad_steps", 0) or 0),
            "sc_steps": int(c.get("sc_steps", 0) or 0),
            "mean_mpjpe_mm": round(float(c.get("mean_mpjpe_mm", 0.0)), 3),
            "norm_return": round(float(c.get("norm_return", 0.0)), 6),
        }
    return {
        "n_clips": len(fl),
        "n_mirror_pairs": len(bases),
        "reg_pass": reg_ok,
        "strict_pass": str_ok,
        "ori_bad_steps_sum": int(sum(ori_vals)),
        "ori_bad_steps_min": int(min(ori_vals)),
        "ori_bad_steps_max": int(max(ori_vals)),
        "norm_return_mean": round(float(np.mean(rets)), 5),
        "E_mpjpe_mm_mean": round(float(np.mean(mps)), 3),
        "counterexample_hero_landing": counterex,
    }


def audit_v31_sharding_bug(pc_names: list[str], official_sha256: str | None = None) -> dict[str, Any]:
    """Audit v3.1's (clip_id // 2) % 4 sharding assumption on the official 129,514-clip key order."""
    payload = json.dumps(pc_names, separators=(",", ":")).encode("utf-8")
    actual_sha = hashlib.sha256(payload).hexdigest()
    idx = {n: i for i, n in enumerate(pc_names)}
    pairs: list[tuple[int, int, str]] = []
    paired_indices: set[int] = set()
    for i, n in enumerate(pc_names):
        if n.endswith("_M") and n[:-2] in idx:
            j = idx[n[:-2]]
            pairs.append((j, i, n[:-2]))
            paired_indices.add(i)
            paired_indices.add(j)

    def _shard(k: int) -> int:
        return (k // 2) % 4

    same_shard = sum(1 for a, b, _ in pairs if _shard(a) == _shard(b))
    split_shard = sum(1 for a, b, _ in pairs if _shard(a) != _shard(b))
    half_covered_r12 = sum(1 for a, b, _ in pairs if (_shard(a) < 2) != (_shard(b) < 2))
    flip_pairs = [(a, b, nm) for a, b, nm in pairs if nm.startswith("flip_360")]
    flip_split = sum(1 for a, b, _ in flip_pairs if _shard(a) != _shard(b))

    ex = None
    if "flip_360_001__A415" in idx and "flip_360_001__A415_M" in idx:
        ia, ib = idx["flip_360_001__A415"], idx["flip_360_001__A415_M"]
        ex = {
            "base_name": "flip_360_001__A415",
            "base_idx": ia,
            "base_shard": _shard(ia),
            "mirror_name": "flip_360_001__A415_M",
            "mirror_idx": ib,
            "mirror_shard": _shard(ib),
        }

    return {
        "n_clips": len(pc_names),
        "motion_names_sha256": actual_sha,
        "matches_official_fingerprint": (actual_sha == official_sha256) if official_sha256 else None,
        "n_real_mirror_pairs": len(pairs),
        "n_singletons": len(pc_names) - len(paired_indices),
        "same_initial_shard_pairs": same_shard,
        "split_across_shards_pairs": split_shard,
        "split_across_shards_pct": round(100.0 * split_shard / max(len(pairs), 1), 2),
        "half_covered_first_two_rounds_pairs": half_covered_r12,
        "flip_360_total_pairs": len(flip_pairs),
        "flip_360_split_pairs": flip_split,
        "example_split_pair": ex,
        "causality_note": (
            "Independent structural finding from DA_86s s2 flip_360* tracking distortion; "
            "existing training logs do not establish causality between sharding split and flip_360* failures. "
            "Fixed via name-based mirror-group sharding and swept_this_round masking in v3.1.1."
        ),
    }


def analyze_seed_per_clip(
    label: str,
    g1_path: Path | None,
    mjw_path: Path | None,
    ht_names: set[str],
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "label": label,
        "hardtail": {},
        "catalog_quantiles_scON": None,
        "paired_sim2sim": None,
    }
    g1_pc = None
    mjw_pc = None

    def _ht_stats(pc: dict[str, dict[str, Any]]) -> dict[str, Any]:
        keys = sorted(ht_names & set(pc.keys()))
        if not keys:
            return {}
        rets = np.array([float(pc[k]["norm_return"]) for k in keys], dtype=np.float64)
        mps = np.array([float(pc[k]["mean_mpjpe_mm"]) for k in keys], dtype=np.float64)
        fails = int(sum(1 for k in keys if pc[k].get("failed")))
        str_np = int(sum(1 for k in keys if not pc[k].get("strict_success")))
        q_grid = np.linspace(0.0, 1.0, 201)
        q_vals = np.quantile(rets, q_grid)
        return {
            "n_clips": len(keys),
            "n_manifest_total": len(ht_names),
            "norm_return_mean": round(float(rets.mean()), 6),
            "n_failed": fails,
            "n_strict_nonpass": str_np,
            "success_rate_pct": round(100.0 * (len(keys) - fails) / len(keys), 4),
            "strict_success_rate_pct": round(100.0 * (len(keys) - str_np) / len(keys), 4),
            "E_mpjpe_mm": round(float(mps.mean()), 3),
            "ret_min": round(float(rets.min()), 6),
            "ret_p1": round(float(np.quantile(rets, 0.01)), 6),
            "ret_p5": round(float(np.quantile(rets, 0.05)), 6),
            "ret_p10": round(float(np.quantile(rets, 0.10)), 6),
            "ret_median": round(float(np.quantile(rets, 0.50)), 6),
            "ret_p90": round(float(np.quantile(rets, 0.90)), 6),
            "cdf_x": [round(float(v), 5) for v in q_vals],
            "cdf_y": [round(float(v), 4) for v in q_grid],
        }

    if g1_path and g1_path.is_file():
        d = load_json_any(g1_path)
        if d and isinstance(d.get("per_clip"), dict) and len(d["per_clip"]) > 1000:
            g1_pc = d["per_clip"]
            res["hardtail"]["g1cuda_129k"] = _ht_stats(g1_pc)

    if mjw_path and mjw_path.is_file():
        d = load_json_any(mjw_path)
        if d and isinstance(d.get("per_clip"), dict) and len(d["per_clip"]) > 1000:
            mjw_pc = d["per_clip"]
            res["hardtail"]["mjwarp_scON"] = _ht_stats(mjw_pc)
            all_rets = np.fromiter(
                (float(v["norm_return"]) for v in mjw_pc.values()),
                dtype=np.float64,
                count=len(mjw_pc),
            )
            q_vals = np.quantile(all_rets, [q for _, q in Q_FINE_SPEC])
            res["catalog_quantiles_scON"] = {
                "n_clips": len(mjw_pc),
                "ret_min": round(float(all_rets.min()), 6),
                **{k: round(float(v), 6) for (k, _), v in zip(Q_FINE_SPEC, q_vals)},
            }

    if g1_pc and mjw_pc:
        common = sorted(set(g1_pc.keys()) & set(mjw_pc.keys()))
        if common:
            r_g1 = np.array([float(g1_pc[k]["norm_return"]) for k in common], dtype=np.float64)
            r_mj = np.array([float(mjw_pc[k]["norm_return"]) for k in common], dtype=np.float64)
            m_g1 = np.array([float(g1_pc[k]["mean_mpjpe_mm"]) for k in common], dtype=np.float64)
            m_mj = np.array([float(mjw_pc[k]["mean_mpjpe_mm"]) for k in common], dtype=np.float64)
            f_g1 = np.array([bool(g1_pc[k].get("failed")) for k in common])
            f_mj = np.array([bool(mjw_pc[k].get("failed")) for k in common])
            dr = r_mj - r_g1
            dm = m_mj - m_g1
            corr = float(np.corrcoef(r_g1, r_mj)[0, 1])

            edges = np.linspace(-0.015, 0.015, 61)
            counts, _ = np.histogram(np.clip(dr, -0.015, 0.015), bins=edges)
            worst_idx = np.argsort(np.abs(dr))[::-1][:10]
            worst_div = [
                {
                    "name": common[int(i)],
                    "g1cuda_ret": round(float(r_g1[int(i)]), 5),
                    "mjwarp_scON_ret": round(float(r_mj[int(i)]), 5),
                    "delta_ret": round(float(dr[int(i)]), 5),
                    "g1cuda_failed": bool(f_g1[int(i)]),
                    "mjwarp_scON_failed": bool(f_mj[int(i)]),
                }
                for i in worst_idx
            ]
            res["paired_sim2sim"] = {
                "n_clips": len(common),
                "g1cuda_ret_mean": round(float(r_g1.mean()), 6),
                "mjwarp_scON_ret_mean": round(float(r_mj.mean()), 6),
                "delta_ret_mean": round(float(dr.mean()), 6),
                "delta_ret_std": round(float(dr.std(ddof=1)), 6),
                "mean_abs_delta_ret": round(float(np.abs(dr).mean()), 6),
                "delta_mpjpe_mm_mean": round(float(dm.mean()), 4),
                "pearson_r": round(corr, 6),
                "both_pass": int((~f_g1 & ~f_mj).sum()),
                "mjw_only_fail": int((~f_g1 & f_mj).sum()),
                "g1_only_fail": int((f_g1 & ~f_mj).sum()),
                "both_fail": int((f_g1 & f_mj).sum()),
                "pass_agreement_pct": round(100.0 * float((f_g1 == f_mj).mean()), 5),
                "hist_edges": [round(float(x), 5) for x in edges],
                "hist_counts": [int(c) for c in counts],
                "worst10_abs_delta": worst_div,
            }
    return res


def aggregate_per_clip_items(group_label: str, items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    out: dict[str, Any] = {
        "label": group_label,
        "n_items": len(items),
        "sd_convention": "sample_sd_ddof1",
        "hardtail": {},
        "catalog_quantiles_scON": None,
        "paired_sim2sim": None,
    }
    cqs = [it["catalog_quantiles_scON"] for it in items if it.get("catalog_quantiles_scON")]
    if cqs:
        qkeys = ["ret_min"] + [k for k, _ in Q_FINE_SPEC]
        cq_agg: dict[str, Any] = {"n_seeds": len(cqs), "n_clips": cqs[0]["n_clips"]}
        for qk in qkeys:
            vs = np.array([float(c[qk]) for c in cqs], dtype=np.float64)
            cq_agg[qk] = {
                "mean": round(float(vs.mean()), 6),
                "std": round(float(vs.std(ddof=1)), 6) if len(vs) > 1 else None,
            }
        out["catalog_quantiles_scON"] = cq_agg

    for suite in ("mjwarp_scON", "g1cuda_129k"):
        hts = [it["hardtail"][suite] for it in items if suite in it.get("hardtail", {}) and it["hardtail"][suite]]
        if not hts:
            continue
        def _ms(k: str) -> dict[str, Any]:
            vs = np.array([float(h[k]) for h in hts], dtype=np.float64)
            return {"mean": round(float(vs.mean()), 6), "std": round(float(vs.std(ddof=1)), 6) if len(vs) > 1 else None}
        cdf_xs = np.array([h["cdf_x"] for h in hts], dtype=np.float64)
        out["hardtail"][suite] = {
            "n_seeds": len(hts),
            "n_clips": hts[0]["n_clips"],
            "n_manifest_total": hts[0]["n_manifest_total"],
            "norm_return_mean": _ms("norm_return_mean")["mean"],
            "norm_return_std": _ms("norm_return_mean")["std"],
            "n_failed_mean": round(_ms("n_failed")["mean"], 3),
            "n_failed_std": round(_ms("n_failed")["std"], 3) if _ms("n_failed")["std"] is not None else None,
            "n_strict_nonpass_mean": round(_ms("n_strict_nonpass")["mean"], 3),
            "success_rate_pct": round(_ms("success_rate_pct")["mean"], 4),
            "strict_success_rate_pct": round(_ms("strict_success_rate_pct")["mean"], 4),
            "E_mpjpe_mm": round(_ms("E_mpjpe_mm")["mean"], 3),
            "ret_p1": round(_ms("ret_p1")["mean"], 6),
            "ret_p5": round(_ms("ret_p5")["mean"], 6),
            "ret_p10": round(_ms("ret_p10")["mean"], 6),
            "ret_median": round(_ms("ret_median")["mean"], 6),
            "ret_p90": round(_ms("ret_p90")["mean"], 6),
            "cdf_x": [round(float(v), 5) for v in cdf_xs.mean(axis=0)],
            "cdf_y": hts[0]["cdf_y"],
        }

    s2s_list = [it["paired_sim2sim"] for it in items if it.get("paired_sim2sim")]
    if s2s_list:
        def _sm(k: str) -> float:
            return float(np.mean([float(s[k]) for s in s2s_list]))
        counts_sum = np.sum([np.asarray(s["hist_counts"], dtype=np.int64) for s in s2s_list], axis=0)
        out["paired_sim2sim"] = {
            "n_seeds": len(s2s_list),
            "n_clips_per_seed": s2s_list[0]["n_clips"],
            "n_total_pairs": int(sum(s["n_clips"] for s in s2s_list)),
            "delta_ret_mean": round(_sm("delta_ret_mean"), 6),
            "delta_ret_std": round(_sm("delta_ret_std"), 6),
            "mean_abs_delta_ret": round(_sm("mean_abs_delta_ret"), 6),
            "delta_mpjpe_mm_mean": round(_sm("delta_mpjpe_mm_mean"), 4),
            "pearson_r": round(_sm("pearson_r"), 6),
            "pass_agreement_pct": round(_sm("pass_agreement_pct"), 5),
            "both_pass_total": int(sum(s["both_pass"] for s in s2s_list)),
            "mjw_only_fail_total": int(sum(s["mjw_only_fail"] for s in s2s_list)),
            "g1_only_fail_total": int(sum(s["g1_only_fail"] for s in s2s_list)),
            "both_fail_total": int(sum(s["both_fail"] for s in s2s_list)),
            "hist_edges": s2s_list[0]["hist_edges"],
            "hist_counts": [int(c) for c in counts_sum],
        }
    return out


def audit_group_failures(group_data: dict[str, Any], iter_key: int | None = None) -> dict[str, Any]:
    """Build conservative per-clip failure + strict_only breakdown for a scanned Stage-3 group."""
    if not group_data.get("present"):
        return {}
    fit = iter_key if iter_key is not None else group_data.get("final_iter")
    if fit is None:
        return {}
    out: dict[str, Any] = {"iter": fit, "taxonomy_note": "scON_only_fail_with_contact_detected denotes scON fail with scOFF pass and sc_steps>0; does not assert proven contact-force impulse causality.", "suites": {}}
    for suite in ("mjwarp_scON", "mjwarp_scOFF", "g1cuda_129k"):
        per_seed: dict[str, Any] = {}
        fam_cnt: Counter[str] = Counter()
        mode_cnt: Counter[str] = Counter()
        so_fam_cnt: Counter[str] = Counter()
        uniq_clips: set[str] = set()
        total_inst = 0
        total_str_np = 0
        total_str_only = 0
        n_seeds_seen = 0
        for skey, sdata in sorted(group_data.get("seeds", {}).items()):
            cd = sdata.get("ckpts", {}).get(fit)
            if not cd or suite not in cd.get("suites", {}):
                continue
            n_seeds_seen += 1
            fclips = cd.get("failed_clips", {}).get(suite, [])
            so_clips = cd.get("strict_only_clips", {}).get(suite, [])
            sc_counts = cd.get("strict_counts", {}).get(suite, {})
            scoff_names = (
                {str(c.get("name", "")) for c in cd.get("failed_clips", {}).get("mjwarp_scOFF", [])}
                if (suite == "mjwarp_scON" and "mjwarp_scOFF" in cd.get("suites", {}))
                else None
            )
            enriched = []
            for c in fclips:
                cname = str(c.get("name", ""))
                fam = clip_family(cname)
                mode = classify_failure_mode(c, is_sc_on=(suite == "mjwarp_scON"), scoff_failed_names=scoff_names)
                fam_cnt[fam] += 1
                mode_cnt[mode] += 1
                uniq_clips.add(cname)
                total_inst += 1
                enriched.append({
                    "clip_idx": c.get("clip_idx"),
                    "name": cname,
                    "family": fam,
                    "is_flip_360": cname.startswith("flip_360"),
                    "mode": mode,
                    "norm_return": c.get("norm_return"),
                    "steps": c.get("steps"),
                    "clip_len": c.get("clip_len"),
                    "mean_mpjpe_mm": c.get("mean_mpjpe_mm"),
                    "ori_bad_steps": c.get("ori_bad_steps"),
                    "sc_steps": c.get("sc_steps"),
                })
            for sc_r in so_clips:
                so_fam_cnt[sc_r["family"]] += 1
            n_str_np_seed = int(sc_counts.get("n_strict_nonpass", len(enriched) + len(so_clips)))
            n_str_only_seed = int(sc_counts.get("n_strict_only", len(so_clips)))
            total_str_np += n_str_np_seed
            total_str_only += n_str_only_seed
            per_seed[skey] = {
                "n_failed": len(enriched),
                "n_strict_nonpass": n_str_np_seed,
                "n_strict_only": n_str_only_seed,
                "clips": enriched,
                "strict_only_clips": so_clips,
            }
        if n_seeds_seen > 0:
            out["suites"][suite] = {
                "n_seeds": n_seeds_seen,
                "total_failed_instances": total_inst,
                "mean_failed_per_seed": round(total_inst / n_seeds_seen, 3),
                "total_strict_nonpass_instances": total_str_np,
                "mean_strict_nonpass_per_seed": round(total_str_np / n_seeds_seen, 3),
                "total_strict_only_instances": total_str_only,
                "unique_failed_clips": len(uniq_clips),
                "top_families": fam_cnt.most_common(12),
                "top_strict_only_families": so_fam_cnt.most_common(12),
                "failure_modes": dict(mode_cnt),
                "per_seed": per_seed,
            }
    return out


def discover_v31_seed_dirs(stage3_root: Path) -> list[Path]:
    if not stage3_root.is_dir():
        return []
    for base in (stage3_root / "evals", stage3_root):
        if not base.is_dir():
            continue
        found = sorted(
            d for d in base.iterdir()
            if d.is_dir() and re.search(r"_s\d+$", d.name) and d.name not in ("meta", "logs") and d.name not in SUITE_DIR_NAMES
        )
        if found:
            return found
    return []


def audit_da_tiers(da_evals_dir: Path, ht_names: set[str]) -> tuple[dict[str, Any], dict[str, Any], list[str] | None]:
    """Audit Dedicated-Anneal formal n=3 tiers, including strict_only, flip_360* subset, and catalog key order."""
    out: dict[str, Any] = {}
    flip_summary: dict[str, Any] = {}
    catalog_names: list[str] | None = None
    if not da_evals_dir.is_dir():
        return out, flip_summary, catalog_names
    audit_suites = ("mjwarp_scON", "mjwarp_scOFF", "g1cuda_129k")

    tier_map: dict[str, dict[str, dict[str, Path]]] = defaultdict(lambda: defaultdict(dict))
    for sname in audit_suites:
        sdir = da_evals_dir / sname
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*")):
            if not (p.is_file() and _is_json_artifact(p)):
                continue
            stem = _strip_json_ext(p.name)
            m = re.match(r"^(DA_\d+s)_s(\d+)(?:__|$|_)", stem)
            if not m:
                continue
            tier, skey = m.group(1), f"s{int(m.group(2))}"
            tier_map[tier][skey][sname] = p

    for tier in sorted(tier_map.keys()):
        seeds_dict = tier_map[tier]
        fake_group: dict[str, Any] = {"present": True, "final_iter": 0, "seeds": {}}
        per_seed_pc: dict[str, Any] = {}
        items: list[dict[str, Any]] = []
        tier_flips: dict[str, dict[str, Any]] = defaultdict(dict)
        for skey in sorted(seeds_dict.keys()):
            s_paths = seeds_dict[skey]
            suites_meta, failed_lists, so_lists, sc_counts_map, pc_paths = {}, {}, {}, {}, {}
            for sname, p in s_paths.items():
                d = load_json_any(p)
                if not d or "norm_return" not in d:
                    continue
                suites_meta[sname] = {"norm_return": d["norm_return"], "n_failed": d.get("n_failed", 0)}
                sc_counts_map[sname] = extract_strict_summary_counts(d)
                if isinstance(d.get("failed_clips"), list):
                    failed_lists[sname] = d["failed_clips"]
                if isinstance(d.get("per_clip"), dict) and len(d["per_clip"]) > 1000:
                    pc_paths[sname] = p
                    pc = d["per_clip"]
                    if catalog_names is None:
                        catalog_names = list(pc.keys())
                    so_lists[sname] = extract_strict_only_records(pc)
                    tier_flips[skey][sname] = analyze_flip360_subset(pc)
            if suites_meta:
                fake_group["seeds"][skey] = {
                    "ckpts": {
                        0: {
                            "suites": suites_meta,
                            "failed_clips": failed_lists,
                            "strict_only_clips": so_lists,
                            "strict_counts": sc_counts_map,
                            "per_clip_paths": pc_paths,
                        }
                    }
                }
            if pc_paths:
                it_res = analyze_seed_per_clip(
                    f"MimicDuo v3.1 {tier} (5090) {skey}",
                    pc_paths.get("g1cuda_129k"),
                    pc_paths.get("mjwarp_scON"),
                    ht_names,
                )
                per_seed_pc[f"rtx5090_{tier}_{skey}"] = it_res
                items.append(it_res)
        f_sum = audit_group_failures(fake_group, 0)
        f_sum["present"] = bool(f_sum.get("suites"))
        if tier_flips:
            flip_summary[tier] = dict(tier_flips)
        if items or f_sum.get("present"):
            out[tier] = {
                "tier": tier,
                "per_clip_seeds": len(items),
                "group_per_clip": aggregate_per_clip_items(f"MimicDuo v3.1 {tier} (5090)", items),
                "per_seed": per_seed_pc,
                "failures": f_sum,
            }
    return out, flip_summary, catalog_names


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone MimicDuo v3.1 per-clip, strict-only, flip_360* & sharding audit")
    ap.add_argument("--evals-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/evals/stage3_solo5090"))
    ap.add_argument("--da-evals-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/evals/stage3_solo5090_da"))
    ap.add_argument("--stage3-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/stage3_solo5090"))
    ap.add_argument("--release-clean-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_release_clean"))
    ap.add_argument("--xmv6-solo-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_tier1_sidebranch_stage/evals_5090_solo"))
    ap.add_argument("--out", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/v31_release_staging/data/v31_per_clip_failure_audit.json"))
    ap.add_argument("--out-strict", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/v31_release_staging/data/v31_strict_and_family_audit.json"))
    args = ap.parse_args()

    ht_manifest = load_json_any(args.release_clean_dir / "results/hardtail_regression_manifest.json") or {}
    ht_names = set(ht_manifest.get("clip_names", []))
    fp_doc = load_json_any(args.release_clean_dir / "results/bones_seed_129514_fingerprint.json") or {}
    official_sha = fp_doc.get("motion_names_sha256")
    v3_audit_ref = load_json_any(args.release_clean_dir / "docs/per_clip_failure_audit.json") or {}

    discovered = discover_eval_files(args.evals_dir, args.stage3_dir)

    audit_suites = ("mjwarp_scON", "mjwarp_scOFF", "g1cuda_129k")
    fake_group: dict[str, Any] = {"present": False, "seeds": {}, "final_iter": None}
    all_its: set[int] = set()
    pc_its: set[int] = set()
    anytime_strict_table: dict[str, Any] = {}
    anytime_flip360: dict[str, Any] = {}
    catalog_names: list[str] | None = None

    seeds_all = sorted({sk for su in audit_suites for sk in discovered.get(su, {}).keys()})
    for skey in seeds_all:
        ckpts: dict[int, Any] = {}
        its_seed = sorted({it for su in audit_suites for it in discovered.get(su, {}).get(skey, {}).keys()})
        for it in its_seed:
            suites, failed_lists, so_lists, sc_counts_map, pc_paths = {}, {}, {}, {}, {}
            for sname in audit_suites:
                cands = discovered.get(sname, {}).get(skey, {}).get(it, [])
                if not cands:
                    continue
                d, pc_p, fclips = load_eval_entry(cands)
                if d and "norm_return" in d:
                    suites[sname] = {"norm_return": d["norm_return"], "n_failed": d.get("n_failed", 0)}
                    sc_counts_map[sname] = extract_strict_summary_counts(d)
                    if fclips:
                        failed_lists[sname] = fclips
                    if pc_p is not None:
                        pc_paths[sname] = pc_p
                        pc = d["per_clip"]
                        if catalog_names is None:
                            catalog_names = list(pc.keys())
                        so_lists[sname] = extract_strict_only_records(pc)
                        if sname == "mjwarp_scON":
                            pc_its.add(it)
                            anytime_flip360.setdefault(str(it), {})[skey] = analyze_flip360_subset(pc)
            if suites:
                ckpts[it] = {
                    "suites": suites,
                    "failed_clips": failed_lists,
                    "strict_only_clips": so_lists,
                    "strict_counts": sc_counts_map,
                    "per_clip_paths": pc_paths,
                }
                all_its.add(it)
        if ckpts:
            fake_group["seeds"][skey] = {"ckpts": ckpts}
            fake_group["present"] = True

    # Build strict-summary table across ALL Anytime iterations (including 3950 & 15000 summary-only!)
    for it in sorted(all_its):
        row_s: dict[str, Any] = {}
        for sname in audit_suites:
            per_s = {}
            for skey in sorted(fake_group["seeds"].keys()):
                cd = fake_group["seeds"][skey]["ckpts"].get(it)
                if cd and sname in cd.get("strict_counts", {}):
                    per_s[skey] = cd["strict_counts"][sname]
            if per_s:
                row_s[sname] = {
                    "reg_failed_vals": [per_s[k]["n_failed"] for k in sorted(per_s)],
                    "strict_nonpass_vals": [per_s[k]["n_strict_nonpass"] for k in sorted(per_s)],
                    "strict_only_vals": [per_s[k]["n_strict_only"] for k in sorted(per_s)],
                    "source": per_s[sorted(per_s)[0]]["source"],
                }
        if row_s:
            anytime_strict_table[str(it)] = row_s

    per_seed_pc: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    by_iter_audits: dict[str, Any] = {}
    v31_failure_summary: dict[str, Any] = {"present": False, "seeds_audited": 0}
    primary_iter: int | None = None

    if all_its:
        primary_iter = max(pc_its) if pc_its else max(all_its)
        fake_group["final_iter"] = primary_iter

        audit_target_iters = sorted(pc_its | {primary_iter})
        for target_it in audit_target_iters:
            f_sum = audit_group_failures(fake_group, target_it)
            f_sum["present"] = bool(f_sum.get("suites"))
            it_per_seed: dict[str, Any] = {}
            it_items: list[dict[str, Any]] = []
            for skey, sdata in sorted(fake_group["seeds"].items()):
                cd = sdata["ckpts"].get(target_it)
                if not cd:
                    continue
                pcp = cd["per_clip_paths"]
                if pcp:
                    it_res = analyze_seed_per_clip(
                        f"MimicDuo v3.1 (5090, it={target_it}) {skey}",
                        pcp.get("g1cuda_129k"),
                        pcp.get("mjwarp_scON"),
                        ht_names,
                    )
                    it_per_seed[f"rtx5090_v31_{skey}"] = it_res
                    it_items.append(it_res)
            by_iter_audits[str(target_it)] = {
                "iter": target_it,
                "group_per_clip": aggregate_per_clip_items(f"MimicDuo v3.1 (5090, it={target_it})", it_items),
                "per_seed": it_per_seed,
                "failures": f_sum,
            }
            if target_it == primary_iter:
                v31_failure_summary = f_sum
                per_seed_pc = it_per_seed
                items = it_items

    grp_pc = aggregate_per_clip_items("MimicDuo v3.1 (5090)", items)
    da_tier_audits, da_flip360, da_cat_names = audit_da_tiers(args.da_evals_dir, ht_names)
    if catalog_names is None:
        catalog_names = da_cat_names

    # Reference XMimic-v6 strict & flip_360* check from solo 5090 per_clip JSONs
    xmv6_strict_and_flip: dict[str, Any] = {"per_seed_scON": {}, "reg_failed_vals": [], "strict_nonpass_vals": [], "strict_only_vals": []}
    for sid in (0, 1, 2):
        xp = args.xmv6_solo_dir / f"xmv6_bones1_s{sid}" / "it_001150" / "mjwarp_scON.json"
        xd = load_json_any(xp)
        if xd:
            sc_c = extract_strict_summary_counts(xd)
            xmv6_strict_and_flip["reg_failed_vals"].append(sc_c["n_failed"])
            xmv6_strict_and_flip["strict_nonpass_vals"].append(sc_c["n_strict_nonpass"])
            xmv6_strict_and_flip["strict_only_vals"].append(sc_c["n_strict_only"])
            if isinstance(xd.get("per_clip"), dict) and len(xd["per_clip"]) > 1000:
                xmv6_strict_and_flip["per_seed_scON"][f"s{sid}"] = {
                    **sc_c,
                    "flip_360": analyze_flip360_subset(xd["per_clip"]),
                }

    sharding_audit = audit_v31_sharding_bug(catalog_names, official_sha) if catalog_names else {}

    # Build compact commit-ready strict & family audit JSON
    da_strict_table: dict[str, Any] = {}
    for tier, tdoc in sorted(da_tier_audits.items()):
        t_row = {}
        for su, fsu in tdoc["failures"].get("suites", {}).items():
            ps = fsu["per_seed"]
            ks = sorted(ps.keys())
            t_row[su] = {
                "reg_failed_vals": [ps[k]["n_failed"] for k in ks],
                "strict_nonpass_vals": [ps[k]["n_strict_nonpass"] for k in ks],
                "strict_only_vals": [ps[k]["n_strict_only"] for k in ks],
                "top_strict_only_families": fsu.get("top_strict_only_families", [])[:8],
            }
        da_strict_table[tier] = t_row

    strict_family_doc = {
        "schema_version": "v3.1.1-strict-and-family-audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "taxonomy_note": (
            "Failure mode `scON_only_fail_with_contact_detected` indicates a clip failed under MuJoCo-Warp scON, "
            "passed under scOFF, and had sc_steps > 0; it does not assert an isolated contact-force impulse causal chain."
        ),
        "anytime_strict_counts_by_iter": anytime_strict_table,
        "da_strict_counts_by_tier": da_strict_table,
        "xmimic_v6_solo5090_strict_and_flip360": xmv6_strict_and_flip,
        "flip_360_audit": {
            "da_tiers": da_flip360,
            "anytime_by_iter_scON": anytime_flip360,
        },
        "v31_sharding_bug_audit": sharding_audit,
        "da_86s_detailed_strict_only": {
            su: {
                sk: sv.get("strict_only_clips", [])
                for sk, sv in da_tier_audits.get("DA_86s", {}).get("failures", {}).get("suites", {}).get(su, {}).get("per_seed", {}).items()
            }
            for su in ("mjwarp_scON", "mjwarp_scOFF", "g1cuda_129k")
        },
    }

    out_doc = {
        "schema_version": "v3.1.1-per-clip-audit",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evals_dir": str(args.evals_dir),
        "da_evals_dir": str(args.da_evals_dir),
        "v31_stage3_present": bool(items) or bool(v31_failure_summary.get("present")),
        "primary_audit_iter": primary_iter,
        "v31_solo5090_group_per_clip": grp_pc,
        "v31_solo5090_per_seed": per_seed_pc,
        "v31_solo5090_failures": v31_failure_summary,
        "v31_solo5090_by_iter_audits": by_iter_audits,
        "v31_da_solo5090_by_tier_audits": da_tier_audits,
        "v31_sharding_bug_audit": sharding_audit,
        "reference_failures_from_v30_release": {
            k: v3_audit_ref[k]
            for k in ("rtx5090_v3_stage3", "rtx5090_v2_stage3", "rtx5090_solo_xmv6")
            if k in v3_audit_ref
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    args.out_strict.parent.mkdir(parents=True, exist_ok=True)
    args.out_strict.write_text(json.dumps(strict_family_doc, indent=2), encoding="utf-8")
    da_pc_tiers = [f"{k}({v['per_clip_seeds']})" for k, v in sorted(da_tier_audits.items()) if v["per_clip_seeds"] > 0]
    print(
        f"[v31-audit] Wrote {args.out} & {args.out_strict} "
        f"(primary_iter={primary_iter}, per_clip_seeds={len(items)}, da_per_clip={da_pc_tiers}, "
        f"sharding_split={sharding_audit.get('split_across_shards_pairs')}/{sharding_audit.get('n_real_mirror_pairs')})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
