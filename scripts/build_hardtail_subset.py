#!/usr/bin/env python3
"""Build permanent, deterministic Hard-Tail Regression Benchmark for BONES-SEED.

Eliminates the `bones2048` evaluation blind spot (0/26 `flip_360` clips and <5% of
known hard-tail failures) by constructing a compact `.pt` library with the exact schema
of `boneseed_compact.pt`:
    {"ref": float16 [T_total, 71], "names": list[str], "starts": list[int], "lengths": list[int]}

Directly usable with:
    scripts/eval_bones_unified.py --method symsapo --ckpt <ckpt> \\
        --motion-pt results/hardtail_regression_bones.pt

Categories included (100% deduplicated, deterministic ordering by original BONES-SEED index,
and closed under sagittal mirror pairs `X <-> X_M`):
  1. `symsapo_v2_failed`         : 100% of clips failed in SymSAPO-v2 (native + v2, all 3 seeds)
  2. `symsapo_v1_failed`         : 100% of clips failed in SymSAPO-v1 (all 3 seeds)
  3. `official_anchors_failed`   : 100% of clips failed in MimicNow / BlinkMimic v2 / PartyMimic
                                   official anchors + MimicNow 60m/15m + G1CUDA 129k failures
  4. `other_eval_failed`         : 100% of clips failed in any remaining eval_unified /
                                   v2_ablation_eval / v3_pilot_eval BONES-SEED runs
  5. `flip_360_all`              : 100% of ALL `flip_360` clips in BONES-SEED (26 clips)
  6. `kneeling_stop_all`         : 100% of ALL `kneeling_stop_*` clips in BONES-SEED (396 clips)
  7. `on_all_fours_all`          : 100% of ALL `*on_all_fours*` clips in BONES-SEED (382 clips)
  8. `mohak_all`                 : 100% of ALL `mohak*` clips in BONES-SEED (1,276 clips)
  9. `acrobatic_anchor_families` : 100% of small extreme-acrobatic failure families
                                   (`inchworm*`, `spider_crawl*`, `fetal_position*`,
                                   `hook_jump_off_wall*`, `vault_over*`, `flip_180*`,
                                   `burpee*`, `side_roll*`)
  10. `mirror_closure`           : Sagittal mirror partner of any selected clip (if not already in)
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BONES_PT = Path("/home/user/ws/locomotion/mbrl/Uni-SuperMimic/data/library/boneseed_compact.pt")
DEFAULT_EVAL_ROOTS = (
    GSAC_ROOT / "results" / "eval_unified",
    GSAC_ROOT / "results" / "v2_ablation_eval",
    GSAC_ROOT / "results" / "v3_pilot_eval",
)
DEFAULT_OUT_PT = GSAC_ROOT / "results" / "hardtail_regression_bones.pt"
DEFAULT_OUT_MANIFEST = GSAC_ROOT / "results" / "hardtail_regression_manifest.json"

ACROBATIC_PATTERNS = (
    "inchworm",
    "spider_crawl",
    "fetal_position",
    "hook_jump_off_wall",
    "vault_over",
    "flip_180",
    "burpee",
    "side_roll",
)


def _bones2048_name_set(names: list[str], lengths: list[int]) -> set[str]:
    """Exact replica of `eval_bones_unified.py::_stratified_subset_indices(lengths, 2048)`."""
    n = len(lengths)
    subset = min(2048, n)
    order = np.argsort(np.asarray(lengths, dtype=np.int64), kind="stable")
    pos = np.floor((np.arange(subset, dtype=np.float64) + 0.5) * n / subset).astype(np.int64)
    pos = np.clip(pos, 0, n - 1)
    return {names[int(i)] for i in order[pos]}


def _classify_eval_source(path_str: str) -> str:
    p = path_str.replace("\\", "/")
    if "symsapo_v2_native" in p or "symsapo_v2_s" in p:
        return "symsapo_v2_failed"
    if "symsapo_s" in p:
        return "symsapo_v1_failed"
    if (
        "blinkmimic2" in p
        or "mimicnow_official" in p
        or "mimicnow_60m" in p
        or "mimicnow_15m" in p
        or "g1cuda_full129k_mimicnow" in p
        or "partymimic_official" in p
        or "partymimic_s" in p
    ):
        return "official_anchors_failed"
    return "other_eval_failed"


def _scan_eval_failures(
    eval_roots: tuple[Path, ...],
    valid_bones_names: set[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]], int]:
    """Scan all BONES-SEED eval JSONs for failed / strict-failed clips."""
    by_cat: dict[str, set[str]] = collections.defaultdict(set)
    by_subsource: dict[str, set[str]] = collections.defaultdict(set)
    n_files = 0

    for root in eval_roots:
        if not root.exists():
            continue
        for p_str in sorted(glob.glob(str(root / "**" / "*.json"), recursive=True)):
            # Skip non-BONES OOD dataset JSONs
            base = Path(p_str).name.lower()
            if any(ood in base for ood in ("lafan1", "parkour16", "php5", "sim2sim")):
                continue
            try:
                with open(p_str, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            n_files += 1
            cat = _classify_eval_source(p_str)
            rel = str(Path(p_str).relative_to(root.parent))
            sub_tag = rel.split("/")[1] if len(rel.split("/")) > 2 else rel

            # Inspect per_clip if present, plus worst10/worst20/failed_clips_top50/strict_fail
            per_clip = data.get("per_clip")
            if isinstance(per_clip, dict):
                for nm, info in per_clip.items():
                    if nm in valid_bones_names and isinstance(info, dict):
                        if info.get("failed", False) or (info.get("strict_success") is False):
                            by_cat[cat].add(nm)
                            by_subsource[sub_tag].add(nm)

            for key in ("worst10_clips", "worst20_clips", "failed_clips_top50", "strict_fail_not_fall_top20"):
                items = data.get(key)
                if not isinstance(items, list):
                    continue
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    nm = it.get("name", "")
                    if nm not in valid_bones_names:
                        continue
                    if it.get("failed", False) or (it.get("strict_success") is False):
                        by_cat[cat].add(nm)
                        by_subsource[sub_tag].add(nm)

    return dict(by_cat), dict(by_subsource), n_files


def _mirror_name(name: str) -> str:
    return name[:-2] if name.endswith("_M") else f"{name}_M"


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def build_hardtail_subset(
    *,
    bones_pt: Path = DEFAULT_BONES_PT,
    out_pt: Path = DEFAULT_OUT_PT,
    out_manifest: Path = DEFAULT_OUT_MANIFEST,
    eval_roots: tuple[Path, ...] = DEFAULT_EVAL_ROOTS,
    include_full_families: bool = True,
    include_acrobatic_families: bool = True,
    mirror_closure: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not bones_pt.is_file():
        raise FileNotFoundError(f"BONES-SEED compact library not found: {bones_pt}")

    pack = torch.load(bones_pt, map_location="cpu", weights_only=True, mmap=True)
    ref = pack["ref"]
    names: list[str] = list(pack["names"])
    starts: list[int] = [int(x) for x in pack["starts"]]
    lengths: list[int] = [int(x) for x in pack["lengths"]]
    n_total = len(names)
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    valid_set = set(names)
    bones2048_set = _bones2048_name_set(names, lengths)

    # 1. Scan all eval failure JSONs
    eval_cats, eval_subsources, n_json_scanned = _scan_eval_failures(eval_roots, valid_set)

    categories: dict[str, set[str]] = {
        "symsapo_v2_failed": set(eval_cats.get("symsapo_v2_failed", set())),
        "symsapo_v1_failed": set(eval_cats.get("symsapo_v1_failed", set())),
        "official_anchors_failed": set(eval_cats.get("official_anchors_failed", set())),
        "other_eval_failed": set(eval_cats.get("other_eval_failed", set())),
        "flip_360_all": {nm for nm in names if "flip_360" in nm},
    }

    if include_full_families:
        categories["kneeling_stop_all"] = {nm for nm in names if nm.startswith("kneeling_stop_")}
        categories["on_all_fours_all"] = {nm for nm in names if "on_all_fours" in nm}
        categories["mohak_all"] = {nm for nm in names if nm.startswith("mohak")}
    else:
        categories["kneeling_stop_all"] = set()
        categories["on_all_fours_all"] = set()
        categories["mohak_all"] = set()

    if include_acrobatic_families:
        categories["acrobatic_anchor_families"] = {
            nm for nm in names if any(pat in nm for pat in ACROBATIC_PATTERNS)
        }
    else:
        categories["acrobatic_anchor_families"] = set()

    union_before_mirror = set().union(*categories.values())
    mirror_added: set[str] = set()
    if mirror_closure:
        for nm in union_before_mirror:
            m = _mirror_name(nm)
            if m in valid_set and m not in union_before_mirror:
                mirror_added.add(m)
    categories["mirror_closure"] = mirror_added

    selected_set = union_before_mirror | mirror_added
    # Deterministic ordering strictly by original BONES-SEED index
    selected_indices = sorted(name_to_idx[nm] for nm in selected_set)

    # Materialize compact .pt with identical schema to boneseed_compact.pt
    sub_names: list[str] = []
    sub_starts: list[int] = []
    sub_lengths: list[int] = []
    chunks: list[torch.Tensor] = []
    cursor = 0
    for orig_idx in selected_indices:
        s = starts[orig_idx]
        l = lengths[orig_idx]
        sub_names.append(names[orig_idx])
        sub_starts.append(cursor)
        sub_lengths.append(l)
        chunks.append(ref[s : s + l].clone())
        cursor += l

    sub_ref = torch.cat(chunks, dim=0).contiguous()
    assert sub_ref.dtype == ref.dtype and sub_ref.shape == (cursor, ref.shape[1])
    sub_pack = {
        "ref": sub_ref,
        "names": sub_names,
        "starts": sub_starts,
        "lengths": sub_lengths,
    }
    _atomic_save_torch(out_pt, sub_pack)

    # Build detailed manifest with per-category counts, bones2048 blind-spot stats, and provenance
    cat_summary: dict[str, dict[str, Any]] = {}
    for cname, cset in categories.items():
        in_2048 = len(cset & bones2048_set)
        cat_summary[cname] = {
            "count": len(cset),
            "in_bones2048": in_2048,
            "missed_by_bones2048": len(cset) - in_2048,
            "sample_clips": sorted(cset)[:8],
        }

    # Prefix family breakdown of final selected set
    prefix_counts: collections.Counter[str] = collections.Counter()
    for nm in sub_names:
        stem = nm.split("__")[0]
        pfx = stem.rsplit("_", 1)[0] if "_" in stem else stem
        prefix_counts[pfx] += 1

    # Provenance map: clip_name -> sorted list of categories
    clip_provenance: dict[str, list[str]] = {}
    for nm in sub_names:
        cats_for_nm = sorted(c for c, s in categories.items() if nm in s)
        clip_provenance[nm] = cats_for_nm

    subsource_counts = {k: len(v) for k, v in sorted(eval_subsources.items())}
    in_2048_total = len(selected_set & bones2048_set)
    len_arr = np.asarray(sub_lengths, dtype=np.int64)

    manifest: dict[str, Any] = {
        "source_bones_pt": str(bones_pt),
        "source_total_clips": n_total,
        "output_pt": str(out_pt),
        "output_size_mb": round(out_pt.stat().st_size / (1024.0 * 1024.0), 3),
        "n_clips": len(sub_names),
        "total_frames": int(cursor),
        "ref_dtype": str(sub_ref.dtype),
        "ref_shape": list(sub_ref.shape),
        "clip_len_min": int(len_arr.min()),
        "clip_len_median": int(np.median(len_arr)),
        "clip_len_p95": int(np.quantile(len_arr, 0.95)),
        "clip_len_max": int(len_arr.max()),
        "bones2048_overlap": {
            "in_bones2048": in_2048_total,
            "missed_by_bones2048": len(sub_names) - in_2048_total,
            "coverage_pct_in_bones2048": round(100.0 * in_2048_total / max(len(sub_names), 1), 3),
        },
        "eval_jsons_scanned": n_json_scanned,
        "eval_subsource_failed_counts": subsource_counts,
        "category_breakdown": cat_summary,
        "top30_prefix_families": prefix_counts.most_common(30),
        "build_s": round(time.perf_counter() - t0, 3),
        "clip_names": sub_names,
        "clip_provenance": clip_provenance,
    }
    _atomic_save_json(out_manifest, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build deterministic BONES-SEED Hard-Tail Regression Benchmark.")
    ap.add_argument("--bones-pt", type=Path, default=DEFAULT_BONES_PT)
    ap.add_argument("--out-pt", type=Path, default=DEFAULT_OUT_PT)
    ap.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--no-full-families", action="store_true", help="Exclude full kneeling_stop/on_all_fours/mohak families")
    ap.add_argument("--no-acrobatic-families", action="store_true")
    ap.add_argument("--no-mirror-closure", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    manifest = build_hardtail_subset(
        bones_pt=args.bones_pt,
        out_pt=args.out_pt,
        out_manifest=args.out_manifest,
        include_full_families=not args.no_full_families,
        include_acrobatic_families=not args.no_acrobatic_families,
        mirror_closure=not args.no_mirror_closure,
    )
    summary = {k: v for k, v in manifest.items() if k not in ("clip_names", "clip_provenance")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
