#!/usr/bin/env python3
"""Generate verified SHA-256 manifest for MimicDuo v3.1 checkpoints, telemetry, evals & Stage-4 release artifacts.

STRICT ISOLATION:
  - Scans strictly inside --v31-stage-dir (default: /home/user/ws/locomotion/mbrl/GSAC_v31_stage).
  - Never touches GSAC_release_clean/, GSAC_tier1_v2/, or GSAC_tier1_sidebranch_stage/.
  - Cross-verifies every Stage-3 checkpoint SHA-256 against durable fsync digests recorded in clock.jsonl / clock_s*.jsonl.
  - Emits data/v31_sha256_manifest.json and data/SHA256SUMS_v31.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scope_tag(path: Path) -> str:
    s = str(path)
    if "early90s" in s:
        return "v31_5090_early90s"
    if "stage3_solo5090" in s or "solo_n3_telemetry" in s:
        return "v31_5090_stage3"
    return "v31_other"


def collect_clock_digests(stage_dir: Path) -> dict[tuple[str, str, int], str]:
    digests: dict[tuple[str, str, int], str] = {}
    clk_files = sorted(set(stage_dir.rglob("clock.jsonl")) | set(stage_dir.rglob("clock_s*.jsonl")))
    for clk in clk_files:
        rn = clk.parent.parent.name if clk.parent.name == "meta" else clk.parent.name
        m_cs = re.match(r"^clock_s(\d+)\.jsonl$", clk.name)
        if m_cs:
            rn = f"mimicduo_v31_champ_s{m_cs.group(1)}"
        scope = _scope_tag(clk)
        for ln in clk.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            if ev.get("event") == "launch" and ev.get("arm"):
                rn = str(ev["arm"])
            elif ev.get("event") == "checkpoint" and "iteration" in ev and "sha256" in ev:
                digests[(scope, rn, int(ev["iteration"]))] = str(ev["sha256"])
    return digests


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate SHA-256 manifest for MimicDuo v3.1 release artifacts")
    ap.add_argument("--v31-stage-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/user/ws/locomotion/mbrl/GSAC_v31_stage/v31_release_staging"))
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any checkpoint SHA-256 mismatches clock.jsonl")
    args = ap.parse_args()

    stage = args.v31_stage_dir.resolve()
    out = args.out_dir.resolve()
    (out / "data").mkdir(parents=True, exist_ok=True)

    clk_digests = collect_clock_digests(stage)
    entries: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    mismatches: list[dict[str, Any]] = []
    verified_against_clock = 0

    def _add(p: Path, kind: str) -> None:
        nonlocal verified_against_clock
        if not p.is_file():
            return
        if p.name in ("v31_sha256_manifest.json", "SHA256SUMS_v31.txt"):
            return
        rp = str(p.resolve())
        if rp in seen_paths:
            return
        seen_paths.add(rp)
        digest = sha256_file(p)
        rel = str(p.relative_to(stage)) if str(p).startswith(str(stage)) else str(p)
        rec: dict[str, Any] = {
            "kind": kind,
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": digest,
        }
        if kind == "checkpoint":
            m = re.match(r"^(?:ckpt_|it_)(\d+)\.(?:pt|npz)$", p.name)
            rn = p.parent.parent.name if p.parent.name == "ckpt" else p.parent.name
            if m:
                it = int(m.group(1))
                exp = clk_digests.get((_scope_tag(p), rn, it))
                if exp is not None:
                    rec["clock_sha256_match"] = (exp == digest)
                    if exp == digest:
                        verified_against_clock += 1
                    else:
                        rec["clock_sha256_expected"] = exp
                        mismatches.append(rec)
        entries.append(rec)

    # 1. Stage-3 solo5090, early90s & Dedicated-Anneal checkpoints + telemetry
    for s3_dir in (
        stage / "stage3_solo5090",
        stage / "stage3_solo5090_early90s",
        stage / "stage3_solo5090_da",
        stage / "solo_n3_telemetry",
    ):
        if not s3_dir.is_dir():
            continue
        for p in sorted(s3_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix in (".pt", ".npz"):
                _add(p, "checkpoint")
            elif p.suffix in (".jsonl", ".csv", ".json") and not p.name.startswith("."):
                _add(p, "telemetry")

    # 2. Stage-3 Solo & Dedicated-Anneal eval artifacts (.json and .json.gz)
    evals_root = stage / "evals"
    if evals_root.is_dir():
        for sub_name in sorted(d.name for d in evals_root.iterdir() if d.is_dir()):
            if sub_name == "stage3_solo5090" or "da_" in sub_name or "dedicated_anneal" in sub_name or sub_name.startswith("stage3_"):
                for p in sorted((evals_root / sub_name).rglob("*")):
                    if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz")) and not p.name.startswith("."):
                        _add(p, "eval_artifact")

    # 3. Top-level KDA-v4, Solo n=3 & Dedicated-Anneal summaries
    for tp in sorted(stage.glob("*_summary.json")) + [stage / "kda4_abab_59_rtx5090_sm120.json"]:
        if tp.is_file():
            _add(tp, "benchmark_artifact")

    # 4. All v31_release_staging artifacts
    for sub in ("data", "docs", "figures", "scripts"):
        root = out / sub
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".png", ".md", ".py", ".csv"):
                _add(p, "release_artifact")

    manifest = {
        "schema_version": "v3.1-sha256-manifest",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v31_stage_dir": str(stage),
        "total_files": len(entries),
        "checkpoints_hashed": sum(1 for e in entries if e["kind"] == "checkpoint"),
        "eval_artifacts_hashed": sum(1 for e in entries if e["kind"] == "eval_artifact"),
        "telemetry_files_hashed": sum(1 for e in entries if e["kind"] == "telemetry"),
        "clock_digests_indexed": len(clk_digests),
        "clock_verified_matches": verified_against_clock,
        "clock_mismatches": len(mismatches),
        "entries": entries,
    }
    (out / "data" / "v31_sha256_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "data" / "SHA256SUMS_v31.txt").write_text(
        "\n".join(f"{e['sha256']}  {e['path']}" for e in entries) + "\n", encoding="utf-8"
    )
    print(
        f"[v31-sha256] Hashed {len(entries)} files ({manifest['checkpoints_hashed']} checkpoints, "
        f"{manifest['eval_artifacts_hashed']} evals, {manifest['telemetry_files_hashed']} telemetry, "
        f"{manifest['clock_digests_indexed']} clock digests indexed, "
        f"{verified_against_clock} clock matches, {len(mismatches)} mismatches)"
    )
    if mismatches and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
