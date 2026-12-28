#!/usr/bin/env python3
"""Convert XMimic v6 `compact/moments.npy` + `compact/postures.npy` into GPU-ready CSR `.pt` tables
for MimicDuo Tier-1 #1 (`BonesFailureCurriculum --tier1-tables`).

Preserves exact clip alignment (verified against `bones_seed_paper_129514_compact.pt` clip count & names)
and exact XMimic v6 7-class risky moments + rare posture visit intervals.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

GSAC_ROOT = Path(__file__).resolve().parent.parent
if str(GSAC_ROOT) not in sys.path:
    sys.path.insert(0, str(GSAC_ROOT))

from nablamimic_pt.bones_motion import compute_names_sha256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xmimic-store", required=True, type=Path, help="Path to XMimic v6 store containing compact/{moments,postures}.npy")
    ap.add_argument("--bones-pt", type=Path, default=None, help="Optional compact .pt to verify exact clip count and name ordering")
    ap.add_argument("--out", required=True, type=Path, help="Output .pt file path")
    args = ap.parse_args()

    compact = args.xmimic_store / "compact"
    mom_np = np.load(compact / "moments.npy")
    post_np = np.load(compact / "postures.npy")
    meta = json.loads((compact / "meta.json").read_text())
    store_names = list(meta["names"])
    n_clips = len(store_names)

    if args.bones_pt is not None:
        bp = torch.load(args.bones_pt, map_location="cpu", weights_only=True, mmap=True)
        bp_names = list(bp["names"])
        if len(bp_names) != n_clips:
            raise ValueError(f"Clip count mismatch: xmimic store has {n_clips}, bones-pt has {len(bp_names)}")
        mism = sum(1 for a, b in zip(store_names, bp_names) if a != b)
        if mism > 0:
            raise ValueError(f"Clip name order mismatch on {mism} clips between {args.xmimic_store} and {args.bones_pt}")

    # moments.npy rows: (kind_1indexed [1..7], clip, first_step, last_step)
    assert mom_np.ndim == 2 and mom_np.shape[1] == 4, f"unexpected moments.npy shape {mom_np.shape}"
    mom_kind0 = mom_np[:, 0].astype(np.int64) - 1  # 0..6 (kind 3 = ON_FLOOR, kind 6 = starts_inside)
    assert mom_kind0.min() >= 0 and mom_kind0.max() <= 6, f"invalid moment kind range {mom_kind0.min()}..{mom_kind0.max()}"
    order_m = np.argsort(mom_kind0, kind="stable")
    mom_s = mom_np[order_m]
    mk = mom_kind0[order_m]

    mom_off = np.zeros((8,), dtype=np.int32)
    active_kinds = []
    for k in range(7):
        cnt = int((mk == k).sum())
        mom_off[k + 1] = mom_off[k] + cnt
        if cnt > 0:
            active_kinds.append(k)

    # postures.npy rows: (posture_id, clip, first_step, last_step)
    assert post_np.ndim == 2 and post_np.shape[1] == 4, f"unexpected postures.npy shape {post_np.shape}"
    uniq_p, inv_p = np.unique(post_np[:, 0], return_inverse=True)
    order_p = np.argsort(inv_p, kind="stable")
    post_s = post_np[order_p]
    pi = inv_p[order_p]
    n_postures = int(len(uniq_p))
    post_off = np.zeros((n_postures + 1,), dtype=np.int32)
    for p in range(n_postures):
        post_off[p + 1] = post_off[p] + int((pi == p).sum())

    names_sha = compute_names_sha256(store_names)
    payload = {
        "format": "mimicduo_tier1_tables_v1",
        "n_clips": int(n_clips),
        "names_sha256": names_sha,
        "names_sha256_format": "compact_json_v1",
        "mom_off": torch.from_numpy(mom_off),
        "mom_clip": torch.from_numpy(np.ascontiguousarray(mom_s[:, 1], dtype=np.int32)),
        "mom_first": torch.from_numpy(np.ascontiguousarray(mom_s[:, 2], dtype=np.int32)),
        "mom_last": torch.from_numpy(np.ascontiguousarray(mom_s[:, 3], dtype=np.int32)),
        "mom_active_kinds": torch.tensor(active_kinds, dtype=torch.int32),
        "post_off": torch.from_numpy(post_off),
        "post_clip": torch.from_numpy(np.ascontiguousarray(post_s[:, 1], dtype=np.int32)),
        "post_first": torch.from_numpy(np.ascontiguousarray(post_s[:, 2], dtype=np.int32)),
        "post_last": torch.from_numpy(np.ascontiguousarray(post_s[:, 3], dtype=np.int32)),
        "post_raw_ids": torch.from_numpy(np.ascontiguousarray(uniq_p, dtype=np.int32)),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(args.out)

    kind_counts = [int(mom_off[k + 1] - mom_off[k]) for k in range(7)]
    print(
        f"[build_tier1_tables] wrote {args.out}: n_clips={n_clips:,} "
        f"moments={len(mom_s):,} per_kind={kind_counts} active_kinds={active_kinds} "
        f"postures={n_postures} visits={len(post_s):,} names_sha256={names_sha[:12]}"
    )


if __name__ == "__main__":
    main()
