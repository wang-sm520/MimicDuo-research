#!/usr/bin/env bash
# Frozen Champion MimicDuo v3.0 (100% Deployable Standard Sim2Real, Anytime 0-15.8m)
#
# Reproduces the exact Stage-3 MimicDuo v3 Champion on single-GPU Blackwell:
#   - RTX 5090 (default ITERS=35000): ~15.8 min E2E; ~1.40x faster than XMimic-v6 @ it_004700 (0 fails)
#   - RTX 6000D (ITERS=32500):        ~15.8 min E2E; ~1.42x faster than XMimic-v6 @ it_004700 (0 fails)
#
# Usage:
#   BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
#   TIER1_TABLES=/path/to/bones_seed_129514_tier1_tables.pt \
#   OUT_DIR=runs/mimicduo_v3_champ_s0 SEED=0 \
#   bash configs/run_mimicduo_v3_champ.sh
#
# To build TIER1_TABLES from an XMimic v6 store:
#   python3 scripts/build_tier1_tables_from_xmimic.py \
#     --xmimic-store /path/to/xmimic_store --bones-pt "$BONES_PT" --out data/bones_seed_129514_tier1_tables.pt
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BONES_PT="${BONES_PT:?Set BONES_PT=/path/to/bones_seed_paper_129514_compact.pt}"
TIER1_TABLES="${TIER1_TABLES:-}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/mimicduo_v3_champ_s${SEED:-0}}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda:0}"
ITERS="${ITERS:-35000}"
CKPT_ITERS="${CKPT_ITERS:-2800,3600,4300,4700,5400,6500,9000,15000,24000,${ITERS}}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MIMICDUO_PROCESS_START_EPOCH="${MIMICDUO_PROCESS_START_EPOCH:-$(date +%s.%N)}"
cd "$ROOT"

TIER1_ARGS=()
if [[ -n "$TIER1_TABLES" ]]; then
  TIER1_ARGS=(
    --tier1-tables "$TIER1_TABLES"
    --tier1-moments-share 0.30
    --tier1-moments-late-share 0.20
    --tier1-postures-share 0.15
    --tier1-postures-late-share 0.10
  )
fi

exec "$PYTHON" -m gsac.sapo_train \
  --out "$OUT_DIR" \
  --device "$DEVICE" \
  --seed "$SEED" \
  --bones-pt "$BONES_PT" \
  --clips all \
  --mode graph_overlap \
  --opt normuon \
  --muon-steps 3 \
  --actor-obs-mode deployable \
  --obs-hist 10 \
  --ori-mode full6d \
  --root-anchor-mode pelvis \
  --sym \
  --obs-norm \
  --goal-enc-dim 64 \
  --goal-enc-hidden 512,256 \
  --actor-hidden-dims 2048,1024,512,256 \
  --goal-offsets 0,1,2,3,8,16,28,44 \
  --actor-pi-body \
  --pi-skip 3 \
  --pi-muon-in \
  --pi-white 0.2 \
  --pi-white-every 10 \
  --pi-white-in-only \
  --actor-wd 0.0 \
  --no-actor-wd-head \
  --num-envs 2048 \
  --horizon 12 \
  --stage2-horizon 24 \
  --stage2-switch-iter 2000 \
  --lr-actor 1.1e-3 \
  --lr-actor-mid 3.1e-4 \
  --lr-actor-end 2e-5 \
  --lr-critic 1.2e-3 \
  --lr-critic-mid 4.5e-4 \
  --lr-critic-end 3e-5 \
  --lr-mid-iters 5300 \
  --lr-decay-iters "$ITERS" \
  --actor-ema-tau 0.004 \
  --ema-tau-start 0.15 \
  --ema-tau-mid 0.012 \
  --ema-mid-steps 4500 \
  --ema-end-steps 13000 \
  --ema-ramp-steps 5500 \
  --g1-model "$ROOT/baked/g1_supermimic.bin" \
  --g1-dt 0.005 \
  --g1-substeps 4 \
  --g1-max-iters 12 \
  --train-floor-friction 0.3 \
  --clean-env-share 0.0 \
  --residual-action \
  --use-mberr \
  --use-carried-states \
  --sc-bin "$ROOT/baked/g1_capsules_sm.bin" \
  --sc-body-floor 0.0015 \
  --sc-body-margin 0.008 \
  --sc-body-weight 0.102 \
  --sc-leg-margin 0.036 \
  --sc-leg-weight 0.78 \
  --sc-project-soft-limits \
  --sc-soft-limit-ratio 0.9 \
  --oracle-branch-frac 0.35 \
  --oracle-hard-frac 0.5 \
  --oracle-hard-frac-end 0.65 \
  --reset-sampling failure_curriculum \
  --fail-reset 0.25 \
  --def-share 0.75 \
  --review-capacity 4096 \
  --review-share 0.15 \
  --review-share-end 0.30 \
  --reverse-share 0.05 \
  --reverse-share-end 0.10 \
  --stage2-real-falls-only \
  --stage2-real-falls-thresh 200 \
  --real-fall-fallback-top-k 2048 \
  --stage2-start-frac 0.55 \
  --stage2-ramp-frac 0.2 \
  --stage2-start-iter 3600 \
  --stage2-ramp-iters 1400 \
  --exam-start-iter 2000 \
  --exam-every-iters 1800 \
  --exam-every-iters-stage2 1000 \
  --exam-width 16384 \
  --exam-incremental \
  --exam-near-thresh 0.35 \
  --exam-rot-period 8 \
  --frontier-share 0.25 \
  --frontier-share-end 0.45 \
  --frontier-win-frames 50 \
  --hard-floor-q 0.001 \
  --ema-stream-frac 0.25 \
  --ema-stream-width 2048 \
  --ema-stream-steps 2 \
  --ema-stream-start-frac 0.35 \
  --ema-stream-start-iter 1800 \
  --ema-stream-burn-in 150 \
  --reset-push 0.25 \
  --reset-push-size 1.6 \
  --reset-push-no-start \
  --reset-push-start-iter 2000 \
  --reset-push-ramp-iters 2500 \
  --reset-push-init-scale 0.25 \
  --w-action-rate -0.10 \
  --w-action-acc 0.0 \
  --fresh-mode at_start_unaliased \
  --frame0-align-frac 0.35 \
  --mid-pa-jitter 0.35 \
  --mid-hist-from-ref \
  --action-head-beta 1.0 \
  --v-bound \
  --zero-init-critic-head \
  --save-critic-in-wall-ckpt \
  --critic-dist hlg \
  --num-atoms 32 \
  --hlg-sigma-ratio 0.75 \
  --critic-hidden 384 \
  --v-updates 3 \
  --v-batch-size 4096 \
  --v-buf-iters 2 \
  --tau 0.05 \
  --actor-fail-penalty 0.75 \
  --actor-fail-start-frac 0.50 \
  --actor-fail-start-iter 2000 \
  --actor-fail-tau-z 0.015 \
  --actor-fail-tau-g 0.03 \
  --iters "$ITERS" \
  --max-wall-s 0 \
  --ckpt-iters "$CKPT_ITERS" \
  --log-every 200 \
  "${TIER1_ARGS[@]}" \
  "$@"
