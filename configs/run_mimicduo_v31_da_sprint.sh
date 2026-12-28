#!/usr/bin/env bash
# Frozen Dedicated-Anneal Sprint Family: MimicDuo v3.1-DA (Standard S2R Deployable, Zero-WM, dt=0.005x4, 129,514 clips)
# Note: Published v3.1-DA weights were produced at commit 6290208. v3.1.1+ preserves the exact frozen recipe flags
# while enforcing 100% BONES_PT / MMAP_DIR equivalence and strict Tier-1/cache order-fingerprint validation.
#
# Equivalent Entry Points (both require validated TIER1_TABLES unless ALLOW_NO_TIER1=1):
#   1. Zero-copy mmap fast cache:
#        BUDGET=80 MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=... SEED=0 bash configs/run_mimicduo_v31_da_sprint.sh
#   2. Direct compact .pt:
#        BUDGET=80 BONES_PT=/path/to/bones_seed_129514_compact.pt TIER1_TABLES=/path/to/bones_seed_129514_tier1_tables.pt \
#        OUT_DIR=... SEED=0 bash configs/run_mimicduo_v31_da_sprint.sh
#   3. Explicit no-Tier-1 ablation:
#        ALLOW_NO_TIER1=1 BUDGET=80 BONES_PT=... OUT_DIR=... SEED=0 bash configs/run_mimicduo_v31_da_sprint.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BONES_PT="${BONES_PT:-}"
MMAP_DIR="${MMAP_DIR:-}"
TIER1_TABLES="${TIER1_TABLES:-}"
ALLOW_NO_TIER1="${ALLOW_NO_TIER1:-0}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR=/path/to/run_dir}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda:0}"
BUDGET="${BUDGET:-86}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/mimicduo_triton_v31}"

case "$BUDGET" in
  60)
    T=2950; SW=2050; EX_START=1800; EX_EV=1800; EX_EV2=1800
    S2_START=2100; S2_RAMP=850; EMA_STR=1600; FAIL_ST=1800; RP_ST=1800; RP_RAMP=2000
    EMA_MID=0.015; EMA_END=0.015; EMA_MS=2200; EMA_ES=2950; EMA_RS=2200
    ;;
  70)
    T=3400; SW=2150; EX_START=1900; EX_EV=1800; EX_EV2=1800
    S2_START=2400; S2_RAMP=1000; EMA_STR=1700; FAIL_ST=1900; RP_ST=1900; RP_RAMP=2200
    EMA_MID=0.012; EMA_END=0.012; EMA_MS=2550; EMA_ES=3400; EMA_RS=2550
    ;;
  80)
    T=3750; SW=2200; EX_START=1800; EX_EV=1800; EX_EV2=1200
    S2_START=2600; S2_RAMP=1150; EMA_STR=1700; FAIL_ST=1800; RP_ST=1900; RP_RAMP=2400
    EMA_MID=0.012; EMA_END=0.012; EMA_MS=2800; EMA_ES=3750; EMA_RS=2800
    ;;
  86)
    T=4000; SW=2300; EX_START=1800; EX_EV=1800; EX_EV2=1300
    S2_START=2700; S2_RAMP=1200; EMA_STR=1800; FAIL_ST=2000; RP_ST=2000; RP_RAMP=2500
    EMA_MID=0.012; EMA_END=0.012; EMA_MS=3000; EMA_ES=4000; EMA_RS=3000
    ;;
  90)
    T=4180; SW=2300; EX_START=1850; EX_EV=1800; EX_EV2=1350
    S2_START=2800; S2_RAMP=1200; EMA_STR=1800; FAIL_ST=2000; RP_ST=2000; RP_RAMP=2500
    EMA_MID=0.012; EMA_END=0.012; EMA_MS=3150; EMA_ES=4180; EMA_RS=3150
    ;;
  *)
    echo "Unsupported BUDGET=$BUDGET (expected 60|70|80|86|90)" >&2
    exit 1
    ;;
esac

DATA_ARGS=()
ACTIVE_MMAP_DIR=""
if [[ -n "$MMAP_DIR" ]]; then
  ACTIVE_MMAP_DIR="$MMAP_DIR"
  DATA_ARGS=(--bones-mmap-dir "$MMAP_DIR")
elif [[ -n "$BONES_PT" ]]; then
  DATA_ARGS=(--bones-pt "$BONES_PT")
elif [[ -d /dev/shm/mimicduo_bones_v31_cache ]]; then
  ACTIVE_MMAP_DIR="/dev/shm/mimicduo_bones_v31_cache"
  DATA_ARGS=(--bones-mmap-dir "$ACTIVE_MMAP_DIR")
else
  echo "ERROR: Set either MMAP_DIR=/path/to/bones_mmap_cache or BONES_PT=/path/to/bones_seed_129514_compact.pt" >&2
  exit 2
fi

TIER1_ARGS=()
if [[ "$ALLOW_NO_TIER1" == "1" ]]; then
  echo "[mimicduo-v3.1-da] WARNING: ALLOW_NO_TIER1=1 set (explicit no-Tier-1 ablation; disabling risky moments & rare postures sampling)" >&2
  TIER1_ARGS=(
    --tier1-moments-share 0.0
    --tier1-moments-late-share 0.0
    --tier1-postures-share 0.0
    --tier1-postures-late-share 0.0
  )
else
  if [[ -z "$TIER1_TABLES" && -n "$ACTIVE_MMAP_DIR" && -f "$ACTIVE_MMAP_DIR/tier1_tables.pt" ]]; then
    TIER1_TABLES="$ACTIVE_MMAP_DIR/tier1_tables.pt"
  fi
  if [[ -z "$TIER1_TABLES" ]]; then
    echo "ERROR: TIER1_TABLES is required for exact MimicDuo v3.1-DA parity across both BONES_PT and MMAP_DIR entry points." >&2
    echo "       Pass TIER1_TABLES=/path/to/bones_seed_129514_tier1_tables.pt (built via scripts/build_tier1_tables_from_xmimic.py)," >&2
    echo "       or set ALLOW_NO_TIER1=1 for an explicit no-Tier-1 ablation." >&2
    exit 2
  fi
  if [[ ! -f "$TIER1_TABLES" ]]; then
    echo "ERROR: TIER1_TABLES file not found: $TIER1_TABLES" >&2
    exit 2
  fi
  TIER1_ARGS=(
    --tier1-tables "$TIER1_TABLES"
    --tier1-moments-share 0.30
    --tier1-moments-late-share 0.20
    --tier1-postures-share 0.15
    --tier1-postures-late-share 0.10
    --tier1-stage2-scale 1.0
  )
fi

CKPT_ITERS="${CKPT_ITERS:-$T}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${TRITON_CACHE_DIR}_inductor}"
export MIMICDUO_PROCESS_START_EPOCH="${MIMICDUO_PROCESS_START_EPOCH:-$(date +%s.%N)}"

mkdir -p "$OUT_DIR"
cd "$ROOT"

exec "$PYTHON" -m gsac.sapo_train \
  --out "$OUT_DIR" \
  --seed "$SEED" \
  --device "$DEVICE" \
  "${DATA_ARGS[@]}" \
  "${TIER1_ARGS[@]}" \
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
  --num-envs 2048 \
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
  --sc-leg-margin 0.036 \
  --sc-project-soft-limits \
  --sc-soft-limit-ratio 0.9 \
  --sc-leg-weight 0.78 \
  --sc-body-weight 0.102 \
  --oracle-branch-frac 0.35 \
  --oracle-hard-frac 0.5 \
  --oracle-hard-frac-end 0.65 \
  --reset-sampling failure_curriculum \
  --fail-reset 0.25 \
  --def-share 0.75 \
  --review-share 0.15 \
  --review-share-end 0.30 \
  --reverse-share 0.05 \
  --reverse-share-end 0.10 \
  --review-capacity 4096 \
  --stage2-real-falls-only \
  --real-fall-fallback-top-k 2048 \
  --exam-width 16384 \
  --exam-incremental \
  --exam-near-thresh 0.35 \
  --exam-rot-period 8 \
  --exam-first-frac 0.25 \
  --exam-start-iter "$EX_START" \
  --exam-every-iters "$EX_EV" \
  --exam-every-iters-stage2 "$EX_EV2" \
  --frontier-share 0.25 \
  --frontier-share-end 0.45 \
  --frontier-win-frames 50 \
  --hard-floor-q 0.001 \
  --ema-stream-frac 0.25 \
  --ema-stream-width 2048 \
  --ema-stream-steps 2 \
  --ema-stream-burn-in 150 \
  --ema-stream-start-iter "$EMA_STR" \
  --actor-fail-start-iter "$FAIL_ST" \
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
  --critic-hidden 384 \
  --v-batch-size 4096 \
  --v-buf-iters 2 \
  --tau 0.05 \
  --critic-dist hlg \
  --num-atoms 32 \
  --v-updates 3 \
  --early-v-updates 2 \
  --horizon 12 \
  --stage2-horizon 24 \
  --stage2-switch-iter "$SW" \
  --actor-fail-penalty 0.75 \
  --actor-fail-tau-z 0.015 \
  --actor-fail-tau-g 0.03 \
  --actor-pi-body \
  --pi-skip 3 \
  --pi-muon-in \
  --pi-white 0.2 \
  --pi-white-every 10 \
  --pi-white-in-only \
  --actor-wd 0.0 \
  --no-actor-wd-head \
  --stage2-start-iter "$S2_START" \
  --stage2-ramp-iters "$S2_RAMP" \
  --stage2-real-falls-thresh 200 \
  --actor-ema-tau "$EMA_END" \
  --ema-tau-start 0.20 \
  --ema-tau-mid "$EMA_MID" \
  --ema-mid-steps "$EMA_MS" \
  --ema-end-steps "$EMA_ES" \
  --ema-ramp-steps "$EMA_RS" \
  --lr-actor 1.65e-3 \
  --lr-actor-mid 0 \
  --lr-actor-end 2.0e-5 \
  --lr-critic 1.50e-3 \
  --lr-critic-mid 0 \
  --lr-critic-end 3.0e-5 \
  --lr-mid-iters 0 \
  --lr-decay-start 0 \
  --lr-decay-iters "$T" \
  --temp-lr-decay-iters 35000 \
  --reset-push 0.25 \
  --reset-push-size 1.6 \
  --reset-push-no-start \
  --reset-push-start-iter "$RP_ST" \
  --reset-push-init-scale 0.25 \
  --reset-push-ramp-iters "$RP_RAMP" \
  --iters "$T" \
  --max-wall-s 0 \
  --log-every 200 \
  --ckpt-every 0 \
  --ckpt-iters "$CKPT_ITERS" \
  "$@"
