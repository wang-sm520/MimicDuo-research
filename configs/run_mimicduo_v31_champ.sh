#!/usr/bin/env bash
# Frozen Champion: MimicDuo v3.1 Anytime (100% Deployable Standard S2R, Zero-WM, dt=0.005x4, 129,514 BONES-SEED clips)
# Solo RTX 5090 (sm_120):
#   - it=4,000 (~85.40s = 0.985x XMimic-v6): 0.96631 scON Ret, 0.67 fails, 67.63 mm gMPJPE, 0.32% SC, 0.7985 LAFAN1 OOD
#   - it=4,700 (~103.82s = 1.197x XMimic-v6): 5/5 Anytime Clean Sweep (0.96752 Ret, 0.67f, 17.55 mm MPJPE)
#   - it=35,000 (~15.32m): 0.97277 scON Ret, 0 / 1,165,626 fails across scON + scOFF + G1CUDA, 100.00000% Sim2Sim agreement
#
# Usage (recommended fast zero-copy mmap path — build cache once via scripts/prepare_v31_fast_cache.py):
#   MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/mimicduo_v31_champ_s0 SEED=0 \
#   bash configs/run_mimicduo_v31_champ.sh
#
# Usage (direct .pt fallback without mmap cache):
#   BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
#   TIER1_TABLES=/path/to/bones_seed_129514_tier1_tables.pt \
#   OUT_DIR=runs/mimicduo_v31_champ_s0 SEED=0 \
#   bash configs/run_mimicduo_v31_champ.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
MMAP_DIR="${MMAP_DIR:-}"
BONES_PT="${BONES_PT:-}"
TIER1_TABLES="${TIER1_TABLES:-${MMAP_DIR:+$MMAP_DIR/tier1_tables.pt}}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/mimicduo_v31_champ_s${SEED:-0}}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda:0}"
CKPT_ITERS="${CKPT_ITERS:-3950,4000,4050,4700,6500,15000,25000,35000,36500}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/mimicduo_triton_v31}"

DATA_ARGS=()
if [[ -n "$MMAP_DIR" ]]; then
  DATA_ARGS+=(--bones-mmap-dir "$MMAP_DIR")
elif [[ -n "$BONES_PT" ]]; then
  DATA_ARGS+=(--bones-pt "$BONES_PT")
else
  echo "Set MMAP_DIR=/path/to/bones_v31_cache (recommended) or BONES_PT=/path/to/bones_seed_paper_129514_compact.pt" >&2
  exit 1
fi

TIER1_ARGS=()
if [[ -n "$TIER1_TABLES" ]]; then
  TIER1_ARGS=(
    --tier1-tables "$TIER1_TABLES"
    --tier1-moments-share 0.30
    --tier1-moments-late-share 0.20
    --tier1-postures-share 0.15
    --tier1-postures-late-share 0.10
    --tier1-stage2-scale 1.0
  )
fi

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
  --exam-start-iter 2000 \
  --exam-every-iters 1800 \
  --exam-every-iters-stage2 1500 \
  --frontier-share 0.25 \
  --frontier-share-end 0.45 \
  --frontier-win-frames 50 \
  --hard-floor-q 0.001 \
  --ema-stream-frac 0.25 \
  --ema-stream-width 2048 \
  --ema-stream-steps 2 \
  --ema-stream-burn-in 150 \
  --ema-stream-start-iter 1800 \
  --actor-fail-start-iter 2000 \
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
  --stage2-switch-iter 2300 \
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
  "${TIER1_ARGS[@]}" \
  --stage2-start-iter 3000 \
  --stage2-ramp-iters 1400 \
  --stage2-real-falls-thresh 200 \
  --actor-ema-tau 0.004 \
  --ema-tau-start 0.18 \
  --ema-tau-mid 0.007 \
  --ema-mid-steps 3200 \
  --ema-end-steps 13000 \
  --ema-ramp-steps 5500 \
  --lr-actor 1.25e-3 \
  --lr-actor-mid 2.1e-4 \
  --lr-actor-end 2.0e-5 \
  --lr-critic 1.3e-3 \
  --lr-critic-mid 3.8e-4 \
  --lr-critic-end 3.0e-5 \
  --lr-mid-iters 3800 \
  --lr-decay-iters 35000 \
  --reset-push 0.25 \
  --reset-push-size 1.6 \
  --reset-push-no-start \
  --reset-push-start-iter 2000 \
  --reset-push-init-scale 0.25 \
  --reset-push-ramp-iters 2500 \
  --iters 36500 \
  --max-wall-s 0 \
  --log-every 200 \
  --ckpt-every 0 \
  --ckpt-iters "$CKPT_ITERS" \
  "$@"
