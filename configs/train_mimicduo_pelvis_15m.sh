#!/usr/bin/env bash
# Frozen Champion MimicDuo-Pelvis (Sim2Real, 15m wall-clock budget)
# Usage: BONES_PT=/path/to/bones_seed_compact.pt OUT_DIR=runs/mimicduo_pelvis_15m_s0 SEED=0 bash configs/train_mimicduo_pelvis_15m.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BONES_PT="${BONES_PT:?Set BONES_PT=/path/to/bones_seed_compact.pt}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/mimicduo_pelvis_s2r_15m_s${SEED:-0}}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda:0}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MIMICDUO_PROCESS_START_EPOCH="${MIMICDUO_PROCESS_START_EPOCH:-$(date +%s.%N)}"
cd "$ROOT"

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
  --num-envs 2048 \
  --horizon 24 \
  --lr-actor 5e-4 \
  --lr-critic 5e-4 \
  --lr-actor-end 3e-5 \
  --lr-critic-end 3e-5 \
  --lr-decay-iters 36000 \
  --actor-ema-tau 0.005 \
  --ema-tau-start 0.08 \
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
  --sc-body-weight 0.085 \
  --sc-leg-margin 0.036 \
  --sc-leg-weight 0.65 \
  --sc-project-soft-limits \
  --sc-soft-limit-ratio 0.9 \
  --oracle-branch-frac 0.35 \
  --oracle-hard-frac 0.5 \
  --oracle-hard-frac-end 0.85 \
  --reset-sampling failure_curriculum \
  --fail-reset 0.25 \
  --def-share 0.75 \
  --review-share 0.15 \
  --review-share-end 0.45 \
  --reverse-share 0.05 \
  --reverse-share-end 0.2 \
  --stage2-real-falls-only \
  --stage2-start-frac 0.55 \
  --stage2-ramp-frac 0.2 \
  --exam-start-s 150 \
  --exam-every-s 180 \
  --exam-every-s-stage2 60 \
  --exam-width 16384 \
  --exam-incremental \
  --exam-near-thresh 0.35 \
  --exam-rot-period 8 \
  --frontier-share 0.25 \
  --frontier-share-end 0.50 \
  --frontier-win-frames 50 \
  --hard-floor-q 0.001 \
  --ema-stream-frac 0.25 \
  --ema-stream-width 2048 \
  --ema-stream-steps 2 \
  --ema-stream-start-frac 0.35 \
  --ema-stream-burn-in 150 \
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
  --critic-dist scalar_huber \
  --critic-hidden 384 \
  --v-updates 4 \
  --v-batch-size 4096 \
  --v-buf-iters 2 \
  --tau 0.05 \
  --actor-fail-penalty 0.75 \
  --actor-fail-start-frac 0.50 \
  --actor-fail-tau-z 0.015 \
  --actor-fail-tau-g 0.03 \
  --iters 100000 \
  --max-wall-mins 15 \
  --ckpt-wall-mins 2,3,5,6,8,10,12.4,14.3,15 \
  --log-every 200 \
  "$@"
