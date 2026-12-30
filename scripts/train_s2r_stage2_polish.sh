#!/usr/bin/env bash
# MimicDuo v3.1 S2R (R4 Champion) — Stage 2: High-Sharpness & Strong-Damping Warm-Start Polish (30k iters)
# ~43 min on RTX 3090 (full H=24, sharp_body_frac=0.75, w_action_rate=-0.15, w_action_acc=-0.055,
# full-strength motor-side discrete latency DR p=0.60, dr_kd=[0.70, 1.40], mid-push 0.65 m/s, low-LR polish).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-1}"
INIT_CKPT="${INIT_CKPT:-runs/s2r_r4_stage1/ckpt/ckpt_030000.pt}"
OUT_DIR="${OUT_DIR:-runs/s2r_r4_stage2_polish}"
MMAP_DIR="${MMAP_DIR:-}"
BONES_PT="${BONES_PT:-}"
TIER1_TABLES="${TIER1_TABLES:-}"

if [ ! -f "$INIT_CKPT" ]; then
  echo "ERROR: INIT_CKPT not found: $INIT_CKPT" >&2
  echo "Run scripts/train_s2r_stage1.sh first or set INIT_CKPT=/path/to/ckpt_030000.pt" >&2
  exit 1
fi

DATA_ARGS=()
if [ -n "$MMAP_DIR" ]; then
  DATA_ARGS+=(--bones-mmap-dir "$MMAP_DIR")
  if [ -z "$TIER1_TABLES" ] && [ -f "$MMAP_DIR/tier1_tables.pt" ]; then
    TIER1_TABLES="$MMAP_DIR/tier1_tables.pt"
  fi
elif [ -n "$BONES_PT" ]; then
  DATA_ARGS+=(--bones-lib "$BONES_PT")
else
  echo "ERROR: Please set MMAP_DIR=<bones_mmap_cache_dir> or BONES_PT=<bones_seed.pt>" >&2
  exit 1
fi

if [ -n "$TIER1_TABLES" ]; then
  DATA_ARGS+=(--tier1-tables "$TIER1_TABLES")
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

exec "$PYTHON" -u gsac/sapo_train.py \
  --out "$OUT_DIR" \
  --init-ckpt "$INIT_CKPT" \
  --mode graph_overlap --seed "$SEED" --device "$DEVICE" --clips all \
  "${DATA_ARGS[@]}" \
  --tier1-moments-share 0.2 --tier1-moments-late-share 0.2 \
  --tier1-postures-share 0.1 --tier1-postures-late-share 0.1 \
  --g1-model baked/g1_s2r_stiff88.bin \
  --g1-dt 0.005 --g1-substeps 4 --g1-max-iters 12 \
  --sc-bin baked/g1_capsules_sm.bin \
  --sc-body-margin 0.015 --sc-body-weight 1.0 --sc-body-scale 0.05 \
  --sc-leg-margin 0.025 --sc-leg-weight 3.0 --sc-leg-scale 0.05 \
  --sc-pinit-gap 0.04 \
  --residual-action --action-range 4.0 --obs-hist 3 --goal-steps 3 \
  --anchor-pelvis --anchor-body torso_link \
  --train-floor-friction 0.3 \
  --obs-noise --obs-noise-linvel 0.15 --obs-noise-angvel 0.20 --obs-noise-q 0.01 --obs-noise-qd 0.15 --obs-noise-anc-pos 0.03 --obs-noise-anc-ori 0.05 --obs-noise-root-rot 0.05 \
  --actor-arch 1024,512,256 --critic-arch 1024,512,256 \
  --actor-layernorm --critic-layernorm --actor-tanh-mix 0.2 \
  --critic-dist hlg --num-atoms 32 --hlg-sigma-ratio 0.75 --zero-init-critic-head --critic-min-v -5.0 --critic-max-v 5.0 \
  --actor-pi-body --pi-skip 3 --pi-muon-in --pi-white 0.2 --pi-white-every 10 --pi-white-in-only \
  --opt normuon --muon-lr-mult 1.0 --muon-steps 3 \
  --lr-warmup-iters 300 \
  --lr-actor 0.00020 --lr-actor-mid 0.00008 --lr-actor-end 1e-5 \
  --lr-critic 0.00040 --lr-critic-mid 0.00018 --lr-critic-end 2e-5 \
  --lr-mid-iters 12000 --lr-decay-iters 30000 \
  --temp-init 0.005 --target-sigma 0.15 \
  --actor-ema-tau 0.002 --ema-tau-start 0.010 --ema-ramp-steps 20000 --ema-tau-mid 0.004 --ema-mid-steps 4000 --ema-end-steps 20000 \
  --num-envs 2048 --horizon 24 --early-v-updates 3 --v-updates 3 --v-batch-size 4096 --v-buf-iters 2 --critic-every 1 \
  --gamma 0.98 --td-lambda 0.95 --tau 0.05 --sob-clip rms --sob-kappa 2.0 --v-bound --clip-end-boot next \
  --actor-grad-clip 10.0 --critic-grad-clip 10.0 \
  --frontier-share 0.45 --frontier-share-end 0.45 --frontier-win-frames 50 --hard-floor-q 0.001 \
  --review-share 0.25 --review-share-end 0.30 --reverse-share 0.10 --reverse-share-end 0.10 \
  --review-start-iters 40 --review-capacity 4096 --review-levels 2 --review-recent 3 --reverse-max-lead 8 --reverse-top-k 512 \
  --use-carried-states --stage2-start-frac 0.0 --stage2-ramp-frac 0.05 --stage2-real-falls-only --real-fall-fallback-top-k 2048 \
  --stage2-start-iter 0 --stage2-ramp-iters 1000 --stage2-real-falls-thresh 200 \
  --oracle-branch-frac 0.35 --oracle-hard-frac 0.60 --oracle-hard-frac-end 0.65 \
  --ema-stream-frac 0.25 --ema-stream-width 2048 --ema-stream-steps 2 --ema-stream-start-frac 0.0 --ema-stream-start-iter 0 --ema-stream-burn-in 150 \
  --actor-fail-penalty 0.75 --actor-fail-start-frac 0.0 --actor-fail-start-iter 0 --actor-fail-tau-z 0.015 --actor-fail-tau-g 0.03 \
  --reset-push 0.25 --reset-push-size 1.6 --reset-push-no-start --reset-push-start-frac 0.0 --reset-push-start-iter 0 --reset-push-ramp-iters 0 --reset-push-init-scale 1.0 \
  --stage2-switch-iter 0 \
  --exam-width 16384 --exam-segment 1000 --exam-runup 50 --exam-incremental --exam-near-thresh 0.35 --exam-rot-period 8 --exam-first-frac 0.25 \
  --exam-start-iter 1500 --exam-every-iters 1500 --exam-every-iters-stage2 1500 \
  --action-prior-rho 0.35 --sharp-body-frac 0.75 --w-action-rate -0.15 --w-action-acc -0.055 \
  --dr-mu-lo 0.3 --dr-mu-hi 1.6 \
  --dr-kp-lo 0.85 --dr-kp-hi 1.15 --dr-kd-lo 0.70 --dr-kd-hi 1.40 --dr-mass-lo -0.5 --dr-mass-hi 2.5 \
  --dr-delay-prob 0.60 --dr-delay-max 1.0 --dr-delay-discrete --dr-delay-start-iter 0 --dr-delay-ramp-iters 0 \
  --dr-mid-push-prob 0.004 --dr-mid-push-xy 0.65 --dr-mid-push-ang 0.35 --dr-mid-push-start-iter 0 --dr-mid-push-ramp-iters 0 \
  --max-wall-s 0 --stage2-wall-s 0 --iters 30000 --log-every 500 --ckpt-iters 15000,25000,30000 \
  "$@"
