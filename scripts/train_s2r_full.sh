#!/usr/bin/env bash
# End-to-end MimicDuo v3.1 S2R (R4) reproduction:
#   1) Stage 1 universal base (30k iters, ~42 min on RTX 3090)
#   2) Stage 2 sharp+damped polish (30k iters, ~43 min on RTX 3090)
#   3) Standalone ONNX + deploy_meta.json export
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda:0}"
RUN_PREFIX="${RUN_PREFIX:-runs/s2r_r4}"
STAGE1_DIR="${STAGE1_DIR:-${RUN_PREFIX}_stage1}"
STAGE2_DIR="${STAGE2_DIR:-${RUN_PREFIX}_stage2_polish}"
ONNX_DIR="${ONNX_DIR:-${RUN_PREFIX}_onnx}"

echo "=== [1/3] Stage 1: Base Universal S2R Policy (30k iters) ==="
OUT_DIR="$STAGE1_DIR" PYTHON="$PYTHON" DEVICE="$DEVICE" bash scripts/train_s2r_stage1.sh

echo "=== [2/3] Stage 2: High-Sharpness & Strong-Damping Polish (30k iters) ==="
INIT_CKPT="$STAGE1_DIR/ckpt/ckpt_030000.pt" \
OUT_DIR="$STAGE2_DIR" \
PYTHON="$PYTHON" DEVICE="$DEVICE" \
bash scripts/train_s2r_stage2_polish.sh

echo "=== [3/3] Exporting Standalone ONNX Policy ==="
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" tools/export_v31_onnx.py \
  --ckpt "$STAGE2_DIR/ckpt/ckpt_030000.pt" \
  --out "$ONNX_DIR" \
  --baked-model baked/g1_s2r_stiff88.bin \
  --name mimicduo_v31_s2r_r4

echo "=== DONE! Exported R4 policy to: $ONNX_DIR ==="
