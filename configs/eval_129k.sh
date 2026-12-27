#!/usr/bin/env bash
# Unified 129k BONES-SEED + OOD Evaluation Suite for MimicDuo-Pelvis checkpoints
# Evaluates:
#   1. MuJoCo-Warp BONES-SEED 129k (scOFF, standard physics + passive SC probe)
#   2. MuJoCo-Warp BONES-SEED 129k (scON, live robot-vs-robot self-collision stress test)
#   3. Native G1CUDA BONES-SEED 129k (exact cross-engine parity + engine audit stats)
#   4. Zero-shot OOD suites (LAFAN1, Parkour16, PHP5) on MuJoCo-Warp (+ optional HARDTAIL_PT)
#
# Usage:
#   BONES_PT=/path/to/bones_seed_compact.pt \
#   CKPT=/path/to/ckpt/wall_14.3m.pt \
#   OUT_DIR=eval_out \
#   bash configs/eval_129k.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
CKPT="${CKPT:?Set CKPT=/path/to/wall_14.3m.pt}"
BONES_PT="${BONES_PT:-}"
HARDTAIL_PT="${HARDTAIL_PT:-}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_out}"
METHOD="${METHOD:-symsapo}"
POLICY_MODE="${POLICY_MODE:-ema}"
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-16384}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"
cd "$ROOT"

BONES_ARG=()
if [[ -n "$BONES_PT" ]]; then
  BONES_ARG=(--motion-pt "$BONES_PT")
fi

echo "=== [1/6] MuJoCo-Warp BONES-SEED 129k (scOFF) ==="
"$PYTHON" scripts/eval_bones_unified.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  --out "$OUT_DIR/bones_seed_mjwarp_scOFF.json"

echo "=== [2/6] MuJoCo-Warp BONES-SEED 129k (scON) ==="
"$PYTHON" scripts/eval_bones_unified.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  --self-collision-physics \
  --out "$OUT_DIR/bones_seed_mjwarp_scON.json"

echo "=== [3/6] Native G1CUDA BONES-SEED 129k ==="
"$PYTHON" scripts/eval_bones_g1cuda_129k.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  --out "$OUT_DIR/bones_seed_g1cuda_129k.json"

if [[ -n "$HARDTAIL_PT" ]]; then
  echo "=== [Optional] Hard-Tail 2,471 Subset (MuJoCo-Warp) ==="
  "$PYTHON" scripts/eval_bones_unified.py \
    --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed --motion-pt "$HARDTAIL_PT" \
    --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
    --out "$OUT_DIR/hardtail2471_mjwarp.json"
fi

for ds in lafan1 parkour16 php5; do
  echo "=== Zero-Shot OOD: $ds (MuJoCo-Warp) ==="
  OOD_ARG=()
  case "$ds" in
    lafan1)    [[ -n "${LAFAN1_DIR:-}" ]] && OOD_ARG=(--motion-pt "$LAFAN1_DIR") ;;
    parkour16) [[ -n "${PARKOUR16_PT:-}" ]] && OOD_ARG=(--motion-pt "$PARKOUR16_PT") ;;
    php5)      [[ -n "${PHP5_PT:-}" ]] && OOD_ARG=(--motion-pt "$PHP5_PT") ;;
  esac
  "$PYTHON" scripts/eval_bones_unified.py \
    --method "$METHOD" --ckpt "$CKPT" --dataset "$ds" "${OOD_ARG[@]}" \
    --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
    --out "$OUT_DIR/ood_${ds}_mjwarp.json"
done

echo "All evaluations completed -> $OUT_DIR"
