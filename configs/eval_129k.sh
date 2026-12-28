#!/usr/bin/env bash
# Unified 129k BONES-SEED + OOD + Optional Push Evaluation Suite for MimicDuo checkpoints
#
# Suites & Physics Settings:
#   1. MuJoCo-Warp BONES-SEED 129,514 (scOFF: self_collision_physics=False + passive SC probe; default NUM_ENVS=16384)
#   2. MuJoCo-Warp BONES-SEED 129,514 (scON:  self_collision_physics=True  live robot-vs-robot SC; default NUM_ENVS=16384)
#   3. Native G1CUDA BONES-SEED 129,514 (exact cross-engine parity + passive SC probe; default NUM_ENVS=16384)
#   4. Zero-shot OOD suites on MuJoCo-Warp scOFF (RUN_OOD=1; requires external LAFAN1_DIR / PARKOUR16_PT / PHP5_PT or defaults)
#   5. Optional External Push Robustness on MuJoCo-Warp scOFF (RUN_PUSH=1; PUSH_SUBSET=2048 clips, PUSH_NUM_ENVS=512 parallel envs,
#      self_collision_physics=False, stateless per-clip deterministic push table)
#   6. Optional Legacy v2.0 2,471-clip Hard-Tail .pt subset (HARDTAIL_2471_PT=...; DISTINCT from the live v3.1 2,446-clip
#      scON hard-tail subset which is derived dynamically from per-clip scON JSONs when SAVE_PER_CLIP=1!)
#
# Usage:
#   BONES_PT=/path/to/bones_seed_129514_compact.pt \
#   CKPT=/path/to/ckpt/ckpt_004000.pt \
#   OUT_DIR=eval_out \
#   SAVE_PER_CLIP=1 \
#   bash configs/eval_129k.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
CKPT="${CKPT:?Set CKPT=/path/to/ckpt.pt}"
BONES_PT="${BONES_PT:-}"
# Explicitly separate legacy v2.0 2,471-clip hard-tail file from live v3.1 2,446-clip scON per-clip hard-tail subset!
HARDTAIL_2471_PT="${HARDTAIL_2471_PT:-${HARDTAIL_PT:-}}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_out}"
METHOD="${METHOD:-symsapo}"
POLICY_MODE="${POLICY_MODE:-ema}"
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-16384}"
SAVE_PER_CLIP="${SAVE_PER_CLIP:-0}"
RUN_OOD="${RUN_OOD:-1}"
RUN_PUSH="${RUN_PUSH:-0}"
PUSH_SUBSET="${PUSH_SUBSET:-2048}"
PUSH_NUM_ENVS="${PUSH_NUM_ENVS:-512}"
PUSH_SEED="${PUSH_SEED:-0}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"
cd "$ROOT"

BONES_ARG=()
if [[ -n "$BONES_PT" ]]; then
  BONES_ARG=(--motion-pt "$BONES_PT")
fi

PER_CLIP_ARG=()
if [[ "$SAVE_PER_CLIP" == "1" ]]; then
  PER_CLIP_ARG=(--save-per-clip)
fi

echo "=== [1/3] MuJoCo-Warp BONES-SEED 129k (scOFF, num_envs=$NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"$PYTHON" scripts/eval_bones_unified.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_mjwarp_scOFF.json"

echo "=== [2/3] MuJoCo-Warp BONES-SEED 129k (scON, num_envs=$NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"$PYTHON" scripts/eval_bones_unified.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  --self-collision-physics "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_mjwarp_scON.json"

echo "=== [3/3] Native G1CUDA BONES-SEED 129k (num_envs=$NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"$PYTHON" scripts/eval_bones_g1cuda_129k.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_g1cuda_129k.json"

if [[ -n "$HARDTAIL_2471_PT" ]]; then
  echo "=== [Optional] Legacy v2.0 Hard-Tail 2,471 Subset (MuJoCo-Warp scOFF; NOT the live v3.1 2,446 scON subset) ==="
  "$PYTHON" scripts/eval_bones_unified.py \
    --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed --motion-pt "$HARDTAIL_2471_PT" \
    --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
    "${PER_CLIP_ARG[@]}" \
    --out "$OUT_DIR/legacy_hardtail2471_mjwarp_scOFF.json"
fi

if [[ "$RUN_OOD" == "1" ]]; then
  # External OOD data dependencies: set LAFAN1_DIR / PARKOUR16_PT / PHP5_PT if not at default paths.
  for ds in lafan1 parkour16 php5; do
    echo "=== Zero-Shot OOD: $ds (MuJoCo-Warp scOFF, num_envs=$NUM_ENVS) ==="
    OOD_ARG=()
    case "$ds" in
      lafan1)    [[ -n "${LAFAN1_DIR:-}" ]] && OOD_ARG=(--motion-pt "$LAFAN1_DIR") ;;
      parkour16) [[ -n "${PARKOUR16_PT:-}" ]] && OOD_ARG=(--motion-pt "$PARKOUR16_PT") ;;
      php5)      [[ -n "${PHP5_PT:-}" ]] && OOD_ARG=(--motion-pt "$PHP5_PT") ;;
    esac
    "$PYTHON" scripts/eval_bones_unified.py \
      --method "$METHOD" --ckpt "$CKPT" --dataset "$ds" "${OOD_ARG[@]}" \
      --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
      "${PER_CLIP_ARG[@]}" \
      --out "$OUT_DIR/ood_${ds}_mjwarp_scOFF.json"
  done
fi

if [[ "$RUN_PUSH" == "1" ]]; then
  echo "=== External Push Robustness (MuJoCo-Warp scOFF, subset=$PUSH_SUBSET clips, num_envs=$PUSH_NUM_ENVS, seed=$PUSH_SEED) ==="
  "$PYTHON" scripts/eval_push_robustness.py \
    --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${BONES_ARG[@]}" \
    --subset "$PUSH_SUBSET" --num-envs "$PUSH_NUM_ENVS" \
    --policy-mode "$POLICY_MODE" --seed "$PUSH_SEED" --device "$DEVICE" \
    --out "$OUT_DIR/push_robustness_mjwarp_scOFF.json"
fi

echo "All evaluations completed -> $OUT_DIR"
