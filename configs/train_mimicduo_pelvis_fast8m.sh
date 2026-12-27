#!/usr/bin/env bash
# MimicDuo-Pelvis Fast-8m Sprint Schedule (Sim2Real, 8m internal pure-train probe)
# Exact recorded config matching results/fast_sprint_ckpts/mimicduo_pelvis_s2r_8m_s{0,1,2}.
# Usage: BONES_PT=/path/to/bones_seed_compact.pt OUT_DIR=runs/mimicduo_pelvis_8m_s0 SEED=0 bash configs/train_mimicduo_pelvis_fast8m.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OUT_DIR="${OUT_DIR:-$ROOT/runs/mimicduo_pelvis_s2r_8m_s${SEED:-0}}"
export MIMICDUO_PROCESS_START_EPOCH="${MIMICDUO_PROCESS_START_EPOCH:-$(date +%s.%N)}"

exec bash "$ROOT/configs/train_mimicduo_pelvis_fast10m.sh" \
  --lr-decay-iters 14500 \
  --ema-ramp-steps 2800 \
  --exam-start-s 80 \
  --exam-every-s 80 \
  --exam-every-s-stage2 35 \
  --max-wall-mins 8 \
  --ckpt-wall-mins 2,3,4,5,6,7,7.7,8 \
  "$@"
