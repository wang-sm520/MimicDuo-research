#!/usr/bin/env bash
# MimicDuo-Pelvis Bare-Sim 15m (2x2 Fairness Control: --bare-sim disables noise/DR/SC, friction=1.0)
# Usage: BONES_PT=/path/to/bones_seed_compact.pt OUT_DIR=runs/mimicduo_pelvis_bare_15m_s0 SEED=0 bash configs/train_mimicduo_pelvis_bare15m.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OUT_DIR="${OUT_DIR:-$ROOT/runs/mimicduo_pelvis_bare_15m_s${SEED:-0}}"
export MIMICDUO_PROCESS_START_EPOCH="${MIMICDUO_PROCESS_START_EPOCH:-$(date +%s.%N)}"

exec bash "$ROOT/configs/train_mimicduo_pelvis_15m.sh" --bare-sim "$@"
