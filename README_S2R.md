# MimicDuo v3.1 S2R (R4 Release) — Hardware-Aligned Sim2Real Whole-Body Tracking for Unitree G1

This fork builds upon official [Motphys/MimicDuo-research](https://github.com/Motphys/MimicDuo-research) (`v3.1`) with end-to-end **Sim2Real hardware alignment, 4-term dual-scale sharp tracking rewards, motor-side discrete latency DR, 1st/2nd-order action damping, and a two-stage training recipe (`R4`)** verified on a real Unitree G1 (29-DoF).

- **Detailed Technical Breakdown (Chinese)**: [`docs/S2R_OPTIMIZATION_NOTES.md`](docs/S2R_OPTIMIZATION_NOTES.md)
- **Original Official README**: [`README.md`](README.md)

---

## Headline Results (`R4`: 2-Stage 30k + 30k on Single RTX 3090, ~85 min Total)

| Benchmark / Metric | Official `v3.1` Baseline | **`v3.1 S2R (R4)` (This Release)** | Improvement |
| :--- | :---: | :---: | :---: |
| **BONES-SEED 129k Full Catalog** (`G1CUDA`) | 0 falls | **0 falls** | 100.000% survival |
| **Extreme Sim2Real Stress Suite** (120 eps: friction/mass/kp/kd/delay/push) | — | **120 / 120 pass** | 100% pass rate |
| **RealG1 Hardware-Twin** (`500 Hz, mu=0.50, 15 ms delay, 88 Nm hip_pitch, parallel kd`) — `MPJPE-L` | ~17–18 mm | **12.55 mm** | Centimeter-level tracking |
| **RealG1 Hardware-Twin** — Joint Angle `qRMSE` | ~3.5°+ | **2.65°** | Crisp joint tracking |
| **RealG1 Hardware-Twin** — Torso Tilt `IMU_rp` | ~1.5°+ | **0.98°** | Sub-degree trunk stability |
| **High-Frequency Action Jitter** (`d2a > 10 Hz` spectral energy) | 1.00× | **0.71× (-29%)** | Noticeably quieter on hardware |

---

## What Changed vs. Official MimicDuo v3.1

1. **G1 Hip-Pitch Actuator Alignment (`baked/g1_s2r_stiff88.bin`) + Reference Velocity Feedforward (`action_prior_rho = 0.35`)**
   - Aligned `hip_pitch` (`joints 0, 6`) PD gains to Unitree G1 (`kp: 40.18 -> 99.10`, `kd: 2.56 -> 6.31`, `action_scale: 0.5475 -> 0.2220`, keeping real `fmax = 88.0 Nm`).
   - Enabled analytical PD damping lag compensation (`action_prior_rho = 0.35`), baked directly into the exported ONNX graph.
2. **4-Term Dual-Scale Sharp Tracking Reward (`csrc/g1_bm_task.cu`)**
   - Added FlashMimic-style wide + sharp Gaussian mixture (`sharp_body_frac`: `0.50` in Stage 1 → `0.75` in Stage 2) with exact analytical VJP (0 bytes register spill) across `bpos` (`0.30 / 0.105 m`), `bori` (`0.40 / 0.15 rad`), `rori` (`0.40 / 0.15 rad`), and `bang` (`3.14 / 1.20 rad/s`).
3. **Per-Environment CUDA Physics DR + Motor-Side Discrete Transport Latency DR + 2nd-Order Damping**
   - Extended `G1CUDA` forward & adjoint kernels (`csrc/g1_forward.cu`, `csrc/g1_adjoint.cu`, `csrc/g1_model.h`, `csrc/g1_step_fuse_v5.cu`) with per-env `kp_scale`, `kd_scale`, `torso_mass_add`, friction range, and mid-episode velocity/angular pushes.
   - Implemented hardware-consistent **motor-side discrete 1-step (20 ms) transport delay DR** (`--dr-delay-discrete`, delaying only motor `ctrl` while keeping `prev_act` un-delayed — eliminating the 5–15 Hz feedback oscillation bug) and **1st/2nd-order action smoothness penalties** (`w_action_rate`, `w_action_acc`).
4. **Two-Stage Training Curriculum (`scripts/train_s2r_*.sh`)**
   - **Stage 1 (`train_s2r_stage1.sh`, 30k iters, ~41.6 min on RTX 3090)**: From scratch, `H=12 -> 24`, `sharp_body_frac=0.50`, `w_action_rate=-0.12`, `w_action_acc=-0.035`, `dr_delay_prob=0.50`, `dr_kd=[0.75, 1.40]`.
   - **Stage 2 (`train_s2r_stage2_polish.sh`, 30k iters, ~42.9 min on RTX 3090)**: Warm-start (`--init-ckpt`), full `H=24`, low-LR cosine polish (`2e-4 -> 8e-5 -> 1e-5`), `sharp_body_frac=0.75`, `w_action_rate=-0.15`, `w_action_acc=-0.055`, full-strength `dr_delay_prob=0.60`, `dr_kd=[0.70, 1.40]`, `push_xy=0.65`.

---

## Quickstart

### 1. Build Native CUDA Libraries
```bash
# Ensure nvcc (CUDA Toolkit) is on PATH
make build PYTHON=python3
```
This compiles `build/libg1cuda_sm_XX.so`, `build/libg1cuda_task_sm_XX.so`, and `build/libg1_capsule_sc_sm_XX.so`.

### 2. Prepare BONES-SEED Motion Library
Either pass a raw BONES-SEED `.pt` file via `BONES_PT=/path/to/bones.pt`, or pre-build the fast zero-copy mmap cache (recommended, cuts startup time by ~2×):
```bash
python3 scripts/prepare_v31_fast_cache.py \
  --bones-pt /path/to/bones_seed.pt \
  --out-dir /dev/shm/mimicduo_bones_v31_cache
```

### 3. Train `R4` (End-to-End 1 Command, or 2 Stages)
**Option A — Single command (Stage 1 + Stage 2 Polish + ONNX Export):**
```bash
MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache bash scripts/train_s2r_full.sh
# Or via Makefile:
make train-s2r-r4 MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache
```

**Option B — Run each stage separately:**
```bash
# Stage 1 (~42 min on RTX 3090)
MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache \
OUT_DIR=runs/s2r_r4_stage1 \
bash scripts/train_s2r_stage1.sh

# Stage 2 Warm-Start Polish (~43 min on RTX 3090)
MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache \
INIT_CKPT=runs/s2r_r4_stage1/ckpt/ckpt_030000.pt \
OUT_DIR=runs/s2r_r4_stage2_polish \
bash scripts/train_s2r_stage2_polish.sh
```
*(You can pass `BONES_PT=/path/to/bones.pt` instead of `MMAP_DIR=...`, and override `PYTHON=...`, `DEVICE=cuda:0`, or `SEED=...`.)*

### 4. Export Standalone ONNX Policy
```bash
PYTHONPATH=. python3 tools/export_v31_onnx.py \
  --ckpt runs/s2r_r4_stage2_polish/ckpt/ckpt_030000.pt \
  --out runs/s2r_r4_onnx \
  --baked-model baked/g1_s2r_stiff88.bin \
  --name mimicduo_v31_s2r_r4
```
Outputs `policy.onnx` (with `action_prior_rho=0.35` baked in and automatic PyTorch↔ONNX parity check `< 1e-5`) and `deploy_meta.json`.

### 5. Evaluate
- **Native `G1CUDA` 129k BONES-SEED Full-Catalog Eval**:
  ```bash
  PYTHONPATH=. python3 scripts/eval_bones_g1cuda_129k.py \
    --ckpt runs/s2r_r4_stage2_polish/ckpt/ckpt_030000.pt \
    --bones-mmap-dir /dev/shm/mimicduo_bones_v31_cache \
    --g1-model baked/g1_s2r_stiff88.bin
  ```
- **MuJoCo Sim2Real Stress & RealG1 Hardware-Twin Eval** *(requires `MIMICDUO_DEPLOY_DIR` pointing to the `deploy_v31` runtime package & `.mdm2.npz` test clips)*:
  ```bash
  MIMICDUO_DEPLOY_DIR=/path/to/deploy_v31_pkg \
  PYTHONPATH=. python3 tools/eval_v31_s2r_stress.py --policy-dir runs/s2r_r4_onnx

  MIMICDUO_DEPLOY_DIR=/path/to/deploy_v31_pkg \
  PYTHONPATH=. python3 tools/eval_flashmimic_standard.py --policy-dir runs/s2r_r4_onnx
  ```

---

## Repository Additions & Key Files

| Path | Description |
| :--- | :--- |
| `baked/g1_s2r_stiff88.bin` | G1 baked model with aligned `hip_pitch` PD gains (`kp=99.10, kd=6.31, fmax=88 Nm`) |
| `csrc/g1_bm_task.cu` | 4-term dual-scale sharp tracking reward + 2nd-order action acceleration penalty (fwd + exact VJP) |
| `csrc/g1_{model.h,forward.cu,adjoint.cu,step_fuse_v5.cu}` | Per-env CUDA physics DR (`kp_scale`, `kd_scale`, `torso_mass_add`) in forward & adjoint solvers |
| `gsac/sapo_train.py` | Per-env DR scheduler, motor-side discrete latency DR, mid-episode push DR, `--init-ckpt` warm-start polish |
| `scripts/train_s2r_{stage1,stage2_polish,full}.sh` | Portable R4 training & export pipelines (zero hardcoded paths) |
| `tools/export_v31_onnx.py` | Standalone PyTorch → ONNX + `deploy_meta.json` exporter with numerical parity verification |
| `tools/eval_v31_s2r_stress.py` | 120-episode MuJoCo Sim2Real stress evaluator |
| `tools/eval_flashmimic_standard.py` | RealG1 Hardware-Twin & spectral jitter evaluator |
| `docs/S2R_OPTIMIZATION_NOTES.md` | Comprehensive optimization notes & ablation summary (Chinese) |
