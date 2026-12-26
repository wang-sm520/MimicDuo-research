# MimicDuo (`MimicDuo-Pelvis` on `G1CUDA`)

Clean, standalone release codebase for **MimicDuo-Pelvis** — differentiable first-order Max-Entropy whole-body motion tracking for Unitree G1 powered by the specialized **`G1CUDA`** Primal-Newton differentiable physics engine and Native CUDA Capsule Self-Collision engine, benchmarked on **BONES-SEED (129,487 clips / 47.34M frames)** and zero-shot OOD suites (`LAFAN1`, `Parkour16`, `PHP5`).

## Core Architecture

- **`G1CUDA` Differentiable Physics Engine** (`csrc/`, `g1cuda/`): Zero-spill (`0 B` stack / `0` spills) warp-cooperative Primal-Newton forward + analytical SPD IFT adjoint VJP for Unitree G1 (`5 ms x 4` substeps = `20 ms`), per-instance device handles, Issue #1 fail-closed `adj_failed` non-convergence masking, and Pelvis-MDP + link-origin velocity (`Vb`) alignment.
- **Native CUDA Capsule Self-Collision** (`csrc/g1_capsule_sc.{h,cu}`, `gsac/native_capsule_sc.py`): Zero-copy strided batched analytic leg/body capsule clearance cost and joint-space gradient (`baked/g1_capsules_sm.bin`).
- **`MimicDuo-Pelvis` Trainer** (`gsac/sapo_train.py`):
  - Pelvis-anchored (`--root-anchor-mode pelvis`) 1480D strictly deployable Actor (`obs_hist=10`, `full6d`, 8 sparse future goals `0,1,2,3,8,16,28,44`, `GoalBottleneck64`, `2048->1024->512->256` Pyramid MLP, exact sagittal symmetry, Polar-3 `NorMuon`, Polyak EMA).
  - Privileged Double Scalar-Huber State-Value Critic `V(s)` (`cobs=922`, `mb_err(239)`).
  - Full-129k Incremental G1CUDA Exam + 2-Stage Failure Curriculum (`gsac/bones_curriculum.py`), `OracleBranch` (`gsac/oracle_branch.py`), `RealPhysicsEMAStream` (`gsac/real_ema_stream.py`), KDA `graph_overlap` async dual-stream hiding, and `--bare-sim` 2x2 fairness control.

## Repository Structure

```text
.
├── csrc/               # Specialized G1CUDA physics, kinematics, task, V5 fused & capsule SC CUDA sources
├── g1cuda/             # Python/PyTorch ctypes bindings and nvcc builders (sm_89 / sm_120)
├── baker/              # MJCF -> baked binary robot & capsule exporters
├── assets/ & baked/    # G1 MJCF reference & baked model/capsule binaries
├── gsac/               # Frozen MimicDuo-Pelvis trainer, networks, Triton kernels, curriculum, EMAStream & OracleBranch
├── nablamimic_pt/      # Minimal GPU motion loader (BONES-SEED compact .pt & LAFAN1 CSVs)
├── configs/            # One-click reproducible training (15m Sim2Real, 10m Fast Sprint, 15m Bare-Sim) & 129k eval scripts
├── scripts/            # Unified MuJoCo-Warp & G1CUDA 129k evaluators, sim2sim gap, KDA profiler & paper asset scripts
├── tests/              # 5-suite verification: Issue #1 correctness, forward parity, adjoint VJP, capsule SC & KDA equivalence
├── bench/paper_results/# Merged Part A engine benchmark JSONs (RTX 5090 & RTX 6000D)
├── results/            # Verified paper summary & KDA profile JSONs
├── tables/             # Copy-paste LaTeX tables
└── reports/            # Final paper report (reports/boneseed_paper_report.md) & figures (reports/figs/)
```

## Quick Start

### 1. Build CUDA Libraries
```bash
make build
```
This compiles `build/libg1cuda_<arch>.so`, `build/libg1cuda_task_<arch>.so`, and `build/libg1_capsule_sc_<arch>.so` for your active NVIDIA GPU architecture.

### 2. Run Verification Test Suite
```bash
make test
```

### 3. Train `MimicDuo-Pelvis` on BONES-SEED (129k Clips)
```bash
# Frozen Champion Sim2Real (15m wall-clock budget)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_15m.sh

# Ultra-Fast 10m 0-Fail Sprint (Sim2Real)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_fast10m.sh

# Bare-Sim 15m 2x2 Fairness Control (--bare-sim)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_bare15m.sh
```

### 4. Evaluate on Full BONES-SEED 129k & Zero-Shot OOD
```bash
CKPT=/path/to/ckpt/wall_15m.pt OUT_DIR=eval_out bash configs/eval_129k.sh
```

## Headline Results on Unitree G1 BONES-SEED (129,487 Clips / 47.34M Frames, Single RTX 5090, 3 Seeds)

| Method | Regime | WM | Peak VRAM | E2E / Pure | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off/On/G1C` ↓ | MPJPE (mm) ↓ | RootOri (°) ↓ | SC% (`On`) ↓ | LAFAN1 ↑ |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`MimicDuo-Pelvis Fast-10m`** | Sim2Real | **No** | **15.8G** | **10.2 / 10.0m** | **`0.9673`** | **`0.9671`** | **`0.9679`** | **`0.3 / 4.7 / 0.0`** | **17.17** | **1.64** | **0.40%** | **0.7389** |
| **`MimicDuo-Pelvis 15m`** | Sim2Real | **No** | **15.8G** | **14.5 / 14.3m** | **`0.9690`** | **`0.9688`** | **`0.9695`** | **`1.7 / 4.0 / 2.0`** | **16.91** | **1.54** | **0.36%** | **0.7387** |
| **`MimicDuo-Pelvis Bare`** | Bare-Sim | **No** | **15.8G** | **14.5 / 14.3m** | **`0.9740`** | `0.9725` | **`0.9734`** | `2.0 / 88.7 / 31.3` | **13.99** | **1.21** | 13.37% | 0.7019 |
| `MimicNow` (Official 15m) | Sim2Real | Yes | 24.1G | 14.9 / 9.7m | `0.9495` | `0.9494` | `0.9494` | `3.3 / 4.0 / 5.0` | 23.79 | 2.18 | 0.42% | 0.6763 |
| `XMimic v4 best1` (`s1,s2`†) | Bare-Sim | Yes | 27.9G | 16.2w / 15.0m | `0.9678` | `0.9662` | `0.9640` | `5.5 / 56.5 / 24.5` | 15.40 | 1.52 | 11.95% | 0.6893 |
| `XMimic v4 sim2real1` (default) | Sim2Real | Yes | 27.9G | 16.3w / 15.0m | `0.9532` | `0.9510` | `0.9502` | `13.0 / 182.0 / 19.0` | 18.09 | 2.06 | 11.54% | 0.6400 |
| `BlinkMimic v2` (Native 6.5k) | PPO | No | 21.8G | 13.9 / 13.2m | `0.9419` | `0.9400` | `0.9393` | `15.3 / 118.0 / 27.0` | 21.61 | 2.38 | 12.93% | 0.6320 |
| `NablaPO v0.1.1` (6000D*) | Aux-WM | Yes | 77.1G | 15.6 / 15.0m | `0.9466` | `0.9457` | `0.9445` | `36.3 / 67.7 / 41.0` | 20.02 | 4.21 | 9.90% | 0.6524 |

†`XMimic v4 best1 s0` diverged to NaN at 8.76m (14k iters). *`NablaPO v0.1.1` OOMed on 32 GB RTX 5090 (77.1 GB) and ran on 86 GB RTX 6000D. All 35+ full-129k `G1CUDA` evaluations recorded `g1_stats = {nonconv: 0, con_overflow: 0}`.

## Reports & Figures

- **Full Research Report**: [BONES-SEED 129k Paper Report](reports/boneseed_paper_report.md)
- **Publication Figures**: [`reports/figs/`](reports/figs/) (`fig1`–`fig5`, 300 DPI)
- **LaTeX Tables**: [`tables/paper_tables.tex`](tables/paper_tables.tex), [`tables/partA_engine_tables.tex`](tables/partA_engine_tables.tex)
