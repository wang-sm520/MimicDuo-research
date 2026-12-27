# MimicDuo (`MimicDuo-Pelvis` on `G1CUDA`)

Clean, standalone release codebase for **MimicDuo-Pelvis** — differentiable first-order Max-Entropy whole-body motion tracking for Unitree G1 powered by the specialized **`G1CUDA`** Primal-Newton differentiable physics engine and Native CUDA Capsule Self-Collision engine, benchmarked on **BONES-SEED (129,487 clips / 47,343,979 frames)** and zero-shot OOD suites (`LAFAN1`, `Parkour16`, `PHP5`).

## Core Architecture

- **`G1CUDA` Differentiable Physics Engine** (`csrc/`, `g1cuda/`): Zero-spill (`0 B` stack / `0` spills) warp-cooperative Primal-Newton forward + analytical SPD IFT adjoint VJP for Unitree G1 (`5 ms x 4` substeps = `20 ms`), per-instance device handles, Issue #1 fail-closed `adj_failed` non-convergence masking, Issue #3 deterministic failed-row `NaN` write-back & unified recovery (`clear_ws=True` / `clear_failed()` / `clear_warm_start()`), and Pelvis-MDP + link-origin velocity (`Vb`) alignment.
- **Native CUDA Capsule Self-Collision** (`csrc/g1_capsule_sc.{h,cu}`, `gsac/native_capsule_sc.py`): Zero-copy strided batched analytic leg/body capsule clearance cost and joint-space gradient (`baked/g1_capsules_sm.bin`).
- **`MimicDuo-Pelvis` Trainer** (`gsac/sapo_train.py`):
  - Pelvis-anchored (`--root-anchor-mode pelvis`) 1480D strictly deployable Actor (`obs_hist=10`, `full6d`, 8 sparse future goals `0,1,2,3,8,16,28,44`, `GoalBottleneck64`, `2048->1024->512->256` Pyramid MLP, exact sagittal symmetry, Polar-3 `NorMuon`, Polyak EMA).
  - Privileged Double Scalar-Huber State-Value Critic `V(s)` (`cobs=922`, `mb_err(239)`).
  - Full-129k Incremental G1CUDA Exam + 2-Stage Failure Curriculum (`gsac/bones_curriculum.py`), `OracleBranch` (`gsac/oracle_branch.py`), `RealPhysicsEMAStream` (`gsac/real_ema_stream.py`), KDA `graph_overlap` async dual-stream hiding, atomic checkpoint wall-clock event logging (`wallclock_events.jsonl`), and `--bare-sim` 2x2 configuration control.

## Repository Structure

```text
.
├── csrc/               # Specialized G1CUDA physics, kinematics, task, V5 fused & capsule SC CUDA sources
├── g1cuda/             # Python/PyTorch ctypes bindings and nvcc builders (sm_89 / sm_120)
├── baker/              # MJCF -> baked binary robot & capsule exporters
├── assets/ & baked/    # G1 MJCF reference & baked model/capsule binaries
├── gsac/               # Frozen MimicDuo-Pelvis trainer, networks, Triton kernels, curriculum, EMAStream & OracleBranch
├── nablamimic_pt/      # Minimal GPU motion loader (BONES-SEED compact .pt & LAFAN1 CSVs)
├── configs/            # Reproducible training (15m S2R, Fast-10m, Fast-8m, 15m Bare-Sim) & unified 129k eval scripts
├── scripts/            # Unified MuJoCo-Warp & G1CUDA 129k evaluators, hardtail builder, KDA profiler & paper asset scripts
├── tests/              # 5-suite verification (incl. Issue #1/#3 correctness & failed-row recovery) + verification_log_sm89.txt
├── bench/paper_results/# Merged Part A engine benchmark JSONs (RTX 5090 & RTX 6000D)
├── results/            # Verified summary, timing audit, per-seed manifest, dataset fingerprint & hardtail manifest JSONs
├── tables/             # Auto-generated copy-paste LaTeX tables (Tables 1-6)
└── reports/            # Auto-generated final paper report (reports/boneseed_paper_report.md) & figures (reports/figs/)
```

## Quick Start

### 1. Environment & Dependency Lock
Exact verified package versions (Python 3.12, CUDA 13.0, PyTorch 2.14.1, Triton 3.8.0, MuJoCo-Warp 4.1.0, Uni-SuperMimic / UniLab evaluation stack) are pinned in [`requirements-lock.txt`](requirements-lock.txt). Core `G1CUDA` training requires only `torch`, `triton`, `numpy`, and `pytest`; unified MuJoCo-Warp evaluation additionally requires `mujoco`, `mujoco-warp`, `warp-lang`, `hydra-core`, `omegaconf`, `unilab`, `unisupermimic`, and `unisupermimic-g1`.

### 2. Build CUDA Libraries & Run Verification Suite
```bash
make build
make test
```
`make build` compiles `build/libg1cuda_<arch>.so`, `build/libg1cuda_task_<arch>.so`, and `build/libg1_capsule_sc_<arch>.so` with `0 B` stack / `0` register spills on hot kernels. `make test` runs all 5 test suites (`24 passed, 1 skipped` on a clean checkout without licensed `hardtail_regression_bones.pt`; `25/25 passed` once built via `scripts/build_hardtail_subset.py`). See [`tests/verification_log_sm89.txt`](tests/verification_log_sm89.txt) for the full `sm_89` verification log.

### 3. Dataset Preparation & Verification Fingerprint
Licensed BONES-SEED motion tensors are **not** redistributed in this repository. After obtaining the BONES-SEED dataset under its upstream license and packing into compact format (`bones_seed_compact.pt` with keys `ref [F,71] fp16`, `names`, `starts`, `lengths` at 50 Hz):
- Verify exact dataset alignment against our metadata-only fingerprint [`results/bones_seed_fingerprint.json`](results/bones_seed_fingerprint.json) (`129,487` clips, `47,343,979` frames, `sha256_sorted_name_length_tsv = 3d40a68421f2a872...`).
- Optionally reconstruct the 2,471-clip Hard-Tail test subset deterministically from your local `bones_seed_compact.pt` using our bundled manifest:
  ```bash
  python3 scripts/build_hardtail_subset.py \
    --bones-pt /path/to/bones_seed_compact.pt \
    --manifest results/hardtail_regression_manifest.json \
    --out results/hardtail_regression_bones.pt
  ```

### 4. Train `MimicDuo-Pelvis` on BONES-SEED (129,487 Clips)
All training launchers export `MIMICDUO_PROCESS_START_EPOCH` and record exact atomic-save timestamps (`process_to_ckpt_s`) to `<OUT_DIR>/wallclock_events.jsonl`:
```bash
# Frozen Champion Sim2Real config (15m budget; strict <=900s checkpoint is wall_14.3m.pt)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_15m.sh

# Fast-10m Sprint schedule (Sim2Real config)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_fast10m.sh

# Fast-8m Sprint schedule (Sim2Real config)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_fast8m.sh

# Bare-Sim 15m 2x2 Configuration Control (--bare-sim)
BONES_PT=/path/to/bones_seed_compact.pt bash configs/train_mimicduo_pelvis_bare15m.sh
```

### 5. Evaluate on Full BONES-SEED 129k & Zero-Shot OOD
The same `BONES_PT` path flows cleanly into both training and evaluation (`wall_14.3m.pt` is the strict `<=900s` E2E checkpoint):
```bash
BONES_PT=/path/to/bones_seed_compact.pt \
CKPT=/path/to/ckpt/wall_14.3m.pt \
OUT_DIR=eval_out \
bash configs/eval_129k.sh
```
Set `HARDTAIL_PT=results/hardtail_regression_bones.pt` or `MOTION_DATA_DIR=/path/to/library` (`LAFAN1_DIR`, `PARKOUR16_PT`, `PHP5_PT`) to customize OOD dataset paths without modifying any scripts.

### 6. Reproducing All Paper Figures & Tables on a Clean Checkout (Non-Destructive)
Without any raw per-seed logs or licensed motion files, you can deterministically regenerate all 5 figures (`fig1`–`fig5`), LaTeX tables, and Markdown reports from the bundled verified JSONs into a fresh `release_repro_out/` directory (bundled files are **never** overwritten unless `--inplace` is explicitly passed):
```bash
python3 scripts/analyze_partA_engine.py --out-dir release_repro_out
python3 scripts/generate_paper_assets_v2.py --from-summary --out-dir release_repro_out
python3 scripts/generate_kda2_assets.py --out-dir release_repro_out
```
To re-aggregate from raw per-seed evaluation directories in a full research workspace, pass `--aggregate` (fails loudly listing missing directories on a clean checkout).

## Headline Results on Unitree G1 BONES-SEED (129,487 Clips / 47.34M Frames, Single RTX 5090)

*Auto-synced directly from [`results/boneseed_paper_summary.json`](results/boneseed_paper_summary.json) (exact same records as `reports/boneseed_paper_report.md` and `tables/paper_tables.tex`; mean ± population std `ddof=0` when `n>1`, std omitted when `n=1`; zero cross-checkpoint backfill). Suffixes: `b`=6-way concurrent batch E2E, `c`=cold fresh Triton cache E2E, `w`=warm XLA cache E2E. `"Sim2Real cfg"` denotes training DR/noise/SC configuration, not real-robot deployment.*

<!-- AUTO_HEADLINE_TABLE_START -->
| Method (Exact Checkpoint) | `n` | Regime | WM Paradigm | VRAM | Obs. E2E / Pure | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off / On / G1C` ↓ | MPJPE (`scOFF`, mm) ↓ | RootOri (`scOFF`, °) ↓ | SC% (`On`) ↓ | LAFAN1 ↑ |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`MimicDuo-Pelvis 15m` (`wall_14.3m.pt`, Ours)** | 3 | Sim2Real cfg | **Zero-WM** | 15.8G | **14.52 / 14.30m** | `0.9690±0.0002` | `0.9688` | `0.9695` | `1.7 / 4.0 / 2.0` | 16.91 | 1.54 | 0.36% | 0.7387 |
| **`MimicDuo-Pelvis Bare` (`wall_14.3m.pt`, Ours)** | 3 | Bare-Sim cfg | **Zero-WM** | 15.8G | **14.94c / 14.30m** | `0.9740±0.0002` | `0.9725` | `0.9734` | `2.0 / 88.7 / 31.3` | 13.99 | 1.21 | 13.37% | 0.7019 |
| `MimicDuo-Pelvis Fast-10m` (`wall_8m.pt`, <=600s) | 3 | Sim2Real cfg | **Zero-WM** | 15.8G | 8.55b / 8.00m | `0.9662±0.0003` | `—` | `—` | `2.7 / — / —` | 17.63 | 1.69 | —% | — |
| `MimicDuo-Pelvis Fast-10m` (`wall_9.7m.pt`, >600s) | 3 | Sim2Real cfg | **Zero-WM** | 15.8G | 10.25b / 9.70m | `0.9671±0.0003` | `0.9669` | `0.9675` | `1.0 / 5.0 / 1.0` | 17.20 | 1.64 | 0.40% | 0.7389 |
| `MimicDuo-Pelvis Fast-10m` (`wall_10m.pt`, >600s) | 3 | Sim2Real cfg | **Zero-WM** | 15.8G | 10.56b / 10.00m | `0.9673±0.0003` | `0.9671` | `0.9677` | `0.3 / 4.7 / 0.7` | 17.17 | 1.64 | 0.40% | 0.7178 |
| `MimicNow` (Our 3-seed 15m Repro) | 3 | Sim2Real cfg | WM-Backprop | 24.1G | 14.87 / 9.72m | `0.9495±0.0021` | `0.9494` | `0.9494` | `3.3 / 4.0 / 5.0` | 23.79 | 2.18 | 0.42% | 0.6763 |
| `BlinkMimic v2` (Native 6.5k) | 3 | Bare-Sim cfg | WM-Backprop | 21.8G | 13.88 / 13.22m | `0.9419±0.0008` | `0.9400` | `0.9393` | `15.3 / 118.0 / 27.0` | 21.61 | 2.38 | 12.93% | 0.6320 |
| `XMimic v4 best1` (`t15m`, `s1,s2`†, >900s) | 2 | Bare-Sim cfg | WM-Backprop | 27.9G | 16.16w / 15.00m | `0.9678±0.0003` | `0.9662` | `0.9640` | `5.5 / 56.5 / 24.5` | 15.40 | 1.52 | 11.95% | 0.6893 |
| `XMimic v4 sim2real1` (default, `s0`, >900s) | 1 | Sim2Real cfg | WM-Backprop | 27.9G | 16.25w / 15.00m | `0.9532` | `0.9510` | `0.9502` | `13.0 / 182.0 / 19.0` | 18.09 | 2.06 | 11.54% | 0.6400 |
| `NablaPO v0.1.1` (`t15m`, RTX 6000D*, >900s) | 3 | Bare-Sim cfg | WM-Aux | 77.1G | 15.55 / 15.00m | `0.9466±0.0007` | `0.9457` | `0.9445` | `36.3 / 67.7 / 41.0` | 20.02 | 4.21 | 9.90% | 0.6606 |
<!-- AUTO_HEADLINE_TABLE_END -->

†`XMimic v4 best1 s0` diverged to NaN at 8.76m (`n=2`). *`NablaPO v0.1.1` OOMed on 32 GB RTX 5090 (`77.1 GB`) and ran on 86 GB RTX 6000D. All full-129k `G1CUDA` evaluations recorded `g1_stats = {nonconv: 0, con_overflow: 0}`. Every algorithm in our benchmark is classified strictly into `Zero-WM`, `WM-Backprop`, or `WM-Aux` (zero PPO methods).

## v1.2 KDA-v2 RTX 5090 (`sm_120`) Power-Wall Optimization Highlights

Building on the frozen `MimicDuo-Pelvis` champion recipe (`configs/train_mimicduo_pelvis_15m.sh`, **zero algorithmic or hyperparameter changes**), **v1.2 (`KDA-v2`)** adds 3-track Blackwell optimizations: **(A)** Exact $Z_2$ Sagittal Involution Eigenspace (`gsac/sym_fast_ops.py`, exact 2.00× Actor/Critic FLOP reduction in pure BF16) + hoisted `GoalBottleneckEncoder` backward + pure-inference Rowwise Sym-FP8 `Critic v_mid`, **(B)** 3-level CUDA stream priority (`-3/-1/0`) + zero-VRAM 2-chunk split `v_mid` + `stream_aux` async hiding + bucketed CUDA-graphed incremental exam, and **(C)** `sm_120` `FwdNewtonSmem` Wave-2 occupancy fix (`fwd_wpb=2/adj_wpb=2`) + backward PDL (`vjp → adjoint`) + nullable post-writes & cooperative `bwd_ctrl_rms` (`0 B` stack / `0` spills across both `sm_120` and `sm_89`).

*Auto-synced directly from [`results/kda_v2_rtx5090_summary.json`](results/kda_v2_rtx5090_summary.json) via `scripts/generate_kda2_assets.py --inplace`. Full analysis & 200 ms NVML telemetry in [`reports/kda2_rtx5090_report.md`](reports/kda2_rtx5090_report.md) and [`tables/kda2_rtx5090_tables.tex`](tables/kda2_rtx5090_tables.tex).*

<!-- AUTO_KDA2_TABLE_START -->
| Metric (RTX 5090 `sm_120`, 575 W TDP, `n=2` matched seeds `s0, s1`) | v1.1 Baseline | **KDA-v2 Unified (v1.2)** | Delta / Speedup |
| :--- | :---: | :---: | :---: |
| Stage-2 Pure CUDA Graph (`ABAB`, idle GPU) | `32.043 ms/it` | **`23.309 ms/it`** | **`1.375×`** (`-8.734 ms`) |
| Stage-2 Real 120-it Loop (`ABAB`, `+emaRef+cache`) | `34.138 ms/it` | **`25.552 ms/it`** | **`1.336×`** (`-8.586 ms`) |
| 200 ms NVML Mean / Max Power (`sw_power_cap%`) | `533.9 / 550.4 W` (`98.0%`) | **`549.4 / 569.4 W`** (`99.0%`) | `+15.5 W` mean / `-14 MHz` SM |
| Updates @ `wall_14.3m.pt` (strictly `≤900s` E2E) | `25,670` | **`35,390`** | **`1.379×`** (`+37.9%`) |
| Updates @ `wall_15m.pt` (15m pure / Env Steps) | `26,930` (`1323.7M`) | **`37,010` (`1819.1M`)** | **`1.374×`** (`+37.4%`) |
| Full 129,487-Clip G1CUDA (`wall_14.3m.pt`, EMA) | `Ret=0.96970`, `Fails=0.0`, `MPJPE=16.79 mm` | **`Ret=0.97113`, `Fails=1.0`, `MPJPE=16.43 mm`** | `ΔRet=+0.00144`, `ΔMPJPE=-0.36 mm` |
<!-- AUTO_KDA2_TABLE_END -->

## Checkpoints, Reports & Verification Manifests

- **KDA-v2 RTX 5090 Power & Speedup Report (v1.2)**: [KDA-v2 RTX 5090 Report](reports/kda2_rtx5090_report.md) | [Fig 6](reports/figs/fig6_kda2_rtx5090_power_and_speed.png) | [LaTeX Tables](tables/kda2_rtx5090_tables.tex) | [Summary JSON](results/kda_v2_rtx5090_summary.json)
- **Full Research Report (v1.1)**: [BONES-SEED 129k Paper Report (v1.1)](reports/boneseed_paper_report.md)
- **Publication Figures**: [`reports/figs/`](reports/figs/) (`fig1`–`fig6`, 300 DPI)
- **LaTeX Tables**: [`tables/paper_tables.tex`](tables/paper_tables.tex), [`tables/partA_engine_tables.tex`](tables/partA_engine_tables.tex), [`tables/kda2_rtx5090_tables.tex`](tables/kda2_rtx5090_tables.tex)
- **Verification & Provenance JSONs**: [`results/boneseed_paper_summary.json`](results/boneseed_paper_summary.json), [`results/wallclock_timing_audit.json`](results/wallclock_timing_audit.json), [`results/per_seed_eval_manifest.json`](results/per_seed_eval_manifest.json) (includes de-identified per-seed metrics & SHA256 hashes of all verified `MimicDuo-Pelvis` checkpoints), [`results/bones_seed_fingerprint.json`](results/bones_seed_fingerprint.json), [`results/hardtail_regression_manifest.json`](results/hardtail_regression_manifest.json)
- **Checkpoint Availability**: Trained `.pt` weights (`~40 MB` each) are excluded from Git history; every verified checkpoint's SHA256 digest is published in [`results/per_seed_eval_manifest.json`](results/per_seed_eval_manifest.json), and weights can be reproduced directly in `14.5m` on a single RTX 5090 using `configs/train_mimicduo_pelvis_15m.sh` (or attached/requested via the Release page).
