# MimicDuo (`G1CUDA`): Final Benchmark Report — Unitree G1 Whole-Body Tracking on BONES-SEED (129,487 Clips / 47.34M Frames)

> *Auto-generated single-source report (v1.1 / Issue #3 Errata). Every metric below is rendered programmatically from the exact same verified JSON records that produce `README.md`, `tables/paper_tables.tex`, and `figs/fig1`–`fig5`.*

> [!IMPORTANT]
> **Verified Core Findings & Complete Scientific Scope (v1.1)**
> On a **single consumer RTX 5090 (`15.8 GB` NVML VRAM), with Zero World Model (`Zero-WM`), 100% deployable Actor (zero privileged observations), and full Sim2Real training configuration (DR + obs/reset noise + native CUDA capsule self-collision; *training configuration only — no real-robot hardware deployment is claimed*)**:
> 1. **Strongest Strictly-`≤900s` E2E Result (`MimicDuo-Pelvis S2R`, `wall_14.3m.pt`, `n=3`)**: All 3 seeds delivered in **`14.52 min` (`871.0s`, strictly `≤ 900s`)**. Under unified 129,487-clip **MuJoCo-Warp live self-collision (`scON`)**, `Pelvis S2R` achieves **`Ret = 0.968826`**, **`4.0` fails (`4 / 3 / 5`)**, **`SC = 0.3575%`**, and **local `MPJPE = 16.93 mm`** (`scOFF`: `Ret = 0.9690±0.0002`, `1.7` fails [`0 / 3 / 2`], `strSR = 99.970%`, `RootOri = 1.54°`, `ActR = 0.312`, `G1CUDA`: `Ret = 0.9695` / `2.0` fails, `Hard-Tail 2,471 = 0 / 0 / 2` fails, `LAFAN1 = 0.7387`).
> 2. **Honest Non-Dominated Frontier & Pairwise Dominance**: Under live `scON`, `Pelvis S2R (wall_14.3m.pt, n=3)` strictly dominates or ties our 3-seed `MimicNow 15m` reproduction (`0.949371`, `4.0` fails, `0.4166%` SC, `23.82 mm` MPJPE) on all 4 axes. Relative to `XMimic v4 best1` (`ckpt_t15m`, `16.16m` warm E2E, `n=2`, `27.9 GB` `WM-Backprop`: `0.966202`, `56.5` fails, `11.9485%` SC, `15.81 mm`), `Pelvis S2R` leads on Return, Fails, SC%, VRAM, and Zero-WM **except `scON` MPJPE is `+1.13 mm` higher**. Separately, `Pelvis Bare (wall_14.3m.pt, n=3, 14.94m cold E2E)` achieves `scOFF Ret = 0.9740±0.0002` (`scON Ret = 0.972466`, `scON MPJPE = 14.33 mm`), beating `XMimic best1` on Return and MPJPE while incurring worse `scON` fails (`88.7` vs `56.5`) and SC% (`13.37%` vs `11.95%`). **S2R and Bare are separate operating points and are never combined into a single dominance claim.**
> 3. **Short-Budget `Fast-10m` Zero-Failure Evidence (First Hit vs. Cross-Seed Repeatability vs. Strict Cutoff)**: Under the `Fast-10m` schedule (6-way concurrent batch, `n=3`), we observe **0/3 seeds zero-fail at `6.0m` pure (`6.55m` batch)** (`3 / 3 / 5` `scOFF`), a **single-seed first hit at `8.0m` pure (`8.55m` batch, strictly `≤ 600s`)** (`0 / 7 / 1` `scOFF`; `s0` later had `1` fail at `9.7m`/`10.0m`, so not permanently stable), **`1 / 2 / 0` `scOFF` (`6 / 7 / 2` `scON`, `3 / 0 / 0` `G1CUDA`) at `9.7m` pure (`10.25m` batch, `> 600s`)**, and **`1 / 0 / 0` `scOFF` (2/3 seeds zero-fail), `8 / 5 / 1` `scON` (0/3 zero-fail), `0 / 2 / 0` `G1CUDA` at `10.0m` pure (`10.56m` batch, `> 600s`)**. Because intermediate zero-fail timestamps are unavailable for `MimicNow`, we do **not** claim a time-to-zero-fail speedup ratio over `MimicNow`, nor do we claim an endpoint wall-clock ratio against `XMimic best1 60m` (whose observed Return crossing interval relative to `Pelvis Bare 14.94m` lies in `(31.2m, 61.2m]`).

---

## 1. Part A: Specialized G1CUDA Engine, Full-Training KDA Profiling & Issue #1/#3 Gate

![Part A Engine Benchmark & Full-Training KDA Profiling](figs/fig1_engine_benchmark.png)

### 1.1 Raw Differentiable Engine Benchmark (`bones_seed_dyn`, `W = 16,384`, 20 ms step)

> *Measurement provenance*: Sampled from `bench/paper_results/engine_paper_rtx5090.json` (2026-12-25) and `engine_paper_rtx6000d.json` (2026-12-25), using `model_variant = mjlab` (whereas formal training uses `baked/g1_supermimic.bin` with identical 29-DOF G1 kinematics/contacts). Cold compile times are exact subprocess median `cold_compile_s` from the bundled JSONs. 1-step adjoint gradients are evaluated over `n = 16` worlds against MuJoCo FP64 finite differences (median cosine AND median relative L2 magnitude error reported); **1-step gradient agreement does not prove long-horizon trajectory equivalence** (open-loop drift over `n = 64` worlds is plotted in Fig 1D).

| GPU | Engine | Fwd (ms) | VJP (ms) | Fwd (sim-hr/s) | VJP (sim-hr/s) | VRAM Fwd / VJP (GB) | Cold Compile (s) | 1-Step Adjoint `∂L/∂u` (`self-FD cos` / `MJ-FD cos & rel-L2`, `n=16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RTX 5090 | **G1CUDA (2×10ms)** | **1.262** | **1.889** | 72.12 | 48.18 | 0.66 / 0.71 | `0.276` | `1.000000` / `0.99911` (`12.29%` rel-L2) |
| RTX 5090 | **G1CUDA (4×5ms)** | **2.458** | **3.706** | 37.03 | 24.56 | 0.66 / 0.74 | `0.303` | `1.000000` / `0.99926` (`6.37%` rel-L2) |
| RTX 5090 | NablaEngine (4×5ms) | 3.954 | 5.737 | 23.02 | 15.87 | 1.62 / 2.62 | `1.712` | `1.000000` / `1.00000` (`0.00%` rel-L2) |
| RTX 5090 | MuJoCo-Warp 4.0.1 (4×5ms) | 12.813 | N/A | 7.10 | N/A | 2.20 / N/A | `1.637` | N/A (no adjoint PR #1535) |
| RTX 6000D | **G1CUDA (2×10ms)** | **1.657** | **2.476** | 54.94 | 36.76 | 0.64 / 0.69 | `0.259` | `1.000000` / `0.99911` (`12.29%` rel-L2) |
| RTX 6000D | **G1CUDA (4×5ms)** | **3.236** | **4.731** | 28.13 | 19.24 | 0.64 / 0.72 | `0.260` | `1.000000` / `0.99926` (`6.37%` rel-L2) |
| RTX 6000D | NablaEngine (4×5ms) | 4.658 | 6.877 | 19.54 | 13.24 | 1.58 / 2.58 | `0.195` | `1.000000` / `1.00000` (`0.00%` rel-L2) |
| RTX 6000D | MuJoCo-Warp 4.0.1 (4×5ms) | 12.846 | N/A | 7.09 | N/A | 2.14 / N/A | `1.061` | N/A (no adjoint PR #1535) |

### 1.2 Full-Training KDA Profiling + Engine Correctness Gate (Issue #1 & Issue #3)

- **Engine Correctness Gate (Issue #1 + Issue #3 Failed-Row Semantics)**: Eliminated all mutable globals (`G1EngineHandle` per-instance isolation), sorted interleaved contact points deterministically, raised `G1_MAX_CONTACTS = 64` + overflow flag `bit 10`, enforced fail-closed `G1_FLAG_NONCONV (bit 8)` + `adj_failed` masking, and (in v1.1 / Issue #3) enforced deterministic `NaN` write-back on latched failed rows (`clear_ws=False`, zero sentinel/uninitialized buffer leakage) plus aligned recovery across BOTH `clear_ws=True` AND `clear_failed()` / `clear_warm_start()`. Rebuilt `libg1cuda*.so` with **`0 B` stack frame, `0` register spills** on all hot forward/adjoint/kinematics kernels. Full verification log on `sm_89` archived in [`tests/verification_log_sm89.txt`](../tests/verification_log_sm89.txt) (`24 passed, 1 skipped` on clean checkout without licensed hardtail `.pt`; `6/6` including `test_5` & `test_6` when built via `scripts/build_hardtail_subset.py`).
- **Measured vs. Estimated KDA Metrics & Exam Workload Caveat**: The measured 10-iteration loop speedup on RTX 5090 (`sm_120`) is `58.78 → 33.59 ms` (**`1.75×`**); the `1.83×` (`63.67 → 34.77 ms`) figure is **estimated** by amortizing incremental exam cost every 60s. Note that the KDA profiler exam timings (`5.04 → 2.30s` full / `4.99 → 2.11s` incremental) measure early-init screening workloads (`128,713` baseline / `126,062` final early falls), **not** converged full-clip rollout cost. Profiler warm `initial_capture_s` (`1.518 → 1.766s` on RTX 5090; `1.253 → 0.830s` on RTX 4090) is reported verbatim and kept separate from full-run startup+compile overhead (`Pre-KDA 60m s0` cold compile `~175s` vs `Post-KDA Pelvis 15m` warm `13.6s` [capture `0.93s`] / cold fresh Triton cache `39.3s` [capture `20.2s`]). Logged 15m iter counts are loaded dynamically from [`wallclock_timing_audit.json`](../results/wallclock_timing_audit.json).

| Arch / GPU | Stage (`W=2048, H=24`, Stage-2 Full) | Pure Step (ms) | 10-it Loop (ms) | Measured 10-it Speedup | Exam Full / Inc (s)‡ | Est. w/60s Exam (ms) | Profiler `initial_capture_s` | Peak VRAM (GB) | Logged 15m Iters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RTX 5090 (`sm_120`) | Pre-KDA Baseline | 57.89 | 58.78 | `1.00×` | 5.04 / 4.99 | 63.68 | 1.518 | 17.88 | 14,350 |
| **RTX 5090 (`sm_120`)** | **Post-KDA + Issue #1** | **32.96** | **33.59** | **`1.75×`** | **2.30 / 2.11** | 34.76 (`1.83×` est.) | 1.766 | **15.81** (`-2.08 GB`) | **26,960** (`1.88×`) |
| RTX 4090 (`sm_89`) | Pre-KDA Baseline | 60.43 | 62.13 | `1.00×` | 4.89 / 4.81 | 67.12 | 1.253 | 17.48 | 13,560 |
| **RTX 4090 (`sm_89`)** | **Post-KDA + Issue #1** | **42.71** | **43.38** | **`1.43×`** | **2.71 / 2.59** | 45.25 (`1.48×` est.) | 0.830 | **15.60** (`-1.88 GB`) | **20,590** (`1.52×`) |

---

## 2. True Observed E2E Wall-Clock Convergence, `Fast-10m` Schedule & Main Benchmark (129,487 Clips)

![Observed E2E Wall-Clock Return and Failed Clips Curves](figs/fig2_boneseed_wallclock_curves.png)

> [!NOTE]
> **Strict Process-Start-to-Checkpoint Accounting & Trainer Clock Disclosure** ([`wallclock_timing_audit.json`](../results/wallclock_timing_audit.json))
> In `gsac/sapo_train.py`, `--max-wall-mins` limits the internal pure-training loop clock (which starts after initialization, warmup, and graph capture, and saves checkpoints after crossing thresholds). From v1.1 onward, all training launchers export `MIMICDUO_PROCESS_START_EPOCH` and the trainer logs exact atomic-save completion timestamps (`process_to_ckpt_s`) to `wallclock_events.jsonl` (with optional `--max-e2e-mins`). In Table 2 below, **Part A** contains strictly `≤ 900s` observed E2E checkpoints, while **Part B** separates nominal `10m/15m` checkpoints whose actual observed delivery exceeded `600s`/`900s`. `MimicNow` rows explicitly denote **our 3-seed reproduction on 129,487 clips**, distinct from upstream [arXiv:2612.39768](https://arxiv.org/abs/2612.39768) (129,514 clips, 10 seeds).

### 2.1 `Fast-10m` Same-Schedule Per-Seed Breakdown (`s0 / s1 / s2`, 129,487 Clips, Zero Backfill)

*`scOFF` probes self-contact passively without applying robot self-contact forces; `scON` enables live self-contact physics. Missing cells are marked `—` (never treated as 0). `Fast-8m` is a separate schedule (`lr_decay=14500`, `exam_s2=35s`) and is never mixed into this table.*

| Pure-Train Node (`Fast-10m`) | Observed 6-Way Batch E2E | Standalone Warm Est. | Strict `≤ 600s` (Batch)? | MJWarp `scOFF` (`s0/s1/s2`) | MJWarp `scON` (`s0/s1/s2`) | G1CUDA 129k (`s0/s1/s2`) | LAFAN1 Ret (`n`) | Hard-Tail 2,471 Fails (`n`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6.0m` (`wall_6m.pt`) | 6.55m | 6.23m | Yes (`<=600s`) | `3 / 3 / 5` (`Ret=0.9664`) | `—` | `—` | `—` (`n=0`) | `—` (`n=0`) |
| `8.0m` (`wall_8m.pt`) | 8.55m | 8.23m | Yes (`<=600s`) | `0 / 7 / 1` (`Ret=0.9662`) | `—` | `—` | `—` (`n=0`) | `—` (`n=0`) |
| `9.7m` (`wall_9.7m.pt`) | 10.25m | 9.93m | No (`>600s`) | `1 / 2 / 0` (`Ret=0.9671`) | `6 / 7 / 2` | `3 / 0 / 0` | `0.7389` (`n=3`) | `0 / 0 / 0` (`n=3`) |
| `10.0m` (`wall_10m.pt`) | 10.56m | 10.23m | No (`>600s`) | `1 / 0 / 0` (`Ret=0.9673`) | `8 / 5 / 1` | `0 / 2 / 0` | `0.7178` (`n=3`) | `0 / 0 / 0` (`n=3`) |

### 2.2 Table 2: Main Unitree G1 BONES-SEED Benchmark (All 129,487 Clips, Deployable EMA Actor)

*Mean ± population std (`ddof=0`) when `n > 1`; std omitted when `n = 1`. Columns `Strict%`, `MPJPE`, `RootOri`, and `ActR` are evaluated under **`scOFF`**. Suffixes: `b` = observed 6-way batch E2E, `c` = observed cold fresh-Triton-cache E2E (`14.52m` warm est), `w` = warm XLA cache E2E (`XMimic v4` cold adds `+6.4m`).*

| Method (Exact Checkpoint) | `n` | Regime | WM Paradigm | VRAM | Obs. E2E / Pure | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off / On / G1C` ↓ | Strict% (`scOFF`) ↑ | MPJPE (`scOFF`, mm) ↓ | RootOri (`scOFF`, °) ↓ | SC% (`Off / On`) ↓ | ActR (`scOFF`) ↓ |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Part A — Strictly `≤ 900s` (`≤ 15.0m`) Observed Process-Start-to-Checkpoint E2E Delivery** | | | | | | | | | | | | | | |
| MimicDuo-Pelvis Fast-8m (`wall_7m.pt`, <=480s) | 3 | Sim2Real cfg | Zero-WM | 15.8G | 7.58b / 7.00m | `0.9640±0.0004` | `—` | `—` | `2.7 / — / —` | 99.832 | 18.31 | 1.76 | 0.47 / — | 0.330 |
| MimicDuo-Pelvis Fast-10m (`wall_8m.pt`, <=600s) | 3 | Sim2Real cfg | Zero-WM | 15.8G | 8.55b / 8.00m | `0.9662±0.0003` | `—` | `—` | `2.7 / — / —` | 99.859 | 17.63 | 1.69 | 0.50 / — | 0.323 |
| **MimicDuo-Pelvis 15m (`wall_14.3m.pt`, Ours)** | 3 | Sim2Real cfg | Zero-WM | 15.8G | 14.52 / 14.30m | `0.9690±0.0002` | `0.9688` | `0.9695` | `1.7 / 4.0 / 2.0` | 99.970 | 16.91 | 1.54 | 0.44 / 0.36 | 0.312 |
| **MimicDuo-Pelvis Bare (`wall_14.3m.pt`, Ours)** | 3 | Bare-Sim cfg | Zero-WM | 15.8G | 14.94c / 14.30m | `0.9740±0.0002` | `0.9725` | `0.9734` | `2.0 / 88.7 / 31.3` | 99.996 | 13.99 | 1.21 | 18.59 / 13.37 | 0.312 |
| MimicNow (Our 3-seed 15m Repro) | 3 | Sim2Real cfg | WM-Backprop | 24.1G | 14.87 / 9.72m | `0.9495±0.0021` | `0.9494` | `0.9494` | `3.3 / 4.0 / 5.0` | 99.961 | 23.79 | 2.18 | 0.57 / 0.42 | 0.352 |
| BlinkMimic v2 (Native 6.5k) | 3 | Bare-Sim cfg | WM-Backprop | 21.8G | 13.88 / 13.22m | `0.9419±0.0008` | `0.9400` | `0.9393` | `15.3 / 118.0 / 27.0` | 99.951 | 21.61 | 2.38 | 19.41 / 12.93 | 0.427 |
| **Part B — Nominal `10m / 15m` Pure-Train Reference Checkpoints (`> 600s` / `> 900s` Observed E2E)** | | | | | | | | | | | | | | |
| MimicDuo-Pelvis Fast-8m (`wall_7.7m.pt`, >480s batch) | 3 | Sim2Real cfg | Zero-WM | 15.8G | 8.28b / 7.70m | `0.9647±0.0005` | `0.9645` | `0.9650` | `6.3 / 10.3 / 5.3` | 99.828 | 18.07 | 1.75 | 0.50 / 0.40 | 0.328 |
| MimicDuo-Pelvis Fast-10m (`wall_9.7m.pt`, >600s batch) | 3 | Sim2Real cfg | Zero-WM | 15.8G | 10.25b / 9.70m | `0.9671±0.0003` | `0.9669` | `0.9675` | `1.0 / 5.0 / 1.0` | 99.867 | 17.20 | 1.64 | 0.49 / 0.40 | 0.321 |
| MimicDuo-Pelvis Fast-10m (`wall_10m.pt`, >600s batch) | 3 | Sim2Real cfg | Zero-WM | 15.8G | 10.56b / 10.00m | `0.9673±0.0003` | `0.9671` | `0.9677` | `0.3 / 4.7 / 0.7` | 99.872 | 17.17 | 1.64 | 0.49 / 0.40 | 0.321 |
| MimicDuo-Pelvis 15m (`wall_15m.pt`, >900s) | 3 | Sim2Real cfg | Zero-WM | 15.8G | 15.22 / 15.00m | `0.9692±0.0001` | `0.9691` | `0.9698` | `0.7 / 4.7 / 0.7` | 99.971 | 16.86 | 1.52 | 0.43 / 0.36 | 0.311 |
| MimicDuo-Pelvis Bare (`wall_15m.pt`, >900s) | 3 | Bare-Sim cfg | Zero-WM | 15.8G | 15.65c / 15.00m | `0.9742±0.0001` | `0.9726` | `0.9735` | `1.3 / 85.0 / 29.7` | 99.996 | 13.93 | 1.21 | 18.44 / 13.24 | 0.312 |
| NablaPO v0.1.1 (`wall_015m`, RTX 6000D*) | 3 | Bare-Sim cfg | WM-Aux | 77.1G | 15.55 / 15.00m | `0.9466±0.0007` | `0.9457` | `0.9445` | `36.3 / 67.7 / 41.0` | 99.929 | 20.02 | 4.21 | 14.43 / 9.90 | 0.455 |
| InstantTrack (`ckpt_t15m`) | 3 | Bare-Sim cfg | WM-Backprop | 22.4G | 15.67 / 15.00m | `0.9208±0.0031` | `0.9177` | `0.9183` | `80.0 / 336.7 / 161.3` | 99.836 | 24.97 | 2.71 | 20.58 / 14.09 | 0.493 |
| XMimic v4 best1 (`ckpt_t15m`, s1-s2†) | 2 | Bare-Sim cfg | WM-Backprop | 27.9G | 16.16w / 15.00m | `0.9678±0.0003` | `0.9662` | `0.9640` | `5.5 / 56.5 / 24.5` | 99.993 | 15.40 | 1.52 | 17.38 / 11.95 | 0.325 |
| XMimic v4 sim2real1 default (`ckpt_t15m`, s0) | 1 | Sim2Real cfg | WM-Backprop | 27.9G | 16.25w / 15.00m | `0.9532` | `0.9510` | `0.9502` | `13.0 / 182.0 / 19.0` | 99.979 | 18.09 | 2.06 | 17.37 / 11.54 | 0.326 |
| XMimic v4 sim2real1 official tilt (`ckpt_t15m`) | 3 | Sim2Real cfg | WM-Backprop | 27.9G | 16.25w / 15.00m | `0.9309±0.0011` | `0.9290` | `0.9264` | `11.3 / 117.3 / 18.7` | 97.639 | 17.01 | 8.90 | 17.68 / 11.78 | 0.319 |

### 2.3 World-Model Taxonomy & Protocol Summary Across All 11 Benchmarked Algorithms

Every algorithm in our benchmark belongs to one of three explicit paradigms (**zero methods use PPO**):

| Algorithm Family | WM Paradigm | Rollout / Policy Backprop | Yaw Input in Actor | Action Delay | Init State | Self-Collision Training Geometry |
| :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **`MimicDuo-Pelvis` (S2R cfg)** | **`Zero-WM`** | Real diff. physics BPTT (`G1CUDA`, `H=24`) | Yes (Pelvis 6D) | 0-step (direct PD) | `at_start_unaliased` + failure curriculum | Native CUDA G1 leg/body capsule clearance (`baked/g1_capsules_sm.bin`) |
| **`MimicDuo-Pelvis` (Bare cfg)** | **`Zero-WM`** | Real diff. physics BPTT (`G1CUDA`, `H=24`) | Yes (Pelvis 6D) | 0-step (direct PD) | Same (zero DR/obs/reset noise, `μ=1.0`) | Disabled (`--bare-sim`) |
| `SymSAPO` / `GSAC` / `NablaMimic` | **`Zero-WM`** | Real diff. physics BPTT (`G1CUDA` / `NablaEngine`) | Yes (Torso/Pelvis) | 0-step | Uniform / adaptive clip reset | None |
| `MimicNow` (Our 3-seed Repro) | **`WM-Backprop`** | Learned WM imagination BPTT (`Newton`/Warp env) | Yes (`default`) | Official MimicNow | Official MimicNow reset | Live physics SC + penalty |
| `XMimic v4` (`best1`) | **`WM-Backprop`** | Learned WM imagination BPTT (JAX/MJX) | Yes (`default`) | Official XMimic | Official XMimic reset | Disabled (`best1`) |
| `XMimic v4` (`sim2real1`) | **`WM-Backprop`** | Learned WM imagination BPTT (JAX/MJX) | No (`tilt`) / Yes (`default`) | Official `sim2real1` | Official `sim2real1` | `w_self_col=-2.0` on sparse spheres in WM imagination only |
| `BlinkMimic v2` (Native / 60m) | **`WM-Backprop`** | SuperMimic-family WM (`1024×3`, `H=32`, `wm_window=8`) | Yes (`default`) | 0-step | Failure-reset `0.3` + front share | None (floor contact reward only) |
| `InstantTrack` (15m / 60m) | **`WM-Backprop`** | Structured WM (`1024×3`, `wm_only=500`, `H=32`, Muon) | Yes (`default`) | 0-step | Failure-reset `0.3` + `eprobe` | None |
| `SuperMimic` / `PartyMimic` | **`WM-Backprop`** | Learned WM imagination BPTT | Yes (`default`) | 0-step | Official repo reset | None |
| `NablaPO v0.1.1` | **`WM-Aux`** | Diff. physics BPTT (`NablaEngine`) + auxiliary WM | Yes (`default`) | 0-step | Official NablaPO (129,418 clips) | None |

---

## 3. Live `scON` Dominance Audit, Quality / Smoothness Trade-Offs & `Bare → S2R` Analysis

![Three-Axis Pareto Quality Smoothness and Live scON Stress Test](figs/fig3_pareto_quality_smoothness.png)

### 3.1 Same-Checkpoint Live `scON` Pairwise Dominance Table (129,487 Clips)

*All four metric columns below are computed strictly under live `scON` on the exact same checkpoint (different E2E times noted — not a same-budget ranking):*

| Configuration | `n` | Obs. E2E | `scON` Return ↑ | `scON` Fails ↓ | `scON` SC% ↓ | `scON` Local MPJPE (mm) ↓ | Pairwise Relationship |
| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :--- |
| **`Pelvis S2R` (`wall_14.3m.pt`)** | 3 | `14.52m` | **`0.968826`** | **`4.0`** (`4 / 3 / 5`) | **`0.3575%`** | `16.93` | Dominates/ties `MimicNow Repro` on all 4 axes; beats `XMimic best1` on Ret/Fails/SC/VRAM/Zero-WM with `+1.12 mm` higher MPJPE |
| **`Pelvis Bare` (`wall_14.3m.pt`)** | 3 | `14.94m` cold | **`0.972466`** | `88.7` (`94 / 78 / 94`) | `13.3735%` | **`14.33`** | Beats `XMimic best1` on Return & MPJPE; worse on `scON` Fails (`88.7` vs `56.5`) and SC% (`13.37%` vs `11.95%`) |
| `XMimic v4 best1` (`ckpt_t15m`) | 2† | `16.16m` warm | `0.966202` | `56.5` (`47 / 66`) | `11.9485%` | `15.81` | Non-dominated vs `S2R` (lower MPJPE) and vs `Bare` (fewer `scON` fails/SC); requires `27.9 GB` WM & `>900s` |
| `MimicNow` (Our 3-seed 15m Repro) | 3 | `14.87m` | `0.949371` | `4.0` (`10 / 0 / 2`) | `0.4166%` | `23.82` | Strictly dominated/tied by `Pelvis S2R` on all 4 `scON` mean axes |

- **Interpretation of `scOFF → scON` vs. `Bare → S2R`**: Fixed-checkpoint `scOFF → scON` evaluation measures each policy's sensitivity to live robot-vs-robot contact impulses (`Pelvis S2R`: `1.7 → 4.0` fails, `ΔRet = -0.0002`, `SC = 0.36%`; `XMimic sim2real1 default`: `13.0 → 182.0` fails, `SC = 11.54%`). Comparing `Pelvis Bare` vs. `Pelvis S2R` illustrates the **full Sim2Real configuration trade-off** (`--bare-sim` simultaneously disables DR, obs noise, reset noise, action-rate penalty, low floor friction, and capsule SC), so we do not claim `--bare-sim` alone isolates capsule SC as a single-factor cause independent of DR/noise/friction.

---

## 4. Training Peak VRAM, Bidirectional Full-129k Parity & RTX 4090 Single-Seed Ablations

![Training VRAM, Bidirectional 129k Cross-Engine Parity and Ablations](figs/fig4_engine_vs_algo_decoupling.png)

### Table 4: Single-Seed RTX 4090 Ablations & KDA Decoupling (`n = 1` per arm, ALL 129,487 Clips)

*Every number below is read directly from the exact evaluation JSONs in `results/p4_eval/`, `results/w3_eval/`, and `results/eval_g1cuda_129k/`. Notice `Post-KDA Eq-Iter` completed 13,560 updates in `602.0s` pure train (`1.50×` vs `900.5s` Pre-KDA; process-to-final-ckpt delivery `≈ 650.6s`, MJWarp `scOFF/scON = 0/0` fails) as an independent single-seed 4090 contrast — it does not replace our 3-seed RTX 5090 conclusions, and because Issue #1 fixes and wall-clock exam/curriculum cadences also differ, quality deltas are not attributed solely to KDA.*

| 4090 Ablation Arm | `n` | Pure Wall | Iters | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off/On/G1C` ↓ | MPJPE (`scOFF`) ↓ | RootOri (`scOFF`) ↓ | SC% (`On`) ↓ | LAFAN1 ↑ | Verdict |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Pre-KDA Frozen Base (Torso, 1480D) | 1 | 15.0m | 13,560 | `0.9614` | `0.9612` | `0.9618` | `2 / 8 / 0` | 17.22 | 3.15 | 0.46% | 0.7142 | Baseline (Pre-KDA) |
| Post-KDA Eq-Iter (13.6k it, 10.0m pure / 10.8m E2E) | 1 | 10.0m | 13,560 | `0.9633` | `0.9632` | `0.9643` | `0 / 0 / 1` | 16.82 | 3.06 | 0.40% | — | KEEP (`1.50×` pure-train; `650.6s` E2E; `n=1`) |
| Post-KDA Eq-Wall (20.6k it, 15.0m pure) | 1 | 15.0m | 20,590 | `0.9638` | `0.9637` | `0.9647` | `0 / 6 / 1` | 16.80 | 3.09 | 0.39% | 0.7453 | KEEP (`+52%` iters in 15m) |
| + Pelvis Anchor & Vcom->Vb (1480D, Selected) | 1 | 15.0m | 21,100 | `0.9671` | `0.9669` | `0.9680` | `0 / 3 / 2` | 18.05 | 1.64 | 0.34% | 0.7346 | **★ SELECTED** (RootOri `3.09°→1.64°`, `0 ms` cost) |
| + Disjoint Oracle/EMA (35% Oracle, rejected) | 1 | 15.0m | 20,400 | `0.9616` | `0.9614` | `0.9622` | `7 / 23 / 8` | 17.27 | 3.13 | 0.42% | 0.6659 | REJECTED (hard-clip bias) |
| + Obs 1574D (OriHist + Full6D Goal, rejected) | 1 | 15.0m | 16,900 | `0.9613` | `0.9611` | `0.9619` | `4 / 5 / 8` | 17.16 | 3.12 | 0.45% | 0.6910 | REJECTED (`+10 ms/it` tax) |
| Combined All 3 (1574D, Sim2Real cfg) | 1 | 15.0m | 16,630 | `0.9622` | `0.9619` | `0.9624` | `3 / 12 / 3` | 18.83 | 1.76 | 0.44% | 0.6841 | Superseded by Pelvis-1480D |
| Combined Bare-Sim (0 DR/SC/noise control) | 1 | 15.0m | 16,760 | `0.9670` | `0.9651` | `0.9662` | `2 / 184 / 16` | 15.58 | 1.49 | 11.95% | 0.7036 | Full Bare-Sim config control (not single-factor causal) |

---

## 5. Extreme Long-Tail Quantiles (129k), Hard-Tail (2,471) & Zero-Shot OOD Generalization

![Hard-Tail 2471 Quantiles and Zero-Shot OOD Generalization](figs/fig5_hardtail_cdf_and_ood.png)

*Strictly same-checkpoint evaluation under deterministic MuJoCo-Warp `scOFF` (zero cross-checkpoint backfill; missing suites marked `—`).*

| Method (Exact Checkpoint) | Hard-Tail (2,471) Ret / Fail / MPJPE | LAFAN1 (40 long) Ret / Fail / MPJPE | Parkour16 (296) Ret / Fail / MPJPE | PHP5 (30) Ret / Fail / MPJPE |
| :--- | :---: | :---: | :---: | :---: |
| **`MimicDuo-Pelvis S2R` (`wall_14.3m.pt`, 14.52m)** | `0.8416` / `0.7` / `63.0` (`n=3`) | `0.7387` / `9.7` / `27.5` (`n=3`) | `0.4900` / `184.7` / `28.2` (`n=3`) | `0.5069` / `20.0` / `26.7` (`n=3`) |
| **`MimicDuo-Pelvis Bare` (`wall_14.3m.pt`, 14.94m cold)** | `0.8801` / `0.7` / `52.1` (`n=3`) | `0.7019` / `14.3` / `24.5` (`n=3`) | `0.4937` / `185.0` / `26.6` (`n=3`) | `0.5094` / `20.0` / `25.8` (`n=3`) |
| `MimicDuo-Pelvis Fast-10m` (`wall_9.7m.pt`, 10.25m batch) | `0.8276` / `0.0` / `64.6` (`n=3`) | `0.7389` / `9.7` / `28.6` (`n=3`) | — | — |
| `MimicDuo-Pelvis Fast-10m` (`wall_10m.pt`, 10.56m batch) | `0.8292` / `0.0` / `64.1` (`n=3`) | `0.7178` / `10.3` / `27.9` (`n=3`) | — | — |
| `MimicNow` (Our 3-seed 15m Repro, 14.87m) | `0.8242` / `3.3` / `64.9` (`n=3`) | `0.6763` / `13.3` / `35.5` (`n=3`) | `0.4774` / `185.0` / `33.7` (`n=3`) | `0.4896` / `20.0` / `33.3` (`n=3`) |
| `XMimic v4 best1` (`ckpt_t15m`, 16.16m, `s1,s2`†) | — | `0.6893` / `14.0` / `27.5` (`n=2`) | — | — |
| `XMimic v4 sim2real1` default (`ckpt_t15m`, 16.25m, `s0`) | `0.8423` / `12.0` / `51.6` (`n=1`) | `0.6400` / `15.0` / `30.7` (`n=1`) | `0.4822` / `185.0` / `29.0` (`n=1`) | `0.4952` / `20.0` / `28.4` (`n=1`) |
| `XMimic v4 sim2real1` tilt (`ckpt_t15m`, 16.25m) | — | `0.4974` / `13.7` / `29.8` (`n=3`) | — | — |
| `BlinkMimic v2` (Native 6.5k, 13.88m) | `0.7039` / `12.7` / `60.7` (`n=3`) | `0.6320` / `15.7` / `34.0` (`n=3`) | `0.4697` / `185.0` / `31.7` (`n=3`) | `0.4827` / `20.0` / `31.2` (`n=3`) |
| `NablaPO v0.1.1` (`wall_015m`, 15.55m*, 6000D) | `0.7391` / `28.0` / `63.6` (`n=1`) | `0.6606` / `15.0` / `31.0` (`n=3`) | — | — |
| `InstantTrack` (`ckpt_t15m`, 15.67m) | — | `0.5964` / `16.0` / `38.8` (`n=3`) | — | — |

---

## 6. 60-Minute Long-Horizon Supplement & Complete Disclosures

Full 60-minute supplement results for all 14 independent 60m baselines (including `NablaPO 60m` with all 3 seeds recovered: `Ret = 0.954061`, `Fails = 22.0` [`19 / 26 / 21`], `LAFAN1 = 0.6787`; and `XMimic v4 sim2real1 default 60m` with `LAFAN1 = —` and zero `t15m` backfill) are exported in [`tables/paper_tables.tex`](../tables/paper_tables.tex) (Table 6) and [`results/boneseed_paper_summary.json`](../results/boneseed_paper_summary.json).

### Complete Disclosure Checklist
1. **Stability & Divergences**: `XMimic v4 best1 s0` diverged to `NaN` at `8.76m` (`14,000` iters); `NablaMimic-G1CUDA s0` diverged at `19m`; `GSAC s0` suffered off-policy collapse at `55.9m`. All 12 `MimicDuo-Pelvis` seeds (`15m` S2R × 3, `15m` Bare × 3, `Fast-10m` × 3, `Fast-8m` × 3) completed with zero divergences.
2. **Dataset Fingerprint & Clip-Count Differences**: Our unified benchmark evaluates **129,487 clips / 47,343,979 frames** (metadata SHA256 fingerprint in [`results/bones_seed_fingerprint.json`](../results/bones_seed_fingerprint.json)). Upstream `MimicNow` (arXiv:2612.39768) evaluates 129,514 clips across 10 seeds; `NablaPO` trains on 129,418 clips (87 excluded / 18 extra; paired 129,400-clip intersection audit confirmed `ΔRet < 0.0002`).
3. **Hardware & VRAM Scope**: `NablaPO v0.1.1` (`77.1 GB`) and `NablaMimic-Engine` (`54.3 GB`) OOMed on 32 GB RTX 5090 and ran on 86 GB RTX 6000D.
4. **No Real-Robot Claim**: `"Sim2Real cfg"` denotes training-time DR, observation/reset noise, low floor friction, action-rate regularization, and native CUDA capsule self-collision clearance — not physical Unitree G1 hardware deployment.
5. **EMA vs. Online Gap**: On `MimicDuo-Pelvis S2R` (`wall_15m.pt`, `n=3`), the online (non-EMA) policy scores `Ret = 0.9684` (`1.3` fails) vs EMA `Ret = 0.9692` (`0.7` fails).

---

## 7. Reproducibility & Verification Artifacts
- **Figures (300 DPI)**: [fig1_engine_benchmark.png](figs/fig1_engine_benchmark.png), [fig2_boneseed_wallclock_curves.png](figs/fig2_boneseed_wallclock_curves.png), [fig3_pareto_quality_smoothness.png](figs/fig3_pareto_quality_smoothness.png), [fig4_engine_vs_algo_decoupling.png](figs/fig4_engine_vs_algo_decoupling.png), [fig5_hardtail_cdf_and_ood.png](figs/fig5_hardtail_cdf_and_ood.png)
- **LaTeX Tables (Tables 1–6)**: [paper_tables.tex](../tables/paper_tables.tex), [partA_engine_tables.tex](../tables/partA_engine_tables.tex)
- **Verified JSONs & Manifests**: [boneseed_paper_summary.json](../results/boneseed_paper_summary.json), [wallclock_timing_audit.json](../results/wallclock_timing_audit.json), [per_seed_eval_manifest.json](../results/per_seed_eval_manifest.json), [bones_seed_fingerprint.json](../results/bones_seed_fingerprint.json), [hardtail_regression_manifest.json](../results/hardtail_regression_manifest.json)
- **Architecture Verification Log**: [verification_log_sm89.txt](../tests/verification_log_sm89.txt)
