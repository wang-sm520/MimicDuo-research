# MimicDuo (`G1CUDA`): Final Benchmark Report — Unitree G1 Whole-Body Tracking on Official BONES-SEED (129,514 Clips / 47.33M Frames)

> *Auto-generated single-source report (`schema_version = v2.0-paper-final-129514`). Every metric below is rendered programmatically from the exact same verified JSON records that produce `README.md`, `tables/paper_tables.tex`, `reports/mimicduo_v2_final_paper_report.md`, and `figs/fig1`–`fig6`.*

> [!IMPORTANT]
> **Verified Core Findings & Complete Scientific Scope (v2.0 — Official `129,514` Clips, Unified `15.0m` Pure-Train Comparison)**
> On a **single consumer RTX 5090 (`16.6 GB` NVML VRAM), with Zero World Model (`Zero-WM`), 100% deployable Actor (zero privileged observations), and full Sim2Real training configuration (DR + obs/reset noise + native CUDA capsule self-collision; *training configuration only — no physical robot deployment is claimed*)**:
> 1. **Unified `15.0m` Pure-Training Headline (`MimicDuo-Pelvis v2.0 S2R`, `wall_15m.pt`, `n=3`, Official `129,514` Clips)**:
>    - **MuJoCo-Warp `129,514` `scOFF`**: `Ret = 0.9705±0.0003`, `Fails = 1.3` (`2 / 1 / 1`), `Strict SR = 99.996%`, `MPJPE = 16.36 mm`, `RootOri = 1.48°`, `ActR = 0.305`.
>    - **MuJoCo-Warp `129,514` Live `scON`**: **`Ret = 0.97038`**, **`Fails = 4.3` (`5 / 5 / 3`)**, **`SC = 0.35%`**, `MPJPE = 16.38 mm`.
>    - **Native `G1CUDA` `129,514`**: `Ret = 0.97117`, `Fails = 1.3` (`0 / 3 / 1`), `g1_stats = {nonconv: 0, con_overflow: 0}`.
>    - **Hard-Tail `2,471` & Zero-Shot OOD**: `Hard-Tail = 16 / 17 / 16` fails (`Ret = 0.8471`), `LAFAN1 = 0.7519`.
> 2. **Honest Non-Dominated Frontier (Unified `15.0m` Pure-Train, Zero E2E Exclusion)**:
>    - Against **Warm-Cache `MimicNow 15m` (`final.pt`, `n=3`)** and **Official `MimicNow` Anchor (`seed0..2`)** on exact `129,514`: `MimicDuo v2.0 S2R` leads decisively on Return (`+0.0182` vs Warm / `+0.0168` vs Official), MPJPE (`-7.62 mm`), SC%, VRAM (`16.6` vs `31.1 GB`), Zero-WM, and OOD (`LAFAN1`), while Official `MimicNow` leads on zero-failure `scON` survival (`0.0` vs `4.3` fails).
>    - Against **`XMimic v4 best1` (`ckpt_t15m`, `15.0m pure`, `n=2†`, `27.9 GB` WM-Backprop)**: `Pelvis S2R` leads on Return (`scOFF` & `scON`), Fails (`scOFF` & `scON`), SC%, VRAM, and Zero-WM **except `scON` MPJPE is `+0.59 mm` higher**. Separately, **`Pelvis v2.0 Bare` (`wall_15m.pt`, `n=3`)** achieves **`scOFF Ret = 0.9751±0.0001`**, beating `XMimic best1` on Return and MPJPE (`14.20` vs `15.80 mm`) while incurring higher `scON` fails (`88.7` vs `49.5`) and SC%.
> 3. **Strict `≤ 900s` & Near-8m End-to-End Checkpoints**: `wall_14.3m.pt` (`14.80m` E2E, all 3 seeds strictly `≤ 900s`: `892.0 / 887.8 / 884.9s`, `scOFF=0.97021` with `0 / 0 / 0` fails, `scON=0.97006`) and `Fast-8m wall_7.7m.pt` (`8.04m` mean E2E: warm `s1/s2 <=480s` at `479.7/474.0s`, `s0=493.5s` first-run cache warmup; `wall_7m.pt <=451s` across all 3 seeds) are reported transparently alongside warm-cache `MimicNow at_0892s.pt` and `BlinkMimic v2 Native` in Section 2.2. Full v2.0 technical dossier in [`reports/mimicduo_v2_final_paper_report.md`](mimicduo_v2_final_paper_report.md).

---

## 1. Part A: Specialized G1CUDA Engine, Full-Training KDA Profiling & Issue #1/#3 Gate

![Part A Engine Benchmark & Full-Training KDA Profiling](figs/fig1_engine_benchmark.png)

### 1.1 Raw Differentiable Engine Benchmark (`bones_seed_dyn`, `W = 16,384`, 20 ms step)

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

| Arch / GPU | Stage (`W=2048, H=24`, Stage-2 Full) | Pure Step (ms) | 10-it Loop (ms) | Measured 10-it Speedup | Exam Full / Inc (s)‡ | Est. w/60s Exam (ms) | Profiler `initial_capture_s` | Peak VRAM (GB) | Logged 15m Iters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RTX 5090 (`sm_120`) | Pre-KDA Baseline | 57.89 | 58.78 | `1.00×` | 5.04 / 4.99 | 63.68 | 1.518 | 17.88 | 14,350 |
| **RTX 5090 (`sm_120`)** | **Post-KDA + Issue #1** | **32.96** | **33.59** | **`1.75×`** | **2.30 / 2.11** | 34.76 (`1.83×` est.) | 1.766 | **15.81** (`-2.08 GB`) | **26,960** (`1.88×`) |
| RTX 4090 (`sm_89`) | Pre-KDA Baseline | 60.43 | 62.13 | `1.00×` | 4.89 / 4.81 | 67.12 | 1.253 | 17.48 | 13,560 |
| **RTX 4090 (`sm_89`)** | **Post-KDA + Issue #1** | **42.71** | **43.38** | **`1.43×`** | **2.71 / 2.59** | 45.25 (`1.48×` est.) | 0.830 | **15.60** (`-1.88 GB`) | **20,590** (`1.52×`) |

---

## 2. Unified `15.0m` Pure-Training Main Benchmark on Official BONES-SEED (`129,514` Clips)

![Pure-Training Wall-Clock Return and Failed Clips Curves](figs/fig2_boneseed_wallclock_curves.png)

> [!NOTE]
> **P0-1 Strict Fairness Protocol (One Unified Main Table + Separate Setup Overhead Column)**
> All benchmarked methods are aligned side-by-side in **Table 2** on **warm-cache `15.0m` pure training from `iter 0`** on the **exact official `129,514`-clip BONES-SEED dataset** (`catalog_sha256 = a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1`; [`bones_seed_129514_fingerprint.json`](../results/bones_seed_129514_fingerprint.json)). Warm & cold startup/compile overheads are reported transparently in their own column rather than excluding any `15.0m` baseline from the Main Table.

### 2.1 Table 2: Unified Unitree G1 BONES-SEED Main Benchmark (All 129,514 Clips, Deployable EMA Actor)

| Method (Exact Checkpoint) | `n` | Regime | WM Paradigm | VRAM | Pure Train | Setup (`W / C`) | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off / On / G1C` ↓ | Strict% (`scOFF`) ↑ | MPJPE (`scOFF`, mm) ↓ | RootOri (`scOFF`, °) ↓ | SC% (`Off / On`) ↓ | ActR (`scOFF`) ↓ |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **MimicDuo-Pelvis v2.0 S2R (`wall_15m.pt`, Ours)** | 3 | Sim2Real cfg | Zero-WM | 16.6G | 15.0m | 19s / 31s | `0.9705±0.0003` | `0.9704` | `0.9712` | `1.3 / 4.3 / 1.3` | 99.996 | 16.36 | 1.48 | 0.42 / 0.35 | 0.305 |
| **MimicDuo-Pelvis v2.0 Bare (`wall_15m.pt`, Ours)** | 3 | Bare-Sim cfg | Zero-WM | 16.6G | 15.0m | 19s / 31s | `0.9751±0.0001` | `0.9735` | `0.9745` | `1.3 / 88.7 / 16.3` | 99.996 | 13.86 | 1.17 | 18.90 / 13.67 | 0.309 |
| **MimicDuo-Pelvis v2.0 Fast-8m (`wall_8m.pt`, Ours)** | 3 | Sim2Real cfg | Zero-WM | 16.6G | 8.0m | 19s / 31s | `0.9675±0.0004` | `0.9673` | `0.9681` | `1.7 / 4.7 / 2.7` | 99.925 | 17.30 | 1.60 | 0.43 / 0.35 | 0.323 |
| MimicNow (Warm-Cache 15m Repro, `final.pt`) | 3 | Sim2Real cfg | WM-Backprop | 31.1G | 15.3m | 81s / 540s | `0.9523±0.0008` | `0.9521` | `0.9518` | `0.3 / 1.3 / 0.7` | 99.977 | 23.98 | 2.03 | 0.54 / 0.39 | 0.349 |
| MimicNow (Official Anchor `seed0..2`, ref) | 3 | Sim2Real cfg | WM-Backprop | 24.1G | 13.8m† | 60s / 540s | `0.9537±0.0011` | `0.9536` | `0.9533` | `0.0 / 0.0 / 0.0` | 99.982 | 23.67 | 2.12 | 0.52 / 0.38 | 0.347 |
| XMimic v4 best1 (`ckpt_t15m`, s1-s2†) | 2 | Bare-Sim cfg | WM-Backprop | 27.9G | 15.0m | 70s / 454s | `0.9679±0.0003` | `0.9662` | `0.9640` | `5.5 / 49.5 / 27.5` | 99.993 | 15.39 | 1.52 | 17.40 / 11.95 | 0.325 |
| XMimic v4 sim2real1 default (`ckpt_t15m`, s0) | 1 | Sim2Real cfg | WM-Backprop | 27.9G | 15.0m | 75s / 450s | `0.9533` | `0.9510` | `0.9503` | `9.0 / 199.0 / 9.0` | 99.981 | 18.08 | 2.06 | 17.38 / 11.54 | 0.327 |
| XMimic v4 sim2real1 official tilt (`ckpt_t15m`) | 3 | Sim2Real cfg | WM-Backprop | 27.9G | 15.0m | 75s / 457s | `0.9309±0.0011` | `0.9291` | `0.9264` | `8.3 / 111.7 / 15.0` | 97.647 | 17.00 | 8.87 | 17.70 / 11.78 | 0.319 |
| BlinkMimic v2 (Native 6.5k) | 3 | Bare-Sim cfg | WM-Backprop | 21.8G | 13.2m | 40s / 45s | `0.9419±0.0008` | `0.9401` | `0.9394` | `15.0 / 114.0 / 25.0` | 99.952 | 21.60 | 2.38 | 19.43 / 12.93 | 0.427 |
| InstantTrack (`ckpt_t15m`) | 3 | Bare-Sim cfg | WM-Backprop | 22.4G | 15.0m | 40s / 45s | `0.9209±0.0031` | `0.9178` | `0.9183` | `66.3 / 316.0 / 154.0` | 99.847 | 24.97 | 2.71 | 20.60 / 14.10 | 0.494 |
| NablaPO v0.1.1 (`wall_015m`, RTX 6000D*) | 3 | Bare-Sim cfg | WM-Aux | 77.1G | 15.0m | 33s / 38s | `0.9467±0.0006` | `0.9458` | `0.9446` | `30.3 / 60.0 / 35.0` | 99.941 | 20.00 | 4.20 | 14.44 / 9.90 | 0.455 |

### 2.2 Table 2B: Strict `≤ 900s` / `≤ 480s` Process-Start-to-Checkpoint End-to-End Audit (`129,514` Clips)

| Method (Strict E2E Checkpoint) | `n` | Regime | Obs. E2E | Pure Train | Iters | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off / On / G1C` ↓ | SC% (`On`) ↓ | MPJPE (`scOFF`, mm) ↓ |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| MimicDuo-Pelvis v2.0 Fast-8m (`wall_7.7m.pt`, ~8m E2E*) | 3 | Sim2Real cfg | `8.04m` | `7.70m` | `18,477` | `0.9674±0.0005` | `0.9673` | `0.9680` | `3.0 / 4.3 / 2.7` | 0.37% | 17.27 |
| MimicDuo-Pelvis v2.0 S2R (`wall_14.3m.pt`, <=900s) | 3 | Sim2Real cfg | `14.80m` | `14.30m` | `35,343` | `0.9702±0.0010` | `0.9701` | `0.9709` | `0.0 / 2.3 / 1.3` | 0.35% | 16.57 |
| MimicDuo-Pelvis v2.0 Bare (`wall_14.3m.pt`, <=900s) | 3 | Bare-Sim cfg | `14.60m` | `14.30m` | `36,233` | `0.9751±0.0001` | `0.9736` | `0.9745` | `1.7 / 81.0 / 24.7` | 13.30% | 13.77 |
| MimicNow Warm-Cache (`at_0892s.pt`, <=900s) | 3 | Sim2Real cfg | `14.87m` | `14.18m` | `4,162` | `0.9512±0.0009` | `0.9510` | `0.9508` | `0.3 / 1.3 / 1.7` | 0.39% | 24.02 |
| MimicNow Official Anchor (`seed0..2`, 892.2s) | 3 | Sim2Real cfg | `14.87m` | `13.80m` | `5,027` | `0.9537±0.0011` | `0.9536` | `0.9533` | `0.0 / 0.0 / 0.0` | 0.38% | 23.67 |
| BlinkMimic v2 (Native 6.5k, 833s) | 3 | Bare-Sim cfg | `13.88m` | `13.22m` | `—` | `0.9419±0.0008` | `0.9401` | `0.9394` | `15.0 / 114.0 / 25.0` | 12.93% | 21.60 |

### 2.3 Table 2C (P0-2): `MimicNow` Warm-Cache & Native Newton + `P_init` vs. Unified Evaluation Stack Audit (`129,514` Clips)

*Explicitly distinguishes **Native Newton + `P_init`** (`scripts/evaluate.py`, `start_gap=0.01m` leg-clearance adjustment) from **Unified MuJoCo-Warp (`scOFF`/`scON`) & `G1CUDA`** (raw reference start states used identically for all 11 methods). Earlier cold-compile `129,487` repro (`~9.7m` pure, `3.5k–4.3k` iters) was discarded and replaced by the fully warmed shared-cache `129,514` runs below.*

| `MimicNow` Checkpoint (`n=3`) | Budget | Iters | Native Newton Ret ↑ | Native Fails (`s0/s1/s2`) ↓ | Native RMSE (mm) | MJW `scOFF` Ret / Fail | MJW `scON` Ret / Fail | `G1CUDA` Ret / Fail | `129,420` Intersect Fail (`Off/On`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Official Published (`mimicnow_seed0..2.pt`) | 892.2s E2E | `5,027` | `0.9536±0.0010` | `0.33` (`0 / 0 / 1`) | `29.17` | `0.9537` / `0.0` | `0.9536` / `0.0` | `0.9533` / `0.0` | `0.0 / 0.0` |
| Warm-Cache Repro (`at_0892s.pt`) | 892.0s E2E | `4,162` | `0.9510±0.0009` | `2.00` (`2 / 2 / 2`) | `29.60` | `0.9512` / `0.3` | `0.9510` / `1.3` | `0.9508` / `1.7` | `0.0 / 0.7` |
| Warm-Cache Repro (`final.pt`, 15.0m pure) | 15.0m pure | `4,416` | `0.9522±0.0008` | `1.00` (`0 / 3 / 0`) | `29.56` | `0.9523` / `0.3` | `0.9521` / `1.3` | `0.9518` / `0.7` | `0.3 / 1.3` |

### 2.4 Table 2D (P0-3): Official `129,514` vs. Exact `129,420` Intersection Parity Audit

*Exact symmetric difference between Official `129,514` and Uni-SuperMimic `129,487` ([`bones_seed_129514_vs_129487_audit.json`](../results/bones_seed_129514_vs_129487_audit.json)): `|Intersection| = 129,420`; `94` clips only in `129,514` (`86` `dance_hiphop_box_step_*`, `4` `ROM_Box_*`, `4` lying stand-ups); `67` off-wall/vault/handle/flip clips only in `129,487`. Every method exhibits `|ΔRet| < 0.0001` between `129,514` and `129,420`.*

| Method (Unified `15.0m`) | `129,514` `scOFF` Ret / Fail | `129,420` `scOFF` Ret / Fail | `ΔRet` (`scOFF`) | `129,514` `scON` Ret / Fail | `129,420` `scON` Ret / Fail | `ΔRet` (`scON`) | `94`-Diff Fails (`Off/On`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| MimicDuo-Pelvis v2.0 S2R (`wall_15m.pt`, Ours) | `0.97054` / `1.3` | `0.97055` / `1.3` | `-0.00002` | `0.97038` / `4.3` | `0.97040` / `4.3` | `-0.00002` | `0.0 / 0.0` |
| MimicDuo-Pelvis v2.0 Bare (`wall_15m.pt`, Ours) | `0.97509` / `1.3` | `0.97510` / `1.3` | `-0.00001` | `0.97351` / `88.7` | `0.97353` / `87.7` | `-0.00002` | `0.0 / 1.0` |
| MimicDuo-Pelvis v2.0 Fast-8m (`wall_8m.pt`, Ours) | `0.96748` / `1.7` | `0.96750` / `1.7` | `-0.00002` | `0.96731` / `4.7` | `0.96733` / `4.7` | `-0.00002` | `0.0 / 0.0` |
| MimicNow (Warm-Cache 15m Repro, `final.pt`) | `0.95230` / `0.3` | `0.95232` / `0.3` | `-0.00003` | `0.95214` / `1.3` | `0.95217` / `1.3` | `-0.00003` | `0.0 / 0.0` |
| MimicNow (Official Anchor `seed0..2`, ref) | `0.95371` / `0.0` | `0.95374` / `0.0` | `-0.00003` | `0.95356` / `0.0` | `0.95359` / `0.0` | `-0.00003` | `0.0 / 0.0` |
| XMimic v4 best1 (`ckpt_t15m`, s1-s2†) | `0.96786` / `5.5` | `0.96789` / `4.5` | `-0.00003` | `0.96623` / `49.5` | `0.96627` / `48.5` | `-0.00003` | `1.0 / 1.0` |
| XMimic v4 sim2real1 default (`ckpt_t15m`, s0) | `0.95326` / `9.0` | `0.95330` / `9.0` | `-0.00004` | `0.95100` / `199.0` | `0.95105` / `198.0` | `-0.00004` | `0.0 / 1.0` |
| XMimic v4 sim2real1 official tilt (`ckpt_t15m`) | `0.93090` / `8.3` | `0.93094` / `8.3` | `-0.00004` | `0.92907` / `111.7` | `0.92912` / `111.0` | `-0.00005` | `0.0 / 0.7` |
| BlinkMimic v2 (Native 6.5k) | `0.94193` / `15.0` | `0.94198` / `14.3` | `-0.00005` | `0.94008` / `114.0` | `0.94013` / `113.0` | `-0.00005` | `0.7 / 1.0` |
| InstantTrack (`ckpt_t15m`) | `0.92087` / `66.3` | `0.92095` / `64.7` | `-0.00008` | `0.91778` / `316.0` | `0.91785` / `314.0` | `-0.00007` | `1.7 / 2.0` |
| NablaPO v0.1.1 (`wall_015m`, RTX 6000D*) | `0.94667` / `30.3` | `0.94671` / `30.0` | `-0.00003` | `0.94578` / `60.0` | `0.94582` / `59.7` | `-0.00003` | `0.3 / 0.3` |

---

## 3. Live `scON` Dominance Audit, Quality / Smoothness Trade-Offs & `Bare → S2R` Analysis

![Three-Axis Pareto Quality Smoothness and Live scON Stress Test](figs/fig3_pareto_quality_smoothness.png)

### 3.1 Same-Checkpoint Live `scON` Pairwise Dominance Table (`129,514` Clips, Unified `15.0m` Pure Train)

| Configuration | `n` | Pure Train | `scON` Return ↑ | `scON` Fails ↓ | `scON` SC% ↓ | `scON` Local MPJPE (mm) ↓ | Pairwise Relationship |
| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :--- |
| **`Pelvis v2.0 S2R` (`wall_15m.pt`)** | 3 | `15.0m` | **`0.97038`** | **`4.3`** (`5 / 5 / 3`) | **`0.35%`** | `16.38` | Leads `MimicNow Warm` & `Official` on Ret/MPJPE/SC/VRAM/Zero-WM; beats `XMimic best1` on Ret/Fails/SC/VRAM/Zero-WM with `+0.59 mm` higher MPJPE |
| **`Pelvis v2.0 Bare` (`wall_15m.pt`)** | 3 | `15.0m` | **`0.97351`** | `88.7` (`80 / 109 / 77`) | `13.67%` | **`14.20`** | Beats `XMimic best1` on Return & MPJPE; worse on `scON` Fails (`88.7` vs `49.5`) and SC% |
| `XMimic v4 best1` (`ckpt_t15m`) | 2† | `15.0m` | `0.96623` | `49.5` (`41 / 58`) | `11.95%` | `15.80` | Non-dominated vs `S2R` (lower MPJPE) and vs `Bare` (fewer `scON` fails/SC); `27.9 GB` WM |
| `MimicNow Warm-Cache` (`final.pt`) | 3 | `15.3m` | `0.95214` | `1.3` (`0 / 1 / 3`) | `0.39%` | `24.01` | Strong zero-fail robustness; trailed by `S2R` on Return (`+0.0182`), MPJPE (`-7.62 mm`), SC%, VRAM, Zero-WM |
| `MimicNow Official` (`seed0..2`) | 3 | `13.8m` | `0.95356` | **`0.0`** (`0 / 0 / 0`) | `0.38%` | `23.69` | Zero fails on `scOFF`/`scON`/`G1C` (`0/0/1` on Native Newton); trailed by `S2R` by `+0.0168` Return & `-7.31 mm` MPJPE |

---

## 4. Training Peak VRAM, Bidirectional Full-129,514 Parity & RTX 4090 Single-Seed Ablations

![Training VRAM, Bidirectional 129,514 Cross-Engine Parity and Ablations](figs/fig4_engine_vs_algo_decoupling.png)

### Table 4: Single-Seed RTX 4090 Ablations & KDA Decoupling (`n = 1` per arm)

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

## 5. Extreme Long-Tail Quantiles (129,514), Hard-Tail (2,471) & Zero-Shot OOD Generalization

![Hard-Tail 2471 Quantiles and Zero-Shot OOD Generalization](figs/fig5_hardtail_cdf_and_ood.png)

| Method (Exact Checkpoint) | Hard-Tail (2,471) Ret / Fail / MPJPE | LAFAN1 (40 long) Ret / Fail / MPJPE | Parkour16 (296) Ret / Fail / MPJPE | PHP5 (30) Ret / Fail / MPJPE |
| :--- | :---: | :---: | :---: | :---: |
| **`MimicDuo-Pelvis v2.0 S2R` (`wall_15m.pt`, 15.0m)** | `0.8471` / `16.3` / `62.0` (`n=3`) | `0.7519` / `10.7` / `27.1` (`n=3`) | `0.4929` / `185.0` / `28.0` (`n=3`) | `0.5091` / `20.0` / `27.1` (`n=3`) |
| **`MimicDuo-Pelvis v2.0 Bare` (`wall_15m.pt`, 15.0m)** | `0.8816` / `12.3` / `50.9` (`n=3`) | `0.7293` / `13.7` / `25.2` (`n=3`) | `0.4965` / `185.0` / `26.5` (`n=3`) | `0.5116` / `20.0` / `25.8` (`n=3`) |
| **`MimicDuo-Pelvis v2.0 Fast-8m` (`wall_8m.pt`, 8.0m)** | `0.8337` / `14.7` / `63.4` (`n=3`) | `0.6993` / `12.3` / `28.2` (`n=3`) | `0.4881` / `185.3` / `28.8` (`n=3`) | `0.5063` / `20.0` / `28.1` (`n=3`) |
| `MimicDuo-Pelvis v2.0 S2R` (`wall_14.3m.pt`, ≤900s E2E) | `0.8476` / `15.7` / `61.8` (`n=3`) | `0.7395` / `11.7` / `27.3` (`n=3`) | `0.4920` / `184.7` / `28.1` (`n=3`) | `0.5074` / `20.0` / `27.3` (`n=3`) |
| `MimicNow` Warm-Cache (`final.pt`, 15.0m) | `0.8390` / `14.3` / `61.3` (`n=3`) | `0.6992` / `12.0` / `36.7` (`n=3`) | `0.4773` / `185.0` / `34.5` (`n=3`) | `0.4898` / `20.0` / `34.0` (`n=3`) |
| `MimicNow` Official Anchor (`seed0..2`) | `0.8453` / `15.7` / `61.2` (`n=3`) | `0.6901` / `12.7` / `35.2` (`n=3`) | `0.4777` / `185.0` / `31.6` (`n=3`) | `0.4909` / `20.0` / `31.1` (`n=3`) |
| `XMimic v4 best1` (`ckpt_t15m`, 15.0m, `s1,s2`†) | — | `0.6893` / `14.0` / `27.5` (`n=2`) | — | — |
| `XMimic v4 sim2real1` default (`ckpt_t15m`, 15.0m, `s0`) | `0.8423` / `12.0` / `51.6` (`n=1`) | `0.6400` / `15.0` / `30.7` (`n=1`) | `0.4822` / `185.0` / `29.0` (`n=1`) | `0.4952` / `20.0` / `28.4` (`n=1`) |
| `XMimic v4 sim2real1` tilt (`ckpt_t15m`, 15.0m) | — | `0.4974` / `13.7` / `29.8` (`n=3`) | — | — |
| `BlinkMimic v2` (Native 6.5k, 13.2m) | `0.7039` / `12.7` / `60.7` (`n=3`) | `0.6320` / `15.7` / `34.0` (`n=3`) | `0.4697` / `185.0` / `31.7` (`n=3`) | `0.4827` / `20.0` / `31.2` (`n=3`) |
| `NablaPO v0.1.1` (`wall_015m`, 15.0m*, 6000D) | `0.7391` / `28.0` / `63.6` (`n=1`) | `0.6606` / `15.0` / `31.0` (`n=3`) | — | — |
| `InstantTrack` (`ckpt_t15m`, 15.0m) | — | `0.5964` / `16.0` / `38.8` (`n=3`) | — | — |

---

## 6. 60-Minute Long-Horizon Supplement & Complete Disclosures

Full 60-minute supplement results (historical `129,487` evaluation across all 14 independent 60m baselines, including `NablaPO 60m` with all 3 seeds: `Ret = 0.954061`, `Fails = 22.0`) are exported in [`tables/paper_tables.tex`](../tables/paper_tables.tex) (Table 6) and [`results/boneseed_paper_summary.json`](../results/boneseed_paper_summary.json).

### Complete Disclosure Checklist
1. **Stability & Divergences**: `XMimic v4 best1 s0` diverged to `NaN` at `8.76m` (`n=2`); `NablaMimic-G1CUDA s0` diverged at `19m`; `GSAC s0` collapsed at `55.9m`. All 9 exclusive `v2.0` (`129,514`) `MimicDuo-Pelvis` seeds completed with zero divergences and zero foreign GPU processes (`foreign_hits = 0`).
2. **Dataset Alignment & Provenance**: All primary results use the **exact official `129,514`-clip BONES-SEED catalog** (`catalog_sha256 = a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1`, [`bones_seed_129514_fingerprint.json`](../results/bones_seed_129514_fingerprint.json)) with exact `129,420` intersection parity verified in Table 2D.
3. **Hardware & VRAM Scope**: `NablaPO v0.1.1` (`77.1 GB`) and `NablaMimic-Engine` (`54.3 GB`) OOMed on 32 GB RTX 5090 and ran on 86 GB RTX 6000D.
4. **No Real-Robot Claim**: `"Sim2Real cfg"` denotes training-time DR, observation/reset noise, low floor friction, action-rate regularization, and native CUDA capsule self-collision — not physical hardware deployment.

---

## 7. Reproducibility & Verification Artifacts
- **Figures (300 DPI)**: [fig1_engine_benchmark.png](figs/fig1_engine_benchmark.png), [fig2_boneseed_wallclock_curves.png](figs/fig2_boneseed_wallclock_curves.png), [fig3_pareto_quality_smoothness.png](figs/fig3_pareto_quality_smoothness.png), [fig4_engine_vs_algo_decoupling.png](figs/fig4_engine_vs_algo_decoupling.png), [fig5_hardtail_cdf_and_ood.png](figs/fig5_hardtail_cdf_and_ood.png), [fig6_kda2_rtx5090_power_and_speed.png](figs/fig6_kda2_rtx5090_power_and_speed.png)
- **LaTeX Tables**: [paper_tables.tex](../tables/paper_tables.tex), [partA_engine_tables.tex](../tables/partA_engine_tables.tex), [kda2_rtx5090_tables.tex](../tables/kda2_rtx5090_tables.tex)
- **Verified JSONs & Manifests**: [boneseed_paper_summary.json](../results/boneseed_paper_summary.json), [wallclock_timing_audit.json](../results/wallclock_timing_audit.json), [per_seed_eval_manifest.json](../results/per_seed_eval_manifest.json), [bones_seed_129514_fingerprint.json](../results/bones_seed_129514_fingerprint.json), [bones_seed_129514_vs_129487_audit.json](../results/bones_seed_129514_vs_129487_audit.json), [hardtail_regression_manifest.json](../results/hardtail_regression_manifest.json)
