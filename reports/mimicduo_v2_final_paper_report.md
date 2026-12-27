# MimicDuo v2.0 (`MimicDuo-Pelvis` + `G1CUDA` + `KDA-v2`): Complete Paper-Writing Research Dossier

> *Auto-generated single-source master dossier (`schema_version = v2.0-paper-final-129514`). Every number is rendered programmatically from [`results/boneseed_paper_summary.json`](../results/boneseed_paper_summary.json), [`results/kda_v2_rtx5090_summary.json`](../results/kda_v2_rtx5090_summary.json), [`results/wallclock_timing_audit.json`](../results/wallclock_timing_audit.json), [`results/bones_seed_129514_fingerprint.json`](../results/bones_seed_129514_fingerprint.json), [`results/bones_seed_129514_vs_129487_audit.json`](../results/bones_seed_129514_vs_129487_audit.json), and [`bench/paper_results/`](../bench/paper_results/). Evaluated on the **exact official `129,514`-clip BONES-SEED catalog** (`catalog_sha256 = a507daa4...`) with unified warm-cache `15.0m` pure-training comparison, explicit warm-cache `MimicNow` + Native Newton/`P_init` audit, and exact `129,420` intersection parity.*

---

## Executive Summary (Paper Abstract & Headline Claims)

On a **single consumer NVIDIA RTX 5090 (`16.62 GiB` peak NVML VRAM)** with **Zero World Model (`Zero-WM`)**, **100% strictly deployable Actor (`1,480D`, zero privileged observations)**, and **full Sim2Real training configuration** (DR + obs/reset noise + low floor friction `μ=0.3` + action-rate penalty + native CUDA capsule self-collision; *training configuration only — no physical hardware deployment is claimed*):

1. **Unified `15.0m` Pure-Training Headline (`MimicDuo-Pelvis v2.0 S2R`, `wall_15m.pt`, `n=3`, Official `129,514` Clips)**: Completes **`37,010` updates (`1819.1M` env steps)** in `15.0m` pure training (with `19.3s` warm / `31.4s` cold setup overhead):
   - **MuJoCo-Warp `129,514` `scOFF`**: `Ret = 0.97054 ± 0.00028`, `Strict SR = 99.996%`, `Fails = 1.3` (`2 / 1 / 1`), `MPJPE = 16.36 mm`, `RootOri = 1.48°`, `SC = 0.42%`, `ActR = 0.305`.
   - **MuJoCo-Warp `129,514` Live `scON`**: `Ret = 0.97038 ± 0.00028`, `Fails = 4.3` (`5 / 5 / 3`), `MPJPE = 16.38 mm`, `SC = 0.35%`.
   - **Native `G1CUDA` `129,514`**: `Ret = 0.97117`, `Fails = 1.3` (`0 / 3 / 1`), `g1_stats = {nonconv: 0, con_overflow: 0}`.
   - **Hard-Tail `2,471` & Zero-Shot OOD**: `Hard-Tail = 16.3` fails (`16 / 17 / 16`, `Ret = 0.8471`), `LAFAN1 = 0.7519` (`11 / 9 / 12` fails), `Parkour16 = 0.4929`, `PHP5 = 0.5091`.
2. **2×2 Bare-Sim Fairness Control (`MimicDuo-Pelvis v2.0 Bare`, `wall_15m.pt`, `n=3`)**: Achieves **`scOFF Ret = 0.97509 ± 0.00008`** (`Fails = 4 / 0 / 0`), **`MPJPE = 13.86 mm`**, **`RootOri = 1.17°`**, `Hard-Tail = 0.8816` (`12 / 12 / 13` fails), while transparently incurring higher live `scON` fails (`88.7`) and `SC = 13.67%` due to disabling DR/noise/SC.
3. **Ultra-Fast `8.0m` Sprint (`Fast-8m v2.0`, `wall_8m.pt` & `wall_7.7m.pt`, `n=3`)**: At `8.0m` pure (`wall_8m.pt`, `19,243` updates): `scOFF Ret = 0.96748` (`Fails = 1 / 2 / 2`), `scON Ret = 0.96731` (`Fails = 6 / 5 / 3`, `SC = 0.35%`), `LAFAN1 = 0.6993`; near-8m E2E `wall_7.7m.pt` averaged `482.4s` (`8.04m`: warm `s1/s2 <=480s` at `479.7/474.0s`, `s0=493.5s` first-run cache warmup; `wall_7.5m.pt` `469.8s` mean, `wall_7m.pt` `<=451s` across all 3 seeds).
4. **Cross-Engine Validation via Official `MimicNow` & Warm-Cache `MimicNow` (`129,514`, `n=3`)**: Evaluating upstream `mimicnow_seed0..2.pt` across all 3 independent physics stacks yields near-identical returns (`Native Newton + P_init = 0.95361` [`0 / 0 / 1` fails], `MJWarp scOFF = 0.95371` [`0 / 0 / 0` fails], `MJWarp scON = 0.95356` [`0 / 0 / 0` fails], `G1CUDA = 0.95325` [`0 / 0 / 0` fails]), validating zero evaluator bias! Our warm-cache 3-seed `MimicNow` reproduction (`4,162` iters at `892s` E2E; `4,416` iters at `15.0m` pure) reproduces upstream fidelity cleanly.
5. **KDA-v2 Blackwell Systems Acceleration (`1.375×` Step / `1.379×` E2E Throughput) & Paired Sim2Sim Fidelity**: Fresh-process ABAB cut Stage-2 step time from `32.043 → 23.309 ms/it`, driving sustained RTX 5090 board power to **`548.6 W` (`95.4%` TDP, peak `567.7 W`, `sw_power_cap = 98.9%`, `0%` thermal throttle)**. Paired `G1CUDA ↔ MuJoCo-Warp` (`N=2,048 × 3` seeds on `129,514`): `ΔRet = -0.00075`, `ΔMPJPE = -0.05 mm`, Pearson `r = 0.98146`, `6144/6144` pass agreement.

---

## 1. Complete System, Method & Dataset Alignment Specification

### 1.1 `G1CUDA` Engine, `MimicDuo-Pelvis` Algorithm & Frozen Option B Hyperparameters
- **`G1CUDA` Primal-Newton Physics & Native CUDA Capsule SC**: Specialized 29-DOF Unitree G1 (`nq=36, nv=35`, `dt=5ms×4=20ms`, `G1_MAX_CONTACTS=64`, analytical SPD IFT adjoint, Issue #1/#3 fail-closed `NONCONV` + deterministic `NaN` write-back, zero spills `0 B` stack across `sm_120` & `sm_89`) + zero-copy analytic capsule clearance cost (`baked/g1_capsules_sm.bin`).
- **`MimicDuo-Pelvis` (`Zero-WM`)**: Strictly deployable Pelvis-anchored `1,480D` Actor (`obs_hist=10, full6d`, 8 sparse goals, `GoalBottleneck(512→256→64)` + `2048→1024→512→256` Pyramid MLP, exact $Z_2$ symmetry, Polar-3 `NorMuon`, Polyak EMA) + Privileged Double Scalar-Huber `V(s)` Critic (`cobs=922`, `mb_err(239)`) + `H=24` analytic physics BPTT + `OracleBranch` + 2-Stage `BonesFailureCurriculum` + `G1CudaFullLibraryExam` + `RealPhysicsEMAStream`.
- **Frozen Option B Schedules**: `15m S2R` & `15m Bare` (`lr_decay_iters=36,000, ema_ramp=5,500, exam=150/180/60s`); `Fast-8m` (`lr_decay_iters=19,500, ema_ramp=3,500, exam=75/75/35s`).

### 1.2 Official `129,514` BONES-SEED Dataset Alignment & `94 vs 67` Diff Audit (P0-3)
- **Exact Official Catalog (`results/bones_seed_129514_fingerprint.json`)**: `129,514` clips, `47,334,592` frames (`50 Hz` = `262.97` hours), `catalog_sha256 = a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1` (bit-identical to upstream `MimicNow/configs/bones_seed_paper_129514_indices.txt`).
- **Exact Symmetric Difference vs. Uni-SuperMimic `129,487` (`results/bones_seed_129514_vs_129487_audit.json`)**: `|Intersection| = 129,420`.
  - **`94` clips only in Official `129,514`**: 86 `dance_hiphop_box_step_*` + 4 `ROM_Box_*` (mistakenly removed by Uni-SuperMimic's `_box_`/`box_` substring filter) + 2 `faint_stand_up_lying_R_001__A493` + 2 `stand_up_lying_side_R_002__A475`.
  - **`67` clips only in Uni-SuperMimic `129,487`**: off-wall/bar/vault/flip clips (`flip_180_R` 10, `hook_jump_off_wall_R` 8, `kick_back` 8, `high_horizontal/vertical_handle_vertical_lever_*` 6, `vault_over_R` 4, `crawl_idle_to_idle` 4, etc.) explicitly excluded from the official 129,514 catalog.

---

## 2. Part A: Raw Engine Microbenchmark, KDA-v2 Power-Wall Telemetry & `nsys` Audit

![Part A Engine Benchmark](figs/fig1_engine_benchmark.png)

| GPU | Engine | Fwd (ms) ↓ | VJP (ms) ↓ | Fwd (sim-hr/s) ↑ | VJP (sim-hr/s) ↑ | VRAM Fwd / VJP (GB) | Cold Compile (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RTX 5090 | **G1CUDA (2×10ms)** | `1.262` | `1.889` | `72.12` | `48.18` | `0.66 / 0.71` | `0.276` |
| RTX 5090 | **G1CUDA (4×5ms)** | `2.458` | `3.706` | `37.03` | `24.56` | `0.66 / 0.74` | `0.303` |
| RTX 5090 | NablaEngine (4×5ms) | `3.954` | `5.737` | `23.02` | `15.87` | `1.62 / 2.62` | `1.712` |
| RTX 5090 | MuJoCo-Warp 4.0.1 (4×5ms) | `12.813` | `N/A` | `7.10` | `N/A` | `2.20 / N/A` | `1.637` |
| RTX 6000D | **G1CUDA (2×10ms)** | `1.657` | `2.476` | `54.94` | `36.76` | `0.64 / 0.69` | `0.259` |
| RTX 6000D | **G1CUDA (4×5ms)** | `3.236` | `4.731` | `28.13` | `19.24` | `0.64 / 0.72` | `0.260` |
| RTX 6000D | NablaEngine (4×5ms) | `4.658` | `6.877` | `19.54` | `13.24` | `1.58 / 2.58` | `0.195` |
| RTX 6000D | MuJoCo-Warp 4.0.1 (4×5ms) | `12.846` | `N/A` | `7.09` | `N/A` | `2.14 / N/A` | `1.061` |

![KDA-v2 RTX 5090 Power Telemetry, Waterfall, Throughput & Quality](figs/fig6_kda2_rtx5090_power_and_speed.png)

### 2.2 KDA-v2 Fresh-Process ABAB, Same-GPU `nsys` & 200 ms NVML Power Wall (`n=3` Exclusive `129,514` Runs)
- **4-Leg ABAB (Idle RTX 5090 GPU 4)**: Stage-1 `31.869 → 23.532 ms/it` (**`1.354×`**); Stage-2 Pure `32.043 → 23.309 ms/it` (**`1.375×`**); Stage-2 120-it Loop `34.138 → 25.552 ms/it` (**`1.336×`**).
- **Same-GPU `nsys` (Idle RTX 5090 GPU 6, `S2_iter_2`)**: Wall span `34.318 → 25.738 ms` (**`1.333×`**); `NN_GEMM_BF16_FP8` `19.00 → 14.09 ms`; multi-stream overlap **`1.20×` → `1.43×`**.
- **Warm vs. Cold Setup Overhead**: Warm setup-to-capture `19.28s` (capture `11.04s`); **cold fresh Triton cache** setup-to-capture **`31.36s`** (capture `19.43s`), keeping `wall_14.3m.pt` strictly `≤ 900s` even cold (`889.5s`).

| Run Group (Exclusive RTX 5090, `0` Foreign Apps) | `n` | Mean Power (W) | Max Power (W) | % TDP | `≥ 550 W` % | `sw_power_cap` | SM Clock (MHz) | Peak VRAM (GiB) | Primary Iters (`14.3m/7.7m`) | Final Iters (`15m/8m`, Env Steps) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1.1 Baseline (`28k` LR, `129,487`) | 2 | `533.9` | `550.4` | `92.8%` | `7.3%` | `98.0%` | `2790` | `15.71` | `25,670` (`876.3s`) | `26,930` (`1323.7M`) |
| v1.2 KDA-v2 (`28k` LR, `129,487`) | 2 | `549.4` | `569.4` | `95.5%` | `52.1%` | `99.0%` | `2776` | `16.47` | `35,390` (`870.3s`) | `37,010` (`1819.1M`) |
| **v2.0 S2R 15m (`36k` LR, `129,514`)** | 3 | **`548.6`** | **`567.7`** | **`95.4%`** | **`54.5%`** | **`98.9%`** | `2777` | `16.62` | **`35,343` (`888.2s`)** | **`37,010` (`1819.1M`)** |
| **v2.0 Bare 15m (`36k` LR, `129,514`)** | 3 | **`560.6`** | **`572.7`** | **`97.5%`** | **`78.7%`** | **`98.8%`** | `2767` | `16.57` | **`36,233` (`876.0s`)** | **`38,010` (`1868.3M`)** |
| **v2.0 Fast-8m (`19.5k` LR, `129,514`)** | 3 | **`550.8`** | **`573.4`** | **`95.8%`** | **`71.1%`** | **`97.2%`** | `2767` | `16.62` | **`18,477` (`482.4s`*)** | **`19,243` (`945.8M`)** |

*Note on `Fast-8m wall_7.7m.pt` E2E: warm seeds `s1=479.7s, s2=474.0s` are strictly `≤ 480s`; `s0=493.5s` included first-run cache warmup (mean `482.4s` / `8.04m`); `wall_7.5m.pt` averages `469.8s` and `wall_7m.pt` is `≤ 451s` across all 3 seeds.*

---

## 3. Unified `15.0m` Pure-Training Main Benchmark on Official `129,514` Clips (P0-1 + P0-2 + P0-3)

![Pure-Training Wall-Clock Convergence Curves](figs/fig2_boneseed_wallclock_curves.png)

### 3.1 Unified Main Table (Warm-Cache `15.0m` Pure Training from `iter 0`, Official `129,514` Clips — NO E2E Exclusion)

| Method (Exact Checkpoint) | `n` | Regime | WM Paradigm | VRAM | Pure Train | Setup (`W / C`) | Ret (`scOFF`) ↑ | Ret (`scON`) ↑ | Ret (`G1C`) ↑ | Fail `Off/On/G1C` ↓ | Strict% (`scOFF`) ↑ | MPJPE (`scOFF`, mm) ↓ | RootOri (`scOFF`, °) ↓ | SC% (`Off/On`) ↓ | ActR ↓ |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **MimicDuo-Pelvis v2.0 S2R (`wall_15m.pt`, Ours)** | 3 | Sim2Real cfg | **Zero-WM** | 16.6G | 15.0m | `19s / 31s` | `0.9705±0.0003` | `0.9704` | `0.9712` | `1.3 / 4.3 / 1.3` | `99.996` | `16.36` | `1.48` | `0.42 / 0.35` | `0.305` |
| **MimicDuo-Pelvis v2.0 Bare (`wall_15m.pt`, Ours)** | 3 | Bare-Sim cfg | **Zero-WM** | 16.6G | 15.0m | `19s / 31s` | `0.9751±0.0001` | `0.9735` | `0.9745` | `1.3 / 88.7 / 16.3` | `99.996` | `13.86` | `1.17` | `18.90 / 13.67` | `0.309` |
| **MimicDuo-Pelvis v2.0 Fast-8m (`wall_8m.pt`, Ours)** | 3 | Sim2Real cfg | **Zero-WM** | 16.6G | 8.0m | `19s / 31s` | `0.9675±0.0004` | `0.9673` | `0.9681` | `1.7 / 4.7 / 2.7` | `99.925` | `17.30` | `1.60` | `0.43 / 0.35` | `0.323` |
| MimicNow (Warm-Cache 15m Repro, `final.pt`) | 3 | Sim2Real cfg | WM-Backprop | 31.1G | 15.3m | `81s / 540s` | `0.9523±0.0008` | `0.9521` | `0.9518` | `0.3 / 1.3 / 0.7` | `99.977` | `23.98` | `2.03` | `0.54 / 0.39` | `0.349` |
| MimicNow (Official Anchor `seed0..2`, ref) | 3 | Sim2Real cfg | WM-Backprop | 24.1G | 13.8m† | `60s / 540s` | `0.9537±0.0011` | `0.9536` | `0.9533` | `0.0 / 0.0 / 0.0` | `99.982` | `23.67` | `2.12` | `0.52 / 0.38` | `0.347` |
| XMimic v4 best1 (`ckpt_t15m`, `s1,s2`†) | 2 | Bare-Sim cfg | WM-Backprop | 27.9G | 15.0m | `70s / 454s` | `0.9679±0.0003` | `0.9662` | `0.9640` | `5.5 / 49.5 / 27.5` | `99.993` | `15.39` | `1.52` | `17.40 / 11.95` | `0.325` |
| XMimic v4 sim2real1 default (`ckpt_t15m`, `s0`) | 1 | Sim2Real cfg | WM-Backprop | 27.9G | 15.0m | `75s / 450s` | `0.9533` | `0.9510` | `0.9503` | `9.0 / 199.0 / 9.0` | `99.981` | `18.08` | `2.06` | `17.38 / 11.54` | `0.327` |
| XMimic v4 sim2real1 tilt (`ckpt_t15m`) | 3 | Sim2Real cfg | WM-Backprop | 27.9G | 15.0m | `75s / 457s` | `0.9309±0.0011` | `0.9291` | `0.9264` | `8.3 / 111.7 / 15.0` | `97.647` | `17.00` | `8.87` | `17.70 / 11.78` | `0.319` |
| BlinkMimic v2 (Native 6.5k) | 3 | Bare-Sim cfg | WM-Backprop | 21.8G | 13.2m | `40s / 45s` | `0.9419±0.0008` | `0.9401` | `0.9394` | `15.0 / 114.0 / 25.0` | `99.952` | `21.60` | `2.38` | `19.43 / 12.93` | `0.427` |
| InstantTrack (`ckpt_t15m`) | 3 | Bare-Sim cfg | WM-Backprop | 22.4G | 15.0m | `40s / 45s` | `0.9209±0.0031` | `0.9178` | `0.9183` | `66.3 / 316.0 / 154.0` | `99.847` | `24.97` | `2.71` | `20.60 / 14.10` | `0.494` |
| NablaPO v0.1.1 (`wall_015m`, RTX 6000D*) | 3 | Bare-Sim cfg | WM-Aux | 77.1G | 15.0m | `33s / 38s` | `0.9467±0.0006` | `0.9458` | `0.9446` | `30.3 / 60.0 / 35.0` | `99.941` | `20.00` | `4.20` | `14.44 / 9.90` | `0.455` |

### 3.2 Strict `≤ 900s` / `≤ 480s` End-to-End Delivery Supplement (`129,514` Clips)

| Strict E2E Checkpoint | `n` | Regime | Obs. E2E | Pure Train | Iters | `scOFF` Ret ↑ | `scON` Ret ↑ | `G1C` Ret ↑ | Fail `Off/On/G1C` ↓ | `scON` SC% ↓ | MPJPE (mm) ↓ |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **MimicDuo v2.0 Fast-8m (`wall_7.7m.pt`, ~8m E2E*)** | 3 | Sim2Real cfg | `8.04m` | `7.70m` | `18,477` | `0.9674±0.0005` | `0.9673` | `0.9680` | `3.0 / 4.3 / 2.7` | `0.37%` | `17.27` |
| **MimicDuo v2.0 S2R (`wall_14.3m.pt`, ≤900s)** | 3 | Sim2Real cfg | `14.80m` | `14.30m` | `35,343` | `0.9702±0.0010` | `0.9701` | `0.9709` | `0.0 / 2.3 / 1.3` | `0.35%` | `16.57` |
| **MimicDuo v2.0 Bare (`wall_14.3m.pt`, ≤900s)** | 3 | Bare-Sim cfg | `14.60m` | `14.30m` | `36,233` | `0.9751±0.0001` | `0.9736` | `0.9745` | `1.7 / 81.0 / 24.7` | `13.30%` | `13.77` |
| MimicNow Warm-Cache (`at_0892s.pt`, ≤900s) | 3 | Sim2Real cfg | `14.87m` | `14.18m` | `4,162` | `0.9512±0.0009` | `0.9510` | `0.9508` | `0.3 / 1.3 / 1.7` | `0.39%` | `24.02` |
| MimicNow Official Anchor (`seed0..2`, 892.2s) | 3 | Sim2Real cfg | `14.87m` | `13.80m` | `5,027` | `0.9537±0.0011` | `0.9536` | `0.9533` | `0.0 / 0.0 / 0.0` | `0.38%` | `23.67` |
| BlinkMimic v2 (Native 6.5k, 833s) | 3 | Bare-Sim cfg | `13.88m` | `13.22m` | — | `0.9419±0.0008` | `0.9401` | `0.9394` | `15.0 / 114.0 / 25.0` | `12.93%` | `21.60` |

### 3.3 P0-2 `MimicNow` Evaluation Stack Audit: Native Newton + `P_init` vs. Unified MuJoCo-Warp & `G1CUDA` (`129,514` Clips)

> *Distinction between stacks*: `MimicNow/scripts/evaluate.py` runs **Native Newton + `P_init`** (`start_gap=0.01m` leg-clearance adjustment at clip reset), whereas our unified cross-algorithm evaluator runs **MuJoCo-Warp 4.1.0 (`scOFF`/`scON`) and `G1CUDA`** on raw un-adjusted reference start states identically across all 11 methods. Note that our earlier cold-compile `129,487` MimicNow run (`~9.7m` pure, `3,457–4,324` iters) was discarded and replaced by the fully warmed shared-cache runs below.

| `MimicNow` Checkpoint (`n=3`) | Budget | Iters (`s0/s1/s2`) | Native Newton Ret ↑ | Native Fails (`s0/s1/s2`) ↓ | Native RMSE (mm) | MJW `scOFF` Ret / Fails | MJW `scON` Ret / Fails | `G1CUDA` Ret / Fails | `129,420` Intersect Fails (`Off/On`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Official Published (`mimicnow_seed0..2.pt`)** | 892.2s E2E | `5,027` | `0.95361±0.00103` | `0.33` (`0 / 0 / 1`) | `29.17` | `0.95371` / `0.0` (`0 / 0 / 0`) | `0.95356` / `0.0` (`0 / 0 / 0`) | `0.95325` / `0.0` (`0 / 0 / 0`) | `0.0 / 0.0` |
| Warm-Cache Repro (`at_0892s.pt`) | 892.0s E2E | `4,162` (`4159/4164/4164`) | `0.95103±0.00093` | `2.00` (`2 / 2 / 2`) | `29.60` | `0.95115` / `0.3` (`1 / 0 / 0`) | `0.95099` / `1.3` (`2 / 0 / 2`) | `0.95081` / `1.7` (`2 / 0 / 3`) | `0.0 / 0.7` |
| **Warm-Cache Repro (`final.pt`, 15.0m pure)** | 15.3m pure | `4,416` (`4400/4424/4425`) | `0.95218±0.00082` | `1.00` (`0 / 3 / 0`) | `29.56` | `0.95230` / `0.3` (`0 / 0 / 1`) | `0.95214` / `1.3` (`0 / 1 / 3`) | `0.95181` / `0.7` (`0 / 0 / 2`) | `0.3 / 1.3` |

### 3.4 P0-3 Official `129,514` vs. Exact `129,420` Intersection Parity Audit

| Method (Unified `15.0m`) | `129,514` `scOFF` Ret / Fail | `129,420` `scOFF` Ret / Fail | `ΔRet` (`scOFF`) | `129,514` `scON` Ret / Fail | `129,420` `scON` Ret / Fail | `ΔRet` (`scON`) | `94`-Diff Fails (`Off/On`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| MimicDuo-Pelvis v2.0 S2R (`wall_15m.pt`, Ours) | `0.97054` / `1.3` | `0.97055` / `1.3` | `-0.00002` | `0.97038` / `4.3` | `0.97040` / `4.3` | `-0.00002` | `0.0 / 0.0` |
| MimicDuo-Pelvis v2.0 Bare (`wall_15m.pt`, Ours) | `0.97509` / `1.3` | `0.97510` / `1.3` | `-0.00001` | `0.97351` / `88.7` | `0.97353` / `87.7` | `-0.00002` | `0.0 / 1.0` |
| MimicDuo-Pelvis v2.0 Fast-8m (`wall_8m.pt`, Ours) | `0.96748` / `1.7` | `0.96750` / `1.7` | `-0.00002` | `0.96731` / `4.7` | `0.96733` / `4.7` | `-0.00002` | `0.0 / 0.0` |
| MimicNow (Warm-Cache 15m Repro, `final.pt`) | `0.95230` / `0.3` | `0.95232` / `0.3` | `-0.00003` | `0.95214` / `1.3` | `0.95217` / `1.3` | `-0.00003` | `0.0 / 0.0` |
| MimicNow (Official Anchor `seed0..2`, ref) | `0.95371` / `0.0` | `0.95374` / `0.0` | `-0.00003` | `0.95356` / `0.0` | `0.95359` / `0.0` | `-0.00003` | `0.0 / 0.0` |
| XMimic v4 best1 (`ckpt_t15m`, `s1,s2`†) | `0.96786` / `5.5` | `0.96789` / `4.5` | `-0.00003` | `0.96623` / `49.5` | `0.96627` / `48.5` | `-0.00003` | `1.0 / 1.0` |
| XMimic v4 sim2real1 default (`ckpt_t15m`, `s0`) | `0.95326` / `9.0` | `0.95330` / `9.0` | `-0.00004` | `0.95100` / `199.0` | `0.95105` / `198.0` | `-0.00004` | `0.0 / 1.0` |
| XMimic v4 sim2real1 tilt (`ckpt_t15m`) | `0.93090` / `8.3` | `0.93094` / `8.3` | `-0.00004` | `0.92907` / `111.7` | `0.92912` / `111.0` | `-0.00005` | `0.0 / 0.7` |
| BlinkMimic v2 (Native 6.5k) | `0.94193` / `15.0` | `0.94198` / `14.3` | `-0.00005` | `0.94008` / `114.0` | `0.94013` / `113.0` | `-0.00005` | `0.7 / 1.0` |
| InstantTrack (`ckpt_t15m`) | `0.92087` / `66.3` | `0.92095` / `64.7` | `-0.00008` | `0.91778` / `316.0` | `0.91785` / `314.0` | `-0.00007` | `1.7 / 2.0` |
| NablaPO v0.1.1 (`wall_015m`, RTX 6000D*) | `0.94667` / `30.3` | `0.94671` / `30.0` | `-0.00003` | `0.94578` / `60.0` | `0.94582` / `59.7` | `-0.00003` | `0.3 / 0.3` |

### 3.5 Complete Kinematics, Dynamics & Return Distribution Breakdown (All 3 v2.0 Arms on `129,514`)

| v2.0 Arm & Checkpoint (`n=3`) | Mode | `ret_min / p1 / p5 / p10 / p50 / p90` | `Alive%` | `E_g_mpjpe` (mm) | `jerr` (rad) | `E_ori_body` (°) | `E_vel` (m/s) | `E_acc` (m/s²) | `JLimViol%` | `TrqSat%` | `Clips w/ SC%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S2R 15m (`wall_15m.pt`) | `scOFF` | `0.478 / 0.8265 / 0.9056 / 0.9315 / 0.9831 / 0.9950` | `99.999%` | `54.3` | `0.0334` | `2.82°` | `0.0753` | `1.437` | `1.64%` | `0.0384%` | `16.9%` |
| S2R 15m (`wall_15m.pt`) | `scON` | `0.014 / 0.8258 / 0.9053 / 0.9312 / 0.9830 / 0.9950` | `99.998%` | `54.4` | `0.0334` | `2.83°` | `0.0754` | `1.440` | `1.65%` | `0.0386%` | `18.4%` |
| S2R 15m (`wall_14.3m.pt`, ≤900s) | `scOFF` | `0.511 / 0.8262 / 0.9049 / 0.9307 / 0.9829 / 0.9949` | `100.000%` | `55.9` | `0.0337` | `2.84°` | `0.0755` | `1.439` | `1.63%` | `0.0374%` | `16.9%` |
| S2R 15m (`wall_14.3m.pt`, ≤900s) | `scON` | `0.109 / 0.8255 / 0.9045 / 0.9305 / 0.9828 / 0.9949` | `99.999%` | `56.0` | `0.0337` | `2.85°` | `0.0756` | `1.441` | `1.64%` | `0.0376%` | `18.4%` |
| Bare 15m (`wall_15m.pt`) | `scOFF` | `0.505 / 0.8552 / 0.9165 / 0.9395 / 0.9864 / 0.9963` | `100.000%` | `43.1` | `0.0281` | `2.26°` | `0.0672` | `1.363` | `1.39%` | `0.0413%` | `61.9%` |
| Bare 15m (`wall_15m.pt`) | `scON` | `-0.004 / 0.8453 / 0.9129 / 0.9375 / 0.9854 / 0.9959` | `99.964%` | `44.0` | `0.0287` | `2.42°` | `0.0688` | `1.399` | `1.43%` | `0.0419%` | `60.6%` |
| Fast-8m (`wall_8m.pt`) | `scOFF` | `0.417 / 0.8091 / 0.8954 / 0.9247 / 0.9813 / 0.9944` | `99.999%` | `61.9` | `0.0353` | `3.00°` | `0.0791` | `1.485` | `1.82%` | `0.0362%` | `18.0%` |
| Fast-8m (`wall_8m.pt`) | `scON` | `0.328 / 0.8081 / 0.8949 / 0.9244 / 0.9812 / 0.9944` | `99.998%` | `62.0` | `0.0353` | `3.00°` | `0.0793` | `1.488` | `1.84%` | `0.0365%` | `19.3%` |
| Fast-8m (`wall_7.7m.pt`, ~8m E2E) | `scOFF` | `0.384 / 0.8087 / 0.8951 / 0.9244 / 0.9812 / 0.9944` | `99.999%` | `62.4` | `0.0352` | `3.01°` | `0.0793` | `1.486` | `1.85%` | `0.0358%` | `18.1%` |
| Fast-8m (`wall_7.7m.pt`, ~8m E2E) | `scON` | `0.262 / 0.8079 / 0.8946 / 0.9242 / 0.9811 / 0.9944` | `99.999%` | `62.5` | `0.0352` | `3.01°` | `0.0795` | `1.488` | `1.86%` | `0.0360%` | `19.4%` |

### 3.6 Full `n=3` Anytime Convergence Curves (`scOFF`, Official `129,514` Clips)

| Arm (`n=3`) | Pure / E2E (min) | Mean Iters | `scOFF` Ret ↑ | `scOFF` Fails (`s0/s1/s2`) ↓ | `Strict SR%` ↑ | `MPJPE` (mm) ↓ | `RootOri` (°) ↓ | `ret_p1` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MimicDuo S2R 15m | `2.0m / 2.46m` | `5,063` | `0.95299±0.00084` | `46.7` (`43 / 46 / 51`) | `99.714%` | `22.53` | `2.09°` | `0.7491` |
| MimicDuo S2R 15m | `3.0m / 3.46m` | `7,310` | `0.95850±0.00060` | `30.0` (`28 / 32 / 30`) | `99.798%` | `20.59` | `1.92°` | `0.7739` |
| MimicDuo S2R 15m | `5.0m / 5.47m` | `12,390` | `0.96581±0.00022` | `28.7` (`29 / 27 / 30`) | `99.943%` | `18.46` | `1.60°` | `0.8109` |
| MimicDuo S2R 15m | `6.0m / 6.48m` | `14,870` | `0.96897±0.00014` | `25.0` (`24 / 25 / 26`) | `99.961%` | `17.14` | `1.51°` | `0.8230` |
| MimicDuo S2R 15m | `8.0m / 8.48m` | `19,933` | `0.97027±0.00005` | `2.0` (`1 / 3 / 2`) | `99.996%` | `16.75` | `1.46°` | `0.8311` |
| MimicDuo S2R 15m | `10.0m / 10.49m` | `24,880` | `0.97028±0.00036` | `1.7` (`1 / 1 / 3`) | `99.995%` | `16.54` | `1.47°` | `0.8266` |
| MimicDuo S2R 15m | `12.4m / 12.90m` | `30,650` | `0.97025±0.00016` | `0.7` (`0 / 2 / 0`) | `99.994%` | `16.58` | `1.48°` | `0.8239` |
| MimicDuo S2R 15m | `14.3m / 14.80m` | `35,343` | `0.97021±0.00104` | `0.0` (`0 / 0 / 0`) | `99.997%` | `16.57` | `1.48°` | `0.8262` |
| MimicDuo S2R 15m | `15.0m / 15.52m` | `37,010` | `0.97054±0.00028` | `1.3` (`2 / 1 / 1`) | `99.996%` | `16.36` | `1.48°` | `0.8265` |
| MimicDuo Bare 15m | `2.0m / 2.25m` | `5,123` | `0.96244±0.00119` | `64.0` (`70 / 77 / 45`) | `99.919%` | `17.96` | `1.57°` | `0.7835` |
| MimicDuo Bare 15m | `3.0m / 3.26m` | `7,397` | `0.96698±0.00034` | `28.0` (`24 / 29 / 31`) | `99.972%` | `16.53` | `1.43°` | `0.8119` |
| MimicDuo Bare 15m | `5.0m / 5.26m` | `12,537` | `0.97181±0.00076` | `19.3` (`30 / 26 / 2`) | `99.985%` | `15.36` | `1.25°` | `0.8409` |
| MimicDuo Bare 15m | `6.0m / 6.27m` | `15,033` | `0.97396±0.00056` | `5.7` (`6 / 9 / 2`) | `99.995%` | `14.52` | `1.17°` | `0.8533` |
| MimicDuo Bare 15m | `8.0m / 8.28m` | `20,123` | `0.97533±0.00021` | `3.3` (`2 / 5 / 3`) | `99.997%` | `13.89` | `1.13°` | `0.8612` |
| MimicDuo Bare 15m | `10.0m / 10.29m` | `25,200` | `0.97508±0.00014` | `2.3` (`5 / 0 / 2`) | `99.996%` | `13.80` | `1.15°` | `0.8560` |
| MimicDuo Bare 15m | `12.4m / 12.70m` | `31,313` | `0.97508±0.00011` | `1.0` (`2 / 1 / 0`) | `99.998%` | `13.55` | `1.16°` | `0.8549` |
| MimicDuo Bare 15m | `14.3m / 14.60m` | `36,233` | `0.97515±0.00011` | `1.7` (`1 / 0 / 4`) | `99.995%` | `13.77` | `1.16°` | `0.8559` |
| MimicDuo Bare 15m | `15.0m / 15.32m` | `38,010` | `0.97509±0.00008` | `1.3` (`4 / 0 / 0`) | `99.996%` | `13.86` | `1.17°` | `0.8552` |
| MimicDuo Fast-8m | `2.0m / 2.29m` | `4,523` | `0.95122±0.00023` | `32.0` (`29 / 30 / 37`) | `99.731%` | `22.75` | `2.11°` | `0.7517` |
| MimicDuo Fast-8m | `3.0m / 3.30m` | `6,990` | `0.96239±0.00042` | `30.3` (`30 / 29 / 32`) | `99.821%` | `19.57` | `1.78°` | `0.7888` |
| MimicDuo Fast-8m | `4.0m / 4.30m` | `9,490` | `0.96716±0.00014` | `27.0` (`27 / 27 / 27`) | `99.886%` | `17.77` | `1.61°` | `0.8118` |
| MimicDuo Fast-8m | `5.0m / 5.31m` | `11,937` | `0.96692±0.00033` | `6.0` (`2 / 7 / 9`) | `99.916%` | `17.61` | `1.61°` | `0.8040` |
| MimicDuo Fast-8m | `6.0m / 6.32m` | `14,357` | `0.96707±0.00020` | `5.3` (`7 / 4 / 5`) | `99.917%` | `17.45` | `1.60°` | `0.8029` |
| MimicDuo Fast-8m | `7.0m / 7.32m` | `16,723` | `0.96766±0.00061` | `4.7` (`3 / 6 / 5`) | `99.916%` | `17.32` | `1.60°` | `0.8068` |
| MimicDuo Fast-8m | `7.5m / 7.83m` | `17,967` | `0.96732±0.00045` | `3.0` (`2 / 5 / 2`) | `99.922%` | `17.35` | `1.60°` | `0.8076` |
| MimicDuo Fast-8m | `7.7m / 8.04m` | `18,477` | `0.96742±0.00051` | `3.0` (`2 / 3 / 4`) | `99.917%` | `17.27` | `1.61°` | `0.8087` |
| MimicDuo Fast-8m | `8.0m / 8.34m` | `19,243` | `0.96748±0.00040` | `1.7` (`1 / 2 / 2`) | `99.925%` | `17.30` | `1.60°` | `0.8091` |
| MimicNow Warm 15m | `4.3m / 5.00m` | `1,200` | `0.91730±0.00119` | `282.0` (`191 / 279 / 376`) | `99.467%` | `28.55` | `3.08°` | `0.6179` |
| MimicNow Warm 15m | `9.3m / 10.00m` | `2,954` | `0.94132±0.00100` | `14.7` (`19 / 11 / 14`) | `99.876%` | `24.53` | `2.33°` | `0.7236` |
| MimicNow Warm 15m | `14.2m / 14.87m` | `4,162` | `0.95115±0.00094` | `0.3` (`1 / 0 / 0`) | `99.975%` | `24.02` | `2.03°` | `0.7892` |
| MimicNow Warm 15m | `15.3m / 15.95m` | `4,416` | `0.95230±0.00084` | `0.3` (`0 / 0 / 1`) | `99.977%` | `23.98` | `2.03°` | `0.7962` |

---

## 4. Live `scON` Dominance, `2×2` Fairness & Version Progression (`v1.1 → v1.2 → v2.0`)

![Pareto Quality Smoothness & Live scON Stress Test](figs/fig3_pareto_quality_smoothness.png)

| Configuration (`129,514`) | `n` | Pure Train | `scON` Return ↑ | `scON` Fails (`seeds`) ↓ | `scON` SC% ↓ | `scON` MPJPE (mm) ↓ | Pairwise Relationship |
| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :--- |
| **MimicDuo v2.0 S2R (`wall_15m.pt`)** | 3 | `15.0m` | **`0.97038`** | `4.3` (`5 / 5 / 3`) | **`0.35%`** | `16.38` | Leads `MimicNow Warm` & `Official` on Return/MPJPE/SC/VRAM/Zero-WM; beats `XMimic best1` on Ret/Fails/SC/VRAM/Zero-WM with `+0.59 mm` higher MPJPE |
| **MimicDuo v2.0 Bare (`wall_15m.pt`)** | 3 | `15.0m` | **`0.97351`** | `88.7` (`80 / 109 / 77`) | `13.67%` | **`14.20`** | Beats `XMimic best1` on Return & MPJPE (`-1.60 mm`); worse on `scON` Fails & SC% |
| **MimicDuo v2.0 Fast-8m (`wall_8m.pt`)** | 3 | **`8.0m`** | `0.96731` | `4.7` (`6 / 5 / 3`) | `0.35%` | `17.32` | Half the training budget; beats `MimicNow 15m` on Return (`+0.0152`), MPJPE, SC%, VRAM, Zero-WM |
| `XMimic v4 best1` (`ckpt_t15m`) | 2† | `15.0m` | `0.96623` | `49.5` (`41 / 58`) | `11.95%` | `15.80` | Non-dominated vs S2R (lower MPJPE) & vs Bare (fewer `scON` fails); `27.9 GB` WM |
| `MimicNow Warm-Cache` (`final.pt`) | 3 | `15.3m` | `0.95214` | `1.3` (`0 / 1 / 3`) | `0.39%` | `24.01` | Strong zero-fail survival; trailed by S2R by `+0.0182` Return & `-7.62 mm` MPJPE |
| `MimicNow Official Anchor` (`seed0..2`) | 3 | `13.8m` | `0.95356` | **`0.0`** (`0 / 0 / 0`) | `0.38%` | `23.69` | `0 / 0 / 0` fails on `scOFF`/`scON`/`G1C` (`0/0/1` Native Newton); trailed by S2R by `+0.0168` Return & `-7.31 mm` MPJPE |

---

## 5. Paired Sim2Sim Gap (`129,514`), Cross-Engine Parity & RTX 4090 Ablations

![VRAM, Bidirectional Parity & Ablations](figs/fig4_engine_vs_algo_decoupling.png)

### 5.1 Paired `G1CUDA` ↔ `MuJoCo-Warp` Sim2Sim Gap (`s2r_15m`, `wall_15m.pt`, `N = 2,048` Stratified Clips × 3 Seeds)

| Seed | G1CUDA Ret | MJWarp Ret | `ΔRet (MJW−G1C)` | `ΔMPJPE` (mm) | `ΔEg` (mm) | `ΔRootOri` (°) | Pearson `r` | Mean `|Δclip Ret|` | Pass Agreement (`both_pass / mjw_only / g1_only / both_fail`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s0` | `0.97257` | `0.97170` | `-0.00087` | `-0.02` | `-0.00` | `+0.037` | `0.97866` | `0.00275` | `2048 / 0 / 0 / 0` |
| `s1` | `0.97222` | `0.97147` | `-0.00074` | `-0.07` | `+1.74` | `+0.033` | `0.98139` | `0.00260` | `2048 / 0 / 0 / 0` |
| `s2` | `0.97214` | `0.97150` | `-0.00064` | `-0.06` | `+1.35` | `+0.033` | `0.98432` | `0.00246` | `2048 / 0 / 0 / 0` |
| **Mean (`n=3`)** | — | — | **`-0.00075`** | **`-0.05`** | **`+1.03`** | **`+0.034`** | **`0.98146`** | **`0.00260`** | **`6144 / 0 / 0 / 0` (100.00%)** |

### 5.2 Controlled Single-Seed RTX 4090 Ablations (`n = 1` per arm)

| Ablation Arm (RTX 4090) | Pure Wall | Iters | `scOFF` Ret ↑ | `scON` Ret ↑ | `G1C` Ret ↑ | Fail `Off/On/G1C` ↓ | MPJPE ↓ | RootOri ↓ | SC% (`On`) ↓ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Pre-KDA Base (Torso 1480D) | 15.0m | `13,560` | `0.9614` | `0.9612` | `0.9618` | `2 / 8 / 0` | `17.22` | `3.15°` | `0.46%` | Baseline |
| Post-KDA Eq-Iter (13.6k) | 10.0m | `13,560` | `0.9633` | `0.9632` | `0.9643` | `0 / 0 / 1` | `16.82` | `3.06°` | `0.40%` | KEEP (`1.50×` pure-train speedup) |
| Post-KDA Eq-Wall (20.6k) | 15.0m | `20,590` | `0.9638` | `0.9637` | `0.9647` | `0 / 6 / 1` | `16.80` | `3.09°` | `0.39%` | KEEP (`+52%` updates) |
| + Pelvis Anchor & Vb (1480D) | 15.0m | `21,100` | `0.9671` | `0.9669` | `0.9680` | `0 / 3 / 2` | `18.05` | `1.64°` | `0.34%` | **★ SELECTED** (RootOri `3.09°→1.64°`, `0 ms`) |
| + Disjoint Oracle/EMA (35%) | 15.0m | `20,400` | `0.9616` | `0.9614` | `0.9622` | `7 / 23 / 8` | `17.27` | `3.13°` | `0.42%` | REJECTED (hard-clip bias) |
| + Obs 1574D (OriHist+6D Goal) | 15.0m | `16,900` | `0.9613` | `0.9611` | `0.9619` | `4 / 5 / 8` | `17.16` | `3.12°` | `0.45%` | REJECTED (`+10 ms/it` tax) |
| Combined All 3 (1574D S2R) | 15.0m | `16,630` | `0.9622` | `0.9619` | `0.9624` | `3 / 12 / 3` | `18.83` | `1.76°` | `0.44%` | Superseded by Pelvis-1480D |
| Combined Bare-Sim (Control) | 15.0m | `16,760` | `0.9670` | `0.9651` | `0.9662` | `2 / 184 / 16` | `15.58` | `1.49°` | `11.95%` | Full Bare-Sim config control |

---

## 6. Hard-Tail (2,471), Zero-Shot OOD & 60-Minute Long-Horizon Supplement

![Hard-Tail Quantiles & Zero-Shot OOD](figs/fig5_hardtail_cdf_and_ood.png)

### 6.1 Hard-Tail (2,471) & Zero-Shot OOD Table (Unified `15.0m` EMA, Deterministic MJWarp `scOFF`)

| Method (Exact Checkpoint) | Hard-Tail (2,471) `Ret / Fails / MPJPE` | LAFAN1 (40 long) `Ret / Fails / MPJPE` | Parkour16 (296) `Ret / Fails / MPJPE` | PHP5 (30) `Ret / Fails / MPJPE` |
| :--- | :---: | :---: | :---: | :---: |
| **MimicDuo v2.0 S2R (`wall_15m.pt`, 15.0m)** | `0.8471` / `16.3` / `62.0` (`n=3`) | `0.7519` / `10.7` / `27.1` (`n=3`) | `0.4929` / `185.0` / `28.0` (`n=3`) | `0.5091` / `20.0` / `27.1` (`n=3`) |
| **MimicDuo v2.0 Bare (`wall_15m.pt`, 15.0m)** | `0.8816` / `12.3` / `50.9` (`n=3`) | `0.7293` / `13.7` / `25.2` (`n=3`) | `0.4965` / `185.0` / `26.5` (`n=3`) | `0.5116` / `20.0` / `25.8` (`n=3`) |
| **MimicDuo v2.0 Fast-8m (`wall_8m.pt`, 8.0m)** | `0.8337` / `14.7` / `63.4` (`n=3`) | `0.6993` / `12.3` / `28.2` (`n=3`) | `0.4881` / `185.3` / `28.8` (`n=3`) | `0.5063` / `20.0` / `28.1` (`n=3`) |
| MimicDuo v2.0 S2R (`wall_14.3m.pt`, ≤900s E2E) | `0.8476` / `15.7` / `61.8` (`n=3`) | `0.7395` / `11.7` / `27.3` (`n=3`) | `0.4920` / `184.7` / `28.1` (`n=3`) | `0.5074` / `20.0` / `27.3` (`n=3`) |
| MimicNow Warm-Cache (`final.pt`, 15.0m) | `0.8390` / `14.3` / `61.3` (`n=3`) | `0.6992` / `12.0` / `36.7` (`n=3`) | `0.4773` / `185.0` / `34.5` (`n=3`) | `0.4898` / `20.0` / `34.0` (`n=3`) |
| MimicNow Official Anchor (`seed0..2`) | `0.8453` / `15.7` / `61.2` (`n=3`) | `0.6901` / `12.7` / `35.2` (`n=3`) | `0.4777` / `185.0` / `31.6` (`n=3`) | `0.4909` / `20.0` / `31.1` (`n=3`) |
| XMimic v4 best1 (`ckpt_t15m`, 15.0m, `s1,s2`†) | — | `0.6893` / `14.0` / `27.5` (`n=2`) | — | — |
| XMimic v4 sim2real1 default (`ckpt_t15m`, 15.0m, `s0`) | `0.8423` / `12.0` / `51.6` (`n=1`) | `0.6400` / `15.0` / `30.7` (`n=1`) | `0.4822` / `185.0` / `29.0` (`n=1`) | `0.4952` / `20.0` / `28.4` (`n=1`) |
| BlinkMimic v2 (Native 6.5k, 13.2m) | `0.7039` / `12.7` / `60.7` (`n=3`) | `0.6320` / `15.7` / `34.0` (`n=3`) | `0.4697` / `185.0` / `31.7` (`n=3`) | `0.4827` / `20.0` / `31.2` (`n=3`) |
| NablaPO v0.1.1 (`wall_015m`, 15.0m*, 6000D) | `0.7391` / `28.0` / `63.6` (`n=1`) | `0.6606` / `15.0` / `31.0` (`n=3`) | — | — |
| InstantTrack (`ckpt_t15m`, 15.0m) | — | `0.5964` / `16.0` / `38.8` (`n=3`) | — | — |

---

## 7. Failure-Case Diagnostics of Remaining Failing Clips (`v2.0`, Official `129,514` Clips)

### 7.1 MimicDuo v2.0 S2R 15m (`wall_15m.pt`, `n=3`)
- **`mjwarp_scOFF`** (`4` total across 3 seeds, `4` unique clips): Top families: `high_jump_R` (2), `crossed_legs_R` (1), `rest_R` (1). Modes: `orientation_tilt_or_recovery_loss`=3, `dynamic_impact_or_height_termination`=1.
  - `s0` (2): `high_jump_R_003__A300` (119/218f, ori=10, sc=0, *orientation_tilt_or_recovery_loss*); `high_jump_R_003__A300_M` (118/218f, ori=9, sc=2, *dynamic_impact_or_height_termination*)
  - `s1` (1): `crossed_legs_R_001__A430_M` (524/816f, ori=15, sc=44, *orientation_tilt_or_recovery_loss*)
  - `s2` (1): `rest_R_001__A431_M` (861/1079f, ori=22, sc=33, *orientation_tilt_or_recovery_loss*)
- **`mjwarp_scON`** (`13` total across 3 seeds, `9` unique clips): Top families: `kneeling_stop` (6), `high_jump_R` (2), `inj_right_leg_stoop_down_R_max` (1), `faint_stand_up_lying_puke_walk_ff_180_R` (1), `flip_180_R` (1), `crossed_legs_R` (1). Modes: `dynamic_impact_or_height_termination`=9, `orientation_tilt_or_recovery_loss`=2, `live_self_collision_impulse`=2.
  - `s0` (5): `kneeling_stop_001__A022_M` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `kneeling_stop_001__A022` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `high_jump_R_003__A300` (119/218f, ori=10, sc=0, *orientation_tilt_or_recovery_loss*); `high_jump_R_003__A300_M` (118/218f, ori=9, sc=2, *dynamic_impact_or_height_termination*); `inj_right_leg_stoop_down_R_max_002__A102` (283/526f, ori=7, sc=24, *live_self_collision_impulse*)
  - `s1` (5): `kneeling_stop_001__A022_M` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `kneeling_stop_001__A022` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `faint_stand_up_lying_puke_walk_ff_180_R_001__A472` (328/806f, ori=28, sc=2, *orientation_tilt_or_recovery_loss*); `flip_180_R_005__A416` (190/310f, ori=0, sc=5, *dynamic_impact_or_height_termination*); `crossed_legs_R_001__A429_M` (522/677f, ori=5, sc=4, *dynamic_impact_or_height_termination*)
  - `s2` (3): `kneeling_stop_001__A022_M` (12/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `kneeling_stop_001__A022` (12/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `leaning_idle_003__A245` (79/556f, ori=9, sc=76, *live_self_collision_impulse*)
- **`g1cuda_129k`** (`4` total across 3 seeds, `4` unique clips): Top families: `broad_jump` (2), `crossed_legs_R` (1), `mohak_turn_000` (1). Modes: `orientation_tilt_or_recovery_loss`=2, `dynamic_impact_or_height_termination`=2.
  - `s1` (3): `broad_jump_003__A362` (161/221f, ori=14, sc=42, *orientation_tilt_or_recovery_loss*); `broad_jump_003__A362_M` (137/221f, ori=0, sc=25, *dynamic_impact_or_height_termination*); `crossed_legs_R_001__A429` (523/677f, ori=4, sc=44, *dynamic_impact_or_height_termination*)
  - `s2` (1): `mohak_turn_000_001__A030` (145/407f, ori=47, sc=36, *orientation_tilt_or_recovery_loss*)

### 7.2 MimicDuo v2.0 S2R 15m (`wall_14.3m.pt`, ≤900s E2E, `n=3`)
- **`mjwarp_scOFF`** (`0` total across 3 seeds, `0` unique clips): Top families: none. Modes: none.
- **`mjwarp_scON`** (`7` total across 3 seeds, `5` unique clips): Top families: `kneeling_stop` (4), `broad_jump` (1), `high_jump_R` (1), `dance_statuesque_opt_2` (1). Modes: `dynamic_impact_or_height_termination`=4, `orientation_tilt_or_recovery_loss`=3.
  - `s0` (2): `kneeling_stop_001__A022_M` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `kneeling_stop_001__A022` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*)
  - `s1` (2): `kneeling_stop_001__A022_M` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*); `kneeling_stop_001__A022` (10/151f, ori=0, sc=2, *dynamic_impact_or_height_termination*)
  - `s2` (3): `broad_jump_004__A359` (180/248f, ori=53, sc=8, *orientation_tilt_or_recovery_loss*); `high_jump_R_003__A395_M` (105/145f, ori=11, sc=4, *orientation_tilt_or_recovery_loss*); `dance_statuesque_opt_2_002__A465` (315/359f, ori=48, sc=20, *orientation_tilt_or_recovery_loss*)
- **`g1cuda_129k`** (`4` total across 3 seeds, `4` unique clips): Top families: `dance_latino_kick_kick_padeburee_R` (2), `broad_jump` (1), `lateral_hop_R` (1). Modes: `orientation_tilt_or_recovery_loss`=3, `dynamic_impact_or_height_termination`=1.
  - `s1` (3): `dance_latino_kick_kick_padeburee_R_002__A322_M` (312/568f, ori=29, sc=30, *orientation_tilt_or_recovery_loss*); `broad_jump_003__A362_M` (137/221f, ori=0, sc=40, *dynamic_impact_or_height_termination*); `dance_latino_kick_kick_padeburee_R_002__A322` (285/568f, ori=27, sc=22, *orientation_tilt_or_recovery_loss*)
  - `s2` (1): `lateral_hop_R_003__A360` (177/527f, ori=41, sc=31, *orientation_tilt_or_recovery_loss*)

### 7.3 MimicDuo v2.0 Fast-8m (`wall_8m.pt`, `n=3`)
- **`mjwarp_scOFF`** (`5` total across 3 seeds, `5` unique clips): Top families: `idle_one_foot_right` (2), `medium_light_two_hands_behind_low_to_behind_low_R` (2), `side_lift_360_R` (1). Modes: `orientation_tilt_or_recovery_loss`=4, `dynamic_impact_or_height_termination`=1.
  - `s0` (1): `side_lift_360_R_006__A342` (255/621f, ori=23, sc=6, *orientation_tilt_or_recovery_loss*)
  - `s1` (2): `idle_one_foot_right_003__A022_M` (536/1031f, ori=9, sc=1, *dynamic_impact_or_height_termination*); `idle_one_foot_right_003__A022` (538/1031f, ori=23, sc=2, *orientation_tilt_or_recovery_loss*)
  - `s2` (2): `medium_light_two_hands_behind_low_to_behind_low_R_001__A526` (291/297f, ori=19, sc=0, *orientation_tilt_or_recovery_loss*); `medium_light_two_hands_behind_low_to_behind_low_R_001__A526_M` (294/297f, ori=19, sc=0, *orientation_tilt_or_recovery_loss*)
- **`mjwarp_scON`** (`14` total across 3 seeds, `14` unique clips): Top families: `dance_statuesque_opt_2` (3), `side_lift_360_R` (2), `idle_one_foot_right` (2), `medium_light_two_hands_behind_low_to_behind_low_R` (2), `kneeling_stop` (1), `painful_stand_on_jog_ff_270_R` (1). Modes: `orientation_tilt_or_recovery_loss`=9, `live_self_collision_impulse`=5.
  - `s0` (6): `kneeling_stop_001__A022` (67/151f, ori=33, sc=5, *orientation_tilt_or_recovery_loss*); `side_lift_360_R_006__A342` (258/621f, ori=26, sc=6, *orientation_tilt_or_recovery_loss*); `side_lift_360_R_006__A342_M` (258/621f, ori=27, sc=6, *orientation_tilt_or_recovery_loss*); `painful_stand_on_jog_ff_270_R_001__A460_M` (329/603f, ori=8, sc=9, *live_self_collision_impulse*); `dance_statuesque_opt_2_002__A465_M` (260/359f, ori=6, sc=16, *live_self_collision_impulse*); `idle_right_R_point_dir_horizontal_right_hand_head_090_R_walk_ff_start_360_R_001__A479_M` (350/489f, ori=4, sc=33, *live_self_collision_impulse*)
  - `s1` (5): `dance_statuesque_opt_2_002__A466_M` (176/255f, ori=19, sc=20, *orientation_tilt_or_recovery_loss*); `idle_one_foot_right_003__A022_M` (537/1031f, ori=12, sc=1, *orientation_tilt_or_recovery_loss*); `idle_one_foot_right_003__A022` (538/1031f, ori=23, sc=1, *orientation_tilt_or_recovery_loss*); `injured_R_leg_walk_ff_start_270_003__A171_M` (307/452f, ori=20, sc=46, *orientation_tilt_or_recovery_loss*); `dance_statuesque_opt_2_002__A465` (264/359f, ori=8, sc=29, *live_self_collision_impulse*)
  - `s2` (3): `medium_light_two_hands_behind_low_to_behind_low_R_001__A526` (291/297f, ori=19, sc=0, *orientation_tilt_or_recovery_loss*); `medium_light_two_hands_behind_low_to_behind_low_R_001__A526_M` (294/297f, ori=19, sc=0, *orientation_tilt_or_recovery_loss*); `Sideway_Walk_Right_002__A019_M` (4415/4709f, ori=0, sc=22, *live_self_collision_impulse*)
- **`g1cuda_129k`** (`8` total across 3 seeds, `8` unique clips): Top families: `broad_jump` (2), `medium_light_two_hands_behind_low_to_behind_low_R` (2), `turn_run_360_R` (1), `side_lift_360_R` (1), `flip_180_R` (1), `idle_one_foot_right` (1). Modes: `sustained_self_contact_limb_crossing`=5, `orientation_tilt_or_recovery_loss`=3.
  - `s0` (4): `turn_run_360_R_001__A327` (91/113f, ori=22, sc=8, *orientation_tilt_or_recovery_loss*); `side_lift_360_R_005__A342` (241/606f, ori=26, sc=33, *orientation_tilt_or_recovery_loss*); `broad_jump_004__A361` (247/319f, ori=2, sc=58, *sustained_self_contact_limb_crossing*); `broad_jump_004__A361_M` (252/319f, ori=0, sc=57, *sustained_self_contact_limb_crossing*)
  - `s1` (2): `flip_180_R_005__A416` (227/310f, ori=33, sc=9, *orientation_tilt_or_recovery_loss*); `idle_one_foot_right_003__A022_M` (603/1031f, ori=35, sc=62, *sustained_self_contact_limb_crossing*)
  - `s2` (2): `medium_light_two_hands_behind_low_to_behind_low_R_001__A526` (291/297f, ori=20, sc=184, *sustained_self_contact_limb_crossing*); `medium_light_two_hands_behind_low_to_behind_low_R_001__A526_M` (291/297f, ori=19, sc=189, *sustained_self_contact_limb_crossing*)

### 7.4 MimicDuo v2.0 Bare 15m (`wall_15m.pt`, `n=3`)
- **`mjwarp_scOFF`** (`4` total across 3 seeds, `4` unique clips): Top families: `dance_pirouette` (2), `high_jump_R` (1), `medium_light_two_hands_behind_low_to_behind_low_R` (1). Modes: `dynamic_impact_or_height_termination`=2, `orientation_tilt_or_recovery_loss`=1, `sustained_self_contact_limb_crossing`=1.
  - `s0` (4): `dance_pirouette_001__A465` (166/282f, ori=8, sc=10, *dynamic_impact_or_height_termination*); `dance_pirouette_001__A465_M` (185/282f, ori=42, sc=27, *orientation_tilt_or_recovery_loss*); `high_jump_R_004__A349` (99/140f, ori=8, sc=10, *dynamic_impact_or_height_termination*); `medium_light_two_hands_behind_low_to_behind_low_R_001__A526` (295/297f, ori=13, sc=176, *sustained_self_contact_limb_crossing*)
- **`mjwarp_scON`** (`266` total across 3 seeds, `195` unique clips): Top families: `kneeling_stop` (20), `jog_avoid_bump_spin_270_R` (15), `crossed_legs_R` (15), `kneeling_loop` (10), `jog_sideway_090_stop` (9), `jog_ff_loop_270_R` (8). Modes: `live_self_collision_impulse`=196, `sustained_self_contact_limb_crossing`=42, `orientation_tilt_or_recovery_loss`=19, `dynamic_impact_or_height_termination`=9.
- **`g1cuda_129k`** (`49` total across 3 seeds, `41` unique clips): Top families: `lateral_hop_R` (11), `jog_arc_cw_loop_R_very_fast` (6), `dance_hiphop_power_step_variation_R` (6), `run_like_crazy_R` (4), `dance_pirouette` (4), `jog_arc_cw_start_R_very_fast` (3). Modes: `sustained_self_contact_limb_crossing`=20, `dynamic_impact_or_height_termination`=17, `orientation_tilt_or_recovery_loss`=12.

---

## 8. Honest Limitations, Negative Results & Threats to Validity

1. **Zero Real-Robot Deployment Claimed**: All experiments are evaluated in simulation (`MuJoCo-Warp 4.1.0` `scOFF`/`scON`, `G1CUDA`, and `Native Newton + P_init`). `"Sim2Real cfg"` denotes training-time DR, observation/reset noise, low floor friction (`μ=0.3`), action-rate regularization, and native CUDA capsule self-collision — NOT physical Unitree G1 hardware transfer.
2. **Non-Dominated Trade-Offs (Zero Cherry-Picking)**: Under live `scON` on `129,514`, `MimicDuo v2.0 S2R (wall_15m.pt)` leads `MimicNow Official` & `Warm-Cache 15m` by `+0.0168` / `+0.0182` Return and `-7.31 mm` MPJPE with Zero-WM (`16.6` vs `31.1 GB`), while Official `MimicNow` achieves `0.0` fails (`0/0/0` on `scOFF`/`scON`/`G1C`; `0/0/1` on Native Newton) vs `4.3` fails for `S2R`. Relative to `XMimic v4 best1 (t15m)`, `S2R` leads Return, Fails, SC%, VRAM, and Zero-WM while `XMimic best1` keeps `-0.59 mm` lower `scON` MPJPE; conversely `MimicDuo v2.0 Bare` beats `XMimic best1` on BOTH Return and MPJPE while incurring higher `scON` fails & SC%.
3. **Zero-Shot Parkour16 / PHP5 Ceiling**: All benchmarked methods fail on `~185/296` Parkour16 and `~20/30` PHP5 clips because those benchmarks require terrain/vaulting geometry unavailable in flat-ground tracking.
4. **Baseline Divergences & Hardware Disclosures**: `XMimic v4 best1 s0` diverged to `NaN` at `8.76m` (`n=2`); `NablaPO v0.1.1` (`77.1 GB`) and `NablaMimic-Engine` (`54.3 GB`) OOMed on 32 GB RTX 5090 and ran on 86 GB RTX 6000D. All 9 exclusive `v2.0 (129,514)` MimicDuo seeds completed with zero divergences and zero foreign GPU processes.

---

## 9. Reproducibility & Verification Index
- **All Figures (300 DPI)**: [fig1_engine_benchmark.png](figs/fig1_engine_benchmark.png), [fig2_boneseed_wallclock_curves.png](figs/fig2_boneseed_wallclock_curves.png), [fig3_pareto_quality_smoothness.png](figs/fig3_pareto_quality_smoothness.png), [fig4_engine_vs_algo_decoupling.png](figs/fig4_engine_vs_algo_decoupling.png), [fig5_hardtail_cdf_and_ood.png](figs/fig5_hardtail_cdf_and_ood.png), [fig6_kda2_rtx5090_power_and_speed.png](figs/fig6_kda2_rtx5090_power_and_speed.png)
- **LaTeX Tables**: [paper_tables.tex](../tables/paper_tables.tex), [partA_engine_tables.tex](../tables/partA_engine_tables.tex), [kda2_rtx5090_tables.tex](../tables/kda2_rtx5090_tables.tex)
- **Single-Source JSON Manifests**: [boneseed_paper_summary.json](../results/boneseed_paper_summary.json), [per_seed_eval_manifest.json](../results/per_seed_eval_manifest.json), [wallclock_timing_audit.json](../results/wallclock_timing_audit.json), [kda_v2_rtx5090_summary.json](../results/kda_v2_rtx5090_summary.json), [bones_seed_129514_fingerprint.json](../results/bones_seed_129514_fingerprint.json), [bones_seed_129514_vs_129487_audit.json](../results/bones_seed_129514_vs_129487_audit.json)
- **Clean-Checkout Regeneration Commands**:
  ```bash
  python3 scripts/analyze_partA_engine.py --out-dir release_repro_out
  python3 scripts/generate_paper_assets_v2.py --from-summary --out-dir release_repro_out
  python3 scripts/generate_kda2_assets.py --out-dir release_repro_out
  python3 scripts/generate_v2_final_dossier.py --out-dir release_repro_out
  ```
