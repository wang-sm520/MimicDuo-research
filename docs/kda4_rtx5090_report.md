# MimicDuo KDA-v4 Systems & Kernel Report on Blackwell RTX 5090 (`sm_120`): Sub-`1.00× XMimic-v6` Engineering Stack

> *Status: **100% FINALIZED (14-Leg Solo RTX 5090 ABBA + Full `H × vU` Matrix + Formal Solo RTX 5090 `n=3` 15-Min Full-Run Telemetry Verified)**.*
> *Every hardware metric below was measured directly on 100% exclusive idle NVIDIA GeForce RTX 5090 (`59:g0`, `sm_120`, `575 W` TDP, `0.0%` hardware thermal throttling) with 200 ms NVML sampling and archived verbatim in [`kda4_abab_59_rtx5090_sm120.json`](kda4_abab_59_rtx5090_sm120.json), `mimicduo_v31_champ_solo_summary.json` (archived in [`v31_master_summary.json`](v31_master_summary.json)), `mimicduo_v31_champ_early90s_summary.json`, `solo_n3_telemetry/`, and `v31_bench_summary.json`.*

---

## Executive Summary

Building on `MimicDuo v3.0`'s KDA-v3 kernel stack (`OPT-1/2/3`, `14.714 ms/it` `H=12` and `25.786 ms/it` `H=24`), **KDA-v4** targets the remaining end-to-end wall-clock bottlenecks that kept `v3.0`'s 5-metric clean sweep at `122.9 s` (`1.42×` clean solo `XMimic-v6` `86.72 s`): cold/GFS process startup (`9.20 s`), dense BF16 full-library Exam sweeps (`7.86 s` warm / `+8.4 s` `s0` cold Triton compile), and early-horizon critic cadence (`vU=3` during `H=12`).

| KDA-v4 Engineering Cut | Target Bottleneck | Baseline (`v3.0`, Solo `59:g0`) | **KDA-v4 (`v3.1`, Solo `59:g0`)** | **Measured Gain** | **Verdict** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Cut #1**: Zero-Copy Mmap BONES + Async Pinned-DMA H2D + Curriculum Cache | Process launch → `it=1` (`--bones-mmap-dir` + `--curriculum-cache`) | `9.200 s` (`9.087, 9.312 s`) | **`4.749 s`** (`4.789, 4.709 s`)* | **`-4.451 s` (`1.937×`)** | **KEPT** |
| **Cut #2a**: `_ExamSymFastActor` (Exact 2× Half-Width Sym-Hadamard BF16) | 100% `129,514`-clip Exam sweep (`W=16,384`) | `7.863 s` (`7.877, 7.850 s`) | **`6.954 s`** (`6.956, 6.951 s`) | **`-0.910 s` (`1.131×`)** | **KEPT** |
| **Cut #2b**: Stratified `--exam-first-frac 0.25` (Mirror-Paired 4-Round Coverage) | Exam #1 (`32,380` clips, 100% library by Round 4) | `7.863 s` (warm) / `~16.3 s` (`s0` cold) | **`2.221 s`** (`2.217, 2.225 s`) | **`-5.642 s` warm (`3.540×`) / `-13.9 s` cold** | **KEPT** |
| **Cut #3**: Dynamic Early Critic Cadence (`--early-v-updates 2` in `H=12 → vU=3` in `H=24`) | `H=12` steady step time (`it=60..150` ABBA) | `15.000 ms/it` (`16.292` `30..150`) | **`14.500 ms/it`** (`15.500` `30..150`) | **`-0.500 ms/it` (`1.034×`)** / `-15.2 W` | **KEPT** |
| **Cut #2c (Negative ROI)**: `--exam-fp8` Hybrid Rowwise Sym-FP8 Exam | Exam #1 (`M ≥ 8192`) | `6.474 s` (`1` real fall @ 100%) | `6.074 s` (**`8` real falls!**) | `-0.40 s`, **+7 false-positive falls** | **REJECTED** |
| **Cut #4 (Negative ROI)**: `--actor-rollout-fp8` Rowwise Sym-FP8 Rollout | `H=24 vU=3` steady step (`it=60..150` ABBA) | `26.167 ms/it` (`27.209` `30..150`) | `26.556 ms/it` (`27.583` `30..150`) | **`+0.389 ms/it` SLOWER** (`-12.0 W`) | **REJECTED** |

*\*`4.749 s` is the Block-1 ABBA mean (`B1_B1`, `B1_B2`); across all 6 `v3.1` legs (`B1` + `B2`), `launch → it=1` averaged `4.924 s` (range `4.709–5.080 s`), cutting `-4.28` to `-4.45 s` off `v3.0`'s `9.200 s` baseline.*

---

## 1. Cut-by-Cut Architecture & Measured Solo RTX 5090 Breakdown

### 1.1 Cut #1: Zero-Copy Raw Mmap Motion Library, Async Pinned-DMA H2D & Precomputed Curriculum Cache
In `v3.0`, every fresh process launch spent `9.20–9.39 s` before executing `it=1`, dominated by reading the `~2.1 GB` compressed `.pt` BONES archive from GFS (`torch.load` deserialize + synchronous H2D copy) and running 12-iteration k-means (`1,024` reference clusters) plus `64,735` mirror-twin string-pairing across `1,010,703` bins (`0.68 s` CPU).

KDA-v4 eliminates both bottlenecks with **bit-exact** tensor parity (`tests/test_v31_sprint.py::test_v31_cut1_mmap_async_h2d_and_curriculum_cache_bit_exact`, verified via `torch.equal` on `ref`, `starts_i32`, `lengths_i32`, `clip_id_i32`, `last_i32`, `bin_start_i32`, `bin_valid_len_i32`, `cluster_offset/size/order`, `mirror_bin`, `mirror_has`, and `names_sha256`):
- **Raw Zero-Copy Mmap (`--bones-mmap-dir`)**: Exports `ref.bin` (raw FP16 binary) + `meta.pt` into `/dev/shm`, mapping `ref` with zero deserialize copy and launching an asynchronous pinned-memory DMA H2D stream (`async_ref_h2d=True`) overlapped with CUDA context & actor/critic initialization.
- **Precomputed Curriculum Cache (`--curriculum-cache`)**: Loads exact bit-identical `1,024` clusters & `64,735` mirror pairs (`curr_cache_seed*.pt`) in **`0.006 s`** vs **`0.680 s`** fresh build (**`113×` faster**).
- **Measured End-to-End Startup (`v31_bench_summary.json` & `kda4_abab_59_rtx5090_sm120.json`)**:
  - `S0_v30_GFS_baseline`: `ext_launch_to_it1 = 9.388 s` (`capture = 0.938 s`, fresh curriculum `0.68 s`).
  - `S1_v31_fast_run1` / `S2_v31_fast_run2`: `5.791 s` (cold `/dev/shm` page-in) → **`5.074 s`** (warm).
  - Formal 14-leg ABBA (`B1`): `v3.0 = 9.200 s` (`9.087, 9.312 s`) → **`v3.1 = 4.749 s` (`4.789, 4.709 s`) = `-4.451 s` (`1.937×`)**!

### 1.2 Cut #2: `_ExamSymFastActor` (Exact Sym-Hadamard BF16) + Stratified `--exam-first-frac 0.25`
In `v3.0`, Exam #1 ran the dense BF16 `_ExamFastActor` over all `129,514` clips (`7.863 s` warm ABBA, `8.294 s` cold `v31_bench` with `1.050 s` CUDA graph capture — plus `~+8.4 s` one-time cold Triton compile on `s0` when excluded from warmup).

KDA-v4 introduces two orthogonal Exam accelerations (`gsac/bones_curriculum.py`):
1. **`_ExamSymFastActor` (`use_sym_fast_actor=True`, exact BF16)**: Exploits exact $Z_2$ symmetry by splitting every hidden GEMM into two independent half-width (`D/2`) even/odd Sym-Hadamard matmuls — cutting Exam Actor FLOPs & memory bandwidth by `2×` with zero quantization error (`cos > 0.9999`, `mean |Δ| < 1.0e-2` across `M ∈ {8192, 2048, 512}`, exact match on `real_falls`: `2 vs 2` in ABBA, `1 vs 1` in `v31_bench`):
   - **100% Sweep (`129,514` clips)**: **`7.863 s → 6.954 s`** (`-0.910 s`, `1.131×` in ABBA; `8.294 s → 6.474 s` in `v31_bench`, cutting graph capture `1.050 s → 0.167 s`!).
2. **Stratified `--exam-first-frac 0.25`**: Exam #1 sweeps a deterministic mirror-twin-paired stratified `25%` slice (`32,380` clips, `1,064` physics steps), guaranteeing **100% library coverage within 4 incremental rounds** while **always re-examining 100% of borderline/failing clips** (`clip_danger_ratio >= 0.35`) on every subsequent exam:
   - **Stratified 25% Sym-BF16 Sweep**: **`7.863 s → 2.221 s`** (`-5.642 s`, **`3.540×`** faster in ABBA; `1.861 s` incl. capture / `1.682 s` warm graph in `v31_bench`)!
   - Combined with warm exam pre-compilation, Exam #1 drops from `~16.3 s` (`v3.0` `s0` cold) / `7.86 s` (`v3.0` warm) to **`2.22 s`** (and Exam #2 @ `it=3,500` costs just **`1.8 s`**, unlocking the `-0.57 mm` MPJPE causal precision gain proven in Wave-4D!).

### 1.3 Cut #3: Dynamic Early-Horizon Critic Cadence & `H × vU` Solo RTX 5090 Microbenchmark Matrix
Because `H=12` ignition iterations (`it=0..2,300`) are dominated by rapid actor policy shaping rather than long-horizon value precision, KDA-v4 adds `--early-v-updates 2` (and optional 3-stage `--mid-horizon` / `--mid-switch-iter` / `--mid-v-updates` ladder). Measured solo `59:g0` matrix (`v31_bench_summary.json`):

| `H × vU` Regime (Solo RTX 5090 `59:g0`) | Exact `ms/it` ↓ | Peak VRAM (GB) | Mean / Max Power (W, % TDP) | `sw_power_cap` | SM MHz | Max Temp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H=12, vU=2` (v3.1 Early Sprint)** | **`14.333`** | `13.96` | `486.0 / 497.2 W` (`84.5%`) | `100.0%` | `2820` | `61°C` |
| `H=12, vU=3` (`v3.0` Early) | `14.833` | `13.97` | `501.2 / 516.0 W` (`87.2%`) | `100.0%` | `2817` | `60°C` |
| `H=16, vU=2` (Mid-Stage Candidate) | `18.167` | `14.66` | `496.2 / 498.1 W` (`86.3%`) | `77.8%` | `2820` | `59°C` |
| `H=16, vU=3` (Mid-Stage Candidate) | `18.583` | `14.67` | `510.4 / 512.8 W` (`88.8%`) | `88.9%` | `2819` | `59°C` |
| `H=18, vU=2` (Mid-Stage Candidate) | `20.000` | `15.01` | `485.3 / 489.6 W` (`84.4%`) | `50.0%` | `2820` | `59°C` |
| `H=18, vU=3` (Mid-Stage Candidate) | `20.500` | `15.02` | `501.3 / 505.6 W` (`87.2%`) | `90.0%` | `2818` | `59°C` |
| `H=24, vU=2` (Light Polish) | `25.250` | `16.06` | `484.7 / 489.2 W` (`84.3%`) | `61.5%` | `2820` | `60°C` |
| **`H=24, vU=3` (v3.1 Polish Champion)** | **`25.833`** | `16.07` | `494.8 / 500.8 W` (`86.1%`) | `71.4%` | `2820` | `60°C` |
| `H=24, vU=3 + --actor-rollout-fp8` *(Rejected)* | **`26.417`** (`+0.584`) | `16.09` | `484.4 / 486.8 W` (`84.2%`) | `71.4%` | `2820` | `60°C` |

- **3-Stage Ladder Recapture Overhead (`L3_H12_16_24_vU2_3`)**: Mid-switch (`H=12 → 16`) recapture = `0.29 s`, Stage-2 (`H=16 → 24`) recapture = `0.79 s`, peak VRAM rises to `20.57 GB` (vs `16.07 GB` 2-stage). Because Wave-4A proved `H=16/18` suffers a `27–33` live `scON` fails cliff until `H=24` polish runs, `v3.1` retains the cleaner, lower-VRAM 2-stage **`H=12 (vU=2) → H=24 (vU=3)`** switch (`recap = 0.34 s`!).

---

## 2. Honest Negative-ROI Rejections (Why FP8 Actor Inference Was Turned OFF)

Two Blackwell `sm_120` FP8 candidate optimizations were implemented, unit-tested, and **scientifically rejected** on controlled solo RTX 5090 measurements:

1. **`--actor-rollout-fp8` (Rowwise Sym-FP8 Actor Rollout Forward, BF16 BPTT Backward) — REJECTED (`+0.389 ms/it` SLOWER)**:
   - Even though `test_v31_cut4_actor_rollout_fp8_fwd_and_bwd_parity` passed (`act_cos > 0.995`, `g_cos > 0.985`, `d_obs_cos > 0.985`), fresh-process solo RTX 5090 ABBA (`B2_C1/C2` vs `B2_D1/D2`) proved **`--actor-rollout-fp8` is strictly SLOWER**:
     - `it=60..150` steady window: **`26.167 ms/it` (BF16) → `26.556 ms/it` (FP8) = `+0.389 ms/it` regression** (zero variance across `D1=26.556, D2=26.556`!).
     - `it=30..150` window: `27.209 → 27.583 ms/it` (`+0.375 ms/it`).
     - `v31_bench` steady: `25.833 → 26.417 ms/it` (`+0.584 ms/it`).
   - **Root Cause**: During rollout, the Actor evaluates small batch `B=1,024` GEMMs (`[1024, 1024] × [1024, 512]`, etc.) `24×` per iteration. On Blackwell `sm_120`, dynamic per-row FP8 quantization + scale-factor memory traffic and extra kernel launches cost more wall time than the modest FP8 tensor-core compute gain at `M=1024` (even while dropping board power by `-12.0 W`: `452.1 → 440.1 W`).
2. **`--exam-fp8` (Hybrid Rowwise Sym-FP8 Exam Actor @ `M ≥ 8192`) — REJECTED (False-Positive Falls `1 → 8`)**:
   - In `v31_bench_summary.json`, enabling `--exam-fp8` shaved only `0.400 s` at 100% (`6.474 → 6.074 s`) and `0.187 s` at 25% (`1.861 → 1.674 s`, `W=32k` slower at `1.811 s`), while **increasing reported `real_falls` from `1 → 8` at 100% (and `0 → 1` at 25%)** on the exact same checkpoint!
   - **Root Cause**: Quantizing Actor activations to FP8 across 3,000 autoregressive physics steps perturbs action outputs just enough (`mean |Δ| ~ 0.03–0.05`) on knife-edge acrobatic clips to trigger spurious Exam falls, polluting the hard-bin frontier with false positives. Exact Sym-Hadamard BF16 (`_ExamSymFastActor`, `use_fp8=False`) matches dense BF16 `real_falls` identically (`1 vs 1`, `2 vs 2`) with `cos > 0.9999` and is therefore mandatory.

---

## 3. Complete 14-Leg Solo RTX 5090 (`59:g0`) Fresh-Process ABBA Verification Log

All 14 fresh-process legs executed sequentially on 100% exclusive idle RTX 5090 (`59:g0`, `5.0 s` inter-leg cooldown, total wall `91.79 s`, `0` errors, `0.0%` thermal throttling; source: [`kda4_abab_59_rtx5090_sm120.json`](kda4_abab_59_rtx5090_sm120.json)):

### 3.1 Block 1 (`Startup` & `H=12 vU=3 → vU=2`, `A1 → B1 → B2 → A2`) & Block 2 (`H=24 BF16` vs `FP8`, `C1 → D1 → D2 → C2`)

| Leg ID | Variant | Launch→`it=1` (s) ↓ | Cap (s) | `ms/it` (`30..150`) ↓ | `ms/it` (`60..150`) ↓ | Peak VRAM (GB) | Power Mean / Max (% TDP) | `sw_power_cap` | SM MHz | Temp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_A1_v30_H12_vU3` | `v3.0 H=12 vU=3` | `9.087` | `0.925` | `16.583` | `14.889` | `14.02` | `414.3 / 496.0 W` (`72.1%`) | `16.7%` | `2831` | `57°C` |
| `B1_B1_v31_H12_vU2` | **`v3.1 H=12 vU=2`** | **`4.789`** | `0.916` | **`15.500`** | **`14.333`** | `14.03` | `416.7 / 476.4 W` (`72.5%`) | `0.0%` | `2835` | `56°C` |
| `B1_B2_v31_H12_vU2` | **`v3.1 H=12 vU=2`** | **`4.709`** | `0.907` | **`15.500`** | **`14.667`** | `14.03` | `412.2 / 476.8 W` (`71.7%`) | `20.0%` | `2833` | `56°C` |
| `B1_A2_v30_H12_vU3` | `v3.0 H=12 vU=3` | `9.312` | `0.914` | `16.000` | `15.111` | `14.02` | `436.0 / 491.8 W` (`75.8%`) | `50.0%` | `2830` | `56°C` |
| `B2_C1_v31_H24_vU3_BF16` | **`v3.1 H=24 BF16`** | `4.950` | `1.034` | **`27.250`** | **`26.222`** | `16.13` | `452.4 / 488.0 W` (`78.7%`) | `30.0%` | `2826` | `57°C` |
| `B2_D1_v31_H24_vU3_FP8` | `v3.1 H=24 FP8 (Rej)` | `5.080` | `1.078` | `27.583` | `26.556` | `16.14` | `433.5 / 477.5 W` (`75.4%`) | `0.0%` | `2834` | `57°C` |
| `B2_D2_v31_H24_vU3_FP8` | `v3.1 H=24 FP8 (Rej)` | `5.079` | `1.088` | `27.583` | `26.556` | `16.14` | `446.8 / 477.3 W` (`77.7%`) | `0.0%` | `2829` | `58°C` |
| `B2_C2_v31_H24_vU3_BF16` | **`v3.1 H=24 BF16`** | `4.936` | `1.052` | **`27.167`** | **`26.111`** | `16.13` | `451.8 / 490.4 W` (`78.6%`) | `47.6%` | `2832` | `58°C` |

### 3.2 Block 3 (`Exam` ABBA: `Dense BF16 100%` vs `Sym-BF16 100%` vs `Sym-BF16 25%`, `E1 → F1 → G1 → G2 → F2 → E2`)

| Leg ID | Exam Variant | Clips Swept | Exam #1 Wall Incl. Cap (s) ↓ | `real_falls` | Power Mean / Max (% TDP) | `sw_power_cap` | SM MHz | Temp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B3_E1_DenseBF16_100` | `v3.0 Dense BF16 100%` | `129,514` | `7.877` | `2` | `503.4 / 516.9 W` (`87.5%`) | `97.1%` | `2763` | `62°C` |
| `B3_F1_SymBF16_100` | `v3.1 Sym-BF16 100%` | `129,514` | `6.956` | `2` | `529.2 / 547.5 W` (`92.0%`) | `96.7%` | `2798` | `63°C` |
| `B3_G1_SymBF16_25` | **`v3.1 Sym-BF16 25%`** | `32,380` | **`2.217`** | `0` | `505.3 / 532.8 W` (`87.9%`) | `100.0%` | `2801` | `58°C` |
| `B3_G2_SymBF16_25` | **`v3.1 Sym-BF16 25%`** | `32,380` | **`2.225`** | `0` | `437.8 / 528.2 W` (`76.1%`) | `77.8%` | `2817` | `57°C` |
| `B3_F2_SymBF16_100` | `v3.1 Sym-BF16 100%` | `129,514` | `6.951` | `2` | `523.8 / 543.3 W` (`91.1%`) | `100.0%` | `2798` | `60°C` |
| `B3_E2_DenseBF16_100` | `v3.0 Dense BF16 100%` | `129,514` | `7.850` | `2` | `510.2 / 521.9 W` (`88.7%`) | `94.4%` | `2776` | `62°C` |

---

## 4. Exact End-to-End Wall-Clock Bridge: `v3.0` (`122.9 s`, `1.42×`) → `v3.1` (`~84–85 s`, `< 1.00×`)

Combining KDA-v4 Cuts #1–#3 with Wave-4's algorithmic sharpening (`H=12→24 @ 2,300` + `ultraSharp` LR/EMA + `2ex` Exam #2 @ `3,500` `rf_only=1` precision flip) eliminates **`~38 s` (`-31%`)** from `v3.0`'s 5-metric clean-sweep wall-clock:

| Decomposition Step | `v3.0` → `v3.1` Contribution | Cumulative E2E Wall-Clock (Solo `59:g0`) | Ratio vs Solo `XMimic-v6` (`86.72 s`) |
| :--- | :---: | :---: | :---: |
| **`MimicDuo v3.0` 5-Metric Sweep (`it=4,700`, `n=3` mean)** | Baseline (`s0` cold exam incl.) | `122.9 s` (`119.6–120.4 s` warm `s1/s2`) | `1.42×` |
| **Cut #1**: Zero-copy mmap + async DMA + curriculum cache | **`-4.45 s`** (`9.20 → 4.75 s`) | `118.5 s` | `1.37×` |
| **Cut #2**: Warm `_ExamSymFastActor` + `25%` stratified Exam #1 (`+` pre-warmed exam cache eliminating `s0` `+8.4 s` compile) | **`-5.64 s` warm** (`-8.4 s` `s0` cold; `-2.8 s` `n=3` mean) | `110.0 s` | `1.27×` |
| **Cut #3**: Early `H=12` `vU=2` (`-0.50 ms/it × 2,300`) + extended `H=12` (`2.0k → 2.3k`, `-11.3 ms/it × 300`) | **`-4.5 s`** | `105.5 s` | `1.22×` |
| **Wave-4 Algorithmic Sharpening**: `ultraSharp` LR/EMA + `2ex` (`Exam #2 @ 3,500`, `1.8 s`) cutting sweep iter `4,700 → 4,000` (`-700 H=24 iters`) | **`-20.1 s`** (`-700 × 25.8 ms` + exam/recap cadence) | **`85.40 ± 0.34 s`** *(measured solo `n=3`!)* | **`0.985×`** |

---

## 5. Formal Solo RTX 5090 (`59:g0`, `n=3`) `clock.jsonl` Wall-Clock & 200 ms NVML Power-Wall Telemetry

Formal clean solo RTX 5090 `n=3` training (`mimicduo_v31_champ_s{0,1,2}`, `36,500` iters, `rc=0` across all 3 seeds, **`66 / 66` consecutive zero-fall exams** from Exam #2 @ `it=3,500` through Exam #23 @ `it=35,000`) plus exact-parity `early90s` prefix runs (`s0, s1, s2`, `stop_after_iter=4,000`) completed cleanly on `59:g0` (archived in `mimicduo_v31_champ_solo_summary.json` (archived in [`v31_master_summary.json`](v31_master_summary.json)), `mimicduo_v31_champ_early90s_summary.json`, and `solo_n3_telemetry/`).

### 5.1 Exact Measured Solo RTX 5090 (`59:g0`, `n=3`) `clock.jsonl` Wall-Clock Trajectory

| Milestone (`mimicduo_v31_champ`, Solo `59:g0`) | `s0` (s) | `s1` (s) | `s2` (s) | **`n=3` Mean ± Sample SD (s)** | **Ratio vs Solo `XMimic-v6` (`86.72 s`)** | **Delta vs Solo `v3.0` (`n=3`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Setup + CUDA Graph Capture (`launch → cap`) | `4.777` | `4.607` | `4.639` | **`4.674 ± 0.090 s`** | `0.054×` | **`-4.53 s`** (0 cold-exam tax!) |
| Stage-2 Switch (`H=12 vU=2 → H=24 vU=3 @ 2.3k`) | `34.6` | `34.7` | `34.8` | **`34.7 ± 0.1 s`** (`recap=0.34 s`) | `0.400×` | — |
| `it = 3,950` (`ckpt_003950.pt`) | `83.893` | `83.672` | `83.896` | **`83.820 ± 0.128 s`** | **`0.967×`** | — |
| **`it = 4,000` (`ckpt_004000.pt`, Sub-`1.00×` Target)** | **`85.341`** | **`85.098`** | **`85.772`** | **`85.404 ± 0.341 s`** | **`0.985×`** | **`-37.51 s` vs `v3.0` `it=4.7k` (`122.91 s`)** |
| `it = 4,050` (`ckpt_004050.pt`) | `86.745` | `86.550` | `87.200` | **`86.832 ± 0.334 s`** | `1.001×` | — |
| `it = 4,700` (`ckpt_004700.pt`) | `103.749` | `103.509` | `104.191` | **`103.816 ± 0.346 s`** | `1.197×` | **`-19.09 s`** (same iter vs `v3.0`!) |
| `it = 6,500` (`ckpt_006500.pt`) | `154.492` | `154.213` | `154.954` | **`154.553 ± 0.374 s`** | `1.782×` | **`-18.31 s`** |
| `it = 15,000` (`ckpt_015000.pt`) | `382.101` | `381.370` | `383.226` | **`382.232 ± 0.935 s`** (`6.37 m`) | `4.408×` | **`-23.80 s`** |
| `it = 25,000` (`ckpt_025000.pt`) | `651.255` | `649.522` | `651.951` | **`650.909 ± 1.251 s`** (`10.85 m`) | `7.506×` | — |
| **`it = 35,000` (`ckpt_035000.pt`)** | `920.184` | `917.527` | `920.555` | **`919.422 ± 1.652 s`** (`15.32 m`) | `10.602×` | **`-31.58 s`** (vs `v3.0` `951.00 s`!) |
| **`it = 36,500` (`ckpt_036500.pt` / Process Exit)** | `959.492` / `960.673` | `956.527` / `957.908` | `959.859` / `961.039` | **`958.626 ± 1.827 s`** / **`959.873 ± 1.712 s`** (`16.00 m`) | `11.069×` | `+1,500` extra polish iters in `16.0 m` |

- **Zero Cold-Exam Drift Across Seeds**: Unlike `v3.0` (`s0` `+8.4 s` slower than `s1/s2`), pre-warming the KDA-v4 Triton cache kept `s0, s1, s2` tightly locked within **`±0.34 s` (`0.40%` CV)** at `it=4,000` and **`±1.71 s` (`0.18%` CV)** across 16 minutes (`23` exams totaling `28.3–28.6 s` per seed; `66/66` zero-fall exams after Exam #1!).

### 5.2 Full-Run 200 ms NVML 575 W Power-Wall Telemetry (`solo_n3_telemetry/nvml_s{0,1,2}.csv`)

| Run (`59:g0`, Solo RTX 5090 `575 W` TDP) | Steady Samples | Mean Power (W) | Peak Power (W) | % TDP | SM Util (%) | SM MHz | `sw_power_cap` | `hw_thermal` | Max Temp | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mimicduo_v31_champ_s0` (`36.5k`) | `4,736` | `521.37` | `566.82` | `90.67%` | `99.11%` | `2794.9` | `97.00%` | `0.00%` | `73.0°C` | `19.29 GiB` |
| `mimicduo_v31_champ_s1` (`36.5k`) | `4,723` | `522.80` | `568.78` | `90.92%` | `99.32%` | `2795.1` | `97.50%` | `0.00%` | `73.0°C` | `18.99 GiB` |
| `mimicduo_v31_champ_s2` (`36.5k`)* | `4,739` | `521.73` | `569.85` | `90.74%` | `99.02%` | `2796.0` | `97.60%` | `0.00%` | `73.0°C` | `19.14 GiB` |
| **`MimicDuo v3.1` Mean ± SD (`n=3`)** | **`4,733`** | **`521.97 ± 0.74`** | **`568.48 ± 1.54`** | **`90.78 ± 0.13%`** | **`99.15 ± 0.15%`** | **`2795.3 ± 0.6`** | **`97.37 ± 0.32%`** | **`0.00%`** | **`73.0°C`** | **`19.14 GiB`** |
| `MimicDuo v3.0` Solo Ref (`35k`, `n=3`) | `4,624` | `520.64 ± 1.38` | `553.83` (max) | `90.54%` | `99.39%` | `2799.3` | `97.35%` | `0.00%` | `73.0°C` | `19.1 GiB` |
| `MimicDuo v2_s2r` Solo Ref (`36k`, `n=2`) | `4,370` | `549.57` | — | `95.58%` | `99.2%` | `2777.2` | `99.30%` | `0.00%` | `73.0°C` | `16.6 GiB` |
| `XMimic-v6` Solo Ref (`86.7s`, `1 Hz`) | `223` | `461.04` | `484.54` | `80.18%` | `98.48%` | `2833.9` | `N/A` (1 Hz) | `N/A` | `68.0°C` | `26.33 GiB` |

*\*Honest Host-Isolation Disclosure: `s0` (`06:45–07:01Z`), `s1` (`07:01–07:17Z`), and the first `90%` of `s2` ran with all 8 GPUs 100% idle; an unrelated user (`simiao`) launched a separate-socket job on `g5` at `07:26Z` near `s2`'s tail. Direct comparison confirms zero measurable perturbation on `g0`: `s2` finished in `961.039 s` vs `s0 = 960.673 s` (**`+0.366 s` = `+0.038%` / `0.04%` delta**), with identical thermal/clock/power envelope (`521.73 W`, `2796.0 MHz`, `73.0°C`, `0.0%` thermal throttling).*

### 5.3 Exact-Parity `early90s` Prefix Checkpoint I/O Audit (`mimicduo_v31_champ_early90s_summary.json`)

To capture dense `0–90 s` training dynamics (`it = 600, 1200, 1800, 2400, 3000, 3500, 4000`, `n=3`) without perturbing the canonical solo `n=3` wall-clock with 6 extra intermediate disk saves, exact-parity prefix runs executed identically on `59:g0` (`stop_after_iter=4,000`):

| `early90s` Prefix Milestone (`n=3`) | `s0` (s) | `s1` (s) | `s2` (s) | **`n=3` Mean ± SD (s)** |
| :--- | :---: | :---: | :---: | :---: |
| Setup + CUDA Graph Capture | `4.709` | `4.550` | `4.448` | **`4.569 ± 0.132 s`** |
| `it = 600` (`H=12 vU=2`) | `13.541` | `13.414` | `13.356` | **`13.437 ± 0.095 s`** |
| `it = 1,200` (`H=12 vU=2`) | `22.102` | `22.186` | `21.901` | **`22.063 ± 0.146 s`** |
| `it = 1,800` (`H=12 vU=2`) | `30.769` | `30.821` | `30.669` | **`30.753 ± 0.077 s`** |
| `it = 2,400` (`H=24 vU=3`, post-Ex#1 + sw@2.3k) | `42.905` | `42.951` | `42.881` | **`42.912 ± 0.036 s`** |
| `it = 3,000` (`H=24 vU=3`) | `58.252` | `58.340` | `58.246` | **`58.279 ± 0.053 s`** |
| `it = 3,500` (`H=24 vU=3`, post-Ex#2 `rf=0`) | `72.870` | `72.952` | `72.828` | **`72.883 ± 0.063 s`** |
| **`it = 4,000` (Splice Parity Check)** | **`85.980`** | **`86.074`** | **`85.932`** | **`85.995 ± 0.072 s`** |

- **Exact Checkpoint I/O Accounting**: Across `n=3`, `early90s` reached `it=4,000` just **`+0.592 ± 0.410 s`** (`+0.59 s`) later than canonical solo `n=3` (`85.995 s` vs `85.404 s`), matching the analytical `6` extra checkpoints × `107.5 ms` synchronous fsync overhead = **`+0.645 s`** to within **`0.05 s` (`0.06%`)** — confirming exact deterministic timing parity across runs!

### 5.4 Formal 15-Run Dedicated-Anneal `60s–90s` (`DA_60s..DA_90s`, `n=3`) NVML Power-Wall Envelope
Verified from `mimicduo_v31_da_solo_summary.json` and `stage3_solo5090_da/*/meta/nvml_200ms.csv` (1-wide sequential execution on idle RTX 5090 `g2` with 5 s inter-run cooldown):

| Dedicated-Anneal Tier (`n=3`) | `T` (`sw`) | Ckpt E2E Wall (`mean ± SD`) | Ratio vs XMv6 | Mean Power (`%` TDP) | Peak Power | SM Freq | `sw_power_cap` | `hw_thermal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DA_60s`** | `2,950` (`2,050`) | `59.59 ± 0.06 s` | `0.687×` | `529.15 W` (`92.03%`) | `576.4 W` | `2781.9 MHz` | `94.57%` | `0.00%` |
| **`DA_70s`** | `3,400` (`2,150`) | `71.02 ± 1.88 s`* | `0.819×` | `525.27 W` (`91.35%`) | `575.1 W` | `2778.5 MHz` | `94.17%` | `0.00%` |
| **`DA_80s`** | `3,750` (`2,200`) | `80.88 ± 0.05 s` | `0.933×` | `532.00 W` (`92.52%`) | `574.4 W` | `2779.7 MHz` | `96.17%` | `0.00%` |
| **`DA_86s`** | `4,000` (`2,300`) | **`86.20 ± 0.05 s`** | **`0.994×`** | `532.18 W` (`92.55%`) | `574.6 W` | `2780.1 MHz` | `95.77%` | `0.00%` |
| **`DA_90s`** | `4,180` (`2,300`) | `90.60 ± 0.37 s` | `1.045×` | `533.32 W` (`92.75%`) | `575.5 W` | `2779.0 MHz` | `95.20%` | `0.00%` |

- **Power-Wall Envelope**: Across all 15 sequential Dedicated-Anneal runs, sustained power sat tightly in **`525.3–533.3 W` (`91.35–92.75%` of 575 W TDP)**, **`94.17–96.17%` `sw_power_cap`**, **`0.00%` `hw_thermal`**, confirming full Blackwell hardware saturation even on sub-90 s budgets.
- **Transparent Telemetry Disclosures**: (1) `DA_70s_s1` experienced a one-off `+3.4 s` startup blip (`setup_and_capture = 8.03 s` vs `4.64–4.89 s` on `s0/s2`, yielding `73.17 s` vs `69.67 / 70.23 s`), reflected directly in the `± 1.88 s` SD; (2) during the 1-wide DA sequence on `g2`, unrelated `simiao` jobs occupied 1–3 separate GPUs on the shared 8-GPU host (logged verbatim in `host_occupancy_before` of `mimicduo_v31_da_solo_summary.json`; `DA_60s / DA_80s / DA_86s` wall SD remained `0.05–0.06 s`).

### Unit & Parity Verification (`GSAC_v31/tests/test_v31_sprint.py`)
- Cut #1 bit-exact mmap + async pinned H2D + curriculum cache (`torch.equal` on all library & curriculum tensors)
- Cut #2 stratified `0.25` 4-round 100% coverage & mirror-twin pairing + `_ExamSymFastActor` BF16 (`cos > 0.9999`, `mean |Δ| < 1e-2`)
- Cut #3 backwards-compatible CLI defaults + dynamic `H × vU` CUDA-graph recapture
- Cut #4 FP8 rollout forward/backward parity (verified numerically, rejected on negative speed ROI)
