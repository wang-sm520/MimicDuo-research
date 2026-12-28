# MimicDuo v3.1 (`Standard S2R` + `KDA-v4` + `Wave-4 UltraSharp-2ex`): Unified Audit & Technical Report

> *Status: **FINAL CAMERA-READY — ISSUE #4 SINGLE-SOURCE AUDIT OVERHAUL (Solo RTX 5090 n=3)** | 100% auto-generated from [`v31_master_summary.json`](v31_master_summary.json), [`v31_strict_and_family_audit.json`](v31_strict_and_family_audit.json), [`flip_360_diagnostic.json`](flip_360_diagnostic.json), [`wave4_ablation_summary.json`](wave4_ablation_summary.json), and [`kda4_abab_59_rtx5090_sm120.json`](kda4_abab_59_rtx5090_sm120.json). Full file provenance & reproducibility index: [`DATA_INDEX_v31.md`](./DATA_INDEX_v31.md). Systems telemetry: [`kda4_rtx5090_report.md`](./kda4_rtx5090_report.md).*

### Measurement Protocol & Clock Alignment (Single-Source Disclosure)
- **Unified Checkpoint-Delivery Clock (`1.000× = 85.718 s`)**: Every wall-clock ratio in this report compares **checkpoint delivery time (`ckpt_wall_s`)** on a clean solo RTX 5090 (`59:g0`) against `XMimic-v6 bones1 it=1,150` checkpoint delivery **`85.718 ± 0.357 s`** (`[85.866, 85.31, 85.977]`). Process-exit wall time (`exit_e2e_s`, including final teardown: `XMimic-v6 = 86.724 ± 0.338 s`, `DA_86s = 87.367 s`, `v3.0@35k = 951.893 s`, `v3.1@36.5k = 959.873 s`) is disclosed in a **separate column** and never mixed into checkpoint-delivery ratios.
- **Checkpoint Save Cadence, Warm Caches & Variance Convention**: All multi-seed SD values use **sample standard deviation (`ddof=1`)**. All solo RTX 5090 timings run under pre-warmed Triton/Inductor caches. Save counts differ by protocol and are disclosed explicitly: `XMimic-v6` saves `23` checkpoints across `1,150` iters (`every 50`); Anytime `v3.1` saves `2` checkpoints by `it=4,000` (`3950, 4000`; `9` total to `36,500`); `early90s` prefix runs save `7` checkpoints by `it=4,000` (`600, 1200, 1800, 2400, 3000, 3500, 4000`; `85.995 s`, `+0.592 s` I/O delta for `+5` net saves); Dedicated-Anneal (`DA_60s..90s`) saves `1` terminal checkpoint per run.
- **Training vs Offline Evaluation Hardware Separation**: Training and wall-clock/NVML timing run exclusively on solo RTX 5090 (`59:g0`, `g2` for DA). Offline evaluations run across separate outer GPUs: RTX 6000D (`86`, `num_envs=16384`) and RTX 4090 (`45`/`48`/`local`, `num_envs=10240`) for `129,514`-clip `MuJoCo-Warp scON/scOFF` and `G1CUDA`; `LAFAN1 OOD` (`40` clips); and `Strong Push` (`num_envs=512`, `subset=2048`, `scOFF`).
- **Regular vs Strict Success & Non-Monotonic Failure Dynamics**: We report BOTH regular failures (`failed`, termination-based) and strict non-pass counts (`not strict_success`, which additionally flags clips with `ori_bad_steps > 10` at `57°` geodesic threshold). Online-policy partial exams during training (`66/66` zero-fall exams across `s0..s2` in `clock.jsonl`) are strictly separated from independent offline EMA full-catalog evaluations; failure counts across checkpoints are **non-monotonic** (`3950→4000`, `15000→25000`, `35000→36500`), so zero-failure statements apply strictly to the named checkpoint and protocol.

---

## 1. Solo RTX 5090 (`59:g0`) Anytime Wall-Clock Benchmark

![Solo RTX 5090 Anytime Wall-Clock Curves](figures_v31/fig1_v31_anytime_wallclock_5090.png)

| Method / Milestone (Solo RTX 5090) | `n` | Saves | Ckpt Wall (s) | Ratio (Ckpt) | Exit Wall (s) | `scON` Ret ↑ | Reg Fails (`s0,s1,s2`) | Strict NP (`s0,s1,s2`) | MPJPE (mm) ↓ | gMPJPE (mm) ↓ | `scON` SC% ↓ |
| :--- | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XMimic-v6 `bones1` (`it=1,150`)** | 3 | 23 | `85.718` | `1.000×` | `86.724` | `0.96564` | `1.67` `[0, 4, 1]` | `[2, 7, 6]` | `17.82` | `71.27` | `0.349%` |
| MimicDuo v3.0 5/5 (`it=4,700`) | 3 | 4 | `122.907` | `1.434×` | `—` | `0.96739` | `1.33` | `—` | `17.55` | `65.81` | `0.326%` |
| MimicDuo v3.0 Final (`it=35,000`) | 3 | 10 | `951.002` | `11.095×` | `951.893` | `0.97316` | `2.67` | `—` | `15.85` | `48.81` | `0.307%` |
| **MimicDuo v3.1 (`it=600` `[early90s]`)** | 3 | 1 | `13.437` | `0.157×` | `—` | `0.91188` | `476.33` `[343, 735, 351]` | `—` | `31.80` | `241.58` | `0.541%` |
| **MimicDuo v3.1 (`it=1,200` `[early90s]`)** | 3 | 2 | `22.063` | `0.257×` | `—` | `0.93508` | `114.67` `[107, 131, 106]` | `—` | `27.50` | `169.17` | `0.505%` |
| **MimicDuo v3.1 (`it=1,800` `[early90s]`)** | 3 | 3 | `30.753` | `0.359×` | `—` | `0.94552` | `92.00` `[99, 94, 83]` | `—` | `24.49` | `131.67` | `0.502%` |
| **MimicDuo v3.1 (`it=2,400` `[early90s]`)** | 3 | 4 | `42.912` | `0.501×` | `—` | `0.95876` | `32.67` `[30, 36, 32]` | `—` | `20.50` | `89.78` | `0.347%` |
| **MimicDuo v3.1 (`it=3,000` `[early90s]`)** | 3 | 5 | `58.280` | `0.680×` | `—` | `0.96311` | `6.67` `[5, 14, 1]` | `—` | `19.16` | `77.97` | `0.324%` |
| **MimicDuo v3.1 (`it=3,500` `[early90s]`)** | 3 | 6 | `72.883` | `0.850×` | `—` | `0.96477` | `2.33` `[2, 5, 0]` | `—` | `18.70` | `72.49` | `0.319%` |
| **MimicDuo v3.1 (`it=3,950`)** | 3 | 1 | `83.820` | `0.978×` | `—` | `0.96619` | `0.00` `[0, 0, 0]` | `[3, 8, 5]` | `18.06` | `67.93` | `0.320%` |
| **MimicDuo v3.1 (`it=4,000`)** | 3 | 2 | `85.404` | `0.996×` | `—` | `0.96631` | `0.67` `[1, 0, 1]` | `[1, 5, 4]` | `17.99` | `67.63` | `0.325%` |
| **MimicDuo v3.1 (`it=4,050`)** | 3 | 3 | `86.832` | `1.013×` | `—` | `0.96642` | `1.67` `[2, 0, 3]` | `[6, 5, 7]` | `17.95` | `67.29` | `0.325%` |
| **MimicDuo v3.1 (`it=4,700`)** | 3 | 4 | `103.817` | `1.211×` | `—` | `0.96752` | `0.67` `[0, 0, 2]` | `[1, 7, 3]` | `17.55` | `64.82` | `0.318%` |
| **MimicDuo v3.1 (`it=6,500`)** | 3 | 5 | `154.553` | `1.803×` | `—` | `0.96901` | `0.33` `[0, 1, 0]` | `[0, 2, 0]` | `17.03` | `60.75` | `0.324%` |
| **MimicDuo v3.1 (`it=15,000`)** | 3 | 6 | `382.232` | `4.459×` | `—` | `0.97124` | `0.00` `[0, 0, 0]` | `[0, 0, 0]` | `16.38` | `54.20` | `0.298%` |
| **MimicDuo v3.1 (`it=25,000`)** | 3 | 7 | `650.909` | `7.594×` | `—` | `0.97229` | `0.33` `[1, 0, 0]` | `[1, 1, 0]` | `16.18` | `51.22` | `0.296%` |
| **MimicDuo v3.1 (`it=35,000`)** | 3 | 8 | `919.422` | `10.726×` | `—` | `0.97277` | `0.00` `[0, 0, 0]` | `[0, 3, 0]` | `16.03` | `49.50` | `0.293%` |
| **MimicDuo v3.1 (`it=36,500`)** | 3 | 9 | `958.626` | `11.183×` | `959.873` | `0.97280` | `0.67` `[2, 0, 0]` | `[2, 2, 0]` | `16.02` | `49.45` | `0.292%` |

### 1.1 Key Verified Anytime Milestones (Single Trajectory, Independent EMA Offline Evals)
- **`it=3,950` (`83.820 s`, `0.978×` ckpt)**: `0` regular `scON` fails (`[0, 0, 0]`, `100.000%` regular success at this checkpoint) with strict non-pass `[3, 8, 5]`; beats `XMimic-v6` on `4/5` `scON` metrics (Local MPJPE `18.06` vs `17.82 mm`).
- **`it=4,000` (`85.404 s`, `0.996×` ckpt)**: Beats `XMimic-v6` on `4/5` on `mjwarp_scON` (`17.99` vs `17.82 mm`) & `mjwarp_scOFF` (`0` reg fails `[0, 0, 0]`, strict non-pass `[2, 1, 3]`), and achieves **`5/5` on `g1cuda_129k`** (`Ret 0.96687`, `[1, 0, 0]` reg fails, `MPJPE 18.03` vs `18.07 mm`, `gMPJPE 66.91` vs `73.32 mm`, `SC 2.355%` vs `2.636%`).
- **`it=4,700` (`103.817 s`, `1.211×` ckpt)**: **First observed formal 3-seed `mjwarp_scON` `5/5` sweep** (`Ret 0.96752`, `0.67` reg fails `[0, 0, 2]`, strict non-pass `[1, 7, 3]`, `MPJPE 17.55 mm`, `gMPJPE 64.82 mm`, `SC 0.318%`), **`-19.09 s` (`-15.53%`) faster** than `v3.0 @ it=4,700` (`122.907 s`, `1.434×`).
- **`it=15,000` (`382.232 s`, `4.459×` ckpt)**: `100.000%` regular AND strict success (`[0, 0, 0]` / `[0, 0, 0]`) on `mjwarp_scON` (note: `scON`-only evaluated at `it=15,000`; `1` regular fail re-appears on `s0` at `it=25,000` `[1, 0, 0]`).
- **`it=35,000` (`919.422 s = 15m 19s`, strictly `> 900 s`; `10.726×` ckpt)**: `0` regular fails across all `1,165,626` shared-clip rollouts (`3 × 3 × 129,514` across `mjwarp_scON`, `mjwarp_scOFF`, and `g1cuda_129k`) at this checkpoint, with strict non-pass totals `3` (`[0, 3, 0]`, `scON`), `1` (`[0, 1, 0]`, `scOFF`), and `2` (`[1, 1, 0]`, `g1cuda_129k`). At `it=36,500` (`958.626 s` ckpt / `959.873 s` exit), `2` `scON`-only fails re-appear on `s0` (`[2, 0, 0]`).

> **Solo RTX 5090 `n=3` NVML Telemetry (200 ms polling)**: Mean board power **`521.81 ± 0.65 W`** (`90.75%` of 575 W TDP), **`97.36%`** `sw_power_cap`, **`0.00%`** `hw_thermal`, **`2795.2 MHz`**, **`99.36%`** SM util. Online-policy partial exams logged `66/66` zero-fall training exams across `s0..s2` (`clock.jsonl`), distinct from offline EMA full-catalog evals above.

### 1.2 Early `0–90 s` Prefix Provenance & `s0` Splice-Parity Verification
> Points at `it=600..3,500` come from separate `early90s` prefix runs (`7` saves by `it=4,000`: `600, 1200, 1800, 2400, 3000, 3500, 4000`; `85.995 s` vs canonical `85.404 s`, `+0.592 s` for `+5` net saves). Splice-parity evaluation at `it=4,000` was run on **`s0` only (`n=1`)**; `s1`/`s2` `it=4,000` splice parity was not separately evaluated.
- `it=4,000` (`n=1`, `s0` only): `ΔRet = -0.000064`, `ΔFails = +0.00`, `ΔMPJPE = -0.055 mm`, `ΔSC = +0.0041%`, `ΔWall = +0.639 s`.

---

## 2. Dedicated-Anneal `60 s–90 s` Sprint Envelope (`1` Save/Run, Solo RTX 5090 `n=3`)

![Dedicated-Anneal 60s-90s Sprint Pareto Envelope](figures_v31/fig5_v31_dedicated_anneal_60_90s.png)

> *Formal `n=3` solo RTX 5090 (`45/45` Stage-4 evals). Under the unified **`85.718 s`** checkpoint-delivery clock, **`DA_80s` (`80.875 s = 0.944×`)** is the best strictly sub-`1.00×` Dedicated-Anneal tier (`4/5` `scON`, `0.67` reg fails `[1,1,0]`, `MPJPE 17.87` vs `17.82 mm`), while **`DA_86s` sits at `86.204 s` (`1.006×` ckpt / `87.367 s = 1.007×` exit)** — strictly NOT faster than `XMimic-v6` (`+0.49 s` ckpt / `+0.64 s` exit), while sweeping `5/5` on `mjwarp_scOFF` (`0` reg fails) and `g1cuda_129k` (`0.67` reg fails) with the seed-2 `flip_360*` strict gap analyzed in Section 5.4.*

### 2.1 Formal `n=3` Dedicated-Anneal & Anytime `4,000` Multi-Suite Table (`mjwarp_scON` / `scOFF` / `g1cuda`)

| Tier / Suite (`n=3`, Solo RTX 5090) | `T` (`sw`) | Ckpt Wall (`mean ± SD`) | Ratio (Ckpt) | Exit Wall (s) | Ret ↑ | Reg Fails (`s0,s1,s2`) | Strict NP (`s0,s1,s2`) | MPJPE ↓ | gMPJPE ↓ | SC% ↓ | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *XMimic-v6 `bones1` (`scON`)* | `1,150` | `85.718 ± 0.357 s` | `1.000×` | `86.724` | `0.96564` | `1.67` `[0, 4, 1]` | `[2, 7, 6]` | `17.82` | `71.27` | `0.349%` | `REF` |
| **`DA_60s` (`scON`)** | `2950` (`2050`) | `59.587 ± 0.062 s` | `0.695×` | `60.747` | `0.96298` | `13.00` `[2, 23, 14]` | `[41, 33, 34]` | `19.40` | `77.20` | `0.316%` | `1/5` |
| **`DA_70s` (`scON`)** | `3400` (`2150`) | `71.023 ± 1.880 s` | `0.829×` | `72.261` | `0.96484` | `3.00` `[7, 0, 2]` | `[14, 7, 12]` | `18.61` | `72.47` | `0.318%` | `1/5` |
| **`DA_80s` (`scON`)** | `3750` (`2200`) | `80.875 ± 0.051 s` | `0.944×` | `82.055` | `0.96646` | `0.67` `[1, 1, 0]` | `[2, 5, 2]` | `17.87` | `67.10` | `0.325%` | `4/5` |
| **`DA_86s` (`scON`)** | `4000` (`2300`) | `86.204 ± 0.047 s` | `1.006×` | `87.367` | `0.96706` | `2.33` `[2, 2, 3]` | `[5, 4, 28]` | `17.60` | `65.59` | `0.332%` | `4/5` |
| `DA_86s` (`scOFF`) | `4,000` (`2,300`) | `86.204 ± 0.047 s` | `1.006×` | `87.367` | `0.96720` | **`0.00`** `[0, 0, 0]` | `[7, 1, 27]` | `17.58` | `65.49` | `0.414%` | **`5/5 ★`** |
| `DA_86s` (`g1cuda`) | `4,000` (`2,300`) | `86.204 ± 0.047 s` | `1.006×` | `87.367` | `0.96760` | **`0.67`** `[2, 0, 0]` | `[16, 1, 28]` | `17.58` | `65.50` | `2.392%` | **`5/5 ★`** |
| **`DA_90s` (`scON`)** | `4180` (`2300`) | `90.598 ± 0.372 s` | `1.057×` | `91.751` | `0.96717` | `2.00` `[0, 5, 1]` | `[2, 7, 10]` | `17.78` | `65.17` | `0.319%` | `4/5` |
| `Anytime 4000` (`scOFF`) | `4,000` (`2,300`) | `85.404 ± 0.341 s` | `0.996×` | `—` | `0.96645` | `0.00` `[0, 0, 0]` | `[2, 1, 3]` | `17.97` | `67.53` | `0.407%` | `4/5` |
| `Anytime 4000` (`g1cuda`) | `4,000` (`2,300`) | `85.404 ± 0.341 s` | `0.996×` | `—` | `0.96687` | `0.33` `[1, 0, 0]` | `[5, 3, 8]` | `18.03` | `66.91` | `2.355%` | **`5/5 ★`** |

### 2.2 Dedicated-Anneal Recipe Screening Comparisons (Joint Configs, `DA-Screen 3 / 4 / 5`)
> *Scope caveat: `DA-Screen 3/4/5` are single-seed (`s0`) recipe-screening runs that varied multiple hyperparameters jointly. Below we separate the one clean single-checkpoint readout control from confounded multi-knob screening comparisons.*
1. **Direct Same-Checkpoint Readout Control (`DA86_F` Online vs Slow EMA `0.004`)**: Evaluating the identical `DA86_F` checkpoint (`T=4,000`) under raw online weights vs `ema_tau=0.004` (`250`-iter lag) isolates EMA lag with zero training confounders: raw online weights beat slow `0.004` EMA by **`-0.46 mm` MPJPE** (`17.84` vs `18.30 mm`, Return `0.96620` vs `0.96596`).
2. **Joint Screening Pair (`DA86_F` vs `DA86_M`, Confounded)**: Moving from `DA86_F` (`ema_tau=0.004`, `0.96596`, `18.30 mm`) through `DA86_J` (`ema_tau=0.022`, `0.96638`, `18.11 mm`) to `DA86_M` (`0.96668`, `0f`, `17.88 mm`) yielded `+0.71×10⁻³` Return and `-0.43 mm` MPJPE, **jointly changing** `ema_tau` (`0.004→0.012`), actor LR (`1.2e-3→1.1e-3`), and Exam #2 timing (`3,300→3,100`) — this is a joint recipe screening result, not a single-factor proof.
3. **Joint Screening Pair (`DA86_D` vs `DA86_F`, Confounded)**: Adding `--temp-lr-decay-iters 35000` in `DA86_F` corresponded to `0.96468 → 0.96596` (`+1.28×10⁻³`) and `19.14 → 18.30 mm` (`-0.83 mm`), while **also jointly shifting** LR knee/decay (`lr_mid` / `lr_mid_iters`), actor LR, and EMA parameters (`DA-Screen3` vs `DA-Screen4`).
4. **Critic LR Schedule Coupling Disclosure (`9,700` vs `12,000` Denominator)**: Under `--early-v-updates 2` (`sw=2,300`), `T=4,000` executes `2,300×2 + 1,700×3 = 9,700` critic optimizer steps against a `4,000×3 = 12,000` nominal schedule denominator (`80.8%` completion), leaving critic LR elevated at checkpoint delivery (e.g., `final_lr_critic = 0.00015938` observed in screening arm `DA86_M`; formal 3-seed critic LR logs are archived in `stage3_solo5090_da/`).

---

## 3. KDA-v4 Systems Stack & Same-Gate Decomposition Estimate

![KDA-v4 Engineering Waterfall and Solo RTX 5090 ABBA](figures_v31/fig2_v31_engineering_and_kda4_waterfall.png)

- **Same-Threshold `5/5` Speedup (`v3.0 @ 4,700` → `v3.1 @ 4,700`)**: **`122.907 s` (`1.434×`) → `103.817 s` (`1.211×`) = `-19.09 s` (`-15.53%`)**. Same-iteration `35,000` checkpoint delivery: **`951.002 s` → `919.422 s` (`-31.58 s`)**.
- **Direct ABBA Equal-Workload Measurements**: Cut #1 Startup Mmap+Cache **`9.200 → 4.749 s` (`-4.45 s`, `1.94×`)**; Cut #2a `_ExamSymFastActor` 100% equal-workload **`7.863 → 6.954 s` (`-0.91 s`, `1.131×`)**.
- **Workload / Warm-Cache Reductions & Unseparated Residual**: Cut #2b 25% stratified Exam #1 (`7.863 → 2.221 s`, `3.540×` reduced-workload) + warm exam cache (`-7.53 s`), Cut #3 `H=12 vU=2` + `2,000→2,300` switch (`-4.50 s`), and unseparated residual (`-1.70 s`, non-causal). Negative-ROI rejections: `--exam-fp8` (`1→8` false falls) and `--actor-rollout-fp8` (`+0.389 ms/it` slower). Full 14-leg ABBA & 575 W NVML breakdown in [`kda4_rtx5090_report.md`](./kda4_rtx5090_report.md).

---

## 4. Wave-4A/B/C/D Recipe Screening Comparisons (Joint Configs, 32 Short + 7 Full `35k` Runs)

![Wave-4 Recipe Screening Comparisons](figures_v31/fig3_v31_wave4_causal_ablations.png)

> *All Wave-4 screening runs executed `8`-wide concurrently on `s0` (not isolated solo runs) to select the frozen `v3.1` recipe prior to Stage-3 solo `n=3` verification.*
1. **Horizon Polish Screening (`H=16/18` vs `H=24`)**: H=16/18 without H=24 polish suffers 27-33 live scON fails (mean 30.7f, SC 0.39%), whereas just 600 H=24 polish iters collapses fails 31->2 (-94%) and SC 0.39%->0.30%.
2. **`2ex @ 4,000` vs `1ex @ 4,050` Joint Screening (`W4C_4` vs `W4D_0`)**: Joint screening comparison (8-wide concurrent s0): 2ex W4C_4 @ it=4000 vs delayed-Exam-2 1ex W4D_0 @ it=4050 differs by -0.57 mm MPJPE, +0.00060 Return, -2.3 mm gMPJPE (both 0 fails; SC 0.3305% vs 0.3156%). Confounders: different eval iterations (4000 vs 4050), concurrent 8-wide s0 runs, and pre-Exam-2 divergence already present at Exam #1 it=2000 (26 vs 18 fails) — reported as observed joint-recipe screening delta rather than isolated single-variable causal attribution.
3. **`ceilSafe / sharp / ultraSharp` Screening Ladder (`s0`)**: In 8-wide s0 Wave-4C screening, ultraSharp reached 17.77 mm & 5/5 @ 86.65s (8w) and 0.84901 OOD LAFAN1 (2f) at 35k while staying within -0.00039 Return of ceilSafe (0.97307); note formal 3-seed solo Anytime 4000 measured 17.99 mm (4/5 scON) and crossed 5/5 at it=4700 (103.82 s, 1.211x).
4. **Early `vU=2` vs `vU=3` Screening**: In 8-wide s0 Wave-4B screening, early vU=2 (W4B_3) vs strict vU=3 (W4B_7) showed -1.51s wall-clock by it=4000, 2 vs 5 fails, and +0.00006 Return. Note: --early-v-updates 2 also alters actual critic optimizer step progress vs the vU=3 schedule denominator (see Section 2.2 critic LR coupling disclosure).

---

## 5. Hard-Tail (`2,446`), Paired Sim2Sim (`129,514`), Strict Non-Pass, `flip_360*` Physics & Sharding Audit

![Hard-Tail CDF, Paired Sim2Sim, Error Pareto and Catalog Quantiles](figures_v31/fig4_v31_hardtail_sim2sim_quantiles.png)

### 5.1 Hard-Tail (`2,446` Clips) & Exact Paired `129,514`-Clip Sim2Sim Fidelity (`mjwarp_scON` vs `g1cuda_129k`)

| Model / Checkpoint | HT `2,446` Ret ↑ | HT Reg Fails ↓ | HT MPJPE | Sim2Sim `ΔRet` (`10⁻³`) | `\|ΔRet\|` (`10⁻³`) ↓ | `ΔMPJPE` (mm) | Pearson `r` ↑ | Pass Agree % ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3.1 Anytime `it=4,000` (`n=3`)** | `0.84452` | **`0.00`** | `62.48 mm` | `-0.559` | `2.966` | `-0.0052` | `0.98106` | `99.99923%` |
| **v3.1 Anytime `it=35,000` (`n=3`)** | `0.87079` | **`0.00`** | `58.58 mm` | `-0.753` | `2.271` | `+0.0095` | `0.98329` | `100.00000%` |
| **v3.1 Anytime `it=36,500` (`n=3`)** | `0.87115` | **`0.00`** | `58.50 mm` | `-0.764` | `2.263` | `-0.0038` | `0.98218` | `99.99949%` |
| **v3.1 `DA_86s` (`n=3`)** | `0.84796` | `1.00` | `61.74 mm` | `-0.541` | `2.944` | `+0.0503` | `0.97761` | `99.99768%` |
| **v3.1 `DA_90s` (`n=3`)** | `0.84699` | `0.67` | `61.87 mm` | `—` | `—` | `—` | `—` | `—` |
| *v3.0 `it=35,000` (n=3)* | `0.87150` | `2.67` | `58.50 mm` | `-0.798` | `2.294` | `-0.0075` | `0.98164` | `99.99794%` |
| *v2_s2r `it=36,000` (n=2)* | `0.84576` | `1.00` | `61.61 mm` | `-0.807` | `2.784` | `+0.0265` | `0.97713` | `99.99846%` |
| *XMimic-v6 `it=1,150` (s0 s2s)* | `0.85755` | `1.33` | `59.16 mm` | `+0.545` | `2.860` | `-0.2264` | `0.98266` | `99.99691%` |

### 5.2 Full-Catalog (`129,514` Clips) Fine Return Quantiles (`mjwarp_scON`)

| Model / Checkpoint | `p0.1` | `p0.5` | `p1` | `p5` | `p10` | `p25` | `p50` (Med) | `p75` | `p90` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3.1 Anytime `it=4,000` (`n=3`)** | `0.72147` | `0.77905` | `0.81445` | `0.89582` | `0.92309` | `0.95608` | `0.97945` | `0.98960` | `0.99402` |
| **v3.1 Anytime `it=35,000` (`n=3`)** | `0.76015` | `0.81397` | `0.84977` | `0.91712` | `0.93779` | `0.96401` | `0.98365` | `0.99151` | `0.99507` |
| **v3.1 Anytime `it=36,500` (`n=3`)** | `0.76054` | `0.81400` | `0.85073` | `0.91742` | `0.93793` | `0.96404` | `0.98362` | `0.99149` | `0.99505` |
| **v3.1 `DA_86s` (`n=3`)** | `0.72748` | `0.78309` | `0.81800` | `0.89721` | `0.92411` | `0.95711` | `0.98016` | `0.98998` | `0.99428` |
| **v3.1 `DA_90s` (`n=3`)** | `0.72687` | `0.78233` | `0.81807` | `0.89830` | `0.92485` | `0.95710` | `0.98011` | `0.98992` | `0.99418` |
| *v3.0 `it=35,000` (n=3)* | `0.76263` | `0.81495` | `0.85164` | `0.91814` | `0.93857` | `0.96452` | `0.98393` | `0.99171` | `0.99519` |
| *XMimic-v6 `it=1,150` (n=3)* | `0.73984` | `0.79588` | `0.82315` | `0.89376` | `0.92156` | `0.95515` | `0.97812` | `0.98914` | `0.99408` |

### 5.3 Regular Failure & Strict Non-Pass Audit (`mjwarp_scON` / `scOFF` / `g1cuda`, `388,542` Rollouts/Row)
> *Conservative taxonomy*: `scON_only_fail_with_contact_detected` records that a clip failed under live `mjwarp_scON`, passed under `mjwarp_scOFF`, and logged `sc_steps > 0`. It is an observational classification and does not assert an isolated contact-force impulse causal chain without trajectory contact-force ablation.

| Model / Checkpoint (`n=3`) | `scON` Reg (`per_seed`) | `scON` Strict NP (`per_seed`) | `scOFF` Reg / Strict NP | `g1cuda` Reg / Strict NP | Observational `scON` Mode(s) | Top `scON` Strict-Only Families |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **v3.1 Anytime `it=4,000`** | `2` (`[1, 0, 1]`) | `10` (`[1, 5, 4]`) | `0` / `6` | `1` / `16` | `scON_only_fail_with_contact_detected`:2 | `kneeling_loop`(5), `count_it`(1), `dance_pirouette`(1) |
| **v3.1 Anytime `it=35,000`** | `0` (`[0, 0, 0]`) | `3` (`[0, 3, 0]`) | `0` / `1` | `0` / `2` | None (`0` reg fails) | `crossed_legs_R`(2), `leaning_idle`(1) |
| **v3.1 Anytime `it=36,500`** | `2` (`[2, 0, 0]`) | `4` (`[2, 2, 0]`) | `0` / `1` | `0` / `0` | `scON_only_fail_with_contact_detected`:2 | `leaning_idle`(1), `crossed_legs_R`(1) |
| **v3.1 `DA_86s`** | `7` (`[2, 2, 3]`) | `37` (`[5, 4, 28]`) | `0` / `35` | `2` / `45` | `scON_only_fail_with_contact_detected`:7 | `flip_360`(20), `flip_360_hero_landing`(5), `kneeling_stop`(2) |
| **v3.1 `DA_90s`** | `6` (`[0, 5, 1]`) | `19` (`[2, 7, 10]`) | `0` / `5` | — | `scON_only_fail_with_contact_detected`:6 | `dance_basic_turn_v2_180_R`(2), `kneeling_stop_R`(2), `jog_avoid_bump_spin_270_R`(2) |

### 5.4 `DA_86s s2` `flip_360*` (`26` Clips, `13` Mirror Pairs) & `SO(3)` Homotopy-Shortcut Physics

Per-clip strict auditing revealed that `DA_86s s2` failed strict orientation tracking (`ori_bad_steps > 10` at `57°`) on **all `26/26` `flip_360*` clips** (`13` mirror pairs) across all three simulators, while passing regular termination on `25/26` (`scON`) and `26/26` (`scOFF`, `G1CUDA`):

| Run / Seed / Suite | `flip_360*` Clips | Reg Pass | Strict Pass | Total `ori_bad_steps` | Mean Ret | Mean MPJPE (mm) |
| :--- | :-: | :-: | :-: | :-: | :---: | :---: |
| **`DA_86s s2` (`mjwarp_scON`)** | 26 | `25/26` | **`0/26`** | `633` | `0.74657` | `71.25` |
| **`DA_86s s2` (`mjwarp_scOFF`)** | 26 | `26/26` | **`0/26`** | `529` | `0.80110` | `63.99` |
| **`DA_86s s2` (`g1cuda_129k`)** | 26 | `26/26` | **`0/26`** | `486` | `0.81673` | `63.19` |
| `DA_86s s0` (`mjwarp_scON`) | 26 | `26/26` | `26/26` | `0` | `0.88841` | `35.78` |
| `DA_86s s1` (`mjwarp_scON`) | 26 | `26/26` | `26/26` | `0` | `0.87428` | `38.76` |
| `Anytime 4000 s0` (`mjwarp_scON`) | 26 | `26/26` | `26/26` | `0` | `0.86987` | `40.23` |
| `Anytime 4000 s1` (`mjwarp_scON`) | 26 | `26/26` | `26/26` | `0` | `0.88734` | `38.52` |
| `Anytime 4000 s2` (`mjwarp_scON`) | 26 | `26/26` | `26/26` | `0` | `0.87650` | `40.11` |
| *`XMimic-v6 s0` (`mjwarp_scON`)* | 26 | `26/26` | `26/26` | `0` | `0.85729` | `37.99` |
| *`XMimic-v6 s1` (`mjwarp_scON`)* | 26 | `26/26` | `26/26` | `0` | `0.86827` | `32.90` |
| *`XMimic-v6 s2` (`mjwarp_scON`)* | 26 | `26/26` | `26/26` | `0` | `0.87021` | `36.45` |

- **Concrete Counterexample (`flip_360_hero_landing_003__A304`)**: Passes regular termination (`failed=False`, `steps=311/312`), yet fails strict orientation tracking (`strict_success=False`) with **`37` bad steps (`scON`, `L-MPJPE=102.97 mm`, `Ret=0.65524`)** and **`19` bad steps (`scOFF`, `L-MPJPE=81.03 mm`, `Ret=0.78853`)**, peaking at **`179.72°` geodesic `SO(3)` error at `t=97`**.
- **Exact Physical Root Cause (`flip_360_diagnostic.json` — `SO(3)` Homotopy Shortcut / Apex-Stall & Reverse-Pitch Unwind)**: Across all `26/26` `flip_360*` clips, `DA_86s_s2` launches into the first half of the backflip (`0° → -149.5°` mean peak pitch, `min_up_z = -0.889`), **stalls short of `-180°` full inversion, and reverses pitch to unwind backward to `0°`** — net integrated body pitch is only **`4.4°` (`scOFF`) / `7.5°` (`scON`)** vs reference **`358.8°`** and `DA_86s_s0`'s full backflip (**`360.9°`**, `max_ori_err = 9.8°`, **`0`** bad steps). Because jump height stays matched (`max_z = 1.089 m` vs ref `1.120 m`, `max |dz| = 0.115 m` `scOFF`) and upright landing matches `0° ≡ -360°` (`final_ori_err = 1.76°` `scOFF`), regular termination misses the shortcut (`26/26` `scOFF`, `25/26` `scON`), while geodesic `SO(3)` error peaks at **`176.1°` mean** for `16–23` steps (`20.35` mean `scOFF`) and `16–41` steps (`24.35` mean `scON`, where reverse-unwind landing also triggers `scON` self-contacts on HERO bouncing tilt and terminating `_M` at `t=134`).

### 5.5 `v3.1` First-Exam Mirror-Pair Sharding Audit (Fixed in `v3.1.1`)
- **Independent Code/Data Audit Finding**: Auditing the `129,514`-clip BONES-SEED catalog ordering against `v3.1`'s stride-4 stratified first-exam sharding `(clip_id // 2) % 4` (`--exam-first-fraction 0.25`) revealed **`64,735` real mirror pairs** and **`44` singletons**, causing **`35,205` (`54.38%`)** of real mirror pairs to be split across shards, **`17,603` pairs** half-covered in the first two exam rounds, and **`5/13` `flip_360*` pairs** split.
- **Non-Causality Caveat & Fix**: This sharding defect is reported transparently as an independent audit discovery and is **not** claimed to have caused `DA_86s s2`'s `flip_360*` homotopy shortcut (`DA_86s s0/s1` and `Anytime 4000 s0..s2` passed `26/26` strict under the exact same sharding). Pair-preserving sharding by canonical stem (`_M` stripped) is fixed in `v3.1.1` code.

---

## 6. Zero-Shot OOD LAFAN1 (`40` Clips) & Strong Push Robustness (`2,048` Clips, `scOFF`)

> *Strong Push protocol caveat*: Existing push evaluations (`eval_push_robustness.py`, `num_envs=512`, `subset=2048`, `scOFF`) use slot-stream RNG across independent runs and are reported as **independent observations** (we do not claim paired per-clip statistical significance). Deterministic per-clip push seeding is added in `v3.1.1` code.

| Model / Checkpoint (Solo RTX 5090 `n=3`) | OOD LAFAN1 Ret ↑ | OOD Fails / 40 ↓ | OOD MPJPE (mm) | Clean Push (f) | Light Push (f) | Strong Push (f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *XMimic-v6 `bones1` (`85.7s` ckpt)* | `0.73433` | `10.67` | `29.16` | `0.96695` (`0.33f`) | `0.94923` (`0.33f`) | `0.91168` (`2.67f`) |
| *MimicDuo v3.0 (`35k`, `15m 51s`)* | `0.83692` | `3.00` | `26.44` | `0.97432` (`0.00f`) | `0.95265` (`0.00f`) | `0.91132` (`0.33f`) |
| **v3.1 `DA_80s` (`80.9s` ckpt)** | `0.80945` | `2.67` | `29.26` | `0.96780` (`0.00f`) | `0.94566` (`0.00f`) | `0.90184` (`1.67f`) |
| **v3.1 `DA_86s` (`86.2s` ckpt)** | `0.80387` | `4.33` | `28.56` | `0.96840` (`0.00f`) | `0.94654` (`0.00f`) | `0.90269` (`1.00f`) |
| **v3.1 `DA_90s` (`90.6s` ckpt)** | `0.80657` | `3.67` | `28.81` | `0.96854` (`0.00f`) | `0.94649` (`0.00f`) | `0.90226` (`1.00f`) |
| **v3.1 Anytime `it=4,000`** | `0.79851` | `4.00` | `29.11` | `0.96753` (`0.00f`) | `0.94552` (`0.00f`) | `0.90122` (`1.00f`) |
| **v3.1 Anytime `it=35,000`** | `0.82750` | `3.33` | `26.49` | `0.97405` (`0.00f`) | `0.95249` (`0.00f`) | `0.91082` (`0.33f`) |
| **v3.1 Anytime `it=36,500`** | `0.83217` | `3.67` | `26.58` | `0.97403` (`0.00f`) | `0.95244` (`0.00f`) | `0.91066` (`0.33f`) |

---

## 7. Honest Limitations & Threats to Validity

1. **No Formal 3-Seed `mjwarp_scON` `5/5` Sweep Below `1.000×` (`85.718 s` Ckpt)**: Under the unified checkpoint-delivery clock (`1.000× = 85.718 s`; process exit `86.724 s`), **`DA_80s` (`80.875 s = 0.944×`)** achieves `4/5` (`MPJPE 17.87` vs `17.82 mm`, `+0.05 mm`), **`Anytime 3950` (`83.820 s = 0.978×`)** achieves `4/5` (`0/0/0` reg fails, `MPJPE 18.06 mm`), and **`Anytime 4000` (`85.404 s = 0.996×`)** achieves `4/5` on `scON`/`scOFF` and `5/5` on `G1CUDA`. **`DA_86s` (`86.204 s = 1.006×` ckpt / `87.367 s = 1.007×` exit)** is NOT faster than `XMimic-v6` and logs `2.33` vs `1.67` `scON` reg fails (`5/5` on `scOFF` & `G1CUDA`). The **first observed formal 3-seed `mjwarp_scON` `5/5` sweep** is **`Anytime it=4,700` at `103.817 s` (`1.211×`)** (`-19.09 s` / `-15.53%` faster than `v3.0`).
2. **`DA_86s s2` `flip_360*` `SO(3)` Homotopy Shortcut (`26/26` Strict Non-Pass)**: Although `DA_86s` achieves `0/388,542` regular fails on `mjwarp_scOFF`, seed `s2` executes an apex-stall reverse-pitch unwind on all `26/26` `flip_360*` clips (`strict non-pass = [5, 4, 28]` `scON`, `[7, 1, 27]` `scOFF`, `[16, 1, 28]` `G1CUDA`), demonstrating why strict orientation metrics must be audited alongside regular termination.
3. **Non-Monotonic Failure Dynamics & `> 900 s` Polish Horizon**: Regular failure counts fluctuate across checkpoints (`3950 [0,0,0] → 4000 [1,0,1]`, `15000 [0,0,0] → 25000 [0,1,0]`, `35000 [0,0,0] → 36500 [2,0,0]` on `scON`). `it=35,000` delivers at `919.422 s` (`15m 19s`, strictly `> 900 s`) and still logs `[0, 3, 0]` / `[0, 1, 0]` / `[1, 1, 0]` strict non-pass clips despite `0` regular fails.
4. **Joint Screening Confounders, Critic LR Coupling & `early90s` Provenance**: Wave-4A/B/C/D and `DA-Screen 3/4/5` are single-seed (`s0`) multi-knob screening runs (not isolated single-factor causal proofs, except the `DA86_F` same-checkpoint online vs EMA readout control). Under `early_v_updates=2`, `T=4,000` completes `9,700/12,000` nominal critic steps. Early `600–3500` curve points come from separate `7`-save `early90s` runs (`+5` net saves vs canonical) with splice parity verified on `s0` only.
5. **Observational Failure Taxonomy & Independent Push RNG**: `scON_only_fail_with_contact_detected` does not prove contact-force impulse causality without force-ablation replay; `v3.1`'s `54.38%` first-exam mirror-pair sharding split is fixed in `v3.1.1` without claiming `flip_360*` causality; Strong Push evals are independent slot-stream RNG observations (deterministic pairing fixed in `v3.1.1`).
6. **Host Multi-Tenant Occupancy, `DA_70s_s1` Blip, Eval Fleet Separation & Sim-Only Scope**: Unrelated `simiao` jobs ran on separate GPUs during Anytime `s2`'s tail (`+0.04%` total delta vs `s0`) and sequential `DA` runs (`host_occupancy_before` archived); `DA_70s_s1` had a `+3.4 s` startup blip (`71.023 ± 1.880 s`). Offline evals ran on separate RTX 6000D/4090 GPUs; physical Unitree G1 deployment remains future validation.

### Reproducibility & Data Index
See [`DATA_INDEX_v31.md`](./DATA_INDEX_v31.md) for in-repo vs external archive paths and read-only verification commands:
```bash
python3 scripts/v31_audit/build_v31_master_and_figures.py
python3 scripts/v31_audit/generate_v31_sha256.py --strict
```
