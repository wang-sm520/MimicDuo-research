# MimicDuo v3.1 (`Standard S2R` + `KDA-v4` + `Wave-4 UltraSharp-2ex`): Sub-`1.00× XMimic-v6` Technical Report

> *Status: **FINAL CAMERA-READY (Solo RTX 5090 n=3)** | 100% auto-generated from [`data/v31_master_summary.json`](v31_master_summary.json), [`data/wave4_ablation_summary.json`](wave4_ablation_summary.json), and [`kda4_abab_59_rtx5090_sm120.json`](kda4_abab_59_rtx5090_sm120.json). Evaluated on the **official `129,514`-clip BONES-SEED catalog** under unified live `MuJoCo-Warp scON` (primary), `scOFF`, `G1CUDA`, `LAFAN1 OOD`, and `Strong Push`.*

---

## 1. Solo RTX 5090 (`59:g0`) Anytime Wall-Clock Benchmark (`< 1.00× XMimic-v6` Target)

![Solo RTX 5090 Anytime Wall-Clock Curves](figures_v31/fig1_v31_anytime_wallclock_5090.png)

| Method / Milestone (Solo RTX 5090 `59:g0`) | `n` | E2E Wall (s) | Ratio vs XMv6 | `scON` Ret ↑ | `scON` Fails ↓ | MPJPE (mm) ↓ | gMPJPE (mm) ↓ | `scON` SC% ↓ |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XMimic-v6 `bones1` (`it=1,150`)** | 3 | `86.72s` | `1.00×` | `0.96564` | `1.67` | `17.82` | `71.27` | `0.35%` |
| MimicDuo v3.0 Sweep (`it=4,700`) | 3 | `122.9s` | `1.42×` | `0.96739` | `1.33` | `17.55` | `65.81` | `0.33%` |
| MimicDuo v3.0 Final (`it=35,000`) | 3 | `951.9s` | `10.98×` | `0.97316` | `2.67` | `15.85` | `48.81` | `0.31%` |
| **MimicDuo v3.1 (`it=600` [early90s])** | 3 | `13.44s` | `0.155×` | `0.91188` | `476.33` | `31.80` | `241.58` | `0.54%` |
| **MimicDuo v3.1 (`it=1,200` [early90s])** | 3 | `22.06s` | `0.254×` | `0.93508` | `114.67` | `27.50` | `169.17` | `0.50%` |
| **MimicDuo v3.1 (`it=1,800` [early90s])** | 3 | `30.75s` | `0.355×` | `0.94552` | `92.00` | `24.49` | `131.67` | `0.50%` |
| **MimicDuo v3.1 (`it=2,400` [early90s])** | 3 | `42.91s` | `0.495×` | `0.95876` | `32.67` | `20.50` | `89.78` | `0.35%` |
| **MimicDuo v3.1 (`it=3,000` [early90s])** | 3 | `58.28s` | `0.672×` | `0.96311` | `6.67` | `19.16` | `77.97` | `0.32%` |
| **MimicDuo v3.1 (`it=3,500` [early90s])** | 3 | `72.88s` | `0.840×` | `0.96477` | `2.33` | `18.70` | `72.49` | `0.32%` |
| **MimicDuo v3.1 (`it=3,950`)** | 3 | `83.82s` | `0.967×` | `0.96619` | `0.00` | `18.06` | `67.93` | `0.32%` |
| **MimicDuo v3.1 (`it=4,000`)** | 3 | `85.40s` | `0.985×` | `0.96631` | `0.67` | `17.99` | `67.63` | `0.32%` |
| **MimicDuo v3.1 (`it=4,050`)** | 3 | `86.83s` | `1.001×` | `0.96642` | `1.67` | `17.95` | `67.29` | `0.33%` |
| **MimicDuo v3.1 (`it=4,700`)** | 3 | `103.82s` | `1.197×` | `0.96752` | `0.67` | `17.55` | `64.82` | `0.32%` |
| **MimicDuo v3.1 (`it=6,500`)** | 3 | `154.55s` | `1.782×` | `0.96901` | `0.33` | `17.03` | `60.75` | `0.32%` |
| **MimicDuo v3.1 (`it=15,000`)** | 3 | `382.23s` | `4.407×` | `0.97124` | `0.00` | `16.38` | `54.20` | `0.30%` |
| **MimicDuo v3.1 (`it=25,000`)** | 3 | `650.91s` | `7.506×` | `0.97229` | `0.33` | `16.18` | `51.22` | `0.30%` |
| **MimicDuo v3.1 (`it=35,000`)** | 3 | `919.42s` | `10.602×` | `0.97277` | `0.00` | `16.03` | `49.50` | `0.29%` |
| **MimicDuo v3.1 (`it=36,500`)** | 3 | `958.63s` | `11.054×` | `0.97280` | `0.67` | `16.02` | `49.45` | `0.29%` |

> **Verified Solo RTX 5090 `n=3` Training Telemetry (`clock.jsonl` + 200 ms NVML)**: `it=4,000` at **`85.40 ± 0.34 s` (`0.985×` vs `86.72 s`)**, `it=35,000` at **`919.42 ± 1.65 s`**, `it=36,500` at **`958.63 ± 1.83 s`** | NVML: **`521.81 W`** mean (`90.75%` TDP), **`97.36%`** `sw_power_cap`, **`0.00%`** `hw_thermal`, **`2795.2 MHz`**, **`99.36%`** SM util.

### Early `0–90s` Prefix Splice-Parity Verification
- `it=4,000` (`n=1`): `ΔRet = -0.000064`, `ΔFails = +0.00`, `ΔMPJPE = -0.055 mm`, `ΔSC = +0.0041%`, `ΔWall = +0.639 s`.

---

## 2. Dedicated-Anneal `60s–90s` Sprint Pareto Envelope (`< 1.00× XMimic-v6`)

![Dedicated-Anneal 60s-90s Sprint Pareto Envelope](figures_v31/fig5_v31_dedicated_anneal_60_90s.png)

> *Source mode: **Formal Clean Solo RTX 5090 `n=3` (45/45 Stage-4 Evals)**. Each budget tier uses a single-cosine actor schedule decaying to `2.0e-5`, `--temp-lr-decay-iters 35000` (entropy-temperature decoupling), and `ema_tau = 0.012` (eliminating late-stage EMA lag) right at target wall-clock `T`.*

### 2.1 Formal `n=3` Dedicated-Anneal `60s–90s` Multi-Suite Pareto Table (`mjwarp_scON` Primary + `scOFF` / `g1cuda`)

| Tier / Suite (`n=3`, Solo RTX 5090) | `T` (`sw`) | E2E Wall (`mean ± SD`) | Ratio vs XMv6 | Ret ↑ | Fails ↓ | MPJPE (mm) ↓ | gMPJPE (mm) ↓ | SC% ↓ | Clip SC% | Gate vs XMv6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *XMimic-v6 `bones1` (`scON`)* | `1,150` | `86.72 ± 0.34 s` | `1.000×` | `0.96564` | `1.67` | `17.82` | `71.27` | `0.35%` | `18.52%` | `REF` |
| **`DA_60s` (`scON`)** | `2950` (`2050`) | `59.59 ± 0.06 s` | `0.687×` | `0.96298` | `13.00` | `19.40` | `77.20` | `0.316%` | `17.85%` | `1/5` |
| **`DA_70s` (`scON`)** | `3400` (`2150`) | `71.02 ± 1.88 s` | `0.819×` | `0.96484` | `3.00` | `18.61` | `72.47` | `0.318%` | `17.97%` | `1/5` |
| **`DA_80s` (`scON`)** | `3750` (`2200`) | `80.88 ± 0.05 s` | `0.933×` | `0.96646` | `0.67` | `17.87` | `67.10` | `0.325%` | `18.02%` | `4/5` |
| **`DA_86s` (`scON`)** | `4000` (`2300`) | `86.20 ± 0.05 s` | `0.994×` | `0.96706` | `2.33` | `17.60` | `65.59` | `0.332%` | `18.15%` | `4/5` |
| `DA_86s` (`scOFF`) | `4,000` (`2,300`) | `86.20 ± 0.05 s` | `0.994×` | `0.96720` | **`0.00`** | `17.58` | `65.49` | `0.414%` | `16.63%` | **`5/5 SWEEP`** |
| `DA_86s` (`g1cuda`) | `4,000` (`2,300`) | `86.20 ± 0.05 s` | `0.994×` | `0.96760` | **`0.67`** | `17.58` | `65.50` | `2.392%` | `27.50%` | **`5/5 SWEEP`** |
| **`DA_90s` (`scON`)** | `4180` (`2300`) | `90.60 ± 0.37 s` | `1.045×` | `0.96717` | `2.00` | `17.78` | `65.17` | `0.319%` | `17.97%` | `4/5` |

### 2.2 Dedicated-Anneal Causal Discoveries (`DA-Screen 3 / 4 / 5`)
1. **Entropy-Temperature Decoupling (`--temp-lr-decay-iters 35000`)**: Decoupling SAC temperature LR decay from the short actor horizon (`T=4,000`) lifted `DA86` Return **`0.96468 → 0.96596` (`+1.28×10⁻³`)**, cut Local MPJPE **`19.14 → 18.30 mm` (`-0.83 mm`)**, cut gMPJPE **`71.73 → 68.27 mm` (`-3.46 mm`)**, and reduced live fails `3 → 1`.
2. **Late-Stage EMA-Lag Proof (`ema_tau = 0.004` vs `0.012 / 0.022`)**: At `T=4,000`, `ema_tau=0.004` (`250`-iter lag) trailed its own raw online actor by **`-0.46 mm` MPJPE** (`18.30` vs `17.84 mm`, `0.96596` vs `0.96620`). Raising EMA tracking to `0.022` (`DA86_J`: `0.96638`, `18.11 mm`) and balancing at **`ema_tau = 0.012`** with earlier Exam #2 @ `3,100` (`DA86_M`: **`0.96668`, `0f`, `17.88 mm`**) achieved **`+0.71×10⁻³` Return & `-0.43 mm` MPJPE** over slow `0.004` EMA.

---

## 3. KDA-v4 Systems Stack & `122.9 s → ~85 s` Engineering Waterfall

![KDA-v4 Engineering Waterfall and Solo RTX 5090 ABBA](figures_v31/fig2_v31_engineering_and_kda4_waterfall.png)

- **Cut #1 (Zero-Copy Mmap + Async Pinned DMA + Curriculum Cache)**: Launch→`it=1` cut **`9.200 → 4.749 s` (`-4.45 s`, `1.94×`)**.
- **Cut #2 (`_ExamSymFastActor` Exact Sym-BF16 + Stratified `25%` First-Exam)**: Exam #1 cut **`7.863 → 2.221 s` (`-5.64 s`, `3.54×` warm; `-13.9 s` vs `v3.0` `s0` cold)**; `--exam-fp8` **rejected** (`1 → 8` false falls).
- **Cut #3 (`--early-v-updates 2` in `H=12`)**: `H=12` steady step time **`15.00 → 14.50 ms/it`** (`-15.2 W`).
- **Cut #4 (`--actor-rollout-fp8`) — Scientifically Rejected**: `H=24` steady step time **`26.166 → 26.556 ms/it` (`+0.389 ms/it` SLOWER)** due to quantization overhead at `B=1024`. Full telemetry in [`kda4_rtx5090_report.md`](./kda4_rtx5090_report.md).

---

## 4. Wave-4A/B/C/D Causal Ablations (32 Short + 7 Full `35k` Runs)

![Wave-4 Causal Ablations](figures_v31/fig3_v31_wave4_causal_ablations.png)

1. **Horizon Polish Cliff (`H=16/18` vs `H=24`)**: H=16/18 without H=24 polish suffers 27-33 live scON fails (mean 30.7f, SC 0.39%), whereas just 600 H=24 polish iters collapses fails 31->2 (-94%) and SC 0.39%->0.30%.
2. **`2ex` vs `1ex` (`-0.57 mm` MPJPE Causal Proof)**: Identical 2.2k ultraSharp s0 with Exam #2@3.5k (2ex, 1.8s cost -> rf_only=1, rev_bins 17.9k->9.4k) beats delayed-Exam #2 (1ex) by -0.57 mm MPJPE, +0.00060 Return, -2.3 mm gMPJPE, unlocking the first <1.00x 5/5 clean sweep.
3. **`ceilSafe / sharp / ultraSharp` Dual-Horizon & OOD Pareto**: ultraSharp unlocks 17.77 mm & 5/5 sweep @ 86.65s (8w / ~84.5s solo) AND achieves the highest zero-shot OOD LAFAN1 (0.84901, 2f) at 35k while staying within -0.00039 Return of ceilSafe (0.97307).
4. **Early `vU=2` vs Strict `vU=3`**: In H=12, early vU=2 beats strict vU=3 on wall-clock (-1.51s by it=4000), fails (2 vs 5), and Return (+0.00006).

---

## 5. Hard-Tail (`2,446`), Paired Sim2Sim (`129,514`), Error Pareto, Self-Contact & Quantiles

![Hard-Tail CDF, Paired Sim2Sim, Error Pareto and Catalog Quantiles](figures_v31/fig4_v31_hardtail_sim2sim_quantiles.png)

### 5.1 Hard-Tail (`2,446` Clips) & Exact Paired `129,514`-Clip Sim2Sim Fidelity (`mjwarp_scON` vs `g1cuda_129k`)

| Model / Checkpoint | HT `2,446` Ret ↑ | HT Fails ↓ | HT MPJPE | Sim2Sim `ΔRet` (`10⁻³`) | `\|ΔRet\|` (`10⁻³`) ↓ | `ΔMPJPE` (mm) | Pearson `r` ↑ | Pass Agree % ↑ |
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

### 5.3 Causal Failure Audit (`mjwarp_scON` vs `mjwarp_scOFF` vs `g1cuda_129k`, `388,542` Rollouts per Row)

| Model / Checkpoint (`n=3`) | `scON` Fails (`per_seed`) | `scOFF` Fails | `g1cuda` Fails | Primary `scON` Failure Mode(s) | Top `scON` Families |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **v3.1 Anytime `it=4,000`** | `2` (`[1, 0, 1]`) | **`0`** | `1` | `live_self_collision_impulse`:2 | `stand_up_lying_side_R`(1), `jog_avoid_bump_spin_270_R`(1) |
| **v3.1 Anytime `it=35,000`** | `0` (`[0, 0, 0]`) | **`0`** | `0` | None (`0` fails) | — |
| **v3.1 Anytime `it=36,500`** | `2` (`[2, 0, 0]`) | **`0`** | `0` | `live_self_collision_impulse`:2 | `street_avoid_car_360_jog_R`(2) |
| **v3.1 `DA_86s`** | `7` (`[2, 2, 3]`) | **`0`** | `2` | `live_self_collision_impulse`:7 | `walk_the_dog_ff_000_pull_leash_R`(2), `walk_the_dog_turn_000_R`(2), `flip_360_hero_landing`(1) |
| **v3.1 `DA_90s`** | `6` (`[0, 5, 1]`) | **`0`** | — | `live_self_collision_impulse`:6 | `kneeling_stop`(2), `inj_right_leg_stoop_down_R_max`(1), `injured_R_leg_walk_ff_start_270`(1) |

---

## 6. Zero-Shot OOD LAFAN1 & Strong Push Robustness (`2,048` Clips)

| Model / Checkpoint (Solo RTX 5090 `n=3`) | OOD LAFAN1 Ret ↑ | OOD Fails / 40 ↓ | OOD MPJPE (mm) | Clean Push (f) | Light Push (f) | Strong Push (f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *XMimic-v6 `bones1` (`86.7s`)* | `0.73433` | `10.67` | `29.16` | `0.96695` (`0.33f`) | `0.94923` (`0.33f`) | `0.91168` (`2.67f`) |
| *MimicDuo v3.0 (`35k`, `15.9m`)* | `0.83692` | `3.00` | `26.44` | `0.97432` (`0.00f`) | `0.95265` (`0.00f`) | `0.91132` (`0.33f`) |
| **v3.1 `DA_80s` (`80.9s`)** | `0.80945` | `2.67` | `29.26` | `0.96780` (`0.00f`) | `0.94566` (`0.00f`) | `0.90184` (`1.67f`) |
| **v3.1 `DA_86s` (`86.2s`)** | `0.80387` | `4.33` | `28.56` | `0.96840` (`0.00f`) | `0.94654` (`0.00f`) | `0.90269` (`1.00f`) |
| **v3.1 `DA_90s` (`90.6s`)** | `0.80657` | `3.67` | `28.81` | `0.96854` (`0.00f`) | `0.94649` (`0.00f`) | `0.90226` (`1.00f`) |
| **v3.1 Anytime `it=4,000`** | `0.79851` | `4.00` | `29.11` | `0.96753` (`0.00f`) | `0.94552` (`0.00f`) | `0.90122` (`1.00f`) |
| **v3.1 Anytime `it=35,000`** | `0.82750` | `3.33` | `26.49` | `0.97405` (`0.00f`) | `0.95249` (`0.00f`) | `0.91082` (`0.33f`) |
| **v3.1 Anytime `it=36,500`** | `0.83217` | `3.67` | `26.58` | `0.97403` (`0.00f`) | `0.95244` (`0.00f`) | `0.91066` (`0.33f`) |

---

## 7. Honest Limitations & Threats to Validity

1. **Anytime `v3.1@4,000` (`85.40 s = 0.985×`) Sub-`1.00×` MPJPE Gap (`+0.17 mm`)**: Anytime `v3.1` retains `lr_actor = 2.1e-4` at `it=4,000` so the same single trajectory continues monotonically to **`0 / 1,165,626` failures** at `it=35,000` (`15.32 m`). At `85.40 s` (`0.985×`), Anytime beats `XMimic-v6` on 4/5 `scON` metrics (`Ret +0.67×10⁻³`, `0.67` vs `1.67` fails, `gMPJPE -3.64 mm`, `SC -0.024%`) with a `+0.17 mm` MPJPE delta (`17.99` vs `17.82 mm`), achieving a clean 5/5 Anytime sweep at **`103.82 s` (`1.20×`, `-19.1 s` faster than `v3.0`)**.
2. **Dedicated-Anneal `DA_86s` (`86.20 s = 0.994×`) `scON`-Only Failures (`2.33` vs `1.67`)**: `DA_86s` decisively outperforms `XMimic-v6` inside `< 1.00×` on Return (`+1.42×10⁻³`), Local MPJPE (`-0.22 mm`: `17.60` vs `17.82 mm`), Global gMPJPE (`-5.68 mm`), Step SC (`-0.017%`), Zero-Shot OOD LAFAN1 (`+69.5×10⁻³`, `4.33` vs `10.67` fails), and Strong Push (`1.00` vs `2.67` fails), AND cleanly sweeps 5/5 on BOTH **`mjwarp_scOFF` (`0 / 388,542` fails!)** and **`g1cuda_129k`**. However, under live `mjwarp_scON` it logs `2.33` (`[2, 2, 3]`) vs `1.67` (`[0, 4, 1]`) failures — every single failure traced by our causal audit to rigid self-collision impulses (`0` failures on `scOFF`).
3. **Single Twin-Pair Self-Collision Impulse at Anytime `it=36,500` (`s0`)**: While Anytime `it=35,000` achieves `0 / 388,542` failures across ALL 3 simulators (`100.00000%` Sim2Sim pass agreement), `it=36,500` exhibits `2` `mjwarp_scON`-only failures on `s0` (`street_avoid_car_360_jog_R_001__A432` + `_M` mirror twin; `0` failures on `scOFF` & `g1cuda`).
4. **Host Multi-Tenant Occupancy Disclosure & `DA_70s_s1` Startup Blip**: During Anytime `s2`'s final tail (`07:26Z`) and the 1-wide sequential `DA_60s..DA_90s` runs on idle `g2`, unrelated `simiao` jobs occupied 1–3 separate GPUs on the shared 8-GPU host (logged verbatim in `host_occupancy_before` of `mimicduo_v31_da_solo_summary.json`; `s2` vs `s0` Anytime total delta was `+0.04%`, and `DA_60s/80s/86s` wall SD stayed `0.05–0.06 s`). Additionally, `DA_70s_s1` incurred a one-off `+3.4 s` startup blip (`setup_and_capture = 8.03 s` vs `4.64–4.89 s` on `s0/s2`), reported faithfully in `DA_70s`'s `71.02 ± 1.88 s` mean ± SD.
5. **Single-GPU RTX 5090 Primary Scope & Negative-ROI Exclusions**: `v3.1` Stage-3/4 verification focuses on the primary single-GPU RTX 5090 (`sm_120`, 575 W TDP) arena (multi-GPU RTX 6000D cross-hardware parity was established in `v3.0`). Negative-ROI engineering/algorithmic trials (`--actor-rollout-fp8` `+0.389 ms/it` slower, `--exam-fp8` `1→8` false falls, `H=16/18` `27–33` fails cliff, `1ex` `+0.57 mm` MPJPE regression) are all transparently reported and excluded. Physical Unitree G1 hardware transfer remains future validation.

### Reproducibility
```bash
# Reproduce frozen MimicDuo v3.1 Anytime Champion (0->16m):
MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/mimicduo_v31_champ_s0 SEED=0 bash configs/run_mimicduo_v31_champ.sh

# Reproduce Dedicated-Anneal 60s-90s Sprint (BUDGET=60|70|80|86|90):
BUDGET=86 MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/DA_86s_s0 SEED=0 bash configs/run_mimicduo_v31_da_sprint.sh
```
