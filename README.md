# MimicDuo v3.1 — Sub-`1.00×` Anytime & Dedicated-Anneal Zero-WM Motion Tracking on `G1CUDA`

Official research codebase for **MimicDuo v3.1** — differentiable first-order Max-Entropy whole-body motion tracking for Unitree G1 powered by the specialized **`G1CUDA`** Primal-Newton differentiable physics engine, Native CUDA Capsule Self-Collision, **`pi_body` / `pi_skip=3`** local-pelvis policy architecture, **32-atom HL-Gauss** distributional critic, **Wave-4 UltraSharp-2ex** Anytime & Dedicated-Anneal schedules, and the **KDA-v4** Blackwell `sm_120` systems stack (zero-copy `bones_mmap_v1` + async pinned-DMA H2D, bit-exact curriculum cache, `_ExamSymFastActor` exact Sym-BF16 + mirror-paired stratified `25%` rotating Exam, and dynamic early critic cadence).

All `MimicDuo v3.1` checkpoints are **100% deployable Standard Sim2Real (`Standard S2R`, Zero-WM)** policies (`deployable_verified = True`, proprioceptive-only observations, full domain randomization, action-rate smoothing, and capsule self-contact penalties), evaluated on the **exact official `129,514`-clip BONES-SEED catalog (`47,334,592` frames, `catalog_sha256 = a507daa4...`)** under unified **MuJoCo-Warp live `scON` (primary)**, `scOFF`, native `G1CUDA`, zero-shot OOD `LAFAN1`, and `2,048`-clip `Strong Push` perturbations on solo **NVIDIA GeForce RTX 5090 (`sm_120`, `n=3`)**.

---

## Headline `MimicDuo v3.1` Achievements (Solo RTX 5090 `n=3`)

1. **Sub-`1.00× XMimic-v6` Anytime & Dedicated-Anneal Pareto Envelope (`80–86 s` vs `86.72 s`)**:
   - **Anytime `v3.1` @ `it=3,950 / 4,000` (`83.82 s / 85.40 ± 0.34 s` = `0.967× / 0.985×` XMimic-v6)**: Beats clean solo `XMimic-v6 bones1` (`86.72 s`, `scON Ret = 0.96564`, `1.67` fails `[0, 4, 1]`, `17.82 mm` MPJPE, `71.27 mm` gMPJPE, `0.35%` SC, `0.7343` LAFAN1, `2.67` Strong Push fails) on **4/5 live `scON` metrics** (`Ret = 0.96631`, `0.67` fails `[1, 0, 1]` / `0.00` fails at `it=3,950`, `gMPJPE = 67.63 mm`, `SC = 0.32%`), **Zero-Shot OOD `LAFAN1` (`0.7985` vs `0.7343`, `4.00` vs `10.67` fails)**, and **Strong Push (`1.00` vs `2.67` fails)** with `+0.17 mm` MPJPE (`17.99 mm`), reaching a **clean 5/5 Anytime sweep at `it=4,700` (`103.82 s = 1.197×`, `-19.1 s` faster than `v3.0`)**!
   - **Dedicated-Anneal `DA_80s` (`80.88 ± 0.05 s = 0.933×`) & `DA_86s` (`86.20 ± 0.05 s = 0.994×`)**: Using single-cosine actor annealing, **entropy-temperature decoupling (`--temp-lr-decay-iters 35000`, `-0.83 mm` MPJPE)**, and **low-lag EMA (`0.012` vs `0.004`, `-0.43 mm` MPJPE)**:
     - `DA_80s` (`0.933×`): `scON Ret = 0.96646`, **`0.67` fails**, `MPJPE = 17.87 mm`, `gMPJPE = 67.10 mm`, `SC = 0.325%`, **`LAFAN1 OOD = 0.8095` (`2.67` fails!)**.
     - `DA_86s` (`0.994×`): **`scON Ret = 0.96706` (`+1.42×10⁻³`)**, **`MPJPE = 17.60 mm` (`-0.22 mm`)**, **`gMPJPE = 65.59 mm` (`-5.68 mm`)**, **`SC = 0.332%`**, **`LAFAN1 OOD = 0.8039` (`+69.5×10⁻³`)**, `Strong Push = 1.00/2048` fails — achieving a **sub-`1.00×` 5/5 clean sweep on BOTH `mjwarp_scOFF` (`0 / 388,542` fails!) and `G1CUDA 129k` (`0.67` fails)** (live `scON`: `2.33` `[2, 2, 3]` vs `XMimic-v6`'s `1.67` `[0, 4, 1]`).
2. **Zero-Failure `15.32 min` Full-Catalog Polish (`0 / 1,165,626` Rollouts!)**:
   - **Anytime `v3.1` @ `it=35,000` (`919.42 ± 1.65 s = 15.32 min`, `-31.6 s` faster than `v3.0`)**: **`scON Ret = 0.97277`**, **`0 / 388,542` live `scON` fails (`[0, 0, 0]`)**, **`0 / 388,542` `scOFF` fails**, **`0 / 388,542` `G1CUDA` fails** (`0 / 1,165,626` total rollouts!), **`100.00000%` paired Sim2Sim pass agreement** (`|ΔRet| = 2.271×10⁻³`, Pearson `r = 0.98329`), `MPJPE = 16.03 mm`, `gMPJPE = 49.50 mm`, **`SC = 0.29%`**, `OOD LAFAN1 = 0.8275`, `Strong Push = 0.33/2048` fails.
   - **Anytime `v3.1` @ `it=36,500` (`958.63 s = 15.98 min`)**: `scON Ret = 0.97280`, `MPJPE = 16.02 mm`, `gMPJPE = 49.45 mm`, `SC = 0.29%`, `OOD LAFAN1 = 0.8322`, `Strong Push = 0.33/2048` fails (`0.67` `scON`-only fails `[2, 0, 0]`; `0` on `scOFF` & `G1CUDA`).
3. **KDA-v4 Blackwell `sm_120` Systems Stack (`14`-Leg Solo RTX 5090 ABBA, `0.0%` Thermal Throttling)**:
   - **Cut #1 (Zero-Copy `bones_mmap_v1` + Async Pinned-DMA H2D + Bit-Exact Curriculum Cache)**: Launch→`it=1` cut **`9.200 → 4.749 s` (`1.937×`, `-4.451 s`)**; `0.006 s` vs `0.680 s` curriculum build (`113×`).
   - **Cut #2 (`_ExamSymFastActor` Exact Sym-BF16 + Mirror-Paired Stratified `25%` First-Exam)**: Exam #1 cut **`7.863 → 2.221 s` (`3.540×` warm / `-13.9 s` vs `v3.0 s0` cold)** with `100%` library coverage in 4 rounds (`66/66` zero-fall exams after Exam #1; `--exam-fp8` rejected after `1 → 8` false-positive falls).
   - **Cut #3 (`--early-v-updates 2` in `H=12 → vU=3` in `H=24`)**: `H=12` steady step cut **`15.000 → 14.500 ms/it` (`-15.2 W`)**.
   - **Cut #4 (`--actor-rollout-fp8`) — Transparently Rejected**: Measured **`+0.389 ms/it` SLOWER** (`26.167 → 26.556 ms/it` at `B=1024`) due to dynamic FP8 quantization overhead; kept OFF by default.

---

## Visual Summary (All 5 Camera-Ready 300-DPI `v3.1` Figures)

### 1. Solo RTX 5090 Anytime Wall-Clock Benchmark (`0 → 16 min`, `n=3`)
![Solo RTX 5090 Anytime Wall-Clock Curves](docs/figures_v31/fig1_v31_anytime_wallclock_5090.png)

| Method / Milestone (Solo RTX 5090 `59:g0`, Official `129,514`, Live `mjwarp_scON`) | `n` | E2E Wall (s) | Ratio vs XMv6 | `scON` Ret ↑ | `scON` Fails ↓ | `scOFF` Fails | MPJPE (mm) ↓ | gMPJPE (mm) ↓ | `scON` SC% ↓ | LAFAN1 OOD ↑ | Strong Push Fails ↓ |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *XMimic-v6 `bones1` (`it=1,150`)* | 3 | `86.72s` | `1.000×` | `0.96564` | `1.67` (`[0,4,1]`) | `1.67` | `17.82` | `71.27` | `0.35%` | `0.7343` | `2.67/2048` |
| **MimicDuo v3.1 `DA_80s` (`it=3,750`)** | 3 | **`80.88s`** | **`0.933×`** | **`0.96646`** | **`0.67`** | `0.00` | `17.87` | **`67.10`** | **`0.325%`** | **`0.8095`** | **`1.67/2048`** |
| **MimicDuo v3.1 `DA_86s` (`it=4,000`)** | 3 | **`86.20s`** | **`0.994×`** | **`0.96706`** | `2.33` (`[2,2,3]`) | **`0.00`** | **`17.60`** | **`65.59`** | **`0.332%`** | **`0.8039`** | **`1.00/2048`** |
| **MimicDuo v3.1 Anytime (`it=3,950`)** | 3 | **`83.82s`** | **`0.967×`** | **`0.96619`** | **`0.00`** | — | `18.06` | **`67.93`** | **`0.32%`** | — | — |
| **MimicDuo v3.1 Anytime (`it=4,000`)** | 3 | **`85.40s`** | **`0.985×`** | **`0.96631`** | **`0.67`** (`[1,0,1]`) | **`0.00`** | `17.99` | **`67.63`** | **`0.32%`** | **`0.7985`** | **`1.00/2048`** |
| **MimicDuo v3.1 Anytime (`it=4,700`)** | 3 | **`103.82s`** | **`1.197×`** | **`0.96752`** | **`0.67`** | — | **`17.55`** | **`64.82`** | **`0.32%`** | — | — |
| **MimicDuo v3.1 Anytime (`it=35,000`)** | 3 | **`919.42s`** | `10.602×` | **`0.97277`** | **`0.00`** (`[0,0,0]`) | **`0.00`** | **`16.03`** | **`49.50`** | **`0.29%`** | **`0.8275`** | **`0.33/2048`** |
| **MimicDuo v3.1 Anytime (`it=36,500`)** | 3 | `958.63s` | `11.054×` | **`0.97280`** | `0.67` (`[2,0,0]`) | **`0.00`** | **`16.02`** | **`49.45`** | **`0.29%`** | **`0.8322`** | **`0.33/2048`** |
| *MimicDuo v3.0 Sweep (`it=4,700`)* | 3 | `122.9s` | `1.42×` | `0.96739` | `1.33` | `0.00` | `17.55` | `65.81` | `0.33%` | — | — |
| *MimicDuo v3.0 Final (`it=35,000`)* | 3 | `951.9s` | `10.98×` | `0.97316` | `2.67` | `0.00` | `15.85` | `48.81` | `0.31%` | `0.8369` | `0.33/2048` |

*All numbers sourced programmatically from [`docs/v31_master_summary.json`](docs/v31_master_summary.json), [`docs/boneseed_v31_report.md`](docs/boneseed_v31_report.md), and [`docs/kda4_rtx5090_report.md`](docs/kda4_rtx5090_report.md).*

### 2. Dedicated-Anneal `60s–90s` Sprint Pareto Envelope (`DA_60s .. DA_90s`, `n=3`)
![Dedicated-Anneal 60s-90s Sprint Pareto Envelope](docs/figures_v31/fig5_v31_dedicated_anneal_60_90s.png)

### 3. KDA-v4 Engineering Waterfall (`122.9 s → 85.4 s`) & Solo RTX 5090 14-Leg ABBA
![KDA-v4 Engineering Waterfall and Solo RTX 5090 ABBA](docs/figures_v31/fig2_v31_engineering_and_kda4_waterfall.png)

### 4. Wave-4A/B/C/D Causal Ablations (`32` Short + `7` Full `35k` Runs)
![Wave-4 Causal Ablations](docs/figures_v31/fig3_v31_wave4_causal_ablations.png)

### 5. Official Hard-Tail (`2,446`), Paired Sim2Sim (`129,514`), Error Pareto & Fine Quantiles
![Hard-Tail CDF, Paired Sim2Sim, Error Pareto and Catalog Quantiles](docs/figures_v31/fig4_v31_hardtail_sim2sim_quantiles.png)

---

## Core Architecture (`MimicDuo v3.1`)

- **`G1CUDA` Differentiable Physics Engine** (`csrc/`, `g1cuda/`): Zero-spill (`0 B` stack / `0` spills) warp-cooperative Primal-Newton forward + analytical SPD IFT adjoint VJP (`5 ms × 4` substeps = `20 ms`), Issue #1 fail-closed `adj_failed` masking, Issue #3 failed-row `NaN` write-back & recovery, and fused `csrc/g1_pi_body.cu` (`224D` local-pelvis 14-body FK + analytical VJP).
- **Native CUDA Capsule Self-Collision** (`csrc/g1_capsule_sc.{h,cu}`, `gsac/native_capsule_sc.py`): Analytic leg/body capsule clearance cost and joint-space gradient (`baked/g1_capsules_sm.bin`).
- **Deployable `1704D` Actor + 32-Atom HL-Gauss Critic** (`gsac/sapo_train.py`, `gsac/pi_body.py`, `gsac/networks.py`): GPU-native direct init, Pelvis-anchored (`--root-anchor-mode pelvis`) deployable Actor (`obs_hist=10`, `full6d`, `224D pi_body`, `pi_skip=3`, 8 future goals `0,1,2,3,8,16,28,44`, `GoalBottleneck64`, `2048→1024→512→256` Pyramid MLP, exact $Z_2$ symmetry, input-only split-whitened `NorMuon`), 32-atom HL-Gauss Critic (`--early-v-updates 2` in `H=12` → `vU=3` in `H=24`), and decoupled `--temp-lr-decay-iters`.
- **KDA-v3 + KDA-v4 Systems Stack** (`nablamimic_pt/bones_motion.py`, `gsac/bones_curriculum.py`, `gsac/sym_fast_ops.py`, `gsac/fast_nets.py`, `gsac/fast_kernels.py`):
  - **KDA-v3**: Fused $Z_2$ eigenblock whitened NorMuon + 3-stream DAG (`OPT-1`), exact $2\times$ half-width `Sym-Hadamard` + Rowwise Sym-FP8 `v_mid` + Fused Even-Head HL-Gauss (`OPT-2`), multi-stream CUDA-graphed `refresh_whitening()` (`OPT-3`).
  - **KDA-v4**: Zero-copy `bones_mmap_v1` binary loader + async double-buffered pinned-DMA H2D (`Cut #1`), bit-exact `curr_cache` (`113×`), `_ExamSymFastActor` exact Sym-BF16 + mirror-paired stratified `--exam-first-frac 0.25` rotating Exam (`Cut #2`), dynamic `--early-v-updates` (`Cut #3`), and Exam-inclusive Triton cache warmup (`scripts/warmup_v31_cache.py`).

---

## Honest Limitations

1. **Anytime `v3.1@4,000` (`85.40 s = 0.985×`) Sub-`1.00×` Local MPJPE Gap (`+0.17 mm`)**: Anytime `v3.1` retains `lr_actor = 2.1e-4` at `it=4,000` so the same single run continues to `0 / 1,165,626` failures at `15.32 min`, trading `+0.17 mm` MPJPE (`17.99` vs `17.82 mm`) at `85.40 s` before sweeping 5/5 at `103.82 s` (`1.197×`).
2. **Dedicated-Anneal `DA_86s` (`86.20 s = 0.994×`) Live `scON`-Only Failures (`2.33` vs `1.67`)**: `DA_86s` cleanly beats `XMimic-v6` on Return (`+1.42×10⁻³`), Local MPJPE (`-0.22 mm`), gMPJPE (`-5.68 mm`), SC% (`-0.017%`), OOD LAFAN1 (`+69.5×10⁻³`), Strong Push (`1.00` vs `2.67` fails), AND sweeps 5/5 on both `mjwarp_scOFF` (`0 / 388,542` fails) and `G1CUDA`, while logging `2.33` (`[2, 2, 3]`) vs `1.67` (`[0, 4, 1]`) live `scON`-only rigid self-collision impulse failures.
3. **Single Twin-Pair Self-Collision Impulse at Anytime `it=36,500` (`s0`)**: Anytime `it=35,000` achieves `0 / 1,165,626` failures across all 3 simulators, while `it=36,500` exhibits `2` `scON`-only failures on `s0` (`street_avoid_car_360_jog_R_001__A432` + `_M` mirror twin; `0` on `scOFF` & `G1CUDA`).
4. **Negative-ROI Exclusions & Simulation-Only Scope**: Both `--actor-rollout-fp8` (`+0.389 ms/it` slower) and `--exam-fp8` (`1 → 8` false falls) were transparently rejected and remain OFF by default; all evaluations are conducted in physics simulation (real Unitree G1 hardware transfer remains future validation).

---

## Quick Start

### 1. Build CUDA Libraries & Run Full Verification Suite
```bash
make build
make test
```
`make build` compiles `libg1cuda_<arch>.so`, `libg1cuda_task_<arch>.so` (including `g1_pi_body.cu`), and `libg1_capsule_sc_<arch>.so` with `0 B` stack / `0` spills on hot kernels. `make test` runs all 8 verification suites (`tests/test_v31_sprint.py` + all 7 `v3.0` suites; see [`tests/verification_log_v31_sm89.txt`](tests/verification_log_v31_sm89.txt)).

### 2. Build Zero-Copy Mmap + Curriculum Cache & Pre-Warm Triton (Optional, `-4.45 s` Startup & Zero Cold Exam)
Licensed BONES-SEED motion tensors are **not** redistributed here. Verify your local `bones_seed_paper_129514_compact.pt` against [`results/bones_seed_129514_fingerprint.json`](results/bones_seed_129514_fingerprint.json) (`catalog_sha256 = a507daa44611020d...`), then optionally build the fast `/dev/shm` cache and pre-warm Triton kernels:
```bash
python3 scripts/prepare_v31_fast_cache.py \
  --bones-pt /path/to/bones_seed_paper_129514_compact.pt \
  --tier1-tables /path/to/bones_seed_129514_tier1_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_v31_cache \
  --seeds 0,1,2

python3 scripts/warmup_v31_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_v31_cache \
  --triton-cache /tmp/mimicduo_triton_v31
```

### 3. Train Frozen `MimicDuo v3.1` Anytime Champion or Dedicated-Anneal Sprint (`Standard S2R`)
```bash
# Frozen MimicDuo v3.1 Anytime Champion (0 -> 16m; it=4,000 @ ~85.4s, it=35,000 @ ~15.3m)
MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/mimicduo_v31_champ_s0 SEED=0 \
bash configs/run_mimicduo_v31_champ.sh

# Frozen Dedicated-Anneal Sprint (BUDGET=60|70|80|86|90 seconds on RTX 5090)
BUDGET=86 MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/DA_86s_s0 SEED=0 \
bash configs/run_mimicduo_v31_da_sprint.sh
```
*(You may also pass `BONES_PT=/path/to/bones_seed_paper_129514_compact.pt` directly without `MMAP_DIR`.)*

### 4. Evaluate on Full `129,514`-Clip BONES-SEED, OOD `LAFAN1` & `Strong Push`
```bash
BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
CKPT=/path/to/mimicduo_v31_anytime_rtx5090_s1_it035000.pt \
OUT_DIR=eval_out \
bash configs/eval_129k.sh

python3 scripts/eval_push_robustness.py \
  --method gsac --ckpt /path/to/mimicduo_v31_anytime_rtx5090_s1_it035000.pt \
  --dataset bones_seed --bones-pt /path/to/bones_seed_paper_129514_compact.pt \
  --num-clips 2048 --seed 0 --out eval_out/push_robustness.json
```

---

## Reports, Data & Release Archives

### `v3.1-g1-mimicduo-sub1x` (Current Release)
- **Complete Technical Report**: [`docs/boneseed_v31_report.md`](docs/boneseed_v31_report.md)
- **KDA-v4 Blackwell Systems & Kernel Report**: [`docs/kda4_rtx5090_report.md`](docs/kda4_rtx5090_report.md)
- **Publication Figures (300 DPI)**: [`docs/figures_v31/`](docs/figures_v31/) (`fig1`–`fig5`)
- **Structured Data & Verification Manifests**: [`docs/v31_master_summary.json`](docs/v31_master_summary.json), [`docs/v31_per_clip_failure_audit.json`](docs/v31_per_clip_failure_audit.json), [`docs/wave4_ablation_summary.json`](docs/wave4_ablation_summary.json), [`docs/kda4_abab_59_rtx5090_sm120.json`](docs/kda4_abab_59_rtx5090_sm120.json), [`docs/SHA256SUMS_v31.txt`](docs/SHA256SUMS_v31.txt)
- **Pretrained `v3.1` Champion Checkpoints**: Attached directly to the [`v3.1-g1-mimicduo-sub1x`](https://github.com/Motphys/MimicDuo-research/releases/tag/v3.1-g1-mimicduo-sub1x) GitHub Release (12 frozen Standard S2R checkpoints across solo RTX 5090 `n=3`: Anytime `it=4,000` & `it=35,000`, plus Dedicated-Anneal `DA_80s` & `DA_86s`).

### Historical `v3.0-g1-mimicduo-anytime` & `v2.0-g1-mimicduo-paper-final` Archives (Preserved Intact)
- **`v3.0` Dual-Blackwell Release**: [`docs/boneseed_v3_report.md`](docs/boneseed_v3_report.md), [`docs/kda3_rtx5090_report.md`](docs/kda3_rtx5090_report.md), [`docs/figures_v3/`](docs/figures_v3/) (`fig1`–`fig6`), [`docs/v3_master_summary.json`](docs/v3_master_summary.json), [`docs/SHA256SUMS_v3.txt`](docs/SHA256SUMS_v3.txt), [`configs/run_mimicduo_v3_champ.sh`](configs/run_mimicduo_v3_champ.sh).
- **`v2.0` Paper-Final Release**: [`reports/mimicduo_v2_final_paper_report.md`](reports/mimicduo_v2_final_paper_report.md), [`reports/boneseed_paper_report.md`](reports/boneseed_paper_report.md), [`reports/kda2_rtx5090_report.md`](reports/kda2_rtx5090_report.md), [`reports/figs/`](reports/figs/), [`tables/`](tables/), [`results/`](results/), and [`configs/train_mimicduo_pelvis_15m.sh`](configs/train_mimicduo_pelvis_15m.sh).
