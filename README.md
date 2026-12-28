# MimicDuo v3.0 — Anytime Zero-WM Whole-Body Motion Tracking on `G1CUDA`

Official research codebase for **MimicDuo v3.0** — differentiable first-order Max-Entropy whole-body motion tracking for Unitree G1 powered by the specialized **`G1CUDA`** Primal-Newton differentiable physics engine, Native CUDA Capsule Self-Collision, **`pi_body` / `pi_skip=3`** local-pelvis policy architecture, **32-atom HL-Gauss** distributional critic, **2-Phase Anytime EMA & Horizon Switch (`H=12 → 24`)**, and the **KDA-v3** Blackwell `sm_120` kernel stack (`OPT-1 + OPT-2 + OPT-3`).

All `MimicDuo v3.0` checkpoints are **100% deployable Standard Sim2Real (`Standard S2R`, Zero-WM)** policies (`deployable_verified = True`, proprioceptive-only observations, full domain randomization, action-rate smoothing, and capsule self-contact penalties), evaluated on the **exact official `129,514`-clip BONES-SEED catalog (`47,334,592` frames, `catalog_sha256 = a507daa4...`)** under unified **MuJoCo-Warp live `scON` (primary)**, `scOFF`, native `G1CUDA`, zero-shot OOD `LAFAN1`, and `2,048`-clip `Strong Push` perturbations.

---

## Headline `MimicDuo v3.0` Achievements (Dual-Blackwell Single-GPU Benchmark)

1. **Anytime `< 1.5× XMimic-v6` Full 5-Metric Clean Sweep on Both Blackwell SKUs (Same-Device Solo `n=3`)**:
   - **Solo RTX 6000D (`86:g0`)**: Against solo `XMimic-v6 bones1` (`89.8 s`, `scON Ret = 0.96570`, `Fails = 3.3`, `MPJPE = 17.75 mm`, `gMPJPE = 71.20 mm`, `SC = 0.34%`), **`MimicDuo v3`** already surpasses `XMimic-v6` on Return, Fails, gMPJPE, and SC% at **`it=4,300` (`112.4 s = 1.25×`)** and achieves a **0-fail 5-metric clean sweep at `it=4,700` (`123.7 s = 1.38×`)**: `scON Ret = 0.96724 ± 0.00043`, **`Fails = 0.0 ± 0.0`**, **`MPJPE = 17.73 ± 0.18 mm`**, **`gMPJPE = 66.36 ± 0.80 mm`**, **`SC = 0.32%`**.
   - **Solo RTX 5090 (`59:g0`)**: Against solo `XMimic-v6 bones1` (`86.72 s`, `scON Ret = 0.96564`, `Fails = 1.67`, `MPJPE = 17.82 mm`, `gMPJPE = 71.27 mm`, `SC = 0.35%`), **`MimicDuo v3`** delivers a **full 5-metric 3-seed sweep at `it=4,700` (`122.9 s = 1.42×`)**: `scON Ret = 0.96739 ± 0.00029`, `Fails = 1.33` (`s1=0, s2=0`; `0.00` on `scOFF` & `G1CUDA`), **`MPJPE = 17.55 ± 0.10 mm`**, **`gMPJPE = 65.81 ± 1.28 mm`**, **`SC = 0.33%`**.
   - **Exact-Parity `0–90 s` Prefix Curve (`it=600..3,200`)**: Drops live `scON` failures from `450–525` at `15–19 s` down to **`1.7–2.7` fails by `80 s`** (`0.89×–0.93×` XMimic-v6) with verified splice parity (`ΔRet ≤ 0.00011` at `it=3,600`).
2. **Full 15.6–15.8 min Anytime Polish (`Standard S2R`, Zero-WM)**:
   - **Solo RTX 5090 (`it=35,000`, `951.0 s` / `15.85 min`)**: **`scON Ret = 0.97316 ± 0.00006`**, `MPJPE = 15.85 ± 0.07 mm`, **`gMPJPE = 48.81 ± 0.17 mm`**, **`SC = 0.31%`**, `scOFF Fails = 0.00`, `G1CUDA Fails = 0.00` (`scON Fails = 2.67`: `s1=0, s2=0`, `s0=8` in a single acrobatic family; see Honest Limitations).
   - **Solo RTX 6000D (`it=32,500`, `936.3 s` / `15.60 min`)**: **`scON Ret = 0.97297 ± 0.00006`**, **`Fails = 0.3 ± 0.5`** (`s1=0, s2=0, s0=1`), **`MPJPE = 15.83 ± 0.05 mm`**, `gMPJPE = 49.36 ± 0.20 mm`, **`SC = 0.30%`**, `G1CUDA Ret = 0.97384` (`0` fails).
3. **Zero-Shot OOD `LAFAN1` (`+10.3` to `+10.6 pts`) & `Strong Push` Robustness**:
   - **Zero-Shot `LAFAN1` OOD**: **`0.8369 ± 0.0040`** on RTX 5090 (`+0.1026` / **`+10.3 pts`** over `XMimic-v6` `0.7343 ± 0.0102`) and **`0.8253 ± 0.0088`** on RTX 6000D (`+0.1056` / **`+10.6 pts`** over `XMimic-v6` `0.7196 ± 0.0086`, `4` vs `11.0` fails).
   - **`2,048`-Clip `Strong Push` Perturbations** (`±1.0 m/s` lin + `±2.0 rad/s` ang every `2.5 s`): **`0.0/2048` fails** on RTX 6000D and **`0.33/2048` fails** on RTX 5090 (vs `2.67–3.33/2048` fails for `XMimic-v6` and `2.50/2048` for `MimicDuo v2_s2r`).
4. **Hard-Tail (`2,446` Clips) & Full `129,514`-Clip Paired Sim2Sim Fidelity**:
   - **Official Hard-Tail (`2,446` clips, live `scON`)**: **`Ret = 0.87150 ± 0.00019`** (`p50 = 0.8824`, `p1 = 0.7073`) vs `XMimic-v6` (`0.85755`, `p50 = 0.8573` — **`+13.95×10⁻³` mean / `+25.2×10⁻³` median gain!**).
   - **Paired `129,514`-Clip Sim2Sim (`mjwarp_scON` ↔ `G1CUDA`)**: `ΔRet = -0.00080`, **`|ΔRet| = 0.00229`**, **`ΔMPJPE = -0.007 mm`**, Pearson **`r = 0.98164`**, **`99.9979%`** pass agreement (`99.9997%` on RTX 6000D).
5. **KDA-v3 Blackwell `sm_120` Kernel Stack (`1.12×–1.23×` Speedup + 575 W Power-Wall Unlock)**:
   - On solo RTX 5090 (18-leg fresh-process ABBA, `0.0%` thermal throttle): Frozen `v3_champ` accelerates **`17.142 → 14.714 ms/it` (`1.165×`, warm startup `6.94 s`)** in `H=12` and **`28.965 → 25.786 ms/it` (`1.123×`; `1.166×` vs pre-KDA-v3 full-trunk `w3_champ`)** in `H=24` while cutting board power **`510.3 → 493.2 W` (`-17.1 W`)** and slashing `sw_power_cap` **`94.5% → 43.3%` (`-51.2 pp`)**. Full-trunk `w3_champ` accelerates **`18.322 → 14.929 ms/it` (`1.227×`)** in `H=12` and **`30.071 → 25.965 ms/it` (`1.158×`)** in `H=24`.

---

## Visual Summary (All 6 Camera-Ready 300-DPI Figures)

### 1. Dual-Blackwell Anytime Wall-Clock Curves (`0–90 s` Prefix + Full `15.8 min`)
![Dual-Blackwell Anytime Wall-Clock Curves](docs/figures_v3/fig1_v3_anytime_wallclock_5090_and_6000d.png)

| Method / Milestone (Official `129,514` Clips, Live `mjwarp_scON`) | GPU | `n` | E2E Wall (s) | vs XMv6 | `scON` Ret ↑ | `scON` Fails ↓ | `scOFF` Fails | MPJPE (mm) ↓ | gMPJPE (mm) ↓ | SC% ↓ | LAFAN1 OOD ↑ | Strong Push Fails ↓ |
| :--- | :---: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MimicDuo v3 Champion (Sprint `it=4,700`)** | 6000D | 3 | `123.7s` | **`1.38×`** | **`0.96724±0.00043`** | **`0.0±0.0`** | `0.3` | **`17.73±0.18`** | **`66.36±0.80`** | **`0.32%`** | — | — |
| **MimicDuo v3 Champion (Sprint `it=4,700`)** | 5090 | 3 | `122.9s` | **`1.42×`** | **`0.96739±0.00029`** | **`1.3±1.9`** (`s1,s2=0`) | **`0.0`** | **`17.55±0.10`** | **`65.81±1.28`** | **`0.33%`** | — | — |
| **MimicDuo v3 Champion (Final `it=32,500`)** | 6000D | 3 | `936.3s` | `10.43×` | **`0.97297±0.00006`** | **`0.3±0.5`** | **`0.0`** | **`15.83±0.05`** | `49.36±0.20` | **`0.30%`** | **`0.8253±0.0088`** | **`0.0/2048`** |
| **MimicDuo v3 Champion (Final `it=35,000`)** | 5090 | 3 | `951.0s` | `10.97×` | **`0.97316±0.00006`** | `2.7±3.8` (`s1,s2=0`) | **`0.0`** | **`15.85±0.07`** | **`48.81±0.17`** | **`0.31%`** | **`0.8369±0.0040`** | **`0.3/2048`** |
| XMimic-v6 `bones1` (`it=1,150`) | 5090 | 3 | `86.72s` | `1.00×` | `0.96564±0.00005` | `1.7±1.7` | `1.7` | `17.82±0.13` | `71.27±0.80` | `0.35%` | `0.7343±0.0102` | `2.7/2048` |
| XMimic-v6 `bones1` (`it=1,150`) | 6000D | 3 | `89.8s` | `1.00×` | `0.96570±0.00006` | `3.3±2.9` | `2.3` | `17.75±0.14` | `71.20±0.21` | `0.34%` | `0.7196±0.0086` | `3.3/2048` |
| MimicDuo v2_s2r (`it=36,000`, S2R Anchor) | 5090 | 2 | `883.1s` | `10.18×` | `0.96973±0.00063` | `3.0±1.0` | `1.0` | `16.64±0.28` | `55.73±1.24` | `0.34%` | `0.7637±0.0035` | `2.5/2048` |
| MimicDuo v2_s2r (`it=36,000`, S2R Anchor) | 6000D | 2 | `972.6s` | `10.83×` | `0.97074±0.00007` | `1.5±0.5` | `0.0` | `16.45±0.08` | `53.25±0.20` | `0.35%` | `0.7486±0.0215` | `2.5/2048` |
| XMimic-v4 `s2r_def` (`it=4,000`, S2R) | 6000D | 2 | `1269.9s` | `14.14×` | `0.93254±0.00006` | `335.5±58.5` | `2.5` | `22.08±0.02` | `146.25±2.01` | `11.53%` | `0.6362±0.0049` | `5.0/2048` |

*All numbers sourced programmatically from [`docs/v3_master_summary.json`](docs/v3_master_summary.json) & [`docs/boneseed_v3_report.md`](docs/boneseed_v3_report.md). Historical `v2.0` S2R/Bare 2×2 comparison remains archived in [`reports/mimicduo_v2_final_paper_report.md`](reports/mimicduo_v2_final_paper_report.md).*

### 2. `MimicDuo v1 → v2 → v3` Progression & Multi-Suite Scorecard
![MimicDuo v1 to v3 Evolution and Multi-Suite Comparison](docs/figures_v3/fig2_v3_evolution_and_multisuite.png)

### 3. Official Hard-Tail (`2,446` Clips) CDF, Paired Sim2Sim Gap & Failure Audit
![Hard-Tail CDF, Paired Sim2Sim Gap and Failure Diagnostics](docs/figures_v3/fig3_v3_hardtail_cdf_and_sim2sim_gap.png)

### 4. KDA-v3 Component Waterfall, ABBA Speedup & 575 W Power-Wall Telemetry
![KDA-v3 Waterfall, ABAB, NVML Power and nsys Breakdown](docs/figures_v3/fig4_v3_kda3_waterfall_and_5090_power.png)

### 5. Controlled Wave 1 → 3 Ablations (Including All 6 Discarded Negative Results)
![Controlled Wave 1 to 3 Ablations Positive and Negative](docs/figures_v3/fig5_v3_controlled_ablations.png)

### 6. Local vs Global Error Pareto, Self-Contact Share & Full-Catalog Quantiles
![Local vs Global Error Pareto, Self-Contact Share and Full-Catalog Quantiles](docs/figures_v3/fig6_v3_error_scatter_sc_and_quantiles.png)

---

## Core Architecture (`MimicDuo v3.0`)

- **`G1CUDA` Differentiable Physics Engine** (`csrc/`, `g1cuda/`): Zero-spill (`0 B` stack / `0` spills) warp-cooperative Primal-Newton forward + analytical SPD IFT adjoint VJP (`5 ms × 4` substeps = `20 ms`), Issue #1 fail-closed `adj_failed` masking, Issue #3 failed-row `NaN` write-back & recovery, and fused **`csrc/g1_pi_body.cu`** (`224D` local-pelvis 14-body FK + analytical reverse-mode VJP, `0.680 ms/it` total across `H=24`).
- **Native CUDA Capsule Self-Collision** (`csrc/g1_capsule_sc.{h,cu}`, `gsac/native_capsule_sc.py`): Analytic leg/body capsule clearance cost and joint-space gradient (`baked/g1_capsules_sm.bin`).
- **Deployable `1704D` Actor + 32-Atom HL-Gauss Critic** (`gsac/sapo_train.py`, `gsac/pi_body.py`, `gsac/networks.py`):
  - Pelvis-anchored (`--root-anchor-mode pelvis`) deployable Actor (`obs_hist=10`, `full6d`, `224D pi_body`, `pi_skip=3` leading goal skip, 8 future goals `0,1,2,3,8,16,28,44`, `GoalBottleneck64`, `2048→1024→512→256` Pyramid MLP, exact $Z_2$ sagittal symmetry, input-only split-whitened `NorMuon`, 2-phase Anytime LR & 2-phase Anytime EMA).
  - Privileged Double 32-Atom HL-Gauss State-Value Critic `V(s)` (`cobs=922`, `mb_err(239)`, `v_updates=3`).
  - Anytime Curriculum (`gsac/bones_curriculum.py`): Tier-1 #1 Risky Moments + Rare Postures sampling (`fallback_top_k=2048` zero-fall guard), early-horizon `H=12 → 24` switch at `it=2,000`, soft-ramped `reset_push` (`0.25 → 1.0` over `2,500` iters, `--reset-push-no-start`), `OracleBranch`, and `RealPhysicsEMAStream`.
- **KDA-v3 Blackwell Kernel Stack** (`gsac/fast_kernels.py`, `gsac/fast_nets.py`, `gsac/sym_fast_ops.py`):
  - **OPT-1**: Unified fused $Z_2$ eigenblock whitened NorMuon (`Sym-Swap` + `SymEigenBasis` input layers) + 3-stream CUDA-graph fork-join DAG (`max |ΔW| = 4.437e-5`, $Z_2$ leak `1.49e-8`).
  - **OPT-2**: Exact $2\times$ half-width `Sym-Hadamard` BF16 + Rowwise Sym-FP8 `v_mid` + Fused Even-Head kernels for 32-atom HL-Gauss Critic (`cos = 0.9999806`; `-25.6 W` & `sw_power_cap 83.3% → 18.8%` on solo RTX 5090).
  - **OPT-3**: Multi-stream CUDA-graphed direct-eigenblock `refresh_whitening()` (`6.478 ms → 1.55–2.97 ms`, zero host sync).

---

## Honest Limitations

1. **Single-Seed `flip_180_R` Live `scON`-Only Failures (`5090 v3 s0`: `8` Clips; `s1=0, s2=0`)**: All `8/8` live `mjwarp_scON` failures in `MimicDuo v3 (5090)` occur on `s0` inside one acrobatic family (`flip_180_R`, 4 clips + 4 `_M` mirror twins). All 8 pass cleanly (`0` fails) in `G1CUDA` and `MuJoCo-Warp scOFF`, while all 5 other Stage-3 `v3` seeds (`5090 s1, s2` and `6000D s0, s1, s2`) clear `12/12` `flip_180_R` clips with `0` fails (`Ret = 0.873–0.882`).
2. **Local MPJPE Trade-Off vs `Tier-1 v1` (`18.7 min`)**: At `15.6–15.8 min`, `MimicDuo v3` (`15.83–15.85 mm`) trades `+0.55 mm` local MPJPE vs longer `Tier-1 v1 S2R` (`15.28 mm` at `18.7 min`) in exchange for `~20%` shorter E2E wall-clock, `1.38×–1.42×` anytime 5-metric sweep over `XMimic-v6`, lower live SC% (`0.30–0.31%` vs `0.34%`), tighter global gMPJPE (`48.81 mm` vs `49.13 mm`), and stronger OOD `LAFAN1` transfer (`0.825–0.837` vs `0.810`).
3. **First-Seed (`s0`) Cold-Exam Triton Compile Tax (`+8.4 s` on 5090 / `+4.2 s` on 6000D)**: All reported wall-clock means conservatively include `s0`'s one-time Exam #1 Triton compile overhead (`128.7 s` vs `119.6–120.4 s` on `s1/s2` at `it=4,700`).
4. **Simulation-Only Evaluation Scope**: `Standard S2R` certifies 100% deployable proprioceptive-only policies under live rigid-body self-collision (`MuJoCo-Warp scON`), cross-engine Sim2Sim, OOD `LAFAN1`, and `Strong Push`; real Unitree G1 hardware transfer is left to physical deployment follow-up.

---

## Quick Start

### 1. Build CUDA Libraries & Run Full Verification Suite
```bash
make build
make test
```
`make build` compiles `libg1cuda_<arch>.so`, `libg1cuda_task_<arch>.so` (including `g1_pi_body.cu`), and `libg1_capsule_sc_<arch>.so` with `0 B` stack / `0` spills on hot kernels. `make test` runs all 7 verification suites (`38 passed, 1 skipped` on a clean checkout without licensed `hardtail_regression_bones.pt`; `39/39 passed` once built via `scripts/build_hardtail_subset.py`). Full `sm_89` log: [`tests/verification_log_sm89.txt`](tests/verification_log_sm89.txt).

### 2. Prepare Dataset & Optional Tier-1 Moments/Postures Table
Licensed BONES-SEED motion tensors are **not** redistributed here. Verify your local `bones_seed_paper_129514_compact.pt` against [`results/bones_seed_129514_fingerprint.json`](results/bones_seed_129514_fingerprint.json) (`129,514` clips, `47,334,592` frames, `catalog_sha256 = a507daa44611020d...`), and optionally build the Tier-1 #1 CSR table:
```bash
python3 scripts/build_tier1_tables_from_xmimic.py \
  --xmimic-store /path/to/xmimic_store \
  --bones-pt /path/to/bones_seed_paper_129514_compact.pt \
  --out data/bones_seed_129514_tier1_tables.pt
```

### 3. Train Frozen `MimicDuo v3.0` Champion (`Standard S2R`)
```bash
# Exact Stage-3 RTX 5090 Champion (ITERS=35000, ~15.8m E2E; sprint sweep @ it_004700 in ~2.0m)
BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
TIER1_TABLES=data/bones_seed_129514_tier1_tables.pt \
OUT_DIR=runs/mimicduo_v3_champ_s0 SEED=0 \
bash configs/run_mimicduo_v3_champ.sh

# Exact Stage-3 RTX 6000D Champion (ITERS=32500, ~15.6m E2E)
ITERS=32500 BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
TIER1_TABLES=data/bones_seed_129514_tier1_tables.pt \
OUT_DIR=runs/mimicduo_v3_champ_6000d_s0 SEED=0 \
bash configs/run_mimicduo_v3_champ.sh
```

### 4. Evaluate on Full `129,514`-Clip BONES-SEED, OOD `LAFAN1` & `Strong Push`
```bash
# Unified MuJoCo-Warp (scOFF + scON) + G1CUDA 129k + OOD evaluation
BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
CKPT=/path/to/mimicduo_v3_champ_rtx5090_s1_it035000.pt \
OUT_DIR=eval_out \
bash configs/eval_129k.sh

# 2,048-clip External Push-Perturbation Robustness (clean / light_push / strong_push)
python3 scripts/eval_push_robustness.py \
  --method gsac --ckpt /path/to/mimicduo_v3_champ_rtx5090_s1_it035000.pt \
  --dataset bones_seed --bones-pt /path/to/bones_seed_paper_129514_compact.pt \
  --num-clips 2048 --seed 0 --out eval_out/push_robustness.json
```

---

## Reports, Data & Release Assets

### `v3.0-g1-mimicduo-anytime` (Current Release)
- **Complete Research Report**: [`docs/boneseed_v3_report.md`](docs/boneseed_v3_report.md)
- **KDA-v3 Blackwell Kernel & Power-Wall Report**: [`docs/kda3_rtx5090_report.md`](docs/kda3_rtx5090_report.md)
- **Publication Figures (300 DPI)**: [`docs/figures_v3/`](docs/figures_v3/) (`fig1`–`fig6`)
- **Structured Data & Verification Manifests**: [`docs/v3_master_summary.json`](docs/v3_master_summary.json), [`docs/per_clip_failure_audit.json`](docs/per_clip_failure_audit.json), [`docs/kda_v3_summary.json`](docs/kda_v3_summary.json), [`docs/abab_59_rtx5090_sm120.json`](docs/abab_59_rtx5090_sm120.json), [`docs/abab_86_rtx6000d_sm120.json`](docs/abab_86_rtx6000d_sm120.json), [`docs/SHA256SUMS_v3.txt`](docs/SHA256SUMS_v3.txt)
- **Pretrained `v3.0` Champion Checkpoints**: Attached directly to the [`v3.0-g1-mimicduo-anytime`](https://github.com/Motphys/MimicDuo-research/releases/tag/v3.0-g1-mimicduo-anytime) GitHub Release (12 frozen Standard S2R checkpoints across solo RTX 5090 & RTX 6000D — all 3 seeds at `it=4,700` anytime sweep + final polish, checksummed in [`docs/SHA256SUMS_v3.txt`](docs/SHA256SUMS_v3.txt)).

### Historical `v2.0-g1-mimicduo-paper-final` Archive (Preserved Intact)
- Complete `v2.0` reports (`reports/mimicduo_v2_final_paper_report.md`, `reports/boneseed_paper_report.md`, `reports/kda2_rtx5090_report.md`), `v2.0` figures (`reports/figs/`), `v2.0` LaTeX tables (`tables/`), `v2.0` JSONs (`results/`), and `v2.0` launchers (`configs/train_mimicduo_pelvis_*.sh`) are preserved untouched so all `v2.0` links and reproduction commands remain 100% functional.
