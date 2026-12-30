> **MimicDuo v3.1 S2R (R4 Release) Fork**: For our Unitree G1 Sim2Real optimizations (`g1_s2r_stiff88`, 4-term dual-scale sharp tracking, motor-side discrete latency DR, 2-stage R4 recipe, and standalone ONNX export), see **[`README_S2R.md`](README_S2R.md)** and **[`docs/S2R_OPTIMIZATION_NOTES.md`](docs/S2R_OPTIMIZATION_NOTES.md)**.

# MimicDuo v3.1 / v3.1.1 — Anytime & Dedicated-Anneal Zero-WM Whole-Body Motion Tracking on `G1CUDA`

Official research codebase for **MimicDuo v3.1** (frozen training weights produced at commit [`6290208`](https://github.com/Motphys/MimicDuo-research/commit/62902081f6a605062220045f29977255c88ce69c) / tag [`v3.1-g1-mimicduo-sub1x`](https://github.com/Motphys/MimicDuo-research/releases/tag/v3.1-g1-mimicduo-sub1x); **Issue #4** single-source audit errata, newly published `it=3,950`/`15,000` weights, and code/test fixes tagged **`v3.1.1-g1-mimicduo-errata`**) — differentiable first-order Max-Entropy whole-body motion tracking for Unitree G1 powered by the specialized **`G1CUDA`** Primal-Newton differentiable physics engine, Native CUDA Capsule Self-Collision, **`pi_body` / `pi_skip=3`** local-pelvis policy architecture, **32-atom HL-Gauss** distributional critic, **Wave-4 UltraSharp-2ex** Anytime (`0 → 16 min`) & Dedicated-Anneal (`60 s–90 s`) schedules, and the **KDA-v4** Blackwell `sm_120` systems stack.

All `MimicDuo v3.1` checkpoints are **100% deployable Standard Sim2Real (`Standard S2R`, Zero-WM)** policies (`deployable_verified = True`, proprioceptive-only observations, full domain randomization, action-rate smoothing, and capsule self-contact penalties), evaluated on the **exact official `129,514`-clip BONES-SEED catalog (`47,334,592` frames, `catalog_sha256 = a507daa4...`)** under unified **MuJoCo-Warp live `scON` (primary)**, `scOFF`, native `G1CUDA`, zero-shot OOD `LAFAN1` (`40` clips), and `2,048`-clip `Strong Push` (`scOFF`).

---

## Measurement Protocol & Unified Clock Alignment (Issue #4 Errata)

- **Unified Checkpoint-Delivery Clock (`1.000× = 85.718 s`)**: All primary wall-clock ratios compare **checkpoint delivery time (`launch → ckpt fsync`)** on solo RTX 5090 (`59:g0`) against `XMimic-v6 bones1 it=1,150` checkpoint delivery **`85.718 ± 0.357 s`** (`[85.866, 85.310, 85.977 s]`, sample SD `ddof=1`). Process-exit wall time (`exit_e2e_s`: `XMimic-v6 = 86.724 s`, `DA_86s = 87.367 s`, `v3.0@35k = 951.893 s`, `v3.1@36.5k = 959.873 s`) is reported in a separate column and never mixed into checkpoint-delivery ratios.
- **Save Cadence, Warm Caches & Hardware Separation**: Solo RTX 5090 timings use pre-warmed Triton/Inductor caches; checkpoint save counts differ by protocol (`XMimic-v6`: `23` saves; Anytime `v3.1`: `2` saves by `it=4,000` / `9` total; `early90s` prefix runs: `7` saves by `it=4,000`, `85.995 s`; Dedicated-Anneal: `1` final save). Training ran on RTX 5090 (`59`); offline evaluations ran on separate RTX 6000D (`86`, `num_envs=16,384`) and RTX 4090 (`45`/`48`/`local`, `num_envs=10,240`; Push `num_envs=512`, `subset=2,048`, `scOFF`). See [`docs/DATA_INDEX_v31.md`](docs/DATA_INDEX_v31.md).
- **Regular vs Strict Success & Non-Monotonic Failure Dynamics**: We report BOTH regular failures (termination-based) and strict non-pass counts (`ori_bad_steps > 10` at `57°` geodesic `SO(3)` threshold). Training-time online-policy partial exams (`66/66` zero-fall exams in `clock.jsonl`) are strictly separated from offline EMA full-catalog evaluations; failure counts fluctuate non-monotonically across checkpoints (`3950→4000`, `15000→25000`, `35000→36500`).

---

## Headline Verified `MimicDuo v3.1` Milestones (Solo RTX 5090 `n=3`, Unified Clock)

1. **Sub-`1.000×` Checkpoints (`< 85.718 s` Ckpt) & First Formal `5/5` Sweep (`103.82 s`)**:
   - **`DA_80s` (`it=3,750`, `80.88 ± 0.05 s = 0.944×` ckpt / `82.06 s` exit)**: Best strictly sub-`1.000×` Dedicated-Anneal tier — `4/5` `mjwarp_scON` (`Ret = 0.96646`, `0.67` reg fails `[1, 1, 0]`, strict NP `[2, 5, 2]`, `MPJPE = 17.87 mm` vs `17.82 mm`, `gMPJPE = 67.10 mm`, `SC = 0.325%`), **`LAFAN1 OOD = 0.8095` (`2.67` vs `10.67` fails)**, `Strong Push = 1.67/2048` fails (`scOFF`).
   - **`Anytime it=3,950` (`83.82 ± 0.13 s = 0.978×` ckpt)**: **`0 / 388,542` regular `scON` fails (`[0, 0, 0]`)**, strict NP `[3, 8, 5]`, `Ret = 0.96619`, `gMPJPE = 67.93 mm`, `SC = 0.320%` (`4/5` `scON`; `MPJPE = 18.06 mm`).
   - **`Anytime it=4,000` (`85.40 ± 0.34 s = 0.996×` ckpt)**: `4/5` on `mjwarp_scON` (`Ret = 0.96631`, `0.67` reg fails `[1, 0, 1]`, strict NP `[1, 5, 4]`, `MPJPE = 17.99 mm`) & `mjwarp_scOFF` (`0` reg fails `[0, 0, 0]`, strict NP `[2, 1, 3]`), **`5/5` on `G1CUDA 129k`** (`Ret = 0.96687`, `0.33` reg fails `[1, 0, 0]`, `MPJPE = 18.03` vs `18.07 mm`), `LAFAN1 OOD = 0.7985`, `Strong Push = 1.00/2048` fails. *(Note: `0.314 s` margin vs `XMimic-v6` with `2` vs `23` saves; see save-cadence disclosure.)*
   - **`DA_86s` (`it=4,000`, `86.20 ± 0.05 s = 1.006×` ckpt / `87.37 s = 1.007×` exit — NOT faster than `XMimic-v6`)**: Achieves **`5/5` sweeps on `mjwarp_scOFF` (`0` reg fails `[0, 0, 0]`) and `G1CUDA 129k` (`0.67` reg fails)** at `1.006×`, and `4/5` on `mjwarp_scON` (`Ret = 0.96706`, `MPJPE = 17.60 mm`, `gMPJPE = 65.59 mm`, `SC = 0.332%`, `2.33` reg fails `[2, 2, 3]` vs `XMimic-v6`'s `1.67` `[0, 4, 1]`), with seed `s2` exhibiting a `26/26` `flip_360*` `SO(3)` strict non-pass homotopy shortcut (Section 5.4 of [`docs/boneseed_v31_report.md`](docs/boneseed_v31_report.md)).
   - **`Anytime it=4,700` (`103.82 ± 0.35 s = 1.211×` ckpt)**: **First observed formal 3-seed `mjwarp_scON` `5/5` sweep** (`Ret = 0.96752`, `0.67` reg fails `[0, 0, 2]`, strict NP `[1, 7, 3]`, `MPJPE = 17.55 mm`, `gMPJPE = 64.82 mm`, `SC = 0.318%`) — **`-19.09 s` (`-15.53%`) faster** than `v3.0 @ it=4,700` (`122.91 s`, `1.434×`) at the identical quality gate!
2. **Mid-Run Strict Perfection (`it=15,000`) & Full-Catalog Polish (`it=35,000`)**:
   - **`Anytime it=15,000` (`382.23 ± 0.94 s = 4.459×` ckpt)**: **`100.000%` regular AND strict success (`[0, 0, 0]` / `[0, 0, 0]`)** on `mjwarp_scON` (`Ret = 0.97124`, `MPJPE = 16.38 mm`, `gMPJPE = 54.20 mm`, `SC = 0.298%`; `scON`-only evaluated at this checkpoint).
   - **`Anytime it=35,000` (`919.42 ± 1.65 s = 15m 19s`, strictly `> 900 s`; `10.726×` ckpt, `-31.58 s` vs `v3.0` ckpt `951.00 s`)**: **`0` regular failures across all `1,165,626` shared-clip rollouts (`scON`, `scOFF`, `G1CUDA`)** at this checkpoint (`Ret = 0.97277`, `MPJPE = 16.03 mm`, `gMPJPE = 49.50 mm`, `SC = 0.293%`, `100.00000%` paired Sim2Sim pass agreement, `r = 0.98329`, `OOD LAFAN1 = 0.8275`, `Strong Push = 0.33/2048` fails), with strict non-pass totals `[0, 3, 0]` (`scON`), `[0, 1, 0]` (`scOFF`), and `[1, 1, 0]` (`G1CUDA`).
3. **KDA-v4 Blackwell `sm_120` Systems Stack (`14`-Leg Solo RTX 5090 ABBA, `0.0%` Thermal Throttling)**:
   - **Direct ABBA Equal-Workload Gains**: Cut #1 zero-copy `bones_mmap_v1` + async pinned-DMA H2D + bit-exact curriculum cache cuts launch→`it=1` **`9.200 → 4.749 s` (`1.937×`, `-4.451 s`)**; Cut #2a `_ExamSymFastActor` exact Sym-BF16 cuts 100%-catalog Exam #1 **`7.863 → 6.954 s` (`1.131×` throughput)**.
   - **Workload-Reduced Gains**: Cut #2b stratified `25%` Exam #1 (`7.863 → 2.221 s`, `3.540×` incl. 75% slice reduction; real-name mirror-group sharding + `swept_this_round` fixed in `v3.1.1`) and Cut #3 `--early-v-updates 2` in `H=12` (`15.000 → 14.500 ms/it`, `-15.2 W`).
   - **Negative-ROI Rejections**: `--exam-fp8` (`1 → 8` false falls) and `--actor-rollout-fp8` (`+0.389 ms/it` slower at `B=1024`) rejected and OFF by default.

---

## Visual Summary (All 5 Single-Source 300-DPI `v3.1` Figures)

### 1. Solo RTX 5090 Anytime Wall-Clock Benchmark (`0 → 16 min`, `n=3`, Unified Ckpt Clock)
![Solo RTX 5090 Anytime Wall-Clock Curves](docs/figures_v31/fig1_v31_anytime_wallclock_5090.png)

| Method / Milestone (Solo RTX 5090 `n=3`, Live `mjwarp_scON`) | Saves | Ckpt Wall (s) | Ratio (Ckpt) | Exit Wall (s) | `scON` Ret ↑ | Reg Fails (`s0,s1,s2`) | Strict NP (`s0,s1,s2`) | MPJPE ↓ | gMPJPE ↓ | SC% ↓ | LAFAN1 OOD ↑ | Strong Push (`scOFF`) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *XMimic-v6 `bones1` (`it=1,150`)* | 23 | `85.718` | `1.000×` | `86.724` | `0.96564` | `1.67` `[0,4,1]` | `[2,7,6]` | `17.82` | `71.27` | `0.349%` | `0.7343` | `2.67/2048` |
| **MimicDuo v3.1 `DA_80s` (`it=3,750`)** | 1 | **`80.875`** | **`0.944×`** | `82.055` | **`0.96646`** | **`0.67`** `[1,1,0]` | `[2,5,2]` | `17.87` | **`67.10`** | **`0.325%`** | **`0.8095`** | `1.67/2048` |
| **MimicDuo v3.1 Anytime (`it=3,950`)** | 1 | **`83.820`** | **`0.978×`** | `—` | **`0.96619`** | **`0.00`** `[0,0,0]` | `[3,8,5]` | `18.06` | **`67.93`** | **`0.320%`** | `—` | `—` |
| **MimicDuo v3.1 Anytime (`it=4,000`)** | 2 | **`85.404`** | **`0.996×`** | `—` | **`0.96631`** | **`0.67`** `[1,0,1]` | `[1,5,4]` | `17.99` | **`67.63`** | **`0.325%`** | **`0.7985`** | `1.00/2048` |
| **MimicDuo v3.1 `DA_86s` (`it=4,000`)** | 1 | `86.204` | `1.006×` | `87.367` | **`0.96706`** | `2.33` `[2,2,3]` | `[5,4,28]` | **`17.60`** | **`65.59`** | **`0.332%`** | **`0.8039`** | `1.00/2048` |
| **MimicDuo v3.1 Anytime (`it=4,700`, 5/5 ★)** | 4 | **`103.817`** | **`1.211×`** | `—` | **`0.96752`** | **`0.67`** `[0,0,2]` | `[1,7,3]` | **`17.55`** | **`64.82`** | **`0.318%`** | `—` | `—` |
| **MimicDuo v3.1 Anytime (`it=15,000`)** | 6 | `382.232` | `4.459×` | `—` | **`0.97124`** | **`0.00`** `[0,0,0]` | **`[0,0,0]`** | **`16.38`** | **`54.20`** | **`0.298%`** | `—` | `—` |
| **MimicDuo v3.1 Anytime (`it=35,000`)** | 8 | `919.422` | `10.726×` | `—` | **`0.97277`** | **`0.00`** `[0,0,0]` | `[0,3,0]` | **`16.03`** | **`49.50`** | **`0.293%`** | **`0.8275`** | `0.33/2048` |
| **MimicDuo v3.1 Anytime (`it=36,500`)** | 9 | `958.626` | `11.183×` | `959.873` | **`0.97280`** | `0.67` `[2,0,0]` | `[2,2,0]` | **`16.02`** | **`49.45`** | **`0.292%`** | **`0.8322`** | `0.33/2048` |
| *MimicDuo v3.0 5/5 (`it=4,700`)* | 4 | `122.907` | `1.434×` | `—` | `0.96739` | `1.33` | `—` | `17.55` | `65.81` | `0.326%` | `—` | `—` |
| *MimicDuo v3.0 Final (`it=35,000`)* | 10 | `951.002` | `11.095×` | `951.893` | `0.97316` | `2.67` | `—` | `15.85` | `48.81` | `0.307%` | `0.8369` | `0.33/2048` |

*All numbers sourced programmatically from [`docs/v31_master_summary.json`](docs/v31_master_summary.json), [`docs/v31_strict_and_family_audit.json`](docs/v31_strict_and_family_audit.json), [`docs/boneseed_v31_report.md`](docs/boneseed_v31_report.md), and [`docs/kda4_rtx5090_report.md`](docs/kda4_rtx5090_report.md).*

### 2. Dedicated-Anneal `60 s–90 s` Sprint Envelope (`DA_60s .. DA_90s`, `n=3`)
![Dedicated-Anneal 60s-90s Sprint Pareto Envelope](docs/figures_v31/fig5_v31_dedicated_anneal_60_90s.png)

### 3. KDA-v4 Same-5/5-Gate Decomposition Estimate (`122.91 s → 103.82 s`) & 14-Leg ABBA
![KDA-v4 Engineering Waterfall and Solo RTX 5090 ABBA](docs/figures_v31/fig2_v31_engineering_and_kda4_waterfall.png)

### 4. Wave-4A/B/C/D Recipe Screening Comparisons (`32` Short + `7` Full `35k` Joint Runs)
![Wave-4 Recipe Screening Comparisons](docs/figures_v31/fig3_v31_wave4_causal_ablations.png)

### 5. Official Hard-Tail (`2,446`), Paired Sim2Sim (`129,514`), Error Pareto & Fine Quantiles
![Hard-Tail CDF, Paired Sim2Sim, Error Pareto and Catalog Quantiles](docs/figures_v31/fig4_v31_hardtail_sim2sim_quantiles.png)

---

## Core Architecture & `v3.1.1` Fixes

- **`G1CUDA` Differentiable Physics Engine** (`csrc/`, `g1cuda/`): Zero-spill (`0 B` stack / `0` spills) warp-cooperative Primal-Newton forward + analytical SPD IFT adjoint VJP (`5 ms × 4` substeps = `20 ms`), Issue #1 fail-closed `adj_failed` masking, Issue #3 failed-row `NaN` write-back & recovery, and fused `csrc/g1_pi_body.cu` (`224D` local-pelvis 14-body FK + analytical VJP).
- **Native CUDA Capsule Self-Collision** (`csrc/g1_capsule_sc.{h,cu}`, `gsac/native_capsule_sc.py`): Analytic leg/body capsule clearance cost and joint-space gradient (`baked/g1_capsules_sm.bin`).
- **Deployable `1704D` Actor + 32-Atom HL-Gauss Critic** (`gsac/sapo_train.py`, `gsac/pi_body.py`, `gsac/networks.py`): GPU-native direct init, Pelvis-anchored (`--root-anchor-mode pelvis`) deployable Actor (`obs_hist=10`, `full6d`, `224D pi_body`, `pi_skip=3`, 8 future goals `0,1,2,3,8,16,28,44`, `GoalBottleneck64`, `2048→1024→512→256` Pyramid MLP, exact $Z_2$ symmetry, input-only split-whitened `NorMuon`), 32-atom HL-Gauss Critic (`--early-v-updates 2` in `H=12` → `vU=3` in `H=24`), and decoupled `--temp-lr-decay-iters`.
- **KDA-v3 + KDA-v4 Systems Stack + `v3.1.1` Correctness Fixes**:
  - **Mirror-Group Sharding & `swept_this_round` Masking (`gsac/bones_curriculum.py`)**: Replaces `v3.1`'s `(clip_id // 2) % 4` sharding (which split `54.38%` of real mirror pairs) with canonical-name mirror-group sharding, blocks unswept clips and unselected top-k falls from prematurely exiting the review pool, and adds opt-in `SO(3)` `>57°` orientation exceedance tracking (`--exam-track-ori-bad`).
  - **Strict Tier-1 & Cache Order Validation (`gsac/sapo_train.py`, `scripts/prepare_v31_fast_cache.py`, `configs/run_mimicduo_v31_*.sh`)**: Enforces explicit `--tier1-tables` precedence, canonical `names_sha256` order verification (rejecting same-count reordered tables/caches), and launcher fail-fast if `TIER1_TABLES` is omitted (unless `ALLOW_NO_TIER1=1` explicit ablation).
  - **Stateless Deterministic Push Pairing (`scripts/eval_push_robustness.py`)**: Per-`(seed, clip_id, push_idx, profile)` deterministic push table invariant to `num_envs`, clip order, and early termination (archived `v3.1` push scores remain reported as independent slot-stream observations).
  - **Verified Multi-Chunk Async Pinned-DMA Coverage (`nablamimic_pt/bones_motion.py`, `tests/test_v31_sprint.py`)**: Explicit multi-chunk async thread + double-buffer reuse + uneven tail parity tests.

---

## Honest Limitations

1. **No Formal 3-Seed `mjwarp_scON` `5/5` Sweep Below `1.000×` (`85.718 s` Ckpt)**: Under the unified checkpoint-delivery clock (`85.718 s`), `DA_80s` (`0.944×`), `Anytime 3950` (`0.978×`), and `Anytime 4000` (`0.996×`) achieve `4/5` on `mjwarp_scON` (`Anytime 4000` sweeps `5/5` on `G1CUDA`), while `DA_86s` (`1.006×` ckpt / `1.007×` exit) sweeps `5/5` on `scOFF` & `G1CUDA` at `1.006×`. The first observed formal 3-seed `mjwarp_scON` `5/5` sweep is `Anytime it=4,700` at `103.82 s` (`1.211×`, `-19.09 s` vs `v3.0`).
2. **`DA_86s s2` `flip_360*` `SO(3)` Homotopy Shortcut (`26/26` Strict Non-Pass)**: Existing-weight trajectory diagnosis ([`docs/flip_360_diagnostic.json`](docs/flip_360_diagnostic.json)) shows `DA_86s s2` stalls near `-149.5°` pitch and unwinds backward (`4.4°`/`7.5°` net pitch vs `358.8°` ref, `176.1°` mean peak `SO(3)` error), bypassing regular termination (`26/26` `scOFF`, `25/26` `scON`) while failing strict orientation tracking on `26/26` clips.
3. **Non-Monotonic Failures, `> 900 s` Polish & Joint Screening Confounders**: Failure counts fluctuate non-monotonically across checkpoints; `it=35,000` delivers at `919.42 s` (`15m 19s > 900 s`) with `[0,3,0]`/`[0,1,0]`/`[1,1,0]` strict non-pass clips; Wave-4 & `DA-Screen 3/4/5` are multi-knob `s0` recipe screens (only `DA86_F` online vs slow EMA `0.004` is an unconfounded same-checkpoint control); `scON_only_fail_with_contact_detected` is observational; physical Unitree G1 deployment remains future validation.

---

## Quick Start

### 1. Build CUDA Libraries & Run Full Verification Suite
```bash
make build
make test
```
`make build` compiles `libg1cuda_<arch>.so`, `libg1cuda_task_<arch>.so` (including `g1_pi_body.cu`), and `libg1_capsule_sc_<arch>.so` with `0 B` stack / `0` spills on hot kernels. `make test` runs all 8 verification suites including all Issue #4 regressions (`tests/test_v31_sprint.py`; see [`tests/verification_log_v311_sm89.txt`](tests/verification_log_v311_sm89.txt)).

### 2. Prepare Validated Tier-1 Table & Optional Fast Mmap Cache
Licensed BONES-SEED motion tensors are **not** redistributed here. Verify your local `bones_seed_paper_129514_compact.pt` against [`results/bones_seed_129514_fingerprint.json`](results/bones_seed_129514_fingerprint.json) (`catalog_sha256 = a507daa44611020d...`), build `bones_seed_129514_tier1_tables.pt` (from an XMimic v6 store), and optionally prepare the fast zero-copy `/dev/shm` cache + warm Triton kernels:
```bash
# Build validated Tier-1 moments+postures table (order-verified via canonical names_sha256)
PYTHONPATH=. python3 scripts/build_tier1_tables_from_xmimic.py \
  --xmimic-store /path/to/xmimic_store \
  --bones-pt /path/to/bones_seed_paper_129514_compact.pt \
  --out data/bones_seed_129514_tier1_tables.pt

# Optional: build zero-copy mmap + bit-exact curriculum cache (-4.45s startup) & pre-warm Triton
PYTHONPATH=. python3 -m scripts.prepare_v31_fast_cache \
  --bones-pt /path/to/bones_seed_paper_129514_compact.pt \
  --tier1-tables data/bones_seed_129514_tier1_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_v31_cache \
  --seeds 0,1,2

PYTHONPATH=. python3 scripts/warmup_v31_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_v31_cache \
  --triton-cache /tmp/mimicduo_triton_v31
```

### 3. Train Frozen `MimicDuo v3.1` Anytime Champion or Dedicated-Anneal Sprint (Equivalent Entry Points)
Both `MMAP_DIR` and `BONES_PT` entry points enforce **100% identical recipe parity** and require a validated `TIER1_TABLES` file (missing tables fail fast with exit code `2`; pass `ALLOW_NO_TIER1=1` only for an explicit no-Tier-1 ablation):
```bash
# Entry Point A (Recommended fast zero-copy mmap cache; auto-validates $MMAP_DIR/tier1_tables.pt):
MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/mimicduo_v31_champ_s0 SEED=0 \
bash configs/run_mimicduo_v31_champ.sh

# Entry Point B (Equivalent direct compact .pt — MUST pass TIER1_TABLES for parity):
BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
TIER1_TABLES=data/bones_seed_129514_tier1_tables.pt \
OUT_DIR=runs/mimicduo_v31_champ_s0 SEED=0 \
bash configs/run_mimicduo_v31_champ.sh

# Dedicated-Anneal Sprint (BUDGET=60|70|80|86|90; supports both MMAP_DIR and BONES_PT + TIER1_TABLES):
BUDGET=80 MMAP_DIR=/dev/shm/mimicduo_bones_v31_cache OUT_DIR=runs/DA_80s_s0 SEED=0 \
bash configs/run_mimicduo_v31_da_sprint.sh
```

### 4. Evaluate on Full `129,514`-Clip BONES-SEED, OOD `LAFAN1` & `Strong Push`
```bash
# Unified MuJoCo-Warp (scOFF + scON, num_envs=16384) + G1CUDA 129k + OOD (+ optional RUN_PUSH=1, SAVE_PER_CLIP=1)
BONES_PT=/path/to/bones_seed_paper_129514_compact.pt \
CKPT=/path/to/mimicduo_v31_anytime_rtx5090_s1_it035000.pt \
OUT_DIR=eval_out SAVE_PER_CLIP=1 \
bash configs/eval_129k.sh

# 2,048-clip External Push Robustness (MuJoCo-Warp scOFF fixed; num_envs=512 parallel envs over subset=2048 clips;
# v3.1.1 uses stateless per-(seed, clip_id, push_idx, profile) deterministic paired perturbations)
PYTHONPATH=. python3 scripts/eval_push_robustness.py \
  --method symsapo \
  --ckpt /path/to/mimicduo_v31_anytime_rtx5090_s1_it035000.pt \
  --dataset bones_seed \
  --motion-pt /path/to/bones_seed_paper_129514_compact.pt \
  --subset 2048 --num-envs 512 --seed 0 \
  --out eval_out/push_robustness_scOFF.json
```

---

## Reports, Data, Audit Scripts & Release Archives

### `v3.1-g1-mimicduo-sub1x` / `v3.1.1-g1-mimicduo-errata` (Current Release)
- **Complete Technical Report**: [`docs/boneseed_v31_report.md`](docs/boneseed_v31_report.md)
- **KDA-v4 Blackwell Systems & Timing Report**: [`docs/kda4_rtx5090_report.md`](docs/kda4_rtx5090_report.md)
- **Reproducible Data & Verification Index**: [`docs/DATA_INDEX_v31.md`](docs/DATA_INDEX_v31.md)
- **Publication Figures (300 DPI)**: [`docs/figures_v31/`](docs/figures_v31/) (`fig1`–`fig5`)
- **Single-Source Data & Strict/Physics Audits**: [`docs/v31_master_summary.json`](docs/v31_master_summary.json), [`docs/v31_strict_and_family_audit.json`](docs/v31_strict_and_family_audit.json), [`docs/flip_360_diagnostic.json`](docs/flip_360_diagnostic.json), [`docs/v31_per_clip_failure_audit.json`](docs/v31_per_clip_failure_audit.json), [`docs/wave4_ablation_summary.json`](docs/wave4_ablation_summary.json), [`docs/kda4_abab_59_rtx5090_sm120.json`](docs/kda4_abab_59_rtx5090_sm120.json), [`docs/SHA256SUMS_v31.txt`](docs/SHA256SUMS_v31.txt)
- **Single-Source Audit & Figure Scripts**: [`scripts/v31_audit/`](scripts/v31_audit/) (`build_v31_master_and_figures.py`, `audit_v31_per_clip.py`, `compile_wave4_summary.py`, `generate_v31_sha256.py`)
- **Pretrained `v3.1` Champion Checkpoints (`18` `.pt` Files)**: Attached directly to the [`v3.1-g1-mimicduo-sub1x`](https://github.com/Motphys/MimicDuo-research/releases/tag/v3.1-g1-mimicduo-sub1x) GitHub Release (solo RTX 5090 `n=3`: Anytime `it=3,950`, `it=4,000`, `it=15,000`, `it=35,000`, plus Dedicated-Anneal `DA_80s` & `DA_86s`, 100% SHA-256 verified against `clock.jsonl`).

### Historical `v3.0-g1-mimicduo-anytime` & `v2.0-g1-mimicduo-paper-final` Archives (Preserved Intact)
- **`v3.0` Dual-Blackwell Release**: [`docs/boneseed_v3_report.md`](docs/boneseed_v3_report.md), [`docs/kda3_rtx5090_report.md`](docs/kda3_rtx5090_report.md), [`docs/figures_v3/`](docs/figures_v3/) (`fig1`–`fig6`), [`docs/v3_master_summary.json`](docs/v3_master_summary.json), [`docs/SHA256SUMS_v3.txt`](docs/SHA256SUMS_v3.txt), [`configs/run_mimicduo_v3_champ.sh`](configs/run_mimicduo_v3_champ.sh).
- **`v2.0` Paper-Final Release**: [`reports/mimicduo_v2_final_paper_report.md`](reports/mimicduo_v2_final_paper_report.md), [`reports/boneseed_paper_report.md`](reports/boneseed_paper_report.md), [`reports/kda2_rtx5090_report.md`](reports/kda2_rtx5090_report.md), [`reports/figs/`](reports/figs/), [`tables/`](tables/), [`results/`](results/), and [`configs/train_mimicduo_pelvis_15m.sh`](configs/train_mimicduo_pelvis_15m.sh).
