# Errata & Verification Changelog: `v1.0-g1-mimicduo-final` (`0d4969d`) → `v1.1-g1-mimicduo-final`

This document itemizes every correction made in response to [Issue #3](https://github.com/Motphys/MimicDuo-research/issues/3) and the companion World-Model paradigm audit.

## 1. P0 Corrections (Claims, Timing Cutoffs, Cross-Checkpoint Backfills & Seed Drops)

1. **`Fast-10m` / `Fast-8m` Zero-Fail Claims, Sample Sizes & Observed E2E Cutoffs**
   - Separated **single-seed first hit**, **cross-seed repeatability**, **strict `≤ 600s` / `≤ 480s` delivery**, and **cross-engine parity** (`scOFF` vs `scON` vs `G1CUDA`).
   - Replaced estimated standalone `+0.23m` timestamps with **actual observed 6-way batch E2E delivery times** as solid curves on Fig 2 and primary table entries (`Fast-10m`: `wall_6m = 6.55m`, `wall_8m = 8.55m` [strictly `≤ 600s`], `wall_9.7m = 10.25m` [`> 600s`], `wall_10m = 10.56m` [`> 600s`]; `Fast-8m`: `wall_7m = 7.58m` [strictly `≤ 480s`], `wall_7.7m = 8.28m` [`> 480s`]); standalone warm-cache estimates are plotted separately as a dotted reference trace. Removed ambiguous `9.9s`/`10.2s` notation.
   - Separated Table 2 into **Part A (strictly `≤ 900s` observed E2E)** and **Part B (`> 600s`/`> 900s` nominal reference checkpoints)**.
   - Removed the unverified `1.5–2.4×` time-to-zero-fail speedup claim over `MimicNow` and labeled all `MimicNow` rows explicitly as **our 3-seed reproduction on 129,487 clips** (distinct from upstream arXiv:2612.39768's 129,514 clips / 10 seeds).
   - Added `MIMICDUO_PROCESS_START_EPOCH` launcher export, atomic checkpoint `os.replace`, `wallclock_events.jsonl` per-checkpoint completion timestamps, and optional `--max-e2e-mins` in `gsac/sapo_train.py`.
   - Ran targeted gap-fill evaluations on existing checkpoints (zero retraining) to eliminate `n < 3` holes: `Fast-10m wall_10m.pt` now has full `n=3` on `G1CUDA 129k` (`0 / 2 / 0`, Ret `0.9677`), `LAFAN1` (`n=3`), and `Hard-Tail 2,471` (`0 / 0 / 0`, `n=3`); `Bare-Sim wall_14.3m.pt` now has genuine `t14.3m` `Hard-Tail 2,471` (`0 / 1 / 1`, `n=3`).

2. **Elimination of Cross-Checkpoint Backfills, Silent Seed Drops & Manual Table Drift**
   - Rebuilt `scripts/generate_paper_assets_v2.py` as a **single-source-of-truth generator** that programmatically emits `README.md` headline table, `reports/boneseed_paper_report.md`, `tables/paper_tables.tex`, and `fig2`–`fig5` from ONE verified JSON record (`results/boneseed_paper_summary.json`).
   - Removed ALL cross-checkpoint backfills (`t14.3m → t15m`, `xmimic_v4_s2r_def_60m → ckpt_t15m_lafan1.json`, `Fast-10m 10.0m → 9.7m LAFAN1`).
   - Fixed filename matching so ALL multi-seed runs recover their complete seed sets with loud warnings on any partial seeds and `std = None` (omitted) when `n <= 1`:
     - `NablaPO 60m`: recovered `s0, s1, s2` (`n=3`: `19 / 26 / 21`, mean `22.0`, Ret `0.954061`, matching `nablapo_69clip_diff_audit.json`; `LAFAN1`: `n=3`, `0.6787`).
     - `SymSAPO 60m` & `SuperMimic 60m`: also caught and recovered `s0` / `s0, s1` (`bones129k_t60m_ema.json` vs `bones_seed_t60m_ema.json`) -> full `n=3`!
   - Corrected all hand-typed report vs JSON mismatches:
     - `XMimic v4 sim2real1 (tilt)` `Strict%`: `99.978%` → **`97.639%`** (`97.638633%`).
     - `MimicNow 15m` / `InstantTrack 15m` `scOFF` Return `std (ddof=0)`: `0.0029 / 0.0004` → **`0.0021 / 0.0031`**.
     - RTX 4090 ablations `G1CUDA` fails: `Pre-KDA` `3 → 0`, `Obs 1574D` `4 → 8`, `Combined Bare` `45 → 16`.
   - Explicitly annotated physical condition (`scOFF` vs `scON`) on every column header (`Strict%`, `MPJPE`, `RootOri`, `ActR`).

## 2. P1 Corrections (Pareto Scope, World-Model Taxonomy, Part A Engine & KDA Precision, Reproducibility & Engine Boundary)

3. **Pareto Dominance Scope, `--bare-sim` Interpretation & World-Model Taxonomy**
   - Audited same-checkpoint live `scON` pairwise dominance strictly per configuration without combining `S2R` and `Bare`: `Pelvis S2R` (`wall_14.3m.pt`, `n=3`) dominates/ties our `MimicNow 15m` repro on all 4 axes, and leads `XMimic best1` (`t15m`, `n=2`) on Return/Fails/SC/VRAM/Zero-WM with explicit `+1.12 mm` `scON` MPJPE exception (`16.93` vs `15.81 mm`); `Pelvis Bare` leads Return/MPJPE vs `best1` with worse `scON` fails (`88.7` vs `56.5`) and SC% (`13.37%` vs `11.95%`).
   - Removed the `"4.2×"` endpoint wall-clock ratio claim (reporting observed Return crossing interval `(31.2m, 61.2m]`), removed `"causal proof"` on `--bare-sim` (noting it jointly changes DR/noise/friction/action-rate/capsule-SC), and explicitly stated `"Sim2Real cfg"` is a training configuration, not hardware deployment.
   - **Corrected World-Model Taxonomy across ALL 11 benchmarked algorithms** (zero methods are PPO!):
     - **`Zero-WM`** (pure differentiable physics, solid bars on Fig 4a): `MimicDuo-Pelvis`, `MimicDuo Pre-KDA`, `SymSAPO`, `GSAC`, `NablaMimic v0.2`.
     - **`WM-Backprop`** (learned world-model imagination BPTT, hatched `///` on Fig 4a): `SuperMimic`, `BlinkMimic v2`, `InstantTrack`, `MimicNow`, `XMimic v4`, `PartyMimic`.
     - **`WM-Aux`** (differentiable physics + auxiliary WM, hatched `///` on Fig 4a): `NablaPO v0.1.1`.
   - Added a full Protocol Summary table (WM paradigm, yaw input, action delay, init state, self-collision training geometry).

4. **Part A Engine Benchmark & KDA Measurement Precision**
   - Synced Part A tables & report 100% dynamically from `bench/paper_results/engine_paper_rtx{5090,6000d}.json`:
     - RTX 6000D `G1CUDA 4×5ms`: `3.021 / 4.602` → **`3.236 / 4.731 ms`**; `NablaEngine 4×5ms`: `4.892 / 7.118` → **`4.658 / 6.877 ms`**.
     - RTX 5090 `cold_compile_s` (`W=16,384`): `0.63 / 9.61 / 14.3` → **`0.303 / 1.712 / 1.637 s`**.
     - Disclosed `model_variant = mjlab`, sampling dates, `n=16` adjoint worlds with **both median cosine and median relative L2 error** (`4×5ms`: `0.99926 / 6.37%`; `2×10ms`: `0.99911 / 12.29%`), and noted 1-step gradient agreement does not imply long-horizon trajectory equivalence.
   - Separated KDA **measured 10-it loop speedup (`1.75×`, `58.78 → 33.59 ms` on RTX 5090)** from **estimated 60s-amortized exam efficiency (`1.83×`, `63.67 → 34.77 ms`)**, disclosed early-fall exam workload (`128,713` baseline / `126,062` final), reported verbatim KDA profiler `initial_capture_s` (`1.518 → 1.766 s` on 5090; `1.253 → 0.830 s` on 4090) separately from full-run cold compile overhead, loaded 15m iter counts dynamically from `wallclock_timing_audit.json`, and renamed `real_e2e_wall_speedup` → `pure_train_13560_iter_speedup` (`1.496×`, disclosing `~650.6s` process-to-ckpt single-seed 4090 delivery).

5. **Clean-Checkout Reproducibility & Failed-Row Engine Boundary**
   - Updated `README.md` Quick Start to use `wall_14.3m.pt`, forwarded `BONES_PT` to `--motion-pt "$BONES_PT"` in `configs/eval_129k.sh`, added `MOTION_DATA_DIR`/`BONES_PT`/`LAFAN1_DIR` support in `scripts/eval_bones_unified.py`, added `configs/train_mimicduo_pelvis_fast8m.sh`, `requirements-lock.txt`, `results/bones_seed_fingerprint.json`, `results/per_seed_eval_manifest.json`, `results/hardtail_regression_manifest.json`, and `scripts/build_hardtail_subset.py`.
   - Split `scripts/generate_paper_assets_v2.py` into `--from-summary` (default, non-destructive output to `release_repro_out/`) and `--aggregate` (loud missing-input error on clean checkouts); made `scripts/build_wallclock_audit.py` and `scripts/analyze_partA_engine.py` non-destructive by default.
   - Fixed failed-row output & recovery semantics in `csrc/g1_forward.cu` and `g1cuda/sim.py`: latched failed rows (`clear_ws=False`) now deterministically write `NAN` to `q_out`/`v_out` (and `0` to `ws_v_out`/`iter_out`) with zero uninitialized/sentinel leakage, while `clear_ws=True` clears `failed_buf[world] = 0` matching `clear_failed()` / `clear_warm_start()`. Rebuilt with `0 B` stack / `0` spills and added `test_6_failed_row_output_and_recovery_semantics` (`tests/verification_log_sm89.txt`: `24 passed, 1 skipped` on clean checkout; `6/6` including `test_5` & `test_6` with hardtail `.pt`).
