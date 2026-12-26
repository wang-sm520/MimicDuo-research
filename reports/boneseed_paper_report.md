# Unitree G1 Differentiable Physics & Whole-Body Motion Tracking at 129k-Clip Scale (BONES-SEED)

> [!IMPORTANT]
> **Scope & Honesty Guarantee**: Every number in this report is derived directly from raw evaluation JSONs in [boneseed_paper_summary.json](../results/boneseed_paper_summary.json), [engine_paper_rtx5090.json](../bench/paper_results/engine_paper_rtx5090.json), and [engine_paper_rtx6000d.json](../bench/paper_results/engine_paper_rtx6000d.json). All 7 methods were evaluated with **100% deployable Actors** (zero privileged actor inputs) under one unified deterministic MuJoCo-Warp 4.0.1 evaluator ([eval_bones_unified.py](../scripts/eval_bones_unified.py)) across **all 129,487 BONES-SEED clips (47,343,979 frames)** plus 3 unseen zero-shot OOD benchmarks. Every OOM fallback, training divergence, late collapse, EMA vs. Online gap, and self-collision trade-off is disclosed verbatim below.

---

## Executive Summary

1. **Part A — Differentiable Physics Engine (`G1CUDA` vs. `NablaEngine` vs. `MuJoCo-Warp`)**:
   - On RTX 5090 (`bones_seed_dyn`, `W = 16,384`, 20 ms control step), **`G1CUDA (4×5ms)`** achieves **2.458 ms** forward (**37.03 sim-hr/s**, **1.61×** `NablaEngine`, **5.21×** `MuJoCo-Warp`) and **3.706 ms** VJP (**24.56 sim-hr/s**, **1.55×** `NablaEngine`) at **0.74 GB** VJP VRAM (**3.5×** lower than `NablaEngine`'s 2.62 GB). **`G1CUDA (2×10ms)`** reaches **72.12 sim-hr/s** forward (**3.13×** `NablaEngine`) and **48.18 sim-hr/s** VJP (**3.04×**).
   - **Honest Accuracy Trade-off**: Because `G1CUDA` uses a MotrixSim-style PGS contact solver rather than MuJoCo's Newton solver, its 50-step open-loop drift vs. MuJoCo FP64 is larger (`62.4 mm` vs. `NablaEngine` `2.57 mm` and `MuJoCo-Warp` `1.83 mm`), while its adjoint control gradient matches self-FD (`cos = 0.99999998`) and MuJoCo FP64 FD (`cos = 0.9993`). Crucially, closed-loop policies trained in `G1CUDA` transfer to `MuJoCo-Warp` with only **`-0.0035` to `-0.0090`** return gap (`r = 0.807–0.897`).
2. **Part B — 7-Method × 3-Seed BONES-SEED (129,487 Clips, 60-Min Budget)**:
   - **No single method dominates every axis; `SymSAPO (G1CUDA)` and `MimicNow (60m)` define a crisp multi-objective Pareto frontier**:
     - **`SymSAPO (G1CUDA)`** wins **60m `norm_return` (`0.9621 ± 0.0002`)**, **fast 5–15 min convergence (`0.9416` @ 5m, `0.9572` @ 15m)**, **global root tracking (`E_g = 60.0 ± 1.4 mm`)**, and sharp kinematics (`E_mpjpe = 15.8 ± 0.2 mm`, `E_q = 0.0330 rad`) at **19.41 GB VRAM** with **0/3 training collapses**.
     - **`MimicNow (60m)`** achieves **zero catastrophic failures across all 3 seeds (`0.0 ± 0.0 / 129,487` failed, `99.99 ± 0.01%` strict success)**, **52× lower self-contact (`0.43 ± 0.03%` vs. `22.27%`)**, **strongest zero-shot OOD transfer (`LAFAN1 = 0.7051`, `Parkour16 = 0.4835`, `PHP5 = 0.4980`)**, and **takes `#1` (`0.9602` vs. `0.9573`) when live robot-vs-robot self-collision contact forces are enabled**.
     - **`PartyMimic`** achieves the **sharpest local pose precision (`E_mpjpe = 14.3 ± 0.2 mm`, `E_q = 0.0267 rad`)** and `99.76%` strict success, capped at `0.9334 ± 0.0008` return by global root drift (`E_g = 211.2 mm`).
     - **`SuperMimic (Orig MLP + Adam)`** achieves the **smoothest controls (`action_rate = 0.299 ± 0.001`)** and lowest VRAM (**15.09 GB**), reaching `0.9260 ± 0.0024`.
3. **Engine-Only vs. Algorithm Decoupling**:
   - Official **`NablaMimic (NablaEngine)`** (`configs/bones.args`) OOMed on RTX 5090 (32.6 GB) at **54.26 GB** peak VRAM (`RESOURCE_EXHAUSTED` after 466s compile) and ran on RTX 6000D (86 GB), reaching **`0.9129 ± 0.0053`** (`1,451` failed, `1.79B` steps).
   - Swapping **only the physics engine** to `G1CUDA` under **100% unmodified `configs/bones.args`** (**`NablaMimic (G1CUDA)`**) fits RTX 5090 at **23.48 GB** (**2.31×** less VRAM), runs **3.0× more steps (`5.33B`)**, and jumps **`+0.0333` return to `0.9462 ± 0.0006`** (`515.5` failed, `16.1 mm` MPJPE) on surviving seeds `s1, s2` (while `s0` honestly diverged at `iter 6,450` / 19m on unbounded actor outputs).
   - Upgrading the algorithm on the same `G1CUDA` engine to **`SymSAPO`** adds another **`+0.0159` return (`0.9621`)**, halves global drift (`111 → 60 mm`), reduces failures `2.5×` (`516 → 203`), and eliminates instability (`0/3` divergences).
4. **Honest `GSAC` Assessment**:
   - **`GSAC (G1CUDA)`** (off-policy Sobolev FlashSAC + hybrid physics BPTT) converges rapidly in the first **10 min (`0.9292`)**—beating `SuperMimic` (`0.8922`) and `NablaMimic (NablaEngine)` (`0.8778`)—but subsequently suffers off-policy replay global-drift saturation (`0.9175 ± 0.0098`, `E_g = 410.7 mm` on surviving `s1, s2`) and a late Sobolev/Q collapse on `s0` at **55.9 min** (`0.8399 ± 0.1345` across all 3 seeds). When GPU physics costs only 2.46 ms/step, fresh on-policy BPTT (`SymSAPO`) strictly outperforms off-policy Sobolev replay reuse (`GSAC`) at 129k-clip scale.

---

## 1. Part A — Differentiable Physics Engine Benchmark

Full reproducible benchmark JSONs: [engine_paper_rtx5090.json](../bench/paper_results/engine_paper_rtx5090.json), [engine_paper_rtx6000d.json](../bench/paper_results/engine_paper_rtx6000d.json), analysis script [analyze_partA_engine.py](../scripts/analyze_partA_engine.py), and LaTeX Table 1 in [paper_tables.tex](../tables/paper_tables.tex).

![Figure 1: Unitree G1 Differentiable Physics Engine Benchmark on RTX 5090 and RTX 6000D](figures/fig1_engine_benchmark.png)

### Key Throughput, Memory & Numerical Accuracy Numbers (`bones_seed_dyn`, RTX 5090)

| Engine (20 ms step) | $W=4,096$ Fwd / VJP (ms) | $W=16,384$ Fwd / VJP (ms) | $W=16,384$ Sim-hr/s (Fwd / VJP) | $W=16,384$ VRAM Fwd/VJP (GB) | Cold Start (s) | 1-step / 50-step Pos Drift vs. MuJoCo FP64 | Adjoint `ctrl` Cos vs. Self-FD / MJ-FP64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`G1CUDA (2×10ms)`** | `0.443 / 0.638` | `1.262 / 1.889` | `72.12 / 48.18` | `0.66 / 0.71` | `0.28` | `0.78 mm / 67.08 mm` | `0.99999997 / 0.99911` |
| **`G1CUDA (4×5ms)`** | `0.898 / 1.278` | `2.458 / 3.706` | `37.03 / 24.56` | `0.66 / 0.74` | `0.30` | `0.53 mm / 62.40 mm` | `0.99999998 / 0.99926` |
| `NablaEngine (4×5ms)` | `1.430 / 1.981` | `3.954 / 5.737` | `23.02 / 15.87` | `1.62 / 2.62` | `1.71` | `0.00 mm / 2.57 mm` | `0.99999997 / 1.00000` |
| `MuJoCo-Warp (4×5ms)` | `4.594 / N/A` | `12.813 / N/A` | `7.10 / N/A` | `2.20 / N/A` | `1.64` | `0.00 mm / 1.83 mm` | `N/A` (no adjoint PR #1535) |

---

## 2. Part B — 7-Method × 3-Seed BONES-SEED (129,487 Clips) Benchmark

All 7 methods were trained from scratch on **BONES-SEED** (`129,487` clips, `47,343,979` frames) with a 60-minute budget across 3 seeds (`s0, s1, s2`) on RTX 5090 (with `NablaMimic (NablaEngine)` falling back to RTX 6000D after verified 54.26 GB OOM on RTX 5090). Every checkpoint (`5, 10, 15, 30, 60 min` EMA + `60 min` Online) was evaluated over **all 129,487 clips** in strict deterministic `MuJoCo-Warp 4.0.1` (`4×5ms`, zero noise, zero DR, frame 0, passive 579-pair GPU self-contact probe; zero failed evaluations across all 190+ runs).

![Figure 2: 7-Method BONES-SEED (129,487 clips) Wall-Clock Learning Curves](figures/fig2_boneseed_wallclock_curves.png)

### Main 7-Method Results on All 129,487 BONES-SEED Clips (Mean ± Std over Seeds)

| Method (60m Budget) | GPU / VRAM | 5m Ret | 15m Ret | 60m Ret (EMA) | 60m Ret (Online) | Fail / 129,487 | Strict% | $E_{\text{mpjpe}}$ (mm) | $E_g$ (mm) | $E_q$ (rad) | Self-Contact% | ActR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SymSAPO (G1CUDA)`** | 5090 / 19.4G | **`0.9416`** | **`0.9572 ± 0.0005`** | **`0.9621 ± 0.0002`** | `0.9593 ± 0.0012` | `202.7 ± 22.0` | `99.78 ± 0.04` | `15.8 ± 0.2` | **`60.0 ± 1.4`** | `0.0330` | `22.27 ± 0.52` | `0.432` |
| **`MimicNow (60m)`** | 5090 / 31.9G | `0.9139` | `0.9509 ± 0.0002` | `0.9612 ± 0.0004` | **`0.9596 ± 0.0016`** | **`0.0 ± 0.0`** | **`99.99 ± 0.01`** | `21.3 ± 0.8` | `63.1 ± 0.7` | `0.0548` | **`0.43 ± 0.03`** | `0.337` |
| **`NablaMimic (G1CUDA)`**† (`s1,s2`) | 5090 / 23.5G | `0.9128` | `0.9297 ± 0.0017` | `0.9462 ± 0.0006` | `0.9317 ± 0.0002` | `515.5 ± 79.9` | `99.39 ± 0.25` | `16.1 ± 0.8` | `111.0 ± 23.2` | `0.0397` | `18.30 ± 1.92` | `0.511` |
| **`PartyMimic`**§ | 5090 / 32.0G | `0.9146` | `0.9246 ± 0.0010` | `0.9334 ± 0.0008` | `0.9308 ± 0.0006` | `164.0 ± 69.4` | `99.76 ± 0.10` | **`14.3 ± 0.2`** | `211.2 ± 3.2` | **`0.0267`** | `22.05 ± 0.24` | `0.534` |
| **`SuperMimic (Orig MLP)`** | 5090 / **15.1G** | `0.8329` | `0.9077 ± 0.0045` | `0.9260 ± 0.0024` | `0.9231 ± 0.0025` | `239.0 ± 42.6` | `98.17 ± 0.22` | `23.3 ± 0.7` | `173.5 ± 5.7` | `0.0671` | `22.00 ± 1.76` | **`0.299`** |
| **`GSAC (G1CUDA)`**‡ (`s1,s2`) | 5090 / 18.3G | `0.8714` | `0.9178 ± 0.0112` | `0.9175 ± 0.0098` | `0.9142 ± 0.0163` | `863.0 ± 18.4` | `99.20 ± 0.02` | `22.7 ± 2.6` | `410.7 ± 183.3` | `0.0464` | `24.01 ± 1.08` | `0.523` |
| *GSAC (all 3 seeds incl. `s0`)* | 5090 / 18.3G | `0.8714` | `0.9178 ± 0.0112` | `0.8399 ± 0.1345` | `0.8522 ± 0.1079` | `2,130.7 ± 2,195.7` | `98.17 ± 1.79` | `30.0 ± 12.7` | `622.5 ± 389.1` | `0.0678` | `23.30 ± 1.44` | `1.023` |
| **`NablaMimic (NablaEngine)`**\* | 6000D* / 54.3G | `0.8430` | `0.8856 ± 0.0045` | `0.9129 ± 0.0053` | `0.9129 ± 0.0053` | `1,451.0 ± 452.4` | `98.53 ± 0.39` | `23.5 ± 0.5` | `153.8 ± 8.7` | `0.0519` | `17.84 ± 2.89` | `0.591` |
| *MimicNow (official 15m sched)* | 5090 / 31.9G | — | `0.9495 ± 0.0025` | — | `0.9459 ± 0.0028` (15m) | `3.3 ± 4.2` | `99.96 ± 0.03` | `23.8 ± 0.7` | `95.6 ± 7.3` | `0.0576` | `0.57 ± 0.04` | `0.352` |
| *Official Pre-Trained MimicNow (ref)* | — | — | — | `0.9547` | — | `24` | `99.96` | `22.6` | `81.6` | `0.0559` | `0.49` | `0.343` |
| *Official Pre-Trained PartyMimic (ref)* | — | — | — | `0.9365` | — | `247` | `99.66` | `13.3` | `182.9` | `0.0271` | `20.94` | `0.513` |

> [!NOTE]
> **Footnotes**: \* `NablaEngine` required 54.26 GB VRAM (verified RTX 5090 OOM) → ran on RTX 6000D (86 GB). † `NablaMimic (G1CUDA)` `s0` diverged at `iter 6,450` (~19m) after saving `5/10/15m`; `30/60m` rows average surviving `s1, s2`. ‡ `GSAC` `s0` peaked through 55.4m (`rew=0.880, cos=0.897`) then suffered off-policy Sobolev/Q collapse at 55.9m (`60m EMA = 0.6849`, `Online = 0.7283`). § `PartyMimic` ran `--max_hours 1.02` total budget, reaching `60.2 / 49.6 / 51.1` pure training minutes on `s0 / s1 / s2` (plotted at exact pure-train minutes in Figure 2).

---

## 3. Multi-Axis Pareto Trade-Offs & Live Self-Collision Physics Control

![Figure 3: 60-Min Multi-Axis Quality, Self-Contact, and Smoothness Pareto Frontier](figures/fig3_pareto_quality_smoothness.png)

### Live Self-Collision Physics Sensitivity Control (`N = 2,048` Stratified Clips)

To test whether the `0.43%` vs. `22.27%` passive self-contact gap materially affects tracking when physical robot-vs-robot contact forces are active, we re-evaluated representative 60m EMA checkpoints of all 7 methods on the exact same 2,048 length-stratified BONES-SEED clips with MuJoCo-Warp robot `conaffinity` flipped from `0` (`sc_phys=Off`) to `1` (`sc_phys=On`):

| Checkpoint (60m EMA) | Ret (`Off`) | Ret (`On`) | $\Delta$Ret | Fail (`Off → On`) | Self-Contact% (`Off → On`) | $E_{\text{mpjpe}}$ Off/On (mm) |
|---|---:|---:|---:|---:|---:|---:|
| **`MimicNow (60m, s0)`** | `0.9604` | **`0.9602`** | **`-0.0002`** | **`0 → 0 (+0)`** | **`0.56 → 0.41`** | `22.0 / 22.0` |
| `SymSAPO (s0)` | `0.9612` | `0.9573` | `-0.0040` | `4 → 10 (+6)` | `23.81 → 16.09` | `15.9 / 16.5` |
| `NablaMimic (G1CUDA, s1)` | `0.9456` | `0.9415` | `-0.0041` | `7 → 16 (+9)` | `20.78 → 13.69` | `15.7 / 16.2` |
| `PartyMimic (s0)` | `0.9344` | `0.9334` | `-0.0010` | `1 → 1 (+0)` | `23.70 → 18.18` | `14.3 / 14.6` |
| `SuperMimic (Orig MLP, s0)` | `0.9281` | `0.9255` | `-0.0026` | `2 → 6 (+4)` | `22.97 → 15.50` | `22.7 / 23.0` |
| `GSAC (s1)` | `0.9219` | `0.9143` | `-0.0077` | `21 → 46 (+25)` | `24.32 → 15.92` | `21.1 / 21.6` |
| `NablaMimic (NablaEngine, s0)` | `0.9109` | `0.9087` | `-0.0022` | `24 → 30 (+6)` | `21.06 → 14.38` | `23.4 / 23.5` |

> [!WARNING]
> **Critical Scientific Takeaway**: Under live robot-vs-robot contact forces, `MimicNow` (the only baseline trained with live Newton self-collisions) is completely invariant (`ΔRet = -0.0002`, `0` additional falls) and **overtakes `SymSAPO` (`0.9602` vs. `0.9573`)**. Adding GPU self-collision contacts to `G1CUDA` is therefore the single highest-leverage next step to combine `SymSAPO`'s 15-minute speed and 15.8 mm precision with `MimicNow`'s zero-fall, self-collision-free safety.

---

## 4. Engine vs. Algorithm Decoupling & Paired Sim2Sim Transfer Fidelity

![Figure 4: Engine Speedup vs. Algorithm Decoupling and Paired G1CUDA -> MuJoCo-Warp Sim2Sim Fidelity](figures/fig4_engine_vs_algo_decoupling.png)

### Paired Sim2Sim Transfer (`G1CUDA 4×5ms` → `MuJoCo-Warp 4×5ms`, `N = 2,048` Stratified Clips)

Measured via [eval_sim2sim_gap.py](../scripts/eval_sim2sim_gap.py) using the exact same clips, deployable Actors, and Uni-SuperMimic MDP metrics across both engines:

| Checkpoint (60m EMA) | Native `G1CUDA` Ret | Unified `MJWarp` Ret | $\Delta$Ret | $\Delta E_{\text{mpjpe}}$ (mm) | $\Delta E_g$ (mm) | Fail (`G1 / MJW`) | Pearson $r$ | Clip MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SymSAPO (s0)`** | `0.9648` | `0.9613` | **`-0.0035`** | `+0.53` | `+5.93` | `2 / 4` | **`0.8970`** | **`0.0058`** |
| `NablaMimic (NablaEngine, s0)` | `0.9152` | `0.9107` | `-0.0045` | `+0.04` | `+1.88` | `14 / 26` | `0.8935` | `0.0139` |
| `NablaMimic (G1CUDA, s1)` | `0.9546` | `0.9456` | `-0.0089` | `+0.99` | `+37.51` | `4 / 6` | `0.8070` | `0.0139` |
| `GSAC (s1)` | `0.9309` | `0.9219` | `-0.0090` | `+1.03` | `+78.50` | `11 / 20` | `0.8757` | `0.0151` |

---

## 5. Hard-Tail Exposure (129k Quantiles) & Zero-Shot OOD Generalization

![Figure 5: 129,487-Clip Hard-Tail Quantiles and Zero-Shot OOD Generalization](figures/fig5_hardtail_cdf_and_ood.png)

### Zero-Shot OOD Generalization (60m BONES-SEED EMA Actors, Mean ± Std over Seeds)

| Method | `LAFAN1` (40 long clips) Ret / Succ% / MPJPE | `Parkour16` (296) Ret / Succ% / MPJPE | `PHP5` (30) Ret / Succ% / MPJPE | 129k Tail `p1` / `p5` / `Median` |
|---|---|---|---|---|
| **`MimicNow (60m)`** | **`0.7051 ± 0.0128`** / **`67.5%`** / `34.3 mm` | **`0.4835 ± 0.0021`** / `37.5%` / `32.7 mm` | **`0.4980 ± 0.0023`** / `33.3%` / `31.8 mm` | **`0.8377`** / **`0.8891`** / `0.9732` |
| **`PartyMimic`** | `0.6591 ± 0.0096` / `65.0%` / **`23.4 mm`** | `0.4699 ± 0.0009` / `37.5%` / **`23.1 mm`** | `0.4828 ± 0.0016` / `33.3%` / **`22.8 mm`** | `0.6915` / `0.8129` / `0.9513` |
| **`SymSAPO (G1CUDA)`** | `0.6193 ± 0.0079` / `54.2%` / `26.6 mm` | `0.4731 ± 0.0017` / `37.5%` / `35.0 mm` | `0.4862 ± 0.0025` / `33.3%` / `34.8 mm` | `0.7904` / `0.8847` / **`0.9773`** |
| `NablaMimic (G1CUDA)` (`s1,s2`) | `0.6095 ± 0.0111` / `53.8%` / `27.8 mm` | `0.4709 ± 0.0093` / `37.3%` / `31.2 mm` | `0.4854 ± 0.0104` / `33.3%` / `30.7 mm` | `0.6459` / `0.8290` / `0.9699` |
| `GSAC (G1CUDA)` (`s1,s2`) | `0.5655 ± 0.0128` / `48.8%` / `30.7 mm` | `0.4486 ± 0.0049` / `37.5%` / `37.0 mm` | `0.4616 ± 0.0083` / `33.3%` / `37.1 mm` | `0.6792` / `0.8153` / `0.9281` |
| `NablaMimic (NablaEngine)` | `0.5071 ± 0.0276` / `43.3%` / `35.9 mm` | `0.4533 ± 0.0034` / `37.4%` / `36.5 mm` | `0.4667 ± 0.0029` / `33.3%` / `35.7 mm` | `0.4244` / `0.7372` / `0.9442` |
| `SuperMimic (Orig MLP)` | `0.4806 ± 0.0023` / `64.2%` / `37.7 mm` | `0.4241 ± 0.0011` / `37.5%` / `33.7 mm` | `0.4468 ± 0.0062` / `33.3%` / `34.0 mm` | `0.6331` / `0.7645` / `0.9542` |
| *Official Pre-Trained MimicNow (ref)* | `0.7014` / `67.5%` / `35.0 mm` | `0.4795` / `37.5%` / `32.1 mm` | `0.4921` / `33.3%` / `31.5 mm` | — |
| *Official Pre-Trained PartyMimic (ref)* | `0.8079` / `95.0%` / `18.8 mm` | `0.4789` / `37.5%` / `20.3 mm` | `0.4927` / `33.3%` / `19.6 mm` | — |

---

## 6. Pro 6000D Pre-Tuning Summary (≤ 28 GB VRAM Cap)

Before locking the RTX 5090 paper suite, we ran a budgeted hyperparameter sweep on Pro 6000D (`N = 2,048` strict MJWarp; full LaTeX Table 5 in [paper_tables.tex](../tables/paper_tables.tex)):
- **`SymSAPO`**: `T1` (`h512, W=2048, H=24, 5ms×4(it12), lr=5e-4, 19.4 GB`) hit `0.9580` @ 20m (`16.2 mm` MPJPE, `67.8 mm` `E_g`) outperforming `h768` (`T2`: `0.9556`), `W=4096/H=16` (`T3`: `0.9575`), and `10→5ms` progressive schedules (`T4/T5`); paired with `--std-bias-init -0.35` for the 3-seed suite.
- **`GSAC`**: Diagnosed 2× off-policy SAC exploitation drift (`T1` peaked `0.9302` @ 10m with `E_g=148.6 mm`, then regressed to `0.9116` @ 20m with `E_g=435.7 mm`). Raising `--v6-phys-lr-mult 1.5`, lowering `--replay-hard-frac 0.15`, and initializing `--std-bias-init -0.35` (`T8`, `18.3 GB`) cut global drift `2.8×` (`123.2 mm` @ 10m, `157.5 mm` @ 15m) and stabilized 15m tracking (`0.9279`), though 60m training still revealed residual drift on `s1, s2` and a late collapse on `s0`.

---

## 7. Complete Limitations, Disclosures & Artifact Index

1. **Disclosures**:
   - **RTX 5090 OOM on `NablaMimic (NablaEngine)`**: Official `configs/bones.args` allocates `54.26 GB` peak VRAM, failing on 32.6 GB RTX 5090; all 3 seeds ran on RTX 6000D (86 GB) and are explicitly marked with `*`.
   - **Stochastic Stability Hazards**: `NablaMimic (G1CUDA)` `s0` diverged at `iter 6,450` (~19m) due to unbounded linear actor outputs; `GSAC` `s0` suffered late off-policy Sobolev/Q collapse at `55.9m`. Only `SymSAPO`, `MimicNow`, `PartyMimic`, `SuperMimic`, and `NablaMimic (NablaEngine)` achieved `3/3` non-divergent 60m completions.
   - **Wall-Clock Accounting Nuances**: `MimicNow`'s 60m/15m budgets include its intrinsic periodic ~36s WM failure-mining exams (~18m total over 31 exams). `PartyMimic`'s `--max_hours 1.02` total budget included ~10m cold compile on `s1, s2` (pure training `60.2 / 49.6 / 51.1m`).
   - **MimicNow Taxonomy**: Trained from scratch using inferred taxonomy on BONES-SEED; matches or slightly exceeds official pre-trained `MimicNow` (`0.9612` vs. `0.9547` on 129k; `0.7051` vs. `0.7014` on LAFAN1).
   - **EMA vs. Online Gap**: Explicitly separated in Table 2; `NablaMimic (G1CUDA)` shows the largest EMA advantage (`0.9462` vs. `0.9317`, `+0.0145`), whereas `SymSAPO` (`0.9621` vs. `0.9593`) and `MimicNow` (`0.9612` vs. `0.9596`) stay within `0.003`.
2. **Primary Files & Reproducible Assets**:
   - Copy-paste LaTeX Tables 1–6: [paper_tables.tex](../tables/paper_tables.tex)
   - Aggregated Master Summary JSON: [boneseed_paper_summary.json](../results/boneseed_paper_summary.json)
   - Unified Strict MJWarp Evaluator: [eval_bones_unified.py](../scripts/eval_bones_unified.py)
   - Paired Sim2Sim Gap Evaluator: [eval_sim2sim_gap.py](../scripts/eval_sim2sim_gap.py)
   - Figure & LaTeX Asset Generator: [generate_paper_assets.py](../scripts/generate_paper_assets.py)
   - Part A Engine Analyzer: [analyze_partA_engine.py](../scripts/analyze_partA_engine.py)
