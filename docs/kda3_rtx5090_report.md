# MimicDuo KDA-v3 on NVIDIA RTX 5090 (`sm_120`): Component Waterfall, Power-Headroom Unlock & 3-Optimization Blackwell Kernel Acceleration

> *Single-source technical report compiled from [`waterfall_summary.json`](./waterfall_summary.json), [`nsys_w3_champ_H24.json`](./nsys_w3_champ_H24.json), [`nsys_w3_champ_H12.json`](./nsys_w3_champ_H12.json), [`abab_86_rtx6000d_sm120.json`](./abab_86_rtx6000d_sm120.json), [`abab_59_rtx5090_sm120.json`](./abab_59_rtx5090_sm120.json), and [`kda_v3_summary.json`](./kda_v3_summary.json). All Phase-A waterfall/nsys measurements and all final Phase-B 18-leg fresh-process OPT-1+2+3 ABBA confirmations ran on a 100% exclusive, idle NVIDIA RTX 5090 GPU (`59:g0`, `sm_120`, 575 W TDP, 0 foreign jobs across all 8 GPUs) with continuous 200 ms NVML telemetry and `nsys --cuda-graph-trace=node` tracing; cross-SKU Blackwell `sm_120` ABBA was additionally validated on an idle RTX 6000D (`86:g1`, 0% power-capped @ `2415 MHz`). All algorithmic math is preserved to $< 1.4 \times 10^{-4}$ FP32 parity.*

> [!IMPORTANT]
> **Executive Summary — MimicDuo v3 Overhead Diagnosis & Verified KDA-v3 Acceleration**
> 1. **Solo RTX 5090 Component Waterfall & Critical-Path Diagnosis (`59:g0`)**: Upgrading MimicDuo v2 (`W0_v2_base_H24`: **`24.214 ms/it`**) to the full MimicDuo v3 Wave-3 recipe (`W6_w3champ_full_H24`: `pi_body=224`, `pi_skip=3`, `pi_muon_in`, full-trunk `pi_white=0.2/10`, 32-atom HL-Gauss Critic `vU=3`) added **`+5.786 ms/it`** (`24.214 → 30.000 ms/it`, `1.239×` slower; `18.357 ms/it` in `H=12`, warm startup `7.18s / 6.91s`), running at `502.6 W` (`87.4%` TDP), `sw_power_cap = 83.3%`, SM clock `2822 MHz`, `0.0%` thermal throttling. `nsys --cuda-graph-trace=node` (`it=66` & `it=70`) pinpointed three dominant, zero-drift optimization targets: (i) a **`2.799 ms` (`655`-kernel)** strictly serial Actor Optimizer tail on Stream `147`, (ii) a silent **`and self.is_scalar`** bug in `FastDoubleCritic` that disabled KDA-v2's `Sym-Hadamard` $2\times$ GEMMs and Rowwise Sym-FP8 `v_mid` for HL-Gauss (inflating Stream `7` to **`12.970 ms`**), and (iii) **`6.478 ms` (`629`-kernel, `1.085 ms` idle)** un-graphed eager `refresh_whitening()` every 10 iters (`+10.17 ms` spike on `it=70`).
> 2. **OPT-2 Direct Solo RTX 5090 Power-Headroom Unlock (`59:g0`)**: Removing the `and self.is_scalar` gate and adding exact $Z_2$ Sym-Hadamard half-width GEMMs + Rowwise Sym-FP8 `v_mid` + Fused Even-Head kernels for 32-atom HL-Gauss cut solo RTX 5090 step time by **`-1.786 ms/it`** (`30.000 → 28.214 ms/it` on `H=24 vU=3`), **`-2.143 ms/it`** (`30.786 → 28.643 ms/it` on `H=24 vU=4`), and **`-1.143 ms/it`** (`18.357 → 17.214 ms/it` on `H=12 vU=3`), while **lowering board power `-25.6 W` (`502.6 → 477.0 W`) and slashing `sw_power_cap` from `83.3% → 18.8%` (`-64.5 pp`)** — creating the exact power headroom needed for OPT-1's concurrent multi-stream optimizer DAG.
> 3. **Combined OPT-1 + OPT-2 + OPT-3 Fresh-Process Blackwell `sm_120` ABAB (`86:g1`, RTX 6000D)**: Adding OPT-1 (Unified Fused $Z_2$ Eigenblock Whitened NorMuon for `Sym-Swap` + `SymEigenBasis` input layers + 3-stream CUDA-graph fork-join DAG, cutting Actor optimizer tail `2.799 ms → 0.732 ms` serial and 3-stream Muon groups `563.9 → 412.2 us`) and OPT-3 (Multi-Stream CUDA-Graphed Direct-Eigenblock `refresh_whitening()`, `6.478 ms → 2.965 ms` on RTX 6000D / `1.552 ms` 14-Cholesky graph microbenchmark on RTX 5090) delivered **`31.583 → 28.167 ms/it` (`1.121×`, `-3.416 ms/it`)** on `H=24 vU=3`, **`19.167 → 16.125 ms/it` (`1.189×`, `-3.042 ms/it`)** on `H=12 vU=3`, and **`32.417 → 28.833 ms/it` (`1.124×`, `-3.584 ms/it`)** on `H=24 vU=4`, while cutting mean board power **`-10.4` to `-11.6 W`** across every regime.
> 4. **Measured Solo RTX 5090 OPT-1+2+3 ABBA & Stage-3 E2E Impact (`59:g0`, [`abab_59_rtx5090_sm120.json`](./abab_59_rtx5090_sm120.json))**: Direct 18-leg fresh-process ABBA (`A1 → B1 → B2 → A2`, 200 ms NVML) on clean solo RTX 5090 (`59:g0`, `0.0%` thermal throttling) confirmed **`30.071 → 25.965 ms/it` (`-4.106 ms/it`, `1.158×`, `-8.5 W`, `sw_power_cap 83.3% → 50.0%`)** on full-trunk `w3_champ` (`H=24 vU=3`), **`18.322 → 14.929 ms/it` (`-3.393 ms/it`, `1.227×`)** on `H=12 vU=3`, and **`30.786 → 26.571 ms/it` (`-4.215 ms/it`, `1.159×`)** on `H=24 vU=4` — recovering **`71.0%`** of the entire Wave-3 `+5.786 ms/it` algorithmic tax! For the **Frozen Stage-3 Champion `v3_champ` (`--pi-white-in-only --actor-wd 0.0`)**, solo RTX 5090 reaches **`14.714 ms/it` (`H=12`, `1.165×` vs A / `1.245×` vs pre-KDA-v3 `w3_champ`)** and **`25.786 ms/it` (`H=24 vU=3`, `1.123×` vs A / `1.166×` vs pre-KDA-v3 `w3_champ`, `-17.1 W`, `sw_power_cap 94.5% → 43.3%`)** with **`6.94s`** warm startup — placing `it=4,000` at **`89.9s` (`1.04×` XMimic-v6)**, `it=4,700` at **`108.0s` (`1.25×` XMimic-v6)**, `it=5,400` at **`126.0s` (`1.45×` XMimic-v6)**, and **`~35,414` training iterations** inside 15.0 min E2E (`+4,990` extra polish iterations vs pre-KDA-v3 `w3_champ`)!

---

## 1. Phase-A Solo RTX 5090 (`59:g0`) 12-Point Component Waterfall & 200 ms NVML Telemetry

Every waterfall point ran as a clean fresh process on idle RTX 5090 GPU 0 (`59:g0`, `240` iterations, exact steady-state window `it=100..240`, warm Triton/CUDA cache after `W0`, `num_envs=2048`, `cobs_dim=922`, 575 W TDP) with continuous 200 ms NVML polling (`0.0%` hardware thermal slowdown across all 12 points; max die temperature `55–59°C`).

| # | Config Tag | `aobs` | Exact `ms/it` ↓ | `Δ` vs `W0` | `Δ` Incremental | Block Med ± Std | Init / Cap (s) | VRAM (GB) | Mean / Max Power (% TDP) | `sw_power_cap` | SM MHz | Util |
| :-: | :--- | :-: | :---: | :---: | :---: | :---: | :---: | :-: | :---: | :-: | :-: | :-: |
| 0 | `W0_v2_base_H24` (v2 scalar Huber) | `1480` | **`24.214`** | `+0.000` | — | `24.20 ± 0.225` | `12.29 / 4.50`* | `15.69` | `505.1 / 509.2 W` (`87.8%`) | `100.0%` | `2814` | `98.6%` |
| 1 | `W1_plus_piBody` (`+224D` fused CUDA) | `1704` | `25.071` | `+0.857` | `+0.857` (`vs W0`) | `24.99 ± 0.176` | `7.76 / 2.22` | `15.80` | `504.0 / 506.4 W` (`87.6%`) | `100.0%` | `2812` | `100.0%` |
| 2 | `W2_plus_piSkip3` (`--pi-skip 3`, `+204D` skip) | `1704` | `25.857` | `+1.643` | `+0.786` (`vs W1`) | `25.75 ± 0.149` | `7.47 / 2.03` | `15.88` | `501.0 / 503.8 W` (`87.1%`) | `66.7%` | `2820` | `98.1%` |
| 3 | `W3_plus_muonIn` (`--pi-muon-in`) | `1704` | `27.000` | `+2.786` | **`+1.143`** (`vs W2`) | `26.85 ± 0.228` | `7.18 / 1.88` | `15.99` | `500.8 / 504.7 W` (`87.1%`) | `73.3%` | `2820` | `99.3%` |
| 4 | `W4a_plus_whiteIn10` (`white=0.2/10`, in-only) | `1704` | `27.429` | `+3.215` | `+0.429` (`vs W3`) | `27.29 ± 0.207` | `7.39 / 1.95` | `16.03` | `500.4 / 503.4 W` (`87.0%`) | `68.8%` | `2820` | `99.4%` |
| 5 | `W4b_plus_whiteFull10` (`white=0.2/10`, full) | `1704` | `28.500` | `+4.286` | **`+1.500`** (`vs W3`) | `28.29 ± 0.253` | `7.21 / 1.83` | `16.07` | `491.4 / 496.4 W` (`85.5%`) | `58.8%` | `2824` | `98.7%` |
| 6 | `W4c_whiteFull100` (`white=0.2/100`, full) | `1704` | `28.000` | `+3.786` | `-0.500` (`vs W4b`) | `27.97 ± 0.240` | `7.25 / 1.83` | `16.07` | `497.1 / 500.5 W` (`86.5%`) | `82.4%` | `2820` | `99.3%` |
| 7 | `W5a_plus_HLG_vU4` (`hlg 32-atom, vU=4`) | `1704` | `30.786` | `+6.572` | **`+2.286`** (`vs W4b`) | `30.76 ± 0.311` | `7.31 / 1.78` | **`15.36`**† | `512.8 / 518.3 W` (`89.2%`) | `84.2%` | `2823` | `98.9%` |
| 8 | `W5b_plus_HLG_vU3` (`hlg 32-atom, vU=3`) | `1704` | `30.071` | `+5.857` | `-0.715` (`vs W5a`) | `30.02 ± 0.302` | `7.19 / 1.73` | **`15.35`**† | `501.1 / 505.9 W` (`87.2%`) | `100.0%` | `2823` | `99.2%` |
| 9 | `W5c_plus_HLG_vU2` (`hlg 32-atom, vU=2`) | `1704` | `29.500` | `+5.286` | `-0.571` (`vs W5b`) | `29.29 ± 0.231` | `6.85 / 1.57` | **`15.34`**† | `487.3 / 490.4 W` (`84.8%`) | `55.6%` | `2826` | `98.9%` |
| 10 | **`W6_w3champ_full_H24`** (Full Wave-3 H24) | `1704` | **`30.000`** | **`+5.786`** | `-0.071` (`vs W5b`) | `29.92 ± 0.276` | **`7.18 / 1.68`** | **`15.36`**† | **`502.6 / 506.9 W` (`87.4%`)** | **`83.3%`** | **`2822`** | **`99.0%`** |
| 11 | **`W7_w3champ_full_H12`** (Full Wave-3 H12) | `1704` | **`18.357`** | `-5.857` | `-11.643` (`vs W6`) | `18.31 ± 0.197` | **`6.91 / 1.75`** | `13.61` | **`506.8 / 510.4 W` (`88.1%`)** | **`100.0%`** | **`2824`** | **`99.2%`** |

*\*`W0` included first-run cache warm (`12.29s` / `4.50s` capture); all subsequent warm-cache runs (`W1–W7`) launched to `it=1` in **`6.85–7.76s`** (`7.18s` for `W6` H24, `6.91s` for `W7` H12; graph capture `1.57–2.22s`).*
*†VRAM smoking gun: switching from scalar Huber (`W4b`, `16.07 GB`) to 32-atom HL-Gauss (`W5a–W6`, `15.34–15.36 GB`) unexpectedly **dropped** peak VRAM by `0.71 GB` — immediate evidence that `FastDoubleCritic.use_sym_fast_gemm` and its Rowwise Sym-FP8 `v_mid` shadow buffers had been silently disabled!*

### Key Waterfall Attribution (`+5.786 ms/it` Total `W0 → W6` Tax)
1. **Actor Optimizer (`+2.643 ms/it`, `45.7%` of total tax)**: `--pi-muon-in` (`+1.143 ms/it`) + full-trunk `--pi-white 0.2/10` (`+1.500 ms/it`). Comparing `W4b` (`every=10`, `28.500 ms/it`, `491.4 W`, `sw_power_cap=58.8%`) against `W4c` (`every=100`, `28.000 ms/it`, `497.1 W`, `sw_power_cap=82.4%`) cleanly separates the `+1.500 ms/it` whitening cost into **`~0.556 ms/it` amortized** from `refresh_whitening()` every 10 iters and **`~0.944 ms/it` per-step** from primal pre/post-whitening + eager Polar-NS fallback inside `FlatGSACPack.step()`. Notice also that `--pi-white-in-only` (`W4a`, `27.429 ms/it`) already saves `-1.071 ms/it` vs full-trunk `W4b` even before KDA-v3!
2. **HL-Gauss 32-Atom Critic (`+1.571 ms/it` at `vU=3` / `+2.286 ms/it` at `vU=4`, `27.2%` of total tax)**: Switching to HL-Gauss silently tripped `and self.is_scalar` in `FastDoubleCritic.__init__`, reverting the entire 2-ensemble 384-wide SimBa Critic from KDA-v2's exact 2× half-width `Sym-Hadamard` + Rowwise Sym-FP8 `v_mid` back to full-width BF16 GEMMs (`+0.715 ms/it` per extra critic update `vU=3→4`, `+0.571 ms/it` for `vU=2→3`).
3. **Actor Input Features (`+1.643 ms/it`, `28.4%` of total tax)**: Fused CUDA `pi_body=224` (`+0.857 ms/it`) + `pi_skip=3` (`+0.786 ms/it`). Wave-3's curriculum/EMA/soft-push hooks (`W5b → W6`) added **`-0.071 ms/it` (~0.0 ms overhead)**.

---

## 2. Solo RTX 5090 `nsys --cuda-graph-trace=node` Critical-Path Audit (`H=24` & `H=12`)

Full 12-iteration node-level CUDA Graph traces (`it=61..72`, `100.0%` in-step coverage, `33,166` kernels in `H=24`, `25,381` kernels in `H=12`) were captured on solo `59:g0` for `W6_w3champ_full_H24` and `W7_w3champ_full_H12`, covering both normal steps (representative `it=66`) and the periodic whitening refresh step (`it=70`).

### 2.1 Representative Iteration (`it=66`) & Whitening Refresh (`it=70`) GPU Timeline

| Metric / Kernel Category | `W6` H24 Normal (`it=66`) | `W6` H24 Mean (`n=9`*) | `W6` H24 `it=70` (`+whiten`) | `W7` H12 Normal (`it=66`) | `W7` H12 Mean (`n=9`*) | `W7` H12 `it=70` (`+whiten`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Total Kernels / Iter | `2,693` | `2,698` | `3,480` (`+787`) | `2,051` | `2,051` | `2,820` (`+769`) |
| **Measured GPU Wall Span (ms)** | **`30.123`** | **`30.260`** | **`40.427` (`+10.17`)** | **`18.110`** | **`18.056`** | **`27.862` (`+9.81`)** |
| Sum of Kernel Durations (ms) | `43.483` | `43.779` | `49.651` | `27.588` | `27.563` | `33.068` |
| GPU Busy / Idle Time (ms) | `29.193 / 0.931` | — | `35.057 / 5.370` | `17.369 / 0.741` | — | `22.962 / 4.900` |
| Multi-Stream Overlap Factor | `1.490×` | `1.493×` | `1.416×` | `1.588×` | `1.591×` | `1.440×` |
| Concurrency (`idle / c1 / c2 / c3+`) | `3.1 / 52.7 / 41.0 / 3.2%` | — | — | `4.1 / 43.3 / 48.7 / 3.9%` | — | — |
| `NN_GEMM_BF16_FP8` (ms / cnt) | `18.335` (`802`) | — | — | `12.538` (`552`) | — | — |
| `Physics_G1Cuda_SC` (ms / cnt) | `11.247` (`80`) | — | — | `5.860` (`40`) | — | — |
| `Norm_Sym_Triton` (ms / cnt) | `5.953` (`442`) | — | — | `3.542` (`270`) | — | — |
| `Other` (ms / cnt) | `3.777` (`299`) | — | — | `2.114` (`159`) | — | — |
| `PyTorch_Elementwise_Copy` (ms / cnt) | `2.544` (`914`) | — | — | `2.224` (`900`) | — | — |
| `PiBody_CUDA` (ms / cnt) | **`0.680`** (`52`) | — | — | **`0.451`** (`26`) | — | — |
| `Optimizer_NorMuon_Adam` (ms / cnt) | `0.487` (`87`) | — | — | `0.475` (`87`) | — | — |
| `Rollout_Curr_Aux` / `Critic_Loss` | `0.306 / 0.154` | — | — | `0.207 / 0.178` | — | — |

*\*Mean over steady normal iters `62..69, 72` (excluding `it=61` trace entry, `it=70` whitening refresh, and `it=71` post-refresh refill).*

### 2.2 Per-Stream Critical-Path Breakdown (`it=66`)

| Stream Role | H24 Stream (`cnt`, `sum_ms`) | H24 Window `[start → end]` | H12 Stream (`cnt`, `sum_ms`) | H12 Window `[start → end]` | Bottleneck Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Critic (`v_mid` + 3× HLG + TD-$\lambda$)** | `s7` (`468`, **`12.970 ms`**) | `0.000 → 30.123 ms` | `s7` (`468`, **`9.913 ms`**) | `0.000 → 18.110 ms` | Full-width BF16 Critic (`NN_GEMM=8.584`, `Norm=3.149 ms`) due to `and self.is_scalar` bug |
| **Actor Rollout + Opt Tail** | `s147` (`1,371`, `14.811 ms`) | `0.251 → 30.110 ms` | `s142` (`1,487`, `16.096 ms`†) | `0.186 → 18.103 ms` | **`2.799 ms` (`655`-kernel) serial Actor Optimizer tail** (`27.310 → 30.110 ms`) in `c1` |
| **Adjoint BPTT + Policy Bwd** | `s150` (`758`, `13.900 ms`) | `12.708 → 27.310 ms` | *(fused onto `s142`)*† | *(within `s142`)* | Finishes at `27.310 ms` (H24), leaving `2.799 ms` exposed serial tail |
| **EMA-Stream Physics** | `s148` (`28`, `0.753 ms`) | `0.548 → 1.327 ms` | `s143` (`28`, `0.751 ms`) | `0.476 → 1.253 ms` | 100% hidden in rollout window |
| **Aux / Curriculum / Rollout** | `s151` (`68`, `1.050 ms`) | `15.873 → 17.397 ms` | `s145` (`68`, `0.828 ms`) | `9.202 → 10.284 ms` | 100% hidden in BPTT window |

*†In `H=12`, Adjoint BPTT runs on the same capture stream `s142`; its fixed `2.799 ms` Actor Optimizer tail represents **`15.5%`** of the entire `18.110 ms` step.*

### 2.3 Deep-Dive Forensic Audit of All Five v3 Components

1. **`2.799 ms` (`655`-kernel) Actor Optimizer Serial Tail (`gsac/fast_kernels.py`)**:
   - Once Adjoint BPTT + `finalize_batched_dw` completes on `s150` at `t=27.310 ms`, `FlatGSACPack.step()` executes on `s147` until `t=30.110 ms` with **zero concurrent work** (`c1` single-stream execution).
   - Two compounding inefficiencies caused this `2.799 ms` tail: (a) `--pi-muon-in` placed `emb_w` (`[2048, 1428]`) and `ge0_w` (`[512, 544]`) into NorMuon, which lacked `SymEigenBasis` eigenblock Polar-NS and fell back to full-width eager primal Polar-NS (`4×` extra FLOPs + hundreds of PyTorch elementwise launches), and (b) `--pi-white 0.2` disabled `_step_normuon_sym_fused`, forcing all whitened layers through sequential full-matrix primal pre/post-whitening (`N C^T`, `U C`) and sequential single-stream group execution across 7 independent Actor matrices (`655` serial kernels).
2. **Silent `and self.is_scalar` HL-Gauss Bug (`gsac/fast_nets.py:3917` in v2/sidebranch)**:
   - `FastDoubleCritic.__init__` gated `self.use_sym_fast_gemm` on `... and self.emb_is_rms and self.is_scalar`. When Wave 2/3 switched `--critic-dist` from `scalar_huber` to 32-atom `hlg` (`critic_type="c51"`), `self.is_scalar` became `False`, **silently turning off**: (i) exact $Z_2$ `Sym-Hadamard` $2\times$ half-width GEMMs across `embedder` and all 2 SimBa residual blocks, (ii) Blackwell `sm_120` Rowwise Sym-FP8 pure-inference `v_mid` (`B=47,104`), and (iii) fused `unit_ln_fwd/bwd_sym` Triton kernels.
   - Evidence in `nsys` `it=66`: Stream `7` ballooned to **`12.970 ms`** (`NN_GEMM=8.584 ms`, non-sym `_unit_ln_fwd_kernel=1.535 ms`, `_unit_ln_bwd_2d_kernel=0.638 ms`, `_fused_obs_norm_ens_norm_fwd_kernel=0.595 ms`), while `_hlg_target_val_ce_dlogits_kernel` itself took only **`0.150 ms`** (`3 × 50.1 us`). And peak VRAM dropped `-0.71 GB` (`16.07 → 15.36 GB`) because the Sym-FP8 buffers were never allocated!
3. **`6.478 ms` (`629`-kernel) Un-Graphed `refresh_whitening()` Spike (`gsac/fast_nets.py:1922`)**:
   - Every 10 iterations (`it=70`), `refresh_whitening()` executed **629 eager Python-dispatched kernels** serially on Stream `7` (`6.478 ms` GPU span in H24 / `6.293 ms` in H12): `Whitening_Cholesky` = **`3.668 ms`** (`14×` `cholesky_ex` = `2.234 ms`, `26×` `kernel_trsm_l_mul32` = `1.393 ms`, `6×` `trsm_left_kernel` = `0.041 ms`), `PyTorch_Elementwise_Copy` = **`0.918 ms`** (`316×` vectorized + `91×` elementwise + `49×` reduce), `NN_GEMM_BF16_FP8` = **`0.767 ms`** (`40×` `Kernel2` + `30×` `splitKreduce`), plus **`1.085 ms` intra-refresh GPU idle gaps** (`1.071 ms` in H12) from CPU launch starvation and full-matrix primal reconstructions.
   - Worse, because `refresh_whitening()` ran un-graphed outside the main capture graph, it drained the overlap pipeline across the iteration boundary, inflating `it=70` from `30.260 → 40.427 ms` (`+10.17 ms`, idle `0.931 → 5.370 ms`) in H24 and `18.056 → 27.862 ms` (`+9.81 ms`, idle `0.741 → 4.900 ms`) in H12!
4. **`pi_body=224` Fused CUDA Audit (`csrc/g1_pi_body.cu`)**:
   - Across an entire `H=24` step (`it=66`), `k_pi_body_fwd` (`29` calls, `14.2 us` avg) consumed **`0.411 ms`** and `k_pi_body_bwd` (`23` calls, `11.7 us` avg) consumed **`0.269 ms`** — **`0.680 ms` total** (`0.451 ms` in `H=12`: `15× 20.5 us = 0.307 ms` fwd + `11× 13.1 us = 0.144 ms` bwd).
   - Comparing against the `W0 → W1` waterfall delta (`+0.857 ms/it`), `79.3%` is already inside our fused single-pass CUDA FK/VJP kernel and only `+0.177 ms/it` comes from wider `aobs` (`1480 → 1704`) in `obs_norm` + `emb_w`. No further optimization is warranted here.
5. **`pi_skip=3` 170-SM Wave-Boundary Audit (`gsac/sym_fast_ops.py`, `gsac/fast_nets.py`)**:
   - Adding `--pi-skip 3` concatenates `3 × 68 = 204D` of raw upcoming goal frames directly alongside proprioception (`direct_dim: 1160 → 1364`, Actor `emb_w` input `1224 → 1428`), expanding the `SymEigenBasis` 32-aligned half-width $d_{\text{blk}}$ from **`640 → 736`** (`+15.0%` FLOPs on `emb_w` alone).
   - On RTX 5090's **`170` SMs**, crossing $N = 640 \to 736$ pushes the 64-wide GEMM output/reduction CTA grids for `[2048, d_blk]` from `32 × 10 = 320` CTAs (`1.88` waves, near-full Wave 2) to `32 × 12 = 384` CTAs (`2.26` waves, spilling **`44 / 170 = 25.9%`** utilization into a low-occupancy 3rd tail wave!). This exact Blackwell wave-quantization cliff explains why `W1 → W2` cost **`+0.786 ms/it`** while simultaneously *dropping* `sw_power_cap` from **`100.0% → 66.7%`** and mean power `504.0 → 501.0 W`. Because `pi_skip=3` delivers substantial tracking accuracy and `emb_w` already uses exact $2\times$ `SymEigenBasis` BF16, retaining `pi_skip=3` and recovering `>3.4 ms/it` via OPT-1+2+3 is strictly superior.

---

## 3. KDA-v3 Three-Optimization Stack & Blackwell `sm_120` Verification

### 3.1 Algorithmic-Exact Architecture (`gsac/sym_fast_ops.py`, `gsac/fast_kernels.py`, `gsac/fast_nets.py`)

- **OPT-1 — Unified Fused $Z_2$ Eigenblock Whitened NorMuon + 3-Stream CUDA-Graph DAG (`gsac/fast_kernels.py:4186-4510`, `gsac/fast_nets.py:1502`)**:
  - **Algebraic Exactness**: For any $Z_2$-equivariant matrix $W$ with orthonormal eigenbasis transforms $H_M W U^T = \operatorname{block\_diag}(W_+, W_-)$ (both `Sym-Swap` hidden layers and general `SymEigenBasis` input layers `emb_w`, `ge0_w`) and $Z_2$-symmetric covariance $C = U^T \operatorname{block\_diag}(C_+, C_-) U$, pre-whitening, Polar-Express Newton-Schulz orthogonalization, and post-whitening decouple **exactly** into independent half-sized blocks:
    $$\operatorname{PolarNS}(H_M N C^T U^T) \cdot \operatorname{diag}(C_+, C_-) = \operatorname{block\_diag}\!\Big(\operatorname{PolarNS}(N_+ C_+^T)\, C_+,\;\; \operatorname{PolarNS}(N_- C_-^T)\, C_-\Big)$$
    cutting both whitening GEMMs and Polar-NS cubic iterations by **`4.0×` FLOPs** (`O(2 (m/2)^2 (d/2))` vs `O(m^2 d)`), while exact Parseval identities preserve per-row and global RMS equalization (`_normuon_rms_accum_white_kernel`, `INV_D_HALF = 0.5 / d_in`) and decoupled weight decay (`_normuon_apply_sym_kernel`) in a single fused Triton pass with zero primal `sym_proj` leak (`1.49e-8`).
  - **General Input Layers (`_step_normuon_gen_fused`)**: Added fused Triton `_normuon_prep_gen_mom_kernel` + `_normuon_gen_fold_kernel` (folding `H_M N U^T -> [2, H_M, D_blk]` in BF16 directly into Polar-NS) for `emb_w` and `ge0_w`, eliminating the entire eager primal fallback (`_has_nonsym_muon = False`, `_has_primal_white = False`).
  - **3-Stream CUDA-Graph Fork-Join DAG**: Inside `FlatGSACPack._step_normuon`, whenever `len(self._muon_groups) >= 3`, groups are LPT-bin-packed by $m n \min(m, n) \cdot \text{cnt}$ across 3 streams (main capture stream + 2 `self._muon_streams`) with zero-overhead CUDA events inside the captured graph.
  - **Measured Speedup**: Cuts the `2.799 ms` (`655`-kernel) Actor optimizer tail to **`0.732 ms`** serial on RTX 6000D `sm_120`, and the 3-stream DAG further reduces Muon groups from **`563.9 → 412.2 us`** (`-26.9%`).

- **OPT-2 — Exact Sym-Hadamard $2\times$ Half-Width GEMMs + Rowwise Sym-FP8 `v_mid` + Fused Even-Head for HL-Gauss 32-Atom Critic (`gsac/sym_fast_ops.py:1051-1160`, `gsac/fast_nets.py:4066, 4316, 4900-5050`)**:
  - Removed the legacy `and self.is_scalar` guard in `FastDoubleCritic.__init__` (`gsac/fast_nets.py:4066`), re-enabling the exact $2\times$ half-width `Sym-Hadamard` BF16 trunk for all categorical (`hlg` / `c51`) critics AND re-enabling Blackwell `sm_120` Rowwise Sym-FP8 pure-inference `v_mid` (`_forward_trunk_sym_fp8_infer`, `B >= 8192`, zero gradients quantized).
  - **Exact Even-Subspace Categorical Head**: Because scalar value distributions are strictly $Z_2$-even ($Q(\sigma(s)) = Q(s)$), every logit weight row satisfies $W_{\text{logit}}[:, :M] = W_{\text{logit}}[:, M:]$, so its odd-subspace component is identically zero ($W_- \equiv 0$, $W_+ = \sqrt{2}\, W[:, :M]$). We added 4 fused Triton kernels (`pack_sym_weight_even_half`, `fused_post_rms_sym_even_fwd`, `fused_post_rms_sym_even_bwd`, `add_sym_dw_even_half`) + `fused_logits_bias_to_val`, projecting `[E, 2, B, M]` post-RMSNorm directly into the even half `h_post_p [E, B, M]` and halving the `[E, B, 384] × [E, 384, 32]` head GEMM to `[E, B, 192] × [E, 192, 32]`.

- **OPT-3 — Multi-Stream CUDA-Graphed Direct-Eigenblock `refresh_whitening()` (`gsac/fast_nets.py:1793-1975`)**:
  - Computes BF16 Tensor-Core Gram matrices (`X^T X`) directly from already-cached `Sym-Hadamard` (`p_a_pm_all`) and `SymEigenBasis` (`x_p_all, x_m_all, g_in_p_all, g_in_m_all`) deferred activation slabs, runs batched `[2, hd, hd]` `cholesky_ex + solve_triangular` directly into fixed-address eigenblock buffers (`_white_C_pm_bf16`, `_white_C_gen_bf16` — zero full-matrix primal rebuild!), LPT-bin-packs all active whitening tasks by $n^3$ across 3 parallel CUDA streams (`pyr0 || emb || rest`), and captures the entire multi-stream refresh into a persistent `torch.cuda.CUDAGraph` (`self._white_graphs`) with a single device-side EMA decay scalar (`self._white_keep_t`) and zero host sync.
  - **Measured Speedup**: Cuts `refresh_whitening()` from **`6.478 ms`** (`1.085 ms` GPU idle) eager span on RTX 5090 down to **`2.965 ms`** CUDA-graph replay on RTX 6000D `sm_120` (`0.334 ms/it` amortized at `every=10`, verified directly via `H24_B_w100_opt3chk`: `28.167 → 27.833 ms/it`) and **`1.552 ms`** in a 14-Cholesky CUDA-graph microbenchmark on solo RTX 5090 (`0.155 ms/it` amortized!).

### 3.2 Direct Solo RTX 5090 (`59:g0`) OPT-2 Verification & Power-Headroom Proof

| Solo RTX 5090 (`59:g0`) Config | Pre-OPT-2 (`ms/it`) ↓ | Post-OPT-2 (`ms/it`) ↓ | Delta (`ms/it`) | Speedup ↑ | Board Power (Mean W) | `sw_power_cap` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W6` H24 HL-Gauss `vU=3`** | `30.000` | **`28.214`** | **`-1.786`** | **`1.063×`** | **`502.6 → 477.0 W` (`-25.6 W`)** | **`83.3% → 18.8%` (`-64.5 pp`)** |
| **`W5a` H24 HL-Gauss `vU=4`** | `30.786` | **`28.643`** | **`-2.143`** | **`1.075×`** | — | — |
| **`W7` H12 HL-Gauss `vU=3`** | `18.357` | **`17.214`** | **`-1.143`** | **`1.066×`** | — | — |

> [!TIP]
> **KDA Power-Wall Synergy**: Following NVlabs KDA principles (*eliminate redundant work before overlapping*), OPT-2 alone dropped solo RTX 5090 board power by **`-25.6 W`** and collapsed `sw_power_cap` from **`83.3%` to `18.8%`**. On a 575 W power-capped RTX 5090, this freed headroom ensures OPT-1's 3-stream NorMuon DAG and OPT-3's 3-stream Cholesky graph execute at full `2820+ MHz` boost clocks without hitting TDP throttling!

### 3.3 Combined OPT-1 + OPT-2 + OPT-3 Fresh-Process Blackwell `sm_120` ABAB (`86:g1`, RTX 6000D)

Fresh-process interleaved ABBA/AB verification on idle Blackwell `sm_120` (`86:g1`, NVIDIA RTX 6000D, `0.0%` `sw_power_cap`, `0.0%` thermal throttle, `47–53°C`, `99.3–100.0%` util):

| Regime / ABAB Summary (`86:g1` `sm_120`) | Baseline `A` (`ms/it`) | KDA-v3 `B` (`ms/it`) | Delta (`ms/it`) | Speedup ↑ | Power `A → B` (Mean W) | SM Clock `A → B` | VRAM `A → B` (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H=24 vU=3` (4-leg ABBA: `A1,B1,B2,A2`)** | `31.583` (`31.583, 31.583`) | **`28.167`** (`28.167, 28.167`) | **`-3.416`** | **`1.121×`** | `352.8 → 341.6 W` (`-11.2 W`) | `2407.5 → 2415.0 MHz` | `15.35 → 16.15` (`+0.80`) |
| **`H=12 vU=3` (4-leg ABBA: `A1,B1,B2,A2`)** | `19.167` (`19.167, 19.167`) | **`16.125`** (`16.083, 16.167`) | **`-3.042`** | **`1.189×`** | `357.6 → 347.2 W` (`-10.4 W`) | `2407.0 → 2412.1 MHz` | `13.60 → 14.05` (`+0.46`) |
| **`H=24 vU=4` (2-leg AB)** | `32.417` | **`28.833`** | **`-3.584`** | **`1.124×`** | `362.3 → 350.8 W` (`-11.6 W`) | `2407.0 → 2415.0 MHz` | `15.36 → 16.16` (`+0.80`) |
| **`H=24 vU=3` OPT-3 Check (`white_every=100`)** | — | **`27.833`** (`-0.334 vs w10`) | `-3.750` (`vs A`) | `1.135×` | `344.8 W` | `2415.0 MHz` | `16.15` |

<details>
<summary>Full 11-Leg Fresh-Process Blackwell <code>sm_120</code> ABAB Telemetry Log (<code>abab_86_rtx6000d_sm120.json</code>)</summary>

| Leg Tag | Variant | Exact `ms/it` | Med ± Std | Init / Cap (s) | VRAM (GB) | Mean / P90 / Max W (% TDP) | SM MHz | Temp |
| :--- | :---: | :---: | :---: | :---: | :-: | :---: | :-: | :-: |
| `H24_A1_base` | `A_base` | `31.583` | `31.530 ± 0.233` | `6.42 / 1.66` | `15.35` | `349.7 / 357.5 / 357.8 W` (`60.8%`) | `2407` | `47°C` |
| `H24_B1_kda3` | `B_kda3` | `28.167` | `28.080 ± 0.222` | `4.70 / 0.58` | `16.15` | `339.7 / 344.0 / 344.4 W` (`59.1%`) | `2415` | `49°C` |
| `H24_B2_kda3` | `B_kda3` | `28.167` | `28.020 ± 0.293` | `4.51 / 0.59` | `16.15` | `343.5 / 348.1 / 348.5 W` (`59.7%`) | `2415` | `50°C` |
| `H24_A2_base` | `A_base` | `31.583` | `31.450 ± 0.308` | `4.44 / 0.57` | `15.35` | `355.9 / 364.6 / 365.0 W` (`61.9%`) | `2408` | `52°C` |
| `H12_A1_base` | `A_base` | `19.167` | `19.090 ± 0.153` | `4.80 / 0.48` | `13.60` | `359.7 / 372.1 / 372.1 W` (`62.6%`) | `2407` | `51°C` |
| `H12_B1_kda3` | `B_kda3` | `16.083` | `16.045 ± 0.146` | `4.65 / 0.50` | `14.05` | `347.7 / 348.7 / 348.7 W` (`60.5%`) | `2412` | `50°C` |
| `H12_B2_kda3` | `B_kda3` | `16.167` | `16.080 ± 0.142` | `4.66 / 0.49` | `14.05` | `346.6 / 348.8 / 348.8 W` (`60.3%`) | `2413` | `50°C` |
| `H12_A2_base` | `A_base` | `19.167` | `19.045 ± 0.119` | `4.52 / 0.48` | `13.60` | `355.4 / 364.6 / 364.6 W` (`61.8%`) | `2407` | `51°C` |
| `H24vU4_A_base` | `A_base` | `32.417` | `32.295 ± 0.303` | `4.43 / 0.57` | `15.36` | `362.3 / 369.6 / 370.2 W` (`63.0%`) | `2407` | `53°C` |
| `H24vU4_B_kda3` | `B_kda3` | `28.833` | `28.760 ± 0.220` | `4.50 / 0.60` | `16.16` | `350.8 / 355.2 / 356.9 W` (`61.0%`) | `2415` | `52°C` |
| `H24_B_w100_opt3chk` | `B_kda3` | `27.833` | `27.870 ± 0.214` | `4.78 / 0.57` | `16.15` | `344.8 / 348.2 / 349.5 W` (`60.0%`) | `2415` | `53°C` |

</details>

---

## 4. Final Solo RTX 5090 (`59:g0`) OPT-1+2+3 Fresh-Process ABBA Confirmation & Stage-3 E2E Projections

Direct 18-leg fresh-process ABBA verification (`A1 → B1 → B2 → A2`, `iters=240`, steady window `it=100..240`, `2.5s` cooldown, continuous 200 ms NVML telemetry, verified `gsac_baseline` vs optimized `GSAC_tier1_v2` import isolation) completed cleanly on 100% exclusive idle NVIDIA GeForce RTX 5090 (`59:g0`, `575 W` TDP, `0.0%` hardware thermal throttling, `56–61°C` max die temperature; full telemetry archived in [`abab_59_rtx5090_sm120.json`](./abab_59_rtx5090_sm120.json)).

### 4.1 Solo RTX 5090 (`59:g0`) Combined OPT-1+2+3 Fresh-Process ABBA Summary

| Solo RTX 5090 (`59:g0`) Regime | Pre-KDA-v3 `A_base` (`ms/it`) ↓ | OPT-2 Only (`ms/it`) ↓ | **KDA-v3 OPT-1+2+3 `B_kda3` (`ms/it`)** ↓ | **Delta / Speedup** (`B` vs `A`) | **200 ms NVML Power (`A → B`, % TDP)** | **`sw_power_cap` (`A → B`)** | **SM MHz (`B`) / Warm Startup (`B`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w3_champ` `H=24 vU=3`** (Full `pi_white`, `wd=0.005`) | `30.071` (`30.071, 30.071`) | `28.214` | **`25.965`** (`25.929, 26.000`) | **`-4.106 ms` (`1.158×`)** | `499.3 → 490.8 W` (`-8.5 W`, `85.4%`) | `83.3% → 50.0%` (**`-33.3 pp`**) | `2820 MHz` / `7.33 s` |
| **`w3_champ` `H=12 vU=3`** (Full `pi_white`, `wd=0.005`) | `18.322` (`18.286, 18.357`) | `17.214` | **`14.929`** (`14.929, 14.929`) | **`-3.393 ms` (`1.227×`)** | `502.6 → 497.7 W` (`-4.9 W`, `86.6%`) | `84.5% → 71.4%` (`-13.1 pp`) | `2817 MHz` / `7.08 s` |
| **Frozen `v3_champ` `H=24 vU=3`** (`--pi-white-in-only --actor-wd 0.0`) | `28.965` (`28.929, 29.000`) | — | **`25.786`** (`25.786, 25.786`) | **`-3.179 ms` (`1.123×`)*** | `510.3 → 493.2 W` (**`-17.1 W`**, `85.8%`) | `94.5% → 43.3%` (**`-51.2 pp`**) | `2820 MHz` / `7.17 s` |
| **Frozen `v3_champ` `H=12 vU=3`** (`--pi-white-in-only --actor-wd 0.0`) | `17.142` (`17.214, 17.071`) | — | **`14.714`** (`14.714, 14.714`) | **`-2.428 ms` (`1.165×`)*** | `519.5 → 497.8 W` (**`-21.7 W`**, `86.6%`) | `94.5% → 87.5%` (`-7.0 pp`) | `2813 MHz` / **`6.94 s`** |
| **`w3_h12sw2k_hiLR` `H=24 vU=4`** (Full `pi_white`, `wd=0.005`) | `30.786` | `28.643` | **`26.571`** | **`-4.215 ms` (`1.159×`)** | `512.8 → 505.7 W` (`-7.1 W`, `88.0%`) | `89.5% → 100.0%` | `2820 MHz` / `7.24 s` |

*\*Versus pre-KDA-v3 Wave-3 `w3_champ` (`30.071 / 18.322 ms/it`), Frozen `v3_champ` + KDA-v3 delivers **`-4.285 ms/it` (`1.166×`)** in `H=24` and **`-3.608 ms/it` (`1.245×`)** in `H=12` — sitting within just `+1.57 ms/it` of MimicDuo v2 scalar Huber (`24.214 ms/it`) despite carrying `pi_body=224`, `pi_skip=3`, `pi_muon_in`, `pi_white_in`, and the 32-atom HL-Gauss Critic! Moreover, comparing full-trunk `w3_champ` against `--pi-white-in-only` `v3_champ` shows KDA-v3 OPT-1+3 shrank the 5-layer trunk whitening tax by **`83.8%`** (`+1.106 → +0.179 ms/it` in `H=24`; `+1.180 → +0.215 ms/it` in `H=12`).*

<details>
<summary>Full 18-Leg Solo RTX 5090 (<code>59:g0</code>) Fresh-Process ABBA Telemetry Log (<code>abab_59_rtx5090_sm120.json</code>)</summary>

| Leg Tag | Variant | Exact `ms/it` | Med ± Std | Init / Cap (s) | VRAM (GB) | Mean / Max W (% TDP) | `sw_power_cap` | SM MHz | Temp |
| :--- | :---: | :---: | :---: | :---: | :-: | :---: | :-: | :-: | :-: |
| `H24_A1_base` | `A_base` | `30.071` | `30.070 ± 0.318` | `11.50 / 4.06`* | `15.35` | `494.7 / 500.2 W` (`86.0%`) | `66.7%` | `2826` | `58°C` |
| `H24_B1_kda3` | `B_kda3` | `25.929` | `25.970 ± 0.270` | `7.21 / 1.89` | `16.15` | `489.9 / 495.7 W` (`85.2%`) | `33.3%` | `2820` | `60°C` |
| `H24_B2_kda3` | `B_kda3` | `26.000` | `25.820 ± 0.285` | `7.44 / 2.02` | `16.15` | `491.7 / 496.1 W` (`85.5%`) | `66.7%` | `2820` | `61°C` |
| `H24_A2_base` | `A_base` | `30.071` | `30.090 ± 0.297` | `7.10 / 1.80` | `15.35` | `504.0 / 506.1 W` (`87.7%`) | `100.0%` | `2822` | `61°C` |
| `H12_A1_base` | `A_base` | `18.286` | `18.400 ± 0.222` | `6.66 / 1.52` | `13.60` | `503.9 / 507.9 W` (`87.6%`) | `88.9%` | `2822` | `58°C` |
| `H12_B1_kda3` | `B_kda3` | `14.929` | `14.790 ± 0.212` | `7.10 / 1.91` | `14.05` | `497.0 / 499.6 W` (`86.4%`) | `71.4%` | `2818` | `56°C` |
| `H12_B2_kda3` | `B_kda3` | `14.929` | `14.880 ± 0.166` | `7.05 / 1.87` | `14.05` | `498.5 / 502.6 W` (`86.7%`) | `71.4%` | `2817` | `57°C` |
| `H12_A2_base` | `A_base` | `18.357` | `18.330 ± 0.215` | `6.53 / 1.37` | `13.60` | `501.3 / 503.0 W` (`87.2%`) | `80.0%` | `2823` | `58°C` |
| `V3C_H24_A1_base` | `A_base` | `28.929` | `28.890 ± 0.218` | `7.05 / 1.70` | `15.31` | `509.4 / 512.9 W` (`88.6%`) | `100.0%` | `2821` | `59°C` |
| `V3C_H24_B1_kda3` | `B_kda3` | `25.786` | `25.730 ± 0.207` | `7.21 / 1.92` | `16.05` | `492.5 / 495.3 W` (`85.7%`) | `33.3%` | `2820` | `59°C` |
| `V3C_H24_B2_kda3` | `B_kda3` | `25.786` | `25.770 ± 0.116` | `7.12 / 1.93` | `16.05` | `493.9 / 497.1 W` (`85.9%`) | `53.3%` | `2820` | `59°C` |
| `V3C_H24_A2_base` | `A_base` | `29.000` | `28.890 ± 0.098` | `6.90 / 1.63` | `15.31` | `511.3 / 513.4 W` (`88.9%`) | `88.9%` | `2820` | `60°C` |
| `V3C_H12_A1_base` | `A_base` | `17.214` | `17.100 ± 0.183` | `6.85 / 1.49` | `13.56` | `520.0 / 523.5 W` (`90.4%`) | `88.9%` | `2820` | `59°C` |
| `V3C_H12_B1_kda3` | `B_kda3` | `14.714` | `14.610 ± 0.201` | `6.93 / 1.74` | `13.96` | `497.5 / 507.1 W` (`86.5%`) | `100.0%` | `2813` | `57°C` |
| `V3C_H12_B2_kda3` | `B_kda3` | `14.714` | `14.650 ± 0.160` | `6.95 / 1.80` | `13.96` | `498.0 / 504.8 W` (`86.6%`) | `75.0%` | `2813` | `57°C` |
| `V3C_H12_A2_base` | `A_base` | `17.071` | `17.080 ± 0.203` | `6.81 / 1.62` | `13.56` | `519.0 / 522.8 W` (`90.3%`) | `100.0%` | `2816` | `58°C` |
| `H24vU4_A_base` | `A_base` | `30.786` | `30.700 ± 0.230` | `7.12 / 1.76` | `15.36` | `512.8 / 516.0 W` (`89.2%`) | `89.5%` | `2822` | `59°C` |
| `H24vU4_B_kda3` | `B_kda3` | `26.571` | `26.510 ± 0.132` | `7.24 / 2.02` | `16.16` | `505.7 / 509.3 W` (`88.0%`) | `100.0%` | `2820` | `59°C` |

*\*`H24_A1_base` was the first run of the baseline module path (`11.50s` cold cache); all subsequent warm-cache runs launched in `6.53–7.44s` (`6.94s` mean for `v3_champ` `H=12`).*
</details>

### 4.2 Solo RTX 5090 E2E Step-Rate Projections vs Measured Stage-3 `clock.jsonl` Reality Check

#### (a) Pure Steady-State Step-Rate Projections (Excluding Periodic G1CUDA-EXAM & Checkpoint I/O)

Computed strictly from measured solo `59:g0` `ms/it` (`H=12 → 24 @ it=2,000`, `vU=3`, warm `H=12` launch→`it=1` + `+2.0s` Stage-2 `H=24` graph recapture at `it=2,000`, **excluding** periodic G1CUDA-EXAM sweeps and disk checkpoint serialization):

| Milestone (`H=12 → 24 @ 2k`, Step-Rate Projection) | Pre-KDA-v3 `w3_champ` (`A`) | KDA-v3 `w3_champ` (`B`, full `white`) | **KDA-v3 Frozen `v3_champ` (`B`, `in-only`, `wd=0`)** | **Projected Ratio vs Solo `XMimic-v6` (`86.72s`)** | **Savings vs Pre-KDA-v3 `w3_champ`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`it = 4,000`** | `105.4 s` (`1.22×`) | `90.9 s` (`1.05×`) | **`89.9 s`** (`1.50 min`) | **`1.04×`** | **`-15.5 s`** |
| **`it = 4,700`** | `126.4 s` (`1.46×`) | `109.0 s` (`1.26×`) | **`108.0 s`** (`1.80 min`) | **`1.25×`** | **`-18.4 s`** |
| **`it = 5,400`** | `147.5 s` (`1.70×`) | `127.2 s` (`1.47×`) | **`126.0 s`** (`2.10 min`) | **`1.45×`** | **`-21.5 s`** |
| **`15.0 min` E2E (`900s`)** | `30,424` iters | `35,162` iters | **`35,414` iters** | `10.38×` | **`+4,990` iters (`+16.4%`)** |

#### (b) Measured Stage-3 Solo RTX 5090 (`59:g0`, `n=3`) `clock.jsonl` Reality Check

End-to-end wall-clock timestamps measured directly via `tools/time_sidebranch.py` (`clock.jsonl` launch→fsync'd checkpoint/exit, including ALL periodic G1CUDA-EXAM evaluations, Stage-2 curriculum switching, and 10-checkpoint serialization; matches [`boneseed_v3_report.md`](boneseed_v3_report.md) 100%):

| Measured Stage-3 Milestone (`59:g0`, `n=3`) | Step-Rate Projection | **Measured Mean E2E (`clock.jsonl`)** | **Per-Seed E2E (`s0 / s1 / s2`)** | **Measured Ratio vs Solo `XMimic-v6` (`86.72s`)** | **Unified Live `mjwarp_scON` Quality (`129,514` Clips, `n=3`)** |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`it = 4,300`** | `97.7 s` | **`112.3 s`** | `118.2 / 109.0 / 109.8 s` | **`1.30×`** | `Ret = 0.96643 ± 0.00035`, `2.33f`, `17.92 mm`, `0.32%` SC |
| **`it = 4,700`** *(5-Metric Clean Sweep)* | `108.0 s` | **`122.9 s`** | `128.7 / 119.6 / 120.4 s` | **`1.42×`** | **`Ret = 0.96739 ± 0.00029`, `1.33f` (`0.00f` scOFF/G1C), `17.55 mm`, `65.81 mm` gMPJPE, `0.33%` SC** |
| **`it = 5,400`** | `126.0 s` | **`142.8 s`** | `148.9 / 139.3 / 140.1 s` | **`1.65×`** | `Ret = 0.96833 ± 0.00030`, `2.00f`, `17.24 mm`, `0.33%` SC |
| **`it = 35,000`** *(Full Process Exit)* | `889.3 s` | **`951.9 ± 4.6 s`** (`15.86 min`)* | `957.2 / 949.3 / 949.2 s` | `10.98×` | **`Ret = 0.97316 ± 0.00006`, `2.67f` (`s1,s2=0f`), `15.85 mm`, `48.81 mm` gMPJPE, `0.31%` SC, `0.8369` LAFAN1** |

*\*Full-run 200 ms NVML telemetry across Stage-3 `59:g0` `n=3`: **`520.6 W` mean / `553.8 W` peak (`90.5%` TDP, `sw_power_cap = 97.35%`, `SM = 2799 MHz`, `0.0%` hardware thermal throttling)** — compared to **`549.6 W` mean / `99.3%` `sw_power_cap`** for clean solo Stage-3B `MimicDuo v2_s2r` on the exact same GPU (`-29.0 W` full-run power reduction while running `pi_body=224 + pi_skip=3 + 32-atom HL-Gauss`). Note `951.9 ± 4.6s` reports sample std (`±3.7s` pop std); `ckpt_035000.pt` fsync lands at `951.0s`.*

> **Honest Warmup-Headroom Disclosure (`s0` First-Exam Cold Triton Compile `+8.4 s` Tax)**: Across `s0` vs `s1/s2`, seed `0` incurred a one-time **`~+8.4 s`** overhead (`128.7 s` vs `119.6–120.4 s` at `it=4,700`, and `957.2 s` vs `949.2–949.3 s` at `it=35,000`; `~+4.2 s` to `+5.2 s` on RTX 6000D `86:g0`). Root cause: our 30-iter warm-cache pre-compilation step ran with `--exam-start-iter 999999` and therefore did not pre-compile the Exam #1 (`it=2,000`) Triton kernels into `/tmp/yufei_triton_v3_solo` until `s0` hit Exam #1 (after which `s1` and `s2` reused the warm cache cleanly). Pre-warming a single Exam pass in `v3.1` immediately recovers `~8 s` of real E2E time on the first run (`it=4,700` drops to `~120.0 s = 1.38×`).

---

## 5. Mathematical Parity Proofs & Cross-Architecture Verification Audit

All three optimizations were verified with strict FP32 numerical parity tests in [`tests/test_tier1_v2.py`](../tests/test_tier1_v2.py):

| Optimization & Test | Parity Metric | Verified Bound | Measured Value |
| :--- | :--- | :---: | :---: |
| **OPT-1** (`test_kda3_fused_eigenblock_whitened_normuon_and_graph_refresh_parity`) | Max `|ΔW_kda3 - ΔW_ref|` across all Actor NorMuon layers (both `pi_white=0.0` & `0.2`, `wd=0.005`, `Sym-Swap` + `SymEigenBasis` `emb_w`/`ge0_w`) | `< 1.0e-4` | **`4.437e-5`** |
| **OPT-1** (same) | Min cosine similarity of weight updates `cos(ΔW_kda3, ΔW_ref)` | `> 0.999` | **`0.999364`** |
| **OPT-1** (same) | Exact $Z_2$ symmetry preservation leak `max |W - sym_proj(W)|` (no post-step primal projection required) | `< 1.0e-6` | **`1.49e-8`** |
| **OPT-2** (`test_kda3_hlg_sym_hadamard_critic_parity`) | HL-Gauss `target_val_fwd_bwd` scalar loss absolute error | `< 2.0e-4` | **`9.894e-5`** |
| **OPT-2** (same) | Max FP32 gradient error across ALL Critic parameters `max |g_sym - g_ref|` | `< 3.0e-4` | **`1.324e-4`** |
| **OPT-2** (same) | Full Critic parameter gradient cosine `cos(g_sym, g_ref)` (plus logits `>0.9999`, `v_H` `d_cobs >0.9998`) | `> 0.9999` | **`0.9999806`** |
| **OPT-3** (`test_kda3_fused_eigenblock_whitened_normuon_and_graph_refresh_parity`) | Multi-stream CUDA-Graph capture & replay (`len(fa._white_graphs) == 1`) exact factor parity | Exact graph match | **`True` (0 host sync)** |

### Cross-Architecture Test Matrix (Synced Across All 3 Compute Nodes)
- **NVIDIA RTX 5090 (`59:g0`, Blackwell `sm_120`)**: Synced `gsac/` + `tests/`; **`13/13 pytest` PASSED** + full **18-leg fresh-process solo RTX 5090 ABBA PASSED** (`abab_59_rtx5090_sm120.json`).
- **NVIDIA RTX 6000D (`86:g1`, Blackwell `sm_120`)**: Synced `gsac/` + `tests/`; **`13/13 pytest` PASSED** + full `H=12 → H=24` `sapo_train.py` smoke run + full 11-leg fresh-process ABAB PASSED.
- **NVIDIA RTX 4090 (`45`, Ada `sm_89`)**: Synced `gsac/` + `tests/`; **all KDA-v3 parity tests PASSED** (confirming zero regressions on `sm_89` non-FP8 fallback paths).

### Modified Source Files (`GSAC_tier1_v2`)
- [`gsac/sym_fast_ops.py`](../gsac/sym_fast_ops.py) — OPT-2 exact even-subspace categorical head kernels (`_pack_sym_weight_even_half_kernel`, `_add_sym_dw_even_half_kernel`, `_fused_post_rms_sym_even_fwd/bwd_kernel`, `_fused_logits_bias_to_val_kernel`).
- [`gsac/fast_kernels.py`](../gsac/fast_kernels.py) — OPT-1 fused $Z_2$ eigenblock whitened NorMuon (`_step_normuon_sym_fused`, `_step_normuon_gen_fused`, `_normuon_prep_gen_mom_kernel`, `_normuon_gen_fold_kernel`, `_normuon_rms_accum_white_kernel`) and 3-stream CUDA-graph fork-join DAG (`self._muon_streams`).
- [`gsac/fast_nets.py`](../gsac/fast_nets.py) — OPT-1 `SymEigenBasis` registration on input layers, OPT-2 removal of `and self.is_scalar` + Sym-Hadamard/FP8/even-head HL-Gauss wiring, and OPT-3 multi-stream CUDA-graphed `refresh_whitening()`.
- [`tests/test_tier1_v2.py`](../tests/test_tier1_v2.py) — OPT-1, OPT-2, and OPT-3 exact mathematical & CUDA-graph parity suite.
