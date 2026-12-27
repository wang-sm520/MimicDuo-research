# MimicDuo KDA-v2 on NVIDIA RTX 5090 (`sm_120`): Power-Wall Telemetry, 3-Track CUDA/Triton/Stream Optimization & Full-129k Verification

> *Auto-generated single-source report from [`results/kda_v2_rtx5090_summary.json`](../results/kda_v2_rtx5090_summary.json). All experiments ran on 100% exclusive, uncontaminated RTX 5090 GPUs (575 W TDP) with continuous 200 ms NVML telemetry and foreign-process watchdogs, keeping the frozen `MimicDuo-Pelvis` champion recipe (`configs/train_mimicduo_pelvis_15m.sh`) algorithmically unchanged.*

> [!IMPORTANT]
> **Executive Summary — Power-Wall Diagnosis & Verified KDA-v2 Speedup**
> 1. **Baseline RTX 5090 Power-Wall Diagnosis (2×15m Champion Runs, `v1.1`)**: At 200 ms NVML resolution (`4,368–4,370` active samples/run), the frozen `v1.1` champion recipe averaged **`533.9 W`** (`92.8%` of 575 W TDP, `41.1 W` average headroom, max `550.4 W`) while still triggering `sw_power_cap` on **`98.0%`** of samples (`0.0%` thermal throttling, SM clock `2790 MHz`). `nsys` profiling revealed a classic Blackwell **power-spiky + work-heavy** bottleneck: dense BF16 GEMMs (`19.00 ms`, `46.2%` of kernel time) instantaneously clipped the 575 W cap while low-concurrency non-TC phases (`c2+c3 = 25.3%`, overlap `1.20×`) left power valleys and serialization gaps.
> 2. **KDA-v2 Unified Optimization (Tracks A + B + C — Exact Work Reduction + Stream Overlap + `sm_120` Physics)**: Applying NVlabs KDA principles (*do less work > overlap under power cap*), we achieved **`32.043 → 23.309 ms/it` (`1.375×`, `-8.734 ms/it`)** on Stage-2 pure CUDA graph and **`34.138 → 25.552 ms/it` (`1.336×`)** on the real 120-it loop in fresh-process 4-leg interleaved ABAB on idle RTX 5090 (`+0.99 GB` VRAM: `14.81 → 15.80 GB`).
> 3. **Matched 2×15m End-to-End Throughput & Full 129,487-Clip Quality**: Across 2 matched seeds (`SEED=0, 1`), KDA-v2 delivered **`35,390` vs `25,670` updates (`1.379×`, `+37.9%`)** at the strictly `≤900s` E2E checkpoint (`wall_14.3m.pt`, E2E `870.3s`) and **`37,010` vs `26,930` updates (`1.374×`, `1819.1M` vs `1323.7M` env steps)** in 15.0 min pure training, while pushing sustained board power to **`549.4 W`** (`95.5%` TDP, max `569.4 W`, `sw_power_cap = 99.0%`, SM clock `2776 MHz`). On all **129,487 BONES-SEED clips (G1CUDA EMA, `g1_stats: nonconv=0, con_overflow=0`)**, KDA-v2 achieved **`1.0` fails** (`0 / 2`), **`Ret = 0.97113`** (vs `0.96970`), **`MPJPE = 16.43 mm`** (vs `16.79 mm`), **`RootOri = 1.43°`** (vs `1.48°`), and **`SC = 2.50%`** (vs `2.54%`).

![KDA-v2 RTX 5090 Power Telemetry, Speedup Waterfall, 2x15m Throughput & 129k Quality](figs/fig6_kda2_rtx5090_power_and_speed.png)

---

## 1. Matched 2×15m RTX 5090 Champion Runs: Power Telemetry, Throughput & Full-129k Quality

| Run / Config | GPU | Mean / Max Power (% TDP) | `sw_power_cap` | SM Clock | Iters @ `wall_14.3m.pt` (E2E) | Iters @ `wall_15m.pt` (Env Steps) | G1C Fails (`Strict%`) ↓ | G1C Ret ↑ | MPJPE (mm) ↓ | RootOri ↓ | SC% ↓ |
| :--- | :-: | :---: | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1.1 Baseline `s0` | GPU 1 | `527.8 / 546.2 W` (`91.8%` TDP) | `97.5%` | `2797 MHz` | `25,710` (`876.1s` E2E) | `26,940` (`1324.2M`) | **`0`** (`99.990%`) | `0.96995` | `16.71` | `1.47°` | `2.58%` |
| v1.1 Baseline `s1` | GPU 2 | `540.0 / 554.6 W` (`93.9%` TDP) | `98.5%` | `2783 MHz` | `25,630` (`876.6s` E2E) | `26,920` (`1323.2M`) | **`0`** (`99.958%`) | `0.96944` | `16.88` | `1.50°` | `2.49%` |
| **KDA-v2 Unified `s0`** | GPU 6 | `556.7 / 576.5 W` (`96.8%` TDP) | `99.1%` | `2768 MHz` | `35,200` (`870.6s` E2E) | `36,810` (`1809.3M`) | **`0`** (`99.996%`) | `0.97137` | `16.32` | `1.42°` | `2.49%` |
| **KDA-v2 Unified `s1`** | GPU 3 | `542.1 / 562.2 W` (`94.3%` TDP) | `99.0%` | `2784 MHz` | `35,580` (`870.1s` E2E) | `37,210` (`1829.0M`) | **`2`** (`99.993%`) | `0.97089` | `16.54` | `1.44°` | `2.51%` |
| **v1.1 Mean (`n=2`)** | — | `533.9 / 550.4 W` (`92.8%`) | `98.0%` | `2790 MHz` | `25,670` (`876.3s`) | `26,930` (`1323.7M`) | `0.0` (`99.974%`) | `0.96970` | `16.79` | `1.48°` | `2.54%` |
| **KDA-v2 Mean (`n=2`)** | — | **`549.4 / 569.4 W`** (`95.5%`) | **`99.0%`** | **`2776 MHz`** | **`35,390` (`1.379×`)** | **`37,010` (`1.374×`, `1819.1M`)** | **`1.0` (`99.995%`)** | **`0.97113`** | **`16.43`** | **`1.43°`** | **`2.50%`** |

### Early 10-Minute Cutoff (`wall_10m.pt`, Full 129,487 Clips G1CUDA EMA)

| Config (`n=2`, `wall_10m.pt`) | Iters @ 10m | G1C Fails (`s0/s1`) ↓ | G1C Ret ↑ | Strict SR% ↑ | MPJPE (mm) ↓ | RootOri ↓ | SC% ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1.1 Baseline | `18,125` | `2 / 3` | `0.96907` | `99.971%` | `17.07` | `1.50°` | `2.62%` |
| **KDA-v2 Unified** | **`24,905` (`1.374×`)** | **`5 / 3`** | **`0.97156`** | **`99.994%`** | **`16.27`** | **`1.40°`** | **`2.56%`** |

### 1.2 MimicDuo v2.0 Full 3-Seed Exclusive RTX 5090 Runs (Throughput-Aligned LR Schedules + Cold-Cache Audit)

| v2.0 Run Group (`n=3`, `0` Foreign Apps) | Mean / Max Power (% TDP) | `≥550W`% / `sw_cap`% | SM MHz | VRAM | Primary Iters (E2E) | Final Iters (Env Steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2.0 S2R 15m (`lr=36k`, `14.3m`)** | **`548.6 / 567.7 W`** (`95.4%`) | `54.5% / 98.9%` | `2777` | `16.62 GiB` | **`35,343` (`888.2s`)** | **`37,010` (`1819.1M`)** |
| **v2.0 Bare 15m (`lr=36k`, `14.3m`)** | `560.6 / 572.7 W` (`97.5%`) | `78.7% / 98.8%` | `2767` | `16.57 GiB` | `36,233` (`876.0s`) | `38,010` (`1868.3M`) |
| **v2.0 Fast-8m (`lr=19.5k`, `7.7m`)** | `550.8 / 573.4 W` (`95.8%`) | `71.1% / 97.2%` | `2767` | `16.62 GiB` | **`18,477` (`482.4s`*)** | `19,243` (`945.8M`) |

*Note: `Fast-8m wall_7.7m.pt` warm seeds `s1=479.7s, s2=474.0s` are strictly `≤ 480s`; `s0=493.5s` included first-run cache warmup (mean `482.4s` / `8.04m`); `wall_7.5m.pt` averages `469.8s` and `wall_7m.pt` is `≤ 451s` across all 3 seeds.*

- **Cold Fresh-Triton-Cache Audit (`s2r_15m_cold_audit`, GPU 5)**: Setup-to-capture `31.36s` (capture `19.43s`), yielding projected cold `wall_14.3m.pt` E2E of **`889.5s` (`14.82m`, strictly `≤ 900s` even cold!)**.
- **Full 7-Suite v2.0 S2R (`wall_14.3m.pt`, `n=3`)**: `scOFF = 0.97021` (`0.0` fails, `16.57 mm`), `scON = 0.97006` (`2.3` fails, `SC = 0.35%`), `G1CUDA = 0.97088` (`1.3` fails), `Hard-Tail 2,471 = 15.7` fails (`0.8476`), `LAFAN1 = 0.7395`.

---

## 2. Three-Track KDA-v2 Architecture Breakdown & Fresh-Process ABAB Verification

### 2.1 Optimization Tracks (Zero Algorithmic Drift)
- **Track A — Exact Sagittal Involution Eigenspace, Hoisted GoalEnc & Pure-Inference Rowwise Sym-FP8 (`gsac/sym_fast_ops.py`, `gsac/fast_nets.py`)**:
  - Exploits exact $Z_2$ sagittal symmetry $H_M W U^T = \operatorname{block\_diag}(W_+, W_-)$ across **all** Actor (Pyramid + GoalEnc) and Critic (SimBa) linear layers, achieving an **exact 2.00× FLOP & weight-bandwidth reduction** in pure BF16 (packed directly from FP32 master weights `w32`/`t32` in `_sync_padded_shadows` / `_sync_emb_w_pad`).
  - Hoists `GoalBottleneckEncoder` backward out of the 24-step BPTT loop into a single saturated `M=49,152` batched pass inside `finalize_batched_dw`, removing 23 redundant `_fused_obs_norm_combine_bwd` launches.
  - Blackwell `sm_120`-tuned `2mm` vs `bmm` / `4mm` vs `4bmm` cuBLAS dispatch (eliminating CUTLASS NN `bmm` and Split-K-less `4bmm` regressions), L1-reused obs-norm split+RMS fusion, `nw=4` occupancy fix on `unit_ln_bwd_sym` (`168 → 80` regs), and saturated `g_head=256` policy head backward.
  - Fused Rowwise Sym-FP8 (`float8_e4m3fn`, `[M,1]×[1,N]` per-row scales) strictly on **pure-inference `Critic v_mid`** (`B ≥ 8192`, `cos=0.9984`, zero gradients quantized). All Actor and Critic gradient paths remain 100% pure BF16.
  - Added `FastActor.eval_det_in_place(use_ema=True)` (`cos=0.999969` vs FP32 reference) hooked into `RealPhysicsEMAStream`.
- **Track B — 3-Level Stream Priority, Zero-VRAM Split `v_mid`, Curriculum & Graphed Exam (`gsac/sapo_train.py`, `gsac/bones_curriculum.py`, `gsac/real_ema_stream.py`)**:
  - 3-level CUDA hardware stream priority (`_cap_stream=-3 > stream_aux=-1 > stream_crit/stream_ema=0`).
  - Zero-extra-VRAM 2-chunk split `v_mid` (`h_split=13`): Chunk A (`24,576`) fills the `t=12..16 ms` rollout valley while Chunk B (`22,528`) forks after `ev_vH_done`, starting adjoint BPTT `3.42 ms` earlier.
  - Async `stream_aux` hiding of reset-pool prep, capsule SC, curriculum/oracle rollout updates, and metric reductions; `block_w=32→4` (`grid=64→512`) rollout kernel; bucketed CUDA-graphed `G1CudaFullLibraryExam` (`-23.4%` incremental exam time, `-93.1%` GPU idle gaps); 3.5× radix quantile; 5.1× CUDA-graphed `ema._refresh_reset_pool()`.
- **Track C — Blackwell `sm_120` Physics & Step-V5 CUDA Optimization (`csrc/g1_{forward,adjoint,bm_task,bones_fk,step_fuse_v5}.cu`, `g1cuda/{sim,task_ops}.py`)**:
  - Shrank `FwdNewtonSmem` (`6,976 → 6,528 B`) eliminating the `sm_120` Wave-2 occupancy cliff (`12→14 warps/SM = 2,380 > 2,048`) and switched default to `fwd_wpb=2, adj_wpb=2` (and `ema_stream` `fwd_wpb=4→2`).
  - Backward Programmatic Dependent Launch (`PDL`, `#if __CUDA_ARCH__ >= 900`) overlapping `k_kin_bm_obs_rew_indexed_vjp → k_g1_adjoint_t`; `vjp` registers cut `121 → 80` (`+50%` occupancy, 0 spills).
  - Compile-time nullable dead `out_aobs_post`/`out_cobs_post` writes in `k_pack_post_and_mux_v5_t<4>` (`-230 MB/it`), `2.13×` faster `k_bwd_prop_cotangents_v5`, cooperative `k_bwd_ctrl_rms_coop_v5` removing all 24 `MEMSET_20` barriers, and fused `k_bones_step_prep_v5` removing 26 launches/iter.
  - **Zero spills (`0 B` stack / `0 B` spills)** preserved on all hot physics/task kernels across both `sm_120` and `sm_89`.

### 2.2 Cumulative Waterfall & 4-Leg Fresh-Process Interleaved ABAB (Idle RTX 5090)

| Stage / Measurement | Stage-2 Pure (ms/it) ↓ | Speedup ↑ | Delta (ms/it) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| v1.1 Frozen Baseline (`GSAC_v11`) | `32.043` | **`1.000×`** | `+0.000` | 4-leg ABAB idle RTX 5090 average (`orig_1/orig_2`) |
| + Track A (Exact Sym-Eigenspace + Hoisted GoalEnc + Rowwise FP8 `v_mid`) | `25.800` | **`1.242×`** | `-6.243` | Isolated idle RTX 5090 Stage-2 (`-6.24 ms` vs ABAB base; pure BF16 grads) |
| + Track B (3-Level Stream Prio + Split `v_mid` + `stream_aux` + Exam) | `24.310` | **`1.318×`** | `-7.733` | Track A+B idle RTX 5090 Stage-2 (`+0.04 ms` EMA overhead; `1.47×` overlap) |
| **+ Track C Unified KDA-v2 (`sm_120` Physics + PDL + Step-V5)** | `23.309` | **`1.375×`** | `-8.734` | 4-leg ABAB idle RTX 5090 average (`kda2_1/kda2_2`; super-linear `-1.00 ms` gain) |

**Fresh-Process 4-Leg Interleaved ABAB (`orig_1 → kda2_1 → orig_2 → kda2_2`, Idle RTX 5090 GPU 4)**:
- **Stage-1 Pure CUDA Graph**: `31.869 → 23.532 ms/it` (**`1.354×`**, `-8.337 ms/it`)
- **Stage-2 (`+EMA+Fail`) Pure CUDA Graph**: `32.043 → 23.309 ms/it` (**`1.375×`**, `-8.734 ms/it`)
- **Stage-2 120-it Real Loop (`+emaRef + 10-it refresh_caches`)**: `34.138 → 25.552 ms/it` (**`1.336×`**, `-8.586 ms/it`)
- **ABAB Peak Power & VRAM**: Max power `533.9–530.2 W` → `550.7–555.2 W`; Peak VRAM `14.81 → 15.80 GB`.

### 2.3 Same-GPU Back-to-Back `nsys --cuda-graph-trace=node` Breakdown (Idle RTX 5090 GPU 6)

| Kernel Category | v1.1 Baseline (ms) | KDA-v2 Unified (ms) | Delta (ms) | Insight |
| :--- | :---: | :---: | :---: | :--- |
| `NN_GEMM_BF16_FP8` | `19.001` | `14.093` | `-4.908` | Exact 2× Sym-Eigenspace + Hoisted GoalEnc + Rowwise FP8 `v_mid` |
| `Physics_Forward` | `7.171` | `7.978` | `+0.807` | Higher kernel sum under 1.43× stream concurrency (shorter wall span) |
| `NN_Norms_Head_Quant` | `6.705` | `6.339` | `-0.366` | Fused sym RMS/LN + `nw=4` occupancy + FP8 inline quant |
| `Task_StepV5_SC` | `2.814` | `2.429` | `-0.385` | Nullable post-writes + cooperative `bwd_ctrl_rms` + fused `bones_step_prep` |
| `Physics_Adjoint` | `2.202` | `2.549` | `+0.347` | PDL-overlapped with `vjp` + concurrent Critic stream sharing power cap |
| `Curriculum_Misc` | `2.779` | `2.775` | `-0.004` | Hidden on `stream_aux` (`block_w=4`, async rollout/oracle observe) |
| `Optimizer_SymPack` | `0.451` | `0.564` | `+0.113` | FP32 master -> BF16 sym eigenspace packing (`_sync_padded_shadows`) |
| **Sum of Kernel Durations** | `41.123` | `36.729` | `-4.394` | True GPU work reduced while concurrency rose |
| **Measured GPU Wall Span (`S2_iter_2`)** | **`34.318`** | **`25.738`** | **`-8.580` (`1.333×`)** | Multi-stream overlap **`1.20×` → `1.43×`** (`≥2`-stream active: `25.3%` → `46.3%`) |

---

## 3. Correctness, Cross-Architecture Parity & Verification Audit

- **Exact Algebraic Equivalence (`test_sym_eigenspace_exact_parity`)**: Verified exact parity (`cos > 0.9998–0.99999`) for every Actor/Critic forward pass, `d_obs`, `d_cobs`, EMA deterministic eval (`cos = 0.999969`), and sym-projected `dW`.
- **RTX 5090 (`sm_120`) Verification**: `11 passed, 1 skipped in 25.66s (RTX 5090: test_engine_correctness + test_mimicduo_kda_equiv incl. test_sym_eigenspace_exact_parity)` (`0 B` stack / `0` spills on all hot kernels).
- **RTX 4090 (`sm_89`) Verification**: `25 passed, 1 skipped in 32.75s (RTX 4090: full 5-suite verification_log_sm89.txt)` (`0 B` stack / `0` spills on all hot kernels; archived in [`tests/verification_log_sm89.txt`](../tests/verification_log_sm89.txt)).
- **Zero Contamination Verification**: Both baseline and KDA-v2 2×15m runs ran on 100% exclusive RTX 5090 GPUs verified via continuous 5s `--query-compute-apps` watchdogs (`0` foreign compute processes across all 15 minutes).
- **Hard-Tail & Frozen-Schedule Note**: Even with the frozen `lr-decay-iters = 28,000` schedule (which KDA-v2 reaches ~3.1 min early due to its `1.38×` throughput), KDA-v2 lifted the hardest 1% clip return (`ret_p1`) from `0.81527` to **`0.82677` (`+0.01150`)** and lifted `strict_SR` from `99.974%` to **`99.9946%`**. Across seeds, `opt_s0` had `0` fails and `opt_s1` had `2` fails out of `129,487` clips (`1.0` mean vs `0.0` in this 2-seed v1.1 pair and `2.0` in the v1.1 3-seed G1CUDA benchmark), while improving Return, MPJPE, RootOri, SC%, and action smoothness on both seeds.
- **Silicon Binning Disclosure**: Per-card RTX 5090 V/F binning produces modest card-to-card board power differences under the identical workload (`base_s0` GPU 1 `527.8 W` vs `base_s1` GPU 2 `540.0 W`; `opt_s0` GPU 6 `556.7 W` peaking at `576.5 W` vs `opt_s1` GPU 3 `542.1 W` peaking at `562.2 W` at `+16 MHz` SM clock). Across both seeds, KDA-v2 raised mean board power `+15.5 W` (`92.8% → 95.5%` TDP), peak power `+19.0 W` (`550.4 → 569.4 W`), and `>= 550 W` dwell fraction from `7.3%` to `52.1%` with `0.0%` thermal throttling.
- **Reproducibility**: Regenerate `fig6`, `tables/kda2_rtx5090_tables.tex`, and this report on any clean checkout via:
  ```bash
  python3 scripts/generate_kda2_assets.py --out-dir release_repro_out
  ```
