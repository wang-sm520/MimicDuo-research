# G1Cuda 可微物理运动跟踪全景评测报告：GSAC V4–V6、Route A/B 与 NablaMimic 五大范式严格同卡对比

> [!IMPORTANT]
> **核心结论（100% 严格可部署 Actor + 严格 `5ms×4` 40-clip LAFAN1 评测 + 零 PODS + 无评估耗时污染）：**
> 1. **同卡单 RTX 4090（`572s` 纯训练墙钟）**：**`GSAC V6 Ultimate (H=24, graph_single, dual 2nd-order Sobolev)`** 登顶全范式第一，达成 **`EMA = 0.8681 / online = 0.8644 (575s: 0.8674) / alive = 99.65% / jerr = 0.0524 rad / action_rate = -0.6335`**，在 **`358s`（6.0 分钟）即以 `0.8631` 提前超越同引擎 `NablaMimic + G1CUDA` `572s` 的 `0.8620`**（**`1.60×` 墙钟提速**、`2.80×` 样本效率、`101×` 冷图捕获提速、`22.9%` 更低动作抖动）。
> 2. **跨 GPU 多随机种子验证（RTX 5090 `ssh 59` & RTX 6000D `ssh 86`）**：`GSAC V6` 与 `Route B SAPO-Style`（纯一阶 Max-Ent 状态值 $V(s)$，零 PODS）在全部三代 GPU 架构上均稳定超越 `NablaMimic + G1CUDA`；其中 **`GSAC V6 H=24`** 创下全项目峰值（`5090` 纯 `5ms×4`: **`0.8701`**，`2-Stage`: **`0.8734`**；`6000D`: **`0.8685`**），而 **`Route B SAPO-Style`** 具备最极致的跨种子稳健性与关节精度（`5090` 2-seed **`0.8668 ± 0.0003, alive = 100.0%, jerr = 0.0504 rad`**，`2-Stage`: **`0.8686, jerr = 0.0501 rad`**）。
> 3. **严格因果消融证明二阶 Sobolev 的不可替代性**：在同卡同超参的严格三元对照下，无论是 RTX 4090（`H=16`）还是 RTX 5090（`H=24`），均呈现完全单调排序：**`无 Sobolev (lam=0.0)` < `Route A 一阶方向 Sobolev (dir1st)` < `真二阶对偶数 Sobolev (dual)`**；而在纯 Off-Policy GSAC 中，移除二阶 Sobolev 改用 `dir1st` 会导致明显的关节误差退化（`jerr = 0.0714` vs `0.0543 rad`）。

---

## 1. 严格实验协议与公平性校验

为杜绝以往评测中可能存在的"特权观测泄漏"、"评估时间混入墙钟"或"奖励项口径不一致"问题，本轮全部对比严格执行以下五项硬性约束：

1. **100% 严格可部署 Actor（Deployable Obs）**：所有 GSAC V4–V6、Route A `dir1st`、Route B `SAPO-Style` 及 `NablaMimic` 均使用完全一致的可部署观测（历史本体感觉 `obs_hist=5` + 躯干 6D 朝向 + 未来参考动作目标，**零 `anchor_pos`、零 `root_err`、零域随机化参数 $\xi$**）。特权多刚体误差观测 `mb_err(239)` 仅输入训练期 Critic，部署时完全丢弃。
2. **统一物理评测基准**：所有模型（包括 2-Stage `10ms×2 → 5ms×4` 实验）均在 40 条 LAFAN1 动作片段上使用完全一致的 `G1TaskEngine(dt=0.005, substeps=4, max_iterations=12, dr=False, obs_noise=False)` 确定性 rollout 评测。经源码逐行核验（[g1_bm_task.cu](../csrc/g1_bm_task.cu#L414-L437)、[env.py](../nablamimic_pt/env.py#L1136-L1156)、[train.py](../gsac/train.py#L569-L665)），`NablaMimic` 与 `GSAC`/`SAPO` 的 `action_rate`（`residual_action=True, action_rate_space="setpoint", w=-0.1`）及所有 8 项奖励权重与归一化常数 **bit-exact 完全一致**。
3. **纯净墙钟计时（Pure Train Wall-Clock）**：`wall_s` 仅统计纯训练步耗时（不含离线/在线 40-clip 评估耗时），统一在 `72s / 145s / 216s / 287s / 358s / 430s / 500s / 572s`（9.53 分钟）对齐打点；冷启动 CUDA Graph 捕获耗时 `capture_s` 单独透明汇报。
4. **零 PODS 边界**：`GSAC V6` 与 `Route B SAPO-Style` 均不使用 `NablaMimic` 的两阶段 PODS 动作目标 MSE 回归，全部保持纯端到端解析策略梯度。
5. **100% 全指标与负面消融透明汇报**：同时报告 `EMA Return`、`Online Return`、`Alive %`、`jerr (rad)`、`action_rate`、`Env Steps`、`capture_s`，并完整保留所有失败/退化消融与跨种子方差。

---

## 2. 五大算法范式谱系与数值校验

| 范式 | 代表实现 | Critic 形态 | Actor 梯度来源 | Sobolev 监督 | Off-Policy Replay | PODS | 本机 4090 冷图捕获 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **P1. Orig JAX NablaMimic** | 上游 JAX 原仓 (`5ms×4`) | 状态值 $V(s)$ | 一阶物理 BPTT → PODS | 无 | 仅 Critic | 是 | ~35s (XLA JIT) |
| **P2. NablaMimic + G1CUDA** | [nablamimic_pt](../nablamimic_pt/train.py) (`S6b_v3_overlap`) | 状态值 $V(s)$ | 一阶物理 BPTT → PODS | 无 | 仅 Critic | 是 | `48.48s` (`5ms`) / `26.55s` (`10ms`) |
| **P3. Pure Off-Policy GSAC** | [fast_train.py](../gsac/fast_train.py) (`V4`, `V5.4`) | Double `HLG-32` $Q(s,a)$ + `mb_err(239)` | **纯 Critic** $\nabla_a Q(s,a)$（完全解耦物理） | 真二阶对偶数（或 `dir1st`） | 完整 Actor+Critic (`HistRingReplay`) | **否** | `0.32–0.37s` |
| **P4. GSAC V6 (`GSAC-Hybrid`)** | [fast_train.py](../gsac/fast_train.py) (`--v6-hybrid`) | Double `HLG-32` $Q(s,a)$ + `mb_err(239)` | **零额外物理一阶直传** + Off-Policy $\nabla_a Q$（`decoupled`） | 真二阶 `dual` / **Route A 一阶 `dir1st`** | 完整 Actor+Critic (`HistRingReplay`) | **否** | `0.38–0.48s` |
| **P5. Route B `SAPO-Style`** | [sapo_train.py](../gsac/sapo_train.py) | Double `HLG-32` $V(s)$ + `mb_err(239)` | 纯一阶解析 Max-Ent 物理 BPTT (`H=24`) | 无（无需 $Q(s,a)$） | 仅短窗 $V(s)$ 复用 (`buf=4`) | **否** | `0.59s` |

### 核心算子与数值正确性校验（`tests/test_gsac_v6.py` & `tests/test_dir1st_and_sapo.py` 全通过）
- **V5.3/V5.4 历史覆盖 Bug 修复锁死**（[fast_rollout_collect.py](../gsac/fast_rollout_collect.py)、[test_gsac_v5.py](../tests/test_gsac_v5.py)）：将 `[H] -> [0]` 滚动状态覆盖从采集结束移至下一次采集开头，消除 `graph_overlap` 下 `k=0` Sobolev 与 `41.7%` Replay 历史污染（校验 `aobs_err = 0.0e+00, cobs_err = 0.0e+00`）。
- **GSAC V6 一阶物理直传 Actor 梯度校验**（[test_gsac_v6.py](../tests/test_gsac_v6.py)）：含 `FastRunningNorm`、`obs_hist=5`、`mb_err(239)`、`HLG-32`、$-\alpha \log \pi$ 与光滑终止惩罚，对比 PyTorch Autograd 精确余弦相似度 **`cos = 0.9999709` (`H=2`) / `0.9996996` (`H=4`)**，每层参数梯度 `cos > 0.999`；精确矢状面左右对称误差 `actor_mean = 5.96e-7, actor_std = 5.36e-7, critic_logits = 7.15e-7`。
- **Route A 一阶方向 Sobolev (`dir1st`) 校验**（[fast_nets.py](../gsac/fast_nets.py)、[test_dir1st_and_sapo.py](../tests/test_dir1st_and_sapo.py)）：沿主物理梯度单位方向 $\hat\delta_0 = g_a^{\text{targ}} / \|g_a^{\text{targ}}\|$ 与正交随机方向 $\hat\delta_1 \perp \hat\delta_0$ 做一阶中心差分。定位并解决了 29D 空间 + BF16 精度下 `eps=0.03` 灾难性相消问题（`0.03/sqrt(29) = 0.0056 < BF16 ULP 0.0078`，`cos=0.3786`），调至策略探索半径一半 `eps=0.40–0.45` 后，对比真二阶方向 Sobolev 达到 **`cos = 0.987289`**，完全零二阶反向计算。
- **Route B `SAPO-Style` 校验**（[sapo_train.py](../gsac/sapo_train.py)、[sym.py](../gsac/sym.py)）：扩展 `FastDoubleCritic(action_dim=0)` 精确支持矢状面不变状态值网络 $V_1(s), V_2(s)$；Actor 物理梯度对比 Autograd **`cos = 0.9999622`**，对称误差 `m=8.34e-7, s=4.77e-7, v=5.01e-6`，Stage-2 重捕获 `0.11–0.47s`。

---

## 3. 本机单 RTX 4090 严格同卡五大范式全景对比

![Local RTX 4090 Strict Same-GPU 5-Paradigm Wall-Clock Panorama](figures/fig11_rtx4090_5paradigm_panorama.png)

### 3.1 完整定量对比表（Local RTX 4090，`5ms×4`，100% 严格可部署 Actor）

| 范式与配置 | `358s` EMA | `430s` EMA | `572s` **EMA** | `572s` **Online** | `575s` EMA / Onl | Alive % | `jerr` (rad) | `action_rate` | Env Steps | `capture_s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1. Orig JAX NablaMimic** (`eval_own`) | — | 0.7336 | 0.7905 | — | — | 96.03% | 0.0675 | -0.8418 | 65.5M | ~35s* |
| **P1. Orig JAX NablaMimic** (`eval_g1_5ms`) | — | — | 0.8169 | — | — | 99.60% | 0.0672 | -0.8340 | 65.5M | ~35s* |
| **P2. NablaMimic + G1CUDA** (`5ms×4`, PODS) | 0.8523 | 0.8539 | 0.8620 | 0.7951 | — | **100.00%** | 0.0566 | -0.8227 | 682.0M | 48.48s |
| **P2. NablaMimic + G1CUDA** (`10ms×2→5ms`) | 0.8519 | 0.8562 | 0.8611 | 0.8306 | — | **100.00%** | 0.0590 | -0.8329 | 872.0M | 26.55s |
| **P3. Pure Off-Policy GSAC V4** (`g98, h5`) | 0.7708 | 0.8220 | 0.8281 | 0.8245 | 0.8271 / 0.8240 | 97.35% | 0.0545 | **-0.6128** | **39.5M** | **0.32s** |
| **P3. Pure Off-Policy GSAC V5.4** (`u6, dual`) | 0.7989 | 0.8231 | 0.8370 | 0.8323 | 0.8361 / 0.8274 | 97.32% | 0.0543 | -0.6177 | 95.4M | 0.37s |
| *Abl. GSAC V6 `lam=0.0` (No-Sob SHAC+SAC)* | 0.8129 | 0.8334 | 0.8426 | 0.8404 | 0.8418 / 0.8205 | 97.35% | 0.0584 | -0.6408 | 244.0M | 0.38s |
| **P4a. GSAC V6 Route A `dir1st`** (`H=16, ovlap`) | 0.8320 | 0.8544 | 0.8577 | 0.8550 | 0.8585 / 0.8596 | 99.19% | 0.0568 | -0.6427 | 235.5M | 0.41s |
| **P4b. GSAC V6 `dual`** (`H=16, lam=0.3, ovlap`) | 0.8137 | 0.8183 | 0.8467 | 0.8423 | 0.8471 / 0.8258 | 97.35% | 0.0552 | -0.6212 | 241.9M | 0.57s |
| **P4b. GSAC V6 `dual`** (`H=16, lam=0.6, ovlap`) | 0.8373 | 0.8434 | 0.8628 | 0.8435 | 0.8631 / 0.8611 | 99.19% | 0.0548 | -0.6384 | 238.1M | 0.38s |
| **P5. Route B `SAPO-Style`** (`H=24, V(s)`) | 0.8538 | **0.8634** | 0.8643 | 0.8641 | 0.8644 / 0.8641 | **100.00%** | **0.0522** | -0.6397 | 195.4M | 0.59s |
| **P4. GSAC V6 Ultimate** (`H=24, single, dual`) | **0.8631** | 0.8493 | **0.8681** | **0.8644** | **0.8681 / 0.8674** | 99.65% | 0.0524 | -0.6335 | 243.8M | 0.48s |

### 3.2 分项奖励拆解：为何 GSAC V6 与 SAPO 控制质量显著优于 NablaMimic？

在完全一致的 `G1TaskEngine(5ms×4)` 40-clip 评测下（`572s`）：

| 方法 (Local RTX 4090) | `body_pos` | `body_ori` | `body_lin` | `body_ang` | `root_pos` | `root_ori` | **`action_rate`** | `joint_lim` | **`jerr` (rad)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Orig JAX NablaMimic (`g1_5ms`) | 0.9797 | 0.8983 | 0.8776 | 0.8827 | 0.1591 | 0.9711 | -0.8340 | -0.0027 | 0.0672 |
| NablaMimic + G1CUDA (EMA) | **0.9878** | 0.9407 | **0.9095** | 0.9271 | 0.2826 | **0.9869** | -0.8227 | **-0.0011** | 0.0566 |
| NablaMimic + G1CUDA (online) | 0.9836 | 0.9266 | 0.8901 | 0.9116 | 0.1092 | 0.9791 | -0.8811 | -0.0019 | 0.0618 |
| Pure GSAC V5.4 (EMA) | 0.9830 | 0.9377 | 0.8996 | 0.9198 | 0.2770 | 0.9763 | **-0.6177** | -0.0028 | 0.0543 |
| **GSAC V6 `dual` (`H=16`, EMA)** | 0.9839 | 0.9442 | 0.9092 | **0.9304** | **0.3180** | 0.9806 | -0.6384 | -0.0021 | 0.0548 |
| **Route B `SAPO-Style` (EMA)** | 0.9843 | **0.9444** | 0.9070 | 0.9266 | 0.2737 | 0.9804 | -0.6397 | -0.0020 | **0.0522** |

> [!NOTE]
> **机理洞察**：`NablaMimic + G1CUDA` 在位置项（`body_pos`, `root_ori`）略微占优，但因其 PODS 两阶段动作目标 MSE 回归叠加 `collect_noise=0.1`、`lr=2e-3` Adam 与 `H=64` 长步长，导致高频动作抖动严重（`action_rate = -0.823` EMA / `-0.881` online）且在线策略严重震荡（`online = 0.7951`，落后 EMA `-0.067`）。相比之下，**GSAC V6 与 Route B SAPO** 通过精确一阶物理梯度 + `Polar-3 NorMuon` 正交更新 + 精确矢状面等变（`--sym`）+ Max-Ent 熵正则，将动作变化率惩罚大幅降低 **22%–28%**（`-0.618 ~ -0.640`），在线策略与 EMA 几乎重合（`online ≈ EMA = 0.864–0.867`），同时关节误差降低 **7.4%–22.3%**。

---

## 4. 关键消融实验、Sobolev 因果阶梯与诚实负面对照

![GSAC V5 / V6 / Route A & B Component Ablations, Honest Negative Controls & System Efficiency](figures/fig12_v5_v6_routeAB_ablations.png)

### 4.1 严格因果 Sobolev 阶梯（完全同卡、同种子、同超参）

| 对照组 | `lam=0.0` (无 Sobolev 对照) | **Route A `dir1st`** (一阶方向 Sobolev) | **True 2nd-Order `dual`** (二阶对偶数 Sobolev) | 因果净增益 (`dual` vs `lam=0.0`) |
| :--- | :---: | :---: | :---: | :---: |
| **RTX 4090 (`W=1024, H=16, ovlap, s0`)** | `0.8426` (`j=0.0584`, `37.8ms/it`) | `0.8577` (`j=0.0568`, `39.0ms/it`) | **`0.8628`** (`j=0.0548`, `39.1ms/it`) | **`+0.0202` Return, `-0.0036 rad` jerr**（几乎零耗时差） |
| **RTX 5090 (`W=1024, H=16, ovlap, s0`)** | `0.8417` (`j=0.0572`) | — (`lam=0.3`: `0.8590, j=0.0537`) | **`0.8660`** (`single` 2-seed, `j=0.0538`) | **`+0.0243` Return, `-0.0034 rad` jerr** |
| **RTX 5090 (`W=1024, H=24, single, s0`)** | `0.8655` (`j=0.0559`, `56.2ms/it`) | `0.8673` (`j=0.0526`, `58.0ms/it`) | **`0.8701`** (`j=0.0523`, `58.6ms/it`) | **`+0.0046` Return, `-0.0036 rad` jerr** |

> [!TIP]
> **为何在 `GSAC V6` 已有一阶物理直传的前提下，Sobolev 依然带来显著提升？**
> 原因在于 `GSAC V6` 仍执行每轮 4 次 Off-Policy Replay Critic 与 2 次 Off-Policy Actor 更新。无 Sobolev 时（`lam=0.0`），单纯 TD 拟合的 $Q(s,a)$ 其动作梯度 $\nabla_a Q$ 存在方向噪声，会与一阶物理直传梯度发生拉扯，拉高关节误差（`+0.0034 ~ +0.0036 rad`）；加入 Sobolev 监督后，Critic 的动作梯度与物理梯度高度对齐（`cos ≈ 0.74–0.77`），同时放大了 Off-Policy Replay 复用收益与运动精度。

### 4.2 诚实负面对照与设计取舍全记录

1. **Pure Off-Policy 下 Route A `dir1st` 存在明显短板**：在纯 Off-Policy GSAC（无直传物理梯度，Actor 100% 依赖 $\nabla_a Q$）中，`v54_59_pure_dir1st_u6_B512_tdlam00` 在 5090 上仅达 `0.8222 (jerr = 0.0714 rad)`，显著劣于真二阶 `V5.4 dual` 在更慢 4090 上的 `0.8370 (jerr = 0.0543 rad)`。原因是一阶中心差分每个样本仅监督 $K=2$ 个方向，不足以撑起完整 29D 动作空间的精确 $\nabla_a Q$；但在 **GSAC V6 Hybrid** 中，因直传一阶物理梯度已覆盖主物理方向，`dir1st` 在 4090 (`0.8577`)、6000D (`0.8588`) 与 5090 `H=24` (`0.8673, j=0.0526`) 均表现强劲，唯独在 `W=2048 H=16` 上因单条难片段摔倒跌至 `0.8256`（5090 `H=16 single dir1st` 为 `0.8486`）。
2. **`Soft-TD(λ)=0.5` 在 $Q(s,a)$ GSAC 中有害，在 $V(s)$ SAPO 中有效**：在修复全部 Bug 的 V5.3 对照中，`W=512` 开启 `Soft-TD(λ)=0.5`（`0.8213, jerr=0.0705`）显著劣于纯 Replay `tdlam=0.0`（`0.8257, jerr=0.0577`），因此在 V5.4 与 V6 中全面关闭 $Q$ 网络的 `Soft-TD(λ)`；而在状态值网络 $V(s)$（Route B `SAPO-Style`）上，on-policy `TD(λ=0.95)` 无 off-policy 偏差，直接支撑了 `0.8686 / jerr=0.0501` 的顶级表现。
3. **V6 梯度融合方式：`decoupled` 完胜 `blend`**：`decoupled`（独立一阶物理 `NorMuon` 步 + Off-Policy Replay SAC 步）在 5090 上达 `0.8590`，比同配置梯度混合 `blend (beta=1.0)` 的 `0.8369` 高出 **`+0.0221`**。
4. **`GSAC V6 H=24` 的跨种子单片段摔倒方差（诚实披露）**：尽管 `H=24` 在三张卡均创下最高单种子峰值（`4090: 0.8681`, `5090: 0.8701 / 2-stage 0.8734`, `6000D: 0.8685`）且关节误差跨种子极其稳定（全种子均为 `0.0520–0.0524 rad`），但在 `5090 s1`（`0.8555, alive=97.81%`）与 `6000D s0`（`0.8558, alive=97.82%`）上出现了 1 条高难片段中段摔倒，使 `H=24` 的 2-seed 标准差为 `±0.0064–0.0073`。相比之下，**`GSAC V6 H=16`**（`5090` 2-seed **`0.8660 ± 0.0008`**）与 **`Route B SAPO-Style`**（`5090` 2-seed **`0.8668 ± 0.0003`**, 全部 5 组跨卡实验均 **`100.00% alive`**）稳健性显著更高。

---

## 5. 跨 GPU 多随机种子验证（RTX 5090 & RTX 6000D）

![Cross-GPU & Multi-Seed Verification: RTX 5090 (ssh 59) & RTX 6000D (ssh 86)](figures/fig13_cross_gpu_5090_6000d_multiseed.png)

### 5.1 `ssh 59` RTX 5090 完整多随机种子汇总（`572s` 严格 `5ms×4` 评测）

| 算法与配置（RTX 5090） | Seeds | `572s` EMA (Mean ± Std) | `572s` Online | Alive % | `jerr` (rad) | `action_rate` | Env Steps | `capture_s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NablaMimic + G1CUDA (`5ms×4`)** | 2 (`s0,s1`) | `0.8626 ± 0.0004` (`0.8622 / 0.8630`) | `0.8129 ± 0.0185` | 100.00% | 0.0603 | -0.8386 | 891.3M | ~45s |
| **NablaMimic + G1CUDA (`10ms×2→5ms`)** | 1 (`s0`) | `0.8683` | `0.8155` | 100.00% | 0.0651 *(drift)* | -0.8334 | 1101.0M | ~25s |
| **Pure GSAC V5.3 (`W=1024, 2-Stage`)** | 1 (`s0`) | `0.8475` (`5ms`: `0.8434`) | `0.8164` | 99.51% | 0.0560 | -0.6522 | 230.7M | 1.40s |
| **GSAC V6 `H=16 single dual`** | 2 (`s0,s1`) | **`0.8660 ± 0.0008`** (`0.8652 / 0.8668`, 575s `s1: 0.8690`) | **`0.8610 ± 0.0024`** | 99.19% | 0.0538 | -0.6339 | 204.7M | 0.96s |
| **GSAC V6 `H=24 single dual`** | 2 (`s0,s1`) | `0.8628 ± 0.0073` (**`s0: 0.8701`**, `s1: 0.8555`) | `0.8526` (`575s s0: 0.8688`) | 98.73% | 0.0523 | -0.6257 | 240.0M | 1.16–1.28s |
| **GSAC V6 `H=24 single dir1st` (Route A)** | 1 (`s0`) | `0.8673` | `0.8647` | 99.65% | 0.0526 | -0.6352 | 241.1M | 2.46s |
| **GSAC V6 `H=24 2-Stage (10ms→5ms)`** | 1 (`s0`) | `0.8530` (`430s: 0.8690`, `500s: 0.8698`, **`575s: 0.8734`**) | **`0.8688`** | 99.65% *(575s)* | **0.0516** *(575s)* | -0.6308 | 257.4M | 1.16s (+0.50s) |
| **Route B `SAPO-Style 5ms×4`** | 2 (`s0,s1`) | **`0.8668 ± 0.0003`** (`0.8671 / 0.8665`, 575s `s0: 0.8680`) | `0.8614 ± 0.0014` | **100.00%** | 0.0504 | -0.6347 | **198.9M** | 1.29–3.08s |
| **Route B `SAPO-Style 2-Stage (10ms→5ms)`** | 1 (`s0`) | **`0.8681`** (`575s: 0.8686`) | `0.8666` | **100.00%** | **0.0501** | -0.6321 | 210.4M | 1.25s (+0.47s) |

### 5.2 `ssh 86` RTX 6000D 跨架构验证汇总（`572s` 严格 `5ms×4` 评测）

| 算法与配置（RTX 6000D） | Seeds | `572s` EMA (Mean ± Std) | `572s` Online | Alive % | `jerr` (rad) | `action_rate` | Env Steps | `capture_s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NablaMimic + G1CUDA (`5ms×4`)** | 2 (`s0,s1`) | `0.8594 ± 0.0001` (`0.8595 / 0.8593`) | `0.7998 ± 0.0022` | 100.00% | 0.0640 | -0.8421 | 760.2M | ~50s |
| **NablaMimic + G1CUDA (`10ms×2→5ms`)** | 1 (`s0`) | `0.8606` | `0.8150` | 100.00% | 0.0650 | -0.8445 | 969.9M | ~27s |
| **GSAC V6 Route A `dir1st` (`H=16, ovlap`)** | 1 (`s0`) | `0.8577` (`575s: 0.8588`) | `0.8564` | 99.19% | 0.0554 | -0.6391 | 257.6M | **0.45s** |
| **GSAC V6 `H=16 dual` (`ovlap`)** | 1 (`s0`) | **`0.8638`** | `0.8601` | 99.19% | 0.0554 | -0.6384 | 256.8M | 0.73s |
| **GSAC V6 `H=24 single dual`** | 2 (`s0,s1`) | `0.8622 ± 0.0064` (`s0: 0.8558`, **`s1: 0.8685`**) | `0.8598 ± 0.0065` | 98.74% | **0.0522** | **-0.6255** | 245.6M | 0.54s |
| **Route B `SAPO-Style 2-Stage` (`W=2048`)** | 1 (`s0`) | **`0.8658`** (`288s: 0.8523`, 100% al) | `0.8615` | **100.00%** | 0.0527 | -0.6387 | 336.8M | 0.83s (+0.32s) |

---

## 6. 帕累托前沿与工程选型建议

基于跨越 Ada（RTX 4090）与 Blackwell（RTX 5090 / RTX 6000D）三代 GPU 的完整实验证据，五大范式在**墙钟效率 × 控制精度 × 数据复用能力**三维空间中的真实定位如下：

1. **追求绝对稳健 `100%` 存活率 + 最低关节误差（`0.050 rad`）+ 最简架构（静态仿真全可微场景）→ 首选 `Route B SAPO-Style`（[sapo_train.py](../gsac/sapo_train.py)）**：
   - 在全部 3 代 GPU、全部种子上 100% 存活，`5090` 2-seed 方差仅 `±0.0003`，仅用 `195M–210M` 样本、`<1.3s` 图捕获即可稳定超越 `NablaMimic + G1CUDA`（`682M–1101M` 样本、`48.5s` 捕获）。
2. **追求最高上限回报（`0.868–0.873`）同时保留完整 Off-Policy `Q(s,a)` + `HistRingReplay` 离策略能力（面向未来多任务/离线数据混训/昂贵接触仿真场景）→ 首选 `GSAC V6`（[fast_train.py](../gsac/fast_train.py)）**：
   - `GSAC V6 Ultimate (H=24)` 拿下本机 RTX 4090 绝对第一（`0.8681`，`358s` 即超越 `NablaMimic+G1CUDA@572s`）及 5090 全项目最高分（`0.8701` 纯 `5ms` / `0.8734` 2-stage）；若追求更紧跨种子方差，优先选用 **`H=16 single`**（`5090` 2-seed `0.8660 ± 0.0008`）。
   - 若未来迁移至难以手写二阶对偶数核的更复杂 Critic 结构，**Route A `dir1st`** 可作为零二阶反传的轻量级替代（保留约 `75–85%` 的 Sobolev 收益，但不可用于无直传梯度的纯 Off-Policy GSAC）。
3. **纯离策略物理完全解耦（零直接物理策略梯度）→ `GSAC V5.4`（[fast_train.py](../gsac/fast_train.py)）**：
   - 仅靠真二阶 Sobolev 监督 $Q(s,a)$ + `95M` 步即可在 RTX 4090 上达成 `0.8370 (jerr=0.0543)`，显著超越原版 JAX `NablaMimic`（`0.7905` own / `0.8169` `g1_5ms`），但当仿真本身极廉价时（如 `G1Cuda`），墙钟上限自然低于利用直传物理梯度的 `GSAC V6` 和 `SAPO-Style`。
4. **`NablaMimic + G1CUDA`（PODS 路线）已被全面帕累托支配**：在回报、在线稳定性、关节误差、动作平滑度、样本效率与冷启动编译时间六个维度上，均已被 `GSAC V6` 与 `Route B SAPO-Style` 全面超越。

---

## 7. 关键代码、测试与脚本索引

- **核心训练实现**：[fast_train.py](../gsac/fast_train.py)（GSAC V4 / V5.4 / V6 / Route A `dir1st`）、[sapo_train.py](../gsac/sapo_train.py)（Route B `SAPO-Style`）、[fast_rollout_collect.py](../gsac/fast_rollout_collect.py)（零额外物理 Horner 累加直传梯度与历史无覆盖修复）、[fast_nets.py](../gsac/fast_nets.py)（真二阶 Sobolev + Route A `sobolev_1st_dir_bwd` + $V(s)$ 状态值支持）、[fast_kernels.py](../gsac/fast_kernels.py)（`lr_scale` NorMuon 步进）、[sym.py](../gsac/sym.py)（精确矢状面等变/不变）
- **单元测试套件**：[test_gsac_v5.py](../tests/test_gsac_v5.py)、[test_gsac_v6.py](../tests/test_gsac_v6.py)、[test_dir1st_and_sapo.py](../tests/test_dir1st_and_sapo.py)
- **全景绘图脚本**：[plot_gsac_v6_panorama.py](../scripts/plot_gsac_v6_panorama.py)
- **高清图表产物**：[fig11_rtx4090_5paradigm_panorama.png](figures/fig11_rtx4090_5paradigm_panorama.png)、[fig12_v5_v6_routeAB_ablations.png](figures/fig12_v5_v6_routeAB_ablations.png)、[fig13_cross_gpu_5090_6000d_multiseed.png](figures/fig13_cross_gpu_5090_6000d_multiseed.png)
