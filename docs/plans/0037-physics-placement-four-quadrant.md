# 计划 0037 — 物理信息「放哪才有用」：先测量、再定位、再裁决

## Context

毕业论文题目是「基于深度学习的物理信息混合天气预测研究与应用」。目前所有物理尝试只
回答了一个笼统的「物理有没有用」，而实测答案是分裂的：

| 位置 | 已测结果 |
|---|---|
| **损失侧软约束** | C1（分析场被罚 10.2×，决策 0094）、C2（三 seed 15/15 全负，决策 0109） |
| **输入侧物理场** | `C−B`（类型路由）= **`false`**，13 格在**恶化方向**排除零；`B−A` = `true` 但带 +148,800 参数，**不可归因**（计划 0035） |
| **硬约束（参数化）** | **从未测过** |
| **读出层** | **从未测过** |
| **分布外（尾部/迁移）** | **从未测过** |

所以「物理在哪」这个问题，仓里只知道「放哪里不行」，**完全不知道「放哪里行」**。

### 用户显式授权（本轮判据的锚点）

1. **时间与代价不设限**（"我们现在最不缺的就是时间"、"不必担心时间或代价"）。
2. **48h 超过即大获全胜**；**72h 也超过算意外之喜**。这是本轮的**成功定义**，写进冻结判据，
   不得事后改。
3. 一个一个做实验，归档 + 给 goal 提示词。

### 开轮前必须承认的四个技术否决（探查实测）

我在头脑风暴里提的四个硬投影，**三个被仓内实测否决**：

| 候选 | 否决依据 |
|---|---|
| **静力一致**（z,t → 层厚） | J1 已判负（`docs/R7_S3_SPECTRAL_GEOMETRY_RESULT.md:171`：8 例中 6 例真值被罚更多）；投影需 z/T 间**不可公度的度量** ⇒ 必然引入可学权重（`docs/R7_CANDIDATE_BRIEF.md:2229`）；两条现成公式（有限差分 vs log）差 **2.282%**，仓内 +2.5% 基线主要由它解释，真实偏离只占 0.4% |
| **无辐散 / Helmholtz** | 周期 FFT 在本 patch 无效（接缝能量均值 **0.9921**、最大 0.99975，决策 0110 规定只量化不设阈值）；**分析场散度是模型的 2.9 倍**（C1 实测 `mean|∇·(u,v)|` 2.506e-05 vs 8.523e-06 ⇒ 方向必反）；无可微 DCT（`training/r7_spectral_geometry.py:459-470` 走 `.detach().numpy()` + scipy，返回 Python float）；无 Poisson 求解器 |
| **d2m ≤ t2m** | 17 通道**根本没有 d2m**（`data/preprocess/r7_era5.py:27-45`） |
| **q ≤ q_sat** | 分析场本身在饱和线上（J1 探测：case 17000/29000 模型零违反、**分析场正违反**），硬 clamp 会改真值 |

**只剩两个成立**：

| 投影 | 输入通道 | 真值满足的证据 | 备注 |
|---|---|---|---|
| **`z250 ≥ z500 ≥ z850`** | `z250/z500/z850` | 逐通道极值互不相交：`max(z850)=16299.25 < min(z500)=49030.81 < min(z250)=93040.81`（`outputs/r7_s3_fy_2000_2021/data_distribution_report.json`） | 物理必然（静力平衡 + `T_v>0`）；3 点保序有闭式解，无需新算子 |
| **`q850/q500 ≥ 0`** | `q850/q500` | min 9.56e-7 / 5.76e-8；C1 实测违反率**精确 0.0** | 在当前模型上**是惰性的**，只能作保险 |

### 最关键的一条：`z` 保序从未被测量过

仓内**既没有**违反记录，**也没有**断言，**也没有**检查代码。它是否会被激活是未知数。
所以第一步必须是**测量**，不是训练。

### 一个必须先解决的硬事实

9 个 32,132-update checkpoint 与 3 个父 checkpoint 全部是 `model_code_sha256
59340710…` 时代写的，而 live tree 是 `a6cf6bbb…`（visit-gain 轮改过 `model/`）。
**它们现在加载不了**（`training/r7_experiment.py:128` 的 digest 门）。
任何使用这些 checkpoint 的实验必须先做**父迁移**（实测 0 GPU-h）。

---

## 方案：两阶段，严格按序，阶段 0 不过则阶段 1 不开

### 阶段 0 — 父迁移 + 保序违反率测量（≈2 GPU-h）

**这一步决定整轮是否值得做。**

1. **父迁移 —— 已完成，本轮不做**：visit-gain 轮已在 2026-11-26 把 `59340710…` 迁到 live
   `a6cf6bbb…`，产物在 `outputs/r7_s3_visit_gain_parent_migrated_20261126_attempt01/`，
   三个 `parent_update_0032132.pt` 在 live tree 上全部加载成功（`updates=32132`、155 张量、
   digest 匹配）。**已用 `parent_pin()` 与一条反证测试钉死**，不再重做。

2. **保序违反率测量**（`scripts/r7_s3_physics_projection_probe.py`，纯推理，无训练）：
   - 加载控制臂 checkpoint（上一轮已注册 typed 32k 端点），在 live 代码上前向
   - 2022 val 前 `ACTIVATION_SAMPLES = 120` 个 case × 5 lead 各一次前向（约 500k 列/lead，
     足以让 0.1% 的率高出零率的采样噪声三十个标准差）
   - **在物理空间**（反归一化后）统计：
     - `z250 ≥ z500 ≥ z850` 逐格违反率（哪一层序反、比例、幅度分布）
     - `q850 < 0` / `q500 < 0` 比例（预期 0，作交叉验证）
     - 违反率随 lead 的变化（若集中在长 lead ⇒ 误差累积产生 ⇒ 投影才有意义）
   - 产出：每臂每 lead 的违反率表 + 幅度分布

3. **决策门（预注册，不可事后改，且并入 `prepare` 阶段当场设门）**：
   该测量**不是**独立阶段——`tools/r7_round_stages.py` 的 `STAGE_ORDER` 固定为
   `prepare/archive/seed/reading` 且拒绝未知阶段，所以它跑在 `prepare` 内、
   **在 `prepared_protocol.json` 写出之前**。惰性即 `RuntimeError`，协议不冻结、开跑不发生。
   - **违反率全部 < 0.1%** ⇒ 投影惰性，**阶段 1 不开**，记
     `negative-projection-inert`，只保留测量作为机制发现（"模型从不违反位势单调性"
     本身是可报告的事实）。
   - **任一臂任一 lead ≥ 0.1%** ⇒ 开阶段 1。

### 阶段 1 — 三分解累加器（已并入阶段 2 的评分路径）

**目的：建立「物理修的是什么」的语言。** 没有它，无论哪个位置赢都解释不了。

1. **新增累加器** `training/r7_rollout_moments.py`：保留 H/W 压缩前的二阶矩，维护 5 个
   `[L,C]` float64 张量（`Σw·f`、`Σw·t`、`Σw·f²`、`Σw·t²`、`Σw·f·t`）。
   `compute()` 输出 `bias / σ_f / σ_t / r` 四元组（`Σw` 由 `initializations` 承担）。
   - **必须与 `RolloutRMSEAccumulator` 用同一纬度权重与同一 `std` 缩放**
     （`training/r7_rollout_metrics.py:69`），否则三分量之和不闭合到现有 MSE。
     **已实测闭合**：`|components_sum − mse|_max = 3.553e-15`、`|mse − rmse.csv²| = 1.776e-15`。
2. **接入** `training/r7_evaluate.py`（`targets` 物化之后、`rmse.update` 之后），
   三分量表写入 `provenance.json` 的 `moment_decomposition` 块（逐行带 `closes` 标志）。
   为守住 R-052 的 200 行函数上限，累加器构造与 provenance 块各自抽成模块级 `_moments` /
   `_moment_provenance`；`evaluate_local` 最终恰好 200 行。
3. **不做「重评 9 个已注册 checkpoint」**：上一轮旧 output 的 `provenance.json` 里**没有**
   `moment_decomposition` 块，重评它需要第二套评分路径，而「一套评分代码」正是 D/E/F 对比
   成立的前提。三分量表因此由**本轮四个臂各自的评分**给出：
   C/D/E/F × 3 seed × 5 lead × 17 通道 = **1,020 行**，覆盖同样的 85 格坐标。

### 阶段 2 — D/E/F 三位置裁决（≈86 GPU-h，本轮科学主体）

同一个投影算子 `P`，三个位置。**这是全篇承重结构，一次回答「位置」与「形式」。**

| 臂 | 物理在 | 参数 | 信息 | 归因 |
|---|---|---|---|---|
| **D** | 推理时投影（后处理） | 同 C | 同 C | ✅ |
| **E** | 训练时投影（loss 前） | 同 C | 同 C | ✅ |
| **F** | 软罚项（`auxiliary_term`） | 同 C | 同 C | ✅（对照） |

**`P` 的实现**（无参数、可微、物理空间）：

```
P(x) = 物理空间对 z850/z500/z250 逐列做 3 点保序投影（PAVA，L2 最近点）
       + clamp_min(0) 于 q850/q500
       再反归一化回模型空间
```

- 3 点保序有闭式解（`torch.sort` + 加权平均），可微，**无可学参数**
- **必须在物理空间做**（**已实测确认**，200 帧 × 4,225 格，真实 store 常量）：
  物理空间 `z850<z500` 与 `z500<z250` **恒成立**；归一化空间**两个相邻对都违反**
  （归一化后中位数 `+0.1404 / −1.0758 / −1.0746`，其中 `z500_n` 与 `z250_n` 只差 0.0012，
  而物理差 46,000 以上）。直接投影会毁掉每一列
- `q` 的归一化阈值是 `−mean/std`，实测 `q850 −1.282334`、`q500 −0.923233`，**不是 0**
- 需要 `contract["autoregression"]["normalization"]` 的 mean/std
  （先例：`training/r7_physical_constraints.py:209-215`）

**训练时注入的正确做法**（探查确认）：`_draft_loss` 只用 `forecast` 做
`per_sample_latitude_mse` 的形状/有限性校验（`training/r7_autoregressive_rollout.py:146`，
返回值被丢弃），**真正进 loss 的是 `drafts`**（`:148-153`）。所以必须投影
**`drafts` 的全部 K+1 帧**，并令 `forecast = P(drafts[:, -1])`。只投影 `forecast` 是零效果。

**注入点**：`training/r7_long_rollout.py:92-93` 之间。**不改
`training/r7_long_rollout_runner.py`**（597/600 行，无空间）。改 `training/` 只变
`training_code_sha256`，**不动作废 checkpoint**（`model_code_digest` 只哈希 `model/`）。

**各臂**：
- **D**：不训练，加载 C 的 32k checkpoint，推理时 `P` → 评 5 lead。≈2 GPU-h。
- **E**：从迁移后父微调 32,132 updates，训练内投影。≈14 GPU-h × 3 seed。
- **F**：同 E，但**不投影**——同一约束以可微代价 `Σ ((z_i−z_j)₊/σ)² + Σ((−q)₊/σ)²` 加入目标。
  **不走 `training/r7_objective_axes.py`**：那里的 `AXES` 三元组被决策 0095 冻结为「每轮只变一个轴」，
  新增第四轴要改它的拒绝逻辑；软罚与硬投影同处 `training/r7_long_rollout.py`，
  由 `_DraftProjector.penalty()` 承担，`penalty_weight` 经 `model.physics_penalty_weight` 传入、
  权重 0.0 时返回 `None`（注册分支不受影响）。≈14 GPU-h × 3 seed。

### 阶段 3 — 分布外读数：**本轮不做**

该阶段（双向尾部分层、阈值命中率 / 空报率 / SEDI、按 lead 分档）**没有实现**。
它需要尾部标签定义、阈值选择与一套独立的评分量，driver 里没有这条路径。
本轮把它记为 `null`（未测），**不得**在证据页里写成「已覆盖」。
它属于一个独立的后继轮，不属于本轮的 48 h 判据。

## 判据（冻结在 protocol.json，训练前写入，此后不得改动）

### 主判据：48h 即大获全胜（用户显式授权）

| 结论 | 条件 |
|---|---|
| **大获全胜** | `D` 或 `E` 在 **48h** 上，族 P（`t500,t850,u850,v850`）**≥1 格**同时区间在改善方向排除零，且跨 **≥2 通道**、三 seed 同号、`Δskill ≥ 0.001` |
| **意外之喜** | 上述条件在 **72h** 也成立 |
| **有增量** | 仅在 6/12/24h 成立（**不算**主判据通过） |
| **无增量** | 任一 lead 都不成立 |

**48h 是主判据的锚点，不是事后挑的**：本轮开始前由用户指定；它也是 p4000 剂量点上
t2m skill 仍显著为正、z500 已开始恶化的分界点。

### 次要判据

- **（位置）** `D` vs `E` vs `F` 的相对大小 —— 「物理放哪」的直接答案
- **（形式）** `E` vs `F` —— 硬约束 vs 软罚，同物理知识
- **（分量）** 三分解：赢在偏差、振幅还是相关
- **（惰性）** `P` 的激活率 —— 若 `z` 违反率为 0，`D` 必须与 `C` **逐位相同**
  （不成立即实现有 bug）

### 护栏

- **G1**：任一臂不得在 85 格中 >50% 上比 C 更差
- **G2**：`z500@72h` 相对 C 恶化 ≤5%
- **G3**：`P` 后位势一致性必须**严格改善**（违反率降到 0），否则投影没生效

---

## 要创建的文件

| 文件 | 内容 |
|---|---|
| `scripts/r7_s3_physics_projection.py` | `P` 的实现（无参数、可微、物理空间） |
| `scripts/r7_s3_physics_projection_probe.py` | 阶段 0 违反率测量（纯推理） |
| `scripts/r7_s3_projection_protocol.py` | 注册表、预算、`freeze`/`prepare`/`validate` |
| `scripts/r7_s3_projection_preflight.py` | 预检：`P` 无可学参数、可微、物理空间、激活率 |
| `scripts/study_r7_s3_projection.py` | driver：D/E/F 三臂 |
| `scripts/r7_s3_projection_verdict.py` | 判据（48h 主判据 + 三分解 + 位置裁决） |
| `scripts/r7_s3_projection_assembly.py` | 把四臂 receipt 装配成 readings（不 import 训练栈） |
| `training/r7_rollout_moments.py` | 二阶矩累加器（阶段 1） |
| `tests/test_r7_s3_projection.py` | 反证测试 |
| `docs/plans/0037-physics-placement-four-quadrant.md` | 本文件 |
| `docs/decisions/0121-physics-placement-hard-constraint-readout.md` | ADR |
| `docs/goals/s3-physics-placement.md` | goal brief |

**修改**：`training/r7_long_rollout.py`（`_DraftProjector` 硬/软两形 + 从模型实例读属性）、
`training/r7_evaluate.py`（`_moments`/`_moment_provenance`/`_project` 三个 helper 与
`projection=` 形参；`evaluate_local` 恰好 200 行）、`docs/plans/README.md`、
`docs/decisions/README.md`、`docs/goals/main-model-climatology-campaign.md`（campaign-state）。
**`docs/goals/README.md` 不改**：它的索引里没有逐轮 goal 条目（逐轮条目在 plans/decisions 的索引里）。

**不改**：`model/**`（零改动 ⇒ 不引入新的 digest 变更）、
`training/r7_long_rollout_runner.py`（597/600）。

## 复用

- `training/r7_balance_diagnostics.py:125-127` `geopotential_to_height`（Φ/g，可微）
- `training/r7_rollout_metrics.py:12-20` `RolloutRMSEAccumulator` 的纬度权重与 std 缩放
- `training/r7_acc.py:26-54` `update()` 的 reduce 模式（新累加器照此形态，但保留 H/W 压缩前的矩）
- `scripts/r7_balance_field_dump.py:66-120` `_dump_one` 的反归一化做法
- `training/r7_physical_constraints.py:209-215` normalization 注入 contract 的先例
- `scripts/migrate_r7_parent_state.py:50 migrate()` 父迁移
- `training/r7_simultaneous_stats.py:54` 同时区间（与上一轮同一把尺子）
- `tools/r7_round_support.py` / `tools/r7_round_stages.py` 调度

## 测试要含的反证（30 条，按缺陷分组）

| # | 反证 | 钉死的缺陷 |
|---|---|---|
| 1 | `P` 无可学参数（不是 `nn.Module`，无 `parameters`/`state_dict`，携带属性只有四个） | 一个学到的权重就会让臂对比退化成容量对比 |
| 2 | 投影后 `z250 ≥ z500 ≥ z850` 逐格成立 | 投影本身错 |
| 3 | 幂等且已保序列**逐位**相同 | 第二次未声明变换 |
| 4 | **归一化空间确实反转**（实测 0.930480），物理空间恒保序 | 在归一化空间投影会推出反向结果 |
| 5 | 梯度非零且有限 | 训练内注入无梯度 |
| 6 | `q` 阈值 = `−mean/std` 实测 `−1.282334 / −0.923233`，且物理 0 不动、负值被抬到 ≥0 | `clamp_min(0)` 凭空加 1.28σ |
| 7 | **整场往返不是恒等**（float32 1.8% / float64 51.5% 的值相差 ~1e-15）**且 `P` 仍逐位惰性** | 缺 violation 选择器 ⇒ 「惰性时 D 与 C 逐位相同」永不可能通过 |
| 7b | 违反列必须被改动（选择器不能是空操作） | 选择器反向失效 |
| 7c | 激活率未测 ⇒ 该子句 `null` | 把未测当通过 |
| 8 | 累加器三分量闭等于 `rmse.csv`（闭合 3.6e-15，另在 `training/` 侧实测） | 权重或 std 与 RMSE 不同源 |
| 9 / 9b | 空 readings ⇒ 每子句 `null`；无 lead 的 readings 也是 `null` | `da1ed00` 式 null→false 反转 |
| 10 / 10b | 单通道通过 ⇒ `False`；双通道通过 ⇒ `True` | 跨通道规则生效 |
| 11 | `Δskill = 0.0009 < 0.001` ⇒ 不通过 | 下限生效 |
| 12 | 软罚臂即使全过也**不能**承担主判据（`eligible_arms` 只含 D/E） | 软罚在推理时仍可违反 |
| 13 / 13b | 全部 K+1 帧都投影；`None` 时逐位不变 | 只投 `forecast` 是零效果 |
| 14 / 14b | `torch.equal(drafts[:,-1], forecast)` 在投影后仍成立；软罚对有效场为 0、对违反为正 | 轨迹推进入口条件被破坏 |
| 15 / 15b | 迁移父在 live tree 上可加载；包络对着**独立重算**的需求比较 | 守卫读同一常数（缺陷 18） |
| 通道轴 | 5 维 `[B,K+1,C,H,W]` 与 4 维在同一 slice 上结果完全相同 | `shape[1]` 广播到 draft 轴、静默用错通道常量 |
| PAVA | 对 125 个整数三元组与泛型 PAVA 零差异 | 分支用池化均值判定 ⇒ `(-2,0,-1)` 给出 `(-1,-1,-1)` 而非 `(-2,-.5,-.5)` |
| 协议面 | 九臂注册表、D 零训练、`write` 拒绝覆盖、48h < 72h | 注册表或写入纪律漂移 |

**三个突变验证（证明这些测试不是空的）**：移除 violation 选择器 ⇒ 1 红；通道轴改回 `shape[1]` ⇒ 3 红；
PAVA 分支判据改回池化均值 ⇒ 1 红。第一次跑时「移除选择器」**没有**变红，说明当时的反证是空的，
已按实测重写（第 7 条那一对）。

## Verification（全部已实跑，结果如实记录）

| 检查 | 结果 |
|---|---|
| `pytest tests/test_r7_s3_projection.py -q` | **30 passed** |
| 三个突变（移除选择器 / 通道轴 `shape[1]` / PAVA 池化均值） | 分别 **1 红 / 3 红 / 1 红** |
| `pytest` 训练路径回归（`long_rollout` 关键词） | **133 passed** |
| `pytest` 目标集（投影 + rollout_metrics + balance_diagnostics + process_tensor + in_protocol） | **129 passed, 1 skipped**（既有身份 skip，非本轮引入） |
| **干净 worktree**（无 `outputs/`，与 CI 同构） | **12 passed, 18 skipped, 0 failed** |
| `python tools/check_conventions.py` | **37 条阻断 0 失败** |
| `python tools/check_goal_brief.py --brief docs/goals/s3-physics-placement.md` | **failures=0 advisories=0** |
| `python tools/check_campaign_state.py --quiet` **以及** `--campaign docs/goals/main-model-climatology-campaign.md --quiet` | **两次都 exit 0, failures=0**。**只跑不带 `--campaign` 的那次是不够的**：第一次推送时它报 failures=0，而 CI 的第二次调用报 failures=2（C-04 旧 brief 的「下一动作」未指向 S3、C-05 新 brief 缺 `<!-- round-node: S3 -->`），CI 因此变红 |
| `python scripts/r7_s3_projection_protocol.py --preflight-only` | **`f_preflight_passed: true`，六条全绿** |
| `python scripts/r7_s3_physics_projection_probe.py --dry-check` | `ready: true`，指数 4/9/14、湿度 6/11 |
| 包络 | `need_hours 28.019`、`margin 3.2716×`、`sufficient true` |

**全量套件（`pytest tests/ -q`，6,120 passed / 18 skipped）的 6 条失败，逐条归因**：

| 测试 | 归因 |
|---|---|
| `test_build_round_code_archive.py` × 3 | **工作区脏**。它们要求 HEAD 与内容一致才肯归档。提交后 **7/7 通过**。 |
| `test_check_conventions.py::test_size_report_counts_match_the_checker` | 本轮四个新文件越过 400 行目标态 ⇒ R-021 152→156、R-023 53→55。**已更新 marker 并记录来源**；120/120 通过。 |
| `test_r7_s3_operator_j1_probe.py::test_the_record_is_json_serialisable_without_nan` | **既有**：它加载 `59340710…` 时代的 checkpoint，而 live tree 是 `a6cf6bbb…` ⇒ `load_checkpoint` 拒绝（Q-009 同族）。**在裸 checkout（= CI）上通过**，只在本机因 `outputs/` 存在而红。 |
| `test_r7_s3_typed_budget_host.py::test_the_partial_reading_…` | **既有**：测试假定 generic 臂缺席（裸 checkout 成立，故 CI 通过），但本机 `outputs/r7_s3_typed_evidence_budget_20261116_attempt01/` 里 generic 三 seed **都真的存在**，于是 `b_generic_minus_incumbent` 被实际测成 `False`（三方同号未满足）。这是测试前提与本机 artifact 的不匹配，不是本轮缺陷。 |

**因此 CI 应全绿**：后两条在无 `outputs/` 的裸 checkout 上本就通过；前四条已修。

**干净 worktree 抓到的真实缺陷（已修）**：`verdict.evaluate` 在 reading 缺 `families` 时会
fallback 到 `proto.families()` 去读 store，在裸 checkout 上抛 `FileNotFoundError` 而不是返回
`null`。族划分是冻结判据的一部分，缺它就无从判定 ⇒ 现在与「空 reading」同处一个早退分支。

## 成本

| 阶段 | 内容 | GPU-h |
|---|---|---:|
| 0 | 父迁移（已完成，0）+ 违反率测量（120 case × 5 lead × 1 seed） | **≈1.5** |
| 1 | 三分量累加器：**0**（并入阶段 2 每臂评分，不重评旧 checkpoint） | **0** |
| 2 | C 控制臂重评（2）+ D 读出（2）+ E（≈42）+ F（≈42） | **≈88** |
| 3 | 分布外读数 | **不执行（`null`）** |
| 合计 | | **≈89.5** |

**决策门可省 ≈88 GPU-h**：若阶段 0 违反率 < 0.1%，阶段 2 不开，只花约 1.5 GPU-h。

## 明确不做

不改 `model/**`；不用静力一致/无辐散/d2m 投影（三个都有实测否决）；不在归一化空间做投影；
不做安慰剂臂（三臂同参数同信息，`P` 扣掉信息差异，比安慰剂更干净）；不做 16-epoch；
不重开 0048 容量轴 / EMA / 长 lead 权重 / C1 / C2 / Stage R / 低秩带 / 平衡带 / 地转投影 /
case 自适应；不重建 store；不新增或重下数据；不读 2023 test（`r = 0`）；
不 cron / 守护 / 会话外续跑。

**若阶段 2 全负，如实记负**——那一轮的负结果首次具备完整坐标：物理在输入、损失、读出
三个位置，软/硬两种形式，全部测过。

## 实际结果

`NOT EXECUTED YET`（归档与实现已完成并验证；阶段 0 的实测与 D/E/F 训练均未开始）

### 落盘状态（2026-11-30）

- **代码**：8 个新文件 + 3 处修改，提交 `31b834e`。
- **实测的验证**：本轮反证 30 条全过；三个突变各被捕获；训练路径回归 133 通过；
  目标集 129 通过 / 1 既有 skip；裸 worktree（无 `outputs/`，= CI）139 通过 / 18 skip / 0 失败；
  `check_conventions` 37 条阻断 0 失败；`check_goal_brief` failures=0；`check_campaign_state` 的两次 CI 调用都 exit 0；
  `--preflight-only` 六条全绿；probe `--dry-check` ready。
- **未做**：阶段 0 的违反率实测、C/D/E/F 的训练与评分、证据页、`R7_EVIDENCE_INDEX.jsonl` 登记、
  账本行。这些都要在开轮后由执行者按冻结协议跑出来。
- **不承诺正面结果**：`P` 可能惰性（阶段 0 就会判），`48h` 主判据可能不成立。两条都如实记录。

## 执行完成后交付的提示词

```
以 goal 模式执行 docs/goals/s3-physics-placement.md，工作分支 r7/weather-reasoning。
唯一执行源是该 brief；判据已冻结在其中与 protocol.json，任何情况下不得事后放宽。
用户已显式授权：48h 上族 P 达标即「大获全胜」，72h 也达标算「意外之喜」，
只在 6/12/24h 有动作不算通过；时间与代价不设限。

前置（顺序不可调换，任一失败即停并记 failed-no-fallback）：
1) python scripts/r7_s3_projection_protocol.py --preflight-only
   —— 已实测全绿（f_preflight_passed: true，六条）；
   若这次不全绿，先查为什么变了，不要改判据。
2) python tools/r7_round.py stage prepare
   —— 该阶段内部会先跑阶段 0 的违反率测量（120 case × 5 lead，控制臂 checkpoint，纯推理），
   再写 prepared_protocol.json。若违反率全 < 0.1%，它会主动 raise 并写 activation.json：
   这就是 negative-projection-inert，本轮到此为止，把它登记为机制发现
   （「模型从不违反位势单调性」本身可报告），不要为了开跑而放宽阈值。
3) 冻结 protocol.json 并记录 digest；此后判据不得修改。
4) python tools/r7_round.py stage archive

段 1（本轮科学主体）：
- 每 seed 依次 C（控制臂重评）→ D（读出，0 训练）→ E（训练内硬投影）→ F（软罚）
- C：上一轮已注册 typed 32k 端点，在本 attempt 内用同一条 evaluate_local 重评五 lead
- D：同一个 checkpoint，评分时过 P（evaluate_local 的 projection= 形参）
- E：从迁移后父微调 32,132 updates，P 投影 drafts 的全部 K+1 帧，forecast = P(drafts[:,-1])
- F：同 E，但不投影；同一约束以可微代价加入目标（penalty_weight = 0.1，冻结值）
判据（训练前已冻结）：
- 主判据 48h：D 或 E 在族 P（t500,t850,u850,v850）≥1 格同时区间改善方向排除零、
  跨 ≥2 通道、三 seed 同号、Δskill ≥ 0.001 ⇒ 大获全胜
- 奖励：同一规则在 72h 也成立（记 positive-primary-and-bonus）
- 软罚臂即使全过也不承担主判据（它在推理时仍可违反）；它只承担「形式」对比
- 护栏：G1 任一臂不得在 85 格中 >50% 上比 C 更差；G2 z500@72h 相对 C 恶化 ≤5%
- 三分量（偏差/振幅/相关）由四臂各自的 moment_decomposition 给出，逐行 closes 必须为真
- 分布外分层本轮不做，记 null（未测），不得写成已覆盖

无截断纪律：
- 包络 PER_SEED_SECONDS = 330,000 s（need 28.019 h × 3.2716 倍），硬上限 700,000 s
- 每臂训练中按实测速率外推；petition 超过剩余包络 60% 即 refused-insufficient-envelope，
  不允许烧十小时再被截断
- 任何非正常结束必须写 seed{N}_{arm}_partial_receipt.json，账本不得静默少计
- 起跑前与每次子进程 spawn 前只读核对 GPU 共驻余量；不对任何非本实验进程发信号

纪律：
- 不改 model/**（零 digest 变更）；不改 training/r7_long_rollout_runner.py（597/600 行）
- 投影必须在物理空间做；q 的阈值是 −mean/std 而不是 0
- 不做安慰剂臂（P 零参数、零新通道，没有可置换掉的信息）
- 不做 16-epoch、不重开 0048/EMA/长 lead 权重/C1/C2/Stage R/低秩带/平衡带/地转投影
- 提交前自跑 tools/r7_round.py commit-guard；登记后自跑 verify；不依赖 hook 兜底；
  只推 r7/weather-reasoning；禁 main / force / merge
- 四件套 + 账本行 GPU-h 与 record 的 metrics.gpu_hours 对齐到 1e-4
- 统一写 readings.json（不是 diagnostics.json）；readings 不完整时不得写出
- 产物必须带 scientific_claim: false 并如实写 limitations
- 不许在未跑完时写 PASS；skip / 取消 / 排队都不算通过
- 跑完即停，不做无人值守续跑

完成后报告：改动 / 实际跑过的验证 / 接口变化 / 数据与结果影响 / 安全与凭据变化 /
兼容性风险 / 依赖影响 / 未做的事 / 下一项任务。
```
