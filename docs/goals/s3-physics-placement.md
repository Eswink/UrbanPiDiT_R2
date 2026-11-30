<!-- round-node: S3 -->
<!-- round-spec: {"arm": "s3-physics-placement", "driver": "scripts/study_r7_s3_projection.py", "output_stem": "r7_s3_physics_placement_20261130", "control_record": "s3-typed-evidence-in-protocol", "seeds": [41, 42, 43], "device_mode": "dual", "test_path": ["tests/test_r7_s3_projection.py", "tests/test_r7_s3_projection_interface.py", "tests/test_r7_rollout_metrics.py", "tests/test_r7_balance_diagnostics.py", "tests/test_r7_process_tensor_diagnostics.py"], "commit_paths": ["scripts/r7_s3_physics_projection.py", "scripts/r7_s3_physics_projection_probe.py", "scripts/r7_s3_projection_protocol.py", "scripts/r7_s3_projection_preflight.py", "scripts/r7_s3_projection_verdict.py", "scripts/study_r7_s3_projection.py", "training/r7_rollout_moments.py", "training/r7_long_rollout.py", "training/r7_evaluate.py", "tests/test_r7_s3_projection.py", "docs/goals/s3-physics-placement.md", "docs/plans/0037-physics-placement-four-quadrant.md", "docs/decisions/0121-physics-placement-hard-constraint-readout.md"], "commit_message": "feat(r7): where does physics pay -- hard-constraint readout measured in four coordinates", "register_paths": ["docs/R7_S3_PHYSICS_PLACEMENT_RESULT.md", "docs/R7_EVIDENCE_INDEX.jsonl", "docs/R7_CANDIDATE_BRIEF.md", "docs/goals/main-model-climatology-campaign.md", "docs/goals/s3-physics-placement.md"], "register_message": "docs(r7): register the physics-placement readings", "planned_seconds": 260000.0, "hard_cap_seconds": 700000.0, "code_archive": "outputs/r7_s3_physics_placement_code.zip"} -->

# S3 — 物理信息「放哪才有用」：先测量、再定位、再裁决

本文件是**唯一执行源**；机器可读的 `round-spec` 在上方。

## Objective（objective 单段，1060 字符）

> 以 goal 模式执行 `docs/goals/s3-physics-placement.md`：在 r7/weather-reasoning 上，把「物理信息放在模型哪个位置才有用」变成四维坐标上的实测读数。**阶段 0（先做，决定整轮是否值得做）**：父迁移**已存在**（visit-gain 轮已把 `59340710…` 迁到 live `a6cf6bbb…`，三个 32k 父在 live tree 上全部加载成功），故阶段 0 只剩测量——纯推理统计验证集各 lead 在**物理空间**（反归一化后）的 `z250 ≥ z500 ≥ z850` 违反率与 `q850/q500 < 0` 比例；该测量**并入 `prepare` 阶段并当场设门**：违反率全 < 0.1% 即投影惰性、不写 `prepared_protocol.json`、不开跑，记 `negative-projection-inert`。**阶段 1（≈86 GPU-h，本轮主体）**：同一投影算子 `P`（物理空间对 z 三层逐列 3 点保序 PAVA + `q ≥ 0`，**无可学参数、可微、不改 `model/**`**）的三个位置——C 控制臂（上一轮已注册 typed 32k 端点，在本 attempt 内重新评分）、D 读出（同一 checkpoint 评分时过 `P`，0 训练）、E 训练内（投影 `drafts` 全部 K+1 帧并令 `forecast = P(drafts[:,-1])`）、F 软罚（同一约束作为可微代价，不投影）。四臂同参数同信息 ⇒ `arm − C` 可归因。**判据已冻结**：D 或 E 在 **48h** 上族 P（`t500,t850,u850,v850`）≥1 格同时区间改善方向排除零、跨 ≥2 通道、三 seed 同号、Δskill ≥ 0.001 即**大获全胜**；72h 也成立算**意外之喜**；仅 6/12/24h 成立**不算**通过。三分量（偏差/振幅/相关）由四臂各自的 `moment_decomposition` 给出，**不复用上一轮旧 CSV**；**分布外分层本轮不做、记 `null`**（它需要尾部标签、阈值评分与 SEDI，是独立的一轮，driver 无此路径）。**不改 `model/**`**（零 digest 变更），不用静力一致/无辐散/`d2m`（三个都有仓内实测否决），不在归一化空间投影，不做安慰剂臂。前一阶段不过，后一阶段不开。跑完即停。

## 上下文与开轮依据

完整依据见 `docs/plans/0037-physics-placement-four-quadrant.md` 与
`docs/decisions/0121-physics-placement-hard-constraint-readout.md`。执行前必读 ADR 的 D2
（三个被否决的投影及其硬证据）与 D6（训练时注入必须投影 `drafts`）、D7（必须在物理空间做）。

## 判据（训练前冻结进 protocol.json，此后不得改动）

判据的完整依据见 `docs/decisions/0121-physics-placement-hard-constraint-readout.md`
（D2 三个被否决的投影、D6 训练时注入、D7 物理空间）与
`docs/plans/0037-physics-placement-four-quadrant.md`（成本、决策门、否决的替代方案）。
本节与那两份冲突时以本文件为准；本文件冻结后取值不得在看过读数后改动。

### 四维坐标

| 维度 | 问题 | 本轮怎么答 |
|---|---|---|
| **Q1 位置** | 输入 / 结构 / 损失 / 读出 | D（读出）、E（训练内）、F（损失）；输入侧已有 0116 |
| **Q2 形式** | 软约束 vs 硬约束 | E（硬）vs F（软），同一物理知识 |
| **Q3 归因** | 物理还是容量/信息 | `P` 无可学参数、不增信息 ⇒ 三臂同参同信息 |
| **Q4 作用域** | 同分布 vs 分布外 | **本轮不答**：分布外分层是**独立的一轮**（需要尾部标签、阈值评分与 SEDI，本轮 driver 没有这条路径）。它记 `null`（未测），不得写成「已覆盖同分布」以外的任何结论 |

### 主判据：48h 即大获全胜（用户显式授权）

| 结论 | 条件 |
|---|---|
| **大获全胜** | `D` 或 `E` 在 **48h** 上，族 P（`t500,t850,u850,v850`）**≥1 格**同时区间在改善方向排除零，跨 **≥2 通道**，三 seed 同号，`Δskill ≥ 0.001` |
| **意外之喜** | 上述在 **72h** 也成立 |
| **有增量** | 仅在 6/12/24h 成立 —— **不算**主判据通过 |
| **无增量** | 任一 lead 都不成立 |

**48h 是本轮开始前由用户指定的锚点**，不是事后挑的。它也是 p4000 剂量上 t2m skill
仍显著为正、z500 已开始恶化的分界点。

### 次要判据

- **位置**：`D` vs `E` vs `F` 的相对大小
- **形式**：`E` vs `F`
- **分量**：三分解 —— 赢在偏差、振幅还是相关
- **惰性**：若 `z` 违反率为 0，`D` 必须与 C **逐位相同**

### 护栏

- **G1**：任一臂不得在 85 格中 >50% 上比 C 更差
- **G2**：`z500@72h` 相对 C 恶化 ≤5%
- **G3**：`P` 后位势一致性必须**严格改善**（违反率降到 0），否则投影没生效

**未测一律 `null`，不得记 `false` 也不得记 `true`。**

## 交付物

本轮 driver 写入 `outputs/r7_s3_physics_placement_20261130_attempt01/`：

1. `preparation_protocol.json` → `prepared_protocol.json` → `protocol.json`（冻结判据与九臂注册表）、
   `archive_receipt.json`（code.zip 与 commit 身份）。
2. `activation.json` — 阶段 0 的逐 lead 违反率表（**在 `prepare` 阶段内产生并当场设门**：
   低于 `ACTIVATION_THRESHOLD` 即 `negative-projection-inert`，不写 `prepared_protocol.json`、不开跑）。
3. 每 seed 四份 receipt：`seed{N}_control_receipt.json`（C 在本 attempt 内重评）、
   `seed{N}_readout_receipt.json`（D，与 C 同一个 checkpoint + `P`）、
   `seed{N}_trained_receipt.json`（E）、`seed{N}_penalty_receipt.json`（F）；
   任何非正常结束另有 `seed{N}_{arm}_partial_receipt.json`。
4. `readings.json` — 四臂表、`moment_decomposition`（85 格 × 三分量，逐行带 `closes` 标志）、
   `activation` 摘要、七个出口子句与 verdict。
5. `docs/R7_S3_PHYSICS_PLACEMENT_RESULT.md` — 证据页。
6. `docs/R7_EVIDENCE_INDEX.jsonl` 新行（`record_id: s3-physics-placement`）。
7. `docs/goals/main-model-climatology-campaign.md` 账本行 + `campaign-state` 前移。

**本轮明确不做、因此在证据页里必须写成「未测」的两项**：

- **阶段 1 的「重评 9 个已注册 checkpoint」**：那份 85 格三分量表由**本轮四个臂**自己的
  `moment_decomposition` 给出（C/D/E/F 各 3 seed × 5 lead = 85 格），不复用上一轮的 15 份旧 CSV。
  理由是旧 output 的 `provenance.json` 里没有 `moment_decomposition` 块，重评它会需要第二套
  评分路径，而「一套评分代码」正是 D/E/F 对比成立的前提。
- **阶段 3 的分布外分层**：没有实现，`null`。这一点在证据页与 limitations 里都必须出现。

## 预算

- 软预算 **260,000 s**；超了继续并记 `overrun`。
- 硬包络 **700,000 s**（≈194 GPU-h），只有它截断，且截断不算通过。

> **2026-11-30 冻结前更正（未看过任何读数）**：本节与 `round-spec` 原写软 144,000 s / 硬 480,000 s，
> 与三处不一致：objective 与计划 0037 §359 明写硬上限 **700,000 s**；协议层常量
> `PLANNED_SECONDS=260,000` / `HARD_CAP_SECONDS=700,000`；且冻结的预检子句
> `hard_cap_covers_waves` 要求 `HARD_CAP ≥ 2 × PER_SEED_SECONDS = 660,000 s`——**480,000 s 根本
> 不可能让那条已实测为真的子句成立**。两个旧数是从更早草稿带过来的，属于文档缺陷而非判据选择；
> 本轮在 `freeze` 被接口缺陷拒绝、attempt 目录尚未创建、任何读数都不存在时更正，因此不是事后放宽。
> 判据本身（48h 主判据、G1/G2、三 seed 同号、Δskill ≥ 0.001）一字未动。
- 预计 ≈97 GPU-h；决策门可省 ≈86。
- 时间与代价不设限（用户显式授权），账本只记账。

## 停止条件

- **阶段 0 违反率全 < 0.1%** ⇒ 立即停，记 `negative-projection-inert`，不花 86 GPU-h。
- 阶段 1 的三分量之和不闭等于现有 `rmse.csv` ⇒ 停止并修累加器，不进入阶段 2。
- 任一预检子句为假 ⇒ 不开始训练。
- 任一臂以 `null` 结束（臂缺失）⇒ `readings.json` **不得写出**，如实记未测。
- 三阶段全部完成且 `readings.json` 写出 ⇒ 立即停。
- 禁止 cron / 守护 / 会话外续跑。

## 进度

- **状态**：**`negative-projection-inert`（2026-12-01 关闭）**；0.1334 GPU-h；四科学出口全 `null`
- **已完成**：计划 0037、ADR 0121、本 brief；`P` 算子（PAVA 对 125 个整数三元组与泛型实现零差异）、惰性选择器、通道轴；三分量累加器；协议层 + `(f)` 六条全绿；verdict / assembly / driver；反证测试；**阶段 0 实测**（120 case × 5 lead，控制臂=迁移后 typed 32k 端点，纯推理）：`z` 保序违反 **0/507,000 列 × 5 lead**，`worst_violation_fraction = 0.0 < 0.001` ⇒ 冻结门触发；证据页 `docs/R7_S3_PHYSICS_PLACEMENT_RESULT.md`、索引 `record:s3-physics-placement-inert`、账本行、`campaign-state`
- **未做（且本轮不做）**：阶段 1 的 C/D/E/F 四臂、`readings.json`、`protocol.json` 冻结、`archive`。原因见下：**主判据族 `t500,t850,u850,v850` 被 `P` 改动的幅度精确为 0**，四臂在该族上会逐位相同，主判据结构上不可能成立
- **开跑前修掉的四个缺陷**（各配反证测试，均在任何读数之前）：驱动未导出 `PLANNED_SECONDS`/`HARD_CAP_SECONDS`；`protocol_fields` 缺 `single_uuid`；协议未冻结 `channel_order`；UUID 传给 `torch.device`。另把 **C 与 E/F 父统一为同一 typed 端点**——原谱系让 `arm−C` 混入一次换模型，违反本协议冻结的 `independent_arm_argument`
- **如实记的两条验证发现**（门未覆盖）：`q<0` 实测 **1.6%–6.4%**（ADR 0121 D2 的「精确 0.0」是 C1 臂，不是本控制臂）；`P` 改动 0.17%–7.75% 的列，**全部在 q，z 一处未动**
- **下一动作（S3）**：本支按预注册门关闭，**不重跑本轮的 D/E/F**。若要继续「物理放哪」这个问题，须先写新 ADR 论证一个**作用于主族通道**的约束（不得重开已否决的静力一致/无辐散/地转投影），或另开一轮把指标族改为含 `q` ——两者都不能在本轮事后改判据。**该后续已落盘为 `docs/goals/s3-physics-placement-followup.md`（同属 S3 节点，0 GPU-h 规划轮）。**

## 纪律

- 不改 `model/**`（零 digest 变更）；不改 `training/r7_long_rollout_runner.py`（597/600 行）
- 投影必须在**物理空间**做（**已实测**：物理空间三层严格保序；归一化空间两个相邻对都违反，中位数 +0.140/−1.076/−1.075）
- 训练时投影必须投影 `drafts` 的**全部 K+1 帧**并令 `forecast = P(drafts[:,-1])`；
  只投影 `forecast` 是零效果（`_draft_loss` 只用它做形状校验）
- 不用静力一致 / 无辐散 / `d2m ≤ t2m`（三个都有仓内实测否决）
- 不做安慰剂臂（`P` 无可学参数、不增信息）
- 每阶段有硬决策门：前一阶段不过，后一阶段不开
- 提交前自跑 `tools/r7_round.py commit-guard`；登记后自跑 `verify`；
  不依赖 hook 兜底；只推 `r7/weather-reasoning`；禁 main / force / merge
- 四件套 + 账本行 GPU-h 与 record 的 `metrics.gpu_hours` 对齐到 1e-4
- 统一写 `readings.json`（不是 `diagnostics.json`），含五键；
  `source_sha256` / `data_identity` 为 `null` 必须 raise
- 产物必须带 `scientific_claim: false` 并如实写 `limitations`
- **在干净 worktree 里也跑一遍测试**（2026-11-30 的教训：本机绿、CI 红 15 条）
- `report()` 与 CI 绿都不是科学结论
