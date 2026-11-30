<!-- round-node: S3 -->
<!-- round-spec: {"arm": "s3-physics-placement-followup", "driver": "scripts/study_r7_s3_projection.py", "output_stem": "r7_s3_physics_placement_followup_20261201", "control_record": "s3-physics-placement-inert", "seeds": [], "device_mode": "dual", "planned_seconds": 0.0, "hard_cap_seconds": 0.0, "test_path": ["tests/test_r7_s3_projection.py", "tests/test_r7_s3_projection_interface.py"]} -->

# S3 物理放置后续 —— 先把「什么约束才可能作用于主族」论证清楚，再谈开轮

本文件是**规划轮**的唯一执行源，机器可读的 `round-spec` 在上方。

它**不是**实验轮：本轮**不训练、不评分、不开 GPU、不冻结观测协议**。它存在的唯一理由是：
上一轮（`docs/goals/s3-physics-placement.md`）的阶段 0 证明了一件结构性的坏消息，
而下一轮要做什么必须先从那条读数里推出来、并写成 ADR，不能凭印象开一轮新的三臂实验。

## Objective（objective 单段，字符数见末）

> 以 goal 模式执行 `docs/goals/s3-physics-placement-followup.md`：在 r7/weather-reasoning 上， 处理 `docs/R7_S3_PHYSICS_PLACEMENT_RESULT.md` 留下的结构结论——硬投影 `P` 对主判据族 `t500,t850,u850,v850` 的改动**精确为 0**，因此「物理放哪」（读出/训练内/软罚）在这个约束族上 **不可能**产生任何主判据差异（0.1334 GPU-h 已实测，不是推断）。本轮**只做决策工作**： ①在 ADR 里把「什么样的物理约束才可能作用于主族通道」写成可判定的准入条件（必须无参数、 不增输入通道、在物理空间、且在真值上成立、在当前模型上非惰性）；②对候选约束逐条做**只读** 惰性预检（沿用 `scripts/r7_s3_physics_projection_probe.py` 的测量路径，不算 skill、不训练）， 把「哪些约束值得开轮」缩到 0 或 1 条；③若一条都不剩，如实记 `no-candidate-constraint` 并关闭该方向，**不为凑轮次**重开已否决的静力一致/无辐散/地转投影。任何候选约束进入正式实验轮 之前，必须另有带 round-spec 的执行 brief 与预冻结判据；本轮的产物是那份输入，不是实验本身。

> 字符数（objective 单段）：见下方 §「长度」一行的实测值。

**本条与本文件冲突时以文件为准；本文件不含任何可被事后放宽的科学判据——因为它不含科学判据。**

## 上下文与开轮依据

上一轮的结论（`docs/R7_S3_PHYSICS_PLACEMENT_RESULT.md`，`record:s3-physics-placement-inert`）：

| 事实 | 值 | 含义 |
| --- | --- | --- |
| `z` 保序违反率 | **0 / 507,000 列 × 5 lead** | 位势约束在模型上惰性 |
| `q < 0` 比例 | **1.6%–6.4%** | 湿度约束**不**惰性 |
| `P` 改动列占比 | 6/12/24/48/72h = **7.21 / 7.75 / 5.43 / 0.52 / 0.17 %** | 全部落在 `q` |
| `P` 对主族 `t500,t850,u850,v850` 改动 | **精确 0.0** | **主判据结构上不可能动** |

关键推论：**「位置」这一问题不是被否定的，而是被证明无对象。** 在 `z`/`q` 约束下，
无论把 `P` 放在读出、训练内还是软罚，主族的四臂都逐位相同。所以本方向要继续，
必须先换约束，而不是换位置。

ADR 0121 D2 已用仓内实测否决了三个候选（静力一致、无辐散、`d2m ≤ t2m`），本轮**不得**重开它们，
除非有新的、可与那三条否决证据并存的反证。

## 判据（本轮的"判据"是决策质量，不是科学效应）

本轮**没有** skill/Δskill 判据，也不产生任何科学读数。它只要求三件事可机械核对：

1. **ADR 存在且可判定**：新 ADR（编号续 `docs/decisions/`）必须把准入条件写成**逐条可打勾的清单**，
   每条附「为什么这条是必要条件」的一句话依据；不得只写定性描述。
2. **候选清单穷尽且带否决理由**：每个候选约束一行，列 `物理依据 / 无参数？ / 不增通道？ /
   真值成立？ / 当前模型非惰性？` 五列，任一列为否即记否决并写明证据来源（`docs/...md` 或实测）。
3. **惰性预检是实测而非断言**：凡标「非惰性」的候选，必须给出在本轮控制臂上的**实测违反率或改动率**，
   且测量方法可复现（脚本 + 命令），不得只写「预计会违反」。

**出口**（四态，训练前冻结于此文件）：

| 结论 | 条件 |
| --- | --- |
| `candidate-constraint-found` | 恰有 ≥1 个候选五列全为「是」，且其惰性预检有实测数字 |
| `no-candidate-constraint` | 所有候选至少一列为「否」 —— 该方向**如实关闭**，不降格开轮 |
| `blocked-needs-physics-input` | 题库里没有任何候选能同时满足五列，且缺口是**物理知识**而非工程 |
| `null` | 本轮的某个必做步骤没做完（例如预检没跑）——**不得**记成上面三态之一 |

**未测一律 `null`，不得记 `false` 也不得记 `true`。**

## 交付物

1. `docs/decisions/0122-<slug>.md` —— 约束准入条件 + 候选清单 + 逐条否决/保留理由。
2. 惰性预检的产物（若有候选）放在 `outputs/r7_s3_physics_placement_followup_20261201_*/`
   （全新排他路径），带 `scientific_claim: false` 与 `limitations`。
3. `docs/R7_S3_PHYSICS_PLACEMENT_FOLLOWUP.md` —— 证据页：决策摘要 + 候选表 + 出口值。
4. `docs/R7_EVIDENCE_INDEX.jsonl` 新行（`record_id: s3-physics-placement-followup`）。
5. `docs/goals/main-model-climatology-campaign.md` 的 §8 进度块 + `campaign-state` 前移。

**本轮明确不做**：

- 不做任何训练、评分、`evaluate_local`、`freeze`、`archive`、`stage-seeds`。
- 不写 `protocol.json`、不写 `readings.json`（本轮无臂，二者都不该存在）。
- 不重开 ADR 0121 D2 已否决的三个约束，除非附新的可并存反证。
- 不做 16-epoch、不动 0048/EMA/长 lead 权重/C1/C2/Stage R/低秩带/平衡带。
- 不改 `model/**`；不改 `training/r7_long_rollout_runner.py`。

## 预算

- **0 GPU-h**。本轮全程 CPU 只读。
- 惰性预检若需要真实 rollout，用**单 seed、120 case、5 lead** 的既有路径（上一轮实测 0.1334 GPU-h）；
  超过 **1 GPU-h** 即停并把该候选降级为「预检未完成」，记 `null` 而不是猜。
- 墙钟软预算 4 h；无硬上限（本轮无长任务）。

## 停止条件

- ADR 与候选表写完后，**无论结果是 `candidate-constraint-found` 还是 `no-candidate-constraint`**，
  本轮即停并登记；**不得**在同一轮里直接开实验。
- 任一候选的惰性预检需要超过 1 GPU-h ⇒ 该候选记 `null`，不在本轮硬跑。
- 三个已否决约束不得因"本轮需要凑出一个候选"而被重新论证为可用。
- 禁止 cron / 守护 / 会话外续跑。

## 进度

- **状态**：`ready-to-run`（规划轮，0 GPU-h，尚未产出 ADR 与候选表）
- **已完成**：上一轮的阶段 0 实测与登记（`record:s3-physics-placement-inert`；账本 0.1334 GPU-h；`campaign-state` 已前移）
- **未做**：ADR 0122、候选表、惰性预检、证据页、本轮登记
- **下一动作**：写 ADR 0122 的准入条件清单 → 填候选表 → 对保留的候选跑惰性预检 →
  按出口四态登记。恢复第一条命令 = `.venv/bin/python tools/r7_round.py state`。

## 长度

- objective 单段实测字符数：见 `docs/goals/s3-physics-placement-followup.md` 生成时的
  `check_goal_brief` 输出（本轮以该检查器为准，不在正文里自报一个可能漂移的数）。

## 纪律

- 不改 `model/**`（零 digest 变更）；不改 `training/r7_long_rollout_runner.py`（597/600 行）
- 不做安慰剂臂（本轮不训练）
- 提交前自跑 `tools/r7_round.py commit-guard`；登记后自跑 `verify`；不依赖 hook 兜底；
  只推 `r7/weather-reasoning`；禁 main / force / merge
- `check_campaign_state` 必须跑两次（不带与带 `--campaign`），并在干净 worktree 里复核
- 产物必须带 `scientific_claim: false` 并如实写 `limitations`
- 不许在未跑完时写 PASS；skip / 取消 / 排队都不算通过
