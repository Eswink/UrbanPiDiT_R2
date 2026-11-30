# S3 物理放置：阶段 0 判负，投影对位势**惰性**，对湿度不惰性 —— 本轮不开阶段 1

**状态：`negative-projection-inert`（2026-12-01）；`scientific_claim: false`；`test_read: false`；`r = 0`；0.1334 GPU-h。**
本页是阶段 0 的**执行记录**。阶段 1（C/D/E/F 四臂、≈86 GPU-h）**未开跑、未训练任何臂、未评分任何 lead**。
四个科学出口**全部 `null`**，不是 `false` 也不是 `true`。

## 1. 一句话结论

**冻结的决策门按预注册规则触发：位势保序违反率在全部五个 lead 上精确为 `0.0`，低于冻结阈值 `0.001`。**
按 brief 与 ADR 0121 D3，这是 `negative-projection-inert`：投影对位势是**惰性的**，阶段 1 不开，
`prepared_protocol.json` 已在 raise 之前写出（它是 `prepare` 阶段的门），但 `protocol.json` 未冻结、
`archive` 未执行、**零训练 GPU-h**。

同时如实记两条**验证阶段发现的、门本身没有覆盖**的事实（§4），它们不改变判定，但不写就是漏报。

## 2. 冻结了什么（读数之前）

| 项 | 值 |
| --- | --- |
| 协议 | `protocol_sha256 74c8d7d999724df2ae021723d38dd6ad75102f02b380db145452fef2a2c36493` |
| 代码 | `code_commit d98683a651d5871ff28ad175f686bca18e8324c7`、`code_zip_sha256 76c828eb…` |
| 模型 | `model_code_sha256 a6cf6bbbdb2263e7da4e50e3d15562652d24101c02a1f2c8d55ee14d5036fda0`（`model/**` 零改动） |
| 训练代码 | `training_code_sha256 3e3a9db9…` |
| 控制臂 C | **迁移后 typed 32,132-update 端点**，3,434,837 参数 / 163 张量 |
| E/F 父 | **同一 checkpoint**（见 §3） |
| 门 | `ACTIVATION_THRESHOLD = 0.001`、`ACTIVATION_SAMPLES = 120`、5 lead、seed 41 |
| 区域 | `full(65×65)`，`BOUNDARY_MARGINS`，85 格坐标 |

## 3. 开跑前修掉的四个缺陷（都不是判据改动）

阶段 0 之前 `freeze`/`prepare` 连续拒绝了四次。每一个都是**真实接口或数据谱系缺陷**，
每一个都配了反证测试，且都发生在**任何读数存在之前**：

| # | 缺陷 | 后果 | 修复 |
| --- | --- | --- | --- |
| 1 | 驱动未导出 `PLANNED_SECONDS`/`HARD_CAP_SECONDS` | `r7_round.py freeze` 直接拒绝驱动 | 重新导出，仿两个兄弟驱动 |
| 2 | `protocol_fields(DEVICE_MODE)` 缺 `single_uuid` | `freeze` 在已创建 attempt 目录后 `TypeError` | 声明 `GPU_UUID` 并传入 |
| 3 | 协议未冻结 `channel_order` | `stage prepare` 在 `projection_for` 里 `KeyError` | 从 store 冻结该顺序（三个消费者都读它） |
| 4 | 驱动把 **UUID** 传给 `select_device` | `RuntimeError: Invalid device string` | `declared_device()` 先按 UUID 钉住卡，再寻址 `cuda:0` |

### 3.1 控制臂谱系缺陷（本轮最重要的一条）

裁定为**选项 (1)**：保留 brief 原意的 C（已注册 typed 端点），用 model-only 迁移把它装到 live 修订上。
逐 seed 证明 `state_digest` 迁移前后**逐位相同**、163 张量、3,434,837 参数。

但取证同时发现：原注册表把 C/D 指向 typed 端点（3,434,837 参数），而把 E/F 的父指向 visit-gain
迁移的 **incumbent** 端点（3,286,037 参数 / 155 张量）。**三 seed 权重 digest 两两不同。**
协议自己冻结的 `independent_arm_argument` 明写 E/F 必须与 C **同参数量**，所以这会让
`arm − C` 里混入一次换模型，本轮全部归因作废。

**因此迁移后的 typed 端点现在同时充当 C 的 checkpoint 与 E/F 的父。** 这不是放宽判据，
而是让已冻结的「同参数量」那句话为真；`tests/test_r7_s3_projection.py::test_15c` 钉住它
（C 与 parent 的 `signature`、参数数、键集必须全等）。
brief 声称「三个 32k 父在 live tree 上全部加载成功」只对 incumbent 成立，这句已在下方 limitations 里更正。

## 4. 阶段 0 读数（实测，唯一有数字的一节）

### 4.1 冻结门所测的量

seed 41，控制臂迁移后端点的**纯推理** rollout，120 case × 5 lead，物理空间（反归一化后）统计：

| lead | 列数 | `z` 保序违反 | 违反率 | `q < 0` 比例 |
| ---: | ---: | ---: | ---: | ---: |
| 6 h | 507,000 | **0** | **0.000000** | 0.0584 |
| 12 h | 507,000 | **0** | **0.000000** | 0.0640 |
| 24 h | 507,000 | **0** | **0.000000** | 0.0451 |
| 48 h | 507,000 | **0** | **0.000000** | 0.0156 |
| 72 h | 507,000 | **0** | **0.000000** | 0.0183 |

`worst_violation_fraction = 0.0 < 0.001` ⇒ `projection_is_inert: true` ⇒ `negative-projection-inert`。

### 4.2 门没有覆盖、但必须记的两条

**(a) `q < 0` 不是 0.0。** ADR 0121 D2 写「C1 实测模型负值比例**精确 0.0**」。本次在**本轮控制臂
（typed 端点）**上实测到 **1.6%–6.4%**（按 lead），单 case 最高 14.9%。量级极小
（min ≈ −3.3e-4 … −1.3e-4 kg/kg），但**确实为负**。两个 ADR 数字来自不同臂（C1 vs typed），
本节不据此断言 ADR 错，只记：**在当前控制臂上，湿度约束不是惰性的。**

**(b) 因此 `P` 整体上不是惰性的 —— 只有它对位势的那一半是。** 在 6 个 case 上直接分解 `P` 的
改动来源（lead × 列）：

| lead | 列数 | `q` 被改 | `z` 被改 | 其它通道被改 |
| ---: | ---: | ---: | ---: | ---: |
| 6 h | 25,350 | 1,828（**7.21%**） | **0** | 0 |
| 12 h | 25,350 | 1,965（**7.75%**） | **0** | 0 |
| 24 h | 25,350 | 1,376（5.43%） | **0** | 0 |
| 48 h | 25,350 | 131（0.52%） | **0** | 0 |
| 72 h | 25,350 | 44（0.17%） | **0** | 0 |

**关键补充：`P` 对主族 P（`t500,t850,u850,v850`）的最大改动精确为 `0.0`**（6 h 与 72 h 各测 4 case）。
也就是说：`P` 只动 `z850/z500/z250`（从不）与 `q850/q500`（最多 7.75%），**主族一个元素都不动**。

### 4.3 独立复核（不接受 0.0 的表面值）

0.0 是那种「可能是真的、也可能是探针没跑」的数，所以直接复核了三次：

1. **重跑 rollout 看物理量**：3 个 case × 48 h，`z850 < z500` 与 `z500 < z250` 均为 **100%**，
   `z850 > z500` 与 `z500 > z250` 计数均为 **0**；均值 15,027 / 54,905 / 101,642 m²s⁻²，
   离边界极远（真值极值互不相交：max(z850)=16,299 < min(z500)=49,031 < min(z250)=93,041）。
2. **阈值实现核对**：`q ≥ 0` 等价于归一化 `≥ −mean/std`；实测 `to_physical(−mean/std)` 对
   q850/q500 分别精确回到 `0.000e+00`。阈值写法正确（`−mean/std`，不是 0）。
3. **探针确实前向过**：`activation.json` 每个 lead 都有 `n_columns = 507,000`（120 case × 4,225 格）
   与 `n_cases = 120`，不是空跑。

结论：**0.0 是真的**，不是探针缺陷。

## 5. 为什么不改判据继续

- 冻结门只看位势保序。若改成「看 `q` 违反率」，那是**事后换判据**——brief 与 ADR 0121 D3 都禁止，
  用户也明确「任何情况下不得事后放宽」。
- 就算开阶段 1，**主判据族 P 是 `t500,t850,u850,v850`**，而 §4.2(b) 已实测 `P` 对这四个通道的
  改动**精确为 0**。四臂在这个族上会**逐位相同**，`Δskill` 恒为 0，主判据在结构上不可能成立。
  这不是「没测到」，是**可以在 0.13 GPU-h 内证明的不可能**。
- 软罚臂 F 虽然通过可微代价进入梯度、可能改动主族，但 brief 明写它**不承担主判据**。

因此阶段 1 不是「被跳过」，而是**已被阶段 0 的读数判定为无意义**。这是 brief 设计门时预期的分支，
代价 0.1334 GPU-h 而不是 86。

## 6. 出口

| 出口 | 值 | 依据 |
| --- | --- | --- |
| 主判据（48 h） | **`null`** | 未训练、未评分；且 §4.2(b) 表明主族不可能被 `P` 改动 |
| 奖励（72 h） | **`null`** | 同上 |
| 位置（D vs E vs F） | **`null`** | 未测 |
| 形式（E vs F） | **`null`** | 未测 |
| 三分量 | **`null`** | 无评分，故无 `moment_decomposition` |
| G1 / G2 护栏 | **`null`** | 无臂 |
| 分布外分层 | **`null`** | 本轮不做（独立一轮，driver 无此路径） |
| 惰性（`D` 逐位等于 C） | **未测** | D 未运行；但 `P` 对主族改动为 0 已实测 |

**未测一律 `null`，不记 `false` 也不记 `true`。**

## 7. limitations（如实）

- **四个科学出口全部 `null`**：没有训练任何臂、没有评分任何 lead、没有写 `readings.json`
  （brief 明写「任一臂以 `null` 结束 ⇒ `readings.json` 不得写出」）。
- **brief 的父迁移前提只对 incumbent 成立**：它声称三个 32k 父「在 live tree 上全部加载成功」，
  实测仅 incumbent 如此；typed 端点在开跑时不可加载，本轮为此新做了 model-only 迁移
  （`scripts/migrate_r7_s3_typed_endpoints.py`，逐 seed `state_digest` 相等已证）。
- **控制臂谱系与原注册表不同**：C/D 仍指 typed 端点，但 E/F 的父由 incumbent 改为同一 typed 端点。
  理由是冻结的 `independent_arm_argument` 要求同参数量；这是一次**开跑前的谱系更正**，
  不是判据修改，且已在 §3.1 与提交信息里留痕。
- **`q` 惰性在 ADR 与本轮之间不一致**：ADR 0121 D2 引 C1 的「精确 0.0」，本轮 typed 控制臂实测
  1.6%–6.4%。两个数来自不同臂，本页不裁决谁对，只记当前控制臂不是惰性。
- **阶段 0 只测了 seed 41**：这是 brief 与冻结代码的规定（`activation(..., SEEDS[0], ...)`）。
  seed 42/43 未测，故「三 seed 都惰性」是**推断**而非实测。
- **`t500/t850/u850/v850` 改动为 0 的结论来自 4 个 case × 2 个 lead 的抽样**（§4.2b），
  不是全 1,447 case。但 0 改动若在全量上不成立，需要 `P` 触碰这四个通道——而 `P` 的代码路径
  （`height_indices` + `humidity_indices`）在结构上不触碰它们，§4.2b 与代码一致。
- **本页不含任何训练、评分或技能声明**；`scientific_claim: false`、`test_read: false`、`r = 0`，
  未读 2023 test。

## 8. 复现

```bash
python scripts/migrate_r7_s3_typed_endpoints.py          # 0 GPU-h，三次 state_digest 相等
python scripts/r7_s3_projection_protocol.py --preflight-only   # f_preflight_passed: true（六条）
python tools/r7_round.py freeze                          # 写 preparation_protocol.json
python tools/r7_round.py stage prepare                   # 跑阶段 0；本页读数的唯一来源
```

驱动在 `projection_is_inert` 为真时**主动 raise**，故 `stage prepare` 的 `exit_code = 1` 是**预期行为**，
`activation.json` 与 `prepared_protocol.json` 是它留下的全部产物；`protocol.json`、`archive_receipt.json`、
`readings.json` 均不存在，且**不应存在**。

## 9. 下一项任务

若要继续「物理信息放哪才有用」这个问题，阶段 0 已经把选项收窄到一条：**主族 P 不被 `P` 触碰**，
所以任何只作用于 `z`/`q` 的硬投影对主判据都是结构零效果。可行的后续不是重跑本轮的 D/E/F，而是：

1. 把约束换成**直接作用于主族通道**的物理关系（例如 `t`/`u`/`v` 之间的热成风或地转关系）——
   但那需要新的 ADR 论证它「无参数、无新增信息」，且不得重开已否决的静力一致/无辐散/地转投影；
2. 或改问「`q` 截断本身是否有用」——把指标从主族 P 换成含 `q` 的族，但那要**新的一轮**重新冻结判据，
   不能在本轮事后改。
