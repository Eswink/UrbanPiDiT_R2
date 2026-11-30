# 规模阈值

**两套数字，两种强度。** 目标态（R-019、R-019b、R-020、R-021、R-022、R-023）是 C 类，
只报告、不阻断；两条**硬上限**（R-051 单文件行数、R-052 函数体长度）是阻断规则，
越线者以精确路径列入冻结例外清单，清单只许缩小（见 `docs/decisions/0022`）。

阈值来源：项目**没有**配置 ruff/black/mypy/flake8（见 E-080），因此没有既有数字可继承。
下面的数值按实测分布推导，可复算：`python tools/check_conventions.py --report`。

**2026-11-01 Track 1 R2（气候态锚异常反馈，匹配算力）复算（提交集合实测）**：R-021 **130→131**、
R-019b **1131→1132**；R-019=1、R-020=67、R-022=67、R-023=47 保持。
本轮新增四个 `.py` 文件，只有一个越过 400 行目标带：`scripts/study_r7_s3_anchor_feedback_65x65.py`
（**591** 行，>400 目标、**≤600 硬限 R-051 通过**，两臂只差 `anomaly_feedback` 一个布尔的驱动）；
另三个 `tests/test_r7_s3_anchor_feedback_65x65.py`（351）、`scripts/r7_s3_anchor_feedback_parent.py`（173）、
`scripts/r7_s3_anchor_feedback_support.py`（154）均在目标带内。R-019b 的 1 处增长在驱动的
`frozen_constants` 长字面量里。**未改规则级别、阈值或冻结例外清单。**

**2026-11-01（同日补记 a，R2 的 0067 清单收窄）**：R2 驱动把执行清单从继承 wide 轮的 202 项 glob
改为**本轮 import 闭包 91 项**，测试补齐 0067 第 5 条要求的反证 ⇒
`tests/test_r7_s3_anchor_feedback_65x65.py`（351→**407** 行，越过 400 目标带、≤600 硬限通过）且
驱动 591→**596** 行（仍在 R-051 内）⇒ R-021 130→**131**、R-019b 1131→**1132**（驱动的长字面量）；
R-019=1、R-020=67、R-022=67、R-023=47 保持。清单收窄本身是 0067 的目标态，**不是**规模回归。

**2026-11-01（同日补记 b，决策 0076 的 skip 守卫）**：
`tests/test_r7_static_covariates_wiring.py`（399→**411** 行，越过 400 目标带）为 8 条
「需要归档 spec」的测试加具名 skipif 守卫 ⇒ R-021 **131→132**；其余计数保持。
守卫不改任何断言，**不是**规模回归。

**2026-11-03 Track 1 R4（位置保留，零起点 + 冻结前向敏感度）复算（提交集合实测）**：
R-021 **133→135**、R-023 **47→48**；R-019=1、R-019b=1132、R-020=67、R-022=67 保持。
本轮新增五个 `.py` 文件，其中**两个**越过 400 行目标带、**都在 R-051 硬限内**：
`tests/test_r7_s3_position_retention_65x65.py`（**541** 行）、
`scripts/study_r7_s3_position_retention_65x65.py`（**473** 行，两臂只差 `typed_evidence_mode`
一个聚合模式的驱动）。另三个在目标带内：`scripts/r7_s3_position_retention_protocol.py`（311）、
`tests/test_r7_s3_position_retention_65x65_router.py`（166）、
`tools/build_round_code_archive.py`（117 行 + 其 86 行测试）。
R-023 保持 47：写测试时 `_receipts` 一度有 9 个关键字参数，已改为三个字典参数（仍在 8 以内），
因为那是**测试脚手架**的形状而不是被测接口，不值得占用一处目标态名额。
**未改规则级别、阈值或冻结例外清单**；R-019b 未增长。

**2026-11-08 S3 Stage C2 复算（提交集合实测）**：R-021 **135→136**；R-019=1、R-019b=1132、
R-020=67、R-022=67、R-023=47 保持。
唯一新增越线文件是 `scripts/r7_s3_derivative_matching_c2_protocol.py`（**404** 行，
越过 400 目标带 4 行，**远在 R-051 的 600 行硬限内**）。它是本轮驱动/协议拆分后的协议层，
与 `study_r7_s3_derivative_matching_c2.py`（268 行）合计仍远低于拆分前单文件的 598 行
——即**拆分本身达成了目标**，只是协议层比理想值多 4 行。
**这 4 行当前不能消掉，原因具名**：该文件的 SHA256 已被在跑的 C2 `attempt04` 钉进
`execution_files_sha256`（`3f1d8e37…`），而 `validate_protocol` 会逐文件校验；
就地缩小会让**约 500 GPU-h 的在跑轮次身份失效**，绕开该校验又是明令禁止的。
⇒ 按本文件的既有惯例**记录计数并写明理由**，**不改阈值、不改规则级别、不加冻结例外**。

**2026-11-08（同日晚，修正 marker 的一处陈旧值）**：上面的 `<!-- measured -->` 标记里
**R-023 写的是 47，checker 在父提交上就已经报 48**。这不是本轮引入的漂移，也不只是文风：
`tests/test_check_conventions.py::test_size_report_counts_match_the_checker` 会逐个规则
比对 marker 与 checker 输出，R-023 因此**在 `ffd24ef` 之后一直是红的**（`ffd24ef` 的正文
明确写了「R-023 47→**48**」，但只改了散文、没改 marker）。本轮在**父提交的 worktree**
上实测六个计数（R-019=1、R-019b=1132、R-020=67、R-021=135、R-022=67、**R-023=48**），
再在提交集合上实测**完全相同**，确认本条新增的 `tools/reproduce_c1_model_comparison.py`
与 `tests/test_reproduce_c1_model_comparison.py` **贡献 0 个 finding**；本次只把 marker
的 47 改成 **48**，不改任何阈值、级别或例外。
**代价如实记**：这条在 `ffd24ef` 到本节之间一直是红的，说明「改散文不改 marker」这个动作
**没过预提交闸门**——闸门跑的是阻断规则，而 R-023 是 C 类报告规则，只有测试会抓它。
换句话说，**这类陈旧只能靠 pytest 发现，不能靠 `check_conventions.py` 退出码发现**。
**C2 跑完并登记后**该文件应缩回 ≤400 行，届时本计数应回到 135；届时必须一并更新本标记。

**2026-11-08 同日回到 135（条件比预期早满足，理由必须写清）**：R-021 **136→135**。
`attempt04` 的 `seed` 阶段被我**主动终止**（见决策 0098：读数阶段有三处必然失败，
继续跑约 14 GPU-h 也只会得到零读数），因此**钉住该文件的那份协议不再是活轮次**，
上面那条「缩回会让在跑轮次身份失效」的理由随之消失。于是
`scripts/r7_s3_derivative_matching_c2_protocol.py` **404→400** 行
（压缩模块 docstring、`preflight` docstring 与一处三行注释，**无任何逻辑改动**），
新增的测试也**恰好停在 400 行**（`tests/test_r7_s3_derivative_matching_c2.py` 399 行）。
**这不是事后放宽**：阈值、规则级别与冻结例外清单一字未动，两个文件现在都在目标带内。
下一次 `attempt05` 会**重新**把 400 行的协议钉进它的 `execution_files_sha256`，
届时若再改动仍须按上一条的办法处理——**这个坑会随每轮重开重现**。

<!-- measured: R-019=1 R-019b=1132 R-020=67 R-021=156 R-022=69 R-023=55 -->

> 2026-11-30：R-021 152→156、R-023 53→55。来源是物理位置轮新增的四个文件越过 400 行目标态
> （`scripts/r7_s3_projection_protocol.py` 562、`scripts/r7_s3_projection_verdict.py` 479、
> `scripts/study_r7_s3_projection.py` 552、`tests/test_r7_s3_projection.py` 566）。
> 四个都在 R-051 的 600 硬上限之内，只是越过 400 的报告线；这是 C 类目标态计数，不阻断。

**2026-11-16 typed-evidence 预算轮筹备（提交集合实测）**：R-021 **142→144**、R-022 **68→69**、
R-023 **48→50**（新增 `scripts/r7_s3_typed_budget_protocol.py` 500 行、
`scripts/r7_s3_typed_budget_preflight.py` 236 行、`scripts/r7_typed_budget_verdict.py` 256 行、
`scripts/study_r7_s3_typed_budget.py` 392 行、`scripts/r7_s3_dose_probe.py` 280 行、
`tests/test_r7_s3_typed_budget.py` 321 行）。全部 5 个代码文件都**低于 R-051 的 600 行阻断上限**
与 R-052 的 200 行函数上限；超 C 类 400 行目标态的只有协议（500）与 driver（392 不含）——
**这是报告级目标态偏移，不是阻断违规**，如实记在此处而不改写阈值。
R-019=1、R-019b=1132、R-020=67 保持。协议原为 650 行（**超 R-051 硬上限**），
已按职责拆出 (f) 预检到独立模块、降到 500 行——**拆的是关注点不是数字**。

**2026-11-13 城市静态三臂消融复算（提交集合实测）**：R-021 **140→142**（新增
`scripts/r7_urban_static_ablation_protocol.py` 595 行、`scripts/r7_urban_static_placebo.py` 314 行、
`tests/test_r7_urban_static_ablation.py` 485 行——后两个超过 C 类 400 行目标态，两个代码文件均
**低于 R-051 的 600 行阻断上限**）；R-020 曾因 `frozen_constants` 函数体 103 行一度升到 68，已拆成 `_static_block` / `_factor_block` / `_recipe_block` / `_checkpoint_block` / `_arm_block`
后回到 67（最终实测仍为 67）。R-019=1、R-019b=1132、R-022=68、R-023=48 保持。

**2026-11-12 S3 物理信息阶梯 Step A 复算（提交集合实测）**：R-021 **138→139**；
R-019=1、R-019b=1132、R-020=67、R-022=68、R-023=48 保持。
本轮新增的 `.py` 里只有一个越过 400 行目标带：
`scripts/r7_s3_spectral_geometry_a_protocol.py`（**502** 行，>400 目标、**≤600 硬限 R-051 通过**，
装的是 Step A 的全部冻结常量、`beta_j` 钉住表、(e) 预检与剂量裁决，
与 `scripts/r7_s3_derivative_matching_c2_protocol.py` 同形）。
`scripts/study_r7_s3_spectral_geometry_a.py`（370）、`scripts/r7_s3_gap_decay_and_beta.py`（390）
在目标带内。
**一条就地更正**：`tests/test_r7_s3_spectral_geometry_a.py` 在加了两条真 CUDA 反证测试后
涨到 **446** 行、越过 400 目标带（CI 的 `test_size_report_counts_match_the_checker` 因此变红，
实测标记 139 而检查器报 141）⇒ 已把「协议常数 + 剂量裁决」那组测试**逐字搬迁**到
`tests/test_r7_s3_spectral_geometry_a_protocol.py`（112 行），原文件回落到 **357** 行。
**没有删除或弱化任何断言**，两个文件现在都在目标带内，R-021 = **140**（139 + 新协议模块 1 个）。
`training/r7_spectral_geometry.py` 因新增逐变量 AMSE 与 β 加权从 **381→457** 行
（仍在 R-051 内，**未改** rule 级别或阈值）。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-27 S3 城市静态协变量轮复算（提交集合实测）**：R-021 **128→129**；
R-019=1、R-019b=1131、R-020=66、R-022=67、R-023=47 保持。
本轮新增 4 个 `.py` 文件，其中只有一个越过 400 行目标带：
`scripts/r7_urban_static_round.py`（**586** 行，>400 目标、**≤600 硬限 R-051 通过**，
六子命令的数据轮驱动）；另三个 `data/download/urban_static_sources.py`（308）、
`data/preprocess/urban_static_aggregate.py`（321）、
`tests/test_r7_urban_static_round.py`（198）均在目标带内，故 R-020/R-022/R-023 不变，
R-019b 也未增长。**未改规则级别、阈值或冻结例外清单。**

**2026-10-26 R1（匹配算力年份覆盖重估轮）复算（提交集合实测）**：R-021 **126→128**、
R-019b **1121→1131**；R-019=1、R-020=66、R-022=67、R-023=47 保持。
本轮新增两个 >400 目标、≤600 硬限的文件：
`scripts/study_r7_s3_fy_year_coverage_matched.py`（**578** 行，R-051 通过）与
`tests/test_r7_s3_fy_year_coverage_matched.py`（**516** 行，R-051 通过）；另一个新文件
`scripts/r7_s3_fy_year_coverage_matched_support.py`（58 行）远在目标带内，
它的 10 处 R-019b 命中里最长的一条 213 字符**已按硬上限拆成两段相邻字面量**（值不变），
因此 R-019 保持 1；R-019b 的 10 处增长分布在驱动与 support 两个文件里。
**更正上一窗口的漂移**：本页原先记的 R-021=125 在**提交集合**上已经是 **126**
（上一窗口新增的 `scripts/study_r7_s4_fy_2016_confirmation.py` 使计数 +1，但标记未同步）⇒
`tests.test_check_conventions::test_size_report_counts_match_the_checker` 在本轮开工时**已经是红的**，
本轮按提交集合一并更正。
**注意**：登记提交会新增证据页 `docs/R7_S3_FY_YEAR_COVERAGE_MATCHED_RESULT.md`；
本页只统计 `.py` 文件（`iter_py` 只走 `.py`），故 .md 证据页不影响本页数字，
但若登记轮再新增 `.py` 文件，标记必须在那次提交里复算。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-23 训练年份覆盖轮复算（提交集合实测）**：R-021 **124→125**、R-019b **1113→1121**；
R-019=1、R-020=66、R-022=67、R-023=47 保持。
本轮只新增一个 >400 目标、≤600 硬限的文件：`scripts/study_r7_s3_fy_year_coverage.py`（**600** 行，
与上一轮同族的驱动同规模；它是月度覆盖轮驱动的年份轴版本）。另外 8 处 R-019b 增长全部落在同一文件里
（该驱动的 `LIMITATIONS` 与冻结常量表为了留在 600 行硬限内用了较长的单行），
`scripts/build_r7_s3_fy_year_manifests.py`（145）、`scripts/build_r7_s3_fy_multiyear_source.py`（199）、
`scripts/build_r7_s3_fy_year_d2_reference.py`（96）、`tests/test_r7_s3_fy_year_coverage.py`（303）
四个新文件均为 0 处 >120 行、0 处 >400 行。
CI 在提交 `b868a6a` 上正是以
`tests.test_check_conventions::test_size_report_counts_match_the_checker` 失败（标记仍是旧值），
本页按提交集合更正。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-21 SAM（sharpness-aware minimization）驱动复算（提交集合实测）**：R-021 **120→124**；
R-019=1、R-019b=1113、R-020=66、R-022=67、R-023=47 保持。
**更正**：实现者最初记的是 121，那是在三个新文件**尚未进入跟踪集合**时测的——
`check_conventions` 把未跟踪文件的命中标为 `tolerated`，而
`test_size_report_counts_match_the_checker` 只数 `not hit.tolerated`，于是同一棵树在
`git add` 前后差 3。提交后这三个文件进入跟踪集合，R-021 的真实值是 **124**；CI 在提交
`1b3bc4d` 上正是以 `R-021: size-thresholds.md says 121, the checker reports 124` 失败。
此后本页数字一律按**提交集合**记录。
本轮新增三个 >400 目标、≤600 硬限的文件：`scripts/study_r7_s3_sharpness_aware_minimization.py`
（548 行）、`tests/test_r7_s3_sharpness_aware_minimization_protocol.py`（539 行）、
`tests/test_r7_s3_sharpness_aware_minimization.py`（471 行）。第 4 处增长落在**共享**文件
`training/r7_long_rollout_runner.py`（355→**403** 行，
>400 目标但远低于 R-051 的 600 硬限）：新增 `sam_rho` 加性开关、`_rollout`、两个轴/声明守卫
与 SAM 分支；为不新增 R-020 命中，SAM 的契约/报告字段已移入 `training/r7_sam.py`
（`sam_semantics`，215 行，目标带内），因此 `fine_tune_long_rollout` 仍在 100 行目标带内。
`scripts/r7_s3_sharpness_aware_minimization_parent.py`（223 行）、
`..._support.py`（337 行）、`..._text.py`（97 行）均在 400 行目标带内。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-21 FY annual-coverage 驱动复算（暂存集合实测，跨轮）**：R-019 **0→1**、R-019b
**1106→1113**、R-021 **119→120**；R-020=66、R-022=67、R-023=47 保持。增长来自同分支的
`scripts/study_r7_s3_fy_annual_coverage.py`（600 行；>400 目标、=600 R-051 硬限）与
`tests/test_r7_s3_fy_annual_coverage.py` 的 7 处长行（其中 1 处 >200）。该文件不属于本轮
tendency-input 因子；此处只同步实测计数，**未改规则级别、阈值或冻结例外清单**。

**2026-10-21 tendency-input 驱动复算（暂存集合实测）**：R-021 **117→119**；R-019=0、R-019b=1106、
R-020=66、R-022=67、R-023=47 保持。R-021 的两处增长来自本轮新增的
`scripts/study_r7_s3_tendency_input.py`（531 行）与
`tests/test_r7_s3_tendency_input_protocol.py`（505 行），两者均 >400 目标、≤600 硬限。
`tests/test_r7_s3_tendency_input.py`、`scripts/r7_s3_tendency_input_parent.py`、
`scripts/r7_s3_tendency_input_support.py` 与 `scripts/r7_s3_tendency_input_text.py` 均在 400 行
目标带内；模型改动只增加 4 行（`model/process_forecast_r7.py` 552 行，R-052 200 行硬限内）。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-20 gradient-surgery 驱动复算（暂存集合实测）**：R-021 **115→117**、R-022 **66→67**；
R-019=0、R-019b=1106、R-020=66、R-023=47 保持。R-021 的两处增长来自本轮新增的
`scripts/study_r7_s3_gradient_surgery.py`（522 行）与
`tests/test_r7_s3_gradient_surgery_protocol.py`（491 行），两者均 >400 目标、≤600 硬限；
R-022 的唯一增长是 `tests/test_r7_s3_gradient_surgery_protocol.py` 中
`test_validate_protocol_rejects_tampered_blocks_budget_and_digest` 的 7 层嵌套（上限 5）。
`tests/test_r7_s3_gradient_surgery.py`（371 行）、`scripts/r7_s3_gradient_surgery_support.py`
（302 行）、`scripts/r7_s3_gradient_surgery_text.py`（80 行）与
`training/r7_gradient_surgery.py`（207 行）均在 400 行目标带内；最长函数体在 R-052 200 行硬限内。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-20 decoder-anchor 驱动复算（暂存集合实测）**：R-021 **113→115**、R-022 **65→66**；
R-019=0、R-019b=1106、R-020=66、R-023=47 保持。R-021 的两处增长来自本轮新增的
`scripts/study_r7_s3_decoder_base_anchor.py`（505 行）与
`tests/test_r7_s3_decoder_base_anchor.py`（513 行），两者均 >400 目标、≤600 硬限；
R-022 的唯一增长是 `tests/test_r7_s3_decoder_base_anchor_protocol.py` 中
`test_validate_protocol_rejects_tampered_blocks_budget_and_digest` 的 7 层嵌套（上限 5）。
全部新文件最长函数体在 R-052 200 行硬限内；`scripts/r7_s3_decoder_base_anchor_parent.py`（289 行）、
`scripts/r7_s3_decoder_base_anchor_support.py`（292 行）、
`tests/test_r7_s3_decoder_base_anchor_protocol.py`（307 行）与
`scripts/r7_s3_decoder_base_anchor_text.py`（60 行）均在 400 行目标带内。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-19 EMA 权重平均驱动复算（暂存集合实测）**：R-019b **1098→1106**、R-021 **111→113**；
R-019=0、R-020=66、R-022=65、R-023=47 保持。净增长来自本轮新增
`scripts/study_r7_s3_ema_weight_averaging.py`（599 行；>400 目标、≤600 硬限）、
`tests/test_r7_s3_ema_weight_averaging.py`（588 行；>400 目标、≤600 硬限）与
`scripts/r7_s3_ema_weight_averaging_text.py`（60 行）。驱动/测试均未越过 R-051，最长函数体在
R-052 200 行内。**未改规则级别、阈值或冻结例外清单。**

**2026-10-19 多卡调度回退修复复算（暂存集合实测）**：R-020 **65→66**、R-023 **46→47**；
R-019=0、R-019b=1098、R-021=111、R-022=65 保持。唯一来源是
`tools/r7_round_stages.py` 的 `run_stage` 新增可选 `gate` 参数（参数数 8→9，命中 R-023）且函数体
100→103 行（命中 R-020）；这是把“首选卡被邻接预留门拒绝后改试另一张空闲卡”的编排修复，
**不改实验协议、冻结门或归档代码**。两条均为 C 类目标态、只报告不阻断；
R-051 单文件 538 行、R-052 最长函数体 103 行均在硬限内。**未改规则级别、阈值或冻结例外清单。**

**2026-10-19 spatial-gradient-loss 驱动复算（暂存集合实测）**：R-019b **1078→1098**、R-021 **109→111**；
R-019=0、R-020=65、R-022=65、R-023=46 保持。净增长来自本轮新增的
`scripts/study_r7_s3_spatial_gradient_loss.py`（586 行；>400 目标、≤600 硬限；最长函数体在 R-052 200 行内）、
`tests/test_r7_s3_spatial_gradient_loss.py`（600 行；>400 目标、≤600 硬限）与
`scripts/r7_s3_spatial_gradient_loss_text.py`（44 行；把长 prose 常量移出驱动以守住 R-051；启用 postponed
annotations）。**R-019 保持 0**：初版 10 行 >200 已换行，未把硬上限写成例外。**未改规则级别、阈值或冻结例外清单。**

**2026-10-18 K 草稿监督组织驱动复算（暂存集合实测）**：R-019b **1053→1078**、R-021 **107→109**；
R-019=0、R-020=65、R-022=65、R-023=46 保持。净增长只来自本轮两个新文件：
`scripts/study_r7_s3_supervision_organization.py`（582 行）与
`tests/test_r7_s3_supervision_organization.py`（534 行），两者均 >400 目标、≤600 硬限，
最长函数体在 R-052 200 行硬限内；驱动的 25 行设计/判据文本常量落在 R-019b 的 120–200 目标带内，
测试文件无此类长行。`training/r7_long_rollout_runner.py` 新增的 `draft_supervision` 参数
通过既有 `_contract`/`fine_tune_long_rollout` 传递，未新增 R-023 命中。**未改规则级别、阈值或
冻结例外清单。**

**2026-10-18 dense-step 监督驱动复算（暂存集合实测）**：R-019b **1030→1053**、R-021 **105→107**；
R-019=0、R-020=65、R-022=65、R-023=46 保持。净增长只来自本轮新实验入口
`scripts/study_r7_s3_dense_step_supervision.py`（600 行，在 R-051 600 行硬限内；23 行落在
R-019b 的 120–200 目标带内，最长函数体在 R-052 200 行硬限内）与其 CI-safe 测试
`tests/test_r7_s3_dense_step_supervision.py`（409 行，>400 目标、≤600 硬限；无 120–200 字符长行）。
驱动复用注册的 2400 剂量/父状态与 H-D 控制臂，只把 12 步物理权重从 5 个稀疏端点改成 12 步均匀、
总权重保持 3.0。**未改规则级别、阈值或冻结例外清单。**

**2026-10-15 H-D 锚隔离驱动 + 并发 FY 采集复算（暂存集合实测）**：R-021 **101→105**、R-020 **64→65**、R-023 **45→46**；
R-019=0、R-019b=1030、R-022=65 保持。**四个增量里只有两个来自本轮 H-D**，另两个属于
**同一时段并发运行的 FY 全年采集会话**（其文件已由该会话提交），必须分开记，否则将来会把它们
错算到 H-D 头上：

- **H-D（本会话）**：`scripts/study_r7_s3_anchor_isolation.py`（589 行）与
  `tests/test_r7_s3_anchor_isolation.py`（561 行），均 >400 目标、≤600 硬限、最长函数体在 R-052
  200 行硬限内、无 120–200 字符长行。同轮新增的 `scripts/r7_s3_anchor_table_build.py`（235 行）与
  `scripts/r7_s3_anchor_isolation_parent.py`（268 行）在 400 目标带内。**R-020 的 +1 不属于 H-D**：
  该规则的新命中里没有 `r7_fy`/`anchor`/`isolat` 任一文件。
- **并发 FY 采集会话**：`scripts/r7_fy_batch_download.py`（547 行）与
  `tests/test_r7_fy_acquisition.py`（461 行）越过 400 目标，贡献 R-021 的另外 +2、R-020 的 +1
  与 R-023 的 +1（新增的多参数函数）。

**未改规则级别、阈值或冻结例外清单。**

**2026-10-15 H-C 全局混合驱动复算（暂存集合实测）**：R-021 **99→101**；
R-019=0、R-019b=1030、R-020=64、R-022=65、R-023=45 保持。净增长来自两个新文件
`scripts/study_r7_s3_global_mixing.py`（580 行）与 `tests/test_r7_s3_global_mixing.py`（574 行），
两者都 > 400 目标但 ≤600 硬限、最长函数体在 R-052 200 行硬限内、无 120–200 字符长行；
驱动复用注册的 2400 剂量驱动、只把主干出口的一条 context-mixing 层切成 global/local 两臂。
同轮新增的 `model/global_mixing_r7.py`（92 行）与 `scripts/r7_s3_global_mixing_parent.py`（250 行）
在 400 目标带内；`model/process_forecast_r7.py` 537 行（只加 3 行注释＋一次调用，并把 H-C
构造压到 1 行以守住 R-052 200 行硬限）。**未改规则级别、阈值或冻结例外清单。**

**2026-10-12 轮次登记工具 commit-register 复算（暂存集合实测）**：R-021 **91→93**；
R-019=0、R-019b=1028、R-020=64、R-022=65、R-023=45 保持。净增长来自本轮工程改动
`tools/r7_round_stages.py`（362→416 行：新增 `commit_register`、把 `commit_round` 抽成共享的
`_commit_declared`、nothing-to-commit 容忍；>400 目标、≤600 硬限）与
`tests/test_r7_round_stages.py`（347→428 行：新增 8 例注册提交反证）。两者均在 R-051/R-052 硬限内、
无 120–200 字符长行。**未改规则级别、阈值或冻结例外清单。**

**2026-10-12 主干容量深度驱动复算（暂存集合实测）**：R-021 **89→91**；
R-019=0、R-019b=1028、R-020=64、R-022=65、R-023=45 保持。净增长来自新实验入口
`scripts/study_r7_s3_capacity_depth.py`（585 行 > 400 目标、≤600 硬限；最长函数体在 R-052 200 行
硬限内；无 120–200 字符长行）与其 CI-safe 测试 `tests/test_r7_s3_capacity_depth.py`（406 行，
同样落在 400 目标带内）。驱动复用注册的 2400 剂量驱动、只把主干深度 `depth` 4→8，并按冻结的
identity-gated 规则把 depth-4 父状态扩成 depth-8（新增块镜像块 `i-4`、输出投影清零），
逐 seed 在固定合成批上验证编码器逐位一致。**未改规则级别、阈值或冻结例外清单。**

**2026-10-09 推理深度 K 4→8 驱动复算（暂存集合实测）**：R-021 **88→89**；
R-019=0、R-019b=1028、R-020=64、R-022=65、R-023=45 保持。净增长只来自新实验入口
`scripts/study_r7_s3_reasoning_depth.py`（448 行 > 400 目标、≤600 硬限；最长函数体在 R-052 200 行
硬限内；无 120–200 字符长行），它复用注册的 2400 剂量驱动、只把推理深度 K 从 4 提到 8；
新测试 `tests/test_r7_s3_reasoning_depth.py`（356 行）未引入任何 C 类命中。
**未改规则级别、阈值或冻结例外清单。**

**2026-10-09 长 lead 权重驱动复算（暂存集合实测）**：R-021 **87→88**；
R-019=0、R-019b=1028、R-020=64、R-022=65、R-023=45 保持。净增长只来自新实验入口
`scripts/study_r7_s3_wide_long_lead_weight.py`（443 行 > 400 目标、≤600 硬限；无 120–200 字符长行），
它复用注册的剂量驱动、只改 48/72h 的物理权重；新测试 `tests/test_r7_s3_wide_long_lead_weight.py`
（151 行）未引入任何 C 类命中。**未改规则级别、阈值或冻结例外清单。**

**2026-10-09 宽输入内部监督剂量驱动复算（暂存集合实测）**：R-021 **86→87**；
R-019=0、R-019b=1028、R-020=64、R-022=65、R-023=45 保持。净增长只来自新实验入口
`scripts/study_r7_s3_wide_interior_dose.py`（436 行 > 400 目标、≤600 硬限；无 120–200 字符长行），
它复用注册的内部监督驱动，只改 update 预算；新测试 `tests/test_r7_s3_wide_interior_dose.py`
（100 行）未引入任何 C 类命中。**未改规则级别、阈值或冻结例外清单。**

**2026-10-09 宽区域单因素驱动复算（暂存集合实测）**：R-019b **1026→1028**、R-021 **85→86**；
R-019=0、R-020=64、R-022=65、R-023=45 保持。净增长只来自新实验入口
`scripts/study_r7_s3_wide_single_factor.py`（599 行，在 R-051 600 行硬限内；最长函数体在 R-052
200 行硬限内），其两行（141/132 字符）落在 R-019b 的 120–200 目标带内、仍在 200 硬上限内；
新测试 `tests/test_r7_s3_wide_single_factor.py`（119 行）未引入任何 C 类命中。它是注册
rollout-dose 配方在宽 129×129 store 上的单因素变体，不是新平台。计数取自 checker 与
anti-drift 相同跟踪集合，未改规则级别、阈值或冻结例外清单。

**2026-10-09 rollout-dose screen 复算（暂存集合实测）**：R-021 **84→85**；R-019=0、R-019b=1026、
R-020=64、R-022=65、R-023=45 保持。净增长只来自新实验入口 `scripts/study_r7_s3_rollout_dose.py`
（507 行，在 R-051 600 行硬限内；最长函数体在 R-052 200 行硬限内）。它是注册 long-rollout screen
入口的单因素 800 更新变体，不是新平台。另三个新工具 `scripts/report_r7_rollout_dose.py`、
`scripts/export_r7_parent_state.py`、`scripts/migrate_r7_parent_state.py` 均在 400 行目标内；
全部新源码行已换行到 ≤120 字符，未引入 R-019/R-019b 命中。

**2026-10-07 feedback守卫修复复算（暂存集合实测）**：C类marker仍为0/1026/64/84/65/45，无净增长。Process fixed forward与shared step各加2行，Process482行、shared163行、独立新test67行，constructor不改。新增24参数化反证对应2 AST函数/3断言；硬阈值与全部例外不变。

**2026-10-07 气候态锚 default-off 接线复算（暂存集合实测）**：R-019b **1025→1026**，
R-021 **82→84**，R-022 **64→65**，R-023 **44→45**；R-019=0/R-020=64保持。
两新测试文件495/567行、table278行、process480行/constructor197，均在600/200硬限内；
两测试文件越过400行目标，递归strict加载及共享step显式C参数/测试长行如实计入C类报告。
阈值、规则级别和全部冻结例外不变；8个测试函数uppercase仅改snake_case标识符，断言和函数计数不变。

**2026-10-06 S3同case差距诊断复算（暂存树实测）**：R-019b **1008→1025**，R-020 **63→64**，
R-021 **80→82**，R-022 **61→64**，R-023 **43→44**。新增core566行、driver377行、
两测试593/306行；单文件≤600、函数体≤200，无新硬限例外。core主函数、元数据与端点反证的
显式身份参数/嵌套验证和完整病例schema长行如实计入C类报告；原model/data/evaluator不变。
计数来自checker跟踪集合，未放宽规则、阈值或冻结清单。

**2026-10-06 S3 直接长物理监督复算（暂存树实测）**：R-019b **986→1008**，R-021 **77→80**，
R-022 **57→61**，R-023 **41→43**。新12步dataset/objective/runner/证据消费/执行器及三套反证测试
均≤600行、函数体≤200，无新硬上限例外；新执行器与两套长反证测试越过400行目标，
声明/病例身份长行、嵌套数值验证及显式runner合同参数数量如实计入报告，R-019/R-020保持。
计数取自checker与anti-drift相同跟踪集合，不放宽任何阈值或冻结清单。

**2026-10-06 S3 v3 isolated重执行复算（暂存树实测）**：R-019b **970→986**（身份/病例核验长行），
R-020 **62→63**（新父驱动 `run_attempt`），R-021 **76→77**（新证据反证测试424行）。
新增六文件：父驱动184行、worker232行、进程守卫88行、证据核验351行、两测试259/424行；
所有函数体≤200、文件≤600，R-051/R-052阻断无新例外。旧recipe551行不改；
R-019=0/R-022=57/R-023=41保持。实跑checker与anti-drift同口径，目标报告上升如实记录，不放宽阈值。

**2026-10-06 S3 v3 rollout-FT 驱动复算（暂存后实测）**：R-020 **61→62**、R-021 **75→76**，归因于
新筛查脚本 `scripts/study_r7_s3_v3_rollout_ft.py`（551 行；`main` 函数体 121 行触发 R-020 的
100 行目标；`run_seed`/`protocol_payload` 均低于 100 行，R-052 的 200 行硬上限与 R-051 的
600 行硬上限内，无新冻结例外）与其反证测试扩充（`tests/test_r7_s3_v3_studies.py` 无新命中）；
R-019=0/R-019b=970/R-022=57/R-023=41 保持。数字取自暂存树上 checker 实跑
（与 `test_size_report_counts_match_the_checker` 同一调用路径），不放宽任何阈值、
规则或冻结例外清单。

**2026-10-06 S3 v3 筛查驱动复算（暂存后实测）**：R-020 **59→61**、R-021 **74→75**、R-023 **40→41**，
归因于 v3 三驱动与共享模块：`scripts/study_r7_s3_v3_budget_dose.py`（438 行，R-021 命中其一；
`run_seed` 与 `main` 在 400 目标线间，R-052 的 200 行硬上限内）、
`scripts/study_r7_s3_v3_d3_incumbent.py`（`protocol_payload` 100 行）与
`training/r7_s3_v3_screen.py`（`contract_for` 10 个参数，R-023 的 8 参数目标是 C 类报告）；
其余新文件（`scripts/study_r7_s3_v3_d2_baselines.py`、`tests/test_r7_s3_v3_studies.py`）
无新命中；R-019=0/R-019b=970/R-022=57 保持。数字取自暂存树上 checker 实跑
（与 `test_size_report_counts_match_the_checker` 同一调用路径），不放宽任何阈值、
规则或冻结例外清单。

**2026-10-06 S3 budget-curve 筛查复算（暂存后实测）**：R-020 **58→59**、R-021 **73→74**，归因于
新筛查脚本 `scripts/study_r7_s3_budget_curve.py`（594 行，其 `run_seed` 与 `main` 均在 200 行内；
R-051 的 600 行硬上限内，无新冻结例外）与其反证测试 `tests/test_r7_s3_budget_curve.py`；
R-019=0/R-019b=970/R-022=57/R-023=40 保持。数字取自暂存树上 checker 实跑，
不放宽任何阈值、规则或冻结例外清单。

**2026-10-06 S3-D3/D4 与 update-budget 筛选复算（暂存后实测）**：b310689 的 CI pytest
anti-drift 守卫红：`size-thresholds.md` 记 R-019b=971 而提交树报 970——漂移来自 D3/D4 落地
（4a3c309…c46981e）与 S0 审计工具拆分的行宽命中变动（净 −1：`tests/test_r7_m4_autoregressive_rollout.py`
+2/−2、`training/r7_autoregressive_runner.py` +1/−2），标记当时未随之重测。R-020 **55→58**：
`scripts/study_r7_s3_d3_incumbent.py`、`scripts/study_r7_s3_d4_rc_candidate.py` 各 +1，
新筛查脚本 `scripts/study_r7_s3_update_budget.py` +1；R-021 **70→73**：同上三文件各 +1
（三者均在 400 目标与 600/200 硬上限内，无新冻结例外）；R-019=0/R-022=57/R-023=40 保持。
数字取自暂存树上 checker 实跑（与 `test_size_report_counts_match_the_checker` 同一调用路径），
不放宽任何阈值、checker 规则与冻结例外清单。

**2026-10-05 S2 / #78 R-B 复算（暂存后实测）**：R-020 **54→55**、R-021 **69→70**，归因于新增
`scripts/study_r7_78_rb_loss.py`（578 行，其 `run_seed` 188 行；R-051 的 600 行硬上限内，
无新冻结例外）与 `data/preprocess/r7_rb_weights.py` 的拆分（该函数本应追加进
`data/preprocess/r7_change_scale.py`，使该文件 374→405 行、同时把 `run_scheduled_weights` 顶到
213 行而**触发 R-052 阻断**；修法是拆出独立小模块与 `_validated_loss_weights`/`_training_report`
两个 helper，未加任何阈值例外，scheduled runner 从 211 回到 186 行）。R-019b 971、R-022 57、
R-023 40 保持（`_training_report` 首版 9 参触发过 R-023 报告命中，改成 6 个分组参数后回落）；400/600/200 阈值与冻结例外清单均未改。

**2026-10-05 深夜 S2 / #79 注册轮复算**：R-020 **52→54**、R-021 **68→69**（相对上一行：studies 脚本
拆分为 `scripts/study_r7_79_typed_evidence.py`（514 行，其 `run_seed` 189 行）与
`scripts/finalize_r7_79_typed_evidence.py`（170 行），两者都在 400 目标与 600 硬上限内；
R-019b 971、R-022 57、R-023 40 保持。首个版本的 659 行研究脚本触及 R-051 600 行硬上限，
修法是**拆文件**（不是加例外），并已用同一批 seed 产物复跑 finalize 验证 PVC 一致。
阈值与冻结例外清单未变。

**2026-10-05 深夜 #78 R-A 复算（暂存后实测）**：R-020 **51→52**、R-021 **66→67**，全部归因于
新增 `scripts/study_r7_78_change_scale.py`（588 行，其 `run_seed` 176 行；R-051 的 600 行硬上限内，
无新冻结例外）；`data/preprocess/r7_change_scale.py`（374 行）与两个新测试文件不增加命中。
数字取自 staged 树的 checker 实跑；400/600/200 阈值、容忍与冻结例外清单均未改。

**2026-10-05 晚 S2 复算（已提交树实测）**：R-020 **50→51**、R-021 **65→66**，全部归因于
`scripts/study_r7_77_pe_band.py`（541 行，其 `run_seed` 172 行）；R-019=0/R-019b=971/R-022=57/R-023=39
保持。该文件在 600/200 硬上限内（无新冻结例外），缺的是**提交时未同步本 marker**——
d232445 的 CI pytest 步骤 `test_size_report_counts_match_the_checker` 因此红，`coco` step 只跑阻断
规则未拦到。修法是重测同步 marker（数字来自 checker 实跑，非近似），不放宽任何阈值。

**2026-10-05 S1 数据准备与 #77 接线复算（复算含未提交新文件）**：
R-019b **969→971**、R-023 **38→39**；R-019=0/R-020=50/R-021=65/R-022=57 保持。
新增 `data/download/season_plan_s1.py`（85 行）与 400 行整的 `earthmover_spatial_s1.py`（拆出后回到
目标线内）、`tests/test_r7_season_acquisition.py`（11 项）与 `tests/test_r7_77_position_encoding_band.py`
（11 项）贡献了行宽/参数命中。上一轮把 R-021 记成 66 是**在 462 行工具尚未再拆时测的**，
本表按拆后实测重记为 65；400/600/200 阈值与冻结例外清单不变，checker 未改判据。

**2026-10-04 campaign校检支持，只读复算（未暂存）**：
R-021 **64→65**，新增路径/节点/账本/证据正反证使 `tests/test_check_campaign_state.py` 达408行；
R-019=0/R-019b=969/R-020=49/R-022=57/R-023=38不变。只同步实测marker与当前说明，
400行目标、600/200硬上限和13文件/4函数冻结例外不变，checker仍1925行。首轮六模块261passed/1failed
正是旧marker漂移的反证，原日志保留；文档一致性修正不是弱化断言或科学接受。

**2026-10-03 UTC标签/完整inventory与wheel最终重新暂存复算**：
R-019=0、R-019b **967→969**、R-022 **56→57**；R-020=49/R-021=64/R-023=38保持。
只同步实际marker；600/200、容忍与13文件/4函数精确例外不改，checker仅缩短既有注释1927→1925。
原完整suite的5failed日志保留，定向修复不冒称最终完整suite或科学接受。

**2026-10-03 known-context/source-position 与补全工程最终暂存复算（无新包GPU接受）**：
全部所有者机械名字/路径修复与两处>200字符行的语义保持格式修复完成后，
R-019=0、R-019b **532→967**、R-020 **47→49**、R-021 **56→64**、
R-022 **52→56**、R-023 **36→38**；数字来自实际checker，未用收尾前约数。
只同步趋势标记与当前说明；600/200硬上限、容忍和13文件/4函数精确冻结例外完全不变。
checker仅压短已有基线注释，物理行数1929→1927，其余AST除两项R-009基线常量外不变。
原失败、BF16梯度兼容缺口及未完成的整包/科学接受保留，不把治理计数当运行通过。

**2026-10-03 N3 独立主线工程准备（GPU未执行）**：全体新源码/拆分测试进入跟踪集合后，
R-019b **310→532**、R-020 **46→47**、R-021 **44→56**、R-022 **31→52**、R-023 **28→36**，
R-019保持0。全部新文件≤600、函数≤200，最大新文件592；只同步实测标记，不放宽阈值或新增例外。
首次完整suite因旧标记及实际接口/fixture缺陷失败的原日志保留，最终完整验收另登记。

**2026-10-02 N2a 独立补测工程准备（本轮GPU未执行）**：七个新源码/测试文件进入跟踪集合后，
R-019b **245→310**、R-021 **41→44**、R-022 **28→31**、R-023 **26→28**；R-019=0、R-020=46保持。
最终实测最大新文件543行、最大新函数体87行；只同步机器标记，不改变阈值或冻结例外。

**2026-10-02 M3 工程准备（本轮GPU未执行）**：新增实现与9个测试文件进入跟踪集合后，
R-019b **201→245**、R-020 **45→46**、R-021 **38→41**、R-022 **23→28**、R-023 **23→26**，
R-019仍为0。完整CPU首轮唯一失败是旧机器标记45与实测46不一致；只同步实测数字，不放宽任何阈值。
新代码/测试文件均≤600行、函数≤200行；没有新增冻结例外。

上面那行 HTML 注释是**机器核对标记**：`tests/test_check_conventions.py` 的
`test_size_report_counts_match_the_checker` 会重算这几个命中数并逐项比对。代码变化导致数字变化时
必须同步这一行——2026-09-29 的调查发现本页曾写「R-021 当前命中 0」而实测是 21，
这条漂移正是该机制要防的（E-193）。

**2026-09-30 N1 成本补测工程准备（GPU未执行）**：四个新代码/测试文件进入跟踪集合后，
R-019b **176→183**、R-021 **35→36**（新增成本反证测试文件超过400行）；
R-019=0、R-020=45、R-022=23、R-023=23保持不变。
四文件均在600/200硬上限内，没有新增冻结例外。下列分布表保留早期观测，当前命中数以上方机器标记为准。

## 历史实测分布（2026-09-29：活跃代码 295 个 .py，49,148 行）

范围是尺寸族自己的 `SIZE_SCOPES`：`data/ model/ training/ scripts/ tests/ tools/`
加仓库根级 `.py`（E-191）。

| 指标 | 中位数 | p90 | p95 | p99 | 最大值 | 目标态 | 硬上限 | 当前命中 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 行长 | 46 | 82 | 89 | 106 | 198 | 120 | 200 | 169 行 >120；**0 行 >200** |
| 函数体长 | 10 | 36 | 58 | 128 | 245 | 100 | **200（R-052）** | 45 |
| 文件行数 | 101 | 343 | 580 | 946 | 1,834 | 400 | **600（R-051）** | 28 |
| 嵌套深度 | 1 | 3 | 3 | 5 | 9 | 5 | — | 18 |
| 参数个数 | 1 | 3 | 4 | 8 | 24 | 8 | — | 17 |

参数个数不计 `self`/`cls`，`__init__` 豁免；行长统计 49,148 行全部；函数指标基于 2,127 个函数。

**2026-09-24 第二遍**：>200 字符的 18 行已全部修复（13 个文件，每处都用 AST 结构比对证明语义一致）。

**2026-09-30 第五遍（#72 M2-B 的 RW-B 减法轮）**：新增
`training/r7_rw_b_subtraction_protocol.py`、`scripts/study_r7_72_rw_b_subtraction.py`、
`scripts/study_r7_rw_b_subtraction_probe.py`、`tests/test_r7_rw_b_subtraction.py` 与
`tools/append_rw_b_subtraction_evidence.py`，R-020 **41→45**、R-021 **26→28**、R-023 **17→17**（未变）；
R-019b 与 R-022 未变。四个文件在 **R-051 的 600 行硬上限内**（最大 513），没有新增 R-051/R-052 例外；
第一次写的 624 行驱动越过了硬上限，按规则拆成上面的 protocol 模块后回到上限内。
**本条修正过一次**：初版标记写 R-020=44，是在最后一个新文件
（`tools/append_rw_b_subtraction_evidence.py`）落盘**之前**测的，干净检出上把 45 读成 44
而红——这正是本页机器核对标记要防的那类漂移；现在的数字取自文件齐全后的重测。

**2026-09-29 第四遍（#72 M2-B 的有界轮）**：新增 `training/r7_arm_harness.py`、
`training/r7_solver_probes.py`、`scripts/study_r7_72_rw_b.py` 与
`tests/test_r7_72_rw_b_study.py`，R-020 **39→41**、R-021 **24→26**、R-023 **15→17**
（两条函数体 115/180 行、两个文件 462/599 行、两个函数 9/10 参数）；R-019b 与 R-022 未变。
四个新文件全部在 **R-051 的 600 行硬上限内**（最大 599），没有新增 R-051/R-052 例外。

**2026-09-29 第三遍（范围补齐 + 硬上限）**：尺寸族此前用 `CODE_SCOPES`（不含 `tools/` 与根级
模块），于是全仓最大的文件 `tools/check_conventions.py` 对本页任何规则都不可见，本页数字也因此
长期偏小且过期（旧文写 R-020=6、R-021=0、R-022=10、R-023=11）。命中数已按补齐后的范围重算，
并加了上面的机器核对标记；同一天引入 R-051、R-052 两条阻断硬上限。

## R-019 行长目标态与硬上限

- **级别**：默认（目标 120）／禁止（硬上限 200）
- **范围**：`SIZE_SCOPES`（含 `tools/` 与仓库根级模块）
- **陈述**：单行默认不超过 120 字符；任何行不得超过 200 字符。
- **依据**：E-081、E-191（p95=89、p99=106、最大 198）
- **现状**：C 类 —— 最终重新暂存后969处 120<行长≤200；**>200 已归零**（2026-10-03）
- **执行方式**：脚本（`--rule R-019` 与 `R-019b`，均为报告型）
- **例外**：无
- **引入日期**：2026-09-24（2026-09-29 范围补齐）
- **复核触发**：当引入 ruff/black 时，应以工具配置取代这两个数字

### 两个子规则 ID 的含义

长行这一条约束被拆成两个独立可判定的检查，因此有两个 ID：

- **R-019**（硬上限 200）：当前 **0 处**（2026-10-03收尾两行仅语义保持格式修复）。
- **R-019b**（目标 120）：纯趋势指标，实际口径为120<行长≤200；当前969处。

拆分的理由：把「超过 200 的硬违规」（可机械修复、应当清零）与「超过 120 的风格偏好」
（大面积存在、属于项目刻意的紧凑写法）塞进同一条规则会导致无法分别追踪。两者都不阻断。

## R-019b 行长目标上限

- **级别**：默认
- **范围**：`SIZE_SCOPES`
- **陈述**：单行默认不超过 120 字符。
- **依据**：E-081、E-191（p95=89、p99=106——120 已在 p99 之外）
- **现状**：C 类 —— 969处命中（2026-10-03最终重新暂存后实测）
- **执行方式**：脚本（`--rule R-019b`，报告型，永不阻断）
- **例外**：无（作为趋势指标，不需要例外清单）
- **引入日期**：2026-09-24
- **复核触发**：当引入 ruff/black 时，应以工具的 `line-length` 配置取代此值；
  若项目决定采用不同线宽（例如 100 或 110），应改这里的数字而不是删掉检查

## R-020 函数体长度目标态

- **级别**：默认
- **范围**：`SIZE_SCOPES`，`tests/**` 与 `tools/**` 包含在内
- **陈述**：函数体默认不超过 100 行。
- **依据**：E-082、E-191（2,127 个函数中 p95=58、p99=128）
- **现状**：C 类 —— 49处 >100（2026-10-03实测），其中4处 >200（R-052冻结清单）；
  下表早期最长函数观测与原例外路径保留，不作为新基线
- **执行方式**：脚本（`--rule R-020`，报告型）
- **例外**：无（作为目标态，上面这49处即为待收敛清单）
- **引入日期**：2026-09-24（2026-09-29 范围补齐）
- **复核触发**：同 R-019

## R-021 单文件行数目标态

- **级别**：默认
- **范围**：`SIZE_SCOPES`
- **陈述**：单文件默认不超过 400 行。
- **依据**：E-083、E-191（295 个文件中 p90=343、p95=580）
- **现状**：C 类 —— 65处 >400（2026-10-04只读实测），其中13处 >600（R-051冻结清单）；
  campaign测试408行在600硬限内，checker仍1925行，历史分布及下表原观测另列
- **执行方式**：脚本（`--rule R-021`，报告型）
- **例外**：无（归档目录不在范围内，它们是历史记录）
- **引入日期**：2026-09-24（2026-09-29 范围补齐）
- **复核触发**：当活跃区出现新的 >400 行文件时

## R-022 嵌套深度目标态

- **级别**：默认
- **范围**：`SIZE_SCOPES`
- **陈述**：函数内块嵌套默认不超过 5 层。
- **依据**：E-085、E-191（p99=5、最大 9）
- **现状**：C 类 —— 57处 >5（2026-10-03最终重新暂存后实测）；早期18处及其分布仅为历史观测
- **执行方式**：脚本（`--rule R-022`，报告型）
- **例外**：无
- **引入日期**：2026-09-24（2026-09-29 范围补齐）
- **复核触发**：当测试改用 `pytest.raises` 与参数化重构后

## R-023 函数参数数量目标态

- **级别**：默认
- **范围**：`SIZE_SCOPES`（`__init__` 豁免，模型构造器天然参数多）
- **陈述**：函数默认不超过 8 个参数。
- **依据**：E-086、E-191（2,052 个非构造器函数中 p99=8、最大 24）
- **现状**：C 类 —— 38处 >8（2026-10-03最终暂存后实测），集中在实验编排与评估入口
- **执行方式**：脚本（`--rule R-023`，报告型）
- **例外**：无
- **引入日期**：2026-09-24（2026-09-29 范围补齐）
- **复核触发**：当这些入口改为 dataclass 配置对象时

## R-051 单文件行数硬上限

- **级别**：**禁止**
- **范围**：`SIZE_SCOPES`
- **陈述**：活跃代码单文件硬上限 **600** 行。
- **依据**：E-191 —— 实测 p95=580、p99=946，600 取在两者之间：落地当天只有既有的 13 个
  文件越线（全部冻结），其余 282 个文件与所有新文件都在约束内
- **现状**：B 类 —— 13 个既有文件列入 `FILE_LOC_EXCEPTIONS`（精确路径），仓库 0 违规
- **执行方式**：脚本（`--rule R-051`，**阻断**；预提交闸门跑的是同一套阻断规则，自动生效）
- **例外**：13 条精确路径（见下表），**只许缩小**——每条都必须真实存在且仍 >600 行，
  由 `test_size_exception_lists_are_frozen_exact_and_alive` 锁定；某个文件被拆分到 600 行
  及以下时该测试失败，强制把这条从清单里删掉
- **引入日期**：2026-09-29
- **复核触发**：某条例外拆完后同步缩减清单；若确有文件需要超过 600 行，先拆成模块，
  不要加例外（新增例外需要决策记录，因为那等于放宽已冻结的判据）

| 行数 | 例外路径 |
| --- | --- |
| 1,834 | `tools/check_conventions.py` |
| 1,125 | `scripts/study_r7_71_72_round_three.py` |
| 1,022 | `scripts/study_r7_b2_multiseed.py` |
| 946 | `tests/test_check_conventions.py` |
| 888 | `scripts/study_r7_71_72_round_two.py` |
| 766 | `tests/test_agent_hooks.py` |
| 750 | `scripts/study_r7_b3_scale.py` |
| 741 | `training/r7_coreasoning_compare.py` |
| 714 | `scripts/study_r7_71_72_spacetime_rwa.py` |
| 676 | `scripts/bench_r7_ddp_smoke.py` |
| 645 | `scripts/study_r7_64_curriculum.py` |
| 616 | `scripts/study_r7_65_ablation.py` |
| 610 | `tests/test_r7_coreasoning_compare.py` |

上表行数是2026-09-29历史观测，精确例外路径未变。例外是**待拆分清单**，不是增长许可：
超限既有文件只许缩小；拆分应作为独立切片进行，保持规则行为不变。本轮checker只缩短基线注释。

## R-052 函数体长度硬上限

- **级别**：**禁止**
- **范围**：`SIZE_SCOPES`
- **陈述**：函数体长度硬上限 **200** 行。
- **依据**：E-191 —— 2,127 个函数中 p99=128、最长 245；200 只让 5 个长编排入口越线
- **现状**：B 类 —— 4 个既有函数列入 `FUNC_BODY_EXCEPTIONS`，仓库 0 违规；N1 接入时
  `run_scheduled_updates` 已拆至 200 行，依 R-052 从冻结清单移出（未放宽上限）
- **执行方式**：脚本（`--rule R-052`，**阻断**；预提交闸门自动生效）
- **例外**：4 条 `(路径, 函数名)` 精确对（见下表），同样只许缩小；例外绑定函数名而非行号，
  拆分导致的移动不会让检查静默失效
- **引入日期**：2026-09-29
- **复核触发**：这 5 个入口重构时缩减清单

| 行数 | 例外（`路径::函数`） |
| --- | --- |
| 245 | `scripts/study_r7_b1_baselines.py::run_study` |
| 222 | `scripts/study_r7_64_curriculum.py::run_curriculum` |
| 222 | `scripts/study_r7_65_ablation.py::run_phase` |
| 212 | `scripts/study_r7_b2_multiseed.py::run_phase` |

## 为什么目标态不做成门禁，而硬上限要做

目标态数字（120 / 100 / 400 / 5 / 8）描述的是**风格偏好**：当前分别有969 / 49 / 64 / 57 / 38处
命中，直接做成门禁会让仓库立刻全红，然后整套规则被忽略。项目刻意使用紧凑的数值代码写法
（例如 `out=Path(output_dir);out.mkdir(...)` 这类一行多语句），以及参数较多但语义清晰的编排函数；
把它们当作违规会迫使作者为过门禁而拆函数，属于规则强加。

硬上限不是风格偏好，而是「这个文件/函数已经需要拆分」的事实判断，取值也在实测分布的尾部之外
（600 行 > p95=580；200 行 > p99=128，只让 5 个入口越线）。因此它落地当天仓库就是绿的，
只约束将来的增长：越线者必须拆成模块，或者——若确有必要——以**决策记录**为代价进入冻结清单。

正确用法：`python tools/check_conventions.py --report` 看目标态趋势；硬上限由默认运行
（也就是 CI 与预提交闸门）执行。

**2026-11-08（同日晚，第二处陈旧 marker）**：`R-022` 写 **67**，checker 实测 **68**，且**在父提交
`5cb57c4` 上就已经是 68**——与上面 R-023 那处同源：散文里记了计数变化、marker 没跟上。
本次在父提交的 worktree 上逐规则实测六个计数
（R-019=1、R-019b=1132、R-020=67、R-021=135、**R-022=68**、R-023=48），
与提交集合**完全相同**，确认 ADR 0105 与本轮新增的两个文件（154 / 105 行，均远低于 400）
**贡献 0 个 finding**；本次只把 marker 的 67 改成 **68**，不改任何阈值、级别或例外。
**注**：这说明上一节「修掉一处陈旧 marker」只修了 R-023，**没有顺手把六个数全核一遍**，
所以 R-022 又红了第二次。教训：**修 marker 时必须六条一起实测**，只修被报出来的那一条会留下同类债。

**2026-11-08（同日晚，ADR 0106 把两处规模计数按实测更新）**：修 C2 的 `matching_term` 时，
`scripts/r7_s3_derivative_matching_c2_protocol.py` 由 400 行增至 **425** 行（新增跨 lead 反例守卫与
`preflight()` 的拒绝分支）⇒ **R-021 135→136**；`tools/reproduce_c2_cross_lead_defect.py` 的
`measure()` 一度到 103 行、把 **R-020 67→68**，已拆成 `_measure_case`(56) + `measure`(52)、
**R-020 回到 67**。拆分后复跑全部四个 case：每行的八个量**逐位相同**。
六个计数在提交集合上实测：**R-019=1、R-019b=1132、R-020=67、R-021=136、R-022=68、R-023=48**。
（拆分中途 `_measure_case` 一度有 **9 个参数**、把 **R-023 48→49**；已把 store 常数并成一个
`stats` 元组、参数数降到 **5**，**R-023 回到 48**——这是把 `R-023` 拉回目标态而不是把 marker 抬高。）
**阈值、级别、冻结例外一字未改**；本轮没有新增 400 行以上的文件（新工具 198 行、新测试 105 行）。

**2026-11-20 in-protocol typed-evidence 轮筹备（父提交 worktree 对照实测）**：六个计数在提交集合上
实测 **R-019=1、R-019b=1132、R-020=67、R-021=152、R-022=69、R-023=53**。
**先记事实顺序**：在父提交 `4dda695` 的干净 worktree 上，本测试**已经是红的**——
marker 写 144，checker 实测 **148**，所以「散文记了计数、marker 没跟上」在这轮之前就已发生一次，
不是本轮引入。本轮新增的四个文件又把它推到 152：`scripts/r7_s3_in_protocol_protocol.py` 558 行、
`scripts/study_r7_s3_in_protocol.py` 566 行、`scripts/r7_s3_in_protocol_verdict.py` 532 行、
`tests/test_r7_s3_in_protocol.py` 436 行。R-023 **51→53** 来自
`r7_s3_in_protocol_verdict.clause_family`（14 个参数）与
`study_r7_s3_in_protocol._arm_contract`（9 个参数）。
**为什么不在这轮拆**：这三个代码文件已被冻结进本轮 `protocol.json` 的
`execution_files_sha256`（87 个文件的 import 闭包），在本轮训练结束前改动它们中的任何一个
都会让 `validate_protocol` 拒绝、作废已经冻结的 9 臂登记；而 R-021 是 **C 类报告规则**、
R-023 是 **C 类报告规则**，两者都不阻断，`R-051`（600 行）与 `R-052`（200 行）**本轮全部通过**。
**阈值、规则级别与冻结例外清单一字未动**：本次只把一个陈旧的 marker 更新为实测值，
并如实记下它是 148（父提交已红）而不是 144。下一轮开轮前应把这四个文件拆到 400 行以下，
届时本计数应回落到 148 以下——那才是把目标态拉回来，不是抬高 marker。
