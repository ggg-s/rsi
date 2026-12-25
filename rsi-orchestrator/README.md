# RSI 闭环编排器

编排器调用独立的源码分析器和实验执行器，负责验证规划、证据裁决、重试、方法库写入和评测。源码运行时三个目录并列放置。只有编排器依赖另两个包。以下命令从仓库根目录执行。

## 统一双入口（默认均开启 `rsi-mock`）

编排器根目录只保留 **内循环（`inner_loop.py`）** 和 **外循环（`outer_loop.py`）** 两个统一入口，自动加载并列的 `rsi-analysis` 与 `rsi-mock`（无需手配 `PYTHONPATH`）：

```sh
# 1. 内循环（单仓 / 单 PR / 线上排障）：静态分析 -> rsi-mock 动态验证 -> 自动更新日常热加载池 working_methods.json
python3 rsi-orchestrator/inner_loop.py /path/to/repository \
  --work-dir reports/loop --executor auto --max-iterations 2

# 仅跑单目标「分析 + rsi-mock 动态验证」（不迭代方法库）
python3 rsi-orchestrator/inner_loop.py /path/to/repository \
  --work-dir reports/check --eval-only

# 2. 外循环（批量评测 / 经验池体检转正 / 多代自进化）：默认开启 rsi-mock
# (a) 仅跑一轮完整「静态分析 + rsi-mock」批量考试（支持 pr_diff_suite_verified.json 与 regression_pool）
python3 rsi-orchestrator/outer_loop.py \
  --suite reports/pr_diff_exam_50/audited/pr_diff_suite_verified.json \
  --work-dir reports/pr_diff_run_001 --eval-only --provider chat --workers 3

# (b) 多代自动进化 + 审查日常 working_methods.json + 封存集正式发布
python3 rsi-orchestrator/outer_loop.py \
  --suite reports/development.json --holdout-suite reports/sealed.json --no-verify-mock \
  --work-dir reports/outer_run_001 --provider chat --workers 4
```

分析、探针合成和反思需要配置对应的模型提供方。使用 `--probe-lib-dir` 可指定独立的探针库目录，已有探针命中且执行成功时无需调用模型合成。单独执行已有探针可使用 [Mock 独立入口](../rsi-mock/README.md)。远程工作区需要部署同版本的 `rsi-mock/pr_mock_e2e.py` 和 `rsi_mock/`。远端命令按 `<workspace>/rsi/rsi-mock/` 查找入口。

## 模块间协议

| 产物 | 版本 | 约定 |
| --- | --- | --- |
| 分析报告 | `rsi.analysis/v1` | 保留原始 `issues` 和引文。编排器兼容旧版无标记报告，跳过 Critic 标记的重复项 |
| 验证计划 | `rsi.verification-plan/v1` | 在 `cases/<case_id>/plan.json` 记录执行器、层级、需要的证据和控制条件 |
| 执行记录 | `rsi.execution/v1` | `execution.json` 记录实际运行的前后结果。仅在执行成功返回时生成 |
| 裁决摘要 | `rsi.verdicts/v1` | `repro_summary.json` 汇总裁决和路径。验证标注写入 `report_verified.json`，保留输入报告 |

验证等级沿用 Mock 手册。L1 是 HTTP 请求，L2 是引擎行为，L3 是内容比对，L4 是可执行的不变量检查。真机需求由 `route` 单独表达。HTTP 服务由 `RSI_MOCK_SERVE_URL` 指定，L1 需要 `http_status`，L3 需要 `content_comparison`。问题可附 `verification_hint.required_levels` 与 `required_evidence`。所需能力或观测缺失、已跟踪入口零命中时，编排器保留未决结果。定向实验不能作为完整的生命周期审计，独立的 hardening 审计仍使用 `gate.json`。

分析器内置的知识快照保持只读。闭环默认使用 `rsi_orchestrator/resources/learned_methods.json`，初始内容来自迁移时的分析器快照。该目录还保存探针和迭代日志。单独分析时可通过 `--methods-store` 选用已发布的版本。建议在隔离环境中运行探针和评测，临时源码副本只能隔离对目标文件的修改。

## PR-Diff 评测摘要

`outer_loop.py --eval-only` 在 `outer_loop_summary.json` 和 `eval_runs/scorecard.json` 的 `core_metrics` 中展示四项结果。

| 指标 | 口径 |
| --- | --- |
| `strict_recall` | 严格命中的正例占所选全部正例的比例 |
| `false_positives` | 负例中误报的案例数 |
| `retention_rate` | 基线严格命中的正例中，本轮仍严格命中同一案例的比例 |
| `completion_rate` | 所选案例中完成静态分析、裁判且启用的验证未报错的比例。仅缺运行时证据的案例计入执行完成 |

使用 `--baseline-scorecard 上次运行目录/eval_runs/scorecard.json` 比较保留率。两次审查须完整，且试卷与选题、评分器、模型与推理强度、上游版本、方法库、并发及轮次配置、额外审计和 Mock 配置须一致。没有可比基线或基线没有严格命中时，保留率为 `null`。缺少正例或负例时，相应指标也为 `null`。部分选题只说明所选范围的表现。语义命中、额外发现和验证错误可从评分明细追查。摘要只用于展示，发布仍要通过独立的逐案例、逐缺陷回归检查和封存集评测。

分片中断或有待更正记录时，证据独立且完整的问题仍可单独评分。报告会保留未完成状态，不能据此批准、计算正式保留率或发布。仅缺运行时证据的案例可正常结束评测，`reviews_complete` 仍为 `false`，需要继续验证。`complete_full_run` 表示全量选题执行完成。

## 离线回放

可用 `offline_review.py` 对带 `report.json`、`checkpoint.json`、`responses.jsonl` 及源码窗口档案的结果目录做固定回复回放。续跑目录可额外提供 `pre-transport-checkpoint.json`。源码档案包含 `snapshots` 与按仓库分组的 `windows`，每个窗口使用原始 `read_id/path/start/end/lines`。脚本只用本地 Git 中的基线校验器、归档源码和既有回复，不构造模型客户端，不请求模型服务。

```sh
python3 rsi-orchestrator/offline_review.py /path/to/results \
  --archive /path/to/source_windows.json.gz \
  --baseline-ref BASELINE_AGENT_COMMIT --output /path/to/offline_review.json
```

回放验证哪些既有记录可被正确接纳、哪些引用仍有错误，以及从最终 checkpoint 重建的关键源码是否进入上下文；它不会模拟模型看到新上下文后会如何回答，也不能代替新盲测的覆盖或准确率结论。

## 与 rsi-mock 联合闭环（模式 A：先输出，再统一验证）

`mock_bridge.py` 提供 `rsi-analysis` 与 `rsi-mock/mock-hardening/e2e` 之间的批处理双向桥接：

1. **正向导出与能力分流（`report.json → e2e/`）**：自动将静态发现分流到 `mock-e2e`（控制面/KV/Offload/路由）、`l4-and-real-npu`（配置守卫/显存预算 + 真机复核）或 `real-npu`（硬件流死锁），生成符合 `e2e/lint.py` 门禁的 `CASE.md`、`run.sh`、`source_finding.json` 与 `manifest.tsv` 条目（`verdict=NOT_RUN`）：

```sh
python3 rsi-orchestrator/mock_bridge.py export \
  --report reports/analysis.json \
  --e2e-root rsi-mock/mock-hardening \
  --target dsv4_flash_ascend

python3 rsi-mock/mock-hardening/e2e/lint.py \
  --manifest rsi-mock/mock-hardening/e2e/manifest.tsv \
  --root rsi-mock/mock-hardening
```

2. **反向裁决回流（`manifest.tsv → --scenario`）**：将 `rsi-mock` 实测已定案的 `CONFIRMED` / `UNREACHABLE` / `REFUTED` 记录导出为先验约束，喂给下一轮 `rsi-analysis`，避免在已证伪或不可达路径上重复消耗 Token：

```sh
python3 rsi-orchestrator/mock_bridge.py feedback \
  --manifest rsi-mock/mock-hardening/e2e/manifest.tsv \
  --target 166_v7.2 --format scenario > prior_verdicts.txt
```

## 动态 Mock 闭环、基准评测与外循环自迭代

### 1. 自动复现、探针库优先与防假否证闭环（`auto_repro.py`）
- 支持验证 `supported` / `open` / `blocked(runtime_evidence | missing_configuration | missing_source)`；验证 `CONFIRMED` 的 `blocked` 问题会自动晋升为 `supported`。
- **探针库优先 + 闭环自动沉淀（`probe_library.py`）**：命中 `resources/probes/probe_registry.json` 的已验证探针（如 `ep_moe_selection_probe.py`、`shm_ring_buffer_stall_probe.py`）时直接复用、零 LLM 合成成本；未命中再走动态合成，独立运行自动复现时可登记验证通过的探针。内循环与批量评测关闭自动登记，避免候选影响后续评测。
- **合成前 AST 目标自省（`probe_introspect.py`）**：零 LLM 成本，合成前自动提取目标模块路径、精确函数签名、import-time 绑定常量（如 `X = envs.X`）以及 `mock_dist_fixtures` 桩化建议，消除靠猜导入和参数。
- **目标函数命中门禁（防假否证）**：探针子进程通过 `sys.setprofile` + `threading.setprofile` 统计目标入口符号真实调用次数；若探针返回 `NOT_TRIGGERED` 但 `target_entry_hits == 0`，**禁止判 `REFUTED`**，强制降级为 `INCONCLUSIVE (TARGET_NOT_REACHED)` 并触发修复。
- **3 轮执行-诊断-定点修复闭环（`--max-attempts 3`）**：探针报错、`TARGET_NOT_REACHED` 或 `harness_noise` 时，自动从 traceback 补全源码片段并回喂 `repair_context` 做定点修复。
- **容器健康预检（`ENV_DOWN`）与跨平台同步**：执行远端验证前先校验容器运行态（容器停止或被 SIGKILL 退出码 137 时直接报 `ENV_DOWN`）；仓库同步支持 POSIX `rsync` 与 Windows `tar-over-ssh` 自动兜底，并忽略坏软链。
- **公共分布式组桩化夹具（`mock_dist_fixtures.py`）**：提供 `patch_parallel_groups` / `make_vllm_config` / `make_ascend_config` / `patch_attrs`（兼容 vLLM / vLLM-Ascend / SGLang），纯函数型分布式选型/容量问题可在单进程内完成触发 + 反证对照复现。
- **跨版本与编译期兼容（`vllm_env_adapter.py` + `rsi-mock`）**：自动按目标仓库声明的 `vllm` 版本切换只读 `git worktree`；`rsi-mock` 内置 `torch.compile` / Dynamo 编译期守卫短路，以及 **CV9 跨 rank 集合通信一致性账本（`mock_hcom.collective_parity`）**——设置 `MOCK_COLLECTIVE_PARITY_DIR` 后按 `(group, step)` 毫秒级捕获 `ALLTOALL vs MC2` 或漏调 `all_reduce` 等分布式不对称死锁。

### 2. 离线基准挖掘与严格机制裁判（`benchmark_suite.py`）
```sh
# 从本地 git 历史挖掘严格行归因真值集（零 GitHub API 调用）
python3 rsi-orchestrator/benchmark_suite.py mine-git \
  --repo-dir /path/to/vllm-ascend --branch-ref HEAD --strict-quality --positives 50 \
  --output reports/suite_clean.json

# 并发评测（离线禁用社区搜索 + 挂载上游 vllm + 远程容器验证 + 冻结离线机制裁判）
python3 rsi-orchestrator/benchmark_suite.py run \
  --suite reports/suite_clean.json --out-dir reports/runs \
  --provider antigravity --model gemini-4-neon-medium --workers 4 \
  --upstream /path/to/vllm --verify-mock --active-mock-probe \
  --remote-mock server182:gq-vllm-backup --llm-judge
```

### 3. 自迭代与发布条件

`inner_loop.py`、`self_iterate.py auto` 和 `mock_bridge.py learn` 只保存候选。单仓验证时，只有源码分析给出支持证据的问题计入命中。环境不可用、无法触达和验证无结论都不能证明误报。单次静态复查沿用已有实验结果，不能证明新发现已经通过动态验证。

内循环只把通过检查且增加已确认命中或减少误报的规则写入日常工作池。持平的候选留在本轮目录。外循环逐案例检查工作池，确认回退时移出日常使用，评测不完整时保留重试。工作池规则申请正式发布时，其来源案例 ID 须能在开发集中核对。

`outer_loop.py` 在新的 `--work-dir` 下重新评测当前版本与候选版本。默认只暂存。指定 `--holdout-suite` 和 `--no-verify-mock` 可申请独立发布评测。旧分数文件、`gate --promote` 和模型返回的 `IMMEDIATE` 都不能单独批准发布。开启动态 Mock、模型裁判、自定义评测器或跳过单测时仅暂存。外循环不会自动创建 Git 提交。

```sh
python3 rsi-orchestrator/outer_loop.py \
  --suite reports/development.json --holdout-suite reports/sealed.json --no-verify-mock \
  --work-dir reports/outer_run_001 --provider antigravity --workers 4 \
  --min-weekly-quota 20 --min-5h-quota 10
```

- 两份套件均使用 `regression_pool` 或 `rolling_blind_pool`。发布评测的 PR 题提供唯一的 `id`、本地 `repo_path`、40 位 `base_sha` 与 `head_sha`、`expected_decision` 和非空的缺陷家族 `split_group`。同一根因的修复、回移和变体使用同一组名。两个池名都属于所在文件的用途，开发文件内的题目都会用于反馈。封存文件须另行准备，同时包含 `REQUEST_CHANGES` 和 `APPROVE`。正例使用 `ground_truth.defects` 标注文件及可选行号、符号，普通非回退题也可用 `overlap_files`。只有文件标注时只能验证文件级重叠。
- 候选可增补有来源的方法，修改已有提示词，或重构多个策略入口及其依赖。测试、评分、证据有效性判定和发布门禁保持冻结。发布前必须通过三个模块的单测、开发集和封存集的独立对照。两次对照都要求结果完整、无新增漏检、负例零误报且有新增正确判断或缺陷命中。
- 首次通过新门禁后，正式知识库旁的 `*.retention.json` 保存全部开发题的标签摘要、命中状态、逐项缺陷和有证据的生命周期阶段。后续评测必须保留这些案例与能力。迁移时一起保留该文件、`development_seen.jsonl`、`holdout_consumed.jsonl` 和迭代日志。旧日志无法自动恢复历史逐题基线。
- 每个封存版本在同一状态目录只评一次，启动后即登记，失败也消耗。封存评测结束即停止本轮，题目和逐题结果不回传给提案模型。发布记录只保存封存套件摘要与题数。实际发布以日志中 `decision=promoted` 为准，`goal_achieved` 表示开发集目标达成。
- 封存题应按项目、时间及缺陷机制分组去重。提交哈希和用例 ID 检查无法识别所有相似改写。临时副本不提供操作系统权限隔离。生产中应将评测脚本和套件只读挂载，分离实验与发布权限。

#### 发布前如何检查回退和过拟合

1. 外循环把开发题的来源、ID、策略输入和缺陷家族摘要登记在正式方法库旁。封存前再次核对两份历史台账，任一标识已用于开发或已被封存评测消费都会阻止使用。不同工作目录须共享同一个受保护的状态目录。旧评测记录不会自动导入。
2. 所有候选都由独立评测器在空目录重跑开发集的基线和候选版本。逐题决策、命中、缺陷集合、上游版本及有证据的阶段必须能复现。控制器错误逐题不得增加。只要有未收敛、部分审查、Critic 漏审、版本冲突或缓存命中，就不能发布。通过后再开启一次封存对照。正常发布要支付开发集两次 A/B 和封存集一次 A/B 的成本。
3. 验证优先使用显式 head、报告中的 `comparison.target_commit`、`commit` 或 `snapshots.target`。已提供的值必须指向同一提交。源码导出目录会按分析器的快照算法重算。定位或解包失败会停止验证。没有任何版本字段的旧报告仍可本地验证，`verification_commit` 为 null，不能证明版本一致。
4. 重复项保留在原报告。降级项送复现，静态评测不计命中。单次触发可作为运行观测，普通探针需要修复对照消除问题才会写入 `verified_real_bug`。发布时负例仍要求 APPROVE。

#### 独立 PR-Diff 评测

从仓库根目录执行以下命令。每次选择新的空输出目录，默认读取编排器的正式知识库。使用 `--methods-store` 可以指定待测快照。

```sh
python3 rsi-orchestrator/eval_pr_diff_suite.py \
  --suite reports/pr_diff_exam_50/audited/pr_diff_suite_verified.json \
  --out-dir reports/pr_diff_run_001 --provider antigravity
```

默认等待分析自然收敛，没有固定的分析时长、单次模型调用时长或总轮次上限。`--max-turns` 仅在显式传入正数时限制分析调用。连续重复、无进展和模型服务错误仍可能中断分析。Git 操作和 Mock 测试脚本保留各自的执行保护。

每个案例在 `cases/<ID>/analysis.checkpoint.json` 保存状态或分片计划。中断后使用原命令和相同的输出目录，加上 `--resume`。恢复会核对分析器、模型配置、评分器、题目选择、方法库和上游提交。已完成的静态分析会重新校验证据，下游验证或评分仍可能重新执行。续跑数据不应代替独立的发布评测。

`run_inputs.json` 记录套件、分析器、裁判脚本、方法库摘要与模型设置。`scorecard.json` 的 `complete_full_run` 只表示这份输入套件的正负例全量完成且输入未漂移。子集重测、报错和部分审查不能替代全量结果。严格命中要求同一条受支持的问题具备准确的目标文件证据和 PR 归因，且 PR 决策为 REQUEST_CHANGES。负例误报看 `negative.fp`。额外发现的 `extra_issues` 只代表模型审计，需另行验证。这份报告不授予发布权限。

#### 单独指定进化决策模型

内循环、外循环和 `self_iterate.py autonomous` 支持单独配置策略模型。策略模型读取开发集反馈、诊断和已有方法，选择修改方向与目标文件，并通过 `focus_guidance` 指导执行模型。分析、探针合成、规则提炼和补丁生成沿用原模型配置。基线与候选使用同一分析模型，独立评测及发布条件保持不变。

例如，已设置环境变量 `STRATEGY_MODEL` 为可用的 Codex 模型名时，可以用下面的命令让 Antigravity 执行分析，让 Codex 指导进化。

```sh
python3 rsi-orchestrator/outer_loop.py \
  --suite reports/development.json --work-dir reports/strategy_run_001 \
  --provider antigravity --model gemini-4-neon-medium \
  --strategy-provider codex --strategy-model "$STRATEGY_MODEL" \
  --strategy-reasoning-effort high
```

同一服务商只需加 `--strategy-model`。省略全部策略参数时沿用原配置。切换服务商时，未指定的模型名和推理强度采用对应后端的默认配置。显式指定策略参数后，决策结果中的 `strategy_config` 记录所请求的配置。`--judge-model` 用于裁判，和进化决策分开配置。

#### 策略代码的自动进化

RSI 根据开发证据自行选择是否修改、修改哪些文件，以及采用规则、代码、框架或联合修改。选择代码修改但缺少有效目标时，决策模型有一次纠正机会，仍无有效目标就结束本轮。明确选择新增、合并或跳过规则时，系统按选择执行。只有未声明动作的旧提案才使用相似度推断。

三个 RSI 组件中的普通源码、文本配置和文档默认可修改。每轮重新扫描工作区，模型可以新增、重构或删除普通模块，也能修改[决策与提案逻辑](rsi_orchestrator/evolution/proposals.py)、[决策提示词](rsi_orchestrator/evolution/decision_prompts.py)及内外循环。新模块无需事先登记。已有函数行为题的索引仅用于识别需重测的函数。

[源码保护策略](rsi_orchestrator/evolution/code_policy.py) 列出不可修改的评估器、测试、门禁、发布和运行保护文件。共用的 [PR 评分判定](../rsi-analysis/rsi_analysis/core/assessment.py) 独立保存。混合模块里的受保护定义会在决策上下文中列出。已有提示词文件仅允许修改字符串常量。路径越界、链接、直接访问受保护运行时的改动会被拒绝。知识库条目仍走有来源的规则变更流程。

普通模块使用逐题对照验证。单独修改决策提示词或迭代逻辑未必能改变当轮评测结果，不能凭修改本身获得发布资格。涉及已有专项测试入口时，还需要通过对应的行为测试。

开发套件和封存套件都可以混合 PR 题与函数行为题。行为题用 `operation` 指定函数名，`inputs` 填写关键字参数，实例方法的构造参数放在 `inputs.init`。可用 `field` 投影返回值，省略时比较完整 JSON。下面的题检查分布式配置。

```json
{
  "id": "parallel-world-size",
  "operation": "make_vllm_config",
  "inputs": {"tp_size": 2, "pp_size": 3, "dp_size": 4},
  "field": ["parallel_config", "world_size_across_dp"],
  "expected_output": 24,
  "expected_decision": "REQUEST_CHANGES"
}
```

在行为题里，`REQUEST_CHANGES` 标记需要改进的目标，`APPROVE` 标记应保持正确的对照。预期输出要来自独立参考。候选进程只获得函数及输入，父进程比较输出。用例改名、变更预期值或更换投影都不能复用相同操作与输入作为封存题。单函数代码发布要求开发集和封存集均有该函数的直接改善，其他题提分不能替代。单仓内循环仅暂存此类补丁，并在 `pending_operation` 标记待评函数。

#### 框架级自迭代

外循环的 `FRAMEWORK_EVOLVE` 可以重组多个策略入口、拆分共享模块、调整多 Agent 的职责分配和跨阶段交接。系统会在工作目录生成 `workflow.json`。提案模型能看到阶段职责、公开接口、关键调用关系、框架模块依赖和开发集失败记录。这里的调用关系来自静态源码，运行时是否走过新增函数由独立行为测试记录。

[框架校验器](rsi_orchestrator/evolution/framework.py) 允许在 `rsi-analysis/rsi_analysis/framework/`、`rsi-mock/rsi_mock/framework/` 与 `rsi-orchestrator/rsi_orchestrator/framework/` 创建或修改 Python 模块。文件名使用小写蛇形命名。模块内可定义多个无装饰器、无注解的纯计算函数。入口通过函数内显式导入调用同组件的辅助函数。可同时重构多个组件，禁止引入跨包运行依赖。保留入口签名和组件协议。证据标准、校验钩子、测试、评测与发布代码不开放给提案模型。

模型用以下格式提出跨文件改动。示例仅说明拆分方式，行为完全相同的重构不能单独通过收益检查。

```json
{
  "edits": [
    {
      "path": "rsi-mock/rsi_mock/mock_dist_fixtures.py",
      "target": "world_size_across_dp = world_size * dp_size",
      "replacement": "from rsi_mock.framework.parallel import total\n    world_size_across_dp = total(world_size, dp_size)"
    },
    {
      "action": "create",
      "path": "rsi-mock/rsi_mock/framework/parallel.py",
      "content": "def total(size, dp):\n    return size * dp\n"
    }
  ]
}
```

可用 `self_iterate.py evolve-code --framework --target-files ... --out-patch framework.json` 单独生成候选。普通模块也可使用多文件提案。文件新增用 `{"action":"create","path":"...","content":"..."}`，删除用 `{"action":"delete","path":"..."}`。框架产物使用 `rsi.framework/v1` JSON，包含每个文件的基线摘要与候选源码，由编排器解析。单独生成不会修改正式源码。正式发布用上面的外循环命令。

1. 所有文件一起验证。禁止路径越界、链接和覆盖已有文件的创建请求。托管的 framework 辅助模块还会检查循环依赖及函数可达性。
2. 两个评测集合对每个受影响的专项测试入口都要有目标题和对照题。每个集合都必须有受影响入口取得改善，其他入口可以维持原有能力。托管辅助模块内新增或修改的函数在两个集合中都必须实际执行。PR 题必须用 `split_group` 标记同一缺陷家族，函数行为题也可用它分组，防止相似变体跨集合或重复作为封存题。相似性无法仅靠 ID 自动判定。
3. [独立评测](rsi_orchestrator/evolution/safeguards.py) 重新执行开发集对照并比对历史能力，再运行一次封存集对照。评测通过后签发绑定本次文件内容及历史记录的一次性内存凭据。[发布模块](rsi_orchestrator/evolution/release.py) 在锁内消费凭据，重新核对摘要，先写依赖，再更新入口与历史记录。普通写入异常会撤销整组更新，包括移除本轮新建的文件和恢复本轮删除的文件。
4. 行为测试在独立 Python 进程中运行，只接收操作和输入。运行时审计限制文件、网络与子进程操作。权限划分在应用层实现，进程仍可能使用同一系统账号。生产环境仍应隔离发布账号与运行环境，尤其是执行模型生成的探针时。多文件回滚不提供断电恢复或读进程的事务隔离。

### 4. 运行单元测试

```sh
(cd rsi-analysis && python3 -B -m unittest discover -s tests)
(cd rsi-mock && python3 -B -m unittest discover -s tests)
(cd rsi-orchestrator && python3 -B -m unittest discover -s tests)
```
