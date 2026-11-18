# RSI 分析 Agent

从本地 Git 仓库或解压后的源码目录分析「请求接入 → 调度 → Prefill → KV 传输 → Decode → 响应与清理」六个环节。大模型决定具体路径、排查顺序、方法选择和深入程度，给出触发条件、首次出错的代码位置、下游影响和修复建议。输入可以只有一个推理引擎版本的源码。

## 运行

需要 Python 3.9+、Git，以及支持 OpenAI 兼容 Chat Completions 的模型服务。填写服务的完整接口地址和模型名，通过当前 shell 的 `RSI_API_KEY` 环境变量提供密钥。无需认证的本地服务可以省略密钥。程序把源码片段与工具结果发给选定的模型服务。

```sh
export RSI_MODEL_URL='https://your-provider.example/v1/chat/completions'
export RSI_MODEL='your-model'
python3 rsi-analysis/main.py /path/to/repository --ref my-branch > analysis.json
```

地址和模型也可以通过 `--model-url` 和 `--model` 提供。已登录的 Codex CLI 可通过 `--provider codex` 显式启用。

## 离线源码输入

本地 Git 仓库通过 `--ref` 选择已有分支、标签或 Commit，默认读取 `HEAD` 的已提交文件。Git 历史读取和代码搜索均在本地执行。`--base` 要求本地已有相应历史。

ZIP/TAR 下载后，先解压，再将源码根目录交给程序。目录模式分析当前文件内容，并在临时目录构造 Git 快照。报告的 `source_inputs` 标明输入类型、原始目录、内容树哈希和快照 Commit。目录快照的 Commit 由程序生成，原始上游 Commit 需要通过下载记录确认。

```sh
python3 rsi-analysis/main.py /data/offline/vllm-ascend-my-branch \
  --source-kind directory \
  --scenario 'Ascend，P/D 分离，异步调度，关注 KV 传输失败与取消' \
  > /data/reports/analysis.json
```

普通源码目录可自动识别，`--source-kind directory` 可明确选择目录模式，包括源码放在另一个 Git 仓库内的情况。目录模式省略 `--ref`、`--base` 和 `--previous-release`。

也可通过 `--upstream /data/offline/vllm-matching-source` 提供配套的上游源码目录，省略 `--upstream-ref`。上游是 Git 仓库时，可以显式指定配套版本。缺少上游实现的环节会记录覆盖缺口。

目录快照跳过 `.git`、Python 缓存、虚拟环境、`node_modules` 和符号链接或其他非普通文件。跳过的路径记录在 `source_inputs.<repo>.excluded_paths`。输出报告应放在源码目录外，避免下次分析把报告一并纳入源码快照。

完全断网时，将模型接口配置为已启动的本地服务，例如 `RSI_MODEL_URL=http://127.0.0.1:8000/v1/chat/completions`，填写该服务实际提供的 `RSI_MODEL`，并加上 `--community off`。使用远程模型接口时，源码片段将经网络发送给该服务。

## 分析推理引擎新版本

只有发布版源码时，直接传入目录或指定本地标签。若知道先前使用的版本，可以用 `--previous-release` 比较两个标签各自的源码，即使两个发布分支已经分叉。以下标签名为占位符。

```sh
python3 rsi-analysis/main.py /data/engine --ref NEW_TAG > snapshot.json
python3 rsi-analysis/main.py /data/engine --ref NEW_TAG --previous-release OLD_TAG > upgrade.json
```

无需提供故障描述。`--scenario` 是可选的部署背景，例如启用的后端、P/D 拓扑或已知症状。缺少背景时，模型从当前版本的配置和注册代码选择可达路径，在报告中注明假设。单版本分析只能定位当前源码中的风险，引入版本需要另行取证。

## 分析 vLLM-Ascend 分支

vLLM 的 API Server 负责接收请求和返回流式响应，Engine Core 负责调度，Ascend 通过平台插件接入。实际生效的 runner、补丁、通信和 KV 路径由目标版本和配置决定。 [vLLM 进程架构](https://docs.vllm.ai/en/latest/design/arch_overview/) · [插件加载机制](https://docs.vllm.ai/en/stable/design/plugin_system/)

同时传入 vLLM-Ascend 分支和与它匹配的 vLLM 版本，可以追踪跨仓库的交接。`--scenario` 可写入已知的部署配置。`--base` 可指定对比基线，程序比较共同祖先与目标 Commit。两种比较模式都允许模型按目录检索变更文件、分段阅读差异和旧版源码，再沿目标版本的调用链追踪影响。

```sh
python3 rsi-analysis/main.py /path/to/vllm-ascend \
  --ref my-branch --base origin/main \
  --upstream /path/to/vllm --upstream-ref matching-vllm-commit \
  --scenario 'P/D 分离，异步调度，启用 KV Pool，关注取消和部分装载失败' \
  > analysis.json
```

将 `matching-vllm-commit` 替换为该 Ascend 分支实际配套的 Commit 或版本标签。只传插件仓库时，上游源码缺失的入口或响应阶段可标为 `external`。

## 镜像双仓盲测

把包含两份源码的父目录交给 Agent。程序按 `vllm_ascend` 和 `vllm` 的 Python 包入口发现源码树，也可从插件目录发现同级引擎源码。盲测省略 `--scenario` 和 `--upstream`，Agent 自己从注册、补丁和调用代码建立路径和部署假设。存在多份候选时可显式指定目标和配套 `--upstream`。双仓分析会早期提醒模型定位上游实际入口、调用方或基类，并持续列出尚未映射的生命周期环节。报告用 `scenario_supplied` 记录是否给过外部说明，用 `source_coverage` 分别记录两仓的源码阅读和阶段引证。双仓分析的 `complete` 要求两份源码均有阶段检查证据，并满足六阶段覆盖和方法结论要求。

## 由模型选择初查读点

无场景说明的源码快照分析在轮次预算至少为 12 时使用六阶段初查，单仓和双仓都走这个流程。模型先用一轮查看当前仓库的路径与声明索引，为各阶段选择文件、实现或交接语句。控制器验证选点并读取至多 28 行的源码窗口，随后为各有窗口的环节分配一轮，由模型判断实际调用、启用条件和保护条件。跨仓分析时，模型可以从两份源码选取生产者与消费者。只有文件或函数入口的窗口会被标明。

模型发现源码中可继续查明的缺口时，可返回 `next_reads` 和 `next_read_reason`，每阶段至多提出三个补读请求。补读可按限定符号或字面调用在仓库中定位，也可按文件和已观察到的行号读取。六阶段首轮扫描完成后，控制器优先处理尚未建立交接的阶段，再补查已定位阶段的调用方、注册条件和实际消费者。新旧窗口共同参与评估；模型可修正路径或撤回旧阶段检查。部署配置未知须单独列为假设，不能用入口或类名证明分支启用。

搜索多命中时返回结构化候选及不透明的 `candidate_id`，不会自动读取第一个命中。模型在一轮共享选择中比较各阶段的候选，选择需要打开的实现或调用点，也可收窄查询，并决定后续评估的优先级。预览仅是导航，选中并读出的源码窗口才能引用。单条请求错误不影响其他有效请求。无初始窗口但有搜索候选的阶段也可以进入选择流程。

补读回复缺少 `reason`，但已有 `countercheck` 或 `next_read_reason` 时，控制器使用模型自己的解释并记录 `normalizations`；不补造路径或结论。其他校验失败会在预算允许时带着原窗口、无效回复和具体错误纠正一次。候选选择回复也至多纠正一次。纠正仍失败时保留先前有效记录，明确记录错误；有效的未定位回复则撤回旧阶段检查。

纠错后若仅调用链中的某条边仍有引文或锚点校验错误，则将该边标为缺口，保留其他已校验的源码和阶段观察，结果记为 `assessed_partial`、方法结论保持未决。带行号的语句锚点只有在行号和语句都与已读源码逐字一致时才去掉显示前缀。开放问题可为文本，或包含 `question`、`detail`、`next_read`、`evidence` 的对象；报告同时保存问题列表与 `open_question_details`，不会因对象形式而丢掉有效的后续取证计划。

初查含补读最多用 `min(13, max_turns - 4)` 轮，为后续深查保留至少四轮。默认 16 轮的候选选择、追加评估及纠错共用至多五次额外调用；12 轮共用一次。重复窗口不触发评估，读取失败可触发候选选择，所有实际调用均计入 `lifecycle_survey.model_calls`。`lifecycle_survey.phases.<phase>.followup` 记录补读请求、模型选中的候选、新读点、错误及纠正结果；预算不足标为 `deferred_budget`，供后续继续取证。

模型通过 `call_chain` 记录同一资源和兼容配置下的五条证据边：启用条件、生产者、交接、消费者和保护条件。每条边记录资源身份、观察、源码引用和逐字语句锚点，缺边则记录 `gap`。控制器校验引文和锚点，并拒绝用声明、导入或注释充当行为证据；调用链是否语义一致仍由模型判断。初查中链路未闭合的风险支持结论会降为未决。最终 finding 必须提供五条边的证据，缺边的假设保留为开放问题。实际部署和运行效果仍须另行验证。`coverage` 反映有效的阶段检查。

开启社区查询且初查后仍剩至少 9 轮时，Agent 从初查未排除的疑点中选一个，再从配置的社区仓库列表里选择至多两个相关项目，按公开技术主题搜索已合并的 PR。Agent 从补丁提炼检查问题，并回到当前源码取证。这个过程最多使用 5 次模型调用，仍为后续深查保留至少 4 轮。源码补读优先；默认 16 轮下，初查与补读实际用量超过 7 轮时跳过这段固定社区流程，深查仍可按需使用社区工具。`--max-turns 22` 可同时容纳完整六阶段补读、固定社区流程和四轮深查。报告在 `community_followup` 记录候选、补丁、采用的经验和当前证据。`verification.chain` 分别记录状态更新、交接、消费者和保护条件的源码引用或缺口。回查中的单条读请求有误时，其他有效请求继续执行。线上检索可用 `--community off` 关闭。

## 分析流程

1. **准备线索。** 程序固定源码版本，收集可能的入口、配置、调度、执行、数据传输和输出文件。程序也按五种方法抽样返回代码行，例如有效长度、释放、失败状态和跨 Rank 通信的位置。模型结合配置和调用者判断能否到达这些位置。
2. **先提交一条可达路径。** 找到有源码依据的交接点后，就可提交一个环节和一个可证伪的问题。后续按环节增补或修订计划，最终报告固定列出六个环节，尚未涉及的阶段标为 `unresolved`。每个已定位的环节记录具体调用、输入、输出、启用条件、源码依据和检查问题。环节标识依次为 `ingress`、`scheduling`、`prefill`、`kv_transfer`、`decode`、`response_cleanup`。实际执行中的缓存命中、重复 Decode、阶段交叠和流式返回由模型按源码判断。取消、超时、失败和重试贯穿各环节。
3. **选择路径和方法。** 模型可以从任意风险入口深入，向上追生产者、向下追消费者，也可以调整关注顺序。若怀疑 KV 部分加载失败，可以先查 Connector，再反查调度器何时放行，并顺查 Decode 是否使用无效 Block。若场景关闭远端传输，以源码证据将 KV 传输标为 `not_applicable`。缺上游源码的环节标为 `external` 或 `unresolved`。
4. **执行并改进稳定性排查方法。** `methods.json` 提供五种基础方法。模型按当前环节读取已学细化，将方法转化为当前代码的问题。发现知识缺口时，按需查询社区修复、读补丁并提炼方法，再回到当前分支检查。跨环节追踪保持请求或资源身份一致。基础方法参考本地 `AI-Infra-Auto-Driven-SKILLS` 的审查流程、生产者与消费者契约、事故案例和功能组合检查。历史 `patterns.json` 按环节和方法提供适用条件、读码步骤、反证和来源 PR。
5. **定位并给出方案。** 每项 finding 记录从触发点到影响的事件链、已检查的保护条件，以及修复建议 `repair`。其中 `site` 引用读过的源码行，`anchor` 摘录建议改动处的现有语句，程序核对引文是否位于该行范围，`change` 说明修改，`rationale` 解释如何恢复不变量，`preserve` 说明需要保留的行为。旧版本引用可放入 `baseline_evidence`。当前故障链与修复位置须由目标版本或配套上游源码支撑。报告中的 `validation` 供后续硬件验证使用。
6. **说明覆盖范围。** 报告写明生命周期 `lifecycle` 和各阶段 `coverage`。`reviewed` 表示已有详细检查及源码引用，记录所用方法、问题、观察、反证及结果。`mapped_only` 表示仅定位了阶段，`external`、`unresolved`、`not_applicable` 分别记录外部实现、尚未定位、当前场景不适用。`review_status=partial` 表示仍有未检查或未解决的环节。`complete` 表示六环节的源码检查已交代清楚，故障假设仍为 `runtime_unverified`。

模型先看六个环节各自交付什么、由谁消费。计划被接受后，控制器返回六阶段的定位状态，以及首要环节适用的社区模式。模型可沿同一请求、Block 或 Token 的实际交接路径深挖，再回看覆盖缺口。下表中的方法可跨环节复用。

| 方法 | 请求生命周期中的检查示例 |
| --- | --- |
| 反查生产者与消费者契约 | 请求转换是否丢字段，Prefill 产出的 KV 是否符合传输和 Decode 的布局 |
| 核对资源身份与所有权 | 缓存、请求和后台任务是否持有同一 Block，完成或取消后由谁回收 |
| 重建事件先后与可见性 | Prefill 完成、传输完成、Decode 读取及缓冲区复用之间如何保证顺序 |
| 核对状态交接与失败恢复 | 调度抢占、部分失败、旧回调和响应终止是否保留正确状态与回收出口 |
| 比较参与方分支与共享状态 | P/D 两端及各 Rank 的布局、调用顺序和分支条件是否一致 |

遇到“某版本在客户环境确实出现过故障”但没有更多症状时，把这条信息作为背景。先从目标插件确认实际实现和注册条件，再追踪同一份数据经过的生产者、消费者和保护条件。Python 代码可用 `find_definitions` 搜索 `Class.method`，工具识别重载声明、声明桩和实际实现，优先定位可执行函数体。通过 `read_matches` 同时获取前一到两个命中的可引用源码窗口，再用 `read_file(path, center=行号)` 读取前后各至多 20 行。源码引用按实际返回范围校验。使用显式起止行时，一次返回至多 80 行，并给出续读位置 `next_start`。整个过程为静态分析，硬件验证场景仅作为报告中的建议。

完成一项检查后，Agent 可通过 `save_stage_review` 提前校验并保存阶段记录。后续报告可复用该记录，直到模型更新对应记录或修改该阶段或场景。焦点问题仍未解决时，在方法记录的 `next_read` 中写出能区分两种解释的具体符号、配置或缺失资料。若提前提交空发现报告、仍有至少两轮、且焦点环节有这样的未决检查，控制器会回送其中一项，给 Agent 一次继续取证的机会。部署配置或实现缺失时，可在报告中保留疑点。

默认有 16 个分析轮次，每轮可以批量请求最多 6 项工具操作。可用 `--max-turns` 调整。整次运行最多额外给 2 次 JSON 或动作外层格式纠错机会，计入实际模型调用数 `model_rounds`。若调查预算用尽且已有计划，控制器还允许一次专用于提交报告的调用；它返回上一次校验错误和已读行范围，继续执行相同的证据校验。使用时计入 `model_rounds` 并标记 `extra_report_call`。这次修正里仍不合格的阶段记录和发现会被逐项剔除，`rejected_entries` 保留字段、原始下标和原因，整体状态记为 `partial`。报告的 `analysis_stats` 记录分析轮数、协议错误和额外重试数、工具检查错误数、首次计划轮次及是否触发定向追查。官方 DeepSeek 地址默认请求 JSON 对象；其他兼容服务支持时可用 `--json-mode on`，也可显式关闭。`--model-timeout` 可调整每次模型调用的秒数，默认 Chat Completions 为 90 秒，Codex 为 180 秒。API Key 只用于请求认证。

如果最后一轮的动作外层缺失、提交格式不可用或模型请求失败，控制器会生成 `review_status=partial` 的报告。报告保留已保存的阶段检查、`lifecycle_survey` 中经校验的初查证据以及已有的 `community_followup` 回查记录，并在 `final_submission.error` 记录失败原因。

## 按环节学习社区经验

社区查询默认启用。模型根据当前环节和具体风险决定是否查询。默认范围是 vLLM、vLLM-Ascend、SGLang 的已合并 PR，可重复传入 `--community-repo owner/repository` 改成需要的仓库集合。每次分析默认最多 12 个 GitHub HTTP 请求，通过 `--community-budget` 调整。一次搜索用一个请求，读取一个 PR 的元数据和一页变更文件用两个请求。GitHub 公共数据可匿名读取，配置 `RSI_GITHUB_TOKEN` 或 `GITHUB_TOKEN` 可使用认证额度。 [GitHub 搜索接口](https://docs.github.com/en/rest/search/search) · [PR 文件接口](https://docs.github.com/en/rest/pulls/pulls)

离线时也可使用已有的社区经验。`community_lookup.local_patterns_offered` 记录控制器向模型提供过哪些模式。模型在阶段方法记录中引用实际用过的 `pattern_ids` 或 `refinement_ids`，校验通过的来源保存在 `coverage[].methods[].community_references`。在线搜索的环节和结果数在 `community_lookup.searches`，本轮读取的修复另见 `fixes_read`。对交付代码可加 `--community-public-queries`，此时发往 GitHub 搜索端点的关键词只取自预设的公共环节词表。

模型使用以下工具完成学习。

- `get_analysis_methods(phase)` 读取当前环节适用的方法细化和版本号。
- `search_community_fixes(phase, query, repository)` 根据环节和技术线索搜索已合并 PR。
- `read_community_fix(repository, number, paths, page)` 读取说明、合并 Commit 和选定的补丁。文件列表按页读取，返回结果标记补丁是否完整。
- `update_analysis_method(method_id, expected_revision, refinement, evidence)` 为现有方法添加或修订一个可迁移的排查步骤。程序核对本轮读到的补丁原文，并将方法细化写入本地。

例如，排查 KV 传输的取消路径时，模型可搜索异步装载和资源回收的历史修复。阅读后把“追取消处理、追完成通知、核对最后回收者”提炼为所有权或状态交接方法的细化。随后检查本次分支是否有同样的交接风险。

本地默认保存到 `learned_methods.json`，可用 `--methods-store /path/to/learned_methods.json` 更换位置或让多个分析共享。条目按方法及失效机制归并，包含适用环节、前提、读代码步骤、反证、小例子和来源 URL/合并 Commit/文件路径。PR 正文和补丁仅保留在本次运行内存中。保存状态 `source_reviewed` 表示已读修复依据，方法迁移效果仍需评估。

更新采用文件锁和原子替换，并检查方法版本。并发修改同一方法会让模型重新读取后再合并。重复提交相同内容保持幂等。方法库旁的 `.lock` 文件用于协调写入。报告中的 `method_updates` 记录本轮修订，`community_lookup` 记录查询次数及读过的来源链接。

GitHub 无法访问或额度耗尽时，工具返回原因，模型可继续使用已有方法和本地源码。当前分支的故障结论仍须引用本轮的源码证据。
