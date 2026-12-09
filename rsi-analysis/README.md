# RSI 分析 Agent

面向 **vLLM / vLLM-Ascend / SGLang / SGLang-NPU** 等主流分布式推理引擎与插件仓库，统一支持 **PR Diff、整分支、整仓盲扫、部署场景、超大崩溃日志** 全部输入模式。融合**确定性 AST 静态程序分析（`static_facts`）**、**确定性运行日志取证（`runtime_facts`）**、**“6 纵 + 3 横”正交系统维度**、**症状驱动故障归因（`--symptom` / `--symptom-log`）**与**动态 Mock 复现闭环（`auto_repro` / `active_mock_probe`）**，提供端到端稳定性分析与外循环自迭代评测。

## 目录结构

```text
rsi-analysis/
├── pyproject.toml              # Python 包配置
├── main.py / outer_loop.py / benchmark_suite.py / auto_repro.py / pr_mock_e2e.py / ...  # 顶层薄 CLI 入口
├── rsi_analysis/
│   ├── cli/                    # CLI 入口（main.py, offline_review.py）
│   ├── core/                   # 收敛控制器、生命周期与横切维度、提示词、静态/日志取证
│   │   ├── convergence.py      # 轮转与硬收敛门禁（横切维度门禁 + --symptom 外部对应门禁）
│   │   ├── lifecycle.py        # 6 阶段请求生命周期 + 3 条正交横切系统维度（跨引擎触发）
│   │   ├── static_facts.py     # 确定性 AST 静态程序事实（零 LLM 成本，支持按需工具调用）
│   │   ├── runtime_facts.py    # 确定性运行日志取证器（告警突发/卡死倒推/跨 rank 分叉/超时对齐）
│   │   └── prompts.py          # 全模式静态事实指令、PR Diff / 场景 / 横切 / 症状归因指令
│   ├── inputs/                 # Git/目录快照、PR diff 分片、scenario/topology/symptom 日志锚点
│   ├── models/                 # Chat / Codex / Antigravity 模型适配层
│   ├── verification/           # auto_repro、active_mock_probe、pr_mock_e2e、probe_library、probe_introspect、vllm_env_adapter、mock_dist_fixtures
│   ├── evolution/              # benchmark_suite（含离线 --llm-judge）、outer_loop、self_iterate
│   └── resources/              # converge.md、methods.json、learned_methods.json、patterns.json、probes/（可复用探针库）
└── tests/                      # 182 项单元测试
```

## 核心分析维度（6 纵 + 3 横 + 双取证引擎）

- **纵轴（请求生命周期 6 阶段）**：`ingress`（请求接入）→ `scheduling`（调度）→ `prefill` → `kv_transfer`（KV 传输）→ `decode` → `response_cleanup`（响应与清理）。
- **横轴（3 条正交系统横切维度，按拓扑/症状/AST 事实自动激活，跨 vLLM/SGLang 通用）**：
  - `cross_replica_sync`（跨副本与集合通信一致性）：核查活跃 rank 与空转 rank（`dummy_run` / `execute_dummy_batch` / `forward_idle`）在 DP/EP/TP/PP 下的 `all_reduce/all_gather/all_to_all` 次数、顺序与守卫对称性；
  - `execution_mode_parity`（执行态与图编译等价性）：核查 `eager` vs `ACL/CUDA/NPU Graph` vs `torch.compile/piecewise` vs padding 槽位（`-1`）的等价性；
  - `async_step_handoff`（跨步异步与状态机交接）：核查 Step `t → t+1` 异步调度 / overlap 调度、抢占、跳过与卸载同步。
- **确定性 AST 静态程序事实（`static_facts.py`，零 LLM 成本，全模式生效）**：首轮自动扫描改动文件或整仓/日志锚点，并注册为按需工具 `analyze_static_facts(paths=[...])`，覆盖 `import_cycles`（含跨包隐式 `__init__.py`）、`attribute_type_splits`（含基类提示）、`triton_kernel_hazards`（负槽位未 clamp 指针算术 + 缓存 `CompiledKernel` 二次启动 arity 检查）、`context_guard_hazards`、`collective_asymmetry_hazards`。
- **确定性运行日志取证（`runtime_facts.py`，零 LLM 成本，与 `static_facts` 对称）**：针对任意大小的崩溃/挂死日志提取 4 类客观事实（周期性告警突发分组、卡死起点倒推、跨 rank 报错与堆栈帧集合分叉、超时阈值对齐），前置注入推理 prompt 并随报告落盘可审计。

## 症状驱动归因模式（`--symptom` / `--symptom-log`）

当已有明确线上故障现象、启动脚本或超大崩溃日志（如数百 KB）时，可传入 `--symptom` 与 `--symptom-log`（日志不占 `--symptom` 的 4000 字符上限），自动切换至 `incident_attribution` 模式：

```sh
python3 rsi-analysis/main.py /path/to/vllm-ascend \
  --upstream /path/to/vllm \
  --scenario 'HCCL_EXEC_TIMEOUT=204 vllm serve /model --data-parallel-size 8 --async-scheduling --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --symptom 'DP=8 运行期 7:1 挂死超时' \
  --symptom-log /path/to/crash_279kb.log \
  --community off --provider antigravity --model gemini-4-neon-medium > report.json
```

控制器在收敛前强制检查：所有激活的横切维度均须有源码证据核查，且至少有一条 `supported/blocked` issue 通过 `explains_symptom` 完整解释给定现象（或给出源码证实的 `symptom_resolution`），否则拒绝 `converged`。

## 运行

需要 Python 3.9+、Git，以及支持 OpenAI 兼容 Chat Completions 的模型服务。填写服务的完整接口地址和模型名，通过当前 shell 的 `RSI_API_KEY` 环境变量提供密钥。无需认证的本地服务可以省略密钥。程序把源码片段与工具结果发给选定的模型服务。

```sh
export RSI_MODEL_URL='https://your-provider.example/v1/chat/completions'
export RSI_MODEL='your-model'
python3 rsi-analysis/main.py /path/to/repository --ref my-branch > analysis.json
```

地址和模型也可以通过 `--model-url` 和 `--model` 提供。已登录的 Codex CLI 可通过 `--provider codex` 显式启用，已登录的 Antigravity CLI（`agy`）可通过 `--provider antigravity` 启用。

```sh
python3 rsi-analysis/main.py /path/to/repository \
  --provider codex --model gpt-5.6-sol --reasoning-effort high \
  --checkpoint /path/to/state.json > analysis.json

python3 rsi-analysis/main.py /path/to/repository \
  --provider antigravity --model gemini-3.8-flash-high --reasoning-effort high \
  --checkpoint /path/to/state.json > analysis.json
```

Codex 同样使用完整对话和无损去重的源码池，不裁剪上下文、不设置累计 token 上限。
报告记录实际配置的模型、推理强度，以及 CLI 返回的输入、输出与缓存 token 用量。
恢复已有证据时加 `--resume`，并保持源码和分析范围一致；换模型后的断点续跑不属于从零盲测。
CLI 使用独立的 Responses 接口时，通过 `--codex-base-url https://your-provider.example/v1`
显式指定；认证复用 CLI 登录，其他用户全局配置不进入本次调用。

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

将 `matching-vllm-commit` 替换为该 Ascend 分支实际配套的 Commit 或版本标签。只传插件仓库时，上游源码缺失的入口或响应阶段可标为 `blocked` 并说明缺少的实现。

## 镜像双仓盲测

把包含两份源码的父目录交给 Agent。程序按 `vllm_ascend` 和 `vllm` 的 Python 包入口发现源码树，也可从插件目录发现同级引擎源码。盲测省略 `--scenario` 和 `--upstream`，Agent 自己从注册、补丁和调用代码建立路径和部署假设。存在多份候选时可显式指定目标和配套 `--upstream`。双仓分析会早期提醒模型定位上游实际入口、调用方或基类，并持续列出尚未映射的生命周期环节。报告用 `scenario_supplied` 记录是否给过外部说明，用 `source_coverage` 分别记录两仓的源码阅读和阶段引证。

## 搜索与逐项判定

模型自主选择源码路线，交替扫描新分支和跟进已登记的疑点。每轮可批量请求最多六项工具操作，并同时保存多个已读证据支持的疑点和阶段检查。搜索命中用于导航，只有模型选中并读取的源码可以引用。输入只包含插件时，应把不在当前快照内的关键实现列为缺口。

控制器在待查阶段与开放疑点之间交替分配机会，两类待办分别轮转。已判定或明确受阻的项目暂时退出，模型重新打开后可继续参与。`work_item` 指定本轮需要推进的项目，具体检索词、候选、源码位置和判定由模型决定。`work_evidence` 恢复该项目的已有引文。`work_history` 保存每次机会、模型更新和新增窗口，轮转位置随 checkpoint 保存。仅修改问题措辞不会被计为新增证据。已登记疑点的初始问题另存为 `initial_question`，便于核对机制是否改变。

每次取回可引用源码后，控制器给原项目一次 `assess` 机会，要求先更新该阶段或疑点的判断，再继续轮转；这次机会内继续读码不会无限续占。反证是否决定性仍由模型根据原假设、配置和实际路径判断。评估机会与原地纠错均随 checkpoint 保存。

已引用的源码通过 `shared_evidence` 跨阶段、跨疑点共享，记录改写后仍保留历史引文；`read_index` 列出所有打开过的窗口，可用 `get_evidence` 恢复原文。`recent_source` 把全部已打开的源码窗口提供给所有项目。`work_reads` 恢复当前项目全部源码读点，缓存命中与 `get_evidence` 的取回同样计入，`work_observations` 保留该项目全部工具结果。模型每次推进疑点时都看到初始假设和反证核对要求：已有守卫或实现排除原假设时应直接判定；不同机制另行登记。控制器不按函数名或源码模式替模型决定真假。

协议、记录或工具参数校验失败后，控制器优先在原项目纠错，提供被拒记录、具体错误和可用的源码行为行；连续两次纠错后继续轮转。未纠正的记录随原项目保留，失败回复不再作为 assistant 历史重放，源码观察和具体纠错记录仍然保留。反馈不传给无关项目；任一项目提交有效更新后，会清除各处对应的旧纠错记录。JSON 围栏、单工具对象和顶层 issues/coverage 容器可作结构转换，但不补造状态、引文或判定。纠错次数只约束连续占用机会，不作为分析完成条件。checkpoint 保存共享引文、读点、工具观察和待纠错状态；恢复时重新从固定源码生成工具观察中的代码。

- `issues` 保存全部已登记疑点、触发配置、资源身份、源码引文和下一读点。`open` 表示需要继续读源码。`supported` 需要五条有源码锚点的调用链证据。`refuted` 需要实际执行路径上的决定性反证。`blocked` 需要指出不可获取的源码、配置或运行时观测，并说明已经尝试过什么。
- `coverage` 对接入、调度、Prefill、KV 传输、Decode、响应与清理逐阶段记录已检查边界、可继续的读点或外部缺口。覆盖阶段数与具体疑点数分别统计。
- `issue_summary` 分别统计发现、支持、排除、受阻和仍需继续的数量。所有登记疑点都有结论或明确阻塞、六阶段均有交代且完成最终覆盖回看后，报告标记为 \`investigation_status=converged\`。存在外部缺口时仍为 \`review_status=partial\`。源码支持的风险需要另行验证运行效果。

默认不限定模型调用次数。\`--max-seconds\` 默认关闭总时长上限，只有显式传入正数时才在两次调用之间检查时间上限。\`--max-turns\` 可选，用作调用上限。触发上限、操作员中断或连续重复动作时，报告标记为 \`interrupted\`，保留各项已接受的证据和未决读点。\`--model-timeout\` 控制每次模型调用超时。

使用 \`--checkpoint /path/to/state.json\` 保存可续跑状态。中断后用同一源码和范围加 \`--resume --checkpoint /path/to/state.json\`。恢复时校验提交并重新打开已记录的源码窗口。建议将状态文件保存在源码目录之外。

## 按环节学习社区经验

社区查询默认启用。模型根据当前环节和具体风险决定是否查询。默认范围是 vLLM、vLLM-Ascend、SGLang 的已合并 PR，可重复传入 `--community-repo owner/repository` 改成需要的仓库集合。每次分析默认最多 12 个 GitHub HTTP 请求，通过 `--community-budget` 调整。一次搜索用一个请求，读取一个 PR 的元数据和一页变更文件用两个请求。GitHub 公共数据可匿名读取，配置 `RSI_GITHUB_TOKEN` 或 `GITHUB_TOKEN` 可使用认证额度。 [GitHub 搜索接口](https://docs.github.com/en/rest/search/search) · [PR 文件接口](https://docs.github.com/en/rest/pulls/pulls)

在线搜索的环节和结果数在 `community_lookup.searches`，本轮读取的修复另见 `fixes_read`。对交付代码可加 `--community-public-queries`，此时发往 GitHub 搜索端点的关键词只取自预设的公共环节词表。

模型使用以下工具完成学习。

- `get_analysis_methods(phase)` 读取当前环节适用的方法细化和版本号。
- `search_community_fixes(phase, query, repository)` 根据环节和技术线索搜索已合并 PR。
- `read_community_fix(repository, number, paths, page)` 读取说明、合并 Commit 和选定的补丁。文件列表按页读取，返回结果标记补丁是否完整。
- `update_analysis_method(method_id, expected_revision, refinement, evidence)` 为现有方法添加或修订一个可迁移的排查步骤。程序核对本轮读到的补丁原文，并将方法细化写入本地。

例如，排查 KV 传输的取消路径时，模型可搜索异步装载和资源回收的历史修复。阅读后把“追取消处理、追完成通知、核对最后回收者”提炼为所有权或状态交接方法的细化。随后检查本次分支是否有同样的交接风险。

本地默认保存到 `learned_methods.json`，可用 `--methods-store /path/to/learned_methods.json` 更换位置或让多个分析共享。条目按方法及失效机制归并，包含适用环节、前提、读代码步骤、反证、小例子和来源 URL/合并 Commit/文件路径。PR 正文和补丁仅保留在本次运行内存中。保存状态 `source_reviewed` 表示已读修复依据，方法迁移效果仍需评估。

更新采用文件锁和原子替换，并检查方法版本。并发修改同一方法会让模型重新读取后再合并。重复提交相同内容保持幂等。方法库旁的 `.lock` 文件用于协调写入。报告中的 `method_updates` 记录本轮修订，`community_lookup` 记录查询次数及读过的来源链接。

GitHub 无法访问或额度耗尽时，工具返回原因，模型可继续使用已有方法和本地源码。当前分支的故障结论仍须引用本轮的源码证据。

模型服务拒绝请求（例如 HTTP 402 余额不足）时，报告以 `interruption_reason=model_service_error` 和 `model_error.http_status` 保留实际原因及 checkpoint，不把它解释成分析没有进展。

发送模型请求时，重叠源码按仓库、路径、行号合并到 `source_text`，其它位置保留读点和范围。不设置应用层源码字符上限、窗口数量上限、工具结果轮数或历史对话轮数上限；全部已读正文、相关证据和有效项目对话都会进入请求，只合并重复源码。checkpoint 保存完整项目观察和有效对话，恢复时从固定源码重新核对工具结果。旧 checkpoint 没有保存的对话无法补造，但已登记的全部源码窗口仍会重新恢复。中文 JSON 使用原文。报告 `model_usage.current_run` 保存服务实际返回的用量；没有返回用量时为空，不用字符数冒充 token 数。

官方 DeepSeek 接口的调查模式通过原生 `investigation_step` 函数提交同样的 `updates/calls/finish` 对象，避免让文本 JSON 过滤器处理工具调用；模型和默认思考设置不变。其它兼容服务及 `--json-mode off` 保留文本协议。源码引文和判定仍经过同一控制器校验。阶段分配放在末条用户消息的 `work_item`，静态系统指令和范围前缀保持稳定，便于服务复用缓存。

疑点的 `assess` 及其纠错回合必须提交该疑点的完整有效更新后才能继续查码；证据不足时仍可保持 `open` 并写清反证和剩余边界，不强制判真或判假。累计 token 停止阈值已移除，用量只记录、不用于中断调查。默认不设总时长和调用次数上限；`run_limits` 记录实际启用的限制。

阶段的评估回合也必须更新当前阶段，登记其他疑点不能代替覆盖更新。开放疑点评估需要 `countercheck` 的源码引文、核对结果及理由；`outcome=refutes` 必须与 `status=refuted` 一致。控制器不会根据方法名、源码模式或特定版本替模型判真或判假。登记时的问题、资源和配置单独保存为 `initial_*`，后续改写不会覆盖。

`requested_evidence` 优先恢复 `next_read` 中提及的已有读点，或 `next_evidence` 显式给出的已读范围；`evidence_updates` 将同文件中其他项目的新引文作为待核对候选，`counter_evidence` 保留已登记反证。这些字段用于组织阅读顺序，正文不因优先级或长度被裁掉。`get_evidence` 的窄范围也按原范围保存。支持结论的调用链引文同样进入共享证据。

引文可携带已核对一致的仓库、路径等展示字段，控制器会转换成 `read_id/start/end`，并重新读取固定源码。缺失的排除锚点仅在模型自己的 `decision` 已逐字包含一整条所引源码行为行时恢复；修复记在 `protocol_repairs`，不会补造状态、决定或来源。真正越界或身份不符的引文仍然拒绝，反馈列出该文件的可用窗口。时间或 token 截止时，未接受记录在 `pending_corrections` 明示。重复空结果和仅更换 read_id 的相同工具结果不计作新进展，相关指纹随 checkpoint 保存。

可用 `offline_review.py` 对带 `report.json`、`checkpoint.json`、`responses.jsonl` 及源码窗口档案的结果目录做固定回复回放。续跑目录可额外提供 `pre-transport-checkpoint.json`。源码档案包含 `snapshots` 与按仓库分组的 `windows`，每个窗口使用原始 `read_id/path/start/end/lines`。脚本只用本地 Git 中的基线校验器、归档源码和既有回复，不构造模型客户端，不请求模型服务。

```sh
python3 rsi-analysis/offline_review.py /path/to/results \
  --archive /path/to/source_windows.json.gz \
  --baseline-ref BASELINE_AGENT_COMMIT --output /path/to/offline_review.json
```

回放验证哪些既有记录可被正确接纳、哪些引用仍有错误，以及从最终 checkpoint 重建的关键源码是否进入上下文；它不会模拟模型看到新上下文后会如何回答，也不能代替新盲测的覆盖或准确率结论。

上下文裁剪已移除，模型服务自身的窗口上限仍由服务执行；超出后保留明确服务错误和 checkpoint，不静默截短证据。累计用量不会触发停止；模型调用次数和总时长默认也不限制。停滞检测、操作员中断和真实服务错误会单独报告，不冒充分析收敛。

## 与 rsi-mock 联合闭环（模式 A：先输出，再统一验证）

`mock_bridge.py` 提供 `rsi-analysis` 与 `rsi-mock/mock-hardening/e2e` 之间的批处理双向桥接：

1. **正向导出与能力分流（`report.json → e2e/`）**：自动将静态发现分流到 `mock-e2e`（控制面/KV/Offload/路由）、`l4-and-real-npu`（配置守卫/显存预算 + 真机复核）或 `real-npu`（硬件流死锁），生成符合 `e2e/lint.py` 门禁的 `CASE.md`、`run.sh`、`source_finding.json` 与 `manifest.tsv` 条目（`verdict=NOT_RUN`）：

```sh
python3 rsi-analysis/mock_bridge.py export \
  --report reports/analysis.json \
  --e2e-root rsi-mock/mock-hardening \
  --target dsv4_flash_ascend

python3 rsi-mock/mock-hardening/e2e/lint.py \
  --manifest rsi-mock/mock-hardening/e2e/manifest.tsv \
  --root rsi-mock/mock-hardening
```

2. **反向裁决回流（`manifest.tsv → --scenario`）**：将 `rsi-mock` 实测已定案的 `CONFIRMED` / `UNREACHABLE` / `REFUTED` 记录导出为先验约束，喂给下一轮 `rsi-analysis`，避免在已证伪或不可达路径上重复消耗 Token：

```sh
python3 rsi-analysis/mock_bridge.py feedback \
  --manifest rsi-mock/mock-hardening/e2e/manifest.tsv \
  --target 166_v7.2 --format scenario > prior_verdicts.txt
```

## 动态 Mock 闭环、基准评测与外循环自迭代

### 1. 自动复现、探针库优先与防假否证闭环（`auto_repro.py`）
支持在本地或远程 `rsi-mock` 容器（如 `--remote-mock server182:gq-vllm-backup`）中执行确定性分级验证（**L1 局部/配置守卫 → L2 完整仓库模块级 → L3 HTTP 服务级 → L4 真机硬件边界直通 `UNREACHABLE`**）：
- 支持验证 `supported` / `open` / `blocked(runtime_evidence | missing_configuration | missing_source)`；验证 `CONFIRMED` 的 `blocked` 问题会自动晋升为 `supported`。
- **探针库优先 + 闭环自动沉淀（`probe_library.py`）**：命中 `resources/probes/probe_registry.json` 的已验证探针（如 `ep_moe_selection_probe.py`、`shm_ring_buffer_stall_probe.py`）时直接复用、零 LLM 合成成本；未命中再走动态合成，闭环验证通过的合成探针自动沉淀回库。
- **合成前 AST 目标自省（`probe_introspect.py`）**：零 LLM 成本，合成前自动提取目标模块路径、精确函数签名、import-time 绑定常量（如 `X = envs.X`）以及 `mock_dist_fixtures` 桩化建议，消除靠猜导入和参数。
- **目标函数命中门禁（防假否证）**：探针子进程通过 `sys.setprofile` + `threading.setprofile` 统计目标入口符号真实调用次数；若探针返回 `NOT_TRIGGERED` 但 `target_entry_hits == 0`，**禁止判 `REFUTED`**，强制降级为 `INCONCLUSIVE (TARGET_NOT_REACHED)` 并触发修复。
- **3 轮执行-诊断-定点修复闭环（`--max-attempts 3`）**：探针报错、`TARGET_NOT_REACHED` 或 `harness_noise` 时，自动从 traceback 补全源码片段并回喂 `repair_context` 做定点修复。
- **容器健康预检（`ENV_DOWN`）与跨平台同步**：执行远端验证前先校验容器运行态（容器停止或被 SIGKILL 退出码 137 时直接报 `ENV_DOWN`）；仓库同步支持 POSIX `rsync` 与 Windows `tar-over-ssh` 自动兜底，并忽略坏软链。
- **公共分布式组桩化夹具（`mock_dist_fixtures.py`）**：提供 `patch_parallel_groups` / `make_vllm_config` / `make_ascend_config` / `patch_attrs`（兼容 vLLM / vLLM-Ascend / SGLang），纯函数型分布式选型/容量问题可在单进程内完成触发 + 反证对照复现。
- **跨版本与编译期兼容（`vllm_env_adapter.py` + `rsi-mock`）**：自动按目标仓库声明的 `vllm` 版本切换只读 `git worktree`；`rsi-mock` 内置 `torch.compile` / Dynamo 编译期守卫短路，以及 **CV9 跨 rank 集合通信一致性账本（`mock_hcom.collective_parity`）**——设置 `MOCK_COLLECTIVE_PARITY_DIR` 后按 `(group, step)` 毫秒级捕获 `ALLTOALL vs MC2` 或漏调 `all_reduce` 等分布式不对称死锁。

### 2. 离线基准挖掘与严格机制裁判（`benchmark_suite.py`）
```sh
# 从本地 git 历史挖掘严格行归因真值集（零 GitHub API 调用）
python3 rsi-analysis/benchmark_suite.py mine-git \
  --repo-path /path/to/vllm-ascend --strict-quality --positives 50 \
  --output reports/suite_clean.json

# 并发评测（离线禁用社区搜索 + 挂载上游 vllm + 远程容器验证 + 冻结离线机制裁判）
python3 rsi-analysis/benchmark_suite.py run \
  --suite reports/suite_clean.json --out-dir reports/runs \
  --provider antigravity --model gemini-4-neon-medium --workers 4 \
  --upstream /path/to/vllm --verify-mock --active-mock-probe \
  --remote-mock server182:gq-vllm-backup --llm-judge
```

### 3. 外循环自迭代与额度保护（`outer_loop.py`）
外循环仅允许演化 `CODE_EVOLUTION_ALLOWLIST` 内的通用能力文件（裁判模块 `benchmark_suite.py` 冻结防作弊），并支持 Antigravity 额度安全底线守卫：

```sh
python3 rsi-analysis/outer_loop.py \
  --suite reports/suite_clean.json --out-dir reports/outer_runs \
  --provider antigravity --model gemini-4-neon-medium --workers 4 \
  --upstream /path/to/vllm --verify-mock --active-mock-probe \
  --remote-mock server182:gq-vllm-backup \
  --llm-judge --min-weekly-quota 20 --min-5h-quota 10
```

### 4. 运行单元测试
```sh
# rsi-analysis 单元测试（182 项）
PYTHONPATH=rsi-analysis python3 -m unittest discover -s rsi-analysis/tests -p "test_*.py"

# rsi-mock CV9 跨 rank 集合通信对账测试
python3 -m unittest rsi-mock/mock-runtime/mock_packages/tests/test_collective_parity_cv9.py
```
