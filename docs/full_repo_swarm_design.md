# RSI 整仓多 Agent 协同分析设计文档（`N + 1` 黑板架构）

> **状态**：已实现阶段主责、定向补查与覆盖核对，真实模型的缺陷召回率待评测  
> **适用范围**：完整代码仓库盲测（无 PR diff、无 `--scenario`、无故障日志）与多子系统深度巡检

---

## 1. 背景与设计原则

### 1.1 要解决的问题
1. **单 Agent 整仓盲测覆盖率低**：面对 2,000+ 文件的推理引擎仓库（`vLLM` / `vLLM-Ascend` / `SGLang`），单个上下文可能只读到少量候选文件。评测时分别统计任务分配、实际读过的文件和有证据的阶段。
2. **避免“专用 Agent 膨胀陷阱”**：不能每发现一种新故障（如死锁、量化、RDMA、图捕获）就新增一种领域专家 Agent，否则会导致成本线性上升、职责重叠与 $O(N^2)$ 协同开销。
3. **消除分片 6 阶段空转**：此前原型中每个分片 Worker 都被迫轮转全部 6 个固定生命周期阶段（`ingress..response_cleanup`），导致无关阶段消耗轮次、在限时前以 `interrupted` 结束。
4. **跨子系统盲区**：最严重的稳定性缺陷（如「调度分配 → 异步 KV 传输 → 取消漏释放」或「Python 缺校验 → C++ Tiling SIGFPE」）常发生在子系统交接缝处，需要结构化的跨分片补查能力。

### 1.2 四条核心架构原则
- **固定角色，动态知识**：当前采用 **2 类**（`Investigator` + `Critic`）；所有故障机理沉淀进 `methods.json` / `learned_methods.json` / `probes/`，方法和探针分别经外循环和动态验证流程更新。
- **三概念彻底解耦**：`Agent Role`（能力角色） × `Worker`（并发槽位） × `Task Card`（动态任务 + 调查视角）。
- **共享黑板替代自由群聊**：Worker 之间不自由对话，仅通过结构化 `Blackboard` 交换精炼结论与 `Handoff` 补查请求。
- **结构化调度控制，不设 token 硬上限**：以 `max_shards`、`max_workers`、`max_followup_rounds`、`max_handoffs_per_round` 和自然收敛控制节奏，绝不用 `max_total_tokens` 粗暴截断推理。

---

## 2. 总体架构与数据流

```mermaid
flowchart TD
    A["完整代码仓库（无 diff / 无 scenario）"] --> B["Stage 1: Repo Scout（确定性，0 LLM）"]
    B --> C["Coordinator & 动态任务池（Task Queue）"]

    C --> W1["Worker 1（通用 Investigator）"]
    C --> W2["Worker 2（通用 Investigator）"]
    C --> WN["Worker N（通用 Investigator）"]

    K[("动态方法库 methods.json")] --> W1
    K --> W2
    K --> WN

    W1 <--> BB[("Shared Blackboard（共享黑板）")]
    W2 <--> BB
    WN <--> BB

    BB --> HF["Handoff 补查生成器（<= max_followup_rounds 轮）"]
    HF --> C

    BB --> M["Stage 3a: Merger（确定性去重合并）"]
    M --> CR["Stage 3b: 独立红队 Critic Agent"]
    CR --> OUT["最终全仓报告（可无缝对接 auto_repro / rsi-mock）"]
```

### 角色职责边界

| 组件 | 类型 | 数量 | 核心职责 |
|---|---|---:|---|
| **Repo Scout** | 确定性 Python | 1 | 扫描生产代码、按子系统聚类与风险打分、按阶段入口分配初始任务卡和优先方法 |
| **Coordinator** | 确定性 Python | 1 | 管理任务池、Worker 并发槽位、独立 `Repository` 句柄分配与 Handoff 补查轮次 |
| **Investigator** | 推理 Agent（通用） | N（由 `max_workers` 控制） | 领取 `TaskCard`，复用现有 `analyze()` 内核与强源码证据协议完成调查，向黑板提交精炼结论与补查请求 |
| **Merger** | 确定性 Python | 1 | 合并所有任务结果、按问题、资源和配置归并相同状态的报告、汇总覆盖率与溯源信息 |
| **Critic** | 推理 Agent（独立红队） | 1 | 每批最多 20 项，复核全部 `supported` 问题，可在固定源码快照中补读，结果写入 `critic_review` |

---

## 3. 核心数据结构设计

### 3.1 动态任务卡（`TaskCard`）

以下为一张初始任务卡的节选。每个阶段只分配给一张初始卡。一张卡可以负责多个阶段，Worker 完成当前卡后可领取下一张。

```json
{
  "shard_id": "blind_shard_2",
  "kind": "initial",
  "subsystem": "vllm/core",
  "required_phases": ["scheduling", "async_step_handoff"],
  "focus_files": ["vllm/v1/core/sched/scheduler.py"],
  "priority_methods": ["state_transitions", "ownership", "event_ordering"],
  "outgoing_edges": {"scheduling": ["prefill", "decode", "response_cleanup"]}
}
```

### 3.2 六种动态调查视角（`Perspective`）

下表是后续可选的提示词视角。现阶段任务卡按主责阶段加载优先方法，避免把每个视角展开为一次全仓调查。

| 视角 ID | 核心调查问题 | 典型适用特征 |
|---|---|---|
| `forward_trace` | 数据/状态从哪里产生，最终流向何处？ | 调度、路由、KV 传输、数据组装 |
| `backward_sink` | 从危险操作（越界、除零、释放、集合通信）反推可达调用路径？ | C++/Triton 内核、底层算子、显存释放 |
| `invariant_check` | 哪些容量/长度/引用计数守恒不变量必须始终成立？ | KV Cache、BlockTable、账本与游标 |
| `exception_cleanup` | 超时、取消、抢占、异常、部分失败后资源与等待状态如何收尾？ | 异步任务、PD 队列、取消/回退路径 |
| `mode_differential` | 不同执行模式（eager/graph、active/dummy、TP/DP、量化）行为是否一致？ | 分布式同步、图捕获、快路径分流 |
| `open_exploration` | 跳出既有方法列表，是否存在明显反常但未归类的缺陷？ | 兜底/高危复用探索 |

### 3.3 共享黑板（`Blackboard`）

每轮并行调查完成后，Coordinator 按任务卡顺序汇总发现。合并报告构成下一轮的共享黑板，记录以下内容。

| 字段 | 作用 |
|---|---|
| `full_repo_swarm.phase_owners` | 从阶段到唯一主责卡的映射 |
| `full_repo_swarm.shards` | 每张卡的入口文件、负责阶段、交接方向、执行状态和中断原因 |
| `coverage`、`full_repo_swarm.coverage_gaps` | 主责卡提交的证据、未完成或缺少证据的阶段 |
| `issues[].contributors` | 原任务和局部疑点 ID，保留多方来源 |
| `full_repo_swarm.handoffs`、`issues[].handoff_history` | 补查去向、原始证据及回写历史 |

同一轮的 Agent 各自维护引用编号。固定快照的源码缓存按仓库隔离，最多缓存 64 个文件。补查通过仓库、提交、路径和行区间重新绑定引用，两个 Worker 的 `target:R1` 可以指向不同文件。

## 4. 关键机制设计

### 4.1 主责分配和全生命周期覆盖

Scout 从生产源码中寻找每个阶段的运行时入口，优先匹配具体实现，再按子系统风险排序。多个阶段命中同一子系统时由同一张卡负责。分片较少时合并职责，缺少明显入口的阶段仍分配给已有任务，由调查者核实。明确匹配到实现文件名的入口记录在 `phase_entries` 中。主责方必须打开对应文件才能将该阶段标为已检查或不适用，结论另需源码证据。

| 主责阶段 | 调查范围和交接点 |
|---|---|
| 接入 `ingress` | 请求解析、准入、拒绝和提前取消 |
| 调度 `scheduling` | 排队、抢占、恢复、交给 Prefill 或 Decode |
| `prefill` | 首次 KV 写入、有效长度、交给传输或直接进入 Decode |
| `kv_transfer` | 传输完成、部分失败、迟到回调、解码前可用性 |
| `decode` | 首步和后续步、重新调度、终止与输出 |
| 响应与清理 `response_cleanup` | 流式输出、取消、异常回收、资源再次交给调度器 |

生产路径和入口静态事实触发的跨副本同步、执行模式等价、异步跨步交接也各有单一主责。生产方调查出边，消费方检查本地处理。跨模块核对同一源码是允许的。控制器拒绝越权提交阶段覆盖，补查任务只处理指定疑点。

`review_status=complete` 要求全部任务收敛、每个必需阶段提交有源码证据的 `checked` 或 `not_applicable`，且没有 `open` 或 `blocked` 疑点。未分配给本卡的阶段不进入其轮转。全局缺失的阶段显示为 `unexamined`。阶段覆盖只反映有证据的调查范围，仓库文件覆盖另行统计。

### 4.2 跨阶段补查与结果回写

1. 主责卡发现另一阶段才能解答的问题时，登记带证据的 `open` 疑点，写入 `handoff_phase` 和具体的 `next_read`。原卡停止轮转该疑点，继续处理本地任务。
2. Coordinator 将同一接收方的疑点合成一张补查卡，每轮最多 3 张。同一全局疑点只向同一主责方派发一次。需要外部运行时证据的 `blocked` 疑点保留在报告中。
3. 接收方获得原疑点、证据和目标阶段已核实的覆盖记录，只查缺失的边。控制器核对疑点 ID、原始阶段、问题、资源和配置后回写，保留原始证据。
4. 轮次用尽、补查失败、证据不足时保留未解决问题并标记 `partial`。当前依赖显式交接，自动关联多个局部正常行为仍需单独评测。

### 4.3 调度参数（无 token 上限）

| CLI 参数 | 默认值 | 含义 |
|---|---|---|
| `--full-repo-swarm` | `False` | 开启整仓 `N + 1` 黑板多 Agent 盲测模式 |
| `--swarm-shards` | `5` | 初始任务卡上限，受六个主阶段及可用子系统数量限制 |
| `--swarm-workers` | `2` | 并发 Worker 槽位数（控制并发速度与 API 负载） |
| `--swarm-followup-rounds` | `1` | 跨子系统 Handoff 补查最多执行轮数（`0` 表示关闭补查） |
| `--no-swarm-critic` | `False` | 可选关闭 Stage 3 红队 Critic（用于消融对比） |
| `--max-seconds` | `0` | Swarm 逐任务在模型调用之间检查时限，传 0 时使用 600 秒默认值 |

---

## 5. 实现与验收

- [repo_swarm.py](../rsi-analysis/rsi_analysis/core/repo_swarm.py) 负责主责分配、并行调度、定向补查、证据绑定和汇总。
- [main.py](../rsi-analysis/rsi_analysis/cli/main.py) 与 [convergence.py](../rsi-analysis/rsi_analysis/core/convergence.py) 将任务范围落实到模型上下文、阶段轮转和完成条件。
- [test_repo_swarm.py](../rsi-analysis/tests/test_repo_swarm.py) 检查不同分片数下的主责唯一性、入口去重、横向覆盖、失败隔离和跨任务证据回写。

在同一快照和相同模型预算下，对比单 Agent、仅分片、分片加补查三个版本。分别记录每个阶段的证据缺口、跨模块缺陷召回率、重复文件及区间读取比例、有效补查比例、确认缺陷数和每个确认缺陷的成本。单元测试和静态派单检查不能替代真实缺陷的验证。

每批 Critic 可请求两轮 `read_file`，每轮最多四个源码窗口，仅接受目标或上游快照内的生产文件。读取路径、行范围和版本记录在 `critic_summary.source_reads`。漏审、无效回复或读取失败会将该批降为待验证，并把整份报告标记为部分完成。

`full_repo_swarm.phase_coverage_ratio` 统计具备证据且已检查或已证明不适用的阶段占比。`source_coverage` 分仓统计生产文件总数、审查员实际读过的生产文件数和比例，Critic 补读单列。阶段覆盖完整并不能证明所有文件或缺陷都已覆盖。

## 6. 后续演进
1. **知识库分层按需检索与治理**：当 `methods.json + learned_methods.json` 从当前 11 条增长到 **30+ 条**时，引入 L1 索引 → L2 按需检索 + 外循环重复合并与低效方法淘汰机制；
2. **直连动态验证闭环**：将 Critic 判定为 `KEEP` 或 `DOWNGRADE_NEEDS_VERIFY` 的高危缺陷自动送入 `auto_repro` + `rsi-mock` 产出可执行复现证据。
