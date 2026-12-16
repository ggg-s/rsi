# 可靠性 RSI 四阶段闭环

可靠性 RSI（递归自我改进）系统以 **输入 → 分析 → 验证 → 沉淀** 为主迭代流程。它覆盖 PR、Branch 和 Repository 的代码分析，也支持运行时故障探索、硬件仿真、真实设备验证和 RSI 自我改进。

四个阶段构成能力进化的大循环。分析与验证之间还有一个快速的故障探索小循环，用于根据实验结果调整故障假设和验证场景。

## 三个独立模块

| 模块 | 负责的工作 | 独立入口 |
| --- | --- | --- |
| [rsi-analysis](rsi-analysis/README.md) | 读取源码与日志、多 Agent 协作、静态反证、提出假设 | `python3 rsi-analysis/main.py --help` |
| [rsi-mock](rsi-mock/README.md) | 执行探针、应用临时补丁、采集运行证据 | `python3 rsi-mock/pr_mock_e2e.py --help` |
| [rsi-orchestrator](rsi-orchestrator/README.md) | 内外循环双入口编排（默认开启 `rsi-mock`）、裁决、双层知识治理与评测 | `python3 rsi-orchestrator/inner_loop.py --help`<br>`python3 rsi-orchestrator/outer_loop.py --help` |

四个阶段描述工作流程。部署时可以单独使用分析器或 Mock，只有编排器依赖另外两个模块。编排器读取分析报告，生成验证计划，接收执行记录并输出裁决。知识候选经过评测后再用于后续分析。

## 一、总体流程

```mermaid
flowchart TB
    control["控制平面<br/>流程编排 · 资源调度 · 证据与审计 · 安全与治理"]

    subgraph lifecycle["四阶段主闭环"]
        input["输入<br/>确定对象与环境"]
        analysis["分析<br/>提出故障假设并规划场景"]
        verification["验证<br/>执行实验并获取证据"]
        evolution["沉淀<br/>形成可执行资产与经评测的改进策略"]

        input --> analysis
        analysis --> verification
        verification --> evolution
        evolution -->|反馈到下一轮| input
        verification -.->|证据不足或出现新线索，重新规划场景| analysis
    end

    control -.- input
    control -.- analysis
    control -.- verification
    control -.- evolution
```

实线箭头表示四阶段主闭环，验证返回分析的虚线箭头表示故障探索小循环，无箭头的虚线表示控制平面覆盖的阶段。

1. **输入（Input）**。接收 PR、分支、引擎发布版本、离线源码、线上故障或历史案例。固定目标快照，记录已知的运行环境。
2. **分析（Analysis）**。当前 MVP 从源码追踪请求生命周期，定位可能首次出错的位置，给出故障假设、修复建议，以及后续验证要观察的现象。只提供目标版本即可开始，有配套上游、对比版本或客户配置时可进一步缩小范围。
3. **验证（Verification）**。通过静态检查、Mock、故障注入和真机验证获取证据，并在修复后验证效果。证据不足或出现新线索时，返回分析阶段重新设计场景。
4. **沉淀（Knowledge & Evolution）**。积累缺陷知识、复现场景和检查规则，更新分析策略并开展 RSI 评测。将知识、可执行资产和通过独立评测的策略用于下一轮分析与验证。

## 二、阶段职责与产出

| 阶段 | 核心问题 | 主要产出 |
| --- | --- | --- |
| 输入 | 分析什么？处于什么环境？ | Git 快照、目标硬件、运行配置、分析范围 |
| 分析 | 什么条件下会破坏哪条约束？应在哪里修？ | 源码位置、触发条件、因果链与反证、修复建议、待验证现象 |
| 验证 | 问题真实存在吗？如何修复？ | 执行 Trace、判定结果、复现证据、修复建议 |
| 沉淀 | 如何让下次发现得更早、更准确？ | 可复用测试、知识规则、策略更新、评测结果 |

**分析负责提出假设，验证负责获取证据，沉淀负责形成下一轮可用的能力。** 缺陷结论凭验证证据和判定结果进入知识库。

## 三、两个迭代循环

### 小循环 · 故障探索

**分析 → 验证 → 反馈 → 再分析**

例如，第一次实验未复现 KV Cache 竞态。系统根据执行 Trace 调整取消时机、并发数量和缓存压力，再执行实验。这个循环将风险假设转化为可信的实验结论。

### 大循环 · RSI 能力进化

**输入 → 分析 → 验证 → 沉淀 → 下一轮输入**

例如，验证确认某类 KV Block 生命周期缺陷后，将触发条件、检查规则和测试脚本沉淀下来。遇到相似的代码变更时，系统可以自动开展有针对性的分析和验证。这个循环持续提升系统发现、验证和定位缺陷的能力。

当前实现由编排器控制发布。内循环暂存方法、提示词和策略代码候选。框架进化可以跨文件重组 Agent 调度、问题交接与仿真逻辑，并在分析器或 Mock 内新增模块。外循环根据流程接口、模块依赖及开发集反馈定位改动范围。分析器执行策略、Mock 仿真与 Critic 复核策略允许自动修改，发布前需通过对应函数的独立行为测试。外循环按案例与缺陷逐项检查旧能力，并使用独立封存集检验泛化。缺少封存集、跳过测试或启用动态实验时不会自动发布。模型不能修改打分器、测试或 Mock 裁决逻辑。独立评测通过后，发布模块仅接受绑定已测内容的一次性凭据。具体条件见[自迭代与发布条件](rsi-orchestrator/README.md#3-自迭代与发布条件)。

## 四、可插拔引擎

顶层按四阶段组织。每个引擎按需组合 Agent、工具和确定性工作流。

| 引擎 | 组件 |
| --- | --- |
| **Input Engine** | Git Repository Adapter<br>PR / Branch / Commit Resolver<br>Environment Profile Manager |
| **Analysis Engine** | Code Intelligence<br>Reliability Analysis Agent<br>Scenario Generator & Planner |
| **Verification Engine** | Runtime Simulation Lab<br>Real Hardware Lab<br>Oracle & Diagnosis Engine |
| **Knowledge & Evolution Engine** | Evidence & Scenario Registry<br>Reliability Knowledge Base<br>Meta-Optimizer & Independent Evaluator |

引擎可以扩展新的硬件、编程语言、静态分析工具和故障注入机制，也可以替换底层 LLM。四阶段对外提供稳定的流程结构。

## 五、控制平面

部署时，由独立的控制平面为四个阶段提供调度、资源管理、审计与治理能力。

- **Workflow Orchestrator** 管理任务调度、阶段状态、重试和中断恢复。
- **Resource Scheduler** 管理 CPU、Mock、GPU/NPU 和真机额度。
- **Evidence & Audit** 确保代码快照、测试结果和结论可追溯。
- **Safety & Governance** 管理代码执行权限、知识准入、判据修改和发布审批。

验证阶段由独立的程序判定器执行已确认的 Oracle（判据）。Agent 可以分析失败原因。Oracle 的修改须走独立审批，当前测试结果以执行时已确认的 Oracle 为准。

## 六、对外表达与沉淀成果

**可靠性 RSI 四阶段闭环**可以作为技术架构图、产品导航、Agent 任务组织、系统 API 和对外项目汇报的统一结构。

| 输入 | 分析 | 验证 | 沉淀 |
| --- | --- | --- | --- |
| 确定对象 | 发现风险 | 获取证据 | 进化能力 |

下一轮更早发现、更准验证、更快定位。

沉淀阶段必须交付两类成果。

1. **新的可执行可靠性资产**，例如复现实验、回归测试脚本和可执行检查规则。
2. **经过独立评测的 Agent 改进策略**，例如已验证成效的分析策略、场景生成方式或工具使用机制。
