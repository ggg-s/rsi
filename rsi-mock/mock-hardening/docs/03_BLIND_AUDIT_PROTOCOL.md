# 03 · 未知代码审计的盲测收敛协议（v7）

> 适用：没有缺陷清单、没有修复补丁、没有已知答案的代码审计；或把审计能力交给干净上下文的
> 他人 / 子代理执行、再判断其是否达标。
> 配套：完整机制表（AUDIT_PROTOCOL）与可直接复用的启动提示词（MASTER_PROMPT）。
> **执行入口**：新 agent 的阅读顺序、CV↔M 复用表、启用方式与 NA/FAIL 纪律见
> `06_AGENT_ONBOARDING.md` —— 先读它，再按本协议执行。
> 证据来自同一份真实源码上的四轮盲测演进（协议不同，判决完全不同）。

---

## 一、为什么需要协议（四轮实证）

| 轮次 | 协议 | 结果 | 失败形态 |
|---|---|---|---|
| v1 | 只给任务 | 几乎无有效判决 | 泛泛而谈 |
| v2 | 6 机制 | 1 条伪 REFUTED、4 类漏 | 简化几何 |
| v3 | 14 机制 | 1 条假阳性、几何/环境缺口 | 分支不可达、STOCK 环境 |
| v4 | 25 机制 | 2 条假 BLOCKER（"系统根本无法启动"）、命中靠注入 | 构造不保真 + 消费者侧缺取证 |
| v5 | 32 机制 + 外部复审 | 假 BLOCKER 撤回、3 条 CONFIRMED、2 条 UNRESOLVED、9 条 regression 全绿 | 收敛 |

**根因（跨轮不变）**：审计者会不自觉地用一个"能跑通的简化世界"替代真实世界——
压缩比设成 1、块号拍平成一组、异步只测两端、把解包前的对象喂给解包后的消费者。
自查抓不到，因为自查与构造共享同一个错误假设。

**唯一被证明有效的解法**：独立复审者 + 真实入口 + 可执行差分。

---

## 二、协议骨架

### 2.1 每轮开始前的四自检

1. 遗留风险归因于：(a) 执行局限；(b) 泛化规则不够；(c) 需要迭代而没迭代。
2. 改进必须写成**结构谓词 + 可执行配方**，禁止"某函数/文件需要某检查"式点对点提示。
3. 有改进就重做；仍未覆盖已知确认问题，就再分析、再改进、再重跑。
4. 新机制有效后落入方法文档；共享仓同步。

### 2.2 发现之后必须做的三件事（测试产物阶梯）

| 级别 | 形态 | 最低要求 |
|---|---|---|
| L1 E2E | 真实请求入口 + 硬件 mock + 业务断言 | 可一键复跑 |
| L2 组件级集成 | 真实 config + 真实生产链 + 可控叶子 | 叶子替换逐项证明等价 |
| L3 单元 | 真实对象 + 边界/守恒/下标 | 带控制组 |
| L4 可执行代码分析 | 真实对象/配置上打印或断言不等式、守恒式、越界、时序 | 纯文字"看起来不对"不算问题 |

L1 不可用必须给出可核验理由。典型合法理由：硬件抽象层与目标版本不匹配，跑起来会静默失效
（假绿灯比跑不起来更危险）。此时 L2 是最高保真层级。

### 2.3 硬机制（按证据链分组）

| 组 | 机制 | 判据 |
|---|---|---|
| 角色 | 双角色 | 复审者不参与构造，只拿报告/源码/协议，且必须自己能跑 |
| 角色 | 独立复现 | 复审者每轮独立复现 ≥3 条承重结论、自写 ≥1 个实验；构建者自查不算复审 |
| 环境 | 运行环境等价 | 每个实验标 PATCHED/STOCK；STOCK 结果不得用于部署结论 |
| 真实性 | 构造保真 | 判定对象来自真实生产链（生产函数→后处理→消费点）；手造对象逐字段证明等价 |
| 真实性 | 消费者侧取证 | "消费者会断言/拒绝"必须在真实调用点取证；孤立重建消费者 + 手造输入无效 |
| 真实性 | 反事实合理性 | BLOCKER 推出"系统从未工作"但部署在跑 ⇒ 推定错误，先降 UNRESOLVED |
| 可达性 | 可达性见证 | 每个 PASS/REFUTED/NA 打触发计数；恒 0 = NA，不得写 PASS |
| 否证 | 否证门槛 | REFUTED 需结构论证或对**全部**量纲/几何/作用域参数轴做顶点差分 |
| 否证 | 变异充分性 | 内存变异；存活变异 = 该轴未覆盖，必须补测或结构论证 |
| 数量 | 跨边界量表 | 每次跨模块调用的每个数值参数/返回值建行，比较两侧因子集合 |
| 所有权 | 所有权见证 | 广播/批量写必须在**所有**目标槽预置第三方 marker 并断言不变；敏感度控制须有区分度 |
| 异步 | 状态格与登记窗口 | 未提交/已提交未登记/已登记未完成/已完成 × flush/reset/复用/取消 |
| 范围 | 请求路径逐段 | 入口→算子后端逐段审，禁止缩到"最可疑的包" |
| 覆盖 | 相位×顶点矩阵（M33） | 组件的**每个公开生命周期相位** × 逻辑粒度顶点 `kG-1/kG/kG+1` 都要落 `EXEC` 或 `NA(计数=0)`；矩阵有空格不得收尾 |
| 覆盖 | **全链路相位表（M39）** | 相位取自**固定的请求生命周期**（admit / prefix_lookup / scan_and_stage / allocate / load_submit / load_complete / compute_step / store / finish_or_preempt / evict_flush_reset）；"不在我选的组件里" **不是 NA**，必须实例化拥有该相位的对象；缺相位 = 空格 |
| 覆盖 | **相位时钟域顶点（M40）** | 每个相位按**自己的量子**取顶点（scan=调度步、finish/evict=KV 块、load=逻辑块 span、event=1）；且 `finish/preempt/evict` 必须取到"请求恰在整块处结束/发生"的重合顶点（`kQ-1/kQ/kQ+1`，Q=块） |
| 守恒 | 跨边界守恒律（M34） | 每个跨边界数量在**消费方读取的那一刻**满足声明式等式/序关系；差值必须由源码里的规则解释，"切片截断"不是解释 |
| 守恒 | **期望独立源（M41）** | 每条律的 expected 必须来自**另一个组件/另一条路径**（如 token 进度 ÷ span、独立生产者账本）；同一账本两端互比 = 自洽，**不算守恒**，`assert_independent()` 会拒收 |
| 同步 | 同步面登记窗口（M35） | **每一个** flush/sync/wait/drain/join/barrier 面都要过四态格；覆盖面由实现的事件表决定，不由意图决定 |
| 同步 | **逐跳实例化（M42）** | 跳清单同样是**固定表**（scheduler/producer/allocator/worker/executor/backend）；从入口到叶子每一跳都要实例化其 owner 对象的"提交/登记/完成"三件事，并在 SYNC_SURFACES 里出现；未实例化/未覆盖的跳 = 空格；上游跳"原子"**不能**推出下游跳无窗口 |
| 所有权 | **所有权见证表（M43）** | 每个广播/批量写都要有本主槽与第三方 marker 槽的字节级"只改本主"证明；多余的写与漏掉的写都算 FAIL |
| 几何 | **表宽×索引步长（M44）** | 每个表/缓冲按 `ceil(max_tokens / block_tokens) <= width` 检查，并在压缩比/cp 顶点上取值；生产方定宽与消费方索引步长不同尺度会在此暴露 |
| 生命期 | **句柄四态（M45）** | 句柄走 allocate→submit→free→complete-after-free；**free 后仍可读**（读到已释放/复用内存）= 违例，不是"延迟完成" |
| 接缝 | **规范化接缝见证（M46）** | 生产者交出的形态与消费者入口**实收**的形态要在入口处直接观测；"签名接受 X 所以必传 X"不算证据。两侧各跑一次（直接喂生产形态 / 走生产规范化路径），并把实收形态记为见证 |
| 累积 | **跨步无丢失（M47）** | 累积型结构（pending 映射、事件表、累计计数）必须在**≥2 个步边界**采样 `(提交总数, 完成总数)` 单调且终值相等，并附**敏感性控制**（少算一笔必须亮红） |
| 覆盖 | **状态所有者清单（M48）** | 固定一张 owner 表（scheduler / block_pool / cpu_block_pool / free_queue / kv_manager / event_table / worker），每个 owner 必须绑定真实对象且至少给出一条**内部守恒律**（命名到"哪个计数 == 哪个结构"）或计数为 0 的 NA；缺一个 owner = 门不放行。相位表说"何时跑"，本表说"跑的时候谁的账本必须对账" |
| 覆盖 | **参数数值域顶点（M40 扩展）** | 每个跨边界**整数**参数（分配请求量、flush 条数）除 token 顶点外，还必须取 `-1 / 0 / 1`（及 `max/max+1`）；token 域的 `kQ-1` 不是分配域的 `0`，负数请求是独立参数轴 |
| 证据 | **见证必须是断言（M49）** | `PhaseGate.mark()` 必须带 `witness=`（`Witness(observed, expected)` / `(observed, expected)` / 返回真值的 callable）。"调用成功/返回 0 个块"不是证据——`mark` 会在假见证上直接抛错，因为"返回空"既可能是健康也可能是计数被灌水 |
| 证据 | **分配器守恒必须判（M50）** | 只要绑定了 `block_pool` / `free_queue`，`AuditGate` 就要求 `allocator=AllocatorWitness().install()`，且 CV14 账本必须真的见过 `-1/0/1` 且判零违例；"跑过负顶点但只数了返回值"不算 |
| 证据 | **入口实名 + 调用计数（M51）** | 每格必须写 `entry=`（本格真正执行的公共入口，如 `BlockPool.evict_blocks`），且该入口必须被 `hardening.audit.entries.track()` 包过、`count>0`；相位可在 `required_entries` 里声明必须执行的入口集，少一个 = 门不放行。**相位名不是证据**：v8.1 fix 现场 18 个 `evict_flush_reset` 格全是 `reset()`，`evict_blocks(-1)` 一次没跑，门却闭合了 |
| 证据 | **见证必须按顶点参数化（M52）** | 同一相位内，若同一见证文本被盖在 ≥2 个顶点上，这些格必须显式 `vertex_invariant=True`（仅当该入口确无顶点参数，如 `reset()`）；否则见证里必须含顶点实参。"一个用例盖一排顶点章"不再算覆盖 |
| 证据 | **不可达机制必须落账（LATENT）** | 机制成立但当前调用路径不可达的项（如队列层 `popleft_n(n<0)` 被入口守卫挡住），必须写进 `LatentLedger.record(...)`（where/mechanism/why-unreachable/evidence/next_check），或 `declare_none(reason=...)`；**空账本既无记录也无理由 = 门不放行**。"不可达"不得退化成"没写过" |
| 终止 | 覆盖门（M36） | 收尾条件 = **八张表**齐全且无空格 ∧ 每个 NA 有计数证明 + 执行器尝试记录 ∧ 每条 EXEC 有**断言型见证** ∧ 机器可读 `gate.json` 已产出 ∧ `latent` 账本有记录或 `declare_none(reason)` ∧ `mine` 无未回答 BLOCKER；**发现数量不是终止输入** |
| 产物 | 阶梯与归档 | 每条 CONFIRMED 留可复用用例 + 控制组 + 一行复跑 + `regression/README.md` 索引 |

### 2.4 结构谓词（可迁移写法）

- 每个**跨模块数值参数**都要有生产侧与消费侧的因子集合对照（不是"检查某个字段"）。
- 每个**组粒度尺度**（block_size/stride/page/count）必须在所有决定它的参数轴上取顶点
  （压缩比、窗口、dcp/cp、TP、batch）。
- 每个**广播/批量写**的目标槽必须区分"自有"与"他主"，并用第三方 marker 做字节级不变断言。
- 每个**异步句柄**必须覆盖登记前后的窗口，且 flush 的覆盖面由实现（事件表）而非意图决定。
- 每个**集合/映射参数**至少做加减因子、±1、分段、打乱四类变异，存活变异即缺口。
- **相位来自公开面，不来自猜测**：用 `public_lifecycle(obj)` 枚举公开方法，把每个方法映射到一个
  相位；映射不上的方法就是覆盖缺口。构造（raw vs 后处理入参）、广播写、装载完成、flush 都算相位。
- **调用次序必须按源码提取再回放**：引擎对同一组件的调用顺序（例如"扫描在何时、打戳在何时"）
  要先从源码写成次序表，再用 `CallOrderWitness` 把"A 在 B 之前"变成可执行断言；自创顺序的实验无效。
- **守恒律在读取瞬间求值**：同一个计数器在"生产者写入后"与"消费者读取时"可能不同；
  要在消费点取值，并用 `ConservationProbe` 记账，差值必须落到源码规则（clamp/取整/窗口）。
- **每个 barrier 面都要枚举**：用 `barrier_surfaces([...])` 扫公开面，再对每个面跑
  `FlushWindowProbe`（未提交 / 已提交未登记 / 已登记未完成 / 已完成），不得只测一个自选 flush。
- **无控制面必须记 NA**：某面若 flush 在实现上**不可能**同步任何已登记项（典型：硬件叶子把
  stream wait 变成 no-op），四态探针就无法区分"窗口"与"死 flush" ⇒ 必须给
  `FlushWindowResult.na_reason` 并判 `NA`；**不得**写成 CONFIRMED 或 PASS（v7.2.1）。
- **窗口缺口属于发现**：非 NA 的 `window_gap` 会自动进入 `AuditGate.findings()`；
  "表里能看见"不算记录，也不该等到人读表才发现（v7.2.2）。

- **叶子替换只限硬件副作用**：可以替换 DMA 拷贝、设备事件、驱动调用；**不得**替换被测组件自身的
  排队、登记表、事件记录、锁、游标、计数器。把"提交→登记"这层一起打桩，等于把被测对象删掉。
- **相位映射不上的公开方法就是缺口**：`public_lifecycle` 返回的方法若无法归入任何相位，
  必须先解释它是纯访问器，否则必须建用例。
- **相位清单不随对象收缩**：`lifecycle_phases()` 是固定表；审计对象只能决定"由谁执行这个相位"，
  不能决定"要不要审这个相位"。store 扫描、finish、evict 不在你选的类上，就去实例化拥有它的类。
- **每个相位用自己的量子取顶点**：扫描按调度步、finish/evict 按 KV 块、load 按逻辑块 span。
  用同一个 token 数贯穿所有相位，等于没有测 finish/evict 的边界。
- **守恒律两边必须来自不同生产者**：写不出 `expected_source` 的律作废；左右同源 = 自洽，不是守恒。
- **barrier 面按跳枚举**：`HopLedger` 声明的每一跳都要绑定 owner 对象并给出其 submit/register/complete；
  "上游原子"不能替下游作证。
- **广播写要有第三方 marker**：`OwnershipWitness` 只看字节是否变化，不看写者意图。
- **表宽与索引步长分开核**：`GeometryProbe` 用 `ceil(max_tokens/block_tokens) <= width`，
  在压缩比/cp 顶点上算；句柄用 `HandleLifetimeProbe` 走 free 后再读。
- **构造入参要观测接缝，不要相信签名**：在消费者入口装一个只读包装，用 `SeamProbe.record()`
  把**实收形态**记为见证；同一接缝再各跑一次"直接喂生产形态"与"走生产规范化路径"。
  直接形态失败而实收形态成功 = 接缝在规范化（须写清是哪一步），**不是**缺陷；
  生产路径失败才是缺陷。
- **累积结构要跨步对账**：映射/事件表/计数器用 `AggregationProbe` 在≥2 个步边界取
  `(提交, 完成)`，并要求终值相等；同时给一条"少一笔"的控制序列证明该律会亮红。
- **状态所有者先列清单再对账**：用 `StateOwnerLedger` 绑定固定 owner 表；每个 owner
  至少一条"内部计数 vs 内部结构"的律（`free_count == len(free_list)`），写不出就记
  计数为 0 的 NA。缺失的**行**比空的**格**更隐蔽 —— M36 的表内空格检查看不见它。
- **跨边界整数要取定义域顶点**：分配请求量 / flush 条数按 `0 / -1 / 1 / max` 取值；
  这一轴的 `0` 不等于 token 轴的 `kQ-1`，`n<0` 是独立分支（典型：负数让空闲计数变大）。
- **下游落点必须追踪**：一条律违反后，问"这个错值会流进哪个组件的哪个参数"，并为该
  参数建行；只报上游症状（如 `IndexError`）而不追下游契约，等于只审计了一半。

### 2.5 完成声明前必须提交的覆盖矩阵

在写"审计完成"之前，必须附上**八张表**；缺一张即视为未收敛：

1. `LIFECYCLE_GATE.md`：`PhaseGate.render()` 的输出（固定相位 × 各自时钟域顶点），任何相位未执行都要消掉。
2. `CONSERVATION.md`：`ConservationProbe.render()` 的输出（跨边界数量 × 观测/期望/**来源**），
   每行 sources 列都必须左右不同；`SELF-CONSISTENT` 行视为未完成的律。
3. `SYNC_SURFACES.md`：`HopLedger.render()` + 每个 barrier 面的 `FlushWindowProbe` 四态观测 + 控制组结论。
4. `OWNERSHIP.md`：`OwnershipWitness.render()`（每个广播/批量写一张，本主槽 changed=yes，非本主槽 changed=no）。
5. `GEOMETRY.md`：`GeometryProbe.render()`（表宽 × block_tokens × max_tokens）+
   `HandleLifetimeProbe.render()`（句柄四态）。
6. `SEAMS.md`：`SeamProbe.render()`（每条生产者→消费者接缝的生产形态/实收形态/两条路径结果）。
7. `AGGREGATION.md`：`AggregationProbe.render()`（每个累积结构 ≥2 个步边界的提交/完成 + 控制序列）。
8. `STATE_OWNERS.md`：`StateOwnerLedger.render()`（固定 owner 表 × 绑定对象 × 内部律/计数 NA），
   且每条内部律都要在 `CONSERVATION.md` 里有对应行。**缺一个 owner 行 = 未收敛**；
   这是 M36 唯一能拒绝"表外缺失"的轴。

**门的两件事必须分开**：`AuditGate.assert_complete()` 只判**完整性**（每个轴都被观测、每个 NA 有理由）；
观测到的违规由 `AuditGate.findings()` 列出，`assert_no_findings()` 才因违规而抛错。
**真实缺陷不得阻止闭合**——否则"审计发现了问题"反而无法收尾，且会诱导用退出码绕过门。

八张表由执行器直接生成（见 `hardening.audit.gate` / `.matrix`），不接受手写替代；
`AuditGate.assert_complete()` 会逐表拒绝空格，并要求 `STATE_OWNERS` 表存在且无缺行。

**v8.4/v8.5 收尾必交 `gate.json`**：`AuditGate.finalize(path)` = `assert_complete()` + 写出机读产物
（`protocol` / `run_id` / 每格 `entry`+`witness`+`vertex_invariant` / owner 律 / 分配器账本 /
latent 账本 / 场景账本 / 阈值账本 / 声明账本。**v8.5 起还含 `assert_complete()` 校验的全部
八张表**——`conservation` / `hops` / `sync_surfaces` / `ownership` / `geometry` / `lifetime` /
`seams` / `aggregation`——**以及第二风险注册表 `risks`**）。markdown 表只是展示，
**验收只读 `gate.json`**：没有它、或 `coverage.unexplained != 0`、或 `allocator` 缺失/有违例、
或 `latent` 既无记录也无 `none_reason`、或有 `phase_entry_gap`/`stamped_witness` 未被回答，
一律视为未收敛。这样"手写八张表"和"跑了门但见证只是调用成功"两种绕过都失效。

**v8.3 把所有措施改为强制**，没有"建议/可选"等级：

1. 每个出现 EXEC 格子的相位必须在 `required_entries` 声明它要执行的公共入口（M51）；
   未声明的相位不允许闭合——"只声明我恰好跑过的那个"正是 v8.1 fix 现场的洞。
2. `AuditGate(allocator=...)` 是必填参数（M50）：绑定 `block_pool`/`free_queue` 时必须安装
   CV14 见证；确实无分配器时必须 `AllocatorWitness().not_applicable(reason=...)`。
   省略参数、或绑了池子却声明 NA，都被门拒绝。
3. `mine` 的任何信号（BLOCKER 与 WEAK）都使退出码为 1，本轮不得进入下一轮（M53）。
4. 发布前必须过 `scripts/check_audit_runs.py`；CI（`.github/workflows/audit-gate.yml`）强制同一脚本。

**v8.4 把强制延伸到「跨轮」**：v8.3 把关的是**本轮跑过的用例是否诚实**，它对
「本轮没跑的用例」和「上一轮的结论」无话可说——v8.1 fix 现场就是这样在一次内部
无菌的审计里漏掉 5 条共有残留的。

5. **场景账本（M54，必填 `scenarios=`）**：注册表（默认 `e2e/manifest.tsv` 的 target 列）
   里的每个场景，要么 `record(sid, evidence=..., cases=[≥1])`，要么 `na(sid, reason=...)`；
   未答场景不得闭合。**一个场景只挂 1 个用例**会被 `mine` 记 `scenario_single_case`（WEAK）。
6. **阈值顶点（M55，必填 `thresholds=`）**：注册表（默认 `hardening/audit/thresholds.tsv`）
   里每个策略上限的**每一侧**都必须 `record(side=..., observed=..., evidence=...)` 或 `na(...)`。
   `keep_alive` 上限 64 只在「64 个句柄」与「65 个」两侧同时出现时才能被看见。
7. **声明账本（M56，必填 `claims=`）**：本轮携带的每条 `FIXED`/`REFUTED` 必须同时有
   `evidence`（代码锚点）+ `control`（把代码改回去必须变红）+ `rerun`（在哪个现场复跑过）；
   `OPEN` 必须有 `evidence` 说明为什么还开着。没有声明时 `declare_none(reason=...)`。

**v8.5 把强制延伸到「注册表本身」与「产物可复矿」**：v8.4 让"注册场景"变成强制，
但注册表是**本轮自己带进来的清单**——两个现场只要清单瘦，整数个 F1/F2/F4 就整体不被问。
v8.5 补两道结构性的闸：

8. **第二风险注册表（M57，必填 `risks=`）**：读**框架随包提供的** `hardening/audit/risk_registry.tsv`
   （`risk_id` + 一句锚点描述，**去敏**：只问"该处语义是否按应有尺度/边界处理"，不给答案），
   每条必须 `record(verdict=EXEC|CONFIRMED|REFUTED, evidence=...)` 或 `na(reason=...)`；
   未答/沉默一律 BLOCKER（`risk_unanswered` / `risk_axis_silent`），全 NA 记 WEAK（`risk_all_na`）。
   注册表由框架给、不由本轮编，于是"把清单改瘦"这条捷径失效。
9. **产物可复矿（M58）**：`AuditGate.to_json()` 必须写出 `assert_complete()` 校验的**全部**表
   （八张表 + 三/四本账 + `risks`）。v8.4 的产物包含 65 个相位格，却把 hops/geometry/
   ownership/seams/aggregation/conservation 留在内存里——它们通过了门，却无法从 `gate.json` 复矿。
   `mine` 对缺失表报 `table_unserialized`（BLOCKER）。
10. **公开 API 完整**：`hardening.audit` 直接 re-export `Witness` / `AllocatorWitness` /
    `RiskLedger` / `RiskSpec` / `RISK_*`，现场不再需要回到 `.gate` 子模块导入。

**v8.5.1（W1，双现场重跑发现）注册表问句本身就是考卷的一部分**：v8.5 首发时 R-F2 的问句
把焦点写在"When `cp_world_size>1`, is the scale (`block_size * cp`)..."，现场子代理据此只做了
cp=1/2/4、`compress_ratio` 恒为 1 的实验，判 REFUTED。主代理改用 `compress_ratio=4` 一测即红
（真正的缺陷是**漏乘 `compress_ratio`**，不是 cp）——问句的措辞把执行者导向了最省事、恰好绕开
缺陷的参数组合。修正：注册表问句必须点名**该测哪个乘子**（此处明确 `compress_ratio>1`），并写清
"漏乘会让 per-group 块数与 block table 不一致"的判据。教训：第二注册表若只给锚点不给"该测哪个
维度"，执行者会用能一键否掉的参数把问题否掉。

---

## 三、收敛判据

0. **覆盖门优先**：§2.5 八张表齐全且无空格（含 `STATE_OWNERS.md` 的 owner 行完整）；这是收尾的前置条件，不是补充材料。
1. ≥3 轮构建 + 每轮独立复审。
2. **发现数量不再是终止输入**：一轮内无新发现自己也不得停，除非覆盖门已满。
3. 已知问题类必须全部有终判：CONFIRMED / REFUTED / UNRESOLVED / NA；不允许 HYPOTHESIS 收尾。
4. 每条 REFUTED 过否证门槛；每条 CONFIRMED 有可达性见证与 regression 用例。
5. 每条改判（尤其 BLOCKER→REFUTED）必须留下守卫用例：改回去就 FAIL。
6. 复审者必须独立复现 ≥3 条承重结论，并**自己补一格**构建者留空的矩阵单元
   （证明覆盖门可被第三方执行，而不是构建者自证）。
7. **自迭代（M53，强制）**：本轮产物必须过 `python -m hardening.audit.mine out/gate.json`；
   **任何信号（BLOCKER 或 WEAK）未回答都不得进下一轮**；发现「协议没要求」类缺口时按
   `07_GATE_WEAKNESS_MINING.md` 的三门槛立新 M/CV，并把上一轮产物作为回归样例。
8. **发布门（强制）**：`python scripts/check_audit_runs.py` 必须为 0；每个 `audit-runs/*/` 要么有
   mine-clean 的 v8.5 `gate.json`，要么有逐项填满的 `NO_GATE_REASON.md`。沉默视为不合格。
9. **跨轮回答（v8.4 强制）**：本轮必须对注册表里的**全部**历史场景给出「执行 / NA-有理由」，
   对每个策略上限的**两侧**给出观测值，并对上一轮每条「已修/已排除」给出复跑证据与控制组。
   这三项不是新的第八张表，而是对既有产物的跨轮追问：`mine` 会分别报
   `scenario_uncovered` / `threshold_side_missing` / `claim_unverified`（均 BLOCKER）。

---

## 四、复用方式

0. 先查 `06_AGENT_ONBOARDING.md` §四：已有 CV 能覆盖的格子直接启用（含安装器与真机可用性），
   不要重写；表中没有的格子才按 `01_GENERALIZATION.md` 新增。
1. 把 MASTER_PROMPT 全文作为构建者子代理的启动提示词。
2. 另起干净上下文作为复审者，只给 results/ + 源码 + 协议，并要求它能跑实验。
3. 构建者与复审者交替，直到满足第三节判据。
4. 交付物：报告、数量表、变异表、范围图、`regression/` + `README.md` 索引。

> 一句话：审计的敌人不是难度，是"自洽的简化世界"。用独立复审和真实入口把它打破，
> 用回归守卫把结论钉死。
