# C48-SMG 盲测审计报告（v7.2 重跑）

> 审计对象：`sangfor-vllm-ascend-glm5.2:v0.23.1`（199 宿主生产镜像，id `6993d693d040`）内
> **工作区真实代码**（含未提交热修；无 `.git`，以镜像 id 为锚）
> 审计工件：GitHub `rsi-mock` repoB `3c46ee7`（v7.2.2）/ repoA `528924d`
> 方式：干净上下文代理按 v7.2 协议（M1–M47）执行 + **主代理逐条独立复现**（读源码 + 镜像内真跑）
> 日期：2026-11-19（前版 v6 报告 2026-11-18）

## 1. 对象与环境

| 项 | 值 |
|---|---|
| 镜像 | `sangfor-vllm-ascend-glm5.2:v0.23.1`（`6993d693d040`，18.6GB，2026-10-22） |
| vllm / vllm-ascend | `0.23.0+empty` / `0.23.0`（挂载源无 `.git`，SHA 不可得） |
| 依赖 | CANN 9.1.0 / torch 2.10.0+cpu / torch_npu 2.10.0.post4 / mooncake 0.3.11.post1 |
| 模型 / 形态 | GLM-5.2-w4a8c8（`glm_moe_dsa`，78 层 + MTP）；4P4D：P=DP4/TP2/PP4(22,20,20,16)，D=DP16/TP2 |
| KV 通路 | `MultiConnector{ MooncakeConnectorV1 + AscendStoreConnector }`，`kv_load_failure_policy=recompute` |
| 运行 | 镜像内 CPU-only（`--network none`，源码只读挂载）；仅替换硬件叶子（mooncake store），组件自身的队列/登记/锁保留 |
| 上游改动 | **无**（`find /root/c48_src -newermt 2026-11-19` = 0 文件；STOCK） |

运行器：`bash /home/caofei/tmp/c48_ws/sync_v71_run.sh work/stage_gate.py`。

## 2. 结论（主代理判级）

| ID | 结论 | 级别 | 判级 |
|---|---|---|---|
| **C48-001** | 混合（≥2 组）KV 加载失败时**不登记 invalid block**，`recompute` 策略不触发，请求带未装载/残留 KV 继续执行 | L3 | **CONFIRMED（代码 + 真跑）**；部署可达性 **UNRESOLVED**（GLM 实际组数不可观测，静态证据指向 1 组） |
| **C48-002** | 存储账本边界守卫 `full_block_count > len(block_hashes)` 拿 **G 粒度计数** 比 **H 粒度计数**，恒不触发；其回退 `len(block_hashes) * G` 量纲错 | L2（潜伏） | **CONFIRMED（代码 + 真跑，带两组控制）**；可达性：正常路径 **0**（`N%G==0 ⇒ N%H==0`） |
| **C48-003** | SimpleCPUOffload 的 flush 窗口无同步面：`wait_for_save` 为 `pass`（上游设计）、`_flush_and_sync_all` 只同步已登记事件、正确的 `drain_submissions` **全仓 0 调用** | L2 | **CONFIRMED（代码事实）**；本部署 **NA**（connector 未装配）；`drain_submissions` 无调用点属真实潜伏缺陷 |
| C48-004（旧 F1 的一部分） | `event_lock` 无读者 | — | **FALSE_POSITIVE**：`copy_backend.py:193` 有读者；正确表述是"请求路径上没有 barrier 等它" |

### 2.1 C48-001 证据

- 源码：`vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py:850-859` 与 `:865-874`
  （`start_load_kv` 的两个失败分支）：单组走 `self._invalid_block_ids.update(...)`；
  **多组只 `logger.error`**，日志原文 `"Skip invalid-block fallback to avoid scheduler crash."`
  ⟹ 这是**有意的规避**（避免调度器崩溃），代价是混合请求失去重算信号，槽位保留旧数据。
- 主代理真跑（`c48_v72_002_hybrid_load_silent.py`）：单组注入失败 → `_invalid_block_ids={5}`；
  混合注入失败 → 空集，`failed_blocks={5,6}` 只出现在日志。两组控制区分度成立。
- 部署可达性未证：镜像未挂模型 config，GLM 的实际 `kv_cache_groups` 数不可得；若为 1 组则不会进入该分支。

### 2.2 C48-002 证据

- 源码：`ascend_store/config_data.py:1012-1018`：`N=8192` 时 `N//G=8`、`len(block_hashes)=63`（H=128）
  ⟹ `8 > 63` 恒假；回退式 `len(block_hashes)*G = 63*1024` 会把 H 计数乘 G。
- 主代理真跑：账本 8192 vs 真实迭代器 7168（缺 1 个 1024 块）；控制①满哈希 8192==8192（绿）；
  控制②按 `len//scale` 修正后 7168==7168（绿）。判据落在守卫点上，不是夹具噪声。
- 性质：守卫**恒不可达**（`N % G == 0 ⇒ N % H == 0`），故不是现实数据丢失，而是"本该兜底的边界检查从未生效"。

### 2.3 C48-003 证据与纠正

- 上游 `simple_cpu_offload_connector.py` 的 `wait_for_save` 实为 `pass`，**注释明写"All stores are driven by
  get_finished() and no wait needed"** ⟹ 这是设计（异步延迟完成），单独把它记成"窗口缺陷"会误导。
- `vllm_ascend/simple_kv_offload/copy_backend.py:107 drain_submissions` 有 docstring 声明
  "protects flush from … races"，但**全仓 0 调用**（vllm + vllm-ascend 两棵树 grep 只有定义）⟹ 真实潜伏项。
- `event_lock` 在 `copy_backend.py:193` 被写者使用（**有读者**），代理摘要里的"无读者"不成立。
- 本部署 `MultiConnector` 只有 Mooncake + AscendStore，SimpleCPUOffload 未装配 ⟹ 结论必须标 NA。

## 3. 覆盖门与**覆盖保真度限制**（重要）

七张表已产出（`LIFECYCLE_GATE` / `CONSERVATION` / `SYNC_SURFACES` / `OWNERSHIP` / `GEOMETRY` /
`SEAMS` / `AGGREGATION`），`assert_complete()` = CLOSED，`findings()` = 2。

但主代理复核发现**覆盖保真度不足**，本报告不把下面这些格子当作证据：

| 项 | 实际情况 | 影响 |
|---|---|---|
| 生命周期 108 个 EXEC | `stage_gate.py` 对 8 个相位**无条件 mark**，未把每个格子与一次真实生产调用绑定 | 108 EXEC **不能**当作"逐顶点已执行"；只有 `store`@8192、`load_submit/complete`@16、`finish` 等少数点有真实驱动 |
| `HopLedger` 六跳绑定 | `scheduler/producer/allocator` 用 `object()` 占位；库只检查"有绑定"，不校验 owner 上的 submit/register/complete 是否存在 | "已实例化六跳"在本轮**不成立**，不能据此断言无窗口 |
| `SYNC_SURFACES` 6 面 | 5 面是声明式 NA（有理由），1 面（`backend:completion_drain`）有实测 `registered=1/completed=1` 却仍标 NA（理由：poll-based by design） | "全 NA"不等于"无窗口"；该面应记为 **PARTIAL/UNRESOLVED** |
| 几何 / 所有权 / 接缝 / 累积 | 数值来自真实对象或真实函数，控制组有区分度 | 可作证据（几何 6 行、所有权 1 张、接缝 2 行、累积 3 样本 + 控制） |

结论：**C48-001 / C48-002 由代码 + 独立真跑支撑，可用；C48-003 仅作潜伏项；"覆盖门 CLOSED"只能理解为
"表无空格"，不能理解成"逐顶点已观测"。** 该限制已回填为工件改进项（见 §6）。

## 4. 被否证的假设（不重复上报）

1. MultiConnector 请求映射泄漏 —— `scheduler.py:1623-1635` 聚合并发完成后 `clear()`，无泄漏。
2. `eff_block_size = block_size * compress_ratio` 与 `AscendMeta`/spec 语义一致，非缺陷。
3. 事件 append/clear 竞争 120 轮未观测丢失，维持 latent，不升级。
4. `event_lock` 无读者 —— **假阳性**（见 C48-004）。

## 5. 残余风险

1. **C48-001 的部署组数**：需在真实模型上打印 `kv_cache_groups` 数；若 GLM-5.2 为 1 组则为潜在项，
   对 DSV4（6 组）一类混合 KV 模型是现实风险。修复方向：按组登记 invalid block（group-aware），
   而不是整体跳过 fallback。
2. **C48-002**：守卫恒不可达，属"删掉也不改变行为"的死代码；若未来 G 与 H 的关系变化（非整除），
   回退式的量纲错误会立即变成真丢数据。建议改为 `(len(hashes)//scale)*G` 并补边界用例。
3. **C48-003**：若将来把 SimpleCPUOffload 接入 `--kv-transfer-config`，应把 `drain_submissions()`
   接到抢占 flush 之前；否则被抢占块的设备拷贝未完成即可被复用。

## 6. 本轮暴露的工件改进项（v7.2.3 backlog）

1. `PhaseGate.mark()` 应要求 witness/计数（"这个顶点上有一次真实调用"），拒绝纯声明式 EXEC。
2. `HopLedger.bind()` 应解析并校验 owner 上的 submit/register/complete 可调用；`object()` 占位应被拒。
3. `FlushWindowResult` 在有 `registered>0` 读数时不应允许 `na_reason`（要么判覆盖/窗口，要么说明为何读数无效）。

## 7. 证据与复跑

- 运行目录：`/home/caofei/tmp/c48_ws/rsi-mock/work/`（REPORT / 七张表 / AUDIT_GATE / ROUNDS / regression）
- 门：`bash /home/caofei/tmp/c48_ws/sync_v71_run.sh work/stage_gate.py` → CLOSED，findings=2
- 单例：`... c48_v72_001_boundary_guard.py` / `c48_v72_002_hybrid_load_silent.py` /
  `c48_v72_003_offload_flush_gap.py`
- 主代理亲验：三个用例与门均在本机 199 通道重跑；上游未被修改（`find -newermt` 0 文件）
