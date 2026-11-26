# 04 · 通用审计执行器（hardening.audit）

用途：让审计者（人或干净上下文的子代理）**不再重造装配管线**，把精力放在
"该验证什么"上。它只提供真实对象装配、见证、对照、归档，**不包含任何具体缺陷结论**。

## 一、设计约束（泛化，不是点对点）

1. **真实链路**：raw config → 引擎同款后处理（`generate_scheduler_kv_cache_config`）
   → 真实消费者构造器。禁止手造消费者能接受的"简化对象"。
2. **叶子可替换但必须参数化**：硬件副作用（拷贝/事件）由调用方注入可控叶子，
   包内不内置任何模型/算子 stub。
3. **懒加载**：导入 `hardening.audit` 不要求 vllm/torch 存在；缺依赖时干净降级。
4. **模型无关**：几何由调用方提供（`examples/dsv4.py` 只是部署参数样例）。

## 二、能力

| 模块 | 能力 |
|---|---|
| `harness.build_raw_config` / `unwrap` | 真实 raw 配置与引擎后处理 |
| `harness.build_offload_fixture` | 真实 `SimpleCPUOffloadScheduler` + `BlockPool` 装配 |
| `harness.make_request` / `alloc_group_blocks` | 真实 `Request`、按组粒度分配、真实 `cache_full_blocks` 打戳 |
| `harness.make_sched_output` / `sim_store_complete` / `sim_load_complete` | 真实调度输出与完成登记 |
| `witness.env_witness` | `PATCHED/STOCK` 环境见证（不得用 STOCK 下部署结论） |
| `witness.CounterWitness` | 可达性计数；恒 0 时强制 NA |
| `witness.run_control_group` / `require_distinct` | 控制组与区分度断言 |
| `witness.DelayLeaf` | 确定性异步窗口（提交未登记），不用 sleep |
| `witness.patched` | 可逆变异（M18 变异充分性） |
| `witness.owner_isolation_check` | 广播/批量写的第三方 marker 字节不变断言 |
| `ladder.CaseRecord` / `Ladder` | M31/M32：级别、控制组、一行复跑、索引 |
| `matrix.logical_block_tokens` | 从 spec 上实际存在的因子推导"每逻辑块覆盖 token 数"（不看模块名） |
| `matrix.granularity_vertices` | 粒度顶点 `kG-1/kG/kG+1` |
| `matrix.PhaseMatrix` | M33/M36：相位×顶点矩阵；空格即未收敛；`assert_complete()` 硬门 |
| `matrix.ConservationProbe` | M34：跨边界守恒律记账；未解释的违例直接抛错 |
| `matrix.FlushWindowProbe` | M35：未提交/已提交未登记/已登记/已完成 四态窗口见证；`FlushWindowResult.na_reason` 用于"该面根本没有登记态控制"（判 NA，不判 PASS） |
| `matrix.CallOrderWitness` | 把"A 在 B 之前"变成可执行断言（先按源码提取调用次序再回放） |
| `matrix.public_lifecycle` / `barrier_surfaces` | 从公开面枚举相位与 barrier 面（不靠猜） |
| `harness.hash_ready` / `reset_request_counter` | 请求块哈希的显式初始化与计数器复位（实验可隔离复现） |
| `gate.lifecycle_phases` / `phase_quantum` / `phase_vertices` | M39/M40：固定生命周期相位、各自时钟域的量子与边界顶点（含"请求恰在整块处结束"） |
| `gate.PhaseGate` | M39/M40：固定相位的覆盖门；缺相位直接抛错，不允许以"不在我的对象上"收窄 |
| `gate.HopLedger` | M42：从入口到硬件叶子逐跳绑定 owner 对象 + submit/register/complete；未绑定 = 空格 |
| `gate.OwnershipWitness` | M43：广播/批量写的第三方 marker 见证（只改本主） |
| `gate.GeometryProbe` | M44：表宽 × block_tokens × max_tokens 的尺度不变量 |
| `gate.HandleLifetimeProbe` | M45：句柄 allocate→submit→free→complete-after-free，free 后可读即违例 |
| `gate.SeamProbe` | M46：生产者→消费者接缝见证（实收形态 + 直接/规范化两路径） |
| `gate.AggregationProbe` | M47：累积结构跨步无丢失律 + 敏感性控制 |
| `gate.StateOwnerLedger` | M48：固定 owner 表（block_pool / free_queue / kv_manager / event_table …），每个 owner 必须绑定对象并给出一条内部守恒律或计数 NA |
| `gate.numeric_domain_vertices` | M40 扩展：跨边界整数参数的 `-1 / 0 / 1`（及 max）顶点 |
| `gate.AuditGate` | 八张表的统一收尾门；`assert_complete()` 只查完整性（拒绝空格/未观测/缺 owner 行），`findings()` 列违规，`assert_no_findings()` 才因违规抛错 |

## 三、用法骨架

```python
import sys
sys.path.insert(0, "/pkg/mock-hardening")
sys.path.insert(0, "/pkg/mock-runtime/mock_packages")
import mock_bootstrap
mock_bootstrap.install(strict=False)

from hardening.audit import *
from hardening.audit.examples import dsv4

fix = build_offload_fixture(dsv4.groups(ratios=(4, 128)), ratios=[4, 128, 1])
print(env_witness())                     # 必须 PATCHED
req = make_request(64)
blocks, ids = alloc_group_blocks(fix, req, 64)
...
```

在镜像内运行：

```bash
PKG=/root/gate/rsi bash /pkg/mock-hardening/scripts/run_in_image.sh \
    python3 /pkg/work/case.py
```

## 三之补充：覆盖门三件套（v6）

收尾前必须由执行器生成、不得手写：

```python
from hardening.audit import (PhaseMatrix, granularity_vertices,
                            logical_block_tokens, ConservationProbe,
                            FlushWindowProbe, CallOrderWitness,
                            public_lifecycle, barrier_surfaces)

G = logical_block_tokens(cfg.kv_cache_groups[g])
m = PhaseMatrix(phases=public_lifecycle(sched), vertices=granularity_vertices(G))
# ... 每个相位/顶点：m.mark(...) 或 m.na(..., counter=0)
m.assert_complete(); print(m.render())

cp = ConservationProbe()
cp.law("stored_blocks@g", observed, expected, phase="store")
cp.assert_clean(); print(cp.render())

res = FlushWindowProbe(submit, register, flush, synced).run()
if surface_has_no_registered_state:          # e.g. leaf wait is a no-op
    res.na_reason = "no registered-state control"   # -> verdict "NA"
res.assert_control()                         # NA returns early
```

## 三之补充 2：全链路覆盖门五件套（v7）

v6 的三张表仍允许审计者把对象收窄到一个组件。v7 追加四张表并改三处判据：

```python
from hardening.audit import (PhaseGate, HopLedger, OwnershipWitness,
                             GeometryProbe, HandleLifetimeProbe,
                             SeamProbe, AggregationProbe, AuditGate,
                             Witness, lifecycle_phases)

# M39/M40/M51：固定生命周期相位 + 各自时钟域顶点（request 端点会落 kQ-1/kQ/kQ+1）。
# 每个出现 EXEC 格子的相位都必须在构造时声明它要执行的公共入口——声明是强制的。
required_entries = {p: ("<public entry>",) for p in lifecycle_phases()}
phase_gate = PhaseGate.from_geometry(block_size=32, compress_ratio=4,
                                     step_tokens=8, request_tokens=4096,
                                     required_entries=required_entries)
for phase, verts in phase_gate.vertices_by_phase.items():
    for v in verts:
        phase_gate.mark(phase, v, case="<case>", entry="<public entry>",
                        witness=Witness("<law>", observed, expected))
        # 或 na(phase, v, "<reason>", counter=0, executor_attempt="<probe>")

# M42：逐跳绑定 owner 对象（跳清单是固定表，不接受缩表）
hops = HopLedger()                       # 固定 DATA_PATH_ROLES 六跳
hops.bind("scheduler", sched, submit=..., register=..., complete=...)
hops.bind("worker", worker, submit=..., register=..., complete=...)
# ... producer / allocator / executor / backend 同样绑定

# M41：守恒律 expected 必须写出来源，且与 observed 不同源
cp.law("compressed_blocks_stored", stored, computed_blocks, phase="store",
       observed_source="cpu_store_ledger",
       expected_source="token_progress/span")

# M43/M44/M45
own = OwnershipWitness(owned=["slot_a"]); own.watch("slot_b", other_buf)
geo = GeometryProbe(); geo.add("block_table_g0", width=W, block_tokens=G,
                               max_tokens=N)
life = HandleLifetimeProbe(alloc, submit, free, read=read, alive=alive)

# M46：消费者入口装只读包装，把实收形态记为见证
seams = SeamProbe()
seams.record("worker<-config", produced_form="RawConfig",
             witness=lambda: type(seen_at_entry).__name__,
             raw=run_with_raw, normalized=run_via_production)

# M47：累积结构跨步对账 + 敏感性控制
agg = AggregationProbe()
for step in range(n):
    agg.step(submitted=..., completed=...)
agg.control(submitted=..., completed=... - 1)

# M48：固定 owner 清单，每个 owner 绑定对象并给出一条内部律
owners = StateOwnerLedger()
for role, _ in STATE_OWNERS:
    owners.bind(role, real_owner(role)).law(f"{role}.counter==structure")

from hardening.audit import entries
from hardening.audit.gate import (
    ClaimLedger, LatentLedger, ScenarioLedger, ThresholdLedger, Witness)

# M51：把真正要审计的公共入口包起来，计数才会 >0；mark 必须点名它
evict = entries.track(BlockPool.evict_blocks, name="BlockPool.evict_blocks")
popleft = entries.track(FreeKVCacheBlockQueue.popleft_n,
                        name="FreeKVCacheBlockQueue.popleft_n")
evict(block_pool, {-1})            # wrapper 先计数再调用，抛错也算执行过
# M51（强制）：入口声明已在 PhaseGate.from_geometry(required_entries=...) 时给出
# （见上文）；这里只补 evict 相位里被审计的真实入口名，然后按入口逐格 mark。
phase_gate.mark("evict_flush_reset", -1, "evict-neg",
                entry="BlockPool.evict_blocks",
                witness=Witness("evict(-1) ids", ([], 0), ([], 0)))

# LATENT：机制成立但不可达的项必须落账，否则门不放行
latent = LatentLedger()
latent.record("popleft_n-nonpositive",
              where="vllm/v1/core/kv_cache_utils.py:268-281",
              mechanism="num_free_blocks -= n inflates for n<0; sentinel leaks",
              unreachable_because="BlockPool.get_new_blocks guards n<=0",
              evidence="real queue 512->513; popleft_n(3) -> [0,1,-1]",
              next_check="re-run when a new caller reaches popleft_n")

gate = AuditGate(phases=phase_gate, conservation=cp, hops=hops,
                 sync_surfaces=surfaces, ownership=[own], geometry=geo,
                 lifetime={"desc": life}, seams=seams,
                 aggregation=agg, state_owners=owners,
                 # M50（强制，必填参数）：绑定池子就必须装 CV14；
                 # 确实没有分配器就必须显式 not_applicable(reason=...)，不能省略。
                 allocator=(AllocatorWitness().install() if allocator_bound
                            else AllocatorWitness().not_applicable(
                                "target has no BlockPool/FreeKVCacheBlockQueue")),
                 latent=latent,
                 # v8.4（强制，必填参数）：跨轮回答。注册表默认读
                 # e2e/manifest.tsv 与 hardening/audit/thresholds.tsv；
                 # 本现场确实不适用时用各自的 declare_none(reason=...)。
                 scenarios=(ScenarioLedger
                            .load_required(profile="166_v7.2")
                            .record("166-r2-partial-page", evidence="120+10 -> 0 G0 pages",
                                    cases=("r2-trigger", "r2-control"))
                            .na("166-r11-content", reason="load never issued in 8-round sweep")),
                 thresholds=(ThresholdLedger.load_required()
                             .record("keep-alive-cap", side="at",
                                     observed=64, evidence="r5-case-a")
                             .record("keep-alive-cap", side="above",
                                     observed=65, evidence="r5-case-b")),
                 claims=ClaimLedger().record(
                     "popleft_n", subject="counter inflation", kind="OPEN",
                     evidence="guard is at the caller; queue API still public"),
                 # v8.5（强制，必填参数）：框架随包的第二风险注册表。
                 # 每条必须 EXEC/CONFIRMED/REFUTED + evidence，或 NA(reason)。
                 risks=(RiskLedger.load_required()
                        .record("R-F1", verdict="CONFIRMED",
                                evidence="hit=32 vs 64 at manager.py:355")
                        .na("R-F4", reason="no evict_blocks caller on this path")))
gate.finalize("out/gate.json")     # v8.5 收尾：机读产物，验收只读它
python -m hardening.audit.mine out/gate.json   # M53（强制）：任何信号都退出码 1
python scripts/check_audit_runs.py             # 发布门（与 CI 同一脚本）
```

八张表（`LIFECYCLE_GATE.md` / `CONSERVATION.md` / `SYNC_SURFACES.md` /
`OWNERSHIP.md` / `GEOMETRY.md` / `SEAMS.md` / `AGGREGATION.md` / `STATE_OWNERS.md`）
缺一张即未收敛；`STATE_OWNERS.md` 是唯一能拒绝"表外缺行"的轴。
v8.5 起，这八张表与 `risks` 账本**全部**写进 `gate.json`（`mine` 对缺失表报
`table_unserialized`），否则"门过了、产物却复不了矿"。

## 四、纪律（与 03 协议一致）

- 每条结论必须带：级别（L1–L4）、控制组、可达性计数、一行复跑命令。
- L1 不可用必须写可核验理由（例如硬件抽象层与目标平台版本不匹配 → 静默失效风险）。
- 不得把包内提供的样例几何当作结论；几何只是部署参数。
- 本仓不发布"考卷答案"；评分用例单独存放在仅维护者可访问的位置。
