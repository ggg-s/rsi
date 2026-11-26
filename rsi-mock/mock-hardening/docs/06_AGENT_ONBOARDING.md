# 06 · 新 agent 执行手册（从零到可归档审计）

> 目标读者：第一次接触本仓、需要按「CV + M」规则完整执行加严的模型/人。
> 本手册只给**阅读顺序、启用方式、对应关系、判据纪律**；具体机制的定义仍在
> `03_BLIND_AUDIT_PROTOCOL.md`，不要用本手册替代它。

> **v8.5 总则：本仓没有任何"可选"或"推荐"的措施。**
> 本手册出现的每一条——入口声明、分配器见证、LATENT 账本、场景账本、阈值顶点、
> 第二风险注册表、声明复跑证据、八表可复矿、`mine` 自迭代、`check_audit_runs`
> 发布门、CI——都是**强制**的。
> 只有两种合法状态：做到，或按 NA 纪律给出可核查的理由并记入产物。
> 第三种"这次先不做"不存在；第四种"上一轮说修好了"也不算——没有本轮复跑证据的
> `FIXED`，等同于 `OPEN`。

---

## 一、先判断你要做哪一类工作

| 你要做的事 | 先读 | 执行入口 |
|---|---|---|
| 审一份陌生代码 / 把审计交给干净上下文 | `03_BLIND_AUDIT_PROTOCOL.md` | `04_AUDIT_EXECUTOR.md`、`audit-runs/` |
| 换 vllm 版本 / 分支 | `02_PLAYBOOKS.md` §B | `reference/50-28`、`reference/50-77` §一 |
| 接新模型 | `02_PLAYBOOKS.md` §C | `reference/50-76` §二 |
| 接新的 C++ 库 / 网关 | `02_PLAYBOOKS.md` §D | `reference/50-76` §三 |
| 把组件级发现升级成 E2E | `05_E2E_TRIGGER_PLAYBOOK.md` | `../e2e/README.md`、`../e2e/CASE_TEMPLATE.md` |
| **一轮审完，准备进下一轮** | **`07_GATE_WEAKNESS_MINING.md`** | `python -m hardening.audit.mine out/gate.json` |
| 设计一个新校验器 | `01_GENERALIZATION.md` | `../README.md` §五 |
| 只想知道某检查项挂真机是否可用 | `../README.md` §四 | 本手册 §四 |

---

## 二、阅读顺序（不要跳）

1. `../README.md` §一~§五：三种运行形态、五类观测点、能力矩阵、自己设计加严。
2. `00_SUMMARY_INDEX.md`：文档清单与「按任务选文档」。
3. `03_BLIND_AUDIT_PROTOCOL.md`：四自检、测试产物阶梯、硬机制（M33~M56 + LATENT /
   场景 / 阈值 / 声明四类账本；全部强制）、收敛判据。
4. `04_AUDIT_EXECUTOR.md`：真实对象装配、见证、对照、归档。
5. `05_E2E_TRIGGER_PLAYBOOK.md` + `../e2e/README.md`：L1/L2/L3 与五步构造法。
6. `MASTER_E2E_PROMPT.md`：派子代理批量写用例时，作为启动提示词。
7. `07_GATE_WEAKNESS_MINING.md`：**每轮结束后的产物体检（M53）**——这一篇决定下一轮规则往哪长；
   `08_RETRO_v1_to_v82.md` 是 v1→v8.4 的回扫样例（文件名保留历史），先看它理解「什么样的产物形态曾经放过缺陷」。

---

## 三、启用加严（形态 1 是审计唯一形态）

### 形态 1：mock + 加严（审计唯一形态）

mock 仓的 `sitecustomize.py` 在 `MOCK_VALIDATE=1` 时自动调用本仓安装器；
也可在代码里显式启用：

```python
import hardening

hardening.install()                            # CV1 内容 / CV1-3 契约 / CV4b / CV7 结构 / CV3 事件时序
hardening.install_store_load_failure_hook()    # CV9 + CV13
hardening.install_config_handoff_hook()        # CV10
hardening.install_page_accounting_hook()       # CV11（含 R1 命中门）
hardening.install_flush_window_hook()          # CV12
hardening.install_allocator_conservation_hook()  # CV14（含 M48 分配器内部守恒）
hardening.install_offload_decision_hook()      # CV8（形态适用时）
hardening.install_offload_exec_hook()          # L5 物理搬运账本
```

### 形态 2：只有加严、没有 mock（仅限无法挂 mock 的真机，且必须披露 NA）

这不是可选的降级路径：审计默认必须用形态 1。只有在真机上确实无法挂 mock 时才用形态 2，
并且必须在 REPORT 里逐项列出因此丢失的观测点（记 NA，禁止当作 PASS）。需要自备 SPI provider
（鸭子类型），否则对应观测点记 NA：

```python
from hardening import attach
attach.attach_providers(kv_contract=my_adapter, runtime_pool=my_runtime)
hardening.install()
```

**三条硬约束**（不满足就不要启用）：

1. 所有 `install_*_hook()` **无参**、尽力而为；返回 `False` 即该挂点不可得 ⟹ 记 NA，
    **不得当作 PASS**（安装器内部会写 `spi.na_notes()` 说明缺失原因）。
2. CV10~CV14 直接包装 vllm 自身类/函数（不经 SPI），因此**版本绑定**：
   类名、字段、方法签名漂移后必须重新对照真实源码校正，否则会落 NA 或假阳性。
3. mock 仓与加严仓的依赖方向只能是 **加严 → mock**；加严层禁止 `from mock_xxx import`。

---

## 四、CV 与 M 的对应（先复用，再自研）

`03_BLIND_AUDIT_PROTOCOL.md` 的 M 机制是**结构性要求**；下表是已经写好的可执行判据。
做审计时**先查这张表**，能启用就不要重写。

| CV | 判什么 | 对应的 M 要求 | 启用方式 | 真机可用性 |
|---|---|---|---|---|
| CV1 内容 `cv1_content` | 搬过去的字节与源一致 | M34 跨边界守恒 / M43 所有权见证 | `install()` 或 `install_content_hook()` | 需在传输路径插桩 |
| CV1 长度 `cv1_move` | 传输长度不多不少 | M34 / M44 | `install()` | 需插桩 |
| CV2 身份 `cv2_identity` | 传输块是否跨层错位（块号不同合法） | M45 句柄四态 / M42 逐跳实例化 | `install()` | 需插桩 |
| CV3 顺序 `cv3_order` | 传输记录格式/方向合法；事件时序 | 异步「状态格与登记窗口」 | `install()` + `_install_runtime_hooks` | 需插桩 |
| CV4 账本 `cv4_ledger` | HCCL 组生命周期配平 | M45 / M47 | 喂 `cv4_ledger(ledger)` | 可读 HCCL 统计 |
| CV4b 寻址 `cv4_addressing` | 地址落在块网格内、不越段 | M44 表宽×索引步长 | `install()` | 需插桩 |
| CV7 结构 `cv7_structure` | 层数/块数/dtype/stride 与声明一致 | M46 规范化接缝见证 / M44 | `install()` 或 `install_structure_hook()` | 需双方声明通道 |
| CV6 恢复 `cv6_recovery` | 建/销/存量与失败重试等式 | 异步状态格 / M47 / M36 | `cv6_snapshot_from_mocks()` 后判 | 可读统计 |
| CV8 离载决策 | 换出选哪块、换到哪 | M33 相位×顶点 / M40 相位时钟顶点 | `install_offload_decision_hook()` | 内部挂点不可得 |
| CV9 失败显式化 | store/load 失败块是否被消费/重算 | 异步状态格 / M36 覆盖门 | `install_store_load_failure_hook()` | 需插桩 KV 池 |
| CV10 配置账本 | 组页 = 叶页之和；raw→flat 接缝 | M46 / M34 / M44 | `install_config_handoff_hook()` | 同版本 vllm |
| CV11 页/块记账 + R1 | 满页必已哈希、导出必先落盘、ratio 组命中不得恒 0 | M33 / M40 / M41 / M47 | `install_page_accounting_hook()` | 同版本 vllm（形态不适用时 NA） |
| CV12 flush 窗口 | flush 返回不得有未同步 store / 在飞 copy / 迟登记 | 异步状态格 / M35 同步面四态 / M42 | `install_flush_window_hook()` | 同版本 vllm（形态不适用时 NA） |
| CV13 失败闭环 | 多组 get 失败必须进 invalid set | 异步状态格 / M36 | 随 `install_store_load_failure_hook()` | 需插桩 KV 池 |
| CV14 分配器守恒 | 非正分配请求必须返回空；返回块 id 在 `[0,num_blocks)`；空闲计数 == free 链表实际长度 | M48 状态所有者 / M40 数值域顶点 / M41 独立源 / M47 跨步累积 | `install_allocator_conservation_hook()` | 同版本 vllm（`BlockPool` 结构不变时） |

**边界**：CV 只覆盖 M 要求中的那几格，不等于完成了 M33~M48 的全部格子；
M36 的「八张表无空格」仍然要逐格补 NA 计数或 EXEC 控制组。

---

## 五、执行闭环（十步，全部强制）

1. **四自检**：遗留风险归因（执行局限 / 泛化不够 / 该迭代没迭代）；改进必须写成
   结构谓词 + 可执行配方；有改进就重做；有效机制落文档并同步共享仓。
2. **相位×顶点**（M33 / M39 / M40）：每个公开生命周期相位 × `kG-1/kG/kG+1`；
   `finish/preempt/evict` 必须取到「请求恰在整块处结束」的 `kQ` 顶点。
3. **守恒与接缝**（M34 / M41 / M46 / M44）：每条跨边界等式在**消费方读取那一刻**成立；
   expected 必须来自独立源（同一账本两端互比不算守恒）；生产形态与消费实收形态
   必须在入口直接观测。
4. **同步面四态**（M35 / M42）：每个 flush/sync/wait/drain/join/barrier 都要过
   未提交 / 已提交未登记 / 已登记未完成 / 已完成 × flush/reset/复用/取消。
5. **控制组与反证**：每条 CONFIRMED 配一个「改回去就 FAIL」的回归守卫；
   每条 REFUTED 过否证门槛。
6. **归档**：报告 + 数量表 + 变异表 + 范围图 + `regression/` 与 `README.md` 索引
   （M31/M32：结论必须可检索、可复跑）。
7. **覆盖门**（M36 / M51 / M52 / M54 / M55）：八张表齐全且无空格（含 `STATE_OWNERS` 的 owner 行）∧ 每个 NA 有计数证明 + 执行器尝试 ∧
   每条 EXEC 有**断言型见证**（M49：`mark(..., witness=Witness(...))`，"调用成功"不算）∧
   `mark(..., entry=...)` 必须指向 `entries.track()` 包过且 `count>0` 的入口 ∧
   **每个出现 EXEC 格子的相位都必须在 `required_entries` 里声明它要执行的入口**（只声明"我恰好跑过的那个"不算）∧
   **注册表里的每个场景都执行或 NA-有理由**（M54；单用例场景记 WEAK）∧
   **每个策略上限的两侧都给出观测值**（M55）。
   工具：`hardening.audit.gate` / `hardening.audit.matrix`（`assert_complete()` 逐表拒绝空格），
   **不接受手写替代**。
8. **机读收尾**：`allocator=` 是**必填参数**——`block_pool`/`free_queue` 绑定时必须
   `AllocatorWitness().install()` 并由 CV14 判定；确实没有分配器时必须
   `AllocatorWitness().not_applicable(reason=...)`。省略参数、或绑定了池子却声明 NA，门都会拒绝。
   `scenarios=` / `thresholds=` / `claims=` / `risks=` 同样是**必填参数**（v8.4/v8.5）：分别用
   `ScenarioLedger.load_required(profile=...)` / `ThresholdLedger.load_required()` / `ClaimLedger()` /
   `RiskLedger.load_required()`；本现场确实不适用时用各自的 `declare_none(reason=...)`，话必须说出来。
   `risks=` 读的是**框架随包**的 `hardening/audit/risk_registry.tsv`，不由本轮编，故"把清单改瘦"这条捷径失效。
   收尾用 `AuditGate.finalize("out/gate.json")`。**验收只读 `gate.json`**：无它 / 有空格 / 分配器缺失或有违例 /
   任一执行相位未声明入口 / `latent` 既无记录也无 `none_reason` / 场景未答 / 阈值缺侧 /
   风险未答 / 已修声明缺复跑证据 / 八表或 `risks` 未写进产物 = 未收敛。
9. **自迭代（M53，不许跳）**：`python -m hardening.audit.mine out/gate.json --json > out/mine.json`。
   - **任何信号（BLOCKER 或 WEAK）都让 `mine` 退出码为 1，本轮都不算完成**；没有"只是建议"的等级。
   - 每个信号必须被回答（修产物 / 修规则 / 证明误报），回答落在 `out/mine.json` 旁边；
   - 如果发现的是「协议没要求」类缺口，按 `07` §3 的三门槛（跨现场 / 坏 fixture / 不误伤）立新规则，
     并把**上一轮产物**作为回归样例（坏 → 红，好 → 绿）。
   - 这一步是 `07` 的主线：**只有它能把「这次是人看出来的」变成「下次自动被问一遍」**。
10. **发布门（强制，与 CI 同一脚本）**：`python scripts/check_audit_runs.py`。
    `audit-runs/` 下每个运行目录必须有 mine-clean 的 v8.5 `gate.json`；没有 `gate.json` 的
    历史运行必须有逐项填满的 `NO_GATE_REASON.md`。沉默 = 违规，退出码 1；CI
    （`.github/workflows/audit-gate.yml`）会强制跑这一条。

---

## 六、NA / FAIL / PASS 纪律

| 情形 | 记什么 | 不许做什么 |
|---|---|---|
| 观测点缺失 / 挂点装不上（返回 False） | NA + 缺失原因 | 记 PASS |
| 形态不适用（如 PD 合一没有 KV 传输） | NA + 形态证据（响应体 / 日志 0 命中） | 记 FAIL，或静默跳过 |
| 可达但负载未触发 | FAIL（未覆盖） | 记 NA 掩盖 |
| 信息充足且判据命中 | FAIL + 首个差异位置 | 只报计数不报位置 |
| 信息不足（如几何没声明） | NA + 缺哪个字段 | 用别的账本猜 |

另外两条最容易踩的硬约束：

- **环境等价**：每个实验标 `PATCHED` / `STOCK`；`STOCK` 结果不得用于部署结论。
- **版本绑定**：换 vllm 版本后，CV10~CV14 的字段/方法必须重新对照真实源码，
  不能沿用旧版本的 fake 契约。

---

## 七、回归基线（2026-11-24）

```bash
# 加严仓
python3 -m pytest tests/ -q
# 期望：1071 passed, 52 skipped, 0 failed

# 门规则 + 发布门（无 torch/vllm，CI 同款；--noconftest 因为 CI 没有并列的 mock 仓）
python3 -m pytest --noconftest tests/test_audit_gate.py tests/test_audit_matrix.py tests/test_check_audit_runs.py -q
# 期望：全部通过
python3 scripts/check_audit_runs.py
# 期望：退出码 0（每个 audit-runs/*/ 都有 mine-clean 的 v8.5 gate.json 或 NO_GATE_REASON.md）

# mock 仓（repoA）
python3 -m pytest mock_packages/tests/ -q
# 期望：139 passed, 5 skipped, 0 failed
```

新增检查项必须同时带 **正例 / 反例 / NA 三态**，且反例要能证明「改回去必 FAIL」。
只对齐 fake 字段、不对照真源码的用例，视为无效回归（本仓 CV10~CV14 在 0.25.1
真实源码上就修掉过 4 处此类偏差）。

---

## 八、常见误用（会直接导致假 PASS）

1. **只测 fake，不对真源码**：fake 里造 `max_hit_len` 属性、真实源码只有入参；
   fake 里 `block_hash` 是普通字段、真实源码是 property。
2. **把「签名接受 X」当「实际传 X」**（M46 反例）。
3. **把 pending 非空当未完成**：0.25.1 `_flush_and_sync_all` 只推进 `store_hwm`，
   pending 集合由后续 `get_finished` 清理 ⟹ 判据必须是 `pending > store_hwm`。
4. **把 wrapper 扁平化当违例**：`generate_scheduler_kv_cache_config` 必然把包装组
   扁平成叶；均匀包装组的容量代理仍守恒，只有「扁平页 × 层数 ≠ 原组页」才是缺陷。
5. **用 ratio 乘页量子**：组页量子 = `block_size × cp_world_size`，
   `compress_ratio` 只影响存储页字节数。
6. **自洽当守恒**：同一账本两端互比（M41 会拒收）。

---

## 九、产物位置

| 产物 | 位置 |
|---|---|
| 审计执行与归档 | `../audit-runs/`（`166_v7.2` / `c48_smg_v7.2`） |
| E2E 用例与清单 | `../e2e/cases/`、`../e2e/manifest.tsv`、`../e2e/REPORT_E2E_TRIGGER.md` |
| E2E 用 lint / runner | `python3 e2e/lint.py`、`python3 e2e/runner.py --manifest <tsv> --case <id>` |
| 校验器与测试 | `../hardening/`、`../tests/test_cv*.py` |
| 风险登记 | `../data/risk_registry.tsv` |
| 方法资产 | `00`~`08` + `reference/`（权威版在内部主仓） |
