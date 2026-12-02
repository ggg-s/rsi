# 加严验证层（hardening）

在**不改变被测系统行为**的前提下，旁路观测 vllm-ascend 等推理框架的内部状态，
把「上游没做校验、传错了也不报错」的地方补上判定。

**运行时不依赖 mock，也不要求有硬件**（自测用例需要 mock 仓，缺位显式 skip）。两者组合方式见下表。

---

## 一、三种运行形态

| 形态 | 依赖 | 可用的检查项 | 适用场景 |
|---|---|---|---|
| **挂 mock**（审计唯一形态） | 本仓 + mock 仓 | 全部（内容/结构/时序/寻址/账本/离载） | 所有审计默认且必须用这一形态 |
| **挂真机**（仅限确实无法挂 mock，且必须逐项披露 NA） | 本仓 + 真卡 | 账本类可读 HCCL 自身统计；内容/结构类需自行插桩 | 真机验收 |
| **独立**（只用于开发校验器） | 本仓 | 无（全部记 NA，不崩） | 不属于审计产物 |

真机上损失的是什么、为什么损失，见 [§四 能力矩阵](#四能力矩阵真机上损失什么)。

---

## 二、快速开始

### 挂 mock

```bash
export PYTHONPATH=<mock仓>/mock_packages:<本仓>:$PYTHONPATH
export MOCK_HARDENING=1

# mock 启动时会调 hardening.attach.attach_mock() + install()
bash <mock仓>/scripts/start_unified.sh
```

手工方式（自己控制顺序）：

```python
from mock_bootstrap import bootstrap
bootstrap.install()

from hardening import attach, install, spi
attach.attach_mock()          # 探测并注册观测点
install()                      # 把校验器挂到观测点上
print(spi.describe())          # 确认哪些观测点可用
```

### 挂真机

```bash
export PYTHONPATH=<本仓>:$PYTHONPATH
```

```python
from hardening import attach, install, spi

# 真机上通常没有现成观测点 —— 先看看有什么
attach.attach_providers(comm_ledger=my_hccl_stats_adapter)   # 如果做了插桩

install()
print(spi.describe())          # 缺的观测点会标 ✗
print(spi.na_notes())          # 哪些检查项因此不可判定
```

**关键**：缺失观测点不会让程序崩，而是让相关检查项记为 **NA**，并在
`spi.na_notes()` 里留下原因。报告里 NA ≠ PASS —— 这一点是判据诚实性的底线。

### 独立（开发校验器时）

```python
from hardening import install
install()      # 全部记 NA，正好用来验证「能力缺失时不会静默放行」
```

---

## 三、五类观测点

校验器不 `import mock_xxx`，只通过 `hardening.spi` 取观测点。这是它能脱离 mock 的原因。

| 观测点 | 提供什么 | mock 侧的提供者 |
|---|---|---|
| `kv_contract` | KV 传输校验挂点（内容/结构/顺序/寻址） | `mock_mooncake.contract` |
| `comm_ledger` | 集合通信建/销/存量记账 | `mock_hcom.ledger` |
| `runtime_pool` | 事件/流对象池存活数 | `mock_torch_npu.npu_runtime` |
| `offload_hook` | offload 换出决策挂点 | `mock_torch_npu.p4_ops` |
| `engine_probe` | KV 搬运现场取源字节 | `mock_mooncake.fake_engine` |

接口是**鸭子类型** —— 只要求实现校验器实际用到的方法。查自己该实现什么：

```bash
grep -n 'spi.get("' hardening/__init__.py
```

新增观测点要同时改 `hardening/spi.py` 的 `PROVIDER_NAMES` 和本表。

---

## 四、能力矩阵（真机上损失什么）

| 检查项 | 含义 | mock | 真机 |
|---|---|---|---|
| CV1 内容 | 搬过去的字节与源一致 | ✅ | ⚠️ 需在传输路径插桩 |
| CV2 身份时序 | 传输完成/释放的先后顺序 | ✅ | ⚠️ 需插桩 |
| CV3 顺序 | 多笔传输的相对顺序 | ✅ | ⚠️ 需插桩 |
| CV4b 寻址 | 地址落在块网格内（非块边界/越段） | ✅ | ⚠️ 需插桩 |
| CV7 结构 | KV 的层数/block 数/dtype/stride 与声明一致 | ✅ | ⚠️ 需双方声明通道 |
| CV8 离载决策 | offload 换出选哪块、换到哪 | ✅ | ❌ 内部挂点不可得 |
| CV9 失败显式化 | store/load 失败块是否被消费、是否重算 | ✅ | ⚠️ 需插桩 KV 池 |
| CV10 配置账本 | 组页 = 叶页之和；raw→flat 接缝不被任意叶替换 | ✅ | ✅ 同版本 vllm（Python 层） |
| CV11 页/块记账 | 满页必已哈希；导出必先落盘；ratio 组命中不得恒 0 | ✅ | ✅ 同版本 vllm（形态不适用时 NA） |
| CV12 flush 窗口 | flush 返回时不得仍有 pending store / copy 在飞 / 迟登记 | ✅ | ✅ 同版本 vllm（形态不适用时 NA） |
| CV13 失败闭环 | 多组 get 失败必须进 invalid set，否则重算收不到 | ✅ | ⚠️ 需插桩 KV 池 |
| CV14 分配器守恒 | 非正请求必须返回空；块 id 在 `[0,num_blocks)`；空闲计数 == free 链表实际长度 | ✅ | ✅ 同版本 vllm（`BlockPool` 结构不变时） |
| H7 / CV6 账本 | 建/销/存量等式 | ✅ | ✅ 可读 HCCL 统计 |
| 池耗尽 | Event/Stream 池耗尽时的行为 | ✅ | ⚠️ 需 profiling 接口 |

**⚠️ 的意思是「能补，但要自己写插桩」**；**❌ 是当前形态下拿不到**。
这不是缺陷，是真机观测的物理边界 —— 掩盖它才叫缺陷。

上表每一项怎么安装、对应 `03_BLIND_AUDIT_PROTOCOL.md` 的哪条 M 机制、真机不可用时
该记 NA 还是 FAIL，见 §五与 `docs/06_AGENT_ONBOARDING.md` §四。

---

## 五、自己设计加严

不需要照搬我们的校验器。有两条路：

### 路线 A：加自己的校验器，复用观测点

```python
# my_checks.py
from hardening import ValidationError, spi

def my_kv_alignment_check(src_blocks, dst_blocks, sizes=None, ctx=None):
    contract = spi.get("kv_contract")
    if contract is None:
        return spi.na("my_kv_alignment_check 需要 kv_contract")

    # ... 你的判据 ...
    if bad:
        raise ValidationError("对齐不满足契约")
    return True
```

接入点（都在 `hardening` 包里）：

- `hardening.install()` —— 装本仓自带的校验器（内部会调下面两个 hook）
- `install_content_hook()` / `install_structure_hook()` —— **无参**，装本仓自带的内容 / 结构 hook
- 结构性挂点安装器（**均为无参、尽力而为**：装不上返回 `False` 并记 NA，不伪造 PASS）：

  | 安装器 | 覆盖 | 包装的真入口 |
  |---|---|---|
  | `install_offload_decision_hook()` | CV8 换出决策 | `SimpleCPUOffloadScheduler.build_connector_meta` 出口 |
  | `install_offload_exec_hook()` | L5 物理搬运账本 | 真源码 `copy_blocks` |
  | `install_store_load_failure_hook()` | CV9 + CV13 失败闭环 | `record_failed_blocks` / `get_block_ids_with_load_errors` / `_handle_invalid_blocks` |
  | `install_config_handoff_hook()` | CV10 配置账本 | `generate_scheduler_kv_cache_config`（raw→flat） |
  | `install_page_accounting_hook()` | CV11 页记账 + R1 命中门 | `_prepare_eager_store_specs` / `find_longest_cache_hit` |
  | `install_flush_window_hook()` | CV12 flush 窗口 | `SimpleCPUOffloadWorker._flush_and_sync_all` |
  | `install_allocator_conservation_hook()` | CV14 分配器守恒 | `BlockPool.get_new_blocks`（非正请求 / 块 id 域 / 计数 vs free 链表） |

  CV10–CV14 直接包装 **vllm 自身的类/函数**（不经 SPI）——它们观测的是 vllm 内部账本，
  不需要 mock 提供数据，因此挂真机同样可用（前提：vllm 版本与判据一致，类名/字段没漂移）。
  mock 仓的 `sitecustomize.py` 在 `MOCK_VALIDATE=1` 时会自动调用上表安装器。
- 装自己的校验器：从观测点拿到 mock 侧契约后直接注册（`install_validators` 属于契约对象，不是本仓顶层函数）

  ```python
  contract = spi.get("kv_contract")
  if contract is None:
      return spi.na("自定义校验需要 kv_contract")
  contract.install_validators(cv1_move=my_kv_check, cv2_identity=..., cv3_order=...)
  ```

- 换一整套观测点实现：`attach.attach_providers(kv_contract=my_adapter, ...)`（鸭子类型；缺的观测点记 NA）

### 路线 B：完全自研，只看方法论

本仓 `docs/` 是方法资产（可执行摘要 + 索引）：

- `docs/00_SUMMARY_INDEX.md` —— 总结清单与阅读路径（按「新增代码 / 切分支 / 换版本 / 新模型」索引）
- `docs/01_GENERALIZATION.md` —— 怎么把一次发现变成可复用判据（四类资产 / 五步泛化 / 五类元方法 / 反模式）
- `docs/02_PLAYBOOKS.md` —— A~H 八类变更的执行清单（输入 → 步骤 → 门 → 产出）
- `docs/03_BLIND_AUDIT_PROTOCOL.md` —— 未知代码的盲测收敛协议（四自检 / 产物阶梯 / 硬机制 / 收敛判据）
- `docs/04_AUDIT_EXECUTOR.md` —— 通用审计执行器（真实对象装配 / 见证 / 对照 / 归档）
- `docs/05_E2E_TRIGGER_PLAYBOOK.md` —— 把组件级发现升级成 E2E 用例（L1/L2/L3 + 五步构造法 + 控制组 + 指纹）
- `docs/MASTER_E2E_PROMPT.md` —— 派子代理批量写 E2E 用例的启动提示词模板
- `docs/06_AGENT_ONBOARDING.md` —— **新 agent 执行手册**（阅读顺序 / 启用方式 / CV↔M 对应 /
  NA/FAIL 纪律 / 回归基线 / **执行闭环第 9 步自迭代 + 第 10 步发布门（CI 同款）**）；第一次接手本仓或交给别的 agent 执行时先读这篇
- `docs/07_GATE_WEAKNESS_MINING.md` —— **每轮产物薄弱点挖掘（M51/M52/LATENT + `hardening.audit.mine`）**
- `docs/08_RETRO_v1_to_v82.md` —— **v1→v8.4 逐轮回扫**（文件名保留历史）（哪些产物形态曾经放过缺陷、泛化成了什么规则）
- `docs/reference/` —— 8 篇方法长文的去敏参考副本（全历程 / 蒸馏手册 / 执行清单 / 加严方法 /
  质量漏斗 / 分层共享 / 版本适配 / 越界边界），权威版在内部主仓

上游不校验的地方怎么找、判据怎么定才不会误报、注入怎么设计才有区分度，都在这些文档里。
用不用我们的代码都行，方法可以搬走。

---

## 六、目录结构

```
hardening/
├── hardening/
│   ├── __init__.py      # 校验器本体（CV1~CV14 + 注入编排）
│   ├── spi.py           # ★观测点抽象（本仓能脱离 mock 的关键）
│   ├── attach.py        # ★探测并挂接 mock 观测点
│   ├── struct_registrar.py  # CV7 采集侧（只读包装 register_kv_caches / decoder）
│   └── verdict.py       # 判定口径（PASS / FAIL / NA 三态）
├── scripts/             # 采集 / 闭环 / 验收（118 个）
├── tests/               # 44 个测试模块 + 3 个辅助
├── data/                # 基线：risk_registry / bench_manifest / scene_profiles
├── audit-runs/          # ★真实盲测运行的证据 + 用例（索引见 audit-runs/README.md）
├── e2e/                 # ★E2E 用例资产（manifest/lint/runner/模板，说明见 e2e/README.md）
└── docs/                # 方法总结 + 执行协议
    ├── 00_SUMMARY_INDEX.md       # 总结清单 + 按任务选文档
    ├── 01_GENERALIZATION.md      # 泛化方法（四类资产 / 五步 / 元方法 / 反模式）
    ├── 02_PLAYBOOKS.md           # A~H 变更执行清单
    ├── 03_BLIND_AUDIT_PROTOCOL.md # 盲测收敛协议
    ├── 04_AUDIT_EXECUTOR.md      # 通用审计执行器
    ├── 05_E2E_TRIGGER_PLAYBOOK.md # E2E 触发构造手册
    ├── MASTER_E2E_PROMPT.md      # 子代理写用例的启动提示词
    └── reference/                # 8 篇方法长文（去敏参考副本）
```

---

## 七、前置与自测

- Python 3.12 + `pytest`。
- 自测需要 mock 仓：`MOCK_PACKAGES=<mock仓>/mock_packages` 或 `MOCK_RUNTIME_ROOT=<mock仓>`；
  缺省会找同级 `../mock-runtime/mock_packages`、`../repoA_mock_runtime/mock_packages`。
- 需要真源码归档的用例用 `MOCK_REAL_SRC_ROOT` 指定；缺位时**显式 skip**，不是伪造 PASS。
- 基线（干净源码导出环境，未 editable 安装真实 `vllm_ascend`）：
  - 推荐按文件进程隔离运行（避免 stage3 C1 Python DEF `_C_ascend` 与 stage5 `.so` `TORCH_LIBRARY(_C_ascend)` 同进程冲突）：
    `python3 -m pytest tests/ --forked -q`（或 `pytest -n auto --dist loadfile tests/ -q`）
  - 实测基线：**1062 passed, 52 skipped**（0 failed，2026-11-24；若环境已 editable 安装真实 `vllm_ascend`，`test_perf_step_probe.py` 会显式 skip）。
- 门规则与发布门（CI 同款，无 torch/vllm 依赖）：
  `python3 -m pytest tests/test_audit_gate.py tests/test_audit_matrix.py tests/test_check_audit_runs.py -q`
  → **87 passed**；`python3 scripts/check_audit_runs.py` → 退出码 0。
- E2E（PD 分离，用 mock 仓的启动脚本）：

  ```bash
  MOCK_ROOT=<mock仓> bash scripts/e2e_acceptance.sh --max-tokens 8 --tp 2
  ```

  判据：L1 功能 / L2 计数（KV 笔数 == 请求数 × TP）/ L3 契约零违例 / L4 内容零违例 /
  L7 大操作全在权重栈外；不适用项显式 NA。

- E2E 用例（`e2e/`，索引见 `e2e/README.md`）：`python3 e2e/lint.py` 校验清单自洽，
  `python3 e2e/runner.py --case <id>` 单条复跑；构造方法见 `docs/05_E2E_TRIGGER_PLAYBOOK.md`。

## 八、硬约束

1. **不改被观测对象的决策逻辑。** 只加观察者，不做修改者。
2. **能力缺失必须记 NA，不许静默放行。** 这是判据诚实性的底线 ——
   NA 被当成 PASS 统计，整个验收就失去意义了。
3. **判据必须能追溯到上游代码在该处的真实契约。** 凭空造的标准会误报。
4. **反证锁死。** 每加一条判据，都要做一个「把被测代码改坏、这条必须失败」的对照实验。
   做不到的判据不可信。
5. **发布门不可绕过。** 每轮审计必须 `gate.finalize()` → `hardening.audit.mine`（任何信号都退出码 1）
   → `python scripts/check_audit_runs.py`；CI（`.github/workflows/audit-gate.yml`）强制跑同一套检查。
   本仓没有"可选"的措施，只有"做到"或"按 NA 纪律给出可核查理由"。

---

## 九、与 mock 仓的边界

| | mock 仓 | 本仓 |
|---|---|---|
| 目标 | 让没硬件也能跑 vllm | 让跑起来之后能发现问题 |
| 依赖方向 | 不依赖本仓 | 单向依赖 mock 仓（反向 `from mock_xxx import` 一律禁止） |
| 扩展方向 | 接 950 / NVIDIA / 平头哥 | 加自己的校验器 / 接自己的观测点 |
| 换上游版本 | 必须重扫拦截点 | 判据可能失效，需复核 |

两仓可以完全独立迭代 —— 我们改 mock 不会破坏你的校验器，你改校验器也不用动 mock。
