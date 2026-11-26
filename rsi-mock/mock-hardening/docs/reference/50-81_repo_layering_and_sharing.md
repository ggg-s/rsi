> **去敏参考副本**：本文与方法相关的结论保持原样；内部的地址、账号、绝对路径、
> 工单关联已移除。权威版本是内部主仓中的同名文档（编号不变）。

# 50-81 mock 分层拆仓与对外共享（最终形态）

> 落档日期：2026-11-16
> 目标（项目负责人 `[]` 原话要点）：**基础的 mock 910B 硬件 + 加严的方案/文档/总结分离**。
> 让别人没有硬件也能跑 vllm(ascend)（mooncake 按需）；加严作为高级仓，**可以依赖我们的 mock，
> 也可以直接用于真实硬件**（真机上损失一部分检测能力）；两仓**分开迭代**，别人可以
> 扩展 mock 到 950 / NVIDIA / 平头哥，也可以自己设计自己的加严。

## 1. 结论先行

**不是四个仓库**（不是 vllm / vllm-ascend / mock / mooncake 各一仓），而是：

| 仓 | 内容 | 对外关系 |
|---|---|---|
| **仓 A `mock-runtime`** | 910B 硬件替身 + 装配 + 启动脚本 + 假权重 + **扩展契约** | 可独立跑；接收方无需我们的加严层 |
| **仓 B `mock-hardening`** | 校验器（CV1~CV9 / H7 / CV6）+ 观测点抽象 + 采集/验收/压测脚本 + 测试 | 依赖 A（可选）；**无 A 时降级为 NA 仍能跑** |

vllm / vllm-ascend / mooncake 都是**上游第三方代码**，我们没改业务逻辑（只加挂点），
所以不打包，改为在仓 A 的 README 里**声明版本**，让对方自己 clone：

- vllm-ascend `v0.23.0`（commit `6c3340db`）
- vllm `6bec981f`
- mooncake `2ccf4cb6`

## 2. 依赖方向（本方案的地基）

```
         ┌────────────────────────────┐
         │  仓 B：mock-hardening      │
         │  校验器 / 采集 / 验收      │
         └───────────┬────────────────┘
                     │  单向：探测 + 注册（可缺省）
                     ▼
         ┌────────────────────────────┐
         │  仓 A：mock-runtime        │
         │  硬件替身 / 装配 / 启动    │
         │  具名槽位 mock_hooks       │
         └────────────────────────────┘
```

**硬约束：`hardening → mock`，永不反向。** 具体表现：

1. 仓 A 里**没有任何** `import mock_validate` / `import hardening` 的校验器导入（`MOCK_HARDENING=1`
   时的一次性「顺手拉起」除外，且在 `try/except ImportError` 里）。
2. 加严层要观测 mock，只能从 mock 提供的**具名槽位**上挂钩：

| 槽位（`mock_packages/mock_hooks.py`） | 类型 | 触发点 | 支撑的校验项 |
|---|---|---|---|
| `event_wait` / `wait_event` | 通知（异常上抛） | `FakeEvent.wait` / `FakeStream.wait_event` | CV3 事件依赖链时序 |
| `cv7_local_structure` | 查询 | `fake_engine` 真传输现场 | CV7 本端结构声明 |
| `cv7_remote_declaration` | 查询 | `fake_engine` 真传输现场 | CV7 对端声明（跨进程通道） |

3. 加严层内部用 `hardening/spi.py` 抽象五类观测点（`kv_contract` / `comm_ledger` /
   `runtime_pool` / `offload_hook` / `engine_probe`），**任一缺失只记 NA，不影响其余**。

### 为什么要立这条方向（历史教训）

改造前 mock 里写死了 `from mock_validate import order_ok`，包一改名（`mock_validate` →
`hardening`）导入就失败，而失败被 `except (ImportError, AttributeError): pass` 吞掉
⟹ **校验静默失效**：所有「不依赖必须 raise」的测试仍然全绿，只有真跑才暴露。
槽位化之后这种失效模式在结构上不存在 —— mock 不认识任何校验器。

## 3. 三种运行形态（对应项目负责人「加严也能上真机」的要求）

| 形态 | 触发方式 | 观测点 | 结果 |
|---|---|---|---|
| **纯 mock** | 只装仓 A | 不需要 | 加严代码一行都不加载（实测 `hardening` 不在 `sys.modules`） |
| **mock + 加严** | `MOCK_HARDENING=1` + 两仓都在 `sys.path` | 五个全 True，四个槽位全填 | 校验器生效，账本有记录 |
| **真机 / 无 mock** | 只装仓 B（或仓 B + 自己的插桩） | 五个全 False | `install()` 不崩，全部记 NA（**NA ≠ PASS**） |

真机上损失什么（仓 B README 的能力矩阵，摘要）：

| 校验项 | 真机可得性 |
|---|---|
| CV1 内容 / CV2 身份 / CV4b 寻址 / CV7 结构 | ⚠️ 需插桩（`attach_providers(...)` 注册自己的观测点） |
| CV3 事件时序 | ⚠️ 需运行时对象池计数 |
| CV8 offload 换出决策 | ❌ 不可得（无 offload hook） |
| H7 / CV6 HCCL 建销账本 | ✅ 可用（真 HCCL 自带建/销日志） |

## 4. 资产盘点与归属（实测）

| 目录 | 入库体量 | 归属 |
|---|---|---|
| `mock_packages/`（18 包） | 7.0 MB / 134 文件 | 拆：硬件替身+装配 → A；`mock_validate`+注入故障 → B |
| `scripts/` | 1.4 MB / 124 文件 | 拆：`start_*.sh` / `gen_fake_weights.py` / `deploy_mock_container.sh` → A；验收/覆盖/风险/压测脚本 → B |
| `fake_model/`（真 config + tokenizer） | 22 MB / 9 文件 | A（必需） |
| `docs/`（123 篇） | 4.2 MB | 方法资产，留在主仓；仓 B 只带 README + EXTENDING |
| `tb/`（集群历史参数与实测） | 16 MB / 611 文件 | 证据，不外传 |
| `_real_version_patches/` | 4.6 MB / 228 文件 | 反证工具，强版本绑定，不外传 |
| 产物目录（`_c48smg_artifacts` 等） | ~14 MB | 证据/运行产物，不入库（**除 3 个基线 tsv**） |

**基线清单随仓分发**（它们不是运行产物）：`data/risk_registry.tsv`、
`data/bench_manifest.tsv`、`data/scene_profiles.tsv`、`scripts/sentinel_lines.tsv`。

## 5. 关键发现（探索阶段实测，决定方案形态）

1. **`mock_inject` 的名字误导了分类**：`bypass.py` 的 4 项（清 `ASCEND_OPP_PATH`、tbe 编译短路、
   IRQ 短路、假 `npu-smi`）+ g2/g4 是 **mock 能在无 CANN 环境启动的必要条件**，不是加严能力；
   只有 `faults.py` 是故障注入。⟹ 按**行为**分层，不按包名。
2. **加严层的近期依赖是双向的**（7 处反向 import），但全是只读观测 ⟹ 可以槽位化，不改变 mock 语义。
3. **CV7 的采集侧（结构登记器）住在 mock 仓里** ⟹ 等于 mock 仓带着加严代码，必须迁到仓 B。
4. **17 处硬编码绝对路径**（6 文件）⟹ 改 `__file__` / `BASH_SOURCE` 推导，两仓库都能跑。
5. **仓 A 的基线必须取「主仓工作区当前态」而不是历史提交**：主仓有一批未提交的 mock 侧改动
   （KV 半记账、perf 探针、OOB 钩子、side-aware DP），只取提交会让共享仓落后于真实能力。

## 6. 代码改造清单

| 文件 | 动作 |
|---|---|
| `mock_bootstrap/bootstrap.py` | `MOCK_HARDENING` 门控：bypass 无条件 / faults + 校验器默认关 |
| `mock_inject/__init__.py` | 拆 `install_bypass()` / `install_faults()`；`faults` 延迟导入 |
| `sitecustomize.py` | `import hardening`（可缺省）；`_install_kv_geom_probe` → `import hardening.struct_registrar` |
| `mock_torch_npu/npu_runtime.py` | 事件时序观测改走 `mock_hooks.call(...)` |
| `mock_mooncake/fake_engine.py` | CV7 查询改走 `mock_hooks.get(...)` |
| `mock_hooks.py`（新） | 具名槽位表（2 通知 + 2 查询） |
| `mock_backends/`（新） | 八类能力契约 + ascend 参考实现 + `verify` 自检 |
| `start_common.sh` / `start_{prefiller,decoder,unified}.sh` / `ksm_up.sh` | `MOCK_ROOT` 自推导、参数对齐工作区当前态 |
| 仓 B：`hardening/spi.py` / `attach.py` / `struct_registrar.py` | 五观测点抽象 + 探测挂接 + 采集侧迁入 |

## 7. 验证结果

| 门 | 判据 | 实测 |
|---|---|---|
| ① 纯 mock 不加载加严 | `hardening` 不在 `sys.modules` | ✅ |
| ② 仓 A 自测 | `pytest mock_packages/tests/ -q` | ✅ 139 passed, 5 skipped（原 116） |
| ③ 挂上加严层 | 五观测点 + 四槽位全 True | ✅ |
| ④ 无 mock 降级 | `install()` 不崩、全 NA | ✅ |
| ⑤ 仓 B 自测 | `pytest tests/ -q` | ✅ **935 passed / 52 skipped / 0 failed** |
| ⑥ 端到端实例 | 只用仓 A + 外部前置 → `start_unified.sh` → 请求 200 | ✅ **HTTP 200**（prompt 5 / completion 4）；加严档同环境 **HTTP 200** 且五观测点全 True |
| ⑦ PD 分离三进程 | 仓 B 的 `e2e_acceptance.sh`（`MOCK_ROOT` 指仓 A） | ✅ **exit 0**：KV 2 笔==TP=2、L3/L4 零违例、L8b/L9 显式 NA（非静默 PASS） |

**失败归因（避免"拆完就绿"的错觉）**：

- 仓 A 首跑 106 failed：88 依赖真源码归档、18 依赖 B 层脚本 ⟹ 那些测试本就属 B 层，已移出。
- 仓 B 首跑 537 failed：测试路径仍按单仓布局（`parents[2]` 指向错层）、`ValidationError`
  契约变更（加严层不能复用 mock 的异常类）、`_struct_registrar` 迁仓后未重定向。
- 仓 B 二跑 24 failed：真源码/脚本跨仓路径 + **用例级 env 污染**（`MOCK_INJECT_*` 泄漏把
  KV 传输打成 `ret=-1`）⟹ conftest 增加 autouse env 快照/还原（与主仓同口径）。
- 仓 B 三跑 3 failed：拆仓把 `ValidationError` 从「mock 的 re-export」变成「同名不同类」，
  用例只捕获一个 ⟹ 全量跑时**是否收到 hardening 的类取决于用例顺序**（单跑过、合跑挂）；
  `check_sentinel.py` 被指向 mock 仓 `scripts/`。修完 ⟹ **935 passed / 52 skipped / 0 failed**。
- 门⑥ E2E 抓到 3 个 pytest 看不见的缺陷：12 个假 `.so` 没随仓、`pp_int_probe.py` 没随仓
  且哨兵路径硬编码、`MOCK_ROOT` 默认写死容器挂载点（详见 VERIFY.md 门⑥）。

## 8. 接收方前置条件（必须写进共享 README）

1. **vllm-ascend 必须是 0.23**。拦截点绑在具体函数名/调用链上；换版本会"跑起来但拦截静默失效"，
   比跑不起来更危险。
2. **需要真模型目录**：`gen_fake_weights.py --real <path>` 从 safetensors header 只读 shape，
   没有真权重就没有假权重。
3. **ARM64 + Python 3.12**（mock 只做 arm64）。
4. **自带上游源码**：`vllm_src/` / `vllm_ascend_src/`（仓 A 的前置条件；仓 B 的部分用例要读它们，
   缺位时**显式 skip** 而不是伪造 PASS）。
5. **先编 12 个假 `.so`**：`mock_packages/**/*.so` 全被 `.gitignore` 排除，每个目录自带 `build.sh`
   （仓 A 的 README §二 第 5 条有一行 for 循环的命令）。漏编的报错形态是
   `'_C_ascend' object has no attribute 'npu_hc_pre_v2'` → `Engine core initialization failed`，
   日志会先出现「C(host) 未加载，回落 C1」。

## 9. 未做/待办

- 端到端**已完成**（2026-11-16）：unified（PD 合一）与 **PD 分离（P/D/proxy 三进程）**
  都在「仓 A 源码 + 外部前置」布局下实测通过；分离档跑的是仓 B 的 `e2e_acceptance.sh`，
  exit 0（详见 VERIFY.md 门⑥/门⑦）。
- 主仓回填：本方案的三处改造（bootstrap 门控 / mock_inject 拆分 / 槽位化）目前只落在仓 A，
  主仓 `mock_910b/` 仍是老形态（仍是单仓、`mock_validate` 在 `mock_packages/` 下）。
  回填会把主仓现有 1136 项测试的行为前提（默认装校验器）改掉，需连带迁移测试，未自动做。
- **共享渠道**：两仓可作为顶层目录 `mock-runtime/` + `mock-hardening/` 放在同一个私有仓库中；同步时只推最终树、不带历史（历史中含内部证据）。
- **方法总结随仓（2026-11-16 补）**：仓 B 新增 `docs/` 三篇 ——
  `00_SUMMARY_INDEX.md`（总结清单 + 按任务选文档）、`01_GENERALIZATION.md`（四类资产分类法 /
  五步泛化 / 判据三条硬约束 / 五类元方法 / 反模式）、`02_PLAYBOOKS.md`（A 新代码与切分支 /
  B 换版本 / C 新模型 / D 接新库 / E 新硬件后端 / F 覆盖迭代 / G 排障 / H 通用收尾）。
  **只沉淀方法，不带内部证据、拓扑、账号**；主仓长文（50-75/76/77/79/80/28/32）仍留主仓，
  仓 B 按编号索引。推送提交 `bdc5406`、`eec0ca1`；同时修掉仓 B README §五「引用 `docs/` 但目录为空」的悬空引用。
- **方法长文随仓（2026-11-16 追加）**：8 篇（50-75/76/77/79/80/81/28/32）**去敏后**复制到仓 B
  `docs/reference/`（另有该目录 README 说明去敏规则与清单），提交 `1a60323`。去敏移除内部 IP /
  主机名 / 绝对路径 / 账号 / 内部消息与工单关联 / 内部角色称谓；保留方法、判据、上游 commit 与
  公开源码行号。**证据类（`tb/`、反证补丁、覆盖/长稳产物）仍不随仓**。权威版本仍在主仓，
  两边不一致以主仓为准；泄漏扫描 0 命中。
- 仓 B 的 `scripts/bench_mock.sh` / `_bench_run_mixed.sh` / `fetch_p2a_mini.py` 仍按单仓布局
  引用 `../mock_packages/bench/...`，两仓布局下需用 `MOCK_PACKAGES`/`MOCK_RUNTIME_ROOT` 指定；
  属已知限制，未在本轮半修。

## 10. 与 50-74 的分工

| 文档 | 管什么 |
|---|---|
| `50-74_mock_repo_split.md` | subtree split 的**技术可行性**（能否切、多快、原仓是否受影响） |
| **50-81（本文）** | **分层边界 + 依赖方向 + 扩展契约 + 三态验证** |
| `50-76` / `50-77` | 换版本/换模型时的迁移规则与执行清单 |

