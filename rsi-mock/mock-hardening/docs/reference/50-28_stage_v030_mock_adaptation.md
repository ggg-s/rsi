> **去敏参考副本**：本文与方法相关的结论保持原样；内部的地址、账号、绝对路径、
> 工单关联已移除。权威版本是内部主仓中的同名文档（编号不变）。

# 50-28 v0.30 mock 适配归档（主线换到 v0.30 源码后的适配 + regress E2E PASS）

> **任务**：把 mock 从 v0.23 源码基线换到 **v0.30 主线源码**后，钉死并修复所有 mock 侧断裂点，
> 跑通 `regress` 档 E2E（从"卡死 FAIL"变 **PASS**），并归档**面向未来**的结构性适配手段。
> **状态**：已实装 + 容器内真跑验证（2026-10-10 ~ 2026-10-12）。
> **上游**：`docs/50-21`（四档真跑）/ `docs/50-26`（校验对象修正）/ `docs/50-27`（L6 接线）/
> `docs/bugs/UP-001`（越界缺陷跨版本跟踪）。
> **下游**：本文件是 v0.30 适配的**唯一归档入口**；后续 vllm 再升级时按本文 §6 的"面向未来"清单复核。

---

## 1. 背景：为什么要做 v0.30 适配

项目负责人指令（2026-10-10 前后）：**mock 要跟上 vllm 主线版本**——"后续还可能更新 vllm，以及我可能也基于
vllm 进行补丁开发，需要有根本的机制去解决"（）。

mock 原先的源码基线是 **v0.23.0**（`quay.io/ascend/vllm-ascend:v0.23.0` 容器镜像内）。
把容器内 `vllm/` + `vllm_ascend/` 换成 **v0.30** 后，出现一串此前不存在的断裂点：
新增/改名的 aclnn 算子、新引入的 NPU 依赖库（`memfabric` / `fla_npu`）、
新的权重物化形态（`device_loading_context` 的 `empty_like+copy_`）等。

★**这与"层 1/2/3 根治"是同一件事的两面**：层 1/2/3（见 §4）解决的是"**已在 mock 覆盖面内的
形态在 vllm 升级后改头换面**"；本文的 B8~B19 适配解决的是"**vllm 升级引入了 mock 从未见过的
新接口/新依赖**"。两者合起来才构成完整的"抗升级"能力。

---

## 2. 断裂点全清单（B 标记）

> 命名沿用项目既有约定（B 前缀 = "mock 适配点"，编号全局唯一不重复）。
> 每项标出：**症状**（不修会怎样）/ **根因**（v0.30 改了什么）/ **修法**（mock 侧最小改动）。

### B8 — dtype 常量缺失（`torch_npu` shim）

- **症状**：`AttributeError: module 'torch_npu' has no attribute 'bfloat16'` 等。
- **根因**：v0.30 的 `vllm_ascend` 在更多位置直接引用 `torch_npu.<dtype>` 常量。
- **修法**：`fake_libtorch_npu/fake_torch_npu_shim.c` 补齐 dtype 常量导出。

### B9b — `fla_npu` 模块缺失（FLA 算子）

- **症状**：`ModuleNotFoundError: No module named 'fla_npu'`（v0.30 引入 FLA fast-linear-attention 依赖）。
- **根因**：v0.30 新增对 `fla_npu`（如 `chunk_gated_delta_rule` 等）的 import。
- **修法**：新建 `mock_packages/mock_fla_npu/__init__.py`（`sys.modules` 替身）。★**替身只提供
  符号以让 import 通过；数值无语义**（对齐项目负责人"权重不真申请、数值不关心"裁定）。

### B11 — `vllm_ascend_C` 扩展模块 import 形态变化

- **症状**：`ImportError` / `_OpNamespace` 取不到 op。
- **根因**：v0.30 的扩展模块装载路径/名字与 v0.23 不同。
- **修法**：新建 `mock_packages/mock_vllm_ascend_ext/__init__.py`。**★真正的 op 实现靠
  `vllm_ascend_C_meta` 编出的真 `.so`**（见 B14/B19），本模块只是 import 形态适配。

### B13 — `*_like` 家族张量工厂

- **症状**：`*_like` 造出的张量在 mock 下真分配（应短路）。
- **根因**：v0.30 权重路径新增 `empty_like` 等 `*_like` 形态（v0.23 走 `empty`）。
- **修法**：`weight_fastload._install_empty_like_patch`（层 1 覆盖面扩展到 `*_like`）。

### B14 — `aclnnRmsNormCast` 缺失（**已降级为历史锚点**）

- **症状**：`RuntimeError: aclnnRmsNormCast ... not in libopapi.so`。
- **根因**：v0.30 `csrc/moe/rms_norm_cast/rms_norm_cast_torch_adpt.h:21`
  `EXEC_NPU_CMD(aclnnRmsNormCast, ...)`，而 v0.23 时代的真 `libopapi.so` 不含该符号。
- **修法**：初版把它**手抄进 `required` 清单**。
- ★★**教训（本文最重要的一条）**：手抄清单**必然遗漏**——B14 只补了 `aclnnRmsNormCast` 一个，
  而 v0.30 的 `EXEC_NPU_CMD` 目标里**共 26 个**不在真库中（`comm -23` 实测），
  regress 卡在 `aclnnVllmAscendQuantLightningIndexerV2Metadata` 正是漏网之一。
  ⟹ **这就是 B19 的起因**：把手抄清单换成**结构性自动扫描**。

### B17 — `memfabric_hybrid` shim

- **症状**：`ModuleNotFoundError`/`ImportError`（v0.30 新增 memfabric 依赖）。
- **根因**：v0.30 引入 `memfabric`（内存矩阵/hybrid 通路）。
- **修法**：新建 `mock_packages/mock_memfabric/__init__.py`。

### B18 — `libopapi_transformer.so` 缺失（**★高危：静默硬崩**）

- **症状**：容器内 `KVCacheSendingThread.start()` 的 `pthread_create` 触发
  `dl-tls.c:618` 断言硬崩（`Inconsistency detected by ld.so`）。
- **根因（链条较长，必须完整理解）**：
  1. `EXEC_NPU_CMD`（`op_api_common.h:705`）经 `GetOpApiFuncAddr`（`:308-311`）**优先** dlopen
     `libopapi_transformer.so`（`GetTransformerOpApiLibName` `:261`），其次才回落 `libopapi.so`。
  2. v0.30 的 P 侧某些 `_C_ascend` op 会走到这一步。
  3. 真 `libopapi_transformer.so`（`/usr/local/Ascend/cann-9.1.0/lib64/`）NEEDED 真 CANN 的
     `libnnopbase.so`，后者要 38+ 个 `acl*` 符号而我们的 fake `libascendcl` 只导出 8 个
     ⟹ **fatal symbol lookup error**（`aclmdlRICaptureGetInfo`）。
  4. dlopen 失败 ⟹ glibc 回滚 `dlclose` ⟹ **TLS slotinfo 作废** ⟹ 随后任何 `pthread_create`
     触发 `dl-tls.c:618` 断言硬崩。
- **修法**：`build.sh` 补编一个假 `libopapi_transformer.so`（内容同 `libopapi.so`，**空依赖**）。
  这样 transformer 那步 dlopen 命中我们的假库、无真 CANN NEEDED；其 `dlsym` 命中与否都安全
  （未命中则自然回落 `libopapi.so`，两者同内容等价）。
- ★**为什么值得单列**：症状（TLS 断言崩）与根因（缺一个 transformer 假库）**距离极远**，
  纯看崩溃栈完全无法定位；必须读 `op_api_common.h` 的 `GetOpApiFuncAddr` 链路才能钉死。

### B19 — 自动扫描 `EXEC_NPU_CMD` 目标符号（**★本文核心，结构性修复**）

- **症状**：regress 卡死/崩溃在 `RuntimeError: aclnnVllmAscendQuantLightningIndexerV2Metadata not in libopapi.so`。
- **根因**：假 opapi 的符号源来自**真库 `.dynsym`**（v0.23 时代），**不含 v0.30 新增/改名**的
  aclnn 算子；而 `EXEC_NPU_CMD` 在运行期用 `GetOpApiFuncAddr(#aclnn_api)` 查符号，**查不到即
  TORCH_CHECK 失败**。
- **修法（结构性，替代手抄清单）**：
  - `gen_fake_opapi.py` 新增 `_csrc_exec_symbols(csrc_root)`：**rglob 扫 `csrc/` 源码**里全部
    `EXEC_NPU_CMD(<sym>)` / `EXEC_OPAPI_CMD(<sym>)` 的**目标名**，凡真库没有的**自动补入**假库
    （★含其 `GetWorkspaceSize` 兄弟符号，因 `EXEC_NPU_CMD` 两个符号都取）。
  - `build.sh` 新增 `CSRC_ROOT="${MOCK_VLLM_ASCEND_SRC:-/vllm-workspace/vllm-ascend}/csrc"`，
    作为生成器第 4 参数传入。
  - **实测效果**：无 csrc 参数 ⟹ 2509 符号（**0 个** metadata 符号）；带 csrc 参数 ⟹ 2579 符号
    （**2 个** metadata 符号，即 `aclnnVllmAscendQuantLightningIndexerV2Metadata` 及其
    `GetWorkspaceSize`）。
- ★**为什么是结构性修复**（对齐 内部工程规范「禁止硬编码名字清单式的硬件拦截」）：
  面向未来——vllm 升级新增 `EXEC_NPU_CMD` 目标时**自动覆盖**，无需维护名单。
  判据是**结构性入口**（`EXEC_NPU_CMD` 宏是硬件下沉的唯一出入口），不是名字清单。

---

## 3. v0.30 整包替换 + 验证流程

1. **环境准备 + 可还原快照**（任务 <id>）：容器内原 v0.23 源码/库打 tar 归档，记录 md5。
2. **钉死真实断裂点**（<id>）：用 py-spy / 直接崩溃日志逐一定位（§2 的 B8~B19 即产物）。
3. **实装最小适配（双版本兼容）**（<id>）：mock 侧改动**不删旧路径**——v0.23 与 v0.30 都能跑
   （如 `libopapi_transformer.so` 只为 v0.30 存在，v0.23 下不加载亦无害）。
4. **整包替换 + import 冒烟**（<id>）：`vllm/`+`vllm_ascend/` 换 v0.30，`import` 冒烟通过。
5. **重编 C++ 扩展**（本次）：
   - `fake_libopapi/build.sh` ⟹ 假 opapi 三件套（cust / opapi / transformer），2578 符号。
   - `vllm_ascend_C_meta/build.sh` ⟹ `libvllm_ascend_C.so`（双 key 注册 63 op，
     `npu_quant_lightning_indexer_v2_metadata` 在场）。
6. **跑 E2E**：见 §5。

---

## 4. 层 1/2/3 根治机制（与本文配套）

> 详细设计见计划文件 `serialized-discovering-adleman.md`；这里是落地结果索引。

| 层 | 落点 | 手段（★非名字清单） |
|---|---|---|
| **层 1** | `mock_torch_npu/weight_fastload.py` | `copy_` 短路判据 = 「设备语义（mock 下 src/dst 同 CPU）+ 权重张量谓词」；**帧名清单降为兜底层**（含 v0.30 新增 `device_loading_context`）；工厂族超 64 MiB 才短路 |
| **层 2** | `mock_torch_npu/vllm_custom_ops.py` | 白名单改 `kwargs.get("fake_impl") is not None or op_name in _TENSOR_OPS` ⟹ **凡真源码声明了 `fake_impl` 的算子型 op 自动绑假值**（v0.30 新增算子几乎都带 `fake_impl`） |
| **层 3** | `mock_torch_npu/big_op_watchdog.py`（新建） | 大操作 watchdog：单次 `numel × element_size` 超 `MOCK_BIGOP_THRESH_BYTES`（默认 1 GiB）⟹ 落盘 JSONL 账本（`MOCK_BIGOP_LEDGER`），**不 raise**（观察式） |

**接线**：
- `mock_torch_npu/__init__.py` 装载 `big_op_watchdog.install()`（默认开，阈值可配）。
- `mock_validate/__init__.py` 读 `MOCK_BIGOP_LEDGER`，非空记 observation。
- `scripts/start_common.sh` 导出 `MOCK_BIGOP_THRESH_BYTES` / `MOCK_BIGOP_LEDGER` 默认值。
- `scripts/e2e_acceptance.sh` 加 **L7 门**：账本里 `in_wload_stack=True` 的记录非空 ⟹ FAIL
  （说明层 1/2 漏了一种权重物化形态）。

---

## 5. regress E2E 实测结果（EXIT=0，全门 PASS）

容器 `mock 容器`，`--profile regress`，TP=2：

```
  启动                 PASS  P:19200 D:19201 proxy:19202 全就绪
  L1 功能正确        PASS  completion_tokens=8==max_tokens; finish_reason=length
  L2 调用计数(门①) PASS  KV 传输 2 笔 == TP(2)×请求(1)=2（源码静态推导值）
  L3 契约零违例(门②) PASS  校验器零违例（MOCK_VALIDATE=1）
  L7 大操作watchdog(层3) PASS  超阈大操作 422 次**全在权重加载栈外**（如 KV 真申请）
                            ⟹ 层 1/2 未漏（无新形态权重物化）
  L4 数据正确性     PASS  KV 真搬完成且零内容违例（CV1-内容 hook 在真进程内生效）
E2E 验收：全部项 PASS/NA（无 FAIL）⟹ exit 0
EXIT=0
```

★**L7 判据辨析（关键）**："422 次超阈大操作**全在权重加载栈外**"是 **PASS 的正确形态**，不是缺陷 ——
它证明层 1/2 把**所有**权重物化都拦住了（栈外的 422 次是 KV 真申请等**应当真分配**的操作，
对齐项目负责人"KV cache 真申请"裁定）。**若账本里出现 `in_wload_stack=True` 的记录 ⟹ 层 1/2 漏了 ⟹ FAIL**。

---

## 6. 反证（证明机制有区分度）

### 6.1 B19 结构性扫描反证

| 条件 | 符号数 | metadata 符号 | 结果 |
|---|---|---|---|
| 无 csrc 参数（旧行为） | 2509 | **0** | 引擎会在 EXEC 期 TORCH_CHECK 失败 |
| 带 csrc 参数（B19） | 2579 | **2** | 引擎正常启动 |

⟹ 证明 csrc 扫描**真的承重**（不是"加了但没用"）。

### 6.2 层 1/2/3 反证门（`scripts/cf_layer123.sh`）

**12/12 passed**，6 项 CF（CF-A~CF-F）**全部有区分度**，跑完 md5 精确还原：

- **阈值反证**：`MOCK_BIGOP_THRESH_BYTES=1024` 跑 regress ⟹ L7 门**必 FAIL**（证门有效）。
- **破坏反证**：临时关层 1 ⟹ regress **必回到卡死**（证修复点正确）。
- **KV 不误伤反证**：跑 offload 档 ⟹ KV 内容校验（CV1）**仍 PASS**（证没误伤 KV 真搬）。
- 其余 CF：层 2 `fake_impl` 自动推断、工厂族阈值边界、`in_weight_load_stack` 判据等。

---

## 7. 本机/容器源码分叉说明（★重要，防误判）

**本机 `vllm_ascend_src/csrc/torch_binding.cpp` 与容器内挂载的版本是不同快照**：

| | 本机 | 容器（权威） |
|---|---|---|
| md5 | `7206ea19` | `a78571ca` |
| 大小 | 137594 B | 183329 B |
| 注册的 op 名 | `npu_vllm_quant_lightning_indexer_metadata` | `npu_quant_lightning_indexer_v2_metadata` |

**判据**：**分析/适配容器行为时，以容器内挂载的源码为权威**；本机 `vllm_ascend_src/` 是历史归档
副本（被 `.gitignore:66` 忽略，未入 git）。★**但 B19 的设计本身不依赖此**——它扫的是**任何**
版本的 `EXEC_NPU_CMD` 目标，源码分叉不影响其正确性（只是两侧扫出的符号集会不同，各自匹配各自版本）。

★**反证改真源码后不能用 `git checkout` 还原**（`vllm_src/`/`vllm_ascend_src/` 被 gitignore）：
必须 **md5 记录 + 脚本精确 replace 还原 + 核对 md5**（见 memory `mock_910b_sc6_mtp_coverage`）。

---

## 8. 面向未来：vllm 再升级时的复核清单

新版本 vllm 升级后，按此清单逐项复核（**都不需要新增名字清单**）：

1. **假 opapi 符号覆盖**：`CSRC_ROOT` 是否指向新源码根；跑 `build.sh` 看
   `[gen_fake_opapi] 源码 EXEC_NPU_CMD 目标中真库缺失的 N 个符号` 输出。
2. **层 2 自动推断**：新算子型 op 是否带 `fake_impl`（带 ⟹ 自动覆盖，无需动 `_TENSOR_OPS`）。
3. **层 1 权重物化形态**：跑 E2E，看 **L7 门**账本是否有 `in_wload_stack=True` 记录
   （有 ⟹ 层 1 漏了新形态 ⟹ 扩 `_WEIGHT_LOAD_FRAMES` 兜底或加语义判据）。
4. **新 NPU 依赖模块**：是否出现新的 `import` 失败（`ModuleNotFoundError`）⟹ 加 `sys.modules` 替身。
5. **新假 .so 需求**：`GetOpApiFuncAddr` 的 dlopen 链是否新增库名（如 B18 的 transformer）。
6. **UP-001 版本线**：`docs/bugs/UP-007` 跟踪该越界缺陷在各版本的修复状态。

---

## 8.1 残余路径风险扫描（v0.30 新增 NPU 依赖包，UP-001 之外）

> 背景：regress E2E 只覆盖 DSV4 推理路径；v0.30 引入了若干**其他档位/配置**才触发的
> NPU 第三方包。本节**静态扫**这些包在 mock 下的可达性与护栏，判定是否构成新风险。

**扫描源**：`v0.30` 完整源码副本（`<tmp>/v030_container_src_full`），
grep 全部 `vllm_ascend` 内对第三方 NPU 包的 `import`/`from`，逐个查**门控条件**与**护栏形态**。

| 包 | import 位置 | 层级 | 门控（谁才触发） | 护栏 | mock 下风险 |
|---|---|---|---|---|---|
| `flash_attn_npu_v3` | `attention/fa3_v1.py:2` | **模块级** | `platform.py:254 _validate_fa3_backend`：需 `rl_config.enabled and enable_training_consistency`（**RL 训练**场景） | ✅ **有**：`util.find_spec("flash_attn_npu_v3") is None` ⟹ `raise ValueError`（明确报错，**非裸 import**） | **无**（DSV4 推理非 RL ⟹ 首行返回 False ⟹ 不加载 `fa3_v1`） |
| `ucm` | `ucm_connector/connector.py:6` | **模块级** | `kv_transfer/__init__.py:92` `register_connector("UCMConnector", ...)` —— **只登记字符串**，运行时按需加载 | —（无 try） | **无**（只有 `--kv-transfer-config` 选 `UCMConnector` 才加载；DSV4 用 Mooncake hybrid） |
| `xlite._C` | `xlite/xlite.py:34`、`xlite/utils.py:28` | **模块级** | `platform.py:665 ascend_config.xlite_graph_config.enabled`（默认 **False**） | ❌ **无**（裸 import） | **已知 + 已覆盖**：`g2_bypass` B12 旁路有记录；默认关 ⟹ 不可达 |
| `hixl` | `eplb_communicator.py:49`、`patch_eplb.py:103` | **函数内** | EPLB（专家负载均衡）场景 | ✅ **有**：`try/except ImportError` + `hixl_compat` 回落 | **无**（DSV4 非 EPLB；且函数内 try） |
| `memcache_hybrid` | `ascend_store/backend/memcache_backend.py:236` | **函数内** | `AscendStoreConnector`（Memcache 后端） | ✅ **有**：`try/except ImportError` ⟹ 明确 `ImportError`（非裸崩） | **无**（DSV4 不用 AscendStore/Memcache） |
| `ms_service_metric` | `observability/handlers.py:8`（**模块级**）、`eplb/core/eplb_worker.py:371`（函数内）、`observability/provider.py:10`（函数内惰性） | 混合 | `handlers.py` 的模块级 import 是**死代码路径** | — | **无**：`observability/__init__.py` **只 import `provider`（惰性），不 import `handlers`**；全仓 **0 处** import `observability.handlers`（grep 确认）⟹ `handlers` 不可达 |
| `msprobe` | `worker/model_runner_v1.py:346` | 函数内 | `dump_config_path`（默认 **None**） | ❌ **无**（裸 import） | **已知 + 已覆盖**：`g2_bypass` B14 有记录 |
| `npugraph_ex` / `torchair` | `compilation/compiler_interface.py` | 函数内 | `--compilation-config`（走 compile 后端才触发） | `try/except ImportError` | **已知 + 已覆盖**：`g2_bypass` B6 旁路 |

**结论**：
1. **无新增未覆盖风险**。所有 v0.30 新增 NPU 依赖包，要么有 `try/except`/`find_spec` 护栏（hixl / memcache_hybrid / flash_attn_npu_v3），
   要么门控默认关且不可达（xlite / msprobe / npugraph_ex / torchair），要么是死代码路径（`observability.handlers`）。
2. **已知风险已被 `g2_bypass` 覆盖**（B6 npugraph_ex/torchair / B12 xlite / B14 msprobe/ms_service_metric，
   见 `mock_packages/mock_inject/g2_bypass.py`），形态是"**装好但惰性**"（真包在场不覆盖 + 未调用零记账）。
3. **★方法论**：判"某新包是否构成 mock 风险"的判据 = **① API 层级（模块级/函数内）× ② 门控（谁才触发）× ③ 护栏（有无 try/find_spec）**——
   三者任一为"函数内 / 门控默认关 / 有护栏" ⟹ 不构成风险。这与 §2 的"结构性判据"一脉相承（**不靠穷举包名**）。
4. **面向前方**：vllm 再升级引入新 NPU 包时按本表三要素复核即可，**不需新增包名清单**（新包若裸 import 在可达模块级 ⟹ 跑 E2E 时会直接 `ModuleNotFoundError` 暴露 ⟹ 再按 §8 第 4 项加替身）。

---

## 9. 结论

- **v0.30 适配完成**：B8~B19 全部落地，容器 regress E2E **EXIT=0 全门 PASS**。
- **结构性修复**：B19 把手抄符号清单换成"扫 `EXEC_NPU_CMD` 目标"的结构性来源；
  层 2 把 op 白名单换成"看 `fake_impl`"的结构性判据——**两者都不再依赖维护名字清单**。
- **抗升级能力**：层 1/2/3 + B8~B19 + §8 复核清单，构成"vllm 升级 ⟹ 自动接住或自动发现"的闭环。
- **零回归**：本机全量 **584 passed + 1 skipped**；反证门 `cf_layer123.sh` **12/12**。
