# 166-R9 · engine → consumer 配置交接：容量账本不是形式无关的（CONFIRMED L2）

> 目标：166 基线（vllm 0.25.1 / vllm-ascend 0.19.1rc2），真实 `vllm serve` + OpenAI
> `/v1/completions`，CPU-only mock。
> 结论：**CONFIRMED（L2，配置账本级）**。生产者的 raw wrapper 形式给出
> **15,713 tokens / 7.6727×**；消费者的扁平 spec 形式给出 **1,942 tokens / 0.9485×**
> （`/metrics` 与 ready 配置对外可见），**同一几何、同一进程、8.09× 不一致**。
> 请求路径没有因该接缝报错（原审计对“消费路径成功”的判断成立）；本用例新增的证据是
> **账本不是形式无关**：扁平化后 `kv_cache_size_tokens` 违反 `vllm/config/cache.py`
> 文档的 group-aware 契约。

## 1. 环境指纹

```
img=sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3 (sha256:08278eb1f656…)
vllm=0.25.1  vllm-ascend=0.19.1rc2  torch=2.10.0+cpu  torch_npu=mock
tp=1  eager  CPU-only(--network none)  MOCK_NPU_MEM_GB=16  MAX_MODEL_LEN=2048
num_gpu_blocks=10573  groups=6(G0/G4 raw wrapper 混 4160B+32768B layer pages; flat 取 4160)
block_sizes=[32,32,32,32,2,8]  offload=2GiB  control: offload=None
```

## 2. 进入条件（可判定谓词）

1. 混合模型存在 **`UniformTypeKVCacheSpecs` 包装组**，且该组内 layer page size 不唯一
   （本几何：G0 42 层 = 21×4160B + 21×32768B，wrapper 合计 775,488B）；来源＝模型/部署几何。
2. 调度侧配置由 `generate_scheduler_kv_cache_config()` 生成 —— 它把每个包装组扁平化为
   `next(iter(kv_cache_specs.values()))`（**任意一个叶子层**）；来源＝代码路径（stock）。
3. 容量消费者 `get_max_concurrency_for_kv_cache_config()` 用 `groups[0].kv_cache_spec`
   的 `page_size_bytes` 作每块每层内存代理；来源＝代码路径（stock）。
4. 因此只要 dict 首叶不是“代表页”，同一批块会算出不同容量；来源＝前三条的组合。

## 3. 源码锚点（主代理亲验，vllm 0.25.1）

| 位置 | 事实 |
|---|---|
| `vllm/v1/core/kv_cache_utils.py:1763-1779` | `UniformTypeKVCacheSpecs` → `next(iter(kv_cache_specs.values()))`（保留 `layer_names`，只换 spec） |
| `vllm/v1/core/kv_cache_utils.py:927-931` | `memory_per_block = kv_cache_groups[0].kv_cache_spec.page_size_bytes * num_layer_per_group` |
| `vllm/v1/core/kv_cache_utils.py:2142-2148` | raw wrapper 路径的日志：`GPU KV cache size: N tokens` / `Maximum concurrency …: X×` |
| `vllm/v1/engine/core.py:305,312-316` | 先 `generate_scheduler_kv_cache_config()` 扁平化，再在扁平配置上算容量并写入 `cache_config` |
| `vllm/config/cache.py:157-159` | 字段文档明确为 **group-aware**（“`num_gpu_blocks * block_size` can be wrong for hybrid models”） |

## 4. 读数（同一几何：num_blocks=10573，44 个 KV tensor，6 组）

| iter | 单变量 | raw（生产者形式） | flat（消费者形式，`/metrics`） | HTTP |
|---|---|---|---|---|
| I1R | **全程 STOCK**（无 workaround） | 15,713 tok / 7.6727× | 1,942 tok / 0.948506× | 500（**无关**的 slot-mapping OOB） |
| I2S | offload 开 + 请求路径隔离（`E2E_PROBE=1`） | 同上 | 同上 | **200,200,200** |
| I3 | **控制**：`KV_OFFLOAD_GB=none`（移除 offload） | 同上 | 同上 | 200,200,200 |

- 消费端形态（探测只读包装）：scheduler 端 `n_wrapper_groups=0`（flat）；
  worker 端 `n_wrapper_groups=6`（raw，167 entries / 22 unique tensors）。
- 比值：`7.672714 / 0.948506 = 8.089×`；`1,942 < max_model_len(2,048)`，
  `max_concurrency 0.9485 < 1` —— 即对外声称“装不下一笔满长请求”，而引擎实际在服务。
- 证据：`evidence/{metrics_cache_config_I1R,I2S,I3}.txt`、`serve_capacity_I1R.log`、
  `probe_capacity_I2S.jsonl`、`summary_I*.txt`、`http_I2S.txt`。

## 5. 控制组与区分度

- **I3（移除 offload）**：容量对完全相同 ⇒ 差异来自配置交接，不是 offload connector。
- **I1R（全程 STOCK）**：同一对读数 ⇒ 不是请求路径 workaround 造成的。
- 反向假设：若扁平 spec 与 raw 在容量上等价，I3/I1R 应给出同一数字 —— 实测 8.09×。
- 形式分析：扁平化对 G0 把 775,488B 的组页换成 4,160B 的叶子页（该组 186×），
  净效应 8.09×；若 dict 首叶恰为 32768B 叶子，同一公式会**高报 ~27×** ⇒ 后果方向由
  dict 顺序决定，不只是数值大小。

## 6. 影响与归属

- **影响面：配置账本 / 可观测性（L2）**。`/metrics vllm:cache_config_info` 与启动/就绪
  响应里对用户暴露的 `kv_cache_size_tokens` / `kv_cache_max_concurrency` 失真 8.09×，
  且违反字段的 group-aware 文档契约。容量规划、告警阈值、自动扩缩容读这两个值都会偏。
- **不声称**：请求失败、内容错误、调度错误。本用例无此类证据（短 completion 为限时；
  非平凡请求被无关的 slot-mapping OOB 500，已隔离）。
- **归属判定（主代理）**：扁平化与容量公式都在 **vllm** 侧（stock 代码）；包装组内
  page 不唯一来自 vllm-ascend 的 `UniformTypeKVCacheSpecs`。缺陷成立点是
  “容量消费者对任意叶子 spec 计算”；修法在 vllm（用 raw wrapper 或 group-aware 扁平化），
  不需要改 vllm-ascend 的分组。

## 7. 旁证（本用例附带，未升级为本 finding）

- offload 两端 CPU 块数不一致：scheduler `num_cpu_blocks=2643` vs worker `17876`
  （tensor-entry vs unique-view 记账），与 spec 形式无关，另案登记。

## 8. 边界与保真度

- `E2E_PROBE=1` 只影响**请求路径**（绕过无关的 stock slot-mapping OOB），不触碰
  `kv_cache_utils` 与 `EngineCore._initialize_kv_caches`；I1R 全程 STOCK 复现容量对。
  该 OOB 已作为**独立上游缺陷**归档在 `mock_910b/docs/50-16` §2 / S12（长 prompt 或长输出
  跨 `block_size(32)` 第二块边界），不属本 finding，也不影响本用例的启动期读数。
- 容量数字为降尺度配置（16GB 水位 / 2GiB offload / MML=2048）；**比值由几何决定**，
  与水位/长度无关（两形式同乘 `max_model_len`）。
- L2 而非 L3：没有内容级后果；也没有请求错误归因于该接缝。

## 9. 来源与复核

- 设计者：干净上下文子代理（只给 playbook + e2e 资产 + 一句线索）。
  任务书与报告：`evidence/R9_heldout.md`、`evidence/ITERATIONS_heldout.md`。
- 主代理独立复核：`/metrics` 三份、serve 日志 2 行、三处源码锚点、HTTP 三笔 200、
  白名单合规（无 `audit-runs/`、无 `report_*.md` 读取）。

## 10. 复跑

```bash
# 默认 I2S（offload 开、3 笔 HTTP、flat 指标）；I1R=全 STOCK；I3=控制
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r9 \
  bash e2e/cases/166_v7.2/166-r9-config-handoff/run.sh I2S
```

前置：166 镜像 + `/vllm-workspace` 只读源码 + mock 运行时（`MOCK_PKG`）+ 模型目录；
`run.sh` 自动调用 `harness_r9/scripts/prepare_all.sh` 构建 fake `.so`
（`E2E_SKIP_PREPARE=1` 可跳过）。
