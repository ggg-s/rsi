# FIDELITY — mock-0.25.1 E2E 适配与保真度账本

> 目的：逐条列清本轮 E2E 相对“生产 166 + 真 910B”的每一处替换/降级/补丁，并标注
> **叶子/配置（可接受）** vs **业务源码（禁止，本轮未发生）**。
> 本轮对 `/pkg` 与 `/vllm-workspace` 均为只读；`vllm/v1/simple_kv_offload/*` 全程 **stock 未改**。

## 0. 硬不变量

| 项 | 状态 |
|---|---|
| `/vllm-workspace`（vllm、vllm-ascend 源码） | 只读挂载，**未修改** |
| `/pkg`（C(host) 库） | 只读挂载，**未修改** |
| `/model`（权重目录） | 只读挂载，**未修改** |
| 被测 `vllm/v1/simple_kv_offload/manager.py` | **stock**，无任何 monkeypatch（除 R1 控制组的“消费端副本”对照，显式标注） |
| 所有探针 | `mock_patch/e2e_probe.py`（sitecustomize 注入），**只读包装**（记录入参/返回，不改返回值） |
| 容器 | `docker run --rm --network none`，无 NPU 设备，无 apt/pip |

## 1. 镜像 / 运行时指纹

- image: `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3`
- image_id: `sha256:08278eb1f656d6d052d1f8584a8ef9fa58c55558847d8d2a88595a00aa273b91`
- vllm: `0.25.1`（clean source，`/vllm-workspace/vllm`）
- vllm-ascend: `0.19.1rc2.dev1265+g50e0ce608`（clean source，`/vllm-workspace/vllm-ascend`）
- torch: `2.10.0+cpu`；torch_npu: **mock**；CANN: `9.0.1`（仅库，不加载真 NPU）
- 运行形态：`vllm serve` + HTTP `/v1/completions`（OpenAI 兼容），`--network none`

## 2. mock 运行时适配（全部为 **叶子/配置**，不碰业务逻辑）

| # | 适配 | 作用 | 位置 | 归类 |
|---|---|---|---|---|
| A1 | `mock_bootstrap.install`（`MOCK_AUTOLOAD=1` + sitecustomize） | 注入 `mock_torch_npu`、假 `libtorch_npu.so`/`libascendcl.so`/`libcust_opapi.so`（2342 aclnn stub）、C1 45-op 注册 | `mock_patch/sitecustomize.py` | 叶子（硬件接口层） |
| A2 | C(host) `libvllm_ascend_C.so`（由 clean csrc 编译） | 补齐 C1 未注册的 host-check op（如 `npu_hc_pre_v2`），使 `torch.ops._C_ascend.*` 可调用 | `/work/mock_patch/` | 叶子（硬件接口桥接 .so） |
| A3 | 假 OPP vendor 树 + `ASCEND_CUSTOM_OPP_PATH` 重写/锁定 | 阻止 aclnn 落到 CANN 真核（`rtGetAiCoreCount` 失败）；锁定后不再被子进程覆盖 | `mock_patch/sitecustomize.py` | 叶子（运行时环境） |
| A4 | triton ascend 驱动 `torch_npu.__file__` 修正 | `triton/backends/ascend/driver.py` 需要真实模块路径 | `mock_patch/sitecustomize.py` | 叶子（运行时环境） |
| A5 | `vllm_ascend._build_info` 预置 stub | 避免 mock 安装前 import vllm_ascend/torch_npu | `mock_patch/sitecustomize.py` | 叶子（运行时环境） |
| A6 | `VLLM_VERSION=0.25.1` 环境变量 | 供 `vllm_version_is("0.25.1")` 走对应兼容分支 | `scripts/ctr_env.sh` | 配置 |
| A7 | `MOCK_FAST_WEIGHT_LOAD=1` | 只短路权重加载 `copy_`，shape/dtype/调用次数不变；**KV cache 不受影响** | `scripts/ctr_env.sh` | 配置（权重） |

## 3. 行为相关补丁（叶子，已逐项标注）

| # | 补丁 | 为什么需要 | 影响面 | 归类 |
|---|---|---|---|---|
| B1 | `_patch_slot_mapping`：仅在 `compute_slot_mapping` 调用期间临时把 `BlockTable.block_size *= compress_ratio` | 规避一个 **与本任务无关** 的 stock slot-mapping 越界（ratio-128 组 `IndexError: index 8 out of bounds`），否则请求根本无法进入 offload 路径 | 只改 slot-mapping 的地址推导；**不碰** offload manager 的块 id / `num_stored_blocks` / 游标 | 叶子（地址推导） |
| B2 | `_patch_offload_worker`：generic worker 的 list→tensor 解包 | 通用 worker 断言 `isinstance(layer_kv_cache, Tensor)`；simple connector 下不会走到，属兜底 | 无（未被 simple 路径调用） | 叶子 |

> B1 是本轮唯一“若不补丁就无法跑”的行为补丁；R2/R3 的账本读数（`new_store`/`late_hashable_skipped`/`store_complete`）与 B1 无关，已复核。

## 4. 启动配置降级（相对生产，均为 **配置**）

| 项 | 生产（166 `start_vllm.sh`） | 本轮 E2E | 理由 |
|---|---|---|---|
| 并行 | DP2 / TP4 多进程 | **TP=1 单进程** | mock 单卡，多进程无增益；P/D 分离不在本轮判据 |
| 投机解码 | dspark | 关闭 | 与三缺陷无关 |
| 编译 | `--compilation-config FULL_DECODE_ONLY` | `--enforce-eager` | mock 无 graph 编译 |
| block-size | 32 | 32（**一致**） | 判据依赖 |
| max-model-len | 133120 | 2048（R2/R3）/ 9216（R1） | 缩短步进时间 |
| max-num-batched-tokens | 8192 | 2048 / 8192 | 同上 |
| prefix caching | 开 | 开（**一致**，R1 方案 B 例外见 §6） | 判据依赖 |
| `--kv-offloading-size` | 192 (GiB) | **2 (GiB)** | CPU-only mock；2 GiB 已给 17876 CPU blocks，足以观测 store 账本 |
| `--kv-offloading-backend` | native | native（一致） | — |
| `VLLM_USE_SIMPLE_KV_OFFLOAD` | 1 | 1（一致） | — |
| 显存水位 | 真 64–280 GiB | `MOCK_NPU_MEM_GB=16`（逻辑水位，16 GiB，GPU KV≈15713 tokens） | 纯记账，非物理 |

> 结论：**几何（6 组 block_size/compress_ratio）与生产一致**；降级仅限并行度、编译、长度、offload 容量。

## 5. 几何（实测，用于判据）

组 `[block_size, compress_ratio, 逻辑页]`：
G0 `[32,4,128]`、G1 `[32,128,4096]`（`AscendMLAAttentionSpec`，来自 indexer cache）；
G2/G3 `[32,1,32]`（`AscendSlidingWindowMLASpec`，SWA）；G4 `[2,1,2]`、G5 `[8,1,8]`（compressor state）。
`scheduler_block_size=32`，`hash_block_size=2`。

## 6. 第二轮 R1 专用实验旋钮（`scripts/start_server.sh` 传入）

| 旋钮 | 默认 | 作用 | 归类 |
|---|---|---|---|
| `E2E_FORCE_HIT=<N>` | 0 | 对“已有 GPU 前缀（`num_computed>0`）且真实 hit=0”的请求，注入正的 `num_external_tokens=N`；按**每组真实逻辑页**提供块数（`N/(block_size*compress_ratio)`），并按真实命中契约返回 `(N, is_async=True)`。用于在 stock 消费端上复现 R1。**不是真实 CPU 命中** | 注入（实验用，生产不设） |
| `E2E_CONSUMER_RATIOAWARE=1` | 0 | **控制组**：用 `inspect.getsource` 复制 `update_state_after_alloc`，仅把两处 `g_block_size` 乘上 `compress_ratio`，其余 stock。用于证明“同一 hit 在 ratio-aware 消费端不越界” | 控制副本补丁 |
| `E2E_HASHGRAN_DIAG=1` | 0 | 只读诊断：在 CPU 协调器上以 `block_pool.hash_block_size` 重算一次逐组 hit（本环境重入调用报 `TypeError`，未定论） | 诊断（只读） |
| `E2E_HASHGRAN_FIX=1` | 0 | 让 Ascend compressed manager 使用 `block_pool.hash_block_size`（而非 `spec.block_size`） | 兼容叶开关 |
| `NO_PREFIX_CACHE=1` | 0 | 切到 `--no-enable-prefix-caching`（R1 方案 B）。**实测**：connector 打印 `Detected prefix caching disabled, disabling CPU offload since it requires prefix caching.`，offload 不构造，无法开窗 | 配置（实测不可行） |

> R1 的注入只替代“生产者”（`get_num_new_matched_tokens` 的返回值），**消费端 `update_state_after_alloc` 仍是 stock**；控制组用副本补丁做对照。详见 `R1.md` 第二段。

## 7. 未修改清单（可审计）

- 未修改 `/vllm-workspace/vllm/**`、`/vllm-workspace/vllm-ascend/**`、`/pkg/**`、`/model/**`。
- 未使用 `apt`/`pip`。
- 未使用任何真 NPU（容器无 `/dev/davinci*`，`--network none`）。
- 未停止/重启 199/166 上他人既有服务；本轮自建容器统一名 `e2e_srv`（port 18080），跑完 `stop_server.sh` 清理。
