# C48-001 E2E 可行性说明（w3）

## 1. 运行时与指纹

| 项 | 值 |
|---|---|
| 运行机 | `199`（`ssh -p 19922 root@127.0.0.1`，BMS-260824-002） |
| 镜像 | `sangfor-vllm-ascend-glm5.2:v0.23.1` |
| 镜像 id | `sha256:6993d693d040b62b877dc02a6817ed59102bc40a018c6f35634a395254411846` |
| vllm | `0.23.0+empty`（镜像安装版；源码用 `/home/mock_910b/vllm_src`） |
| vllm-ascend | `0.23.0`（源码用 `/home/mock_910b/vllm_ascend_src`） |
| 缺陷锚点 | `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py:850-874`（`start_load_kv`） |
| 容器 | 每次 `docker run --rm --network none`，CPU-only，不用 NPU，不碰任何既有容器 |

## 2. 用了哪套 mock / 启动方式

- mock 运行时：`/root/c48_audit/rsi-mock/mock-runtime`（工具仓）+ `/root/c48_audit/rsi-mock/mock-hardening`（加严层）
- 目标仓库：`/home/mock_910b`（`vllm_src` / `vllm_ascend_src` / `fake_weights` / `mock_packages`）
- 本次把 **mock_packages + scripts 复制**到 `/root/c48_e2e_w3/` 后打补丁，镜像内源码 **0 修改**；
  `/home/mock_910b` 以只读方式挂到容器同名路径，供 `vllm_src`/`fake_weights` 软链解析。
- 启动：直接复用 `start_prefiller.sh`（`vllm serve` + `MOCK_KV_CONNECTOR=c48smg`），
  即真实的 EngineCore / Scheduler / KVPoolWorker 入口，不是直接调缺陷函数。

## 3. GLM 实际 KV group 数（第一件事）

**结论：1 组。本部署的“多组分支”结构不可达。**

证据 1（历史真跑日志，GLM 生产同款 c48smg P 进程）：

```
/home/mock_910b/_longrun_smoke/p.log
(Worker_DP1_PP3_TP0_EP2 pid=63145) INFO ... [pool_worker.py:165]
use_hybrid: False, use_mamba: False, num_kv_cache_groups: 1,
hash_block_size: 128, lcm_block_size: 128
```

证据 2：本轮 w3 的 GLM 控制组真跑，P 进程同样的 `pool_worker.py:165` 行
（见 `logs/glm_control/groups.log` 与 `logs/glm_control/p.log`），
`num_kv_cache_groups=1`。

原因（真源码）：GLM-5.2 是 `glm_moe_dsa`，KV spec 全部落在
`UniformTypeKVCacheSpecs`（同一类型、同一 token 槽数），
`vllm/v1/core/kv_cache_utils.py` 的 `get_kv_cache_config` 走
`group_and_unify(...) -> one group` 分支；不是 hybrid 多页大小族。

⇒ 按任务要求：**GLM 本部署该分支不可达，必须明确记录**；
随后用同镜像内可运行的多组配置 **DSV4（`deepseek_v4`）** 触发同一代码路径，
报告中标注 **“模型替换，代码路径一致”**。

## 4. 多组替换：DSV4

- 假权重：`/home/mock_910b/fake_weights/dsv4-w8a8`
- 期望组数：6（`block_sizes=[32,32,32,32,2,8]`，真实几何）
- 同样走 `MOCK_KV_CONNECTOR=c48smg`（`MultiConnector{MooncakeConnectorV1 + AscendStoreConnector}`）
- 同样走 `pool_worker.py:850-874` 的 `len(request.block_ids_by_group) > 1` 分支
- 实测组数以本轮 `logs/dsv4_multi/groups.log` 为准

## 5. 失败如何“经生产入口制造”

不注入 `pool_worker`。注入点在最底层 **AscendStore 叶子（Mooncake store）**：

- `mock_mooncake/store.py` 增加 `MOCK_C48_STORE_FAIL_GROUPS`：
  - `batch_is_exist` **不变**（元数据仍说块存在，这正是“存在但读失败/缺块”的形态）
  - `batch_get_into_multi_buffers` / `batch_get_into_layers` / `batch_copy`
    对指定 `@group:N@` 的 key 返回 `-1`，并把这些 key 从 store 摘除（一次失败后
    元数据也置为缺失，模拟坏块被剔除，避免控制组无限重试）
- 调用链仍为真源码：`KVPoolWorker.start_load_kv -> MooncakeBackend.get ->
  MooncakeDistributedStore.batch_get_into_multi_buffers`（叶子返回失败）

## 6. 如何保证“真的会走 load 分支”

- `MOCK_ENABLE_PREFIX_CACHING=0`：本地 HBM prefix cache 不命中，
  `num_computed_tokens=0`；但 `kv_connector is not None` 时 vLLM 仍计算
  `request.block_hashes`（`vllm/v1/engine/core.py:200-225`），
  AscendStore lookup 仍能基于 hash 命中。
- 两个请求同一 prompt：
  1. seed：prefill 后 `AscendStoreConnector consumer_is_to_put=True` 把 KV 写进 store
  2. probe：lookup 命中 → `can_load=True` → `start_load_kv` 读叶子 → 指定组返回失败

## 7. 与生产 1:1 的偏差（都记在 C48-001.md）

| 项 | 生产 | 本 E2E | 是否影响缺陷路径 |
|---|---|---|---|
| 模型 | GLM-5.2（1 组） | 控制组 GLM；触发组 DSV4（6 组） | 触发组是**模型替换**，缺陷分支一致 |
| TP/PP | 4P4D，TP=2，PP=4 | TP=1，PP=1 | 否（分支判据只看 `block_ids_by_group` 长度） |
| FlashComm v1 | 开 | 关（TP=1 前置断言） | 否（通信优化，不碰 store load） |
| 其他 | 4P4D、proxy | 单 P、直连 HTTP | 否（驱动仍走 `vllm serve` + HTTP） |

## 8. 插桩标记

- 镜像内 vllm / vllm-ascend 源码：**STOCK**（未改）
- mock 运行时副本：**INSTRUMENTED**（store 叶子失败开关 + `c48_probe` 只读包装）
- 只读插桩：
  - 包 `KVPoolWorker.start_load_kv`，打印 `request.block_ids_by_group` 组数/长度、
    `_invalid_block_ids` 进入/退出值
  - 包 `get_block_ids_with_load_errors`、模块级 `record_failed_blocks`
  - `hardening` CV9 hook 记录 store 失败/消费/重算事件（`MOCK_ASCEND_STORE_FAIL_LEDGER`）
