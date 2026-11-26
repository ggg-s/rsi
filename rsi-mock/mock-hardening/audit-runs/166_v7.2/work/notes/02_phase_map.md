# 02 — 固定 10 相位 + 6 跳的真实归属与 CPU-only 可达性（阶段 1，不下缺陷结论）

对象：本部署的 native Simple CPU offload（`VLLM_USE_SIMPLE_KV_OFFLOAD=1` + `--kv-offloading-size 192`）。
调度侧类复用 vLLM（`vllm/v1/simple_kv_offload/manager.py`），worker 侧被 vllm-ascend 换成
`SimpleCPUOffloadNPUWorker` + `NPUDmaCopyBackend`（`vllm_ascend/simple_kv_offload/*`）。
行号均相对 `local_src/vllm` 与 `local_src/vllm-ascend`。

**配置口径（阶段 1 实测确认）**：引擎给 **scheduler/connector** 的是
`generate_scheduler_kv_cache_config([cfg])` 的**扁平化**配置（6 个组，组 spec 为代表 spec），
给 **worker** 的是含 `UniformTypeKVCacheSpecs` 的原始配置（6 组、45 个 KVCacheTensor）。两边的
`num_blocks` 相同；`scheduler_block_size=32 / hash_block_size=2`。夹具必须按此分流构造（见 `work/lib/realenv.py`）。

## A. 10 相位表

| # | 相位 | 真实拥有者（类.方法 @ 文件:行） | 驱动所需公开方法调用序列 | 本 CPU-only 镜像可达性 |
|---|---|---|---|---|
| 1 | admit | `Scheduler.add_request` @ `vllm/v1/core/sched/scheduler.py:791`；请求进入 waiting 后由 `Scheduler.schedule:396` 取用；offload 的“准入提示”落在同函数 `connector.get_num_new_matched_tokens` 调用点 `:739` | （manager 层等价）`mgr.get_num_new_matched_tokens(req, num_computed)` | **部分可达**：manager 方法纯 Python 可达；真 `Scheduler.add_request` 需要 EngineCore/StructuredOutputManager/VllmConfig 装配，本阶段不驱动（阶段 2 若要可再装配） |
| 2 | prefix_lookup | 调度侧 offload：`SimpleCPUOffloadScheduler.get_num_new_matched_tokens` @ `manager.py:245`（内部 `BlockPool.get_cached_block` @ `block_pool.py:199`）；GPU 侧前缀缓存：`KVCacheManager.get_computed_blocks` @ `kv_cache_manager.py:206` → `HybridKVCacheCoordinator.find_longest_cache_hit_per_group` @ `kv_cache_coordinator.py:742` | `mgr.get_num_new_matched_tokens(req, 0)`；GPU 侧 `kvm.get_computed_blocks(req)` | **可达**（纯 CPU；hash 粒度=2，见 01_geometry §4） |
| 3 | scan_and_stage | `SimpleCPUOffloadScheduler.update_state_after_alloc` @ `manager.py:285`（把 load 命中块 stage 进 `_load_states`，登记 ref、查事件游标） | `n, _ = mgr.get_num_new_matched_tokens(req, 0)` → `mgr.update_state_after_alloc(req, KVCacheBlocks(block_ids), num_external_tokens=0)` | **可达**（真实队列/登记表/事件游标全保留） |
| 4 | allocate | 调度侧 CPU 块：`BlockPool.get_new_blocks` @ `block_pool.py:542`（被 manager 的 load/store 路径调用）；GPU 侧：`KVCacheManager.allocate_slots` @ `kv_cache_manager.py:248` → `coordinator.allocate_new_blocks` @ `kv_cache_coordinator.py:233` | （manager 路径）`mgr.update_state_after_alloc(...)` 内部完成；GPU 侧 `kvm.allocate_slots(req, n, new_computed_blocks, num_lookahead_slots)` | **可达**（调度侧纯 CPU；GPU 侧也纯 Python + 真实 BlockPool） |
| 5 | load_submit | `SimpleCPUOffloadScheduler.build_connector_meta` @ `manager.py:408`（产出 `SimpleCPUOffloadMetadata.loads` @ `metadata.py:16`）→ worker `start_load_kv` @ `worker.py:198` → `NPUDmaCopyBackend.launch_copy` @ `simple_kv_offload/copy_backend.py:67`（真线程 + `torch.npu.Stream`） | `mgr.build_connector_meta(SchedulerOutput)` → `wk.bind_connector_metadata(meta)` → `wk.start_load_kv()` | **需换硬件叶子**：device stream/event（`torch.npu.Stream/Event`）+ DMA copy（`npu_mem_ops.copy_blocks` 的 `torch.ops._C_ascend.swap_blocks_batch`）。换后可达 |
| 6 | load_complete | `SimpleCPUOffloadWorker.get_finished` @ `worker.py:207` → `_poll_stream_events` @ `worker.py:299`（`stream.query()/synchronize()`，事件按序决出完成位）→ `build_connector_worker_meta` @ `worker.py:269`；回填 `Scheduler.update_connector_output` @ `scheduler.py:2486` → `SimpleCPUOffloadScheduler.update_connector_output` @ `manager.py:683` | `wk.get_finished(finished_req_ids)` → `meta=wk.build_connector_worker_meta()` → `mgr.update_connector_output(KVConnectorOutput(kv_connector_worker_meta=meta))` | **需换硬件叶子**（同上，stream/event）。换后可达 |
| 7 | compute_step | GPU：`GPUModelRunner.execute_model` @ `vllm/v1/worker/gpu_model_runner.py:4070`；connector 钩子在 `kv_connector_model_runner_mixin.py:95`（`start_load_kv`）、`:71`（`wait_for_save`）；offload 的 eager store 依赖 `Scheduler.update_from_output` @ `scheduler.py:1499` 触发 `mgr.prepare_store_specs` @ `manager.py:462` | （CPU-only 只能驱动钩子）`wk.wait_for_save()`；`mgr.prepare_store_specs(req, num_computed, num_scheduled)`；不跑真前向 | **不可达（真前向）**：需要 NPU 算子/权重/设备内存；本镜像无 davinci。**可替代**：把这一步视为“外部推进 token 计数”，直接调用 connector 钩子与方法，属于阶段 2 的驱动决策 |
| 8 | store | `SimpleCPUOffloadScheduler._prepare_eager_store_specs` @ `manager.py:539` / `_prepare_lazy_store_specs` @ `:471` → `build_connector_meta` @ `:408`（`metadata.stores`）→ worker `wait_for_save` @ `worker.py:204` → `NPUDmaCopyBackend.launch_copy` @ `copy_backend.py:67`（D2H，direction=1） | `mgr.prepare_store_specs(...)` → `mgr.build_connector_meta(...)` → `wk.bind_connector_metadata(meta)` → `wk.wait_for_save()` | **部分可达**：scheduler 侧全可达；worker D2H 需换 stream/event + DMA 叶子 |
| 9 | finish_or_preempt | `Scheduler.finish_requests` @ `scheduler.py:2036` / `_free_request` @ `:2099` / `_preempt_request` @ `:1140`；offload：`SimpleCPUOffloadScheduler.request_finished` @ `manager.py:779`（`:813 request_finished_all_groups`）、worker `handle_preemptions` @ `worker.py:279` | `mgr.request_finished(req, block_ids)`；`wk.handle_preemptions(meta)`；释放后 `mgr.request_finished_all_groups(req)` | **可达（manager 层）**；真 `Scheduler.finish_requests` 需 Scheduler 装配（本阶段不驱动） |
| 10 | evict_flush_reset | `BlockPool.evict_blocks` @ `block_pool.py:637` / `free_blocks` @ `:614`；offload：`SimpleCPUOffloadScheduler.reset` @ `manager.py:883`、`take_events` @ `:880`；Scheduler `reset_prefix_cache` @ `scheduler.py:2196`（`:2259 connector.reset_cache()`） | `gpu_pool.evict_blocks({...})`；`mgr.reset()`；`list(mgr.take_events())` | **可达**（纯 CPU） |

驱动一套最简生命周期的公开调用序（阶段 2 建议入口）：

```
mgr = SimpleCPUOffloadScheduler(vc, kvcache_config, cpu_capacity_bytes, 32, 2)
gpu_pool = BlockPool(num_gpu_blocks, enable_caching=True, hash_block_size=2); mgr.bind_gpu_block_pool(gpu_pool)
kvm = KVCacheManager(kvcache_config, ...)                # 真实 GPU 侧（可选，纯 Python）
n = mgr.get_num_new_matched_tokens(req, 0)          # 2 prefix_lookup
kvm.get_computed_blocks(req)                              # 2 (GPU 侧)
mgr.update_state_after_alloc(req, KVCacheBlocks(ids), n)  # 3 scan_and_stage + 4 allocate(CPU)
meta = mgr.build_connector_meta(sched_out)                # 5 load_submit 产出
wk.bind_connector_metadata(meta); wk.start_load_kv()      # 5
wk.get_finished(set()) -> meta2                           # 6 load_complete
mgr.update_connector_output(KVConnectorOutput(worker_meta=meta2))   # 6 回填
mgr.prepare_store_specs(req, num_computed, num_sched)     # 7/8 store 决策
meta = mgr.build_connector_meta(sched_out); wk.bind_connector_metadata(meta); wk.wait_for_save()  # 8
mgr.request_finished(req, all_block_ids)                  # 9
mgr.reset(); mgr.take_events()                            # 10
```

## B. 6 跳（数据面/控制面链路）真实类

| 跳 | 角色 | 真实类（文件:行） | 说明 |
|---|---|---|---|
| 1 | scheduler | `Scheduler` @ `vllm/v1/core/sched/scheduler.py:68`；offload 侧 `SimpleCPUOffloadScheduler` @ `vllm/v1/simple_kv_offload/manager.py:67`；连接器 `AscendSimpleCPUOffloadConnector` @ `vllm-ascend/.../simple_cpu_offload/simple_cpu_offload_connector.py:24`（基类 `SimpleCPUOffloadConnector` @ `vllm/.../simple_cpu_offload_connector.py:45`） | 决定 load/store 何时发生、配对 req↔block |
| 2 | producer | `SimpleCPUOffloadScheduler.build_connector_meta` @ `manager.py:408`（store 计划 `prepare_store_specs:462`，load 计划 `update_state_after_alloc:285`；元数据 `SimpleCPUOffloadMetadata` @ `metadata.py:16`） | 产出 `TransferMeta` / `LoadRequestState` / `StoreRequestState`（`manager.py:42/48/57`）与 connector metadata |
| 3 | allocator | `BlockPool` @ `vllm/v1/core/block_pool.py:144`（`get_new_blocks:542`、`cache_full_blocks:226`、`free_blocks:614`、`evict_blocks:637`）；GPU 侧 `KVCacheManager` @ `vllm/v1/core/kv_cache_manager.py:114` | CPU/GPU 块池都是真实哈希表+空闲队列+引用计数 |
| 4 | worker | `SimpleCPUOffloadWorker` @ `vllm/v1/simple_kv_offload/worker.py:25`；本部署实跑 `SimpleCPUOffloadNPUWorker` @ `vllm-ascend/vllm_ascend/simple_kv_offload/worker.py:55` | 真线程/事件队列/`events_list`（`worker.py:299` 按序轮询） |
| 5 | executor | `NPUDmaCopyBackend` @ `vllm-ascend/vllm_ascend/simple_kv_offload/copy_backend.py:24`（`_copy_loop:92` 在真线程里每 batch 建 `torch.npu.Event` 并 `record`）；CPU-only 下由 mock `npu_runtime.FakeStream/FakeEvent` 承载 | 执行流/事件是“硬件副作用”，本阶段夹具替换点 |
| 6 | backend | `vllm_ascend.simple_kv_offload.npu_mem_ops.copy_blocks` @ `npu_mem_ops.py:71` → `torch.ops._C_ascend.swap_blocks_batch`（真机 ACL `aclrtMemcpyBatchAsync`；本镜像由 mock op + **本阶段补的真实 memmove 叶子**）；CUDA 对照：`DmaCopyBackend` @ `vllm/v1/simple_kv_offload/copy_backend.py`+`cuda_mem_ops` | 唯一真正动字节的叶子；方向 0=H2D(CPU→设备)、1=D2H |

## C. 本阶段夹具的替换边界（与 `work/lib/realenv.py` 对应）

| 被替换（硬件副作用） | 保留为真实（被测组件的机制） |
|---|---|
| DMA copy 字节搬移：mock `p4_ops.on_swap_blocks_batch` 包装为 CPU `memmove`（同一线程、同一调用点、地址数组原样） | `npu_mem_ops.build_params/copy_blocks` 的地址/stride 计算、`BatchMemcpyParams`、每 batch 的 `Event.record` 顺序 |
| device stream / event：`torch.npu.Stream/Event` 用 mock `npu_runtime`（同一对象语义：`wait_event/record/query/synchronize`） | worker 的 `events_list`、`_poll_stream_events` 的按序完成判定、`load_event_idx/store_event_idx` 游标 |
| device/driver：张量落在 CPU（`torch.device("cpu")`），`register_kv_caches` 的 storage 去重/指针登记照常 | 块池（空闲链表、引用计数、hash→block_id 表）、manager 的 `_load_states/_store_states/_active` 登记簿、锁 |

## D. 可达性小结（供阶段 2 排期）

- **完全可达（纯 CPU）**：prefix_lookup / scan_and_stage / allocate / finish_or_preempt（manager 层）/ evict_flush_reset
- **换叶子后可达**：load_submit / load_complete / store（worker+backend 侧）
- **真前向不可达**：compute_step 的模型前向（`GPUModelRunner.execute_model`）；只能驱动其 connector 钩子（`wait_for_save` / `prepare_store_specs`），或将其抽象为“token 推进”
- **真 `Scheduler` 整体**：需要 EngineCore 装配；若阶段 2 需要，用 manager+BlockPool+KVCacheManager 直驱等价序列即可（上表已给）
