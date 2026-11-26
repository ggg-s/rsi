# 166-r5-preempt-window

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R5（抢占 flush 只同步"已登记"事件；已 launch 未 append 的 store 拷贝不被同步） |
| level | L2（flush 契约/账本级；stock 抢占在本几何不可达，触发为 INSTRUMENTED-CONSTRUCTED） |
| entry | http:/v1/completions |
| fingerprint | img=sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;deploy=TP1;eager;6-groups;offload=8GiB;kv_cache_bytes=600000000 |

## 进入条件（谓词）

1. SimpleCPUOffload 开启（`VLLM_USE_SIMPLE_KV_OFFLOAD=1` + `--kv-offloading-size>0`）。
2. 存在一个 store 事件已 **launch**（`launch_copy` 已发生，`events_list_len=0`）但尚未 append 到
   `worker._store_events`（`inflight_unregistered` 非空）。
3. 同一时刻发生 `need_flush=True` 的 worker flush：
   `worker.handle_preemptions → _flush_and_sync_all` 遍历的只有 `_store_events`（此时为空）。
4. 该拷贝在 flush 返回之后才完成（`copy_done.t > flush_enter.t`）。

## 构造手段（哪些是 stock、哪些是插桩）

- **stock**：`vllm serve` + HTTP `/v1/completions`；`--kv-cache-memory-bytes 600000000`
  （`GPU KV cache size: 1,093 tokens`，池 738 blocks）；30 并发 prompt=222、`max_tokens=30`、
  `ignore_eos`；`--hf-overrides '{"sliding_window":1024}'`（config_substitute）。
- **INSTRUMENTED（只读包装）**：`r57_probe.py` 包装 `launch_copy` / `copy_blocks` /
  `handle_preemptions`，记录 `flush_enter/flush_exit/launch_copy/copy_done`。
- **INSTRUMENTED-CONSTRUCTED（触发）**：`R57_FORCE_FLUSH_AT=6` 在 6 个 store 事件后把
  stock `metadata.need_flush` 置 True 一次；`R57_BLOCK_UNTIL_FLUSH=1` + `R57_DELAY_S=2`
  让拷贝线程在 memcpy 前等到该 flush、再延迟 2s。下游 `handle_preemptions/_flush_and_sync_all/
  .clear()` 全是 stock。
- 为什么必须构造：stock `Scheduler._preempt_request` 在本几何 **0 次**（30×222、600MB 池；
  跑到 `Running 15 / Waiting 15`、usage 83.4% 平台期；`alloc_fail` 全在 waiting-prefill 路径，
  stock 不对该路径抢占）。见 ITERATIONS 12-13 与 `r5_stock` 证据。

## 控制组

- `r5_ctrl`（`R57_CONTROL_DRAIN=1`）：同一负载、同一强制 flush，但只读观察者在调用 stock
  `handle_preemptions` **之前**等待所有已 launch 拷贝完成 ⇒ flush 面对的
  `inflight_unregistered` 为空。**实测**：`control_drain t=212.1914 wait_s=0.3 remaining=0
  registered_store=1`；随后的强制 flush（seq=7）`registered_store=1, pending=[4],
  inflight_unregistered={}`，`sync_exit n_store_after=0` 且 `store_hwm 3→4`（在 flush 内推进）。
- `r5_stock`：不强制、不 gate，证明"stock 下窗口成型但 flush 从不执行"。

## 观测点与实测读数

| 观测点 | 触发组（`r5_delay.roundB`） | 控制组（`r5_ctrl`） |
|---|---|---|
| flush 前已 launch 未登记 | `pending=[0,1,2,3,4]`，`inflight_unregistered`=8 个池块（1,158,314,470,136,607,409,647） | `inflight_unregistered={}`（drain 0.3s、remaining=0） |
| flush 时已登记 | `registered_store=0`、`registered_load=0` | `registered_store=1`、`pending=[4]` |
| flush 返回后 | `registered_store_after=0`、`store_hwm_post=-1` ⇒ 同步了 0 个后 `.clear()` | `sync_exit n_store_after=0`、`store_hwm 3→4`（在 flush 内消费并推进） |
| 被 gate 的拷贝 | `idx=0` launch `t=184.7676`（`events_list_len=0`）；`copy_done t=216.0679`（`dur_s=31.2961`，`gated=true, delayed=true`） | 不 gate（拷贝 ~0.3s 完成） |
| 数据 | `cpu_matches_launch=true`、`pristine_changed_before_copy=false`、`src_changed_during_dma=false` | — |
| HTTP | 本用例在窗口捕获后停止；同负载 stock `r5_stock` 为 7×200、completion=30 | — |

## 结论

- verdict: **CONFIRMED（L2，flush 契约/账本级）**，stock 可达性与内容后果按下方边界收窄。
- 触发点可指认：`registered_store=0` 且 `inflight_unregistered=8 blocks` 时，
  `_flush_and_sync_all` 同步 0 个并 `.clear()`；被 gate 的拷贝在 flush 之后 2.0s 才完成。
- 后果可观测：flush 返回时仍有在飞 D2H；完成事件随后被 append 到刚被清空的列表
  （见 R7）。这是**账本/生命周期级**后果，不是用户可见错误。
- 控制组可区分：drain 控制下 flush 前拷贝已完成 ⇒ 窗口消失（读数见上表控制组列）。
- **边界（不声称）**：
  1. stock `Scheduler._preempt_request` 在本模型 hybrid/SWA 几何下不可达（0/30），
     触发 `need_flush` 是构造的；
  2. stock `BlockPool.touch` 在 store 期间 pin 住源块，故即使构造窗口，DMA 读到的仍是
     干净数据（`pristine_changed_before_copy=false`、`cpu_matches_launch=true`）。
     移除 pin 的构造变体 `r5_unpin`（`R57_UNPIN_ON_LAUNCH=1`）也**没有**产生脏拷贝：
     本几何 `preempt=0`、`gpu_block_realloc_inflight=0`、`reused_src=[]`、
     9/9 `cpu_matches_launch=true` ⇒ 内容后果在本几何**结构不可达**（需要抢占把源块
     交给别的请求），不是"未观测"。见 `evidence/r5_unpin.{r57.jsonl,evidence.txt}`。

## 内容侧（构造打标，负结果）

为回答"窗口内拷贝的字节是否正确"，追加 `r5_launch_mark`：`R57_MARK_ON_LAUNCH=1` 在 store
launch 之后把 GPU 源块整体写成 `0x5A`（每块 43 个层标记），copy 返回后比较 CPU 目标块与
**打标后的源**（`cpu_matches_pristine`）。

| 读数 | 值 |
|---|---|
| mark_on_launch | 11 笔，`marked`=43/129/86…（每块 43 个层标记） |
| copy_done | 11/11 `gated=true, delayed=true`；`cpu_matches_pristine=true`；`src_changed_during_dma=false`；`reused_src=[]` |
| 抢占 | 仅 1 次（idx0 被拦 30.807s），`gpu_block_realloc_inflight=0` |
| 强制 flush（seq=7, t=207.11） | `registered_store=0`、8 个在飞未登记块、`store_hwm_post=-1`（与 `r5_delay` 一致） |
| 后续 flush | `registered_store`=4/3/1 被正常消费，`store_hwm` 逐次推进（对照：被同步时行为正常） |

**结论**：store 方向的内容被**逐字节正确搬移**（打标后的源与 CPU 目标一致）；在飞期间
**没有源块被复用**（`reused_src=[]`、`gpu_block_realloc_inflight=0`），本几何抢占稀缺。

**读数陷阱（已亲验）**：`copy_done` 里 `cpu_matches_launch=false` 与
`pristine_changed_before_copy=true` 是**打标动作本身**造成的（launch 记录的 digest 在打标前），
不是复用；区分度来自 `cpu_matches_pristine`。证据：`evidence/r5_launch_mark.evidence.jsonl`
（从 255MB 原始流抽取 47 条关键记录）。

## 复跑

```bash
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r57 \
  bash e2e/cases/166_v7.2/166-r5-preempt-window/run.sh force     # 触发组
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r57 \
  bash e2e/cases/166_v7.2/166-r5-preempt-window/run.sh control   # 控制组
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r57 \
  bash e2e/cases/166_v7.2/166-r5-preempt-window/run.sh stock     # stock 可达性
```
