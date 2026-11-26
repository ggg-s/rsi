# 166-r7-handle-revive

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R7（完成通知落在事件槽释放之后：被 flush `.clear()` 的列表里"复活"该事件） |
| level | L2（生命周期/账本级；与 R5 同一次运行的两个视图） |
| entry | http:/v1/completions |
| fingerprint | img=sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;deploy=TP1;eager;6-groups;offload=8GiB;kv_cache_bytes=600000000 |

## 进入条件（谓词）

1. 与 R5 同一窗口：store 拷贝已 launch、未 append，`worker._store_events` 为空。
2. stock `_flush_and_sync_all` 在该时刻返回并 `.clear()`（`registered_store_after=0`）。
3. 拷贝线程随后才 append `(event_idx, event)` —— 即把已完成事件写回**刚被释放**的列表。
4. worker 后续 poll 到这个"复活"条目，推进 `_store_hwm` 并向 scheduler 报告完成，
   而预占请求的 scheduler 侧句柄（block table/请求态）在 `_preempt_request` 时已被释放。

## 构造手段

与 R5 完全同一进程/同一次运行（`r5_delay`，tag `r5_delay.roundB`）：
`R57_FORCE_FLUSH_AT=6` 构造 `need_flush=True`，`R57_BLOCK_UNTIL_FLUSH=1`+`R57_DELAY_S=2`
让拷贝跨过 flush。R7 是同一份证据的"释放后完成"视图，不是另起进程。
控制组同 R5：`r5_ctrl`（`R57_CONTROL_DRAIN=1`，flush 前先 drain 在飞拷贝）。

## 观测点与实测读数（触发组）

| 观测点 | 值 | 语义 |
|---|---|---|
| forced flush | `t=214.0644`，`need_flush=true`，`registered_store=0` | 槽位在拷贝完成前被同步/清空 |
| flush exit | `registered_store_after=0`、`store_hwm_post=-1` | 该事件不在 flush 覆盖范围 |
| 被 gate 的拷贝 | `idx=0`，`launch t=184.7676`，`copy_done t=216.0679`（`dur_s=31.2961`） | 完成晚于 flush 2.0s |
| 下一次 flush | `t=222.2574`：`registered_store_after=1` | 已完成事件**复活**在被清空的列表里 |
| `store_hwm` 推进 | `-1` 直到 `t=231.3419`，随后 `store_hwm_post=0` | 完成在槽位释放之后才被消费 |
| 完成上报 | `process_store_event t=240.947, event=0, registered=true, abandoned=false, launched=true, copy_done=true, since_last_preempt_s=26.8833` | 距上次抢占 26.9s 才上报 |
| 数据 | `cpu_matches_launch=true`、`pristine_changed_before_copy=false` | stock pin 下数据仍干净 |

## 控制组

`r5_ctrl`（drain-before-flush）：flush 前所有已 launch 拷贝已完成 ⇒ 事件在 flush 时已登记，
不存在"释放后 append"。**实测**：`control_drain t=212.1914 wait_s=0.3 remaining=0
registered_store=1`；强制 flush（seq=7）`registered_store=1, pending=[4],
inflight_unregistered={}`；`sync_exit n_store_after=0, store_hwm 3→4` —— 完成事件
在 flush 内被消费，列表清空后没有新条目写回。

## 结论

- verdict: **CONFIRMED（L2，生命周期级）**。
- 触发点可指认：flush 时 `registered_store=0` 且 `inflight_unregistered` 非空；
  完成事件在其后 append 进已清空列表（`registered_store_after=1`），`store_hwm` 随后才推进。
- 后果可观测：完成上报落在 `_preempt_request` 释放 scheduler 侧句柄之后
  （`since_last_preempt_s=26.8833`）。这是生命周期/账本后果，不是用户可见错误。
- 控制组可区分：drain 后窗口消失（读数见上）。
- **边界**：触发 `need_flush` 是构造的（stock 抢占在本几何 0/30 不可达）；
  stock `BlockPool.touch` pin 住源块，故内容未被污染。

## 复跑

```bash
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r57 \
  bash e2e/cases/166_v7.2/166-r7-handle-revive/run.sh force
E2E_W=$PWD/e2e/cases/166_v7.2/harness_r57 \
  bash e2e/cases/166_v7.2/166-r7-handle-revive/run.sh control
```
