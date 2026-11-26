# c48-003-offload-flush

| 字段 | 值 |
|---|---|
| target | c48_smg_v7.2 |
| finding | C48-003（SimpleCPUOffload 的 preempt flush 不等在飞 D2H；flush 返回后源块已被重新分配） |
| level | **L2**（flush 契约 + 分配器复用时序；内容分歧未达 L3，见"边界"） |
| entry | http:/v1/completions（`start_unified.sh`，无 `--kv-transfer-config`） |
| fingerprint | img=sha256:6993d693d040b62b877dc02a6817ed59102bc40a018c6f35634a395254411846;vllm=0.23.0+empty;asc=0.23.0;torch=2.10.0+cpu;model=GLM-5.2(w4a8c8);groups=1;G=1024/H=128;tp=1;pp=1;cpu-only;network=none;gpu_kv=128MiB;offload=2GiB |

## 进入条件（谓词）

1. 统一 serve（`VLLM_USE_SIMPLE_KV_OFFLOAD=1`）+ `--kv-offloading-size 2`；
   GPU KV 压到 128 MiB（约 11 块 ×128 tok），`max_num_seqs=2` ⇒ 必然抢占。
2. 一个 store（D2H）已 launch，但 `NPUDmaCopyBackend` 的拷贝尚未完成
   （`launch < flush < copy_done`）。
3. `worker.handle_preemptions` 在同一时刻做 flush：stock `_flush_and_sync_all`
   只遍历已登记事件；未完成拷贝不在其中 ⇒ flush 立即返回。
4. 该 store 的 GPU 源块在拷贝完成前被 `BlockPool.get_new_blocks` 重新分配。

## 控制组 / 对照

- **时序对照（fast，无 hold）**：拷贝 ~10 ms 内完成；同一 block 7 的重新分配发生在
  其 store 完成 **1.3 s 之后** ⇒ 无重叠窗口（正常）。
- **构造触发（hold）**：`R57_HOLD_UNTIL_FLUSH=1` 让拷贝线程在 memcpy 前等到下一次
  flush（模拟慢 D2H / 真实 DMA 阻塞），再完成。下游 `handle_preemptions /
  _flush_and_sync_all / clear()` 全为 stock。
- `R57_DRAIN_BEFORE_FLUSH=1` 是探测脚本内置的 drain 对照开关（本波未跑，见"下一步"）。

## 观测点与实测读数

| 观测点 | fast 对照（`glm_offload.snap1`） | hold 触发（`glm_hold`） |
|---|---|---|
| stores scheduled/launch/start/done | 5/5/5/5，每笔约 10 ms | 7/7/7/7 |
| preempt_enter/exit | 235/235 | 235/235 |
| flush 时在飞 | **1 次 flush，0 个在飞** | flush#1：`in_flight_stores_at_enter=[0,1,2,3]`；flush#2：空 |
| flush 返回时拷贝是否完成 | 是（无窗口） | **否**：`flush_returned_before_copy_done=true`；event 0 flush_exit 595.528、copy_end 595.538（晚 10.5 ms） |
| flush 时已登记 | — | `store_events_pub_at_enter=[]`（未登记） |
| GPU 源块复用 | block 7 在 store 完成 **之后** 1.3 s 才复用 | **block 7 在 event 1 store 在飞期间被 `get_new_blocks` 分配**（`t=566.907`；该 store launch 565.242、copy_end 595.587） |
| HTTP | 200 | 200（本用例不靠 HTTP 判据） |

## 结论

- verdict: **CONFIRMED（L2）**。
- 触发点可指认：flush 时 `store_events_pub_at_enter=[]` 且 4 个 store 在飞；
  `flush_returned_before_copy_done=true`（event 0 晚 10.5 ms）。
- 后果可观测：GPU 源块 7 在 store 在飞期间被 `BlockPool.get_new_blocks` 重新分配
  （分配器/生命周期级），这正是 flush 本应阻止的窗口。
- 控制组可区分：fast 对照下拷贝先完成、复用晚 1.3 s ⇒ 无重叠；hold 才出现重叠。
- **边界（不声称）**：
  1. **未达 L3**。`judge_003.py` 输出 `verdict: L3`，但本代理复核认为其内容判据无区分度：
     `store_integrity` 的 src/dst digest 对所有事件都是同一常量（`5346a2d0`），
     说明 mock 的 KV 内容均匀，dst==src 不能证明"未被污染"。要升 L3 需在
     KV 写叶子注入**逐块唯一哨兵**（见"下一步"）。
  2. hold 是构造的慢拷贝放大器；stock 下拷贝约 10 ms，重叠窗口取决于拷贝时长与
     抢占间隔的竞速（fast 对照里不重叠）。
  3. GLM 单组、unified serve（无 kv-transfer-config）；组/形态外推需另测。

## 下一步（若要 L3）

在 mock 的 KV 写路径（`reshape_and_cache` / tiling 叶子）按 `(block_id, slot)` 写入
唯一哨兵（只读包装，不改业务代码），再按 `R11` 的思路在 copy_end 校验 dst 是否携带
该 store 的哨兵；hold 触发下若 block 7 已被新请求写入，哨兵应缺失或错块。

## 复跑

```bash
# 控制组（fast，无窗口）
bash e2e/cases/c48_smg_v7.2/c48-003-offload-flush/run.sh control
# 触发组（hold，flush 不等在飞拷贝）
bash e2e/cases/c48_smg_v7.2/c48-003-offload-flush/run.sh trigger
```

前置条件：199 宿主；`/home/mock_910b` 与 mock-hardening 只读挂载；
`patches/apply_c48_patch.py` 已把两个探针钩子追加到 mock 的 `sitecustomize.py`
（`MOCK_C48_003_PROBE=1` 才安装）。
