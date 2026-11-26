# 从审计发现到 E2E 触发：166 基线 + C48-SMG 的结果与影响

> 状态：**已完成**（W1–W6 + A3 held-out + A4 发布；A5 即本文汇总）。
> 配套资产：GitHub `ronniexie-ai/rsi-mock` 的 `mock-hardening/e2e/`（提交 `b869fb0` 起）。
> 方法论文档：`mock_910b/docs/50-84_e2e_trigger_construction.md`、
> `mock-hardening/docs/05_E2E_TRIGGER_PLAYBOOK.md`、`docs/MASTER_E2E_PROMPT.md`。

## 1. 判据

不是"再跑一遍组件探针"，而是让问题在**真实入口**里发生，并记录用户可见或账本可见的后果。
合格三要素：**触发点可指认 + 后果可观测 + 控制组可区分**。

| 等级 | 形态 | 最低要求 |
|---|---|---|
| L1 请求级 | `vllm serve` + OpenAI 兼容请求 | 状态码/响应体/异常栈 + 控制组 |
| L2 行为级 | 真实引擎循环 + 真实组件 | 触发点在真实调用链；账本/统计/二次命中差异 |
| L3 内容级 | L1/L2 + KV 内容或输出比对 | 逐字节/指纹 + 首差偏移 |
| L4 可执行分析 | 可复跑的分析脚本/不变量测试 | 输入可检查、结论可反证 |

禁止把 L2 冒充 L1；环境只支持到哪一档就标哪一档。无控制组不写 CONFIRMED。
"E2E 不可触发"只接受可检查的证明（谓词互斥 / 上游输入不可产出 / 路径与开关不存在）；
"我没试出来"记 `NOT_TRIGGERED`。

## 2. 环境指纹

### 2.1 166 基线（`166_v7.2`）

- 镜像 `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3`
  （`sha256:08278eb1f656d6d052d1f8584a8ef9fa58c55558847d8d2a88595a00aa273b91`）。
- vllm `0.25.1`（clean source，只读）、vllm-ascend `0.19.1rc2.dev1265+g50e0ce608`、
  torch `2.10.0+cpu`、torch_npu 由 mock 替换、CANN 仅库。
- 模型 `/mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8`（只读），`MOCK_FAST_WEIGHT_LOAD=1`。
- 几何：G0 `[32,4,128]`、G1 `[32,128,4096]`、G2/G3 `[32,1,32]`、G4 `[2,1,2]`、G5 `[8,1,8]`；
  `hash_block_size=2`、`scheduler_block_size=32`。
- 形态：`docker run --rm --network none`，TP=1，`--enforce-eager`，offload 2 GiB。

### 2.2 C48-SMG（`c48_smg_v7.2`）

- 镜像 `sangfor-vllm-ascend-glm5.2:v0.23.1`
  （`sha256:6993d693d040b62b877dc02a6817ed59102bc40a018c6f35634a395254411846`）。
- vllm `0.23.0+empty`、vllm-ascend `0.23.0`；源码 `/root/c48_src`（只读）。
- 模型：GLM 假权重（1 个 KV group）与 DSV4 假权重（6 组，模型替换）；
  `MOCK_KV_CONNECTOR=c48smg`（Mooncake + AscendStore）。
- 形态：CPU-only `docker run --rm --network none`，不挂 NPU。

## 3. 结果总表

| 目标 | 发现 | 等级 | 判定 | 后果（影响面） | 触发配置 |
|---|---|---|---|---|---|
| 166 | R1 压缩组虚块索引 | L1 | **CONFIRMED**（注入生产者；生产几何 UNREACHABLE） | EngineCore 死，后续请求 500（可用性） | `E2E_FORCE_HIT=4096`，消费端 stock |
| 166 | R2 部分页永久跳过 | L2 | **CONFIRMED** | 该页永不进入 CPU offload 池（账本/命中率） | prompt 120 + `max_tokens=10` |
| 166 | R3 收尾页不落盘 | L2 | **CONFIRMED** | 边界长度序列少 1 页（账本/命中率） | prompt 380 + `max_tokens=4` |
| 166 | R5 提交未登记项不被 flush 覆盖 | L2 | **CONFIRMED**（构造触发；控制组 drain） | flush 返回时仍有在飞 D2H（账本/生命周期）；stock 下源块被 `BlockPool.touch` pin 住，未观察到内容污染 | 强制 `need_flush` + gate 拷贝 |
| 166 | R7 完成晚于句柄释放 | L2 | **CONFIRMED**（同一运行的另一视图） | 完成事件在 flush `.clear()` 后“复活”（`registered_store_after=1`），`store_hwm` 事后推进，完成上报距抢占 26.9s | 同上 |
| 166 | R4 producer 跳无注册态 | — | **NA**（v7.2.1） | 无控制面，窗口不可判定 | W2 |
| 166 | R6/R8/R10 已否证 | L4 | **守卫固化 GREEN** | —（防止回归） | `refuted-guards` |
| 166 | R11 KV 内容一致性 | L4 | **UNREACHABLE**（load 8 轮 0 事件） | store 内容正确（11/11 标记比对）；load 在本运行时不可达（hybrid 取全组 min、store 只导出部分组；uniform 启动断言） | 窗口覆盖 + chunked 均 0 load |
| 166 | R9 配置交接容量账本 | L2 | **CONFIRMED**（held-out 子代理独立构造；主代理复核） | `/metrics` 与就绪配置对外报 `kv_cache_size_tokens=1942`（0.9485×），同一进程 raw 路径报 `15,713`（7.67×）⇒ **8.09× 低估**；请求 3×200。违反 `config/cache.py` 的 group-aware 文档契约 | offload 移除（I3）+ 全程 STOCK（I1R）两控制 |
| C48 | C48-001 多组 load 失败静默 | L3 | **CONFIRMED** | 失败组带未装载 KV 继续、不重算 | DSV4 6 组 + store 叶子失败 |
| C48 | C48-002 边界守卫恒假 | L4 | **UNREACHABLE**（有证明） | 死代码 + 账本多记 1024 | `c48-002-guard` |
| C48 | C48-003 flush 窗口无同步 | L2 | **CONFIRMED**（内容 L3 待哨兵） | flush 返回时 4 个 store 在飞（copy_end 晚 10.5ms）；GPU 源块 7 在 store 在飞期间被 `get_new_blocks` 重新分配 | hold 慢拷贝（构造） |

## 4. 逐条结果

### 4.1 R1 —— `update_state_after_alloc` 裸 block_size 推导压缩组虚块

- **生产几何 UNREACHABLE（有定量证明）**：同前缀请求的 GPU 命中恒为
  `floor((N-1)/4096)*4096`（N=8192→4096，N=9216→8192），吃光完整 G1 页；offload 只看剩余
  `(N-1) mod 4096 < 4096`，G1 `max_num_blocks=0`。第二道独立闸门：G2–G5 只存窗口尾部
  （8/8/8/32），任意早偏移查询为 0。实测逐组 CPU hit 全 0、HTTP 全 200、无 IndexError。
- **缩减/注入几何 CONFIRMED L1**：`config_substitute=E2E_FORCE_HIT=4096` 只替代生产者；
  B=9216 在 stock 消费端 `manager.py:388 IndexError: list index out of range`，EngineCore 致命、
  **B=500**；`E2E_CONSUMER_RATIOAWARE=1` 同注入下 **B=200**（completion=4、prompt_tokens=9216）。
- 影响：**可用性级**。只要生产者给出正的 CPU 前缀命中（例如缩减为单压缩组几何），引擎即崩。
- 证据：`e2e/cases/166_v7.2/166-r1-prefix-hit/evidence/`。
- 资产：`166-r1-prefix-hit/{CASE.md,run.sh}`。

### 4.2 R2 —— 部分填充页首次扫描被永久跳过

- 对照 `r2_control`（128+4，页在预填充填满）：`confirmed=127, G0 hashable=1, new_store=1`，
  `store_complete n_blocks=1`。
- 触发 `r2`（120+10，页在 decode 填满）：`confirmed=119` 时 `not_hashable=1`；
  到界 `confirmed=127` 时 `late_hashable_skipped=1`；该请求无 `store_complete`。
- 影响：**账本/命中率**。该压缩页永不进入 CPU 池，后续同前缀请求无法命中；HTTP 200 不受影响。
- 证据：`166-r2-partial-page/evidence/{probe_r2_pair.jsonl,http_*.jsonl}`。

### 4.3 R3 —— 收尾步填满的页不落盘

- 触发 `r3`（380+4=384）：`confirmed=379, G0 ids=3, scanned=3, not_hashable=1,
  hashable=2, new_store=2`；`store_complete n_blocks=2`（2/3）。
- 正对照 `r3_prefill`（384 一次预填充填满）：`hashable=3, new_store=3`、`n_blocks=3`（3/3）。
- 辅助 `r3_control`（380+5=385）：仍 2/3，说明仅加长 `max_tokens` 不能恢复。
- 影响：**账本/命中率**。恰在页边界收尾的序列系统性少 1 页。
- 证据：`166-r3-finish-page/evidence/`。

### 4.4 R5 / R7 —— preempt flush 不覆盖“已 launch 未登记”的 store（CONFIRMED L2）

- **stock 可达性（先证不可达，再构造）**：30 并发 222-token、池 600MB（738 blocks）、
  `--hf-overrides '{"sliding_window":1024}'`，跑到 `Running 15 / Waiting 15` 平台期：
  `preempt` **0 次**、35 次 `flush_enter` 全 `need_flush=false`、`registered_store=0`、
  `copy_done=0`。窗口形态已成型（`pending=[0..11]`、`inflight_unregistered=16 blocks`、
  `events_list_len=0`），但 stock 从不执行 flush。
- **构造触发（INSTRUMENTED-CONSTRUCTED）**：`R57_FORCE_FLUSH_AT=6` 置一次 stock
  `metadata.need_flush=True`；`R57_BLOCK_UNTIL_FLUSH=1`+`R57_DELAY_S=2` 让拷贝线程在
  memcpy 前等到该 flush。下游 `handle_preemptions/_flush_and_sync_all/.clear()` 全 stock。
- **R5 读数**：flush seq=7 t=214.0644：`registered_store=0`、`pending=[0..4]`、
  `inflight_unregistered`=8 个池块；exit `registered_store_after=0`、`store_hwm_post=-1`
  ⇒ 同步 0 个后清空。被 gate 的拷贝 idx=0：launch t=184.7676、copy_done t=216.0679
  （dur=31.30s）⇒ **flush 早于拷贝完成 2.0s**。
- **R7 读数（同一运行）**：下一次 flush t=222.2574 看到 `registered_store_after=1`
  —— 已完成事件被 append 回刚被清空的列表；`store_hwm` 直到 t=231.3419 才 0；
  `process_store_event` t=240.947（`since_last_preempt_s=26.8833`）。
- **控制组（drain-before-flush）**：`control_drain t=212.1914 wait_s=0.3 remaining=0
  registered_store=1`；强制 flush `registered_store=1, pending=[4],
  inflight_unregistered={}`，`sync_exit n_store_after=0` 且 `store_hwm 3→4`
  （完成事件在 flush 内被消费）。只差“flush 时拷贝是否在飞”一个变量。
- **边界**：① stock 抢占在本几何 0/30，`need_flush` 是构造的；② stock `BlockPool.touch`
  pin 住 store 源块（`pristine_changed_before_copy=false`、`cpu_matches_launch=true`），
  故即使构造窗口也未见内容污染 —— 后果限定为 flush 契约/分配器/生命周期级（L2）。
- 资产：`e2e/cases/166_v7.2/166-r5-preempt-window/`、`166-r7-handle-revive/`（harness
  `harness_r57/` 含自推导路径）。

### 4.5 R6 / R8 / R10 否证守卫（L4，GREEN）

- R6：真实 `BlockPool.free_blocks_batch` 的 OWNERSHIP 段（`stage5_gate.py`）——
  `assert_only(owned)=PASS`，灵敏度对照（free 自有+邻居）→ RED。**原报告把
  `handle_after_flush.py` 当 R6 证据属误引**；该脚本实为 M45/R7 复活用例，已更正。
- R8：`event_table_consistent=true`、`unattributed_completions=0`；flush 对照
  missing 事件 2→0；`single_wild_pointer=REFUTED`。
- R10：refs `{1:1,2:1}` → 下一次 poll `{1:0,2:0}`，ledger=2、pending=0，`CONFIRMED_OK`
  （不是泄漏）。
- 顺带证据：`stage5_gate.py` 全盘输出含 `SYNC_SURFACES` 违规
  （worker "submitted but not yet registered was not synced by flush"）——**独立佐证 R5**；
  `CONSERVATION store_partial_skip observed 2 != expected 7`——与 R2 同源。
- 资产：`e2e/cases/166_v7.2/refuted-guards/`（README + run.sh + CASE.md + 原始证据）。

### 4.6 R11 内容一致性 —— load 侧在本运行时不可达（UNREACHABLE L4）

- **store 侧（D2H）内容已验证正确**：166 `r5_launch_mark` 在 launch 后往源块写 `0x5A`
  （每块 43 个层标记），11/11 copy 后 `cpu_matches_pristine=true`、`reused_src=[]`；
  R11 各轮 `sha_src_pre == sha_dst_post`（导出 1..34 块）。→ store 方向无内容错位。
- **load 侧（H2D）从未发起**：8 轮真实 HTTP（128/224/250/512 token、热缓存/逐出/
  chunked/窗口覆盖），`launch_load=0`、`copy_done_load=0`、`build_meta_with_load=0`，
  所有回放 `computed=0, cpu_hit=0`。因此"load 搬错字节"风险在本运行时**无法发生**。
- **根因（四条独立阻断，均有读数）**：
  1. `HybridKVCacheCoordinator.find_longest_cache_hit` 对 6 组取**最小值**；store 只导出
     部分组（默认窗口下只落 1 个尾块；`window=4096` 时导出 34 块但 **g1/g4/g5 仍 0 导出**）
     ⇒ `per_group_blocks=[0,0,0,0,0,0]`、`hit_len=0`。
  2. 128-token 轮数学下界：逻辑块 128 token 而 `max_hit_len=127` ⇒ 可命中块数 0。
  3. chunked（`--max-num-batched-tokens 64`）只改变 store **时机**，只有 g0 累积哈希；
     g1/g2/g3 每步 `hashed=0` 而 `stored` 递增（对不可哈希块跳过并推进游标，stock 设计）。
  4. `--disable-hybrid-kv-cache-manager` 起不来：
     `AssertionError: page_size_padded >= real_page_size`（`kv_cache_interface.py:183`）。
- **控制/灵敏度如实**：`R11_FLIP_AFTER_LOAD`（翻转 1 字节）已实现但**无可污染的 load 事件**，
  不能端到端演示；无传输对照同样 `cpu_hit=0`（证明 0 是判定而非漏查）；drain 对照读数不变。
- **边界**：L4 是 **runtime/config 边界**的不可达，不是代码级不可能；解除条件：
  镜像能导出全部组 / 单组模型 / 修 uniform 断言 / 进程内合成 `load_gpu_blocks`（非 E2E）。
- 资产：`e2e/cases/166_v7.2/166-r11-content/`（CASE.md、run.sh、harness_r11、evidence）。

### 4.7 C48-001 —— 多组 KV 加载失败静默不重算

- GLM 1 组为单组分支：失败 3/3 → `_invalid_block_ids=[5,6,7]` → scheduler
  `Recovered from KV load failure: 1 request(s) rescheduled (384 tokens affected)`。
- DSV4 6 组（模型替换，代码路径一致）：`start_load_kv` 入口 `groups=6`；store 叶子 1/61 失败；
  `record_failed_blocks=[3465]`、`_invalid_block_ids=[]`；日志 `Skip invalid-block fallback`；
  **无重算**、HTTP 200 继续。
- 内容级（L3）：失败组 block 3465 的目标槽位 `ret=-1, wrote=false, sentinel_present=false,
  pre==post 全 0x00`（655360 B 从未装载）；同配置关闭故障的对照 `ret=0, wrote=true,
  sentinel_present=true (0x5B), changed=true`。
- 影响：**内容级**。失败组带着未装载/残留 KV 继续生成，结果不可信；且没有重算信号。
- 证据：`e2e/cases/c48_smg_v7.2/c48-001-hybrid-load-fail/evidence/`。

### 4.8 C48-002 —— 边界守卫在压缩组上恒假（UNREACHABLE，有证明）

- 源码不变量：`pool_scheduler.py:116-119` 对每个 `grouped_block_size` 断言
  `% hash_block_size == 0`；`G = lcm(lcm_block_size, grouped*ratio)`，每项均为 H 的倍数
  ⇒ `G % H == 0`。因此 `N%G==0 ⇒ N%H==0` 且 `N//H = (N//G)*(G//H)`。
- 令 `k=N//G`、`r=G//H`；producer 至多缺最后一个满 H 块 ⇒ `len(hashes) ≥ k*r-1`
  ⇒ 守卫 `k > len(hashes)` 在 `r≥2` 时恒假。`r==1`（G==H）可触发但
  `len*G == len*H` 量纲正确，不构成缺陷。
- 几何枚举（全部 `G%H==0`）：GLM c1+c8 `1024/128/r=8`、DSV4 6 组 `4096/2/r=2048`、
  `cp_scale=2` `2048/256/r=8`、单组 c1 `128/128/r=1`。
- 审计点 N=8192,len=63：`8>63=False`；`actual=8192 vs storable=7168`，多记 1024 ——
  与 C48-001 的"守卫不触发"同源。
- 资产：`e2e/cases/c48_smg_v7.2/c48-002-guard/test_guard.py`（含 SYNTHETIC 反例，
  证明测试有区分度）+ `CASE.md`（L4）。**"恒假"的准确措辞是"r≥2 时恒假"**。

### 4.9 C48-003 —— SimpleCPUOffload 的 flush 不等待在飞 D2H（CONFIRMED L2）

- **环境**：C48 镜像 `sha256:6993d693d040…`，vllm 0.23.0+empty / asc 0.23.0，GLM-5.2
  （单组 G=1024/H=128），unified serve（无 kv-transfer-config），GPU KV 128 MiB（≈11 blocks），
  offload 2 GiB，`max_num_seqs=2` ⇒ 必然抢占。
- **对照（fast，无 hold）**：5 个 store 各 ~10ms 完成；唯一一次 flush 时 **0 个在飞**；
  同一 block 7 的复用发生在 store 完成 **1.3s 之后** ⇒ 无重叠（正常）。
- **触发（hold）**：`R57_HOLD_UNTIL_FLUSH=1` 让拷贝线程等到下一次 flush（模拟慢 D2H）。
  flush#1 t=595.528：`in_flight_stores_at_enter=[0,1,2,3]`、`store_events_pub_at_enter=[]`；
  event 0 `copy_end=595.538` ⇒ **flush 返回早于拷贝完成 10.5ms**
  （`flush_returned_before_copy_done=true`）。
- **后果**：GPU 源 block 7 在 event 1 的 store 在飞期间被 `BlockPool.get_new_blocks`
  重新分配（realloc t=566.907；该 store launch 565.242、copy_end 595.587）——
  分配器/生命周期级窗口，正是 flush 本应关闭的。
- **未达 L3（如实）**：W4 的 `judge_003.py` 输出 `verdict: L3`，但主代理复核认为内容判据
  无区分度——`store_integrity` 的 src/dst digest 对所有事件都是同一常量 `5346a2d0`
  （mock 的 KV 内容均匀），`dst_matches_src=true` 不能证明“未被污染”。升 L3 需在 KV 写叶子
  注入逐块唯一哨兵；已列入下一步。
- 资产：`e2e/cases/c48_smg_v7.2/c48-003-offload-flush/`（CASE.md / scripts / patches /
  cases / evidence）。

### 4.10 R9 —— 配置交接后容量账本不是形式无关的（held-out 构造，CONFIRMED L2）

- **背景**：原审计对 R9 的判定是“接缝真实、两端各自消费正确、非缺陷”，只验证了请求路径
  成功，没有核对对外暴露的容量账本。A3 held-out 子代理在只看 playbook + 资产的条件下，
  独立定位该交接并补出可观测后果；主代理逐条复核（源码 + 读数 + 白名单合规）。
- **两种形式、同一几何**：`UniformTypeKVCacheSpecs`（raw wrapper）→
  `get_kv_cache_capacity` 得 **15,713 tokens / 7.6727×**；
  `generate_scheduler_kv_cache_config` 扁平化为任意叶子 spec 后 →
  **1,942 tokens / 0.948506×**。两次调用的 `num_blocks=10573`、44 个 KV tensor、6 组完全一致。
- **源码锚点**：`kv_cache_utils.py:1765-1779`（`next(iter(kv_cache_specs.values()))`）、
  `:927-931`（`groups[0].kv_cache_spec.page_size_bytes` 作每块每层内存代理）、
  `:2142-2148`（raw 路径日志）、`engine/core.py:305,312-316`（在扁平配置上算容量并写入
  `cache_config`）、`config/cache.py:157-159`（该字段文档明确为 group-aware）。
- **控制组**：I3 移除 offload（`kv_offloading_size=None`）→ 读数完全相同；
  I1R 全程 STOCK（无任何 workaround）→ 同样复现该对读数。故差异来自配置形式交接，
  与 offload connector、请求路径 workaround 无关。
- **影响**：`/metrics vllm:cache_config_info` 与就绪配置对外暴露的
  `kv_cache_size_tokens` / `kv_cache_max_concurrency` 低估 **8.09×**；本例报
  `1942 < max_model_len=2048`、`concurrency 0.9485 < 1`（“装不下一笔满长请求”），
  而引擎实际在服务（3 笔 HTTP 200）。方向依赖 dict 首叶：若首叶是 32768B 叶子，
  同一公式会高报约 27×。
- **等级与边界**：L2（配置账本/可观测性），**不声称**请求错误或内容错误；
  非平凡请求被一个**无关的** stock slot-mapping OOB 500，已用 `E2E_PROBE=1` 只隔离
  请求路径（I1R 全 STOCK 复现容量对，证明隔离不影响本结论）。
- **归属（主代理判定）**：扁平化与容量公式都在 stock vllm 侧；包装组内 layer page
  不唯一来自 vllm-ascend 的 `UniformTypeKVCacheSpecs`。缺陷成立点是“容量消费者对任意
  叶子 spec 计算”，修法在 vllm（用 raw wrapper 或 group-aware 扁平化）。
- 附带观察（未升级）：offload 两端 CPU 块数不一致（scheduler 2643 vs worker 17876，
  tensor-entry vs unique-view 记账），另案。
- 资产：`e2e/cases/166_v7.2/166-r9-config-handoff/`（CASE.md + run.sh + evidence/
  + R9_heldout.md 原始报告）；harness `e2e/cases/166_v7.2/harness_r9/`。

## 5. 影响分类

- **可用性级（L1）**：R1（引擎崩溃、后续 500）。
- **内容级（L3）**：C48-001（未装载 KV 继续推理）；R11 的 store 侧内容已验证正确（标记比对
  11/11），load 侧在本运行时不可达（L4）。
- **账本/命中率级（L2）**：R2、R3（offload 页缺失，命中率被系统性低估）；HTTP 正确性不受影响。
- **配置账本/可观测性级（L2）**：R9（`/metrics` 容量对外少报 8.09×，违反 group-aware 文档契约）；
  请求仍成功，属“运维读到的数不对”。
- **潜伏/死代码级（L4）**：C48-002（守卫恒假）、R4（无控制面）。
- **已否证**：R6/R8/R10（守卫固化，防止回归）。

## 6. 泛化能力与复用

- 五步构造法：写进入条件谓词 → 映射 E2E 变量 → 选观测面 → 控制组 → 迭代。
- 反假触发纪律：不得直调缺陷函数、不得改被测源码、注入只放生产者/叶子、触发必须记后果、
  无控制组不写 CONFIRMED、无指纹不写"通过"。
- 暴力清单：参数扫描、边界二分、竞态放大、并发压力、故障注入、覆盖率引导、差分对照、降级构造。
- 工具：`e2e/manifest.tsv`（14 列）、`e2e/lint.py`、`e2e/runner.py`（指纹/STALE）。
- **held-out 验证（A3）：PASS**。干净上下文子代理只拿到 playbook + `MASTER_E2E_PROMPT`
  + 已发布用例资产 + 一句 R9 线索（显式排除 `audit-runs/`、报告与本地结论目录），
  独立完成：源码定位 → 进入条件谓词 → 6 轮单变量迭代（2 轮诚实标 SETUP_FAILED）→
  真实 serve + 3 笔 HTTP → 两组控制（offload 移除、全程 STOCK）→ L2 结论。
  它不只复述原审计，而是**补出原审计未主张的可观测后果**（容量账本 8.09× 低估），
  且没有过度判级（未称请求/内容错误）。主代理复核：源码 5 处锚点、三份 `/metrics`、
  两行启动日志、3×200、白名单合规（无违规读取）。

## 7. 资产与复跑

```
mock-hardening/e2e/
├── manifest.tsv
├── lint.py / runner.py
├── docs/05_E2E_TRIGGER_PLAYBOOK.md
├── docs/MASTER_E2E_PROMPT.md
└── cases/
    ├── 166_v7.2/
    │   ├── harness/                  # 自包含 /work 树（E2E_ROOT 自推导）
    │   ├── harness_r57/              # R5/R7 自包含树（路径自推导）
    │   ├── harness_r11/              # R11 自包含树
    │   ├── harness_r9/               # R9 自包含树（配置形式只读探针）
    │   ├── 166-r1-prefix-hit/
    │   ├── 166-r2-partial-page/
    │   ├── 166-r3-finish-page/
    │   ├── 166-r5-preempt-window/    # W2
    │   ├── 166-r7-handle-revive/     # W2（同一运行）
    │   ├── 166-r9-config-handoff/    # A3 held-out（I1R/I2S/I3）
    │   ├── 166-r11-content/          # W6
    │   └── refuted-guards/           # W5
    └── c48_smg_v7.2/
        ├── c48-001-hybrid-load-fail/
        ├── c48-002-guard/            # W5
        └── c48-003-offload-flush/    # W4
```

## 8. 局限与未达成（如实）

- R1 的 L1 只在 **注入生产者** 下成立；生产 6 组几何不可达，已在 CASE 中给出两条闸门的定量证明。
- R1 的容量退化（TP=1、2 GiB offload、短上下文）与生产不同；几何（6 组）保持一致，见 `FIDELITY.md`。
- C48-001 的多组触发使用 **模型替换**（GLM→DSV4）；GLM 实际 1 组，多组分支在生产 GLM 上不可达。
- C48 的 108 个生命周期 EXEC 是声明式 mark，不等于逐顶点已观测（审计保真度限制）。
- R5/R7 的触发是构造的（stock 抢占在本几何 0/30）；内容后果在本几何**结构不可达**
  （`r5_unpin` 也 `gpu_block_realloc_inflight=0`），不作 stock 内容结论。
- C48-003 的 hold 是慢 D2H 放大器；内容分歧未达 L3（uniform KV 下 digest 无区分度）。
- R9 的后果限于**配置账本 / 可观测性**（L2），没有请求或内容级证据；请求路径的
  隔离（`E2E_PROBE=1`）只绕开无关的 stock slot-mapping OOB，容量结论在 I1R 全 STOCK
  下同样复现。8.09× 的**方向**依赖 dict 首叶（32768B 叶子会变高报），属同一缺陷的
  另一面，不是两个问题。
- A3 held-out 只覆盖一条发现（R9），不能外推为“任意新发现都能独立触发”；它证明的是
  **playbook + 资产足以让干净上下文代理完成一次完整构造**，且能自我限制等级。
