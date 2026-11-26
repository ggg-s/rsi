# 166-r11-content

| 字段 | 值 |
|---|---|
| target | 166_v7.2 |
| finding | R11（KV 块传输的内容一致性：GPU→CPU store 与 CPU→GPU load） |
| level | **L4**（load 侧在本 runtime/config 下**结构不可达**；store 侧内容已另行验证） |
| entry | http:/v1/completions |
| fingerprint | img=sha256:08278eb1f656d6d052d1f8584a8ef9fa58c55558847d8d2a88595a00aa273b91;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;tp=1;eager;offload=8GiB;backend=native;block=32;model=DeepSeek-V4-Flash-0731-w8a8 |

## 进入条件（谓词）

1. `VLLM_USE_SIMPLE_KV_OFFLOAD=1` + `--kv-offloading-size 8 --kv-offloading-backend native`。
2. 一笔请求的 KV 页已由 store（D2H）登记进 CPU 池；
3. 后续请求在 **GPU prefix 未命中**、**CPU offload 命中**（`num_external_tokens>0`）时，
   worker 才会发起 load（H2D）拷贝。
4. load 拷贝真正执行，才有字节可比对内容。

## 观测与判定方法（只读插桩，均在 IO 叶子）

- `DmaCopyBackend.launch_copy` / `copy_backend.copy_blocks`：记录 `is_store`、块数、方向。
- 内容：对每块每层的**全部字节**做流式 SHA-1（43 tensor / 808,256 B/块），并在 load 的
  CPU 源块写 `0x5A` 标记，copy 后统计 GPU 目标块标记比例与首差偏移（`R11_MARK_ON_LOAD`）；
  另有 `R11_FLIP_AFTER_LOAD`（copy 后翻转 1 字节）作灵敏度对照。
- 命中判定：包装 `find_longest_cache_hit`（记录 `hit_len`、`max_hit_len`、`key_matches`、
  `raw_matches`、`per_group_blocks`）与 worker/scheduler 的 store/load 记账。

## 实测：load 从未发起（8 轮、全部真实 HTTP）

| 轮次 | 配置 | store 导出 | load 事件 | 回放命中 |
|---|---|---|---|---|
| `r11_marked` | 224 tok，mark | 7 | **0** | `computed=0, cpu_hit=0` |
| `r11_diag` | 224 tok，决策链 | — | **0** | `max_hit_len=223, hit_len=0` |
| `r11_stock128` | 128 tok | 3 | **0** | `hit_len=0` |
| `r11_probe128b` | 128 tok + 精确键 | 3 | **0** | `key_matches=[[63,0]]`、`raw=[63]`、`hit_len=0`（`max_hit_len=127`） |
| `r11_win4096` | `--hf-overrides '{"sliding_window":4096}'`、512 tok | **34**（`copy_done n_src=34/2/34/34`） | **0** | `max_hit_len=511`、`key_matches` 命中 g0/g2/g3 键，`per_group=[0,0,0,0,0,0]`、`hit_len=0` |
| `r11_chunk64_250` | `--max-num-batched-tokens 64`、250 tok | 3×1 | **0** | 逐块只有 g0 累积哈希（`@64=[1,1,0] @128=[1,1,1] @192=[2,1,2]`），`key_matches=[[63,0]]`、`hit_len=0` |
| `r11_uniform` / `_m` / `_f` | `--disable-hybrid-kv-cache-manager` | — | — | **引擎起不来**：`AssertionError: page_size_padded >= real_page_size`（`vllm/v1/core/kv_cache_interface.py:183`） |

## 根因（四条独立阻断，均实测）

1. **store 只导出部分组**：hybrid 协调器对 6 个 KV group 的命中取**最小值**
   （`HybridKVCacheCoordinator.find_longest_cache_hit` 的逐组收缩）；只要 g1/g4/g5 没有
   导出块，`per_group_blocks` 就全 0 ⇒ `hit_len=0`。
   - 默认几何（`sliding_window=128`）：SWA 组对 >128 token 的位置**不可哈希**，store 只落
     1 个逻辑块（序列尾，`key_matches=[[63,0]]`），回放首块对不上。
   - 窗口放大到 4096：store 能导出前缀链（34 块、CPU hash map 0→104），但 **g1/g4/g5 仍
     0 导出**，min 仍 0。
2. **chunked 不改变“哪些组被哈希”**：`--max-num-batched-tokens 64` 只改变 store 的**时机**
   （逐块 `store_scan`），只有 g0 累积哈希；g1/g2/g3 每步 `hashed=0` 而 `stored` 递增
   （扫描对不可哈希块“跳过并推进游标”是 stock 设计，不是记账 bug）。
3. **128-token 轮的数学下界**：逻辑块 128 token 而 `max_hit_len=127` ⇒
   `max_num_blocks=127//128=0`，**无论如何都不可能命中**。
4. **单组（uniform）回退不可用**：`--disable-hybrid-kv-cache-manager` 在 init 断言失败，
   无法用“单组模型”绕开 hybrid 的 min。

## 结论

- verdict: **UNREACHABLE（L4，runtime/config 边界）**。
- load 侧内容“错字节”风险**在本运行时无法发生**——因为 H2D 根本不发起（8 轮 0 事件）；
  同时 CPU offload 前缀复用对本模型实际是**死路**（external/GPU prefix hit 均 0.0%）。
- **store 侧内容已被证明正确**（不属本用例，交叉引用）：
  166 `r5_launch_mark` 11/11 `cpu_matches_pristine=true`、`reused_src=[]`；
  本用例各轮 `sha_src_pre == sha_dst_post`（`n_src` 1..34）。
- **控制组与灵敏度**：`R11_FLIP_AFTER_LOAD`（翻转 1 字节）已实现但**无法端到端演示**
  （没有 load 事件可污染）；无传输对照（未见 prompt）同样 `computed=0, cpu_hit=0`；
  drain 对照不改变读数（无迟到 load）。这些是"不可达"的交叉证据，不是 FAIL。

## 解除条件（下一轮若要重开 R11）

任一满足即可重测：① 换一个 eager store **导出全部 KV group** 的镜像/vllm-ascend；
② 换**单 KV group** 模型（hybrid min 不再相关）；③ 修复 uniform KV cache 的
`page_size_padded` 断言；④ 进程内 harness 直接驱动 `SimpleCPUOffloadWorker.bind_connector_metadata`
喂合成 `load_gpu_blocks`（单元级，非 E2E）。

## 复跑

```bash
H=$PWD/e2e/cases/166_v7.2/harness_r11
E2E_W=$H bash e2e/cases/166_v7.2/166-r11-content/run.sh stock128   # 默认几何
E2E_W=$H bash e2e/cases/166_v7.2/166-r11-content/run.sh win4096    # 窗口放大
E2E_W=$H bash e2e/cases/166_v7.2/166-r11-content/run.sh chunk250   # chunked
E2E_W=$H bash e2e/cases/166_v7.2/166-r11-content/run.sh uniform    # 预期启动断言
```

证据：`evidence/evidence.txt` + 各轮 `r11_*.evidence.{txt,json}` +
`r11_{stock128,probe128b,win4096,chunk64_250}.probe.jsonl` + `r11_uniform.log`。
