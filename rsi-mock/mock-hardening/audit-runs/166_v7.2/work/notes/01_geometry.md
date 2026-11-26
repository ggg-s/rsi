# 01 — 本部署的 KV cache 几何（阶段 1，静态映射，不下缺陷结论）

> 证据源：`inputs/start_vllm.sh`、`inputs/version.txt`、`local_src/vllm`、`local_src/vllm-ascend`、
> 部署 config 副本 `rsi-mock/mock-runtime/fake_model/config.json`（镜像内 `/model` 未挂载，见 §0 批注）。
> 源码行号均指 `local_src/` 下副本；§5 的实时计算由 `work/lib/realenv.py` 在镜像内复算。

## 0. 部署参数与模型 config

`inputs/start_vllm.sh`（要点）:
- `--model DeepSeek-V4-Flash-0731-w8a8`（w8a8 → 权重 int8，KV dtype 仍为 bf16）
- `--block-size 32`（**调度块 = 32 token**）
- `--max-model-len 133120`
- `--data-parallel-size 2`、`--tensor-parallel-size 4`（EP 组合；单 rank 视角几何与 DP 无关）
- `--enable-prefix-caching`（⇒ hash_block_size 由 GCD 决定，见 §4）
- `--kv-offloading-size 192`（GiB，native 后端；env `VLLM_USE_SIMPLE_KV_OFFLOAD=1`）
- `--speculative-config {num_speculative_tokens: 3, method: dspark, enforce_eager: true}`
- `--enable-chunked-prefill`（未显式出现时走 EngineArgs 默认 True；`--max-num-batched-tokens` 走默认）
- `--prefill-schedule-interval 10`、`--async-scheduling`

模型 config 关键字段（`mock-runtime/fake_model/config.json`，随部署归档的 DSV4-Flash 配置）:
```
num_hidden_layers = 43          num_nextn_predict_layers = 1
head_dim = 512                  qk_rope_head_dim = 64      → 主 MLA cache 行 = head_dim = 512
                                （rope 64 维不进主 MLA cache；见 `models/deepseek_v4.py:732` `self.head_dim = config.head_dim`）
index_head_dim = 128            index_n_heads = 64
sliding_window = 128            torch_dtype = bfloat16
compress_ratios = [0, 0, 4, 128, 4, 128, ..., 4, 128, 4, 0]   # 长度 44
```
`compress_ratios` 结构（长度 44 = 43 层 + 1 个 MTP 层）:
- idx0, idx1 = 0（dense 层，只有 SWA cache）
- idx2..42 交替 4 / 128：**ratio=4 共 21 层**（偶数 idx 2,4,…,42）、**ratio=128 共 20 层**（奇数 idx 3,5,…,41）
- idx43 = 0（MTP draft 层，只有 SWA cache）

> 批注（诚实标注）：镜像内未挂载 `/model`，无法直接 `cat /model/config.json`。上面数值取自随部署归档的
> config 副本，并与源码公式（`DSV4_BLOCK_SIZES`、page-size 公式）完全自洽（§2 校验）；若第 2 阶段能拿到
> 真 `/model/config.json`，只需核对 `compress_ratios/sliding_window/num_hidden_layers` 三项。

## 1. 每层的 cache 种类（源码依据）

`vllm-ascend/vllm_ascend/models/deepseek_v4.py:740-825`（decoder 层构造）与
`vllm/vllm/models/deepseek_v4/attention.py:605-660`、`compressor.py:118-140`:
- **每层**都建 1 个 `AscendDeepseekV4SWACache`（`models/deepseek_v4.py:179-205`）→ `AscendSlidingWindowMLASpec`
- `compress_ratio > 1` 的层再建：
  - 主 MLA cache → `AscendMLAAttentionSpec(head_size=512)`（`models/layer/attention/layer.py:175-194`；
    `self.head_size = self.head_dim` @ `:99`，`self.head_dim = config.head_dim = 512` @ `models/deepseek_v4.py:732`）
  - Indexer cache（**仅 ratio==4**）→ `AscendMLAAttentionSpec(head_size=128, scale_dim=1, scale_dtype=float16)`
    （`models/deepseek_v4.py:143-171`；非 A5 设备 dtype=int8）
  - Compressor state cache → `AscendSlidingWindowMLASpec(head_size=state_dim, dtype=float32, page_size_padded=32768)`
    （`models/deepseek_v4.py:110-138`；`state_dim = 2*coff*head_dim`，`coff = 1 + (ratio==4)`，`sliding_window = coff*ratio`）
- `DSV4_BLOCK_SIZES[32] = [[32, 32, 2, 8], [4160, 32768]]`
  （`models/layer/attention/layer.py:25-55`）= 主 MLA/SWA 块 32；state(c4) 块 2；state(c128) 块 8；两档 pad=4160/32768。

## 2. 本部署的 KV cache 组（Ascend 专用分组）

分组函数：`vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_utils.py:56-101`
（`group_and_unify_kv_cache_specs`；只对含 `SlidingWindowMLASpec` 的 DSV4 生效）+
`_get_kv_cache_groups_uniform_groups`（同文件 `:104-190`）。

| # | 组 | 参与的 cache | 层数 | block_size（调度粒度） | compress_ratio（等价字段） | sliding-window | **每块覆盖 token** | 物理 page（real / padded） |
|---|---|---|---|---|---|---|---|---|
| G0 | full-MLA c4 | 主 MLA（head 512, bf16）+ indexer K/scale（head 128 + 1×fp16） | 21（layer tuple，各 2 个 spec） | 32 | 4 | 否 | **32×4 = 128** | 主 32768；idx 4160（组内两档，靠 layer tuple 对齐） |
| G1 | full-MLA c128 | 主 MLA（head 512, bf16） | 20 | 32 | 128 | 否 | **32×128 = 4096** | 32768 |
| G2a/G2b | SWA | 每层 SWA cache（head 512, bf16） | 22 + 22（合计 44 = 43 层 + MTP） | 32 | 1（无压缩） | 是，window=128 | **32**（window 只保留最近 128 token） | 32768 |
| G3 | state c4 | compressor state（head 2048, fp32） | 21 | **2** | 4（state 逐 token 写，见注） | 是，window=8 | **2** | 16384 → `page_size_padded=32768` |
| G4 | state c128 | compressor state（head 1024, fp32） | 20 | **8** | 128（同上） | 是，window=128 | **8** | 32768 |

注：
- G0/G1 的 page 大小 = `block_size × num_kv_heads(1) × head_size × dtype_size`（`core/kv_cache_interface.py:40-48`）；
  page 是“压缩后 32 行”，所以**逻辑覆盖** = `block_size × compress_ratio` token。
- G3/G4 的 state cache **逐 token** 写（compressor.py:290-340，slot_mapping 按 token 位置），故每块覆盖 = block_size token；
  `compress_ratio` 只决定 `sliding_window = coff×ratio`（c4→8、c128→128）和层归属。
- G2 的 SWA cache 每块 32 token，但语义只保最近 `sliding_window=128` token ⇒ 请求超过 128 后会滚动复用块。
- **组数 = 6（不是 5）**：SWA 的 44 层被 `_approximate_gcd([21,20,44,21,20], lower_bound=21)=22` 对齐成
  **22 个 layer tuple**，故 `cdiv(44,22)=2` 把 SWA 拆成 22+22 两组（`patch_kv_cache_utils.py:104-135`）。
  组块大小集合仍为 `{32,32,32,32,2,8}` ⇒ LCM/GCD 结论不变（32 / 2）。
- **packed 物理布局**（`_get_kv_cache_config_deepseek_v4`，实测）：**45 个 KVCacheTensor** =
  `22 × 4160 + 23 × 32768`，其中 **1 个 32768 张量 `shared_by` 为空**（无层挂载）；
  每 block 物理合计（按 `cfg.kv_cache_tensors` 求和）= `845,184 B ≈ 0.81 MiB`；
  worker 按实际登记的 44 个张量求和（少 32768）仍整除出同样的 CPU 块数（实测 24 == 24）。

**块数上界**（供阶段 2 造请求/算 block 表）：
- G0/G1：`cdiv(max_model_len, 32*ratio)` ⇒ G0 `cdiv(133120,128)=1040`；G1 `cdiv(133120,4096)=33`
- G2：`cdiv(L,32)`，但只留最近 5 块（window 128）
- G3：`cdiv(L,2)`，只留最近 5 块（window 8）
- G4：`cdiv(L,8)`，只留最近 17 块（window 128）

## 3. 请求长度集合（覆盖 1/2/3 个逻辑块边界 + 恰在整块处结束）

边界定义（token 数）：
- G0（c4 主 MLA + indexer）：**128** 的倍数
- G1（c128 主 MLA）：**4096** 的倍数
- G2（SWA）：**32** 的倍数；window 滚动边界 **128**
- G3（state c4）：**2** 的倍数；window 滚动边界 **8**
- G4（state c128）：**8** 的倍数；window 滚动边界 **128**

推荐请求长度集合（每条都标注它命中的边界；“±1” = 整块前/后各一条）：

| 长度 L | 覆盖 |
|---|---|
| 2 / 4 / 6 | G3 的 1/2/3 个 state 块（并含 G3 window 8 内多块） |
| 8 / 16 / 24 | G3 window(8) 边界与 1/2/3 窗口 |
| 32 / 64 / 96 | G2 的 1/2/3 个 SWA 块（恰在整块处结束） |
| 30 / 34 | G2 整块边界 ±1 |
| 128 / 256 / 384 | G0 的 1/2/3 个逻辑块（恰在整块处结束）；同时是 G2 window 边界、G4 window 边界 |
| 126 / 130 / 254 / 258 | G0 边界 ±1（跨块/差一 token） |
| 127 / 129 | SWA window 滚动 ±1 |
| 4095 / 4096 / 4097 | G1 的 1 块边界 ±1/恰整除 |
| 8192 / 12288 | G1 的 2/3 个逻辑块（恰整除） |
| 8191 / 8193 / 12287 / 12289 | G1 多块边界 ±1 |
| 40 | 长尾判据兼用（>32，跨 G2 第一块；<128） |
| 48 | 48 = 1.5×32，G2 跨块；且 = 6×8（G4 整数块） |
| 133120 | `max_model_len` 上界（G1 的 32.5 块，末块非整） |

> 本阶段只给集合，不执行长序列前向；阶段 2 可按需截断（几何只用长度，不要求真跑 133K token 的 compute）。

**建议的阶段 2 最小核心集**（14 条）：
`{2, 8, 32, 30, 34, 48, 126, 128, 130, 254, 256, 258, 4095, 4096, 4097}`，其中
`{128, 256, 4096}` 是“恰在整块处结束”，`{30,34,126,130,254,258,4095,4097}` 是边界±1。

## 4. 派生量：scheduler_block_size / hash_block_size（对 offload 关键）

- 组块大小集合 = `{32, 32, 32, 32, 2, 8}`（6 组，§2）
- `dcp = 1`（start 脚本未设 `--decode-context-parallel-size`）⇒ 走原始
  `vllm/vllm/v1/core/kv_cache_utils.py:607-670`：
  - `scheduler_block_size = lcm(32,32,32,2,8) = 32`
  - prefix caching 开 ⇒ `hash_block_size = gcd(...) = 2`
- Ascend 的 `_ascend_resolve_kv_cache_block_sizes`（`patch_kv_cache_utils.py:25-53`）在 dcp==1 时直接回落原函数，
  结论同上：**scheduler=32 / hash=2**。
- 含义：`Request.block_hashes` **每 2 个 token 一个 hash**（offload 的 CPU 块登记/匹配粒度 = 2 token），
  而调度分配块仍是 32 token；两者不一致是部署的**真实形态**，夹具必须照此构造。

## 5. 镜像内复算结果（`work/lib/realenv.py` 自检，已真跑）

命令：`cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh work/lib/realenv.py`（RC=0，`SELFCHECK_DONE`）。

关键输出（原样）：
```
CONFIG num_blocks= 8 tensors= 45 groups= 6 per_block_bytes= 845184 cpu_blocks= 24
BLOCK_SIZES scheduler= 32 hash= 2 expected=(32, 2)
GROUP {'group': 0, 'layers': 42, 'block_sizes': [32], 'ratios': [4], 'windows': [], 'pages': [4160, 32768]}
GROUP {'group': 1, 'layers': 20, 'block_sizes': [32], 'ratios': [128], 'windows': [], 'pages': [32768]}
GROUP {'group': 2, 'layers': 22, 'block_sizes': [32], 'ratios': [1], 'windows': [128], 'pages': [32768]}
GROUP {'group': 3, 'layers': 22, 'block_sizes': [32], 'ratios': [1], 'windows': [128], 'pages': [32768]}
GROUP {'group': 4, 'layers': 21, 'block_sizes': [2], 'ratios': [1], 'windows': [8], 'pages': [32768]}
GROUP {'group': 5, 'layers': 20, 'block_sizes': [8], 'ratios': [1], 'windows': [128], 'pages': [32768]}
TENSORS per_block_pages= [22×4160, 23×32768] n= 45 sum= 845184 shared_by_empty= 1
SCHEDULER type= vllm.v1.simple_kv_offload.manager.SimpleCPUOffloadScheduler block_size= 32 hash_block_size= 2 cpu_block_pool= BlockPool
WORKER type= vllm_ascend.simple_kv_offload.worker.SimpleCPUOffloadNPUWorker num_blocks= 8 unique_tensors= 44 num_cpu_blocks= 24
BACKEND type= NPUDmaCopyBackend thread_alive= True load_params= BatchMemcpyParams store_params= BatchMemcpyParams load_stream= FakeStream
DEDUP num_cpu_blocks_match= True
DMA_LEAF copy_ok= True bytes= 4160
LOOKUP miss num_external= 0 is_async= False hashes= 32
EVENTS initial= 0
EXAMPLE_FIXTURE ok= True groups= 3 scheduler= SimpleCPUOffloadScheduler
```
核对结论：
1. 组几何与 §2 表一致（6 组；SWA 被拆成 2×22；state 块 2/8；所有 page 均 pad 到 32768，indexer 4160）。
2. `scheduler_block_size=32 / hash_block_size=2` 与 §4 推导一致（**真** `resolve_kv_cache_block_sizes` 复算）。
3. 只替换硬件叶子即可构造真实对象：`SimpleCPUOffloadScheduler`/`BlockPool`/`SimpleCPUOffloadNPUWorker`/`NPUDmaCopyBackend`
   全部真类实例化；copy 线程真实存活；`FakeStream` 为 mock 的 device stream 替身。
4. DMA 叶子（CPU `memmove`）确实搬了字节（`copy_ok=True`，方向 0 / 4160 B）。
5. 反证性检查：`get_num_new_matched_tokens` 在空 CPU 池返回 0 且 `is_async=False`；初始事件队列为空。
6. `EXAMPLE_FIXTURE` 仅为复用 `harness.build_offload_fixture` 的兼容性验证（3 组简化），不要用于几何判据。
