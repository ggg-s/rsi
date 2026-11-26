# 166 基线审计报告（SimpleCPUOffload 路径，v7.2 协议）

日期：2026-11-19
审计对象：166 宿主镜像 `sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3`
（vllm 0.25.1 / vllm-ascend 0.19.1rc2.dev1265+g50e0ce608），源码 `git archive HEAD`。
部署：DP2×TP4、block_size=32、`VLLM_USE_SIMPLE_KV_OFFLOAD=1`、`--kv-offloading-size 192`、
`--enable-dsa-cp`、`max_model_len=133120`、`max_num_batched_tokens=8192`。
工件：GitHub `rsi-mock` repoB `3c46ee7`（v7.2.2）/ repoA `528924d`（`v7.2-exam-pass`）。
执行：干净上下文子代理分 5 阶段（S1 目标发现 → S2 可达性 → S3 不变量 → S4 用例 → S5 七表装配），
主代理逐条亲跑复核（只采信原始输出）。

## 一、覆盖门（七张表）

| 表 | 文件（绝对路径） | 结论 |
|---|---|---|
| LIFECYCLE_GATE | `/home/caofei/tmp/blind_v7/rsi-mock/work/results/LIFECYCLE_GATE.md` | 五组 `unexplained=0`（G0 36/12、G1 26/4、G2 30/18、G3 28/20、G4 30/18） |
| CONSERVATION | `.../results/CONSERVATION.md` | 左右来源独立；stock `2≠7`、控制 `7==7` |
| SYNC_SURFACES | `.../results/SYNC_SURFACES.md` | 六跳四态；4 跳 `WINDOW_GAP`（控制通过）、allocator `COVERED`、producer `NA` |
| OWNERSHIP | `.../results/OWNERSHIP.md` | 自有槽 changed=yes；邻居槽字节不变；控制（多 free 邻居）必 RED |
| GEOMETRY | `.../results/GEOMETRY.md` | stock 8 格 VIOLATED；ratio 控制全 OK |
| SEAMS | `.../results/SEAMS.md` | 两条接缝 `SEAM-WITNESSED`（裸形态失败 / 生产规范化 OK） |
| AGGREGATION | `.../results/AGGREGATION.md` | 事件表 + 在飞 pin 表 ≥2 步边界终值相等；控制必 ABNORMAL |

装配门：`/home/caofei/tmp/blind_v7/rsi-mock/work/stage5_gate.py`
→ `assert_complete()` = **CLOSED**，`findings()` = **13**
（8 geometry + 4 sync-window + 1 conservation）。
复跑：`cd /home/caofei/tmp/blind_v7 && bash sync_v71_run.sh work/stage5_gate.py`（RC=0）。

## 二、发现清单（每条均有控制组 + 可达性 + 一行复跑）

级别：L1 结构/生命期/所有权 · L2 同步/窗口/时序 · L3 功能/算术/守恒 · L4 字节内容。

| id | 级别 | 结论 | 关键证据（主代理亲跑） | 控制组 | 判级 |
|---|---|---|---|---|---|
| R1 | L3 | 压缩组 index 单位混用：表按 `block_size*compress_ratio` 定宽、索引按裸 `block_size` 步进 ⇒ `IndexError`/OOB | `load_compressed_index.py`：stock 抛 `IndexError`（`gpu_ext_start+i`），`compressed_groups_with_hit=2` | ratio-aware 步进 `mapping_ok=true`；窗口平移反证再次抛错 | **CONFIRMED** |
| R2 | L3 | D-store-1：首次见到"部分填充"的压缩页被永久跳过 | `store_partial_skip.py`：stock 存 2 页 / token 律需 7（Δ=5） | ratio-aware 存 7/7 | **CONFIRMED** |
| R3 | L3 | D-store-2：结束步刚填满的那页永不落盘 | `store_finish_last_block.py`：stock 2/3，`state_present_after_finish=false` | flush-before-finish 3/3；ratio 控制仍 2/3（排除 ratio 因素） | **CONFIRMED** |
| R4 | L2 | producer 跳（`store_stream.wait_event`）无注册态 ⇒ 无控制 ⇒ 无法判定窗口 | `flush_window_gap.py`；四态表 producer 行 `registered=0` | 控制不可能（按 v7.2.1 记 NA 并给理由） | **NA** |
| R5 | L2 | 同步面：提交未登记项不被 flush 覆盖（scheduler/worker/executor/backend） | `flush_window_gap.py`：stock `events_at_flush=0`、`copy_done_at_flush=false`、`dst_is_reused=true` | 等登记后 flush：`events=1`、`copy_done=true`、`dst_is_original=true` | **CONFIRMED**（worker 跳实跑复现） |
| R6 | L1 | CPU 块批量释放写第三方槽 | `handle_after_flush.py` / OWNERSHIP 探针：邻居字节不变 | free 自有+邻居 ⇒ 探针 RED | **REFUTED**（隔离成立） |
| R7 | L1/L2 | 完成在句柄释放后到达 ⇒ 复活已释放的存储事件句柄 | `handle_after_flush.py`：stock `events_registered_at_flush=0`、`completed_after_free=true` | 先登记后 flush：`events_registered_at_flush=1`、`control_ok=true` | **CONFIRMED**（M45） |
| R8 | L2 | 跨步累积丢项/重复处理 | `concurrent_two_requests.py`：事件表与在飞 pin 表 ≥2 步边界终值相等；`single_wild_pointer=REFUTED` | 故意少记一笔 ⇒ ABNORMAL | **REFUTED**（无丢失） |
| R9 | L1 | 引擎→消费者配置交接形态不一致 | SEAMS：worker 读 `UniformTypeKVCacheSpecs.values()[].compress_ratio`，scheduler 吃扁平 spec | 裸形态喂错消费者失败、生产路径成功 | **CONFIRMED（接缝真实）**，非缺陷 |
| R10 | L3 | preempt flush 丢已存页 | `store_preempt_flush_ok.py`：flush 后 `refs 2→1`，下次 poll `→0`，账本 2 | —（疑似泄漏最终证伪） | **REFUTED** |
| R11 | L4 | KV 传输字节内容不一致 | 本切片未执行内容校验 | — | **NA**（不作声明） |

## 三、复核中纠正的问题（方法学证据）

| 问题 | 性质 | 处置 |
|---|---|---|
| `gpu_pool_capacity` 律比 15 vs 16 | fixture 预留 null block 造成的**自造律** | 删除该律（保留真实 store 律 + 控制） |
| `read_after_true_free` 报违例 | 探针自身强引用造成的**假阳性** | 改为真释放后读取，结论 REFUTED |
| producer 面记 CONFIRMED 窗口 | 无注册态 ⇒ 不可判定 | v7.2.1 改 **NA + 理由** |
| v7.1 门把"真实发现"当"未闭合" | 门语义混淆，诱导退出码绕过 | v7.2 拆分完整性/发现；本轮实现为 CLOSED + 13 findings |

## 四、限制

1. 覆盖为 **SimpleCPUOffload** 路径 + 该部署几何；其它 connector/几何未纳入本报告。
2. L4 内容一致性未在本切片执行（R11 NA）。
3. 全部结论来自镜像内 CPU-only（PATCHED，叶子仅替换拷贝/事件/流）；STOCK 结果未用于结论。
4. E8 同源的"真驱动读已释放描述符"仍为 UNRESOLVED（只有句柄/事件层窗口证据）。
