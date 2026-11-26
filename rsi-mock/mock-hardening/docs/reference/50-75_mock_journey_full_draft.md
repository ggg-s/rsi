> **去敏参考副本**：本文与方法相关的结论保持原样；内部的地址、账号、绝对路径、
> 工单关联已移除。权威版本是内部主仓中的同名文档（编号不变）。

# 50-75 · 910B Mock 全历程草稿（vllm 0.23 → 0.30 → GLM → Mooncake/SMG → 长稳/性能/覆盖）

> **文档定位**：这是**草稿层**，按时间顺序把做过的事记全，供后续泛化抽取。
> **不看代码细节**，只看：**每一阶段要回答什么问题、用了什么手段、撞到什么墙、墙的真相是什么**。
> **配套文档**：`50-76_mock_distillation_playbook.md`（蒸馏手册，可复用判据）+ `50-77_next_version_recipes.md`（换版本/换模型执行清单）。
> **原始素材**：851 条用户消息 / 80655 行会话记录 + 69 个提交 + 117 篇 docs + 112 篇 memory。

---

## 一、规模基线（截至 2026-11-05）

| 维度 | 数量 |
|---|---|
| docs 文档 | 117 篇（编号到 50-74） |
| memory 文件 | 112 篇（含 5 类 type） |
| 脚本 | 124 个 |
| mock 模块 | 21 个 |
| 测试文件 | 47 个 |
| Python 代码 | 46137 行 |
| git 提交 | 69 个 |
| 本机全量回归 | 1226 passed + 1 skipped |
| 上游缺陷登记（UP-xxx） | 10 条 + 候选 RB 行 |

**覆盖对象**：vllm-ascend 0.23（DSV4 / GLM-5.2 / C48-SMG 三种部署形态）、vllm-ascend 0.30（同源适配）。
**不覆盖**：算子数值精度、性能数字、真实 RDMA、多物理节点、真 NPU 运算。

---

## 二、阶段演进（按"要回答的新问题"划分，不是按代码模块）

### 阶段 0 · 可行性论证与信息收集（2026-09-12 前后）

**问题**：能不能在普通 ARM 机器上、不装 CANN、不挂 davinci，把 vllm-ascend 跑起来并验证功能？

**手段**：远端探针（真机容器）采集真实源码、真实启动参数、真实日志；写 `01_feasibility_and_questions.md` 与 `04_preconditions_and_requirements_checklist.md` 把所有前提逐条列清。

**产出**：路径 B 三件套（`mock_torch_npu` + `mock_acl` + `mock_hcom`）+ 16 项系统需求（SR1-SR17）+ 7 个模糊地带决议（C10-C16）。

**关键决议（后续全部依赖）**：
- 假权重 v2「写满方案」——结构参数全真值，只缩 5 项纯性能参数
- 权重不真申请、**KV cache 真申请真搬**（≥10GB，格式贴近真实 MLA）
- mock 层只到 vllm 层，host 层不动
- **`vllm_ascend_C.so` 允许改**（它属硬件桥接层，非业务逻辑）

---

### 阶段 1-2 · 硬件 mock 打底（"跑起来了"）

**问题**：让 P/D 分离推理真的跑通，产出 token。

**手段**：
1. `mock_torch_npu` 伪装 PrivateUse1 backend（device 字符串、分配器、算子 dispatch）
2. `mock_acl` 伪装 aclrt 运行时（内存、stream、event）
3. `mock_hcom` 伪装 HCCL（组通信记账）
4. 假 opapi（`libopapi.so` 假实现）让 `vllm_ascend_C.so` 的 `EXEC_NPU_CMD` 宏有东西可 dlsym

**撞的墙（本轮最贵的一课）**：**69 个 op 走 4 条不同的路**——36 个经 `EXEC_NPU_CMD` → `dlsym libopapi.so`；10+ 个静态链接直调 `libascendcl.so`/`libruntime.so`；少数调自研 `libvllm_ascend_kernels.so`。**只拦一条路，另外三条会静默漏过**。

**四次数字全错的教训**：内存水位、blocks 数、页大小、并发度，四个数一开始都算错，靠真跑日志逐一对平（`42293 × 808297 B = 31.84 GiB` vs 实测 32.00 GiB，误差 0.51%）。

**三个只有真跑才暴露的脚本坑**：`${2:-{}}` 花括号展开截断 JSON、`MOCK_AUTOLOAD=1` 污染辅助 python 的 stdout、异常输入状态码被 proxy 改写。

---

### 阶段 3 · KV 传输与 P/D 分离（"KV 真的是搬过去的吗"）

**问题**：KV 从 P 到 D，走的是什么通路？数据真的对齐吗？

**手段**：
- C12 决议：unix socket 控制面 + shm 数据面零拷贝
- Mooncake 连接器在 mock 下要"看起来完全像真的"——`_DummyStore`、`local.hstore`、`npu_ipc_engine` 等旁路
- `contract.on_transfer` 挂点 + `FakeEvent` 记账

**关键辨析**：真源码 `multi_connector.py:297` `save_kv_layer` 对子连接器**广播** ⟹ Mooncake（P→D 跨进程）与 CPUOffload（本机 NPU↔CPU）是**两条并行独立通路**，**不是**「NPU→CPU→网络→D」串行多跳。这个认知错了会导致校验挂在错误的链路上。

---

### 阶段 4 · 绕过与停机纪律（"能不能反复起停"）

**撞的墙**：`kill -9` 强杀 mock 实例 → `/dev/shm` 累积 1463 个 `mock_kv_*` 段 → 新实例 `RuntimeError: Engine core initialization failed` + `45 leaked shared_memory objects`（45 = 43 层 + 2）。

**真相**：TERM 实测 0 秒退净 + shm 归 0 ⟹ **正确停法 = TERM / Ctrl-C，禁 kill -9**。

---

### 阶段 5-6 · 加严校验体系（转折点：项目负责人连续三次追问）

**这是全项目最重要的一次方向修正，不是我们自己想到的。**

项目负责人原话三连：
1. 「你不用关注是否减少了多少，你应该关注的是**传输后是否正确**」
2. 「我要求的是这里是**强校验**。因为 mock 一定要做好校验，**否则生产出问题就晚了**」
3. 「PD 分离 + KV 卸载到 CPU 时，kv cache 不需要在多个位置校验吗？**有没有可能是 vllm 代码有问题导致 kv cache 有问题？**」

**手段：校验器分层**
`contract._VALIDATORS` 只装 4 个（cv1_move / cv2_identity / cv3_order / cv4_addressing）——它们的入参含字节。而**内容校验（CV1-content）、结构校验（CV7）、决策校验（CV8）入参不含字节/结构** ⟹ 只能走**独立可选挂点**。这条约束在换版本时会反复出现：**先问"这个校验器需要的输入，真源码在该挂点给了吗？"**

**最危险的失效模式：校验器自己造假判据（三个实例）**

| 实例 | 表面 | 真相 |
|---|---|---|
| CV7 组数 43 vs 44 误报 | 判 FAIL 像真缺陷 | D 侧多一个 MTP 层是**预期现象**，真源码 `zip` 谁短按谁 |
| CV7 dtype 比对 188 项列表 | 有模有样、单测全绿 | 真源码 `use_compress` 分支**根本不构建这个列表** ⟹ mock 自己发明的 |
| CP55 反应口径假 PASS | grep 到关键词 | 撞上**注入自己打的描述行** |

**★沉淀判据：凡"校验器使用的字段，真源码在该处根本不产生" ⟹ 先怀疑自己，而不是怀疑源码。**

**"进程内全绿 ≠ 真部署可用"的决定性事件**：CV7 跨进程声明通道第一版包错宿主类（按文件名猜 `MooncakeConnectorWorker`，实为 `KVCacheRecvingThread`）⟹ 进程内单测全绿（本机无 vllm 包，真类不加载），**真部署静默失效**。补救 = **ast 静态核验** + 真三类部署 + 反证。

**假阴性同样要搜**：offload 通路 `p4_ops.cv1_batch`/`cv2_identity` 是恒返 True 的空桩——"接了钩子但钩子不校验"。**挂点存在 ≠ 校验生效。**

---

### 阶段 7-8 · K8s 式部署验证 + 故障注入（"单进程过了，真三进程呢"）

**手段**：`e2e_acceptance.sh`（一键复跑，带 exit code）+ `fi_acceptance.sh`（故障注入真部署）+ `matrix_acceptance.sh`（合一/分离四态矩阵）+ `start_multi_pd.sh`（1P2D/2P1D 拓扑）

**六个只有真跑才暴露的缺陷**：`set -e` 继承 / proxy 用 healthcheck / KV 端口预检 / banner 污染 stdout / `setsid $!` 不可靠 / 残留实例占端口。

**FI 判据修正（最重要发现）**：FI 判据**不是**「HTTP 请求失败」而是「**注入 ⟹ 真源码按自己逻辑反应**」。实测 CP51 注入后真源码 raise，但 D 端回退重算 ⟹ **HTTP 仍 200**。

**CP54 的误判纠正**：初判"结构性不可达 ⟹ SKIP"，实测推翻——真部署 `--kv-transfer-config` 是 MultiConnector，第二个连接器就是 `SimpleCPUOffloadConnector`（10GiB），`NPUDmaCopyBackend` 确在跑。终值改为诚实 **FAIL「注入未触发」**。
**★判据：「grep 无命中」≠「不存在」；「gate 关着」≠「不该测」。该测但没测到 = FAIL，不是 SKIP。**

**NA 纪律的由来**：PD 合一 × FI 注入矩阵——合一模式 KV 传输 0 笔，FI 注入点全在 KV 链路 ⟹ 注入不可能触发。标 **N/A** 且必须给**亲验四证据**。
**★最危险标签是 SKIP——它把"没测"包装成"不用测"。**

---

### 阶段 9 · 上游缺陷登记与越界盲区（"到底是 mock 的 bug 还是 vllm 的 bug"）

**问题**：`IndexError: index N is out of bounds for axis 0 with size 2` 是谁的错？

**手段：源码级等价证明**
- 真源码 `block_table.py:47` `max_num_blocks_per_req` 除 `compress_ratio`，但 slot-mapping kernel 的 `virtual_block_size` 未乘 `compress_ratio` ⟹ 越界
- mock `_compute_slot_mapping_cpu` 与真源码**逐行等价** ⟹ mock 零干预这些量 ⟹ **真机同几何同样越界**

**★认知纠正**：「numpy 索引必崩」**是错的**——block-table 已 `reshape(-1)`，列越界会**静默读到邻请求的块**，只有跨整表才抛异常 ⟹ 该缺陷是"双重巧合"才被发现。

**越界检测盲区矩阵**：穷举地址源头 → 覆盖率反用 → 负载变形 → 差分对照，四手段补全。
**★判据：「不用 mock 加 assert 能否发现」是判断"这是不是 mock 该抓的"的最佳问句。**

---

### 阶段 10 · 换版本 0.30（"上一版能零成本绕过的路径，这一版还是吗"）

**撞的墙（两次都是"清单被绕过"）**：

| 形态 | 实例 | 后果 |
|---|---|---|
| 帧名清单 | `_WEIGHT_LOAD_FRAMES` 的 `load_model` 过宽 | 误伤 v0.23 `_mtp_hidden_buffer`（128MiB） |
| 手抄符号清单 | fake opapi 需手抄 v0.30 新增 aclnn 符号 | 漏 25/26 个 ⟹ regress 卡在 `aclnnVllmAscendQuantLightningIndexerV2Metadata` |

**0.30 的根因**：它**没有改"拦截语义"**，而是把原本隐式零成本的路径变成**真分配、真拷贝、真新符号**（`device_loading_context` 把幂等 `.to()` 改成 `empty_like + copy_` ⟹ 单 worker 仍占 96GiB；P+D 叠加超 600GiB cgroup ⟹ **内核 OOM kill，不是"卡死"**）。

**★蒸馏判据（换版本第一问）**：
> 上一版能"零成本绕过"的路径，这一版还是零成本吗？
> 判据只认三类：**语义上下文**（张量设备谓词）/ **结构性入口**（唯一入口宏）/ **大操作阈值**。
> 名字清单**只能作兜底层**，且必须写明"未命中即什么行为"。

---

### 阶段 11 · 换模型 GLM-5.2（"架构是模型无关的吗"）

**手段：差异四类分类法**
1. **注意力后端**：GLM 有 `index_topk`、无 `compress_ratios` ⟹ SFA 稀疏（`sfa_v1.py`）；DSV4 有 `compress_ratios` ⟹ MLA。**这是决定性结构差异**
2. **KV cache 布局**：GLM(C8) 2~3 张量；DSV4(MLA) 最多 4 个 ⟹ 直接影响 CV7 分桶方式
3. **量化与权重命名**：GLM w4a8c8 + `scale_bias` 第 4 后缀；DSV4 `w1/w2/w3`
4. **几何与 offload 形态**：GLM 78 层 / PP=4 / `AscendStoreConnector`

**★意外收获**：三层拦截（帧名判据 / `fake_impl` 自动绑假值 / `EXEC_NPU_CMD` 自动扫）**与 model_type 无关** ⟹ **零改动**。真正阻塞只有两处 `gen_config`/`verify` 的 DSV4 硬编码断言。
⟹ **好的 mock 架构是模型无关的；绑定模型的地方才是要改的地方。**

**教训**：「能对齐」≠「已对齐」；**降尺度不是免费的**。

**真因（认知纠正）**：mock 慢**不是**因为"算子都没 fake"，而是 **torch 标准算子被 CPU 真算**（实测栈 `at::native::add_kernel`）⟹ **NPU 的活儿落到 CPU 上真算 = 违背宗旨**。

**三档口径固化**：`1:1`（首选）/ `SCALE_<param>:<target>`（只缩性能/规模）/ `TOGGLE_<flag>:<on|off>`（开关暴露路径，不缩功能）。

---

### 阶段 12 · 假权重 v1 → v2（"缩放会改控制流"）

**原话链**：
1. 项目负责人先问「全量模型 vs 小权重，对测试逻辑有没有区别？」
2. 自己给出判断：「如果会影响 vllm 的逻辑…**特别是一些 moe 层级**…不能影响 vllm 中执行的代码逻辑」
3. 最终定案：「**执行次数也必须和硬件一样**」

**技术因果链**：
- `n_routed_experts` 变小 ⟹ 影响 MoE MC2 mask 走法 ⟹ 走不进"非 MC2 路径"
- `num_hidden_layers` 变小 ⟹ PP/EP 切分比例变 ⟹ 段间张量形状与通信次数全不同
- `max_num_seqs`/`max_num_batched_tokens` 变小 ⟹ 调度器 batching 组合空间塌缩

⟹ **缩放的不是"数据量"，是"控制流"。**

**★蒸馏判据**：凡"影响循环次数 / 张量 shape / 分支走向"的参数，必须真值。判据问句：**缩了这个参数，代码走的路径还一样吗？执行次数还一样吗？**

---

### 阶段 13 · 真库接入（"只 mock 伸向硬件的手"）

**架构裁定（2026-10-23）**：**vllm-ascend 里对 mooncake 的调用不再 mock，真 import 真跑库**；不做真 RDMA、不做多物理节点；**质量第一，不许为耗时降验证，真库跑不通必须显式 FAIL 不得退回假库**。

**三档分层（以"这一层是否被替身"为轴）**：

| 档 | 内容 |
|---|---|
| 层1 | standalone 真 mooncake（master/engine/store 黑盒），观测真实库行为 |
| 层2 | vllm(mock) 进程内真 import 真 mooncake，P/D 跨进程真传 KV |
| 层3 / asc 档 | `USE_ASCEND=ON` 真编 `AscendDirectTransport`，只把 HIXL/ADXL/`aclrt*` 换成假实现 |
| 全 mock 档 | 自然保留；失败显式标 FAIL/NA |

**C1 三级反证**：改真 C++ 源码 → 重编 → **测试必须 FAIL** → 还原 md5 → 全绿。

**★这条纪律抓出三类"假绿灯"**：
1. `pip install --target` **不覆盖已有同名 .so** ⟹ 毒化版从未真正替换
2. 缺 `EXE_LINKER_FLAGS` ⟹ wheel 无产出 ⟹ 装配沿用旧 .so ⟹ **无区分度**
3. **毒化点选错**：`timeout=0` 在 fake 即时返回 COMPLETED 下**结构不可达** ⟹ 判据要从 `COMPLETED ==` 改成 `!=` 才逼得出 timeout 路径（v1→v4 四轮才收敛）

**★另一层陷阱**：layer2 毒化时 **L1 仍 PASS**，因为 D 端 recompute 消化了 KV 失败 ⟹ **功能判据不可用，必须看 L2 笔数与 rc**。

---

### 阶段 14 · C48-SMG 1:1（"生产参数 1:1 能不能跑"）

**来源**：真实配置包 `生产配置包（GLM5.2 w4a8c8，C48-SMG 形态）`，P 侧 DP2×PP4×TP2、D 侧 DP8→DP16×TP2。

**★关键误诊反转**：反复拉起失败一度归因「资源不足」，**实为 <id> 显存压缩引入的确定性回归**——`torch.zeros_like(tensor)` 命中 lazy 分支后走 `torch.empty(*args)`，而 `args[0]` 是 Tensor ⟹ TypeError；普通档形状未达 `kv_big` 阈值故不崩，**1:1 超大形状才确定性触发**。

⟹ **"资源不足"是最容易的甩锅结论**，必须用确定性实验（缩放形状看是否复现）证伪。

**路径**：先减半（P2/D8）跑通 → 升 D16、P4 → 加 SMG 验证。
**价值**：从"我们自己编的假参数"升级到**生产参数 × 生产库 × 生产连接器**三重 1:1。

---

### 阶段 15 · SMG 真实网关（"只有真跑才暴露的四个坑"）

1. **慢启动竞态（核心）**：SMG 从 D 未监听就一直探 `19201/health`（30s × 18~20 次），激活时间晚于 e2e 判就绪 **28 秒** ⟹ 503 `no_available_workers`；被误诊为"coordinator 死亡"，实为门 FAIL 后 `trap cleanup` 收尸的连带现象。
   ⟹ **修法：e2e 必须以 SMG 日志 `Activated` 为准，不是 `/v1/models` 返回 200。**
2. **自噬清理**：补丁脚本用 `ps | grep smg` 清理，命中自己刚拉起的 `smg launch` 并 kill -9 ⟹ 改按最终进程名 `[smg::router]` 匹配，且只在启动前清一次。
3. **端口撞车**：旧残留 SMG / `mooncake_master` 占 18000/50051/9003；并发多实例也撞。
4. **误杀风险**：`pkill` 打到宿主真机 VLLM —— 核查后确认容器独立 PID 命名空间，生产 4 个 DP rank 完好。

---

### 阶段 16 · 12h 长稳打流（"跑一次和跑一天是两件事"）

**手段**：1:1 C48-SMG × 真实 SMG × LongCodeBench 12h 常驻打流（路线 B：时长门 + 崩溃如实暴露 + 引擎/SMG 常驻）。

**关键设计**：时长门而非轮次门；崩溃不重试掩盖，如实暴露；引擎不重启（重启就测不到累积性 bug）。

**`pkill -KILL` 致 worker 分片不落盘**：最终发现主因是 **vllm 内部立刻强杀**而非外部清理。⟹ **工具链自己也要被验证。**

---

### 阶段 17 · 性能与内存治理（"四次直觉全被推翻"）

| 初判 | 被什么推翻 | 真相 |
|---|---|---|
| "decode 慢，76% 是真源码计算" | 叶帧 self-time 分析 | **85.8% 是 mock 守卫自身**（`__torch_function__` 只是外壳），vllm 真前向仅 **13.3%** |
| "KV 占内存大是 dup 误测" | `du --block-size=1` | 确实大；但 `kv_lazy_hits=0` 根因是 **mock 闭包 late-binding bug**（循环变量定格为 `full_like`）⟹ lazy 对所有工厂失效 |
| "glibc arena 可 trim" | `malloc_info` | glibc 只管 619 MB |
| "Python 大 bytes 占 8GB" | `gc.get_objects()` | 只见 2.23 GB，且大张量 `nbytes=0` |

**最终结论**：7~14 GB 是 **torch CPU allocator 的 mmap 段 + C++ 侧持有**；`Private_Dirty==Anonymous==Referenced` 表明**页被写过且仍被引用** ⟹ **全零 ≠ 可回收**；形状 6144 是 1:1 真值**不可缩**。

**压税顺序（重要）**：先实测守卫 29µs/op vs CPU 真算 9.2ms ⟹ 省 99.7% ⟹ **守卫不能砍**；`zero_()` 的 28µs 经源码核查（`logits[..., -num_pad:] = -inf` 会原地写脏 buffer）⟹ 改为**默认关的开关** `MOCK_BIGOP_STD_POOL_SKIP_ZERO`。
⟹ **优化前先量，砍之前先查副作用**。

**图化尝试的负结论**：真机 decode 走捕获/回放（78 层只跑一次），mock 的 `NPUGraph.replay()` 是空壳 ⟹ 每 token 重跑；但 mock 无 NPU 可"编"、且 **KV 由 forward 内 attention 写入**（砍 forward 断 KV 链）⟹ **判定不可照抄**。

---

### 阶段 18 · 覆盖闭环（"从跑过了到证明覆盖到了风险"）

**内在逻辑（一句话）**：
- 单次跑通 ⟹ 只说明**路径可达**
- 覆盖率 ⟹ 说明**哪些分支没被碰到**
- 执行轨迹 ⟹ 说明**碰到的分支里 mock 是否喧宾夺主**（正是 decode 归因用的方法）
- 风险×覆盖矩阵 ⟹ 把两者按「危险度 × mock 可检测度 × ROI」排序形成闭环

**产物链**：`risk_registry.tsv` → 桶调度 `e2e_risk_profiles.sh` → 矩阵 `risk_match.py` → 门 `check_risk_gate.sh`。
round-1 终态 `PASS=6 / FAIL=1(UP-004) / NA=3`；strict 下 UP-004 未闭环被门拒 **RC=1（不静默放行）**。

**5 源风险识别法**：
1. **覆盖率反用**（missing_lines/branches = 结构性盲区；5890 PUSH 该逼）
2. **语义模式扫描**（A-cdiv 4925 / A-zip 160 / A-ptr 45 / B-except 10 / E-close 732）
3. **历史缺陷归纳**（UP-001~010 归纳成风险族规律再外推）
4. **差分对照**（v0.23 vs 0.30、真机 vs mock 的覆盖差异处 = 版本敏感点）
5. **关键执行链锁定**（C48-SMG 生产档实际链上仍 missing 的行 = 最高优先）

**C++ 覆盖**：gcov 重编 7 个 .so；`mooncake_master`/`client` 因容器不装 CANN 且链真驱动而 rc=1 ⟹ **诚实标为不可测，不是"插桩失败"**。

**ASan（最新一层）**：只插桩 mooncake 自身 7 库，搭在 asc 档分层上，默认开 `MOCK_ASAN=0` 可关。
三坑已定论（`LD_PRELOAD` 顺序 / `MOCK_AUTOLOAD` × torch 的 `cxa_throw` 冲突 / F19 挤队伍尾）。
E2E 实测 TP=2 P/D 分离：5/5 HTTP 200、报告 0 个、maps 证实 5 库真实加载。

---

## 三、时间线与"项目负责人干预"地图

| 时间 | 事件 | 性质 |
|---|---|---|
| 2026-09-12 | 项目启动，MVP 锁定 DSV4 | 决策 |
| 2026-09-14 | 「执行次数也必须和硬件一样」 | **方向纠正**（废 v1 精简方案） |
| 2026-09-15 | 「仅限调用硬件实现的接口」可原地替换 | 边界授权（方案 B） |
| 2026-09-18 | 再次确认 v2 写满方案 | 决议固化 |
| 2026-09-20 | 「权重不真申请，但 KV cache 要真申请，10G 可接受」 | **边界裁定** |
| 2026-09-22 | 三次追问"传输后是否正确" | **方向纠正**（催生加严校验体系） |
| 2026-09-24 | 「建跨进程声明通道」 | 拒绝自洽，要求真比对 |
| 2026-10-12 | 「禁止硬编码名字清单，要根治」 | **架构级裁定** |
| 2026-10-12 | 「代码本地改，别逐条 ssh」 | 工作方式纠正 |
| 2026-10-22 | E2E 分层 + 风险×覆盖闭环 | **新需求**（催生覆盖闭环） |
| 2026-10-23 | 「只 mock 伸向硬件的手」 | **架构裁定**（真库接入） |
| 2026-11-04 | 「默认开 ASan，能做开关」 | 新增能力 |
| 2026-11-05 | 「总结 + 泛化，像蒸馏一样」 | 本次请求 |

**规律**：项目负责人的每一次干预都**不是给方案，而是给判据或边界**。方案是我们自己设计的，但判据三番五次被项目负责人纠偏——这说明**"自己觉得对"和"判据真的对"之间有系统性差距**。

---

## 四、这一路最贵的五个"真相"

1. **绿 ≠ 对**。全绿只证明"你测的那些断言没触发"，不证明"你测的是对的东西"。唯一自证方式是**改真源码必 FAIL**。
2. **清单必被绕过**。凡是名字清单，下一次 vllm 升级就会绕过去。名字清单只能作兜底层。
3. **NA 是最危险的标签**。它把"没测"包装成"不用测"。SKIP 更糟。
4. **接口签名能对上不等于语义一致**。`torch.zeros_like(x)` 在 lazy 分支里走 `torch.empty(*args)`，签名没变、语义崩了，只有 1:1 超大形状才触发。
5. **优化前先量，砍之前先查副作用**。四次直觉全被数据推翻；守卫看起来贵，实际省了 99.7%。

---

## 五、这张草稿怎么用

- **要提炼判据** → 读 `50-76_mock_distillation_playbook.md`（从本文抽出的可复用规则）
- **要换版本/换模型** → 读 `50-77_next_version_recipes.md`（按顺序执行的清单）
- **要查某条细节的原始依据** → 本文每段末尾的判据句都对应一个 memory 文件或 docs 编号
- **要重跑历史某阶段** → `docs/00_NAVIGATION.md` 按工作流程 6 项定位

---

**草稿状态**：本稿基于 851 条用户消息 + 69 个提交 + 117 篇 docs 通读后写成。**这不是最终形态**——它依赖"我记得的情况"，下一轮换版本时应该用新数据回来改它（活地图，不是圣经）。
