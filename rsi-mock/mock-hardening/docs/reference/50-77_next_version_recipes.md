> **去敏参考副本**：本文与方法相关的结论保持原样；内部的地址、账号、绝对路径、
> 工单关联已移除。权威版本是内部主仓中的同名文档（编号不变）。

# 50-77 · 下一次换版本/换模型/换库的执行清单

> **文档定位**：这是**操作层**。`50-76` 说"为什么"，本文件说"先敲哪条命令、先看哪个文件"。
> **用法**：接到新任务时，先判类型 → 打开对应章节 → 按顺序执行 → 每步勾掉 → 卡住时回 50-76 查判据。
> **原则**：**不跳步**。跳过的步骤会在后面变成两倍返工。

---

## 零、判定任务类型（第一件事）

| 症状 | 类型 | 去 |
|---|---|---|
| 要换 vllm / vllm-ascend 版本（0.23 → 0.31 等） | **A 换版本** | §一 |
| 要换模型（DSV4 → Qwen3-Next / 其他） | **B 换模型** | §二 |
| 要接一个新的 C++ 库 / 网关 / 组件 | **C 换库** | §三 |
| 要换部署形态（1P1D → 多 P 多 D / 生产配置 1:1） | **D 换形态** | §四 |
| 只是现有功能出问题 | **E 排障** | §五 |
| 要补覆盖 / 找新风险 | **F 覆盖迭代** | §六 |

**混合情况**：按最"上游"的那个类型先做。例如"换版本 + 跑 GLM"→ 先 A（版本）后 B（模型）。

---

## 一、A 换版本

### A-1 · 拿到新版本的真源码，落地本地

```bash
# 1. 容器/远端拿整包（不要在远端逐行读）
docker cp <container>:/vllm_ascend_src <tmp>/v031_src
scp -r ... <工作区>/.../mock_910b/vllm_ascend_src_v031/

# 2. 记录基线
find ... -name '*.py' | wc -l
md5sum 关键文件 > <tmp>/v031_baseline_md5.txt
```

**为什么**：项目 内部工程规范 强制"代码本地改，一次性同步"。且本地旧档与容器真实源码 md5 曾不一致。

### A-2 · diff 出「哪些入口变了」

```bash
diff -rq vllm_ascend_src vllm_ascend_src_v031 | head -50
```

**重点看三类目录**：
- `csrc/`（C++ 桥接层，`torch_binding.cpp` 的 op 注册）
- `attention/`（后端选择逻辑）
- `worker/`（内存分配、KV 布局）

### A-3 · ★核心检查：哪些"零成本绕过"变成了"真分配真拷贝"

**这是换版本第一问，别急着跑测试。**

```bash
# 搜可疑模式
grep -rn "empty_like\|copy_\|\.to(" vllm_ascend_src_v031/vllm_ascend/ | grep -i "weight\|load\|context"
grep -rn "device_loading_context" vllm_ascend_src_v031/
```

**对照表**（v0.23 → v0.30 实测）：

| 模式 | v0.23 | v0.30 | 后果 |
|---|---|---|---|
| 权重 `.to(device)` | 幂等，零成本 | 改成 `empty_like + copy_` | 单 worker 96GiB |
| 加载上下文 | 隐式跳过 | `device_loading_context` 显式 | P+D 超 600GiB cgroup |
| 结果 | — | **内核 OOM kill** | 看起来像"卡死" |

**判定 OOM vs 卡死**：
```bash
# 容器内
grep -i "oom" /sys/fs/cgroup/memory.events
cat /sys/fs/cgroup/memory.max
```

### A-4 · 重扫结构性拦截入口

```bash
# 1. op 注册入口还在吗
grep -n "direct_register_custom_op\|EXEC_NPU_CMD\|TORCH_LIBRARY" vllm_ascend_src_v031/csrc/torch_binding.cpp | head -30

# 2. 权重加载入口还在吗
grep -rn "def create_weights\|def get_weight\|def load_weights" vllm_ascend_src_v031/vllm_ascend/

# 3. KV 角色字段还在吗
grep -rn "kv_role\|kv_producer\|kv_consumer" vllm_ascend_src_v031/ | head
```

**若入口名字变了**：改 mock 里的名字，但**保持判据性质**（别退回名字清单）。

### A-5 · 符号表自动重扫（禁手抄）

```bash
# 真库要求哪些 aclnn 符号
nm -D <真库.so> | grep ' T ' | grep aclnn | awk '{print $3}' | sort > <tmp>/required.txt

# 假 opapi 提供了哪些
nm -D <假opapi.so> | grep ' T ' | awk '{print $3}' | sort > <tmp>/provided.txt

# 差集 = 要补的
comm -23 <tmp>/required.txt <tmp>/provided.txt
```

**历史教训**：手抄漏了 25/26 个符号，regress 卡在 `aclnnVllmAscendQuantLightningIndexerV2Metadata`。

### A-6 · 冒烟跑 + **判据区分度验证（五步）**

```bash
# 1. 改一处真源码（选一个一定会影响功能的）
#    记录 md5
md5sum vllm_ascend_src_v031/<file>.py > <tmp>/before.md5
# 用 redit / Edit 改
# 2. 重编（若是 C++）
bash mock_910b/scripts/_mc_rebuild.sh   # 或对应重编脚本
# 3. 跑测试 —— 必须 FAIL
pytest mock_packages/tests/ -q 2>&1 | tail -5
# 4. 还原
md5sum -c <tmp>/before.md5
# 5. 再跑 —— 必须全绿
```

**★若第 3 步仍全绿 ⟹ 停下来，先查三类假绿灯**：
| 检查项 | 命令 |
|---|---|
| .so 真的替换了吗 | `ls -l --time-style=full-iso <so>` + `md5sum <so>` |
| wheel 真的产出了吗 | 看构建日志有没有 `EXE_LINKER_FLAGS`、wheel 文件时间戳 |
| 毒化点可达吗 | 加 `print`/日志，确认坏值确实走到断言 |

### A-7 · 全量回归 + 回写

```bash
python3 -m pytest mock_910b/mock_packages/tests/ -q     # 目标：全绿
```

**必须回写**：
- `mock_910b/docs/50-2x_stage_v0XX_mock_adaptation.md`（本版本适配记录）
- `memory/project/mock_910b_v0XX_mock_adaptation.md`
- `docs/00_NAVIGATION.md` 追加一行

---

## 二、B 换模型

### B-1 · 拿真 config，逐字段对照

```bash
# 真 config 从哪来：生产机 / 模型仓库 / 用户给的配置包
cat <真实>/config.json | python3 -m json.tool
```

**必查 12+ 个模型特有字段**（DSV4 例）：
`compress_ratios` / `compress_rope_theta` / `hc_mult` / `hc_eps` / `hc_sinkhorn_iters` / `index_head_dim` / `index_n_heads` / `index_topk` / `num_hash_layers` / `o_groups` / `sliding_window` / `swiglu_limit`

**换 GLM 时**：要查 `index_topk` 等 SFA 字段，**不要** `compress_ratios`。

### B-2 · 差异四类对照表（必须填满，不许空）

| 类别 | DSV4（旧） | GLM（新） | 影响 |
|---|---|---|---|
| 注意力后端 | MLA（有 `compress_ratios`） | SFA（有 `index_topk`） | 走哪个 attention 实现 |
| KV cache 布局 | 最多 4 张量/组 | 2~3 张量（`packed_kv`/`indexer_k`/`indexer_scale`） | CV7 怎么分桶 |
| 量化与权重命名 | `ffn.experts.w1/w2/w3` | `mlp.experts.N.{gate,up,down}_proj` + `scale_bias` | 假权重生成 |
| 几何与 offload | 43 层 / PP 不同 | 78 层 / PP=4 / `AscendStoreConnector` | 启动参数 |

### B-3 · 全仓 grep 硬编码（一定会漏一处）

```bash
# 全部一起搜，别只搜一处
grep -rn "deepseek\|DSV4\|43\b\|num_hidden_layers.*=.*43" \
  mock_910b/mock_packages/tests/gen_fake_weights.py \
  mock_910b/mock_packages/
```

**历史教训**：`gen_config` 和 `verify` **各有一处** DSV4 硬编码，改了一处走查没发现第二处，GLM 干跑才揪出来。

### B-4 · 假权重生成

```bash
python3 mock_910b/mock_packages/tests/gen_fake_weights.py --model-path <新路径> --verify
```

**判据**：
- shape 全真值（结构参数不许缩）
- 只缩 5 项纯性能参数：`max_model_len` / `max_num_seqs` / `max_num_batched_tokens` / `gpu_memory_utilization` / `max_position_embeddings`
- 逻辑 size vs 磁盘 size（sparse 打洞）

### B-5 · 干跑（dry-run）+ 真跑

**先干跑**（不真加载）验证 config 生成/校验，**再真跑**验证完整链路。
**GLM 的教训**：干跑才能暴露 `verify` 里的硬编码断言。

### B-6 · KV 校验器适配

CV7 的分桶方式依赖 KV 布局：
- DSV4(MLA)：4 张量 ⟹ 4 桶
- GLM(SFA C8)：2~3 张量 ⟹ 2~3 桶

**必须改 `cv7_structure` 的预期组数计算方式**，否则会误报（"43 vs 44" 类）。

---

## 三、C 接新库/网关

### C-1 · 先判"三档分层"里落在哪档

| 档 | 条件 | 判据 |
|---|---|---|
| 层1 | 库能 standalone 跑 | 有独立 CLI / 可黑盒观测 |
| 层2 | 库里被 vllm(mock) 调用 | 需要跨进程真传 |
| 层3 | 库底下还有硬件调用 | 需要真编，只换底层 |

### C-2 · 接之前先问三个问题

1. **这个库有容错吗？**（有的话，功能判据会骗你）
2. **它怎么表示"我起好了"？**（找它自己的日志，不是 HTTP 200）
3. **清理它的时候，怎么精确匹配进程？**（别用宽泛 grep）

**SMG 实例**：
- 有容错（重试 + 503）⟹ 必须看内部计数
- 日志 `Activated` 才叫起好，`/v1/models` 200 不算（差 28 秒）
- 进程名 `[smg::router]`，宽泛 `grep smg` 会杀掉自己

### C-3 · 建三色状态机 + NA 四证据

每次跑完每个用例必须产出 PASS / FAIL / NA，**NA 必须附四证据**：
1. 响应体字段
2. grep 0 命中（关键词要收紧，剔除自打日志）
3. `/dev/shm` 残留段 PID 对比
4. config 0 命中

### C-4 · 改真库必 FAIL（三段反证）

同 A-6 五步。**但库还要特别注意**：

```bash
# 装库时的坑：--target 不覆盖同名 .so
pip install --target <dir> --upgrade --force-reinstall <wheel>   # 或先 rm -rf
md5sum <dir>/<lib>.so                                            # 验证真的变了
```

### C-5 · 分层跑：层1 → 层2 → 层3

**不许跳档**。层1 不过就跑层2，出问题分不清是谁的错。

---

## 四、D 换部署形态

### D-1 · 先确定"不变式"是什么（决定怎么分桶）

| 形态 | 不变式 |
|---|---|
| P/D 分离 1P1D | 各自启动参数 |
| 多 P 多 D | 每实例独立 `kv_port`（步长 ≥ TP_SIZE，实测要 10） |
| C48-SMG 生产档 | DP/PP/TP 配比 + SMG 配置 |
| PD 合一 | 无 `--kv-transfer-config` |

### D-2 · 起停纪律

```bash
# 起：docker exec -d（无引号、无 -c）
docker exec -d <container> bash <script>

# 停：TERM，禁 kill -9
kill -TERM <pid>
# 验证 shm 归零
ls /dev/shm/mock_kv_* 2>/dev/null | wc -l    # 应为 0
```

**教训**：`kill -9` ⟹ `/dev/shm` 累积 1463 段 ⟹ 下个实例 `Engine core initialization failed`。

### D-3 · 1:1 优先，能 1:1 就不缩

```bash
# 1:1 跑不通用三档口径
1:1                                   # 真实参数（首选）
SCALE_MML:65536                       # 只缩性能
TOGGLE_MOCK_CHUNKED_PREFILL:0         # 开关暴露路径
```

**判据**：若必须缩，**记录"缩到哪个比例问题还在/消失"**——这是问题鲁棒性的关键证据。

### D-4 · C48-SMG 类生产配置

**实测顺序**：先减半（P2/D8）跑通 → 升 D16、P4 → 加 SMG。
**遇拉起失败先别归因"资源不足"**——用确定性实验证伪：

```bash
# 缩放关键形状，看是否复现
SCALE_<shape_param>:<half>   # 若半量不崩、全量崩 ⟹ mock 自身确定性回归，不是资源
```

---

## 五、E 排障（现有功能出问题）

### E-1 · 先分类：谁的问题

| 现象 | 先查 |
|---|---|
| `IndexError: index N is out of bounds` | 谁的形状？mock 的 slot-mapping 与真源码是否逐行等价？ |
| HTTP 500 | proxy 改写？还是真 500？直连 D 试 |
| 假死/不动 | OOM kill 还是真卡？看 memory.events |
| 校验器报 FAIL | **先怀疑校验器自己**（真源码在该处产生这个字段吗？） |
| 全绿但怀疑漏了 | 改真源码必 FAIL 验证区分度 |

### E-2 · mock vs 真源码归属判定

**黄金判据**：mock 在这条路径上**有没有干预关键量**？
- 若 mock 零干预 ⟹ 真机同几何也会错 ⟹ **上游缺陷**
- 若 mock 干预了 ⟹ 先查 mock

**实例**：slot-mapping kernel，mock `_compute_slot_mapping_cpu` 与真源码**逐行等价**，mock 零干预 `virtual_block_size` ⟹ 真机同样越界 ⟹ 登记 UP-xxx。

### E-3 · 排障五禁

| 禁 | 原因 |
|---|---|
| 据 grep 0 命中判"不存在" | 可能只搜了日志，或日志是空的 |
| 据日志 grep 判"某库加载了" | 只认 `/proc/<pid>/maps` |
| 据"进程不动"判卡死 | 可能是 OOM kill |
| 归因"资源不足" | 最容易的甩锅，必须确定性实验证伪 |
| 用 wall-clock 漂移外推 | 容器时钟可能快也可能慢 |

### E-4 · 排障后必须登记

- 上游缺陷 → `docs/bugs/` + `risk_registry.tsv`
- mock 缺陷 → 修 + 加回归门锁死
- 认知纠正 → memory 里记"初判 X，真相 Y，识破方法 Z"

---

## 六、F 覆盖迭代（补覆盖 / 找新风险）

### F-1 · 采集轨迹

```bash
bash mock_910b/scripts/check_risk_gate.sh --round N
# 或单采
bash mock_910b/scripts/cov_run_profile_glm.sh <profile>
```

### F-2 · 读三样东西

| 产物 | 看什么 |
|---|---|
| `cov.json` | `missing_lines` / `missing_branches` |
| `cov_branch.tsv` | 未执行弧 |
| self-time 叶帧 | mock 开销 vs 真代码开销占比 |

### F-3 · 结构化闸门筛候选

**不许**"我记得有个函数 X"。候选只能来自：
- 五大家族模式扫描（A-cdiv / A-zip / A-ptr / B-except / E-close）
- 关键执行链 missing 行
- 历史缺陷同族外推

### F-4 · 分桶调度（省引擎启停）

```bash
bash mock_910b/scripts/e2e_risk_profiles.sh --round N
# 观察：启动次数 ≪ 风险条数
```

### F-5 · 读矩阵 + 反证

```bash
bash mock_910b/scripts/risk_match.py --strict --out risk_matrix.tsv
# 反证：门必须有区分度
bash mock_910b/scripts/risk_match.py --poison UP-001   # 必须 FAIL
```

### F-6 · 写轮次报告

`round_<N>_report.md` 必含：
- 新增 COVERED
- 仍 PUSH 的高价值项
- 新增 RB 候选
- **下轮调整建议**

**不写 = 下一轮从零开始。**

---

## 七、通用收尾清单（任何类型都做）

```
[ ] 1. 全量 pytest 零回归
[ ] 2. git status 只动计划内文件
[ ] 3. 反证脚本与测试同源，且已跑过
[ ] 4. 三处同步：registry / docs / memory
[ ] 5. docs/00_NAVIGATION.md 已加行
[ ] 6. memory 索引（内部工程规范 紧凑表 + docs/50-66 详表）已更新
[ ] 7. 本次"初判错了"的地方已记入 memory（这是最有价值的部分）
[ ] 8. 若发现上游缺陷，已登记 docs/bugs/ + risk_registry
```

---

## 八、遇到卡住时的五个自助问句

1. **"这个通过，如果它坏了我会看到什么？"** —— 答不上来就没有信息量
2. **"这个字段/入口，真源码在这版还产生/存在吗？"** —— 换版本必问
3. **"我是不是在用名字清单？"** —— 是的话找结构性入口
4. **"这是 mock 的问题还是上游的问题？mock 干预了这条路径吗？"** —— 归属判定
5. **"我现在测的是我以为的，还是它真的？"** —— 真跑才算数

---

## 附：脚本速查

| 用途 | 脚本 |
|---|---|
| 一键风险门 | `scripts/check_risk_gate.sh --round N` |
| 覆盖采集 | `scripts/cov_run_profile_glm.sh <profile>` |
| 风险桶调度 | `scripts/e2e_risk_profiles.sh --round N` |
| 覆盖矩阵 | `scripts/risk_match.py --strict` |
| E2E 验收 | `scripts/e2e_acceptance.sh` |
| 故障注入 | `scripts/fi_acceptance.sh` |
| 形态矩阵 | `scripts/matrix_acceptance.sh` |
| 多 P 多 D | `scripts/start_multi_pd.sh` |
| 外部 bench | `scripts/bench_mock.sh --bench <name> --cov` |
| 12h 长稳 | `scripts/_longrun_send.sh` |
| 版本切换 | `scripts/ver_switch.sh` |
| 假权重 | `tests/gen_fake_weights.py` |
| ASan 档 | `MOCK_ASAN=1` + `scripts/start_common.sh` 接线 |
