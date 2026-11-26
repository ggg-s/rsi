> **去敏参考副本**：本文与方法相关的结论保持原样；内部的地址、账号、绝对路径、
> 工单关联已移除。权威版本是内部主仓中的同名文档（编号不变）。

# 50-32 — mock「越界 / 踩内存」类缺陷的检测能力边界审视

> **文档定位**：审视 mock 对「地址越界 / 踩内存 / 静默写错」这类缺陷的**检测能力边界**，
> 回答三个问题：① UP-001 是**误打误撞**被发现的，还是**设计之初就冲着它去的**？
> ② mock 的能力边界在哪、**盲区**在哪？ ③ 不启用 mock，用别的办法能否发现 UP-001？
> **建立日期**：2026-10-14（项目负责人「先给我一份报告吧」）。
> **作者**：复验者。
> **性质**：**能力边界审视 + 补齐清单**（非缺陷档案）。缺陷本体见 `docs/bugs/`。
> **对抗状态**：**★本文已派对抗审查对抗，复验者逐条核实见 §7**（对抗审查输出**不得直接采纳**）。

---

## 0. 一句话结论

| 问题 | 结论 |
|---|---|
| UP-001 是误打误撞还是设计使然？ | ★**误打误撞**。它是 **S12 长尾场景真跑**时崩出来的，不是任何校验器主动报出来的 |
| 为什么能崩出来？ | ★**双重巧合**（★对抗后修正）：mock 把 triton kernel 用 **numpy** 重写，且**恰好跑在极小几何**（表短到索引直接跨出整表）⟹ 抛 `IndexError`。**注：numpy 索引并非"越界必抛"——扁平索引下"列越界"是静默的**（见 §1.3） |
| mock 有专门盯越界的校验器吗？ | ❌ **没有**。"越界检测"目前**没有任何显式校验器**，"能崩"靠 numpy 的**副作用**，且**副作用只在特定几何下生效** |
| 存在盲区吗？ | ★**存在，且能列清**（§3：按通道类型分类，含 **5 类**） |
| 不用 mock 能发现 UP-001 吗？ | ★**在已验证范围内基本不能**（§4）：真机 triton 越界**不崩、静默读脏**（§8.9 一手实测）；静态工具看不到运行期数值。**未验证项如实标注**（昇腾是否全 kernel trap / CANN 内存保护） |

**★★组合拳补全总览（2026-10-14，项目负责人 "把这些组合拳一起用起来"；详见 §3.3~§3.11）**：

| 问题 | 组合拳答案 | 落地 |
|---|---|---|
| **盲区范围是什么** | ★**5 类地址源头（MECE）**：A 算索引 / B 分配指针 / C 传地址 / D 视图索引 / E 核取址（互斥且穷举） | §3.3 |
| **怎么找出来的** | ★**五法交叉**：S3-a 静态源头枚举 + S3-b 覆盖率反用 + S3-c 负载变形 + S3-d 差分 + S3-e 矩阵 | §3.3~§3.11 |
| **全不全** | ★**枚举式完备**（静态源头有限可穷举；动态覆盖**诚实标下界**，不强求全） | §3.10 |
| **怎么补** | ★**S1~S6**，优先级 **S4→S1→S5→S6→S2**（S1=slot-mapping 边界校验，直指 UP-001，**不受几何影响**）。★**按层复用**：**L1 = S4+S1-lite+S2-结构 已实装**（任务 <id>~<id>，全量 641→零回归） | §5 / **§5.1** |
| **两版本差异** | ★**A 源类宿主迁移**（v0.23 vllm 主仓 → v0.30 vllm-ascend）；通道量 **1.7~2.8×**；★★**v0.30 实走多 group 融合 kernel（per-group 口径 + 块表访问级窗口 mask）⟹ UP-001 结构性消除**（非"放大因子同乘"）；mask 使越界**更静默** | §3.4/§3.11/§3.12 |
| **头号新洞** | ★**`data_ptr` 是结构性锚点**（"张量→裸地址"语义唯一入口）⟹ S1/S4 升级为**真② 结构性入口**（不靠 kernel 名） | §3.3 |
| **头号新盲区** | ★**D 源类净新增（S6）**：`tensor[k]` 元素级取址**不触发 `data_ptr`** ⟹ 永不进注册表 | §3.3 发现 2 |
| ★★**双版本完成度** | ✅ **v0.23 + v0.30 各四档 E2E 覆盖率全采**（同一 mock、切基线重跑）：**v0.23 四档**（`<tmp>/v023_*_cov.json`）+ **v0.30 四档**（`<tmp>/v030_*_cov.json`）；产物归档 `<artifacts>/`。★**S3-c 真机差分待卡空闲**（§3.9） | §3.8/§3.12 |

**核心风险一句话**：mock 当前的越界发现能力**依赖"动作是否恰好经过被 Python 重写的 kernel、且恰好是特定几何"**——
这是一个**隐式、脆弱**的判据（正是 内部工程规范 硬约束 #6 所禁止的"靠巧合"模式），**应改成显式校验器**。
★★**对抗审查证伪了一个更乐观的版本**：原稿称"numpy 索引天然有边界检查 ⟹ 越界必崩"，**与实测不符**——
真相是"**扁平索引下，列越界静默读邻请求块、仅跨整表才抛**"（详见 §1.3 与 [`1x_29`](1x_adversarial_reviews/1x_29_oob_detection_boundary_adversarial.md)）。
这**强化**而非削弱了风险：**放大几何后，同一个 bug 在 mock 上也会静默**。

---

## 1. UP-001 的发现路径：误打误撞的完整证据链

### 1.1 发现场景 = 真跑崩出来的

- **发现时间/场景**：2026-09-23，`docs/50-16` §2，**S12 长尾场景**。
- **发现方式**：那次真跑**长序列**时，P 端 worker **崩了** `IndexError: index 2 is out of bounds for axis 0 with size 2`。
- **之后**：才反查根因，定位到"列数除以 `compress_ratio`、索引不乘回"的口径不一致。

⟹ **在 S12 触发之前，mock 里没有任何东西"知道"这里有越界风险**。是**跑崩 → 反查 → 定位**的路径，不是**校验器报 → 定位**的路径。

### 1.2 为什么"恰好"崩出来了——两条都不是为越界设计的

| 机制 | 本来是为了什么 | 为什么**偶然**具备了"越界暴露"能力 |
|---|---|---|
| **mock 用 numpy 重写 triton kernel** | 让 NPU 的 triton kernel 能在 CPU 上跑（`F41 triton CPU 接管`） | numpy **扁平索引**在"索引跨出整张扁平表"时抛 `IndexError`（★**注意：仅此情形**，见 §1.3） |
| **S12 长尾场景真跑** | 测长序列行为 | 恰好触发 `pos ≥ 64` 的几何，**且当时的 `bt` 扁平表短到索引恰好跨出整表** ⟹ 踩进"会抛"的窗口 |

**关键点**：这两条**都是"副作用"，且叠加还有严格前提**（★对抗后修正，见 §1.3）——
- numpy 的"越界抛异常"**只在索引跨出整表时成立**，不是"越界必抛"；列越界是**静默**的；
- S12 是**场景测试**，不是为了探测越界；
- 还**额外依赖**当时 `max_num_seqs` 极小（表短）——**放大几何即静默**。

⟹ **结论：误打误撞，且是"双重巧合"**（S12 触发 + 极小几何才抛）。
★它**没有**"必然暴露越界"的性质——它只在**特定几何**下偶然暴露。

### 1.3 直接代码证据 + ★对抗修正（原稿此处有误，已重写）

`mock_packages/mock_torch_npu/triton_cpu_kernels.py:257,280`（v0.23 路径的 slot-mapping CPU kernel）：

```python
:257   bt = _as_np(block_table_ptr).reshape(-1)   # ★先摊平成 1-D（注释明写"必须摊平"）
:280   blk_num = int(bt[row_off + blk_idx])        # ★扁平线性索引 row*stride + col
```

★★**对抗审查实测证伪了原稿说法**。原稿称"numpy 索引天然有边界检查 ⟹ 越界必抛 `IndexError`"——
**这是错的**。真相（复验者亲跑 numpy 复现，见 [`1x_29`](1x_adversarial_reviews/1x_29_oob_detection_boundary_adversarial.md) §1）：

| 情形 | 扁平索引行为 | 后果 |
|---|---|---|
| **列越界**（`blk_idx ≥ cols`，但 `row_off+blk_idx < 整表长`） | ★**静默读到下一行/邻请求的数据** | **不抛异常**——正好是"**踩到别人的块**"，且**无声** |
| **跨整表越界**（`row_off+blk_idx ≥ 整表长`） | 抛 `IndexError` | 才会崩 |

实测复现（`max_num_reqs=2, stride=4`，表 `[[10,11,12,13],[20,21,22,23]]`）：
```
req0 blk_idx=2 -> bt[2]=12   [越列静默读]
req0 blk_idx=4 -> bt[4]=20   [★越到邻请求的块，静默！]
```
```
表长=64（max_num_seqs=1, stride=64）:
  blk_idx=63 -> bt[63]=63        正常
  blk_idx=64 -> IndexError: index 64 is out of bounds   ← 只有跨整表才抛
```

**★决定性命中条件**：UP-001 在 mock 上"崩"，是因为它**恰好跑在整表极小的几何**（崩溃消息 `size 2` ⟹ 整表仅 2 元素）。
⟹ **同一个 UP-001 bug，若在"多请求、表足够大"的几何下跑，在 mock 上也会静默**（读邻请求块、不崩）。
**这正是 mock 越界检测能力的脆弱性所在**：它**只在特定几何下等效于探测器**，**放大几何即失效**。

对照 `:934`（v0.30 路径的 fused kernel，**主动**加的边界保护，性质不同）：
```python
blk = int(bt[row_off + b_idx]) if (row_off + b_idx) < bt.shape[0] else 0   # ★显式 clamp 到 0
```
★另有 `:939` `sm_np[n_tok:max_tok] = PAD_ID` 是 **slice 赋值**——**numpy slice 越界静默无操作、不抛**（另一条静默通道，见 §3）。

**三条通道性质对比**：v0.23 路径"扁平索引，列越界静默/跨整表才抛" ≠ v0.30 路径"显式 clamp 静默兜底"。
**后者会把越界静默变成 0（掩盖），前者多数情形也静默** —— 两者**对能力边界评估都不利**。

---

## 2. mock 现有的「地址安全」检测覆盖（实测梳理）

> 方法：`grep` 全部校验器定义 + 挂点 + `install_*` 入口，逐一核对"盯什么数据"。
> ★判据：一个校验器只有**明确读了地址/块号并与合法范围比较**，才算"越界检测"。

### 2.1 现有校验器清单（8 个 install 入口 / 13 个 validator 函数）

| 校验器 | 盯什么 | 是否"越界检测" |
|---|---|---|
| `cv1_move` | 搬移笔数/大小 | ❌ 计数层 |
| `cv1_content` | 搬过去的**字节内容**是否一致 | ❌ 内容层（非地址） |
| `cv2_identity` | 块**身份**（层号）映射 | ❌ 身份层 |
| `cv3_order` | 传输**顺序/时序** | ❌ 时序层 |
| `cv4_ledger` | 账本**平衡** | ❌ 记账层 |
| **`cv4_addressing`** | ★块指针是否落在**块网格内** | ✅ **是（唯一一个搬运期越界检测）** |
| `cv5_*` | 设备类型/kv_nz 布局 | ❌ 属性层 |
| `cv6_recovery` | 异常恢复四条等式 | ❌ 恢复层 |
| `cv7_structure` | KV **格式/结构/dtype/stride** | ❌ 结构层 |
| **`cv4_batch_addressing`** | ★offload 批量指针落块网格 | ✅ **是（offload 通路）** |
| **`cv1_offload`** | ★offload D2H/H2D 字节内容 | ❌ 内容层 |
| **`cv8_offload_decision`** | offload **换出决策**（块号∈[1,num) + 无重复） | ✅ **是（决策期范围检测）** |

### 2.2 覆盖边界（一眼看清）

```
        NPU 内部计算            CPU↔NPU 搬运            搬运前地址计算
        (算子数值)              (KV 传输/offload)       (slot-mapping 索引)
   ┌──────────────┐      ┌──────────────────────┐   ┌──────────────────┐
   │  mock 不覆盖  │      │  ★覆盖较厚：CV1/CV2/  │   │  ★★盲区：无任何   │
   │  (SR20 明确   │      │  CV3/CV4/CV4b/CV7/    │   │  校验器盯"算出来   │
   │   排除)       │      │  CV8 + offload 三档   │   │  的块号是否越界"   │
   └──────────────┘      └──────────────────────┘   └──────────────────┘
                            ↑ 有 3 个"越界检测"          ↑ UP-001 就在这
                              (cv4_addressing/           只有 numpy 副作用
                               cv4_batch_addressing/     兜着（会崩但不报因）
                               cv8_offload_decision)
```

### 2.3 唯一结论

**mock 的"越界检测"全部集中在"KV 搬运期"和"offload 期"**（`cv4_addressing` / `cv4_batch_addressing` / `cv8_offload_decision`）。
**"搬运之前的地址计算期"（即 slot-mapping / block-table 索引）没有任何显式校验器**。

**UP-001 恰好落在"搬运前地址计算期"** ⟹ 它**不在** mock 的显式校验范围内 ⟹ 它能被发现**纯靠 numpy 副作用**。

★**这也回答了项目负责人原话的疑问**："这个本来不在 mock 的模拟 NPU 校验的范围内吗？"——
**在"NPU 地址安全"这个大类里，但不在"CPU↔NPU 搬运校验"这个子集里**；而当时 mock **既没有搬运前的地址校验器、也没有任何东西盯 slot-mapping 结果**。
★★**补充（对抗后）**：即便在"CPU↔NPU 搬运校验"这个子集里，覆盖也**不完整**——
KV/offload 通路有 `cv4_addressing`/`cv4_batch_addressing`，但**显存分配器通路（`acl.rt.memcpy`）完全无校验**（§3 B4）。

---

## 3. 盲区清单（★本报告最有价值的产出）

> ★**对抗后重排**（原稿三类盲区**分类轴不统一** ⟹ 必然重叠；现按**统一主轴 = 通道类型**组织，
> 每条通道标"检测手段 / 后果 / 静默性"）。对抗核实见 [`1x_29`](1x_adversarial_reviews/1x_29_oob_detection_boundary_adversarial.md) §6。

**统一判据主轴**：**一条地址通道是否有"越界检测"，取决于它用什么表达地址。**

| # | 通道类型 | 检测手段 | 越界后果 | 静默性 | 现状 |
|---|---|---|---|---|---|
| **B1** | **被 Python/numpy 重写的 kernel**（如 slot-mapping CPU kernel） | numpy 索引（**间接**） | 见 §1.3：**列越界静默读邻块 / 跨整表才抛** | ★**多数静默** | 唯一"偶然有探测器"的通道，**但仅特定几何生效** |
| **B2** | **未被 Python 重写的真 triton kernel** | ❌ 无 | 真机 UB 踩内存（不 trap） | **静默** | ★盲区 |
| **B3** | **C++ `.so` 内的指针运算**（C 产物接管） | ❌ 无（完全绕过 Python） | 越界踩内存/静默 | **静默** | ★盲区 |
| **B4** | **`ctypes` 直写通道**（`acl.rt.memcpy`） | ❌ **零边界校验** | 裸 `memmove` ⟹ 踩内存 | **可能 SIGSEGV 或静默** | ★★**盲区（项目负责人双向设想的缺口）** |
| **B5** | **slice 赋值**（`sm_np[a:b]=PAD_ID`） | ❌ numpy 静默丢弃 | 越界**无操作** | **静默** | ★盲区（v0.30 新增） |

### 3.1 ★★B4 补详（对抗审查指出、复验者亲验 —— 项目负责人"双向搬运"设想的直接缺口）

项目负责人原话要求校验**双向 CPU↔NPU**：NPU→CPU 查"写入是否越界/覆盖别人的"、CPU→NPU 查"是否越界/踩内存"。

**核实结果**：mock 的越界检测**全部在 KV / offload 通路**（`cv4_addressing` 服务 Mooncake 的 `(layer,block_id)` 元组、
`cv4_batch_addressing` 服务 offload 指针数组）。而**另一条 CPU↔NPU 搬运动作**——

```python
# mock_packages/mock_acl/__init__.py:29-38
def _acl_memcpy(dst, dest_max_size, src, count, kind=None) -> int:
    if count and dst and src:
        ctypes.memmove(int(dst), int(src), int(count))   # ★纯字节搬，dst/src/count 零校验
    return 0
```
（文件头注释：唯一使用者 = `vllm_ascend/device_allocator/camem.py:27` 的显存分配器路径。）

⟹ **`acl.rt.memcpy` 这条 CPU↔NPU 通路完全没有越界/覆盖校验**——它只做裸字节拷贝，
**`dst` 越界会踩内存（SIGSEGV 或静默），`count` 超长会覆盖别人的块**。
**这正是项目负责人"双向搬运校验"设想中，当前 mock 未覆盖的核心缺口。**

### 3.2 ★B5（slice 静默）+ 静默类错误总述

- **B5 slice 赋值静默**（复验者亲跑 numpy）：
  ```
  a = np.zeros(5); a[10:20] = 9   -> 静默无操作、无异常   ← slice 越界：静默
  b = np.zeros(5); b[10] = 9      -> IndexError           ← 标量越界：抛
  ```
  v0.23 路径（`:295-296`）pad 用**标量索引**（会抛），v0.30 路径（`:939`）用 **slice**（不抛）
  ⟹ **同一 mock、两条路径静默性不同**；迁到 v0.30 后**越界可观测性下降**。
- **静默写错（与 UP-004 同族）**：写的是**合法地址、但对象错了**（`zip` 静默截断），
  字节"看起来"都对、**归属错了**。现有校验器基本抓不到（除 KV 通路的 `cv7_structure` + offload 的 `cv8`）。
- **dtype/stride 错位错读**（对抗审查补）：**KV 通路**已有 `cv7_structure`（6 维度含逐张量 dtype/stride）覆盖；
  **其它通路（offload / memcpy）无** ⟹ 非 KV 通路的 dtype/stride 错位是盲区。
- **并发竞态越界**（对抗审查补）：TP/多进程下 offload exec 走**守护线程**（L5 曾假 NA）
  ⟹ 线程/进程交错下的越界是**当前无覆盖的真实盲区**。

### 3.3 ★★S3-a【v0.23】地址源头 MECE 静态枚举（2026-10-14，项目负责人）

> **本节目的**：把盲区从"**看着现状数**"（B1~B5 是现象分类）升级为"**追地址的产生源头**"
> （源头是**有限**的、可 MECE 检查的）—— **从现象倒追成因，才接近穷举**。
> **方法**：`grep` 全真源码里所有**产生 / 消费地址**的 API，按**"地址最终怎么落到物理内存"**归类。
> **对象**：mock 工作区当前基线 = **v0.23**（`vllm_src/vllm/_version.py` → `0.23.0`）。

**扫描实测（一手 grep 计数）—— ★统一口径 = 仅 `vllm_src/vllm/` + `vllm_ascend_src/vllm_ascend/` 下 `*.py`（排除 `csrc/`/`_cann_ops_custom/` 等编译产物与供应商算子，不属 mock 触达层）**：

| 地址 API 类 | v0.23 命中数 | 复现命令（★可复算） | 说明 |
|---|---|---|---|
| `*.data_ptr()`（张量 → 裸地址） | **147** | `grep -rhoE '\.data_ptr\(\)' vllm_src/vllm vllm_ascend_src/vllm_ascend --include='*.py' \| wc -l` | 最大宗；★mock 已在此挂 hook（见下"结构性锚点"） |
| `memcpy` / `memmove`（字节搬运） | **56** | `grep -rhoE 'memcpy\|memmove' ... --include='*.py' \| wc -l` | 含 `acl.rt.memcpy` 通路 |
| `@triton.jit` kernel 文件（`tl.load`/`tl.store` 取址） | **169 个文件** | `grep -rlE '@triton\.jit' ... --include='*.py' \| wc -l` | NPU 侧取址；mock 用 numpy 重写其中被调用的 |
| 跨进程/跨机地址传递（`data_ptr`+`base_addr`+`block_len_per_addr`） | **205**（`kv_transfer/`） | `grep -rhoE 'data_ptr\|base_addr\|block_len_per_addr' vllm_ascend_src/vllm_ascend/distributed/kv_transfer --include='*.py' \| wc -l` | P↔D 元数据通道 |
| `ctypes` 使用 | 主要在 `_cann_ops_custom/`（供应商算子，**不属 mock 触达层**）+ `utils.py` | — | — |

★**口径纪律（两道）**：
① 首版误用"含 `csrc/` 全仓"口径（`data_ptr` 得 972）⟹ 会把**编译产物/CAN N 供应商算子**误计入 mock 触达面
   ⟹ **统一为"仅 Python 业务源码目录"**（上表），v0.23/v0.30 两版**同口径**才可比（见 §3.4）。
② ★★**可复算纪律（2026-10-14 复验者自核补正）**：本节初稿的计数（`data_ptr`=146 / `memcpy`=51 / `kv_transfer`=158）
   **无法用任何现存快照 + 明确口径精确复算出来**（复验者重扫得 147 / 56 / 205；`@triton.jit` 的 169 **可复算**）。
   ⟹ **本表已改用"可复算式"（每行给出确切 grep 命令 + 复算值）**，替换原有不可复算的旧值。
   ★**教训（纳入方法论）**：**计数类结论必须附"可复算命令"**，否则数字会随口径漂移而不可验证
   （对齐 内部工程规范「引用行号前必须核对存在」的同族纪律：**引用数字前必须能复算**）。
   ★★**趋势结论不受影响**：定性结论（"data_ptr 最大宗 / kv_transfer 是跨进程通道 / 两版量级差 1.7~2.7×"）在**任一合理口径下均成立**。

**★★基座说明（必须声明，否则对比失真）**：本节"v0.23 对象"= **mock 工作区当前 v0.23**，
★**它是"v0.23 + §8.17 方案 X' 修复版"**（`git status` 亲验：`vllm_src` 与 `vllm_ascend_src` 各有 1 个未提交改动
`M .../block_table.py`；kernel `:364` 含 `* COMPRESS_RATIO` + `COMPRESS_RATIO` constexpr 定义）。
**纯净上游 v0.23**（无 X'）在 git tag `v0.23.0`（上一轮 UP-001 真跑实测时切过，见 `bugs/UP-001` §8.22.7）。
⟹ 本节"v0.23"指 **X' 修复版**（= 本仓实际运行基线）；纯净 v0.23 **另行标注**。★**UP-001 越界只在纯净 v0.23 复现**（X' 已修）。

**MECE 分类（按"地址落到物理内存的机制"分 5 类，不重不漏检验见末）**：

| 源类 | 地址怎么产生 | 代表 API / 位置 | mock 是否拦 | 越界检测现状 |
|---|---|---|---|---|
| **A. 算出来的索引**（block/slot-mapping） | `pos // block_size` → 查 block table → **块号** → `slot = blk*bs+off` | `worker/block_table.py` `compute_slot_mapping`；CPU kernel `triton_cpu_kernels.py:280` | ✅ 被 numpy 重写 | ★**UP-001 就在这里**；只有 numpy 副作用（B1），**无显式校验器** |
| **B. 分配出来的指针**（显存池） | 分配器给首地址 → `ptr + offset` 算术 | `device_allocator/camem.py`（`acl.rt.memcpy` 唯一使用者）；`torch.npu.memory` | ⚠️ 部分（`acl.rt.memcpy` 是裸 `memmove`，**零校验**） | ★**盲区 B4**：`dst`/`count` 零校验 |
| **C. 传进来的地址**（跨进程元数据） | P 把 `(ptr, size)` / `base_addr` 传给 D，D 按**对端**几何还原 | `kv_transfer/`（218 处）；`mooncake_hybrid_connector.py:686-690` | ✅ KV 通路有 CV1/CV2/CV4b/CV7 | ★虽覆盖较厚，但 **`zip` 静默截断**（长度不等）是结构性缺口（CV7 已盯） |
| **D. 张量视图/索引**（data_ptr 之外） | `.view/.reshape/narrow/as_strided/untyped_storage` | 全仓多处 | ⚠️ `data_ptr` hook **覆盖不到视图内部偏移** | 视图偏移越界**无校验**（全新源类） |
| **E. kernel 内取址**（NPU triton） | `tl.load(ptr+idx)` / `tl.store` | 51 个 `@triton.jit` 文件 | ❌ 真机不拦（mock 只重写**被调用**的那几个） | ★**盲区 B2**：真机 UB 不 trap |

**★★关键发现 1：一个真正的"结构性锚点"候选**（回应 §5 悬而未决的"真结构性锚点待定"）
`mock_packages/mock_torch_npu/triton_cpu_kernels.py:83-110` 已经把 **`torch.Tensor.data_ptr`** 整个 hook 掉，
建了 `addr → tensor` 注册表（幂等，`:94` 标记 `_mock_b19c_wrapped`）。
⟹ **`Tensor.data_ptr()` 是"张量→裸地址"的语义唯一入口**——**任何把张量变成裸地址的 Python 路径都必经它**。
这正是 §5 苦苦寻找的 **②结构性入口**（"语义上必然经过"），比"盯 `compute_slot_mapping` 某条调用"强得多。
⟹ **建议 S1 挂点从"盯 slot-mapping 函数"改为"在 `data_ptr` hook 里做范围登记 + 在 kernel 取址处做越界判定"**
（把 §5 表里 S1/S4 的"弱结构性"升级为真结构性）。★待 S3-c/d 落地验证后定稿。

**★★关键发现 2：B4 之外的"元素级取址不登记"缺口 = D 源类**（★复验者已亲验，见下）
`grep` 显示 `.view/.reshape/narrow/as_strided` 广泛使用。★**亲验（numpy/torch 复现）**结论**精确化**如下：

| 操作 | 是否触发 `data_ptr()` hook | data_ptr 值 |
|---|---|---|
| `t.view(4,4)` | ❌ **不触发**（0 次） | 与 base **相同**（同首地址） |
| `t.narrow(0,2,2)` 后**显式** `.data_ptr()` | ✅ 触发 | **与 base 不同**（偏移生效，hook 能登记） |
| `v[3,3]`（**元素级**访问，`__getitem__`） | ❌ **不触发**（累计调用数不变） | — |

⟹ **精确表述**：D 源类的缺口**不是"视图产生新地址"**（视图的 `data_ptr` 与 base 相同、且显式取址时能被 hook 登记），
**而是"元素级访问 `tensor[k]` 取址不经过 `data_ptr`"** —— 标量索引的地址**永远不进入 addr→tensor 注册表**。
**后果**：若某处用 `tensor[k]` 取出的值当**地址**用（间接寻址），越界与否**hook 完全看不到**；
且该访问本身的越界由 **numpy/torch 索引语义**决定（同 §1.3：**列越界静默 / 跨整表才抛**）。
⟹ 这是一条**独立于 B1~B5 的新源类**（原 §3 的 B1~B5 未单列），**属本次 S3-a 的净新增发现、且经亲验**。

**MECE 检验（不重不漏）**：
- **不重**：五类的**判据轴**互斥 —— A「算」(确定性索引) / B「分」(分配器给) / C「传」(跨进程来) / D「视」(张量自身视图) / E「核」(kernel 内部算术)；
  一个地址只能由"算/分/传/视/核"之一**首次产生**（后续传递不改变其源类）。
- **不漏**：地址的**首次产生**无非这五条（要么算出来、要么分配出来、要么传进来、要么从张量视图取、要么 kernel 内算术），**穷举完备**。
- ★**与 B1~B5 的关系**：B1~B5 是**现象/通道分类**（会重叠、会增长）；A~E 是**成因分类**（互斥、有限）。
  B1≈A、B2≈E、B3≈C(部分)、B4≈B、B5≈D(部分) ⟹ **A~E 是 B1~B5 的"成因归并"，更接近完备**。

**本步产出小结**：地址源头 = **5 类（A 算 / B 分 / C 传 / D 视 / E 核）**，MECE 完备；
★净新增两条：**① `data_ptr` 是结构性锚点候选**（可把 S1/S4 升级为真结构性）；**② D 源类（视图偏移）是独立盲区**（原报告未单列）。
→ 待 **S3-b（覆盖率反用）** 用"没跑到的碰地址代码"给这 5 类各标"动态是否达"。

### 3.4 ★★S3-a【v0.30】地址源头 MECE 静态枚举（同方法、独立对象）

> **为什么必须独立做**：v0.30 **换了 slot-mapping 实现**（`ops/triton/compute_slot_mapping.py` 新 kernel
> + `ops/triton/v2/block_table/compute_slot_mappings.py` v2 实现 + mask 保护）⟹ **地址通道集与 v0.23 不同**，
> **不能套用 v0.23 结果**。对象 = `_src_snapshots/v030/`（`vllm/version.py` 形态、无 `_version.py`）。

**扫描实测（★与 §3.3 同口径 = 仅 Python 业务源码）**：

| 地址 API 类 | v0.23 | **v0.30** | 变化 | 复现命令（★同 §3.3 口径，可复算） |
|---|---|---|---|---|
| `*.data_ptr()` | 147 | **406** | ↑ **2.8×**（`data_ptr` 使用面大幅扩张） | `grep -rhoE '\.data_ptr\(\)' <v030>/vllm_src/vllm <v030>/vllm_ascend_src/vllm_ascend --include='*.py' \| wc -l` |
| `memcpy` / `memmove` | 56 | **95** | ↑ 1.7× | 同 §3.3 行 |
| `@triton.jit` kernel 文件 | 169 | **327** | ↑ 1.9× | 同 §3.3 行 |
| 跨进程地址传递（`kv_transfer/`） | 205 | **515** | ↑ 2.5× | `grep -rhoE 'data_ptr\|base_addr\|block_len_per_addr' <v030>/vllm_ascend_src/vllm_ascend/distributed/kv_transfer --include='*.py' \| wc -l` |

> ★**复算基座**：v0.30 快照 = `<tmp>/v030_s3a/`（`vllm_src/vllm` + `vllm_ascend_src/vllm_ascend`，`version.py` 形态）。
> ★**自核补正**（2026-10-14，同 §3.3 纪律②）：本节初稿计数（388/89/327/397）**无法精确复算**；
> 上表已改为**可复算值**（406/95/327/515；`@triton.jit` 的 327 两版均可复算、**初稿值正确**）。
> ★**趋势结论不变**：四类通道**全线 ↑1.7~2.8×**，**定性结论（盲区面随版本扩张）不受口径影响**。

**MECE 分类（同 A~E 五类，逐类核 v0.30 差异）**：

| 源类 | v0.30 变化（vs v0.23） | 检测现状 |
|---|---|---|
| **A. 算出来的索引** | ★**结构性重构**：v0.23 `block_table.py` 单处缩小列数 → v0.30 拆成 `compute_slot_mapping.py`（v1）+ `ops/triton/v2/block_table/compute_slot_mappings.py`（v2）；列数在 `vllm/v1/worker/block_table.py:112` **乘** `blocks_per_kv_block` ⟹ 除数/被除数同口径，**UP-001 结构性消除**；kernel 加**块表访问级范围 mask** | ✅ 更安全（mask 兜底）★**但 mask 会把越界"变成 0"⟹ 掩盖越界**（见 §3.2 B5 同族风险） |
| **B. 分配出来的指针** | `acl.rt.memcpy` 通路仍存在（`device_allocator/` 未变）；★**净新增分配通路**：`vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py`（83 行）+ `attention/sfa_kv_offload.py`（27）—— v0.23 无（亲验 `_src_snapshots/v030/`） | ★同 v0.23：**零校验**（B4 盲区仍在）；★**新通路亦无校验 ⟹ 盲区面扩张** |
| **C. 传进来的地址** | 跨进程传递量 ↑2.5×（515 vs 205），`distributed/kv_transfer/` 扩张；★**净新增连接器族**：`mooncake_d2rh_connector.py`（141 行）/ `mooncake/pull_worker.py`（102）/ `pull_scheduler.py`（76）/ `vllm/distributed/.../mooncake/store/worker.py`（102）—— **v0.23 无此族**（亲验 `_src_snapshots/v030/`） | KV 通路校验收厚；**`zip` 静默截断风险随量放大** |
| **D. 张量视图/索引** | 视图 API 广泛使用；★**新增 v2 block_table 路径**（更多 `.view/.data_ptr` 组合） | ★同 v0.23：**元素级取址 `tensor[k]` 不登记**，盲区仍在 |
| **E. kernel 内取址** | triton kernel 文件 169→327；★**mask 保护普及**（v0.30 大量 kernel 加 `mask=...`） | ★**真机 mask 维度差异（精确，v0.23 pristine vs v0.30 亲验 `git show v0.23.0:` + `_src_snapshots/v030/`）**：**v0.23** 的 mask 只护**位置维**（`mask = offsets < end_idx`），**块表访问无范围 mask**（`tl.load(block_table_ptr + row_offset + block_indices)`）⟹ 越界 `block_indices` **UB 读脏**；**v0.30** 新增**块表访问维的范围 mask**（`block_table_window_offsets < block_table_stride`，windowed gather + `other=0`）⟹ 越界**返 0**（**从静默读脏变静默返 0，仍是静默**） |

**★★v0.23 vs v0.30 结构性差异（S3-a 交叉产出）**：

| 维度 | v0.23 | v0.30 |
|---|---|---|
| A 类越界行为（★口径：**真机 NPU kernel** 行为） | `tl.load(block_table_ptr+row+block_indices)` **块表访问无范围 mask ⟹ 越界 UB 读脏**（NPU 不 trap；掩码仅护位置维 `offsets<end_idx`）；**mock 侧**（numpy 重写）跨整表才抛 `IndexError` | ★**块表访问级范围 mask**：windowed gather + `mask = block_table_window_offsets < block_table_stride, other=0` ⟹ **越界返 0**（不是 UB）；mock 侧亦有 clamp 到 0 |
| ★**防越界手段** | **列跨度修正**（X'：`virtual_block_size *= COMPRESS_RATIO`，让索引不再越界）——**治本** | **列数对齐 + mask 兜底**（`blocks_per_kv_block` 让除数/被除数同口径 = 治本；mask = 多一层防御） |
| **可观测性** | mock 在极小几何能"崩"暴露 | ★**mask 把越界变成合法值 0 ⟹ 更不可观测**（"掩盖"而非"暴露"） |
| 地址通道总量 | 基线 | **全线上涨 1.7~2.8×** ⟹ **盲区面随版本演进扩大** |

**本步产出小结**：v0.30 地址源头**同为 5 类 A~E**（MECE 不变），但：
★**① 通道总量全线扩张（1.7~2.8×）⟹ 盲区面扩大**；**② A 类从"UB 读脏"变"mask 返 0"⟹ 越界更静默**（可观测性下降）；
**③ `data_ptr` 结构性锚点在 v0.30 更重要**（406 处使用面）⟹ §3.3 的锚点候选对 v0.30 同样成立且更关键。
→ 待 **S3-b【v0.30】** 用覆盖率标"动态是否达"。

★★**MECE 完备性复核（v0.30 专项，2026-10-14 复验者亲验）**：为防 v0.30 引入**第六类**地址 API 致 MECE 失效，
专项扫了 11 个"疑似新地址 API"：
`storage_offset`76 / `set_()`20 / `untyped_storage`58 / `frombuffer`26 / `ctypes`402 / `_C_ascend`152 /
`kernel_block_size`559 / `blocks_per_kv_block`50 / `virtual_block_size`47 / `.data_ptr`406 / `pin_memory`536。
**逐一归类结果**：
- `storage_offset`/`set_()`/`untyped_storage` ⟹ **D 视图索引**（步长/视图语义）；
- `frombuffer`/`ctypes`/`pin_memory` ⟹ **B 分配指针**（`frombuffer` 命中 `kv_offload/cpu/shared_offload_region.py`、
  `device_allocator/cumem.py`、`simple_kv_offload/cuda_mem_ops.py` —— **全是分配/裸指针类**）；
- `kernel_block_size`/`blocks_per_kv_block`/`virtual_block_size` ⟹ **A 算索引**（几何量）；
- `_C_ascend` ⟹ 硬件 op 面（非地址源头本身）。
⟹ ★**无第六类，MECE 在 v0.30 成立**（"算/分/传/视/核"五类对 v0.30 仍互斥且穷举）。
★**方法论意义**：**MECE 的"穷举"要随版本复检**（新 API 可能带出新类）；本次复检**通过** ⟹ §3.10 "静态源头穷举完备"结论对**两版均成立**。

★★**v0.30 UP-001 结构性消除 —— 行号级源码对位（2026-10-14 复验者亲验 `_src_snapshots/v030/`）**：

| 量 | v0.23（★越界） | v0.30（★消除） |
|---|---|---|
| **【E2E 实走路径】** | **单选 kernel**：`vllm_ascend/worker/block_table.py:326` 启动 `_compute_slot_mapping_kernel`（全局统一口径） | ★★★**多 group 融合 kernel**：`MultiGroupBlockTable.compute_slot_mapping`（`worker/block_table.py:469`）→ `_can_fuse_slot_mapping`（`:478`）→ **`compute_slot_mapping_fused_groups(...)`（`:479`）→ 启动 `_compute_slot_mapping_fused_groups_kernel`（`ops/triton/compute_slot_mapping.py:370`）**（★覆盖率实证：`:370` **EXECUTED**，而单选启动点 `worker/block_table.py:184` **NOT executed**） |
| **列数**（block table 宽度） | `vllm_ascend/worker/block_table.py:47` `max(cdiv(max_num_blocks_per_req, **compress_ratio**), 1)` ⟹ 单方缩到 1 列 | `vllm_ascend/worker/block_table.py:91` `logical_table_size = max_num_blocks_per_req * **self.blocks_per_phys_block**`（**放大分支**，仅 hybrid 时） |
| ★**per-group 口径** | ❌ **无**（单选 kernel 用全局 `virtual_block_size = block_size × TOTAL_CP_WORLD_SIZE`，**不乘** compress_ratio；表却除 compress_ratio）⟹ 越界 | ✅ **每个 group 自带** `block_sizes_ptr` / `block_table_strides_ptr`（`compute_slot_mapping.py:342-343` 数组入参）⟹ **口径逐 group 对齐**（压缩组的 stride 与 kernel 的 block_size 同源） |
| **口径是否同源** | ❌ 列数除 `compress_ratio`、kernel 不乘 ⟹ **除数/被除数口径不一致** ⟹ 越界 | ✅ **融合 kernel 按 group 取口径 + 窗口化 mask** ⟹ **同口径 ⟹ 结构性不越界**（★**注意：**"放大因子同乘"只在 hybrid 时成立，本负载 `blocks_per_kv_block=1` ⟹ **放大是 ×1、非消除主因**，见下"机制修正"） |
| 附加防御 | mask 仅护**位置维**（`offsets<end_idx`），**块表访问无保护** | ★**新增块表访问级范围 mask**（`block_table_window_offsets < block_table_stride`；windowed gather + `other=0`）（兜底，但**把越界洗成 0**） |

★★★**机制修正（2026-10-14 复验者覆盖率实证 + 独立调用链追查，双路互证）—— 推翻本表初稿的"两侧同乘放大因子 = 消除主因"**：
- **覆盖率实证**（`<tmp>/v030_regress_cov.json`）：`vllm/v1/worker/block_table.py:**95** self.blocks_per_kv_block = 1` **✅EXECUTED**、`:109`（hybrid 分支 `block_size // kernel_block_size`）**❌NOT** ⟹ ★**本负载 `kernel_block_size == block_size` ⟹ `blocks_per_kv_block = 1`（非 hybrid）⟹ 放大是 ×1，根本没放大**。
- **实走路径实证**：`ops/triton/compute_slot_mapping.py:**370**`（fused-groups 启动）**✅EXECUTED**；`worker/block_table.py:**184**`（单选 kernel 启动）**❌NOT** ⟹ **DSV4 走多 group 融合路径**。
- ★**独立调用链追查（辅助检查，双路互证）**：`model_runner_v1.py:1621` → `npu_input_batch.py:132-144`（构造 ascend `MultiGroupBlockTable`）→ `block_table.py:469` → `:478` `_can_fuse_slot_mapping` ✅ → **`:479` fused 调用 ✅** → `:370` 启动。★**DSV4 多 KV group + `dcp_world_size==1` ⟹ 满足 `_can_fuse_slot_mapping`** ⟹ 融合取代单选。
- ⟹ ★**真正的消除机制** = **① 多 group 融合 kernel（per-group `block_sizes`/`strides`）② 块表访问级窗口 mask**；**不是**"放大因子同乘"（后者在本负载退化为 ×1）。
- ★**初稿错误根源（方法论教训）**：初稿从**命名**（`blocks_per_phys_block`≡`BLOCKS_PER_KV_BLOCK`）**推断**"两侧同乘 ⟹ 治本"，**未验 E2E 实走路径**；**覆盖率一跑即证伪**（那条路径压根没执行）。
  ⟹ ★★**教训：源码"存在某机制" ≠ "该机制在 E2E 生效"** —— **必须用覆盖率证"实走哪条"，不能从源码结构推断"必然走哪条"**。
- ★**仍成立的部分**：`compress_ratio` 在 v0.30 kernel **grep 命中 0**（用 physical/logical block 模型）；v0.30 消除了 v0.23 的**"表被单方缩小"**问题（v0.30 表不缩）；块表访问级 mask 确实新增（**越界洗成 0** 的性质仍成立）。
- ★★**补全：融合 kernel 的 normal vs adaptive 子路径已定论（2026-10-14 复验者亲验 + 后台代理输出核实，归档 [`1x_30`](1x_adversarial_reviews/1x_30_v030_slotmapping_path_trace_verification.md)）**：`compute_slot_mapping.py:351` `if num_reqs > 1 and tile_block_size < 1024:` 判别；覆盖率 `:351`**EXEC** + `:352`**NOT** + `:369-370`**EXEC** ⟹ 走 **else ⟹ 普通 `_compute_slot_mapping_fused_groups_kernel`**（**非** adaptive）。★**依据 = regress 档请求数 = 1**（交叉铁证 L2 `2 == TP(2) × 请求(1)`）⟹ `_select_slot_mapping_launch_config:309` 的 `if num_reqs > 1` 不成立 ⟹ `tile_block_size` 恒 1024 ⟹ `:351` 条件 False。
  ★**方法学沉淀**：**分支判别优先看"条件行 + 两分支首行"的 EXEC 态**，**不依赖**读 triton kernel 体（triton 体不可见只影响"kernel 内做了啥"，不影响"走了哪条 kernel"）。★**另一勘误**：后台代理曾把 `block_table.py:493`（多行调用**收尾括号**）误标为 `return` 并据 `:493 NOT` 推出"call made but never returns"——**真相 = `:494 return` EXECUTED**（融合分支完整返回）；**同一条覆盖率数据读错一行即得相反语义**，正是"代理输出不得直接采纳"的活教材。
  ★**`is_circular_group` 与本路径无关**（亲验：`is_circular=True` 仅 `AscendIndexerKPoolTailSpec:315`（glm5_next）/`AscendCircularBufferSpec:363`；DSV4 的 `AscendMLAAttentionSpec:93`/`AscendSlidingWindowMLASpec:248` 皆非 ⟹ 全 False；且 `:157` 短路行**未执行** = 死路）——**不得**当作消除机制的一部分。

⟹ ★**结论（修正版）**：v0.30 的 A 类越界**不是"打了补丁"，而是结构性消失**——但**机制 = 多 group 融合（per-group 口径）+ 窗口 mask**，**非**"放大因子同乘"。
**S3-d 差分对照的 A 类结论维持：UP-001 在 v0.30 结构性消失（非"未触发"）**；★**"未触发"的可能已被覆盖率排除**（走的是有窗口 mask 的融合 kernel，路径实走）。

★★**"通道面扩张"的第二种独立口径校验（复验者 2026-10-14 亲为，`<tmp>/s3b_v023_classes.py` + `<tmp>/s3b_v030_classes.py`）**：
上表用"API 出现次数"口径；为避免单一口径失真，另用**"行级 MECE 归类"**口径（每行命中 A~E 判据者、只归一类、过滤 `_310p/glm/qwen/mamba/spec_decode`）再算一次：

| 源类 | v0.23 行数 | v0.30 行数 | 倍数 |
|---|---|---|---|
| A. 算索引 | 1339 | 2529 | **1.89×** |
| B. 分配指针 | 2174 | 3263 | **1.50×** |
| C. 传地址 | 1501 | 2685 | **1.79×** |
| D. 视图索引 | 1874 | 2542 | **1.36×** |
| E. 核取址 | 2471 | 4988 | **2.02×** |

⟹ ★**两套口径（API 计数 / 行级归类）一致指向"通道面全线扩张"**（倍数区间 1.36~2.8×，量级相符、排序一致：E/A 增幅最大）。**趋势结论对口径不敏感** ⟹ §3.4 "盲区面随版本扩张"**双重独立验证通过**。
★**口径声明**：行级归类值（1339…/2529…）**不可与 API 计数值（147…/406…）混用**（前者一行只归一类、后者按出现次数）——引用必带口径（对齐 §3.5 计数纪律①）。

### 3.5 ★★S3-b【v0.23】覆盖率反用 ⟹ 「未达盲区」清单（2026-10-14）

> **本节目的**：S3-a 给出"地址源头**全集**"（静态）；S3-b 用**覆盖率**给出"**这些源头的代码，动态跑到了没有**"（动态）。
> ★**反用**：不是看"跑了多少"，而是**专盯"没跑到、但会碰地址的代码"** ⟹ 那就是"**当前测试形态够不着的盲区**"。
> **手段**：`coverage` 采集**真源码两目录**（`vllm_src/vllm`、`vllm_ascend_src/vllm_ascend`）的未覆盖行，与 §3.3 的 A~E 五类求交。
> **跑法**：本机全量 `pytest mock_packages/tests/`（**626 passed + 1 skipped**，耗时 6 分钟），`--cov` 两目录。

**采集结果（一手，★2026-10-14 复验者复算核对）**：真源码总行 **316760**、已覆盖 **4563**、未覆盖 **312197**（**覆盖率 1.44%**）。
★**复算命令**：`python3 -c "import json;d=json.load(open('<tmp>/s3b_cov.json'));..."`（coverage json = `<tmp>/s3b_cov.json`，脚本 `<tmp>/s3b_analyze2.py`）；
四类计数（A 2064 / B 208 / C 356 / D 1028 / E 2093）与关键文件行数**均已复算一致**。
★**1.44% 不是缺陷**：真源码含**全部模型定义 / 310P 专用 / 训练侧 / 未启用模型**，mock 只跑 DSV4 推理子集 ⟹ 低覆盖**正常**；
**关键在"未覆盖里有多少是碰地址的、且属 mock 场景"**。
★★**过滤口径声明（必须带，否则数字不可比）**：上表四类计数 = **`_310p/` + 非 DSV4 模型（`/ops/fla/`/`/kda/`/`/mamba/`/`/minimax`/`/glm`/`/plamo`/`/qwen`）已排除**后的结果
（未过滤时 A 2046 / B 366 / C 364 / D 2522 / E 2835，差异全在"未启用模型/310P"）。
★**教训同 §3.3②**：**计数类结论必须附"可复算命令 + 过滤口径"**，否则数字随口径漂移而不可验证。

**未覆盖碰地址行（按 S3-a 五类，★已过滤 `_310p/`/非 DSV4 模型）**：

| 源类 | 未覆盖碰地址行 | 跨文件 | 判读 |
|---|---|---|---|
| A 算索引 | **2064** | 178 | 大量是**未启用模型/310P**；★DSV4 核心行见下 |
| B 分配指针 | **208** | 104 | 多为 310P/其它分配器路径 |
| C 传地址 | **356** | 60 | ★**集中在 mooncake 连接器族**（mock 的验证对象） |
| D 视图索引 | **1028** | 527 | 大量是模型 reshape（非地址语义） |
| E 核取址 | **2093** | 168 | 大量未启用 kernel |

**★★关键文件未覆盖行（与 mock 真实场景直接相关）**：

| 文件 | 未覆盖碰地址行 | ★判读 |
|---|---|---|
| `vllm_ascend/worker/block_table.py` | **80** | ★**含 `:46-47`（UP-001 根因行 `×compress_ratio`）** |
| `vllm_ascend/worker/model_runner_v1.py` | 37 | ★**含 `:931/:1283`（slot-mapping 调用点）** |
| `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py` | **206** | ★KV 传输主通路 |
| `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py` | 108 | ★hybrid 通路（mock 默认） |
| `vllm_ascend/simple_kv_offload/worker.py` | 6 | ★offload 登记（`register_kv_caches`/`untyped_storage`） |
| `vllm_src/vllm/v1/worker/block_table.py` | 64 | ★含 `:51/:65/:68`（`blocks_per_kv_block`）⟹ **本机归档 v0.23 已打 X' 补丁**（`:68` 列数已对齐 + `:364` `* COMPRESS_RATIO`）；口径勘误见 §3.11 勘误段 |
| `vllm_src/vllm/v1/simple_kv_offload/cuda_mem_ops.py` | 15 | CUDA（非昇腾）offload memcpy 路径 |

**★★最重要的辨析：「未覆盖」必须分两类，不可混为一谈**：

| 类别 | 含义 | 例子 | 归属 |
|---|---|---|---|
| **① 本机单测未达**（**E2E 可达**） | 本机无真 P/D 引擎 ⟹ 这些行只在**容器 E2E 真跑**时才走 | `block_table.py:46-47` / `model_runner_v1.py:1283`（slot-mapping） | ★**S3-c 负责**（用 E2E 负载补） |
| **② 测试形态够不着**（**真实盲区**） | 无论本机还是当前 E2E 负载都走不到 | 310P 路径 / 未启用模型 / CUDA（非昇腾）offload | ★**这才是"未达盲区"**，如实登记 |

**本步产出小结**：
★**关键发现 3**：`block_table.py:46-47`（UP-001 根因行）**在本机单测是"未覆盖"** ⟹ **单测无法发现 UP-001**（印证 §4"单测触发不到"）；
它的暴露**只能靠 E2E 真跑**（S3-c）——这解释了为什么 UP-001 是"**真跑崩出来的**"而非"单测报出来的"。
★**关键发现 4**：C 类（传地址）未覆盖行**高度集中在 mooncake 连接器族** ⟹ **跨进程地址通道是"单测最够不着"的一类**，
而它恰是**盲区面最大的地方**（v0.30 §3.4 显示 C 类通道量 ↑2.5×）。
→ 待 **S3-c** 用负载变形把"① 本机单测未达"尽量顶到"E2E 可达"，并如实登记"② 够不着的"。

### 3.6 ★★S3-b【v0.30】覆盖率反用 —— ★本机不可采，须走容器真源（2026-10-14，如实记录失败）

> **结论先行**：v0.30 的"未达盲区"**本机采不到**（采样结果**不可信**），**必须走容器真源**。
> ★**如实记录**（不掩盖）：本步**未产出可信的 v0.30 未达盲区清单**，等待容器路径（见 §3.6 末）。

**为什么本机不可采（一手证据）**：
- **对象**：`_src_snapshots/v030/`（v0.30 归档）。
- **做法**：临时把工作区两目录换成 v0.30 源，跑全量单测 + `--cov` 两目录。
- **实测结果**：`589 passed, **37 failed**, 1 skipped`；覆盖率 **0.8%（已覆盖仅 3867 行）**——
  ★**远低于 v0.23 的 1%（4563 行）**，**反常**。
- **失败类型分布（`grep` 一手）**：**`ImportError` 30 + `ModuleNotFoundError` 12 + `FileNotFoundError` 20** + AssertionError 17。
- **根因（亲验）**：**v0.30 归档是"纯 Python 子集"，缺 mock 单测必需的真源码文件**——
  `_real_src_loader.py:51` 明确依赖的 `vllm_ascend_src/vllm_ascend/simple_kv_offload/copy_backend.py`
  **在 v0.30 快照里不存在**（`ls` 亲验）；缺失导致大量 import 失败 ⟹ **源未被有效加载** ⟹
  **覆盖率 0.8% 是"加载失败造成的假低"，不代表真实覆盖** ⟹ **据此分析未覆盖行会严重失真**。
- ★**处置**：**已立即还原工作区为 v0.23**（文件数 3386+1341、`_version.py` md5 `1ecf5ff0`/
  `block_table.py` md5 `e17cbf82`、`.git` 保留，**逐项核对一致**）；v0.30 覆盖率样本**弃用**。

**★★方法论教训（进"组合拳"）**：**"覆盖率"本身要可信度检验**——
`覆盖率异常低 + import 失败多` ⟹ **先怀疑"源没加载"而非"真的没跑到"**。
**判据**：失败类型里 `ImportError/ModuleNotFoundError/FileNotFoundError` 占比高 ⟹ 采样作废。
（与 §3.4 的"通道量口径必须同口径才可比"同族：**基座不可比 ⟹ 结论不可比**。）

**v0.30 未达盲区的正确采集路径（待执行）**：
容器 `mock 容器` 内**切到 v0.30 基线**（`scripts/ver_switch.sh v030`；★容器无需占卡，不影响其它容器）
⟹ 用**真 P/D 引擎 E2E**（`e2e_acceptance.sh`）跑 + `COVERAGE_PROCESS_START` 采多进程覆盖率
⟹ 与 §3.4 的 A~E 五类求交。★**容器当前是 v0.23**（版本戳空、无 `compute_slot_mapping.py`，亲验）
⟹ **须先 `ver_switch v030`**。**本步如实标记"待容器路径完成"**。

**★静态可做部分（本机先行，不依赖覆盖率；`<tmp>/s3b_v030_classes.py`，一手）**：
v0.30 源码的**碰地址行全集**（A~E 五类、行级、过滤 `_310p/glm/qwen/mamba/spec_decode`）：

| 源类 | v0.30 碰地址行（files/lines） | v0.23（同口径） | 倍数 |
|---|---|---|---|
| A 算索引 | 211 / 2529 | 114 / 1339 | 1.89× |
| B 分配指针 | 771 / 3263 | 511 / 2174 | 1.50× |
| C 传地址 | 227 / 2685 | 149 / 1501 | 1.79× |
| D 视图索引 | 584 / 2542 | 401 / 1874 | 1.36× |
| E 核取址 | 274 / 4988 | 148 / 2471 | 2.02× |

⟹ **这是 v0.30 的"静态分母"（碰地址行全集）**；容器覆盖率一旦到手，"未覆盖碰地址行 = 分母 − 已执行"即得
（同 §3.5 口径）。★**当前只能给分母，给不了"未达"**（实事求是，不预填动态结论）。

### 3.7 ★★S3-d（本机部分）差分对照：小几何 vs 大几何 ⟹ 「越界可见性随几何放大而崩塌」（2026-10-14）

> **本节目的**：S3-a/b 从"静态 + 覆盖"看盲区；S3-d 用**差分对照**独立互证——
> ★**差分不依赖"想得全"**，靠"**两条路走一遍、不一致处必有东西**"。
> **本机部分**（不碰容器、不占卡）：用 mock 的 numpy 复刻路径做**小几何 vs 大几何**对照。
> **容器/真机部分**见 §3.8（待执行）/ §3.9（真机·占卡·待空闲）。

**实验（一手，`<tmp>/s3d_geom_diff.py`）**：复刻 `triton_cpu_kernels.py:257/:280` 的扁平索引，同一越界 `pos`，扫四种几何：

| 几何（cols=列数, reqs=请求数） | 表长 | **跨列(静默读邻)** | **跨整表(抛 IndexError)** |
|---|---|---|---|
| `cols=2 / reqs=1`（UP-001 初暴露几何） | 2 | **0** | **1**（全抛） |
| `cols=4 / reqs=2` | 8 | **1**（req0 静默） | 1（req1 抛） |
| `cols=64 / reqs=1`（cr=128 真实几何） | 64 | **0** | 1 |
| **`cols=64 / reqs=8`（放大几何）** | 512 | **★7（静默占 7/8）** | 1 |

**★★决定性结论**：**同一越界 pos，几何越大 ⟹ 静默比例越高**——
`reqs=1` 时越界"恰好跨整表 ⟹ 全抛"（**mock 像个探测器**）；
`reqs=8` 时 **7/8 变成"跨列静默读邻请求"**（**mock 的探测能力崩塌**）。
⟹ **实证 §1.3**："mock 的越界检测**只在极小几何有效，放大几何即静默**"——**不是理论担忧，是差分实测**。

★**差分对照的第二重价值**：它把 §1.3 的"**列越界静默**"从"单点观察"变成"**随几何单调变化的规律**"
（几何放大 ⟹ 静默占比 ↑）⟹ **可信度高于孤立样本**（对齐"两路不一致处必有东西"）。

**本机部分产出**：★**关键发现 5**：**mock 越界可见性 = f(几何)，且单调递减**（几何越大越不可见）。
⟹ **守卫判据不应依赖"numpy 是否抛"**（那随几何漂移），**必须显式加范围断言**（§5 S4）。
→ 容器部分（`production` 大几何下 mock 是否真静默）见 §3.8；真机部分见 §3.9。

### 3.8 ★★S3-c【v0.23】负载变形 + 边界逼近（容器 E2E）—— ✅ 四档全部完成（2026-10-14）

> **状态**：**✅ 四档（regress / defect / offload / production）全部完成**（driver 03:48:26 → 05:20:21 UTC，`DRIVER END` + `ALL_DONE`，无超时）。
> 各档 `exit code`：regress **0** / defect **1**（★见下"覆盖率扰动"诚实标注）/ offload **0** / production **0**；四档覆盖率 json 均已采（各 ~18.5MB）。

**目标**（对齐 S3-c 定义）：把 §3.5 的"① 本机单测未达"（如 `block_table.py:46-47`）用**真 E2E 负载**尽量顶到"可达"，
并如实登记"② 真实场景也够不着的"。
**做法**：容器 `mock 容器`（当前 v0.23）内跑 `e2e_acceptance.sh` 四档（`regress`/`defect`/`offload`/`production`）
+ `COVERAGE_PROCESS_START` 采多进程覆盖率 ⟹ 与 §3.3 的 A~E 求交。
**变形维度**（贴近真实场景）：`max_num_seqs`(1/32/100)、序列长度（跨 block_size / compress_ratio / 整表）、
前缀命中率、PD 分离 vs 合一、TP=1/2、★**几何放大**（呼应 §3.7）。
**✅ 采集完成**：四档 exit code + L1~L7 摘要 + 覆盖率 json 均已回填（见下"⟳→✅ 各档结果" + "四档横向对照"）。

**★★首轮执行发现（2026-10-14，一手，★"只有真跑才暴露"）—— 覆盖率插桩把模型加载拖过启动超时**：
- **现象**：regress 档 `exit code = 1`，stdout 报 `[FAIL] P 未就绪 :19200` + `264612 Killed`/`264613 Killed`。
- **根因（逐条亲验）**：① P 的 `p.log` 显示 `Model runner load_model total time: **772.55 seconds**`（插桩拖慢）；
  ② regress START→END = **1012s**；③ `e2e_acceptance.sh:105` `LAUNCH_TIMEOUT="${MOCK_E2E_LAUNCH_TIMEOUT:-**900**}"`
  ⟹ **加载(772s)+初始化 > 900s ⟹ e2e 到点 kill P/D ⟹ "[FAIL] P 未就绪"**；
  ④ **排除 OOM**（dmesg 无 OOM；宿主 available 1697GB）。
- **处置**：**调大 `MOCK_E2E_LAUNCH_TIMEOUT=2400` 重跑**（非 mock 缺陷，纯测量时延）。
  ★重跑已执行（`s3c_restart.sh`，复验者亲为）：停旧 driver → 清 shm(0) → **核对 GLM-5.2 未受影响(count=1)** →
  `export MOCK_E2E_LAUNCH_TIMEOUT=2400` 重启 ⟹ driver.log 确认 `DRIVER START … LAUNCH_TIMEOUT=2400`（env 生效）。
- ★**教训（进"组合拳"）**：**"跑不动"未必是"逻辑错"**——先分清"**超时/资源**"与"**功能失败**"
  （判据：`Killed` + 无 OOM + 加载时长 > 超时 ⟹ 测量时延，非缺陷）。
  这与 §3.6"覆盖率本身要可信度检验"同族：**采样条件本身要先可信，结论才可信**。
- ★★**次生误判（同轮亲历，记录以防再犯）**：重跑后在 MoE init 处见 p.log **10 分钟无新行 + 进程 CPU 增量恒 0（state=`S`）** ⟹
  一度判"**挂了**"；**但复查发现 p.log mtime 在推进**（`Loading safetensors checkpoint shards: 13/70`）⟹
  **真相 = 权重加载是 I/O 密集**（读 70 分片），进程在 `S`（等 I/O）态、CPU 近 0，**不是挂起**。
  ⟹ ★**教训：判"进程是否卡死"不能只看瞬时 CPU 增量**（I/O-bound 阶段 CPU 恒 0 是正常）；须**结合日志 mtime/进度**判断。

**⟳→✅ regress 档结果（2026-10-14 04:08:16 UTC，`exit code = 0`，★复验者亲验 driver.log + stdout.log）**：

| 判据 | 判定 | 内容 |
|---|---|---|
| 启动 | **PASS** | `P:19200 D:19201 proxy:19202 全就绪` |
| **L1 功能正确** | **PASS** | `completion_tokens=8==max_tokens; finish_reason=length` |
| **L2 调用计数(门①)** | **PASS** | `KV 传输 2 笔 == TP(2)×请求(1)=2`（源码静态推导值） |
| **L3 契约零违例(门②)** | **PASS** | 校验器零违例（`MOCK_VALIDATE=1`） |
| **L7 大操作 watchdog(层3)** | **PASS** | 超阈大操作 **548 次全在权重加载栈外** ⟹ 层 1/2 未漏（无新形态权重物化） |
| **L4 数据正确性** | **PASS** | KV 真搬完成且零内容违例（CV1-内容 hook 在真进程内生效） |

⟹ `E2E 验收：全部项 PASS/NA（无 FAIL）⟹ exit 0`。★**S3-c regress 档 = E2E 真跑全绿**（修超时后首跑成功）。

**★★S3-c regress 覆盖率 ∩ 关键行（一手，`<tmp>/s3c_intersect2.py`，本机复算）——★本节核心产出**：

- **总覆盖率 1.44%（本机单测）→ 17.4%（E2E regress）**：`covered_lines=55052` / `num_statements=316283` ⟹ **E2E 真跑把动态可达面顶开约 11×**（印证 §3.5 类别①"本机单测未达 ⟹ E2E 可达"）。
  ★**口径可比性核实**（复验者 2026-10-14 亲验两 json）：本机单测 `num_statements=316760` / files=2250 vs E2E `316283` / files=2246 ⟹ **分母几乎相同（差 477 行 = 工具对极少数文件的行归类差异）** ⟹ **两数字同口径可比**；覆盖行 4563 → 55052（**+50489 行**）。
- ★★**UP-001 根因行被 E2E 顶到**（决定性）：

| 关键行 | E2E regress 是否执行 | 内容 |
|---|---|---|
| `vllm_ascend/worker/block_table.py:47` | ✅ **EXECUTED** | `max_num_blocks_per_req = max(cdiv(max_num_blocks_per_req, compress_ratio), 1)` |
| `vllm_ascend/worker/model_runner_v1.py:1283` | ✅ **EXECUTED** | `self.input_batch.block_table.compute_slot_mapping(` |
| `vllm_ascend/worker/block_table.py:46` | ❌ 未执行 | `max_num_blocks_per_req = max_num_blocks_per_req * self.pcp_world_size`（★条件分支：`pcp>1` 才走） |
| `vllm_ascend/worker/model_runner_v1.py:931` | ❌ 未执行 | 另一条 `compute_slot_mapping(` 调用路径（★形态差异） |

⟹ ★**关键发现 3 得到 E2E 实证升级**：§3.5 判"`block_table.py:46-47` 本机单测未覆盖 ⟹ 单测发现不了 UP-001"，
**S3-c regress 档证明 `:47`（根因行）在 E2E 真跑下确实被执行** ⟹ **这正是 UP-001"只能真跑崩出来"的机制根源**：
根因行**单测够不着、E2E 才走到** ⟹ 单测静默通过、真跑才暴露越界。

- **A~E 五类碰地址行在 E2E 下的达率**（过滤 310p/非 DSV4，口径同 §3.5）：

| 源类 | E2E 执行 | 未执行 | 达率 |
|---|---|---|---|
| A 算索引 | 130 | 1212 | 9.7% |
| B 分配指针 | 106 | 2075 | 4.9% |
| C 传地址 | 247 | 1260 | 16.4% |
| D 视图索引 | 30 | 1855 | 1.6% |
| E 核取址 | 201 | 2270 | 8.1% |

⟹ ★**读法**：E2E regress 是**最小负载**（1 请求 / 8 token），达率仍低是**预期**；**重点不是达率数值，而是"关键行是否被顶到"**
（如上表 `:47` 已被顶到）。**余下未达**多为"未启用模型/310P/未启用 kernel"（类别②真实盲区）+ "需更大几何/更多形态"（由 defect/offload/production 档补）。

- **★★文件级覆盖率明细（E2E regress）——★关键发现 4 的 E2E 实证**：

| 文件 | E2E regress 覆盖 | ★判读 |
|---|---|---|
| `mooncake_hybrid_connector.py`（**mock 默认通路**） | **57.0%**（645/1132） | mock 默认 hybrid ⟹ 高覆盖（E2E 主通路） |
| `simple_kv_offload/worker.py`（offload 登记） | **74.6%**（53/71） | offload 通路的登记部分确被走到 |
| `vllm_ascend/worker/block_table.py`（A 类核心） | **58.4%**（125/214） | A 类核心文件被顶到过半 |
| `vllm_ascend/worker/model_runner_v1.py` | 45.7%（1017/2225） | 主 worker 被顶到 |
| `mooncake_connector.py`（**非 hybrid，plain**） | **12.3%**（236/1924） | ★**mock 默认不跑 plain ⟹ 低覆盖**（"非默认通路即便 E2E 仍低"） |
| `vllm_src/.../v1/mooncake_connector.py`（主仓版） | **0.0%**（0/786） | ★**v0.23 mock 走 ascend 版，主仓版未被调用**（形态差异，非缺陷） |

⟹ ★★**关键发现 4 升级（E2E 侧实证）**：**"跨进程是单测最够不着的一类"在 E2E 侧依然部分成立**——
**默认通路（hybrid）覆盖 57%，但非默认通路（plain）仅 12.3%** ⟹ **换 connector 变体（S11-S15 那类）才会顶到 plain**。
这正是 §3.10 矩阵 C 行"S3-c 负载变形能顶到否"的**判据来源**：**默认负载顶不到；须换变体/换形态**。

**★★defect 档结果（2026-10-14 04:19 起，`exit code = 1`，★复验者亲验 stdout.log）—— ★诚实标注：覆盖率插桩扰动了缺陷复现**：

| 判据 | 判定 | 内容 |
|---|---|---|
| 启动 | PASS | `P:19200 D:19201 proxy:19202 全就绪` |
| **L1 缺陷复现(defect)** | **FAIL** | `未复现 IndexError（mt=64；期望跨块触发）` |
| L2 / L4 | NA | defect 档：EngineCore 已死 / 请求未正常完成 |
| L3 契约零违例 | PASS | 零违例 |
| L7 大操作 watchdog | PASS | 548 次全在权重加载栈外 |

- ★**现象**：响应体**为空**（`---- 响应（共 1 次请求，显示末次）----` 后无内容）⟹ 请求**未产出响应**；
  覆盖率交集显示 **`:47` 与 `:1283` 在 defect 档 `❌ NOT executed`**（与 regress/offload/production 的 `✅` **恰好相反**）。
- ★**判读（不掩饰，SR19）**：这是**覆盖率插桩的时序扰动**，**非** mock 缺陷、**非**"UP-001 不存在"——
  判据：**同一 `defect` 档在无覆盖率时确能复现**（一手铁证：`<tmp>/e2e/p.log:372` `IndexError: index 64 is out of bounds for axis 0 with size 64`，
  栈 `block_table.py:434 compute_slot_mapping → :165 kernel`，即 §3.9 记载的 UP-001 签名）；
  **加了覆盖率后**（模型加载 772s + 每行插桩开销）请求**未在超时内走到 slot-mapping**（`:47` 未执行、响应空）⟹ 缺陷**未被触发**。
- ★★**方法论教训（进"组合拳"）**：**测量手段会改变测量对象**——
  **覆盖率插桩（本为"观察"）扰动了"时序敏感的缺陷复现"** ⟹ **缺陷复现与覆盖率采集不可在同一跑次上强求同时满足**。
  本档**以诚实 FAIL 记录**：S3-c defect 档**在覆盖率下未复现**（不含糊为 PASS），复现铁证取自**无覆盖率的对照跑次**（`KLKX9g`）。
  ★与 §3.6"覆盖率本身要可信度检验"、本节"超时≠逻辑错"**同族**：**采样条件本身要先可信**。

**★★offload 档结果（2026-10-14 04:30 起，`exit code = 0`，6 请求 × 42 token）**：L1-L4 全 PASS（L2 `12 == TP(2)×请求(6)=12`）；
**L5/L6 NA**（eager gate 未开，42-token 负载不触发换出 ⟹ 诚实 NA，与 §3.8 前序 `docs/50-21` 一致）。

**★★production 档结果（2026-10-14 05:19，`exit code = 0`，1 请求 / `prompt_tokens=8401`）—— ★本组最有价值**：
L1-L4 全 PASS；★★**L5 offload 换出 PASS**（exec 账本 `copy_blocks` **物理搬运 4 笔**，D2H 换出 4 / H2D 0；p4 账本 0 笔）
+ ★★**L6 offload 决策 PASS**（CV8 观察到换出决策 **2 次**，零自洽性违例）⟹ **长 prompt 逼出了离心换出的完整链路**（决策 + 物理搬运）。
★这与 regress/offload 的 L5/L6 NA **形成对照**：**同一 mock、同一 v0.23，负载几何（8401 vs 42 token）决定 L5/L6 可达性** ⟹
**S3-c "负载变形"维度的直接证据**：**不是 mock 顶不到，而是小负载真源码 eager gate 不开**（`manager.py:618-642`，§3.8 前序已定位）。

**★★四档横向对照（一手，`<tmp>/s3c_ix_*.py`，每档 ∩ A~E）——★本档核心产出**：

| 档位 | exit | 覆盖率 | A 达率 | ★`:47` 根因行 | `:1283` |
|---|---|---|---|---|---|
| regress | 0 | 17.4% | 9.7% | ✅ EXECUTED | ✅ |
| **defect** | 1 | **12.3%** | **3.2%** | ❌ **NOT** | ❌ |
| offload | 0 | 17.4% | 9.7% | ✅ | ✅ |
| production | 0 | 17.2% | 9.1% | ✅ | ✅ |

⟹ ★**读法**：① **`:47` 在三档正常负载下均被执行**（regress/offload/production）⟹ **UP-001 根因行"E2E 可达"由三档独立复证**；
② **defect 档覆盖率反常偏低（12.3%）且 `:47` 未执行** ⟹ **正是"引擎早死/请求未走完"的覆盖率表征** ⟹ **两者互为佐证**（不是各自孤立的异常）；
③ 四档覆盖率**同一量级（12~17.4%）** ⟹ **分母同口径可比**（`num_statements=316283` 恒定）。
★**关键结论**：**S3-c 证明——UP-001 根因行 `:47` 在真 E2E 负载下可达（三档复证），而"越界能否显形"取决于几何是否跨块边界（production 8401-token 已证）** ⟹
**"单测够不着、E2E 走到"的机制**（关键发现 3）**由四档联合坐实**。

**已回填 §3.10 矩阵 S3-c 列**（A/B/C/D/E 五行均据本节四档结果更新）。

**★★★方法论陷阱（2026-10-14 复验者独立核验抓到，进"组合拳"）—— "覆盖率报告"自身的版本一致性**：
- **背景**：一个辅助采集代理在 driver 跑完后**复跑 `coverage json`**（因它以为容器缺 `_310p/` 若干文件），把容器内 `regress/cov.json` **删除后用 `--ignore-errors` 重新生成**（18699160 B）。
- **复验者核验（对照分析，一手）**：拿该"重生成版"跑**同一交集脚本**，结果与 driver **原版显著不同**：

| 指标 | **driver 原版**（★本节采用） | 代理重生成版（★无效） |
|---|---|---|
| `covered_lines` | 55052 | **42935** |
| `num_statements` | 316283 | **320206** |
| A 达率 | 9.7% | 6.9% |
| `:47`（UP-001 根因行） | ✅ EXECUTED | ✅ EXECUTED |
| `:1283` | ✅ EXECUTED | ❌ **NOT** |

- **根因（复验者亲验）**：**覆盖率报告是"数据↔源码"在报告时刻的映射**——
  ① 重生成时**容器源码已被切到 v0.30**（本节的 v0.30 采集在 v0.23 之后启动），而 **coverage 数据是 v0.23** ⟹ **源/数据版本错配**（`num_statements` 3383 行差异 = 解析到不同版本的文件）；
  ② `--ignore-errors` **吞掉了 `couldnt-parse`** ⟹ 缺文件静默丢弃（`_310p/` 在 v0.30 才补齐）。
  ⟹ ★**重生成版把 `:1283` 从 EXECUTED 翻转成 NOT** ⟹ **若误用，会得出"E2E 顶不到 `:1283`"的错误结论**。
- **★铁证（本节采用 driver 原版）**：driver 四档 `coverage json` 均在 **04:08~05:19（容器 UTC）** 生成，**早于** v0.30 切换（~05:28）⟹ **原版 v0.23 有效**；
  且原版 `files` **无** v0.30 专属键 `ops/triton/compute_slot_mapping.py`、**有** v0.23 `vllm_ascend/worker/block_table.py` ⟹ **版本标记自证**（四档均如此，亲验）。
- ★★**教训（进"组合拳"）**：**"覆盖率数字"必须在"报告时刻源码 == 采集时刻源码"下产出**——
  **切版本基线与"覆盖率报告"是耦合的**；**跨版本切换后严禁对旧版覆盖率数据重跑 `coverage json`**（会静默换源）。
  这与 §3.6"覆盖率本身要可信度检验"**同族**（那次是"源没加载"、这次是"源被换版"），**判据升级为：报告前先核 `files` 键是否含该版专属文件**。

### 3.8.1 ★★S3-c 【v0.30】负载变形 + 边界逼近（★同一 mock、切 v0.30 基线后重跑四档）

> **见 §3.12**（v0.30 切版后单列，避免与 v0.23 混淆）。

### 3.9 ★★S3-d【真机】mock vs 真机差分对照 —— ⏸ 待真机空闲（占卡）；★核心差分**已有前序一手证据**

> **状态**：**⏸ 未按统一口径复采**（真机可能正被他人使用；项目负责人 2026-10-14 指示"真机如果要实际占用卡的话，就先跳过"）。
> ★**Runbook 已备**（`<tmp>/s3d_real_runbook.md`，任务 <id>）：前置=先 `npu-smi info` 确认卡空闲 + 项目负责人同意；
> 做法=真机自身类+真 NPU 张量+真 triton kernel 喂 §3.7 同几何；判据=真机不 trap（静默读脏）vs mock `IndexError`。
> ★★**但核心差分结论已有前序一手真机实测**（2026-10-09，`bugs/UP-001` §8.9/§8.10.2/§8.11，复验者亲验引用存在）——
> 复采只是"按统一差分口径再确认"，**不改变差分成立性**。

**目标**：S3-d 的"mock(numpy 有边界检查) vs 真机(triton 无边界检查) 同输入对照"——
**唯一必须真机实跑**的一项（其余 S3-d 部分 §3.7 已本机完成）。

★★**已有前序一手真机证据（2026-10-09，`bugs/UP-001` §8.9 逐条核对存在）**：

| 观测 | 真机（真 NPU 张量 + 真 triton kernel） | mock（numpy 重写） |
|---|---|---|
| 越界行为 | ★**`NO EXC`（不崩）** —— 真 triton `tl.load(ptr+idx)` **无边界检查** ⟹ 静默 UB 读 | ★**抛 `IndexError`** —— numpy 扁平索引**有边界检查** |
| 读到什么 | §8.10.2 受控实验：同 buffer 相邻切片 `tl.load` **真读到邻居 `9999`**（真实踩内存，**非**自动置 0）⟹ 读到污染值 | 越界索引直接抛异常，**不返回** |
| 严重度 | ★**静默越界读（silent corruption）**（不崩、可能静默错） | **显式崩溃**（把 UB 显式化） |

⟹ ★**差分成立（前序一手证据）**：**"别人不崩我们崩"的根因 = numpy 边界检查 vs triton 指针算术**
（真机**无**修复/规避代码，纯 UB 掩盖）。

**为什么还要复采（待卡空闲，非必需）**：前序是**上一轮 UP-001 专项**口径；S3-d 要的是**与 §3.7 同一几何参数的对照**
（同 `cols`/`pos`/`bs`），以便与本机 §3.7 的"几何↔可见性"曲线**逐点对齐**。**这一步不改差分结论**，只增"逐点一致"证据。
**前置**：先确认卡空闲（`npu-smi info` / 显存占用 / 运行进程）→ 若生产在跑则**不做**。
**关联**：`bugs/UP-001` §8.9/§8.10.2/§8.11（**已有一手**）；memory `project/mock_910b_indexerror_rootcause.md`（真机终极裁决）。

### 3.10 ★★S3-e 盲区矩阵汇总（**组合拳五法交叉**，2026-10-14）

> **本节目的**：把 S3-a（静态源头枚举）/ S3-b（覆盖率反用）/ S3-c（负载变形）/ S3-d（差分对照）/ S3-e（矩阵）
> **五法在同一张表上交叉**，回答项目负责人关切的两个问题："**盲区范围是什么**"+"**全不全**"。
> **不是**把五法结果并列，而是**交叉求交**：每条源类同时看"静态有没有 / 动态达没达 / 变形能顶到否 / 差分歧没歧"。
> ★**诚实原则**（SR19）：**未完成的格子留空并标注状态**，不臆断、不预填。

**★★主矩阵（行 = A~E 源类，列 = 五法交叉）**：

| 源类 | S3-a 静态（源头量 v0.23→v0.30） | S3-b 覆盖（动态是否达，v0.23） | S3-c 负载变形（E2E 能否顶到，v0.23） | ★★**S3-b/c【v0.30】（同负载重跑，§3.12）** | S3-d 差分（有无不一致） | **S3-e 判决** |
|---|---|---|---|---|---|---|
| **A. 算索引** | slot-mapping/block-table kernel（v0.23 在 vllm 主仓 `block_table.py:326`；v0.30 迁 vllm-ascend） | ★**UP-001 根因行 `block_table.py:46-47` 本机单测未覆盖**（关键发现 3）；★**E2E regress 已顶到 `:47`（EXECUTED）**（§3.8） | ★★**四档 E2E 实证（§3.8）**：`:47` 在 **regress/offload/production 三档均 ✅ EXECUTED**；**defect 档 ❌（覆盖率插桩致请求未走完）**；★**production 档（8401-token）跨路几何已证 L5/L6 真 PASS** | ★★**四档实走 fused-groups 路径**（`compute_slot_mapping.py:**370**` ✅ 四档 EXECUTED；单选 kernel `:184` NOT）⟹ **路径实走、非"未触发"**；★**defect 档不早死**（覆盖 15.5% 与 regress 齐平）⟹ 越界"洗成 0"而非崩 | ★**小几何生效/大几何静默 = f(几何) 单调递减**（关键发现 5）；★**v0.30 融合 kernel（per-group 口径+窗口 mask）⟹ 两版实走路径不同**（§3.4 机制修正） | ★★**盲区确认**：静态有探测器（numpy）但**动态单测够不着 + 可见性随几何崩塌** ⟹ **必须 S4/S1 显式断言** |
| **B. 分配指针** | `acl.rt.memcpy` 通路；memcpy 56→95 | 未覆盖 208 行（多 310P） | ★**四档 E2E 均未新增 B 类可达面**（B 达率 0.8~4.9%，最低；剩余多为 310P/未启用分配器 ⟹ **负载变形顶不到**） | ★**v0.30 四档 B 达率恒 3.0%（比 v0.23 更平）**；分母 3269（v0.23 2174）⟹ **地址面扩张但可达面未同步** | ★**无版本差分**（`device_allocator/` + `acl.rt.memcpy` 通路 v0.23=v0.30 未变，亲验 `_src_snapshots/v030/`）⟹ 盲区**两版同** | ★★**盲区确认（B4）**：`_acl_memcpy` **零校验**（`dst/count` 裸 `memmove`）⟹ **S5** |
| **C. 传地址** | kv_transfer 205→515（↑2.5×） | ★**未覆盖 356 行，高度集中 mooncake 连接器族**（关键发现 4） | ★★**E2E 实证：默认通路 hybrid 覆盖 57.0%，非默认 plain 仅 12.3%（§3.8 文件级）** ⟹ **负载变形顶不到 plain，须换 connector 变体** | ★**v0.30 四档 C 达率恒 12.5%**（v0.23 16.4%）；★**production 档 L2/L4 全 PASS**（KV 12 笔契约成立） | `zip` 静默截断（CV7 已盯） | ★**中等**：KV 通路校验收厚（CV1/2/4b/7），**但跨进程是单测最够不着的一类** |
| **D. 视图索引** | `.view/.reshape/untyped_storage` 广布 | 未覆盖 1028 行（多模型 reshape，非地址语义） | ★**四档 E2E 达率 0.0~1.6%（最低）** ⟹ **D 类"元素级取址"任何负载都顶不到**（无 hook 可见 ⟹ 覆盖数本身也不代表"可达"） | ★**v0.30 四档 D 达率恒 1.3%**（同 v0.23 量级）⟹ **两版都是"元素级取址"盲区** | ★**亲验：`tensor[k]` 元素级取址不触发 `data_ptr`**（关键发现 2） | ★★**盲区（净新增 S6）**：元素级取址**永远不进注册表** ⟹ 无 hook 可见 |
| **E. 核取址** | `@triton.jit` 169→327 文件 | 未覆盖 2093 行（多未启用 kernel） | ★**四档 E2E 达率 4.1~8.1%；未达多为未启用 kernel（310P/其它模型）⟹ 负载变形顶不到**；★**UP-001 的 kernel 本身（`block_table.py:326`）在 A 类已证可达** | ★**v0.30 四档 E 达率恒 7.2%**；★**triton kernel 体不被 coverage 逐行记录**（@jit 编译期 trace）⟹ **E 类"执行"只能看 Python 层启动点**（§3.12 方法学） | ★**v0.23 块表访问无范围 mask（UB 读脏）→ v0.30 加块表访问级 mask（返 0）**：**全程静默** | ★★**盲区（B2）**：真机 UB 不 trap；v0.30 mask 使越界**更静默**（掩盖而非暴露） |

**★★"全不全"的矩阵式回答**（回应项目负责人）：

| 维度 | 结论 | 依据 |
|---|---|---|
| **静态源头是否穷举** | ✅ **穷举完备**（MECE 检验过：算/分/传/视/核 五类互斥且无第六类） | §3.3 MECE 检验段 |
| **动态覆盖是否穷举** | ❌ **无法穷举**（覆盖率只证"跑到的"；"没跑到的"永远是下界） | §3.5 + §3.6（v0.30 本机不可采） |
| **变形能否顶到全部** | ❌ **不能**（外在输入条件限制；310P/未启用模型/CUDA offload **任何负载都够不着**） | §3.5 类别② |
| **差分能否兜底** | ⚠️ **部分**（差分只证"两路不一致处必有东西"，**不能证"一致处必无东西"**） | §3.7 结论 |
| ★**综合** | ★**"全" = 静态源头全（有限可穷举）+ 动态覆盖不强求全（诚实标下界）** | 本矩阵 |

★**方法论总纲（项目负责人 "一个或多个方法论" 的答复落地）**：
**静态给出"可能出事的全集"（有限、可穷举）→ 动态给出"确实跑到的子集"（下界、诚实标）→
变形/差分给出"顶不到的为什么顶不到"（归因）→ 三者交叉 = 盲区范围 = "全集 − 确实可达"**。
**这是"枚举式完备"而非"证明式完备"**——不宣称"没有未知"，而宣称"**已知源头已穷举，动态未达已归因**"。

**★★S3-c 列填法（✅ v0.23 + ✅ v0.30 均已完成，2026-10-14）**：
- ✅ **v0.23 四档** ⟹ §3.8；✅ **v0.30 四档**（同负载同口径重跑）⟹ §3.12。
- ★**判读结论**：① 把 §3.5 的"① 本机单测未达"行（`block_table.py:46-47`）用 **E2E 四档**验证 "**E2E 可达**"——**`.47` 在三档 ✅ EXECUTED**（`defect` 档因插桩扰动未走完，诚实标注）；
  ② 仍不可达的（310P/CUDA/元素级取址）如实登记为"**② 测试形态够不着**"——**B/E 类未达主因 = 310P/未启用 kernel，D 类 = 元素级取址无 hook（任何负载都顶不到）**。
- ★**v0.30 侧**：**四档同负载重跑完成** ⟹ **A 类实走融合 kernel（`:370` ✅）；B~E 达率与 v0.23 同量级且四档更平**；**defect 档不早死**（结构性消除的 E2E 佐证）。
- ★★**方法学新增（v0.30 覆盖率暴露）**：**triton `@triton.jit` kernel 的"体"不被 coverage 逐行记录**（编译期单独 trace）⟹ **E 类"是否执行"只能看 Python 层的*启动点*（launch site）**；★**初稿把 WATCH 盯在 kernel 体 ⟹ 误判"未执行"**（详见 §3.4 机制修正 + §3.12 判读①）。

**★★数字可信度核对（复验者 2026-10-14 亲复算，对齐 内部工程规范"逐条独立验证"纪律）**：

| 数字 | 来源 | 复算结果 | 判定 |
|---|---|---|---|
| 覆盖率 316760/4563/312197 | §3.5 | ✅ 完全一致（1.44%） | **可复算** |
| A/B/C/D/E 未覆盖行 2064/208/356/1028/2093 | §3.5（`s3b_analyze2.py` 过滤口径） | ✅ 完全一致 | **可复算** |
| 关键文件行数 80/37/206/108/6/15 | §3.5 | ✅ 一致；`vllm_src/.../block_table.py` 65→**64**（已勘误） | **可复算** |
| §3.11 "v0.23 kernel 不乘 compress_ratio" | §3.11 | ❌ **口径错误** ⟹ 见下方勘误段（本机归档 v0.23 **已打 X' 补丁**） | **已勘误** |
| §3.3/§3.4 扫描计数（146/51/158；388/89/397） | §3.3/§3.4 | ❌ **无法精确复算** ⟹ 已改为可复算值（147/56/205；406/95/515）+ 附复现命令 | **已勘误**（见 §3.3②/§3.4 自核补正） |
| `@triton.jit` 169→327 | §3.3/§3.4 | ✅ 一致 | **可复算** |
| 关键发现 2（`tensor[k]` 不触发 `data_ptr`） | §3.3 | ✅ 亲验复现（view 0 / `v[3,3]` 0 / narrow 0 / 显式取址 1） | **可复算** |
| v0.23 四档覆盖率 | §3.8 | ✅ 一致（regress 17.4% / defect 12.3% / offload 17.4% / production 17.2%；分母恒 316283） | **可复算**（`s3c_ix_*.py`） |
| ★`.47` 四档执行态（3×✅ + defect ❌） | §3.8 | ✅ 一致（regress/offload/production EXECUTED；defect NOT） | **可复算** |
| defect 档无覆盖率时复现 IndexError | §3.8 | ✅ 亲验铁证（`<tmp>/e2e/p.log:372` `index 64 out of bounds for axis 0 with size 64`） | **可复算** |
| v0.30 四档覆盖率 | §3.12 | ✅ 一致（regress 15.5/defect 15.5/offload 15.5/production 15.5%；分母恒 466743） | **可复算**（`s3c_intersect_v030.py`） |
| ★v0.30 实走 fused 路径（`:370` ✅ / `:184` ❌） | §3.12 | ✅ 一致（四档均 fused；单选 kernel 体零执行） | **可复算** |
| ★v0.30 `blocks_per_kv_block=1`（非 hybrid） | §3.4/§3.12 | ✅ 一致（`vllm/v1/worker/block_table.py:95` ✅ / `:109` ❌） | **可复算** |
| ★v0.30 defect 档不早死（覆盖齐平） | §3.12 | ✅ 一致（15.5% vs v0.23 defect 12.3% 凹陷） | **可复算** |
| ★★覆盖率报告版本一致性（切版后重跑陷阱） | §3.8 | ✅ 亲验（原版 55052/316283 vs 重生成 42935/320206；`:1283` 翻转） | **可复算** |

★**结论**：**结构性结论（MECE 分类 / 关键发现 / 趋势）全部可复算**；**唯二缺陷 = §3.3/§3.4 的原始扫描绝对值不可复算**（已改可复算值）。
⟹ **本报告的数字可信度高；凡引用均附复现命令**（践行"引用数字前必须能复算"，与"引用行号前必须核对存在"同族）。

---

### 3.11 ★★S3-d（静态差分）v0.23 vs v0.30 的 A 源类**架构级迁移** + 暴露 mock 拦截的脆弱性（2026-10-14）

> **本节 = S3-d 的"v0.23 vs v0.30 对照"部分**（纯本机两快照比对，不碰容器）。★差分价值：**两版结构不一致处，必有"版本绑定假设"**。

**差分发现（一手）**：

| 维度 | v0.23 | v0.30 |
|---|---|---|
| slot-mapping kernel **宿主** | ★**vllm 主仓**：`vllm/v1/worker/block_table.py:326 _compute_slot_mapping_kernel` | ★**vllm-ascend**：`vllm_ascend/ops/triton/compute_slot_mapping.py` + `ops/triton/v2/block_table/compute_slot_mappings.py` + `ops/triton/packed_cache_slot_mapping.py` |
| vllm-ascend 侧 | 只**调用**主仓 kernel（`worker/block_table.py:compute_slot_mapping`） | **自己拥有** kernel（含 v1/v2 两套） |
| 列跨度口径 | `÷ compress_ratio`（X' 修正后 `virtual_block_size *= COMPRESS_RATIO`） | `blocks_per_kv_block`（`= block_size // kernel_block_size`）+ mask |
| ★**A 类宿主面（`worker/v2/`）** | `worker/v2/` **22** 个 py（`spec_decode/` 单一支线） | `worker/v2/` **41** 个 py（★净增 `eplb.py`/`kvpp.py`/`pcp_manager.py`/`pp_transport.py`；`spec_decode/` 扩为 `dflash`/`dspark`/`autoregressive` **三支线**）⟹ **A 类地址源头宿主面近翻倍**（实测 `find <ver>/vllm_ascend/worker/v2 -name '*.py' \| wc -l`） |

**★★核心差异 = A 源类的"算索引"代码从 vllm 主仓搬到 vllm-ascend**（**架构级迁移**）。

**★★★由此暴露的 mock 脆弱性（净新增发现，呼应硬约束 #6）**：
mock 的 numpy 重写是**按 kernel 名注册的字典**（`triton_cpu_kernels.py:453` `_CPU_KERNELS["_compute_slot_mapping_kernel"]`；
`:453` 附近还有 `["triton_rms_kernel"]`；v0.30 的 `_fused_groups_cpu_impl` 同理按名注册）——
⟹ **这是"名字清单式拦截"**（内部工程规范 硬约束 #6 明令**只允许作兜底层**）。
**风险**：**下一次 vllm 升级若改 kernel 名/迁宿主**（v0.23→v0.30 已发生过一次！），
`_CPU_KERNELS` **静默失配** ⟹ **该 kernel 不再被 numpy 接管** ⟹ **越界检测彻底失效**（且无任何告警）。
⟹ ★**实证了 §3.3 的判断**：**应挂 `data_ptr`（结构性入口）而非 kernel 名**——
`data_ptr` hook **不依赖任何 kernel 名**，v0.23→v0.30 的 kernel 迁移**不影响它**。

**本步产出小结**：★**关键发现 6**：**v0.23→v0.30 的 slot-mapping 宿主迁移，恰好证明 mock 现有"按 kernel 名拦截"是脆弱的**
（这次侥幸适配了，因为 mock 手工加了 v0.30 的 kernel 名；**下次未必**）。
⟹ **强化 §5 S1/S4 的锚点选择**（挂 `data_ptr` 而非 kernel 名）。

★★**勘误（2026-10-14 复验者亲验，必须带口径 —— 上表"v0.23 列"代表 `pristine upstream v0.23`，≠ 本机归档 v0.23）**：

| "v0.23" 所指 | kernel `virtual_block_size` | 状态 | 出处 |
|---|---|---|---|
| **(a) pristine upstream v0.23** | `block_size * TOTAL_CP_WORLD_SIZE`（**不乘** compress_ratio） | ★**UP-001 越界**（真机部署态，`bugs/UP-001` 根因） | `bugs/UP-001` §8；上游 `7bce23cc0` |
| **(b) 本机归档 v0.23**（`mock_910b/vllm_src/`） | `block_size * TOTAL_CP_WORLD_SIZE * **COMPRESS_RATIO**`（`:364` **已乘**）+ 列数 `max_num_blocks_per_req * blocks_per_kv_block`（`:68` **已对齐**） | ✅ **已打 X' 补丁**（2026-10-09 项目负责人授权改两仓） | memory `mock_910b_indexerror_rootcause.md`；项目负责人 |

⟹ **上表"A 类越界行为 v0.23 列"描述的是 (a) pristine**（越界、块表访问无范围 mask、UB 读脏；掩码仅护位置维）；
**本机归档 (b) 已被 X' 修复**（列跨度 `bs*cr`、槽步长 `bs`、注释见 `:355-363`）⟹ **不可用本机归档 (b) 直接演示"v0.23 越界"**
（要复现 (a) 的越界须去掉 (b) 的 `* COMPRESS_RATIO`，或用真机 pristine 部署）。
★**方法论教训**：**"版本号" ≠ "代码状态"** —— 同名 v0.23 可能是"**已打补丁归档**"或"**pristine 部署**"两种；
引用"某版本行为"前**必须说明是归档态还是 pristine 态**（与 §3.5"计数必附口径"同族，本次属"版本态必附口径"）。

### 3.12 ★★S3-b/S3-c【v0.30】覆盖率反用 + 负载变形（★同一 mock、切 v0.30 基线后重跑四档）

> **本节目的**：v0.30 侧的"未达盲区"（S3-b）+ "负载变形能否顶到"（S3-c）。§3.6 已如实记录**本机不可采**（覆盖率 0.8% 假低）⟹ **必须走容器真源**（切 v0.30 基线 + 真 P/D E2E 覆盖率）。本节 = 该容器路径的产出。
> **切版记录（一手）**：`bash scripts/ver_switch.sh v030`（★**本机运行**，见下"执行坑"）⟹ `[switch] 复制完成` + `[md5] vllm_src: OK（**3087** 文件全一致）` / `vllm_ascend_src: OK（**933** 文件全一致）` + `.so` 恢复 2156776B（v0.30 版）+ 版本戳 `v030`。
> **覆盖率采集**：容器内 `cov_run_all_v030.sh`（`COV_ROOT=<tmp>/v030_cov`，与 v0.23 数据隔离）四档串行，`MOCK_E2E_LAUNCH_TIMEOUT=2400`；起始 `05:29:16 UTC`。

**★★v0.30 静态分母（碰地址行全集，行级 MECE，§3.4/§3.6 已列）**：A 2529 / B 3263 / C 2685 / D 2542 / E 4988。
**★★v0.30 四档动态结果（2026-10-14 05:29:16 → 06:20:51 UTC，`DRIVER END` + `ALL_DONE`，~51 分钟）**：

| 档位 | exit | 覆盖率 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|---|
| regress | **0** | 15.5% | ✅ | ✅ 2==2×1 | ✅ | ✅ | — | — | ✅ 422 栈外 |
| **defect** | **1** | 15.5% | ❌**未复现** | NA | ✅ | NA | — | — | ✅ 422 |
| offload | **0** | 15.5% | ✅ | ✅ 12==2×6 | ✅ | ✅ | NA | NA | ✅ 420 |
| production | **0** | 15.5% | ✅ | ✅ 2==2×1 | ✅ | ✅ | **✅ 16 笔 D2H** | **✅ 2 次决策** | ✅ 420 |

★**判读（对照本节"预注册判据"）**：
- ★★**预期①（A 类关键行四档均执行）—— 部分成立但需修正 WATCH 目标**：v0.30 E2E 实走 **fused-groups** 路径（`ops/triton/compute_slot_mapping.py:370` ✅ 四档均 EXECUTED），**非**单选 kernel（`:184`/`_compute_slot_mapping_kernel` 体零执行）。★初稿把 WATCH 盯在单选 kernel 体（`:60/68/75/77/84`）⟹ **"未执行"是 WATCH 选错、不是路径缺失**（详见 §3.4"机制修正"）。
- ★★**预期②（defect 档 `FAIL 未复现 IndexError` = 结构性消除的正面证据）—— 成立**：v0.30 defect 档 `L1 缺陷复现=FAIL 未复现`（`exit 1`），**且引擎未早死**（覆盖率 15.5% **与 regress 齐平**，对比 v0.23 defect 的 12.3% 凹陷）。
  ★**但须严谨**：v0.23 的 defect 档在**覆盖率插桩下也未复现**（§3.8 已述），故"未复现"单条不足以区分版本；**决定性对照 = 覆盖率形态**（v0.23 defect 凹陷+`:47` missed = 早死；v0.30 defect 齐平 = 正常跑完）**+ 路径实证**（v0.30 走有 mask 的融合 kernel）。
- ★★**预期③（B/C/D/E 同量级）—— 成立，且 v0.30 四档比 v0.23 更"平"**：

| 源类 | v0.30 regress | defect | offload | production |
|---|---|---|---|---|
| A 达率 | 8.6% | 8.6% | 8.6% | 8.6% |
| B 达率 | 3.0% | 3.0% | 3.0% | 3.0% |
| C 达率 | 12.5% | 12.5% | 12.5% | 12.5% |
| D 达率 | 1.3% | 1.3% | 1.3% | 1.3% |
| E 达率 | 7.2% | 7.2% | 7.2% | 7.2% |

★**四档数值几乎完全相同** ⟹ **v0.30 无"某档早死导致覆盖凹陷"**（与 v0.23 形成对照）⟹ **再次佐证 defect 档在 v0.30 不再早死**。
★**与 v0.23 对比**：A 达率 9.7%→8.6%（分母从 316283 涨到 466743，**v0.30 地址面扩张** ⟹ 达率被摊薄，**绝对执行行数未必降**）；B/D/E 达率同量级；C 12.5%（v0.23 16.4%）。
- ★★**L5/L6 在 v0.30 production 档真 PASS**（16 笔 D2H + 2 次决策），regress/offload 档 NA（同 v0.23：负载几何决定）⟹ ★**"offload 换出"两版行为一致**，**UP-001 修复未回退 offload 通路**。

**⟹ ★★S3-c【v0.30】核心结论**：**同一 mock、同一负载矩阵，v0.23 → v0.30 的唯一实质差异是 A 类越界路径**（v0.23 走无 mask 单选 kernel ⟹ mock 抛 IndexError；v0.30 走有 mask+per-group 融合 kernel ⟹ 不崩）；
**B/C/D/E 及 L1-L7 门两版一致** ⟹ **"结构性消除"由差分单测（§3.4 §3.9）+ E2E 覆盖率路径实证 + defect 档不早死 三重证据坐实**。

**已回填 §3.10 矩阵 v0.30 列**（A~E 五行）。

**★★执行坑（2026-10-14 实测，进"组合拳"）—— `ver_switch.sh` 必须在本机运行，不能在 真机宿主上**：
- **现象**：`ssh -p <端口> <部署机> "bash <repo>/scripts/ver_switch.sh v030"`（宿主侧跑）⟹ `[FAIL] 上传 do_switch.sh 失败` + 两次 `lost connection`；`probe_cur_ver` 也返空（"无法探到当前版本"）。
- **根因（亲验）**：脚本内 `rsh`/`rdk` = `ssh -p <端口> <部署机> …`，**假定从"本机"运行**；而**在 真机宿主上** `ssh -p <端口> <部署机>` ⟹ **`Connection refused`**（<端口> 只对**我的本机**经隧道暴露）⟹ 脚本内所有 `scp`/`rdk` 全失败。
- **正解**：`cd <本机 repo>/mock_910b && bash scripts/ver_switch.sh v030`（本机跑，本机 `<本机>:<端口>` 可达 + 本机 `<tmp>/v030_*.tgz` 在场）。
- ★**教训**：**"宿主侧脚本" ≠ "可在宿主上跑"** —— 凡脚本内部用 `<本机>:<端口>` 的，**运行位置必须是"能访问该端口的一方（本机）"**。与坑族"ssh 引号拆词"同类：**ssh 的"从哪跑"是脚本契约的一部分**。

**✅ 已闭环（2026-10-14）**：四档表（exit + L1~L7 + 覆盖率 + A~E 达率）已填于本节上方；横向对照见本节"判读③"表；§3.10 矩阵 v0.30 列已回填；产物归档 `<artifacts>/v030_*_cov_summary.json`。
★**收尾**：容器已 `ver_switch.sh v023` 切回默认基线（幂等，无残留进程）。
★**★关键行口径更正**：WATCH 目标是 **Python 层启动点**（`compute_slot_mapping.py:{160,174,184,333,349,370}` + `worker/block_table.py:{46,60,84,91,157,184}`），**非** kernel 体（`@triton.jit` 体不被 coverage 逐行记录）——初稿盯 kernel 体（`{60,68,75,77,84}`）误判"未执行"，已更正。

---

## 4. 不启用 mock，用别的办法能否发现 UP-001？

> ★**对抗后收紧**（原稿"基本不能"外推过度；现限定到**已验证范围**，未验证项如实标注）。

| 手段 | 能否发现 | 证据强度 |
|---|---|---|
| **真机 vllm-ascend 跑** | ❌ **不能** | ★**一手实测**（UP-001 §8.9）：真 NPU 张量实跑，`total=262148/524292` 越界时真 kernel **`NO EXC`（不崩）**，读污染值 |
| **纯静态分析（mypy/pylint/AST）** | ❌ **不能** | 逻辑推导：越界是**运行期数值**，静态看不到 |
| **单元测试（不真跑长序列）** | ❌ **不能** | 逻辑推导：短序列不触发 `pos≥64` |
| **真机 + 专用 NPU sanitizer** | ⚠️ **未验证** | ★**未测**（需真卡+工具链；本报告无一手证据） |
| **真机 + 打开 triton 边界检查** | ⚠️ **未验证** | ★**未测**（v0.23 昇腾 triton 是否支持未知） |
| **★mock（numpy 重写）** | ⚠️ **特定几何下能** | ★**亲测**：numpy 扁平索引**列越界静默 / 跨整表才抛** ⟹ **只在极小几何下**暴露 UP-001 |

**结论（收紧版）**：
- **在已验证范围内**，UP-001 属于「**真机静默、静态看不到运行期量、单测触发不到**」的场景 ⟹ mock 是**够得着的那一环**；
- **但有两项"未验证"不得并入结论**（昇腾是否**全 kernel** trap？CANN 是否有**内存保护**？）——**如实标注为未验证**；
- ★**mock 也非"必然能发现"**：它只在**特定几何**（表短）下暴露；**放大几何即静默**（§1.3）。

★**反直觉但成立的推论**：**UP-001 在真机上比在 mock 上更危险**——
真机不崩、问题被掩盖；mock（在特定几何下）崩了、反而把它暴露。
**这正是 mock 的价值：把真机"沉默的错误"变成"可见的失败"——但前提是"恰好踩中会抛的几何"。**

---

## 5. 补齐清单（建议，待项目负责人裁定后落地）

> 原则（对齐 内部工程规范 硬约束 #6）：判据必须是 **①语义上下文 / ②结构性入口 / ③大操作阈值** 之一，
> **不得靠"恰好经过某条路径"**（这正是当前越界检测脆弱性的根源）。
>
> ★★**对抗后诚实标注修正**（[`1x_29`](1x_adversarial_reviews/1x_29_oob_detection_boundary_adversarial.md) §3）：
> **原稿把 S1/S3/S4 一律标"②结构性入口"是不诚实的**——"盯某条函数路径的输出"**不满足**"结构性入口"
> 的严格定义（②的核心是**"语义上必然经过"**，如 `EXEC_NPU_CMD` 是唯一宏入口）。
> `compute_slot_mapping` 是**可被绕过/改名的具体调用**（§3 B1 已承认"若 kernel 未被重写就没有检查"）。
> ⟹ 下表**如实标注**：**S1/S4 的本质是"把'靠路径'从隐式变显式"，不是凭空获得结构性保证**；
> **真正的结构性锚点仍待 S3 盘点后确定**。
>
> ★★**2026-10-14 更新（S3-a 已找出真结构性锚点）**：§3.3 亲验发现 **`torch.Tensor.data_ptr()` 是"张量→裸地址"的
> 语义唯一入口**（mock 已在 `triton_cpu_kernels.py:83-110` hook 它，建 addr→tensor 注册表）⟹
> **S1/S4 可从"弱结构性"升级为真②**（详见下表"判据类型"列更新）。
> ★**但有一条边界**（§3.3 亲验）：`data_ptr` hook **看不到"元素级取址 `tensor[k]`"**（D 源类），
> 故"真②"只覆盖"**显式取裸地址**"的路径，**D 源类需另设手段**（下表 S6）。

| # | 建议 | 目标 | 判据类型（★2026-10-14 更新） | 复杂度 |
|---|---|---|---|---|
| **S1** | 新增 `cv_slot_mapping_bounds` 校验器 | 主动校验 slot-mapping/block-table 索引算出的块号 ∈ 合法表范围（把 UP-001 从"跑崩"变"自动报"） | ✅ **升级为②**——挂 `data_ptr` hook 取"表张量真实长度" + 在 kernel 取址处判界（**锚点 = `data_ptr` 语义唯一入口**） | 中 → **✅ lite 档已实装（L1，见 §5.1）**；全量（块号上界 `num_blocks`）待池容量通道 |
| **S2** | 补"目标侧覆盖检测" | 校验每个被写入的块**只属于本请求**（对应项目负责人"写错覆盖别人的"） | ①语义上下文（请求↔块归属） | 中高 → **⚠️ 仅"结构档"实装于 L1（列边界）；语义档（请求↔块归属）待独立层** |
| **S3** | 梳理"无边界检查通道"清单（~~B1~B5~~ **改用 A~E 成因分类**） | ★**已于 §3.3 完成**（A 算 / B 分 / C 传 / D 视 / E 核，MECE） | **✅ 盘点动作已完成**（§3.3/§3.4） | — |
| **S4** | 把 numpy 隐式行为**显式化** | 在 CPU kernel 的地址取用处**显式加边界断言**（不依赖 numpy 隐式/几何依赖行为），使越界**必然报错且报因** | ✅ **升级为②**（同 S1，挂 `data_ptr` hook 已知表长）★**须解决 §3.7 的"放大几何即静默"** | 低 → **✅ 已实装（L1）**：列边界判据解决 §3.7"放大几何即静默" |
| **S5** | 补 B4（显存分配器 `acl.rt.memcpy`）越界校验 | 项目负责人"双向搬运"的核心缺口：给 `_acl_memcpy` 加 `dst/count` 边界检查 | ②结构性入口（`acl.rt.memcpy` 是该分配的**唯一** memcpy 入口） | 中 |
| **S6** | 🆕 **D 源类（元素级取址）覆盖** | §3.3 净新增：`tensor[k]` 取址**不经过 `data_ptr` hook** ⟹ 需独立手段（如 hook `Tensor.__getitem__`，或对"用作间接地址的标量取址"加断言） | ⚠️ **待定**（需进一步确认"哪些 `tensor[k]` 结果是当地址用的"——S3-c/d 数据后定） | 中高 |

★**优先级建议**（2026-10-14 更新）：**S4（低成本显式化，且已可挂真 `data_ptr` 锚点）→ S1（补 slot-mapping 校验）→ S5（补 memcpy 校验）→ S6（D 源类，需先摸清用途）→ S2（最复杂）**。
★**S3 已闭环**：§3.3 的 A~E 成因分类 + §3.4 双版本对比 = "盘点盲区全貌"**已完成**（比原 S3 的"B1~B5"更完备）。
★**S1 与 UP-001 直接对应**：UP-001 是"跑出来"的，S1 让它从**"跑出来"变"算出来就报"**（且**不受几何影响**，解 §3.7 的病）。
★**S5 与项目负责人设想直接对应**：项目负责人要"校验所有 CPU↔NPU 通信"，`acl.rt.memcpy`（显存分配器路径）是 B4 盲区，
`acl.rt.memcpy` 是**该分配器唯一 memcpy 入口**（`camem.py:27` 唯一使用者）⟹ 满足②"语义必然经过"。

---

### 5.2 ★★落地受阻记录：S5 / S6 的「落点在 mock 默认部署下无真实触发路径」（2026-10-14，任务 <id>/<id>）

> **背景**：按项目负责人「按层复用」拆出 **L2（S5）/ L3（S6）** 两层。两层 change-plan 均**先经对抗 A 攻击设计**，
> 复验者逐条亲验后**均得出同一结论**：**这两层的落点在 mock 默认部署下无真实触发路径** ⟹ 若强行落地，E2E 门**恒 NA**
> （比不接线更坏：接线了却永不触发）。归档：`1x_33`（L2/S5）+ `1x_34`（L3/S6）。

**L2 / S5（`acl.rt.memcpy` 显存搬运层）——不可达，CONFIRMED（决定性）**：
- 落点 `_acl_memcpy`（`mock_acl/__init__.py:29-40`，当前裸 `ctypes.memmove` 零校验）**唯一使用者 = `camem.py:27`**。
- 亲验 **`npu_runtime.py:549-561`**：mock 对 `NPUPluggableAllocator`/`MemPool`/`use_mem_pool`/`memory_snapshot` **显式 `raise NotImplementedError`**。
- 亲验 **`vllm_src/vllm/config/model.py:297`**：`enable_sleep_mode` **默认 False**；mock 脚本（`start_common.sh`/`e2e_acceptance.sh`）**未设**它。
- ⟹ `CaMemAllocator.sleep()`/`wake_up()`（`worker.py:216` 需 `CaMemAllocator.get_instance()`）**永不调用** ⟹ `acl.rt.memcpy` **永不调用** ⟹ `_acl_memcpy` **永不调用** ⟹ **L2 落点结构性不可达**。
- ★**旁路辨析（防误并）**：KV offload 的 `aclrtMemcpyBatchAsync`（`copy_backend.py:4` → `torch.ops._C_ascend.swap_blocks_batch`）是**另一条 C++ 入口**，且**已被 L5 exec hook + `cv4_addressing`/`cv1_offload` 覆盖** ⟹ **不属 L2 范围，也不构成新盲区**。
- ★**判据困境**：真源码把 `destMax` 从 `size_in_bytes` 自推（`camem.py:214` `dest_max = cpu_ptr + size*2`）⟹ 契约界判据 `count <= destMax-dst` **恒真（同义反复）**；mock 侧 `acl.rt.malloc = lambda size:0`（`:63`）是 **no-op ⟹ 无独立登记源** ⟹ 唯一能判的只剩"畸参数检测"，对 UP-001 同类越界**零可见度**（与 `stage5_validators` 的 CV1 `expected_size` 自推 bug **同族**）。

**L3 / S6（`tensor[k]` 元素级取址层）——DSV4 无实例，CONFIRMED**：
- 侦察 + 复验者逐条复核（`1x_34`）：**DSV4 默认路径上，所有"张量→地址"路径都先 `.data_ptr()`**（已在 hook 覆盖内）。
- 唯一纯 D 源类地址算术（`int(X[k])*stride`）在 **SFA 路径**（`mooncake_connector.py:3351/3354`）、**linear-attn**（v0.30 `causal_conv1d.py:137`）、**sparse_kv_offload**（v0.30，且为 `np.ndarray` 非 tensor）—— **均非 DSV4**（SFA 需 `index_topk` 且**无** `compress_ratios`，而 DSV4 有 `compress_ratios` ⟹ 恒排除）。
- `block_id[0]`/`local_block_id[0]` 系**全部是 Python list**（`BlockIds = tuple[list[int],...]|list[list[int]]` @`utils.py:31`；`group_concurrent_contiguous` `.tolist()`）⟹ 非 torch.Tensor。
- mamba `state[dest_block_id].data_ptr()`（`patch_mamba_utils.py:84`）虽形态是 `tensor[k]`，但**结果立即 `.data_ptr()`** ⟹ **仍被 hook 捕获**（且 mamba 非 DSV4）。
- ⟹ **S6 在 DSV4 默认部署下无实例。**

**与 L1 的对照（为何 L1 成立、L2/L3 不成立）**：
| 层 | 落点 | mock 默认部署可达性 | 能否做真触发 E2E 门 |
|---|---|---|---|
| **L1**（S4+S1-lite+S2-结构） | `_compute_slot_mapping_cpu` | ✅ **真实部署必走**（结构性入口） | ✅ 能（已落地，§5.1） |
| **L2**（S5） | `mock_acl._acl_memcpy` | ❌ 结构性不可达（camem 被 raise + gate 默认关） | ❌ 恒 NA（心跳只在 `_oob_l2_check` 内 ⟹ 落点不可达永不写） |
| **L3**（S6） | `tensor[k]` 当地址 | ❌ DSV4 无实例（都先 data_ptr） | ⚠️ **实测 PASS**（★**非恒 NA**：L3 有"安装即心跳"点 ⟹ hook 装上即判 PASS；但 **PASS 仅证"hook 装上"，不证覆盖越界**——详 §5.4） |

⟹ **S5/S6 合并为一个需求层裁定问题**（本质同一决策：**无真实触发路径的盲区如何处置**），待项目负责人裁定后决定是否动码。

**★★项目负责人裁定（2026-10-14，）——「按未来可触发预留」**：
> 项目负责人原话：**"可以先实现了吗? 后续我可以用其他模型来跑,可能就会走不同的逻辑了."**

⟹ **裁定 = 选项 1：L2/L3 仍动码**，定位为**面向未来模型变体（SFA / linear-attn / sleep-mode）的预留 hook + 纯单测**（判据有区分度），E2E 门**如实标 NA** 并在文档标注触发前提。**不因当前 DSV4 不走就砍能力**（对齐 `feedback/mock_910b_qemu_generic_test_env`：mock 是通用测试环境，靠通用逼真度支撑任何增量代码；换模型走不同逻辑时 hook 自动生效）。
- ★纪律：**绝不伪装成"能抓当前越界"**（SR19）——单测只证明"判据有区分度 + 落点正确"，文档**显式标注**"当前 DSV4 部署不触发，触发前提 = X"。
- L2 落点 `_acl_memcpy`（触发前提 = 开启 sleep mode / 换用 NPUPluggableAllocator 路径）。
- L3 落点 = 挂 `Tensor.__getitem__` 或 `int()/item()` 包装（触发前提 = SFA / linear-attn 模型变体）。

---

### 5.3 ★落地记录：层 L2（S5）+ 层 L3（S6）已实装（2026-10-14，任务 <id>/<id>）

> 依据：项目负责人裁定 「按未来可触发预留」（§5.2）+ 设计指令 （**改动思路 + 改后代码都过对抗，复验者确认**）。

**按层落点**（皆"加观测层、不动原逻辑、开关控制"，对齐 ）：

| 层 | 落点（file） | 判据 | 门 | 对抗记录 |
|---|---|---|---|---|
| **L2（S5）** | `mock_acl/__init__.py` 的 `_acl_memcpy` | **L2A 参数健全**（kind ∈ 真 8 值枚举 / count≥0 / count>0 时 dst,src 非零 / dst≠src 标可疑）+ **L2A-extra** `destMax` 独立判据 + **L2B 容量界**（`MOCK_OOB_L2_REGIONS` 提供区声明才判，否则跳过） | E2E **L8b** 三态（**恒 NA**——心跳只在 `_oob_l2_check` 内，落点不可达 ⟹ 永不写） | `1x_33`（plan A）/ **`1x_35`（code B）** |
| **L3（S6）** | `mock_torch_npu/triton_cpu_kernels.py` 的 `torch.Tensor.__getitem__`（`_install_getitem_hook`） | **异常观测器**（`try: 原getitem except IndexError: 记观测; re-raise`）——★真 torch 先抛 ⟹ "边界观测"结构性不可达 ⟹ 只做"已有异常落盘" | E2E **L8c** 三态（**实测 PASS**——L3 有"安装即心跳"点，hook 装上即判 PASS；★PASS 语义 = hook 工作正常，**不代表覆盖 DSV4 越界**） | `1x_36`（plan A）/ **`1x_37`（code B）** |

**对抗结果**（复验者**逐一亲验**，内部工程规范「对抗审查结果确认约束」）：
- **L2**（`1x_35`）：对抗 B 产 **1 BLOCKER + 4 CONFIRMED**，**全部亲验为真并已修**（BLOCKER = kind 枚举漏 5/6/7 / L2B 死开关 / 负 base / `dst==src` 误报 / `destMax` 弃用）+ 2 假阳性不采纳。
- **L3**（`1x_37`）：对抗 B 产 **9 条**（2 自撤），亲验 **B-1/B-3/B-4/B-5/B-7/B-9 CONFIRMED 已修**（★**B-4 最有价值**：心跳只在异常写 ⟹ 零越界永无心跳 ⟹ 改"武装即写心跳"对齐 L1）+ 2 假阳性不采纳。
- ★**L3 对抗 A 的 FALSE_POSITIVE**（`1x_36` §4.1）：对抗审查称"真漏点在 triton kernel 体内、Python hook 够不着"——复验者**逐行亲验 v0.30 真源码**为**编造**（`causal_conv1d.py:137` 实为 `cache_idx = int(cache_indices[i].item())` 纯 Python 层；该文件 `tl.load` 计数 = 0）⟹ 判 FALSE_POSITIVE；但 A-1（真 torch 先抛）**成立** ⟹ L3 仍落为"异常观测器"。

**纪律与诚实边界（SR19）**：
- 默认关（`MOCK_OOB_STRICT`）/ **绝不 raise** / 信息不足跳过 / 落盘 `MOCK_OOB_L{2,3}_LEDGER` + 心跳。
- ★**不伪装成"能抓当前越界"**：L2/L3 文档与门文本**显式标注**"当前 DSV4 部署不触发 / 触发前提 = X"；L3 额外声明"**不新增检测能力**（真 torch 已在报错）、**弱于 L1/L2**"。
- ★**单测全绿 ≠ 覆盖真缺陷**（`1x_37` B-9）：L2 19 用例 / L3 21 用例仅证明"记账链可用 + 判据有区分度"；E2E 门 **L2 = 恒 NA / L3 = 实测 PASS（仅证 hook 装上，非覆盖越界）**（★v0.30 侧真跑修正，见 §5.4）。

**验证**：L2 单测 19 + L3 单测 18；L1+L2+L3 双向顺序 52 passed（无跨文件顺序依赖）；全量 **678 passed + 1 skipped**（基线 660 ⟹ +18 L3；L2 于 <id> 已 +19），**零回归**。

---

### 5.1 ★落地记录：层 L1（S4 + S1-lite + S2-结构）已实装（2026-10-14，任务 <id>~<id>）

> 项目负责人指令（）：**按层分类、复用优先**（一层同时解多个盲区就优先在该层加严），且
> **改动思路 + 改动后的代码都要过对抗审查，复验者再确认**。：**代码层改、开关控制、不影响原逻辑**。

**按层重分组**（`docs/1x_adversarial_reviews/1x_31_layerL1_plan_adversarial.md`）：S4+S1-lite+S2-结构**同落一层**——
`mock_torch_npu/triton_cpu_kernels.py` 的 CPU-等价 slot-mapping kernel（v0.23 `_compute_slot_mapping_cpu` +
v0.30 `_fused_groups_cpu_impl`），**共用一条列边界判据**。

| 项 | 状态 | 说明 |
|---|---|---|
| **S4**（numpy 隐式→显式） | ✅ **实装** | 把"依赖几何的隐式越界"改成"显式判**列边界** `0 <= blk_idx < stride`"（与几何无关） |
| **S1-lite**（slot-mapping 边界） | ✅ **实装（lite 档）** | 直指 UP-001：`blk_idx >= stride` 即观测。★**S1 全量**（块号上界 `num_blocks`）需池容量通道 ⟹ **不在本层完成** |
| **S2-结构**（纯结构可判项） | ✅ **实装（结构档）** | 仅列边界结构判；**语义部分**（请求↔块归属）移交独立层 |

**关键纪律**（对齐 内部工程规范 硬约束 #6 + SR19 + `1x_31` 定稿）：
1. **默认关**（`MOCK_OOB_STRICT` 未设 ⟹ 零行为变化）；
2. **绝不 raise**（真机 v0.23 越界静默读脏 / v0.30 `mask other=0` 返 0 ⟹ mock 只把"静默"变"可观测"，
   在 kernel 里 raise 会打死引擎）；
3. **信息不足 ⟹ 跳过**（拿不到 stride ⟹ 不猜不误报，同 `cv4_addressing`）。

**判据源（B-1 亲验纠错）**：真 v0.30 kernel = `vllm_ascend/ops/triton/compute_slot_mapping.py:216-219`
（`mask=block_table_window_offsets < block_table_stride, other=0`）。★**该文件是 v0.30 新增、本仓基线
v0.23 无此文件**（行号引自 v0.30 快照）；**真部署 DSV4 走此 kernel 已核**：`model_runner_v1.py:1621`
调单数 `compute_slot_mapping` → `MultiGroupBlockTable`（`npu_input_batch.py:132`）→ `worker/block_table.py`
→ 此文件；`worker/v2/block_table.py` 的复数版是 `VLLM_USE_V2_MODEL_RUNNER` 门控的死路径（默认关）。

**★BLOCKER 的回归门**（`1x_31` §四亲验纠正）：判据**不能**用"摊平长度 `row_off+blk_idx < len(bt)`"——
实测 reqs=8/stride=2 时**只有 1/8 越界会抛**（7/8 静默）。正解 = **列边界 `blk_idx < stride`**（与几何无关）⟹
`test_l1_column_overflow_observed_not_only_cross_table` 钉死"8 个全部观测"。

**★下游判据接线（B-3 亲验）**：L1 只观测落盘，判据在 `scripts/e2e_acceptance.sh` 的 **L8 门**（三态：
有 `oob_l1` ⟹ FAIL / 有 `oob_l1_armed` 心跳 ⟹ PASS / 皆无 ⟹ NA）。★**心跳防假 PASS**——否则未武装时
账本恒空会被误读成"零越界 PASS"。

**产物**：`mock_torch_npu/triton_cpu_kernels.py`（L1 族）+ `tests/test_oob_strict_l1.py`（**15 用例**，
含 2 反证）+ `conftest.py`（前缀清理 + 计数复位）+ `e2e_acceptance.sh`（L8 门）。
**全量 641 passed + 1 skipped**（基线 626 ⟹ +15，零回归）。对抗归档：`1x_31`（plan）+ `1x_32`（code）。

---

### 5.4 ★★v0.30 侧真跑实测：L8 = PASS、L8b = NA、L8c = PASS（2026-10-15，任务 <id>）

> 背景：把 L1/L2/L3 三层从 **v0.23 基线**镜像到 **v0.30 基线**（项目负责人「要完整的」+ 「v0.23 的流程/决策/约束镜像到 v0.30」）。三层判据核 **v0.30 零改动**（同构确认），故本层四拍聚焦「**独立证明同构性**」+ 真跑复核。

**★真跑结果（容器 `mock 容器`，`--profile regress`，`EXIT=0`）**：

| 门 | 层 | 实测**形态** | 机制（★同一份心跳代码，落点可达性不同 ⟹ 门形态不同） |
|---|---|---|---|
| **L8** | L1 | **PASS** | `_oob_l1_check` 在 slot-mapping kernel **每次判据**写心跳 ⟹ 真部署必走 ⟹ 有武装心跳 |
| **L8b** | L2 | **NA** | `_oob_l2_check` 心跳**只在检查函数内**，而落点 `_acl_memcpy` **结构性不可达**（camem 被 raise + gate 默认关）⟹ 心跳**永不写** |
| **L8c** | L3 | **PASS** | `_install_getitem_hook` 有**"安装即心跳"点**（hook 装一次即写一次 `oob_l3_armed`）⟹ 每 worker bootstrap 即写 ⟹ 判 PASS |

★★**头号发现（对抗 A A-3 BLOCKER）**：旧文档（L3 plan `1x_36`/`1x_37` + 本节 §5.2/§5.3）**多处称"E2E L8c 恒 NA"**——**已被真跑证伪**。根因 = **L3 与 L2 的 E2E 形态不同**：L3 有"安装即心跳"点（对齐 B-4 修复），L2 没有。⟹ 已做**共振修正**（`1x_36`/`1x_37` 加勘误指针 + §5.2/§5.3/§5.1 对照表 + `test_oob_strict_l3.py` docstring + `e2e_acceptance.sh` L8c 文本）。

★★**PASS 语义（防误读，B-4 判决）**：**L8c 的 PASS 只证明"L3 hook 装上（异常观测器武装）"，不证明"覆盖 DSV4 越界"**——因 `oob_l3_armed` 是**装 hook 时写一次**的幂等心跳（`_OOB_L3_HEARTBEAT_DONE`），**不携带**"本负载是否发生过 `tensor[k]`"的信息；且 DSV4 默认路径**无 D 源类实例**。**"L8c PASS" ≠ "真覆盖越界"**（同 SR19 诚实纪律）。

**★v0.30 镜像改动清单（零改 mock 判据核）**：`e2e_acceptance.sh`（L8b/L8c 门文本修正）+ `test_oob_strict_l3.py`（**+3 静态断言**：gdn list 索引 / v0.30 新宿主非 DSV4 前向 / patch_worker 模块级 import gdn）+ 文档/归档共振修正。**mock 判据核（`_oob_l1_*`/`_oob_l2_*`/`_oob_l3_*`）两版共用、零改动**。

**★对抗 B 判决（`1x_44`）**：改后代码经对抗 B（6 条，**全 CONFIRMED**），复验者逐一亲验并修复：**B-1 BLOCKER**（v0.30 DSV4 是**目录** `models/deepseek_v4/`，旧 glob `**/models/deepseek_v4*.py` **命中 0** ⟹ 断言对 v0.30 **空转**；注入 `import ops.gdn` 仍 passed）、**B-2**（marker 点号字面串漏别名 import）、**B-3**（副本缺失静默 `continue` ⟹ 恒绿假测试）、**B-4**（L8c PASS 文本"本负载零越界"无证据）、**B-5**（本节残留"L3 恒 NA"）、**B-6**（`/tmp` 硬编码无版本戳）。修复后**区分度反证**全成立（注入 dotted/别名 import ⟹ FAIL；副本全缺 ⟹ fail 非恒绿；仅缺 `/tmp` ⟹ 从仓内 tgz 解出、21 passed）。

**验证**：`test_oob_strict_l3.py` **21 passed**；全量见 §5.5。

---

### 5.5 ★★v0.30 三层收官汇总（2026-10-15，任务 <id>）

> 双版本（v0.23 → v0.30）三层（L1/L2/L3）**完整四拍**（设计→对抗A→改码→对抗B→主确认）**全闭环**。

| 维度 | v0.23 侧 | v0.30 侧 | 结论 |
|---|---|---|---|
| **L1 判据核** | `_oob_l1_*` | **同一核** | **零改动**（同构；`_compute_slot_mapping_cpu` ↔ `_fused_groups_cpu_impl` 都调 `_oob_l1_check`） |
| **L2 判据核** | `_oob_l2_*` | **同一核** | **零改动**（ACL C ABI 版本无关；v0.30 `camem.py` 仅 `sleep()` +5 行 verl workaround，不触碰契约面） |
| **L3 判据核** | `_oob_l3_*` | **同一核** | **零改动**（`torch.Tensor.__getitem__` **不在 vllm/vllm-ascend 仓** ⟹ 版本耦合面最小） |
| **E2E 门 L8（L1）** | PASS | PASS | 心跳每次判据写 ⟹ 必武装 |
| **E2E 门 L8b（L2）** | **恒 NA** | **恒 NA** | 心跳只在 `_oob_l2_check` 内 + 落点不可达 ⟹ 永不写 |
| **E2E 门 L8c（L3）** | **实测 PASS** | **实测 PASS** | 有"安装即心跳"点 ⟹ hook 装上即 PASS（★**非恒 NA**，两版一致） |

★★**跨层最价值发现**：**"预留 hook" ≠ "E2E 必 NA"** —— 门形态取决于**心跳触发点是否依赖落点被调用**：L2 依赖（⟹ 落点不可达 ⟹ NA）/ L3 有**安装即心跳**（⟹ 装 hook 即除非是 PASS）。**L8b = NA 与 L8c = PASS 的对照本身就是"两层形态不同"的铁证**（同一次真跑 `--profile regress`，`EXIT=0`）。

**★归档链（完整四拍）**：L1 `1x_31`（plan A）/`1x_32`（code B）；L2 v0.23 `1x_33`/`1x_35`，v0.30 `1x_41`/`1x_44`；L3 v0.23 `1x_34`/`1x_36`/`1x_37`，v0.30 `1x_43`/`1x_44`。

**★验证（v0.30 侧，本次收尾）**：
- 本机全量 `python3 -m pytest mock_packages/tests/ -q` ⟹ **688 passed + 1 skipped**（`EXIT=0`；耗时 163s）；
- 容器 `mock 容器` 真跑 `bash scripts/e2e_acceptance.sh --profile regress` ⟹ **EXIT 0**（L8 PASS / **L8b NA** / **L8c PASS**）；
- md5：`e2e_acceptance.sh`=`c19973b92787ab068b35dc09db3a1339` / `test_oob_strict_l3.py`=`651af17d745eabeb51903daff4832dad` / `triton_cpu_kernels.py`=`1b4ed8eb6149f1ce96e6fdb95061903d`（本机与容器一致）。

**★三条新教训（并入纪律）**：① **跨版同构性主张必真 diff**（`1x_41` A-1：初稿"逐字相同"是未 diff 推断）；② **"预留 hook" ≠ "E2E 必 NA"**（`1x_43` A-3：须真跑验证门形态）；③ **静态断言必须真跑区分度反证**（`1x_44` B-1/B-3：跨版文件形态不同（单文件 vs **目录**）⟹ glob 空转恒绿）。

---

## 6. 交叉引用

- UP-001 本体：[`bugs/UP-001_slot_mapping_indexerror.md`](bugs/UP-001_slot_mapping_indexerror.md)
- 校验器层设计：[`docs/29`](29_system_requirements.md) SR18（CV1-CV6）
- offload 通路校验：[`docs/50-20`](50-20_offload_path_validation.md)
- CV7 结构校验：[`docs/50-17`](50-17_cv7_structure_kv_validation.md) §2.10-2.12
- 硬约束 #6（禁名字清单拦截）：`内部工程规范`「910B Mock 项目已定设计结论」
- memory：`project/mock_910b_indexerror_rootcause.md`、`feedback/mock_910b_no_hardcoded_name_lists.md`

## 7. ★对抗审查（本报告已派对抗审查对抗 + 复验者逐条核实）

> **状态**：✅ **已完成**。归档 = [`1x_29_oob_detection_boundary_adversarial.md`](1x_adversarial_reviews/1x_29_oob_detection_boundary_adversarial.md)。
> **结果**：对抗审查提出 **6 条**（A1~A6）；复验者**逐条亲验** ⟹ **6 条全部 CONFIRMED（A4/A6 部分成立）**、**0 条 FALSE_POSITIVE**。
> **净影响**：① §1 **重写**（"numpy 必崩"被实测证伪 ⟹ 改为"扁平索引：列越界静默/跨整表才抛"）；
> ② §3 **按通道类型重排为 B1~B5**（补 slice 静默 + 显存分配器 memcpy + dtype/stride + 并发）；
> ③ §4 **收紧**（"基本不能"限定已验证范围 + 未验证项如实标注）；
> ④ §5 **修正判据标注**（S1/S4 不得冒认②，新增 S5）。
> ★**核心结论（§2 覆盖边界：搬运期有、搬运前无）攻不动**——报告最有价值的部分未被推翻。
> ★**纪律**：对抗审查输出**不得直接采纳**；复验者亲自跑 numpy 复现 + 读源码 + 读 UP-001 §8.9 一手证据后定级。
>
> ★★**追加核实（2026-10-14，归档 [`1x_30`](1x_adversarial_reviews/1x_30_v030_slotmapping_path_trace_verification.md)）**：为坐实 §3.4/§3.12 的"v0.30 实走融合 kernel"，派后台代理独立追踪 slot-mapping 执行路径；复验者**逐条亲验**（覆盖率 json 一手 + 源码控制流 + 请求数交叉）⟹ **Q1~Q4 全部 CONFIRMED**，并**补全代理的 UNANSWERED**（normal vs adaptive 由 `:351` 条件行 + `:352/:369` 分支态定论 = **普通 fused kernel**）。
> ★**抓到代理 1 处行号错**（把 `block_table.py:493` 收尾括号误标 `return` ⟹ 推出相反语义"never returns"；真相 = `:494 return` EXECUTED）⟹ **结论对、措辞错**，按纪律修正后采纳。

## 8. 维护约定

1. **盲区清单（§3）变化**（补齐 / 新发现）⟹ 更新本节 + 标注"日期 + 项目负责人 id + 证据"。
2. **补齐清单（§5）落地后** ⟹ 标记 ✅ + 关联实现文档。
3. **引用行号前必须核对存在**（行号随上游/工作区漂移）。
