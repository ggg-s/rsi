/* fake_opapi_semantics.c — 假 libopapi 的「**带语义**」实现（F44 甲方案）。
 *
 * ## 与 fake_opapi.c 的分工
 *
 * - `fake_opapi.c`（**生成器产出**）：2500+ 个 `MOCK_STUB` —— 符号**存在**且返
 *   `ACL_SUCCESS`，但**不触碰任何参数** ⟹ 输出张量保持 `at::empty` 的未初始化值。
 * - `fake_opapi_semantics.c`（**本文件，手写**）：为**少数 op** 提供**真语义** ——
 *   把输出张量填成**下游契约允许的值**；外加 acl 的**张量外壳**接口
 *   （`aclCreateTensor` / `aclDestroyTensor`），使 `ConvertType`
 *   （`op_api_common.h:373`）能把 `at::Tensor` 变成**携带 dataPtr 的 aclTensor**。
 *
 * ## 为什么必须有 aclCreateTensor（关键，容器内亲验 2026-09-21）
 *
 * `ConvertType(const at::Tensor&)`（`op_api_common.h:373-377`）：
 *
 *     static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
 *     if (aclCreateTensor == nullptr) { return nullptr; }     // ← 缺口
 *
 * 而 `GET_OP_API_FUNC` 走 `GetOpApiFuncAddr`（只搜 `libcust_opapi.so` /
 * `libopapi.so`，见 `:276-314`）。实测（`nm -D`）：
 * - 真 `libnnopbase.so` **有** `aclCreateTensor`
 * - 但**没有任何** `libopapi.so` / `libcust_opapi.so` 导出它
 * ⟹ 未补时 `ConvertType` **恒返 nullptr** ⟹ 假 op 收到全 nullptr
 * ⟹ **物理上无法填输出**。
 *
 * ## ★两个函数的调用形态**完全不同**（`op_api_common.h:713-734`）
 *
 *     // ① GetWorkspaceSize：`call(getWorkspaceSizeFunc, converted_params)`
 *     //    ⟹ 收**完整参数列表**（含全部 aclTensor 输出）
 *     // ② 执行函数：`opApiFunc(workspace_addr, workspace_size, executor, stream)`
 *     //    ⟹ **固定 4 参**！输出信息是 ① 阶段打包进 `aclOpExecutor` 的
 *
 * ⟹ 本文件的语义实现**必须分成两半**：
 *   - `...GetWorkspaceSize`（完整参数）：把**输出 aclTensor 指针**存进
 *     与 executor 关联的槽位
 *   - `aclnnXxx`（4 参）：从槽位取输出指针并**真填值**
 *   这样**时序语义与真机一致**（填值发生在执行阶段）。
 *
 * ## ★合规性（对齐 CLAUDE.md）
 *
 * - **真源码 0 修改**：`op_api_common.h` / `torch_binding.cpp` 逐字节未动。
 * - **无 `if is_mock` 分支**：本文件只在 mock 环境被编进假库；真机不加载。
 * - **mock 的正是"硬件 kernel"**：`aclnn*` 是被 `EXEC_NPU_CMD` 下沉到
 *   910 AI Core 的**真实硬件算子**（CLAUDE.md「与硬件相关的落 910 AI Core ⟹ 可 mock」）
 *   ⟹ 为它提供**语义等价**（把输出填成合法值）属**允许的 mock 层**。
 * - **host 侧 shape 推导/分配不在本文件** —— 它们在 `torch_binding.cpp` 里真跑。
 *
 * ## 填什么值（契约依据，非"随便填"）
 *
 * 逐个 op 的填法由其**下游消费方式**决定（见各实现注释）：
 * - `aclnnMoeGatingTopKHash` 的 `expert_idx`：下游 `token_dispatcher.py:393`
 *   `mask = expert_map[topk_ids] != -1` 拿它**当索引** ⟹ 值域必须 ∈ [0, E)。
 *   填 **0**（合法索引；且 `0 != -1` ⟹ mask=True，语义成立）。
 *
 * ★**不可静默降级**：未列在语义表里的符号仍走 `MOCK_STUB`（返 0 不填值）。
 *   若后续又有 op 因"输出未填"崩溃，应**继续在本文件加实现**（而不是放宽判据）。
 *
 * ## ★★输出指针必须存进 aclOpExecutor（2026-10-10 v0.30 实测修正）
 *
 * **旧实现（错误）**：把输出 aclTensor 指针存进**进程全局单槽**
 *   （`static aclTensor *g_moe_gating_y`）—— 依据是"①② 同线程紧邻、不并发"。
 * **实测证伪（v0.30 容器内 segfault 复现）**：
 *   `EXEC_NPU_CMD` 的 exec 走 `OpCommand`（torch_npu）的自定义 handler 路径，
 *   **`cmd.Run()` 的 lambda 执行时机可晚于下一个 op 的 `GetWorkspaceSize`**
 *   （v0.30 开了 `multistream_overlap_shared_expert` / `max-num-batched-tokens=4096`
 *   ⟹ 存在重叠/延迟执行）⟹ 全局槽被下一 op **覆盖** ⟹ exec 读到的是
 *   **别的 op 的 aclTensor** ⟹ `fill_tensor` 解引用乱指针 ⟹ **segfault**
 *   （实测 `[DBG fill_tensor] t=... ndim=32 ...`，ndim 应是 2）。
 *
 * **正确做法**：把输出指针存进 **`aclOpExecutor`**（就是真机 CANN 的做法 ——
 *   见上方「① 阶段打包进 `aclOpExecutor`」）。`executor` 由 ① 分配、② 原样回传
 *   （`opApiFunc(workspace, size, executor, stream)`），**天然与本次调用一一对应**
 *   ⟹ 无跨调用覆盖问题。
 *
 * ★**为什么现在才暴露**：v0.23 无此重叠路径（串行）⟹ 旧全局槽侥幸可用；
 *   v0.30 的延迟/多流执行把它从"侥幸可用"变成"必然踩内存"。
 *   ⟹ **根因是 mock 侧保真度不足，非上游缺陷**（真机走真 executor，无此问题）。
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

/* ───────────────────────────────────────────────────────────────────────
 * acl 张量外壳（自建：acl 的 aclTensor 是**不透明类型**，
 * `acl_meta.h:25` 只有 `typedef struct aclTensor aclTensor;` ⟹ 字段由
 * 提供 aclCreateTensor 的库自己定义。本假库既是提供者、又是唯一读取者。
 * ─────────────────────────────────────────────────────────────────────── */
typedef struct aclTensor {
    const int64_t *viewDims;      /* 视图形状 */
    uint64_t ndim;
    int32_t dataType;             /* aclDataType */
    const int64_t *stride;
    int64_t offset;
    int32_t format;               /* aclFormat */
    const int64_t *storageDims;
    uint64_t storageDimsNum;
    void *tensorData;             /* ★at::Tensor 的真实数据指针（ConvertType 传入） */
    void *origTensor;             /* 原 at::Tensor 壳（未用，留作扩展） */
} aclTensor;

/* aclDataType 取值（对齐 CANN；只需用到这几个） */
#define MOCK_ACL_FLOAT     0
#define MOCK_ACL_FLOAT16   1
#define MOCK_ACL_INT32     3
#define MOCK_ACL_INT64     9
#define MOCK_ACL_BF16      27

/* ★`aclCreateTensor` 真签名（`include/aclnn/acl_meta.h:37-40`，逐字对齐）：
 *
 *     aclTensor *aclCreateTensor(const int64_t *viewDims, uint64_t viewDimsNum,
 *                                aclDataType dataType, const int64_t *stride,
 *                                int64_t offset, aclFormat format,
 *                                const int64_t *storageDims, uint64_t storageDimsNum,
 *                                void *tensorData);
 *
 * ★第 9 个参数 `tensorData` 就是 `at::Tensor::storage().data()`（见
 *  `ConvertType:429-433` 的 `const_cast<void*>(at_tensor.storage().data())`）。
 *  本实现把它**存下来**，供语义实现写输出。
 */
aclTensor *aclCreateTensor(const int64_t *viewDims, uint64_t viewDimsNum,
                           int32_t dataType, const int64_t *stride,
                           int64_t offset, int32_t format,
                           const int64_t *storageDims, uint64_t storageDimsNum,
                           void *tensorData) {
    aclTensor *t = (aclTensor *)calloc(1, sizeof(aclTensor));
    if (t == NULL) {
        return NULL;
    }
    t->viewDims = viewDims;
    t->ndim = viewDimsNum;
    t->dataType = dataType;
    t->stride = stride;
    t->offset = offset;
    t->format = format;
    t->storageDims = storageDims;
    t->storageDimsNum = storageDimsNum;
    t->tensorData = tensorData;
    t->origTensor = NULL;
    return t;
}

/* `aclDestroyTensor`（真签名返回 aclnnStatus=int，见 `acl_meta.h:49`）。
 * ★只释放**外壳**，不碰 tensorData（它归 at::Tensor 所有，torch 自己管）。 */
int aclDestroyTensor(const aclTensor *tensor) {
    if (tensor != NULL) {
        free((void *)tensor);
    }
    return 0;
}

/* ───────────────────────────────────────────────────────────────────────
 * 通用填充工具
 * ─────────────────────────────────────────────────────────────────────── */

/* 按元素个数 + dtype 把整块输出填成 `fill`。
 *
 * ★为什么只支持"整块填同一标量"：下游对**桥接未填输出**的消费方式只有
 *   两类 —— ① 当索引（需 ∈ [0, N)）② 当 shape/掩码。二者**全 0 都合法**。
 *   若将来出现需要"每行不同值"的场景，应在对应 op 里单独实现（而非泛化本函数）。 */
static void fill_tensor(const aclTensor *t, int64_t fill) {
    if (t == NULL || t->tensorData == NULL || t->ndim == 0) {
        return;
    }
    /* ★防御：`ndim` 只可能是很小的正整数（at::Tensor 维度 ≤ 8）。
     *   若读到 > 8 的荒谬值，说明 `t` 不是本库造的 aclTensor（指针已失效/被覆盖）
     *   ⟹ **直接放弃填充**（等价 MOCK_STUB：不写输出），绝不按错误 ndim 解引用乱指针。
     *   宁可"输出未填"（下游契约允许的降级），也不让引擎 segfault。 */
    if (t->ndim > 8) {
        return;
    }
    uint64_t n = 1;
    for (uint64_t i = 0; i < t->ndim; ++i) {
        int64_t d = t->viewDims[i];
        if (d <= 0) {
            return;   /* 形状非法 ⟹ 不填（宁可保持原样，不越界写） */
        }
        n *= (uint64_t)d;
    }
    switch (t->dataType) {
        case MOCK_ACL_INT32:
        case MOCK_ACL_INT64: {
            /* 索引类（expert_idx 即 int32，见 torch_binding.cpp:922
             * `x.options().dtype(at::kInt)`）★整块填 0。 */
            for (uint64_t i = 0; i < n; ++i) {
                ((int32_t *)t->tensorData)[i] = (int32_t)fill;
            }
            break;
        }
        case MOCK_ACL_FLOAT16:
        case MOCK_ACL_BF16: {
            uint16_t v = 0;   /* fp16/bf16 的 0.0 均为全 0 位模式 */
            for (uint64_t i = 0; i < n; ++i) {
                ((uint16_t *)t->tensorData)[i] = v;
            }
            break;
        }
        case MOCK_ACL_FLOAT:
        default: {
            for (uint64_t i = 0; i < n; ++i) {
                ((float *)t->tensorData)[i] = (float)fill;
            }
            break;
        }
    }
}

/* ───────────────────────────────────────────────────────────────────────
 * 语义实现区：op 名 → 「把输出填成合法值」
 *
 * ★每个实现必须带：真源码 file:line + 下游契约依据 + 填值理由。
 * ─────────────────────────────────────────────────────────────────────── */

/* ── aclnnMoeGatingTopKHash ──────────────────────────────────────────────
 *
 * **真 host 实现**：`torch_binding.cpp:846-944`（`moe_gating_top_k_hash`）。
 * **真硬件算子**：`aclnnMoeGatingTopKHash`（由 `EXEC_NPU_CMD` 下沉到 AI Core）。
 * **下游消费**：`token_dispatcher.py:393`
 *   `mask = expert_map[topk_ids] != -1`（`topk_ids` 即本 op 的 `expert_idx`）
 *   → `npu_moe_init_routing(..., topk_ids, ...)` 当专家索引。
 *
 * **真 host 侧输出**（`:921-923`，`at::empty` 未初始化）：
 *     y           = [rows, k]         x.dtype（bf16）
 *     expert_idx  = [rows, k]         int32   ← ★必须 ∈ [0, expert_num)
 *     out         = [rows, expert_num] float
 *
 * **填值依据**：`expert_idx` 当索引 ⟹ 填 **0** 合法（`0 != -1` 与 `-1 != -1`
 * 都不越界，属契约内）。`y`/`out` 只被当数值（主人裁定不关心数值）
 * ⟹ 一并填 0，消除"未初始化"。
 *
 * ★★参数顺序**逐一对齐** `torch_binding.cpp:892-910`（**v0.30**）的
 *   `EXEC_NPU_CMD` 实参表（**19 个**）：
 *     x, bias, input_ids, tid2eid, bias_vl, k, k_group, group_count,
 *     group_select_mode, renorm, norm_type, out_flag, routed_scaling_factor,
 *     eps, image_sentinel_lo, image_sentinel_count, y, expert_idx, out
 *   ★与 **v0.23**（16 个：`x,bias,input_ids,tid2eid,k,k_group,group_count,
 *     routed_scaling_factor,eps,group_select_mode,renorm,norm_type,out_flag,
 *     y,expert_idx,out`）**不同** —— v0.30 插入了 `bias_vl`(第 5 位)、
 *     把 `group_select_mode/renorm/norm_type` 提前、新增
 *     `image_sentinel_lo/count`(第 15/16 位)。
 *   ★★★ **形参错位的后果（实测 segfault 根因）**：`ConvertTypes` 按实参**个数与
 *     顺序**打包调用，签名不匹配 ⟹ 三个尾部 aclTensor\*（`y/expert_idx/out`）
 *     收到**错位的实参**（一句 `image_sentinel_count` 是 int64，被当指针解引用）
 *     ⟹ `fill_tensor` 拿到垃圾 `ndim=32,dtype=42` 的伪 aclTensor ⟹ **SIGSEGV**
 *     （崩栈 `fill_tensor`←`aclnnMoeGatingTopKHash`←`op_command_run`）。
 *     ⟹ **.so 必须与所测版本匹配**（整包换源码后必须重编本库）。
 * ★`bias`/`input_ids`/`tid2eid`/`bias_vl` 是 `c10::optional<at::Tensor>`
 *   ⟹ `ConvertType:523-528` 未定义时返 nullptr，故形参用 `aclTensor *`
 *   （可为 NULL），本实现不依赖它们。
 * ★`out_flag` 是 C++ `bool` ⟹ `ConvertType:558` 通用模板**直通**为 `bool`。
 */
/* mock 的 aclOpExecutor：只为把**本次调用**的输出 aclTensor 指针带过
 * GetWorkspaceSize → exec 这一步（对齐真机 CANN 的 executor 语义）。
 * ★绝不用进程全局槽（见文件头「★★输出指针必须存进 aclOpExecutor」）。 */
typedef struct MockMoeGatingExec {
    aclTensor *y;
    aclTensor *expert_idx;
    aclTensor *out;
    int filled;     /* 幂等标记：防同一 executor 被 exec 多次时重复填/重复 free */
} MockMoeGatingExec;

int aclnnMoeGatingTopKHashGetWorkspaceSize(
    aclTensor *x, aclTensor *bias, aclTensor *input_ids, aclTensor *tid2eid,
    aclTensor *bias_vl,
    int64_t k, int64_t k_group, int64_t group_count,
    int64_t group_select_mode, int64_t renorm, int64_t norm_type, int out_flag,
    double routed_scaling_factor, double eps,
    int64_t image_sentinel_lo, int64_t image_sentinel_count,
    aclTensor *y, aclTensor *expert_idx, aclTensor *out,
    uint64_t *workspaceSize, void **executor) {
    (void)x; (void)bias; (void)input_ids; (void)tid2eid; (void)bias_vl;
    (void)k; (void)k_group; (void)group_count;
    (void)group_select_mode; (void)renorm; (void)norm_type; (void)out_flag;
    (void)routed_scaling_factor; (void)eps;
    (void)image_sentinel_lo; (void)image_sentinel_count;
    /* ★把输出张量指针打包进**本次调用的 executor**（真机 CANN 同语义）。
     *   与调用一一对应 ⟹ 不受"exec 被延迟到下个 op 之后"影响。 */
    MockMoeGatingExec *ex = (MockMoeGatingExec *)calloc(1, sizeof(MockMoeGatingExec));
    if (ex != NULL) {
        ex->y = y;
        ex->expert_idx = expert_idx;
        ex->out = out;
    }
    if (workspaceSize != NULL) {
        *workspaceSize = 0;   /* 无 workspace ⟹ EXEC 宏跳过 workspace 分配 */
    }
    if (executor != NULL) {
        *executor = ex;
    }
    return 0;                 /* ACL_SUCCESS */
}

/* ★执行函数是 **固定 4 参**（`op_api_common.h:730-734` 的 `OpApiFunc` typedef）：
 *
 *     int aclnnXxx(void *workspace, uint64_t workspaceSize,
 *                  aclOpExecutor *executor, aclrtStream stream);
 *
 * ★**不可**写成完整参数列表 —— 那会被 reinterpret_cast 成 4 参调用，
 *   造成**栈上读错位置**（aarch64 下前 4 个形参走 x0..x3，与实参错位）。
 */
int aclnnMoeGatingTopKHash(void *workspace, uint64_t workspaceSize,
                           void *executor, void *stream) {
    (void)workspace; (void)workspaceSize; (void)stream;
    /* ★从**本次调用的** executor 取输出指针（真机由 CANN kernel 填值）。
     *   `expert_idx` 的下游是索引 ⟹ 必须 ∈ [0, expert_num)；填 0 合法。 */
    MockMoeGatingExec *ex = (MockMoeGatingExec *)executor;
    if (ex != NULL && !ex->filled) {
        fill_tensor(ex->y, 0);
        fill_tensor(ex->expert_idx, 0);
        fill_tensor(ex->out, 0);
        ex->filled = 1;
        /* ★保留 ex 不 free：exec 可能被框架重放（graph replay），free 会 double-free。
         *   每次 GetWorkspaceSize 分配一个 ~32B 结构，运行期可接受（mock 层）；
         *   相比 double-free 崩引擎，泄漏是更安全的降级。 */
    }
    return 0;
}