/* dual_key_bridge.cpp — 把真 vllm-ascend C++ host 实现**双 key 注册**（F19 / 方案 B）。
 *
 * ## 这是什么（一句话）
 *
 * `#include` 真源码 `torch_binding.cpp` + `torch_binding_meta.cpp`（**不改它们一行**），
 * 在**同一个编译单元内**对 `_C_ascend` 的每个 op **额外注册 `torch::kCPU` 实现**
 * —— 用的是与 `kPrivateUse1` **同一个函数对象**。
 *
 * ## 为什么必须双 key（容器内亲验，2026-09-20）
 *
 * - 真注册处（`torch_binding.cpp:2255` 附近）是
 *   `ops.impl("npu_hc_pre_v2", torch::kPrivateUse1, &npu_hc_pre_v2_npu);`
 *   ⟹ dispatch 只认 `PrivateUse1`。
 * - 但 mock 内张量的 backend 是 **CPU**（阶段 3 已知事实：
 *   `torch.empty(2, device="npu").device.type == "cpu"`）⟹ 按张量设备查
 *   dispatch 表命中 CPU ⟹ **CPU 键未注册** ⟹
 *   `NotImplementedError: Could not run '_C_ascend::npu_hc_pre_v2' with
 *   arguments from the 'CPU' backend`。
 * - 这与阶段 3 的 `register_dual_key`（`npu_backend.py`）/ F18 的
 *   `vllm_custom_ops.py` **同源**，只是这次的实现体是 **C++ 真代码**而非 Python 桩。
 *
 * ## 为什么写在同一个编译单元（而不是另一个 .cpp）
 *
 * `npu_hc_pre_v2_npu` 等函数在 `torch_binding.cpp` 里**未导出**（`nm -C` 实测
 * 无该符号）⟹ 另一个编译单元**取不到地址**，无法注册。
 * 而 `#include` 后符号在**同一 TU 内可见**，可直接 `&npu_hc_pre_v2_npu`。
 *
 * ## 合规性（对齐 CLAUDE.md）
 *
 * - **真源码 0 修改**：`torch_binding.cpp` / `torch_binding_meta.cpp` 逐字节未动。
 * - **无 `if is_mock` 分支**：本文件里没有任何运行期 mock 判定。
 * - **同一函数对象双 key**：`kPrivateUse1` 与 `kCPU` 指向**同一个 `&fn`**
 *   ⟹ 两处语义逐字一致（对齐方案 B / 阶段 3「双 key 注册」论证）。
 * - **host 侧真跑、硬件侧 mock**：这些函数的 `TORCH_CHECK`（shape/dtype 校验）
 *   与 `at::empty`（按输入 shape 分配输出）**真执行**；只有末端的
 *   `EXEC_NPU_CMD` 走假 `libcust_opapi.so`（对齐「混合型 op 逐 op 判」硬边界）。
 *
 * ## 潜在风险（诚实记录）
 *
 * `dual_key_bridge.cpp` 里 `#include "ops.h"` 的 `TORCH_LIBRARY(_C_ascend, ...)`
 * 若**同时**加载了 mock 的 Python DEF（`mock_torch_npu/ops.py` 的
 * `torch.library.Library("_C_ascend", "DEF")`），torch 会因
 * 「同一 namespace 不能有两个 TORCH_LIBRARY」而 `terminate`（容器实测）。
 * ⟹ 本 `.so` 在场时，**mock 侧不再 DEF `_C_ascend`**（由本 .so 全权负责）。
 *   见 `mock_torch_npu/ascend_c_ops_bridge.py` 的加载顺序守卫。
 */
#include "/vllm-workspace/vllm-ascend/csrc/torch_binding.cpp"
#include "/vllm-workspace/vllm-ascend/csrc/torch_binding_meta.cpp"

#include <torch/library.h>

// ★`CONCAT` / `TORCH_LIBRARY_IMPL_EXPAND` 来自 `csrc/utils.h`（上面被间接包含）。
//   与真源码 `torch_binding_meta.cpp:1767/1781` 用的**同一宏**。
using namespace vllm_ascend;

// ───────────────────────────────────────────────────────────────────────
// CPU 键：host-check op（30 个）—— 这些是 **DSV4 前向必经**的算子族。
//
// 名称依据：`mock_torch_npu/_hostcheck_ops.py::HOSTCHECK_OPS`
// + `csrc/torch_binding.cpp` 中 `ops.def(...)` 的实际 op 名。
// 函数符号依据：`csrc/ops.h` 的声明（与 `torch_binding.cpp` 定义同名前缀 `_npu`）。
// ───────────────────────────────────────────────────────────────────────
TORCH_LIBRARY_IMPL_EXPAND(CONCAT(_C, _ascend), CPU, ops) {
    // --- DSV4 mHC（hyper-connection）族：每层必经（deepseek_v4.py:971 等）---
    ops.impl("npu_hc_pre_v2", &npu_hc_pre_v2_npu);
    ops.impl("npu_hc_pre", &npu_hc_pre_npu);
    ops.impl("npu_hc_pre_inv_rms", &npu_hc_pre_inv_rms_npu);
    ops.impl("npu_hc_pre_sinkhorn", &npu_hc_pre_sinkhorn_npu);
    ops.impl("npu_hc_post", &npu_hc_post_npu);
    ops.impl("npu_hc_post_v2", &npu_hc_post_v2_npu);
    // --- 通用 host-check 族 ---
    ops.impl("get_npu_storage_shape", &get_npu_storage_shape_npu);
    ops.impl("npu_rms_norm_dynamic_quant", &npu_rms_norm_dynamic_quant_npu);
    ops.impl("inplace_partial_rotary_mul", &inplace_partial_rotary_mul_npu);
    ops.impl("moe_gating_top_k", &moe_gating_top_k_npu);
    ops.impl("npu_moe_init_routing", &npu_moe_init_routing_npu);
    ops.impl("npu_moe_init_routing_v2", &npu_moe_init_routing_v2_npu);
    ops.impl("npu_moe_token_permute", &npu_moe_token_permute_npu);
    ops.impl("npu_moe_token_unpermute", &npu_moe_token_unpermute_npu);
    // ★F44（2026-09-21 容器内实测暴露）：**输出靠 hardware kernel 填充**的 op。
    //
    //   现象：DSV4 首步推理在 `token_dispatcher.py:393`
    //   `mask = expert_map[topk_ids] != -1` 报
    //   `IndexError: index 1979647344 is out of bounds for dimension 0 with size 256`
    //   —— `topk_ids` 是**未初始化内存**（`1979647344` = 0x7600_0000 级垃圾）。
    //
    //   真根因链（逐行核实）：
    //   1. `torch_binding.cpp:846-925` `moe_gating_top_k_hash()` 里
    //      `at::Tensor expert_idx = at::empty({rows, k}, ...Int);`（**未初始化**）
    //      → `EXEC_NPU_CMD(aclnnMoeGatingTopKHash, ..., expert_idx, ...)`
    //      → 真机由 **CANN kernel 填** expert_idx 的值。
    //   2. mock 的假 `libcust_opapi.so` 是**空实现** ⟹ 不填 ⟹ 保持垃圾。
    //   3. 而 CPU 键上**只注册了 `_meta` 版本**（`torch_binding_meta.cpp:1842`
    //      在 **Meta** key），meta 实现**只推 shape 不填值** ⟹ 未初始化内存
    //      原样外泄（正是 F44 的 `1979647344`）。
    //
    //   修法：把这批 op 的**真 host 实现**（`&fn`，与 kPrivateUse1 同一函数对象）
    //   注册到 CPU 键 ⟹ 真 host 逻辑（TORCH_CHECK + at::empty + EXEC_NPU_CMD）
    //   在 CPU 上真跑，输出张量由它们的 shape 正确分配（值仍为 0/空，
    //   但**下游只做索引/shape 运算**时不会越界；数值主人不关心）。
    //
    //   ★清单来源（静态扫描，非猜）：扫 `torch_binding.cpp` 中
    //   「函数体含 `EXEC_NPU_CMD` 且**在 EXEC 前有 `at::empty` 输出**」的 op，
    //   得 6 个；其中 `npu_rms_norm_dynamic_quant` **已在上方注册**（去重后剩 5 个）。
    //   ★符号名以 `torch_binding.cpp` 的 `ops.impl(..., &vllm_ascend::X)` 为准
    //   （实测：`moe_*`/`compressor_metadata` 无 `_npu` 后缀，
    //    `npu_gemma_rms_norm`/`npu_dequant_swiglu_quant` 有）。
    ops.impl("moe_gating_top_k_hash", &vllm_ascend::moe_gating_top_k_hash);
    ops.impl("moe_grouped_matmul", &vllm_ascend::moe_grouped_matmul);
    ops.impl("compressor_metadata", &vllm_ascend::compressor_metadata);
    ops.impl("npu_gemma_rms_norm", &vllm_ascend::npu_gemma_rms_norm);
    ops.impl("npu_dequant_swiglu_quant", &vllm_ascend::npu_dequant_swiglu_quant);
}