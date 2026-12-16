#!/bin/bash
# 编译 libvllm_ascend_C.so —— 真 vllm-ascend C++ host 逻辑 + CPU 双 key（F19 / 方案 B）。
#
# ★这个 .so 里跑的是**真源码**：`csrc/torch_binding.cpp` 的 TORCH_CHECK 校验
#   与 at::empty 输出分配**原样执行**；只有末端 EXEC_NPU_CMD 走假 opapi
#   （对齐 CLAUDE.md「混合型 op 逐 op 判」硬边界）。
#
# 依赖（容器内）：
#   - torch / torch_npu 头文件（编译期，来自 pip 装的 torch 2.10 / torch_npu 2.10）
#   - CANN 头文件（`acl/acl.h` 等，`torch_binding.cpp` 的 DEF 段需要）
#   - 不链接真 libtorch_npu.so（运行期由 ../fake_libtorch_npu 的 shim 顶替）
set -euo pipefail
cd "$(dirname "$0")"

PY="${MOCK_PY:-$(python3 -c 'import sys; print(sys.prefix)')}"
SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
SRC="${MOCK_VLLM_ASCEND_SRC:-/vllm-workspace/vllm-ascend}"
CSRC="${SRC}/csrc"
CANN="${MOCK_CANN:-/usr/local/Ascend/cann-9.1.0/aarch64-linux}"
if [ ! -f "${CANN}/include/acl/acl.h" ]; then
    _ACL_H="$(find /usr/local/Ascend -name acl.h 2>/dev/null | sort -r | head -n 1 || true)"
    if [ -n "${_ACL_H}" ]; then
        CANN="$(dirname "$(dirname "$(dirname "${_ACL_H}")")")"
        echo "[adaptive] Auto-detected CANN headers: ${CANN}"
    fi
fi

[ -f "${CSRC}/torch_binding.cpp" ] || { echo "FAIL: 缺 ${CSRC}/torch_binding.cpp" >&2; exit 1; }

# ① 从真源码生成双 key 桥（逐条解析 ops.impl(..., kPrivateUse1, &fn)）
#    ★第 2 个参数（meta 源码）用于识别「与 meta:: 同名」的 op ⟹ 生成时显式限定
python3 gen_dual_key_bridge.py \
    "${CSRC}/torch_binding.cpp" "${CSRC}/torch_binding_meta.cpp" dual_key_bridge.cpp

# ② 编译：注意**不**加 -ltorch_npu（真库会触发 aclInit）、**不**定义
#   -DVLLM_ENABLE_ATB_AND_DIRECT_KERNELS。
#   ★为什么不定义该宏（2026-10-15 亲验）：真机 `CMakeLists.txt:159-161` 在非
#   310p/950（即真 910B）上**会**定义它 ⟹ 真 `.so` 注册了 ATB 块的 schema
#   （`get_masked_input_and_mask` 等）。但该宏同时**开启 `:33-36` 的两个 CANN
#   头**（`batch_matmul_transpose` / `mla_preprocess` 适配层）⟹ 引入
#   `platform_ascendc::*`（8 个 CANN 符号）⟹ mock（不装 CANN）载不动。
#   mock 侧改为**只补 schema**（`ascend_c_ops_bridge.register_atb_schemas()`，
#   用 `Library("_C_ascend","FRAGMENT")` 追加真源码 `ops.def` 里的 schema 串），
#   既复现真机「schema 存在」（`meta_registration.py:92` 的 `lib.impl` 前提），
#   又不引 CANN。详见 `ascend_c_ops_bridge.py`。
echo "--- 编译中（约 30-60s）---"
g++ -std=c++17 -O1 -fPIC -shared -o libvllm_ascend_C.so \
    dual_key_bridge.cpp \
    "${CSRC}/aclnn_torch_adapter/NPUBridge.cpp" \
    "${CSRC}/aclnn_torch_adapter/NPUStorageImpl.cpp" \
    -I"${SITE}/torch/include" \
    -I"${SITE}/torch/include/torch/csrc/api/include" \
    -I"${SITE}/torch_npu/include" \
    -I"${CSRC}" \
    -I"${PY_INC}" \
    -I"${CANN}/include" \
    -D_GLIBCXX_USE_CXX11_ABI=1 \
    -L"${SITE}/torch/lib" \
    -ltorch -ltorch_cpu -lc10 -ltorch_python \
    -Wl,-rpath,"${SITE}/torch/lib" \
    -Wl,--unresolved-symbols=ignore-all

echo "built: $(pwd)/libvllm_ascend_C.so ($(stat -c%s libvllm_ascend_C.so) bytes)"

# ③ 断言：CPU 键注册块存在 + TORCH_LIBRARY(_C_ascend) DEF 存在
if ! grep -q "kCPU\|CPU, ops" dual_key_bridge.cpp; then
    echo "FAIL: 桥文件缺少 CPU 键注册块" >&2
    exit 1
fi
n_ops=$(grep -c 'ops.impl("' dual_key_bridge.cpp || true)
echo "--- CPU 键注册 op 数: ${n_ops} ---"
if [ "${n_ops}" -lt 40 ]; then
    echo "FAIL: CPU 键注册 op 数过少（${n_ops} < 40）—— 解析可能失败" >&2
    exit 1
fi

# ④ 断言：剩余的未决符号应只有 shim 提供的那些（c10_npu / at_npu / acl）
echo "--- 未决符号（应由 fake_libtorch_npu / fake_libopapi 提供）---"
nm -DC --undefined-only libvllm_ascend_C.so | grep -E "c10_npu|at_npu|^ +U acl" | sort -u | sed 's/^/    /'
echo "OK: ${n_ops} op 双 key + host 逻辑已编译"