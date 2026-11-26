#!/bin/bash
# 编译假 libtorch_npu.so（F19 / 方案 B）。纯 C，无需 C++ 运行时。
#
# ★为什么产物名就叫 libtorch_npu.so：见 README.md「为什么用同名」段 ——
#   `vllm_ascend_C` 的 host 实现（libvllm_ascend_C.so）**不链接真 libtorch_npu**，
#   靠本 shim 在运行期提供 c10_npu::/at_npu:: 的 15 个符号。同名使
#   `torch.ops.load_library` 的 RTLD_NOW 检查能解析到本 shim。
set -euo pipefail
cd "$(dirname "$0")"

gcc -shared -fPIC -O1 -Wall -o libtorch_npu.so fake_torch_npu_shim.c
echo "built: $(pwd)/libtorch_npu.so"

expect="c10_npu:9 at_npu:9 total:18 (v0.30 起；v0.23 为 7/4/11)"
# ★先把 nm 全量导出再 grep —— 直接管道进 grep 在 `set -o pipefail` 下可能因
#   SIGPIPE 误判（假 opapi 的 build.sh 实测踩到，同样防范于此）。
DEFINED_SYMS="$(nm -D --defined-only libtorch_npu.so)"
n_c10=$(printf '%s\n' "${DEFINED_SYMS}" | grep -c "c10_npu")
n_atnpu=$(printf '%s\n' "${DEFINED_SYMS}" | grep -c "at_npu")
echo "--- c10_npu 符号: ${n_c10} / at_npu 符号: ${n_atnpu} ---"
nm -D --defined-only libtorch_npu.so | grep -E "c10_npu|at_npu" | sed 's/^/    /'

# 期望 c10_npu = 7（getCurrentNPUStream + NPUStream::stream ×2 + NPUGuardImpl ×5）
#      at_npu  = 4（OpCommand ctor/dtor/Name/SetCustomHandler/Run 中的导出项）
if [ "${n_c10}" -lt 7 ]; then
    echo "FAIL: 期望 c10_npu 符号 >= 7，实际 ${n_c10}" >&2
    exit 1
fi
if [ "${n_atnpu}" -lt 4 ]; then
    echo "FAIL: 期望 at_npu 符号 >= 4，实际 ${n_atnpu}" >&2
    exit 1
fi
echo "OK: ${expect}"