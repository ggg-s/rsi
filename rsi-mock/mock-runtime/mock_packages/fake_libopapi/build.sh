#!/bin/bash
# 编译假 libcust_opapi.so + libopapi.so（F19 / 方案 B）。
#
# 步骤：① 用 gen_fake_opapi.py 从真库 `.dynsym` 生成符号源（覆盖面逐符号对齐）
#        ② gcc 编成两个同名库（`GetOpApiFuncAddr` 会先查 cust 再回落 default）
#
# ★真库路径来自容器（aarch64 镜像 quay.io/ascend/vllm-ascend:v0.23.0）；
#   若路径不存在则退化为「只含 required 符号」的生成（仍可编译，覆盖面变窄）。
set -euo pipefail
cd "$(dirname "$0")"

CSRC_ROOT="${MOCK_VLLM_ASCEND_SRC:-/vllm-workspace/vllm-ascend}/csrc"
CUST="${CUST_OPAPI:-${MOCK_VLLM_ASCEND_SRC:-/vllm-workspace/vllm-ascend}/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so}"
DEFAULT="${DEFAULT_OPAPI:-/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libopapi.so}"
if [ ! -f "${DEFAULT}" ]; then
    _FOUND_OPAPI="$(find /usr/local/Ascend -name libopapi.so 2>/dev/null | sort -r | head -n 1 || true)"
    if [ -n "${_FOUND_OPAPI}" ]; then
        DEFAULT="${_FOUND_OPAPI}"
        echo "[adaptive] Auto-detected default libopapi.so: ${DEFAULT}"
    fi
fi

echo "--- 真库路径 ---"
echo "  cust   : ${CUST}"
echo "  default: ${DEFAULT}"
echo "  csrc   : ${CSRC_ROOT}"

python3 gen_fake_opapi.py "${CUST}" "${DEFAULT}" fake_opapi.c "${CSRC_ROOT}"

# ★F44：语义实现（手写）必须一起编 —— 它提供 `aclCreateTensor`/`aclDestroyTensor`
#   与「输出填充类」算子的真语义。`gen_fake_opapi.py` 已跳过其中的符号（单一真源）。
SEM="fake_opapi_semantics.c"
gcc -shared -fPIC -O1 -o libcust_opapi.so fake_opapi.c "${SEM}"
gcc -shared -fPIC -O1 -o libopapi.so fake_opapi.c "${SEM}"
# ★B18（2026-10-10 v0.30 适配）：补 libopapi_transformer.so。
#   为什么必须补：`EXEC_NPU_CMD`（op_api_common.h:705）经 `GetOpApiFuncAddr`
#   （:308-311）**优先** dlopen `libopapi_transformer.so`（`GetTransformerOpApiLibName`
#   :261），其次才回落 `libopapi.so`。v0.30 的 P 侧某些 `_C_ascend` op 会走到这一步
#   —— 真 `libopapi_transformer.so`（/usr/local/Ascend/cann-9.1.0/lib64/）
#   NEEDED 真 CANN 的 `libnnopbase.so`，后者要 38+ 个 `acl*` 符号而 fake
#   libascendcl 只导出 8 个 ⟹ **fatal symbol lookup error**
#   （`aclmdlRICaptureGetInfo`）⟹ dlopen 失败 ⟹ glibc 回滚 dlclose ⟹ TLS
#   slotinfo 作废 ⟹ 随后 `KVCacheSendingThread.start()` 的 pthread_create 触发
#   `dl-tls.c:618` 断言硬崩（`Inconsistency detected by ld.so`）。
#   补本假库（内容同 libopapi.so，空依赖）后：transformer 那步 dlopen 命中我们的
#   假库、无真 CANN NEEDED；其 `dlsym` 命中与否都安全（未命中则自然回落
#   libopapi.so，两者同内容等价）。
gcc -shared -fPIC -O1 -o libopapi_transformer.so fake_opapi.c "${SEM}"
echo "built: $(pwd)/libcust_opapi.so + libopapi.so + libopapi_transformer.so（含 ${SEM}）"

# ★先把 nm 全量导出到变量再 grep —— 直接把 nm 管进 `grep -q` 时，
#   grep 命中后立即退出会让 nm 收 SIGPIPE，在 `set -o pipefail` 下整条管道
#   返回非零 ⟹ `!` 取反后**误判为失败**（本 bug 在容器里实测踩到）。
DEFINED_SYMS="$(nm -D --defined-only libopapi.so)"
n_cust=$(printf '%s\n' "${DEFINED_SYMS}" | grep -cE " T ")
echo "--- 导出符号数: ${n_cust} ---"

# 必需符号硬断言（EXEC_NPU_CMD 会 TORCH_CHECK 这几个非空）
for s in aclnnHcPre aclnnHcPreGetWorkspaceSize InitHugeMemThreadLocal UnInitHugeMemThreadLocal ReleaseHugeMem aclGetRecentErrMsg; do
    if ! printf '%s\n' "${DEFINED_SYMS}" | grep -qE " [TW] ${s}$"; then
        echo "FAIL: 缺少必需符号 ${s}" >&2
        exit 1
    fi
done

# ★F44 语义符号硬断言 —— `aclCreateTensor` 缺失会让 `ConvertType`
#   （op_api_common.h:375-377）**恒返 nullptr** ⟹ 假 op 拿不到输出指针
#   ⟹ 输出保持未初始化（正是 F44 症状）。此断言把它变成**编译期**失败。
for s in aclCreateTensor aclDestroyTensor aclnnMoeGatingTopKHash aclnnMoeGatingTopKHashGetWorkspaceSize; do
    if ! printf '%s\n' "${DEFINED_SYMS}" | grep -qE " [TW] ${s}$"; then
        echo "FAIL: 缺少 F44 语义符号 ${s}" >&2
        exit 1
    fi
done
if [ "${n_cust}" -lt 100 ]; then
    echo "FAIL: 符号数过少（${n_cust} < 100）—— 真库路径可能不对" >&2
    exit 1
fi
echo "OK: ${n_cust} 符号（含全部必需符号）"