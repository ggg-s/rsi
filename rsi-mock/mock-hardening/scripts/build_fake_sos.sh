#!/bin/bash
# build_fake_sos.sh -- 编译全部假 .so（A3 / D2 / E 组）
#
# 遍历 mock_packages/ 下带 build.sh 的假 .so 目录并逐一编译。
# 各 build.sh 自带符号计数断言，任一步失败即整体失败。
set -euo pipefail

MOCK_ROOT="${MOCK_ROOT:-/mock_910b}"
PKG_DIR="${MOCK_ROOT}/mock_packages"

log() { printf '[build_fake_sos] %s\n' "$*"; }

[ -d "${PKG_DIR}" ] || { echo "[build_fake_sos] ERROR: 缺少 ${PKG_DIR}" >&2; exit 1; }

# ★必须递归：libhccl.so 的 build.sh 位于二级目录
#   （mock_packages/mock_hcom/fake_libhccl/build.sh），只扫一级会漏编。
#   漏编时若 .so 恰好已被跨架构预编译产物占位，本机（x86_64）可跑，
#   但 aarch64 容器内 ctypes.CDLL 会 OSError: cannot open shared object file。
found=0
while IFS= read -r build_sh; do
    dir=$(dirname "${build_sh}")
    log "编译 ${dir#"${PKG_DIR}"/}"
    bash "${build_sh}"
    found=$((found + 1))
done < <(find "${PKG_DIR}" -name build.sh -type f | sort)

if [ "${found}" -eq 0 ]; then
    log "未找到任何 build.sh（mock_packages 下无假 .so）"
    exit 1
fi

log "完成，共编译 ${found} 个假 .so"
log "★容器内请确保 LD_LIBRARY_PATH 首位指向 fake_libascendcl（遮蔽真库）"