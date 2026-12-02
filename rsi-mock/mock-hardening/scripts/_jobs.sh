#!/bin/bash
# 公共并行度探测：容器内 nproc 在 910B/910C 上不稳定（可能退化为 1），
# 统一通过 /proc/cpuinfo 获取可用 CPU 核数，支持通过环境变量覆盖。
detect_build_jobs() {
    local override="${1:-}"
    local jobs="${override}"
    if [ -z "${jobs}" ]; then
        jobs="$(grep -c '^processor' /proc/cpuinfo 2>/dev/null || echo 8)"
    fi
    if ! [ "${jobs}" -ge 1 ] 2>/dev/null; then
        jobs=8
    fi
    echo "${jobs}"
}
