#!/bin/bash
# 宿主侧：开启 KSM（Kernel Samepage Merging）以合并 mock 进程的全零大块内存。
#
# ★★为什么必须在**宿主**跑，不能在容器内跑（2026-11-03 实测）：
#   容器里的 `/sys/kernel/mm/ksm/` 是 **只读挂载**：
#       $ docker exec mock-dsv4-mvp sh -c 'echo 1 > /sys/kernel/mm/ksm/run'
#       sh: cannot create /sys/kernel/mm/ksm/run: Read-only file system
#   读取正常（值与宿主一致）但**写不进去** ⟹ 容器内启动脚本无法开启 KSM。
#
# 配套：mock 进程侧由 `mock_torch_npu/ksm_hint.py` 给大块打 `MADV_MERGEABLE`
#   （默认开；`MOCK_KSM_HINT=0` 关）。两边缺一不可：
#   宿主不开 KSM ⟹ 打了标记也没人合并；进程不打标记 ⟹ KSM 不扫这些页。
#
# 用法：
#   bash ksm_up.sh            # 开启（默认参数）
#   bash ksm_up.sh status     # 只看状态
#   bash ksm_up.sh off        # 关闭（停止扫描）
#
# 参数（env 可覆盖）：
#   KSM_PAGES_TO_SCAN  每次扫描页数，默认 100000（≈6.4 GB/轮，64 KB 页）
#   KSM_SLEEP_MS       两轮间隔毫秒，默认 10
#   KSM_USE_ZERO_PAGES 是否把全零页换成共享零页，默认 1
#                      ★这是**收益主力**：mock 内存 97.5%~100% 全零
set -uo pipefail

KSM=/sys/kernel/mm/ksm
PAGES_TO_SCAN="${KSM_PAGES_TO_SCAN:-100000}"
SLEEP_MS="${KSM_SLEEP_MS:-10}"
USE_ZERO="${KSM_USE_ZERO_PAGES:-1}"

show() {
    echo "=== KSM 状态 ==="
    for f in run pages_to_scan sleep_millisecs use_zero_pages \
             pages_shared pages_sharing pages_unshared pages_volatile full_scans; do
        [ -r "${KSM}/$f" ] && printf '  %-18s %s\n' "$f" "$(cat "${KSM}/$f")"
    done
    # 换算：pages_sharing × 页大小 = 省下的物理内存
    local pg
    pg="$(getconf PAGESIZE 2>/dev/null || echo 4096)"
    local sharing
    sharing="$(cat "${KSM}/pages_sharing" 2>/dev/null || echo 0)"
    echo "  页大小=${pg}B ⟹ pages_sharing 折合 **$(( sharing * pg / 1048576 )) MB** 被合并节省"
}

if [ ! -d "${KSM}" ]; then
    echo "[ksm_up] FAIL：本内核无 ${KSM}（未编译 KSM 支持）" >&2
    exit 1
fi

case "${1:-on}" in
status)
    show
    exit 0
    ;;
off)
    if echo 0 > "${KSM}/run" 2>/dev/null; then
        echo "[ksm_up] 已关闭（run=0）。已合并的页会在访问时自然拆分。"
    else
        echo "[ksm_up] FAIL：写 ${KSM}/run 失败（需 root）" >&2
        exit 1
    fi
    show
    exit 0
    ;;
esac

# ---- 开启 ----
if [ "$(id -u)" != "0" ]; then
    echo "[ksm_up] FAIL：需 root（写 ${KSM}/*）" >&2
    exit 1
fi

# 顺序有讲究：先设参数再 run=1（run 置 1 时用当前参数启动扫描）
echo "${PAGES_TO_SCAN}" > "${KSM}/pages_to_scan" || { echo "[ksm_up] FAIL: pages_to_scan" >&2; exit 1; }
echo "${SLEEP_MS}"       > "${KSM}/sleep_millisecs" || { echo "[ksm_up] FAIL: sleep_millisecs" >&2; exit 1; }
echo "${USE_ZERO}"       > "${KSM}/use_zero_pages" || { echo "[ksm_up] FAIL: use_zero_pages" >&2; exit 1; }
echo 1                   > "${KSM}/run"            || { echo "[ksm_up] FAIL: run" >&2; exit 1; }

echo "[ksm_up] 已开启：pages_to_scan=${PAGES_TO_SCAN} sleep=${SLEEP_MS}ms use_zero_pages=${USE_ZERO}"
echo "[ksm_up] ★只影响**打了 MADV_MERGEABLE 标记**的进程（mock 默认打）；"
echo "          其它进程（含生产 vllm）的页不在扫描队列 ⟹ 不受影响。"
show
