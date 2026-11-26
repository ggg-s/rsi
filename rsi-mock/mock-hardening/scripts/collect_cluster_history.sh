#!/bin/bash
# 集群历史模型/推理参数只读采集（任务：主人 id:bfzh0a）
#
# ## 目的
#   采集 8 台 910 集群**历史上拉起过的模型 + 真实推理参数**，作为 mock E2E 新参考，
#   用于挖掘 vllm 真 bug。
#
# ## 纪律（主人约束，强制）
#   - ❌ 不 kill 任何运行中 vllm 进程；❌ 不在集群机 apt/pip install
#   - ✅ 只读：ps / cat / proc / ls / docker ps|inspect|logs
#
# ## 形态
#   本地脚本 + 上传 + 最短远端命令（避免 ssh 引号嵌套拆词，对齐 CLAUDE.md 纪律）。
#   199 = 跳板（127.0.0.1:19922）；其余 7 台经 199 用 sshpass 跳。
#
# ## 用法（本机执行）
#   bash scripts/collect_cluster_history.sh          # 采全部 8 台
#   bash scripts/collect_cluster_history.sh 199 166  # 只采指定（公网 IP 或短号）
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
OUT="${ROOT}/_cluster_history"
REMOTE_SH="${HERE}/_cluster_collect_remote.sh"
SSH_PORT="${SSH_PORT:-19922}"
JUMP_ALIAS="${JUMP_ALIAS:-199}"                 # 本机 ~/.ssh/config 的 199 别名（127.0.0.1:19922）
CLUSTER_PASS="${CLUSTER_PASS:-vIi+0Ay@Qk}"

# 8 台清单（短号|公网IP|hostname|角色），`|` 分隔避免空格拆词
# 8 台清单（短号|公网IP|hostname|角色），数组元素避免 stdin 循环坑
HOSTS_ALL=(
"199|223.92.35.199|BMS-260824-002|DSV4-PrefillA"
"210|223.92.35.210|BMS-26260825-03|DSV4-DecodeA"
"118|223.92.35.118|BMS-26260825-04|DSV4-DecodeB"
"190|223.92.35.190|BMS-260824-001|DSV4-PrefillB"
"182|223.92.35.182|BMS-260824-003|GLM-5.3-Flash-TP8"
"166|223.92.35.166|BMS-260824-004|GLM-5.3-Flash+nginx"
"105|223.92.35.105|BMS-26041614-xian|bench-Decode"
"171|223.92.35.171|BMS-26260825-01|bench-Client"
)

log() { echo "[collect] $*"; }

# 短号/ip -> 记录行查询
lookup() {
    local key="$1" line
    for line in "${HOSTS_ALL[@]}"; do
        local lsx lip; IFS='|' read -r lsx lip _ <<< "${line}"
        if [ "${key}" = "${lsx}" ] || [ "${key}" = "${lip}" ]; then echo "${line}"; return 0; fi
    done
    return 1
}

# 上传远端脚本到跳板
upload_remote_sh() {
    scp -q -P "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
        "${REMOTE_SH}" "root@127.0.0.1:/tmp/_cluster_collect_remote.sh" 2>/dev/null \
        || ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
           "root@127.0.0.1" "cat > /tmp/_cluster_collect_remote.sh" < "${REMOTE_SH}"
}

# 采集单台（到本地 OUT/<sx>/）
collect_one() {
    local sx="$1" ip="$2" hn="$3" role="$4"
    local d="${OUT}/${sx}"; mkdir -p "${d}"
    log "=== ${sx} ${ip} (${hn}, ${role}) ==="
    if [ "${sx}" = "199" ]; then
        # 199 = 跳板本机
        ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
            "root@127.0.0.1" "bash /tmp/_cluster_collect_remote.sh /tmp/_cluster_hist_199" >/dev/null 2>&1
        scp -q -P "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
            "root@127.0.0.1:/tmp/_cluster_hist_199/report.txt" "${d}/report.txt" 2>/dev/null
    else
        # 经 199 跳：① 推远端脚本 ② 远端执行 ③ 拉回 **到 199 的 /tmp** ④ 本机再从 199 拉回
        ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
            "root@127.0.0.1" \
            "sshpass -p '${CLUSTER_PASS}' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR /tmp/_cluster_collect_remote.sh root@${ip}:/tmp/_cluster_collect_remote.sh" >/dev/null 2>&1
        ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
            "root@127.0.0.1" \
            "sshpass -p '${CLUSTER_PASS}' ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR root@${ip} 'bash /tmp/_cluster_collect_remote.sh /tmp/_cluster_hist'" >/dev/null 2>&1
        ssh -p "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
            "root@127.0.0.1" \
            "sshpass -p '${CLUSTER_PASS}' scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR root@${ip}:/tmp/_cluster_hist/report.txt /tmp/_cluster_hist_${sx}.txt" >/dev/null 2>&1
        scp -q -P "${SSH_PORT}" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
            "root@127.0.0.1:/tmp/_cluster_hist_${sx}.txt" "${d}/report.txt" 2>/dev/null
    fi
    local sz; sz=$(wc -c < "${d}/report.txt" 2>/dev/null || echo 0)
    log "  → ${d}/report.txt（${sz} 字节）"
}

main() {
    mkdir -p "${OUT}"
    upload_remote_sh || { log "上传远端脚本失败"; exit 1; }
    local want=("$@")
    local line sx ip hn role
    for line in "${HOSTS_ALL[@]}"; do
        IFS='|' read -r sx ip hn role <<< "${line}"
        if [ "${#want[@]}" -gt 0 ]; then
            local hit=0
            for w in "${want[@]}"; do
                [ "${w}" = "${sx}" ] || [ "${w}" = "${ip}" ] && hit=1
            done
            [ "${hit}" = "0" ] && continue
        fi
        collect_one "${sx}" "${ip}" "${hn}" "${role}"
    done
    log "完成。证据目录 ${OUT}"
}
main "$@"
