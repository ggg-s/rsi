#!/bin/bash
# 阶段 7 探针：在 199 mock 容器内启动 vllm serve 并只抓「启动链根因」。
#
# 为什么要这个脚本：跨环境缺陷只能**逐层推进**暴露（本机无 vllm/vllm-ascend/
# torch_npu 真包 ⟹ 相关代码路径永不执行）。每次迭代 = 改 mock → 同步 → 跑 →
# 抓最深一层的 AttributeError/ImportError。本脚本把"跑 + 抓"固化，避免每次
# 手拼 ssh/docker/grep。
#
# 用法：
#   bash scripts/probe_startup.sh              # 抓根因（默认）
#   bash scripts/probe_startup.sh --full       # 抓完整输出尾部
#   bash scripts/probe_startup.sh --role d     # 打 Decoder（默认 Prefiller）
set -uo pipefail

ROLE="${ROLE:-p}"
MODE="root"
for a in "$@"; do
    case "$a" in
        --full) MODE="full" ;;
        --role) shift ;;
        d|D) ROLE="d" ;;
    esac
done
case "${1:-}" in d|D) ROLE="d" ;; esac

CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
SCRIPT="start_prefiller.sh"
[ "$ROLE" = "d" ] && SCRIPT="start_decoder.sh"

[ -n "${SSHPASS:-}" ] || { echo "请先 export SSHPASS=<199 密码>" >&2; exit 1; }
SSHOPT="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=30"
ssh199() { sshpass -e ssh $SSHOPT root@127.0.0.1 -p 19922 "$@"; }

LOG_PATH="/tmp/probe_startup.log"

echo "=== 启动 $SCRIPT（容器 $CONTAINER），超时 420s ==="
ssh199 "docker exec ${CONTAINER} bash -c '
    find /mock_910b -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
    cd /mock_910b && timeout 420 bash scripts/${SCRIPT} > ${LOG_PATH} 2>&1
'; echo \"容器内日志: ${LOG_PATH}\""

if [ "$MODE" = "full" ]; then
    ssh199 "docker exec ${CONTAINER} tail -45 ${LOG_PATH}"
    exit 0
fi

echo "=== 启动链根因（最深一层异常）==="
ssh199 "docker exec ${CONTAINER} bash -c '
    LOG=${LOG_PATH}
    grep -E \"(AttributeError|ModuleNotFoundError|ImportError|NameError|ValueError|RuntimeError|TypeError|NotImplementedError):\" \$LOG \
      | sed -E \"s/^.*(ERROR|WARNING) [0-9-]+ [0-9:]+ //\" | sort -u | tail -12
    echo \"--- 最深异常处的源码位置 ---\"
    grep -B 2 -E \"(AttributeError|ModuleNotFoundError|ImportError|NameError):\" \$LOG \
      | grep -oE \"line [0-9]+, in [a-zA-Z_<>]+\" | tail -8
'"