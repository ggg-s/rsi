#!/bin/bash
# Proxy 启动（Mock 版，对照 doc41 §3.4 / doc28 §6）。
#
# ★用归档版 `load_balance_proxy_server_example.py`（单 P 单 D 不需要 decode-affinity 路由）；
#   `--prefix-hash-routing` 归档版已支持（:791 定义 / :1131 使用），无需从 199 拉。
#
# 用法（容器内）：bash <本仓根>/scripts/start_proxy.sh
# 后台起：nohup bash <本仓根>/scripts/start_proxy.sh > /tmp/proxy.log 2>&1 &
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/start_common.sh"

PROXY_PY="${MOCK_ROOT}/vllm_ascend_src/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
[ -f "${PROXY_PY}" ] || { echo "FAIL: proxy 脚本不存在 ${PROXY_PY}" >&2; exit 1; }

mock_log "Proxy: port=${PROXY_PORT} -> P=${P_PORT} / D=${D_PORT}"

exec python3 "${PROXY_PY}" \
  --host 0.0.0.0 --port "${PROXY_PORT}" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "${P_PORT}" \
  --decoder-hosts   127.0.0.1 --decoder-ports   "${D_PORT}" \
  --log-level INFO