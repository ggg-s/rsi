#!/bin/bash
# 多 P / 多 D 拓扑编排（P2 #157 / doc42 §6.3 D1.3；SR16「任意 N×M 组合」）。
#
# ## 为什么需要
#
#   SR16 明说"PD 分离模式：**任意 N×M 组合**（1P1D / 2P1D / 2P2D / 4P4D 等）"，
#   SR5 说"总进程数 = TP × DP × (P或D角色)，**mock 不写死**" ⟹ 多拓扑是**需求要求**，
#   此前只有 1P1D 跑过（`start_prefiller.sh` + `start_decoder.sh` + `start_proxy.sh`）。
#
# ## 前置（已亲验，见 memory `mock_910b_multi_pd_topology`）
#
#   ① proxy 四参数 `nargs="+"`（`load_balance_proxy_server_example.py:760-763`）⟹ 原生支持多实例；
#   ② P 端**无需预知**多 D —— proxy 在请求里注入 `kv_transfer_params.remote_host/port`（`:923-929`）；
#   ③ 端口全部 `${VAR:-默认}` 可 env 覆盖（`start_common.sh:17-24`）。
#
# ## ★★关键：多实例的 key 是 (engine_id, handshake_port) 二元组
#
#   真源码 `mooncake_hybrid_connector.py:398` 的类型是
#   `kv_caches_base_addr: dict[str, dict[int, list[int]]]` ⟹ **外层 engine_id、内层 handshake_port**；
#   `:662-663` 查表要求**两级都存在** ⟹ **`kv_port` 必须每实例唯一**
#   （`engine_id` 按角色固定即可：P=1 / D=0 —— 与现有配置一致）。
#   ★本脚本据此为每实例分配**唯一 kv_port**（否则二元 key 冲突 ⟹ 查错对端 ⟹ KV 错乱）。
#
# ## ★★kv_port 步长必须 ≥ TP_SIZE（实测踩坑，本脚本据此定步长 10）
#
#   实测（1P2D 日志 `mooncake_hybrid_connector.py:259`）：P 实例设 `KV_P_PORT=14100` 时，
#   **TP0 worker 监听 14100、TP1 worker 自动监听 14101** ⟹ **kv_port 被 TP worker 逐 rank 递增占用**。
#   ⟹ 若多实例 kv_port 步长 < TP_SIZE，**第二个实例会与第一个实例的 TP1 worker 撞端口**。
#   故本脚本 kv_port 段**步长取 10**（≥ TP_SIZE 的常见值 2/4/8）。
#
# ## 用法（容器内）
#
#   bash <本仓根>/scripts/start_multi_pd.sh --n-p 1 --n-d 2        # 1P2D
#   bash <本仓根>/scripts/start_multi_pd.sh --n-p 2 --n-d 1        # 2P1D
#   bash <本仓根>/scripts/start_multi_pd.sh --n-p 2 --n-d 2        # 2P2D
#
#   ★前台阻塞（Ctrl-C 停全部）；日志在 ${LOG_DIR}/p<i>.log / d<i>.log / proxy.log
#
#   ★分发验证（可选）：`MOCK_PREFIX_HASH_ROUTING=1` 开启 sticky prefix 路由
#     ⟹ 不同 prompt 前缀会 round-robin 到不同 D（否则 proxy 按负载选，负载相同时
#     倾向第一个 D —— **真源码行为，非缺陷**）。
#
# ## 端口分配（不与单实例默认端口冲突）
#
#   P_i: 19300+i   KV_P_i: 14100+i*10   （★步长 10 —— 见下方"kv_port 步长"说明）
#   D_i: 19350+i   KV_D_i: 13100+i*10
#   proxy: 19220
# ★均避开单实例默认段（19200/19201/19202/19210/14001/13000）与生产端口。
#
# ★只清理本脚本自己起的进程（trap），不动生产/其它实例。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/start_common.sh" || exit 1

N_P=1
N_D=1
LOG_DIR="${MOCK_MULTI_LOG_DIR:-/tmp/mock_multi_pd.$$}"

while [ $# -gt 0 ]; do
  case "$1" in
    --n-p) N_P="$2"; shift 2 ;;
    --n-d) N_D="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

if [ "${N_P}" -lt 1 ] || [ "${N_D}" -lt 1 ]; then
  echo "[FAIL] N_P/N_D 必须 ≥ 1（当前 N_P=${N_P} N_D=${N_D}）" >&2; exit 2
fi
mkdir -p "${LOG_DIR}"

declare -a OWNED_PIDS=()
_kill_tree() {
  local pid="$1"
  [ -z "${pid}" ] && return 0
  local kid
  for kid in $(pgrep -P "${pid}" 2>/dev/null); do _kill_tree "${kid}"; done
  kill -TERM "${pid}" 2>/dev/null || true
}
cleanup() {
  echo "[teardown] 停止本脚本起的 ${#OWNED_PIDS[@]} 个实例..."
  local p
  for p in "${OWNED_PIDS[@]:-}"; do _kill_tree "${p}"; done
  for i in $(seq 1 15); do
    local alive=0
    for p in "${OWNED_PIDS[@]:-}"; do kill -0 "${p}" 2>/dev/null && alive=1; done
    [ "${alive}" -eq 0 ] && break
    sleep 2
  done
  for p in "${OWNED_PIDS[@]:-}"; do _kill_tree "${p}" -9; done
  echo "[teardown] 完成（日志保留在 ${LOG_DIR}）"
}
trap cleanup EXIT INT TERM

# ---------- 起 N_P 个 prefiller（各自唯一 P_PORT / KV_P_PORT）----------
declare -a P_PORTS=() KV_P_PORTS=()
for i in $(seq 0 $((N_P - 1))); do
  pp=$((19300 + i)); kp=$((14100 + i * 10))
  P_PORTS+=("${pp}"); KV_P_PORTS+=("${kp}")
  echo "[启动] Prefiller#${i}  P_PORT=${pp} KV_P_PORT=${kp}"
  P_PORT="${pp}" KV_P_PORT="${kp}" \
    bash "${HERE}/start_prefiller.sh" > "${LOG_DIR}/p${i}.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
done

# ---------- 起 N_D 个 decoder（各自唯一 D_PORT / KV_D_PORT）----------
declare -a D_PORTS=() KV_D_PORTS=()
for i in $(seq 0 $((N_D - 1))); do
  dp=$((19350 + i)); kd=$((13100 + i * 10))
  D_PORTS+=("${dp}"); KV_D_PORTS+=("${kd}")
  echo "[启动] Decoder#${i}    D_PORT=${dp} KV_D_PORT=${kd}"
  D_PORT="${dp}" KV_D_PORT="${kd}" \
    bash "${HERE}/start_decoder.sh" > "${LOG_DIR}/d${i}.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
done

# ---------- 起 proxy（nargs 传全量列表）----------
PROXY_PORT="${MOCK_MULTI_PROXY_PORT:-19220}"
PROXY_PY="${MOCK_ROOT}/vllm_ascend_src/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
[ -f "${PROXY_PY}" ] || { echo "[FAIL] proxy 脚本不存在 ${PROXY_PY}" >&2; exit 1; }

P_HOSTS_ARG=""; for _ in "${P_PORTS[@]}"; do P_HOSTS_ARG="${P_HOSTS_ARG} 127.0.0.1"; done
D_HOSTS_ARG=""; for _ in "${D_PORTS[@]}"; do D_HOSTS_ARG="${D_HOSTS_ARG} 127.0.0.1"; done

# ★sticky prefix 路由（默认关，与单实例 `start_proxy.sh` 行为一致）：
#   开启后，**不同 prompt 前缀**会 round-robin 到不同 D（`load_balance_proxy_server_example.py:503`
#   `servers[self._decode_rr_counter % len(servers)]`）⟹ 可验证"多 D 真的都被用上"。
#   ★不开启时 `_pick_server` 按负载选（负载相同时倾向第一个 D）—— **这是真源码行为，非缺陷**。
PREFIX_ROUTING_ARGS=()
if [ "${MOCK_PREFIX_HASH_ROUTING:-0}" = "1" ]; then
  PREFIX_ROUTING_ARGS=(--prefix-hash-routing --prefix-hash-chars "${MOCK_PREFIX_HASH_CHARS:-16}")
  echo "[启动] Proxy 开启 --prefix-hash-routing（sticky prefix ⟹ 逼出多 D 分发）"
fi

echo "[启动] Proxy        PROXY_PORT=${PROXY_PORT}"
echo "         prefiller-hosts:$(printf ' %s' "${P_PORTS[@]}")"
echo "         decoder-hosts:$(printf ' %s' "${D_PORTS[@]}")"
# shellcheck disable=SC2086
python3 "${PROXY_PY}" \
  --host 0.0.0.0 --port "${PROXY_PORT}" \
  --prefiller-hosts ${P_HOSTS_ARG} --prefiller-ports "${P_PORTS[@]}" \
  --decoder-hosts    ${D_HOSTS_ARG} --decoder-ports    "${D_PORTS[@]}" \
  ${PREFIX_ROUTING_ARGS[@]+"${PREFIX_ROUTING_ARGS[@]}"} \
  --log-level INFO > "${LOG_DIR}/proxy.log" 2>&1 < /dev/null &
OWNED_PIDS+=($!)

echo
echo "==================== 多 P/多 D 已启动（${N_P}P${N_D}D）===================="
echo "  proxy 端口：${PROXY_PORT}  ⟹ 请求发这里"
echo "  P 实例端口：$(printf '%s ' "${P_PORTS[@]}")"
echo "  D 实例端口：$(printf '%s ' "${D_PORTS[@]}")"
echo "  日志目录：  ${LOG_DIR}"
echo "  Ctrl-C 停止全部。"
echo "=============================================================="

# ★前台阻塞（保持 trap 生效；任一子进程退出则感知）
while true; do
  for p in "${OWNED_PIDS[@]:-}"; do
    if ! kill -0 "${p}" 2>/dev/null; then
      echo "[警告] PID ${p} 已退出（见 ${LOG_DIR}）"
      OWNED_PIDS=("${OWNED_PIDS[@]/${p}}")
    fi
  done
  [ "${#OWNED_PIDS[@]}" -eq 0 ] && { echo "[退出] 全部实例已停止"; exit 1; }
  sleep 5
done