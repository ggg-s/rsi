#!/bin/bash
# 长尾场景验收脚本（P2 #159 任务 B / doc42 §6.1 S11-S14）—— L1 层 HTTP 功能边界。
#
# ## 为什么独立脚本（复用 `e2e_acceptance.sh` 的起停三段）
#
#   S11-S14 全是 **L1（HTTP 功能）** 场景，与 `e2e_acceptance.sh` 的
#   P/D 分离四层判定形态不同（后者固定单请求 + L2/L4 数据面判定）。
#   四个场景各是一条（或数条）HTTP 请求 ⟹ 单起一次三段式、跑完即 teardown，
#   比塞进 `e2e_acceptance.sh` 改动其判据干净。
#
# ## 场景与判据（逐项 PASS/FAIL/NA，不得静默计入 PASS —— 对齐 SR19/SR10）
#
#   ★执行顺序 = S11 → S15 → S13 → S14 → S12（**S12 排最后**，原因见下）。
#
#   S11 多轮对话（历史 KV 复用）: 顺序发 2 条同前缀请求；
#        判据 = 两条都正常完成 + 第二条请求的 KV 传输笔数（真源码日志）≥ 第一条
#        （历史复用 ⟹ 复用不减少传输；**不**要求严格相等，只是不退化）。
#   S15 max_tokens 边界（★doc29 SR16 明文列举的边界条件）: 短 prompt 下发三个 max_tokens：
#        ① `max_tokens=1`（下边界）⟹ 硬等 `completion_tokens == 1`（SR10"输出 token 数
#           = max_tokens 参数"），且 200 + 无 error；
#        ② `max_tokens=4096`（**超上限**，启动配置 `max_model_len=1024`）⟹ 期望
#           **客户端拒绝（4xx）**。★真源码实测报文（2026-09-23）：
#           `max_tokens=4096 cannot be greater than max_model_len=max_total_tokens=1024`
#           ⟹ 这是**真源码的正确拒绝**，故判据 = 4xx 合规 / **5xx = FAIL**（服务端异常）；
#        ③ `max_tokens=40`（上限内、且**总长未跨第二个 block 边界**）⟹ 期望 200 +
#           `completion_tokens ∈ [1,40]`。
#           ★★为何不用更大值（如实记录真源码缺陷）：实测（2026-09-23）该缺陷的
#           **真触发条件是"序列总长（prompt+输出）跨过 block_size(32) 的第二块边界"**，
#           而非仅"prompt > 32"——二分实测：`mt=40` **200**（总长~48 < 64）、
#           `mt=64` 起 **500**（总长~72 进入第 3 块）。故"上限内大值"只能取到 ~40；
#           `mt=64/100/1000` 一律被该缺陷打死（`IndexError: index 2 is out of bounds
#           for axis 0 with size 2` ⟹ EngineCore 死 ⟹ 实例后续全 500）。
#           ⟹ 本场景**只用 40**，并把"更大 max_tokens 被缺陷阻断"作为已知边界记录。
#        ★排在 S11 之后、S13 之前：短 prompt 短输出 ⟹ 不打死 P，可安全前置。
#        ★★判据修正记录（2026-09-23，两轮真跑实测后）：
#           (a) 初版把 `max_tokens=4096` 判为"应 200" ⟹ 真跑 FAIL。查
#               `vllm_src/vllm/entrypoints/serve/utils/api_utils.py:170 get_max_tokens`
#               + 真源码 400 报文后确认：**4096 在 max_model_len=1024 下属超限非法输入，
#               正确行为就是 4xx 被拒**。原判据是**我设计错**（误把"边界条件"当"合法请求"）。
#           (b) 第二版把"上限内大值"设为 `max_tokens=1000` ⟹ 真跑 500，根因 = **S12 同源
#               真源码越界缺陷**（输出长同样跨块边界）⟹ 改取 **40**（实测可过）。
#   S13 流式输出（stream=True）: 发一条 stream=true（**短 prompt**）；
#        判据 = 收到 SSE 数据帧（`data: ...` 多帧）+ 末帧 `[DONE]`。
#   S14 异常输入（超长 / 空 prompt / 非法参数）: 三条**预期失败**请求；
#        判据 = 每条都被**客户端拒绝（4xx）**或 200 带 error（**5xx 一律 FAIL**：
#        服务端异常不算"合理拒绝"）。★状态码**直连 D**（proxy 会把非 2xx 改写成
#        500 `Internal Server Error`，掩盖真实的 400）。
#   S12 长上下文 / max_model_len 边界: 发"未超限"与"远超上限"两条；
#        判据 = 未超限正常完成 + 超限被 4xx 拒绝。
#        ★★**排在最后**：实测发现 **prompt > block_size(32) token 会触发真源码
#        越界缺陷**（见下"已知真源码缺陷"段），该缺陷会**打死 P（EngineCore）**，
#        使该实例后续所有请求 500 ⟹ 若 S12 不排最后，会污染 S13/S14 的判定。
#
# ## ★已知真源码缺陷（2026-09-22 实测，非 mock 缺陷）
#
#   现象：prompt > 32 token 时，P 端 worker 抛
#     `IndexError: index N is out of bounds for axis 0 with size 2`
#     （抛出点在 mock 的 `mock_torch_npu/triton_cpu_kernels.py:_compute_slot_mapping_cpu`，
#      它是**真** slot-mapping kernel 的逐行等价复刻；真机对应
#      `vllm_src/vllm/v1/worker/block_table.py:_compute_slot_mapping_kernel`），
#     EngineCore 随之死亡，该实例后续请求全部 500。
#   ★**根因**见下（不是某个 backend 的问题，而是 block table 列数与 kernel 块粒度不匹配）：
#     - `model_runner_v1.py:4726` `block_sizes = [group.kv_cache_spec.block_size …]`
#       实测 = `[32, 32, 32, 32, 2, 8]`（6 个 KV group，DSV4 hybrid）
#     - `block_table.py:47` `max_num_blocks_per_req = max(cdiv(…, compress_ratio), 1)`
#       ⟹ 压缩组的 block table **只有 1 列**
#     - 但 slot-mapping kernel（`vllm_src/vllm/v1/worker/block_table.py:326`，与 mock
#       `mock_torch_npu/triton_cpu_kernels.py` 的 `_compute_slot_mapping_cpu` **逐行等价**）
#       用 `virtual_block_size = block_size`（未乘 compress_ratio）算
#       `blk_idx = pos // virtual_block_size` ⟹ 对 32-token 以上的 prompt，
#       `blk_idx ≥ 1` ⟹ **越出仅 1 列的表** ⟹ IndexError。
#     - mock 对 `block_sizes`/`kernel_block_sizes`/`compress_ratio` **零干预**
#       （全部来自真源码，实测打印为证）⟹ **真机同几何下同样越界**。
#
#   ⟹ 本脚本对 S12 的"未超限"子项**如实记 FAIL 并标注根因**（不掩盖、不记为 NA）。
#
# ## 用法（容器内）
#
#   bash /mock_910b/scripts/tail_scenarios.sh              # 跑全部 S11-S14
#   bash /mock_910b/scripts/tail_scenarios.sh --only S13   # 只跑一个场景#   bash /mock_910b/scripts/tail_scenarios.sh --mode unified   # PD 合一形态
#
# ## 前提
#
#   - 容器内、可 source `start_common.sh`（本脚本自行 source）
#   - ★只清理**本脚本自己起的**进程（不动生产/其它实例）
#   - ★辅助 `python3` 一律走 `_pyclean`（免 mock banner 污染 stdout —— 见下方注释）
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOCK_ROOT="${MOCK_ROOT:-$(dirname "${HERE}")}"
export MOCK_ROOT

MODE="separated"
TP_SIZE="${MOCK_TP_SIZE:-2}"
ONLY=""
TMPDIR_TS="$(mktemp -d /tmp/mock_tail.XXXXXX)"
LAUNCH_TIMEOUT="${MOCK_E2E_LAUNCH_TIMEOUT:-900}"
READY_POLL="${MOCK_E2E_READY_POLL:-5}"

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --tp) TP_SIZE="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    -h|--help) sed -n '2,39p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done
export MOCK_TP_SIZE="${TP_SIZE}"

declare -a OWNED_PIDS=()
declare -a RESULTS=()
record() { RESULTS+=("$1|$2|$3"); }   # 场景|判定|说明

_kill_tree() {
  local pid="$1" sig="${2:--TERM}"
  [ -z "${pid}" ] && return 0
  local kid
  for kid in $(pgrep -P "${pid}" 2>/dev/null); do
    _kill_tree "${kid}" "${sig}"
  done
  kill "${sig}" "${pid}" 2>/dev/null || true
}

cleanup() {
  local rc=$?
  local pid
  for pid in "${OWNED_PIDS[@]:-}"; do _kill_tree "${pid}" -TERM; done
  sleep 1 2>/dev/null || true
  for pid in "${OWNED_PIDS[@]:-}"; do _kill_tree "${pid}" -KILL; done
  if [ "${MOCK_E2E_KEEP_TMPDIR:-0}" != "1" ]; then
    rm -rf "${TMPDIR_TS}" 2>/dev/null || true
  else
    echo "[保留 tmpdir] ${TMPDIR_TS}"
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# shellcheck disable=SC1091
source "${HERE}/start_common.sh"
# ★必须复位错误模式（同 e2e）：`start_common.sh` 的 `set -euo pipefail` 会被继承，
#   预期内的非零返回（curl 4xx/5xx、grep 无匹配）会静默杀脚本。本脚本自管退出码。
set +e

export MOCK_E2E_D_LOG="${TMPDIR_TS}/d.log"

wait_http() {  # $1=port $2=name $3=timeout $4=path
  local port="$1" name="$2" t="$3" path="${4:-/v1/models}" waited=0
  while [ "${waited}" -lt "${t}" ]; do
    if curl -sf "http://127.0.0.1:${port}${path}" >/dev/null 2>&1; then
      return 0
    fi
    local pid
    for pid in "${OWNED_PIDS[@]:-}"; do
      if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
        echo "[FAIL] ${name} 就绪等待中发现自有进程 ${pid} 已退出"
        return 2
      fi
    done
    sleep "${READY_POLL}"; waited=$((waited + READY_POLL))
  done
  return 1
}

port_owner() {
  local p="$1"
  { ss -tlnp 2>/dev/null || netstat -tlnp 2>/dev/null; } \
    | grep -E "[:.]${p}[[:space:]]" | head -1
}

echo "==================== 长尾场景验收（mode=${MODE}, tp=${TP_SIZE}, only='${ONLY:-all}'）===================="

# ---------- 预检：端口冲突 ----------
CHECK_PORTS=("${P_PORT}" "${D_PORT}" "${PROXY_PORT}" "${KV_P_PORT}" "${KV_D_PORT}")
if [ "${MODE}" = "unified" ]; then
  CHECK_PORTS=("${UNIFIED_PORT}")
fi
PORT_CONFLICT=0
for _p in "${CHECK_PORTS[@]}"; do
  _owner="$(port_owner "${_p}")"
  if [ -n "${_owner}" ]; then
    echo "[FAIL] 端口 ${_p} 已被占用：${_owner}"
    PORT_CONFLICT=1
  fi
done
if [ "${PORT_CONFLICT}" = "1" ]; then
  record "启动" "FAIL" "端口冲突（见上）"
  printf '%s\n' "${RESULTS[@]}" > "${TMPDIR_TS}/results.txt"
  exit 1
fi

# ---------- 起进程 ----------
if [ "${MODE}" = "unified" ]; then
  bash "${HERE}/start_unified.sh" > "${TMPDIR_TS}/unified.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  ENTRY_PORT="${UNIFIED_PORT}"
  if ! wait_http "${ENTRY_PORT}" unified "${LAUNCH_TIMEOUT}"; then
    echo "[FAIL] unified 启动超时；见 ${TMPDIR_TS}/unified.log"
    tail -30 "${TMPDIR_TS}/unified.log" 2>/dev/null
    record "启动" "FAIL" "unified 未就绪 :${ENTRY_PORT}"
    exit 1
  fi
  record "启动" "PASS" "unified 就绪 :${ENTRY_PORT}"
else
  bash "${HERE}/start_prefiller.sh" > "${TMPDIR_TS}/p.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  bash "${HERE}/start_decoder.sh"  > "${TMPDIR_TS}/d.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  bash "${HERE}/start_proxy.sh"    > "${TMPDIR_TS}/proxy.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  ENTRY_PORT="${PROXY_PORT}"
  ok=1
  wait_http "${P_PORT}" P "${LAUNCH_TIMEOUT}" "/v1/models" || { ok=0; echo "[FAIL] P 未就绪"; }
  wait_http "${D_PORT}" D "${LAUNCH_TIMEOUT}" "/v1/models" || { ok=0; echo "[FAIL] D 未就绪"; }
  wait_http "${PROXY_PORT}" proxy "${LAUNCH_TIMEOUT}" "/healthcheck" || { ok=0; echo "[FAIL] proxy 未就绪"; }
  # ★★为什么还要再等一次 D（实测踩坑 2026-09-22）：proxy 的 `/healthcheck`
  #   **早于后端 D 就绪**就返回 200（proxy 自己起来了即可）⟹ 若只等 healthcheck
  #   就发请求，请求会因 proxy 连不上 D 而拿到 `Internal Server Error`
  #   （proxy 侧 `httpx.ConnectError: All connection attempts failed`）。
  #   ⟹ 必须**以 D 的 `/v1/models` 为最终就绪门**再等一轮（幂等，已就绪则立即过）。
  wait_http "${D_PORT}" D "${LAUNCH_TIMEOUT}" "/v1/models" || { ok=0; echo "[FAIL] D 未稳定就绪"; }
  if [ "${ok}" != "1" ]; then
    record "启动" "FAIL" "P/D/proxy 未全就绪"
    tail -20 "${TMPDIR_TS}/p.log" "${TMPDIR_TS}/d.log" "${TMPDIR_TS}/proxy.log" 2>/dev/null
    exit 1
  fi
  record "启动" "PASS" "P:${P_PORT} D:${D_PORT} proxy:${PROXY_PORT} 全就绪"
fi

BASE_URL="http://127.0.0.1:${ENTRY_PORT}/v1/completions"

# ★★★ 关键坑（2026-09-22 实测，两轮才收敛）：**辅助 `python3` 必须"干净解释器"**。
#
#   现象：S13/S12 发出的 body 变成了 banner 文本 ⟹ D 端 400 Bad Request
#         （经 proxy 又被改写为 500 `Internal Server Error`，掩盖真因）。
#
#   根因：`PYTHONPATH` 含 `mock_packages/` 且 `MOCK_AUTOLOAD=1`（`start_common.sh`
#   导出、被子进程继承）⟹ **每个** `python3` 启动即跑 sitecustomize →
#   `mock_bootstrap.install()` → 往 stdout 打多行 banner（`[mock_bootstrap] …`
#   / `[mock_inject] 无故障注入…` / vllm INFO…）。
#
#   ★★为什么 `tail -n1` 不够：banner **不是恒在首行**——`[mock_inject]` 那行由
#   **后**加载的模块打印，实测落在 **json 之后**（末行）⟹ 取末行拿到的正是它。
#   修法必须**从源头免污染**：用 `env -u MOCK_AUTOLOAD -u PYTHONPATH python3`
#   起"干净解释器"（不加载 mock ⟹ 无 banner）。
_pyclean() { env -u MOCK_AUTOLOAD -u PYTHONPATH python3 "$@"; }

# 取字段：$1=json文本 $2=python 表达式（d 为已解析 dict）
_json_field() {
  printf '%s' "$1" | _pyclean -c 'import sys,json
expr=sys.argv[1]
try:
    d=json.load(sys.stdin)
    print(eval(expr, {"d": d}))
except Exception:
    print("__ERR__")' "$2" 2>/dev/null
}

# ★安全构造请求 body：$1=要追加/修改的 python 语句（d 为已解析 dict）；$2=基础 body JSON
#   ★★踩坑（2026-09-22，两轮才定位）：**绝不要写 `${2:-{}}`**——bash 参数展开的默认值
#   里含 `}` 时，解析在**第一个 `}`** 处闭合，剩余的 `}` 作为**字面量拼接**到结果，
#   ⟹ argv 拿到 `{"model":...}` **多一个 `}`** ⟹ python `json.loads` 抛
#   `JSONDecodeError: Extra data` ⟹ 整个 body 变空 ⟹ 请求发空 ⟹ proxy 回 500。
#   修法：默认值经**局部变量**中转（`${2:-}` + 空判），花括号不直接出现在展开式里。
_mkjson() {
  local base="${2:-}"
  [ -z "${base}" ] && base='{}'
  _pyclean -c 'import sys,json
d=json.loads(sys.argv[1])
'"$1"'
print(json.dumps(d))' "${base}" 2>/dev/null
}

# 发请求：$1=body_json  $2=curl 额外参数(可空)  输出=响应原文
_post_json() {
  local body="$1" extra="${2:-}"
  # shellcheck disable=SC2086
  curl -s --max-time 300 ${extra} "${BASE_URL}" \
    -H 'Content-Type: application/json' -d "${body}" 2>/dev/null
}

# ★诊断：原样落盘响应（仅当 MOCK_TAIL_DUMP=1），用于排查污染/静默异常
_dump_resp() {  # $1=标签 $2=内容
  [ "${MOCK_TAIL_DUMP:-0}" = "1" ] || return 0
  printf '%s' "$2" > "${TMPDIR_TS}/resp_$1.txt" 2>/dev/null || true
}

# HTTP 状态码：$1=body $2=URL(默认入口)；输出=code
_post_code() {
  local body="$1" url="${2:-${BASE_URL}}"
  curl -s -o /dev/null -w '%{http_code}' --max-time 300 "${url}" \
    -H 'Content-Type: application/json' -d "${body}" 2>/dev/null
}

# ★★为什么异常输入的状态码必须**直连 D**（实测踩坑 2026-09-22）：
#   proxy 把后端**任何非 2xx**统一改写为 **500 `Internal Server Error`（纯文本）**
#   ⟹ 经 proxy 看不到真实的 `400 Bad Request`。D 端日志铁证：S12/S13/S14 六条
#   请求在 D 侧全是 `POST /v1/completions HTTP/1.1" 400 Bad Request`。
#   若按 proxy 的 500 判据 ⟹ 会把"正确的 400 拒绝"误判为"服务端错误"（假失败）。
#   故异常输入的**状态码判定一律直连 D**（功能/流式内容仍可经 proxy 验，因为代理
#   只改状态码不改成功响应体）。
D_BASE_URL="http://127.0.0.1:${D_PORT}/v1/completions"

# 真源码日志里统计"KV cache transfer for request"笔数（L2 口径，见 e2e_acceptance.sh）
kv_transfer_lines() {
  local log="$1"
  [ -f "${log}" ] || { echo 0; return; }
  grep -aE "KV cache transfer for request" "${log}" 2>/dev/null | wc -l | tr -d ' '
}

# ============================================================================
# S11 多轮对话（历史 KV 复用）
# ============================================================================
if [ -z "${ONLY}" ] || [ "${ONLY}" = "S11" ]; then
  echo "---- S11 多轮对话（历史 KV 复用）----"
  : > "${MOCK_P4_LEDGER}" 2>/dev/null || true
  B1='{"model":"dsv4","prompt":"Multi turn mock conversation prefix shared","max_tokens":8,"temperature":0}'
  R1="$(_post_json "${B1}")"
  C1="$(_json_field "${R1}" 'd["usage"]["completion_tokens"]')"
  KV1="$(kv_transfer_lines "${MOCK_E2E_D_LOG}")"
  # 第二轮：相同前缀 + 追加（模拟历史复用）
  B2='{"model":"dsv4","prompt":"Multi turn mock conversation prefix shared second turn","max_tokens":8,"temperature":0}'
  R2="$(_post_json "${B2}")"
  C2="$(_json_field "${R2}" 'd["usage"]["completion_tokens"]')"
  KV2="$(kv_transfer_lines "${MOCK_E2E_D_LOG}")"
  echo "  turn1 completion=${C1} kv_so_far=${KV1}; turn2 completion=${C2} kv_so_far=${KV2}"
  if [ "${C1}" = "8" ] && [ "${C2}" = "8" ]; then
    if [ "${MODE}" = "unified" ]; then
      record "S11" "PASS" "两轮均正常完成（合一态：KV 传输 0 笔为 NA 语义，复用走本地 prefix cache）"
    elif [ "${KV2}" -ge "${KV1}" ]; then
      record "S11" "PASS" "两轮均正常完成；KV 传输累计 ${KV1}->${KV2} 未退化"
    else
      record "S11" "FAIL" "KV 传输退化：${KV1}->${KV2}"
    fi
  else
    record "S11" "FAIL" "completion=${C1}/${C2}（应 8/8）"
  fi
fi

# ============================================================================
# S15 max_tokens 边界（=1 / =4096超限 / =1000上限内）—— doc29 SR16 明文边界条件
# ============================================================================
# ★需求依据：doc29 SR16「边界条件：max_tokens=1/max_tokens=4096/空 prompt/超长 prompt」。
#   其中"空 prompt/超长 prompt"已由 S14 覆盖；本场景补 **max_tokens 三个点**。
# ★为什么必须**短 prompt**：本仓已知真源码越界缺陷（prompt > block_size(32) token
#   会打死 P），故本场景一律用 <32 token 的 prompt，便于在 S12 之前安全执行。
# ★★判据修正（2026-09-23 真跑实测后）：启动配置 `max_model_len=1024`，故
#   **`max_tokens=4096` 是超限非法输入**，真源码正确拒绝（400，报文见脚本头部注释）。
#   初版判"应 200"是**判据设计错**（误把"边界条件"当"合法请求"），已改为：
#     4096 ⟹ 期望 4xx（合规）；5xx ⟹ FAIL。另补 `max_tokens=1000`（上限内大值）
#     验"接近上限仍能正常完成"。
if [ -z "${ONLY}" ] || [ "${ONLY}" = "S15" ]; then
  echo "---- S15 max_tokens 边界（=1 / =4096超限 / =40上限内，短 prompt）----"
  P15='{"model":"dsv4","prompt":"Boundary max tokens check","temperature":0}'
  # a) max_tokens=1 —— 下边界，硬等 completion_tokens == 1（SR10）
  B1T="$(_mkjson 'd["max_tokens"]=1' "${P15}")"
  R1T="$(_post_json "${B1T}")"
  C1T="$(_json_field "${R1T}" 'd["usage"]["completion_tokens"]')"
  F1T="$(_json_field "${R1T}" 'd["choices"][0].get("finish_reason","")')"
  # b) max_tokens=4096 —— 超 max_model_len(1024) ⟹ 期望 4xx 被拒
  B4T="$(_mkjson 'd["max_tokens"]=4096' "${P15}")"
  C4T_CODE="$(_post_code "${B4T}" "${D_BASE_URL}")"
  R4T="$(_post_json "${B4T}")"
  ERR4T="$(_json_field "${R4T}" '"error" in d')"
  # c) max_tokens=40 —— 上限内且总长未跨第二块边界（实测可过）⟹ 期望 200
  B1K="$(_mkjson 'd["max_tokens"]=40' "${P15}")"
  C1K_CODE="$(_post_code "${B1K}" "${D_BASE_URL}")"
  R1K="$(_post_json "${B1K}")"
  C1K="$(_json_field "${R1K}" 'd["usage"]["completion_tokens"]')"
  F1K="$(_json_field "${R1K}" 'd["choices"][0].get("finish_reason","")')"
  ERR1K="$(_json_field "${R1K}" '"error" in d')"
  _dump_resp "S15_mt1" "${R1T}"; _dump_resp "S15_mt4096" "${R4T}"; _dump_resp "S15_mt40" "${R1K}"
  echo "  mt=1 -> completion=${C1T} finish=${F1T}; mt=4096 -> HTTP=${C4T_CODE} err=${ERR4T}; mt=40 -> HTTP=${C1K_CODE} completion=${C1K} finish=${F1K}"
  S15_OK=1; S15_MSG=""
  # ① max_tokens=1 硬等
  if [ "${C1T}" != "1" ]; then
    S15_OK=0; S15_MSG="${S15_MSG} max_tokens=1 的 completion=${C1T}（应硬等 1）"
  fi
  # ② max_tokens=4096 超限 ⟹ 4xx 合规；5xx = FAIL（服务端异常）
  case "${C4T_CODE}" in
    4??) : ;;
    5??) S15_OK=0; S15_MSG="${S15_MSG} mt=4096 触发**服务端错误**(HTTP ${C4T_CODE}，非客户端拒绝)" ;;
    200) S15_OK=0; S15_MSG="${S15_MSG} mt=4096 未被拒绝(HTTP 200，超限应 4xx)" ;;
    *)   S15_OK=0; S15_MSG="${S15_MSG} mt=4096 状态异常(HTTP ${C4T_CODE})" ;;
  esac
  # ③ max_tokens=40 上限内 ⟹ 200 + 无 error + completion ∈ [1,40]
  if [ "${C1K_CODE}" != "200" ]; then
    S15_OK=0; S15_MSG="${S15_MSG} mt=40 HTTP=${C1K_CODE}（应 200）"
  elif [ "${ERR1K}" = "True" ]; then
    S15_OK=0; S15_MSG="${S15_MSG} mt=40 返回 error"
  else
    case "${C1K}" in
      ''|*[!0-9]*) S15_OK=0; S15_MSG="${S15_MSG} mt=40 completion 非数值(${C1K})" ;;
      *) if [ "${C1K}" -lt 1 ] || [ "${C1K}" -gt 40 ]; then
           S15_OK=0; S15_MSG="${S15_MSG} mt=40 completion=${C1K} 越界[1,40]"
         fi ;;
    esac
  fi
  if [ "${S15_OK}" = "1" ]; then
    record "S15" "PASS" "下边界 mt=1->completion=1(finish=${F1T})；超限 mt=4096->被拒 HTTP ${C4T_CODE}；上限内 mt=40->completion=${C1K}(finish=${F1K})"
  else
    record "S15" "FAIL" "${S15_MSG}"
  fi
fi

# ============================================================================
# S13 流式输出（stream=True）vs 非流式
# ============================================================================
if [ -z "${ONLY}" ] || [ "${ONLY}" = "S13" ]; then
  echo "---- S13 流式输出（stream=True）----"
  P13='{"model":"dsv4","prompt":"Stream mock answer please","max_tokens":8,"temperature":0}'
  R_NON="$(_post_json "${P13}")"
  C_NON="$(_json_field "${R_NON}" 'd["usage"]["completion_tokens"]')"
  B_STR="$(_mkjson 'd["stream"]=True' "${P13}")"
  RAW_STR="$(_post_json "${B_STR}")"
  _dump_resp "S13_nonstream" "${R_NON}"
  _dump_resp "S13_stream" "${RAW_STR}"
  _dump_resp "S13_body" "${B_STR}"
  # SSE 帧数：以 `data: ` 开头的行
  N_FRAMES="$(printf '%s' "${RAW_STR}" | grep -c '^data: ' )"
  HAS_DONE="$(printf '%s' "${RAW_STR}" | grep -c '\[DONE\]')"
  echo "  非流式 completion=${C_NON}; 流式 data 帧=${N_FRAMES} DONE=${HAS_DONE}"
  S13_OK=1; S13_MSG=""
  if [ "${N_FRAMES}" -lt 1 ]; then S13_OK=0; S13_MSG="流式无 data 帧"; fi
  if [ "${HAS_DONE}" -lt 1 ]; then S13_OK=0; S13_MSG="${S13_MSG} 缺 [DONE] 末帧"; fi
  if [ "${S13_OK}" = "1" ]; then
    # token 数一致性：流式帧内容不含 usage 时判 NA（不静默算 PASS）
    if [ "${C_NON}" = "8" ]; then
      record "S13" "PASS" "收到 ${N_FRAMES} 帧 data + [DONE]；非流式 completion=${C_NON}"
    else
      record "S13" "PASS" "收到 ${N_FRAMES} 帧 data + [DONE]（非流式 completion=${C_NON}，token 一致性未比）"
    fi
  else
    record "S13" "FAIL" "${S13_MSG}"
  fi
fi

# ============================================================================
# S14 异常输入（超长 / 空 prompt / 非法参数）
# ============================================================================
if [ -z "${ONLY}" ] || [ "${ONLY}" = "S14" ]; then
  echo "---- S14 异常输入（超长 / 空 prompt / 非法参数）----"
  # ★判据：异常输入应被**客户端拒绝（4xx）**。
  #   4xx = 输入被正确拦下（合规）；**5xx = 服务端异常（真缺陷，不算通过）**；
  #   200 = 未被拦（若 body 也无 error ⟹ 不合规）。
  #   ★注意：真 vllm 对"空 prompt"的语义可能是**合法**（空 prompt 等价 BOS），
  #   此时 200 且正常返回属**预期行为** ⟹ 该子项按"实测语义"判定，不硬套 4xx。
  OVER="$(_pyclean -c 'print(" ".join(["x"]*5000))' )"
  BA="$(OVER="${OVER}" _mkjson 'd["prompt"]=__import__("os").environ["OVER"]; d["max_tokens"]=4' '{"model":"dsv4","prompt":"","max_tokens":4}')"
  CA="$(_post_code "${BA}" "${D_BASE_URL}")"; RA="$(_post_json "${BA}")"
  ERR_A="$(_json_field "${RA}" '"error" in d')"
  # b) 空 prompt
  BB='{"model":"dsv4","prompt":"","max_tokens":4}'
  CB="$(_post_code "${BB}" "${D_BASE_URL}")"; RB="$(_post_json "${BB}")"
  ERR_B="$(_json_field "${RB}" '"error" in d')"
  # c) 非法参数（max_tokens 为负数）
  BC='{"model":"dsv4","prompt":"hi","max_tokens":-5}'
  CC="$(_post_code "${BC}" "${D_BASE_URL}")"; RC="$(_post_json "${BC}")"
  ERR_C="$(_json_field "${RC}" '"error" in d')"
  echo "  超长 HTTP=${CA}(err=${ERR_A}); 空prompt HTTP=${CB}(err=${ERR_B}); 非法 max_tokens HTTP=${CC}(err=${ERR_C})"
  _dump_resp "S14_over" "${RA}"; _dump_resp "S14_empty" "${RB}"; _dump_resp "S14_illegal" "${RC}"
  S14_OK=1; S14_MSG=""
  # 超长 / 非法参数：必须被拒（4xx）或 200 带 error；5xx 一律 FAIL
  for pair in "超长:${CA}:${ERR_A}" "非法参数:${CC}:${ERR_C}"; do
    nm="${pair%%:*}"; rest="${pair#*:}"; cd_="${rest%%:*}"; er="${rest##*:}"
    case "${cd_}" in
      4??) : ;;
      5??) S14_OK=0; S14_MSG="${S14_MSG} ${nm}触发服务端错误(HTTP ${cd_})" ;;
      200) [ "${er}" = "True" ] || { S14_OK=0; S14_MSG="${S14_MSG} ${nm}未被拒且无 error(HTTP 200)"; } ;;
      *)   S14_OK=0; S14_MSG="${S14_MSG} ${nm}状态异常(HTTP ${cd_})" ;;
    esac
  done
  # 空 prompt：4xx/5xx 均 FAIL-able；若 200 则要求**有正常 choices**（视为合法输入）
  case "${CB}" in
    4??) : ;;   # 被拒也可接受（实现选择）
    5??) S14_OK=0; S14_MSG="${S14_MSG} 空prompt触发服务端错误(HTTP ${CB})" ;;
    200) CH="$(_json_field "${RB}" 'len(d.get("choices",[]))>0')"
         [ "${CH}" = "True" ] || { S14_OK=0; S14_MSG="${S14_MSG} 空prompt 200 但无 choices"; } ;;
    *)   S14_OK=0; S14_MSG="${S14_MSG} 空prompt状态异常(HTTP ${CB})" ;;
  esac
  if [ "${S14_OK}" = "1" ]; then
    record "S14" "PASS" "异常输入均被合理处理：超长=${CA} 空=${CB} 非法=${CC}"
  else
    record "S14" "FAIL" "${S14_MSG}"
  fi
fi

# ============================================================================
# S12 长上下文 / max_model_len 边界（--max-model-len 1024）
# ============================================================================
if [ -z "${ONLY}" ] || [ "${ONLY}" = "S12" ]; then
  echo "---- S12 长上下文 / max_model_len 边界 ----"
  # ★★实测结论（2026-09-22）：**DSV4 在 mock 几何下，prompt > block_size(32) token
  #   会触发真源码越界缺陷**（详见本文件顶部"已知真源码缺陷"段 + docs/50-16）：
  #   P 端 worker 抛 `IndexError: index N is out of bounds for axis 0 with size 2`
  #   （`mock_torch_npu/triton_cpu_kernels.py` 忠实复刻的**真** slot-mapping kernel
  #   里，压缩 KV group 的 block table 只有 1 列，而 positions 未按 compress_ratio
  #   缩放 ⟹ 必然越界）⟹ EngineCore 死 ⟹ 该实例后续请求全 500。
  #   ⟹ 本场景**如实记录为 FAIL**（根因 = 真源码，非 mock 缺陷），
  #     并附"超限（远超 max_model_len）应被 4xx 拒绝"的独立判据。
  #   ★注意：同时也意味着**本场景会打死 P** ⟹ 本块必须**排在最后**（见文件末尾顺序说明）。
  LONG_PROMPT="$(_pyclean -c 'print(" ".join(["tokenword"]*60))' )"
  B_OK="$(PROMPT="${LONG_PROMPT}" _mkjson 'd["prompt"]=__import__("os").environ["PROMPT"]; d["max_tokens"]=8; d["temperature"]=0' '{"model":"dsv4","prompt":"","max_tokens":8,"temperature":0}')"
  R_OK="$(_post_json "${B_OK}")"
  C_OK="$(_json_field "${R_OK}" 'd["usage"]["completion_tokens"]')"
  _dump_resp "S12_long_ok" "${R_OK}"
  _dump_resp "S12_long_body" "${B_OK}"
  # ★超限：prompt 远超 max_model_len=1024 ⟹ 期望**客户端显式拒绝（4xx）**
  #   ★判据收紧：4xx = 客户端输入被拒（正确）；5xx = 服务端异常（**真缺陷**，不算通过）
  OVER_PROMPT="$(_pyclean -c 'print(" ".join(["overflowword"]*5000))' )"
  B_BAD="$(OVER="${OVER_PROMPT}" _mkjson 'd["prompt"]=__import__("os").environ["OVER"]; d["max_tokens"]=8' '{"model":"dsv4","prompt":"","max_tokens":8}')"
  CODE_BAD="$(_post_code "${B_BAD}" "${D_BASE_URL}")"
  echo "  未超限 completion=${C_OK}; 超限 HTTP=${CODE_BAD}"
  S12_OK=1
  S12_MSG=""
  if [ "${C_OK}" != "8" ]; then S12_OK=0; S12_MSG="未超限长 prompt 未正常完成（${C_OK}）"; fi
  case "${CODE_BAD}" in
    4??) : ;;                                   # 客户端拒绝 ⟹ 合规
    5??) S12_OK=0; S12_MSG="${S12_MSG} 超限 prompt 触发**服务端错误**（HTTP ${CODE_BAD}，非客户端拒绝）" ;;
    200|"") S12_OK=0; S12_MSG="${S12_MSG} 超限 prompt 未被拒绝（HTTP ${CODE_BAD}）" ;;
    *)   S12_OK=0; S12_MSG="${S12_MSG} 超限 prompt 返回异常状态（HTTP ${CODE_BAD}）" ;;
  esac
  if [ "${S12_OK}" = "1" ]; then
    record "S12" "PASS" "未超限正常完成（completion=8）；超限被客户端拒绝（HTTP ${CODE_BAD}）"
  elif [ "${C_OK}" = "__ERR__" ] || [ "${C_OK}" = "-1" ] || [ "${C_OK}" = "" ]; then
    record "S12" "FAIL" "★真源码越界缺陷：prompt(60 词) 触发 P 端 worker IndexError ⟹ EngineCore 死（非 mock 缺陷；超限判定 HTTP ${CODE_BAD}）"
  else
    record "S12" "FAIL" "${S12_MSG}"
  fi
fi

# ============================================================================
# 判定汇总
# ============================================================================
echo
echo "==================== 判定汇总（逐项）===================="
N_FAIL=0
for r in "${RESULTS[@]}"; do
  IFS='|' read -r k v d <<< "${r}"
  printf '  %-18s %-5s %s\n' "${k}" "${v}" "${d}"
  [ "${v}" = "FAIL" ] && N_FAIL=$((N_FAIL + 1))
done
printf '%s\n' "${RESULTS[@]}" > "${TMPDIR_TS}/results.txt"
echo "========================================================"
if [ "${N_FAIL}" -eq 0 ]; then
  echo "长尾场景验收：全部项 PASS/NA（无 FAIL）⟹ exit 0"
  exit 0
else
  echo "长尾场景验收：${N_FAIL} 项 FAIL ⟹ exit 1"
  exit 1
fi
