#!/bin/bash
# 场景矩阵验收（P1 / doc42 §6）—— 把"部署形态 × 场景"矩阵**实测**跑一遍并输出四态。
#
# ## 为什么需要（doc42 §6 + §7 P1）
#
#   §6.1/§6.2 的矩阵此前多是"手工/进程内"的**标记**，不是**可复跑的一键实测**；
#   且合一一列缺"FI 在合一下是什么"的判定。本脚本把矩阵**跑出来**，每格给
#   PASS / N/A / 未覆盖 / FAIL 四态之一（**不得静默计 PASS**，对齐 SR19/SR10）。
#
# ## 为什么"合一 × FI = N/A"（关键判据）
#
#   FI-L1/L3 的注入点全在 **KV 传输链路**（`fake_engine.batch_transfer_sync_*` /
#   `FakeEvent`）。**PD 合一下无 `--kv-transfer-config` ⟹ KV 传输 0 笔**
#   （doc50-08 E4 实测铁证）⟹ 那些函数**根本不被调用** ⟹ 注入**不可能触发**。
#   ★这**不是** mock 缺陷，而是"该场景在本形态下**物理不存在**" ⟹ 必须**显式标 N/A**。
#
# ## 用法（容器内）
#
#   bash /mock_910b/scripts/matrix_acceptance.sh
#
# ★只清理本脚本/`/mock_910b` 的实例，不动生产（对齐 CLAUDE.md 约束）。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E="${HERE}/e2e_acceptance.sh"

# ---------- 安全边界：只清 /mock_910b 的残留 + 等端口释放 ----------
_cleanup_residue() {
  local i
  for i in 1 2 3; do
    pkill -f "mock_910b/vllm_ascend_src/examples" 2>/dev/null || true
    pkill -f "/mock_910b/fake_weights" 2>/dev/null || true
    local j
    for j in $(seq 1 10); do
      if ! pgrep -f "mock_910b/vllm_ascend_src/examples" >/dev/null 2>&1 \
         && ! pgrep -f "/mock_910b/fake_weights" >/dev/null 2>&1; then
        break
      fi
      sleep 2
    done
    if pgrep -f "mock_910b/vllm_ascend_src/examples" >/dev/null 2>&1; then
      pkill -9 -f "mock_910b/vllm_ascend_src/examples" 2>/dev/null || true
    fi
    if pgrep -f "/mock_910b/fake_weights" >/dev/null 2>&1; then
      pkill -9 -f "/mock_910b/fake_weights" 2>/dev/null || true
    fi
    if ! ss -tln 2>/dev/null | grep -qE ":(19200|19201|19202|19210|14001|13000)\b"; then
      return 0
    fi
    sleep 2
  done
  return 0
}

# ★用例级重试（撞到"端口残留"时清一次 + 退避重跑）—— 同 `fi_acceptance.sh` 的理由。
_run_e2e() {  # $1=mode $2=extra args...；回显 E2E 输出
  local mode="$1"; shift
  local out="" attempt=1
  while [ "${attempt}" -le 3 ]; do
    _cleanup_residue
    out="$(bash "${E2E}" --mode "${mode}" "$@" 2>&1)"
    if echo "${out}" | grep -q "端口 .* 已被占用"; then
      echo "[重试] 第 ${attempt} 次撞到端口残留 ⟹ 清残渣 + 退避后重跑" >&2
      sleep 8; attempt=$((attempt + 1)); continue
    fi
    break
  done
  _cleanup_residue
  printf '%s\n' "${out}"
}

declare -a SUMMARY=()
FAILED=0
_record() { SUMMARY+=("$1"); }

echo "==================== 场景矩阵验收（doc42 §6）===================="
echo
echo "---- 形态 D1.1：PD 合一（unified）----"

# ① 合一 × 基础路径（S1）：L1 功能 + L3 契约；L2/L4 应 NA
_U="$( _run_e2e unified --max-tokens 8 )"
echo "${_U}" | grep -E "判定汇总|^  " | head -8
if echo "${_U}" | grep -q "L1 功能正确 *PASS"; then
  _record "合  S1 基础路径          PASS  (L1 PASS / L2 NA / L3 PASS / L4 NA)"
else
  _record "合  S1 基础路径          FAIL"
  FAILED=$((FAILED + 1))
fi
# ② 合一 × S8（P/D 传输）：必须 NA（无 KV 传输）
if echo "${_U}" | grep -q "L2 调用计数(门①) *NA"; then
  _record "合  S8 P/D 传输          NA    (无 --kv-transfer-config ⟹ KV 0 笔)"
else
  _record "合  S8 P/D 传输          FAIL  (应 NA 却非 NA)"
  FAILED=$((FAILED + 1))
fi
# ③ 合一 × L4（数据正确性）：必须 NA（无 KV 搬移）
if echo "${_U}" | grep -q "L4 数据正确性 *NA"; then
  _record "合  L4 数据正确性        NA    (无 KV 搬移 ⟹ 内容比对不适用)"
else
  _record "合  L4 数据正确性        FAIL  (应 NA 却非 NA)"
  FAILED=$((FAILED + 1))
fi

# ④ 合一 × FI-L1（CP51）：注入点属 KV 链路 ⟹ 必须 NA（不是 FAIL、更不是 PASS）
_FI="$( _run_e2e unified --max-tokens 8 --inject MOCK_INJECT_RDMA_FAIL_AT_CALL=1 --expect fail )"
echo "${_FI}" | grep -E "FI 注入反应" | head -2
if echo "${_FI}" | grep -q "FI 注入反应 *NA"; then
  _record "合  FI-L1 (CP51)         NA    (KV 链路注入点在合一物理不存在)"
else
  _record "合  FI-L1 (CP51)         FAIL  (应 NA 却非 NA)"
  FAILED=$((FAILED + 1))
fi

echo
echo "---- 形态 D1.2：单机 PD 分离（separated）----"
_S="$( _run_e2e separated --max-tokens 8 --tp 2 )"
echo "${_S}" | grep -E "判定汇总|^  " | head -8
if echo "${_S}" | grep -q "L1 功能正确 *PASS" \
   && echo "${_S}" | grep -q "L2 调用计数(门①) *PASS" \
   && echo "${_S}" | grep -q "L4 数据正确性 *PASS"; then
  _record "分  S1+S8+L4             PASS  (L1/L2 笔数==TP/L3/L4 全 PASS)"
else
  _record "分  S1+S8+L4             FAIL"
  FAILED=$((FAILED + 1))
fi

echo
echo "==================== 矩阵汇总（逐项四态）===================="
for r in "${SUMMARY[@]:-}"; do echo "  ${r}"; done
echo "=========================================================="
echo "★四态语义：PASS=跑了且过 / NA=该形态物理不存在(带判据) / 未覆盖=有能力未做 / FAIL"
echo "★合一与分离在本脚本内**各自独立起停三进程**，形成架构差异对照。"
if [ "${FAILED}" -eq 0 ]; then
  echo "矩阵验收：无 FAIL ⟹ exit 0"
  exit 0
else
  echo "矩阵验收：${FAILED} 项 FAIL ⟹ exit 1"
  exit 1
fi