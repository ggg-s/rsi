#!/bin/bash
# FI 故障注入验收（P1 / doc42 §5）—— 在**真三进程部署**下验 FI-L1/L2/L3。
#
# ## 为什么需要（doc42 §5 的缺口）
#
#   故障注入**只在进程内（pytest）验过**，**从未在真 P/D 三进程部署下验过** ——
#   "注入故障 ⟹ 真推理进程的恢复/反应代码跑 ⟹ 可观测结果"这条**完整链**没跑过。
#   本脚本用 `e2e_acceptance.sh --inject ... --expect fail` 逐条跑，汇总四态。
#
# ## 判据（FI 与普通 E2E 不同 —— 见 `50-11` §FI 判据修正）
#
#   **不是**"HTTP 请求失败"，而是"**注入 ⟹ 真源码按自己逻辑反应**"：
#   日志里出现**注入触发**（`第 N 次调用 X 注入故障`）+ **真源码反应**痕迹
#   （`transfer failed`/`RuntimeError`/`HCCL_CHECK`/`out of memory` ...）。
#   ★实测：CP51 注入后真源码 `mooncake_hybrid_connector.py:707→712` 记 ERROR 并 raise，
#   但 D 端回退**重算**（真 vllm 行为）⟹ HTTP 仍 200。故不能按"请求失败"判。
#
# ## 用法（容器内）
#
#   bash /mock_910b/scripts/fi_acceptance.sh            # 跑全部已确认可达的注入
#   bash /mock_910b/scripts/fi_acceptance.sh CP51 CP55  # 只跑指定项
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E2E="${HERE}/e2e_acceptance.sh"

# 注入用例表：`标签|env 赋值|期望|说明`
# ★"期望"统一为 fail（= 期望真源码反应），判据见上（脚本内按日志判，不看 HTTP）。
#
# ★★CP53 的 `AFTER` 必须为 **0**（2026-09-22 真部署实测修正）：
#   `_AFTER=N` 语义 = "第 N 次**之后**的每次传输都返 -2"（持续断线态），
#   判据是 `_fault_conn_ticks > N`。而 **每个 TP worker 是独立进程**且本负载下
#   每进程**只做 1 次传输** ⟹ `N=1` 时首传 ticks=1 **不 > 1** ⟹ **永不触发**
#   （实测 CP53 报"未触发"）。正确参数 = `AFTER=0`（"链路从一开始就断"），
#   首传即命中 ⟹ 与 CP51 同样触发 2 次（每 worker 1 次）。
#   ★这是**测试参数**修正（断线本就该从第 1 次就断），**非** mock 缺陷。
#
# ★★CP54（2026-09-22 修正：**改为真跑**，此前误标 skip）：
#   初版据"`grep offload scripts/start_*.sh` 无命中"判"KV-offload 路径未启用
#   ⟹ 结构性不可达"，**该判断是错的**（主代理 grep 疏漏）：
#   真部署的 `--kv-transfer-config` 是 `MultiConnector`，**第二个连接器就是
#   `SimpleCPUOffloadConnector`**（`start_prefiller.sh:55` / `start_decoder.sh:55`，
#   `cpu_bytes_to_use=10GiB`）；d.log 实测：
#   `AscendSimpleCPUOffloadConnector: swapped CUDA worker for NPU worker (per_rank=5.00 GB)`
#   + `SimpleCPUOffloadNPUWorker: 43 unique NPU KV tensors, allocating 6642 CPU blocks`
#   ⟹ **offload 路径确实在跑**，`NPUDmaCopyBackend`（`copy_backend.py:24`）已构造。
#   ⟹ 是否触发只取决于**本负载有没有发生一次 offload 换出**（那是调用
#   `FakeEvent.query/wait` 的前提）⟹ **必须真跑判定**，不得先验地标 skip。
declare -a CASES=(
  "CP51|MOCK_INJECT_RDMA_FAIL_AT_CALL=1|fail|RDMA 传输失败（ver1：返 -1）"
  "CP53|MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER=0|fail|Mooncake 断线（持续返 -2）"
  "CP55|MOCK_INJECT_SILENT_MISALIGN=1|fail|KV 静默错位（地址非块边界）→ CV4b"
  "CP56|MOCK_INJECT_PARTIAL_WRITE=1|fail|KV 部分写（后半未写）→ CV1 短搬"
  "CP54|MOCK_INJECT_EVENT_EARLY=1|fail|事件提前完成 → CV3 时序（offload 路径已启用）"
)

# 参数过滤
declare -a WANT=("$@")

echo "==================== FI 故障注入验收（真三进程）===================="
declare -a SUMMARY=()
FAILED=0

for c in "${CASES[@]}"; do
  IFS='|' read -r tag env eq desc <<< "${c}"
  if [ "${#WANT[@]}" -gt 0 ]; then
    hit=0
    for w in "${WANT[@]}"; do [ "${w}" = "${tag}" ] && hit=1; done
    [ "${hit}" = "0" ] && continue
  fi
  echo
  echo "----------------------------------------------------------------"
  echo ">>> ${tag}：${desc}  （${env}）"
  echo "----------------------------------------------------------------"
  # ★`skip` = 该注入点在**当前部署结构性不可达**（见 CASES 注释）⟹ 显式标
  #   SKIP 并**不计 FAIL**，同时**也不计 PASS**（对齐 SR19/SR10：不得静默计入）。
  if [ "${eq}" = "skip" ]; then
    SUMMARY+=("${tag} SKIP ${desc}")
    echo "[SKIP] 该注入点在当前部署结构性不可达（如 KV-offload 路径未启用）⟹ 标未覆盖"
    continue
  fi
  # ★★套件级残留清理（2026-09-22 实测补）——**为什么需要**：
  #   E2E 的 teardown 杀自己的进程树（`OWNED_PIDS`），但 **vllm worker 子进程
  #   可能重新挂到 PID 1**（re-parent）+ mock 的 KV 收发线程持有 KV 端口
  #   ⟹ **上一个用例的残留在下一个用例 `--inject` 启动时占住端口** ⟹ E2E 预检
  #   直接判"端口冲突"并 abort ⟹ 该用例根本没跑（实测 CP53/CP55 报此）。
  #   ⟹ 本套件在每个用例**起进程前**先清一次残渣 + **等端口真正释放**。
  #   ★安全边界：`pkill -f` 只匹配 `/mock_910b` 路径（不动生产/其它实例，
  #     对齐 CLAUDE.md「仅清理 /mock_910b 的实例」）。
  #   ★★实测加强（2026-09-22）：只 `pkill` + 看端口**不够** —— vllm worker
  #   收到 TERM 后要**若干秒**才真正退出（期间端口仍 LISTEN）；且可能**边退边
  #   fork** ⟹ 必须 ① 先 TERM、② **等进程真的消失**、③ 再 KILL 兜底、④ 最后
  #   等端口释放。三轮制，避免"下一个用例预检撞上还没死透的残留"。
  _cleanup_residue() {
    local i
    for i in 1 2 3; do
      pkill -f "mock_910b/vllm_ascend_src/examples" 2>/dev/null || true
      pkill -f "/mock_910b/fake_weights" 2>/dev/null || true
      # 等"匹配进程"真的消失（最多 ~20s/轮）
      local j
      for j in $(seq 1 10); do
        if ! pgrep -f "mock_910b/vllm_ascend_src/examples" >/dev/null 2>&1 \
           && ! pgrep -f "/mock_910b/fake_weights" >/dev/null 2>&1; then
          break
        fi
        sleep 2
      done
      # 仍活着 ⟹ 升 KILL（只对匹配 /mock_910b 的进程名，安全）
      if pgrep -f "mock_910b/vllm_ascend_src/examples" >/dev/null 2>&1; then
        pkill -9 -f "mock_910b/vllm_ascend_src/examples" 2>/dev/null || true
      fi
      if pgrep -f "/mock_910b/fake_weights" >/dev/null 2>&1; then
        pkill -9 -f "/mock_910b/fake_weights" 2>/dev/null || true
      fi
      # 端口也全释放了 ⟹ 收工
      if ! ss -tln 2>/dev/null | grep -qE ":(${P_PORT:-19200}|${D_PORT:-19201}|${PROXY_PORT:-19202}|${KV_P_PORT:-14001}|${KV_D_PORT:-13000})\b"; then
        return 0
      fi
      sleep 2
    done
    return 0
  }
  # ★★用例级**重试**（2026-09-22 实测补）：即便清了残渣，**上一个用例刚退出
  #   的 worker 仍可能在数秒内处于"将死未死"**（端口短暂 LISTEN）⟹ E2E 预检
  #   会**偶发**撞上 ⟹ 该用例 abort（实测 CP53/CP55）。故：命中"端口冲突"
  #   时**再清一次 + 退避重试**，最多 3 次（每次之间多等一点）。
  OUT=""
  _attempt=1
  while [ "${_attempt}" -le 3 ]; do
    _cleanup_residue
    OUT="$(bash "${E2E}" --mode separated --max-tokens 8 --tp 2 \
            --inject "${env}" --expect fail 2>&1)"
    if echo "${OUT}" | grep -q "端口 .* 已被占用"; then
      echo "[重试] 第 ${_attempt} 次撞到端口残留 ⟹ 清残渣 + 退避后重跑"
      sleep 8
      _attempt=$((_attempt + 1))
      continue
    fi
    break
  done
  echo "${OUT}" | grep -E "注入|FI 注入反应|判定汇总|^  " | head -20
  # 用例跑完后**再清一次**（防残留污染下一个用例）
  _cleanup_residue
  if echo "${OUT}" | grep -q "FI 注入反应 *PASS"; then
    SUMMARY+=("${tag} PASS ${desc}")
  elif echo "${OUT}" | grep -q "FI 注入反应 *NA"; then
    SUMMARY+=("${tag} NA   ${desc}")
  else
    SUMMARY+=("${tag} FAIL ${desc}")
    FAILED=$((FAILED + 1))
  fi
done

echo
echo "==================== FI 汇总（逐项）===================="
for r in "${SUMMARY[@]:-}"; do echo "  ${r}"; done
echo "======================================================"
if [ "${FAILED}" -eq 0 ]; then
  echo "FI 验收：无 FAIL（NA=注入被上层静默消化；SKIP=当前部署不可达，均显式标注不计 PASS）⟹ exit 0"
  exit 0
else
  echo "FI 验收：${FAILED} 项 FAIL ⟹ exit 1"
  exit 1
fi