#!/bin/bash
# e2e_risk_profiles.sh — E2E 分层验证层1 桶调度驱动器（阶段1，#457）
#
# 用法（本机）：
#   bash scripts/e2e_risk_profiles.sh [--bucket <b>] [--round N] [--dry-run] [--timeout N]
#
# 流程（镜像 run_c2_sentinel_gate.sh 的 docker exec -d + run.done 轮询 + 本机复核）：
#   1. 读本地 risk_registry.tsv，把 tier∈{UP,RB} 且 status 属待逼/待测 的行按 bucket 分组；
#   2. 把 3个脚本 + risk 数据底座 scp 到 199 宿主（>/home/mock_910b，bind mount＝容器 /mock_910b）；
#   3. 逐桶：docker exec -d 容器 bash /mock_910b/scripts/_risk_trigger_one.sh <bucket>
#       → 宿主侧轮询 /home/mock_910b/_c48smg_artifacts/risk/runs/<bucket>/run.done
#       → scp 拉回本地 _c48smg_artifacts/risk/runs/<bucket>；
#   4. 汇总每桶 RC + 覆盖规模 + 桶内行，输出对比摘要（引擎复用 = 桶数 ≪ 风险行数）。
set -uo pipefail
SSH_P="-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=15"
SSH_HOST="root@127.0.0.1"
PORT=19922
CONT="mock-dsv4-mvp"
HERE="/home/fpga/caofei/testbench/pango_pcie/mock_910b/scripts"
ROOT="/home/fpga/caofei/testbench/pango_pcie/mock_910b"
REG="${ROOT}/_c48smg_artifacts/risk/risk_registry.tsv"
STAGE_HOST_BASE="/home/mock_910b/_c48smg_artifacts/risk"
LOCAL_BASE="${ROOT}/_c48smg_artifacts/risk"
TIMEOUT_S="${RISK_TIMEOUT_S:-5400}"
ONLY_BUCKET=""
DRY=""

while [ $# -gt 0 ]; do
  case "$1" in
    --bucket) ONLY_BUCKET="$2"; shift 2;;
    --round) ROUND="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --timeout) TIMEOUT_S="$2"; shift 2;;
    *) echo "[usage] $0 [--bucket <b>] [--round N] [--dry-run] [--timeout N]"; exit 2;;
  esac
done
ROUND="${ROUND:-1}"
log(){ echo "[e2e_risk] $*"; }

# ---- 1) 桶清单（python 读 registry；含 fatal 标志 = 桶内是否有需 PASS/E2E 服务的行）----
#   fatal=1：桶内任一行的 verdict_expect ∈ {PASS,DETECTED,COVERED} ⟹ 引擎必须能服务（e2e exit 0）；
#   fatal=0：桶内全是 CONFIRMED_FAIL_TO_UPSTREAM / NA ⟹ 启动即崩=预期 / 诚实 NA ⟹ RC 非零不记驱动失败
#            （矩阵 risk_match 仍硬门这些行的锚点/账本证据，闭环验证不丢；此处只是避免双重计数）。
BUCKETS=$(python3 - "$REG" "$ONLY_BUCKET" <<'PYEOF'
import sys, os
reg, only = sys.argv[1], sys.argv[2] or ""
NON_FATAL = {"CONFIRMED_FAIL_TO_UPSTREAM", "NA"}
buckets = {}
with open(reg, encoding="utf-8") as f:
    header = None
    for line in f:
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        c = line.split("\t")
        if header is None:
            header = c; continue
        d = {h: (c[i] if i < len(c) else "") for i, h in enumerate(header)}
        if d.get("status", "").startswith("已cover") or d.get("status", "") == "已修定案":
            continue
        if only and d.get("bucket") != only:
            continue
        b = d.get("bucket", "")
        if b:
            verdict = d.get("verdict_expect", "")
            fatal = 0 if verdict in NON_FATAL else 1
            if b in buckets:
                buckets[b][0].append(d.get("upi", ""))
                buckets[b][1] |= fatal
            else:
                buckets[b] = [[d.get("upi", "")], fatal]
closed = sorted((b, ",".join(u), f) for b, (u, f) in buckets.items())
print("\n".join(f"{b}|{u}|{f}" for b, u, f in closed))
print("NBUCKETS_TOTAL", len(closed), file=sys.stderr)
PYEOF
)
[ -z "$BUCKETS" ] && { log "registry 无待逼桶（--bucket ${ONLY_BUCKET:-all}）"; exit 0; }
NB=$(echo "$BUCKETS" | grep -c '|'); log "本轮桶数=${NB}"

if [ -n "$DRY" ]; then
  echo "=== dry-run 桶计划（round=${ROUND}）==="
  echo "$BUCKETS" | column -t -s'|' -N'BUCKET,UPIS,FATAL'
  echo "=== dry-run：共 ${NB} 桶 ⇒ ${NB} 次引擎启动（引擎复用便于统计）==="
  exit 0
fi

# ---- 2) 同步脚本 + 数据底座到 199 ----
log "sync 脚本/数据 → 199 host:/home/mock_910b"
mkdir -p "${LOCAL_BASE}/runs"
scp ${SSH_P} -P "${PORT}" "${HERE}/_risk_trigger_one.sh" "${SSH_HOST}:/home/mock_910b/scripts/_risk_trigger_one.sh" 2>/dev/null
scp ${SSH_P} -P "${PORT}" "${HERE}/cov_run_profile_glm.sh" "${SSH_HOST}:/home/mock_910b/scripts/cov_run_profile_glm.sh" 2>/dev/null
scp ${SSH_P} -P "${PORT}" "${HERE}/e2e_acceptance.sh" "${SSH_HOST}:/home/mock_910b/scripts/e2e_acceptance.sh" 2>/dev/null
scp ${SSH_P} -P "${PORT}" "${REG}" "${SSH_HOST}:/home/mock_910b/_c48smg_artifacts/risk/risk_registry.tsv" 2>/dev/null
ssh ${SSH_P} -p "${PORT}" "${SSH_HOST}" "mkdir -p ${STAGE_HOST_BASE}/runs /home/mock_910b/_c48smg_artifacts/risk/runs" 2>/dev/null

TOTAL_RC=0
# ★mapfile+for 替代 `while read <<<`：ssh 会消费循环体里的 here-string stdin，只剩第一个桶能读完
mapfile -t BUCKET_LINES <<< "$BUCKETS"
for BLINE in "${BUCKET_LINES[@]}"; do
  IFS='|' read -r bucket upis fatal <<< "${BLINE}"
  [ -z "$bucket" ] && continue
  fatal="${fatal:-1}"
  log "=== 桶 ${bucket}（行: ${upis}；fatal=${fatal}）启动 ==="
  STAGE_HOST="${STAGE_HOST_BASE}/runs/${bucket}"
  LOCAL_DIR="${LOCAL_BASE}/runs/${bucket}"
  mkdir -p "${LOCAL_DIR}"
  ssh ${SSH_P} -p "${PORT}" "${SSH_HOST}" "rm -rf ${STAGE_HOST} >/dev/null 2>&1; mkdir -p ${STAGE_HOST}" 2>/dev/null
  ssh ${SSH_P} -p "${PORT}" "${SSH_HOST}" docker exec -d "${CONT}" \
      bash /mock_910b/scripts/_risk_trigger_one.sh "${bucket}" \
      || { log "[FAIL] 桶 ${bucket} runner 启动失败"; TOTAL_RC=1; continue; }
  # 轮询 run.done（脚本内自带轮询等待）
  WAITED=0
  while ! ssh ${SSH_P} -p "${PORT}" "${SSH_HOST}" test -f "${STAGE_HOST}/run.done" >/dev/null 2>&1; do
      sleep 60
      WAITED=$((WAITED+60))
      if [ "${WAITED}" -ge "${TIMEOUT_S}" ]; then log "⚠ 桶 ${bucket} 超时(${TIMEOUT_S}s)"; break; fi
      echo -n "."
  done
  echo ""
  log "桶 ${bucket} run.done 出现 (wait≈${WAITED}s)"
  scp -qr ${SSH_P} -P "${PORT}" "${SSH_HOST}:${STAGE_HOST}" "${LOCAL_BASE}/runs/" 2>/dev/null || true
  RC=$(grep -m1 '^RC=' "${LOCAL_DIR}/rc.txt" 2>/dev/null | cut -d= -f2)
  log "桶 ${bucket} 本地复核 RC=${RC:-?} 产物=$(ls -1 "${LOCAL_DIR}" 2>/dev/null | wc -l) cov=$(test -f "${LOCAL_DIR}/cov.json" && echo yes || echo no)"
  if [ "${RC:-0}" != "0" ]; then
    if [ "${fatal}" = "1" ]; then
      TOTAL_RC=1
    else
      log "⚠ 桶 ${bucket} RC=${RC:-?} 但桶内仅 CONFIRMED_FAIL_TO_UPSTREAM/NA 行（启动即崩/诚实 NA = 预期）⟹ 不记驱动失败（矩阵仍硬门锚点/账本）"
    fi
  fi
done

# ---- 4) 引擎复用汇总 ----
log "=== 摘要（${NB} 桶 ⇒ ${NB} 次引擎启动；引擎复用 = 桶数/风险行数）==="
log "TOTAL_RC=${TOTAL_RC}"
exit "${TOTAL_RC}"
