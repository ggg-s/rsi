#!/bin/bash
# check_risk_gate.sh — 一键门：E2E 分层验证闭环（阶段4，#459）
#
# 步骤（可 --skip / --only 选择）：
#   lint    数据门：gen_risk_registry --lint（registry/manifest 数据质量）
#   pytest  零回归：全量 mock_packages/tests/（本机）
#   layer1  层1 桶调度真跑：e2e_risk_profiles.sh --round N（容器，引擎复用）
#   layer2  层2 客户 bench：bench_mock.sh --bench <P2a组> --cov（容器）
#   matrix  矩阵 + 反证：risk_match --strict 出 risk_matrix.tsv + --poison UP-001/UP-005
#   report  round_<N>_report.md 汇总 + 归档 risk/ 下
#
# 用法：
#   bash scripts/check_risk_gate.sh --round 1                # 全链
#   bash scripts/check_risk_gate.sh --only matrix            # 只看矩阵
#   bash scripts/check_risk_gate.sh --skip layer1,layer2     # 跳过容器真跑
#   bash scripts/check_risk_gate.sh --dry-run                # 只打印步骤计划
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE="${ROOT}/scripts"
RISK="${ROOT}/_c48smg_artifacts/risk"
ROUND="${ROUND:-1}"
ONLY=""
SKIP=""
DRY=""
P2A_BENCH="${P2A_BENCH:-GSM8K,HumanEval,MMLU-Pro,ARC-C,HellaSwag}"

while [ $# -gt 0 ]; do
  case "$1" in
    --round) ROUND="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --skip) SKIP="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "[usage] $0 [--round N] [--only <step>] [--skip lint,pytest,layer1,layer2,matrix,report] [--dry-run]"; exit 2;;
  esac
done

log(){ echo "[gate] $*"; }

run_step(){  # run_step <name> <command...>
  local name="$1"; shift
  [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && return 0
  case ",${SKIP}," in *",${name},"*) log "SKIP ${name}"; return 0;; esac
  if [ -n "$DRY" ]; then log "DRY  ${name}: $*"; return 0; fi
  log "=== ${name} 开始 ==="
  "$@" || return 1
  log "=== ${name} 通过 ==="
}

RC=0

# ---- lint：数据门 ----
run_step lint python3 "${HERE}/gen_risk_registry.py" --lint --registry "${RISK}/risk_registry.tsv" \
  || RC=1

# ---- pytest：零回归 ----
run_step pytest python3 -m pytest "${ROOT}/mock_packages/tests/" -q \
  || RC=1

# ---- layer1：层1 桶调度真跑（容器） ----
run_step layer1 bash "${HERE}/e2e_risk_profiles.sh" --round "${ROUND}" \
  || RC=1

# ---- layer2：层2 客户 bench（容器） ----
run_step layer2 bash "${HERE}/bench_mock.sh" --bench "${P2A_BENCH}" --cov \
  || RC=1

# ---- matrix：矩阵 + 反证 ----
run_matrix_block() {
  python3 "${HERE}/risk_match.py" \
    --registry "${RISK}/risk_registry.tsv" \
    --runs-dir "${RISK}/runs" \
    --candidates "${ROOT}/_c48smg_artifacts/map/candidates.tsv" \
    --sentinel "${HERE}/sentinel_lines.tsv" \
    --out "${RISK}/risk_matrix.tsv" \
    --strict || return 1
  for upi in UP-001 UP-005; do
    python3 "${HERE}/risk_match.py" \
      --registry "${RISK}/risk_registry.tsv" \
      --runs-dir "${RISK}/runs" \
      --poison "${upi}" \
      --out "/tmp/risk_match_poison_${upi}.tsv" || return 1
  done
}
run_step matrix run_matrix_block || RC=1

# ---- report：round 报告 + 归档 ----
if [ -z "$ONLY" ] || [ "$ONLY" = "report" ]; then
  if [ -n "$DRY" ]; then
    log "DRY  report: 生成 ${RISK}/round_${ROUND}_report.md"
  else
    python3 - "${RISK}/risk_matrix.tsv" "${RISK}/round_${ROUND}_report.md" "${ROUND}" <<'PY' || RC=1
import sys, collections
mx, out, rnd = sys.argv[1], sys.argv[2], sys.argv[3]
if not __import__("os").path.exists(mx):
    print("[gate] 无 risk_matrix.tsv，report 跳过"); raise SystemExit(1)
rows = []
with open(mx, encoding="utf-8") as f:
    header = None
    for line in f:
        line = line.rstrip("\n")
        if not line: continue
        c = line.split("\t")
        if header is None: header = c; continue
        rows.append(dict(zip(header, c)))
cnt = collections.Counter(r.get("gate", "") for r in rows)
fails = [r for r in rows if r.get("gate") == "FAIL"]
lines = [f"# Round {rnd} 风险×覆盖闭环报告", "",
         f"- 生成: 2026-10-23 **（risk_match --strict 快照）**",
         f"- 矩阵: {mx}",
         f"- 统计: PASS={cnt.get('PASS',0)} / FAIL={cnt.get('FAIL',0)} / NA={cnt.get('NA',0)} / 合计={len(rows)}", ""]
if fails:
    lines.append("## FAIL（该逼未闭环）"); lines.append("")
    for r in fails:
        lines.append(f"- **{r['upi']}** ({r['bucket']} / evid={r['evid_expect']} / verdict={r['verdict_expect']}): {r['note'][:120]}")
    lines.append("")
lines.append("## PASS（本轮闭环达成）"); lines.append("")
for r in rows:
    if r.get("gate") == "PASS":
        lines.append(f"- {r['upi']} ({r['bucket']}): {r.get('note','')[:100]}")
lines.append("")
lines.append("## NA（诚实记账不判）"); lines.append("")
for r in rows:
    if r.get("gate") == "NA":
        lines.append(f"- {r['upi']}: {r.get('note','')[:80]}")
lines.append("")
lines.append("## 下轮建议")
lines.append("- 对照 FAIL 行的 note：未达锚点 ⟹ 调整触发形态（scale_mode/EXTRA_ENVS/新开关）；"
             "账本未满足 ⟹ 换负载逼对应执行链；")
lines.append("- 新一轮桶跑后重跑 `build_candidates.py --fresh` 刷新 PUSH→COVERED 翻转仪表盘。")
open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(f"[gate] report 已写 {out}（{len(rows)} 行）")
PY
  fi
fi

log "=== 门结束 RC=${RC} ==="
exit "${RC}"
