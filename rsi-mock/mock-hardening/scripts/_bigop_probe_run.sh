#!/bin/bash
# 任务 #407 取证：CPU 大算子记账探针 × 容器真实 E2E（regress 档，不缩放参数）
# 用途：抓"真机归 NPU、mock 却落 CPU 真算"的裸 torch 大算子漏网点。
# 用法：bash scripts/_bigop_probe_run.sh [MIN_NUMEL] [PROFILE]
#   MIN_NUMEL 默认 1000（降到能抓 8-token 前向 Linear 输出 ≈32K 元素）；
#   PROFILE 默认 regress（可传 production 抓更大负载）。
set -uo pipefail
cd /mock_910b || exit 99
LEDGER=/mock_910b/_bigop_ledger.jsonl
rm -f "${LEDGER}"
env MOCK_BIGOP_CPU_PROBE=1 \
    MOCK_BIGOP_CPU_PROBE_MIN_NUMEL="${1:-1000}" \
    MOCK_BIGOP_CPU_PROBE_LEDGER="${LEDGER}" \
    bash scripts/e2e_acceptance.sh --profile "${2:-regress}" > /mock_910b/_bigop_run.txt 2>&1
echo "e2e_rc=$?"
echo "=== 探针账本统计（按 op 聚集） ==="
if [ -f "${LEDGER}" ]; then
    python3 - "${LEDGER}" <<'PY'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
agg = collections.Counter()
by_op = collections.defaultdict(list)
for r in rows:
    agg[(r["op"], tuple(r["out_shape"][:6] if r["out_shape"] else ()))] += 1
    by_op[r["op"]].append((r["out_shape"], r["mbytes"], r["stack"]))
print(f"总记账事件: {len(rows)}")
for op in sorted(by_op):
    lst = by_op[op]
    shapes = set(str(tuple(s[:4]) if s else ()) for s, _, _ in lst)
    print(f"\n[{op}] 次数={len(lst)} 去重shape前缀={len(shapes)}")
    for s, mb, st in lst[:6]:
        print(f"    shape_prefix={s[:4] if s else None} MB={mb} 栈={st[:3]}")
PY
else
    echo "无账本文件（探针未触发）"
fi
echo "=== 判定汇总 ==="
grep -E "判定汇总|PASS|FAIL|NA|EXIT" /mock_910b/_bigop_run.txt | tail -15
