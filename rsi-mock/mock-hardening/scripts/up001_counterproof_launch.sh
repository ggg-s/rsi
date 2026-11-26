#!/usr/bin/env bash
# UP-001 反证 E2E 运行器（容器内）：production 档 + 超长 prompt 跨真实 DSV4 阈值 MML/4=65536。
# 用法：bash /mock_910b/scripts/up001_counterproof_launch.sh <repeat> <max_tokens>
# 输出落到 /tmp/up001_cp.log，末行 EXIT=<rc>。
set -u
REPEAT="${1:-3200}"
MT="${2:-8}"
cd /mock_910b || exit 1
export MOCK_PROFILE_HUGE_REPEAT="${REPEAT}"
{
  MOCK_PROFILE_HUGE_REPEAT="${REPEAT}" bash scripts/e2e_acceptance.sh --profile production --max-tokens "${MT}"
  echo "EXIT=$?"
} > /tmp/up001_cp.log 2>&1
