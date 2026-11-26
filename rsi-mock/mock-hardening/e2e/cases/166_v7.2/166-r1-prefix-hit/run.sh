#!/bin/bash
# Re-run R1 in two forms:
#   prod      production 6-group geometry, no injection -> expect hit=0 / 200
#   injected  config_substitute=E2E_FORCE_HIT=4096, stock consumer -> expect 500
#             + IndexError; the ratio-aware consumer control expects 200
# Usage: run.sh [prod|injected|all]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
H="$HERE/../harness"
export E2E_ROOT="${E2E_ROOT:-$H}"
WHICH="${1:-all}"

bash "$H/scripts/prepare_all.sh"

if [ "$WHICH" = "prod" ] || [ "$WHICH" = "all" ]; then
  # A=8192 + three 8192-token eviction fillers + B=9216 (A's prefix + 1024
  # novel tokens).  This is the strongest construction: it still yields
  # real CPU hit=0 because the GPU takes all complete G1 pages.
  export MOCK_NPU_MEM_GB=16 MAX_MODEL_LEN=12288 MAX_BATCHED=8192 MAX_SEQS=8
  export KV_OFFLOAD_GB=2 FILLERS=3 A_LEN=8192 FILLER_LEN=8192 B_EXTRA=1024
  unset E2E_FORCE_HIT E2E_CONSUMER_RATIOAWARE
  bash "$H/scripts/run_group.sh" r1p r1_control r1_ext
fi

if [ "$WHICH" = "injected" ] || [ "$WHICH" = "all" ]; then
  # A=4096, B=A's prefix + 5120 new = 9216; inject a positive CPU hit of 4096
  # tokens on B (the producer is substituted, the consumer stays stock).
  export MOCK_NPU_MEM_GB=16 MAX_MODEL_LEN=12288 MAX_BATCHED=8192 MAX_SEQS=8
  export KV_OFFLOAD_GB=2 FILLERS=0 A_LEN=4096 B_EXTRA=5120
  export E2E_FORCE_HIT=4096
  unset E2E_CONSUMER_RATIOAWARE
  TAG=r1s4 bash "$H/scripts/run_case.sh" r1_ext
  export E2E_CONSUMER_RATIOAWARE=1
  TAG=r1c4 bash "$H/scripts/run_case.sh" r1_ext
fi

echo "prod streams:     $H/logs/probe_group_r1p.jsonl"
echo "injected streams: $H/logs/probe_r1s4.jsonl  $H/logs/probe_r1c4.jsonl"
