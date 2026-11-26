#!/bin/bash
# Re-run R2: control (page already full at first scan) then trigger (partial page
# skipped when it reaches the boundary during decode).  One fresh server.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
H="$HERE/../harness"
export E2E_ROOT="${E2E_ROOT:-$H}"

export MOCK_NPU_MEM_GB=16 MAX_MODEL_LEN=2048 MAX_BATCHED=2048 MAX_SEQS=8
export KV_OFFLOAD_GB=2

bash "$H/scripts/prepare_all.sh"
bash "$H/scripts/run_group.sh" small r2_control r2
echo "rerun streams: $H/logs/probe_group_small.jsonl  $H/logs/case_r2_control.jsonl  $H/logs/case_r2.jsonl"
