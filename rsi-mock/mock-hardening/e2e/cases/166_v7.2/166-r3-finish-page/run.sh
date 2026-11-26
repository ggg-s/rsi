#!/bin/bash
# Re-run R3: trigger (380+4=384) and auxiliary control (380+5) in one server,
# then the positive control (384 prefill + 3) in a second server.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
H="$HERE/../harness"
export E2E_ROOT="${E2E_ROOT:-$H}"

export MOCK_NPU_MEM_GB=16 MAX_MODEL_LEN=2048 MAX_BATCHED=2048 MAX_SEQS=8
export KV_OFFLOAD_GB=2

bash "$H/scripts/prepare_all.sh"
bash "$H/scripts/run_group.sh" small r3_control r3
bash "$H/scripts/run_group.sh" r3p r3_prefill
echo "rerun streams: $H/logs/probe_group_small.jsonl  $H/logs/probe_group_r3p.jsonl"
