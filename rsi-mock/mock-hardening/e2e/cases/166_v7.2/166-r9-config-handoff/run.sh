#!/bin/bash
# 166-R9 config-handoff capacity ledger case.
#   bash run.sh [I1R|I2S|I3]     (default I2S: offload on, real HTTP, flat metrics)
#   * I1R  fully STOCK, capacity only (requests 500 from the unrelated slot-mapping OOB)
#   * I2S  offload on, 3x /v1/completions 200, flat metrics vs raw startup log
#   * I3   control: offload removed, identical capacity pair
# Paths derive from this file; override with E2E_W / VLLM_WS / MOCK_PKG / MODEL_DIR.
set -uo pipefail
H=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../harness_r9" && pwd -P)}
case_=${1:-I2S}
E2E_W="$H" bash "$H/scripts/prepare_all.sh" || exit $?
E2E_W="$H" bash "$H/run_e2e.sh" "$case_"
