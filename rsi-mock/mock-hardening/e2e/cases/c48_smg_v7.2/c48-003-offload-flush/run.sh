#!/bin/bash
# C48-003: SimpleCPUOffload preempt-flush window (199 only).
# usage: bash run.sh [control|trigger]
#   control = fast copies (no hold) -> no overlap
#   trigger = hold copies until the next flush -> flush returns with copies in flight
set -uo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
case_=${1:-control}
case "$case_" in
  control)
    RUN_TAG=glm_offload_fast R57_HOLD_UNTIL_FLUSH=0 R57_DELAY_S=0 \
      bash "$D/scripts/run_003.sh" glm_offload_fast ;;
  trigger)
    RUN_TAG=glm_hold R57_HOLD_UNTIL_FLUSH=1 R57_DELAY_S=0 \
      bash "$D/scripts/run_003.sh" glm_offload ;;
  *) echo "usage: $0 [control|trigger]"; exit 2 ;;
esac
