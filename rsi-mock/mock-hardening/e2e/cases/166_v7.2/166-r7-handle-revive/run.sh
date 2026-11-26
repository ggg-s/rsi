#!/bin/bash
# R7 completion-after-free (same run as R5): constructed trigger / control.
# usage: bash run.sh [force|control|all]
set -uo pipefail
H=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../harness_r57" && pwd -P)}
case_=${1:-control}
E2E_W="$H" bash "$H/scripts/prepare_all.sh" || exit $?
run_one() {
  echo "== R7 case: $1 =="
  E2E_W="$H" bash "$H/run_e2e.sh" "$1" || return $?
}
case "$case_" in
  force)   run_one r5_delay ;;
  control) run_one r5_ctrl ;;
  all)
    run_one r5_delay || exit $?
    run_one r5_ctrl  || exit $?
    ;;
  *) echo "usage: $0 [force|control|all]"; exit 2 ;;
esac
