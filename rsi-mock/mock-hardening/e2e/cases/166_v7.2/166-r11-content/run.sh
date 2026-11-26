#!/bin/bash
# R11 KV content consistency (load side): unreachability proof rounds.
# usage: bash run.sh [stock128|probe128b|win4096|chunk250|uniform]
set -uo pipefail
H=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../harness_r11" && pwd -P)}
case_=${1:-stock128}
E2E_W="$H" bash "$H/scripts/prepare_all.sh" || exit $?
run_one() {
  echo "== R11 case: $1 =="
  E2E_W="$H" bash "$H/run_e2e.sh" "$1" || return $?
}
case "$case_" in
  stock128)  run_one r11_stock128 ;;
  probe128b) run_one r11_probe128b ;;
  win4096)   run_one r11_win4096 ;;
  chunk250)  run_one r11_chunk64_250 ;;
  uniform)   run_one r11_uniform ;;
  *) echo "usage: $0 [stock128|probe128b|win4096|chunk250|uniform]"; exit 2 ;;
esac
