#!/usr/bin/env bash
# Reproduce the three REFUTED guards (R6/R8/R10) on 166.
#
# It calls ONLY the already-published audit scripts through the audit's existing
# run_in_image.sh invocation (the same inner step sync_v71_run.sh performs after
# syncing /root/blind_v7/rsi-mock).  Script bodies are NOT modified.  No vllm
# server is started/stopped; run_in_image.sh spins a short-lived --rm container.
#
# Usage: bash e2e/cases/166_v7.2/refuted-guards/run.sh
# Overrides: JUMP, TARGET, PKG
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVID="$HERE/evidence"
JUMP="${JUMP:-root@127.0.0.1:19922}"
TARGET="${TARGET:-root@192.168.7.185}"
PKG="${PKG:-/root/blind_v7/rsi-mock}"
SSH_OPTS=(-J "$JUMP" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
          -o LogLevel=ERROR -o BatchMode=yes)
mkdir -p "$EVID"

run_py() {  # $1 = path under /pkg ; $2 = evidence file
  local rel="$1" out="$2"
  echo ">>> $rel"
  ssh "${SSH_OPTS[@]}" "$TARGET" \
    "cd /root/blind_v7 && PKG=$PKG bash $PKG/mock-hardening/scripts/run_in_image.sh python3 /pkg/$rel" \
    | tee "$EVID/$out"
  echo "    rc=${PIPESTATUS[0]} -> $EVID/$out"
}

# R8: event table vs in-flight pin table end values.
run_py work/results/regression/concurrent_two_requests.py guard_r8.txt

# R10: preempt flush refs 2->1->0, ledger 2, not a leak.
run_py work/results/regression/store_preempt_flush_ok.py guard_r10.txt

# R6 companion cited by the 166 report row (its own verdict is M45, see README).
run_py work/results/regression/handle_after_flush.py guard_r6_handle_after_flush.txt

# R6 real isolation witness: OWNERSHIP section of the existing stage5_gate.py.
run_py work/stage5_gate.py stage5_gate_full.txt

{
  echo "# R6 guard evidence — OWNERSHIP probe (verbatim excerpt, existing stage5_gate.py)"
  echo "# producer: ssh -J $JUMP $TARGET"
  echo "#   'cd /root/blind_v7 && PKG=$PKG bash $PKG/mock-hardening/scripts/run_in_image.sh python3 /pkg/work/stage5_gate.py'"
  echo "# Expected-for-R6 GREEN = assert_only(owned) PASS AND sensitivity control RED."
  awk '/<<<FILE:OWNERSHIP>>>/{p=1} p{print} /<<<END:OWNERSHIP>>>/{p=0}' \
    "$EVID/stage5_gate_full.txt"
} > "$EVID/guard_r6.txt"
echo ">>> R6 -> $EVID/guard_r6.txt (assert_only PASS + sensitivity RED expected)"
