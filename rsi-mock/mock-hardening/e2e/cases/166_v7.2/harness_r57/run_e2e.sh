#!/bin/bash
# Host-side (166) orchestrator for R5/R7 E2E cases.
#
#   bash run_e2e.sh <case> [more cases...]
#   bash run_e2e.sh all
#
# Every case = fresh CPU-only container + fresh engine + one driver run.
# Writes only under this harness directory (override with E2E_W).
set -uo pipefail
W=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)}
NAME=${NAME:-e2e_w2_srv}
PORT=18731
export NAME PORT

stop_srv() {
  docker stop -t 20 "$NAME" >/dev/null 2>&1 || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
}

run_case() {
  local tag=$1; shift
  export TAG="$tag"
  echo "================ CASE $tag ================"
  mkdir -p "$W/logs"
  : > "$W/logs/r57.jsonl"
  : > "$W/logs/driver.jsonl"
  rm -f "$W/logs/store_launched.flag"
  stop_srv
  for kv in "$@"; do export "$kv"; done
  bash "$W/scripts/start_server.sh"
  bash "$W/scripts/wait_ready.sh" || { echo "SERVER FAILED $tag"; stop_srv; return 1; }
  local t0=$(date +%s)
  docker exec "$NAME" env PORT="$PORT" OUT=/work/logs/driver.jsonl TAG="$tag" \
    PROMPT_LENS="${PROMPT_LENS:-auto}" MAXTOK="${MAXTOK:-8}" \
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-1152}" MAX_BATCHED="${MAX_BATCHED:-8192}" \
    RESET_EVERY_S="${RESET_EVERY_S:-0}" RESET_ON_STORE="${RESET_ON_STORE:-0}" \
    RESET_DELAY_S="${RESET_DELAY_S:-2}" PLAN_K="${PLAN_K:-0}" \
    PLAN_MAX_PROMPT="${PLAN_MAX_PROMPT:-224}" PLAN_PROMPT="${PLAN_PROMPT:-0}" \
    PLAN="${PLAN:-0}" \
    RESET_AT_S="${RESET_AT_S:-0}" STAGGER_MS="${STAGGER_MS:-0}" \
    python3 /work/cases/driver_r57.py "${MODE:-pair}"
  echo "driver elapsed $(( $(date +%s) - t0 ))s"
  # Snapshot probe/driver logs IMMEDIATELY (a following case truncates the
  # live files before the drain copy below would run).
  cp "$W/logs/r57.jsonl" "$W/logs/${tag}.r57.jsonl" 2>/dev/null
  cp "$W/logs/driver.jsonl" "$W/logs/${tag}.driver.jsonl" 2>/dev/null
  # give deferred stores time to drain (delay + margin)
  sleep "${DRAIN_S:-30}"
  cp "$W/logs/r57.jsonl" "$W/logs/${tag}.r57.jsonl" 2>/dev/null
  cp "$W/logs/driver.jsonl" "$W/logs/${tag}.driver.jsonl" 2>/dev/null
  cp "$W/logs/${tag}.log" "$W/logs/${tag}.serve.log" 2>/dev/null
  stop_srv
  echo "--- $tag summary ---"
  grep -c '"kind": "flush_enter"' "$W/logs/${tag}.r57.jsonl" 2>/dev/null | sed 's/^/flush_enter=/'
  grep -c '"kind": "copy_done"' "$W/logs/${tag}.r57.jsonl" 2>/dev/null | sed 's/^/copy_done=/'
  grep -c '"kind": "process_store_event"' "$W/logs/${tag}.r57.jsonl" 2>/dev/null | sed 's/^/store_completion=/'
  grep -c '"kind": "preempt"' "$W/logs/${tag}.r57.jsonl" 2>/dev/null | sed 's/^/preempt=/'
  echo "============================================"
}

case_knobs() {
  # Pool = 984 pool-blocks (KV_CACHE_BYTES=800000000, max-model-len 1024).
  # Measured: a 222-token request occupies ~79-139 of the 984 pool blocks;
  # 30 concurrent requests => ~11-12 resident, rest waiting.
  # MAXTOK=30 keeps the decode phase alive for ~30 steps (prompt 222 + 30 =
  # 252 < 255 => stays below the known mock slot-mapping IndexError bound),
  # so the resident requests keep asking for new g4/g5 blocks and the pool
  # cannot be refilled by finished requests => scheduler must _preempt_request.
  # With MAXTOK=6 requests finished too fast (blocks were recycled before the
  # pool ever stalled, measured: 0 preemptions).
  # config_substitute: the stock DSV4 fake config has sliding_window=128, so
  # every decode step frees window-external blocks and the pool never stalls
  # (measured: Running 7->22, usage 97-99%, 0 preemptions).  Overriding the
  # window to 1024 (= max_model_len, > prompt+max_tokens=252) keeps the whole
  # sequence resident so the pool can actually run dry.
  local COMMON="MOCK_NPU_MEM_GB=4.0 MAX_MODEL_LEN=1024 KV_CACHE_BYTES=600000000 KV_OFFLOAD_GB=8 MAX_BATCHED=8192 MAX_SEQS=32 HF_OVERRIDES={\"sliding_window\":1024}"
  local LENS="PROMPT_LENS=222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222,222 MAXTOK=30 PLAN=0"
  # R57_FORCE_FLUSH_AT=6: INSTRUMENTED-CONSTRUCTED preemption trigger.  Stock
  # Scheduler._preempt_request was never reached (see ITERATIONS 12-13: with
  # the DSV4 hybrid/SWA geometry the pool reaches a sliding-window steady
  # state - Running 15, usage 83.4%, free 122 constant, allocate_slots
  # failures only on the *waiting* path which vllm does not preempt on).
  # The probe therefore flips the stock metadata.need_flush once, after 6
  # store events have been prepared; worker.handle_preemptions ->
  # _flush_and_sync_all -> clear() stays stock.
  local FORCE="R57_FORCE_FLUSH_AT=6"
  case "$1" in
    calib|pilot)
      echo "$COMMON R57_DELAY_S=0 DRAIN_S=2 MODE=pair PROMPT_LENS=auto MAXTOK=2 RESET_AT_S=0" ;;
    r5_stock)
      # Unmodified schedule path: no forced flush, no copy gating.
      echo "$COMMON $LENS R57_DIGEST=1 R57_MARK_ON_REUSE=1 R57_DIGEST_CAP=2 DRAIN_S=20 MODE=pair RESET_AT_S=0" ;;
    r5_delay)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=2 R57_BLOCK_UNTIL_FLUSH=1 R57_DIGEST=1 R57_MARK_ON_REUSE=1 R57_DIGEST_CAP=2 DRAIN_S=20 MODE=pair RESET_AT_S=0" ;;
    r5_ctrl)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=0 R57_CONTROL_DRAIN=1 R57_DIGEST=1 R57_MARK_ON_REUSE=1 R57_DIGEST_CAP=2 DRAIN_S=10 MODE=pair RESET_AT_S=0" ;;
    r5_unpin)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=2 R57_BLOCK_UNTIL_FLUSH=1 R57_DIGEST=1 R57_MARK_ON_REUSE=1 R57_DIGEST_CAP=2 R57_UNPIN_ON_LAUNCH=1 DRAIN_S=20 MODE=pair RESET_AT_S=0" ;;
    r5_unpin_ctrl)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=0 R57_CONTROL_DRAIN=1 R57_DIGEST=1 R57_MARK_ON_REUSE=1 R57_DIGEST_CAP=2 R57_UNPIN_ON_LAUNCH=1 DRAIN_S=10 MODE=pair RESET_AT_S=0" ;;
    r7_delay)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=2 R57_BLOCK_UNTIL_FLUSH=1 R57_DIGEST=0 DRAIN_S=20 MODE=pair RESET_AT_S=0" ;;
    r7_ctrl)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=0 R57_CONTROL_DRAIN=1 R57_DIGEST=0 DRAIN_S=10 MODE=pair RESET_AT_S=0" ;;
    r7_reset)
      echo "$COMMON $LENS $FORCE R57_DELAY_S=2 R57_BLOCK_UNTIL_FLUSH=1 R57_DIGEST=0 DRAIN_S=20 MODE=pair RESET_AT_S=0 RESET_ON_STORE=1 RESET_DELAY_S=1 R57_SIGNAL_DIR=/work/logs" ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "all" ]; then
  set -- r5_delay r5_ctrl r7_delay r7_ctrl r5_unpin r5_unpin_ctrl r7_reset
fi
[ $# -eq 0 ] && { echo "usage: $0 <case|all>..."; exit 2; }
for tag in "$@"; do
  knobs=$(case_knobs "$tag")
  if [ -z "$knobs" ]; then echo "unknown case $tag"; continue; fi
  # shellcheck disable=SC2086
  run_case "$tag" $knobs
done
