#!/bin/bash
# Host-side (166) orchestrator for R11 (load-side KV content consistency).
#
#   bash run_e2e.sh <case> [more cases...]
#   bash run_e2e.sh all
#
# Every case = a fresh CPU-only container + fresh engine + one driver run.
# Writes only under this harness directory (override with E2E_W).
set -uo pipefail
W=${E2E_W:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)}
NAME=${NAME:-e2e_w6_srv}
PORT=18732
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
  : > "$W/logs/r11.jsonl"
  : > "$W/logs/driver.jsonl"
  stop_srv
  unset R11_MARK_ON_LOAD R11_MARK_STORE R11_FLIP_AFTER_LOAD R11_FLIP_AT_OFFSET \
        R11_DIGEST R11_DIGEST_CAP R11_DELAY_S R11_MARK_BYTE PREFIX_CACHING HYBRID \
        A_LEN FLOOD_LEN BATCH NBATCH MAXTOK_A MAXTOK_F MAXTOK_R TIMEOUT SKIP_CONTROL 2>/dev/null
  for kv in "$@"; do export "$kv"; done
  bash "$W/scripts/start_server.sh"
  bash "$W/scripts/wait_ready.sh" || { echo "SERVER FAILED $tag"; stop_srv; return 1; }
  local t0=$(date +%s)
  docker exec -e E2E_PROBE_R11=0 "$NAME" env PORT="$PORT" \
    OUT=/work/logs/driver.jsonl TAG="$tag" R11_LIVE=/work/logs/r11.jsonl \
    A_LEN="${A_LEN:-224}" FLOOD_LEN="${FLOOD_LEN:-224}" \
    BATCH="${BATCH:-3}" NBATCH="${NBATCH:-8}" \
    MAXTOK_A="${MAXTOK_A:-3}" MAXTOK_F="${MAXTOK_F:-2}" MAXTOK_R="${MAXTOK_R:-2}" \
    TIMEOUT="${TIMEOUT:-150}" SKIP_CONTROL="${SKIP_CONTROL:-0}" \
    python3 /work/cases/driver_r11.py
  echo "driver elapsed $(( $(date +%s) - t0 ))s"
  cp "$W/logs/r11.jsonl" "$W/logs/${tag}.probe.jsonl" 2>/dev/null
  cp "$W/logs/driver.jsonl" "$W/logs/${tag}.driver.jsonl" 2>/dev/null
  sleep "${DRAIN_S:-10}"
  cp "$W/logs/r11.jsonl" "$W/logs/${tag}.probe.jsonl" 2>/dev/null
  cp "$W/logs/driver.jsonl" "$W/logs/${tag}.driver.jsonl" 2>/dev/null
  stop_srv
  echo "--- $tag evidence ---"
  python3 "$W/cases/analyze_r11.py" "$tag" "$W/logs/${tag}.probe.jsonl" \
    "$W/logs/${tag}.driver.jsonl" "$W/logs/${tag}.log" "${R11_MODE:-marked}" || true
  echo "============================================"
}

case_knobs() {
  # 600 MB GPU pool -> ~738 pool blocks; 8 GiB CPU pool -> ~10573 CPU blocks.
  # Geometry measured in I2 (r11_diag): 6 KV groups, block sizes
  # [32,32,32,32,2,8]; groups 2..5 are AscendSlidingWindowMLASpec with the
  # model's own sliding_window=128 and are NEVER hashed for sequences whose
  # head falls outside the window.  => the seed/replay prompt must stay
  # <= sliding_window (128 tokens), otherwise no CPU prefix chain exists at all.
  local COMMON="MOCK_NPU_MEM_GB=4.0 MAX_MODEL_LEN=1024 KV_CACHE_BYTES=600000000 KV_OFFLOAD_GB=8 MAX_BATCHED=8192 MAX_SEQS=32"
  local RUN="BATCH=${BATCH:-3} NBATCH=${NBATCH:-8} TIMEOUT=${TIMEOUT:-150} DRAIN_S=${DRAIN_S:-10}"
  local R128="A_LEN=128 FLOOD_LEN=128 BATCH=${BATCH128:-1} NBATCH=${NBATCH128:-2} TIMEOUT=${TIMEOUT:-150} DRAIN_S=${DRAIN_S:-8}"
  case "$1" in
    # --- 128-token construction (the one that can produce a CPU prefix hit) ---
    r11_stock128)
      echo "$COMMON $R128 R11_MODE=stock R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=0" ;;
    r11_probe128b)
      echo "$COMMON $R128 R11_MODE=stock R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=0" ;;
    r11_probe128)
      echo "$COMMON $R128 R11_MODE=stock R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=0" ;;
    r11_marked128)
      echo "$COMMON $R128 R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    r11_flip128)
      echo "$COMMON $R128 R11_MODE=flip R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A R11_FLIP_AFTER_LOAD=1 R11_FLIP_AT_OFFSET=7" ;;
    # --- R12-A: enlarge sliding_window (does the store export >1 block?) ---
    r11_win4096)
      echo "$COMMON HF_OVERRIDES={\"sliding_window\":4096} A_LEN=512 FLOOD_LEN=512 BATCH=1 NBATCH=2 TIMEOUT=120 DRAIN_S=8 SKIP_CONTROL=1 R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    # --- R12-B: force 64-token prefill chunks (does the store export prefix blocks over steps?) ---
    r11_chunk64)
      echo "$COMMON MAX_BATCHED=64 A_LEN=512 FLOOD_LEN=512 BATCH=1 NBATCH=2 TIMEOUT=120 DRAIN_S=8 SKIP_CONTROL=1 R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    # --- fallback if 512 trips the separate slot-mapping bound ---
    r11_win4096_250)
      echo "$COMMON HF_OVERRIDES={\"sliding_window\":4096} A_LEN=250 FLOOD_LEN=250 BATCH=1 NBATCH=2 TIMEOUT=120 DRAIN_S=8 SKIP_CONTROL=1 R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    r11_chunk64_250)
      echo "$COMMON MAX_BATCHED=64 A_LEN=250 FLOOD_LEN=250 BATCH=1 NBATCH=2 TIMEOUT=120 DRAIN_S=8 SKIP_CONTROL=1 R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    # --- uniform single-group KV cache (hybrid manager disabled) ---
    r11_uniform)
      echo "$COMMON HYBRID=0 $R128 R11_MODE=stock R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=0" ;;
    r11_uniform_m)
      echo "$COMMON HYBRID=0 $R128 R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    r11_uniform_f)
      echo "$COMMON HYBRID=0 $R128 R11_MODE=flip R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A R11_FLIP_AFTER_LOAD=1 R11_FLIP_AT_OFFSET=7" ;;
    # --- earlier 224-token rounds (kept for the record: no CPU hit possible) ---
    r11_stock)
      echo "$COMMON $RUN R11_MODE=stock R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=0" ;;
    r11_diag)
      echo "$COMMON BATCH=1 NBATCH=2 TIMEOUT=150 DRAIN_S=5 R11_MODE=stock R11_DIGEST=1 R11_DIGEST_CAP=4 R11_MARK_ON_LOAD=0" ;;
    r11_marked)
      echo "$COMMON $RUN R11_MODE=marked R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A" ;;
    r11_flip)
      echo "$COMMON $RUN R11_MODE=flip R11_DIGEST=1 R11_DIGEST_CAP=8 R11_MARK_ON_LOAD=1 R11_MARK_BYTE=0x5A R11_FLIP_AFTER_LOAD=1 R11_FLIP_AT_OFFSET=7" ;;
    *) echo "" ;;
  esac
}

if [ "${1:-}" = "all" ]; then
  set -- r11_marked r11_flip r11_stock
fi
[ $# -eq 0 ] && { echo "usage: $0 <case|all>..."; exit 2; }
for tag in "$@"; do
  knobs=$(case_knobs "$tag")
  if [ -z "$knobs" ]; then echo "unknown case $tag"; continue; fi
  # shellcheck disable=SC2086
  run_case "$tag" $knobs
done
