#!/bin/bash
# Decontaminated runner: read-only source overlay, no network, no devices.
# Usage (on the audit host):
#   PKG=/root/gate/repoB_hardening bash $PKG/scripts/run_in_image.sh python3 /pkg/case.py
# Env: IMG (image tag), WS (clean source root), PKG (mounted read-only at /pkg)
set -euo pipefail
IMG=${IMG:-sangfor-vllm-ascend:DeepSeekV4-flash-0731-w8a8-910b3}
PKG=${PKG:-/root/gate}
WS=${WS:-$PKG/src_clean/workspace}
if [ ! -d "$WS/vllm" ] || [ ! -d "$WS/vllm-ascend" ]; then
  echo "clean source missing: $WS" >&2; exit 2
fi
if [ -e "$WS/.git" ] || [ -e "$WS/vllm/.git" ] || [ -e "$WS/vllm-ascend/.git" ]; then
  echo "refusing to run: .git present (blind-test discipline)" >&2; exit 3
fi
exec docker run --rm --network none \
  --entrypoint bash \
  -v "$WS":/vllm-workspace:ro \
  -v "$PKG":/pkg:ro \
  -w /pkg \
  "$IMG" -lc "$*"
