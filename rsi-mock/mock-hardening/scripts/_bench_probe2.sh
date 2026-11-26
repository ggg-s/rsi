#!/bin/bash
set +e
cd /mock_910b
echo "=== vllm bench serve --help (full trace) ==="
MOCK_AUTOLOAD=1 timeout 120 vllm bench serve --help >/tmp/benchhelp.out 2>/tmp/benchhelp.err
echo "RC=$?"
echo "--- stderr (tail 40) ---"
tail -40 /tmp/benchhelp.err
echo "--- stdout (tail 10) ---"
tail -10 /tmp/benchhelp.out
echo ""
echo "=== vllm serve --help (does serve subcommand work?) ==="
MOCK_AUTOLOAD=1 timeout 120 vllm serve --help >/tmp/servehelp.out 2>/tmp/servehelp.err
echo "RC=$?"
echo "--- stderr (tail 15) ---"
tail -15 /tmp/servehelp.err
echo "--- stdout (tail 6) ---"
tail -6 /tmp/servehelp.out
