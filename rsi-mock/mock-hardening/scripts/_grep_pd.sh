#!/bin/bash
set -u
P="/tmp/mock_e2e.kzFN2s/p.log"
echo "=== p.log EngineCore 崩溃上下文（Error/Traceback/越界/529-EngineCore）==="
grep -nE 'IndexError|out of bounds|Traceback|EngineCore|ValidationError|CorruptKV|KVCacheTransferError|Mooncake transfer|mooncake_connector|block_table' "$P" 2>/dev/null | head -45
echo "=== p.log 行数 ==="
wc -l "$P" 2>/dev/null
echo "=== d.log 同关键词 ==="
D="/tmp/mock_e2e.kzFN2s/d.log"
grep -nE 'IndexError|out of bounds|Traceback|ValidationError|CorruptKV|KVCacheTransferError|Mooncake transfer|mooncake_connector' "$D" 2>/dev/null | head -30
echo DONE
