#!/usr/bin/env bash
# 清理 mock 实例残留（任务 #282 逼出实验反复留下的多个并发 E2E）。
# ★只用 TERM（不用 kill -9 —— 强杀会遗留 /dev/shm 段，见 memory multi_pd）。
# ★只清 mock_910b 的实例，不动生产容器。
set -u
echo "== before =="
ps -eo pid,etimes,comm | grep -iE "vllm|Worker" | grep -v defunct | head -20

# P/D 引擎（vllm serve ... /mock_910b/fake_weights/...）
pkill -TERM -f '/mock_910b/fake_weights' 2>/dev/null || true
# proxy
pkill -TERM -f 'mock_910b/vllm_ascend_src/examples' 2>/dev/null || true
# 还有可能在起的 EngineCore / Worker 子进程
pkill -TERM -f 'VLLM' 2>/dev/null || true

sleep 8
echo "== after TERM (8s) =="
ps -eo pid,etimes,comm | grep -iE "vllm|Worker" | grep -v defunct | head -20

# 清 shm 段（防引擎初始化失败）
ls /dev/shm/ 2>/dev/null | grep -c mock_kv || true
rm -f /dev/shm/mock_kv_* 2>/dev/null || true
rm -f /dev/shm/mock_struct_decl_* 2>/dev/null || true

echo "== ports =="
ss -tlnp 2>/dev/null | grep -E '19200|19201|19202|14001|14002' || echo "no mock ports held"
