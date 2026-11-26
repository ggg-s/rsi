#!/bin/bash
# GLM 用例真跑前置清理：杀本脚本相关的 mock P/D/proxy；清 shm；报告。
#
# ★纪律（主人 2026-10-16 明令）：**禁 `pkill -KILL`**（名字通配强杀）。
#   本脚本优先 TERM（走 trap 让真源码优雅退出）；仍存活者才按**具体 PID** SIGKILL。
# ★只清 mock 形态进程（`vllm serve .../fake_weights/glm52-w4a8c8` + `load_balance_proxy_server`）；
#   不碰其它容器 / 生产（同宿主 glm52-lcb4-p 在别的 cgroup，本容器看不到其 PID 名）。
#
# ★为什么需要（2026-10-16 实测教训）：GLM tc6/tc8 跑 offload 档时，上个个案的 mock
#   P/D/proxy 在 e2e teardown 后**残留占端口**（`e2e_acceptance.sh` 只清自己的进程树，
#   而残留进程 re-parent 到 PID 1）⟹ 下个个案预检报端口冲突 / 起不来。
#   （137 驱动有同型 `_137_cleanup.sh`，本脚本对齐其行为。）
echo "=== before: live mock procs ==="
ps -eo pid,cmd | grep -E "vllm serve /mock_910b/fake_weights|load_balance_proxy_server" | grep -v grep | head

# TERM 优先
for p in $(ps -eo pid,cmd | grep -E "vllm serve /mock_910b/fake_weights|load_balance_proxy_server" | grep -v grep | awk '{print $1}'); do
  kill -TERM "$p" 2>/dev/null
done
sleep 3
# 仍存活者才按具体 PID SIGKILL（proxy 历史上有无视 SIGTERM 的）
for p in $(ps -eo pid,cmd | grep -E "vllm serve /mock_910b/fake_weights|load_balance_proxy_server" | grep -v grep | awk '{print $1}'); do
  kill -9 "$p" 2>/dev/null
done
sleep 1

echo "=== after: live mock procs ==="
ps -eo pid,cmd | grep -E "vllm serve /mock_910b/fake_weights|load_balance_proxy_server" | grep -v grep | head

echo "=== shm clean ==="
ls /dev/shm | wc -l
rm -f /dev/shm/mock_kv_* /dev/shm/mock_struct_decl_* /dev/shm/psm_* 2>/dev/null
ls /dev/shm | wc -l
echo "CLEANUP_DONE"
