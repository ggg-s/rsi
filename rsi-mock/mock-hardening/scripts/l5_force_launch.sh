#!/usr/bin/env bash
# L5 逼出 offload 物理换出（任务 #282）。
#
# 机理（亲验真源码 v0.30 容器）：
#   * offload store 决策由 **scheduler** 产生（`SimpleCPUOffloadScheduler.build_connector_meta`，
#     即 CV8 挂点 ⟹ L6 已 PASS 证明确有决策）；
#   * 但真正的 `torch.ops._C_ascend.swap_blocks_batch`（v0.30 容器
#     `simple_kv_offload/npu_mem_ops.py:99`）由 **worker** 的 `get_finished`
#     → `launch_copy(is_store=True)`（上游 `simple_kv_offload/worker.py`）
#     → 守护线程 `_copy_loop`（`copy_backend.py:95`）里执行；
#   * **单请求 + 短输出**时，store 决策落在 prefill 尾步，其后 P 不再调度 ⟹
#     worker 的 `get_finished` 拿不到 `store_gpu_blocks` ⟹ `launch_copy` 不被调
#     ⟹ p4 账本零 `swap_blocks_batch` ⟹ L5 NA（**即便 max_tokens=256 也一样**，
#     因为多出的 decode 步在 D 侧，不在 P 侧）。
#   * ⟹ **杠杆 = 多请求**（`MOCK_PROFILE_REQ_COUNT`）让 P 在 store 决策后**继续调度**
#     ⟹ 为 worker 侧 `launch_copy` 创造送达窗口。
#
# 合规性：只改**请求侧**（req_count / max_tokens），★禁改参数（block-size /
#   max-num-batched-tokens / max-model-len）均不动；prompt 仍取 production 超长值
#   以先开 eager gate。
#
# 用法：bash /mock_910b/scripts/l5_force_launch.sh [req_count] [max_tokens] [repeat]
set -u
REQ="${1:-4}"
MT="${2:-8}"
REPEAT="${3:-400}"
cd /mock_910b || exit 1
# ★日志落 `/mock_910b/`（共享容器 `/tmp` 会被外部清理冲掉 —— 实测）。
{
  MOCK_PROFILE_HUGE_REPEAT="${REPEAT}" \
  MOCK_PROFILE_REQ_COUNT="${REQ}" \
  MOCK_E2E_KEEP_TMPDIR=1 \
    bash scripts/e2e_acceptance.sh --profile production --max-tokens "${MT}"
  echo "EXIT=$?"
} > /mock_910b/l5_force.log 2>&1
