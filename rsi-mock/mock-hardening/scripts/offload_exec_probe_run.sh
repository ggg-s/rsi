#!/usr/bin/env bash
# 任务 #300：跑一次 **production 档** E2E，带 worker 侧 offload 执行断点探针。
# ★为什么必须 production 档（2026-10-13 纠正）：offload 档（8-token）的 eager gate
#   `aligned_tok` 恒 0 ⟹ `store_gpu_blocks` **恒空** ⟹ 本探针看不到"决策已产生后
#   执行是否送达"。**只有 production 档**（max-model-len=262144 + 超长 prompt）
#   才产出**非空 store 决策**（L6 PASS：offload_decisions.jsonl 2 条 store#0/#1，各 61 块）
#   ⟹ 才能判定 `worker.bind_connector_metadata` 收到非空 store 后
#   `get_finished` 里 `if metadata.store_gpu_blocks:` 是否进入 / `launch_copy` 是否被调。
# 目的 = 切开「决策已产生、执行未走完」并**定位真实运行时 worker 类**：
#   升级版探针在 conn.bind 打印 worker_handler 真实类的 module/file，并
#   **当场动态包装**该真实类（不再靠猜 import 路径）。
#
# ★只读探针（不改真源码）：offload_exec_probe.py 包 worker 侧
#   bind_connector_metadata / get_finished + MultiConnector + connector 层。
# ★日志落 /mock_910b/（非 /tmp，容器 /tmp 会被外部清理冲掉）。
set -u
cd /mock_910b || exit 1
# ★清旧探针日志（本轮三层探针 + 动态包装，数据要干净可判）
rm -f /mock_910b/offload_exec_probe.log
{
  MOCK_OFFLOAD_EXEC_PROBE=1 \
  MOCK_OFFLOAD_EXEC_PROBE_LOG=/mock_910b/offload_exec_probe.log \
  MOCK_E2E_KEEP_TMPDIR=1 \
    bash scripts/e2e_acceptance.sh --profile production
  echo "EXIT=$?"
} > /mock_910b/offload_exec_run.log 2>&1
