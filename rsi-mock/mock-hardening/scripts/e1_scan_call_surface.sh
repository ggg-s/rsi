#!/usr/bin/env bash
# E1 - vllm-ascend 调用面扫描（基于对齐后的真版本源码）
#
# 前提: 本机 vllm_ascend_src 已与 199 容器 19110-vllm-ascend-ds-023 字节级一致
#       （见 docs/25_source_version_alignment_result.md）
# 输出: docs/e1_surface_*.txt 分层调用面清单
set -uo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../vllm_ascend_src" && pwd)"
OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../docs" && pwd)"

echo "=== E1 调用面扫描 ==="
echo "源码: $SRC"
echo "输出: $OUT"
echo "git HEAD: $(git -C "$SRC" rev-parse --short HEAD)"
echo ""

# ---------------------------------------------------------------
# E1.1 torch_npu.* / torch.npu.* 调用面
# ---------------------------------------------------------------
echo "[E1.1] torch_npu / torch.npu 调用面"

# torch_npu.<attr>（模块级属性访问）
grep -rhoE "torch_npu\.[a-zA-Z_][a-zA-Z0-9_.]*" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  | sort | uniq -c | sort -rn > "$OUT/e1_surface_torch_npu.txt"

# torch.npu.<attr>（用 [^_] 前缀边界避免匹配 torch_npu.npu_ 的子串）
grep -rhPo "(?<![_a-zA-Z])torch\.npu\.[a-zA-Z_][a-zA-Z0-9_.]*" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  | sort | uniq -c | sort -rn > "$OUT/e1_surface_torch_npu_attr.txt"

# torch.npu.<fn> 调用点（带文件行号）
grep -rnP "(?<![_a-zA-Z])torch\.npu\.[a-zA-Z_][a-zA-Z0-9_]*\(" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_torch_npu_attr_callsites.txt"

# torch_npu.<fn> 调用点（带文件行号）
grep -rnE "torch_npu\.[a-zA-Z_][a-zA-Z0-9_]*\(" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_torch_npu_callsites.txt"

# import torch_npu / from torch_npu import
grep -rnE "^\s*(import|from)\s+torch_npu" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_torch_npu_imports.txt"

# ---------------------------------------------------------------
# E1.2 acl / aclnn 调用面
# ---------------------------------------------------------------
echo "[E1.2] acl / aclnn 调用面"
grep -rnE "^\s*(import|from)\s+(acl|aclnn)" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_acl_imports.txt"
grep -rnE "\bacl\.[a-zA-Z_][a-zA-Z0-9_.]*" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_acl_calls.txt"

# ---------------------------------------------------------------
# E1.3 HCCL / hcom 调用面
# ---------------------------------------------------------------
echo "[E1.3] HCCL / hcom 调用面"
grep -rnE "get_hccl_comm_name|hcclCommInitRootInfo|HcclCommInitRank|hcclCommDestroy|HcclAllReduce|HcclBroadcast|HcclDataType|hcclGetErrorString" \
  "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null > "$OUT/e1_surface_hccl_calls.txt"
grep -rnE "\b(hccl|hcom)[A-Za-z_]*\b" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  | grep -vE "^\s*#" > "$OUT/e1_surface_hccl_all.txt"

# ---------------------------------------------------------------
# E1.4 Mooncake 调用面
# ---------------------------------------------------------------
echo "[E1.4] Mooncake 调用面"
grep -rnE "(from|import)\s+mooncake" "$SRC/vllm_ascend/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_mooncake_imports.txt"
grep -rnE "\b(TransferEngine|get_rpc_port|register_memory|batch_transfer_sync)" \
  "$SRC/vllm_ascend/distributed/kv_transfer/" --include="*.py" 2>/dev/null \
  > "$OUT/e1_surface_mooncake_calls.txt"

# ---------------------------------------------------------------
# E1.5 NPUPlatform 方法（device 查询类需 mock）
# ---------------------------------------------------------------
echo "[E1.5] NPUPlatform 方法清单"
grep -nE "^\s+def " "$SRC/vllm_ascend/platform.py" 2>/dev/null \
  > "$OUT/e1_surface_npuplatform_methods.txt"
grep -nE "torch\.npu|torch_npu" "$SRC/vllm_ascend/platform.py" 2>/dev/null \
  > "$OUT/e1_surface_npuplatform_torch_calls.txt"

# ---------------------------------------------------------------
# E1.6 patch 清单
# ---------------------------------------------------------------
echo "[E1.6] patch 清单"
ls "$SRC/vllm_ascend/patch/platform/"*.py 2>/dev/null | grep -v __init__ \
  | xargs -n1 basename > "$OUT/e1_surface_patch_platform.txt"
ls "$SRC/vllm_ascend/patch/worker/"*.py 2>/dev/null | grep -v __init__ \
  | xargs -n1 basename > "$OUT/e1_surface_patch_worker.txt"

# ---------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------
echo ""
echo "=== 汇总 ==="
printf "torch_npu 唯一符号: %s\n" "$(wc -l < "$OUT/e1_surface_torch_npu.txt")"
printf "torch.npu 唯一符号: %s\n" "$(wc -l < "$OUT/e1_surface_torch_npu_attr.txt")"
printf "torch.npu 调用点:   %s\n" "$(wc -l < "$OUT/e1_surface_torch_npu_attr_callsites.txt")"
printf "torch_npu 调用点:   %s\n" "$(wc -l < "$OUT/e1_surface_torch_npu_callsites.txt")"
printf "acl import:         %s\n" "$(wc -l < "$OUT/e1_surface_acl_imports.txt")"
printf "HCCL 关键调用:      %s\n" "$(wc -l < "$OUT/e1_surface_hccl_calls.txt")"
printf "Mooncake import:    %s\n" "$(wc -l < "$OUT/e1_surface_mooncake_imports.txt")"
printf "NPUPlatform 方法:   %s\n" "$(wc -l < "$OUT/e1_surface_npuplatform_methods.txt")"
printf "NPUPlatform torch 调用: %s\n" "$(wc -l < "$OUT/e1_surface_npuplatform_torch_calls.txt")"
printf "patch/platform:     %s\n" "$(wc -l < "$OUT/e1_surface_patch_platform.txt")"
printf "patch/worker:       %s\n" "$(wc -l < "$OUT/e1_surface_patch_worker.txt")"
echo ""
echo "输出文件: $OUT/e1_surface_*.txt"