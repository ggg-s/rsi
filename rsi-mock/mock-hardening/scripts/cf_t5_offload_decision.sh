#!/bin/bash
# =============================================================================
# T5 反证门：offload 换出**决策**测试（test_stage10_offload_decision.py）的区分度验证
#
# 目的（对齐 feedback `mock_910b_mock_tests_must_span_real_contract`）：
#   证明 T2 的用例真在测**被 exec 的真源码函数体** —— 逐个改坏真源码关键判据，
#   每处必须让**恰好对应用例 FAIL**；若某处改坏后仍全绿 ⟹ 该用例是**假测试**
#   （测试看着在测、实际测不到），门即失败。
#
# ★为什么改真源码而非改 mock：改 mock 只证明"测试在看 mock"，证明不了
#   "测试在验真逻辑"。
#
# ★vllm_src/ 被 .gitignore 忽略（归档副本，未入 git）⟹ `git checkout` 还原**无效**，
#   必须 md5 记录 + 脚本精确还原 + 核对 md5（memory `mock_910b_sc6_mtp_coverage` 教训）。
#
# 用法：cd mock_910b && bash scripts/cf_t5_offload_decision.sh
# 退出码：0 = 全部反证有区分度且源码还原一致；非 0 = 有假测试或还原失败
# =============================================================================
set -u

MGR=vllm_src/vllm/v1/simple_kv_offload/manager.py
ORIG_MD5=f4eef5bd65b97f108e57d95749734c78
T2=mock_packages/tests/test_stage10_offload_decision.py
BAK=$(mktemp /tmp/manager.py.XXXXXX.bak)

if [ ! -f "$MGR" ]; then echo "★真源码不存在: $MGR"; exit 2; fi
cp "$MGR" "$BAK"

RC=0
PASS=0
FAIL_NONDISTINCT=0

# 还原 + 核对 md5（★每步必做，防改动残留污染后续步）
restore_and_check() {
  cp "$BAK" "$MGR"
  local m; m=$(md5sum "$MGR" | awk '{print $1}')
  if [ "$m" = "$ORIG_MD5" ]; then
    echo "  [md5] 还原一致 ✓"
  else
    echo "  [md5] ★不一致（期望 $ORIG_MD5 实得 $m）—— 源码被污染！"
    RC=1
    return 1
  fi
}

# run_cf <名字> <期望 FAIL 的用例名> <python replace 脚本>
# 判据：pytest 输出里该用例必须 FAIL；否则视为"无区分度（假测试）"
run_cf() {
  local name="$1" expect_case="$2" repl="$3"
  echo "===== $name（期望 FAIL：$expect_case）====="
  # 先验证 replace 真的命中了源码（防 replace 没生效导致"假绿"）
  local before after
  before=$(md5sum "$MGR" | awk '{print $1}')
  python3 - "$MGR" <<PY
import sys
p=sys.argv[1]; s=open(p).read()
old_n = s
$repl
if s == old_n:
    sys.exit("  ★replace 未命中源码（模式不存在）—— 反证无效")
open(p,"w").write(s)
PY
  if [ $? -ne 0 ]; then
    echo "  ★replace 失败：反证无效"; RC=1; restore_and_check; return
  fi
  after=$(md5sum "$MGR" | awk '{print $1}')
  if [ "$before" = "$after" ]; then
    echo "  ★源码未改变（replace 空转）：反证无效"; RC=1; restore_and_check; return
  fi

  local out
  out=$(python3 -m pytest "$T2" -q 2>&1)
  echo "$out" | tail -3
  if echo "$out" | grep -q "FAILED.*$expect_case"; then
    echo "  [区分度] ✓ 改坏后 $expect_case 如期 FAIL"
    PASS=$((PASS+1))
  else
    echo "  [区分度] ★假测试：改坏真源码后 $expect_case 仍通过（测不到真逻辑）"
    FAIL_NONDISTINCT=$((FAIL_NONDISTINCT+1)); RC=1
  fi
  restore_and_check
}

run_cf "CF-A2：compress_ratio 不参与 eff_block_size" \
  "test_compress_ratio_scales_effective_block_size" \
  's=s.replace("eff_block_size = spec.block_size * (getattr(spec, \"compress_ratio\", 1) or 1)",
              "eff_block_size = spec.block_size  # CF-A2 broken")'

run_cf "CF-B2：null block 跳过被阉（且已盖 hash）" \
  "test_null_block_is_skipped" \
  's=s.replace("""                    if gpu_block.is_null:
                        advanced_per_group[g] += 1
                        continue""",
              """                    if False:  # CF-B2 broken
                        advanced_per_group[g] += 1
                        continue""")'

run_cf "CF-C2：无 hash 块跳过被阉" \
  "test_block_without_hash_is_skipped" \
  's=s.replace("if bhash_with_group is None:", "if False:  # CF-C2 broken")'

run_cf "CF-D2：in_flight 去重被阉" \
  "test_in_flight_block_is_deduped" \
  's=s.replace("""                    if (
                        gpu_block_id in in_flight
""", """                    if False and (
                        gpu_block_id in in_flight
""")'

run_cf "CF-E2：num_output_placeholders 不扣" \
  "test_output_placeholders_reduce_confirmed" \
  's=s.replace("confirmed_tokens = req.num_computed_tokens - req.num_output_placeholders",
              "confirmed_tokens = req.num_computed_tokens  # CF-E2 broken")'

run_cf "CF-F2：CPU 池空截断被阉" \
  "test_cpu_pool_exhaustion_truncates" \
  's=s.replace("""                    if num_free <= 0:
                        out_of_space = True
                        break""",
              """                    if False:  # CF-F2 broken
                        out_of_space = True
                        break""")'

echo "T2 决策链反证有区分度: $PASS / 6"
echo "最终 manager.py md5: $(md5sum "$MGR" | awk '{print $1}')"
rm -f "$BAK"

# -----------------------------------------------------------------------------
# 附加：CV8（T3 校验器）自身的区分度验证
#   ★CV8 是 **mock 侧**校验器（非真源码）⟹ 反证改的是 `hardening/__init__.py`
#   （这里"被测对象"就是 CV8 本身，改它验区分度是对的）。
# -----------------------------------------------------------------------------
echo
echo "########## CV8 反证（T3）##########"
MV=mock_packages/hardening/__init__.py
# ★期望 md5 写死（非现取）—— 现取会使"还原一致"比对**恒真**，检不出脚本启动前
#   已存在的污染（T5 自校验弱点，2026-09-30 验证代理指出 + 主代理复核确认）。
MV_MD5_EXPECT=56275ab7818eafdf2250ad7d87603616
MV_BAK=$(mktemp /tmp/hardening.XXXXXX.bak); cp "$MV" "$MV_BAK"
MV_MD5=$(md5sum "$MV" | awk '{print $1}')
if [ "$MV_MD5" != "$MV_MD5_EXPECT" ]; then
  echo "★★★ $MV 起始 md5 ($MV_MD5) != 期望 ($MV_MD5_EXPECT)"
  echo "     ⟹ 源码在脚本启动前已被污染 ⟹ 反证结果不可信，终止。"
  rm -f "$MV_BAK"; exit 2
fi

run_cv8_cf() {
  local name="$1" expect_case="$2" repl="$3"
  echo "===== $name（期望 FAIL：$expect_case）====="
  # ★★防源码污染（本脚本曾踩坑）：bak 必须存在，且每步还原后核对 md5。
  #   根因 = 旧版在 CV8 段末尾就 `rm -f "$MV_BAK"` ⟹ 其后的 T4 段无法还原
  #   ⟹ 源码被污染累积（CF-T4-1 的改动残留致 CF-T4-2 "replace 未命中"）。
  if [ ! -f "$MV_BAK" ]; then
    echo "  ★$MV_BAK 不存在（已被提前删除）—— 反证无效且会污染源码"
    RC=1; return
  fi
  python3 - "$MV" <<PY
import sys
p=sys.argv[1]; s=open(p).read(); old=s
$repl
if s==old: sys.exit("  ★replace 未命中")
open(p,"w").write(s)
PY
  if [ $? -ne 0 ]; then echo "  ★无效"; RC=1; cp "$MV_BAK" "$MV"; return; fi
  out=$(python3 -m pytest "$T2" -q 2>&1); echo "$out" | tail -3
  if echo "$out" | grep -q "FAILED.*$expect_case"; then
    echo "  [区分度] ✓"; PASS=$((PASS+1))
  else
    echo "  [区分度] ★假测试"; FAIL_NONDISTINCT=$((FAIL_NONDISTINCT+1)); RC=1
  fi
  cp "$MV_BAK" "$MV"
  local m; m=$(md5sum "$MV" | awk '{print $1}')
  if [ "$m" != "$MV_MD5_EXPECT" ]; then
    echo "  [md5] ★还原不一致（期望 $MV_MD5_EXPECT 实得 $m）—— 源码被污染！"
    RC=1
  fi
}

run_cv8_cf "CV8-CF-1：等长判据被阉" "test_cv8_catches_mispaired_lengths" \
  's=s.replace("    if len(g) != len(c):", "    if False:")'

run_cv8_cf "CV8-CF-2：重复判据被阉" "test_cv8_catches_duplicate_gpu_blocks" \
  's=s.replace("    if len(set(g)) != len(g):", "    if False:")'

run_cv8_cf "CV8-CF-3：范围判据被阉" "test_cv8_catches_out_of_range_gpu_block" \
  's=s.replace("        if bad:", "        if False:  # broken")'

echo "MV md5 还原: $(md5sum "$MV" | awk '{print $1}') (期望 $MV_MD5_EXPECT)"

echo "=============================================="

# -----------------------------------------------------------------------------
# 附加：T4 挂点字段名回归门的区分度
#   ★挂点是真部署专用（本机永远挂不上）⟹ 字段名写错本机全绿、真部署静默失效
#   ⟹ 专门验证该静态门真的能抓到错名。
# -----------------------------------------------------------------------------
echo
echo "########## T4 字段名回归门反证 ##########"
run_cv8_cf "CF-T4-1：挂点改回错名 *_block_ids" "test_cv8_hook_uses_real_metadata_field_names" \
  's=s.replace("\"store_gpu_blocks\", \"store_cpu_blocks\"", "\"store_gpu_block_ids\", \"store_cpu_block_ids\"")'

# ★CF-T4-2：手抄复现一致性门 —— 改真挂点四元组 ⟹ 新门必 FAIL
#   （证明"手抄件 vs 真源码"的一致性门有区分度，不是空跑）
run_cv8_cf "CF-T4-2：真挂点四元组改错（手抄件不一致）" "test_cv8_hook_logic_matches_source_not_handcopy" \
  's=s.replace("(\"store\", \"store_event\", \"store_gpu_blocks\", \"store_cpu_blocks\")", "(\"store\", \"store_event\", \"WRONG\", \"WRONG\")")'

# ★CF-T4-3：删掉"装成功标记" ⟹ 接线可见性门必 FAIL（E2E 靠该标记区分两种 NA）
run_cv8_cf "CF-T4-3：删掉挂点装成功标记" "test_cv8_hook_logic_matches_source_not_handcopy" \
  's=s.replace("CV8 offload 决策挂点已装上", "【标记已删】")'

# ★CF-T4-4：把挂点包装错类（同名相似类）⟹ 宿主类门必 FAIL
#   （CV7 同型教训：包装不被使用的类 ⟹ 真部署静默失效而单测全绿）
run_cv8_cf "CF-T4-4：挂点包装错类" "test_cv8_hook_targets_the_class_real_deploy_actually_instantiates" \
  's=s.replace("from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler", "from vllm.v1.simple_kv_offload.manager import WRONG_CLASS as SimpleCPUOffloadScheduler")'

echo "=============================================="
rm -f "$MV_BAK"

echo "反证有区分度合计: $PASS / 13（T2 6 + CV8 3 + T4 4）"
echo "假测试（无区分度）: $FAIL_NONDISTINCT"
if [ "$RC" -eq 0 ] && [ "$PASS" -eq 13 ]; then
  echo "T5+T4 反证门: PASS"
else
  echo "T5+T4 反证门: ★FAIL"
fi
exit "$RC"
