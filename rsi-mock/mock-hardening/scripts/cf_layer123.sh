#!/usr/bin/env bash
# cf_layer123.sh —— 层 1/2/3「根治」测试的**反证门**（证明测试有区分度）。
#
# ## 为什么需要（对齐 feedback memory `mock_tests_must_span_real_contract`）
#   「测试全绿 ≠ 测试有区分度」。必须**改坏真实现**，验证对应用例**必 FAIL**。
#   本脚本对每个反证做**三断言**：① replace 必命中源文件；② 源码确实变了（md5 前后不同）；
#   ③ 跑对应用例**必出现 FAIL**；随后**精确还原**并核对 md5 回到原值。
#
# ## 反证清单
#   CF-A 层3 阈值判据：`>` → `>=`（边界改变）⟹ test_threshold_boundary 必 FAIL
#   CF-B 层3 栈内外标记：`in_wload_stack` 硬编码 False ⟹ 栈内 true 用例必 FAIL
#   CF-C 层1 判据：`in_weight_load_stack` 恒 False ⟹ 层1 栈内短路/判据用例必 FAIL
#   CF-D 层2 自动推断：`_cpu_impl_for` 退回"只认名单" ⟹ fake_impl 自动绑定用例必 FAIL
#
# 用法：bash scripts/cf_layer123.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
HERE="$(pwd)"
MP="${HERE}/mock_packages"
T_TH=1  # 每条反证的失败用例数下限

PASS_N=0; FAIL_N=0
_ok()   { echo "  ✅ $1"; PASS_N=$((PASS_N+1)); }
_bad()  { echo "  ❌ $1"; FAIL_N=$((FAIL_N+1)); }

md5of() { md5sum "$1" | awk '{print $1}'; }

# 通用反证：$1=标签 $2=源文件 $3=python替换表达式(读入原文,输出改坏文) $4=测试文件 $5=期望失败用例数下限
run_cf() {
  local label="$1" src="$2" rexpr="$3" testfile="$4" min_fail="${5:-1}"
  echo "== ${label} =="
  local bak="${src}.cfbak"; local before after
  before="$(md5of "${src}")"
  cp -f "${src}" "${bak}"
  # 用 python 做精确替换（避免 sed 转义）
  python3 - "${src}" "${rexpr}" <<'PY'
import sys
path, expr = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as f:
    txt = f.read()
new = eval(expr, {}, {"txt": txt})
if new == txt:
    print("REPLACE_NOOP", file=sys.stderr); sys.exit(3)
with open(path, "w", encoding="utf-8") as f:
    f.write(new)
PY
  local rc=$?
  if [ "${rc}" -ne 0 ]; then
    _bad "${label}: 替换未命中（rc=${rc}）—— 反证无效"
    cp -f "${bak}" "${src}"; rm -f "${bak}"; return
  fi
  after="$(md5of "${src}")"
  if [ "${before}" = "${after}" ]; then
    _bad "${label}: 源码未变 —— 反证无效"
    cp -f "${bak}" "${src}"; rm -f "${bak}"; return
  fi
  echo "  源 ${src##*/}: md5 ${before:0:8} → ${after:0:8}（已改坏）"
  # 跑测试，数 FAIL
  local out; out="$(cd "${MP}/tests" && python3 -m pytest "${testfile}" -q 2>&1)"
  local nf; nf="$(echo "${out}" | grep -cE '^FAILED' || true)"
  echo "  失败用例数=${nf}（应 >= ${min_fail}）"
  if [ "${nf:-0}" -ge "${min_fail}" ]; then
    _ok "${label}: 改坏后确有 ${nf} 个用例 FAIL（有区分度）"
  else
    _bad "${label}: 改坏后仅 ${nf} 个 FAIL（期望 >= ${min_fail}）—— 测试无区分度！"
    echo "${out}" | tail -20
  fi
  # 精确还原 + 核对 md5
  cp -f "${bak}" "${src}"; rm -f "${bak}"
  local restored; restored="$(md5of "${src}")"
  if [ "${restored}" = "${before}" ]; then
    _ok "${label}: md5 已精确还原（${restored:0:8}）"
  else
    _bad "${label}: 还原失败！md5 ${restored} != ${before}"
  fi
}

# ---------- CF-A：层3 阈值判据 `>` → `>=` ----------
# `_maybe_record`: `if nbytes > thr:` 改成 `if nbytes >= thr:`
run_cf "CF-A 层3阈值(> → >=)" \
  "${MP}/mock_torch_npu/big_op_watchdog.py" \
  "txt.replace('if nbytes > thr:', 'if nbytes >= thr:')" \
  "test_stage9_layer3_bigop_watchdog.py::TestThreshold" 1

# ---------- CF-B：层3 栈内外标记硬编码 False ----------
# `_record`: `"in_wload_stack": in_wload,` 改成 `"in_wload_stack": False,`
run_cf "CF-B 层3栈内外标记(硬编码False)" \
  "${MP}/mock_torch_npu/big_op_watchdog.py" \
  "txt.replace('\"in_wload_stack\": in_wload,', '\"in_wload_stack\": False,')" \
  "test_stage9_layer3_bigop_watchdog.py::TestInWeightLoadStack" 1

# ---------- CF-C：层1 判据恒 False ----------
# `in_weight_load_stack` 的 `return True` → `return False`
run_cf "CF-C 层1判据(恒False)" \
  "${MP}/mock_torch_npu/weight_fastload.py" \
  "txt.replace('        if frame.f_code.co_name in _WEIGHT_LOAD_FRAMES:\n            return True', '        if frame.f_code.co_name in _WEIGHT_LOAD_FRAMES:\n            return False')" \
  "test_stage9_layer1_weight_fastload.py" 1

# ---------- CF-D：层2 自动推断退回"只认名单" ----------
# `_is_tensor_op = (kwargs.get("fake_impl") is not None) or (op_name in _TENSOR_OPS)`
# → 去掉 `fake_impl` 分支
run_cf "CF-D 层2自动推断(退回只认名单)" \
  "${MP}/mock_torch_npu/vllm_custom_ops.py" \
  "txt.replace('_is_tensor_op = (kwargs.get(\"fake_impl\") is not None) or (op_name in _TENSOR_OPS)', '_is_tensor_op = (op_name in _TENSOR_OPS)')" \
  "test_stage9_layer2_vllm_custom_ops.py" 1

# ---------- CF-E：层3 真实字节判据退回 `numel×element_size`（曾致假阳性） ----------
# `_real_nbytes` 的 storage 分支改成恒走 numel×element_size
# （把 `st = obj.untyped_storage()` 改成直接抛异常触发 fallback）
run_cf "CF-E 层3真实字节判据(退回numel判据)" \
  "${MP}/mock_torch_npu/big_op_watchdog.py" \
  "txt.replace('        st = obj.untyped_storage()\n        return int(st.nbytes())', '        raise RuntimeError(\"cf-forced-fallback\")')" \
  "test_stage9_layer3_bigop_watchdog.py::TestCheapViewNotFalsePositive" 1

# ---------- CF-F：层1 工厂 patch 移除（v0.30 torch.empty 漏拦截） ----------
# install() 里去掉 `_install_factory_patch(torch)` 调用
run_cf "CF-F 层1工厂patch(移除torch.empty拦截)" \
  "${MP}/mock_torch_npu/weight_fastload.py" \
  "txt.replace('    _install_factory_patch(torch)', '    pass  # cf-removed-factory-patch')" \
  "test_stage9_layer1_weight_fastload.py::TestFactoryPatch" 1

echo
echo "==================== 反证门汇总 ===================="
echo "  通过: ${PASS_N}   失败: ${FAIL_N}"
echo "==================================================="
[ "${FAIL_N}" -eq 0 ] && { echo "反证门：全部有区分度 ⟹ exit 0"; exit 0; }
echo "反证门：${FAIL_N} 项异常 ⟹ exit 1"; exit 1
