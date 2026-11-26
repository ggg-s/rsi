"""ATB 宏块 schema 补注册（GLM SFA 启动阻塞根因，2026-10-15）。

## 为什么需要（对应 memory `mock_910b_glm_mock_feasibility` 的启动阻塞 #2）

真源码 `csrc/torch_binding.cpp:2283-2330` 有一块被
`#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` 包裹的 8 个 ATB op 注册。
真 910B 构建（非 ascend310p/950）**会**定义该宏（真 `CMakeLists.txt:159-161`）
⟹ 真 `.so` 里这些 op 的 **schema 存在**（一手证据：真 `.so` 含
`get_masked_input_and_mask(...)` 的完整 schema 串）。

真源码 `vllm_ascend/meta_registration.py:92` 在模块导入时无条件执行
`register_meta_if_necessary("_C_ascend", "get_masked_input_and_mask", ...)`，
其 `:54 lib.impl(op_name, fn, "Meta")` 要求 **schema 已存在**，否则抛
`RuntimeError: operator ... does not exist`（**非** `ImportError`，故
`utils.py:442 enable_custom_op` 的 `except ImportError` 兜不住 ⟹ 引擎死）。
GLM SFA 路径 `layernorm.py:72` 走 `enable_custom_op()` ⟹ 触发。

## mock 侧为什么单独补 schema（而非编译期定义该宏）

mock 的 `build.sh` **不**定义该宏，因为该宏同时开启 `torch_binding.cpp:33-36`
的两个 CANN 适配头（`batch_matmul_transpose` / `mla_preprocess`）⟹ 引
`platform_ascendc::*`（8 个 CANN 符号）⟹ mock（不装 CANN）载不动。
但 **schema 必须存在**（真机如此）⟹ mock 侧在 **Python 层**用
`Library("_C_ascend", "FRAGMENT")` 追加这些 schema。

## 本测试锁死什么（对齐 memory `mock_910b_mock_tests_must_span_real_contract`）

1. **解析器逐字符对齐真源码**：从真 `torch_binding.cpp` 抽出 **8 条** ATB
   schema，且含关键的 `get_masked_input_and_mask`（判据是**结构性**的——
   从源码 `ops.def` 解析，非硬编码名字清单）。
2. **只抽 `_DEAD_MACRO` 块内**：块外的 `ops.def`（若有）不得混入。
3. **★反证（有区分度）**：把真源码里那条 `ops.def("get_masked_input_and_mask"
   ...)` 改坏（内存里改文本，不落盘）⟹ 解析结果必随之变化。
4. **诚实边界**：本机无 torch 时 `register_atb_schemas()` 返回 False（不假 PASS）；
   有 torch 且 `_C_ascend` namespace 已建时才真注册。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_stage9_atb_schemas.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
_MOCK = _REPO / "mock_packages"
if str(_MOCK) not in sys.path:
    sys.path.insert(0, str(_MOCK))

from mock_torch_npu import ascend_c_atb_schemas as atb  # noqa: E402

# 真源码路径（mock 归档副本）
_CPP = _REPO / "vllm_ascend_src" / "csrc" / "torch_binding.cpp"

# 8 个 ATB op（真源码 `torch_binding.cpp:2283-2330` 块内 ops.def 的 op 名）
_ATB_OP_NAMES = frozenset({
    "get_masked_input_and_mask",
    "bgmv_shrink",
    "bgmv_expand",
    "sgmv_shrink",
    "sgmv_expand",
    "mla_preprocess",
    "batch_matmul_transpose",
    "swap_blocks",
})


def _op_name_of(schema: str) -> str:
    """从 schema 串取 op 名（`(` 前的部分）。"""
    return schema.split("(")[0].strip()


@pytest.mark.skipif(not _CPP.exists(), reason=f"真源码缺失: {_CPP}")
def test_extracts_all_eight_atb_ops():
    """解析器从真源码抽出全部 8 个 ATB op（结构性判据，非硬编码名单）。"""
    schemas = atb.extract_atb_schemas(_CPP)
    got = {_op_name_of(s) for s in schemas}
    assert got == _ATB_OP_NAMES, f"抽到的 op 集合与真源码不符: {got ^ _ATB_OP_NAMES}"


@pytest.mark.skipif(not _CPP.exists(), reason=f"真源码缺失: {_CPP}")
def test_masked_input_schema_present():
    """★核心判据：`get_masked_input_and_mask` 的 schema 必须被抽到。

    它是 `meta_registration.py:92` 唯一硬编码注册的 op ⟹ schema 缺 ⟹
    `lib.impl(op, "Meta")` 抛 RuntimeError ⟹ GLM 引擎死。
    """
    schemas = atb.extract_atb_schemas(_CPP)
    masked = [s for s in schemas if _op_name_of(s) == "get_masked_input_and_mask"]
    assert len(masked) == 1, f"应恰有 1 条 get_masked_input_and_mask schema，实得 {len(masked)}"
    # 真 schema 是 2 输出（masked_input + mask）+ 4 入参
    assert "-> (Tensor" in masked[0], f"schema 形态异常: {masked[0]}"


@pytest.mark.skipif(not _CPP.exists(), reason=f"真源码缺失: {_CPP}")
def test_schema_strings_are_whitespace_normalized():
    """schema 串已归一化空白（C++ 源码为对齐塞了大量空格）。"""
    schemas = atb.extract_atb_schemas(_CPP)
    for s in schemas:
        assert "  " not in s, f"应无连续双空格（未归一?）: {s[:80]!r}"
        assert s == s.strip(), f"应无首尾空白: {s[:80]!r}"


@pytest.mark.skipif(not _CPP.exists(), reason=f"真源码缺失: {_CPP}")
def test_counterproof_breaking_real_source_changes_extraction(tmp_path):
    """★反证（有区分度）：把真源码里那条 `get_masked_input_and_mask` 的
    `ops.def(...)` 改坏 ⟹ 解析结果必随之丢失该 op。

    改动只在**内存文本**上做（读原件 → 改字符串 → 写 tmp 副本 → 解析副本），
    **不动真源码文件**（`vllm_ascend_src/` 被 gitignore，改坏无法 git 还原）。
    """
    text = _CPP.read_text(encoding="utf-8", errors="replace")
    # 把 op 名改成不存在的名字 ⟹ 解析出的 op 名随之变化
    broken = text.replace(
        '"get_masked_input_and_mask(',
        '"get_masked_input_and_mask_BROKEN(',
    )
    assert broken != text, "反证修改未生效（源码里找不到目标串）—— 源码可能已变"
    tmp_cpp = tmp_path / "torch_binding_broken.cpp"
    tmp_cpp.write_text(broken, encoding="utf-8")
    got = {_op_name_of(s) for s in atb.extract_atb_schemas(tmp_cpp)}
    assert "get_masked_input_and_mask" not in got, "反证：改坏后不应再抽到原名"
    assert "get_masked_input_and_mask_BROKEN" in got, "反证：应抽到改名后的名字"


def test_extract_returns_empty_on_missing_file(tmp_path):
    """源码缺失时返回空列表（不抛异常，尽力而为）。"""
    assert atb.extract_atb_schemas(tmp_path / "nope.cpp") == []


def test_register_returns_bool_and_is_consistent_with_schema_table():
    """★诚实边界 + 一致性：`register_atb_schemas()` 的返回值必须与 torch schema 表一致。

    - 返回 **False** ⟹ 必须有 `last_error()`（不假 PASS）；
    - 返回 **True** ⟹ `_C_ascend::get_masked_input_and_mask` **必须真在 torch schema 表里**
      （不论本次新注册还是此前已由别处注册 —— 后者在全量跑时常见：
      别的测试已建 `_C_ascend` namespace ⟹ 本函数的 `existing` 检查会跳过全部 ⟹
      `registered_schemas()` 为空 **是正确行为**，不能据此判失败）。
    ★判据用 **torch schema 表**（单一时源）而非 `registered_schemas()`（只记本次新增）。
    """
    try:
        import torch  # noqa: F401
    except Exception:
        pytest.skip("本机无 torch ⟹ 只能走 False 分支（由条件断言覆盖）")
    # 重置幂等态，确保真跑到探测逻辑
    atb._state["registered"] = False
    atb._state["error"] = ""
    atb._state["schemas"] = []
    ok = atb.register_atb_schemas(_CPP)
    if not ok:
        assert atb.last_error(), "返回 False 必须给出原因"
        return
    # 返回 True ⟹ 该 op 必须在 schema 表里（本次注册或此前已注册，二者皆可）
    names = {s.name for s in torch._C._jit_get_all_schemas()}  # type: ignore[attr-defined]
    assert "_C_ascend::get_masked_input_and_mask" in names, (
        "返回 True 但 schema 表里仍无 get_masked_input_and_mask（假 PASS）"
    )
