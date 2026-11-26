"""符号清单一致性测试（阶段 1 B1/C1 的固化回归门）。

★为什么需要：``_symbols.py`` 的清单必须与 ``lib/_decompile/`` 的扫描真源**逐项一致**，
漏 1 个即 ``import vllm_ascend`` 崩。本测试锁死这个约束，防止后续手工编辑漏项。

另锁死"B1 清单需补 ``npu_`` 前缀"这一命名约定（源码真实调用为 ``torch_npu.npu_<name>``）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_symbol_inventory.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO

# ★本模块全部用例读**上游真源码归档**（`vllm_src/` / `vllm_ascend_src/`）——
#   那是 mock 仓的前置条件。归档缺失时整模块 skip（环境未就位，不是代码缺陷）。
from _real_src_loader import require_real_src  # noqa: E402

require_real_src()
sys.path.insert(0, str(_REPO / "mock_packages"))

from mock_torch_npu._symbols import (  # noqa: E402
    C_ASCEND_OPS,
    TORCH_NPU_SYMBOLS,
    torch_npu_attr_name,
    torch_npu_attr_names,
)

_DECOMPILE = _REPO / "lib" / "_decompile"

# ★C++ 注册表补入的 11 项（2026-09-18 主代理逐 op 亲验 torch_binding.cpp）
_CPP_ONLY_11 = (
    "compressor_metadata_out",
    "get_masked_input_and_mask",
    "get_npu_storage_shape",
    "grouped_matmul_swiglu_quant",
    "indexer_compress_epilog",
    "moe_grouped_matmul",
    "npu_hc_pre",
    "npu_hc_pre_inv_rms",
    "npu_hc_pre_sinkhorn",
    "npu_load_index_kv_cache",
    "swap_blocks",
)


def _read_list(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def test_b1_manifest_matches_source() -> None:
    """B1 的 54 符号清单须与扫描真源逐项、按序一致。"""
    src = _read_list(_DECOMPILE / "_vllm_ascend_used_torch_npu_ops.txt")
    assert len(src) == 54, f"扫描真源行数变了: {len(src)}"
    assert src == list(TORCH_NPU_SYMBOLS), (
        "B1 清单与真源不一致；差异: "
        f"{sorted(set(src) ^ set(TORCH_NPU_SYMBOLS))}"
    )


def test_c1_manifest_is_superset_of_archive() -> None:
    """C1 清单须**包含**归档 64 项，且**恰好**多出 11 个 C++ 侧 op。

    2026-09-18 修正：原口径"== 归档 64"错误——归档只覆盖 vllm Python 层
    **实际调用**的 op，漏掉 11 个 Python 层未调用但 C++ 侧注册的 op
    （含 ``swap_blocks``）。mock 要求 ``torch.ops._C_ascend.*`` **全部可解析**
    （通用逼真度），故取三源并集 = 75。
    """
    src = _read_list(_DECOMPILE / "_vllm_ascend_used_C_ascend_ops.txt")
    assert len(src) == 64, f"扫描真源行数变了: {len(src)}"

    manifest = set(C_ASCEND_OPS)
    missing_from_manifest = set(src) - manifest
    assert not missing_from_manifest, (
        f"C1 清单漏了归档项: {sorted(missing_from_manifest)}"
    )

    extra = manifest - set(src)
    assert extra == set(_CPP_ONLY_11), (
        "C1 清单相对归档的增量应为 C++ 注册表补入的 11 项；实际差异: "
        f"{sorted(extra ^ set(_CPP_ONLY_11))}"
    )
    assert len(C_ASCEND_OPS) == 75, f"C1 总数应为 75，实际 {len(C_ASCEND_OPS)}"
    assert len(set(C_ASCEND_OPS)) == 75, "C1 清单含重复项"


def test_c1_manifest_covers_cpp_registry() -> None:
    """C1 清单须覆盖 ``csrc/torch_binding.cpp`` 注册的全部 op（防再漏）。

    ★口径：``ops.def(`` **调用 69 次**，但**唯一 op 名 67**（差 2 = ``chunk_gated_delta_rule_fwd_h``
    / ``chunk_fwd_o`` 各注册 2 次，310P 分支重复）。
    """
    import re

    cpp = _REPO / "vllm_ascend_src" / "csrc" / "torch_binding.cpp"
    text = cpp.read_text()

    n_calls = text.count("ops.def(")
    assert n_calls == 69, f"ops.def( 调用次数变了: {n_calls}"

    names = set(re.findall(r'ops\.def\([^"]*"([A-Za-z_][A-Za-z0-9_]*)\(', text))
    assert len(names) == 67, f"C++ 唯一 op 名数变了: {len(names)}"

    missing = names - set(C_ASCEND_OPS)
    assert not missing, f"C1 清单漏了 C++ 注册 op: {sorted(missing)}"


def test_b1_attr_names_have_npu_prefix() -> None:
    """B1 清单的裸名映射后必须全部带 ``npu_`` 前缀（源码真实调用形态）。"""
    attrs = torch_npu_attr_names()
    assert len(attrs) == 54
    assert all(a.startswith("npu_") for a in attrs), (
        "存在未补 npu_ 前缀的名字: "
        f"{[a for a in attrs if not a.startswith('npu_')]}"
    )


@pytest.mark.parametrize("bare,expected", [
    ("add_rms_norm", "npu_add_rms_norm"),
    ("rms_norm", "npu_rms_norm"),
    ("sign_bits_unpack", "npu_sign_bits_unpack"),
    ("npu_already", "npu_already"),     # 已带前缀不重复加
])
def test_attr_name_mapping(bare: str, expected: str) -> None:
    assert torch_npu_attr_name(bare) == expected


def test_real_source_call_shape() -> None:
    """抽查源码里确以 ``torch_npu.npu_<name>`` 调用（防清单形式被误改）。"""
    hits = 0
    for py in (_REPO / "vllm_ascend_src" / "vllm_ascend").rglob("*.py"):
        text = py.read_text(errors="ignore")
        for name in ("npu_add_rms_norm", "npu_rms_norm", "npu_swiglu"):
            if f"torch_npu.{name}(" in text:
                hits += 1
    assert hits > 0, "源码中未找到 torch_npu.npu_* 调用形态，需复核清单命名约定"


def test_npu_top_k_top_p_contract_registered() -> None:
    """随机采样（temperature>0）路径必须注册真实现（50-47 外部压测暴露）。

    ``vllm bench serve`` 默认不带 temperature ⟹ 服务端默认 1.0 ⟹
    ``AscendTopKTopPSampler.forward_native`` 非 greedy 分支调
    ``torch_npu.npu_top_k_top_p``（sampler.py:296/291）；此算子长期只有
    MagicMock stub，仅 temp=0（greedy）e2e 从不经过 ⟹ 盲区崩。
    ★本机（无 CUDA、不 import torch）只锁**契约表登记 + B1 清单登记**；
      **运行时契约正确性由容器 E2E 权威验证**（bench bs-glm 随机采样真跑）。
    """
    from mock_torch_npu import npu_op_contracts

    fn = npu_op_contracts._build_contracts().get("npu_top_k_top_p")
    assert fn is not None, "npu_top_k_top_p 契约缺失（随机采样路径会崩）"
    assert callable(fn)
    assert "top_k_top_p" in TORCH_NPU_SYMBOLS