"""J3 正确性锚点：推导的假权重名集合必须与**真索引逐名一致**。

★为什么这是最强判据：权重**名字**决定 vllm ``load_weights`` 的代码路径与执行次数
（SR15"执行次数必须和硬件一样"）。名字集合完全一致 ⟹ 路径/次数与硬件一致。

真值来源：``fake_model/quant_model_weights.safetensors.index.json``（199 只读采集，103176 名）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_weight_names_match_real.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "mock_packages"))

from mock_torch_npu.weight_gen import (  # noqa: E402
    compare_with_real,
    derive_all_names,
    load_real_names,
)

_INDEX = _REPO / "fake_model" / "quant_model_weights.safetensors.index.json"
_CONFIG = _REPO / "tb" / "golden" / "dsv4_config" / "DeepSeek-V4-Flash-w8a8-mtp.config.json"


@pytest.fixture(scope="module")
def real_names() -> list[str]:
    if not _INDEX.exists():
        pytest.skip(f"真索引未归档: {_INDEX}")
    return load_real_names(_INDEX)


@pytest.fixture(scope="module")
def cfg() -> dict:
    if not _CONFIG.exists():
        pytest.skip(f"真 config 未归档: {_CONFIG}")
    return json.loads(_CONFIG.read_text())


def test_derived_names_exactly_match_real(real_names: list[str], cfg: dict) -> None:
    """★核心断言：推导名集合与真索引**零差集**（缺 0 / 多 0）。"""
    r = compare_with_real(cfg, real_names)
    assert r["real"] == 103176, f"真索引名数变了: {r['real']}"
    assert r["missing_total"] == 0, f"缺失 {r['missing_total']} 个，样例: {r['missing']}"
    assert r["extra_total"] == 0, f"多余 {r['extra_total']} 个，样例: {r['extra']}"
    assert r["derived"] == r["real"]


def test_no_phantom_layer_43(real_names: list[str], cfg: dict) -> None:
    """★防 phantom 层：不得产出 ``layers.43.*``（循环上界 = num_hidden_layers = 43）。"""
    derived = set(derive_all_names(cfg))
    assert not any(n.startswith("layers.43.") for n in derived), "出现了 phantom layers.43.*"
    assert not any(n.startswith("layers.43.") for n in real_names)


def test_gate_variant_counts(cfg: dict) -> None:
    """gate 变体：``tid2eid`` 恰 3 个（层 0/1/2），``bias`` 恰 40 个（层 3-42）。"""
    import re

    derived = derive_all_names(cfg)
    tid = [n for n in derived if re.match(r"^layers\.\d+\.ffn\.gate\.tid2eid$", n)]
    bias = [n for n in derived if re.match(r"^layers\.\d+\.ffn\.gate\.bias$", n)]
    assert len(tid) == 3, f"tid2eid 应为 3，实际 {len(tid)}"
    assert len(bias) == 40, f"bias 应为 40，实际 {len(bias)}"
    # 二选一：同层不得同时有 tid2eid 与 bias
    tid_layers = {int(re.match(r"^layers\.(\d+)\.", n).group(1)) for n in tid}
    bias_layers = {int(re.match(r"^layers\.(\d+)\.", n).group(1)) for n in bias}
    assert not (tid_layers & bias_layers), "同层同时出现 tid2eid 与 bias"


def test_layer_kind_distribution(cfg: dict) -> None:
    """三类层数：dense 2 / Compress-4 21 / Compress-128 20。"""
    from collections import Counter

    from mock_torch_npu.weight_gen import layer_kind

    kinds = Counter(layer_kind(cfg["compress_ratios"][i])
                    for i in range(cfg["num_hidden_layers"]))
    assert kinds["dense"] == 2, kinds
    assert kinds["compress4"] == 21, kinds
    assert kinds["compressN"] == 20, kinds


def test_compress_ratios_has_44_entries(cfg: dict) -> None:
    """``compress_ratios`` 长度 44（> num_hidden_layers 43），末项属 MTP 不参与主层循环。"""
    assert len(cfg["compress_ratios"]) == 44
    assert cfg["num_hidden_layers"] == 43