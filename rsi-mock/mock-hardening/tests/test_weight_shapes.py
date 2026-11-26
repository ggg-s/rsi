"""J3 shape 推导测试（结构参数全真值，公式以真源码为权威）。

公式源：``vllm_src/vllm/models/deepseek_v4/attention.py:194-230``（MLA）
+ ``.../xpu/model.py:841-842``（mHC）+ ``.../xpu/model.py:319-350``（expert 模型侧）。

运行：
    cd mock_910b && python3 -m pytest mock_packages/tests/test_weight_shapes.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from _paths import MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO
sys.path.insert(0, str(_REPO / "mock_packages"))

from mock_torch_npu.weight_gen import derive_all_names  # noqa: E402
from mock_torch_npu.weight_shapes import shapes_for_config  # noqa: E402

_CONFIG = _REPO / "tb" / "golden" / "dsv4_config" / "DeepSeek-V4-Flash-w8a8-mtp.config.json"


@pytest.fixture(scope="module")
def cfg() -> dict:
    if not _CONFIG.exists():
        pytest.skip(f"真 config 未归档: {_CONFIG}")
    return json.loads(_CONFIG.read_text())


@pytest.fixture(scope="module")
def shapes(cfg: dict) -> dict:
    return shapes_for_config(cfg)


def test_every_name_has_shape(cfg: dict, shapes: dict) -> None:
    """★每个权重名都必须有 shape（不能留空 tuple）。"""
    missing = [n for n in derive_all_names(cfg) if n not in shapes]
    assert not missing, f"缺 shape 的名: {missing[:10]}"
    empty = [n for n, s in shapes.items() if not s]
    assert not empty, f"shape 为空: {empty[:10]}"


def test_mla_shapes_match_source(shapes: dict) -> None:
    """MLA 投影 shape（``attention.py:194-230``）。"""
    assert shapes["layers.0.attn.wq_a.weight"] == (1024, 4096)      # (q_lora, H)
    assert shapes["layers.0.attn.wkv.weight"] == (512, 4096)        # (head_dim, H)
    assert shapes["layers.0.attn.wq_b.weight"] == (64 * 512, 1024)  # (n_heads*head_dim, q_lora)
    assert shapes["layers.0.attn.wo_a.weight"] == (8 * 1024, 64 * 512 // 8)
    assert shapes["layers.0.attn.wo_b.weight"] == (4096, 8 * 1024)


def test_mhc_shapes_match_source(shapes: dict) -> None:
    """mHC shape（``xpu/model.py:841-842``：mix_hc=(2+hc_mult)*hc_mult=24，hc_dim=hc_mult*H=16384）。"""
    for pfx in ("layers.0.hc_attn", "layers.0.hc_ffn"):
        assert shapes[f"{pfx}_base"] == (24,), pfx
        assert shapes[f"{pfx}_fn"] == (24, 16384), pfx
        assert shapes[f"{pfx}_scale"] == (3,), pfx      # model.py:871 `torch.empty(3)`
    # ★head 侧 scale 是 (1,)，与层内不同（model.py:1023 `torch.empty(1)`）
    assert shapes["hc_head_base"] == (24,)
    assert shapes["hc_head_fn"] == (24, 16384)
    assert shapes["hc_head_scale"] == (1,)


def test_gate_shapes(shapes: dict) -> None:
    """gate 行数 = n_routed_experts = 256。"""
    assert shapes["layers.0.ffn.gate.weight"] == (256, 4096)
    assert shapes["layers.0.ffn.gate.tid2eid"] == (256, 4096)
    assert shapes["layers.3.ffn.gate.bias"] == (256,)


def test_expert_shapes_are_checkpoint_side(shapes: dict) -> None:
    """experts 的 **checkpoint 侧** shape（未合并/未分片；模型侧见 ``xpu/model.py:319``）。"""
    I, H = 2048, 4096
    assert shapes["layers.0.ffn.experts.0.w1.weight"] == (I, H)   # gate 投影
    assert shapes["layers.0.ffn.experts.0.w2.weight"] == (H, I)   # down 投影
    assert shapes["layers.0.ffn.experts.0.w3.weight"] == (H, I)   # up 投影


def test_indexer_and_compressor_shapes(shapes: dict) -> None:
    """Indexer（仅 compress4）/ Compressor（非 dense）。"""
    idx_hd, idx_nh = 128, 64
    assert shapes["layers.2.attn.indexer.weights_proj.weight"] == (idx_nh, 4096)
    assert shapes["layers.2.attn.indexer.wq_b.weight"] == (idx_nh * idx_hd, 1024)
    assert shapes["layers.2.attn.compressor.wkv.weight"] == (512, 4096)


def test_dense_layer_has_no_compressor(shapes: dict) -> None:
    """dense 层（层 0/1，cr=0）**不得**有 compressor/indexer 权重。"""
    assert "layers.0.attn.compressor.wkv.weight" not in shapes
    assert "layers.1.attn.indexer.weights_proj.weight" not in shapes
    # 非 dense 层应有
    assert "layers.2.attn.compressor.wkv.weight" in shapes