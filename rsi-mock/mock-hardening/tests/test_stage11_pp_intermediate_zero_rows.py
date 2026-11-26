"""PP 段间 intermediate 0 行 → `sync_and_slice` 缺 guard 回归门（2026-10-21，循环 B #428 / UP-009）。

真源码 `vllm_ascend/worker/model_runner_v1.py:2889-2918` 的
`NPUModelRunner.sync_and_slice_intermediate_tensors`（`:2907` 崩溃行）在
「PP 中段被调度 nt>0，但前段发来的 intermediate 为 0 行」时**无 0 行 guard**，直接
`self.intermediate_tensors[k][:copy_len].copy_(v[:copy_len])` ⟹ RuntimeError。

本文件用 `ast` 抽真函数体（同 SC6/T2 手法，执行的是真源码函数体、只绕 import 链），
构造 (nt=4, sp=True, tp=2 → copy_len=2 → 源 0 行) 断言**当前上游行为 = 崩**；
另测 sp=False 时 copy_len=nt 亦崩（SP 只改 copy_len 数值、不消灭崩溃）⟹ 钉死「缺 guard 属实」。

★`IntermediateTensors` 用协议忠实的最小桩（真类接口 = `tensors` dict + `items` +
  下标读写，见 vllm `v1/utils.py`/`vllm/sequence.py`）；**张量是真 torch 张量**，
  故 `copy_`/切片语义全真。上游若修复（加 `min` 保护或「0 行源跳过 copy」），
  本测试须同步改为「不崩」——这正是回归门的价值。
"""

import ast
import sys
from pathlib import Path

import pytest
import torch

tests_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(tests_dir))
sys.path.insert(0, str(tests_dir.parent))

from _real_src_loader import VLLM_ASCEND_SRC, require_real_src  # noqa: E402

# ★跨契约用例的前置条件：上游真源码归档（mock 仓的 `vllm_ascend_src/`）。
#   缺归档 ⟹ 整模块 skip（环境未就位，不是被测代码缺陷）。
require_real_src()

_SRC = VLLM_ASCEND_SRC / "vllm_ascend/worker/model_runner_v1.py"
_FN = "sync_and_slice_intermediate_tensors"


class _StubIT:
    """协议忠实的最小 `IntermediateTensors`（真类靠 `tensors` dict 承载）。

    真类还带 shape 断言/注册等，但本函数体只用：`.tensors`、`.items()`、
    `it[k]`（getitem）、`it[k]=...`（setitem）——全部按真协议实现。
    """

    def __init__(self, tensors):
        self.tensors = dict(tensors)

    def items(self):
        return self.tensors.items()

    def __getitem__(self, k):
        return self.tensors[k]

    def __setitem__(self, k, v):
        self.tensors[k] = v

    def __iter__(self):
        return iter(self.tensors)


class _Cfg:
    def __init__(self, tp: int):
        self.parallel_config = type("P", (), {"tensor_parallel_size": tp})()


class _Host:
    def __init__(self, tp: int, buf_rows: int = 2048):
        self.vllm_config = _Cfg(tp)
        base = torch.zeros(buf_rows, 6144, dtype=torch.float32)
        self.intermediate_tensors = _StubIT(
            {"hidden_states": base, "residual": base.clone()}
        )


def _extract_sync_slice():
    tree = ast.parse(_SRC.read_text())
    fn_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == _FN:
            fn_node = node
            break
    assert fn_node is not None, f"{_SRC} 里未找到 {_FN}"
    ns: dict = {
        "enable_sp": lambda: _SP_FLAG["v"],
        "IntermediateTensors": _StubIT,
    }
    code = compile(ast.Module(body=[fn_node], type_ignores=[]), str(_SRC), "exec")
    exec(code, ns)  # noqa: S102 - 执行的是真源码函数体
    return ns[_FN]


_SP_FLAG: dict = {"v": True}
_TP = 2
_SYNC_SLICE = _extract_sync_slice()


def _it_0rows():
    z = torch.zeros(0, 6144, dtype=torch.float32)
    return _StubIT({"hidden_states": z, "residual": z.clone()})


def _it_nrows(n: int):
    x = torch.arange(n * 6144, dtype=torch.float32).reshape(n, 6144)
    return _StubIT({"hidden_states": x, "residual": x.clone()})


def test_zero_row_source_crashes_when_sp_on():
    """【承重】sp=True 时 copy_len=(4+2-1)//2=2，源 0 行 ⟹ 真函数体必须崩。

    即 UP-009 崩溃点的最小确定性复刻（当前上游行为 = 无 guard ⟹ RuntimeError）。
    """
    _SP_FLAG["v"] = True
    with pytest.raises(RuntimeError, match="size of tensor a"):
        _SYNC_SLICE(_Host(_TP), num_tokens=4, intermediate_tensors=_it_0rows(),
                    sync_self=True)


def test_zero_row_source_crashes_when_sp_off():
    """sp=False 时 copy_len=nt=4，源 0 行 ⟹ 仍崩。

    证明「SP 只改 copy_len 数值、不消灭崩溃」：缺 guard 与 SP 开关无关。
    """
    _SP_FLAG["v"] = False
    with pytest.raises(RuntimeError, match="size of tensor a"):
        _SYNC_SLICE(_Host(_TP), num_tokens=4, intermediate_tensors=_it_0rows(),
                    sync_self=True)


def test_normal_shapes_return_sliced_rows():
    """正常形状：源 4 行、nt=4、sp=True ⟹ 返回切片 2 行（copy_len 算术钉死）。

    证明抽取的函数体运行正确（崩是 0 行源的专属行为，非抽取失真）。
    """
    _SP_FLAG["v"] = True
    out = _SYNC_SLICE(_Host(_TP), num_tokens=4, intermediate_tensors=_it_nrows(4),
                      sync_self=True)
    rows = {k: tuple(v.shape) for k, v in out.items()}
    assert rows == {"hidden_states": (2, 6144), "residual": (2, 6144)}, rows


def test_copy_len_scales_with_odd_nt_sp():
    """sp=True 时 copy_len 上取整：nt=5 → (5+2-1)//2=3；无 0 行时存活。"""
    _SP_FLAG["v"] = True
    out = _SYNC_SLICE(_Host(_TP), num_tokens=5, intermediate_tensors=_it_nrows(5),
                      sync_self=True)
    assert tuple(out["hidden_states"].shape) == (3, 6144)


def test_zero_row_source_crashes_even_single_token_nt1():
    """nt=1（单 token PP 步骤）sp=True → copy_len=(1+2-1)//2=1，源 0 行 ⟹ 仍崩。

    即使「中段 1 token、前段 0 行」也不逃过崩溃 ⟹ 0 行 guard 必须加。
    ★消息形态与 nt=4 不同：copy_len=1 vs 0 时 torch 报的是「output with shape
      [1,...] doesn't match the broadcast shape [0,...]」，仍是同源无 guard `copy_`
      的 RuntimeError（缺 guard 与消息措辞无关）。
    """
    _SP_FLAG["v"] = True
    with pytest.raises(RuntimeError):
        _SYNC_SLICE(_Host(_TP), num_tokens=1, intermediate_tensors=_it_0rows(),
                    sync_self=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
