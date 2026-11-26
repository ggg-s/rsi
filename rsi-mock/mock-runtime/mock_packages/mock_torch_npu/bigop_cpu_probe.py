"""CPU 大算子记账探针（任务 #407 前置取证，2026-10-20）。

目的：站在 mock 宗旨立场，找出「真机在 NPU 上算、mock 却落到 CPU 真算」的
裸 torch 标准大算子漏网点（不在 `_TENSOR_OPS` 覆盖范围内的那批：F.linear、
torch.matmul/mm/bmm/add/mul/einsum 等）。

行为：**只记账不改行为**（原算子照跑），对 CPU 张量 + numel 超阈的调用
记录 op 名、shape、字节数、首个业务调用栈，落到 JSONL。供分析哪些是
"真机 NPU 大计算"（应拦截）vs "mock 业务真计算"（不能拦）。

用法（容器内 E2E 生效）：sitecustomize 里 import 本模块并 env 开关。
"""
from __future__ import annotations

import json
import os
import time
import traceback

_installed = False
_LEDGER_EVENTS = 0

_OPS = ("matmul", "mm", "bmm", "add", "mul", "einsum", "addmm", "baddbmm")
_METHODS = ("matmul", "mm", "bmm", "add", "mul")


def threshold() -> int:
    """阈值：元素数（非字节）。0 = 关闭。"""
    v = os.environ.get("MOCK_BIGOP_CPU_PROBE_MIN_NUMEL", "0")
    try:
        return int(v)
    except ValueError:
        return 0


def ledger_path() -> str | None:
    p = os.environ.get("MOCK_BIGOP_CPU_PROBE_LEDGER", "")
    return p or None


def enabled() -> bool:
    return threshold() > 0 and ledger_path() is not None and os.environ.get(
        "MOCK_BIGOP_CPU_PROBE", "") == "1"


def _is_business_frame(fname: str) -> bool:
    """业务帧 = vllm/vllm_ascend 业务代码；排除 torch 内部、mock 包、sitecustomize。"""
    if "mock_packages" in fname or "mock_" in os.path.basename(fname):
        return False
    return "vllm" in fname and ("models" in fname or "layers" in fname
                                or "ops" in fname or "model" in fname)


def _capture_stack() -> list[str]:
    frames = []
    for line in traceback.extract_stack()[-14:]:
        fname = line.filename
        if _is_business_frame(fname) and len(frames) < 6:
            frames.append(f"{os.path.basename(fname)}:{line.lineno}")
    return frames


def _record(op: str, args: tuple, out_shape: tuple | None,
            nbytes: int, dt: float) -> None:
    global _LEDGER_EVENTS
    _LEDGER_EVENTS += 1
    rec = {
        "op": op,
        "args_shape": [list(getattr(a, "shape", [])) for a in args],
        "out_shape": (list(out_shape) if out_shape else None),
        "mbytes": round(nbytes / (1 << 20), 2),
        "cpu_ms": round(dt * 1000, 3),
        "stack": _capture_stack(),
        "ts": time.time(),
    }
    with open(ledger_path(), "a", encoding="utf-8") as f:  # type: ignore[arg-type]
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _maybe_record_tensor(op: str, res: object, args: tuple, dt: float) -> None:
    th = threshold()
    if th <= 0:
        return
    if not hasattr(res, "shape"):
        return
    shape = res.shape  # type: ignore[union-attr]
    numel = 1
    for s in shape:
        numel *= s
    if numel < th:
        return
    nbytes = numel * getattr(res, "element_size", lambda: 4)()  # type: ignore[arg-type]
    _record(op, args, tuple(shape), nbytes, dt)


def install() -> bool:
    """幂等安装。只包装超频 CPU 张量调用；不改变返回值。"""
    global _installed
    if _installed:
        return True
    if not enabled():
        return False
    import torch

    for name in _OPS:
        orig = getattr(torch, name, None)
        if orig is None or getattr(orig, "_mock_bigop_probe", False):
            continue

        def _wrap_fn(orig_fn, op_name):
            def _wrapped(*a, **k):
                t0 = time.perf_counter()
                r = orig_fn(*a, **k)
                dt = time.perf_counter() - t0
                _maybe_record_tensor(op_name, r, a[:4], dt)
                return r
            _wrapped._mock_bigop_probe = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch, name, _wrap_fn(orig, name))

    # F.linear 是 Linear 前向的主力（torch.nn.functional.linear）——单列覆盖。
    try:
        import torch.nn.functional as F
        for fname in ("linear",):
            forb = getattr(F, fname, None)
            if forb is None or getattr(forb, "_mock_bigop_probe", False):
                continue

            def _wrap_f(orig_f, f_op):
                def _wf(*a, **k):
                    t0 = time.perf_counter()
                    r = orig_f(*a, **k)
                    dt = time.perf_counter() - t0
                    _maybe_record_tensor(f_op, r, a[:4], dt)
                    return r
                _wf._mock_bigop_probe = True  # type: ignore[attr-defined]
                return _wf

            setattr(F, fname, _wrap_f(forb, fname))
    except Exception:  # noqa: BLE001 - F.linear 缺失不阻断
        pass

    for name in _METHODS:
        orig = getattr(torch.Tensor, name, None)
        if orig is None or getattr(orig, "_mock_bigop_probe", False):
            continue

        def _wrap_meth(orig_fn, op_name):
            def _wrapped(self, *a, **k):
                t0 = time.perf_counter()
                r = orig_fn(self, *a, **k)
                dt = time.perf_counter() - t0
                _maybe_record_tensor(op_name, r, (self,) + a[:3], dt)
                return r
            _wrapped._mock_bigop_probe = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch.Tensor, name, _wrap_meth(orig, name))

    _installed = True
    return True


def is_installed() -> bool:
    return _installed


def stats() -> dict:
    return {"events": _LEDGER_EVENTS, "threshold": threshold(), "enabled": enabled()}
