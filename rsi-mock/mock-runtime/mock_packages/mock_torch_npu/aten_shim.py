"""v0.30 PyTorch ATen / Tensor / Generator compatibility shim (MOCK_VLLM_030_COMPAT=1).

Isolates v0.30-specific PyTorch runtime adaptations behind ``MOCK_VLLM_030_COMPAT=1``
so pure ``mock-runtime`` self-tests remain untouched when unset, while real v0.30
execution paths (e.g. ``tensor.record_stream(FakeStream)``, ``torch.Generator("npu:0")``,
``aten::record_stream`` on PrivateUse1) work transparently on CPU-backed mock tensors.
"""

from __future__ import annotations

import os
from typing import Any

_INSTALLED = False


def install(torch_mod: Any | None = None) -> bool:
    """Install v0.30 ATen / Tensor / Generator shims when ``MOCK_VLLM_030_COMPAT=1``."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("MOCK_VLLM_030_COMPAT") != "1":
        return False

    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]

    from .npu_runtime import FakeStream

    # 1. Tensor.record_stream(stream): CPU tensors reject non-CUDA/FakeStream objects in PyTorch;
    #    in mock mode all tensors live on CPU, so record_stream with FakeStream is a safe no-op.
    orig_record_stream = getattr(torch_mod.Tensor, "record_stream", None)
    if orig_record_stream is not None and not getattr(orig_record_stream, "_mock_030_shim", False):
        def _safe_record_stream(self, stream, *args, **kwargs):
            if isinstance(stream, FakeStream) or getattr(self.device, "type", "") == "cpu":
                return None
            return orig_record_stream(self, stream, *args, **kwargs)

        _safe_record_stream._mock_030_shim = True  # type: ignore[attr-defined]
        try:
            torch_mod.Tensor.record_stream = _safe_record_stream
        except Exception:  # noqa: BLE001
            pass

    # 2. aten::record_stream on PrivateUse1 dispatch key
    try:
        lib = torch_mod.library.Library("aten", "IMPL", "PrivateUse1")
        lib.impl("record_stream", lambda self, stream: None)
    except Exception:  # noqa: BLE001
        pass

    # 3. torch.Generator(device="npu" / torch.device("npu", 0)) -> redirect to CPU Generator
    orig_gen = getattr(torch_mod, "Generator", None)
    if orig_gen is not None and not getattr(orig_gen, "_mock_030_shim", False):
        def _generator_wrapper(device: Any = "cpu"):
            dev_str = str(device).lower() if device is not None else "cpu"
            if dev_str.startswith(("npu", "privateuseone")):
                return orig_gen("cpu")
            return orig_gen(device)

        _generator_wrapper._mock_030_shim = True  # type: ignore[attr-defined]
        _generator_wrapper._orig_type = orig_gen  # type: ignore[attr-defined]
        try:
            torch_mod.Generator = _generator_wrapper
        except Exception:  # noqa: BLE001
            pass

    _INSTALLED = True
    return True
