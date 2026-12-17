"""v0.30 PyTorch ATen / Tensor / Generator compatibility shim (MOCK_VLLM_030_COMPAT=1).

Isolates v0.30-specific PyTorch runtime adaptations behind ``MOCK_VLLM_030_COMPAT=1``
so pure ``mock-runtime`` self-tests remain untouched when unset, while real v0.30
execution paths (e.g. ``tensor.record_stream(FakeStream)``, ``torch.Generator("npu:0")``,
``aten::record_stream`` on PrivateUse1) work transparently on CPU-backed mock tensors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_INSTALLED = False
_LIB_KEEPALIVE: list[Any] = []


def _register_v030_c_ascend_ops(torch_mod: Any) -> None:
    """Auto-bridge any v0.30+ `_C_ascend` ops defined in active `csrc/torch_binding.cpp` not in prebuilt `.so`."""
    try:
        from torch.library import Library
        from .ascend_c_atb_schemas import _extract_def_schemas
    except Exception:
        return

    try:
        existing = {s.name for s in torch_mod._C._jit_get_all_schemas()}
    except Exception:
        return
    if not any(name.startswith("_C_ascend::") for name in existing):
        return

    cpp_candidates: list[Path] = []
    for entry in list(sys.path):
        if not entry:
            continue
        cand = Path(entry) / "csrc" / "torch_binding.cpp"
        if cand.is_file() and cand not in cpp_candidates:
            cpp_candidates.append(cand)
    if not cpp_candidates:
        return

    frag = Library("_C_ascend", "FRAGMENT")
    impl_cpu = Library("_C_ascend", "IMPL", "CPU")
    impl_npu = Library("_C_ascend", "IMPL", "PrivateUse1")
    impl_meta = Library("_C_ascend", "IMPL", "Meta")
    _LIB_KEEPALIVE.extend([frag, impl_cpu, impl_npu, impl_meta])

    def _rms_norm_cast(x, gamma, epsilon=1e-6):
        xf = x.to(torch_mod.float32)
        rms = torch_mod.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(epsilon))
        y_fp32 = xf * rms * gamma.to(torch_mod.float32)
        return y_fp32.to(x.dtype), y_fp32

    def _qli_v2_meta(
        num_heads_q, num_heads_k, head_dim, topk, quant_mode, *,
        cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
        cmp_residual_k=None, batch_size=0, max_seqlen_q=0, max_seqlen_k=0,
        layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1, device="npu",
    ):
        ref_dev = cu_seqlens_q.device if cu_seqlens_q is not None else "cpu"
        return torch_mod.zeros((1024,), dtype=torch_mod.int32, device=ref_dev)

    def _qli_v2(
        query, key, weights, query_dequant_scale, key_dequant_scale,
        topk, quant_mode, *,
        cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
        cmp_residual_k=None, block_table=None, output_idx_offset=None, metadata=None,
        max_seqlen_q=-1, layout_q="TND", layout_k="PA_BBND",
        mask_mode=3, cmp_ratio=4, return_value=0,
    ):
        kh = key.shape[1] if layout_k == "TND" else key.shape[2]
        out_sz = (query.shape[0], query.shape[1], kh, int(topk)) if layout_q == "BSND" else (query.shape[0], kh, int(topk))
        idx = torch_mod.zeros(out_sz, dtype=torch_mod.int32, device=query.device)
        vals = torch_mod.zeros(out_sz if return_value else (0,), dtype=torch_mod.bfloat16, device=query.device)
        return idx, vals

    def _get_phys_dev(user_device_id: int) -> int:
        return int(user_device_id)

    def _scatter_nd_sk(var, indices, update):
        return None

    def _scatter_pa_kv(key, value, key_cache, value_cache, slot_mapping, *, cache_mode="Norm", scatter_mode="None"):
        return None

    custom_impls = {
        "npu_rms_norm_cast": _rms_norm_cast,
        "npu_quant_lightning_indexer_v2_metadata": _qli_v2_meta,
        "npu_quant_lightning_indexer_v2": _qli_v2,
        "get_physical_device_id": _get_phys_dev,
        "npu_scatter_nd_update_sk": _scatter_nd_sk,
        "npu_scatter_pa_kv_cache": _scatter_pa_kv,
    }

    for cpp in cpp_candidates:
        try:
            schemas = _extract_def_schemas(cpp.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        for sc in schemas:
            op_name = sc.split("(", 1)[0].strip()
            full_name = f"_C_ascend::{op_name}"
            if full_name in existing:
                continue
            try:
                frag.define(sc)
                existing.add(full_name)
            except Exception:
                continue
            fn = custom_impls.get(op_name)
            if fn is None:
                ret = sc.split("->", 1)[1].strip() if "->" in sc else "()"
                if ret == "()":
                    fn = lambda *a, **kw: None
                elif ret == "int":
                    fn = lambda *a, **kw: 0
                elif ret == "bool":
                    fn = lambda *a, **kw: False
                elif ret.startswith("("):
                    arity = ret.count("Tensor")
                    fn = (lambda n: (lambda *a, **kw: tuple(
                        (a[0].clone() if (a and isinstance(a[0], torch_mod.Tensor)) else torch_mod.zeros((1,)))
                        for _ in range(max(1, n))
                    )))(arity)
                else:
                    fn = lambda *a, **kw: (
                        a[0].clone() if (a and isinstance(a[0], torch_mod.Tensor)) else torch_mod.zeros((1,))
                    )
            for lib in (impl_cpu, impl_npu, impl_meta):
                try:
                    lib.impl(op_name, fn)
                except Exception:
                    pass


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
    #    Must remain a real `type` so PEP 604 `torch.Generator | None` and `isinstance(..., torch.Generator)` work.
    orig_gen = getattr(torch_mod, "Generator", None)
    if orig_gen is not None and not getattr(orig_gen, "_mock_030_shim", False):
        class _GeneratorMeta(type):
            def __instancecheck__(cls, instance: Any) -> bool:
                return isinstance(instance, orig_gen)

            def __subclasscheck__(cls, subclass: type) -> bool:
                return subclass is cls or issubclass(subclass, orig_gen)

        class _GeneratorProxy(metaclass=_GeneratorMeta):
            _mock_030_shim = True
            _orig_type = orig_gen

            def __new__(cls, device: Any = "cpu"):
                dev_str = str(device).lower() if device is not None else "cpu"
                if dev_str.startswith(("npu", "privateuseone")):
                    return orig_gen("cpu")
                return orig_gen(device)

        try:
            torch_mod.Generator = _GeneratorProxy
        except Exception:  # noqa: BLE001
            pass

    _register_v030_c_ascend_ops(torch_mod)

    # 4. Standard GQA attention & RoPE return-arity contracts on torch_npu (prevents MagicMock 0-tuple unpack)
    tn_mod = sys.modules.get("torch_npu")
    if tn_mod is not None and getattr(tn_mod, "_mock_stub", False):
        def _fia_contract(*args: Any, **kwargs: Any):
            q = args[0] if args else kwargs.get("query")
            if not isinstance(q, torch_mod.Tensor):
                q = torch_mod.zeros((1, 1, 1), dtype=torch_mod.float16)
            out_t = torch_mod.zeros_like(q)
            lse_t = torch_mod.zeros((1,), dtype=torch_mod.float32, device=q.device)
            return out_t, lse_t

        for _attn_op in (
            "npu_fused_infer_attention_score",
            "npu_fused_infer_attention_score_v2",
            "npu_prompt_flash_attention",
            "npu_fusion_attention",
        ):
            setattr(tn_mod, _attn_op, _fia_contract)

        def _rope_pair_contract(*args: Any, **kwargs: Any):
            q = args[0] if args else kwargs.get("query")
            k = args[1] if len(args) > 1 else kwargs.get("key", q)
            qo = q.clone() if isinstance(q, torch_mod.Tensor) else torch_mod.zeros((1,))
            ko = k.clone() if isinstance(k, torch_mod.Tensor) else qo.clone()
            return qo, ko

        setattr(tn_mod, "npu_apply_rotary_pos_emb", _rope_pair_contract)

    # 5. CPU-only Triton no-hardware guard: if a warmup/unregistered Triton kernel falls through
    #    to Ascend NPU binary compilation without physical NPU hardware (`get_arch` NULL), no-op safely
    #    while preserving all registered CPU kernels and contract-guard exceptions.
    try:
        import inspect
        from . import triton_cpu_kernels as _tck
        _tck.install()
        for _kname, _kfn in list(_tck._CPU_KERNELS.items()):
            if getattr(_kfn, "_mock_030_arity_wrapped", False):
                continue
            _sig = inspect.signature(_kfn)
            if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in _sig.parameters.values()):
                continue
            _max_pos = sum(
                1 for p in _sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )

            def _wrap_kfn(*a: Any, _orig: Any = _kfn, _n: int = _max_pos, **kw: Any):
                return _orig(*a[:_n], **kw)

            _wrap_kfn._mock_030_arity_wrapped = True  # type: ignore[attr-defined]
            _tck._CPU_KERNELS[_kname] = _wrap_kfn

        from triton.runtime.jit import JITFunction
        _cur_jit_run = JITFunction.run
        if not getattr(_cur_jit_run, "_mock_030_nohw_guard", False):
            def _nohw_safe_jit_run(self, *args: Any, **kwargs: Any):
                try:
                    return _cur_jit_run(self, *args, **kwargs)
                except Exception as exc:
                    msg = str(exc)
                    if "get_arch" in msg or "ConvertLinalgRToBinary" in msg:
                        return None
                    raise

            _nohw_safe_jit_run._mock_030_nohw_guard = True  # type: ignore[attr-defined]
            _nohw_safe_jit_run._mock_f41_wrapped = True  # type: ignore[attr-defined]
            JITFunction.run = _nohw_safe_jit_run  # type: ignore[assignment]
    except Exception:  # noqa: BLE001
        pass

    _INSTALLED = True
    return True
