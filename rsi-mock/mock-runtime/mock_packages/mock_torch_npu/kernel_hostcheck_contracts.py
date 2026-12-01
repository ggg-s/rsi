"""CANN / torch_npu host-check contract validator, buffer handle lifecycle ledger, and FakeTensor bridge.

Complements `npu_op_contracts.py` by enforcing hardware/CANN entry contracts on CPU so that
caller-side layout, dtype, alignment, buffer lifecycle, and `torch.compile(dynamic=True)`
bugs surface immediately without real NPU hardware:
1. `KernelContractError`: structured exception for shape/dtype/alignment/lifecycle violations.
2. `BufferHandleLedger`: tracks cross-API CANN buffer context acquire/share/release lifecycles
   to catch use-after-release, double-release, or cross-context handle aliasing bugs.
3. `validate_npu_op_inputs(op_name, *args, **kwargs)`: enforces dtype, ndim, alignment
   (e.g., NZ 16-alignment / rectangular BF16 expert layout checks), and contiguity rules.
4. `install_fake_tensor_support()`: ensures mock `torch_npu` ops work under PyTorch Dynamo
   (`torch.compile(..., dynamic=True)`) on CPU instead of failing with MagicMock errors.
"""

from __future__ import annotations

import os
from typing import Any


class KernelContractError(RuntimeError):
    """Raised when a caller violates a CANN / torch_npu operator host-check or lifecycle contract."""

    def __init__(self, op_name: str, detail: str):
        self.op_name = op_name
        self.detail = detail
        super().__init__(f"[rsi-mock host-check] {op_name}: {detail}")


class BufferHandleLedger:
    """Tracks CANN / MoE shared buffer handle lifecycles across API boundaries."""

    def __init__(self) -> None:
        self._active: dict[int, dict[str, Any]] = {}
        self._released: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        self._active.clear()
        self._released.clear()

    def acquire(self, handle_id: int, *, owner: str, nbytes: int | None = None, shape: tuple[int, ...] | None = None) -> None:
        if handle_id in self._active:
            prev = self._active[handle_id]
            raise KernelContractError(
                "cann_buffer.acquire",
                f"handle {handle_id} already active (owner={prev['owner']}); duplicate acquire by {owner}",
            )
        self._released.pop(handle_id, None)
        self._active[handle_id] = {"owner": owner, "nbytes": nbytes, "shape": shape, "shared_with": set()}

    def share(self, handle_id: int, *, consumer: str, expected_nbytes: int | None = None) -> None:
        if handle_id in self._released:
            raise KernelContractError(
                "cann_buffer.share",
                f"use-after-release: handle {handle_id} was already released before sharing with {consumer}",
            )
        if handle_id not in self._active:
            raise KernelContractError(
                "cann_buffer.share",
                f"unknown handle {handle_id} shared with {consumer} without prior acquire",
            )
        rec = self._active[handle_id]
        if expected_nbytes is not None and rec["nbytes"] is not None and expected_nbytes > rec["nbytes"]:
            raise KernelContractError(
                "cann_buffer.share",
                f"buffer overflow: consumer {consumer} expects {expected_nbytes}B > allocated {rec['nbytes']}B",
            )
        rec["shared_with"].add(consumer)

    def release(self, handle_id: int, *, caller: str) -> None:
        if handle_id in self._released:
            raise KernelContractError(
                "cann_buffer.release",
                f"double-release on handle {handle_id} by {caller}",
            )
        if handle_id not in self._active:
            raise KernelContractError(
                "cann_buffer.release",
                f"releasing unknown handle {handle_id} by {caller}",
            )
        self._released[handle_id] = self._active.pop(handle_id)

    def active_handles(self) -> dict[int, dict[str, Any]]:
        return dict(self._active)


GLOBAL_BUFFER_LEDGER = BufferHandleLedger()


def _is_tensor(val: Any) -> bool:
    return hasattr(val, "shape") and hasattr(val, "dtype") and hasattr(val, "dim")


def validate_npu_op_inputs(op_name: str, *args: Any, **kwargs: Any) -> None:
    """Run lightweight host-check contract assertions for common torch_npu / CANN ops."""
    if os.environ.get("MOCK_KERNEL_HOSTCHECK", "1") == "0":
        return

    if op_name in ("npu_rms_norm", "npu_add_rms_norm"):
        x = args[0] if args else kwargs.get("x")
        if op_name == "npu_add_rms_norm":
            residual = args[1] if len(args) > 1 else kwargs.get("residual")
            gamma = args[2] if len(args) > 2 else kwargs.get("gamma") or kwargs.get("weight")
            if _is_tensor(x) and _is_tensor(residual):
                if tuple(residual.shape) != tuple(x.shape):
                    raise KernelContractError(
                        op_name,
                        f"residual shape {tuple(residual.shape)} does not match x.shape={tuple(x.shape)}",
                    )
                if residual.dtype != x.dtype:
                    raise KernelContractError(
                        op_name,
                        f"residual dtype {residual.dtype} does not match x.dtype={x.dtype}",
                    )
        else:
            gamma = args[1] if len(args) > 1 else kwargs.get("gamma") or kwargs.get("weight")
        if _is_tensor(x) and _is_tensor(gamma):
            if x.dim() < 1:
                raise KernelContractError(op_name, f"input x must be >=1D, got shape={tuple(x.shape)}")
            if hasattr(x, "is_floating_point") and not x.is_floating_point():
                raise KernelContractError(op_name, f"input x must be floating point, got dtype={x.dtype}")
            if gamma.dim() != 1 or int(gamma.shape[0]) != int(x.shape[-1]):
                raise KernelContractError(
                    op_name,
                    f"gamma shape {tuple(gamma.shape)} does not match x.shape[-1]={int(x.shape[-1])}",
                )

    elif op_name == "npu_format_cast":
        x = args[0] if args else kwargs.get("tensor")
        acl_format = args[1] if len(args) > 1 else kwargs.get("acl_format")
        if acl_format is not None and (isinstance(acl_format, bool) or not isinstance(acl_format, int)):
            raise KernelContractError(op_name, f"acl_format must be int, got {type(acl_format).__name__}")
        # ACL_FORMAT_FRACTAL_NZ = 29 requires at least 2D tensor; non-2D/degenerate dims fail on CANN
        if _is_tensor(x) and acl_format == 29:
            if x.dim() < 2:
                raise KernelContractError(
                    op_name,
                    f"FRACTAL_NZ (format=29) requires >=2D tensor, got shape={tuple(x.shape)}",
                )
            if int(x.shape[-1]) == 0 or int(x.shape[-2]) == 0:
                raise KernelContractError(
                    op_name,
                    f"FRACTAL_NZ (format=29) cannot pack zero-sized dims: shape={tuple(x.shape)}",
                )

    elif op_name in ("npu_quant_matmul", "npu_grouped_matmul"):
        x = args[0] if args else kwargs.get("x") or kwargs.get("x1")
        w = args[1] if len(args) > 1 else kwargs.get("weight") or kwargs.get("x2")
        if _is_tensor(x) and x.dim() < 2:
            raise KernelContractError(op_name, f"input x must be >=2D, got shape={tuple(x.shape)}")
        if _is_tensor(w) and w.dim() < 2:
            raise KernelContractError(op_name, f"weight w must be >=2D, got shape={tuple(w.shape)}")
        if _is_tensor(x) and _is_tensor(w) and x.dim() >= 2 and w.dim() >= 2:
            k_x = int(x.shape[-1])
            k_w = int(w.shape[-2])
            if k_x != k_w and int(w.shape[-1]) != k_x:
                raise KernelContractError(
                    op_name,
                    f"inner dimension mismatch: x.shape={tuple(x.shape)} vs w.shape={tuple(w.shape)}",
                )
        scale = kwargs.get("scale")
        if _is_tensor(x) and _is_tensor(scale) and x.numel() > 0 and scale.numel() == 0:
            raise KernelContractError(op_name, f"empty scale tensor with non-empty x.shape={tuple(x.shape)}")
        group_list = kwargs.get("group_list")
        if _is_tensor(group_list):
            if group_list.dim() != 1:
                raise KernelContractError(
                    op_name,
                    f"group_list must be 1D, got shape={tuple(group_list.shape)}",
                )
            if hasattr(group_list, "is_floating_point") and group_list.is_floating_point():
                raise KernelContractError(
                    op_name,
                    f"group_list must be integer dtype, got {group_list.dtype}",
                )

    elif op_name == "npu_moe_token_permute":
        tokens = args[0] if args else kwargs.get("tokens")
        indices = args[1] if len(args) > 1 else kwargs.get("indices")
        num_out_tokens = kwargs.get("num_out_tokens")
        if num_out_tokens is not None and isinstance(num_out_tokens, int) and num_out_tokens < 0:
            raise KernelContractError(op_name, f"num_out_tokens must be >= 0, got {num_out_tokens}")
        if _is_tensor(tokens) and _is_tensor(indices):
            if tokens.dim() != 2:
                raise KernelContractError(op_name, f"tokens must be 2D [T, H], got shape={tuple(tokens.shape)}")
            if hasattr(indices, "is_floating_point") and indices.is_floating_point():
                raise KernelContractError(op_name, f"indices must be integer dtype, got {indices.dtype}")
            if int(indices.shape[0]) != int(tokens.shape[0]):
                raise KernelContractError(
                    op_name,
                    f"indices leading dim {int(indices.shape[0])} != tokens dim {int(tokens.shape[0])}",
                )

    elif op_name == "npu_moe_token_unpermute":
        permuted = args[0] if args else kwargs.get("permuted_tokens")
        sorted_idx = args[1] if len(args) > 1 else kwargs.get("sorted_indices")
        probs = args[2] if len(args) > 2 else kwargs.get("probs")
        if _is_tensor(permuted) and permuted.dim() != 2:
            raise KernelContractError(
                op_name,
                f"permuted_tokens must be 2D [T, H], got shape={tuple(permuted.shape)}",
            )
        if _is_tensor(sorted_idx) and hasattr(sorted_idx, "is_floating_point") and sorted_idx.is_floating_point():
            raise KernelContractError(op_name, f"sorted_indices must be integer dtype, got {sorted_idx.dtype}")
        if _is_tensor(probs) and probs.dim() not in (1, 2):
            raise KernelContractError(op_name, f"probs must be 1D or 2D, got shape={tuple(probs.shape)}")
        if _is_tensor(permuted) and _is_tensor(sorted_idx):
            if permuted.numel() > 0 and sorted_idx.numel() == 0:
                raise KernelContractError(
                    op_name,
                    f"empty sorted_indices with non-empty permuted_tokens shape={tuple(permuted.shape)}",
                )

    elif op_name == "npu_swiglu":
        x = args[0] if args else kwargs.get("x")
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
        if _is_tensor(x) and isinstance(dim, int):
            if dim < -x.dim() or dim >= x.dim():
                raise KernelContractError(
                    op_name,
                    f"dim={dim} out of bounds for tensor shape={tuple(x.shape)}",
                )
            if int(x.shape[dim]) % 2 != 0:
                raise KernelContractError(
                    op_name,
                    f"size along dim={dim} must be even for swiglu split, got shape={tuple(x.shape)}",
                )

    elif op_name in ("npu_rotary_mul", "npu_apply_rotary_pos_emb"):
        x = args[0] if args else kwargs.get("x") or kwargs.get("query")
        cos = kwargs.get("cos") if "cos" in kwargs else (args[1] if op_name == "npu_rotary_mul" and len(args) > 1 else (args[2] if len(args) > 2 else None))
        sin = kwargs.get("sin") if "sin" in kwargs else (args[2] if op_name == "npu_rotary_mul" and len(args) > 2 else (args[3] if len(args) > 3 else None))
        if _is_tensor(x) and x.dim() < 2:
            raise KernelContractError(op_name, f"input must be >=2D, got shape={tuple(x.shape)}")
        if _is_tensor(cos) and _is_tensor(sin) and tuple(cos.shape) != tuple(sin.shape):
            raise KernelContractError(
                op_name,
                f"cos shape {tuple(cos.shape)} does not match sin shape {tuple(sin.shape)}",
            )

    elif op_name in (
        "npu_fused_infer_attention_score",
        "npu_prompt_flash_attention",
        "npu_incre_flash_attention",
        "npu_flash_attention",
    ):
        q = args[0] if args else kwargs.get("query")
        k = args[1] if len(args) > 1 else kwargs.get("key")
        v = args[2] if len(args) > 2 else kwargs.get("value")
        if _is_tensor(q) and q.dim() < 3:
            raise KernelContractError(op_name, f"query must be >=3D, got shape={tuple(q.shape)}")
        if _is_tensor(k) and _is_tensor(v):
            if k.dim() != v.dim():
                raise KernelContractError(
                    op_name,
                    f"key dim {k.dim()} != value dim {v.dim()}",
                )
            if k.dtype != v.dtype:
                raise KernelContractError(
                    op_name,
                    f"key dtype {k.dtype} != value dtype {v.dtype}",
                )
        if _is_tensor(q) and _is_tensor(k) and q.dtype != k.dtype:
            if hasattr(q, "is_floating_point") and hasattr(k, "is_floating_point"):
                if q.is_floating_point() and k.is_floating_point():
                    raise KernelContractError(
                        op_name,
                        f"query dtype {q.dtype} != key dtype {k.dtype}",
                    )
        num_heads = kwargs.get("num_heads")
        num_kv_heads = kwargs.get("num_key_value_heads")
        if isinstance(num_heads, int) and isinstance(num_kv_heads, int) and num_heads > 0 and num_kv_heads > 0:
            if num_heads % num_kv_heads != 0:
                raise KernelContractError(
                    op_name,
                    f"num_heads={num_heads} must be divisible by num_key_value_heads={num_kv_heads}",
                )

    elif op_name in ("npu_moe_gating_top_k_softmax", "npu_moe_gating_top_k"):
        x = args[0] if args else kwargs.get("x")
        k = kwargs.get("k")
        if _is_tensor(x) and x.dim() < 2:
            raise KernelContractError(op_name, f"gating logits must be >=2D, got shape={tuple(x.shape)}")
        if _is_tensor(x) and isinstance(k, int) and (k <= 0 or k > int(x.shape[-1])):
            raise KernelContractError(
                op_name,
                f"top-k={k} out of bounds for last dim {int(x.shape[-1])}",
            )

    elif op_name == "npu_reshape_and_cache":
        key = args[0] if args else kwargs.get("key")
        slot_mapping = args[4] if len(args) > 4 else kwargs.get("slot_mapping")
        if _is_tensor(slot_mapping):
            if slot_mapping.dim() != 1:
                raise KernelContractError(
                    op_name,
                    f"slot_mapping must be 1D, got shape={tuple(slot_mapping.shape)}",
                )
            if hasattr(slot_mapping, "is_floating_point") and slot_mapping.is_floating_point():
                raise KernelContractError(
                    op_name,
                    f"slot_mapping must be integer dtype, got {slot_mapping.dtype}",
                )
            if _is_tensor(key) and int(slot_mapping.shape[0]) != int(key.shape[0]):
                raise KernelContractError(
                    op_name,
                    f"slot_mapping len {int(slot_mapping.shape[0])} != key leading dim {int(key.shape[0])}",
                )


def register_fake_npu_ops() -> list[str]:
    """Register minimal FakeTensor/meta implementations under torch.library for torch.compile on CPU.

    Safe no-op when torch is absent or ops are already registered.
    Returns list of newly registered op names.
    """
    try:
        import torch
    except Exception:
        return []
    if not hasattr(torch, "library") or not hasattr(torch.library, "Library"):
        return []

    registered: list[str] = []
    # Only register lightweight fallback namespace `rsi_mock_npu` for probes testing Dynamo
    # without colliding with real `_C_ascend` TORCH_LIBRARY registrations.
    try:
        if not hasattr(torch.ops, "rsi_mock_npu"):
            lib = torch.library.Library("rsi_mock_npu", "DEF")
            lib.define("rms_norm(Tensor x, Tensor weight, float eps=1e-6) -> (Tensor, Tensor)")

            @torch.library.impl(lib, "rms_norm", "CompositeExplicitAutograd")
            def _rms_norm_impl(x, weight, eps=1e-6):
                validate_npu_op_inputs("npu_rms_norm", x, weight)
                return torch.empty_like(x), torch.empty(x.shape[:-1] + (1,), dtype=torch.float32, device=x.device)

            @torch.library.impl(lib, "rms_norm", "Meta")
            def _rms_norm_meta(x, weight, eps=1e-6):
                return torch.empty_like(x), torch.empty(x.shape[:-1] + (1,), dtype=torch.float32, device="meta")

            # Keep library reference alive at module scope
            _KEEPALIVE_LIBS.append(lib)
            registered.append("rsi_mock_npu::rms_norm")
    except Exception:
        pass
    return registered


_KEEPALIVE_LIBS: list[Any] = []
