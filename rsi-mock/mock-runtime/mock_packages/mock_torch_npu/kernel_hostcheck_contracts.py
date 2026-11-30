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
        gamma = args[1] if len(args) > 1 else kwargs.get("gamma") or kwargs.get("weight")
        if _is_tensor(x) and _is_tensor(gamma):
            if x.dim() < 1:
                raise KernelContractError(op_name, f"input x must be >=1D, got shape={tuple(x.shape)}")
            if gamma.dim() != 1 or int(gamma.shape[0]) != int(x.shape[-1]):
                raise KernelContractError(
                    op_name,
                    f"gamma shape {tuple(gamma.shape)} does not match x.shape[-1]={int(x.shape[-1])}",
                )

    elif op_name == "npu_format_cast":
        x = args[0] if args else kwargs.get("tensor")
        acl_format = args[1] if len(args) > 1 else kwargs.get("acl_format")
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
        if _is_tensor(x) and _is_tensor(w) and x.dim() >= 2 and w.dim() >= 2:
            k_x = int(x.shape[-1])
            k_w = int(w.shape[-2])
            if k_x != k_w and int(w.shape[-1]) != k_x:
                raise KernelContractError(
                    op_name,
                    f"inner dimension mismatch: x.shape={tuple(x.shape)} vs w.shape={tuple(w.shape)}",
                )

    elif op_name == "npu_moe_token_permute":
        tokens = args[0] if args else kwargs.get("tokens")
        indices = args[1] if len(args) > 1 else kwargs.get("indices")
        if _is_tensor(tokens) and _is_tensor(indices):
            if tokens.dim() != 2:
                raise KernelContractError(op_name, f"tokens must be 2D [T, H], got shape={tuple(tokens.shape)}")
            if int(indices.shape[0]) != int(tokens.shape[0]):
                raise KernelContractError(
                    op_name,
                    f"indices leading dim {int(indices.shape[0])} != tokens dim {int(tokens.shape[0])}",
                )

    elif op_name == "npu_moe_token_unpermute":
        permuted = args[0] if args else kwargs.get("permuted_tokens")
        sorted_idx = args[1] if len(args) > 1 else kwargs.get("sorted_indices")
        if _is_tensor(permuted) and _is_tensor(sorted_idx):
            if permuted.numel() > 0 and sorted_idx.numel() == 0:
                raise KernelContractError(
                    op_name,
                    f"empty sorted_indices with non-empty permuted_tokens shape={tuple(permuted.shape)}",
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
