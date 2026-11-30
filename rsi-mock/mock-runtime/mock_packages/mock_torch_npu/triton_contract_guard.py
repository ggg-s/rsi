"""Triton kernel launch signature, constexpr, and pointer contract interceptor for rsi-mock.

Catches third-party / custom Triton kernel invocation bugs purely on CPU without needing
NPU/CANN compilation:
1. Positional/keyword argument count & name mismatches against `@triton.jit` signatures
   (e.g., fallback compiled launch passing wrong arg count/names to a Triton kernel).
2. Passing a Tensor to a `tl.constexpr` parameter or passing non-Tensor/non-scalar
   garbage to a `*_ptr` pointer parameter.
3. Invalid static launch grids (empty or non-positive grid dimensions).
4. Optional `TRITON_INTERPRET=1` CPU execution fallback when `MOCK_TRITON_INTERPRET=1`.
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Callable, Iterable

# Triton runtime meta-arguments accepted by JITFunction.run / __getitem__ that are NOT
# part of the user kernel's Python function signature.
TRITON_RUNTIME_META_KWARGS: frozenset[str] = frozenset({
    "num_warps",
    "num_stages",
    "num_ctas",
    "enable_fp_fusion",
    "maxnreg",
    "debug",
    "multibuffer",
    "num_buffers_warp_spec",
    "num_consumer_groups",
    "reg_dec_producer",
    "reg_inc_consumer",
    "launch_cooperative_grid",
    "launch_pdl",
    "loop_unroll_factor",
    "disable_auto_inject_block_sync",
    "unit_flag",
    "limit_auto_multi_buffer_only_for_local_buffer",
    "limit_auto_multi_buffer_of_local_buffer",
    "set_workspace_multibuffer",
    "tile_mix_vector_loop",
    "tile_mix_cube_loop",
})


class TritonContractError(TypeError):
    """Raised when a Triton kernel launch violates the kernel's Python/constexpr/pointer contract."""

    def __init__(self, kernel_name: str, detail: str):
        self.kernel_name = kernel_name
        self.detail = detail
        super().__init__(f"[rsi-mock triton-contract] {kernel_name}: {detail}")


def _is_tensor_like(value: Any) -> bool:
    """Return True for torch.Tensor or numpy.ndarray without hard-importing either."""
    cls = type(value)
    mod = getattr(cls, "__module__", "") or ""
    name = getattr(cls, "__name__", "") or ""
    if name == "Tensor" and mod.startswith("torch"):
        return True
    if name == "ndarray" and mod.startswith("numpy"):
        return True
    return hasattr(value, "data_ptr") and hasattr(value, "shape") and hasattr(value, "dtype")


def _is_constexpr_param(param: inspect.Parameter, constexpr_names: set[str]) -> bool:
    if param.name in constexpr_names:
        return True
    ann = param.annotation
    if ann is inspect.Parameter.empty:
        return False
    text = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
    return "constexpr" in str(text)


def extract_constexpr_names(jit_obj: Any, fn: Callable[..., Any]) -> set[str]:
    """Extract parameter names marked as tl.constexpr from a Triton JITFunction or raw function."""
    names: set[str] = set()
    # Triton JITFunction exposes `.constexprs` (list of param indices) and `.arg_names`
    arg_names = getattr(jit_obj, "arg_names", None)
    constexprs = getattr(jit_obj, "constexprs", None)
    if isinstance(arg_names, (list, tuple)) and isinstance(constexprs, (list, tuple, set)):
        for idx in constexprs:
            if isinstance(idx, int) and 0 <= idx < len(arg_names):
                names.add(str(arg_names[idx]))
            elif isinstance(idx, str):
                names.add(idx)
    try:
        sig = inspect.signature(fn)
        for p in sig.parameters.values():
            if _is_constexpr_param(p, names):
                names.add(p.name)
    except (TypeError, ValueError):
        pass
    return names


def validate_grid(kernel_name: str, grid: Any) -> None:
    """Validate static tuple/list grid dimensions when provided."""
    if grid is None or callable(grid):
        return
    if not isinstance(grid, (tuple, list)):
        raise TritonContractError(kernel_name, f"grid must be a tuple/list or callable, got {type(grid).__name__}")
    if len(grid) == 0 or len(grid) > 3:
        raise TritonContractError(kernel_name, f"grid must have 1..3 dimensions, got {len(grid)}: {grid!r}")
    for axis, dim in enumerate(grid):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise TritonContractError(
                kernel_name,
                f"grid[{axis}] must be a non-negative int, got {dim!r} ({type(dim).__name__})",
            )


def validate_triton_launch(
    fn: Callable[..., Any],
    args: Iterable[Any],
    kwargs: dict[str, Any] | None = None,
    *,
    grid: Any = None,
    jit_obj: Any = None,
    kernel_name: str | None = None,
) -> dict[str, Any]:
    """Strictly validate a Triton kernel launch against its Python signature & contracts.

    Returns the bound argument dictionary on success; raises TritonContractError on violation.
    """
    kname = kernel_name or getattr(fn, "__name__", "<triton_kernel>")
    validate_grid(kname, grid)

    raw_kwargs = dict(kwargs or {})
    user_kwargs = {k: v for k, v in raw_kwargs.items() if k not in TRITON_RUNTIME_META_KWARGS}

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}

    try:
        bound = sig.bind(*tuple(args), **user_kwargs)
    except TypeError as exc:
        expected = ", ".join(sig.parameters.keys())
        raise TritonContractError(
            kname,
            f"launch signature mismatch ({exc}); expected params=({expected}), "
            f"got {len(tuple(args))} positional + kwargs={sorted(user_kwargs.keys())}",
        ) from exc

    bound.apply_defaults()
    constexpr_names = extract_constexpr_names(jit_obj, fn)

    for pname, val in bound.arguments.items():
        param = sig.parameters.get(pname)
        if param is None:
            continue
        if _is_constexpr_param(param, constexpr_names):
            if _is_tensor_like(val):
                raise TritonContractError(
                    kname,
                    f"constexpr parameter '{pname}' received a Tensor ({getattr(val, 'shape', '?')}); "
                    "tl.constexpr must be a compile-time scalar/bool/None",
                )
        elif pname.endswith("_ptr") or pname == "ptr":
            if val is not None and not _is_tensor_like(val) and not isinstance(val, int):
                raise TritonContractError(
                    kname,
                    f"pointer parameter '{pname}' expected Tensor, int address, or None, "
                    f"got {type(val).__name__}",
                )

    return dict(bound.arguments)


def is_guard_enabled() -> bool:
    """Enabled by default in rsi-mock unless explicitly disabled via MOCK_TRITON_CONTRACT_GUARD=0."""
    return os.environ.get("MOCK_TRITON_CONTRACT_GUARD", "1") != "0"


def is_interpret_fallback_enabled() -> bool:
    """Whether unregistered Triton kernels should attempt CPU interpreter fallback."""
    return os.environ.get("MOCK_TRITON_INTERPRET", "0") == "1" or os.environ.get("TRITON_INTERPRET", "0") == "1"
