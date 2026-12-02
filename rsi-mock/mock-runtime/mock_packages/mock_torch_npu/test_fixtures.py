"""Standard CPU-backed distributed & model-layer mock fixtures for active probing.

Provides plug-and-play context managers and config builders so active mock probes
do not have to hand-roll fragile SimpleNamespace/MagicMock scaffolding for
parallel groups, forward contexts, or nested model configs.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Iterator
import sys

__all__ = [
    "MockGroupCoordinator",
    "mock_parallel_env",
    "mock_forward_context",
    "make_mock_vllm_config",
    "run_asymmetric_rank_check",
]


class MockGroupCoordinator:
    """Lightweight CPU-backed collective group with per-op call-count tracking."""

    def __init__(
        self,
        *,
        rank: int = 0,
        world_size: int = 2,
        name: str = "tp",
    ) -> None:
        self.rank = int(rank)
        self.rank_in_group = int(rank)
        self.world_size = max(1, int(world_size))
        self.name = name
        self.cpu_group = f"mock_cpu_group:{name}:{self.world_size}"
        self.device_group = f"mock_device_group:{name}:{self.world_size}"
        self.collective_counts: dict[str, int] = {
            "barrier": 0,
            "all_reduce": 0,
            "all_gather": 0,
            "reduce_scatter": 0,
            "broadcast": 0,
        }

    def barrier(self) -> None:
        self.collective_counts["barrier"] += 1

    def all_reduce(self, tensor: Any, *args: Any, **kwargs: Any) -> Any:
        self.collective_counts["all_reduce"] += 1
        return tensor

    def all_gather(self, tensor: Any, dim: int = -1) -> Any:
        self.collective_counts["all_gather"] += 1
        if self.world_size == 1:
            return tensor
        try:
            import torch

            if isinstance(tensor, torch.Tensor):
                return torch.cat([tensor] * self.world_size, dim=dim)
        except Exception:
            pass
        return tensor

    def reduce_scatter(self, tensor: Any, dim: int = -1) -> Any:
        self.collective_counts["reduce_scatter"] += 1
        if self.world_size == 1:
            return tensor
        try:
            import torch

            if isinstance(tensor, torch.Tensor) and tensor.shape[dim] >= self.world_size:
                chunks = torch.tensor_split(tensor, self.world_size, dim=dim)
                return chunks[self.rank_in_group % len(chunks)]
        except Exception:
            pass
        return tensor

    def broadcast(self, tensor: Any, src: int = 0) -> Any:
        self.collective_counts["broadcast"] += 1
        return tensor


def _patch_attrs(target: Any, overrides: dict[str, Any]) -> list[tuple[Any, str, bool, Any]]:
    saved: list[tuple[Any, str, bool, Any]] = []
    if target is None:
        return saved
    for attr, val in overrides.items():
        had = hasattr(target, attr)
        prev = getattr(target, attr, None)
        try:
            setattr(target, attr, val)
            saved.append((target, attr, had, prev))
        except Exception:
            pass
    return saved


def _restore_attrs(saved: list[tuple[Any, str, bool, Any]]) -> None:
    for target, attr, had, prev in reversed(saved):
        try:
            if had:
                setattr(target, attr, prev)
            elif hasattr(target, attr):
                delattr(target, attr)
        except Exception:
            pass


@contextmanager
def mock_parallel_env(
    *,
    tp_size: int = 2,
    dp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    tp_rank: int = 0,
    dp_rank: int = 0,
    pcp_rank: int = 0,
    dcp_rank: int = 0,
) -> Iterator[dict[str, MockGroupCoordinator]]:
    """Temporarily install consistent TP/DP/PCP/DCP MockGroupCoordinators into parallel_state."""
    groups = {
        "tp": MockGroupCoordinator(rank=tp_rank, world_size=tp_size, name="tp"),
        "dp": MockGroupCoordinator(rank=dp_rank, world_size=dp_size, name="dp"),
        "pcp": MockGroupCoordinator(rank=pcp_rank, world_size=pcp_size, name="pcp"),
        "dcp": MockGroupCoordinator(rank=dcp_rank, world_size=dcp_size, name="dcp"),
        "world": MockGroupCoordinator(rank=tp_rank, world_size=max(1, tp_size * dp_size * pcp_size), name="world"),
    }
    overrides = {
        "get_tp_group": lambda: groups["tp"],
        "get_dp_group": lambda: groups["dp"],
        "get_pcp_group": lambda: groups["pcp"],
        "get_dcp_group": lambda: groups["dcp"],
        "get_world_group": lambda: groups["world"],
        "get_tensor_model_parallel_world_size": lambda: groups["tp"].world_size,
        "get_tensor_model_parallel_rank": lambda: groups["tp"].rank_in_group,
        "get_dp_rank": lambda: groups["dp"].rank_in_group,
        "get_dp_world_size": lambda: groups["dp"].world_size,
    }
    saved: list[tuple[Any, str, bool, Any]] = []
    for mod_name in (
        "vllm.distributed.parallel_state",
        "vllm.distributed",
        "vllm_ascend.distributed.parallel_state",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            saved.extend(_patch_attrs(mod, overrides))
    try:
        yield groups
    finally:
        _restore_attrs(saved)


@contextmanager
def mock_forward_context(
    *,
    num_tokens: int = 8,
    num_tokens_across_dp: list[int] | None = None,
    pcp_size: int = 1,
    dcp_size: int = 1,
    extra: dict[str, Any] | None = None,
) -> Iterator[SimpleNamespace]:
    """Temporarily install a structurally complete vLLM ForwardContext stub."""
    tokens_dp = list(num_tokens_across_dp) if num_tokens_across_dp is not None else [num_tokens]
    pcp_meta = SimpleNamespace(
        pcp_world_size=pcp_size,
        dcp_world_size=dcp_size,
        pcp_allgather_restore_idx=None,
        num_actual_tokens_pcp_padded=num_tokens,
        num_tokens_per_rank=[num_tokens] * max(1, pcp_size),
    )
    dp_meta = SimpleNamespace(
        num_tokens_across_dp=tokens_dp,
        cu_tokens_across_dp_cpu=tokens_dp,
        max_tokens_across_dp_cpu=max(tokens_dp) if tokens_dp else num_tokens,
    )
    ctx_kwargs: dict[str, Any] = {
        "attn_metadata": SimpleNamespace(num_actual_tokens=num_tokens, slot_mapping=None),
        "dp_metadata": dp_meta,
        "pcp_metadata": pcp_meta,
        "no_compile_layers": {},
        "virtual_engine": 0,
        "in_profile_run": False,
    }
    if extra:
        ctx_kwargs.update(extra)
    ctx = SimpleNamespace(**ctx_kwargs)

    saved: list[tuple[Any, str, bool, Any]] = []
    for mod_name in ("vllm.forward_context", "vllm_ascend.ascend_forward_context"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            saved.extend(_patch_attrs(mod, {"get_forward_context": lambda _c=ctx: _c}))
    try:
        yield ctx
    finally:
        _restore_attrs(saved)


def make_mock_vllm_config(
    *,
    tp_size: int = 2,
    dp_size: int = 1,
    pp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    model_type: str = "generic_llm",
    nested_text_config: bool = False,
    extra_hf_attrs: dict[str, Any] | None = None,
    additional_config: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Build a structurally complete VllmConfig-like object (flat or nested multimodal text_config)."""
    inner_attrs: dict[str, Any] = {
        "model_type": model_type,
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 1024,
    }
    if extra_hf_attrs:
        inner_attrs.update(extra_hf_attrs)

    if nested_text_config:
        text_cfg = SimpleNamespace(**inner_attrs)
        hf_cfg = SimpleNamespace(
            model_type=f"{model_type}_multimodal",
            text_config=text_cfg,
            hf_text_config=text_cfg,
        )
        hf_text_cfg = text_cfg
    else:
        hf_cfg = SimpleNamespace(**inner_attrs)
        hf_text_cfg = hf_cfg

    num_kv_heads = int(getattr(hf_text_cfg, "num_key_value_heads", 2))
    num_attn_heads = int(getattr(hf_text_cfg, "num_attention_heads", 8))
    hidden_size = int(getattr(hf_text_cfg, "hidden_size", 128))
    head_dim = int(getattr(hf_text_cfg, "head_dim", max(1, hidden_size // max(1, num_attn_heads))))
    num_layers = int(getattr(hf_text_cfg, "num_hidden_layers", 2))

    model_cfg = SimpleNamespace(
        model=f"mock/{model_type}",
        hf_config=hf_cfg,
        hf_text_config=hf_text_cfg,
        max_model_len=4096,
        dtype="bfloat16",
        enforce_eager=False,
        use_mla=False,
        is_hybrid=False,
        get_total_num_kv_heads=lambda: num_kv_heads,
        get_num_kv_heads=lambda _pc=None: max(1, num_kv_heads // max(1, tp_size)),
        get_total_num_heads=lambda: num_attn_heads,
        get_num_attention_heads=lambda _pc=None: max(1, num_attn_heads // max(1, tp_size)),
        get_head_size=lambda: head_dim,
        get_hidden_size=lambda: hidden_size,
        get_num_layers=lambda _pc=None: num_layers,
        get_num_layers_by_block_type=lambda _pc=None, _bt=None: num_layers,
    )
    parallel_cfg = SimpleNamespace(
        tensor_parallel_size=tp_size,
        data_parallel_size=dp_size,
        data_parallel_size_local=dp_size,
        data_parallel_rank=0,
        data_parallel_rank_local=0,
        pipeline_parallel_size=pp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        world_size=max(1, tp_size * pp_size),
        rank=0,
        assigned_physical_gpu_ids=list(range(max(1, tp_size))),
        enable_expert_parallel=False,
    )
    compilation_cfg = SimpleNamespace(
        level=0,
        cudagraph_mode=None,
        custom_ops=[],
        splitting_ops=[],
    )
    cache_cfg = SimpleNamespace(
        block_size=16,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        kv_cache_dtype="auto",
        num_gpu_blocks_override=None,
        num_gpu_blocks=64,
        num_cpu_blocks=16,
        enable_prefix_caching=True,
        prefix_caching_hash_algo="builtin",
    )
    return SimpleNamespace(
        model_config=model_cfg,
        parallel_config=parallel_cfg,
        compilation_config=compilation_cfg,
        cache_config=cache_cfg,
        additional_config=dict(additional_config or {}),
    )


def run_asymmetric_rank_check(
    rank_fns: list[Callable[[MockGroupCoordinator], Any]],
) -> dict[str, Any]:
    """Execute simulated multi-rank callables and detect collective call-count divergence (deadlock)."""
    per_rank: list[dict[str, Any]] = []
    for idx, fn in enumerate(rank_fns):
        coord = MockGroupCoordinator(rank=idx, world_size=len(rank_fns), name="sim")
        raised: str | None = None
        try:
            fn(coord)
        except Exception as exc:  # noqa: BLE001
            raised = f"{type(exc).__name__}: {exc}"
        per_rank.append({
            "rank": idx,
            "calls": dict(coord.collective_counts),
            "raised": raised,
        })
    signatures = {tuple(sorted(row["calls"].items())) for row in per_rank}
    diverged = len(signatures) > 1
    return {
        "diverged": diverged,
        "per_rank": per_rank,
        "detail": (
            f"Rank-asymmetric collective divergence detected across {len(per_rank)} ranks: {per_rank}"
            if diverged
            else f"All {len(per_rank)} ranks executed symmetric collectives."
        ),
    }
