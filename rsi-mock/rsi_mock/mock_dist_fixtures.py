"""Reusable in-process distributed parallel-group mock fixtures for single-process probes.

Allows L1/L2 probes to exercise pure-function distributed selection, capacity, and routing logic
(e.g. DP/EP/TP/PP comm method selection, MC2 capacity derivation, metadata alignment) without
spawning multi-rank worker processes.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator


class FakeProcessGroup:
    """Minimal process-group stub implementing the attributes read by vLLM / vllm-ascend."""

    def __init__(self, *, world_size: int = 1, rank_in_group: int = 0, name: str = "fake_pg"):
        self.world_size = int(world_size)
        self.rank_in_group = int(rank_in_group)
        self.rank = int(rank_in_group)
        self.local_rank = int(rank_in_group)
        self.ranks = list(range(self.world_size))
        self.unique_name = name
        self.device_group = SimpleNamespace(name=name)
        self.cpu_group = SimpleNamespace(name=f"{name}_cpu")

    def all_reduce(self, tensor: Any, *args: Any, **kwargs: Any) -> Any:
        return tensor

    def all_gather(self, tensor: Any, *args: Any, **kwargs: Any) -> Any:
        return tensor


@contextmanager
def patch_parallel_groups(
    *,
    dp_size: int = 1,
    ep_size: int = 1,
    tp_size: int = 1,
    pp_size: int = 1,
    dp_rank: int = 0,
    ep_rank: int = 0,
    tp_rank: int = 0,
    pp_rank: int = 0,
    extra_modules: tuple[str, ...] = (),
) -> Iterator[dict[str, FakeProcessGroup]]:
    """Temporarily stub parallel-state group getters in-process across vLLM / vllm-ascend / SGLang."""
    import importlib

    groups = {
        "dp": FakeProcessGroup(world_size=dp_size, rank_in_group=dp_rank, name=f"dp_{dp_size}"),
        "ep": FakeProcessGroup(world_size=ep_size, rank_in_group=ep_rank, name=f"ep_{ep_size}"),
        "tp": FakeProcessGroup(world_size=tp_size, rank_in_group=tp_rank, name=f"tp_{tp_size}"),
        "pp": FakeProcessGroup(world_size=pp_size, rank_in_group=pp_rank, name=f"pp_{pp_size}"),
    }
    getter_map = {
        "get_dp_group": lambda: groups["dp"],
        "get_ep_group": lambda: groups["ep"],
        "get_tp_group": lambda: groups["tp"],
        "get_pp_group": lambda: groups["pp"],
        "get_moe_expert_parallel_group": lambda: groups["ep"],
        "get_tensor_model_parallel_group": lambda: groups["tp"],
        "get_tensor_model_parallel_world_size": lambda: tp_size,
        "get_tensor_model_parallel_rank": lambda: tp_rank,
        "get_pipeline_model_parallel_world_size": lambda: pp_size,
        "get_pipeline_model_parallel_rank": lambda: pp_rank,
    }
    saved: list[tuple[Any, str, bool, Any]] = []
    target_modules = (
        "vllm.distributed.parallel_state",
        "vllm.distributed",
        "vllm_ascend.distributed.parallel_state",
        "sglang.srt.distributed.parallel_state",
        "sglang.srt.distributed",
        *extra_modules,
    )
    for mod_name in target_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for attr, fn in getter_map.items():
            existed = hasattr(mod, attr)
            old_val = getattr(mod, attr, None)
            saved.append((mod, attr, existed, old_val))
            setattr(mod, attr, fn)
    try:
        yield groups
    finally:
        for mod, attr, existed, old_val in reversed(saved):
            if existed:
                setattr(mod, attr, old_val)
            else:
                try:
                    delattr(mod, attr)
                except Exception:
                    pass


@contextmanager
def patch_attrs(target: Any, **overrides: Any) -> Iterator[Any]:
    """Temporarily override multiple attributes on a module or object and restore cleanly."""
    saved: list[tuple[str, bool, Any]] = []
    for name, val in overrides.items():
        existed = hasattr(target, name)
        saved.append((name, existed, getattr(target, name, None)))
        setattr(target, name, val)
    try:
        yield target
    finally:
        for name, existed, old_val in reversed(saved):
            if existed:
                setattr(target, name, old_val)
            else:
                try:
                    delattr(target, name)
                except Exception:
                    pass


def make_vllm_config(
    *,
    dp_size: int = 1,
    tp_size: int = 1,
    pp_size: int = 1,
    enable_expert_parallel: bool = False,
    max_num_batched_tokens: int = 512,
    max_num_seqs: int = 32,
    max_model_len: int = 4096,
    capture_sizes: list[int] | None = None,
    num_experts: int = 64,
    num_experts_per_tok: int = 8,
    extra: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Build a lightweight stub VllmConfig with populated sub-configs for pure-function probes."""
    world_size = tp_size * pp_size
    world_size_across_dp = world_size * dp_size
    cap = list(capture_sizes) if capture_sizes is not None else [1, 2, 4, 8, 16, 32, 64, 128]
    parallel_config = SimpleNamespace(
        enable_expert_parallel=enable_expert_parallel,
        tensor_parallel_size=tp_size,
        data_parallel_size=dp_size,
        pipeline_parallel_size=pp_size,
        world_size=world_size,
        world_size_across_dp=world_size_across_dp,
    )
    scheduler_config = SimpleNamespace(
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        enable_chunked_prefill=True,
    )
    compilation_config = SimpleNamespace(
        cudagraph_capture_sizes=cap,
        max_cudagraph_capture_size=max(cap) if cap else 0,
    )
    hf_text_config = SimpleNamespace(
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        top_k_experts=num_experts_per_tok,
    )
    model_config = SimpleNamespace(
        max_model_len=max_model_len,
        hf_text_config=hf_text_config,
        get_num_experts=lambda: num_experts,
    )
    cfg = SimpleNamespace(
        parallel_config=parallel_config,
        scheduler_config=scheduler_config,
        compilation_config=compilation_config,
        model_config=model_config,
        lora_config=None,
        speculative_config=None,
        cache_config=SimpleNamespace(block_size=128),
    )
    if extra:
        for k, v in extra.items():
            setattr(cfg, k, v)
    return cfg


def make_ascend_config(
    *,
    enable_fused_mc2: int = 0,
    enable_prefill_mc2: bool = False,
    extra: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Build a lightweight stub AscendConfig for pure-function probes."""
    cfg = SimpleNamespace(
        enable_fused_mc2=enable_fused_mc2,
        enable_prefill_mc2=enable_prefill_mc2,
    )
    if extra:
        for k, v in extra.items():
            setattr(cfg, k, v)
    return cfg
