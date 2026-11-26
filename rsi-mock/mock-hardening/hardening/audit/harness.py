"""Version-adaptive execution harness for real-object audits.

Design rule (general, not issue-specific):
  * Build objects through the REAL production chain: raw config -> the same
    post-processing the engine applies -> the real consumer constructors.
  * Only leaf hardware effects may be replaced, and the replacement is a
    parameter of the harness (caller-supplied), never a hardcoded stub.
  * Everything here is import-lazy: importing this module must not require
    vllm/torch to be present, so the package degrades cleanly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace

BLOCK_SIZE_DEFAULT = 32


def ensure_version_env() -> str:
    """Restore package version metadata for a VCS-export run.

    A clean source export reports ``vllm.__version__ == "dev"``, while the
    platform's version gates (``VLLM_VERSION``) require ``x.y.z``.  Prefer
    the installed distribution metadata; only fall back to the source tree's
    declared version when metadata is absent.
    """
    cur = os.environ.get("VLLM_VERSION")
    if cur and cur != "dev":
        return cur
    version = ""
    try:
        import importlib.metadata as md
        version = md.version("vllm").split("+")[0]
    except Exception:
        version = ""
    if not version or version == "dev":
        try:
            import vllm
            version = str(getattr(vllm, "__version__", "")).split("+")[0]
        except Exception:
            version = ""
    if version and version != "dev":
        os.environ["VLLM_VERSION"] = version
    return os.environ.get("VLLM_VERSION", "")


def vllm_config(max_model_len=133120, max_num_batched_tokens=8192,
                tensor_parallel_size=1, decode_context_parallel_size=1,
                prefill_context_parallel_size=1, block_size=BLOCK_SIZE_DEFAULT,
                world_size=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tensor_parallel_size,
            world_size=world_size or tensor_parallel_size,
            decode_context_parallel_size=decode_context_parallel_size,
            prefill_context_parallel_size=prefill_context_parallel_size),
        kv_events_config=None,
        cache_config=SimpleNamespace(
            block_size=block_size, enable_prefix_caching=True),
    )


def apply_platform_patch() -> tuple[str, str]:
    """Apply the SAME global platform patch the deployment applies.

    Must be called before constructing any consumer when the audit claims
    deployment behaviour (a STOCK result cannot support a deployment
    conclusion).  Returns the resulting env witness.
    """
    ensure_version_env()
    from vllm_ascend.utils import adapt_patch
    adapt_patch(is_global_patch=True)
    from hardening.audit.witness import env_witness
    return env_witness()


def register_specs() -> None:
    """Ensure KV cache spec classes are registered in this process."""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import (
            register_all_kvcache_specs)
        register_all_kvcache_specs(None)
    except Exception:
        pass
    try:
        from vllm_ascend.core.kv_cache_interface import (
            register_ascend_kv_cache_specs)
        register_ascend_kv_cache_specs()
    except Exception:
        pass


def build_raw_config(groups, num_blocks, block_size=BLOCK_SIZE_DEFAULT):
    """groups: list of dicts {layer_name: spec} -> real RAW (pre-unwrap) config.

    Each dict becomes one KVCacheGroupSpec carrying UniformTypeKVCacheSpecs,
    which is the shape the worker emits before engine post-processing.
    """
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,
        UniformTypeKVCacheSpecs)

    uni = [UniformTypeKVCacheSpecs.from_specs(g) for g in groups]
    tensors = [
        KVCacheTensor(size=u.page_size_bytes * num_blocks,
                      shared_by=list(u.kv_cache_specs))
        for u in uni
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=[KVCacheGroupSpec(list(u.kv_cache_specs), u)
                         for u in uni],
    )


def unwrap(raw):
    """The real post-processing the engine applies before handing the config
    to Scheduler / connectors (kv_cache_utils.generate_scheduler_kv_cache_config).
    """
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config)
    return generate_scheduler_kv_cache_config([raw])


def page_bytes(cfg):
    return cfg.kv_cache_tensors[0].size // cfg.num_blocks


@dataclass
class OffloadFixture:
    sched: object
    gpu_pool: object
    vc: object
    cfg: object
    raw: object
    group_ratios: list
    num_groups: int
    block_size: int


def build_offload_fixture(groups, ratios=None, block_size=BLOCK_SIZE_DEFAULT,
                          num_gpu_blocks=128, num_cpu_blocks=64,
                          lazy=False, spec_register=True, **vc_kw):
    """Assemble the REAL SimpleCPUOffloadScheduler + its BlockPool.

    `groups` is model-specific and supplied by the caller (see examples/).
    `ratios` is only used by callers that reason per group; it is metadata.
    """
    ensure_version_env()
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

    if spec_register:
        register_specs()
    raw = build_raw_config(groups, num_gpu_blocks, block_size)
    cfg = unwrap(raw)
    page = page_bytes(cfg)
    vc = vllm_config(block_size=block_size, **vc_kw)
    cpu_cap = page * len(cfg.kv_cache_tensors) * num_cpu_blocks
    sched = SimpleCPUOffloadScheduler(
        vllm_config=vc, kv_cache_config=cfg, cpu_capacity_bytes=cpu_cap,
        scheduler_block_size=block_size, hash_block_size=block_size,
        lazy_offload=lazy)
    pool = BlockPool(num_gpu_blocks=num_gpu_blocks, enable_caching=True,
                     hash_block_size=block_size)
    sched.bind_gpu_block_pool(pool)
    return OffloadFixture(sched=sched, gpu_pool=pool, vc=vc, cfg=cfg,
                          raw=raw, group_ratios=list(ratios or []),
                          num_groups=len(cfg.kv_cache_groups),
                          block_size=block_size)


# ---- request / scheduler-output helpers (real vllm types) -----------------

_REQ_COUNTER = 0
_HASH_READY = False


def hash_ready(block_size=BLOCK_SIZE_DEFAULT):
    """Initialise the global request-block hasher exactly once.

    Determinism note: block hashes depend on this one-time init and on the
    token ids.  Two copies of the same experiment must therefore pass the
    same ``token_start`` (or rely on the same request counter) -- a harness
    that instantiates requests in a different order gets different hashes.
    Call this explicitly in any case that must be reproducible in isolation.
    """
    global _HASH_READY
    if _HASH_READY:
        return
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    init_none_hash(sha256)
    _HASH_READY = True


_init_hash = hash_ready  # backwards-compatible alias


def reset_request_counter(value: int = 0) -> None:
    """Reset the request-id/token-start counter (experiment isolation)."""
    global _REQ_COUNTER
    _REQ_COUNTER = int(value)


def make_request(num_tokens, block_size=BLOCK_SIZE_DEFAULT, request_id=None,
                 token_start=None):
    global _REQ_COUNTER
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    _init_hash(block_size)
    _REQ_COUNTER += 1
    rid = request_id or f"req-{_REQ_COUNTER}"
    st = token_start if token_start is not None else _REQ_COUNTER * 100000
    return Request(
        request_id=rid,
        prompt_token_ids=list(range(st, st + num_tokens)),
        sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, sha256))


def cdiv(a, b):
    return -(-a // b)


def alloc_group_blocks(fix, req, total_tokens, stamp=True,
                       group_id_offset=0):
    """Allocate one block list per group at the manager's granularity and
    optionally stamp hashes with the REAL BlockPool.cache_full_blocks."""
    out_blocks, out_ids = [], []
    for g, ratio in enumerate(fix.group_ratios):
        nb_alloc = cdiv(total_tokens // max(ratio, 1), fix.block_size)
        nb_full = total_tokens // (fix.block_size * max(ratio, 1))
        blks = fix.gpu_pool.get_new_blocks(nb_alloc) if nb_alloc else []
        if stamp and nb_full and blks:
            fix.gpu_pool.cache_full_blocks(
                req, blks, 0, min(nb_full, len(blks)),
                fix.block_size * max(ratio, 1), group_id_offset + g)
        out_blocks.append(blks)
        out_ids.append([b.block_id for b in blks])
    return out_blocks, out_ids


def make_sched_output(num_scheduled_tokens, new_reqs=None,
                      cached_new_blocks=None):
    from vllm.v1.core.sched.output import (
        CachedRequestData, NewRequestData, SchedulerOutput)

    new_list = []
    for rid, bids in (new_reqs or {}).items():
        new_list.append(NewRequestData(
            req_id=rid, prompt_token_ids=None, mm_features=[],
            sampling_params=None, pooling_params=None, block_ids=bids,
            num_computed_tokens=0, lora_request=None))
    if cached_new_blocks:
        rids = list(cached_new_blocks)
        cached = CachedRequestData(
            req_ids=rids, resumed_req_ids=set(),
            new_token_ids=[[] for _ in rids], all_token_ids={},
            new_block_ids=[cached_new_blocks[r] for r in rids],
            num_computed_tokens=[0] * len(rids),
            num_output_tokens=[0] * len(rids))
    else:
        cached = CachedRequestData.make_empty()
    return SchedulerOutput(
        scheduled_new_reqs=new_list, scheduled_cached_reqs=cached,
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
        scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
        num_common_prefix_blocks=[], preempted_req_ids=set(),
        finished_req_ids=set(), free_encoder_mm_hashes=[])


def sim_store_complete(fix, event_idx):
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.simple_kv_offload.metadata import (
        SimpleCPUOffloadWorkerMetadata)
    fix.sched.update_connector_output(KVConnectorOutput(
        finished_recving=set(),
        kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
            completed_store_events={
                event_idx: fix.sched._expected_worker_count})))


def sim_load_complete(fix, req_ids):
    from vllm.v1.outputs import KVConnectorOutput
    fix.sched.update_connector_output(KVConnectorOutput(
        finished_sending=set(), finished_recving=set(req_ids)))


def cpu_free(fix):
    return fix.sched.cpu_block_pool.get_num_free_blocks()
