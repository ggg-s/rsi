"""Stage-3 probe: print real deployment geometry (groups/spans/pages) and a
tiny end-to-end store step so the scenario parameters are grounded in the
real objects, not assumptions."""

import json
import sys
import traceback

sys.path.insert(0, "/pkg/work/lib")
sys.path.insert(0, "/pkg/work")

import realenv  # noqa: E402
from realenv import DEPLOY  # noqa: E402

from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402


def groups_of(cfg_sched):
    return list(cfg_sched.kv_cache_groups)


def spans(fx, vc):
    cp = (vc.parallel_config.decode_context_parallel_size
          * vc.parallel_config.prefill_context_parallel_size)
    out = []
    for g in groups_of(fx["scheduler_kv_cache_config"]):
        spec = g.kv_cache_spec
        inner = getattr(spec, "kv_cache_specs", None)
        if inner:
            cand = []
            for s in inner.values():
                bs = int(getattr(s, "block_size", 1) or 1)
                ratio = int(getattr(s, "compress_ratio", 0) or 0)
                cand.append(bs * ratio if ratio else bs)
            base = max(cand)
            kind = "Uniform{...}"
        else:
            bs = int(getattr(spec, "block_size", 1) or 1)
            ratio = int(getattr(spec, "compress_ratio", 0) or 0)
            base = bs * ratio if ratio else bs
            kind = type(spec).__name__
        out.append({
            "group": len(out),
            "type": kind,
            "class": type(spec).__name__,
            "raw_block_size": int(getattr(spec, "block_size", 0) or 0),
            "compress_ratio": int(getattr(spec, "compress_ratio", 0) or 0),
            "logical_page_tokens": base * max(cp, 1),
            "page_size_bytes": int(getattr(spec, "page_size_bytes", 0) or 0),
            "num_layers": (len(inner) if inner else len(getattr(g, "layer_names", []) or [])),
        })
    return out


def main():
    out = {"deploy": {k: DEPLOY[k] for k in
                      ("n_layers", "n_mtp_layers", "block_size",
                       "sliding_window", "head_dim", "index_head_dim")}}
    try:
        fx = realenv.build_deployment_fixture(num_gpu_blocks=16,
                                              num_cpu_blocks=64)
        vc = fx["vllm_config"]
        out["scheduler_block_size"] = fx["scheduler_block_size"]
        out["hash_block_size"] = fx["hash_block_size"]
        out["per_block_bytes"] = fx["per_block_bytes"]
        out["cpu_capacity_bytes"] = fx["cpu_capacity_bytes"]
        out["groups"] = spans(fx, vc)
        out["tensor_count"] = len(fx["kv_cache_config"].kv_cache_tensors)
        out["sched_class"] = type(fx["scheduler"]).__name__
        inst = fx["scheduler"]
        out["sched_attrs"] = {
            "lazy": getattr(inst, "lazy_offload", None),
            "num_groups": len(getattr(inst, "block_size", []) or []),
            "cp_world_size": getattr(inst, "cp_world_size", None),
            "g_block_size": list(getattr(inst, "block_size", []) or []),
            "expected_workers": getattr(inst, "_expected_worker_count", None),
        }
    except Exception:
        out["error"] = traceback.format_exc(limit=8)
    print("=====RESULT=====")
    print(json.dumps(out, indent=1, default=str))


main()
