"""C48 audit case: AscendStoreConnector failed-load bookkeeping (L2/L3, CPU-only).

Object      : vllm_ascend...ascend_store.pool_worker.KVPoolWorker.start_load_kv
Real code   : KVPoolWorker.start_load_kv, ChunkedTokenDatabase, record_failed_blocks
Leaf replaced: the remote store (`m_store.get`), i.e. the external KV store backend
"""
import sys, json, types, threading, traceback

sys.path.insert(0, "/pkg/mock-hardening")
sys.path.insert(0, "/pkg/mock-runtime/mock_packages")
from mock_bootstrap import install as mock_install
mock_install(strict=False)

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import (
    ChunkedTokenDatabase, KeyMetadata)
import vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker as pw

R = {"cases": {}, "verdict": {}}

class FailStore:
    def get(self, keys, addrs, sizes):
        return [1] * len(keys)

def make_req(n_groups, block_ids_per_group=None):
    bs = 16
    nb = block_ids_per_group or [[5 + i] for i in range(n_groups)]
    req = types.SimpleNamespace(
        req_id="r0",
        load_spec=types.SimpleNamespace(can_load=True, kvpool_cached_tokens=bs,
                                        vllm_cached_tokens=0, token_len=bs),
        block_hashes=["h0"],
        block_ids_by_group=nb,
        kv_cache_group_ids=list(range(n_groups)),
        token_len_chunk=bs,
        skip_null_blocks_by_group=False,
    )
    return req

def make_worker(n_groups):
    w = KVPoolWorker.__new__(KVPoolWorker)
    meta = [KeyMetadata(model_name="glm", head_or_tp_rank=0, pcp_rank=0, dcp_rank=0,
                        pp_rank=0, kv_cache_group_id=i) for i in range(n_groups)]
    w.current_layer = 0
    w.layerwise_retrievers = []
    w.use_layerwise = False
    w.use_gva_layerwise = False
    w.load_async = False
    w.cache_transfer_granularity = 16
    w.group_uses_align_state = [False] * n_groups
    w.grouped_block_size = [16] * n_groups
    w.tp_rank = 0
    w.token_database = ChunkedTokenDatabase(meta, [16] * n_groups, None,
                                            use_hybrid=(n_groups > 1), hash_block_size=16)
    w.token_database.set_group_buffers({g: [0x100000 + g * 0x10000] for g in range(n_groups)},
                                       {g: [64] for g in range(n_groups)},
                                       {g: [64] for g in range(n_groups)})
    w.m_store = FailStore()
    w._invalid_block_ids = set()
    w._invalid_block_ids_lock = threading.Lock()
    return w

def run_case(n_groups):
    w = make_worker(n_groups)
    req = make_req(n_groups)
    KVPoolWorker.start_load_kv(w, types.SimpleNamespace(requests=[req]))
    invalid = w.get_block_ids_with_load_errors()
    return {"groups": n_groups, "failed_remote_load": True,
            "block_ids_by_group": req.block_ids_by_group,
            "invalid_block_ids_reported": sorted(invalid),
            "recompute_would_trigger": bool(invalid)}

try:
    R["cases"]["single_group_control"] = run_case(1)
    R["cases"]["hybrid_2groups"] = run_case(2)
    R["cases"]["hybrid_2groups_b"] = run_case(2)  # repeatability

    # L3 counterproof: break the failure detector -> positive control must disappear
    orig = pw.record_failed_blocks
    pw.record_failed_blocks = lambda ids, ret: set()
    try:
        R["counterproof_detector_broken"] = run_case(1)
    finally:
        pw.record_failed_blocks = orig

    R["verdict"] = {
        "single_group_reports_failure":
            bool(R["cases"]["single_group_control"]["invalid_block_ids_reported"]),
        "hybrid_silently_empty":
            R["cases"]["hybrid_2groups"]["invalid_block_ids_reported"] == [],
        "counterproof_detector_disables_positive":
            R["counterproof_detector_broken"]["invalid_block_ids_reported"] == [],
        "finding": "SILENT-LOAD-FAILURE-ON-HYBRID",
    }
except Exception as e:
    R["fatal"] = repr(e) + "\n" + traceback.format_exc()

print("=====RESULT=====")
print(json.dumps(R, indent=2, default=str))
