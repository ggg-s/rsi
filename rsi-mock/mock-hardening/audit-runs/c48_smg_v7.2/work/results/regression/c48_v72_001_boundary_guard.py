"""c48_v72_001 - AscendStore store-ledger boundary guard is dead (latent).

Finding: vllm_ascend/.../ascend_store/config_data.py:1010
  boundary_without_hash = target % cache_transfer_granularity == 0 and \
                          full_block_count > len(block_hashes)
  full_block_count is a COUNT AT granularity G, len(block_hashes) is a COUNT AT
  base block H.  Since G is a multiple of H, full_block_count (=N/G) is always
  <= len(block_hashes) (=N/H) -> the guard can never fire.  Its fallback
  num_tokens_to_save = len(block_hashes) * G is also dimensionally wrong
  (base-count * G).

Expected (correct grouping): when the last base block has no hash yet at a
G-aligned boundary, the ledger must retreat to floor(len(block_hashes)/scale)*G
so it matches what the real _iter_token_chunks can actually store.

Run: bash sync_v71_run.sh work/results/regression/c48_v72_001_boundary_guard.py
"""
import sys, traceback
sys.path.insert(0, "/pkg/mock-runtime/mock_packages")
sys.path.insert(0, "/pkg/mock-hardening")
try:
    from mock_bootstrap import install as _mi
    _mi()
except Exception as e:
    print("mock_bootstrap skip:", repr(e), flush=True)

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import config_data as cd
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler

H = 128
GROUPS = [(0, "c1", 128), (1, "c8", 128)]
s = KVPoolScheduler.__new__(KVPoolScheduler)
s.lcm_block_size = H
s.grouped_block_size = [b for _, _, b in GROUPS]
s.kv_cache_group_ids = [g for g, _, _ in GROUPS]
s.kv_cache_group_families = [f for _, f, _ in GROUPS]
s.cache_transfer_granularity = KVPoolScheduler._infer_cache_transfer_granularity(s)
G = s.cache_transfer_granularity

db = cd.ChunkedTokenDatabase(
    metadata=[cd.KeyMetadata("glm", 0, 0, 0, 0, g, "kv", fam) for g, fam, _ in GROUPS],
    block_size=[b for _, _, b in GROUPS], partitions=None, use_hybrid=True, hash_block_size=H)

def keys(n): return ["h%05d" % i for i in range(n)]

def storable(n, n_hash):
    best = None
    for g, fam, b in GROUPS:
        ids = list(range(g * 1_000_000, g * 1_000_000 + n // b + 4))
        ch = list(db._iter_token_chunks(n, keys(n_hash), kv_cache_group_id=g, cache_family=fam, block_ids=ids))
        span = sum(e - st for st, e, _k, _b in ch) * max(cd.infer_cache_family_ratio(fam), 1)
        best = span if best is None else min(best, span)
    return best

def tracker(n):
    ids = [list(range(g * 1_000_000, g * 1_000_000 + n // b + 4)) for g, _f, b in GROUPS]
    return cd.RequestTracker(req_id="r", token_len=n, allocated_block_ids_by_group=ids, num_saved_tokens=0)

def ledger(n, n_hash):
    m = cd.ReqMeta.from_request_tracker(tracker(n), G, block_hashes=keys(n_hash))
    return (m.save_end_token - m.save_start_token) if m else 0

n, nh = 8192, 8192 // H - 1            # one base block short at a G-aligned boundary
obs, exp = ledger(n, nh), storable(n, nh)
guard_dead = (len(keys(nh)) < n // H) and (n % G == 0)
scale = cd.get_cache_family_granularity(128, "c8") // H
correct = (nh // scale) * G

print("====== RESULT ======")
print(f"case=c48_v72_001_boundary_guard N={n} n_hash={nh} G={G} scale={scale}")
print(f"full_block_count={n//G} len(block_hashes)={nh} -> boundary_without_hash_fires={n//G > nh}")
print(f"ledger(observed)={obs} storable(real iterator)={exp} match={obs == exp}")
print(f"correct_grouping_guard={nh//scale} blocks -> corrected_ledger={correct} green={correct == exp}")
print(f"verdict={'FAIL: boundary guard is dead -> ledger over-counts by %d tokens' % (obs-exp) if obs != exp else 'PASS'}")
print("counterproof: set nh = 8192//H (full hashes) -> ledger should equal iterator")
o2, e2 = ledger(n, 8192 // H), storable(n, 8192 // H)
print(f"control_full_hash ledger={o2} iterator={e2} match={o2 == e2}")
print(f"DETECTED={obs != exp and o2 == e2}")
