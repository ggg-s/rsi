# ROUNDS — gate closure log

## Round 1 — first full gate run: OPEN (probe-side defects only)
`assert_complete()` raised. All failures were in **my own probes**, not upstream:
1. Conservation `single_group_load_failure_recovered` used `len(invalid_ids)` (1 block id) vs `token_len_chunk`
   (16 tokens) — unit mismatch. Fixed: recovered tokens = `token_len_chunk` iff invalid blocks registered.
2. Seam `block_ids flat->grouped` called `normalize_block_ids_by_group(list, 2)` (2 args) and indexed `[1][0]`;
   real signature is `normalize_block_ids_by_group(block_ids)` returning `[flat.copy()]`. Fixed to call the real
   normalizer and consume via `sum(len(g) for g in ids)`.
3. Aggregation called `add_stored_request(rid, layers)` / `dec_stored_request(rid, n)`; real signatures are
   one-task-per-call (no n). Fixed to loop per layer.
4. `KVTransferThread(None, real_db, ...)` failed because `ChunkedTokenDatabase.group_block_len` is keyed, not a
   list. Fixed with a minimal config stub `{0:[1,1],1:[1]}` (bookkeeping-only surface).

## Round 2 — gate CLOSED
`assert_complete()` = CLOSED. `findings()` = 2:
- `CONSERVATION store_ledger_short_hash_boundary` (observed 8192 != 7168)
- `CONSERVATION hybrid_load_failure_recovered` (observed 0 != 16)

Per-axis: lifecycle complete (108 exec / 24 na), geometry 0 findings (6 rows, controls green), ownership 0,
seams 0 (2 rows), aggregation 0, sync 6 NA, conservation 2 violations.

## Round 3 — independent verification of regression cases (current image)
- `c48_v72_001_boundary_guard.py` → DETECTED=True (bug RED, full-hash + corrected-grouping controls GREEN).
- `c48_v72_002_hybrid_load_silent.py` → single-group recompute_would_trigger=True (control), hybrid=False (silent).
- `c48_v72_003_offload_flush_gap.py` → wait_for_save & _flush_and_sync_all window_gap=True; drain_submissions
  control window_gap=False.

## Open / unresolved (honest, not PASS)
- GLM-5.2 KV-cache group count (decides reachability of C48-V72-001) — model config not mounted in runner.
- SimpleCPUOffload (C48-V72-003) — connector absent from deployed `--kv-transfer-config` → unreachable.
- Hardware/engine surfaces (scheduler finish, Mooncake handoff, allocator, executor, save barrier) — NA.
