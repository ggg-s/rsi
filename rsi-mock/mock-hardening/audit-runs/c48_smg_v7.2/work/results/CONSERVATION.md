| law | phase | observed | expected | sources | verdict |
|---|---|---|---|---|---|
| store_ledger_aligned | store | 8192 | 8192 | ReqMeta.from_request_tracker.save_end-save_start / ChunkedTokenDatabase._iter_token_chunks span(min across groups) | OK |
| store_ledger_short_hash_boundary | store | 8192 | 7168 | ReqMeta.from_request_tracker.save_end-save_start / ChunkedTokenDatabase._iter_token_chunks span(min across groups) | VIOLATED |
| hybrid_load_failure_recovered | load | 0 | 16 | worker.get_block_ids_with_load_errors() after start_load_kv (hybrid) -> recovered tokens / request.token_len_chunk (must be recovered by recompute) | VIOLATED |
| single_group_load_failure_recovered | load | 16 | 16 | worker.get_block_ids_with_load_errors() after start_load_kv (single) -> recovered tokens / request.token_len_chunk (recompute path) | OK |
