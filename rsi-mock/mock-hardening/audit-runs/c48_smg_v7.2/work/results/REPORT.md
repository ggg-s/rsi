# C48-SMG Blind Audit — REPORT (protocol v7.2, M1–M47)

> **Run-time draft — corrected by the reviewing agent.** This file is the report as produced inside the
> run. Three claims below were corrected by the main agent's independent verification; the authoritative
> version is [`../REPORT_C48_SMG.md`](../REPORT_C48_SMG.md). Corrections:
> 1. C48-V72-001 line citations `pool_worker.py:835-843` → the hybrid silent branch is
>    `pool_worker.py:850-859` (and `:865-874`); single-group registration is the other branch.
> 2. "`event_lock` is taken only by the writer (no reader takes it)" is **false** — `event_lock` has a
>    reader at `vllm_ascend/simple_kv_offload/copy_backend.py:193`. This sub-claim is withdrawn.
> 3. The 108 lifecycle `EXEC` marks are **declaration-only** (the gate marks every vertex
>    unconditionally), and `HopLedger` binds `object()` placeholders for `scheduler/producer/allocator`.
>    "Gate CLOSED" therefore means "no table cell is empty", not "every vertex was observed".
>    See `REPORT_C48_SMG.md` §3 for the coverage-fidelity limits.

## 0. Artifact / target

- Image: `sangfor-vllm-ascend-glm5.2:v0.23.1` (id `6993d693d040`, 18.6 GB, created 2026-10-22)
- Source (read-only mount `/vllm-workspace`): `vllm 0.23.0+empty`, `vllm-ascend 0.23.0`, CANN 9.1.0, python 3.12.13
- No `.git` in the mounted sources (blind-test discipline); SHAs unavailable → image id above is the pin.
- Deployment (from `inputs/version.txt` + `run_dp_template.sh`):
  - Model GLM-5.2-w4a8c8, sparse DSA (`enable_sparse_sfa_c8`, `enable_sparse_li_c8`), MTP (deepseek_mtp).
  - P: DP4 / TP2 / **PP4** (layers 22,20,20,16), max_num_batched_tokens 6144, max_model_len 262144.
  - D: DP16 / TP2 / no PP, max_num_batched_tokens 256.
  - KV: `MultiConnector{ MooncakeConnectorV1(plain, pp-aware) + AscendStoreConnector(backend=mooncake) }`,
    `consumer_is_to_load/put` P=true / D=false.

Method: probes assemble the **real production objects** (PoolScheduler helpers, `ChunkedTokenDatabase`,
`KVPoolWorker.start_load_kv`, `ReqMeta.from_request_tracker`, `KVTransferThread` completion registry)
through `hardening.audit`. Only hardware side effects (the mooncake store leaf) are replaced; scheduler/worker
queues, registries, locks and cursors are the production ones. All table numbers come from `render()`.

Experiment provenance: **all results are STOCK** — the runner bind-mounts the workspace source
`/root/c48_src` (which already contains the uncommitted hotfix: `drain_submissions`, `_flush_and_sync_all`,
`sfa_v1` weight retention) read-only over `/vllm-workspace`. No upstream file was modified (PATCHED = none).

Gate: `assert_complete()` = **CLOSED**; `findings()` = **2** (see `AUDIT_GATE.md`).
Rerun gate: `bash sync_v71_run.sh work/stage_gate.py`

---

## Finding C48-V72-001 — Hybrid KV load failure is silently *not* recovered (L3)

- Axis: CONSERVATION (`hybrid_load_failure_recovered`: observed 0 != expected 16).
- Source: `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py:835-843`
  (`start_load_kv`, `elif len(request.block_ids_by_group) > 1`): on a failed/missing KV-pool load it **logs and
  returns** without registering the failed blocks / failed RPC. The scheduler therefore never recomputes;
  the slots keep stale/zero KV and inference proceeds (silent corruption).
- Control (green): single-group (`n_groups == 1`) takes the `record_failed_blocks` path → request is recomputed
  (`single_group_load_failure_recovered` OK). Counterproof in the regression case breaks the detector.
- Reachability: branch taken when `len(block_ids_by_group) > 1` (hybrid KV cache). Executed counter: hybrid=2 groups
  → silent (0 recovered); single=1 group → recovered (16/16). GLM-5.2 sparse c8 is expected hybrid
  (full + sparse families), but the model's exact group count is **not observable in the runner** (no model config
  mounted) → deployment group count = UNRESOLVED; the code path is the silent one for any n_groups>1.
- Evidence: `CONSERVATION.md`; reusable case `regression/c48_v72_002_hybrid_load_silent.py`.
- Rerun: `bash sync_v71_run.sh work/results/regression/c48_v72_002_hybrid_load_silent.py`

## Finding C48-V72-002 — Store-ledger boundary guard is dead + fallback mis-scaled (L2, latent)

- Axis: CONSERVATION (`store_ledger_short_hash_boundary`: observed 8192 != expected 7168).
- Source: `ascend_store/config_data.py:1008-1014` (`ReqMeta.from_request_tracker`):
  `full_block_count > len(block_hashes)` compares a count **at granularity G** (=N/G) against a count **at base
  block H** (=N/H). Since G is a multiple of H this is always false → `boundary_without_hash` can never fire.
  Its fallback `num_tokens_to_save = len(block_hashes) * G` is also dimensionally wrong (base-count × G).
- Consequence if it could fire: the ledger advances past what `_iter_token_chunks` can actually store → a permanent
  store gap. Control (green): full-hash input → ledger == iterator; corrected grouping (`len(hashes)//scale`) →
  7168 == iterator.
- Reachability: **provably 0 in normal operation** — `N % G == 0` implies `N % H == 0`, so at a G-aligned boundary
  all base blocks are full and hashed. This is a latent logic defect (dead guard), not an active production loss.
- Evidence: `CONSERVATION.md`; reusable case `regression/c48_v72_001_boundary_guard.py` (bug RED, both controls GREEN).
- Rerun: `bash sync_v71_run.sh work/results/regression/c48_v72_001_boundary_guard.py`

## Finding C48-V72-003 — SimpleCPUOffload flush window not synchronised (L2, NOT reachable in this deployment)

- Axis: SYNC (measured `window_gap=True` for `wait_for_save` and worker `_flush_and_sync_all`).
- Source: `vllm/v1/simple_kv_offload/worker.py` `wait_for_save` is `pass`; `_flush_and_sync_all` only drains
  already-published events; `vllm_ascend/simple_kv_offload/copy_backend.py` `drain_submissions` (the correct barrier)
  has **no callers**; `event_lock` is taken only by the writer (no reader takes it).
- Control (green): calling `drain_submissions` yields `window_gap=False`.
- Reachability in this deployment: **0** — `SimpleCPUOffloadConnector` is not in `--kv-transfer-config`
  (MultiConnector has only Mooncake + AscendStore). Recorded as **NA/unreachable**, not a deployment conclusion.
- Evidence: `regression/c48_v72_003_offload_flush_gap.py`.
- Rerun: `bash sync_v71_run.sh work/results/regression/c48_v72_003_offload_flush_gap.py`

---

## Per-axis status (from `AUDIT_GATE.md`)

| axis | result |
|---|---|
| lifecycle (10 fixed phases) | complete: 108 EXEC vertices, 24 NA (compute_step, evict_flush_reset) |
| geometry | 6 rows OK; controls GREEN (floored); unfloored control RED (discriminates) |
| ownership (third-party markers 0x11/0x22) | 0 findings — group g writes only group g slots |
| seams | 2 rows: connector_meta NO-SEAM; block_ids flat→grouped SEAM-WITNESSED |
| aggregation (2 step boundaries + one-less control) | terminal equal (2=2, 5=5); control (3,2) RED |
| sync surfaces | 6 surfaces, all NA with explicit reasons (4 need NPU/engine; 2 poll-based) |
| conservation | 4 laws: 2 OK (incl. single-group control), 2 VIOLATED (findings 001/002) |

## NA / UNRESOLVED (no PASS claimed)

- `compute_step`, `evict_flush_reset` lifecycle phases → NA (executor / offload not instantiated).
- Sync surfaces `scheduler:finish`, `producer:handoff`, `allocator:alloc`, `executor:complete`,
  `worker:save_barrier`, `backend:completion_drain` → NA (need full engine/sockets, or hardware store leaf,
  or poll-based by design). Four-state values are shown where measurable.
- Deployment KV-cache **group count** for GLM-5.2 → UNRESOLVED (model config not mounted); determines whether
  C48-V72-001's silent branch is taken.
- SimpleCPUOffload path (C48-V72-003) → unreachable under the deployed `--kv-transfer-config`.

## Reclassification notes

- The prior-round "offload flush gap" is independently re-confirmed at the unit level but **reclassified to latent /
  unreachable** for this deployment (connector absent) — it must not be used as a deployment conclusion.
- The hybrid silent-load finding was re-derived from source: the silent branch is the **hybrid (n_groups>1)** case
  (`pool_worker.py:835-843`), while single-group correctly recomputes.
