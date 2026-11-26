# 166_v7.2 — REFUTED hypothesis guards (R6 / R8 / R10)

This directory freezes the *negative controls* that the 166 v7.2 blind audit already
ran.  A GREEN reading here means **the suspected defect does not exist** (the
hypothesis is **REFUTED**) — it does **not** mean "the feature works" and it is not
a functional pass.  Do not rewrite the probes: they are the published audit scripts.

Target fingerprint (from `e2e/manifest.tsv`):
`img=sha256:08278eb1f656;vllm=0.25.1;asc=0.19.1rc2.dev1265+g50e0ce608;torch=2.10.0+cpu;tp=1;eager;6-groups`

## Hypotheses and original criteria

| id | hypothesis (suspected defect) | original criterion | script entry | GREEN means |
|---|---|---|---|---|
| **R6** | CPU block batch release (`free_blocks`) writes into a *third-party* slot | free an owned block on the real `BlockPool`; only the owned slot may change. A sensitivity control that frees owned **+ neighbour** must be detected | `work/stage5_gate.py` → `<<<FILE:OWNERSHIP>>>` (`cpu_block_free_batch`, real `BlockPool.free_blocks`) | `assert_only(owned): PASS` **and** `sensitivity control: RED` ⇒ isolation holds ⇒ R6 REFUTED |
| **R8** | per-step accumulation drops / double-processes items; event table and in-flight pin table diverge at the end | run 2 interleaved requests on one scheduler/worker; final event-table ⊆/== in-flight pin table, no unattributed completion | `work/results/regression/concurrent_two_requests.py` | `event_table_consistent=true`, `unattributed_completions=0`, `verdict.single_wild_pointer=REFUTED` ⇒ R8 REFUTED |
| **R10** | preempt flush drops an already-stored page ⇒ permanent leak | refs 2→1 on flush, →0 on the next poll, ledger retains 2, no pending residue | `work/results/regression/store_preempt_flush_ok.py` | `refs_after_flush={1:1,2:1}`, `refs_after_next_poll={1:0,2:0}`, `ledger=2`, `verdict=CONFIRMED_OK` ⇒ not a leak ⇒ R10 REFUTED |

### R6 note (important)

The 166 baseline report lists `work/results/regression/handle_after_flush.py` on the
R6 row.  That script is kept here as the REPORT-cited companion
(`evidence/guard_r6_handle_after_flush.txt`), but **its own verdict is
`M45_complete_after_free_resurrection=CONFIRMED`**, which is an unrelated
resurrection defect, *not* an R6 GREEN.  The actual R6 isolation witness is the
`OWNERSHIP` probe emitted by the existing `work/stage5_gate.py`; that is what
`evidence/guard_r6.txt` records.

## Evidence (2026-11-19, 166 via `-J root@127.0.0.1:19922`)

| file | producer | key reading |
|---|---|---|
| `evidence/guard_r6.txt` | `stage5_gate.py` OWNERSHIP section | `assert_only(owned): PASS` ; `sensitivity control: RED as required` |
| `evidence/guard_r6_handle_after_flush.txt` | `handle_after_flush.py` | `M45=CONFIRMED`, `control_ok=true` (companion / R7, **not** R6) |
| `evidence/guard_r8.txt` | `concurrent_two_requests.py` | `event_table_consistent=true` (stock/control/flush), `unattributed_completions=0`, `single_wild_pointer=REFUTED` |
| `evidence/guard_r10.txt` | `store_preempt_flush_ok.py` | `refs 2→1→0`, `ledger=2`, `pending=0`, `CONFIRMED_OK` |
| `evidence/stage5_gate_full.txt` | `stage5_gate.py` | full board output (provenance for the OWNERSHIP excerpt) |

Each producer run used the audit's existing inner invocation (the same one
`sync_v71_run.sh` performs after sync):

```bash
cd /root/blind_v7 && PKG=/root/blind_v7/rsi-mock \
  bash /root/blind_v7/rsi-mock/mock-hardening/scripts/run_in_image.sh \
  python3 /pkg/<script>
```

No vllm server is started; `run_in_image.sh` spins a short-lived `--rm` container
that only executes the Python probe.

## Reproduce

```bash
bash e2e/cases/166_v7.2/refuted-guards/run.sh
```

Overrides: `JUMP=user@host:port`, `TARGET=user@host`, `PKG=/root/blind_v7/rsi-mock`.
