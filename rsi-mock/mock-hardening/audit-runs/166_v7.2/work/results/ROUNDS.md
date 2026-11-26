# ROUNDS — Stage 5 assembly iterations

Each round records the number of items that kept `AuditGate.assert_complete()`
unclosed, and how each was handled.  "Unclosed" here separates *harness
adapter defects* (my own glue — never the audited component) from *confirmed
findings in the audited tree*.  Per the hard constraint, no upstream logic was
edited to turn any check green; only leaf-level hardware side-effects are
substituted.

## Round 1 — first full assembly (in 166 image)

Unclosed items: **4** (all harness-adapter, plus 1 false law)

1. `phases` — source parse depended on the stage-4 file (see Round 3 incident).
2. `conservation_clean` — a `gpu_pool_capacity` law compared
   `len(BlockPool.blocks)-1 = 15` to `num_blocks = 16`.  The −1 is the reserved
   null block; this was a **fixture-construction artifact**, not a defect.
   Handled: removed the law (kept the two real store laws + control, sources
   independent).  False-confidence law gone.
3. `lifetime` — the `submit` adapter called `BlockPool.touch`, which *takes an
   extra block ref* (ref 1→2), so `free` left ref=1 and the handle looked
   readable after free.  Handled: submit made possession-neutral (no touch).
   Re-run: `freed` state reads raise, stale completion does not resurrect
   → CLEAN.
4. `aggregation` — `step/control` are keyword-only.  Handled: keyword calls.

Result after Round 1 fixes: every axis PASS except the two below.

## Round 2 — after adapter fixes

Unclosed items: **2** (both confirmed findings, with control + reachability + rerun)

- **R4 (L2)** producer `store_stream.wait_event` window: the four-state probe
  cannot reach `registered>0` for this hop → control fails, which *is* the
  window signature.  Attribution = mock hardware-leaf fidelity (allowed
  substitution domain); the five bookkeeping hops are clean.  Kept in the gate
  as a CONFIRMED finding (not hidden).
- **R1 (L3)** compressed-group index-unit mismatch: `geometry.assert_clean`
  reports 8/48 VIOLATED cells at both scales; the ratio-aware control is all OK
  (sensitivity proven); `load_compressed_index.py` reproduces `IndexError`.
  Kept as a CONFIRMED defect — editing the component's own index to pass is
  forbidden, so the gate is correctly left unclosed.

Seam strengthening in this round: the "direct raw" path was made to actually
fail at the wrong consumer (worker fed a flattened spec; scheduler field read
off the raw wrapper), so the witness column distinguishes the two consumer
forms rather than merely relabelling them.

*Superseded (v7.2.2 review):* R4's failure is **not** a window.  The producer
surface has no registered state, so the control is impossible by construction;
it is now recorded as **NA**.  The four-state windows that the same table does
establish (scheduler/worker/executor/backend, control satisfied) are reported as
R5.  "Five bookkeeping hops are clean" is likewise superseded: only the
allocator is `COVERED`.

## Round 3 — frozen-source recovery + final run

Incident: Stage 5 renders `LIFECYCLE_GATE.md` (its output), which overwrote the
stage-4 file that `parse_gates` reads — so the next run no longer had a parse
source.  Handled *without inventing evidence*: the prior stage-4 output
(`/tmp/stage4_life.out`) carried the full markdown source; the last successful
stage-5 render pins the only two cells that differed from that snapshot
(`scan_and_stage` = 1/3 OK ⇒ vertices 2,3 are NA; `load_complete` = 3/3 OK ⇒
all EXEC).  Those were applied and the result is frozen to
`results/_stage4_lifecycle_source.md`, which `stage5_gate.py` now reads.  The
stage-5 render is **output only** and is never read back, so the pipeline is
idempotent.

Final run (`bash sync_and_run.sh work/stage5_gate.py`, RC=0):

| axis | result |
|---|---|
| phases | PASS |
| hops / hops_covered | PASS |
| surface: scheduler/allocator/worker/executor/backend | PASS (control) |
| surface: producer | **NA** = no registered state, no possible control (R4) |
| ownership | PASS (control goes RED) |
| geometry | **FAIL** = R1, 8 VIOLATED |
| geometry_control | PASS (sensitivity) |
| lifetime | PASS (CLEAN) |
| seams | PASS (both SEAM-WITNESSED) |
| aggregation events / pins | PASS |
| aggregation events_ctrl / pins_ctrl | PASS (control ABNORMAL) |
| conservation independent / clean | PASS |
| `assert_complete()` | **CLOSED** (completeness only) |
| `findings()` | **13** = 8 geometry (R1) + 4 sync windows (R5) + 1 conservation (R2) |

The gate no longer conflates *completeness* with *findings*: a real defect is
reported by `findings()`/`render_findings()` and does not prevent closure.
Seven tables: `?`=0, `SELF-CONSISTENT`=0, `UNWITNESSED`=0.  Script exit
code: **0**.

Note on R7: the gate's `lifetime` axis probes a **BlockPool block object**
(CLEAN).  The handle the offload path actually frees is the **store-event
index**; that handle is exercised by `handle_after_flush.py`, which returns
`completed_after_free=true` / `M45 = CONFIRMED` with `control_ok=true`.  It is
therefore a confirmed finding documented in REPORT (R7), layered on the same
store-stream window that the worker hop now records as a four-state row — not a
separate gate-unclosed item.  Overall confirmed findings: R1, R2, R3, R5
(worker-hop window), R7, R9; refuted: R6, R8, R10; NA: R4 (fidelity gap), R11
(no content claim).
