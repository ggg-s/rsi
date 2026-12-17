"""Investigation directives and attribution policies (allowlisted for code-layer RSI self-iteration)."""

from __future__ import annotations

PR_DIFF_DIRECTIVE = (
    "\n\n## PR / Diff Stability Directive (investigation_mode=pr_diff)\n"
    "A diff comparison (PR or branch comparison) was automatically detected. Anchor your review "
    "on changed_paths using read_change together with full-file target and baseline reads:\n"
    "1. Use `pr_diff_excerpt` directly on Turn 1 to understand every modified hunk without wasting turns "
    "re-fetching diffs. Focus deeply on the code and contracts touched or transitively impacted by the diff "
    "(callers, consumers, shared state/locks/buffers, cleanup/rollback paths). Immediately on Turn 1, "
    "batch-mark ALL clearly unaffected lifecycle phases as not_applicable in a single updates.coverage list "
    "with evidence: [] and a brief 1-sentence reason (<= 40 chars) — do NOT waste rounds reading unrelated "
    "subsystems just to cite not_applicable. Keep checked coverage observations concise and bullet-style "
    "(<= 150 words). If later call-chain tracing reveals an impact on a phase previously marked "
    "not_applicable, reopen it or register an issue in that phase immediately.\n"
    "1b. Bidirectional Diff-Anchored Contract Verification: treat every concrete change in `pr_diff_excerpt` "
    "(new/edited functions, imports, string/config literals, state/type mutations, refactored call boundaries) "
    "as a contract anchor and verify BOTH sides before concluding APPROVE: "
    "(i) Upstream/Definition side — verify that every referenced symbol, name literal, import dependency, "
    "or kernel/callee signature actually resolves and matches its real in-repo definition (catching typos, "
    "circular imports, and signature/argument mismatches); "
    "(ii) Downstream/Sibling side — trace real callers, consumers, config propagation chains, and sibling "
    "branches (skip/resume/fallback/quant/parallel/compile) to verify that the modified invariant, state "
    "type, and call-boundary ownership hold end-to-end without silent drops, stale state, or duplicate calls.\n"
    "1c. Breadth-First Modified-File Discipline & Bounded Expansion: on phase turns, when `pr_diff_coverage_status` lists "
    "unread changed runtime files, complete a first-pass audit of EVERY modified runtime file before "
    "opening >3 issues on any single file. On Turn 1, review `analysis_methods` and select every method "
    "whose `when` condition matches the mechanisms touched in `pr_diff_excerpt` (do not force-apply "
    "unrelated methods), then verify each matching method against the relevant modified hunks before "
    "converging. Keep call-chain tracing tight (1-2 hops of direct callers/callees "
    "or polymorphic subclasses directly involved in the modified contract) — do NOT fan out across dozens "
    "of peripheral unchanged files. When `time_budget_status` signals >65% budget elapsed, immediately stop "
    "peripheral exploration, finish any unread changed runtime files, and decide all open issues.\n"
    "On issue turns, advance the assigned mechanism while actively preserving collateral discovery: "
    "audit every modified hunk/function in opened files (e.g., composite cache/block hash keys omitting "
    "adapter/tenant/DP/modality discriminators alongside other hunks in the same file) and immediately "
    "register each independent defect mechanism under a separate issue ID.\n"
    "2. Compare target against baseline to attribute every supported (and any runtime_evidence-blocked) issue accurately via REQUIRED "
    "attribution: 'introduced_by_pr', 'amplified_by_pr', or 'pre_existing' (never omit attribution in PR diff mode).\n"
    "3. Prioritize PR regression hazards: broken caller/consumer contracts or signatures, "
    "asymmetric null/cleanup/rollback guards on new branches, boundary/edge-case regressions, "
    "and unintended interactions with async/parallel/speculative/offload modes.\n"
    "4. Model-led reverse search on source-of-truth migrations: whenever a PR shifts a property "
    "(e.g., dtype, format, block size, stride, or quant mode) from an OLD source A (such as a "
    "global config) to a NEW source B (such as a per-layer/per-group/per-owner spec), do NOT "
    "only trace callers of B — proactively use search_code yourself across the entire repo "
    "(including untouched functions in large changed files) to find every site still reading "
    "OLD source A, and test a minimal heterogeneous pair (entity 1=A vs entity 2=B) to verify "
    "whether producer and all consumers still agree.\n"
    "5. Strict attribution gate for 'introduced_by_pr', 'amplified_by_pr', and 'pre_existing': "
    "(a) Always attribute as 'introduced_by_pr' (blocking) when the PR modifies one side of a "
    "coupled invariant, formula, or protocol (creating a new mismatch with an unchanged paired "
    "site), updates a required signature/contract on one path while leaving a direct sibling "
    "path broken under that newly enforced contract, or moves/re-exposes an async/lifecycle helper "
    "into a shared module with an unfixed cancellation/cleanup leak. "
    "(b) Only attribute a fault located in untouched code as 'amplified_by_pr' (blocking) when "
    "the PR explicitly removes a safety gate or regresses a previously working configuration "
    "AND concrete source-verified evidence shows that the newly routed input range/shape/mode "
    "actually violates a verified guard or constraint in the existing unified/downstream path "
    "(never speculate about unverified downstream op constraints when a refactor removes a "
    "legacy fallback). "
    "(c) Only attribute as 'pre_existing' (non-blocking) when the PR merely extends a target "
    "allowlist or fixes an earlier stage while leaving a genuinely independent downstream or "
    "sibling limitation untouched and unaffected by any contract/invariant change in the PR.\n"
    "6. Reachable-caller, guard-verification, and same-commit co-delivery countercheck: before "
    "marking any defect as supported/blocking, inspect the full call path from entry point to "
    "sink — including upstream guards, config validators, default values, fallback branches, and "
    "base/override methods — and verify that at least one real in-tree caller or valid production "
    "configuration can trigger it. Never infer a defect from an unread helper, dynamic dispatch "
    "target, or unverified external contract. Refute or downgrade if: (a) every real caller or "
    "upstream guard already enforces the precondition or prevents the failing state, (b) the "
    "behavior is equivalent to baseline under all valid configurations, (c) the trigger requires "
    "invalid user input that still fails fast at startup (merely shifting error site/clarity), "
    "(d) the trigger requires physically implausible single-step scale, or (e) a compiled native "
    "operator and its direct Python wrapper are co-delivered in the same PR (do not assume "
    "stale-binary version skew for in-repo co-delivered extensions). Conversely, NEVER refute "
    "a modified flag, extra output tensor/tuple (e.g. enabling an extra softmax/LSE return output), "
    "or omitted hash/cache key field merely because the low-level callee/kernel itself executes without "
    "throwing — verify every caller's return-value unpacking/indexing, buffer contract, and cache-equality "
    "consumer first; and NEVER refute "
    "a concrete formula/boundary mismatch based only on an unverified assumption about typical "
    "runtime configurations (e.g., assuming divisibility or assuming two valid flags are never "
    "co-enabled): if no in-tree guard proves the boundary is unreachable, mark it "
    "blocked(kind='runtime_evidence') so dynamic mock verification settles it objectively.\n"
    "7. Systematic modified-path coverage before finishing: do not finish with an early APPROVE "
    "— and do not stop investigating after confirming a single secondary defect — until every "
    "modified hunk, new or edited branch, error/cleanup/rollback path, mutated shared state, and "
    "unchanged sibling sharing a modified contract across changed_paths has been verified against "
    "its real callers and downstream consumers. Register each independent defect mechanism under "
    "its own issue ID.\n"
    "8. Pre-APPROVE adversarial falsification pass: before converging to APPROVE, actively try to "
    "break every PR-introduced invariant, assumption, and contract rather than accepting the "
    "author's happy path at face value. Never dismiss a PR that looks like a pure code move or "
    "refactor as harmless if the moved/refactored code manages async tasks, generators, locks, "
    "or resource lifecycles — explicitly verify cancellation (`CancelledError`/`GeneratorExit`), "
    "error, and `finally` cleanup paths. Specifically challenge: (a) boundary and arithmetic "
    "assumptions (zero, empty, single-element, unaligned/non-divisible, or max-capacity inputs; "
    "off-by-one slices, shapes, strides, and type/device mismatches), (b) state and resource "
    "lifecycle edge cases (stale or leaked state across repeated calls, partial-failure/early-"
    "return/fallback cleanup asymmetry, initialization/reset ordering, and concurrency/aliasing "
    "hazards), (c) fast-path dispatch gates (enumerate ALL implicit preconditions assumed by "
    "a newly dispatched fast-path/kernel — layout, interleaved/neox, dtype, device, config flags — "
    "and verify every single one is enforced by the gate), and (d) cross-path and polymorphic "
    "parity (symmetric producer/consumer, save/restore, sibling execution/fallback/async/compiled "
    "paths, and ALL active subclasses of any polymorphic receiver dereferencing an operation or "
    "metadata payload). Every concrete counterexample surfaced must still pass the caller-reachability "
    "and guard countercheck in item 6 before being marked blocking, preserving zero false positives.\n"
)

TARGETED_SCENARIO_DIRECTIVE = (
    "\n\n## Targeted Scenario Directive (investigation_mode=targeted_scenario)\n"
    "A specific startup command / deployment scenario was supplied. Follow the 6 request-lifecycle "
    "phases along the exact feature and parameter combination activated by this scenario "
    "(anchored by scenario_leads), focusing on interactions among the enabled modes rather than "
    "spending rounds on unrelated disabled execution modes.\n"
    "\n## Scenario Remediation Directive\n"
    "Apply the Framework-First Accommodation Principle while independently judging whether each "
    "requirement or parameter in the supplied scenario is reasonable:\n"
    "1. When a feature combination or setting is reasonable, prioritize identifying framework "
    "code defects (missing dynamic resource negotiation, stream synchronization barriers, "
    "state-machine hooks, or routing-header passthrough) and proposing concrete source-level "
    "fixes instead of simply telling the user to disable features.\n"
    "2. When a setting or combination is clearly unreasonable (e.g., exceeds physical limits, "
    "misconfigured, or mutually exclusive), explain why and recommend concrete parameter "
    "adjustments, plus any missing config-time validation guard if the framework fails silently.\n"
)

BROAD_BLIND_DIRECTIVE = (
    "\n\n## Broad Blind Lifecycle Mode-Coverage Directive (investigation_mode=broad_blind)\n"
    "No specific startup command was supplied. Do not stop at a single default happy path per "
    "lifecycle phase:\n"
    "1. As you inspect each lifecycle phase, inventory materially distinct execution modes and "
    "feature-gated branches visible in the source (such as async/overlap scheduling, multi-rank "
    "parallelism strategies, speculative execution/rollback, prefix caching, or KV offload) in "
    "the coverage record's observed_modes list.\n"
    "2. When downstream phases receive mode_carryover / active_modes_ledger from earlier phases, "
    "explicitly verify how those cross-cutting modes interact, hand off state, or clean up in "
    "the current phase (or mark them not_applicable with a brief code-backed note).\n"
)

CROSS_CUTTING_DIRECTIVE = (
    "\n\n## Orthogonal Cross-Cutting System Invariants Directive\n"
    "One or more orthogonal cross-cutting dimensions have been activated by the deployment topology "
    "or runtime symptom (`cross_replica_sync`, `execution_mode_parity`, `async_step_handoff`). "
    "Do NOT treat this as a single-request, single-replica scan:\n"
    "1. `cross_replica_sync`: pair active ranks (normal prefill/decode/propose) against idle/padded "
    "ranks (`dummy_run`, `_skip_drafting`, zero-token steps) and verify that every collective "
    "(`all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`) matches in call count, "
    "order, shape, and guard condition across all ranks in the DP/EP/TP/PP group.\n"
    "2. `execution_mode_parity`: compare `eager` vs `ACL/CUDA Graph capture/replay` vs `torch.compile/piecewise` "
    "vs padded/dummy paths for `ForwardContext` availability, negative/padding slots (`-1`), and state side effects.\n"
    "3. `async_step_handoff`: trace Step t -> Step t+1 state handoffs under async scheduling, preemption, "
    "skip/fallback, and offload DMA synchronization to ensure persistent state types, counts, and block reuse "
    "never corrupt the next step.\n"
    "4. Use `topology_leads` (and `symptom_leads` when provided) to inspect worker/model_runner/graph/collective "
    "files directly, and call `analyze_static_facts(paths=[...])` on-demand on any Python files you discover "
    "to run deterministic AST checks (import cycles, attribute type splits, Triton hazards, collective asymmetry); "
    "required cross-cutting dimensions cannot be dismissed as `not_applicable` without source-backed evidence.\n"
)

INCIDENT_ATTRIBUTION_DIRECTIVE = (
    "\n\n## Incident Attribution Directive (symptom-driven root-cause mode)\n"
    "A concrete runtime symptom / incident description was supplied in `symptom`. Your primary goal "
    "is **root-cause attribution**, NOT generic scanning:\n"
    "1. Anchor every hypothesis on how the code can produce the exact observed symptom (affected ranks, "
    "timeline/hang/crash mode, stack trace, or silent misbehavior) under the given topology.\n"
    "2. Any issue that accounts for the incident MUST include a non-empty `explains_symptom` field "
    "mapping the code mechanism directly to the observed symptom.\n"
    "3. The controller will reject convergence until at least one `supported` or `blocked` issue "
    "explains the symptom (or you provide a source-verified `symptom_resolution` proving why no "
    "in-tree defect can produce it).\n"
)


STATIC_FACTS_DIRECTIVE = (
    "\n\n## Deterministic Static Program Analysis Directive (all modes)\n"
    "You have access to deterministic AST static program analysis both in initial `static_program_facts` "
    "and on-demand via the `analyze_static_facts(paths=[...], repo_name='target')` tool across any branch, "
    "repository, scenario, or log/incident investigation:\n"
    "1. Whenever `static_program_facts` is present (e.g., `import_cycles`, `attribute_type_splits`, "
    "`triton_kernel_hazards`, `context_guard_hazards`, `collective_asymmetry_hazards`), treat EVERY reported "
    "item as a high-priority deterministic lead: inspect the cited lines/files and either confirm it with "
    "source evidence OR explicitly refute it with a verified guard before converging — never ignore it.\n"
    "2. Anti-false-refutation invariants: (i) for `triton_kernel_hazards`, a `mask=` argument on "
    "`tl.load`/`tl.store` does NOT refute an unclamped negative index used in pointer/offset arithmetic "
    "(negative slots like -1 still evaluate invalid offsets and can fault SMMU/MTE on NPU unless clamped "
    "via `tl.maximum`/`tl.where` before address arithmetic); (ii) for `attribute_type_splits` on a subclass, "
    "local `isinstance()` guards in the subclass file do NOT refute the conflict until you also verify "
    "inherited base-class and cross-step/async consumers of `self.<attr>`.\n"
    "3. When investigating full branches, repositories, or incident logs, proactively invoke "
    "`analyze_static_facts(paths=[...])` on key worker/runner/kernel/distributed files you discover.\n"
)


def build_investigation_prompt(
    base_prompt: str,
    *,
    investigation_mode: str,
    scenario: str | None = None,
    symptom: str | None = None,
    active_cross_cutting: list[str] | tuple[str, ...] = (),
    runtime_facts_block: str = "",
) -> str:
    """Compose the full investigation system prompt from converge.md plus mode directives."""
    prompt = base_prompt
    if investigation_mode == "pr_diff":
        prompt += PR_DIFF_DIRECTIVE
    if scenario:
        prompt += TARGETED_SCENARIO_DIRECTIVE
    elif investigation_mode == "broad_blind":
        prompt += BROAD_BLIND_DIRECTIVE
    prompt += STATIC_FACTS_DIRECTIVE
    if active_cross_cutting:
        prompt += CROSS_CUTTING_DIRECTIVE
    if symptom or runtime_facts_block:
        prompt += INCIDENT_ATTRIBUTION_DIRECTIVE
    if runtime_facts_block:
        prompt += runtime_facts_block
    return prompt
