"""Investigation directives and attribution policies (allowlisted for code-layer RSI self-iteration)."""

from __future__ import annotations

PR_DIFF_DIRECTIVE = (
    "\n\n## PR / Diff Stability Directive (investigation_mode=pr_diff)\n"
    "A diff comparison (PR or branch comparison) was automatically detected. Anchor your review "
    "on changed_paths using read_change together with full-file target and baseline reads:\n"
    "1. Focus deeply on the request-lifecycle phases touched or transitively impacted by the diff "
    "(callers, consumers, shared state/locks/buffers, cleanup/rollback paths). Mark clearly "
    "unaffected lifecycle phases not_applicable with a brief code-backed note rather than "
    "scanning unrelated subsystems.\n"
    "2. Compare target against baseline to attribute every issue accurately via optional "
    "attribution: 'introduced_by_pr', 'amplified_by_pr', or 'pre_existing'.\n"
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
    "5. Strict regression gate for 'amplified_by_pr' and partial-fix attribution: only attribute "
    "a fault located in untouched code as 'amplified_by_pr' (blocking) when the PR explicitly "
    "removes a safety gate that previously blocked the broken execution mode or regresses a "
    "previously working configuration. If the PR only extends a target allowlist or fixes an "
    "earlier/single stage while leaving a pre-existing downstream or sibling limitation "
    "unchanged, attribute that limitation as 'pre_existing' (non-blocking).\n"
    "6. Reachable-caller, valid-input, and same-commit co-delivery countercheck: before marking "
    "a missing input, layout, or bounds check as supported/blocking, verify that at least one "
    "real in-tree caller or valid production configuration can trigger it. Refute or downgrade "
    "if: (a) every real caller already satisfies the precondition, (b) the trigger requires "
    "invalid user input that still fails fast at startup (merely shifting error site/clarity), "
    "(c) the trigger requires physically implausible single-step scale, or (d) a compiled native "
    "operator and its direct Python wrapper are co-delivered in the same PR (do not assume "
    "stale-binary version skew for in-repo co-delivered extensions).\n"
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


def build_investigation_prompt(
    base_prompt: str,
    *,
    investigation_mode: str,
    scenario: str | None = None,
) -> str:
    """Compose the full investigation system prompt from converge.md plus mode directives."""
    prompt = base_prompt
    if investigation_mode == "pr_diff":
        prompt += PR_DIFF_DIRECTIVE
    if scenario:
        prompt += TARGETED_SCENARIO_DIRECTIVE
    elif investigation_mode == "broad_blind":
        prompt += BROAD_BLIND_DIRECTIVE
    return prompt
