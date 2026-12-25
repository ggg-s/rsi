"""Editable proposal and decision logic. Authorization is enforced separately at patch ingestion."""
from __future__ import annotations

import json
import os
from pathlib import Path

from rsi_analysis.core.convergence import _unwrap_json_envelope
from rsi_orchestrator.paths_util import PROJECT_DIR as HERE
from . import code_policy as policy, decision_prompts, framework


def _build_evolution_model(
    provider: str,
    model_name: str | None,
    *,
    reasoning_effort: str | None = None,
    default_antigravity: str | None = "gemini-4-neon-medium",
):
    """Build a unified LLM client for evolution/reflection/patch nodes with bounded timeout and reasoning_effort."""
    from rsi_analysis.cli.main import resolve_model_timeout

    call_timeout = resolve_model_timeout(None)
    eff_reasoning = reasoning_effort or os.getenv("RSI_REASONING_EFFORT") or None
    if provider == "antigravity":
        from rsi_analysis.models.antigravity_model import AntigravityModel
        return AntigravityModel(
            model_name or default_antigravity,
            timeout=call_timeout,
            reasoning_effort=eff_reasoning,
        )
    if provider == "codex":
        from rsi_analysis.models.codex_model import CodexModel
        return CodexModel(
            model_name,
            timeout=call_timeout,
            reasoning_effort=eff_reasoning,
        )
    from rsi_analysis.cli.main import ChatModel
    return ChatModel(
        os.getenv("RSI_MODEL_URL", ""),
        model_name or os.getenv("RSI_MODEL", ""),
        os.getenv("RSI_API_KEY"),
        timeout=call_timeout,
        reasoning_effort=eff_reasoning,
    )


def _build_reflection_proposer(provider: str, model_name: str | None, reasoning_effort: str | None = None):
    """Build an LLM-backed meta-learner that distills CONFIRMED bugs & REFUTED false positives into refinements."""
    model = _build_evolution_model(provider, model_name, reasoning_effort=reasoning_effort)

    def _propose(packet: dict, rejection_feedback: list[dict] | None) -> list[dict]:
        sys_prompt = (
            decision_prompts.RULES + "\n"
            "MERGE requires an existing target_id. Include verified case_ids and 1 to 5 steps per rule.\n"
            "- `method_id` MUST be one of " + json.dumps(packet["allowed_method_ids"]) + ".\n"
            "- `phases` must contain distinct entries from " + json.dumps(packet["allowed_phases"]) + ".\n"
            "- Return ONLY a raw JSON array of objects: "
            '[{"action": "ADD|MERGE|SKIP", "target_id": "optional_existing_id", "method_id": "...", "case_ids": ["..."], "refinement": '
            '{"id": "snake_case_id", "phases": [...], "when": "...", "steps": ["..."], "countercheck": "...", "example": "..."}}].'
        )
        user_payload = dict(packet)
        if rejection_feedback:
            user_payload["previous_validation_errors"] = rejection_feedback
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ])
        return _decode_evolution_json(raw, expect_list=True)

    return _propose


def _decode_evolution_json(raw: str, *, expect_list: bool = False, preferred_keys: tuple[str, ...] = ()):
    """Robustly extract a JSON list or dict from LLM responses containing <think> or surrounding prose."""
    cleaned = _unwrap_json_envelope(raw)
    decoder = json.JSONDecoder()
    if expect_list:
        try:
            direct = json.loads(cleaned)
            if isinstance(direct, list):
                return direct
            if isinstance(direct, dict):
                for wrapper_key in ("proposals", "refinements", "items", "rules"):
                    if isinstance(direct.get(wrapper_key), list):
                        return direct[wrapper_key]
        except ValueError:
            pass
        arrays: list[list] = []
        pos = 0
        while True:
            idx = cleaned.find("[", pos)
            if idx == -1:
                break
            try:
                arr, end_idx = decoder.raw_decode(cleaned, idx)
                if isinstance(arr, list):
                    arrays.append(arr)
                pos = max(idx + 1, end_idx)
            except ValueError:
                pos = idx + 1
        if arrays:
            return arrays[-1]
        raise ValueError("Meta-learner must return a JSON array of refinement proposals")

    dicts: list[dict] = []
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                dicts.append(obj)
            pos = max(idx + 1, end_idx)
        except ValueError:
            pos = idx + 1
    if preferred_keys:
        for obj in reversed(dicts):
            if any(k in obj for k in preferred_keys):
                return obj
    if dicts:
        return dicts[-1]
    raise ValueError("Expected a valid JSON object from evolution proposer")


def _build_code_patch_proposer(provider: str, model_name: str | None, reasoning_effort: str | None = None):
    """Build an LLM proposer that emits search/replace edits for selected files."""
    model = _build_evolution_model(provider, model_name, reasoning_effort=reasoning_effort)

    sys_prompt = (
        decision_prompts.CODE + "\n"
        "Edit selected files using unique verbatim targets. You can add, refactor or remove code. "
        "Keep protected definitions, evaluation, evidence, tests and release gates unchanged. "
        "In prompt files edit only string constants. Managed framework directories use pure helper "
        "functions. Ordinary modules may also be created elsewhere in the project components.\n"
        'Return JSON {"rationale":"...", "edits":[{"path":"...", "target":"...", "replacement":"..."}]}. '
        'For new files use {"path":"...", "action":"create", "content":"..."}, for removal {"path":"...", "action":"delete"}.'
    )

    def _propose(context: dict, previous_error: str | None) -> dict:
        payload = dict(context)
        if previous_error:
            payload["previous_attempt_error"] = previous_error[-2000:]
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])
        parsed = _decode_evolution_json(raw, preferred_keys=("edits",))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("edits"), list):
            raise ValueError("Code patch proposer must return a JSON object with an 'edits' list")
        return parsed

    return _propose


EVOLUTION_STRATEGIES: tuple[str, ...] = (
    "NO_OP",
    "DYNAMIC_VERIFY_FIRST",
    "RULE_EVOLVE",
    "CODE_EVOLVE",
    "FRAMEWORK_EVOLVE",
    "JOINT_EVOLVE",
)


def add_strategy_arguments(parser):
    group = parser.add_argument_group("Evolution strategy only")
    group.add_argument("--strategy-provider", choices=("antigravity", "codex", "chat"),
                       help="Decision provider (defaults to --provider)")
    group.add_argument("--strategy-model",
                       help="Decision model (inherits --model only for the same provider)")
    group.add_argument("--strategy-reasoning-effort", choices=("low", "medium", "high", "xhigh", "max", "ultra"),
                       help="Decision reasoning effort (inherits --reasoning-effort for the same provider)")


def _build_strategy_decider(provider: str, model_name: str | None, reasoning_effort: str | None = None):
    """Build an LLM meta-decision agent that inspects evidence and decides HOW RSI should self-iterate."""
    model = _build_evolution_model(provider, model_name, reasoning_effort=reasoning_effort)

    sys_prompt = (
        decision_prompts.STRATEGY + "\n"
        "Actions: NO_OP (no change), DYNAMIC_VERIFY_FIRST (defer for verification), "
        "RULE_EVOLVE (learned methods), CODE_EVOLVE (source or prompts), "
        "FRAMEWORK_EVOLVE (entry points and shared modules), JOINT_EVOLVE (methods and code). "
        "For code changes list target_files from the project components (existing or new source paths). "
        "Use focus_guidance to tell the execution model what to try and how to check it. "
        "Function changes require direct evidence of improvement at review. Evaluators, evidence "
        "validation, tests and release gates are protected. IMMEDIATE requests independent review, "
        "STAGE_CANDIDATE saves a proposal. Neither mode bypasses release requirements.\n"
        'Return JSON {"strategy":"...", "promotion_mode":"...", "rationale":"...", '
        '"target_files":[], "focus_guidance":"..."}.'
    )

    def _decide(context: dict) -> dict:
        raw = model.respond([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ])
        parsed = _decode_evolution_json(raw, preferred_keys=("strategy",))
        if not isinstance(parsed, dict) or not parsed.get("strategy"):
            raise ValueError("Strategy decider must return a JSON object containing 'strategy'")
        return parsed

    return _decide


def decide_evolution_strategy(
    *,
    scorecard: dict | None = None,
    diagnosis: dict | None = None,
    failure_cases: list[dict] | None = None,
    existing_refinements: list[dict] | None = None,
    allowlist: frozenset[str] | None = None,
    repo_root: Path = HERE.parent,
    decider=None,
    provider: str = "antigravity",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    strategy_provider: str | None = None,
    strategy_model: str | None = None,
    strategy_reasoning_effort: str | None = None,
) -> dict:
    """Ask the LLM meta-decision agent how to self-iterate, validating target paths and actions."""
    available = policy.inventory(repo_root).union(framework.modules(repo_root))
    if allowlist is not None:
        available.intersection_update(allowlist)
    context = {
        "execution_model": {"provider": provider, "model": model_name, "reasoning_effort": reasoning_effort},
        "scorecard": scorecard or {},
        "diagnosis": diagnosis or {},
        "failure_cases": failure_cases or [],
        "existing_refinements": [
            {"method_id": e.get("method_id"), "id": e.get("id"), "phases": e.get("phases"), "when": e.get("when")}
            for e in (existing_refinements or [])
        ],
        "workflow": framework.flow_context(repo_root),
        "allowed_code_files": sorted(available),
        "components": list(policy.COMPONENTS),
        "directly_tested_operations": sorted({c["operation"] for c in failure_cases or [] if c.get("operation")}),
        "protected_definitions": {f: sorted(policy.LOCKED[f]) for f in available if f in policy.LOCKED},
    }
    # A provider switch must not forward a model ID from a different backend.
    backend = strategy_provider or provider
    selected_model = strategy_model or (model_name if backend == provider else None)
    effort = strategy_reasoning_effort or (reasoning_effort if backend == provider else None)
    decide_fn = decider or _build_strategy_decider(backend, selected_model, reasoning_effort=effort)
    for _ in range(2):
        raw_decision = decide_fn(context)
        strategy = str(raw_decision.get("strategy") or "NO_OP").strip().upper()
        raw_files = raw_decision.get("target_files") or []
        if not isinstance(raw_files, list):
            raw_files = []
        sanitized_files = [
            p.strip() for p in raw_files if isinstance(p, str) and
            framework.permitted(repo_root, p.strip(), allowlist)
        ]
        if strategy not in EVOLUTION_STRATEGIES:
            error = "Unknown strategy"
        elif strategy in ("CODE_EVOLVE", "FRAMEWORK_EVOLVE", "JOINT_EVOLVE") and not sanitized_files:
            error = "Select editable target_files for code changes"
        elif strategy == "FRAMEWORK_EVOLVE" and len(sanitized_files) != len(raw_files):
            error = "Framework proposal includes protected files"
        else:
            break
        context = {**context, "previous_decision": raw_decision, "previous_attempt_error": error}
    else:
        strategy, sanitized_files = "NO_OP", []
        raw_decision = {"rationale": error}

    promotion_mode = str(raw_decision.get("promotion_mode") or "IMMEDIATE").strip().upper()
    if promotion_mode not in ("IMMEDIATE", "STAGE_CANDIDATE"):
        promotion_mode = "IMMEDIATE"

    decision = {
        "strategy": strategy,
        "promotion_mode": promotion_mode,
        "rationale": str(raw_decision.get("rationale") or "").strip(),
        "target_files": sanitized_files,
        "focus_guidance": str(raw_decision.get("focus_guidance") or "").strip(),
    }
    if decider is None and (strategy_model or strategy_provider or strategy_reasoning_effort):
        decision["strategy_config"] = {"provider": backend, "model": selected_model, "reasoning_effort": effort}
    return decision
