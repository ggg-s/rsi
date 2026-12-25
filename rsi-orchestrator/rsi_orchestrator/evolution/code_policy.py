"""Protected evaluator boundaries and separately indexed direct-test fixtures."""
from __future__ import annotations

import ast
from collections import Counter
import json
import os
from pathlib import Path
import difflib
import re
import sys

PROMPTS = "rsi-analysis/rsi_analysis/core/prompts.py"
DECISION_PROMPTS = "rsi-orchestrator/rsi_orchestrator/evolution/decision_prompts.py"
PROMPT_FILES = frozenset({PROMPTS, DECISION_PROMPTS})
STATIC = "rsi-analysis/rsi_analysis/core/static_facts.py"
RUNTIME = "rsi-analysis/rsi_analysis/core/runtime_facts.py"
PATHS = "rsi-analysis/rsi_analysis/inputs/paths.py"
CONTEXT = "rsi-analysis/rsi_analysis/core/model_context.py"
LIFECYCLE = "rsi-analysis/rsi_analysis/core/lifecycle.py"
PROBES = "rsi-orchestrator/rsi_orchestrator/verification/probe_policy.py"
SWARM = "rsi-analysis/rsi_analysis/core/repo_swarm.py"
ROTATION = "rsi-analysis/rsi_analysis/core/convergence.py"
SHARDING = "rsi-analysis/rsi_analysis/inputs/pr_sharding.py"
DISTRIBUTED = "rsi-mock/rsi_mock/mock_dist_fixtures.py"
NPU = "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/"
SHAPES = NPU + "weight_shapes.py"
STREAM = NPU + "npu_runtime.py"

# Operation names are stable keys in existing direct-test suites.
BODIES = {
    STATIC: ("_path_to_module", "_module_to_candidates", "_extract_top_level_imports",
             "_detect_import_cycles", "_extract_changed_line_numbers", "_detect_attribute_type_splits",
             "_detect_triton_kernel_hazards", "_detect_context_guard_hazards",
             "_detect_collective_asymmetry_hazards", "_detect_changed_attribute_consumers",
             "_index_repo_modules", "_detect_thread_lock_asymmetry", "_detect_teardown_pairing_asymmetry",
             "_detect_exception_resource_leaks", "_detect_swallowed_error_on_bool_restore",
             "_detect_asymmetric_inflight_drain", "extract_pr_static_facts"),
    RUNTIME: ("_parse_ts_seconds", "_fmt_hms", "_normalize_warning_sig", "_extract_warning_bursts",
              "_extract_stall_origins", "_extract_rank_path_divergence", "_extract_timeout_alignments",
              "_sanitize_py_literal", "_coerce_scalar", "_flatten_config", "_parse_log_config_blob",
              "_extract_deployment_config", "extract_runtime_facts", "format_runtime_facts_block"),
    PATHS: ("extract_disabled_scenario_envs", "extract_enabled_scenario_envs", "extract_scenario_tokens",
            "topology_leads", "symptom_leads", "contract_leads", "site_score", "pair_score",
            "lifecycle_hints", "plan_paths", "initial_reads"),
    CONTEXT: ("compact_json", "compact_messages", "adapt_prompt_for_native_tools"),
    LIFECYCLE: ("phase_guide",),
    PROBES: ("rank_probe_targets",),
    SWARM: ("assign_pr_phases", "_select_perspective", "_path_risk_score", "_subsystem_risk_profile", "_affinity",
            "plan_swarm_dispatch", "scout_repo_subsystems", "_handoff_cards", "_critic_context", "_critic_recommendation"),
    SHARDING: ("_subsystem_key", "cluster_pr_paths", "extract_changed_symbols", "find_untouched_consumers"),
    ROTATION: ("WorkRotation.choose",),
    DISTRIBUTED: ("FakeProcessGroup.all_reduce", "FakeProcessGroup.all_gather",
                  "make_vllm_config", "make_ascend_config"),
    SHAPES: ("_stem_shape",),
    STREAM: ("FakeStream.query", "FakeStream.record_event", "FakeEvent.elapsed_time"),
}
# These are evaluation fixtures, not permissions. Unlisted code uses the end-to-end suite.
DIRECT = {name: path for path, names in BODIES.items() for name in names}

COMPONENTS = ("rsi-analysis", "rsi-mock", "rsi-orchestrator")
ANALYSIS = "rsi-analysis/rsi_analysis/"
ORCHESTRATOR = "rsi-orchestrator/rsi_orchestrator/"
EVOLUTION = ORCHESTRATOR + "evolution/"
VERIFICATION = ORCHESTRATOR + "verification/"
PROTECTED = {
    *(EVOLUTION + name + ".py" for name in (
        "benchmark_suite", "pr_diff_eval", "self_iterate", "safeguards", "code_policy",
        "framework", "release", "strategy_cases", "strategy_worker")),
    ORCHESTRATOR + "adjudication.py", ORCHESTRATOR + "knowledge/method_library.py",
    ORCHESTRATOR + "resources/learned_methods.json", ANALYSIS + "resources/learned_methods.json",
    ANALYSIS + "core/assessment.py", ANALYSIS + "core/evidence_protocol.py", ANALYSIS + "core/method_library.py",
    VERIFICATION + "active_mock_probe.py", VERIFICATION + "mock_bridge.py",
    VERIFICATION + "offline_review.py", "rsi-mock/rsi_mock/pr_mock_e2e.py",
    "rsi-mock/pr_mock_e2e.py", "rsi-mock/mock-runtime/mock_packages/mock_hooks.py",
    *(NPU + name + ".py" for name in (
        "_hostcheck_ops", "guard_dedup_probe", "kernel_hostcheck_contracts",
        "std_op_npu_guard", "triton_contract_guard")),
}

# Some source modules also define predicates consumed by the evaluator.
LOCKED = {
    LIFECYCLE: {"ALL_PHASES", "LIFECYCLE_PHASES", "text_field", "items", "stage_coverage", "call_chain"},
    ROTATION: {"complete", "check_countercheck", "checked_record", "require_original_scope",
               "_validate_swarm_update", "citations", "observed_reads"},
    SWARM: {"_validate_critic_batch_reviews", "_salvage_partial_critic_reviews", "_normalize_critic_read"},
    STREAM: {"register_runtime_hook", "_hook_call", "wait_event", "wait"},
    VERIFICATION + "planner.py": {"verification_issues", "select_verification_level", "manifest_entry"},
    VERIFICATION + "auto_repro.py": {"verify_report", "_verification_snapshot", "_execute_remote_rsimock"},
}

_PROTECTED_PATHS = {p.casefold() for p in PROTECTED}
_RESERVED = {"test", "tests", "testing", "fixtures", "mock-hardening", "bench", "benchmarks",
             "holdout", "reports", "runs", "build", "dist", "fake_weights", "__pycache__", "venv"}
_BOOTSTRAP = {"__init__.py", "sitecustomize.py", "usercustomize.py", "conftest.py", "setup.py",
              "paths_util.py", "pyproject.toml", "pytest.ini", "tox.ini"}


def editable(path):
    """Default-open project source policy. Never interpret user data or run state as source."""
    if not isinstance(path, str) or not re.fullmatch(r"[\w./-]+", path):
        return False
    parts = path.split("/")
    if len(parts) < 2 or parts[0] not in COMPONENTS or any(not p or p.startswith(".") for p in parts):
        return False
    key = path.casefold()
    name = parts[-1].casefold()
    if (_RESERVED.intersection(key.split("/")) or key in _PROTECTED_PATHS or name in _BOOTSTRAP
            or name.startswith("test_") or name.endswith("_test.py")
            or name.startswith(("learned_methods.", "working_methods."))):
        return False
    if len(parts) == 2 and name.removesuffix(".py") in getattr(sys, "stdlib_module_names", sys.builtin_module_names):
        return False
    if name.endswith((".retention.json", ".lock.json")) or name in {"credentials.json", "secrets.json"}:
        return False
    if name.endswith(".py") and ("/framework/" in key or key.endswith("/framework.py")):
        # The framework validator owns its managed helper directories.
        return False
    return parts[-1].endswith((".py", ".json", ".toml", ".yaml", ".yml", ".md", ".txt", ".rst", ".jinja", ".j2"))


def inventory(root):
    """Re-scan on every generation, including newly published modules."""
    files = set()
    for package in COMPONENTS:
        if (root / package).is_symlink():
            continue
        for directory, dirs, names in os.walk(root / package):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d.casefold() not in _RESERVED
                       and not (Path(directory) / d).is_symlink()]
            for name in names:
                file = Path(directory) / name
                rel = file.relative_to(root).as_posix()
                if editable(rel) and not file.is_symlink() and file.is_file() and file.stat().st_nlink == 1:
                    files.add(rel)
    return files


def _locked(tree, names):
    result = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in names:
            result.append(ast.dump(node))
        elif isinstance(node, ast.alias) and (node.asname or node.name) in names:
            result.append(ast.dump(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete, ast.NamedExpr)):
            if any(isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load) and n.id in names
                   for n in ast.walk(node)):
                result.append(ast.dump(node))
    return sorted(result)


def validate_source(path, old, new):
    """Validate a complete file before copying it. Return impacted direct-test identities."""
    if not editable(path):
        raise ValueError(f"Protected target: {path}")
    if new is None:
        if old is None or path in LOCKED or path in PROMPT_FILES:
            raise ValueError("Cannot delete missing source or protected definitions")
        return list(BODIES.get(path, ()))
    if not path.endswith(".py"):
        if path.endswith(".json"):
            json.loads(new)
        return []
    compile(new.encode(), path, "exec", dont_inherit=True)
    before, after = ast.parse(old or ""), ast.parse(new)
    if ast.dump(after) != ast.dump(ast.parse(new.encode())):
        raise ValueError("Source encoding changed")
    if path in LOCKED and _locked(before, LOCKED[path]) != _locked(after, LOCKED[path]):
        raise ValueError("Protected evaluation or evidence logic changed")
    if path in PROMPT_FILES:
        if old is None:
            raise ValueError("Protected prompt file missing")
        from .safeguards import prompt_diff
        prompt_diff(old, new, path)
        return []
    _check_runtime(before, after)
    names = BODIES.get(path, ())
    if not names:
        return []
    _, previous = _extract(old or "", names, full=True)
    _, candidate = _extract(new, names, full=True)
    return [name for name in previous.keys() | candidate.keys()
            if name not in previous or name not in candidate
            or ast.dump(previous[name]) != ast.dump(candidate[name])]


def _check_runtime(before, after):
    """Reject new direct access to the grader, interpreter state or host-side execution."""
    def restricted(tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (
                    node.value.id in {"guard", "policy", "framework", "strategy_cases", "release"}
                    or node.attr in {"evaluate_gate", "validate_source", "validate_rules", "check_retention",
                                     "require_gain", "validate_worktree_patch", "IndependentReview"}):
                yield ast.dump(node)
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in {
                    "guard", "policy", "framework", "strategy_cases", "release", "evaluate_gate"}:
                yield ast.dump(node)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(
                    r"(?i)(?:\bpr(?:diff)?[- #]*\d{2,}\b|\b[a-f0-9]{40}\b)", node.value):
                yield ast.dump(node)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                modules.extend(alias.name for alias in node.names)
                if any(set(m.split(".")) & {"os", "sys", "subprocess", "builtins", "shutil", "ctypes",
                       "importlib", "inspect", "safeguards", "release", "strategy_worker", "code_policy",
                       "benchmark_suite", "self_iterate", "strategy_cases", "pr_diff_eval"} for m in modules):
                    yield ast.dump(node)
            if isinstance(node, ast.Call):
                fn = node.func
                if ((isinstance(fn, ast.Name) and fn.id in {"open", "exec", "eval", "compile", "__import__",
                        "globals", "locals", "setattr", "delattr", "breakpoint"})
                        or (isinstance(fn, ast.Attribute) and fn.attr in {"open", "read_text", "read_bytes",
                        "write_text", "write_bytes", "unlink", "rmdir", "rename", "system", "popen",
                        "Popen", "exec_module", "publish", "take_approval"})):
                    yield ast.dump(node)
            if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in {"_approval", "_pins"}):
                yield ast.dump(node)
    if Counter(restricted(after)) - Counter(restricted(before)):
        raise ValueError("Protected runtime or evaluator access")


def _extract(source, names, *, full=False):
    tree = ast.parse(source)
    if ast.dump(ast.parse(source.encode("utf-8"))) != ast.dump(tree):
        raise ValueError("Source encoding changed")
    bodies = {}
    for item in tree.body:
        is_class = isinstance(item, ast.ClassDef)
        for node in item.body if is_class else [item]:
            if not isinstance(node, ast.FunctionDef):
                continue
            key = item.name + "." + node.name if is_class else node.name
            if key in names:
                if key in bodies:
                    raise ValueError("Duplicate function")
                if full:
                    bodies[key] = node
                else:
                    bodies[key] = ast.Module(body=node.body, type_ignores=[])
                    node.body = []
    return ast.dump(tree), bodies


# Only the optional, instrumented framework helpers use this restricted computation API.
_BUILTINS = set("abs all any bool dict enumerate float int isinstance len list max min range reversed "
                "round next repr iter frozenset set sorted str sum tuple zip ValueError TypeError KeyError".split())
_METHODS = set("append add copy fromkeys count endswith extend get index items join keys lower pop popleft "
               "replace reverse rotate setdefault sort split startswith strip update upper values "
               "record query clone reshape repeat view insert partition with_suffix removeprefix removesuffix "
               "rsplit splitlines lstrip rstrip "
               "capitalize casefold isdigit isupper intersection issubset group match findall finditer search fullmatch".split())


def check_helper(tree, framework_calls):
    local = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("__")):
            raise ValueError("Unsupported local function")
        if isinstance(node, ast.ImportFrom):
            # The framework validator resolves these imports against the complete candidate graph.
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                             ast.AsyncFunctionDef, ast.Delete, ast.With)):
            raise ValueError("Unsupported strategy statement")
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in {
                "os", "sys", "subprocess", "open", "exec", "eval", "compile", "globals", "locals",
                "vars", "breakpoint", "input", "builtins", "inspect", "tempfile", "shutil", "Path",
            }:
                raise ValueError("Protected runtime access")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or (isinstance(node.ctx, ast.Store) and node.attr != "last_kind"):
                raise ValueError("Protected object access")
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _BUILTINS | local | framework_calls:
                continue
            if isinstance(fn, ast.Attribute) and fn.attr in _METHODS:
                continue
            raise ValueError(f"Unsupported strategy call: {ast.unparse(fn)}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"(?i)(?:https?://|\bpr[- #]*\d{2,}|\b[a-f0-9]{40}\b)", node.value):
                raise ValueError("Case-specific strategy literal")


def strategy_diff(path, old, new):
    """The legacy diff format describes one direct operation. Other edits use a manifest."""
    operations = validate_source(path, old, new)
    if path in BODIES:
        before, original = _extract(old, BODIES[path])
        after, candidate = _extract(new, BODIES[path])
        if before != after or original.keys() != candidate.keys() or len(operations) != 1:
            raise ValueError("Use a manifest for structural changes")
        if any(isinstance(n, ast.ImportFrom) and ".framework." in (n.module or "")
               for n in ast.walk(candidate[operations[0]])):
            raise ValueError("Use a manifest for framework dependencies")
    lines = difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                 fromfile="a/" + path, tofile="b/" + path)
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)
