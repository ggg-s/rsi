"""Editable strategy bodies. Test, evidence and verdict code stays outside this policy."""
from __future__ import annotations

import ast
import difflib
import re

PROMPTS = "rsi-analysis/rsi_analysis/core/prompts.py"
SWARM = "rsi-analysis/rsi_analysis/core/repo_swarm.py"
ROTATION = "rsi-analysis/rsi_analysis/core/convergence.py"
SHARDING = "rsi-analysis/rsi_analysis/inputs/pr_sharding.py"
DISTRIBUTED = "rsi-mock/rsi_mock/mock_dist_fixtures.py"
NPU = "rsi-mock/mock-runtime/mock_packages/mock_torch_npu/"
SHAPES = NPU + "weight_shapes.py"
STREAM = NPU + "npu_runtime.py"

BODIES = {
    SWARM: ("_select_perspective", "_path_risk_score", "_subsystem_risk_profile", "_affinity",
            "plan_swarm_dispatch", "scout_repo_subsystems", "_handoff_cards", "_critic_context", "_critic_recommendation"),
    SHARDING: ("_subsystem_key", "cluster_pr_paths"),
    ROTATION: ("WorkRotation.choose",),
    DISTRIBUTED: ("FakeProcessGroup.all_reduce", "FakeProcessGroup.all_gather",
                  "make_vllm_config", "make_ascend_config"),
    SHAPES: ("_stem_shape",),
    STREAM: ("FakeStream.query", "FakeStream.record_event", "FakeEvent.elapsed_time"),
}
ALLOWED = frozenset({PROMPTS, *BODIES})
DIRECT = {name: path for path, names in BODIES.items() for name in names}


def _extract(source, names):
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
                bodies[key] = ast.Module(body=node.body, type_ignores=[])
                node.body = []
    return ast.dump(tree), bodies


# Restrict proposals to computation on inputs and existing strategy helpers.
_BUILTINS = set("abs all any bool dict enumerate float int isinstance len list max min range reversed "
                "round next set sorted str sum tuple zip ValueError TypeError KeyError".split())
_METHODS = set("append add copy fromkeys count endswith extend get index items join keys lower pop popleft "
               "replace reverse rotate setdefault sort split startswith strip update upper values "
               "record query clone reshape repeat view".split())
_HELPERS = {
    SWARM: {"_PERSPECTIVES", "_HIGH_RISK_SUBSYSTEM_KEYWORDS", "_ENTRY_STEMS", "_PHASE_HINTS",
            "_path_risk_score", "site_score", "_subsystem_risk_profile", "_affinity",
            "_select_perspective", "active_cross_cutting_phases", "phase_guide", "defaultdict",
            "extract_pr_static_facts", "PurePosixPath", "_subsystem_key", "is_production_path"},
    SHARDING: {"_WRAPPER_DIR_NAMES", "PurePosixPath", "defaultdict", "_subsystem_key"},
    DISTRIBUTED: {"SimpleNamespace"},
    STREAM: {"FakeEvent"},
}


def _check_body(path, tree, *, framework_calls=None):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and framework_calls is not None:
            # The framework validator resolves these imports against the complete candidate graph.
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                             ast.FunctionDef, ast.AsyncFunctionDef, ast.Delete, ast.With)):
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
            if isinstance(fn, ast.Name):
                if fn.id in _BUILTINS or fn.id in _HELPERS.get(path, ()) or fn.id in (framework_calls or ()):
                    continue
                if fn.id == "getattr" and path == SWARM and len(node.args) == 3 and ast.unparse(node.args[1]) == "'files'":
                    continue
                if fn.id == "setattr" and path == DISTRIBUTED and ast.unparse(node) == "setattr(cfg, k, v)":
                    continue
            if isinstance(fn, ast.Attribute) and fn.attr in _METHODS:
                continue
            raise ValueError(f"Unsupported strategy call: {ast.unparse(fn)}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"(?i)(?:https?://|\bpr[- #]*\d{2,}|\b[a-f0-9]{40}\b)", node.value):
                raise ValueError("Case-specific strategy literal")


def changed_body(path, old, new):
    if path not in BODIES:
        raise ValueError("Protected source")
    compile(new, path, "exec", dont_inherit=True)
    before, original = _extract(old, BODIES[path])
    after, candidate = _extract(new, BODIES[path])
    if before != after or original.keys() != candidate.keys():
        raise ValueError("Protected logic or function signature changed")
    changed = [k for k in original if ast.dump(original[k]) != ast.dump(candidate[k])]
    if len(changed) != 1:
        raise ValueError("Change one strategy function per candidate")
    _check_body(path, candidate[changed[0]])
    return changed[0]


def strategy_diff(path, old, new):
    changed_body(path, old, new)
    lines = difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                 fromfile="a/" + path, tofile="b/" + path)
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)
