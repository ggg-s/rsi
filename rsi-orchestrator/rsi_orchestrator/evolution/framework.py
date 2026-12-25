"""Declarative, content-bound framework changes. Never import proposed modules here."""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import re
from pathlib import Path

from . import code_policy as policy

SCHEMA = "rsi.framework/v1"
PACKAGES = {"rsi-analysis": "rsi_analysis", "rsi-mock": "rsi_mock", "rsi-orchestrator": "rsi_orchestrator"}
PREFIXES = {k: f"{k}/{v}/framework/" for k, v in PACKAGES.items()}


def module_path(name):
    if not isinstance(name, str):
        return False
    prefix = PREFIXES.get(name.split("/")[0])
    return bool(prefix and name.startswith(prefix) and
                re.fullmatch(r"[a-z][a-z0-9_]*\.py", name[len(prefix):]) and
                not keyword.iskeyword(Path(name).stem))


def checked_path(root, name):
    if not policy.editable(name) and not module_path(name):
        raise ValueError(f"Protected framework target: {name}")
    path = root / name
    parent = root
    for part in Path(name).parts:
        if parent.is_symlink():
            raise ValueError("Linked source directory")
        if parent.is_dir() and any(p.name.casefold() == part.casefold() and p.name != part
                                   for p in parent.iterdir()):
            raise ValueError("Ambiguous source path")
        parent = parent / part
    if path.resolve() != root.resolve() / name or path.is_symlink():
        raise ValueError("Linked framework path")
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Expected an ordinary unlinked source file")
    return path


def permitted(root, name, allowlist=None):
    if not isinstance(name, str) or (allowlist is not None and name not in allowlist):
        return False
    try:
        checked_path(root, name)
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def modules(root):
    return sorted(rel for prefix in PREFIXES.values() for p in (root / prefix).glob("*.py")
                  if module_path(rel := p.relative_to(root).as_posix()))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def flow_context(root):
    """Read the public interfaces and local call graph, never the sealed suite."""
    phases = [
        ("ingress", "rsi-analysis/rsi_analysis/cli/main.py", "request -> snapshot, scope and budget"),
        ("static_analysis", policy.STATIC, "sources and diffs -> static facts"),
        ("runtime_analysis", policy.RUNTIME, "logs -> runtime facts"),
        ("search", policy.PATHS, "scenario and repository -> investigation leads"),
        ("context", policy.CONTEXT, "investigation history -> model context"),
        ("guidance", policy.LIFECYCLE, "phase -> investigation guidance"),
        ("probes", policy.PROBES, "changed paths and diff -> ranked probe targets"),
        ("dispatch", policy.SWARM, "snapshot -> task owners, handoffs, Critic recommendations"),
        ("investigation", policy.ROTATION, "work items -> evidence-backed findings"),
        ("pr_shards", policy.SHARDING, "changed paths -> review shards"),
        ("planning", "rsi-orchestrator/rsi_orchestrator/verification/planner.py", "findings -> verification plan"),
        ("simulation", policy.DISTRIBUTED, "configuration -> runtime fixtures"),
        ("execution", "rsi-mock/rsi_mock/pr_mock_e2e.py", "plan -> execution evidence"),
        ("adjudication", "rsi-orchestrator/rsi_orchestrator/verification/auto_repro.py", "evidence -> verdicts"),
        ("strategy", policy.EVOLUTION + "proposals.py", "evidence -> decisions and proposals"),
        ("instructions", policy.DECISION_PROMPTS, "decision and proposal guidance"),
        ("feedback", "rsi-orchestrator/rsi_orchestrator/evolution/outer_loop.py", "development failures -> proposal"),
        ("benchmark", "rsi-orchestrator/rsi_orchestrator/evolution/benchmark_suite.py", "observations -> per-case scores"),
        ("review", "rsi-orchestrator/rsi_orchestrator/evolution/safeguards.py", "independent regression and holdout review"),
        ("release", "rsi-orchestrator/rsi_orchestrator/evolution/release.py", "approved bytes -> publish or roll back"),
    ]
    stages = []
    for stage, name, contract in phases:
        path = root / name
        row = {"stage": stage, "path": name, "contract": contract,
               "editable": policy.editable(name), "protected_definitions": sorted(policy.LOCKED.get(name, ()))}
        if path.is_file() and path.resolve() == root.resolve() / name:
            tree = ast.parse(path.read_bytes())
            row["interfaces"] = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
            row["signatures"] = {n.name: ast.unparse(n.args) for n in tree.body
                                 if isinstance(n, ast.FunctionDef) and row["editable"] and n.name not in row["protected_definitions"]}
            row["callers"] = {
                n.name: sorted({child.func.id for child in ast.walk(n) if isinstance(child, ast.Call)
                                and isinstance(child.func, ast.Name) and child.func.id in policy.DIRECT})
                for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in (
                    "run_full_repo_blind_audit", "run_critic_pass", "scout_repo_subsystems", "investigate")}
        stages.append(row)
    dependencies = {}
    for name in [*policy.BODIES, *modules(root)]:
        path = checked_path(root, name)
        if path.is_file():
            tree = ast.parse(path.read_bytes())
            dependencies[name] = sorted({n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                                         and n.module and ".framework." in n.module})
    return {"stages": stages, "module_directories": PREFIXES, "existing_modules": modules(root),
            "framework_imports": dependencies,
            "contracts": ["rsi.analysis/v1", "rsi.verification-plan/v1", "rsi.execution/v1", "rsi.verdicts/v1"]}


def encode(root, sources):
    entries = []
    for name, source in sorted(sources.items()):
        path = checked_path(root, name)
        entries.append({"path": name, "base": sha(path.read_bytes()) if path.exists() else None, "source": source})
    data = json.dumps({"schema": SCHEMA, "files": entries}, ensure_ascii=False, indent=2) + "\n"
    validate(root, data)
    return data


def _imports(name, tree):
    """Only explicit local imports of peer helper functions, within the same package."""
    component = name.split("/")[0]
    prefix = PACKAGES[component] + ".framework."
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if not module_path(name) and ".framework." not in (node.module or ""):
            continue
        if node.level or not (node.module or "").startswith(prefix):
            raise ValueError("Only same-component framework imports allowed")
        dep = PREFIXES[component] + node.module[len(prefix):] + ".py"
        if not module_path(dep):
            raise ValueError("Invalid framework import")
        for alias in node.names:
            if alias.asname or alias.name.startswith("_") or alias.name == "*":
                raise ValueError("Use explicit, unaliased public helper names")
            yield dep, alias.name


def _function(name, node):
    if (not isinstance(node, ast.FunctionDef) or node.name.startswith("_") or node.decorator_list or
            node.returns or any(a.annotation for a in ast.walk(node.args) if isinstance(a, ast.arg))):
        raise ValueError("Framework helpers must be simple public function definitions")
    for default in node.args.defaults + node.args.kw_defaults:
        if default is not None and not isinstance(default, ast.Constant):
            raise ValueError("Executable or mutable helper default")
    return node.name


def validate(root, data):
    """Check source changes and managed helper imports before writing any file."""
    doc = json.loads(data)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("files"), list):
        raise ValueError("Malformed framework proposal")
    sources, operations = {}, set()
    for entry in doc["files"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "source", "base"}:
            raise ValueError("Malformed framework entry")
        name, source = entry["path"], entry["source"]
        path = checked_path(root, name)
        if name.casefold() in {s.casefold() for s in sources} or (source is not None and not isinstance(source, str)):
            raise ValueError("Duplicate or malformed framework file")
        before = path.read_bytes() if path.is_file() else None
        if entry["base"] != (sha(before) if before is not None else None):
            raise ValueError("Framework source changed since proposal")
        if source is not None and (not source.strip() or before == source.encode()):
            raise ValueError("Missing source or empty change")
        if module_path(name):
            if source is not None:
                compile(source.encode(), name, "exec", dont_inherit=True)
                if ast.dump(ast.parse(source)) != ast.dump(ast.parse(source.encode())):
                    raise ValueError("Source encoding changed")
            elif before is None:
                raise ValueError("Missing helper")
        else:
            operations.update(policy.validate_source(name, before.decode() if before is not None else None, source))
        sources[name] = source
    if not sources:
        raise ValueError("Empty proposal")

    # Rebuild dependencies from the complete checkout. Updating a helper in a later
    # generation must re-test every existing caller, not just the originally changed one.
    helpers, edges = {}, {}
    for name in set(modules(root)) | {s for s in sources if module_path(s)}:
        source = sources.get(name)
        if name in sources and source is None:
            continue
        tree = ast.parse(source if source is not None else checked_path(root, name).read_bytes())
        definitions = {}
        for fn in tree.body:
            key = _function(name, fn)
            if key in definitions:
                raise ValueError("Duplicate helper")
            definitions[key] = ast.Module(body=fn.body, type_ignores=[])
        if not definitions:
            raise ValueError("Missing framework definitions")
        helpers[name] = definitions
        for key, body in definitions.items():
            edges[(name, key)] = body
    for name, names in policy.BODIES.items():
        path = checked_path(root, name)
        if name in sources or path.is_file():
            content = sources[name] if name in sources else path.read_text(encoding="utf-8")
            _, entries = policy._extract(content or "", names)
            for op, body in entries.items():
                edges[(name, op)] = body
    graph = {}
    for key, body in edges.items():
        name, op = key
        imports = set(_imports(name, body))
        calls = {n.func.id for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        targets = imports | {(name, f) for f in calls if f in helpers.get(name, {})}
        for dep, fn in targets:
            if fn not in helpers.get(dep, {}) or fn not in calls:
                raise ValueError("Missing or unused framework import")
        graph[key] = targets
        if module_path(name):
            policy.check_helper(body, {f for _, f in targets})
    reached, memo = set(), {}
    def visit(key, chain):
        if key in chain:
            raise ValueError("Circular helper dependency")
        if key in memo:
            return memo[key]
        reached.add(key)
        hits = [visit(dep, chain | {key}) for dep in graph[key]]
        memo[key] = (key[0] in sources and module_path(key[0])) or any(hits)
        return memo[key]
    for key in graph:
        if key[0] in policy.BODIES and visit(key, set()):
            operations.add(key[1])
    if any(key not in reached for key in edges if key[0] in sources and module_path(key[0])):
        raise ValueError("Every new function must be reachable from a tested entry point")
    return sources, sorted(operations)

def require_execution(sources, score):
    required = {path + ":" + node.name for path, source in sources.items() if module_path(path) and source is not None
                for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    exercised = {name for row in score["cases"] for name in row.get("executed_helpers", ())}
    if not required <= exercised:
        raise ValueError("Unexercised framework helpers: " + ", ".join(sorted(required - exercised)))
