"""Deterministic AST-based target introspection for LLM probe synthesis.

Before asking an LLM to synthesize a verification probe, this module inspects
the target repository's source files referenced by an issue and extracts:

1. Exact importable Python module paths and exported top-level symbols
2. Exact function/method signatures around cited lines or mentioned symbols
3. Module-level constants read inside the target function (flagging constants
   bound at import time such as `X = envs.X` or `os.getenv(...)` so probes
   patch the module attribute rather than mutating `os.environ` post-import)
4. Global singleton/context helpers called inside the target function
   (e.g. `get_ep_group`, `get_ascend_config`, `get_forward_context`) paired
   with ready-to-use fixture hints from `mock_dist_fixtures`.

Zero LLM cost, engine-agnostic (vLLM, vLLM-Ascend, SGLang, SGLang-NPU).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

_UPPER_CONST_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")

_GLOBAL_HELPER_HINTS: dict[str, str] = {
    "get_ep_group": "Use `mock_dist_fixtures.patch_parallel_groups(ep_size=...)` to stub EP process group.",
    "get_dp_group": "Use `mock_dist_fixtures.patch_parallel_groups(dp_size=...)` to stub DP process group.",
    "get_tp_group": "Use `mock_dist_fixtures.patch_parallel_groups(tp_size=...)` to stub TP process group.",
    "get_pp_group": "Use `mock_dist_fixtures.patch_parallel_groups(...)` to stub PP process group.",
    "get_world_group": "Use `mock_dist_fixtures.patch_parallel_groups(...)` to stub world process group.",
    "get_tensor_model_parallel_world_size": "Use `mock_dist_fixtures.patch_parallel_groups(tp_size=...)`.",
    "get_ascend_config": "Use `mock_dist_fixtures.make_ascend_config(...)` and `patch_attrs` to stub AscendConfig.",
    "get_current_vllm_config": "Use `mock_dist_fixtures.make_vllm_config(...)` to construct a VllmConfig stub.",
    "get_vllm_config": "Use `mock_dist_fixtures.make_vllm_config(...)` to construct a VllmConfig stub.",
    "get_forward_context": "Ensure forward context is initialized or patched before invoking this symbol.",
    "is_forward_context_available": "Verify both available and unavailable forward-context states if relevant.",
}


def rel_path_to_module(rel_path: str) -> str | None:
    """Convert a repo-relative `.py` file path into an importable dotted module name."""
    norm = str(rel_path or "").strip().replace("\\", "/").lstrip("./")
    if not norm.endswith(".py"):
        return None
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    else:
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return None
    # Strip common non-package source prefixes such as `src/` or `python/`
    if parts[0] in ("src", "python") and len(parts) > 1:
        parts = parts[1:]
    if not all(p.isidentifier() for p in parts):
        return None
    return ".".join(parts)


def parse_trackable_entry(entry: str | None) -> tuple[str, str] | None:
    """Parse a dotted Python symbol `pkg.mod[.Class].func` into `(mod_hint, func_name)`.

    Returns None for non-symbol strings (file paths, empty strings, `unknown`).
    """
    raw = str(entry or "").strip()
    if not raw or raw.lower() == "unknown":
        return None
    if "/" in raw or "\\" in raw or raw.endswith(".py") or ":" in raw:
        return None
    parts = [p for p in raw.split(".") if p]
    if len(parts) < 2:
        return None
    if not all(p.isidentifier() for p in parts):
        return None
    return ".".join(parts[:-1]), parts[-1]


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _format_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args_str = _safe_unparse(fn.args)
    ret_str = f" -> {_safe_unparse(fn.returns)}" if fn.returns is not None else ""
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {fn.name}({args_str}){ret_str}"
    if len(sig) > 220:
        sig = sig[:217] + "..."
    return sig


def _is_import_time_env_binding(value_node: ast.AST) -> bool:
    """Return True if an RHS expression binds a value from envs/os.environ at module import time."""
    src = _safe_unparse(value_node)
    if any(tok in src for tok in ("envs.", "os.environ", "os.getenv", "environ.get")):
        return True
    return isinstance(value_node, ast.Call)


def _extract_module_constants(tree: ast.Module) -> dict[str, dict[str, Any]]:
    consts: dict[str, dict[str, Any]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and _UPPER_CONST_RE.match(tgt.id):
                    rhs = _safe_unparse(stmt.value)
                    consts[tgt.id] = {
                        "name": tgt.id,
                        "binding": rhs[:120],
                        "import_time_bound": _is_import_time_env_binding(stmt.value),
                    }
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if _UPPER_CONST_RE.match(stmt.target.id) and stmt.value is not None:
                rhs = _safe_unparse(stmt.value)
                consts[stmt.target.id] = {
                    "name": stmt.target.id,
                    "binding": rhs[:120],
                    "import_time_bound": _is_import_time_env_binding(stmt.value),
                }
    return consts


def _analyze_function_body(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    module_consts: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    consts_read: dict[str, dict[str, Any]] = {}
    helpers_called: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id in module_consts:
            consts_read[node.id] = module_consts[node.id]
        elif isinstance(node, ast.Call):
            callee = node.func
            name: str | None = None
            if isinstance(callee, ast.Name):
                name = callee.id
            elif isinstance(callee, ast.Attribute):
                name = callee.attr
            if name and name in _GLOBAL_HELPER_HINTS:
                helpers_called.add(name)
    return list(consts_read.values()), sorted(helpers_called)


def _collect_mentioned_identifiers(issue: dict) -> set[str]:
    blob = " ".join(
        str(issue.get(k) or "")
        for k in ("question", "observation", "decision", "resource", "configuration")
    )
    repair = issue.get("repair")
    if isinstance(repair, dict):
        blob += " " + str(repair.get("action") or "")
    return set(_IDENT_RE.findall(blob))


def _collect_candidate_files(
    issue: dict,
    snippets: list[dict] | None,
) -> dict[str, list[int]]:
    files_to_lines: dict[str, list[int]] = {}

    def _add(ref: object) -> None:
        if not isinstance(ref, dict):
            return
        p = str(ref.get("path") or "").strip().lstrip("./")
        if not p or not p.endswith(".py"):
            return
        ln = int(ref.get("start_line") or ref.get("line") or ref.get("start") or 0)
        files_to_lines.setdefault(p, [])
        if ln > 0:
            files_to_lines[p].append(ln)

    for ev in issue.get("evidence") or []:
        _add(ev)
    repair = issue.get("repair")
    if isinstance(repair, dict):
        _add(repair.get("site"))
    chain = issue.get("call_chain")
    if isinstance(chain, dict):
        for edge in (chain.get("edges") or {}).values():
            if isinstance(edge, dict):
                _add(edge.get("evidence"))
    for sn in snippets or []:
        _add(sn)
    return files_to_lines


def introspect_issue_targets(
    target_repo: Path,
    issue: dict,
    snippets: list[dict] | None = None,
    *,
    extra_roots: list[Path] | None = None,
    max_symbols: int = 8,
) -> dict[str, Any]:
    """Extract grounded module paths, exact signatures, constants, and fixture hints for an issue."""
    files_to_lines = _collect_candidate_files(issue, snippets)
    mentioned = _collect_mentioned_identifiers(issue)
    roots = [target_repo.resolve()]
    for r in extra_roots or []:
        try:
            rr = r.resolve()
            if rr.is_dir() and rr not in roots:
                roots.append(rr)
        except OSError:
            continue

    symbols: list[dict[str, Any]] = []
    modules: list[dict[str, Any]] = []
    hints: list[str] = []
    seen_entries: set[str] = set()

    for rel_path, cited_lines in list(files_to_lines.items())[:6]:
        resolved_file: Path | None = None
        for root in roots:
            cand = (root / rel_path).resolve()
            try:
                cand.relative_to(root)
            except ValueError:
                continue
            if cand.is_file():
                resolved_file = cand
                break
        if resolved_file is None:
            continue

        try:
            source = resolved_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=rel_path)
        except (OSError, SyntaxError):
            continue

        mod_name = rel_path_to_module(rel_path) or rel_path
        module_consts = _extract_module_constants(tree)
        exports: list[str] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not stmt.name.startswith("__"):
                    exports.append(stmt.name)

        import_time_consts = [c for c in module_consts.values() if c.get("import_time_bound")]
        modules.append({
            "path": rel_path,
            "module": mod_name,
            "exports": exports[:20],
            "import_time_constants": import_time_consts[:10],
        })

        # Walk top-level functions and class methods to find those covering cited lines or mentioned by name
        def _consider_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, class_name: str | None) -> None:
            if len(symbols) >= max_symbols:
                return
            start_ln = getattr(fn, "lineno", 0)
            end_ln = getattr(fn, "end_lineno", start_ln) or start_ln
            line_hit = any(start_ln <= ln <= end_ln for ln in cited_lines)
            name_hit = fn.name in mentioned or (class_name is not None and class_name in mentioned and not fn.name.startswith("_"))
            if not (line_hit or name_hit):
                return
            qual = f"{class_name}.{fn.name}" if class_name else fn.name
            entry = f"{mod_name}.{qual}"
            if entry in seen_entries:
                return
            seen_entries.add(entry)
            consts_read, helpers_called = _analyze_function_body(fn, module_consts)
            for h in helpers_called:
                hint_txt = _GLOBAL_HELPER_HINTS.get(h)
                if hint_txt and hint_txt not in hints:
                    hints.append(hint_txt)
            for c in consts_read:
                if c.get("import_time_bound"):
                    c_hint = (
                        f"`{mod_name}.{c['name']}` is bound at import time (`{c['binding']}`); "
                        "patch the module attribute directly rather than setting os.environ after import."
                    )
                    if c_hint not in hints:
                        hints.append(c_hint)
            symbols.append({
                "entry": entry,
                "module": mod_name,
                "symbol": qual,
                "path": rel_path,
                "line": start_ln,
                "end_line": end_ln,
                "signature": _format_signature(fn),
                "matched_by": "cited_line" if line_hit else "mentioned_name",
                "module_constants_read": consts_read,
                "global_helpers_called": helpers_called,
            })

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _consider_fn(stmt, None)
            elif isinstance(stmt, ast.ClassDef):
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _consider_fn(item, stmt.name)

    # Prefer symbols matched by exact cited line over pure name matches
    symbols.sort(key=lambda s: (0 if s.get("matched_by") == "cited_line" else 1, s.get("line", 0)))
    primary_entry = symbols[0]["entry"] if symbols else None

    return {
        "primary_entry": primary_entry,
        "symbols": symbols[:max_symbols],
        "modules": modules[:6],
        "fixture_hints": hints[:8],
    }
