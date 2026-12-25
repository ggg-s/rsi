"""Deterministic AST-based static program-analysis fact extractor for PR diffs.

Extracts general, domain-agnostic, high-signal facts (zero LLM calls):
1. `import_cycles`: Top-level circular import cycles involving changed Python modules.
2. `attribute_type_splits`: Incompatible type/container assignments (e.g. tensor vs list/dict)
   on the same `self.<attr>` across methods of a modified class.
3. `triton_kernel_hazards`: Unclamped loaded index/slot variables used in pointer arithmetic
   inside `@triton.jit` kernels, and `tl.constexpr` / arity mismatches at launch sites.
4. `context_guard_hazards`: Unchecked `get_*_context()` calls in modified code when sibling
   code in the same file guards context availability.
"""

from __future__ import annotations

import ast
import re
from collections import deque
from typing import Any


def _path_to_module(path: str) -> str | None:
    if not path.endswith(".py"):
        return None
    norm = path.replace("\\", "/")
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    else:
        norm = norm[:-3]
    return norm.replace("/", ".")


def _module_to_candidates(mod: str) -> list[str]:
    base = mod.replace(".", "/")
    return [f"{base}.py", f"{base}/__init__.py"]


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _extract_top_level_imports(source: str, current_module: str | None) -> list[tuple[str, int]]:
    """Return list of (imported_module_name, lineno) for module-level eager imports."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    imports: list[tuple[str, int]] = []

    def _walk_body(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                if _is_type_checking_guard(stmt):
                    continue
                _walk_body(stmt.body)
                _walk_body(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _walk_body(stmt.body)
                for h in stmt.handlers:
                    _walk_body(h.body)
                _walk_body(stmt.orelse)
                _walk_body(stmt.finalbody)
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    imports.append((alias.name, stmt.lineno))
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level and current_module:
                    parts = current_module.split(".")
                    prefix = parts[: max(0, len(parts) - stmt.level)]
                    base = ".".join(prefix + ([stmt.module] if stmt.module else []))
                else:
                    base = stmt.module or ""
                if base:
                    imports.append((base, stmt.lineno))
                    for alias in stmt.names:
                        if alias.name != "*":
                            imports.append((f"{base}.{alias.name}", stmt.lineno))

    _walk_body(tree.body)
    return imports


def _detect_import_cycles(
    read_text,
    tracked_files: set[str],
    changed_py: list[str],
    *,
    max_depth: int = 6,
    max_cycles: int = 6,
) -> list[dict[str, Any]]:
    """Detect top-level import cycles touching any changed Python file.

    Follows Python's real import semantics: importing ``a.b.c`` from a module
    outside ``a.b`` eagerly executes ``a/__init__.py`` and ``a/b/__init__.py``
    before ``a/b/c.py``.
    """
    mod_to_path: dict[str, str] = {}
    init_mod_to_path: dict[str, str] = {}
    for p in tracked_files:
        m = _path_to_module(p)
        if m:
            mod_to_path[m] = p
            if p.endswith("/__init__.py"):
                init_mod_to_path[m] = p

    def _resolve_in_repo(mod_name: str) -> str | None:
        if mod_name in mod_to_path:
            return mod_to_path[mod_name]
        # Strip trailing symbol name (e.g. `from a.b import MyClass` -> `a.b`)
        parts = mod_name.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            cand = ".".join(parts[:cut])
            if cand in mod_to_path:
                return mod_to_path[cand]
        return None

    adj_cache: dict[str, list[tuple[str, int]]] = {}

    def _neighbors(path: str) -> list[tuple[str, int]]:
        if path in adj_cache:
            return adj_cache[path]
        src = read_text(path)
        if not src:
            adj_cache[path] = []
            return []
        cur_mod = _path_to_module(path) or ""
        cur_parts = cur_mod.split(".") if cur_mod else []
        cur_ancestors = {".".join(cur_parts[:i]) for i in range(1, len(cur_parts))}
        seen: set[str] = set()
        out: list[tuple[str, int]] = []
        for imp_mod, lineno in _extract_top_level_imports(src, cur_mod or None):
            target_path = _resolve_in_repo(imp_mod)
            if target_path and target_path != path:
                if target_path not in seen:
                    seen.add(target_path)
                    out.append((target_path, lineno))
                # Python eagerly executes non-ancestor parent package __init__.py files
                target_mod = _path_to_module(target_path) or ""
                t_parts = target_mod.split(".") if target_mod else []
                for cut in range(1, len(t_parts)):
                    pkg_mod = ".".join(t_parts[:cut])
                    if pkg_mod in cur_ancestors:
                        continue
                    init_path = init_mod_to_path.get(pkg_mod)
                    if init_path and init_path != path and init_path not in seen:
                        seen.add(init_path)
                        out.append((init_path, lineno))
        adj_cache[path] = out
        return out

    cycles: list[dict[str, Any]] = []
    seen_cycle_sigs: set[tuple[str, ...]] = set()

    for start in changed_py:
        if len(cycles) >= max_cycles:
            break
        queue: deque[tuple[str, list[str], list[int]]] = deque([(start, [start], [])])
        visited_depth: dict[str, int] = {start: 0}
        while queue and len(cycles) < max_cycles:
            cur, path_nodes, line_chain = queue.popleft()
            if len(path_nodes) > max_depth:
                continue
            for nxt, lineno in _neighbors(cur):
                if nxt == start and len(path_nodes) >= 2:
                    cycle_nodes = path_nodes + [start]
                    sig = tuple(sorted(set(path_nodes)))
                    if sig not in seen_cycle_sigs:
                        seen_cycle_sigs.add(sig)
                        cycles.append({
                            "cycle": cycle_nodes,
                            "import_lines": line_chain + [lineno],
                            "start_file": start,
                            "detail": "Top-level eager import cycle: " + " -> ".join(cycle_nodes),
                        })
                    continue
                if nxt not in path_nodes and (nxt not in visited_depth or visited_depth[nxt] > len(path_nodes)):
                    visited_depth[nxt] = len(path_nodes)
                    queue.append((nxt, path_nodes + [nxt], line_chain + [lineno]))

    return cycles


def _infer_expr_type(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "none"
        if isinstance(node.value, (int, float, bool)):
            return "scalar"
        if isinstance(node.value, str):
            return "str"
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Call):
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name in ("list",):
            return "list"
        if fn_name in ("dict",):
            return "dict"
        if fn_name in (
            "tensor", "zeros", "ones", "empty", "full", "arange", "zeros_like", "ones_like",
            "empty_like", "full_like", "cat", "stack", "clone", "detach", "contiguous",
            "view", "reshape", "to", "cpu", "npu", "cuda", "slice", "narrow", "index_select",
        ):
            return "tensor"
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
            return "tensor"
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Attribute) and "tensor" in node.value.attr.lower():
            return "tensor"
    return "unknown"


def _extract_changed_line_numbers(diff_text: str) -> set[int]:
    """Extract target-side line numbers added/modified in a unified diff."""
    changed: set[int] = set()
    cur_line = 0
    for ln in diff_text.splitlines():
        m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", ln)
        if m:
            cur_line = int(m.group(1))
            continue
        if ln.startswith(("+++ ", "--- ", "diff --git")):
            continue
        if ln.startswith("+"):
            changed.add(cur_line)
            cur_line += 1
        elif ln.startswith(" "):
            cur_line += 1
    return changed


def _detect_attribute_type_splits(
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 8,
) -> list[dict[str, Any]]:
    """Detect incompatible container/tensor type assignments to the same `self.<attr>` in modified classes."""
    findings: list[dict[str, Any]] = []
    incompatible_pairs = {
        frozenset(("tensor", "list")),
        frozenset(("tensor", "dict")),
        frozenset(("tensor", "str")),
        frozenset(("list", "dict")),
    }

    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        changed_lines = _extract_changed_line_numbers(read_diff(path) or "")
        src_lines = src.splitlines()

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            cls_start = getattr(node, "lineno", 0)
            cls_end = getattr(node, "end_lineno", cls_start)
            if changed_lines and not any(cls_start <= ln <= cls_end for ln in changed_lines):
                continue

            # Map method names in this class to their annotated return type (if tensor/list/dict)
            method_return_types: dict[str, str] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.returns is not None:
                    ret_txt = ast.unparse(item.returns) if hasattr(ast, "unparse") else ""
                    if "Tensor" in ret_txt and "list" not in ret_txt.lower():
                        method_return_types[item.name] = "tensor"

            attr_writes: dict[str, list[dict[str, Any]]] = {}
            attr_tensor_uses: dict[str, list[dict[str, Any]]] = {}
            tensor_only_attrs = {
                "shape", "device", "dtype", "ndim", "numel", "stride", "contiguous",
                "detach", "clone", "view", "reshape", "cpu", "npu", "cuda", "tolist",
            }
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for sub in ast.walk(item):
                    if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                        targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                        val = sub.value
                        if val is None:
                            continue
                        inferred = _infer_expr_type(val)
                        if (
                            inferred == "unknown"
                            and isinstance(val, ast.Call)
                            and isinstance(val.func, ast.Attribute)
                            and isinstance(val.func.value, ast.Name)
                            and val.func.value.id == "self"
                        ):
                            inferred = method_return_types.get(val.func.attr, "unknown")
                        if inferred in ("unknown", "none"):
                            continue
                        for tgt in targets:
                            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                ln = getattr(sub, "lineno", 0)
                                snip = src_lines[ln - 1].strip()[:120] if 1 <= ln <= len(src_lines) else ""
                                attr_writes.setdefault(tgt.attr, []).append({
                                    "method": item.name,
                                    "line": ln,
                                    "type": inferred,
                                    "in_diff": ln in changed_lines,
                                    "snippet": snip,
                                })
                    elif (
                        isinstance(sub, ast.Attribute)
                        and sub.attr in tensor_only_attrs
                        and isinstance(sub.value, ast.Attribute)
                        and isinstance(sub.value.value, ast.Name)
                        and sub.value.value.id == "self"
                    ):
                        ln = getattr(sub, "lineno", 0)
                        attr_tensor_uses.setdefault(sub.value.attr, []).append({
                            "method": item.name,
                            "line": ln,
                            "type": "tensor",
                            "in_diff": ln in changed_lines,
                            "snippet": f"self.{sub.value.attr}.{sub.attr}",
                        })

            for attr, writes in attr_writes.items():
                if changed_lines and not any(w["in_diff"] for w in writes):
                    continue
                combined = list(writes) + attr_tensor_uses.get(attr, [])[:2]
                types_seen = {w["type"] for w in combined}
                if len(types_seen) < 2:
                    continue
                has_incompat = any(pair.issubset(types_seen) for pair in incompatible_pairs)
                if not has_incompat:
                    continue
                bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
                base_note = (
                    f" IMPORTANT: `{node.name}` subclasses {bases}; checking local isinstance() guards in this file "
                    f"is INSUFFICIENT — you MUST also verify inherited base-class / cross-step consumers of `self.{attr}` "
                    f"(or register blocked/supported if an inherited consumer assumes {sorted(types_seen)})."
                    if bases
                    else ""
                )
                findings.append({
                    "path": path,
                    "class": node.name,
                    "base_classes": bases,
                    "attr": attr,
                    "types": sorted(types_seen),
                    "writes": combined[:6],
                    "detail": (
                        f"{node.name}.{attr} assigned/used with incompatible types {sorted(types_seen)} across methods."
                        f"{base_note}"
                    ),
                })
                if len(findings) >= max_findings:
                    break

    return findings


def _detect_triton_kernel_hazards(
    read_text,
    changed_py: list[str],
    *,
    max_findings: int = 8,
) -> list[dict[str, Any]]:
    """Detect unclamped loaded slot/index arithmetic in @triton.jit kernels and constexpr launch mismatches."""
    findings: list[dict[str, Any]] = []
    index_name_re = re.compile(r"(?:slot|idx|index|block_id|page_id|pos)", re.I)

    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src or "triton" not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue

        kernels: dict[str, dict[str, Any]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr in ("jit", "autotune"))
                or (isinstance(d, ast.Name) and d.id in ("jit", "autotune"))
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("jit", "autotune"))
                for d in node.decorator_list
            )
            if not is_jit:
                continue

            constexpr_params: list[str] = []
            for arg in node.args.args:
                ann = ast.unparse(arg.annotation) if hasattr(ast, "unparse") and arg.annotation else ""
                if "constexpr" in ann:
                    constexpr_params.append(arg.arg)
            kernels[node.name] = {
                "lineno": node.lineno,
                "params": [a.arg for a in node.args.args],
                "constexpr_params": constexpr_params,
            }

            # Check loaded slot/index variables used in pointer arithmetic without negative clamp
            loaded_indices: dict[str, int] = {}
            clamped_vars: set[str] = set()
            used_in_addr: dict[str, int] = {}

            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                    call_txt = ast.unparse(sub.value) if hasattr(ast, "unparse") else ""
                    if "tl.load" in call_txt:
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name) and index_name_re.search(tgt.id):
                                loaded_indices[tgt.id] = sub.lineno
                    if any(op in call_txt for op in ("tl.maximum", "tl.clamp", "tl.where")):
                        for nm in ast.walk(sub.value):
                            if isinstance(nm, ast.Name):
                                clamped_vars.add(nm.id)
                elif isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Mult, ast.FloorDiv, ast.Mod)):
                    for nm in ast.walk(sub):
                        if isinstance(nm, ast.Name) and nm.id in loaded_indices:
                            used_in_addr.setdefault(nm.id, getattr(sub, "lineno", node.lineno))

            for var_name, load_ln in loaded_indices.items():
                if var_name in used_in_addr and var_name not in clamped_vars:
                    findings.append({
                        "kind": "unclamped_triton_index",
                        "path": path,
                        "kernel": node.name,
                        "variable": var_name,
                        "load_line": load_ln,
                        "use_line": used_in_addr[var_name],
                        "detail": (
                            f"@triton.jit `{node.name}` loads `{var_name}` (line {load_ln}) and uses it in "
                            f"index/offset arithmetic (line {used_in_addr[var_name]}) without tl.maximum/tl.where clamp. "
                            f"IMPORTANT: passing `mask=...` to `tl.load`/`tl.store` does NOT prevent negative/padding "
                            f"slots (e.g. -1) from producing negative/out-of-bounds pointer offsets or SMMU/MTE faults "
                            f"on NPU; the index must be clamped BEFORE pointer arithmetic. Do NOT dismiss this lead "
                            f"solely because `tl.load`/`tl.store` has a `mask=` argument."
                        ),
                    })
                    if len(findings) >= max_findings:
                        break

        # General AST check: cached compiled-kernel relaunch arity/constexpr parity.
        # When `target = kernel[grid](*pos, KEY=val)` caches a compiled launcher and later
        # calls `target[grid](*relaunch_pos)` dropping keyword/constexpr args without
        # adapting via `.signature` or starred `*args`, runtime ABI/arity can mismatch.
        def _target_key(node: ast.AST) -> str | None:
            if isinstance(node, ast.Name):
                return node.id
            if isinstance(node, ast.Attribute):
                return f".{node.attr}"
            return None

        cached_launches: dict[str, dict[str, Any]] = {}
        file_checks_signature = ".signature" in src
        for sub in ast.walk(tree):
            if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                val = sub.value
                if (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Subscript)
                    and val.keywords
                ):
                    targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                    for tgt in targets:
                        tkey = _target_key(tgt)
                        if tkey:
                            cached_launches[tkey] = {
                                "line": getattr(sub, "lineno", 0),
                                "pos_count": len(val.args),
                                "kw_names": [k.arg for k in val.keywords if k.arg],
                            }
        if cached_launches and not file_checks_signature:
            for sub in ast.walk(tree):
                if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Subscript)):
                    continue
                callee_key = _target_key(sub.func.value)
                if not callee_key or callee_key not in cached_launches:
                    continue
                if any(isinstance(a, ast.Starred) for a in sub.args) or sub.keywords:
                    continue
                init_info = cached_launches[callee_key]
                expected_total = init_info["pos_count"] + len(init_info["kw_names"])
                if len(sub.args) < expected_total:
                    findings.append({
                        "kind": "compiled_kernel_arity_mismatch",
                        "path": path,
                        "target": callee_key,
                        "warmup_line": init_info["line"],
                        "relaunch_line": getattr(sub, "lineno", 0),
                        "dropped_kwargs": init_info["kw_names"],
                        "detail": (
                            f"`{callee_key}` is compiled at line {init_info['line']} with "
                            f"{init_info['pos_count']} positional + keyword/constexpr arg(s) {init_info['kw_names']}, "
                            f"but directly relaunched at line {getattr(sub, 'lineno', 0)} with only "
                            f"{len(sub.args)} positional arg(s) and no `.signature` ABI adaptation; "
                            f"verify whether the compiled launcher retains constexpr slots in its runtime ABI."
                        ),
                    })
                    if len(findings) >= max_findings:
                        break

    return findings


def _detect_context_guard_hazards(
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 6,
) -> list[dict[str, Any]]:
    """Detect unchecked `get_forward_context()` calls in modified functions when siblings guard availability."""
    findings: list[dict[str, Any]] = []
    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src or "get_forward_context" not in src:
            continue
        changed_lines = _extract_changed_line_numbers(read_diff(path) or "")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        file_has_guard = "is_forward_context_available" in src
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            f_start = getattr(node, "lineno", 0)
            f_end = getattr(node, "end_lineno", f_start)
            if changed_lines and not any(f_start <= ln <= f_end for ln in changed_lines):
                continue
            fn_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
            if "get_forward_context(" in fn_src and "is_forward_context_available" not in fn_src:
                findings.append({
                    "kind": "unguarded_forward_context",
                    "path": path,
                    "function": node.name,
                    "line": f_start,
                    "file_has_sibling_guard": file_has_guard,
                    "detail": (
                        f"`{node.name}` (line {f_start}) calls `get_forward_context()` without checking "
                        f"`is_forward_context_available()`; verify whether callers can invoke it outside ForwardContext."
                    ),
                })
                if len(findings) >= max_findings:
                    break
    return findings


_COLLECTIVE_CALL_RE = re.compile(
    r"\b(?:maybe_all_reduce|all_reduce|all_gather|reduce_scatter|all_to_all|broadcast|barrier|"
    r"tensor_model_parallel_all_reduce|tensor_model_parallel_all_gather|"
    r"dp_all_reduce|ep_all_to_all)\b"
)
_DYNAMIC_PER_RANK_COND_RE = re.compile(
    r"\b(?:num_tokens|num_reqs|num_scheduled|is_prefill|is_decode|has_prefill|"
    r"skip|empty|cudagraph|aclgraph|draft|spec|batch|len\()\b",
    re.I,
)


def _detect_collective_asymmetry_hazards(
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 6,
) -> list[dict[str, Any]]:
    """Detect collective communication calls guarded by per-rank dynamic conditions (DP/EP deadlock risk)."""
    findings: list[dict[str, Any]] = []
    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src or not _COLLECTIVE_CALL_RE.search(src):
            continue
        changed_lines = _extract_changed_line_numbers(read_diff(path) or "")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            f_start = getattr(node, "lineno", 0)
            f_end = getattr(node, "end_lineno", f_start)
            if changed_lines and not any(f_start <= ln <= f_end for ln in changed_lines):
                continue
            for sub in ast.walk(node):
                if not isinstance(sub, ast.If):
                    continue
                cond_txt = ast.unparse(sub.test) if hasattr(ast, "unparse") else ""
                if not _DYNAMIC_PER_RANK_COND_RE.search(cond_txt):
                    continue
                body_txt = "\n".join(ast.unparse(s) for s in sub.body) if hasattr(ast, "unparse") else ""
                else_txt = "\n".join(ast.unparse(s) for s in sub.orelse) if hasattr(ast, "unparse") else ""
                body_ops = sorted(set(_COLLECTIVE_CALL_RE.findall(body_txt)))
                else_ops = sorted(set(_COLLECTIVE_CALL_RE.findall(else_txt)))
                if body_ops != else_ops and (body_ops or else_ops):
                    findings.append({
                        "kind": "asymmetric_collective_branch",
                        "path": path,
                        "function": node.name,
                        "line": getattr(sub, "lineno", f_start),
                        "condition": cond_txt[:120],
                        "then_collectives": body_ops,
                        "else_collectives": else_ops,
                        "detail": (
                            f"`{node.name}` (line {getattr(sub, 'lineno', f_start)}) gates collective op(s) "
                            f"{body_ops or else_ops} behind per-rank dynamic condition `{cond_txt[:80]}` "
                            f"with asymmetric branches (then={body_ops}, else={else_ops}); verify whether "
                            f"active vs idle/dummy ranks in DP/EP can diverge and hang."
                        ),
                    })
                    if len(findings) >= max_findings:
                        break
    return findings


_BUILTIN_OR_STD_CALLEES = frozenset({
    "len", "int", "float", "str", "bool", "list", "dict", "set", "tuple", "min", "max",
    "sum", "any", "all", "zip", "enumerate", "range", "isinstance", "issubclass",
    "getattr", "setattr", "hasattr", "super", "print", "format", "round", "abs",
    "ValueError", "RuntimeError", "TypeError", "KeyError", "NotImplementedError",
    "AssertionError", "IndexError",
})

_SCALAR_OR_META_ATTRS = frozenset({
    "device", "dtype", "itemsize", "shape", "ndim", "numel", "is_cuda", "is_cpu",
    "pin_memory", "layout", "layer_num", "start_layer", "end_layer", "size",
    "stride", "nbytes", "element_size", "name", "id", "page_size", "logical_page_size",
})
_DATA_MOVEMENT_IDENT_RE = re.compile(
    r"(?:transfer|copy|swap|dma|memcpy|load|backup|store|scatter|gather|send|recv)",
    re.I,
)


def _resolve_cross_boundary_definitions(
    repo,
    read_text,
    tracked_files: set[str],
    exclude_path: str,
    callee_names: list[str],
    peer_buf_attrs: list[str],
) -> list[dict[str, Any]]:
    """Deterministically resolve in-repo C++/CUDA/Python callee definitions and peer buffer allocations."""
    from rsi_analysis.inputs.pr_sharding import is_production_path

    callee_targets: list[dict[str, Any]] = []
    peer_targets: list[dict[str, Any]] = []
    seen_targets: set[tuple[str, int]] = set()
    has_grep = hasattr(repo, "grep")

    def _add_target(bucket: list[dict[str, Any]], kind: str, symbol: str, path: str, line: int) -> None:
        if path == exclude_path or not is_production_path(path):
            return
        key = (path, line)
        all_existing = callee_targets + peer_targets
        if key in seen_targets or any(t["path"] == path and t["symbol"] == symbol for t in all_existing):
            return
        seen_targets.add(key)
        bucket.append({"kind": kind, "symbol": symbol, "path": path, "line": int(line)})

    def _search_pattern(pat: str, globs: list[str]) -> list[dict[str, Any]]:
        if has_grep:
            try:
                return list(repo.grep(pat, ["-E"], globs, per_file=3) or ())
            except Exception:
                return []
        rx = re.compile(pat)
        hits: list[dict[str, Any]] = []
        exts = tuple(g.split("*.")[-1] for g in globs if "*." in g)
        for fp in sorted(tracked_files):
            if fp == exclude_path or (exts and not fp.endswith(exts)):
                continue
            txt = read_text(fp)
            if not txt:
                continue
            for idx, ln in enumerate(txt.splitlines(), 1):
                if rx.search(ln):
                    hits.append({"path": fp, "line": idx, "preview": ln.strip()})
                    if len(hits) >= 20:
                        return hits
        return hits

    # 1. Resolve native C++/CUDA/Python callee definitions (POSIX ERE compatible for git grep -E)
    ordered_callees = sorted(
        callee_names,
        key=lambda c: (0 if _DATA_MOVEMENT_IDENT_RE.search(c) else 1),
    )
    for cname in ordered_callees[:6]:
        if len(callee_targets) >= 3:
            break
        esc = re.escape(cname)
        pat = rf"(void|def|fn|auto|int|bool|Tensor)[ \t]+{esc}[ \t]*\("
        hits = [
            h for h in _search_pattern(pat, [":(glob)**/*.cu", ":(glob)**/*.cc", ":(glob)**/*.cpp", ":(glob)**/*.py"])
            if h.get("path") != exclude_path and is_production_path(str(h.get("path", "")))
        ]
        # Prefer .cu/.cpp/.cc implementation files first, then .py
        hits.sort(key=lambda h: (0 if str(h["path"]).endswith((".cu", ".cc", ".cpp")) else 1, str(h["path"])))
        if hits:
            best = hits[0]
            _add_target(callee_targets, "callee", cname, best["path"], int(best.get("line") or 1))

    # 2. Resolve peer buffer attribute / property / allocation definitions (with 1-hop facade chase)
    for battr in peer_buf_attrs[:3]:
        if len(peer_targets) >= 2:
            break
        esc_b = re.escape(battr)
        pat = rf"(def[ \t]+{esc_b}[ \t]*\(|self\.{esc_b}[ \t]*=)"
        hits = [
            h for h in _search_pattern(pat, [":(glob)**/*.py"])
            if h.get("path") != exclude_path and is_production_path(str(h.get("path", "")))
        ]
        if not hits:
            continue
        # Prefer property / allocation definitions
        hits.sort(key=lambda h: (0 if f"def {battr}" in str(h.get("preview", "")) else 1, str(h["path"])))
        best = hits[0]
        bpath, bline = str(best["path"]), int(best.get("line") or 1)

        # 1-hop facade chase: if `def <battr>(self): return self.<sub_obj>.<sub_field>`,
        # anchor `peer_buffer` at `self.<sub_obj> =` in `__init__` (so its sizing/geometry
        # calculation is in the read window!) and also locate `<SubObjClass>` / `self.<sub_field> =`.
        bsrc = read_text(bpath)
        sub_alloc_target: tuple[str, str, int] | None = None
        if bsrc:
            bs_lines = bsrc.splitlines()
            window = "\n".join(bs_lines[max(0, bline - 1) : bline + 10])
            m_facade = re.search(r"return\s+self\.([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)", window)
            if m_facade:
                sub_obj, sub_field = m_facade.group(1), m_facade.group(2)
                assign_rx = re.compile(rf"\bself\.{re.escape(sub_obj)}[ \t]*=")
                for idx_ln, raw_ln in enumerate(bs_lines, 1):
                    if assign_rx.search(raw_ln):
                        bline = max(1, idx_ln - 25)
                        break
                camel = "".join(part.capitalize() for part in sub_obj.split("_") if part)
                esc_c, esc_f = re.escape(camel), re.escape(sub_field)
                sub_pat = rf"(class[ \t]+{esc_c}[^a-zA-Z0-9_]|self\.{esc_f}[ \t]*=)"
                sub_hits = [
                    h for h in _search_pattern(sub_pat, [":(glob)**/*.py"])
                    if h.get("path") not in (exclude_path, bpath) and is_production_path(str(h.get("path", "")))
                ]
                sub_hits.sort(key=lambda h: (0 if f"class {camel}" in str(h.get("preview", "")) else 1, str(h["path"])))
                if sub_hits:
                    sh = sub_hits[0]
                    sub_alloc_target = (f"{camel}.{sub_field}", str(sh["path"]), int(sh.get("line") or 1))

        _add_target(peer_targets, "peer_buffer", battr, bpath, bline)
        if sub_alloc_target is not None:
            _add_target(peer_targets, "peer_buffer_alloc", sub_alloc_target[0], sub_alloc_target[1], sub_alloc_target[2])

    return callee_targets[:3] + peer_targets[:2]


def _detect_changed_attribute_consumers(
    repo,
    tracked_files: set[str],
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 8,
) -> list[dict[str, Any]]:
    """Def-Use impact check: when a PR modifies `self.<attr>` assignment in an existing class,
    list untouched methods in the same class that still read `self.<attr>` (or attributes
    directly derived from it) so reviewers inspect downstream consumers beyond the diff hunk.
    """
    findings: list[dict[str, Any]] = []
    _DATA_MOVEMENT_RE = re.compile(r"(?:transfer|copy|swap|dma|memcpy|load|backup|alloc|free|index|stride|page)", re.I)

    for path in changed_py:
        if len(findings) >= max_findings:
            break
        diff_text = read_diff(path)
        if not diff_text:
            continue
        changed_lines = _extract_changed_line_numbers(diff_text)
        if not changed_lines:
            continue
        src = read_text(path)
        if not src:
            continue
        total_lines = len(src.splitlines())
        # Skip brand-new files where nearly all lines are added (not partial modifications).
        if total_lines > 0 and len(changed_lines) >= int(0.85 * total_lines):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue

        for cls in ast.walk(tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            methods = [
                m for m in cls.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if len(methods) < 2:
                continue

            # 1. Find `self.<attr>` assignments on PR-changed lines, plus any sibling
            #    `self.<derived>` in the same method whose RHS reads `self.<attr>`.
            changed_defs: dict[str, tuple[str, int, set[str]]] = {}
            for m in methods:
                m_start = getattr(m, "lineno", 0)
                m_end = getattr(m, "end_lineno", m_start)
                if not any(m_start <= ln <= m_end for ln in changed_lines):
                    continue
                direct_attrs: list[tuple[str, int]] = []
                for sub in ast.walk(m):
                    if isinstance(sub, ast.Assign) and getattr(sub, "lineno", 0) in changed_lines:
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                direct_attrs.append((tgt.attr, sub.lineno))
                    elif isinstance(sub, ast.AnnAssign) and getattr(sub, "lineno", 0) in changed_lines:
                        tgt = sub.target
                        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                            direct_attrs.append((tgt.attr, sub.lineno))
                if not direct_attrs:
                    continue
                direct_set = {a for a, _ in direct_attrs}
                derived_by_root: dict[str, set[str]] = {a: set() for a in direct_set}
                # One-hop derived attributes in the same method (e.g. self.stride = fn(self.page_size))
                for sub in ast.walk(m):
                    if isinstance(sub, (ast.Assign, ast.AnnAssign)) and sub.value is not None:
                        tgts = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                        rhs_self_attrs = {
                            n.attr for n in ast.walk(sub.value)
                            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
                        }
                        hit_roots = rhs_self_attrs & direct_set
                        if hit_roots:
                            for tgt in tgts:
                                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                    if tgt.attr not in direct_set:
                                        for r in hit_roots:
                                            derived_by_root[r].add(tgt.attr)
                for attr, ln in direct_attrs:
                    if attr not in changed_defs:
                        changed_defs[attr] = (m.name, ln, derived_by_root.get(attr, set()))

            if not changed_defs:
                continue

            # 2. Find untouched methods in the same class that read `self.<attr>` or derived attrs.
            untouched_methods = [
                m for m in methods
                if not any(getattr(m, "lineno", 0) <= ln <= getattr(m, "end_lineno", getattr(m, "lineno", 0)) for ln in changed_lines)
            ]
            if not untouched_methods:
                continue

            # Collect imported external/native function names in this module so we can
            # spot cross-language / cross-module transfer/kernel calls inside consumers.
            imported_funcs: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name != "*":
                            imported_funcs.add(alias.asname or alias.name)

            # Map 1-hop `self.<cached_peer_buf>` aliases assigned from `self.<peer_obj>.<buf_attr>`
            # (e.g. `self.packed_peer_bufs = [self.peer_pool.buf[i] ...]`).
            peer_alias_map: dict[str, str] = {}
            for m_all in methods:
                for sub in ast.walk(m_all):
                    if isinstance(sub, (ast.Assign, ast.AnnAssign)) and sub.value is not None:
                        tgts = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                        call_funcs = {id(c.func) for c in ast.walk(sub.value) if isinstance(c, ast.Call)}
                        rhs_peer_attrs = [
                            n.attr
                            for n in ast.walk(sub.value)
                            if isinstance(n, ast.Attribute)
                            and id(n) not in call_funcs
                            and n.attr not in _SCALAR_OR_META_ATTRS
                            and isinstance(n.value, ast.Attribute)
                            and isinstance(n.value.value, ast.Name)
                            and n.value.value.id == "self"
                        ]
                        if rhs_peer_attrs:
                            for tgt in tgts:
                                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                    peer_alias_map.setdefault(tgt.attr, rhs_peer_attrs[0])

            for attr, (def_method, def_line, derived) in changed_defs.items():
                tracked_attrs = {attr} | derived
                methods_directly_using_attr = {
                    hm.name
                    for hm in methods
                    if any(
                        isinstance(n, ast.Attribute)
                        and isinstance(n.value, ast.Name)
                        and n.value.id == "self"
                        and isinstance(n.ctx, ast.Load)
                        and n.attr in tracked_attrs
                        for n in ast.walk(hm)
                    )
                }
                consumers: list[dict[str, Any]] = []
                dual_object_callees: list[str] = []
                implicit_stride_callees: set[str] = set()
                peer_buf_attrs: list[str] = []
                dual_consumer_windows: list[dict[str, Any]] = []

                for m in untouched_methods:
                    use_lines = sorted({
                        getattr(n, "lineno", m.lineno)
                        for n in ast.walk(m)
                        if isinstance(n, ast.Attribute)
                        and isinstance(n.value, ast.Name)
                        and n.value.id == "self"
                        and isinstance(n.ctx, ast.Load)
                        and n.attr in tracked_attrs
                    })
                    # Transitive 1-hop helper use: method calls `self.<helper>(...)` where `<helper>`
                    # directly reads `self.<attr>` (e.g. `self._get_page_indices(...)`).
                    helper_call_lines = sorted({
                        getattr(n, "lineno", m.lineno)
                        for n in ast.walk(m)
                        if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and isinstance(n.func.value, ast.Name)
                        and n.func.value.id == "self"
                        and n.func.attr in methods_directly_using_attr
                    })
                    effective_use_lines = sorted(set(use_lines) | set(helper_call_lines))
                    m_callees: list[str] = []
                    m_peer_attrs: list[str] = []
                    param_names = {a.arg for a in m.args.args if a.arg != "self"}
                    for call_node in ast.walk(m):
                        if not isinstance(call_node, ast.Call):
                            continue
                        cname = None
                        if isinstance(call_node.func, ast.Name):
                            cname = call_node.func.id
                        elif isinstance(call_node.func, ast.Attribute) and isinstance(call_node.func.value, ast.Name):
                            if call_node.func.value.id not in ("self", "torch", "logger", "os", "math"):
                                cname = call_node.func.attr
                        if not cname or cname in _BUILTIN_OR_STD_CALLEES:
                            continue
                        if cname not in imported_funcs and not _DATA_MOVEMENT_IDENT_RE.search(cname):
                            continue
                        arg_nodes = list(call_node.args) + [kw.value for kw in call_node.keywords]
                        nested_call_funcs = {
                            id(c.func)
                            for a in arg_nodes
                            for c in ast.walk(a)
                            if isinstance(c, ast.Call)
                        }
                        touches_own_self = any(
                            isinstance(sub, ast.Attribute)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == "self"
                            and sub.attr not in peer_alias_map
                            for a in arg_nodes for sub in ast.walk(a)
                        )
                        passes_tracked_attr = any(
                            isinstance(sub, ast.Attribute)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == "self"
                            and sub.attr in tracked_attrs
                            for a in arg_nodes for sub in ast.walk(a)
                        )
                        peer_attrs_in_call: list[str] = []
                        for a in arg_nodes:
                            for sub in ast.walk(a):
                                if not isinstance(sub, ast.Attribute) or id(sub) in nested_call_funcs:
                                    continue
                                if (
                                    isinstance(sub.value, ast.Name)
                                    and sub.value.id == "self"
                                    and sub.attr in peer_alias_map
                                ):
                                    peer_attrs_in_call.append(peer_alias_map[sub.attr])
                                elif sub.attr not in _SCALAR_OR_META_ATTRS and (
                                    (isinstance(sub.value, ast.Name) and sub.value.id in param_names)
                                    or (
                                        isinstance(sub.value, ast.Attribute)
                                        and isinstance(sub.value.value, ast.Name)
                                        and sub.value.value.id == "self"
                                        and sub.value.attr not in tracked_attrs
                                    )
                                ):
                                    peer_attrs_in_call.append(sub.attr)
                        if touches_own_self and peer_attrs_in_call:
                            if cname not in m_callees:
                                m_callees.append(cname)
                            if not passes_tracked_attr:
                                implicit_stride_callees.add(cname)
                            for pa in peer_attrs_in_call:
                                if pa not in m_peer_attrs:
                                    m_peer_attrs.append(pa)

                    if not effective_use_lines:
                        continue
                    has_io = bool(_DATA_MOVEMENT_RE.search(m.name)) or bool(m_callees)
                    c_start = getattr(m, "lineno", 0)
                    c_end = getattr(m, "end_lineno", c_start)
                    consumers.append({
                        "method": m.name,
                        "start_line": c_start,
                        "end_line": c_end,
                        "use_lines": effective_use_lines[:4],
                        "_priority": 0 if m_callees else (1 if has_io else 2),
                    })
                    if m_callees:
                        for c in m_callees:
                            if c not in dual_object_callees:
                                dual_object_callees.append(c)
                        for pa in m_peer_attrs:
                            if pa not in peer_buf_attrs:
                                peer_buf_attrs.append(pa)
                        dual_consumer_windows.append({
                            "path": path,
                            "method": m.name,
                            "start_line": c_start,
                            "end_line": c_end,
                        })
                if not consumers:
                    continue
                # Prioritize dual-buffer callees that do NOT explicitly receive `self.<tracked_attr>`
                # (they infer element/page stride implicitly from buffer tensor strides!).
                dual_object_callees.sort(key=lambda c: (0 if c in implicit_stride_callees else 1))
                consumers.sort(key=lambda c: (c["_priority"], c["start_line"]))
                top_consumers = [{k: v for k, v in c.items() if k != "_priority"} for c in consumers[:6]]
                summary = ", ".join(
                    f"{c['method']}(L{c['start_line']}-{c['end_line']})" for c in top_consumers
                )
                cb_targets = (
                    _resolve_cross_boundary_definitions(
                        repo, read_text, tracked_files, path, dual_object_callees, peer_buf_attrs
                    )
                    if dual_object_callees
                    else []
                )
                cb_note = ""
                if cb_targets:
                    cb_desc = ", ".join(f"{t['symbol']} -> {t['path']}:{t['line']}" for t in cb_targets)
                    cb_note = (
                        f" CRITICAL CROSS-BOUNDARY CHECK: untouched consumer(s) pass `self` alongside peer buffer(s) "
                        f"{peer_buf_attrs[:3]} into external/native callee(s) {dual_object_callees[:4]}. "
                        f"Do NOT assume the peer object's buffer `page_size` or `stride(0)` changed with `self.{attr}`! "
                        f"You MUST read both the peer buffer allocation and the native/callee implementation "
                        f"({cb_desc}) and compare `src` vs `dst` `stride(0)`, index divisor, `page_size`, and `copy_size_bytes`."
                    )
                entry_dict: dict[str, Any] = {
                    "kind": "changed_attribute_consumers",
                    "path": path,
                    "class": cls.name,
                    "attribute": f"self.{attr}",
                    "derived_attributes": sorted(f"self.{d}" for d in derived)[:4],
                    "def_method": def_method,
                    "def_line": def_line,
                    "untouched_consumers": top_consumers,
                    "detail": (
                        f"`{cls.name}.{def_method}` (line {def_line}) modifies `self.{attr}`, "
                        f"while {len(consumers)} untouched method(s) in `{cls.name}` still consume "
                        f"`self.{attr}` (or derived attrs): {summary}.{cb_note}"
                    ),
                }
                if cb_targets:
                    entry_dict["cross_boundary_targets"] = cb_targets
                    entry_dict["dual_consumer_windows"] = dual_consumer_windows[:4]
                findings.append(entry_dict)
                if len(findings) >= max_findings:
                    break
            if len(findings) >= max_findings:
                break
    return findings


def _is_lock_context_expr(expr: ast.AST) -> str | None:
    """Return lock expression label if ``with <expr>:`` acquires a lock/mutex/condition."""
    _LOCK_HINT_RE = re.compile(r"(?:lock|mutex|sem|cond|guard|latch)", re.I)
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Name) and _LOCK_HINT_RE.search(sub.id):
            return sub.id
        if isinstance(sub, ast.Attribute) and _LOCK_HINT_RE.search(sub.attr):
            return sub.attr
    return None


def _self_or_delegate_attr(node: ast.AST) -> str | None:
    """Extract `<attr>` from `self.<attr>` or `self.<mgr>.<attr>`."""
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            return node.attr
        if (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
        ):
            return node.attr
    return None


_SRC_LAYOUT_PREFIXES = ("python.", "src.", "lib.")


def _index_repo_modules(tracked_files: set[str]) -> dict[str, str]:
    """Map dotted module names (both full repo path and stripped `python.`/`src.` layout) to paths."""
    mod_to_path: dict[str, str] = {}
    for p in tracked_files:
        m = _path_to_module(p)
        if not m:
            continue
        mod_to_path[m] = p
        for pref in _SRC_LAYOUT_PREFIXES:
            if m.startswith(pref) and len(m) > len(pref):
                mod_to_path.setdefault(m[len(pref):], p)
    return mod_to_path


def _extract_all_imports_in_tree(tree: ast.AST, current_module: str | None) -> list[str]:
    """Extract all imported module/symbol dotted targets anywhere in an AST (including lazy method imports)."""
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and current_module:
                parts = current_module.split(".")
                prefix = parts[: max(0, len(parts) - node.level)]
                base = ".".join(prefix + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            if base:
                out.append(base)
                for alias in node.names:
                    if alias.name != "*":
                        out.append(f"{base}.{alias.name}")
    return out


def _detect_thread_lock_asymmetry(
    tracked_files: set[str],
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 8,
) -> list[dict[str, Any]]:
    """Detect shared `self.<attr>` containers mutated under `with <lock>:` in one method
    (or resolved in-repo base/companion class) but accessed via non-atomic TOCTOU
    (`if k in self.<attr>: self.<attr>.pop(k)`) or unlocked live-view iteration/mutation
    in another method/thread worker.
    """
    raw_findings: list[tuple[int, dict[str, Any]]] = []
    mod_to_path = _index_repo_modules(tracked_files)

    def _resolve_mod(mod_name: str) -> str | None:
        if mod_name in mod_to_path:
            return mod_to_path[mod_name]
        parts = mod_name.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            cand = ".".join(parts[:cut])
            if cand in mod_to_path:
                return mod_to_path[cand]
        return None

    tree_cache: dict[str, ast.AST | None] = {}

    def _get_tree(p: str) -> ast.AST | None:
        if p not in tree_cache:
            s = read_text(p)
            try:
                tree_cache[p] = ast.parse(s) if s else None
            except SyntaxError:
                tree_cache[p] = None
        return tree_cache[p]

    _MUTATING_METHODS = frozenset({"pop", "popitem", "clear", "update", "setdefault", "discard", "remove", "add", "append"})
    _VIEW_METHODS = frozenset({"values", "items", "keys"})
    _CONCURRENT_FN_RE = re.compile(r"(?:worker|thread|loop|bg|background|async|listener|daemon|dispatch)", re.I)

    def _collect_locked_attrs_in_tree(tree: ast.AST, file_path: str) -> dict[str, tuple[str, str, int]]:
        """Map `<attr>` -> `(QualName, lock_name, line)` for container mutations inside `with <lock>:`."""
        locked: dict[str, tuple[str, str, int]] = {}
        for cls_node in ast.walk(tree):
            if not isinstance(cls_node, ast.ClassDef):
                continue
            for m in cls_node.body:
                if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if m.name in ("__init__", "__new__", "__post_init__"):
                    continue

                def _walk_stmts(stmts: list[ast.stmt], active_lock: str | None) -> None:
                    for st in stmts:
                        cur_lock = active_lock
                        if isinstance(st, (ast.With, ast.AsyncWith)):
                            for item in st.items:
                                lk = _is_lock_context_expr(item.context_expr)
                                if lk:
                                    cur_lock = lk
                                    break
                        if cur_lock:
                            for sub in ast.walk(st):
                                attr = None
                                if (
                                    isinstance(sub, ast.Call)
                                    and isinstance(sub.func, ast.Attribute)
                                    and sub.func.attr in _MUTATING_METHODS
                                ):
                                    attr = _self_or_delegate_attr(sub.func.value)
                                elif isinstance(sub, ast.Delete):
                                    for t in sub.targets:
                                        if isinstance(t, ast.Subscript):
                                            attr = _self_or_delegate_attr(t.value)
                                elif isinstance(sub, ast.Assign):
                                    for t in sub.targets:
                                        if isinstance(t, ast.Subscript):
                                            attr = _self_or_delegate_attr(t.value)
                                if attr and not attr.startswith("__") and attr not in locked:
                                    locked[attr] = (
                                        f"{file_path}:{cls_node.name}.{m.name}",
                                        cur_lock,
                                        getattr(sub, "lineno", m.lineno),
                                    )
                        for child_field in ("body", "orelse", "finalbody"):
                            child = getattr(st, child_field, None)
                            if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                                _walk_stmts(child, cur_lock if isinstance(st, (ast.With, ast.AsyncWith)) and child_field == "body" else active_lock)
                        if isinstance(st, ast.Try):
                            for h in st.handlers:
                                _walk_stmts(h.body, active_lock)
                        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st is not m:
                            _walk_stmts(st.body, active_lock)

                _walk_stmts(m.body, None)
        return locked

    for path in changed_py:
        tree = _get_tree(path)
        if tree is None:
            continue
        diff_text = read_diff(path)
        changed_lines = _extract_changed_line_numbers(diff_text) if diff_text else set()

        # Gather locked container attributes from this file + any imported base/companion modules.
        locked_attrs = _collect_locked_attrs_in_tree(tree, path)
        cur_mod = _path_to_module(path)
        for imp_mod in _extract_all_imports_in_tree(tree, cur_mod):
            imp_path = _resolve_mod(imp_mod)
            if imp_path and imp_path != path:
                imp_tree = _get_tree(imp_path)
                if imp_tree is not None:
                    for k, v in _collect_locked_attrs_in_tree(imp_tree, imp_path).items():
                        locked_attrs.setdefault(k, v)
        if not locked_attrs:
            continue

        for cls in ast.walk(tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            for m in cls.body:
                if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if m.name in ("__init__", "__new__", "__post_init__"):
                    continue
                is_worker_fn = bool(_CONCURRENT_FN_RE.search(m.name)) or any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr == "Thread"
                    for c in ast.walk(m)
                )
                seen_method_attrs: set[tuple[str, str]] = set()

                def _scan_unlocked(stmts: list[ast.stmt], under_lock: bool, fn_concurrent: bool) -> None:
                    for st in stmts:
                        now_locked = under_lock
                        if isinstance(st, (ast.With, ast.AsyncWith)):
                            if any(_is_lock_context_expr(it.context_expr) for it in st.items):
                                now_locked = True
                        if not now_locked:
                            # Check 1 (Priority 0): Non-atomic `if k in self.<attr>: self.<attr>.pop(k)` TOCTOU
                            if isinstance(st, ast.If):
                                tested_attrs: set[str] = set()
                                for cmp in ast.walk(st.test):
                                    if isinstance(cmp, ast.Compare) and any(
                                        isinstance(op, (ast.In, ast.NotIn)) for op in cmp.ops
                                    ):
                                        for comp_val in cmp.comparators:
                                            a = _self_or_delegate_attr(comp_val)
                                            if a in locked_attrs:
                                                tested_attrs.add(a)
                                if tested_attrs:
                                    for sub in ast.walk(st):
                                        if (
                                            isinstance(sub, ast.Call)
                                            and isinstance(sub.func, ast.Attribute)
                                            and sub.func.attr == "pop"
                                            and len(sub.args) == 1
                                        ):
                                            a = _self_or_delegate_attr(sub.func.value)
                                            ln = getattr(sub, "lineno", st.lineno)
                                            if (
                                                a in tested_attrs
                                                and (a, "toctou_pop") not in seen_method_attrs
                                                and (not changed_lines or any(abs(ln - cl) <= 40 for cl in changed_lines) or is_worker_fn)
                                            ):
                                                seen_method_attrs.add((a, "toctou_pop"))
                                                lock_owner, lock_name, lock_ln = locked_attrs[a]
                                                raw_findings.append((0, {
                                                    "kind": "thread_lock_asymmetry",
                                                    "path": path,
                                                    "class": cls.name,
                                                    "method": m.name,
                                                    "line": ln,
                                                    "attribute": f"self.{a}",
                                                    "lock_name": lock_name,
                                                    "locked_peer": f"{lock_owner}:L{lock_ln}",
                                                    "detail": (
                                                        f"`{cls.name}.{m.name}` (line {ln}) performs unlocked non-atomic "
                                                        f"`if k in self.{a}: self.{a}.pop(k)` (no default `None` and no `{lock_name}`), "
                                                        f"while `{lock_owner}` (line {lock_ln}) mutates `self.{a}` under `with {lock_name}:` "
                                                        "— concurrent clear/pop raises unhandled `KeyError`!"
                                                    ),
                                                }))
                            # Check 2 (Priority 1 bare view / Priority 2 snapshot-copied view): unlocked view access in worker
                            if fn_concurrent:
                                snapshot_copied_calls = {
                                    id(c.args[0])
                                    for c in ast.walk(st)
                                    if isinstance(c, ast.Call)
                                    and isinstance(c.func, ast.Name)
                                    and c.func.id in ("list", "tuple", "set")
                                    and len(c.args) == 1
                                }
                                for sub in ast.walk(st):
                                    if isinstance(sub, (ast.With, ast.AsyncWith, ast.FunctionDef, ast.AsyncFunctionDef)):
                                        continue
                                    if (
                                        isinstance(sub, ast.Call)
                                        and isinstance(sub.func, ast.Attribute)
                                        and sub.func.attr in _VIEW_METHODS
                                    ):
                                        base = sub.func.value
                                        is_nested_sub = isinstance(base, ast.Subscript)
                                        a = _self_or_delegate_attr(base.value if is_nested_sub else base)
                                        ln = getattr(sub, "lineno", st.lineno)
                                        if a in locked_attrs and (a, "live_view") not in seen_method_attrs:
                                            seen_method_attrs.add((a, "live_view"))
                                            lock_owner, lock_name, lock_ln = locked_attrs[a]
                                            prio = 1 if (is_nested_sub or id(sub) not in snapshot_copied_calls) else 2
                                            raw_findings.append((prio, {
                                                "kind": "thread_lock_asymmetry",
                                                "path": path,
                                                "class": cls.name,
                                                "method": m.name,
                                                "line": ln,
                                                "attribute": f"self.{a}",
                                                "lock_name": lock_name,
                                                "locked_peer": f"{lock_owner}:L{lock_ln}",
                                                "detail": (
                                                    f"`{cls.name}.{m.name}` (line {ln}) accesses/iterates live `{a}` view "
                                                    f"(`.{sub.func.attr}()`) without `{lock_name}`, while `{lock_owner}` (line {lock_ln}) "
                                                    f"mutates `{a}` under `with {lock_name}:` — concurrent pop/insert causes "
                                                    "`KeyError` or `RuntimeError: dictionary changed size during iteration`!"
                                                ),
                                            }))
                        if isinstance(st, (ast.With, ast.AsyncWith)):
                            _scan_unlocked(st.body, now_locked, fn_concurrent)
                        else:
                            for child_field in ("body", "orelse", "finalbody"):
                                child = getattr(st, child_field, None)
                                if isinstance(child, list) and child and isinstance(child[0], ast.stmt):
                                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                        nested_conc = fn_concurrent or bool(_CONCURRENT_FN_RE.search(st.name))
                                        _scan_unlocked(child, False, nested_conc)
                                    else:
                                        _scan_unlocked(child, now_locked, fn_concurrent)
                            if isinstance(st, ast.Try):
                                for h in st.handlers:
                                    _scan_unlocked(h.body, now_locked, fn_concurrent)

                _scan_unlocked(m.body, False, is_worker_fn)
    raw_findings.sort(key=lambda item: (item[0], item[1]["path"], item[1]["line"]))
    return [item[1] for item in raw_findings[:max_findings]]


def _detect_teardown_pairing_asymmetry(
    tracked_files: set[str],
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 6,
) -> list[dict[str, Any]]:
    """Detect classes/mixins where normal/failure teardown calls `<handle>.clear()` / `.close()` /
    `.failure_exception()`, while sibling abort/retire/release methods call `<handle>.abort()` /
    `.cancel()` on the same field without clearing/closing it (leaking per-request state maps).
    """
    findings: list[dict[str, Any]] = []
    _ABORT_OPS = frozenset({"abort", "cancel"})
    _CLEAR_OPS = frozenset({"clear", "close", "destroy", "shutdown", "failure_exception"})
    _CLEANUP_METHOD_RE = re.compile(r"(?:abort|retire|release|cancel|fail|reject|timeout|cleanup)", re.I)

    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        diff_text = read_diff(path)
        changed_lines = _extract_changed_line_numbers(diff_text) if diff_text else set()

        callee_method_defs: dict[str, list[dict[str, Any]]] | None = None

        def _ensure_callee_defs() -> dict[str, list[dict[str, Any]]]:
            nonlocal callee_method_defs
            if callee_method_defs is not None:
                return callee_method_defs
            callee_method_defs = {}
            mod_index = _index_repo_modules(tracked_files)
            cand_files: list[str] = [path]
            for imp_mod in _extract_all_imports_in_tree(tree, _path_to_module(path)):
                parts = imp_mod.split(".")
                for cut in range(len(parts), 0, -1):
                    mp = mod_index.get(".".join(parts[:cut]))
                    if mp and mp not in cand_files:
                        cand_files.append(mp)
                        break
            pkg_prefix = "/".join(path.split("/")[:-1]) + "/" if "/" in path else ""
            if pkg_prefix:
                for tf in sorted(tracked_files):
                    if tf.endswith(".py") and (tf.startswith(pkg_prefix) or ("/" in pkg_prefix[:-1] and tf.startswith(pkg_prefix))) and tf not in cand_files:
                        cand_files.append(tf)
                        if len(cand_files) >= 24:
                            break
            for cf in cand_files[:24]:
                c_src = src if cf == path else read_text(cf)
                if not c_src:
                    continue
                try:
                    c_tree = ast.parse(c_src)
                except SyntaxError:
                    continue
                for c_cls in ast.walk(c_tree):
                    if not isinstance(c_cls, ast.ClassDef):
                        continue
                    cls_method_names = {
                        cm.name for cm in c_cls.body if isinstance(cm, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                    if not (cls_method_names & _ABORT_OPS) or not (cls_method_names & _CLEAR_OPS):
                        continue
                    for cm in c_cls.body:
                        if isinstance(cm, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                            cm.name in _ABORT_OPS or cm.name in _CLEAR_OPS
                        ):
                            non_doc_body = [
                                st for st in cm.body
                                if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant))
                            ]
                            is_abstract_stub = (
                                not non_doc_body
                                or (
                                    len(non_doc_body) == 1
                                    and (
                                        isinstance(non_doc_body[0], ast.Pass)
                                        or (
                                            isinstance(non_doc_body[0], ast.Raise)
                                            and "NotImplemented" in (ast.unparse(non_doc_body[0]) if hasattr(ast, "unparse") else "NotImplemented")
                                        )
                                    )
                                )
                            )
                            calls_clear_or_pop = any(
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and (sub.func.attr in _CLEAR_OPS or sub.func.attr in ("pop", "discard"))
                                for sub in ast.walk(cm)
                            )
                            callee_method_defs.setdefault(cm.name, []).append({
                                "path": cf,
                                "class": c_cls.name,
                                "method": cm.name,
                                "qualified_name": f"{c_cls.name}.{cm.name}",
                                "start_line": int(cm.lineno),
                                "end_line": int(getattr(cm, "end_lineno", cm.lineno + 15) or (cm.lineno + 15)),
                                "invokes_clear_or_pop": calls_clear_or_pop,
                                "is_stub": is_abstract_stub,
                            })
            return callee_method_defs

        for cls in ast.walk(tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            methods = [m for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if len(methods) < 2:
                continue

            # Map field_name -> {"clear": [(method, line)], "abort_only": [(method, line)]}
            by_field: dict[str, dict[str, list[tuple[str, int]]]] = {}
            method_By_name = {m.name: m for m in methods}

            def _method_field_ops(m: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, set[tuple[str, int]]]:
                aliases: dict[str, str] = {}
                for node in ast.walk(m):
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        vname = node.targets[0].id
                        val = node.value
                        if isinstance(val, ast.Attribute) and not val.attr.startswith("__"):
                            aliases[vname] = val.attr
                        elif (
                            isinstance(val, ast.Call)
                            and isinstance(val.func, ast.Name)
                            and val.func.id == "getattr"
                            and len(val.args) >= 2
                            and isinstance(val.args[1], ast.Constant)
                            and isinstance(val.args[1].value, str)
                        ):
                            aliases[vname] = val.args[1].value
                ops: dict[str, set[tuple[str, int]]] = {}
                for node in ast.walk(m):
                    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                        continue
                    op = node.func.attr
                    if op not in _ABORT_OPS and op not in _CLEAR_OPS:
                        continue
                    recv = node.func.value
                    field = None
                    if isinstance(recv, ast.Name) and recv.id in aliases:
                        field = aliases[recv.id]
                    elif isinstance(recv, ast.Attribute) and recv.attr not in ("self", "cls"):
                        field = recv.attr
                    if field and len(field) >= 4:
                        ops.setdefault(field, set()).add((op, getattr(node, "lineno", m.lineno)))
                return ops

            per_method_ops = {m.name: _method_field_ops(m) for m in methods}

            for m in methods:
                m_ops = per_method_ops[m.name]
                # Include 1-hop `self.<helper>(...)` clear calls so helper delegation is respected.
                helper_clears: set[str] = set()
                for node in ast.walk(m):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "self"
                        and node.func.attr in method_By_name
                    ):
                        for h_field, h_set in per_method_ops.get(node.func.attr, {}).items():
                            if any(op in _CLEAR_OPS for op, _ in h_set):
                                helper_clears.add(h_field)

                for field, op_lines in m_ops.items():
                    has_clear = any(op in _CLEAR_OPS for op, _ in op_lines) or (field in helper_clears)
                    abort_pairs = sorted((ln, op) for op, ln in op_lines if op in _ABORT_OPS)
                    clear_pairs = sorted((ln, op) for op, ln in op_lines if op in _CLEAR_OPS)
                    slot = by_field.setdefault(field, {"clear": [], "abort_only": []})
                    if clear_pairs:
                        slot["clear"].append((m.name, clear_pairs[0][0], clear_pairs[0][1]))
                    if abort_pairs and not has_clear and _CLEANUP_METHOD_RE.search(m.name):
                        slot["abort_only"].append((m.name, abort_pairs[0][0], abort_pairs[0][1]))

            for field, info in by_field.items():
                if not info["clear"] or not info["abort_only"]:
                    continue
                clear_m, clear_ln, clear_op = info["clear"][0]
                for ab_m, ab_ln, ab_op in info["abort_only"]:
                    if changed_lines and not (
                        any(abs(ab_ln - cl) <= 50 for cl in changed_lines)
                        or any(abs(clear_ln - cl) <= 50 for cl in changed_lines)
                    ):
                        continue
                    cdefs_map = _ensure_callee_defs()
                    field_tokens = [tok.lower() for tok in field.split("_") if len(tok) >= 4]
                    pinned_callees: list[dict[str, Any]] = []
                    for op_name in (ab_op, clear_op, "clear"):
                        ranked_cdefs = sorted(
                            cdefs_map.get(op_name, []),
                            key=lambda cd: (
                                int(bool(cd.get("is_stub"))),
                                -sum(1 for ft in field_tokens if ft in cd["class"].lower()),
                                int(cd["class"].lower().startswith("base")),
                                cd["path"],
                            ),
                        )
                        for cd in ranked_cdefs[:1]:
                            clean_cd = {k: v for k, v in cd.items() if k != "is_stub"}
                            if not any(
                                x["path"] == clean_cd["path"] and x["start_line"] == clean_cd["start_line"]
                                for x in pinned_callees
                            ):
                                pinned_callees.append(clean_cd)
                    callee_note = ""
                    ab_defs = [cd for cd in pinned_callees if cd["method"] == ab_op]
                    if ab_defs and not any(cd["invokes_clear_or_pop"] for cd in ab_defs):
                        d0 = ab_defs[0]
                        callee_note = (
                            f" Callee `{d0['qualified_name']}` ({d0['path']}:L{d0['start_line']}-{d0['end_line']}) "
                            "does NOT call clear()/pop() internally!"
                        )
                    findings.append({
                        "kind": "teardown_pairing_asymmetry",
                        "path": path,
                        "class": cls.name,
                        "method": ab_m,
                        "line": ab_ln,
                        "handle_field": field,
                        "paired_clear_peer": f"{cls.name}.{clear_m}:L{clear_ln}",
                        **({"callee_definitions": pinned_callees[:3]} if pinned_callees else {}),
                        "detail": (
                            f"`{cls.name}.{ab_m}` (line {ab_ln}) calls `.{ab_op}()` on `{field}` "
                            f"without calling `.clear()`/`.close()`, whereas `{cls.name}.{clear_m}` (line {clear_ln}) "
                            f"calls `.{clear_op}()` on `{field}`.{callee_note} Inspect the callee definition(s) and "
                            f"verify whether `{field}` leaves entries in manager status/transfer/failure dictionaries "
                            "permanently leaked on abort!"
                        ),
                    })
                    if len(findings) >= max_findings:
                        break
    return findings[:max_findings]


def _detect_exception_resource_leaks(
    tracked_files: set[str],
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 6,
) -> list[dict[str, Any]]:
    """Detect functions that accumulate OS FDs/sockets/handles into a local collection
    (proven by a branch calling `os.close(...)` or `.close()` over that collection),
    yet raise an exception on an earlier/sibling error branch without closing the
    already-accumulated handles in `except`/`finally`.
    """
    findings: list[dict[str, Any]] = []
    mod_to_path = _index_repo_modules(tracked_files)

    def _resolve_mod(mod_name: str) -> str | None:
        if mod_name in mod_to_path:
            return mod_to_path[mod_name]
        parts = mod_name.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            cand = ".".join(parts[:cut])
            if cand in mod_to_path:
                return mod_to_path[cand]
        return None

    # Scan changed Python files plus 1-hop in-repo utility modules imported by changed files
    # (fairly budgeted per changed file so one 5K-line file does not starve sibling files).
    candidate_paths: list[str] = list(changed_py)
    seen_p = set(candidate_paths)
    per_file_imports: list[list[str]] = []
    for path in changed_py[:32]:
        src = read_text(path)
        if not src:
            continue
        try:
            ptree = ast.parse(src)
        except SyntaxError:
            continue
        f_imps: list[str] = []
        for imp_mod in _extract_all_imports_in_tree(ptree, _path_to_module(path)):
            imp_p = _resolve_mod(imp_mod)
            if imp_p and imp_p not in seen_p and imp_p not in f_imps:
                f_imps.append(imp_p)
        if f_imps:
            per_file_imports.append(f_imps)
    max_imp_depth = max((len(x) for x in per_file_imports), default=0)
    for d_idx in range(max_imp_depth):
        for f_imps in per_file_imports:
            if d_idx < len(f_imps) and f_imps[d_idx] not in seen_p and len(candidate_paths) < len(changed_py) + 48:
                seen_p.add(f_imps[d_idx])
                candidate_paths.append(f_imps[d_idx])

    def _closes_container(stmts: list[ast.stmt], cname: str) -> list[int]:
        close_lines: list[int] = []
        for st in stmts:
            for node in ast.walk(st):
                if not isinstance(node, ast.For):
                    continue
                touches_c = any(isinstance(sub, ast.Name) and sub.id == cname for sub in ast.walk(node.iter))
                if not touches_c:
                    continue
                has_close = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr == "close"
                    for c in ast.walk(node)
                )
                if has_close:
                    close_lines.append(getattr(node, "lineno", 1))
        return close_lines

    for path in candidate_paths:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue

        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # 1. Identify local dict/list/set variables initialized in `fn`.
            local_containers: dict[str, int] = {}
            for st in fn.body:
                if isinstance(st, (ast.Assign, ast.AnnAssign)):
                    target = st.targets[0] if isinstance(st, ast.Assign) and len(st.targets) == 1 else getattr(st, "target", None)
                    val = st.value
                    if isinstance(target, ast.Name) and isinstance(val, (ast.Dict, ast.List, ast.Set, ast.Call)):
                        if isinstance(val, ast.Call):
                            fn_id = val.func.id if isinstance(val.func, ast.Name) else ""
                            if fn_id not in ("dict", "list", "set"):
                                continue
                        local_containers[target.id] = getattr(st, "lineno", fn.lineno)
            if not local_containers:
                continue

            for cname, init_ln in local_containers.items():
                all_closes = _closes_container(fn.body, cname)
                if not all_closes:
                    continue
                # Check if any `try ... finally` or `try ... except` at function level closes `cname`.
                guarded_by_finally_or_except = False
                for st in ast.walk(fn):
                    if isinstance(st, ast.Try):
                        if _closes_container(st.finalbody, cname):
                            guarded_by_finally_or_except = True
                            break
                        if any(_closes_container(h.body, cname) for h in st.handlers):
                            guarded_by_finally_or_except = True
                            break
                if guarded_by_finally_or_except:
                    continue

                # Find earliest population line (subscript assign / append / add, including inside nested helper threads).
                pop_lines = [
                    getattr(sub, "lineno", init_ln)
                    for sub in ast.walk(fn)
                    if (
                        isinstance(sub, ast.Assign)
                        and any(
                            isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == cname
                            for t in sub.targets
                        )
                    )
                    or (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr in ("append", "add", "extend", "update")
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == cname
                    )
                ]
                if not pop_lines:
                    continue
                first_pop_ln = min(pop_lines)

                # Find `if ...: raise ...` blocks that do NOT close `cname` before raising!
                for st in ast.walk(fn):
                    if not isinstance(st, ast.If):
                        continue
                    has_direct_raise = any(isinstance(b, ast.Raise) for b in st.body)
                    if not has_direct_raise:
                        continue
                    if _closes_container(st.body, cname):
                        continue
                    r_ln = getattr(st, "lineno", fn.lineno)
                    if r_ln <= first_pop_ln:
                        continue
                    findings.append({
                        "kind": "exception_resource_leaks",
                        "path": path,
                        "function": fn.name,
                        "line": r_ln,
                        "container": cname,
                        "close_peer_line": all_closes[0],
                        "detail": (
                            f"`{fn.name}` (line {r_ln}) raises an exception after accumulating OS handles/FDs "
                            f"in `{cname}` without closing `{cname}` (unlike line {all_closes[0]}, which explicitly "
                            f"closes `{cname}` elements; `finally` does not close `{cname}`) — if callers catch "
                            "the exception and fall back, leaked FDs/handles remain open permanently!"
                        ),
                    })
                    break
            if len(findings) >= max_findings:
                break
    return findings[:max_findings]


_SUCCESS_TOKEN_RE = re.compile(r"(?:^|_)(?:success|succeeded|done|complete|completed|ok|ready)$", re.IGNORECASE)
_INFLIGHT_TOKEN_RE = re.compile(
    r"(?:outstanding|inflight|in_flight|pending_chunks|pending_transfers|active_transfers|unfinished|undrained)",
    re.IGNORECASE,
)


def _detect_swallowed_error_on_bool_restore(
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 6,
) -> list[dict[str, Any]]:
    """Detect two-phase boolean state-transition functions that return ``False`` on
    phase-1 teardown/revoke failure, mutate state (e.g. revoke/evict/advance generation),
    and then catch/log phase-2 restore/rebind errors without returning ``False`` or raising,
    falling through to ``return True`` with the resource left in a half-torn-down state.
    """
    findings: list[dict[str, Any]] = []

    def _has_exit(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            for sub in ast.walk(st):
                if isinstance(sub, (ast.Return, ast.Raise)):
                    return True
        return False

    def _has_error_log(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            for sub in ast.walk(st):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in ("error", "exception", "warning", "critical")
                ):
                    return True
        return False

    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        diff_text = read_diff(path)
        changed_lines = _extract_changed_line_numbers(diff_text) if diff_text else set()

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            f_start = int(node.lineno)
            f_end = int(getattr(node, "end_lineno", f_start + 80) or (f_start + 80))
            if changed_lines and not any(f_start - 10 <= cl <= f_end + 10 for cl in changed_lines):
                continue

            false_lines: list[int] = []
            true_lines: list[int] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, bool):
                    if sub.value.value is False:
                        false_lines.append(int(getattr(sub, "lineno", f_start)))
                    elif sub.value.value is True:
                        true_lines.append(int(getattr(sub, "lineno", f_end)))
            if not false_lines or not true_lines:
                continue
            early_false = min(false_lines)
            final_true = max(true_lines)
            if final_true <= early_false:
                continue

            has_mid_mutation = False
            for sub in ast.walk(node):
                ln = int(getattr(sub, "lineno", 0) or 0)
                if not (early_false < ln < final_true):
                    continue
                if isinstance(sub, ast.AugAssign) or (
                    isinstance(sub, ast.Assign)
                    and any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in sub.targets)
                ):
                    has_mid_mutation = True
                    break
            if not has_mid_mutation:
                continue

            swallowed_line: int | None = None
            for sub in ast.walk(node):
                ln = int(getattr(sub, "lineno", 0) or 0)
                if not (early_false < ln < final_true):
                    continue
                if isinstance(sub, ast.Try):
                    for h in sub.handlers:
                        if h.body and not _has_exit(h.body) and _has_error_log(h.body):
                            swallowed_line = int(getattr(h, "lineno", ln))
                            break
                    if swallowed_line is None and sub.orelse:
                        for st in sub.orelse:
                            if isinstance(st, ast.If) and not _has_exit(st.body) and _has_error_log(st.body):
                                swallowed_line = int(getattr(st, "lineno", ln))
                                break
                elif isinstance(sub, ast.If) and not _has_exit(sub.body) and not sub.orelse and _has_error_log(sub.body):
                    test_src = ast.unparse(sub.test) if hasattr(ast, "unparse") else ""
                    if any(op in test_src for op in ("not in", "!=", "< 0", "rc", "ret", "err")):
                        swallowed_line = ln
                if swallowed_line is not None:
                    break

            if swallowed_line is not None:
                findings.append({
                    "kind": "swallowed_error_on_bool_restore",
                    "path": path,
                    "function": node.name,
                    "line": swallowed_line,
                    "early_false_line": early_false,
                    "return_true_line": final_true,
                    "detail": (
                        f"`{node.name}` ({path}:L{f_start}-{f_end}) returns `False` on phase-1 failure "
                        f"(L{early_false}), mutates state, then logs phase-2 restore/re-register failure at "
                        f"L{swallowed_line} WITHOUT returning `False` or raising — falling through to "
                        f"`return True` at L{final_true}! Check whether callers treat `True` as safely "
                        "restored and put unregistered/broken buffers back into active reuse."
                    ),
                })
                if len(findings) >= max_findings:
                    break
    return findings[:max_findings]


def _detect_asymmetric_inflight_drain(
    read_text,
    read_diff,
    changed_py: list[str],
    *,
    max_findings: int = 6,
) -> list[dict[str, Any]]:
    """Detect status-polling functions that hold completion while an in-flight/outstanding
    counter is non-zero ONLY when ``status == Success``, while letting sibling failure/abort
    terminal statuses return immediately without draining in-flight DMA/background transfers.
    """
    findings: list[dict[str, Any]] = []

    for path in changed_py:
        if len(findings) >= max_findings:
            break
        src = read_text(path)
        if not src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        diff_text = read_diff(path)
        changed_lines = _extract_changed_line_numbers(diff_text) if diff_text else set()
        # Include all methods belonging to any ClassDef modified by the PR diff (e.g. modifying
        # `clear()` on a sender class directly interacts with its sibling `poll()` drain logic).
        modified_class_spans: list[tuple[int, int]] = []
        if changed_lines:
            for cls_node in ast.walk(tree):
                if isinstance(cls_node, ast.ClassDef):
                    cs = int(cls_node.lineno)
                    ce = int(getattr(cls_node, "end_lineno", cs) or cs)
                    if any(cs <= cl <= ce for cl in changed_lines):
                        modified_class_spans.append((cs, ce))

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            f_start = int(node.lineno)
            f_end = int(getattr(node, "end_lineno", f_start + 80) or (f_start + 80))
            if changed_lines and not (
                any(f_start - 100 <= cl <= f_end + 100 for cl in changed_lines)
                or any(cs <= f_start <= ce for cs, ce in modified_class_spans)
            ):
                continue

            for sub in ast.walk(node):
                if not isinstance(sub, ast.If) or not isinstance(sub.test, ast.BoolOp) or not isinstance(sub.test.op, ast.And):
                    continue
                if not any(isinstance(st, ast.Return) for st in sub.body):
                    continue
                status_var: str | None = None
                success_tok: str | None = None
                inflight_tok: str | None = None
                for term in sub.test.values:
                    if (
                        isinstance(term, ast.Compare)
                        and len(term.ops) == 1
                        and isinstance(term.ops[0], ast.Eq)
                        and isinstance(term.left, ast.Name)
                    ):
                        rhs = term.comparators[0]
                        rhs_name = (
                            rhs.attr if isinstance(rhs, ast.Attribute)
                            else (rhs.id if isinstance(rhs, ast.Name) else (str(rhs.value) if isinstance(rhs, ast.Constant) else ""))
                        )
                        if rhs_name and _SUCCESS_TOKEN_RE.search(rhs_name):
                            status_var = term.left.id
                            success_tok = rhs_name
                    for inner in ast.walk(term):
                        nm = inner.attr if isinstance(inner, ast.Attribute) else (inner.id if isinstance(inner, ast.Name) else "")
                        if nm and _INFLIGHT_TOKEN_RE.search(nm):
                            inflight_tok = nm
                            break
                if not (status_var and success_tok and inflight_tok):
                    continue
                guard_ln = int(getattr(sub, "lineno", f_start))
                returns_raw_status = False
                other_inflight_guard = False
                for other in ast.walk(node):
                    o_ln = int(getattr(other, "lineno", 0) or 0)
                    if o_ln <= guard_ln:
                        continue
                    if isinstance(other, ast.Return) and isinstance(other.value, ast.Name) and other.value.id == status_var:
                        returns_raw_status = True
                    if isinstance(other, ast.If) and other is not sub:
                        for inner in ast.walk(other.test):
                            nm = inner.attr if isinstance(inner, ast.Attribute) else (inner.id if isinstance(inner, ast.Name) else "")
                            if nm and _INFLIGHT_TOKEN_RE.search(nm):
                                other_inflight_guard = True
                if returns_raw_status and not other_inflight_guard:
                    findings.append({
                        "kind": "asymmetric_inflight_drain",
                        "path": path,
                        "function": node.name,
                        "line": guard_ln,
                        "status_variable": status_var,
                        "inflight_counter": inflight_tok,
                        "detail": (
                            f"`{node.name}` ({path}:L{guard_ln}) holds completion while `{inflight_tok}` is "
                            f"in flight ONLY when `{status_var} == {success_tok}`, then returns `{status_var}` "
                            "directly on failure/timeout/abort! Check whether callers immediately release/reuse "
                            "source or destination memory buffers on `Failed` while background RDMA/DMA/worker "
                            "transfers are still reading or writing them."
                        ),
                    })
                    break
            if len(findings) >= max_findings:
                break
    return findings[:max_findings]


def extract_pr_static_facts(repo, comparison, changed_paths: list[str]) -> dict[str, Any]:
    """Extract deterministic AST static program facts for a PR diff (zero LLM cost)."""
    changed_py = [p for p in changed_paths if p.endswith(".py")][:64]
    if not changed_py:
        return {}

    tracked = set(getattr(repo, "files", ()) or ())

    def _read_text(path: str) -> str:
        try:
            if hasattr(repo, "_source_text"):
                return repo._source_text(path)
            if hasattr(repo, "read_text"):
                return repo.read_text(path)
            res = repo.read_file(path, start=1, end=5000)
            if isinstance(res, dict) and isinstance(res.get("lines"), list):
                return "\n".join(str(ln.get("text", "")) if isinstance(ln, dict) else str(ln) for ln in res["lines"])
        except Exception:
            return ""
        return ""

    def _read_diff(path: str) -> str:
        if comparison is None:
            return ""
        try:
            all_lines: list[str] = []
            offset = 0
            for _ in range(48):  # up to 2,880 diff lines per file so deep hunks in 5K-line files are covered
                ch = comparison.read_change(path, offset=offset)
                if not isinstance(ch, dict):
                    break
                if isinstance(ch.get("diff"), str):
                    return ch["diff"]
                lines = ch.get("lines")
                if isinstance(lines, list):
                    all_lines.extend(str(x) for x in lines)
                nxt = ch.get("next_offset")
                if not isinstance(nxt, int) or nxt <= offset:
                    break
                offset = nxt
            return "\n".join(all_lines)
        except Exception:
            return ""

    import_cycles = _detect_import_cycles(_read_text, tracked, changed_py)
    attr_splits = _detect_attribute_type_splits(_read_text, _read_diff, changed_py)
    triton_hazards = _detect_triton_kernel_hazards(_read_text, changed_py)
    ctx_hazards = _detect_context_guard_hazards(_read_text, _read_diff, changed_py)
    coll_hazards = _detect_collective_asymmetry_hazards(_read_text, _read_diff, changed_py)
    attr_consumers = _detect_changed_attribute_consumers(repo, tracked, _read_text, _read_diff, changed_py)
    lock_asymmetry = _detect_thread_lock_asymmetry(tracked, _read_text, _read_diff, changed_py)
    teardown_asymmetry = _detect_teardown_pairing_asymmetry(tracked, _read_text, _read_diff, changed_py)
    resource_leaks = _detect_exception_resource_leaks(tracked, _read_text, _read_diff, changed_py)
    swallowed_restore = _detect_swallowed_error_on_bool_restore(_read_text, _read_diff, changed_py)
    asymmetric_drain = _detect_asymmetric_inflight_drain(_read_text, _read_diff, changed_py)

    facts: dict[str, Any] = {}
    if import_cycles:
        facts["import_cycles"] = import_cycles
    if attr_splits:
        facts["attribute_type_splits"] = attr_splits
    if triton_hazards:
        facts["triton_kernel_hazards"] = triton_hazards
    if ctx_hazards:
        facts["context_guard_hazards"] = ctx_hazards
    if coll_hazards:
        facts["collective_asymmetry_hazards"] = coll_hazards
    if attr_consumers:
        facts["changed_attribute_consumers"] = attr_consumers
    if lock_asymmetry:
        facts["thread_lock_asymmetry"] = lock_asymmetry
    if teardown_asymmetry:
        facts["teardown_pairing_asymmetry"] = teardown_asymmetry
    if resource_leaks:
        facts["exception_resource_leaks"] = resource_leaks
    if swallowed_restore:
        facts["swallowed_error_on_bool_restore"] = swallowed_restore
    if asymmetric_drain:
        facts["asymmetric_inflight_drain"] = asymmetric_drain
    return facts
