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


def _detect_changed_attribute_consumers(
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

            for attr, (def_method, def_line, derived) in changed_defs.items():
                tracked_attrs = {attr} | derived
                consumers: list[dict[str, Any]] = []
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
                    if not use_lines:
                        continue
                    has_io = bool(_DATA_MOVEMENT_RE.search(m.name))
                    consumers.append({
                        "method": m.name,
                        "start_line": getattr(m, "lineno", 0),
                        "end_line": getattr(m, "end_lineno", getattr(m, "lineno", 0)),
                        "use_lines": use_lines[:4],
                        "_priority": 0 if has_io else 1,
                    })
                if not consumers:
                    continue
                consumers.sort(key=lambda c: (c["_priority"], c["start_line"]))
                top_consumers = [{k: v for k, v in c.items() if k != "_priority"} for c in consumers[:6]]
                summary = ", ".join(
                    f"{c['method']}(L{c['start_line']}-{c['end_line']})" for c in top_consumers
                )
                findings.append({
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
                        f"`self.{attr}` (or derived attrs): {summary}. Read these untouched methods "
                        f"and any underlying C++/CUDA/Triton/helper calls they invoke to verify "
                        f"that buffer shapes, strides, page sizes, index divisors, and types still match."
                    ),
                })
                if len(findings) >= max_findings:
                    break
            if len(findings) >= max_findings:
                break
    return findings


def extract_pr_static_facts(repo, comparison, changed_paths: list[str]) -> dict[str, Any]:
    """Extract deterministic AST static program facts for a PR diff (zero LLM cost)."""
    changed_py = [p for p in changed_paths if p.endswith(".py")][:40]
    if not changed_py:
        return {}

    tracked = set(getattr(repo, "files", ()) or ())

    def _read_text(path: str) -> str:
        try:
            if hasattr(repo, "_source_text"):
                return repo._source_text(path)
            if hasattr(repo, "read_text"):
                return repo.read_text(path)
            res = repo.read_file(path, start=1, end=4000)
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
            for _ in range(12):  # up to 720 diff lines per file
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
    attr_consumers = _detect_changed_attribute_consumers(_read_text, _read_diff, changed_py)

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
    return facts
