"""Locate SGLang in the selected snapshot without importing an installed engine."""
from __future__ import annotations

from pathlib import Path


def sglang_source_root(repo: Path) -> Path | None:
    roots = [root for root in (repo / "python", repo)
             if (root / "sglang" / "srt").is_dir() and (root / "sglang/__init__.py").is_file()]
    if len(roots) > 1:
        raise ValueError("Ambiguous SGLang runtime layout")
    if not roots:
        return None
    root = roots[0]
    for path in (root / "sglang/__init__.py", root / "sglang/srt"):
        path.resolve().relative_to(repo.resolve())
    return root


def activate_sglang(root: str):
    """Run inside each fresh phase. Refuse a preloaded or shadowed runtime."""
    import importlib.util
    import sys

    sys.path.insert(0, root)
    spec = importlib.util.find_spec("sglang")
    if not spec or not spec.origin or Path(spec.origin).resolve() != Path(root, "sglang/__init__.py").resolve():
        raise ImportError("SGLang did not resolve to the selected snapshot")
