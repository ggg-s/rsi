"""Ensure build-time-generated platform modules exist in a VCS-export run.

Some platform packages generate a small attribute module at build/install
time (e.g. ``vllm_ascend/_build_info.py`` written by ``setup.py:gen_build_info``).
A clean ``git archive`` export or a read-only source overlay does not contain
that file, even though the installed wheel does.  Importing the platform patch
entry then fails before any mock layer can help.

This module implements one structural rule (version-adaptive, no function
names hardcoded beyond the package contract):

    If a package declares a build-generated attribute module and that module
    cannot be found on sys.path, synthesize an in-memory stand-in from the
    same declarative SOC -> device mapping the platform build uses; if the
    real module exists, do nothing.

Nothing is written to disk and no existing module is overwritten.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

# Mirrors vllm-ascend setup.py:gen_build_info (declarative, version-driven).
_SOC_TO_DEVICE = {
    "910b": "A2",
    "910c": "A3",
    "310p": "_310P",
    "ascend910b1": "A2",
    "ascend910b2": "A2",
    "ascend910b2c": "A2",
    "ascend910b3": "A2",
    "ascend910b4": "A2",
    "ascend910b4-1": "A2",
    "ascend910_9391": "A3",
    "ascend910_9381": "A3",
    "ascend910_9372": "A3",
    "ascend910_9392": "A3",
    "ascend910_9382": "A3",
    "ascend910_9362": "A3",
    "ascend910_9363": "A3",
    "ascend310p1": "_310P",
    "ascend310p3": "_310P",
    "ascend310p5": "_310P",
    "ascend310p7": "_310P",
    "ascend310p3vir01": "_310P",
    "ascend310p3vir02": "_310P",
    "ascend310p3vir04": "_310P",
    "ascend310p3vir08": "_310P",
}

# package -> {generated module name: file that a real build would create}
_GENERATED = {
    "vllm_ascend": {"_build_info": "_build_info.py"},
}


def _device_type(soc_version: str) -> str:
    soc = soc_version.lower()
    if "ascend950" in soc:
        return "A5"
    if soc in _SOC_TO_DEVICE:
        return _SOC_TO_DEVICE[soc]
    if soc.startswith("ascend910_93"):
        return "A3"
    if soc.startswith("ascend310p"):
        return "_310P"
    return "A2"


def _module_file_present(pkg: str, filename: str) -> bool:
    """True if a real generated file exists in an existing package dir (without executing pkg.__init__)."""
    existing_pkg = sys.modules.get(pkg)
    if existing_pkg is not None:
        root = os.path.dirname(getattr(existing_pkg, "__file__", "") or "")
        if root and os.path.exists(os.path.join(root, filename)):
            return True
    try:
        spec = importlib.util.find_spec(pkg)
        for loc in (getattr(spec, "submodule_search_locations", None) or ()):
            if loc and os.path.exists(os.path.join(loc, filename)):
                return True
    except Exception:
        pass
    for entry in sys.path:
        if entry and os.path.exists(os.path.join(entry, pkg, filename)):
            return True
    return False


def ensure_build_generated_modules() -> list[str]:
    """Synthesize missing build-generated modules; return the names created.

    Must be called before importing the platform package for the first time.
    """
    created: list[str] = []
    soc_version = os.environ.get("SOC_VERSION", "Ascend910B1")
    for pkg, modules in _GENERATED.items():
        for name, filename in modules.items():
            full = f"{pkg}.{name}"
            existing = sys.modules.get(full)
            if existing is not None and getattr(existing, "__device_type__", None):
                continue
            if _module_file_present(pkg, filename):
                continue
            stub = types.ModuleType(full)
            stub.__device_type__ = _device_type(soc_version)
            stub.__soc_version__ = soc_version
            stub.__generated_by_mock__ = True
            sys.modules[full] = stub
            parent = sys.modules.get(pkg)
            if parent is not None:
                setattr(parent, name, stub)
            created.append(full)
    return created
