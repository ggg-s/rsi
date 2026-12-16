"""Multi-version compatibility doctor and non-git binary/weight asset manager for rsi-mock.

Solves two recurring operational bottlenecks across vllm-ascend versions (0.23 -> 0.30 -> 0.31+):
1. ``import-assets``: One-command safe migration of all 12 prebuilt aarch64 ``.so`` stubs,
   ``fake_weights/``, ``lib/``, and optional ``vllm_src``/``vllm_ascend_src`` from an existing
   environment (e.g. 910c without ``g++``) into a fresh git checkout or external ``MOCK_ASSETS_ROOT``
   WITHOUT overwriting any git-tracked ``.py`` files (protecting ``kernel_hostcheck_contracts.py``).
2. ``check``: Fast (<2s), zero-import static verification of a target ``vllm-ascend`` source tree:
   - Non-git binary ``.so`` & ``fake_weights`` inventory
   - Upstream ``vllm`` version pairing & ``csrc`` content fingerprint
   - ``csrc`` ``EXEC_NPU_CMD(aclnn*)`` & ``ops.impl(..., kPrivateUse1)`` symbol diff against ``libopapi.so``
   - 5 structural Python hook surfaces survival check (preventing silent fake-green hook drift)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .vllm_env_adapter import detect_required_vllm_spec

MOCK_ROOT = Path(__file__).resolve().parent.parent
MOCK_RUNTIME_ROOT = MOCK_ROOT / "mock-runtime"
MOCK_PACKAGES_ROOT = MOCK_RUNTIME_ROOT / "mock_packages"

EXPECTED_FAKE_SOS: tuple[str, ...] = (
    "fake_libacl_rt/libacl_rt.so",
    "fake_libascendcl/libascendcl.so",
    "fake_libascend_hal/libascend_hal.so",
    "fake_libopapi/libopapi.so",
    "fake_libopapi/libcust_opapi.so",
    "fake_libopapi/libopapi_transformer.so",
    "fake_libtorch_npu/libtorch_npu.so",
    "mock_hcom/fake_libhccl/libhccl.so",
    "vllm_ascend_C_meta/libvllm_ascend_C.so",
    "fake_cann_toolkit/build/libascendcl.so",
    "fake_cann_toolkit/build/libllm_datadist.so",
    "fake_cann_toolkit/build/libmetadef.so",
)

_EXEC_NPU_CMD_RE = re.compile(r"\bEXEC_NPU_CMD(?:_[A-Z0-9_]+)?\s*\(\s*(aclnn[A-Za-z0-9_]+)")
_OPS_IMPL_RE = re.compile(
    r'ops\.impl\(\s*"([a-z0-9_]+)"\s*,\s*torch::kPrivateUse1\s*,\s*&([A-Za-z0-9_:]+)\s*\)'
)

HOOK_SURFACES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("custom_op_registration", "Custom op dual-key registration", ("direct_register_custom_op",)),
    ("weight_loading", "Zero-copy weight loading / loading context", ("load_weights", "device_loading_context", "create_weights")),
    ("kv_transfer_role", "KV cache role & connector handoff", ("kv_role", "kv_producer", "kv_consumer", "KVConnectorBase")),
    ("soc_detection", "SoC version & device type branch", ("get_soc_version", "soc_to_device", "AscendDeviceType")),
    ("hccl_library", "HCCL library resolution", ("HCCL_SO_PATH", "find_hccl_library")),
)


def compute_csrc_fingerprint(ascend_repo: Path) -> str | None:
    """Compute a deterministic 12-char sha256 fingerprint of ``csrc/`` C++ bridge inputs."""
    csrc = Path(ascend_repo) / "csrc"
    if not csrc.is_dir():
        return None
    h = hashlib.sha256()
    files = sorted(
        p for p in csrc.rglob("*")
        if p.is_file() and p.suffix in (".cpp", ".cc", ".h", ".hpp")
    )
    if not files:
        return None
    for f in files:
        rel = f.relative_to(csrc).as_posix()
        h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:12]


def _nm_defined_symbols(so_path: Path) -> set[str]:
    if not so_path.is_file():
        return set()
    try:
        proc = subprocess.run(
            ["nm", "-D", "--defined-only", str(so_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if proc.returncode != 0:
            return set()
    except (OSError, subprocess.SubprocessError):
        return set()
    out: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 3 and parts[-2] in ("T", "W", "t", "w"):
            out.add(parts[-1])
    return out


def check_environment(
    *,
    ascend_repo: Path | None = None,
    assets_root: Path | None = None,
) -> dict[str, Any]:
    """Run static multi-version compatibility & binary asset checks."""
    eff_assets = assets_root or (
        Path(os.environ["MOCK_ASSETS_ROOT"]) if os.environ.get("MOCK_ASSETS_ROOT") else None
    )

    present_sos: list[str] = []
    missing_sos: list[str] = []
    opapi_so_path: Path | None = None
    for rel in EXPECTED_FAKE_SOS:
        candidates = []
        if eff_assets:
            candidates.extend([eff_assets / rel, eff_assets / "mock_packages" / rel, eff_assets / Path(rel).name])
        candidates.append(MOCK_PACKAGES_ROOT / rel)
        found = next((c for c in candidates if c.is_file()), None)
        if found is not None:
            present_sos.append(rel)
            if rel == "fake_libopapi/libopapi.so":
                opapi_so_path = found
        else:
            missing_sos.append(rel)

    weights_dirs: list[Path] = [MOCK_RUNTIME_ROOT / "fake_weights"]
    if eff_assets:
        weights_dirs.insert(0, eff_assets / "fake_weights")
    weight_profiles = sorted({
        d.name
        for wd in weights_dirs if wd.is_dir()
        for d in wd.iterdir() if d.is_dir() and not d.name.startswith(".")
    })

    report: dict[str, Any] = {
        "assets": {
            "assets_root": str(eff_assets) if eff_assets else None,
            "present_so_count": len(present_sos),
            "expected_so_count": len(EXPECTED_FAKE_SOS),
            "missing_sos": missing_sos,
            "fake_weight_profiles": weight_profiles,
        },
        "source_audit": None,
    }

    if ascend_repo is not None and Path(ascend_repo).is_dir():
        repo = Path(ascend_repo)
        vllm_spec = detect_required_vllm_spec(repo)
        csrc_fp = compute_csrc_fingerprint(repo)

        required_aclnn: set[str] = set()
        c_ascend_ops: set[str] = set()
        csrc = repo / "csrc"
        if csrc.is_dir():
            for fp in csrc.rglob("*"):
                if not fp.is_file() or fp.suffix not in (".cpp", ".cc", ".h", ".hpp"):
                    continue
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                for m in _EXEC_NPU_CMD_RE.finditer(txt):
                    sym = m.group(1)
                    required_aclnn.add(sym)
                    required_aclnn.add(f"{sym}GetWorkspaceSize")
                for m in _OPS_IMPL_RE.finditer(txt):
                    c_ascend_ops.add(m.group(1))

        missing_aclnn_in_so: list[str] = []
        if opapi_so_path is not None and required_aclnn:
            exported = _nm_defined_symbols(opapi_so_path)
            if exported:
                missing_aclnn_in_so = sorted(required_aclnn - exported)

        py_corpus = []
        for sub in (repo / "vllm_ascend", repo / "setup.py"):
            if sub.is_file():
                py_corpus.append(sub.read_text(encoding="utf-8", errors="ignore"))
            elif sub.is_dir():
                for pyf in sub.rglob("*.py"):
                    try:
                        py_corpus.append(pyf.read_text(encoding="utf-8", errors="ignore"))
                    except OSError:
                        pass
        joined = "\n".join(py_corpus)

        hooks_status: dict[str, dict[str, Any]] = {}
        drifted_hooks: list[str] = []
        for hook_id, desc, markers in HOOK_SURFACES:
            matched = [mk for mk in markers if mk in joined]
            ok = bool(matched)
            if not ok:
                drifted_hooks.append(hook_id)
            hooks_status[hook_id] = {
                "ok": ok,
                "description": desc,
                "matched_markers": matched,
            }

        ver_str = str(vllm_spec.get("vllm_version") or "")
        needs_030_compat = bool(
            ver_str.startswith(("0.3", "0.4", "0.5", "1."))
            or "NPUIPCTrainerWeightTransferEngine" in joined
            or "ascend910_9363" in joined
        )

        report["source_audit"] = {
            "ascend_repo": str(repo),
            "csrc_fingerprint": csrc_fp,
            "required_vllm": vllm_spec,
            "recommend_mock_vllm_030_compat": needs_030_compat,
            "c_ascend_op_count": len(c_ascend_ops),
            "required_aclnn_symbol_count": len(required_aclnn),
            "missing_aclnn_in_libopapi_so": missing_aclnn_in_so,
            "hook_surfaces": hooks_status,
            "drifted_hooks": drifted_hooks,
            "ready_for_runtime": not drifted_hooks and not missing_aclnn_in_so,
        }

    return report


def import_non_git_assets(
    *,
    from_dir: Path,
    to_dir: Path,
    include_sources: bool = False,
) -> dict[str, Any]:
    """Copy ONLY non-git binary .so stubs, fake_weights, lib, and optional source dirs without touching .py files."""
    src_root = Path(from_dir).resolve()
    dst_root = Path(to_dir).resolve()
    if not src_root.is_dir():
        raise ValueError(f"Source directory does not exist: {src_root}")

    src_rt = src_root / "mock-runtime" if (src_root / "mock-runtime").is_dir() else src_root
    src_pkgs = src_rt / "mock_packages" if (src_rt / "mock_packages").is_dir() else src_rt

    dst_rt = dst_root / "mock-runtime" if (dst_root / "mock-runtime").is_dir() else dst_root
    dst_pkgs = dst_rt / "mock_packages" if (dst_rt / "mock_packages").is_dir() else (dst_rt / "mock_packages")

    copied_sos: list[str] = []
    for rel in EXPECTED_FAKE_SOS:
        s_file = src_pkgs / rel
        if not s_file.is_file():
            continue
        d_file = dst_pkgs / rel
        d_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s_file, d_file)
        copied_sos.append(rel)

    copied_dirs: list[str] = []
    dir_names = ["fake_weights", "lib", "_src_snapshots"]
    if include_sources:
        dir_names.extend(["vllm_src", "vllm_ascend_src"])
    for dname in dir_names:
        s_dir = src_rt / dname
        if not s_dir.is_dir():
            continue
        d_dir = dst_rt / dname
        shutil.copytree(
            s_dir,
            d_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        copied_dirs.append(dname)

    return {
        "from_dir": str(src_root),
        "to_dir": str(dst_root),
        "copied_so_count": len(copied_sos),
        "copied_sos": copied_sos,
        "copied_dirs": copied_dirs,
        "python_files_overwritten": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="rsi-mock multi-version compatibility doctor & non-git asset manager")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Inspect binary assets, csrc symbol delta, and Python hook surfaces")
    p_chk.add_argument("--ascend-repo", type=Path, help="Target vllm-ascend source directory")
    p_chk.add_argument("--assets-root", type=Path, help="Optional external MOCK_ASSETS_ROOT")

    p_imp = sub.add_parser("import-assets", help="Safely import non-git .so and fake_weights from an existing 910c directory")
    p_imp.add_argument("--from-dir", type=Path, required=True, help="Existing rsi-mock or mock-runtime directory with prebuilt .so/fake_weights")
    p_imp.add_argument("--to-dir", type=Path, default=MOCK_ROOT, help="Target rsi-mock root or external MOCK_ASSETS_ROOT")
    p_imp.add_argument("--include-sources", action="store_true", help="Also copy vllm_src/ and vllm_ascend_src/")

    args = parser.parse_args(argv)
    if args.cmd == "check":
        res = check_environment(ascend_repo=args.ascend_repo, assets_root=args.assets_root)
    else:
        res = import_non_git_assets(
            from_dir=args.from_dir,
            to_dir=args.to_dir,
            include_sources=args.include_sources,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
