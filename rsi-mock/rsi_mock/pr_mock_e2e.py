"""Execute one isolated probe on a working copy and return its observed evidence."""
from __future__ import annotations

import argparse
import json
import ntpath
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rsi_mock.sglang_env_adapter import sglang_source_root

MOCK_ROOT = Path(__file__).resolve().parent.parent


def _extended_windows_path(path: str) -> str:
    """Keep the absolute snapshot root usable for descendants beyond MAX_PATH."""
    path = ntpath.normpath(path)
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    if not ntpath.splitdrive(path)[0] or not ntpath.isabs(path):
        raise ValueError("An absolute Windows snapshot path is required")
    return "\\\\?\\" + path


def snapshot_path(root: Path) -> Path:
    return Path(_extended_windows_path(str(root.absolute()))) if os.name == "nt" else root


def _activate_runtime(repo):
    root = sglang_source_root(repo)
    if root is None:
        return ""
    return f"from rsi_mock.sglang_env_adapter import activate_sglang\nactivate_sglang({str(root)!r})"


def _run_e2e_phase(
    *,
    pr_repo: Path,
    case_script: Path,
    phase_label: str,
    mock_runtime_pkgs: Path,
    mock_hardening_root: Path,
    vllm_src: Path | None,
    result_file: Path,
    target_entry: str | None = None,
) -> dict:
    """Execute `case_script` in a clean subprocess booted with full rsi-mock + real vllm + full PR repo."""
    bootstrap_code = f"""
import json, site, sys
sys.path.insert(0, {str(mock_runtime_pkgs)!r})
sys.path.insert(1, {str(mock_hardening_root)!r})
sys.path.insert(2, {str(pr_repo)!r})
if {vllm_src is not None!r} and {str(vllm_src)!r} not in sys.path:
    sys.path.insert(3, {str(vllm_src)!r})
if {str(MOCK_ROOT)!r} not in sys.path:
    sys.path.append({str(MOCK_ROOT)!r})
for _sp in site.getsitepackages():
    if _sp not in sys.path:
        sys.path.append(_sp)

{_activate_runtime(pr_repo)}
from mock_bootstrap import bootstrap
bootstrap.install()
from hardening import attach, install as install_hardening, spi
attach.attach_mock()
install_hardening()

# Remove any placeholder vllm_ascend stub (preserving _build_info) so real PR repo modules load cleanly
_saved_bi = sys.modules.get("vllm_ascend._build_info")
for _k in list(sys.modules):
    if _k == "vllm_ascend" or (_k.startswith("vllm_ascend.") and getattr(sys.modules[_k], "__file__", None) is None and _k != "vllm_ascend._build_info"):
        del sys.modules[_k]
if {vllm_src is not None!r} and _saved_bi is not None:
    import vllm_ascend as _va_real
    sys.modules["vllm_ascend._build_info"] = _saved_bi
    setattr(_va_real, "_build_info", _saved_bi)

# Upstream vllm.* auto-compat shim (opt-out via MOCK_VLLM_AUTO_COMPAT=0):
# Bridges minor version skew when the container's vllm predates a newer PR's upstream symbols
# (e.g. CircularBufferSpec or vllm.v1.attention.ops.pcp) without masking vllm_ascend.* errors.
import os as _os, types as _types, importlib.abc as _iabc, importlib.machinery as _imach
_vllm_compat_used = []
if _os.environ.get("MOCK_VLLM_AUTO_COMPAT", "1") != "0":
    def _compat_passthrough_hook(*a, **k):
        if len(a) == 1 and not k and (isinstance(a[0], type) or callable(a[0])):
            return a[0]
        return lambda obj=None, *_a, **_k: obj

    class _CompatMeta(type):
        def __getattr__(cls, item):
            if item.startswith("__") and item.endswith("__"):
                raise AttributeError(item)
            return _compat_passthrough_hook

    def _make_compat_symbol(mod_name, attr_name):
        _vllm_compat_used.append(f"{{mod_name}}.{{attr_name}}")
        class _CompatSymbol(metaclass=_CompatMeta):
            def __init__(self, *a, **k): pass
            def __call__(self, *a, **k):
                if len(a) == 1 and not k and (isinstance(a[0], type) or callable(a[0])):
                    return a[0]
                return None
            def __getitem__(self, item): return self
            def __getattr__(self, item):
                if item.startswith("__") and item.endswith("__"):
                    raise AttributeError(item)
                return lambda *a, **k: None
            @classmethod
            def __class_getitem__(cls, item): return cls
        _CompatSymbol.__name__ = attr_name
        return _CompatSymbol

    class _VllmMissingSubmoduleFinder(_iabc.MetaPathFinder, _iabc.Loader):
        def find_spec(self, fullname, path, target=None):
            if not fullname.startswith("vllm."):
                return None
            # Only act as last-resort fallback after standard finders
            return _imach.ModuleSpec(fullname, self)
        def create_module(self, spec):
            mod = _types.ModuleType(spec.name)
            mod.__file__ = f"<vllm-compat:{{spec.name}}>"
            mod.__path__ = []
            def _getattr(attr, _m=spec.name):
                if attr.startswith("__") and attr.endswith("__"):
                    raise AttributeError(attr)
                return _make_compat_symbol(_m, attr)
            mod.__getattr__ = _getattr
            _vllm_compat_used.append(spec.name)
            return mod
        def exec_module(self, module):
            pass

    sys.meta_path.append(_VllmMissingSubmoduleFinder())

    import builtins as _builtins, importlib.util as _iutil

    class _DeferredCircularRef:
        def __init__(self, mod_name, attr_name):
            self._mod_name = mod_name
            self._attr_name = attr_name
        def _resolve(self):
            _m = sys.modules.get(self._mod_name)
            _val = _m.__dict__.get(self._attr_name) if _m is not None else None
            if _val is None or _val is self:
                raise ImportError(f"cannot import name '{{self._attr_name}}' from '{{self._mod_name}}'")
            return _val
        def __call__(self, *a, **k):
            return self._resolve()(*a, **k)
        def __getattr__(self, item):
            return getattr(self._resolve(), item)

    def _compat_cls_register(cls, target=None, *a, **k):
        if target is not None and (isinstance(target, type) or callable(target)):
            return target
        return lambda obj: obj

    def _attach_vllm_getattr(_mod):
        _mname = getattr(_mod, "__name__", "")
        if not _mname.startswith("vllm."):
            return
        for _obj in list(vars(_mod).values()):
            if (
                isinstance(_obj, type)
                and getattr(_obj, "__module__", "") == _mname
                and hasattr(_obj, "register")
                and not hasattr(_obj, "register_oot")
            ):
                try:
                    setattr(_obj, "register_oot", classmethod(_compat_cls_register))
                except Exception:
                    pass
        # Only attach fallback __getattr__ to leaf vllm.* modules (never packages with __path__,
        # otherwise Python resolves `from pkg import submod` via __getattr__ before loading submod.py).
        if hasattr(_mod, "__getattr__") or hasattr(_mod, "__path__"):
            return
        def _mod_getattr(attr, _m=_mname):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _make_compat_symbol(_m, attr)
        try:
            _mod.__getattr__ = _mod_getattr
        except Exception:
            pass

    for _loaded in list(sys.modules.values()):
        _attach_vllm_getattr(_loaded)

    _orig_builtin_import = _builtins.__import__
    def _compat_builtin_import(name, globals=None, locals=None, fromlist=(), level=0):
        _is_vllm = level == 0 and (name == "vllm" or name.startswith("vllm."))
        if _is_vllm and fromlist:
            try:
                _pre = _orig_builtin_import(name, globals, locals, (), level)
                _attach_vllm_getattr(_pre)
                if name in sys.modules:
                    _attach_vllm_getattr(sys.modules[name])
            except Exception:
                pass
        try:
            mod = _orig_builtin_import(name, globals, locals, fromlist, level)
        except ImportError as _imp_err:
            if fromlist and "partially initialized module" in str(_imp_err):
                _target_name = name
                if level > 0 and globals and globals.get("__package__"):
                    try:
                        _target_name = _iutil.resolve_name("." * level + (name or ""), globals["__package__"])
                    except Exception:
                        _target_name = None
                _target_mod = sys.modules.get(_target_name) if _target_name else None
                if _target_mod is not None:
                    for _sym in fromlist:
                        if isinstance(_sym, str) and _sym != "*" and _sym not in vars(_target_mod):
                            setattr(_target_mod, _sym, _DeferredCircularRef(_target_name, _sym))
                    mod = _target_mod
                else:
                    raise
            else:
                raise
        if _is_vllm:
            _attach_vllm_getattr(mod)
            _loaded_target = sys.modules.get(name)
            if _loaded_target is not None:
                _attach_vllm_getattr(_loaded_target)
        return mod
    _builtins.__import__ = _compat_builtin_import

spi_live = {{k: (type(spi.get(k)).__module__ if spi.get(k) is not None else None)
             for k in ("comm_ledger", "engine_probe", "kv_contract", "offload_hook", "runtime_pool")}}
# Pre-initialize vllm_ascend Triton device properties when available so standalone Triton probes
# do not fail with "Device properties not initialized. Please call init_device_properties_triton() first."
try:
    if {vllm_src is not None!r}:
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton as _init_triton_dev
        _init_triton_dev()
except Exception:
    pass
from rsi_mock.probe import execute_probe
res = execute_probe({str(case_script)!r}, {phase_label!r}, {target_entry!r}, run_name="__rsimock_e2e__")
res["spi_live"] = spi_live
if _vllm_compat_used:
    res["vllm_compat_shims"] = sorted(set(_vllm_compat_used))
_tn_mod = sys.modules.get("torch_npu")
_auto_ops = list(getattr(_tn_mod, "_auto_stubbed_ops", []) or [])
if _auto_ops:
    res["auto_stubbed_npu_ops"] = sorted(set(_auto_ops))
with open({str(result_file)!r}, "w", encoding="utf-8") as _f:
    json.dump(res, _f, indent=2, ensure_ascii=False)
"""
    env = dict(os.environ)
    if sglang_source_root(pr_repo):
        env["MOCK_VLLM_AUTO_COMPAT"] = "0"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.setdefault("MOCK_TRITON_CONTRACT_GUARD", "1")
    env.setdefault("MOCK_KERNEL_HOSTCHECK", "1")
    opp_dir = mock_runtime_pkgs / "fake_cann_toolkit"
    if opp_dir.is_dir():
        env.setdefault("ASCEND_OPP_PATH", str(opp_dir))
    py_entries = [str(mock_runtime_pkgs), str(mock_hardening_root), str(pr_repo)]
    if vllm_src is not None:
        py_entries.append(str(vllm_src))
    py_entries.append(str(MOCK_ROOT))
    existing_py = env.get("PYTHONPATH", "")
    full_py = os.pathsep.join(py_entries + ([existing_py] if existing_py else []))
    env["PYTHONPATH"] = full_py
    env["RSI_E2E_PYTHONPATH"] = full_py
    env["RSI_E2E_PR_REPO"] = str(pr_repo)
    if vllm_src is not None:
        env["RSI_E2E_VLLM_SRC"] = str(vllm_src)
    # Expose fake_libtorch_npu / fake_libacl_rt / fake_libhccl / vllm_ascend_C_meta to the dynamic linker
    so_dirs = [
        str(p)
        for p in (
            mock_runtime_pkgs / "fake_libtorch_npu",
            mock_runtime_pkgs / "fake_libacl_rt",
            mock_runtime_pkgs / "fake_libascend_hal",
            mock_runtime_pkgs / "fake_libascendcl",
            mock_runtime_pkgs / "fake_libopapi",
            mock_runtime_pkgs / "fake_cann_toolkit" / "build",
            mock_runtime_pkgs / "mock_hcom" / "fake_libhccl",
            mock_runtime_pkgs / "vllm_ascend_C_meta",
        )
        if p.is_dir()
    ]
    if so_dirs:
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(so_dirs + ([existing_ld] if existing_ld else []))
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-c", bootstrap_code],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0 or not result_file.is_file():
        raise RuntimeError(
            f"Phase '{phase_label}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    data = json.loads(result_file.read_text(encoding="utf-8"))
    data["stdout_tail"] = proc.stdout.strip().splitlines()[-5:]
    return data


def _run_local_phase(
    *,
    work_repo: Path,
    case_script: Path,
    phase_label: str,
    result_file: Path,
    timeout: int = 120,
    target_entry: str | None = None,
) -> dict:
    """Run `case_script.run_e2e(phase=phase_label)` in a clean local Python subprocess."""
    runner = f"""
import json, sys
sys.path.insert(0, {str(work_repo)!r})
sys.path.insert(1, {str(MOCK_ROOT)!r})
{_activate_runtime(work_repo)}
from rsi_mock.probe import execute_probe
res = execute_probe({str(case_script)!r}, {phase_label!r}, {target_entry!r}, run_name="__auto_repro__")
with open({str(result_file)!r}, "w", encoding="utf-8") as _f:
    json.dump(res, _f, indent=2, ensure_ascii=False)
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", runner],
        cwd=work_repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0 or not result_file.is_file():
        raise RuntimeError(
            f"Local phase '{phase_label}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1000:]}\nSTDERR:\n{proc.stderr[-1000:]}"
        )
    data = json.loads(result_file.read_text(encoding="utf-8"))
    data["stdout_tail"] = proc.stdout.strip().splitlines()[-5:]
    return data


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _strip_diff_path(header_val: str) -> str:
    raw = header_val.split("\t", 1)[0].strip()
    if raw == "/dev/null":
        return raw
    if raw.startswith(("a/", "b/")):
        raw = raw[2:]
    return raw.lstrip("./")


def _apply_unified_diff_python(work_repo: Path, patch_text: str) -> tuple[bool, str | None]:
    """Pure-Python `-p1` unified diff applier with atomic all-or-nothing writeback (Windows/container fallback)."""
    lines = patch_text.replace("\r\n", "\n").splitlines()
    if not lines:
        return False, "Empty patch file"

    repo_root = work_repo.resolve()
    staged_writes: dict[Path, str | None] = {}
    i = 0
    saw_file = False

    while i < len(lines):
        if not lines[i].startswith("--- "):
            i += 1
            continue
        old_rel = _strip_diff_path(lines[i][4:])
        i += 1
        if i >= len(lines) or not lines[i].startswith("+++ "):
            return False, "Malformed unified diff: missing +++ header"
        new_rel = _strip_diff_path(lines[i][4:])
        i += 1
        saw_file = True

        rel_target = old_rel if new_rel == "/dev/null" else new_rel
        if not rel_target or rel_target == "/dev/null":
            return False, "Malformed unified diff: both old and new paths are /dev/null"
        target_path = (repo_root / rel_target).resolve()
        if os.path.commonpath([str(repo_root), str(target_path)]) != str(repo_root):
            return False, f"Patch target escapes work_repo: {rel_target}"

        if old_rel == "/dev/null":
            src_lines: list[str] = []
        elif target_path in staged_writes:
            prev = staged_writes[target_path]
            if prev is None:
                return False, f"Patch modifies deleted file: {rel_target}"
            src_lines = prev.splitlines()
        elif target_path.is_file():
            src_lines = target_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").splitlines()
        else:
            return False, f"Target file not found for patch: {rel_target}"

        out_lines: list[str] = []
        cursor = 0
        saw_hunk = False

        while i < len(lines) and _HUNK_RE.match(lines[i]):
            m = _HUNK_RE.match(lines[i])
            assert m is not None
            saw_hunk = True
            old_start = max(0, int(m.group(1)) - 1)
            i += 1

            hunk_old: list[str] = []
            hunk_ops: list[tuple[str, str]] = []
            while i < len(lines):
                cur = lines[i]
                if cur.startswith(("diff --git ", "--- ", "@@ ")):
                    break
                if cur.startswith("\\"):
                    i += 1
                    continue
                prefix = cur[0] if cur else " "
                body = cur[1:] if cur else ""
                if prefix == " ":
                    hunk_old.append(body)
                    hunk_ops.append((" ", body))
                elif prefix == "-":
                    hunk_old.append(body)
                    hunk_ops.append(("-", body))
                elif prefix == "+":
                    hunk_ops.append(("+", body))
                else:
                    return False, f"Unsupported unified diff line in {rel_target}: {cur[:120]!r}"
                i += 1

            # Locate hunk at exact position first, then search nearby offsets (like patch fuzz/offset)
            match_idx: int | None = None
            old_len = len(hunk_old)
            if old_len == 0:
                match_idx = min(max(cursor, old_start), len(src_lines))
            else:
                candidates = [old_start]
                for delta in range(1, max(len(src_lines), 1) + 1):
                    if old_start - delta >= cursor:
                        candidates.append(old_start - delta)
                    if old_start + delta + old_len <= len(src_lines):
                        candidates.append(old_start + delta)
                for cand_pos in candidates:
                    if cand_pos < cursor or cand_pos + old_len > len(src_lines):
                        continue
                    if src_lines[cand_pos : cand_pos + old_len] == hunk_old:
                        match_idx = cand_pos
                        break
                    if [s.rstrip() for s in src_lines[cand_pos : cand_pos + old_len]] == [h.rstrip() for h in hunk_old]:
                        match_idx = cand_pos
                        break

            if match_idx is None:
                return False, f"Hunk failed to match in {rel_target} around line {old_start + 1}"

            out_lines.extend(src_lines[cursor:match_idx])
            src_pos = match_idx
            for op, val in hunk_ops:
                if op == " ":
                    out_lines.append(src_lines[src_pos])
                    src_pos += 1
                elif op == "-":
                    src_pos += 1
                elif op == "+":
                    out_lines.append(val)
            cursor = src_pos

        if not saw_hunk:
            return False, f"No hunks found for {rel_target}"
        out_lines.extend(src_lines[cursor:])
        if new_rel == "/dev/null":
            staged_writes[target_path] = None
        else:
            staged_writes[target_path] = ("\n".join(out_lines) + "\n") if out_lines else ""

    if not saw_file:
        return False, "No unified diff file headers (--- / +++) found"

    for tpath, content in staged_writes.items():
        if content is None:
            tpath.unlink(missing_ok=True)
        else:
            tpath.parent.mkdir(parents=True, exist_ok=True)
            tpath.write_bytes(content.encode("utf-8"))
    return True, None


def _find_patch_executable() -> str | None:
    exe = shutil.which("patch")
    if exe:
        return exe
    if os.name == "nt":
        git_exe = shutil.which("git")
        candidates: list[Path] = []
        if git_exe:
            try:
                git_root = Path(git_exe).resolve().parents[1]
                candidates.append(git_root / "usr" / "bin" / "patch.exe")
            except (IndexError, OSError):
                pass
        candidates.extend([
            Path(r"C:\Program Files\Git\usr\bin\patch.exe"),
            Path(r"C:\Program Files (x86)\Git\usr\bin\patch.exe"),
        ])
        for cand in candidates:
            try:
                if cand.is_file():
                    return str(cand)
            except OSError:
                continue
    return None


def _apply_fix_patch(work_repo: Path, fix_patch: Path) -> tuple[bool, str | None]:
    """Apply `fix_patch` (`-p1`) across Linux, macOS, and Windows without requiring `patch` in PATH."""
    errors: list[str] = []
    patch_text = fix_patch.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    if not patch_text.strip():
        return False, "Empty fix_patch"

    # Tier 1: POSIX / Git-for-Windows `patch` when available (run via stdin with normalized LF on dry-run or temp LF file)
    patch_exe = _find_patch_executable()
    if patch_exe and os.name != "nt":
        try:
            patched = subprocess.run(
                [patch_exe, "-p1", "-i", str(fix_patch)],
                cwd=work_repo,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                stdin=subprocess.DEVNULL,
            )
            if patched.returncode == 0:
                return True, None
            errors.append(f"patch: {(patched.stdout + ' ' + patched.stderr).strip()}")
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"patch error: {exc}")

    # Tier 2: `git apply --no-index` (available out-of-the-box on Windows whenever Git is installed)
    git_exe = shutil.which("git")
    if git_exe:
        patch_bytes = patch_text.encode("utf-8")
        for extra_flags in (
            ["--recount", "--whitespace=nowarn"],
            ["--recount", "--ignore-space-change", "--whitespace=nowarn", "-C1"],
        ):
            try:
                chk = subprocess.run(
                    [git_exe, "apply", "--no-index", "--check", "-p1", *extra_flags, "-"],
                    cwd=work_repo,
                    input=patch_bytes,
                    capture_output=True,
                    timeout=30,
                )
                if chk.returncode == 0:
                    app = subprocess.run(
                        [git_exe, "apply", "--no-index", "-p1", *extra_flags, "-"],
                        cwd=work_repo,
                        input=patch_bytes,
                        capture_output=True,
                        timeout=30,
                    )
                    if app.returncode == 0:
                        return True, None
                    err_txt = (app.stderr or b"").decode("utf-8", errors="replace").strip()
                    errors.append(f"git apply: {err_txt}")
                else:
                    err_txt = (chk.stderr or b"").decode("utf-8", errors="replace").strip()
                    errors.append(f"git apply --check: {err_txt}")
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(f"git apply error: {exc}")
                break

    # Tier 3: Pure-Python atomic `-p1` unified diff applier (handles offset/fuzz & zero external binaries)
    ok, py_err = _apply_unified_diff_python(work_repo, patch_text)
    if ok:
        return True, None
    if py_err:
        errors.append(f"python_patch: {py_err}")
    return False, "\n".join(e for e in errors if e)[-800:] or "Failed to apply patch"


def _extract_patch_touched_paths(patch_text: str) -> list[str]:
    touched: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("--- ") or line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            if not raw or raw == "/dev/null":
                continue
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            raw = raw.lstrip("./")
            if raw and raw not in touched:
                touched.append(raw)
    return touched


def _prepare_vllm_patch_overlay(
    base_vllm_src: Path,
    patch_files: list[Path],
    tmp_root: Path,
) -> tuple[Path, dict]:
    """Apply in-repo `patches/vllm*.patch` onto an isolated hardlink overlay without mutating `base_vllm_src`."""
    overlay_root = tmp_root / "vllm_overlay"
    touched_rel: list[str] = []
    for pf in patch_files:
        try:
            txt = pf.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return base_vllm_src, {"in_repo_patches_applied": [], "in_repo_patch_skew": f"{pf.name}: {exc}"}
        for rel in _extract_patch_touched_paths(txt):
            norm = Path(rel)
            if norm.is_absolute() or ".." in norm.parts:
                return base_vllm_src, {
                    "in_repo_patches_applied": [],
                    "in_repo_patch_skew": f"{pf.name}: unsafe path {rel}",
                }
            if rel not in touched_rel:
                touched_rel.append(rel)

    top_entries = {"vllm"}
    for rel in touched_rel:
        parts = Path(rel).parts
        if parts:
            top_entries.add(parts[0])

    def _link_or_copy(src: str, dst: str) -> None:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    overlay_root.mkdir(parents=True, exist_ok=True)
    try:
        for name in sorted(top_entries):
            src_entry = base_vllm_src / name
            dst_entry = overlay_root / name
            if src_entry.is_dir():
                shutil.copytree(
                    src_entry,
                    dst_entry,
                    copy_function=_link_or_copy,
                    ignore_dangling_symlinks=True,
                    ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
                )
            elif src_entry.is_file():
                _link_or_copy(str(src_entry), str(dst_entry))

        # Explicitly break hardlinks on every target file BEFORE running any patch tool so read-only
        # `base_vllm_src` inodes can never be mutated in-place.
        for rel in touched_rel:
            tfile = overlay_root / rel
            if tfile.is_file() and not tfile.is_symlink():
                data = tfile.read_bytes()
                tfile.unlink()
                tfile.write_bytes(data)

        applied: list[str] = []
        for pf in patch_files:
            ok, err = _apply_fix_patch(overlay_root, pf)
            if not ok:
                shutil.rmtree(overlay_root, ignore_errors=True)
                return base_vllm_src, {
                    "in_repo_patches_applied": [],
                    "in_repo_patch_skew": {"failed_patch": pf.name, "error": (err or "")[-400:]},
                }
            applied.append(pf.name)
        return overlay_root, {"in_repo_patches_applied": applied}
    except OSError as exc:
        shutil.rmtree(overlay_root, ignore_errors=True)
        return base_vllm_src, {"in_repo_patches_applied": [], "in_repo_patch_skew": str(exc)}


def run_experiment(
    *,
    pr_id: str,
    pr_repo: Path,
    case_script: Path,
    fix_patch: Path | None = None,
    evidence_out: Path | None = None,
    executor: str = "rsimock",
    mock_runtime_pkgs: Path | None = None,
    mock_hardening_root: Path | None = None,
    vllm_src: Path | None = None,
    target_entry: str | None = None,
) -> dict:
    """Execute the supplied phases. The caller owns interpretation and retry policy."""
    case_script = case_script.resolve(strict=True)
    if fix_patch is not None:
        fix_patch = fix_patch.resolve(strict=True)
    env_adapt = None
    sg_root = sglang_source_root(pr_repo)
    if executor not in ("local", "rsimock"):
        raise ValueError(f"Unsupported executor: {executor}")
    if executor == "rsimock" and sg_root is None:
        from rsi_mock.vllm_env_adapter import detect_required_vllm_spec, resolve_vllm_worktree

        cache = Path(os.environ.get("RSI_VLLM_CACHE_REPO", "/workspace/cache/vllm"))
        env_adapt = resolve_vllm_worktree(
            detect_required_vllm_spec(pr_repo),
            vllm_cache_repo=cache if cache.is_dir() else None,
            worktrees_root=Path(os.environ.get("RSI_VLLM_WORKTREES_ROOT", "/workspace/vllm_versions")),
            fallback_vllm_src=vllm_src or Path("/vllm-workspace/vllm"),
        )

    # Windows needs the extended prefix during both copy and recursive cleanup.
    tmp_parent = snapshot_path(Path(tempfile.gettempdir())) if os.name == "nt" else None
    with tempfile.TemporaryDirectory(prefix="rsi_experiment_", dir=tmp_parent) as tmp:
        work_repo = Path(tmp) / "repo"
        shutil.copytree(snapshot_path(pr_repo), work_repo, ignore_dangling_symlinks=True,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".venv", "venv"))

        effective_vllm_src = Path(env_adapt["resolved_path"]) if env_adapt else None
        if executor == "rsimock" and effective_vllm_src is not None and effective_vllm_src.is_dir():
            patches_dir = work_repo / "patches"
            in_repo_patches = sorted(patches_dir.glob("vllm*.patch")) if patches_dir.is_dir() else []
            if in_repo_patches:
                effective_vllm_src, overlay_meta = _prepare_vllm_patch_overlay(
                    effective_vllm_src, in_repo_patches, Path(tmp)
                )
                env_adapt = {**env_adapt, **overlay_meta}

        def run_phase(label):
            args = dict(case_script=case_script, phase_label=label, target_entry=target_entry,
                        result_file=Path(tmp) / (label + ".json"))
            if executor == "local":
                return _run_local_phase(work_repo=work_repo, **args)
            return _run_e2e_phase(
                pr_repo=work_repo, mock_runtime_pkgs=mock_runtime_pkgs or MOCK_ROOT / "mock-runtime/mock_packages",
                mock_hardening_root=mock_hardening_root or MOCK_ROOT / "mock-hardening",
                vllm_src=effective_vllm_src, **args,
            )

        # A failed overlay means this is not the requested runtime. Do not run
        # either phase against the fallback checkout or apply the proposed fix.
        skew = (env_adapt or {}).get("in_repo_patch_skew")
        before = ({"status": "INCONCLUSIVE", "detail": f"ENV_MISMATCH: {skew}", "skipped": True}
                  if skew else run_phase("before_fix"))
        after = patch_error = None
        if fix_patch is not None and not skew:
            applied_ok, apply_err = _apply_fix_patch(work_repo, fix_patch)
            if applied_ok:
                after = run_phase("after_fix")
            else:
                patch_error = apply_err
    evidence = {
        "schema": "rsi.execution/v1", "pr_id": pr_id, "executor": executor,
        "before_only": fix_patch is None, "before_fix": before, "after_fix": after,
        "patch_applied": after is not None, "patch_error": patch_error,
        "vllm_env_adapter": env_adapt,
        "sglang_env_adapter": {"source_root": str(sg_root.relative_to(pr_repo))} if sg_root else None,
    }
    if evidence_out is not None:
        evidence_out.parent.mkdir(parents=True, exist_ok=True)
        evidence_out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evidence


def _default_rsi_mock_dir(subpath: str, legacy_fallback: str) -> Path:
    sibling = MOCK_ROOT / subpath
    if sibling.is_dir():
        return sibling
    return Path(legacy_fallback)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute a probe and emit rsi.execution/v1 evidence")
    parser.add_argument("--pr-id", required=True)
    parser.add_argument("--pr-repo", type=Path, required=True)
    parser.add_argument("--case-script", type=Path, required=True)
    parser.add_argument("--fix-patch", type=Path, default=None)
    parser.add_argument("--evidence-out", type=Path)
    parser.add_argument("--executor", choices=("local", "rsimock"), default="rsimock")
    parser.add_argument("--before-only", action="store_true", help="Run only before_fix phase without requiring fix_patch")
    parser.add_argument("--target-entry", default=None, help="Optional dotted target symbol (module.func) for execution hit-gate tracking")
    parser.add_argument(
        "--mock-runtime-pkgs",
        type=Path,
        default=_default_rsi_mock_dir("mock-runtime/mock_packages", "/workspace/rsi-mock/mock-runtime/mock_packages"),
    )
    parser.add_argument(
        "--mock-hardening-root",
        type=Path,
        default=_default_rsi_mock_dir("mock-hardening", "/workspace/rsi-mock/mock-hardening"),
    )
    parser.add_argument("--vllm-src", type=Path, default=Path("/vllm-workspace/vllm"))
    args = parser.parse_args(argv)

    summary = run_experiment(
        pr_id=args.pr_id,
        pr_repo=args.pr_repo,
        case_script=args.case_script,
        fix_patch=None if args.before_only else args.fix_patch,
        evidence_out=args.evidence_out,
        executor=args.executor,
        mock_runtime_pkgs=args.mock_runtime_pkgs,
        mock_hardening_root=args.mock_hardening_root,
        vllm_src=args.vllm_src,
        target_entry=args.target_entry,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if summary["patch_error"] is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
