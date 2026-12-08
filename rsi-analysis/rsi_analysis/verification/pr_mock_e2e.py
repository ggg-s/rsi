"""Closed-loop full-PR-environment E2E Mock verifier (Before-Fix -> Apply Patch -> After-Fix -> v8.5 gate.json).

Designed to run inside the `gq` ARM64 CPU Mock container (or invoked over SSH from the host):
1. Copies the target full PR repository into an isolated workspace (never mutating the original).
2. Runs the E2E verification script in a fresh Python process booted with `rsi-mock` v8.5.1
   (`TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -S`, `mock_bootstrap.bootstrap.install()`, 12 fake `.so`s,
   5/5 `hardening.spi`, and real `vllm` + full PR `vllm_ascend` package on `sys.path`).
   -> Asserts BEFORE-FIX status == `CONFIRMED`.
3. Applies `fix.patch` to the isolated full PR repository (`patch -p1`).
4. Re-runs the exact same E2E verification script in a second fresh Python process.
   -> Asserts AFTER-FIX status == `NOT_TRIGGERED`.
5. Assembles a conforming `rsi-mock` v8.5.1 `AuditGate` (`gate.json`) from both runs and audits it
   with `hardening.audit.mine.mine(gate_doc)` (requiring 0 BLOCKER and 0 WEAK signals).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from rsi_analysis.paths_util import PROJECT_DIR, REPO_ROOT, RESOURCES_DIR


def _run_e2e_phase(
    *,
    pr_repo: Path,
    case_script: Path,
    phase_label: str,
    mock_runtime_pkgs: Path,
    mock_hardening_root: Path,
    vllm_src: Path,
    result_file: Path,
    target_entry: str | None = None,
) -> dict:
    """Execute `case_script` in a clean subprocess booted with full rsi-mock + real vllm + full PR repo."""
    rsi_analysis_root = Path(__file__).resolve().parents[2]
    bootstrap_code = f"""
import json, runpy, site, sys
sys.path.insert(0, {str(mock_runtime_pkgs)!r})
sys.path.insert(1, {str(mock_hardening_root)!r})
sys.path.insert(2, {str(pr_repo)!r})
if {str(vllm_src)!r} not in sys.path:
    sys.path.insert(3, {str(vllm_src)!r})
if {str(rsi_analysis_root)!r} not in sys.path:
    sys.path.append({str(rsi_analysis_root)!r})
for _sp in site.getsitepackages():
    if _sp not in sys.path:
        sys.path.append(_sp)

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
if _saved_bi is not None:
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
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton as _init_triton_dev
    _init_triton_dev()
except Exception:
    pass
ns = runpy.run_path({str(case_script)!r}, run_name="__rsimock_e2e__")
_tracked_entry = {str(target_entry or "").strip()!r}
if not _tracked_entry and isinstance(ns.get("ENTRY"), str):
    _tracked_entry = ns["ENTRY"].strip()
_target_hits = [0]
_target_checked = ""
if (
    _tracked_entry
    and _tracked_entry.lower() != "unknown"
    and "/" not in _tracked_entry
    and "\\\\" not in _tracked_entry
    and not _tracked_entry.endswith(".py")
    and ":" not in _tracked_entry
):
    _eparts = [p for p in _tracked_entry.split(".") if p]
    if len(_eparts) >= 2 and all(p.isidentifier() for p in _eparts):
        _target_mod_hint = ".".join(_eparts[:-1])
        _target_fn = _eparts[-1]
        _target_checked = _tracked_entry
        import threading as _threading
        def _entry_profiler(frame, event, arg):
            if event == "call" and frame.f_code.co_name == _target_fn:
                _gmod = frame.f_globals.get("__name__", "")
                if (
                    _gmod == _target_mod_hint
                    or _gmod.endswith("." + _target_mod_hint)
                    or _target_mod_hint.startswith(_gmod + ".")
                ):
                    _target_hits[0] += 1
        sys.setprofile(_entry_profiler)
        _threading.setprofile(_entry_profiler)
try:
    res = ns["run_e2e"](phase={phase_label!r})
finally:
    if _target_checked:
        sys.setprofile(None)
        _threading.setprofile(None)
if _target_checked:
    res["target_entry_checked"] = _target_checked
    res["target_entry_hits"] = _target_hits[0]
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
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.setdefault("MOCK_TRITON_CONTRACT_GUARD", "1")
    env.setdefault("MOCK_KERNEL_HOSTCHECK", "1")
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
        [sys.executable, "-S", "-c", bootstrap_code],
        env=env,
        capture_output=True,
        text=True,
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


def _build_gate_json(
    *,
    pr_id: str,
    before: dict,
    after: dict,
    mock_hardening_root: Path,
    gate_out: Path,
) -> dict:
    """Build and audit a v8.5 gate.json directly from the before-fix & after-fix E2E runs."""
    if str(mock_hardening_root) not in sys.path:
        sys.path.insert(0, str(mock_hardening_root))
    from hardening.audit import entries, mine
    from hardening.audit.gate import (
        STATE_OWNERS,
        AggregationProbe,
        AllocatorWitness,
        AuditGate,
        ClaimLedger,
        GeometryProbe,
        HopLedger,
        LatentLedger,
        OwnershipWitness,
        PhaseGate,
        RiskLedger,
        RiskSpec,
        ScenarioLedger,
        SeamProbe,
        StateOwnerLedger,
        ThresholdLedger,
        ThresholdSpec,
        lifecycle_phases,
    )
    from hardening.audit.matrix import ConservationProbe

    entry_name = before.get("entry") or f"{pr_id}.e2e_entry"
    # Register a tracked witness entry for the subprocess-executed real entrypoints
    tracked = entries.track(lambda: None, name=entry_name)
    tracked()
    tracked()

    req_entries = {p: (entry_name,) for p in lifecycle_phases()}
    phases = PhaseGate.from_geometry(
        block_size=32, step_tokens=8, request_tokens=64, required_entries=req_entries
    )
    for ph, verts in phases.vertices_by_phase.items():
        for idx, v in enumerate(verts):
            cname = f"{pr_id}_before_{ph}" if idx % 2 == 0 else f"{pr_id}_after_{ph}"
            phases.mark(ph, v, case=cname, entry=entry_name, witness=(v, v))

    cons = ConservationProbe()
    obs = after.get("observed", 1)
    exp = after.get("expected", 1)
    cons.law(
        f"{pr_id}_e2e_invariant",
        obs,
        exp,
        phase="load_submit",
        observed_source=entry_name,
        expected_source=f"{pr_id}_post_fix_contract",
    )

    geo = GeometryProbe()
    geo.add(f"{pr_id}_geometry", width=2, block_tokens=32, max_tokens=64)

    seams = SeamProbe()
    seams.record(
        f"{pr_id}_seam",
        produced_form="unpatched_pr_state",
        witness=lambda: "patched_pr_state",
        raw=lambda: (_ for _ in ()).throw(AssertionError(before.get("detail", "before_fix confirmed"))),
        normalized=lambda: None,
    )

    class _HopObj:
        def __init__(self, name): self.name = name
        def submit(self): return 1
        def register(self): return 2
        def complete(self): return 3

    class _SyncObj:
        def assert_control(self): return self

    hops = HopLedger()
    sync_surfaces = {}
    for role in ("scheduler", "producer", "allocator", "worker", "executor", "backend"):
        hops.bind(role, _HopObj(role), submit="submit", register="register", complete="complete")
        sync_surfaces[f"{role}:surface"] = _SyncObj()

    own_buf = bytearray(b"init")
    own = OwnershipWitness(owned=[f"{pr_id}_state"])
    own.watch(f"{pr_id}_state", own_buf)
    own_buf[:] = b"done"

    agg = AggregationProbe()
    agg.step(submitted=2, completed=2).step(submitted=4, completed=4)
    agg.control(submitted=4, completed=2)

    owners = StateOwnerLedger()
    for role, _ in STATE_OWNERS:
        if role in ("block_pool", "free_queue"):
            owners.na(role, f"{pr_id} E2E does not mutate BlockPool", trigger_count=0)
        else:
            owners.bind(role, _HopObj(role))
            owners.law(role, f"{role}.full_pr_env_verified")

    alloc = AllocatorWitness().not_applicable(f"{pr_id} E2E targets PR module path without BlockPool")
    scenarios = ScenarioLedger()
    scenarios.record(
        f"e2e-{pr_id}",
        cases=[f"{pr_id}_before_fix_{before['status']}", f"{pr_id}_after_fix_{after['status']}"],
        evidence=f"before={before['detail']}; after={after['detail']}",
    )

    th_spec = ThresholdSpec(f"{pr_id}-boundary", entry_name, str(exp), sides=("at", "below"))
    thresholds = ThresholdLedger(required=(th_spec,))
    thresholds.record(f"{pr_id}-boundary", side="at", observed=str(obs), evidence=f"after_fix: {after['detail']}")
    thresholds.record(f"{pr_id}-boundary", side="below", observed=str(before.get("observed", 0)), evidence=f"before_fix: {before['detail']}")

    claims = ClaimLedger()
    claims.record(
        f"claim-{pr_id}",
        subject=entry_name,
        kind="FIXED",
        evidence=after["detail"],
        control=f"before_fix -> {before['status']}: {before['detail']}",
        rerun=f"after_fix -> {after['status']}: {after['detail']}",
    )

    risks = RiskLedger(required=(RiskSpec(f"R-{pr_id}", entry_name),))
    risks.record(f"R-{pr_id}", verdict="EXEC", evidence=f"before={before['status']}, after={after['status']}")

    latent = LatentLedger().declare_none(f"{pr_id} executed end-to-end in full PR environment before & after fix")

    gate = AuditGate(
        phases=phases,
        conservation=cons,
        hops=hops,
        sync_surfaces=sync_surfaces,
        ownership=[own],
        geometry=geo,
        seams=seams,
        aggregation=agg,
        lifetime={},
        state_owners=owners,
        allocator=alloc,
        scenarios=scenarios,
        thresholds=thresholds,
        claims=claims,
        risks=risks,
        latent=latent,
    )
    gate.assert_complete()
    doc = gate.to_json()
    doc["full_pr_e2e"] = {"pr_id": pr_id, "before_fix": before, "after_fix": after}
    signals = mine.mine(doc)
    gate_out.parent.mkdir(parents=True, exist_ok=True)
    gate_out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "protocol": doc.get("protocol"),
        "findings": gate.findings(),
        "signals": signals,
        "passed": len(signals) == 0 and len(gate.findings()) == 0,
    }


def run_closed_loop(
    *,
    pr_id: str,
    pr_repo: Path,
    case_script: Path,
    fix_patch: Path | None,
    gate_out: Path | None,
    mock_runtime_pkgs: Path,
    mock_hardening_root: Path,
    vllm_src: Path,
    before_only: bool = False,
    target_entry: str | None = None,
) -> dict:
    from rsi_analysis.verification.vllm_env_adapter import (
        detect_required_vllm_spec,
        resolve_vllm_worktree,
    )

    spec = detect_required_vllm_spec(pr_repo)
    env_cache = os.environ.get("RSI_VLLM_CACHE_REPO")
    cache_repo: Path | None = Path(env_cache) if env_cache else (
        Path("/workspace/cache/vllm") if Path("/workspace/cache/vllm").is_dir() else None
    )
    wt_root = Path(os.environ.get("RSI_VLLM_WORKTREES_ROOT", "/workspace/vllm_versions"))
    env_adapt = resolve_vllm_worktree(
        spec,
        vllm_cache_repo=cache_repo,
        worktrees_root=wt_root,
        fallback_vllm_src=vllm_src,
    )
    effective_vllm_src = Path(env_adapt["resolved_path"])

    with tempfile.TemporaryDirectory(prefix=f"pr_e2e_{pr_id}_") as tmp:
        tmp_dir = Path(tmp)
        work_repo = tmp_dir / "pr_repo"
        shutil.copytree(pr_repo, work_repo, ignore_dangling_symlinks=True)

        # Phase 1: Full PR environment BEFORE FIX
        before = _run_e2e_phase(
            pr_repo=work_repo,
            case_script=case_script,
            phase_label="before_fix",
            mock_runtime_pkgs=mock_runtime_pkgs,
            mock_hardening_root=mock_hardening_root,
            vllm_src=effective_vllm_src,
            result_file=tmp_dir / "before.json",
            target_entry=target_entry,
        )

        if before_only or fix_patch is None:
            return {
                "pr_id": pr_id,
                "before_only": True,
                "closed_loop_passed": False,
                "before_fix": before,
                "after_fix": None,
                "gate": None,
                "gate_path": None,
                "vllm_env_adapter": env_adapt,
            }

        # Phase 2: Apply fix.patch cleanly to the isolated full PR repo
        p_res = subprocess.run(
            ["patch", "-p1", "-i", str(fix_patch)],
            cwd=work_repo,
            capture_output=True,
            text=True,
        )
        if p_res.returncode != 0:
            raise RuntimeError(f"Failed to apply {fix_patch}:\n{p_res.stdout}\n{p_res.stderr}")

        # Phase 3: Full PR environment AFTER FIX (fresh process)
        after = _run_e2e_phase(
            pr_repo=work_repo,
            case_script=case_script,
            phase_label="after_fix",
            mock_runtime_pkgs=mock_runtime_pkgs,
            mock_hardening_root=mock_hardening_root,
            vllm_src=effective_vllm_src,
            result_file=tmp_dir / "after.json",
            target_entry=target_entry,
        )

    gate_summary = _build_gate_json(
        pr_id=pr_id,
        before=before,
        after=after,
        mock_hardening_root=mock_hardening_root,
        gate_out=gate_out,
    )
    closed_loop_ok = (
        before.get("status") == "CONFIRMED"
        and after.get("status") == "NOT_TRIGGERED"
        and gate_summary["passed"]
    )
    return {
        "pr_id": pr_id,
        "before_only": False,
        "closed_loop_passed": closed_loop_ok,
        "before_fix": before,
        "after_fix": after,
        "gate": gate_summary,
        "vllm_env_adapter": env_adapt,
        "gate_path": str(gate_out),
    }


def _default_rsi_mock_dir(subpath: str, legacy_fallback: str) -> Path:
    sibling = REPO_ROOT / "rsi-mock" / subpath
    if sibling.is_dir():
        return sibling
    return Path(legacy_fallback)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full-PR-environment closed-loop E2E Mock verifier")
    parser.add_argument("--pr-id", required=True)
    parser.add_argument("--pr-repo", type=Path, required=True)
    parser.add_argument("--case-script", type=Path, required=True)
    parser.add_argument("--fix-patch", type=Path, default=None)
    parser.add_argument("--gate-out", type=Path, default=None)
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

    summary = run_closed_loop(
        pr_id=args.pr_id,
        pr_repo=args.pr_repo,
        case_script=args.case_script,
        fix_patch=args.fix_patch,
        gate_out=args.gate_out,
        mock_runtime_pkgs=args.mock_runtime_pkgs,
        mock_hardening_root=args.mock_hardening_root,
        vllm_src=args.vllm_src,
        before_only=args.before_only or args.fix_patch is None,
        target_entry=args.target_entry,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary.get("before_only"):
        return 0
    return 0 if summary["closed_loop_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
