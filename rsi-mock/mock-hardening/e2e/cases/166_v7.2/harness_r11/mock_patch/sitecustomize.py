"""E2E adapter sitecustomize.

Placed BEFORE /pkg/mock-runtime/mock_packages on PYTHONPATH so that mock
installation happens before any ``vllm``/``vllm_ascend`` import.

Why this exists (two concrete incompatibilities found on the 166 baseline):
  * ``mock_bootstrap.ensure_build_generated_modules`` probes
    ``importlib.import_module("vllm_ascend")`` to locate ``_build_info.py``.
    On this image that import pulls vllm -> vllm_ascend plugin -> torch_npu,
    which makes ``install(strict=True)`` fail (too late).  We pre-seed the
    same in-memory stub that the mock would have created, so the probe short
    circuits on ``__device_type__`` and never imports the platform package.
  * The stock mock sitecustomize also does this, but it is shadowed by this
    adapter because only one ``sitecustomize`` module is imported per process.

No file under /pkg or /vllm-workspace is modified.
"""

from __future__ import annotations

import os
import sys
import types

_PKG = "vllm_ascend"
_GEN = "_build_info"


def _install_generated_stub() -> None:
    full = f"{_PKG}.{_GEN}"
    existing = sys.modules.get(full)
    if existing is not None and getattr(existing, "__device_type__", None):
        return
    soc = os.environ.get("SOC_VERSION", "Ascend910B1")
    stub = types.ModuleType(full)
    stub.__device_type__ = "A2"
    stub.__soc_version__ = soc
    stub.__generated_by_mock__ = True
    sys.modules[full] = stub


def _point_bridge_to_work() -> None:
    """Redirect the C(host) bridge from read-only /pkg to the built artifacts in /work."""
    try:
        from pathlib import Path

        import mock_torch_npu.ascend_c_ops_bridge as cb

        work = Path(os.environ.get("E2E_WORK", "/work")) / "mock_patch"
        cb._C_SO = work / "vllm_ascend_C_meta" / "libvllm_ascend_C.so"
        cb._SHIM_SO = work / "fake_libtorch_npu" / "libtorch_npu.so"
        cb._FAKE_ACL_SO = work / "fake_libascendcl" / "libascendcl.so"
        cb._FAKE_OPAPI_DIR = work / "fake_libopapi"
    except Exception as exc:  # noqa: BLE001
        print(f"[e2e-sitecustomize] bridge path patch failed: {type(exc).__name__}: {exc}")


def _trace_env() -> None:
    try:
        import json

        rec = {
            "pid": os.getpid(),
            "argv0": (sys.argv[0] if sys.argv else None),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
            "ASCEND_OPP_PATH": os.environ.get("ASCEND_OPP_PATH"),
            "ASCEND_CUSTOM_OPP_PATH": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
        }
        with open("/work/logs/env.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001
        pass


def _preload_fakes() -> None:
    """Load the fake opapi + acl shims RTLD_GLOBAL before any vllm code runs."""
    try:
        import ctypes

        work = os.environ.get("E2E_WORK", "/work") + "/mock_patch"
        for name in ("fake_libopapi/libopapi.so", "fake_libopapi/libcust_opapi.so",
                     "fake_libascendcl/libascendcl.so", "fake_libtorch_npu/libtorch_npu.so"):
            path = os.path.join(work, name)
            if os.path.exists(path):
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    except Exception as exc:  # noqa: BLE001
        print(f"[e2e-sitecustomize] preload warning: {type(exc).__name__}: {exc}")


def _fix_opp_env() -> None:
    """Child processes inherit vllm-ascend's vendored ASCEND_CUSTOM_OPP_PATH
    (``.../_cann_ops_custom/vendors/custom_transformer``) whose libcust_opapi.so
    implements aclnnHcPre with a real-NPU runtime call.  Point it (and
    ASCEND_OPP_PATH) at our fake vendor tree before libvllm_ascend_C.so is
    loaded, so the C++ static custom-op path picks the stub library.
    """
    work = os.environ.get("E2E_WORK", "/work") + "/mock_patch/fake_opp"
    for key in ("ASCEND_CUSTOM_OPP_PATH", "ASCEND_OPP_PATH"):
        cur = os.environ.get(key, "")
        if "_cann_ops_custom" in cur or not cur:
            os.environ[key] = work


def _lock_env() -> None:
    """Keep ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH off vllm-ascend's vendored
    ``_cann_ops_custom`` tree.  vllm_ascend.utils.bootstrap_custom_op_env()
    prepends it at platform setup time (after this adapter has run); the C(host)
    resolver reads getenv lazily on the first op call, so we must block the write.
    """
    try:
        fake = os.environ.get("E2E_WORK", "/work") + "/mock_patch/fake_opp"
        cls = type(os.environ)
        if getattr(cls, "_e2e_opp_locked", False):
            return
        orig_set = cls.__setitem__

        def _set(self, key, value):  # noqa: ANN001
            try:
                sval = str(value)
                if key in ("ASCEND_CUSTOM_OPP_PATH", "ASCEND_OPP_PATH") and "_cann_ops_custom" in sval:
                    value = fake
                elif key == "LD_LIBRARY_PATH" and "_cann_ops_custom" in sval:
                    value = ":".join(p for p in sval.split(":") if "_cann_ops_custom" not in p)
            except Exception:  # noqa: BLE001
                pass
            return orig_set(self, key, value)

        cls.__setitem__ = _set
        cls._e2e_opp_locked = True
    except Exception as exc:  # noqa: BLE001
        print(f"[e2e-sitecustomize] env lock failed: {type(exc).__name__}: {exc}")


def main() -> None:
    if os.environ.get("MOCK_AUTOLOAD", "0") != "1":
        return
    argv0 = (sys.argv[0] if sys.argv else "") or ""
    if "cpuinfo.py" in argv0:
        return
    _fix_opp_env()
    _lock_env()
    _trace_env()
    _preload_fakes()
    _install_generated_stub()
    _point_bridge_to_work()
    try:
        import importlib.util

        real_spec = importlib.util.find_spec("torch_npu")
        real_origin = real_spec.origin if real_spec is not None else None
        from mock_bootstrap import install

        install(float(os.environ.get("MOCK_NPU_MEM_GB", "64")))
        stub = sys.modules.get("torch_npu")
        if stub is not None and real_origin:
            # triton/backends/ascend uses torch_npu.__file__ to locate headers/libs.
            stub.__file__ = real_origin
            stub.__path__ = [os.path.dirname(real_origin)]
    except Exception as exc:  # noqa: BLE001 - must never block interpreter start
        print(f"[e2e-sitecustomize] mock install failed: {type(exc).__name__}: {exc}")
        return
    # Optional read-only instrumentation (wraps real code, writes only to /work).
    if os.environ.get("E2E_PROBE", "0") == "1":
        try:
            import e2e_probe

            e2e_probe.install()
        except Exception as exc:  # noqa: BLE001
            print(f"[e2e-sitecustomize] probe install failed: {type(exc).__name__}: {exc}")
    # R5/R7 preemption-flush probe (wraps stock manager/worker/copy backend).
    if os.environ.get("E2E_PROBE_R57", "0") == "1":
        try:
            import r57_probe

            r57_probe.install()
        except Exception as exc:  # noqa: BLE001
            print(f"[e2e-sitecustomize] r57 probe install failed: {type(exc).__name__}: {exc}")
    # R11 load-side content-consistency probe (wraps the same leaves).
    if os.environ.get("E2E_PROBE_R11", "0") == "1":
        try:
            import r11_probe

            r11_probe.install()
        except Exception as exc:  # noqa: BLE001
            print(f"[e2e-sitecustomize] r11 probe install failed: {type(exc).__name__}: {exc}")


main()
