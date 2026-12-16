"""E2：HCCL 两层拦截——真 ``libhccl.so`` **永不加载**。

两层依据（doc 27 R5 + 主代理亲验）：
1. **第一层（主选）**：``HCCL_SO_PATH`` env → ``vllm_ascend.utils.find_hccl_library()``
   优先读该 env；指向我们的假 ``libhccl.so`` ⟹ 真库不在搜索路径内。
2. **第二层（兜底）**：替换 ``ctypes.CDLL`` —— 若某路径绕过 env 直接按名加载
   （如 ``CDLL("libhccl.so")`` 走系统搜索），则在 ``CDLL`` 层拒绝并重定向到假库。

★为什么两层都需要：第一层覆盖"按 env 找库"的路径（vllm-ascend 的正路）；
第二层覆盖"按名字找库"的路径（如上游 vllm 或三方代码硬写库名），防漏网。
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

def _resolve_fake_hccl() -> Path:
    in_tree = Path(__file__).resolve().parent / "fake_libhccl" / "libhccl.so"
    if in_tree.exists():
        return in_tree
    for env_key in ("MOCK_BRIDGE_SO_DIR", "MOCK_ASSETS_ROOT"):
        base = os.environ.get(env_key, "").strip()
        if not base:
            continue
        bp = Path(base)
        for cand in (
            bp / "mock_hcom/fake_libhccl/libhccl.so",
            bp / "mock_packages/mock_hcom/fake_libhccl/libhccl.so",
            bp / "libhccl.so",
        ):
            if cand.exists():
                return cand
    return in_tree


_FAKE_HCCL = _resolve_fake_hccl()
_orig_cdll = ctypes.CDLL
_installed = False


def _is_hccl_name(name: object) -> bool:
    """判断加载名是否指向 hccl 库（真库或我们的假库都算）。"""
    if name is None:
        return False
    s = str(name).lower()
    return "hccl" in s


def install() -> None:
    """两层拦截（幂等）。

    ★幂等锁只覆盖**拦截器替换**（``ctypes.CDLL`` 换掉一次即可），env 设置/清理
    **每次都要做**——它是**状态**不是**安装**。原实现把 env 也锁在 `_installed`
    之后，导致「bootstrap 已装过 ⟹ 测试再调不生效」：容器内实测
    ``test_e2_hccl_so_path_env`` FAIL（``ASCEND_HOME_PATH`` 未被清掉，因
    ``mock_bootstrap.install()`` 早已调过一次 ``install()``）。
    """
    global _installed

    # --- 第一层：env（★每次执行，不受幂等锁约束）---
    os.environ["HCCL_SO_PATH"] = str(_FAKE_HCCL)
    # 同时清掉可能干扰的环境（防上游读取到真 CANN 路径）
    os.environ.pop("ASCEND_HOME_PATH", None)

    if _installed:
        return

    # --- 第二层：CDLL 替换（仅拦 hccl，其余放行）---
    class _MockCDLL(_orig_cdll):
        def __init__(self, name=None, *args, **kwargs):
            if _is_hccl_name(name):
                # 重定向到假库（不抛错——抛错会让上层走 fallback 分支，反而复杂）
                super().__init__(str(_FAKE_HCCL), *args, **kwargs)
                return
            super().__init__(name, *args, **kwargs)

    ctypes.CDLL = _MockCDLL  # type: ignore[assignment]

    # --- 第二层补强（2026-09-18，验证代理观察项）---
    # ``ctypes.cdll`` 是**独立命名空间**，``ctypes.cdll.LoadLibrary`` **不是**
    # ``ctypes.CDLL`` 的子类 → 上面的替换覆盖不到它。真实源码走的是
    # ``ctypes.CDLL``（``pyhccl_wrapper.py:188``），所以主路径已覆盖；
    # 此处补一层防"三方代码用 cdll.LoadLibrary('libhccl.so')"的漏网。
    try:
        import ctypes.cdll as _cdll_mod

        _orig_load_library = _cdll_mod.LoadLibrary

        def _mock_load_library(name=None, *args, **kwargs):
            if _is_hccl_name(name):
                return ctypes.CDLL(str(_FAKE_HCCL))
            return _orig_load_library(name, *args, **kwargs)

        _cdll_mod.LoadLibrary = _mock_load_library  # type: ignore[assignment]
    except (ImportError, AttributeError):
        pass

    _installed = True


def fake_hccl_path() -> str:
    """返回假 ``libhccl.so`` 的绝对路径（供自测/审计）。"""
    return str(_FAKE_HCCL)


def uninstall() -> None:
    """还原 ``ctypes.CDLL``（仅供测试）。"""
    global _installed
    ctypes.CDLL = _orig_cdll  # type: ignore[assignment]
    _installed = False