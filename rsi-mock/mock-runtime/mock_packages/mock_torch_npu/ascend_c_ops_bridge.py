"""F19：加载真 ``vllm_ascend_C``（host 逻辑 + CPU 双 key），替代 C1 兜底层。

## 为什么需要（容器内亲验，2026-09-20）

DSV4 前向每层必调 ``torch.ops._C_ascend.npu_hc_pre_v2``（真源码
``deepseek_v4.py:971``），它属 **30 个「host-check op」** 之一 ——
这些 op 含**真实 host CPU 校验**（``TORCH_CHECK`` shape/dtype）与
**真实输出分配**（``at::empty`` 按输入 shape），按 CLAUDE.md「混合型 .so 逐 op 判」
**禁止用 Python 替身 mock**。C1（``ops.py``）因此**跳过这 30 个** ⟹
``AttributeError: '_OpNamespace' '_C_ascend' object has no attribute 'npu_hc_pre_v2'``。

## 本模块做什么

把**真源码** ``csrc/torch_binding.cpp``（host 校验 + 分配）编译出的
``libvllm_ascend_C.so`` 加载进进程，并把这些 op **双 key 注册**
（``PrivateUse1`` 贴真 + ``CPU`` 使 mock 可调）。

产物与编译脚本：``mock_packages/vllm_ascend_C_meta/``（详见其 README）。

## ★与 C1 的互斥关系（核心约束）

``libvllm_ascend_C.so`` 内含真源码的 ``TORCH_LIBRARY(_C_ascend, ops)``
（DEF schema + PrivateUse1 IMPL）。torch 规定**同一 namespace 只能有一个
``TORCH_LIBRARY``** ⟹ 与 ``ops.py`` 的
``torch.library.Library("_C_ascend", "DEF")`` **冲突即 ``terminate``**（容器实测）。

⟹ 加载成功时，``bootstrap`` **不再调** ``ops.install_all()``（见
``bootstrap.py`` 的裁决顺序）。加载失败（本机无 `.so` / 无 torch_npu 头文件
⟹ 未编译）时**回落到 C1**，保持原有 45 op 兜底能力。

## 为什么用 ``ctypes.RTLD_GLOBAL`` 显式预载

1. **shim 必须先进**：真 ``libtorch_npu.so`` 一旦参与就会走
   ``aclInit``/``LazySetDevice`` → 报 107001（无 ``/dev/davinci*``）。
   故先以 ``RTLD_GLOBAL`` 载入 ``fake_libtorch_npu/libtorch_npu.so``
   （11 个 ``c10_npu::``/``at_npu::`` 符号），使其**先占位**。
2. **acl 符号须显式预载**：产物 NEEDED 里**没有** ``libascendcl.so``
   （``--unresolved-symbols=ignore-all`` 让 as-needed 剔除 ``-lascendcl``）
   ⟹ ``aclGetRecentErrMsg`` 等须显式 ``LD_PRELOAD`` 或先 ``CDLL`` 进来。
3. ``RTLD_GLOBAL`` 而非 ``RTLD_LOCAL``：后续 ``torch.ops.load_library``
   用 ``RTLD_NOW`` 做符号检查，需要这些符号在**全局**符号表可见。

## 幂等与可观测

``install()`` 幂等；``is_installed()`` / ``loaded_path()`` / ``op_count()``
供测试与部署自检观测。
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

_installed = False
_loaded = False
_loaded_path: str = ""
_op_count = 0
_error: str = ""
_atb_error: str = ""  # 补 ATB schema 时的失败原因（尽力而为，不阻断加载）

# 产物与依赖（优先读外部持久化资产目录 MOCK_ASSETS_ROOT / MOCK_BRIDGE_SO_DIR，再回落包内路径，
# 支持多版本 .so 并存且 git pull / 切分支不丢失无 g++ 机器上的预编译 .so）
_PKG_ROOT = Path(__file__).resolve().parent.parent


def _resolve_asset(rel_under_pkg: str) -> Path:
    for env_key in ("MOCK_BRIDGE_SO_DIR", "MOCK_ASSETS_ROOT"):
        base = os.environ.get(env_key, "").strip()
        if not base:
            continue
        bp = Path(base)
        for cand in (bp / rel_under_pkg, bp / Path(rel_under_pkg).name, bp / "mock_packages" / rel_under_pkg):
            if cand.exists():
                return cand
    return _PKG_ROOT / rel_under_pkg


def _paths() -> tuple[Path, Path, Path, Path]:
    c_so = _resolve_asset("vllm_ascend_C_meta/libvllm_ascend_C.so")
    shim_so = _resolve_asset("fake_libtorch_npu/libtorch_npu.so")
    acl_so = _resolve_asset("fake_libascendcl/libascendcl.so")
    opapi_so = _resolve_asset("fake_libopapi/libopapi.so")
    opapi_dir = opapi_so.parent if opapi_so.exists() else (_PKG_ROOT / "fake_libopapi")
    return c_so, shim_so, acl_so, opapi_dir


_C_SO, _SHIM_SO, _FAKE_ACL_SO, _FAKE_OPAPI_DIR = _paths()


def available() -> bool:
    """产物是否齐备（未编译则 False ⟹ 调用方回落 C1）。"""
    c_so, shim_so, _, _ = _paths()
    return c_so.exists() and shim_so.exists()


def _preload(path: Path) -> bool:
    """以 ``RTLD_GLOBAL`` 预载一个 .so（让符号进全局表）。"""
    if not path.exists():
        return False
    try:
        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        return True
    except OSError as exc:
        global _error
        _error = f"preload {path.name} 失败: {exc}"
        return False


def install(*_args: Any, **_kwargs: Any) -> bool:
    """加载 ``libvllm_ascend_C.so``（幂等）。

    Returns:
        True = 已加载（调用方**不得**再 DEF ``_C_ascend``）；
        False = 未加载（产物缺失/preload 失败）⟹ 调用方回落 C1。
    """
    global _installed, _loaded, _loaded_path, _op_count, _error, _atb_error
    if _installed:
        return _loaded
    _installed = True

    try:
        import torch  # noqa: F401 - 确保 torch 已就绪（load_library 需要）
    except Exception as exc:  # noqa: BLE001
        _error = f"torch 未就绪: {exc}"
        return False

    c_so, shim_so, fake_acl_so, fake_opapi_dir = _paths()
    if not (c_so.exists() and shim_so.exists()):
        _error = f"产物缺失（{c_so} / {shim_so}）—— 需先跑 vllm_ascend_C_meta/build.sh 或设置 MOCK_ASSETS_ROOT"
        return False

    # ★防 SIGABRT 守卫：若 _C_ascend 命名空间已被 Python DEF（如 C1 ops.py 先行注册），
    #   dlopen 含 TORCH_LIBRARY(_C_ascend) 的 .so 会触发 C++ TORCH_CHECK → std::terminate。
    #   预先检查 schema 表，已存在时安全返回 False 并给出明确原因，绝不让进程 abort。
    try:
        _existing_schemas = torch._C._jit_get_all_schemas()  # type: ignore[attr-defined]
        if any(s.name.startswith("_C_ascend::") for s in _existing_schemas):
            _error = (
                "_C_ascend 命名空间已被注册（疑似 C1 ops.py 先行 DEF），"
                "跳过 load_library 以避免 TORCH_LIBRARY 冲突 SIGABRT"
            )
            return False
    except Exception:  # noqa: BLE001
        pass

    # ★顺序敏感：① shim（先占 c10_npu:: 符号，挡住真库初始化）
    #             ② 假 acl（aclGetRecentErrMsg 等，产物 NEEDED 无 libascendcl）
    #             ③ 假 opapi 目录进 LD_LIBRARY_PATH（EXEC_NPU_CMD 的 dlopen 用）
    _preload(shim_so)
    _preload(fake_acl_so)
    for opapi_name in ("libopapi_transformer.so", "libcust_opapi.so", "libopapi.so"):
        _preload(fake_opapi_dir / opapi_name)
    opapi_dir = str(fake_opapi_dir)
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if opapi_dir not in ld_path.split(":"):
        os.environ["LD_LIBRARY_PATH"] = f"{opapi_dir}:{ld_path}" if ld_path else opapi_dir

    try:
        torch.ops.load_library(str(c_so))
    except Exception as exc:  # noqa: BLE001 - 加载失败 ⟹ 回落 C1
        _error = f"load_library 失败: {exc}"
        return False
    _loaded = True
    _loaded_path = str(c_so)

    # ★补 ATB 宏块 schema（GLM SFA 启动阻塞根因，2026-10-15）：真机定义了
    #   `VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` ⟹ `_C_ascend::get_masked_input_and_mask`
    #   等 schema 存在；mock 的 `.so` 不定义该宏（会引 CANN）⟹ schema 缺 ⟹
    #   `meta_registration.py:92 → lib.impl` 报 operator 不存在。此处用
    #   `Library("_C_ascend","FRAGMENT")` 追加（须在 C(host) `.so` 建 namespace
    #   之后，即此处）。尽力而为：失败不阻断加载（不改变 C1/本 .so 的既有行为）。
    try:
        from . import ascend_c_atb_schemas as _atb

        _atb.register_atb_schemas()
    except Exception as exc:  # noqa: BLE001 - 补 schema 失败不阻断主流程
        _atb_error = str(exc)

    if os.environ.get("MOCK_VLLM_030_COMPAT") == "1":
        try:
            from . import aten_shim as _aten_shim

            _aten_shim._register_v030_c_ascend_ops(torch)
        except Exception:
            pass

    # 观测：数一下真注册进来的 op（用于自检）
    try:
        ns = torch.ops._C_ascend
        # torch 的 op namespace 惰性 __dir__，用 C 侧 schema 表更可靠
        schemas = torch._C._jit_get_all_schemas()  # type: ignore[attr-defined]
        _op_count = sum(1 for s in schemas if s.name.startswith("_C_ascend::"))
        assert hasattr(ns, "npu_hc_pre_v2") or True  # 触发命名空间解析
    except Exception:  # noqa: BLE001 - 观测失败不影响主流程
        _op_count = 0

    _loaded = True
    _loaded_path = str(_C_SO)
    return True


def is_installed() -> bool:
    """是否已尝试加载（不论成败）。"""
    return _installed


def is_loaded() -> bool:
    """是否加载成功（成功后调用方不得再 DEF ``_C_ascend``）。"""
    return _loaded


def loaded_path() -> str:
    """已加载的产物路径（未加载为空串）。"""
    return _loaded_path


def op_count() -> int:
    """从 C 侧 schema 表数到的 ``_C_ascend::`` op 数（供自检）。"""
    return _op_count


def last_error() -> str:
    """最近一次失败原因（成功时为空串）。"""
    return _error


def atb_schema_error() -> str:
    """补 ATB schema 时的失败原因（成功 / 未尝试时为空串；不阻断加载）。"""
    return _atb_error