"""G5：NPU 物理 UUID 的 monkey-patch（``npu_ipc_engine`` 专用）。

★契约（主代理亲验 ``distributed/weight_transfer/npu_ipc_engine.py:74-100``）::

    @lru_cache(maxsize=1)
    def npu_generate_uuid() -> str:
        logical_device = torch.accelerator.current_device_index()
        visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)
        if visible_devices:
            physical_device = int(visible_devices.split(",")[logical_device].strip())
        else:
            physical_device = logical_device
        return f"{get_ip()}-{physical_device}"

语义要点：

- 返回值 = ``{host_ip}-{physical_chip_id}``
- ``physical_chip_id`` 由**逻辑 device index 经 `ASCEND_RT_VISIBLE_DEVICES` 映射**得出
  （未设该 env 时 = 逻辑 index 本身）
- ``@lru_cache(maxsize=1)`` → **同进程恒定**；同物理 chip 上的 trainer/worker
  进程必须得到相同 UUID（NPU IPC handle 匹配的前提）
- **同 worker 内稳定**、**跨 RANK/跨 chip 不同**

★为什么 mock 必须介入（★2026-09-18 实证）：

真实现依赖 ``torch.accelerator``（torch **2.6+** 新 API）。mock 环境用的 torch
（本机 2.5.1）**没有 `torch.accelerator`** → 真函数调用即 ``AttributeError``。
故不能"让真函数自己跑"，必须 monkey-patch 掉它。

★修正记录（2026-09-18，验证代理 FAIL-1 后由主代理亲验重写）：

原实装造了一个**独立的 `mock_hcom/uuid.py::_generate_uuid()`**（按 ``MOCK_HOST_ID`` +
``RANK`` 键控），与本契约**三处不符**：① 函数名错（真名 `npu_generate_uuid`）；
② 位置错（应在 `npu_ipc_engine` 模块内被 patch，不是提供新模块）；
③ 派生依据错（应走 device index + `ASCEND_RT_VISIBLE_DEVICES`，非 `RANK`）。
且该模块**零接入**（`bootstrap.py` 未调用、`mock_hcom/__init__.py` 未导出）→ 完全无效。
现重写为 monkey-patch 形态并接入 `install()`。
"""

from __future__ import annotations

import os
from functools import lru_cache

# 真实现所在模块（patch 目标）
_NPU_IPC_MODULE = "vllm_ascend.distributed.weight_transfer.npu_ipc_engine"

_INSTALLED = False


def _mock_host_ip() -> str:
    """mock host IP（可用 ``MOCK_HOST_IP`` 覆盖；默认取 hostname 解析）。"""
    env = os.environ.get("MOCK_HOST_IP")
    if env:
        return env
    import socket

    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _mock_current_device_index() -> int:
    """mock 的"当前逻辑 device index"。

    ★对齐 ``torch.accelerator.current_device_index()`` 的语义：mock 下按
    ``MOCK_DEVICE_INDEX``（默认 0）提供；再经 ``ASCEND_RT_VISIBLE_DEVICES``
    映射成物理 chip id —— 与真实现的推导链**逐字一致**。
    """
    return int(os.environ.get("MOCK_DEVICE_INDEX", "0"))


def npu_generate_uuid() -> str:
    """mock 版 ``npu_generate_uuid``：**推导链与真实现逐字对齐**。

    Returns:
        形如 ``{host_ip}-{physical_chip_id}`` 的字符串。
    """
    logical_device = _mock_current_device_index()
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)
    if visible_devices:
        physical_device = int(visible_devices.split(",")[logical_device].strip())
    else:
        physical_device = logical_device
    return f"{_mock_host_ip()}-{physical_device}"


def install() -> None:
    """把 ``npu_ipc_engine.npu_generate_uuid`` 换成 mock 版（幂等）。

    ``vllm_ascend`` 未装时静默跳过（与 ``bypass.py`` 一致的容错策略——
    bootstrap 早期该模块可能尚不可导入）。
    """
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        import importlib

        mod = importlib.import_module(_NPU_IPC_MODULE)
    except (ImportError, ModuleNotFoundError):
        return
    if hasattr(mod, "npu_generate_uuid"):
        # 清 lru_cache：若真实现已被调用过一次，其缓存值会被沿用
        cached = getattr(mod.npu_generate_uuid, "cache_clear", None)
        if cached is not None:
            cached()
        mod.npu_generate_uuid = npu_generate_uuid  # type: ignore[assignment]
        _INSTALLED = True


def is_installed() -> bool:
    return _INSTALLED


def clear_cache() -> None:
    """清 mock 侧缓存（本实现无 lru_cache；保留接口供测试对称调用）。"""
    return None


__all__ = ["npu_generate_uuid", "install", "is_installed", "clear_cache"]