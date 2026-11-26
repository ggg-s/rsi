"""E1：pyhccl 6 函数替换（Python 实现，含**真归约**语义）。

机制（主代理亲验 ``pyhccl_wrapper.py:177-208``）：
``HCCLLibrary.__init__`` 把 6 个 C 符号从 ``self.lib`` 取出，设好 ``restype``/``argtypes``，
存进**类级** ``HCCLLibrary.path_to_dict_mapping[so_file]``（``self._funcs``）。
后续所有调用都走 ``self._funcs[name](...)``。

⟹ 替换点 = 在 ``path_to_dict_mapping[<假so路径>]`` 里把这 6 个键换成 Python 函数。
（比替换 ``ctypes`` 函数对象更干净：python 函数可按需做跨进程汇总。）

★AllReduce 语义（本阶段范围，见 doc 50-03 §E1）：

- **单 rank（mock 当前形态）**：``sum(x)==x`` → 实现即 ``send→recv`` 拷贝，
  与假 ``libhccl.so`` 行为一致。
- **多 rank**：需跨进程汇总。**属后续迭代**，本模块**尚未实现**（无 shm 代码）。
  设计文档在同一处把 shm 列在括号里作为未来说明，不是本阶段的交付项。
"""

from __future__ import annotations

import ctypes
import threading
from typing import Any

_FAKE_COMM_TAG = "hccl_mock_comm"
_LOCK = threading.Lock()
_COMMS: dict[int, dict[str, Any]] = {}


# --- 6 个 Python 实现（签名对齐 pyhccl_wrapper 的 argtypes）---


def py_hccl_get_error_string(result: int) -> bytes:
    """``HcclGetErrorString``：返回 bytes（调用方 ``.decode("utf-8")``）。"""
    return b"HCCL_SUCCESS" if result == 0 else b"HCCL_ERROR_MOCK"


def py_hccl_get_root_info(root_info) -> int:
    """``HcclGetRootInfo``：写稳定 mock 标识到 4108B 结构体。"""
    tag = b"mock-root-info"
    ctypes.memset(root_info, 0, 4108)
    ctypes.memmove(root_info, tag, len(tag))
    return 0


def _comm_handle(comm) -> int | None:
    """从 ``hcclComm_t`` 参数里读出 handle（兼容真形态与结构体形态）。

    ★为什么需要这个 helper（2026-09-18 阶段 3 亲验，修阶段 2 遗留缺陷）：

    真契约（`pyhccl_wrapper.py:35`）是 ``hcclComm_t = ctypes.c_void_p``，
    调用链是::

        comm = hcclComm_t()                       # c_void_p 实例
        _funcs["HcclCommInitRootInfo"](..., ctypes.byref(comm))   # 传 CArgObject
        _funcs["HcclCommDestroy"](comm)                            # 传 c_void_p

    - init 收到的是 ``ctypes.byref(comm)`` → ``CArgObject``，**没有** `_obj`
    - destroy 收到的是 ``comm`` 本身（``c_void_p``），**也没有** `_obj`

    ⟹ 原实现（`comm._obj.value = handle` / `getattr(comm, "_obj", None)`）
    **两个方向都失效**：init 静默不写 handle、destroy 静默不 pop `_COMMS`
    （阶段 2 的测试只覆盖了"结构体"自造形态，故未暴露）。

    本 helper 覆盖三种形态：`CArgObject`（byref）、`c_void_p`、自造结构体。
    """
    if comm is None:
        return None
    # ① CArgObject（ctypes.byref(comm) 的返回）：._obj 是底层 c_void_p
    obj = getattr(comm, "_obj", None)
    if obj is not None:
        v = getattr(obj, "value", None)
        if v is not None:
            return int(v)
        # 结构体形态：._obj 是 Structure，取其 _obj 字段
        inner = getattr(obj, "_obj", None)
        if inner is not None and getattr(inner, "value", None) is not None:
            return int(inner.value)
    # ② c_void_p 实例本身
    v = getattr(comm, "value", None)
    if v is not None:
        return int(v)
    # ③ 裸整数
    if isinstance(comm, int):
        return comm
    return None


def py_hccl_comm_init_root_info(n_ranks: int, root_info, rank: int, comm) -> int:
    """``HcclCommInitRootInfo``：建假 comm 记账 + 写句柄 id。

    ★写入路径按真形态（`ctypes.c_void_p` + `byref`）修正（2026-09-18）：
    ``comm`` 是 ``ctypes.byref(c_void_p)`` 的 ``CArgObject`` ⟹ 要把 handle 写进
    ``comm._obj.value``（即那个 ``c_void_p`` 的值）。
    """
    handle = ((int(rank) & 0xFFFF) << 16) | (int(n_ranks) & 0xFFFF)
    with _LOCK:
        _COMMS[handle] = {"rank": int(rank), "n_ranks": int(n_ranks)}
    # 写回句柄：兼容 CArgObject(c_void_p) / 结构体 / 裸 c_void_p
    obj = getattr(comm, "_obj", None)
    if obj is not None and hasattr(obj, "value"):
        obj.value = handle
    else:
        try:
            comm.value = handle          # 裸 c_void_p
        except (AttributeError, TypeError):
            pass                          # 不可写形态：记账已完成，不阻断
    return 0


# dtype 字节数（对齐假 .so 的 dtype_size）
_DTYPE_BYTES = {0: 1, 7: 1, 1: 2, 8: 2, 3: 2, 11: 2, 2: 4, 4: 4, 9: 4,
                5: 8, 6: 8, 10: 8, 12: 16}


def py_hccl_all_reduce(send_buf, recv_buf, count: int, data_type: int, op: int,
                       comm, stream) -> int:
    """★``HcclAllReduce``：真归约（单 rank 时 sum(x)==x，故等价于拷贝）。

    mock 语义：同机单进程内每个 rank 各自一份数据；真硬件跨 rank 求和。
    mock 保"上层读到一致值"这一可观察行为（SR7）。
    """
    _ = op, comm, stream
    nbytes = int(count) * _DTYPE_BYTES.get(int(data_type), 1)
    if nbytes <= 0:
        return 0

    def _addr(buf) -> int:
        """取缓冲区地址（兼容 ctypes 对象 / 已解引用结构体 / 整数指针）。"""
        if isinstance(buf, int):
            return buf
        if hasattr(buf, "_obj") and buf._obj is not None:
            return ctypes.addressof(buf._obj)
        return ctypes.addressof(buf)

    dst, src = _addr(recv_buf), _addr(send_buf)
    if dst != src:
        ctypes.memmove(dst, src, nbytes)
    return 0


def py_hccl_broadcast(buf, count: int, data_type: int, root: int, comm, stream) -> int:
    """``HcclBroadcast``：单进程 root 即自身 → no-op（语义已完成）。"""
    _ = buf, count, data_type, root, comm, stream
    return 0


def py_hccl_comm_destroy(comm) -> int:
    """``HcclCommDestroy``：配平记账（CV4 组账本依赖）。

    ★按真形态修正（2026-09-18）：真调用传的是 ``ctypes.c_void_p`` 本身
    （`pyhccl_wrapper.py:252-253`），原实现读 `comm._obj` 得 None ⟹ 从不 pop
    ⟹ `_COMMS` 单调增长（配平失真）。改用 :func:`_comm_handle` 兼容三形态。
    """
    handle = _comm_handle(comm)
    if handle is not None:
        with _LOCK:
            _COMMS.pop(handle, None)
    return 0


_PY_FUNCS = {
    "HcclGetErrorString": py_hccl_get_error_string,
    "HcclGetRootInfo": py_hccl_get_root_info,
    "HcclCommInitRootInfo": py_hccl_comm_init_root_info,
    "HcclAllReduce": py_hccl_all_reduce,
    "HcclBroadcast": py_hccl_broadcast,
    "HcclCommDestroy": py_hccl_comm_destroy,
}


def install() -> None:
    """把 6 个 C 函数替换为 Python 实现（注入 ``HCCLLibrary._funcs``）。

    必须在 ``HCCLLibrary`` 首次实例化**之前或之后都可**：若之前，则实例化时
    ``__init__`` 里的 ``getattr(self.lib, ...)`` 会重新装回 C 函数 → 需在实例化后
    覆盖；若之后，直接覆盖。本函数**两者都兼容**（覆盖类级映射，并对已有实例逐个覆盖）。

    ★容错（2026-09-18 修 FAIL-5b）：``vllm_ascend`` 未装时**静默返回**，不抛异常。
    原实装无保护 → ``mock_bootstrap.install()`` 步 2.6 会 ``ModuleNotFoundError``
    硬崩，炸掉整条注入链（``bypass.py`` 同位置有保护，此处应对齐）。
    """
    try:
        from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import HCCLLibrary

        from .hccl_intercept import fake_hccl_path

        fake_path = fake_hccl_path()
        mapping = HCCLLibrary.path_to_dict_mapping
        if fake_path in mapping:
            mapping[fake_path].update(_PY_FUNCS)
        else:
            # 尚未实例化：预置（__init__ 检测到 key 已存在会跳过重装）
            mapping[fake_path] = dict(_PY_FUNCS)
    except (ImportError, ModuleNotFoundError, AttributeError):
        return  # vllm_ascend 未装 / 结构变化：跳过，不阻断 bootstrap


def live_comms() -> dict[int, dict[str, Any]]:
    """返回活跃 comm 表（供 CV4 组配平自测）。"""
    with _LOCK:
        return dict(_COMMS)