"""F6：补 ``torch.distributed.is_hccl_available``（真 torch_npu 抬高 torch 后端时注入）。

## 为什么需要（亲验）

`vllm_ascend/model_loader/netloader/executor/netloader_pg.py:25`
**模块级** ``from torch.distributed import ProcessGroup, is_hccl_available``
⟹ 取不到符号即 **ImportError**（不是可容错的属性访问）。
消费点 `:70` ``if not is_hccl_available(): raise RuntimeError("HCCL is not available")``。

真 torch（含 2.10.0+cpu）只提供 ``is_nccl_available``；``is_hccl_available``
是 **torch_npu 装好后由 torch_npu 注入**的。本机无 vllm/vllm-ascend 真包
⟹ 该 import 永不执行 ⟹ 缺陷不外显（阶段 7 容器内实测）。

## 语义判据（★为什么返 True 而不是 False）

本 mock 的定位是「**HCCL 装好且可用**」：
- 假 ``libhccl.so`` 已编译（aarch64，容器内现编）并经 ``hccl_intercept`` 两层重定向
- ``pyhccl_stub`` 已把 6 个 C 函数替换为 Python 实现（含真归约）
- ``ledger`` 已在组生命周期上记账（CV4 依据）

若返 ``False``，真源码 `:70` 会 **raise**，netloader 路径整条断掉 ——
那是"mock 少做了一层"，不是"真硬件不支持"。返 ``True`` 才与
「执行次数和硬件一样」（C13/SR15）一致。

## 第二件事：注册 ``hccl`` 后端（★否则 ``init_process_group("hccl")`` 直接断言失败）

真 torch（含 2.10.0+cpu）的 ``distributed_c10d.py:1986`` 判
``if backend not in Backend.backend_type_map: raise AssertionError(f"Unknown backend type {backend}")``。
``hccl`` 进表靠 **torch_npu 的 C 扩展**（随 ``libascend_hal.so`` 加载时注册）
——本容器无 CANN ⟹ **永不注册** ⟹ TP=2 起 worker 时
``init_process_group(backend="hccl")`` 必炸（容器内实测）。

torch 官方为此提供了正规 Python 接口（`distributed_c10d.py:308` 注释：
"used by 3rd party ``ProcessGroup`` extension to register new backends"）：

    Backend.register_backend(name, func, devices=[...])

⟹ 我们在 mock 侧仿 torch_npu 做等价注册：
`Backend.register_backend("hccl", _hccl_creator, devices=["npu"])`。

★creator 契约（`distributed_c10d.py:2114-2122`，``extended_api=False`` 分支）：

    backend_class = creator_fn(store, rank, size, timeout)

返回值被当作 `backend_class` 使用（类型注解
`backend_class: torch._C._distributed_c10d.Backend`）。
"""

from __future__ import annotations

_installed = False

# 组账本：backend_class 实例按 (rank, group_name) 登记，供 CV4 校验器与
# `mock_hcom.ledger` 对照（mock 的 HCCL 组生命周期记账入口）。
_LIVE_BACKENDS: dict[str, object] = {}


def install() -> None:
    """补 ``torch.distributed.is_hccl_available`` + 注册 ``hccl`` 后端（幂等）。"""
    global _installed
    if _installed:
        return

    try:
        import torch.distributed as dist
    except ImportError:
        return

    if not hasattr(dist, "is_hccl_available"):
        dist.is_hccl_available = _is_hccl_available  # type: ignore[attr-defined]

    # ★注册 hccl 后端（缺失才注册；真 torch_npu 在场时它已注册，不覆盖）
    try:
        from torch.distributed.distributed_c10d import Backend

        if "HCCL" not in getattr(Backend, "_plugins", {}):
            # ★必须同时挂 **cpu**：mock 的张量实际落在 cpu（阶段 3 已知事实——
            #   `torch.empty(2, device="npu").device.type == "cpu"`）⟹
            #   `all_reduce(t)` 时 torch 按**张量设备**（cpu）查 backend 表，
            #   只挂 `npu` 会报
            #   ``RuntimeError: No backend type associated with device type cpu``
            #   （容器内实测）。
            #   真机 torch_npu 下张量真在 npu ⟹ 只挂 npu 即够；mock 两者都挂。
            Backend.register_backend("hccl", _hccl_creator, devices=["npu", "cpu"])
    except Exception:
        # torch 版本差异导致注册签名不同时不致命：真 torch_npu 在场时本步不需要
        pass

    _installed = True


def _is_hccl_available() -> bool:
    """HCCL 后端是否可用。mock 下恒 ``True``（理由见模块 docstring）。"""
    return True


def _hcomm_methods(pg_name: str, rank: int, size: int) -> dict:
    """造 HCCL 专有方法面（挂在双载体上，两处同一语义）。

    ★为什么需要：`ProcessGroupGloo` 只有通用集合通信面，缺 HCCL 专有符号。
    vllm-ascend 有 **10+ 处**取 HCCL 通信域名字，两种取法都出现：
    - **取 backend**（多数）：`group._get_backend(torch.device("npu")).get_hccl_comm_name(r)`
      —— `token_dispatcher.py:109,148,472`、`linear_op.py:452,560`、
      `allreduce_rmsnorm_fusion_pass.py:44,93`、`w4a8.py:374`、`w8a8_dynamic.py:180`
    - **取 group**（少数）：`linear_op.py:454` `group.get_hccl_comm_name(rank)`
    缺任一形态即 `AttributeError: ... has no attribute 'get_hccl_comm_name'`
    （容器内实测，TP=2 worker 初始化阶段）。

    ★返回值语义：HCCL 通信域名字符串。mock 给**稳定可辨识**的名字
    （`hccl_<rank>_<size>_<id>_r<rank_id>`）——真源码只把它当不透明 key 传给
    `torch_npu` 的 MoE op（`"group_ep": self.moe_all_to_all_group_name`），
    mock 侧不解析其内容。
    """
    def get_hccl_comm_name(rank_id: int = 0, init_comm: bool = True) -> str:
        return f"{pg_name}_r{rank_id}"

    def get_comm_hccl_info(*args, **kwargs):
        return {"comm_name": pg_name, "rank": rank, "size": size}

    return {
        "get_hccl_comm_name": get_hccl_comm_name,
        "get_comm_hccl_info": get_comm_hccl_info,
    }


def _make_gloo_with_hccl(store, rank: int, size: int, timeout):
    """造**可挂属性的真 `c10d::Backend`**（`ProcessGroupGloo` 的 Python 子类）。

    ★★本函数是 F12 的正解，根因链（2026-09-20 容器内逐条亲验）：

    **① 为什么不能往真 `ProcessGroupGloo` 实例上挂方法**
      开局方案是 `pg.get_hccl_comm_name = fn`，但实测报
      ``AttributeError: 'torch._C._distributed_c10d.ProcessGroupGloo' object
      has no attribute 'get_hccl_comm_name'``，且 `hasattr(pg, "__dict__") == False`
      —— pybind 实例**没有 `__dict__`**，Python 侧**无法**设实例属性。
      （F9 对 `torch._C._get_accelerator` 的成功不能推广：那是**模块属性**，
      模块有 `__dict__`；此处是**实例属性**，pybind 类型不允许。）
      ★该赋值被 `except Exception: pass` 静默吞掉 ⟹ 症状表现为"加了代码没效果"。

    **② 为什么不能自写纯 Python 类**
      `_register_backend(pg, device, BackendType, backend)` pybind 签名要求第 4
      参数是真 `c10d::Backend`，纯 Python 对象一律
      ``TypeError: incompatible function arguments``。

    **③ 正解 = 继承 `ProcessGroupGloo`**
      亲验 `class _G(ProcessGroupGloo)` 可被子类化，子类实例
      **既有 `__dict__`（可挂 `get_hccl_comm_name`），又是真 `c10d::Backend`
      子类（过 `_register_backend` 类型检查）** ⟹ 两难同时破解。

    Args:
        store: ``PrefixStore``（torch 传入）。
        rank: 组内 rank。
        size: 组大小。
        timeout: ``datetime.timedelta``。

    Returns:
        子类实例（真 `c10d::Backend` 语义 + 已挂 HCCL 方法面）。
    """
    import datetime as _dt

    from torch._C._distributed_c10d import ProcessGroupGloo

    class _GlooBackendWithHCCL(ProcessGroupGloo):
        """`ProcessGroupGloo` + HCCL 专有方法面（挂实例属性，子类有 `__dict__`）。"""

        def __init__(self, store, rank, size, timeout):
            super().__init__(store, rank, size, timeout)
            for name, fn in _hcomm_methods(
                    f"hccl_{rank}_{size}_{id(self)}", rank, size).items():
                setattr(self, name, fn)

    return _GlooBackendWithHCCL(
        store, rank, size, timeout or _dt.timedelta(seconds=1800)
    )


def _hccl_creator(store=None, rank: int = 0, size: int = 1, timeout=None):
    """``Backend.register_backend("hccl", ...)`` 的 creator。

    ★★返回**`_MockHCCLProcessGroup` 实例**（`ProcessGroup` Python 子类），
    理由是两条硬约束必须**同时**满足（2026-09-20 容器内逐条亲验）：

    **约束 1 — torch 只在 `:2135` 出口采纳"`ProcessGroup` 子类"**
    `distributed_c10d.py:2135`：

        if issubclass(type(backend_class), ProcessGroup):
            pg = backend_class          # ← 直接采用
            break                       # ← 且**跳出外层循环**

    返回**非** `ProcessGroup` 子类（如纯 gloo）⟹ 走不到此出口 ⟹ 外层 `pg`
    保持 `:1978` 预构造的 `ProcessGroup(prefix_store, rank, size)`，
    而它会 `pg._register_backend(device, CUSTOM, backend_class)` —— 这条**其实
    也能用**（gloo 过类型检查），故最初选了 gloo。但见约束 2。

    **约束 2 — `_get_backend()` 要能取到挂了 HCCL 方法的对象**
    本仓真源码多数形态是
    `group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)`
    （`token_dispatcher.py:472` 等 8 处）。`_get_backend` 返回的正是
    `_register_backend` 登记进去的那个对象 —— 若它是真 `ProcessGroupGloo`
    实例则**挂不了方法**（无 `__dict__`，见 `_make_gloo_with_hccl` ①）；
    若它是 `_GlooBackendWithHCCL` 子类则可挂。

    ★结论 = **双载体**：
    - **外层** 返回 `_MockHCCLProcessGroup`（`ProcessGroup` 子类）⟹ 满足约束 1，
      且它**自带** `get_hccl_comm_name` ⟹ 覆盖 `group.get_hccl_comm_name()`
      形态（`linear_op.py:454`）。
    - 子类 `__init__` 里**自行**调 `self._register_backend(device("npu"/"cpu"),
      CUSTOM, inner)`，其中 `inner` 是 `_GlooBackendWithHCCL`（也带方法）⟹
      覆盖 `group._get_backend(...).get_hccl_comm_name()` 形态。
      ★必须自注册：走 `:2135` 出口会**跳过 torch 自己的 `_register_backend`**
      ⟹ 不自补则 `all_reduce` 报
      ``RuntimeError: No backend type associated with device type cpu``（实测）。

    **★为什么 device 要同时挂 `npu` 与 `cpu`**：mock 张量实际落在 cpu
    （阶段 3 已知事实），`all_reduce(t)` 按**张量设备**查表 ⟹ 只挂 `npu` 会报
    "No backend type associated with device type cpu"（实测）。真机 torch_npu
    下张量真在 npu ⟹ 只挂 npu 即够；mock 两者都挂。

    ★真 torch_npu 环境：`hccl` 已由 C 扩展注册 ⟹ 本函数走不到（`install()` 有守卫）。

    Args:
        store: ``PrefixStore``（torch 传入）。
        rank: 组内 rank。
        size: 组大小。
        timeout: ``datetime.timedelta``（torch 传入）。

    Returns:
        `_MockHCCLProcessGroup` 实例（真 `ProcessGroup` 子类语义 + 已注册内层 backend）。
    """
    import torch
    pg = make_hccl_group(store, rank, size, timeout)
    global _LIVE_BACKENDS
    _LIVE_BACKENDS[f"{rank}/{id(store)}"] = pg
    return pg


def make_hccl_group(store, rank: int = 0, size: int = 1, timeout=None):
    """造带 HCCL 方法面的 `ProcessGroup` 子类实例（★两条构造路径的公共载体）。

    ★★为什么提为**公开工厂**（2026-09-20 F12）：真源码有**两条**起 hccl 组的路径，
    必须产出行为一致的对象 ——
    - 路径 1（torch 内部）：`init_process_group(backend="hccl")`
      → `Backend._plugins["HCCL"].creator_fn` → `_hccl_creator`（本模块）
    - 路径 2（vllm-ascend 直构）：`netloader_pg.py:130`
      `ProcessGroupHCCL(prefix_store, group_rank, group_size, pg_options)`
      → `mock_torch_npu.module_stub.ProcessGroupHCCL.__new__`
    两条都落到本函数，避免"一处挂方法另一处没挂"的形态不一致。

    Args:
        store: ``PrefixStore``（可为 None，此时不建内层 backend）。
        rank: 组内 rank。
        size: 组大小。
        timeout: ``datetime.timedelta`` 或 None。

    Returns:
        `_MockHCCLProcessGroup` 实例。
    """
    import torch
    from torch.distributed import ProcessGroup

    outer_name = f"hccl_{rank}_{size}"

    class _MockHCCLProcessGroup(ProcessGroup):
        """外层 group：`ProcessGroup` 子类（过 `:2135` 采纳）+ HCCL 方法面。"""

        def __init__(self, store, rank, size, timeout):
            super().__init__(int(rank), int(size))
            self._mock_rank = int(rank)
            self._mock_size = int(size)
            self._mock_inner = None
            for name, fn in _hcomm_methods(
                    f"{outer_name}_{id(self)}", int(rank), int(size)).items():
                setattr(self, name, fn)
            if store is None:
                return
            try:
                inner = _make_gloo_with_hccl(store, int(rank), int(size), timeout)
            except Exception:  # pragma: no cover - gloo 缺失的极端环境
                return
            self._mock_inner = inner
            bt = ProcessGroup.BackendType.CUSTOM
            for dev in ("npu", "cpu"):
                try:
                    self._register_backend(torch.device(dev), bt, inner)
                except Exception:  # pragma: no cover - 该 device 已注册
                    pass

    return _MockHCCLProcessGroup(store, rank, size, timeout)


def live_backends() -> dict:
    """返回当前存活的 mock HCCL 进程组（供测试/校验器观测）。"""
    return dict(_LIVE_BACKENDS)