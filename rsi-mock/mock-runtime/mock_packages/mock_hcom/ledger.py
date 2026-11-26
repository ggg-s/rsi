"""E3：HCCL 组生命周期记账（CV4 依赖）。

**为什么需要账本**（doc 35 CP29-CP33 + doc 37 §5 E3）：

真 vllm-ascend 的 sleep/wakeup 会**销毁再重建** HCCL 组（`sleep_mem_optimized.py:52`
``self.hccl.sleep()`` → `:61` ``self.hccl.wakeup()``），其真实动机是**省显存**
（HCCL comm 的 workspace 占 HBM）。mock 下没有真 HBM，但**这个"销毁→重建"的
执行次数必须与硬件一致**（C13 决议：路径一致 + 执行次数也一致）——
否则 sleep/wakeup 的**缺组/漏重建 bug 会被 mock 掩盖**（真机表现为通信挂死，
mock 表现为"一切正常"）。

⟹ 本账本把"组的 create/destroy/restore/refresh 次数"记成可断言的数字，
供 CV4 校验器（阶段 5）读出配平结果。

**★与真源码的挂点映射（主代理亲验，2026-09-18）**：

| 真调用点 | 文件:行 | 本账本动作 |
|---|---|---|
| ``HcclSleepWakeupManager.destroy_hccl()`` | `sleep_mem_optimized.py:146-152` | :meth:`destroy` 全部组 |
| ``HcclSleepWakeupManager.restore_hccl()`` | `sleep_mem_optimized.py:154-160` | :meth:`restore` 全部组 |
| ``HcclSleepWakeupManager.refresh_moe_hccl_groups()`` | `sleep_mem_optimized.py:162-170` | :meth:`refresh_moe` |
| ``HcclPgRegistry.acquire/release`` | `patch_distributed.py:69,200` | :meth:`create` / :meth:`destroy` |
| ``pyhccl_stub.py_hccl_comm_init_root_info`` / ``py_hccl_comm_destroy`` | `pyhccl_stub.py:46,92` | :meth:`create` / :meth:`destroy`（comm 级） |

★**不实现"真销毁/真重建"**：真销毁要 ``torch.distributed.destroy_process_group``，
mock 下无真 PG；本账本只**记账**，不改真源码任何一行（Python 业务逻辑 0 修改）。
"""

from __future__ import annotations

import threading
from typing import Iterable

__all__ = ["HcclGroupLedger", "get_ledger", "reset_ledger", "install_hooks"]

# 进程级单例（真源码的组是"全局有序"创建的，见 patch_distributed.py:65-67 的
# "Coordinator construction must remain process-serial and globally ordered"）
_LEDGER: "HcclGroupLedger | None" = None
_SINGLETON_LOCK = threading.Lock()


class HcclGroupLedger:
    """HCCL 组生命周期账本（CV4 依据）。

    记账三个维度：
    - ``groups``：当前活跃组（``comm_name -> rank 集合``）
    - ``_ledger``：全部事件流水（``(op, name, balance)``），供 CV4 读
    - ``counts``：各类事件的累计次数，供"执行次数与硬件一致"的判据直接断言
    """

    def __init__(self) -> None:
        self.groups: dict[str, set[str]] = {}
        self._lock = threading.Lock()
        self._ledger: list[tuple[str, str, int]] = []
        self.counts: dict[str, int] = {
            "create": 0, "destroy": 0, "restore": 0, "refresh_moe": 0,
        }
        # 被销毁的组暂存 → restore 时复原（真 restore_hccl 是"原地重建"）
        self._destroyed: dict[str, set[str]] = {}

    # ---------- 基本操作 ----------

    def create(self, name: str, ranks: Iterable[str]) -> None:
        """建组（真：``HcclPgRegistry.acquire`` / ``torch.distributed.new_group``）。"""
        with self._lock:
            self.groups[name] = set(ranks)
            self.counts["create"] += 1
            self._ledger.append(("create", name, len(self.groups)))

    def destroy(self, name: str) -> None:
        """销毁组（真：``HcclPgRegistry.release`` / ``destroy_process_group``）。"""
        with self._lock:
            ranks = self.groups.pop(name, None)
            if ranks is not None:
                # 记住 rank 集合，供 restore 复原（真 restore_hccl 用
                # `_init_device_groups` 重建同一个组）
                self._destroyed[name] = ranks
            self.counts["destroy"] += 1
            self._ledger.append(("destroy", name, len(self.groups)))

    def restore(self, name: str, ranks: Iterable[str] | None = None) -> None:
        """重建组（真：``GroupCoordinatorPatch.restore_hccl``）。

        Args:
            name: 组名。
            ranks: rank 集合；``None`` 时用 :meth:`destroy` 时记住的集合复原。
        """
        with self._lock:
            if ranks is None:
                ranks = self._destroyed.pop(name, set())
            self.counts["restore"] += 1
        self.create(name, ranks)

    def refresh_moe(self, names: Iterable[str], ranks: Iterable[str]) -> None:
        """重算 MoE 组集合（真：``HcclSleepWakeupManager.refresh_moe_hccl_groups``）。

        ★真实现遍历 ``_MoECommMethods`` 里每个 dispatcher 调 ``refresh_hccl_group()``
        ——即"把 MoE 的 all_to_all 组重建一遍"。本函数按给定组名逐个 create 复刻该效果。
        """
        names = list(names)
        with self._lock:
            self.counts["refresh_moe"] += 1
        for n in names:
            self.create(n, ranks)

    # ---------- 查询 ----------

    def balance(self) -> int:
        """当前活跃组数（"配平"判据：sleep 后必为 0）。"""
        with self._lock:
            return len(self.groups)

    def sleep_all(self) -> int:
        """``hccl.sleep()``：销毁全部活跃组，返回销毁数（对齐真返回值语义）。"""
        with self._lock:
            names = list(self.groups)
        for n in names:
            self.destroy(n)
        return len(names)

    def wakeup_all(self) -> int:
        """``hccl.wakeup()``：复原全部被销毁的组，返回复原数。"""
        with self._lock:
            names = list(self._destroyed)
        for n in names:
            self.restore(n)
        return len(names)

    def events(self) -> list[tuple[str, str, int]]:
        """事件流水副本（CV4 读；防外部改动内部状态）。"""
        with self._lock:
            return list(self._ledger)

    def snapshot(self) -> dict[str, object]:
        """一站式快照（供测试与 CV4 断言）。"""
        with self._lock:
            return {
                "balance": len(self.groups),
                "groups": {k: sorted(v) for k, v in self.groups.items()},
                "counts": dict(self.counts),
                "events": list(self._ledger),
            }


def get_ledger() -> HcclGroupLedger:
    """取进程级单例账本（懒建，线程安全）。"""
    global _LEDGER
    with _SINGLETON_LOCK:
        if _LEDGER is None:
            _LEDGER = HcclGroupLedger()
        return _LEDGER


def reset_ledger() -> None:
    """重置单例（仅供测试）。"""
    global _LEDGER
    with _SINGLETON_LOCK:
        _LEDGER = None


_HOOKED = False
_ORIG_FUNCS: dict[str, object] = {}


# ★★CP52（I2，2026-09-22）：HCCL 超时/失败注入。
#
# **真契约**（亲验 `vllm_ascend/distributed/device_communicators/
# pyhccl_wrapper.py:213-216`）：，真源码对所有 HCCL 调用都走：
#
#     def HCCL_CHECK(self, result: hcclResult_t):
#         if result != 0:
#             raise RuntimeError(f"HCCL error: {self.hcclGetErrorString(result)}")
#
# ↹ mock 只需让被包装的 comm-init/destroy **返非 0 码**，
# 上层 vllm 自己会 raise（不替它决定重建 —— §8c.1 契约 4）。
#
# **环境变量**（命名对齐 §8c.1 与 SR7.5 风格）：
#   - ``MOCK_INJECT_HCCL_TIMEOUT_AT_CALL=N``：第 N 次调用注入超时
#   - ``MOCK_INJECT_HCCL_TIMEOUT_SEC=S``：存在性开关（同时让注入点
#     记录这个时长，供上层超时语义对照）
#
# **返回的错误码**：``HCCL_E_TIMEOUT`` 用值 **7**（真机
# ``hcclResult_t`` 枚举里超时类错误）。★用非 0 即可触发
# 真源码 raise；选 7 是为了日志里能与"超时"对上号。
_HCCL_E_TIMEOUT = 7


def _inject_hccl_fault(stage: str, n_ranks, rank) -> int | None:
    """按 env 向 comm-``stage``（init/destroy）注入超时码。

    Args:
        stage: ``"init"`` 或 ``"destroy"``。
        n_ranks: 组大小（init 时有效；destroy 无）。
        rank: 本 rank（init 时有效；destroy 无）。

    Returns:
        非 0 错误码（命中时）；``None`` 表示不注入。
        ★未设 ``MOCK_INJECT_HCCL_TIMEOUT*`` 时恒返 ``None``（§8c.1 契约 1）。
    """
    import os

    name = f"hccl_timeout_{stage}"
    # 存在性开关：两个 env 任一出现即代表"开这个注入"。
    enabled = (
        os.environ.get("MOCK_INJECT_HCCL_TIMEOUT_AT_CALL") not in (None, "")
        or os.environ.get("MOCK_INJECT_HCCL_TIMEOUT_SEC") not in (None, "")
        or os.environ.get(f"MOCK_INJECT_HCCL_TIMEOUT_{stage.upper()}_AT_CALL")
        not in (None, "")
    )
    if not enabled:
        return None
    try:
        from mock_inject import faults  # type: ignore
    except Exception:  # noqa: BLE001 - 框架不在场 ↹ 不注入
        return None

    secs = os.environ.get("MOCK_INJECT_HCCL_TIMEOUT_SEC") or "?"

    # ★计数键用**通用名**（`hccl_timeout`），env 也用通用名 —— 这样
    #   `MOCK_INJECT_HCCL_TIMEOUT_AT_CALL` 同时管 init+destroy（§8c.2 只定义了
    #   通用 `MOCK_INJECT_HCCL_TIMEOUT_SEC`，无 stage 限定）。
    #   stage 专属 AT_CALL（`_INIT_AT_CALL` / `_DESTROY_AT_CALL`）为**扩展**，
    #   命中判据各自独立（互不消耗对方的计数）。
    hit = False
    stage_at = os.environ.get(f"MOCK_INJECT_HCCL_TIMEOUT_{stage.upper()}_AT_CALL")
    if stage_at not in (None, ""):
        try:
            hit = faults.tick(f"hccl_timeout_{stage}", at_call=int(stage_at))
        except ValueError:
            hit = False
    else:
        # ★`_SEC` / 通用 `_AT_CALL` 都是"本体未设、只给后缀"的形态 —— 此时
        #   `faults.tick("hccl_timeout")` 会因找不到 `MOCK_INJECT_HCCL_TIMEOUT`
        #   本体而判"没开"。故存在性开关已判过（`enabled`）时，显式给 `at_call=1`
        #   让 tick 走"第 1 次命中"路径。
        generic_at = os.environ.get("MOCK_INJECT_HCCL_TIMEOUT_AT_CALL")
        if generic_at not in (None, ""):
            try:
                hit = faults.tick("hccl_timeout", at_call=int(generic_at))
            except ValueError:
                hit = False
        else:
            hit = faults.tick("hccl_timeout", at_call=1)

    if hit:
        who = f"comm({n_ranks},{rank})" if n_ranks is not None else "comm"
        faults.log_injected(
            "hccl_timeout",
            f"{stage} {who} 返超时码 {_HCCL_E_TIMEOUT}"
            f"（SEC={secs}）↹ 真源码 HCCL_CHECK 会 raise",
        )
        return _HCCL_E_TIMEOUT
    return None


def install_hooks(pyhccl_stub) -> None:
    """把账本挂到 ``pyhccl_stub`` 的 comm init/destroy 上（幂等）。

    ★**必须挂到"实际被调用的那份 dict"**（2026-09-18 对抗审查 A1 亲验 CONFIRMED，
    这是本模块第一版的**致命缺陷**）：

    真源码 `pyhccl_wrapper.py:177-208` 的语义是——

    ```python
    if so_file not in HCCLLibrary.path_to_dict_mapping:
        _funcs = {}                            # 新建 dict
        for func in exported_functions: ...    # 从 .so 取真 C 函数
        HCCLLibrary.path_to_dict_mapping[so_file] = _funcs
    self._funcs = HCCLLibrary.path_to_dict_mapping[so_file]   # ← 引用该 dict
    ```

    所有 HCCL 调用走 ``self._funcs["HcclCommInitRootInfo"](...)``（`:226`）/
    ``self._funcs["HcclCommDestroy"](comm)``（`:253`）。

    而 ``pyhccl_stub.install()``（本包 `:129-133`）走的是：
    ``mapping[fake_path] = dict(_PY_FUNCS)`` —— **浅拷贝**。
    ⟹ 之后只 patch 模块属性 `pyhccl_stub.py_hccl_comm_init_root_info` 或
    in-place 改 `_PY_FUNCS`，**都不会影响那份拷贝** ⟹ 真调用链上的账本恒为 0
    （S3-1 判据退化成"平凡真"）。

    ★正确做法：同时 patch **三处**——
    ① `HCCLLibrary.path_to_dict_mapping[fake_path]`（真调用链的**唯一入口**）
    ② `pyhccl_stub._PY_FUNCS`（供后续 `install()` 拷贝时带上挂钩）
    ③ `pyhccl_stub` 模块属性（供直接 `from ... import py_hccl_comm_init_root_info`）

    ★comm name 的构造：真 ``HcclCommInitRootInfo(n_ranks, root_info, rank, comm)``
    无显式组名 ⟹ 用 ``f"comm_{n_ranks}_{rank}"`` 作账本组名（**稳定可复现**，
    便于 CV4 断言"同一个组被重建"）。
    """
    global _HOOKED
    if _HOOKED:
        return

    # ★防"重复包装"（2026-09-18 实战踩坑：RecursionError）：
    # 若模块属性已是**我们包装过的**函数，绝不能把它当成"原函数"存进
    # `_ORIG_FUNCS` —— 否则 `_ledgered_init` 调 `_ORIG_FUNCS["init"]` 会调到
    # 它自己 → 无限递归。测试 fixture 会重置 `_HOOKED`（为验 install 真执行），
    # 但 `_ORIG_FUNCS` 是模块级的、跨测试存活 ⟹ 必须在此处识别并复用真正的原函数。
    cur_init = pyhccl_stub.py_hccl_comm_init_root_info
    cur_destroy = pyhccl_stub.py_hccl_comm_destroy
    if getattr(cur_init, "_mock_ledgered", False):
        if "init" in _ORIG_FUNCS:
            pass  # 已有真原函数，复用（不覆盖）
        else:
            _ORIG_FUNCS["init"] = getattr(cur_init, "_mock_orig", None) or cur_init
    else:
        _ORIG_FUNCS["init"] = cur_init
    if getattr(cur_destroy, "_mock_ledgered", False):
        if "destroy" not in _ORIG_FUNCS:
            _ORIG_FUNCS["destroy"] = getattr(cur_destroy, "_mock_orig", None) or cur_destroy
    else:
        _ORIG_FUNCS["destroy"] = cur_destroy

    # 把"真原函数"记录到包装函数上，供上述识别逻辑使用
    _true_init = _ORIG_FUNCS["init"]
    _true_destroy = _ORIG_FUNCS["destroy"]

    def _comm_key(comm) -> str | None:
        """从 comm 句柄反解出账本组名（★口径必须与 `pyhccl_stub` 的 handle 构造一致）。

        ★亲验修正（2026-09-18）：`pyhccl_stub.py_hccl_comm_init_root_info` 的构造是
        ``handle = ((rank & 0xFFFF) << 16) | (n_ranks & 0xFFFF)``
        —— **rank 在高 16 位、n_ranks 在低 16 位**。与此对应：
        ``n_ranks = handle & 0xFFFF`` / ``rank = (handle >> 16) & 0xFFFF``。
        （第一版把两者写反 → destroy 时算出错的组名 → 账本永不清零。）

        ★`_comm_handle` **复用** `pyhccl_stub` 的同一 helper（单一真相源）：
        真 `hcclComm_t = ctypes.c_void_p`，init 收 `byref`、destroy 收 `c_void_p`，
        两侧形态不同，该 helper 统一解出 handle。
        """
        from . import pyhccl_stub

        handle = pyhccl_stub._comm_handle(comm)
        if handle is None:
            return None
        n_ranks = handle & 0xFFFF
        rank = (handle >> 16) & 0xFFFF
        return f"comm_{n_ranks}_{rank}"

    def _ledgered_init(n_ranks: int, root_info, rank: int, comm) -> int:
        # ★闭包捕获真原函数（不用 `_ORIG_FUNCS[...]` 间接查——防被后续
        #   安装覆盖成包装函数导致自递归）
        ret = _true_init(n_ranks, root_info, rank, comm)
        # ★先调原函数（写入 handle）再读回，保证账本里的 handle 与真句柄一致
        from . import pyhccl_stub as _stub

        handle = _stub._comm_handle(comm)
        get_ledger().create(f"comm_{n_ranks}_{rank}",
                            {str(handle if handle is not None else rank)})
        # ★CP52（2026-09-22，I2）：HCCL 组重建超时注入。
        #   真契约（亲验 `pyhccl_wrapper.py:213-216`）：
        #       def HCCL_CHECK(self, result):
        #           if result != 0:
        #               raise RuntimeError(f"HCCL error: {self.hcclGetErrorString(result)}")
        #   上层 `self.HCCL_CHECK(self._funcs["HcclCommInitRootInfo"](...))`
        #   只判 ``!= 0`` ↹ mock 返回**非 0 码**即触发真源码 raise。
        #   ★注入点**在调原函数之后**——保证账本与句柄仍被正确记录，
        #   故障只改"返给上层的码"（符合 §8c.1 契约 4）。
        bad = _inject_hccl_fault("init", n_ranks, rank)
        return ret if bad is None else bad

    def _ledgered_destroy(comm) -> int:
        key = _comm_key(comm)
        if key is not None:
            get_ledger().destroy(key)
        ret = _true_destroy(comm)
        # ★CP52（I2）：destroy 侧同样可注入（真源码 `:253`
        #   也走 `HCCL_CHECK`）。用同一组 env，注入对象以 `"destroy"` 区分。
        bad = _inject_hccl_fault("destroy", None, None)
        return ret if bad is None else bad

    _ledgered_init._mock_ledgered = True       # type: ignore[attr-defined]
    _ledgered_init._mock_orig = _true_init     # type: ignore[attr-defined]
    _ledgered_destroy._mock_ledgered = True    # type: ignore[attr-defined]
    _ledgered_destroy._mock_orig = _true_destroy  # type: ignore[attr-defined]
    # 真源码查的是名字 → 挂钩后仍叫原名（无需改名）

    # ③ 模块属性（直接 import 的调用方）
    pyhccl_stub.py_hccl_comm_init_root_info = _ledgered_init
    pyhccl_stub.py_hccl_comm_destroy = _ledgered_destroy

    # ② `_PY_FUNCS`（后续 install() 拷贝时带上挂钩）
    funcs = getattr(pyhccl_stub, "_PY_FUNCS", None)
    if isinstance(funcs, dict):
        funcs["HcclCommInitRootInfo"] = _ledgered_init
        funcs["HcclCommDestroy"] = _ledgered_destroy

    # ① ★最关键：**真调用链**所在的那份 dict
    #    （`HCCLLibrary.path_to_dict_mapping[fake_path]`，`self._funcs` 引用它）
    try:
        from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
            HCCLLibrary,
        )

        from .hccl_intercept import fake_hccl_path

        for _path, _d in HCCLLibrary.path_to_dict_mapping.items():
            # 只改我们自己的假库路径（不动可能存在的真库映射）
            if _path == fake_hccl_path() or "mock" in str(_path).lower():
                if isinstance(_d, dict):
                    _d["HcclCommInitRootInfo"] = _ledgered_init
                    _d["HcclCommDestroy"] = _ledgered_destroy
    except (ImportError, ModuleNotFoundError, AttributeError):
        pass  # vllm_ascend 未装：mock_bootstrap 裸环境下正常

    _HOOKED = True


def uninstall_hooks() -> None:
    """还原挂钩（仅供测试）。"""
    global _HOOKED
    init = _ORIG_FUNCS.get("init")
    destroy = _ORIG_FUNCS.get("destroy")
    if init is not None and destroy is not None:
        try:
            from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
                HCCLLibrary,
            )

            from . import pyhccl_stub

            for _path, _d in HCCLLibrary.path_to_dict_mapping.items():
                if "mock" in str(_path).lower():
                    _d["HcclCommInitRootInfo"] = init
                    _d["HcclCommDestroy"] = destroy
            pyhccl_stub.py_hccl_comm_init_root_info = init   # type: ignore[assignment]
            pyhccl_stub.py_hccl_comm_destroy = destroy       # type: ignore[assignment]
            funcs = getattr(pyhccl_stub, "_PY_FUNCS", None)
            if isinstance(funcs, dict):
                funcs["HcclCommInitRootInfo"] = init
                funcs["HcclCommDestroy"] = destroy
        except (ImportError, ModuleNotFoundError, AttributeError):
            pass
    _HOOKED = False