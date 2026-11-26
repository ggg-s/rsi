"""只读诊断探针：切开「决策已产生、执行未走完」的断点（(b1) vs (b2)）。

任务 #299：worker 侧 offload 的 `get_finished` 结构性一定被调（MultiConnector
:311 逐个 c.get_finished），故 `launch_copy(is_store=True)` 没被调 ⟹ worker 收到的
`SimpleCPUOffloadMetadata.store_gpu_blocks` 为空（或 metadata is None）或更早守卫挡掉。

本探针**只读**（不改真源码、不改变量、不阻断），把决定 (b1)/(b2) 的关键量打出来：

  1. worker 侧 offload worker 的 `bind_connector_metadata`：
     - 每次被调的**调用序号** + 收到的 `store_event` / `len(store_gpu_blocks)` /
       `len(load_gpu_blocks)`。
  2. worker 侧 offload worker 的 `get_finished`：
     - 每次被调时 `self._connector_metadata` 是否 None；
     - 若非 None，则 `store_event` / `len(store_gpu_blocks)` / `load_event` /
       `len(load_gpu_blocks)`。
  3. `MultiConnector` 两侧的**子连接器顺序 + 类名**（判 `zip` 是否错位）：
     - 在 `bind_connector_metadata` / `get_finished` 里打印
       `[type(c).__name__ for c in self._connectors]`。

★落盘到 `MOCK_OFFLOAD_EXEC_PROBE_LOG`（默认 /tmp/offload_exec_probe.log），
  避免与 vllm 自身日志混淆、且容器 `/tmp` 外可读（生产别用 /tmp，见 CLAUDE.md）。
★本探针**不 raise / 不 return 改值**；任何异常只打一行告警后放行原调用。
"""

from __future__ import annotations

import os
import sys
import time

_LOG = os.environ.get("MOCK_OFFLOAD_EXEC_PROBE_LOG", "/tmp/offload_exec_probe.log")

_INSTALLED = False

# ★元探针：记录「我包装的那个 worker 类的身份」，供 connector 层比对
#   （判定 worker_handler 的类对象 = 我包的类对象，排除"同名不同对象"）。
_WRAPPED_WORKER_CLS_ID = None
_WRAPPED_WORKER_CLS_QUAL = None


def _log(msg: str) -> None:
    try:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}][pid={os.getpid()}] {msg}\n")
    except OSError:
        pass


def _import_offload_worker_cls():
    for modpath in (
        "vllm_ascend.simple_kv_offload.worker",                          # v0.23
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker",  # v0.30
        "vllm.v1.simple_kv_offload.worker",                              # 兜底
    ):
        try:
            mod = __import__(modpath, fromlist=["SimpleCPUOffloadNPUWorker"])
            cls = getattr(mod, "SimpleCPUOffloadNPUWorker", None)
            if cls is not None:
                _log(f"offload worker cls found: {modpath}.SimpleCPUOffloadNPUWorker")
                return cls
        except Exception as exc:  # noqa: BLE001
            _log(f"import {modpath} failed: {type(exc).__name__}: {exc}")
    return None


def _wrap_offload_worker(cls) -> None:
    if getattr(cls, "_exec_probe_wrapped", False):
        return

    orig_bind = cls.bind_connector_metadata
    orig_gf = cls.get_finished
    # ★记录被包装类的身份（供 connector 层比对）
    global _WRAPPED_WORKER_CLS_ID, _WRAPPED_WORKER_CLS_QUAL
    _WRAPPED_WORKER_CLS_ID = id(cls)
    _WRAPPED_WORKER_CLS_QUAL = f"{cls.__module__}.{cls.__qualname__}"

    def _bind(self, metadata):  # type: ignore[no-untyped-def]
        try:
            se = getattr(metadata, "store_event", "N/A")
            sgb = getattr(metadata, "store_gpu_blocks", None)
            le = getattr(metadata, "load_event", "N/A")
            lgb = getattr(metadata, "load_gpu_blocks", None)
            _log(
                "offload.bind: store_event=%s len(store_gpu_blocks)=%s "
                "load_event=%s len(load_gpu_blocks)=%s"
                % (se, (len(sgb) if sgb is not None else "None"),
                   le, (len(lgb) if lgb is not None else "None"))
            )
        except Exception as exc:  # noqa: BLE001
            _log(f"offload.bind probe err: {type(exc).__name__}: {exc}")
        return orig_bind(self, metadata)

    def _gf(self, finished_req_ids):  # type: ignore[no-untyped-def]
        try:
            md = getattr(self, "_connector_metadata", "MISSING")
            if md == "MISSING":
                _log("offload.gf: _connector_metadata attr MISSING")
            elif md is None:
                _log("offload.gf: _connector_metadata is None")
            else:
                sgb = getattr(md, "store_gpu_blocks", None)
                _log(
                    "offload.gf: store_event=%s len(store_gpu_blocks)=%s"
                    % (getattr(md, "store_event", "N/A"),
                       (len(sgb) if sgb is not None else "None"))
                )
        except Exception as exc:  # noqa: BLE001
            _log(f"offload.gf probe err: {type(exc).__name__}: {exc}")
        return orig_gf(self, finished_req_ids)

    cls.bind_connector_metadata = _bind
    cls.get_finished = _gf
    cls._exec_probe_wrapped = True  # type: ignore[attr-defined]
    _log("offload worker wrapped (bind_connector_metadata + get_finished)")


def _wrap_multi_connector() -> None:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
            MultiConnector,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"import MultiConnector failed: {type(exc).__name__}: {exc}")
        return
    if getattr(MultiConnector, "_exec_probe_wrapped", False):
        return

    orig_bind = MultiConnector.bind_connector_metadata

    def _bind(self, connector_metadata):  # type: ignore[no-untyped-def]
        try:
            names = [type(c).__name__ for c in self._connectors]
            sub = getattr(connector_metadata, "metadata", None)
            n_sub = len(sub) if sub is not None else "None"
            _log(f"multi.bind: children={names} n_meta={n_sub}")
        except Exception as exc:  # noqa: BLE001
            _log(f"multi.bind probe err: {type(exc).__name__}: {exc}")
        return orig_bind(self, connector_metadata)

    MultiConnector.bind_connector_metadata = _bind
    MultiConnector._exec_probe_wrapped = True  # type: ignore[attr-defined]
    _log("MultiConnector.bind_connector_metadata wrapped")


def _dynamic_wrap_runtime_worker_cls(wh_cls) -> bool:
    """★结构性兜底：把探针包装**落到运行时真正被调用的那个类对象**上。

    ★2026-10-13 教训（本探针核心发现）：`SimpleCPUOffloadNPUWorker` 可能
    **不止一个同名类对象**（不同 `__module__` / 不同 import 路径）——我在
    install 期按"猜的 import 路径"包的那个类，**不是** connector 运行时
    `self.worker_handler` 的真实类（`same_as_wrapped=False`）⟹ worker 层
    探针恒 0，而 connector 层照常打（因为 connector 层包对了）。
    ⟹ 不再靠"猜路径"，改为**在 connector 层拿到真实类后当场包**
    （同 CV7 的教训：宿主类必按运行核验，不按文件/印象猜）。
    """
    if getattr(wh_cls, "_exec_probe_wrapped", False):
        return False
    try:
        orig_bind = wh_cls.bind_connector_metadata
        orig_gf = wh_cls.get_finished
    except AttributeError:
        return False
    mod = getattr(wh_cls, "__module__", "?")
    tgt = sys.modules.get(mod)
    src = getattr(tgt, "__file__", "?") if tgt is not None else "?"

    def _bind(self, metadata):  # type: ignore[no-untyped-def]
        try:
            se = getattr(metadata, "store_event", "N/A")
            sgb = getattr(metadata, "store_gpu_blocks", None)
            le = getattr(metadata, "load_event", "N/A")
            lgb = getattr(metadata, "load_gpu_blocks", None)
            _log(
                "offload.bind[DYN]: store_event=%s len(store_gpu_blocks)=%s "
                "load_event=%s len(load_gpu_blocks)=%s"
                % (se, (len(sgb) if sgb is not None else "None"),
                   le, (len(lgb) if lgb is not None else "None"))
            )
        except Exception as exc:  # noqa: BLE001
            _log(f"offload.bind[DYN] probe err: {type(exc).__name__}: {exc}")
        return orig_bind(self, metadata)

    def _gf(self, finished_req_ids):  # type: ignore[no-untyped-def]
        try:
            md = getattr(self, "_connector_metadata", "MISSING")
            if md == "MISSING":
                _log("offload.gf[DYN]: _connector_metadata attr MISSING")
            elif md is None:
                _log("offload.gf[DYN]: _connector_metadata is None")
            else:
                sgb = getattr(md, "store_gpu_blocks", None)
                _log(
                    "offload.gf[DYN]: store_event=%s len(store_gpu_blocks)=%s"
                    % (getattr(md, "store_event", "N/A"),
                       (len(sgb) if sgb is not None else "None"))
                )
        except Exception as exc:  # noqa: BLE001
            _log(f"offload.gf[DYN] probe err: {type(exc).__name__}: {exc}")
        return orig_gf(self, finished_req_ids)

    wh_cls.bind_connector_metadata = _bind
    wh_cls.get_finished = _gf
    wh_cls._exec_probe_wrapped = True  # type: ignore[attr-defined]
    _log(
        "offload worker cls DYN-wrapped: module=%s file=%s id=%s qual=%s"
        % (mod, src, id(wh_cls), f"{mod}.{getattr(wh_cls, '__qualname__', '?')}")
    )
    return True


_DYN_WRAPPED_IDS: set[int] = set()

# 首次见到某真实 worker 类时把身份详情（module/file/id）完整打一次，避免刷屏
_SEEN_RUNTIME_CLS: set[tuple[int, int]] = set()


def _wrap_offload_connector() -> None:
    """★补上 connector 层探针（此前缺口 = offload.bind 恒 0 的所在地）。

    上游 `SimpleCPUOffloadConnector.bind_connector_metadata`(:124) 里有守卫
    `if self.worker_handler is not None:`(:129) 才转调 worker_handler；
    `get_finished`(:161) 同理。故本层能看到：
      - connector 是否真被 `MultiConnector` 调到；
      - `self.worker_handler` 是否为 None；
      - ★★`type(self.worker_handler)` 的**真实 module/file** ⟹ 并**当场包**
        真实类（不再靠猜 import 路径）。
    """
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (  # noqa: E501
            SimpleCPUOffloadConnector,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"import SimpleCPUOffloadConnector failed: {type(exc).__name__}: {exc}")
        return
    if getattr(SimpleCPUOffloadConnector, "_exec_probe_wrapped", False):
        return

    orig_bind = SimpleCPUOffloadConnector.bind_connector_metadata
    orig_gf = SimpleCPUOffloadConnector.get_finished

    def _bind(self, connector_metadata):  # type: ignore[no-untyped-def]
        try:
            wh = getattr(self, "worker_handler", "MISSING")
            se = getattr(connector_metadata, "store_event", "N/A")
            sgb = getattr(connector_metadata, "store_gpu_blocks", None)
            # ★元探针：worker_handler 的类身份 vs 我包装的类的身份
            if wh in ("MISSING", None):
                wh_id = wh_qual = wh
                wh_cls = None
            else:
                wh_cls = type(wh)
                wh_id = id(wh_cls)
                wh_qual = f"{wh_cls.__module__}.{wh_cls.__qualname__}"
            wh_bind = getattr(wh, "bind_connector_metadata", None) \
                if wh not in ("MISSING", None) else None
            same_cls = (wh_id == _WRAPPED_WORKER_CLS_ID)
            # ★★真实类的来源（决定性）：module + file
            wmod = getattr(wh_cls, "__module__", "?") if wh_cls else "?"
            wfile = "?"
            if wh_cls is not None:
                _m = sys.modules.get(wmod)
                wfile = getattr(_m, "__file__", "?") if _m is not None else "?"
            _log(
                "conn.bind: cls=%s worker_handler=%s(qual=%s,same_as_wrapped=%s) "
                "runtime_bind=%s store_event=%s len(store_gpu_blocks)=%s"
                % (type(self).__name__, wh_id, wh_qual, same_cls,
                   getattr(wh_bind, "__qualname__", wh_bind),
                   se, (len(sgb) if sgb is not None else "None"))
            )
            # ★REAL class 来源只在首次（本进程首次见到该类）打一次，避免刷屏
            key = (os.getpid(), wh_id)
            if wh_cls is not None and key not in _SEEN_RUNTIME_CLS:
                _SEEN_RUNTIME_CLS.add(key)
                _log("conn.bind: REAL class module=%s file=%s" % (wmod, wfile))
                _log("conn.bind: dumped once  wrapped_cls_id=%s wrapped_qual=%s"
                     % (_WRAPPED_WORKER_CLS_ID, _WRAPPED_WORKER_CLS_QUAL))
            # ★★结构性兜底：当场把真实运行时类也包上（只做一次）
            if wh_cls is not None and id(wh_cls) not in _DYN_WRAPPED_IDS:
                _DYN_WRAPPED_IDS.add(id(wh_cls))
                _dynamic_wrap_runtime_worker_cls(wh_cls)
        except Exception as exc:  # noqa: BLE001
            _log(f"conn.bind probe err: {type(exc).__name__}: {exc}")
        return orig_bind(self, connector_metadata)

    def _gf(self, finished_req_ids):  # type: ignore[no-untyped-def]
        try:
            wh = getattr(self, "worker_handler", "MISSING")
            _log("conn.gf: cls=%s worker_handler=%s"
                 % (type(self).__name__,
                    (type(wh).__name__ if wh not in ("MISSING", None) else wh)))
        except Exception as exc:  # noqa: BLE001
            _log(f"conn.gf probe err: {type(exc).__name__}: {exc}")
        return orig_gf(self, finished_req_ids)

    SimpleCPUOffloadConnector.bind_connector_metadata = _bind
    SimpleCPUOffloadConnector.get_finished = _gf
    SimpleCPUOffloadConnector._exec_probe_wrapped = True  # type: ignore[attr-defined]
    _log("SimpleCPUOffloadConnector wrapped (bind_connector_metadata + get_finished)")


def _wrap_copy_backend() -> None:
    """★断点精确定位：worker `get_finished` 之后的三段（launch_copy / daemon / op）。

    ★为什么（2026-10-13 第一手证据）：升级探针证明 worker 的 `bind`/`get_finished`
    **都收到** `store_gpu_blocks=61`（非空）⟹ 按 worker 源码 `if metadata.store_gpu_blocks:`
    必然调 `self._backend.launch_copy(is_store=True)`。但 p4 账本 `swap_blocks_batch` 仍 0
    ⟹ 断点在 launch_copy **之后**。三段候选：
      (A) `NPUDmaCopyBackend.launch_copy` 未被调；
      (B) daemon 线程 `_copy_loop` 未跑到 `copy_blocks`（进程 teardown 太快）；
      (C) `stream.wait_event` 阻塞（★已排除：mock 的 `FakeStream.wait_event` 不阻塞）。
    本函数只读包三段，逐段留痕，一次跑完即可定位。
    """
    # 1) NPUDmaCopyBackend（长路径 runtime 类）
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.copy_backend import (  # noqa: E501
            NPUDmaCopyBackend,
        )
    except Exception as exc:  # noqa: BLE001
        _log(f"import NPUDmaCopyBackend failed: {type(exc).__name__}: {exc}")
        NPUDmaCopyBackend = None  # type: ignore[assignment]

    if NPUDmaCopyBackend is not None and not getattr(
        NPUDmaCopyBackend, "_exec_probe_wrapped", False
    ):
        orig_lc = NPUDmaCopyBackend.launch_copy
        orig_loop = NPUDmaCopyBackend._copy_loop

        def _lc(self, src_blocks, dst_blocks, is_store, event_idx,  # type: ignore[no-untyped-def]
                events_list, wait_event=None):
            try:
                _log(
                    "backend.launch_copy: is_store=%s n_src=%s n_dst=%s event_idx=%s "
                    "wait_event=%s"
                    % (is_store, len(src_blocks), len(dst_blocks), event_idx,
                       "None" if wait_event is None else "set")
                )
            except Exception as exc:  # noqa: BLE001
                _log(f"backend.launch_copy probe err: {type(exc).__name__}: {exc}")
            return orig_lc(self, src_blocks, dst_blocks, is_store, event_idx,
                           events_list, wait_event)

        def _loop(self):  # type: ignore[no-untyped-def]
            _log("backend._copy_loop: daemon thread ENTER (npu-kv-offload-copy)")
            return orig_loop(self)

        NPUDmaCopyBackend.launch_copy = _lc  # type: ignore[assignment]
        NPUDmaCopyBackend._copy_loop = _loop  # type: ignore[assignment]
        NPUDmaCopyBackend._exec_probe_wrapped = True  # type: ignore[attr-defined]
        _log("NPUDmaCopyBackend wrapped (launch_copy + _copy_loop)")

    # 2) copy_blocks（真调 swap_blocks_batch 的那层）——包 `copy_backend` 模块命名空间
    #    里的全局名（`_copy_loop` 以模块全局名调用它）。
    try:
        import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.copy_backend as cb
    except Exception as exc:  # noqa: BLE001
        _log(f"import copy_backend module failed: {type(exc).__name__}: {exc}")
        cb = None  # type: ignore[assignment]

    if cb is not None and not getattr(cb, "_exec_probe_cb_wrapped", False):
        orig_cb = cb.copy_blocks

        def _cb(src_block_ids, dst_block_ids, params):  # type: ignore[no-untyped-def]
            try:
                _log(
                    "copy_blocks CALLED: n=%s direction=%s (→ swap_blocks_batch)"
                    % (len(src_block_ids), getattr(params, "direction", "?"))
                )
            except Exception as exc:  # noqa: BLE001
                _log(f"copy_blocks probe err: {type(exc).__name__}: {exc}")
            return orig_cb(src_block_ids, dst_block_ids, params)

        cb.copy_blocks = _cb
        cb._exec_probe_cb_wrapped = True  # type: ignore[attr-defined]
        _log("copy_backend.copy_blocks wrapped")


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _log("=== offload_exec_probe install ===")
    cls = _import_offload_worker_cls()
    if cls is not None:
        _wrap_offload_worker(cls)
    _wrap_multi_connector()
    _wrap_offload_connector()
    _wrap_copy_backend()


if __name__ != "__main__":
    install()
