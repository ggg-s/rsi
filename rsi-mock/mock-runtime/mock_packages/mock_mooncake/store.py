"""F1（part 2/2）：``mooncake.store`` 遮蔽模块。

真 ``mooncake.store`` 同样是 C++ pybind11 扩展（`lib/mooncake_full/libmooncake_store.so`）
——`setup()` 会连真 master（`master_server_address`）、`put/get` 走真 RDMA/TCP。
mock 下**整包遮蔽**，真包**永不 import**。

**★方法清单的口径（主代理亲验，2026-09-18）**：设计文档写"18 方法"，但**实测两处
调用面的并集是 21 个**（去重后）：

- vllm-ascend 侧（`mooncake_backend.py:131,194,204,247` + `memcache_backend.py:128-209`）
  → `setup` / `batch_is_exist` / `batch_put_from_multi_buffers` /
  `batch_get_into_multi_buffers` / `batch_get_into_layers` / `batch_put_from_layers` /
  `batch_alloc` / `batch_add_lease` / `batch_remove_lease` / `batch_write_finish` /
  `batch_get_key_info` / `batch_copy` / `register_buffer` / `exists` / `get` / `put`
- 真 mooncake 服务端（`lib/mooncake_full/mooncake_store_service.py`）
  → 上列之外加 `close` / `remove` / `remove_all` / `is_exist` /
  `mount_segment` / `unmount_segment` / `unmount_and_free_segment` /
  `allocate_and_mount_segment`

⟹ **"18 方法"是 doc 26 的旧口径，实际需覆盖 24 个**（含服务端形态）。
本模块用 **`__getattr__` 兜底 MagicMock** 保证"任何未预览的方法调用都不硬崩"
（比穷举名单更抗上游版本漂移），同时对**已确认的 24 个方法**给出**语义正确的返回**。

**★为什么 `setup` 必须返回 0**：`mooncake_backend.py:155` `if ret != 0: raise RuntimeError`。
**★为什么 `batch_get_into_multi_buffers` 必须返回非负序列**：
`mooncake_backend.py:249` 把 `< 0` 判为失败 → `MooncakeBackend.get` 会打 error 日志。
"""

from __future__ import annotations

from unittest.mock import MagicMock
from typing import Any

__all__ = ["MooncakeDistributedStore", "ReplicateConfig", "get_unmocked_calls"]


class ReplicateConfig:
    """真：pybind11 数据类（`mooncake_backend.py:200` 构造 + 设 `preferred_segment`）。

    ★为何用真类而不是 MagicMock（亲验修正）：真源码做的是
    ``config = ReplicateConfig(); config.preferred_segment = ...;
    config.prefer_alloc_in_same_node = ...``。MagicMock **能**接受任意属性赋值，
    但**不能**保证 `preferred_segment` 这类属性在**未赋值时**也存在（真类有默认值）。
    用真类可精确复刻默认值语义。
    """

    def __init__(self) -> None:
        self.preferred_segment: str = ""
        self.prefer_alloc_in_same_node: bool = True
        self.replica_num: int = 1

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f"ReplicateConfig(preferred_segment={self.preferred_segment!r}, "
                f"prefer_alloc_in_same_node={self.prefer_alloc_in_same_node})")


# ★2026-10-23 真记账改造（#454）（主人 id:bbwdtk「现在的mock store不是记账? 要改为真记账…泛化…加严」）：
# 旧语义=数据面全 no-op（is_exist 恒 0 / put 不登记），导致 D 侧 can_load 链
# （pool_scheduler LookupKeyClient→store.batch_is_exist）kvpool_cached 恒 0 ⟹ `_handle_request` 结构性不可达。
# 新语义=**数据面真记账**：put 登记 key→info、is_exist/exists/batch_is_exist 真查登记表、
# get/batch_get_into_* 命中返成功/未命中返失败。登记表挂**模块级**（同进程多实例共享）
# + 可选**跨进程 sidecar**（`MOCK_STORE_LEDGER` 指向 json，默认空=跨进程关，防破坏既有用例；
# C48-SMG 分支开启 ⟹ P put 与 D exists 跨进程可见，解锁 store-load 通路）。

import json
import os
import tempfile
import threading

# 模块级登记表：key → {"addrs": ..., "sizes": ..., "value": bytes?, "ts": ...}
# 同进程内多 MooncakeDistributedStore 实例共享（对齐真机单 master server 语义）。
_GLOBAL_STORE: dict[str, dict[str, Any]] = {}
_LEDGER_LOCK = threading.Lock()


def _ledger_path() -> str:
    """跨进程 sidecar 路径（MOCK_STORE_LEDGER，默认空=跨进程关）。

    ★每次动态读 env（对齐 ctx 类 mock env 习惯）：测试在 import 后才 set env，
    模块加载时缓存会读不到。
    """
    return os.environ.get("MOCK_STORE_LEDGER", "")


class MooncakeDistributedStore:
    """F1：真 store 的 mock 替身（控制面 no-op + 数据面**真记账**）。

    语义（对齐 C10「显存是纯逻辑记账值」+ 主人「不关心效果」+ #454 真记账）：

    - **控制面（setup/close/register_buffer/lease/segment）** → 返回成功码，不真做事
    - **数据面（put/get/layers/多缓冲）** → **真记账**：put 把 key 登记进
      :data:`_GLOBAL_STORE`，存在性查询真查登记表（写了才返 1），get/load 对
      已登记 key 返成功、未登记返失败码（真契约 `<0` 判失败）。
      ⟹ mock 不再"凭空说不存在"，冷启动（未 put）仍是 0，与真机冷启动一致；
      一旦 P 侧 put 过，D 侧 exists 就能命中 ⟹ can_load=True ⟹ store-load 通路可达。
    - **跨进程**：设 `MOCK_STORE_LEDGER`（json 路径）⟹ put 落盘 / 存在性查询先合并
      盘上登记，P（put）与 D（exists）不同进程可见。默认**不设**=跨进程关（零变化）。
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._setup_called = False
        self._local_segment = ""
        self._registered: dict[int, int] = {}
        self._leases: dict[str, float] = {}
        self._segments: dict[str, dict[str, Any]] = {}
        self._store_ref = _GLOBAL_STORE  # 同进程共享

    # ---------- 跨进程 ledger 辅助（MOCK_STORE_LEDGER opt-in）----------

    @classmethod
    def _ledger_active(cls) -> bool:
        return bool(_ledger_path())

    @classmethod
    def _merge_ledger(cls) -> None:
        """从侧车 json 并入登记表（仅当 MOCK_STORE_LEDGER 启用）。"""
        if not _ledger_path():
            return
        try:
            fp = _ledger_path()
            if os.path.exists(fp):
                with open(fp, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    for k, v in data.items():
                        _GLOBAL_STORE.setdefault(str(k), v)
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    @classmethod
    def _flush_ledger(cls) -> None:
        """把登记表写盘（原子：临时文件 + rename，线程锁）。"""
        if not _ledger_path():
            return
        with _LEDGER_LOCK:
            try:
                ld = _ledger_path()
                os.makedirs(os.path.dirname(ld) or ".", exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=os.path.dirname(ld) or ".",
                                           prefix=".mock_store_ledger.", suffix=".tmp")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(
                            _GLOBAL_STORE, f, ensure_ascii=False,
                            default=lambda o: "b64:" + __import__(
                                "base64").b64encode(bytes(o)).decode()
                            if isinstance(o, (bytes, bytearray, memoryview)) else str(o),
                        )
                    os.replace(tmp, ld)
                except BaseException:
                    os.unlink(tmp)
                    raise
            except OSError:
                pass

    def _register(self, key: str, info: dict[str, Any]) -> None:
        self._store_ref[str(key)] = {**info, "ts": (_ledger_path() or "proc")}
        self._flush_ledger()

    # ---------- 控制面 ----------

    def setup(self, local_hostname: str = "", metadata_server: str = "",
              global_segment_size: int = 0, local_buffer_size: int = 0,
              protocol: str = "", rdma_devices: str = "",
              master_server_addr: str = "", engine: Any = None,
              **kwargs: Any) -> int:
        """真契约（`mooncake_backend.py:131-153`）：成功返 **0**，非 0 → 调用方 raise。"""
        self._setup_called = True
        self._local_segment = local_hostname
        self._global_segment_size = global_segment_size
        self._local_buffer_size = local_buffer_size
        self._protocol = protocol
        self._master_server_addr = master_server_addr
        self._engine = engine
        return 0

    def close(self) -> int:
        self._setup_called = False
        return 0

    # ---------- 内存/segment 注册 ----------

    def register_buffer(self, ptr: int, size: int) -> int:
        self._registered[int(ptr)] = int(size)
        return 0

    def mount_segment(self, segment_id: str = "", **kwargs: Any) -> int:
        self._segments[segment_id] = dict(kwargs)
        return 0

    def unmount_segment(self, segment_id: str = "", **kwargs: Any) -> int:
        self._segments.pop(segment_id, None)
        return 0

    def unmount_and_free_segment(self, segment_id: str = "", **kwargs: Any) -> int:
        self._segments.pop(segment_id, None)
        return 0

    def allocate_and_mount_segment(self, *args: Any, **kwargs: Any) -> Any:
        return MagicMock(name="allocate_and_mount_segment_result")

    # ---------- 数据面：存在性（真记账）----------

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        """真契约（`mooncake_backend.py:194`）：每 key 命中返 **1** 否则 **0**。"""
        self._merge_ledger()
        return [1 if k in self._store_ref else 0 for k in keys]

    def is_exist(self, key: str) -> int:
        self._merge_ledger()
        return 1 if key in self._store_ref else 0

    def exists(self, keys: list[str]) -> list[int]:
        return self.batch_is_exist(keys)

    # ---------- 数据面：put / get（真记账）----------

    def put(self, key: str, value: Any, config: Any = None) -> int:
        """真契约：返 0=成功。登记 key（value 记 bytes 以支持 get 回读）。"""
        raw = bytes(value) if isinstance(value, (bytes, bytearray, memoryview)) else value
        self._register(key, {"value": raw})
        return 0

    def get(self, key: str) -> bytes:
        self._merge_ledger()
        info = self._store_ref.get(key)
        if info is None:
            return b""
        raw = info.get("value")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw)
        if isinstance(raw, str) and raw.startswith("b64:"):
            try:
                return __import__("base64").b64decode(raw[4:])
            except Exception:
                return b""
        return b""

    def remove(self, key: str) -> int:
        self._store_ref.pop(key, None)
        self._flush_ledger()
        return 0

    def remove_all(self) -> int:
        self._store_ref.clear()
        self._flush_ledger()
        return 0

    def batch_put_from_multi_buffers(self, keys: list[str], addrs: list[list[int]],
                                     sizes: list[list[int]], config: Any = None) -> list[int]:
        """真契约（`mooncake_backend.py:204`）：返回**每 key 一个 int**，`< 0` 判失败。

        真机把 `addrs` 处的 KV 数据**读入 store**；mock 不真读内存（C10），但把
        key→(addrs,sizes) **登记**，使 exists/is_exist 可命中。
        若 addrs 非零（有真指针），顺手做值登记以支撑 `batch_get_into_*` 成功语义。
        """
        for i, k in enumerate(keys):
            info: dict[str, Any] = {
                "addrs": addrs[i] if i < len(addrs) else None,
                "sizes": sizes[i] if i < len(sizes) else None,
                "value": None,  # mock 不真读内存；get 回读返回 b""（上层不关心值）
            }
            self._register(k, info)
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys: list[str], addrs: list[list[int]],
                                     sizes: list[list[int]]) -> list[int]:
        """真契约（`mooncake_backend.py:247`）：每 key 状态，`< 0` 判失败。

        ★加严：**未 put 的 key 必须返失败**（绝不凭空成功）；已 put 返 0（成功）。
        """
        self._merge_ledger()
        return [-1 if k not in self._store_ref else 0 for k in keys]

    def batch_put_from_layers(self, key, addr, size, direct) -> int:
        self._register(key, {"addr": addr, "size": size, "value": None})
        return 0

    def batch_get_into_layers(self, key, addr, size, direct) -> int:
        self._merge_ledger()
        return 0 if key in self._store_ref else -1

    def batch_copy(self, *args: Any, **kwargs: Any) -> list[int]:
        keys = args[0] if args and isinstance(args[0], (list, tuple)) else []
        self._merge_ledger()
        return [0 if k in self._store_ref else -1 for k in keys]

    # ---------- 分配 / 租约（H5 KV 池控制面）----------

    def batch_alloc(self, keys: list[str], sizes: list[int]) -> list[int]:
        """真契约（`pool_worker.py:1083`）：返回每 key 的 **gva（地址，非负）**。

        ★真源码拿这些 gva 当地址写 KV（`pool_worker.py:1083` 后紧接写内存）
        ⟹ 必须返**非负整数序列**；返 0 即"地址 0"，语义上无效但不会崩
        （mock 不真写内存）。用 `0x1000 * (i+1)` 给出**互不相同**的假地址，
        便于上层记录/断言时区分不同 block。
        """
        # 把 key→gva 也登记（batch_get_key_info 可回读到，对齐真机分配可见）
        for i, k in enumerate(keys):
            self._store_ref.setdefault(str(k), {})["gva"] = 0x1000 * (i + 1)
        self._flush_ledger()
        return [0x1000 * (i + 1) for i in range(len(keys))]

    def batch_add_lease(self, keys: list[str], ttl_ms: float = 0.0) -> list[int]:
        for k in keys:
            self._leases[k] = ttl_ms
        return [0] * len(keys)

    def batch_remove_lease(self, keys: list[str]) -> list[int]:
        for k in keys:
            self._leases.pop(k, None)
        return [0] * len(keys)

    def batch_write_finish(self, keys: list[str], results: Any = None) -> list[int]:
        return [0] * len(keys)

    def batch_get_key_info(self, keys: list[str]) -> list[Any]:
        """真契约（`pool_worker.py:1182`）：返回每 key 的 info 对象列表。

        ★真记账后：已 put/alloc 的 key 返回其登记 info（dict），未登记的返回 None
        （对齐 #454 加严：info 必须来自真实登记，不凭空造）。
        """
        self._merge_ledger()
        return [self._store_ref.get(k) for k in keys]

    def snapshot(self, limit: int = 0) -> dict[str, Any]:
        """登记表快照（审计/测试用）。limit>0 时截断返回。"""
        self._merge_ledger()
        keys = list(self._store_ref.keys())
        if limit > 0:
            keys = keys[:limit]
        return {k: dict(self._store_ref[k]) for k in keys}

    @staticmethod
    def reset() -> None:
        """清空登记表（测试隔离用；不影响跨进程盘上数据）。"""
        with _LEDGER_LOCK:
            _GLOBAL_STORE.clear()

    # ---------- 兜底 ----------

    def __getattr__(self, name: str):
        """未列举的方法返回 MagicMock，**并记账**（★A7 修正）。

        ★为什么必须记账（2026-09-18 对抗审查 CONFIRMED）：

        原实现"静默 MagicMock 兜底"会把"真源码调了 mock 未实现的方法"
        从**早暴露的 AttributeError** 变成**晚爆发的静默错误** ——
        违反 feedback ``mock_910b_mock_tests_must_span_real_contract``
        （接口不符必须暴露）。且与 `MockTransferEngine`（无兜底、直接
        AttributeError）**策略不一致**，说明兜底是随手加的。

        修正：保留兜底（抗上游方法漂移、防硬崩），但把每次命中记入
        :data:`_UNMOCKED_CALLS`，测试可断言"空 ⟹ 无未覆盖方法"。
        """
        if name.startswith("_"):
            raise AttributeError(name)
        _UNMOCKED_CALLS.append(f"MooncakeDistributedStore.{name}")
        m = MagicMock(name=f"MooncakeDistributedStore.{name}")
        setattr(self, name, m)
        return m


# ★A7：被 MagicMock 兜底接住的"未显式实现的方法"调用记录（测试可断言其空）
_UNMOCKED_CALLS: list[str] = []


def get_unmocked_calls() -> list[str]:
    """返回被兜底接住的未实现方法名（测试读：应为空）。"""
    return list(_UNMOCKED_CALLS)