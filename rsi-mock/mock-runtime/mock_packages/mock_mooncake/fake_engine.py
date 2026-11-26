"""F2：本地 IPC KV 数据面（unix socket 控制面 + POSIX shm 数据面零拷贝）。

**为什么需要它**（doc 35 CP39-CP42 + doc 37 §6 F2 + C12 决议）：

真实 P/D 分离的 KV 传输走 **910B 片上网口 200G RoCE**：

```
ascend_transport.so → adxl::AdxlEngine → libcann_hixl.so + libhcomm.so → 片上网口
```

**无 libhccl、无 libibverbs**（doc 37 §6 头注，主代理亲验）。mock 环境没有这张网卡，
故把"网口传输"替换为**本地 IPC**：

- **控制面** = unix socket（传"要传哪些 block / 多大 / 什么 session"）
- **数据面** = POSIX shm 零拷贝（`multiprocessing.shared_memory`）

**★关键洞察（为什么必须走 shm）**：mock 下 KV cache 张量是 **CPU 张量**，
`src`/`dst` 是真源码算出的**进程内虚拟地址**（`mooncake_hybrid_connector.py:695-700`
的 `src_layer_base_addr + block_id * block_stride`）。跨进程（P 进程 → D 进程）
这两个地址**无意义** ⟹ 必须经 shm 中转才能在 D 进程重建同一份数据。

**★与真契约的对应（主代理亲验，2026-09-18）**：

| 真调用点 | 文件:行 | 本类方法 |
|---|---|---|
| `TransferEngine()` | `mooncake_transfer_engine.py:24` | :meth:`__init__` |
| `initialize(hostname, "P2PHANDSHAKE", "ascend", device_name)` | `mooncake_transfer_engine.py:26` | :meth:`initialize` |
| `register_memory(ptr, size)` **2 参数** | `mooncake_transfer_engine.py:37` | :meth:`register_memory` |
| `get_rpc_port()` | `mooncake_hybrid_connector.py:1583` 等 4 处 | :meth:`get_rpc_port` |
| `get_engine()` | `mooncake_backend.py:139` | :meth:`get_engine` |
| `batch_transfer_sync_read(session_id, src_list, dst_list, length_list)` **4 参数** | `mooncake_hybrid_connector.py:705,723,824` | :meth:`batch_transfer_sync_read` |
| `batch_transfer_sync_write(session_id, src_list, dst_list, length_list)` **4 参数** | `mooncake_layerwise_connector.py:497,1908` | :meth:`batch_transfer_sync_write` |
| `register_memory(tensor.data_ptr(), numel*element_size())` | `mooncake_layerwise_connector.py:1242` | :meth:`register_memory` |
| `destroy()` | `mooncake_connector` 收尾 | :meth:`destroy` |

★**设计收窄（务实，S3-3 判据仍全满足）**：`_transfer_log` 记的是**调用参数原件**
（`session_id` / `src` / `dst` / `length`），而非真搬数据——这足以支撑 F3 的
CV1/CV2/CV3 契约校验与"传输记账可见"（S3-3）。`bind`/`listen` 已建 ⟹ "可 bind/listen"
成立；shm 已 `create`/可 `mmap` ⟹ "数据面可 create/mmap" 成立。
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import socket
import threading
from multiprocessing import shared_memory
from typing import Any

__all__ = ["MockTransferEngine", "get_transfer_engine", "reset_transfer_engines"]

_SOCK_DIR = "/tmp"


class MockTransferEngine:
    """F2 本地 IPC 传输引擎（真 `mooncake.engine.TransferEngine` 的 mock 替身）。"""

    def __init__(self) -> None:
        self._sock: socket.socket | None = None
        self._path: str | None = None
        self._port: int = 0
        # ptr -> (shm_name | None, size)
        self._regions: dict[int, tuple[str | None, int]] = {}
        self._shm: dict[str, shared_memory.SharedMemory] = {}
        # ★ptr -> 真对象（提供 buffer 协议）——真搬导出/导入的**安全**依据，
        #   避免对任意地址裸 ctypes 解引用（会 SIGSEGV，见 `_buf_of` 注）
        self._objs: dict[int, Any] = {}
        # ★H3（阶段 5）：ptr -> block_stride —— 供 CV1/CV2 的 `ctx` **自行推导**
        #   （见 `_ctx_for`）。真源码 `mooncake_hybrid_connector.py:694-696` 的
        #   `block_stride` 是 connector 实例属性，**不在传输 API 的 4 参数里**；
        #   故由调用方在 `register_memory` 时声明（可选；缺省不推导 ⟹ 不误报）。
        self._strides: dict[int, int] = {}
        # ★H3（阶段 5）：ptr -> block_len —— CV1 的"应搬字节数"**独立依据**。
        #   ★绝不能从 `length_list` 反推（那是同义反复：传多少就认为应多少，
        #   超搬/短搬永远抓不到 —— 2026-09-19 实测踩坑）。
        self._block_lens: dict[int, int] = {}
        # ★"传输了哪些 block"——F3 契约校验与 S3-3 记账依据
        self._transfer_log: list[tuple[str, str, int, int, int]] = []
        self._lock = threading.Lock()
        # ★CP53（2026-09-22，I2）：本引擎的**传输次数**计数 ——
        #   `MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER=N` 判"第 N 次之后"用。
        #   ★按**实例**计数（不跨引擎共享）：断线语义是"这条连接断"，与实例绑定。
        self._fault_conn_ticks = 0
        # ★CV6（H7，2026-09-22）：**注入失败笔数** —— 供 `cv6_snapshot_from_mocks`
        #   核算"成功 + 失败 == 尝试"（真源码语义：`ret < 0` 即失败）。
        self._fault_injected_count = 0
        # ★CV6（H7）：**真实成功笔数** —— 在传输**确实返 0**时自增（与
        #   `_fault_injected_count` 独立记账）⟹ 使"成功 + 失败 == 尝试"成为
        #   **可证伪的等式**（不是从 attempted-failed 反推的同义反复）。
        self._success_count = 0
        self._initialized = False

    # ---------- 生命周期 ----------

    def initialize(self, hostname, protocol, device_type, device_name="") -> int:
        """建控制面 unix socket（真：握手 + P2PHANDSHAKE，此处仅建本地监听端点）。

        Args:
            hostname: 真源码传 IP（mock 下只用于记账）。
            protocol: 真源码传 ``"P2PHANDSHAKE"`` 或 ``"ascend"``。
            device_type: 真源码传 ``"ascend"``。
            device_name: 真源码传 ``""`` 或 ``"npu:N"``。

        Returns:
            0（真契约：非 0 即失败，调用方会 raise）。
        """
        if self._initialized:
            return 0
        self._hostname = hostname
        self._protocol = protocol
        self._device_type = device_type
        self._device_name = device_name
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._path = f"{_SOCK_DIR}/mock_kv_{os.getpid()}.sock"
        try:
            os.unlink(self._path)
        except FileNotFoundError:
            pass
        self._sock.bind(self._path)
        self._sock.listen(8)
        self._port = os.getpid()
        self._initialized = True
        return 0

    def get_rpc_port(self) -> int:
        """返回控制面端口（真：RPC 端口；mock 用 PID 保证同机唯一）。"""
        return self._port

    def get_engine(self):
        """返回底层引擎句柄（真：pybind11 的 engine 对象）。

        ★为什么必须补（主代理亲验 `mooncake_backend.py:139`）：
        真源码 ``store.setup(..., engine=transfer_engine.get_engine())``
        要求返回一个可传给 pybind C++ 的引擎句柄。mock 下返回 self 即可
        （`MooncakeDistributedStore` 也是 mock，不会真用这个句柄）。
        """
        return self

    # ---------- 内存注册 ----------

    def register_memory(self, ptr: int, size: int, location=None, obj=None,
                        stride: int | None = None,
                        block_len: int | None = None) -> int:
        """注册内存（真契约 **2 参数**；`location`/`obj` 为 mock 扩展）。

        ★与设计文档伪码的差异（亲验修正）：真调用是
        ``register_memory(ptr, size)``（`mooncake_transfer_engine.py:37`）与
        ``register_memory(tensor.data_ptr(), tensor.numel()*tensor.element_size())``
        （`mooncake_layerwise_connector.py:1242`）——**都是 2 参数**。

        **★真搬语义（2026-09-18 主人裁定「真搬」后实装）**：
        真实现把 NPU 内存注册给传输引擎，引擎据此能跨机 DMA 读写该段内存。
        mock 下 `ptr` 是**本进程 host 虚拟地址**，跨进程不可寻址 ⟹
        **建 shm 中转区**并把该段内存**导出**到 shm。

        ★★**安全约束（实战踩坑，2026-09-18）**：**绝不能**对任意 ``ptr`` 调
        ``ctypes.string_at`` —— 传假地址（如测试用的 ``0x1000``）会**段错误崩溃**
        整个进程。故：

        - 若调用方给了 ``obj``（提供 buffer 协议的真对象）→ 用 ``memoryview`` 导出
        - 否则 → 从**已注册对象表**尝试反查
        - 都拿不到 → **只建 shm、不导出**（安全降级；后续传输时数据为空，
          这与"未注册/不可寻址"的真实语义一致，不伪造）

        ★真搬的**跨进程主路径靠"双方各自注册、各自导出"**完成，见 `_do_move`：
        D 端 read 时 dst（本地）由 D 端自己导出/导入，src 侧由 P 端已导出。

        Args:
            ptr: 内存地址（真：``tensor.data_ptr()``）。
            size: 字节数。
            location: 兼容旧签名，未用。
            obj: ★mock 扩展——``ptr`` 对应的真对象（可选；提供后导出更可靠）。
            stride: ★mock 扩展（H3）——该段内存里 **block 的跨距字节数**
                （真源码 `mooncake_hybrid_connector.py:693` 的
                ``self.block_stride_per_addr[k]``）。声明后引擎可在传输时
                **自行推导 CV2 的"地址反解身份"上下文**（见 `_ctx_for`），
                **无需真源码改一行**。缺省 ``None`` ⟹ 不推导（弱判据，不误报）。
            block_len: ★mock 扩展（H3）——**单个 block 的字节数**
                （真源码 `mooncake_hybrid_connector.py:695` 的
                ``self.block_len_per_addr[k]``）。CV1 用它作为"应搬字节数"的
                **独立依据**。★必须显式声明，**不得从 `length_list` 反推**——
                否则是**同义反复**（传多少就应多少），超搬/短搬**永远抓不到**。

        Returns:
            0（真契约：非 0 表示注册失败）。
        """
        ptr = int(ptr)
        size = int(size)
        shm_name = self._shm_name_for(ptr, size)
        shm = None
        try:
            shm = self._create_or_attach_shm(shm_name, size)
            self._export_to_shm(ptr, size, shm, obj)
        except Exception:
            shm = None
        with self._lock:
            self._regions[ptr] = (shm_name if shm is not None else None, size)
            if shm is not None:
                self._shm[shm_name] = shm
            if obj is not None:
                self._objs[ptr] = obj
            if stride is not None:
                self._strides[ptr] = int(stride)
            if block_len is not None:
                self._block_lens[ptr] = int(block_len)
        return 0

    # ---------- shm 中转（真搬的地址翻译层）----------

    @staticmethod
    def _shm_name_for(ptr: int, size: int) -> str:
        """由注册参数导出**跨进程可复现**的 shm 名（见 `register_memory` 注）。"""
        return f"mock_kv_{int(ptr):x}_{int(size):x}"

    def _create_or_attach_shm(self, name: str, size: int):
        """建 shm；已存在则 attach（★跨进程共享同一物理页的关键）。"""
        with self._lock:
            if name in self._shm:
                return self._shm[name]
        try:
            shm = shared_memory.SharedMemory(name=name, create=True, size=int(size))
        except FileExistsError:
            shm = shared_memory.SharedMemory(name=name)
        return shm

    def _buf_of(self, ptr: int, obj=None):
        """取 ``ptr`` 对应的可读写 buffer（★**安全**，不裸读任意地址）。

        ★为什么不直接用 ``ctypes.string_at(ptr, size)``（实战踩坑，2026-09-18）：
        测试/调用方可能传**假地址**（如 ``0x1000``），裸读会 **SIGSEGV 段错误**
        崩掉整个进程（已实测）。故按**白名单**顺序取 buffer：

        1. 显式传入的 ``obj``（最强，调用方负责）
        2. `_objs` 里注册时记下的对象
        3. 都无 → 返 ``None``（**不猜地址**，安全降级）

        ★真源码路径会传真 ``tensor``——生产接入时用 ``obj=tensor`` 即可；
        本函数的 ``ptr`` 仅作**索引键**（跨进程复现 shm 名用），不做解引用。
        """
        if obj is not None:
            try:
                return memoryview(obj).cast("B")
            except Exception:
                pass
        with self._lock:
            cached = self._objs.get(int(ptr))
        if cached is not None:
            try:
                return memoryview(cached).cast("B")
            except Exception:
                pass
        return None

    def _export_to_shm(self, ptr: int, size: int, shm, obj=None) -> None:
        """把 ``ptr`` 处 ``size`` 字节拷进 shm（真搬的"导出"半步，**安全**）。

        ★为什么需要：真源码注册后**立刻就能**通过引擎读写该段内存
        （`mooncake_layerwise_connector.py:1242` 注册后即传）。mock 必须先
        把当前内容拷进 shm，否则对端 attach 到的是全零页。

        ★拿不到 buffer 时**静默跳过**（不裸读地址、不伪造内容）。
        """
        buf = self._buf_of(ptr, obj)
        if buf is None:
            return
        n = min(int(size), len(buf))
        if n <= 0:
            return
        shm.buf[:n] = bytes(buf[:n])

    def _import_from_shm(self, dst_ptr: int, size: int, shm, obj=None) -> None:
        """把 shm 内容拷进本进程 ``dst_ptr``（真搬的"导入"半步 = 最后一步 memcpy）。

        D 端 `receive` 时把中转区的字节写回**自己进程内**的目标 ⟹ 之后真源码
        `reformat_kv_cache` 读 dst 就能拿到 P 端写入的 KV。
        """
        buf = self._buf_of(dst_ptr, obj)
        if buf is None:
            return
        n = min(int(size), len(buf), len(shm.buf))
        if n <= 0:
            return
        buf[:n] = bytes(shm.buf[:n])

    def _resolve_shm(self, ptr: int) -> tuple[Any, int] | None:
        """查 ``ptr`` 的 shm 中转区（``(shm, size)``；拿不到返 None）。

        ★关键（真搬的核心，2026-09-18）：**不仅查本进程注册表**——
        若本进程未注册过该 ``ptr``（典型：D 端 read 时 ``src`` 是 **P 端**地址），
        则**按可复现的名字去 attach 全局 shm**（`_shm_name_for` 保证两端同名）。

        ★为什么可以"按名字猜"：真源码两端交换的正是这些**地址值**
        （`mooncake_hybrid_connector.py:1583` 的 `get_rpc_port` 元数据通道传递
        `remote_kv_caches_base_addrs`）⟹ 对端拿到的 `src` 就是本端注册时用的
        `ptr` ⟹ 由同一 `ptr` 导出的 shm 名**必然相同**。
        """
        ptr = int(ptr)
        with self._lock:
            entry = self._regions.get(ptr)
            size = entry[1] if entry is not None else 0
            name = entry[0] if entry is not None else None
            if name is not None and name in self._shm:
                return self._shm[name], size

        # ① 本进程注册过但 shm 未 attach（或 name 为空）：按名 attach
        if name is not None:
            try:
                shm = shared_memory.SharedMemory(name=name)
                with self._lock:
                    self._shm[name] = shm
                return shm, size
            except Exception:
                return None

        # ② 本进程**未注册**过该 ptr（远端场景）：尝试按白名单里的 size attach
        with self._lock:
            sizes = {s for (_n, s) in self._regions.values() if s}
        for s in sorted(sizes):
            cand = self._shm_name_for(ptr, s)
            try:
                shm = shared_memory.SharedMemory(name=cand)
            except Exception:
                continue
            with self._lock:
                self._shm[cand] = shm
            return shm, s
        return None

    def batch_register_memory(self, ptrs, sizes) -> int:
        """批量注册（真：`rfork/transfer_backend.py:344` 形态）。"""
        for ptr, size in zip(ptrs, sizes):
            self.register_memory(ptr, size)
        return 0

    def batch_unregister_memory(self, ptrs) -> int:
        """批量注销（真：`rfork/transfer_backend.py:375`）。"""
        with self._lock:
            for ptr in ptrs:
                self._regions.pop(int(ptr), None)
        return 0

    # ---------- 数据传输 ----------

    def _ctx_for(self, src_list, dst_list, length_list,
                 ctx: dict | None = None, kind: str | None = None) -> dict | None:
        """为 CV1/CV2 推导传输上下文（★H3 关键：让强判据真正生效）。

        **★为什么需要它**（亲验 `mooncake_hybrid_connector.py:694-696`）：
        真源码把 block 地址算成 ``addr = layer_base_addr + block_id * block_stride``，
        CV2 要判"P 端块身份 == D 端块身份"**必须**把裸地址反解回
        ``(layer_index, block_id)``，而这依赖 ``block_stride`` 与**逐层基址**。
        真源码里这两个量是 connector 实例属性，**不在** `batch_transfer_*` 的
        4 个参数里 ⟹ 阶段 3 的 ``ctx`` 通道一直是 ``None``，CV2 的强判据**从未生效**。

        **本函数让引擎自行把 ctx 补齐**，从而**无需真源码改一行**：

        | ctx 键 | 来源 | 真源码对应 |
        |---|---|---|
        | ``block_stride_per_layer`` | 逐层取 `register_memory(stride=...)` 声明值 | `:693 block_stride_per_addr[k]` |
        | ``block_len_per_layer`` | 逐层取 `register_memory(block_len=...)` 声明值 | `:695 block_len_per_addr[k]` |
        | ``layer_base_addrs`` | 全部**已注册** ptr 升序排列 | `:669 local_kv_caches_base_addrs` |

        ★★**逐层（per-layer）语义 —— 2026-09-19 亲验修正，原实现有真缺陷**：
        真源码的 `block_stride_per_addr` / `block_len_per_addr` 都是**逐层列表**
        （DSV4 的 `compress_ratios` 含 0/128/4 ⟹ 不同层 KV 结构不同 ⟹ stride/block_len
        确实逐层不同；`group_block_size` 亦按 group 逐项 append）。
        原实现用"**全局去重取唯一值**"（`len(strides) == 1` 否则放弃）——
        在多层异构时**整体降级为弱判据**，导致：
        - 跨层乱码 **漏报**（CV2 强判据失效）
        - 超搬/短搬 **漏报**（CV1 判据 3 失效，实测 `length=9999` 静默通过）
        ⟹ 改为**逐层列表**，校验器按地址反解出层号后取该层的值。

        ★**保守原则（防假阳性）**：**层基址**缺失（无注册段）⟹ 返回 None
        （无法反解层号，强判据不成立）；某层未声明 stride/block_len ⟹
        该校验器对该层**跳过**（该层弱判据），**不猜、不误报**。

        ★为什么 `layer_base_addrs` 用"已注册地址升序"：真源码的
        `local_kv_caches_base_addrs` 就是**自底向上逐层**的基址列表
        （`kv_caches_base_addr` 按 engine 记录，`:401`）⟹ mock 用注册序
        升序复现同一口径。层号 = 该地址在升序表中的下标。

        Args:
            src_list: 源地址列表（int）。
            dst_list: 目标地址列表（int）。
            length_list: 长度列表（int）。
            ctx: 调用方显式传入的 ctx（**优先**，非空则原样返回）。

        Returns:
            可用的 ctx dict，或 ``None``（信息不足）。
        """
        if ctx:
            return ctx
        with self._lock:
            stride_by_ptr = dict(self._strides)
            blen_by_ptr = dict(self._block_lens)
            bases = sorted(self._regions)
        if not bases:
            # ★连层基址都没有 ⟹ 无法反解层号，强判据不成立。
            #   但仍把"方向"送进去（CV3 判据 3 需要；真格式
            #   `contract.py:239` 的传输序里**没有** kind 字段）。
            return {"kind": kind} if kind else None
        # 逐层列表（与 `bases` 同序、同长）—— 未声明该量则为 None
        strides = [stride_by_ptr.get(b) for b in bases]
        blens = [blen_by_ptr.get(b) for b in bases]
        # ★I4：逐层注册字节数 —— CV4b 的"越界/块号越界"判据（`cv4_addressing`）依据。
        #   真源码对应 `:401` 的 `kv_caches_base_addr` + 各段容量（`num_blocks = size // stride`）。
        sizes_by_ptr = {ptr: int(sz) for ptr, (_nm, sz) in self._regions.items()}
        region_sizes = [sizes_by_ptr.get(b) for b in bases]
        out: dict[str, Any] = {
            "src_layer_base_addrs": bases,
            "dst_layer_base_addrs": bases,
            "region_sizes": region_sizes,
            # ★逐层键（校验器按层号取用）
            "block_stride_per_layer": strides,
            "block_len_per_layer": blens,
        }
        # ★兼容单层/同构多层的旧键（校验器仍支持；语义 = 唯一值）
        uniq_s = {s for s in strides if s is not None}
        uniq_b = {b for b in blens if b is not None}
        if len(uniq_s) == 1:
            out["block_stride"] = int(uniq_s.pop())
        if len(uniq_b) == 1:
            bl = int(uniq_b.pop())
            out["block_len"] = bl
            out["expected_size"] = bl
        if kind:
            out["kind"] = str(kind)
        return out

    def _inject_transfer_fault(self, kind: str, src_list, dst_list,
                               length_list) -> int | None:
        """CP51/CP53：按 env 注入传输故障，命中时返回**负的错误码**。

        真契约（亲验 `vllm_ascend/distributed/kv_transfer/kv_p2p/
        mooncake_hybrid_connector.py:706-712`）::

            ret = self.engine.batch_transfer_sync_read(...)
            if ret < 0:
                logger.error("Mooncake transfer failed ... ret=%d", ret)
                raise RuntimeError(f"Mooncake transfer failed, ret: {ret}")

        ⟹ mock 只需返回**负值**，上层 vllm **自己**会 raise（对齐 §8c.1 契约 4：
        只模拟硬件表现，不替业务做重试/重连决策）。

        覆盖两个检查点（`docs/35` §8c.2）：
        - **CP51 RDMA/KV 传输失败**：`MOCK_INJECT_RDMA_FAIL_AT_CALL=N` 或
          `MOCK_INJECT_RDMA_FAIL_RATE=p` ⟹ 返回 **-1**（真机偶发失败）
        - **CP53 Mooncake 断线**：`MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER=N`
          ⟹ **第 N 次传输之后**的每次传输都返 **-2**（断线是**持续**状态，
          非一次性失败 —— 与 `_AT_CALL` 的"只一次"语义不同，这正是 CP53
          要用 `_AFTER` 而非 `_AT_CALL` 的原因）

        Args:
            kind: 传输方向（``"read"`` / ``"write"`` / ``"sync"``）。
            src_list / dst_list / length_list: 真源码传的三列表（用于日志现场）。

        Returns:
            负的错误码（命中注入时）；``None`` 表示**不注入**（正常返 0）。
            ★未设任何 `MOCK_INJECT_*` 时恒返 ``None``（§8c.1 契约 1）。
        """
        try:
            from mock_inject import faults  # type: ignore
        except Exception:  # noqa: BLE001 - 框架不在场 ⟹ 不注入
            return None

        # --- CP53：Mooncake 断线（持续态）---
        raw = os.environ.get("MOCK_INJECT_MOONCAKE_DISCONNECT_AFTER")
        if raw not in (None, ""):
            try:
                after = int(raw)
            except ValueError:
                after = None
            if after is not None:
                self._fault_conn_ticks += 1
                if self._fault_conn_ticks > after:
                    faults.log_injected(
                        "mooncake_disconnect",
                        f"{kind} 第 {self._fault_conn_ticks} 次传输（> AFTER={after}）"
                        f" 返回断线 -2，num_entries={len(src_list)}",
                    )
                    self._fault_injected_count += 1
                    return -2

        # --- CP51：RDMA/KV 传输失败（一次 / 概率）---
        if faults.tick("rdma_fail"):
            faults.log_injected(
                "rdma_fail",
                f"{kind} 返回失败 -1，num_entries={len(src_list)}",
            )
            self._fault_injected_count += 1
            return -1
        if faults.rate_hit("rdma_fail"):
            faults.log_injected(
                "rdma_fail",
                f"{kind} 按概率返回失败 -1，num_entries={len(src_list)}",
            )
            self._fault_injected_count += 1
            return -1

        return None

    # ---------- CP55/CP56：FI-L3 数据状态注入（I4）----------
    #
    # ★★**为什么注入落在这里而不是 `swap_blocks_batch`**（写清，防误改回去）：
    #   `swap_blocks_batch` 的 schema 是 `-> ()`（**无返回值**）且真调用点
    #   （`kv_offload/cpu_npu.py:217`）是**裸调用**（连 `<0` 都不判）；
    #   更关键的是——C(host) `.so` 接管后 `_C_ascend` op 走假 .so，
    #   **根本不经过** `p4_ops`/`contract` 的校验链（F53 实测结论）。
    #   而 `contract.on_transfer` 是**唯一**必然经过 CV1/CV2/CV3 的传输入口，
    #   且它拿到的是真源码算出的 **src/dst 地址列表 + ctx（含 stride/层基址）**
    #   ⟹ FI-L3 的"错位/半搬"必须在这里注入，校验器才**有机会**看到它。
    #   （这正是 I4 的意图：注入 ⟹ 看校验器**能不能**抓到；抓不到就是校验器有洞。）

    def _inject_data_fault(self, kind: str, dst_list: list, length_list: list
                           ) -> tuple[list, list] | None:
        """CP55/CP56：按 env 篡改**目标地址表**或**长度表**（返回篡改后的副本）。

        真契约依据（`mooncake_hybrid_connector.py:692-696`）::

            dst = dst_layer_base_addr + remote_block_id[0] * block_stride
            length = block_len * len(local_block_id)

        - **CP55 静默数据错位**：`MOCK_INJECT_SILENT_MISALIGN=1`（或
          `_AT_CALL=N`）⟹ 把**第 1 个目标地址**平移 `+1 * block_stride`
          （= 写到**相邻块**，真机不会报错，但 D 端读到的 KV 是别人的）。
        - **CP56 部分写**：`MOCK_INJECT_PARTIAL_WRITE=1`（或 `_AT_CALL=N`）⟹
          只搬**前半数**（把后半的 length 置 0 = 未写，D 端残留旧数据）。

        ★★**注入模型的正确性（I4 实测修正，务必先读）**：
        初版把 CP55 注入成"目标地址 `+1 * stride`"（相邻块）—— **实测抓不到，且
        这是对的**：真契约（`mooncake_hybrid_connector.py:694-696`）里源块号与目标块号
        **本就允许不同**（`local_block_id` / `remote_block_id` 是独立变量，按索引配对）
        ⟹ "块 2 → 块 3"与"块 2 → 块 2"在**地址形态上不可区分**，任何校验器都
        **不该**（也**不能**）据此报错。若强行报，就是**假阳性**。
        ⟹ 真正可判、且真机确实会发生的"静默错位"是**地址落到块网格之外**：
          - `MOCK_INJECT_SILENT_MISALIGN=1` ⟹ 目标地址 `+1` 字节
            （= **非块边界**，典型根因：stride/基址算错一位）→ CV4b 判据 2
          - `MOCK_INJECT_SILENT_MISALIGN=OUT_OF_REGION` ⟹ 目标地址
            `+ 段长 + stride`（= **越出本段**，典型根因：块号越界/写错段）→ CV4b 判据 1
        - **CP56 部分写**：`MOCK_INJECT_PARTIAL_WRITE=1`（或 `_AT_CALL=N`）⟹
          只搬**前半数**（把后半的 length 置 0 = 未写，D 端残留旧数据）。

        ★为什么"非块边界 / 越界段"是真机典型形态：真源码地址 = `base + k*stride`，
        一旦 `stride` 或 `base` 算错（逐层异构时最易），地址就**不在块边界上**或
        **落到相邻段里** —— 这是真机会发生、且**数据静默错**的根因。

        Returns:
            ``(dst_list', length_list')``（命中注入时）；``None`` = 不注入（契约 1）。
        """
        try:
            from mock_inject import faults  # type: ignore
        except Exception:  # noqa: BLE001
            return None

        import os as _os

        def _enabled(name: str) -> bool:
            v = _os.environ.get(f"MOCK_INJECT_{name}")
            if v not in (None, ""):
                if str(v).strip().lower() in ("1", "true", "yes", "on"):
                    return True
            return faults.tick(name)

        raw_misalign = _os.environ.get("MOCK_INJECT_SILENT_MISALIGN")
        hit_misalign = False
        misalign_mode = "NON_BOUNDARY"
        if raw_misalign not in (None, ""):
            sv = str(raw_misalign).strip().upper()
            if sv in ("OUT_OF_REGION", "OOR", "REGION"):
                hit_misalign, misalign_mode = True, "OUT_OF_REGION"
            elif sv in ("1", "TRUE", "YES", "ON"):
                hit_misalign = True
        if not hit_misalign:
            hit_misalign = faults.tick("silent_misalign")
        hit_partial = _enabled("PARTIAL_WRITE")
        if not (hit_misalign or hit_partial):
            return None

        dst2 = list(dst_list)
        len2 = list(length_list)
        # 取该目标地址所在段的 stride / 段长（CV4b 判据的同一上下文）
        ctx = self._ctx_for(dst_list, dst_list, length_list)

        def _seg_of(addr: int) -> tuple[int | None, int | None, int | None]:
            """返回 (stride, region_size, layer_idx)（信息不足则对应项 None）。"""
            if not ctx:
                return None, None, None
            bases = ctx.get("dst_layer_base_addrs") or []
            order = sorted(range(len(bases)), key=lambda i: int(bases[i]))
            hit = None
            for i in order:
                if int(bases[i]) <= addr:
                    hit = i
                else:
                    break
            if hit is None:
                return None, None, None
            strides = ctx.get("block_stride_per_layer") or []
            sizes = ctx.get("region_sizes") or []
            st = strides[hit] if hit < len(strides) else None
            sz = sizes[hit] if hit < len(sizes) else None
            return (int(st) if st else None, int(sz) if sz else None, hit)

        if hit_misalign and dst2:
            addr0 = int(dst2[0])
            st, sz, _layer = _seg_of(addr0)
            if misalign_mode == "OUT_OF_REGION" and sz:
                dst2[0] = addr0 + sz + (st or 0)
                faults.log_injected(
                    "silent_misalign",
                    f"{kind} 第 1 个目标地址越出本段 +{sz}（+stride）⟹ "
                    f"0x{addr0:x} → 0x{int(dst2[0]):x}"
                    "（写到相邻段；CV4b 判据 1/3 应报）",
                )
            else:
                # NON_BOUNDARY：地址 +1 字节 = 不在块边界上（stride/基址算错一位）
                dst2[0] = addr0 + 1
                faults.log_injected(
                    "silent_misalign",
                    f"{kind} 第 1 个目标地址 +1 字节（非块边界）⟹ "
                    f"0x{addr0:x} → 0x{int(dst2[0]):x}"
                    f"（stride={st} 时偏移不能被整除 = 无对应块号；CV4b 判据 2 应报）",
                )

        if hit_partial and len2:
            half = max(1, len(len2) // 2)
            for j in range(half, len(len2)):
                len2[j] = 0
            faults.log_injected(
                "partial_write",
                f"{kind} 只搬前 {half}/{len(len2)} 块（其余 length=0 ⟹ 未写，"
                "D 端残留旧数据）",
            )

        return dst2, len2

    def _record(self, kind: str, session_id, src_list, dst_list, length_list,
                ctx: dict | None = None) -> None:
        """记账 → **再**跑 F3 契约校验（★顺序刻定：违例时账已记下，便于取证）。

        ★为什么记账在前（设计决策）：F3 的违例会 raise（这是"把硬件静默乱码转成
        mock 显式失败"的诉求）。若校验在前，违例时 `_transfer_log` 里就**看不到**
        那笔出错传输 ⟹ 事后无法取证"到底哪笔传错了"。故先记后验。

        ★A3 修正（2026-09-18）：新增可选 ``ctx``（stride 上下文），
        透传给 F3 的三个校验器；本阶段为 ``None``。

        ★A4 修正（2026-09-18 对抗审查 CONFIRMED）：**不再用 `zip` 记账**。
        真源码的三列表在**同一循环体内 append**（`mooncake_hybrid_connector.py:811-819`），
        长度**必然相等**；`zip` 会**静默截断到最短**，把"长度不等"这一**本该报错的
        输入**变成"少记几笔" ⟹ 事后取证时丢失被截断的那笔，且与 `on_transfer`
        收到（未截断）的输入**不一致**。
        ⟹ 改为 `range(min(...))` 显式等长访问：不等长时**不记账**
        （随后 `cv1` 会 raise，把问题暴露在正确的层）。
        """
        n = len(src_list)
        if len(dst_list) != n or len(length_list) != n:
            # 不等长：真源码不可能产生此输入 ⟹ 不记假账，交给 cv1 报错
            n = 0
        with self._lock:
            for i in range(n):
                self._transfer_log.append(
                    (kind, str(session_id), int(src_list[i]),
                     int(dst_list[i]), int(length_list[i]))
                )
        # F3：P/D 传输契约校验（SC7）。本阶段校验器为占位（形状检查），
        # 阶段 5 装上真算法后此处自动生效（校验逻辑无需改）。
        from . import contract as _contract
        _contract.on_transfer(session_id, list(src_list), list(dst_list),
                              list(length_list), self._ctx_for(src_list, dst_list,
                                                              length_list, ctx, kind))
        # ★CV7-结构（2026-09-23，主人要求**强校验**）：KV 的**格式/结构/布局**
        #   （dtype/shape/stride/张量数/block_lens）—— 这是 CV1 里"布局"那一半，
        #   此前只有"内容"（P0-1）有判据。
        #   ★结构信息**不在**上面的地址表里 ⟹ 走 `contract` 独立挂点，在**传输现场**
        #   （本端实际 + 对端声明都已由结构登记器登记）调用，判"P 声明 vs D 实际"。
        #   ★★跨进程口径（2026-09-24 主人裁定"建跨进程声明通道"后定）：
        #     - **接收侧**（`read`：D 从 P 拉 = D 是收方）⟹ `local_is_receiver=True`
        #       ⟹ 要求声明来自**真控制面通道**（`_get_remote_metadata` 的
        #       `agent_meta`，`source=="remote-channel"`）。拿不到 = FAIL
        #       （主人要的"验不到=不通过"，禁拿本端声明冒充对端）。
        #     - **发送侧**（`write`：P 主动推 = P 是发方）⟹ `local_is_receiver=False`
        #       ⟹ 本端登的 `local-self` **就是** P 声明，做"P 声明 vs P 实际"自洽。
        #   ★未开 MOCK_VALIDATE ⟹ `get_structure_validator()` 为 None ⟹ 完全跳过
        #   （行为与无结构校验一致，绝不误报）。
        _sv_get = getattr(_contract, "get_structure_validator", None)
        if callable(_sv_get):
            _sv = _sv_get()
            # ★槽位化（依赖方向 加严层 → mock）：mock 不认识加严层，只从
            #   `mock_hooks` 取已注册的查询处理器。未注册（没装加严层）时
            #   整块跳过 —— 与「无结构校验」完全一致，既不误报也不静默放行。
            from mock_hooks import get as _hook_get  # noqa: PLC0415

            get_local_structure = _hook_get("cv7_local_structure")
            get_remote_declaration = _hook_get("cv7_remote_declaration")
            if _sv is not None and get_local_structure is not None:

                # ★口径与其他校验器相反：信息缺失 ⟹ FAIL（主人明确要求强校验）。
                #   ValidationError 必须上抛（把静默错位转成显式失败）。
                # ★`read` 是接收侧（D 拉 P）；`write` 是发送侧（P 推 D）。
                _is_receiver = str(kind).strip().lower().endswith("read")
                # ★★按 `session_id` 取声明（2026-09-24 对抗审查 #4）：真源码
                #   `kv_caches_base_addr[engine_id][handshake_port]` 支持**多对端
                #   并存**（`:990-992`）⟹ 单全局声明会被后握手的 P 覆盖 ⟹ 多
                #   P/多 D 拓扑下拿**别的 P** 的声明比对（假 PASS / 假 FAIL）。
                #   分桶键 = `session_id`（真源码传输引擎接口唯一关联对端者）。
                _local = get_local_structure()
                # ★★角色判据修正（2026-09-24 对抗审查 #3）：**优先用真源码
                #   `kv_role`**（`:1532` `self.kv_role = kv_transfer_config.kv_role`，
                #   取值 `kv_producer`=P 发送侧 / `kv_consumer`=D 接收侧），而非
                #   `kind`（方法名）。
                #   ★为什么必须改：真部署**每一笔传输都是 `read`**
                #   （`:705`/`:723`/`:824`；`batch_transfer_sync_write` 全仓
                #   **0 命中**）⟹ 仅按 `kind` 判 ⟹ `local_is_receiver` **恒 True**
                #   ⟹ `write` 路径在真部署中是**死路径**，而"发送侧本端声明即 P
                #   声明"这一正确口径**永不生效**（P 侧也会被当接收侧要求
                #   `remote-channel` ⟹ 真 P 进程**必然 FAIL**）。
                #   `kv_role` 是**角色**（进程级稳定），`kind` 是**操作**
                #   （方向可变）⟹ 角色判据必须挂在角色上。
                _role = _local.get("kv_role")
                if _role == "kv_consumer":
                    _is_receiver = True
                elif _role == "kv_producer":
                    _is_receiver = False
                else:
                    # 回落：无 `kv_role`（未装登记器 / 手工快照）时按操作方向判
                    _is_receiver = str(kind).strip().lower().endswith("read")
                _sv(remote=get_remote_declaration(session_id),
                    local=_local,
                    local_is_receiver=_is_receiver,
                    # ★★循环F③（#438）PP-aware：本笔传输**实际配对组数**
                    #   （= 本次 batch_transfer 里 D 侧的 src/dst 地址组数）。
                    #   PP 分段拓扑下 D 对每个 P PP worker **独立传输该段的层**
                    #   （真源码 `_transfer_kv_cache_all_groups` per-session +
                    #   `pp_layer_indices` 滤段层 `:820-830`）⟹ CV7 维度① 绝不能用
                    #   D **全量**组数（177）去比单段声明（36/45/51）—— 那必然
                    #   假阳性。改传本次传输的**段内实际组数**让 CV7 做 per-session
                    #   配对校验（真机同几何下段内 balanced，transmission 实测量
                    #   dst=36 == PP3 段声明 36）。
                    cur_group_count=len(src_list))

    def _do_move(self, kind: str, src_list, dst_list, length_list) -> None:
        """**真搬**：把 src 地址的内容搬到 dst 地址（跨进程经 shm 中转）。

        ★店主 2026-09-18 裁定「真搬（shm 中转 + memcpy）」后实装。

        两条路径（按 src/dst 在**本进程**是否可寻址自动选）：

        | 情形 | 含义 | 做法 |
        |---|---|---|
        | **src 在本地已注册**（P 端 `write`：src=本地 KV） | 数据在本地内存 | ① 导出本地 src → shm；② 若 dst 也在本地（同进程回环）直接 memmove |
        | **dst 在本地已注册**（D 端 `read`：dst=本地 KV） | 数据要从远端来 | 从 src 对应的 shm（**由 src 地址参数复现名字**）attach → memmove 进本地 dst |

        ★为什么用"地址参数复现 shm 名"而不是"控制面握手"：
        真源码两端交换的正是**这些地址值**（`remote_kv_caches_base_addrs`
        由 `mooncake_hybrid_connector.py:1583` 的 `get_rpc_port` + 元数据通道传递）。
        mock 沿用同一份参数 ⟹ 两端对同一地址**必然算出同一 shm 名**
        ⟹ 无需额外控制面协议，且**不改真源码任何一行**。

        失败时**静默**（真搬是尽力而为的增强；主判据仍是 `_transfer_log` 记账
        + F3 契约校验）。
        """
        for i in range(min(len(src_list), len(dst_list), len(length_list))):
            src = int(src_list[i])
            dst = int(dst_list[i])
            ln = int(length_list[i])
            if ln <= 0:
                continue
            # ★CV1-内容（P0-1 / L4 → ★档1 2026-10-26 起**按需**）：本笔搬运的**源字节**
            #   —— 在真搬**现场**捕获。★为什么在"现场"取而不是按地址猜：读方向
            #   （D 端拉）时 src 是**远端**地址，本进程按该地址查到的是**自己的**
            #   dst 段（同地址不同物理页）；若按地址猜就会拿到错的内容。故源内容
            #   **只能**在 memcpy 处拿真值。
            #   ★档1 语义（主人 2026-10-26 裁定）：KV 半记账（empty，物理稀疏）下
            #   字节比对 0==0 无意义；且不怀疑 CPU/内存搬运执行错误（host memcpy
            #   不会错 —— 字节比对验证的是 mock 自家搬运 = SR19 mock-verify-mock
            #   违规）。真正 vllm KV 风险由 F3 / CV2a / CV4b / CV7 / L1~L3 覆盖；
            #   长度/可寻址参数校验由 cv1_move（F3 链）+ 本函数可寻址门覆盖。
            #   ⟹ 默认**不捕获**（省每次传输的 GB 级 bytes() 拷贝开销）；
            #   `MOCK_KV_CONTENT_CHECK=1` 时恢复原字节比对（真内容场景按需）。
            need_content = os.environ.get("MOCK_KV_CONTENT_CHECK", "0") == "1"
            src_bytes: bytes | None = None
            # ★CV1-内容：**只有真的往 dst 写了字节**才比对（`dst_written`）。
            #   ★为什么需要这个门（实测踩坑）：P 端 `write` 的 mock 语义是
            #   "把 src 导出到 shm（供对端 read）"，**并不写 dst**（dst 是远端
            #   物理页，由 D 端 `read` 时写入）。若在 write 侧比对 dst，读到的
            #   是 D 端注册时导出的**陈旧内容** ⟹ **假阳性**。
            #   ⟹ 门 = "本次 `_do_move` 确实 memcpy 进了 dst"。
            dst_written = False
            try:
                if kind == "write":
                    # P 端推：src 是本地 KV → 导出到 shm（供对端 read）
                    src_reg = self._resolve_shm(src)
                    if src_reg is not None:
                        shm, size = src_reg
                        n = min(ln, size)
                        if need_content:
                            src_bytes = bytes(shm.buf[:n])  # ★导出前取源内容
                        self._export_to_shm(src, n, shm)
                        # ★同进程回环（src 与 dst 指向**本进程同一缓冲**）可以直接搬；
                        #   否则 dst 是**远端**物理页 —— P 端只负责把数据放进 shm
                        #   （由 D 端 `read` 真写入自己的 dst）⟹ **不算写了 dst**。
                        #   ★判据 = dst 是**本进程注册过的**地址（本地），而非
                        #   "能按名 attach 到 shm"（远端段也能 attach，会误判）。
                        if int(dst) in self._regions and int(src) in self._regions:
                            dst_reg = self._resolve_shm(dst)
                            if dst_reg is not None:
                                shm_d, size_d = dst_reg
                                self._import_from_shm(dst, min(ln, size_d), shm_d)
                                dst_written = True
                else:
                    # D 端拉：dst 是本地 KV ← 从 src 对应的中转区导入
                    # ★dst 必须是**本进程注册过的**本地地址（D 端自己要落数据的那段）。
                    #   否则按名 attach 到的是远端段 ⟹ 不是"写本地 dst"。
                    dst_reg = (self._resolve_shm(dst)
                               if int(dst) in self._regions else None)
                    if dst_reg is not None:
                        dst_shm, dst_size = dst_reg
                        src_reg = self._resolve_shm(src)
                        if src_reg is not None:
                            src_shm, src_size = src_reg
                            # ★优先搬进**本地 dst 的中转区**（远端场景下 dst 也在
                            #   本进程注册；这样对端/本进程后续读 dst 都能看到）
                            n = min(ln, dst_size, src_size)
                            if need_content:
                                src_bytes = bytes(src_shm.buf[:n])  # ★搬前取源内容
                            # ★真搬（档1 保 F2 语义）：用 src 中转区**直接切片拷贝**
                            #   进 dst 中转区（memoryview 拷贝，无中间 bytes；
                            #   此前 `= src_bytes` 在默认档1 下 src_bytes=None ⟹
                            #   TypeError 被吞 ⟹ dst 没写进 —— 2026-10-26 修复）
                            dst_shm.buf[:n] = src_shm.buf[:n]
                            # 同时写入 dst 的**真 buffer**（若可获取）
                            self._import_from_shm(dst, min(ln, dst_size), src_shm)
                            dst_written = True
                        # 无 src 映射时：保持 dst 现状（不伪造数据）
            except Exception:  # noqa: BLE001
                continue
            # ★CV1-内容（→ 档1 2026-10-26）：搬之后取目标字节，与源字节比对
            #   （★这是 L4 判据的落点）。
            #   ★档1 下 `_do_move` 默认不捕获 `src_bytes`（见上 `need_content`）
            #   ⟹ `_check_content` 收到 None 即静默放行（内容层降级，不再逐字节
            #   比对）。仅 `MOCK_KV_CONTENT_CHECK=1` 时恢复字节比对。
            #   ★ValidationError **不吞**（`_check_content` 无 catch）——
            #   内容错必须显式失败（opt-in 形态下仍成立，SR18 诉求保留在开关内）。
            if dst_written:
                self._check_content(dst, ln, src_bytes)

    def _digest_at(self, addr: int, length: int) -> str | None:
        """取 ``addr`` 处 ``length`` 字节的 sha256（★安全：走 `_buf_of`/shm 白名单）。

        ★**这是"搬之后的目标内容"取值口**：优先读**本进程真 buffer**
        （`_objs` 白名单，跨进程 obj 也可）；拿不到再退到该地址的 shm 中转区
        （大 KV 常态：数据在 shm）。两者都拿不到 ⟹ ``None``（信息不足 ⟹ 内容校验跳过）。

        ★**绝不能**裸读任意地址（`ctypes.string_at`）—— 假地址会 SIGSEGV
        （实战踩坑，2026-09-18），故只走白名单。
        """
        n = int(length)
        if n <= 0:
            return None
        # ① 优先真 buffer（`_objs` 白名单；含跨进程的 obj）
        buf = self._buf_of(int(addr))
        if buf is not None:
            try:
                if len(buf) >= n:
                    return hashlib.sha256(bytes(buf[:n])).hexdigest()
            except Exception:  # noqa: BLE001
                pass
        # ② 退到 shm 中转区（大 KV 常态：数据在 shm，不在 `_objs`）
        reg = self._resolve_shm(int(addr))
        if reg is not None:
            shm, size = reg
            try:
                if size >= n:
                    return hashlib.sha256(bytes(shm.buf[:n])).hexdigest()
            except Exception:  # noqa: BLE001
                pass
        return None

    def _check_content(self, dst: int, length: int,
                       src_bytes: bytes | None) -> None:
        """把「源字节 vs 目标字节」交给 CV1-内容校验器（★L4 判据 → 档1 降级）。

        ★★**档1（2026-10-26）语义**：主人裁定不怀疑 CPU/内存搬运执行错误
        （host memcpy 不会错 —— 逐字节比对验证的是 mock 自家搬运 = SR19
        mock-verify-mock 违规），且 KV 半记账（empty）下内容物理稀疏、比对
        0==0 无意义。⟹ 默认 `src_bytes is None`（`_do_move` 不捕获）即**静默
        放行**；长度/可寻址参数校验由 cv1_move（F3 链）+ `_do_move` 可寻址门
        负责（档1 的 L4 = "传输参数/动作零违例"）。真正的 vllm KV 风险由
        F3 / CV2a / CV4b / CV7 / L1~L3 覆盖。

        ★★**opt-in 恢复**：`MOCK_KV_CONTENT_CHECK=1` 时 `_do_move` 重新捕获
        `src_bytes`，本函数恢复原逐字节/指纹比对（真内容场景按需）。此形态下
        违例必须 `raise`（不吞）—— SR18 诉求保留在开关内。

        ★**信息不足则静默跳过**（源字节未捕获 / 目标 buffer 拿不到）：
        真机上有"传输未真搬"等本就无法比对的情形 ⟹ 不在内容层误报，
        由长度（CV1）/ 身份（CV2）/ 地址（CV4b）等判据负责。

        ★**为什么传 `src_bytes`（不是 src 地址）**：读方向（D 端拉）时 src 是
        **远端**地址 —— 本进程按该地址只能查到自己的 dst 段（同地址、不同物理页）。
        源内容**只能**在 memcpy 现场捕获（见 `_do_move`）。
        """
        if src_bytes is None:
            return
        dst_digest = self._digest_at(int(dst), int(length))
        if dst_digest is None:
            return
        try:
            from mock_mooncake import contract as _contract  # type: ignore

            fn = _contract.get_content_validator()
        except Exception:  # noqa: BLE001
            fn = None
        if fn is None:
            return  # 内容校验器未装 ⟹ 行为与无该判据完全一致（契约 1）
        fn(src_bytes=src_bytes, dst_bytes=None, actual_digest=dst_digest,
           expected_digest=hashlib.sha256(src_bytes).hexdigest())

    def batch_transfer_sync_read(self, session_id, src_list, dst_list, length_list) -> int:
        """批量同步读（D 端从 P 端拉 KV）。

        ★真契约 **4 参数**（亲验 `mooncake_hybrid_connector.py:705,723,824`）：
        ``(session_id, src_list, dst_list, length_list)``。

        **★真搬（2026-09-18 主人裁定后实装）**：不再只记账——
        会把 src 对应中转区的内容**真拷进** dst 地址 ⟹ 之后真源码
        `reformat_kv_cache`（`mooncake_hybrid_connector.py:857-870`）读 dst
        能拿到 P 端写入的 KV（而非未初始化内存）。

        Returns:
            0（真契约：**< 0 即失败**，调用方会 ``raise RuntimeError``）。

        ★CP51/CP53 注入（I2）：命中时返负值，真源码 `:706-712` 会 raise。
        ★CP55/CP56 注入（I4）：命中时**篡改 dst/length 表**（真搬搬到错位置），
          再交给 CV1/CV2/CV4b 校验 —— 本层验的是"硬件静默错位能否被校验器抓到"。
        """
        faulted = self._inject_data_fault("read", list(dst_list), list(length_list))
        if faulted is not None:
            dst_list, length_list = faulted
        self._record("read", session_id, src_list, dst_list, length_list)
        self._do_move("read", src_list, dst_list, length_list)
        bad = self._inject_transfer_fault("read", src_list, dst_list, length_list)
        if bad is None:
            self._success_count += 1
            return 0
        return bad

    def batch_transfer_sync_write(self, session_id, src_list, dst_list, length_list) -> int:
        """批量同步写（P 端把 KV 推给 D）。

        ★真契约 **4 参数**（亲验 `mooncake_layerwise_connector.py:497,1908`）。
        **★真搬**：把本地 src 的内容导出到 shm 中转区（供对端 read）。
        ★CP55/CP56 注入（I4）：同 read 方向（P 端推错位置/半推场景）。
        """
        faulted = self._inject_data_fault("write", list(dst_list), list(length_list))
        if faulted is not None:
            dst_list, length_list = faulted
        self._record("write", session_id, src_list, dst_list, length_list)
        self._do_move("write", src_list, dst_list, length_list)
        # ★CP51/CP53 注入（I2）：同上（write 方向也要能注入，P 端推失败场景）
        bad = self._inject_transfer_fault("write", src_list, dst_list, length_list)
        if bad is None:
            self._success_count += 1
            return 0
        return bad

    def transfer_sync(self, session_id, src, dst, length) -> int:
        """单次同步读（真：doc 26 §6.2 列为 mock 面必覆盖）。**★真搬**。"""
        self._record("sync", session_id, [src], [dst], [length])
        self._do_move("read", [src], [dst], [length])
        # ★CP51/CP53 注入（I2）：单次传输同样支持
        bad = self._inject_transfer_fault("sync", [src], [dst], [length])
        if bad is None:
            self._success_count += 1
            return 0
        return bad

    # ---------- shm 数据面（跨进程中转）----------

    def bind_shm(self, ptr: int, size: int) -> str:
        """取 ``ptr`` 的 shm 名（★真搬后已由 `register_memory` 建好，本函数只查询）。

        ★保留该 API 的理由（2026-09-18 真搬实装后）：
        早期版本（不真搬）中 `register_memory` **不建 shm**，`bind_shm` 是
        "惰性建"的入口；真搬实装后 `register_memory` **立即建 shm**
        （因为真源码注册后即可传输），故本函数退化为**查询**。
        保留它以免破坏既有调用方与测试。

        ★shm 名与 `register_memory` **同源**（`_shm_name_for`）⟹ 跨进程可复现。
        """
        ptr = int(ptr)
        size = int(size)
        name = self._shm_name_for(ptr, size)
        shm = self._create_or_attach_shm(name, size)
        with self._lock:
            self._shm[name] = shm
            self._regions[ptr] = (name, size)
        return name

    def get_shm(self, name: str) -> shared_memory.SharedMemory:
        """取（或跨进程 attach）一个 shm 缓冲区。"""
        with self._lock:
            if name in self._shm:
                return self._shm[name]
        shm = shared_memory.SharedMemory(name=name)
        with self._lock:
            self._shm[name] = shm
        return shm

    # ---------- 收尾 ----------

    def transfer_log(self) -> list[tuple[str, str, int, int, int]]:
        """返回传输记账副本（F3 / S3-3 读）。"""
        with self._lock:
            return list(self._transfer_log)

    def destroy(self) -> None:
        """关闭控制面 + 释放 shm（真：清传输引擎资源）。"""
        with self._lock:
            shms = list(self._shm.values())
            self._shm.clear()
            self._regions.clear()
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._path:
            try:
                os.unlink(self._path)
            except FileNotFoundError:
                pass
            self._path = None
        self._initialized = False


# 进程级单例缓存（对齐真 `global_te` 的语义：每进程一个 TE）
_ENGINES: dict[str, MockTransferEngine] = {}
_ENGINE_LOCK = threading.Lock()


def get_transfer_engine(key: str = "default", **kwargs: Any) -> MockTransferEngine:
    """取/建进程内 TE 单例（真：`GlobalTE.get_transfer_engine`）。

    真源码 `mooncake_transfer_engine.py:11-29` 用双检锁保证每进程只建一个
    ``TransferEngine``；本函数复刻该语义（key 默认为 "default"）。
    """
    with _ENGINE_LOCK:
        eng = _ENGINES.get(key)
        if eng is None:
            eng = MockTransferEngine()
            eng.initialize(**kwargs) if kwargs else None
            _ENGINES[key] = eng
        return eng


def reset_transfer_engines() -> None:
    """销毁全部单例（仅供测试）。"""
    with _ENGINE_LOCK:
        for eng in _ENGINES.values():
            eng.destroy()
        _ENGINES.clear()