"""#568 诊断：把 worker 里的大内存持有者 dump 出来（``SIGUSR1`` 触发）。

背景
----
2026-11-02 实测（C48-SMG 1:1 P2/D2，20 worker）：单个 worker 的匿名 ``rw-p``
段 Rss 8.08 GiB，其中 7.5 GiB 集中在 7 个 glibc arena heap 扩展块
（2048+1160+1024+1096+3072 MB 连续 + 8192 MB 独立）。抽样读页 **98.3% 内容
全零**，但 ``smaps`` 显示 ``Anonymous == Private_Dirty == Referenced``
⟹ 页确实被写过，**不是内核零页**。

两个关键否证实验（``/tmp/trim_test.py`` / ``trim_test2.py``）证明：

- 8×2 GiB ``malloc``+``memset``+``free`` ⟹ Rss 立刻从 16399 MB 掉回 14 MB；
- 512×4 MB（稳走 arena）+``free`` ⟹ Rss 从 2093 MB 掉回 14 MB。

⟹ glibc **不会**把已 free 的堆留着不放（mmap 块 ``munmap``、arena 段
``heap_trim`` + ``munmap``）。所以那 7.5 GiB **不是"free 了没还"的空闲堆，
而是仍被引用的活内存**，只是内容恰好全零。

⟹ 必须定位**谁持有**。本模块提供 ``SIGUSR1`` 触发的大对象盘点。

用法
----
env ``MOCK_ANON_DUMP=1`` 时装配（见 :func:`install`）；然后

```
kill -USR1 <worker_pid>          # 或 docker exec ... kill -USR1 <pid>
```

结果写到 ``$MOCK_ANON_DUMP`` 指定文件（默认 ``/tmp/mock_anon_dump_<pid>.txt``）。

盘点内容
--------
1. ``gc.get_objects()`` 里所有 ``torch.Tensor``（CPU）、``bytes``、
   ``bytearray``、``memoryview``、``numpy.ndarray`` 的 ≥256 MiB 项，按字节数
   降序（含 shape/dtype/data_ptr，便于与 ``/proc/pid/maps`` 的 VMA 对齐）；
2. ``torch`` 各 device 的 allocator 统计（若可用）；
3. 当前 Rss + 线程数，便于对照。

★只读，不改任何语义；默认不装配 ⟹ 零开销。
"""

import os
import signal
import sys

_INSTALLED = False
_MIN_BYTES = 256 * 1024 * 1024


def _rss_kb() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1])
    except Exception:  # noqa: BLE001
        pass
    return -1


def _describe(obj):
    """返回 (字节数, 类型名, 描述串) 或 None。"""
    import torch

    if isinstance(obj, torch.Tensor):
        nb = obj.numel() * obj.element_size()
        try:
            ptr = obj.data_ptr()
        except Exception:  # noqa: BLE001
            ptr = 0
        # ★#568：带上底层 storage 的真实字节数 + storage 基址。
        #   多个张量若 share 同一 storage（view/as_strided 切片），
        #   它们的 ptr 不同但 storage 基址相同 ⟹ 求和会**重复计数**。
        #   有了 st= 才能在外部按基址去重、算出**真实物理占用**。
        st_ptr = 0
        st_bytes = 0
        try:
            st = obj.untyped_storage()
            st_ptr = st.data_ptr()
            st_bytes = st.nbytes()
        except Exception:  # noqa: BLE001
            pass
        return (nb, "Tensor",
                "%s %s dev=%s ptr=0x%x st=0x%x stMB=%.1f" % (
                    str(obj.dtype), list(obj.shape), obj.device, ptr,
                    st_ptr, st_bytes / 1048576.0))
    if isinstance(obj, bytearray):
        return (len(obj), "bytearray", "<%d bytes>" % len(obj))
    if isinstance(obj, bytes):
        return (len(obj), "bytes", "<sha=%s>" % str(hash(obj) & 0xFFFF))
    if isinstance(obj, memoryview):
        return (obj.nbytes, "memoryview", "<%d bytes>" % obj.nbytes)
    # numpy 不 import（未必装）——按属性 duck-typing 认
    if type(obj).__name__ == "ndarray" and hasattr(obj, "nbytes"):
        try:
            return (int(obj.nbytes), "ndarray",
                    "%s %s ptr=0x%x" % (obj.dtype, list(obj.shape), obj.ctypes.data))
        except Exception:  # noqa: BLE001
            return None
    if type(obj).__name__ == "Storage":
        try:
            return (obj.nbytes(), "Storage",
                    "%s ptr=0x%x" % (obj.dtype, obj.data_ptr()))
        except Exception:  # noqa: BLE001
            return None
    return None


def dump(path: str = "") -> str:
    """盘点并写文件，返回写出的文本（也用于日志）。"""
    import gc

    out = []
    out.append("=== mock anon dump pid=%d rss=%d MB threads=%d ===" % (
        os.getpid(), _rss_kb() // 1024, __import__("threading").active_count()))

    rows = []
    seen_obj = set()
    for obj in gc.get_objects():
        if id(obj) in seen_obj:
            continue
        seen_obj.add(id(obj))
        try:
            d = _describe(obj)
        except Exception:  # noqa: BLE001
            continue
        if d and d[0] >= _MIN_BYTES:
            rows.append(d)
    rows.sort(key=lambda r: -r[0])

    out.append("--- >=%d MiB 大对象 %d 个 ---" % (_MIN_BYTES >> 20, len(rows)))
    tot = 0
    for nb, kind, desc in rows[:60]:
        tot += nb
        out.append("  %9.1f MB  %-12s %s" % (nb / 1048576.0, kind, desc))
    out.append("  (top60 合计 %.1f MB，★含视图重复计数)" % (tot / 1048576.0))

    # ★★按底层 storage 去重 —— 这才是**真实物理占用**。
    #   55 个 [64,6144,512] 张量 ptr 只差 4-8 KB，是同一 storage 的视图；
    #   按对象求和会虚高 40+ 倍。
    by_st = {}
    for obj in gc.get_objects():
        try:
            import torch
            if not isinstance(obj, torch.Tensor):
                continue
            st = obj.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
            by_st[key] = by_st.get(key, 0) + 1
        except Exception:  # noqa: BLE001
            continue
    out.append("\n--- 按 storage 去重：>=64 MiB 的唯一 storage ---")
    uniq = sorted(((nb, ptr, cnt) for (ptr, nb), cnt in by_st.items() if nb >= 64 * 1048576),
                  key=lambda x: -x[0])
    real = 0
    for nb, ptr, cnt in uniq[:30]:
        real += nb
        out.append("  %9.1f MB  st=0x%x  被 %d 个张量共享" % (nb / 1048576.0, ptr, cnt))
    out.append("  (>=64MiB 唯一 storage %d 个，合计 **%.1f MB** ← 真实物理)" % (len(uniq), real / 1048576.0))

    # torch allocator 统计（CPU allocator 在部分版本不可查，try 即可）
    try:
        import torch

        for dev in ("cpu",):
            try:
                st = torch.cuda.memory_stats(dev) if dev != "cpu" else None
                if st:
                    out.append("torch.cuda.memory_stats(%s)=%s" % (dev, st))
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass

    text = "\n".join(out) + "\n"
    if not path:
        path = "/tmp/mock_anon_dump_%d.txt" % os.getpid()
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
    except Exception:  # noqa: BLE001
        pass

    # ★★#568 教训：**绝不在 SIGUSR1 处理器里调 `malloc_info(0, FILE*)`**。
    #   实测 worker 27685 收到信号后执行到 `_IO_fflush` 直接 **Segfault**，
    #   打死了该 worker 并连锁拖垮整个 EngineCore（P 端整实例崩）。
    #   根因：信号处理器在**任意 malloc 内部状态**下被调用，此时重入 glibc
    #   分配器（malloc_info 会遍历 arena 并写 FILE）不安全。
    #
    #   ⟹ malloc_info 改为**独立入口** `dump_malloc_info()`，只能在主线程
    #   （非信号上下文）显式调用，且**必须**通过子进程隔离（fork 后调用，
    #   崩溃不伤 worker）。默认不在 dump() 内产出。
    return text


def dump_malloc_info(path: str = "") -> str:
    """产出 glibc ``malloc_info(0)`` 到 ``path + ".mi"``。

    ★**只能在主线程（非信号处理器）调用**——见 ``dump()`` 尾部注释。
    推荐隔离方式：``fork`` 子进程后调用，或由宿主侧单独注入执行，
    绝不在 :func:`install` 注册的信号处理器路径里跑。

    返回写出的 XML 文本；不可用时返回空字符串。
    """
    try:
        import ctypes

        _libc = ctypes.CDLL("libc.so.6")
        _libc.fdopen.restype = ctypes.c_void_p
        _libc.fdopen.argtypes = [ctypes.c_int, ctypes.c_char_p]
        _libc.malloc_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
        _libc.malloc_info.restype = ctypes.c_int
        _libc.fflush.argtypes = [ctypes.c_void_p]
        _libc.fflush.restype = ctypes.c_int
        _libc.fclose.argtypes = [ctypes.c_void_p]
        _libc.fclose.restype = ctypes.c_int
        if not path:
            path = "/tmp/mock_anon_dump_%d.txt" % os.getpid()
        mi_path = path + ".mi"
        fd = os.open(mi_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        fp = _libc.fdopen(fd, b"w")
        if not fp:
            os.close(fd)
            return ""
        try:
            rc = _libc.malloc_info(0, fp)
            _libc.fflush(fp)
        finally:
            _libc.fclose(fp)
        if rc != 0:
            return ""
        with open(mi_path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:  # noqa: BLE001
        return ""


def install() -> None:
    """装配 ``SIGUSR1`` 处理器（幂等；env ``MOCK_ANON_DUMP`` 控制）。

    ``MOCK_ANON_DUMP=1`` ⟹ 输出到 ``/tmp/mock_anon_dump_<pid>.txt``；
    设为其它非空路径 ⟹ 写到该路径。
    """
    global _INSTALLED
    if _INSTALLED:
        return
    raw = os.environ.get("MOCK_ANON_DUMP", "")
    if not raw or raw == "0":
        return
    path = "" if raw == "1" else raw

    def _handler(signum, frame):  # noqa: ARG001
        try:
            dump(path)
        except Exception:  # noqa: BLE001 - 诊断失败绝不干扰业务
            pass

    try:
        signal.signal(signal.SIGUSR1, _handler)
    except (ValueError, OSError):
        return  # 非主线程装配 / 平台不支持：静默跳过
    _INSTALLED = True
