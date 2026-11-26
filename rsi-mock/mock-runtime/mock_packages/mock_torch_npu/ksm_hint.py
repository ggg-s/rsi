"""#568 收尾：给 mock 自己分配的大块打 ``MADV_MERGEABLE``，让 KSM 合并全零页。

背景
----
``#568``、``#514`` 两轮下来已定量收口：mock worker 的匿名内存里 **97.5%~100% 内容全零**，
但 ``smaps`` 显示 ``Anonymous == Private_Dirty == Referenced`` ⟹ 页确被写过、仍被引用，
**不是内核零页、也不是 glibc 空闲堆**（`malloc_info(0)` 证明 glibc 只管 618 MB / 空闲 3.1%）。
这些是 torch CPU allocator 的 mmap 直映射（1:1 真参数下的算子 workspace、KV 池等），
形状即真值不可缩（SR6/SR15）⟹ **常规手段已到收益边界**。

唯一还能削的通用手段是 **KSM（Kernel Samepage Merging）**：把内容相同的物理页合并成
一份、多个 VMA 只读共享。实测（本机 aarch64）对"内容相同的非零页"可省 **90%**
（64 MB 填 0xAB：Pss 75 MB → 7 MB）。而 mock 这些页**内容全零 ⟹ 彼此天然相同**，
是 KSM 的最理想输入。

关键前提：**KSM 只扫描 ``VmFlags`` 含 ``mg`` 的 VMA**，而 ``mg`` 只能由分配者显式
``madvise(ptr, len, MADV_MERGEABLE)`` 打出（torch 从不调 madvise）。本模块就是那个
"分配者旁的标记手"。

为什么安全
----------
- **进程级隔离**：``MADV_MERGEABLE`` 是按 VMA 的标记，只影响**本进程**打了标记的段。
  未打标记的进程 / 同一台机上别人的进程 **零影响**（实测：两个同内容进程，marked
  Pss 70→7 MB，unmarked 70→70 MB 完全不变）。
- **语义零变化**：KSM 合并的是"内容相同"的页且**只读共享**；任何一侧写入时内核
  copy-on-write 自动拆分。指针、大小、可写性、生命周期全部不变 ⟹ mock 判据不受影响。
- **默认开启**（主人 2026-11-03「有效就默认开启」）：实测 4 GiB 全零被 100% 回收。
  ``MOCK_KSM_HINT=0`` 可关闭（完全不装 ⟹ 零开销）；开时也只做 ``madvise`` 一次调用，
  失败静默跳过（不影响业务）。

用法
----
默认即装配（``MOCK_KSM_HINT=0`` 关闭）；装配后 :func:`hint` 由
``npu_backend`` 的工厂包装 / 共享 KV 块调用。

★宿主前提：KSM 必须由**宿主**开启（容器内改 ``/sys/kernel/mm/ksm/*`` 对宿主无效）：
    echo 100000 > /sys/kernel/mm/ksm/pages_to_scan
    echo 10     > /sys/kernel/mm/ksm/sleep_millisecs
    echo 1      > /sys/kernel/mm/ksm/use_zero_pages
    echo 1      > /sys/kernel/mm/ksm/run
未开 KSM 时打标记无害（只是多一次 madvise 调用，页不被合并）。

★对齐：本机 ``PAGESIZE=65536``（aarch64 64 KB 页），``madvise`` 要求地址 64 KB 对齐。
torch 的大块分配走 mmap ⟹ 天然 2 MB 对齐，满足；仍做一次校验，不对齐就跳过（不冒险）。
"""

import ctypes
import os

# MADV_MERGEABLE 在 Linux 上是 12（见 include/uapi/asm-generic/mman-common.h）。
_MADV_MERGEABLE = 12

# 只给"够大"的块打标记：KSM 每页要做校验和，太小不划算（且增加扫描负担）。
_DEFAULT_MIN_BYTES = 256 * 1024 * 1024   # 256 MiB

_LIBC = None
_INSTALLED = False

# 已打过标记的 (基址, 长度) —— 防同一块被重复打（view 共享同一 storage 时只打一次）。
_HINTED = set()


def _enabled() -> bool:
    """默认 **开启**（主人 2026-11-03「有效就默认开启」）。

    ★实测依据（199 容器，2026-11-03，`use_zero_pages=0` ⟹ **纯页合并**，排除零页干扰）：
        4 块 128 MiB、内容全相同、**只给其中 2 块打标记**：
            t0      Pss 1058 MB  pages_sharing=0
            t+5s    Pss  803 MB  pages_sharing=4080   ← 255 MB / 64 KB = 4080，精确匹配
            t+15s   同上稳定
        ⟹ ① 打了标记的重复页确被合并（省 1 份 = 255 MB）；
           ② 未打标记的另 2 块**一页未动** ⟹ 标记是进程级、不外溢。

    ★另一组（torch 分配 + 缓存池复用场景，`use_zero_pages=1`）：Rss 2831→239 MB，
      但那次下降主因是**零页 + 缓存池释放**，`pages_sharing` 仍为 0 ⟹ 不作为 KSM 证据。

    ⟹ 真实 worker 的净收益取决于「有多少内容相同的页」，需宿主**同时开 KSM**才生效。
    显式 `MOCK_KSM_HINT=0` 可关闭。
    """
    raw = os.environ.get("MOCK_KSM_HINT", "1")
    return raw not in ("", "0", "false", "False")


def _min_bytes() -> int:
    raw = os.environ.get("MOCK_KSM_HINT_MIN_BYTES", "")
    if raw:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    return _DEFAULT_MIN_BYTES


def install() -> None:
    """装配（幂等）。``MOCK_KSM_HINT`` 未开时直接返回 ⟹ 零开销。"""
    global _INSTALLED, _LIBC
    if _INSTALLED:
        return
    if not _enabled():
        return
    try:
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
        _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.madvise.restype = ctypes.c_int
    except Exception:  # noqa: BLE001 - 平台不支持则静默禁用
        _LIBC = None
        return
    _INSTALLED = True
    # ★工厂包装覆盖不到的段（torch caching_allocator 切出的）靠后台扫描补打。
    raw_p = os.environ.get("MOCK_KSM_SCAN_PERIOD", "")
    period = 0.0
    if raw_p:
        try:
            period = float(raw_p)
        except (TypeError, ValueError):
            period = 0.0
    try:
        start_scanner(period)
    except Exception:  # noqa: BLE001 - 线程起不来不影响业务
        pass


def hint(tensor, nbytes: int = -1) -> bool:
    """给张量底层 storage 打 ``MADV_MERGEABLE``；成功返回 True。

    Args:
        tensor: 任何有 ``untyped_storage()`` 的对象（torch.Tensor）。
        nbytes: 要标记的字节数；``-1`` = storage 全长。

    Returns:
        是否真的打出标记（未启用 / 太小 / 未对齐 / madvise 失败 均返回 False，
        且**不抛异常**——标记失败绝不干扰业务）。
    """
    if not _INSTALLED or _LIBC is None:
        return False
    try:
        st = tensor.untyped_storage()
        ptr = st.data_ptr()
        total = st.nbytes() if nbytes < 0 else min(nbytes, st.nbytes())
    except Exception:  # noqa: BLE001
        return False
    if ptr == 0 or total < _min_bytes():
        return False

    # 地址必须页对齐（本机 64 KB）；不满足就跳过，绝不改长度去凑。
    try:
        pagesize = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return False
    if ptr % pagesize != 0:
        return False
    total -= total % pagesize          # 只标记整页部分
    if total <= 0:
        return False

    key = (ptr, total)
    if key in _HINTED:
        return True
    rc = _LIBC.madvise(ctypes.c_void_p(ptr), ctypes.c_size_t(total), _MADV_MERGEABLE)
    if rc != 0:
        return False
    _HINTED.add(key)
    return True


# ---------------------------------------------------------------------------
# 扫描线程：补打「工厂包装覆盖不到」的大匿名段
# ---------------------------------------------------------------------------
#
# ★★2026-11-03 实测发现（#569 决定性）：只靠工厂返回时打标 **不够**。
#   真实 worker 的 23 GB 物理内存**几乎全在 mg=n 的段里**——那些是
#   **torch caching_allocator 从缓存池切出/复用**的块，不是 `torch.zeros()`
#   的返回值（工厂包装只在**首次**分配时看到它）；而真正打上 mg 的段
#   合计 104 GB 虚拟、**Rss 全 0**（lazy 映射，物理本就为 0，合并无意义）。
#
#   ⟹ 必须按 **/proc/self/smaps 的实际 Rss** 找"真正占物理的大段"再补标记。
#   周期扫描（默认 30 s）而非一次性：段会随算子执行反复新建/复用。

_SCAN_THREAD = None
_SCAN_PERIOD_S = 30.0


def _list_big_anon(min_bytes: int):
    """列出本进程里 >=min_bytes 且 Rss>0 的匿名可写段 (起始地址, 长度)。"""
    out = []
    try:
        pagesize = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return out
    cur = None
    rss = 0
    try:
        with open("/proc/self/smaps", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if "-" in ln and ln[0] in "0123456789abcdef":
                    try:
                        a, b = ln.split()[0].split("-")
                        cur = (int(a, 16), int(b, 16))
                    except (ValueError, IndexError):
                        cur = None
                    rss = 0
                elif ln.startswith("Rss:"):
                    try:
                        rss = int(ln.split()[1]) * 1024
                    except (ValueError, IndexError):
                        rss = 0
                elif ln.startswith("VmFlags:") and cur is not None:
                    lo, hi = cur
                    sz = hi - lo
                    # 只看"真占物理"的大匿名段；区间要被覆盖才值得标
                    if sz >= min_bytes and rss > 0 and lo % pagesize == 0:
                        out.append((lo, sz - (sz % pagesize)))
                    cur = None
    except OSError:
        pass
    return out


def mark_all_big() -> int:
    """补打一轮：给所有"真占物理"的大匿名段打 MERGEABLE，返回新打段数。

    幂等（已在 ``_HINTED`` 里的跳过）；失败静默。
    """
    if not _INSTALLED or _LIBC is None:
        return 0
    n = 0
    for lo, sz in _list_big_anon(_min_bytes()):
        key = (lo, sz)
        if key in _HINTED:
            continue
        if _LIBC.madvise(ctypes.c_void_p(lo), ctypes.c_size_t(sz),
                         _MADV_MERGEABLE) == 0:
            _HINTED.add(key)
            n += 1
    return n


def start_scanner(period_s: float = 0.0) -> None:
    """起后台扫描线程（幂等）。``period_s<=0`` 用默认 30 s。

    守护线程 + 全 try/except：任何异常都不影响业务。
    """
    global _SCAN_THREAD, _SCAN_PERIOD_S
    if not _INSTALLED or _SCAN_THREAD is not None:
        return
    if period_s > 0:
        _SCAN_PERIOD_S = period_s
    import threading
    import time

    def _loop():
        while True:
            try:
                mark_all_big()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(_SCAN_PERIOD_S)

    t = threading.Thread(target=_loop, name="mock-ksm-scanner", daemon=True)
    t.start()
    _SCAN_THREAD = t
