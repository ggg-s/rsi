"""B4：显存水位记账（逻辑记账 + ★F36 真内存占用）。

对齐 C10 决议：水位管"vllm 看到的容量上限"，`MOCK_REAL_ALLOC=1` 管"真分配（OOM 测试）"，
两者解耦。默认假分配 → 张量交给真 torch 管理（占 CPU RAM），水位仅记账。

★★F36（2026-09-21，主人裁定候选 A）：``mem_get_info`` 的 free 必须**同时反映真内存占用**。

- **为什么必须**：vllm-ascend ``worker/worker.py:581`` 断言
  ``init_snapshot.free_memory > after_profile.free_memory``（**严格大于**；上游 vllm 是 ``>=``）。
  真卡上 ``profile_run`` 真吃显存 ⟹ free 必降 ⟹ 成立。
  若 mock 的 free 只由 ``_allocated``（纯逻辑记账，恒 0）决定，则恒 ``64 > 64`` 为假
  ⟹ **必然报 "Error in memory profiling"**（容器内实测复现）。
- **为什么用 RSS**：CPU-only torch（容器内 2.10.0+cpu）的
  ``torch.cuda.memory_allocated()`` **恒 0**（亲验：分配 512MB 后仍为 0）
  ⟹ 读 torch allocator 统计**不可用**。进程 RSS（``/proc/self/statm``）
  亲验精确跟踪真分配（512MB 分配 ⟹ RSS +512MB）。
- **为什么不破坏 KV 预算**：KV 预算 = ``total_memory × gpu_memory_utilization``
  - profile 出的 ``non_kv_cache_memory``（``worker.py:469/590``）
  ⟹ **只依赖 total（水位）**，不依赖 free 的绝对值。故 free 反映 RSS 只影响
  断言成立性，不会压低 KV cache 分配。

配置（环境变量）：
- ``MOCK_NPU_MEM_GB``: 水位上限（GB），默认 64
- ``MOCK_REAL_ALLOC``: ``=1`` 时真分配（占 CPU RAM），默认 0（假分配）
"""

from __future__ import annotations

import os
import threading

_WATERMARK_GB = 64.0
_allocated = 0        # 已分配字节（逻辑记账）
_reserved = 0         # 保留字节（逻辑记账）
_baseline_rss = 0     # ★F36：configure() 时的 RSS 基线（扣掉框架常驻）
_LOCK = threading.RLock()


def _current_rss() -> int:
    """当前进程 RSS（字节）。非 Linux/不可读时返回 0（退化：不影响逻辑记账）。

    ★为什么读 ``/proc/self/statm`` 而非 ``resource.getrusage().ru_maxrss``：
    后者是**历史峰值**（只增不减）⟹ 释放后不回落 ⟹ 无法反映 "free 回升"。
    ``statm`` 第 2 字段是**当前** RSS（mocked 环境亲验可回落）。
    """
    try:
        with open("/proc/self/statm", "rb") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:  # noqa: BLE001 - 非 Linux / 权限受限 ⟹ 退化
        return 0


def _rss_used() -> int:
    """自 ``configure()`` 以来进程真占用的增量（字节）。"""
    cur = _current_rss()
    if cur == 0:
        return 0
    return max(0, cur - _baseline_rss)


def configure(mem_gb: float | None = None) -> None:
    """设置水位上限（GB）+ ★F36 快照 RSS 基线。

    ★基线取在 ``configure()``（mock 装配完成时刻）⟹ 扣掉解释器/框架/
    依赖 import 的常驻占用，只把"运行期真吃的内存"计入 free 的下降量。
    """
    global _WATERMARK_GB, _baseline_rss
    if mem_gb is None:
        mem_gb = float(os.environ.get("MOCK_NPU_MEM_GB", "64"))
    _WATERMARK_GB = float(mem_gb)
    _baseline_rss = _current_rss()


def watermark_bytes() -> int:
    """水位上限（字节）。"""
    return int(_WATERMARK_GB * 2**30)


def real_alloc_enabled() -> bool:
    """``MOCK_REAL_ALLOC=1`` 时返回 True（真分配，用于 OOM 测试）。"""
    return os.environ.get("MOCK_REAL_ALLOC", "0") == "1"


# ★★CP46-CP48（I3，2026-09-22）：OOM 精确注入（FI-L2）。
#
# **与水位 OOM 的区别**：水位 OOM（上方原有逻辑）是"真把水位吃满"
# —— 它验的是**容量管理**。而 CP46-48 要验的是**业务在
# 特定时点遇 OOM 后的健壮性**（醍制不同阶段：权重加载 /
# KV 申请 / 运行中）—— 故需 "第 N 次分配时 OOM"的**精确注入**，
# 而不是"把水位调小"（后者会连第一次分配都过不去）。
#
# 环境变量：
#   - ``MOCK_INJECT_OOM_AT_ALLOC=N``：第 N 次 `record_alloc` 时抛 OOM
#   - ``MOCK_INJECT_OOM_AT_TOKEN=N``：语义同上（按 SR7.5 命名；
#     token 数与分配次数在 vllm 里近似同步）
#
# ★未设时**零开销**（§8c.1 契约 1）：先读 env，未设直接返回，
# 不进入计数器分支。
_OOM_ALLOC_TICKS = 0


def _maybe_inject_oom(nbytes: int) -> None:
    """按 env 在第 N 次分配时抛 OOM（真机行为：``RuntimeError: NPU out of memory``）。"""
    global _OOM_ALLOC_TICKS
    import os as _os

    raw = _os.environ.get("MOCK_INJECT_OOM_AT_ALLOC") or _os.environ.get(
        "MOCK_INJECT_OOM_AT_TOKEN"
    )
    if raw in (None, ""):
        return  # ★契约 1：未设 ↹ 零开销
    try:
        at = int(raw)
    except ValueError:
        return
    _OOM_ALLOC_TICKS += 1
    if _OOM_ALLOC_TICKS == at:
        try:
            from mock_inject import faults  # type: ignore

            faults.log_injected(
                "oom",
                f"第 {_OOM_ALLOC_TICKS} 次分配（{nbytes} bytes）注入 OOM"
                "↹ 抛 RuntimeError（真机显存不足行为）",
            )
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"NPU out of memory. Tried to allocate {nbytes} bytes "
            f"(injected at allocation #{at})"
        )


def record_alloc(nbytes: int) -> None:
    """记一次分配（超水位即抛 OOM，模拟真卡的 ``RuntimeError: NPU out of memory``）。

    ★CP46-48（I3）：除水位外，还按 ``MOCK_INJECT_OOM_AT_ALLOC/_AT_TOKEN``
    注入"第 N 次分配 OOM"（未设时零开销）。
    """
    global _allocated, _reserved
    _maybe_inject_oom(nbytes)
    with _LOCK:
        if _allocated + nbytes > watermark_bytes():
            raise RuntimeError(
                f"NPU out of memory. Tried to allocate {nbytes} bytes, "
                f"watermark is {watermark_bytes()} bytes"
            )
        _allocated += nbytes
        _reserved += nbytes


def record_free(nbytes: int) -> None:
    """记一次释放（配平）。"""
    global _allocated, _reserved
    with _LOCK:
        _allocated = max(0, _allocated - nbytes)
        _reserved = max(0, _reserved - nbytes)


def memory_allocated(device=None) -> int:
    """★**纯逻辑记账**（不含 host RSS）——对齐真机语义。

    真机 ``torch.npu.memory_allocated()`` 是 **NPU allocator 的统计**，
    与 host 侧 RSS 无关 ⟹ mock 只回逻辑记账量（F36 的 RSS 只进
    :func:`mem_get_info` 的 free，不进本 API）。

    ★为什么不一致：``MemorySnapshot``（``vllm/utils/mem_utils.py:120-124``）
    用本值与 ``total - free`` 相减得 ``non_torch_memory``；若本 API 含 RSS，
    会与真机语义偏离，且既有测试（``test_stage6_scenarios.py`` SC5）
    期望的是纯记账配平语义。RSS 只用于让 free 真下降（F36 断言）。
    """
    with _LOCK:
        return _allocated


def max_memory_allocated(device=None) -> int:
    with _LOCK:
        return _allocated


def memory_reserved(device=None) -> int:
    """★**含 host RSS 增量**（F37 口径对齐）——见下。

    ## 为什么必须含 RSS（容器内实测 ``/tmp/f45_tp2.log``）

    ``MemorySnapshot``（``vllm/utils/mem_utils.py:120-124``）::

        cuda_memory      = total - free        # free 含 RSS ⟹ cuda 含 RSS
        torch_memory     = memory_reserved()   # 若不含 RSS ⟹ 差 = 整块 RSS
        non_torch_memory = cuda_memory - torch_memory

    F36 让 ``free`` 含 RSS 后，若本 API 不含 RSS，则
    ``non_torch_memory`` 会把**整块 RSS 增量**（实测 39.16 GiB：权重 + 激活）
    算成"非 torch 占用"，直奔 ``non_kv_cache_memory``
    （``worker.py:572``）⟹ ``KV = requested(32) - 39.16 = -7`` ⟹
    ``ValueError: No available memory for the cache blocks``（F37）。

    本 API 含 RSS ⟹ ``non_torch = 39.16 - 39.16 = 0`` ⟹ ``KV = 32 GiB``
    （正是主人确认的目标量级）。语义上也自洽：``memory_reserved`` 在真机
    是"PyTorch 从 device 拿到的总字节"，进程真占用理应计入。

    ★与 :func:`memory_allocated` / :func:`memory_stats` **故意不同口径**：
    后两者保持纯逻辑记账（真机是 NPU allocator 统计，与 host RSS 无关），
    且既有测试（SC5）依赖其配平语义；若给它们也加 RSS，
    ``torch_peak_increase`` 会变成 RSS 增量，``non_kv`` 又回到 39 GiB。
    """
    with _LOCK:
        return _reserved + _rss_used()


def max_memory_reserved(device=None) -> int:
    with _LOCK:
        return _reserved + _rss_used()


def memory_stats(device=None) -> dict:
    """显存统计（对齐 ``torch.npu.memory_stats``，也被搬到 ``torch.accelerator``）。

    ★为什么必须有：`vllm_ascend/patch/platform/patch_torch_accelerator.py:14`
    直接赋值 ``torch.accelerator.memory_stats = torch.npu.memory_stats``
    ⟹ 取属性即 `AttributeError`（不是可容错的 hasattr 访问）。
    契约消费点 = `vllm/utils/mem_utils.py:104` /
    `vllm/v1/worker/gpu_worker.py:412`，
    两者都取 ``"allocated_bytes.all.peak"`` 键。

    Returns:
        含 ``allocated_bytes.all.peak`` / ``allocated_bytes.all.current`` 的 dict
        （其余常见键一并给全，避免消费方 `.get` 之外的直取 KeyError）。
    """
    with _LOCK:
        return {
            "allocated_bytes.all.peak": _allocated,
            "allocated_bytes.all.current": _allocated,
            "allocated_bytes.all.allocated": _allocated,
            "allocated_bytes.all.freed": 0,
            "reserved_bytes.all.peak": _reserved,
            "reserved_bytes.all.current": _reserved,
            "active_bytes.all.peak": _allocated,
            "active_bytes.all.current": _allocated,
        }


def reset_peak_memory_stats(device=None) -> None:
    """重置峰值统计。

    ★为什么必须有：`patch_torch_accelerator.py:16` 同款直接赋值
    （``torch.npu.reset_peak_memory_stats``）。
    本 mock 的记账不区分 current/peak（`max_memory_allocated` 即返回
    `_allocated`）⟹ 语义上无峰值可重置，空实现即可（对齐 `empty_cache`）。
    """
    return None


def mem_get_info(device=None) -> tuple[int, int]:
    """返回 ``(free, total)``（对齐 ``torch.npu.mem_get_info``）。

    ★F36：free = 水位 −（逻辑记账 + **真内存增量**）⟹ ``profile_run``
    真吃内存时 free 真降，使 ``worker.py:581`` 的严格大于断言天然成立
    （详见模块 docstring 的 F36 段）。
    """
    with _LOCK:
        total = watermark_bytes()
        return (max(0, total - _allocated - _rss_used()), total)


def empty_cache() -> None:
    return None


def set_per_process_memory_fraction(fraction: float, device=None) -> None:
    """按比例缩放水位（对齐 ``torch.npu.set_per_process_memory_fraction``）。"""
    global _WATERMARK_GB
    _WATERMARK_GB = float(os.environ.get("MOCK_NPU_MEM_GB", "64")) * float(fraction)


def reset() -> None:
    """仅供测试复位（生产路径禁用）。"""
    global _allocated, _reserved, _baseline_rss
    with _LOCK:
        _allocated = 0
        _reserved = 0
        _baseline_rss = _current_rss()