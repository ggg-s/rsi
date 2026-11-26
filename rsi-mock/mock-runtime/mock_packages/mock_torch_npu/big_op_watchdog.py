"""层 3：大操作 watchdog —— 自动发现「本该在 NPU 执行、却落到 CPU 真做」的未知形态。

## 为什么需要（主人 id:cgy8sl「要根治，后续还可能更新 vllm」）

层 1（`weight_fastload` 短路加载栈的 `copy_`/`contiguous`/`empty_like`）与
层 2（`vllm_custom_ops` 按 `fake_impl` 自动绑假值）都是**主动拦截**：
各靠一个判据（帧名/声明）覆盖已知形态。但**未来 vllm 升级或主人打补丁**可能引入
**新的、判据未覆盖的"大真做"**（如另一种"把权重在 CPU 上物化"的 API 形态）。

本模块是**被动探测**：不预判任何名字，只观测「**单次操作真分配的字节数**」，
超过阈值即落盘记账（**不 raise**，观察式）。任何层 1/2 漏掉的"新形态大真做"
**必被捕获**，供 E2E 门 L7（**账本含 `in_wload_stack=True` 记录 ⟹ FAIL**）自动报警。

## 判据（结构性，非名字清单）

- **对象**：张量工厂族（`torch.empty_like/zeros_like/ones_like/full_like/
  empty/zeros/ones/full/clone`）+ `Tensor.copy_`/`contiguous`/`to`。
  这些是「分配/搬运大块内存」的**结构性入口**（vllm 造大张量必经此处）。
- **阈值**：单次操作**真实分配字节数**（`untyped_storage().nbytes()`，★**不是**
  `numel × element_size` —— 后者会用逻辑形状把层 1 的廉价 `expand` 视图误判为大分配，
  实测曾致 1204 次假阳性，见 `_real_nbytes`）> `MOCK_BIGOP_THRESH_BYTES`
  （默认 1 GiB）。1 GiB 远大于正常激活/KV 分块（KV 单块 ~1.5MB），
  但远小于"权重物化"（单层 GB 级）⟹ 区分度足。
- **落盘**：`MOCK_BIGOP_LEDGER`（JSONL，与 `MOCK_VIOLATION_LEDGER` 同范式，
  跨进程可读）。**不 raise** —— 观察式，避免误伤正常大分配（如 KV cache 真申请）。
- ★**报警标记 `in_wload_stack`**：落盘时用层 1 的同一判据
  （`weight_fastload.in_weight_load_stack()`）标出该次超阈操作**是否在权重加载栈内**。
  这是判"层 1/2 是否失效"的关键 —— 见下节。

## 与 KV 真申请的关系（硬约束：不误伤）

KV cache 真申请（`torch.zeros(..., device=self.device)`，主人裁定"真申请"）可能
超过阈值 ⟹ **会被记账**。但它的**调用栈不在权重加载栈内**
（KV 分配发生在 `initialize_kv_cache_tensors`，与 `load_weights` 链无交集）
⟹ 落盘记录 `in_wload_stack=False` ⟹ **E2E 门 L7 不报警**（只观测）。
反之，若"权重物化"漏过层 1/2（如 vllm 升级引入新 API），它**必在权重加载栈内**
⟹ `in_wload_stack=True` ⟹ L7 **FAIL**。这样既"面向未来"（不依赖 API 名清单）
又不误伤 KV。

## 设计原则（对齐 CLAUDE.md 强制约束）

- **不预判名字** ⟹ 面向未来（vllm 升级/补丁引入的新形态自动覆盖）；
  报警靠"是否在权重加载栈"这**一**结构性判据，靠 `in_wload_stack` 区分"新形态大真做"
  与"合法 KV 真申请"。
- **只改"怎么做"不改"调不调"**：仍调用原实现，只在超阈时**记账**。
- **不动真源码**（落点全在 `mock_packages/`）。
"""
from __future__ import annotations

import os
from typing import Any, Callable

_installed = False

# 单次操作字节阈值（默认 1 GiB；0 或负数 = 关闭）
_DEFAULT_THRESH = 1 << 30  # 1 GiB

# 包装的工厂族（模块级 `torch.<name>`）
_FACTORY_FNS = (
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
    "empty",
    "zeros",
    "ones",
    "full",
    "clone",
)

# 包装的张量方法（`Tensor.<name>`）
#
# ★（2026-10-12 实测修正）这些**搬运/视图类**方法**不**在"新分配"语义内：
#   - `copy_` **原地写** dst（不新建 storage）；返回 `self`（dst）⟹ 按返回值
#     storage 判超阈会把「dst 本身很大」误判为"新分配"（实测 44032 次假阳性，
#     dst 达 96 GiB）。它属**搬运**，其正确性由层 1 短路 + CV1 内容校验覆盖。
#   - `to`/`contiguous` 在**无拷贝**时返回 `self`／源视图 ⟹ 同理假阳性。
# ⟹ 层 3 watchdog **只观测工厂族**（返回值**必为新 storage**，语义 = "真分配"）。
#   保留常量以供诊断/未来需要时启用（env `MOCK_BIGOP_WATCH_METHODS=1`）。
_TENSOR_METHODS = ("copy_", "contiguous", "to")

_LEDGER_EVENTS = 0


def _dump_stacks_enabled() -> int:
    """`MOCK_BIGOP_DUMP_STACKS=N`：前 N 次超阈记账时**附带调用栈**（诊断用）。

    用途：当 watchdog 报警而不知"哪个 API 形态在物化权重"时，抓栈即可定位
    （见 2026-10-12 定位 `torch.empty(2 GiB)` 调用点）。
    """
    raw = os.environ.get("MOCK_BIGOP_DUMP_STACKS")
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def _capture_stack() -> list[str]:
    """抓当前调用栈（去掉 watchdog 自身帧），用于落盘诊断。"""
    import traceback

    frames = traceback.extract_stack()
    out: list[str] = []
    for fr in frames[:-2]:  # 去掉本函数与调用它的 _record 帧
        name = os.path.basename(fr.filename)
        if name in ("big_op_watchdog.py",):
            continue
        out.append(f"{name}:{fr.lineno}:{fr.name}")
    return out[-25:]  # 保留最内 25 帧


def threshold_bytes() -> int:
    """读阈值（env `MOCK_BIGOP_THRESH_BYTES`；<=0 表示关闭）。"""
    raw = os.environ.get("MOCK_BIGOP_THRESH_BYTES")
    if raw is None:
        return _DEFAULT_THRESH
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_THRESH


def enabled() -> bool:
    """是否启用（阈值 > 0）。"""
    return threshold_bytes() > 0


def _real_nbytes(obj: Any) -> int:
    """★（2026-10-12 实测修正）返回张量**真实分配的底层存储字节数**。

    ## 为什么不能用 `numel × element_size`（曾致 1204 次假阳性）

    层 1（`weight_fastload._cheap_like`）刻意用「**单元素 + `expand` 视图**」造廉价
    等形张量（shape 保留、底层只 1 个元素）⟹ **`numel()` 仍返回逻辑大小**（如 2e9），
    但**真实分配只有 1 个元素**。用 `numel × element_size` 判超阈 ⟹ **把层 1 的廉价
    视图误判为 2 GiB 大真做**（实测容器 regress 账本 1204 行全是这个假阳性）。

    ## 正确判据

    `tensor.untyped_storage().nbytes()` = **底层 storage 的真实字节数**（expand/
    transpose 等视图共享 storage ⟹ 不会放大）⟹ 精确反映「这次操作真分配了多少内存」。

    实测对照（int8，逻辑 shape=2e6）：
    - expand 视图：`untyped_storage().nbytes()==1`（真·廉价）✅
    - 真分配：`untyped_storage().nbytes()==2000000` ✅

    兜底：某些张量/非张量取不到 storage ⟹ 回退 `numel × element_size`（保守，
    宁可多记也不漏记；但仅在前者不可用时）。
    """
    try:
        st = obj.untyped_storage()
        return int(st.nbytes())
    except Exception:  # noqa: BLE001
        try:
            return int(getattr(obj, "numel", lambda: 0)()) * int(
                getattr(obj, "element_size", lambda: 0)())
        except Exception:  # noqa: BLE001
            return 0


def _record(event: str, obj: Any) -> None:
    """记录一次超阈的大操作（★不 raise，观察式）。

    ★记录 `in_wload_stack` 标记（层 3 判据的关键）：复用层 1 的
    `weight_fastload.in_weight_load_stack()` 判据，标出该次超阈操作**是否发生在
    权重加载上下文**。
    - `in_wload_stack=True` ⟹ **层 1/2 漏拦截的权重物化新形态** ⟹ E2E 门 L7 应 FAIL；
    - `in_wload_stack=False` ⟹ 正常大分配（KV 真申请 / 激活缓冲）⟹ 只观测、不报警。
    这样门判据既能"面向未来"（不依赖具体 API 名，只看"在不在权重加载栈"），
    又不会误伤 KV 真申请（主人裁定 KV 真申请 + 真搬）。

    ★`bytes` 用 `_real_nbytes`（底层 storage 真实字节，**不是** `numel×element_size`）
    —— 见 `_real_nbytes` docstring（曾致 1204 次假阳性）。
    """
    global _LEDGER_EVENTS
    led = os.environ.get("MOCK_BIGOP_LEDGER")
    if not led:
        return
    try:
        import json as _json
        import time as _time

        numel = int(getattr(obj, "numel", lambda: 0)())
        esize = int(getattr(obj, "element_size", lambda: 0)())
        nbytes = _real_nbytes(obj)
        # ★是否在权重加载栈（用层 1 同一判据；取不到则保守判 False）
        try:
            from . import weight_fastload as _wfl

            in_wload = bool(_wfl.in_weight_load_stack())
        except Exception:  # noqa: BLE001
            in_wload = False
        _LEDGER_EVENTS += 1
        rec = {"event": "big_op", "op": event, "numel": numel,
               "element_size": esize, "bytes": nbytes,
               "gib": round(nbytes / (1 << 30), 4),
               "in_wload_stack": in_wload,
               "ts": _time.time()}
        # ★诊断：前 N 次附带调用栈（定位"哪个 API 形态在物化"）
        _dn = _dump_stacks_enabled()
        if _dn and _LEDGER_EVENTS <= _dn:
            rec["stack"] = _capture_stack()
        with open(led, "a", encoding="utf-8") as f:
            f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - 记账失败不影响主流程
        pass


def _maybe_record(event: str, result: Any) -> None:
    """若结果张量的**真实分配**超阈则记账（用 `_real_nbytes`，见其 docstring）。"""
    thr = threshold_bytes()
    if thr <= 0:
        return
    nbytes = _real_nbytes(result)
    if nbytes > thr:
        _record(event, result)


def install() -> bool:
    """安装 watchdog（幂等）。阈值 <=0 时不做任何事。

    Returns:
        True 表示已安装（阈值 > 0 且首次安装）。
    """
    global _installed
    if _installed:
        return True
    if not enabled():
        return False

    import torch

    # 1) 工厂族
    for name in _FACTORY_FNS:
        orig = getattr(torch, name, None)
        if orig is None or getattr(orig, "_mock_bigop_wrapped", False):
            continue

        def _make_factory(orig_fn: Callable, fname: str) -> Callable:
            def _wrapped(*args, **kwargs):
                r = orig_fn(*args, **kwargs)
                _maybe_record(fname, r)
                return r

            _wrapped._mock_bigop_wrapped = True  # type: ignore[attr-defined]
            _wrapped._mock_bigop_orig = orig_fn  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch, name, _make_factory(orig, name))

    # 2) 张量方法（★2026-10-12 实测修正：**默认不包**）
    #
    #   `copy_`/`to`/`contiguous` 是**搬运/视图类**，返回值是**既有张量**
    #   （`copy_`→dst、`to`/`contiguous` 无拷贝时→self）⟹ 按返回值 storage 判超阈
    #   会把「dst 本身很大」误判为"新分配"（实测 44032 次假阳性，dst 达 96 GiB）。
    #   ⟹ **默认不纳入**（"新分配"语义只属工厂族）；诊断需要时可开：
    #      `MOCK_BIGOP_WATCH_METHODS=1`。
    _watch_methods = os.environ.get("MOCK_BIGOP_WATCH_METHODS") == "1"
    if _watch_methods:
        for name in _TENSOR_METHODS:
            orig = getattr(torch.Tensor, name, None)
            if orig is None or getattr(orig, "_mock_bigop_wrapped", False):
                continue

            def _make_method(orig_fn: Callable, mname: str) -> Callable:
                def _wrapped(self, *args, **kwargs):
                    r = orig_fn(self, *args, **kwargs)
                    # copy_ 返回 self；对 dst 记账（源可能更大，但 dst 是写入目标）
                    target = r if r is not None else self
                    _maybe_record(f"Tensor.{mname}", target)
                    return r

                _wrapped._mock_bigop_wrapped = True  # type: ignore[attr-defined]
                _wrapped._mock_bigop_orig = orig_fn  # type: ignore[attr-defined]
                return _wrapped

            setattr(torch.Tensor, name, _make_method(orig, name))

    _installed = True
    return True


def is_installed() -> bool:
    """是否已安装。"""
    return _installed


def stats() -> dict:
    """返回进程内记账计数（供测试观测）。"""
    return {"events": _LEDGER_EVENTS, "threshold": threshold_bytes(),
            "enabled": enabled()}
