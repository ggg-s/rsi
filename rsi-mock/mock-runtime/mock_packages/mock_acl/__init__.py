"""mock_acl: ``acl.rt`` stub（D1，顶层无条件注入）。

依据：``vllm_ascend/device_allocator/camem.py:27`` 唯一使用 ``from acl.rt import memcpy``；
camem 的 device_allocator 下沉 C++ 层，需 ``acl.rt`` 在 ``import camem`` 时已可解析。

★方向码真值（``acl_rt.h:134-140`` 的 ``aclrtMemcpyKind`` 枚举，**从 0 起**）：
``HOST_TO_HOST=0 / HOST_TO_DEVICE=1 / DEVICE_TO_HOST=2 / DEVICE_TO_DEVICE=3 / DEFAULT=4``。
camem.py:213 自己写 ``ACL_MEMCPY_DEVICE_TO_HOST = 2`` 印证（非文档原稿的 1）。
"""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

# 方向码真值（`acl_rt.h` 的 `aclrtMemcpyKind` 枚举，**从 0 起，共 8 值**）。
# ★亲验（两份真头文件一致、逐行核对存在）：
#   huawei_runtime_ref/torch_npu/include/third_party/acl/inc/acl/acl_rt.h:134-144
#   huawei_runtime_ref/cann_include/acl/acl_rt.h:144-154
ACL_MEMCPY_HOST_TO_HOST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEMCPY_DEVICE_TO_DEVICE = 3
ACL_MEMCPY_DEFAULT = 4
# ★对抗 B BLOCKER-1 修正：真枚举有 **8** 个值，原实现只列 5 个 ⟹ 会把合法 kind=5/6/7
#   误报"非法"（对"面向未来变体预留"的 L2 = 致命自相矛盾）。
ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE = 5
ACL_MEMCPY_INNER_DEVICE_TO_DEVICE = 6
ACL_MEMCPY_INTER_DEVICE_TO_DEVICE = 7


def _spec(name: str) -> ModuleSpec:
    return ModuleSpec(name, None)


# ---------------------------------------------------------------------------
# 层 L2「显存搬运层」越界观测（S5，`docs/50-32` §5）。
#
# 落点 = `_acl_memcpy`（唯一使用者 `camem.py:27`，`CaMemAllocator.sleep/wake_up`）。
# ★纪律（同 L1）：默认关（`MOCK_OOB_STRICT`）/ **绝不 raise**（真机 `aclrtMemcpy`
# 行为由 CANN 决定，mock 不打死进程）/ 信息不足 ⟹ 跳过 / 落盘账本 + 武装心跳。
# ★★诚实边界（SR19）：当前 DSV4 部署下 `_acl_memcpy` **永不调用**（mock 对 camem
# 相关类显式 `raise NotImplementedError`「`npu_runtime.py:549-561`」+ `enable_sleep_mode`
# 默认 False）⟹ E2E L8b 门**恒 NA**。本层为**未来模型变体（sleep-mode /
# NPUPluggableAllocator 路径）预留**，**不宣称**能抓当前越界。
#
# 判据（`1x_33` §5.1）：
#   L2A（承重·参数健全，永真可判）：kind ∈ {0..4} / count>=0 / count>0 时 dst,src 非零 / dst!=src。
#   L2B（条件启用·容量界）：仅当 `MOCK_OOB_L2_REGIONS` 提供目标区声明时判包含，否则跳过。
# ★弃用 C1「契约界」：真源码自推 `destMax = dst + 2*count`（`camem.py:214/247`）
#   ⟹ `count <= destMax-dst` 恒真（同义反复，对抗 A A-1 CONFIRMED）。
#
# 记账出口 = 独立账本 `MOCK_OOB_L2_LEDGER`（JSONL），**不用 `_violate`**（后者 raise）。
# ---------------------------------------------------------------------------

_OOB_L2_COUNT = 0
_OOB_L2_HEARTBEAT_DONE = False

# 合法 kind 全集 = 真枚举全部 8 值（对抗 B BLOCKER-1 修正：原仅 {0..4}）。
_ACL_MEMCPY_KINDS = {
    ACL_MEMCPY_HOST_TO_HOST,
    ACL_MEMCPY_HOST_TO_DEVICE,
    ACL_MEMCPY_DEVICE_TO_HOST,
    ACL_MEMCPY_DEVICE_TO_DEVICE,
    ACL_MEMCPY_DEFAULT,
    ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE,
    ACL_MEMCPY_INNER_DEVICE_TO_DEVICE,
    ACL_MEMCPY_INTER_DEVICE_TO_DEVICE,
}


def _oob_l2_truthy(v: str | None) -> bool:
    return v is not None and v.strip() not in ("", "0", "false", "False", "no")


def _oob_l2_enabled(flag_env: str) -> bool:
    """开关判定：`flag_env` 未设 ⟹ 继承父（L2A ← 主 `MOCK_OOB_STRICT`；L2B ← L2A）。"""
    import os

    main = _oob_l2_truthy(os.environ.get("MOCK_OOB_STRICT"))
    if flag_env == "MOCK_OOB_STRICT":
        return main
    l2a = os.environ.get("MOCK_OOB_STRICT_L2A")
    parent = _oob_l2_truthy(l2a) if l2a is not None else main
    v = os.environ.get(flag_env)
    return _oob_l2_truthy(v) if v is not None else parent


def _oob_l2_observe(sub: str, *, detail: str, extra: dict | None = None) -> None:
    """登记一次「疑似违规」（★不 raise）。落 `MOCK_OOB_L2_LEDGER` + dev 日志。"""
    global _OOB_L2_COUNT
    _OOB_L2_COUNT += 1
    import os

    rec = {"event": "oob_l2", "sub": sub, "detail": detail}
    if extra:
        rec.update(extra)

    if _oob_l2_enabled("MOCK_OOB_STRICT_VERBOSE"):
        import sys

        print(f"[oob_l2] {sub}: {detail}", file=sys.stderr, flush=True)

    led = os.environ.get("MOCK_OOB_L2_LEDGER")
    if led:
        try:
            import json as _json
            import time as _time

            rec["pid"] = os.getpid()
            rec["ts"] = _time.time()
            with open(led, "a", encoding="utf-8") as f:
                f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 记账失败不影响真调用
            pass


def oob_l2_count() -> int:
    """已观测疑似违规次数（观测/测试用）。"""
    return _OOB_L2_COUNT


def reset_oob_l2_count() -> None:
    """清零观测计数 + 心跳标志（测试隔离用）。"""
    global _OOB_L2_COUNT, _OOB_L2_HEARTBEAT_DONE
    _OOB_L2_COUNT = 0
    _OOB_L2_HEARTBEAT_DONE = False


def _oob_l2_heartbeat() -> None:
    """首次调用判据时写一行 `oob_l2_armed`（★证明检查真在本进程跑过）。

    同 L1 B-3：防"未武装时账本恒空 ⟹ 被误读为零违规 PASS"。
    """
    global _OOB_L2_HEARTBEAT_DONE
    if _OOB_L2_HEARTBEAT_DONE:
        return
    _OOB_L2_HEARTBEAT_DONE = True
    import os

    led = os.environ.get("MOCK_OOB_L2_LEDGER")
    if not led:
        return
    try:
        import json as _json
        import time as _time

        rec = {"event": "oob_l2_armed", "pid": os.getpid(), "ts": _time.time()}
        with open(led, "a", encoding="utf-8") as f:
            f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - 记账失败不影响真调用
        pass


def _oob_l2_parse_regions(spec: str) -> list[tuple[int, int]]:
    """解析 `MOCK_OOB_L2_REGIONS`（`"base:size,base:size"`）⟹ `[(base,size), ...]`。

    畸形条目静默跳过（信息不足 ⟹ 不猜不误报）。
    """
    out: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            b, s = item.split(":")
            base, size = int(b, 0), int(s, 0)
        except (ValueError, TypeError):
            continue
        # ★对抗 B CONFIRMED-2：负 base 视作畸声明 ⟹ 跳过（真地址不可能为负）。
        if size > 0 and base >= 0:
            out.append((base, size))
    return out


def _oob_l2_check_destmax(dst: int, dest_max_size, count: int) -> None:
    """L2A-extra：`destMax` 独立判据（对抗 B CONFIRMED-4）。

    ★为什么可用（与已弃用的 C1 不同）：C1 是"用 `destMax` 反推 `dst+2*count` 再比对"
    （自证同义反复）；本条只判**调用方自己传入的 `destMax`** 是否小于实际搬运量
    （`destMax != 0 且 destMax < dst+count` ⟹ 调用方声明容量不足）——**不依赖** `destMax`
    语义解释，是独立可判的畸形态。
    ★信息充分性闸门：`destMax` 缺/非数/为 0（未声明）⟹ 跳过。
    """
    if dest_max_size is None:
        return
    try:
        dm = int(dest_max_size)
    except (TypeError, ValueError):
        return
    if dm != 0 and count > 0 and dm < dst + count:
        _oob_l2_observe(
            "destmax",
            detail=f"destMax({dm}) < dst+count({dst + count}) ⟹ 声明容量不足",
            extra={"dest_max": dm, "dst": dst, "count": count},
        )


def _oob_l2_check_capacity(dst: int, count: int) -> None:
    """L2B：若声明了目标区 ⟹ 判 `dst..dst+count ⊆ 某区`；否则跳过。

    ★★对抗 B CONFIRMED-2：判据 = "整体落在**某一个**区内"（**不支持跨区**）。
    未来若出现"区 A 尾跨到区 B"的合法连续布局，会误报 —— **当前无此场景**，
    故如实声明不支持跨区（需跨区时另议，勿默默放宽）。
    """
    import os

    if not _oob_l2_enabled("MOCK_OOB_STRICT_L2B"):
        return
    spec = os.environ.get("MOCK_OOB_L2_REGIONS")
    if not spec:
        return  # 信息不足 ⟹ 不猜不误报
    regions = _oob_l2_parse_regions(spec)
    if not regions:
        return
    end = dst + count
    if not any(base <= dst and end <= base + size for base, size in regions):
        _oob_l2_observe(
            "capacity",
            detail=f"dst..dst+count 越出所有声明区: dst={dst} end={end}",
            extra={"dst": dst, "count": count, "end": end},
        )


def _oob_l2_check(dst, dest_max_size, src, count, kind) -> None:
    """L2 判据体：L2A 参数健全（承重）+ L2A-extra destMax + L2B 容量界（条件启用）。

    ★信息充分性闸门：入参无法转 int ⟹ 跳过（不猜不误报）。
    ★★对抗 B CONFIRMED-1 修正：门控 = **L2A 或 L2B 任一开即进入**（原只门控 L2A
    ⟹ 仅设 L2B 时判据体不可达 = "死开关"）。
    """
    import os

    if not (_oob_l2_enabled("MOCK_OOB_STRICT_L2A")
            or _oob_l2_enabled("MOCK_OOB_STRICT_L2B")):
        return
    _oob_l2_heartbeat()  # ★已武装 ⟹ 写一次心跳
    try:
        d = int(dst)
        s = int(src)
        c = int(count) if count is not None else 0
    except (TypeError, ValueError):
        return
    k = None
    if kind is not None:
        try:
            k = int(kind)
        except (TypeError, ValueError):
            k = None

    # L2A 参数健全（永真可判）
    if k is not None and k not in _ACL_MEMCPY_KINDS:
        _oob_l2_observe("param", detail=f"非法 kind={k}", extra={"kind": k})
    if c < 0:
        _oob_l2_observe("param", detail=f"负 count={c}", extra={"count": c})
    if c > 0 and (d == 0 or s == 0):
        _oob_l2_observe(
            "param",
            detail=f"count>0 但指针为空: dst={d} src={s}",
            extra={"dst": d, "src": s, "count": c},
        )
    # ★对抗 B CONFIRMED-3：`dst==src` 在 ACL 语义上**是合法自拷贝（no-op）**，
    #   当前 camem 路径不会出现（sleep/wake_up 的 dst/src 是 cpu/device 两侧不同地址）。
    #   ⟹ 不归入"非法 param"，而用独立子类 `param_suspect`（可疑，非确定违规），
    #   供下游分级（避免未来把合法自拷误判为 FAIL）。
    if c > 0 and d == s and d != 0:
        _oob_l2_observe(
            "param_suspect",
            detail=f"同址搬移 dst==src={d}（ACL 语义合法自拷，标可疑非违规）",
            extra={"dst": d, "src": s, "count": c},
        )

    # L2A-extra：destMax 独立判据（对抗 B CONFIRMED-4）
    _oob_l2_check_destmax(d, dest_max_size, c)

    # L2B 容量界（条件启用）
    if c > 0 and d != 0:
        _oob_l2_check_capacity(d, c)


def _acl_memcpy(dst, dest_max_size, src, count, kind=None) -> int:
    """``acl.rt.memcpy`` 的 mock 实现：真做同机 memcpy。

    真签名（``acl_rt.h`` 同族 ``aclrtMemcpy``）：``(void* dst, size_t destMax,
    const void* src, size_t count, aclrtMemcpyKind kind)``。
    mock 用 ctypes 直搬（指针整数入参），返回 0（ACL_SUCCESS）。

    ★层 L2：搬运前做观测（默认关、不 raise、不改返回值）。见 `_oob_l2_check`。

    ★★畸形参数**不下沉真 memmove**（跨环境实测修正，2026-10-15）：真 ACL 对越界/负
    count 是 UB，mock 用 `ctypes.memmove` 真搬会把 UB 变成**段错误**（实测：aarch64
    容器内 `count=-5` ⟹ `size_t` 巨大值 ⟹ SIGSEGV；x86 glibc 侥幸容忍 ⟹ 本机掩盖）。
    ⟹ 仅当 **count>0 且 dst/src 均非空** 才真搬（正常 camem 路径恒如此）；其余
    （负/零 count、空指针）跳过搬运、照常返回 0 —— 观测仍由 `_oob_l2_check` 负责，
    本守卫**只挡"制造 UB"**，不改任何合法搬运行为。
    """
    import ctypes

    _oob_l2_check(dst, dest_max_size, src, count, kind)
    try:
        _c = int(count)
    except (TypeError, ValueError):
        _c = 0
    if _c > 0 and dst and src:
        ctypes.memmove(int(dst), int(src), _c)
    return 0


def install() -> None:
    """顶层无条件注入 ``acl`` / ``acl.rt`` 到 ``sys.modules``。

    ★必须在 ``import camem`` 之前（bootstrap 步 2.4）。
    """
    acl_rt = ModuleType("acl.rt")
    acl_rt.__spec__ = _spec("acl.rt")
    acl_rt.memcpy = _acl_memcpy
    acl_rt.ACL_MEMCPY_HOST_TO_HOST = ACL_MEMCPY_HOST_TO_HOST
    acl_rt.ACL_MEMCPY_HOST_TO_DEVICE = ACL_MEMCPY_HOST_TO_DEVICE
    acl_rt.ACL_MEMCPY_DEVICE_TO_HOST = ACL_MEMCPY_DEVICE_TO_HOST
    acl_rt.ACL_MEMCPY_DEVICE_TO_DEVICE = ACL_MEMCPY_DEVICE_TO_DEVICE
    acl_rt.ACL_MEMCPY_DEFAULT = ACL_MEMCPY_DEFAULT
    # 短名别名
    acl_rt.HOST_TO_HOST = ACL_MEMCPY_HOST_TO_HOST
    acl_rt.HOST_TO_DEVICE = ACL_MEMCPY_HOST_TO_DEVICE
    acl_rt.DEVICE_TO_HOST = ACL_MEMCPY_DEVICE_TO_HOST
    acl_rt.DEVICE_TO_DEVICE = ACL_MEMCPY_DEVICE_TO_DEVICE

    # acl.rt 其余常用符号（camem 外可能有其他引用；给稳定 no-op）
    acl_rt.malloc = lambda size: 0
    acl_rt.free = lambda ptr: 0
    acl_rt.synchronize = lambda: 0
    acl_rt.set_device = lambda dev: 0
    acl_rt.get_device = lambda: 0

    acl_mod = ModuleType("acl")
    acl_mod.__spec__ = _spec("acl")
    acl_mod.rt = acl_rt
    acl_mod.ACL_SUCCESS = 0
    acl_mod.ACL_ERROR_NONE = 0

    sys.modules["acl"] = acl_mod
    sys.modules["acl.rt"] = acl_rt


__all__ = [
    "install",
    "ACL_MEMCPY_HOST_TO_HOST",
    "ACL_MEMCPY_HOST_TO_DEVICE",
    "ACL_MEMCPY_DEVICE_TO_HOST",
    "ACL_MEMCPY_DEVICE_TO_DEVICE",
    "ACL_MEMCPY_DEFAULT",
    # 层 L2 观测 API（S5）
    "oob_l2_count",
    "reset_oob_l2_count",
]