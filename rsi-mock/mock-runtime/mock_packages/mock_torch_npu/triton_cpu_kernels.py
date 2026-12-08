"""F41：triton kernel 的 **CPU 等价接管**（容器无 CANN 工具链时必需）。

## 现象与真根因链（容器内亲验，2026-09-21）

prefiller 启动成功、HTTP ``/health`` 200，但**首次推理**在 step 计算 slot_mapping 时崩：

    vllm_ascend/worker/block_table.py:165
      _compute_slot_mapping_kernel[(num_reqs + 1,)](...)      # 来自 vllm 上游
        → triton/runtime/jit.py:XXX  JITFunction.run(...)
          → triton/backends/ascend/driver.py:XXX  _load_mod() / 编译期
            → OSError: ASCEND_HOME_PATH is not set, source
                        <ascend-toolkit>/set_env.sh first

triton 的 ascend 后端在**编译期**要 CANN 工具链（读 ``ASCEND_HOME_PATH``
算 cache key、后调 ``bishengir-compile`` 等真实编译器）。容器按决议
**不装 CANN** ⟹ 真编译这条路**物理上不可通行**，无 env 可绕。

## 为什么"接管 kernel"不违反任何决议

★关键判据：``_compute_slot_mapping_kernel`` 是**纯索引地址推导**，与 AI 算力无关：

    slot = block_table[req][pos // block_size] * block_size + (pos % block_size)

零矩阵乘、零累加，本质等价于 host 侧的一次查表 + 算术。真机用 triton 写、
丢到 NPU 上跑**只是为了快**（吞吐），不是因为它需要硬件。
按 CLAUDE.md 的边界（「与硬件相关的落 910 AI Core/HBM ⟹ 可 mock；
纯 host 侧张量推导/索引/预处理 ⟹ 是真实业务逻辑」）—— 本 kernel
属**后者**，故 CPU 等价实现**语义完全对齐真机**，且不触碰业务逻辑。

★与 F19 的分工：F19 让**硬件接口**（``_C_ascend`` op）跑真 host 逻辑；
本模块处理的是**用 triton 写的 host 侧计算**（编译器要 CANN 才崩），
两者互补、不重叠。

## 拦截点选择

``kernel[grid](*args, **kwargs)`` → ``JITFunction.run(self, *args, grid, warmup, **kwargs)``
（容器内亲验 triton 3.2.0 的 ``__getitem__`` 就是 ``lambda *a, **k: self.run(grid=grid, warmup=False, *a, **k)``）。

⟹ 只 patch ``JITFunction.run`` 一处即可覆盖**全部** ``kernel[grid](...)`` 调用形态。
按 ``self.fn.__name__`` 查表；**未命中的 kernel 原样走真 run**
（真机/未知 kernel 零影响；本机无 triton 时整个模块静默跳过）。

## 未命中时的行为（诚实边界）

只注册了**实测触发**的 kernel。后续若又冒出新 kernel，会**继续原样报
CANN/编译错**（而不是静默返回错数据）—— 这是有意的：宁可响亮失败，
不可静默污染。见 :data:`_CPU_KERNELS` 的注释要求（每个实现必须带
「真源码 file:line + 语义推导」）。
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable

_installed = False

#: kernel 名 → CPU 实现。★每项必须注明真源码位置与语义推导。
_CPU_KERNELS: dict[str, Callable[..., Any]] = {}


# ---------------------------------------------------------------------------
# 地址 → 张量 注册表（★B19c，v0.30 适配）
#
# 背景：v0.30 把槽位映射重写成 ``_compute_slot_mapping_fused_groups[_adaptive]_kernel``
# （``vllm_ascend/ops/triton/compute_slot_mapping.py``），与 v0.23 的
# ``_compute_slot_mapping_kernel`` **最大差别** = 不再直接收张量对象，而是收
# **uint64 地址数组**（``block_table_addrs_ptr`` / ``slot_mapping_addrs_ptr``），
# kernel 内 ``tl.cast(addr, pointer_type(int32))`` 解引用。
# 这些地址来自 ``worker/block_table.py`` 的
# ``torch.tensor([bt.block_table.gpu.data_ptr() for bt in ...], dtype=torch.uint64)``。
#
# 在 mock（真 CPU 张量）环境下，``data_ptr()`` 返回真 CPU 地址 ⟹ 我们 hook
# ``torch.Tensor.data_ptr`` 把每次取址的 (addr → 张量) 登记下来，CPU 实现即可
# 反查回真张量。**只登记、不改行为**，对真实数值零影响。
# 用 ``weakref`` 存张量，避免阻止 GC（防内存泄漏）。
# ---------------------------------------------------------------------------
_TENSOR_BY_ADDR: "weakref.WeakValueDictionary[int, Any]" = None  # type: ignore[assignment]
_ADDR_REGISTRY_INSTALLED = False


def _install_addr_registry() -> None:
    """hook ``torch.Tensor.data_ptr`` 建 addr→tensor 注册表（幂等）。"""
    global _TENSOR_BY_ADDR, _ADDR_REGISTRY_INSTALLED
    if _ADDR_REGISTRY_INSTALLED:
        return
    try:
        import torch
        import weakref
    except Exception:  # noqa: BLE001
        return
    if _TENSOR_BY_ADDR is None:
        _TENSOR_BY_ADDR = weakref.WeakValueDictionary()
    if getattr(torch.Tensor.data_ptr, "_mock_b19c_wrapped", False):
        _ADDR_REGISTRY_INSTALLED = True
        return

    _orig_dp = torch.Tensor.data_ptr

    def _dp(self, *a, **k):
        p = _orig_dp(self, *a, **k)
        if hasattr(torch, "compiler") and torch.compiler.is_compiling():
            return p
        try:
            _TENSOR_BY_ADDR[int(p)] = self
        except Exception:  # noqa: BLE001
            pass
        return p

    _dp._mock_b19c_wrapped = True  # type: ignore[attr-defined]
    _dp._orig = _orig_dp  # type: ignore[attr-defined]
    torch.Tensor.data_ptr = _dp  # type: ignore[assignment]
    _ADDR_REGISTRY_INSTALLED = True


def _resolve_addr(addr: int):
    """把地址解回真张量；查不到返回 None。"""
    if _TENSOR_BY_ADDR is None:
        return None
    try:
        return _TENSOR_BY_ADDR.get(int(addr))
    except Exception:  # noqa: BLE001
        return None


#: L3 元素级取址 hook 的**独立**幂等标志（★1x_36 A-6：不并入 `_ADDR_REGISTRY_INSTALLED`，
#: 否则"只装 data_ptr"后标志置位 ⟹ 后续无法只补装 `__getitem__` 会误判"已装"）。
_GETITEM_HOOK_INSTALLED = False

# ★2026-10-30（#561）：L3 OOB getitem 钩子"默认关"判定开关的**安装期缓存**。
# 旧实现每次 getitem 都查 2 次 env（≈35µs/op，全局每个 torch 张量索引都烧），
# 见 `_install_getitem_hook` 内注释。可变 list 便于测试 reload 后重装刷新。
_OOB_GETITEM_ENABLED: list[bool] = [False]


def _install_getitem_hook() -> None:
    """hook `torch.Tensor.__getitem__` 做**异常观测**（L3/S6，幂等）。

    ★形态 = **异常观测器**（1x_36 §5.1 定稿，据对抗 A A-1 重构）：
    `try: ret = _orig(self, k) except IndexError: 记观测; raise`
    —— 捕获后记一次账，**再 re-raise**（不改真 torch 行为）。
    ★★**不做"边界观测"**：真 torch 在 `__getitem__` 内部**先抛 `IndexError`** ⟹
    "先调原 `__getitem__` 再判边界"结构性不可达（1x_36 A-1 亲验）。
    ★开关**首行早退**：默认关时**零写入**（不写账本/心跳）；**2026-10-30 修复 =
    "零开销"**——开关从每次 getitem 读 env 改为**安装期缓存一次**（`_OOB_GETITEM_ENABLED`），
    默认关热路径 = 单次 bool 读取（#561 attn trace 实测旧版每步烧数十 ms）。
    """
    global _GETITEM_HOOK_INSTALLED
    if _GETITEM_HOOK_INSTALLED:
        return
    try:
        import torch
    except Exception:  # noqa: BLE001 - 本机无 torch ⟹ 正常跳过
        return
    if getattr(torch.Tensor.__getitem__, "_mock_l3_wrapped", False):
        _GETITEM_HOOK_INSTALLED = True
        return

    _orig_gi = torch.Tensor.__getitem__

    _OOB_GETITEM_ENABLED[0] = _oob_l3_truthy(
        os.environ.get("MOCK_OOB_STRICT")
    ) or _oob_l3_truthy(os.environ.get("MOCK_OOB_STRICT_L3"))

    def _gi(self, k, *a, **kw):
        # ★首行早退：默认关 ⟹ 直接转发，零额外逻辑（不写账本、不心跳、不查 env）
        if not _OOB_GETITEM_ENABLED[0]:
            return _orig_gi(self, k, *a, **kw)
        try:
            ret = _orig_gi(self, k, *a, **kw)
        except IndexError:
            # ★已武装 ⟹ 写一次心跳（证明检查真在本进程跑过）
            _oob_l3_heartbeat()
            # ★只观测**整数单索引**（1x_36 A-4）：slice/高级索引不主张边界语义。
            # ★1x_36 对抗 B B-5：用 `operator.index` 试探（覆盖 `numpy.int64` /
            #   0-dim `torch.Tensor` 等"可用作索引的整数"——`isinstance(k,int)`
            #   对它们为 False ⟹ 真源码 `tensor[idx_from_tensor]` 会漏记）。
            try:
                import operator as _op
                _k_int = _op.index(k)  # 非整数索引（slice/list/bool）⟹ TypeError
            except TypeError:
                _k_int = None
            if _k_int is not None:
                # ★B-7：0-dim 张量（`torch.tensor(5)[9]`）`dim()==0`，真 torch 抛
                #   "too many indices"；此处 shape0 取 -1 **显式标注"形状不可用"**，
                #   避免与"shape[0]==0"混淆。
                try:
                    shape0 = int(self.shape[0]) if self.dim() > 0 else -1
                except Exception:  # noqa: BLE001
                    shape0 = -1
                _oob_l3_observe(
                    f"元素级取址越界 k={_k_int}（真 torch 抛 IndexError）",
                    extra={"k": int(_k_int), "shape0": shape0},
                )
            # ★#428 只读诊断（`MOCK_OOB_L3_FRAME=1`，默认关 ⟹ 零行为变化）：
            # 崩溃帧（llm_base_proposer.py `_run_merged_draft`）关键形状取证。
            # 判据：`last_hidden_states` 行数 vs `token_indices_to_sample` 索引范围。
            try:
                if _oob_l3_truthy(os.environ.get("MOCK_OOB_L3_FRAME")):
                    _tb = sys.exc_info()[2]
                    _oob_l3_observe(
                        "oob_l3_frame_diag",
                        extra=_oob_l3_frame_diag(self, k, _tb),
                    )
            except Exception:  # noqa: BLE001 - 取证失败不影响主流程
                pass
            raise
        return ret

    _gi._mock_l3_wrapped = True  # type: ignore[attr-defined]
    _gi._orig = _orig_gi  # type: ignore[attr-defined]
    torch.Tensor.__getitem__ = _gi  # type: ignore[assignment]
    _GETITEM_HOOK_INSTALLED = True
    # ★1x_36 对抗 B B-4：**武装时立即写一次心跳**，否则正常负载（零越界）永无心跳
    # ⟹ E2E 无法区分"已武装"与"未武装"，违背"防假 PASS"设计意图。
    # ★★B-4 修正（1x_44 对抗判决，2026-10-15）：本心跳**只证明"hook 装上"**
    # （`_OOB_L3_HEARTBEAT_DONE` 一次性幂等），**并非**"对齐 L1 每次判据写心跳"——
    # L1 的 `_oob_l1_check` 每跑一次就写（证明"判据真跑过"），L3 因落点不可达
    # （DSV4 无 D 源类实例）做不到 ⟹ **不得据此声称"本负载零越界"**（无证据）。
    try:
        import os as _os
        if _oob_l3_truthy(_os.environ.get("MOCK_OOB_STRICT")) or \
                _oob_l3_truthy(_os.environ.get("MOCK_OOB_STRICT_L3")):
            _oob_l3_heartbeat()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# L1：地址取址层「越界显式化」（S4/S1-lite/S2-结构，默认关）
#
# 背景（docs/50-32 §3.7 + 1x_31 对抗）：mock 的 CPU-等价 slot-mapping kernel
# 里 `blk = bt[row_off + blk_idx]` 越界**只在"跨整表"时才抛**，**列越界静默**
# （实测 reqs=8/stride=2 时 7/8 静默读邻请求块）。真机 v0.30 kernel 更甚——
# 按 `block_table_stride` mask、越界**返 0**、**不 raise**：判据源 =
# `vllm_ascend/ops/triton/compute_slot_mapping.py:216-219`
# （`_compute_slot_mapping_fused_groups_kernel`。
# ★该文件是 **v0.30 新增**，本仓基线当前为 **v0.23**（`vllm_ascend_src/` 无此文件）
# ⟹ 行号引自 v0.30 快照；真部署 DSV4 走此 kernel 已核（`model_runner_v1.py:1621`
# 调单数 `compute_slot_mapping` → `MultiGroupBlockTable`；`worker/v2` 是
# `VLLM_USE_V2_MODEL_RUNNER` 门控的死路径，默认关）。
#
# 本层把"依赖几何的隐式行为"改成"显式判**列边界**（blk_idx < stride）"，
# 使之**与几何无关**（正解 = `1x_31` §四 亲验纠正的 v1 BLOCKER）。
#
# ★三条纪律（对齐 CLAUDE.md 硬约束 #6 + SR19 + 1x_31 定稿）：
#   1. **默认关**（`MOCK_OOB_STRICT` 未设 ⟹ 零行为变化）；
#   2. **绝不 raise**（真机越界静默/返 0 ⟹ mock 只把"静默"变"可观测"，
#      在 kernel 里 raise 会打死引擎；lift 由上层判据做）；
#   3. **信息不足 ⟹ 跳过**（拿不到 stride ⟹ 不猜不误报，同 cv4_addressing）。
#
# ★开关收敛（B-7，对抗复核纠正）：**实际承重判据只有一条**=列边界
# `0 <= blk_idx < stride`，由 `MOCK_OOB_STRICT_L1A` 控制（未设继承
# `MOCK_OOB_STRICT`）。S1-lite（块号上界 `num_blocks`）/ S2（结构语义）**需要
# 池容量/声明通道**——**不在本层完成**（S1 全量、S2 语义移交独立层）。
# ⟹ 原设想的 L1B/L1C 开关**当前无独立判据体**（留作后续 S1/S2 接线位，未设时
# **跟随 L1A**，不改变行为）。**不宣称**三段均已实装（诚实边界，SR19）。
#
# 记账出口 = 独立账本 `MOCK_OOB_L1_LEDGER`（JSONL），**不用 `_violate`**
# （后者 raise）。自带轻量落盘（不依赖 mock_validate 可用，避免 import 环）。
# ---------------------------------------------------------------------------

_OOB_L1_COUNT = 0  # 已观测疑似越界次数（观测用）


def _oob_l1_enabled(flag_env: str) -> bool:
    """三段开关判定：`flag_env` 未设 ⟹ 继承父（L1A ← 主；L1B/L1C ← L1A）。"""
    import os

    def _truthy(v: str | None) -> bool:
        return v is not None and v.strip() not in ("", "0", "false", "False", "no")

    main = _truthy(os.environ.get("MOCK_OOB_STRICT"))
    if flag_env == "MOCK_OOB_STRICT":
        return main
    l1a = os.environ.get("MOCK_OOB_STRICT_L1A")
    parent = _truthy(l1a) if l1a is not None else main  # L1B/L1C 跟随 L1A
    v = os.environ.get(flag_env)
    return _truthy(v) if v is not None else parent


def _oob_l1_observe(ver: str, *, req: int, pos: int, blk_idx: int, stride: int,
                    extra: dict | None = None) -> None:
    """登记一次「疑似越界」（★不 raise）。落 `MOCK_OOB_L1_LEDGER` + dev 日志。"""
    global _OOB_L1_COUNT
    _OOB_L1_COUNT += 1
    import os

    rec = {"event": "oob_l1", "ver": ver, "req": int(req), "pos": int(pos),
           "blk_idx": int(blk_idx), "stride": int(stride)}
    if extra:
        rec.update(extra)

    if _oob_l1_enabled("MOCK_OOB_STRICT_VERBOSE"):
        import sys
        print(f"[oob_l1] OOB {ver} req={req} pos={pos} blk_idx={blk_idx} "
              f"stride={stride}", file=sys.stderr, flush=True)

    led = os.environ.get("MOCK_OOB_L1_LEDGER")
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


def oob_l1_count() -> int:
    """已观测疑似越界次数（观测/测试用）。"""
    return _OOB_L1_COUNT


def reset_oob_l1_count() -> None:
    """清零观测计数 + 心跳标志（测试隔离用）。"""
    global _OOB_L1_COUNT, _OOB_L1_HEARTBEAT_DONE
    _OOB_L1_COUNT = 0
    _OOB_L1_HEARTBEAT_DONE = False


_OOB_L1_HEARTBEAT_DONE = False  # 本进程是否已写过一次「已武装」心跳


def _oob_l1_heartbeat() -> None:
    """首次调用判据时写一行 `oob_l1_armed`（★证明检查**真在本进程跑过**）。

    ★为什么（防假 PASS）：E2E 若只判"账本非空 ⟹ 有越界"，则**未武装**（env 没
    生效）时账本恒空 ⟹ 会被误读成"零越界 PASS"。故写一行心跳，使 E2E 能区分
    「**已武装且零越界**」（心跳有、oob_l1 无 ⟹ PASS）与「**未武装**」（无心跳 ⟹ NA）。
    """
    global _OOB_L1_HEARTBEAT_DONE
    if _OOB_L1_HEARTBEAT_DONE:
        return
    _OOB_L1_HEARTBEAT_DONE = True
    import os

    led = os.environ.get("MOCK_OOB_L1_LEDGER")
    if not led:
        return
    try:
        import json as _json
        import time as _time

        rec = {"event": "oob_l1_armed", "pid": os.getpid(), "ts": _time.time()}
        with open(led, "a", encoding="utf-8") as f:
            f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - 记账失败不影响真调用
        pass


def _oob_l1_check(ver: str, *, stride: Any, req: int, pos: int, blk_idx: int,
                  extra: dict | None = None) -> None:
    """两版**共用**的列边界判据体（`stride` 取值来源各版自备）。

    ★列边界 = `0 <= blk_idx < stride`（**不含** `row_off` 的摊平长度——
    那正是 1x_31 拦下的 BLOCKER：摊平判据只在"跨整表"时报，列越界静默）。
    ★信息充分性闸门：`stride` 缺/非正 ⟹ 跳过（记一次 skip，不误报）。
    """
    if not _oob_l1_enabled("MOCK_OOB_STRICT_L1A"):
        return
    _oob_l1_heartbeat()  # ★已武装 ⟹ 写一次心跳（证明检查真在本进程跑过）
    try:
        st = int(stride)
    except (TypeError, ValueError):
        return
    if st <= 0:
        return  # 信息不足 ⟹ 不猜不误报
    if blk_idx < 0 or blk_idx >= st:
        _oob_l1_observe(ver, req=req, pos=pos, blk_idx=blk_idx, stride=st,
                        extra=extra)


# ---------------------------------------------------------------------------
# L3：元素级取址层「异常可见性」（S6，默认关）
#
# 背景（docs/50-32 §3.3 关键发现 2 + 1x_34/1x_36）：mock 在 `torch.Tensor.data_ptr`
# 上装了 hook 建 `_TENSOR_BY_ADDR` 注册表，但 **`tensor[k]` 元素级取址不经过
# `data_ptr`** ⟹ 若某处用 `tensor[k]` 取出的标量当**地址/块索引用**（间接寻址），
# 越界与否**注册表看不到**。这就是 **S6（D 源类）**。
#
# ★★诚实边界（SR19，1x_36 A-1 决定性亲验）：**真 torch 在 `__getitem__` 内部
# 先做边界检查并抛 `IndexError`**（实测 `torch.arange(5)[9]` → `IndexError`）⟹
# 任何"先调原 `__getitem__` 再判边界"的**边界观测器结构性不可达**（越界时永远
# 走不到观测代码）⟹ **本层不做边界观测**。
#
# 本层做的是**异常观测器**（1x_36 §5.1 定稿）：包装内 `try: ... except IndexError:
# 记观测; raise` —— 捕获后**记一次账**再 **re-raise**（保持真 torch 行为不变）。
# ★**它不新增检测能力**（真 torch 已在报错）：价值 = **"把已有异常落盘"**，供
# E2E/账本聚合（与 L1/L2 的"排障可见性"同族）。**弱于 L1、弱于 L2**。
#
# ★★落点可达性（诚实边界）：DSV4 默认路径上 D 源类**无实例**（真漏点全在
# SFA `sfa_kv_offload.py` / linear-attn，**均非 DSV4**，需先启用未部署模型）
# ⟹ **无已知可触发路径**（比 L2 更弱）。本层为**未来模型变体预留**
# （主人 2026-10-14 裁定 id:dd07y5）。
# ★★**E2E 形态（2026-10-15 真跑修正）**：**L8c 实测 PASS（非 NA！）** —— 因
# `_install_getitem_hook` 有"安装即心跳"点（hook 装上即写 `oob_l3_armed`）⟹
# E2E 判 PASS。★**PASS 仅证"hook 装上"，不证"覆盖 DSV4 越界"**（旧写"恒 NA"已作废）。
#
# ★覆盖面边界（1x_36 A-3/A-4）：只覆盖 **Python 层显式 `tensor[k]` 索引**；
# torch C 层内部索引不走 Python `__getitem__`（实测 `torch.stack` 不命中包装）⟹
# **不覆盖** C 层内部索引；**只覆盖 int 单索引**，slice/高级索引按声明处理。
# ---------------------------------------------------------------------------

_OOB_L3_COUNT = 0  # 已观测元素级取址异常次数（观测用）
_OOB_L3_HEARTBEAT_DONE = False  # 本进程是否已写过一次「已武装」心跳


def _oob_l3_truthy(v: str | None) -> bool:
    return v is not None and v.strip() not in ("", "0", "false", "False", "no")


def _oob_l3_enabled(flag_env: str) -> bool:
    """开关判定：`flag_env` 未设 ⟹ 继承主 `MOCK_OOB_STRICT`。

    （★L3 只有一键，无 L3A/L3B 子键——见 1x_36 §5：判据体唯一。）
    """
    import os

    main = _oob_l3_truthy(os.environ.get("MOCK_OOB_STRICT"))
    if flag_env == "MOCK_OOB_STRICT":
        return main
    v = os.environ.get(flag_env)
    return _oob_l3_truthy(v) if v is not None else main


def _oob_l3_observe(detail: str, *, extra: dict | None = None) -> None:
    """登记一次「元素级取址异常」（★不吞异常：调用方 re-raise）。落盘 + dev 日志。"""
    global _OOB_L3_COUNT
    _OOB_L3_COUNT += 1
    import os

    rec = {"event": "oob_l3", "detail": detail}
    if extra:
        rec.update(extra)

    if _oob_l3_enabled("MOCK_OOB_STRICT_VERBOSE"):
        import sys

        print(f"[oob_l3] {detail}", file=sys.stderr, flush=True)

    led = os.environ.get("MOCK_OOB_L3_LEDGER")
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


def oob_l3_count() -> int:
    """已观测元素级取址异常次数（观测/测试用）。"""
    return _OOB_L3_COUNT


def _oob_l3_frame_diag(idxed_tensor: Any, k: Any, tb: Any) -> dict:
    """#428 只读诊断：dump 被索引张量 + 索引形态 + 崩溃帧局部变量。

    仅当 `MOCK_OOB_L3_FRAME=1` 时由 ``_gi`` 调用；任何失败均静默。
    ``tb`` 为调用方捕获的 ``sys.exc_info()[2]``（避免在帮助函数内取 exc_info
    被自身 try/except 清空）。
    """
    xl: dict = {}
    try:
        xl["k_type"] = type(k).__name__
        if hasattr(k, "shape"):
            xl["k_shape"] = str(tuple(k.shape))
            try:
                if k.numel() <= 8:
                    xl["k_vals"] = k.flatten().tolist()
            except Exception:  # noqa: BLE001
                pass
        else:
            xl["k_repr"] = str(k)[:80]
    except Exception:  # noqa: BLE001
        pass
    try:
        xl["tensor_shape"] = str(tuple(idxed_tensor.shape))
        xl["tensor_dtype"] = str(idxed_tensor.dtype)
    except Exception:  # noqa: BLE001
        pass
    try:
        _deep = tb
        while _deep is not None and _deep.tb_next is not None:
            _deep = _deep.tb_next
        _fr = _deep.tb_frame if _deep is not None else None
        while _fr is not None:
            _code = _fr.f_code
            _loc = _fr.f_locals
            # 命中 llm_base_proposer.py 内持有 `last_hidden_states` 的帧即崩溃帧
            if (getattr(_code, "co_filename", "").endswith("llm_base_proposer.py")
                    and _loc.get("last_hidden_states") is not None):
                xl["frame"] = f"{_code.co_filename.split('/')[-1]}:{_fr.f_lineno}"
                for _n in ("num_input_tokens", "batch_size", "is_prefill",
                           "token_indices_to_sample", "last_hidden_states",
                           "num_tokens", "num_indices"):
                    _v = _loc.get(_n)
                    if _v is None:
                        continue
                    if hasattr(_v, "shape"):
                        xl[f"loc_{_n}"] = f"shape={tuple(_v.shape)}"
                    else:
                        xl[f"loc_{_n}"] = str(_v)
                # model_kwargs：hidden_states 形状 = 喂给 draft model 的 reduce 输出
                _mk = _loc.get("model_kwargs")
                if isinstance(_mk, dict):
                    _hs = _mk.get("hidden_states")
                    if _hs is not None:
                        if hasattr(_hs, "shape"):
                            xl["mk_hidden_states"] = f"shape={tuple(_hs.shape)}"
                        else:
                            xl["mk_hidden_states"] = str(type(_hs).__name__)
                    xl["mk_num_input_tokens"] = str(_mk.get("num_input_tokens"))
                    xl["mk_num_indices"] = str(_mk.get("num_indices"))
                    xl["mk_len_indices"] = str(_mk.get("len_indices"))
                # proposer 状态属性（判断 reduce / all-gather 是否该走）
                _self = _loc.get("self")
                if _self is not None:
                    for _an in ("method", "pass_hidden_states_to_model", "enable_shared_expert_dp",
                                "is_multimodal_model", "_share_mtp_indices"):
                        try:
                            xl[f"self_{_an}"] = str(getattr(_self, _an, "<NA>"))
                        except Exception:  # noqa: BLE001
                            xl[f"self_{_an}"] = "<err>"
                # 模块级 SP 上下文状态
                try:
                    import vllm_ascend.ascend_forward_context as _afc
                    xl["extra_flash_comm_v1"] = str(getattr(_afc._EXTRA_CTX, "flash_comm_v1_enabled", "<NA>"))
                    xl["extra_pad_size"] = str(getattr(_afc._EXTRA_CTX, "pad_size", "<NA>"))
                except Exception:  # noqa: BLE001
                    pass
                break
            _fr = _fr.f_back
    except Exception:  # noqa: BLE001
        pass
    return xl


def reset_oob_l3_count() -> None:
    """清零观测计数 + 心跳标志（测试隔离用）。"""
    global _OOB_L3_COUNT, _OOB_L3_HEARTBEAT_DONE
    _OOB_L3_COUNT = 0
    _OOB_L3_HEARTBEAT_DONE = False


def _oob_l3_heartbeat() -> None:
    """首次调用判据时写一行 `oob_l3_armed`（★证明检查真在本进程跑过）。

    同 L1/L2：防"未武装时账本恒空 ⟹ 被误读为零异常 PASS"。
    """
    global _OOB_L3_HEARTBEAT_DONE
    if _OOB_L3_HEARTBEAT_DONE:
        return
    _OOB_L3_HEARTBEAT_DONE = True
    import os

    led = os.environ.get("MOCK_OOB_L3_LEDGER")
    if not led:
        return
    try:
        import json as _json
        import time as _time

        rec = {"event": "oob_l3_armed", "pid": os.getpid(), "ts": _time.time()}
        with open(led, "a", encoding="utf-8") as f:
            f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - 记账失败不影响真调用
        pass



def install() -> None:
    """patch ``triton.runtime.jit.JITFunction.run``（幂等）。

    triton 不在场（本机无 triton）时静默跳过。
    """
    global _installed

    # ★L3（S6）：元素级取址 hook **只依赖 torch、不依赖 triton** ⟹ 必须在
    # **任何早退之前**安装（★1x_36 对抗 B B-1：原放在 `if _installed: return`
    # **之后**会自相矛盾——若 `_installed` 已 True（triton 曾装）而 L3 未装，
    # `install()` 直接 return ⟹ L3 **永不补装**）。幂等靠独立标志
    # `_GETITEM_HOOK_INSTALLED`（A-6）。
    _install_getitem_hook()

    if _installed:
        return

    try:
        from triton.runtime.jit import JITFunction
    except Exception:  # noqa: BLE001 - 本机无 triton ⟹ 正常
        return

    if getattr(JITFunction.run, "_mock_f41_wrapped", False):
        _installed = True
        return

    _orig_run = JITFunction.run

    def _patched_run(self, *args, grid=None, warmup: bool = False, **kwargs):
        """先做 Triton 启动签名与契约校验，再查 CPU 接管表；命中则执行等价实现，否则走真 run。"""
        fn = getattr(self, "fn", None)
        name = getattr(fn, "__name__", None)
        if fn is not None:
            from mock_torch_npu.triton_contract_guard import (
                is_guard_enabled,
                is_interpret_fallback_enabled,
                validate_triton_launch,
            )
            if is_guard_enabled():
                validate_triton_launch(fn, args, kwargs, grid=grid, jit_obj=self, kernel_name=name)
        else:
            is_interpret_fallback_enabled = lambda: False  # noqa: E731
        impl = _CPU_KERNELS.get(name) if name else None
        if impl is not None and not warmup:
            return impl(grid=grid, *args, **kwargs)
        if impl is None and is_interpret_fallback_enabled():
            os.environ.setdefault("TRITON_INTERPRET", "1")
        return _orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)

    _patched_run._mock_f41_wrapped = True  # type: ignore[attr-defined]
    JITFunction.run = _patched_run  # type: ignore[assignment]
    _installed = True
    # ★B19c：同时装上地址注册表（fused-groups kernel 需要把 uint64 地址解回张量）
    _install_addr_registry()


def register(name: str, impl: Callable[..., Any]) -> None:
    """注册某 kernel 的 CPU 等价实现（供测试与显式扩展用）。"""
    _CPU_KERNELS[name] = impl


def registered() -> list[str]:
    """已接管的 kernel 名列表（观测用）。"""
    return sorted(_CPU_KERNELS)


def is_installed() -> bool:
    """是否已 patch 生效（观测用）。"""
    return _installed


# --------------------------------------------------------------------------
# CPU 等价实现
# --------------------------------------------------------------------------


def _compute_slot_mapping_cpu(
    num_tokens: int,
    max_num_tokens: int,
    query_start_loc_ptr,
    positions_ptr,
    block_table_ptr,
    block_table_stride: int,
    block_size: int,
    slot_mapping_ptr,
    *,
    grid=None,
    TOTAL_CP_WORLD_SIZE: int = 1,
    TOTAL_CP_RANK: int = 0,
    CP_KV_CACHE_INTERLEAVE_SIZE: int = 1,
    PAD_ID: int = -1,
    BLOCK_SIZE: int = 1024,
    COMPRESS_RATIO: int = 1,
    **_: Any,
) -> None:
    """``_compute_slot_mapping_kernel`` 的 CPU 等价实现（★F41）。

    **真源码**：``vllm/v1/worker/block_table.py:325-382``（上游 vllm）。
    **调用现场**：``vllm_ascend/worker/block_table.py:165-179``
    （grid = ``(num_reqs + 1,)``；最后一格 program 专用于 pad）。

    ## 语义（逐行对齐真 kernel，无任何省略）

    对 ``req_idx`` in ``[0, num_reqs)``（grid 最后一格跳过）：

    1. ``start = query_start_loc[req_idx]``，``end = query_start_loc[req_idx+1]``
       （该请求的 token 区间，int64）
    2. ``virtual_block_size = block_size * TOTAL_CP_WORLD_SIZE``
    3. ``row_offset = req_idx * block_table_stride``
    4. 对区间内每个 token 位置 ``pos = positions[i]``：
       - ``block_indices = pos // virtual_block_size``
       - ``block_numbers = block_table[row_offset + block_indices]``（int64）
       - ``virtual_block_offsets = pos - block_indices * virtual_block_size``
       - ``is_local = (virtual_block_offsets // CP_KV_CACHE_INTERLEAVE_SIZE)
         % TOTAL_CP_WORLD_SIZE == TOTAL_CP_RANK``
       - ``local_block_offsets =
            (virtual_block_offsets // (TOTAL_CP_WORLD_SIZE * CP_KV_CACHE_INTERLEAVE_SIZE))
              * CP_KV_CACHE_INTERLEAVE_SIZE
            + (virtual_block_offsets % CP_KV_CACHE_INTERLEAVE_SIZE)``
       - ``slot = block_numbers * block_size + local_block_offsets``
       - ``slot = slot if is_local else PAD_ID``
    5. grid 最后一格：把 ``[num_tokens, max_num_tokens)`` 全部写 ``PAD_ID``
       （CUDA graph 兼容 padding）

    ★**无 CP 时**（本场景 ``TOTAL_CP_WORLD_SIZE == 1``，parse 简化）::

        virtual_block_size  == block_size
        is_local            == True（0 % 1 == 0）
        local_block_offsets == pos % block_size
        slot                == block_table[pos // block_size] * block_size + pos % block_size

    实现仍**按通式写**（不特判 CP=1），以保证与真 kernel 在任意 CP 配置下等价。

    ★**shape/dtype 契约**：``slot_mapping_ptr`` 是 int64、长度 ``max_num_tokens``；
    真 kernel 只写 ``[0, max_num_tokens)``（未被 mask 的部分保持原值），
    本实现同样**只写有意义的那些位置**，padding 段才写 ``PAD_ID``。
    """
    import numpy as np
    import torch

    def _as_np(t):
        """取 numpy 视图（在 CPU mock 环境下张量恒在 host）。"""
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    qsl = _as_np(query_start_loc_ptr)
    pos_arr = _as_np(positions_ptr)
    # ★真 kernel 收的是 **flat 指针 + stride**（`block_table_ptr` +
    #   `block_table_stride`），按 `row*stride + col` 线性寻址。故此处
    #   **必须摊平**再索引：`block_table.gpu` 是 2 维张量（`[max_num_reqs,
    #   max_num_blocks_per_req]`），直接 `bt[row_off + blk_idx]` 会取到"行"
    #   而非标量（本机实测 TypeError: only 0-dimensional arrays...）。
    bt = _as_np(block_table_ptr).reshape(-1)

    sm = slot_mapping_ptr
    if not isinstance(sm, torch.Tensor):
        sm = torch.from_numpy(np.asarray(sm))

    n_prog = (grid[0] if isinstance(grid, (tuple, list)) else grid) or 1
    num_reqs = int(n_prog) - 1  # grid 最后一格是 pad program

    cr = int(COMPRESS_RATIO) or 1
    virtual_block_size = int(block_size) * int(TOTAL_CP_WORLD_SIZE) * cr
    slot_block_size = int(block_size) * int(TOTAL_CP_WORLD_SIZE)
    interleave = int(CP_KV_CACHE_INTERLEAVE_SIZE)
    cp_world = int(TOTAL_CP_WORLD_SIZE)
    cp_rank = int(TOTAL_CP_RANK)

    for req in range(max(0, num_reqs)):
        start = int(qsl[req])
        end = int(qsl[req + 1])
        row_off = req * int(block_table_stride)
        for i in range(start, end):
            p = int(pos_arr[i])
            blk_idx = p // virtual_block_size
            # ★L1：列边界显式判（S4/S1-lite）。★必须在取址**前**判——否则
            #   numpy 列越界会静默读邻请求块（1x_31 §四 亲验的 BLOCKER）。
            _oob_l1_check("v023", stride=block_table_stride, req=req, pos=p,
                          blk_idx=blk_idx,
                          extra={"vbs": virtual_block_size, "cr": cr})
            blk_num = int(bt[row_off + blk_idx])
            vbo = p - blk_idx * virtual_block_size
            if interleave > 0 and cp_world > 0:
                is_local = (vbo // interleave) % cp_world == cp_rank
                local_off = (vbo // (cp_world * interleave)) * interleave + (vbo % interleave)
            else:  # 退化保护（真 kernel 除零会崩；此处不该发生）
                is_local = True
                local_off = vbo
            # 压缩组：把压缩后的偏移收回到物理页内的槽位
            local_off = local_off // cr
            slot = blk_num * slot_block_size + local_off
            sm[i] = slot if is_local else int(PAD_ID)

    # grid 最后一格：pad 到 max_num_tokens（CUDA graph 兼容）
    # ★2026-10-30（#558）：原实现逐元素 `for i in range(pad_from, max_num_tokens):
    #   sm[i] = PAD_ID` —— max_num_tokens=max_num_batched_tokens=4096 而真实 token
    #   仅 ~40，每步每 KV group 纯 Python 写 4056 个 pad 槽 ≈ 每次调用 ~28ms（E2E
    #   实测）：真 kernel 是**一次并行提交**瞬间填满，Python 逐元素退化成串行标量
    #   赋值 = 「CPU vs 真机」最大差异点。改用 torch slice 批量赋值（一条 C 操作），
    #   语义逐位等价（同为 `[pad_from, max_num_tokens) 全部 = PAD_ID`），性能对齐
    #   真 kernel 的批量填充。
    pad_from = int(num_tokens)
    if pad_from < int(max_num_tokens) and hasattr(sm, "__setitem__"):
        sm[pad_from : int(max_num_tokens)] = int(PAD_ID)


def _triton_rms_cpu(
    hidden_state_ptr,
    hidden_state_stride_bs: int,
    norm_output_ptr,
    variance_epsilon: float,
    total_batch: int,
    DIM: int = 0,
    BLOCK_M: int = 16,
    *,
    grid=None,
    **_: Any,
) -> None:
    """``triton_rms_kernel`` 的 CPU 等价实现（★F42）。

    **真源码**：``vllm_ascend/ops/triton/rms_norm.py:6-31``。
    **调用现场**：同文件 ``:57`` ``triton_rms_kernel[grid](q, q.stride(0),
    norm_output, variance_epsilon, total_batch, dim, BLOCK_M)``；
    上游触发点 ``attention/context_parallel/dsa_cp.py:1368``
    ``apply_dsa_q_rms`` → ``ops/dsa.py:199``（DSA 注意力的 q RMS 归一化）。

    ## 语义（逐行对齐真 kernel）

    对每一行 ``i`` in ``[0, total_batch)``::

        x        = hidden_state[i, :DIM]                    # 该行的 hidden 向量
        variance = sum(x * x) / DIM
        out      = x * rsqrt(variance + variance_epsilon)
        norm_output[i, :DIM] = out

    ★真 kernel 把 ``total_batch`` 行按 ``core_num`` 切分给各 program，
    但**数学上等价于对全部行做同样的逐行归一化**（切分只影响并行度，
    不影响结果）⟹ CPU 实现**直接遍历全部行**，与真 kernel 逐位等价。

    ★**必须在原地写 ``norm_output_ptr``**（不能只返回）：调用方
    ``triton_q_rms``（``:50``）自己 ``torch.empty_like(q)`` 出 ``norm_output``
    再传入，**返回值被丢弃**，靠的就是原地写；返回新张量会让调用方拿到
    **未初始化的空数据**（静默错值）。
    """
    import torch

    x = hidden_state_ptr
    out = norm_output_ptr
    if not isinstance(x, torch.Tensor) or not isinstance(out, torch.Tensor):
        return

    dim = int(DIM) or int(x.shape[-1])
    # ★真 kernel 按 `hidden_state_stride_bs` 定位行首（row-major，stride 可能
    #   大于 DIM，如 q 的 (bs, head, dim) 视图展平成 (bs*head, dim) 前）。
    #   在 mock 环境下 x 已是 `view(total_batch, dim)` 的**连续**张量
    #   （`triton_q_rms:50` 的 `q.view(...)`）⟹ 末维即 DIM、行 stride 即 dim。
    xf = x.reshape(-1, dim).float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + float(variance_epsilon))
    out.view(-1, dim).copy_(y.to(out.dtype))


def _rejection_greedy_sample_cpu(
    output_token_ids_ptr,
    cu_num_draft_tokens_ptr,
    draft_token_ids_ptr,
    target_argmax_ptr,
    bonus_token_ids_ptr,
    is_greedy_ptr,
    vec_len,
    max_spec_len,
    *,
    grid=None,
    BLOCK_SIZE: int = 1024,
    **_: Any,
) -> None:
    """``rejection_greedy_sample_triton`` 的 CPU 等价实现（★F41，任务 #194）。

    **真源码**：``vllm_ascend/ops/triton/reject_sample.py:70-117``。
    **调用现场**：``vllm_ascend/ops/triton/reject_sample.py:467``
    （由 ``:443 rejection_greedy_sample_with_triton`` 在 ``else`` 分支发起；
    grid = ``cal_grid_and_block_size(batch_size)`` 的首元 ⟹ ``(grid,)``）。

    ## 语义（逐行对齐真 kernel，无任何省略）

    真 kernel 是**投机解码的「拒绝采样」核心**（草稿 token 与目标 argmax 逐位比对）——
    ★**纯索引/比较/写入，零矩阵乘、零归约** ⟹ 按 F41 判据（「与 AI 算力无关的
    纯索引」）可 CPU 等价接管。

    对 ``block_idx = program_id(0)``、``offset = block_idx*BLOCK_SIZE + arange(BLOCK_SIZE)``、
    ``mask = offset < vec_len``：

    1. ``is_greedy_mask``：``is_greedy_ptr is None`` 时 == ``mask``；否则
       ``mask & (is_greedy[offset] != 0)``
    2. 对每个可见 ``position``（``0 <= position < vec_len``）：
       - ``start_idx = 0 if position == 0 else cu_num_draft_tokens[position-1]``
       - ``end_idx = cu_num_draft_tokens[position]``（以 ``is_greedy_mask`` 为 load mask）
       - ``num_tokens = end_idx - start_idx``
       - 逐 ``i in range(num_tokens)``：**未 rejected 时**
         ``output[position*(max_spec_len+1)+i] = target_argmax[start_idx+i]``；
         若 ``draft_token_ids[start_idx+i] != target_argmax[start_idx+i]`` ⟹ ``rejected = True``
         （★一旦拒绝，本 position 后续不再写）
       - 若**整段未被拒绝**且 ``is_greedy_mask[position]``：
         ``output[position*(max_spec_len+1)+num_tokens] = bonus_token_ids[position]``
         （``bonus_renew``，真源码 ``:58-66``）

    ★**未覆盖位置保持原值**（真 kernel 只写 mask 内位置）—— 本实现同样**只写**
    ``position < vec_len`` 的那些行，不触碰其余。
    """
    import numpy as np
    import torch

    def _as_np(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    out = output_token_ids_ptr
    if not isinstance(out, torch.Tensor):
        out = torch.from_numpy(np.asarray(out))
    out_np = _as_np(out).reshape(-1)

    cu = _as_np(cu_num_draft_tokens_ptr).reshape(-1)
    draft = _as_np(draft_token_ids_ptr).reshape(-1)
    tgt = _as_np(target_argmax_ptr).reshape(-1)
    bonus = _as_np(bonus_token_ids_ptr).reshape(-1)
    is_greedy = None if is_greedy_ptr is None else _as_np(is_greedy_ptr).reshape(-1)

    n_prog = grid[0] if isinstance(grid, (tuple, list)) else (grid or 1)
    bs = int(BLOCK_SIZE)
    vlen = int(vec_len)
    msl = int(max_spec_len)
    row_stride = msl + 1

    for block_idx in range(int(n_prog)):
        for pos in range(bs):
            position = block_idx * bs + pos
            if position >= vlen:
                continue
            if is_greedy is None:
                is_greedy_pos = True
            else:
                is_greedy_pos = bool(is_greedy[position] != 0)
            # 真 kernel：非 greedy 位置 cu/draft 以 mask 读（读到 0/未定义）⟹ 等效跳过
            if not is_greedy_pos:
                continue
            start_idx = 0 if position == 0 else int(cu[position - 1])
            end_idx = int(cu[position])
            num_tokens = end_idx - start_idx
            rejected = False
            for i in range(max(0, num_tokens)):
                if rejected:
                    break
                out_np[position * row_stride + i] = tgt[start_idx + i]
                if draft[start_idx + i] != tgt[start_idx + i]:
                    rejected = True
            if not rejected:
                out_np[position * row_stride + num_tokens] = bonus[position]


_CPU_KERNELS["_compute_slot_mapping_kernel"] = _compute_slot_mapping_cpu
_CPU_KERNELS["triton_rms_kernel"] = _triton_rms_cpu


def _rejection_greedy_sample_spec_len_1_cpu(
    output_token_ids_ptr,
    draft_token_ids_ptr,
    target_argmax_ptr,
    bonus_token_ids_ptr,
    vec_len,
    *,
    grid=None,
    BLOCK_SIZE: int = 1024,
    **_: Any,
) -> None:
    """``rejection_greedy_sample_spec_len_1_triton`` 的 CPU 等价实现（★F41）。

    **真源码**：``vllm_ascend/ops/triton/reject_sample.py:35-54``。
    **调用现场**：``:458``（``num_draft_tokens`` 全 == 1 且 ``is_greedy is None`` 的特化分支）。

    ## 语义（``num_draft_tokens==1`` 特化版，逐行对齐真 kernel）

    ``offset = block_idx*BLOCK_SIZE + arange(BLOCK_SIZE)``，``mask = offset < vec_len``：

    - ``output[offset*2]     = target_argmax[offset]``      （恒写，mask 内）
    - ``accept = (draft[offset] == target_argmax[offset]) & mask``
    - ``output[offset*2 + 1] = bonus[offset]``（**仅 accept 时写**）

    ★输出布局是 ``[batch_size, 2]``（每行 argmax + 条件 bonus），与非特化版
    ``[batch_size, max_spec_len+1]`` **不同**。
    """
    import numpy as np
    import torch

    def _as_np(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    out = output_token_ids_ptr
    if not isinstance(out, torch.Tensor):
        out = torch.from_numpy(np.asarray(out))
    out_np = _as_np(out).reshape(-1)

    draft = _as_np(draft_token_ids_ptr).reshape(-1)
    tgt = _as_np(target_argmax_ptr).reshape(-1)
    bonus = _as_np(bonus_token_ids_ptr).reshape(-1)

    n_prog = grid[0] if isinstance(grid, (tuple, list)) else (grid or 1)
    bs = int(BLOCK_SIZE)
    vlen = int(vec_len)

    for block_idx in range(int(n_prog)):
        for pos in range(bs):
            off = block_idx * bs + pos
            if off >= vlen:
                continue
            out_np[off * 2] = tgt[off]
            if draft[off] == tgt[off]:
                out_np[off * 2 + 1] = bonus[off]


_CPU_KERNELS["rejection_greedy_sample_triton"] = _rejection_greedy_sample_cpu
_CPU_KERNELS["rejection_greedy_sample_spec_len_1_triton"] = _rejection_greedy_sample_spec_len_1_cpu


def _prepare_inputs_padded_cpu(
    cu_num_draft_tokens_ptr,
    valid_sampled_tokens_count_ptr,
    query_start_loc_gpu_ptr,
    token_indices_to_sample_ptr,
    num_rejected_tokens_gpu_ptr,
    num_reqs,
    *,
    grid=None,
    BLOCK_SIZE: int = 1024,
    **_: Any,
) -> None:
    """``prepare_inputs_padded_kernel`` 的 CPU 等价实现（★F41，任务 #194）。

    **真源码**：``vllm_ascend/ops/triton/spec_decode/utils.py:22-65``。
    **调用现场**：``vllm_ascend/spec_decode/llm_base_proposer.py:1918``
    （在 ``propose_draft_token_ids`` 内 ⟹ **投机 draft token 生成专属路径**）。

    ## 语义（逐行对齐真 kernel，含 grid-stride loop）

    真 kernel 是**纯索引/算术**（累加差分 + 位置计算，零矩阵乘/归约）⟹
    按 F41 判据可 CPU 等价接管。

    ``pid = program_id(0)``、``num_programs = num_programs(0)``、
    ``step = num_programs * BLOCK_SIZE``；对
    ``block_start in range(pid*BLOCK_SIZE, num_reqs, step)``：

    1. ``offsets = block_start + arange(BLOCK_SIZE)``，``mask = offsets < num_reqs``
    2. ``cu_curr = cu_num_draft_tokens[offsets]``（**含首项**的累积和，非前缀零）
    3. ``cu_prev = cu_num_draft_tokens[offsets-1]``（``offsets==0`` 处取 0）
    4. ``num_draft = where(offsets>0, cu_curr-cu_prev, cu_curr)``
    5. ``valid = valid_sampled_tokens_count[offsets]``
       ⟹ ``num_rejected = num_draft + 1 - valid``（``num_draft>0`` 时；否则 0）
    6. ``q_last = query_start_loc[offsets+1] - 1``
    7. ``index_to_sample = q_last - num_rejected`` ⟹ 写 ``token_indices_to_sample[offsets]``
    8. 写 ``num_rejected_tokens_gpu[offsets] = num_rejected``
    """
    import numpy as np
    import torch

    def _as_np(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def _out(t):
        if isinstance(t, torch.Tensor):
            return _as_np(t).reshape(-1)
        return np.asarray(t).reshape(-1)

    cu = _as_np(cu_num_draft_tokens_ptr).reshape(-1)
    valid = _as_np(valid_sampled_tokens_count_ptr).reshape(-1)
    qsl = _as_np(query_start_loc_gpu_ptr).reshape(-1)
    idx_out = _out(token_indices_to_sample_ptr)
    rej_out = _out(num_rejected_tokens_gpu_ptr)

    # num_programs：grid 首元（与 cal_grid_and_block_size 一致）
    n_prog = grid[0] if isinstance(grid, (tuple, list)) else (grid or 1)
    n_req = int(num_reqs)
    bs = int(BLOCK_SIZE)
    step = int(n_prog) * bs

    for pid in range(int(n_prog)):
        block_start = pid * bs
        while block_start < n_req:
            for pos in range(bs):
                off = block_start + pos
                if off >= n_req:
                    continue
                cu_curr = int(cu[off])
                if off > 0:
                    num_draft = cu_curr - int(cu[off - 1])
                else:
                    num_draft = cu_curr
                v = int(valid[off])
                if num_draft > 0:
                    num_rejected = num_draft + 1 - v
                else:
                    num_rejected = 0
                q_last = int(qsl[off + 1]) - 1
                idx_out[off] = q_last - num_rejected
                rej_out[off] = num_rejected
            block_start += step


_CPU_KERNELS["prepare_inputs_padded_kernel"] = _prepare_inputs_padded_cpu


def _token_bin_counts_and_mask_cpu(
    tokens_ptr,
    tokens_batch_stride,
    tokens_seq_stride,
    batch_size,
    seq_len,
    vocab_size,
    bin_counts_ptr,
    counts_batch_stride,
    counts_vocab_stride,
    total_blocks,
    *,
    grid=None,
    SEQ_BLOCK: int = 256,
    **_: Any,
) -> None:
    """``token_bin_counts_and_mask_kernel`` 的 CPU 等价实现（★F41，B19 v0.30 适配）。

    **真源码**：``vllm_ascend/ops/triton/bincount.py:31-78``（v0.30 新增）。
    **调用现场**：``bincount.py:124``（``get_token_bin_counts_and_mask_triton``，
    由 warm-up ``model_executor/warmup/penalties_triton_warmup.py:71`` →
    ``ops/triton/penalty.py:112`` ``apply_penalties_triton`` 触发 ⟹
    **DSV4 主线 warm-up 必经**）。

    ★签名口径 = **容器内真源码**（10 个位置参数，**无 `tp_rank`**）：
    ``tokens_ptr, tokens_batch_stride, tokens_seq_stride, batch_size, seq_len,
    vocab_size, bin_counts_ptr, counts_batch_stride, counts_vocab_stride,
    total_blocks``（``do_not_specialize`` = stride/batch_size/seq_len/total_blocks）。

    ## 语义（逐行对齐真 kernel，含 grid-stride loop）

    真 kernel 是**纯计数/索引**（把每个 token id 的出现次数累加进 bin_counts，
    零矩阵乘/归约）⟹ 按 F41 判据（与 AI 算力无关的 host 侧推导）可 CPU 等价接管；
    等价于 vllm 上游 host 版 ``get_token_bin_counts_and_mask`` 的
    ``scatter_add_``（``vllm/model_executor/layers/utils.py:34``）。

    ``n_seq_blocks = cdiv(seq_len, SEQ_BLOCK)``；
    对 ``linear_block in range(total_blocks)``（真 kernel 是 grid-stride，CPU 版
    顺序遍历等价）：

    1. ``batch_idx = linear_block // n_seq_blocks``
       ``seq_block_id = linear_block - batch_idx * n_seq_blocks``
       ``seq_start = seq_block_id * SEQ_BLOCK``
    2. ``pos_offsets = seq_start + arange(SEQ_BLOCK)``，``pos_mask = pos_offsets < seq_len``
       ``token = tokens[batch_idx, pos_offsets]``（越 mask 取 ``vocab_size``）
    3. ``token_in_range = pos_mask & (token < vocab_size)``
    4. ``bin_counts[batch_idx, token] += 1``（**仅 token_in_range**，原地累加）

    ★注意：与 host 版（``bin_counts`` 宽 ``vocab_size+1`` 再截断）不同，本 kernel
    的 ``bin_counts`` **恰为 ``[n_rows, vocab_size]``**（wrapper 已 ``zeros``）；padding
    值 ``vocab_size`` 不满足 ``token < vocab_size`` 被排除。
    """
    import numpy as np
    import torch

    def _as_np(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    tok = _as_np(tokens_ptr).reshape(-1)
    bc = bin_counts_ptr
    if isinstance(bc, torch.Tensor):
        bc_np = bc.detach().cpu().numpy().reshape(-1)
    else:
        bc_np = np.asarray(bc).reshape(-1)

    n_rows = int(batch_size)
    n_cols = int(seq_len)
    vocab = int(vocab_size)
    seq_block = int(SEQ_BLOCK)
    n_seq_blocks = (n_cols + seq_block - 1) // seq_block
    tb = int(total_blocks)

    tb_stride = int(tokens_batch_stride)
    ts_stride = int(tokens_seq_stride)
    cb_stride = int(counts_batch_stride)
    cv_stride = int(counts_vocab_stride)

    for linear_block in range(tb):
        batch_idx = linear_block // n_seq_blocks
        if batch_idx >= n_rows:
            continue
        seq_block_id = linear_block - batch_idx * n_seq_blocks
        seq_start = seq_block_id * seq_block
        for k in range(seq_block):
            pos = seq_start + k
            if pos >= n_cols:
                continue
            token = int(tok[batch_idx * tb_stride + pos * ts_stride])
            if 0 <= token < vocab:
                bc_np[batch_idx * cb_stride + token * cv_stride] += 1


_CPU_KERNELS["token_bin_counts_and_mask_kernel"] = _token_bin_counts_and_mask_cpu


def _apply_all_penalties_cpu(
    logits_ptr,
    prompt_mask_ptr,
    output_mask_ptr,
    output_bin_counts_ptr,
    repetition_penalties_ptr,
    frequency_penalties_ptr,
    presence_penalties_ptr,
    *,
    grid=None,
    num_seqs: int = 0,
    vocab_size: int = 0,
    stride_logits_seq: int = 0,
    stride_logits_vocab: int = 1,
    stride_prompt_mask_seq: int = 0,
    stride_prompt_mask_vocab: int = 1,
    stride_output_mask_seq: int = 0,
    stride_output_mask_vocab: int = 1,
    stride_bin_counts_seq: int = 0,
    stride_bin_counts_vocab: int = 1,
    BLOCK_SIZE: int = 2048,
    **_: Any,
) -> None:
    """``apply_all_penalties_kernel`` 的 CPU 等价实现（★F41，B19 v0.30 适配）。

    **真源码**：``vllm_ascend/ops/triton/penalty.py:31-99``（v0.30 新增）。
    **调用现场**：``penalty.py:143`` ``apply_all_penalties_kernel[grid](...)``
    （由 ``apply_penalties_triton:118`` 调 ``_apply_all_penalties_triton``）⟹
    同一 ``penalties`` warm-up 路径，紧接 bincount 之后 ⟹ **DSV4 主线必经**。

    ★签名口径 = **容器内真源码**：7 个张量位置参数（logits / prompt_mask /
    output_mask / output_bin_counts / repetition / frequency / presence），
    其余 ``num_seqs/vocab_size/stride_*/BLOCK_SIZE`` 全为**关键字**。

    ## 语义（逐行对齐真 kernel）

    真 kernel 是**逐元素受罚变换**（乘法 + 减法的组合，零矩阵乘/归约）⟹
    按 F41 判据可 CPU 等价接管；等价于 vllm 上游 host 版 ``apply_penalties``
    （``vllm/model_executor/layers/utils.py``）。

    对每一行 ``seq`` in ``[0, num_seqs)``，对每个 vocab 位置 ``v`` in ``[0, vocab_size)``::

        logits_v    = logits[seq, v]
        p_mask      = prompt_mask[seq, v]          # bool
        o_mask      = output_mask[seq, v]          # bool
        o_counts    = output_bin_counts[seq, v]    # int → float
        rp = repetition_penalties[seq]
        fp = frequency_penalties[seq]
        pp = presence_penalties[seq]

        need  = (p_mask or o_mask)
        factor= rp if need else 1.0
        scale = (1.0/factor) if logits_v > 0 else factor
        upd   = logits_v * scale
        upd  -= fp * o_counts
        upd  -= pp * o_mask
        logits[seq, v] = upd                        # **原地写**

    ★真 kernel 按 ``grid`` 把 seq 切分给各 program、按 ``BLOCK_SIZE`` 切 vocab，
    均为并行度切分 ⟹ **数学上等价于全量顺序遍历**，CPU 版直接遍历全部 (seq,v)。
    ★**必须原地写 ``logits_ptr``**（调用方拿返回值即同一张量、靠原地生效）。
    """
    import numpy as np
    import torch

    def _np(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    logits = _np(logits_ptr)
    p_mask = _np(prompt_mask_ptr)
    o_mask = _np(output_mask_ptr)
    o_counts = _np(output_bin_counts_ptr)
    rp = _np(repetition_penalties_ptr).reshape(-1)
    fp = _np(frequency_penalties_ptr).reshape(-1)
    pp = _np(presence_penalties_ptr).reshape(-1)

    n_seq = int(num_seqs)
    vocab = int(vocab_size)
    # 用 stride 线性寻址（真 kernel 收的是 flat 指针 + stride）
    for s in range(n_seq):
        rps = float(rp[s])
        fps = float(fp[s])
        pps = float(pp[s])
        for v in range(vocab):
            li = s * int(stride_logits_seq) + v * int(stride_logits_vocab)
            lv = float(logits.reshape(-1)[li])
            pm = bool(p_mask.reshape(-1)[s * int(stride_prompt_mask_seq)
                                         + v * int(stride_prompt_mask_vocab)])
            om = bool(o_mask.reshape(-1)[s * int(stride_output_mask_seq)
                                        + v * int(stride_output_mask_vocab)])
            oc = float(o_counts.reshape(-1)[s * int(stride_bin_counts_seq)
                                            + v * int(stride_bin_counts_vocab)])
            factor = rps if (pm or om) else 1.0
            scale = (1.0 / factor) if lv > 0.0 else factor
            upd = lv * scale
            upd -= fps * oc
            upd -= pps * (1.0 if om else 0.0)
            logits.reshape(-1)[li] = upd


_CPU_KERNELS["apply_all_penalties_kernel"] = _apply_all_penalties_cpu

def _fused_groups_cpu_impl(
    num_tokens,
    max_num_tokens,
    query_start_loc_ptr,
    positions_ptr,
    block_table_addrs_ptr,
    slot_mapping_addrs_ptr,
    block_table_strides_ptr,
    block_sizes_ptr,
    is_circular_ptr,
    *,
    grid=None,
    HAS_CIRCULAR: bool = False,
    PAD_ID: int = -1,
    **_: Any,
) -> None:
    """``_compute_slot_mapping_fused_groups[_adaptive]_kernel`` 的 CPU 等价实现
    （★F41，B19c v0.30 适配）。

    **真源码**：``vllm_ascend/ops/triton/compute_slot_mapping.py:156-223``
    （non-adaptive，真体）与 ``:227-306``（adaptive，内部转调
    ``_compute_slot_mapping_request`` ``:94-152``）。
    **调用现场**：``compute_slot_mapping_fused_groups``（``:333-385``）→
    ``vllm_ascend/worker/block_table.py:compute_slot_mapping``（``:479``）。两个
    kernel 语义**同构**（adaptive 只是按 request 长度选 tile 大小，且**硬编码
    ``TOTAL_CP_WORLD_SIZE=1``** 转调，``:278``）⟹ 用**同一份**
    CPU 实现覆盖两者（网格参数 TILE/PARALLEL/WINDOW 只影响并行度、不影响结果）。

    ## ★L1 判据等价性（★2026-10-15 亲验，见 ``1x_39``/``1x_40``）

    真 kernel 对块表用**窗口访问** ``[base, base+W)``（``base =
    tl.min(valid_block_indices)``、``gather(window, block_indices-base)``，
    ``:211-220``）。本 mock 用**单元素** ``bt[req*stride + b_idx]``。

    ★★**措辞限定（对抗 B / A5）**：二者是「**在"该 token 自身取到的块号 +
    越界与否"这一层结果等价**」（*result-equivalent for the per-token block
    number*），**不是**「窗口行为逐条相同」——mock **无窗口**，故不宣称"窗口
    与单元素逐操作等价"。等价性成立的理由是**逐行推导**：``gather`` 的
    ``relative = b_idx-base`` 把窗口项**精确映回该 token 自身的块号 ``b_idx``**
    ⟹ ``b_idx >= stride`` 的 token 在真 kernel 里被 ``mask = window_offsets <
    stride`` 掩成 0、与 mock 判据同界 ⟹ **无假阳性**。

    ★**测试覆盖形态（对抗 B / A2）**：因 mock 无窗口，单测**不直接复刻窗口**，
    而是以**结构性同构几何**验证该推导（`test_oob_strict_l1.py` 的
    `test_l1_v030_multiblock_tile_{no_false_positive,overflow_still_observed}`
    ——"多块 tile"单请求多 token 的合法/越界两态）⟹ 单测是等价性**结论**的下游
    门，**推导本身**由 `1x_39` §3.3 的逐行论证承担（两者互补，非单测自证）。

    结论**限定作用域**：``TOTAL_CP_WORLD_SIZE==1`` ∧ positions 连续 ∧
    ``bs >= min_block_size``；out-of-scope 时真 kernel 自身落 ``tl.gather``
    UB，属真源码鲁棒性议题、**非** mock 判据缺陷。

    ## 与 v0.23 ``_compute_slot_mapping_kernel`` 的本质差别（★UP-001 关键）

    v0.30 用 **per-group 的 ``block_size``**（从 ``block_sizes_ptr[g]`` 读，等于
    该组 ``BlockTable.block_size``，即 **kernel_block_size**）算
    ``block_indices = pos // block_size``；列宽 ``stride`` 在
    ``vllm_ascend/worker/block_table.py:91`` 由 ``max_num_blocks_per_req``
    **乘** ``blocks_per_phys_block`` 得到（hybrid 时放大）⟹ 两者口径**一致**
    ⟹ **结构性不越界**（与 v0.23 除数/被除数错配相反）。

    ## 语义（逐行对齐真 kernel；``TOTAL_CP_WORLD_SIZE==1``，无 circular）

    ``grid = (group_count, programs_axis1)``；对每组 ``g``：
    解地址得 ``bt = block_table[g]``（int32，``[max_num_reqs, stride]``）、
    ``sm = slot_mapping[g]``（int32，``[max_num_tokens]``）、
    ``stride = block_table_strides[g]``、``bs = block_sizes[g]``、
    ``circ = is_circular[g]``；对每个请求 ``req``（``query_start_loc`` 定区间）：

        b_idx = 0 if circ else pos // bs
        s_off = pos % bs
        blk   = bt[row=req, col=b_idx]        # 行偏移 = req*stride
        sm[i] = blk * bs + s_off

    ★**pad program**（每组各自的 ``programs_axis1-1`` 号 program）：把该组
    ``sm[num_tokens : max_num_tokens]`` 全部写 ``PAD_ID``（CUDA graph 兼容 padding）。

    ★**寻址**：``bt`` 收到的是 **flat 地址**，按 ``row*stride + col`` 线性寻址
    ⟹ 必须 ``reshape(-1)`` 后索引（同 ``_compute_slot_mapping_cpu`` 的教训）。
    """
    import numpy as np
    import torch

    def _as_np(t):
        if isinstance(t, torch.Tensor):
            return t.detach().cpu().numpy()
        return np.asarray(t)

    def _resolve(addr):
        """地址 → 张量（经注册表）；已是张量则原样返回。"""
        if isinstance(addr, torch.Tensor) and addr.dtype in (
            torch.uint64, torch.int64, torch.int32
        ) and addr.numel() == 1:
            return _resolve(int(addr.item()))
        if not isinstance(addr, torch.Tensor):
            t = _resolve_addr(int(addr))
            if t is None:
                raise RuntimeError(
                    f"B19c: 地址 0x{int(addr):x} 未在注册表中（data_ptr 未被登记）"
                )
            return t
        return addr

    qsl = _as_np(query_start_loc_ptr).reshape(-1)
    pos_arr = _as_np(positions_ptr).reshape(-1)
    int32_addr = _as_np(block_table_addrs_ptr).reshape(-1)
    sm_addr = _as_np(slot_mapping_addrs_ptr).reshape(-1)
    strides = _as_np(block_table_strides_ptr).reshape(-1)
    b_sizes = _as_np(block_sizes_ptr).reshape(-1)
    circs = _as_np(is_circular_ptr).reshape(-1) if (HAS_CIRCULAR and is_circular_ptr is not None) else None

    group_count = int(int32_addr.shape[0])
    n_tok = int(num_tokens)
    max_tok = int(max_num_tokens)

    # programs_axis1：(num_reqs*parallel_tiles + 1) 或 (num_reqs+1)，末位恒为 pad program
    if grid is not None:
        grid_axis1 = grid[1] if isinstance(grid, (tuple, list)) and len(grid) > 1 else None
    else:
        grid_axis1 = None
    # 由 query_start_loc 推断 num_reqs（grid_axis1-1 或 adaptive 的 num_reqs+1）
    # 真 kernel 用 tl.num_programs(1)；CPU 版直接按 num_reqs 遍历即可。
    # num_reqs = len(qsl) - 1（query_start_loc 含 start/end 共 num_reqs+1 项）
    num_reqs = int(qsl.shape[0]) - 1

    for g in range(group_count):
        bt_t = _resolve(int(int32_addr[g]))
        sm_t = _resolve(int(sm_addr[g]))
        bt = _as_np(bt_t).reshape(-1)
        if isinstance(sm_t, torch.Tensor):
            sm_np = sm_t.detach().cpu().numpy().reshape(-1)
        else:
            sm_np = np.asarray(sm_t).reshape(-1)
        stride = int(strides[g])
        bs = int(b_sizes[g])
        circ = bool(circs[g]) if circs is not None else False

        for req in range(num_reqs):
            start = int(qsl[req])
            end = int(qsl[req + 1])
            row_off = req * stride
            for i in range(start, end):
                if i >= max_tok:
                    break
                pos = int(pos_arr[i])
                if circ:
                    b_idx = 0
                else:
                    b_idx = pos // bs
                s_off = pos % bs
                if circ and pos < 0:
                    sm_np[i] = PAD_ID
                    continue
                # ★L1（v0.30，faithful 对齐真 kernel）：真 v0.30 kernel 用
                #   `mask = block_table_window_offsets < block_table_stride, other=0`
                #   （`compute_slot_mapping.py:216-219`，v0.30 快照；见文件头注）
                #   ⟹ 界是 **stride（列）**、越界**返 0**（非 raise）。故此处：
                #   ① 界改 `b_idx < stride`（原用 `bt.shape[0]` 摊平长度 ⟹ 非真契约）；
                #   ② 越界仍返 0（保持"结构性吸收"语义）；③ L1 **只观测记账、绝不改计算值**；
                #   ④ **负 `b_idx`**（非 circ 的负 pos）：真 kernel 落 `tl.gather` = UB，
                #      mock 显式返 0（比旧 `bt[row_off+b_idx]` 的 numpy 负索引"从后数"
                #      更贴近 UB 语义，且不伪装成合法读取）。
                #   ★★**无条件调用**（E2E 实测修正，2026-10-15）：原把
                #   `_oob_l1_check` 包在 `if b_idx<0 or b_idx>=stride` 内 ⟹ 心跳
                #   （写在 `_oob_l1_check` 内、`enabled` 判断之后）**只在越界时才写**
                #   ⟹ **合法几何零越界 ⟹ 心跳永不写 ⟹ E2E L8 门误判 NA**（实为
                #   "已武装且零越界"，应为 PASS）。★对照 v0.23 侧（`:661`）本就是
                #   **无条件**调用 ⟹ 两版不对称。现对齐 v0.23：无条件调，界判断
                #   由 `_oob_l1_check` 内部承担（它已有 `blk_idx<0 or >=st`）。
                _oob_l1_check("v030", stride=stride, req=req, pos=pos,
                              blk_idx=b_idx, extra={"bs": bs, "circ": circ})
                blk = int(bt[row_off + b_idx]) if 0 <= b_idx < stride else 0
                sm_np[i] = blk * bs + s_off

        # pad program：该组 sm[num_tokens:max_num_tokens] = PAD_ID
        if max_tok > n_tok:
            sm_np[n_tok:max_tok] = PAD_ID


_CPU_KERNELS["_compute_slot_mapping_fused_groups_kernel"] = _fused_groups_cpu_impl
_CPU_KERNELS["_compute_slot_mapping_fused_groups_adaptive_kernel"] = _fused_groups_cpu_impl
