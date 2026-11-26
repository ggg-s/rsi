"""C1：``torch.ops._C_ascend.*`` 的 Python 兜底层。

设计（doc 37 §3 C0 + doc 34 §1.4）：
- 真 ``vllm_ascend_C.so`` 在 mock 环境**不加载** → ``torch.ops._C_ascend`` 命名空间需要
  由本模块用 ``torch.library`` 注册（与 C++ 侧 ``TORCH_LIBRARY_EXPAND(_C_ascend, ops)`` 同机制）。
- **只装 C1 清单 64 项中排除 C4 host-check 21 项后的 43 项**：
  host-check op 含真实 host CPU 校验（方案 B 硬边界，禁 mock）。
- 输出**由入参派生**（不裸 MagicMock）：shape 沿第一个张量入参，dtype/device 保持一致。
  in-place 语义的 op 走 ``mutates_args`` 真写回。

注册机制：``infer_schema``（``vllm.utils.torch_utils``）从函数签名自动推导 schema，
免手写 64 条 schema 字符串。
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from ._hostcheck_ops import is_hostcheck_op
from ._symbols import C_ASCEND_OPS

_REGISTERED: dict[str, Callable] = {}
_LIB = None  # torch.library.Library 实例（lazy）
# ★F47/F52：`_host_lib_conflict()` 的判定缓存 —— `None` = 还没判过，**首次调用定死**
#   （True/False 都要缓存；理由见 `_probe_host_conflict()` 注释 ①）
_HOST_CONFLICT_CACHED: bool | None = None

# 需 in-place 真写回（第 1 入参被原地更新）的 op。
# ★名单以 C1 真清单为准（原稿的 `_npu_reshape_and_cache`/`npu_scatter_nd_update`/
#   `npu_apply_rotary_pos_emb` 三个名字**不在 C1 的 64 清单里**，是猜测名）：
#   C1 中带 in-place 语义的仅 `npu_reshape_and_cache_bnsd` / `npu_scatter_nd_update_v2`。
#   注意 `inplace_partial_rotary_mul` 虽名为 inplace，但它是 host-check op（doc34 §6.1 #14 ✅）
#   → 走真 libcust_opapi.so，**不在此处 mock**。
_INPLACE_OPS: frozenset[str] = frozenset({
    "npu_scatter_nd_update_v2",     # 索引散布更新（不写回 → 更新丢失）
    "npu_reshape_and_cache_bnsd",   # 写 KV cache（不写回 → 上层读旧值 → KV 不一致）
})

# ★C2：P4 三算子走带语义的记账包装（p4_ops），不走通用 stub。
#   原因：它们有明确的 host 侧语义（搬移方向 / block 身份 / 打印字节数），
#   阶段 5 的 CV1/CV2 校验器需要这些语义字段，而非裸 shape 派生。
#   三者 dispatch key 各异（swap_blocks=PrivateUse1 / swap_blocks_batch=CPU /
#   device_print*=CompositeExplicitAutograd，见 torch_binding.cpp:2328-2343），
#   schema 也各不相同，故此处直接给出真 schema（不靠 infer_schema 推导）。
_P4_SCHEMAS: dict[str, tuple[str, str]] = {
    # name: (schema, dispatch_key)
    "swap_blocks": ("swap_blocks(Tensor! x, Tensor! y, Tensor z) -> ()", "PrivateUse1"),
    "swap_blocks_batch": (
        "swap_blocks_batch(Tensor x, Tensor y, Tensor z, int direction) -> ()", "CPU"
    ),
    "device_print_tensor": ("device_print_tensor(Tensor tensor) -> ()", "CompositeExplicitAutograd"),
    # ★真契约（亲验 `torch_binding.cpp:2337-2339`）：`device_print` 是 **str 版**
    #   （`ops.def("device_print(str msg) -> ()")`），与 `device_print_tensor`（Tensor 版）
    #   是**两个不同 op**。真调用点 `utils.py:253` `torch.ops._C_ascend.device_print(str(value))`
    #   —— 只有 Tensor 入参时才走 `device_print_tensor`（`utils.py:251`）。
    #   ★2026-09-18 验证代理发现 + 主代理亲验复现：若不在此给真 schema，
    #   它落入 C1 通用循环被 `infer_schema` 推成 `(Tensor x) -> Tensor` →
    #   真调用 `device_print("text")` 报
    #   `RuntimeError: Expected a value of type 'Tensor' for argument 'x' but instead found type 'str'`。
    "device_print": ("device_print(str msg) -> ()", "CompositeExplicitAutograd"),
}

# ★C3 独占注册的 op：**必须**从 C1 主循环排除。
#   否则 C1 的兜底 `lib.define(f"{name}(Tensor x) -> Tensor")` 会先把它注册成
#   1 参 schema，C3 再 define 真 8 参 schema 时因"已定义"抛异常被吞 →
#   运行时报 "expected at most 1 argument(s) but received 8"（2026-09-18 实测踩坑）。
_C3_OWNED_OPS: frozenset[str] = frozenset({"transpose_kv_cache_by_block"})


def _first_tensor(args: tuple, kwargs: dict):
    """返回第一个 ``torch.Tensor`` 入参（用于派生输出）。"""
    for a in args:
        if _is_tensor(a):
            return a
    for v in kwargs.values():
        if _is_tensor(v):
            return v
    return None


def _is_tensor(x: Any) -> bool:
    import torch

    return isinstance(x, torch.Tensor)


def _make_stub(name: str) -> Callable:
    """为一个 op 造兜底实现：输出由入参派生。

    语义（doc 37 §3 C1）：
    - in-place 类：返回第一入参本身（上层按"原地已更新"读）
    - 其余：返回同 shape/dtype/device 的 zeros（数值不关心——task 3）
    """
    inplace = name in _INPLACE_OPS

    def _impl(*args, **kwargs):
        import torch

        t = _first_tensor(args, kwargs)
        if t is None:
            return torch.zeros(1)
        if inplace:
            return t  # 原地语义：t 已被"更新"（mock：内容不变，上层读同对象）
        return torch.zeros_like(t)

    _impl.__name__ = name
    _impl.__qualname__ = f"mock_ops.{name}"
    return _impl


def _make_p4_impl(name: str) -> Callable:
    """C2：P4 三算子的带语义实现（记账 + 校验钩子）。"""
    from . import p4_ops

    if name == "swap_blocks":

        def _impl(x, y, z):
            p4_ops.on_swap_blocks(x, y, _numel_bytes(z), "D2D")
            return None

    elif name == "swap_blocks_batch":

        def _impl(x, y, z, direction):
            p4_ops.on_swap_blocks_batch(x, y, z, direction)
            return None

    elif name == "device_print_tensor":

        def _impl(tensor):
            p4_ops.on_device_print_tensor(tensor)
            return None

    elif name == "device_print":

        def _impl(msg):
            # 真契约：str 版（`torch_binding.cpp:2337`）。无设备交互 → 仅记账。
            p4_ops.record({"op": "device_print", "msg_len": len(str(msg))})
            return None

    else:  # pragma: no cover - 由 _P4_SCHEMAS 限定
        raise ValueError(f"未预期的 P4 算子: {name}")

    _impl.__name__ = name
    _impl.__qualname__ = f"mock_p4_ops.{name}"
    return _impl


def _numel_bytes(t) -> int:
    """t 的字节数（失败返回 0）。"""
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _host_lib_conflict() -> bool:
    """★F45：``_C_ascend`` 命名空间是否已被 C(host) 产物占住。

    torch 规定**同一 namespace 只能有一个 `TORCH_LIBRARY`** —— C(host) 产物
    （`libvllm_ascend_C.so`，内含真源码的 `TORCH_LIBRARY(_C_ascend, ops)`，
    见 `torch_binding.cpp:2255`）一旦加载成功，本模块再建
    `torch.library.Library("_C_ascend", "DEF")` 会**直接 RuntimeError**：

        Only a single TORCH_LIBRARY can be used to register the namespace _C_ascend
          Previous registration at .../csrc/torch_binding.cpp:2255

    ★这是 `mock_bootstrap/bootstrap.py:84` 已有的裁决（「加载成功则**跳过 C1**」），
    但那条守卫只落在 **bootstrap 自己**的调用点上 —— 直接调 `install_all()` 的
    测试（`test_stage2_ops_hccl` / `test_stage3_privateuse1_backend` /
    `test_stage6_scenarios`）会**绕过它**。

    ★F45 实证的触发路径（容器内）：`test_stage3_kv_pd.py` 的
    `ascend_c_ops_bridge.install()` 把 `fake_libopapi` 目录**写进
    `os.environ["LD_LIBRARY_PATH"]`（`:118-120`，全局进程状态、不恢复）**
    ⟹ 之后 `privateuse1` 单独跑时 `.so` 加载失败（env 未设）、连跑时**加载成功**
    ⟹ 同一句 `install_all()` 在孤立跑和连跑下行为不同 ⟹ **顺序依赖崩溃**。

    ★★F47 修正（2026-09-21，本机实测）：原实现查 `is_installed()`（"**尝试过**"），
    但 `.so` 不存在时 `bridge.install()` 会**返回 False 同时把 `_installed` 置 True**
    （`ascend_c_ops_bridge.py:96-99`：`_installed = True` 在 `available()` 检查**之前**）
    ⟹ 本机（无 `.so`）一旦有任何测试碰过 `install()`，本函数就**恒返 True**
    ⟹ `install_all()` 恒返 `{}` ⟹ 所有依赖 C1 op 的测试在**连跑**时集体 ERROR
    （实测 `test_stage4_bypass.py` 的 `g2_installed` fixture 调过
    `mock_bootstrap.install()` 之后，`test_stage6_scenarios.py` 15 个用例全 ERROR）。
    正解 = 查 `is_loaded()`（"**成功**"）+ 兜底查 torch 侧 schema（防 `.so` 由
    **别的**路径 `load_library` 进来而桥未记录）。
    """
    global _HOST_CONFLICT_CACHED
    # ★★F52：判定**必须在首次调用时定死**（`None` ⟹ 还没判过）。
    if _HOST_CONFLICT_CACHED is None:
        _HOST_CONFLICT_CACHED = _probe_host_conflict()
    return _HOST_CONFLICT_CACHED


def _probe_host_conflict() -> bool:
    """首次探测 `_C_ascend` 是否被 C(host) 产物占住（**只应由 `_host_lib_conflict()` 调一次**）。

    ★为什么必须"一次定死、True/False 都缓存"（2026-09-21 本机实测，两轮都踩过）：

    **① 为什么不能"只缓存 True"**（我上一版按验证代理建议的改法，实测**仍错**）：
    兜底判据查的是 torch **全局** schema 表（`_jit_get_all_schemas()`），而
    `install_all()` **注册成功后自己**也会往该表写 `_C_ascend::*` ⟹ 第二次调
    `install_all()` 时兜底看到的是**我们自己的** schema ⟹ 误判"冲突" ⟹ 返回 `{}`。
    实测（本机，同进程）：`install_all()` → 45 项；再 `install_all()` → **0 项**。
    后果 = 同文件内**第 2 个**调 `install_all()` 的测试必挂
    （`test_stage3_privateuse1_backend.py::test_r2_all_45_ops_dispatch_and_classify_failures`
    的 `assert len(reg) == 45` 实测得 0，`207 passed + 1 failed`）。

    **② 为什么"首次判定"足够且正确**：`_C_ascend` 的 `TORCH_LIBRARY` 只能注册一次，
    "有没有被 C 产物占住"在进程生命周期内是**单调属性**——要么一开始就被
    bootstrap/桥装载好（True），要么全程由我们的 Python DEF 占住（False）。
    首次判定即终态，之后 `.so` 若**才**被 `load_library` 载入，那本身就会撞
    `TORCH_LIBRARY` 唯一性（错误在 `load_library` 侧，不该由本函数兜）。

    **③ 为什么必须查 torch schema 兜底**：`.so` 可能经**别的**路径
    （非 `ascend_c_ops_bridge`）`load_library` 进来，桥的 `is_loaded()` 记不到。
    首次判定时我们尚未 define 任何 schema ⟹ 表中出现 `_C_ascend::` 就只能是
    C 侧注册的 ⟹ 判据干净无自锁。

    ★F47 的另一半（`is_installed()` → `is_loaded()`）不变：`is_installed()` 是
    "**尝试过**"，而 `bridge.install()` 在 `.so` 不存在时也把 `_installed` 置 True
    （`ascend_c_ops_bridge.py:96-99`），会把本机（无 `.so`）误判成冲突。
    """
    try:
        from mock_torch_npu import ascend_c_ops_bridge as _cb

        if _cb.is_loaded():
            return True
    except Exception:  # noqa: BLE001 - 桥缺失 ⟹ 只能看 torch 侧
        pass
    # 兜底单一真源：`_C_ascend` 是否已在 torch 的 schema 表里（谁注册的不重要）
    try:
        import torch

        return any(
            s.name.startswith("_C_ascend::")
            for s in torch._C._jit_get_all_schemas()  # type: ignore[attr-defined]
        )
    except Exception:  # noqa: BLE001 - torch 不在场 ⟹ 无冲突
        return False


def _get_lib():
    """懒建 ``torch.library.Library("_C_ascend", "DEF")``。

    Raises:
        RuntimeError: C(host) 产物已占用 `_C_ascend` 命名空间
            （见 `_host_lib_conflict()`）—— 此时**不该**建 DEF 库。
    """
    global _LIB
    if _LIB is None:
        if _host_lib_conflict():
            raise RuntimeError(
                "C(host) 产物已注册 _C_ascend（TORCH_LIBRARY 唯一性），"
                "不能再建 Python DEF 库 —— 由 install_all() 前置跳过"
            )
        import torch

        _LIB = torch.library.Library("_C_ascend", "DEF")
    return _LIB


def install_all(*_args: Any, **_kwargs: Any) -> dict[str, Callable]:
    """注册全部非 host-check 的 ``_C_ascend`` op。

    Returns:
        ``{op_name: impl}``（仅含实际注册的 op），便于审计与自测。

    Note:
        参数仅为兼容旧调用形态（``install_all({})``），当前不使用。

    ★F45：C(host) 产物已加载时**前置跳过**（返回空 dict）—— 对齐
    `mock_bootstrap/bootstrap.py:84` 的裁决「加载成功则跳过 C1」。
    ★为什么必须在这里加（而非只靠调用方）：`install_all()` 有 4 个调用点，
    其中 3 个测试**直接调**、绕过 bootstrap 的守卫 ⟹ 守卫必须**下沉到函数自身**
    才是"单一真源"（F45 的顺序依赖崩溃正源于此）。
    """
    if _host_lib_conflict():
        return {}

    import torch
    from vllm.utils.torch_utils import infer_schema

    lib = _get_lib()
    dispatch_key = _dispatch_key()
    registered: dict[str, Callable] = {}

    for name in C_ASCEND_OPS:
        # ★C4 硬边界：host-check op 保留真 libcust_opapi.so，禁 mock
        if is_hostcheck_op(name):
            continue
        # ★C3 独占（含 Tensor[] 列表入参，infer_schema 推导不出）→ 由 c3_transpose 注册
        if name in _C3_OWNED_OPS:
            continue
        if name in _REGISTERED:
            registered[name] = _REGISTERED[name]
            continue

        # ★C2：P4 三算子用真 schema + 各自 dispatch key + 语义包装
        if name in _P4_SCHEMAS:
            schema_str, p4_key = _P4_SCHEMAS[name]
            impl = _make_p4_impl(name)
            try:
                lib.define(schema_str)
            except Exception:
                pass  # 已定义（重复 install）则忽略
            # ★阶段 3 / A2：同样双 key（如 swap_blocks 真 key=PrivateUse1，
            #   mock 内张量是 CPU → 不补 CPU 注册则真调用 NotImplementedError）。
            from . import npu_backend

            npu_backend.register_dual_key(lib, name, impl, primary_key=p4_key)
            _REGISTERED[name] = impl
            registered[name] = impl
            continue

        impl = _make_stub(name)
        mutates = ["x"] if name in _INPLACE_OPS else []
        try:
            schema = infer_schema(impl, mutates_args=mutates)
            lib.define(f"{name}{schema}")
        except Exception:
            # schema 推导失败时退回最宽松签名（任意张量入参 → 一个张量出参）
            lib.define(f"{name}(Tensor x) -> Tensor")
        # ★阶段 3 / A2：双 key 注册（PrivateUse1 贴真 + CPU 让 mock 内可调）。
        #   原实现只注册 ``dispatch_key``（= PrivateUse1）→ mock 内张量是 CPU
        #   → 真调用必 NotImplementedError（R1/R2 头号阻塞项）。详见 npu_backend 头注。
        from . import npu_backend

        npu_backend.register_dual_key(lib, name, impl, primary_key=dispatch_key)
        _REGISTERED[name] = impl
        registered[name] = impl

    # ★C3：transpose_kv_cache_by_block 走独立注册（schema 含 Tensor[] 列表入参，
    #   与 C1 的 infer_schema 路径不兼容）。mock 下该 op 因 enable_custom_op() 守卫
    #   通常不触发，但注册它是「通用逼真度」要求（增量代码去守卫时不崩）。
    try:
        from . import c3_transpose

        c3_transpose.install()
        registered["transpose_kv_cache_by_block"] = c3_transpose.transpose_kv_cache_by_block_impl
    except Exception:
        pass

    # 保证 torch.ops._C_ascend 命名空间存在（即便一个 op 都没注册成功）
    _ensure_namespace()

    # ★补 ATB 宏块 schema（GLM SFA 启动阻塞根因，2026-10-15）：C1 兜底路径下
    #   `_C_ascend` 由本函数 DEF ⟹ 此处 namespace 已存在 ⟹ 追加 ATB schema
    #   （真机因定义 `VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` 而有这些 schema）。
    #   尽力而为，失败不阻断（不改变 C1 既有 45 op 行为）。
    try:
        from . import ascend_c_atb_schemas

        ascend_c_atb_schemas.register_atb_schemas()
    except Exception:
        pass
    return registered


def _dispatch_key() -> str:
    """取当前平台 dispatch key（mock 环境取 ``PrivateUse1``/``CPU`` 兼容值）。"""
    try:
        from vllm.platforms import current_platform

        return current_platform.dispatch_key
    except Exception:
        return "PrivateUse1"


def _ensure_namespace() -> None:
    """确保 ``torch.ops._C_ascend`` 可访问（不触发真实 op 解析）。"""
    import torch

    try:
        _ = torch.ops._C_ascend  # noqa: B018
    except AttributeError:
        pass


def registered_ops() -> dict[str, Callable]:
    """返回已注册的 ``{op_name: impl}``（供自测/审计）。"""
    return dict(_REGISTERED)


def is_registered(name: str) -> bool:
    return name in _REGISTERED


def expected_install_count() -> int:
    """期望注册数 = C1 总数 − host-check 交集数。"""
    return sum(1 for n in C_ASCEND_OPS if not is_hostcheck_op(n))