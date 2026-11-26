"""★补 `_C_ascend` 的 ATB 宏块 schema（GLM SFA 启动阻塞根因，2026-10-15）。

## 为什么需要

真源码 `csrc/torch_binding.cpp:2283-2330` 有一块被
`#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` 包裹的 8 个 op 注册
（`get_masked_input_and_mask` / `bgmv_*` / `sgmv_*` / `mla_preprocess` /
`batch_matmul_transpose` / `swap_blocks`）。真 910B 构建（非 ascend310p/950）
**会**定义该宏（真 `CMakeLists.txt:159-161`）⟹ 真 `.so` 里这些 op 的
**schema 存在**（一手证据：真 `.so` 含
`get_masked_input_and_mask(Tensor input, ...) -> (Tensor masked_input, Tensor mask)`
的完整 schema 串；`*_impl` 符号是 `U` 表示 impl 体来自 ATB 运行时库，**非**
"未注册"）。

真源码 `vllm_ascend/meta_registration.py:92` 在模块导入时无条件执行
`register_meta_if_necessary("_C_ascend", "get_masked_input_and_mask", ...)`
（仅 `if not is_310p():` 守卫），其 `:54 lib.impl(op_name, fn, "Meta")` 要求
**schema 已存在**，否则抛 `RuntimeError: operator ... does not exist`
（**非** `ImportError`，故 `utils.py:442 enable_custom_op` 的
`except ImportError` 兜不住 ⟹ 引擎死）。

## 为什么 mock 侧要单独补 schema（而非编译期定义该宏）

mock 的 `build.sh` **不**定义该宏，因为该宏同时开启 `torch_binding.cpp:33-36`
的两个 CANN 适配头（`batch_matmul_transpose` / `mla_preprocess`）⟹ 引
`platform_ascendc::*`（8 个 CANN 符号）⟹ mock（不装 CANN，SR4/SR5）载不动。
但 **schema 必须存在**（真机如此）。故 mock 侧在 **Python 层**用
`Library("_C_ascend", "FRAGMENT")` 追加这些 schema（torch 允许 FRAGMENT 与
C(host) `.so` 的 `TORCH_LIBRARY` DEF **并存**，容器亲验）。

## 为什么从真源码提取（而非手抄）

手抄 schema 字符串极易出错，且 vllm 升级后不跟进。本模块**逐条解析真
`torch_binding.cpp`** 里 `_DEAD_MACRO` 块内的 `ops.def(...)`，拼接 C++ 字符串
字面量 ⟹ 与真源码**逐字符对齐**（对齐 memory
`mock_910b_qemu_generic_test_env` 通用逼真度）。

## 判据（对齐 CLAUDE.md 硬约束 #6）

本模块不是"硬编码名字清单"式拦截：判据是**结构性**的 ——
① "真源码 `_DEAD_MACRO` 块里有 `ops.def`"（从源码解析，非猜）；
② "真机定义了该宏 ⟹ schema 存在"（真 CMakeLists + 真 `.so` 双重证据）。
加新 op / 换 vllm 版本 ⟹ 重跑解析自动跟进。
"""

from __future__ import annotations

import re
from pathlib import Path

_DEAD_MACRO = "VLLM_ENABLE_ATB_AND_DIRECT_KERNELS"

# 匹配 ops.def( 之后的完整实参（含跨行 C++ 字符串拼接），直到第一个 ); 或 )
# （前者用于 `ops.def("...");`，后者用于 `ops.def(\n  "..."\n);`）。
_DEF_CALL_RE = re.compile(r"ops\.def\s*\(")
_STRING_LIT_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


def _live_regions(text: str) -> list[tuple[int, int]]:
    """与 `gen_dual_key_bridge.py` 同法：返回 `_DEAD_MACRO` 块内的字节区间。"""
    regions: list[tuple[int, int]] = []
    depth = 0
    seg_start = 0
    pos = 0
    for line in text.splitlines(keepends=True):
        st = line.strip()
        if st.startswith("#ifdef") or st.startswith("#ifndef") or st.startswith("#if "):
            if _DEAD_MACRO in st and depth == 0:
                depth = 1
                seg_start = pos + len(line)
        elif st.startswith("#endif"):
            if depth > 0:
                depth = 0
                regions.append((seg_start, pos))
        pos += len(line)
    return regions


def _extract_def_schemas(region_text: str) -> list[str]:
    """从一个区域内抽出所有 `ops.def(...)` 的 schema 串（拼接字面量）。"""
    out: list[str] = []
    for m in _DEF_CALL_RE.finditer(region_text):
        start = m.end()
        # 从 ops.def( 之后扫到配平的右括号
        depth = 1
        i = start
        while i < len(region_text) and depth > 0:
            ch = region_text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        call_args = region_text[start:i]
        # 拼接其中所有 C++ 字符串字面量
        parts = _STRING_LIT_RE.findall(call_args)
        if parts:
            joined = "".join(parts)
            # 归一化空白（C++ 源码为对齐在参数间塞了大量空格）：torch schema
            # 解析容忍内部空白，但归一后更贴近真 `.so` 里的 schema 串
            joined = re.sub(r"\s+", " ", joined).strip()
            out.append(joined)
    return out


def extract_atb_schemas(cpp_path: str | Path) -> list[str]:
    """从真 `torch_binding.cpp` 提取 `_DEAD_MACRO` 块内全部 `ops.def` schema 串。

    Args:
        cpp_path: 真源码 `torch_binding.cpp` 路径。

    Returns:
        schema 串列表（按源码顺序，去重前）。文件不存在或块缺失时返回空列表。
    """
    p = Path(cpp_path)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8", errors="replace")
    schemas: list[str] = []
    for s, e in _live_regions(text):
        schemas.extend(_extract_def_schemas(text[s:e]))
    # 去重保序
    seen: set[str] = set()
    uniq: list[str] = []
    for sc in schemas:
        if sc and sc not in seen:
            seen.add(sc)
            uniq.append(sc)
    return uniq


def _default_cpp_path() -> Path:
    """默认真源码路径（mock 归档 `vllm_ascend_src/csrc/torch_binding.cpp`）。"""
    # 本文件在 mock_packages/mock_torch_npu/ 下 ⟹ 上溯到 mock_910b/
    return Path(__file__).resolve().parents[2] / "vllm_ascend_src" / "csrc" / "torch_binding.cpp"


_state: dict[str, object] = {"registered": False, "schemas": [], "error": ""}

# ★必须保持**每一个**创建过的 `Library` 对象存活：torch 的 FRAGMENT 注册在
#   `Library` 被 GC 时**撤销**（`Library.__del__` 释放）⟹ 若 `lib` 是局部变量，
#   函数返回即丢注册（实测：`lib.define` 无异常但 schema 表后来为空）。
#   ★用 **list 累积**而非单值：若调用方重置 `_state` 后再次 `register_atb_schemas()`，
#   单值会被新 `Library` 覆盖 ⟹ **旧 `Library` 被 GC ⟹ 旧注册（含本次已跳过的
#   那些 op）全被撤销**（实测：stage2 `install_all()` 先注册 8 条，测试重置后
#   再注册时 `get_masked_input_and_mask` 从表里消失）。累积 list 使任意次
#   重置+重注册都不丢既有注册（幂等且单调）。
_LIB_KEEPALIVE: list[object] = []


def register_atb_schemas(cpp_path: str | Path | None = None) -> bool:
    """用 `Library("_C_ascend","FRAGMENT")` 追加 ATB 宏块 schema（幂等，尽力而为）。

    必须在 C(host) `.so`（含 `_C_ascend` 的 `TORCH_LIBRARY` DEF）**已加载后**调用，
    否则 `FRAGMENT` 会先于 DEF 建 namespace（后续 DEF 将冲突）。若 namespace
    尚未存在，本函数**不**报错、直接返回 False（由调用方保证顺序）。

    Returns:
        True = 已注册（或此前已注册）；False = 未注册（源码缺失 / torch 不可用 /
        尚无 `_C_ascend` namespace）。
    """
    global _LIB_KEEPALIVE
    if _state["registered"]:
        return True
    try:
        import torch
        from torch.library import Library
    except Exception as exc:  # noqa: BLE001
        _state["error"] = f"torch 不可用: {exc}"
        return False

    # namespace 必须已存在（由 C(host) .so 的 TORCH_LIBRARY 建）——否则跳过
    try:
        schemas_now = torch._C._jit_get_all_schemas()  # type: ignore[attr-defined]
        if not any(s.name.startswith("_C_ascend::") for s in schemas_now):
            _state["error"] = "尚无 _C_ascend namespace（C(host) .so 未加载）"
            return False
    except Exception as exc:  # noqa: BLE001
        _state["error"] = f"schema 表不可读: {exc}"
        return False

    path = Path(cpp_path) if cpp_path else _default_cpp_path()
    schemas = extract_atb_schemas(path)
    if not schemas:
        _state["error"] = f"未从 {path} 提取到 ATB schema"
        return False

    existing = {s.name for s in schemas_now}
    lib = Library("_C_ascend", "FRAGMENT")
    # ★append 而非覆盖：保留**每一个** `Library` 存活 ⟹ 防 GC 撤销（含旧次注册）
    _LIB_KEEPALIVE.append(lib)
    registered: list[str] = []
    for sc in schemas:
        op_name = sc.split("(")[0].strip()
        full = f"_C_ascend::{op_name}"
        if full in existing:
            continue  # 已由 .so 注册（不重复 DEF ⟹ 避免重复 schema 报错）
        try:
            lib.define(sc)
            registered.append(op_name)
        except Exception as exc:  # noqa: BLE001 - 尽力而为，单条失败不阻断
            _state["error"] = f"define {op_name} 失败: {exc}"

    _state["registered"] = True
    _state["schemas"] = registered
    return True


def registered_schemas() -> list[str]:
    """已由本模块追加的 op 名列表（供测试观测）。"""
    return list(_state["schemas"])  # type: ignore[arg-type]


def last_error() -> str:
    """最近一次失败原因（成功时为空串）。"""
    return str(_state["error"])
