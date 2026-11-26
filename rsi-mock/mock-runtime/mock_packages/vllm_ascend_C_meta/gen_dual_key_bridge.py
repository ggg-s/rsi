#!/usr/bin/env python3
"""从真 `torch_binding.cpp` 提取 op 注册表，生成 `dual_key_bridge.cpp`（F19 / 方案 B）。

## 为什么用脚本生成（而非手抄）

`torch_binding.cpp` 的注册语句形如：

    ops.impl("npu_hc_pre_v2", torch::kPrivateUse1, &npu_hc_pre_v2_npu);

共 **59 条**（`ASCEND_PLATFORM_310P` 分支里另有若干重复注册，需去重）。
手抄 op 名/函数名极易出错（主代理首版即猜测了 `npu_hc_post_v2`、
`npu_moe_init_routing` 等**不存在**的名字）。

⟹ 本脚本**逐条解析真源码**，保证生成结果与真注册表**逐符号对齐**。
真源码升级后重跑本脚本即可自动跟进（通用逼真度，对齐 memory
`mock_910b_qemu_generic_test_env`）。

## 输出

`dual_key_bridge.cpp`：`#include` 真源码（同 TU 内符号可见）后，
用 `TORCH_LIBRARY_IMPL_EXPAND(_C_ascend, CPU, ops)` 对每个 op
**注册同一个 `&fn`**（与 `kPrivateUse1` 指向同一函数对象）。

用法：
    python3 gen_dual_key_bridge.py <真 torch_binding.cpp> <真 torch_binding_meta.cpp> <输出.cpp>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# 形如： ops.impl("npu_hc_pre_v2", torch::kPrivateUse1, &npu_hc_pre_v2_npu);
_IMPL_RE = re.compile(
    r'ops\.impl\(\s*"([a-z0-9_]+)"\s*,\s*torch::kPrivateUse1\s*,\s*&([A-Za-z0-9_:]+)\s*\)'
)

_TEMPLATE = '''/* dual_key_bridge.cpp — 由 gen_dual_key_bridge.py 自动生成 —— 请勿手改。
 *
 * ★include 路径**由生成器按实参写入**（2026-10-10 v0.30 适配）：此前硬编码
 *   `/vllm-workspace/vllm-ascend/csrc/...`，在 v0.30 复用时会把**旧镜像内树**
 *   的头文件拉进来 ⟹ 生成体（新 op 名）与 include（旧声明）不匹配 ⟹ 编译
 *   「was not declared in this scope」。现由 `{tb_inc}` / `{meta_inc}` 注入。
 *
 * 把真 vllm-ascend C++ host 实现**双 key 注册**（F19 / 方案 B）。
 * 生成依据：从真源码 `csrc/torch_binding.cpp` 逐条解析
 * `ops.impl("<op>", torch::kPrivateUse1, &<fn>)`，共 {n} 条（已去重）。
 *
 * ## 为什么必须双 key（容器内亲验，2026-09-20）
 *
 * 真注册处注册的是 `torch::kPrivateUse1` ⟹ dispatch 只认 PrivateUse1；
 * 而 mock 内张量 backend 是 **CPU**（阶段 3 已知：`torch.empty(2,device="npu")
 * .device.type == "cpu"`）⟹ 命中 CPU 键 ⟹ 未注册即
 * `NotImplementedError: Could not run '_C_ascend::X' with arguments from the 'CPU' backend`。
 * 与阶段 3 `register_dual_key` / F18 `vllm_custom_ops.py` **同源**，
 * 只是本次实现体是 **C++ 真代码**而非 Python 桩。
 *
 * ## 为什么同编译单元
 *
 * 这些 `*_npu`/`vllm_ascend::*` 函数在真源码里**未导出**（`nm -C` 实测）
 * ⟹ 别的 TU 取不到地址；`#include` 后同 TU 内可见，可直接 `&fn`。
 *
 * ## 合规性（对齐 CLAUDE.md）
 *
 * - **真源码 0 修改**（`torch_binding.cpp` / `torch_binding_meta.cpp` 逐字节未动）
 * - **无 `if is_mock` 分支**（本文件无任何运行期 mock 判定）
 * - **同一函数对象双 key**（`kPrivateUse1` 与 `kCPU` 指向同一 `&fn`）
 * - **host 侧真跑**：`TORCH_CHECK`（shape/dtype 校验）+ `at::empty`（按输入
 *   shape 分配）**真执行**；仅末端 `EXEC_NPU_CMD` 走假 opapi
 *   （对齐「混合型 op 逐 op 判」硬边界）
 *
 * ## ★加载顺序约束（容器实测会 terminate）
 *
 * 本 `.so` 里的 `TORCH_LIBRARY(_C_ascend, ...)`（在 `torch_binding.cpp` 内）
 * 与 mock 的 Python DEF（`mock_torch_npu/ops.py` 的
 * `torch.library.Library("_C_ascend", "DEF")`）**互斥** —— torch 规定
 * 同一 namespace 只能有一个 `TORCH_LIBRARY`，冲突即 `terminate`。
 * ⟹ 本 `.so` 在场时 mock 侧**不再 DEF** `_C_ascend`（见
 * `mock_torch_npu/ascend_c_ops_bridge.py` 的顺序守卫）。
 */
#include "{tb_inc}"
#include "{meta_inc}"

#include <torch/library.h>

// ★`using namespace vllm_ascend;` 必须保留 —— 少数 op（如
//   `transpose_kv_cache_by_block`）定义在 `vllm_ascend::` 命名空间，
//   裸名靠它才可见；而多数 op 在 `torch_binding.cpp:70` 的**匿名 namespace**
//   内（裸名在同 TU 可见，不受 using 影响）。
//   ★与 `meta::` 同名的少数 op 在生成时已带 `vllm_ascend::` 显式限定。
using namespace vllm_ascend;

// ★`TORCH_LIBRARY_IMPL_EXPAND` / `CONCAT` 来自 `csrc/utils.h`（被上面间接包含），
//   与真源码 `torch_binding_meta.cpp:1767/1781` 用的**同一宏**。
TORCH_LIBRARY_IMPL_EXPAND(CONCAT(_C, _ascend), CPU, ops) {{
{body}}}
'''


def _meta_names(meta_cpp: Path) -> set[str]:
    """收集 `torch_binding_meta.cpp` 里 `vllm_ascend::meta::` 下定义的函数名。

    用途：判定某个 op 的注册引用是否**有歧义**（`vllm_ascend::X` 与
    `vllm_ascend::meta::X` 同时存在时，裸名 `X` 会 ambiguous）。
    """
    if not meta_cpp.exists():
        return set()
    text = meta_cpp.read_text(encoding="utf-8", errors="replace")
    # 形如： void npu_hc_pre_meta(   /   std::tuple<...> store_kv_block_metadata(
    return set(re.findall(r"\b([a-z_][a-z0-9_]*)\s*\(", text))


# ★该宏包裹的 `ops.def`（schema）+ `ops.impl`：真 910B（非 310p/950）**会**
#   定义该宏（真 `CMakeLists.txt:159-161`）⟹ 真 `.so` **注册了**这些 op 的
#   schema（真 `.so` 里 `get_masked_input_and_mask(...)` 的 schema 串在，
#   `*_impl` 符号是 `U` 表示 impl 体由 ATB 运行时库提供，**非**"未注册"）。
#   ★因此 mock 也须让这些 op 的 **schema 存在**（否则 GLM SFA 路径
#   `layernorm.py:72 enable_custom_op() → import meta_registration →
#   register_meta_if_necessary(...) → lib.impl` 报
#   `RuntimeError: operator _C_ascend::get_masked_input_and_mask does not exist`）。
#   ★但 mock 侧**不**在编译期定义该宏（该宏同时开 `:33-36` 的 CANN 适配头
#   ⟹ 引 `platform_ascendc::*`，mock 不装 CANN 载不动）⟹ 本块函数体**未编译**
#   ⟹ 桥里不能引用其 `&fn`（否则「was not declared」）。
#   ⟹ schema 改由 `ascend_c_ops_bridge.register_atb_schemas()` 在 Python 侧用
#   `Library("_C_ascend", "FRAGMENT")` 追加（与 C(host) `.so` 的 DEF 并存，
#   torch 允许 FRAGMENT 追加，容器亲验）。
_DEAD_MACRO = "VLLM_ENABLE_ATB_AND_DIRECT_KERNELS"


def _live_regions(text: str) -> list[tuple[int, int]]:
    """返回**在 `_DEAD_MACRO` #ifdef 之外**的字节区间列表。

    极简预处理：逐行扫，维护「当前是否落在 `#ifdef _DEAD_MACRO` 块内」
    （用栈深度处理嵌套）。★够用即可 —— 真源码里该宏只出现在
    `torch_binding.cpp:249-596` 与 `2283-2330` 两处，无复杂嵌套。
    """
    regions: list[tuple[int, int]] = []
    depth = 0          # _DEAD_MACRO 块的嵌套深度
    seg_start = 0
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("#ifdef") or stripped.startswith("#ifndef") or stripped.startswith("#if "):
            if _DEAD_MACRO in stripped:
                if depth == 0:
                    regions.append((seg_start, pos))   # 收束活区
                depth += 1
        elif stripped.startswith("#endif"):
            if depth > 0:
                depth -= 1
                if depth == 0:
                    seg_start = pos + len(line)         # 活区重开
        pos += len(line)
    if depth == 0:
        regions.append((seg_start, pos))
    return regions


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__)
        return 2
    src, meta_src, out = Path(argv[1]), Path(argv[2]), Path(argv[3])
    text = src.read_text(encoding="utf-8", errors="replace")
    meta_names = _meta_names(meta_src)

    # ★只在「活区」里找注册（跳过 `_DEAD_MACRO` 块）：mock 侧 `build.sh` **不**
    #   定义 `-DVLLM_ENABLE_ATB_AND_DIRECT_KERNELS`（该宏会开 `:33-36` 的 CANN
    #   适配头 ⟹ 引 `platform_ascendc::*`，mock 不装 CANN 载不动）⟹ 该块的
    #   `ops.impl` 引用的函数体未编译 ⟹ 桥里引用必「was not declared」。
    #   ★该块 op 的 **schema** 由 `ascend_c_ops_bridge.register_atb_schemas()`
    #   在 Python 侧以 `Library("_C_ascend","FRAGMENT")` 追加（复现真机 schema
    #   存在性，供 `meta_registration.py:92` 的 `lib.impl` 前提）。
    live = "\n".join(text[s:e] for s, e in _live_regions(text))

    pairs: dict[str, str] = {}
    for m in _IMPL_RE.finditer(live):
        op, fn = m.group(1), m.group(2)
        # 去重：同名 op 在多处（310P / 默认分支）注册同一函数 ⟹ 保留首个
        pairs.setdefault(op, fn)

    if not pairs:
        print("[gen_dual_key_bridge] ERROR: 未解析到任何 ops.impl(...kPrivateUse1...)", file=sys.stderr)
        return 1

    # ★源文件里各 op 的**函数名声明**集合（用于跳过「未声明」者）。
    #   v0.30 新增大量 op，其中一部分的函数体**由条件宏守卫或来自 torch_npu
    #   头文件**（未在本次编译可见）⟹ 引用 `&fn` 必报「was not declared」。
    #   这与 `_DEAD_MACRO` 同理：真库当次编译也没导出 ⟹ 桥里也不该注册。
    declared = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", live))
    # 同时把「形如 `&vllm_ascend::fn`」里出现的名字也算进去（有些 op 在
    # `ops.impl` 里用的是限定名，函数定义可能在别处但签名解析可命中）。
    for m in _IMPL_RE.finditer(live):
        declared.add(m.group(2).split("::")[-1])

    body_lines = []
    n_qualified = 0
    n_skipped = []
    for op, fn in sorted(pairs.items()):
        bare = fn.split("::")[-1]
        # ★命名冲突处置（容器实测）：
        #   - 多数 op 函数体在 `torch_binding.cpp` 的**匿名 namespace** 内
        #     ⟹ **不可用限定名**引用，须裸名（同 TU 内可见）
        #   - 少数（如 `transpose_kv_cache_by_block`）在 `vllm_ascend::` 命名空间
        #     ⟹ 裸名亦可（靠 `using namespace vllm_ascend;`）
        #   - ★但若同名函数**也**出现在 `vllm_ascend::meta::`（`torch_binding_meta.cpp`）
        #     ⟹ 裸名 ambiguous，须显式限定 `vllm_ascend::X`
        #   - ★v0.30（2026-10-10）：源码**显式**写作 `&vllm_ascend::fn`
        #     ⟹ 优先**保留源码的限定写法**（最贴近真源码意图；裸名在 v0.30
        #     也常因匿名 ns 缺失而不可见）。
        if "::" in fn:
            ref = fn                       # 源码已限定（v0.30 情形）⟹ 原样保留
            if fn.startswith("vllm_ascend::"):
                n_qualified += 1
        elif bare in meta_names:
            ref = f"vllm_ascend::{bare}"   # 与 meta:: 同名 ⟹ 显式限定
            n_qualified += 1
        else:
            ref = bare
        # ★跳过源码中未声明其函数体的 op（条件宏/torch_npu 头文件守卫）
        if bare not in declared:
            n_skipped.append(op)
            continue
        body_lines.append(f'    ops.impl("{op}", &{ref});')
    print(f"[gen_dual_key_bridge] 其中 {n_qualified} 个需显式限定（与 meta:: 同名）")
    if n_skipped:
        print(f"[gen_dual_key_bridge] 跳过 {len(n_skipped)} 个未声明函数体的 op：{n_skipped}")
    tb_inc = str(src)
    meta_inc = str(meta_src)
    out.write_text(
        _TEMPLATE.format(n=len(body_lines), tb_inc=tb_inc, meta_inc=meta_inc,
                         body="\n".join(body_lines) + "\n"),
        encoding="utf-8",
    )
    print(f"[gen_dual_key_bridge] 生成 {out}（{len(pairs)} 个 op 的 CPU 键注册）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))