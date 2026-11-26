#!/usr/bin/env python3
"""从真 `libcust_opapi.so` / `libopapi.so` 导出符号，生成假 opapi 的空实现源码。

## 为什么这样生成（F19 / 方案 B，2026-09-20）

`EXEC_NPU_CMD` 宏（`csrc/aclnn_torch_adapter/op_api_common.h:688`）的运行期行为：

    static const auto opApiFuncAddr = GetOpApiFuncAddr("aclnnHcPre");
    TORCH_CHECK(getWorkspaceSizeFuncAddr != nullptr && opApiFuncAddr != nullptr, ...)

即 `GetOpApiFuncAddr` 走 `dlopen("libcust_opapi.so"|"libopapi.so") + dlsym`，
**符号缺失即 TORCH_CHECK 失败**（容器实测：`Could not find aclnnHcPre in libopapi.so`）。

⟹ 假 opapi 必须**导出真库里的全部 aclnn* 符号**（一个不能少），
否则某个 op 被调用时才暴露缺口。故本脚本**从真库的 `.dynsym` 导出**，
保证覆盖面**逐符号对齐真库**（而非手抄清单，易漏）。

## 语义

生成的是**空实现**：返回 0（ACL_SUCCESS）、不触碰 workspace/output。
⟹ 输出张量的**内容未写**（保持 `at::empty` 的未初始化值）。

★这**符合**主人 2026-09-20 裁定与 CLAUDE.md：
  - 「权重不真申请、数值不关心」（memory `mock_910b_stage3_kv_pd` / SR15）
  - 「硬件计算可 mock」（方案 B 边界：host 侧 C++ 逻辑真跑、硬件下沉走假 opapi）
  - ★**host 侧 shape 推导/分配不在本文件** —— 它们在 `torch_binding.cpp` 里真跑。

## 用法

    python3 gen_fake_opapi.py <真libcust_opapi.so> <真libopapi.so> <输出.c> [<csrc根>]

★第 4 参（可选）= csrc 源码根（如 `.../vllm-ascend/csrc`）：传入后**自动扫**
源码里全部 `EXEC_NPU_CMD` 目标符号，真库缺失的自动补入假库（v0.30 适配；
见 `_csrc_exec_symbols` docstring）。不传则退回旧行为（仅真库 `.dynsym` + 手抄 required）。

前提：用 `nm -D --defined-only` 能列出符号（不需要能 dlopen 真库）。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_SYM_RE = re.compile(r"^[0-9a-fA-F]+\s+[TtWw]\s+(aclnn[A-Za-z0-9_]+)$")

#: 语义实现文件（手写）。其中的函数名**由本文件解析**（单一真源）——
#: 生成器对这些符号**不再生成 MOCK_STUB**，避免重复定义（编译期 error）。
_SEMANTICS_C = "fake_opapi_semantics.c"

#: 抓语义文件里的**函数定义**（行首返回类型 + 名字 + `(` 收尾，非 `static`）。
#: 只认 `acl*` 开头（跳过 `fill_tensor` 等 helper）。
#: `aclTensor *aclCreateTensor(`（星号后**无空格**）与 `int aclnnXxx(` 都要匹配 ⟹
#: 返回类型用 `[A-Za-z_][A-Za-z0-9_]*\s*\**` 宽松匹配、名字前允许 `\s*`。
_SEM_FN_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*\s*\**\s*(acl[A-Za-z0-9_]+)\s*\(", re.M
)

_HEADER = """/* 本文件由 gen_fake_opapi.py 自动生成 —— 请勿手改。
 *
 * 假 libcust_opapi.so / libopapi.so 的符号源（F19 / 方案 B）。
 * 生成依据：从真库 `.dynsym` 导出全部 `aclnn*` 符号（保证逐符号对齐）。
 * 语义：空实现返回 ACL_SUCCESS；输出张量内容不写（mock 不关心数值）。
 * 详见 ../fake_libopapi/README.md。
 */
#include <stdint.h>
#include <stddef.h>

/* 真签名各异，但 mock 只需「符号存在且返回成功」——
 * 统一用 10 个 void* 形参的最宽签名（aarch64 AAPCS64 下前 8 个形参走
 * x0..x7，溢出参数走栈；实参多余部分被调用方压栈，本函数不读即可，
 * 不产生越界访问）。★返回值恒 0 = ACL_SUCCESS。 */
#define MOCK_STUB(name) \\
    int name(void *a, void *b, void *c, void *d, void *e, \\
             void *f, void *g, void *h, void *i, void *j) { \\
        (void)a;(void)b;(void)c;(void)d;(void)e; \\
        (void)f;(void)g;(void)h;(void)i;(void)j; \\
        return 0; \\
    }

"""


def _list_symbols(lib: Path) -> set[str]:
    """用 nm 列出某个 .so 导出的 aclnn* 符号（不需能 dlopen）。"""
    if not lib.exists():
        print(f"[gen_fake_opapi] 跳过（不存在）: {lib}", file=sys.stderr)
        return set()
    try:
        out = subprocess.run(
            ["nm", "-D", "--defined-only", str(lib)],
            capture_output=True, text=True, check=False,
        ).stdout
    except OSError as exc:  # nm 不在场
        print(f"[gen_fake_opapi] nm 调用失败: {exc}", file=sys.stderr)
        return set()
    return {m.group(1) for line in out.splitlines() if (m := _SYM_RE.match(line.strip()))}


#: `EXEC_NPU_CMD(xxx, ...)` / `EXEC_OPAPI_CMD(xxx, ...)` 里的**目标符号**。
#: 形参名 `aclnn_api`（`fallback.h:439` 宏定义）会被匹配到，但它不是真符号 ——
#: 由下方 `_NOT_A_SYMBOL` 剔除。
_EXEC_CMD_RE = re.compile(r"EXEC_(?:NPU|OPAPI)_CMD\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)")
#: 宏形参名（非真符号）。
_NOT_A_SYMBOL = frozenset({"aclnn_api"})


def _csrc_exec_symbols(csrc_root: Path) -> set[str]:
    """★B19（2026-10-12 v0.30 适配）从 csrc 源码里的 `EXEC_NPU_CMD(...)` 反推**全部**目标 aclnn 符号。

    ## 为什么必须这样做（替代"硬编码 required 名单"）

    真库（v0.23 时代的 `libcust_opapi.so` / `libopapi.so`）**不含** v0.30 新增/改名的
    aclnn 算子。`EXEC_NPU_CMD` 在运行期用 `GetOpApiFuncAddr(#aclnn_api)` 查符号，
    **查不到即 TORCH_CHECK 失败**（`RuntimeError: aclnnXxx ... not in libopapi.so`）。

    此前用「`required` 手抄清单」（B14 只补了 `aclnnRmsNormCast`）—— 但 v0.30 的
    `EXEC_NPU_CMD` 目标里**共 26 个**不在真库中（实测 `comm -23`），逐个人工补
    **必漏**（B14 就漏了 25 个；本次 regress 卡在
    `aclnnVllmAscendQuantLightningIndexerV2Metadata` 正是漏网之一）。

    ⟹ 改为**结构性来源**：直接扫 `csrc/` 源码里所有 `EXEC_NPU_CMD(<sym>)` /
    `EXEC_OPAPI_CMD(<sym>)` 的目标名，凡是真库没有的**自动补入**假库。
    ★面向未来：vllm 升级新增 `EXEC_NPU_CMD` 目标时**自动覆盖**，无需维护名单
    （对齐 CLAUDE.md「禁止硬编码名字清单式的硬件拦截」）。

    ★`GetWorkspaceSize` 兄弟符号：`EXEC_NPU_CMD` 两个符号都取
    （`getWorkspaceSizeFuncAddr` + `opApiFuncAddr`）⟹ 必须成对补。

    Returns:
        源码里出现但真库可能没有的目标符号集合（含 `GetWorkspaceSize` 变体）。
    """
    if not csrc_root.is_dir():
        return set()
    found: set[str] = set()
    for pat in ("*.h", "*.hpp", "*.cpp", "*.cc"):
        for f in csrc_root.rglob(pat):
            # 跳过 build 产物目录（`csrc/build/**` 里是编译中间件，量大且无关）
            if "/build/" in str(f):
                continue
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in _EXEC_CMD_RE.finditer(txt):
                name = m.group(1)
                if name in _NOT_A_SYMBOL:
                    continue
                found.add(name)
                found.add(name + "GetWorkspaceSize")
    return found


def _semantic_symbols(here: Path) -> set[str]:
    """解析手写语义文件里的函数名（这些符号**由该文件提供实现**）。

    ★为什么从文件解析而非硬编码清单：手写实现与生成器**必须逐符号一致**——
    若有实现却仍生成 `MOCK_STUB` ⟹ **重复定义编译错**；若生成器以为有实现而
    实际没有 ⟹ **符号缺失**（EXEC 期 TORCH_CHECK 失败）。
    让生成器**直接读手写文件**是唯一保证一致的方案（单一真源）。
    """
    src = here / _SEMANTICS_C
    if not src.exists():
        return set()
    return {m.group(1) for m in _SEM_FN_RE.finditer(src.read_text(encoding="utf-8"))}


def main(argv: list[str]) -> int:
    # ★（2026-10-12）第 4 参可选 = csrc 源码根（用于自动扫 `EXEC_NPU_CMD` 目标符号）。
    if len(argv) not in (4, 5):
        print(__doc__)
        return 2
    cust, default, out_c = Path(argv[1]), Path(argv[2]), Path(argv[3])
    csrc_root = Path(argv[4]) if len(argv) == 5 else None

    syms = _list_symbols(cust) | _list_symbols(default)
    if not syms:
        print("[gen_fake_opapi] ERROR: 未取到任何 aclnn* 符号", file=sys.stderr)
        return 1

    # ★必需符号（无论真库是否导出都要有）：EXEC_NPU_CMD 的 3 个 huge-mem +
    #   错误消息接口（真源码 `torch_binding.cpp` 失败路径用）。
    required = {
        "aclnnHcPre", "aclnnHcPreGetWorkspaceSize",   # DSV4 前向首个 host-check op
        "InitHugeMemThreadLocal", "UnInitHugeMemThreadLocal", "ReleaseHugeMem",
        # ★B14（2026-10-10 v0.30 适配）：v0.30 新增/改名的 aclnn 算子。这些
        #   符号**不在 v0.23 时代的真 libopapi.so 里**（生成器的符号源来自
        #   容器镜像 v0.23 的真库）⟹ 必须走 `required` 强制补入，否则 v0.30
        #   前向实际调用的 `EXEC_NPU_CMD` 在假库查不到 ⟹
        #   `RuntimeError: aclnnXxx ... not in libopapi.so`。
        #   ★注意：必须连 `GetWorkspaceSize` 一起补 —— EXEC_NPU_CMD 两个符号都取。
        #   依据：`csrc/moe/rms_norm_cast/rms_norm_cast_torch_adpt.h:21`
        #   `EXEC_NPU_CMD(aclnnRmsNormCast, ...)`（DSV4 model.py:735
        #   `torch.ops._C_ascend.npu_rms_norm_cast` 真跑到）。
        "aclnnRmsNormCast", "aclnnRmsNormCastGetWorkspaceSize",
    }

    # ★（2026-10-12 v0.30 适配）**结构性补全**：扫 csrc 源码里全部 `EXEC_NPU_CMD`
    #   目标符号，真库没有的自动补入。替代"手抄 required 名单"（B14 漏 25 个的教训）。
    if csrc_root is not None:
        exec_syms = _csrc_exec_symbols(csrc_root)
        missing = exec_syms - syms
        if missing:
            print(f"[gen_fake_opapi] 源码 EXEC_NPU_CMD 目标中真库缺失的 "
                  f"{len(missing)} 个符号（自动补入假库）: {sorted(missing)}")
            required |= missing

    syms |= required

    # ★F44：语义实现由手写 `fake_opapi_semantics.c` 提供 ⟹ 生成器跳过它们。
    #   ★放在 `required` 合并**之后**：语义表里的符号（如未来的 `aclnnHcPre`）
    #   也必须跳过，否则与手写实现重复定义（编译期 error）。
    sem = _semantic_symbols(out_c.resolve().parent)
    if sem:
        print(f"[gen_fake_opapi] 语义实现（跳过 MOCK_STUB）: {sorted(sem)}")
    # ★守卫：语义表里的符号**必须**存在于真库清单中（防止手写文件里写错名、
    #   或真库改名后手写实现成了孤儿 —— 那会静默少覆盖一个符号）。
    orphan = sem - (syms | {"aclCreateTensor", "aclDestroyTensor"})
    if orphan:
        print(f"[gen_fake_opapi] ERROR: 语义实现含真库没有的符号: {sorted(orphan)}",
              file=sys.stderr)
        return 1
    syms -= sem

    lines = [_HEADER]
    # 普通 aclnn 符号（返回 int）
    for name in sorted(s for s in syms if s.startswith("aclnn")):
        lines.append(f"MOCK_STUB({name})\n")
    # 非 aclnn 的 required（huge-mem 系列，真签名返回 int）
    for name in sorted(s for s in required if not s.startswith("aclnn")):
        lines.append(f"MOCK_STUB({name})\n")
    # aclGetRecentErrMsg 返回 const char*，单独写（真签名不同）
    lines.append(
        'const char *aclGetRecentErrMsg(void) { return ""; }\n'
    )

    out_c.write_text("".join(lines), encoding="utf-8")
    print(f"[gen_fake_opapi] 生成 {out_c}（{len(syms) + 6} 个符号）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))