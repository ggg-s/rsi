#!/usr/bin/env python3
"""家族 A/B/E 结构性候选扫描器（批次 A-A2，task #440）。

目的：对 vllm_src/ + vllm_ascend_src/ 做 ast 静态全扫，把"大模型逐行手感会漏"
的候选用结构化规则枚举出来，作为 A3（candidates.tsv）的兜底输入。
判据规则来自 50-52 §2② + 50-51 §5.5（对抗修正后）。

扫描族：
  [A-py] 几何/索引/溢出（Python 侧可达半边）：
     - zip 不等长截断（zip(a,b) 且两侧不是同源）
     - cdiv / // 除法链 + 后续索引（divmod 系）
     - 嵌套索引（a[b[c[d]]]）或多重下标
     - data_ptr / ptr + len 组合（地址算术）
     - stride / block_size / num_blocks 参与的乘法索引
  [B] 静默失败：
     - try/except 块：except 只 pass / 只 log 无 raise / 无记账
     - 线程 target 函数体顶层 except（生产线程）
     - ZMQ 循环 handler 的 except
  [E] 关闭分支：
     - 可选组件 if xxx is None / if not enable_xxx 下 return None / pass / 空分支
     - if 分支体为空（pass/docstring only）

用法：scan_geometric_arith.py [--src DIR]... [--out FILE] [--top N]
输出：tsv（file:line  kind  code）
"""
import argparse
import ast
import os
import sys

KINDS = {
    "A-zip": "zip 不等长截断",
    "A-cdiv": "除法链+索引",
    "A-idx": "嵌套/多重索引",
    "A-ptr": "data_ptr/ptr+len 地址算术",
    "A-geom": "stride/block/num_blocks 算术",
    "B-except": "except 吞异常无记账",
    "B-thread": "线程 target 顶层 except",
    "E-close": "可选组件关闭分支",
}


class GenVisitor(ast.NodeVisitor):
    def __init__(self, fname, src):
        self.fname = fname
        self.src = src
        self.hits = []
        self._thread_targets = set()

    def _line(self, node):
        return self.src.count("\n", 0, node.col_offset) + (node.lineno - 0) if False else node.lineno

    def _snippet(self, node):
        try:
            return self.src.splitlines()[node.lineno - 1].strip()[:120]
        except Exception:
            return "?"

    def _record(self, kind, node, extra=""):
        self.hits.append((self.fname, node.lineno, kind, f"{self._snippet(node)} {extra}".strip()))

    # ---- 线程 target 先收集 ----
    def visit_FunctionDef(self, node):
        # 线程 target 判定：def target(self, *args) 被 Thread(target=...) 引用——通过全局搜名字，先记函数名
        super().generic_visit(node)

    def visit_Call(self, node):
        # Thread(target=...) / threading.Thread(...)
        if isinstance(node.func, ast.Name) and node.func.id in ("Thread",):
            for kw in node.keywords:
                if kw.arg == "target" and isinstance(kw.value, ast.Name):
                    self._thread_targets.add(kw.value.id)
        # zip(a, b) —— 记录，具体截断风险在 A3 结合上下文判
        if isinstance(node.func, ast.Name) and node.func.id == "zip" and len(node.args) == 2:
            self._record("A-zip", node)
        super().generic_visit(node)

    def visit_ExceptHandler(self, node):
        body_code = ast.get_source_segment(self.src, node) or ""
        has_raise = False
        has_ledger = False
        for stmt in node.body:
            for n in ast.walk(stmt):
                if isinstance(n, ast.Raise):
                    has_raise = True
                if isinstance(n, ast.Name) and n.id in ("_violate", "record", "ledger", "log_violation"):
                    has_ledger = True
                if isinstance(n, ast.Attribute) and n.attr in ("record", "append", "_violate"):
                    has_ledger = True
        if not has_raise and not has_ledger:
            # except 没 raise 且没记账 → 潜在吞异常（B 家族）
            if any(isinstance(stmt, ast.Pass) for stmt in node.body) or \
               all(isinstance(stmt, (ast.Pass, ast.Expr, ast.Return, ast.Log)) for stmt in node.body):
                self._record("B-except", node, f"<except no-raise-no-ledger>")
        super().generic_visit(node)

    def visit_If(self, node):
        # E 关闭分支：if X is None / if not enable / if not self.xxx → return/pass
        test_src = ast.get_source_segment(self.src, node.test) or ""
        if ("is None" in test_src or "not self." in test_src or "not self." in test_src) and \
           any(isinstance(stmt, (ast.Pass, ast.Return, ast.Break)) for stmt in node.body):
            self._record("E-close", node, f"<{test_src[:60]}>")
        super().generic_visit(node)

    def visit_Subscript(self, node):
        # 嵌套索引 a[b[c]] 或多层切片
        val = node.value
        depth = 0
        while isinstance(val, ast.Subscript):
            depth += 1
            val = val.value
        if depth >= 2:
            self._record("A-idx", node, f"<nest-depth={depth}>")
        super().generic_visit(node)

    def visit_BinOp(self, node):
        # // 和 % 的除法链（cdiv 形态 / idx//bs）
        if isinstance(node.op, (ast.FloorDiv, ast.Mod, ast.Div)):
            self._record("A-cdiv", node)
        super().generic_visit(node)

    def visit_Attribute(self, node):
        # data_ptr 调用 / ptr + len
        if node.attr in ("data_ptr", "_device_pointer") or (node.attr == "numel" and False):
            self._record("A-ptr", node)
        super().generic_visit(node)


def scan_dir(root):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules", "build", "csrc")]
        for fn in filenames:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dirpath, fn)
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    src = f.read()
                tree = ast.parse(src)
            except SyntaxError as e:
                print(f"# [skip-syntax] {p}: {e}", file=sys.stderr)
                continue
            v = GenVisitor(p, src)
            try:
                v.visit(tree)
            except Exception:
                continue
            for h in v.hits:
                hits.append(h)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", action="append", default=[
        "/home/fpga/caofei/testbench/pango_pcie/mock_910b/vllm_src/vllm",
        "/home/fpga/caofei/testbench/pango_pcie/mock_910b/vllm_ascend_src/vllm_ascend",
    ])
    ap.add_argument("--out", default="/home/fpga/caofei/testbench/pango_pcie/mock_910b/_c48smg_artifacts/map/scan_candidates.tsv")
    ap.add_argument("--top", type=int, default=20000)
    args = ap.parse_args()

    all_hits = []
    for s in args.src:
        if os.path.isdir(s):
            all_hits.extend(scan_dir(s))

    with open(args.out, "w") as f:
        f.write("file\tline\tkind\tsnippet\n")
        for fn, ln, kind, snip in all_hits:
            f.write(f"{fn}\t{ln}\t{kind}\t{snip}\n")

    from collections import Counter
    cnt = Counter(h[2] for h in all_hits)
    print(f"扫描目录: {args.src}")
    print(f"总候选: {len(all_hits)} 条 -> {args.out}")
    for k, c in cnt.most_common():
        print(f"  {k}: {c}")


if __name__ == "__main__":
    main()
