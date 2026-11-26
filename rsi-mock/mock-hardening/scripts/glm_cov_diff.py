#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLM vs DSV4 coverage-trajectory 差分分析器（循环 C）。

用途：在 vllm-ascend v0.23 上，GLM(glm52-w4a8c8)+C48-SMG 形状的 coverage 执行轨迹
对比 DSV4 基线 coverage，找出「GLM 专属执行行」(GLM executed & DSV4 not)，用于：
  - 判断 JS 代码轨迹与 DSV4 的差异点是否是加严/测试候选
  - 扫描 risky pattern（索引运算/zip/ptr+length 传输/无 dtype 防护等）

输入：两个 coverage.py json（--glm 与 --base）。
输出：stdout 汇总 + --out 全量 exclusive 清单（tab 分隔：file<TAB>line<TAB>code<TAB>risky_tags）。

用法:
  python3 scripts/glm_cov_diff.py --glm /tmp/glm_cov.json --base /tmp/v023_regress_cov.json [--top 30]
"""
import argparse
import json
import os
import re
import sys

# 本机源码根（coverage json 的绝对路径前缀 → 本机路径）
from _repo_paths import src_roots

SRC_ROOTS = src_roots()  # 容器路径前缀 → 本机 mock 仓内路径（不写死绝对路径）

# risky pattern：行文本命中即标注（针对地址/索引/dtype/传输类）
RISKY = [
    (re.compile(r"\bzip\s*\("), "zip("),
    (re.compile(r"\bcdiv\s*\("), "cdiv("),
    (re.compile(r"\[.*[:,].*\].*\["), "nested-index"),
    (re.compile(r"\bstrides?\b"), "stride"),
    (re.compile(r"compress_ratio"), "compress_ratio"),
    (re.compile(r"\bdata_ptr\b"), "data_ptr"),
    (re.compile(r"virtual_block_size|block_size"), "block_size"),
    (re.compile(r"\(ptr,?\s*len|pointer.*length|(^|\s)ptr\b.*len"), "ptr+len"),
    (re.compile(r"\.dtype|dtype\b"), "dtype"),
    (re.compile(r"block_lens|block_len_per_addr|block_stride_per_addr"), "block_geo"),
    (re.compile(r"\bkernel_size\b|kernel_block"), "kernel_geom"),
    (re.compile(r"(index|offset|pos)\s*[+\-*/%<>]"), "idx-arith"),
    (re.compile(r"caches?\s*\["), "cache[idx]"),
    (re.compile(r"num_blocks|num_local_blocks"), "num_blocks"),
]


def resolve_local(rel):
    """把 coverage relpath 映射到本机源码路径；命中返回 (abs, is_vllm_src)；否则 None。"""
    for prefix, local in SRC_ROOTS:
        if rel.startswith(prefix):
            return os.path.normpath(local + rel[len(prefix):])
    return os.path.join("/mock_910b", rel)


def atomic_executed(cov):
    """返回 {relpath: set(lines)}，只取 executed_lines 非空文件。"""
    out = {}
    for rel, info in cov.get("files", {}).items():
        lines = set(info.get("executed_lines") or [])
        if lines:
            out[rel] = lines
    return out


def read_source_line(abs_path, lineno):
    """读取源码行（失败返回 ''）。"""
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        if 1 <= lineno <= len(lines):
            return lines[lineno - 1].rstrip("\n")
    except OSError:
        pass
    return ""


def tag_line(code):
    tags = []
    for rx, name in RISKY:
        if rx.search(code):
            tags.append(name)
    return ",".join(tags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glm", required=True, help="GLM cov.json 路径")
    ap.add_argument("--base", required=True, help="DSV4 基线 cov.json 路径")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default="/tmp/glm_exclusive.tsv")
    args = ap.parse_args()

    with open(args.glm) as f:
        glm = json.load(f)
    with open(args.base) as f:
        base = json.load(f)

    ge = atomic_executed(glm)
    be = atomic_executed(base)

    gf, bf = set(ge), set(be)
    print(f"[meta] GLM files={len(gf)} DSV4 files={len(bf)} common={len(gf & bf)} "
          f"GLM-only-files={len(gf - bf)} DSV4-only-files={len(bf - gf)}")

    # GLM 专属行（同文件内 GLM 有、DSV4 无）
    excl = []  # (rel, line, code, tags)
    for rel in sorted(gf & bf):
        only = sorted(ge[rel] - be[rel])
        if not only:
            continue
        for ln in only:
            local = resolve_local(rel)
            code = read_source_line(local, ln)
            t = tag_line(code)
            excl.append((rel, ln, code, t))
    # GLM-only 文件（整文件无 DSV4 对照）
    for rel in sorted(gf - bf):
        for ln in sorted(ge[rel]):
            local = resolve_local(rel)
            code = read_source_line(local, ln)
            t = tag_line(code)
            excl.append((rel, ln, code, t + (",FILE-ONLY" if t else "FILE-ONLY")))

    print(f"[diff] GLM-exclusive executed lines total = {len(excl)}")

    # 按文件聚合
    from collections import Counter
    per_file = Counter(rel for rel, _, _, _ in excl)
    print(f"\n=== top {args.top} files by GLM-exclusive lines ===")
    for rel, n in per_file.most_common(args.top):
        local = resolve_local(rel)
        print(f"  {n:6d}  {rel}")

    # risky 命中 top
    risky = [(rel, ln, code, t) for rel, ln, code, t in excl if t]
    print(f"\n=== risky-pattern hits = {len(risky)} ===")
    counts = Counter(t for _, _, _, t in risky for t in t.split(",") if t and t != "FILE-ONLY")
    print("  by tag:", dict(counts.most_common()))

    # 写全量
    with open(args.out, "w") as f:
        f.write("file\tline\tcode\ttags\n")
        for rel, ln, code, t in excl:
            f.write(f"{rel}\t{ln}\t{code.replace(chr(9), ' ')}\t{t}\n")
    print(f"\n[out] 全量清单 -> {args.out} ({len(excl)} 行)")

    # 高风险行预览
    print(f"\n=== risky preview (top 60 by risk priority) ===")
    priority = ["ptr+len", "block_geo", "idx-arith", "zip(", "nested-index",
                "kernel_geom", "data_ptr", "num_blocks", "compress_ratio", "stride",
                "block_size", "dtype", "cdiv(", "cache[idx]"]
    def rank(it):
        ts = it[3].split(",")
        for i, p in enumerate(priority):
            if p in ts:
                return i
        return len(priority)
    shown = 0
    for rel, ln, code, t in sorted(risky, key=rank)[:60]:
        if shown >= 60:
            break
        if len(code) > 160:
            code = code[:157] + "..."
        print(f"  {rel}:{ln}\t[{t}]\t{code}")
        shown += 1


if __name__ == "__main__":
    sys.exit(main())
