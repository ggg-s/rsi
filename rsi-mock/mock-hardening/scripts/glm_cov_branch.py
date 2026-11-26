#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""coverage 分支（条件）未达分析器 — 循环 C/D/E 执行轨迹分析工具。

用途：GLM(glm52-w4a8c8)+C48-SMG 1:1 形状下，coverage combine 后的 cov.json，
枚举每个文件的「未执行分支弧」(missing_branches)——即代码里存在但本次运行没跑到的
if/else/异常/循环退出条件。主人在意的是「代码逻辑条件没跑到 → 需要变换压测方法/数据
（但 C48-SMG 参数 1:1 不变）」，本脚本就是给这个分析提供结构化证据。

数据来源：coverage json（必须 branch=True 采集，见 .coveragerc_v023）。
json 的 per-file 字段（coverage 7.x 稳定 schema）:
  missing_branches:   [[src_line, dst_line], ...]  未执行分支（dst=负数表行尾隐式出口）
  executed_branches:  [[src_line, dst_line], ...]  已执行分支
  summary: {num_branches, covered_branches, missing_branches, ...}

用法:
  python3 scripts/glm_cov_branch.py --json /tmp/cov.json \
      [--out /tmp/cov_branch.tsv] [--top 40] [--risky-only] [--summary] [--excl-global]

输出 tsv 列: file<TAB>src_line<TAB>src_code<TAB>arc<TAB>dst<TAB>risky_tags
  arc 形态: '->N'  跳到 N 行分支未达 | '->exit' 行尾隐式出口未达
  risky_tags: 复用 glm_cov_diff 的地址/索引/dtype/传输类标注（命中即标，定向高风险分支）
"""
import argparse
import json
import os
import re

# 本机源码根（coverage json 的绝对路径前缀 → 本机路径）— 与 glm_cov_diff.py 同源
from _repo_paths import src_roots

SRC_ROOTS = src_roots()  # 容器路径前缀 → 本机 mock 仓内路径（不写死绝对路径）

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
    (re.compile(r"(role|side|rank|is_first|is_last|pp_rank|kv_role)\b"), "role/rank"),
    (re.compile(r"(\bif\b|\bassert\b)"), "cond"),
]


def to_local(path):
    for prefix, local in SRC_ROOTS:
        if path.startswith(prefix):
            rel = path[len(prefix):]
            return os.path.normpath(local + rel)
    return None


def risky_tags(line):
    return ",".join(name for pat, name in RISKY if pat.search(line))


def load_src_lines():
    """懒加载：返回 dict[local_abs_path] = {line_no: text}。只对能映射的源构建。"""
    cache = {}

    def get(path_remote):
        loc = to_local(path_remote)
        if not loc or not os.path.exists(loc):
            return {}
        if loc not in cache:
            lines = {}
            try:
                with open(loc, "r", encoding="utf-8", errors="replace") as fh:
                    for i, ln in enumerate(fh, 1):
                        lines[i] = ln.rstrip("\n")
            except OSError:
                pass
            cache[loc] = lines
        return cache[loc]
    return get


def fmt_arc(dst):
    return "->exit" if dst < 0 else "->%d" % dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="coverage json（branch=True 采集）")
    ap.add_argument("--out", default=None, help="tsv 输出路径")
    ap.add_argument("--top", type=int, default=60, help="按文件缺失分支数排序取前 N 文件")
    ap.add_argument("--risky-only", action="store_true", help="只输出命中 risky 的缺失分支")
    ap.add_argument("--summary", action="store_true", help="只打印每文件缺失分支计数摘要")
    ap.add_argument("--excl-global", action="store_true",
                    help="排除三处全局 skips 文件（gitignore 类：examples/benchmarks/tests/third_party）")
    args = ap.parse_args()

    with open(args.json, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    files = data.get("files", {})

    get_lines = load_src_lines()

    per_file = {}
    rows = []
    for path, v in files.items():
        if args.excl_global and re.search(r"/(examples|benchmarks|tests|third_party)/", path):
            continue
        missing = v.get("missing_branches") or []
        n = len(missing)
        per_file[path] = n
        lines = get_lines(path)
        for arc in missing:
            src = arc[0]
            dst = arc[1] if len(arc) > 1 else -1
            txt = lines.get(src, "")
            rows.append((path, src, txt, fmt_arc(dst), dst, risky_tags(txt)))

    ranked = sorted(per_file.items(), key=lambda kv: -kv[1])
    total_missing = sum(per_file.values())
    total_files = sum(1 for f in files if not (
        args.excl_global and re.search(r"/(examples|benchmarks|tests|third_party)/", f)))
    print("# branch-missing total arcs = %d across %d/%d files" % (total_missing, len(per_file), total_files))

    if args.summary:
        for path, n in ranked[: args.top]:
            print("  %5d  %s" % (n, path))
        return

    if args.risky_only:
        rows = [r for r in rows if r[5]]
    rank_of = {p: i for i, (p, _) in enumerate(ranked)}
    rows.sort(key=lambda r: (rank_of.get(r[0], 10 ** 9), r[1]))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# file\tsrc_line\tsrc_code\tarc\tdst\trisky_tags\n")
            for path, ln, code, arc, dst, tg in rows:
                cc = code.replace("\t", " ").strip()[:160]
                fh.write("%s\t%d\t%s\t%s\t%d\t%s\n" % (path, ln, cc, arc, dst, tg))
        print("wrote %s (%d rows)" % (args.out, len(rows)))
    else:
        for path, ln, code, arc, dst, tg in rows[: args.top]:
            print("%s:%d [%s] %s <%s>" % (path, ln, arc, code.strip()[:90], tg))


if __name__ == "__main__":
    main()
