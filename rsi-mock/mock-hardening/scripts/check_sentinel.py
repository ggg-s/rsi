#!/usr/bin/env python3
"""C48-SMG 覆盖哨兵检查器（#447 C1）。

对哨兵清单中每条（文件+函数），用 ast 解剖函数体行区间，
判定 coverage（files→executed_lines）是否命中 ≥1 行。

用法：
    python3 scripts/check_sentinel.py --cov <cov.json> \
        [--sentinel _c48smg_artifacts/sentinel/sentinel_lines.tsv] \
        [--repo <mock_910b 根>]

判定：
    expect=PASS：函数体有 executed 行 → PASS；无 → FAIL（路径回归/失效）。
    expect=NA  ：无论是否命中都记 NA（covered 则"[已补]"，未 covered 则"[缺口]"），不计 FAIL。
退出码：FAIL 计数 >0 → 1；否则 0。
"""
import argparse
import ast
import json
import os
import sys


def _resolve_cov_file_key(cov_files: dict, rel: str) -> str:
    # 哨兵清单 rel = 容器相对路径（vllm_ascend_src/...），coverage key = /mock_910b/...
    cands = [rel, "/mock_910b/" + rel.lstrip("/"), rel.lstrip("/")]
    for c in cands:
        if c in cov_files:
            return c
    # 兜底：找同名尾段
    tail = rel.split("/vllm_ascend_src/")[-1].split("/vllm_src/")[-1]
    for c in cov_files:
        if c.endswith("/" + tail):
            return c
    return None


def _parse_func_ranges(src: str):
    """返回 {(Class.method|func): (start, end, kind)}，函数体 = (start, end] 排除 def 行。"""
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            full = node.name
            # 找最近的类祖先
            for anc in ast.walk(tree):
                pass
            out[node.name] = (node.lineno, node.end_lineno or node.lineno)
    # 逐个 class 补方法名
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                full = f"{cls.name}.{node.name}"
                out[full] = (node.lineno, node.end_lineno or node.lineno)
    return out


def _locate(src_ranges, spec: str):
    # spec 形如 "Class.method" 或 "func"
    if spec in src_ranges:
        return src_ranges[spec]
    # 函数名尾部匹配（容忍类名差异）
    name = spec.split(".")[-1]
    for full, rng in src_ranges.items():
        if full.endswith("." + name) or full == name:
            return rng
    return None


def _parse_sentinel(path: str):
    rows = []
    for ln, raw in enumerate(open(path, encoding="utf-8"), 1):
        line = raw.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        # 跳过表头（列名行）
        if parts[0] == "group" and len(parts) >= 5:
            continue
        if len(parts) < 5:
            continue
        group, file, func, expect, why = parts[0], parts[1], parts[2], parts[3], parts[4]
        rows.append({"group": group, "file": file, "func": func,
                     "expect": expect, "why": why, "ln": ln})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cov", required=True)
    ap.add_argument("--sentinel", default=None)
    ap.add_argument("--repo", default=None)
    args = ap.parse_args()

    repo = args.repo or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    # ★基线清单随仓分发（不是运行产物）：默认取与本脚本同目录的 sentinel_lines.tsv。
    sentinel_path = args.sentinel or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sentinel_lines.tsv")

    cov = json.load(open(args.cov, encoding="utf-8"))
    cov_files = cov.get("files", {})

    rows = _parse_sentinel(sentinel_path)
    if not rows:
        print("[SENTINEL] 哨兵清单为空或解析失败！")
        return 2

    n_pass = n_fail = n_na = 0
    fail_details = []
    print(f"[SENTINEL] 哨兵 {len(rows)} 条，coverage={args.cov}")
    for r in rows:
        key = _resolve_cov_file_key(cov_files, r["file"])
        rel_disp = r["file"].lstrip("/")
        if key is None:
            msg = "NA(cov无此文件)"
            st = "NA"
            n_na += 1
            print(f"   {st:6s} {r['group']:10s} {rel_disp.rsplit('/',1)[-1]}:{r['func']}  {msg}  [{r['why'][:40]}]")
            continue
        src_path = os.path.join(repo, r["file"].lstrip("/"))
        if not os.path.exists(src_path):
            fail_details.append((r, "源码文件不存在"))
            n_fail += 1
            print(f"   FAIL   {r['group']:10s} {rel_disp.rsplit('/',1)[-1]}:{r['func']}  源码文件缺失  [{r['why'][:40]}]")
            continue
        executed = set(cov_files[key].get("executed_lines", []))
        src = open(src_path, encoding="utf-8", errors="replace").read()
        ranges = _parse_func_ranges(src)
        rng = _locate(ranges, r["func"])
        if rng is None:
            fail_details.append((r, "函数未在源码找到"))
            n_fail += 1
            print(f"   FAIL   {r['group']:10s} {rel_disp.rsplit('/',1)[-1]}:{r['func']}  函数未定位  [{r['why'][:40]}]")
            continue
        start, end = rng
        body_hits = [x for x in range(start + 1, end + 1) if x in executed]
        hit = len(body_hits) > 0
        if r["expect"] == "NA":
            st = "NA" + ("[已补]" if hit else "[缺口]")
            n_na += 1
        elif hit:
            st = "PASS"
            n_pass += 1
        else:
            st = "FAIL"
            n_fail += 1
            fail_details.append((r, f"函数体({start}-{end})零 executed 行"))
        print(f"   {st:8s} {r['group']:10s} {rel_disp.rsplit('/',1)[-1]}:{r['func']:<38s} 体命中[{','.join(map(str,body_hits[:4]))}] [{r['why'][:44]}]")

    print(f"\n[SENTINEL] PASS={n_pass} FAIL={n_fail} NA={n_na}  total={len(rows)}")
    for r, why in fail_details[:10]:
        print(f"[SENTINEL][FAIL] {r['file']} {r['func']}: {why}")
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
