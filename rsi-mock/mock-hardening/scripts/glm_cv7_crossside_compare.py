#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""循环D（#430）收尾：C48-SMG 真部署两侧 CV7 声明跨侧比对。
读 p.log/d.log 里 `[struct] decl {json}` 行（json 后被日志并写污染 ⟹ 用 raw_decode
只取最大合法 JSON 对象，忽略尾随文本）。比对：
  ① block_size 两侧 ② 层名集合（P 全 8 worker 并集 vs D 全 worker 并集）
  ③ 共名 dtype 是否一致（CV7 维度④b 按层名口径）④ 单侧独有层名（P=PP 分区 /
  D=MTP 等）⑤ 每层 block_lens 组数。
"""
import collections
import json
import re
import sys

DECL = re.compile(r"\[struct\] decl (\{.*)", re.S)


def extract(path):
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = DECL.search(line)
        if not m:
            continue
        txt = m.group(1)
        try:
            obj, _ = json.JSONDecoder().raw_decode(txt)
        except Exception:
            continue
        if isinstance(obj, dict) and "dtypes_by_name" in obj:
            out.append(obj)
    return out


def side_report(decls, label):
    if not decls:
        print(f"[{label}] 无 decl 行")
        return None, None
    names = {}
    blens = {}
    bs = set()
    nb = set()
    for d in decls:
        bs.add(d.get("block_size"))
        nb.add(d.get("num_blocks"))
        for n, t in (d.get("dtypes_by_name") or {}).items():
            names.setdefault(n, set()).add(t)
        for i, bl in enumerate(d.get("block_lens") or []):
            blens.setdefault(i, tuple(bl) if isinstance(bl, list) else bl)
    n_layers = {d.get("n_layers") for d in decls}
    print(f"[{label}] {len(decls)} 份声明  n_layers∈{sorted(x for x in n_layers if x)} "
          f"block_size∈{sorted(x for x in bs if x is not None)} "
          f"num_blocks∈{sorted(x for x in nb if x is not None)}")
    print(f"[{label}] 层名 {len(names)} 个")
    return names, blens


def main() -> int:
    p = sys.argv[1] if len(sys.argv) > 1 else "/tmp/cv7d3_p.log"
    d = sys.argv[2] if len(sys.argv) > 2 else "/tmp/cv7d3_d.log"
    p_decls = extract(p)
    d_decls = extract(d)
    pn, _ = side_report(p_decls, "P")
    dn, _ = side_report(d_decls, "D")
    if not pn or not dn:
        print("两侧声明缺一，无法比对")
        return 2

    common = set(pn) & set(dn)
    p_only = sorted(set(pn) - set(dn))
    d_only = sorted(set(dn) - set(pn))
    print(f"\n共名层 {len(common)} / 仅在P {len(p_only)} / 仅在D {len(d_only)}")

    mismatch = {n: (sorted(pn[n]), sorted(dn[n])) for n in common if pn[n] != dn[n]}
    print(f"\n★共名 dtype 不一致：{len(mismatch)} 个")
    for n, (a, b) in list(mismatch.items())[:10]:
        print(f"    {n}: P={a} D={b}")
    if not mismatch:
        print("  → 共名层 dtype 全部一致（CV7 维度④b 通过）")

    if p_only:
        print(f"仅在P（PP 分区/MTP/非 D 侧）：{p_only[:8]} ... 共{len(p_only)}")
    if d_only:
        print(f"仅在D（MTP/swa_cache 等）：{d_only[:8]} ... 共{len(d_only)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
