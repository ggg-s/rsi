#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""循环 D 采集比对：CV7 两侧（P/D）结构声明 sidecar 几何/dtype 比对。

输入：`--dir` 指向 e2e KEEP 模式保留的 struct_decl 目录（含
`mock_struct_decl_<engine_id>.json`，引擎初始化 register_kv_caches 时发布）。
判据：① `len(block_lens)`（addr-group 数量 = SFA 三张量/逐 group 几何的组数）
两侧一致？② `block_size`/`num_blocks`；③ 按**层名**（`dtypes_by_name`）两侧
dtype 是否一致（C48-SMG 期望 P/D 同 UV 几何）；④ 单侧独有层名清单（MTP 等）。

用法：
  python3 scripts/glm_cv7_compare.py --dir /tmp/mock_e2e.XXX/struct_decl
"""
import argparse
import json
import os


def _load_all(dirpath):
    out = {}
    if not os.path.isdir(dirpath):
        return out
    for fn in sorted(os.listdir(dirpath)):
        if not fn.startswith("mock_struct_decl_") or not fn.endswith(".json"):
            continue
        with open(os.path.join(dirpath, fn), encoding="utf-8") as f:
            out[fn] = json.load(f)
    return out


def _fmt(dt, width=16):
    if dt is None:
        return "None".ljust(width)
    if isinstance(dt, list):
        return (",".join(str(x) for x in dt[:4]) + ("..." if len(dt) > 4 else "")).ljust(width)
    return str(dt).ljust(width)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="struct_decl 目录（KEEP 保留）")
    args = ap.parse_args()

    files = _load_all(args.dir)
    if not files:
        print(f"[cv7] 目录无 sidecar：{args.dir}（登记器未装 or 引擎未到 register_kv_caches）")
        return 2

    rows = []
    for fn, d in files.items():
        rows.append({
            "fn": fn,
            "engine_id": d.get("engine_id"),
            "block_size": d.get("block_size"),
            "num_blocks": d.get("num_blocks"),
            "n_groups": len(d.get("block_lens") or []),
            "block_lens": d.get("block_lens"),
            "dtypes_by_name": d.get("dtypes_by_name") or {},
        })
        print(f"[cv7] {fn}: engine={d.get('engine_id')} n_groups={rows[-1]['n_groups']} "
              f"bs={d.get('block_size')} nblocks={d.get('num_blocks')}")

    if len(rows) < 2:
        print("[cv7] 只有一端声明（无法双侧比对）——单侧可用但无 P-vs-D 结论")
        return 1

    # 按 n_groups 分桶：同组数才可比核心几何；跨组数 = 结构性不一致（P/D 几何不等）
    from collections import defaultdict
    by_groups = defaultdict(list)
    for r in rows:
        by_groups[r["n_groups"]].append(r)
    for g, grp in sorted(by_groups.items()):
        print(f"\n[cv7] 组数 n_groups={g} 的引擎：{', '.join(x['fn'] for x in grp)}")
        # dtype by name 跨侧对齐比对（同层名 → dtype 不一致即违例）
        names = [{n: t for n, t in x["dtypes_by_name"].items()} for x in grp]
        allnames = {}
        for m in names:
            for n in m:
                allnames[n] = allnames.get(n, set()) | {m[n]}
        mismatch = {n: sorted(v) for n, v in allnames.items() if len(v) > 1}
        if mismatch:
            print(f"  [cv7] ★同层名 dtype 不一致（{len(mismatch)} 层）：")
            for n, v in sorted(mismatch.items())[:20]:
                print(f"    {n}: {v}")
        else:
            print("  [cv7] 同层名 dtype 全部一致")
        # 侧间独有层名
        for i, m in enumerate(names):
            others = set()
            for j, m2 in enumerate(names):
                if i != j:
                    others |= set(m2)
            only = sorted(set(m) - others)
            if only:
                print(f"  [cv7] {grp[i]['fn']} 独有层名（{len(only)}）：{only[:10]}")
        # block_lens 组内一致性
        bls = [x["block_lens"] for x in grp]
        if all(b == bls[0] for b in bls):
            print(f"  [cv7] block_lens 组内一致：{bls[0]}")
        else:
            print(f"  [cv7] ★block_lens 组内不一致：{bls}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
