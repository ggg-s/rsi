#!/usr/bin/env python3
"""B-B2（#444）回灌：把 C48-SMG production 首采 cov 并入 up009_c_cov.json（T3 覆盖哨兵）。

合并模式（默认）：
  输入：
    - _c48smg_artifacts/coverage/up009_c_cov.json（旧）
    - 新：B2_NEW_COV（默认 _c48smg_artifacts/coverage/v023_b2_production_cov.json）
  输出：up009_c_cov.json（并 executed_lines，branch 桶保留旧值）+ .pre_b2.json 备份 + .gz
    并备份 candidates.pre_b2.tsv（PUSH→COVERED 翻转对比基准）。

--flip 模式：读 candidates.pre_b2.tsv（合并前 PUSH 基准）与重跑后的 candidates.tsv，
  输出 PUSH→COVERED 翻转清单（B2 逼真新覆盖到的关键行）。
"""
import gzip
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "_c48smg_artifacts", "coverage")
OLD = os.path.join(ART, "up009_c_cov.json")
NEW = os.environ.get("B2_NEW_COV", os.path.join(ART, "v023_b2_production_cov.json"))
BACKUP = os.path.join(ART, "up009_c_cov.pre_b2.json")
GZ = os.path.join(ART, "up009_c_cov.json.gz")
CAND = os.path.join(HERE, "..", "_c48smg_artifacts", "map", "candidates.tsv")
PRE_CAND = os.path.join(HERE, "..", "_c48smg_artifacts", "map", "candidates.pre_b2.tsv")


def read_cand(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 6:
                # (file, line) -> (state, role, fam)
                rows[(p[1], p[2])] = (p[4], p[5], p[0])
    return rows


# ---- --flip：翻转对比（不触碰 cov 合并）----
if "--flip" in sys.argv:
    if not os.path.exists(PRE_CAND):
        print("FATAL: 无 pre_b2 candidates（需先以合并模式运行一次生成基准）")
        sys.exit(2)
    pre = read_cand(PRE_CAND)
    now = read_cand(CAND)
    if not now:
        print("FATAL: candidates.tsv 为空或不存在（需先重跑 build_candidates.py）")
        sys.exit(2)
    flips = []
    for key, (p_state, p_role, p_fam) in pre.items():
        if p_state != "PUSH":
            continue
        n_state, n_role, n_fam = now.get(key, ("LEGACY_LOST", "", ""))
        if n_state == "COVERED":
            flips.append((key[0], key[1], p_fam, p_role, n_role))
    from collections import Counter
    print("===== 翻转统计（PUSH→COVERED）=====")
    print(f"翻转行总数: {len(flips)}")
    print("按家族:", dict(Counter(f for _, _, f, _, _ in flips)))
    print("按旧角色:", dict(Counter(r for _, _, _, r, _ in flips)))
    for fpath, line, fam, role, nrole in sorted(flips):
        print(f"  FLIP {fam} {role}→{nrole} {fpath}:{line}")
    print(f"===== 翻转清单完（{len(flips)}）=====")
    sys.exit(0)

# ---- 合并模式 ----
if not os.path.exists(OLD):
    print(f"FATAL: 旧 cov 不存在 {OLD}"); sys.exit(2)
if not os.path.exists(NEW):
    print(f"FATAL: 新 cov 不存在 {NEW}（等容器 cov_run_profile_glm.sh production 产出后 scp 落位）"); sys.exit(2)

# 先备份合并前 candidates 作翻转基准（仅首次）
if not os.path.exists(PRE_CAND) and os.path.exists(CAND):
    shutil.copyfile(CAND, PRE_CAND)
    print(f"已备份合并前 candidates → {PRE_CAND}")

old = json.load(open(OLD))
new = json.load(open(NEW))
old_files = old.get("files", {})
new_files = new.get("files", {})

n_new_exec_rows = 0
n_files_gained_exec = 0
for path, ninfo in new_files.items():
    n_exec = set(ninfo.get("executed_lines", []) or [])
    if not n_exec:
        continue
    oinfo = old_files.get(path)
    if oinfo is None:
        # 新增文件：整份并入（executed/missing 照抄新）
        old_files[path] = {
            "executed_lines": sorted(n_exec),
            "missing_lines": ninfo.get("missing_lines", []),
        }
        n_new_exec_rows += len(n_exec)
        n_files_gained_exec += 1
        continue
    old_exec = set(oinfo.get("executed_lines", []) or [])
    old_miss = set(oinfo.get("missing_lines", []) or [])
    merged_exec = old_exec | n_exec
    added = merged_exec - old_exec
    if added:
        oinfo["executed_lines"] = sorted(merged_exec)
        oinfo["missing_lines"] = sorted(old_miss - merged_exec)
        n_new_exec_rows += len(added)
        n_files_gained_exec += 1

# 备份 + 写回 + 压缩
shutil.copyfile(OLD, BACKUP)
with open(OLD, "w") as f:
    json.dump(old, f, ensure_ascii=False)
with open(GZ, "wb") as f:
    f.write(gzip.compress(open(OLD, "rb").read(), 5))

print(f"旧 cov files={len(old_files)}（新 files 并入后总数）")
print(f"新增 exec 行: {n_new_exec_rows}（跨 {n_files_gained_exec} 文件）")
print(f"已备份旧版 → {BACKUP}\n已写回 → {OLD}\n已压缩 → {GZ}")
