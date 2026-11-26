#!/usr/bin/env python3
"""gen_risk_registry.py — 风险登记表 linter + RB 候选蒸筛生成（阶段0，#456）。

职责：
  1. --lint               校验 risk_registry.tsv（数据底座质量门）：
                           UP 唯一性 / tier 合法性 / anchor_file 本地存在 / anchor_lines 在源码内 /
                           ledger_name 白名单 / evid_expect/verdict_expect 合法性 / scale_mode 语法 /
                           trigger_profile ∈ e2e 档位白名单。任一 error ⟹ exit 非零。
  2. --tier2              从 map/candidates.tsv 的 PUSH 行按 R×V 分级（家族权重 × 是否关键执行链 ×
                           是否当前零覆盖）蒸筛生成 RB-xxx 候选行 → --out 或 stdout（供人工审定后并入 registry）。

  可被 pytest import（mock_packages/tests/test_risk_registry.py 静态门复用）。
用法：
  python3 scripts/gen_risk_registry.py --lint [--registry _c48smg_artifacts/risk/risk_registry.tsv]
  python3 scripts/gen_risk_registry.py --tier2 --candidates _c48smg_artifacts/map/candidates.tsv \
      --top 20 [--out /tmp/rb_rows.tsv]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# ★数据底座（registry / manifest / scene profiles）随仓分发在 `data/`：
#   它们是**基线清单**，不是某次跑的运行产物（运行产物在 _c48smg_artifacts/，
#   不入库）。`candidates.tsv` 是扫描产物，仍按运行产物对待。
DEFAULT_REGISTRY = os.path.join(REPO_ROOT, "data", "risk_registry.tsv")
DEFAULT_MANIFEST = os.path.join(REPO_ROOT, "data", "bench_manifest.tsv")
DEFAULT_SCENE_PROFILES = os.path.join(REPO_ROOT, "data", "scene_profiles.tsv")
DEFAULT_CANDIDATES = os.path.join(REPO_ROOT, "_c48smg_artifacts/map/candidates.tsv")

# 兼容旧名字（脚本/文档里还有 MOCK_ROOT 引用）
MOCK_ROOT = REPO_ROOT

# e2e_acceptance.sh 现有档位 + 阶段1 计划新增档
PROFILE_WHITELIST = {
    "regress", "defect", "offload", "nonspec", "production",
    "chunked_off", "offload_d", "plain_cr2", "layerwise",
}

LEDGER_WHITELIST = {
    "", "MOCK_VIOLATION_LEDGER", "MOCK_OFFLOAD_LEDGER", "MOCK_OFFLOAD_DECISION_LEDGER",
    "MOCK_OOB_L1_LEDGER", "MOCK_OOB_L2_LEDGER", "MOCK_OOB_L3_LEDGER",
    "MOCK_ASCEND_STORE_FAIL_LEDGER", "MOCK_BIGOP_LEDGER", "MOCK_MTP_EXEMPT_LEDGER",
    "MOCK_STORE_LEDGER", "MOCK_P4_LEDGER",
}
EVID_OK = {"COVERED", "DETECTED", "NA"}
VERDICT_OK = {"PASS", "FAIL", "CONFIRMED_FAIL_TO_UPSTREAM", "NA"}
TIER_OK = {"UP", "RB"}
SCALE_RE = re.compile(r"^(1:1|SCALE_[A-Za-z0-9_]+:.+|TOGGLE_[A-Za-z0-9_]+:[A-Za-z0-9_.:={}\", ]+)$", re.S)

# R×V 分级：家族权重（越高越该逼）+ 关键链加成
FAMILY_WEIGHT = {
    "B-except": 5,   # 宽吞异常：静默失败，mock 看不见，最高危
    "A-zip": 4,      # 本地/对端长度配对截断（UP-004/010 同族）
    "A-ptr": 4,      # 裸指针/地址算术
    "A-idx": 3,      # 嵌套索引算术
    "A-cdiv": 2,     # 除法/压缩比算术（体量大，先按关键链裁剪）
    "E-close": 1,    # 提前返回/条件关闭分支
    "": 0,
}
KEY_CHAIN_KEYWORDS = ("关键", "关键执行链", "KV", "mooncake", "connector", "block_table", "slot",
                       "offload", "store", "scheduler", "receive", "transfer", "regist")


# ---------- 数据载入 ----------

def load_tsv(path: str) -> tuple[List[str], List[Dict[str, str]]]:
    """读 # 注释 + 表头 + 行。返回 (header, rows(dict))。空行跳过。"""
    rows: List[Dict[str, str]] = []
    header: List[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if not header:
                header = cols
                continue
            d = {}
            for i, h in enumerate(header):
                d[h] = cols[i] if i < len(cols) else ""
            rows.append(d)
    return header, rows


def _real_src_roots() -> List[str]:
    """上游真源码归档可能所在的根（按优先级）。

    ★加严仓自己不存上游源码：归档属 **mock 仓的前置条件**。因此依次看
    ① `MOCK_REAL_SRC_ROOT`（显式指定）② 本仓根（两仓并列/单仓布局时有效）。
    """
    out: List[str] = []
    env = os.environ.get("MOCK_REAL_SRC_ROOT")
    if env:
        out.append(env)
    out.append(REPO_ROOT)
    return out


def resolve_local_anchor(rel: str) -> Optional[str]:
    """anchor_file（容器相对路径 vllm_src/... 或 vllm_ascend_src/...）→ 本机绝对路径。"""
    if not rel:
        return None
    if not (rel.startswith("vllm_src/") or rel.startswith("vllm_ascend_src/")):
        return None
    for root in _real_src_roots():
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return None


def split_ints(s: str) -> List[int]:
    nums = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok.isdigit():
            nums.append(int(tok))
    return nums


# ---------- lint ----------

def lint_registry(reg_path: str) -> List[str]:
    """返回错误清单（空=通过）。"""
    errs: List[str] = []
    if not os.path.isfile(reg_path):
        return [f"registry 不存在: {reg_path}"]
    header, rows = load_tsv(reg_path)
    upi_seen = set()
    for i, r in enumerate(rows, start=2):
        tag = f"行{i}"
        upi = r.get("upi", "")
        if not upi:
            errs.append(f"{tag} upi 为空")
        elif upi in upi_seen:
            errs.append(f"{tag} upi 重复: {upi}")
        upi_seen.add(upi)

        if r.get("tier", "") not in TIER_OK:
            errs.append(f"{tag}[{upi}] tier={r.get('tier')!r} 非法")
        if r.get("evid_expect", "") not in EVID_OK:
            errs.append(f"{tag}[{upi}] evid_expect={r.get('evid_expect')!r} 非法")
        if r.get("verdict_expect", "") not in VERDICT_OK:
            errs.append(f"{tag}[{upi}] verdict_expect={r.get('verdict_expect')!r} 非法")
        if r.get("ledger_name", "") not in LEDGER_WHITELIST:
            errs.append(f"{tag}[{upi}] ledger_name={r.get('ledger_name')!r} 不在白名单")
        if r.get("trigger_profile", "") not in PROFILE_WHITELIST:
            errs.append(f"{tag}[{upi}] trigger_profile={r.get('trigger_profile')!r} 不在档位白名单")
        sm = r.get("scale_mode", "")
        if sm and not SCALE_RE.match(sm):
            errs.append(f"{tag}[{upi}] scale_mode={sm!r} 语法非法（1:1|SCALE_..:..|TOGGLE_..:..）")

        af = r.get("anchor_file", "")
        if af:
            local = resolve_local_anchor(af)
            if not local:
                errs.append(f"{tag}[{upi}] anchor_file 映射不到本机文件: {af!r}")
            else:
                with open(local, encoding="utf-8", errors="replace") as f:
                    n = sum(1 for _ in f)
                for ln in split_ints(r.get("anchor_lines", "")):
                    if not (1 <= ln <= n):
                        errs.append(f"{tag}[{upi}] anchor_lines {ln} 越界（{af} 共 {n} 行）")
        elif r.get("evid_expect") in ("COVERED", "DETECTED"):
            errs.append(f"{tag}[{upi}] evid_expect={r.get('evid_expect')} 但 anchor_file 为空")
        sf = r.get("sentinel_func", "")
        if sf and af:
            local = resolve_local_anchor(af)
            if local:
                src = open(local, encoding="utf-8", errors="replace").read()
                from check_sentinel import _parse_func_ranges, _locate
                if _locate(_parse_func_ranges(src), sf) is None:
                    errs.append(f"{tag}[{upi}] sentinel_func={sf!r} 在 {af} 中定位不到")
        if not r.get("why_trace", ""):
            errs.append(f"{tag}[{upi}] why_trace 为空（触发形态必填）")
    return errs


# ---------- tier2 蒸筛 ----------

def load_candidates(path: str):
    header, rows = load_tsv(path)
    return rows


def tier2_rows(cands: List[Dict[str, str]], top: int = 20, cov_file: Optional[str] = None,
               covered_lines: Optional[set] = None) -> List[Dict[str, str]]:
    """从 PUSH 行蒸筛 RB 候选。cov_file 可选（行级已 execute 的剔除）。"""
    covered = covered_lines or set()
    scored = []
    for c in cands:
        if c.get("state", "") != "PUSH":
            continue
        family = c.get("kind", "") or c.get("family", "")
        rel = ""
        f = c.get("file", "")
        m = re.search(r"/(vllm_src/|vllm_ascend_src/)(.+)$", f)
        if m:
            rel = m.group(1) + m.group(2)
        if not rel:
            continue
        line_s = c.get("line", "")
        if not line_s.isdigit():
            continue
        line = int(line_s)
        if (rel, line) in covered:
            continue
        reason = c.get("reason", "") + c.get("role", "")
        w = FAMILY_WEIGHT.get(family, 0)
        key = 2 if any(kw in reason for kw in KEY_CHAIN_KEYWORDS) else 0
        score = w + key
        scored.append((score, family, rel, line, c))
    scored.sort(key=lambda x: -x[0])
    out = []
    for idx, (score, family, rel, line, c) in enumerate(scored[:top], start=1):
        out.append({
            "upi": f"RB-{idx:03d}",
            "tier": "RB",
            "name": f"{family} {rel}:{line}（A2 候选）",
            "category": "CAND",
            "severity": "MED" if c.get("kind") != "B-except" else "HIGH",
            "status": "待逼",
            "round": "1",
            "scale_mode": "1:1",
            "layer": "L1",
            "bucket": "c48base",
            "trigger_profile": "production",
            "trigger_envs": "",
            "anchor_file": rel,
            "anchor_lines": str(line),
            "anchor_arc": "",
            "ledger_name": "",
            "ledger_ok": "",
            "sentinel_func": "",
            "evid_expect": "COVERED",
            "verdict_expect": "PASS",
            "why_trace": f"A2 {family} 候选（score={score}）reason={c.get('reason','')[:80]}",
        })
    return out


# ---------- main ----------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lint", action="store_true", help="校验 registry + manifest")
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--tier2", action="store_true", help="从 candidates.tsv 蒸筛 RB 行")
    ap.add_argument("--candidates", default=DEFAULT_CANDIDATES)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    rc = 0
    if a.lint:
        errs = lint_registry(a.registry)
        if not os.path.isfile(a.manifest):
            errs.append(f"manifest 不存在: {a.manifest}")
        for e in errs:
            print(f"[lint][ERR] {e}")
        if errs:
            print(f"[lint] {len(errs)} 项错误 ⟹ FAIL")
            rc = 1
        else:
            print("[lint] OK")
    if a.tier2:
        if not os.path.isfile(a.candidates):
            print(f"[tier2][ERR] candidates 不存在: {a.candidates}")
            return 1
        rows = tier2_rows(load_candidates(a.candidates), top=a.top)
        lines = ["upi\ttier\tname\tcategory\tseverity\tstatus\tround\tscale_mode\tlayer\tbucket\t"
                 "trigger_profile\ttrigger_envs\tanchor_file\tanchor_lines\tanchor_arc\t"
                 "ledger_name\tledger_ok\tsentinel_func\tevid_expect\tverdict_expect\twhy_trace"]
        for r in rows:
            lines.append("\t".join(str(r[h]) for h in (
                "upi", "tier", "name", "category", "severity", "status", "round", "scale_mode", "layer",
                "bucket", "trigger_profile", "trigger_envs", "anchor_file", "anchor_lines", "anchor_arc",
                "ledger_name", "ledger_ok", "sentinel_func", "evid_expect", "verdict_expect", "why_trace")))
        text = "\n".join(lines) + "\n"
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"[tier2] {len(rows)} 组 RB 候选写 {a.out}")
        else:
            sys.stdout.write(text)
    return rc


if __name__ == "__main__":
    sys.exit(main())
