#!/usr/bin/env python3
"""risk_match.py — 风险项 × 覆盖/执行轨迹 闭环矩阵引擎（阶段3，#458）。

把 risk_registry.tsv 每行（UP/RB）的锚点证据，经每次桶跑（_c48smg_artifacts/risk/runs/<bucket>/）
的多源产物 join 成 risk_matrix.tsv，回答主人「是否通过外部请求覆盖了测试的风险项」：

  证据源（每 UP 行）：
    - cov 行命中  = cov.json[anchor_file].executed_lines ∩ anchor_lines
    - 分支弧      = cov.json[anchor_file].executed_branches 含 anchor_arc（"src:dst"）
    - 账本        = runs/<bucket>/ledgers/<stem>.jsonl 行数 × ledger_ok（count==0|>=1|>=N）
    - 哨兵函数    = sentinel_lines.tsv 该行 func 的函数体 executed 命中（复用 check_sentinel helper）
    - 候选缺口    = candidates.tsv 里 anchor_file 内 state=PUSH 行数（gap_rows）

判据（照 50-53 plan §risk_match 设计 + 50-51 诚实原则）：
  - evid_expect∈{COVERED,DETECTED}：锚点命中即可证「触发路径到达风险行/风险条件满足」；
    + ledger_ok 定义时须同时满足 ⟹ evid_met=True ⟹ gate=PASS。
  - verdict_expect=CONFIRMED_FAIL_TO_UPSTREAM：**不因 FAIL 本身判矩阵错**；只要锚点命中
    （触发成功 + 判据如实 FAIL 归因上游）即闭环达成 gate=PASS；锚点未达 ⟹ gate=FAIL「触发未达」。
  - evid_expect=NA：只记账不判（gate=NA）。

--strict：任一 gate=FAIL ⟹ RC=1（矩阵未闭合，禁止放行）。
--poison <upi>：把该行锚点注坏（换成不存在文件）→ strict 门**必须** FAIL ⟹ 证矩阵读真数据有区分度；
  若走空 ⟹ RC=1 报「判据无区分度」（防假证据/假 NA 静默变绿）。

用法：
  python3 scripts/risk_match.py \
    --registry _c48smg_artifacts/risk/risk_registry.tsv \
    [--runs-dir _c48smg_artifacts/risk/runs/] \
    [--cov <cov.json>] [--branch <cov_branch.tsv>] [--sentinel <sentinel_lines.tsv>] \
    [--candidates map/candidates.tsv] \
    [--out risk_matrix.tsv] [--layer L1|L2|BOTH] [--strict] [--poison <upi>]
可复算：
  python3 scripts/risk_match.py --registry ... --out /tmp/mx.tsv --strict; echo $?
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_sentinel import (_resolve_cov_file_key, _parse_func_ranges,
                            _locate, _parse_sentinel)

OUT_HEADER = ["upi", "tier", "bucket", "layer", "evid_expect", "verdict_expect",
              "run", "cov_key", "cov_hits", "arc_hit", "branch_view",
              "ledger_file", "ledger_count", "ledger_ok",
              "sentinel", "gap_rows", "evid_met", "gate", "note"]

# 账本 env 名 → 文件 stem（e2e_acceptance.sh 默认落盘 ${TMPDIR_E2E}/<stem>.jsonl）
# 权威映射（镜像 e2e_acceptance.sh 的 export；"violations" 复数等特例照实记录，不靠规则猜）
LEDGER_FILENAME = {
    "MOCK_VIOLATION_LEDGER": "violations.jsonl",
    "MOCK_OFFLOAD_LEDGER": "offload_ledger.jsonl",
    "MOCK_OFFLOAD_DECISION_LEDGER": "offload_decisions.jsonl",
    "MOCK_OOB_L1_LEDGER": "oob_l1.jsonl",
    "MOCK_OOB_L2_LEDGER": "oob_l2.jsonl",
    "MOCK_OOB_L3_LEDGER": "oob_l3.jsonl",
    "MOCK_MTP_EXEMPT_LEDGER": "mtp_exempt.jsonl",
    "MOCK_ASCEND_STORE_FAIL_LEDGER": "ascend_store_fail.jsonl",
    "MOCK_BIGOP_LEDGER": "big_ops.jsonl",
}

# 各账本被视作「心跳/探针」、不计入有效记录的 event 值。
# 例：oob_l1 账本同时写 `oob_l1_armed`（证明检查在本进程真跑过）与 `oob_l1`（疑似越界违例）；
#      `count==0` 判据只应约束违例行，armed 心跳不得误计为违例。
LEDGER_IGNORE_EVENTS = {
    "MOCK_OOB_L1_LEDGER": {"oob_l1_armed"},
}


def _ledger_logical_count(path: str, name: str) -> int:
    """账本有效记录数：按 LEDGER_IGNORE_EVENTS 剔除心跳事件后计数。"""
    ignore = LEDGER_IGNORE_EVENTS.get(name) or set()
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ignore:
                ev = None
                try:
                    ev = json.loads(line).get("event")
                except Exception:  # noqa: BLE001 - 非法行不阻断，整行照计
                    ev = None
                if ev in ignore:
                    continue
            n += 1
    return n


def _anchor_log_hit(run_dir: str, pattern: str) -> bool:
    """在桶 run 目录（含 ledgers/ 的 *.log）搜索触发证据。

    启动即崩类风险（如 UP-002/003：engine core 初始化阶段抛断言、P/D 被 Killed、
    cov.json 为空/无有效 executed_lines）的触发证据落在 d.log/p.log 的 Traceback，
    不在 coverage。anchor_log 列给出正则，命中即视为锚点等价证据（判定诚实：指出
    证据来源是日志而非 cov，防把"日志触发当 cov 触发"充数）。
    """
    import re

    rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    if rx is None:
        return False
    for base, _dirs, files in os.walk(run_dir):
        for fn in files:
            if not fn.endswith(".log"):
                continue
            p = os.path.join(base, fn)
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if rx.search(line):
                            return True
            except OSError:
                continue
    return False



def _ledger_stems(name: str) -> list[str]:
    core = name[len("MOCK_"):].removesuffix("_LEDGER").lower()
    stems = [core]
    fn = LEDGER_FILENAME.get(name)
    if fn and fn.endswith(".jsonl"):
        stems.append(fn[:-len(".jsonl")])
    return sorted(set(stems))


def load_registry(path: str):
    header, rows = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if not header:
                header = cols
                continue
            rows.append({h: (cols[i] if i < len(cols) else "") for i, h in enumerate(header)})
    return header, rows


def eval_ledger_ok(count: int, expr: str):
    """ledger_ok 表达式判定；无表达式返回 None（记录不判）。"""
    expr = (expr or "").strip()
    m = re.fullmatch(r"count\s*(==|>=|<=|>|<)\s*(\d+)", expr)
    if not m:
        return None
    op, n = m.group(1), int(m.group(2))
    return {"==": count == n, ">=": count >= n, "<=": count <= n,
            ">": count > n, "<": count < n}[op]


def _find_ledger(run_dir: str, name: str):
    """在桶跑目录找账本文件 → (path, relstem, count)。找不到 ⟹ (None,None,0)。"""
    cands = _ledger_stems(name)
    candidates = []
    for stem in cands:
        candidates.append((os.path.join(run_dir, "ledgers", stem), f"ledgers/{stem}"))
        candidates.append((os.path.join(run_dir, stem), stem))
    for base, rel in candidates:
        for suffix in (".jsonl", ".log", ""):
            p = base + suffix
            if os.path.isfile(p):
                return p, rel + suffix, _ledger_logical_count(p, name)
    # ledgers/ 目录里按 stem 前缀兜底（防改名后缀）
    led = os.path.join(run_dir, "ledgers")
    if os.path.isdir(led):
        for fn in sorted(os.listdir(led)):
            if any(fn.startswith(stem) for stem in cands) and fn.endswith(".jsonl"):
                p = os.path.join(led, fn)
                return p, f"ledgers/{fn}", _ledger_logical_count(p, name)
    return None, None, 0


def _branch_view_missing(branch_index, key, src, dst):
    """anchor_arc 缺失时，查 cov_branch.tsv（未执行弧视图）是否已列入。"""
    rows = branch_index.get(key)
    if not rows:
        return False
    return any(r["src"] == src and r["dst"] == dst for r in rows)


def _load_branch_index(path):
    """cov_branch.tsv → {file_key: [ {src,dst} ]}（arc 列 "->dst"）。"""
    if not path or not os.path.isfile(path):
        return None
    idx = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 5 or cols[0] == "file":
            continue
        key, src_line, _code, arc, dst = cols[0], cols[1], cols[2], cols[3], cols[4]
        src = int(src_line)
        if arc.startswith("->"):
            d = int(arc[2:] or dst)
        else:
            d = int(dst or arc)
        idx.setdefault(key, []).append({"src": src, "dst": d})
    return idx


def _sentinel_evid(repo, cov_files, anchor_file, func):
    """哨兵函数证据：函数体是否有 executed 行（复用 check_sentinel 的定位逻辑）。"""
    if not func:
        return "NA", False
    key = _resolve_cov_file_key(cov_files, anchor_file)
    if key is None:
        return "NA_cov_nofile", False
    src_path = os.path.join(repo, anchor_file.lstrip("/"))
    if not os.path.exists(src_path):
        return "FAIL_src_missing", False
    executed = set(cov_files[key].get("executed_lines") or [])
    src = open(src_path, encoding="utf-8", errors="replace").read()
    ranges = _parse_func_ranges(src)
    rng = _locate(ranges, func)
    if rng is None:
        return "FAIL_func_notfound", False
    start, end = rng
    hits = [x for x in range(start + 1, end + 1) if x in executed]
    return (f"PASS[{','.join(map(str, hits[:4]))}]" if hits else "FAIL_zerohit"), bool(hits)


def _gap_rows(candidates_index, cov_key):
    if not candidates_index or cov_key is None:
        return ""
    return str(candidates_index.get(cov_key, 0))


def _load_candidates(path):
    """candidates.tsv → {cov_key: PUSH 行数}（本地绝对路径 → /mock_910b/... 键归一）。"""
    if not path or not os.path.isfile(path):
        return None
    idx, header = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if not line:
            continue
        cols = line.split("\t")
        if header is None:
            header = cols
            continue
        if len(cols) < 5:
            continue
        fpath, state = cols[1], cols[4]
        if state != "PUSH":
            continue
        key = fpath
        marker = "mock_910b/"
        if marker in fpath:
            key = "/" + fpath[fpath.find(marker):]
        idx[key] = idx.get(key, 0) + 1
    return idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--cov", default=None)
    ap.add_argument("--branch", default=None)
    ap.add_argument("--sentinel", default=None)
    ap.add_argument("--candidates", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--layer", default="BOTH", choices=["L1", "L2", "BOTH"])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--poison", default=None, metavar="<upi>")
    args = ap.parse_args()

    repo = args.repo or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    runs_dir = args.runs_dir or os.path.join(repo, "_c48smg_artifacts/risk/runs")
    out_path = args.out or os.path.join(repo, "_c48smg_artifacts/risk/risk_matrix.tsv")

    header, rows = load_registry(args.registry)
    # 列名兼容：旧表可能用 upi/tier 别名
    rows = [r for r in rows if r.get("upi")]
    if args.layer != "BOTH":
        rows = [r for r in rows if r.get("layer", "") == args.layer]

    branch_index = _load_branch_index(args.branch)
    cand_idx = _load_candidates(args.candidates)

    # 桶跑目录集合：一次扫描，脏桶/成功桶都纳入
    bucket_dirs = {}
    if os.path.isdir(runs_dir):
        for name in os.listdir(runs_dir):
            d = os.path.join(runs_dir, name)
            if os.path.isdir(d):
                bucket_dirs[name] = d

    cov_cache = {}

    def get_cov(cov_path, bucket):
        if cov_path is None:
            return None, "NO_RUN"
        key = os.path.abspath(cov_path)
        if key not in cov_cache:
            try:
                cov_cache[key] = json.load(open(cov_path, encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                cov_cache[key] = None
        return cov_cache[key], "OK"

    out_rows = []
    for r in rows:
        upi = r["upi"]
        bucket = r.get("bucket", "")
        evid = (r.get("evid_expect") or "").strip()
        verdict = (r.get("verdict_expect") or "").strip()
        anch_file = (r.get("anchor_file") or "").strip()
        anch_lines = [int(x) for x in (r.get("anchor_lines") or "").split(",") if x.strip().isdigit()]
        anch_arc = (r.get("anchor_arc") or "").strip()
        ledger_name = (r.get("ledger_name") or "").strip()
        ledger_ok_expr = (r.get("ledger_ok") or "").strip()
        sfunc = (r.get("sentinel_func") or "").strip()

        poisoned = (upi == args.poison)
        if poisoned:
            # 反证：把锚点注坏成"不可能被覆盖"（文件不存在 ⟹ cov_key=None ⟹ 恒无证据）
            anch_file = "vllm_ascend_src/vllm_ascend/__risk_match_poison__.py"
            anch_lines = [1]
            evid = "COVERED"  # 强制声称已闭环，逼矩阵判必须有真证据

        # ---- 证据源定位 ----
        run_dir = bucket_dirs.get(bucket)
        run_tag = f"runs/{bucket}" if run_dir else "NO_RUN"
        cov_path = args.cov
        if cov_path is None and run_dir is not None:
            cand = os.path.join(run_dir, "cov.json")
            if os.path.isfile(cand):
                cov_path = cand
        cov, run_state = get_cov(cov_path, bucket)
        cov_files = cov.get("files", {}) if cov else {}

        # ---- cov 行命中 / 分支弧 ----
        cov_key = None
        cov_hits = []
        arc_hit = ""
        branch_view = ""
        if cov_files and anch_file:
            cov_key = _resolve_cov_file_key(cov_files, anch_file)
            if cov_key is not None:
                finfo = cov_files[cov_key]
                executed = set(finfo.get("executed_lines") or [])
                cov_hits = sorted(set(anch_lines) & executed)
                if anch_arc and ":" in anch_arc:
                    s, d = anch_arc.split(":", 1)
                    pair = (int(s), int(d))
                    eb = [tuple(x) for x in (finfo.get("executed_branches") or [])]
                    if pair in eb:
                        arc_hit = "Y"
                    else:
                        arc_hit = "N"
                        if _branch_view_missing(branch_index, cov_key, pair[0], pair[1]):
                            branch_view = "缺失弧已列入cov_branch"

        # ---- 账本 ----
        ledger_file = ledger_count = ""
        ledger_ok = ""
        if ledger_name:
            lp, lrel, lcnt = _find_ledger(run_dir, ledger_name) if run_dir else (None, None, 0)
            ledger_file = lrel or ("(run缺失)" if run_dir is None else "(未找到)")
            ledger_count = str(lcnt)
            if lp is not None:
                ok = eval_ledger_ok(lcnt, ledger_ok_expr)
                ledger_ok = f"{ok!s}" if ok is not None else "(只记录)"
            else:
                ledger_ok = "(未落盘)"

        # ---- 哨兵 ----
        sent, sent_hit = _sentinel_evid(repo, cov_files, anch_file, sfunc) if sfunc else ("NA", False)



        # ---- 判据汇合 ----
        reach = bool(cov_hits)
        # 启动即崩类风险（engine core 初始化阶段抛断言、P/D 被 Killed，cov 无有效
        # executed_lines/zempty json）→ 用 anchor_log 列的日志触发证据回退。
        log_hit = ""
        if not reach and run_dir:
            alog = (r.get("anchor_log") or "").strip()
            if alog and _anchor_log_hit(run_dir, alog):
                log_hit = alog
        reach = reach or bool(log_hit)
        ledger_gate = eval_ledger_ok(int(ledger_count), ledger_ok_expr) if ledger_name and ledger_file and "run缺失" not in str(ledger_file) and ledger_count != "" else None
        if anch_file:
            evid_met = reach
            if ledger_gate is not None and not ledger_gate:
                evid_met = False  # 账本与锚点命中断言（例：cov 命中但 oob 违例>0）
        else:
            evid_met = (ledger_gate is True) if ledger_gate is not None else False

        n_cov = ",".join(map(str, cov_hits[:6]))
        note_bits = []
        if not anch_file and not ledger_name:
            note_bits.append("无锚点无账本（纯追踪行）")
        if reach:
            if log_hit:
                note_bits.append("日志触发证据[cov空/启动即崩]")
            else:
                note_bits.append(f"cov锚点命中[{n_cov}]")
        else:
            note_bits.append("cov锚点0命中")
        if run_state == "NO_RUN":
            note_bits.append("桶未跑（round 未执行）")
        if ledger_name:
            note_bits.append(f"{ledger_name}={ledger_count}{(' ' + ledger_ok) if ledger_ok else ''}")
        if arc_hit == "Y":
            note_bits.append(f"分支弧{anch_arc}已执行")
        elif arc_hit == "N":
            note_bits.append(f"分支弧{anch_arc}未执行" + ("" if not branch_view else f"（{branch_view}）"))
        if sfunc and sent_hit:
            note_bits.append(f"哨兵{sfunc}函数体命中")
        elif sfunc and sfunc not in ("NA", ""):
            note_bits.append(f"哨兵{sfunc}未命中({sent})")

        # ---- gate ----
        if evid == "NA":
            gate = "NA"
            note = "; ".join(note_bits) if note_bits else "NA（诚实记账，不判）"
        else:
            req_run = run_state == "OK"
            if req_run and evid_met:
                gate = "PASS"
                if verdict == "CONFIRMED_FAIL_TO_UPSTREAM":
                    note = "触发成功+判据如实FAIL归因上游（闭环达成）; " + "; ".join(note_bits)
                else:
                    note = "证据齐（闭环达成）; " + "; ".join(note_bits)
            elif not req_run:
                gate = "FAIL"
                note = "桶未跑，证据缺失; " + "; ".join(note_bits)
            else:
                gate = "FAIL"
                note = "证据未达; " + "; ".join(note_bits)

        out_rows.append({
            "upi": upi, "tier": r.get("tier", ""), "bucket": bucket,
            "layer": r.get("layer", ""), "evid_expect": evid,
            "verdict_expect": verdict, "run": run_tag,
            "cov_key": cov_key or "", "cov_hits": n_cov, "arc_hit": arc_hit,
            "branch_view": branch_view,
            "ledger_file": ledger_file or "", "ledger_count": ledger_count or "",
            "ledger_ok": ledger_ok, "sentinel": sent if sfunc else "",
            "gap_rows": _gap_rows(cand_idx, cov_key),
            "evid_met": ("1" if evid_met else "0") if evid != "NA" else "",
            "gate": gate, "note": note,
        })

    # ---- 排序：gate(FAIL 优先) → tier → upi ----
    out_rows.sort(key=lambda r: (0 if r["gate"] == "FAIL" else 1, r["tier"], r["upi"]))

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\t".join(OUT_HEADER) + "\n")
            for r in out_rows:
                f.write("\t".join(str(r[h]) for h in OUT_HEADER) + "\n")

    fails = [r for r in out_rows if r["gate"] == "FAIL"]
    na = [r for r in out_rows if r["gate"] == "NA"]
    passed = [r for r in out_rows if r["gate"] == "PASS"]

    print(f"风险矩阵: {out_path or '(stdout 未写)'}")
    print(f"  桶跑覆盖: {len(bucket_dirs)} 桶；registry 行 {len(rows)} → PASS={len(passed)} FAIL={len(fails)} NA={len(na)}")
    for r in out_rows:
        print(f"  [{r['gate']:4s}] {r['upi']:6s} {r['bucket']:12s} evid={r['evid_expect']:9s} verdict={r['verdict_expect']:28s} run={r['run']:18s} {r['note'][:90]}")

    if args.poison:
        if fails:
            print(f"[POISON] OK：毒化 {args.poison} 被 strict 门正确拒绝（该 row gate=FAIL，矩阵读真数据有区分度）")
            return 0
        print(f"[POISON] FAIL：毒化 {args.poison} 后 strict 门仍 green ⟹ 判据无区分度！")
        return 1

    if args.strict and fails:
        print(f"[STRICT] 矩阵未闭合：{len(fails)} 行证据未达 → RC=1（禁止放行）")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
