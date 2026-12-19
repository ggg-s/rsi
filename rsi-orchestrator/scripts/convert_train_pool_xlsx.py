#!/usr/bin/env python3
"""Convert 训练大池-考题.xlsx + 训练大池-参考答案.xlsx into RSI outer_loop / pr_diff_eval suite JSON files."""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

REPO_MAP = {
    "vllm-project/vllm": "vllm",
    "vllm-project/vllm-ascend": "vllm-ascend",
    "sgl-project/sglang": "sglang",
    "vllm": "vllm",
    "vllm-ascend": "vllm-ascend",
    "sglang": "sglang",
}

_FILE_PATH_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:py|cu|cuh|cpp|cc|cxx|h|hpp|c|rs|go|sh|yaml|yml|json|toml))")


def _col_idx(cell_ref: str) -> int:
    m = re.match(r"([A-Z]+)", cell_ref)
    if not m:
        return 0
    n = 0
    for ch in m.group(1):
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def read_xlsx_dicts(path: Path, *, header_row_idx: int = 2) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", NS):
                shared.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = {
            e.attrib["Id"]: e.attrib["Target"].lstrip("/")
            for e in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        }
        sh = wb.findall(".//m:sheet", NS)[0]
        rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = rels[rid]
        if not target.startswith("xl/"):
            target = "xl/" + target
        rows: list[list[str]] = []
        for row_el in ET.fromstring(zf.read(target)).findall(".//m:sheetData/m:row", NS):
            vals: dict[int, str] = {}
            max_c = -1
            for c in row_el.findall("m:c", NS):
                idx = _col_idx(c.attrib.get("r", "A1"))
                max_c = max(max_c, idx)
                tp = c.attrib.get("t")
                v_el = c.find("m:v", NS)
                is_el = c.find("m:is", NS)
                if tp == "s" and v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)]
                elif tp == "inlineStr" and is_el is not None:
                    val = "".join(
                        x.text or ""
                        for x in is_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                else:
                    val = ""
                vals[idx] = val
            if max_c >= 0:
                row = [vals.get(i, "").strip() for i in range(max_c + 1)]
                if any(row):
                    rows.append(row)
        header = rows[header_row_idx]
        return [{header[i]: (r[i] if i < len(r) else "") for i in range(len(header))} for r in rows[header_row_idx + 1 :]]


def _extract_target_file(row: dict[str, str]) -> str:
    for col in ("引入代码位置", "修复代码位置"):
        raw = row.get(col, "")
        m = _FILE_PATH_RE.search(raw)
        if m:
            return m.group(1).lstrip("./")
    return ""


def _infer_failure_mode(row: dict[str, str]) -> str:
    if row.get("有“卡”表现") == "是":
        return "HANG_DEADLOCK"
    if row.get("技术大类") == "缓存、显存与资源生命周期" and row.get("有“崩溃”表现") != "是" and row.get("有“错”表现") != "是":
        return "MEM_OR_RESOURCE_LEAK"
    if row.get("有“崩溃”表现") == "是":
        return "CRASH"
    if row.get("有“错”表现") == "是":
        return "SILENT_WRONG_OUTPUT"
    if row.get("有“慢”表现") == "是":
        return "PERF_DEGRADATION"
    return "CONTRACT_VIOLATION"


def _parse_pr_num(raw: str) -> int | None:
    m = re.search(r"(\d+)", raw or "")
    return int(m.group(1)) if m else None


def _build_defect_entry(a: dict[str, str]) -> dict:
    causal = [x for x in (a.get("问题机制"), a.get("根因与影响")) if x]
    return {
        "source_id": a.get("题源 ID", ""),
        "severity": a.get("严重级别", ""),
        "category": a.get("技术大类", ""),
        "discovery_difficulty": a.get("缺陷发现难度", ""),
        "repro_difficulty": a.get("重现难度", ""),
        "target_file": _extract_target_file(a),
        "intro_location": a.get("引入代码位置", ""),
        "fix_location": a.get("修复代码位置", ""),
        "fix_sha": a.get("后续修复提交 SHA", ""),
        "fix_pr": a.get("后续修复 PR", ""),
        "trigger_condition": a.get("出现问题的条件", ""),
        "mechanism": a.get("问题机制", ""),
        "root_cause_and_impact": a.get("根因与影响", ""),
        "fix_approach": a.get("修复方式", ""),
        "causal_chain": causal,
        "sandbox_verdict": a.get("沙箱复核判断", ""),
        "sandbox_path": a.get("沙箱验证路径", ""),
        "deepseek_tier": a.get("DeepSeek 分档（本条缺陷）", ""),
    }


def build_suite(
    questions: dict[str, dict[str, str]],
    answers: list[dict[str, str]],
    *,
    name: str,
    prefix: str,
    source_desc: str,
) -> dict:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    order: list[str] = []
    for a in answers:
        qid = a["题号"]
        if qid not in grouped:
            order.append(qid)
        grouped[qid].append(a)

    cases: list[dict] = []
    by_repo = Counter()
    by_fm = Counter()

    for idx, qid in enumerate(order, start=1):
        rows = grouped[qid]
        # Prefer the row marked as 本题本轮主选记录 if present, else first row
        primary = next((r for r in rows if r.get("本题本轮主选记录") in ("是", "主选", "1", "true", "True")), rows[0])
        q = questions.get(qid, {})
        repo_raw = q.get("仓库") or primary.get("引入 PR 仓库") or ""
        repo = REPO_MAP.get(repo_raw.strip(), repo_raw.strip())
        intro_sha = primary.get("原始合入提交 SHA") or q.get("PR 提交（可核时）") or ""
        if not re.fullmatch(r"[0-9a-f]{40}", intro_sha):
            continue
        base_sha = f"{intro_sha}~1"
        fix_sha = primary.get("后续修复提交 SHA") or ""
        target_file = _extract_target_file(primary)
        fm = _infer_failure_mode(primary)
        all_defects = [_build_defect_entry(r) for r in rows]
        target_files = list(dict.fromkeys(d["target_file"] for d in all_defects if d["target_file"]))
        pr_num = _parse_pr_num(q.get("原始 PR") or primary.get("原始功能或优化 PR") or "")

        case = {
            "id": f"{prefix}-{idx:03d}",
            "question_id": qid,
            "source_id": primary.get("题源 ID", ""),
            "pool_group": primary.get("同池组（考务）", ""),
            "exposure_status": primary.get("组内曝光状态", ""),
            "batch": primary.get("批次", ""),
            "repo": repo,
            "label": "positive",
            "failure_mode": fm,
            "severity": primary.get("严重级别", ""),
            "category": primary.get("技术大类", ""),
            "target_file": target_file,
            "target_files": target_files,
            "intro_sha": intro_sha,
            "base_sha": base_sha,
            "intro_pr_number": pr_num,
            "intro_subject": primary.get("原始功能或优化 PR") or f"PR #{pr_num}" if pr_num else qid,
            "fix_sha": fix_sha,
            "fix_subject": primary.get("后续修复 PR", ""),
            "sandbox_verdict": primary.get("沙箱复核判断", ""),
            "sandbox_path": primary.get("沙箱验证路径", ""),
            "deepseek_related": primary.get("是否与 DeepSeek 相关", ""),
            "deepseek_tier": primary.get("DeepSeek 分档（本条缺陷）", ""),
            "defect_count": len(all_defects),
            "ground_truth": {
                "verdict": "REAL_BUG",
                "trigger_condition": primary.get("出现问题的条件", ""),
                "causal_chain": [x for x in (primary.get("问题机制"), primary.get("根因与影响")) if x],
                "violated_invariant": primary.get("修复方式") or primary.get("问题机制", ""),
                "intro_location": primary.get("引入代码位置", ""),
                "fix_location": primary.get("修复代码位置", ""),
                "all_defects": all_defects,
            },
        }
        cases.append(case)
        by_repo[repo] += 1
        by_fm[fm] += 1

    return {
        "name": name,
        "source": source_desc,
        "total": len(cases),
        "positives": len(cases),
        "negatives": 0,
        "total_defects": sum(c["defect_count"] for c in cases),
        "by_repo": dict(by_repo),
        "by_failure_mode": dict(by_fm),
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert 训练大池 Excel sheets to RSI PR-Diff suite JSON files")
    parser.add_argument("--questions-xlsx", type=Path, required=True)
    parser.add_argument("--answers-xlsx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    q_rows = read_xlsx_dicts(args.questions_xlsx, header_row_idx=2)
    a_rows = read_xlsx_dicts(args.answers_xlsx, header_row_idx=2)
    questions = {r["题号"]: r for r in q_rows}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    src = str(args.answers_xlsx.name)

    suites = [
        (
            "train_pool_batch1_suite.json",
            build_suite(
                questions,
                [a for a in a_rows if a.get("批次") == "本轮第一批"],
                name="train_pool_v1_batch1",
                prefix="TPB1",
                source_desc=src,
            ),
        ),
        (
            "train_pool_deepseek_suite.json",
            build_suite(
                questions,
                [a for a in a_rows if a.get("是否与 DeepSeek 相关") == "是"],
                name="train_pool_v1_deepseek",
                prefix="TPDS",
                source_desc=src,
            ),
        ),
        (
            "train_pool_full_suite.json",
            build_suite(
                questions,
                a_rows,
                name="train_pool_v1_full",
                prefix="TPFULL",
                source_desc=src,
            ),
        ),
    ]

    for fname, payload in suites:
        out_p = args.out_dir / fname
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"{fname}: cases={payload['total']}, defects={payload['total_defects']}, "
            f"by_repo={payload['by_repo']}, by_failure_mode={payload['by_failure_mode']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
