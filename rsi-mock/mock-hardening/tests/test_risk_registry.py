"""risk_registry / bench_manifest 数据底座 + risk_match 矩阵引擎 静态门（阶段4，#459）。

覆盖：
  - registry/manifest 数据质量（linter 通过的快照 + 额外一致性：非 NA 行必有证据源 / NA 行不 gate）
  - risk_match 纯函数（ledger_ok 表达式 / ledger stem 规则 / registry 解析）
  - risk_match 端到端（合成桶跑 → strict PASS / 证据缺失 RC=1 / 违例反转 RC=1 /
    poison 双槽 UP-001+UP-005 必须被拒 ⟹ 矩阵有区分度）

用法：python3 -m pytest mock_packages/tests/test_risk_registry.py -q
"""
# pylint: disable=missing-docstring
import json
import os
import subprocess
import sys

import pytest

from _paths import HARDENING_SCRIPTS as _HS, MOCK_PACKAGES as _PKGS, REPO_ROOT as _REPO

# ★risk_registry / risk_match 是**加严仓**的风险闭环工具（不是 mock 运行时的一部分），
#   所以脚本目录取加严仓；`_REPO` 仍指 mock 仓（部分用例要读 mock 侧数据）。
_SCRIPTS = str(_HS)
for _p in (_SCRIPTS, str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gen_risk_registry as grr  # noqa: E402
import risk_match as rm  # noqa: E402

REG = grr.DEFAULT_REGISTRY
MANIFEST = grr.DEFAULT_MANIFEST

# ---------- 数据底座质量门 ----------


def test_registry_header_has_expected_columns():
    header, _rows = grr.load_tsv(REG)
    required = {"upi", "tier", "name", "severity", "status", "round", "scale_mode",
                "layer", "bucket", "trigger_profile", "anchor_file", "anchor_lines",
                "ledger_name", "ledger_ok", "evid_expect", "verdict_expect", "why_trace"}
    assert required <= set(header)


def test_registry_lints_clean():
    # ★锚点校验需要**上游真源码归档**（`vllm_src/` / `vllm_ascend_src/`）——mock 仓的前置条件。
    #   缺归档 ⟹ 环境未就位，如实 skip（不是 registry 有错）。
    from _real_src_loader import real_src_available, real_src_reason

    if not real_src_available():
        pytest.skip(real_src_reason())
    assert grr.lint_registry(REG) == []


def test_registry_up_rows_nonempty_unique():
    _h, rows = grr.load_tsv(REG)
    ups = [r["upi"] for r in rows if r.get("tier") == "UP"]
    assert len(ups) >= 10
    assert len(ups) == len(set(ups))


def test_manifest_parses_and_enabled_rows_are_usable():
    header, rows = grr.load_tsv(MANIFEST)
    for h in ("name", "data_src", "data_path", "sample_size", "client",
              "criteria", "risk_targets", "enabled", "endpoint"):
        assert h in header, h
    for r in rows:
        if r.get("enabled") in ("1", "true", "yes"):
            assert r.get("data_path"), f"{r['name']} enabled 但 data_path 空"
            assert r.get("criteria"), f"{r['name']} enabled 但 criteria 空"
            assert str(r.get("sample_size", "")).isdigit(), f"{r['name']} sample_size 非法"
            assert r.get("endpoint"), f"{r['name']} enabled 但 endpoint 空"


def test_gating_rows_have_anchor_or_ledger():
    """非 NA 行必须有证据源（锚点 或 账本），不能裸声明闭环。"""
    _h, rows = grr.load_tsv(REG)
    for r in rows:
        if r.get("evid_expect") in ("COVERED", "DETECTED"):
            assert r.get("anchor_file") or r.get("ledger_name"), \
                f"{r['upi']} 无锚点也无账本却声明 evid={r['evid_expect']}"


def test_na_rows_do_not_gate():
    _h, rows = grr.load_tsv(REG)
    for r in rows:
        if r.get("evid_expect") == "NA":
            assert r.get("verdict_expect") == "NA", r["upi"]


def test_poison_slots_cover_pass_and_na_family():
    """反证双槽：COVERED 行（UP-001）+ NA 行（UP-005）都须在 registry 里存在。"""
    _h, rows = grr.load_tsv(REG)
    by_upi = {r["upi"]: r for r in rows}
    assert by_upi["UP-001"]["evid_expect"] == "COVERED"
    assert by_upi["UP-005"]["evid_expect"] == "NA"


# ---------- risk_match 纯函数 ----------


def test_eval_ledger_ok_operators():
    assert rm.eval_ledger_ok(0, "count==0") is True
    assert rm.eval_ledger_ok(1, "count==0") is False
    assert rm.eval_ledger_ok(1, "count>=1") is True
    assert rm.eval_ledger_ok(3, "count>=2") is True
    assert rm.eval_ledger_ok(1, "count>=2") is False
    assert rm.eval_ledger_ok(5, "count>3") is True
    assert rm.eval_ledger_ok(2, "count<3") is True
    assert rm.eval_ledger_ok(0, "") is None  # 无表达式 → 仅记录不判


def test_ledger_stems_rule():
    assert rm._ledger_stems("MOCK_OOB_L1_LEDGER") == ["oob_l1"]
    assert rm._ledger_stems("MOCK_MTP_EXEMPT_LEDGER") == ["mtp_exempt"]
    # 权威映射：规则推导单数 violation + 实际落盘复数 violations（e2e_acceptance.sh）
    assert set(rm._ledger_stems("MOCK_VIOLATION_LEDGER")) == {"violation", "violations"}
    assert "ascend_store_fail" in rm._ledger_stems("MOCK_ASCEND_STORE_FAIL_LEDGER")
    assert "offload_ledger" in rm._ledger_stems("MOCK_OFFLOAD_LEDGER")


def test_load_registry_skips_comments_and_keeps_rows():
    header, rows = rm.load_registry(REG)
    assert header and rows
    assert all(r.get("upi") for r in rows)


# ---------- risk_match 端到端（合成桶跑）----------


def _build_synthetic_runs(root):
    """构造一次"全闭合"合成 round-1：六桶，全部 gating 锚点命中 + 账本满足。"""
    M = "/mock_910b/vllm_ascend_src/vllm_ascend"
    HYB = f"{M}/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py"
    PLN = f"{M}/distributed/kv_transfer/kv_p2p/mooncake_connector.py"
    LW = f"{M}/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py"
    BT = f"{M}/worker/block_table.py"
    TE = f"{M}/distributed/kv_transfer/utils/mooncake_transfer_engine.py"
    MR = f"{M}/worker/model_runner_v1.py"

    runs = root / "runs"

    def mk(bucket, files, ledgers=None):
        d = runs / bucket
        (d / "ledgers").mkdir(parents=True)
        cov = {"files": {k: {"executed_lines": v, "executed_branches": [],
                             "missing_lines": []} for k, v in files.items()}}
        (d / "cov.json").write_text(json.dumps(cov), encoding="utf-8")
        for stem, n in (ledgers or {}).items():
            (d / "ledgers" / stem).write_text(
                "".join('{"i":%d}\n' % i for i in range(n)), encoding="utf-8")

    mk("c48base", {BT: [47, 13], TE: [32, 38]},
       {"oob_l1.jsonl": 0, "violations.jsonl": 0})
    # UP-004 锚点已随 registry 修正为 plain 版 :933（c48smg 内层=MooncakeConnectorV1，
    # hybrid 在 c48smg 形态不加载）⟹ 合成数据须含 933 才构成"锚点命中"闭环
    mk("c48-mtp", {PLN: [909, 911, 933]},
       {"mtp_exempt.jsonl": 1})
    mk("plain-cr2", {PLN: [2604]})
    mk("layerwise", {LW: [1346, 100]})  # layerwise 启动即抛：真实 assert 行=1346（曾误标 1339）命中 ⟹ 触发成功
    mk("chunked-off", {MR: [2889]})
    mk("offload", {}, {"offload_ledger.jsonl": 0})
    return runs


def _run_matrix(runs, tmp_out, extra=()):
    cmd = [sys.executable, os.path.join(_SCRIPTS, "risk_match.py"),
           "--registry", REG, "--runs-dir", str(runs),
           "--out", str(tmp_out)] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True)


def test_strict_passes_when_all_closed(tmp_path):
    runs = _build_synthetic_runs(tmp_path)
    p = _run_matrix(runs, tmp_path / "mx.tsv", ["--strict"])
    assert p.returncode == 0, (p.stdout, p.stderr, p.returncode)


def test_strict_rejects_when_no_run(tmp_path):
    """桶未跑 ⟹ strict 必须拒（矩阵未闭合）。"""
    p = _run_matrix(tmp_path / "no_runs", tmp_path / "mx.tsv", ["--strict"])
    assert p.returncode == 1, p.stdout


def test_ledger_violation_rejects(tmp_path):
    """oob 违例账本 1 行 ⟹ UP-001 ledger_ok=False ⟹ strict 拒。"""
    runs = _build_synthetic_runs(tmp_path)
    (runs / "c48base" / "ledgers" / "oob_l1.jsonl").write_text('{"v":1}\n', encoding="utf-8")
    p = _run_matrix(runs, tmp_path / "mx.tsv", ["--strict"])
    assert p.returncode == 1, p.stdout


@pytest.mark.parametrize("upi", ["UP-001", "UP-005"])
def test_poison_is_rejected(tmp_path, upi):
    """毒化必须被 strict 门拒绝 ⟹ 返回 0 = 有区分度（防假证据/假 NA 静默变绿）。"""
    runs = _build_synthetic_runs(tmp_path)
    p = _run_matrix(runs, tmp_path / "mx.tsv", ["--poison", upi])
    assert p.returncode == 0, (upi, p.stdout, p.stderr)


def test_matrix_output_columns(tmp_path):
    runs = _build_synthetic_runs(tmp_path)
    out = tmp_path / "mx.tsv"
    p = _run_matrix(runs, out)
    assert p.returncode == 0, p.stdout
    header = out.read_text(encoding="utf-8").split("\n")[0].split("\t")
    for col in ("upi", "tier", "bucket", "evid_expect", "verdict_expect", "run",
                "cov_hits", "ledger_count", "sentinel", "gap_rows", "evid_met", "gate", "note"):
        assert col in header, col
