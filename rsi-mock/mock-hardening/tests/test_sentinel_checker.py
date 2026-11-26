"""C1 覆盖哨兵检查器单测（#447）。

对 scripts/check_sentinel.py 用最小临时 fixture 跑子进程，断言：
  - 表头跳过（表头不入哨兵计数）
  - expect=PASS + 函数体有 executed 行 → PASS / exit 0
  - expect=PASS + 函数体零 executed 行 → FAIL / exit 1（区分度主门）
  - expect=NA → 恒不算 FAIL（covered 记[已补]，未 covered 记[缺口]）
  - 函数未定位 → FAIL（防名字漂移导致哨兵静默失守）
  - cov 缺该文件 → NA（诚实标注）
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.abspath(os.path.join(HERE, "..", "scripts", "check_sentinel.py"))

SRC = '''\
def baz():
    return 1

class Foo:
    def bar(self):
        x = 1
        return x
'''


def _make_fixture(tmp_path, *, executed_lines, expect, sentinel_extra=None, fname="x"):
    repo = tmp_path / "repo"
    file_dir = repo / f"vllm_ascend_src/vllm_ascend/fake"
    file_dir.mkdir(parents=True)
    src = (file_dir / "f.py")
    src.write_text(SRC, encoding="utf-8")

    rel = f"vllm_ascend_src/vllm_ascend/fake/f.py"
    cov_key = "/mock_910b/" + rel
    cov = {"files": {cov_key: {"executed_lines": executed_lines, "summary": {}}}}

    tsv = tmp_path / "sentinel.tsv"
    header = "\t".join(["group", "file", "func", "expect", "why"]) + "\n"
    row = "\t".join(["g", rel, "Foo.bar", expect, "why"]) + "\n"
    extra = sentinel_extra or ""
    tsv.write_text(header + row + extra, encoding="utf-8")

    covp = tmp_path / "cov.json"
    json.dump(cov, open(covp, "w"))

    return repo, covp, tsv


def _run(repo, covp, tsv):
    return subprocess.run(
        [sys.executable, SCRIPT, "--repo", str(repo), "--cov", str(covp),
         "--sentinel", str(tsv)],
        capture_output=True, text=True)


def test_header_skipped_and_pass(tmp_path):
    # bar 函数体行 = 7..9（SRC 第 7 行 def bar，8-9 体）；baz=2..3
    repo, covp, tsv = _make_fixture(tmp_path, executed_lines=[7, 8], expect="PASS")
    r = _run(repo, covp, tsv)
    assert "PASS=1" in r.stdout, r.stdout
    assert r.returncode == 0, (r.returncode, r.stdout + r.stderr)


def test_pass_without_hit_fails(tmp_path):
    # bar 体 7..9，只给 baz 的 exec 行 2 → bar 零命中 → FAIL/exit 1
    repo, covp, tsv = _make_fixture(tmp_path, executed_lines=[2], expect="PASS")
    r = _run(repo, covp, tsv)
    assert "FAIL=1" in r.stdout and "PASS=0" in r.stdout, r.stdout
    assert r.returncode == 1, (r.returncode, r.stdout)


def test_na_never_fails(tmp_path):
    # bar 体 7..9 未命中 → expect=NA → 记[缺口]但 exit 0
    repo, covp, tsv = _make_fixture(tmp_path, executed_lines=[2], expect="NA")
    r = _run(repo, covp, tsv)
    assert "NA[缺口]" in r.stdout, r.stdout
    assert r.returncode == 0, (r.returncode, r.stdout)


def test_na_covered_upgrade(tmp_path):
    repo, covp, tsv = _make_fixture(tmp_path, executed_lines=[7, 8], expect="NA")
    r = _run(repo, covp, tsv)
    assert "NA[已补]" in r.stdout, r.stdout
    assert r.returncode == 0, r.returncode


def test_missing_func_fails(tmp_path):
    extra = "\t".join(["g", "vllm_ascend_src/vllm_ascend/fake/f.py",
                       "NoSuchFunc", "PASS", "why"]) + "\n"
    repo, covp, tsv = _make_fixture(tmp_path, executed_lines=[7, 8], expect="PASS",
                                    sentinel_extra=extra)
    r = _run(repo, covp, tsv)
    assert "函数未定位" in r.stdout, r.stdout
    assert r.returncode == 1, r.returncode


def test_missing_cov_file_is_na(tmp_path):
    extra = "\t".join(["g", "vllm_ascend_src/vllm_ascend/nope.py",
                       "Foo.bar", "PASS", "why"]) + "\n"
    repo, covp, tsv = _make_fixture(tmp_path, executed_lines=[7, 8], expect="PASS",
                                    sentinel_extra=extra)
    r = _run(repo, covp, tsv)
    assert "NA(cov无此文件)" in r.stdout, r.stdout
    assert r.returncode == 0, r.returncode


def test_module_function_supported(tmp_path):
    # baz 是模块级函数；供 expect=PASS 用；exec 行=2
    tsv = tmp_path / "sentinel2.tsv"
    header = "\t".join(["group", "file", "func", "expect", "why"]) + "\n"
    row = "\t".join(["g", "vllm_ascend_src/vllm_ascend/fake/f.py",
                     "baz", "PASS", "why"]) + "\n"
    tsv.write_text(header + row, encoding="utf-8")
    repo, covp, _ = _make_fixture(tmp_path, executed_lines=[2], expect="PASS")
    r = _run(repo, covp, tsv)
    assert "PASS=1" in r.stdout and "FAIL=0" in r.stdout, r.stdout
    assert r.returncode == 0, r.returncode
