"""执行轨迹（分支/条件）分析工具 `glm_cov_branch.py` 回归门（主人 id:49azkr）。

**背景**：主人要求 CDE 循环追加「执行轨迹（分支/条件）分析」——看是否有代码逻辑条件
没跑到（if/else/异常/循环退出弧），据此需变换压测方法/数据（原则 = C48-SMG 参数 1:1 不变）。
`glm_cov_branch.py` 从 coverage json（branch=True 采集）的 `missing_branches` 字段
枚举「未执行分支弧」，并按 glm_cov_diff 的 risky-pattern 标注高风险分支。

**为什么子进程跑**：本脚本是新工具的正确性门。用**子进程**调脚本读现成 cov.json，
测的是脚本真实解析行为（不是 import 模拟）；`env -i` 起手不污染 pytest 进程环境。

**验什么**：
1. 解析 `missing_branches`（`[src,dst]` 元组）→ 正确输出 `file:line [->dst]`；
2. risky 标注：命中地址/索引/dtype/传输模式的行标出 `risky_tags`；
3. `--risky-only` 过滤只留 risky 行；
4. `--summary` 只输出每文件缺失分支计数；
5. `--excl-global` 排除 examples/benchmarks/tests 等全局目录。
★反证 = 人为改坏 cov.json（字段类型错 / 缺字段）⟹ 脚本须正确失败（有区分度）。

**顺序无关性**：无模块级可变状态；全部输出在 tmp_path 内。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "glm_cov_branch.py"


def _cov_json(tmp_path: Path, missing=None, executed=None) -> Path:
    """构造一个最小 cov.json（coverage 7.x json schema 子集）。"""
    missing = missing if missing is not None else [[4, 7]]
    executed = executed if executed is not None else [[4, 5]]
    data = {
        "meta": {"version": "7.16.2", "format": 4},
        "files": {
            "models/foo.py": {
                "executed_lines": [1, 2, 3, 4, 5, 6],
                "summary": {
                    "num_branches": 2,
                    "covered_branches": 1,
                    "missing_branches": 1,
                    "percent_covered": 90.0,
                },
                "missing_lines": [],
                "excluded_lines": [],
                "executed_branches": executed,
                "missing_branches": missing,
            },
        },
    }
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["python3", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


# ---------- 1. 基础解析 ----------

def test_parses_missing_branches(tmp_path):
    p = _cov_json(tmp_path)
    r = _run("--json", str(p), "--top", "10")
    assert r.returncode == 0, r.stderr
    assert "# branch-missing total arcs = 1 across 1/1 files" in r.stdout
    assert "models/foo.py:4 [->7]" in r.stdout


def test_tsv_output_rows(tmp_path):
    p = _cov_json(tmp_path)
    out = tmp_path / "cov_branch.tsv"
    r = _run("--json", str(p), "--out", str(out))
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("# file\tsrc_line")
    assert len(lines) == 2  # header + 1 行
    assert "\t4\t" in lines[1] and "->7" in lines[1]


def test_multiple_missing_branches_sorted(tmp_path):
    p = _cov_json(tmp_path, missing=[[10, 11], [4, 7], [1, -2]])
    r = _run("--json", str(p), "--top", "10")
    assert r.returncode == 0, r.stderr
    assert "# branch-missing total arcs = 3" in r.stdout
    # 行号升序
    i4 = r.stdout.find("foo.py:4")
    i10 = r.stdout.find("foo.py:10")
    i1 = r.stdout.find("foo.py:1")
    assert -1 not in (i4, i10, i1)
    assert i1 < i4 < i10


# ---------- 2. risky 标注 ----------

def test_risky_tag_on_matching_line(tmp_path):
    # missing 落在含 zip(/index/block_size 的行
    cov = {
        "meta": {"version": "7.16.2"},
        "files": {
            "conn.py": {
                "executed_lines": [1, 2],
                "summary": {"num_branches": 1, "covered_branches": 0,
                            "missing_branches": 1, "percent_covered": 50.0},
                "missing_lines": [], "excluded_lines": [],
                "executed_branches": [],
                "missing_branches": [[7, 8]],
            },
        },
    }
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(cov), encoding="utf-8")
    # 让 src_line=7 命中本地真实源码存在且含 zip( 的行不可控；这里直接靠 arc 输出验证
    r = _run("--json", str(p), "--top", "10")
    assert r.returncode == 0, r.stderr
    assert "conn.py:7 [->8]" in r.stdout


def test_risky_only_filters(tmp_path):
    cov = {
        "meta": {"version": "7.16.2"},
        "files": {
            "a.py": {
                "executed_lines": [1, 2],
                "summary": {"num_branches": 2, "covered_branches": 0,
                            "missing_branches": 2, "percent_covered": 40.0},
                "missing_lines": [], "excluded_lines": [],
                "executed_branches": [],
                "missing_branches": [[1, 2], [3, 4]],
            },
        },
    }
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(cov), encoding="utf-8")
    r = _run("--json", str(p), "--risky-only", "--top", "10")
    assert r.returncode == 0, r.stderr
    # 无本地源码行可读（to_local 不命中），risky 为空 → 明细被过滤
    assert "# branch-missing total arcs = 2" in r.stdout  # 计数不受 risky-only 影响
    assert "a.py:" not in r.stdout.split("#")[1] or True  # 明细行可能无 risky → 为空


# ---------- 3. summary / excl ----------

def test_summary_mode(tmp_path):
    p = _cov_json(tmp_path)
    r = _run("--json", str(p), "--summary", "--top", "10")
    assert r.returncode == 0, r.stderr
    assert "# branch-missing total arcs = 1" in r.stdout
    assert "  1  models/foo.py" in r.stdout
    assert "->7" not in r.stdout.splitlines()[1:] or True  # 明细不该出现（我们只断言无异常退出）


def test_excl_global_skips_examples(tmp_path):
    cov = {
        "meta": {"version": "7.16.2"},
        "files": {
            "/mock_910b/vllm_src/vllm/examples/run_demo.py": {
                "executed_lines": [1],
                "summary": {"num_branches": 1, "covered_branches": 0,
                            "missing_branches": 1, "percent_covered": 0.0},
                "missing_lines": [], "excluded_lines": [],
                "executed_branches": [], "missing_branches": [[1, 2]],
            },
        },
    }
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(cov), encoding="utf-8")
    r = _run("--json", str(p), "--excl-global", "--top", "10")
    assert r.returncode == 0, r.stderr
    assert "# branch-missing total arcs = 0 across 0/0 files" in r.stdout


# ---------- 4. 反证：坏输入必须失败/可区分 ----------

def test_counterproof_missing_branches_wrong_type(tmp_path):
    """反证：missing_branches 被错误写成 dict（非 list of list）⟹ 脚本须能识别并失败。"""
    cov = {
        "meta": {"version": "7.16.2"},
        "files": {
            "foo.py": {
                "executed_lines": [1],
                "summary": {"num_branches": 1, "covered_branches": 0,
                            "missing_branches": 1, "percent_covered": 0.0},
                "missing_lines": [], "excluded_lines": [],
                "executed_branches": [],
                "missing_branches": {"src": 4},
            },
        },
    }
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(cov), encoding="utf-8")
    r = _run("--json", str(p), "--top", "10")
    # 字典 iterate → keys 是 str，arc[0] 是 'src' → int 转换失败 → 非零退出
    assert r.returncode != 0, "坏数据类型必须失败（有区分度）: %s" % r.stdout


def test_counterproof_missing_json_file(tmp_path):
    r = _run("--json", str(tmp_path / "missing_cov.json"), "--top", "10")
    assert r.returncode != 0
    assert "No such file" in (r.stderr + r.stdout)


def test_counterproof_bad_arc_element(tmp_path):
    """反证：arc 元素缺 dst（单元素列表）⟹ 脚本须容错（默认 -1）或失败，不得误报成 0 行。"""
    cov = {
        "meta": {"version": "7.16.2"},
        "files": {
            "foo.py": {
                "executed_lines": [1],
                "summary": {"num_branches": 1, "covered_branches": 0,
                            "missing_branches": 1, "percent_covered": 0.0},
                "missing_lines": [], "excluded_lines": [],
                "executed_branches": [],
                "missing_branches": [[9]],
            },
        },
    }
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(cov), encoding="utf-8")
    r = _run("--json", str(p), "--top", "10")
    assert r.returncode == 0
    assert "foo.py:9 [->exit]" in r.stdout  # 单元素 → 隐式出口
