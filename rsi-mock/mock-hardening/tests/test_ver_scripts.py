"""多版本兼容 · 脚本静态门（层 D）—— `ver_switch.sh` + `ver_acceptance.sh`。

**背景（主人 2026-10-13）**：主人裁定「**版本无关的单套 mock + 双版本验证门**」
（id:678ksq），即不 dw 版本分分支、一套 mock 靠既有结构性抗升级机制接住多版本；
版本差异只体现在"切换源码基线"。本文件是对该机制**脚本层**的静态回归门。

★**本机可跑**（不需容器/vllm）：只做脚本语法 / 数据一致性 / dry-run 计划校验。

**验什么（对齐层 A/B 的设计契约）**：

1. **层 A `ver_switch.sh`**
   - 语法有效（`bash -n`）；
   - `VERSIONS` 可解析且非空；
   - 每个版本都有一个 `SNAP_<ver>` 定义（数据驱动，加版本只追加一行）；
   - 含双向切换所需的子命令（`--list` / `--snapshot`）；
   - ★**v030 的 ascend 快照源必须指向完整 tar**（`LOCAL_V030_ASCEND` 不得是已知
     的 partial tar `/tmp/v030_ascend_src.tgz`）——这是"曾致 v030 切换假 NA"的坑的回归门。
2. **层 B `ver_acceptance.sh`**
   - 语法有效；
   - **从 `ver_switch.sh` 读 `VERSIONS`**（单一数据源，不得各写一份）；
   - 默认档位 = **全三档** `regress offload production`（主人裁定）；
   - `--dry-run` 计划 = 版本 × 档位的**笛卡尔积**；
   - ★**E2E 在容器内跑**（脚本含 `docker exec` + 容器内 runner；不得在宿主直跑
      `e2e_acceptance.sh`——曾因宿主跑致 P/D 秒退）；
   - ★结果**走 scp 从 199 拉回**（不是读本机 `/home/mock_910b`——那是 199 的路径）。

★**为什么用子进程跑脚本**：验的是 **shell 脚本行为**（bash 解析 / dry-run），
不是"我 import 后模拟的行为"。脚本调用都在**干净子进程**（`env -i` 起手）
⟹ 不污染 pytest 进程 `os.environ`（conftest env 快照机制不必管本文件）。

★**顺序无关性**（本仓铁律）：无模块级可变状态、不依赖执行顺序（已双向验证）。
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

# ── 路径锚定（★绝对路径，不依赖 cwd）──
# ★版本切换/验收脚本属**加严仓**（跨版本对齐是验证能力，不是 mock 运行时）。
from _paths import HARDENING_ROOT as _REPO_ROOT, HARDENING_SCRIPTS as _SCRIPTS  # noqa: E402
_VER_SWITCH = _SCRIPTS / "ver_switch.sh"
_VER_ACC = _SCRIPTS / "ver_acceptance.sh"


def _run_bash(script: Path, *args: str, env: dict[str, str] | None = None,
              timeout: int = 60) -> subprocess.CompletedProcess:
    """干净子进程跑 bash 脚本（`env -i` 起手，只传必要 env）。"""
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/root"),
    }
    if env:
        base_env.update(env)
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True, text=True, timeout=timeout, env=base_env,
        cwd=str(_REPO_ROOT),
    )


def _read_version_list(script: Path) -> str:
    """从脚本里解析 `VERSIONS="..."` 的原始值。"""
    txt = script.read_text()
    m = re.search(r'^VERSIONS="?([^"\n]*)"?', txt, re.MULTILINE)
    assert m, f"{script.name} 无 VERSIONS 定义"
    return m.group(1).strip()


# ============================================================
# 层 A：ver_switch.sh
# ============================================================

def test_ver_switch_syntax_ok():
    r = subprocess.run(["bash", "-n", str(_VER_SWITCH)], capture_output=True, text=True)
    assert r.returncode == 0, f"ver_switch.sh 语法错误:\n{r.stderr}"


def test_ver_switch_versions_parseable_and_nonempty():
    v = _read_version_list(_VER_SWITCH)
    assert v, "VERSIONS 为空"
    assert "v023" in v and "v030" in v, f"VERSIONS 应含 v023 v030，实际：{v!r}"


def test_ver_switch_each_version_has_snapshot_var():
    """数据驱动契约：每个登记版本都有一个 `SNAP_<ver>`（加版本只追加一行）。"""
    txt = _VER_SWITCH.read_text()
    for ver in _read_version_list(_VER_SWITCH).split():
        assert f'SNAP_{ver}=' in txt, f"缺 SNAP_{ver} 定义（{ver} 无法切换）"


def test_ver_switch_has_list_and_snapshot_subcommands():
    """层 A 必须能 `--list`（看当前版本）与 `--snapshot`（纳管当前基线）。"""
    txt = _VER_SWITCH.read_text()
    assert "--list" in txt, "ver_switch.sh 缺 --list 子命令"
    assert "--snapshot" in txt, "ver_switch.sh 缺 --snapshot 子命令"
    # 版本戳文件（探测权威来源）
    assert ".mock_src_version" in txt, "ver_switch.sh 未使用版本戳 .mock_src_version"


def test_ver_switch_couples_build_artifacts_to_version():
    """★回归门（2026-10-13，坑 6）：切基线必须**联动切换构建产物** `.so`。

    根因：`libvllm_ascend_C.so` 由源码 `csrc/torch_binding.cpp` 派生
    （`gen_dual_key_bridge.py` ⟹ `dual_key_bridge.cpp` ⟹ 编译）⟹ 与版本强绑定。
    不联动 ⟹ 切版本后报 `'_C_ascend' object has no attribute '<op>'`
    （v023 缺 `npu_vllm_quant_lightning_indexer_metadata` / v030 缺 `npu_rms_norm_cast`），
    而 **md5 核对（只查 `vllm_src`/`vllm_ascend_src`）查不出**。
    正解 = `save_artifacts`（切前存档）+ `restore_artifacts`（切后恢复）+ `build_artifacts/`。
    """
    txt = _VER_SWITCH.read_text()
    # 必须定义了存档/恢复两个函数 + 产物清单
    assert "save_artifacts" in txt, "ver_switch.sh 缺 save_artifacts（切前存档构建产物）"
    assert "restore_artifacts" in txt, "ver_switch.sh 缺 restore_artifacts（切后恢复构建产物）"
    assert "build_artifacts" in txt, "ver_switch.sh 缺 build_artifacts 存档目录约定"
    # 产物清单必须含 .so 与 bridge（否则联动不完整）
    assert "libvllm_ascend_C.so" in txt, "产物清单缺 libvllm_ascend_C.so"
    assert "dual_key_bridge.cpp" in txt, "产物清单缺 dual_key_bridge.cpp"
    # cmd_switch 里必须真的调用了这两个函数（否则只是定义了没接上）
    assert re.search(r"cmd_switch\s*\(\)", txt), "缺 cmd_switch 定义"
    # 在 cmd_switch 函数体内应出现两次调用
    sw = txt.split("cmd_switch()", 1)[1]
    assert "save_artifacts" in sw, "cmd_switch 未调用 save_artifacts ⟹ 切走前产物会丢"
    assert "restore_artifacts" in sw, "cmd_switch 未调用 restore_artifacts ⟹ 不联动切换"


def test_ver_switch_v030_ascend_points_to_full_tar():
    """★回归门（曾两踩坑）：v030 的 ascend 快照源必须是**完整仓 tar**。

    两次踩坑（都把 `vllm_ascend_src` 装成残缺目录）：
      - `/tmp/v030_ascend_src.tgz`：partial diff tar（23 条，仅 triton/warmup）
      - `/tmp/v030_full.tgz`：package-only（**无 `examples/`**）⟹ `start_proxy.sh`
        报 "proxy 脚本不存在" ⟹ E2E 起不来
    正解 = `/tmp/v030_ascend_full.tgz`（完整仓，含 `examples/`）。
    """
    txt = _VER_SWITCH.read_text()
    m = re.search(r'^LOCAL_V030_ASCEND="?([^"\n]*)"?', txt, re.MULTILINE)
    assert m, "ver_switch.sh 缺 LOCAL_V030_ASCEND"
    src = m.group(1)
    assert src not in ("/tmp/v030_ascend_src.tgz", "/tmp/v030_full.tgz"), \
        f"LOCAL_V030_ASCEND 指向残缺 tar（{src}）⟹ 会装成残缺目录"
    assert "ascend_full" in src, \
        f"LOCAL_V030_ASCEND 应指向完整仓 tar（*ascend_full.tgz），实际：{src!r}"


def test_v030_ascend_archive_contains_examples():
    """★回归门：v030 ascend 归档**必须含 `examples/`**（proxy 脚本所在）。

    用**归档实物**验（不只看脚本字符串）—— 这是"E2E 能否起 proxy"的硬前提。
    """
    arc = _REPO_ROOT / "_src_snapshots" / "v030" / "vllm_ascend_src.tgz"
    if not arc.exists():
        pytest.skip(f"v030 ascend 归档不在场（{arc}）—— Layer C 归档目录被 gitignore，CI 可无")
    # 列出归档内文件名，找 examples/ 与 proxy
    r = subprocess.run(["tar", "tzf", str(arc)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"无法读取归档：{r.stderr}"
    names = r.stdout.splitlines()
    assert any("examples/" in n for n in names), "v030 ascend 归档缺 examples/（proxy 无法启动）"
    assert any(n.endswith("disaggregated_prefill_v1/load_balance_proxy_server_example.py")
               for n in names), "v030 ascend 归档缺 proxy 脚本"


# ============================================================
# 层 B：ver_acceptance.sh
# ============================================================

def test_ver_acc_syntax_ok():
    r = subprocess.run(["bash", "-n", str(_VER_ACC)], capture_output=True, text=True)
    assert r.returncode == 0, f"ver_acceptance.sh 语法错误:\n{r.stderr}"


def test_ver_acc_reads_versions_from_ver_switch():
    """★单一数据源：层 B 的 VERSIONS 来自层 A 脚本，不得各写一份。"""
    txt = _VER_ACC.read_text()
    assert "VER_SWITCH" in txt, "ver_acceptance.sh 未引用 ver_switch.sh"
    # 解析逻辑应 grep ver_switch.sh 的 VERSIONS= 行
    assert re.search(r'grep.*VERSIONS.*\$\{?VER_SWITCH', txt), \
        "ver_acceptance.sh 未从 ver_switch.sh 解析 VERSIONS"


def test_ver_acc_default_profiles_are_all_three():
    """主人裁定：默认档位 = 全三档 regress/offload/production。"""
    txt = _VER_ACC.read_text()
    m = re.search(r'PROFILES="\$\{PROFILES:-([^}]*)\}"', txt)
    assert m, "ver_acceptance.sh 未定义 PROFILES 默认值"
    profs = m.group(1).split()
    assert profs == ["regress", "offload", "production"], \
        f"默认档位应为全三档，实际：{profs}"


def test_ver_acc_runs_e2e_inside_container():
    """★回归门（曾踩坑）：E2E 必须在**容器内**跑（经 docker exec），
    不得在宿主直接 `bash e2e_acceptance.sh`（e2e 需 /mock_910b 路径 + 假 .so，
    宿主跑必 P/D 秒退 `自有进程已退出`）。

    ★判据必须落在**调用点**（`rdk ... _ver_run_one.sh`），不能只 grep
      `docker exec` 子串 —— 否则改坏调用点（去掉 `rdk`）仍因 `rdk()` 定义里有
      `docker exec` 而**假通过**（反证实证）。
    """
    txt = _VER_ACC.read_text()
    assert 'rdk() { ssh' in txt and "docker exec" in txt, "ver_acceptance.sh 未定义容器 exec 包装 rdk()"
    # ★调用点：跑 runner 必须经 rdk（容器内），而非裸 bash（宿主）
    assert re.search(r'^\s*rdk\s+bash\s+/mock_910b/_ver_run_one\.sh', txt, re.MULTILINE), \
        "E2E runner 的**调用点**未走 rdk（容器）——不能退化为宿主直跑"
    # 容器侧 runner：cd /mock_910b 再跑 scripts/e2e_acceptance.sh
    assert "cd /mock_910b" in txt and "scripts/e2e_acceptance.sh" in txt, \
        "ver_acceptance.sh 的容器 runner 未 cd /mock_910b 跑 e2e"


def test_ver_acc_reads_results_back_via_scp():
    """★回归门：结果在 199 宿主，须 scp 拉回本机解析
    （不得直接读本机 /home/mock_910b —— 那是 199 的路径，本机为空）。"""
    txt = _VER_ACC.read_text()
    assert "scp" in txt, "ver_acceptance.sh 未 scp 拉回结果"
    assert "HOST_199_OUT" in txt, "ver_acceptance.sh 未区分 199 宿主输出路径"


def test_ver_acc_dry_run_gives_cartesian_plan():
    """`--dry-run` 计划 = 版本 × 档位的笛卡尔积（不真跑容器）。"""
    r = _run_bash(_VER_ACC, "--dry-run")
    assert r.returncode == 0, f"dry-run 非零退出: rc={r.returncode}\n{r.stderr}"
    out = r.stdout
    versions = _read_version_list(_VER_SWITCH).split()
    for ver in versions:
        for prof in ("regress", "offload", "production"):
            assert ver in out and prof in out, f"dry-run 计划缺 {ver}/{prof}"
    # 计划行数 = 版本数 × 3
    plan_lines = [l for l in out.splitlines() if "ver_switch" in l and "e2e_acceptance" in l]
    assert len(plan_lines) == len(versions) * 3, \
        f"计划行数应 {len(versions)*3}，实际 {len(plan_lines)}"


def test_ver_acc_dry_run_single_version_filter():
    """指定单版本时计划只列该版本。"""
    r = _run_bash(_VER_ACC, "--dry-run", "v023")
    assert r.returncode == 0
    plan_lines = [l for l in r.stdout.splitlines() if "ver_switch" in l and "e2e_acceptance" in l]
    assert len(plan_lines) == 3, f"单版本应 3 行计划（三档），实际 {len(plan_lines)}"
    assert all("v023" in l for l in plan_lines), "计划混入非指定版本"


def test_ver_acc_profiles_override_via_env():
    """`PROFILES` 可 env 覆盖（只跑指定档）。"""
    r = _run_bash(_VER_ACC, "--dry-run", env={"PROFILES": "regress"})
    assert r.returncode == 0
    plan_lines = [l for l in r.stdout.splitlines() if "ver_switch" in l and "e2e_acceptance" in l]
    versions = _read_version_list(_VER_SWITCH).split()
    assert len(plan_lines) == len(versions), \
        f"单档应 {len(versions)} 行计划，实际 {len(plan_lines)}"
    assert all("offload" not in l for l in plan_lines), "单档计划混入 offload"


# ============================================================
# 反证（区分度）：改脚本数据 ⟹ 对应用例必 FAIL
# ============================================================

def test_cf_versions_is_load_bearing(tmp_path: Path):
    """★反证：把 ver_switch.sh 里的 VERSIONS 改掉，层 B 的 dry-run 计划**必随之变化**
    ⟹ 证明 `test_ver_acc_dry_run_gives_cartesian_plan` 有区分度（不是恒真）。
    """
    # 造一份改过 VERSIONS 的 ver_switch.sh 副本，令层 B 引用它
    orig = _VER_SWITCH.read_text()
    cf_ws = tmp_path / "ver_switch_cf.sh"
    cf_ws.write_text(orig.replace('VERSIONS="v023 v030"', 'VERSIONS="v023"'))
    # 造一份层 B 副本，把 VER_SWITCH 指向 cf_ws
    acc = _VER_ACC.read_text()
    cf_acc = tmp_path / "ver_acceptance_cf.sh"
    cf_acc.write_text(acc.replace(
        'VER_SWITCH="${HERE}/ver_switch.sh"',
        f'VER_SWITCH="{cf_ws}"'))
    r = _run_bash(cf_acc, "--dry-run")
    assert r.returncode == 0
    plan_lines = [l for l in r.stdout.splitlines() if "ver_switch" in l and "e2e_acceptance" in l]
    # 原版是 2 版本 × 3 档 = 6；改后应 1 × 3 = 3 ⟹ 计划确实随 VERSIONS 变
    assert len(plan_lines) == 3, \
        f"反证失败：改 VERSIONS 后计划应 3 行，实际 {len(plan_lines)}（说明计划未随 VERSIONS 变）"
    assert all("v030" not in l for l in plan_lines), "反证失败：仍列出被删的 v030"
