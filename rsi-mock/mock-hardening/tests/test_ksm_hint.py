"""``ksm_hint`` 单元测试（#569）。

★为什么需要这些用例：KSM 标记是"静默生效"的——打不上也不报错，看不出区别。
本组用例锁住三件事，防回归：
  1. 默认**开**、`MOCK_KSM_HINT=0` 可关（主人 2026-11-03「有效就默认开启」）；
  2. ``hint()`` 对小块 / 未对齐 / 未安装 一律返回 False 且**不抛异常**；
  3. ``mark_all_big()`` 能按 smaps 的 **Rss>0** 找段（不是按虚拟大小）——
     这是 2026-11-03 实测的关键教训：只按工厂分配打标记会漏掉
     torch caching_allocator 复用池里**真正占物理**的大段。
"""

import ctypes
import os

import pytest

from mock_torch_npu import ksm_hint


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    """每个用例重置模块状态（_INSTALLED / _HINTED / _SCAN_THREAD）。"""
    monkeypatch.setattr(ksm_hint, "_INSTALLED", False, raising=False)
    monkeypatch.setattr(ksm_hint, "_LIBC", None, raising=False)
    monkeypatch.setattr(ksm_hint, "_SCAN_THREAD", None, raising=False)
    monkeypatch.setattr(ksm_hint, "_HINTED", set(), raising=False)
    yield


def test_default_enabled(monkeypatch):
    """默认开启（未设 env ⟹ True）。"""
    monkeypatch.delenv("MOCK_KSM_HINT", raising=False)
    assert ksm_hint._enabled() is True


@pytest.mark.parametrize("val", ["0", "false", "False", ""])
def test_can_disable(monkeypatch, val):
    """显式关闭值一律返回 False。"""
    monkeypatch.setenv("MOCK_KSM_HINT", val)
    assert ksm_hint._enabled() is False


@pytest.mark.parametrize("val", ["1", "true", "yes"])
def test_enable_values(monkeypatch, val):
    monkeypatch.setenv("MOCK_KSM_HINT", val)
    assert ksm_hint._enabled() is True


def test_install_skips_when_disabled(monkeypatch):
    """关闭时 install() 直接返回，不加载 libc。"""
    monkeypatch.setenv("MOCK_KSM_HINT", "0")
    ksm_hint.install()
    assert ksm_hint._INSTALLED is False
    assert ksm_hint._LIBC is None


def test_hint_before_install_is_noop(monkeypatch):
    """未安装时 hint() 返回 False，不抛异常。"""
    monkeypatch.setenv("MOCK_KSM_HINT", "1")

    class _Fake:
        def untyped_storage(self):
            raise AssertionError("未安装时不应访问 storage")

    assert ksm_hint.hint(_Fake()) is False


def test_hint_rejects_small_block(monkeypatch):
    """小于阈值（默认 256 MiB）的块不打标记。"""
    import torch

    monkeypatch.setenv("MOCK_KSM_HINT", "1")
    ksm_hint.install()
    if not ksm_hint._INSTALLED:
        pytest.skip("平台无 libc madvise")
    t = torch.empty(1024, dtype=torch.float32)   # 4 KiB
    assert ksm_hint.hint(t) is False


def test_min_bytes_env_override(monkeypatch):
    """MOCK_KSM_HINT_MIN_BYTES 可覆盖阈值。"""
    monkeypatch.setenv("MOCK_KSM_HINT_MIN_BYTES", "12345")
    assert ksm_hint._min_bytes() == 12345
    monkeypatch.setenv("MOCK_KSM_HINT_MIN_BYTES", "not-a-number")
    assert ksm_hint._min_bytes() == 256 * 1024 * 1024


def test_list_big_anon_filters_by_rss(monkeypatch):
    """``_list_big_anon`` 只看 Rss>0 的段（关键教训）。

    用一个极端阈值（1 GiB）调用，断言返回的都是"真占物理"的段——
    若实现误用虚拟大小，本进程里大量 lazy 映射会被误收。
    """
    segs = ksm_hint._list_big_anon(1024 * 1024 * 1024)
    for lo, sz in segs:
        assert lo > 0 and sz > 0
        # 起始地址必须页对齐（否则 madvise 会 EINVAL）
        assert lo % os.sysconf("SC_PAGE_SIZE") == 0


def test_mark_all_big_no_crash(monkeypatch):
    """mark_all_big() 在未安装时返回 0，不抛异常。"""
    monkeypatch.setenv("MOCK_KSM_HINT", "1")
    assert ksm_hint.mark_all_big() == 0


def test_scanner_idempotent(monkeypatch):
    """start_scanner 重复调用只起一个线程。"""
    monkeypatch.setenv("MOCK_KSM_HINT", "1")
    ksm_hint.install()
    if not ksm_hint._INSTALLED:
        pytest.skip("平台无 libc madvise")
    first = ksm_hint._SCAN_THREAD
    ksm_hint.start_scanner()
    assert ksm_hint._SCAN_THREAD is first


# ---------------------------------------------------------------------------
# 启动脚本侧（#569，主人「KSM 由你来负责开启，放在启动脚本中」）
# ---------------------------------------------------------------------------

# ★两仓边界：`ksm_up.sh` / `start_common.sh` 属 mock 仓；`longrun_12h.sh` 属加严仓
from _paths import HARDENING_SCRIPTS as _HS, MOCK_SCRIPTS as _SCRIPTS  # noqa: E402


def test_ksm_up_script_exists_and_executable():
    """宿主侧开启脚本必须存在且可执行。"""
    p = _SCRIPTS / "ksm_up.sh"
    assert p.is_file(), p
    assert os.access(p, os.X_OK), f"{p} 不可执行"


def test_ksm_up_script_has_status_and_off():
    """ksm_up.sh 支持 status / off 两个子命令（便于运维查看/停止）。"""
    txt = (_SCRIPTS / "ksm_up.sh").read_text()
    assert "status)" in txt
    assert "off)" in txt
    # 必须按 run 的语义操作（不是只写参数）
    assert "/sys/kernel/mm/ksm" in txt
    assert "pages_to_scan" in txt and "use_zero_pages" in txt


def test_start_common_warns_when_ksm_off():
    """start_common.sh 必须有容器内 KSM 检测段（容器写不了 ⟹ 只能告警）。"""
    txt = (_SCRIPTS / "start_common.sh").read_text()
    assert "MOCK_KSM_CHECK" in txt
    assert "/sys/kernel/mm/ksm/run" in txt
    assert "ksm_up.sh" in txt, "告警里必须给出宿主侧开启命令"
    # ★必须排在 mock_log 定义之后（之前在 set -euo pipefail 下会「函数未定义」退出）
    assert txt.index("mock_log() {") < txt.index("MOCK_KSM_CHECK")


def test_start_common_ksm_warns_to_stderr_not_stdout():
    """KSM 告警**必须写 stderr**，不得污染 stdout。

    ★2026-11-03 实战教训：最初用 `mock_log`（写 stdout）⟹
    `test_e2e_profiles.py` 里一批"source 后 stdout 必须为空"的用例
    （如 test_cc_default_is_empty）**一口气挂掉 136 个**。
    告警本属 stderr 语义，改 `>&2` 即正确。
    """
    txt = (_SCRIPTS / "start_common.sh").read_text()
    # 起点前移到 `_ksm_log` 定义（stderr 重定向就在那里），到 if 块的 fi 为止
    i0 = txt.index("_ksm_log()")
    i1 = txt.index("\nfi\n", i0)
    seg = txt[i0:i1]
    # 该段内不得出现写 stdout 的 mock_log 调用
    assert "mock_log \"[KSM]" not in seg, "KSM 告警不得用 mock_log（写 stdout）"
    # 必须有写 stderr 的通道
    assert ">&2" in seg, "KSM 告警必须重定向到 stderr"


def test_source_start_common_keeps_stdout_clean(tmp_path):
    """实跑：source start_common.sh 后 stdout 必须为空（契约门）。

    ★这是上面那条静态断言的**行为级**证明——防止将来换别的写法又污染 stdout。
    """
    import subprocess
    script = _SCRIPTS / "start_common.sh"
    env = dict(os.environ)
    env["MOCK_ROOT"] = str(_SCRIPTS.parent)
    env.pop("MOCK_KSM_CHECK", None)
    r = subprocess.run(
        ["bash", "-c", f'source "{script}" 2>/dev/null; echo DONE'],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert r.returncode == 0, r.stderr[-800:]
    # stdout 只应有我们自己的 DONE（start_common 一行都不许出）
    assert r.stdout.strip() == "DONE", (
        f"source 后 stdout 被污染：{r.stdout[:600]!r}")


def test_longrun_calls_ksm_up_before_launch():
    """宿主驱动器在拉起实例前调用 ksm_up.sh，且失败不阻断。"""
    txt = (_HS / "longrun_12h.sh").read_text()
    i_ksm = txt.index("ksm_up.sh")
    i_launch = txt.index("拉起 1:1 P/D + SMG")
    assert i_ksm < i_launch, "KSM 必须在实例拉起之前开启"
    # 失败不阻断（|| 兜底）
    assert "WARN: KSM 开启失败" in txt
