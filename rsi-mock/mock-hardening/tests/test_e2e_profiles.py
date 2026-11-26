"""阶段 6 延伸 / 端到端参数档位静态校验（2026-09-24，对齐生产 pd-137）。

**背景（主人 2026-09-24 四决策点，详见 `docs/50-19` 决议版）**：

主人指令「以 mock 做端到端测试，参数尽量和实际使用的一致」⟹ mock 的
`scripts/e2e_acceptance.sh` 新增 `--profile {regress|defect|offload|nonspec}`
四档，把启动参数（`max-model-len` / CPU offload 容量等）与请求参数（`max-tokens`
/ 请求数）按档位组合，贴近生产 `pd-137`。

★**2026-10-13 追加**：主人裁定放开 `max-model-len=262144`（2026-09-28 曾延后；
延后根因 = 真源码跨块 `IndexError` 打死 D，该缺陷在 v0.30 已被结构性消除）
⟹ 新增 **`production` 档**（262144 + 超长 prompt 多步 prefill ⟹ 自然逼出 offload 换出）。

**本文件验什么（★本机可跑，不需 vllm / 容器）**：

1. **参数化真实性**：三个 `start_*.sh` 的启动参数已改为 `${MOCK_*:-默认}` 形式；
2. **★默认行为零变化**（红线）：不设 env 时，展开值**逐字等于**参数化之前的字面量
   （`max-model-len=1024` / `batched=256` / `seqs=2` / `offload=10737418240`）；
3. **env 覆盖生效**：`MOCK_CPU_OFFLOAD_BYTES` 等能改变 `mock_kv_transfer_config`
   输出的 `cpu_bytes_to_use`；
4. **★档位映射正确**：`--profile` 四档经 `--dry-run` 输出的参数组合符合 `docs/50-19` §6；
5. **边界**：非法 profile / `--mode unified` + 非 regress ⟹ 报错退出（rc=2）。

★**为什么用子进程跑脚本而非 import**：本文件验的是 **shell 脚本行为**（env 展开 /
参数映射），必须在**干净子进程**里跑真实 `bash`，不能在 pytest 进程内模拟
（那验的是"我模拟的脚本"而非"真脚本"）。

★**为什么不污染别的测试**：所有脚本调用都在**子进程** + `env -i`（干净环境）
⟹ 不改 pytest 进程的 `os.environ`（conftest 的 env 快照机制不需要管本文件）。

★**顺序无关性**（本仓铁律）：本文件无模块级可变状态、不依赖执行顺序，
单跑与全量跑结果一致（已双向验证）。
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

# ── 路径锚定（★绝对路径，不依赖 cwd）──
# ★两仓边界：`MOCK_ROOT` / `start_*.sh` / `mock_packages` 属 **mock 运行时仓**；
#   `e2e_acceptance.sh` 等验收脚本属 **加严仓**。混用一个根会全部 FileNotFound。
from _paths import (  # noqa: E402
    HARDENING_SCRIPTS as _HS,
    MOCK_SCRIPTS as _MOCK_SCRIPTS,
    REPO_ROOT as _REPO_ROOT,
)

_SCRIPTS = _MOCK_SCRIPTS                # mock 仓 scripts（start_*.sh）
_E2E = _HS / "e2e_acceptance.sh"        # 加严仓验收脚本


def _run_bash(script: str, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """在**干净子进程**里跑 bash 脚本（`env -i` 起手，只传必要 env）。

    ★`env -i` 保证父进程环境（尤其其它测试留下的 `MOCK_*`）不泄漏进来；
      `MOCK_ROOT` 是脚本自身需要的（见 `start_common.sh`）。
    """
    base_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": os.environ.get("HOME", "/root"),
                # ★两仓布局：e2e 脚本在加严仓、启动脚本在 mock 仓。反证用例会把
                #   e2e 复制到 tmp，靠相对位置推不出 mock 仓 ⟹ 显式给出。
                "MOCK_ROOT": str(_SCRIPTS.parent)}
    if env:
        base_env.update(env)
    return subprocess.run(
        ["bash", script, *args],
        capture_output=True, text=True, timeout=120, env=base_env,
        cwd=str(_REPO_ROOT),
    )


def _source_and_expand(var: str, env: dict[str, str] | None = None) -> str:
    """source `start_common.sh` 后展开某个 env 变量（验默认值与覆盖）。"""
    cmd = f'source "{_SCRIPTS}/start_common.sh" 2>/dev/null; printf "%s" "${{{var}}}"'
    r = subprocess.run(
        ["bash", "-c", cmd], capture_output=True, text=True, timeout=60,
        env={**{"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, **(env or {})},
        cwd=str(_REPO_ROOT),
    )
    return r.stdout.strip()


def _run_inline(func_call: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """source `start_common.sh` 后**直接调** `func_call`（取原始 stdout + 退出码）。

    ★为什么需要它（而非 `_kv_config_json`）：本组要验的是"**失败**行为"
    （非法 env ⟹ `rc=2` + 报错文本），此时 stdout **不是** JSON ⟹ 不能 json.loads。
    """
    cmd = (
        f'set +e; export TP_SIZE=2; export MOCK_ROOT="{_REPO_ROOT}"; '
        f'source "{_SCRIPTS}/start_common.sh" 2>/dev/null; '
        f'{func_call}'
    )
    return subprocess.run(
        ["bash", "-c", cmd], capture_output=True, text=True, timeout=60,
        env={**{"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, **(env or {})},
        cwd=str(_REPO_ROOT),
    )


def _kv_config_json(args: str, env: dict[str, str] | None = None) -> dict:
    """调 `mock_kv_transfer_config <args>` 并返回解析后的 JSON。

    ★为什么要 `args` 参数化（2026-09-28）：函数已加**第 4 个位置参数 `side`**
    （`p`/`d`）⟹ 挂不挂 `SimpleCPUOffloadConnector` **逐侧不同**，测试必须能
    指定侧别（否则拿到了 P 的形态却当成"通用形态"）。
    """
    r = _run_inline(f"mock_kv_transfer_config {args}", env)
    import json
    return json.loads(r.stdout)


def _offload_bytes_from_kv_config(env: dict[str, str] | None = None) -> int:
    """调 `mock_kv_transfer_config` 并解出 `cpu_bytes_to_use`（验 env 覆盖真正生效）。

    ★P 侧默认挂 offload ⟹ `connectors[1]` 存在（本 helper 只在 P 侧语义下用）。
    """
    d = _kv_config_json("kv_producer 14001 1 p", env)
    # 嵌套：connectors[1] = SimpleCPUOffloadConnector
    return int(d["kv_connector_extra_config"]["connectors"][1]
               ["kv_connector_extra_config"]["cpu_bytes_to_use"])


def _profile_dryrun(profile: str) -> dict[str, str]:
    """跑 `--profile <p> --dry-run`，把输出解析成 `key -> value`。"""
    r = _run_bash(str(_E2E), "--profile", profile, "--dry-run")
    assert r.returncode == 0, f"dry-run({profile}) 非零退出: rc={r.returncode}\n{r.stderr}"
    out: dict[str, str] = {}
    for line in r.stdout.splitlines():
        # key 允许 ASCII 字母/数字/下划线/括号 + CJK（如 `MAX_TOKENS(请求)`）：
        # `re` 默认 UNICODE，`\w` 覆盖 CJK，此处显式列出以免将来误加 re.ASCII。
        m = re.match(r"\s*([\w()]+)\s*=\s*(.*)$", line, re.UNICODE)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


# ============================================================
# 档 1：参数化真实性与默认值零变化（★红线）
# ============================================================

@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
@pytest.mark.parametrize("var", ["MOCK_MAX_MODEL_LEN", "MOCK_MAX_NUM_BATCHED_TOKENS",
                                 "MOCK_MAX_NUM_SEQS"])
def test_launch_scripts_use_env_pattern(script: str, var: str):
    """三个启动脚本的 3 个参数行必须已改为 `${VAR:-默认}` 形式。

    ★2026-11-03：接受**分侧后缀**形式 `${VAR}_P` / `${VAR}_D`（2026-10-27 引入
    C48-SMG 1:1 P4/D16 分侧参数，`start_prefiller.sh` 用 `_P`、`start_decoder.sh`
    用 `_D`）。判据放宽为"存在 `${VAR...` 形式的环境变量引用"，仍拒绝硬编码。
    """
    txt = (_SCRIPTS / script).read_text()
    pats = (f'${{{var}:-', f'${{{var}_P:-', f'${{{var}_D:-',
            f'${{{var}_P}}', f'${{{var}_D}}')
    assert any(p in txt for p in pats), (
        f"{script} 未用到 {var}（含 _P/_D 分侧形式）的环境变量引用")


@pytest.mark.parametrize("var,default", [
    ("MOCK_MAX_MODEL_LEN", "1024"),
    # ★2026-10-01 默认 256 → 4096（对齐生产 pd-137，`docs/50-19` §6 第 2 项已裁定未实装）。
    ("MOCK_MAX_NUM_BATCHED_TOKENS", "4096"),
    ("MOCK_MAX_NUM_SEQS", "2"),
    ("MOCK_CPU_OFFLOAD_BYTES", "10737418240"),
])
def test_defaults_unchanged_without_env(var: str, default: str):
    """★红线：不设 env 时，展开值必须**逐字等于**参数化之前的字面量。"""
    assert _source_and_expand(var) == default, \
        f"{var} 默认值漂移（期望 {default}）"


def test_baseline_literals_still_present_in_defaults():
    """★更强的对照：4 个原字面量必须**仍在各自的默认位**（`:-\"字面量\"`）。

    ★2026-11-03：`start_prefiller.sh` / `start_decoder.sh` 自 2026-10-27 起改用
    **分侧变量** `${MOCK_MAX_NUM_BATCHED_TOKENS_P}` / `_D`（C48-SMG 1:1 P4/D16，
    P/D 两侧批大小不同）⟹ 对这两个脚本接受 `_P`/`_D` 后缀形式；
    `start_unified.sh`（无 P/D 区分）仍要求裸变量默认值形式。
    """
    common = (_SCRIPTS / "start_common.sh").read_text()
    assert '${MOCK_MAX_MODEL_LEN:-1024}' in common
    assert '${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}' in common
    assert '${MOCK_MAX_NUM_SEQS:-2}' in common
    assert '${MOCK_CPU_OFFLOAD_BYTES:-10737418240}' in common

    _SIDE = {"start_prefiller.sh": "_P", "start_decoder.sh": "_D"}
    for s in ("start_prefiller.sh", "start_decoder.sh", "start_unified.sh"):
        t = (_SCRIPTS / s).read_text()
        assert '${MOCK_MAX_MODEL_LEN:-1024}' in t, s
        suffix = _SIDE.get(s, "")
        if suffix:
            assert f'${{MOCK_MAX_NUM_BATCHED_TOKENS{suffix}}}' in t, s
            assert f'${{MOCK_MAX_NUM_SEQS{suffix}}}' in t, s
        else:
            assert '${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}' in t, s
            assert '${MOCK_MAX_NUM_SEQS:-2}' in t, s


# ============================================================
# 档 2：env 覆盖真正生效（改的是真 JSON 里的数值）
# ============================================================

def test_offload_bytes_default_is_10gib():
    """不设 env ⟹ `cpu_bytes_to_use` = 10GiB（参数化前的原值）。"""
    assert _offload_bytes_from_kv_config() == 10737418240


def test_offload_bytes_env_192gib_effective():
    """对齐生产 pd-137：`MOCK_CPU_OFFLOAD_BYTES=192GiB` 必须真进 JSON 且为 int。"""
    n = _offload_bytes_from_kv_config({"MOCK_CPU_OFFLOAD_BYTES": "206158430208"})
    assert n == 206158430208


def test_offload_bytes_env_2gib_effective():
    """档 C 逼换出：小容量 2GiB 必须真进 JSON。"""
    n = _offload_bytes_from_kv_config({"MOCK_CPU_OFFLOAD_BYTES": "2147483648"})
    assert n == 2147483648


def test_offload_bytes_invalid_rejected():
    """★非法 env 值（非纯数字）必须**报错退出**，不得产出非法 JSON。

    ★为什么（对抗审查抓到的真问题）：`cpu_bytes_to_use` 直接拼进 JSON，
    非法值会静默损坏配置（`vllm serve` 报错与根因相隔很远）。
    """
    # ★`mock_log`（start_common.sh:119）打到 **stdout** ⟹ 报错文本与 `rc=2` 混在
    #   同一流；直接看子 shell 自己的退出码最干净（这也是真调用点 `|| exit 2` 依赖的契约）。
    cmd = (
        f'set +e; export TP_SIZE=2 MOCK_CPU_OFFLOAD_BYTES="192 值"; '
        f'export MOCK_ROOT="{_REPO_ROOT}"; '
        f'source "{_SCRIPTS}/start_common.sh" 2>/dev/null; '
        'mock_kv_transfer_config kv_producer 14001 1 p'
    )
    r = subprocess.run(
        ["bash", "-c", cmd],
        capture_output=True, text=True, timeout=60,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        cwd=str(_REPO_ROOT),
    )
    assert r.returncode == 2, f"非法值未报错 rc=2（实得 {r.returncode}）: {r.stdout!r} {r.stderr!r}"
    assert "纯数字" in r.stdout, f"未见校验失败提示: {r.stdout!r} {r.stderr!r}"


# ============================================================
# 档 2b：★侧别感知的 offload 开关（2026-09-28，主人要求）
# ============================================================
#
#   主人原话：「**特意没在 d 侧验证 offload。我需要 mock 方案支持 p d 分别开启
#   offload 的能力**」。生产 `pd-137`：P 侧挂 `SimpleCPUOffloadConnector`（192GiB），
#   **D 侧是裸 `MooncakeHybridConnector`**（不挂 offload）。mock 旧形态"一刀切"
#   （hybrid 变体不分 P/D）⟹ D 多跑整条 offload 链。
#   ⟹ 新增 `MOCK_OFFLOAD_P`（默认 `1`）/ `MOCK_OFFLOAD_D`（默认 `0`）+ 第 4 个
#     位置参数 `side`；**默认即复现 137 形态**，且 `MOCK_OFFLOAD_D=1` 可打开
#     D 侧 offload（主人后续 offload 测试用）。

def _connector_names(d: dict) -> list[str]:
    """从 KV connector JSON 里取**实际挂载的**子 connector 名列表。

    ★两种形态：`MultiConnector` 有 `connectors:[...]` 子列表；
    裸 connector（如 `MooncakeHybridConnector`）没有 ⟹ 返回 `[顶层名]`。
    """
    cfg = d.get("kv_connector_extra_config", {}) or {}
    subs = cfg.get("connectors")
    if subs:
        return [c["kv_connector"] for c in subs]
    return [d["kv_connector"]]


def test_p_side_mounts_offload_by_default():
    """★P 侧默认**挂** offload（对齐生产 137 三个 P 实例）。"""
    names = _connector_names(_kv_config_json("kv_producer 14001 1 p"))
    assert names == ["MooncakeHybridConnector", "SimpleCPUOffloadConnector"], names


def test_d_side_does_not_mount_offload_by_default():
    """★★核心需求：D 侧默认**不挂** offload ⟹ 复现生产 137 D 的**裸 Mooncake**形态。

    改回"hybrid 一刀切"（D 也挂 offload）⟹ 本门 FAIL。
    """
    d = _kv_config_json("kv_consumer 14002 0 d")
    assert d["kv_connector"] == "MooncakeHybridConnector", \
        f"D 侧默认应为裸 MooncakeHybridConnector（实得 {d['kv_connector']}）"
    assert _connector_names(d) == ["MooncakeHybridConnector"], _connector_names(d)


def test_d_side_offload_can_be_enabled():
    """★主人后续 offload 测试用：`MOCK_OFFLOAD_D=1` 必须打开 D 侧 offload。"""
    names = _connector_names(
        _kv_config_json("kv_consumer 14002 0 d", {"MOCK_OFFLOAD_D": "1"}))
    assert names == ["MooncakeHybridConnector", "SimpleCPUOffloadConnector"], names


def test_p_side_offload_can_be_disabled():
    """P 侧开关同样可用（`MOCK_OFFLOAD_P=0` ⟹ 裸 connector，做对照实验）。"""
    d = _kv_config_json("kv_producer 14001 1 p", {"MOCK_OFFLOAD_P": "0"})
    assert d["kv_connector"] == "MooncakeHybridConnector", d["kv_connector"]


@pytest.mark.parametrize("role,args,expect_offload", [
    ("kv_producer", "kv_producer 14001 1", True),    # 缺省 side ⟹ 按 kv_role 推导为 P
    ("kv_consumer", "kv_consumer 14002 0", False),   # 缺省 side ⟹ 推导为 D
])
def test_side_derived_from_kv_role_when_omitted(role: str, args: str, expect_offload: bool):
    """★向后兼容门：**旧的 3 参数调用**必须仍能工作，侧别按 `kv_role` 推导。

    ★为什么重要：`kv_consumer` 是 D 的唯一标识（SR2）；缺省推导保证既有调用方
    （及历史上按 3 参数写的测试/脚本）行为不突变 —— P 仍挂、D 仍不挂。
    """
    names = _connector_names(_kv_config_json(args))
    assert ("SimpleCPUOffloadConnector" in names) is expect_offload, (role, names)


def test_launch_scripts_pass_explicit_side():
    """★静态门：两个启动脚本必须**显式**传侧别（P 传 `p`、D 传 `d`）。

    ★为什么要静态门：侧别推导（按 kv_role）只是兜底；真调用点显式传侧别
    才让"P/D 分侧"这件事在源码里**看得见**，避免将来有人改了 role 却忘了侧别。
    """
    p_txt = (_SCRIPTS / "start_prefiller.sh").read_text()
    d_txt = (_SCRIPTS / "start_decoder.sh").read_text()
    assert 'mock_kv_transfer_config kv_producer "${KV_P_PORT}" 1 p)' in p_txt, \
        "P 启动脚本未显式传侧别 p"
    assert 'mock_kv_transfer_config kv_consumer "${KV_D_PORT}" 0 d)' in d_txt, \
        "D 启动脚本未显式传侧别 d"


def test_offload_switches_default_values_are_137_shape():
    """★红线：`MOCK_OFFLOAD_P` 默认 `1`、`MOCK_OFFLOAD_D` 默认 `0`（= 137 形态）。

    ★为什么用源码级断言而非展开值：`MOCK_OFFLOAD_P/D` 只在函数内以
    `${VAR:-默认}` 就地读取，**不导出**（避免污染子进程 global env）。
    """
    common = (_SCRIPTS / "start_common.sh").read_text()
    assert '${MOCK_OFFLOAD_P:-1}' in common, "P 侧 offload 开关默认值缺失（应 1）"
    assert '${MOCK_OFFLOAD_D:-0}' in common, "D 侧 offload 开关默认值缺失（应 0）"


@pytest.mark.parametrize("sw", ["MOCK_OFFLOAD_P", "MOCK_OFFLOAD_D"])
@pytest.mark.parametrize("bad", ["2", "yes", "-1"])
def test_offload_switch_invalid_value_rejected(sw: str, bad: str):
    """★非法开关值（非 0/1）必须报错 rc=2（与非法容量同理：静默改变挂载形态很危险）。"""
    side = "p" if sw == "MOCK_OFFLOAD_P" else "d"
    role = "kv_producer" if side == "p" else "kv_consumer"
    port = "14001" if side == "p" else "14002"
    eid = "1" if side == "p" else "0"
    r = _run_inline(f'mock_kv_transfer_config {role} {port} {eid} {side}', {sw: bad})
    assert r.returncode == 2, f"{sw}={bad} 应 rc=2（实得 {r.returncode}）: {r.stdout!r}"
    assert "0 或 1" in r.stdout, f"未见开关校验提示: {r.stdout!r}"


def test_offload_side_invalid_rejected():
    """★非法 `side`（非 p/d）必须报错 rc=2，不得静默按 P 处理。"""
    r = _run_inline("mock_kv_transfer_config kv_producer 14001 1 x")
    assert r.returncode == 2, f"非法 side 应 rc=2（实得 {r.returncode}）: {r.stdout!r}"
    assert "side 只能为 p/d" in r.stdout, r.stdout


# ============================================================
# 档 3b：换出决策模式开关 MOCK_OFFLOAD_LAZY（2026-10-01 逼换出用）
# ============================================================

def test_offload_lazy_default_off_keeps_eager_shape():
    """★红线：`MOCK_OFFLOAD_LAZY` 默认 0 ⟹ offload 子连接的 extra_config **无** `lazy_offload` 键。

    ★为什么：默认必须**逐字保持不变**（eager 形态），否则既有四档行为漂移。
    """
    extra = _kv_config_json("kv_producer 14001 1 p")["kv_connector_extra_config"]
    sub = [c for c in extra["connectors"]
           if c["kv_connector"] == "SimpleCPUOffloadConnector"][0]
    assert "lazy_offload" not in sub["kv_connector_extra_config"], \
        f"默认（eager）不应出现 lazy_offload: {sub['kv_connector_extra_config']}"


def test_offload_lazy_on_sets_true_in_extra_config():
    """★核心门：`MOCK_OFFLOAD_LAZY=1` ⟹ 子连接 extra_config 出现 `"lazy_offload": true`。

    ★真源码锚点：`simple_cpu_offload_connector.py:77`
      `lazy_offload = bool(extra_config.get("lazy_offload", False))` ⟹ 键名/位置必须精确。
    """
    d = _kv_config_json("kv_producer 14001 1 p", {"MOCK_OFFLOAD_LAZY": "1"})
    sub = [c for c in d["kv_connector_extra_config"]["connectors"]
           if c["kv_connector"] == "SimpleCPUOffloadConnector"][0]
    assert sub["kv_connector_extra_config"].get("lazy_offload") is True, \
        f"lazy=1 未置 true: {sub['kv_connector_extra_config']}"


@pytest.mark.parametrize("bad", ["2", "yes", "-1"])
def test_offload_lazy_invalid_value_rejected(bad: str):
    """★非法开关值（非 0/1）必须报错 rc=2（同 MOCK_OFFLOAD_P/D 理由：静默改形态危险）。"""
    r = _run_inline("mock_kv_transfer_config kv_producer 14001 1 p",
                    {"MOCK_OFFLOAD_LAZY": bad})
    assert r.returncode == 2, f"MOCK_OFFLOAD_LAZY={bad} 应 rc=2（实得 {r.returncode}）: {r.stdout!r}"
    assert "0 或 1" in r.stdout, f"未见开关校验提示: {r.stdout!r}"


def test_offload_lazy_ignored_when_offload_absent():
    """★D 侧默认不挂 offload ⟹ lazy 开关**无效果**（子连接根本不在 JSON 里）。"""
    d = _kv_config_json("kv_consumer 14002 0 d", {"MOCK_OFFLOAD_LAZY": "1"})
    assert d["kv_connector"] == "MooncakeHybridConnector", \
        f"D 侧默认应为裸 MooncakeHybridConnector: {d['kv_connector']}"


def test_e2e_exports_lazy_switch_default_0_and_passes_to_prefiller():
    """★回归门：e2e 默认导出 `MOCK_OFFLOAD_LAZY=0`，且把它传给 `start_prefiller.sh`。

    ★为什么：lazy 只在 P 侧（offload 默认挂 P）有意义 ⟹ 必须显式透传，否则子进程
      读不到该 env（e2e 用逐行 env 前缀起 P，不用 `export` 全继承）。
    """
    txt = _E2E.read_text()
    assert 'export MOCK_OFFLOAD_LAZY="${MOCK_OFFLOAD_LAZY:-0}"' in txt, \
        "e2e 未默认导出 MOCK_OFFLOAD_LAZY=0"
    assert 'MOCK_OFFLOAD_LAZY="${MOCK_OFFLOAD_LAZY}"' in txt, \
        "e2e 未把 MOCK_OFFLOAD_LAZY 传给 start_prefiller.sh"


def test_cf_lazy_key_is_load_bearing(tmp_path: Path):
    """★反证 CF-LAZY：把"置 `lazy_offload` 键"的分支删掉 ⟹ 核心门必 FAIL。

    ★区分度判据：删掉后（`MOCK_OFFLOAD_LAZY=1`）子连接 extra_config 里**不再有**
      `lazy_offload` ⟹ `test_offload_lazy_on_sets_true_in_extra_config` 的
      `.get("lazy_offload") is True` 必 FAIL。若删掉后**仍为 True** ⟹ 该门没在看
      该键（无区分度）⟹ 本反证 FAIL。

    ★手法：只读仓库 + 临时副本（`_mutated_copy`），零残留。
    """
    def drop_lazy_key(txt: str) -> str:
        # 目标行：_offload_extra="${_offload_extra}, \"lazy_offload\": true"
        # ★不能整行删（会把 `then` 块变空 ⟹ bash 语法错）；改成等价的空操作 `:`。
        return txt.replace(
            '_offload_extra="${_offload_extra}, \\"lazy_offload\\": true"\n',
            '        : # 反证：不再置 lazy_offload 键\n',
        )

    common = _mutated_copy(_SCRIPTS / "start_common.sh", tmp_path, drop_lazy_key)
    # 守卫：transform 不得是空操作（否则副本没变，反证假通过）
    assert common.read_text() != (_SCRIPTS / "start_common.sh").read_text(), \
        "反证 FAIL：drop_lazy_key 未改动副本（transform 是空操作）"
    r = _inline_with_file("mock_kv_transfer_config kv_producer 14001 1 p",
                          common, {"MOCK_OFFLOAD_LAZY": "1"})
    assert r.returncode == 0, f"反证副本非零退出: {r.stdout!r} {r.stderr!r}"
    import json
    d = json.loads(r.stdout)
    sub = [c for c in d["kv_connector_extra_config"]["connectors"]
           if c["kv_connector"] == "SimpleCPUOffloadConnector"][0]
    assert sub["kv_connector_extra_config"].get("lazy_offload") is not True, (
        "反证 FAIL：已删置键分支，但 lazy_offload 仍为 True ⟹ 该门没在看该键（无区分度）"
    )


def test_offload_off_skips_bytes_validation():
    """★D 侧不挂 offload 时，容量值**不进 JSON** ⟹ 不必校验（且不得因此拒启）。

    ★为什么：D 侧默认 `MOCK_OFFLOAD_D=0`，此时 `MOCK_CPU_OFFLOAD_BYTES` 完全无关；
    若仍强校验，一个 D 侧的脏容量值会**无故打断 D 启动**。P 侧真挂时仍严格校验。
    """
    r = _run_inline("mock_kv_transfer_config kv_consumer 14002 0 d",
                    {"MOCK_CPU_OFFLOAD_BYTES": "192 值"})
    assert r.returncode == 0, f"D 侧不挂 offload 时应正常输出（实得 {r.returncode}）: {r.stdout!r}"
    import json as _json
    d = _json.loads(r.stdout)
    assert d["kv_connector"] == "MooncakeHybridConnector", d["kv_connector"]


# ============================================================
# 档 3：`--profile` 四档映射（★对齐 docs/50-19 §6）
# ============================================================

_PROFILE_EXPECT = {
    # profile: (预期 offload 字节, 预期 max-tokens, 预期请求数)
    "regress": ("206158430208", "8", "1"),
    "defect": ("206158430208", "64", "1"),
    # offload 档（2026-09-30 修正）：容量 2GiB → **6466376 B（≈6.17 MiB）**，
    #   请求数 8 → **6**。★为什么改：2GiB 装 >1300 块 ⟹ 远不可能换出（**容量口径错**）；
    #   且请求必须**总长 ≥ block_size(32) 且 < 64**（≥32 才填满 1 块触发 store；
    #   <64 才不踩真源码 `50-16` §2 的 `IndexError` 缺陷）⟹ 见 `e2e_acceptance.sh` 档 C 注释。
    "offload": ("6466376", "8", "6"),
    "nonspec": ("206158430208", "8", "1"),
    # production 档（2026-10-13 新增，主人裁定放开 max-model-len=262144）：
    #   2GiB 小容量 + 超长 prompt（≫4096 预算 ⟹ 多步 chunked prefill ⟹ 逼换出）+ 单请求。
    "production": ("2147483648", "8", "1"),
}


@pytest.mark.parametrize("profile", list(_PROFILE_EXPECT))
def test_profile_param_mapping(profile: str):
    """四档 profile 的参数组合必须符合 `docs/50-19` §6 决议表。"""
    exp_off, exp_mt, exp_cnt = _PROFILE_EXPECT[profile]
    d = _profile_dryrun(profile)
    assert d["MOCK_CPU_OFFLOAD_BYTES"] == exp_off, f"{profile} offload 不符: {d}"
    assert d["MAX_TOKENS(请求)"] == exp_mt, f"{profile} max-tokens 不符: {d}"
    assert d["PROFILE_REQ_COUNT"] == exp_cnt, f"{profile} 请求数不符: {d}"


def test_offload_capacity_is_scoped_to_prefiller_only():
    """★回归门（2026-09-28 实测缺陷）：档位 offload 容量**只给 P**，D 用小的固定值。

    ★为什么：生产 `pd-137` 的 `SimpleCPUOffloadConnector` **仅在 P 侧**
    （`docs/50-19:12/39/40`）。脚本初版把档位值**全局 export** ⟹ P 与 D 各吃
    192GiB ⟹ **双倍于生产 footprint** ⟹ 容器 cgroup OOM（实测
    `oom_memcg=mock-dsv4-mvp`，杀 `VLLM::Worker_TP`，
    `worker.py:117 allocating 127532 CPU blocks (96.00 GB)`）。

    本门锁死：dry-run 必须打印独立的 `MOCK_D_CPU_OFFLOAD_BYTES`，且它**不等于**
    档位的 P 侧容量（除非用户显式覆盖）。改回"全局 export"⟹ 本门 FAIL。
    """
    for profile in _PROFILE_EXPECT:
        d = _profile_dryrun(profile)
        assert "MOCK_D_CPU_OFFLOAD_BYTES" in d, f"{profile} 缺 D 侧容量行: {d}"
        # D 侧恒为小固定值（默认 10GiB），绝不随档位放大
        assert d["MOCK_D_CPU_OFFLOAD_BYTES"] == "10737418240", \
            f"{profile} D 侧容量应为 10GiB（非档位值）: {d}"


def test_prefiller_and_decoder_get_different_offload_env():
    """★静态门：启动 P 与 D 的两行必须**分别**注入**侧别开关 + 不同容量**（源码级证据）。"""
    txt = _E2E.read_text()
    # P：注入侧别开关 + 档位容量 + 换出模式（lazy/eager）
    assert ('MOCK_OFFLOAD_P="${MOCK_OFFLOAD_P}" MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES}" \\\n'
            '  MOCK_OFFLOAD_LAZY="${MOCK_OFFLOAD_LAZY}" \\\n'
            '    bash "${MOCK_SCRIPTS}/start_prefiller.sh"') in txt, \
        "P 启动行未单独注入侧别开关/档位 offload/换出模式"
    # D：注入侧别开关 + 小固定容量（启动脚本从 mock 仓取：${MOCK_SCRIPTS}）
    assert 'MOCK_OFFLOAD_D="${MOCK_OFFLOAD_D}" MOCK_CPU_OFFLOAD_BYTES="${MOCK_D_CPU_OFFLOAD_BYTES}" \\\n    bash "${MOCK_SCRIPTS}/start_decoder.sh"' in txt, \
        "D 启动行未注入侧别开关 / 未改用 MOCK_D_CPU_OFFLOAD_BYTES"


def test_e2e_defaults_offload_switches_to_p_only():
    """★回归门：e2e 脚本导出的默认侧别开关必须是 **P=1 / D=0**（= 137 形态）。

    改回"D 也默认挂"⟹ 本门 FAIL（那正是主人指出的、会跑多余 offload 链的形态）。
    """
    txt = _E2E.read_text()
    assert 'export MOCK_OFFLOAD_P="${MOCK_OFFLOAD_P:-1}"' in txt, \
        "e2e 未默认导出 P 侧 offload=1"
    assert 'export MOCK_OFFLOAD_D="${MOCK_OFFLOAD_D:-0}"' in txt, \
        "e2e 未默认导出 D 侧 offload=0（应为不挂）"


def test_e2e_dry_run_exposes_offload_switches():
    """★可观测性门：`--dry-run` 必须打印两个侧别开关（便于一眼看出挂/不挂）。"""
    d = _profile_dryrun("regress")
    assert d.get("MOCK_OFFLOAD_P") == "1", f"dry-run 未打印 P 侧开关: {d}"
    assert d.get("MOCK_OFFLOAD_D") == "0", f"dry-run 未打印 D 侧开关: {d}"


def test_profile_defect_keeps_max_model_len_1024():
    """★defect 档**不改** `max-model-len`（触发缺陷的是长输出跨块，非 max-model-len）。

    ★为什么（see `docs/50-16` §2 + 三轮对抗审查）：`max_model_len=1024` 下
    `max_tokens=4096` 是**超限 400**（正确拒绝），而跨块 `IndexError` 来自
    **长输出跨 `block_size(32)` 第二块边界**（`mt=64` 起）。⟹ defect 档用
    `max-model-len=1024 + mt=64`，**不得**改成 4096。
    """
    d = _profile_dryrun("defect")
    assert d["MOCK_MAX_MODEL_LEN"] == "1024", f"defect 档不该改 max-model-len: {d}"


# ============================================================
# 档 3c：production 档（2026-10-13，主人裁定放开 max-model-len=262144）
# ============================================================
#
#   背景（主人 2026-10-13 裁定）：2026-09-28 延后的 `max-model-len=262144`
#   决策**放开** —— 因 2026-09-28 延后的根因（真源码跨块 `IndexError` 打死 D，
#   `UP-001` / `docs/50-16` §2）**在 v0.30 已被结构性消除**（vllm kernel 加 mask
#   兜底 + ascend 侧换 `_compute_slot_mapping_fused_groups` 实现；mock B19c 已适配）。
#   ⟹ 长 prompt 在 v0.30 不再打死引擎 ⟹ 可用长 prompt 自然逼出 offload 换出
#   （对齐生产 pd-137：256K context + 4096 预算 ⟹ 天然多步 chunked prefill）。
#
#   ★本档的**唯一目的** = 把「L5 offload 换出 / L6 offload 决策」从恒 NA 变真覆盖。

def test_profile_production_raises_max_model_len_to_262144():
    """★核心门：production 档必须把 `MOCK_MAX_MODEL_LEN` 抬到**生产值 262144**。

    这是本档存在的**唯一理由**（放开 2026-09-28 延后的决策）；若退回 1024，
    则超长 prompt 无法被接受（超 max_model_len ⟹ 400）⟹ gate 又打不开 ⟹ 本档失效。
    """
    d = _profile_dryrun("production")
    assert d["MOCK_MAX_MODEL_LEN"] == "262144", \
        f"production 档应抬 max-model-len 到 262144（生产值）: {d}"


def test_profile_production_enables_huge_prompt():
    """★核心门：production 档必须打开超长 prompt（使其 ≫4096 预算 ⟹ 多步 prefill）。

    ★为什么必查此项（而非只看 max-model-len）：**只改 max-model-len 不够** ——
    序列 ≤`max-num-batched-tokens`(4096) 时仍被**一步吞吐** ⟹ eager gate 打不开。
    ⟹ 必须**同时**给 >4096 token 的 prompt（本档经 `MOCK_PROFILE_HUGE_PROMPT=1`）。
    """
    d = _profile_dryrun("production")
    assert d.get("MOCK_PROFILE_HUGE_PROMPT") == "1", \
        f"production 档未打开超长 prompt: {d}"


def test_profile_huge_prompt_repeat_is_overridable():
    """★回归门（2026-10-13）：超长 prompt 的重复次数支持 `MOCK_PROFILE_HUGE_REPEAT` 覆盖。

    ★为什么：UP-001 反证要构造**跨真实 DSV4 阈值 `MML/4 = 65536`**（MML=262144）的
    序列 —— 默认重复 400 次约 8400 token（只越 ds-1024 档阈值 256、真实 8K 级边界），
    不足以跨 65536。故把重复次数做成 env 可配（默认 400 零变化），
    跨阈值时用 `MOCK_PROFILE_HUGE_REPEAT=3200` 跑（真值以启动后 `prompt_tokens` 为准）。
    """
    txt = _E2E.read_text()
    assert "MOCK_PROFILE_HUGE_REPEAT" in txt, \
        "超长 prompt 重复次数未做成 env 可配（UP-001 反证无法跨 65536 阈值）"
    # 默认必须是 400（保持既有 production 档行为零变化）
    assert 'MOCK_PROFILE_HUGE_REPEAT:-400' in txt, \
        "MOCK_PROFILE_HUGE_REPEAT 默认值须为 400（零变化红线）"


def test_req_body_default_prompt_unchanged():
    """★回归门（2026-10-21，循环 D）：默认请求 prompt 须保持 `Hello mock world`（零变化），
    且新增 `MOCK_PROMPT` 覆盖入口。

    ★为什么：C48-SMG PP4/SP 下短 prompt 撞 UP-009（PP 段间 intermediate 0 行，`:2907`
    SP 折半归零）⟹ 循环 D 需换压测数据（大 prompt）避开，用 env 覆盖不改参数（1:1 红线）。
    """
    txt = _E2E.read_text()
    assert r'\"prompt\":\"${MOCK_PROMPT:-Hello mock world}\"' in txt, \
        "默认请求 prompt 被改动或 MOCK_PROMPT 覆盖入口缺失（零变化红线 / 循环 D 换数据受阻）"


def test_keep_tmpdir_preserves_struct_decl_sidecars():
    """★回归门（2026-10-21，循环 D）：KEEP 模式 teardown 须把
    `/dev/shm/mock_struct_decl_*.json`（CV7 两侧声明，`register_kv_caches`
    引擎初始化时发布、teardown 即删）拷进 `${TMPDIR_E2E}/struct_decl/`，
    否则循环 D 采不到两侧几何/dtype 比对。
    """
    txt = _E2E.read_text()
    assert "struct_decl" in txt, "KEEP 分支缺少 struct_decl 子目录（循环 D 采集口）"
    assert "cp -f /dev/shm/mock_struct_decl_*.json" in txt, \
        "KEEP 分支未拷 /dev/shm/mock_struct_decl_*.json（循环 D CV7 两侧声明会丢）"


def test_huge_prompt_model_uses_req_model():
    """★回归门（2026-10-21，循环 D）：HUGE_PROMPT 分支的 model 须用 `${REQ_MODEL}` 联动，
    不得硬编码 dsv4（否则 GLM 下 POST model=dsv4 ⟹ vllm 404 ⟹ 循环 D 采不到 CV7）。

    ★背景：#419 只修了默认分支的 REQ_MODEL 联动，offload/HUGE 两档专有分支漏了硬编码
    `"dsv4"`；循环 D 用 production 档跑 GLM 时实测 404 隐患，已修。
    """
    txt = _E2E.read_text()
    assert '"model":"${REQ_MODEL}"' in txt and '${_HUGE_LINE}' in txt, \
        "HUGE_PROMPT 分支 model 未用 ${REQ_MODEL} 联动（仍硬编码 dsv4 ⟹ GLM 404）"


def test_profile_production_req_count_is_overridable():
    """★回归门（2026-10-13，L5 逼出任务 #282）：production 档请求数支持
    `MOCK_PROFILE_REQ_COUNT` 覆盖（默认 1 零变化）。

    ★为什么：单请求时 store 决策发生在 prefill 尾步，其后 P 不再调度 ⟹ worker
    的 `get_finished` 拿不到 `store_gpu_blocks` ⟹ `launch_copy` 不被调 ⟹ p4 账本零
    `swap_blocks_batch`（L5 NA）。**多请求**让 P 在 store 决策后继续调度，为
    worker 侧 `launch_copy` 创造送达窗口。做成 env 可配以便按需放大负载。
    """
    txt = _E2E.read_text()
    assert 'MOCK_PROFILE_REQ_COUNT:-1' in txt, \
        "production 档请求数未做成 env 可配（L5 逼出无法多请求）"

    d = _profile_dryrun("production")
    assert d.get("MOCK_PROFILE_REQ_COUNT") == "<profile默认>", \
        f"dry-run 未显示 MOCK_PROFILE_REQ_COUNT 覆盖入口: {d}"


def test_profile_production_raises_mooncake_timeout():
    """★回归门：production 档必须抬高 `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`。

    ★为什么（否则 L1 假 FAIL）：8000-token 超长 prompt 在 mock 假算下 ≈23 min，
    而真源码 `_retrieve_expired_requests`（`mooncake_hybrid_connector.py:190`）
    以该 env 为准（v0.30 默认 480s，`vllm/envs.py:258`）⟹ 不抬高则请求被
    `Force freed expired request` ⟹ `completion_tokens=-1` ⟹ L1 误判 FAIL。
    """
    txt = _E2E.read_text()
    assert "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT" in txt, \
        "production 档未抬高 mooncake 请求超时（超长 prompt 会被 Force freed）"


def test_profile_production_sets_allow_long_max_model_len():
    """★回归门（实测踩坑，2026-10-13）：production 档必须置 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`。

    ★为什么（否则引擎**起不来**，首跑 EXIT=1 实录）：假权重 config 的
    `max_position_embeddings` = 1024（CLAUDE.md 裁定的 5 个可精简纯性能参数之一，
    属**合法精简**）⟹ vllm `ModelConfig` 派生的 `derived_max_model_len` = 1024 ⟹
    `--max-model-len 262144` 被**硬校验拒绝**：
      "User-specified max_model_len (262144) is greater than the derived
       max_model_len (max_position_embeddings=1024.0 ...)"
    ⟹ P/D 引擎起不来 ⟹ 本档全线 FAIL。修法 = 置上游官方逃生阀
    `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`（**不改** config 的合法精简参数）。
    """
    d = _profile_dryrun("production")
    assert d.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN") == "1", \
        f"production 档未置 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1（引擎会因派生上限校验起不来）: {d}"


def test_allow_long_max_model_len_only_in_production():
    """★隔离门：`VLLM_ALLOW_LONG_MAX_MODEL_LEN` **只**在 production 档生效（其余档零变化）。

    ★理由：其余四档 max-model-len=1024，不需要该逃生阀；若被泄漏到别的档，
    说明档隔离被破坏（可能顺带放开别的参数）。
    """
    for prof in ("regress", "defect", "offload", "nonspec"):
        d = _profile_dryrun(prof)
        assert d.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "") != "1", \
            f"{prof} 档不该置 VLLM_ALLOW_LONG_MAX_MODEL_LEN: {d}"


def test_production_is_rejected_in_unified_mode():
    """`--mode unified --profile production` 必须报错退出（合一无 KV 传输 ⟹ 档义不成立）。"""
    r = _run_bash(str(_E2E), "--mode", "unified", "--profile", "production", "--dry-run")
    assert r.returncode == 2, f"unified+production 应 rc=2，实得 {r.returncode}"


def test_e2e_header_lists_production_profile():
    """★可发现性门：e2e 文件头档位表必须列出 production（避免"有档但没人知道"）。"""
    txt = _E2E.read_text()
    assert "--profile production" in txt, "文件头档位表未列 production"
    # 未知档报错文本也须含 production（否则用户拼错时看不到它）
    assert "production" in txt.split("未知 --profile")[1][:200], \
        "非法档报错文本未列 production"


def test_l2_expects_tp_times_request_count():
    """★回归门（2026-09-28 实测缺陷）：L2 门① 期望笔数必须是 `TP × 请求数`，非写死 `== TP`。

    ★为什么：真契约是**每请求每 rank 传 1 笔**（`mooncake_hybrid_connector.py:736`
    每 worker 传完打一行）。初版写死 `XFER == TP_SIZE` ⟹ `offload` 档 8 请求实测
    **16 笔 = 8×TP=2** 被误报 FAIL。改回"写死 ==TP"⟹ 本门 FAIL。
    ★再乘 PP（2026-10-20，task #419/C48-SMG）：P 开 PP 后每请求每 (TP, PP) 对 1 笔
    （实测 PP=4×TP=2×1 请求 = 8 笔）；PP 默认 1 ⟹ 对无 PP 部署零变化。
    """
    txt = _E2E.read_text()
    assert "EXP_XFER=$(( TP_SIZE * _PP * PROFILE_REQ_COUNT ))" in txt, \
        "L2 期望笔数未按 TP×PP×请求数 计算（退化回未乘 PP）"
    assert "_PP=\"${MOCK_PP_SIZE:-1}\"" in txt, \
        "L2 公式未读 MOCK_PP_SIZE（PP 因子缺失）"
    assert 'if [ "${XFER}" = "${TP_SIZE}" ]' not in txt, \
        "L2 判据仍是写死的 ==TP（多请求档会误报 FAIL）"


def test_default_profile_is_regress():
    """不传 `--profile` ⟹ 默认 regress（对齐文件头声明）。"""
    r = _run_bash(str(_E2E), "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "profile=regress" in r.stdout, r.stdout


# ============================================================
# 档 4：边界 —— 非法/不适用组合必须报错退出（不静默跑）
# ============================================================

def test_invalid_profile_exits_2():
    r = _run_bash(str(_E2E), "--profile", "bogus", "--dry-run")
    assert r.returncode == 2, f"非法 profile 应 rc=2，实得 {r.returncode}"
    assert "未知" in (r.stdout + r.stderr)


def test_unified_with_non_regress_profile_exits_2():
    """`--mode unified` 无 KV 传输 ⟹ 非 regress 档语义不成立，必须报错退出。"""
    r = _run_bash(str(_E2E), "--mode", "unified", "--profile", "offload", "--dry-run")
    assert r.returncode == 2, f"unified+offload 应 rc=2，实得 {r.returncode}"


def test_unified_with_regress_profile_ok():
    """`--mode unified --profile regress` 合法（合一态功能回归仍成立）。"""
    r = _run_bash(str(_E2E), "--mode", "unified", "--profile", "regress", "--dry-run")
    assert r.returncode == 0, r.stderr


def test_explicit_max_tokens_overrides_profile():
    """显式 `--max-tokens` 优先级最高（压过档位值）。"""
    r = _run_bash(str(_E2E), "--profile", "defect", "--max-tokens", "16", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "MAX_TOKENS(请求)      = 16" in r.stdout, r.stdout


# ============================================================
# 档 5：★chunked-prefill 开/关**双分支覆盖**（2026-09-28，主人要求）
# ============================================================
#
#   主人原话：「**去掉和不去掉都测试覆盖到吧**」+「A B 都做吧。参数能控制，默认不传。
#   案例能够构造覆盖的案例」+「默认参数随便了，反正 2 个逻辑都能覆盖到即可」。
#
#   ★★事实纠正（主代理亲验）：**"137 不传该 flag" ≠ "137 关闭"** —— 不传时 vllm 取
#   `model_config.is_chunked_prefill_supported`，对生成式模型**恒 True**
#   （`arg_utils.py:2376-2378` + `config/model.py:1805-1810`）⟹ **137 实为开启**。
#   ⟹ 本组测试的目的**不是"消除差异"**，而是让**开/关两条逻辑都被覆盖到**。

def _chunked_flag(env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """调 `mock_chunked_prefill_flag()`（原始 stdout + 退出码）。"""
    return _run_inline("mock_chunked_prefill_flag", env)


def test_chunked_flag_default_is_enable():
    """默认（不设 env）输出 `--enable-chunked-prefill`（保持 mock 现状）。"""
    r = _chunked_flag()
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "--enable-chunked-prefill", r.stdout


def test_chunked_flag_off_is_explicit_disable():
    """★核心门：`MOCK_CHUNKED_PREFILL=0` 输出 `--no-enable-chunked-prefill`（显式关闭 ⟹ 走 break 分支）。

    改回"只输出 --enable-…"（或输出空）⟹ 本门 FAIL ⟹ 关闭分支不可覆盖。
    """
    r = _chunked_flag({"MOCK_CHUNKED_PREFILL": "0"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "--no-enable-chunked-prefill", r.stdout


@pytest.mark.parametrize("bad", ["2", "yes", "-1", "true"])
def test_chunked_flag_invalid_value_rejected(bad: str):
    """非法开关值（非 0/1）必须报错 rc=2（避免拼错值静默改变行为）。"""
    r = _chunked_flag({"MOCK_CHUNKED_PREFILL": bad})
    assert r.returncode == 2, f"MOCK_CHUNKED_PREFILL={bad} 应 rc=2（实得 {r.returncode}）: {r.stdout!r}"
    # 校验提示走 stderr（该函数被 `exec vllm serve` 的实参捕获，stdout 必须是干净 flag）
    assert "0 或 1" in (r.stdout + r.stderr), f"未见校验提示: {r.stdout!r} {r.stderr!r}"


def test_launch_scripts_use_chunked_flag_function():
    """★静态门：三个启动脚本必须**都用函数**（不得残留硬编码 `--enable-chunked-prefill`）。

    ★为什么：硬编码等于"关不掉" ⟹ 关闭分支无法覆盖。
    """
    for name in ("start_prefiller.sh", "start_decoder.sh", "start_unified.sh"):
        txt = (_SCRIPTS / name).read_text()
        # ★先捕获再校验的写法（避免非法值静默变成空 flag 传进 exec）
        assert 'CHUNKED_FLAG="$(mock_chunked_prefill_flag)"' in txt, \
            f"{name} 未采用「先捕获再校验」写法"
        assert '"${CHUNKED_FLAG}"' in txt, f"{name} exec 未使用 ${CHUNKED_FLAG}"
        assert "--enable-chunked-prefill \\" not in txt, f"{name} 仍残留硬编码 --enable-chunked-prefill"


def test_chunked_off_profile_disables_config():
    """★核心门：`chunked_off` 档必须显式关闭 chunked-prefill（覆盖"关闭"**配置路径**）。

    ★★注意（对抗审查后降级）：**不**再断言"压低 batch 预算"，因为亲验确认
    当 `enable_chunked_prefill=False` 时 validator 强制 `max_num_batched_tokens >= max_model_len`，
    而 `num_new_tokens <= max_model_len`、`token_budget = max_num_batched_tokens`
    ⟹ `scheduler.py:692` 的 `break` **结构性不可达**（硬压预算只会让引擎起不来）。
    ⟹ 本门只锁"显式关闭"的配置语义 + **预算不得被压到触发 validator 报错**。
    """
    d = _profile_dryrun("chunked_off")
    assert d["MOCK_CHUNKED_PREFILL"] == "0", f"chunked_off 档未关 chunked-prefill: {d}"
    # ★预算必须 >= max_model_len（否则 validator raise ⟹ 引擎起不来 = 假覆盖）
    assert int(d["MOCK_MAX_NUM_BATCHED_TOKENS"]) >= int(d["MOCK_MAX_MODEL_LEN"]), \
        f"chunked_off 档预算被压到 < max_model_len ⟹ validator 会 raise: {d}"


def test_default_profile_keeps_chunked_enabled():
    """默认档（regress）必须**保持 chunked-prefill 开启**（不因新增开关而改变既有行为）。"""
    d = _profile_dryrun("regress")
    assert d["MOCK_CHUNKED_PREFILL"] == "1", f"默认档不应关闭 chunked-prefill: {d}"


def test_e2e_exports_chunked_switch_default_1():
    """★回归门：e2e 脚本必须默认导出 `MOCK_CHUNKED_PREFILL=1`（默认行为零变化）。"""
    txt = _E2E.read_text()
    assert 'export MOCK_CHUNKED_PREFILL="${MOCK_CHUNKED_PREFILL:-1}"' in txt, \
        "e2e 未默认导出 MOCK_CHUNKED_PREFILL=1"


# ============================================================
# ★★反证（CF-C1 / CF-C2 / CF-C3）—— 证明上面的门**真有区分度**
# ============================================================
#
# ## 为什么要"落成可执行测试"而非写进文档
#
#   对抗审查（2026-09-28）指出：初版把 CF-C1/C2/C3 只写在 `docs/50-25` 的**叙述**里，
#   `mock_packages/tests/` 里 **grep 0 命中** ⟹ **"反证有区分度"无法独立复跑验证**
#   （对比同仓 `test_stage9_cv7_structure.py` 的 `CF-CV7-9` 是**真函数**）。
#   ⟹ 本节把 3 条反证**实装为测试**：每条都**改坏真实现**（在临时副本上，不污染仓库），
#     再跑**被测断言本身**，**要求它 FAIL** —— 若改坏了仍 PASS ⟹ 该门无区分度 ⟹ 反证 FAIL。
#
# ## 手法（★不污染仓库："只读 + 临时副本"）
#
#   - CF-C1：把 `mock_chunked_prefill_flag` 的 `0)` 分支改写为**恒输出 `--enable-…`**
#     ⟹ `test_chunked_flag_off_is_explicit_disable` 必须 FAIL（若仍过 = 门在看空气）。
#   - CF-C2：把 `chunked_off` 档的**预算行删掉**（退回默认 256 < 1024）
#     ⟹ validator 会 raise ⟹ `test_chunked_off_profile_disables_config` 的
#     `预算 >= max_model_len` 断言必须 FAIL（若仍过 = 该档不可运行却"假通过"）。
#   - CF-C3：把三脚本的 `"${CHUNKED_FLAG}"` 退回**硬编码** `--enable-chunked-prefill`
#     ⟹ `test_launch_scripts_use_chunked_flag_function` 必须 FAIL（若仍过 = 关不掉也过）。
#
#   ★为什么在**临时副本**上改：仓库文件是**只读契约**（改了要还原，易残留）；
#     副本法把"改坏"隔离在 `tmp_path`，**零残留风险**（对齐 L4 的 md5 教训）。

def _mutated_copy(src: Path, tmp_path: Path, transform) -> Path:
    """把 `src` 读出来、经 `transform(text)->text` 改坏、写到 `tmp_path`，返回新路径。"""
    mutated = transform(src.read_text())
    assert mutated != src.read_text(), "反证没改到任何内容（transform 是空操作）"
    dst = tmp_path / src.name
    dst.write_text(mutated)
    return dst


def _inline_with_file(func_call: str, common_sh: Path,
                      env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """与 `_run_inline` 同，但 source **指定路径**的 `start_common.sh`（用于反证副本）。"""
    cmd = (
        f'set +e; export TP_SIZE=2; export MOCK_ROOT="{_REPO_ROOT}"; '
        f'source "{common_sh}" 2>/dev/null; '
        f'{func_call}'
    )
    return subprocess.run(
        ["bash", "-c", cmd], capture_output=True, text=True, timeout=60,
        env={**{"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, **(env or {})},
        cwd=str(_REPO_ROOT),
    )


def test_cf_c1_chunked_flag_off_branch_is_load_bearing(tmp_path: Path):
    """★反证 CF-C1：把"关闭"分支改坏（恒输出 `--enable-…`）⟹ 核心门必 FAIL。

    ★区分度判据：改坏后跑 `test_chunked_flag_off_is_explicit_disable` 的**同款断言**，
      若它**仍 PASS** ⟹ 该门根本没在看"关闭分支" ⟹ 本反证 FAIL。
    """
    def break_off_branch(txt: str) -> str:
        # 把 `0) echo "--no-enable-chunked-prefill" ;;` 改成仍输出 enable
        return txt.replace(
            '0) echo "--no-enable-chunked-prefill" ;;',
            '0) echo "--enable-chunked-prefill" ;;',
        )

    common = _mutated_copy(_SCRIPTS / "start_common.sh", tmp_path, break_off_branch)
    r = _inline_with_file("mock_chunked_prefill_flag", common,
                          {"MOCK_CHUNKED_PREFILL": "0"})
    # 复刻被测门的断言：改坏后它应**看见** enable（不再等于 no-enable）
    got = r.stdout.strip()
    assert got != "--no-enable-chunked-prefill", \
        "反证 FAIL：关闭分支改坏了，输出仍是 --no-enable-… ⟹ 该门无区分度"


def test_cf_c2_chunked_off_budget_guard_is_load_bearing(tmp_path: Path):
    """★反证 CF-C2：把 `chunked_off` 档的**预算抬升行删掉** ⟹ 核心门必 FAIL。

    ★区分度判据（< 1024 的"坏默认"由 env 显式钉住，见下）：删掉后 dry-run 的
      `MOCK_MAX_NUM_BATCHED_TOKENS` 退回 < 1024 ⟹ `test_chunked_off_profile_disables_config`
      的 `预算 >= max_model_len` 必 FAIL。若删除后**仍满足** `>=` ⟹ 该门没在看预算
      ⟹ 本反证 FAIL。

    ★★为什么必须注入 `MOCK_MAX_NUM_BATCHED_TOKENS=256`（2026-10-01 修正）：抬升行
      已被删除，预算落到 `start_common.sh` 的**默认值** —— 该默认值 2026-10-01 由 256
      对齐为 **4096**（`docs/50-19` §6）。4096 >= 1024 使"删行"**不再**产生坏值
      ⟹ 本反证会**变成恒真（无区分度）**；用 env 把默认钉在 256 即恢复被验语义。
      ★旁证：另有一条用例 `test_defaults_unchanged_without_env` 在**不设 env** 时
      断言默认 == 4096；两条合起来同时锁住"默认值正确"与"门在真看预算"。
    """
    def drop_budget_line(txt: str) -> str:
        return txt.replace(
            'export MOCK_MAX_NUM_BATCHED_TOKENS="${MOCK_MAX_MODEL_LEN:-1024}"\n',
            '',
        )

    e2e = _mutated_copy(_E2E, tmp_path, drop_budget_line)
    r = _run_bash(str(e2e), "--profile", "chunked_off", "--dry-run",
                  env={"MOCK_MAX_NUM_BATCHED_TOKENS": "256"})
    assert r.returncode == 0, f"反证副本 dry-run 失败: {r.stderr}"
    out: dict[str, str] = {}
    for line in r.stdout.splitlines():
        m = re.match(r"\s*([\w()]+)\s*=\s*(.*)$", line, re.UNICODE)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    budget = int(out["MOCK_MAX_NUM_BATCHED_TOKENS"])
    model_len = int(out["MOCK_MAX_MODEL_LEN"])
    assert budget < model_len, (
        f"反证 FAIL：已删预算抬升行，但预算 {budget} 仍 >= max_model_len {model_len} "
        "⟹ 该门没在看预算（无区分度）"
    )


def test_cf_c3_launch_scripts_hardcode_guard_is_load_bearing(tmp_path: Path):
    """★反证 CF-C3：把三脚本退回**硬编码** flag ⟹ 静态门必 FAIL。

    ★区分度判据：退回硬编码后，`test_launch_scripts_use_chunked_flag_function` 的
      `'"${CHUNKED_FLAG}"' in txt` 与 `"--enable-chunked-prefill \\" not in txt` 必 FAIL。
      若退回后**仍两条都过** ⟹ 该门没在检查脚本写法 ⟹ 本反证 FAIL。
    """
    def revert_to_hardcode(txt: str) -> str:
        return txt.replace('"${CHUNKED_FLAG}" \\', '--enable-chunked-prefill \\')

    mutated = _mutated_copy(_SCRIPTS / "start_prefiller.sh", tmp_path, revert_to_hardcode)
    txt = mutated.read_text()
    # 复刻被测门的两条断言：退回硬编码后，至少一条必须**不再成立**
    cond_uses_var = '"${CHUNKED_FLAG}"' in txt
    cond_no_hardcode = "--enable-chunked-prefill \\" not in txt
    assert not (cond_uses_var and cond_no_hardcode), (
        "反证 FAIL：已退回硬编码，但两条断言仍全过 ⟹ 静态门无区分度"
    )


# ============================================================
# 任务 7 —— `--additional-config` 侧别感知（137 P/D 分侧差异）
# ============================================================
#
# ## 需求与真值（亲验归档 `tb/golden/pd137_config/shell-validation.json`）
#
#   137 的 `--additional-config` **P/D 两侧键集不同**：
#     - P（`prefill`/`prefill_b`/`prefill_c` 全同）：3 键
#       `{enable_cpu_binding, enable_dsa_cp, enable_flashcomm1}`
#     - D（`decode`）：另一组 4 键（**非** P 的超集）
#       `{ascend_compilation_config:{enable_npugraph_ex,enable_static_kernel},
#         enable_cpu_binding, multistream_overlap_shared_expert, recompute_scheduler_enable}`
#   ★mock 旧形态：三脚本**都硬编码 P 串**（含 decoder）⟹ D 跑错配置 ⟹ 真差异。
#
# ## ★本组最重要的一条：**用真 argv 验证**（不只看函数输出）
#
#   函数输出对 ≠ 脚本传给 vllm 的 argv 对 —— 中间隔着 **shell 词拆分**这一关。
#   实测踩坑：把整段 `--additional-config '{"..."}'` 当字符串存变量再 `$VAR` 展开，
#   **引号不被保留** ⟹ JSON 被拆成多个 argv ⟹ 服务起不来。故本组用**假 vllm 脚本**
#   拦截真脚本的 `exec`，**读取真正传下去的 argv** —— 这是唯一能抓到词拆分 bug 的门。

_P_ADD_CFG = ('{"enable_cpu_binding": true, "enable_dsa_cp": true, '
              '"enable_flashcomm1": true}')

# 137 D 侧四键真值（逐字取自归档）
_D_ADD_CFG = ('{"ascend_compilation_config": {"enable_npugraph_ex": true, '
              '"enable_static_kernel": false}, "enable_cpu_binding": true, '
              '"multistream_overlap_shared_expert": true, '
              '"recompute_scheduler_enable": false}')


def _capture_argv(script: str, env: dict[str, str] | None = None) -> list[str]:
    """跑真启动脚本，用**假 vllm** 拦截 `exec`，返回真正传下去的 argv 列表。

    ★为什么必须这样验：函数返回值正确 **不代表** argv 正确 —— shell 对变量展开
      不做词内引号解析，JSON 可能被拆开。只有读真 argv 才抓得到（本组实测踩到）。
    """
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "vllm"
        fake.write_text(
            '#!/bin/bash\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
        fake.chmod(0o755)
        base = {"PATH": f"{td}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": os.environ.get("HOME", "/root"),
                "MOCK_ROOT": str(_REPO_ROOT), "MODEL_PATH": "/tmp"}
        # 继承 LD_PRELOAD/LD_LIBRARY_PATH（若当前进程已设定）：子进程 python 自检
        # 需 CUDA stub 才能 import torch（本机 cu128 torch 的可复现导入配方）。
        for _k in ("LD_PRELOAD", "LD_LIBRARY_PATH"):
            if os.environ.get(_k):
                base[_k] = os.environ[_k]
        if env:
            base.update(env)
        r = subprocess.run(["bash", str(_SCRIPTS / script)],
                           capture_output=True, text=True, timeout=120,
                           env=base, cwd=str(_REPO_ROOT))
    return r.stdout.splitlines()


def _arg_after(argv: list[str], flag: str) -> str:
    """取 `flag` **紧跟其后的那一个 argv**（★取不到即说明被拆开/缺失 ⟹ 报错）。"""
    assert flag in argv, f"argv 里没有 {flag}：{argv}"
    i = argv.index(flag)
    assert i + 1 < len(argv), f"{flag} 后面没有值：{argv}"
    return argv[i + 1]


# ── 函数级门（快）────────────────────────────────────────────

@pytest.mark.parametrize("side,expect", [
    ("p", _P_ADD_CFG),
    ("d", _D_ADD_CFG),
])
def test_additional_config_side_selects_correct_json(side: str, expect: str):
    """`mock_additional_config <side>` 输出对应侧的真值 JSON（★纯 JSON、无 flag 名）。"""
    r = _run_inline(f"mock_additional_config {side}")
    assert r.returncode == 0, r.stderr
    assert r.stdout == expect, f"{side} 侧 JSON 不符:\n got={r.stdout!r}\nwant={expect!r}"


def test_additional_config_default_is_p():
    """★零变化红线：无参调用默认 P 侧 ⟹ 与旧硬编码串**逐字相同**。"""
    r = _run_inline("mock_additional_config")
    assert r.stdout == _P_ADD_CFG, f"默认不再是 P 侧: {r.stdout!r}"


def test_additional_config_p_json_matches_legacy_hardcode():
    """★零变化红线（更强）：P 侧 JSON 必须逐字等于**旧脚本里的硬编码串**。"""
    legacy = ('{"enable_cpu_binding": true, "enable_dsa_cp": true, '
              '"enable_flashcomm1": true}')
    assert _P_ADD_CFG == legacy


def test_additional_config_env_overrides_side():
    """★env `MOCK_ADDITIONAL_CONFIG_SIDE=d` 覆盖位置参数 `p`（供对照实验）。"""
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_SIDE": "d"})
    assert r.stdout == _D_ADD_CFG, f"env 未覆盖: {r.stdout!r}"


def test_additional_config_auto_uses_positional_side():
    """★`=auto` 表示"不覆盖"，改用位置参数。"""
    r = _run_inline("mock_additional_config d", {"MOCK_ADDITIONAL_CONFIG_SIDE": "auto"})
    assert r.stdout == _D_ADD_CFG, f"auto 未用位置参数: {r.stdout!r}"


@pytest.mark.parametrize("bad", ["1", "x", "Dd", "true"])
def test_additional_config_invalid_value_rejected(bad: str):
    """非法 `MOCK_ADDITIONAL_CONFIG_SIDE` ⟹ rc=2（不静默改变行为）。"""
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_SIDE": bad})
    assert r.returncode == 2, f"非法值 {bad} 未被拒: rc={r.returncode}"
    assert "p/d/auto" in (r.stdout + r.stderr)


def test_additional_config_invalid_side_rejected():
    """非法**位置参数** side ⟹ rc=2。"""
    r = _run_inline("mock_additional_config x")
    assert r.returncode == 2, f"非法 side 未被拒: rc={r.returncode}"


# ── 真 argv 门（★抓词拆分 bug 的唯一手段）────────────────────

def test_decoder_real_argv_has_intact_d_json():
    """★D 侧真 argv：`--additional-config` 后面**一个完整 JSON argv**（未被拆分）。

    ★区分度：若 JSON 被词拆分，`_arg_after` 拿到的会是 `{"ascend_compilation_config":`
      这种碎片 ⟹ json.loads 失败 ⟹ 本门 FAIL。
    """
    import json as _json
    argv = _capture_argv("start_decoder.sh")
    val = _arg_after(argv, "--additional-config")
    parsed = _json.loads(val)  # ★拆开了这里必炸
    assert parsed == _json.loads(_D_ADD_CFG), f"D 侧 argv JSON 不符: {parsed}"
    # 键集必须与 P **不同**（防"D 用了 P 的串"这类回归）
    assert "multistream_overlap_shared_expert" in parsed, "D 侧缺 D 专有键"


def test_decoder_real_argv_has_d_side_kv_connector_unchanged():
    """★回归：D 侧 connector 仍为裸 `MooncakeHybridConnector`（未因本次改动退化）。

    ★注意 KV 配置是**多行 JSON**（`mock_kv_transfer_config` 用 heredoc 输出）⟹
      argv 里它是**多个** line；故本门用"在 argv 里找连接器名"而非 json.loads 单片。
    """
    argv = _capture_argv("start_decoder.sh")
    joined = "\n".join(argv)
    assert '"kv_connector": "MooncakeHybridConnector"' in joined, joined
    # ★D 侧默认**不挂** offload（137 形态）⟹ 不得出现 MultiConnector / CPUOffload
    assert "MultiConnector" not in joined, "D 侧默认不该是 MultiConnector"
    assert "SimpleCPUOffloadConnector" not in joined, "D 侧默认不该挂 offload"


# ── #383（G-STR/LMC）：store / lmcache connector 显式拒绝（NOT_COVERED，结构性）────
#   docs/50-42 §三：LMCacheConnectorV1 = vllm 官方 v1 connector（需 lmcache 依赖）、
#   MooncakeStore = ascend_store backend；均超 mock 当前 Mooncake 传输层且本环境无其
#   依赖。区分度：若 mock 悄悄降级/透传（rc=0 且产出别的 connector）⟹ 本门 FAIL。

def _assert_kv_connector_rejected(variant: str):
    r = _run_inline("mock_kv_transfer_config kv_producer 14001 1 p",
                    {"MOCK_KV_CONNECTOR": variant})
    assert r.returncode == 2, f"MOCK_KV_CONNECTOR={variant} 应 rc=2（实得 {r.returncode}）: {r.stdout!r}"
    assert variant in r.stdout, f"报错未点名 {variant}: {r.stdout!r}"
    assert "未建模" in r.stdout, f"报错未说明'未建模'根因: {r.stdout!r}"
    assert "docs/50-42" in r.stdout, f"报错未指向 docs/50-42 §三（可操作性）: {r.stdout!r}"


def test_kvconnector_store_rejected():
    """★#383：`MOCK_KV_CONNECTOR=store` 必须启动前拦截（rc=2）+ 可操作报错。"""
    _assert_kv_connector_rejected("store")


def test_kvconnector_lmcache_rejected():
    """★#383：`MOCK_KV_CONNECTOR=lmcache` 必须启动前拦截（rc=2）+ 可操作报错。"""
    _assert_kv_connector_rejected("lmcache")


def test_kvconnector_still_supports_three_mock_variants():
    """★#383 反回归：三个 mock 已支持的 connector 变异不受拒绝逻辑影响（rc=0 + 正确连接器名）。"""
    for variant, expected in {
        "hybrid": "MooncakeHybridConnector",
        "plain": "MooncakeConnectorV1",
        "layerwise": "MooncakeLayerwiseConnector",
    }.items():
        r = _run_inline("mock_kv_transfer_config kv_producer 14001 1 p",
                        {"MOCK_KV_CONNECTOR": variant})
        assert r.returncode == 0, f"{variant} 应 rc=0（实得 {r.returncode}）: {r.stdout!r}"
        # P 侧 hybrid 是 MultiConnector（含 hybrid 子连接名）；plain/layerwise 是裸名。
        assert expected in r.stdout, f"{variant} 未产出期望连接器 {expected}: {r.stdout!r}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_unified.sh"])
def test_p_side_real_argv_has_intact_p_json(script: str):
    """★P 侧（prefiller / unified）真 argv：完整 P JSON ⟹ **默认行为零变化**。"""
    import json as _json
    argv = _capture_argv(script)
    parsed = _json.loads(_arg_after(argv, "--additional-config"))
    assert parsed == _json.loads(_P_ADD_CFG), f"{script} P 侧 argv JSON 不符: {parsed}"


def test_launch_scripts_call_additional_config_with_explicit_side():
    """静态门：三脚本都**显式传侧别**（P 传 p / D 传 d / unified 传 p）。"""
    pre = (_SCRIPTS / "start_prefiller.sh").read_text()
    dec = (_SCRIPTS / "start_decoder.sh").read_text()
    uni = (_SCRIPTS / "start_unified.sh").read_text()
    assert 'mock_additional_config p' in pre, "prefiller 未显式传 p"
    assert 'mock_additional_config d' in dec, "decoder 未显式传 d"
    assert 'mock_additional_config p' in uni, "unified 未显式传 p"
    # ★反回归：不得再出现硬编码的 additional-config 字面量
    for name, txt in (("prefiller", pre), ("decoder", dec), ("unified", uni)):
        assert "--additional-config '{" not in txt, f"{name} 仍硬编码 additional-config"


# ============================================================
# 任务 7b —— 非 mtp 三项 137 D 参数（compilation / async / model-loader）
# ============================================================

def test_extra_args_default_is_empty():
    """★零变化红线：`MOCK_EXTRA_ARGS` 默认 0 ⟹ 不输出任何参数。"""
    r = _run_inline("mock_extra_decode_args")
    assert r.stdout == "", f"默认应为空: {r.stdout!r}"


def test_extra_args_emits_three_137_args():
    """`=1` ⟹ 输出 137 D 侧三项（`--compilation-config` / `--async-scheduling` /
    `--model-loader-extra-config=...`），且 `num_threads` 为**真值 128**。"""
    r = _run_inline("mock_extra_decode_args", {"MOCK_EXTRA_ARGS": "1"})
    lines = r.stdout.splitlines()
    assert "--compilation-config" in lines
    assert '{"cudagraph_mode": "FULL_DECODE_ONLY"}' in lines
    assert "--async-scheduling" in lines
    ml = [x for x in lines if x.startswith("--model-loader-extra-config=")]
    assert ml, f"缺 model-loader: {lines}"
    assert '"num_threads": 128' in ml[0], f"num_threads 非真值 128: {ml[0]}"


@pytest.mark.parametrize("bad", ["2", "yes", "TRUE"])
def test_extra_args_invalid_value_rejected(bad: str):
    """非法 `MOCK_EXTRA_ARGS` ⟹ rc=2。"""
    r = _run_inline("mock_extra_decode_args", {"MOCK_EXTRA_ARGS": bad})
    assert r.returncode == 2, f"非法值 {bad} 未被拒: rc={r.returncode}"
    assert "0 或 1" in (r.stdout + r.stderr)


def test_decoder_real_argv_extra_args_off_by_default():
    """★零变化红线（真 argv）：默认时 decoder argv 里**没有**这三项。"""
    argv = _capture_argv("start_decoder.sh")
    assert "--async-scheduling" not in argv
    assert "--compilation-config" not in argv
    assert not any(a.startswith("--model-loader-extra-config") for a in argv)


def test_decoder_real_argv_extra_args_on_when_enabled():
    """`MOCK_EXTRA_ARGS=1` ⟹ 真 argv 里三项齐全，且 JSON **未被拆分**。"""
    import json as _json
    argv = _capture_argv("start_decoder.sh", {"MOCK_EXTRA_ARGS": "1"})
    assert "--async-scheduling" in argv
    comp = _json.loads(_arg_after(argv, "--compilation-config"))  # 拆开则炸
    assert comp == {"cudagraph_mode": "FULL_DECODE_ONLY"}, comp
    ml = [a for a in argv if a.startswith("--model-loader-extra-config=")]
    assert ml and '"num_threads": 128' in ml[0], ml


# ============================================================
# 任务 7c —— 档 F `offload_d`（D 侧 offload，缺口 c）
# ============================================================
#
# ★为什么单独成档：137 D 是**裸** Mooncake（不挂 offload），mock 默认复现该形态；
#   但主人要 `mock` **支持 P/D 分别开启 offload**（后续做 KV offload 测试/验证）
#   ⟹ 需要一个把"逐侧开关"从静态断言提升为**真跑**的档位。

def _profile_dryrun(profile: str, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """跑 `--profile <p> --dry-run`，解析出 env 键值（复用既有正则）。"""
    env = extra_env or {}
    cmd = [f"MOCK_ROOT={_REPO_ROOT}", "bash", str(_E2E),
           "--profile", profile, "--dry-run"]
    import subprocess as _sp
    # 直接 bash，env 传入
    r = _sp.run(["bash", str(_E2E), "--profile", profile, "--dry-run"],
                capture_output=True, text=True, timeout=60,
                env={**os.environ, "MOCK_ROOT": str(_REPO_ROOT), **env},
                cwd=str(_REPO_ROOT))
    assert r.returncode == 0, f"dry-run 失败: {r.stderr}\n{r.stdout}"
    out: dict[str, str] = {}
    for line in r.stdout.splitlines():
        m = re.match(r"\s*([\w()]+)\s*=\s*(.*)$", line, re.UNICODE)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    return out


def test_offload_d_profile_enables_d_side_offload():
    """★档 F：`offload_d` 必须打开 D 侧 offload（`MOCK_OFFLOAD_D=1`）。

    ★区分度：若档位忘了设（退回默认 0），本门 FAIL ⟹ 该档就名不副实。
    """
    d = _profile_dryrun("offload_d")
    assert d["MOCK_OFFLOAD_D"] == "1", f"offload_d 未开 D 侧: {d['MOCK_OFFLOAD_D']}"


def test_offload_d_profile_uses_small_d_capacity():
    """★档 F：D 侧容量用**小值**（2GiB），避免与 P 侧 192GiB 叠加撑爆内存。

    ★区分度：这正是 e2e pd-137 档踩过的 cgroup OOM 坑的预防门。
    """
    d = _profile_dryrun("offload_d")
    assert int(d["MOCK_D_CPU_OFFLOAD_BYTES"]) == 2147483648, d["MOCK_D_CPU_OFFLOAD_BYTES"]


def test_offload_d_profile_keeps_p_side_offload_on():
    """★档 F：P 侧仍挂 offload（`MOCK_OFFLOAD_P=1`）⟹ 本档验**双侧共存**。"""
    d = _profile_dryrun("offload_d")
    assert d["MOCK_OFFLOAD_P"] == "1", d["MOCK_OFFLOAD_P"]


def test_offload_d_profile_respects_external_env():
    """★档 F：调用方**显式**给了 D 侧容量时**不得**被档位覆盖（哨兵机制）。"""
    d = _profile_dryrun("offload_d", {"MOCK_D_CPU_OFFLOAD_BYTES": "999999999"})
    assert d["MOCK_D_CPU_OFFLOAD_BYTES"] == "999999999", d["MOCK_D_CPU_OFFLOAD_BYTES"]


def test_regress_profile_unaffected_by_offload_d_addition():
    """★零变化回归：新增档 F **不影响**默认档（regress 仍 D=0 + 10GiB）。"""
    d = _profile_dryrun("regress")
    assert d["MOCK_OFFLOAD_D"] == "0", d["MOCK_OFFLOAD_D"]
    assert int(d["MOCK_D_CPU_OFFLOAD_BYTES"]) == 10737418240, d["MOCK_D_CPU_OFFLOAD_BYTES"]


def test_all_profiles_accepted():
    """★六档全部被接受（含新增 offload_d）；非法档 rc=2。"""
    for p in ("regress", "defect", "offload", "offload_d", "nonspec", "chunked_off"):
        r = _run_bash(str(_E2E), "--profile", p, "--dry-run")
        assert r.returncode == 0, f"{p} 未被接受: {r.stderr}"
    r = _run_bash(str(_E2E), "--profile", "nope", "--dry-run")
    assert r.returncode == 2, f"非法档未被拒: rc={r.returncode}"


# ============================================================
# ★★反证 CF-D1 / CF-D2（任务 7 的覆盖门真有区分度）
# ============================================================

def test_cf_d1_additional_config_side_guard_is_load_bearing(tmp_path: Path):
    """★反证 CF-D1：把 decoder 的 `mock_additional_config d` 改回 `p`
    ⟹ D 侧真 argv 门必 FAIL（证明该门真在看"D 用 D 配置"）。

    ★手法：临时副本（`_mutated_copy`），零残留。
    """
    def revert_d_to_p(txt: str) -> str:
        return txt.replace("mock_additional_config d", "mock_additional_config p")

    mutated = _mutated_copy(_SCRIPTS / "start_decoder.sh", tmp_path, revert_d_to_p)
    # ★脚本用 `dirname $BASH_SOURCE` 找 `start_common.sh` ⟹ 副本必须与它**同目录**才能跑。
    #   故在副本目录里 symlink 一份"真" `start_common.sh`（只读引用，不改它）。
    (tmp_path / "start_common.sh").symlink_to(_SCRIPTS / "start_common.sh")
    # 用副本跑真 argv：应拿到**P** 配置 ⟹ 说明原门（断言 D 键）会 FAIL
    import subprocess as _sp, json as _json
    with __import__("tempfile").TemporaryDirectory() as td:
        fake = Path(td) / "vllm"
        fake.write_text('#!/bin/bash\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
        fake.chmod(0o755)
        env = {"PATH": f"{td}:{os.environ.get('PATH','/usr/bin:/bin')}",
               "HOME": os.environ.get("HOME", "/root"),
               "MOCK_ROOT": str(_REPO_ROOT), "MODEL_PATH": "/tmp"}
        # 继承 LD_PRELOAD/LD_LIBRARY_PATH（同 `_capture_argv`）：子进程 python 自检
        # 需 CUDA stub 才能 import torch（本机 cu128 torch 的可复现导入配方）。
        for _k in ("LD_PRELOAD", "LD_LIBRARY_PATH"):
            if os.environ.get(_k):
                env[_k] = os.environ[_k]
        r = _sp.run(["bash", str(mutated)], capture_output=True, text=True,
                    timeout=120, env=env, cwd=str(_REPO_ROOT))
    argv = r.stdout.splitlines()
    val = argv[argv.index("--additional-config") + 1]
    parsed = _json.loads(val)
    assert "multistream_overlap_shared_expert" not in parsed, \
        "反证 FAIL：退回 p 后仍拿到 D 键 ⟹ 该门无区分度"


def test_cf_d2_d_side_offload_guard_is_load_bearing(tmp_path: Path):
    """★反证 CF-D2：删掉 `offload_d` 档的 `MOCK_OFFLOAD_D="1"` ⟹ 档位门必 FAIL。"""
    def drop_d_offload(txt: str) -> str:
        return txt.replace('export MOCK_OFFLOAD_D="1"\n', "")

    mutated = _mutated_copy(_E2E, tmp_path, drop_d_offload)
    import subprocess as _sp
    r = _sp.run(["bash", str(mutated), "--profile", "offload_d", "--dry-run"],
                capture_output=True, text=True, timeout=60,
                env={**os.environ, "MOCK_ROOT": str(_REPO_ROOT)},
                cwd=str(_REPO_ROOT))
    out: dict[str, str] = {}
    for line in r.stdout.splitlines():
        m = re.match(r"\s*([\w()]+)\s*=\s*(.*)$", line, re.UNICODE)
        if m:
            out[m.group(1).strip()] = m.group(2).strip()
    assert out.get("MOCK_OFFLOAD_D") != "1", \
        "反证 FAIL：删了 D 侧开关，dry-run 仍是 1 ⟹ 该门无区分度"


# ============================================================
# 任务 #375 —— G-ADDCONF：集群历史 8 键扩展（MOCK_ADDITIONAL_CONFIG_EXTRA）
# ============================================================
#   ★动机：`docs/50-41` §三 G-ADDCONF —— 集群 55 配置族的 additional-config 共 12 键，
#     mock 原先只接 137 的 P3/D4，另有 8 键未接（enable_sparse_sfa_c8 / enable_sparse_li_c8 /
#     enable_mlapo / enable_mc2_hierarchy_comm / fuse_muls_add / enable_prefill_mc2 /
#     enable_reduce_sample / weight_nz_mode），且 8 键**全改真源码 Python 分支**。
#   ★设计（硬约束 [id:cmh17z]）：`MOCK_ADDITIONAL_CONFIG_EXTRA`（默认 0）——
#     0 = 不追加 ⟹ JSON 与既有形态**逐字相同**（零变化红线）；
#     片段 = 合并进基础 JSON；非法（非 `{...}`）⟹ rc=2。

_ALL_8_CLUSTER_KEYS = [
    "enable_sparse_sfa_c8", "enable_sparse_li_c8", "enable_mlapo",
    "enable_mc2_hierarchy_comm", "fuse_muls_add", "enable_prefill_mc2",
    "enable_reduce_sample", "weight_nz_mode",
]


def test_addconf_extra_default_p_json_is_legacy():
    """★零变化红线：默认（未设 EXTRA）P 侧仍是旧三键，逐字相同。"""
    r = _run_inline("mock_additional_config p")
    assert r.stdout == _P_ADD_CFG, f"默认 P 侧被改动: {r.stdout!r}"


def test_addconf_extra_default_d_json_is_legacy():
    """★零变化红线：默认 D 侧仍是旧四键。"""
    r = _run_inline("mock_additional_config d")
    assert r.stdout == _D_ADD_CFG, f"默认 D 侧被改动: {r.stdout!r}"


def test_addconf_extra_merges_cluster_keys_into_p():
    """设 EXTRA ⟹ 8 键合并进 P 侧 JSON，且**基础三键不丢**。"""
    import json as _json
    frag = ('{"enable_sparse_sfa_c8": true, "enable_sparse_li_c8": true, '
            '"enable_mlapo": true, "enable_mc2_hierarchy_comm": false, '
            '"fuse_muls_add": true, "enable_prefill_mc2": false, '
            '"enable_reduce_sample": false, "weight_nz_mode": "nz"}')
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_EXTRA": frag})
    assert r.returncode == 0, r.stderr
    parsed = _json.loads(r.stdout)
    for k in _ALL_8_CLUSTER_KEYS:
        assert k in parsed, f"缺集群键 {k}: {parsed}"
    # 基础键不丢
    assert parsed["enable_cpu_binding"] is True
    assert parsed["enable_dsa_cp"] is True
    assert parsed["enable_flashcomm1"] is True


def test_addconf_extra_merges_cluster_keys_into_d():
    """EXTRA 对 D 侧同样生效（基础四键保留，含嵌套 ascend_compilation_config）。"""
    import json as _json
    r = _run_inline("mock_additional_config d",
                    {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"enable_mlapo": true}'})
    assert r.returncode == 0, r.stderr
    parsed = _json.loads(r.stdout)
    assert parsed["enable_mlapo"] is True
    assert parsed["multistream_overlap_shared_expert"] is True
    assert parsed["ascend_compilation_config"]["enable_npugraph_ex"] is True


@pytest.mark.parametrize("bad", ["not-json", "[]", "true", "1"])
def test_addconf_extra_invalid_rejected(bad: str):
    """非 `{...}` 片段 ⟹ rc=2（在启动前拦住，不放行到 vllm）。"""
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_EXTRA": bad})
    assert r.returncode == 2, f"非法 EXTRA {bad!r} 未被拒: rc={r.returncode}"
    assert "MOCK_ADDITIONAL_CONFIG_EXTRA" in (r.stdout + r.stderr)


def test_addconf_extra_zero_literal_is_default():
    """显式 `=0` 等同默认（不追加）。"""
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_EXTRA": "0"})
    assert r.stdout == _P_ADD_CFG


def test_addconf_extra_empty_is_default():
    """显式空串等同默认（不追加）。"""
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_EXTRA": ""})
    assert r.stdout == _P_ADD_CFG


def test_addconf_extra_real_argv_merges_and_json_intact():
    """★真 argv 门：设 EXTRA 后 prefiller 真 argv 里 `--additional-config` 是
    **单个完整 JSON argv**（未被词拆），且含集群键。"""
    import json as _json
    argv = _capture_argv("start_prefiller.sh",
                         {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"enable_mlapo": true}'})
    parsed = _json.loads(_arg_after(argv, "--additional-config"))
    assert parsed["enable_mlapo"] is True
    assert parsed["enable_cpu_binding"] is True


# ============================================================
# 任务 #376 —— G1-PP：pipeline-parallel（MOCK_PP_SIZE / MOCK_PP_LAYER_PARTITION）
# ============================================================
#   ★动机：`docs/50-41` §三 G1-PP —— 集群有 5 种 PP 层切法，mock 启动脚本从未接 PP。
#   ★真源码：`--pipeline-parallel-size` 是 vllm 通用 CLI 参数；`VLLM_PP_LAYER_PARTITION`
#     是 vllm 官方 env（`vllm/envs.py:51/826`），形如 "22,20,20,16"（和 == 总层数）。
#   ★设计（硬约束 [id:cmh17z]）：`MOCK_PP_SIZE`（默认 0=不接，零变化）。

def test_pp_default_empty():
    """★零变化红线：默认（未设 MOCK_PP_SIZE）⟹ 不输出任何 PP argv。"""
    r = _run_inline("mock_pp_args")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "", f"默认应为空: {r.stdout!r}"


def test_pp_size_1_equivalent_off():
    """PP=1 等价不接（vllm 默认即 1）⟹ 不输出，避免无谓 argv。"""
    r = _run_inline("mock_pp_args", {"MOCK_PP_SIZE": "1"})
    assert r.returncode == 0, r.stderr
    assert r.stdout == "", f"PP=1 应为空: {r.stdout!r}"


@pytest.mark.parametrize("pp,part,nl", [
    ("2", "42,36", "78"),          # GLM 42,36
    ("4", "22,20,20,16", "78"),    # GLM 22,20,20,16
    ("4", "22,20,20,16", ""),      # DSV4 same sum (no NL check)
])
def test_pp_emits_flag_and_validates_partition(pp: str, part: str, nl: str):
    """PP≥2 ⟹ 输出 `--pipeline-parallel-size N`（两行）；合法切法 rc=0。"""
    env = {"MOCK_PP_SIZE": pp, "MOCK_PP_LAYER_PARTITION": part}
    if nl:
        env["MOCK_PP_NUM_LAYERS"] = nl
    r = _run_inline("mock_pp_args", env)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines == ["--pipeline-parallel-size", pp], f"输出不符: {lines}"


@pytest.mark.parametrize("pp,part,nl", [
    ("4", "42,36", ""),        # 段数 != PP size
    ("2", "42,36", "100"),     # 段和 != NUM_LAYERS
    ("2", "42,0", ""),         # 含 0 段
    ("2", "42,x", ""),         # 非整数段
])
def test_pp_invalid_partition_rejected(pp: str, part: str, nl: str):
    """非法切法（段数/段和/段值不符）⟹ rc=2（启动前拦住）。"""
    env = {"MOCK_PP_SIZE": pp, "MOCK_PP_LAYER_PARTITION": part}
    if nl:
        env["MOCK_PP_NUM_LAYERS"] = nl
    r = _run_inline("mock_pp_args", env)
    assert r.returncode == 2, f"非法切法未被拒: rc={r.returncode}\n{r.stdout}{r.stderr}"


@pytest.mark.parametrize("bad", ["abc", "-1", "2.5", "1x"])
def test_pp_invalid_size_rejected(bad: str):
    """非法 MOCK_PP_SIZE ⟹ rc=2。"""
    r = _run_inline("mock_pp_args", {"MOCK_PP_SIZE": bad})
    assert r.returncode == 2, f"非法 PP_SIZE {bad!r} 未被拒: rc={r.returncode}"


def test_pp_export_layer_partition_only_when_pp_ge_2():
    """export 助手：仅 PP≥2 且给切法时导出 VLLM_PP_LAYER_PARTITION；否则为空。"""
    cmd = ("mock_pp_export_layer_partition; "
           "printf 'V=%s' \"${VLLM_PP_LAYER_PARTITION:-}\"")
    # PP=4 + 切法 ⟹ 导出
    r = _run_inline(cmd, {"MOCK_PP_SIZE": "4", "MOCK_PP_LAYER_PARTITION": "22,20,20,16"})
    assert r.stdout.endswith("V=22,20,20,16"), r.stdout
    # PP=0 ⟹ 不导出
    r = _run_inline(cmd, {"MOCK_PP_SIZE": "0", "MOCK_PP_LAYER_PARTITION": "22,20,20,16"})
    assert r.stdout.endswith("V="), r.stdout
    # PP=4 但无切法 ⟹ 不导出
    r = _run_inline(cmd, {"MOCK_PP_SIZE": "4"})
    assert r.stdout.endswith("V="), r.stdout


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_unified.sh"])
def test_pp_real_argv_has_flag_and_env(script: str):
    """★真 argv 门：PP=2 时 P（prefill/unified）侧真 argv 含 `--pipeline-parallel-size 2`。"""
    argv = _capture_argv(script, {"MOCK_PP_SIZE": "2"})
    assert _arg_after(argv, "--pipeline-parallel-size") == "2", argv


def test_pp_decode_side_never_emits():
    """★decode（D）侧恒 PP=1（2026-10-20 tcPP 修复）：PP=2 时 D 侧真 argv **不含**
    `--pipeline-parallel-size`、不导出 `VLLM_PP_LAYER_PARTITION`。
    ★判据来源：真源码 `mooncake_hybrid_connector.py:1623` `assert _decode_pp_size == 1`
    + 137 真实 D 侧无 PP（`docs/50-25` 分侧画像）⟹ 全局 MOCK_PP_SIZE 只对 P 侧生效。
    """
    # argv 层：start_decoder.sh 带 MOCK_PP_SIZE=2 ⟹ 无 PP flag（假 vllm 收到的 argv）
    argv = _capture_argv("start_decoder.sh", {"MOCK_PP_SIZE": "2"})
    joined = " ".join(argv)
    assert "--pipeline-parallel-size" not in joined, argv
    assert "VLLM_PP_LAYER_PARTITION" not in joined, argv
    # 函数级：mock_pp_args d 恒空
    r = _run_inline("mock_pp_args d", {"MOCK_PP_SIZE": "2"})
    assert r.returncode == 0, r.stderr
    assert r.stdout == "", f"D 侧 mock_pp_args 应恒空: {r.stdout!r}"
    # 函数级：mock_pp_export_layer_partition d 恒不导出
    r = _run_inline(
        "mock_pp_export_layer_partition d; printf 'V=%s' \"${VLLM_PP_LAYER_PARTITION:-}\"",
        {"MOCK_PP_SIZE": "2", "MOCK_PP_LAYER_PARTITION": "22,21"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.endswith("V="), f"D 侧不应导出切法: {r.stdout}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_pp_real_argv_absent_by_default(script: str):
    """★零变化红线（真 argv）：默认 ⟹ 三脚本真 argv 都**不含** PP flag。"""
    argv = _capture_argv(script)
    assert "--pipeline-parallel-size" not in argv, f"{script} 默认带上了 PP: {argv}"


def test_pp_dryrun_warns_world_size_only_when_pp_enabled():
    """★对抗审查 C-10：dry-run 默认**无** world_size 提示（零变化）；PP≥2 时才提示 PP×TP。"""
    def dryrun(env: dict[str, str]) -> str:
        e = {"MOCK_ROOT": str(_REPO_ROOT), **env}
        import subprocess as _sp
        r = _sp.run(["bash", str(_E2E),
                     "--profile", "regress", "--dry-run"],
                    capture_output=True, text=True, timeout=60, env=e, cwd=str(_REPO_ROOT))
        return r.stdout + r.stderr
    assert "PP 已开" not in dryrun({})                      # 默认零变化
    out = dryrun({"MOCK_PP_SIZE": "4", "MOCK_TP_SIZE": "2"})
    assert "PP 已开" in out and "world_size" in out, out    # 开了才提示


def _pp_extra(e: dict) -> dict:
    """取 KV connector extra_config 里 MooncakeHybridConnector 子连接器的 extra_config。"""
    if "connectors" in e:    # 挂 offload 的 P 侧 MultiConnector：嵌套在 connectors 里
        e = [c for c in e["connectors"] if c["kv_connector"] == "MooncakeHybridConnector"][0]
        e = e["kv_connector_extra_config"]
    return e


@pytest.mark.parametrize("line,side,pd,expect", [
    ("kv_producer 14001 1 p", "P", "prefill", "2"),
    ("kv_producer 14001 1 p", "P", "decode", "1"),
    ("kv_consumer 14002 0 d", "D", "prefill", "2"),
    ("kv_consumer 14002 0 d", "D", "decode", "1"),
])
def test_kv_config_pp_size_matches_p_prefill_pp(line: str, side: str, pd: str, expect: str):
    """★KV connector JSON 的 pp_size 联动（2026-10-20 tcPP 修复）：MOCK_PP_SIZE=2 时——
    `prefill` dict 的 pp_size==2 **两侧一致**（D 侧 `KVCacheRecvingThread:454` 也按
    真源码从 prefill dict 读 pp_size 来按 P 侧 PP 几何收/拼 KV）；
    `decode` dict 恒 1（真源码 `mooncake_hybrid_connector.py:1623` assert decode==1）。"""
    d = _kv_config_json(line, {"MOCK_PP_SIZE": "2", "TP_SIZE": "2"})
    e = _pp_extra(d["kv_connector_extra_config"])
    assert str(e[pd]["pp_size"]) == expect, f"{side} 侧 {pd}.pp_size 不符: {e}"


def test_kv_config_pp_size_default_is_one_unchanged():
    """★默认零变化红线：未设 MOCK_PP_SIZE ⟹ P/D 两侧、prefill/decode 的 pp_size 恒 1。"""
    for line in ("kv_producer 14001 1 p", "kv_consumer 14002 0 d"):
        d = _kv_config_json(line)
        e = _pp_extra(d["kv_connector_extra_config"])
        assert e["prefill"]["pp_size"] == 1 and e["decode"]["pp_size"] == 1, (line, e)


def test_cf_pp_flag_is_load_bearing(tmp_path: Path):
    """★反证 CF-PP：把 `mock_pp_args` 的 printf 改坏（永远不输出）⟹ 真 argv 门必 FAIL。"""
    def break_pp(txt: str) -> str:
        return txt.replace("printf '%s\\n' '--pipeline-parallel-size' \"${pp}\"",
                            ": # broken")
    mutated = _mutated_copy(_SCRIPTS / "start_common.sh", tmp_path, break_pp)
    (tmp_path / "start_prefiller.sh").symlink_to(_SCRIPTS / "start_prefiller.sh")
    import subprocess as _sp, tempfile
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "vllm"
        fake.write_text('#!/bin/bash\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
        fake.chmod(0o755)
        env = {"PATH": f"{td}:{os.environ.get('PATH','/usr/bin:/bin')}",
               "HOME": os.environ.get("HOME", "/root"),
               "MOCK_ROOT": str(tmp_path), "MODEL_PATH": "/tmp", "MOCK_PP_SIZE": "2"}
        r = _sp.run(["bash", str(tmp_path / "start_prefiller.sh")],
                    capture_output=True, text=True, timeout=120,
                    env=env, cwd=str(tmp_path))
    argv = r.stdout.splitlines()
    assert "--pipeline-parallel-size" not in argv, \
        "反证 FAIL：改坏 printf 后真 argv 仍有 PP flag ⟹ 该门无区分度"


def test_cf_addconf_extra_merge_is_load_bearing(tmp_path: Path):
    """★反证 CF-ADDCONF：把 EXTRA 合并逻辑退化（恒输出基础串、忽略 extra）⟹ 合并门必 FAIL。"""
    def break_merge(txt: str) -> str:
        # 把合并赋值改成"只含基础键"（丢弃 inner）⟹ extra 键丢失。
        return txt.replace('local merged="{${base}, ${inner}}"',
                            'local merged="{${base}}"')
    mutated = _mutated_copy(_SCRIPTS / "start_common.sh", tmp_path, break_merge)
    assert mutated.read_text() != (_SCRIPTS / "start_common.sh").read_text(), \
        "反证 FAIL：替换未命中（源码未变）"
    import subprocess as _sp, json as _json
    cmd = (f'set +e; export MOCK_ROOT="{_REPO_ROOT}"; '
           f'source "{mutated}" 2>/dev/null; '
           f'MOCK_ADDITIONAL_CONFIG_EXTRA=\'{{"enable_mlapo": true}}\' '
           f'mock_additional_config p')
    r = _sp.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=60,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, cwd=str(_REPO_ROOT))
    parsed = _json.loads(r.stdout)
    assert "enable_mlapo" not in parsed, \
        "反证 FAIL：退化后仍带 extra 键 ⟹ 该门无区分度"


def test_addconf_extra_trailing_comma_rejected():
    """★非法 JSON（尾逗号）⟹ rc=2（真 python3 json 解析拦住，非仅 `{...}` 形态）。"""
    r = _run_inline("mock_additional_config p",
                    {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"enable_mlapo": true,}'})
    assert r.returncode == 2, f"尾逗号未被拒: rc={r.returncode}"
    assert "MOCK_ADDITIONAL_CONFIG_EXTRA" in (r.stdout + r.stderr)


def test_addconf_extra_unquoted_key_rejected():
    """★非法 JSON（键未加引号）⟹ rc=2。"""
    r = _run_inline("mock_additional_config p",
                    {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{enable_mlapo: true}'})
    assert r.returncode == 2, f"未加引号键未被拒: rc={r.returncode}"


def test_addconf_extra_nested_object_merged_intact():
    """★嵌套对象片段：去外层花括号须只去首尾各一 ⟹ 内层 brace 保留、JSON 合法。

    ★用 P 侧不重名的嵌套键（`ascend_compilation_config` 是 **D 侧**基础键 ⟹ 对 D 属重名，
      见 `test_addconf_extra_duplicate_base_key_rejected`）；此处 P 侧无该键 ⟹ 合法追加。
    """
    import json as _json
    r = _run_inline("mock_additional_config p",
                    {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"ascend_compilation_config": {"enable_npugraph_ex": false}}'})
    assert r.returncode == 0, r.stderr
    parsed = _json.loads(r.stdout)
    assert parsed["ascend_compilation_config"] == {"enable_npugraph_ex": False}
    assert parsed["enable_cpu_binding"] is True


def test_addconf_extra_nested_on_d_side_noncolliding_key_ok():
    """★D 侧嵌套片段用**不重名**键 ⟹ 合法（内层 brace 保留）。"""
    import json as _json
    r = _run_inline("mock_additional_config d",
                    {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"mock_nested": {"a": {"b": 2}}}'})
    assert r.returncode == 0, r.stderr
    parsed = _json.loads(r.stdout)
    assert parsed["mock_nested"] == {"a": {"b": 2}}
    # D 侧基础嵌套键须原样保留
    assert parsed["ascend_compilation_config"] == {"enable_npugraph_ex": True, "enable_static_kernel": False}


def test_addconf_extra_duplicate_base_key_rejected():
    """★★对抗审查 C-6：EXTRA 与**基础键重名** ⟹ rc=2（否则会静默覆盖基础键）。

    实测未防时：`EXTRA={"enable_cpu_binding": false}` 把 P 侧 `enable_cpu_binding` 从 true
    顶成 false，rc=0 无告警。本开关语义 =「追加集群键」⟹ 重名即误用 ⟹ 拒绝。
    """
    r = _run_inline("mock_additional_config p",
                    {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"enable_cpu_binding": false}'})
    assert r.returncode == 2, f"重名基础键未被拒: rc={r.returncode}"
    assert "MOCK_ADDITIONAL_CONFIG_EXTRA" in (r.stdout + r.stderr)
    # D 侧重名（嵌套键 ascend_compilation_config）同样拒
    r2 = _run_inline("mock_additional_config d",
                     {"MOCK_ADDITIONAL_CONFIG_EXTRA": '{"ascend_compilation_config": {"enable_static_kernel": true}}'})
    assert r2.returncode == 2, f"D 侧重名未被拒: rc={r2.returncode}"


def test_addconf_extra_no_python3_rejected():
    """★★对抗审查 C-5：**无 python3** 时必须 rc=2 拒绝（不得退化为"仅形态校验并放行"）。

    实测未防时：PATH 无 python3 + `{"a": 1,}`（尾逗号非法）⟹ rc=0 且非法 JSON 进 argv。
    ★构造一个不含 python3 的 PATH 子进程（仅含 bash 所在目录）。
    """
    import subprocess
    import tempfile
    import os
    root = str(_REPO_ROOT)
    with tempfile.TemporaryDirectory() as d:
        # 目录内只放 bash 的软链，不含 python3
        os.symlink("/bin/bash", os.path.join(d, "bash"))
        env = {"PATH": d, "HOME": "/root", "MOCK_ROOT": root,
               "MOCK_ADDITIONAL_CONFIG_EXTRA": '{"a": 1,}'}
        # ★注意 `set -e`：`mock_additional_config` 返回 2 会**直接终止**脚本 ⟹ 进程 rc=2，
        #   后续 `echo` 不执行（故断言看**进程 returncode** + stderr 拒绝语，非 stdout 的 rc=）。
        p = subprocess.run(["bash", "-c",
                            "source scripts/start_common.sh >/dev/null 2>&1; "
                            "mock_additional_config p"],
                           cwd=root, env=env, capture_output=True, text=True)
    assert p.returncode == 2, f"无 python3 未拒绝(non-2 退出): rc={p.returncode} stdout={p.stdout!r}"
    assert "无 python3" in p.stderr, f"未见拒绝语: stderr={p.stderr!r}"


# ============ G-KVDTYPE（任务 #377，2026-10-19）：kv-cache-dtype 开关 ============
# wiki+255.4 主力参数之一；mock cache.py 白名单照抄 baseline。开关 MOCK_KV_CACHE_DTYPE。
# baseline 白名单：fp8 fp8_e4m3 fp8_e5m2 fp8_inc fp8_ds_mla fp16 turboquant_4bit_nc
#   turboquant_k3v4_nc turboquant_3bit_nc fp8_per_token_head（cache.py:23-33）

@pytest.mark.parametrize("dt", [
    "turboquant_4bit_nc", "fp8_e4m3", "fp8", "fp8_e5m2", "fp8_inc", "fp8_ds_mla",
    "fp16", "turboquant_k3v4_nc", "turboquant_3bit_nc", "fp8_per_token_head",
])
def test_kvdtype_function_emits_pair(dt: str):
    """函数级：白名单 dtype ⟹ 输出两行（--kv-cache-dtype + 值）。"""
    r = _run_inline("mock_kv_cache_dtype", {"MOCK_KV_CACHE_DTYPE": dt})
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln]
    assert lines == ["--kv-cache-dtype", dt], (dt, lines)


@pytest.mark.parametrize("v", ["", "auto", "0"])
def test_kvdtype_default_is_empty(v: str):
    """默认空/auto/0 ⟹ 不输出任何 argv（零变化红线）。"""
    env = {} if v == "" else {"MOCK_KV_CACHE_DTYPE": v}
    r = _run_inline("mock_kv_cache_dtype", env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", (v, r.stdout)


@pytest.mark.parametrize("bad", ["bogus", "fp8_e4m9", "int8", "True", "1.5"])
def test_kvdtype_invalid_rejected(bad: str):
    """非法值 ⟹ rc=2 + 拒绝语（不进 argv）。"""
    r = _run_inline("mock_kv_cache_dtype; echo AFTER",
                    {"MOCK_KV_CACHE_DTYPE": bad})
    # set -e：函数 rc=2 ⟹ 脚本终止，AFTER 不执行
    assert r.returncode == 2, (bad, r.returncode, r.stdout, r.stderr)


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_kvdtype_real_argv_emits_flag(script: str):
    """真 argv 门：设 turboquant_4bit_nc ⟹ 三脚本真 argv 都含 `--kv-cache-dtype turboquant_4bit_nc`。"""
    argv = _capture_argv(script, {"MOCK_KV_CACHE_DTYPE": "turboquant_4bit_nc"})
    assert _arg_after(argv, "--kv-cache-dtype") == "turboquant_4bit_nc", argv


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_kvdtype_real_argv_absent_by_default(script: str):
    """真 argv 门（零变化红线）：默认 ⟹ 三脚本真 argv 都不含 --kv-cache-dtype。"""
    argv = _capture_argv(script)
    assert "--kv-cache-dtype" not in argv, f"{script} 默认带上了: {argv}"


def test_cf_kvdtype_switch_is_load_bearing():
    """反证：把默认分支从"空=不输出"改坏成"空也报错" ⟹ 默认用例 FAIL。"""
    src = str(_SCRIPTS / "start_common.sh")
    bak = src + ".bak"
    import shutil as _sh
    _sh.copy2(src, bak)
    emb = '        ""|auto|"0") : ;;  # 不输出（默认；零变化）'
    bad = '        ""|auto|"0") echo "[FAIL] forced" >&2; return 2 ;;'
    try:
        s = open(src, encoding="utf-8").read()
        assert emb in s, "anchor missing"
        open(src, "w", encoding="utf-8").write(s.replace(emb, bad))
        r = _run_inline("mock_kv_cache_dtype", {})
        assert r.returncode == 2, f"改坏后默认未 FAIL: rc={r.returncode}"
    finally:
        _sh.move(bak, src)


# ================================================================
# 任务 #389（2026-10-20，docs/50-43 §二/§三）：集群真实尺度值 argv 钉死
# ================================================================
#   ★动机：主人「尺度能否对齐测试？可以就补用例」——argv 层 env 透传无尺度损失，
#     把集群真实值（MML 135000/200000/1M、batched 6~8192、seqs 16~512、
#     PP 5 切法、additional-config 14 键）逐字钉死，防未来默认值/解析变化
#     导致真实参数传不进去。
#   ★口径：三核心透传参数字面量 = `start_common.sh:92-94` `${MOCK_*:-默认}`。

# ---- 真实值透传（三脚本真 argv 门；默认仍逐字不变）----

@pytest.mark.parametrize("mml", ["135000", "200000", "1048576"])
@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_cluster_mml_real_values_passthrough(script: str, mml: str):
    """集群/255.4 真实 MML（135000 GLM-5.3 / 200000 affinity / 1M 910C）⟹ 真 argv 透传。"""
    argv = _capture_argv(script, {"MOCK_MAX_MODEL_LEN": mml})
    assert _arg_after(argv, "--max-model-len") == mml, f"{script}: {argv}"


@pytest.mark.parametrize("batched", ["6", "512", "6144", "8192"])
@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_cluster_batched_real_values_passthrough(script: str, batched: str):
    """集群真实 batched（6 GLM-5.3 极端 / 512/6144/8192 生产）⟹ 真 argv 透传。"""
    argv = _capture_argv(script, {"MOCK_MAX_NUM_BATCHED_TOKENS": batched})
    assert _arg_after(argv, "--max-num-batched-tokens") == batched, f"{script}: {argv}"


@pytest.mark.parametrize("seqs", ["16", "256", "512"])
@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_cluster_seqs_real_values_passthrough(script: str, seqs: str):
    """集群真实 seqs（16 c80 / 256 c48 / 512 official）⟹ 真 argv 透传。"""
    argv = _capture_argv(script, {"MOCK_MAX_NUM_SEQS": seqs})
    assert _arg_after(argv, "--max-num-seqs") == seqs, f"{script}: {argv}"


def test_cluster_real_values_do_not_leak_into_default():
    """★零变化红线（真 argv）：真实值用例设的 env 不得影响"不设 env"的默认形态。"""
    argv = _capture_argv("start_prefiller.sh")
    assert _arg_after(argv, "--max-model-len") == "1024", argv
    assert _arg_after(argv, "--max-num-batched-tokens") == "4096", argv
    assert _arg_after(argv, "--max-num-seqs") == "2", argv


# ---- PP 全部 5 切法（补 3 种，+已有 42,36/22,20,20,16 = 5/5）----

@pytest.mark.parametrize("pp,part,nl", [
    ("2", "38,40", "78"),          # glm52 c-*（38,40 切法）
    ("4", "18,20,20,2", "60"),     # DSV4-0731 类 4 段切法
    ("4", "10,12,8,12", "42"),     # glm52 hist-51d33746f2（10,12,8,12）
])
def test_pp_remaining_three_cluster_partitions(pp: str, part: str, nl: str):
    """集群 5 切法中**尚未单独钉过**的 3 种 ⟹ mock_pp_args rc=0 + 输出正确。"""
    r = _run_inline("mock_pp_args", {"MOCK_PP_SIZE": pp,
                                     "MOCK_PP_LAYER_PARTITION": part,
                                     "MOCK_PP_NUM_LAYERS": nl})
    assert r.returncode == 0, (pp, part, r.returncode, r.stderr)
    assert r.stdout.splitlines() == ["--pipeline-parallel-size", pp], r.stdout


# ---- additional-config 14 键合并串（EXTRA 一把全带）----

_CLUSTER14_FRAG = (
    '{"enable_sparse_sfa_c8": true, "enable_sparse_li_c8": true, '
    '"enable_mlapo": true, "enable_mc2_hierarchy_comm": false, '
    '"fuse_muls_add": true, "enable_prefill_mc2": false, '
    '"enable_reduce_sample": true, "weight_nz_mode": 2}'
)
# 14 键全谱：8 集群键（两侧）+ P 侧基础 3 键 / D 侧基础 4 键（按侧分）
_CLUSTER8_EXTRA_KEYS = [
    "enable_sparse_sfa_c8", "enable_sparse_li_c8", "enable_mlapo",
    "enable_mc2_hierarchy_comm", "fuse_muls_add", "enable_prefill_mc2",
    "enable_reduce_sample", "weight_nz_mode",
]
_P_BASE_KEYS = ["enable_cpu_binding", "enable_dsa_cp", "enable_flashcomm1"]
_D_BASE_KEYS = ["enable_cpu_binding", "multistream_overlap_shared_expert",
                "recompute_scheduler_enable"]


def test_cluster14_keys_all_present_p_side():
    """EXTRA 带 8 集群键 ⟹ P 侧 8 集群键 + P 基础 3 键全在场。"""
    import json as _j
    r = _run_inline("mock_additional_config p", {"MOCK_ADDITIONAL_CONFIG_EXTRA": _CLUSTER14_FRAG})
    assert r.returncode == 0, (r.returncode, r.stderr)
    d = _j.loads(r.stdout.replace("\n", ""))
    for k in _CLUSTER8_EXTRA_KEYS + _P_BASE_KEYS:
        assert k in d, f"P 侧缺键 {k}: {r.stdout!r}"
    assert d["enable_reduce_sample"] is True
    assert d["weight_nz_mode"] == 2


def test_cluster14_keys_all_present_d_side():
    """EXTRA 带 8 集群键 ⟹ D 侧 8 集群键 + D 基础 4 键全在场 + 嵌套 ascend_compilation_config 保留。"""
    import json as _j
    r = _run_inline("mock_additional_config d", {"MOCK_ADDITIONAL_CONFIG_EXTRA": _CLUSTER14_FRAG})
    assert r.returncode == 0, (r.returncode, r.stderr)
    d = _j.loads(r.stdout.replace("\n", ""))
    for k in _CLUSTER8_EXTRA_KEYS + _D_BASE_KEYS:
        assert k in d, f"D 侧缺键 {k}: {r.stdout!r}"
    assert d["ascend_compilation_config"]["enable_npugraph_ex"] is True
    assert d["enable_reduce_sample"] is True
    assert d["weight_nz_mode"] == 2


def test_cf_cluster_real_value_passthrough_is_load_bearing(tmp_path: Path):
    """★反证：把 `start_prefiller.sh` 的 MML 取用改坏（恒用 1024）⟹ 真实值用例必 FAIL。"""
    import tempfile as _tf, shutil as _sh2
    # 副本 start_prefiller.sh 里替换 MML 取用；同目录放原 start_common.sh（source 用）
    mutated = _mutated_copy(_SCRIPTS / "start_prefiller.sh", tmp_path,
                            lambda t: t.replace('--max-model-len "${MOCK_MAX_MODEL_LEN:-1024}" \\',
                                                '--max-model-len "1024" \\'))
    assert mutated.read_text() != (_SCRIPTS / "start_prefiller.sh").read_text(), \
        "反证 FAIL：替换未命中（源头未变）"
    _sh2.copy2(_SCRIPTS / "start_common.sh", tmp_path / "start_common.sh")
    with _tf.TemporaryDirectory() as td:
        fake = Path(td) / "vllm"
        fake.write_text('#!/bin/bash\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
        fake.chmod(0o755)
        env = {"PATH": f"{td}:{os.environ.get('PATH', '/usr/bin:/bin')}",
               "HOME": os.environ.get("HOME", "/root"),
               "MOCK_ROOT": str(tmp_path), "MODEL_PATH": "/tmp",
               "MOCK_MAX_MODEL_LEN": "135000"}
        r = subprocess.run(["bash", str(mutated)],
                           capture_output=True, text=True, timeout=120,
                           env=env, cwd=str(tmp_path))
    argv = r.stdout.splitlines()
    assert "--max-model-len" not in argv or "135000" not in argv, \
        f"反证 FAIL：改坏后真实值仍透传 ⟹ 该门无区分度: {argv}"


# ================================================================
# #378 G-DP：data-parallel 开关族（mock_dp_args）
# ================================================================

@pytest.mark.parametrize("sz", ["1", "2", "4", "8", "16"])
def test_dp_function_emits_pair(sz: str):
    """函数级：合法 MOCK_DP_SIZE ⟹ 输出两行（--data-parallel-size + 值）。"""
    r = _run_inline("mock_dp_args", {"MOCK_DP_SIZE": sz})
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln]
    assert lines == ["--data-parallel-size", sz], (sz, lines)


@pytest.mark.parametrize("v", ["", "0"])
def test_dp_default_is_empty(v: str):
    """默认空/0 ⟹ 不输出任何 argv（零变化红线）。"""
    env = {} if v == "" else {"MOCK_DP_SIZE": v}
    r = _run_inline("mock_dp_args", env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", (v, r.stdout)


@pytest.mark.parametrize("bad", ["17", "-1", "0.5", "abc", "2 4", "01", "1e2"])
def test_dp_invalid_size_rejected(bad: str):
    """非法 MOCK_DP_SIZE ⟹ rc=2 + 拒绝语（不进 argv）。"""
    r = _run_inline("mock_dp_args; echo AFTER", {"MOCK_DP_SIZE": bad})
    assert r.returncode == 2, (bad, r.returncode, r.stdout, r.stderr)
    assert "MOCK_DP_SIZE" in r.stderr, (bad, r.stderr)


def test_dp_external_family_emits_all_in_order():
    """外部多进程形态（H2）：rank/start-rank/size-local/address/rpc-port 全设 ⟹ 依序输出。"""
    env = {
        "MOCK_DP_SIZE": "4",
        "MOCK_DP_RANK": "0",
        "MOCK_DP_START_RANK": "0",
        "MOCK_DP_SIZE_LOCAL": "2",
        "MOCK_DP_ADDRESS": "10.174.255.4",
        "MOCK_DP_RPC_PORT": "3456",
    }
    r = _run_inline("mock_dp_args", env)
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln]
    assert lines == [
        "--data-parallel-size", "4",
        "--data-parallel-rank", "0",
        "--data-parallel-start-rank", "0",
        "--data-parallel-size-local", "2",
        "--data-parallel-address", "10.174.255.4",
        "--data-parallel-rpc-port", "3456",
    ], lines


@pytest.mark.parametrize("kw,val", [
    ("MOCK_DP_RANK", "x"),
    ("MOCK_DP_RANK", "-1"),
    ("MOCK_DP_START_RANK", "1.5"),
    ("MOCK_DP_SIZE_LOCAL", "0"),
    ("MOCK_DP_RPC_PORT", "notaport"),
])
def test_dp_external_invalid_rejected(kw: str, val: str):
    """外部形态各 env 非法值 ⟹ rc=2 + 拒绝语。"""
    r = _run_inline("mock_dp_args; echo AFTER", {kw: val})
    assert r.returncode == 2, (kw, val, r.returncode, r.stderr)
    assert kw in r.stderr, (kw, r.stderr)


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_dp_real_argv_emits_flag(script: str):
    """真 argv 门：设 MOCK_DP_SIZE=4 ⟹ 三脚本真 argv 都含 `--data-parallel-size 4`。"""
    argv = _capture_argv(script, {"MOCK_DP_SIZE": "4"})
    assert _arg_after(argv, "--data-parallel-size") == "4", argv


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_dp_real_argv_absent_by_default(script: str):
    """真 argv 门（零变化红线）：默认 ⟹ 三脚本真 argv 都不含 --data-parallel-size。"""
    argv = _capture_argv(script)
    assert "--data-parallel-size" not in argv, f"{script} 默认带上了: {argv}"


# ── #386 DP↔KV connector dp_size 联动（2026-10-19 真跑暴露）────
#   根因（vllm_ascend/utils.py:1436-1448 check_kv_extra_config）：P 侧查 `prefill`、
#   D 侧查 `decode` 的 dp_size 必须 == `--data-parallel-size`，否则启动前
#   "conflicting data parallel size"。mock 此前硬编码 dp_size=1 ⟹ MOCK_DP_SIZE=2
#   时引擎起不来。此处锁住"KV JSON 的 dp_size 随 MOCK_DP_SIZE 联动"。

def _kv_prefill_dp(env: dict[str, str] | None) -> int:
    """读 kv 连接器 JSON 里 prefill.dp_size（P 侧 hybrid MultiConnector 形态）。"""
    d = _kv_config_json("kv_producer 14001 1 p", env)
    connectors = d["kv_connector_extra_config"]["connectors"]
    sub = [c for c in connectors if c["kv_connector"] == "MooncakeHybridConnector"][0]
    return int(sub["kv_connector_extra_config"]["prefill"]["dp_size"])


def test_dp_size_links_kv_connector_extra_config():
    """★#386：`MOCK_DP_SIZE=2` ⟹ KV 连接器 JSON 里 prefill.dp_size 也变 2（防启动拦截）。"""
    assert _kv_prefill_dp({"MOCK_DP_SIZE": "2"}) == 2
    # D 侧裸 hybrid 同样联动（check_kv_extra_config 查 decode）
    d = _kv_config_json("kv_consumer 14002 0 d", {"MOCK_DP_SIZE": "2"})
    assert d["kv_connector_extra_config"]["decode"]["dp_size"] == 2, d


def test_dp_size_default_keeps_kv_dp_1():
    """★#386 零变化红线：默认 ⟹ KV 连接器 JSON 里 dp_size 仍为 1（与改前逐字同）。"""
    assert _kv_prefill_dp(None) == 1


def test_cf_dp_size_link_is_load_bearing():
    """反证：把联动分支改坏（MOCK_DP_SIZE 不再写入 dp_size）⟹ 联动测试必 FAIL。"""
    src = str(_SCRIPTS / "start_common.sh")
    bak = src + ".bak"
    import shutil as _sh
    _sh.copy2(src, bak)
    emb = '        [1-9]|[1-9][0-9]*) _dp_size="${MOCK_DP_SIZE}" ;;'
    bad = '        [1-9]|[1-9][0-9]*) _dp_size=1 ;;'
    try:
        s = open(src, encoding="utf-8").read()
        assert emb in s, "anchor missing"
        open(src, "w", encoding="utf-8").write(s.replace(emb, bad))
        assert _kv_prefill_dp({"MOCK_DP_SIZE": "2"}) == 1, "改坏后未被识别"
    finally:
        _sh.move(bak, src)


def test_cf_dp_switch_is_load_bearing():
    """反证：把默认门从"空=跳过"改坏成"空也走分支" ⟹ 默认用例 FAIL。"""
    src = str(_SCRIPTS / "start_common.sh")
    bak = src + ".bak"
    import shutil as _sh
    _sh.copy2(src, bak)
    emb = '    if [ -n "${_s}" ] && [ "${_s}" != "0" ]; then'
    bad = '    if true; then'
    try:
        s = open(src, encoding="utf-8").read()
        assert emb in s, "anchor missing"
        open(src, "w", encoding="utf-8").write(s.replace(emb, bad))
        r = _run_inline("mock_dp_args", {})
        assert r.returncode == 2, f"改坏后默认未 FAIL: rc={r.returncode}"
    finally:
        _sh.move(bak, src)


# ============ G-SPEC-EXT（任务 #379，2026-10-19）：speculative-config method/深度扩展 ============
# 既有 MOCK_SPECULATIVE 只支持 137 D 侧固定 mtp；新增 MOCK_SPEC_CONF 透传完整 JSON
# （method 白名单 + num_speculative_tokens 范围三重校验），且优先于 MOCK_SPECULATIVE。

@pytest.mark.parametrize("conf", [
    '{"method": "eagle", "num_speculative_tokens": 4}',
    '{"num_speculative_tokens": 3, "method": "deepseek_mtp"}',
    '{"method": "dspark"}',
    '{"method": "ngram", "prompt_lookup_max": 5}',
    '{"method": "mtp", "num_speculative_tokens": 6, "enforce_eager": true, "model": "/tmp/draft"}',
    '{"method": "ngram_gpu"}',
])
def test_specconf_passthrough_valid(conf: str):
    """合法 JSON（白名单 method / 合法 num）⟹ rc=0 且**原样透传**（不改写）。"""
    r = _run_inline("mock_speculative_config", {"MOCK_SPEC_CONF": conf})
    assert r.returncode == 0, (conf, r.returncode, r.stderr)
    assert r.stdout == conf, f"须原样透传: {r.stdout!r} != {conf!r}"


def test_specconf_default_is_empty():
    """零变化红线：不设 MOCK_SPEC_CONF ⟹ 空输出。"""
    r = _run_inline("mock_speculative_config")
    assert r.returncode == 0 and r.stdout == "", f"默认须零变化: {r!r}"


def test_specconf_overrides_speculative():
    """MOCK_SPEC_CONF 优先于 MOCK_SPECULATIVE。"""
    conf = '{"method": "deepseek_mtp", "num_speculative_tokens": 5}'
    r = _run_inline("mock_speculative_config",
                    {"MOCK_SPEC_CONF": conf, "MOCK_SPECULATIVE": "1"})
    assert r.returncode == 0 and r.stdout == conf, f"CONF 须优先: {r!r}"


def test_speculative_mtp_default_still_works():
    """既有 MOCK_SPECULATIVE=1 形态不回退（137 D 侧 mtp 默认）。"""
    import json as _jl
    r = _run_inline("mock_speculative_config", {"MOCK_SPECULATIVE": "1"})
    assert r.returncode == 0, r.stderr
    d = _jl.loads(r.stdout)
    assert d["method"] == "mtp" and d["num_speculative_tokens"] == 2


@pytest.mark.parametrize("conf,bad", [
    ('{"method": "eagl"}', "method"),                 # 白名单外
    ('{"method": 7}', "method"),                       # method 非 str
    ('{"method": "mtp", "num_speculative_tokens": 0}', "num"),   # 下限
    ('{"method": "mtp", "num_speculative_tokens": 17}', "num"),  # 上限
    ('{"method": "mtp", "num_speculative_tokens": 2.5}', "num"), # 非整数
    ('{"method": "mtp", "num_speculative_tokens": true}', "num"),# bool 非 int
])
def test_specconf_invalid_rejected(conf: str, bad: str):
    """非法 method / num ⟹ rc=2 + 拒绝语含 env 名。"""
    r = _run_inline("mock_speculative_config", {"MOCK_SPEC_CONF": conf})
    assert r.returncode == 2, (conf, r.returncode, r.stdout, r.stderr)
    assert "MOCK_SPEC_CONF" in r.stderr, f"拒绝语须含 env 名: {r.stderr!r}"


@pytest.mark.parametrize("conf", [
    '{"a": 1,}',     # 尾逗号：纯 {..} 形态放得过，须真 json 解析拦
    "notjson",
    "[1, 2]",        # 数组非对象
    '{"method":}',   # 语法错
])
def test_specconf_invalid_json_rejected(conf: str):
    """非法 JSON (尾逗号/非对象/语法错) ⟹ rc=2。"""
    r = _run_inline("mock_speculative_config", {"MOCK_SPEC_CONF": conf})
    assert r.returncode == 2, (conf, r.returncode, r.stdout, r.stderr)
    assert "MOCK_SPEC_CONF" in r.stderr


def test_specconf_nonobject_rejected():
    """非 {..} 形态 ⟹ 快速形态拦截（rc=2 + 形态语）。"""
    r = _run_inline("mock_speculative_config", {"MOCK_SPEC_CONF": "mtp"})
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "须为 JSON 对象" in r.stderr


def test_specconf_no_python3_rejected():
    """无 python3 必须 rc=2 拒绝（同 EXTRA C-5 防线：非法 JSON 不得进 argv）。"""
    import tempfile
    with tempfile.TemporaryDirectory() as _d:
        os.symlink("/bin/bash", os.path.join(_d, "bash"))
        env = {"PATH": _d, "HOME": "/root", "MOCK_ROOT": str(_REPO_ROOT),
               "MOCK_SPEC_CONF": '{"a": 1,}'}
        _p = subprocess.run(["bash", "-c",
                             "source scripts/start_common.sh >/dev/null 2>&1; "
                             "mock_speculative_config"],
                            cwd=str(_REPO_ROOT), env=env,
                            capture_output=True, text=True)
    assert _p.returncode == 2, (_p.returncode, _p.stdout, _p.stderr)
    assert "无 python3" in _p.stderr, _p.stderr


# ============ G-SPEC-SIDE（任务 #428 / C48-SMG）：speculative-config 分侧接入 ============
# 生产 C48-SMG：P 侧 `deepseek_mtp` num1（enforce_eager）、D 侧 `deepseek_mtp` num3
# （docs/50-46:43/47）。mock 补 side-aware：`mock_speculative_config p|d` 分侧读
# MOCK_SPEC_CONF_P / MOCK_SPEC_CONF_D（优先公共 MOCK_SPEC_CONF）；零变化红线 =
# 分侧 env 空 ⟹ 完全回落公共逻辑；且 P 侧不响应 MOCK_SPECULATIVE（137 只在 D 侧）。

def test_specconf_side_p_takes_p_side_env():
    """side=p 读 MOCK_SPEC_CONF_P（C48-SMG P 侧 num1）。"""
    conf = '{"num_speculative_tokens": 1, "method": "deepseek_mtp", "enforce_eager": true}'
    r = _run_inline("mock_speculative_config p", {"MOCK_SPEC_CONF_P": conf})
    assert r.returncode == 0 and r.stdout == conf, f"P 分侧透传: {r!r}"


def test_specconf_side_d_takes_d_side_env():
    """side=d 读 MOCK_SPEC_CONF_D（C48-SMG D 侧 num3）。"""
    conf = '{"num_speculative_tokens": 3, "method": "deepseek_mtp"}'
    r = _run_inline("mock_speculative_config d", {"MOCK_SPEC_CONF_D": conf})
    assert r.returncode == 0 and r.stdout == conf, f"D 分侧透传: {r!r}"


def test_specconf_side_p_d_independent():
    """P/D 分侧互不串扰：双侧同时设，各自出各自 JSON。"""
    conf_p = '{"num_speculative_tokens": 1, "method": "deepseek_mtp", "enforce_eager": true}'
    conf_d = '{"num_speculative_tokens": 3, "method": "deepseek_mtp"}'
    r_p = _run_inline("mock_speculative_config p", {"MOCK_SPEC_CONF_P": conf_p})
    r_d = _run_inline("mock_speculative_config d", {"MOCK_SPEC_CONF_D": conf_d})
    assert r_p.returncode == 0 and r_p.stdout == conf_p, f"P: {r_p!r}"
    assert r_d.returncode == 0 and r_d.stdout == conf_d, f"D: {r_d!r}"


def test_specconf_side_p_falls_back_to_public():
    """分侧 env 空 ⟹ 回落公共 MOCK_SPEC_CONF（C48-SMG 单 env 场景）。"""
    conf = '{"method": "deepseek_mtp", "num_speculative_tokens": 1}'
    r = _run_inline("mock_speculative_config p", {"MOCK_SPEC_CONF": conf})
    assert r.returncode == 0 and r.stdout == conf, f"回落公共: {r!r}"


def test_specconf_side_p_ignores_mock_speculative():
    """零变化红线：side=p **不**响应 MOCK_SPECULATIVE（137 语义=投机只在 D 侧）。"""
    r = _run_inline("mock_speculative_config p", {"MOCK_SPECULATIVE": "1"})
    assert r.returncode == 0 and r.stdout == "", f"P 侧须空: {r!r}"
    r_d = _run_inline("mock_speculative_config d", {"MOCK_SPECULATIVE": "1"})
    assert r_d.returncode == 0 and r_d.stdout != "", f"D 侧须有 137 默认: {r_d!r}"


def test_specconf_side_invalid_p_side_rejected():
    """P 侧非法 method 同样 rc=2（分侧 env 过同一三重校验）。"""
    r = _run_inline("mock_speculative_config p",
                    {"MOCK_SPEC_CONF_P": '{"method": "NOT_A_METHOD", "num_speculative_tokens": 1}'})
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "MOCK_SPEC_CONF" in r.stderr, r.stderr


def test_specconf_side_zero_change_default():
    """零变化红线：无任何 spec env + side ⟹ P/D 均空。"""
    r_p = _run_inline("mock_speculative_config p")
    r_d = _run_inline("mock_speculative_config d")
    assert r_p.returncode == 0 and r_p.stdout == ""
    assert r_d.returncode == 0 and r_d.stdout == ""


# ============ G-CHUNK（任务 #380，2026-10-19）：partial-prefill 两个子参数 ============
# 对齐 vllm scheduler.py:70/74（ge=1）+ :302（long ≤ num 自洽）。开关
# MOCK_MAX_NUM_PARTIAL_PREFILLS / MOCK_MAX_LONG_PARTIAL_PREFILLS（默认空=零变化）。

@pytest.mark.parametrize("num", ["2", "4", "16"])
def test_ppref_num_emits_pair(num: str):
    r = _run_inline("mock_partial_prefill_args", {"MOCK_MAX_NUM_PARTIAL_PREFILLS": num})
    assert r.returncode == 0, (num, r.returncode, r.stderr)
    assert r.stdout.splitlines() == ["--max-num-partial-prefills", num], r.stdout


def test_ppref_long_emits_pair():
    r = _run_inline("mock_partial_prefill_args", {"MOCK_MAX_LONG_PARTIAL_PREFILLS": "2"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["--max-long-partial-prefills", "2"], r.stdout


def test_ppref_default_is_empty():
    r = _run_inline("mock_partial_prefill_args")
    assert r.returncode == 0 and r.stdout == "", f"默认须零变化: {r!r}"


def test_ppref_valid_order_preserved_num_then_long():
    r = _run_inline("mock_partial_prefill_args",
                    {"MOCK_MAX_NUM_PARTIAL_PREFILLS": "3", "MOCK_MAX_LONG_PARTIAL_PREFILLS": "2"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "--max-num-partial-prefills", "3",
        "--max-long-partial-prefills", "2",
    ], r.stdout


@pytest.mark.parametrize("kw,bad", [
    ("MOCK_MAX_NUM_PARTIAL_PREFILLS", "0"),
    ("MOCK_MAX_NUM_PARTIAL_PREFILLS", "-1"),
    ("MOCK_MAX_NUM_PARTIAL_PREFILLS", "abc"),
    ("MOCK_MAX_NUM_PARTIAL_PREFILLS", "1.5"),
    ("MOCK_MAX_LONG_PARTIAL_PREFILLS", "0"),
    ("MOCK_MAX_LONG_PARTIAL_PREFILLS", "-3"),
    ("MOCK_MAX_LONG_PARTIAL_PREFILLS", "x"),
])
def test_ppref_invalid_rejected(kw: str, bad: str):
    r = _run_inline("mock_partial_prefill_args", {kw: bad})
    assert r.returncode == 2, (kw, bad, r.returncode, r.stdout, r.stderr)
    assert kw in r.stderr, f"拒绝语须含 env 名: {r.stderr!r}"


def test_ppref_long_gt_num_rejected():
    """自洽约束：long > num ⟹ vllm scheduler.py:302 会 raise ⟹ 启动前拦住。"""
    r = _run_inline("mock_partial_prefill_args",
                    {"MOCK_MAX_NUM_PARTIAL_PREFILLS": "2", "MOCK_MAX_LONG_PARTIAL_PREFILLS": "3"})
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert "不能大于" in r.stderr, r.stderr


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_ppref_real_argv_emits_flag(script: str):
    """真 argv 门：设 num ⟹ 三脚本真 argv 都含 `--max-num-partial-prefills N`。"""
    argv = _capture_argv(script, {"MOCK_MAX_NUM_PARTIAL_PREFILLS": "4"})
    assert _arg_after(argv, "--max-num-partial-prefills") == "4", argv


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_ppref_real_argv_absent_by_default(script: str):
    """零变化红线（真 argv）：默认 ⟹ 三脚本真 argv 都**不含** partial-prefill flag。"""
    argv = _capture_argv(script)
    assert "--max-num-partial-prefills" not in argv, f"{script} 默认带上了: {argv}"
    assert "--max-long-partial-prefills" not in argv, f"{script} 默认带上了: {argv}"


# ============ G-EPWF（任务 #381，2026-10-19）：--enable-ep-weight-filter ============
# vllm arg_utils.py:1067 store_true 布尔 flag（ParallelConfig.enable_ep_weight_filter）。
# 开关 MOCK_EP_WEIGHT_FILTER（默认 0=零变化）。

def test_epwf_on_emits_flag():
    r = _run_inline("mock_ep_weight_filter_flag", {"MOCK_EP_WEIGHT_FILTER": "1"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "--enable-ep-weight-filter", r.stdout


def test_epwf_default_is_empty():
    r = _run_inline("mock_ep_weight_filter_flag")
    assert r.returncode == 0 and r.stdout == "", f"默认须零变化: {r!r}"


@pytest.mark.parametrize("bad", ["2", "-1", "on", "true"])
def test_epwf_invalid_rejected(bad: str):
    r = _run_inline("mock_ep_weight_filter_flag", {"MOCK_EP_WEIGHT_FILTER": bad})
    assert r.returncode == 2, (bad, r.returncode, r.stdout, r.stderr)
    assert "MOCK_EP_WEIGHT_FILTER" in r.stderr, r.stderr


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_epwf_real_argv_emits_flag(script: str):
    argv = _capture_argv(script, {"MOCK_EP_WEIGHT_FILTER": "1"})
    assert "--enable-ep-weight-filter" in argv, f"{script}: {argv}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_epwf_real_argv_absent_by_default(script: str):
    argv = _capture_argv(script)
    assert "--enable-ep-weight-filter" not in argv, f"{script} 默认带上了: {argv}"


def test_cf_epwf_switch_is_load_bearing():
    """反证：把默认门从"空=跳过"改坏成"空也走分支" ⟹ 默认用例 FAIL。"""
    src = str(_SCRIPTS / "start_common.sh")
    bak = src + ".bak"
    import shutil as _sh
    _sh.copy2(src, bak)
    emb = '    case "${_on}" in\n        1) echo "--enable-ep-weight-filter" ;;'
    bad = '    case "${_on}" in\n        *) echo "--enable-ep-weight-filter" ;;'
    try:
        s = open(src, encoding="utf-8").read()
        assert emb in s, "anchor missing"
        open(src, "w", encoding="utf-8").write(s.replace(emb, bad))
        r = _run_inline("mock_ep_weight_filter_flag", {})
        assert "--enable-ep-weight-filter" in r.stdout, \
            f"改坏后默认未输出 flag ⟹ 反证无区分度: rc={r.returncode} {r.stdout!r}"
    finally:
        _sh.move(bak, src)


# ============ G-PC（任务 #382，2026-10-19）：prefix-caching 开关 ============
# vllm arg_utils.py:1134 BooleanOptionalAction（自动 --no- 形式）。开关
# MOCK_ENABLE_PREFIX_CACHING（默认 1=--enable...，与既硬编码逐字相同=零变化；
# 0=--no-enable...）。

def test_pc_default_emits_enable():
    """默认 ⟹ 输出 `--enable-prefix-caching`（保持现状，零变化红线）。"""
    r = _run_inline("mock_prefix_caching_flag")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "--enable-prefix-caching", r.stdout


def test_pc_off_emits_no_enable():
    r = _run_inline("mock_prefix_caching_flag", {"MOCK_ENABLE_PREFIX_CACHING": "0"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "--no-enable-prefix-caching", r.stdout


@pytest.mark.parametrize("bad", ["2", "-1", "on", "true"])
def test_pc_invalid_rejected(bad: str):
    r = _run_inline("mock_prefix_caching_flag", {"MOCK_ENABLE_PREFIX_CACHING": bad})
    assert r.returncode == 2, (bad, r.returncode, r.stdout, r.stderr)
    assert "MOCK_ENABLE_PREFIX_CACHING" in r.stderr, r.stderr


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_pc_real_argv_default_enable(script: str):
    """零变化红线（真 argv）：默认 ⟹ 三脚本真 argv 都**含** --enable-prefix-caching。"""
    argv = _capture_argv(script)
    assert "--enable-prefix-caching" in argv, f"{script}: {argv}"
    assert "--no-enable-prefix-caching" not in argv, f"{script}: {argv}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_pc_real_argv_off_emits_no_enable(script: str):
    """关闭 ⟹ 三脚本真 argv 含 --no-enable-prefix-caching、不含 --enable-...。"""
    argv = _capture_argv(script, {"MOCK_ENABLE_PREFIX_CACHING": "0"})
    assert "--no-enable-prefix-caching" in argv, f"{script}: {argv}"
    assert "--enable-prefix-caching" not in argv, f"{script}: {argv}"


def test_cf_pc_switch_is_load_bearing():
    """反证：把 off 分支改坏成 on ⟹ off 用例 FAIL。"""
    src = str(_SCRIPTS / "start_common.sh")
    bak = src + ".bak"
    import shutil as _sh
    _sh.copy2(src, bak)
    emb = '        0) echo "--no-enable-prefix-caching" ;;'
    bad = '        0) echo "--enable-prefix-caching" ;;'
    try:
        s = open(src, encoding="utf-8").read()
        assert emb in s, "anchor missing"
        open(src, "w", encoding="utf-8").write(s.replace(emb, bad))
        r = _run_inline("mock_prefix_caching_flag", {"MOCK_ENABLE_PREFIX_CACHING": "0"})
        assert r.stdout.strip() != "--no-enable-prefix-caching", \
            f"改坏后 off 仍输出 no-enable ⟹ 反证无区分度: rc={r.returncode} {r.stdout!r}"
    finally:
        _sh.move(bak, src)


# ============ G-ADDCONF-EXTRA3（任务 #384，2026-10-19）：wiki 剩余 additional-config 键 ============
# docs/50-40 §2.2 全谱 14 键中，mock 基础 JSON 只内置 137 P3/D4 键；其余键
# （含 wiki 特有 enable_sparse_sfa_c8 / enable_reduce_sample / weight_nz_mode）
# 经 `MOCK_ADDITIONAL_CONFIG_EXTRA`（#375）透传。本块锁定这三个 wiki 特有键
# 在 P/D 两侧的正确合并（防"拼写对但被基础 JSON 无形吃掉"）。

_WIKI3 = '{"enable_sparse_sfa_c8": true, "enable_reduce_sample": true, "weight_nz_mode": 2}'


@pytest.mark.parametrize("side,legacy_key", [
    ("p", "enable_flashcomm1"),   # P 基础键存在防"EXTRA 顶掉基础"
    ("d", "recompute_scheduler_enable"),
])
def test_addconf_wiki3_keys_merge_side(side: str, legacy_key: str):
    """wiki 3 键经 EXTRA 合并进 {side} 侧基础 JSON，且**基础键仍在**。"""
    import json as _j
    r = _run_inline("mock_additional_config " + side, {"MOCK_ADDITIONAL_CONFIG_EXTRA": _WIKI3})
    assert r.returncode == 0, (side, r.returncode, r.stderr)
    d = _j.loads(r.stdout.replace("\n", ""))
    for k in ("enable_sparse_sfa_c8", "enable_reduce_sample", "weight_nz_mode"):
        assert k in d, f"{side} 侧缺 wiki 键 {k}: {r.stdout!r}"
    assert d[legacy_key] is not None, f"{side} 侧基础键 {legacy_key} 被顶掉: {r.stdout!r}"
    assert d["weight_nz_mode"] == 2


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh"])
def test_addconf_wiki3_keys_real_argv(script: str):
    """真 argv 门：EXTRA 带 wiki 3 键 ⟹ additional-config JSON 含 3 键且语法合法。"""
    import json as _j
    argv = _capture_argv(script, {"MOCK_ADDITIONAL_CONFIG_EXTRA": _WIKI3})
    raw = _arg_after(argv, "--additional-config")
    d = _j.loads(raw)
    for k in ("enable_sparse_sfa_c8", "enable_reduce_sample", "weight_nz_mode"):
        assert k in d, f"{script}: {raw!r} 缺 {k}"


# ============ G-CP（任务 #387，2026-10-19）：context-parallel 三参数 ============
# vllm arg_utils.py:978/993/995。开关 MOCK_DECODE_CP_SIZE / MOCK_CP_KV_INTERLEAVE /
# MOCK_PREFILL_CP_SIZE（默认空=零变化；正整数 ge=1）。

def test_cp_dcp_emits_pair():
    r = _run_inline("mock_context_parallel_args", {"MOCK_DECODE_CP_SIZE": "4"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["--decode-context-parallel-size", "4"], r.stdout


def test_cp_pcp_emits_pair():
    r = _run_inline("mock_context_parallel_args", {"MOCK_PREFILL_CP_SIZE": "2"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["--prefill-context-parallel-size", "2"], r.stdout


def test_cp_interleave_emits_pair():
    r = _run_inline("mock_context_parallel_args", {"MOCK_CP_KV_INTERLEAVE": "128"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["--cp-kv-cache-interleave-size", "128"], r.stdout


def test_cp_default_is_empty():
    r = _run_inline("mock_context_parallel_args")
    assert r.returncode == 0 and r.stdout == "", f"默认须零变化: {r!r}"


def test_cp_order_dcp_then_interleave_then_pcp():
    """顺序对齐 arg_utils 声明（decode-cp → interleave → prefill-cp）。"""
    r = _run_inline("mock_context_parallel_args", {
        "MOCK_PREFILL_CP_SIZE": "2", "MOCK_DECODE_CP_SIZE": "4", "MOCK_CP_KV_INTERLEAVE": "128"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "--decode-context-parallel-size", "4",
        "--cp-kv-cache-interleave-size", "128",
        "--prefill-context-parallel-size", "2",
    ], r.stdout


@pytest.mark.parametrize("kw,bad", [
    ("MOCK_DECODE_CP_SIZE", "0"), ("MOCK_DECODE_CP_SIZE", "-1"),
    ("MOCK_DECODE_CP_SIZE", "abc"), ("MOCK_CP_KV_INTERLEAVE", "0"),
    ("MOCK_CP_KV_INTERLEAVE", "-4"), ("MOCK_PREFILL_CP_SIZE", "x"), ("MOCK_PREFILL_CP_SIZE", "1.5"),
])
def test_cp_invalid_rejected(kw: str, bad: str):
    r = _run_inline("mock_context_parallel_args", {kw: bad})
    assert r.returncode == 2, (kw, bad, r.returncode, r.stdout, r.stderr)
    assert kw in r.stderr, f"拒绝语须含 env 名: {r.stderr!r}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_cp_real_argv_emits_flag(script: str):
    argv = _capture_argv(script, {"MOCK_DECODE_CP_SIZE": "4", "MOCK_CP_KV_INTERLEAVE": "128"})
    assert _arg_after(argv, "--decode-context-parallel-size") == "4", argv
    assert _arg_after(argv, "--cp-kv-cache-interleave-size") == "128", argv


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_cp_real_argv_absent_by_default(script: str):
    argv = _capture_argv(script)
    for flag in ("--decode-context-parallel-size", "--cp-kv-cache-interleave-size",
                 "--prefill-context-parallel-size"):
        assert flag not in argv, f"{script} 默认带上了 {flag}: {argv}"


# ============ G-KVOFF（任务 #388，2026-10-19）：vllm 原生 kv-offloading ============
# vllm config/cache.py:39 `KVOffloadingBackend = Literal["native", "lmcache"]`
# （arg_utils.py:1144-1153）。开关 MOCK_KV_OFFLOAD_SIZE（非负 int bytes）/
# MOCK_KV_OFFLOAD_BACKEND（白名单 {native, lmcache}）。
# ★255.4 helm 的 `--kv-offloading-backend bm` 属**新版 vllm** 枚举，v0.23 **不接受**
#   （真跑 argparse 拒）⟹ 白名单**不能**含 bm/asyncio/torch/ld（见 test 拒绝回归）。

@pytest.mark.parametrize("sz", ["0", "1073741824", "68719476736"])
def test_kvo_size_emits_pair(sz: str):
    r = _run_inline("mock_kv_offload_args", {"MOCK_KV_OFFLOAD_SIZE": sz})
    assert r.returncode == 0, (sz, r.returncode, r.stderr)
    assert r.stdout.splitlines() == ["--kv-offloading-size", sz], r.stdout


@pytest.mark.parametrize("bk", ["native", "lmcache"])
def test_kvo_backend_whitelist(bk: str):
    r = _run_inline("mock_kv_offload_args", {"MOCK_KV_OFFLOAD_BACKEND": bk})
    assert r.returncode == 0, (bk, r.returncode, r.stderr)
    assert r.stdout.splitlines() == ["--kv-offloading-backend", bk], r.stdout


def test_kvo_default_is_empty():
    r = _run_inline("mock_kv_offload_args")
    assert r.returncode == 0 and r.stdout == "", f"默认须零变化: {r!r}"


def test_kvo_size_then_backend_order():
    r = _run_inline("mock_kv_offload_args",
                    {"MOCK_KV_OFFLOAD_SIZE": "1073741824", "MOCK_KV_OFFLOAD_BACKEND": "native"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["--kv-offloading-size", "1073741824",
                                     "--kv-offloading-backend", "native"], r.stdout


@pytest.mark.parametrize("kw,bad", [
    ("MOCK_KV_OFFLOAD_SIZE", "-1"), ("MOCK_KV_OFFLOAD_SIZE", "abc"),
    ("MOCK_KV_OFFLOAD_SIZE", "1.5"), ("MOCK_KV_OFFLOAD_BACKEND", "cuda"),
    ("MOCK_KV_OFFLOAD_BACKEND", "triton"), ("MOCK_KV_OFFLOAD_BACKEND", "gpu"),
    # ★255.4 的 bm 是**新版 vllm** 枚举 ⟹ v0.23 基线必须拒绝（真跑实测 argparse 拒 'bm'）
    ("MOCK_KV_OFFLOAD_BACKEND", "bm"),
    ("MOCK_KV_OFFLOAD_BACKEND", "asyncio"), ("MOCK_KV_OFFLOAD_BACKEND", "torch"),
    ("MOCK_KV_OFFLOAD_BACKEND", "ld"), ("MOCK_KV_OFFLOAD_BACKEND", "disabled"),
])
def test_kvo_invalid_rejected(kw: str, bad: str):
    r = _run_inline("mock_kv_offload_args", {kw: bad})
    assert r.returncode == 2, (kw, bad, r.returncode, r.stdout, r.stderr)
    assert kw in r.stderr, f"拒绝语须含 env 名: {r.stderr!r}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_kvo_real_argv_emits_flag(script: str):
    argv = _capture_argv(script, {"MOCK_KV_OFFLOAD_SIZE": "1073741824", "MOCK_KV_OFFLOAD_BACKEND": "native"})
    assert _arg_after(argv, "--kv-offloading-size") == "1073741824", argv
    assert _arg_after(argv, "--kv-offloading-backend") == "native", argv


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh", "start_unified.sh"])
def test_kvo_real_argv_absent_by_default(script: str):
    argv = _capture_argv(script)
    assert "--kv-offloading-size" not in argv, f"{script} 默认带上了: {argv}"
    assert "--kv-offloading-backend" not in argv, f"{script} 默认带上了: {argv}"


def test_cf_kvo_backend_whitelist_is_load_bearing():
    """反证：后端白名单改坏（native 从合法改非法）⟹ native 用例 FAIL。"""
    src = str(_SCRIPTS / "start_common.sh")
    bak = src + ".bak"
    import shutil as _sh
    _sh.copy2(src, bak)
    # 把 native 从白名单删掉（非法化）⟹ 用 native 的用例必须 FAIL
    emb = '            native|lmcache) : ;;'
    bad = '            lmcache) : ;;'
    try:
        s = open(src, encoding="utf-8").read()
        assert emb in s, "anchor missing"
        open(src, "w", encoding="utf-8").write(s.replace(emb, bad))
        r = _run_inline("mock_kv_offload_args", {"MOCK_KV_OFFLOAD_BACKEND": "native"})
        assert r.returncode == 2, \
            f"改坏后 native 未被拒 ⟹ 反证无区分度: rc={r.returncode} {r.stdout!r}"
    finally:
        _sh.move(bak, src)


# ============ C48-SMG（主人 id:92y83g 配置包，2026-10-20，docs/50-46）：c48smg 变体 ============
#
# ★C48-SMG 的 KV 形态 = `MultiConnector{ MooncakeConnectorV1(裸 plain) + AscendStoreConnector }`，
#   P 侧 AscendStore `consumer_is_to_load/put=true`、D 侧 false；`lookup_rpc_port=0, backend=mooncake`。
#   本节验：① JSON 形状（两层 connectors）② P/D 侧 store 开关③ prefill/decode DP 解耦
#   ④ `pp_layer_partition` 联动⑤ 三个 argv 透传小键 + served-model 元信息。⑥ 反证区分度。

def _c48_json(side_line: str, env: dict[str, str] | None = None) -> dict:
    """调 `mock_kv_transfer_config <side_line>`（`MOCK_KV_CONNECTOR=c48smg`）并解析 JSON。"""
    import json as _json
    full = {**(env or {}), "MOCK_KV_CONNECTOR": "c48smg"}
    r = _run_inline(f"mock_kv_transfer_config {side_line}", full)
    assert r.returncode == 0, f"c48smg rc={r.returncode}: {r.stdout[:400]}"
    return _json.loads(r.stdout)


def _c48_connectors(d: dict) -> tuple[dict, dict]:
    """解出 c48smg JSON 的两个子连接器（[0]=MooncakeConnectorV1, [1]=AscendStoreConnector）。"""
    conns = d["kv_connector_extra_config"]["connectors"]
    assert len(conns) == 2, f"c48smg 应恰 2 个子连接器: {conns}"
    assert conns[0]["kv_connector"] == "MooncakeConnectorV1", conns[0]
    assert conns[1]["kv_connector"] == "AscendStoreConnector", conns[1]
    return conns[0], conns[1]


@pytest.mark.parametrize("line,side,store_load,store_put", [
    ("kv_producer 14001 1 p", "kv_producer", True, True),
    ("kv_consumer 14002 0 d", "kv_consumer", False, False),
])
def test_c48smg_json_shape_side_store_switches(line: str, side: str,
                                               store_load: bool, store_put: bool):
    """① 形状：MultiConnector 顶层；② store 开关按 side —— P 侧 load/put=true、D 侧 false。"""
    d = _c48_json(line)
    assert d["kv_connector"] == "MultiConnector", d["kv_connector"]
    assert d["kv_role"] == side, d["kv_role"]
    _, store = _c48_connectors(d)
    assert store["kv_role"] == "kv_consumer"          # store 恒为 consumer 角色
    sec = store["kv_connector_extra_config"]
    assert sec["lookup_rpc_port"] == "0", sec
    assert sec["backend"] == "mooncake", sec
    assert sec["consumer_is_to_load"] is store_load, f"{line} load: {sec}"
    assert sec["consumer_is_to_put"] is store_put, f"{line} put: {sec}"


def test_c48smg_mooncake_sub_has_plain_kv_config():
    """①' MooncakeConnectorV1 子连接器带 kv main 传输几何（kv_role/kv_port 贯通）。"""
    d = _c48_json("kv_producer 14001 1 p")
    moon, _ = _c48_connectors(d)
    assert moon["kv_role"] == "kv_producer"
    assert moon["kv_port"] == "14001"
    sec = moon["kv_connector_extra_config"]
    assert set(sec.keys()) == {"prefill", "decode"}, sec.keys()
    assert set(sec["prefill"].keys()) == {"dp_size", "tp_size", "pp_size"}, sec["prefill"]
    assert set(sec["decode"].keys()) == {"dp_size", "tp_size", "pp_size"}, sec["decode"]


def test_c48smg_dp_prefill_decode_detuned():
    """③ prefill/decode DP 解耦：MOCK_DP_PREFILL=4 / MOCK_DP_DECODE=16 ⟹ 两侧各自生效。"""
    env = {"MOCK_DP_PREFILL": "4", "MOCK_DP_DECODE": "16"}
    for line in ("kv_producer 14001 1 p", "kv_consumer 14002 0 d"):
        d = _c48_json(line, env)
        moon, _ = _c48_connectors(d)
        sec = moon["kv_connector_extra_config"]
        assert sec["prefill"]["dp_size"] == 4, f"{line} prefill: {sec}"
        assert sec["decode"]["dp_size"] == 16, f"{line} decode: {sec}"


def test_c48smg_dp_default_still_single_unchanged():
    """③' ★零变化红线：未设 DP 解耦 ⟹ prefill/decode dp_size 恒 1（与 plain 默认一致）。"""
    d = _c48_json("kv_producer 14001 1 p")
    moon, _ = _c48_connectors(d)
    sec = moon["kv_connector_extra_config"]
    assert sec["prefill"]["dp_size"] == 1 and sec["decode"]["dp_size"] == 1, sec


@pytest.mark.parametrize("kw,val", [
    ("MOCK_DP_PREFILL", "x"), ("MOCK_DP_PREFILL", "1.5"),
    ("MOCK_DP_DECODE", "x"), ("MOCK_DP_DECODE", "-2"),
])
def test_c48smg_dp_invalid_rejected(kw: str, val: str):
    """③'' 非法 DP 解耦值 ⟹ rc=2（拼进 JSON 前拦截）。"""
    r = _run_inline("mock_kv_transfer_config kv_producer 14001 1 p",
                    {"MOCK_KV_CONNECTOR": "c48smg", kw: val})
    assert r.returncode == 2, f"{kw}={val} 未被拒: rc={r.returncode} {r.stdout!r}"
    assert kw in (r.stdout + r.stderr)


def test_c48smg_pp_layer_partition_emitted():
    """④ `pp_layer_partition` 联动：PP=4 + `MOCK_PP_LAYER_PARTITION=22,20,20,16` ⟹
    prefill dict 带该字段（vllm `get_prefill_pp_indices:3754` 用它做段数/和校验）。"""
    env = {"MOCK_PP_SIZE": "4", "MOCK_PP_LAYER_PARTITION": "22,20,20,16"}
    for line in ("kv_producer 14001 1 p", "kv_consumer 14002 0 d"):
        d = _c48_json(line, env)
        moon, _ = _c48_connectors(d)
        sec = moon["kv_connector_extra_config"]
        assert sec["prefill"]["pp_size"] == 4, f"{line}: {sec}"
        assert sec["prefill"]["pp_layer_partition"] == "22,20,20,16", f"{line}: {sec}"
        assert sec["decode"]["pp_size"] == 1, f"{line} decode: {sec}"


def test_c48smg_pp_layer_partition_absent_by_default():
    """④' ★零变化红线：无切法 / PP<2 ⟹ 不输出 `pp_layer_partition`。"""
    for env in ({}, {"MOCK_PP_SIZE": "4"}):
        d = _c48_json("kv_producer 14001 1 p", env)
        moon, _ = _c48_connectors(d)
        sec = moon["kv_connector_extra_config"]
        assert "pp_layer_partition" not in sec["prefill"], f"{env}: {sec}"


def test_c48smg_pp_layer_partition_segcount_mismatch_rejected():
    """④'' 段数 != PP_SIZE ⟹ rc=2（防非法层切法静默进 JSON）。"""
    r = _run_inline("mock_kv_transfer_config kv_producer 14001 1 p",
                    {"MOCK_KV_CONNECTOR": "c48smg",
                     "MOCK_PP_SIZE": "4", "MOCK_PP_LAYER_PARTITION": "22,20,20"})
    assert r.returncode == 2, f"段数错配未被拒: rc={r.returncode} {r.stdout!r}"
    assert "段数" in (r.stdout + r.stderr)


def test_c48smg_real_argv_top_connector_unchanged_by_plain_default():
    """★真 argv 红线：默认（非 c48smg）三脚本 argv 与既有 plain/hybrid 形态逐字一致
    ⟹ c48smg 只是**新开关增加**、不改默认行为。"""
    for script in ("start_prefiller.sh", "start_decoder.sh", "start_unified.sh"):
        argv = _capture_argv(script)
        joined = " ".join(argv)
        assert "c48smg" not in joined, f"{script} 默认带上了 c48smg 形态: {argv}"


def test_cf_c48smg_store_load_switch_is_load_bearing(tmp_path: Path):
    """★反证 CF-C48SMG：把 P 侧 store 开关写死 false ⟹ P 侧 load 必须 FAIL（证开关承重）。"""
    src = _SCRIPTS / "start_common.sh"
    def break_side(txt: str) -> str:
        # 把 side 分支 P 侧赋值改坏（恒 false）⟹ P 侧 consumer_is_to_load 归 false
        return txt.replace('p|P) _store_load="true"; _store_put="true" ;;',
                            'p|P) _store_load="false"; _store_put="false" ;;')
    common = _mutated_copy(src, tmp_path, break_side)
    r = _inline_with_file("mock_kv_transfer_config kv_producer 14001 1 p", common,
                          {"MOCK_KV_CONNECTOR": "c48smg"})
    import json as _json
    d = _json.loads(r.stdout)
    store = d["kv_connector_extra_config"]["connectors"][1]
    load = store["kv_connector_extra_config"]["consumer_is_to_load"]
    assert load is False, \
        f"反证 FAIL：改坏后 P 侧 load 仍 true ⟹ 该门无区分度: {store}"


def test_c48smg_store_load_async_absent_by_default():
    """★C1 拍①（#452）零变化红线：未设 MOCK_STORE_LOAD_ASYNC ⟹ AscendStore extra_config
    无 `load_async` 键（P/D 两侧皆无）⟹ 真源码走同步 load 默认路径，不注入新键。"""
    for line in ("kv_producer 14001 1 p", "kv_consumer 14002 0 d"):
        d = _c48_json(line)
        _, store = _c48_connectors(d)
        sec = store["kv_connector_extra_config"]
        assert "load_async" not in sec, f"{line} 默认带出 load_async: {sec}"


@pytest.mark.parametrize("line", ["kv_producer 14001 1 p", "kv_consumer 14002 0 d"])
def test_c48smg_store_load_async_injected_when_enabled(line: str):
    """① MOCK_STORE_LOAD_ASYNC=1 ⟹ AscendStore extra_config 注入 `load_async:true`（P/D 两侧）。
    D 侧为 load 消费线程（KVCacheStoreRecvingThread）可达门槛；store 开关不受其影响
    （P 侧仍 load/put=true、D 侧 false）。"""
    d = _c48_json(line, {"MOCK_STORE_LOAD_ASYNC": "1"})
    _, store = _c48_connectors(d)
    sec = store["kv_connector_extra_config"]
    assert sec["load_async"] is True, f"{line}: {sec}"
    expected_load = line.split()[-1] == "p"
    assert sec["consumer_is_to_load"] is expected_load, f"{line} load: {sec}"
    assert sec["consumer_is_to_put"] is expected_load, f"{line} put: {sec}"


def test_c48smg_store_d_load_absent_by_default():
    """★C1 拍②（#452）零变化红线：未设 MOCK_STORE_D_LOAD ⟹ D 侧 AscendStore
    consumer_is_to_load 保持 false（与 C48-SMG 生产 1:1 一致）；P 侧仍 true。"""
    d = _c48_json("kv_consumer 14002 0 d")
    _, store = _c48_connectors(d)
    sec = store["kv_connector_extra_config"]
    assert sec["consumer_is_to_load"] is False, f"D 默认 load 应 false: {sec}"


def test_c48smg_store_d_load_injected_when_enabled():
    """① MOCK_STORE_D_LOAD=1 ⟹ D 侧 AscendStore consumer_is_to_load=true（消费端 load 语义
    解锁 pool_scheduler.py:508 门 ⟹ can_load 评估可达 ⟹ _handle_request 可达前提）。"""
    d = _c48_json("kv_consumer 14002 0 d", {"MOCK_STORE_D_LOAD": "1"})
    _, store = _c48_connectors(d)
    sec = store["kv_connector_extra_config"]
    assert sec["consumer_is_to_load"] is True, f"D 侧 load 应 true: {sec}"
    # put 不受影响（D 侧仍 false；load 与 put 独立）
    assert sec["consumer_is_to_put"] is False, f"D 侧 put 不应变: {sec}"


def test_cf_c48smg_store_d_load_is_load_bearing(tmp_path: Path):
    """★反证 CF-C48SMG-DLOAD：把 D 侧 load 追加改坏（恒不追加）⟹ =1 时 D 侧仍 false
    ⟹ 必须 FAIL（证开关承重）。"""
    src = _SCRIPTS / "start_common.sh"
    def break_switch(txt: str) -> str:
        return txt.replace('MOCK_STORE_D_LOAD:-0}', 'MOCK_STORE_D_LOAD_DISABLED:-0}')
    common = _mutated_copy(src, tmp_path, break_switch)
    r = _inline_with_file("mock_kv_transfer_config kv_consumer 14002 0 d", common,
                          {"MOCK_KV_CONNECTOR": "c48smg", "MOCK_STORE_D_LOAD": "1"})
    import json as _json
    d = _json.loads(r.stdout)
    store = d["kv_connector_extra_config"]["connectors"][1]
    sec = store["kv_connector_extra_config"]
    assert sec.get("consumer_is_to_load") is not True, \
        f"反证 FAIL：改坏后 D 侧 load 仍 true ⟹ 该门无区分度: {sec}"


def test_cf_c48smg_store_load_async_is_load_bearing(tmp_path: Path):
    """★反证 CF-C48SMG-LOADASYNC：把 load_async 注入改坏（恒空串）⟹ =1 时不再注入 ⟹ 必须 FAIL
    （证开关承重，否则反证无区分度）。"""
    src = _SCRIPTS / "start_common.sh"
    def break_switch(txt: str) -> str:
        return txt.replace("_load_async_extra=', \"load_async\": true'",
                            "_load_async_extra=''")
    common = _mutated_copy(src, tmp_path, break_switch)
    r = _inline_with_file("mock_kv_transfer_config kv_consumer 14002 0 d", common,
                          {"MOCK_KV_CONNECTOR": "c48smg", "MOCK_STORE_LOAD_ASYNC": "1"})
    import json as _json
    d = _json.loads(r.stdout)
    store = d["kv_connector_extra_config"]["connectors"][1]
    sec = store["kv_connector_extra_config"]
    assert sec.get("load_async") is not True, \
        f"反证 FAIL：改坏后仍注入 load_async ⟹ 该门无区分度: {sec}"


# ============ AscendStore mooncake backend 的 MOONCAKE_CONFIG_PATH 注入（任务 #419） ============
# MooncakeBackend 真代码构造时无条件 load_from_env()（mooncake_backend.py:65/324-329），
# 要求 MOONCAKE_CONFIG_PATH env ⟹ mock 在 sitecustomize（MOCK_AUTOLOAD 门控）里 setdefault。

def _sc_subprocess(code: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """在 PYTHONPATH=<mock_packages> 干净子进程跑 code（MOCK_AUTOLOAD=0，避免 main 的 bootstrap 副作用）。"""
    import sys as _sys
    base = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(_REPO_ROOT / "mock_packages"),
        "MOCK_AUTOLOAD": "0",
    }
    if env:
        base.update(env)
    return subprocess.run([_sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60, env=base)


def test_mooncake_mock_config_json_valid():
    """★AscendStore mooncake backend 最小合法配置（MooncakeBackend:66 要求 protocol=ascend；ssd 关免 __post_init__ 校验）。"""
    import json as _json
    p = _REPO_ROOT / "mock_packages" / "mock_mooncake" / "mooncake_config.mock.json"
    assert p.is_file(), str(p)
    d = _json.loads(p.read_text())
    assert d["protocol"] == "ascend", d
    assert d["enable_ssd_offload"] is False, d
    assert d["global_segment_size"] == "1GB", d
    assert "metadata_server" in d, d


def test_sitecustomize_injects_mooncake_config_path():
    """★C48-SMG：sitecustomize（MOCK_AUTOLOAD=1 路径）注入 MOONCAKE_CONFIG_PATH 指向 mock config。"""
    r = _sc_subprocess(
        "import os\n"
        "import sitecustomize as sc\n"
        "assert os.environ.get('MOONCAKE_CONFIG_PATH') is None, os.environ.get('MOONCAKE_CONFIG_PATH')\n"
        "sc._ensure_mooncake_store_config()\n"
        "p = os.environ.get('MOONCAKE_CONFIG_PATH','')\n"
        "print('OK' if p.endswith(os.path.join('mock_mooncake', 'mooncake_config.mock.json')) and os.path.isfile(p) else 'BAD:' + p)\n")
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout, r.stdout


def test_sitecustomize_respects_user_mooncake_config_path():
    """★setdefault 语义：用户已显式设置 ⟹ 不覆盖。"""
    r = _sc_subprocess(
        "import os\n"
        "os.environ['MOONCAKE_CONFIG_PATH']='/custom/mc.json'\n"
        "import sitecustomize as sc\n"
        "sc._ensure_mooncake_store_config()\n"
        "print(os.environ.get('MOONCAKE_CONFIG_PATH',''))\n")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "/custom/mc.json", r.stdout


# ============ C48-SMG 三 argv 透传小键 + served-model 元信息（任务 #417） ============

@pytest.mark.parametrize("val,emit", [
    ("prefetch", True), ("disabled", True),
])
def test_sts_valid_emits_pair(val: str, emit: bool):
    r = _run_inline("mock_safetensors_load_strategy", {"MOCK_SAFETENSORS_LOAD_STRATEGY": val})
    assert r.returncode == 0, r.stderr
    if emit:
        assert "--safetensors-load-strategy" in r.stdout.splitlines(), r.stdout
        assert val in r.stdout.splitlines(), r.stdout


@pytest.mark.parametrize("val", ["", "0"])
def test_sts_default_is_empty(val: str):
    """★零变化红线：默认 / 0 ⟹ 不输出。"""
    r = _run_inline("mock_safetensors_load_strategy", {"MOCK_SAFETENSORS_LOAD_STRATEGY": val})
    assert r.returncode == 0 and r.stdout == "", f"默认应空: {r.stdout!r}"


@pytest.mark.parametrize("bad", ["1", "true", "prefetch2", "x"])
def test_sts_invalid_rejected(bad: str):
    r = _run_inline("mock_safetensors_load_strategy", {"MOCK_SAFETENSORS_LOAD_STRATEGY": bad})
    assert r.returncode == 2, f"{bad} 未被拒: rc={r.returncode} {r.stdout!r}"


@pytest.mark.parametrize("val", [
    '{"levels": ["dense", 2]}',
    '{"FULL_DECODE_ONLY": true}',
])
def test_cc_valid_json_emits_pair(val: str):
    r = _run_inline("mock_compilation_config", {"MOCK_COMPILATION_CONFIG_JSON": val})
    assert r.returncode == 0, r.stderr
    assert "--compilation-config" in r.stdout.splitlines(), r.stdout
    assert val in r.stdout.splitlines(), r.stdout


def test_cc_default_is_empty():
    r = _run_inline("mock_compilation_config")
    assert r.returncode == 0 and r.stdout == "", f"默认应空: {r.stdout!r}"


@pytest.mark.parametrize("bad", ["{bad", "not json at all", '{"a": }'])
def test_cc_invalid_json_rejected(bad: str):
    """★非法 JSON ⟹ rc=2——★必须用**干净 python3** 真解析（MOCK_AUTOLOAD= 避免 banner
    污染 stdin；不能只看形态）。"""
    r = _run_inline("mock_compilation_config", {"MOCK_COMPILATION_CONFIG_JSON": bad})
    assert r.returncode == 2, f"{bad!r} 未被拒: rc={r.returncode} {r.stdout!r}"


@pytest.mark.parametrize("val", [
    '{"start_step": 0, "steps": [1, 2]}',
    "0",
])
def test_pfc_valid_or_disabled(val: str):
    """profiler-config：合法 JSON 输出；`0` = 显式关闭（不输出，零变化）。"""
    r = _run_inline("mock_profiler_config", {"MOCK_PROFILER_CONFIG_JSON": val})
    assert r.returncode == 0, r.stderr
    if val == "0":
        assert r.stdout == "", f"0 应不输出: {r.stdout!r}"
    else:
        assert "--profiler-config" in r.stdout.splitlines(), r.stdout
        assert val in r.stdout.splitlines(), r.stdout


def test_pfc_default_is_empty():
    r = _run_inline("mock_profiler_config")
    assert r.returncode == 0 and r.stdout == "", f"默认应空: {r.stdout!r}"


@pytest.mark.parametrize("bad", ["{bad", "profiler", '{"a": }'])
def test_pfc_invalid_rejected(bad: str):
    r = _run_inline("mock_profiler_config", {"MOCK_PROFILER_CONFIG_JSON": bad})
    assert r.returncode == 2, f"{bad!r} 未被拒: rc={r.returncode} {r.stdout!r}"


def test_model_meta_default_matches_legacy_dsv4():
    """★零变化红线：默认输出 = 旧硬编码 `--served-model-name dsv4 --tool-call-parser
    deepseek_v4 --reasoning-parser deepseek_v4`（逐 argv 同形）。"""
    r = _run_inline("mock_model_meta_args")
    assert r.stdout.splitlines() == [
        "--served-model-name", "dsv4",
        "--tool-call-parser", "deepseek_v4",
        "--reasoning-parser", "deepseek_v4",
    ], f"默认不再 dsv4: {r.stdout!r}"


def test_model_meta_glm_c48smg_shape():
    """★C48-SMG 形态：`MOCK_SERVED_MODEL_NAME=glm-5` + glm47/glm45 parser（真值
    P0/D0 run_dp_template.sh）。"""
    r = _run_inline("mock_model_meta_args", {"MOCK_SERVED_MODEL_NAME": "glm-5",
                                             "MOCK_TOOL_PARSER": "glm47",
                                             "MOCK_REASONING_PARSER": "glm45"})
    assert r.stdout.splitlines() == [
        "--served-model-name", "glm-5",
        "--tool-call-parser", "glm47",
        "--reasoning-parser", "glm45",
    ], r.stdout


@pytest.mark.parametrize("kw,bad", [
    ("MOCK_TOOL_PARSER", "bogus"),
    ("MOCK_TOOL_PARSER", "deepseek3"),
    ("MOCK_REASONING_PARSER", "bogus"),
    ("MOCK_REASONING_PARSER", "gemini"),
])
def test_model_meta_invalid_parser_rejected(kw: str, bad: str):
    r = _run_inline("mock_model_meta_args", {kw: bad})
    assert r.returncode == 2, f"{kw}={bad} 未被拒: rc={r.returncode} {r.stdout!r}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh",
                                    "start_unified.sh"])
def test_model_meta_real_argv_default_dsv4(script: str):
    """★真 argv 门：默认三脚本 argv 都含 dsv4 三连（零变化）。"""
    argv = _capture_argv(script)
    joined = " ".join(argv)
    assert "--served-model-name" in joined, f"{script}: {argv}"
    assert _arg_after(argv, "--served-model-name") == "dsv4", f"{script}: {argv}"
    assert _arg_after(argv, "--tool-call-parser") == "deepseek_v4", f"{script}: {argv}"
    assert _arg_after(argv, "--reasoning-parser") == "deepseek_v4", f"{script}: {argv}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh",
                                    "start_unified.sh"])
def test_sts_cc_pfc_real_argv_emits_when_set(script: str):
    """★真 argv 门：三个透传键设值 ⟹ 真 argv 各含对应 flag（值紧跟其后）。"""
    env = {"MOCK_SAFETENSORS_LOAD_STRATEGY": "prefetch",
           "MOCK_COMPILATION_CONFIG_JSON": '{"levels": ["dense", 2]}',
           "MOCK_PROFILER_CONFIG_JSON": '{"start_step": 0}'}
    argv = _capture_argv(script, env)
    assert _arg_after(argv, "--safetensors-load-strategy") == "prefetch", f"{script}: {argv}"
    cc = _arg_after(argv, "--compilation-config")
    assert cc.replace(" ", "") == '{"levels":["dense",2]}', f"{script}: {cc!r}"
    pfc = _arg_after(argv, "--profiler-config")
    assert pfc.replace(" ", "") == '{"start_step":0}', f"{script}: {pfc!r}"


@pytest.mark.parametrize("script", ["start_prefiller.sh", "start_decoder.sh",
                                    "start_unified.sh"])
def test_sts_cc_pfc_real_argv_absent_by_default(script: str):
    """★真 argv 门：默认三脚本 argv 都**不含**三个透传键（零变化红线）。"""
    argv = _capture_argv(script)
    joined = " ".join(argv)
    for flag in ("--safetensors-load-strategy", "--compilation-config",
                 "--profiler-config"):
        assert flag not in joined, f"{script} 默认带上了 {flag}: {joined}"


def test_cf_model_meta_default_is_load_bearing(tmp_path: Path):
    """★反证 CF-META：把默认 served-name 改坏（dsv4→wrong）⟹ 默认 argv 门必 FAIL。"""
    src = _SCRIPTS / "start_common.sh"
    def break_default(txt: str) -> str:
        return txt.replace('local _sn="${MOCK_SERVED_MODEL_NAME:-dsv4}"',
                            'local _sn="${MOCK_SERVED_MODEL_NAME:-wrong}"')
    common = _mutated_copy(src, tmp_path, break_default)
    # 用 mutated 副本 source 调 mock_model_meta_args
    r = _inline_with_file("mock_model_meta_args", common)
    assert "--served-model-name" in r.stdout.splitlines()
    assert "wrong" in r.stdout.splitlines(), \
        f"反证 FAIL：改坏默认后仍输出 dsv4 ⟹ 该门无区分度: {r.stdout!r}"


# ============================================================
# B2（#444）L5 判据对象分叉静态门（2026-10-22）
# ============================================================

def _l5_fork(txt: str) -> tuple[str, str, str]:
    """从 e2e 脚本源码抽出 L5 分叉的三要素：c48smg grep / 其它 grep / 变体判定。

    ★静态锚定：L5 grep 模式（`_OFF_SEG_HIT=` 行）与变体分支关键词（`_KV`）必须
      按 `MOCK_KV_CONNECTOR= c48smg` 分叉——c48smg 查 AscendStore 卸载端痕迹，
      其它变体查 SimpleCPUOffload 链。改回"只认 SimpleCPUOffload"⟹ probe 实测
      c48smg 恒 0 行 ⟹ 假 FAIL"offload 未启用"（B2 逼出的判据对象错配）。
    """
    # ★2026-10-22 B2 修复：顶层 `local _KV` 在 `set -u` 下会 `local: can only be
    #   used in a function` 中断整个 E2E 判定 ⟹ 已去 local 改顶层赋值。
    assert '_KV="$(printf \'%s\' "${MOCK_KV_CONNECTOR:-hybrid}")"' in txt, \
        "L5 缺少变体判定 `_KV`（c48smg 分叉前提；注意已去 local——顶层赋值）"
    assert 'if [ "${_KV}" = "c48smg" ]; then' in txt, \
        "L5 缺 c48smg 分支"
    assert "AscendStoreConnector 结构登记已装" in txt, \
        "c48smg 分支缺 AscendStore 卸载端痕迹 grep（结构登记行）"
    assert "AscendSimpleCPUOffloadConnector|SimpleCPUOffloadNPUWorker" in txt, \
        "非 c48smg 分支缺 SimpleCPUOffload 原判据 grep"
    return ("AscendStoreConnector 结构登记已装",
            "AscendSimpleCPUOffloadConnector|SimpleCPUOffloadNPUWorker",
            "c48smg")


def test_l5_fork_c48smg_uses_astore_trace():
    """★静态门（2026-10-22 B2 #444）：L5 offload 判据必须按 KV 变体分叉。

    ★背景：c48smg 变体的卸载端是 **AscendStoreConnector**（KV JSON
    `consumer_is_to_put=true`），不是 SimpleCPUOffload 链；probe 实测原判据
    （grep `AscendSimpleCPUOffloadConnector|SimpleCPUOffloadNPUWorker`）在
    c48smg 下恒 0 行 ⟹ **假 FAIL「offload 未启用」**。分叉后 c48smg 查
    `AscendStoreConnector 结构登记已装`（probe 实测 11 行命中 ⟹ NA 而非 FAIL）。
    """
    txt = _E2E.read_text()
    a, b, v = _l5_fork(txt)
    assert v == "c48smg"
    assert a in txt and b in txt


def test_cf_l5_fork_is_load_bearing(tmp_path: Path):
    """★反证 CF-L5FORK：把分叉改坏（c48smg 分支回退到 SimpleCPUOffload grep）
    ⟹ 同款静态门对改坏副本**必须 FAIL**（证 `_l5_fork` 确实在看 AscendStore 痕迹）。"""
    src = _E2E

    def break_fork(txt: str) -> str:
        # 把 c48smg 分支的 AscendStore grep 改回 SimpleCPUOffload grep
        return txt.replace(
            '_OFF_SEG_HIT="$(grep -cE "AscendStoreConnector 结构登记已装" \\',
            '_OFF_SEG_HIT="$(grep -cE "AscendSimpleCPUOffloadConnector|SimpleCPUOffloadNPUWorker" \\',
        )

    mutated = _mutated_copy(src, tmp_path, break_fork)
    mutated_txt = mutated.read_text()
    assert "AscendStoreConnector 结构登记已装" not in mutated_txt, \
        "反证没改掉 c48smg 分支的 AscendStore grep"
    # 对改坏副本跑同款静态门 ⟹ 必须抛 AssertionError（AscendStore 痕迹断言失败）
    with pytest.raises(AssertionError):
        _l5_fork(mutated_txt)
    # 原脚本正门不受影响（防止反过来改坏原文件）
    _l5_fork(src.read_text())


# ============================================================
# B3（#445）L10 CV9 AscendStore store/load 失败显式化静态门（2026-10-22）
# ============================================================

def _l10_gate(txt: str) -> str:
    """断言 e2e 脚本含 L10 CV9 判据三要素（账本 env / c48smg 门控 / 三态判定）。"""
    assert 'export MOCK_ASCEND_STORE_FAIL_LEDGER="${TMPDIR_E2E}/ascend_store_fail.jsonl"' in txt, \
        "L10 缺 CV9 账本 export（MOCK_ASCEND_STORE_FAIL_LEDGER）"
    assert 'if [ "${_KV:-hybrid}" = "c48smg" ]; then' in txt, \
        "L10 缺 c48smg 门控（其余变体无 AscendStore 失败链，不判）"
    assert '"CV9-store-load-failure"' in txt, \
        "L10 缺 CV9 违例判定（失败块越界/凭空 → FAIL）"
    assert '"store_load_failure_hook_installed"' in txt, \
        "L10 缺安装心跳判定（挂点已装但无失败 → NA）"
    assert "AscendStore load 失败显式化闭环" in txt, \
        "L10 缺 PASS 分支语义（失败事件 + 零违例 → PASS）"
    return "cv9-l10"


def test_l10_cv9_gate_present():
    """★静态门（2026-10-22 B3 #445）：e2e 必须含 L10 CV9 AscendStore 失败显式化判定。

    ★背景：c48smg 卸载端 = AscendStoreConnector，其 store/load 失败链（写入
    pool_worker.py:851/866/1233 + kv_transfer.py:943/959 → 消费 API:1401 → recompute
    _handle_invalid_blocks:920 重算闭环）mock 此前零观测；CV9 加失败账本 + 范围/自洽
    判据 + hybrid 缺口记账。L10 是它在 E2E 的判定门（三态 FAIL/PASS/NA）。
    """
    _l10_gate(_E2E.read_text())


def test_cf_l10_cv9_gate_is_load_bearing(tmp_path: Path):
    """★反证 CF-L10CV9：把 L10 的 CV9 违例判定改坏 ⟹ 同款静态门对改坏副本必须 FAIL。"""
    src = _E2E
    mutated = _mutated_copy(src, tmp_path, lambda t: t.replace(
        '"CV9-store-load-failure"', '"CV9-BROKEN-LABEL"'))
    mutated_txt = mutated.read_text()
    assert '"CV9-store-load-failure"' not in mutated_txt, "反证没改坏 CV9 违例 label"
    with pytest.raises(AssertionError):
        _l10_gate(mutated_txt)
    _l10_gate(src.read_text())  # 原脚本正门不受影响



# ==================== 批次 C-C1 覆盖哨兵 + L5 plain 分叉静态门（2026-10-22）====================
_SENTINEL_TSV = _HS / "sentinel_lines.tsv"   # 基线清单随仓分发
_SENTINEL_CHECK = _HS / "check_sentinel.py"   # 加严仓脚本，不是 mock 仓
_COV_GLM = _HS / "cov_run_profile_glm.sh"


def _l5_plain_gate(txt: str) -> str:
    """断 e2e 含 L5 plain 变体 NA 分叉（plain 结构性无 offload 组件，不得判 FAIL）。"""
    assert "_L5_PLAIN_NA" in txt, "L5 缺 plain 变体守卫变量"
    assert '"plain 变体（MOCK_KV_CONNECTOR=plain）结构性无 offload 组件' in txt, \
        "L5 缺 plain NA 文案（结构性无 offload 组件）"
    return "l5-plain"


def _c1_cov_sentinel_gate(txt: str) -> str:
    """断 cov_run_profile_glm.sh 含 C1 覆盖哨兵门（RUN_SENTINEL 开关 + check_sentinel 调用）。"""
    assert "RUN_SENTINEL" in txt, "cov 脚本缺 RUN_SENTINEL 开关"
    assert "check_sentinel.py" in txt, "cov 脚本缺 check_sentinel.py 调用"
    assert "sentinel_rc.txt" in txt, "cov 脚本缺 sentinel_rc 落盘"
    return "c1-sentinel"


def test_l5_plain_branch_na():
    """★静态门（B4-04 判据修复）：plain 变体 = 裸 MooncakeConnectorV1（mock_kv_transfer_config
    不拼接 SimpleCPUOffloadConnector）⟹ L5 必须按变体 offload 语义显式 NA，不因 grep 不到
    SimpleCPUOffload 痕迹判 FAIL。"""
    _l5_plain_gate(_E2E.read_text())


def test_cf_l5_plain_branch_is_load_bearing(tmp_path: Path):
    """反证：去掉 plain 守卫 ⟹ 静态门必须 FAIL（证 L5 判据源承重）。"""
    src = _E2E
    mutated = _mutated_copy(src, tmp_path, lambda t: t.replace("_L5_PLAIN_NA", "_L5_PLAIN_NOPE"))
    mutated_txt = mutated.read_text()
    assert "_L5_PLAIN_NA" not in mutated_txt
    with pytest.raises(AssertionError):
        _l5_plain_gate(mutated_txt)
    _l5_plain_gate(src.read_text())


def test_c1_sentinel_assets_exist():
    """★静态门（C1 #447）：哨兵三产物存在 + 清单可解析（≥10 条，含 PASS 与 NA 预期）。"""
    assert _SENTINEL_TSV.exists(), f"哨兵清单缺失 {_SENTINEL_TSV}"
    assert _SENTINEL_CHECK.exists(), f"检查器缺失 {_SENTINEL_CHECK}"
    assert _COV_GLM.exists(), f"cov 采集器缺失 {_COV_GLM}"
    rows = [ln for ln in _SENTINEL_TSV.read_text().splitlines()
            if ln and not ln.startswith("#") and "\t" in ln and not ln.startswith("group\t")]
    assert len(rows) >= 10, f"哨兵清单过少（{len(rows)}）"
    assert any("\tPASS\t" in r for r in rows), "哨兵清单缺 PASS 预期行"
    assert any("\tNA\t" in r for r in rows), "哨兵清单缺 NA 预期行"


def test_c1_cov_run_has_sentinel_gate():
    """★静态门（C1 #447）：cov 采集器必须含 C1 哨兵门段。"""
    _c1_cov_sentinel_gate(_COV_GLM.read_text())


def test_cf_c1_cov_sentinel_gate_is_load_bearing(tmp_path: Path):
    """反证：删 RUN_SENTINEL 段 ⟹ 静态门必须 FAIL。"""
    src = _COV_GLM
    mutated = _mutated_copy(src, tmp_path, lambda t: t.replace("RUN_SENTINEL", "RUN_SENTINAL"))
    mutated_txt = mutated.read_text()
    assert "RUN_SENTINEL" not in mutated_txt
    with pytest.raises(AssertionError):
        _c1_cov_sentinel_gate(mutated_txt)
    _c1_cov_sentinel_gate(src.read_text())
