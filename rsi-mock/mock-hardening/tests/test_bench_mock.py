# 压测接入（#421/#422）脚本静态门 —— 本机可跑，不碰容器。
#
# 覆盖：bench_mock.sh case_spec 格式契约 / _bench_run_*.sh 语法 / longcode_client.py 解析面 /
#       bench_mock.sh --dry-run 计划可解析（本地 shell 抽取，不动 SSH）。
import os
import re
import subprocess
import sys

import pytest

from _paths import HARDENING_SCRIPTS as _HS, MOCK_PACKAGES as _MP  # noqa: E402

# ★两仓边界：`bench_mock.sh` / `_bench_run_*.sh` 属加严仓；
#   `longcode_client.py` 是 mock 侧的压测客户端实现，属 mock 仓。
SCRIPTS = str(_HS)
CLIENT = str(_MP / "bench" / "longcode_client.py")


def _sh_out(args, env=None, timeout=60):
    p = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, **(env or {})},
    )
    return p


def test_bench_mock_sh_syntax(tmp_path):
    """三个 bench 脚本必须是可解析的 bash（禁硬伤）。"""
    for name in ("bench_mock.sh", "_bench_run_one.sh", "_bench_run_longcode.sh"):
        p = _sh_out(["bash", "-n", os.path.join(SCRIPTS, name)])
        assert p.returncode == 0, f"{name} bash -n 失败: {p.stderr}"


def test_longcode_client_help_ok():
    """longcode_client.py 参数解析面可用（--help exit 0）。"""
    p = subprocess.run(
        [sys.executable, CLIENT, "--help"], capture_output=True, text=True, timeout=60
    )
    assert p.returncode == 0
    assert "--num-prompts" in p.stdout
    assert "--target-tokens" in p.stdout


def test_longcode_client_help_has_official_mode():
    """官方数据模式参数（--official/--data-dir，#425）必须存在于解析面。"""
    p = subprocess.run(
        [sys.executable, CLIENT, "--help"], capture_output=True, text=True, timeout=60
    )
    assert p.returncode == 0
    assert "--official" in p.stdout
    assert "--data-dir" in p.stdout


def _spec_envs(func_name):
    body = open(os.path.join(SCRIPTS, "bench_mock.sh"), encoding="utf-8").read()
    m = re.search(rf"{func_name}\(\) \{{\s*\n\s*echo \"([^\"]*)\"", body)
    assert m, f"bench_mock.sh 缺 {func_name}()"
    return m.group(1)


def test_bench_mock_official_spec_present():
    """official_spec() 必须给出可承载官方长上下文的形态：DSV4 + MML 262144 + 逃生阀
       （官方 32K~256K 档 prompt ∈ [15K,180K] token）。"""
    envs = _spec_envs("official_spec")
    assert "MOCK_MAX_MODEL_LEN=262144" in envs, "官方模式必须抬 MML 到 262144"
    assert "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1" in envs, "官方模式必须开逃生阀（derived_max=1024 硬拒）"
    assert "MOCK_SERVED_MODEL_NAME=dsv4" in envs, "官方模式服务名必须 dsv4"
    assert "dsv4-w8a8" in envs, "官方模式必须用 DSV4 假权重"
    assert " " not in envs, "official_spec 含空格（ssh 拆词红线，必须用 , 连接）"


def test_bench_mock_glm_official_spec_c48smg():
    """glm_official_spec() 必须是 C48-SMG 骨架（#426）：GLM 假权重 + c48smg KV（plain+store）
       + PP4 层切 22,20,20,16 + TP2 + MML 262144 + 逃生阀 + served glm-5（防 404）。"""
    envs = _spec_envs("glm_official_spec")
    assert "MOCK_SERVED_MODEL_NAME=glm-5" in envs, "GLM 官方模式服务名必须 glm-5（否则客户端 404）"
    assert "glm52-w4a8c8" in envs, "GLM 官方模式必须用 GLM 假权重"
    assert "MOCK_KV_CONNECTOR=c48smg" in envs, "GLM 官方模式必须 c48smg KV（MultiConnector{plain+store}）"
    assert "MOCK_PP_SIZE=4" in envs, "C48-SMG 是 PP4"
    assert "MOCK_PP_LAYER_PARTITION=22,20,20,16" in envs, "C48-SMG PP 层切 22,20,20,16"
    assert "MOCK_TP_SIZE=2" in envs, "C48-SMG TP2"
    assert "MOCK_MAX_MODEL_LEN=262144" in envs, "GLM 官方模式必须抬 MML 到 262144"
    assert "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1" in envs, "GLM 官方模式必须开逃生阀"
    assert "MOCK_TOOL_PARSER=glm47" in envs and "MOCK_REASONING_PARSER=glm45" in envs, \
        "GLM 官方模式必须带 glm parser"
    assert " " not in envs, "glm_official_spec 含空格（ssh 拆词红线，必须用 , 连接）"


def test_bench_mock_glm_official_dryrun():
    """--longcode-official-glm <split> dry-run 计划出 C48-SMG 骨架且带 PP/KV 标志。"""
    p = _sh_out(["bash", os.path.join(SCRIPTS, "bench_mock.sh"), "--dry-run", "--longcode-official-glm", "32K"], timeout=120)
    assert p.returncode == 0, p.stderr
    assert "GLM-C48-SMG" in p.stdout, "GLM 官方 dry-run 计划须标注 C48-SMG"
    assert "MOCK_KV_CONNECTOR=c48smg" in p.stdout
    assert "MOCK_PP_LAYER_PARTITION=22,20,20,16" in p.stdout
    assert "MOCK_MAX_MODEL_LEN=262144" in p.stdout


def test_bench_mock_official_dryrun_and_zero_change():
    """--longcode-official <split> dry-run 计划出官方 spec；默认 --longcode 仍是 GLM（零变化红线）。"""
    p = _sh_out(["bash", os.path.join(SCRIPTS, "bench_mock.sh"), "--dry-run", "--longcode"], timeout=120)
    assert p.returncode == 0, p.stderr
    assert "MOCK_SERVED_MODEL_NAME=glm-5" in p.stdout, "默认 --longcode 必须仍是 GLM 载荷等价（零变化）"
    assert "MOCK_MAX_MODEL_LEN=262144" not in p.stdout, "默认 --longcode 不得带官方 MML 抬升"
    q = _sh_out(["bash", os.path.join(SCRIPTS, "bench_mock.sh"), "--dry-run", "--longcode-official", "32K"], timeout=120)
    assert q.returncode == 0, q.stderr
    assert "MOCK_MAX_MODEL_LEN=262144" in q.stdout, "官方 dry-run 计划必须含 MML 抬升"
    assert "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1" in q.stdout, "官方 dry-run 计划必须含逃生阀"


def test_runner_env_split_preserves_comma_values():
    """runner 的 env 切分只按「条目逗号」切，不能把值内部的逗号炸开（#426 实测：
       naive ${SRV_ENVS//,/ } 把 MOCK_PP_LAYER_PARTITION=22,20,20,16 炸成裸词 ⟹
       env: '20': No such file ⟹ 引擎起不来）。必须用「逗号后跟 KEY=」的正则切分。"""
    for fname in ("_bench_run_one.sh", "_bench_run_longcode.sh"):
        body = open(os.path.join(SCRIPTS, fname), encoding="utf-8").read()
        assert "SRV_ENVS//,/ " not in body, \
            f"{fname}: 仍是 naive 全量逗号替换（会把层切表炸掉）"
        assert re.search(r"sed -E 's/,\(\[A-Za-z\]\[A-Za-z0-9_\]\*=\)/", body), \
            f"{fname}: 缺「逗号后跟 KEY=」切分正则"
        assert "22,20,20,16" in open(os.path.join(SCRIPTS, "bench_mock.sh"), encoding="utf-8").read(), \
            "bench_mock.sh 的 C48-SMG spec 必须带 PP 层切表（本门随 spec 变更联动）"


def test_runner_official_args_passthrough():
    """长代码 runner 必须把官方 split 透传给客户端（第 3 参 + --official/--data-dir 驱动）。"""
    body = open(os.path.join(SCRIPTS, "_bench_run_longcode.sh"), encoding="utf-8").read()
    assert 'OFFSPLIT="${3:-${LONGBENCH_OFFICIAL:-}}"' in body, "runner 未取第 3 参 official split"
    assert '--official "${OFFSPLIT}"' in body, "runner 未把 --official 透传给客户端"
    assert "--data-dir" in body, "runner 未透传 --data-dir"
    assert "official_split=%s" in body, "runner summary 缺 official_split 字段"


def _extract_case_specs():
    """从 bench_mock.sh 的 case_spec() 提取 name:server:cfg 三元组（用 sed 抽取，不跑 SSH）。"""
    body = open(os.path.join(SCRIPTS, "bench_mock.sh"), encoding="utf-8").read()
    specs = []
    for m in re.finditer(r"^\s*(bs-\w+)\)\s+echo \"([^\"]*)\"\s*;;", body, re.M):
        name, cfg = m.group(1), m.group(2)
        specs.append((name, cfg))
    return specs


def test_case_spec_format_contract():
    """case_spec 输出必须含 2 段（server | bench-cfg），bench-cfg 恰 7 个逗号字段，
       且 server-envs 不含空格（ssh 拆词红线）、bench 每字段非空。"""
    specs = _extract_case_specs()
    assert specs, "bench_mock.sh 里应能抽到 bs-* 用例（硬编码名单本身可漂移 ⟹ 由本门钉住）"
    for name, cfg in specs:
        assert ":" in cfg, f"{name}: 缺 ':' 分隔 server/bench"
        srv, bench = cfg.split(":", 1)
        assert " " not in srv, f"{name}: server-envs 含空格（ssh 拆词红线，必须用 , 连接）"
        fields = bench.split(",")
        assert len(fields) == 7, f"{name}: bench-cfg 应 7 字段，got {len(fields)}: {bench}"
        assert all(f != "" for f in fields), f"{name}: bench-cfg 有空字段: {bench}"


def test_case_spec_tokens_and_model_consistent():
    """每个用例的 model（served-model = 客户端 body 的 model）与 tokenizer 目录家族一致（防 404）。"""
    specs = _extract_case_specs()
    for name, cfg in specs:
        bench = cfg.split(":", 1)[1]
        fields = bench.split(",")
        model, tokenizer = fields[5], fields[6]
        assert model != "", f"{name}: model 空"
        assert tokenizer.startswith("/mock_910b/"), f"{name}: tokenizer 应给容器内绝对路径: {tokenizer}"
        # 弱家族一致性：served-model 前缀与 tokenizer 目录家族对应（glm-* ↔ glm52*，dsv* ↔ dsv4*）
        fam = tokenizer.split("/")[-1]  # e.g. glm52-w4a8c8 / dsv4-w8a8
        assert model.split("-")[0].lower() in fam.lower(), \
            f"{name}: model={model} 与 tokenizer 族 {fam} 不一致"


def test_bench_mock_sh_dryrun_plan():
    """bench_mock.sh --dry-run 计划里应覆盖默认两个用例且 longcode 计划存在。
       仅验证宿主侧参数解析（--dry-run 不触 SSH）。"""
    p = _sh_out(["bash", os.path.join(SCRIPTS, "bench_mock.sh"), "--dry-run"], timeout=120)
    assert p.returncode == 0, p.stderr
    assert "bs-dsv4" in p.stdout and "bs-glm" in p.stdout


def test_runner_uses_start_multi_pd_and_cleanup():
    """容器侧 runner 必须走 start_multi_pd（复用既有起停编排）且 teardown 用 TERM（禁 kill -9 遗留 shm）。"""
    for fname in ("_bench_run_one.sh", "_bench_run_longcode.sh"):
        body = open(os.path.join(SCRIPTS, fname), encoding="utf-8").read()
        assert "start_multi_pd.sh" in body, f"{fname} 未复用 start_multi_pd"
        assert "kill -TERM" in body, f"{fname} 收尾未用 TERM"
        assert "MOCK_MULTI_LOG_DIR" in body, f"{fname} 未固化多实例日志目录"


def test_runner_gates_server_errors():
    """runner 判据必须包含 P/D/proxy 日志零错误（稳定性门），不能只看客户端成功。"""
    for fname in ("_bench_run_one.sh", "_bench_run_longcode.sh"):
        body = open(os.path.join(SCRIPTS, fname), encoding="utf-8").read()
        assert re.search(r"multi/(p0|d0|proxy)\.log", body), f"{fname} 未 grep 子进程日志"
        assert "Traceback|RuntimeError|ValidationError" in body, f"{fname} 错误关键词集合缺失"


def test_runner_uses_healthcheck_not_v1models():
    """proxy 只提供 /healthcheck（/v1/models=404）⟹ 就绪探测必须走 /healthcheck。"""
    for fname in ("_bench_run_one.sh", "_bench_run_longcode.sh"):
        body = open(os.path.join(SCRIPTS, fname), encoding="utf-8").read()
        assert "/healthcheck" in body, f"{fname} 未用 /healthcheck 探测 proxy"
        assert "/v1/models\"" not in body, f"{fname} 误用 /v1/models（proxy 会 404）"


def test_runner_waits_engine_double_ready():
    """★核心纪律：只等 proxy 会过早（P/D 引擎启动要数分钟）⟹ 必须同时等 P/D 的
       'Application startup complete'（e2e 双就绪口径），否则请求过早=500 + 假崩。"""
    for fname in ("_bench_run_one.sh", "_bench_run_longcode.sh"):
        body = open(os.path.join(SCRIPTS, fname), encoding="utf-8").read()
        assert "Application startup complete" in body, f"{fname} 缺引擎就绪判据"
        assert "engine_ready()" in body, f"{fname} 缺 engine_ready 函数"


def test_runner_buckets_teardown_artifact():
    """稳定性判据必须把「已知 teardown 伪影 EngineDeadError」排除出真错误计数
       （请求已正常返回后关引擎的上报，非崩溃——50-46 §7.3 同型判定），并做空日志保护。"""
    for fname in ("_bench_run_one.sh", "_bench_run_longcode.sh"):
        body = open(os.path.join(SCRIPTS, fname), encoding="utf-8").read()
        assert "SER_ERR=" in body and "SER_ART=" in body, f"{fname} 缺错误分桶"
        assert "EngineDeadError" in body, f"{fname} 未排除 EngineDeadError 伪影"
        assert '[ -z "${LOG_ALL}" ]' in body, f"{fname} 缺空日志保护"
