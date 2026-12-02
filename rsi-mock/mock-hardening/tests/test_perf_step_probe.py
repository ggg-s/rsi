"""#512 打点诊断件（perf_step_probe）回归测试（2026-10-29）。

验证：默认关（零行为）；MOCK_STEP_PROBE=1 时装守卫三段 + KV 传输；
stats()/flush() 输出正确；仅打点不改变守卫结果语义。
"""
import importlib.util
import textwrap
import tempfile

import pytest

_REAL_VLLM_ASCEND = importlib.util.find_spec("vllm_ascend")
pytestmark = pytest.mark.skipif(
    _REAL_VLLM_ASCEND is not None and "mock" not in str(_REAL_VLLM_ASCEND.origin or ""),
    reason="该用例验证无真实 vllm_ascend 时的 mock 兜底引导链，本环境已安装真实 vllm_ascend",
)


def _run_probe_py(code: str, env_extra: dict | None = None) -> tuple[int, str]:
    import os
    import subprocess
    import sys

    # ★子进程要 import `mock_torch_npu` ⟹ PYTHONPATH 必须指向 **mock 仓** 的
    #   `mock_packages/`（加严仓里没有这些包）。两仓布局由 `_paths` 统一解析。
    from _paths import MOCK_PACKAGES

    base = str(MOCK_PACKAGES)
    env = {
        "PYTHONPATH": base,
        "MOCK_AUTOLOAD": "1",
        "MOCK_BIGOP_STD_GUARD": "1",
        "PATH": os.environ.get("PATH", ""),
    }
    if env_extra:
        env.update(env_extra)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as f:
        f.write(textwrap.dedent(code))
        script = f.name
    r = subprocess.run([sys.executable, script], env=env,
                       capture_output=True, text=True, timeout=120)
    os.unlink(script)
    return r.returncode, (r.stdout + "\n" + r.stderr)


class TestPerfStepProbe:
    def test_default_disabled_zero_change(self):
        """默认（无 MOCK_STEP_PROBE）：install 拒绝 + stats.enabled=False +
        守卫结果语义不变（同 shape 复用同一 buffer + 默认仍清零）。"""
        code = """
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            from mock_torch_npu import perf_step_probe as p
            assert p.enabled() is False, "默认应关"
            assert p.install() is False, "未启用不得安装"
            assert p.stats()["enabled"] is False
            # 守卫本身正常（同 shape 复用 + 默认清零）
            z1 = g._result_like((2, 4096), torch.randn(2, 4096))
            z2 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z1.data_ptr()) == int(z2.data_ptr())
            z1.fill_(7)
            z3 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert bool((z3 == 0).all()), "默认关插桩不得改变守卫语义"
            print("PROBE_DEFAULT_OFF_OK")
        """
        rc, out = _run_probe_py(code)
        assert rc == 0 and "PROBE_DEFAULT_OFF_OK" in out, out

    def test_enabled_installs_and_records_guard(self):
        """MOCK_STEP_PROBE=1：install 成功；守卫三段计数>0 且 sum_ms>0；
        p50/p95/max 产出；守卫返回仍是合法结构替身（不改语义）。"""
        code = """
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            from mock_torch_npu import perf_step_probe as p
            assert p.enabled() is True
            # sitecustomize（MOCK_AUTOLOAD=1）在解释器启动时已自动装；幂等 install
            # 在此返回 False 属正常（避免双装），但统计必须已就位。
            p.install()
            # 触发守卫命中路径：语义判定 + zeros 构造（含 pool）
            t = torch.randn(2, 4096)
            for _ in range(30):
                g._has_npu_semantic_arg((t,))
                g._result_like((2, 4096), t)
                g._result_like((4, 4096), torch.randn(4, 4096))
            st = p.stats()
            assert st["enabled"] is True
            for seg in ("sem", "result_like", "pool_zeros"):
                assert st.get(seg, {}).get("cnt", 0) > 0, f"{seg} 应被记录"
                assert st[seg]["sum_ms"] > 0 and st[seg]["avg_us"] > 0
                assert st[seg]["p50_us"] >= 0 and st[seg]["max_us"] > 0
            print("PROBE_RECORD_OK", st)
        """
        env = {"MOCK_STEP_PROBE": "1"}
        rc, out = _run_probe_py(code, env_extra=env)
        assert rc == 0 and "PROBE_RECORD_OK" in out, out

    def test_flush_dumps_jsonl(self):
        """flush() 把聚合落成 MOCK_STEP_PROBE_FILE 一行（type=step_probe）。"""
        code = """
            import torch, json
            from mock_torch_npu import std_op_npu_guard as g
            from mock_torch_npu import perf_step_probe as p
            p.install()
            t = torch.randn(2, 4096)
            for _ in range(20):
                g._has_npu_semantic_arg((t,))
                g._result_like((2, 4096), t)
            p.flush()
            rows = [json.loads(l) for l in open(p._PROBE._dump_path)]
            assert rows, "应已落盘"
            last = rows[-1]
            assert last.get("type") == "step_probe"
            assert last.get("sem", {}).get("cnt", 0) > 0
            print("PROBE_FLUSH_OK", rows[-1])
        """
        with tempfile.TemporaryDirectory() as d:
            env = {"MOCK_STEP_PROBE": "1",
                   "MOCK_STEP_PROBE_FILE": f"{d}/probe.jsonl"}
            rc, out = _run_probe_py(code, env_extra=env)
            assert rc == 0 and "PROBE_FLUSH_OK" in out, out

    def test_vllm_wrap_lazy_safe_on_no_vllm_env(self):
        """惰性 wrap 安全（无 vllm 环境，守护线程 0.5s 轮询会反复调用）：
        maybe_wrap_vllm_v1() 在 vllm 未加载时返回 0、不抛异常、不执行任何
        import（本机无 vllm 包）；多轮幂等后 _WRAPPED 集仍空。
        #512 时序铁则回归：sitecustomize 早期不得主动 import vllm。"""
        code = """
            import sys
            from mock_torch_npu import perf_step_probe as p
            p._VLLM_WATCH_STARTED = True  # 禁真起线程，只验探测逻辑
            # 快照既有 vllm* 键（mock_packages 自带假 vllm_ascend，属合法预载）
            before = {k for k in sys.modules if k.startswith(("vllm",))}
            for _ in range(20):
                assert p.maybe_wrap_vllm_v1() == 0, "无 vllm.v1/vllm_src 目标不应 wrap 到任何段"
            assert p._WRAPPED == set()
            after = {k for k in sys.modules if k.startswith(("vllm",))}
            assert after <= before, f"maybe_wrap 不得触发新增 import: {after - before}"
            print("VLLM_LAZY_SAFE_OK", len(before), len(after))
        """
        rc, out = _run_probe_py(code)
        assert rc == 0 and "VLLM_LAZY_SAFE_OK" in out, out

    def test_vllm_wrap_fake_module_wrapped_once(self):
        """wrap 语义锁死：往 sys.modules 塞假 vllm 模块后 maybe_wrap 能 wrap 真段；
        多轮幂等（每 (模块, 属性) 仅一次）；wrap 后的段名进统计。"""
        code = """
            import sys, time
            from mock_torch_npu import perf_step_probe as p
            from mock_torch_npu import std_op_npu_guard as g
            # 假 vllm 模块（模拟"vllm 已由自身引导链加载完"）
            import types
            fake_core = types.ModuleType("vllm.v1.engine.core")
            class EngineCore:
                def step(self):
                    return 1
            fake_core.EngineCore = EngineCore
            sys.modules["vllm.v1.engine.core"] = fake_core
            p.install()
            # 第一轮 wrap
            n1 = p.maybe_wrap_vllm_v1()
            assert n1 == 1, f"应 wrap 1 段，got {n1}"
            n2 = p.maybe_wrap_vllm_v1()
            assert n2 == 0, "幂等：不得重复 wrap"
            # 一次真实调用应落 vllm_step 段
            p._camel = None
            EngineCore().step() if hasattr(EngineCore, "step") else None
            for _ in range(5):
                g._result_like((2, 2), __import__("torch").randn(2, 2))
            st = p.stats()
            assert st["vllm_step"]["cnt"] == 1, st
            assert st["vllm_step"]["sum_ms"] > 0
            del sys.modules["vllm.v1.engine.core"]
            print("VLLM_WRAP_ONCE_OK", st["vllm_step"])
        """
        env = {"MOCK_STEP_PROBE": "1"}
        rc, out = _run_probe_py(code, env_extra=env)
        assert rc == 0 and "VLLM_WRAP_ONCE_OK" in out, out
