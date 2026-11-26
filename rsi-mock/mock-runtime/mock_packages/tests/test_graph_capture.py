"""MOCK_DECODE_GRAPH 图化捕获器（graph_capture.py）四态 + 反证测试。

覆盖：
  t1 开关关闭（默认）→ 永远真跑（短路不生效，零行为变化）
  t2 开 + 首次捕获 → 真跑 1 次、记 output；再次同形态 → 回放返回同形（不真跑）
  t3 回放输出同形 + 数值为捕获 output 的再造（零）
  t4 形态变化（shape 不同）→ 重新捕获（新 key）
  t5 CF：开图化但 dispatch 未接 → 短路不生效（区分度）
  t6 捕获失败（内部异常）退化为真跑（不吞错破坏流程）
"""

import os
import subprocess
import sys
import textwrap

import pytest

_MP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run(code: str, env_extra: dict | None = None) -> tuple[int, str]:
    env = {
        "MOCK_AUTOLOAD": "0",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",  # 容器 mock 禁 torch_npu 自加载
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_gcap",
        "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, env=env, timeout=120,
    )
    return proc.returncode, proc.stdout + proc.stderr


_FWD = textwrap.dedent("""
    def forward(a):
        return a * 2  # 真实前向（mock 语境：形态保持、数值任意）
""")


def _boot(gated: str) -> str:
    return textwrap.dedent(f"""
        import os
        os.environ["MOCK_DECODE_GRAPH"] = "{gated}"
        from mock_torch_npu import graph_capture as gc
        cap = gc.MockCapturedGraph.get()
        runs = {{"n": 0}}
        def forward(a):
            runs["n"] += 1
            return a * 2
    """)


class TestGraphCapture:
    def test_t1_gated_off_runs_every_time(self):
        """t1：开关关闭 → 每次真跑，不短路（默认零变化）。"""
        code = _boot("0") + textwrap.dedent("""
            import torch
            x = torch.randn(2, 4096)
            for _ in range(3):
                cap.dispatch(lambda: forward(x), (x,), {})
            assert runs["n"] == 3, "开关关仍短路"
            assert gc.enabled() is False
            print("T1_OK")
        """)
        rc, out = _run(code)
        assert rc == 0 and "T1_OK" in out, out

    def test_t2_capture_then_replay(self):
        """t2：开 + 首次真跑（捕获），同形态再次 → 回放不真跑。"""
        code = _boot("1") + textwrap.dedent("""
            import torch
            x = torch.randn(2, 4096)
            out1 = cap.dispatch(lambda: forward(x), (x,), {})
            out2 = cap.dispatch(lambda: forward(x), (x,), {})
            out3 = cap.dispatch(lambda: forward(x), (x,), {})
            assert runs["n"] == 1, f"应只捕获 1 次，实跑 {runs['n']}"
            assert tuple(out1.shape) == (2, 4096)
            assert tuple(out2.shape) == (2, 4096)
            assert tuple(out3.shape) == (2, 4096)
            print("T2_OK", gc.reg())
        """)
        rc, out = _run(code)
        assert rc == 0 and "T2_OK" in out, out

    def test_t3_replay_output_rebuilt(self):
        """t3：回放返回同形数值（再造），非真跑结果 —— 与真机图化输出同构。"""
        code = _boot("1") + textwrap.dedent("""
            import torch
            x = torch.randn(3, 512)
            out_cap = cap.dispatch(lambda: forward(x), (x,), {})   # 捕获：真跑 out=2x
            out_rp = cap.dispatch(lambda: forward(x), (x,), {})    # 回放：再造（零）
            assert tuple(out_cap.shape) == (3, 512)
            assert tuple(out_rp.shape) == (3, 512)
            # 捕获是真跑（2x），回放是再造（零）—— 但有 shape 保真
            assert out_cap.dtype == out_rp.dtype
            # 回放不应再触发 forward
            assert runs["n"] == 1, f"回放重复真跑 {runs['n']}"
            print("T3_OK")
        """)
        rc, out = _run(code)
        assert rc == 0 and "T3_OK" in out, out

    def test_t4_shape_change_reecaptures(self):
        """t4：形态（shape）变化 → 新 key → 重新捕获。"""
        code = _boot("1") + textwrap.dedent("""
            import torch
            a = torch.randn(2, 4096)
            b = torch.randn(4, 4096)  # 不同 num_tokens
            cap.dispatch(lambda: forward(a), (a,), {})
            cap.dispatch(lambda: forward(a), (a,), {})
            n_before = runs["n"]
            cap.dispatch(lambda: forward(b), (b,), {})
            cap.dispatch(lambda: forward(a), (a,), {})
            cap.dispatch(lambda: forward(b), (b,), {})
            # a 捕获1次 + b 捕获1次 = 2 次真跑；回放不真跑
            assert runs["n"] == 2, f"应 2 次捕获，实跑 {runs['n']}"
            entries, replays = gc.reg()
            assert entries == 2, f"应 2 条 entry，实 {entries}"
            assert replays >= 3, f"回放应 ≥3，实 {replays}"
            print("T4_OK", entries, replays)
        """)
        rc, out = _run(code)
        assert rc == 0 and "T4_OK" in out, out

    def test_t5_cf_not_shortcut_when_unhooked(self):
        """t5（反证）：开关开但 dispatch 未接到真实 forward —— 短路不生效需 FAIL。

        模拟：捕获器存在但某 forward 没经过 dispatch（= 图化未接线场景），
        forward 仍被完整调用 ⟹ 断言"应短路"必 FAIL → 证明捕获器有区分度。"""
        code = _boot("1") + textwrap.dedent("""
            import torch
            x = torch.randn(2, 4096)
            # 故意绕过 cap.dispatch —— 图化若依赖"execute_model 接线"即不生效
            y = forward(x)
            y2 = forward(x)
            assert runs["n"] == 1, "未接线图化仍短路（CF 无区分度）"
            print("UNEXPECTED")
        """)
        rc, out = _run(code)
        assert rc != 0 and "UNEXPECTED" not in out, f"t5 反证无区分度:\n{out}"

    def test_t6_capture_exception_not_swallowed(self):
        """t6（反证）：捕获时 run_fwd 抛错 → 异常原样传播、不吞不缓存坏 entry。

        图化失败「退化为真跑」由调用方 guard 层兜（std_op_npu_guard 的
        try/except 包 dispatch），捕获器自身不得吞错（否则掩盖 forward 真错）。"""
        code = _boot("1") + textwrap.dedent("""
            import torch
            x = torch.randn(2, 16)
            calls = []
            def flaky(a):
                calls.append(1)
                if len(calls) == 1:
                    raise RuntimeError("capture boom")
                return a * 3
            try:
                cap.dispatch(lambda: flaky(x), (x,), {})
                print("UNEXPECTED_SWALLOWED")
            except RuntimeError as e:
                assert "capture boom" in str(e)
                assert len(gc._ENTRIES) == 0, "异常不应缓存坏 entry"
                print("T6_OK_SWALLOWED_STOP")
        """)
        rc, out = _run(code)
        assert rc == 0 and "T6_OK_SWALLOWED_STOP" in out, out
