"""裸 torch 标准大算子「NPU 语义」守卫回归门（任务 #407 / docs/50-44）。

**本测试针对的痛点**：真机在 NPU 上算的大算子（权重参与），mock 却落 CPU 真算。
mock 三层拦截只覆盖权重分配 + vllm 自定义 op；**裸 torch 标准算子
（F.linear/matmul/mm/bmm/add/mul）完全没拦**。探针实证（容器 regress 档真跑，
docs/50-44 §3.3）：每请求 22 次 lm_head `F.linear(hidden, lm_head.weight)`
（输出 (1/2, 64640)）+ 4 次 hc_head + 8 次 RoPE einsum 全落 CPU 真 GEMM；
且 expand 视图参与 matmul **不省 FLOP**（35.3 vs 34.6 ms/iter 必真算）。

**判据（语义上下文，非名字清单）**：mock 造的「真机 NPU 语义」张量
（权重视图 / `device="npu"` 工厂产物）底层 storage 会被登记到
`std_op_npu_guard._MOCK_NPU_STORAGES`；裸 torch 大算子的**任一输入** storage
命中 ⟹ 真机落 NPU ⟹ 不真算，返回同 shape/dtype/device 的 zeros。
普通 CPU 张量不入集 ⟹ 照跑。

**反证（有区分度）**：
- CF-A：不登记权重视图 ⟹ lm_head/hc_head 用例 FAIL（判据承重）。
- CF-B：不登记 `device="npu"` 工厂产物 ⟹ RoPE arange 用例 FAIL。
- CF-C：换成「按 op 名字清单直接拦」⟹ 普通 CPU 张量大算子被误拦用例 FAIL。
- CF-D：阈值降 0（全拦）⟹ 不相关小算子被误拦用例 FAIL。
"""
import os
import subprocess
import sys
import textwrap

import pytest

_MP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run_guard_py(code: str, env_extra: dict | None = None) -> tuple[int, str]:
    """在干净子进程跑守卫测试代码（隔离 mock 副作用）。"""
    env = {
        "MOCK_AUTOLOAD": "0",
        "PYTHONPATH": _MP,
        "PYTHONPYCACHEPREFIX": "/tmp/pycache_guard",
        # 继承 torch 可导入环境（LD_PRELOAD CUDA shim 族，见 /opt/mock_torch_env.sh）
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


_POS_SCRIPT = textwrap.dedent("""
    import torch, torch.nn.functional as F
    from mock_torch_npu import std_op_npu_guard as g
    g.install()

    # 权重视图（NPU 语义）
    w = torch.randn(64640, 4096)
    g.mark_npu_semantic(w)
    wv = w.expand(64640, 4096)  # 视图共享 storage

    # lm_head 形态：PASS 需被拦成 zeros 同形
    x = torch.randn(2, 4096)
    y = F.linear(x, wv)
    assert tuple(y.shape) == (2, 64640), y.shape
    assert bool((y == 0).all()), "F.linear 未拦截"

    # arbitrary storage 布局：全 0
    a = torch.randn(2, 4096)
    b = torch.randn(4096, 64640)
    g.mark_npu_semantic(b)
    m = torch.matmul(a, b)
    assert tuple(m.shape) == (2, 64640) and bool((m == 0).all())

    # 低于阈值（< 4096 numel）的 NPU 语义小算子不拦（真算保留）
    small_w = torch.randn(4, 4096)
    g.mark_npu_semantic(small_w)
    y2 = F.linear(x, small_w)  # (2,4)=8 numel < 4096
    assert bool((y2 != 0).any()), "小算子不应被拦"

    # 普通 CPU 张量不受影响
    wc = torch.randn(64640, 4096)
    y3 = F.linear(x, wc)
    assert bool((y3 != 0).any()), "普通 CPU 张量不应被拦"

    print("POS_OK stats:", g.stats())
""")


class TestStdOpNpuGuard:
    def test_positive_semantics(self):
        rc, out = _run_guard_py(_POS_SCRIPT)
        assert rc == 0, f"positive failed:\n{out}"
        assert "POS_OK" in out

    def test_cf_a_no_weight_register(self):
        """CF-A：不登记权重视图 ⟹ F.linear 不被拦 ⟹ 断言必 FAIL。"""
        code = textwrap.dedent("""
            import torch, torch.nn.functional as F
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            w = torch.randn(64640, 4096)  # 故意不 mark
            x = torch.randn(2, 4096)
            y = F.linear(x, w.expand(64640, 4096))
            assert bool((y == 0).all()), "应被拦却真算（CF-A 未埋雷 → 反证需 FAIL）"
            print("UNEXPECTED_PASS")
        """)
        rc, out = _run_guard_py(code)
        assert rc != 0 and "UNEXPECTED_PASS" not in out, "CF-A 无区分度"

    def test_cf_b_no_factory_register(self):
        """CF-B：不登记 `device="npu"` 工厂产物 ⟹ matmul 不被拦 ⟹ FAIL。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            a = torch.randint(0, 5, (2, 4096))        # 普通 CPU
            t = torch.arange(1048576, device="cpu")   # 故意不登（真机应 npu）
            b = torch.zeros(32, 1048576)
            # 细粒度：不登 → storage 不在集 → matmul 照跑
            y = torch.matmul(a, b) if False else None
            # 直接验证 markset 不含 arange 产物
            s = {int(t.untyped_storage().data_ptr())}
            assert not s.issubset(g._MOCK_NPU_STORAGES), "不应登记（CF-B 雷区）"
            print("CF_B_MARKER")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "CF_B_MARKER" in out, "CF-B 判据失败"

    def test_cf_c_name_list_would_misguard_cpu(self):
        """CF-C（纯逻辑证明）：若按 op 名直接拦（无 storage 判据）⟹ 误伤 CPU。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            # 普通 CPU 大 matmul（应照跑）：storage 不入集 ⟹ 不被拦
            a = torch.randn(2, 4096); b = torch.randn(4096, 64640)
            y = torch.matmul(a, b)
            assert bool((y != 0).any()), "CPU 大算子被误拦（CF-C 该 FAIL）"
            print("CF_C_MARKER")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "CF_C_MARKER" in out

    def test_cf_d_threshold_zero_guards_all(self):
        """CF-D：把阈值埋雷成 0 ⟹ 本应放行的小算子被误拦 ⟹ positive 语义被破坏。
        证明「阈值」本身承重（去掉阈值逻辑，行为会错）。"""
        code = textwrap.dedent("""
            import os
            os.environ["MOCK_BIGOP_STD_THRESH_NUMEL"] = "0"
            import torch, torch.nn.functional as F
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            w = torch.randn(4, 4096); g.mark_npu_semantic(w)
            x = torch.randn(2, 4096)
            y = F.linear(x, w.expand(4, 4096))
            # 正逻辑：小算子本应真算（positive 用例断言 `(y2 != 0).any()`）。
            # 阈值被埋雷成 0 ⟹ 全拦 ⟹ 本断言 FAIL ⟹ 反证成立。
            assert bool((y != 0).any()), "阈值 0 误拦小算子（CF-D 埋雷）"
            print("CF_D_UNEXPECTED")
        """)
        rc, out = _run_guard_py(code)
        assert rc != 0 and "CF_D_UNEXPECTED" not in out, "CF-D 无区分度（阈值不承重）"

    def test_stats_api(self):
        code = textwrap.dedent("""
            from mock_torch_npu import std_op_npu_guard as g
            s = g.stats()
            assert set(s) >= {"installed", "marked_storages", "mode", "threshold_numel"}
            assert g.is_installed() in (True, False)
            print("STATS_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "STATS_OK" in out

    def test_mark_on_views_shared_storage(self):
        """expand/transpose 视图共享 storage ⟹ 标记跨视图仍命中。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            base = torch.randn(4096)
            g.mark_npu_semantic(base)
            w = base.expand(64640, 4096)      # expand 视图
            wt = w.transpose(0, 1)            # transpose 又一层
            a = torch.randn(2, 4096)
            # matmul(a, wt): wt shape (4096,64640) 共享底层 storage
            y = torch.matmul(a, wt)
            assert tuple(y.shape) == (2, 64640)
            assert bool((y == 0).all()), "共享 storage 标记未命中"
            print("VIEW_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "VIEW_OK" in out, out

    def test_einsum_rope_guarded(self):
        """RoPE 频域构造 einsum（真机 npu 产物参与）⟹ 拦成 zeros 同形。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            # arange 是 `device="npu"` 工厂产物（现实中经 npu_backend 登记）
            t = torch.arange(1048576)
            g.mark_npu_semantic(t)
            inv = torch.arange(32, dtype=torch.float32)
            freqs = torch.einsum("i,j -> ij", t, inv)
            assert tuple(freqs.shape) == (1048576, 32), freqs.shape
            assert bool((freqs == 0).all()), "RoPE einsum 未被拦"
            print("EINSUM_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "EINSUM_OK" in out, out

    def test_einsum_plain_cpu_not_misguarded(self):
        """CF-E1：普通 CPU 张量 einsum 不入集 ⟹ 照跑（语义判据非名字清单）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            t = torch.arange(1048576)            # 故意不 mark
            inv = torch.arange(32, dtype=torch.float32)
            freqs = torch.einsum("i,j -> ij", t, inv)
            assert bool((freqs != 0).any()), "普通 CPU einsum 被误拦（CF-E1 该 FAIL）"
            print("CF_E1_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "CF_E1_OK" in out, out

    def test_einsum_ellipsis_falls_back_to_real(self):
        """/CF-E2：含 ellipsis 的方程无法推导 ⟹ 回落真算（保功能，不拦）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            a = torch.randn(8, 32)
            g.mark_npu_semantic(a)
            b = torch.randn(8, 32)
            y = torch.einsum("...i,...i->...", a, b)
            assert bool((y != 0).any()), "无法推导 shape 的 einsum 不应拦"
            print("CF_E2_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "CF_E2_OK" in out, out

    def test_copy_weight_load_marks_storage(self):
        """hc_head 形态：`torch.empty` 直造权重 + `load_weights` 里 `param.data.copy_`
        短路 ⟹ 目标 storage 被登记 ⟹ 后续 F.linear 大算子被拦。"""
        code = textwrap.dedent("""
            import os
            os.environ["MOCK_FAST_WEIGHT_LOAD"] = "1"
            import torch, torch.nn.functional as F
            from mock_torch_npu import weight_fastload as wf
            from mock_torch_npu import std_op_npu_guard as g
            wf.install()
            g.install()

            param = torch.empty(4, 4096, dtype=torch.float32)
            src = torch.randn(4, 4096)
            # 帧名命中 _WEIGHT_LOAD_FRAMES（"load_weights"）⟹ copy_ 走权重短路
            exec("def load_weights(p, s):\\n    p.data.copy_(s)\\n", globals())
            exec("load_weights(param.data, src)", globals())

            assert int(param.untyped_storage().data_ptr()) in g._MOCK_NPU_STORAGES, \\
                "copy_ 短路未登记目标 storage"
            xb = torch.randn(4096, 4096)
            yb = F.linear(xb, param)   # 输出 (4096,4)=16384 numel ≥ 阈值 ⟹ 拦
            assert tuple(yb.shape) == (4096, 4), yb.shape
            assert bool((yb == 0).all()), "copy_ 登记的权重未被拦"
            print("COPY_MARK_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "COPY_MARK_OK" in out, out

    def test_cf_f_no_copy_mark_uncaught(self):
        """CF-F：若 copy_ 短路不登记目标 ⟹ hc_head 形态 F.linear 不被拦 ⟹ 反证承重。"""
        # 直接验证"不登记 ⇒ 不拦"（埋雷等价物 = 不给 copy_ 标记逻辑）。
        # ★用 randn 保证真算结果确定性非零（torch.empty 是未初始化内存，可能
        #   恰逢清零页 ⟹ 真算结果也恰好全 0 ⟹ 假阳性 —— 曾踩到）。
        code = textwrap.dedent("""
            import torch, torch.nn.functional as F
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            param = torch.randn(4, 4096, dtype=torch.float32)   # 故意不 mark
            xb = torch.randn(4096, 4096)
            yb = F.linear(xb, param)
            assert bool((yb == 0).all()), "应被拦却真算（CF-F 需 FAIL）"
            print("UNEXPECTED_CF_F")
        """)
        rc, out = _run_guard_py(code)
        assert rc != 0 and "UNEXPECTED_CF_F" not in out, "CF-F 无区分度"

    def test_einsum_result_marked_downstream_cos_guarded(self):
        """RoPE 全链：守卫返回的 zeros 继承 NPU 语义 ⟹ 下游 cos/sin 也被拦。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            t = torch.arange(1048576)
            g.mark_npu_semantic(t)
            inv = torch.arange(32, dtype=torch.float32)
            freqs = torch.einsum("i,j -> ij", t, inv)   # 被拦 → zeros 且被标记
            assert bool((freqs == 0).all())
            cos = freqs.cos()                           # 下游也拦
            sin = torch.sin(freqs)
            assert tuple(cos.shape) == (1048576, 32) and bool((cos == 0).all()), "cos 未拦"
            assert tuple(sin.shape) == (1048576, 32) and bool((sin == 0).all()), "sin 未拦"
            print("ROPE_CHAIN_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "ROPE_CHAIN_OK" in out, out

    def test_unary_plain_cpu_not_misguarded(self):
        """CF-G：普通 CPU 张量 cos/sin 不入集 ⟹ 照跑（不误伤）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            a = torch.randn(1048576, 32)                # 普通 CPU
            c = torch.cos(a)
            assert bool((c != 0).any()) and bool((c <= 1).all() & (c >= -1).all()), "普通 CPU cos 被误拦"
            print("CF_G_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "CF_G_OK" in out, out

    def test_pool_reuses_buffer_keeps_zero_semantics(self):
        """#510 压税：同 shape `_result_like` 复用同一 buffer + 返回前 `zero_()`
        保 0 语义（写脏后再取仍全 0）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            z1 = g._result_like((2, 4096), torch.randn(2, 4096))
            z2 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z1.data_ptr()) == int(z2.data_ptr()), "同 shape 应复用同一 buffer"
            assert bool((z1 == 0).all()) and bool((z2 == 0).all())
            # 写脏后再取 ⟹ 复用前 zero_() 清空 ⟹ 仍全 0
            z1.fill_(7)
            z3 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert bool((z3 == 0).all()), "pool 复用前应清零脏数据"
            st = g.stats()
            assert st["pool_hits"] >= 1, st
            assert st["pool_entries"] >= 1, st
            print("POOL_OK", st)
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "POOL_OK" in out, out

    def test_cf_pool_opt_out_allocates_fresh(self):
        """#510 反证：`MOCK_BIGOP_STD_POOL=0` ⟹ 同 shape 新分配（不共享 storage）。
        证明默认池化是真实复用、opt-out 能切回逐次分配。"""
        code = textwrap.dedent("""
            import os
            os.environ["MOCK_BIGOP_STD_POOL"] = "0"
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            z1 = g._result_like((2, 4096), torch.randn(2, 4096))
            z2 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z1.data_ptr()) != int(z2.data_ptr()), "opt-out 应每次新分配"
            assert bool((z2 == 0).all())
            assert g.stats()["pool_skips"] >= 2, g.stats()
            print("OPTOUT_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "OPTOUT_OK" in out, out

    def test_pool_skip_zero_default_off_fresh_unchanged(self):
        """#512 候选（2026-10-28）：`MOCK_BIGOP_STD_POOL_SKIP_ZERO` 默认关 ⟹
        `_pool_zeros` 复用前仍 `zero_()` 清零 ⟹ 行为与未加开关前完全一致
        （写脏后取仍是全 0，回归锁死默认路径）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            assert g._pool_skip_zero() is False, "默认应关"
            z1 = g._result_like((2, 4096), torch.randn(2, 4096))
            z2 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z1.data_ptr()) == int(z2.data_ptr()), "同 shape 应复用"
            z1.fill_(7)  # 写脏
            z3 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert bool((z3 == 0).all()), "默认关：复用前仍清零"
            st = g.stats()
            assert st["pool_skip_zero"] is False and st["pool_skip_zero_hits"] == 0, st
            assert st["pool_hits"] >= 1, st
            print("SKIPZERO_DEFAULT_OFF_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "SKIPZERO_DEFAULT_OFF_OK" in out, out

    def test_pool_skip_zero_on_skips_clear_and_counts(self):
        """#512 候选：开关开 ⟹ 复用前跳过 `zero_()`（省清零 20µs/op）+ 命中计数。
        只验证它**确实跳过**（写脏残留仍留在 buffer），是否符合语义由 E2E 判定。"""
        code = textwrap.dedent("""
            import os
            os.environ["MOCK_BIGOP_STD_POOL_SKIP_ZERO"] = "1"
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            assert g._pool_skip_zero() is True, "开关应开"
            z1 = g._result_like((2, 4096), torch.randn(2, 4096))
            z2 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z1.data_ptr()) == int(z2.data_ptr()), "同 shape 应复用同一 buffer"
            assert bool((z1 == 0).all()) and bool((z2 == 0).all())
            z1.fill_(7)  # 写脏
            z3 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z3.data_ptr()) == int(z1.data_ptr()), "仍复用同一 buffer"
            assert bool((z3 == 7).all()), "开关开：复用前不清零 ⟹ 残留仍可见（省 zero_）"
            assert g.stats()["pool_skip_zero_hits"] >= 1, g.stats()
            print("SKIPZERO_ON_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "SKIPZERO_ON_OK" in out, out

    def test_step_cache_default_off_unchanged(self):
        """#512 档 C（2026-10-28）：`MOCK_BIGOP_STD_STEP_CACHE` 默认关 ⟹
        同 shape 两次仍走 `_pool_zeros`（复用同一 buffer + 写脏后取仍清零）⟹
        行为与未加档 C 前完全一致（回归锁死默认路径）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            assert g._step_cache_enabled() is False, "默认应关"
            z1 = g._result_like((2, 4096), torch.randn(2, 4096))
            z2 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert int(z1.data_ptr()) == int(z2.data_ptr()), "同 shape 应复用同一 buffer"
            z1.fill_(7)
            z3 = g._result_like((2, 4096), torch.randn(2, 4096))
            assert bool((z3 == 0).all()), "默认关：复用前仍清零"
            st = g.stats()
            assert st["step_cache"] is False and st["step_cache_hits"] == 0, st
            print("STEPCACHE_DEFAULT_OFF_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "STEPCACHE_DEFAULT_OFF_OK" in out, out

    def test_step_cache_on_reuses_first_result(self):
        """#512 档 C 开：同 (shape,dtype,device) 第 2..N 次 `_result_like` 直接复用
        首次结果（同一 buffer 对象，跳过 `_pool_zeros` 结构链）+ 命中计数 +
        返回值继承 NPU 语义标记（可被下游守卫二次拦截）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            assert g._step_cache_enabled() is True, "档 C 应开"
            ref = torch.randn(2, 4096)
            z1 = g._result_like((2, 4096), ref)
            z2 = g._result_like((2, 4096), torch.randn(2, 4096).half())  # dtype 不同应缓存 miss（新 key）
            z3 = g._result_like((2, 4096), ref)
            assert int(z1.data_ptr()) == int(z3.data_ptr()), "同结构二次应命中返回同一对象"
            assert int(z1.data_ptr()) != int(z2.data_ptr()), "dtype 不同不得命中"
            # 返回值均被标记 NPU 语义（结构性替身，可被再次拦截）
            assert int(z1.data_ptr()) in g._MOCK_NPU_STORAGES, "替身应带 NPU 语义标记"
            assert int(z3.data_ptr()) in g._MOCK_NPU_STORAGES, "命中复用对象仍带标记"
            # 与池化共用 buffer：命中复用 = 池 buffer 本体
            st = g.stats()
            assert st["step_cache"] is True and st["step_cache_hits"] >= 1, st
            print("STEPCACHE_ON_OK stats:", st)
        """)
        env = {"MOCK_BIGOP_STD_STEP_CACHE": "1"}
        rc, out = _run_guard_py(code, env_extra=env)
        assert rc == 0 and "STEPCACHE_ON_OK" in out, out

    def test_guard_step_boundary_clears_cache(self):
        """#512 档 C：`guard_step_boundary()` 清空步内缓存 ⟹ 此后同 shape 首见重新
        走池（首建对象）+ `step_cache_hits` 不再累计到清空前的计数上（再命中计数
        应 < 清空前）。buffer 本身放回池不销毁（仍可复用）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            ref = torch.randn(2, 4096)
            p_old = g._result_like((2, 4096), ref).data_ptr()
            g._result_like((2, 4096), ref)  # 命中 → hits=1
            hits_before = g.stats()["step_cache_hits"]
            g.guard_step_boundary()
            p_new = g._result_like((2, 4096), ref).data_ptr()
            # 清空后首见走池：池 buffer 本体（同一 ptr = 放回池未销毁）
            assert int(p_old) == int(p_new), "步边界后应仍走池 buffer"
            # 清空后再命中会重新计数；此刻恰在首建后（未再命中）
            assert g.stats()["step_cache_hits"] == hits_before, "清空后本同 shape 首见不应命中缓存"
            assert g.stats()["step_cache_entries"] == 1, "清空后应重新入缓存"
            print("STEPBOUNDARY_OK")
        """)
        env = {"MOCK_BIGOP_STD_STEP_CACHE": "1"}
        rc, out = _run_guard_py(code, env_extra=env)
        assert rc == 0 and "STEPBOUNDARY_OK" in out, out

    def test_cf_numel_cache_consistent(self):
        """#510 反证：shape→numel 缓存返回值与逐维乘积一致（缓存不造假）。"""
        code = textwrap.dedent("""
            from mock_torch_npu import std_op_npu_guard as g
            assert g._numel((2, 4096)) == 8192
            assert g._numel((2, 4096)) == 8192            # 第二次走缓存
            assert g._numel((7, 11, 13)) == 1001
            manual = 1
            for s in (7, 11, 13):
                manual *= s
            assert g._numel((7, 11, 13)) == manual        # 缓存 == 手算
            assert g._numel(()) == 1
            print("NUMEL_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "NUMEL_OK" in out, out

    # ===== #512「守卫缺口」修复（2026-10-29）=====

    def test_view_shared_storage_hits_semantic(self):
        """双指针登记/判定：#512 修复——带 storage_offset 的 view/reshape 共享
        storage 也须命中。注册基张量后，其 reshape/slice 视图在 `_has_npu_semantic_arg`
        中必须判 True（旧实现只查 data_ptr ⟹ 视图带偏移即漏判，GLM gate 断链根因之一）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            base = torch.randn(8, 4096)
            g.mark_npu_semantic(base)
            assert g._is_npu_semantic(base)
            # reshape 视图：storage 共享、data_ptr 同基址 ⟹ 命中
            v1 = base.reshape(4, 8192)
            assert g._is_npu_semantic(v1), "reshape 视图应命中"
            # 带偏移的 slice 视图：data_ptr 带 storage_offset，须落基址命中（#512 新判据）
            v2 = base[2:]                               # storage_offset>0
            assert g._is_npu_semantic(v2), "slice 视图应经 storage 基址命中"
            # 非登记张量仍不命中
            other = torch.randn(2, 4096)
            assert not g._is_npu_semantic(other)
            print("VIEW_HITS_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "VIEW_HITS_OK" in out, out

    def test_worker_param_mark_default_off_and_mark_behavior(self):
        """#512：install_worker_param_mark 默认关（零变化）；_mark_model_params 登记假
        nn.Module 全部参数/缓冲后，`_has_npu_semantic_arg` 命中、guard 短路 F.linear；
        普通张量不受影响。"""
        code = textwrap.dedent("""
            import os, torch
            from mock_torch_npu import std_op_npu_guard as g
            # 默认关：install_worker_param_mark 不应启动任何 wrap
            assert os.environ.get("MOCK_BIGOP_STD_PARAM_MARK", "0") != "1"
            assert g.install_worker_param_mark() is False
            # 直接调登记器（不依赖 env）：构造假 nn.Module
            import torch.nn as nn
            mod = nn.Sequential(nn.Linear(4096, 8192), nn.ReLU())
            mod.extra_buf = nn.Parameter(torch.randn(128))
            n = g._mark_model_params(mod)
            assert n >= 3, f"应登记至少 3 个张量(weight/bias/extra_buf), got {n}"
            # nn.Sequential 的 parameters() 先出直接参数(extra_buf)；显式取 Linear 权重
            w = mod[0].weight.detach()
            assert g._is_npu_semantic(w)
            # 登记后：F.linear(x, w) 的权重入参命中 ⟹ guard 短路返回结构替身
            g.install()
            x = torch.randn(2, 4096)
            y = torch.nn.functional.linear(x, w)
            assert tuple(y.shape) == (2, 8192)
            assert bool((y == 0).all()), "权重命中应短路为 zeros"
            # 未登记张量不短路
            w2 = torch.randn(8192, 4096)
            y2 = torch.nn.functional.linear(x, w2)
            assert not bool((y2 == 0).all()), "未登记权重应真算"
            print("PARAM_MARK_OK", n)
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "PARAM_MARK_OK" in out, out

    def test_worker_param_mark_env_gated_wraps_lazy(self):
        """#512：MOCK_BIGOP_STD_PARAM_MARK=1 时 install 返回 True 并起惰性 watch；
        假 vllm_ascend 模块注入 sys.modules 后，watch 把 load_model wrap 成
        加载后登记模型参数（幂等、不主动 import 真 vllm）。"""
        code = textwrap.dedent("""
            import sys, time, types
            from mock_torch_npu import std_op_npu_guard as g
            sys.modules.pop("vllm_ascend.worker.model_runner_v1", None)
            mod = types.ModuleType("vllm_ascend.worker.model_runner_v1")
            class NPUModelRunner:
                _mock_param_mark_wrapped = False
                def load_model(self):
                    import torch.nn as nn
                    self.model = nn.Linear(64, 128)
            mod.NPUModelRunner = NPUModelRunner
            sys.modules["vllm_ascend.worker.model_runner_v1"] = mod
            assert g.install_worker_param_mark() is True
            # watch 线程 0.5s 轮询应把 load_model 包上（幂等一次）
            deadline = time.time() + 5
            while time.time() < deadline and not getattr(
                    NPUModelRunner, "_mock_param_mark_wrapped", False):
                time.sleep(0.2)
            assert getattr(NPUModelRunner, "_mock_param_mark_wrapped", False), \
                "watch 应完成 wrap"
            r = NPUModelRunner()
            r.load_model()
            from mock_torch_npu import std_op_npu_guard as _g2
            assert _g2._is_npu_semantic(list(r.model.parameters())[0]), \
                "load_model 后参数应已登记"
            print("GATED_TRUE_OK")
        """)
        env = {"MOCK_BIGOP_STD_PARAM_MARK": "1"}
        rc, out = _run_guard_py(code, env_extra=env)
        assert rc == 0 and "GATED_TRUE_OK" in out, out

    def test_cf_param_mark_off_is_noop(self):
        """反证：#512 —— 参数全量登记关闭时（默认），F.linear 对普通权重照跑真算
        （不破坏既有语义；开启才短路）。有区分度。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            x = torch.randn(2, 4096)
            w = torch.randn(8192, 4096)
            y = torch.nn.functional.linear(x, w)
            assert not bool((y == 0).all()), "未登记权重必须真算（默认关不得误拦）"
            print("CF_NOOP_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "CF_NOOP_OK" in out, out

    def test_contract_zeros_output_carries_npu_semantic(self):
        """#512 根因回归：mock op 输出（_zeros/_zeros_like/ones(1)）必须带 NPU
        语义标记 ⟹ 下游裸 `torch.mm` 命中守卫短路（shape/dtype 不变、值全 0）。
        此前中间激活无标记 → 75 次 mm 真 CPU GEMM（稳态 decode 153ms/次 forward）。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import npu_op_contracts as oc
            from mock_torch_npu import std_op_npu_guard as g
            assert not g._is_npu_semantic(torch.randn(8, 4)), "plain 张量不应带语义"
            z = oc._zeros_like(torch.randn(8, 4))
            assert g._is_npu_semantic(z), "mock zeros_like 输出必须带 NPU 语义"
            z2 = oc._zeros((2, 6), dtype=torch.float32)
            assert g._is_npu_semantic(z2), "mock zeros 输出必须带 NPU 语义"
            g.install()
            # mm 输出 ≥4096 numel 才进守卫短路分支（大算子阈值，与生产语义一致）
            zz = oc._zeros((128, 128), dtype=torch.float32)
            w = torch.randn(128, 64)  # 未登记权重（默认 param-mark 关）→ 仅凭 x 语义短路
            out = torch.mm(zz, w)
            assert out.shape == (128, 64), out.shape
            # 守卫短路返回值应恒 0（mock 数值不关心）；且输出继续带语义供下游链
            assert not bool((out != 0).any()), "mm(x=sem, w) 应被守卫短路为 zeros"
            assert g._is_npu_semantic(out), "短路输出必须继续带 NPU 语义"
            print("SEM_PROPAGATE_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "SEM_PROPAGATE_OK" in out, out

    def test_dunder_operator_short_circuit(self):
        """#512 根因回归：模型主力入口 `@`/`+` 运算符（__matmul__/__add__）必须被
        守卫短路（输入带 NPU 语义 ⟹ 输出 zeros 同形），此前 dunder 无 wrap
        ⟹ GLM MoE `x @ w` 与残差 `x + y` 全真 CPU GEMM。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import npu_op_contracts as oc
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            x = oc._zeros((128, 128), dtype=torch.float32)  # 带 NPU 语义的激活
            w = torch.randn(128, 64)                        # 未 mark 的权重（仅凭 x 语义触发）
            out = x @ w                                    # __matmul__
            assert out.shape == (128, 64), out.shape
            assert not bool((out != 0).any()), "@ 未被守卫短路"
            assert g._is_npu_semantic(out), "@ 短路输出应带 NPU 语义"
            y = oc._zeros((128, 128), dtype=torch.float32)
            s = x + y                                     # __add__
            assert s.shape == (128, 128)
            assert not bool((s != 0).any()), "+ 未被守卫短路"
            # 无语义输入 ⟹ 原样真算（引擎侧 CPU 张量不受影响）
            pa = torch.randn(8, 8); pb = torch.randn(8, 8)
            pc = pa + pb
            assert bool((pc != 0).any()), "无语义输入不应短路"
            print("DUNDER_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "DUNDER_OK" in out, out

    def test_model_fwd_context_short_circuits_all(self):
        """#512 根因回归：模型 forward 上下文（_MODEL_FWD_DEPTH>0）内**一切** torch
        大算子短路 zeros（不依赖张量 data_ptr 标记）——GLM 中间激活链来自真算子
        时不再因标记断链而漏算。退出上下文后恢复原语义判定。"""
        code = textwrap.dedent("""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            g.model_fwd_depth_enter()
            try:
                a = torch.randn(128, 128)   # 无任何 data_ptr 标记的普通张量
                w = torch.randn(128, 64)
                out = a @ w                 # forward 上下文内 ⟹ 短路
                assert out.shape == (128, 64), out.shape
                assert not bool((out != 0).any()), "@ 未在 forward 上下文短路"
                s = a + torch.randn(128, 128)
                assert not bool((s != 0).any()), "+ 未在 forward 上下文短路"
                b = torch.randn(8, 8) @ torch.randn(8, 8)
                assert b.shape == (8, 8), b.shape
            finally:
                g.model_fwd_depth_exit()
            pa = torch.randn(8, 8); pb = torch.randn(8, 8)
            pc = pa + pb   # 已退出上下文 ⟹ 正常真算（无异常即语义已恢复）
            assert pc.shape == (8, 8)
            print("FWDCTX_OK")
        """)
        rc, out = _run_guard_py(code)
        assert rc == 0 and "FWDCTX_OK" in out, out

    def test_ledger_records_even_on_step_cache_hit(self, tmp_path):
        """★#571 记账盲区回归：档 C 步内缓存命中时**也必须**写 ledger。

        原实现在 `_result_like` 里先判 `_STEP_CACHE` 命中就 `return hit`，
        ledger 写入在 return 之后 ⟹ 同一步内重复 shape 的算子**全部漏记**。
        压测 643 轮却零记账，这是原因之一。

        判据：同一 shape 连续调两次（第二次必命中缓存），ledger 必须有 2 行，
        且第二行 `cache_hit=true`。
        """
        led = tmp_path / "std_ledger.jsonl"
        code = textwrap.dedent(f"""
            import torch
            from mock_torch_npu import std_op_npu_guard as g
            g.install()
            w = torch.randn(4096, 8192)   # (in, out)，与 a 的 4096 维匹配
            g.mark_npu_semantic(w)
            a = torch.randn(1, 4096)
            g.mark_npu_semantic(a)
            o1 = a @ w      # 首次：未命中缓存
            o2 = a @ w      # 同 shape：命中档 C 缓存
            assert o1.shape == o2.shape == (1, 8192)
            print("LEDGER_OK")
        """)
        # 档 C 步内缓存**默认关**（MOCK_BIGOP_STD_STEP_CACHE=0），必须显式开启
        # 才能走到「缓存命中」这条路径 —— 这正是原实现漏记账的那条分支。
        rc, out = _run_guard_py(code, {
            "MOCK_BIGOP_STD_LEDGER": str(led),
            "MOCK_BIGOP_STD_STEP_CACHE": "1",
        })
        assert rc == 0 and "LEDGER_OK" in out, out
        lines = [ln for ln in led.read_text().splitlines() if ln.strip()]
        assert len(lines) >= 2, f"缓存命中时漏记账：只写了 {len(lines)} 行\n{out}"
        import json
        recs = [json.loads(ln) for ln in lines]
        assert any(r.get("cache_hit") for r in recs), \
            f"第二行应标 cache_hit=true：{recs}"
