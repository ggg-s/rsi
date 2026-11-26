"""
档 C 前置实测：#512 decode 一步内守卫命中调用的「输入去重率」。

在真实 decode 引擎内，patch std_op_npu_guard._result_like → 记录每次被拦的
(out_shape, ref.data_ptr() 输入来源标记)，统计:
  - 每步守卫命中总次数
  - unique (out_shape) 数 / unique (out_shape, 上游输入 ptr) 数
  - 重复率 = 1 - unique/total   ← 决定「结果缓存」能省多少

用 MOCK_BIGOP_STD_GUARD server 形态下运行；通过 sitecustomize 或直接 import
后在 model forward 时注入。此脚本作为容器内 runner 的 python 侧钩子。
"""
import os, sys, collections

def install_probe():
    from mock_torch_npu import std_op_npu_guard as g
    orig_result_like = g._result_like

    COUNTS = collections.Counter()
    SHAPES = collections.Counter()
    PTRS = collections.Counter()

    def _result_like(shape, ref, *a, **k):
        COUNTS["total"] += 1
        SHAPES[tuple(shape)] += 1
        try:
            PTRS[(tuple(ref.shape), int(ref.data_ptr()))] += 1
        except Exception:
            PTRS[("no-ref",)] += 1
        return orig_result_like(shape, ref, *a, **k)

    g._result_like = _result_like
    return COUNTS, SHAPES, PTRS

def report(COUNTS, SHAPES, PTRS, tag):
    total = COUNTS["total"]
    if total == 0:
        print(f"[{tag}] NO guard hits (guard may be off or not installed)")
        return
    uniq_shape = len(SHAPES)
    uniq_ptr = len(PTRS)
    top_shapes = SHAPES.most_common(8)
    print(f"[{tag}] guard hits(total)={total}")
    print(f"[{tag}] unique out_shapes={uniq_shape}  shape重复率={1-uniq_shape/max(total,1):.2%}")
    print(f"[{tag}] unique (ref_shape, ref_ptr)={uniq_ptr}  ptr重复率={1-uniq_ptr/max(total,1):.2%}")
    print(f"[{tag}] top out_shapes: " + ", ".join(f"{tuple(s)}x{c}" for s, c in top_shapes))
    # 摘要：如果 ptr 重复率很高 => 同输入同 shape 被反复守卫 => 结果缓存可吃大肉
