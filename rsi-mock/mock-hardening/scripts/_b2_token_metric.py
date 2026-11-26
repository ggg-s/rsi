#!/usr/bin/env python3
"""B-B2 前置：实测 GLM tokenizer 对 `_HUGE_UNIT` 的 token/repeat 速率（禁按词数估算）。

判据：REPEAT -> prompt_tokens 换算；逼近 MML=262144 邻域设 REPEAT 的依据。
用法（容器内）：python3 /mock_910b/scripts/_b2_token_metric.py [repeat]
  repeat 默认 40（与 tc4 同口径交叉验证）。输出：prompt_tokens 估算 + 每 repeat token 数。
"""
import sys

MODEL = "/mock_910b/fake_weights/glm52-w4a8c8"
UNIT = "the offload swap out decision requires multiple chunked prefill steps to expose the eager gate alignment per group "

try:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(f"{MODEL}/tokenizer.json")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    prompt = UNIT * n
    enc = tok.encode(prompt)
    ntok = len(enc.ids)
    mml = 262144
    print(f"repeat={n} prompt_tokens={ntok} per_repeat={ntok / n:.2f} pct_of_MML={100.0 * ntok / mml:.2f}%")
    print(f"逼近 262144 需 repeat~={int(mml / (ntok / n))}")
except Exception as e:  # noqa: BLE001
    print(f"tokenizer 直读失败: {e!r}")
    sys.exit(1)
