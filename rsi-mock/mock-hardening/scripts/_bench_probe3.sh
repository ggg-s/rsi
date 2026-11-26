#!/bin/bash
set +e
cd /mock_910b
echo "=== minimal client run (dead endpoint) ==="
MOCK_AUTOLOAD=1 timeout 90 vllm bench serve \
  --base-url http://127.0.0.1:19999 \
  --endpoint /v1/completions \
  --model glm-5 \
  --tokenizer /mock_910b/fake_weights/glm52-w4a8c8 \
  --input-len 128 --output-len 8 \
  --num-prompts 2 --request-rate 1 --max-concurrency 1 \
  --save-result >/tmp/bsmin.out 2>/tmp/bsmin.err
echo "RC=$?"
echo "--- stdout tail 25 ---"
tail -25 /tmp/bsmin.out
echo "--- stderr tail 20 ---"
tail -20 /tmp/bsmin.err
