from __future__ import annotations

import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path

from rsi_mock.http_traffic_harness import (
    adapt_launch_command_for_mock,
    find_free_tcp_port,
    post_http_completion,
)


class HttpTrafficHarnessTests(unittest.TestCase):
    def test_adapt_launch_command_maps_fake_weights_and_preserves_feature_flags(self) -> None:
        scenario = """
export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2"
export VLLM_USE_SIMPLE_KV_OFFLOAD=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
ASCEND_VISIBLE_DEVICES=0,1,2,3 \\
nohup vllm serve /mnt/sfs_turbo/DeepSeek-V4-Flash-0731-w8a8 \\
  --served-model-name dsv4-dspark \\
  --host 0.0.0.0 \\
  --tensor-parallel-size 4 \\
  --enable-expert-parallel \\
  --tokenizer-mode deepseek_v4 \\
  --kv-offloading-size 192 \\
  --kv-offloading-backend native \\
  --enable-prefix-caching \\
  --quantization ascend \\
  --block-size 32 \\
  --additional-config '{"enable_cpu_binding": true, "enable_dsa_cp": true}' \\
  --data-parallel-size 2 \\
  --data-parallel-rank 0 \\
  --port 9000 > /work/rank0.log 2>&1 &
"""
        with tempfile.TemporaryDirectory() as tmp:
            fw_root = Path(tmp) / "fake_weights"
            dsv4_dir = fw_root / "dsv4-w8a8"
            dsv4_dir.mkdir(parents=True)
            (dsv4_dir / "config.json").write_text('{"model_type": "deepseek_v4"}', encoding="utf-8")

            res = adapt_launch_command_for_mock(scenario, fake_weights_root=fw_root)
            self.assertTrue(res["found"])
            self.assertFalse(res["using_tiny_fallback"])
            self.assertEqual(res["argv"][0], str(dsv4_dir))
            self.assertEqual(res["model_name"], "dsv4-dspark")
            self.assertEqual(res["env"].get("VLLM_USE_SIMPLE_KV_OFFLOAD"), "1")
            self.assertNotIn("LD_PRELOAD", res["env"])
            self.assertNotIn("ASCEND_VISIBLE_DEVICES", res["env"])
            self.assertIn("--block-size", res["argv"])
            self.assertEqual(res["argv"][res["argv"].index("--block-size") + 1], "32")
            self.assertIn("--enable-prefix-caching", res["argv"])
            self.assertIn("--kv-offloading-backend", res["argv"])
            self.assertEqual(res["argv"][res["argv"].index("--kv-offloading-size") + 1], "2")
            self.assertNotIn("--enable-expert-parallel", res["argv"])
            self.assertNotIn("--data-parallel-size", res["argv"])
            ac_json = json.loads(res["argv"][res["argv"].index("--additional-config") + 1])
            self.assertNotIn("enable_cpu_binding", ac_json)
            self.assertNotIn("enable_dsa_cp", ac_json)

            # Without matching fake_weights, falls back to __TINY_QWEN2__ and drops model-specific quantization
            empty_fw = Path(tmp) / "empty_fw"
            res_fb = adapt_launch_command_for_mock(scenario, fake_weights_root=empty_fw)
            self.assertTrue(res_fb["found"])
            self.assertTrue(res_fb["using_tiny_fallback"])
            self.assertEqual(res_fb["argv"][0], "__TINY_QWEN2__")
            self.assertNotIn("--quantization", res_fb["argv"])
            self.assertNotIn("--tokenizer-mode", res_fb["argv"])

    def test_post_http_completion_handles_200_and_500(self) -> None:
        import io
        import urllib.error
        from unittest.mock import patch
        import rsi_mock.http_traffic_harness as hth

        class _FakeResp:
            def __init__(self, status: int, data: bytes):
                self.status = status
                self._buf = io.BytesIO(data)

            def read(self) -> bytes:
                return self._buf.read()

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def _fake_open(req, timeout=120.0):
            body = json.loads(req.data.decode("utf-8"))
            if 999 in body.get("prompt", []):
                raise urllib.error.HTTPError(
                    req.full_url,
                    500,
                    "Internal Server Error",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b'{"error":{"message":"EngineCore encountered an issue"}}'),
                )
            payload = {
                "choices": [{"text": "ok", "finish_reason": "length", "stop_reason": None}],
                "usage": {
                    "prompt_tokens": len(body.get("prompt", [])),
                    "completion_tokens": 2,
                    "total_tokens": len(body.get("prompt", [])) + 2,
                },
            }
            return _FakeResp(200, json.dumps(payload).encode("utf-8"))

        with patch.object(hth._NO_PROXY_OPENER, "open", side_effect=_fake_open):
            ok = post_http_completion("http://127.0.0.1:19000", "m", [1, 2, 3], max_tokens=2, timeout=5.0)
            self.assertEqual(ok["http_status"], 200)
            self.assertEqual(ok["finish_reason"], "length")
            self.assertEqual(ok["usage"]["prompt_tokens"], 3)

            err = post_http_completion("http://127.0.0.1:19000", "m", [999, 1], max_tokens=2, timeout=5.0)
            self.assertEqual(err["http_status"], 500)
            self.assertIn("EngineCore", err["error"])


if __name__ == "__main__":
    unittest.main()
