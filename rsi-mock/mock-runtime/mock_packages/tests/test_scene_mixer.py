"""scene_mixer / bench_client 多 builder 的本机单测（50-69，#546~#548）。

覆盖（mock server，不连真实引擎）：
  - builder1 单轮补全基本判据（200 + ct>=1 + finish）
  - builder2 多轮 chat（messages 数组长度 == 样本轮数 +1 由端侧不校验；只验输出存在）
  - builder4 流式 SSE（chunk>=1 + delta>=1 + [DONE]）
  - scene_mixer 混合：权重按比例抽样（gsm8k:mt_bench ≈ 0.3:0.5 → 请求数比例接近）
  - scene_mixer 崩溃探活：P 端口不通 → crash=1 + verdict FAIL
"""
import http.server
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "bench")
sys.path.insert(0, BENCH)  # 让本进程可直接 import scene_mixer（其内部自插 bench 目录）
SCENE_TSV = "/mock_910b/_c48smg_artifacts/risk/scene_profiles.tsv"  # 容器路径，本机用副本


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(ln) or b"{}")
        if self.server.dead:
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'{"error":"no_available_workers"}')
            return
        stream = bool(body.get("stream"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.end_headers()
        if stream:
            # 模拟 stream 输出
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"AB"},'
                             b'"finish_reason":null}],"usage":{"prompt_tokens":12,"completion_tokens":2}}\n\n')
            self.wfile.write(b'data: [DONE]\n\n')
        else:
            resp = {"choices": [{"finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
            self.wfile.write(json.dumps(resp).encode())
        self.wfile.flush()

    def do_GET(self):
        # 探活：scene_mixer.alive() 探 P/D /v1/models + SMG /health；单测三端口指向同一 mock
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):  # 静默
        pass


@pytest.fixture()
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.dead = False
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()


def _mini(tmp, entries):
    """entries: list of (input, meta_dialogue_or_None)。写 mini.jsonl，返回绝对路径。"""
    os.makedirs(tmp, exist_ok=True)
    p = os.path.join(tmp, "mini.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for inp, dlg in entries:
            d = {"input": inp, "golden": "", "meta": {}}
            if dlg is not None:
                d["meta"]["dialogue"] = dlg
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return p


def _run_client(args):
    env = {k: v for k, v in os.environ.items() if "MOCK" not in k}
    return subprocess.run([sys.executable, os.path.join(BENCH, "bench_client.py")] + args,
                          capture_output=True, text=True, env=env)


def _run_scene(args):
    env = {k: v for k, v in os.environ.items() if "MOCK" not in k}
    return subprocess.run([sys.executable, os.path.join(BENCH, "scene_mixer.py")] + args,
                          capture_output=True, text=True, env=env)


def _write_profiles(tmp):
    """写一个最小 scene_profiles.tsv 副本（本机无容器路径）。"""
    p = os.path.join(tmp, "scene_profiles.tsv")
    with open(p, "w", encoding="utf-8") as f:
        f.write("# header\n")
        f.write("scene\tcategory\tendpoint\tbuilder\tdata_src\tpayload_cfg\tcriteria\trisk_targets\tweight\tenabled\n")
        f.write("gsm8k\t通用推理\t/v1/completions\t1\t%s\t-\tok\t通用链路\t10\t1\n" % tmp)
        # 注意：data_src 直接用 tmp 目录不行（mini 是文件）；这里占位，测试里用 --data 等价——不用 tsv 的 mini 路径也能跑
    return p


def test_builder1_basic(server, tmp_path):
    mini = _mini(str(tmp_path), [("What is 2+2?", None), ("def f():", None)])
    out = os.path.join(str(tmp_path), "r1.json")
    r = _run_client(["--base-url", f"http://127.0.0.1:{server.server_port}",
                     "--model", "glm-5", "--data", mini, "--builder", "1",
                     "--out", out, "--max-concurrency", "2"])
    assert "PASS" in r.stdout, r.stdout + r.stderr
    with open(out) as f:
        d = json.load(f)
    assert d["summary"]["failed"] == 0
    assert d["summary"]["completion_ok"] == 2


def test_builder2_multi_turn(server, tmp_path):
    dlg = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
           {"role": "user", "content": "explain"}]
    mini = _mini(str(tmp_path), [("", dlg)])
    out = os.path.join(str(tmp_path), "r2.json")
    r = _run_client(["--base-url", f"http://127.0.0.1:{server.server_port}",
                     "--model", "glm-5", "--data", mini, "--builder", "2",
                     "--output-len", "8", "--out", out])
    assert "PASS" in r.stdout, r.stdout + r.stderr
    with open(out) as f:
        d = json.load(f)
    assert d["per_request"][0]["builder"] == 2
    assert d["per_request"][0]["ok"] is True


def test_builder4_stream(server, tmp_path):
    dlg = [{"role": "user", "content": "stream please"}]
    mini = _mini(str(tmp_path), [("", dlg)])
    out = os.path.join(str(tmp_path), "r4.json")
    r = _run_client(["--base-url", f"http://127.0.0.1:{server.server_port}",
                     "--model", "glm-5", "--data", mini, "--builder", "4",
                     "--output-len", "8", "--out", out])
    assert "PASS" in r.stdout, r.stdout + r.stderr
    with open(out) as f:
        d = json.load(f)
    rec = d["per_request"][0]
    assert rec["chunks"] >= 1 and rec["delta_chars"] >= 1 and rec["done"] is True


def test_scene_mixer_mixed_ratio(server, tmp_path):
    """混合：gsm8k(b1) weight=0.3  vs mt_bench(b2) weight=0.5。总数 80 → 约 30:50。"""
    gs = _mini(os.path.join(str(tmp_path), "gs"), [("q%d?" % i, None) for i in range(20)])
    dlg = [{"role": "user", "content": "c0"}, {"role": "assistant", "content": "a0"},
           {"role": "user", "content": "last"}]
    mb = _mini(os.path.join(str(tmp_path), "mb"), [("", dlg) for _ in range(10)])
    tsv = os.path.join(str(tmp_path), "scene_profiles.tsv")
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("scene\tcategory\tendpoint\tbuilder\tdata_src\tpayload_cfg\tcriteria\trisk_targets\tweight\tenabled\n")
        f.write(f"gsm8k\t通用推理\t/v1/completions\t1\t{gs}\t-\tok\tx\t30\t1\n")
        f.write(f"mt_bench\t多轮对话\t/v1/chat/completions\t2\t{mb}\t-\tchat\tx\t50\t1\n")
    out = os.path.join(str(tmp_path), "mix.json")
    r = _run_scene(["--base-url", f"http://127.0.0.1:{server.server_port}",
                    "--model", "glm-5", "--scenes", "gsm8k,mt_bench",
                    "--weight", "0.3,0.5", "--requests", "80", "--concurrency", "8",
                    "--profile-tsv", tsv, "--out", out,
                    "--p-port", str(server.server_port),
                    "--d-port", str(server.server_port),
                    "--smg-port", str(server.server_port)])
    assert "PASS" in r.stdout, r.stdout + r.stderr
    with open(out) as f:
        d = json.load(f)
    ps = d["per_scene"]
    gs_n = ps["gsm8k"]["total"]
    mb_n = ps["mt_bench"]["total"]
    assert gs_n > 0 and mb_n > 0
    # 0.3:0.5 = 3:5；容忍单批抽样波动 → 比例在线性范围
    ratio = gs_n / mb_n if mb_n else 0
    assert 0.4 < ratio < 1.0, f"gs:mb = {gs_n}:{mb_n} (ratio={ratio}) 应接近 3:5≈0.6"
    assert ps["gsm8k"]["failed"] == 0 and ps["mt_bench"]["failed"] == 0
    assert d["summary"]["crash"] == 0


def test_scene_mixer_crash_detection(server, tmp_path):
    """P 端口不通 → 探活失败 → crash=1 + FAIL（路线 B 诚实暴露）。"""
    gs = _mini(os.path.join(str(tmp_path), "gs"), [("q%d?" % i, None) for i in range(20)])
    tsv = os.path.join(str(tmp_path), "scene_profiles.tsv")
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("scene\tcategory\tendpoint\tbuilder\tdata_src\tpayload_cfg\tcriteria\trisk_targets\tweight\tenabled\n")
        f.write(f"gsm8k\t通用推理\t/v1/completions\t1\t{gs}\t-\tok\tx\t10\t1\n")
    out = os.path.join(str(tmp_path), "crash.json")
    # P 端口给一个必然不通的（19200 host 上大概率无监听；即便有也不是 mock 的 API）
    r = _run_scene(["--base-url", f"http://127.0.0.1:{server.server_port}",
                    "--model", "glm-5", "--scenes", "gsm8k", "--requests", "20",
                    "--concurrency", "4", "--profile-tsv", tsv, "--out", out,
                    "--p-port", "59900", "--d-port", "59901", "--smg-port", "59902"])
    assert "FAIL" in r.stdout and "crash=1" in r.stdout, r.stdout + r.stderr
    with open(out) as f:
        d = json.load(f)
    assert d["summary"]["crash"] == 1
    assert d["summary"]["crash_reason"]


def test_load_equiv_pad_guarantees_long_context(tmp_path):
    """载荷等价池：每个样本 prompt 字符数 ≥ target_tokens×5（保 pt≥0.85×target 不擦线）。

    回归门锚点（50-69 混合真跑）：仓内 .py 实测最稀疏 ~5.12 字符/token，旧 ×4 只给
    2800 字符 → 某些样本 pt=547~591 低于 0.85×700=595 门槛 ⟹ 补足后必过。
    """
    import scene_mixer
    corpus = os.path.join(str(tmp_path), "corpus")
    os.makedirs(corpus, exist_ok=True)
    # 模拟短文件：几十行代码（稀疏 token 化），旧 ×3/×4 都拼不满
    with open(os.path.join(corpus, "a.py"), "w", encoding="utf-8") as f:
        f.write("def helper():\n    # comment " + "x " * 20 + "\n    return [i * 2 for i in range(10)]\n")
    with open(os.path.join(corpus, "b.py"), "w", encoding="utf-8") as f:
        f.write("class T:\n    pass\n")
    rng = random.Random(7)
    pool = scene_mixer._load_equiv(700, corpus, 4, rng)
    assert pool, "空池 → 应至少生成样本"
    for s in pool:
        inp = s["input"]
        assert len(inp) >= 700 * 5, f"prompt 仅 {len(inp)} 字符（< 700×5=3500），长域 pt 会擦线"
        assert s["meta"]["target_tokens"] == 700

