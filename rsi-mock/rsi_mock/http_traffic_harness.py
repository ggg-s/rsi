"""Self-managed `vllm serve` HTTP traffic & graceful-SIGTERM verification harness for L1 reproduction.

Enables `case_script.py` probes (and automatic PR service smoke / L2->L1 escalation gates) to:
1. Parse & adapt user production `vllm serve ...` launch commands onto available container
   `fake_weights` (or auto-synthesize a fast 2-layer `Qwen2ForCausalLM` checkpoint on the fly).
2. Boot a real `vllm serve` child process tree against the active PR working copy + upstream
   patch overlay (`PYTHONPATH` + `LD_LIBRARY_PATH` inherited from `pr_mock_e2e`).
3. Drive sequential, concurrent-burst, and prefix-reuse `POST /v1/completions` HTTP traffic
   against `http://127.0.0.1:<port>/v1/completions`.
4. Send `SIGTERM` to audit graceful worker/connector teardown hooks (e.g. `NPUWorker.shutdown`
   vs `NPUDmaCopyBackend.shutdown`) and guarantee leak-free process-group cleanup.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


def find_free_tcp_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral port on `host` and return the free port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def ensure_tiny_qwen2_model(
    model_dir: str | Path | None = None,
    *,
    fake_weights_root: str | Path = "/workspace/fake_weights",
) -> str:
    """Create (or reuse) a 2-layer `Qwen2ForCausalLM` checkpoint for fast ~60ms HTTP traffic tests."""
    out = Path(model_dir) if model_dir else Path(tempfile.gettempdir()) / "rsi_tiny_qwen2"
    if (out / "model.safetensors").is_file() and (out / "config.json").is_file():
        return str(out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from safetensors.torch import save_file

    vocab_size = 129280
    fw_root = Path(fake_weights_root)
    tok_src_dir: Path | None = None
    if fw_root.is_dir():
        for cand in sorted(fw_root.iterdir()):
            if cand.is_dir() and (cand / "config.json").is_file():
                if any((cand / fn).is_file() for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json")):
                    tok_src_dir = cand
                    break

    if tok_src_dir is not None:
        for fn in os.listdir(tok_src_dir):
            if "token" in fn or fn in ("vocab.json", "merges.txt", "special_tokens_map.json"):
                src = tok_src_dir / fn
                if src.is_file():
                    shutil.copy2(src, out / fn)
        try:
            src_cfg = json.loads((tok_src_dir / "config.json").read_text(encoding="utf-8"))
            vocab_size = int(src_cfg.get("vocab_size", vocab_size))
        except Exception:
            pass
    else:
        vocab_size = 1024
        _write_minimal_bytelevel_tokenizer(out, vocab_size=vocab_size)

    hidden = 128
    inter = 256
    heads = 4
    kv_heads = 2
    head_dim = hidden // heads
    num_layers = 2

    cfg = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "num_hidden_layers": num_layers,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "torch_dtype": "float16",
        "vocab_size": vocab_size,
        "max_position_embeddings": 4096,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    gen = torch.Generator("cpu").manual_seed(42)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn((vocab_size, hidden), generator=gen, dtype=torch.float16) * 0.02,
        "model.norm.weight": torch.ones((hidden,), dtype=torch.float16),
    }
    for idx in range(num_layers):
        pfx = f"model.layers.{idx}"
        tensors[f"{pfx}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.float16)
        tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.float16)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = (
            torch.randn((heads * head_dim, hidden), generator=gen, dtype=torch.float16) * 0.02
        )
        tensors[f"{pfx}.self_attn.q_proj.bias"] = torch.zeros((heads * head_dim,), dtype=torch.float16)
        tensors[f"{pfx}.self_attn.k_proj.weight"] = (
            torch.randn((kv_heads * head_dim, hidden), generator=gen, dtype=torch.float16) * 0.02
        )
        tensors[f"{pfx}.self_attn.k_proj.bias"] = torch.zeros((kv_heads * head_dim,), dtype=torch.float16)
        tensors[f"{pfx}.self_attn.v_proj.weight"] = (
            torch.randn((kv_heads * head_dim, hidden), generator=gen, dtype=torch.float16) * 0.02
        )
        tensors[f"{pfx}.self_attn.v_proj.bias"] = torch.zeros((kv_heads * head_dim,), dtype=torch.float16)
        tensors[f"{pfx}.self_attn.o_proj.weight"] = (
            torch.randn((hidden, heads * head_dim), generator=gen, dtype=torch.float16) * 0.02
        )
        tensors[f"{pfx}.mlp.gate_proj.weight"] = torch.randn((inter, hidden), generator=gen, dtype=torch.float16) * 0.02
        tensors[f"{pfx}.mlp.up_proj.weight"] = torch.randn((inter, hidden), generator=gen, dtype=torch.float16) * 0.02
        tensors[f"{pfx}.mlp.down_proj.weight"] = torch.randn((hidden, inter), generator=gen, dtype=torch.float16) * 0.02

    save_file(tensors, str(out / "model.safetensors"))
    return str(out)


def _write_minimal_bytelevel_tokenizer(out: Path, vocab_size: int = 1024) -> None:
    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<|bos|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<|eos|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "<|pad|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<|pad|>"},
    }
    (out / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (out / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|bos|>", "eos_token": "<|eos|>", "pad_token": "<|pad|>"}),
        encoding="utf-8",
    )


_EXPORT_RE = re.compile(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_INLINE_ENV_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def _match_fake_weight_dir(raw_model_arg: str, fake_weights_root: Path) -> Path | None:
    direct = Path(raw_model_arg)
    if direct.is_dir() and (direct / "config.json").is_file():
        return direct
    if not fake_weights_root.is_dir():
        return None
    low = raw_model_arg.lower()
    candidates = [d for d in sorted(fake_weights_root.iterdir()) if d.is_dir() and (d / "config.json").is_file()]
    if not candidates:
        return None
    if any(k in low for k in ("deepseek-v4", "deepseek_v4", "dsv4")):
        for c in candidates:
            if any(k in c.name.lower() for k in ("dsv4", "deepseek")):
                return c
    if "qwen" in low:
        for c in candidates:
            if "qwen" in c.name.lower():
                return c
    base = Path(raw_model_arg).name.lower()
    for c in candidates:
        if c.name.lower() in base or base in c.name.lower():
            return c
    return None


def adapt_launch_command_for_mock(
    scenario_text: str,
    *,
    fake_weights_root: str | Path = "/workspace/fake_weights",
) -> dict[str, Any]:
    """Extract and adapt a user `vllm serve ...` command from scenario prose into a CPU-mock runnable spec."""
    if not scenario_text or "vllm" not in scenario_text:
        return {"found": False, "argv": [], "env": {}, "model_name": "", "notes": ["no vllm command in scenario"]}

    # Join line continuations (`\\\n`) first
    joined = re.sub(r"\\\s*\r?\n\s*", " ", scenario_text)
    exported_env: dict[str, str] = {}
    serve_tokens: list[str] | None = None

    for raw_line in joined.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m_exp = _EXPORT_RE.match(line)
        if m_exp:
            k, v = m_exp.group(1), m_exp.group(2).strip().strip("'\"")
            if k not in ("LD_PRELOAD", "ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
                exported_env[k] = v
            continue
        if "vllm" in line and "serve" in line and serve_tokens is None:
            # Strip trailing redirection / backgrounding (`> /work/rank0.log 2>&1 &`)
            cleaned = re.split(r"\s+>{1,2}\s+\S+", line, maxsplit=1)[0].rstrip(" &;")
            try:
                toks = shlex.split(cleaned)
            except ValueError:
                continue
            idx = 0
            while idx < len(toks):
                m_in = _INLINE_ENV_RE.match(toks[idx])
                if m_in and toks[idx] != "vllm":
                    k, v = m_in.group(1), m_in.group(2)
                    if k not in ("LD_PRELOAD", "ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
                        exported_env[k] = v
                    idx += 1
                else:
                    break
            rem = toks[idx:]
            if rem and rem[0] == "nohup":
                rem = rem[1:]
            for v_i in range(len(rem) - 1):
                if rem[v_i].endswith("vllm") and rem[v_i + 1] == "serve":
                    serve_tokens = rem[v_i + 2 :]
                    break

    if not serve_tokens:
        return {"found": False, "argv": [], "env": exported_env, "model_name": "", "notes": ["no vllm serve invocation parsed"]}

    notes: list[str] = []
    raw_model = serve_tokens[0] if not serve_tokens[0].startswith("-") else ""
    flag_tokens = serve_tokens[1:] if raw_model else list(serve_tokens)

    fw_root = Path(fake_weights_root)
    matched_fw = _match_fake_weight_dir(raw_model, fw_root) if raw_model else None
    using_tiny_fallback = False
    if matched_fw is not None:
        model_path = str(matched_fw)
        if model_path != raw_model:
            notes.append(f"mapped model {raw_model!r} -> {model_path!r}")
    else:
        model_path = "__TINY_QWEN2__"
        using_tiny_fallback = True
        notes.append(f"model {raw_model!r} unavailable in {fw_root}; falling back to synthetic 2-layer Qwen2")

    # Filter / scale multi-card & memory flags for single-container CPU mock while keeping feature flags intact
    drop_value_flags = {
        "--host",
        "--port",
        "--tensor-parallel-size",
        "-tp",
        "--pipeline-parallel-size",
        "-pp",
        "--data-parallel-size",
        "-dp",
        "--data-parallel-rank",
        "--data-parallel-address",
        "--data-parallel-rpc-port",
        "--gpu-memory-utilization",
        "--num-gpu-blocks-override",
        "--max-model-len",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--kv-offloading-size",
        "--safetensors-load-strategy",
        "--compilation-config",
        "--speculative-config",
    }
    if using_tiny_fallback:
        # Model-specific parser/quantization flags for DeepSeek-V4 cannot run on synthetic fp16 Qwen2
        drop_value_flags.update({"--tokenizer-mode", "--tool-call-parser", "--reasoning-parser", "--quantization"})

    drop_bool_flags = {"--enable-expert-parallel"}
    kept: list[str] = []
    served_name = "rsi-smoke-model"
    had_kv_offload_size = False
    i = 0
    while i < len(flag_tokens):
        tok = flag_tokens[i]
        key, eq, inline_val = tok.partition("=")
        if key == "--served-model-name":
            val = inline_val if eq else (flag_tokens[i + 1] if i + 1 < len(flag_tokens) else served_name)
            served_name = val
            i += 1 if eq else 2
            continue
        if key == "--kv-offloading-size":
            had_kv_offload_size = True
            i += 1 if eq else 2
            continue
        if key == "--additional-config":
            raw_ac = inline_val if eq else (flag_tokens[i + 1] if i + 1 < len(flag_tokens) else "{}")
            try:
                ac_obj = json.loads(raw_ac)
                if isinstance(ac_obj, dict):
                    for multi_card_key in ("enable_cpu_binding", "enable_dsa_cp", "multistream_overlap_shared_expert"):
                        ac_obj.pop(multi_card_key, None)
                    kept.extend(["--additional-config", json.dumps(ac_obj)])
            except Exception:
                pass
            i += 1 if eq else 2
            continue
        if key in drop_value_flags:
            i += 1 if eq else 2
            continue
        if key in drop_bool_flags:
            i += 1
            continue
        kept.append(tok)
        i += 1

    adapted_argv = [
        model_path,
        "--served-model-name",
        served_name,
        "--tensor-parallel-size",
        "1",
        "--enforce-eager",
        "--trust-remote-code",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "1024",
        *(["--num-gpu-blocks-override", "16"] if using_tiny_fallback else ["--gpu-memory-utilization", "0.60"]),
    ]
    if had_kv_offload_size:
        adapted_argv.extend(["--kv-offloading-size", "0.05" if using_tiny_fallback else "2"])
    adapted_argv.extend(kept)

    return {
        "found": True,
        "argv": adapted_argv,
        "env": exported_env,
        "model_name": served_name,
        "using_tiny_fallback": using_tiny_fallback,
        "matched_fake_weight": str(matched_fw) if matched_fw else None,
        "notes": notes,
    }


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_http_completion(
    base_url: str,
    model_name: str,
    prompt_tokens: list[int],
    *,
    max_tokens: int = 4,
    ignore_eos: bool = True,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Send one external `POST /v1/completions` request (bypassing ambient HTTP_PROXY for loopback) and return L1 evidence."""
    t0 = time.time()
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt_tokens,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": ignore_eos,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
            choice = (body.get("choices") or [{}])[0]
            return {
                "http_status": int(resp.status),
                "latency_s": round(time.time() - t0, 3),
                "finish_reason": choice.get("finish_reason"),
                "stop_reason": choice.get("stop_reason"),
                "usage": body.get("usage"),
            }
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", "replace")[:500]
        return {
            "http_status": int(exc.code),
            "latency_s": round(time.time() - t0, 3),
            "error": err_txt,
        }
    except Exception as exc:
        return {
            "http_status": -1,
            "latency_s": round(time.time() - t0, 3),
            "error": repr(exc),
        }


_DEFAULT_SHUTDOWN_AUDIT_HOOK = """
try:
    import vllm_ascend.worker.worker as _nw
    _orig_nw_sd = _nw.NPUWorker.shutdown
    def _audit_nw_sd(self):
        _rsi_record('NPUWorker.shutdown.enter')
        try:
            return _orig_nw_sd(self)
        finally:
            _rsi_record('NPUWorker.shutdown.exit')
    _nw.NPUWorker.shutdown = _audit_nw_sd
except Exception:
    pass

try:
    import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.copy_backend as _cb
    _orig_cb_copy = _cb.copy_blocks
    def _audit_cb_copy(src, dst, params, keep_alive=None):
        _rsi_record('SimpleOffload.copy_blocks', num_blocks=len(src), direction=getattr(params, 'direction', -1))
        return _orig_cb_copy(src, dst, params, keep_alive=keep_alive)
    _cb.copy_blocks = _audit_cb_copy

    _orig_cb_sd = _cb.NPUDmaCopyBackend.shutdown
    def _audit_cb_sd(self):
        _rsi_record('NPUDmaCopyBackend.shutdown')
        return _orig_cb_sd(self)
    _cb.NPUDmaCopyBackend.shutdown = _audit_cb_sd
except Exception:
    pass
"""


def _terminate_server_tree(proc: subprocess.Popen, port: int, graceful_wait_s: float = 12.0) -> int | None:
    sig_term = getattr(signal, "SIGTERM", signal.SIGINT)
    sig_kill = getattr(signal, "SIGKILL", sig_term)
    try:
        if proc.poll() is None:
            if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                os.killpg(os.getpgid(proc.pid), sig_term)
            else:
                proc.terminate()
            deadline = time.time() + graceful_wait_s
            while time.time() < deadline and proc.poll() is None:
                time.sleep(0.25)
        if proc.poll() is None:
            if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                os.killpg(os.getpgid(proc.pid), sig_kill)
            else:
                proc.kill()
            proc.wait(timeout=5)
    except Exception:
        pass
    finally:
        port_tag = str(port)
        if port > 0 and os.path.isdir("/proc"):
            my_pid = os.getpid()
            for pid_s in os.listdir("/proc"):
                if pid_s.isdigit() and int(pid_s) != my_pid:
                    try:
                        cmd = Path(f"/proc/{pid_s}/cmdline").read_text(encoding="utf-8", errors="replace")
                        if port_tag in cmd:
                            os.kill(int(pid_s), sig_kill)
                    except Exception:
                        pass
    return proc.poll()


def serve_and_drive_traffic(
    serve_argv: list[str],
    *,
    model_name: str = "rsi-smoke-model",
    extra_env: dict[str, str] | None = None,
    site_hook_code: str | None = None,
    enable_shutdown_audit: bool = True,
    boot_timeout_s: float = 160.0,
    request_timeout_s: float = 120.0,
    traffic_fn: Callable[[str, str], list[dict[str, Any]]] | None = None,
    prompt_len: int = 160,
    burst_concurrency: int = 2,
) -> dict[str, Any]:
    """Boot `vllm serve`, drive HTTP `/v1/completions` traffic, send `SIGTERM`, and return L1 evidence."""
    resolved_argv = list(serve_argv)
    if resolved_argv and resolved_argv[0] == "__TINY_QWEN2__":
        resolved_argv[0] = ensure_tiny_qwen2_model()

    port = find_free_tcp_port()
    # Strip any caller-supplied --host / --port so our ephemeral loopback port is authoritative
    clean_argv: list[str] = []
    idx = 0
    while idx < len(resolved_argv):
        k = resolved_argv[idx].split("=", 1)[0]
        if k in ("--host", "--port"):
            idx += 1 if "=" in resolved_argv[idx] else 2
            continue
        clean_argv.append(resolved_argv[idx])
        idx += 1
    clean_argv.extend(["--host", "127.0.0.1", "--port", str(port)])

    with tempfile.TemporaryDirectory(prefix="rsi_l1_http_") as tmp:
        tmp_dir = Path(tmp)
        events_path = tmp_dir / "events.jsonl"
        log_path = tmp_dir / "vllm_serve.log"
        site_dir = tmp_dir / "site"
        site_dir.mkdir(parents=True, exist_ok=True)

        hook_blocks = [
            "import json, os, time",
            f"_RSI_EVENTS_PATH = {str(events_path)!r}",
            "def _rsi_record(event, **kw):",
            "    try:",
            "        with open(_RSI_EVENTS_PATH, 'a', encoding='utf-8') as _f:",
            "            _f.write(json.dumps({'ts': round(time.time(), 3), 'pid': os.getpid(), 'event': event, **kw}) + '\\n')",
            "    except Exception:",
            "        pass",
            "if os.environ.get('MOCK_AUTOLOAD') == '1':",
            "    import mock_bootstrap.bootstrap as _mb",
            "    _mb.install()",
        ]
        if enable_shutdown_audit:
            hook_blocks.append(_DEFAULT_SHUTDOWN_AUDIT_HOOK)
        if site_hook_code:
            hook_blocks.append(site_hook_code)
        (site_dir / "sitecustomize.py").write_text("\n".join(hook_blocks) + "\n", encoding="utf-8")

        base_py_path = os.environ.get("RSI_E2E_PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        py_path = os.pathsep.join([str(site_dir)] + ([base_py_path] if base_py_path else []))
        env = {
            **os.environ,
            "PYTHONPATH": py_path,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "MOCK_AUTOLOAD": "1",
            "MOCK_HARDENING": os.environ.get("MOCK_HARDENING", "1"),
            "MOCK_VLLM_030_COMPAT": os.environ.get("MOCK_VLLM_030_COMPAT", "1"),
            "MOCK_FAST_WEIGHT_LOAD": "1",
            "MOCK_NPU_MEM_GB": os.environ.get("MOCK_NPU_MEM_GB", "16.0"),
            "MOCK_VALIDATE": "0",
            "TRITON_ASCEND_ARCH": os.environ.get("TRITON_ASCEND_ARCH", "Ascend910B1"),
            "SOC_VERSION": os.environ.get("SOC_VERSION", "ascend910b1"),
            "HF_HUB_OFFLINE": "1",
            **(extra_env or {}),
        }

        launcher = (
            "import importlib, sys\n"
            "import vllm\n"
            "vllm.v1 = importlib.import_module('vllm.v1')\n"
            "from vllm.entrypoints.cli.main import main\n"
            f"sys.argv = {['vllm', 'serve'] + clean_argv!r}\n"
            "main()\n"
        )

        popen_kw: dict[str, Any] = {}
        if hasattr(os, "setsid"):
            popen_kw["preexec_fn"] = os.setsid

        with open(log_path, "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", launcher],
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                close_fds=True,
                **popen_kw,
            )
            t0 = time.time()
            ready = False
            base_url = f"http://127.0.0.1:{port}"
            requests_out: list[dict[str, Any]] = []
            try:
                while time.time() - t0 < boot_timeout_s:
                    if proc.poll() is not None:
                        break
                    try:
                        with _NO_PROXY_OPENER.open(f"{base_url}/health", timeout=2) as resp:
                            if resp.status == 200:
                                ready = True
                                break
                    except Exception:
                        pass
                    time.sleep(1.5)
                boot_elapsed = round(time.time() - t0, 2)

                if ready:
                    if traffic_fn is not None:
                        requests_out = list(traffic_fn(base_url, model_name))
                    else:
                        shared_len = max(16, (prompt_len * 2) // 3)
                        tail_len = max(8, prompt_len - shared_len)
                        shared = [100 + (i % 500) for i in range(shared_len)]
                        # 1. Warmup request
                        r1 = post_http_completion(
                            base_url,
                            model_name,
                            shared + [1000 + i for i in range(tail_len)],
                            max_tokens=3,
                            timeout=request_timeout_s,
                        )
                        requests_out.append({"phase": "warmup", **r1})
                        # 2. Concurrent burst (if warmup succeeded and burst_concurrency > 1)
                        if r1.get("http_status") == 200 and burst_concurrency > 1:
                            burst_prompts = [
                                [2000 + 200 * k + (i % 400) for i in range(prompt_len)]
                                for k in range(burst_concurrency)
                            ]
                            with concurrent.futures.ThreadPoolExecutor(max_workers=burst_concurrency) as pool:
                                futs = [
                                    pool.submit(
                                        post_http_completion,
                                        base_url,
                                        model_name,
                                        bp,
                                        max_tokens=4,
                                        ignore_eos=True,
                                        timeout=request_timeout_s,
                                    )
                                    for bp in burst_prompts
                                ]
                                for b_i, fut in enumerate(futs):
                                    requests_out.append({"phase": f"burst_{b_i}", **fut.result()})
                        # 3. Shared-prefix hit request
                        if r1.get("http_status") == 200:
                            rp = post_http_completion(
                                base_url,
                                model_name,
                                shared + [3000 + i for i in range(tail_len)],
                                max_tokens=3,
                                timeout=request_timeout_s,
                            )
                            requests_out.append({"phase": "prefix_reuse", **rp})
            finally:
                exit_code = _terminate_server_tree(proc, port=port, graceful_wait_s=12.0)
                log_fh.flush()

        events: list[dict[str, Any]] = []
        if events_path.is_file():
            for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        events.append(json.loads(line))
                    except Exception:
                        pass

        event_counts: dict[str, int] = {}
        for ev in events:
            ename = str(ev.get("event") or "")
            if ename:
                event_counts[ename] = event_counts.get(ename, 0) + 1

        log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        exc_re = re.compile(r"\b[A-Z][A-Za-z0-9_]*(?:Error|Exception):")
        error_lines = [
            ln.strip()
            for ln in log_txt.splitlines()
            if exc_re.search(ln) or "NPU KV copy worker failed" in ln
        ]

        specific_errors = [
            ln
            for ln in error_lines
            if "Engine core initialization failed. See root cause above" not in ln
            and "Failed to import Triton kernels" not in ln
        ]
        root_error_sig = specific_errors[-1] if specific_errors else (error_lines[-1] if error_lines else "")
        raw_tb_files = list(
            dict.fromkeys(re.findall(r'File ["\']([^"\']*vllm_ascend/[^"\']+\.py)["\']', log_txt))
        )
        # Put deepest crashing frames first; push outer engine_core wrapper behind concrete model/worker frames
        deep_first = [f for f in reversed(raw_tb_files) if not f.endswith("patch_engine_core.py")]
        wrapper_tail = [f for f in reversed(raw_tb_files) if f.endswith("patch_engine_core.py")]
        traceback_files = (deep_first + wrapper_tail)[:12]

        statuses = [int(r.get("http_status", -1)) for r in requests_out]
        if not ready:
            primary_http_status = 503
        elif any(s != 200 for s in statuses):
            primary_http_status = next((s for s in statuses if s != 200), 500)
        else:
            primary_http_status = 200 if statuses else 503

        simple_offload_active = (
            "--kv-offloading-backend" in clean_argv
            and "native" in clean_argv
            and env.get("VLLM_USE_SIMPLE_KV_OFFLOAD", "0") == "1"
        )
        missing_dma_shutdown = bool(
            simple_offload_active
            and event_counts.get("NPUWorker.shutdown.enter", 0) >= 1
            and event_counts.get("NPUDmaCopyBackend.shutdown", 0) == 0
        )

        return {
            "http_server_ready": ready,
            "http_status": primary_http_status,
            "http_statuses": statuses,
            "boot_elapsed_s": boot_elapsed,
            "exit_code": exit_code,
            "requests": requests_out,
            "event_counts": event_counts,
            "events": events[:60],
            "shutdown_audit": {
                "simple_offload_active": simple_offload_active,
                "npu_worker_shutdown_calls": event_counts.get("NPUWorker.shutdown.enter", 0),
                "npu_dma_backend_shutdown_calls": event_counts.get("NPUDmaCopyBackend.shutdown", 0),
                "missing_dma_backend_shutdown": missing_dma_shutdown,
            },
            "error_signatures": error_lines[-8:],
            "root_error_signature": root_error_sig,
            "traceback_files": traceback_files,
            "log_tail": log_txt[-2000:],
        }
