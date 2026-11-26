"""R9 E2E driver: drive the real OpenAI /v1/completions entrypoint and pull
/metrics. Pure stdlib so it can run inside the container without the mock
bootstrap (the caller unsets MOCK_AUTOLOAD/PYTHONPATH).
"""
import json
import os
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("PORT", "18080"))
BASE = "http://127.0.0.1:%d" % PORT


def http(method, path, payload=None, timeout=240):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("Connection", "close")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            code = resp.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        code = exc.code
    except Exception as exc:  # noqa: BLE001
        body = "EXC:%r" % (exc,)
        code = -1
    return code, body, round(time.time() - t0, 2)


def completions(prompt, max_tokens):
    return http("POST", "/v1/completions", {
        "model": "dsv4",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
        "ignore_eos": True,
    })


def main():
    out = {"ts": time.time(), "steps": []}
    # Keep this tiny: the CPU mock decodes at ~0.1 tok/s under host load ~50.
    prompt_a = ("Alpha bravo charlie delta echo foxtrot golf hotel india juliet.")
    prompt_b = ("Zulu yankee xray whiskey victor uniform tango sierra romeo.")
    for name, prompt, mt in (("A1", prompt_a, 2),
                             ("A2_prefix_repeat", prompt_a, 2),
                             ("B1", prompt_b, 2)):
        code, body, secs = completions(prompt, mt)
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = None
        choice = ((parsed or {}).get("choices") or [{}])[0]
        out["steps"].append({
            "name": name,
            "http": code,
            "secs": secs,
            "usage": (parsed or {}).get("usage"),
            "text_len": len(choice.get("text") or ""),
            "err": None if code == 200 else body[:300],
        })
    code, body, _ = http("GET", "/metrics", None)
    out["metrics_http"] = code
    out["metrics"] = body if code == 200 else body[:300]
    print(json.dumps(out))


main()
