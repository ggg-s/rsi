#!/usr/bin/env python3
"""Apply the read-only instrumentation used by the C48-001 E2E work.

Targets ONLY the *copy* of the mock runtime under /root/c48_e2e_w3
(the image and /home/mock_910b are never modified).

1) mock_mooncake/store.py : add MOCK_C48_STORE_FAIL_GROUPS leaf failure.
   The store still reports keys as existing (batch_is_exist untouched); only
   the data-plane get returns -1 for the selected group ids, emulating a
   store whose metadata says a block exists but whose payload cannot be read.
2) sitecustomize.py       : import c48_probe when MOCK_C48_PROBE=1.
3) start_common.sh        : allow "kv_load_failure_policy" inside the
   c48smg kv-transfer-config JSON, driven by MOCK_KV_LOAD_FAILURE_POLICY
   (default "fail" = byte-identical behaviour when the env is unset).
"""
import sys

ROOT = "/root/c48_e2e_w3"
STORE = ROOT + "/mock_packages/mock_mooncake/store.py"
SITEC = ROOT + "/mock_packages/sitecustomize.py"
START = ROOT + "/scripts/start_common.sh"


def patch_store():
    src = open(STORE, encoding="utf-8").read()
    if "_c48_should_fail" in src:
        print("[patch] store.py already patched")
        return
    anchor = "from typing import Any\n"
    assert anchor in src, "store.py: typing import anchor missing"
    helper = anchor + '''
import os as _c48_os
import re as _c48_re


def _c48_parse_groups():
    raw = _c48_os.environ.get("MOCK_C48_STORE_FAIL_GROUPS", "").strip()
    if not raw or raw.lower() in ("none", "off"):
        return set()
    out = set()
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if part.lower() == "all":
            return {"all"}
        if part.isdigit():
            out.add(int(part))
    return out


_C48_FAIL_GROUPS = _c48_parse_groups()


def _c48_group_of(key):
    m = _c48_re.search(r"@group:(\\d+)@", str(key))
    return int(m.group(1)) if m else None


def _c48_should_fail(key):
    if not _C48_FAIL_GROUPS:
        return False
    if "all" in _C48_FAIL_GROUPS:
        return True
    g = _c48_group_of(key)
    return g is not None and g in _C48_FAIL_GROUPS


def _c48_report(keys, failed):
    if failed:
        print("[c48_store] fail-get groups=%s n=%d/%d sample=%s" % (
            sorted(_C48_FAIL_GROUPS), len(failed), len(keys), failed[:2]), flush=True)
'''
    src = src.replace(anchor, helper, 1)

    # batch_get_into_multi_buffers
    drop = ("        if _failed:\n"
            "            for _k in _failed:\n"
            "                self._store_ref.pop(_k, None)\n"
            "            try:\n"
            "                self._flush_ledger()\n"
            "            except Exception:\n"
            "                pass\n")

    old = ("        self._merge_ledger()\n"
           "        return [-1 if k not in self._store_ref else 0 for k in keys]")
    new = ("        self._merge_ledger()\n"
           "        _failed = [k for k in keys if _c48_should_fail(k)]\n"
           "        _c48_report(keys, _failed)\n" + drop +
           "        return [-1 if (k in _failed or k not in self._store_ref) else 0 for k in keys]")
    assert old in src, "store.py: multi-buffer get anchor missing"
    src = src.replace(old, new, 1)

    # batch_get_into_layers
    old = ("        self._merge_ledger()\n"
           "        return 0 if key in self._store_ref else -1")
    new = ("        self._merge_ledger()\n"
           "        if _c48_should_fail(key):\n"
           "            _c48_report([key], [key])\n"
           "            self._store_ref.pop(key, None)\n"
           "            try:\n"
           "                self._flush_ledger()\n"
           "            except Exception:\n"
           "                pass\n"
           "            return -1\n"
           "        return 0 if key in self._store_ref else -1")
    assert old in src, "store.py: layer get anchor missing"
    src = src.replace(old, new, 1)

    # batch_copy
    old = "        return [0 if k in self._store_ref else -1 for k in keys]\n"
    new = ("        _failed = [k for k in keys if _c48_should_fail(k)]\n"
           "        _c48_report(keys, _failed)\n" + drop +
           "        return [-1 if (k in _failed or k not in self._store_ref) else 0 for k in keys]\n")
    assert old in src, "store.py: batch_copy anchor missing"
    src = src.replace(old, new, 1)

    open(STORE, "w", encoding="utf-8").write(src)
    print("[patch] store.py patched")


def patch_sitecustomize():
    src = open(SITEC, encoding="utf-8").read()
    if "MOCK_C48_PROBE" in src:
        print("[patch] sitecustomize.py already patched")
        return
    assert "main()" in src, "sitecustomize.py: main() anchor missing"
    block = '''
# ---- C48-001 E2E read-only probe (added by apply_c48_patch.py) ----
if os.environ.get("MOCK_C48_PROBE", "0") == "1":
    try:
        import c48_probe as _c48_probe
        _c48_probe.install()
    except Exception as _c48_exc:  # never break the mock bootstrap
        print("[c48_probe] install failed: %r" % (_c48_exc,), flush=True)
'''
    src = src.rstrip() + "\n" + block + "\n"
    open(SITEC, "w", encoding="utf-8").write(src)
    print("[patch] sitecustomize.py patched")


def patch_start_common():
    src = open(START, encoding="utf-8").read()
    if "MOCK_KV_LOAD_FAILURE_POLICY" in src:
        print("[patch] start_common.sh already patched")
        return
    old = ('    "kv_port": "${kvport}",\n'
           '    "engine_id": "${eid}",\n'
           '    "kv_connector_extra_config": {\n'
           '      "connectors": [\n')
    new = ('    "kv_port": "${kvport}",\n'
           '    "engine_id": "${eid}",\n'
           '    "kv_load_failure_policy": "${MOCK_KV_LOAD_FAILURE_POLICY:-fail}",\n'
           '    "kv_connector_extra_config": {\n'
           '      "connectors": [\n')
    assert old in src, "start_common.sh: c48smg JSON anchor missing"
    src = src.replace(old, new, 1)
    open(START, "w", encoding="utf-8").write(src)
    print("[patch] start_common.sh patched")


if __name__ == "__main__":
    patch_store()
    patch_sitecustomize()
    patch_start_common()
    print("[patch] done")
