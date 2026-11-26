#!/usr/bin/env python3
"""Insert kv_load_failure_policy into the c48smg MultiConnector JSON only."""
P = "/root/c48_e2e_w3/scripts/start_common.sh"
src = open(P, encoding="utf-8").read()
idx = src.find('"kv_connector": "AscendStoreConnector"')
assert idx > 0, "AscendStoreConnector block missing"
if '"kv_load_failure_policy"' in src[max(0, idx - 800):idx]:
    print("c48smg policy already present")
    raise SystemExit(0)
old = ('    "kv_connector": "MultiConnector",\n'
       '    "kv_role": "${role}",\n'
       '    "kv_port": "${kvport}",\n'
       '    "engine_id": "${eid}",\n'
       '    "kv_connector_extra_config": {\n'
       '      "connectors": [\n'
       '        {"kv_connector": "MooncakeConnectorV1"')
new = ('    "kv_connector": "MultiConnector",\n'
       '    "kv_role": "${role}",\n'
       '    "kv_port": "${kvport}",\n'
       '    "engine_id": "${eid}",\n'
       '    "kv_load_failure_policy": "${MOCK_KV_LOAD_FAILURE_POLICY:-fail}",\n'
       '    "kv_connector_extra_config": {\n'
       '      "connectors": [\n'
       '        {"kv_connector": "MooncakeConnectorV1"')
assert old in src, "c48smg MultiConnector anchor missing"
src = src.replace(old, new, 1)
open(P, "w", encoding="utf-8").write(src)
print("c48smg policy inserted")
