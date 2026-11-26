#!/usr/bin/env python3
"""Allow the store to save a partial 4096-token granularity chunk.

DSV4's c128/x8 family makes AscendStore's cache_transfer_granularity 4096;
with the default discard_partial_chunks=True a short seed prompt saves
nothing, so the two-request E2E cannot seed the store.  This is a real
production knob of the same connector, not a behaviour patch.
"""
P = "/root/c48_e2e_w3/scripts/start_common.sh"
s = open(P, encoding="utf-8").read()
if '"discard_partial_chunks": false' in s:
    print("already present")
    raise SystemExit(0)
old = '"consumer_is_to_load": ${_store_load}, "consumer_is_to_put": ${_store_put}${_load_async_extra}'
new = old + ', "discard_partial_chunks": false'
assert old in s, "c48smg extra config anchor missing"
s = s.replace(old, new, 1)
open(P, "w", encoding="utf-8").write(s)
print("inserted")
