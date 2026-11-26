"""解析 KV 几何探针报告（探针侧辅助，只读）。"""
import glob
import json
import sys

files = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "/tmp/probe_kv_geometry.*.json"))
if not files:
    print("no report found")
    raise SystemExit(1)

for f in files:
    d = json.load(open(f))
    print("=" * 60)
    print("file   :", f)
    print("pid    :", d.get("pid"))
    print("probed :", d.get("probed"))
    print("n_layer:", d.get("n_layers"))
    print("n_group:", d.get("n_groups"), " num_blocks:", d.get("num_blocks"))
    print("n_base :", d.get("n_base_addr"))
    bl = d.get("block_len_per_addr") or []
    bs = d.get("block_stride_per_addr") or []
    print("blen[:8]  :", bl)
    print("bstride[:8]:", bs)
    sm = d.get("samples") or []
    print("--- samples (%d) ---" % len(sm))
    for s in sm:
        print("  %-52s %-16s %-22s stride0=%s" % (
            s["name"][:52], s["dtype"], s["shape"], s["stride0"]))
    if d.get("error"):
        print("ERROR:", d["error"])
