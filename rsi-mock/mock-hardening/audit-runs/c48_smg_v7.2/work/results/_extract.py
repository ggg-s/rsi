import re, os, sys
log = open("/tmp/gate_run.log", encoding="utf-8", errors="replace").read()
outdir = os.path.dirname(os.path.abspath(__file__))
pat = re.compile(r"<<<FILE:([^>]+)>>>(.*?)<<<END:\1>>>", re.S)
n = 0
for name, body in pat.findall(log):
    path = os.path.join(outdir, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body.lstrip("\n"))
    n += 1
    print("wrote", path, len(body), "chars")
print("extracted", n, "files")
