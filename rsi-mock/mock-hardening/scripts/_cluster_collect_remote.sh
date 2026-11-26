#!/bin/bash
# 集群历史采集 —— **远端执行**脚本（上传到 199 宿主，由 collect_cluster_history.sh 触发）
# 只读：ps / docker logs / inspect / ls。禁止 install / kill。
set -uo pipefail
OUTDIR="${1:-/tmp/_cluster_hist}"
mkdir -p "${OUTDIR}"
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
HN="$(hostname)"

exec > "${OUTDIR}/report.txt" 2>&1
echo "##### host=${HN} ip=${IP} date=$(date -Is) #####"
echo

echo "########## 1. live vllm processes ##########"
ps -eo pid,etime,rss,cmd 2>/dev/null | grep -E 'vllm|load_balance_proxy' | grep -v grep
echo

echo "########## 2. docker ps -a ##########"
docker ps -a --format '{{.ID}} | {{.Image}} | {{.Status}} | {{.Names}}' 2>/dev/null
echo

echo "########## 3. docker inspect（Env/Cmd/Args/Mounts）##########"
for n in $(docker ps -a --format '{{.Names}}' 2>/dev/null); do
  echo "===== container: ${n} ====="
  docker inspect "${n}" 2>/dev/null | python3 -c '
import json,sys
try: a=json.load(sys.stdin)
except: sys.exit(0)
for c in a:
    print("  Image:", c.get("Config",{}).get("Image"))
    print("  Cmd:", c.get("Config",{}).get("Cmd"))
    print("  Args:", c.get("Args"))
    print("  Status:", c.get("State",{}).get("Status"), c.get("State",{}).get("StartedAt"))
    env=c.get("Config",{}).get("Env",[]) or []
    for e in env:
        if any(k in e for k in ("MODEL","VLLM","KV","MOONCAKE","ASCEND","HCCL","NNODES","RANK","TP","DP","PP","GLOO","LD_LIBRARY")):
            print("  ENV:", e)
    for m in (c.get("Mounts",[]) or []):
        print("  MOUNT:", m.get("Source"), "->", m.get("Destination"))
' 2>/dev/null
  echo
done
echo

echo "########## 4. 模型目录 /mnt/sfs_turbo ##########"
ls -la /mnt/sfs_turbo 2>/dev/null | head -60
echo

echo "########## 5. 历史启动脚本（/mnt/sfs_turbo, /root, /home/*）##########"
ls -la /mnt/sfs_turbo/*.sh /root/*.sh 2>/dev/null | head -40
for u in /home/*; do ls -la "${u}"/*.sh 2>/dev/null | head -20; done
echo

echo "########## 6. 启动脚本里出现的模型名 / 参数（grep 证据）##########"
for f in /mnt/sfs_turbo/*.sh /root/*.sh $(echo /home/*/*.sh); do
  [ -f "$f" ] || continue
  hits=$(grep -lE 'vllm serve|--model|--kv-transfer-config|--speculative-config' "$f" 2>/dev/null)
  [ -n "$hits" ] && echo "--- ${f}" && grep -nE '(vllm serve|--model|VLLM_|--kv-transfer-config|--speculative-config|--data-parallel|--tensor-parallel|--max-model-len|--max-num)' "$f" 2>/dev/null | head -40
done
echo

echo "##### END host=${HN} #####"
