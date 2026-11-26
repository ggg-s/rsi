#!/bin/bash
# 抓取共享存储 /mnt/sfs_turbo 下所有实验目录的 start.sh / *.sh 真实推理参数
# 只读。输出到 OUTDIR（远端）后由宿主 scp 回。
set -uo pipefail
OUT="${1:-/tmp/_cluster_startsh}"
mkdir -p "${OUT}"

# 实验目录模式（GLM-5.2 / DSV4 / GLM-5.3 的实验记录目录）
PATTERNS="glm52-* glm53* dsv4* dsv41* GLM-5* DeepSeek-*"

echo "##### start.sh 采集 $(date -Is) host=$(hostname) #####"
for pat in ${PATTERNS}; do
  for d in /mnt/sfs_turbo/${pat}; do
    [ -d "$d" ] || continue
    fn="$(basename "$d")"
    # 递归找该实验目录下所有 .sh（含子目录，如 c16-c48/start.sh）
    find "$d" -maxdepth 3 -name '*.sh' -type f 2>/dev/null | while IFS= read -r sh; do
      rel="${sh#/mnt/sfs_turbo/}"
      out="${OUT}/$(echo "$rel" | tr '/' '_')"
      {
        echo "########## SRC ${sh} ##########"
        cat "$sh" 2>/dev/null
        echo
      } > "$out" 2>/dev/null
    done
  done
done

# 顶层独立脚本
for sh in /mnt/sfs_turbo/*.sh; do
  [ -f "$sh" ] || continue
  fn="$(basename "$sh")"
  { echo "########## SRC ${sh} ##########"; cat "$sh"; echo; } > "${OUT}/_top_${fn}" 2>/dev/null
done

ls -la "${OUT}" 2>/dev/null | head -80
echo "##### 文件数: $(ls "${OUT}" 2>/dev/null | wc -l) #####"
