#!/bin/bash
# 容器内：装/还原 ASan 版 mooncake .so（主人 2026-11-05 [id:6fi4l3]）
#
# 用法:
#   bash _cov_asan_install.sh install   装 ASan 版到运行路径
#   bash _cov_asan_install.sh restore   还原原版
#   bash _cov_asan_install.sh status    看当前状态
#
# ★★铁律（2026-11-05，吸取 #574 gcov 的教训）：**只动 skb_install_asc，绝不碰
#   site-packages**。
#   为什么：site-packages/mooncake 是容器内**所有进程共享**的位置，装进去后任何
#   `import mooncake` 都会受影响；#574 曾把插桩库装那里且 libmooncake_common.so
#   漏备份，差点留下无法还原的隐患。ASan 版的运行路径只有
#   `_mc_build/skb_install_asc/mooncake/`（start_common.sh 仅在 MOCK_USE_ASC_DIRECT=1
#   时把它前置到 PYTHONPATH/LD_LIBRARY_PATH）⟹ 装这里既生效又天然隔离。
#
# ★★第二个铁律：**改装前必须证明备份齐全**（运行目录每个 .so 都有对应备份）。
#   缺备份就拒绝安装 —— 否则覆盖后无从还原（#574 的 common.so 就是这么丢的）。
set -uo pipefail

RUN=/mock_910b/_mc_build/skb_install_asc/mooncake
BAK="${RUN}/.orig_backup"
ASAN=/mock_910b/_mc_build_asan

# 运行目录 7 个库 → ASan 构建产物路径
declare -A MAP=(
  [engine.so]="${ASAN}/mooncake-integration/engine.cpython-312-aarch64-linux-gnu.so"
  [store.so]="${ASAN}/mooncake-integration/store.cpython-312-aarch64-linux-gnu.so"
  [libtransfer_engine.so]="${ASAN}/mooncake-transfer-engine/src/libtransfer_engine.so"
  [libmooncake_store.so]="${ASAN}/mooncake-store/src/libmooncake_store.so"
  [libmooncake_common.so]="${ASAN}/mooncake-common/src/libmooncake_common.so"
  [libasio.so]="${ASAN}/mooncake-common/libasio.so"
  [ascend_transport.so]="${ASAN}/mooncake-transfer-engine/src/transport/ascend_transport/ascend_transport.so"
)

gcov_cnt() { nm -D "$1" 2>/dev/null | grep -c __gcov_ || true; }
asan_cnt() { nm -D "$1" 2>/dev/null | grep -c __asan_ || true; }

# 备份齐全性检查：运行目录每个 .so 都要有 .orig_backup 对应项
backup_gap() {
  local missing=()
  for f in "${RUN}"/*.so; do
    [ -e "$f" ] || continue
    b=$(basename "$f")
    [ -f "${BAK}/${b}" ] || missing+=("$b")
  done
  printf '%s\n' "${missing[@]+"${missing[@]}"}"
}

act="${1:-status}"
case "${act}" in
  install)
    echo "[asan-install] 运行目录：${RUN}"
    gap="$(backup_gap)"
    if [ -n "${gap}" ]; then
      echo "[asan-install] ❌ 拒绝安装：以下库没有原版备份，覆盖后无法还原"
      echo "${gap}" | sed 's/^/    /'
      echo "  请先补齐备份（参考 _cov_cpp_restore_asc.sh 的同源构建补备份做法）"
      exit 2
    fi
    echo "[asan-install] 备份齐全（$(ls -1 "${BAK}"/*.so 2>/dev/null | wc -l) 个）"

    ok=0; miss=0
    for name in engine.so store.so libtransfer_engine.so libmooncake_store.so \
                libmooncake_common.so libasio.so ascend_transport.so; do
      src="${MAP[$name]}"
      if [ ! -f "${src}" ]; then
        echo "[asan-install] SKIP ${name}（ASan 构件不存在：${src}）"; miss=$((miss+1)); continue
      fi
      n=$(asan_cnt "${src}")
      if [ "${n}" -eq 0 ]; then
        echo "[asan-install] SKIP ${name}（构件无 __asan_ 符号，不是插桩版）"; miss=$((miss+1)); continue
      fi
      # 二次保护：若备份缺失（理论上已被上面的 gap 拦住），绝不覆盖
      if [ ! -f "${BAK}/${name}" ]; then
        echo "[asan-install] SKIP ${name}（备份缺失，拒绝覆盖）"; miss=$((miss+1)); continue
      fi
      cp -f "${src}" "${RUN}/${name}"
      echo "[asan-install] OK ${name}（asan_syms=${n}）"
      ok=$((ok+1))
    done
    echo "[asan-install] 已装 ${ok} 个，跳过 ${miss} 个"
    echo "[asan-install] ★启动时需：MOCK_USE_ASC_DIRECT=1 MOCK_ASAN=1"
    echo "[asan-install] ★绝不写 site-packages —— 那是容器共享位置"
    ;;

  restore)
    n=0; left=0
    for f in "${BAK}"/*.so; do
      [ -f "$f" ] || continue
      b=$(basename "$f")
      cp -f "$f" "${RUN}/${b}" && n=$((n+1))
    done
    echo "[asan-install] 已还原 ${n} 个原始 .so"
    echo "--- 还原后核验（__asan_ 应为 0）---"
    for f in "${RUN}"/*.so; do
      a=$(asan_cnt "$f")
      printf "  asan_syms=%-4s %s\n" "${a}" "$(basename "$f")"
      [ "${a}" -ne 0 ] && left=$((left+1))
    done
    if [ "${left}" -eq 0 ]; then echo "[asan-install] PASS：无残留 ASan 插桩"; else echo "[asan-install] FAIL：${left} 个库仍有 __asan_"; exit 1; fi
    ;;

  status)
    echo "=== 运行目录 ${RUN} ==="
    for f in "${RUN}"/*.so; do
      b=$(basename "$f")
      a=$(asan_cnt "$f"); g=$(gcov_cnt "$f")
      if [ -f "${BAK}/${b}" ]; then
        m1=$(md5sum "$f" | cut -d' ' -f1); m2=$(md5sum "${BAK}/${b}" | cut -d' ' -f1)
        [ "$m1" = "$m2" ] && eq=MATCH || eq=DIFF
      else eq=NO_BACKUP; fi
      printf "  asan=%-4s gcov=%-3s bak=%-10s %s\n" "${a}" "${g}" "${eq}" "${b}"
    done
    echo
    echo "=== ASan 构件目录 ${ASAN} ==="
    [ -d "${ASAN}" ] && echo "存在（$(find "${ASAN}" -name '*.so' 2>/dev/null | wc -l) 个 .so）" || echo "不存在（需先跑 mc_build_asan.sh）"
    ;;

  *) echo "用法: $0 {install|restore|status}"; exit 2 ;;
esac
