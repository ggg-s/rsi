#!/bin/bash
# 版本基线切换脚本（多版本兼容 · 层 A）—— 在容器内把 mock 的**源码基线**
# （`/mock_910b/vllm_src` + `/mock_910b/vllm_ascend_src`）切到指定 vllm 版本。
#
# ## 为什么需要（问题背景）
#
#   mock 是**一套代码**跑在**多个 vllm 版本**上（v0.23 / v0.30 / 未来更多）。
#   本机归档、容器基线之间曾出现"静默漂移"（本机 v0.23、容器 v0.30 不同步）
#   ⟹ 判据/结论容易看错版本。本脚本把"切版本"变成**显式、可核对、可还原**的动作。
#
# ## 路径事实（2026-10-13 亲验）
#
#   容器 `/mock_910b` = **bind mount 自宿主 `/home/mock_910b`**（docker inspect 铁证）
#   ⟹ 宿主 `/home/mock_910b/{vllm_src,vllm_ascend_src}` 就是容器里被 PYTHONPATH 吃的那两个目录
#   （`start_common.sh:28`）。
#   ★注意：宿主**根目录** `/mock_910b/` 是**另一个独立目录**，与本挂载无关，勿混。
#
# ## 用法（宿主侧执行）
#
#   bash scripts/ver_switch.sh <ver>        # 切到 <ver>（如 v023 / v030）
#   bash scripts/ver_switch.sh --list       # 列出已登记版本 + 当前版本
#   bash scripts/ver_switch.sh --snapshot   # 只把**当前**基线快照到 <ver> 仓（不改基线）
#
# ## 设计（数据驱动，加版本只追加一行）
#
#   1. 版本清单：`VERSIONS` + 每版的 `SNAP_<ver>`（源 tar 或已解目录）。
#   2. 幂等：切某版前，先把**当前**基线快照进 `<SNAP_ROOT>/<cur_ver>/`（已存在则跳过）。
#   3. 切换：`rm -rf` 目标目录 + 从 `<SNAP_ROOT>/<ver>/` 复制。
#   4. 核对：比对快照自带 md5 清单 + 写版本戳 `<MOCK_ROOT>/.mock_src_version`。
#
# ## 纪律
#
#   - 禁用多层引号 ssh（`CLAUDE.md` 工具调用纪律）⟹ 复杂逻辑走**上传脚本 + 短命令**：
#     本脚本把容器侧动作写成 heredoc 脚本，scp 上传后 `docker exec bash <file>`。
set -uo pipefail

# ===== 配置（加新版本：VERSIONS 追加一项 + 加一个 SNAP_<ver>）=====
VERSIONS="v023 v030"

# 每版快照的**源**（tar 包或已解目录，在容器内可见）：
#   容器内 v0.23 部署快照（#255 时打的，含 md5 清单）
SNAP_v023="/mock_910b/_container_backup_20261010/_snap_v023_deployed_20261010"
#   v0.30 本机快照需先上传到容器固定位（见 _ensure_snap）
SNAP_v030="/mock_910b/_ver_snapshots/v030"
# 本机侧 v0.30 快照 tar（供上传用）
#   ★vllm：`v030_vllm.tgz`，顶层 `vllm_src/`（正确名）
#   ★ascend：`v030_ascend_full.tgz`（= **完整仓**：v0.23 部署快照结构 + v0.30 `vllm_ascend/` 包，
#     含 `examples/`（proxy 脚本所在！）/`setup.py`/`csrc` 等；顶层 `vllm_ascend_src/`，933 文件）
#     ⟹ 由 199 `build_v030_full.sh` 构建（基座 = `_ver_snapshots/v023/vllm_ascend_src`，包 = `_v030_ascend.tgz`）
#   ★★**勿用**以下两者（都会把 `vllm_ascend_src` 装成残缺目录 ⟹ E2E 起不来）：
#     - `/tmp/v030_ascend_src.tgz`：**partial diff tar**（仅 23 条 triton/warmup，顶层 `vllm_ascend/`）
#     - `/tmp/v030_full.tgz`：**package-only**（仅 `vllm_ascend/` 子包 744 文件，**无 `examples/`**）
#       ⟹ 致 `start_proxy.sh` 报 "proxy 脚本不存在" ⟹ proxy 起不来 ⟹ P/D 被 Terminated
LOCAL_V030_VLLM="/tmp/v030_vllm.tgz"
LOCAL_V030_ASCEND="/tmp/v030_ascend_full.tgz"

# 容器内统一快照仓（切版本前自动纳管；幂等）
SNAP_ROOT="/mock_910b/_ver_snapshots"
MOCK_ROOT="/mock_910b"
STAMP_FILE="${MOCK_ROOT}/.mock_src_version"

# ssh / docker 目标（与 CLAUDE.md 约定一致：199 = mock 容器宿主）
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
HOST_MOCK="/home/mock_910b"     # 宿主侧 = 容器 /mock_910b（bind mount 源）

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log()  { echo "[ver_switch] $*"; }
die()  { echo "[ver_switch][FAIL] $*" >&2; exit 1; }

# ===== 最短命令封装（单层引号；复杂逻辑走上传脚本）=====
rsh()  { ssh -p "${SSH_PORT}" "${SSH_HOST}" "$@"; }
rdk()  { ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" "$@"; }

# 把一段脚本上传到容器可见位（宿主 /home/mock_910b = 容器 /mock_910b）并执行
# run_script <name> [arg...]
#   stdin = 容器侧脚本（调用处**必须**用 <<'EOS' 引号 heredoc ⟹ 宿主不插值，
#           所有 ${..}/$(..) 原样传到容器执行；需宿主值的用 arg 传入）。
#   arg... = 传给容器脚本的位置参数（$1 $2 ...）。
#   ★为什么：无引号 heredoc 会让宿主**抢先插值**脚本里的 `$1`/`$d` 等 ⟹ 传参错乱。
run_script() {
    local name="$1"; shift
    local tmp="/tmp/${name}.$$.sh"
    cat > "${tmp}"
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:${HOST_MOCK}/${name}.sh" || die "上传 ${name}.sh 失败"
    rm -f "${tmp}"
    rdk bash "/mock_910b/${name}.sh" "$@"
}

# ===== 子命令 =====
cmd_list() {
    log "已登记版本：${VERSIONS}"
    local cur="(未知)"
    cur="$(rdk cat "${STAMP_FILE}" 2>/dev/null | tail -n1)" || cur="(无版本戳)"
    log "当前基线版本戳：${cur}"
    log "各版快照源："
    for v in ${VERSIONS}; do
        local key="SNAP_${v}"
        log "  ${v} -> ${!key:-<未定义>}"
    done
}

# 把**当前**基线快照进 <SNAP_ROOT>/<cur_ver>/（幂等：已存在则跳过）
#   ★md5 清单格式约定（全脚本统一）：`cd /mock_910b && find <dir> -type f ... | md5sum`
#     ⟹ 清单行 = "<md5>  <dir>/<rel>"（带 `vllm_src/` 前缀，绝对/相对一致，见 check_md5 归一化）
cmd_snapshot() {
    local cur_ver="$1"
    run_script do_snapshot "${cur_ver}" <<'EOS'
set -uo pipefail
CUR_VER="$1"
SNAP_ROOT=/mock_910b/_ver_snapshots
DEST="${SNAP_ROOT}/${CUR_VER}"
if [ -f "${DEST}/.snap_done" ]; then
    echo "[snap] ${DEST} 已存在，跳过（幂等）"
    exit 0
fi
mkdir -p "${DEST}"
cd /mock_910b
tar czf "${DEST}/vllm_src.tgz"        vllm_src        2>/dev/null || { echo "[snap][FAIL] tar vllm_src"; exit 1; }
tar czf "${DEST}/vllm_ascend_src.tgz" vllm_ascend_src 2>/dev/null || { echo "[snap][FAIL] tar vllm_ascend_src"; exit 1; }
for d in vllm_src vllm_ascend_src; do
  find "${d}" -type f ! -name '*.pyc' -exec md5sum {} \; 2>/dev/null | sort -k2 > "${DEST}/md5_${d}.txt"
done
touch "${DEST}/.snap_done"
echo "[snap] 快照完成 -> ${DEST}"
EOS
}

# 探测当前基线版本。★优先级：
#   ① 版本戳文件 `.mock_src_version`（本脚本切换后所写 ⟹ **权威**，且 v0.30 的
#      源文件**探测不到**数字版本 —— v0.30 用 `vllm/version.py` 但 `__version__="dev"`
#      兜底，`vllm/_version.py` 不存在 ⟹ 只有戳能可靠反映"当前在哪版"）
#   ② 回退：`vllm/_version.py` 的数字版本（v0.23 形态，值如 0.23.0）
#   ③ 回退：`vllm/version.py` 的数字版本（若某版真写入数字）
#   输出：数字版本串（如 0.23.0）或空。
probe_cur_ver() {
    local stamp
    stamp="$(rdk cat "${STAMP_FILE}" 2>/dev/null | tail -n1)"
    case "${stamp}" in
      v0[0-9][0-9])
        # 把标签 v023 还原成数字 0.23（仅作日志；命中即认为戳权威）
        echo "${stamp#v0}"  | sed -E 's#^([0-9])([0-9]+)$#0.\1\2.0#'
        return 0 ;;
    esac
    run_script probe_ver <<'EOS' 2>/dev/null | tail -n1
for f in /mock_910b/vllm_src/vllm/_version.py /mock_910b/vllm_src/vllm/version.py; do
  [ -f "$f" ] && grep -m1 "__version__ *=" "$f" | grep -oE "[0-9]+\.[0-9]+\.[0-9]+" && break
done
EOS
}

# 确保目标版本快照在 <SNAP_ROOT>/<ver>/（v023 已有；v030 需从本机上传）
# 判定快照就绪（有 .snap_done 且两目录 md5 清单非空）。
#   ★必须走 run_script 上传：`rdk bash -lc "[ ... ]"` 会被外层 ssh 拆词，
#     致 `[: missing ]` ⟹ 守卫恒假、每次都重解包（曾实测）。
snap_ready() {
    local snap_dir="$1"
    local tmp="/tmp/snap_ready.$$.sh"
    # ★此处**不用** heredoc-in-command-substitution（bash 会告警
    #   `command substitution: 1 unterminated here-document`）⟹ 显式写文件再跑。
    cat > "${tmp}" <<'EOS'
set -uo pipefail
D="$1"
# ★就绪 = .snap_done + 两清单非空 + **两目录已解出且非骨架**。
#   曾踩坑：只看 .snap_done+清单 ⟹ 一个"只有 tar+清单、没解出目录"的快照被误判就绪
#   ⟹ do_switch 找不到 vllm_src/ 直接 FAIL。
if [ -f "${D}/.snap_done" ] \
   && [ -s "${D}/md5_vllm_src.txt" ] && [ -s "${D}/md5_vllm_ascend_src.txt" ] \
   && [ -d "${D}/vllm_src" ] && [ -d "${D}/vllm_ascend_src" ] \
   && [ "$(find "${D}/vllm_src" -type f ! -name '*.pyc' 2>/dev/null | wc -l)" -ge 100 ] \
   && [ "$(find "${D}/vllm_ascend_src" -type f ! -name '*.pyc' 2>/dev/null | wc -l)" -ge 100 ]; then
  echo yes
else
  echo no
fi
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:${HOST_MOCK}/snap_ready.sh" || { rm -f "${tmp}"; echo no; return; }
    rm -f "${tmp}"
    [ "$(rdk bash /mock_910b/snap_ready.sh "${snap_dir}" 2>/dev/null | tail -n1)" = "yes" ]
}

ensure_snap() {
    local ver="$1"
    local snap_dir="${SNAP_ROOT}/${ver}"
    # 已在？直接返回
    if snap_ready "${snap_dir}"; then
        log "快照 ${snap_dir} 已就绪"
        return 0
    fi
    case "${ver}" in
      v023)
        # 容器内既有 v0.23 部署快照 ⟹ 解包进统一快照仓（清单重算为统一格式）
        log "从既有 v0.23 部署快照解包 -> ${snap_dir}"
        run_script ensure_v023 "${SNAP_v023}" "${snap_dir}" <<'EOS'
set -uo pipefail
SRC="$1"; DEST="$2"
mkdir -p "${DEST}"
cd "${DEST}"
tar xzf "${SRC}/vllm_src.tgz"
tar xzf "${SRC}/vllm_ascend_src.tgz"
cd "${DEST}"
for d in vllm_src vllm_ascend_src; do
  find "${d}" -type f ! -name '*.pyc' -exec md5sum {} \; 2>/dev/null | sort -k2 > "${DEST}/md5_${d}.txt"
done
touch "${DEST}/.snap_done"
echo "[ensure] v023 解包完成 -> ${DEST}"
EOS
        ;;
      v030)
        log "上传本机 v0.30 快照 -> 容器 ${snap_dir}"
        [ -f "${LOCAL_V030_VLLM}" ]   || die "缺本机 v0.30 tar：${LOCAL_V030_VLLM}"
        [ -f "${LOCAL_V030_ASCEND}" ] || die "缺本机 v0.30 tar：${LOCAL_V030_ASCEND}"
        # 先把 tar 传到容器可见位
        scp -q -P "${SSH_PORT}" "${LOCAL_V030_VLLM}"   "${SSH_HOST}:${HOST_MOCK}/_v030_vllm.tgz"   || die "上传 v030 vllm tar 失败"
        scp -q -P "${SSH_PORT}" "${LOCAL_V030_ASCEND}" "${SSH_HOST}:${HOST_MOCK}/_v030_ascend.tgz" || die "上传 v030 ascend tar 失败"
        run_script ensure_v030 "${snap_dir}" <<'EOS'
set -uo pipefail
DEST="$1"
mkdir -p "${DEST}"
cd "${DEST}"
tar xzf /mock_910b/_v030_vllm.tgz
tar xzf /mock_910b/_v030_ascend.tgz
# 规整目录名（DEFENSIVE）：完整源 tar 顶层已是 `vllm_src/` + `vllm_ascend_src/`（正确）。
#   若拿到 partial diff tar（顶层 `vllm_ascend/`）则改名对齐 start_common.sh:28 PYTHONPATH。
if [ -d "${DEST}/vllm_ascend" ] && [ ! -d "${DEST}/vllm_ascend_src" ]; then
  mv "${DEST}/vllm_ascend" "${DEST}/vllm_ascend_src"
fi
for d in vllm_src vllm_ascend_src; do
  if [ ! -d "${DEST}/${d}" ]; then
    cand=$(find "${DEST}" -maxdepth 2 -type d -name "${d}" | head -1)
    [ -n "${cand}" ] && mv "${cand}" "${DEST}/${d}"
  fi
done
# ★前置断言：两目录必须存在且**非骨架**（防"partial tar 装成残缺目录"再次静默通过）
[ -d "${DEST}/vllm_src" ]        || { echo "[ensure][FAIL] 缺 ${DEST}/vllm_src"; exit 1; }
[ -d "${DEST}/vllm_ascend_src" ] || { echo "[ensure][FAIL] 缺 ${DEST}/vllm_ascend_src"; exit 1; }
n_v=$(find "${DEST}/vllm_src"        -type f ! -name '*.pyc' 2>/dev/null | wc -l)
n_a=$(find "${DEST}/vllm_ascend_src" -type f ! -name '*.pyc' 2>/dev/null | wc -l)
echo "[ensure] 文件数：vllm_src=${n_v} / vllm_ascend_src=${n_a}"
if [ "${n_v}" -lt 100 ] || [ "${n_a}" -lt 100 ]; then
  echo "[ensure][FAIL] 目录疑似残缺（vllm_src=${n_v} / vllm_ascend_src=${n_a}）—— tar 可能不是完整源"
  exit 1
fi
cd "${DEST}"
for d in vllm_src vllm_ascend_src; do
  find "${d}" -type f ! -name '*.pyc' -exec md5sum {} \; 2>/dev/null | sort -k2 > "${DEST}/md5_${d}.txt"
done
touch "${DEST}/.snap_done"
echo "[ensure] v030 就绪 -> ${DEST}"
EOS
        ;;
      *)
        die "未知版本 ${ver}（未定义 SNAP_${ver} 且无上传规则）"
        ;;
    esac
}

# ===== 构建产物版本化（★2026-10-13 新增）=====
# 为什么：`libvllm_ascend_C.so` 由源码 `vllm_ascend_src/csrc/torch_binding.cpp` **派生**
#   （`gen_dual_key_bridge.py` 提取 op 清单 ⟹ `dual_key_bridge.cpp` ⟹ 编译）。
#   ⟹ **.so 与源码基线强绑定**：v0.23 版 so 含 `npu_vllm_quant_lightning_indexer_metadata`
#      而无 v0.30 的 `npu_rms_norm_cast`，反之亦然。
#   ⟹ **切基线必须联动切 .so**，否则新基线跑起来会报
#      `'_OpNamespace' '_C_ascend' object has no attribute '<op>'`（实测两版各缺一个）。
# 产物存放约定：`${SNAP_ROOT}/<ver>/build_artifacts/`（含 `libvllm_ascend_C.so` + `dual_key_bridge.cpp`）。
C_META_REL="mock_packages/vllm_ascend_C_meta"
ART_FILES="libvllm_ascend_C.so dual_key_bridge.cpp"

# 把当前产物存档进 <ver> 快照的 build_artifacts/（幂等：已存在且非空则跳过）
save_artifacts() {
    local ver="$1"
    run_script save_artifacts "${SNAP_ROOT}/${ver}" "${MOCK_ROOT}" "${C_META_REL}" ${ART_FILES} <<'EOS'
set -uo pipefail
SNAP="$1"; MOCK="$2"; REL="$3"; shift 3
DEST="${SNAP}/build_artifacts"
mkdir -p "${DEST}"
for f in "$@"; do
  src="${MOCK}/${REL}/${f}"
  [ -f "${src}" ] || { echo "[art] 缺 ${REL}/${f} ⟹ 跳过"; continue; }
  if [ -s "${DEST}/${f}" ]; then echo "[art] ${f} 已存档，跳过"; continue; fi
  cp -a "${src}" "${DEST}/${f}"
  echo "[art] 存档 ${f}（$(stat -c %s "${DEST}/${f}") 字节）"
done
EOS
}

# 从 <ver> 快照的 build_artifacts/ 恢复产物到当前产物目录
restore_artifacts() {
    local ver="$1"
    run_script restore_artifacts "${SNAP_ROOT}/${ver}" "${MOCK_ROOT}" "${C_META_REL}" ${ART_FILES} <<'EOS'
set -uo pipefail
SNAP="$1"; MOCK="$2"; REL="$3"; shift 3
SRC="${SNAP}/build_artifacts"
rc=0
for f in "$@"; do
  if [ ! -s "${SRC}/${f}" ]; then echo "[art] 无 ${f} 存档 ⟹ NA（该版构建产物未归档）"; continue; fi
  cp -a "${SRC}/${f}" "${MOCK}/${REL}/${f}"
  echo "[art] 恢复 ${f}（$(stat -c %s "${MOCK}/${REL}/${f}") 字节）"
done
exit $rc
EOS
}

# 切到指定版本
cmd_switch() {
    local target="$1"
    echo "${VERSIONS}" | grep -qw "${target}" || die "未登记版本 '${target}'（可选：${VERSIONS}）"

    # 1) 先把当前基线纳管（幂等）——只有能探到当前版本号才纳管
    local cur; cur="$(probe_cur_ver)"
    local cur_tag_args=""
    if [ -n "${cur}" ]; then
        local cur_tag="v$(echo "${cur}" | tr -d '.' | cut -c1-3)"   # 0.23 -> v023
        log "当前基线版本 = ${cur}（标签 ${cur_tag}）"
        if [ -z "$(echo "${VERSIONS}" | tr ' ' '\n' | grep -x "${cur_tag}")" ]; then
            log "当前版本 ${cur_tag} 不在登记清单 ⟹ 仍纳管为 ${cur_tag}（便于回退）"
            VERSIONS="${VERSIONS} ${cur_tag}"
        fi
        cmd_snapshot "${cur_tag}"
        # ★联动：把**当前版本的构建产物**存档（切走前，避免丢失）
        log "存档当前构建产物（${cur_tag}）"
        save_artifacts "${cur_tag}"
        cur_tag_args="${cur_tag}"
    else
        log "★无法探到当前版本（源码目录可能已被清空）⟹ 跳过纳管 + 构建产物存档"
    fi

    # 2) 确保目标快照就绪
    ensure_snap "${target}"

    # 3) 切换：rm -rf 目标两目录，从快照复制
    log "切换基线 -> ${target}"
    run_script do_switch "${SNAP_ROOT}/${target}" "${MOCK_ROOT}" "${target}" <<'EOS'
set -uo pipefail
SNAP="$1"; MOCK="$2"; TARGET="$3"
[ -d "${SNAP}/vllm_src" ]        || { echo "[switch][FAIL] 缺 ${SNAP}/vllm_src"; exit 1; }
[ -d "${SNAP}/vllm_ascend_src" ] || { echo "[switch][FAIL] 缺 ${SNAP}/vllm_ascend_src"; exit 1; }
rm -rf "${MOCK}/vllm_src" "${MOCK}/vllm_ascend_src"
cp -a "${SNAP}/vllm_src"        "${MOCK}/vllm_src"
cp -a "${SNAP}/vllm_ascend_src" "${MOCK}/vllm_ascend_src"
printf '%s\n' "${TARGET}" > "${MOCK}/.mock_src_version"
echo "[switch] 复制完成"
echo "[switch] 现基线版本探测："
f="${MOCK}/vllm_src/vllm/_version.py"
if [ -f "$f" ]; then grep -m1 "__version__ *=" "$f" | grep -oE "[0-9]+\.[0-9]+\.[0-9]+"; else echo "(缺 _version.py)"; fi
EOS

    # 4) 核对 md5（比对快照自带清单；缺清单则跳过并记 NA）
    #    ★两侧清单路径前缀不同（快照可能绝对路径 / 重算相对 `vllm_src/...`）⟹ 归一化：
    #    `norm` 剥掉 `<dir>/` 及其之前的一切，只留 "<md5> <rel>"，两侧同规即可比。
    log "核对 md5（${target} 快照自带清单）"
    run_script check_md5 "${SNAP_ROOT}/${target}" "${MOCK_ROOT}" <<'EOS'
set -uo pipefail
SNAP="$1"; MOCK="$2"
# 归一化：md5sum 行 -> "<md5> <相对后缀>"（剥掉 dir 名及之前的所有路径）
# 参数：ARG1=dir名  ARG2=md5sum 输出文件
norm() {
  sed -E "s#^([0-9a-f]{32})[[:space:]]+.*/${1}/#\\1 #" "$2" | sort -k2
}
rc=0
for d in vllm_src vllm_ascend_src; do
  list="${SNAP}/md5_${d}.txt"
  if [ ! -s "$list" ]; then echo "[md5] ${d} 无清单 ⟹ 跳过（NA）"; continue; fi
  ( cd "${MOCK}" && find "${d}" -type f ! -name '*.pyc' -exec md5sum {} \; 2>/dev/null ) > "/tmp/cur_raw_${d}.txt"
  norm "${d}" "${list}"                 > "/tmp/exp_norm_${d}.txt"
  norm "${d}" "/tmp/cur_raw_${d}.txt"   > "/tmp/cur_norm_${d}.txt"
  expn=$(wc -l < "/tmp/exp_norm_${d}.txt")
  curn=$(wc -l < "/tmp/cur_norm_${d}.txt")
  if diff -q "/tmp/exp_norm_${d}.txt" "/tmp/cur_norm_${d}.txt" >/dev/null 2>&1; then
     echo "[md5] ${d}: OK（${curn} 文件全一致）"
  else
     echo "[md5][FAIL] ${d}: 与快照清单**不一致**（清单 ${expn} / 实况 ${curn}）"
     diff "/tmp/exp_norm_${d}.txt" "/tmp/cur_norm_${d}.txt" | head -20
     rc=1
  fi
done
exit $rc
EOS
    local mrc=$?
    [ "${mrc}" -eq 0 ] || die "md5 核对失败（${target}）—— 切换结果不可信"

    # 5) ★联动：恢复**目标版本的构建产物**（.so / dual_key_bridge.cpp）
    #    为什么：.so 由源码 cpp 派生，与版本强绑定；不换 ⟹ 缺 op 报 AttributeError。
    log "恢复目标版本构建产物（${target}）"
    restore_artifacts "${target}"

    log "★ 切换成功：当前基线 = ${target}（版本戳 ${STAMP_FILE}；构建产物已联动）"
}

# ===== 入口 =====
case "${1:-}" in
    --list)     cmd_list ;;
    --snapshot) cmd_snapshot "${2:-unknown}" ;;
    ""|-h|--help)
        sed -n '2,40p' "$0"; exit 0 ;;
    *)
        cmd_switch "$1" ;;
esac
