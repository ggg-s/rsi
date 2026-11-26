#!/bin/bash
# 跨版本 E2E 验收门（层 B）—— 对**所有已登记版本**依次切基线 + 跑全三档 E2E，
# 汇总成**跨版本对比表**。任一层 FAIL ⟹ 整体非零退。
#
# ## 目的（回答主人的核心问题）
#
#   主人（2026-10-13 id:678ksq）："能兼容 2 个版本，未来能有多个版本是最好的。"
#   ⟹ 本脚本把"双版本兼容"从**口头声明**变成**一条命令可复验的证据**：
#     每个版本各自的 E2E 四层判据独立采集（SR19，不跨版本凑 PASS）。
#
# ## 与层 A 的关系
#
#   层 A `ver_switch.sh` 负责"把基线切到某版并核对 md5"；本脚本是**外层循环**，
#   每版：`ver_switch <ver>` → 对每档 E2E → 采集判定。
#   ★**完全复用** `e2e_acceptance.sh`（不重写判据，只做编排 + 对比表）。
#
# ## ★运行位置（关键，曾踩坑）
#
#   - `ver_switch.sh` 是**宿主侧**脚本（内含 ssh+docker，切的是容器内的源码基线）；
#   - `e2e_acceptance.sh` **必须在容器内跑**（它 `source start_common.sh` 吃
#     `/mock_910b/...` 路径 + 容器内 aarch64 假 .so ⟹ 宿主跑必 P/D 秒退：
#     实测 `[FAIL] P 就绪等待中发现自有进程 N 已退出`）。
#   ⟹ 本脚本：宿主切基线 → **上传容器侧 runner** → `ssh docker exec bash runner`
#     → 容器把 E2E 输出写 `/mock_910b/_ver_results/`（= 宿主 `/home/mock_910b/...`）
#     → 宿主读回解析。
#
# ## 默认档位 = 全三档（主人 2026-10-13 裁定）
#
#   regress（四层基础） / offload（换出决策+物理搬运） / production（长 prompt 逼真换出）。
#   ★offload/production 是**跨版本差异的主要暴露面**（v0.23 的假 NA 正藏其中）。
#
# 用法（宿主侧执行）：
#   bash scripts/ver_acceptance.sh                 # 对 VERSIONS 全版跑全三档
#   bash scripts/ver_acceptance.sh v023            # 只跑指定版本
#   PROFILES="regress" bash scripts/ver_acceptance.sh   # 只跑指定档
#   bash scripts/ver_acceptance.sh --dry-run       # 只打印计划，不真跑
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VER_SWITCH="${HERE}/ver_switch.sh"
E2E_NAME="e2e_acceptance.sh"                 # 容器内 /mock_910b/scripts/ 下

# 从 ver_switch.sh 读同一份版本清单（单一数据源，避免两处维护）
VERSIONS="$(grep -E '^VERSIONS=' "${VER_SWITCH}" | head -1 | sed -E 's/^VERSIONS="?([^"]*)"?/\1/')"
[ -n "${VERSIONS}" ] || { echo "[ver_acc][FAIL] 无法从 ${VER_SWITCH} 解析 VERSIONS" >&2; exit 1; }

# 档位（默认全三档；可用 PROFILES 覆盖）
PROFILES="${PROFILES:-regress offload production}"

# 结果归档目录。★三层路径（本脚本**在开发本机**跑，199 是**另一台机**）：
#   - 容器内：`/mock_910b/_ver_results`（E2E 把输出写这里）
#   - 199 宿主：`/home/mock_910b/_ver_results`（= 容器那个路径的 bind mount 源）
#   - 本机：`${HERE}/../_ver_results`（本脚本 scp 拉回来的落地处，供本地解析）
#   ★曾踩坑：把 HOST_OUT 当本机路径 ⟹ `cat` 读不到（文件在 199 上）⟹ 必须 scp 拉回。
CONTAINER_OUT="/mock_910b/_ver_results"
HOST_199_OUT="/home/mock_910b/_ver_results"          # 199 宿主路径（scp 源）
LOCAL_OUT="${HERE}/../_ver_results"                  # 本机落地（scp 目的 + 解析源）

# ssh/docker 目标（与 ver_switch.sh 一致）
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"

DRY_RUN=0
TARGETS="${VERSIONS}"
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,42p' "$0"; exit 0 ;;
        *) TARGETS="$1"; shift ;;   # 指定单版本
    esac
done

log() { echo "[ver_acc] $*"; }
die() { echo "[ver_acc][FAIL] $*" >&2; exit 1; }

rdk() { ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec "${CONTAINER}" "$@"; }

# 上传容器侧**单档 runner**（避免 `ssh docker exec bash -c "多级引号"` ——
#   CLAUDE.md 工具调用纪律：多级引号嵌套会截断工具调用 ⟹ 改"上传脚本 + 短命令"）。
#   契约：`bash /mock_910b/_ver_run_one.sh <profile> <out.txt>`；
#   容器内 cd /mock_910b 跑 e2e，把 stdout 写 <out.txt>、exit code 写 <out.txt>.exit。
install_runner() {
    local tmp="/tmp/_ver_run_one.$$.sh"
    cat > "${tmp}" <<'EOS'
set -uo pipefail
PROF="$1"; OUT="$2"
mkdir -p "$(dirname "${OUT}")"
cd /mock_910b || exit 99
bash scripts/e2e_acceptance.sh --profile "${PROF}" > "${OUT}" 2>&1
echo $? > "${OUT}.exit"
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:/home/mock_910b/_ver_run_one.sh" || die "上传 runner 失败"
    rm -f "${tmp}"
}

# 把 e2e 输出里的 `  <层>  <VERDICT>  <说明>` 判定行解析成 `<层>=<VERDICT>` 列表。
parse_verdicts() {
    # stdin = e2e 原始输出；stdout = 每行 "<层名>|<VERDICT>"
    # ★不用 gawk 的 3 参 match(arr)——系统 awk（mawk/busybox）不支持 ⟹ 纯 POSIX 字段法：
    #   判定行 `  <层名>  <VERDICT>  <说明>`，VERDICT 是**独立 token**，
    #   且层名/说明里不会出现独立单词 PASS/FAIL/NA ⟹ 取**首个等于 PASS|FAIL|NA 的字段**。
    awk '
      /判定汇总（逐项）/ { inblk=1; next }
      inblk && /^====/ { inblk=0 }
      inblk {
        n=split($0, f, /[[:space:]]+/);
        vi=0;
        for (i=1;i<=n;i++) { if (f[i]=="PASS"||f[i]=="FAIL"||f[i]=="NA") { vi=i; break } }
        if (vi>0) {
          layer="";
          for (i=1;i<vi;i++) { if (f[i]!="") { layer = (layer==""?f[i]:layer" "f[i]) } }
          if (layer ~ /^L/) print layer "|" f[vi];
        }
      }
    '
}

# 计数器：文件无匹配时 grep -c 打印 "0" 且 exit 1 ⟹ 不能 `$(grep -c X f || echo 0)`
#   （那样得 "0\n0"）。改用本函数：只在无匹配时补 0。
count_matches() {  # $1=pattern $2=file
    grep -cE "$1" "$2" 2>/dev/null || true
}

# 跑单版单档：切基线（宿主） + 容器内跑 E2E + 读回 + 解析
#   run_one <ver> <profile> ；返回 e2e 的 exit code
run_one() {
    local ver="$1" prof="$2"
    local craw="${CONTAINER_OUT}/${ver}__${prof}.txt"
    local lraw="${LOCAL_OUT}/${ver}__${prof}.txt"
    local lparsed="${LOCAL_OUT}/${ver}__${prof}.verdicts"

    log "→ 切基线 ${ver}"
    bash "${VER_SWITCH}" "${ver}" || die "ver_switch ${ver} 失败（基线未切成功，后续结果不可信）"

    log "→ 容器内跑 E2E 档 ${prof}（容器输出 -> ${craw}）"
    # ★短命令、无引号：上传的 runner 自带 cd/重定向/记录 exit（见 install_runner）
    rdk bash /mock_910b/_ver_run_one.sh "${prof}" "${craw}"
    # ★把结果从 199 宿主拉回本机（本脚本在开发本机跑，199/容器是**另一台机**）
    scp -q -P "${SSH_PORT}" \
        "${SSH_HOST}:${HOST_199_OUT}/${ver}__${prof}.txt"      "${lraw}"      || true
    scp -q -P "${SSH_PORT}" \
        "${SSH_HOST}:${HOST_199_OUT}/${ver}__${prof}.txt.exit" "${lraw}.exit" || true
    local rc
    rc="$(cat "${lraw}.exit" 2>/dev/null | tail -n1)"
    [ -n "${rc}" ] || rc=255

    parse_verdicts < "${lraw}" > "${lparsed}"
    echo "  --- ${ver} / ${prof} (exit=${rc}) ---"
    if [ -s "${lparsed}" ]; then
        sed 's/^/    /' "${lparsed}"
    else
        echo "    (未解析到判定行 ⟹ 见原文 ${lraw})"
        # 打印末尾几行帮助诊断（如 P/D 未就绪）
        tail -6 "${lraw}" 2>/dev/null | sed 's/^/    | /'
    fi
    return "${rc}"
}

# ===== 主流程 =====
log "版本清单：${TARGETS}"
log "档位：${PROFILES}"
log "结果目录（宿主）：${LOCAL_OUT}"

if [ "${DRY_RUN}" -eq 1 ]; then
    echo "==== dry-run 计划 ===="
    for ver in ${TARGETS}; do
        for prof in ${PROFILES}; do
            echo "  ver_switch ${ver}  +  [容器内] e2e_acceptance.sh --profile ${prof}"
        done
    done
    exit 0
fi

# 宿主侧建结果目录（= 容器内同路径的宿主侧）
mkdir -p "${LOCAL_OUT}"

# 上传容器侧单档 runner（每轮一次即可；内容只含 profile/out 契约）
install_runner

SUMMARY_ROWS=()
OVERALL_FAIL=0

for ver in ${TARGETS}; do
    for prof in ${PROFILES}; do
        if run_one "${ver}" "${prof}"; then
            rc=0
        else
            rc=$?
        fi
        nfail=$(count_matches '\|FAIL$' "${LOCAL_OUT}/${ver}__${prof}.verdicts")
        nna=$(count_matches    '\|NA$'   "${LOCAL_OUT}/${ver}__${prof}.verdicts")
        npas=$(count_matches   '\|PASS$' "${LOCAL_OUT}/${ver}__${prof}.verdicts")
        SUMMARY_ROWS+=("${ver}|${prof}|${rc}|${npas}|${nfail}|${nna}")
        if [ "${nfail}" -gt 0 ] || [ "${rc}" -ne 0 ]; then OVERALL_FAIL=1; fi
    done
done

# ===== 汇总跨版本对比表 =====
echo
echo "==================== 跨版本 E2E 对比表 ===================="
printf '  %-6s %-11s %-6s %-6s %-6s %-6s\n' "版本" "档位" "EXIT" "PASS" "FAIL" "NA"
for row in "${SUMMARY_ROWS[@]}"; do
    IFS='|' read -r ver prof rc npas nfail nna <<< "${row}"
    printf '  %-6s %-11s %-6s %-6s %-6s %-6s\n' "${ver}" "${prof}" "${rc}" "${npas}" "${nfail}" "${nna}"
done
echo "=========================================================="
echo "  ★判定口径：FAIL 数 = 0 且 EXIT = 0 才算该版该档通过；"
echo "    NA 是**诚实标记**（SR19），既不等于 PASS 也不等于 FAIL。"

# ===== 收尾：切回默认基线（登记清单首个），不留"跑完停在最后一版"的隐式状态 =====
DEFAULT_VER="$(echo "${VERSIONS}" | awk '{print $1}')"
if [ -n "${DEFAULT_VER}" ] && [ "${DRY_RUN}" -eq 0 ]; then
    log "收尾：切回默认基线 ${DEFAULT_VER}（避免遗留隐式版本状态）"
    bash "${VER_SWITCH}" "${DEFAULT_VER}" >/dev/null 2>&1 || \
        log "★警告：切回 ${DEFAULT_VER} 失败（容器可能停在上次跑的版本，请手工 ver_switch）"
fi

if [ "${OVERALL_FAIL}" -eq 0 ]; then
    log "★ 全部版本 / 全部档位：无 FAIL ⟹ exit 0"
    exit 0
else
    log "★ 存在 FAIL 或非零退 ⟹ exit 1（见上方对比表 + ${LOCAL_OUT}/）"
    exit 1
fi
