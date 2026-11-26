#!/bin/bash
# C-C2（#448）：形态×覆盖×哨兵 一键驱动器。
#
# 一条命令对每个形态：
#   1) 容器后台跑 cov_run_profile_glm.sh production（RUN_SENTINEL=1）→ E2E + coverage + C1 哨兵门
#   2) runner 把产物复制进 bind-mount 暂存区 _c2_stage/<tag>/（容器 /mock_910b = 宿主 /home/mock_910b）
#      并写 run.done 标记（驱动轮询，避免 ssh docker exec 前台偶发挂起）
#   3) 宿主从 /home/mock_910b/_c2_stage/<tag>/ 拉回 cov.json / sentinel.log / sentinel_rc.txt / stdout.log / rc.txt
#   4) 本机独立复核 check_sentinel.py（不信任容器单边结果）
#   5) 汇总表：形态 → E2E RC / 哨兵 PASS/NA → 整体判定
#
# 用法（宿主侧）：bash scripts/run_c2_sentinel_gate.sh [--mtp] [--dry-run] [--keep]
#   --mtp   追加 MTP 投机形态（D 侧 mtp，复现 UP-010）
#   --keep  保留容器 tmpdir（取证）
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH_PORT="${SSH_PORT:-19922}"
SSH_HOST="${SSH_HOST:-root@127.0.0.1}"
CONTAINER="${CONTAINER:-mock-dsv4-mvp}"
BASE_VER="${BASE_VER:-v023}"
CONTAINER_COV="/tmp/v023_glm_cov/production"
STAGE_ROOT_HOST="/home/mock_910b/_c2_stage"
LOCAL_OUT="${HERE}/../_c2_results"
# C1 哨兵清单（本机）
SENTINEL_TSV="${HERE}/sentinel_lines.tsv"

log() { echo "[C2] $*"; }
die() { echo "[C2][FAIL] $*" >&2; exit 1; }

install_runner() {
    local tmp="/tmp/_c2_run_one.$$.sh"
    cat > "${tmp}" <<'EOS'
set -uo pipefail
TAG="${1:?tag}"; ENVS="${2:-}"
# ★2026-10-22 同 B4 第四坑：ssh 远端 shell 剥单引号 + source 剥双引号 ⟹ JSON env 值变非法；
#   修法 = source 前用 python repr 把含引号值单引号重包（纯 stdlib，干净解释器）。
ENVF="/tmp/mock_env.$$"
printf '%s\n' "${ENVS}" | sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/\n\1/g' \
  | python3 -c '
import sys
for line in sys.stdin:
    line = line.rstrip("\n")
    if "=" not in line:
        continue
    k, _, v = line.partition("=")
    if v == "" or any(c in v for c in (" ", "\t", chr(34), chr(39))):
        print(k + "=" + repr(v))
    else:
        print(k + "=" + v)
' > "${ENVF}"
bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true
cd /mock_910b || exit 99
set -a; source "${ENVF}"; set +a; rm -f "${ENVF}"
export RUN_SENTINEL=1
bash scripts/cov_run_profile_glm.sh production > "/tmp/c2_${TAG}.out" 2>&1
echo $? > "/tmp/c2_${TAG}.rc"
# ★2026-10-22 第二驱动坑修复：cov 产物在"容器的 /tmp"，宿主 scp /tmp 读不到（bind mount 只覆盖 /mock_910b）；
#   正解 = runner 把产物复制进 bind-mount（容器 /mock_910b = 宿主 /home/mock_910b）暂存区 + 写 run.done，
#   驱动从宿主 /home/mock_910b/_c2_stage/<TAG>/ 拉回，并按 run.done 判定终态（防 ssh 前台挂起）。
STAGE="/mock_910b/_c2_stage/${TAG}"
mkdir -p "${STAGE}"
cp -r /tmp/v023_glm_cov/production/* "${STAGE}/" 2>/dev/null || true
cp "/tmp/c2_${TAG}.out" "/tmp/c2_${TAG}.rc" "${STAGE}/" 2>/dev/null || true
echo "DONE $(date +%H:%M:%S)" > "${STAGE}/run.done"
EOS
    scp -q -P "${SSH_PORT}" "${tmp}" "${SSH_HOST}:/home/mock_910b/_c2_run_one.sh" || die "上传 runner 失败"
    rm -f "${tmp}"
}

run_form() {
    local tag="$1" envs="$2"
    local stage_host="${STAGE_ROOT_HOST}/${tag}"
    mkdir -p "${LOCAL_OUT}/${tag}"
    log "→ ${tag}：容器 cov_run_profile_glm.sh production + RUN_SENTINEL=1"${envs:+"  env=[${envs}]"}

    # 清历史暂存区，docker exec -d 后台启动 runner（立即返回，防 ssh 前台挂起）
    ssh -p "${SSH_PORT}" "${SSH_HOST}" rm -rf "${stage_host}" >/dev/null 2>&1 || true
    ssh -p "${SSH_PORT}" "${SSH_HOST}" docker exec -d "${CONTAINER}" \
        bash /mock_910b/_c2_run_one.sh "${tag}" "${envs}" || die "启动 runner 失败"

    # 宿主轮询 run.done（脚本内 sleep 循环，非工具层阻塞）
    local waited=0
    while ! ssh -p "${SSH_PORT}" "${SSH_HOST}" test -f "${stage_host}/run.done" >/dev/null 2>&1; do
        sleep 60
        waited=$((waited+60))
        if [ "${waited}" -ge 10800 ]; then log "⚠ ${tag} 超时(3h)未见 run.done"; break; fi
    done
    log "← ${tag} run.done 出现（wait≈${waited}s）"

    # 从宿主暂存区拉回（cov/sentinel/stdout/rc/cov_branch + run.out/run.rc）
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/cov.json"          "${LOCAL_OUT}/${tag}/cov.json"       || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/sentinel.log"      "${LOCAL_OUT}/${tag}/sentinel.log"   || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/sentinel_rc.txt"   "${LOCAL_OUT}/${tag}/sentinel_rc.txt" || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/stdout.log"        "${LOCAL_OUT}/${tag}/stdout.log"     || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/rc.txt"            "${LOCAL_OUT}/${tag}/rc.txt"         || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/cov_branch.tsv"    "${LOCAL_OUT}/${tag}/cov_branch.tsv" || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/c2_${tag}.out"     "${LOCAL_OUT}/${tag}/run.out" || true
    scp -q -P "${SSH_PORT}" "${SSH_HOST}:${stage_host}/c2_${tag}.rc"      "${LOCAL_OUT}/${tag}/run.rc"  || true

    local erc src sr
    erc="$(cat "${LOCAL_OUT}/${tag}/rc.txt" 2>/dev/null | tail -1)"; erc="${erc#RC=}"
    src="$(cat "${LOCAL_OUT}/${tag}/sentinel_rc.txt" 2>/dev/null | tail -1)"; src="${src#SENT_RC=}"
    [ -n "${src}" ] || src="?"
    sr="$(cat "${LOCAL_OUT}/${tag}/run.rc" 2>/dev/null | tail -1)"
    [ -n "${sr}" ] || sr="?"
    log "← ${tag} E2E_RC=${erc:-?} sentinel_RC=${src} run_RC=${sr}"

    # 本机独立复核哨兵（喂容器 cov.json，本机 REPO 源码相对）
    if [ -f "${LOCAL_OUT}/${tag}/cov.json" ]; then
        python3 "${HERE}/check_sentinel.py" --cov "${LOCAL_OUT}/${tag}/cov.json" \
            --sentinel "${SENTINEL_TSV}" 2>&1 | tail -6
    else
        log "⚠ ${tag} cov.json 未拉回，跳过本机复核"
    fi
}

# ---- 主流程 ----
DRY=0; MTP=0; KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        --mtp)     MTP=1; shift ;;
        --keep)    KEEP=1; shift ;;
        *) die "未知参数 $1" ;;
    esac
done

install_runner
mkdir -p "${LOCAL_OUT}"

if [ "${DRY}" = "1" ]; then
    log "计划：production 形态（cov_run_profile_glm.sh production + RUN_SENTINEL=1）"
    [ "${MTP}" = "1" ] && log "        + mtp 形态（MOCK_SPEC_CONF_D=mtp，复现 UP-010）"
    exit 0
fi

FORM_PRODUCTION=","
[ "${KEEP}" = "1" ] && FORM_PRODUCTION="${FORM_PRODUCTION}MOCK_E2E_KEEP_TMPDIR=1"
FAILED=0
run_form production "${FORM_PRODUCTION#,}" || FAILED=1
if [ "${MTP}" = "1" ]; then
    # B4-05 同构：method="mtp"（v0.23 GLM 投机 method；deepseek_mtp 会自动转 mtp），D 侧 num=2
    run_form mtp 'MOCK_SPEC_CONF_D={"num_speculative_tokens":2,"method":"mtp"}' || FAILED=1
fi
log "完成：本地结果 ${LOCAL_OUT}"
exit "${FAILED}"
