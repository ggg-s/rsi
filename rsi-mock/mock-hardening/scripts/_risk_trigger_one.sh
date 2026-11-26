#!/bin/bash
# _risk_trigger_one.sh — 容器侧单桶风险 runner（E2E 分层验证，阶段1，#457）
#
# 用法（容器内）：bash /mock_910b/scripts/_risk_trigger_one.sh <bucket>
#
# 职责：
#   1. 从 /mock_910b/_c48smg_artifacts/risk/risk_registry.tsv 读该 bucket 的所有行
#      （registry 经 199 宿主 /home/mock_910b bind mount 进容器 /mock_910b，天然同源）；
#   2. 组装引擎配置：trigger_profile（桶内须一致）+ EXTRA_ENVS（各行 trigger_envs 的并集，换行分隔），
#      RISK_RUN_TAG=bucket 隔离 RUN_DIR；
#   3. 因 cov_run_profile_glm.sh 默认 GLM-C48-SMG 形态，DSV4 系桶（plain-cr2/layerwise）在此 preset
#      MODEL_PATH/MOCK_SERVED_MODEL_NAME/MOCK_REQ_MODEL 为 dsv4（预设优先，不覆盖则保持 GLM）；
#   4. 调 bash cov_run_profile_glm.sh <profile>（覆写全链已随 #457 支持 preset/EXTRA_ENVS/RISK_RUN_TAG）；
#   5. 把 RUN_DIR 内 cov.json/cov_branch.tsv/sentinel/rc/stdout + ${TMPDIR_E2E} 账本
#      复制进 bind-mount 暂存区 /mock_910b/_c48smg_artifacts/risk/runs/<bucket>/；
#   6. 写 run.done（含 RC/覆盖合计/桶内行），供宿主轮询。
#
# 引擎复用：一个 bucket = 一次引擎启动；桶内多行共享同一份覆盖/账本（风险锚点逐行在 risk_match 判定）。
#   "一次启动测尽同配置所有风险" 即此语义。请求形态差异（REPEAT/标记/长度）在 trigger_profile 内由 profile env 差异承担。
set -u
BUCKET="${1:?usage: _risk_trigger_one.sh <bucket>}"
MOCK_ROOT=/mock_910b
REG="${MOCK_ROOT}/_c48smg_artifacts/risk/risk_registry.tsv"
STAGE="${MOCK_ROOT}/_c48smg_artifacts/risk/runs/${BUCKET}"
TMP="/tmp/risk_${BUCKET}"
mkdir -p "${TMP}" "${STAGE}"
echo "[risk ${BUCKET}] START $(date +%H:%M:%S)"

if [ ! -f "${REG}" ]; then
  echo "[risk ${BUCKET}] FAIL registry 缺失 ${REG}"; echo "FAIL registry missing" > "${STAGE}/run.done"; exit 1
fi

# ---- 按桶抽行（python 解析，避免 JSON 引号/逗号 shell 转义）----
python3 - "$BUCKET" "$REG" "$TMP" <<'PYEOF'
import sys, json
bucket, reg, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
profiles = set()
envs = []
with open(reg, encoding="utf-8") as f:
    header = None
    for line in f:
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if header is None:
            header = cols
            continue
        d = {h: (cols[i] if i < len(cols) else "") for i, h in enumerate(header)}
        if d.get("bucket") == bucket:
            rows.append(d)
            profiles.add(d.get("trigger_profile") or "")
            # ★值内可含逗号（MOCK_SPEC_CONF_D={"num_speculative_tokens":2,"method":"mtp"}）
            #   ⟹ 只在「逗号后跟 KEY=」处切分，防把 JSON 值炸开成残缺 env（曾致 D 侧 spec config 解析崩）
            for kv in __import__("re").split(r",(?=[A-Za-z_][A-Za-z0-9_]*=)", (d.get("trigger_envs") or "")):
                kv = kv.strip()
                if "=" in kv:
                    envs.append(kv)
# 去重保序 env
seen = set(); uni = []
for kv in envs:
    if kv not in seen:
        seen.add(kv); uni.append(kv)
profiles.discard("")
with open(f"{tmp}/rows.txt", "w") as f:
    f.write("\n".join(r.get("upi", "") for r in rows))
with open(f"{tmp}/envs.txt", "w") as f:
    f.write("\n".join(uni))
with open(f"{tmp}/profile.txt", "w") as f:
    f.write(sorted(profiles)[0] if profiles else "regress")
print(f"[risk {bucket}] rows={len(rows)} profiles={sorted(profiles)} envs={len(uni)}")
PYEOF
NROWS=$(wc -l < "${TMP}/rows.txt")
PROFILE=$(cat "${TMP}/profile.txt")
export RISK_RUN_TAG="${BUCKET}"
export RUN_SENTINEL=1
# ★保留本次 E2E TMPDIR：cov 驱动内部 e2e_acceptance 的 cleanup EXIT trap 默认删除 TMPDIR，
#   之前 ledgers 拷贝抓到的是历史残留（张冠李戴）⟹ 显式 KEEP，拷贝完再清
export MOCK_E2E_KEEP_TMPDIR=1
export MOCK_PROFILE_REQ_COUNT="${NROWS:-1}"
# 换行分隔 EXTRA_ENVS（cov 驱动读取）；空文件不 export 避免空值
if [ -s "${TMP}/envs.txt" ]; then
  export EXTRA_ENVS
  EXTRA_ENVS=$(cat "${TMP}/envs.txt")
fi
# DSV4 系桶 preset（预设优先，cov 驱动默认 GLM-C48-SMG 全量形态）
# ★2026-10-23 修复1：DSV4 假权重在 fake_weights/dsv4-w8a8/（此前写成 fake_weights
#   缺一级子目录 ⟹ ModelConfig「无 config.json」⟹ P/D 启动即崩 ⟹ :2604/:1339 假阴性）
# ★2026-10-23 修复2：cov 驱动默认 PP4 + 78 层切法（GLM-C48-SMG），叠加 DSV4 43 层假权重
#   ⟹ 层数不匹配 Engine core 崩 ⟹ 锚点仍未到；UP-002/003 是 connector 变体触发（与 PP 无关）
#   ⟹ 拉平为 PP1 纯 DSV4 最小形态（MOCK_PP_SIZE=0）
case "${BUCKET}" in
  plain-cr2|layerwise)
    export MODEL_PATH="${MODEL_PATH:-/mock_910b/fake_weights/dsv4-w8a8}"
    export MOCK_SERVED_MODEL_NAME="${MOCK_SERVED_MODEL_NAME:-dsv4}"
    export MOCK_REQ_MODEL="${MOCK_REQ_MODEL:-dsv4}"
    export MOCK_PP_SIZE="${MOCK_PP_SIZE:-0}"
    export MOCK_PP_LAYER_PARTITION="${MOCK_PP_LAYER_PARTITION:-}"
    export MOCK_PP_NUM_LAYERS="${MOCK_PP_NUM_LAYERS:-43}"
    ;;
esac

echo "[risk ${BUCKET}] profile=${PROFILE} nrows=${NROWS} → cov_run_profile_glm.sh"
bash "${MOCK_ROOT}/scripts/cov_run_profile_glm.sh" "${PROFILE}" > "${TMP}/cov_stdout.log" 2>&1
RC=$?
echo "[risk ${BUCKET}] cov exit=${RC}"

RUN_DIR="/tmp/v023_glm_cov/${BUCKET}"
{
  echo "RC=${RC}"
  echo "bucket=${BUCKET}"
  echo "profile=${PROFILE}"
  echo "rows=$(cat "${TMP}/rows.txt" | tr '\n' ',' | sed 's/,$//')"
} > "${STAGE}/summary.txt"

# ---- 复制覆盖/哨兵/账本产物到 bind-mount 暂存区（宿主同路径可读）----
for f in cov.json cov_branch.tsv sentinel.log sentinel_rc.txt rc.txt stdout.log; do
  [ -f "${RUN_DIR}/${f}" ] && cp -f "${RUN_DIR}/${f}" "${STAGE}/${f}" 2>/dev/null
done
# 账本（${TMPDIR_E2E} 在 /tmp/mock_e2e.*；KEEP=1 下本次目录保留到拷贝完成）
# ★只拷「本次」tmpdir（cov_stdout 里 e2e_acceptance `[保留 tmpdir]` 那行即本次），
#   不再 head -3 抓历史残留（曾张冠李戴：把前轮 production 的 p/d.log 当成本桶证据）。
mkdir -p "${STAGE}/ledgers"
# ★e2e_acceptance 的 `[保留 tmpdir]` 行随 cov 驱动 stdout 被 redirect 进 RUN_DIR/stdout.log，
#   不在本脚本自己的 cov_stdout.log（那只收 cov 驱动 echo）⟹ 从 RUN_DIR/stdout.log 定位本次 TMPDIR
THIS_TMP="$(grep -oE '/tmp/mock_e2e\.[^ ]+' "${RUN_DIR}/stdout.log" 2>/dev/null | tail -1 || true)"
if [ -n "${THIS_TMP:-}" ] && [ -d "${THIS_TMP}" ]; then
  cp -f "${THIS_TMP}"/.*.jsonl "${STAGE}/ledgers/" 2>/dev/null
  cp -f "${THIS_TMP}"/*.jsonl "${STAGE}/ledgers/" 2>/dev/null
  cp -f "${THIS_TMP}"/*.log "${STAGE}/ledgers/" 2>/dev/null
  echo "[risk ${BUCKET}] 账本取自本次 TMPDIR=${THIS_TMP}"
else
  echo "[risk ${BUCKET}] 未找到本次 TMPDIR（cov_stdout 无保留行），跳过账本拷贝"
fi
echo "ledger 文件数 = $(ls -1 "${STAGE}/ledgers/" 2>/dev/null | wc -l)"
echo "[risk ${BUCKET}] DONE RC=${RC} $(date +%H:%M:%S)" && echo "DONE RC=${RC}" > "${STAGE}/run.done"
exit 0
