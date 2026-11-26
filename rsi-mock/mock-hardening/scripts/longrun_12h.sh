#!/bin/bash
# 宿主侧驱动器：1:1（P4/D16）C48-SMG + SMG 常驻 + longcode 12h 打流（可续打）。
#
# 用法（本机，直接跑）:
#   bash longrun_12h.sh up                # 拉起 P/D/SMG 常驻（1:1）
#   bash longrun_12h.sh send [sec]        # 打流（默认 12h=43200；smoke=60）；不杀引擎
#   bash longrun_12h.sh send-background   # 打流放后台（回显 job；可用 send-status 看进度）
#   bash longrun_12h.sh status            # 三进程存活 + 打流进度
#   bash longrun_12h.sh stop              # 停打流器（不杀引擎，可再 send 续打）
#   bash longrun_12h.sh down              # 停引擎+SMG（彻底）
#   bash longrun_12h.sh pull              # 把产物拉回本机 _longrun_results/
#
# 关键设计（对齐主人 2026-10-27 意图）:
#   · 引擎/SMG 常驻（nohup + PID 落盘），打完不 teardown ⟹ 随时可测/续打；
#   · 打流按 wall-clock 时长门（12h），崩了如实 FAIL 上报，不自动重启掩盖。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${HERE}")"
SSHOPT="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
SSHPASS_ENV="${SSHPASS:-}"
# ★2026-10-30（[id:d1tiwp]）：199 已配 key 免密 ⟹ SSHPASS 空时直 ssh（BatchMode），否则 sshpass -e
if [ -n "${SSHPASS:-}" ]; then
  SSH="sshpass -e ssh $SSHOPT"
  DEXEC="sshpass -e ssh $SSHOPT root@127.0.0.1 -p 19922 docker exec mock-dsv4-mvp"
else
  SSH="ssh -o BatchMode=yes $SSHOPT"
  DEXEC="ssh -o BatchMode=yes $SSHOPT -p 19922 root@127.0.0.1 docker exec mock-dsv4-mvp"
fi
C_OUT="/mock_910b/_longrun"
L_OUT="${ROOT}/_longrun_results"
mkdir -p "${L_OUT}"

# 1:1 / S3 档位 env（P4 ≈ MOCK_DP_SIZE_P=4；D16 = MOCK_DP_SIZE_D=16）
UP_ENVS="MODEL_PATH=/mock_910b/fake_weights/glm52-w4a8c8,MOCK_KV_CONNECTOR=c48smg,MOCK_PP_SIZE=4,MOCK_PP_LAYER_PARTITION=22,20,20,16,MOCK_TP_SIZE=2,MOCK_FAST_WEIGHT_LOAD=1,MOCK_SERVED_MODEL_NAME=glm-5,MOCK_TOOL_PARSER=glm47,MOCK_REASONING_PARSER=glm45,MOCK_MAX_MODEL_LEN=262144,VLLM_ALLOW_LONG_MAX_MODEL_LEN=1,MOCK_DP_SIZE_P=4,MOCK_DP_SIZE_D=16"
# ★2026-10-30（[id:d1tiwp]）：按 C48-SMG **分侧批深**注入 —— P batched 6144/seqs 256、D batched 256/seqs 128
#   （docs/50-64 §三 真值）。此前未设 ⟹ D 侧落到默认 seqs=2 ⟹ decode 每步 2 token 即"decode 慢"根因（#562）。
UP_ENVS="${UP_ENVS},MOCK_MAX_NUM_BATCHED_TOKENS_P=6144,MOCK_MAX_NUM_SEQS_P=256,MOCK_MAX_NUM_BATCHED_TOKENS_D=256,MOCK_MAX_NUM_SEQS_D=128"

act="${1:-up}"
case "${act}" in
  up)
    # ★#569 KSM（2026-11-03 主人「KSM 由你来负责开启，放在启动脚本中」）：
    #   必须在**宿主**开（容器内 /sys/kernel/mm/ksm 只读），且要在实例启动**前**。
    #   进程侧由 mock 自己的 ksm_hint 打 MADV_MERGEABLE（默认开）。
    #   ★不阻断：开不了只告警，不阻止实例拉起（KSM 是优化，不是功能前提）。
    echo "[longrun] 开启 KSM（宿主）..."
    bash "${HERE}/ksm_up.sh" || echo "[longrun] WARN: KSM 开启失败（实例照常拉起，仅无内存合并收益）"

    echo "[longrun] 拉起 1:1 P/D + SMG ..."
    # ★2026-10-27 实测：① `docker exec env K,V串` 会把整串当 MODEL_PATH 值（env 不拆逗号）
    #   ② `docker exec [CMD] -e` 报 "executable -e not found" ⟹ `-e` 必须放**容器名前**（bench_mock 记
    #   载的同形态）。★值可含逗号（MOCK_PP_LAYER_PARTITION）⟹ 只在「逗号后跟 KEY=」处切。
    up_e=""
    for _tok in $(sed -E 's/,([A-Za-z][A-Za-z0-9_]*=)/ \1/g' <<< "${UP_ENVS}" | tr ' ' '\n'); do
      up_e="${up_e} -e ${_tok}"
    done
    # 拼: <SSH> ... docker exec <各 -e> mock-dsv4-mvp bash ...（SSH 走 key 免密或 sshpass，2026-10-30）
    eval "${SSH} -p 19922 root@127.0.0.1 docker exec ${up_e} mock-dsv4-mvp \
      bash /mock_910b/scripts/_longrun_up.sh \"${C_OUT}\" 1"
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "[longrun] 常驻就绪（入口 :18000）。随时可:  curl http://127.0.0.1:18000/v1/chat/completions -d '...'"
      echo "[longrun] 开始 12h 打流：  bash scripts/longrun_12h.sh send"
    fi
    exit $rc ;;
  send)
    sec="${2:-43200}"
    echo "[longrun] 打流 ${sec}s（引擎常驻不 teardown；崩了如实 FAIL）..."
    $DEXEC bash /mock_910b/scripts/_longrun_send.sh "${C_OUT}" "${sec}"
    exit $? ;;
  send-background)
    sec="${2:-43200}"
    echo "[longrun] 打流 ${sec}s 放后台"
    nohup bash "${BASH_SOURCE[0]}" send "${sec}" > "${L_OUT}/send_bg.log" 2>&1 &
    echo $! > "${L_OUT}/send_bg.pid"
    echo "  PID $(cat "${L_OUT}/send_bg.pid")；进度看： bash scripts/longrun_12h.sh status" ;;
  status)
    echo "==== 容器内 _longrun 状态 ===="
    $DEXEC sh -c "test -f ${C_OUT}/up.summary && cat ${C_OUT}/up.summary || echo '<未拉起>'; echo --; test -f ${C_OUT}/up.ready && echo UP_READY=1 || echo UP_READY=0; echo --; cat ${C_OUT}/send/send_summary.txt 2>/dev/null || echo '<打流未开始/无 summary>'"
    echo "==== 本机后台打流 job ===="
    test -f "${L_OUT}/send_bg.pid" && { echo "  PID $(cat "${L_OUT}/send_bg.pid")"; tail -3 "${L_OUT}/send_bg.log" 2>/dev/null; } || echo "  <无后台打流>" ;;
  stop)
    echo "[longrun] 停打流器（不杀引擎，可再 send 续打）..."
    test -f "${L_OUT}/send_bg.pid" && kill "$(cat "${L_OUT}/send_bg.pid")" 2>/dev/null && rm -f "${L_OUT}/send_bg.pid"
    echo "  已发 TERM（容器内 longcode_client TIMEOUT 后本轮自然结束）" ;;
  down)
    echo "[longrun] 停引擎+SMG（彻底 teardown）..."
    $DEXEC sh -c "for f in ${C_OUT}/p.pid ${C_OUT}/d.pid ${C_OUT}/smg.pid; do test -f \$f && kill -TERM \$(head -1 \$f) 2>/dev/null; done; sleep 3; bash /mock_910b/_glm_cleanup.sh >/dev/null 2>&1 || true"
    echo "  已 teardown" ;;
  pull)
    echo "[longrun] 拉产物 → ${L_OUT}"
    mkdir -p "${L_OUT}"
    $SSH root@127.0.0.1 -p 19922 "tar czf /tmp/_longrun_pull.tgz -C /home/mock_910b _longrun 2>/dev/null; echo ok"
    scp -P 19922 $SSHOPT root@127.0.0.1:/tmp/_longrun_pull.tgz "${L_OUT}/_longrun_pull.tgz" 2>/dev/null && tar xzf "${L_OUT}/_longrun_pull.tgz" -C "${L_OUT}/" 2>/dev/null
    echo "  → ${L_OUT}/_longrun/" ;;
  *)
    echo "用法: $0 {up|send[ sec]|send-background[ sec]|status|stop|down|pull}"; exit 2 ;;
esac
