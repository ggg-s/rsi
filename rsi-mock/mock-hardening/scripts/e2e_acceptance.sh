#!/bin/bash
# E2E 端到端**验收脚本**（P0-2 / doc42 §8）—— 把 E4-5/E4-6/E4-8 从"手工一次性"变可复跑。
#
# ## 为什么是**独立脚本**而非 pytest（doc42 §8 裁决）
#
#   L2/L4 真推理 E2E 需要起**真三进程**（P + D + proxy），本机（无 vllm 真包、
#   x86_64）跑不了 ⟹ 做成 pytest 必然本机 skip，反而掩盖。故做成**部署验收脚本**，
#   在容器内跑，`exit 0/1` 明确。**不进 pytest 回归**（属部署验收，非单元回归）。
#
# ## 判据（四层，逐项 PASS/FAIL/NA，不得静默计入 PASS —— 对齐 SR19/SR10）
#
#   L1 功能正确    : completion_tokens == max_tokens 且 finish_reason == "length"
#   L2 调用计数(门①): KV 传输笔数 == TP × 请求数（源码静态推导值；分离态独有）
#   L3 契约零违例(门②): mock 校验器零违例（MOCK_VALIDATE=1 时）
#   L4 数据正确性   : KV 真搬的**字节内容**比对（CV1-内容，P0-1 实装）
#
# ## 用法（容器内）
#
#   bash /mock_910b/scripts/e2e_acceptance.sh                 # PD 分离（默认，含 L2/L4）
#   bash /mock_910b/scripts/e2e_acceptance.sh --mode unified   # PD 合一（L2=NA，S8 无 KV 传输）
#   bash /mock_910b/scripts/e2e_acceptance.sh --max-tokens 8 --tp 2
#
# ## ★端到端参数档位（2026-09-24，对齐生产 pd-137；见 docs/50-19 §6 决议版）
#
#   --profile regress  （默认）功能回归   : max-model-len=1024, offload=192GiB, mt=8
#   --profile defect           缺陷复现   : 同上 + mt=64（长输出跨块 ⟹ 预期 500+IndexError）
#   --profile offload          offload 逼换出: offload=2GiB, mt=8, ≥8 连续请求
#   --profile nonspec          非投机声明 : 同 regress，仅多打一行「L5 投机 N/A」
#   --profile chunked_off      chunked-prefill **显式关闭**（--no-enable-chunked-prefill）
#                              ⟹ 覆盖"关闭"的**配置路径**（服务仍起、请求仍正常）。
#                              ★不声称覆盖 scheduler.py:692 的 break（该句在本配置空间**结构性不可达**）
#   --profile production       贴近生产逼换出: max-model-len=**262144**（生产值）+ 超长 prompt
#                              （≫4096 预算 ⟹ 多步 chunked prefill ⟹ eager gate 打开）+ offload=2GiB
#                              ⟹ **长 prompt 自然逼出 offload 换出**（2026-10-13 主人裁定；
#                              v0.30 已结构性消除 UP-001 ⟹ 长 prompt 不再打死引擎，见档 G 注释）
#
#   ★五档 ↔ docs/50-19 §6 档位：regress=A / defect=B / offload=C / nonspec=D / production=G。
#   ★★`defect` 档触发的缺陷与 `max-model-len` **无关**（见 docs/50-16 §2）：
#     触发条件是「序列总长跨 block_size(32) 第二块边界」⟹ 用 `mt=64` 走长输出路径，
#     无需改 max-model-len。★`max-model-len=262144` 延后（真源码自身不自洽，见 50-19 头部）。
#   ★★`offload` 档请求体**必须小**（mt=8）：大 max-tokens 会**先撞 §2 缺陷打死 P**，
#     换出还没逼出来进程已死 ⟹ 纯靠「多请求累积」逼 2GiB 小容量换出。
#
# ## ★默认行为变化声明（2026-09-24，主人裁定对齐生产 pd-137）
#
#   ★**不传 `--profile` 时**，本脚本默认 regress ⟹ CPU offload 容量 = **192GiB**
#     （对齐生产 pd-137），而**不再是** `start_common.sh` 的默认 10GiB。
#   ★这是**有意**的变化（主人指令"参数尽量和实际使用的一致"），不是漂移；
#     若需旧行为（10GiB），显式 `MOCK_CPU_OFFLOAD_BYTES=10737418240 bash e2e_acceptance.sh`。
#   ★其余参数（max-model-len=1024 / max-num-seqs=2）**未变**（仍等于 start_common.sh 的默认值）。
#   ★**2026-10-01 勘误**：`max-num-batched-tokens` 原 256 已于本日**对齐生产 → 4096**
#     （`docs/50-19` §6 第 2 项，非★禁改参数），故**不再**"未变"；已与 `start_common.sh` 同步。
#
# ## 前提
#
#   - 容器内、已 `source start_common.sh` 的环境能力（本脚本自行 source）
#   - 模型目录存在（`MOCK_MODEL_PATH` 或默认 fake_weights/dsv4-w8a8）
#   - ★只清理**本脚本自己起的**进程（不动生产/其它实例）
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# ★两仓布局下的 MOCK_ROOT（2026-11-16）：本脚本在**加严仓**，而 start_common.sh /
#   start_{prefiller,decoder,proxy,unified}.sh 都在**mock 运行时仓**。
#   解析顺序：显式 MOCK_ROOT > MOCK_RUNTIME_ROOT > 同级的 repoA_mock_runtime。
#   ★不能再默认 $(dirname "${HERE}") —— 那会指向加严仓自己。
if [ -z "${MOCK_ROOT:-}" ]; then
    if [ -n "${MOCK_RUNTIME_ROOT:-}" ]; then
        MOCK_ROOT="${MOCK_RUNTIME_ROOT}"
    elif [ -d "$(dirname "${HERE}")/../repoA_mock_runtime/scripts" ]; then
        MOCK_ROOT="$(cd "$(dirname "${HERE}")/../repoA_mock_runtime" && pwd)"
    else
        echo "ERROR: 找不到 mock 运行时仓，请设置 MOCK_ROOT 或 MOCK_RUNTIME_ROOT" >&2
        exit 2
    fi
fi
if [ ! -f "${MOCK_ROOT}/scripts/start_common.sh" ]; then
    echo "ERROR: ${MOCK_ROOT}/scripts/start_common.sh 不存在（MOCK_ROOT 指错了？）" >&2
    exit 2
fi
export MOCK_ROOT
MOCK_SCRIPTS="${MOCK_ROOT}/scripts"

MODE="separated"
# ★哨兵：空串 = 用户未显式 --max-tokens（档位可覆盖）；非空 = 用户显式指定（优先）
MAX_TOKENS=""
TP_SIZE="${MOCK_TP_SIZE:-2}"
# ★端到端档位（2026-09-24）：默认 regress（功能回归）。★非法值在下面 case 里报错。
PROFILE="regress"
DRY_RUN="0"       # 1 = 只打印档位参数映射，不起进程（本机静态校验用）
# 档位 → 请求侧参数（启动侧 env 见下方 `_apply_profile`）
PROFILE_MAX_TOKENS=""       # 空 = 用 --max-tokens 的默认
PROFILE_REQ_COUNT="1"       # 连续请求次数（offload 档 >1 用于逼换出）
# ★★offload 容量与侧别（2026-09-28）：生产 pd-137 的 offload **只在 P 侧**，
#   **D 侧默认不挂** `SimpleCPUOffloadConnector`（是裸 MooncakeHybridConnector）
#   ⟹ `start_decoder.sh` 传侧别 `d`、默认 `MOCK_OFFLOAD_D=0` ⟹ 复现 137 D 形态。
#   ★D 侧容量仍**照常注入**（`MOCK_D_CPU_OFFLOAD_BYTES`）：它只在 offload 真挂时
#     才进 JSON，默认不挂时是个**惰性值**；主人后续验 D 侧 offload 只需
#     `MOCK_OFFLOAD_D=1`（容量即用此值），无需改脚本。
#   ★P 侧容量 = 档位值（对齐 137 的 192GiB）；D 侧恒为小固定值（10GiB 默认）。
export MOCK_OFFLOAD_P="${MOCK_OFFLOAD_P:-1}"
export MOCK_OFFLOAD_D="${MOCK_OFFLOAD_D:-0}"
# ★换出决策模式开关（2026-10-01，逼换出用；不改★禁改参数 `--block-size=32`）：
#   1 = lazy（`_prepare_lazy_store_specs`，free_block_queue 单遍游标，**不依赖调度步数**
#   ⟹ 不受 `max_num_batched_tokens=4096`（一步吞完整序列）影响）；0 = eager（默认，零变化）。
#   透传给 `start_prefiller.sh`（offload 默认只在 P 侧挂）。
export MOCK_OFFLOAD_LAZY="${MOCK_OFFLOAD_LAZY:-0}"
# ★chunked-prefill 开关（2026-09-28）：默认 1 = 显式传 --enable-chunked-prefill
#   （保持 mock 现状；效果等同 vllm 对生成式模型的自动默认）。0 = 显式关（走 break 分支）。
#   ★为什么不是"对齐差异"：137 不传该 flag 时 vllm 自动取 True ⟹ 137 实为**开启**；
#     本开关的目的是让**开/关两条逻辑都被覆盖**，不是"消除差异"（详见 start_common.sh 注释）。
export MOCK_CHUNKED_PREFILL="${MOCK_CHUNKED_PREFILL:-1}"
# ★哨兵（见 `offload_d` 档）：记录"调用方**是否显式**给过 D 侧容量" —— 因为本行会把
#   空值填成默认，之后档位就无法用 `:-` 区分"没给"和"给了默认值"（实测踩到）。
_MOCK_D_CPU_OFFLOAD_PRESET="${MOCK_D_CPU_OFFLOAD_BYTES:+1}"
MOCK_D_CPU_OFFLOAD_BYTES="${MOCK_D_CPU_OFFLOAD_BYTES:-10737418240}"
# ★哨兵（见 `production` 档）：记录"调用方**是否显式**给过 max-model-len" —— 因
#   start_common.sh 会给它填默认 1024，之后档位无法用 `:-` 区分"没给"和"给了默认值"。
_MOCK_MAX_MODEL_LEN_PRESET="${MOCK_MAX_MODEL_LEN:+1}"
# ★`TMPDIR_E2E` 的**创建**下移到 `trap cleanup EXIT` 之后（见文件下部）——
#   为什么（对抗审查抓到的 MINOR）：`mktemp` 若在 trap 注册**之前**，
#   则所有在 trap 之前的 `exit`（非法 --profile / unified 校验 / --dry-run / -h）
#   都会**泄漏**临时目录；下移后统一由 trap 清理，无需逐条自清。
LAUNCH_TIMEOUT="${MOCK_E2E_LAUNCH_TIMEOUT:-900}"   # 起进程最长等待（秒）
READY_POLL="${MOCK_E2E_READY_POLL:-5}"
EXPECT="ok"          # ok=期望正常完成；fail=期望注入导致失败/异常
declare -a INJECTS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; MAX_TOKENS_SET=1; shift 2 ;;
    --tp) TP_SIZE="$2"; shift 2 ;;
    # ★故障注入（P1 / FI-L1~L3）：`--inject MOCK_INJECT_XXX=VAL`，可重复。
    #   ★必须是**真源码会反应**的注入点（见 `50-09` §3-§5 的落位表）。
    --inject) INJECTS+=("$2"); shift 2 ;;
    # ★期望：ok（正常完成）/ fail（注入 ⟹ 请求失败或异常，即"真源码按自己逻辑反应了"）。
    --expect) EXPECT="$2"; shift 2 ;;
    # ★端到端档位（2026-09-24）：regress/defect/offload/nonspec，见文件头用法段。
    --profile) PROFILE="$2"; shift 2 ;;
    # ★dry-run（2026-09-24）：只打印档位→参数映射，**不起进程**（供本机静态校验）。
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done
export MOCK_TP_SIZE="${TP_SIZE}"

# ============================================================================
# ★端到端档位 → 启动 env 映射（2026-09-24；见 docs/50-19 §6）
# ============================================================================
# ★★**必须在 `source start_common.sh` 之前调用**：档位决定的启动 env
#   （MOCK_MAX_MODEL_LEN / MOCK_CPU_OFFLOAD_BYTES / ...）要被子进程 P/D/proxy
#   继承 ⟹ 只有在 source（↓ 约 40 行后）**之前** export 才生效。
#   ★仅设请求侧 max-tokens 不够 —— 那是运行时参数，不影响启动参数。
# ★档位 ↔ docs/50-19 §6：regress=A / defect=B / offload=C / nonspec=D。
_apply_profile() {
  case "${PROFILE}" in
    regress)
      # 档 A 功能回归：贴近生产形态（192GiB offload），mt=8 不跨块（完整跑通）
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"   # 192GiB
      # ★请求数可 env 覆盖（默认 1 ⟹ 零行为变化；2026-10-16 加，供 GLM 多请求用例：
      #   GLM 的 KV 第二通路是 AscendStore（mock 未覆盖）⟹ E2E 用裸 `MooncakeConnectorV1`
      #   （MOCK_KV_CONNECTOR=plain）⟹ **不能**走 offload 档（那会挂 SimpleCPUOffload，
      #   与 plain 互斥 ⟹ L5 判"offload 未启用"FAIL）。但 TC-GLM-8 只需"6 请求过裸
      #   connector 验 L2 门① 笔数"，与 offload 无关 ⟹ 让 regress 档支持多请求即可。
      #   ★同 production 档的 `MOCK_PROFILE_REQ_COUNT` 语义，默认 1 不动既有行为。）
      PROFILE_REQ_COUNT="${MOCK_PROFILE_REQ_COUNT:-1}"
      ;;
    defect)
      # 档 B 缺陷复现：同 regress 启动参数 + mt=64（长输出跨块 ⟹ 预期 500+IndexError）
      # ★触发条件与 max-model-len 无关（docs/50-16 §2）⟹ 不改 max-model-len
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"
      PROFILE_MAX_TOKENS="64"
      PROFILE_REQ_COUNT="1"
      ;;
    offload)
      # 档 C offload 逼换出：小容量 + **够填满 block** 的请求 + 多连续请求
      #
      # ★★★三轮实测后定论（2026-09-30）：**换出的真正触发条件 = 某请求的 KV
      #   填满至少一个 block**（真源码 `vllm/v1/simple_kv_offload/manager.py`
      #   `_prepare_eager_store_specs` 亲读）：
      #     `aligned_tokens = confirmed_tokens // block_size * block_size`
      #     `ready_blocks_g = aligned_tokens // eff_block_size`  （`eff=block_size×compress_ratio`）
      #     `scannable = group_gpu_ids[already_stored_g:ready_blocks_g]`
      #     仅当 `scannable` 非空才 `get_new_blocks` ⟹ `cpu_block_ids` 非空 ⟹
      #     worker `get_finished()` 才 `launch_copy(is_store=True)` ⟹ 才 `swap_blocks_batch`。
      #
      #   ★★★**前三轮全部 NA 的根因（不是容量，是负载太短）**：
      #     mock 默认 `block_size=32`（★禁改，见 `50-19` §2），而前三轮请求
      #     `prompt6 + max_tokens8 = 14 token < 32` ⟹ `ready_blocks_g = 0`
      #     ⟹ `scannable` **恒空** ⟹ **store 永不提交** ⟹ offload 换出**结构性不可达**
      #     （容量无论设多大/多小都一样，前两轮改容量是**改错了变量**）。
      #   ★`compress_ratio` 影响 `eff_block_size`：DSV4 44 组里 `[0]×3`(dense,eff=32) /
      #     `[4]×21`(eff=128) / `[128]×20`(eff=4096)。**只要 dense 组填满 1 块即触发**
      #     ⟹ 最省条件 = 序列总长 ≥ **32 token**。
      #
      #   【★★★第 6 轮定论 —— "安全窗口" [32, 63] token】：
      #     ○ 下限 32：总长 < 32 时 `ready_blocks_g = 0` ⟹ store 永不提交 ⟹ 换出不可达
      #       （前 5 轮全是这个原因，`prompt_tokens` 恒 6）。
      #     ○ 上限 63：总长 ≥ 64（跨**第二块边界**）会踩**真源码已知缺陷**（`50-16` §2）：
      #       **实测第 4/5 轮铁证**（run8 `p.log` / run9 `d.log`）：
      #       `IndexError: index 2 is out of bounds for axis 0 with size 2`
      #       （D 侧 Worker 崩 ⟹ EngineDeadError ⟹ 后续请求 500）。根因 = 压缩组
      #       block table 仅 1 列，而 slot-mapping kernel 的 `virtual_block_size`
      #       未乘 `compress_ratio` ⟹ `pos ≥ 64` 时索引超出第 2 列。**这是真源码自
      #       身不自洽，非 mock 缺陷**（mock 零干预这些量）。
      #       ⟹ 逼换出**不得**跨过 64 —— 必须落在单块内。
      #     ⟹ **取值**：prompt ≈ **24 词**（实测 ≈24~30 token，`/tokenize` 核）+ out 8
      #       ⟹ 总长 ≈ **32~38**，恰在 `[32,63]` 窗口：**填满 1 个 dense block（触发 store）
      #       但不跨第二块（不踩缺陷）**。
      #   ★★**tokenizer 反直觉（第 3/4 轮实测教训）**：DSV4 的 deepseek_v4 tokenizer 对
      #     **重复文本**压缩极强 —— `"mock offload test "×20`（60 词）**只算 20 token**，
      #     自然长句 ≈ **1 token/词**。⟹ **不能用"词数"估 token 数**，必须用
      #     `/tokenize` 端点实测（`curl -X POST .../tokenize -d '{"model":"${REQ_MODEL}","prompt":...}'`）。
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-6466376}"        # ≈6.17 MiB → per_rank 2 blocks
      # ★prompt ≈24 词（落在安全窗口 [32,63]，见档 C 注释）。
      export MOCK_OFFLOAD_LONG_PROMPT="1"
      # ★★★请求序列**每轮换前缀**（2026-09-30）：`--enable-prefix-caching` 下，**同前缀**
      #   `--max-num-seqs=1` 是**串行复用**（前序完成即被新请求命中复用，KV 不新增）
      #   ⟹ 无论请求多少次都**不累积**内存 ⟹ 逼不出换出（旧档 8 个相同 8-token 请求实测正是如此）。
      #   ⟹ 每轮用**不同前缀 token**（`_REQ_MARK_BASE + i`），使各请求各占独立 KV block
      #   ⟹ 内存随请求数**真累加** ⟹ 配小容量可越过换出阈值。
      # ★★★**请求数修正（2026-09-30 第 6 轮）**：长 prompt（122 token）使**每请求占 18 块**，
      #   而 mock P 引擎**每请求耗时曾观测 >40s**（★旧统计 `Avg prompt throughput: 5.8 tokens/s`
      #   已证伪（主人 2026-10-22 裁定）：mock 假算子短路、张量计算无真实 CPU 参与 ⟹ prefill 很快；
      #   结论一律以**实测为准**，勿再引用旧速率数字）
      #   ⟹ 16 请求 ≈ **>10 分钟**且逐条串行（`max-num-seqs=1`）⟹ 会撞连接器
      #   **480s 请求超时**（`mooncake_hybrid_connector.py:194` Force freed expired request）
      #   ⟹ 请求被强释放 ⟹ 末次响应 `completion_tokens=-1` ⟹ L1 FAIL。**这是测试节奏问题，
      #   **非** mock 缺陷**。⟹ 请求数降到 **6**（6×18=108 块，仍远超 per_rank 2 块容量
      #   ⟹ 换出必然触发），且总时长 ≈ 4 分钟内可控。
      export MOCK_OFFLOAD_DISTINCT_MARKS="1"
      PROFILE_REQ_COUNT="6"
      ;;
    production)
      # ★★★档 G **贴近生产形态**（2026-10-13，主人裁定「把 MOCK_MAX_MODEL_LEN 提到生产值
      #   262144」——推翻 2026-09-28 的「262144 延后」）。
      #
      #   ★★★**为什么现在可以（2026-09-28 延后的顾虑已消除）**：
      #     2026-09-28 延后 262144 的根因 = 「真源码自身不自洽 ⟹ 序列总长跨 block_size(32)
      #     第二块边界触发 `IndexError` 打死 D」（`docs/50-16` §2 / `UP-001`）。该缺陷在
      #     **v0.30 已被结构性消除**（主代理亲验）：vllm 侧 kernel 加 `mask` 兜底
      #     （`vllm/v1/worker/block_table.py:474`）+ ascend 侧换成新实现
      #     `_compute_slot_mapping_fused_groups[_adaptive]_kernel`（per-group `block_size` +
      #     `blocks_per_kv_block` 放大列数 ⟹ 除数/被除数口径一致 ⟹ 结构上不越界）；
      #     mock 侧已适配（`triton_cpu_kernels.py:942` 注册该 kernel，B19c）。
      #     ⟹ **长 prompt 在 v0.30 下不再打死引擎**（v0.23 的约束不复存在）。
      #
      #   ★★★**为什么长 prompt 能逼出换出（对齐生产）**：生产 pd-137 `max-model-len=262144`
      #     （256K）+ `max-num-batched-tokens=4096` ⟹ 生产 prompt 动辄几万~几十万 token ⟹
      #     **必然被切成多步 chunked prefill** ⟹ offload eager gate 的「已确认整块」自然累积
      #     ⟹ `scannable` 非空 ⟹ store 提交 ⟹ 换出发生。而 mock 旧档 A 的 `max-model-len=1024`
      #     + `max-num-batched-tokens=4096`（预算 > 序列）⟹ **一步 prefill 吞完最长序列**
      #     ⟹ 无第二个"已确认块"步 ⟹ gate 结构性打不开（L5/L6 恒 NA 的真根因，见档 C 注释）。
      #
      #   ★★参数定值（**关键量化**）：逼出多步 prefill 的**必要充分条件 = prompt > 4096**。
      #     ○ **不能**只改 max-model-len —— 它只是"上限"，真正的分块器是
      #       `max-num-batched-tokens`(4096)：序列 ≤4096 时**仍一步吞完** ⟹ gate 打不开
      #       （这正是旧档 A「262144 放开也不够」的原因之一，须**同时**给超长 prompt）。
      #     ○ ★**不能**压 `max-num-batched-tokens` 到 <4096 —— 那是★禁改参数（且破生产对齐）；
      #       ⟹ 唯一合规杠杆 = **把 prompt 做长**（>4096 token）。
      #     ○ **prompt 取值 ≈ 8000 token**（≈2 步 × 4096）：既**必然多步**（触发 gate），
      #       又不至于让 mock 假算慢到撞请求超时。★DSV4 tokenizer 对**重复文本**压缩强 ⟹
      #       重复单元取 `_HUGE_UNIT`（≈28 词/dispatch），重复 **400** 次稳妥 >4096 token；
      #       真实 token 数由启动后 P 日志 `prompt_tokens` 核实（**不以词数估算**）。
      #     ○ **请求超时**：真源码 `_retrieve_expired_requests`（`mooncake_hybrid_connector.py:190`）
      #       以 env `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` 为准（文档 recipe 给 480s，
      #       `GLM5.md:943` 等）。★旧注释「mock P 假算 ≈5.8 tok/s ⟹ 8000-token ≈ 23 min」
      #       已证伪（主人 2026-10-22 裁定：假算子短路、无真实张量计算 ⟹ prefill 很快）。
      #       **但仍须**抬高该 env（长 prompt 含 Python 侧调度/记账开销，留余量挡 Force freed
      #       ⟹ L1 假 FAIL）。★该 env 是**部署参数**（文档明确可调），**非**★禁改参数。
      #     ○ **请求数 = 1**：单请求即能触发（gate 只看单序列的内部进度，与并发无关），
      #       且长 prompt 慢 ⟹ 1 个足够、控总时长。
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-2147483648}"   # 2 GiB（小容量易越阈）
      # ★★放开 max-model-len 到生产值 262144（本档核心；此前延后见档 G 注释）。
      #   ★用**直接赋值**而非 `${VAR:-默认}`：若外部已导出一个较小的 MOCK_MAX_MODEL_LEN
      #     （如 regress 默认 1024 的回声），`:-` 会"已非空不生效"⟹ 本档静默退回 1024
      #     ⟹ gate 又打不开（假 NA）。★仅当调用方**显式**预设时才尊重（`_PRESET` 标记）。
      if [ -z "${_MOCK_MAX_MODEL_LEN_PRESET:-}" ]; then
        export MOCK_MAX_MODEL_LEN="262144"
      fi
      # ★抬高 mooncake 请求超时（见上；8000-token prompt 假算 ≈23min ⟹ 480s 不够）。
      export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT="${VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:-3600}"
      # ★★★必须放开 vllm 的 max_model_len 派生上限校验（**实测踩坑，2026-10-13**）：
      #   首跑 EXIT=1，真源码 `ModelConfig` 校验报（`vllm/config/model.py`）：
      #     "User-specified max_model_len (262144) is greater than the derived
      #      max_model_len (max_position_embeddings=1024.0 ...). To allow overriding
      #      this maximum, set the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN=1."
      #   ★根因：假权重 config 的 `max_position_embeddings` = **1024**（它是 CLAUDE.md
      #     裁定可精简的 5 个纯性能参数之一，属**合法精简**，不清真值）⟹ 派生的
      #     `derived_max_model_len` = 1024 ⟹ 请求 262144 被**硬拒**、引擎**起不来**。
      #   ★修法（**用上游自带的逃生阀，不改 config**）：置 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`
      #     —— 这正是真实部署「config 声明的位置嵌入 < 目标上下文」时的官方做法；
      #     既尊重「max_position_embeddings 属可精简参数」的既有裁定，又放开本档所需的长上下文。
      #   ★为什么不用「把 config 的 max_position_embeddings 抬到 1048576」：那会改掉一个
      #     **被合法精简的参数**，且牵连所有档位/所有既有测试 ⟹ 破坏面大；env 逃生阀**只作用于本档**。
      export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
      # ★超长 prompt 开关（见上 REQ_BODY 构建块；使 prompt ≫ 4096 预算 ⟹ 多步 prefill）。
      export MOCK_PROFILE_HUGE_PROMPT="1"
      PROFILE_MAX_TOKENS="8"
      # ★请求数可 env 覆盖（默认 1 零变化）。**为什么需要杠杆**（L5 逼出，任务 #282）：
      #   单请求时 store 决策发生在 prefill 尾步，其后 P 不再调度 ⟹ worker 的
      #   `get_finished` 拿不到 `store_gpu_blocks` ⟹ `launch_copy` 不被调 ⟹ p4 账本零
      #   `swap_blocks_batch`（L5 NA）。**多请求**让 P 在 store 决策后**继续调度**，
      #   为 worker 侧 `launch_copy` 创造送达窗口。★真值以 p4 账本实测为准。
      PROFILE_REQ_COUNT="${MOCK_PROFILE_REQ_COUNT:-1}"
      ;;
    nonspec)
      # 档 D 非投机声明：参数与 regress **完全相同**，仅输出层多打一行 L5 N/A
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"
      PROFILE_REQ_COUNT="1"
      ;;
    chunked_off)
      # ★档 E chunked-prefill **显式关闭**（2026-09-28，主人要求"开/关两条逻辑都覆盖"）。
      #   ★★重要（对抗审查 + 主代理亲验后的**结论降级**）：本档只覆盖"**配置层**"的
      #     "显式关闭"路径（即 vllm 收到 `--no-enable-chunked-prefill` ⟹
      #     `SchedulerConfig.enable_chunked_prefill=False`），**不改其他预算**。
      #   ★★★为什么**不再**"压低 max_num_batched_tokens 去逼 break 分支"：
      #     亲读 `config/scheduler.py:261-278` 两条校验器 + `v1/core/sched/scheduler.py:686-695`
      #     后确认：**当 chunked=False 时，validator 强制 `max_num_batched_tokens >= max_model_len`**；
      #     而 `num_new_tokens` 上界 = `request.num_tokens <= max_model_len`、`token_budget = max_num_batched_tokens`
      #     ⟹ **`num_new_tokens > token_budget` 结构性不可能成立** ⟹ 那句 `break` 在本配置空间里
      #     是**死代码**（且 `--max-num-scheduled-tokens` 未在 CLI 暴露，无法绕开）。
      #     ⟹ 硬压预算（初版设 2）**只会触发 validator 的 `raise` 让引擎起不来**（假覆盖）。
      #   ★★★反向推论（决定本档能否**真跑起来**）：既然 chunked=False 时 validator
      #     **要求** `max_num_batched_tokens >= max_model_len`，那本档若沿用默认预算
      #     （256）而默认 `max_model_len=1024` ⟹ **validator 必然 `raise` ⟹ 引擎起不来**
      #     ⟹ 那就不是"覆盖关闭路径"，而是"档位本身跑不起来"。因此本档**必须**把预算
      #     抬到 ≥ `max_model_len`（取同一 env，两值联动，改一处两边同步）。
      #   ⟹ 本档价值 = **覆盖"显式关闭"的配置路径 + 确认服务仍能起、请求仍正常**，
      #     **不声称**覆盖了那句 `break`（未覆盖，如实标注）。
      export MOCK_CHUNKED_PREFILL="0"
      # ★预算联动抬高：`>= max_model_len` 是 chunked=False 的**硬校验前提**（见上）。
      #   取 `MOCK_MAX_MODEL_LEN`（默认 1024）同一值 ⟹ 满足 `>=`，且不改变默认档行为
      #   （默认档 chunked=True，不受此约束，仍用 256）。
      export MOCK_MAX_NUM_BATCHED_TOKENS="${MOCK_MAX_MODEL_LEN:-1024}"
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"
      PROFILE_REQ_COUNT="1"
      ;;
    offload_d)
      # ★档 F **D 侧 offload**（2026-09-28，补 `docs/50-25` §4.2 缺口 c）。
      #   ★为什么单独成档：137 D 是**裸** Mooncake（不挂 offload），mock 默认复现该形态
      #     （`MOCK_OFFLOAD_D=0`）；但主人明确要 `mock` **支持 P/D 分别开启 offload**
      #     （「我后续要做 kv cache offload 的测试和验证」「特意没在 d 侧验证 offload」）
      #     ⟹ 需要一个**打开 D 侧 offload** 的档，把"逐侧开关"从静态断言提升为**真跑**。
      #   ★容量：D 侧用独立 env `MOCK_D_CPU_OFFLOAD_BYTES`（默认 10GiB；见 e2e 顶部注释），
      #     避免与 P 侧 192GiB 叠加导致 cgroup OOM（那是 e2e pd-137 档踩过的坑）。
      #   ★请求数取 8：与档 C 同口径，靠累积争取逼出换出（★本档判据 = **D 侧真挂上 offload
      #     且服务正常**，换出是否发生仍由 L5 如实判，不预设）。
      export MOCK_OFFLOAD_D="1"
      # ★P 侧保持默认（挂 offload，192GiB）⟹ 本档 = **P+D 双侧都挂**（验证双侧共存）。
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"
      # ★D 侧小容量（2GiB）：便于观察 D 侧是否真发生换出，且不撑爆内存。
      #   ★注意用**直接赋值**而非 `${VAR:-默认}`：顶部第 84 行已把它设成默认 10GiB，
      #     `:-` 会因"已非空"而**不生效**（实测踩到：dry-run 仍显示 10GiB）⟹ 档位必须能
      #     真正改它。★仅当调用方**显式**给了 env 时才尊重（`MOCK_D_CPU_OFFLOAD_BYTES`
      #     若来自外部导出，说明主人有意覆盖 ⟹ 用 `_PRESET` 标记区分）。
      if [ -z "${_MOCK_D_CPU_OFFLOAD_PRESET:-}" ]; then
        MOCK_D_CPU_OFFLOAD_BYTES="2147483648"
      fi
      PROFILE_REQ_COUNT="8"
      ;;
    plain_cr2)
      # 档 UP-002（#456 registry）：DSV4 plain 变体（MooncakeConnector 非同 hybrid）
      #   ⟹ mooncake_connector.py:2604 assert remote_block_size%kernel_size==0 启动即抛。
      #   ★引擎不起/启动即崩 = 预期（CONFIRMED_FAIL_TO_UPSTREAM 判据读日志取证，不静默 PASS）。
      export MOCK_KV_CONNECTOR="${MOCK_KV_CONNECTOR:-plain}"
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"
      PROFILE_REQ_COUNT="1"
      ;;
    layerwise)
      # 档 UP-003（#456 registry）：layerwise 变体注册 KV cache 阶段即崩
      #   （mooncake_layerwise_connector.py:1339 num_attn_module 硬编码不支持单层多 attn_module）。
      #   ★与负载无关、早于任何传输 ⟹ 启动阶段失败即预期（读日志取证）。
      export MOCK_KV_CONNECTOR="${MOCK_KV_CONNECTOR:-layerwise}"
      export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-206158430208}"
      PROFILE_REQ_COUNT="1"
      ;;
    *)
      echo "[FAIL] 未知 --profile '${PROFILE}'（可选 regress/defect/offload/offload_d/nonspec/chunked_off/production/plain_cr2/layerwise）" >&2
      exit 2
      ;;
  esac
}
_apply_profile

# ★★`--profile` 仅对**分离态**有意义：unified 无 KV 传输 ⟹ offload/defect 语义不成立
#   （下面 L2/L4 已对 unified 特判 NA）⟹ 显式拒绝，不静默按 separated 语义跑。
if [ "${MODE}" = "unified" ] && [ "${PROFILE}" != "regress" ]; then
  echo "[FAIL] --mode unified 不支持 --profile ${PROFILE}（合一无 KV 传输，该档语义不成立）" >&2
  exit 2
fi

# ★档位覆盖请求侧 max-tokens（优先级：显式 --max-tokens > 档位值 > 默认 8）
if [ -n "${MAX_TOKENS}" ]; then
  :   # 用户显式指定，最高优先
elif [ -n "${PROFILE_MAX_TOKENS}" ]; then
  MAX_TOKENS="${PROFILE_MAX_TOKENS}"
else
  MAX_TOKENS="8"
fi

# ★dry-run：打印档位 → 参数映射后退出（**不起任何进程**）
if [ "${DRY_RUN}" = "1" ]; then
  echo "==================== dry-run: profile=${PROFILE} ===================="
  echo "  mode                  = ${MODE}"
  echo "  MOCK_MAX_MODEL_LEN    = ${MOCK_MAX_MODEL_LEN:-1024}"
  echo "  MOCK_MAX_NUM_BATCHED_TOKENS = ${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}"
  echo "  MOCK_MAX_NUM_SEQS     = ${MOCK_MAX_NUM_SEQS:-2}"
  echo "  MOCK_CHUNKED_PREFILL  = ${MOCK_CHUNKED_PREFILL}"
  echo "  MOCK_OFFLOAD_P        = ${MOCK_OFFLOAD_P}"
  echo "  MOCK_OFFLOAD_D        = ${MOCK_OFFLOAD_D}"
  echo "  MOCK_OFFLOAD_LAZY     = ${MOCK_OFFLOAD_LAZY:-0}"
  echo "  MOCK_CPU_OFFLOAD_BYTES= ${MOCK_CPU_OFFLOAD_BYTES:-10737418240}"
  echo "  MOCK_D_CPU_OFFLOAD_BYTES= ${MOCK_D_CPU_OFFLOAD_BYTES}"
  echo "  MAX_TOKENS(请求)      = ${MAX_TOKENS}"
  echo "  PROFILE_REQ_COUNT     = ${PROFILE_REQ_COUNT}"
  echo "  MOCK_PROFILE_HUGE_PROMPT = ${MOCK_PROFILE_HUGE_PROMPT:-0}"
  echo "  MOCK_PROFILE_HUGE_REPEAT = ${MOCK_PROFILE_HUGE_REPEAT:-400}"
  echo "  MOCK_PROFILE_REQ_COUNT = ${MOCK_PROFILE_REQ_COUNT:-<profile默认>}"
  echo "  VLLM_ALLOW_LONG_MAX_MODEL_LEN = ${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-0}"
  # ★任务 #375/#376 新增开关（默认 0/空 ⟹ 零变化；dry-run 显式暴露便于核对）
  echo "  MOCK_ADDITIONAL_CONFIG_EXTRA = ${MOCK_ADDITIONAL_CONFIG_EXTRA:-0}"
  echo "  MOCK_PP_SIZE          = ${MOCK_PP_SIZE:-0}"
  echo "  MOCK_PP_LAYER_PARTITION = ${MOCK_PP_LAYER_PARTITION:-}"
  # ★提示 PP×TP 约束（对抗审查 C-10）：真源码 `world_size = pipeline_parallel_size * tensor_parallel_size`
  #   （`vllm/engine/arg_utils.py:2486`）⟹ 开 PP 后 world_size = MOCK_PP_SIZE × TP_SIZE；
  #   mock 迄今只在 world_size=2（TP=2, PP=1）验证过 ⟹ 开 PP 能否跑通需**一次真跑**判定（见 docs/50-41 §三·补·① C-10）。
  if [ "${MOCK_PP_SIZE:-0}" -ge 2 ] 2>/dev/null; then
    echo "  ★PP 已开：world_size = MOCK_PP_SIZE(${MOCK_PP_SIZE}) × TP_SIZE(${TP_SIZE}) = $(( MOCK_PP_SIZE * TP_SIZE ))（★mock 仅在 world_size=2 验证过，开 PP 请真跑复核）"
  fi
  echo "  TP_SIZE               = ${TP_SIZE}"
  echo "====================================================================="
  exit 0
fi

# ★把注入 env 导出（对**所有**子进程生效 —— P/D/proxy 都会读到；
#   注入框架按 env 名精确触发，未设的故障保持关闭 ⟹ 契约 1）。
for kv in "${INJECTS[@]:-}"; do
  [ -z "${kv}" ] && continue
  export "${kv?}" 2>/dev/null || { echo "[FAIL] 非法 --inject 参数：${kv}"; exit 2; }
done
if [ "${#INJECTS[@]}" -gt 0 ]; then
  echo "[注入] ${INJECTS[*]}  （期望：${EXPECT}）"
fi

# ★只清理**本脚本自己起的**进程树 ⟹ teardown 精确（不误杀生产/其它实例）。
#   ★★为什么不用 `setsid`（实测踩坑 2026-09-22）：`setsid cmd &` 的 `$!`
#   在"调用方已是进程组组长"时会指向**立刻退出的 fork 父** ⟹ 快速失败检查
#   误判"自有进程已死"（现象：P 明明在跑却报 FAIL）。改用**普通 `&`**
#   （`$!` 可靠指向真进程），teardown 时**递归杀子孙**（`pkill -P`）。
declare -a OWNED_PIDS=()

_kill_tree() {  # 递归杀某 PID 及其所有子孙（只动本脚本起的树）；$2=信号
  local pid="$1" sig="${2:--TERM}"
  [ -z "${pid}" ] && return 0
  local kid
  for kid in $(pgrep -P "${pid}" 2>/dev/null); do
    _kill_tree "${kid}" "${sig}"
  done
  kill "${sig}" "${pid}" 2>/dev/null || true
}

cleanup() {
  local rc=$?
  local pid
  for pid in "${OWNED_PIDS[@]:-}"; do _kill_tree "${pid}" -TERM; done
  sleep 1 2>/dev/null || true
  for pid in "${OWNED_PIDS[@]:-}"; do
    _kill_tree "${pid}" -KILL  # 再走一遍并升级为 -9（部分进程可能刚 fork 出子进程）
  done
  # ★诊断口：`MOCK_E2E_KEEP_TMPDIR=1` 时**保留** tmpdir（含 p/d/proxy 日志 +
  #   落盘违例账本）供事后排查；默认仍删除（不留垃圾）。
  if [ "${MOCK_E2E_KEEP_TMPDIR:-0}" != "1" ]; then
    rm -rf "${TMPDIR_E2E}" 2>/dev/null || true
  else
    # ★循环 D（2026-10-21）：`/dev/shm/mock_struct_decl_*.json`（CV7 两侧声明）
    #   是**引擎初始化时** `register_kv_caches` 发布、teardown 即删的旁路文件；
    #   KEEP 模式把它拷进 tmpdir 供 CV7 几何/dtype 比对（不删 /dev/shm 原文件，
    #   留给事后核对）。
    mkdir -p "${TMPDIR_E2E}/struct_decl" 2>/dev/null || true
    cp -f /dev/shm/mock_struct_decl_*.json "${TMPDIR_E2E}/struct_decl/" 2>/dev/null || true
    echo "[保留 tmpdir] ${TMPDIR_E2E}"
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM
# ★tmpdir 创建（下移到此，使**所有** exit 路径（含 trap 前的）都由 cleanup 统一清理）
TMPDIR_E2E="$(mktemp -d /tmp/mock_e2e.XXXXXX)"

# ---------- ★通用工具：`grep -c` 安全计数（2026-09-24，对抗审查抓到的 MAJOR）----------
# `grep -c pat file` 在**无匹配**时既打印 "0" 又 **exit 1** ⟹ `$(... || echo 0)`
# 会得到 **"0\n0"** 两行 ⟹ 后续 `[ "$x" -gt 0 ]` 报 "integer expression expected"。
# ⟹ 统一经本函数压成**单值整数**（多文件时用 `awk -F:` 求和；单文件直接计数）。
_grep_c() {
  local pat="$1"; shift
  local n
  n="$(grep -cE "${pat}" "$@" 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')" || true
  case "${n}" in
    ''|*[!0-9]*) echo 0 ;;
    *)           echo "${n}" ;;
  esac
}

# ---------- 结果记录（逐项判定）----------
declare -a RESULTS=()
record() { RESULTS+=("$1|$2|$3"); }   # 层|判定|说明

# ---------- 环境 ----------
# shellcheck disable=SC1091
source "${MOCK_SCRIPTS}/start_common.sh"
# ★★必须复位错误模式（实测踩坑 2026-09-22）：`start_common.sh` 里是
#   `set -euo pipefail` ⟹ **source 之后本脚本也被 `-e` 接管**，于是
#   `wait_http` 的 `curl` 失败、端口预检的 `grep`（无匹配返回 1）等
#   **预期内的非零返回**会**静默杀死脚本**（现象：只打印表头就退出）。
#   本脚本**自行管理**退出码（逐项判定 ⟹ 末尾显式 exit）⟹ 关掉 `-e`。
set +e

KV_P_LEDGER="${MOCK_P4_LEDGER:-/tmp/mock_p4_ledger.jsonl}"
# ★门② 的**落盘**违例账本（P0-2）：真 P/D 推理里校验器在独立进程内，
#   进程内 `_VIOLATIONS` 外部读不到 ⟹ 必须靠落盘账本判"零违例"。
export MOCK_VIOLATION_LEDGER="${TMPDIR_E2E}/violations.jsonl"
# ★L6 的**决策**落盘账本（T4）：真 P/D 推理里 CV8 挂点跑在**独立进程**内，
#   进程内 `_OFFLOAD_DECISIONS` 外部读不到 ⟹ 必须靠落盘账本判"决策是否真被观察到"。
#   由 `hardening.record_offload_decision` 在设了该 env 时写 JSONL。
export MOCK_OFFLOAD_DECISION_LEDGER="${TMPDIR_E2E}/offload_decisions.jsonl"
# ★★L5 的**物理搬运执行**落盘账本（2026-10-13 根治）：真部署 bootstrap 加载
#   C 产物 libvllm_ascend_C.so（torch_binding.cpp:2993 自注册 swap_blocks_batch
#   的 torch::kCPU impl）⟹ 顶掉 mock p4_ops 记账 ⟹ MOCK_P4_LEDGER 对
#   swap_blocks_batch **恒 0** ⟹ 旧 L5 判据**假 NA**（探针实证：执行链真跑到
#   copy_blocks(n=61,direction=1)）。修法 = `install_offload_exec_hook` 包装真源码
#   搬运入口 copy_blocks 无条件落盘本账本。★仅 offload/production 档有意义。
export MOCK_OFFLOAD_LEDGER="${TMPDIR_E2E}/offload_ledger.jsonl"
# ★★L10 的 AscendStore store/load 失败显式化落盘账本（批次 B-B3/#445，2026-10-22）：
#   仅 c48smg（AscendStore 卸载端）变体有意义；`sitecustomize` 在 c48smg 下装 CV9 hook
#   （包 record_failed_blocks 写 / KVPoolWorker.get_block_ids_with_load_errors 消 /
#   RecomputeScheduler._handle_invalid_blocks 重算闭环），失败块 + 安装心跳落本账本；
#   无失败 ⟹ 只有安装心跳行。
export MOCK_ASCEND_STORE_FAIL_LEDGER="${TMPDIR_E2E}/ascend_store_fail.jsonl"
# ★L7 的**大操作 watchdog** 落盘账本（层 3，2026-10-12）：真 P/D 推理里
#   `big_op_watchdog` 跑在**独立 worker 进程**内 ⟹ 进程内计数外部读不到 ⟹ 必须靠
#   落盘账本判"有无层 1/2 漏拦截的权重物化新形态"。`in_wload_stack=True` 的行
#   ⟹ 层 1/2 失效（新形态大真做）⟹ FAIL；只有 `in_wload_stack=False`（KV 真申请等）
#   ⟹ 不报警。由 `big_op_watchdog._record` 在设了该 env 时写 JSONL。
export MOCK_BIGOP_LEDGER="${TMPDIR_E2E}/big_ops.jsonl"
#   阈值（默认 1 GiB；<=0 关闭）；显式导出以便脚本侧判据与进程内一致。
export MOCK_BIGOP_THRESH_BYTES="${MOCK_BIGOP_THRESH_BYTES:-1073741824}"
# ★L8 地址取址层「越界显式化」落盘账本（层 L1，S4/S1-lite，2026-10-14）：
#   mock CPU-等价 slot-mapping kernel 里 `bt[row_off+blk_idx]` 越界**只在跨整表时抛**、
#   列越界静默（UP-001 类）。L1 把"依赖几何的隐式越界"改成"显式判**列边界**
#   `0 <= blk_idx < stride`"（与几何无关），**只观测落盘、绝不 raise**（真机越界
#   静默/返 0，raise 会打死引擎）⟹ 判据必须**读账本**（`MOCK_OOB_L1_LEDGER`）。
#   ★层默认关 ⟹ E2E **显式开** `MOCK_OOB_STRICT=1` 使检查在真 P/D 进程内生效。
export MOCK_OOB_STRICT="${MOCK_OOB_STRICT:-1}"
export MOCK_OOB_L1_LEDGER="${TMPDIR_E2E}/oob_l1.jsonl"
# ★L8b 显存搬运层「memcpy 观测」落盘账本（层 L2，S5，2026-10-14）：
#   ★落点 = `mock_acl._acl_memcpy`（唯一使用者 `camem.py:27` sleep/wake_up）。
#   ★★诚实边界（SR19）：**当前 DSV4 部署下 `_acl_memcpy` 永不调用**（mock 对 camem
#   相关类 `raise NotImplementedError`「`npu_runtime.py:549-561`」+ `enable_sleep_mode`
#   默认 False）⟹ L8b **恒 NA**（如实，非失败）。本层为**未来模型变体预留**（主人裁定）。
export MOCK_OOB_L2_LEDGER="${TMPDIR_E2E}/oob_l2.jsonl"
# ★L8c 元素级取址层「异常可见性」落盘账本（层 L3，S6，2026-10-14）：
#   落点 = `torch.Tensor.__getitem__` 异常观测（`triton_cpu_kernels.py`）。★DSV4 默认
#   路径无 D 源类实例（真漏点全在 SFA/linear-attn）⟹ L8c **恒 NA 且无已知可触发路径**
#   （比 L8b 更弱）。本层为**未来模型变体预留**（主人裁定 id:dd07y5）。
export MOCK_OOB_L3_LEDGER="${TMPDIR_E2E}/oob_l3.jsonl"
# ★L9 CV7-MTP 豁免观测落盘账本（2026-10-15，任务 #357）：
#   CV7 维度① 的 MTP 语义豁免（接收侧尾部多出 MTP 层组）此前**只进程内记账**
#   （`_MTP_EXEMPTIONS`），真 P/D 推理里跑在独立进程 ⟹ E2E 只能判"L3 契约零违例"，
#   **无法区分**「豁免路径真被走到」vs「CV7 dim① 根本没跑」（二者输出相同，
#   违反 doc42 §7 四态精神）。设本 env ⟹ `_note_mtp_exempt` 落 `mtp_exempt` 行、
#   dim① 入口落 `mtp_entry` 心跳（本端确开了投机）⟹ L9 门可三态判定。
export MOCK_MTP_EXEMPT_LEDGER="${TMPDIR_E2E}/mtp_exempt.jsonl"
export MOCK_E2E_D_LOG="${TMPDIR_E2E}/d.log"

wait_http() {  # $1=port $2=name $3=timeout $4=path(默认 /v1/models)
  local port="$1" name="$2" t="$3" path="${4:-/v1/models}" waited=0
  while [ "${waited}" -lt "${t}" ]; do
    if curl -sf "http://127.0.0.1:${port}${path}" >/dev/null 2>&1; then
      return 0
    fi
    # ★快速失败：若任一自有进程已死，不再空等
    local pid
    for pid in "${OWNED_PIDS[@]:-}"; do
      if [ -n "${pid}" ] && ! kill -0 "${pid}" 2>/dev/null; then
        echo "[FAIL] ${name} 就绪等待中发现自有进程 ${pid} 已退出"
        return 2
      fi
    done
    sleep "${READY_POLL}"; waited=$((waited + READY_POLL))
  done
  return 1
}

echo "==================== E2E 验收（mode=${MODE}, tp=${TP_SIZE}, max_tokens=${MAX_TOKENS}）===================="

# ---------- 预检：端口冲突（★快速失败，不空等）----------
# ★为什么需要（实测踩坑 2026-09-22）：容器里可能残留**上一轮 mock 实例**
#   （`setsid` detach 后不会随脚本退出而亡）⟹ 新实例 bind 失败但脚本仍傻等
#   900s。此处**先探测**，冲突则**立即报错并指出占用者**（不自动 kill ——
#   可能撞到别人/生产的实例，交人工判断）。
port_owner() {  # 打印监听该端口的 PID/命令（best-effort）
  local p="$1"
  { ss -tlnp 2>/dev/null || netstat -tlnp 2>/dev/null; } \
    | grep -E "[:.]${p}[[:space:]]" | head -1
}
CHECK_PORTS=()
if [ "${MODE}" = "unified" ]; then
  CHECK_PORTS=("${UNIFIED_PORT}")
else
  # ★★必须**连 KV 传输端口一起查**（实测踩坑 2026-09-22）：Mooncake 的
  #   KV 收发线程 bind `tcp://<ip>:${KV_*_PORT}`（真源码
  #   `mooncake_hybrid_connector.py` KVCacheSendingThread）；残留 worker
  #   占住 KV 端口 ⟹ 新 P/D 报 `ZMQError: Address already in use` ⟹
  #   "Engine core initialization failed"。**只查 HTTP 端口会漏判**。
  CHECK_PORTS=("${P_PORT}" "${D_PORT}" "${PROXY_PORT}"
               "${KV_P_PORT}" "${KV_D_PORT}")
fi
PORT_CONFLICT=0
for _p in "${CHECK_PORTS[@]}"; do
  _owner="$(port_owner "${_p}")"
  if [ -n "${_owner}" ]; then
    echo "[FAIL] 端口 ${_p} 已被占用：${_owner}"
    echo "       ⟹ 请先清理残留 mock 实例（★仅限 /mock_910b 的实例）："
    echo "         docker exec mock-dsv4-mvp bash -lc \"pkill -f mock_910b/vllm_ascend_src/examples; pkill -f '/mock_910b/fake_weights'\""
    PORT_CONFLICT=1
  fi
done
if [ "${PORT_CONFLICT}" = "1" ]; then
  record "启动" "FAIL" "端口冲突（见上）"
  exit 1
fi

# ---------- 起进程 ----------
if [ "${MODE}" = "unified" ]; then
  bash "${MOCK_SCRIPTS}/start_unified.sh" > "${TMPDIR_E2E}/unified.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  ENTRY_PORT="${UNIFIED_PORT}"
  if ! wait_http "${ENTRY_PORT}" unified "${LAUNCH_TIMEOUT}"; then
    echo "[FAIL] unified 启动超时（${LAUNCH_TIMEOUT}s）；见 ${TMPDIR_E2E}/unified.log"
    tail -30 "${TMPDIR_E2E}/unified.log" 2>/dev/null
    record "启动" "FAIL" "unified 未就绪 :${ENTRY_PORT}"
    printf '%s\n' "${RESULTS[@]}" > "${TMPDIR_E2E}/results.txt"
    exit 1
  fi
  record "启动" "PASS" "unified 就绪 :${ENTRY_PORT}"
else
  # ★★offload **分侧**（2026-09-28）：侧别开关 + 容量**都只给对应一侧**。
  #   - **P 侧**：`MOCK_OFFLOAD_P`（默认 1 ⟹ 挂）+ 档位容量（对齐 137 的 192GiB）。
  #   - **D 侧**：`MOCK_OFFLOAD_D`（默认 **0 ⟹ 不挂**，复现 137 D 的裸 Mooncake 形态）
  #     + `MOCK_D_CPU_OFFLOAD_BYTES`（惰性值，仅当 `MOCK_OFFLOAD_D=1` 时才进 JSON）。
  #   ★历史教训（保留）：初版把档位容量全局 export ⟹ P 和 D **各吃 192GiB**
  #     （实测 `worker.py:117 allocating 127532 CPU blocks (96.00 GB)` × TP2 × 两端）
  #     ⟹ 双倍于生产 footprint ⟹ 容器 cgroup OOM（实测 oom_memcg=mock-dsv4-mvp，
  #     杀 `VLLM::Worker_TP`）⟹ 容量必须分侧注入。
  MOCK_OFFLOAD_P="${MOCK_OFFLOAD_P}" MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES}" \
  MOCK_OFFLOAD_LAZY="${MOCK_OFFLOAD_LAZY}" \
    bash "${MOCK_SCRIPTS}/start_prefiller.sh" > "${TMPDIR_E2E}/p.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  MOCK_OFFLOAD_D="${MOCK_OFFLOAD_D}" MOCK_CPU_OFFLOAD_BYTES="${MOCK_D_CPU_OFFLOAD_BYTES}" \
    bash "${MOCK_SCRIPTS}/start_decoder.sh"  > "${TMPDIR_E2E}/d.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  bash "${MOCK_SCRIPTS}/start_proxy.sh"    > "${TMPDIR_E2E}/proxy.log" 2>&1 < /dev/null &
  OWNED_PIDS+=($!)
  ENTRY_PORT="${PROXY_PORT}"
  ok=1
  wait_http "${P_PORT}" P "${LAUNCH_TIMEOUT}" "/v1/models" || { ok=0; echo "[FAIL] P 未就绪 :${P_PORT}"; }
  wait_http "${D_PORT}" D "${LAUNCH_TIMEOUT}" "/v1/models" || { ok=0; echo "[FAIL] D 未就绪 :${D_PORT}"; }
  # ★proxy 不提供 /v1/models（实测 404）；其就绪探针是真源码自带的 `/healthcheck`
  #   （`load_balance_proxy_server_example.py:1340`）。
  wait_http "${PROXY_PORT}" proxy "${LAUNCH_TIMEOUT}" "/healthcheck" || { ok=0; echo "[FAIL] proxy 未就绪 :${PROXY_PORT}"; }
  if [ "${ok}" != "1" ]; then
    record "启动" "FAIL" "P/D/proxy 未全就绪"
    tail -20 "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" "${TMPDIR_E2E}/proxy.log" 2>/dev/null
    exit 1
  fi
  record "启动" "PASS" "P:${P_PORT} D:${D_PORT} proxy:${PROXY_PORT} 全就绪"
fi

# ---------- 发请求（经 proxy 入口）----------
# 清账本，便于只统计本次请求的传输
: > "${KV_P_LEDGER}" 2>/dev/null || true
# ★L8：清 L1 越界账本（只统计本次请求的 slot-mapping 取址）。
#   ★注意用 `: >` 而非 `rm`——`_oob_l1_observe` 用 **append** 打开，文件存在即写入；
#   rm 会让"账本不存在 ⟹ NA"分支误判（清成空文件才好判"已跑零越界"）。
: > "${MOCK_OOB_L1_LEDGER}" 2>/dev/null || true
# ★L8b：清 L2 搬运观测账本（同 L1，用 `: >` 而非 rm，理由同上）。
: > "${MOCK_OOB_L2_LEDGER}" 2>/dev/null || true
# ★L8c：清 L3 元素级取址观测账本（同 L1/L2）。
: > "${MOCK_OOB_L3_LEDGER}" 2>/dev/null || true
# ★L9：清 CV7-MTP 豁免观测账本（同 L1/L2/L3）。
: > "${MOCK_MTP_EXEMPT_LEDGER}" 2>/dev/null || true

# ★请求 body 的 model 名（2026-10-20，task #419/C48-SMG）：META 把 served-model-name
#   换成 glm-5 后，POST 仍写死 "dsv4" ⟹ vllm 404 "The model dsv4 does not exist"
#   ⟹ L1 误判 -1。默认 dsv4（零变化）；MOCK_REQ_MODEL 显式覆盖；缺省跟随 MOCK_SERVED_MODEL_NAME。
REQ_MODEL="${MOCK_REQ_MODEL:-${MOCK_SERVED_MODEL_NAME:-dsv4}}"

# ★2026-10-21 循环D：`MOCK_PROMPT` 覆盖请求 prompt（默认 `Hello mock world` 零变化）。
#   C48-SMG PP4/SP 下短 prompt（4 token）撞 UP-009（PP 段间 intermediate 0 行，`:2907`：
#   首步 < DP×TP=8 时 SP 折半链 4→2→1→0 归零）；prompt ≥8 token 即避开 ⟹ 换压测数据
#   （不改 C48-SMG 参数，主人 id:49azkr「参数 1:1 不变、只换负载形态/数据」）。
REQ_BODY="{\"model\":\"${REQ_MODEL}\",\"prompt\":\"${MOCK_PROMPT:-Hello mock world}\",\"max_tokens\":${MAX_TOKENS},\"temperature\":0}"

# ★★offload 档专用长 prompt（2026-09-30）：必须让序列总长 ≥ `block_size(32)` 才能
#   填满一个 KV block ⟹ 才触发 offload store ⟹ 才有换出（根因见档 C 注释）。
#   ★用重复词凑长度：不依赖 tokenizer 精确 token 数，只要远超 32 即可（≈40+ token）。
if [ "${MOCK_OFFLOAD_LONG_PROMPT:-0}" = "1" ]; then
  # ★★prompt 必须落在**安全窗口 [32, 63] token**（详见档 C 注释）：
  #   ≥32 才填满 1 个 dense block（触发 offload store）；<64 才不跨第二块边界
  #   （避开真源码 `50-16` §2 的 `IndexError` 缺陷，实测已两次打死引擎）。
  #   ★~24 个自然英文词 ≈ 24~30 token（≈1 token/词，非重复文本）+ out 8 = 32~38 ✓
  _LONG_A="The quick brown fox jumps over the lazy dog while birds sing in the tall green trees above the quiet village"
  _LONG_B="where children play happily together near the river bank at dawn"
  REQ_BODY="{\"model\":\"dsv4\",\"prompt\":\"${_LONG_A} ${_LONG_B}\",\"max_tokens\":${MAX_TOKENS},\"temperature\":0}"
fi

# ★★★档 G（production）超长 prompt（2026-10-13）：必须让 prompt ≫ `max-num-batched-tokens`
#   （4096）才能被切成**多步** chunked prefill ⟹ 每步产出"已确认整块" ⟹ 打开 offload
#   eager gate（根因见档 G 注释）。★与档 C 的 [32,63] 窗口**不矛盾**：档 C 走 v0.23 越界
#   窗口（避 §2 缺陷），档 G 走 v0.30 已消除该缺陷 ⟹ 可自由超窗口。
#   ★用**重复长句**凑长度：DSV4 tokenizer 对重复文本压缩强，故重复次数取大
#   （≈600 次 ⟹ 压缩后仍 ≫4096 token）。★绝**不**用词数估 token，真值由启动后
#   日志 `prompt_tokens` 核实（本档请求体大，curl 用 `--data-binary @file` 传）。
if [ "${MOCK_PROFILE_HUGE_PROMPT:-0}" = "1" ]; then
  _HUGE_UNIT="the offload swap out decision requires multiple chunked prefill steps to expose the eager gate alignment per group "
  # ★重复次数可 env 覆盖（默认 400 ⟹ ~8400 token，越过 ds-1024 档致命阈值 256 与真实
  #   DSV4 8K 级边界）。UP-001 反证要跨**真实 DSV4 阈值 MML/4 = 65536**（MML=262144），
  #   需把重复次数放大到 ~3200（tokenizer 对重复文本压缩强，真值以启动后
  #   `prompt_tokens` 为准，禁止按词数估算）。
  _HUGE_REPEAT="${MOCK_PROFILE_HUGE_REPEAT:-400}"
  _HUGE_LINE=""
  _hi=0
  while [ "${_hi}" -lt "${_HUGE_REPEAT}" ]; do _HUGE_LINE="${_HUGE_LINE}${_HUGE_UNIT}"; _hi=$((_hi + 1)); done
  # ★2026-10-21 循环D：model 改 ${REQ_MODEL} 联动（原硬编码 dsv4 ⟹ GLM 下 404；
  #   #419 只修了默认分支，两档专有分支漏了）
  REQ_BODY="{\"model\":\"${REQ_MODEL}\",\"prompt\":\"${_HUGE_LINE}\",\"max_tokens\":${MAX_TOKENS},\"temperature\":0}"
fi

# ★★offload 档前置（2026-09-24）：先验证 `install_offload_hook()` 已装。
#   为什么（docs/50-20 遗留 3）：hook 时序「真部署待验」；若未装，落盘违例账本
#   **恒空** ⟹ 会把「没装勾」**误读成「没换出」**（假 N/A）。
#   ⟹ 断言装在先；未装则显式 FAIL（不静默按"未换出"处理）。
if [ "${PROFILE}" = "offload" ] || [ "${PROFILE}" = "production" ]; then
  # ★★判据方式修正（2026-09-24，对抗审查抓到的 BLOCKER）：
  #   初版用 `env -u MOCK_AUTOLOAD python3 -c "..._offload_hook_installed"` 检查 ——
  #   **两处都错**：① hook 由 `sitecustomize.main()` 在 **`MOCK_AUTOLOAD=1` 时**安装
  #   （`sitecustomize.py:143`），剥掉该 env ⟹ hook 永远不会装 ⟹ 检查**恒 False**；
  #   ② 即便不剥，该检查跑在**新 python3 进程**里，而 hook 装在 **P/D 进程内**
  #   ⟹ 新进程读不到 ⟹ 仍恒 False。**两种环境下都恒 FAIL**（实测复现）。
  #   ✅ **正确做法 = 从 P/D 日志找证据**：hook 装失败时 sitecustomize 会打
  #      `[sitecustomize] offload hook install failed: ...`（`sitecustomize.py:146`）；
  #      该行**不出现**即表示安装路径没报错（MOCK_AUTOLOAD=1 时 sitecustomize 必跑）。
  _HOOK_ERR="$(grep -cE "offload hook install failed" \
                "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')"
  _AUTOLOAD_SEEN="$(grep -cE "mock_bootstrap|sitecustomize" \
                "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')"
  if [ "${_HOOK_ERR:-0}" -gt 0 ]; then
    record "offload hook 前置" "FAIL" "sitecustomize 报 offload hook 安装失败 ${_HOOK_ERR} 次（见 P/D 日志）⟹ 换出判据无法成立"
  elif [ "${_AUTOLOAD_SEEN:-0}" -gt 0 ]; then
    record "offload hook 前置" "PASS" "sitecustomize 已在 P/D 进程内执行（${_AUTOLOAD_SEEN} 行痕迹）且无 hook 安装失败 ⟹ offload hook 就位"
  else
    record "offload hook 前置" "NA" "P/D 日志未见 sitecustomize 痕迹 ⟹ 无法确认 hook 状态（如实标 NA，不假 PASS）"
  fi
fi

# ★★多请求（offload 档：4 MiB 小容量 + 16 请求，逼换出；其余档 = 1）
#   ★请求体必须小（mt=8）—— 大 max-tokens 会先撞 §2 跨块缺陷打死 P（见文件头注）。
# ★★`MOCK_OFFLOAD_DISTINCT_MARKS=1`（2026-09-30，仅 offload 档）：每请求**换前缀标记**
#   —— 见档 C 注释（同前缀 + prefix-caching + max-num-seqs=1 ⟹ 串行复用 ⟹ KV 不累积 ⟹
#   逼不出换出，旧档实测正是如此）。标记值 = `_REQ_MARK_BASE + i`（**纯数字**，避免
#   prompt 变长影响 token 几何；标记落在 prompt 末尾，使每个 prompt **不同**）。
# ★★★**第 5 轮实测修正（本处曾是真 bug）**：初版本分支把 `_body` **重建**为
#   `"Hello mock world ${_mark}"`（**丢弃** `REQ_BODY` 的长 prompt）⟹ 长 prompt
#   从未被使用 ⟹ 全部 5 轮 `prompt_tokens` **恒为 6**（< block_size 32）⟹
#   store 永不提交 ⟹ L5 恒 NA。★教训：**"设了长 prompt" ≠ "长 prompt 被发出去"**
#   —— 有分支重建 body 时必须确认它**保留了**前面的设置（同 sidecar 白名单教训的
#   同族：改一处设置点，须核所有**消费/覆盖**点）。修法 = 标记**拼接到 REQ_BODY
#   的 prompt 内**，而非另起一个短 prompt。
_REQ_MARK_BASE=1000
RESP=""
_i=0
while [ "${_i}" -lt "${PROFILE_REQ_COUNT}" ]; do
  if [ "${MOCK_OFFLOAD_DISTINCT_MARKS:-0}" = "1" ]; then
    # ★把标记**拼进**长 prompt 的**开头**（保留长 prompt！见上方修正注），
    #   而非另起短 prompt。标记在开头使 16 个 prompt 两两不同 ⟹ 不命中 prefix cache
    #   ⟹ KV 真累积 ⟹ 可越过 offload 池容量触发换出。
    _mark=$((_REQ_MARK_BASE + _i))
    _body="{\"model\":\"dsv4\",\"prompt\":\"${_mark} ${_LONG_A} ${_LONG_B}\",\"max_tokens\":${MAX_TOKENS},\"temperature\":0}"
  else
    _body="${REQ_BODY}"
  fi
  # ★超大 body（production 档 ≈50KB）走**文件**经 `--data-binary @file`：
  #   直接 `-d "${_body}"` 会把 ~50KB 塞进 argv，逼近 ARG_MAX 且在极端 prompt 下可能截断；
  #   小 body 仍走 `-d`（保持既有行为零变化）。
  # ★★B2（256K 邻域）超时可配（2026-10-22）：252K-token 长请求在 mock 的 Python 侧
  #   调度/记账开销下可能 >600s ⟹ 设 `MOCK_E2E_CURL_MAXTIME` 放大；默认 600 **零变化**。
  if [ "${#_body}" -gt 4096 ]; then
    printf '%s' "${_body}" > "${TMPDIR_E2E}/req_body.json"
    _r="$(curl -s --max-time "${MOCK_E2E_CURL_MAXTIME:-600}" "http://127.0.0.1:${ENTRY_PORT}/v1/completions" \
            -H 'Content-Type: application/json' --data-binary @"${TMPDIR_E2E}/req_body.json" 2>/dev/null)"
  else
    _r="$(curl -s --max-time 300 "http://127.0.0.1:${ENTRY_PORT}/v1/completions" \
            -H 'Content-Type: application/json' -d "${_body}" 2>/dev/null)"
  fi
  # 保留**最后一个**响应用于 L1 判定（前面请求成功 ⟹ 链路通）
  [ -n "${_r}" ] && RESP="${_r}"
  _i=$((_i + 1))
done
echo "---- 响应（共 ${PROFILE_REQ_COUNT} 次请求，显示末次）----"
echo "${RESP}" | head -c 2000; echo

# ★★解析**只取 stdout 的最后一行**（实测踩坑 2026-09-22）：mock 包在 import 时
#   会往 stdout 打 bootstrap banner（`[mock_bootstrap] C(host) 已加载…`），
#   若直接 `$(...)` 会**把 banner 当结果**（现象：completion_tokens 成了 banner 文本）。
#   ⟹ 用 `tail -n1` 取末行（结果永远打在末行）。
_parse_last() { tail -n1; }

_COMPLETION="$(printf '%s' "${RESP}" | python3 -c 'import sys,json
try:
    d=json.load(sys.stdin); print(d["usage"]["completion_tokens"])
except Exception: print(-1)' 2>/dev/null | _parse_last)"
_FINISH="$(printf '%s' "${RESP}" | python3 -c 'import sys,json
try:
    d=json.load(sys.stdin); print(d["choices"][0].get("finish_reason",""))
except Exception: print("")' 2>/dev/null | _parse_last)"
COMPLETION="${_COMPLETION##*[!0-9-]}"   # 只留数字（防残渣）
FINISH="$(printf '%s' "${_FINISH}" | grep -oE '[a-z_]+$' || true)"

# ---------- FI 模式（P1：注入 ⟹ 真源码按自己逻辑反应）----------
# ★判据（doc35 §8c / doc42 §5）：注入的是**硬件层表现**（返负值/超时/OOM/错位），
#   期望**真源码/业务**按它自己的逻辑反应 —— 即请求**不能**正常完成。
#   ⟹ `--expect fail` 时：请求失败或未产出正常 token 计数 == PASS（反应了）。
#   ★注意：mock **不**模拟 vllm 的重试/降级（契约 4）；若 vllm 自己重试成功，
#   则请求仍可能正常完成 —— 那种情况本层判 NA（"注入被上层消化"），不算 FAIL。
# ★★**PD 合一下 FI 一律 NA**（2026-09-22 P1 #156 补，对齐 doc42 §6.1 + SR19）：
#   FI-L1/L3 的注入点全在 **KV 传输链路**（`fake_engine.batch_transfer_sync_*` /
#   `FakeEvent`）；**合一下 KV 传输 0 笔**（E4 铁证：无 `--kv-transfer-config`）
#   ⟹ 那些函数**根本不被调用** ⟹ 注入不可能触发。**这不代表 mock 有缺陷**，
#   而是"该场景在本形态下**不存在**"。⟹ 必须**显式标 NA**（不得静默算 PASS/FAIL）。
if [ "${EXPECT}" = "fail" ] && [ "${MODE}" = "unified" ]; then
  record "FI 注入反应" "NA" "PD 合一无 KV 传输（E4 铁证 0 笔）⟹ FI 注入点（KV 链路）本形态不存在，判据不适用"
elif [ "${EXPECT}" = "fail" ]; then
  # ★★判据修正（2026-09-22 实测）：FI 的判据**不是**"HTTP 请求失败"，而是
  #   "**注入 ⟹ 真源码按自己逻辑反应**"（doc50-09 §3/§5）。实测 CP51 注入后：
  #   真源码 `mooncake_hybrid_connector.py:707` 记 `Mooncake transfer failed … ret=-1`
  #   并 `:712 raise RuntimeError`，但 **D 端随后回退重算**（真 vllm 行为）
  #   ⟹ HTTP 仍可能 200。若按"请求失败"判，会把**正确行为误判为 NA**。
  #   ⟹ 正判据 = 日志里出现**注入触发** + **真源码反应**（ERROR/raise 文本）。
  # ★★检测模式必须覆盖**所有**注入日志形态（实测踩坑 2026-09-22）：
#   ① `faults.tick`   → "第 N 次调用 <key> 注入故障（AT_CALL=N）"（如 CP51）
#   ② `faults.log_injected`（注入点自打）→ "注入 <name>：<detail>"
#      （如 CP53 "注入 mooncake_disconnect…" / CP55 "注入 silent_misalign…" / CP56）
#   初版只匹配 ① ⟹ CP53/CP55/CP56 被**误报"未触发"**（假 FAIL）。
#   ★两形态合并（`[a-z_]+` 已覆盖所有故障名 ⟹ 不必逐个列名）。
_INJ_FIRED="$(grep -cE "第 .* 次调用 .* 注入故障|注入 [a-z_]+" \
              "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')"
  # ★★"真源码反应"必须**同时**纳入**校验器违例**（2026-09-22 实测修正第二处）：
  #   FI-L3（数据态）注入的期望反应**不是**传输失败，而是 **CV1/CV4b 校验器报错**
  #   ——其文本是 `CV4b…非块边界` / `短搬` / `内容不一致` 等，**不在**传输类关键词里。
  #   故反应口径 = ①传输/运行时错误关键词 **或** ②校验器违例文本 **或**
  #   ③落盘违例账本（`MOCK_VIOLATION_LEDGER`，最直接可审计的证据）。
  # ★★**必须排除"注入点自打"的描述性日志**（2026-09-22 实测踩坑，重要）：
  #   `faults.log_injected` 打的 detail 里**本身就写着** "非块边界" / "CV4b 判据 2 应报"
  #   / "短搬" 等**判据名**（见 `fake_engine._inject_data_fault` 的 f-string）。
  #   若直接 grep 这些关键词，会把**注入自己的说明**当成"真源码反应" ⟹ **假 PASS**
  #   （实测 CP55：文本 2 命中 / 落盘违例 **0** ⟹ 根本没有校验器真的报错）。
  #   ⟹ 做法：① 先剔除含"注入点自打标记"的行（`注入 `/`应报`/`⟹`），再 grep 关键词；
  #     ② **落盘违例账本**是**最硬**的证据（真校验器 raise 时才写）。
  _strip_inj_log() {  # 过滤掉注入点自打的描述行（含 注入 / 应报 / ⟹ 的行）
    grep -vE "注入 [a-z_]+|应报|⟹|第 .* 次调用 .* 注入故障"
  }
  _REACTED_TXT="$( { _strip_inj_log < "${TMPDIR_E2E}/p.log"; _strip_inj_log < "${TMPDIR_E2E}/d.log"; } 2>/dev/null \
    | grep -cE "transfer failed|failed for request|RuntimeError|Traceback|ValidationError|HCCL_CHECK|out of memory|OOM|短搬|超搬|内容不一致|非块边界|越界写" )"
  # 落盘违例账本行数（校验器在独立进程内 ⟹ 进程内 _VIOLATIONS 外部读不到，靠落盘）
  _REACTED_LEDGER=0
  if [ -f "${MOCK_VIOLATION_LEDGER}" ]; then
    _REACTED_LEDGER="$(grep -c . "${MOCK_VIOLATION_LEDGER}" 2>/dev/null || echo 0)"
  fi
  _REACTED=$(( ${_REACTED_TXT:-0} + ${_REACTED_LEDGER:-0} ))
  if [ "${_INJ_FIRED:-0}" -gt 0 ] && [ "${_REACTED:-0}" -gt 0 ]; then
    # ★"触发 N 次"是**日志行数**（同一注入在 tick + log_injected 两形态各打一行，
    #   故单 worker 计 2）⟹ 只作"是否触发"的判据，**不代表注入事件个数**。
    record "FI 注入反应" "PASS" "注入触发 ${_INJ_FIRED} 行日志 + 真源码反应 ${_REACTED} 处（文本 ${_REACTED_TXT} / 落盘违例 ${_REACTED_LEDGER}）⟹ 真源码按自身逻辑反应"
  elif [ "${_INJ_FIRED:-0}" -eq 0 ]; then
    record "FI 注入反应" "FAIL" "注入**未触发**（env 未生效或注入点未被调用）⟹ 该注入点在真链上不可达"
  else
    record "FI 注入反应" "NA" "注入触发但未见真源码反应痕迹（可能被上层静默消化）"
  fi
fi

# ---------- ★defect 档：缺陷复现判据分离（2026-09-24）----------
# ★★为什么单独一档（doc42 / docs/50-16 §2）：`defect` 档**期望**请求失败
#   （长输出跨 `block_size(32)` 第二块边界 ⟹ 真源码 `IndexError` ⟹ EngineCore 死）。
#   ⟹ 判据与 regress 档**相反**，且**绝不共用**（防已知缺陷污染功能回归）。
# ★触发条件是「序列总长跨块」，与 max-model-len 无关（docs/50-16:237 实测 mt=64→500）。
if [ "${PROFILE}" = "defect" ]; then
  _DEF_HIT="$( { grep -cE "IndexError|out of bounds|is out of bounds for axis" \
                   "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}'; } )"
  if [ "${_DEF_HIT:-0}" -gt 0 ]; then
    record "L1 缺陷复现(defect)" "PASS" "跨块越界 IndexError 已复现（${_DEF_HIT} 处，与 docs/50-16 §2 一致）"
  else
    record "L1 缺陷复现(defect)" "FAIL" "未复现 IndexError（mt=${MAX_TOKENS}；期望跨块触发，见 docs/50-16 §2）"
  fi
  # defect 档下 L2/L4 的正常判据不适用（P 已死）
  record "L2 调用计数(门①)" "NA" "defect 档：EngineCore 已死，正常计数判据不适用"
  record "L4 数据正确性" "NA" "defect 档：请求未正常完成"
fi

# ---------- L1 功能正确 ----------
# ★FI 模式下（期望失败）L1/L2/L4 的"正常完成"判据**不适用** ⟹ 标 NA（不误报 FAIL）。
if [ "${PROFILE}" = "defect" ]; then
  :   # defect 档已在上方独立判定，此处跳过
elif [ "${EXPECT}" = "fail" ]; then
  record "L1 功能正确" "NA" "FI 模式：期望请求失败 ⟹ 正常完成判据不适用"
elif [ "${COMPLETION}" = "${MAX_TOKENS}" ] && [ "${FINISH}" = "length" ]; then
  record "L1 功能正确" "PASS" "completion_tokens=${COMPLETION}==max_tokens; finish_reason=length"
else
  record "L1 功能正确" "FAIL" "completion_tokens=${COMPLETION}（应 ${MAX_TOKENS}）; finish_reason=${FINISH}"
fi

# ---------- L2 调用计数（门①）----------
if [ "${PROFILE}" = "defect" ]; then
  :   # defect 档已在 L1 段独立判 NA
elif [ "${MODE}" = "unified" ]; then
  record "L2 调用计数(门①)" "NA" "PD 合一无 KV 传输（E4 铁证：0 笔）⟹ KV 笔数判据不适用"
elif [ "${EXPECT}" = "fail" ]; then
  record "L2 调用计数(门①)" "NA" "FI 模式：注入态下 KV 笔数判据不适用（重点看是否按注入反应）"
else
  # ★从**真源码日志**读本次传输笔数（不是 p4 账本 —— F53：C .so 接管后 p4 为 0）。
  #   真锚点 `mooncake_hybrid_connector.py:736`：每个 worker 传完打一行
  #   "KV cache transfer for request ..." ⟹ 行数 == 传输笔数 == TP。
  XFER="$(python3 - "$MOCK_E2E_D_LOG" <<'PY' 2>/dev/null | tail -n1
import sys
p = sys.argv[1] if len(sys.argv) > 1 else ""
n = 0
try:
    with open(p) as f:
        for line in f:
            if "KV cache transfer for request" in line:
                n += 1
except Exception:
    n = -1
print(n)
PY
)"
  # ★★期望笔数 = TP × 请求数（2026-09-28 修）：初版写死 `== TP`，仅在 **1 请求**时对
  #   （regress/defect/nonspec 档 REQ_COUNT=1 ⟹ 碰巧对）；`offload` 档 8 请求时实测 16 笔
  #   = 8×TP=2 ⟹ 被误报 FAIL。真契约：**每个请求每 rank 传 1 笔** ⟹ 期望 = TP*REQ_COUNT。
  # ★★再乘 PP（2026-10-20，task #419/C48-SMG）：P 侧开 PP 后，**每个 PP rank 的 prefill 段
  #    KV 各自传给 D** ⟹ 每请求每 (TP, PP) 对 1 笔（真源码日志实测：PP=4×TP=2×1 请求=8 笔
  #    == D 侧 8 行 "KV cache transfer"）。PP 默认 1 ⟹ 退回原式（零变化）。
  _PP="${MOCK_PP_SIZE:-1}"
  case "${_PP}" in
    ''|*[!0-9]*) _PP=1 ;;   # 非数字/空 → 保守按 1（PP 关）
  esac
  [ "${_PP}" -lt 1 ] && _PP=1
  EXP_XFER=$(( TP_SIZE * _PP * PROFILE_REQ_COUNT ))
  if [ "${XFER}" = "${EXP_XFER}" ]; then
    record "L2 调用计数(门①)" "PASS" "KV 传输 ${XFER} 笔 == TP(${TP_SIZE})×PP(${_PP})×请求(${PROFILE_REQ_COUNT})=${EXP_XFER}（源码静态推导值）"
  elif [ "${XFER}" = "-1" ] || [ -z "${XFER}" ]; then
    record "L2 调用计数(门①)" "NA" "未能从日志解析 KV 笔数（见 ${TMPDIR_E2E}/d.log）"
  else
    record "L2 调用计数(门①)" "FAIL" "KV 传输 ${XFER} 笔 != TP(${TP_SIZE})×PP(${_PP})×请求(${PROFILE_REQ_COUNT})=${EXP_XFER}"
  fi
fi

# ---------- L3 契约零违例（门②）----------
# ★读**落盘**违例账本（`hardening._violate` 在 `MOCK_VIOLATION_LEDGER` 设时写入）。
#   文件不存在 ⟹ 整个请求零违例（0 行）；读失败 ⟹ NA（不静默计 PASS）。
VIOL="$(python3 - "$MOCK_VIOLATION_LEDGER" <<'PY' 2>/dev/null | tail -n1
import sys
led = sys.argv[1] if len(sys.argv) > 1 else ""
if not led:
    print(-1)
else:
    try:
        with open(led) as f:
            print(sum(1 for ln in f if ln.strip()))
    except FileNotFoundError:
        print(0)          # 账本没被创建 = 零违例
    except Exception:
        print(-1)
PY
)"
if [ "${VIOL}" = "0" ]; then
  record "L3 契约零违例(门②)" "PASS" "校验器零违例（MOCK_VALIDATE=${MOCK_VALIDATE:-1}）"
elif [ "${VIOL}" = "-1" ]; then
  record "L3 契约零违例(门②)" "NA" "无账本可读（校验器未装？）"
else
  # ★违例**带证据**（kind + detail 摘要）——只报数字无法定位是"真缺陷"还是"假阳"。
  _VIOL_KINDS="$(python3 - "$MOCK_VIOLATION_LEDGER" <<'PY' 2>/dev/null | tail -n1
import sys, json
kinds = []
try:
    with open(sys.argv[1]) as f:
        for ln in f:
            if ln.strip():
                try:
                    d = json.loads(ln); kinds.append(str(d.get("kind", "?")))
                except Exception:
                    kinds.append("?")
except Exception:
    pass
print(",".join(kinds[:6]))
PY
)"
  record "L3 契约零违例(门②)" "FAIL" "发现 ${VIOL} 处违例（kind=${_VIOL_KINDS}）"
fi

# ---------- ★L7 大操作 watchdog（层 3「根治」探测，2026-10-12）----------
# ★为什么（主人 id:cgy8sl「要根治，后续还可能更新 vllm」）：层 1（`weight_fastload`
#   短路权重加载栈的 copy_/contiguous/empty_like）与层 2（`vllm_custom_ops` 按
#   `fake_impl` 自动绑假值）都是**主动拦截**，各靠一个判据覆盖**已知**形态；
#   未来 vllm 升级/补丁可能引入**新形态的"权重物化大真做"**，绕过这两个判据。
#   层 3 是**被动探测**：观测「单次操作真分配字节数 > 阈值」即落盘
#   （`MOCK_BIGOP_LEDGER`，**不 raise**），并用**层 1 同一判据**标 `in_wload_stack`。
# ★判据（关键）：**只看 `in_wload_stack=True` 的行**——
#   - 有 ⟹ 权重加载栈内出现超阈大真做 ⟹ **层 1/2 漏拦截**（正是要抓的"新形态"）⟹ FAIL；
#   - 无 ⟹ 超阈分配全在权重加载栈**外**（如 KV cache 真申请，主人裁定"真申请"）
#     ⟹ 属**合法**大分配 ⟹ PASS（只观测、不报警）。
# ★必须**区分**（否则 KV 真申请会被误报 FAIL）⟹ 本判据依赖 watchdog 落盘的
#   `in_wload_stack` 字段（`big_op_watchdog._record` 用 `weight_fastload.
#   in_weight_load_stack()` 判定）。
# ★信息充分性：账本文件不存在 ⟹ watchdog 未装/开关关 ⟹ NA（不静默计 PASS）。
_BIGOP_ALL="$( _grep_c '"event": *"big_op"' "${MOCK_BIGOP_LEDGER}" )"
_BIGOP_WLOAD="$( _grep_c '"in_wload_stack": *true' "${MOCK_BIGOP_LEDGER}" )"
if [ ! -f "${MOCK_BIGOP_LEDGER}" ]; then
  record "L7 大操作watchdog(层3)" "NA" "无账本（watchdog 未装或 MOCK_BIGOP_THRESH_BYTES<=0）⟹ 无法确认；★非静默 PASS（SR19）"
elif [ "${_BIGOP_WLOAD:-0}" -gt 0 ]; then
  # ★带证据：列出超阈且 in_wload_stack 的 op 名（定位层 1/2 漏了哪个形态）。
  _BIGOP_OPS="$(python3 - "${MOCK_BIGOP_LEDGER}" <<'PY' 2>/dev/null | tail -n1
import sys, json
ops = []
try:
    with open(sys.argv[1]) as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if d.get("in_wload_stack"):
                ops.append(f'{d.get("op","?")}({d.get("gib","?")}GiB)')
except Exception:
    pass
print(",".join(ops[:6]))
PY
)"
  record "L7 大操作watchdog(层3)" "FAIL" "权重加载栈内出现 ${_BIGOP_WLOAD} 次超阈大真做（op=${_BIGOP_OPS}）⟹ **层 1/2 漏拦截**（新形态权重物化，需补拦截）"
elif [ "${_BIGOP_ALL:-0}" -gt 0 ]; then
  record "L7 大操作watchdog(层3)" "PASS" "超阈大操作 ${_BIGOP_ALL} 次**全在权重加载栈外**（如 KV 真申请）⟹ 层 1/2 未漏（无新形态权重物化）"
else
  record "L7 大操作watchdog(层3)" "PASS" "零超阈大操作（阈值 ${MOCK_BIGOP_THRESH_BYTES}B）⟹ 无漏拦截"
fi

# ---------- ★L8 地址取址层「越界显式化」（层 L1，S4/S1-lite，2026-10-14）----------
# ★为什么（docs/50-32 §3.7 + 1x_31 对抗）：mock 的 CPU-等价 slot-mapping kernel
#   里 `bt[row_off + blk_idx]` 越界**只在"跨整表"时抛 numpy IndexError**，
#   **列越界静默**（实测 reqs=8/stride=2 时 7/8 静默读邻请求块）——UP-001 类缺陷
#   在放大几何下**静默通过**。L1 把"依赖几何的隐式越界"改成"显式判**列边界**
#   `0 <= blk_idx < stride`"（与几何无关），**只观测落盘、绝不 raise**
#   （真机 triton `tl.load` 越界是 UB、v0.30 是 mask other=0 返 0 ⟹ raise 会打死引擎）。
# ★判据（关键）：**读数落盘账本** `MOCK_OOB_L1_LEDGER`——
#   - 账本**不存在** ⟹ 检查未启用（`MOCK_OOB_STRICT` 未生效/进程未装）⟹ NA（不静默 PASS）；
#   - 账本**存在且零行** ⟹ 检查已跑完、几何合法（零越界）⟹ **PASS**；
#   - 账本**非零行** ⟹ 观测到 N 次列越界 ⟹ **FAIL**（真源码/几何产生越界槽位，
#     即 UP-001 类缺陷被 L1 抓到；★这正是本层的价值——把静默变可判）。
_OOB_L1_LEDGER="${MOCK_OOB_L1_LEDGER:-${TMPDIR_E2E}/oob_l1.jsonl}"
# ★三态判据（防假 PASS，见 `_oob_l1_heartbeat` 注释）：
#   ① 读数 `oob_l1`（真越界）> 0 ⟹ FAIL（UP-001 类缺陷被 L1 抓到）；
#   ② 无 `oob_l1` 但**有 `oob_l1_armed` 心跳** ⟹ 检查真在本进程跑过且零越界 ⟹ PASS；
#   ③ 连心跳都没有 ⟹ 未武装（env 没进到 worker）⟹ NA（★严禁误读成"零越界 PASS"）。
if [ ! -f "${_OOB_L1_LEDGER}" ]; then
  record "L8 地址越界显式(L1)" "NA" "无账本（MOCK_OOB_STRICT 未生效或进程未装 L1 检查）⟹ 无法确认；★非静默 PASS（SR19）"
else
  _OOB_L1_HIT="$( _grep_c '"event": *"oob_l1"' "${_OOB_L1_LEDGER}" )"
  _OOB_L1_ARM="$( _grep_c '"event": *"oob_l1_armed"' "${_OOB_L1_LEDGER}" )"
  if [ "${_OOB_L1_HIT:-0}" -gt 0 ]; then
    # ★带证据：列出越界版本与几何（定位是哪版 kernel、什么几何越界）。
    _OOB_L1_VER="$(python3 - "${_OOB_L1_LEDGER}" <<'PY' 2>/dev/null | tail -n1
import sys, json
vers = {}
try:
    with open(sys.argv[1]) as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if d.get("event") == "oob_l1":
                k = f'{d.get("ver","?")}'
                vers[k] = vers.get(k, 0) + 1
except Exception:
    pass
print(",".join(f"{k}x{v}" for k, v in vers.items()))
PY
)"
    record "L8 地址越界显式(L1)" "FAIL" "观测到 ${_OOB_L1_HIT} 次列越界（${_OOB_L1_VER}）⟹ kernel 产生越界槽位（UP-001 类）；★L1 把静默变可判（见 ${_OOB_L1_LEDGER}）"
  elif [ "${_OOB_L1_ARM:-0}" -gt 0 ]; then
    record "L8 地址越界显式(L1)" "PASS" "L1 检查**已武装**（${_OOB_L1_ARM} 行 oob_l1_armed 心跳）且零 oob_l1 行 ⟹ 本负载几何合法、无列越界"
  else
    record "L8 地址越界显式(L1)" "NA" "账本存在但**无武装心跳** ⟹ L1 检查未真跑（★可能因：env 未进 worker / slot-mapping kernel 未被调用 / 挂点被包进条件分支 ⟹ 心跳不写）；★非静默 PASS（SR19）"
  fi
fi

# ---------- ★L8b 显存搬运层「memcpy 观测」（层 L2，S5，2026-10-14）----------
# ★落点 = `mock_acl._acl_memcpy`（唯一使用者 `camem.py:27` = `CaMemAllocator.sleep/wake_up`）。
#   L2 把"裸 `ctypes.memmove` 零校验"（B4 盲区）改成"带**参数健全**（kind ∈ {0..4}
#   / count>=0 / count>0 时 dst,src 非零 / dst!=src）+ **可选容量界**（`MOCK_OOB_L2_REGIONS`）"
#   的观测层，**只观测落盘、绝不 raise、不改返回值**（同 L1 纪律）。
# ★★**诚实边界（SR19）**：当前 DSV4 部署下 `_acl_memcpy` **永不调用**（mock 对 camem
#   相关类 `raise NotImplementedError`「`npu_runtime.py:549-561`」+ `enable_sleep_mode`
#   默认 False「`vllm_src/vllm/config/model.py:297`」）⟹ 本门**恒 NA**（如实，非失败）。
#   本层为**未来模型变体（sleep-mode / NPUPluggableAllocator 路径）预留**
#   （主人 2026-10-14 裁定 id:dd07y5「后续我可以用其他模型来跑,可能就会走不同的逻辑」）。
# ★三态判据（同 L8，防假 PASS）：
#   ① 读数 `oob_l2` > 0 ⟹ FAIL（搬移参数畸/越界被 L2 抓到）；
#   ② 无 `oob_l2` 但有 `oob_l2_armed` 心跳 ⟹ 已武装且零违规 ⟹ PASS；
#   ③ 连心跳都无 ⟹ 未触发/未武装 ⟹ NA（★严禁误读成"零违规 PASS"）。
_OOB_L2_LEDGER="${MOCK_OOB_L2_LEDGER:-${TMPDIR_E2E}/oob_l2.jsonl}"
if [ ! -f "${_OOB_L2_LEDGER}" ]; then
  record "L8b 显存搬运观测(L2)" "NA" "无账本（MOCK_OOB_STRICT 未生效或进程未装 L2 检查）⟹ 无法确认；★非静默 PASS（SR19）"
else
  _OOB_L2_HIT="$( _grep_c '"event": *"oob_l2"' "${_OOB_L2_LEDGER}" )"
  _OOB_L2_ARM="$( _grep_c '"event": *"oob_l2_armed"' "${_OOB_L2_LEDGER}" )"
  if [ "${_OOB_L2_HIT:-0}" -gt 0 ]; then
    _OOB_L2_SUB="$(python3 - "${_OOB_L2_LEDGER}" <<'PY' 2>/dev/null | tail -n1
import sys, json
subs = {}
try:
    with open(sys.argv[1]) as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if d.get("event") == "oob_l2":
                k = f'{d.get("sub","?")}'
                subs[k] = subs.get(k, 0) + 1
except Exception:
    pass
print(",".join(f"{k}x{v}" for k, v in subs.items()))
PY
)"
    record "L8b 显存搬运观测(L2)" "FAIL" "观测到 ${_OOB_L2_HIT} 次搬运违规（${_OOB_L2_SUB}）⟹ memcpy 参数畸/越界（B4 盲区）；★L2 把裸 memmove 变可判（见 ${_OOB_L2_LEDGER}）"
  elif [ "${_OOB_L2_ARM:-0}" -gt 0 ]; then
    record "L8b 显存搬运观测(L2)" "PASS" "L2 检查**已武装**（${_OOB_L2_ARM} 行 oob_l2_armed 心跳）且零 oob_l2 行 ⟹ 本负载搬运参数健全"
  else
    record "L8b 显存搬运观测(L2)" "NA" "账本存在但**无武装心跳** ⟹ L2 落点未被触发（★当前 DSV4 部署 _acl_memcpy 永不调用，属预期）；★非静默 PASS（SR19）"
  fi
fi

# ---------- ★L8c 元素级取址层「异常可见性」（层 L3，S6，2026-10-14）----------
# 落点 = `torch.Tensor.__getitem__`（`triton_cpu_kernels.py` 的 `_install_getitem_hook`）。
# ★★判据形态 = **异常观测器**（`1x_36` A-1 决定性亲验）：**真 torch 在 `__getitem__`
#   内部先抛 `IndexError`** ⟹ "边界观测器"结构性不可达；本层 `try/except IndexError`
#   捕获后**记一次账再 re-raise**（保持真 torch 行为）。
# ★★诚实定位（★比 L2 更弱）：本层**不新增检测能力**（真 torch 已在报错），价值仅
#   "把已有异常落盘"；且 DSV4 默认路径 **无 D 源类实例**（真漏点全在 SFA/linear-attn，
#   均非 DSV4）⟹ 本层**无已知可触发路径**（需先启用未部署模型）。
# ★★**实测形态（2026-10-15，`--profile regress` 真跑）**：本门**实判 PASS**（非 NA）——
#   因 L3 的 `_install_getitem_hook` **有"安装即心跳"点**（`triton_cpu_kernels.py:199-203`），
#   worker 内 `mock_bootstrap.install()`（`sitecustomize.py:184`，`MOCK_AUTOLOAD=1`）即写
#   `oob_l3_armed` ⟹ **只要 hook 装上就判 PASS**（★与 L8b 的 NA 形成对照：L2 心跳只在
#   `_oob_l2_check` 内 ⟹ 落点不可达 ⟹ 永不写心跳 ⟹ NA）。
#   ★★**PASS 语义（必读，防误读；B-4 修正）**：PASS = **"L3 hook 已装上（异常观测器武装）"**。
#   ★**注意心跳语义**：`_oob_l3_armed` 由 `_install_getitem_hook` 在**装 hook 时写一次**
#   （`_OOB_L3_HEARTBEAT_DONE` 一次性幂等）⟹ 它**只证明"hook 装上"**，**不携带**"本负载
#   是否发生过 `tensor[k]` 索引"的信息 ⟹ **不得**据此声称"本负载零越界"（那半边无证据）。
#   ⟹ **不代表**"L3 真覆盖了 DSV4 越界"（DSV4 根本无 D 源类实例）；只证明 **hook 装上了**。
# 三态判据（防假 PASS，见 `_oob_l3_heartbeat` 注释）：
#   ① 读数 `oob_l3` > 0 ⟹ FAIL（元素级取址越界真发生被 L3 抓到）；
#   ② 无 `oob_l3` 但有 `oob_l3_armed` 心跳 ⟹ **hook 已装上** ⟹ PASS（★本层常规形态）；
#   ③ 皆无 ⟹ NA（hook 未装/未武装，如 `MOCK_AUTOLOAD` 或 `MOCK_OOB_STRICT` 未生效）。
_OOB_L3_LEDGER="${MOCK_OOB_L3_LEDGER:-${TMPDIR_E2E}/oob_l3.jsonl}"
if [ ! -f "${_OOB_L3_LEDGER}" ]; then
  record "L8c 元素级取址异常(L3)" "NA" "无账本（MOCK_OOB_STRICT 未生效或进程未装 L3 hook）⟹ 无法确认；★非静默 PASS（SR19）"
else
  _OOB_L3_HIT="$( _grep_c '"event": *"oob_l3"' "${_OOB_L3_LEDGER}" )"
  _OOB_L3_ARM="$( _grep_c '"event": *"oob_l3_armed"' "${_OOB_L3_LEDGER}" )"
  if [ "${_OOB_L3_HIT:-0}" -gt 0 ]; then
    record "L8c 元素级取址异常(L3)" "FAIL" "观测到 ${_OOB_L3_HIT} 次元素级取址越界（D 源类）⟹ tensor[k] 越界真发生；★L3 把已有异常落盘（见 ${_OOB_L3_LEDGER}）"
  elif [ "${_OOB_L3_ARM:-0}" -gt 0 ]; then
    record "L8c 元素级取址异常(L3)" "PASS" "L3 hook **已装上**（${_OOB_L3_ARM} 行 oob_l3_armed 心跳）且零 oob_l3 行；★**PASS 语义 = 异常观测器已武装（心跳只证明 hook 装上，不证明本负载发生过 tensor[k]），不代表覆盖 DSV4 越界**（DSV4 无 D 源类实例，本层为未来变体预留）"
  else
    record "L8c 元素级取址异常(L3)" "NA" "账本存在但**无武装心跳** ⟹ L3 hook 未装/未武装（★可能 MOCK_AUTOLOAD/MOCK_OOB_STRICT 未生效）；★非静默 PASS（SR19）"
  fi
fi

# ---------- ★L9 CV7-MTP 豁免观测（2026-10-15，任务 #357）----------
# 目的（主人 id:56ungp「看下是否会走到以及触发问题」）：把 CV7 维度① 的 **MTP 语义
#   豁免**（接收侧尾部多出 MTP 层组，2026-09-29 任务 #194 裁定）从"只进程内记账"
#   升级为"落盘可观测"⟹ E2E 能**区分**三态（violates doc42 §7 四态精神的反面：
#   "没触发" 与 "验证通过" 必须可区分）。
# ★三态判据（**严禁**"无行=PASS"）：
#   ① 有 `mtp_exempt` 行 ⟹ **PASS**「MTP 豁免路径**真被走到**」——接收侧尾部多出的
#      MTP 层组被豁免（P 传 n_remote 组 / D 收 n_local 组，差 == MTP 层数）；
#      ⟹ CV7 dim① 的豁免分支**已真覆盖**（本轮头号高价值覆盖点达成）。
#   ② 无豁免行、但有 `mtp_entry` 心跳 ⟹ **NA**「投机已启用且 CV7 dim① 真进入，
#      **但两侧组数恰好相等**（无尾部 MTP 组 ⟹ 无豁免）」——**有效覆盖（非"没走到"）**，
#      只是本负载形态未产生组数差；不判 FAIL，也不判 PASS（无豁免行即无豁免证据）。
#   ③ 两行皆无 ⟹ **NA**「本负载**未触发投机**（CV7 dim① 未进入 / 未启用 MTP）」
#      —— 与 (a)(b) 明确区分，非"没跑到门的静默 PASS"。
# ★账本由 `_note_mtp_exempt`（`mtp_exempt` 行）与 `note_mtp_entry`（`mtp_entry`
#   心跳）在设了 `MOCK_MTP_EXEMPT_LEDGER` 时写（真 P/D 进程内），E2E 读回。
_MTP_LEDGER="${MOCK_MTP_EXEMPT_LEDGER:-${TMPDIR_E2E}/mtp_exempt.jsonl}"
if [ ! -f "${_MTP_LEDGER}" ]; then
  record "L9 CV7-MTP豁免观测" "NA" "无账本（MOCK_MTP_EXEMPT_LEDGER 未生效或进程未装 CV7 结构校验）⟹ 无法确认；★非静默 PASS（SR19）"
else
  _MTP_EXEMPT_N="$( _grep_c '"event": *"mtp_exempt"' "${_MTP_LEDGER}" )"
  _MTP_ENTRY_N="$( _grep_c '"event": *"mtp_entry"' "${_MTP_LEDGER}" )"
  if [ "${_MTP_EXEMPT_N:-0}" -gt 0 ]; then
    record "L9 CV7-MTP豁免观测" "PASS" "MTP 豁免路径**真被走到**（${_MTP_EXEMPT_N} 行 mtp_exempt）⟹ CV7 dim① 豁免分支已真覆盖（接收侧尾部多出的 MTP 层组按 P 声明截齐，其余维度仍逐项强校验）"
  elif [ "${_MTP_ENTRY_N:-0}" -gt 0 ]; then
    record "L9 CV7-MTP豁免观测" "NA" "投机已启用且 CV7 dim① **真进入**（${_MTP_ENTRY_N} 行 mtp_entry 心跳），但**两侧组数恰好相等**（无尾部 MTP 组 ⟹ 无豁免）⟹ 有效覆盖形态，非"没走到"；★非静默 PASS（SR19）"
  else
    record "L9 CV7-MTP豁免观测" "NA" "无 mtp_exempt 亦无 mtp_entry ⟹ 本负载**未触发投机**（CV7 dim① 未进入 / 未启用 MTP）；★非静默 PASS（SR19）"
  fi
fi

# ---------- L4 数据正确性 ----------
# ★CV1-内容判据在真 P/D 进程内随每次 KV 搬移执行（MOCK_VALIDATE=1 ⟹ install() 装内容挂点）。
#   若内容不符，`cv1_content` 在**搬移现场** raise ⟹ 该请求会失败（不会拿到正常 token）。
#   ⟹ L4 的**显式判据** = "请求成功返回 + 零内容违例"（内容错必致请求异常）。
if [ "${PROFILE}" = "defect" ]; then
  :   # defect 档已在 L1 段独立判 NA
elif [ "${MODE}" = "unified" ]; then
  record "L4 数据正确性" "NA" "合一无 KV 传输"
elif [ "${EXPECT}" = "fail" ]; then
  record "L4 数据正确性" "NA" "FI 模式：期望请求失败 ⟹ 正常搬移判据不适用"
elif [ "${COMPLETION}" = "${MAX_TOKENS}" ] && [ "${VIOL}" = "0" ]; then
  record "L4 数据正确性" "PASS" "KV 真搬完成且零内容违例（CV1-内容 hook 在真进程内生效）"
else
  record "L4 数据正确性" "FAIL" "请求未成功或存在违例 ⟹ 内容比对未能证实一致"
fi

# ---------- ★offload 档：换出是否真发生（2026-09-24）----------
# ★判据实现路径（2026-10-13 L5 判据源根治，主代理亲验）：
#   ① ❌ **旧判据源（已废）= `MOCK_P4_LEDGER` 的 swap_blocks_batch 计数**：
#      真部署 bootstrap 加载 C 产物 `libvllm_ascend_C.so`
#      （`mock_bootstrap/bootstrap.py:77-90`），其 `TORCH_LIBRARY(_C_ascend, ops)`
#      在 `csrc/torch_binding.cpp:2993` **自己**把 `swap_blocks_batch` 注册在
#      `torch::kCPU` ⟹ **顶掉** mock `ops.py` 的 CPU 记账 impl；且 `bootstrap.py:108`
#      因 `_c_loaded=True` **跳过 C1** ⟹ `p4_ops.on_swap_blocks_batch` **从未注册**
#      ⟹ p4 账本对 swap_blocks_batch **恒 0** ⟹ 旧 L5 **假 NA**。
#      （旧注释「F53 不适用本 op」是**错的** —— 它假设 mock 真注册上了 CPU impl。）
#   ② ✅ **新判据源 = `MOCK_OFFLOAD_LEDGER`（exec 账本）**：
#      `hardening.install_offload_exec_hook()` 包装真源码搬运链**唯一执行入口**
#      `copy_blocks`（`npu_mem_ops.py:71`），**无条件**落盘
#      `{"op":"copy_blocks","n":..,"direction":..}`。★为什么可靠：它挂在真源码
#      **Python 函数**（不是被 C 产物顶掉的 op 记账层）⟹ 绕开 F53 短路。
#      ★结构性入口判据（CLAUDE.md 硬约束②），**非**名字清单。
#      ★探针亲验（2026-10-13）：真部署得 8 行 `copy_blocks(n=61,direction=1)`。
#   ③ 辅助证据：p/d.log 里 `AscendSimpleCPUOffloadConnector` /
#      `SimpleCPUOffloadNPUWorker` 启动行证明 offload 路径**已构造**
#      （与"是否换出"是两件事，须分开陈述）。
_OFF_LEDGER="${MOCK_OFFLOAD_LEDGER:-${TMPDIR_E2E}/offload_ledger.jsonl}"
if [ "${PROFILE}" = "offload" ] || [ "${PROFILE}" = "production" ]; then
  # ★2026-10-22 B2 修正（c48smg 变体判据对象错配）：卸载通路按 KV 变体分叉 ——
  #   c48smg 的卸载端是 **AscendStoreConnector**（KV JSON `consumer_is_to_put=true`，P 侧
  #   结构登记已装），**不是** SimpleCPUOffload 链；用 SimpleCPUOffload 关键词判 c48smg
  #   ⟹ 恒 0 行 ⟹ 假 FAIL"未启用"（probe 实测 p.log 12 行 CV8 挂点自打日志也不匹配该模式，
  #   因模式是 `...Connector/NPUWorker` 而自打行是 `SimpleCPUOffloadScheduler.build_connector_meta`）。
  #   ⟹ 分叉：c48smg ⟹ "卸载路径已构造" = AscendStore 结构登记痕迹；其余变体 ⟹ 原关键词。
  #   ★顶层脚本（非函数）不能 local —— 2026-10-22 full 实测踩到：`local _KV` ⟹
  #     `local: can only be used in a function` + `_KV: unbound` ⟹ set -u 中断全判定。
  _KV="$(printf '%s' "${MOCK_KV_CONNECTOR:-hybrid}")"
  # ★2026-10-22 B4-04 判据修复（plain 变体对象错配）：plain 分支在 mock_kv_transfer_config
  #   **单 MooncakeConnectorV1**、从不拼接 SimpleCPUOffloadConnector ⟹ 结构性无 offload 组件 ⟹
  #   L5 按变体 offload 语义显式 NA，而非 grep 不到 SimpleCPUOffload 痕迹判 FAIL（与 c48smg 同型）。
  _L5_PLAIN_NA="0"
  if [ "${_KV}" = "plain" ]; then
    _L5_PLAIN_NA="1"
    record "L5 offload 换出" "NA" "plain 变体（MOCK_KV_CONNECTOR=plain）结构性无 offload 组件（mock_kv_transfer_config plain 分支单 MooncakeConnectorV1、无 SimpleCPUOffloadConnector 拼接）⟹ offload 链不适用；★诚实 NA 不静默 PASS（SR19）"
  fi
  if [ "${_KV}" = "c48smg" ]; then
    _OFF_SEG_HIT="$(grep -cE "AscendStoreConnector 结构登记已装" \
                    "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')"
    _OFF_SEG_KIND="AscendStore"
  else
    _OFF_SEG_HIT="$(grep -cE "AscendSimpleCPUOffloadConnector|SimpleCPUOffloadNPUWorker" \
                    "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')"
    _OFF_SEG_KIND="SimpleCPUOffload"
  fi
  # 主判据：exec 账本里 copy_blocks 的调用笔数（头疼 ← 无条件落盘）
  _OFF_EXEC_HIT="$( _grep_c '"op": *"copy_blocks"' "${_OFF_LEDGER}" )"
  # 辅助：p4 账本（若某环境 C 产物未接管、mock 真注册，则此值也非 0）
  _OFF_P4_HIT="$( _grep_c '"op": *"swap_blocks_batch"' "${KV_P_LEDGER}" )"
  if [ "${_L5_PLAIN_NA:-0}" = "1" ]; then
    :  # plain 变体已显式 NA，跳过 offload 主判据链
  elif [ "${_OFF_EXEC_HIT:-0}" -gt 0 ]; then
    # 按方向细分：0=H2D（换入 NPU）/ 1=D2H（换出到 CPU）—— 方向语义（copy_backend.py:59-60）
    _OFF_D2H="$( _grep_c '"direction": *1' "${_OFF_LEDGER}" )"
    _OFF_H2D="$( _grep_c '"direction": *0' "${_OFF_LEDGER}" )"
    record "L5 offload 换出" "PASS" "offload **物理搬运**真执行 ${_OFF_EXEC_HIT} 笔（exec 账本 copy_blocks；D2H 换出 ${_OFF_D2H} / H2D 换入 ${_OFF_H2D}；p4 账本 ${_OFF_P4_HIT} 笔）⟹ 换出真发生（容量 ${MOCK_CPU_OFFLOAD_BYTES}B，${PROFILE_REQ_COUNT} 请求）"
  elif [ "${_OFF_SEG_HIT:-0}" -gt 0 ]; then
    record "L5 offload 换出" "NA" "offload/${_OFF_SEG_KIND} 路径已构造（${_OFF_SEG_HIT} 行启动日志）但 exec 账本零 copy_blocks ⟹ **物理搬运未执行**（★诚实 NA，不静默 PASS，SR19）。★判据源已修正（2026-10-13 根治）：不再依赖被 C 产物顶掉的 p4 账本，改真源码搬运入口 copy_blocks 的 exec 账本（${_OFF_LEDGER}，${_OFF_EXEC_HIT} 行）。★★此前 production 档实测（prompt_tokens=8401）已逼出**换出决策**（offload_decisions.jsonl 2 条 store#0/#1，各 61 块，CV8 零违例 ⟹ L6 PASS），若 exec 账本仍空 ⟹ **执行层（守护线程 store job）在 teardown 前未落地**，非决策缺失。★★档 C（42-token）根因：真源码 eager gate（manager.py:618-642）aligned_tok 恒 0 ⟹ scannable 恒空 ⟹ store 永不提交（真源码时序特性，mock 零干预）。★★c48smg 变体（AscendStore 卸载端）：store 通路物理搬运经 mock store 层执行，copy_blocks exec 账本口径不适用 ⟹ 本负载若 AscendStore 未触发 store/load ⟹ 如实 NA。**当前如实标 NA**（SR19）"
  else
    record "L5 offload 换出" "FAIL" "未见 offload 路径构造痕迹（${_OFF_SEG_HIT} 行）且无换出记录 ⟹ offload 未启用或配置未生效"
  fi

  # ---------- ★L6 offload 换出**决策**校验（CV8，2026-09-30/T4）----------
  # ★为什么要独立于 L5：L5 判的是"**换出通路有没有真跑**"（搬运层，p4 账本）；
  #   L6 判的是"**换出决策（决定换哪块、换到哪）是否自洽**"（决策层，CV8）。
  #   ★两者**可以独立成立**：即使本负载逼不出换出（L5 NA），CV8 挂点仍在
  #   `build_connector_meta` 出口观察**每次调度步的决策产物**（真源码 `manager.py:433-491`）。
  # ★数据源 = `MOCK_OFFLOAD_DECISION_LEDGER`（落盘 JSONL，跨进程可读）。
  # ★判据：① 账本非空 ⟹ 决策链真被观察（挂点真生效）；② 违例账本里**无**
  #   `CV8-offload-decision` 前缀 ⟹ 决策自洽（配对等长/无重复/不越界）。
  # ★信息充分性：挂点若未装上（真类不在/版本差异）⟹ 账本 0 行 ⟹ 如实标 NA，
  #   **不静默计 PASS**（SR19）。
  _CV8_ROWS="$( _grep_c '"event": *"offload_decision"' "${TMPDIR_E2E}/offload_decisions.jsonl" )"
  _CV8_VIOL="$( _grep_c 'CV8-offload-decision' "${TMPDIR_E2E}/violations.jsonl" )"
  # ★接线可见性（T4）：区分"挂点没装上" vs "装上了但本负载无决策"——
  #   否则两种情形都落同一个 NA，无法定位。
  _CV8_MOUNT="$( _grep_c 'CV8 offload 决策挂点已装上' "${TMPDIR_E2E}/p.log" "${TMPDIR_E2E}/d.log" )"
  if [ "${_CV8_VIOL:-0}" -gt 0 ]; then
    record "L6 offload 决策(CV8)" "FAIL" "CV8 换出决策自洽性违例 ${_CV8_VIOL} 条 ⟹ 决策层有缺陷（见 ${TMPDIR_E2E}/violations.jsonl）"
  elif [ "${_CV8_ROWS:-0}" -gt 0 ]; then
    record "L6 offload 决策(CV8)" "PASS" "CV8 观察到换出决策 ${_CV8_ROWS} 次且零自洽性违例（配对等长/无重复/不越界）"
  elif [ "${_CV8_MOUNT:-0}" -gt 0 ]; then
    record "L6 offload 决策(CV8)" "NA" "CV8 挂点**已装上**（${_CV8_MOUNT} 行装载日志）但决策账本 0 行 ⟹ 本负载未产生换出决策（与 L5 同源：eager gate 未开）；★判据自体由 T3 单测（22 用例）钉死；★非静默 PASS（SR19）"
  else
    record "L6 offload 决策(CV8)" "NA" "CV8 挂点装载痕迹与决策账本**均无** ⟹ 无法确认挂点状态（本机无 vllm 时挂点是 no-op）；★非静默 PASS（SR19）"
  fi
fi

# ---------- ★L10 AscendStore store/load 失败显式化（CV9，批次 B-B3/#445，2026-10-22）----------
# 判据（上游失败链亲验：写入 pool_worker.py:851/866/1233 + kv_transfer.py:943/959 →
#   计算入口 record_failed_blocks:1590 → 消费 pool_worker.py:1401 get_block_ids_with_load_errors
#   → recompute_scheduler.py:920 _handle_invalid_blocks 重算闭环）：
#   FAIL = 账本含 CV9-store-load-failure 违例（失败块越界/凭空）⟹ 失败链有缺陷
#   PASS = 账本含真实失败事件（store_load_failure / load_failure_ungathered /
#          recompute_invalid_blocks）且零 CV9 违例 ⟹ 失败已显式化且自洽
#   NA   = 仅安装心跳 ⟹ 挂点已装但本负载无 store/load 失败（诚实 NA，非静默 PASS）
#   NA2  = 心跳也无 ⟹ 无法确认挂点状态（非 c48smg / 进程未装 hook）
if [ "${_KV:-hybrid}" = "c48smg" ]; then
  _SFAIL_LED="${MOCK_ASCEND_STORE_FAIL_LEDGER}"
  if [ -f "${_SFAIL_LED}" ] && grep -q '"CV9-store-load-failure"' "${_SFAIL_LED}"; then
    _CV9_VIOL="$(grep -c '"CV9-store-load-failure"' "${_SFAIL_LED}")"
    record "L10 AscendStore失败" "FAIL" "CV9 store/load 失败显式化违例 ${_CV9_VIOL} 条（失败块越界或凭空）⟹ 失败链有缺陷（见 ${_SFAIL_LED}）"
  elif [ -f "${_SFAIL_LED}" ] && grep -qE '"event": "(store_load_failure|load_failure_ungathered|recompute_invalid_blocks)"' "${_SFAIL_LED}"; then
    _CV9_FAILN="$(grep -c '"event": "store_load_failure"' "${_SFAIL_LED}")"
    _CV9_CONSUMEN="$(grep -c '"event": "store_load_consume"' "${_SFAIL_LED}")"
    _CV9_RECN="$(grep -c '"event": "recompute_invalid_blocks"' "${_SFAIL_LED}")"
    record "L10 AscendStore失败" "PASS" "AscendStore load 失败显式化闭环**真发生**（失败 ${_CV9_FAILN} 条 / 消费 ${_CV9_CONSUMEN} / 重算 ${_CV9_RECN}）且零 CV9 违例"
  elif [ -f "${_SFAIL_LED}" ] && grep -q '"event": "store_load_failure_hook_installed"' "${_SFAIL_LED}"; then
    record "L10 AscendStore失败" "NA" "CV9 挂点**已装上**（心跳 ${_SFAIL_LED}）但本负载无 store/load 失败事件 ⟹ 失败链未触发、显式化路径未走；★非静默 PASS（SR19）"
  else
    record "L10 AscendStore失败" "NA" "CV9 账本与心跳均无（${_SFAIL_LED}）⟹ 无法确认挂点状态（进程未装 hook）；★非静默 PASS（SR19）"
  fi
fi

# ---------- ★nonspec 档：投机解码显式标注（2026-09-24）----------
# ★为什么（docs/50-18 §7 + SR19）：本次端到端为**非投机**形态；投机只覆盖到
#   docs/50-15 的 PARTIAL（MTP 权重名映射），`propose()` 端到端未覆盖。
#   ⟹ 必须**在输出层显式标 N/A**（不给假 PASS）；并行有独立评估任务（docs/50-22）。
if [ "${PROFILE}" = "nonspec" ]; then
  record "L5 投机解码" "NA" "本次端到端非投机形态（mock 未启用投机）；投机覆盖见 docs/50-15 PARTIAL + 并行评估 docs/50-22"
fi

# ---------- 汇总（逐项，不得静默计 PASS）----------
echo
echo "==================== 判定汇总（逐项）===================="
FAILED=0
for r in "${RESULTS[@]}"; do
  IFS='|' read -r layer verdict note <<< "${r}"
  printf '  %-22s %-5s %s\n' "${layer}" "${verdict}" "${note}"
  [ "${verdict}" = "FAIL" ] && FAILED=$((FAILED + 1))
done
echo "========================================================"
if [ "${FAILED}" -eq 0 ]; then
  echo "E2E 验收：全部项 PASS/NA（无 FAIL）⟹ exit 0"
  exit 0
else
  echo "E2E 验收：${FAILED} 项 FAIL ⟹ exit 1"
  exit 1
fi