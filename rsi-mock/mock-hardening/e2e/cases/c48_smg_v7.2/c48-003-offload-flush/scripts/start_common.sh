#!/bin/bash
# 容器内公共环境准备（P / D / proxy 三个启动脚本 source 本文件）。
#
# 设计依据：`docs/41_mvp_deployment.md` §3 / §4（注入顺序 2.1~2.8）。
#
# ★硬条件（主人 doc37 §11 K1）：
#   - 不影响生产（不动 dsv41-poc / bench_test / 19110-benchmark）
#   - 不真正调用 NPU 卡（不挂 /dev/davinci*）
#   - 纯 mock
#
# ★端口：doc41 原规划 8000 与生产 `dsv41-poc` 冲突（生产容器均 --network host）
#   ⟹ 改用高位 19200(P) / 19201(D) / 19202(proxy)。
set -euo pipefail

# ★仓根自推导（不是硬编码 /mock_910b）：脚本在 <仓根>/scripts/ 下 ⟹ 上跳一级即仓根。
#   显式传 MOCK_ROOT 时以传入值为准（容器里通常就是 /mock_910b，由部署挂载决定）。
_MOCK_ROOT_DEFAULT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOCK_ROOT="${MOCK_ROOT:-${_MOCK_ROOT_DEFAULT}}"
MODEL_PATH="${MODEL_PATH:-${MOCK_ROOT}/fake_weights/dsv4-w8a8}"
KV_P_PORT="${KV_P_PORT:-14001}"     # 高位，避开生产 40001
KV_D_PORT="${KV_D_PORT:-13000}"     # 高位，避开生产 30000
P_PORT="${P_PORT:-19200}"
D_PORT="${D_PORT:-19201}"
PROXY_PORT="${PROXY_PORT:-19202}"
# ★PD 合一实例端口（任务 #140，主人 2026-09-21 要求跑通 PD 合一推理）：
#   单实例同时做 prefill+decode，**不配置 kv-transfer-config** ⟹ KV 不外传。
UNIFIED_PORT="${UNIFIED_PORT:-19210}"

# mock 包 + 两个归档真源码进 PYTHONPATH（真源码优先于 pip 装的 vllm，
# 保证被测代码 = 本地归档基线，对齐 memory `mock_910b_use_local_archived_code`）
# ★MOCK_USE_REAL_MOONCAKE=1（mooncake_l1 layer2）：把真实 mooncake 的
#   `_mc_build/skb_install` 前置到最前 ⟹ vllm worker import 到真实 .so（非 mock 遮蔽）。
# ★MOCK_USE_ASC_DIRECT=1（mooncake_l1 batch3）：真实 mooncake **Ascend 直传面**
#   （AscendDirectTransport + adxl）前置 —— skb_install_asc 的 engine.so 内含
#   ascend_transport.so 依赖；硬件触达面（RDMA/片上网口/HBM）由
#   `_cann_fake/lib64` 的 fake 库（libascendcl+libllm_datadist+libmetadef+
#   libascend_hal）伪装。默认 0 零变化。
if [ "${MOCK_USE_ASC_DIRECT:-0}" != "0" ]; then
    export PYTHONPATH="${MOCK_ROOT}/_mc_build/skb_install_asc:${MOCK_ROOT}/mock_packages:${MOCK_ROOT}/vllm_src:${MOCK_ROOT}/vllm_ascend_src${PYTHONPATH:+:${PYTHONPATH}}"
    export MOCK_ASCEND_FAKE_NPU=1      # probe 伪装：PointerGetAttributes 判 DEVICE ⟹ transport 选 ascend
    # ★ASan 档运行期设置（主人 2026-11-05 [id:6fi4l3]：默认开，由测试层级决定）
    #   分层规则：查 mooncake 层问题 ⟹ MOCK_USE_ASC_DIRECT=1（本分支）⟹ ASan 默认生效；
    #            测 vLLM 上层问题 ⟹ 不走本分支 ⟹ ASan 自然不参与（零开销）。
    #   插桩是**编译期**完成的（_mc_build_asan + _cov_asan_install.sh install），
    #   这里只管运行期行为；未装 ASan 库时设这些 env 无害。
    #   显式关闭：MOCK_ASAN=0（查上层又恰好走了 asc 档时用）。
    if [ "${MOCK_ASAN:-1}" != "0" ]; then
        export MOCK_ASAN=1
        # log_path 决定报告落点（不设会打到 stderr 淹没业务日志）
        _ASAN_LOG_DIR="${MOCK_ASAN_LOG_DIR:-${MOCK_ROOT}/_longrun_asc/asan}"
        mkdir -p "${_ASAN_LOG_DIR}" 2>/dev/null || true
        # halt_on_error=0：**发现即记账，不打断业务**（主人目的是"发现更多问题"，
        #   若首个错误就 abort，一轮只能看到 1 个问题）。
        # detect_leaks=0：mock 进程长期常驻、大量池化缓存本就"故意不释放"，
        #   开 leaks 会在退出时刷出海量噪声掩盖真问题；需要查泄漏时显式
        #   MOCK_ASAN_DETECT_LEAKS=1。
        # symbolizer_path 用容器自带 llvm-symbolizer（若无则退化地址，仍可 addr2line）。
        export ASAN_OPTIONS="log_path=${_ASAN_LOG_DIR}/asan:halt_on_error=0:detect_leaks=${MOCK_ASAN_DETECT_LEAKS:-0}:abort_on_error=0:print_stacktrace=1:handle_segv=1"
        # ★★libasan 必须用 LD_PRELOAD 强制最先加载（2026-11-05 实测，不这么做必段错误）
        #   原理：ASan 靠**符号拦截器**接管 malloc/free/memcpy/...，要求 libasan 是进程内
        #         第一个装载的动态库。仅把 libasan 目录塞进 LD_LIBRARY_PATH **不够** ——
        #         engine.so 的 DT_NEEDED 链上有一大票真 CANN 库（libascendcl/libhccl_v2/
        #         libmsprofiler/libruntime ...，实测 ldd 40+ 项）会先于 libasan 被解析，
        #         插桩库的初始化跑在拦截器未就绪状态下 ⟹ **import 阶段直接 SIGSEGV**，
        #         或 ASan 自己报 `ASan runtime does not come first in initial library list`。
        #   实测对照（容器 mock-dsv4-mvp，完整 fake CANN 路径）：
        #         只进 LD_LIBRARY_PATH → rc=139 (core dumped)；PRELOAD 在首位 → 连跑 3 次 rc=0。
        #   ★注意：这里**只记录**路径，真正提到 PRELOAD 首位放在本文件末尾（F19 预载之后），
        #     否则持续被 _MOCK_F19_PRELOAD 前置挤到队尾 ⟹ 等于没 preload（本次踩过）。
        _LIBASAN="$(/usr/bin/g++ -print-file-name=libasan.so 2>/dev/null)"
        if [ -f "${_LIBASAN}" ]; then
            _ASAN_LIB_DIR="$(dirname "${_LIBASAN}")"
            case ":${LD_LIBRARY_PATH:-}:" in
                *":${_ASAN_LIB_DIR}:"*) ;;
                *) export LD_LIBRARY_PATH="${_ASAN_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
            esac
        else
            echo "[mock] WARN: MOCK_ASAN=1 但找不到 libasan.so ⟹ ASan 插桩库可能加载失败" >&2
            unset MOCK_ASAN
        fi
        export _MOCK_ASAN_LIBASAN="${_LIBASAN:-}"
        unset _LIBASAN _ASAN_LIB_DIR _ASAN_LOG_DIR
    fi
elif [ "${MOCK_USE_REAL_MOONCAKE:-0}" != "0" ]; then
    export PYTHONPATH="${MOCK_ROOT}/_mc_build/skb_install:${MOCK_ROOT}/mock_packages:${MOCK_ROOT}/vllm_src:${MOCK_ROOT}/vllm_ascend_src${PYTHONPATH:+:${PYTHONPATH}}"
else
    export PYTHONPATH="${MOCK_ROOT}/mock_packages:${MOCK_ROOT}/vllm_src:${MOCK_ROOT}/vllm_ascend_src${PYTHONPATH:+:${PYTHONPATH}}"
fi

# 假 .so：堵真 CANN runtime / HCCL（容器内现编的 aarch64 产物）
export HCCL_SO_PATH="${MOCK_ROOT}/mock_packages/fake_libhccl/libhccl.so"
# ★F19（2026-09-20）：三个 F19 组件的目录必须**排在 CANN 之前** ——
#   - fake_libtorch_npu：11 个 c10_npu::/at_npu:: 符号，顶替真 libtorch_npu.so
#     （真库参与即走 aclInit/LazySetDevice → 107001，无 /dev/davinci*）
#   - fake_libopapi：2502 个 aclnn* 空实现，供 EXEC_NPU_CMD 的 dlsym
#     （真 libcust_opapi.so 含手写 host 校验 + 真 kernel 调用，1x_19 实证）
#   - fake_libascendcl/acl_rt：CANN runtime 替身（阶段 2 既有）
#   - fake_libascend_hal（★B16，2026-10-10 v0.30 适配）：**纯依赖占位**。
#     v0.30 下真实 CANN toolkit 库链（liberror_manager.so → …）的 NEEDED 里有
#     `libascend_hal.so`，而它只存在于 devlib/ 下、不在任何搜索路径 ⟹ dlopen
#     失败 ⟹ glibc 回滚 ⟹ TLS 作废 ⟹ 下一次 pthread_create 触发
#     `dl-tls.c:618 listp != NULL` 断言（崩溃点 = mooncake_hybrid_connector 建
#     KVCacheSendingThread）。补此 stub 让依赖链闭合即可（详见该目录 C 注释）。
if [ "${MOCK_USE_ASC_DIRECT:-0}" != "0" ]; then
    # asc 档：`_cann_fake/lib64`（36 符号全量 libascendcl + libllm_datadist +
    # libmetadef + libascend_hal）最前，遮蔽下方旧 fake_libascendcl 8 符号版；
    # **skb_install_asc/mooncake 必须入列** —— ascend_transport.so 的真实 CANN
    # 版在 toolkit RPATH 里，LD_LIBRARY_PATH 前置才能命中我们编译的 Ascend 直传面。
    export LD_LIBRARY_PATH="${MOCK_ROOT}/_cann_fake/lib64:${MOCK_ROOT}/_mc_build/skb_install_asc/mooncake:${MOCK_ROOT}/mock_packages/fake_libtorch_npu:${MOCK_ROOT}/mock_packages/fake_libopapi:${MOCK_ROOT}/mock_packages/fake_libascendcl:${MOCK_ROOT}/mock_packages/fake_libascend_hal:${MOCK_ROOT}/mock_packages/fake_libacl_rt${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
else
    export LD_LIBRARY_PATH="${MOCK_ROOT}/mock_packages/fake_libtorch_npu:${MOCK_ROOT}/mock_packages/fake_libopapi:${MOCK_ROOT}/mock_packages/fake_libascendcl:${MOCK_ROOT}/mock_packages/fake_libascend_hal:${MOCK_ROOT}/mock_packages/fake_libacl_rt${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# ★F19：`libvllm_ascend_C.so`（真 host 逻辑 + CPU 双 key）的 NEEDED 里**没有**
#   `libascendcl.so`（`--unresolved-symbols=ignore-all` 让 as-needed 剔除了
#   `-lascendcl`）⟹ `aclGetRecentErrMsg` 等 acl 符号须**显式预载**。
#   同时预载假 libtorch_npu.so 保证 c10_npu:: 符号**先占位**（顺序敏感）。
#   ★仅当产物存在时预载（本机未编译时为空，不污染环境）。
_MOCK_F19_PRELOAD=""
if [ "${MOCK_USE_ASC_DIRECT:-0}" != "0" ]; then
    _MOCK_ASCENDCL_SO="${MOCK_ROOT}/_cann_fake/lib64/libascendcl.so"   # asc 档全量版
else
    _MOCK_ASCENDCL_SO="${MOCK_ROOT}/mock_packages/fake_libascendcl/libascendcl.so"
fi
for _so in "${MOCK_ROOT}/mock_packages/fake_libtorch_npu/libtorch_npu.so" \
           "${_MOCK_ASCENDCL_SO}" \
           "${MOCK_ROOT}/mock_packages/fake_libopapi/libopapi.so" \
           "${MOCK_ROOT}/mock_packages/fake_libopapi/libopapi_transformer.so" \
           "${MOCK_ROOT}/mock_packages/fake_libopapi/libcust_opapi.so"; do
    [ -f "${_so}" ] && _MOCK_F19_PRELOAD="${_MOCK_F19_PRELOAD:+${_MOCK_F19_PRELOAD}:}${_so}"
done
if [ -n "${_MOCK_F19_PRELOAD}" ]; then
    export LD_PRELOAD="${_MOCK_F19_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
unset _so

# ★★ASan 收尾：把 libasan + libstdc++ + libgcc_s 提到 LD_PRELOAD **最前三位**
#   （必须在 F19 预载之后做）。
#
#   ① 为什么 libasan 必须排第一：
#      ASan 硬要求它是进程内第一个装载的库；上面 F19 会把 5 个 fake 库前置，若
#      之前就把 libasan 放首位会被挤到队尾 ⟹ ASan 报 "does not come first" 或
#      插桩库初始化期 SIGSEGV。此处统一去重 + 提到首位，与前序段落顺序解耦。
#
#   ② ★为什么 libstdc++/libgcc_s 必须紧跟其后（2026-11-05 实测，血的教训）：
#      只 preload libasan 时，带 `MOCK_AUTOLOAD=1`（会 import 真 torch）跑任何
#      python 都会崩，ASan 自报：
#        CHECK failed: asan_interceptors.cpp:335
#        "((__interception::real___cxa_throw)) != (0)" (0x0, 0x0)
#      栈回溯指向 `c10::detail::torchCheckFail → at::accelerator::getDeviceIndex`。
#      根因：ASan 装 `__cxa_throw` 拦截器时要 `dlsym(RTLD_NEXT)` 找真实现，而
#      libstdc++ 在 libasan 之后才随 torch 一起延迟装载 ⟹ 装配期拿不到 ⟹ CHECK 直接死。
#      实测对照（PYTHONPATH 同 start_common.sh，MOCK_AUTOLOAD=1，只跑 print）：
#        LD_PRELOAD=libasan                          → rc=1 (CHECK failed)
#        LD_PRELOAD=libstdc++:libasan                → rc=1 (does not come first)
#        LD_PRELOAD=libasan:libstdc++                → rc=0 ✅
#        LD_PRELOAD=libasan:libstdc++:libgcc_s       → rc=0 ✅
#        LD_PRELOAD=libasan:5个fake库                → rc=0 ✅（不 import torch 时）
#      ⟹ 顺序固定为 libasan : libstdc++ : libgcc_s : <原有其余>。
#
#   ③ 关闭办法仍是 MOCK_ASAN=0（走非 asc 档测 vLLM 上层时本段根本不执行）。
if [ -n "${_MOCK_ASAN_LIBASAN:-}" ] && [ -f "${_MOCK_ASAN_LIBASAN}" ]; then
    _asan_first="${_MOCK_ASAN_LIBASAN}"
    for _cxx in "$(/usr/bin/g++ -print-file-name=libstdc++.so.6 2>/dev/null)" \
                "$(/usr/bin/g++ -print-file-name=libgcc_s.so.1 2>/dev/null)"; do
        [ -n "${_cxx}" ] && [ -f "${_cxx}" ] && _asan_first="${_asan_first}:${_cxx}"
    done
    _rest=""
    if [ -n "${LD_PRELOAD:-}" ]; then
        _old_ifs="${IFS}"; IFS=':'
        for _p in ${LD_PRELOAD}; do
            case "${_p}" in
                *"/libasan.so"|libasan.so|*"/libstdc++.so.6"|libstdc++.so.6|*"/libgcc_s.so.1"|libgcc_s.so.1) continue ;;
            esac
            _rest="${_rest:+${_rest}:}${_p}"
        done
        IFS="${_old_ifs}"
    fi
    export LD_PRELOAD="${_asan_first}${_rest:+:${_rest}}"
    unset _asan_first _rest _old_ifs _p _cxx
fi
unset _MOCK_ASAN_LIBASAN

# mock 水位（纯逻辑记账，不映射物理内存；见 doc29 C10）
export MOCK_NPU_MEM_GB="${MOCK_NPU_MEM_GB:-64}"

# glibc 分配器调参（#568）——★**默认关闭（2026-11-03 实测证伪）**。
#   原假设：worker 那 8 GB 匿名大段是 glibc arena 虚胖 ⟹ 调三个 env 压下去。
#   **实测推翻**（`malloc_info(0)` 对 RSS 7991 MB 的 worker）：
#       heap 从内核拿 (system current) = 618.6 MB
#       其中空闲 (total rest)         =  19.3 MB  (3.1%)
#       mmap 块合计                    =   0.0 MB
#   ⟹ glibc 只管 619 MB 且仅 3.1% 空闲；那 7+ GB 是 **torch CPU allocator 的
#   mmap 直映射**（绕过 malloc），**这三个 env 一个字都管不到**。
#   A/B 实测差异也只有 2%（那正是 arena 内还能松的极限）。
#   ⟹ 保留代码仅为可复现对照；**默认 `MOCK_MALLOC_TUNE=0`（关）**。
#   详见 memory `project/mock_910b_worker_anon_content.md` §第三波。
if [ "${MOCK_MALLOC_TUNE:-0}" != "0" ]; then
    export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
    export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
    export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-65536}"
fi

# ★端到端参数化（2026-09-24，对齐生产 pd-137；见 docs/50-19 §6 档位表）
#   下列 3 个 env 用于覆盖 `start_prefiller.sh`/`start_decoder.sh`/`start_unified.sh`
#   里的启动参数默认值；**由调用方（如 `e2e_acceptance.sh`）按档位导出**。
#   ★注意：`e2e_acceptance.sh --profile` 档位开关已实装（本 plan 任务 2）——
#     四档 `regress|defect|offload|nonspec` 会按档位导出本批 env
#     （含 ★D 侧独立 `MOCK_D_CPU_OFFLOAD_BYTES`，见 `docs/50-21` §4.1）。
#   ★默认值来源：`MOCK_MAX_MODEL_LEN`/`MOCK_MAX_NUM_SEQS` **逐字等于参数化之前的
#     字面量**（1024/2）⟹ 不设 env 时行为零变化；★**例外** = `MOCK_MAX_NUM_BATCHED_TOKENS`
#     已于 2026-10-01 由 256 **对齐生产 → 4096**（见下第 2 条）⟹ 该项**有意变化**，非零变化。
#   - MOCK_MAX_MODEL_LEN        ：序列长度上限。档 A/B/C/D 均用默认 1024
#                                 （★缺陷复现不靠改它 —— 见 docs/50-16 §2：跨块越界
#                                  的触发条件是「序列总长跨 block_size(32) 第二块边界」，
#                                  与 max-model-len 无关）。
#     ★2026-10-13 更新：新增 `--profile production`（档 G）抬到**生产值 262144**
#       （主人裁定放开 2026-09-28 的「262144 延后」）；★**放开理由** = 延后根因
#       （真源码跨块 `IndexError` 打死 D，`UP-001`）在 **v0.30 已被结构性消除**
#       （见 `docs/bugs/UP-007` §2/§2.5）。★默认仍 1024（本文件默认值零变化）。
#   - MOCK_MAX_NUM_BATCHED_TOKENS：chunked prefill 分块上限。
#     ★2026-10-01 对齐生产：默认 256 → **4096**（pd-137 实测值，见 `docs/50-19`
#       §6「确定对齐的参数」第 2 项）。理由 = 该值影响**调度批处理规模**
#       ⟹ 直接决定代码路径/循环次数（`docs/50-24`/`50-25` 记的还原度差异之一）。
#     ★副作用（须知）：4096 使单条序列**一步 prefill 吞完** ⟹ **更不容易**触发
#       offload 换出（换出需要"已完成整块 + 还有后续 token"的多步调度）。
#       ⟹ 逼换出改走 `MOCK_OFFLOAD_LAZY`（不依赖调度时序），见 `mock_kv_transfer_config`。
#   - MOCK_MAX_NUM_SEQS         ：并发序列数（生产 1）。
export MOCK_MAX_MODEL_LEN="${MOCK_MAX_MODEL_LEN:-1024}"
export MOCK_MAX_NUM_BATCHED_TOKENS="${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}"
export MOCK_MAX_NUM_SEQS="${MOCK_MAX_NUM_SEQS:-2}"

# ★P/D 分侧批深（2026-10-30，[id:d1tiwp] C48-SMG 分侧真值：P batched 6144/seqs 256，D batched 256/seqs 128）。
#   默认空 = 回退全局（MOCK_MAX_NUM_BATCHED_TOKENS/MOCK_MAX_NUM_SEQS），全局默认不变 ⟹ 零变化。
#   ★必要性：若只设全局 6144 ⟹ D 侧 max_num_batched_tokens=6144 会让 slot-mapping pad 段放大
#     （#558 已修的 4k→4096 pad 循环），重拖 decode；分侧才能同时 P 6144（prefill 高）× D 256（decode 稳）。
export MOCK_MAX_NUM_BATCHED_TOKENS_P="${MOCK_MAX_NUM_BATCHED_TOKENS_P:-${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}}"
export MOCK_MAX_NUM_BATCHED_TOKENS_D="${MOCK_MAX_NUM_BATCHED_TOKENS_D:-${MOCK_MAX_NUM_BATCHED_TOKENS:-4096}}"
export MOCK_MAX_NUM_SEQS_P="${MOCK_MAX_NUM_SEQS_P:-${MOCK_MAX_NUM_SEQS:-2}}"
export MOCK_MAX_NUM_SEQS_D="${MOCK_MAX_NUM_SEQS_D:-${MOCK_MAX_NUM_SEQS:-2}}"

# ★三基准对照（2026-10-30 校准，[id:2mvrkh]）：mock 启动参数以两套真实部署为准——
#   ① 137（DSV4 生产，`tb/golden/pd137_config/shell-validation.json` 亲验 argv，P/D 分侧）
#   ② C48-SMG（GLM-5.2-w4a8c8 生产，`docs/50-64` §三，P=prefill/D=decode）
#   ┌──────────────────────┬────────────────────┬──────────────────────┬────────────────────┐
#   │ 参数                 │ 137 P / D          │ C48-SMG P / D        │ mock 默认（本文件） │
#   ├──────────────────────┼────────────────────┼──────────────────────┼────────────────────┤
#   │ max-model-len        │ 262144 / 262144    │ 262144 / 262144      │ 1024（production档 262144）│
#   │ max-num-batched-tok  │ 4096 / 2048        │ 6144 / 256           │ 4096               │
#   │ max-num-seqs         │ 1 / 8              │ 256 / 128            │ 2                  │
#   │ gpu-memory-util      │ 0.95 / 0.95        │ 0.94 / 0.92          │ 0.5（★下方开关）    │
#   │ api-server-count     │ 4 / —              │ — / —                │ —（★下方开关）      │
#   │ kv-cache-memory-bytes│ 16GiB / —          │ — / —                │ —（★下方开关）      │
#   │ offload              │ P挂 192GiB / D裸    │ P AscendStore / D裸   │ P挂 10GiB / D裸     │
#   │ speculative          │ D mtp2 / —         │ P mtp1 / D mtp3      │ 关（MOCK_SPEC_CONF）│
#   └──────────────────────┴────────────────────┴──────────────────────┴────────────────────┘
#   ★137 P 侧 = MultiConnector{MooncakeHybrid + SimpleCPUOffload 192GiB}、DP4、TP2、EP；
#     D 侧 = 裸 MooncakeHybrid（不挂 offload，复现 137）、DP4、async-scheduling、
#     FULL_DECODE_ONLY 图化 + spec mtp2。★137 无 api-server-count 时不要传（D 无此键）。
#   ★全部 `MOCK_*` 开关默认值 = **零变化红线**；要 1:1 对齐由调用方（e2e_acceptance.sh
#     档位 / 基准 profile）按上面真值导出覆盖。

# ★gpu-memory-utilization 开关（2026-10-30 校准）：真值 137=0.95 / C48-SMG P 0.94·D 0.92，
#   mock 此前硬编码 0.5。参数化：默认 0.5 = 零变化（保持既有行为）；1:1 档设 0.95/0.94/0.92。
#   ★纯缩放参数（不改代码路径，只改显存预算），可安全覆盖。三脚本均引用本变量。
export MOCK_GPU_MEM_UTIL="${MOCK_GPU_MEM_UTIL:-0.5}"

# ★api-server-count 开关（2026-10-30 校准）：137 P 侧 = 4（D 侧无此键、勿传）。
#   默认空 = 不输出该 flag（零变化）；1:1 P 侧设 4。
#   ★vllm 通用参数（OpenAI 兼容 API worker 数），mock 侧不涉硬件，可安全透传。
export MOCK_API_SERVER_COUNT="${MOCK_API_SERVER_COUNT:-}"

# ★kv-cache-memory-bytes 开关（2026-10-30 校准）：137 P 侧 = 17179869184（16 GiB）直接指定
#   KV cache 预算（D 侧无）；mock 默认用 `MOCK_NPU_MEM_GB` 水位推导。默认空 = 不输出
#   （走水位推导，零变化）；1:1 P 侧设 17179869184 覆盖。
export MOCK_KV_CACHE_MEMORY_BYTES="${MOCK_KV_CACHE_MEMORY_BYTES:-}"

# ★CPU offload 二级缓存容量（SimpleCPUOffloadConnector 的 cpu_bytes_to_use）。
#   默认 10737418240 = 10 GiB（参数化之前的原值）；对齐生产 pd-137 时设
#   206158430208（192 GiB）；档 C「逼换出」设小值（如 2147483648 = 2 GiB）。
#   ★容量**不改代码路径**（同一个 connector），只影响换出触发时机。
export MOCK_CPU_OFFLOAD_BYTES="${MOCK_CPU_OFFLOAD_BYTES:-10737418240}"
export MOCK_HOST_ID="${MOCK_HOST_ID:-mock-199}"
export SOC_VERSION="${SOC_VERSION:-ascend910b1}"
# ★F7（2026-09-20 主人裁定方案 B）：告诉 triton 的 ascend 后端"架构已由 env 指定"，
#   使它**跳过** `self.utils.get_arch()` —— 那条路会现编一个 `npu_utils` C 扩展去
#   探测架构，需要 `ASCEND_HOME_PATH` 指向 CANN toolkit 且链 `libtorch_npu.so`，
#   在本容器（无真 NPU driver）必然失败。
#   真契约：`triton/backends/ascend/driver.py:233` `env_target = get_ascend_arch_from_env()`
#   → 非空则直接 `arch = env_target`（不调 get_arch）；该函数校验取值必须在
#   `valid_arch_list` 内（含 `Ascend910B1`）。
#   ★与 SOC_VERSION 同为 910B1，语义一致；**不触碰 CANN 工具链**（对齐"不加载 CANN"）。
export TRITON_ASCEND_ARCH="${TRITON_ASCEND_ARCH:-Ascend910B1}"
# 禁 torch 自动加载 device backend（避免真 torch_npu 描述符抢跑）
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
# ★vllm CLI 是新进程，主进程里的 install() 传不过去 ⟹ 靠 sitecustomize 在
#   解释器启动时自动 install（按 doc27 §2.5 / §R6 的"自动注入"方式）
export MOCK_AUTOLOAD=1

# ★F15（2026-09-20 主人裁定 A）：权重「零拷贝」——**模型权重不真申请/不真搬**。
#   v2 写满方案下 vllm 的 `expert_data.copy_(loaded_weight)` 真搬 ~516GB
#   ⟹ 启动卡住 30+ 分钟且挤占 199 生产内存。打开后只在**权重加载调用栈**里
#   短路该 copy（shape/dtype/**调用次数**全不变）。
#   ★**KV cache 不受影响**：主人要验卸载/传输，KV 必须真申请 + 真搬
#   （`initialize_kv_cache_tensors` 的 `torch.zeros(..., device=...)` 照常真分配，
#   约 32GB/实例；见 CLAUDE.md「权重与 KV cache 边界」段）。
#   设 0 可切回真搬路径做对照。
export MOCK_FAST_WEIGHT_LOAD="${MOCK_FAST_WEIGHT_LOAD:-1}"

# ★层 3「根治」探测（2026-10-12 主人 id:cgy8sl「要根治，后续还可能更新 vllm」）：
#   大操作 watchdog —— 被动观测「单次操作真分配字节数 > 阈值」即落盘
#   （**不 raise**，观察式），并用层 1 同一判据标 `in_wload_stack`。
#   层 1（`weight_fastload` 短路权重加载栈）+ 层 2（`vllm_custom_ops` 按 `fake_impl`
#   自动绑假值）都是**主动拦截**，各靠一个判据覆盖**已知**形态；未来 vllm 升级
#   可能引入新形态的"权重物化大真做"绕过它们 ⟹ 层 3 兜底探测。
#   ★默认**开启**（阈值 1 GiB；远大于正常激活/KV 单块 ~1.5MB，远小于权重单层 GB 级）。
#   ★**不误伤 KV 真申请**：KV 分配的调用栈**不在**权重加载栈内
#   （`initialize_kv_cache_tensors` 与 `load_weights` 链无交集）⟹ 落盘
#   `in_wload_stack=False` ⟹ E2E 门 L7 不报警。设 `MOCK_BIGOP_THRESH_BYTES=0` 关闭。
export MOCK_BIGOP_LEDGER="${MOCK_BIGOP_LEDGER:-/tmp/mock_bigop_ledger.jsonl}"
export MOCK_BIGOP_THRESH_BYTES="${MOCK_BIGOP_THRESH_BYTES:-1073741824}"

# ★#512 图化（docs/50-71）：MOCK_DECODE_GRAPH=1 时 execute_model 边界形态短路
# （首次捕获真跑 + 后续同形态返回捕获 output，CPU 帧≈0 → decode token/s 量级提升）。
# 默认 0 = 零行为变化（逐层跑原路径）；经 sitecustomize→install_model_fwd_context 自动生效。
export MOCK_DECODE_GRAPH="${MOCK_DECODE_GRAPH:-0}"

# ★E4-8（2026-09-21）：装阶段 5 **行为校验器**（门② 零违例的依据）。
#   装上后每个真请求的 KV 传输都会经 `mock_mooncake.contract.on_transfer` →
#   校验器；违例**先记账后 raise**（会阻断该请求，与真硬件遇异常失败同语义）。
#   ★为什么在真链路里监控得到：真连接器 `MooncakeConnectorWorker` 的 Python
#   逻辑一行未改地跑，但其 `TransferEngine` 被 mock 遮蔽为
#   `mock_mooncake.fake_engine` ⟹ 传输必经 `on_transfer`（容器内亲验）。
#   ★默认 1（E4-8 要求真 P/D 进程有监控点）；设 0 可关掉做对照实验。
export MOCK_VALIDATE="${MOCK_VALIDATE:-1}"

# ★门① 计数用的账本路径（JSONL）。校验器与 p4 记账都写这里，
#   便于请求后离线核对"调用次数 == 静态推导值"。
export MOCK_P4_LEDGER="${MOCK_P4_LEDGER:-/tmp/mock_p4_ledger.jsonl}"

# ★★L5 判据源根治（2026-10-13）：offload **物理搬运执行**落盘账本。
#   为什么需要独立账本：真部署 bootstrap 加载 C 产物 libvllm_ascend_C.so
#   （torch_binding.cpp:2993 自注册 swap_blocks_batch 的 torch::kCPU impl）
#   ⟹ **顶掉** mock p4_ops 记账 ⟹ MOCK_P4_LEDGER 对 swap_blocks_batch 恒 0
#   ⟹ L5 假 NA。修法 = mock_validate.install_offload_exec_hook() 包装真源码
#   搬运入口 copy_blocks，**无条件**落盘本账本 ⟹ L5 判据不再被 C 产物短路。
export MOCK_OFFLOAD_LEDGER="${MOCK_OFFLOAD_LEDGER:-/tmp/mock_offload_ledger.jsonl}"

mock_log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# ============================================================================
# KSM（内核同页合并）—— #569，2026-11-03 主人「KSM 由你来负责开启，放在启动脚本中」
# ============================================================================
# mock 进程侧由 `mock_torch_npu/ksm_hint.py` 给大块打 `MADV_MERGEABLE`（默认开）；
# **宿主侧**必须开 `/sys/kernel/mm/ksm/run`，两边缺一不可。
#
# ★★本容器内**写不了** KSM（2026-11-03 实测）：
#       sh: cannot create /sys/kernel/mm/ksm/run: Read-only file system
#   读得到（值与宿主同源）但写被拒（Docker 默认把 /sys 只读挂载）
#   ⟹ 启动脚本只能**检测并告警**，真正开启由宿主脚本 `scripts/ksm_up.sh` 完成。
#
# ⟹ 用法：宿主先跑 `bash mock_910b/scripts/ksm_up.sh`，再拉起本实例。
#
# ★★两条硬约束（2026-11-03 实测，都是踩过后修的）：
#   ① 本段必须在 `mock_log()` 定义**之后**——前置会在 set -euo pipefail 下
#      因「函数未定义」直接退出。
#   ② **必须写 stderr，绝不写 stdout**。`test_e2e_profiles.py` 有一大批用例的
#      契约是「source 本文件时 stdout 必须为空」（它们靠 stdout 捕获函数输出，
#      如 `test_cc_default_is_empty`）。本段最初用 `mock_log`（写 stdout）⟹
#      一口气打挂 136 个用例。告警本属 stderr 语义，改 `>&2` 即正确。
_ksm_log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
if [ "${MOCK_KSM_CHECK:-1}" != "0" ]; then
    _ksm_run="$(cat /sys/kernel/mm/ksm/run 2>/dev/null || echo "n/a")"
    if [ "${_ksm_run}" = "1" ]; then
        _ksm_sharing="$(cat /sys/kernel/mm/ksm/pages_sharing 2>/dev/null || echo 0)"
        _ksm_log "[KSM] 已开启（pages_sharing=${_ksm_sharing}），mock 大块将参与合并"
    elif [ "${_ksm_run}" = "0" ]; then
        _ksm_log "[KSM] ★未开启（run=0）—— mock 会照常打 MADV_MERGEABLE 标记，"
        _ksm_log "[KSM]   但宿主没开 KSM ⟹ **不会合并、零收益**。"
        _ksm_log "[KSM]   开启（在**宿主**执行，容器内无权写）："
        _ksm_log "[KSM]     bash mock_910b/scripts/ksm_up.sh"
        _ksm_log "[KSM]   （设 MOCK_KSM_CHECK=0 可静默此提示）"
    else
        _ksm_log "[KSM] 状态未知（读不到 /sys/kernel/mm/ksm/run=${_ksm_run}）"
    fi
    unset _ksm_run _ksm_sharing
fi

# ============================================================================
# KV connector 变体（P2 #159 / doc42 §6.3 D1.8）
# ============================================================================
#
# ## 为什么（三个 P2P connector 都在真源码里注册）
#
#   `vllm_ascend/distributed/kv_transfer/__init__.py:29-55` 注册三个 P2P connector：
#     - `MooncakeConnectorV1`        → `mooncake_connector.py`        类名 **`MooncakeConnector`**
#     - `MooncakeHybridConnector`    → `mooncake_hybrid_connector.py` 类名 **`MooncakeConnector`**
#     - `MooncakeLayerwiseConnector` → `mooncake_layerwise_connector.py` 类名 `MooncakeLayerwiseConnector`
#   ★注意**前两个的类名相同**（都是 `MooncakeConnector`）—— 区分靠**注册名/模块路径**
#   （`KVConnectorFactory.register_connector(name, module_path, class_name)`）；
#   **不能**按文件名猜类名（阶段 5 已有同类教训）。
#
# ## 数据流向差异（实测真源码）
#
#   - `mooncake_connector.py:962`        → `batch_transfer_sync_read`（**pull**）
#   - `mooncake_layerwise_connector.py:497/1908` → `batch_transfer_sync_write`（**push**）
#   ★mock engine（`mock_mooncake/fake_engine.py:827/856`）**两种都实现** ⟹ 三变体在引擎层均受支持。
#
# ## 取值语义
#
#   `MOCK_KV_CONNECTOR`：
#     - `hybrid`（**默认**）= `MultiConnector` 内层 hybrid，**是否再挂
#       `SimpleCPUOffloadConnector` 由侧别开关决定**（见下）；
#     - `plain`     = **裸** `MooncakeConnectorV1`（无 offload，验 plain 变体本身）；
#     - `layerwise` = **裸** `MooncakeLayerwiseConnector`（无 offload）。
#   ★非 `hybrid` 时走**裸 connector**（不带 offload）—— 目的是验"变体本身"，不被 offload 干扰。
#
# ## ★侧别感知的 offload 开关（2026-09-28，主人要求）
#
#   主人原话：「**特意没在 d 侧验证 offload。我需要 mock 方案支持 p d 分别开启
#   offload 的能力**」。背景：生产 `pd-137` 的 **D 侧是裸 `MooncakeHybridConnector`**
#   （**不挂 offload**），而 **P 侧三个实例都挂** `SimpleCPUOffloadConnector`
#   （192 GiB）；主人后续要做 **KV cache offload 的测试与验证**，
#   所以 mock 必须能**逐侧**开关，而不是"一刀切"。
#
#   ★为什么真源码做不到逐侧：`simple_cpu_offload_connector.py:98/113` 的构造判据是
#     `role == KVConnectorRole.SCHEDULER/WORKER`（**connector 角色**，全文件
#     `kv_role` 0 命中）⟹ offload **角色无感**，只要 `MultiConnector` 挂了它，
#     P 和 D **都会**跑整条 offload 链（这正是 mock 旧形态与 137 D 的差异）。
#
#   - `MOCK_OFFLOAD_P`（默认 `1`）= P 侧是否挂 offload；
#   - `MOCK_OFFLOAD_D`（默认 `0`）= D 侧是否挂 offload。
#   ★默认值 ⟹ **复现 137 形态**（P 挂 / D 不挂）；要验 D 侧 offload 时设
#     `MOCK_OFFLOAD_D=1` 即可（主人后续 offload 测试用）。
#   ★侧别怎么定：第 4 个位置参数 `side`（`p`/`d`）；**缺省时按 `kv_role` 推导**
#     （`kv_consumer` ⟹ D，否则 P）⟹ 旧的 3 参数调用（如既有静态测试）行为不变。
mock_kv_transfer_config() {  # $1=role(kv_producer|kv_consumer) $2=kv_port $3=engine_id [$4=side(p|d)]
    local role="$1" kvport="$2" eid="$3" side="${4:-}"
    local variant="${MOCK_KV_CONNECTOR:-hybrid}"
    # ★侧别推导（缺省时）：D 的唯一标识是 `kv_role=kv_consumer`（对齐 SR2）。
    if [ -z "${side}" ]; then
        case "${role}" in
            kv_consumer) side="d" ;;
            *)           side="p" ;;
        esac
    fi
    case "${side}" in
        p|P) side="p"; local _offload_enabled="${MOCK_OFFLOAD_P:-1}" ;;
        d|D) side="d"; local _offload_enabled="${MOCK_OFFLOAD_D:-0}" ;;
        *)
            mock_log "[FAIL] side 只能为 p/d（当前='${side}'）"
            return 2
            ;;
    esac
    # ★开关值只接受 0/1（与非法容量同理：拼错的值会静默改变挂载形态）。
    if [ "${_offload_enabled}" != "0" ] && [ "${_offload_enabled}" != "1" ]; then
        mock_log "[FAIL] MOCK_OFFLOAD_P/D 只能为 0 或 1（当前='${_offload_enabled}'）"
        return 2
    fi
    # ★数值校验（2026-09-24）：`_cpu_offload_bytes` 直接拼进 JSON，非法值会产出
    #   非法 JSON（如 "192 值" ⟹ 静默损坏配置，`vllm serve` 报错与根因相隔很远）。
    #   ⟹ 只接受纯数字，否则报错退出（对齐 `start_common.sh:177` 对非法变体的写法）。
    #   ★仅在本侧**真挂** offload 时校验（不挂时不进 JSON，校验无意义）。
    local _cpu_offload_bytes="${MOCK_CPU_OFFLOAD_BYTES:-10737418240}"
    if [ "${_offload_enabled}" = "1" ] && ! [[ "${_cpu_offload_bytes}" =~ ^[0-9]+$ ]]; then
        mock_log "[FAIL] MOCK_CPU_OFFLOAD_BYTES 必须为纯数字（当前='${_cpu_offload_bytes}'）"
        return 2
    fi
    # ★换出决策模式开关（2026-10-01，逼换出用；不改★禁改参数 `--block-size=32`）：
    #   真源码 `simple_cpu_offload_connector.py:77` `lazy_offload = bool(extra_config.get("lazy_offload", False))`
    #   ⟹ 走 `manager.py:493` `_prepare_lazy_store_specs`（free_block_queue 单遍游标推进），
    #   **不依赖调度步数** ⟹ 不受 `max_num_batched_tokens=4096`（一步吞完）影响，是干净的逼换出杠杆。
    #   默认 0 = eager（保持既有行为，零变化）。
    local _offload_lazy="${MOCK_OFFLOAD_LAZY:-0}"
    if [ "${_offload_lazy}" != "0" ] && [ "${_offload_lazy}" != "1" ]; then
        mock_log "[FAIL] MOCK_OFFLOAD_LAZY 只能为 0 或 1（当前='${_offload_lazy}'）"
        return 2
    fi
    local _offload_extra="\"cpu_bytes_to_use\": ${_cpu_offload_bytes}"
    if [ "${_offload_lazy}" = "1" ]; then
        _offload_extra="${_offload_extra}, \"lazy_offload\": true"
    fi
    # ★DP 联动（#378/#386 真跑暴露 2026-10-19）：KV Transfer 的 `prefill`/`decode`
    #   `dp_size` 必须 == `parallel_config.data_parallel_size`（`--data-parallel-size`），
    #   否则 vllm_ascend `/utils.py:1436-1448` `check_kv_extra_config` **启动前拦截**
    #   （P 侧查 `prefill`、D 侧查 `decode` —— 实测 `MOCK_DP_SIZE=2` 时两侧均报
    #   "conflicting data parallel size. Expected 2, but got 1"）。⟹ 由 `MOCK_DP_SIZE`
    #   推导：默认空/0 ⟹ 1（= 与改前**逐字相同**，红线达标）；非法值兜底 1
    #   （真正拦截在 `mock_dp_args`）。
    local _dp_size=1
    case "${MOCK_DP_SIZE:-}" in
        ''|0)              _dp_size=1 ;;
        [1-9]|[1-9][0-9]*) _dp_size="${MOCK_DP_SIZE}" ;;
        *)                 _dp_size=1 ;;
    esac
    # ★PP 联动（2026-10-20，tcPP 真跑暴露）：KV Transfer 的 `prefill` dict 的
    #   `pp_size` 必须 == P 侧 pipeline-parallel-size，否则 vllm_ascend 真源码
    #   `mooncake_hybrid_connector.py:1614`（`_prefill_pp_size = prefill_parallel_config.get("pp_size", 1)`）
    #   读到默认 1，与 P 侧 `--pipeline-parallel-size N` 不匹配 ⟹ 层切法校验
    #   `get_prefill_pp_indices:2073` 报 `len(partitions) does not match pp_size` 打死引擎。
    #   ★D 侧 **同样** 读 prefill dict（`KVCacheRecvingThread:454` 按 P 侧 PP 几何接收/拼接 KV）
    #   ⟹ 两侧 JSON 的 `prefill.pp_size` 都用全局 `MOCK_PP_SIZE` 归一化（两侧一致）。
    #   ★`decode` dict 恒 `pp_size: 1`：真源码 `:1623` `assert self._decode_pp_size == 1`
    #   （decode 侧恒不接 PP，对齐 137 真实形态）。
    local _pp_size=1
    case "${MOCK_PP_SIZE:-}" in
        ''|0|1)            _pp_size=1 ;;
        [1-9]|[1-9][0-9]*) _pp_size="${MOCK_PP_SIZE}" ;;
        *)                 _pp_size=1 ;;   # 非法值由 mock_pp_args 拦截，此处兜底
    esac
    # ★prefill/decode DP 解耦（C48-SMG 形态，2026-10-20）：C48-SMG 的 KV JSON 拓扑是
    #   `prefill.dp_size=4`（P 侧）、`decode.dp_size=16`（D 侧）两条不同值，而 mock 此前
    #   用单一 `_dp_size` 填两侧。新增两可选覆盖 env（缺省都取 `_dp_size` ⟹ 与改前逐字相同，
    #   红线零变化）：`MOCK_DP_PREFILL` / `MOCK_DP_DECODE`（纯数字，非法 rc=2）。
    local _dp_p="${MOCK_DP_PREFILL:-${_dp_size}}" _dp_d="${MOCK_DP_DECODE:-${_dp_size}}"
    if [ -n "${MOCK_DP_PREFILL:-}" ] && ! [[ "${MOCK_DP_PREFILL}" =~ ^[0-9]+$ ]]; then
        mock_log "[FAIL] MOCK_DP_PREFILL 必须为纯数字（当前='${MOCK_DP_PREFILL}'）"
        return 2
    fi
    if [ -n "${MOCK_DP_DECODE:-}" ] && ! [[ "${MOCK_DP_DECODE}" =~ ^[0-9]+$ ]]; then
        mock_log "[FAIL] MOCK_DP_DECODE 必须为纯数字（当前='${MOCK_DP_DECODE}'）"
        return 2
    fi
    # ★prefill `pp_layer_partition` 联动（C48-SMG 形态，2026-10-20）：C48-SMG 的 KV JSON
    #   `prefill.pp_layer_partition:"22,20,20,16"`（非均匀层切，kv_p2p plain `get_prefill_pp_indices:3754`
    #   用它做段数/和校验；不给则走 vllm 均匀切分 ⟹ 语义不 1:1）。mock 复用 `MOCK_PP_LAYER_PARTITION`
    #   （mock_pp_args/env 已校验过段数==PP_SIZE、和==NUM_LAYERS），仅在**显式给了层切法**时
    #   追加 JSON 字段（空=不输出 ⟹ argv 逐字零变化）；此处再兜底校验段数==PP_SIZE 防 JSON 非法。
    #   ★转义：JSON 里是字符串 ⟹ bash 变量里预拼好，避免二次展开踩引号坑。
    local _pp_partition_extra=""
    if [ "${_pp_size}" -ge 2 ] && [ -n "${MOCK_PP_LAYER_PARTITION:-}" ]; then
        # ★段数 = 逗号分隔字段数（用子 shell IFS 拆分，避免污染函数位置参数）。
        local _nseg
        _nseg=$(IFS=','; for _x in ${MOCK_PP_LAYER_PARTITION}; do echo x; done | wc -l)
        if [ "${_nseg}" -ne "${_pp_size}" ]; then
            mock_log "[FAIL] MOCK_PP_LAYER_PARTITION 段数(${_nseg}) 必须 == MOCK_PP_SIZE(${_pp_size})（当前='${MOCK_PP_LAYER_PARTITION}'）"
            return 2
        fi
        _pp_partition_extra=", \"pp_layer_partition\": \"${MOCK_PP_LAYER_PARTITION}\""
    fi
    case "${variant}" in
        hybrid)
            local _hybrid_sub
            _hybrid_sub="{\"kv_connector\": \"MooncakeHybridConnector\", \"kv_role\": \"${role}\",
         \"kv_port\": \"${kvport}\",
         \"kv_connector_extra_config\": {\"prefill\": {\"dp_size\": ${_dp_p}, \"tp_size\": ${TP_SIZE}, \"pp_size\": ${_pp_size}${_pp_partition_extra}},
                                        \"decode\":  {\"dp_size\": ${_dp_d}, \"tp_size\": ${TP_SIZE}, \"pp_size\": 1}}}"
            if [ "${_offload_enabled}" = "1" ]; then
                # ★默认形态（P 侧）：MultiConnector{ hybrid + CPU-offload }
                cat <<EOF
{
    "kv_connector": "MultiConnector",
    "kv_role": "${role}",
    "kv_port": "${kvport}",
    "engine_id": "${eid}",
    "kv_load_failure_policy": "${MOCK_KV_LOAD_FAILURE_POLICY:-fail}",
    "kv_connector_extra_config": {
      "connectors": [
        ${_hybrid_sub},
        {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both",
         "kv_connector_extra_config": {${_offload_extra}}}
      ]
    }
  }
EOF
            else
                # ★本侧不挂 offload（默认 D 侧 ⟹ 复现 137 D 的**裸 MooncakeHybridConnector**）
                cat <<EOF
{
    "kv_connector": "MooncakeHybridConnector",
    "kv_role": "${role}",
    "kv_port": "${kvport}",
    "engine_id": "${eid}",
    "kv_connector_extra_config": {"prefill": {"dp_size": ${_dp_p}, "tp_size": ${TP_SIZE}, "pp_size": ${_pp_size}${_pp_partition_extra}},
                                   "decode":  {"dp_size": ${_dp_d}, "tp_size": ${TP_SIZE}, "pp_size": 1}}
  }
EOF
            fi
            ;;
        plain)
            cat <<EOF
{
    "kv_connector": "MooncakeConnectorV1",
    "kv_role": "${role}",
    "kv_port": "${kvport}",
    "engine_id": "${eid}",
    "kv_connector_extra_config": {"prefill": {"dp_size": ${_dp_p}, "tp_size": ${TP_SIZE}, "pp_size": ${_pp_size}${_pp_partition_extra}},
                                   "decode":  {"dp_size": ${_dp_d}, "tp_size": ${TP_SIZE}, "pp_size": 1}}
  }
EOF
            ;;
        layerwise)
            cat <<EOF
{
    "kv_connector": "MooncakeLayerwiseConnector",
    "kv_role": "${role}",
    "kv_port": "${kvport}",
    "engine_id": "${eid}",
    "kv_connector_extra_config": {"prefill": {"dp_size": ${_dp_p}, "tp_size": ${TP_SIZE}, "pp_size": ${_pp_size}${_pp_partition_extra}},
                                   "decode":  {"dp_size": ${_dp_d}, "tp_size": ${TP_SIZE}, "pp_size": 1}}
  }
EOF
            ;;
        c48smg)
            # ★C48-SMG 组合形态（2026-10-20，主人 id:92y83g 配置包，docs/50-46）：
            #   `MultiConnector{ MooncakeConnectorV1(裸 plain, kv 主传输) + AscendStoreConnector(store 端) }`，
            #   对齐 GLM-5.2-w4a8c8 C48-SMG 生产 KV JSON：P 侧 AscendStore `consumer_is_to_load/put=true`、
            #   D 侧 false；`lookup_rpc_port=0, backend=mooncake`。
            #   ★P 侧 prefill dp=4 / D 侧 decode dp=16 由 `MOCK_DP_PREFILL`/`MOCK_DP_DECODE` 解耦提供
            #   （见上方 _dp_p/_dp_d 归一化；默认都取 _dp_size ⟹ 零变化）。
            #   ★顶层 MultiConnector 子连接器顺序：index 0 = MooncakeConnectorV1（KV 主传输）、
            #     index 1 = AscendStoreConnector（store 写读端；与 SimpleCPUOffloadConnector 并列关系，
            #     P 侧真跑时 KV 卸载决策走 store 而非杂散 CPU offload 链）。
            local _store_load="false" _store_put="false"
            case "${side}" in
                p|P) _store_load="true"; _store_put="true" ;;
            esac
            # ★C1 store/load 覆盖拍②（2026-10-23，任务 #452）：D 侧消费端 load 开关。
            #   D 侧 AscendStore `consumer_is_to_load=true` 才让 pool_scheduler.py:508 门
            #   （`kv_role==kv_consumer and not consumer_is_to_load ⟹ return 0,False`）放行
            #   can_load 评估 ⟹ 这是解锁 `KVCacheStoreRecvingThread._handle_request` 的唯一
            #   结构性前提（负载形态无关）。默认 0 不设 ⟹ 零变化红线（与 C48-SMG 生产 1:1 一致，
            #   D 侧 consumer_is_to_load 保持 false）。
            if [ "${MOCK_STORE_D_LOAD:-0}" = "1" ] && { [ "${side}" = "d" ] || [ "${side}" = "D" ]; }; then
                _store_load="true"
            fi
            # ★C1 store/load 覆盖拍①（2026-10-23，任务 #452）：load_async 开关（默认不设 ⟹
            #   零变化红线）；=1 ⟹ AscendStore extra_config 追加 load_async:true ⟹ D 侧启动
            #   kv_recv_thread（KVCacheStoreRecvingThread 消费线程），为 load 语义（前缀复用/
            #   external hit）预留可达门槛。AscendStore scheduler/worker 读
            #   `kv_connector_extra_config.load_async`（pool_scheduler.py:93 / pool_worker.py:135）。
            local _load_async_extra=""
            if [ "${MOCK_STORE_LOAD_ASYNC:-0}" = "1" ]; then
                _load_async_extra=', "load_async": true'
            fi
            cat <<EOF
{
    "kv_connector": "MultiConnector",
    "kv_role": "${role}",
    "kv_port": "${kvport}",
    "engine_id": "${eid}",
    "kv_load_failure_policy": "${MOCK_KV_LOAD_FAILURE_POLICY:-fail}",
    "kv_connector_extra_config": {
      "connectors": [
        {"kv_connector": "MooncakeConnectorV1", "kv_role": "${role}",
         "kv_port": "${kvport}",
         "kv_connector_extra_config": {"prefill": {"dp_size": ${_dp_p}, "tp_size": ${TP_SIZE}, "pp_size": ${_pp_size}${_pp_partition_extra}},
                                        "decode":  {"dp_size": ${_dp_d}, "tp_size": ${TP_SIZE}, "pp_size": 1}}},
        {"kv_connector": "AscendStoreConnector", "kv_role": "kv_consumer",
         "kv_connector_extra_config": {"lookup_rpc_port": "0", "backend": "mooncake",
                                        "consumer_is_to_load": ${_store_load}, "consumer_is_to_put": ${_store_put}${_load_async_extra}, "discard_partial_chunks": false}}
      ]
    }
  }
EOF
            ;;
        *)
            # ★未建模变体明确拒绝（见 docs/50-42 §三）：LMCacheConnectorV1 属
            #   vllm 官方 v1 connector 体系（需 lmcache 依赖）仍未建模；MooncakeStoreConnector/
            #   ascendlmcache 后端亦未建模。C48-SMG 用的 `AscendStoreConnector` **已受控建模**
            #   （2026-10-20，见 `c48smg` 分支：几何/声明登记 + P 侧 put + D 侧 load 语义对齐）。
            #   统一 rc=2 **启动前拦住**（不悄悄降级成别的 connector）。
            #   ★用 mock_log（stdout），与全文件其它 [FAIL] 校验一致（测试断言 r.stdout）。
            mock_log "[FAIL] 未知 MOCK_KV_CONNECTOR='${variant}'（可选 hybrid/plain/layerwise/c48smg；store/lmcache 仍未建模 —— LMCacheConnectorV1 属 vllm 官方 v1 connector 体系、MooncakeStoreConnector 属 ascend_store backend，均超 mock 当前 Mooncake 传输层；见 docs/50-42 §三）"
            return 2
            ;;
    esac
}

# ★== chunked-prefill 开关（2026-09-28，主人要求"开/关两条逻辑都覆盖"）==
#
# ## 为什么要做成开关（含一条**重要事实纠正**）
#
#   主代理先前的结论"137 四角色都不传 `--enable-chunked-prefill` ⟹ 137 是**关**的、
#   与 mock 分支不同" —— ★**是错的**。真源码事实：
#     - 不传该 flag 时，vllm **不是**设 False，而是取
#       `model_config.is_chunked_prefill_supported`（`arg_utils.py:2376-2378`）；
#     - 该属性对**生成式模型**（DSV4 即此类）**恒返回 True**
#       （`config/model.py:1805-1810`）。
#   ⟹ **137 不传 flag 时，chunked-prefill 实际是"开启"的**（靠 vllm 自动默认），
#     与 mock **显式传** flag 的**分支效果相同**；差别只在"显式 vs 隐式"。
#   ⟹ 所以这不构成"代码路径差异"，本开关的目的**不是"对齐差异"**，而是让
#     **显式开 / 显式关两条分支都能被覆盖到**（主人原话：「去掉和不去掉都测试覆盖到吧」
#     「反正 2 个逻辑都能覆盖到即可」）。
#
# ## 取值语义（`MOCK_CHUNKED_PREFILL`）
#   - `1`（**默认**）= 输出 `--enable-chunked-prefill`（显式开启，**保持 mock 现状**、
#     向后兼容；效果等同 vllm 对生成式模型的自动默认）；
#   - `0`            = 输出 `--no-enable-chunked-prefill`（**显式关闭** ⟹ 让
#     `vllm/v1/core/sched/scheduler.py:692` 的
#     `if (not enable_chunked_prefill and num_new_tokens > token_budget): break`
#     分支**可达**，从而能真覆盖"关闭"这条逻辑）；
#   - 其他值         = 报错 rc=2（对齐本文件既有开关风格，避免拼错值静默改变行为）。
#   ★注意：仅"关闭 + `num_new_tokens > token_budget`"才真进 `break`；默认
#     `max_num_batched_tokens`（2026-10-01 起 **4096**，此前 256）而 E2E 请求约 3 token
#     ⟹ 该分支**今日不可达**，
#     要真触发需**压低 `MOCK_MAX_NUM_BATCHED_TOKENS`**（见 `e2e_acceptance.sh` 的
#     `chunked_off` 档）。
mock_chunked_prefill_flag() {  # 无参；按 MOCK_CHUNKED_PREFILL 输出一个启动 flag
    local _on="${MOCK_CHUNKED_PREFILL:-1}"
    case "${_on}" in
        1) echo "--enable-chunked-prefill" ;;
        0) echo "--no-enable-chunked-prefill" ;;
        *)
            echo "[FAIL] MOCK_CHUNKED_PREFILL 只能为 0 或 1（当前='${_on}'）" >&2
            return 2
            ;;
    esac
}

# ============================================================================
# ★侧别感知的 `--additional-config`（2026-09-28，补 137 分侧差异）
# ============================================================================
#
# ## 为什么（与 `mock_kv_transfer_config` 的侧别开关同源理由）
#
#   生产 `pd-137` 的 `--additional-config` **P / D 两侧不是同一串**（亲验归档
#   `tb/golden/pd137_config/shell-validation.json` 的 `ranks[i].captured.argv`）：
#     - **P 侧**（`prefill`/`prefill_b`/`prefill_c` 三角色**全同**）：
#       `{"enable_cpu_binding":true,"enable_dsa_cp":true,"enable_flashcomm1":true}`
#     - **D 侧**（`decode`）：**另一组键**
#       `{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},
#         "enable_cpu_binding":true,"multistream_overlap_shared_expert":true,
#         "recompute_scheduler_enable":false}`
#   ★mock 旧形态：**三个启动脚本都硬编码了 P 侧那一串**（含 `start_decoder.sh`）
#   ⟹ D 侧实际跑的是 P 的配置 ⟹ 与 137 D **不同**（真差异，见 `docs/50-25` §3.2）。
#
# ## ★为什么这**不只是"参数不同"**（4 个键全改 Python 分支走向）
#
#   `recompute_scheduler_enable`  → `vllm_ascend/platform.py:689`（PD 分离 P 侧 `:699` 强制关）
#   `enable_npugraph_ex`          → `vllm_ascend/platform.py:595/626/640` + `ascend_config.py:493/643`
#   `enable_static_kernel`        → `ops/fused_moe/fused_moe.py:591` 的 `enable_npugraph_ex_static_kernel`
#   `multistream_overlap_shared_expert` → `ops/fused_moe/fused_moe.py:440`
#   `enable_dsa_cp`               → `ops/linear_op.py:555/674`
#   ⟹ 改它 = 改真 vllm 的执行分支 ⟹ 属"代码路径差异"，须能**逐侧**对齐。
#
# ## 取值语义（★两来源：env 覆盖 + 位置参数）
#
#   优先级：**env `MOCK_ADDITIONAL_CONFIG_SIDE` 若已设为 `p`/`d` ⟹ 用它**（可强制覆盖
#   调用方的侧别，便于做对照实验）；**否则用位置参数 `side`**（`p`/`d`）；
#   两者都缺 ⟹ 默认 `p`（向后兼容：旧调用点无 side 时行为同旧形态）。
#
#   `MOCK_ADDITIONAL_CONFIG_SIDE`：
#     - `p` / `d` = 强制该侧（**覆盖**位置参数）；
#     - `auto`    = 不覆盖，改用位置参数 `side`；
#     - 未设      = 不改写 ⟹ 用位置参数；
#     - 其他值    = rc=2（对齐本文件既有开关风格）。
#   ★位置参数 `side`（`p`/`d`）：`start_prefiller.sh` 传 `p`、`start_decoder.sh` 传 `d`、
#     `start_unified.sh` 传 `p`（合一无侧别，保持旧行为）⟹ **默认行为零变化**。
#
# ## ★★为什么只输出"纯 JSON"、不带 flag 名与引号（避免词拆分 bug）
#
#   初版让本函数输出**整段** `--additional-config '{"...": ...}'`，脚本里用
#   `ADD_CFG="$(mock_additional_config p)"` 再 `${ADD_CFG}` 展开 —— ★**这是错的**：
#   shell 对变量展开**不做词内引号解析**（只按 `$IFS` 拆分）⟹ 内嵌的 `'` 不被当作引号，
#   JSON 会被**拆成多个 argv**（亲验：`--additional-config` 后跟 `'{"ascend...":`），
#   vllm 收到非法 JSON ⟹ 服务起不来。原版之所以对，是因为**单引号字面量直写在 exec 行**，
#   由 shell 在解析期处理。
#   ⟹ 修法：本函数**只输出 JSON 文本本身**（无 flag 名、无外层引号），调用方写
#     `--additional-config "$(mock_additional_config d)"` —— 由**调用方的双引号**
#     保证整个 JSON 是**单个 argv**（对齐原版的语义）。
mock_additional_config() {  # [$1=side(p|d)]；输出 `--additional-config` 的**纯 JSON 值**
    local side="${1:-p}"
    local mode="${MOCK_ADDITIONAL_CONFIG_SIDE:-}"
    # ★env 覆盖：仅当设为 p/d 时生效；`auto`/未设 ⟹ 用位置参数。
    case "${mode}" in
        p|P|d|D) side="${mode}" ;;
        auto|"") : ;;   # 不覆盖，用位置参数
        *)
            echo "[FAIL] MOCK_ADDITIONAL_CONFIG_SIDE 只能为 p/d/auto（当前='${mode}'）" >&2
            return 2
            ;;
    esac
    # ★== 集群历史 8 键扩展（任务 #375 / G-ADDCONF，2026-10-16）==
    #
    #   动机（`docs/50-40` §2.2 / `docs/50-41` §三 G-ADDCONF）：集群历史 55 配置族的
    #   `additional-config` 共 12 键，mock 原先只接 137 的 P3/D4 键，**另有 8 键未接**：
    #     enable_sparse_sfa_c8 / enable_sparse_li_c8 / enable_mlapo /
    #     enable_mc2_hierarchy_comm / fuse_muls_add / enable_prefill_mc2 /
    #     enable_reduce_sample / weight_nz_mode
    #   ★8 键**全改真源码 Python 分支**（已亲验锚点，见 `docs/50-41` §三·补）：
    #     enable_sparse_sfa_c8      → device_op.py:472/592/1833（SFA 打包 KV，★与 L3 盲区同族）
    #     enable_sparse_li_c8       → device_op.py:586-596/1906
    #     enable_mlapo              → ascend_config.py:185 + mla_v1.py:758
    #     enable_mc2_hierarchy_comm → token_dispatcher.py:135-136 + platform.py:792
    #     fuse_muls_add             → ascend_config.py:657 + graph_fusion_pass_manager.py:69
    #     enable_prefill_mc2        → ascend_config.py:165 + ascend_forward_context.py:206
    #     enable_reduce_sample      → bincount.py:122 + vocab_parallel_embedding.py:312/317
    #     weight_nz_mode            → ascend_config.py:249 + batch_invariant.py:80
    #
    #   ★★开关设计（硬约束 `[id:cmh17z]`：改 mock 必须用开关、原逻辑零影响）：
    #     `MOCK_ADDITIONAL_CONFIG_EXTRA`（默认 0）——
    #       0（默认）：**不追加**这 8 键 ⟹ JSON 与既有形态**逐字相同**（默认零变化红线）；
    #       <JSON 片段>：把该片段**合并进**基础 JSON（键值任意，便于按用例传入真值）；
    #       用法示例：`MOCK_ADDITIONAL_CONFIG_EXTRA='{"enable_mlapo": true, "fuse_muls_add": false}'`。
    #     ★为什么用"片段合并"而非逐键开关：8 键取值在各配置族不同（有的 true 有的缺省），
    #       且要能相互独立组合 ⟹ 传整段最简、最贴集群真值、且**不引入 8 个新 env**。
    #     ★片段的 JSON 语法错误须在**本函数**拦住（rc=2），不能放行到 vllm（那会起不来）。
    local extra="${MOCK_ADDITIONAL_CONFIG_EXTRA:-0}"
    case "${extra}" in
        0|"")  # 默认：不追加（保持既有形态零变化）
            case "${side}" in
                p|P)
                    # ★P 侧三键（137 三 P 角色逐字一致；★与旧硬编码串**逐字相同**）
                    printf '%s' '{"enable_cpu_binding": true, "enable_dsa_cp": '"${MOCK_DSA_CP_ENABLE:-true}"', "enable_flashcomm1": '"${MOCK_FLASHCOMM1_ENABLE:-true}"'}' 
                    ;;
                d|D)
                    # ★D 侧四键（137 decode 逐字一致；★注意键集与 P **不同**，非超集）
                    printf '%s' '{"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, "enable_cpu_binding": true, "multistream_overlap_shared_expert": true, "recompute_scheduler_enable": false}'
                    ;;
                *)
                    echo "[FAIL] additional-config 的 side 只能为 p/d（当前='${side}'）" >&2
                    return 2
                    ;;
            esac
            ;;
        *)
            # ★扩展模式：把 extra 片段合并进基础 JSON（含侧别基础键）。
            #   ★★合法性校验（本函数内拦住，rc=2）——**三重**：
            #     (1) 形态须为 `{...}`（快速拦截明显非对象）；
            #     (2) **真 JSON 解析**（`python3 -c json.loads`）⟹ 拦尾逗号/引号错/非对象等；
            #         ★为什么必须真解析：仅查 `\{*\}` 形态**放得过** `{"a": 1,}`（尾逗号 ⟹
            #         合并后是非法 JSON ⟹ vllm 起不来，报错与根因相隔很远）。
            #     (3) 合并**结果**再解析一次（防 base+inner 拼接出非法 JSON）。
            #   ★依赖 `python3`：本仓容器/宿主均有（mock 全栈是 Python）。
            #   ★★**无 python3 时拒绝**（rc=2）——**不能**退化为"仅形态校验并放行"：
            #     形态校验过得了 `{"a": 1,}`（尾逗号）这类**非法 JSON** ⟹ 非法片段会被拼进
            #     argv、放行到 vllm（起不来，且报错与根因相隔很远）——恰是本校验本想防的失败
            #     模式。故 python3 缺失时**宁可拒绝**（用 EXTRA 就必须能校验；对齐硬约束
            #     「非法必须 rc=2」）。★实测踩坑（对抗审查 C-5）：`command -v python3` 假分支
            #     原为"放行"，`{"enable_mlapo": true,}` 无 python3 时 rc=0 且非法 JSON 进 argv。
            #   ★★**必须用干净解释器**（`env -u MOCK_AUTOLOAD -u PYTHONPATH`）——实测踩坑：
            #     本文件已 `export MOCK_AUTOLOAD=1` + 设 PYTHONPATH ⟹ 裸 `python3` 会触发
            #     mock bootstrap **把 banner 打到 stdout** ⟹ 污染本函数的 JSON 输出
            #     （调用方拿到的 JSON 前面多出 banner 行 ⟹ json.loads 炸）。故 `env -u` 剥掉
            #     （对齐 `docs/50-159` 教训「辅助 python3 必须干净解释器」）。
            case "${extra}" in
                \{*\}) : ;;   # 形如 {...}
                *)
                    echo "[FAIL] MOCK_ADDITIONAL_CONFIG_EXTRA 须为 JSON 对象片段（形如 {\"k\": v}），当前='${extra}'" >&2
                    return 2
                    ;;
            esac
            if ! command -v python3 >/dev/null 2>&1; then
                echo "[FAIL] MOCK_ADDITIONAL_CONFIG_EXTRA 需 python3 校验 JSON，但当前环境无 python3 ⟹ 拒绝放行（当前='${extra}'）" >&2
                return 2
            fi
            if ! env -u MOCK_AUTOLOAD -u PYTHONPATH python3 -c 'import json,sys; d=json.loads(sys.argv[1]); assert isinstance(d, dict)' "${extra}" >/dev/null 2>&1; then
                echo "[FAIL] MOCK_ADDITIONAL_CONFIG_EXTRA 不是合法 JSON 对象（尾逗号/引号错/非对象？），当前='${extra}'" >&2
                return 2
            fi
            # 基础键（按侧别）——与默认分支**逐字相同**，仅去掉外层花括号，便于合并。
            local base
            case "${side}" in
                p|P) base='"enable_cpu_binding": true, "enable_dsa_cp": '"${MOCK_DSA_CP_ENABLE:-true}"', "enable_flashcomm1": '"${MOCK_FLASHCOMM1_ENABLE:-true}" ;;
                d|D) base='"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, "enable_cpu_binding": true, "multistream_overlap_shared_expert": true, "recompute_scheduler_enable": false' ;;
                *)
                    echo "[FAIL] additional-config 的 side 只能为 p/d（当前='${side}'）" >&2
                    return 2
                    ;;
            esac
            # 去掉 extra 的外层花括号 ⟹ 拼成 `{base, extra_inner}`。
            # ★用纯 bash 参数展开去首尾 `{`/`}`：`#`/`%` 是最短前导/尾随匹配 ⟹ **只去首尾各一**
            #   （嵌套片段内部的花括号不动，已由 `test_..._merges_cluster_keys_into_*` 覆盖）。
            local inner="${extra#\{}"; inner="${inner%\}}"
            local merged="{${base}, ${inner}}"
            # ★(3) 合并结果再验一次（防 base+inner 拼出非法 JSON）；并**拒绝与基础键重名**。
            #   ★为什么也拒重名（对抗审查 C-6）：合并后同名键重复、`json.loads` 取**后者**
            #     ⟹ EXTRA 会**静默覆盖**基础键（实测 `EXTRA={"enable_cpu_binding": false}` 把
            #     P 侧 `enable_cpu_binding` 从 true 顶成 false，rc=0 无告警）——属**误用**
            #     （调用者以为是"追加"，实为"覆盖"）。本开关语义定为"**追加**集群键"，
            #     故重名 ⟹ rc=2，逼调用者显式处理。
            if ! env -u MOCK_AUTOLOAD -u PYTHONPATH python3 -c '
import json,sys
merged, base, inner = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.loads(merged)
assert isinstance(d, dict)
bk = set(json.loads("{" + base + "}").keys())
ik = set(json.loads("{" + inner + "}").keys())
dup = bk & ik
if dup:
    print("[FAIL] 与基础键重名（会静默覆盖）：" + ",".join(sorted(dup)), file=sys.stderr)
    sys.exit(9)
' "${merged}" "${base}" "${inner}" >/dev/null 2>&1; then
                echo "[FAIL] MOCK_ADDITIONAL_CONFIG_EXTRA 与基础键合并后非法 JSON 或与基础键重名，当前合并结果='${merged}'" >&2
                return 2
            fi
            printf '%s' "${merged}"
            ;;
    esac
}

# ★== 非 mtp 的三项 137 D 侧参数（2026-09-28，主人裁定"配置层都做"）==
#
#   137 D 侧有、mock 原先没有的三项**通用**启动参数（**均属 vllm 通用路径，不涉及
#   算子/mock 承载体**，故可安全做成开关）。★**真值逐字取自归档** `ranks[i].captured.argv`：
#     - `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'`
#     - `--async-scheduling`（无值 flag）
#     - `--model-loader-extra-config={"enable_multithread_load": true, "num_threads": 128}`
#       ★注意是 **`=` 连接**（`--opt={...}`），且真值 `num_threads=128`（**非**手写的小值）。
#   ★与 mtp（`--speculative-config`）**分开**：mtp 需 mock 补 NPU 假算子（另一条工作），
#     本批三项无此负担 ⟹ 独立开关、独立覆盖（见 `docs/50-25` §4.2 缺口 b）。
#   ★取值：`1` = 输出三项 137 真值；`0`（默认）= **不输出**，保持 mock 现状零变化；
#     其他值 = rc=2。
#   ★**为什么涉及 D 侧却放在"通用开关"里**：这三项的**取值本身与侧别无关**（是 vllm
#     通用参数，谁都能传），只是 137 **恰好只在 D 侧配了**；mock 里做成独立开关最简。
#
# ## ★★输出形式 = **每行一个 argv**（配合调用方 `readarray`，避免词拆分）
#
#   与 `mock_additional_config` 同理：**变量展开不做词内引号解析** ⟹ 若把
#   `--compilation-config '{"..."}'` 整段当一个字符串输出、再 `$VAR` 展开，JSON 会被拆开。
#   ⟹ 本函数**每行输出一个完整 argv**（flag 与其值同一行、无外层引号），调用方写：
#     `readarray -t EXTRA_ARGS < <(mock_extra_decode_args)` 然后 `"${EXTRA_ARGS[@]}"`
#   —— **逐个 argv 原样传递**，JSON 保持完整（亲验：`readarray`+`"${arr[@]}"` 保真）。
mock_extra_decode_args() {  # 无参；按 MOCK_EXTRA_ARGS 输出 137 D 侧三项参数（每行一 argv）
    local _on="${MOCK_EXTRA_ARGS:-0}"
    case "${_on}" in
        1)
            # ★逐字复刻 137 真值（`=` 形式与 `num_threads=128` 均照抄归档）
            printf '%s\n' '--compilation-config' \
                '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
                '--async-scheduling' \
                '--model-loader-extra-config={"enable_multithread_load": true, "num_threads": 128}'
            ;;
        0) : ;;  # 不输出（默认；保持 mock 现状）
        *)
            echo "[FAIL] MOCK_EXTRA_ARGS 只能为 0 或 1（当前='${_on}'）" >&2
            return 2
            ;;
    esac
}

# ★== C48-SMG 形态三个透传小键（2026-10-20，任务 #417 / 主人 id:92y83g 配置包 docs/50-46 §4-C）==
#   C48-SMG 生产 argv（P/D run_dp_template.sh）带三个 mock 未透传的键：
#     `--safetensors-load-strategy prefetch`（权重加载策略，P/D 都有）
#     `--compilation-config '{cudagraph_mode: FULL_DECODE_ONLY, cudagraph_capture_sizes: [...]}'`（仅 D 侧非 eager）
#     `--profiler-config '{"profiler":"torch", torch_profiler_dir, torch_profiler_with_stack:false}'`（P/D 都有）
#   ★纪律（同全文件）：默认 env 空 ⟹ 零输出 ⟹ argv 逐字零变化（红线）；
#     非法取值 ⟹ rc=2 前置拦截。
mock_safetensors_load_strategy() {  # 无参；按 MOCK_SAFETENSORS_LOAD_STRATEGY 输出 argv 对（每行一 argv）
    local _v="${MOCK_SAFETENSORS_LOAD_STRATEGY:-}"
    case "${_v}" in
        ""|"0") : ;;  # 不输出（默认；零变化）
        prefetch|disabled)
            printf '%s\n' '--safetensors-load-strategy' "${_v}" ;;
        *)
            echo "[FAIL] MOCK_SAFETENSORS_LOAD_STRATEGY 取值非法='${_v}'（可选 prefetch / disabled / 空）" >&2
            return 2
            ;;
    esac
}

mock_compilation_config() {  # 无参；按 MOCK_COMPILATION_CONFIG_JSON 输出 --compilation-config 的 argv 对
    local _v="${MOCK_COMPILATION_CONFIG_JSON:-}"
    if [ -z "${_v}" ] || [ "${_v}" = "0" ]; then
        return 0  # 不输出（默认；零变化）
    fi
    # ★JSON 合法性：用干净 python3 校验（避免 MOCK_AUTOLOAD banner 污染；失败 rc=2）。
    if ! MOCK_AUTOLOAD= PYTHONPATH= python3 -c 'import json,sys; json.loads(sys.stdin.read())' <<< "${_v}" 2>/dev/null; then
        echo "[FAIL] MOCK_COMPILATION_CONFIG_JSON 非法 JSON='${_v}'" >&2
        return 2
    fi
    printf '%s\n' '--compilation-config' "${_v}"
}

mock_profiler_config() {  # 无参；按 MOCK_PROFILER_CONFIG_JSON 输出 --profiler-config 的 argv 对
    local _v="${MOCK_PROFILER_CONFIG_JSON:-}"
    if [ -z "${_v}" ] || [ "${_v}" = "0" ]; then
        return 0  # 不输出（默认；零变化）
    fi
    if ! MOCK_AUTOLOAD= PYTHONPATH= python3 -c 'import json,sys; json.loads(sys.stdin.read())' <<< "${_v}" 2>/dev/null; then
        echo "[FAIL] MOCK_PROFILER_CONFIG_JSON 非法 JSON='${_v}'" >&2
        return 2
    fi
    printf '%s\n' '--profiler-config' "${_v}"
}

# ★== 覆盖采集专用：`--shutdown-timeout`（2026-11-04，任务 #572）==
#   ★为什么需要：vllm `--shutdown-timeout` 默认 **0 = abort**（arg_utils.py:1526-1530），
#     SIGTERM 后 `vllm.v1.utils.shutdown()` 的 `deadline = now + 0` ⟹ **立即**
#     `kill_process_tree()` SIGKILL 全部子进程 ⟹ coverage.py 的 atexit 钩子不执行
#     ⟹ **worker/EngineCore 的 .coverage 分片全部丢弃**（实测：P/D 10 个进程只落 6 个分片，
#     且落的都是不含业务的中间进程）。这是 model_runner_v1.py 覆盖率只有 6.3% 的真因。
#   ★纪律：默认空 ⟹ 零输出 ⟹ argv 逐字零变化（红线）；只允许正整数字面量。
#   ★只影响"怎么退出"，不影响任何业务语义，1:1 参数真值不受影响。
mock_shutdown_timeout_args() {  # 无参；按 MOCK_SHUTDOWN_TIMEOUT 输出 argv 对（每行一 argv）
    local _v="${MOCK_SHUTDOWN_TIMEOUT:-}"
    case "${_v}" in
        "") : ;;  # 不输出（默认；零变化）
        *[!0-9]*) echo "[FAIL] MOCK_SHUTDOWN_TIMEOUT 必须是正整数（当前='${_v}'）" >&2; return 2 ;;
        *)
            if [ "${_v}" -le 0 ]; then
                echo "[FAIL] MOCK_SHUTDOWN_TIMEOUT 必须 > 0（当前='${_v}'）" >&2
                return 2
            fi
            printf '%s\n' '--shutdown-timeout' "${_v}" ;;
    esac
}

# ★== served-model 元信息参数化（2026-10-20，任务 #417 / C48-SMG 形态）==
#   三脚本硬编码 `--served-model-name dsv4 --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4`。
#   C48-SMG（GLM-5.2-w4a8c8 生产）用 `--served-model-name glm-5 --tool-call-parser glm47 --reasoning-parser glm45`
#   （P0/D0 run_dp_template.sh 真值）。做开关透传（默认 = DSV4 值 ⟹ argv 逐字零变化红线）；
#   非法取值 rc=2。★tokenizer-mode 不动（GLM S6 实测 dsv4 模式的 tokenizer-mode 可启动，见 docs/50-39）。
mock_model_meta_args() {  # 无参；按 MOCK_SERVED_MODEL_NAME/MOCK_TOOL_PARSER/MOCK_REASONING_PARSER 输出 argv 对
    local _sn="${MOCK_SERVED_MODEL_NAME:-dsv4}"
    local _tp="${MOCK_TOOL_PARSER:-deepseek_v4}"
    local _rp="${MOCK_REASONING_PARSER:-deepseek_v4}"
    # ★白名单校验（仿 mock_cp_args 的 [] 白名单风格）：served-name 用 `${VAR:-dsv4}`
    #   取默认 ⟹ 空/未设恒为 dsv4（零变化），无需空检查；只校 parser 值。
    case "${_tp}" in
        deepseek_v4|glm47|glm45|qwen2|redis_chatgpt|auto) : ;;
        *) echo "[FAIL] MOCK_TOOL_PARSER 取值非法='${_tp}'（白名单：deepseek_v4/glm47/glm45/qwen2/redis_chatgpt/auto）" >&2; return 2 ;;
    esac
    case "${_rp}" in
        deepseek_v4|glm45|qwen2|None) : ;;
        *) echo "[FAIL] MOCK_REASONING_PARSER 取值非法='${_rp}'（白名单：deepseek_v4/glm45/qwen2/None）" >&2; return 2 ;;
    esac
    printf '%s\n' '--served-model-name' "${_sn}" '--tool-call-parser' "${_tp}" '--reasoning-parser' "${_rp}"
}

# ★== mtp 投机解码开关（`--speculative-config`，2026-09-28，任务 #194 / 第 2 项b）==
#
#   137 **只在 D 侧**配了投机（亲验归档：4 个 decode rank 全有、4 个 prefill rank 全无）
#   ⟹ 真值逐字取自 `ranks[i].captured.argv`：
#     `--speculative-config '{"num_speculative_tokens": 2,"method": "mtp", "enforce_eager":true}'`
#     ★注意真归档串**原样的空格与逗号位置**（`2,"method"` 无空格），本函数照抄。
#   ★**为什么 mtp 要独立开关 + 需 mock 补假算子**：启用后 D 侧会真跑
#     `DeepSeekV4MTP.forward()`（draft model 前向）⟹ 触发一整套 NPU op
#     （MLA/FusedMoE/hc_pre/hc_post），mock 必须先补齐这些算子的假实现
#     （见 `mock_torch_npu/npu_op_contracts.py`），否则真跑会炸。
#   ★取值：`1` = 输出 137 真值；`0`（**默认**）= 不输出（保持 mock 现状零变化）；
#     其他值 = rc=2。
#   ★输出 = **纯 JSON 值**（单 argv）⟹ 调用方写 `--speculative-config "$(mock_speculative_config)"`
#     （理由同 `mock_additional_config`：变量展开不做词内引号解析，带引号会拆散 JSON）。
# ★== speculative-config 扩展（任务 #379 / G-SPEC-EXT，2026-10-19）==
#
#   动机：既有 `MOCK_SPECULATIVE` 只支持 137 D 侧固定的 `{"num_speculative_tokens":2,
#   "method":"mtp","enforce_eager":true}`。wiki/255.4 采集到的真实部署还用了
#   `deepseek_mtp`/`eagle`/`eagle3`/`ngram`/`dspark` 等 method 与不同投机深度 ⟹
#   需要能按真实参数**透传完整 JSON** 的能力。
#
#   ★真源码事实（亲验 `vllm_src/vllm/config/speculative.py:34-70`）：v0.23 的
#     `SpeculativeMethod` 全集 = ngram / medusa / mlp_speculator / draft_model /
#     suffix / custom_class / ngram_gpu / deepseek_mtp / mimo_mtp / ... / eagle /
#     eagle3 / extract_hidden_states / dflash；**`dspark` 不在 v0.23**（生产新线
#     pd-158 用的 dspark 出自**更新的 vLLM**），故白名单含之但注明"本地不解析，
#     交由 vllm 裁决"。
#
#   ★开关设计（硬约束 `[id:cmh17z]`：改 mock 必须用开关、原逻辑零影响）：
#     `MOCK_SPEC_CONF`（默认空=不输出⟹零变化红线；**优先于 `MOCK_SPECULATIVE`**）——
#       <JSON 对象>：**原样透传**（保真用户 JSON），三重校验（同
#       `mock_additional_config` EXTRA：形态 {..} / **真 JSON 解析**（干净 python3）/
#       method∈白名单 且 num_speculative_tokens∈1..16）。校验失败 ⟹ rc=2 启动前拦住。
#       ★透传而非改写：用户 JSON 里的 `model`/`draft_tensor_parallel_size` 等
#       自由度留给用户，mock 不做降级。
#     `MOCK_SPECULATIVE`（既有）：
#       1 = 输出 137 D 侧 mtp 默认；0（默认）= 不输出。
#     ★优先级：`MOCK_SPEC_CONF` 非空 ⟹ 直接透传（不再看 MOCK_SPECULATIVE）。
mock_speculative_config() {  # [side:p|d]（可选；任务 #428 / C48-SMG 分侧投机）
    # 输出 `--speculative-config` 的**纯 JSON 值**。
    # 读取优先级：MOCK_SPEC_CONF_P/D（side 明确时）→ MOCK_SPEC_CONF（公共）→ MOCK_SPECULATIVE。
    local _side="${1:-}"
    local _conf="${MOCK_SPEC_CONF:-}"
    local _on="${MOCK_SPECULATIVE:-0}"
    # ★分侧优先（C48-SMG 生产形态：P `deepseek_mtp` num1、D `deepseek_mtp` num3，见 docs/50-46）：
    #   side 明确且分侧 env 非空 ⟹ 覆盖公共 env；分侧 env 空/未设 ⟹ 完全回落公共逻辑（零变化红线）。
    if [ "${_side}" = "p" ] && [ -n "${MOCK_SPEC_CONF_P:-}" ]; then
        _conf="${MOCK_SPEC_CONF_P}"
    elif [ "${_side}" = "d" ] && [ -n "${MOCK_SPEC_CONF_D:-}" ]; then
        _conf="${MOCK_SPEC_CONF_D}"
    fi
    if [ -n "${_conf}" ]; then
        # ★透传模式：完整 JSON 对象，原样输出。
        case "${_conf}" in
            \{*\}) : ;;   # 形如 {...}
            *)
                echo "[FAIL] MOCK_SPEC_CONF 须为 JSON 对象（形如 {\"method\": \"eagle\"}），当前='${_conf}'" >&2
                return 2
                ;;
        esac
        if ! command -v python3 >/dev/null 2>&1; then
            echo "[FAIL] MOCK_SPEC_CONF 需 python3 校验 JSON，但当前环境无 python3 ⟹ 拒绝放行（当前='${_conf}'）" >&2
            return 2
        fi
        # ★三重校验：真 JSON 解析 + method 白名单 + num_speculative_tokens 范围。
        if ! env -u MOCK_AUTOLOAD -u PYTHONPATH python3 -c '
import json, sys
d = json.loads(sys.argv[1])
assert isinstance(d, dict), "须 JSON 对象"
methods = {
    "mtp", "deepseek_mtp", "mimo_mtp", "mimo_v2_mtp", "glm4_moe_mtp",
    "glm4_moe_lite_mtp", "glm_ocr_mtp", "gemma4_mtp",
    "eagle", "eagle3", "extract_hidden_states", "dflash",
    "ngram", "ngram_gpu", "medusa", "mlp_speculator", "draft_model",
    "suffix", "custom_class",
    # 生产新线（v0.23 本地不解析，交由 vllm 裁决）
    "dspark",
}
if "method" in d:
    m = d["method"]
    assert isinstance(m, str) and m in methods, \
        "method=%r 不在白名单" % (m,)
if "num_speculative_tokens" in d:
    v = d["num_speculative_tokens"]
    assert isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 16, \
        "num_speculative_tokens=%r 须 1..16 的整数" % (v,)
' "${_conf}" >/dev/null 2>&1; then
            echo "[FAIL] MOCK_SPEC_CONF 校验失败（JSON 语法 / method 白名单 / num_speculative_tokens 范围），当前='${_conf}'" >&2
            return 2
        fi
        printf '%s' "${_conf}"
        return 0
    fi
    # ★P 侧不得响应 MOCK_SPECULATIVE（历史 137 语义：投机只在 D 侧配；C48-SMG 的 P 侧
    #   deepseek_mtp num1 走 MOCK_SPEC_CONF_P/公共 MOCK_SPEC_CONF 显式注入 ⟹ 保持零变化红线）。
    if [ "${_side}" = "p" ]; then
        return 0
    fi
    case "${_on}" in
        1) printf '%s' '{"num_speculative_tokens": 2,"method": "mtp", "enforce_eager":true}' ;;
        0) : ;;  # 不输出（默认；保持 mock 现状）
        *)
            echo "[FAIL] MOCK_SPECULATIVE 只能为 0 或 1（当前='${_on}'）" >&2
            return 2
            ;;
    esac
}

# ★== pipeline-parallel（PP）开关（任务 #376 / G1-PP / N2，2026-10-16）==
#
#   动机（`docs/50-40` §三 N2 / `docs/50-41` §三 G1-PP）：集群历史 55 配置族里有
#   **5 种 PP 层切法**（DSV4：`22,20,20,16` / `42,36` / `38,40` / `18,20,20,2` /
#   `10,12,8,12`；GLM：`22,20,20,16`(78 层)），而 mock 启动脚本**从未接 PP**
#   （`grep pipeline-parallel scripts/*.sh` 零命中）⟹ PP 属性是**结构性未接**的真缺口。
#
#   ★真源码事实（亲验）：`--pipeline-parallel-size` 是 vllm 通用 CLI 参数
#     （`vllm/engine/arg_utils.py:453/953/1963`；`parallel_config.pipeline_parallel_size`）；
#     `VLLM_PP_LAYER_PARTITION` 是 **vllm 官方 env**（`vllm/envs.py:51/826`），
#     形如 `"22,20,20,16"`（逗号分隔、各段=该 PP rank 承载的层数、**和 == 总层数**）。
#     PP>1 时 `use_pp=True`（`v1/core/sched/scheduler.py:250`）⟹ 改**调度分支** ⟹
#     属"代码路径差异"（同 additional-config 的判据），故须能**真接**。
#
#   ★★开关设计（硬约束 `[id:cmh17z]`：改 mock 必须用开关、原逻辑零影响）：
#     `MOCK_PP_SIZE`（默认 0）——
#       0（默认）：**不输出** `--pipeline-parallel-size`、不设 `VLLM_PP_LAYER_PARTITION`
#                 ⟹ 启动参数与既有形态**逐字相同**（默认零变化红线）；
#       N≥2      ：输出 `--pipeline-parallel-size N`；若同设 `MOCK_PP_LAYER_PARTITION`
#                 则导出之（该 env 由 vllm 自身读取，非本函数传参）。
#     `MOCK_PP_LAYER_PARTITION`（默认空）：仅当 **MOCK_PP_SIZE≥2** 时生效；
#       ★合法性自校验：逗号分隔的段数**必须 == MOCK_PP_SIZE**，且各段为正整数、
#         和 == `MOCK_PP_NUM_LAYERS`（若设了后者）。不符 ⟹ rc=2（**在启动前拦住**，
#         不放行到 vllm —— 错切法会让引擎起不来或静默错切）。
#     其他 MOCK_PP_SIZE 值（非整数 / 负数 / 1）⟹ rc=2。
#
#   ★输出形式 = **每行一个 argv**（对齐 `mock_extra_decode_args`）⟹ 调用方
#     `readarray -t PP_ARGS < <(mock_pp_args)` 再 `"${PP_ARGS[@]}"`，避免词拆分。
mock_pp_args() {  # [$1=side(p|d|u|空)]；按 MOCK_PP_SIZE 输出 `--pipeline-parallel-size N`（每行一 argv）
    # ★side=d（decode 进程）**恒不接 PP**：真源码 `mooncake_hybrid_connector.py:1623`
    #   `assert self._decode_pp_size == 1`（D 侧 PP 必须为 1）+ 137 真实 D 侧无 PP（`50-25`
    #   分侧画像）⟹ 全局 `MOCK_PP_SIZE` 只对 P 侧（prefill/unified）生效，对 D 侧无效。
    #   ★side=p/u/缺省 ⟹ 当前行为（向后兼容既有调用/测试）。
    local side="${1:-}"
    if [ "${side}" = "d" ]; then
        return 0
    fi
    local pp="${MOCK_PP_SIZE:-0}"
    case "${pp}" in
        0|"") : ;;   # 默认：不输出（保持既有形态零变化）
        [1-9]|[1-9][0-9]*)   # N≥1 的整数
            # ★层切法校验（仅当显式给了 MOCK_PP_LAYER_PARTITION）——**先校验后输出**，
            #   避免非法时已打出 argv（虽 rc=2 会让调用方中止，仍以先校验更干净）。
            local part="${MOCK_PP_LAYER_PARTITION:-}"
            if [ -n "${part}" ]; then
                # 段数必须 == PP size。
                local nseg
                nseg="$(awk -F',' '{print NF}' <<< "${part}")"
                if [ "${nseg}" != "${pp}" ]; then
                    echo "[FAIL] MOCK_PP_LAYER_PARTITION 段数(${nseg}) 必须 == MOCK_PP_SIZE(${pp})，当前='${part}'" >&2
                    return 2
                fi
                # 各段正整数 + 和（可选校验 vs MOCK_PP_NUM_LAYERS）。
                local sum
                sum="$(awk -F',' '{s=0; for(i=1;i<=NF;i++){ if($i !~ /^[0-9]+$/ || $i+0<=0){ print "BAD" > "/dev/stderr"; exit 3 } s+=$i } print s}' <<< "${part}")" || {
                    echo "[FAIL] MOCK_PP_LAYER_PARTITION 各段须为正整数，当前='${part}'" >&2
                    return 2; }
                local nl="${MOCK_PP_NUM_LAYERS:-}"
                if [ -n "${nl}" ] && [ "${sum}" != "${nl}" ]; then
                    echo "[FAIL] MOCK_PP_LAYER_PARTITION 各段和(${sum}) 必须 == MOCK_PP_NUM_LAYERS(${nl})，当前='${part}'" >&2
                    return 2
                fi
            fi
            if [ "${pp}" = "1" ]; then
                # PP=1 等价于不接 PP（vllm 默认即 1）⟹ 不输出，避免无谓 argv。
                :
            else
                printf '%s\n' '--pipeline-parallel-size' "${pp}"
            fi
            ;;
        *)
            echo "[FAIL] MOCK_PP_SIZE 须为非负整数（0=不接 PP），当前='${pp}'" >&2
            return 2
            ;;
    esac
}

# ★配套：把 `VLLM_PP_LAYER_PARTITION` 导出（仅当 MOCK_PP_SIZE≥2 且给了切法）。
#   ★**为什么单独一个函数而非在 `mock_pp_args` 里 export**：`mock_pp_args` 常被
#     `readarray < <(...)` 在**子 shell (进程替换)** 里调 ⟹ 它的 `export` **出不去**
#     （子 shell 环境不回流）⟹ 必须由**调用方脚本本体**直接调本函数（在当前 shell export）。
mock_pp_export_layer_partition() {  # [$1=side(p|d|u|空)]；PP≥2 且设了切法则 export VLLM_PP_LAYER_PARTITION
    # ★★本函数**恒返回 0**（关键）：调用方脚本是 `set -e`，若本函数返回非零会**直接中止脚本**
    #   （实测踩到：`[ -n "${part}" ] && export` 在 part 为空时整条返回 1 ⟹ export 助手
    #   一被调用就打死启动脚本，rc=1 且不 exec vllm）。故**每条路径显式 `; return 0`**。
    # ★side=d（decode 进程）恒不 export：decode 侧不接 PP（见 `mock_pp_args` 注释），
    #   层切法 env 只放给 P 侧（prefill/unified）。
    local side="${1:-}"
    local pp="${MOCK_PP_SIZE:-0}"
    local part="${MOCK_PP_LAYER_PARTITION:-}"
    case "${side}" in
        d) return 0 ;;
    esac
    case "${pp}" in
        0|""|1) : ;;
        [1-9]|[1-9][0-9]*)
            if [ -n "${part}" ]; then export VLLM_PP_LAYER_PARTITION="${part}"; fi
            ;;
        *) : ;;   # 非法值由 mock_pp_args 报错，此处不重复报
    esac
    return 0
}

# ★== kv-cache-dtype 开关（任务 #377 / G-KVDTYPE，2026-10-19）==
#
#   动机（`_wiki_explore/mock_gap_matrix.md` §一 / §五）：wiki 主力 + 255.4 素材多次出现
#     `--kv-cache-dtype turboquant_4bit_nc`（GLM-5.2×910C）与 `fp8_e4m3`（MooncakeStore GLM），
#     mock 启动脚本从不暴露 ⟹ dtype 影响 KV 布局/校验（CV7 dtype 维度、KV 几何按 dtype 变
#     每 block 字节数），是**结构性未接**的真缺口。
#   ★取值白名单照抄 baseline `vllm/config/cache.py:23-33` 的 `_STR_TYPE_TO_DTYPE`/支持集
#     （fp8 / fp8_e4m3 / fp8_e5m2 / fp8_inc / fp8_ds_mla / fp16 / turboquant_4bit_nc /
#     turboquant_k3v4_nc / turboquant_3bit_nc / fp8_per_token_head）。**不按名字清单做拦截**
#     （CLAUDE.md 硬约束 #6）——这里只是**透传 CLI 参数 + 取值白名单校验**，不改 mock 语义。
#   ★默认空/auto = 不输出（mock 现状 zero-change）；非法值 = rc=2。
#   ★输出 = 两行 argv（`--kv-cache-dtype` + 值）⟹ 调用方 `readarray -t KVDTYPE_ARGS <<< ...`
#     （同 EXTRA_ARGS/PP_ARGS 手法，逐 argv 传递保 JSON/取值完整）。
mock_kv_cache_dtype() {  # 无参；按 MOCK_KV_CACHE_DTYPE 输出 --kv-cache-dtype 的 argv 对（每行一 argv）
    local _v="${MOCK_KV_CACHE_DTYPE:-}"
    case "${_v}" in
        ""|auto|"0") : ;;  # 不输出（默认；零变化）
        fp8|fp8_e4m3|fp8_e5m2|fp8_inc|fp8_ds_mla|fp16|turboquant_4bit_nc|turboquant_k3v4_nc|turboquant_3bit_nc|fp8_per_token_head)
            printf '%s\n' '--kv-cache-dtype' "${_v}" ;;
        *)
            echo "[FAIL] MOCK_KV_CACHE_DTYPE 取值非法='${_v}'（可选 auto/0 或 cache.py 白名单：fp8, fp8_e4m3, fp8_e5m2, fp8_inc, fp8_ds_mla, fp16, turboquant_4bit_nc, turboquant_k3v4_nc, turboquant_3bit_nc, fp8_per_token_head）" >&2
            return 2
            ;;
    esac
}

# ★Data Parallel（任务 #378 / G-DP）：DSV4 生产默认形态（255.4 H1/H3/H5/H6 全配 DP：
#   内部合一 `--data-parallel-size 2/4` 或外部多进程 `--data-parallel-rank 0..N-1 + --address`）。
#   ★默认全部 env 不设 ⟹ 零输出 ⟹ 启动 argv 与改前逐字相同（红线）。
#   非法取值（非整数 / 越界 / 段数不匹配）⟹ rc=2 并打 FAIL，启动脚本前置拦截退出。
mock_dp_args() {  # 形参 $1=side：prefill|decode|unified|''；按 DP_SIZE_P/_D 分侧输出 DP 参数
    # 分侧（2026-10-27，C48-SMG 1:1 前置）：真实 C48 是 P DP4 / D DP16 **不同 DP**，
    #   mock 此前 P/D 共用 MOCK_DP_SIZE 无法表达 ⟹ 支持 `MOCK_DP_SIZE_P`（P 侧优先）
    #   / `MOCK_DP_SIZE_D`（D 侧优先），均回退统一 `MOCK_DP_SIZE`（向后兼容：旧调用零变化）。
    local _side="${1:-}"
    local _s=""
    case "${_side}" in
        prefill|P) _s="${MOCK_DP_SIZE_P:-${MOCK_DP_SIZE:-}}" ;;
        decode|D)  _s="${MOCK_DP_SIZE_D:-${MOCK_DP_SIZE:-}}" ;;
        unified|'') _s="${MOCK_DP_SIZE:-}" ;;
        *) echo "[FAIL] mock_dp_args 未知 side='${_side}'（须 prefill|decode|unified）" >&2; return 2 ;;
    esac
    # 内部合一形态：--data-parallel-size N（0/空=不输出）
    if [ -n "${_s}" ] && [ "${_s}" != "0" ]; then
        case "${_s}" in
            ''|*[!0-9]*)
                echo "[FAIL] MOCK_DP_SIZE 取值非法='${_s}'（须 0 或 1..16 的正整数）" >&2; return 2 ;;
            [1-9]|1[0-6]) : ;;
            *) echo "[FAIL] MOCK_DP_SIZE 取值非法='${_s}'（超出 1..16 范围）" >&2; return 2 ;;
        esac
        printf '%s\n' '--data-parallel-size' "${_s}"
    fi
    # 外部多进程形态（各自默认空=不输出）：
    #   --data-parallel-rank（0 起整数）/ --data-parallel-start-rank / --data-parallel-size-local /
    #   --data-parallel-address（host）/ --data-parallel-rpc-port（整数）
    local _r="${MOCK_DP_RANK:-}" _sr="${MOCK_DP_START_RANK:-}" _l="${MOCK_DP_SIZE_LOCAL:-}"
    local _a_addr="${MOCK_DP_ADDRESS:-}" _rp="${MOCK_DP_RPC_PORT:-}"
    if [ -n "${_r}" ]; then
        case "${_r}" in ''|*[!0-9]*) echo "[FAIL] MOCK_DP_RANK 取值非法='${_r}'（须 0 起的非负整数）" >&2; return 2 ;; esac
        printf '%s\n' '--data-parallel-rank' "${_r}"
    fi
    if [ -n "${_sr}" ]; then
        case "${_sr}" in ''|*[!0-9]*) echo "[FAIL] MOCK_DP_START_RANK 取值非法='${_sr}'（须非负整数）" >&2; return 2 ;; esac
        printf '%s\n' '--data-parallel-start-rank' "${_sr}"
    fi
    if [ -n "${_l}" ]; then
        case "${_l}" in ''|0|*[!0-9]*) echo "[FAIL] MOCK_DP_SIZE_LOCAL 取值非法='${_l}'（须 1..16 的正整数）" >&2; return 2 ;; esac
        printf '%s\n' '--data-parallel-size-local' "${_l}"
    fi
    if [ -n "${_a_addr}" ]; then printf '%s\n' '--data-parallel-address' "${_a_addr}"; fi
    if [ -n "${_rp}" ]; then
        case "${_rp}" in ''|*[!0-9]*) echo "[FAIL] MOCK_DP_RPC_PORT 取值非法='${_rp}'（须整数端口号）" >&2; return 2 ;; esac
        printf '%s\n' '--data-parallel-rpc-port' "${_rp}"
    fi
    return 0
}

# ★== partial-prefill 子参数（任务 #380 / G-CHUNK，2026-10-19）==
#
#   动机：cluster 历史 config（wiki/255.4）里 chunked-prefill **配套**的
#   `--max-num-partial-prefills` / `--max-long-partial-prefills` 是 vllm v1
#   scheduler 的 prefill 分段参数（`vllm/engine/arg_utils.py:1379-1383`），
#   与既有的 `MOCK_CHUNKED_PREFILL`（on/off）**正交** —— 前者管"给不给分多段"、
#   后者管"分几段"。mock 此前未接 ⟹ 真实部署开了 partial prefill 时 mock 接不上。
#
#   ★真源码事实（亲验 `vllm/config/scheduler.py:70/74`）：
#     `max_num_partial_prefills: int = Field(default=1, ge=1)` 与
#     `max_long_partial_prefills: int = Field(default=1, ge=1)`；自洽约束
#     `:302` `max_long_partial_prefills > max_num_partial_prefills` 会 `raise` ⟹
#     校验时须保证 **long ≤ num**（启动前拦住，避免 vllm 起诉）。
#
#   ★开关设计（硬约束 `[id:cmh17z]`）：`MOCK_MAX_NUM_PARTIAL_PREFILLS` /
#     `MOCK_MAX_LONG_PARTIAL_PREFILLS`（各自默认空=不输出⟹零变化红线；正整数 ge=1，
#     非整数/0/负数 ⟹ rc=2）。
#   ★输出 = **每行一 argv**（同 PP/DP 数组形态）⟹ 调用方
#     `readarray` 再 `"${...[@]}"`。
mock_partial_prefill_args() {  # 无参；按 MOCK_MAX_*_PARTIAL_PREFILLS 输出两个 flag（每行一 argv）
    local _num="${MOCK_MAX_NUM_PARTIAL_PREFILLS:-}"
    local _long="${MOCK_MAX_LONG_PARTIAL_PREFILLS:-}"
    if [ -n "${_num}" ]; then
        case "${_num}" in
            ''|0|*[!0-9]*)
                echo "[FAIL] MOCK_MAX_NUM_PARTIAL_PREFILLS 取值非法='${_num}'（须正整数）" >&2; return 2 ;;
        esac
        printf '%s\n' '--max-num-partial-prefills' "${_num}"
    fi
    if [ -n "${_long}" ]; then
        case "${_long}" in
            ''|0|*[!0-9]*)
                echo "[FAIL] MOCK_MAX_LONG_PARTIAL_PREFILLS 取值非法='${_long}'（须正整数）" >&2; return 2 ;;
        esac
        printf '%s\n' '--max-long-partial-prefills' "${_long}"
    fi
    # ★自洽：long > num ⟹ vllm scheduler.py:302 会 raise ⟹ 启动前拦住。
    if [ -n "${_num}" ] && [ -n "${_long}" ] && [ "${_long}" -gt "${_num}" ] 2>/dev/null; then
        echo "[FAIL] MOCK_MAX_LONG_PARTIAL_PREFILLS(${_long}) 不能大于 MOCK_MAX_NUM_PARTIAL_PREFILLS(${_num})（对齐 vllm scheduler.py:302 自洽约束）" >&2
        return 2
    fi
    return 0
}

# ★== `--enable-ep-weight-filter`（任务 #381 / G-EPWF，2026-10-19）==
#
#   动机：cluster 历史 config（wiki/255.4）里 MoE EP 形态常配
#   `--enable-ep-weight-filter`（EP rank 只载本秩权重，省显存）。mock 此前未接。
#
#   ★真源码事实（亲验 `vllm/engine/arg_utils.py:1067-1068`，`ParallelConfig.enable_ep_weight_filter`）：
#     **布尔 store_true**（无参数值）。锚点 `default_loader.py:318/333/392`
#     `_init_ep_weight_filter` ⟹ 影响权重加载路径。
#
#   ★开关设计（硬约束 `[id:cmh17z]`）：`MOCK_EP_WEIGHT_FILTER`（默认 0=不输出⟹零变化；
#     1=输出 `--enable-ep-weight-filter`；其他 ⟹ rc=2）。
#   ★输出 = 单个 flag（无值）⟹ 调用方与 `mock_chunked_prefill_flag` 同法（先捕获再校验）。
mock_ep_weight_filter_flag() {  # 无参；MOCK_EP_WEIGHT_FILTER=1 ⟹ 输出 --enable-ep-weight-filter
    local _on="${MOCK_EP_WEIGHT_FILTER:-0}"
    case "${_on}" in
        1) echo "--enable-ep-weight-filter" ;;
        0) : ;;
        *)
            echo "[FAIL] MOCK_EP_WEIGHT_FILTER 只能为 0 或 1（当前='${_on}'）" >&2
            return 2
            ;;
    esac
}

# ★== prefix-caching 开关（任务 #382 / G-PC，2026-10-19）==
#
#   动机：既有 mock 启动脚本**硬编码** `--enable-prefix-caching`；真实部署
#   （wiki/255.4 cluster 历史）不少形态**关闭** prefix caching（长序列/确定性
#   场景）⟹ 需要能显式传 `--no-enable-prefix-caching`。
#
#   ★真源码事实（亲验 `vllm/engine/arg_utils.py:1134-1141`）：`--enable-prefix-caching`
#     是 **store_true + BooleanOptionalAction** ⟹ argparse 自动生成
#     `--no-enable-prefix-caching` 对立形式（`cache_kwargs["enable_prefix_caching"]`）。
#
#   ★开关设计（硬约束 `[id:cmh17z]`）：`MOCK_ENABLE_PREFIX_CACHING`（**默认 1** =
#     输出 `--enable-prefix-caching`，与既有硬编码**逐字相同**=零变化红线；
#     0 = 输出 `--no-enable-prefix-caching`；其他 ⟹ rc=2）。
#   ★注意：本开关**默认是有值的**（1），不是"空=不输出" —— 因为 mock 启动
#     本来就固定传 `--enable-prefix-caching`，默认 1 即现状。
mock_prefix_caching_flag() {  # 无参；MOCK_ENABLE_PREFIX_CACHING(默认1) ⟹ 输出 --enable/--no-enable-prefix-caching
    local _on="${MOCK_ENABLE_PREFIX_CACHING:-1}"
    case "${_on}" in
        1) echo "--enable-prefix-caching" ;;
        0) echo "--no-enable-prefix-caching" ;;
        *)
            echo "[FAIL] MOCK_ENABLE_PREFIX_CACHING 只能为 0 或 1（当前='${_on}'）" >&2
            return 2
            ;;
    esac
}

# ★== context-parallel 三参数（任务 #387 / G-CP，2026-10-19）==
#
#   动机：cluster 历史 config（wiki/255.4）里 GLM/DSV4 形态常配 DCP/PCP：
#   实测 glm52-longswe 脚本 `--decode-context-parallel-size 4 --cp-kv-cache-interleave-size 128`。
#   mock 此前未接 ⟹ 真实 CP 部署 mock 接不上。
#
#   ★真源码事实（亲验 `vllm/engine/arg_utils.py:978-999`）：
#     `--decode-context-parallel-size/-dcp`（:978，DCP 大小）、
#     `--cp-kv-cache-interleave-size`（:993，CP KV 交错分隔粒度, 默认 0=禁用）、
#     `--prefill-context-parallel-size/-pcp`（:995，PCP 大小, DSA-CP 场景）。
#     ★约束：`platform.py:351-357` 断言 `data_parallel_size<=1 或 pcp<=1`（不能同时>1）；
#       `platform.py:374-402` DCP 大小与 npu count 自洽。mock 侧**只校验正整数**，
#       深层自洽交给 vllm（mock 不替 vllm 决策）。
#
#   ★开关设计（硬约束 `[id:cmh17z]`）：`MOCK_PREFILL_CP_SIZE` / `MOCK_DECODE_CP_SIZE` /
#     `MOCK_CP_KV_INTERLEAVE`（各自默认空=不输出⟹零变化；正整数 ge=1；非法 ⟹ rc=2）。
#   ★输出 = **每行一 argv**（同 PP/DP 数组形态）⟹ 调用方 `readarray`（顺序：
#     decode-cp → cp-interleave → prefill-cp，与 arg_utils 声明序一致）。
mock_context_parallel_args() {  # 无参；按 MOCK_*_CP_* 输出三个 flag（每行一 argv）
    local _dcp="${MOCK_DECODE_CP_SIZE:-}" _ci="${MOCK_CP_KV_INTERLEAVE:-}" _pcp="${MOCK_PREFILL_CP_SIZE:-}"
    if [ -n "${_dcp}" ]; then
        case "${_dcp}" in ''|0|*[!0-9]*)
            echo "[FAIL] MOCK_DECODE_CP_SIZE 取值非法='${_dcp}'（须正整数 ge=1）" >&2; return 2 ;; esac
        printf '%s\n' '--decode-context-parallel-size' "${_dcp}"
    fi
    if [ -n "${_ci}" ]; then
        case "${_ci}" in ''|0|*[!0-9]*)
            echo "[FAIL] MOCK_CP_KV_INTERLEAVE 取值非法='${_ci}'（须正整数 ge=1）" >&2; return 2 ;; esac
        printf '%s\n' '--cp-kv-cache-interleave-size' "${_ci}"
    fi
    if [ -n "${_pcp}" ]; then
        case "${_pcp}" in ''|0|*[!0-9]*)
            echo "[FAIL] MOCK_PREFILL_CP_SIZE 取值非法='${_pcp}'（须正整数 ge=1）" >&2; return 2 ;; esac
        printf '%s\n' '--prefill-context-parallel-size' "${_pcp}"
    fi
    return 0
}

# ★== `--kv-offloading-size` / `--kv-offloading-backend`（任务 #388 / G-KVOFF，2026-10-19）==
#
#   动机：vllm 原生 CPU KV offload（**非** vllm-ascend 的 SimpleCPUOffload connector，
#   那是另一条路）：`--kv-offloading-size`（KV 换出到 host 的大小上限）+
#   `--kv-offloading-backend`（换出后端）。cluster 历史/生产常配带 CPU 换出的形态。
#
#   ★真源码事实（亲验 `vllm/config/cache.py:39` `KVOffloadingBackend = Literal["native",
#     "lmcache"]` + 实测 `vllm serve` 报 "invalid choice: 'bm' (choose from lmcache,
#     native)"）：`--kv-offloading-backend` 仅 `native`（vLLM 原生 CPU offload，默认）/
#     `lmcache` 两值！
#     ★★**255.4 helm 的 `--kv-offloading-backend bm` 属**更新的 vLLM 版本**枚举
#       （asyncio/torch/bm/ld 是后版本手工后端）—— v0.23 基线**不接受**，真跑时
#       argparse 直接拒绝。⟹ mock 白名单必须按**当前基线版本**给（native/lmcache），
#       跨版本取值差异登记 version-gap（与 --speculative-dspark-block-size 同族）。
#     ★注意：`native` 后端经 `vllm/config/vllm.py:784-799` 会把
#       `kv_transfer_config.kv_connector` **覆盖**为 OffloadingConnector（或
#       VLLM_USE_SIMPLE_KV_OFFLOAD 时 SimpleCPUOffloadConnector）⟹ 与
#       `--kv-transfer-config`（mooncake P/D）**互斥** —— 分离形态下 native 不兼容
#       （登记，非 mock 缺陷）。
#
#   ★开关设计（硬约束 `[id:cmh17z]`）：`MOCK_KV_OFFLOAD_SIZE`（默认空=不输出⟹零变化；
#     非负整数；**单位 GiB**（v0.23 `cache.py:168` "Size of the KV cache offloading
#     buffer in GiB"；`vllm.py:791 cpu_bytes_to_use = size * (1<<30)` 由 GiB 转 bytes）
#     非法 ⟹ rc=2）+ `MOCK_KV_OFFLOAD_BACKEND`（默认空=不输出；白名单
#     {native, lmcache}；非法 ⟹ rc=2）。
#   ★★**版本单位差异（version-gap，登记）**：255.4 helm 用 `--kv-offloading-size
#     1073741824`（= 1 GiB 的 **bytes** 写法）—— 那是**新版 vllm** 的 **bytes** 单位；
#     v0.23 单位是 GiB ⟹ 同值在 v0.23 = 天文 GiB ⟹ `cpu_bytes_to_use` 天文数字 ⟹
#     OffloadingConnector 分配巨额 CPU 缓冲 ⟹ **OOM Killed**（tcgkv 真跑实测）。
#     在 v0.23 基线挂 1 GiB offload ⟹ 传 `MOCK_KV_OFFLOAD_SIZE=1`。
#   ★输出 = **每行一 argv**（顺序：size → backend，与 arg_utils 声明序一致）。
mock_kv_offload_args() {  # 无参；按 MOCK_KV_OFFLOAD_* 输出两个 flag（每行一 argv）
    local _sz="${MOCK_KV_OFFLOAD_SIZE:-}" _bk="${MOCK_KV_OFFLOAD_BACKEND:-}"
    if [ -n "${_sz}" ]; then
        case "${_sz}" in
            ''|*[!0-9]*)
                echo "[FAIL] MOCK_KV_OFFLOAD_SIZE 取值非法='${_sz}'（须非负整数 bytes）" >&2; return 2 ;;
        esac
        printf '%s\n' '--kv-offloading-size' "${_sz}"
    fi
    if [ -n "${_bk}" ]; then
        case "${_bk}" in
            native|lmcache) : ;;
            *)
                echo "[FAIL] MOCK_KV_OFFLOAD_BACKEND 取值非法='${_bk}'（须 native/lmcache 之一，v0.23 `KVOffloadingBackend` Literal）" >&2
                return 2
                ;;
        esac
        printf '%s\n' '--kv-offloading-backend' "${_bk}"
    fi
    return 0
}