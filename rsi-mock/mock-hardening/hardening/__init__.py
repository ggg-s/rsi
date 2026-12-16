"""校验器层（H1~H4）：把"P/D 传输正确性"从"能跑通"提升到"能判对错"。

**★本模块解决什么**（doc 35 §0.1.1 + doc 37 §6 F3 / doc 50-06）：

主人痛点 = **P/D 分离场景 KV 乱码**。乱码有两类根因，各有对应校验器：

| 校验器 | 判什么 | 乱码根因 |
|---|---|---|
| **CV1 `cv1_move`** | 传输**长度**是否正确（不多不少） | 短搬 → 尾部残留旧数据 = 乱码 |
| **CV2 `cv2_identity`** | 传输的 block **是否跨层错位**（★块号不同**合法**，只记 `_REMAPPED`） | 跨层串位 → 数据串位 = 乱码 |
| **CV3 `cv3_order`** | 传输**记录格式/方向**是否合法（★**不验**块级因果，见函数文档） | 记录被破坏 / 方向非法 → 时序可疑 |
| **CV4 `cv4_ledger`** | HCCL 组**生命周期**是否配平 | sleep 后组未销毁 → 句柄泄漏/复用冲突 |
| **CV5 `cv5_config`** 等 | **配置读到的值 vs 实际生效分支**是否一致（CP40/CP43/CP44/CP45） | 配置静默失效 → 走错芯片/格式分支 |

★CV5（阶段 8，H6）见文末「CV5」段（本模块下方）；它**不依赖阶段 3 的传输链**，
而是校验**启动期"配置解析值 ⟹ 分支选择"的闭环**。

**★★与阶段 3 占位的关系（关键，防误判"重复实现"）**：

阶段 3 已在 `mock_mooncake/contract.py` 建好**调用链 + 占位校验器**
（`_VALIDATORS` 三元素 + `on_transfer` + **可选 `ctx` 通道**，见该文件 ★A3 段）。
本模块**不重复造调用链**，而是提供**真算法**并经
`mock_mooncake.contract.install_validators(...)` **替换**那三个占位：

```
p4_ops.cv1_memcpy / cv1_batch  ─┐
fake_engine.batch_transfer_*   ─┤→  mock_mooncake.contract.on_transfer
                                │      ├─ cv1_move   ← 占位 → ★本模块 cv1_move
                                │      ├─ cv2_identity ← 占位 → ★本模块 cv2_identity
                                │      └─ cv3_order  ← 占位 → ★本模块 cv3_order
npu_runtime.FakeEvent.wait      →  hardening.order_ok(event, stream)  ★本模块
HcclGroupLedger                →  cv4_ledger(ledger)                      ★本模块
```

**★为什么校验器签名固定为 `(src, dst, sizes, ctx=None)` / `(src, dst, ctx=None)`**：
阶段 3 的 `_VALIDATORS` 已把签名钉死（`on_transfer:241-243` 按位调用），
本模块**必须**匹配，否则替换后调用即 `TypeError`。见 `contract.py` 的 ★A3 段。

**★真契约依据（主代理亲验 `vllm_ascend_src/`，2026-09-19）**：

- **CV1 长度**：真源码 `mooncake_hybrid_connector.py:696`
  `length = block_len * len(local_block_id)` —— 长度由 block 数 × 每块字节推出
  ⟹ 校验器拿到的 `sizes` 应等于 `block_len * n_blocks`。
- **CV2 身份**：真源码 `:690-695`
  `grouped_remote_block_ids, grouped_local_block_ids = group_concurrent_contiguous(...)`，
  再 `src = src_layer_base_addr + local_block_id[0] * block_stride` /
  `dst = dst_layer_base_addr + remote_block_id[0] * block_stride`
  —— ★★**判据 = 层号必须一致，块号允许不同**。
  `local_block_id`（P 端源）与 `remote_block_id`（D 端目标）是**两个独立变量**、
  按**索引配对** ⟹ "P 端块 3 → D 端块 9"是**合法搬移**（不是乱码）。
  ★原实现误要求 `local_block_id == remote_block_id` ⟹ 对合法场景**误报**
  （2026-09-19 实测复现并修正）。真乱码 = **跨层**（层 k 的数据落到层 j≠k）。
  同层块号差异仅记入 `_REMAPPED` 供诊断，**不判违例**。
- **CV3 时序**：真源码 `:687-700` 先算地址表再逐层搬运。★**真记录里没有 kind 字段**
  （`contract.py:239` 追加的是 `(session_id, n_blocks_str, total_bytes)`）⟹
  本模块的判据只到"**格式 + 会话非空 + n_blocks/total 为正**"+"方向（若 `ctx['kind']` 给了）"。
  **块级"先写后读"因果未验**（需块级因果信息，属 CP54/CP55 注入范畴，阶段 8）。
- **CV4 配平**：真源码 `sleep_mem_optimized.py:52/60-64`
  `hccl.sleep()` 销毁组、`hccl.wakeup()` 复原 ⟹ sleep 后活跃组数必为 0。

**★反自证要求**（对齐 feedback `mock_910b_mock_tests_must_span_real_contract`）：
校验**必须对真调用链的数据形状生效** ⟹ 回归门里有"真源码锚点存在性"断言
（`test_s5_3_real_anchor_exists`）与 4 项反证（阉判据 ⟹ 用例必须 FAIL）。

**★已覆盖范围与未覆盖范围（诚实标注，勿误读为全覆盖）**：
- ✅ **已覆盖**：`fake_engine.batch_transfer_sync_read/_write` / `transfer_sync`
  → `contract.on_transfer` → 本模块（F3 传输链）。
- ❌ **未覆盖**：`p4_ops.cv1_memcpy` / `cv1_batch` / `cv2_identity` 三个**阶段 2 遗留桩**
  （接收**指针数组**）**未接入**本模块的真算法——它们与 `contract.on_transfer` 是
  两条独立入口。⟹ CV1/CV2 的强判据目前**只在 F3 传输链生效**，D2 memcpy 路径未校验。
  接入属遗留项（见 `docs/50-06_stage5_validators.md` 文末"遗留"表第 1 项）。
"""

from __future__ import annotations

import os
from typing import Any, Sequence

__all__ = [
    "ValidationError",
    "cv1_move",
    "cv1_content",
    "content_digest",
    "install_content_hook",
    "cv2_identity",
    "cv3_order",
    "cv4_ledger",
    "cv4_addressing",
    "cv6_recovery",
    "cv6_snapshot_from_mocks",
    "cv5_device_type",
    "cv5_build_info",
    "cv5_kv_nz",
    "order_ok",
    "install",
    "get_violations",
    "get_remapped",
    "reset_violations",
    "set_enabled",
    "is_enabled",
    "enable_injection",
    "disable_injection",
    "injection_enabled",
    # CV10–CV13（2026-11-23）
    "record_kv_cache_group_ledger",
    "judge_config_ledger",
    "install_config_handoff_hook",
    "reset_cv10_ledger",
    "get_cv10_ledger",
    "record_page_state",
    "judge_page_accounting",
    "record_cache_hit_groups",
    "judge_cache_hit_ratio_gate",
    "install_page_accounting_hook",
    "reset_cv11_ledger",
    "get_cv11_ledger",
    "record_flush_window",
    "judge_flush_window",
    "install_flush_window_hook",
    "reset_cv12_ledger",
    "get_cv12_ledger",
    "note_failed_blocks_for_closure",
    "judge_failure_closure",
    "reset_cv13_pending",
    # CV14（2026-11-23）
    "record_allocator_state",
    "judge_allocator_conservation",
    "install_allocator_conservation_hook",
    "reset_cv14_ledger",
    "get_cv14_ledger",
]



class ValidationError(RuntimeError):
    """契约违例。

    继承 ``RuntimeError`` 是刻意选择：真源码的传输失败路径
    （`mooncake_hybrid_connector.py:712` ``raise RuntimeError(...)``）同样是
    RuntimeError ⟹ 上层异常处理分支**无需为加严层改代码**，mock 与真机同构。

    本类**不再从 mock 包导入** —— 加严层要能独立用于真实硬件，不能依赖 mock
    模块存在。历史上它 re-export 自 `mock_mooncake.contract.ValidationError`；
    两者同名、同继承 RuntimeError，但不是同一个类对象。加严层测试应捕获
    ``hardening.ValidationError``；按 ``RuntimeError`` 捕获的调用方两者都覆盖。
    """

_ENABLED = True

# ★违例记账（测试读；也供"违例是否被真发现"的能力回归）
_VIOLATIONS: list[dict[str, Any]] = []

# ★"同层块号重映射"记账：真源码 `local_block_id != remote_block_id` 是**合法**的
#   （P 端块 3 → D 端块 9），故**不算违例**，但留痕供诊断（对齐 G4 B13 原则：
#   "保留路径被走过的事实"）。
_REMAPPED: list[dict[str, Any]] = []

# ★"真部署不可达维度"记账（**非违例**）：某些维度在真源码下**物理不可达**
#   （如维度⑤ stride —— 真 `MooncakeAgentMetadata` 无 stride 字段）⟹ 不得按
#   "代码里有这个分支"计入**真部署覆盖度**（对抗审查 #5）。
_UNREACHABLE_DIMENSIONS: list[dict[str, Any]] = []


def set_enabled(flag: bool) -> None:
    """总开关（默认 True）。

    ★用途：**反证测试**要能证明"关掉校验器则违例不被发现"——
    若校验器关掉后违例仍被 raise，说明 raise 来自别处（测试自证）。
    """
    global _ENABLED
    _ENABLED = bool(flag)


def is_enabled() -> bool:
    """当前是否启用校验。"""
    return _ENABLED


def get_violations() -> list[dict[str, Any]]:
    """返回违例记账副本（测试读）。"""
    return list(_VIOLATIONS)


def reset_violations() -> None:
    """清空违例记账与重映射记账。"""
    _VIOLATIONS.clear()
    _REMAPPED.clear()
    _UNREACHABLE_DIMENSIONS.clear()
    _OFFLOAD_SEGMENTS.clear()


def get_remapped() -> list[dict[str, Any]]:
    """返回"同层块号重映射"记账副本（**非违例**，仅供诊断。

    真源码 `mooncake_hybrid_connector.py:694-696` 的 `local_block_id` 与
    `remote_block_id` 是独立变量 ⟹ 同层内块号不同是**合法**的 P/D 搬移。
    """
    return list(_REMAPPED)


def _note_unreachable_dimension(name: str, reason: str) -> None:
    """记一笔"某维度在**真部署**下不可达"（**非违例**，供覆盖度诚实统计）。

    ★**为什么必须记**（2026-09-24 对抗审查 #5）：CV7 宣称 6 维度，但真源码
    `MooncakeAgentMetadata:82-89` **无 stride 字段** ⟹ 维度⑤ 的"真 P-vs-D
    比对"在**真部署**下**永不可达**（仅同进程自洽路径可达）。若不显式记账，
    覆盖度会按"代码里有几个分支"计（虚高）—— 正确口径是"**真部署实际生效**"
    计（`feedback mock_910b_mock_tests_must_span_real_contract`）。

    ★**不是 FAIL**：要求真源码传一个它**物理没有**的字段 = 要求它产生不可能的
    输出（与 dtype 维度同理；dtype 之所以判 FAIL 是因为**本端有、声明无** ⟹
    D 收到的格式正确性**无法证明**；stride 真源码 `:689` 是**本端算对端地址**
    用的，对端声明本就不参与 ⟹ 属"维度不适配",不是"验不到"）。

    Args:
        name: 维度名（如 `"CV7-维度⑤(逐张量 stride)"`）。
        reason: 为何不可达（须引真源码位置）。
    """
    # ★**幂等去重**（按 name）：本函数在**每一笔传输**上都会被调用 ⟹ 若恒 append，
    #   真部署长跑会**无界增长**（内存泄漏）。同一维度只记一次即可（它与传输笔数
    #   无关，是"该维度是否可达"的**静态属性**）。
    if any(d.get("name") == name for d in _UNREACHABLE_DIMENSIONS):
        return
    _UNREACHABLE_DIMENSIONS.append({"name": name, "reason": reason})


def get_unreachable_dimensions() -> list[dict[str, Any]]:
    """返回"真部署不可达维度"记账副本（供覆盖度统计，**非违例**）。"""
    return list(_UNREACHABLE_DIMENSIONS)


def reset_unreachable_dimensions() -> None:
    """清空"不可达维度"记账（测试隔离用）。"""
    _UNREACHABLE_DIMENSIONS.clear()


# ★MTP 豁免记账（2026-09-29，任务 #194）—— 与 `_UNREACHABLE_DIMENSIONS` 同范式：
#   **非违例**、供覆盖度诚实统计、幂等去重（每笔传输都会调 ⟹ 不去重会无界增长）。
_MTP_EXEMPTIONS: list[dict[str, Any]] = []


def _note_mtp_exempt(n_local: int, n_remote: int, mtp_layer_count: int) -> None:
    """记一笔「接收侧尾部多出 MTP 层组」的**豁免**（**非违例**）。

    ★**为什么豁免是对的**（一手核实，非推测）：
      真源码 `mooncake_hybrid_connector.py:796-800` 的
      `if self.vllm_config.speculative_config is not None: end_layer_index += 1`
      **只在 P 侧执行**（宿主类 = `KVCacheSendingThread:206` = 发送方），且 137
      生产的 **P 侧不配投机**（实测 4 个 prefill rank 全无 `--speculative-config`）
      ⟹ 条件为假 ⟹ P 只传 43 组；D 开 MTP ⟹ 本地 44 组 ⟹ `zip` 静默截断
      MTP 层那 1 组。**这是真源码的真实行为**，mock 只是忠实复现。

    ★**豁免边界极窄**（四条全满足才算，见 `cv7_structure` 维度①）：接收侧 +
    `mtp_layer_count>0` + 方向 D>P + 差值恰 == MTP 层数。

    Args:
        n_local: D 实际组数。
        n_remote: P 声明组数。
        mtp_layer_count: 本端 MTP 层数（豁免的组数）。
    """
    rec = {"n_local": int(n_local), "n_remote": int(n_remote),
           "mtp_layer_count": int(mtp_layer_count),
           "exempt_groups": int(n_local) - int(n_remote)}
    # ★幂等去重（按记录内容）：同一形态只记一次（避免长跑无界增长）。
    if rec in _MTP_EXEMPTIONS:
        return
    _MTP_EXEMPTIONS.append(rec)
    # ★落盘（2026-10-15，任务 #357；env 门控，同 `_violate`/`record_offload_decision`
    #   范式）：真 P/D 推理里校验器在**独立进程**内，进程内 `_MTP_EXEMPTIONS` 外部读不到
    #   ⟹ E2E 无法区分「豁免路径真被走到」vs「CV7 dim① 根本没跑」。
    #   设了 env ⟹ 记一行 `mtp_exempt`；未设 ⟹ 只进程内记账（零行为变化）。
    #   ★落盘**不改变判定**（豁免仍是非违例）。
    _mtp_ledger = os.environ.get("MOCK_MTP_EXEMPT_LEDGER")
    if _mtp_ledger:
        try:
            import json as _json_mtp
            import time as _time_mtp

            with open(_mtp_ledger, "a", encoding="utf-8") as _fh_mtp:
                _fh_mtp.write(_json_mtp.dumps(
                    {"event": "mtp_exempt", **rec, "pid": os.getpid(),
                     "ts": _time_mtp.time()}, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 记账失败不影响判据本身
            pass


def get_mtp_exemptions() -> list[dict[str, Any]]:
    """返回 MTP 豁免记账副本（供覆盖度统计，**非违例**）。"""
    return [dict(x) for x in _MTP_EXEMPTIONS]


def reset_mtp_exemptions() -> None:
    """清空 MTP 豁免记账 + 复位入口心跳幂等标志（测试隔离用）。"""
    global _MTP_ENTRY_HEARTBEAT_DONE
    _MTP_EXEMPTIONS.clear()
    _MTP_ENTRY_HEARTBEAT_DONE = False


_MTP_ENTRY_HEARTBEAT_DONE = False  # 本进程是否已写过一次入口心跳（一次性幂等）


def note_mtp_entry(mtp_layer_count: int) -> None:
    """记一行 CV7 dim① 的**入口心跳**（本端确开了投机 ⟹ CV7 结构校验真进入互比）。

    ★**为什么需要**（2026-10-15，任务 #357 — 解决对抗审查 S1）：E2E 要判
    「MTP 豁免路径真被走到」，但"没走到豁免"有两种截然不同的原因：
      (a) 本负载**根本没触发 CV7 dim①**（如未启用投机 / 无 KV 传输）⟹ 应 NA；
      (b) 触发了 dim① 但**两侧组数恰好相等**（无尾部 MTP 组）⟹ 也无豁免行。
    二者若只看"无 `mtp_exempt` 行"则**不可区分**（违反 doc42 §7 四态精神）。
    ⟹ 在 dim① 进入且**本端 `mtp_layer_count>0`**（确开了投机）时落一行
    `mtp_entry` 心跳：有豁免行 ⟹ PASS「走到了」；只有心跳无豁免 ⟹ NA
    「进入了但组数相等」；皆无 ⟹ NA「未触发」。

    未设 `MOCK_MTP_EXEMPT_LEDGER` ⟹ 零行为（不落盘）。

    ★**一次性幂等**（2026-10-15，解决对抗审查 S2）：CV7 dim① 每笔传输都会进入 ⟹
    若每笔都落一行，长跑（生产多请求）会**无界增长**。心跳只需一行 ⟹ 本进程首发后
    置 `_MTP_ENTRY_HEARTBEAT_DONE`，后续调用直接返回（同 `_OOB_L1_HEARTBEAT_DONE` 范式）。
    """
    global _MTP_ENTRY_HEARTBEAT_DONE
    if _MTP_ENTRY_HEARTBEAT_DONE:
        return
    _mtp_ledger = os.environ.get("MOCK_MTP_EXEMPT_LEDGER")
    if not _mtp_ledger:
        return
    _MTP_ENTRY_HEARTBEAT_DONE = True
    try:
        import json as _json_mtp
        import time as _time_mtp

        with open(_mtp_ledger, "a", encoding="utf-8") as _fh_mtp:
            _fh_mtp.write(_json_mtp.dumps(
                {"event": "mtp_entry", "mtp_layer_count": int(mtp_layer_count),
                 "pid": os.getpid(), "ts": _time_mtp.time()},
                ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - 记账失败不影响判据本身
        pass


# ★`num_blocks` 两侧差异记账（2026-09-29，任务 #194）—— 同 `_MTP_EXEMPTIONS` 范式：
#   **非违例**（真源码里对端 num_blocks 从未被使用 ⟹ 不等不影响传输）、
#   供覆盖度诚实统计、幂等去重。
_NUM_BLOCKS_DIFFS: list[dict[str, Any]] = []


def _flatten_block_lens(block_lens: Any) -> list[Any]:
    """统一 `block_lens` 为扁平逐张量（循环F③，#436，defensive）。

    ★plain 路径 P 声明可能为嵌套 `list[list[int]]`（`[层][cache_idx]`）；判定
    入口统一扁平，与采集源头（`_struct_registrar._flatten_block_lens`）同口径。
    """
    if block_lens is None:
        return None
    if not isinstance(block_lens, (list, tuple)):
        return list(block_lens)
    out: list[Any] = []
    for x in block_lens:
        if isinstance(x, (list, tuple)):
            out.extend(x)
        else:
            out.append(x)
    return out


def _note_num_blocks_diff(local_n: int, remote_n: int) -> None:
    """记一笔「两侧 `num_blocks` 不同」的**非违例**观察（任务 #194 判据修正）。

    ★**为什么不是违例**：`num_blocks` 是各引擎按
      `vllm_src/vllm/v1/core/kv_cache_utils.py:1236`
      （`available_memory // total_num_bytes_per_block`，依赖显存/层数/压缩比）
      各自算出的**KV 池容量** ⟹ 理论期望值**本就动态变化**；且真源码里
      **对端 `num_blocks` 从未被读取**（接收侧 `:985-992` 只取
      `engine_id`/`kv_caches_base_addr`/`te_rpc_port`），传输用本次实际块 ID 列表
      （`:806`/`:900`）⟹ 不等**不影响任何传输行为**。

    Args:
        local_n: 本端（D）`num_blocks`。
        remote_n: 对端声明（P）`num_blocks`。
    """
    rec = {"local": int(local_n), "remote": int(remote_n),
           "diff_pct": round((int(local_n) - int(remote_n)) / int(remote_n) * 100, 3)
           if remote_n else None}
    if rec in _NUM_BLOCKS_DIFFS:
        return
    _NUM_BLOCKS_DIFFS.append(rec)


def get_num_blocks_diffs() -> list[dict[str, Any]]:
    """返回 `num_blocks` 差异记账副本（供覆盖度统计，**非违例**）。"""
    return [dict(x) for x in _NUM_BLOCKS_DIFFS]


def reset_num_blocks_diffs() -> None:
    """清空 `num_blocks` 差异记账（测试隔离用）。"""
    _NUM_BLOCKS_DIFFS.clear()


# ★★循环F③（#438）PP 分段记账（2026-10-22）—— 同 `_MTP_EXEMPTIONS` 范式：
#   **非违例**、PP 分段下维度① 走 per-session 口径、维度④ 逐元素降级的标记。
#   供覆盖度诚实统计："PP 分段已识别并正确走段内配对" 这一能力确被触发。
_PP_SEGMENTS: list[dict[str, Any]] = []


def note_pp_segment(n_transfer: int, n_remote: int, n_local_total: int) -> None:
    """记一笔「PP 分段传输」的**非违例**观察（循环F③ #438）。

    ★**为什么需要**：PP 分段拓扑下（P 侧 `pipeline_parallel_size>1`，每 worker 只
    持有自己的层段），D 对每个 P worker **独立传输该段的层**（真源码
    `_transfer_kv_cache_all_groups` per-session + `pp_layer_indices` 滤段层
    `mooncake_connector.py:820-830`）⟹ CV7 维度① 的"本端组数"必须取**本次传输
    实际配对组数**（段内），而非 D 全量 —— 否则 `D 全量 vs 单段声明` 恒不等 =
    假阳性（实测 328 次 `177-vs-36`）。本记账标记"PP 分段判定真被走到"。

    Args:
        n_transfer: 本次传输实际配对组数（= `len(src_list)`）。
        n_remote: 对端段声明组数。
        n_local_total: D 全量组数（用于说明为何走分段口径）。
    """
    rec = {"transfer": int(n_transfer), "remote": int(n_remote),
           "local_total": int(n_local_total)}
    if rec in _PP_SEGMENTS:
        return
    _PP_SEGMENTS.append(rec)


def get_pp_segments() -> list[dict[str, Any]]:
    """返回 PP 分段记账副本（供覆盖度统计，**非违例**）。"""
    return [dict(x) for x in _PP_SEGMENTS]


def reset_pp_segments() -> None:
    """清空 PP 分段记账（测试隔离用）。"""
    _PP_SEGMENTS.clear()


def _pp_mode_enabled() -> bool:
    """PP 分段拓扑门（循环F③ #438）：`MOCK_PP_SIZE >= 2` ⟹ 真 PP 分段。

    ★**为什么必须显式门控**：`cur_group_count == n_remote && cur < n_local`
    这一"段内自洽"判据在**纯局部信息**下无法与"非 PP 真丢失"区分 ——
    非 PP 场景若 P 恰声明得比 D 全量少（如声明 5 vs 全量 6）且本次恰传 5，
    两条判据同样满足 ⟹ 不加门会**掩盖 CV7 维度① 想抓的真错位**。
    ⟹ 只有"已知拓扑就是 PP 分段"（两侧进程都继承 `MOCK_PP_SIZE`）时才豁免；
    非 PP（未设/0/1）**零变化**（保持原 `n_local vs n_remote` 强判）。

    ★C48-SMG 部署实证：`scripts/bench_mock.sh:61` `MOCK_PP_SIZE=4` 全局注入，
    P/D 两套 start 脚本都吃它 ⟹ 两侧进程 env 均含 `MOCK_PP_SIZE=4` ⟹ 门在
    D（177-vs-段 36/45）与 P（段 vs D 全量）两侧都成立。
    """
    import os as _os

    try:
        return int(_os.environ.get("MOCK_PP_SIZE") or 0) >= 2
    except (TypeError, ValueError):
        return False


def _pp_segment_exempt(cur_group_count, n_local, n_remote) -> bool:
    """PP 分段豁免判据（维度①/④ 共用，循环F③ #438）。

    返回 True ⟺ 已知 PP 拓扑 **且** 单段声明数量 `n_remote` 为正数。
    （PP 下「D 全量 vs P 单段」双向（D 侧 177 vs 36、P 侧 36 vs 177）都属
    **口径错配**、均不可判真错位（无线段层重组能力）⟹ 任何正数声明都按
    "一个合法段"放行；**声明 None/0/负 ⟹ 不豁免 → FAIL**（真声明缺失仍抓）。）

    ★★**为什么不用 `cur_group_count` 参与判据（本阶段第二次下钻修正）**：
    实测（cv7e_ppfix2）单次 transfer 的 `cur == len(src_list)` = **层 × 每层
    cache 数 × 连续块段数** 的**地址条目数**（真源码 `mooncake_connector.py:
    908-938`，`:909` `for cache_idx` × `:925` `split_if_not_byte_contiguous`
    拆连续段 × `:932` `for .. zip`）—— 与「每层 cache 组数」的声明
    （36/45/51）**不是同一口径**（实测 cur=72 vs 声明 36，视块布局浮动，初版
    cv7e_final 的 "36==36" 只是巧合）。⟹ `cur == 声明组数` 既不反映段内自洽
    也不稳定，**不能做判据闸门**。且真源码 :909-911 用**下标直取**（越界是
    IndexError 非静默截断）⟹ "zip 静默截断"不在这个传输循环内。

    ⟹ 正确语义 = **信息充分性闸门**（同 CV4b/CV2/维度⑤）：PP 下「D 全量
    177 vs 单段声明 36」**必然不等**，而 D 无"段层 → 本端该段组数"重组能力
    （需段层映射 + 每层 cache 数，mock 拿不到）⟹ 只能做声明的**合理性**
    检查（声明 ≤ 全量、为 0 拒绝），其余如实记 `note_pp_segment`（可观测），
    不臆造段级重组、不冒称段级强校验。
    """
    if not _pp_mode_enabled():
        return False
    try:
        n_remote = int(n_remote)
    except (TypeError, ValueError):
        return False
    # 声明必须为正数（None/0/负 ⟹ 不豁免，交回维度① 原判 FAIL）。
    return n_remote > 0


_DTYPE_NAME_ASYM: list[dict[str, Any]] = []


def _note_dtype_name_asymmetry(n_only_local: int, n_only_remote: int) -> None:
    """记一笔「两侧 dtype 层名集合不对称」的**非违例**观察（任务 #194）。

    ★**为什么不是违例**：dtype 比对已改成**按层名（逻辑身份）**对齐，只在
      **两侧共有**的层名上比对。单侧独有的层名（典型 = 开投机一侧多出的
      `mtp.0.*` 层；亦可为 PP 切分/前缀复用差异）**天然不对应** ⟹ 不是"格式错"。
    ★**为什么仍要记账**：让覆盖度统计能看见"有多少层是单侧的"，避免"交集空
      导致零比对却静默算过"（零共有层另有强校验分支显式报 FAIL）。

    Args:
        n_only_local: 仅本端（D）有的层名数。
        n_only_remote: 仅声明侧（P）有的层名数。
    """
    rec = {"only_local": int(n_only_local), "only_remote": int(n_only_remote)}
    if rec in _DTYPE_NAME_ASYM:
        return
    _DTYPE_NAME_ASYM.append(rec)


def get_dtype_name_asymmetry() -> list[dict[str, Any]]:
    """返回 dtype 层名不对称记账副本（供覆盖度统计，**非违例**）。"""
    return [dict(x) for x in _DTYPE_NAME_ASYM]


def reset_dtype_name_asymmetry() -> None:
    """清空 dtype 层名不对称记账（测试隔离用）。"""
    _DTYPE_NAME_ASYM.clear()


def _violate(kind: str, detail: str) -> None:
    """记一次违例并 raise（★先记账后 raise：违例证据不因异常抛出而丢失）。

    ★**可审计**（P0-2）：若设了 `MOCK_VIOLATION_LEDGER=<path>`，违例**同时**落一条
    JSONL。★为什么需要：真 P/D 推理里校验器跑在**独立进程**内，进程内
    `_VIOLATIONS` 列表外部读不到 ⟹ 部署验收脚本（`scripts/e2e_acceptance.sh`）
    必须靠**落盘账本**判"门② 零违例"（否则只能靠"请求没失败"间接推断，证据弱）。
    未设 env ⟹ 只进程内记账（零行为变化，契约 1 成立）。
    """
    _VIOLATIONS.append({"kind": kind, "detail": detail})
    led = os.environ.get("MOCK_VIOLATION_LEDGER")
    if led:
        try:
            import json as _json
            import time as _time

            with open(led, "a", encoding="utf-8") as f:
                f.write(_json.dumps(
                    {"event": "violation", "kind": kind, "detail": detail,
                     "ts": _time.time()}, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 记账失败不影响判据本身
            pass
    raise ValidationError(f"[{kind}] {detail}")


# ============================================================
# 故障注入开关点（★阶段 5 只留**标志位**，注入器属阶段 8/I 组）
# ============================================================

# ★为什么现在只留标志：doc 50-06 风险① 明确"用 `_injected_early` 标志区分
#   正常路径放行 vs 注入时 raise"，并注明"本阶段留标志，注入在 I4"。
#   本模块提供**置位/复位 API**，阶段 8 的注入器（CP54/CP55）只需调用它，
#   **无需改校验器一行**。
_INJECTIONS: set[str] = set()


def enable_injection(name: str) -> None:
    """打开一个注入点（阶段 8 的注入器调用；测试也用它做反证）。

    已定义的注入点：
    - ``"event_early"``：把 `FakeEvent.wait()` 变成"wait 未 record 的事件"
      （时序倒置，CP54）⟹ `order_ok` 应 raise。

    Args:
        name: 注入点名称（未知名称也记录，便于后续扩展）。
    """
    _INJECTIONS.add(str(name))


def disable_injection(name: str | None = None) -> None:
    """关闭注入点（``None`` = 全部关闭）。"""
    if name is None:
        _INJECTIONS.clear()
    else:
        _INJECTIONS.discard(str(name))


def injection_enabled(name: str) -> bool:
    """查询注入点是否打开。"""
    return str(name) in _INJECTIONS


# ============================================================
# 形态归一：兼容两类真调用形态
# ============================================================

def _normalize_blocks(blocks: Any) -> list[Any]:
    """把任意外部形态归一成"块条目列表"。

    ★必须兼容的两类真形态（亲验）：
    - `fake_engine.batch_transfer_*` 传 **指针 int 列表**（`[0x1000_0000, ...]`）
    - `p4_ops.cv1_memcpy` 传 **指针数组**（`src_ptrs` / `dst_ptrs`）
    - 以及单元测试可能传的 `[('layer', id), ...]` 元组形态

    归一规则：None → []；Sequence → list；单个标量 → [该标量]。
    """
    if blocks is None:
        return []
    if isinstance(blocks, (list, tuple)):
        return list(blocks)
    return [blocks]


def _block_key(entry: Any) -> Any:
    """把块条目压成一个可比较的"身份键"。

    ★身份语义：真源码里 block 的等价性由 **`(layer_index, block_id)`** 决定
    （`mooncake_hybrid_connector.py:694-695`）。但对**纯指针**形态（`p4_ops`），
    身份只能取指针本身（mock 无法从裸地址反解层块号——需 `ctx.block_stride`）。

    ⟹ 本函数**只做归一**，不改语义：元组取 `(layer, id)`；指针取自身。
    """
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        return (entry[0], entry[1])
    return entry


# ============================================================
# CV1：传输长度正确性
# ============================================================

def cv1_move(src_blocks: Sequence[Any], dst_blocks: Sequence[Any],
             sizes: Sequence[int] | None = None, ctx: Any = None,
             **kwargs: Any) -> bool:
    """CV1：校验**搬运长度**与源/目标块数一致（防"短搬"导致尾部残留旧数据）。

    ★真契约（`mooncake_hybrid_connector.py:696`）：
    `length = block_len * len(local_block_id)` ⟹ 每个源块的搬运字节数
    应等于其应搬字节数（由 `ctx["block_len"] × 块数` 推出，或由 `sizes` 直接给出）。

    **判据**：
    1. 源/目标**块数必须相等**（不等即调用方参数错，搬运会越界或漏搬）
    2. 若给了 `sizes`：**长度序列条数**必须等于块数（防传长度时漏项）
    3. 若给了 `ctx["block_len"]` 与 `ctx["n_blocks_per_entry"]`：
       每个 `size` 必须等于 `block_len * n_blocks_per_entry`（**精确匹配**，
       短搬（偏小）与超搬（偏大）都算违例）

    ★为什么"超搬"也算违例：超搬会**踩坏相邻 block**（真源码地址是连续算出的，
    `src_layer_base_addr + block_id * block_stride`）⟹ 同样是乱码根因。

    Args:
        src_blocks: 源块（指针 int / (layer, id) 元组 / 两者混合）。
        dst_blocks: 目标块（同形态）。
        sizes: 每块搬运字节数（可选；真调用点会给）。
        ctx: 上下文（可选），可含
            ``block_len`` / ``n_blocks_per_entry`` / ``expected_size``。
        **kwargs: 兼容位置/关键字混调的容错（如 `direction=`）。

    Returns:
        True（校验通过）。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    src = _normalize_blocks(src_blocks)
    dst = _normalize_blocks(dst_blocks)

    # 判据 1：块数相等
    if len(src) != len(dst):
        _violate("CV1", f"源/目标块数不等：src={len(src)} dst={len(dst)}（搬运会越界或漏搬）")

    if not src:
        return True  # 空传输：无违例（真源码可能传空列表）

    # 判据 2：sizes 条数一致
    if sizes is not None:
        sizes_l = list(sizes)
        if len(sizes_l) != len(src):
            _violate("CV1", f"sizes 条数与块数不等：sizes={len(sizes_l)} 块数={len(src)}")

        # 判据 3：逐块长度精确匹配（若 ctx 给出应搬字节数）
        # ★★逐层判（2026-09-19 修正）：先按地址反解该块所在层，再取**该层**的
        #   `block_len`。原实现用全局唯一 block_len ⟹ 多层异构时判据整体失效。
        for i, s in enumerate(sizes_l):
            layer = _layer_of_addr(src[i], ctx)
            if layer is None:
                layer = _layer_of_addr(dst[i], ctx)
            expected = _expected_size(ctx, layer)
            if expected is None:
                continue  # 该层未声明长度 ⟹ 跳过（不猜不误报）
            if int(s) != int(expected):
                _violate(
                    "CV1",
                    f"第 {i} 块搬运长度错：实 {int(s)} 字节，应 {int(expected)} 字节"
                    f"（{'短搬' if int(s) < int(expected) else '超搬'} → 乱码）",
                )

    # 判据 3b：ctx 直接给单块 expected_size 但没给 sizes（真调用点可能只给 total）
    total = _ctx_get(ctx, "total_bytes")
    if total is not None and sizes is None:
        expected = _expected_size(ctx)
        if expected is not None and len(src) > 0:
            want_total = int(expected)
            if int(total) != want_total:
                _violate("CV1", f"总搬运字节错：实 {int(total)}，应 {want_total}")

    return True


def _hash_bytes(b: Any) -> str:
    """对一段 bytes-like 求 sha256（用于内容比对的"指纹"，避免把大 buffer 带进报告）。"""
    import hashlib

    h = hashlib.sha256()
    h.update(bytes(b))
    return h.hexdigest()


def _first_diff(a: bytes, b: bytes) -> tuple[int, int, int] | None:
    """逐字节找第一处不同，返回 ``(offset, a_byte, b_byte)``；全同返 ``None``。"""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return (i, a[i], b[i])
    if len(a) != len(b):
        return (n, a[n] if n < len(a) else -1, b[n] if n < len(b) else -1)
    return None


def cv1_content(src_bytes: Any = None, dst_bytes: Any = None,
                ctx: Any = None, pairs: Any = None,
                expected_digest: Any = None, actual_digest: Any = None,
                **kwargs: Any) -> bool:
    """CV1-内容：校验**搬过去的字节 == 源字节**（★SR18 CV1 的"内容一致"那一半）。

    ★★**为什么需要它**（这是 L4 数据正确性的核心，也是本模块此前最大的空洞）：
    `cv1_move` 只验**长度**（搬了多少字节），**从不验"搬对了没"**——
    所有既有断言都停在"搬了 N 笔 / N 字节"（计数层）。而 `docs/29` **SR18 CV1**
    的定义是"数据搬移时源与目标的**身份/布局/内容**一致"——**"内容"是 CV1 的
    题中之义**；`docs/35:65` 亦明说"CP6/CP17 不校验搬过去的字节内容是否正确，
    **那属 CV1 的'内容一致'**"。SR20 只排除**算子数值**、不排除**搬移内容**
    ⟹ 逐字节比对**合法**。

    ★**判据硬度 = 逐字节（不是抽样）**：SR18 的定位是"把硬件**静默**错误转成
    mock 显式失败"。抽样比对会漏掉"仅少数字节错"的静默错位 ⟹ 必须**逐字节**。

    两种用法（二者等价，前者更省内存）：

    - **指纹式**：`cv1_content(expected_digest=..., actual_digest=...)`
      —— 调用方（`fake_engine`）各自算 sha256 后传进来。**推荐**：
      避免把 GB 级 KV buffer 拷进校验器栈。
    - **直传式**：`cv1_content(src_bytes=..., dst_bytes=...)`
      —— 直接给两段 bytes-like，本函数自行逐字节比对并报**首个差异偏移**。

    ★★**信息充分性闸门（防假阳性，与 CV4b 同原则）**：
    **拿不到内容就跳过**（`None`），**不猜、不误报**。真机上有两种情况本就无法比对：
    ① 传输未真搬（mock 无 buffer 访问权）；② 只读了计数不读数据。
    这两种情形下 `cv1_content` 必须返回 True（静默放行），
    由**别的判据**（CV1 长度 / CV2 身份 / CV4b 地址）负责——不在内容层误报。

    Args:
        src_bytes: 源内容（bytes-like，可选）。
        dst_bytes: 目标内容（bytes-like，可选）。
        ctx: 兼容位（未用；本判据不依赖几何上下文）。
        pairs: ``[(src_bytes, dst_bytes), ...]`` 批量形态（可选）；
            与 `src_bytes`/`dst_bytes` 二选一。
        expected_digest: 源内容 sha256（hex，可选；与 `actual_digest` 配对用）。
        actual_digest: 目标内容 sha256（hex，可选）。
        **kwargs: 容错。

    Returns:
        True（内容一致 / 信息不足跳过）。

    Raises:
        ValidationError: 内容不一致（逐字节/指纹任一发现差异）。
    """
    if not _ENABLED:
        return True

    # --- 形态 A：指纹式 ---
    if expected_digest is not None or actual_digest is not None:
        if expected_digest is None or actual_digest is None:
            return True  # 半边缺失 ⟹ 信息不足，跳过（不猜）
        if str(expected_digest) != str(actual_digest):
            _violate(
                "CV1-内容",
                f"KV 搬移内容不一致：源 sha256={str(expected_digest)[:16]}… "
                f"目标 sha256={str(actual_digest)[:16]}…（★静默数据错位 —— "
                "长度对但内容错，正是 CV1「内容一致」要抓的）",
            )
        return True

    # --- 形态 B：批量直传 ---
    if pairs is not None:
        for i, pr in enumerate(pairs):
            try:
                s_b, d_b = pr
            except (TypeError, ValueError):
                continue  # 形态不对 ⟹ 跳过该项（不猜）
            if s_b is None or d_b is None:
                continue
            _cv1_content_one(i, s_b, d_b)
        return True

    # --- 形态 C：单对直传 ---
    if src_bytes is None or dst_bytes is None:
        return True  # 信息不足 ⟹ 跳过（不猜不误报）
    _cv1_content_one(None, src_bytes, dst_bytes)
    return True


def _cv1_content_one(idx: Any, s_b: Any, d_b: Any) -> None:
    """比对一对内容（逐字节），不一致则报首个差异偏移。"""
    try:
        s = bytes(s_b)
        d = bytes(d_b)
    except Exception:  # noqa: BLE001 - 不可转 bytes ⟹ 信息不足，跳过
        return
    if s == d:
        return
    diff = _first_diff(s, d)
    where = "" if idx is None else f"第 {idx} 对 "
    if diff is not None:
        off, sb, db = diff
        where += (
            f"首处差异 @ 偏移 {off}：源 {sb if sb >= 0 else 'EOF'} "
            f"vs 目标 {db if db >= 0 else 'EOF'}；"
        )
    _violate(
        "CV1-内容",
        f"{where}源 {len(s)} 字节 / 目标 {len(d)} 字节，内容不等"
        f"（sha 源={_hash_bytes(s)[:16]}… 目标={_hash_bytes(d)[:16]}…）"
        "★静默数据错位：长度对但字节错 —— CV1「内容一致」判据",
    )


def content_digest(a: Any) -> str | None:
    """算一段 bytes-like 的 sha256（给调用方在**搬移前/后**各自取指纹用）。

    ★为什么单独暴露：`fake_engine` 需要**在 `_do_move` 之前**取源指纹、
    **之后**取目标指纹，再喂给 `cv1_content`。取指纹的动作必须在引擎侧，
    因为只有引擎能拿到真 buffer（`_buf_of` 白名单，见 `fake_engine` 注）。

    Args:
        a: bytes-like（bytes/bytearray/memoryview）。

    Returns:
        hex sha256；不可转则 ``None``（信息不足 ⟹ 调用方跳过比对）。
    """
    if a is None:
        return None
    try:
        return _hash_bytes(a)
    except Exception:  # noqa: BLE001
        return None


def install_content_hook() -> None:
    """把 `cv1_content` 注册为 `contract` 的**独立**内容校验挂点（审计必须安装）。

    ★为什么它是独立挂点而非 `_VALIDATORS` 里的必调项：`contract.on_transfer`
    的入参是**地址表**（无字节内容）⟹ 传统计式的 `_VALIDATORS` 链**拿不到内容**。
    内容比对只能在 **`fake_engine` 真搬的现场**（`_do_move` 前后）做，
    故这里只登记"能力已装好"，实际调用由引擎完成（对齐模块头注 A3 精神：
    引擎自行补齐上下文，无需改真源码）。
    """
    from . import spi

    _contract = spi.get("kv_contract")
    if _contract is None:
        # 真机上 KV 传输内部通常无此挂点 ⟹ 内容校验不可判定（NA），不是 FAIL
        spi.na("kv_contract 未提供：KV 内容校验不可判定（CV1）")
        return
    fn = getattr(_contract, "install_content_validator", None)
    if callable(fn):
        fn(cv1_content)


def _ctx_get(ctx: Any, key: str) -> Any:
    """从 ctx 取字段（兼容 dict 与属性对象两种形态）。"""
    if ctx is None:
        return None
    if isinstance(ctx, dict):
        return ctx.get(key)
    return getattr(ctx, key, None)


def _layer_of_addr(addr: Any, ctx: Any) -> int | None:
    """把裸地址反解成**层号**（`ctx["src_layer_base_addrs"]` 中最大 `base <= addr` 的下标）。

    ★★为什么要"最大 base <= addr"而非"第一个能整除 stride 的层"
    （2026-09-19 实测踩坑）：后者会把 `_L1(0x2000_0000) + k*stride` 误判到层 0
    （因 `_L1 - _L0` 恰能整除 `stride`）⟹ 报出的层号全错。

    ★非指针形态（元组 `(layer, id)`）或 ctx 缺层基址 ⟹ 返回 ``None``（不猜）。

    Returns:
        层号；无法反解时 ``None``。
    """
    if not isinstance(addr, int):
        return None
    bases = _ctx_get(ctx, "src_layer_base_addrs") or _ctx_get(ctx, "dst_layer_base_addrs")
    if not bases:
        return None
    order = sorted(range(len(bases)), key=lambda i: int(bases[i]))
    hit: int | None = None
    for i in order:
        if int(bases[i]) <= addr:
            hit = i
        else:
            break
    return hit


def _expected_size(ctx: Any, layer: int | None = None) -> int | None:
    """从 ctx 推出"每块应搬字节数"（真源码 `:695 length = block_len * n_blocks`）。

    ★★**逐层优先（2026-09-19 亲验修正，原实现有真缺陷）**：
    真源码的 `block_len_per_addr` 是**逐层列表**（DSV4 的 `compress_ratios`
    含 0/128/4 ⟹ 不同层 KV 结构不同 ⟹ block_len 确实逐层不同）。
    原实现只认全局唯一 `block_len` ⟹ 多层异构时返回 `None`、**判据 3 整体失效**
    （实测：多层 block_len 不同时，`length=9999` 超搬**静默通过**）。

    取值优先级（`layer` 给出时）：
    1. ``ctx["block_len_per_layer"][layer]``（逐层真值）—— 最可信
    2. ``ctx["expected_size"]`` / ``ctx["block_len"]``（单层/同构情形）
    3. 该层未声明 ⟹ ``None``（该校验条目跳过，**不猜不误报**）

    Args:
        ctx: 传输上下文（dict 或属性对象）。
        layer: 该条目的层号（由地址反解得到）；``None`` 表示未知/不适用。

    Returns:
        应搬字节数；信息不足时 ``None``。
    """
    n_per = _ctx_get(ctx, "n_blocks_per_entry")
    n_mul = int(n_per) if n_per is not None else 1

    if layer is not None:
        per_layer = _ctx_get(ctx, "block_len_per_layer")
        if per_layer is not None:
            try:
                bl = per_layer[int(layer)]
            except (IndexError, KeyError, TypeError):
                bl = None
            if bl is not None:
                return int(bl) * n_mul

    direct = _ctx_get(ctx, "expected_size")
    if direct is not None:
        # ★仅当 layer 未知时才用全局值（层已知且该层无逐层值 ⟹ 宁缺勿猜：
        #   用别的层的长度去判本层 = 误报来源）
        if layer is None:
            return int(direct)
    block_len = _ctx_get(ctx, "block_len")
    if block_len is not None and layer is None:
        return int(block_len) * n_mul
    return None


# ============================================================
# CV2：block 身份映射正确性（★已从"只验形状"升级为"验身份"）
# ============================================================

def cv2_identity(src_blocks: Sequence[Any], dst_blocks: Sequence[Any],
                 ctx: Any = None, **kwargs: Any) -> bool:
    """CV2：校验**身份映射**（同层同块号 → 同层同块号），防数据串位。

    ★真契约（`mooncake_hybrid_connector.py:694-695`）：
    ```
    src = src_layer_base_addr + local_block_id[0] * block_stride
    dst = dst_layer_base_addr + remote_block_id[0] * block_stride
    ```
    ★★**正确语义 = 层号必须一致，块号允许不同**（2026-09-19 亲验修正）：
    真源码里 `local_block_id`（P 端源）与 `remote_block_id`（D 端目标）是
    **两个独立变量**，由 `group_concurrent_contiguous` **按索引配对**
    （`mooncake_hybrid_connector.py:691`）⟹ **同层内块号不同是合法搬移**
    （P 端块 3 → D 端块 9 完全正常）。
    原实现要求"块号也相同" ⟹ 对合法场景**误报乱码**（假阳性，已实测）。

    **三级判据（按可用信息强度递进）**：
    1. **块数相等**（弱）：形状层。
    2. **层号一致**（中）：源/目标**逐条**的 `layer` 必须相同
       （跨层 = 数据串位 = 真乱码）。块号不同 ⟹ 记入 `_REMAPPED`（非违例）。
    3. **地址反解身份**（强）：若 `ctx` 给了
       ``layer_base_addrs`` / ``block_stride``（真源码 `:692-693` 的两组真值），
       则把 `src`/`dst` 的**裸地址**反解成 `(layer, block_id)` 再按判据 2 比对。
       ★这是唯一能对**纯指针形态**（`fake_engine` / `p4_ops`）生效的判据。

    ★阶段 3 的占位**只做判据 1**（同块数即放行）——本实装补齐 2、3，
    使"层/块错位"这类真乱码**能被抓到**。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    src = _normalize_blocks(src_blocks)
    dst = _normalize_blocks(dst_blocks)

    # 判据 1：块数相等
    if len(src) != len(dst):
        _violate("CV2", f"源/目标块数不一致：{len(src)} != {len(dst)}")

    if not src:
        return True

    # 判据 3（优先，最强）：能从 ctx 反解地址则逐条比对身份
    # ★★入口改为"只要有**层基址**即可"（2026-09-19 修正）：stride 从**逐层表**
    #   `block_stride_per_layer` 取，**不再要求**全局唯一 `block_stride`
    #   （多层异构时后者缺失 ⟹ 原实现整体跳过 ⟹ 跨层乱码漏报，已实测）。
    layer_bases_src = _ctx_get(ctx, "src_layer_base_addrs") or _ctx_get(ctx, "layer_base_addrs")
    layer_bases_dst = _ctx_get(ctx, "dst_layer_base_addrs")
    if layer_bases_src is not None and all(
        isinstance(e, int) for e in (src + dst)
    ):
        _cv2_check_by_address(src, dst, _ctx_get(ctx, "block_stride"),
                              layer_bases_src, layer_bases_dst, ctx)
        return True

    # 判据 2：身份键集合相等（元组形态）
    src_keys = [_block_key(e) for e in src]
    dst_keys = [_block_key(e) for e in dst]
    # ★判据 2（元组形态）：**层号逐条一致**；块号不同不判违例（真源码允许，
    #   见 `:694-696` 的 local/remote 是独立变量）。语义与判据 3 **统一**，
    #   避免"同一事实两种判法"（原实现此处要求身份全等 ⟹ 假阳性）。
    if all(isinstance(k, tuple) and len(k) >= 2 for k in src_keys + dst_keys):
        n_bad_layer = 0
        for i, (sk, dk) in enumerate(zip(src_keys, dst_keys)):
            if sk[0] != dk[0]:
                n_bad_layer += 1
                _violate("CV2", f"第 {i} 条**跨层**错位：源层 {sk[0]}(块 {sk[1]}) "
                                f"→ 目标层 {dk[0]}(块 {dk[1]})（层不匹配 → 数据串位乱码）")
            elif sk[1] != dk[1]:
                _REMAPPED.append({"i": i, "src": sk, "dst": dk})
        # 源/目标**层集合**必须一致（防"少了某层"这类结构错）
        src_layers = {k[0] for k in src_keys}
        dst_layers = {k[0] for k in dst_keys}
        if src_layers != dst_layers:
            _violate("CV2", f"层集合不匹配：缺 {sorted(src_layers - dst_layers)} "
                            f"多 {sorted(dst_layers - src_layers)}")

    # 判据 2b：纯指针形态且无 ctx ⟹ **只**能验块数（弱判据）
    #  ★诚实标注：此处**不验身份**（缺 stride 无法反解），**不假装已验**。
    return True


def _cv2_check_by_address(src: list[Any], dst: list[Any], stride: int,
                          src_bases: Any, dst_bases: Any, ctx: Any) -> None:
    """判据 3：用 `stride` + 层基址把裸地址反解成 `(layer, block_id)` 再比对。

    ★语义对齐真源码 `:694-695`：
        addr = layer_base_addr + block_id * block_stride
    ⟹ 反解 `block_id = (addr - layer_base_addr) / block_stride`（须整除）。

    ★★**层归属必须唯一**（2026-09-19 亲验修正，原实现有真 bug）：
    原实现"遍历层，第一个能整除的即命中"会**误判层号**——实测
    `base1(0x2000_0000) + 5*stride` 在 stride=0x1000 时，`delta=0x1000_0000`
    相对 base0 也能整除 ⟹ 被解成 `(0, 65541)` 而非 `(1, 5)`，**层号全错**。

    正解：层基址**升序**排列后，取**最大的 `base <= addr`** 那一层
    （即"addr 落在哪一层的地址区间内"），再在该层内算 block_id。

    ★真源码为什么不会有此歧义：`block_stride` × `num_blocks` 恰为该层缓冲大小，
    层基址是**按层缓冲首地址**给出的（`kv_caches_base_addr` 逐层记录），
    各层区间不重叠 ⟹ "最大 base <= addr" 才是真语义。
    """
    n_layers = len(src_bases)
    stride_per_layer = _ctx_get(ctx, "block_stride_per_layer")

    def _stride_of(layer_idx: int) -> int | None:
        """取该层的 stride：逐层表优先，退化到全局 `stride`（单层/同构情形）。"""
        if stride_per_layer is not None:
            try:
                v = stride_per_layer[int(layer_idx)]
            except (IndexError, KeyError, TypeError):
                v = None
            if v is not None:
                return int(v)
        return int(stride) if stride is not None else None

    def _decode(addr: int, bases: Any) -> tuple[int, int] | None:
        addr = int(addr)
        # 找"最大 base <= addr"的层（层基址须升序；乱序则先排索引）
        order = sorted(range(n_layers), key=lambda i: int(bases[i]))
        hit: int | None = None
        for layer_idx in order:
            if int(bases[layer_idx]) <= addr:
                hit = layer_idx
            else:
                break
        if hit is None:
            return None
        st = _stride_of(hit)
        if st is None or st <= 0:
            return None  # ★该层未声明 stride ⟹ 无法反解（不猜）
        delta = addr - int(bases[hit])
        if delta % st != 0:
            return None
        return (hit, delta // st)

    if dst_bases is None:
        dst_bases = src_bases  # 同侧基址（真源码用各自侧基址，mock 缺省时退化）

    for i, (s, d) in enumerate(zip(src, dst)):
        s_id = _decode(int(s), src_bases)
        d_id = _decode(int(d), dst_bases)
        # ★★无法反解时的语义（2026-09-19 修正，防误报）：
        #   反解失败的原因通常是**该层未声明 stride**（信息不足），
        #   而非"地址非法"。按"宁可漏报不误报"原则 ⟹ **跳过该条**（不 raise）。
        #   ⟹ 强判据只在信息齐备的层上生效，信息缺失的层退化为不判。
        if s_id is None or d_id is None:
            continue
        # ★★核心判据（2026-09-19 亲验修正，原实现有**假阳性**）：
        #   真源码 `:694-696` 的 `local_block_id`（源）与 `remote_block_id`（目标）
        #   是**两个独立变量**，由 `group_concurrent_contiguous` **按索引配对**
        #   ⟹ **块号本来就允许不同**（P 端块 3 → D 端块 9 是合法搬移）。
        #   原实现要求 `s_id == d_id` ⟹ 对合法场景**误报乱码**（已实测确认）。
        #
        #   正确语义 = **层号必须一致**（P 端层 k 的数据只能落到 D 端层 k）；
        #   块号不同是正常的 KV 位置搬移，仅在详情里记一笔供诊断。
        if s_id is not None and d_id is not None:
            if s_id[0] != d_id[0]:
                _violate("CV2", f"第 {i} 条**跨层**错位：源层 {s_id[0]}(块 {s_id[1]}) "
                                f"→ 目标层 {d_id[0]}(块 {d_id[1]})"
                                "（层不匹配 → P/D 数据串位乱码）")
            elif s_id[1] != d_id[1]:
                _REMAPPED.append({"i": i, "src": s_id, "dst": d_id})


# ============================================================
# CV3：传输时序正确性
# ============================================================

def cv3_order(transfer_seq: Sequence[Any], ctx: Any = None,
              **kwargs: Any) -> bool:
    """CV3：校验传输记录**格式与方向**合法性（防传输序被静默破坏）。

    ★真契约（`mooncake_hybrid_connector.py:687-700`）：真源码先算地址表
    （`src_list`/`dst_list`/`length_list`）再逐层搬运。

    ★**能力边界（诚实标注，勿高估）**：本函数**不验块级"先写后读"因果**——
    真记录里**没有**块号/方向字段（见下方格式修正），证据不足。真正的
    块级因果校验需 CP54/CP55 注入块级信息（阶段 8）。当前判据见下。

    ★★**真格式亲验修正（2026-09-19，原实现有真 bug）**：
    `contract.py:239` 实际追加的是 **`(session_id, n_blocks_str, total_bytes)`**
    ——**第一列是 session_id，根本没有 `kind` 字段**！原实现按
    `(kind, session, ...)` 解读，会把 session_id 当 kind 判 ⟹ **正例也被误报**
    （实测：`kind='s1'` 报"不可识别"）。这是真契约不符，必须修。

    修正后的两级判据（只依赖**真实存在**的信息）：
    1. 序列元素**格式合法**（3 元组，`n_blocks` 可转 int、非负）
    2. `session_id` 非空（真源码 `transfer_sync(session_id, ...)` 必传会话）
    3. 若 `ctx["kind"]` 给了传输方向（由 `_record` 经 ctx 送进来）：
       必须是 `read`/`write`/`sync` 之一

    ★诚实标注：更细的"同块先写后读"需要块级因果信息（属 CP54/CP55 注入范畴，
    下个迭代）；本阶段做到"格式 + 会话 + 方向"三级，
    **不假装已验块级因果**。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    seq = list(transfer_seq or [])
    for i, ev in enumerate(seq):
        # ★真格式：(session_id, n_blocks_str, total_bytes)
        if not isinstance(ev, (tuple, list)) or len(ev) < 3:
            _violate("CV3", f"第 {i} 条传输记录格式非法：{ev!r}"
                             "（真格式为 (session_id, n_blocks, total_bytes)）")
        if ev[0] in (None, ""):
            _violate("CV3", f"第 {i} 条传输记录 session_id 为空（真源码必传会话）")
        try:
            n_blocks = int(ev[1])
            total = int(ev[2])
        except (TypeError, ValueError):
            _violate("CV3", f"第 {i} 条传输记录 n_blocks/total 非法：{ev!r}")
            continue
        if n_blocks <= 0:
            _violate("CV3", f"第 {i} 条传输记录块数为 {n_blocks}（真源码不会传空传输）")
        if total <= 0:
            _violate("CV3", f"第 {i} 条传输记录总字节为 {total}（真源码不会传空搬运）")

    # 判据 3：方向（若调用方经 ctx 声明）
    kind = _ctx_get(ctx, "kind")
    if kind is not None and str(kind).lower() not in ("read", "write", "sync"):
        _violate("CV3", f"传输方向非法：{kind!r}（应为 read/write/sync）")
    return True


# ============================================================
# CV3 的"实时"挂点：FakeEvent.wait → order_ok(event, stream)
# ============================================================

def order_ok(event: Any, stream: Any = None, **kwargs: Any) -> bool:
    """`FakeEvent.wait()` 的**实时**时序钩子（预置挂点 `npu_runtime.py:74`）。

    ★真契约（主代理亲验 `mock_torch_npu/npu_runtime.py:70-78`）：
    `FakeEvent.wait(stream)` 在"事件尚未被 record"时语义非法（真机会阻塞到超时），
    真源码依赖 event/stream 的**record→wait** 顺序。
    ⟹ mock 在此钩子里校验：
    1. `event` 必须存在且已 `record`（否则 `wait` 是空等 → 时序错）
    2. 若给了 `stream`，`event` 的 record 流与 wait 流必须是同一流族
       （跨流 wait 需显式同步，mock 下视为可疑）

    ★★**"未 record 的 wait"必须区分合法等待与注入错乱**（2026-09-19 修正）：
    真硬件上 `wait()` 一个尚未 record 的事件是**合法等待**（会阻塞到 record 或超时），
    **不是错误**。文档 50-06 风险①明确："正常路径放行 vs 注入时 raise；
    只有**注入时序倒置（CP54/CP55）**才应 raise ⟹ 用 `_injected_early` 标志区分"。
    原实现无条件把"未 record"判为违例 ⟹ **误报**（正常路径也会炸）。
    修正：仅当事件带 `_injected_early = True`（注入器置位）时才判违例。

    ★为什么返回 bool 而非 raise：`npu_runtime.py:74` 的预置调用点
    **按"取返回值"使用**（`from hardening import order_ok`）；但为了让违例
    **必被上层发现**（而非被忽略的 False），此处**同时**记账 + raise
    （与 CV1/CV2/CV3 一致的失败语义）。

    ★注意：`record` 过的判据取 `event._mock_recorded`（由 `FakeEvent.record` 置位）。
    若该属性不存在（不同实现版本），**降级为只验 event 非 None**（不误报）。
    """
    if not _ENABLED:
        return True

    if event is None:
        _violate("CV3", "wait(None)：等待空事件（真机会超时/非法）")

    # ★只在**注入**（I 组，CP54/CP55）时才把"未 record"当违例；
    #   正常路径下这是合法的阻塞等待（真硬件语义），放行。
    #   两条等价的注入通道（阶段 8 的注入器任选其一）：
    #     ① 事件自带 `_injected_early = True`（注入器直接打标记）
    #     ② `enable_injection("event_early")`（全局开关）
    if getattr(event, "_injected_early", False) or injection_enabled("event_early"):
        if getattr(event, "_mock_recorded", None) is not True:
            _violate("CV3", f"wait 未 record 的事件 {event!r}：时序倒置（注入 CP54）")

    if stream is not None:
        rec_stream = getattr(event, "_mock_stream", None)
        if rec_stream is not None and rec_stream is not stream:
            ev_name = getattr(rec_stream, "name", repr(rec_stream))
            st_name = getattr(stream, "name", repr(stream))
            _violate("CV3", f"跨流 wait：事件 record 于 {ev_name}，却在 {st_name} 上 wait"
                            "（需显式同步，mock 下判为时序可疑）")
    return True


def wait_event_ok(event: Any, stream: Any = None, **kwargs: Any) -> bool:
    """``stream.wait_event(ev)`` 的时序钩子 —— ★与 :func:`order_ok` **判据不同**。

    ★★为什么必须分开（2026-09-28，任务 #194 容器内实测）：

    `torch.npu` 的两个 API 语义相反，**都合法**：

    | API | 含义 | 跨流 |
    |---|---|---|
    | ``ev.wait(stream)``       | 让 **stream** 等 ev（显式指定目标流） | 需显式同步 ⟹ :func:`order_ok` 判可疑 |
    | ``stream.wait_event(ev)`` | 让**本流**等 ev（调用者就是目标流） | ★**跨流正是其用途** |

    真源码 MoE 共享专家路径用的正是后者（`fused_moe_0_23_0.py:686` 主流
    `record_event()` ⟹ `:575` 在 `shared_experts_calculation_stream()` 里
    `wait_event(...)`）—— 这是**多流 overlap 的标准同步**：让共享专家计算
    等 MoE gate 完成。原实装把 `wait_event` 转成 `ev.wait(self)` ⟹ 合法路径
    **被误报「跨流 wait」**（开 MTP 后 D 侧 `profile_run` 即在此炸）。

    ⟹ 本函数**只判**「event 必须已 record」（未 record 的等待在注入 CP54 下
    才是违例，与 :func:`order_ok` 同口径），**不判跨流**。
    """
    if not _ENABLED:
        return True

    if event is None:
        _violate("CV3", "wait_event(None)：等待空事件（真机会超时/非法）")

    if getattr(event, "_injected_early", False) or injection_enabled("event_early"):
        if getattr(event, "_mock_recorded", None) is not True:
            _violate("CV3", f"wait_event 未 record 的事件 {event!r}：时序倒置（注入 CP54）")
    return True


# ============================================================
# CV4：HCCL 组生命周期配平
# ============================================================

def cv4_ledger(ledger: Any = None, ctx: Any = None, **kwargs: Any) -> bool:
    """CV4：校验 HCCL 组生命周期**配平**（sleep 后活跃组必为 0）。

    ★真契约（`sleep_mem_optimized.py:52/60-64`）：`hccl.sleep()` 销毁全部组、
    `hccl.wakeup()` 复原 ⟹ 任何时刻"活跃组数"应等于"已创建但未销毁"的数；
    sleep 之后**必须为 0**（否则句柄泄漏，wakeup 时复用冲突 → 通信挂死）。

    **判据**（从 `HcclGroupLedger` 真接口取值，亲验 `mock_hcom/ledger.py`）：
    1. `counts["create"] - counts["destroy"]` 应等于当前 `balance()`
       （记账自洽：防"销毁了没记"或"记了没销毁"）
    2. 若 `ctx` 标记 `after_sleep=True`：`balance()` 必须为 0
    3. `counts["destroy"] <= counts["create"]`（防销毁次数超创建 —— 负活跃数）

    Args:
        ledger: `HcclGroupLedger` 实例（缺省取进程单例 `mock_hcom.ledger.get_ledger()`）。
        ctx: 可选上下文，支持 ``after_sleep``。
        **kwargs: 容错。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    if ledger is None:
        from . import spi

        _ledger_mod = spi.get("comm_ledger")
        if _ledger_mod is None:
            # 真机上 HCOM 记账挂点通常不可得 ⟹ HCCL 集合通信校验不可判定（NA）
            spi.na("comm_ledger 未提供：HCCL 通信账本校验不可判定")
            return True
        ledger = _ledger_mod.get_ledger()

    snap = ledger.snapshot()
    counts = snap.get("counts", {})
    created = int(counts.get("create", 0))
    destroyed = int(counts.get("destroy", 0))
    active = int(snap.get("balance", 0))

    # 判据 3：销毁不得超创建
    if destroyed > created:
        _violate("CV4", f"destroy({destroyed}) > create({created})：销毁次数超创建（记账错/重复销毁）")

    # 判据 1：记账自洽
    expect_active = created - destroyed
    if expect_active != active:
        _violate("CV4", f"组记账不自洽：create-{created}-destroy={destroyed} 预期活跃 {expect_active}，"
                        f"实际 balance={active}")

    # 判据 2：sleep 后必须为空
    if _ctx_get(ctx, "after_sleep") and active != 0:
        _violate("CV4", f"sleep 后仍有 {active} 个活跃组（句柄泄漏 → wakeup 复用冲突）")
    return True


# ============================================================
# 统一入口：把真校验器"替换"进阶段 3 的调用链
# ============================================================

def install() -> None:
    """把本模块的真校验器替换掉 `mock_mooncake.contract` 的占位三元素。

    ★为什么用 `install_validators`（而不是自己建调用链）：
    `contract.on_transfer` 是**唯一的**传输校验入口，它按位调用
    `_VALIDATORS["cv1_move"](src, dst, sizes, ctx)` 等。替换即生效，
    **不动调用链**（这是阶段 3 ★A3 修正后确立的扩展点）。

    ★签名必须逐字匹配（位置参数个数）：
    - `cv1_move(src, dst, sizes, ctx)`
    - `cv2_identity(src, dst, ctx)`
    - `cv3_order(transfer_seq, ctx)`

    本模块的三个函数分别用 `(src_blocks, dst_blocks, sizes=None, ctx=None)`
    与 `(src_blocks, dst_blocks, ctx=None)` 与 `(transfer_seq, ctx=None)` 实现，
    **位置参数完全兼容**（多余关键字参数由 `**kwargs` 兜住）。
    """
    from . import spi

    contract = spi.get("kv_contract")
    if contract is None:
        # 无 mock / 真机无挂点：校验器无处安装 ⟹ 全部 KV 校验项记 NA（非 FAIL）
        spi.na("kv_contract 未提供：CV1/CV2/CV3/CV4b 无法安装，判定为 NA")
        return None

    contract.install_validators(
        cv1_move=cv1_move,
        cv2_identity=cv2_identity,
        cv3_order=cv3_order,
        # ★CV4b（I4）：CP55「静默数据错位」的真判据（地址段/块网格校验）。
        #   经同一扩展点替换占位 ⟹ 不改调用链（契约 on_transfer 已用 `_VALIDATORS.get`）。
        cv4_addressing=cv4_addressing,
    )
    # ★CV1-内容（P0-1 / L4）：KV 真搬的**字节内容**比对（SR18 CV1「内容一致」）。
    #   与上面三元素不同：内容**不在** `on_transfer` 的地址表里 ⟹ 走
    #   `contract` 的**独立挂点**（审计必须安装），由 `fake_engine` 在真搬现场调用
    #   （`_do_move` 前后取指纹）。这是 L4「数据正确性」的实装入口。
    install_content_hook()
    # ★CV7-结构（2026-09-23）：KV **格式/结构/布局**强校验（SR18 CV1 的"布局"
    #   那一半）。同样走 `contract` 独立挂点（结构不在地址表里），由引擎在
    #   传输现场调用。★口径与其他校验器**相反**：信息缺失 ⟹ FAIL（主人要求强校验）。
    install_structure_hook()

    # ★CV3 的运行时挂点：mock 的 `FakeEvent.wait` / `FakeStream.wait_event` 提供
    #   通用 hook 注册表（`register_runtime_hook`），加严层在这里把校验器注册进去。
    #   ★为什么不直接 `from mock_xxx import ...`：依赖方向必须是 加严层 → mock。
    #   历史上 mock 侧写死了 `from mock_validate import order_ok`，加严层改名后
    #   导入失败被 `except ImportError: pass` 吞掉 ⟹ CV3 **静默失效**，
    #   只有「断言必须 raise」的用例才暴露。挂点化杜绝这类失效模式。
    _install_runtime_hooks()


def _install_runtime_hooks() -> bool:
    """把事件时序校验器注册到 mock 的运行时挂点上。

    Returns:
        True 表示至少注册上一个。无 `runtime_pool` 或该后端没提供挂点表时返回
        False 并记 NA —— 真机上 `FakeEvent` 不存在，CV3 本来就不适用。
    """
    from . import spi

    rt = spi.get("runtime_pool")
    register = getattr(rt, "register_runtime_hook", None) if rt is not None else None
    if callable(register):
        register("event_wait", order_ok)
        register("wait_event", wait_event_ok)
        ok = True
    else:
        spi.na("runtime_pool 未提供运行时挂点表：CV3 事件时序校验不可判定")
        ok = False

    # ★CV7 查询槽位：mock 在传输现场问「本端结构 / 对端声明」时回调这两个函数。
    #   未注册时 mock 会整块跳过结构校验（既不误报也不静默放行）。
    probe = spi.get("engine_probe")
    probe_register = getattr(probe, "register", None) if probe is not None else None
    if callable(probe_register):
        probe_register("cv7_local_structure", get_local_structure)
        probe_register("cv7_remote_declaration", get_remote_declaration)
    else:
        spi.na("engine_probe 未提供槽位表：CV7 结构校验的采集侧不可用")

    return ok


# ============================================================
# CV5：状态机/配置一致性（CP40 / CP43 / CP44 / CP45）★阶段 8（H6）
# ============================================================
#
# **CV5 判据**（doc 29 SR18）："配置解析值 vs 实际生效值一致；芯片/模型/调度
# 分支选择正确" ⟹ 报"配置未生效：配 X 实际走 Y"。
#
# ★★★**能力边界（诚实标注，务必先读）**：
# 校验器**本身**无法证明"mock 的 get_soc_version() 返回的是 220"——
# 若直接断言 `get_soc_version() == 220`，那 220 是**我们自己写死在 mock 里的常量**，
# 属"拿 mock 验 mock 自身"（同义反复，feedback
# `mock_910b_mock_tests_must_span_real_contract` 明令禁止）。
#
# 真判据在**真源码的比较逻辑**里：真源码 `vllm_ascend/utils.py:851`：
# ```
# soc_version = torch_npu.npu.get_soc_version()      # ← mock 供数（硬件侧）
# if 220 <= soc_version <= 225: cur_device_type = AscendDeviceType.A2   # ← 真源码判据
# ...
# assert _ascend_device_type == cur_device_type      # ← 真源码硬断言（CP43 原文）
# ```
# ⟹ **本模块提供"一致性外壳"（判据/记账/诊断）**，真**执行**在测试里跑**真源码**：
# 加载真 `vllm_ascend/utils.py`（真归档），让 `check_ascend_device_type()` 真的
# 去调 mock 的 `get_soc_version()`、真的走真比较链、真的跑真 assert。
# 测试断言 = **真源码不抛**（=`cur_device_type == _ascend_device_type == A2`）。
#
# **真源码锚点（主代理亲验，2026-09-22）**：
# - **CP43** `vllm_ascend_src/vllm_ascend/utils.py:845-865` `check_ascend_device_type`
#   （★做**数值比较** `220 <= soc_version <= 225`，非字符串比较——doc 35 §7.1
#   原文"必须返回正确**字符串**"**与真源码不符**，见 `cv5_device_type` docstring）
# - **CP44** `vllm_ascend_src/setup.py:74-132 get_chip_type`（跑 npu-smi，mock 无此命令
#   ⟹ `FileNotFoundError` 子句 `:128-132` 返回 `""`）+ `setup.py:137-150`（空则
#   `RuntimeError`，除非 `SOC_VERSION` env 已设）+ `setup.py:153-193 gen_build_info`
#   （`soc_to_device` 表 `:156-178` + `"ascend950"` 特判 `:181` ⟹ 写
#   `vllm_ascend/_build_info.py`）
#   ★★**归档里已有 `vllm_ascend_src/vllm_ascend/_build_info.py`**（`__device_type__='A2'`）
#   ⟹ CP44 在 mock 下**可得**（前版注释误称"不存在"，2026-09-22 亲验修正）
# - **CP45** `vllm_ascend_src/vllm_ascend/utils.py:834-843 _init_ascend_device_type`
#   （**唯一**按 `_build_info.__device_type__`（缺失时按 `__soc_version__` fallback）
#   生成 `_ascend_device_type` 的地方，★**不读 SOC_VERSION env**）
#   + `utils.py:148-149 is_310p`（下游分支读点）+ `utils.py:868-871 get_ascend_device_type`
# - **CP40** `vllm_ascend_src/vllm_ascend/ascend_config.py:269-277` `enable_kv_nz`
#
# ★**"读值"与"生效值"两个值分别是什么**（CV5 在比什么）：
# - **读值** = mock 侧提供给硬件接口的值（`get_soc_version()` → 220；
#   `_build_info.__device_type__` → "A2"；`SOC_VERSION` env → "ascend910b1"；
#   `additional_config["enable_kv_nz"]`）
# - **生效值** = **真源码比较后落到的分支**
#   （`AscendDeviceType.A2` / gating 后的 `False` / `get_ascend_device_type()` 的取值）
# ⟹ 校验"读值 ⟹ 生效值"这条**因果链**是否成立。

# CP43 的判据常量：真源码 `utils.py:851-859` 的 SoC 数值区间
# ★这些常量**不是**"mock 想要的答案"，而是**真源码判据的参数**
#   （真源码用它们把任意 soc_version 映射到 device_type）⟹ 校验器用它们
#   **复算**真源码应落到哪个分支，再与真源码实际落到的分支比对 = 真校验。
def _discover_real_vllm_ascend_soc_rules() -> tuple[tuple[tuple[int, int, str], ...] | None, dict[str, str] | None]:
    """Auto-sync SoC numeric ranges & setup.py soc_to_device table from mounted vllm-ascend source (0.23 / 0.30 / 0.31+)."""
    import pathlib
    import re
    import sys

    roots: list[pathlib.Path] = []
    env_src = os.environ.get("MOCK_VLLM_ASCEND_SRC", "").strip()
    if env_src:
        roots.append(pathlib.Path(env_src))
    roots.append(pathlib.Path("/vllm-workspace/vllm-ascend"))
    here = pathlib.Path(__file__).resolve()
    for anc in (here.parents[2], here.parents[3]):
        roots.extend([anc / "vllm_ascend_src", anc / "mock-runtime" / "vllm_ascend_src"])
    for sp in sys.path:
        if sp:
            roots.append(pathlib.Path(sp))

    parsed_ranges: tuple[tuple[int, int, str], ...] | None = None
    parsed_table: dict[str, str] | None = None
    for root in roots:
        if not root.is_dir():
            continue
        setup_py = root / "setup.py"
        utils_py = root / "vllm_ascend" / "utils.py"
        if parsed_table is None and setup_py.is_file():
            try:
                blk = re.search(r"soc_to_device\s*=\s*\{(.*?)\n\s*\}", setup_py.read_text(encoding="utf-8", errors="ignore"), re.S)
                if blk:
                    tbl = dict(re.findall(r'"([^"]+)"\s*:\s*"([^"]+)"', blk.group(1)))
                    if tbl:
                        parsed_table = tbl
            except OSError:
                pass
        if parsed_ranges is None and utils_py.is_file():
            try:
                utext = utils_py.read_text(encoding="utf-8", errors="ignore")
                found: list[tuple[int, int, str]] = []
                for m in re.finditer(
                    r"(?:if|elif)\s+(\d+)\s*<=\s*soc_version\s*<=\s*(\d+)\s*:\s*\n\s*cur_device_type\s*=\s*AscendDeviceType\.([A-Za-z0-9_]+)",
                    utext,
                ):
                    found.append((int(m.group(1)), int(m.group(2)), m.group(3)))
                if found:
                    parsed_ranges = tuple(found)
            except OSError:
                pass
        if parsed_table is not None and parsed_ranges is not None:
            break
    return parsed_ranges, parsed_table


_DISCOVERED_RANGES, _DISCOVERED_SOC_TABLE = _discover_real_vllm_ascend_soc_rules()

_SOC_RANGES: tuple[tuple[int, int, str], ...] = _DISCOVERED_RANGES or (
    (220, 225, "A2"),
    (250, 259, "A3"),
    (200, 205, "_310P"),
)
_SOC_EXACT: dict[int, str] = {260: "A5"}

# ★mock 生产环境的期望器件类型（生产容器 = 910B ⟹ A2；doc 35 CP45"mock 走 910B 分支"）
_EXPECTED_DEVICE_TYPE = "A2"


def _soc_to_device_type_by_real_rule(soc_version: Any) -> str | None:
    """按**真源码 `utils.py:851-859` 的分支规则**复算 soc_version 应落到哪个器件类型。

    ★为什么在这里复算：CV5 要"独立于真源码实际执行结果"地给出**期望分支**
    （否则"真源码落 A2 = 期望 A2"是同义反复）。复算规则逐字照 `utils.py:851-859`：
    `220≤v≤225 → A2` / `250≤v≤255 → A3` / `200≤v≤205 → _310P` / `v==260 → A5`。

    Returns:
        器件类型名；不在任何区间时返回 ``None``（真源码会 `raise RuntimeError`）。
    """
    try:
        v = int(soc_version)
    except (TypeError, ValueError):
        return None
    for lo, hi, name in _SOC_RANGES:
        if lo <= v <= hi:
            return name
    return _SOC_EXACT.get(v)


def cv5_device_type(soc_value: Any, actual_device_type: Any,
                    expected: str = _EXPECTED_DEVICE_TYPE,
                    ctx: Any = None, **kwargs: Any) -> bool:
    """CV5/CP43+CP45：校验"**读到的 soc_version** ⟹ **选中的器件类型分支**"一致。

    **判据**（三级）：
    1. **真源码分支规则**：由 `soc_value` 按真规则复算出器件类型；若为 ``None``
       ⟹ 真源码会进 `else: raise RuntimeError("Can not support soc_version")`
       ⟹ 违例（读值不在支持区间）。
    2. **分支一致性**：复算值必须与**真源码实际落到的** `actual_device_type` 相同
       （`actual_device_type` 由测试从真源码的 `get_ascend_device_type()` 取 ——
       这就是"实际生效值"）。比较时归一成**名字字符串**（兼容 Enum 与 str）。
    3. **与期望一致**（仅当 `expected` 非空且 `ctx["skip_expected"]` 未置位）：
       `actual_device_type` 必须等于 mock 生产环境期望的 `A2`。
       ★若测试传 `skip_expected=True`，只做 1+2（"任意 soc ⟹ 分支自洽"场景）。

    ★★**doc 35 §7.1 CP43 原文与真源码不符（主代理 2026-09-22 亲验）**：
    文档写"mock_torch_npu.get_soc_version 返回 **\"Ascend910B\"**"与
    "必须返回正确**字符串**，否则启动失败"。**真源码 `utils.py:850-859` 做的是
    `220 <= soc_version <= 225` 的整数比较** ⟹ doc 35 的"字符串"措辞**过时**
    （memory `mock_910b_python_import_contracts` 已记"必须返 int 220"）。
    本校验器按**真源码**判（`soc_value` 须可 `int()`），**不迁就 doc 35 措辞**。

    Args:
        soc_value: mock 侧"读到"的 soc_version（★来自 `get_soc_version()` = 硬件接口读值）。
        actual_device_type: 真源码"实际生效"的器件类型（★来自
            `vllm_ascend.utils.get_ascend_device_type()`，可为 `AscendDeviceType` 或 str）。
        expected: mock 生产环境期望的器件类型（默认 `"A2"`，910B 基线）。
        ctx: 可选；支持 ``skip_expected``（跳过判据 3）。
        **kwargs: 容错。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    got_name = _device_type_name(actual_device_type)

    # 判据 1：读值必须落在真源码支持的区间（否则真源码直接 RuntimeError）
    want = _soc_to_device_type_by_real_rule(soc_value)
    if want is None:
        _violate(
            "CV5",
            f"CP43 soc_version 读值不受支持：soc_version={soc_value!r}"
            "（真源码 utils.py:860 会 raise RuntimeError: Can not support soc_version）",
        )

    # 判据 2：真源码实际落到的分支 == 由读值按真规则复算出的分支
    if want != got_name:
        _violate(
            "CV5",
            f"CP43/CP45 配置未生效：soc_version={soc_value!r} 按真源码规则应落 "
            f"device_type={want}，实际生效 {got_name}（分支选择与读值不一致）",
        )

    # 判据 3：与 mock 生产环境期望一致（910B ⟹ A2）
    if expected and not _ctx_get(ctx, "skip_expected"):
        if got_name != str(expected):
            _violate(
                "CV5",
                f"CP45 器件分支与 mock 生产环境不符：期望 {expected}（910B 基线），"
                f"实际生效 {got_name}（soc_version={soc_value!r}）",
            )
    return True


def cv5_build_info(device_type: Any, soc_version: str | None,
                   expected: str = _EXPECTED_DEVICE_TYPE,
                   ctx: Any = None, **kwargs: Any) -> bool:
    """CV5/CP44：校验 `_build_info.__device_type__` 的**来源与取值**自洽。

    **真源码链路**（`setup.py:153-193 gen_build_info`）：
    `SOC_VERSION`（env 或 npu-smi 探测）→ `soc_to_device[soc_version]` → 写
    `vllm_ascend/_build_info.py` 的 `__device_type__`。运行期由
    `utils.py:836-838 _init_ascend_device_type` 读回。

    **判据**：
    1. `device_type` 必须是**合法枚举名**（`A2`/`A3`/`_310P`/`A5`）——
       真源码 `utils.py:842` 做 `AscendDeviceType[device_type]`，非法名直接
       `KeyError` ⟹ 启动失败。
    2. **soc ⟹ device_type 映射自洽**：`soc_version` 给出时，按真源码
       `setup.py:179-187` 的映射规则复算，必须等于 `device_type`
       （★映射规则：`"ascend950" in soc → A5`；否则查 `soc_to_device` 表；
       表外 ⟹ 真源码 assert 失败）。
    3. `device_type` 与 mock 生产环境期望（`A2`）一致。

    ★★**真实来源（主代理亲验，2026-09-22；★修正前版 docstring 的错误主张）**：
    前版 docstring 写"`_build_info.py` **并不存在**"——**与仓库事实不符**：
    归档真源码里**有** `vllm_ascend_src/vllm_ascend/_build_info.py`（内容
    `__device_type__ = 'A2'`，45 B，即 `gen_build_info` 的产物形态）。
    实测（把 `vllm_ascend_src` 加进 `sys.path`）：真源码 `utils.py:836`
    `from vllm_ascend import _build_info` **能成功**、`__device_type__='A2'`、
    `check_ascend_device_type()` 端到端**通过**。⟹ CP44 在 mock 下**是可得输入**
    （走归档 `_build_info`），**不是**"不可得"。

    ★**两条语义必须分清（勿混）**：
    - **build 期**（`setup.py:153-193 gen_build_info`）：`SOC_VERSION` ⟹ `soc_to_device`
      表 ⟹ 写 `_build_info.py`。**表外 ⟹ `assert` 失败**（严格）。判据 2 用这条。
    - **run 期 fallback**（`utils.py:837-841`，仅当 `__device_type__` 缺失时）：
      `__soc_version__` 默认 `"ASCEND910B1"`，只判 `"310P" in sv` ⟹ 否则 `A2`
      （**宽松**，未知 soc 也落 `A2`，不 raise）。
    ⟹ 调用方须明确 `soc_version` 是**哪个语义**的值：传 `SOC_VERSION`（env/构建）
    才适用判据 2；传 fallback 的 `__soc_version__` 时应传 None 或走
    `ctx["runtime_fallback"]=True`（此时跳过判据 2，只判 1+3）。

    Args:
        device_type: `_build_info.__device_type__`（真源码读到值；None = 属性缺失）。
        soc_version: **构建期** `SOC_VERSION`（env / npu-smi 探测）；None =
            不可得（此时只判 1+3）。
        expected: mock 生产环境期望器件类型（默认 `A2`）。
        ctx: 可选；支持 ``skip_expected``（跳过判据 3）与
            ``runtime_fallback``（声明 `soc_version` 来自 run 期 fallback ⟹
            跳过判据 2，因 fallback 语义宽松、不与构建表对齐）。
        **kwargs: 容错。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    name = _device_type_name(device_type)

    # 判据 1：合法枚举名（真源码 AscendDeviceType[name] 否则 KeyError）
    if name not in _VALID_DEVICE_TYPES:
        _violate(
            "CV5",
            f"CP44 _build_info.__device_type__={device_type!r} 非法"
            f"（真源码 utils.py:842 AscendDeviceType[name] 会 KeyError；"
            f"合法值 = {sorted(_VALID_DEVICE_TYPES)}）",
        )

    # 判据 2：SOC_VERSION ⟹ device_type 映射自洽（照 setup.py:179-187 真规则）
    #   ★仅当 `soc_version` 是**构建期** SOC_VERSION 时才适用；run 期 fallback 的
    #   `__soc_version__` 语义宽松（未知 soc 也落 A2，真源码不 raise）⟹
    #   调用方须用 `ctx["runtime_fallback"]=True` 声明，否则会误报。
    if soc_version and not _ctx_get(ctx, "runtime_fallback"):
        want = _soc_to_device_type_by_setup_rule(str(soc_version))
        if want is None:
            _violate(
                "CV5",
                f"CP44 SOC_VERSION={soc_version!r} 不在 setup.py:179-187 的映射表内"
                "（真源码 gen_build_info 的 assert 会失败）",
            )
        elif want != name:
            _violate(
                "CV5",
                f"CP44 配置未生效：SOC_VERSION={soc_version!r} 按 setup.py 规则应生成 "
                f"__device_type__={want}，实际读到 {name}",
            )

    # 判据 3：与 mock 生产环境期望一致
    if expected and not _ctx_get(ctx, "skip_expected"):
        if name != str(expected):
            _violate(
                "CV5",
                f"CP44 __device_type__={name} 与 mock 生产环境期望 {expected} 不符"
                "（910B 基线 ⟹ A2）",
            )
    return True


def cv5_kv_nz(requested: Any, effective: Any,
              model_is_mla: bool = True, use_sparse: bool = False,
              is_kv_consumer: bool | None = None,
              ctx: Any = None, **kwargs: Any) -> bool:
    """CV5/CP40：校验 `enable_kv_nz` 开关的**配置读值 ⟹ 实际生效值**一致。

    **真源码**（`ascend_config.py:269-277`）：
    ```
    self.enable_kv_nz = additional_config.get("enable_kv_nz", False)
    if self.enable_kv_nz:
        if vllm_config.model_config is None: raise RuntimeError(...)
        if not model_config.is_deepseek_mla or use_sparse: raise RuntimeError(...)
        if kv_transfer_config is None or not is_kv_consumer: raise NotImplementedError(...)
    ```
    ⟹ 真源码是 **"请求 True 但前置不满足则 raise"** 的语义，**不是静默降级为 False**。

    **判据**：
    1. `requested` 必须是 bool 化的 `False`/`True`（真默认 `False`）。
    2. `requested is False` ⟹ `effective` 必须为 `False`
       （真源码不进 `if`，不赋值别处 ⟹ 生效值必 False）。★"配 False 却生效 True"
       = 配置被别处误开（真 bug）。
    3. `requested is True` ⟹ **前置条件必须成立**：`model_is_mla and not use_sparse`
       且 `is_kv_consumer is True`；否则真源码会在 `__init__` 里 **raise**
       （`RuntimeError` / `NotImplementedError`）——此时"配置请求 True 而进程没炸"
       = 该 raise 被绕过（真 bug：配置应显式失败而非静默跑下去）。
    4. ★**`requested is True` 且前置全满足 ⟹ `effective` 必须为 `True`**
       （真源码 `:269` `self.enable_kv_nz = additional_config.get(...)` 是**直接赋值**，
       前置满足时不进任何 raise 分支 ⟹ 生效值必等于配置值）。
       ★★**补此判据的原因（2026-09-22 实测的原实现漏洞）**：原实现只判 2/3，
       `cv5_kv_nz(True, False, model_is_mla=True, is_kv_consumer=True)` **静默通过**
       —— 而这正是 CV5 要抓的头号形态"**配置读值 True 但实际未生效**"
       （doc 29 SR18 "报配置未生效：配 X 实际走 Y"）。缺判据 4 ⟹ 该形态**永远抓不到**。

    ★为什么这条属 CV5 而非 CV3/CV4：它判的是"**配置开关与前置条件对分支的支配**"
    （doc 35 §0.1.2 CV5 行明确列 CP40），与传输时序/账本无关。

    Args:
        requested: `additional_config["enable_kv_nz"]`（配置读值）。
        effective: 生效值（mock 下 = 真源码 `AscendConfig.enable_kv_nz` 的属性值）。
        model_is_mla: `model_config.is_deepseek_mla`。
        use_sparse: `model_uses_sfa_sparse(...)`。
        is_kv_consumer: `kv_transfer_config.is_kv_consumer`；None = 无 kv_transfer_config。
        ctx / **kwargs: 容错。

    Raises:
        ValidationError: 任一条判据不成立。
    """
    if not _ENABLED:
        return True

    req = bool(requested)
    eff = bool(effective)

    # 判据 2：请求关 ⟹ 生效必关（反之 = 配置被别处误开）
    if not req:
        if eff:
            _violate(
                "CV5",
                "CP40 配置未生效：enable_kv_nz 配置读值 False，实际生效 True"
                "（请求关闭却生效 → 分支被别处误开）",
            )
        return True

    # 判据 3：请求开 ⟹ 前置条件必须成立（真源码会 raise，不该被绕过）
    if not model_is_mla or use_sparse:
        _violate(
            "CV5",
            f"CP40 enable_kv_nz 请求 True 但前置不满足：is_deepseek_mla={model_is_mla}、"
            f"use_sparse={use_sparse}（真源码 ascend_config.py:272 会 RuntimeError）"
            "—— 请求开的配置未被真源码拦下（raise 被绕过）",
        )
    if is_kv_consumer is not True:
        _violate(
            "CV5",
            f"CP40 enable_kv_nz 请求 True 但非 KV consumer（is_kv_consumer="
            f"{is_kv_consumer!r}）：真源码 ascend_config.py:275 会 NotImplementedError"
            "（仅 P/D 场景的 D 节点可用）",
        )

    # 判据 4：★请求开 + 前置全满足 ⟹ 生效必开（真源码 :269 是直接赋值）
    #   ★这是 CV5 的**头号形态**："配置读值 True 但实际未生效"（配置被别处吞掉）。
    #   原实现缺此判据 ⟹ 该形态静默通过（2026-09-22 实测）。
    if not eff:
        _violate(
            "CV5",
            "CP40 配置未生效：enable_kv_nz 配置读值 True 且前置条件全满足"
            "（is_deepseek_mla=True、use_sparse=False、is_kv_consumer=True），"
            "但实际生效 False（真源码 ascend_config.py:269 直接赋值 ⟹ 应生效 True；"
            "配置在读值与落点之间被吞掉）",
        )
    return True


# --- CV5 内部工具 ---

_VALID_DEVICE_TYPES = frozenset({"A2", "A3", "_310P", "A5"})

# setup.py:155-176 的 soc_to_device 表（★与真源码 `gen_build_info` 逐项一致）
_SOC_TO_DEVICE: dict[str, str] = _DISCOVERED_SOC_TABLE or {
    "910b": "A2", "910c": "A3", "310p": "_310P",
    "ascend910b1": "A2", "ascend910b2": "A2", "ascend910b2c": "A2",
    "ascend910b3": "A2", "ascend910b4": "A2", "ascend910b4-1": "A2",
    "ascend910_9391": "A3", "ascend910_9381": "A3", "ascend910_9372": "A3",
    "ascend910_9392": "A3", "ascend910_9382": "A3", "ascend910_9362": "A3",
    "ascend910_9363": "A3",
    "ascend310p1": "_310P", "ascend310p3": "_310P", "ascend310p5": "_310P",
    "ascend310p7": "_310P", "ascend310p3vir01": "_310P",
    "ascend310p3vir02": "_310P", "ascend310p3vir04": "_310P",
    "ascend310p3vir08": "_310P",
}


def _device_type_name(value: Any) -> str:
    """把器件类型归一成**名字字符串**（兼容 Enum / str / 带 `.name` 的对象）。"""
    if value is None:
        return ""
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)


def _soc_to_device_type_by_setup_rule(soc_version: str) -> str | None:
    """按**真源码 `setup.py:179-187` 的规则**复算 SOC_VERSION ⟹ `__device_type__`。

    规则（逐字对齐）：`"ascend950" in soc_version → "A5"`；否则查 `soc_to_device` 表；
    表外 ⟹ ``None``（真源码 assert 失败）。
    """
    sv = str(soc_version)
    if "ascend950" in sv:
        return "A5"
    return _SOC_TO_DEVICE.get(sv)

# ============================================================
# CV4b：地址段错位 / 越界（CP55 的**真判据**）★阶段 8（I4）
# ============================================================
#
# ★★**为什么必须新增这个校验器**（写清，防"又一个没人读的孤儿函数"）：
#
# CP55「静默数据错位」（doc 35 §8c.4）注入 = "`swap_blocks_batch` 把**某个块的目标
# 地址**故意错位 1 个块"。原本期望 CV1/CV2 抓到它 —— **实测不成立**（三处硬证据）：
#
#   1. `p4_ops.on_swap_blocks_batch` **拿不到 ctx**（签名 `(src_ptrs, dst_ptrs, sizes, direction)`）
#      ⟹ CV1 判据 3（长度精确匹配）无 `block_len` 可比 ⟹ 静默跳过
#   2. `p4_ops.cv1_batch` / `cv2_identity` 是 **no-op 恒真**（`p4_ops.py:72/77`）
#      ⟹ C(host) `.so` 接管路径下 `_C_ascend` op 走的是假 .so，**根本不经过**
#      hardening/contract 的校验链
#   3. CV2 的强判据需 `stride` + 层基址反解 `block_id`；而 **CP55 错的恰是块号、
#      不是层号** ⟹ CV2 的"层号必须一致"判据**结构性无法**抓到块号错位
#
# ⟹ CP55 判据必须落在**地址本身**上：目标地址必须落在"已注册的合法地址段 ∪
#   该段的合法块网格"内。这是**独立于 CV1/CV2 的新判据**，且**真的能**抓到错位。
#
# **判据（三级，信息越全越强）**：
#   1. **越界**（弱但决定性）：目标地址不在任何已注册段的 `[base, base+size)` 内
#      ⟹ 违例（写到了别人的内存里）
#   2. **对齐**（中）：地址与该段基址之差必须能被 `stride` 整除
#      （真源码 `:694 addr = base + block_id * block_stride` ⟹ 非对齐即无对应块号）
#      ★`stride` 未声明 ⟹ 跳过（不猜不误报）
#   3. **块号合法**（中）：反解出的 `block_id` 必须 `< 该段注册的块数`
#      （真源码 `num_blocks` 由 `size // stride` 定；越界块号 = 踩相邻段）
#
# ★为什么这是**真契约**而非"给 mock 编的判据"：三条全部来自真源码
#   `mooncake_hybrid_connector.py:692-696` 的地址算式 + `:401-403` 的逐层注册表，
#   以及 `torch_binding.cpp:132-137` 对 `swap_blocks_batch` 地址数组的 TORCH_CHECK 语义。


def cv4_addressing(dst_blocks: Sequence[Any], src_blocks: Sequence[Any] | None = None,
                   ctx: Any = None, **kwargs: Any) -> bool:
    """CV4b：校验**目标地址是否落在合法块网格**内（CP55 静默错位的真判据）。

    ★真契约（`mooncake_hybrid_connector.py:692-696`）::

        dst = dst_layer_base_addr + remote_block_id[0] * block_stride
        # 合法地址集合 = { base + k * stride | 0 <= k < num_blocks }
        # num_blocks = 该段注册字节数 // stride

    Args:
        dst_blocks: 目标块（裸地址 int / (layer,id) 元组；元组形态无地址 ⟹ 跳过）。
        src_blocks: 源块（仅用于诊断文本；判据不依赖）。
        ctx: 上下文，需含其一：
            - ``dst_layer_base_addrs`` / ``src_layer_base_addrs``：段基址列表
            - ``block_stride_per_layer`` / ``block_stride``：每块跨距
            - ``region_sizes``（可选）：各段注册字节数（判据 3 用）
        **kwargs: 容错。

    Returns:
        True（全部合法）。

    Raises:
        ValidationError: 目标地址越界 / 非块边界 / 块号越界。
    """
    if not _ENABLED:
        return True

    dst = _normalize_blocks(dst_blocks)
    if not dst:
        return True

    bases = _ctx_get(ctx, "dst_layer_base_addrs") or _ctx_get(ctx, "src_layer_base_addrs")
    if not bases:
        return True  # 无段信息 ⟹ 判断不了，**不猜不误报**

    # 各段长度（判据 3 用；缺省 = 该段无上界信息 ⟹ 只判判据 1/2）
    region_sizes = _ctx_get(ctx, "region_sizes") or []
    strides = _ctx_get(ctx, "block_stride_per_layer")
    global_stride = _ctx_get(ctx, "block_stride")

    def _stride_of(i: int) -> int | None:
        if strides is not None:
            try:
                v = strides[int(i)]
            except (IndexError, KeyError, TypeError):
                v = None
            if v is not None:
                return int(v)
        return int(global_stride) if global_stride is not None else None

    def _size_of(i: int) -> int | None:
        try:
            v = region_sizes[int(i)]
        except (IndexError, KeyError, TypeError):
            return None
        return int(v) if v is not None else None

    # 升序层索引（与 `_cv2_check_by_address` 同口径："最大 base <= addr"命中段）
    order = sorted(range(len(bases)), key=lambda i: int(bases[i]))

    for idx, entry in enumerate(dst):
        if not isinstance(entry, int):
            continue  # 元组身份形态：无地址可判（不误报）
        addr = int(entry)
        # 命中"最大 base <= addr"的段（与 `_cv2_check_by_address` 同口径）
        hit: int | None = None
        for i in order:
            base = int(bases[i])
            if base <= addr:
                hit = i
            else:
                break

        # ★★**信息充分性闸门（2026-09-22 实测修正 —— 防假阳性）**：
        #   CV4b 的**全部**判据都以"该段已声明 stride（⟹ 块网格已知）"为前提。
        #   未声明 stride 时，"地址超出段长/低于段基址"**不构成越界证据**——
        #   该段可能只是被 mock **少声明了容量**（阶段 5 已固化此语义：
        #   `test_s5_7_unresolvable_address_skips_not_raises` 明确要求"信息不足
        #   ⟹ 跳过而非 raise"）。故：
        #     - hit 为 None（低于所有段基址）且**无段声明 stride** ⟹ 跳过
        #     - 段已声明 stride ⟹ 判据 1/2/3 全部启用（此时块网格是可信真值）
        #   ★CV2 的强判据用完全相同的闸门（`_stride_of` 返回 None ⟹ 跳过）。
        if hit is None:
            # 低于所有段基址：仅在**至少一段声明了 stride**时才算越界证据
            if not any(_stride_of(i) for i in range(len(bases))):
                continue  # 信息不足 ⟹ 不猜（不误报）
            _violate("CV4b", f"第 {idx} 条目标地址 0x{addr:x} 低于所有段基址"
                             f"（段基址最小 0x{min(int(b) for b in bases):x}）→ 越界写")

        st = _stride_of(hit)
        if st is None or st <= 0:
            continue  # 该段未声明 stride ⟹ 块网格未知 ⟹ 跳过（不猜不误报）

        size = _size_of(hit)
        delta = addr - int(bases[hit])

        # 判据 1：越界 —— addr 必须落在本段 [base, base+size) 内
        if size is not None and delta >= size:
            _violate("CV4b", f"第 {idx} 条目标地址 0x{addr:x} 超出第 {hit} 段"
                             f"（段长 {size}，偏移 {delta}）→ 越界写（踩相邻段）")
        # 判据 2：块边界对齐 —— delta 必须能被 stride 整除
        if delta % st != 0:
            _violate("CV4b", f"第 {idx} 条目标地址 0x{addr:x} 非块边界："
                             f"段 {hit} 基址 0x{int(bases[hit]):x} 偏移 {delta} "
                             f"不能被 stride {st} 整除 → 无对应块号（静默错位 CP55）")
        # 判据 3：块号在段内
        blk = delta // st
        if size is not None:
            max_blk = (size + st - 1) // st  # 该段可容纳的块数（向上取整）
            if blk >= max_blk:
                _violate("CV4b", f"第 {idx} 条块号 {blk} 超出段 {hit} 可容纳块数 "
                                 f"{max_blk}（地址 0x{addr:x}）→ 踩相邻段")
    return True


# ============================================================
# CV6：异常恢复一致性（CP51~CP57 注入 ⟹ 恢复后状态必须自洽）★阶段 8（H7）
# ============================================================
#
# ★★**这个校验器回答什么问题**（doc 29 SR21 + doc 35 §8d）：
#
#   注入故障 ⟹ **上层 vllm 的恢复代码**（retry / reconnect / degrade / 重分配）
#   自己跑（mock **不替它决定**，§8c.1 契约 4）。恢复"成功"的判据**不是**
#   "没抛异常"，而是 —— **恢复后，各层账本重新自洽**：
#
#   | 故障 | 恢复后必须成立的账本等式 |
#   |---|---|
#   | CP51/CP53 传输失败 | 失败笔数 + 成功笔数 == 尝试笔数（无"凭空消失"的传输） |
#   | CP57 池耗尽 | 已建句柄 == 已释句柄 + 活跃句柄（无泄漏、无负活跃） |
#   | CP52 HCCL 超时 | create - destroy == balance（组账本自洽） |
#   | CP46-48 OOM | 已记账字节 == 各次**成功**分配之和（失败的不得入账） |
#
# ★为什么需要它（防"恢复代码把账搅乱却没人发现"）：
# 若 vllm 的恢复代码在重试时**重复记账**或**漏记释放**，业务**照样跑通**
# （现象级正确），但账本已经不自洽 ⟹ 批量运行时资源缓慢泄漏。
# CV6 把"恢复"从"没报错"提升到"账本可配平"。
#
# ★判据来源（**行为级**，非"拿 mock 验 mock"）：账本等式两边都取自 mock 的
# **独立记账**（`p4_ops.read_ledger` / `FakeEvent._live` / `HcclGroupLedger` /
# `memory_watermark`），校验器只做**配平核算**，不构造任何数字。


def _count_p4_by_kind(events: Sequence[dict[str, Any]], op: str) -> int:
    return sum(1 for e in events if e.get("op") == op)


def cv6_recovery(snapshot: Any = None, ctx: Any = None, **kwargs: Any) -> bool:
    """CV6：校验**异常注入并恢复之后**各层账本是否重新自洽。

    Args:
        snapshot: 恢复后状态快照（dict）。支持键：
            - ``attempted_transfers`` / ``failed_transfers``：传输尝试与失败计数
              （真源码语义：`ret < 0` 即失败，`mooncake_hybrid_connector.py:706-712`）
            - ``pool_created`` / ``pool_released`` / ``pool_live``：句柄三段计数
              （CP57；真语义 `torch.npu.Event` 建/析配平）
            - ``hccl_create`` / ``hccl_destroy`` / ``hccl_balance``：HCCL 组三段
              （CP52；真语义 `sleep_mem_optimized.py:52/60-64`）
            - ``alloc_succeeded_bytes`` / ``alloc_booked_bytes``：内存分配（CP46-48）
            - ``injected_faults`` / ``p4_events``：诊断用（不参与判据）
        ctx: 可选上下文，可含 ``after_recovery=True``（缺省即视为恢复后检查）。
        **kwargs: 容错。

    Returns:
        True（全部账本自洽）。

    Raises:
        ValidationError: 任一账本不自洽（= 恢复代码把账搅乱）。
    """
    if not _ENABLED:
        return True
    if not snapshot:
        return True  # 无快照 ⟹ 无判据（不猜）

    snap = snapshot if isinstance(snapshot, dict) else {}

    # --- 判据 1：传输（CP51/CP53 恢复后）---
    attempted = snap.get("attempted_transfers")
    failed = snap.get("failed_transfers")
    succeeded = snap.get("succeeded_transfers")
    if failed is not None and attempted is not None:
        if int(failed) > int(attempted):
            _violate("CV6", f"失败传输({failed}) > 尝试传输({attempted})：恢复代码重复计数")
        if succeeded is not None and int(succeeded) + int(failed) != int(attempted):
            _violate("CV6", f"传输账不平：成功({succeeded}) + 失败({failed}) "
                             f"!= 尝试({attempted})（有传输凭空消失或重复）")

    # --- 判据 2：句柄池（CP57 恢复后）---
    created = snap.get("pool_created")
    released = snap.get("pool_released")
    live = snap.get("pool_live")
    if created is not None and live is not None:
        created, live = int(created), int(live)
        if created < live:
            _violate("CV6", f"已建句柄({created}) < 活跃({live})：创建计数丢失（CP57 恢复期）")
        if released is not None and int(released) + live != created:
            _violate("CV6", f"句柄账不平：释放({released}) + 活跃({live}) "
                             f"!= 创建({created})（泄漏或负释放）")

    # --- 判据 3：HCCL 组（CP52 恢复后）---
    hc = snap.get("hccl_create")
    hd = snap.get("hccl_destroy")
    hb = snap.get("hccl_balance")
    if hc is not None and hb is not None:
        hc, hb = int(hc), int(hb)
        if hd is not None and int(hd) > hc:
            _violate("CV6", f"HCCL destroy({hd}) > create({hc})：超销毁（CP52 恢复期）")
        if hd is not None and hc - int(hd) != hb:
            _violate("CV6", f"HCCL 组账不平：create({hc}) - destroy({hd}) "
                             f"!= balance({hb})（恢复后未复原）")

    # --- 判据 4：内存（CP46-48 恢复后）---
    booked = snap.get("alloc_booked_bytes")
    ok_bytes = snap.get("alloc_succeeded_bytes")
    if booked is not None and ok_bytes is not None:
        if int(booked) != int(ok_bytes):
            _violate("CV6", f"内存账不平：已记账({booked}) != 成功分配之和({ok_bytes})"
                             "（失败的分配被误入账 → 水位虚高，CP46-48 恢复期）")

    return True


def cv6_snapshot_from_mocks(engine: Any = None) -> dict[str, Any]:
    """从 mock 各层**独立记账**采集 CV6 快照（供测试/诊断用）。

    ★为什么放在校验器模块：采集逻辑要**独立于被测对象**（不读 vllm 的状态），
    只读 mock 的记账面 —— 否则又会变成"拿 mock 验 mock"。

    Args:
        engine: ``MockTransferEngine`` 实例（可选）；给则采传输三段计数。

    Returns:
        可直接喂给 :func:`cv6_recovery` 的 dict（只含**采集到的**键）。
    """
    snap: dict[str, Any] = {}

    if engine is not None:
        try:
            log = engine.transfer_log()
            snap["attempted_transfers"] = len(log)
            # 失败笔数由 `_fault_*` 计数（★真源码语义：`ret<0` 即失败）
            snap["failed_transfers"] = int(getattr(engine, "_fault_injected_count", 0))
            # ★成功笔数取引擎的**独立真实计数器**（`_success_count`，在确实
            #   返 0 时自增）—— **不从 attempted-failed 反推**，否则该等式会变成
            #   **恒真的同义反复**（验证代理 2026-09-22 指出）。两者独立记账，
            #   故"成功 + 失败 == 尝试"是**可证伪**的真判据。
            #   老引擎无该属性 ⟹ 回退反推（保诊断可用，但不作为强判据）。
            if hasattr(engine, "_success_count"):
                snap["succeeded_transfers"] = int(engine._success_count)
            else:
                snap["succeeded_transfers"] = (
                    snap["attempted_transfers"] - snap["failed_transfers"]
                )
        except Exception:  # noqa: BLE001
            pass

    try:
        from . import spi

        _rt = spi.get("runtime_pool")
        if _rt is not None:
            snap["pool_live"] = len(_rt.FakeEvent._live) + len(_rt.FakeStream._live)
    except Exception:  # noqa: BLE001
        pass

    try:
        from . import spi

        _ledger_mod = spi.get("comm_ledger")
        led = _ledger_mod.get_ledger().snapshot() if _ledger_mod is not None else {}
        cnt = led.get("counts", {})
        snap["hccl_create"] = int(cnt.get("create", 0))
        snap["hccl_destroy"] = int(cnt.get("destroy", 0))
        snap["hccl_balance"] = int(led.get("balance", 0))
    except Exception:  # noqa: BLE001
        pass

    return snap


# ============================================================
# CV7：KV 传输后的**格式 / 结构 / 布局**强校验（★主人 2026-09-23 要求）
# ============================================================
#
# **需求依据**：`docs/29` SR18 CV1 = "数据搬移时源与目标的**身份/布局/内容**一致"。
# CV1-内容（P0-1）只覆盖了"内容"；**"布局"**这一半此前无强判据 —— 本校验器补上。
#
# **主人原话（2026-09-23）**："传输后，是否正确。比如 P 传输给 D 后，D 拿到的 KV
# 格式，结构等等是否正确？做好数据的校验" + "**这里是强校验**" + "mock 一定要做好
# 校验，否则生产出问题就晚了"。
#
# ★★**与既有校验器的根本差别 —— 这是本校验器的立身之本**：
# 既有校验器（CV1-内容 / CV4b / CV3）一律遵循**信息充分性闸门**："拿不到就跳过，
# 不猜不误报"（防假阳性）。**本校验器反过来：拿不到结构信息 ⟹ 直接 FAIL**。
# 理由（主人明确要求）：**恰好"验不到"的地方，正是最可能出问题的地方**；
# 强校验下"验不了但算过"是不可接受的静默风险。
#
# ★★**判据来源 = "P 声明的结构" vs "D 实际收到的结构"**（主人 2026-09-23 确认）：
#
# | 侧 | 结构信息 | 真源码锚点（亲验） |
# |---|---|---|
# | **P 声明** | `MooncakeAgentMetadata.block_lens` / `block_size` / `num_blocks` / `kv_caches_base_addr` | `mooncake_hybrid_connector.py:82-89`（定义）+ `:1716`（`block_lens=self.block_len_per_addr` 发出） |
# | **D 实际** | 逐张量 `dtype` / `shape` / `stride(0)` / 元素大小 / 层名 | `mooncake_hybrid_connector.py:1626` `register_kv_caches(kv_caches)` **入参即张量字典**（探针 #160 实证：167 张量 / 6 组 / num_blocks=42293） |
#
# ★★★**"P 声明"在 D 侧的真源码处境（2026-09-24 亲验，决定本校验器的形态）**：
# D 侧 `_get_remote_metadata:985-992` 收到 P 的 `agent_meta`（`MooncakeAgentMetadata`，
# **里面带着 `block_lens`/`block_size`/`num_blocks`**）后，
# ```python
# self.kv_caches_base_addr[engine_id][port] = agent_meta.kv_caches_base_addr
# self.remote_te_port[engine_id][port] = agent_meta.te_rpc_port
# # ⟹ agent_meta.block_lens / block_size / num_blocks **被丢弃**
# ```
# ⟹ 真源码**在 D 侧根本没有"P 声明 vs D 实际"这个比对动作**（这正是 CV7 要补的洞），
# 且 **D 进程里结构声明物理上缺失**。
#
# ⟹ **主人 2026-09-24 裁定：建跨进程声明通道（真 P-vs-D 强校验）**，实装于
# `tests/_struct_registrar.py`：**只读代理**换 worker 的 `self.decoder`
# （真源码 `self.decoder.decode` **全文件仅 `:985` 一处使用**，亲验 grep），
# `decode` 原样委托真 decoder + **顺带**把 `agent_meta` 登为
# `source="remote-channel"` ⟹ 补上缺依据。
#
# ★★**来源必须区分（否则出假 PASS）**：`_STRUCT_DECLARATION["source"]`：
#   - `"local-self"`：本端 `register_kv_caches` 自登。**P 进程里就是 P 声明**；
#     但 **D 进程里是 D 自己那份** ⟹ 拿它比对 D 实际 = 同源自洽，**不是** P-vs-D。
#   - `"remote-channel"`：从真控制面通道登的**对端声明真值** ⟹ 真 P-vs-D。
# ⟹ `cv7_structure(..., local_is_receiver=True)`（接收侧）**要求 `remote-channel`**，
#    否则 FAIL（强校验：**验不到 = 不通过**，**禁拿本端冒充对端**）。
#
# ★★**要抓的头号失效模式 = `zip()` 静默截断**（真源码 `:686-688` / `:810-812`）：
# ```python
# for k, (src_base, dst_base) in enumerate(
#         zip(local_kv_caches_base_addrs, remote_kv_caches_base_addrs)):  # ← 长度不等静默截断
#     block_stride = self.block_stride_per_addr[k]   # ← 用**本端** stride 算对端地址
# ```
# 两个致命点（真源码**当前均无校验**）：
# ① **张量数不等**：`zip` 只配 `min(len)` 对，**多余张量静默不传、无任何报错**；
# ② **stride/block_len 不一致**：D 用**自己的** stride 去算 **P 段**的地址 ⟹
#    若两侧 stride 不同，地址全错，而真源码只 `assert num_local<=num_remote`（`:762`）。
# ⟹ 本校验器**强校验**这两点：数量相等 + 逐张量 stride/block_len 一致。
#
# **为什么不进 `_VALIDATORS`**（同 CV1-内容）：`contract.on_transfer` 的入参是
# **地址表**（全 int），**不含 dtype/shape/stride/层号** ⟹ 结构信息进不来。
# 故做成 `contract` **独立可选挂点**，由**引擎侧**（`fake_engine`）在
# **传输发生现场**（两侧信息都齐时）调用。

# 结构快照：由 `register_kv_caches` 入口探针采集（逐张量几何）。
# ★键 = 进程内自证用的"本地结构"；跨进程比对靠 `block_lens`（P 经 metadata 送）。
_STRUCT_SNAPSHOT: dict[str, Any] = {}

# 对端（P）**声明**的结构，供 CV7 比对（来源：`MooncakeAgentMetadata`，见
# `mooncake_hybrid_connector.py:1710-1719` 构造 + `:666 _get_remote_metadata` 接收）。
#
# ★★**来源标记（2026-09-24 主人裁定"建跨进程声明通道"后新增）**：
# 真源码 D 侧在 `_get_remote_metadata:985-992` 收到 P 的 `agent_meta` 后**只取
# `kv_caches_base_addr`/`te_rpc_port`，把 `block_lens`/`block_size`/`num_blocks`
# 丢弃** ⟹ 真源码**没有** P 声明 vs D 实际的比对，D 进程中结构声明**物理上缺失**。
#
# 故声明有**两个来源**，必须区分（否则会拿"本端声明"冒充"对端声明" ⟹ 假 PASS）：
#   - `"local-self"`：本端 `register_kv_caches` 登的**本端即将发出的声明**
#     （P 进程里 = P 声明；D 进程里 = D 自己那份，**不是** P 的）
#   - `"remote-channel"`：从**真控制面通道**（`_get_remote_metadata` 收到的
#     `agent_meta`）登的**对端声明真值** —— 只有它才是真 P-vs-D
_STRUCT_DECLARATION: dict[str, Any] = {}
# ★★按 session 分桶（2026-09-24 对抗审查 #4 修）：真源码
#   `kv_caches_base_addr[engine_id][handshake_port]` 是**两级 dict**
#   （`:990-992`，支持多对端并存）；单全局 dict 会让后握手的 P **覆盖**
#   前一个 ⟹ 多 P/多 D 拓扑下拿错声明比对（假 PASS / 假 FAIL 都可能）。
#   分桶键 = `session_id`（真源码传输引擎接口只有 session_id 关联对端）。
_STRUCT_DECLARATION_BY_SESSION: dict[str, dict[str, Any]] = {}
_DECL_DEFAULT_SESSION = "__default__"


def _decl_bucket(session_id: Any) -> str:
    """把 `session_id` 归一到分桶键（`None`/空 ⟹ 默认桶）。"""
    if session_id is None:
        return _DECL_DEFAULT_SESSION
    key = str(session_id)
    return key if key else _DECL_DEFAULT_SESSION


def record_remote_declaration(*, block_size: Any = None, num_blocks: Any = None,
                              block_lens: Any = None, strides: Any = None,
                              dtypes: Any = None, dtypes_by_name: Any = None,
                              engine_id: Any = None, source: str = "local-self",
                              session_id: Any = None) -> None:
    """登记**对端声明的** KV 结构（CV7 的 `remote` 侧）。

    ★两种来源（见 `_STRUCT_DECLARATION` 上方说明）：
    - `source="local-self"`（默认）：本端 `register_kv_caches` 登的**本端声明**。
      ★诚实标注：在 **D 进程里这不等于 P 声明** ⟹ 只能做"本端自洽"校验；
      在 **P 进程里**它**就是** P 声明（P 即将发给 D 的那份）。
    - `source="remote-channel"`：从真控制面（`_get_remote_metadata` 的
      `agent_meta`）登的**对端声明真值** ⟹ **这才是真跨进程 P-vs-D 比对**。

    ★★**`dtypes` 的诚实口径（2026-09-24 对抗审查 #2）**：真源码
    `MooncakeAgentMetadata`（`:82-89`）**无 dtype 字段** ⟹ 经**跨进程通道**
    登的声明**物理不含 dtype**（调用方应留 `None`）。此时 CV7 会按强校验口径
    报"声明侧未携带 dtype ⟹ 格式正确性无法证明"（**验不到 = 不通过**），
    而不是静默放过。

    ★★**按 `session_id` 分桶（2026-09-24 对抗审查 #4）**：真源码
    `kv_caches_base_addr[engine_id][handshake_port]` 是**两级 dict**
    （`:990-992`），支持多对端并存；单全局 dict 会让后握手的 P **覆盖**前一个
    ⟹ 多 P/多 D 拓扑下拿错声明比对。故按 session 分桶，互不覆盖。

    Args:
        block_size / num_blocks / block_lens / strides / engine_id: 声明内容
            （字段名对齐真源码 `MooncakeAgentMetadata`）。
        dtypes: 逐张量 dtype 声明（**按位置**口径）。★真源码**不携带** ⟹
            通道登记时应留 `None`。★保留仅为向后兼容；`cv7_structure` 现在
            **优先**用 `dtypes_by_name` 比对（见下）。
        dtypes_by_name: **按层名**的 dtype 映射（`{layer_name: dtype}`）。
            ★★2026-09-29（任务 #194，主人裁定「dtype 校验必须保留，改成按层名
            对齐」）：位置口径在**一侧层集合变化**时整体错位（实测 D 的 MTP 层
            插在索引 126 ⟹ 从该处起与 P 错开一位 ⟹ **假阳性**）。按名字对齐
            后：MTP 层只在本端 ⟹ 不在交集 ⟹ 不误报；**同名层 dtype 真不同**
            仍精确报出是哪一层。
        source: 来源标记，见上。`cv7_structure` 会按它决定判据强度。
        session_id: 传输会话标识（= 对端维度）。`None` 走默认桶。
    """
    decl: dict[str, Any] = {
        "block_size": block_size,
        "num_blocks": num_blocks,
        "block_lens": list(block_lens) if block_lens is not None else None,
        "strides": list(strides) if strides is not None else None,
        "dtypes": list(dtypes) if dtypes is not None else None,
        "dtypes_by_name": (dict(dtypes_by_name)
                           if dtypes_by_name is not None else None),
        "engine_id": engine_id,
        "source": source,
    }
    # 同步维护单全局视图（向后兼容 + 默认桶口径单一真源）
    _STRUCT_DECLARATION.clear()
    _STRUCT_DECLARATION.update(decl)
    _STRUCT_DECLARATION_BY_SESSION[_decl_bucket(session_id)] = decl


def get_remote_declaration(session_id: Any = None) -> dict[str, Any]:
    """取对端声明快照（副本）。按 `session_id` 分桶读（无则回退默认桶）。"""
    import copy as _copy

    decl = _STRUCT_DECLARATION_BY_SESSION.get(_decl_bucket(session_id))
    if decl is None:
        decl = _STRUCT_DECLARATION
    return _copy.deepcopy(decl)


def reset_remote_declaration(session_id: Any = None) -> None:
    """清空对端声明（测试隔离用）。

    Args:
        session_id: 指定则只清该桶；`None` 清**全部**桶（测试隔离默认口径）。
    """
    if session_id is None:
        _STRUCT_DECLARATION.clear()
        _STRUCT_DECLARATION_BY_SESSION.clear()
    else:
        _STRUCT_DECLARATION_BY_SESSION.pop(_decl_bucket(session_id), None)


def remote_declaration_is_from_channel(session_id: Any = None) -> bool:
    """指定 session 的"对端声明"是否来自**真跨进程通道**（而非本端自登）。

    ★**为什么必须判**（主人 2026-09-24 裁定后）：只有
    `source=="remote-channel"` 的声明才是**真的 P 声明**；`local-self` 在
    D 进程里是 **D 自己那份**。若不加区分地把 `local-self` 当 P 声明比对，
    就是**拿本端冒充对端** ⟹ 与"拿 mock 验 mock"同性质的**假 PASS**
    （`feedback mock_910b_mock_tests_must_span_real_contract`）。

    Returns:
        True 表示声明来自真控制面通道（可做真 P-vs-D 判据）。
    """
    return get_remote_declaration(session_id).get("source") == "remote-channel"


def record_local_structure(n_layers: Any = None, tensors: Any = None, *,
                           block_size: Any = None, num_blocks: Any = None,
                           block_lens: Any = None, strides: Any = None,
                           dtypes: Any = None, dtypes_by_name: Any = None,
                           engine_id: Any = None, kv_role: Any = None,
                           mtp_layer_count: Any = None) -> None:
    """登记**本端实际**的 KV 结构快照（由 `register_kv_caches` 入口探针调用）。

    ★为什么需要显式登记：结构信息**不在** `on_transfer` 的入参里（同 CV1-内容），
    只能由能在 `register_kv_caches` 拿到的代码（探针 / `fake_engine`）**主动登记**。

    Args:
        n_layers: 张量数（真源码 = `len(kv_caches)`；探针实测 167）。
            ★**不参与跨侧互比**（与 addr group 数不同口径）—— 见 `cv7_structure`
            维度① 的口径修正说明。
        tensors: 逐张量几何列表 ``[{"name","dtype","shape","stride0",...}, ...]``。
        block_size: 块大小（真：32）。
        num_blocks: 块总数（真：42293）。
        block_lens: 逐组块长（真源码 `self.block_len_per_addr`；
            ★DSV4 走 `use_compress` 分支 ⟹ 基数 = **KV group 数**，非张量数）。
        strides: 逐组字节跨距（真源码 `block_stride_per_addr`）。
        dtypes: 逐张量 dtype（本端实际，张量自带属性）—— 供"格式"校验。
            ★**按位置**口径（向后兼容保留）；`cv7_structure` 现在**优先**用
            `dtypes_by_name`（按逻辑身份比对，见下）。
        dtypes_by_name: **按层名**的 dtype 映射（2026-09-29，任务 #194）——
            `{layer_name: dtype}`，供 CV7 按**逻辑身份**比对 dtype。★为什么：
            位置口径在一侧层集合变化时**整体错位**（实测 D 的 MTP 层
            `mtp.0.self_attn.swa_cache` 插在索引 126 ⟹ 从该处起与 P 错开一位
            ⟹ **假阳性**）。按名字对齐：MTP 层只在本端 ⟹ 不在交集 ⟹ 不误报；
            同名层 dtype 真不同 ⟹ 精确报出是哪一层。
        engine_id: 引擎标识（多实例/多 TP worker 时区分）。
        kv_role: ★**真源码角色** `self.kv_role`（`mooncake_hybrid_connector.py:1532`
            = `kv_transfer_config.kv_role`）—— `kv_producer`=P 发送侧 /
            `kv_consumer`=D 接收侧。CV7 的接收侧判据**优先**用它（角色是进程级
            稳定的），而非传输方法名（`read`/`write` 是方向，真部署恒 `read`）。
        mtp_layer_count: ★**本端 MTP 层数**（2026-09-29，任务 #194 MTP 豁免用）。
            真源码 = `vllm_config.speculative_config` 存在时的
            `hf_config.num_nextn_predict_layers`（DSV4 真值 = 1；无投机 = 0/None）。
            ★**为什么需要**：真源码 `mooncake_hybrid_connector.py:796-800` 只在
            **P 侧**且 **P 自己开了投机**时才把 `end_layer_index += 1`（多传 MTP
            层）；而生产 137 的 **P 侧不配投机**（4 个 prefill rank 全无
            `--speculative-config`）⟹ 那段**不执行** ⟹ P 传 43 组、D 本地 44 组
            （多 1 个 MTP 层）⟹ 真源码 `zip` **静默截断**最后 1 组。这是**真源码
            的真实行为**（非 mock 缺陷）⟹ CV7 据此豁免"接收侧尾部多出的 MTP 层"。
    """
    _STRUCT_SNAPSHOT["strides"] = list(strides) if strides is not None else None
    _STRUCT_SNAPSHOT["dtypes"] = list(dtypes) if dtypes is not None else None
    _STRUCT_SNAPSHOT["dtypes_by_name"] = (dict(dtypes_by_name)
                                          if dtypes_by_name is not None else None)
    _STRUCT_SNAPSHOT["n_layers"] = n_layers
    _STRUCT_SNAPSHOT["tensors"] = list(tensors) if tensors is not None else None
    _STRUCT_SNAPSHOT["block_size"] = block_size
    _STRUCT_SNAPSHOT["num_blocks"] = num_blocks
    _STRUCT_SNAPSHOT["block_lens"] = list(block_lens) if block_lens is not None else None
    _STRUCT_SNAPSHOT["engine_id"] = engine_id
    _STRUCT_SNAPSHOT["kv_role"] = kv_role
    _STRUCT_SNAPSHOT["mtp_layer_count"] = mtp_layer_count


def get_local_structure() -> dict[str, Any]:
    """取本端结构快照（供校验器/测试读取；返回副本，防外部改写）。"""
    import copy as _copy

    return _copy.deepcopy(_STRUCT_SNAPSHOT)


def reset_local_structure() -> None:
    """清空结构快照（测试隔离用）。"""
    _STRUCT_SNAPSHOT.clear()


def structure_registrar_active() -> bool:
    """结构登记器是否已启用（决定 CV7 的"缺失即 FAIL"是否生效）。

    ★★**为什么需要这个门（2026-09-23 实测修正）**：主人要求"**强校验：拿不到结构
    信息就 FAIL**"，但**不是所有场景都有 KV 结构可验**——大量进程内单测
    （FI-L1/L3、CV 各校验器单测）根本**不走** `register_kv_caches`，也没有真实
    KV 张量。若对这些场景也"缺失即 FAIL"，会把 39 个无关单测全打挂（**这是
    实测踩到的**，非推测）。

    ⟹ 精确口径（既守主人要求、又不误伤）：
    - **登记器已装**（真部署 `MOCK_VALIDATE=1` 会装；或测试显式装）
      ⟹ **缺失即 FAIL**（主人要的强校验，作用于**有 KV 结构的场景**）
    - **登记器未装**（无 KV 结构的单测）⟹ CV7 **不介入**（没有结构，谈不上校验）
    """
    import os as _os

    if _os.environ.get("MOCK_STRUCT_STRICT", "0") == "1":
        return True
    if _STRUCT_SNAPSHOT or _STRUCT_DECLARATION:
        return True
    return False


def cv7_structure(remote: Any = None, local: Any = None,
                  *, strict: bool = True, local_is_receiver: bool = False,
                  cur_group_count: int | None = None) -> bool:
    """CV7：校验 **D 实际收到的 KV 结构 == P 声明的结构**（★强校验）。

    **校验五个维度**（逐项，任一不符即 FAIL）：

    0. **声明来源**（★主人 2026-09-24 裁定"建跨进程通道"后新增）：
       `local_is_receiver=True` 时，`remote["source"]` 必须是 `"remote-channel"`
       —— 只有经**真控制面通道**（`_get_remote_metadata` 收到的 `agent_meta`）
       登的声明才是**真 P 声明**；本端自登（`local-self`）在接收侧是 D 自己那
       份 ⟹ 强校验口径下**缺真 P 声明 = FAIL**（不拿本端冒充对端）。
    1. **张量数量**：`len(local.tensors) == len(remote.block_lens)`
       —— ★抓 `zip()` 静默截断（真源码 `:686`/`:810` 无校验）。
    2. **块大小**：`local.block_size == remote.block_size`
    3. **块数**：`local.num_blocks == remote.num_blocks`
    4. **逐张量块长**：`local.block_lens[i] == remote.block_lens[i]`（逐元素）
       —— 抓"两侧布局不同但块数相同"这一类静默错位。
    5. **逐张量 stride**：`local.strides[i] == remote.strides[i]`（两侧都声明时）。

    ★★**与既有校验器相反的信息充分性口径（主人明确要求）**：
    - `strict=True`（**默认**）：**信息缺失 ⟹ FAIL**。任一必需字段为 `None`
      ⟹ 报"结构信息缺失，无法证明正确"（**不放过**）。
    - `strict=False`：退回旧口径（缺失即跳过），仅供兼容/排查用。

    ★★**净新增（循环F③ #438）PP-aware：`cur_group_count`** —— 本次传输
    **实际配对组数**（=`len(src_list)`）。PP 分段拓扑下（P 侧 PP>1，每 worker
    只持有自己层段）D 对每个 P PP worker **独立传输该段层**（真源码
    `_transfer_kv_cache_all_groups` per-session + `pp_layer_indices` 滤段层
    `mooncake_connector.py:820-830`）⟹ 维度① 必须用**段内组数**而非 D 全量
    去比单段声明（否则 `D 全量 177 vs 单段 36` 恒不等 = 假阳性，实测 328 次）。
    - `cur_group_count` 提供 ⟹ **仅是 PP 分段豁免的输入**（`_pp_segment_exempt`：
      已知 PP 拓扑 + `cur` 与较小侧段声明一致 ⟹ 豁免维度① 的"全量 vs 单段"假
      阳性，见维度① 正文；**不替换** `n_local` —— 替换会把非 PP 的部分传输
      （增量/流式 `len(src_list) < 全量`）误当分段而假阳性，本阶段已踩过）。
      维度④ 在同判据下降级为「段内组数一致」+ 记账（逐元素需段层映射，mock
      拿不到 ⟹ 诚实降级，不冒称逐元素强校验）。
    - `cur_group_count=None`（缺省）⟹ 全部**原行为**（非 PP / 手工调用零变化）。

    Args:
        remote: P 声明的结构（dict：`block_size`/`num_blocks`/`block_lens`/
            `kv_caches_base_addr` 等；**真源码 metadata 的字段名**）。
        local: D 实际的结构（dict，同 `record_local_structure` 的形状）。
            默认从 `_STRUCT_SNAPSHOT` 取。
        strict: 强校验开关（默认 True = 信息缺失即 FAIL）。
        local_is_receiver: 本端是否为**接收侧**（D）。为 True 时启用维度 0
            （要求 `remote["source"]=="remote-channel"`）。★判据：调用点若在
            **接收进程**（D）则为 True；P 侧发起传输时若也想自检，可传 False
            （P 登的 `local-self` **就是** P 声明）。
        cur_group_count: 本次传输实际配对组数（PP-aware，见上；`None`=非 PP）。

    Returns:
        True（结构一致）。

    Raises:
        ValidationError: 结构不一致 **或** 结构信息缺失（strict 下）。
    """
    if not _ENABLED:
        return True

    # ★无 KV 结构的场景（登记器未装）⟹ CV7 不介入：没有结构可校验，
    #   谈不上"缺失"（否则会把大量无关单测打挂 —— 实测修正）。
    #   ★一旦登记器装上（真部署 / 显式测试）⟹ "缺失即 FAIL" 生效（主人要的强校验）。
    if not structure_registrar_active():
        return True

    # 默认取本端快照（调用方常只传 remote）
    if local is None:
        local = _STRUCT_SNAPSHOT
    if remote is None or local is None:
        if strict:
            _violate("CV7-结构", "结构校验信息缺失：remote/local 为空，"
                                 "**无法证明 D 侧 KV 格式结构正确**（强校验口径："
                                 "缺失即 FAIL，不做静默放行）")
        return True

    # ★★来源判据（主人 2026-09-24 裁定"建跨进程声明通道"后新增）：
    #   只有 `source=="remote-channel"` 的声明才是**真 P 声明**。
    #   `local-self`（本端自登）在**接收侧**（D 进程）里是 **D 自己那份**
    #   ⟹ 拿它比对 D 实际 = **本端自洽**，**不是** P-vs-D。
    #   ★强校验口径下，**D 侧缺真 P 声明 ⟹ FAIL**（主人要的"验不到=不通过"）：
    #     宁可显式报"P 声明未经通道到达"，也不能拿本端声明冒充对端（假 PASS）。
    #   ★P 侧调本函数时 `local-self` **就是** P 声明（P 即将发给 D 的那份）
    #     ⟹ 由 `local_is_receiver` 区分：接收侧才要求 remote-channel。
    decl_source = remote.get("source")
    if strict and local_is_receiver and decl_source != "remote-channel":
        _violate("CV7-结构",
                 f"接收侧没有拿到**经跨进程通道**的对端声明（当前 source="
                 f"{decl_source!r}）。真源码 `_get_remote_metadata:991-992` 收到 P 的 "
                 "`agent_meta` 后**丢弃了 `block_lens`/`block_size`/`num_blocks`** ⟹ "
                 "**真 P-vs-D 结构比对缺依据**。强校验口径："
                 "**验不到 = 不通过**（不拿本端声明冒充对端 —— 那是假 PASS）")

    # ---- 维度 1：**addr group 数量**（★抓 zip 静默截断）----
    #
    # ★★★口径修正（2026-09-24 对抗审查 #1 亲验后修，**BLOCKER**）：
    #   初版拿 `local.n_layers`（=`len(kv_caches)`=**张量数**，真 DSV4=167）
    #   去比 `len(remote.block_lens)`（**addr group 数**，真 DSV4=6）⟹ **基数错配**，
    #   在真几何下**对完全正确的传输报 FAIL**（主代理已用真 `MockTransferEngine`
    #   复现：`D 实际 167 个 vs P 声明 6 个`）。
    #
    #   ★**真源码事实**（`mooncake_hybrid_connector.py:1676-1704`，亲验）：
    #   真源码 `zip(local_kv_caches_base_addrs, remote_kv_caches_base_addrs)`
    #   （`:686`/`:810`）配对的双方**都是 addr group 列表**，其基数 =
    #   `len(self.block_len_per_addr)`；而 DSV4 走 `use_compress` 分支
    #   （`:1570` `use_compress = hasattr(hf_config,"compress_ratios")`；
    #   `:1537-1541` `use_hybrid` 亦为真）⟹ `block_len_per_addr` 是
    #   `for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors: append(...)`
    #   ⟹ **按 KV group append**，**不是**按张量。
    #   ⟹ CV7 的"数量"判据必须比 **`len(local.block_lens)` vs
    #   `len(remote.block_lens)`**（两侧同为 group 数），`n_layers` **不参与互比**
    #   （它只作为本端采集事实记录在报告里，用于定位）。
    l_lens = local.get("block_lens")
    r_lens = remote.get("block_lens")
    # ★★循环F③（#436）：判据入口统一扁平（采集源头已扁平，此处为**防御**——
    #   旧 sidecar/第三方仍传嵌套 `[层][cache]` ⟹ 一律扁平后再比，避免粒度误报）。
    l_lens = _flatten_block_lens(l_lens)
    r_lens = _flatten_block_lens(r_lens)
    n_local = len(l_lens) if isinstance(l_lens, (list, tuple)) else None
    n_remote = len(r_lens) if isinstance(r_lens, (list, tuple)) else None
    # ★★循环F③（#438）PP-aware：`n_local` 保持 = **本端全量组数**（不替换）。
    #   PP 分段拓扑下 D 对每个 P worker **独立传输该段的层**（真源码 per-session
    #   + `pp_layer_indices` 滤段层 `mooncake_connector.py:820-830`）⟹ 维度① 的
    #   主判据 `n_local vs n_remote` 在 PP 下**必然不等**（D 全量 vs 单段声明）⟹
    #   靠 `cur_group_count`（本次传输**段内实际配对组数**）做**分阶段豁免**
    #   （`_pp_segment_exempt`，见下），而**非**把 `n_local` 替换成传输组数 ——
    #   替换会把非 PP 的部分传输（增量/流式 `len(src_list)` 可以 < 全量）误当
    #   PP 分段而误判（本阶段初版 `min(cur, n_local)` 即此缺陷，5 个 CV7 单测挂）。
    #   缺省 `cur_group_count`（手工调用/非 PP）⟹ 无豁免，回落到原强判，零变化。
    if cur_group_count is not None and n_local is None and strict:
        # 防御：提供了传输组数但本端全量缺失 ⟹ 组数判据无从比对 ⟹ 照原口径 FAIL
        _violate("CV7-结构",
                 "无法比对 addr group 数量：本端 block_lens 缺失（提供"
                 " cur_group_count 但仍无本端全量）")
    # ★MTP 豁免结果（维度 1 判定，维度 4 复用 —— 同一现象，同一豁免口径）。
    #   必须在维度 1 **之前**初始化：维度 4 在"两侧长度都拿到"之外的分支也会引用它。
    mtp_exempt = False
    # ★本端 MTP 层数（豁免判据 + 入口心跳共用；维度 1 之前提取，供两处使用）。
    _mtp_n_raw = local.get("mtp_layer_count")
    try:
        _mtp_n_i = int(_mtp_n_raw) if _mtp_n_raw is not None else 0
    except (TypeError, ValueError):
        _mtp_n_i = 0
    # ★入口心跳（2026-10-15，任务 #357；解决对抗审查 S1）：本端**确开了投机**
    #   （`mtp_layer_count>0`）⟹ 落一行 `mtp_entry`（**无论组数是否相等**），
    #   使 E2E 能区分三种情形：
    #     (a) 有 `mtp_exempt` 行 ⟹ 豁免路径**真被走到**（P/D 组数差==MTP 层数）；
    #     (b) 只有 `mtp_entry` 行、无豁免行 ⟹ **进入了 dim① 但组数恰相等**（无尾部
    #         MTP 组 ⟹ 无豁免 —— 这是有效覆盖，非"没走到"）；
    #     (c) 两行皆无 ⟹ **本负载未触发投机**（真正的 NA）。
    #   ★只在 `_mtp_n_i>0` 时落 ⟹ 不投机负载零噪声。未设 env ⟹ 零行为。
    if _mtp_n_i > 0:
        note_mtp_entry(_mtp_n_i)
    if n_local is None or n_remote is None:
        if strict:
            _violate("CV7-结构",
                     f"无法比对 addr group 数量：本端 block_lens={n_local} / "
                     f"声明 block_lens={n_remote}（缺失即 FAIL —— 数量对不上正是 "
                     "zip() 静默截断的入口）")
    elif int(n_local) != int(n_remote):
        # ★★MTP 语义豁免（2026-09-29，任务 #194；主人选「方向 B」）：
        #
        #   真源码 `mooncake_hybrid_connector.py:796-800` **只在 P 侧**且 **P 自己
        #   开了投机**时把 `end_layer_index += 1`（多传 1 个 MTP 层）；
        #   而生产 137 的 **P 侧不配投机**（实测 4 个 prefill rank 全无
        #   `--speculative-config`）⟹ 条件为假 ⟹ P 只传 43 组；D 开了 MTP ⟹
        #   本地 44 组 ⟹ 真源码 `zip` **静默截断**最后 1 组（MTP 层）。
        #
        #   ⟹ 这是**真源码的真实行为**，不是 mock 缺陷 ⟹ CV7 应豁免
        #   "接收侧尾部多出的 MTP 层组"，否则真跑 MTP 时这条噪声会**淹没真正的
        #   错位告警**（memory `mock_910b_mock_tests_must_span_real_contract`
        #   「假阳性比跳过更坏」）。
        #
        #   ★★**豁免边界必须极窄**（否则会放过真错位）—— 四条**全部**满足才豁免：
        #     ① `local_is_receiver`（只有接收侧 D 才可能"多出 MTP 层"）
        #     ② `mtp_layer_count` 已登记且 > 0（本端确实开了投机）
        #     ③ **方向**必须是 D > P（P 比 D 多 ⟹ 绝不是 MTP，照 FAIL）
        #     ④ 差值**恰好** == `mtp_layer_count`（差得比 MTP 层数多/少 ⟹ 有别的
        #        错位混在里面，照 FAIL —— 不因为"MTP 场景"就放宽其余差异）
        mtp_n_i = _mtp_n_i  # 复用维度① 入口已提取值（心跳亦已落）
        diff = int(n_local) - int(n_remote)
        mtp_exempt = (
            bool(local_is_receiver)
            and mtp_n_i > 0
            and diff > 0
            and diff == mtp_n_i
        )
        pp_exempt = _pp_segment_exempt(cur_group_count, n_local, n_remote)
        # ★★循环F③（#438）：PP 分段下维度① 用**段内实际配对组数**比单段声明
        #   （真机同几何下 balanced：本次 `src=36/dst=36/length=36` == PP3 段
        #   声明 36）⟹ 记一笔 PP 分段观察（**非违例**）。
        #   豁免边界（`_pp_segment_exempt` 内）：
        #   - 必须已知 PP 拓扑（`MOCK_PP_SIZE>=2`，两侧进程都继承）⟹ 非 PP
        #     零豁免（保持原强判，防"非 PP 真丢失"被掩盖）；
        #   - `cur == 较小侧组数` 且存在跨段尺寸差 ⟹ 段内自洽才放行；
        #   - `cur != 声明`（段传少了/多传了）⟹ **不豁免**，照 FAIL。
        if pp_exempt:
            note_pp_segment(int(cur_group_count), int(n_remote), int(n_local))
        # ★双向附加门：D 是否真开了投机，**交叉核对** `remote` 侧是否也观察到
        #   MTP（本端 `mtp_layer_count` 是唯一权威来源，此处仅作日志记录用途，
        #   不参与判定 —— 真源码 P 侧不感知 D 的 MTP）。
        elif mtp_exempt:
            # 豁免：把两侧组数**按 P 的声明长度**截齐后，**其余维度仍逐项强校验**
            #   （维度②③④⑤ 照跑）⟹ 真正的错位不会被这条豁免放过。
            _note_mtp_exempt(n_local, n_remote, mtp_n_i)  # type: ignore[name-defined]
        else:
            _violate("CV7-结构",
                     f"★KV addr group 数量不一致：D 实际 {n_local} 组 vs P 声明 "
                     f"{n_remote} 组（采集张量数 "
                     f"n_layers={local.get('n_layers')}，其中全量 n_local 与组数"
                     "**不同口径**，不参与互比）。真源码用 "
                     "`zip(local_kv_caches_base_addrs, remote_kv_caches_base_addrs)` "
                     "逐组配对（`:686`/`:810`），**长度不等时静默截断** ⟹ 多出的组"
                     "**不传输且不报错**（真源码对此**无任何校验**）—— 这正是"
                     "'生产出问题就晚了'的静默错位"
                     f"（★已排除 MTP 豁免：接收侧={local_is_receiver} / "
                     f"MTP 层数={mtp_n_i} / 差值={diff}，其中本次传输组数="
                     f"{'未提供' if cur_group_count is None else cur_group_count}，"
                     f"PP 分段豁免={pp_exempt}）")

    # ---- 维度 2：块大小 ----
    #
    # ★★循环F③（#438）信息充分性闸门（同 CV4b/CV2/维度⑤ 原则）：
    #   plain/V1 侧（`KVCacheSendingThread`/`KVCacheRecvingThread` 系裸
    #   `threading.Thread`，`mooncake_connector.py:245/409`）真源码在该路径
    #   **只传 per-tensor `block_len_per_addr`、不携带标量 `block_size`** ⟹
    #   `_register` 的 `getattr(self,"block_size",None)`=None（`#163` 已记录
    #   "store 连接器未必有 block_size"）⟹ 旧的「本端缺失即 FAIL」在 plain/V1
    #   上**每条传输都假阳性**（实测 48 条 `无法比对 block_size：本端=None /
    #   声明=128`，打崩请求）。
    #   处置 = **本端缺失（结构性不可采集）⟹ 记账 `_note_unreachable_dimension`
    #   （非违例、非静默 PASS —— 计入 `get_unreachable_dimensions()` 可查）；
    #   ``对端声明缺失 → FAIL 仍保留``（声明不完整正是 CV7 要补的洞：D 无法
    #   核对 P 的块大小）。两值都在时逐值比对照旧。
    lb_size = local.get("block_size")
    rb_size = remote.get("block_size")
    if lb_size is None and rb_size is None:
        _note_unreachable_dimension(
            "block_size_both_missing",
            "两侧均无 block_size（plain/V1 KV 传输线程结构性不携带标量 block_size），信息不足跳过")
    elif lb_size is None:
        _note_unreachable_dimension(
            "block_size_local_missing",
            f"本端 plain/V1 路径结构性无标量 block_size（声明={rb_size}），信息不足跳过")
    elif rb_size is None:
        if strict:
            _violate("CV7-结构",
                     f"无法比对 block_size：本端={lb_size} / 声明=None（缺失即 FAIL —— D 无法核对 P 的块大小）")
    elif int(lb_size) != int(rb_size):
        _violate("CV7-结构",
                 f"KV block_size 不一致：D 实际 {lb_size} vs P 声明 {rb_size}"
                 "（块大小决定 stride 计算，不一致则地址全错）")

    # ---- 维度 3：块总数（★2026-09-29 判据修正，任务 #194）----
    #
    # ★★**为什么不再要求两侧相等**（一手核实，非推测）：
    #
    # `num_blocks` 是**各引擎自己算出的 KV 池容量**，公式在
    # `vllm_src/vllm/v1/core/kv_cache_utils.py:1236`：
    #     `num_blocks = available_memory // total_num_bytes_per_block`
    #     `total_num_bytes_per_block = Σ(每层 storage_block_size × 584B)`
    #     `storage_block_size = block_size // max(1, compress_ratio)`
    # ⟹ 它依赖 **① 可用显存（`gpu_memory_utilization`）② 层数 ③ 各层
    #   `compress_ratio`** —— P/D 是**两个独立引擎**，这三项任一不同则
    #   `num_blocks` 就不同 ⟹ **理论期望值本身就是"动态变化"的，不是恒等量**。
    #
    # 本次实测（容器内，`/tmp/{p_f,d_probe}.log`）：两侧
    #   `Available KV cache memory` **都是 32.00 GiB**（相同！），而
    #   `num_blocks` = P **42293** / D **40454**（差 4.55%）—— 唯一变量是
    #   **层数**（D 开 MTP 多 1 层）。偏离 >1/43 的原因：MTP 层
    #   `compress_ratios[43]=0` 经真源码 `deepseek_v4/attention.py:179`
    #   `max(1, ratio)` ⟹ **dense（存满 32 token）**，而主层 43 层里 41 层是
    #   压缩层（ratio 4/128）⟹ 1 个 dense 层 ≈ 2.2 个"平均主层"。
    #   **机制完全自洽，不是缺陷**。
    #
    # ★**关键**：对端 `num_blocks` 在真源码里**从未被读取使用**——
    #   全文件仅 5 处（`:1631` 本端赋值 / `:1632` **仅打日志** /
    #   `:1646`·`:1665` 本端算块长 / `:1715` 发出去），而接收侧
    #   `:985-992` **只提取 `engine_id`/`kv_caches_base_addr`/`te_rpc_port`**，
    #   `num_blocks` 被丢弃；传输用的是"本次实际块 ID 列表"
    #   （`:806`/`:900` `len(local_block_ids)`），**不依赖池容量**。
    #   ⟹ 两侧不等**不影响任何传输行为**。
    #
    # ★**"块号越界"的职责已由 `cv4_addressing` 承担**（`0 <= k < num_blocks`，
    #   用**本端** num_blocks 判地址是否落块网格内）⟹ 本维度**不再重复**该职责，
    #   只保留"各自必须合法"（存在且为正整数）。
    #
    # ★旧判据 `int(lb_n) != int(rb_n) → 违例` 是**过强**的（把"两个独立引擎容量
    #   恰好相等"当成结构契约）—— 且它在**非 MTP 场景**下也会误报（只要 P/D 的
    #   `gpu_memory_utilization` 或层数不同）。
    lb_n = local.get("num_blocks")
    rb_n = remote.get("num_blocks")
    if lb_n is None or rb_n is None:
        # ★★循环F③（#438）信息充分性闸门（同 dim-2 block_size / CV4b / 维度⑤）：
        #   本端缺失（plain/V1 收发线程**结构性**不携带 `kv_cache_config`，实测
        #   cv7e_ppfix2 `本端=None / 声明=9892`，92 条）⟹ 记账跳过（不能证明≠
        #   可证伪，不臆造）；**声明缺失仍 FAIL**（P 声明不完整 = CV7 要补的洞）。
        #   两侧都有 ⟹ 落原判据（各自合法 + 不等记账）。
        if lb_n is None and rb_n is None:
            _note_unreachable_dimension(
                "num_blocks_both_missing",
                "两侧均无 num_blocks（plain/V1 KV 传输线程结构性不携带），信息不足跳过")
        elif lb_n is None:
            _note_unreachable_dimension(
                "num_blocks_local_missing",
                f"本端 plain/V1 路径结构性无 num_blocks（声明={rb_n}），信息不足跳过")
        elif rb_n is None:
            if strict:
                _violate("CV7-结构",
                         f"无法比对 num_blocks：本端={lb_n} / 声明=None（缺失即 FAIL —— D 无法核对 P 的池容量声明）")
    else:
        # 各自必须合法：正整数（0 或负数 ⟹ 池容量非法，真机会建不出引擎）
        for _side, _v in (("D 实际", lb_n), ("P 声明", rb_n)):
            try:
                _iv = int(_v)
            except (TypeError, ValueError):
                _violate("CV7-结构", f"KV num_blocks 非整数（{_side}）：{_v!r}")
                continue
            if _iv <= 0:
                _violate("CV7-结构",
                         f"KV num_blocks 非法（{_side}）：{_iv}（须为正整数）")
        # ★两侧**不要求相等**（见上）；不等是合法的引擎差异 ⟹ 仅记账供覆盖度统计。
        try:
            if int(lb_n) != int(rb_n):
                _note_num_blocks_diff(int(lb_n), int(rb_n))  # type: ignore[name-defined]
        except (TypeError, ValueError):
            pass

    # ---- 维度 4：逐张量块长（布局对齐）----
    # ★★循环F③（#436）：same flatten as dim-1（r_lens 已在维度 1 入口扁平）。
    l_lens = _flatten_block_lens(local.get("block_lens"))
    if l_lens is None or r_lens is None:
        if strict:
            _violate("CV7-结构",
                     f"无法比对逐张量 block_lens：本端={l_lens} / 声明={r_lens}"
                     "（缺失即 FAIL —— 逐张量布局是'结构正确'的核心）")
    else:
        l_lens = list(l_lens)
        r_lens = list(r_lens)
        # ★★循环F③（#438）PP-aware 降级分支：当本次传输**只覆盖对端段层**（PP
        #   分段：`cur_group_count < n_local`）时，D 全量 block_lens 与单段声明
        #   **逐元素不可比**（需段层映射，而 mock 的传输引擎只有地址表、拿不到
        #   段层归属）⟹ 降级为「段内组数一致」（已由维度① per-session 保证）+
        #   记账（诚实标注"逐元素需段映射，PP 分段下降级"，**不冒称逐元素强校验**）。
        #   维度④b（dtype 按层名交集）不受影响 ✓ / 维度②③⑤ 不受影响 ✓。
        _pp_exempt_here = _pp_segment_exempt(cur_group_count, n_local, n_remote)
        if _pp_exempt_here:
            # ★★循环F③（#438，ppfix3 实测定因）：**不能用 `cur_group_count`
            # 做段内一致性判据** —— `len(src_list)` 是"层×每层 cache×连续块段"
            # 的**地址条目数**（真源码 :908-938），与 block_lens 组数不同口径
            # （实测 cur=72 vs 声明 36 ⟹ 必然不等 ⟹ 64 条假 FAIL）。PP 分段下
            # 段内组数层无法核对 ⟹ **只记账**（信息不足降级，同 dim-1 收敛）；
            # `_pp_segment_exempt` 已保证声明为正（None/0 由 dim-1 栏下）。
            note_pp_segment(int(cur_group_count), len(r_lens), int(n_local))
        elif len(l_lens) != len(r_lens) and not mtp_exempt:
            # ★**MTP 豁免复用**（2026-09-29，任务 #194）：维度 4 是**同一现象**
            #   （D 尾部多出 MTP 层组）在"逐元素"层面的再现 ⟹ **必须与维度 1
            #   同口径豁免**，否则维度 1 放行、维度 4 照样报（实测踩到：正例
            #   `44 vs 43` 在维度 4 报 `45 vs 43` 而被拒）。
            #   ★豁免后**仍逐元素严格比对前 `len(r_lens)` 项**（P 声明长度）——
            #     即"真源码 `zip` 实际会配对到的那部分"；多出的尾部组**不比对**
            #     （真源码也确实不传它们）⟹ 真正的错位仍会被抓到。
            _violate("CV7-结构",
                     f"逐张量 block_lens 长度不一致：本端 {len(l_lens)} vs 声明 "
                     f"{len(r_lens)}（同维度 1，zip 静默截断）")
        if not _pp_exempt_here:
            # ★逐元素比对：对齐真源码 `zip` 的配对范围（MTP 豁免下按 P 声明长度截齐）。
            #   ★**为什么截齐而非跳过**：多出的尾部 MTP 组本就不参与传输（真源码
            #   `zip` 截断）⟹ 对它们比对无意义；但**前 `len(r_lens)` 项必须逐项相等**
            #   —— 那才是真源码实际会配对、会用来算地址的部分。
            _n_cmp = len(r_lens)  # r_lens 已被 `len(l_lens) != len(r_lens)` 分支拦过
            if not mtp_exempt:
                _n_cmp = min(len(l_lens), len(r_lens))
            for i in range(_n_cmp):
                a, b = l_lens[i], r_lens[i]
                if int(a) != int(b):
                    _violate("CV7-结构",
                             f"逐张量 block_len 不一致 @ 第 {i} 个张量："
                             f"D 实际 {a} vs P 声明 {b}（★布局错位：两侧该张量的"
                             "块长不同，而真源码用本端 stride/block_len 算对端地址 "
                             "`:689-690` ⟹ 地址错，且真源码无此校验）")

    # ---- 维度 4b：逐张量 **dtype（格式）** —— ★主人点名的"格式"校验 ----
    #
    # ★★★为什么必须做（2026-09-24 对抗审查 #2 亲验后补，**BLOCKER**）：
    #   主人需求原话是"**P 传输给 D 后，D 拿到的 KV 格式、结构是否正确**" ——
    #   **"格式" = dtype**。初版登记器**采集了** dtype（`_struct_registrar._fmt_tensors`）
    #   但 `cv7_structure` **一次都没比对**（`inspect.getsource` ⟹ `dtype` 出现 0 次）
    #   ⟹ 真 DSV4 是 **dtype 混合**（int8 + fp16）⟹ 若 P 的 fp16 张量与 D 的 int8
    #   张量在 block_len 上巧合相等，CV7 全绿而 D 把字节按**错误 dtype** 解释 ——
    #   正是"生产出问题就晚了"那一类静默错位。
    #
    # ★★**声明侧 dtype 的真源码处境（如实记录，不静默放过）**：
    #   `MooncakeAgentMetadata`（`:82-89`）**无 dtype 字段** ⟹ P 经控制面通道发来的
    #   声明里**物理不含 dtype**。故有两种情形：
    #   (a) 声明侧**带了** dtype（如测试构造 / 未来真源码补上）⟹ **逐张量严格比对**；
    #   (b) 声明侧**未带** dtype ⟹ 强校验口径下**无法证明 D 收到的格式正确** ⟹
    #       **显式报"声明未携带 dtype，格式正确性无法证明"**（不算静默放过，
    #       也不冒称 FAIL 为"不一致"—— 诚实标注是"验不到"）。
    # ★★**比对口径 = 按层名（逻辑身份）优先，位置口径仅作兜底**
    #   （2026-09-29，任务 #194，主人裁定「dtype 校验必须保留，改成按层名对齐」）：
    #   位置口径在一侧层集合变化时**整体错位** —— 实测 MTP 开启后 D 的
    #   `mtp.0.self_attn.swa_cache` 插在索引 126，把其后所有项右移一位 ⟹
    #   从 126 起 D 与 P **整体错开** ⟹ 报出假阳性"dtype 不一致"。
    #   按名字对齐后：MTP 层只在本端 ⟹ 不在交集 ⟹ 不误报；**同名层 dtype
    #   真不同**仍精确报出是哪一层（比位置口径的报信力更强）。
    l_byname = local.get("dtypes_by_name")
    r_byname = remote.get("dtypes_by_name")
    if isinstance(l_byname, dict) and isinstance(r_byname, dict) \
            and l_byname and r_byname:
        # ★只在**两侧共有**的层名上比对（单侧独有的层 = MTP/PP 切分/复用差异，
        #   不是"格式错"，如实不报；真源码本身也不比对它们）。
        _common = sorted(set(l_byname) & set(r_byname))
        _n_only_l = len(set(l_byname) - set(r_byname))
        _n_only_r = len(set(r_byname) - set(l_byname))
        for _k in _common:
            _a, _b = l_byname[_k], r_byname[_k]
            if str(_a) != str(_b):
                _violate("CV7-结构",
                         f"★逐张量 dtype（格式）不一致 @ 层 {_k!r}："
                         f"D 实际 {_a!r} vs P 声明 {_b!r}（格式错 ⟹ D 把字节按"
                         "**错误 dtype** 解释，数值语义全错；真源码对此无校验）")
        if not _common and (strict and (l_byname or r_byname)):
            # 两侧都声明了 dtype 却**零个共有层名** ⟹ 无法比对 ⟹ 强校验口径下
            # "验不到 = 不通过"（不得因交集空就静默通过）。
            _violate("CV7-结构",
                     f"逐张量 dtype 无共有层名可比：本端 {len(l_byname)} 层 vs "
                     f"声明 {len(r_byname)} 层，交集 0 ⟹ **格式正确性无法证明**")
        # ★单侧独有层**如实记账**（不是违例：MTP 层天然只在开投机的一侧）。
        _note_dtype_name_asymmetry(_n_only_l, _n_only_r)
    else:
        # ---- 兜底：无按层名映射时退回**位置口径**（向后兼容旧调用方）----
        l_types = local.get("dtypes")
        r_types = remote.get("dtypes")
        if l_types is not None and r_types is not None:
            l_types, r_types = list(l_types), list(r_types)
            # ★**MTP 豁免复用**（2026-09-29，任务 #194）：同维度 4 —— 接收侧尾部多出
            #   MTP 层组时，长度不等是**真源码行为**（`:996` 起 zip 截断），不是格式错。
            #   ★豁免后仍按 P 声明长度 `len(r_types)` **逐项严格比对 dtype**
            #     （那才是真源码实际会配对的部分）⟹ 格式错位仍会被抓到。
            if len(l_types) == len(r_types) or mtp_exempt:
                _n = len(r_types) if mtp_exempt else len(l_types)
                for i in range(_n):
                    a, b = l_types[i], r_types[i]
                    if str(a) != str(b):
                        _violate("CV7-结构",
                                 f"★逐张量 dtype（格式）不一致 @ 第 {i} 个："
                                 f"D 实际 {a!r} vs P 声明 {b!r}（格式错 ⟹ D 把字节按"
                                 "**错误 dtype** 解释，数值语义全错；真源码对此无校验）")
            else:
                _violate("CV7-结构",
                         f"逐张量 dtype 长度不一致：本端 {len(l_types)} vs 声明 "
                         f"{len(r_types)}")
        elif strict and l_types is not None and r_types is None:
            # ★接收侧：本端有 dtype 事实、声明侧物理无该字段 ⟹ 强校验口径下"验不到"
            _violate("CV7-结构",
                     f"声明侧未携带 dtype（`MooncakeAgentMetadata:82-89` **无 dtype 字段**，"
                     f"真源码 `_get_remote_metadata:991-992` 亦未保留）⟹ **D 收到的 KV "
                     f"格式正确性无法证明**。本端已采到 {len(l_types)} 个张量的 dtype "
                     f"（如 {l_types[0]!r}）但无对端依据。强校验口径："
                     "**验不到 = 不通过**（不静默放过 —— 格式错会致字节按错误 dtype 解释）")

    # ---- 维度 5：逐张量 stride（若两侧都提供了）----
    # ★口径（2026-09-23 实测修正）：判"声明侧是否**真的**声明了 stride"必须看
    #   **值非 None**，不能看 key 是否存在 —— 真源码 metadata 序列化后字段常在、
    #   值可为 None（表示"未声明"），按 key 判会把"双方都未声明 stride"误报为
    #   "本端漏采"（初版即此错，把两条**通过路径**用例打成 FAIL）。
    # ★★覆盖度如实标注（2026-09-24 对抗审查 #5）：真 `MooncakeAgentMetadata`
    #   **无 stride 字段** ⟹ 跨进程通道路径下 `r_strides` **恒 None** ⟹
    #   **本维度在真部署下不可达**（只在同进程自洽路径生效）。不得按"代码里有
    #   这个分支"计入真部署覆盖度。
    l_strides = local.get("strides")
    r_strides = remote.get("strides")
    if l_strides is not None and r_strides is not None:
        l_strides, r_strides = list(l_strides), list(r_strides)
        # ★**MTP 豁免复用**（2026-09-29，任务 #194）：同维度 4/4b。★本维度在真部署
        #   (`remote-channel`) 下 `r_strides` **恒 None** ⟹ 实际不可达（见上注），
        #   此处仅与维度 4/4b 保持同口径以防同进程自洽路径开 MTP 时误报。
        if len(l_strides) == len(r_strides) or mtp_exempt:
            _n = len(r_strides) if mtp_exempt else len(l_strides)
            for i in range(_n):
                a, b = l_strides[i], r_strides[i]
                if int(a) != int(b):
                    _violate("CV7-结构",
                             f"逐张量 stride 不一致 @ 第 {i} 个张量："
                             f"D 实际 {a} vs P 声明 {b}（真源码 `:689` 用本端 stride "
                             "算对端地址 ⟹ 不一致则地址错）")
        else:
            _violate("CV7-结构",
                     f"逐张量 stride 长度不一致：本端 {len(l_strides)} vs 声明 "
                     f"{len(r_strides)}")
    elif strict and r_strides is not None and l_strides is None:
        # 声明侧**确实**声明了 strides 而本端没采到 ⟹ 缺失即 FAIL
        _violate("CV7-结构",
                 "本端未采到逐张量 stride，但 P 已声明 ⟹ 无法证明布局正确"
                 "（强校验口径：缺失即 FAIL）")
    elif strict and l_strides is not None and r_strides is None:
        # ★★维度⑤ **真部署不可达**的**显式记录**（2026-09-24 对抗审查 #5）：
        #   真 `MooncakeAgentMetadata`（`:82-89`）**无 stride 字段** ⟹ 经跨进程
        #   通道登的声明 `strides` **恒 None** ⟹ 本维度在**真部署**下**永不可达**
        #   （只在同进程自洽路径可达）。★此处**不报 FAIL**（不是"信息缺失导致的
        #   验不到"—— 而是**真源码物理上就不传这个字段**，与 dtype 同理；要求它
        #   等于要求真源码产生它不可能产生的字段）。但**必须显式记一笔**，使
        #   覆盖率统计**不把这个分支算作真部署生效维度**（"代码里有分支" ≠
        #   "真部署生效" —— `feedback mock_910b_mock_tests_must_span_real_contract`）。
        _note_unreachable_dimension(
            "CV7-维度⑤(逐张量 stride)",
            "真源码 `MooncakeAgentMetadata:82-89` 无 stride 字段 ⟹ 跨进程通道"
            "声明不含 stride ⟹ 本维度真部署不可达（仅同进程自洽路径可达）")

    return True


def install_structure_hook() -> None:
    """把 `cv7_structure` 注册为 `contract` 的**可选**结构校验挂点。

    ★与 `install_content_hook` 同构：结构信息**不在** `on_transfer` 的地址表里
    ⟹ 走 `contract` 独立挂点，由 `fake_engine` 在**传输现场**（两侧信息都齐时）
    调用。本函数只登记"能力已装好"。
    """
    from . import spi

    _contract = spi.get("kv_contract")
    if _contract is None:
        spi.na("kv_contract 未提供：KV 结构校验不可判定（CV7）")
        return
    fn = getattr(_contract, "install_structure_validator", None)
    if callable(fn):
        try:
            fn(cv7_structure)
        except Exception:  # noqa: BLE001
            pass


# ============================================================
# ★★ offload（CPU↔NPU）通路校验（2026-09-24 主人决策：补齐档 1/2/3）
# ============================================================
#
# 背景（主代理亲验真源码）：
#   PD 分离 + CPU offload 同时存在时，KV 有 **两条独立通路**（`multi_connector.py:297`
#   `save_kv_layer` 对子连接器**广播**，非串行多跳）：
#     - Mooncake：P→D 跨进程网络传输（已由 CV7/CV1/CV2 覆盖）
#     - SimpleCPUOffload：**本机 NPU↔CPU** 二级缓存（换入换出）
#   offload 通路的**校验钩子已接好，但此前是空桩**（`p4_ops.cv1_batch`/`cv2_identity`
#   恒返 True）⟹ **无实际校验**。主人质疑"vllm 代码在 offload 环节出 bug 时 mock
#   抓不到"——**成立**。本节补齐。
#
# ★真源码判据来源（`npu_mem_ops.py:36 build_params` + `:64 copy_blocks`）::
#
#     src_bases[i] = src_caches[i].data_ptr()          # 每段基址
#     bpb[i]       = src_caches[i].stride(0) * el      # 每块字节数
#     ptr(i, blk)  = src_bases[i] + blk * bpb[i]       # 传给 swap_blocks_batch 的指针
#     sizes        = bpb 广播到 (num_sub_tensors × n)
#
#   ⟹ 合法指针集合 = { base[i] + k * bpb[i] | 0 <= k < num_blocks }（逐段）。
#   ⟹ 判据 = 每个指针必落在某段的块网格上（块边界 + 块号在界内）。

# 段几何登记（按 (side, direction) 分槽；side = "src"/"dst"）
_OFFLOAD_SEGMENTS: dict[str, list[dict[str, Any]]] = {}


def record_offload_segments(side: str, segments: list[dict[str, Any]]) -> None:
    """登记 offload 某侧的段几何（供 `cv4_batch_addressing` 判据用）。

    Args:
        side: ``"src"`` 或 ``"dst"``（`swap_blocks_batch` 的源/目标侧）。
        segments: 每段 ``{"base": int, "bpb": int, "num_blocks": int, "name": str}``。

    ★为什么按 side 分槽：`build_params` 分别生成 `src_bases` / `dst_bases`
    （`npu_mem_ops.py:51-55`）⟹ 0=H2D 时 src=cpu/dst=npu，1=D2H 时相反，
    **两侧基址表不同**，必须分开登记。
    """
    _OFFLOAD_SEGMENTS[str(side)] = [dict(s) for s in segments]


def get_offload_segments(side: str | None = None) -> Any:
    """读回 offload 段几何（`side=None` ⟹ 返回全部两个槽）。"""
    if side is None:
        return {k: [dict(s) for s in v] for k, v in _OFFLOAD_SEGMENTS.items()}
    return [dict(s) for s in _OFFLOAD_SEGMENTS.get(str(side), [])]


def reset_offload_segments() -> None:
    _OFFLOAD_SEGMENTS.clear()


def cv4_batch_addressing(src_ptrs: Any, dst_ptrs: Any, sizes: Any,
                         direction: Any = None, **kwargs: Any) -> bool:
    """CV4c：offload 通路（`swap_blocks_batch`）**指针是否落在块网格**内。

    ★为什么单列（不复用 `cv4_addressing`）：入参形态不同 —— offload 传的是
    **扁平化裸指针数组**（`(num_sub_tensors × n)`），而 `cv4_addressing` 的接口是
    `(layer, block_id)` 元组形态（Mooncake 那条路）。

    ★信息充分性闸门：任一侧未登记段几何 ⟹ **跳过**（不猜不误报 —— 与 CV4b/CV2
    同原则）。强校验口径下单列 `offload_strict` 才报"验不到"。

    Args:
        src_ptrs / dst_ptrs: 指针（int / int64 tensor / list）。
        sizes: 每笔拷贝字节数（= 所属段的 bpb；用于快速定位段）。
        direction: 0=H2D / 1=D2H（仅用于诊断文本）。

    Returns:
        True（全部合法 或 信息不足跳过）。

    Raises:
        ValidationError: 指针非块边界 / 块号越界。
    """
    if not _ENABLED:
        return True

    src_list = _as_int_list(src_ptrs)
    dst_list = _as_int_list(dst_ptrs)
    if not src_list or not dst_list:
        return True

    # 两侧段几何：按 direction 选槽（真源码 0=H2D / 1=D2H）
    src_segs, dst_segs = _offload_slots_for_direction(direction)
    if not src_segs and not dst_segs:
        return True  # 信息不足 ⟹ 跳过

    dir_name = {0: "H2D", 1: "D2H", 2: "D2D"}.get(
        int(direction) if isinstance(direction, (int, float)) else -1, str(direction))

    for label, ptrs, segs in (("src", src_list, src_segs), ("dst", dst_list, dst_segs)):
        if not segs:
            continue
        for idx, p in enumerate(ptrs):
            hit = _locate_offload_block(int(p), segs)
            if hit is None:
                _violate("CV4c-offload-地址",
                         f"offload {label} 指针 #{idx}（direction={dir_name}）"
                         f"0x{int(p):x} 未落在任何已登记段的**块网格**上"
                         "（非块边界 或 块号越界）— 真源码 `copy_blocks` 的指针应为 "
                         "`base + block_id*bpb` ⟹ 落网格外表示地址算错")
    return True


def _locate_offload_block(ptr: int, segs: list[dict[str, Any]]) -> tuple[int, int] | None:
    """把裸指针反解到 ``(段索引, 块号)``；落网格外（**遍历全部段后仍无命中**）返回 None。

    ★★2026-09-24 验证代理抓到的**假阳性**修正（主代理亲验复现）：

    初版用"**第一个**满足整除的段，且块号越界即 `return None`" —— 在真源码
    **多段紧邻布局**下误报：`worker.py:212-223` 里 `seg[idx]` 起始 =
    `raw + idx*seg_stride_bytes`，当 `seg_stride_bytes == num_blocks*seg_page_size_bytes`
    （无 padding）时，**段 1 的 base 恰 = 段 0 的 base + num_blocks*bpb** ⟹
    段 0 先命中整除但 `blk == num_blocks` 越界 ⟹ 初版**立即 return None** ⟹
    **段 1 块 0 的合法指针被误判违规**（假阳性 ⟹ 打断 offload 链路）。

    ★修正口径（对齐仓内成熟实现 `cv4_addressing:1491` "**最大 base <= ptr**"）：
      **遍历全部段**，取"base <= ptr 且 `(ptr-base)%bpb==0` 且 `0<=blk<num_blocks`"
      的段；**仅当所有段都排查完仍无命中**才返回 None。
    """
    best: tuple[int, int] | None = None
    best_base = -1
    for i, s in enumerate(segs):
        base = int(s.get("base", 0))
        bpb = int(s.get("bpb", 0) or 0)
        nb = int(s.get("num_blocks", 0) or 0)
        if bpb <= 0 or nb <= 0:
            continue
        if base > ptr:
            continue
        off = ptr - base
        if off % bpb != 0:
            continue
        blk = off // bpb
        if not (0 <= blk < nb):
            continue
        # 命中：取"最大 base <= ptr"者（与 `cv4_addressing` 同口径，处理嵌套/紧邻段）
        if base > best_base:
            best_base = base
            best = (i, blk)
    return best


def _as_int_list(x: Any) -> list[int]:
    """把 tensor/ndarray/list 统一成 int list（失败返回空）。"""
    if x is None:
        return []
    try:
        if hasattr(x, "tolist"):
            return [int(v) for v in x.tolist()]
    except Exception:  # noqa: BLE001
        pass
    try:
        return [int(v) for v in list(x)]
    except (TypeError, ValueError):
        return []


def install_offload_hook() -> None:
    """把 offload 校验器接到 `p4_ops` 的**空桩**上（替换 `cv1_batch`/`cv2_identity`）。

    ★为什么不改 `p4_ops` 自身：`p4_ops` 的钩子注释写明"阶段 5 填实；当前为
    no-op"⟹ 本函数即"填实"，且**保持 p4_ops 为纯记账 + 委托**（校验器实现集中在
    `hardening`，与 CV1-CV7 一致）。
    """
    from . import spi

    _p4 = spi.get("offload_hook")
    if _p4 is None:
        # 真机上 offload 决策内部无此挂点 ⟹ 换出决策校验不可判定（NA）
        spi.na("offload_hook 未提供：offload 换出决策校验不可判定（CV8）")
        return
    if getattr(_p4, "_offload_hook_installed", False):
        return

    # ★★方向传递（2026-09-24 验证代理抓到的**假阳性**修正，主代理亲验复现）：
    #   `p4_ops.on_swap_blocks_batch` 的调用顺序是
    #     `cv1_batch(src, dst, sizes, direction)`  **先**
    #     `cv2_identity(src, dst)`                **后**（`);
    #   ⟹ `cv1_batch` **收得到 direction**、`cv2_identity` **收不到**（真源码签名
    #   只有 `(srcs, dsts)`，`p4_ops.py:77`）。
    #   ★初版把 `cv2_identity` 包成 `cv4_batch_addressing(srcs, dsts, None, None)`
    #   ⟹ direction 恒 None ⟹ 走 fallback 用 **H2D 槽**（src=CPU）判 **D2H 的 NPU 指针**
    #   ⟹ **必然误报**（假阳性）。
    #   ★修法：`cv1_batch` 记录"本次方向"到模块态，`cv2_identity` 读回 —— **不改
    #   `p4_ops` 签名**（保持零改动），语义上两钩子同属一次 `on_swap_blocks_batch`。
    _dir_state: dict[str, Any] = {"last": None}

    def _cv1(srcs, dsts, sizes, direction):  # type: ignore[no-untyped-def]
        _dir_state["last"] = direction
        return cv1_offload(srcs, dsts, sizes, direction)

    def _cv2(srcs, dsts):  # type: ignore[no-untyped-def]
        return cv4_batch_addressing(srcs, dsts, None, _dir_state["last"])

    _cv1.__name__ = "cv1_batch"
    _cv2.__name__ = "cv2_identity"
    _p4.cv1_batch = _cv1  # type: ignore[assignment]
    _p4.cv2_identity = _cv2  # type: ignore[assignment]
    _p4._offload_hook_installed = True  # type: ignore[attr-defined]


def install_offload_exec_hook() -> bool:
    """把 offload 的**物理搬运执行**落盘（L5 判据源，根治缺陷 2026-10-13）。

    ## 为什么要本 hook（★根因，主代理 2026-10-13 亲验坐实）

    L5（"物理换出是否真发生"）原判据源 = `MOCK_P4_LEDGER`（p4 账本，由
    `p4_ops.on_swap_blocks_batch` 记账）。**该判据源在真部署恒 0 ⟹ 假 NA**：

    - 真容器 bootstrap 优先加载 C 产物 `libvllm_ascend_C.so`
      （`mock_bootstrap/bootstrap.py:77-90`，容器实测在场 2156776 B）；
    - 该产物的 `TORCH_LIBRARY(_C_ascend, ops)` 里 **自己也**把 `swap_blocks_batch`
      注册在 **`torch::kCPU`**（`csrc/torch_binding.cpp:2993`）⟹ **顶掉**了
      mock `ops.py` 的 CPU 记账 impl；
    - `bootstrap.py:108` 因 `_c_loaded=True` **跳过 C1**（`ops.install_all()`）
      ⟹ mock 的 `p4_ops.on_swap_blocks_batch` **从未注册** ⟹ p4 账本**恒 0**。
    - ⟹ 旧判据"F53 不适用于本 op"（`e2e_acceptance.sh:967-970`）**是错的**：
      它假设 mock 真把 CPU impl 注册上了，而 C 产物已将其顶掉。

    ## 本 hook 怎么做（结构性入口判据，非名字清单）

    包装**真源码**搬运链的**唯一执行入口**
    `vllm_ascend...simple_kv_offload.npu_mem_ops.copy_blocks`
    （`npu_mem_ops.py:71`，探针亲验证其在真部署被调：8 次
    `copy_blocks(n=61, direction=1)`）。每次调用**无条件**落盘一行 JSONL
    （`MOCK_OFFLOAD_LEDGER`，含 `direction`/`n`）⟹ L5 判据不再依赖被 C 产物
    短路的 op 记账层。

    ★为什么这是**结构性**而非"名字清单"（对齐 CLAUDE.md 硬约束 ②）：
    `copy_blocks` 是 offload 执行链上**唯一的搬运入口**（`_copy_loop` 逐 job
    调它，其内 `:99` 是唯一的 `swap_blocks_batch` 调用点）——判据挂在
    "执行链唯一入口"上，**不是**硬编码一批会被下个 vllm 版本绕过的 op/帧名。
    ★与 `install_offload_hook`（CV1c/CV4c 校验器）**互补**：那个判"搬得对不对"
    （只在违例时落盘）；本 hook 判"搬没搬"（**无条件**落盘）。

    ★★**时序约束（2026-10-13 实测）**：本函数用 `__import__` **主动加载**
    `npu_mem_ops`/`copy_backend`；这些模块 `import` 时需**假 `.so` 已载**
    （`libascend_hal.so` 等，否则 `ImportError`）⟹ **必须在本函数调用前先跑
    `mock_bootstrap.install()`**（它预载假 .so）。真部署经 `sitecustomize.py`
    在 mock bootstrap **之后**调用本函数 ⟹ 满足约束（容器实测 `-> True` 且
    `offload_ledger.jsonl` 真落 16 行）。★若在 bootstrap 前调用 ⟹ 静默降级
    （返回 False，不 raise）——与 `install_offload_decision_hook` 同口径。

    Returns:
        True = 已装上（真源码模块可 import）；False = 未装上（本机无 vllm_ascend ⟹
        静默降级，非失败——同 `install_offload_decision_hook` 口径）。
    """
    # ★★必须包**两个**模块命名空间（2026-10-13 亲验）：
    #   `copy_backend.py:15-21` 用 **from-import** 把 `copy_blocks` **值绑定**到
    #   自己的命名空间；`_copy_loop`（`:128`）调的是 `copy_backend.copy_blocks`
    #   （局部绑定）⟹ 只改 `npu_mem_ops.copy_blocks` **不会**影响执行链。
    #   ★**不会双计**：from-import 是值绑定，`copy_backend.copy_blocks` 内部调的是
    #   **原函数对象**（不产生二次命名空间查找）⟹ 两个命名空间各包一次安全。
    #   探针（`offload_exec_probe._wrap_copy_backend`）即用此法，已实证可见。
    _any = False
    for modpath in (
        # 短路径（归档 v0.23 / 部分版本）
        "vllm_ascend.simple_kv_offload.npu_mem_ops",
        "vllm_ascend.simple_kv_offload.copy_backend",
        # 长路径（容器运行时的 v0.30 归档）
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.npu_mem_ops",
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.copy_backend",
    ):
        try:
            mod = __import__(modpath, fromlist=["copy_blocks"])
        except Exception:  # noqa: BLE001 - 该路径不存在，试下一条
            continue
        if getattr(mod, "_offload_exec_hook_installed", False):
            _any = True
            continue
        orig = getattr(mod, "copy_blocks", None)
        if not callable(orig):
            continue

        def _cb(src_block_ids, dst_block_ids, params, _orig=orig):  # type: ignore[no-untyped-def]
            # ★无条件落盘（不论成败）；落盘失败绝不影响真调用。
            led = os.environ.get("MOCK_OFFLOAD_LEDGER")
            if led:
                try:
                    import json as _json
                    import time as _time

                    direction = getattr(params, "direction", None)
                    with open(led, "a", encoding="utf-8") as f:
                        f.write(_json.dumps(
                            {"op": "copy_blocks",
                             "n": len(src_block_ids),
                             "direction": direction,
                             "pid": os.getpid(),
                             "ts": _time.time()}, ensure_ascii=False) + "\n")
                except Exception:  # noqa: BLE001 - 记账失败不影响真调用
                    pass
            return _orig(src_block_ids, dst_block_ids, params)

        _cb.__name__ = "copy_blocks"
        mod.copy_blocks = _cb  # type: ignore[assignment]
        mod._offload_exec_hook_installed = True  # type: ignore[attr-defined]
        _any = True
    return _any


def cv1_offload(src_ptrs: Any, dst_ptrs: Any, sizes: Any,
                direction: Any = None, **kwargs: Any) -> bool:
    """CV1c：offload 通路（D2H/H2D）的**内容一致性**校验。

    ★与 Mooncake 的 CV1-内容（`cv1_content`）同判据、不同取字节方式：
    - Mooncake：跨进程 ⟹ 字节只能在 `fake_engine._do_move` 现场取（shm 中转）。
    - offload：**同进程**（mock 下两侧张量都是本进程内存）⟹ 可在**段登记的白名单
      对象**上按 "段 + 块号" 直接取 memoryview 比对。

    ★★安全铁律（沿用 L4 教训）：**禁止裸 `ctypes.string_at(ptr, n)`**（假地址会
    SIGSEGV 崩进程，2026-09-18 实测）。本函数**只**在登记过的段对象上切视图，
    ptr 仅作索引键（与 `fake_engine._buf_of` 同法）。

    ★方向语义（真源码 `copy_blocks`：0=H2D / 1=D2H）：
    - H2D(0)：CPU → NPU，`src_segs`=CPU 段、`dst_segs`=NPU 段。
    - D2H(1)：NPU → CPU，`src_segs`=NPU 段、`dst_segs`=CPU 段。
    ⟹ 两侧段几何（`record_offload_segments("src"/"dst")`）已按方向登记，
    本函数**只按 side 取**，不自行推断方向。

    信息充分性闸门：任一侧段未登记 / 对象不可得 ⟹ 跳过该项（不猜不误报）。

    Args:
        src_ptrs / dst_ptrs: 指针数组（int64 tensor / list）。
        sizes: 每笔字节数（= 所属段 bpb）。
        direction: 0=H2D / 1=D2H（诊断文本用）。

    Returns:
        True（内容一致 / 信息不足跳过）。

    Raises:
        ValidationError: 某笔搬移的**字节内容不一致**（报首个差异偏移）。
    """
    if not _ENABLED:
        return True

    src_list = _as_int_list(src_ptrs)
    dst_list = _as_int_list(dst_ptrs)
    if not src_list or not dst_list or len(src_list) != len(dst_list):
        return True

    src_segs, dst_segs = _offload_slots_for_direction(direction)
    if not src_segs or not dst_segs:
        return True  # 信息不足 ⟹ 跳过

    dir_name = {0: "H2D", 1: "D2H", 2: "D2D"}.get(
        int(direction) if isinstance(direction, (int, float)) else -1, str(direction))

    sizes_list = _as_int_list(sizes)

    for j, (sp, dp) in enumerate(zip(src_list, dst_list)):
        s_hit = _locate_offload_block(int(sp), src_segs)
        d_hit = _locate_offload_block(int(dp), dst_segs)
        if s_hit is None or d_hit is None:
            continue  # 地址判据已由 CV4c 负责；此处信息不足 ⟹ 跳过
        s_seg, s_blk = s_hit
        d_seg, d_blk = d_hit
        want = sizes_list[j] if j < len(sizes_list) else 0
        s_buf = _seg_block_view(src_segs[s_seg], s_blk)
        d_buf = _seg_block_view(dst_segs[d_seg], d_blk)
        if s_buf is None or d_buf is None:
            continue  # 对象不可得 ⟹ 跳过（安全降级）
        n = min(len(s_buf), len(d_buf), want if want > 0 else len(s_buf))
        if n <= 0:
            continue
        s_view = bytes(s_buf[:n])
        d_view = bytes(d_buf[:n])
        if s_view != d_view:
            diff = _first_diff(s_view, d_view)
            off_txt = ""
            if diff is not None:
                off, sb, db = diff
                off_txt = (f"首处差异 @ 偏移 {off}：源 "
                           f"{sb if sb >= 0 else 'EOF'} vs 目标 "
                           f"{db if db >= 0 else 'EOF'}；")
            _violate(
                "CV1c-offload-内容",
                f"offload 第 {j} 笔（direction={dir_name}）内容不一致：{off_txt}"
                f"src_段{s_seg}块{s_blk} vs dst_段{d_seg}块{d_blk}，{n} 字节"
                "（★静默数据错位：vllm offload 的 D2H/H2D 拷贝搬错了字节）",
            )
    return True


def _seg_block_view(seg: dict[str, Any], blk: int) -> memoryview | None:
    """按 "段 + 块号" 取该块的可读 memoryview（**白名单式**，不裸读指针）。

    ★段登记时可带 ``tensor``（张量对象）；有则按其 ``stride(0)*el`` 切第 ``blk`` 块。
    无对象 ⟹ 返回 None（安全降级，绝不按 ptr 解引用）。
    """
    obj = seg.get("tensor")
    if obj is None:
        return None
    bpb = int(seg.get("bpb", 0) or 0)
    if bpb <= 0:
        return None
    try:
        mv = memoryview(obj).cast("B")
    except Exception:  # noqa: BLE001
        return None
    start = blk * bpb
    end = start + bpb
    if end > len(mv):
        return None
    return mv[start:end]


def _offload_slots_for_direction(direction: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 `swap_blocks_batch` 的 direction 选 (src 槽, dst 槽)。

    ★真源码方向语义（`copy_backend.py:59-60` 预建两套 params）：
      - **H2D(0)**：`build_params(cpu_caches, npu_caches, DIRECTION_H2D)`
        ⟹ src = **CPU** 段（槽 `src`）、dst = **NPU** 段（槽 `dst`）。
      - **D2H(1)**：`build_params(npu_caches, cpu_caches, DIRECTION_D2H)`
        ⟹ src = **NPU** 段（槽 `src_npu`）、dst = **CPU** 段（槽 `dst_cpu`）。

    ★为何要分槽：`build_params` 为两方向各生成**独立**的 `src_bases`/`dst_bases`
    （CPU 与 NPU 的 `data_ptr()` 不同）⟹ 用错槽会误报。
    未登记该方向 ⟹ 返回空 ⟹ 调用方跳过（信息充分性闸门）。
    """
    d = int(direction) if isinstance(direction, (int, float)) else -1
    if d == 0:      # H2D: CPU → NPU
        return (_OFFLOAD_SEGMENTS.get("src") or [],
                _OFFLOAD_SEGMENTS.get("dst") or [])
    if d == 1:      # D2H: NPU → CPU
        return (_OFFLOAD_SEGMENTS.get("src_npu") or [],
                _OFFLOAD_SEGMENTS.get("dst_cpu") or [])
    # D2D / 未知：两侧用 H2D 槽（尽力而为；信息不足时调用方会跳过）
    return (_OFFLOAD_SEGMENTS.get("src") or [],
            _OFFLOAD_SEGMENTS.get("dst") or [])


# =============================================================================
# CV8：offload **换出决策**（观察式）—— 主人 2026-09-30 裁定补齐
# =============================================================================
#
# **为什么需要 CV8**（docs/50-26 §3）：挡在此前所有 offload 校验器（CV4c/CV1c 档 1-3）
# 都是"**搬运过程**"校验（指针/字节/几何）—— 它们的前提是**已经发生了换出**。
# 而主人明确要测的是「**vllm offload 换出逻辑（含它决定换哪块、换到哪）是否正确**」，
# 即 `SimpleCPUOffloadScheduler._prepare_eager_store_specs` 的**决策本身**。
# 按 `UR1.11` 三条件交集，换出决策是**强校验对象**：
#   ① 硬件静默（选错块真机不报错、只结果错）② 结构化映射（逻辑 block → 物理 block）
#   ③ 上层依赖（D 端 attention 全靠它）。
#
# **为什么是"观察式"**（docs/29 SR18-Q1 修正段）：决策发生在 vllm 业务内部，
# mock **不侵入业务逻辑**（SR6 禁改 vllm 代码）⟹ 手段是"在下游可观察点"观察它。
# ★降级的是**手段**（不做硬性门/不埋点），**不是对象**（决策仍是校验对象）。
#
# **挂点**：`SimpleCPUOffloadScheduler` 的决策出口 —— `build_connector_meta`
#   （`manager.py:433`）/ `get_finished` 都会产 `(gpu_block_ids, cpu_block_ids)`。
#   `install_offload_decision_hook()` 把这些出口包一层观察（**不改真源码**）。
#
# **判据**（分两档，按信息可得性）：
#   (A) 结构判据（无需池几何）：
#       ① `len(gpu_block_ids) == len(cpu_block_ids)`（真源码 `zip` 配对，`:690`；
#          不等 ⟹ 必然有块漏配 ⟹ 换出结果错位）
#       ② 决策内**无重复块**（同一 GPU 块被换两次 = 映射冲突；CPU 池分配的块也不应重复）
#   (B) 范围判据（需提供池几何 ⟹ 信息充分性闸门）：
#       ③ gpu 块号在 `[1, num_gpu_blocks)` 内（**非 null**、**不越界**）
#       ④ cpu 块号在 `[1, num_cpu_blocks)` 内（同上）

_OFFLOAD_DECISIONS: list[dict[str, Any]] = []

# ★T4 接线可见性：`build_connector_meta` 被调用次数（证明挂点真在真进程内生效，
#   即使本负载无决策产出）。落盘/输出供 E2E 读取。
_CV8_BCM_CALLS: list[int] = []

# ★真源码 `vllm/v1/simple_kv_offload/metadata.py:12` 的值（`INVALID_JOB_ID = -1`）：
#   `store_event`/`load_event` 等于它表示"本步无该类决策"。本模块**不导入 vllm**
#   （本机无 vllm 包）⟹ 用字面量 + 静态回归门锁死一致性。
_INVALID_JOB_ID = -1


def record_offload_decision(gpu_block_ids: Any, cpu_block_ids: Any,
                            req_ids: Any = None, *, session: Any = None) -> None:
    """登记一次换出决策结果（供 CV8 观察；观察式 ⟹ 只记录不阻断）。

    ★真 P/D 推理里校验器跑在**独立进程**内，进程内 `_OFFLOAD_DECISIONS`
    外部读不到 ⟹ 与 `_violate` 同法，支持 `MOCK_OFFLOAD_DECISION_LEDGER`
    落盘 JSONL（供 E2E 脚本跨进程读取）。
    """
    rec = {
        "gpu_block_ids": _as_int_list(gpu_block_ids),
        "cpu_block_ids": _as_int_list(cpu_block_ids),
        "req_ids": list(req_ids) if req_ids is not None else [],
        "session": session,
    }
    _OFFLOAD_DECISIONS.append(rec)
    led = os.environ.get("MOCK_OFFLOAD_DECISION_LEDGER")
    if led:
        try:
            import json as _json
            import time as _time

            with open(led, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps(
                    {"event": "offload_decision", **rec, "ts": _time.time()},
                    ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 记账失败不影响判据本身
            pass


def get_offload_decisions() -> list[dict[str, Any]]:
    """读回已登记的换出决策（测试断言用）。"""
    return [dict(d) for d in _OFFLOAD_DECISIONS]


def reset_offload_decisions() -> None:
    _OFFLOAD_DECISIONS.clear()


def get_cv8_hook_calls() -> int:
    """CV8 挂点（`build_connector_meta`）被调用次数（T4 接线可见性）。"""
    return len(_CV8_BCM_CALLS)


def cv8_offload_decision(gpu_block_ids: Any, cpu_block_ids: Any,
                         num_gpu_blocks: Any = None, num_cpu_blocks: Any = None,
                         *, session: Any = None, **kwargs: Any) -> bool:
    """CV8：offload **换出决策**结果是否自洽（观察式）。

    ★校验的是"**决定换哪块、换到哪**"这个**决策产物**，不是搬运过程
    （搬运由 CV4c/CV1c 档 1-3 负责）。

    Args:
        gpu_block_ids: 决策选出的 GPU 块号（`_prepare_eager_store_specs` 返回的
            第 1 项；真源码 `:717`）。
        cpu_block_ids: 配对的 CPU 块号（第 2 项）。
        num_gpu_blocks:（可选）GPU 池块数 ⟹ 提供后启用**范围判据**。
        num_cpu_blocks:（可选）CPU 池块数 ⟹ 提供后启用**范围判据**。
        session:（可选）会话标识（仅用于诊断文本）。

    Returns:
        True（全部合法 或 信息不足跳过范围判据）。

    Raises:
        ValidationError: 配对不等长 / 有重复块 / 块号越界或为 null。
    """
    if not _ENABLED:
        return True

    g = _as_int_list(gpu_block_ids)
    c = _as_int_list(cpu_block_ids)
    where = f" session={session}" if session is not None else ""

    # 判据①：配对等长（真源码 zip 语义 ⟹ 不等必有块漏配/多配）
    if len(g) != len(c):
        _violate(
            "CV8-offload-decision",
            f"换出决策 gpu/cpu 块数不等（gpu={len(g)} cpu={len(c)}）{where}"
            " ⟹ 真源码 zip 配对会静默错位",
        )
        return False

    # 判据②：决策内无重复
    if len(set(g)) != len(g):
        dup = sorted({b for b in g if g.count(b) > 1})
        _violate(
            "CV8-offload-decision",
            f"换出决策内 GPU 块重复（{dup}）{where} ⟹ 映射冲突",
        )
        return False
    if len(set(c)) != len(c):
        dup = sorted({b for b in c if c.count(b) > 1})
        _violate(
            "CV8-offload-decision",
            f"换出决策内 CPU 块重复（{dup}）{where} ⟹ CPU 池分配冲突",
        )
        return False

    # 判据③④：范围判据（★信息充分性闸门：未提供池几何则跳过，不猜不误报）
    ng = _as_int_list([num_gpu_blocks]) if num_gpu_blocks is not None else []
    nc = _as_int_list([num_cpu_blocks]) if num_cpu_blocks is not None else []
    if ng:
        n = ng[0]
        bad = [b for b in g if b <= 0 or b >= n]
        if bad:
            _violate(
                "CV8-offload-decision",
                f"换出决策 GPU 块号越界或为 null（{bad}；合法范围 [1,{n})）{where}",
            )
            return False
    if nc:
        n = nc[0]
        bad = [b for b in c if b <= 0 or b >= n]
        if bad:
            _violate(
                "CV8-offload-decision",
                f"换出决策 CPU 块号越界或为 null（{bad}；合法范围 [1,{n})）{where}",
            )
            return False

    return True


def observe_and_validate_decision(gpu_block_ids: Any, cpu_block_ids: Any,
                                  req_ids: Any = None, *,
                                  num_gpu_blocks: Any = None,
                                  num_cpu_blocks: Any = None,
                                  session: Any = None) -> bool:
    """**观察式入口**：登记 + 校验一次换出决策（挂点用）。

    ★为什么要"登记"而非只校验：真部署里决策在业务内部产生，观测点只能看到
    出口产物；登记下来后测试可断言"决策序列"（如每步增量、复用路径零传输等）。
    """
    record_offload_decision(gpu_block_ids, cpu_block_ids, req_ids, session=session)
    return cv8_offload_decision(
        gpu_block_ids, cpu_block_ids, num_gpu_blocks, num_cpu_blocks, session=session)


def install_offload_decision_hook() -> bool:
    """把 CV8 挂到真 `SimpleCPUOffloadScheduler` 的决策出口（**不改真源码**）。

    ★为什么可能"挂不上"：本机（无 vllm 包）`manager.py` 加载不了（重依赖链），
    容器内 `vllm` 真包在场时才挂得上 ⟹ 本函数**尽力而为**，返回是否挂上。
    测试可直接调 `observe_and_validate_decision(...)` / `cv8_offload_decision(...)`
    （无需挂点），挂点仅供真部署观察。

    Returns:
        True = 已挂上；False = 环境无真类（本机）⟹ 未挂（**不是失败**）。
    """
    try:
        from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
    except Exception:  # noqa: BLE001 - 本机无 vllm ⟹ 静默跳过
        return False
    if getattr(SimpleCPUOffloadScheduler, "_cv8_hook_installed", False):
        return True

    orig_bcm = SimpleCPUOffloadScheduler.build_connector_meta
    # ★接线可见性（T4）：真部署里"挂点装上了"与"挂点真被调用"是两件事，
    #   无决策时二者都不可见 ⟹ 分别留痕：
    #   ① 装成功：打一行固定标记（E2E grep 得到）；
    #   ② 每次 `build_connector_meta` 被调：累加进程内计数（经落盘/输出暴露）。
    print("[hardening] CV8 offload 决策挂点已装上 "
          "(SimpleCPUOffloadScheduler.build_connector_meta)")

    def _bcm(self, scheduler_output):  # type: ignore[no-untyped-def]
        meta = orig_bcm(self, scheduler_output)
        _CV8_BCM_CALLS.append(1)
        # ★字段名必须与真 `SimpleCPUOffloadMetadata`（metadata.py:26-35）一致：
        #   `store_gpu_blocks`/`store_cpu_blocks`/`load_gpu_blocks`/`load_cpu_blocks`；
        #   `_INVALID_JOB_ID` 表示本步无该类决策。
        #   ★曾误写 `store_gpu_block_ids`（假名）⟹ 真部署静默拿不到数据
        #   ⟹ 由 `test_stage10_cv8_hook_uses_real_metadata_field_names` 静态锁死。
        for kind, ev, gkey, ckey in (
            ("store", "store_event", "store_gpu_blocks", "store_cpu_blocks"),
            ("load", "load_event", "load_gpu_blocks", "load_cpu_blocks"),
        ):
            if getattr(meta, ev, _INVALID_JOB_ID) == _INVALID_JOB_ID:
                continue  # 本步无该类决策 ⟹ 不登记（避免空决策污染序列）
            observe_and_validate_decision(
                getattr(meta, gkey, []), getattr(meta, ckey, []),
                session=f"{kind}#{getattr(meta, ev)}")
        return meta

    _bcm.__name__ = "build_connector_meta"
    SimpleCPUOffloadScheduler.build_connector_meta = _bcm  # type: ignore[assignment]
    SimpleCPUOffloadScheduler._cv8_hook_installed = True  # type: ignore[attr-defined]
    return True


# ===================== CV9 store/load 失败显式化（批次 B-B3，#445，2026-10-22） =====================
# ★上游失败链（亲验，行号 2026-10-22）：写入 = `pool_worker.py:851/866/1233` + `kv_transfer.py:943/959`
#   （missing/invalid → `_invalid_block_ids`）；计算入口 = `kv_transfer.py:1590 record_failed_blocks`
#   （模块级唯一，`zip(block_ids, ret_codes)` 按 `code!=0` 收集 ⟹ 长度不等静默截断面）；
#   消费 = `pool_worker.py:1401 KVPoolWorker.get_block_ids_with_load_errors`（消费式取走+清空）→
#   connector 转发 → `recompute_scheduler.py:916/920 _handle_invalid_blocks` → `:964` skip 失败
#   req 触发重算（显式化闭环）。★缺口 = hybrid 多组失败（`:852-862/:868-875/:1236+`）只 logger.error
#   不进 invalid set ⟹ recompute 收不到 ⟹ 该形态失败静默（CV9(C) 记账观察）。
# ★挂点 = 结构性入口（失败计算唯一入口 + 消费 API + 重算闭环），非名字清单（CLAUDE.md 硬约束②）。

_STORE_LOAD_FAILURES: list[dict[str, Any]] = []
_CV9_CONSUME_CALLS: list[dict[str, Any]] = []
_CV9_UNGATHERED: list[dict[str, Any]] = []
_CV9_RECOMPUTE_CALLS: int = 0


def _as_int_set(blocks: Any) -> set[int]:
    if blocks is None:
        return set()
    try:
        return {int(b) for b in blocks if b is not None}
    except Exception:
        return set()


def record_store_load_failure(blocks: Any, *, source: str | None = None,
                              num_blocks: Any = None, session: Any = None,
                              reason: str | None = None) -> bool:
    """CV9 写侧：登记一次 store/load 失败块（包装 `record_failed_blocks` 用；观察式）。

    判据(B)（有 `num_blocks` 时）：失败块 id ∈ [1, num_blocks)，越界/为 null ⟹ 违例
    （同 CV8/CV4b 范围判据 + 信息充分性闸门）。
    """
    if not _ENABLED:
        return True
    bset = _as_int_set(blocks)
    rec = {"source": source, "blocks": sorted(bset), "reason": reason, "session": session}
    _STORE_LOAD_FAILURES.append(rec)
    ok = True
    if num_blocks is not None:
        n = int(num_blocks)
        bad = [b for b in sorted(bset) if b <= 0 or b >= n]
        if bad:
            _violate("CV9-store-load-failure",
                     f"AscendStore load 失败块越界或为 null（{bad}；合法范围 [1,{n})）source={source}"
                     f"{' session=' + str(session) if session is not None else ''}")
            ok = False
    led = os.environ.get("MOCK_ASCEND_STORE_FAIL_LEDGER")
    if led:
        try:
            import json as _json
            import time as _time
            with open(led, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({"event": "store_load_failure", **rec,
                                      "ts": _time.time()}, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - 记账失败不影响判据
            pass
    return ok


def note_load_failure_ungathered(blocks: Any, *, source: str | None = None,
                                 session: Any = None, reason: str | None = None) -> None:
    """CV9(C)：登记"失败未汇入 invalid set"形态（hybrid 多组只 logger.error；无消费通道）。

    ★不违例——上游该形态只打日志不显式化；mock 如实记账（显式化缺口观察，诚实 SR19）。
    """
    bset = _as_int_set(blocks)
    if not bset:
        return
    rec = {"source": source, "blocks": sorted(bset), "reason": reason, "session": session}
    _CV9_UNGATHERED.append(rec)
    led = os.environ.get("MOCK_ASCEND_STORE_FAIL_LEDGER")
    if led:
        try:
            import json as _json
            import time as _time
            with open(led, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({"event": "load_failure_ungathered", **rec,
                                      "ts": _time.time()}, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass


def record_store_load_consume(blocks: Any, *, session: Any = None) -> bool:
    """CV9 消侧：登记一次失败块消费（包装 `KVPoolWorker.get_block_ids_with_load_errors`）。

    判据(A)（写≤消自洽）：消费到失败块但进程内此前**从未有**写入记录 ⟹ 凭空失败（违例）。
    """
    ok = True
    bset = _as_int_set(blocks)
    rec = {"blocks": sorted(bset), "session": session}
    _CV9_CONSUME_CALLS.append(rec)
    if bset and not _STORE_LOAD_FAILURES:
        _violate("CV9-store-load-failure",
                 f"AscendStore 消费到失败块 {sorted(bset)} 但进程内无任何失败写入记录"
                 f" ⟹ 凭空失败（写入点未记账或来源不明）{'' if session is None else ' session=' + str(session)}")
        ok = False
    led = os.environ.get("MOCK_ASCEND_STORE_FAIL_LEDGER")
    if led and bset:
        try:
            import json as _json
            import time as _time
            with open(led, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({"event": "store_load_consume", **rec,
                                      "ts": _time.time()}, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass
    return ok


def note_recompute_invalid_blocks(num_reqs: Any = None, *, session: Any = None) -> None:
    """CV9(D)：recompute 调度器处理失败块（`_handle_invalid_blocks` 被调）⟹ 显式化闭环标记。"""
    global _CV9_RECOMPUTE_CALLS
    _CV9_RECOMPUTE_CALLS += 1
    led = os.environ.get("MOCK_ASCEND_STORE_FAIL_LEDGER")
    if led:
        try:
            import json as _json
            import time as _time
            with open(led, "a", encoding="utf-8") as fh:
                fh.write(_json.dumps(
                    {"event": "recompute_invalid_blocks", "num_reqs": num_reqs,
                     "session": session, "ts": _time.time()}, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass


def get_store_load_failures() -> list[dict[str, Any]]:
    return [dict(d) for d in _STORE_LOAD_FAILURES]


def get_cv9_consume_calls() -> list[dict[str, Any]]:
    return [dict(d) for d in _CV9_CONSUME_CALLS]


def get_cv9_ungathered() -> list[dict[str, Any]]:
    return [dict(d) for d in _CV9_UNGATHERED]


def get_cv9_recompute_calls() -> int:
    return _CV9_RECOMPUTE_CALLS


def reset_store_load_failures() -> None:
    global _CV9_RECOMPUTE_CALLS
    _STORE_LOAD_FAILURES.clear()
    _CV9_CONSUME_CALLS.clear()
    _CV9_UNGATHERED.clear()
    _CV9_RECOMPUTE_CALLS = 0


def install_store_load_failure_hook() -> bool:
    """CV9 挂点：包真源码失败链（结构性入口；尽力而为——本机无 vllm 则部分跳过非失败）。

    ① 写侧 `record_failed_blocks`（kv_transfer.py:1590）；② 消侧
    `KVPoolWorker.get_block_ids_with_load_errors`（pool_worker.py:1401）；
    ③ 闭环 `recompute_scheduler._handle_invalid_blocks`（core/recompute_scheduler.py:920）。
    """
    hooks = 0
    # ① 写侧
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import kv_transfer as _kt
    except Exception:
        _kt = None
    if _kt is not None:
        _orig_rec = getattr(_kt, "record_failed_blocks", None)
        if _orig_rec is not None:
            def _rec(block_ids, ret_codes):
                # zip 截断面观测：block_ids/ret_codes 长度不等 ⟹ record_failed_blocks 内部 zip 截断
                n_bl = len(block_ids) if block_ids is not None else -1
                n_rc = len(ret_codes) if ret_codes is not None else -1
                if n_bl != n_rc:
                    note_load_failure_ungathered(
                        (set(block_ids) if block_ids is not None else set()),
                        source="record_failed_blocks:zip-mismatch",
                        reason=f"record_failed_blocks 入参长度不等（{n_bl} vs {n_rc}）⟹ zip 静默截断",
                    )
                failed = _orig_rec(block_ids, ret_codes)
                if failed:
                    record_store_load_failure(failed, source="record_failed_blocks",
                                              reason="ret_code!=0")
                    note_failed_blocks_for_closure(failed, session="KVPoolWorker")
                return failed
            _rec.__name__ = "record_failed_blocks"
            _kt.record_failed_blocks = _rec  # type: ignore[assignment]
            hooks += 1
    # ② 消侧
    try:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker as _pw
    except Exception:
        _pw = None
    if _pw is not None and hasattr(_pw, "KVPoolWorker"):
        _orig_get = getattr(_pw.KVPoolWorker, "get_block_ids_with_load_errors", None)
        if _orig_get is not None:
            def _get(self):
                blocks = _orig_get(self)
                record_store_load_consume(blocks, session="KVPoolWorker")
                judge_failure_closure(
                    kind="get", n_groups=_cv13_n_groups(self),
                    failed_blocks=None, invalid_blocks=blocks, session="KVPoolWorker")
                return blocks
            _get.__name__ = "get_block_ids_with_load_errors"
            _pw.KVPoolWorker.get_block_ids_with_load_errors = _get  # type: ignore[assignment]
            hooks += 1
    # ③ 闭环
    try:
        from vllm_ascend.core import recompute_scheduler as _rs
    except Exception:
        _rs = None
    if _rs is not None and hasattr(_rs, "RecomputeScheduler"):
        _orig_handle = getattr(_rs.RecomputeScheduler, "_handle_invalid_blocks", None)
        if _orig_handle is not None:
            def _handle(self, invalid_block_ids, num_scheduled_tokens, *a, **kw):
                note_recompute_invalid_blocks(
                    len(invalid_block_ids) if invalid_block_ids is not None else 0,
                    session="RecomputeScheduler")
                return _orig_handle(self, invalid_block_ids, num_scheduled_tokens, *a, **kw)
            _handle.__name__ = "_handle_invalid_blocks"
            _rs.RecomputeScheduler._handle_invalid_blocks = _handle  # type: ignore[assignment]
            hooks += 1
    # 装载心跳：让 E2E L10 能区分"挂点已装"vs"没装"（无任何失败时账本不落事件行）。
    if hooks > 0:
        led = os.environ.get("MOCK_ASCEND_STORE_FAIL_LEDGER")
        if led:
            try:
                import json as _json
                import time as _time
                with open(led, "a", encoding="utf-8") as fh:
                    fh.write(_json.dumps(
                        {"event": "store_load_failure_hook_installed", "hooks": hooks,
                         "ts": _time.time()}, ensure_ascii=False) + "\n")
            except Exception:  # noqa: BLE001 - 记账失败不影响判据
                pass
    return hooks > 0


# ============================================================================
# CV10–CV13：账本 / 页 / 窗口 / 失败闭环（2026-11-23）
#
# 这一组不挂在 KV 搬移的数据路径上，而挂在"账本交接、页状态、flush 窗口、
# 失败登记"四个结构性入口上。共同纪律：
#   * 只读观测，不改被测决策；
#   * 输入不足一律 :func:`spi.na`，不猜、不静默 PASS；
#   * 判据命中记入 ``_VIOLATIONS``（verdict 门②），但不让观测本身打死引擎
#     （judge 内部 catch；需要抛出的调用方自己检查 ``get_violations()``）。
# ============================================================================

_CV10_LEDGER: list[dict[str, Any]] = []
_CV11_LEDGER: list[dict[str, Any]] = []
_CV12_LEDGER: list[dict[str, Any]] = []
_CV13_PENDING: dict[str, set[int]] = {}


def _cv_report(kind: str, detail: str) -> None:
    """记一条违例但不打断观测循环（先记账，异常吞掉）。"""
    try:
        _violate(kind, detail)
    except ValidationError:
        pass


# ---------- CV10：KV 配置/容量账本一致性 ----------

def record_kv_cache_group_ledger(
    *,
    side: str,
    group_index: int,
    group_page_bytes: int | None,
    leaf_page_bytes: Any = None,
    n_layers: int | None = None,
    block_size: int | None = None,
    num_blocks: int | None = None,
    reported_tokens: int | None = None,
    max_model_len: int | None = None,
    n_wrapper_groups: int | None = None,
    is_wrapper: bool = False,
    session: Any = None,
) -> None:
    """CV10 观测：登记一个 KV group 的"组页 / 叶页 / 层数"账本。

    Args:
        side: ``raw``（生产者输入）/ ``flat``（扁平后消费者）/ ``scheduler`` / ``worker``。
        group_index: 组号。
        group_page_bytes: ``group.kv_cache_spec.page_size_bytes``。
        leaf_page_bytes: wrapper 内各叶层 page size 的列表。
        n_layers: ``len(group.layer_names)``。
        block_size / num_blocks: 该配置的块大小与块数。
        reported_tokens / max_model_len: 对外报告的容量与模型长度（0.25.1 才有）。
        n_wrapper_groups: 本侧 ``UniformTypeKVCacheSpecs`` 组数（接缝判据用）。
        is_wrapper: 该组是否为 ``UniformTypeKVCacheSpecs`` 包装组。
    """
    leaves: list[int] = []
    if leaf_page_bytes is not None:
        try:
            leaves = [int(x) for x in leaf_page_bytes]
        except Exception:  # noqa: BLE001
            leaves = []
    _CV10_LEDGER.append({
        "side": side, "group_index": int(group_index),
        "group_page_bytes": None if group_page_bytes is None else int(group_page_bytes),
        "leaf_page_bytes": leaves,
        "n_layers": None if n_layers is None else int(n_layers),
        "block_size": None if block_size is None else int(block_size),
        "num_blocks": None if num_blocks is None else int(num_blocks),
        "reported_tokens": None if reported_tokens is None else int(reported_tokens),
        "max_model_len": None if max_model_len is None else int(max_model_len),
        "n_wrapper_groups": None if n_wrapper_groups is None else int(n_wrapper_groups),
        "is_wrapper": bool(is_wrapper), "session": session,
    })


def judge_config_ledger(*, session: Any = None) -> int:
    """CV10 判据：组页必须可由叶页解释；混合组不得被"任意叶"扁平化后当容量代理。

    违例条件（命中即记 ``CV10-config-ledger``）：
      1. wrapper 组：``group_page_bytes != sum(leaf_page_bytes)``。
      2. wrapper 组内叶页不唯一：容量代理取任意叶 × 层数 ≠ 组页
         （R9：4160B×42=174,720 vs 775,488，8.09× 低估）。
      3. 接缝：同 session 同组的 raw 与 flat 两侧 **层数** 不一致，或容量代理
         ``flat 组页 × flat 层数`` ≠ ``raw 组页``（扁平化低估）。
         ★``n_wrapper_groups`` 由 1 变 0 是 `generate_scheduler_kv_cache_config`
         的**正常扁平化行为**，本身不构成违例（均匀包装组代理仍守恒），只作观测。

    返回本次记入的违例条数。信息不足的组记 NA，不计违例。
    """
    n_bad = 0
    by_key: dict[tuple[Any, int], dict[str, dict[str, Any]]] = {}
    for rec in list(_CV10_LEDGER):
        if session is not None and rec["session"] != session:
            continue
        by_key.setdefault((rec["session"], rec["group_index"]), {})[rec["side"]] = rec
        gp, leaves, nl = rec["group_page_bytes"], rec["leaf_page_bytes"], rec["n_layers"]
        if gp is None or not leaves or not nl:
            spi.na(f"cv10: side={rec['side']} group={rec['group_index']} "
                   "缺组页/叶页/层数 ⟹ 不可判定")
            continue
        if rec["is_wrapper"]:
            if sum(leaves) != gp:
                n_bad += 1
                _cv_report("CV10-config-ledger",
                           f"{rec['side']} group{rec['group_index']}: 组页 {gp}B != "
                           f"叶页之和 {sum(leaves)}B（{len(leaves)} 层）⟹ 包装页账本自相矛盾")
            uniq = sorted(set(leaves))
            if len(uniq) > 1:
                proxy = uniq[0] * nl
                ratio = (gp / proxy) if proxy else 0.0
                n_bad += 1
                _cv_report("CV10-config-ledger",
                           f"{rec['side']} group{rec['group_index']}: 混合叶页 {uniq}，"
                           f"组页 {gp}B；容量代理取单叶 {uniq[0]}×{nl}={proxy}B "
                           f"⟹ 低估 {ratio:.3f}×（账本不是形式无关的）")
            elif gp != uniq[0] * nl:
                n_bad += 1
                _cv_report("CV10-config-ledger",
                           f"{rec['side']} group{rec['group_index']}: 组页 {gp}B != "
                           f"叶页 {uniq[0]}×{nl} 层 = {uniq[0] * nl}B")
    # 接缝：raw → flat 的 wrapper 组数/组页必须一致，否则容量消费者看到的是另一个几何
    for (_sess, gi), sides in by_key.items():
        a, b = sides.get("raw"), sides.get("flat")
        if a is None or b is None:
            continue
        # 层数必须守恒；wrapper→leaf 的扁平化本身不改变组内层数
        if a["n_layers"] and b["n_layers"] and a["n_layers"] != b["n_layers"]:
            n_bad += 1
            _cv_report("CV10-config-ledger",
                       f"group{gi} 接缝: raw 层数 {a['n_layers']} vs flat "
                       f"{b['n_layers']} ⟹ 消费者看到的组几何被改变")
        # ★下游容量代理 = 扁平页 × 层数（`page_size_bytes * num_layer_per_group`）。
        #   均匀包装组扁平后 单叶×层数 == 原组页 ⟹ 代理仍正确，**不得**报违例；
        #   只有混合包装组才会因"取任意叶"而低估。
        if a["is_wrapper"] and a["group_page_bytes"] is not None \
                and b["group_page_bytes"] is not None and b["n_layers"]:
            proxy_flat = b["group_page_bytes"] * b["n_layers"]
            if a["group_page_bytes"] != proxy_flat:
                n_bad += 1
                _cv_report("CV10-config-ledger",
                           f"group{gi} 接缝: raw 组页 {a['group_page_bytes']}B vs "
                           f"扁平页 {b['group_page_bytes']}B×{b['n_layers']}层"
                           f"={proxy_flat}B ⟹ 组页被扁平化替换（容量代理低估）")
    return n_bad


def reset_cv10_ledger() -> None:
    _CV10_LEDGER.clear()


def get_cv10_ledger() -> list[dict[str, Any]]:
    return [dict(d) for d in _CV10_LEDGER]


def _record_config_side(cfg: Any, side: str, *, n_wrapper_groups: int) -> None:
    groups = list(getattr(cfg, "kv_cache_groups", None) or [])
    num_blocks = getattr(cfg, "num_blocks", None)
    for gi, g in enumerate(groups):
        spec = getattr(g, "kv_cache_spec", None)
        if spec is None:
            continue
        leaves_obj = getattr(spec, "kv_cache_specs", None)
        is_wrapper = leaves_obj is not None
        if is_wrapper:
            leaves = [int(getattr(s, "page_size_bytes", 0) or 0)
                      for s in leaves_obj.values()]
        else:
            page = getattr(spec, "page_size_bytes", None)
            leaves = [int(page)] * int(len(getattr(g, "layer_names", None) or [])) \
                if page is not None else []
        record_kv_cache_group_ledger(
            side=side, group_index=gi,
            group_page_bytes=getattr(spec, "page_size_bytes", None),
            leaf_page_bytes=leaves,
            n_layers=len(getattr(g, "layer_names", None) or []),
            block_size=getattr(spec, "block_size", None),
            num_blocks=num_blocks,
            n_wrapper_groups=n_wrapper_groups,
            is_wrapper=is_wrapper,
            session="config-handoff",
        )


def install_config_handoff_hook() -> bool:
    """CV10 挂点：只读包装 ``generate_scheduler_kv_cache_config``（raw → flat 同一处）。

    该函数入参是 raw 配置、返回值是扁平配置，正好同时拿到生产者与消费者两侧。
    本机无 vllm / 函数缺失时返回 False（NA，不伪造 PASS）。
    """
    from . import spi

    try:
        from vllm.v1.core import kv_cache_utils as _k
    except Exception:  # noqa: BLE001
        spi.na("cv10: vllm.v1.core.kv_cache_utils 不可得 ⟹ 配置账本不可判定")
        return False
    orig = getattr(_k, "generate_scheduler_kv_cache_config", None)
    if orig is None:
        spi.na("cv10: generate_scheduler_kv_cache_config 缺失 ⟹ 配置账本不可判定")
        return False

    def _wrap(configs, *a, **kw):
        try:
            raw_list = list(configs) if configs is not None else []
            n_wrap = 0
            for cfg in raw_list:
                for g in (getattr(cfg, "kv_cache_groups", None) or []):
                    if getattr(getattr(g, "kv_cache_spec", None),
                               "kv_cache_specs", None) is not None:
                        n_wrap += 1
            for cfg in raw_list:
                _record_config_side(cfg, "raw", n_wrapper_groups=n_wrap)
        except Exception:  # noqa: BLE001 - 观测失败不下沉
            pass
        result = orig(configs, *a, **kw)
        try:
            _record_config_side(result, "flat", n_wrapper_groups=0)
            judge_config_ledger(session="config-handoff")
        except Exception:  # noqa: BLE001
            pass
        return result

    _wrap.__name__ = "generate_scheduler_kv_cache_config"
    _k.generate_scheduler_kv_cache_config = _wrap  # type: ignore[assignment]
    return True


# ---------- CV11：页/块记账不变量 ----------

def record_page_state(
    *,
    group: int,
    block_id: int,
    filled_tokens: int | None,
    page_tokens: int | None,
    hashable: bool | None = None,
    stored: bool | None = None,
    exported: bool | None = None,
    late_hashable_skipped: bool = False,
    session: Any = None,
) -> None:
    """CV11 观测：登记一个逻辑页/块的填充与哈希/落盘状态。

    ``filled_tokens`` 在 stock 里没有直接字段，由 ``num_computed_tokens`` 与页容量推导；
    ``hashable`` 应取 ``block.block_hash is not None``（stock 可读）。推导量必须在报告里标明。
    """
    _CV11_LEDGER.append({
        "kind": "page",
        "group": int(group), "block_id": int(block_id),
        "filled_tokens": None if filled_tokens is None else int(filled_tokens),
        "page_tokens": None if page_tokens is None else int(page_tokens),
        "hashable": hashable, "stored": stored, "exported": exported,
        "late_hashable_skipped": bool(late_hashable_skipped), "session": session,
    })


def judge_page_accounting(*, session: Any = None) -> int:
    """CV11 判据：满页必须已哈希；已导出/已存必须已哈希；填充不得越界。

    违例条件（记 ``CV11-page-accounting``）：
      1. ``filled_tokens < 0`` 或 ``filled_tokens > page_tokens``；
      2. 满页（``filled == page``）但 ``hashable is False`` ⟹ R2 的"填满未哈希"；
      3. ``stored is True`` 但 ``hashable is False`` ⟹ 存了不可哈希页；
      4. ``exported is True`` 但 ``stored is not True`` ⟹ 导出了未落盘的页（R3 末页缺口）；
      5. ``late_hashable_skipped`` 且 ``exported is True`` 且 ``stored is False``。

    返回违例条数；缺字段记 NA。
    """
    n_bad = 0
    for rec in list(_CV11_LEDGER):
        if rec.get("kind") != "page":
            continue
        if session is not None and rec["session"] != session:
            continue
        f, p = rec["filled_tokens"], rec["page_tokens"]
        if f is None or p is None or p <= 0:
            spi.na(f"cv11: group={rec['group']} block={rec['block_id']} "
                   "缺 filled/page ⟹ 不可判定")
            continue
        tag = f"group={rec['group']} block={rec['block_id']} filled={f}/{p}"
        if f < 0 or f > p:
            n_bad += 1
            _cv_report("CV11-page-accounting", f"{tag}: 填充量越界")
        if f == p and rec["hashable"] is False:
            n_bad += 1
            _cv_report("CV11-page-accounting",
                       f"{tag}: 满页但 block_hash is None ⟹ 填满后未哈希")
        if rec["stored"] is True and rec["hashable"] is False:
            n_bad += 1
            _cv_report("CV11-page-accounting", f"{tag}: 已 store 但不可哈希")
        if rec["exported"] is True and rec["stored"] is not True:
            n_bad += 1
            _cv_report("CV11-page-accounting", f"{tag}: 已导出但未 store ⟹ 页缺口")
        if rec["late_hashable_skipped"] and rec["exported"] is True and rec["stored"] is False:
            n_bad += 1
            _cv_report("CV11-page-accounting", f"{tag}: 滞后可哈希页被导出后丢弃")
    return n_bad


def record_cache_hit_groups(
    *,
    per_group_blocks: Any,
    hit_len: int | None,
    max_hit_len: int | None,
    group_page_tokens: Any = None,
    ratio_groups: Any = None,
    session: Any = None,
) -> None:
    """CV11 观测：登记一次 prefix cache 命中的逐组块数（R1 用）。"""
    _CV11_LEDGER.append({
        "kind": "cache_hit",
        "per_group_blocks": [int(x) for x in (per_group_blocks or [])],
        "hit_len": None if hit_len is None else int(hit_len),
        "max_hit_len": None if max_hit_len is None else int(max_hit_len),
        "group_page_tokens": None if group_page_tokens is None
        else [int(x) for x in group_page_tokens],
        "ratio_groups": None if ratio_groups is None else [bool(x) for x in ratio_groups],
        "session": session,
    })


def judge_cache_hit_ratio_gate(*, session: Any = None) -> int:
    """CV11 判据（R1）：ratio 组的整页可命中区间存在，但该组命中块数恒 0。

    违例条件：``ratio_groups[i]`` 为真、``max_hit_len >= group_page_tokens[i]``、
    且 ``per_group_blocks[i] == 0`` ⟹ 混合协调器对该组取 min 后整组归零。
    """
    n_bad = 0
    for rec in list(_CV11_LEDGER):
        if rec.get("kind") != "cache_hit":
            continue
        if session is not None and rec["session"] != session:
            continue
        rg, pg = rec["ratio_groups"], rec["group_page_tokens"]
        if rg is None or pg is None or rec["max_hit_len"] is None:
            spi.na("cv11-r1: 缺 ratio_groups/group_page_tokens/max_hit_len ⟹ 不可判定")
            continue
        for i, is_ratio in enumerate(rg):
            if not is_ratio:
                continue
            if i >= len(rec["per_group_blocks"]) or i >= len(pg):
                continue
            if rec["max_hit_len"] >= pg[i] and rec["per_group_blocks"][i] == 0:
                n_bad += 1
                _cv_report("CV11-page-accounting",
                           f"R1: ratio 组{i} 页 {pg[i]} tokens 可命中区间存在"
                           f"（max_hit_len={rec['max_hit_len']}），但该组命中块数=0")
    return n_bad


def reset_cv11_ledger() -> None:
    _CV11_LEDGER.clear()


def get_cv11_ledger() -> list[dict[str, Any]]:
    return [dict(d) for d in _CV11_LEDGER]


def _record_offload_page_states(manager: Any) -> None:
    states = getattr(manager, "_reqs_to_store", None)
    pool = getattr(manager, "_gpu_block_pool", None) or getattr(manager, "_block_pool", None)
    groups_cfg = getattr(manager, "kv_cache_config", None)
    if not states or pool is None:
        spi.na("cv11: 无 _reqs_to_store / GPU block pool ⟹ 页状态不可观测")
        return
    specs = list(getattr(groups_cfg, "kv_cache_groups", None) or [])
    for _rid, st in dict(states).items():
        req = getattr(st, "request", None)
        computed = getattr(req, "num_computed_tokens", None)
        ids_all = getattr(st, "block_ids", None)
        cursor = getattr(st, "num_stored_blocks", None)
        if computed is None or not ids_all:
            spi.na("cv11: 请求无 num_computed_tokens / block_ids ⟹ 不可判定")
            continue
        # ★真源码 0.25.1 的组页量子 = `kv_cache_spec.block_size * cp_world_size`
        #   （manager.py `_prepare_eager_store_specs` 的 `g_block_size`）；
        #   `compress_ratio` 只影响存储页字节数（storage_block_size），
        #   **不改变 token 量子**。按 ratio 乘 page 会把量子放大 128×，
        #   让"满页"判据永远不成立 ⟹ 假 NA。
        cp = int(getattr(manager, "cp_world_size", 1) or 1)
        confirmed = int(computed) - int(
            getattr(req, "num_output_placeholders", 0) or 0)
        for g, ids in enumerate(ids_all):
            spec = getattr(specs[g], "kv_cache_spec", None) if g < len(specs) else None
            bs = getattr(spec, "block_size", None)
            if not bs:
                spi.na(f"cv11: group{g} 缺 block_size ⟹ 不可判定")
                continue
            page = int(bs) * cp
            stored_cursor = cursor[g] if isinstance(cursor, (list, tuple)) and g < len(cursor) else None
            for i, bid in enumerate(list(ids)):
                filled = min(max(confirmed - i * page, 0), page)
                blk = None
                try:
                    blk = pool.blocks[bid]
                except Exception:  # noqa: BLE001
                    pass
                hashable = None if blk is None else (getattr(blk, "block_hash", None) is not None)
                record_page_state(
                    group=g, block_id=int(bid), filled_tokens=filled, page_tokens=page,
                    hashable=hashable,
                    stored=None if stored_cursor is None else (i < stored_cursor),
                    exported=None if stored_cursor is None else (i < stored_cursor),
                    session="page-accounting",
                )


def _record_cache_hit(coordinator: Any, res: Any, *,
                      max_hit_len: int | None = None) -> None:
    if not (isinstance(res, tuple) and len(res) >= 2):
        spi.na("cv11-r1: find_longest_cache_hit 返回形态非 (blocks, hit_len)")
        return
    hit_blocks, hit_len = res[0], res[1]
    groups = getattr(coordinator, "kv_cache_groups", None) or \
        getattr(getattr(coordinator, "kv_cache_config", None), "kv_cache_groups", None) or []
    # ★页量子同 `_prepare_eager_store_specs`：block_size × cp_world_size；
    #   compress_ratio 只用于**识别**压缩组（R1 的"ratio 组"），不参与量子计算。
    cp = int(getattr(coordinator, "cp_world_size", 1) or 1)
    pages, ratios = [], []
    for g in groups:
        spec = getattr(g, "kv_cache_spec", None)
        bs = getattr(spec, "block_size", None)
        ratio = int(getattr(spec, "compress_ratio", 1) or 1)
        pages.append(int(bs) * cp if bs else 0)
        ratios.append(ratio > 1)
    # ★真源码 0.25.1 `HybridKVCacheCoordinator` **不保存** max_hit_len 属性，
    #   它只是 `find_longest_cache_hit(block_hashes, max_cache_hit_length)` 的入参
    #   ⟹ 必须由挂点从调用参数取值（否则 R1 恒记 NA）。
    if max_hit_len is None:
        max_hit_len = getattr(coordinator, "max_hit_len", None)
    if max_hit_len is None:
        max_hit_len = getattr(coordinator, "max_cache_hit_length", None)
    record_cache_hit_groups(
        per_group_blocks=[len(x) for x in hit_blocks],
        hit_len=hit_len, max_hit_len=max_hit_len,
        group_page_tokens=pages, ratio_groups=ratios,
        session="page-accounting",
    )


def install_page_accounting_hook() -> bool:
    """CV11 挂点：只读包装 offload 的 store 准备点与混合协调器的命中点。

    - ``SimpleCPUOffloadScheduler._prepare_eager_store_specs``：登记每请求每组的页状态；
    - ``HybridKVCacheCoordinator.find_longest_cache_hit``：登记逐组命中块数（R1）。
    缺类/缺字段一律返回 False 或记 NA，不伪造 PASS。
    """
    from . import spi

    hooks = 0
    try:
        from vllm.v1.simple_kv_offload import manager as _m
    except Exception:  # noqa: BLE001
        _m = None
    cls = getattr(_m, "SimpleCPUOffloadScheduler", None) if _m is not None else None
    orig_prep = getattr(cls, "_prepare_eager_store_specs", None) if cls is not None else None
    if orig_prep is None:
        spi.na("cv11: SimpleCPUOffloadScheduler._prepare_eager_store_specs 不可得 "
               "⟹ 页状态记账不可判定")
    else:
        def _prep(self, *a, **kw):
            result = orig_prep(self, *a, **kw)
            try:
                _record_offload_page_states(self)
            except Exception:  # noqa: BLE001
                spi.na("cv11: offload 页状态采集失败（字段缺失）")
            return result
        _prep.__name__ = "_prepare_eager_store_specs"
        cls._prepare_eager_store_specs = _prep  # type: ignore[assignment]
        hooks += 1
    try:
        from vllm.v1.core import kv_cache_coordinator as _kc
    except Exception:  # noqa: BLE001
        _kc = None
    hcls = getattr(_kc, "HybridKVCacheCoordinator", None) if _kc is not None else None
    orig_hit = getattr(hcls, "find_longest_cache_hit", None) if hcls is not None else None
    if orig_hit is None:
        spi.na("cv11-r1: HybridKVCacheCoordinator 或 find_longest_cache_hit 不可得 "
               "⟹ ratio 组命中门不可判定")
    else:
        def _hit(self, *a, **kw):
            # 真签名：find_longest_cache_hit(block_hashes, max_cache_hit_length)
            # ⟹ 位置参数 a[0]=block_hashes、a[1]=max_cache_hit_length
            res = orig_hit(self, *a, **kw)
            try:
                max_len = kw.get("max_cache_hit_length")
                if max_len is None and len(a) > 1:
                    max_len = a[1]
                _record_cache_hit(self, res, max_hit_len=max_len)
            except Exception:  # noqa: BLE001
                spi.na("cv11-r1: 命中结果形态不符（字段缺失）")
            return res
        _hit.__name__ = "find_longest_cache_hit"
        hcls.find_longest_cache_hit = _hit  # type: ignore[assignment]
        hooks += 1
    return hooks > 0


# ---------- CV12：offload flush / store 窗口 ----------

def record_flush_window(
    *,
    phase: str,
    in_flight_blocks: Any = None,
    pending_store_indices: Any = None,
    store_hwm: int | None = None,
    queued_jobs: int | None = None,
    copy_keepalive: int | None = None,
    registered_blocks: Any = None,
    session: Any = None,
) -> None:
    """CV12 观测：登记 flush 进入/返回时的在飞与登记快照（``phase`` = enter/return）。"""
    _CV12_LEDGER.append({
        "phase": phase,
        "in_flight_blocks": None if in_flight_blocks is None else set(in_flight_blocks),
        "pending_store_indices": None if pending_store_indices is None
        else set(pending_store_indices),
        "store_hwm": store_hwm,
        "queued_jobs": queued_jobs,
        "copy_keepalive": copy_keepalive,
        "registered_blocks": None if registered_blocks is None else set(registered_blocks),
        "session": session,
    })


def judge_flush_window(*, session: Any = None) -> int:
    """CV12 判据：flush 返回时不得仍有未 drain 的 store / 未完成 copy。

    违例条件（记 ``CV12-flush-window``）：
      1. 返回点 ``pending_store_indices`` 中存在 **``> store_hwm``** 的索引
         ⟹ 事件未同步就返回（R5/R7 复活）。★真源码 0.25.1
         ``_flush_and_sync_all`` **只推进 hwm、不清 pending 集合**（清理由后续
         ``get_finished`` 做）⟹ 「pending 非空」本身不是违例，``<= hwm`` 是已同步。
      2. ``queued_jobs > 0`` ⟹ copy 已入队未启动就返回；
      3. ``copy_keepalive > 0`` ⟹ copy 在飞就返回（C48-003）；
      4. ``in_flight_blocks`` 非空 ⟹ store 仍在飞；
      5. 配对判据：enter 的在飞块在 return 的 ``registered_blocks`` 里不存在 ⟹ 返回后才登记（复活）。

    返回违例条数；全字段缺失记 NA；pending 非空但 hwm 未知时该子项记 NA。
    """
    n_bad = 0
    last_enter: dict[Any, dict[str, Any]] = {}
    for rec in list(_CV12_LEDGER):
        if session is not None and rec["session"] != session:
            continue
        if rec["phase"] == "enter":
            last_enter[rec["session"]] = rec
            continue
        if rec["phase"] != "return":
            continue
        pending = rec["pending_store_indices"]
        in_flight = rec["in_flight_blocks"]
        all_none = all(rec[k] is None for k in
                       ("pending_store_indices", "in_flight_blocks", "store_hwm",
                        "queued_jobs", "copy_keepalive"))
        if all_none:
            spi.na("cv12: flush 返回点无任何窗口字段 ⟹ 不可判定")
            continue
        if pending:
            hwm = rec["store_hwm"]
            if hwm is None:
                spi.na("cv12: pending 非空但 store_hwm 未知 ⟹ pending 子判据 NA")
            else:
                outstanding = {j for j in pending if j > hwm}
                if outstanding:
                    n_bad += 1
                    _cv_report(
                        "CV12-flush-window",
                        f"flush 返回时仍有未同步的 store 事件 "
                        f"{sorted(outstanding)[:8]}（> store_hwm={hwm}）⟹ 未 drain")
        if rec["queued_jobs"]:
            n_bad += 1
            _cv_report("CV12-flush-window",
                       f"flush 返回时 copy 队列仍有 {rec['queued_jobs']} 个 job 未启动")
        if rec["copy_keepalive"]:
            n_bad += 1
            _cv_report("CV12-flush-window",
                       f"flush 返回时仍有 {rec['copy_keepalive']} 个 copy 在飞"
                       "（copy_done 晚于 flush）")
        if in_flight:
            n_bad += 1
            _cv_report("CV12-flush-window",
                       f"flush 返回时仍有 store 在飞块 {sorted(in_flight)[:8]}")
        ent = last_enter.get(rec["session"])
        if ent is not None and ent["in_flight_blocks"] and rec["registered_blocks"] is not None:
            left = set(ent["in_flight_blocks"]) - set(rec["registered_blocks"])
            if left:
                n_bad += 1
                _cv_report("CV12-flush-window",
                           f"flush 前在飞块 {sorted(left)[:8]} 返回时仍未登记 ⟹ 返回后才复活")
    return n_bad


def reset_cv12_ledger() -> None:
    _CV12_LEDGER.clear()


def get_cv12_ledger() -> list[dict[str, Any]]:
    return [dict(d) for d in _CV12_LEDGER]


def _flush_snapshot(worker: Any) -> dict[str, Any]:
    backend = getattr(worker, "_backend", None)
    queue = getattr(backend, "_queue", None) if backend is not None else None
    queued = None
    if queue is not None:
        try:
            queued = queue.qsize()
        except Exception:  # noqa: BLE001
            try:
                queued = len(queue)
            except Exception:  # noqa: BLE001
                queued = None
    return {
        "pending_store_indices": getattr(worker, "_pending_store_event_indices", None),
        "store_hwm": getattr(worker, "_store_hwm", None),
        "queued_jobs": queued,
        "copy_keepalive": len(getattr(backend, "_keep_alive", None) or [])
        if backend is not None else None,
    }


def install_flush_window_hook() -> bool:
    """CV12 挂点：只读包装 ``SimpleCPUOffloadWorker._flush_and_sync_all``。

    进入/返回各取一次快照；返回点判 pending/queue/keepalive。无 offload worker 时返回 False。
    """
    from . import spi

    try:
        from vllm.v1.simple_kv_offload import worker as _w
    except Exception:  # noqa: BLE001
        spi.na("cv12: vllm.v1.simple_kv_offload.worker 不可得 ⟹ flush 窗口不可判定")
        return False
    cls = getattr(_w, "SimpleCPUOffloadWorker", None)
    orig = getattr(cls, "_flush_and_sync_all", None) if cls is not None else None
    if orig is None:
        spi.na("cv12: SimpleCPUOffloadWorker._flush_and_sync_all 不可得 "
               "⟹ flush 窗口不可判定")
        return False

    def _flush(self, *a, **kw):
        before = _flush_snapshot(self)
        record_flush_window(phase="enter", session="flush-window", **before)
        result = orig(self, *a, **kw)
        after = _flush_snapshot(self)
        record_flush_window(phase="return", session="flush-window", **after)
        judge_flush_window(session="flush-window")
        return result

    _flush.__name__ = "_flush_and_sync_all"
    cls._flush_and_sync_all = _flush  # type: ignore[assignment]
    return True


# ---------- CV13：失败 → invalid 登记闭环（CV9(C) 升级为可判违例） ----------

def note_failed_blocks_for_closure(
    failed_blocks: Any, *, session: str = "default"
) -> None:
    """CV13 观测：写侧登记"本进程发生过失败块"（等消费侧对账）。"""
    try:
        bs = {int(x) for x in (failed_blocks or [])}
    except Exception:  # noqa: BLE001
        bs = set()
    if bs:
        _CV13_PENDING.setdefault(session, set()).update(bs)


def judge_failure_closure(
    *,
    kind: str,
    n_groups: int | None,
    failed_blocks: Any = None,
    invalid_blocks: Any = None,
    session: str = "default",
) -> int:
    """CV13 判据：多组 ``get`` 失败必须进入 invalid set，否则重算收不到。

    违例条件（记 ``CV13-failure-closure``）：
      - ``kind == "get"``、``n_groups > 1``、写侧失败块非空、消费侧 invalid set 为空
        ⟹ 失败被静默吞掉（C48-001 多组分支）。
    单组（``n_groups <= 1``）走重算分支，记 NA；``n_groups`` 未知记 NA。
    返回违例条数；命中后清空对应 pending。
    """
    pend = set(_CV13_PENDING.get(session, set()))
    try:
        failed = {int(x) for x in (failed_blocks if failed_blocks is not None else pend)}
        invalid = None if invalid_blocks is None else {int(x) for x in invalid_blocks}
    except Exception:  # noqa: BLE001
        spi.na(f"cv13: kind={kind} 输入不可解析 ⟹ 不可判定")
        return 0
    if n_groups is None:
        spi.na(f"cv13: kind={kind} 组数未知 ⟹ 不可判定")
        return 0
    if int(n_groups) <= 1:
        spi.na(f"cv13: kind={kind} 单组分支会重算 ⟹ 不适用")
        _CV13_PENDING.pop(session, None)
        return 0
    n_bad = 0
    if failed and invalid is not None and not invalid:
        n_bad += 1
        _cv_report("CV13-failure-closure",
                   f"{kind}: {len(failed)} 个失败块 {sorted(failed)[:8]} 未进入 invalid set"
                   f"（n_groups={n_groups}）⟹ 重算收不到，静默带坏 KV 继续")
    if invalid and not failed and pend:
        n_bad += 1
        _cv_report("CV13-failure-closure",
                   f"{kind}: invalid set {sorted(invalid)[:8]} 无对应失败写入记录 ⟹ 凭空失败")
    _CV13_PENDING.pop(session, None)
    return n_bad


def reset_cv13_pending() -> None:
    _CV13_PENDING.clear()


def _cv13_n_groups(worker: Any) -> int | None:
    for attr in ("num_kv_cache_groups", "n_kv_cache_groups"):
        v = getattr(worker, attr, None)
        if v is not None:
            try:
                return int(v)
            except Exception:  # noqa: BLE001
                return None
    gb = getattr(worker, "grouped_block_size", None)
    if gb is not None:
        try:
            return len(gb) or None
        except Exception:  # noqa: BLE001
            return None
    return None


# ---------- CV14：分配器守恒与非正请求契约（2026-11-23） ----------
#
# D2 的教训：`allocate` 相位在 M39 固定表里、也被标了 EXEC，但"分配请求
# n<=0"这个**跨边界整数**从未被当成顶点。于是 `popleft_n(n<0)` 把空闲计数器
# **变大**、链表不动；下一次真实分配就在虚高计数下通过检查，把 fake tail
# （block_id=-1）当真实块弹进 block_table ⟹ 负 slot / 越界 KV，或断言崩溃。
#
# CV14 只读观测分配入口，用"缓存计数 vs 链表实际长度"这组**独立源**把漂移
# 钉住，并显式校验 n<=0 的契约。输入不足一律 NA（不猜）。

_CV14_LEDGER: list[dict[str, Any]] = []


def _cv14_free_list_len(pool: Any) -> int | None:
    """数 free 链表的真实节点数（独立于缓存计数器 ``num_free_blocks``）。

    ``BlockPool.get_num_free_blocks()`` 读的是 ``free_block_queue.num_free_blocks``
    这个缓存计数；这里从 fake head 沿 ``next_free_block`` 走到 fake tail 逐节点
    计数。两者在正常分配后应相等，D2 的 n<0 会让前者变大而后者不动。
    """
    q = getattr(pool, "free_block_queue", None)
    if q is None:
        return None
    head = getattr(q, "fake_free_list_head", None)
    tail = getattr(q, "fake_free_list_tail", None)
    if head is None or tail is None:
        return None
    n = 0
    cur = getattr(head, "next_free_block", None)
    seen: set[int] = set()
    while cur is not None and cur is not tail:
        key = id(cur)
        if key in seen or n > 10_000_000:
            return None
        seen.add(key)
        n += 1
        cur = getattr(cur, "next_free_block", None)
    return n


def _cv14_counters(pool: Any, *, with_list: bool = False) -> dict[str, int | None]:
    """取读数：缓存计数 / （可选）链表实际长度 / 块总数。

    ``with_list=False`` 时**不遍历链表**：链表长度 O(num_blocks)，而
    ``get_new_blocks`` 在 decode 每步都会调用，默认遍历会拖慢被测系统。
    只有 ``n < 0`` 这类病态请求才值得付这个代价（见 ``install_*``）。
    """
    counter = None
    try:
        counter = int(pool.get_num_free_blocks())
    except Exception:  # noqa: BLE001
        pass
    num_blocks = None
    try:
        blocks = getattr(pool, "blocks", None)
        if blocks is not None:
            num_blocks = len(blocks)
    except Exception:  # noqa: BLE001
        pass
    return {"counter": counter,
            "list_len": _cv14_free_list_len(pool) if with_list else None,
            "num_blocks": num_blocks}


def record_allocator_state(
    *,
    site: str,
    n_requested: int | None,
    returned_ids: list[int] | None,
    num_blocks: int | None = None,
    counter_before: int | None = None,
    counter_after: int | None = None,
    list_len_before: int | None = None,
    list_len_after: int | None = None,
    session: Any = None,
) -> None:
    """CV14 观测：登记一次分配调用的请求量、返回块 id 与前后账本读数。"""
    _CV14_LEDGER.append({
        "site": site,
        "n_requested": None if n_requested is None else int(n_requested),
        "returned_ids": None if returned_ids is None else list(returned_ids),
        "num_blocks": None if num_blocks is None else int(num_blocks),
        "counter_before": None if counter_before is None else int(counter_before),
        "counter_after": None if counter_after is None else int(counter_after),
        "list_len_before": None if list_len_before is None else int(list_len_before),
        "list_len_after": None if list_len_after is None else int(list_len_after),
        "session": session,
    })


def judge_allocator_conservation(*, session: Any = None) -> int:
    """CV14 判据：分配请求量、返回块 id、free 计数与 free 链表必须自洽。

    违例条件（命中即记 ``CV14-allocator``）：
      1. ``n_requested <= 0`` 却返回非空列表 ⟹ 非正请求必须返回空（D2 根）。
      2. 返回块 id 不在 ``[0, num_blocks)`` ⟹ -1（fake tail）会被写进 block_table。
      3. ``counter_after != counter_before - len(returned)`` ⟹ 空闲计数漂移
         （n<0 时 `popleft_n` 执行 ``num_free_blocks -= n``，计数反而变大）。
      4. ``list_len_after != list_len_before - len(returned)`` ⟹ 链表与返回值不符。
      5. ``counter_after != list_len_after`` ⟹ 缓存计数与链表实际长度脱钩。

    返回本次记入的违例条数。任何输入缺失的项记 NA，不猜、不计违例。
    """
    n_bad = 0
    for rec in list(_CV14_LEDGER):
        if session is not None and rec["session"] != session:
            continue
        n = rec["n_requested"]
        ids = rec["returned_ids"]
        n_ret = None if ids is None else len(ids)
        if n is None or ids is None:
            spi.na(f"cv14: {rec['site']} 请求量/返回值不可解析 ⟹ 不可判定")
            continue

        if n <= 0 and n_ret:
            n_bad += 1
            _cv_report(
                "CV14-allocator",
                f"{rec['site']}: 请求 {n} 个块却返回 {n_ret} 个"
                f" ⟹ 非正请求必须返回空（fake tail/负 id 入口）")

        nb = rec["num_blocks"]
        if nb is not None:
            bad_ids = [i for i in ids if i < 0 or i >= nb]
            if bad_ids:
                n_bad += 1
                _cv_report(
                    "CV14-allocator",
                    f"{rec['site']}: 返回非法块 id {bad_ids[:8]}"
                    f"（合法域 [0,{nb})）⟹ 会写进 block_table 造成越界 KV")

        cb, ca = rec["counter_before"], rec["counter_after"]
        if cb is not None and ca is not None and n_ret is not None:
            if ca != cb - n_ret:
                n_bad += 1
                _cv_report(
                    "CV14-allocator",
                    f"{rec['site']}: 空闲计数 {cb}->{ca}，应减 {n_ret}"
                    f"（请求 n={n}）⟹ 计数漂移")

        lb, la = rec["list_len_before"], rec["list_len_after"]
        if lb is not None and la is not None and n_ret is not None:
            if la != lb - n_ret:
                n_bad += 1
                _cv_report(
                    "CV14-allocator",
                    f"{rec['site']}: free 链表 {lb}->{la}，应减 {n_ret}"
                    f"（请求 n={n}）⟹ 链表与返回值不符")

        if ca is not None and la is not None and ca != la:
            n_bad += 1
            _cv_report(
                "CV14-allocator",
                f"{rec['site']}: 空闲计数 {ca} != free 链表实际长度 {la}"
                f" ⟹ 缓存计数与链表脱钩（下一次分配会弹到假块）")
    return n_bad


def get_cv14_ledger() -> list[dict[str, Any]]:
    return list(_CV14_LEDGER)


def reset_cv14_ledger() -> None:
    _CV14_LEDGER.clear()


def install_allocator_conservation_hook() -> bool:
    """CV14 挂点：只读包装 ``BlockPool.get_new_blocks``。

    包装只记录入参、返回值与前后账本读数，不改被测决策；观测自身异常一律
    吞掉（不能让加严层打死引擎）。本机无 vllm / 符号缺失时返回 False（NA）。
    """
    from . import spi

    try:
        from vllm.v1.core.block_pool import BlockPool
    except Exception:  # noqa: BLE001
        spi.na("cv14: vllm.v1.core.block_pool 不可得 ⟹ 分配器守恒不可判定")
        return False
    orig = getattr(BlockPool, "get_new_blocks", None)
    if orig is None:
        spi.na("cv14: BlockPool.get_new_blocks 缺失 ⟹ 分配器守恒不可判定")
        return False
    if getattr(orig, "_cv14_wrapped", False):
        return True

    def _wrap(self, num_blocks, *a, **kw):
        n = None
        try:
            n = int(num_blocks)
        except Exception:  # noqa: BLE001
            n = None
        # 只有负请求才遍历 free 链表（O(num_blocks)）：正常分配保持 O(1)，
        # 否则每个 decode 步都会因为加严层而变慢。
        deep = n is not None and n < 0
        before = _cv14_counters(self, with_list=deep)
        ret = orig(self, num_blocks, *a, **kw)
        after = _cv14_counters(self, with_list=deep)
        try:
            ids = [int(getattr(b, "block_id", -1)) for b in (ret or [])]
        except Exception:  # noqa: BLE001
            ids = None
        try:
            record_allocator_state(
                site="get_new_blocks", n_requested=n, returned_ids=ids,
                num_blocks=after.get("num_blocks"),
                counter_before=before.get("counter"),
                counter_after=after.get("counter"),
                list_len_before=before.get("list_len"),
                list_len_after=after.get("list_len"))
            judge_allocator_conservation()
        except Exception:  # noqa: BLE001 - 观测失败不下沉
            pass
        return ret

    _wrap._cv14_wrapped = True  # type: ignore[attr-defined]
    _wrap.__name__ = "get_new_blocks"
    BlockPool.get_new_blocks = _wrap  # type: ignore[assignment]
    return True
