"""KV 结构登记器：把「D 实际结构」与「P 声明结构」登记给 CV7-强校验（任务 #160/#161）。

**为什么是这个落点**（亲验真源码 `mooncake_hybrid_connector.py:1626-1719`）：
`MooncakeConnectorWorker.register_kv_caches(self, kv_caches)` **入参即张量字典**，
且该函数**内部就构造了** `MooncakeAgentMetadata`（`:1710`，含 `block_size`/
`num_blocks`/`block_lens`) 并存入 `self.xfer_handshake_metadata`（`:1719`）。

⟹ 在**这一个入口**同时能拿到：
- **本端实际结构** = `kv_caches` 的逐张量 dtype/shape/stride（张量自带属性）
- **本端声明结构** = 即将发给对端的 `block_size`/`num_blocks`/`block_lens`

CV7 的判据 = **对端声明 vs 本端实际**（P 发给 D 的 `block_lens` 对 D 实际
`register_kv_caches` 的张量几何）。本登记器负责把两侧信息**主动登记**，
因为结构信息**不在** `on_transfer` 的地址表里（同 CV1-内容 的处境）。

**★不改真源码一行**：只做**只读包装**（`_orig` 原样调用），符合"0 修改"原则
（主人 2026-09-23 批准的方案甲）。

**★诚实边界**：本登记器只**采集**结构；是否 FAIL 由 `hardening.cv7_structure`
判定（强校验口径：信息缺失即 FAIL）。
"""

from __future__ import annotations

import os
import sys
from typing import Any

_REGISTERED = False


def _flatten_block_lens(block_lens: Any) -> list[Any]:
    """把 `block_lens` 统一成**扁平逐张量**口径（循环F③，#436）。

    ★★2026-10-22 修（50-48 §4.7.1 定判）：plain 路径 P 声明 `block_len_per_addr`
    是**嵌套** `list[list[int]]`（`[78 层][每层 cache_idx]`），而 D 侧采集走
    `_fmt_tensors` 的 `geo["block_lens"]` 是**扁平逐张量**（78 层 × 每层张量数 =
    177）⟹ 两侧**同数据不同粒度** ⟹ CV7 维度① 用 `len()` 互比误报
    `D 177 vs P 78`。修法 = 采集源头统一**扁平**（= 真源码 `:909-914`
    `[layer_idx][cache_idx]` 逐元素配对的实际口径）。
    幂等：已是扁平/值非嵌套 ⟹ 原样返回。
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


def _fmt_tensors(kv_caches: Any, limit: int = 8) -> dict[str, Any]:
    """从 `kv_caches` 抽逐张量几何（dtype/shape/stride/元素字节）。

    ★★**为什么除了"按位置"的列表还要出"**按层名**的映射**（2026-09-29，
    任务 #194，主人裁定「dtype 校验必须保留，改成按层名对齐」）：
    真源码 `register_kv_caches` 的 `use_compress` 分支（`mooncake_hybrid_
    connector.py:1674-1702`）**按 `kv_cache_tensors`（内存桶）遍历**，并只登记
    `min(share_tensor_addr)` —— 即真源码拿到的列表长度 = **桶数 43**（实测
    `block_lens` 43 项），**不是** `kv_caches.items()` 的逐张量数 188。
    ⟹ 按**位置**比逐张量列表时，任一侧层集合变化（MTP 层、PP 切分、复用）都会
    让后续**整体错位**（实测：D 的 `mtp.0.self_attn.swa_cache` 插在索引 126 ⟹
    从 126 起与 P 整体错开一位 ⟹ **假阳性**）。
    ⟹ 正解 = 按**逻辑身份（层名）**对齐比对：MTP 层只在本端 ⟹ 不在交集 ⟹
    自然不比对、不误报；而**同名层 dtype 真不同**照旧**精确报出是哪一层**。
    """
    tensors: list[dict[str, Any]] = []
    strides: list[int] = []
    block_lens: list[int] = []
    # ★层名 → dtype（**逐张量**，同名层的多个张量用 "name#i" 保序区分）。
    dtypes_by_name: dict[str, str] = {}
    for name, tup in kv_caches.items():
        items = tup if isinstance(tup, (list, tuple)) else [tup]
        for _ti, t in enumerate(items):
            try:
                shape = [int(x) for x in getattr(t, "shape", [])]
                stride0 = int(t.stride(0)) if hasattr(t, "stride") else None
                esz = int(t.element_size()) if hasattr(t, "element_size") else None
                # 逐张量块长（字节）= 该张量单块的字节数：shape[1:] 乘积 × 元素大小
                blen = None
                if shape and esz:
                    n_elem = 1
                    for d in shape[1:]:
                        n_elem *= int(d)
                    blen = n_elem * esz
                _dt = str(getattr(t, "dtype", "?"))
                tensors.append({
                    "name": str(name)[:96],
                    "dtype": _dt,
                    "shape": shape,
                    "stride0": stride0,
                    "elem_size": esz,
                })
                # ★按层名索引（同层的第 i 个张量记为 "name#i"）—— 供 CV7 按名对齐。
                _key = str(name) if len(items) == 1 else f"{name}#{_ti}"
                dtypes_by_name[_key] = _dt
                if stride0 is not None and esz is not None:
                    strides.append(stride0 * esz)  # 字节跨距（真源码口径 :1698）
                if blen is not None:
                    block_lens.append(blen)
            except Exception:  # noqa: BLE001 - 采集尽力而为
                continue
    dtypes = [t["dtype"] for t in tensors]
    return {"tensors": tensors[:limit], "strides": strides,
            "block_lens": block_lens, "dtypes": dtypes,
            "dtypes_by_name": dtypes_by_name}


def _mtp_layer_count_of(obj) -> int:  # type: ignore[no-untyped-def]
    """取**本端** MTP 层数（0 = 未开投机）—— CV7 MTP 豁免依据（任务 #194）。

    ★口径逐条对齐真源码（非自创）：

    1. **门控**：真源码 `mooncake_hybrid_connector.py:797`
       `if self.vllm_config.speculative_config is not None:` ⟹ 未开投机 = 0 层。
    2. **层数**：真源码 `deepseek_v4_mtp.py:148`
       `num_mtp_layers = getattr(config, "num_nextn_predict_layers", 1)`
       ⟹ 优先 `hf_config.num_nextn_predict_layers`；取不到时退回真源码默认值 1。
    3. 全程 try/except 兜底为 0（采集尽力而为，不阻断真流程）。

    Args:
        obj: 真 `MooncakeConnectorWorker` / `KVCacheRecvingThread` 实例
            （用其 `vllm_config`）。

    Returns:
        int：MTP 层数（未开投机或取不到 = 0）。
    """
    try:
        vcfg = getattr(obj, "vllm_config", None)
        if vcfg is None:
            return 0
        if getattr(vcfg, "speculative_config", None) is None:
            return 0
        hf = getattr(getattr(vcfg, "model_config", None), "hf_config", None)
        n = getattr(hf, "num_nextn_predict_layers", None) if hf is not None else None
        return int(n) if n is not None else 1  # 真源码默认 1（`deepseek_v4_mtp.py:148`）
    except Exception:  # noqa: BLE001 - 采集尽力而为
        return 0


def _register(self, kv_caches) -> None:  # type: ignore[no-untyped-def]
    """把本端结构与声明登记给 hardening（失败不阻断）。"""
    try:
        from hardening import record_local_structure, record_remote_declaration

        geo = _fmt_tensors(kv_caches)
        n_layers = len(kv_caches)
        cfg = getattr(self, "kv_cache_config", None)
        num_blocks = getattr(cfg, "num_blocks", None) if cfg is not None else None
        block_size = getattr(self, "block_size", None)
        blen = _flatten_block_lens(
            list(getattr(self, "block_len_per_addr", []) or []) or geo["block_lens"]
        )
        engine_id = getattr(self, "engine_id", None)
        # ★真源码角色（`mooncake_hybrid_connector.py:1532` `self.kv_role =
        #   vllm_config.kv_transfer_config.kv_role`）：`kv_producer`=P / `kv_consumer`=D。
        #   CV7 的接收侧判据 **优先**用它（真部署恒 `read` ⟹ 仅按方法名判会恒 True）。
        kv_role = getattr(self, "kv_role", None)
        # ★★本端 MTP 层数（2026-09-29，任务 #194）—— CV7 的 MTP 豁免依据。
        #   ★真值来源（真源码自己用的口径）：
        #     `vllm_ascend/models/deepseek_v4_mtp.py:148`
        #       `self.num_mtp_layers = getattr(config, "num_nextn_predict_layers", 1)`
        #   ★**仅在本端开了投机时**才算（`vllm_config.speculative_config` 非 None）；
        #     未开投机 ⟹ 0（无 MTP 层 ⟹ CV7 不豁免任何组）。
        #   ★为什么从 `vllm_config` 取而非 `kv_caches` 反推：真源码 P 侧在
        #     `:797` 也是看 `self.vllm_config.speculative_config`（同源判据）。
        mtp_layer_count = _mtp_layer_count_of(self)

        # 本端**实际**结构（逐张量几何 + 逐张量 dtype + 真源码角色 + MTP 层数）
        record_local_structure(
            n_layers=n_layers,
            tensors=geo["tensors"],
            block_size=block_size,
            num_blocks=num_blocks,
            block_lens=blen,
            strides=geo["strides"],
            dtypes=geo["dtypes"],
            dtypes_by_name=geo["dtypes_by_name"],
            engine_id=engine_id,
            mtp_layer_count=mtp_layer_count,
            kv_role=kv_role,
        )
        # 本端**声明**结构（即将发给对端；对端收到后即"P 声明"）
        #
        # ★★★`dtypes` 的**跨进程补齐**（2026-09-24 主人追问"哪一个环节有问题
        #   导致无法满足要求"后重新判定，**推翻**当日早先的"留 None"决定）：
        #   真源码 `MooncakeAgentMetadata`（`:82-89`）**无 dtype 字段** —— 这**是**
        #   那唯一坏掉的环节（不是"物理做不到"）。但 dtype **并非不可比**：
        #     - **P 侧**：`register_kv_caches(kv_caches)` 里张量**自带** dtype
        #       （真源码 `:1671` `use_compress` 分支 `single_tensor.stride(0) *
        #       single_tensor.element_size()` 就在用 element_size() = dtype 的量化）；
        #     - **D 侧**：`KVCacheRecvingThread.__init__(..., kv_caches, ...)`
        #       （`:396` `self.kv_caches = kv_caches`）**同样**拿到张量 dtype。
        #   ⟹ 经**同一条跨进程声明通道**把 **P 物理持有的 dtype** 传过去，D 就能
        #      做**真 P-vs-D dtype 比对**（P 实际 vs D 实际），**无需**同源自洽。
        #   ★为什么**只在 P 侧**登记 dtype 为声明：只有 P 的 dtype 才是"传给 D 的
        #      那份"的真值；D 侧登记自己的 dtype 当声明 = 拿 D 冒充 P（正是要防的
        #      假 PASS）。D 侧走 `_register_remote_from_channel` 收 P 的 dtype。
        _decl_dtypes = geo["dtypes"] if kv_role == "kv_producer" else None
        _decl_dtypes_by_name = (geo["dtypes_by_name"]
                                if kv_role == "kv_producer" else None)
        record_remote_declaration(
            block_size=block_size,
            num_blocks=num_blocks,
            block_lens=blen,
            strides=geo["strides"],
            dtypes=_decl_dtypes,
            dtypes_by_name=_decl_dtypes_by_name,
            engine_id=engine_id,
            source=("local-self-channel" if _decl_dtypes is not None
                    else "local-self"),
        )
        # ★P 侧把**完整声明**发布到旁路文件（真 struct 装不下的 dtype/stride +
        #   全部结构字段）。★为什么连 `block_size`/`num_blocks`/`block_lens` 也发：
        #   **复用路径（零传输）**下真源码在 `_transfer_kv_cache_all_groups`
        #   `:652-657` **直接 return，从不调用 `_get_remote_metadata`** ⟹ D 侧
        #   **根本拿不到** `agent_meta` ⟹ 若要按主人裁定"补齐复用路径校验"
        #   （2026-09-24 选项 A），必须让 D 能从旁路取到 P 的**完整**声明。
        if kv_role == "kv_producer":
            _publish_declaration_sidecar(engine_id, {
                "block_size": block_size,
                "num_blocks": num_blocks,
                "block_lens": blen,
                "dtypes": geo["dtypes"],
                "dtypes_by_name": geo["dtypes_by_name"],
                "strides": geo["strides"],
            })
        if os.environ.get("MOCK_STRUCT_VERBOSE", "0") == "1":
            print(f"[struct] registered pid={os.getpid()} n_layers={n_layers} "
                  f"num_blocks={num_blocks} block_size={block_size} "
                  f"kv_role={kv_role} engine_id={engine_id} "
                  f"blen[:4]={blen[:4]}")
            try:
                import json as _vjson
                print("[struct] decl " + _vjson.dumps({
                    "pid": os.getpid(),
                    "kv_role": str(kv_role),
                    "engine_id": str(engine_id),
                    "n_layers": n_layers,
                    "num_blocks": num_blocks,
                    "block_size": block_size,
                    "block_lens": blen,
                    "dtypes_by_name": geo.get("dtypes_by_name") or {},
                }, ensure_ascii=False, default=str))
            except Exception:  # noqa: BLE001 - 采集尽力而为
                pass
    except Exception as exc:  # noqa: BLE001
        print(f"[struct] register failed: {type(exc).__name__}: {exc}")


def _dtype_sidecar_path(engine_id: Any) -> str:
    """P→D 结构**旁路文件**路径（承载真 struct **装不下**的字段，如 dtype）。

    ★★★**为什么需要旁路**（2026-09-24 主人追问"哪一个环节有问题导致无法满足
      要求"后定的方案）：真源码 `MooncakeAgentMetadata`（`:82-89`）**无 dtype
      字段** —— 这**是**唯一坏掉的环节。但 dtype **可比**：P 侧张量自带
      dtype、D 侧张量也自带 dtype ⟹ 只要把 **P 的 dtype** 送到 D 就能做**真
      P-vs-D 比对**。真 struct 装不下 ⟹ mock 用 shm 文件旁路补这条信息
      （**不改真源码一行**，纯 mock 侧补通道，对齐"mock 补底层设施"口径）。

    ★路径按 `engine_id` 分（多 P/多 D 各异）；落在 `/dev/shm` 便于跨进程 + 自动
      随进程退出清理（真部署里 `/dev/shm` 已有大量 `mock_kv_*` 段，同源做法）。
    """
    base = os.environ.get("MOCK_STRUCT_SIDECAR_DIR", "/dev/shm")
    return os.path.join(base, f"mock_struct_decl_{engine_id}.json")


def _publish_declaration_sidecar(engine_id: Any, decl: dict[str, Any]) -> None:
    """P 侧把**真 struct 装不下**的声明字段（dtype）写进旁路文件（尽力而为）。"""
    if engine_id is None:
        return
    try:
        import json as _json

        path = _dtype_sidecar_path(engine_id)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            # ★写**完整**声明（不只 dtype）—— 复用路径下真源码不取 `agent_meta`
            #   （`:652-657` 直接 return）⟹ D 只能从旁路拿到 P 的全量声明。
            _json.dump({"engine_id": engine_id,
                        "block_size": decl.get("block_size"),
                        "num_blocks": decl.get("num_blocks"),
                        "block_lens": decl.get("block_lens"),
                        "dtypes": decl.get("dtypes"),
                        # ★按层名 dtype 映射（2026-09-29，任务 #194）—— **必须**在此
                        #   透传：本函数是 sidecar 的**唯一落盘点**，字段在此被
                        #   逐一显式取出写入 ⟹ 只改调用点传参而漏改这里，键会被
                        #   静默丢弃（实测踩到：`[SIDECAR-PROBE] has_key=True`
                        #   但落盘无该键 ⟹ D 侧读回 None ⟹ 退回位置口径 ⟹ 假阳性）。
                        "dtypes_by_name": decl.get("dtypes_by_name"),
                        "strides": decl.get("strides")}, f)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 - 旁路失败不阻断主包装
        print(f"[struct] sidecar publish failed: {type(exc).__name__}: {exc}")


def _read_declaration_sidecar(engine_id: Any) -> dict[str, Any]:
    """D 侧读 P 写的旁路文件（拿真 struct 装不下的 dtype/stride）。"""
    if engine_id is None:
        return {}
    try:
        import json as _json

        with open(_dtype_sidecar_path(engine_id), encoding="utf-8") as f:
            return dict(_json.load(f))
    except Exception:  # noqa: BLE001 - 无旁路（同进程/未发布）⟹ 空
        return {}


def _register_remote_from_channel(agent_meta: Any) -> None:
    """从**真控制面通道**收到的 `agent_meta` 登记**对端（P）声明真值**。

    ★★**为什么这里是唯一正确的落点**（主人 2026-09-24 裁定"建跨进程声明通道"）：
    真源码 `_get_remote_metadata`（`:978-1000`）是 **D 侧唯一**能拿到 P 结构声明的
    地方 —— P 的 `KVCacheSendingThread.metadata`（=`MooncakeAgentMetadata`，
    含 `block_lens`/`block_size`/`num_blocks`）经 zmq 发来，D 解出 `agent_meta`。
    但真源码 `:991-992` **只取 `kv_caches_base_addr`/`te_rpc_port`，把结构字段丢弃**
    ⟹ 这是"真 P-vs-D 结构比对缺依据"的根因，也正是 CV7 要补的洞。

    ★★**dtype 经旁路补齐**（2026-09-24 主人追问后）：`agent_meta` 里**没有**
      dtype（真 struct 无该字段）⟹ 从 P 写的**旁路文件**（`_dtype_sidecar_path`）
      取回 P 的 dtype，一并登记为 `remote-channel` 声明 ⟹ D 侧即可做
      **真 P-vs-D dtype 比对**（P 实际 dtype vs D 实际 dtype），**无需**同源自洽。

    ★**不改真源码一行**：只读包装，`agent_meta` 原样传递给原函数。
    """
    try:
        from hardening import record_remote_declaration

        blens = getattr(agent_meta, "block_lens", None)
        engine_id = getattr(agent_meta, "engine_id", None)
        # ★从旁路取 P 的 dtype（真 struct 装不下 ⟹ mock 侧补的通道）
        sidecar = _read_declaration_sidecar(engine_id)
        # ★`block_lens` 优先用 struct 的（真控制面携带），struct 缺则回落旁路
        #   ★★循环F③（#436）：统一扁平口径（P 声明嵌套 `[层][cache]` / sidecar
        #   旁路扁平逐张量 ⟹ 统一扁平避免 CV7 维度① 粒度误报）。
        _blens = _flatten_block_lens(
            blens if blens is not None else sidecar.get("block_lens")
        )
        # ★★按 `session_id` 分桶（2026-09-24 对抗审查 #4）：真源码
        #   `kv_caches_base_addr[engine_id][handshake_port]` 支持**多对端并存**
        #   （`:990-992`）⟹ 不同 P 的声明必须各归各桶，否则后握手者覆盖前者。
        #   ★★循环F③（#438）分桶键修正：`MooncakeAgentMetadata`（`mooncake_
        #   connector.py:96-107` 亲验）**无 `session_id` 字段**（有 `engine_id`/
        #   `te_rpc_port`/`local_ip`/`handshake_port`）⟹ 旧代码
        #   `getattr(agent_meta,"session_id",None)` **恒 None** ⟹ 4 个 PP worker 的
        #   声明全落默认桶互相覆盖 ⟹ CV7 拿到恒最后一个段（PP3=36）⟹ PP 拓扑下
        #   假阳性 `177-vs-36×328`。
        #   ★分桶键改用与真源码 `mooncake_connector.py:805`
        #   `session_id = f"{remote_host}:{remote_transfer_port}"` **同构**的
        #   `f"{local_ip}:{te_rpc_port}"`（`local_ip`=P 监听 ip / `te_rpc_port`=
        #   P 的传输端口；`remote_transfer_port` 正是从 `agent_meta.te_rpc_port`
        #   登记而来 ⟹ 两侧键对同一 P worker 必然一致）。
        _bucket = None
        try:
            _lip = str(getattr(agent_meta, "local_ip", "") or "")
            _tport = getattr(agent_meta, "te_rpc_port", None)
            if _tport is not None:
                _bucket = f"{_lip}:{int(_tport)}"
        except (TypeError, ValueError):  # noqa: BLE001 - 采集尽力而为
            _bucket = None
        record_remote_declaration(
            block_size=(getattr(agent_meta, "block_size", None)
                        if getattr(agent_meta, "block_size", None) is not None
                        else sidecar.get("block_size")),
            num_blocks=(getattr(agent_meta, "num_blocks", None)
                        if getattr(agent_meta, "num_blocks", None) is not None
                        else sidecar.get("num_blocks")),
            block_lens=list(_blens) if _blens is not None else None,
            strides=None,  # ★真 metadata **无 stride 字段**（真源码 `:82-89` 亲验）
            dtypes=sidecar.get("dtypes"),  # ★旁路补齐（P 的 dtype 真值）
            # ★按层名的 dtype 映射（2026-09-29，任务 #194）：CV7 用它做
            #   **按逻辑身份**的 dtype 比对（而非按位置 —— 位置口径会在
            #   一侧层集合变化时整体错位，实测 MTP 层插队致假阳性）。
            dtypes_by_name=sidecar.get("dtypes_by_name"),
            engine_id=engine_id,
            source="remote-channel",
            session_id=_bucket,
        )
        if os.environ.get("MOCK_STRUCT_VERBOSE", "0") == "1":
            n = len(blens) if blens is not None else None
            print(f"[struct] remote-channel 登记 pid={os.getpid()} "
                  f"n_block_lens={n} block_size={getattr(agent_meta, 'block_size', None)} "
                  f"num_blocks={getattr(agent_meta, 'num_blocks', None)}")
    except Exception as exc:  # noqa: BLE001
        print(f"[struct] remote-channel register failed: {type(exc).__name__}: {exc}")


class _RegisteringDecoder:
    """只读 decoder 代理：`decode` 原样委托真 decoder，并**顺带登记** P 声明。

    ★为什么用**代理**而非子类：真 `self.decoder` 是
    `msgspec.msgpack.Decoder(MooncakeAgentMetadata)` 的实例，其类型在构造时已
    固定；子类化需要拿到其类并重新构造（`msgspec` 的 C 扩展类子类化有坑）。
    代理只需实现 `decode`（真源码 `:985` 的**唯一**用点），行为完全一致。

    ★**只读保证**：`decode` 返回值 = 真 decoder 的返回值（逐字节一致）；
    登记失败**不影响**返回值（try/except 兜住）。
    """

    __slots__ = ("_real",)

    def __init__(self, real: Any) -> None:
        self._real = real

    def decode(self, data):  # type: ignore[no-untyped-def]
        meta = self._real.decode(data)
        try:
            _register_remote_from_channel(meta)
        except Exception:  # noqa: BLE001 - 登记失败绝不影响真解码结果
            pass
        return meta

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        # 其余属性（`type` 等）透明委托，保证"行为不变"
        return getattr(self._real, name)


def _req_field(req_meta: Any, key: str) -> Any:
    """从真源码 `req_meta` 取字段，**兼容 dict（真形态）与对象（单测/旧版）**。

    ★真源码 `_transfer_kv_cache_all_groups` 的 `req_meta` 是 **`dict[str, Any]`**
      （`:641`），字段一律下标访问（`:644` `req_meta["local_block_ids"]`、
      `:646` `req_meta["remote_engine_id"]`）。★初版只按属性取 ⟹ 真部署取回
      `None` ⟹ 假阳性（见 `_check_reuse_path` docstring）。
    """
    if isinstance(req_meta, dict):
        return req_meta.get(key)
    return getattr(req_meta, key, None)


def _check_reuse_path(self, req_meta: Any) -> None:
    """★★**复用路径（零传输）的结构校验**（2026-09-24 主人裁定"补齐复用路径"，选项 A）。

    ★**为什么需要**（真源码事实）：`_transfer_kv_cache_all_groups` 在
      `num_local_blocks == 0`（**完全命中前缀缓存**）时于 `:652-657` **直接
      return**，**从不调用 `_get_remote_metadata`** ⟹ D 侧**拿不到** `agent_meta`
      ⟹ 真实部署下这条路径 **结构错位无人把关**。而 D **确实在用自己的 KV**
      （若其块大小/dtype 与 P 声明不符 ⟹ D 拿结构不对的 KV 继续推理 = 主人说的
      "生产出问题就晚了"）。

    ★**信息是否充足**：充足 —— `req_meta` 含 `remote_engine_id`/`handshake_port`；
      P 的**完整声明**由 P 侧发布在**旁路文件**（`_publish_declaration_sidecar`）
      ⟹ D 可读回比对。★**不改真源码一行**：仅**前置**读一次旁路 + 走 CV7。

    ★★★**`req_meta` 是 dict 不是对象**（2026-09-24 验证代理实测抓到的**真缺陷**）：
      真源码签名 = `_transfer_kv_cache_all_groups(self, req_meta: dict[str, Any])`
      （`:641`），字段一律**下标**访问：`req_meta["remote_engine_id"]`（`:646`）、
      `req_meta["local_block_ids"]`（`:644`）。初版按**属性**取（`getattr(...)`）⟹
      真部署下取回 `None` ⟹ 旁路 key 错 ⟹ **恒"验不到"⟹ 恒 FAIL（假阳性）**，
      而单测因自造"属性对象 `_ReqMeta`"**照样全绿**。★已改为**同时兼容 dict 与
      对象**（`_req_field` 辅助）并用**真形态 dict** 测试。

    Args:
        self: 真 `KVCacheRecvingThread` 实例（用其 `engine_id`）。
        req_meta: 真源码 `req_meta` **dict**（含 `remote_engine_id`/`local_block_ids`）。
    """
    try:
        # ★从 req_meta（真形态 = dict）取本地块号；兼容对象形态（单测/旧版）
        local_block_ids = _req_field(req_meta, "local_block_ids")
        n_local = sum(len(g) for g in (local_block_ids or []))
        if n_local != 0:
            return  # 有传输 ⟹ 走正常传输路径的 CV7（不重复判）
        import hardening  # noqa: PLC0415
        from hardening import (  # noqa: PLC0415
            cv7_structure,
            get_local_structure,
            record_remote_declaration,
        )

        # ★D 从旁路取 P 的**完整**声明（真源码此路径不取 agent_meta ⟹ mock 补）
        remote_engine_id = _req_field(req_meta, "remote_engine_id")
        sidecar = _read_declaration_sidecar(remote_engine_id)
        if not sidecar:
            # ★无旁路 ⟹ 无法证明 ⟹ 按**强校验**口径报"验不到 = 不通过"
            record_remote_declaration(source="remote-channel")  # 留空声明
        else:
            record_remote_declaration(
                block_size=sidecar.get("block_size"),
                num_blocks=sidecar.get("num_blocks"),
                # ★★循环F③（#436）：sidecar 旁路也统一扁平（P 发布已扁平，但
                #   防御旧 sidecar/第三方未扁平）。
                block_lens=_flatten_block_lens(sidecar.get("block_lens")),
                strides=None,
                dtypes=sidecar.get("dtypes"),
                # ★按层名 dtype 映射（2026-09-29，任务 #194）—— 复用路径同样
                #   按逻辑身份比对，避免位置口径的假阳性（同正常传输路径）。
                dtypes_by_name=sidecar.get("dtypes_by_name"),
                engine_id=remote_engine_id,
                source="remote-channel",
            )
        _local = get_local_structure()
        # D 侧（接收侧）⟹ 角色判据优先用真源码 `kv_role`
        _role = _local.get("kv_role")
        _is_receiver = (_role == "kv_consumer") if _role in ("kv_consumer", "kv_producer") \
            else True
        cv7_structure(remote=hardening.get_remote_declaration(),
                      local=_local, local_is_receiver=_is_receiver)
        if os.environ.get("MOCK_STRUCT_VERBOSE", "0") == "1":
            print(f"[struct] reuse-path 校验已执行 pid={os.getpid()} "
                  f"engine_id={getattr(self, 'engine_id', None)} "
                  f"remote_engine_id={remote_engine_id}")
    except Exception as exc:  # noqa: BLE001 - 校验失败不阻断真调用
        print(f"[struct] reuse-path check 异常: {type(exc).__name__}: {exc}")


def _install_reuse_probe(recv_cls: Any) -> None:
    """包装 `KVCacheRecvingThread._transfer_kv_cache_all_groups`（只读前置校验）。

    ★为什么包这个方法：复用路径的 `return`（`:652-657`）**就在它体内**；在**前置**
      处判 `num_local_blocks==0` 即可捕获该路径（真源码 `:607` 是唯一调用点）。
    """
    if recv_cls is None or getattr(recv_cls, "_struct_reuse_wrapped", False):
        return
    orig = getattr(recv_cls, "_transfer_kv_cache_all_groups", None)
    if orig is None:
        print("[struct] 未找到 _transfer_kv_cache_all_groups（真源码改版？）⟹ 复用路径校验未装")
        return

    def _wrapped(self, *a, **kw):  # type: ignore[no-untyped-def]
        # ★真签名只有一个入参：`(self, req_meta: dict)`（真源码 `:641`）——
        #   `local_block_ids`/`remote_engine_id` **都在 req_meta dict 里**
        #   （`:644`/`:646`），**不是**位置参数。初版按位置取 `a[1]` ⟹ 真部署
        #   取不到（IndexError 被吞）⟹ 复用校验**静默失效**。
        try:
            _check_reuse_path(self, a[0] if a else kw.get("req_meta"))
        except Exception:  # noqa: BLE001
            pass
        return orig(self, *a, **kw)

    _wrapped._struct_reuse_wrapped = True  # type: ignore[attr-defined]
    _wrapped._mock_orig = orig             # type: ignore[attr-defined]
    recv_cls._transfer_kv_cache_all_groups = _wrapped
    recv_cls._struct_reuse_wrapped = True  # type: ignore[attr-defined]


def _candidate_kv2p2_modules() -> list[str]:
    """kv_p2p 连接器候选模块路径（2026-10-20 C48-SMG 形态扩展）。

    ★为什么改成候选列表：mock 已支持 `MOCK_KV_CONNECTOR` 多形态（hybrid/plain），
      各有**同名**类（`MooncakeConnectorWorker`/`KVCacheRecvingThread`）但**不同模块**：
      - `mooncake_hybrid_connector.py`（hybrid 版，137 形态）
      - `mooncake_connector.py`（plain 版 = `MooncakeConnectorV1`，C48-SMG 形态）
      结构登记器（CV7 强校验）**此前只装 hybrid 版** ⟹ plain 版跑 C48-SMG 时
      **结构声明/跨进程通道静默不装**（最坏 silent，docs/50-46 §4-A）。
      C48-SMG 形态驱动：`MOCK_KV_CONNECTOR=c48smg`（MultiConnector 顶层内嵌
      `MooncakeConnectorV1` 子连接器 = 裸 plain 流程）⟹ 必须把 plain 版也装上。
    ★为什么用 `sys.modules` 探测而非全部无条件 import：两个模块会各自
      `import vllm`（本机缺包 ⟹ 触发重依赖导入报错）⟹ 用「已加载才探」的
      **惰性**策略；真部署容器里实际用哪个模块，它必已被 `import` 进
      `sys.modules`。
    """
    out: list[str] = []
    for modname in (
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector",
    ):
        if modname in sys.modules:
            out.append(modname)
    return out


def _import_recving_thread() -> Any:
    """取真接收线程类 `KVCacheRecvingThread`（跨进程声明通道的**真正宿主**）。

    ★★★**为什么必须是这个类**（2026-09-24 ast 亲验）：`self.decoder` 的赋值
    （`:434`）与使用（`:985`）**都在 `KVCacheRecvingThread`（`:365`）里**；
    `MooncakeConnectorWorker`（`:1502`）**全类没有 `self.decoder`**。

    ★诚实降级：类名/导入失败时返回 None（打日志不炸，主包装照常工作 ——
    同进程自洽校验不受影响）。

    ★2026-10-20（C48-SMG）：候选模块 = kv_p2p hybrid + plain 两版（同名类、
      不同模块）。返回**第一个能导入的**（同版本环境实际只会加载一个形态）。
    """
    for modname in _candidate_kv2p2_modules():
        try:
            mod = sys.modules.get(modname)
            if mod is None:
                continue
            cls = getattr(mod, "KVCacheRecvingThread", None)
            if cls is not None:
                return cls
        except Exception as exc:  # noqa: BLE001
            print(f"[struct] {modname}.KVCacheRecvingThread 取类失败: "
                  f"{type(exc).__name__}: {exc}")
    print("[struct] KVCacheRecvingThread import 失败（无已加载的 kv_p2p 模块）")
    return None


def _wrap_recv_init(recv_cls: type) -> None:
    """幂等包装 `KVCacheRecvingThread.__init__`：实例构造后把 `self.decoder` 换成
    `_RegisteringDecoder`（只读代理，登记对端 `agent_meta` 声明 = "remote-channel"）。

    类标记 `_struct_meta_wrapped` 保证幂等；函数标记 `_struct_wrapped` 防嵌套包装。
    """
    if getattr(recv_cls, "_struct_meta_wrapped", False):
        return
    recv_cls._struct_meta_wrapped = True  # type: ignore[attr-defined]
    orig_init = recv_cls.__init__
    if getattr(orig_init, "_struct_wrapped", False):
        return

    def _wrap_init(self, *a, **kw):  # type: ignore[no-untyped-def]
        orig_init(self, *a, **kw)          # ★原样构造（decoder 已就位）
        try:
            real_dec = getattr(self, "decoder", None)
            if real_dec is not None and not isinstance(real_dec, _RegisteringDecoder):
                self.decoder = _RegisteringDecoder(real_dec)
        except Exception as exc:  # noqa: BLE001
            print(f"[struct] decoder 包装跳过: {type(exc).__name__}: {exc}")

    _wrap_init._struct_wrapped = True      # type: ignore[attr-defined]
    _wrap_init._mock_orig = orig_init      # type: ignore[attr-defined]
    recv_cls.__init__ = _wrap_init


def _install_probe() -> None:
    """包装 kv_p2p `MooncakeConnectorWorker.register_kv_caches` + `KVCacheRecvingThread.__init__`（均只读）。

    ★2026-10-20（C48-SMG 形态扩展）：宿主模块从**写死 hybrid** 改为**按已加载的
      候选模块遍历**（`_candidate_kv2p2_modules`：hybrid 版 + plain 版）。同一版本
      环境实际只会加载一个形态（`MOCK_KV_CONNECTOR` 唯一），故遍历装同一组包装
      是幂等的；plain 版（`MooncakeConnectorV1`）跑 C48-SMG 时结构校验不再静默失效。
    """
    global _REGISTERED
    mods = _candidate_kv2p2_modules()
    if not mods:
        if not _REGISTERED:
            print("[struct] 无已加载的 kv_p2p 模块 ⟹ 结构登记器未装（MOCK_VALIDATE=1 但形态未启用）")
        return
    for modname in mods:
        try:
            mod = sys.modules.get(modname)
            if mod is None:
                continue
            if os.environ.get("MOCK_STRUCT_VERBOSE", "0") == "1":
                print(f"[struct] probe cand={modname} "
                      f"worker={hasattr(mod, 'MooncakeConnectorWorker')} "
                      f"recv={hasattr(mod, 'KVCacheRecvingThread')}")
            worker_cls = getattr(mod, "MooncakeConnectorWorker", None)
            if worker_cls is None:
                continue
            orig = getattr(worker_cls, "register_kv_caches", None)
            if orig is None:
                continue
            if getattr(orig, "_struct_wrapped", False):
                continue
            def _wrapped(self, kv_caches, _orig=orig):  # type: ignore[no-untyped-def]
                _register(self, kv_caches)          # ★先登记（原函数还会算几何）
                ret = _orig(self, kv_caches)        # ★原样调用（不改行为）
                _register(self, kv_caches)          # ★再登记一次（几何已算好）
                return ret
            _wrapped._struct_wrapped = True      # type: ignore[attr-defined]
            _wrapped._mock_orig = orig           # type: ignore[attr-defined]
            worker_cls.register_kv_caches = _wrapped
        except Exception as exc:  # noqa: BLE001
            print(f"[struct] {modname} worker 包装失败: {type(exc).__name__}: {exc}")

    # ★★循环 D（2026-10-21）：跨进程声明通道的宿主 `KVCacheRecvingThread` 也按
    #   **每个候选**幂等补装（不闩首个）。C48-SMG 曾出现"首个候选已装、真运行模块
    #   （plain）后加载 ⟹ 其 worker/channel 永远漏包装" ⟹ 每次调用都重扫新出现的
    #   候选，幂等（`_struct_wrapped`/`_struct_meta_wrapped` 类标记）。
    for modname in mods:
        try:
            mod = sys.modules.get(modname)
            if mod is None:
                continue
            recv_cls = getattr(mod, "KVCacheRecvingThread", None)
            if recv_cls is not None and not getattr(recv_cls, "_struct_meta_wrapped", False):
                _wrap_recv_init(recv_cls)
        except Exception as exc:  # noqa: BLE001
            print(f"[struct] {modname} recv 通道包装失败: {type(exc).__name__}: {exc}")

    # ★一次性部分（复用路径探头 + 闩 + 已装）只执行一次
    if _REGISTERED:
        return

    # ★★跨进程声明通道（2026-09-24，主人裁定"建跨进程通道"）：接住 D 侧解出的
    #   `agent_meta`。
    #
    #   ★★★**宿主类是 `KVCacheRecvingThread`，不是 `MooncakeConnectorWorker`**
    #   （2026-09-24 ast 静态核验修正 —— 初版按"`_get_remote_metadata` 在该文件里"
    #   就包装了 `MooncakeConnectorWorker`，**错了**）：
    #     亲验 ast：`_get_remote_metadata` 与 `self.decoder` 赋值
    #     **同属 `class KVCacheRecvingThread`**；`MooncakeConnectorWorker`
    #     **全类无 `self.decoder`**（ast 全量扫描其方法体）。
    #   ⟹ 必须包装 **`KVCacheRecvingThread.__init__`** 才能让它自己的 `decoder`
    #     变成登记代理（`self.decoder` 全文件仅 `:434`（Store）/ `:985`（Load）
    #     两处，亲验）。
    #
    #   ★为何用"替换实例 decoder"而非包装 `_get_remote_metadata`：后者返回 `None`
    #     （只填 `self.*`）⟹ 从其返回值拿不到 `agent_meta`；为拿它重发一次请求会
    #     多一次网络往返。

    # ★★复用路径（零传输）校验探头（2026-09-24 主人裁定"补齐复用路径"，选项 A）：
    #   真源码 `_transfer_kv_cache_all_groups` 在 `num_local_blocks==0` 时
    #   **直接 return，从不取 agent_meta** ⟹ 需**前置**判该路径并补校验。
    _install_reuse_probe(_import_recving_thread())

    _REGISTERED = True
    print("[struct] KV 结构登记器已装（MOCK_VALIDATE=1，含跨进程声明通道 + 复用路径校验）")


_STORE_REGISTERED = False


def _install_store_probe() -> None:
    """★2026-10-20（C48-SMG）：包装 `AscendStoreConnector.register_kv_caches`（只读登记）。

    C48-SMG 形态的 KV JSON 顶层是 `MultiConnector{AscendStoreConnector, ...}`（P 侧
    store 写/读 = `consumer_is_to_load/put=true`）。AscendStoreConnector
    （`ascend_store_connector.py:76`，`register_kv_caches:206` 转发给
    `self.connector_worker`）也**自带张量字典入参** ⟹ 挂 `:206` 一层只读登记即可让
    `_register` 收到本端结构（`getattr` 兜底：store 连接器未必有 `block_size` 等
    kv_p2p 属性 ⟹ 计为 None ⟹ 由 CV7 强校验口径判定）。

    ★只读：包装不改行为；失败仅打日志不爆破引擎。
    """
    global _STORE_REGISTERED
    if _STORE_REGISTERED:
        return
    # ★惰性（与 `_candidate_kv2p2_modules` **完全同策略**，2026-10-20 亲验：
    #   `import_module` 非惰性 import 在本机干净子进程会连带拉 torch/CUDA 报错
    #   污染 argv 捕获 ⟹ 回归门 15 FAIL ⟹ 改纯 `sys.modules` 探测）。
    #   真部署容器里，connector 实现（AscendStoreConnector）必被
    #   `KVConnectorFactory`/vllm-ascend import 进 `sys.modules`；未加载=未启用=跳过。
    modname = ("vllm_ascend.distributed.kv_transfer.kv_pool"
               ".ascend_store.ascend_store_connector")
    mod = sys.modules.get(modname)
    if mod is None:
        return
    AscendStoreConnector = getattr(mod, "AscendStoreConnector", None)
    if AscendStoreConnector is None:
        print("[struct] AscendStoreConnector 类缺失（store 登记未装）")
        return
    orig = getattr(AscendStoreConnector, "register_kv_caches", None)
    if orig is None:
        return
    if getattr(orig, "_struct_wrapped", False):
        _STORE_REGISTERED = True
        return

    def _wrapped(self, kv_caches):  # type: ignore[no-untyped-def]
        _register(self, kv_caches)
        ret = orig(self, kv_caches)
        _register(self, kv_caches)
        return ret

    _wrapped._struct_wrapped = True      # type: ignore[attr-defined]
    _wrapped._mock_orig = orig           # type: ignore[attr-defined]
    AscendStoreConnector.register_kv_caches = _wrapped
    _STORE_REGISTERED = True
    print("[struct] AscendStoreConnector 结构登记已装（C48-SMG store 形态）")


# ============================================================
# ★★档3：offload（CPU↔NPU）通路的**段几何登记**（2026-09-24 主人决策补齐）
# ============================================================
#
# 背景：PD 分离 + CPU offload 时，KV 另有**本机 NPU↔CPU 换入换出**通路
#   （`SimpleCPUOffloadNPUWorker`），其校验钩子此前是**空桩**（`p4_ops.cv1_batch`
#   恒返 True）⟹ 主人质疑"vllm 在 offload 环节出 bug 时 mock 抓不到"。
#
# ★真源码判据来源（`npu_mem_ops.py:36 build_params` / `:64 copy_blocks`）：
#     src_bases[i] = src_caches[i].data_ptr()
#     bpb[i]       = src_caches[i].stride(0) * el
#     ptr(i, blk)  = base[i] + blk * bpb[i]      # 传给 swap_blocks_batch
#   ⟹ 本登记器在 offload worker `register_kv_caches` **现场**（算子已算好
#     `unique_caches` / `cpu_kv_caches`）截获**段几何 + 张量对象**，
#     供 `cv4_batch_addressing`（档1 地址）与 `cv1_offload`（档2 内容）判据用。
#
# ★为什么按 side（src/dst）分槽：`build_params(npu_caches, cpu_caches, DIRECTION_D2H)`
#   与 `build_params(cpu_caches, npu_caches, DIRECTION_H2D)` 生成**两套**基址表
#   （`copy_backend.py:59-60` 预建 `_store_params`(D2H) / `_load_params`(H2D)）
#   ⟹ src/dst 两侧基址不同，必须分开登记。

_OFFLOAD_REGISTERED = False


def _register_offload_segments(worker) -> None:
    """从 offload worker 实例读取段几何并登记（src=CPU 侧 / dst=NPU 侧，双向各登一次）。

    ★只读：仅读属性，不改 worker 状态。
    """
    try:
        import hardening as _mv

        gpu = getattr(worker, "gpu_kv_caches", None)
        cpu = getattr(worker, "cpu_kv_caches", None)
        if not gpu or not cpu:
            return

        def _segs(caches):
            out = []
            for name, t in caches.items():
                try:
                    bpb = int(t.stride(0)) * int(t.element_size())
                    base = int(t.data_ptr())
                    nb = int(t.shape[0])
                except Exception:  # noqa: BLE001
                    continue
                out.append({"name": name, "base": base, "bpb": bpb,
                            "num_blocks": nb, "tensor": t})
            return out

        # ★方向语义（真源码 0=H2D / 1=D2H）：H2D 时 src=CPU/dst=NPU；
        #   D2H 时 src=NPU/dst=CPU。两侧各登一次，`cv1_offload` 只按 side 取。
        _mv.record_offload_segments("src", _segs(cpu))   # H2D 的源 = CPU
        _mv.record_offload_segments("dst", _segs(gpu))   # H2D 的目标 = NPU
        # ★D2H 的源=NPU / 目标=CPU：因 `cv1_offload` 按 direction 已无法二分，
        #   这里额外登记一份镜像槽（`src_npu` / `dst_cpu`），由 p4_ops 侧按
        #   direction 选择。见 `p4_ops.on_swap_blocks_batch` 注。
        _mv.record_offload_segments("src_npu", _segs(gpu))
        _mv.record_offload_segments("dst_cpu", _segs(cpu))
    except Exception as exc:  # noqa: BLE001
        print(f"[struct] offload 段登记跳过: {type(exc).__name__}: {exc}")


def _install_offload_probe() -> None:
    """包装 `SimpleCPUOffloadNPUWorker.register_kv_caches`（只读）。

    ★宿主类判定（沿用 CV7 的 ast 教训：**按源码核验类名，不按文件猜**）：
      `register_kv_caches` 属 **`SimpleCPUOffloadNPUWorker`**。
      本包装**只在 import 成功时生效**（本机无 vllm 包 ⟹ 静默跳过，不影响单测）。

    ★候选模块路径**按上游版本线追加**（2026-10-10，v0.30 适配；只追加不改旧，
      保持 v0.23 / v0.30 **双版本兼容**）：
      - v0.23：`vllm_ascend.simple_kv_offload.worker`
      - **v0.30：`vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker`**
        （上游把 ascend offload 子树从 `simple_kv_offload/` 搬到
        `distributed/kv_transfer/kv_pool/kv_offload/simple/`，`SimpleCPUOffloadNPUWorker`
        定义在新 `worker.py:57`；★vllm 侧 `v1/simple_kv_offload/worker.py` 在 v0.30
        **只有** `SimpleCPUOffloadWorker`，**无** NPU 子类 ⟹ 靠该候选兜底已失效）
    """
    global _OFFLOAD_REGISTERED
    if _OFFLOAD_REGISTERED:
        return
    cls = None
    for modpath in (
        "vllm_ascend.simple_kv_offload.worker",                          # v0.23
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.simple.worker",  # v0.30
        "vllm.v1.simple_kv_offload.worker",                              # 兜底（v0.23/v0.30 均无 NPU 子类）
    ):
        try:
            mod = __import__(modpath, fromlist=["SimpleCPUOffloadNPUWorker"])
            cls = getattr(mod, "SimpleCPUOffloadNPUWorker", None)
            if cls is not None:
                break
        except Exception:  # noqa: BLE001
            continue
    if cls is None:
        return
    orig = cls.register_kv_caches
    if getattr(orig, "_struct_wrapped", False):
        _OFFLOAD_REGISTERED = True
        return

    def _wrapped(self, kv_caches):  # type: ignore[no-untyped-def]
        ret = orig(self, kv_caches)          # ★原样调用（几何已算好）
        _register_offload_segments(self)     # ★只读登记段几何 + 张量对象
        return ret

    _wrapped._struct_wrapped = True      # type: ignore[attr-defined]
    _wrapped._mock_orig = orig           # type: ignore[attr-defined]
    cls.register_kv_caches = _wrapped
    _OFFLOAD_REGISTERED = True
