"""F3：P/D 传输契约校验（SC7，★主人痛点：P/D 分离场景 KV 乱码）。

**乱码的两个环节分工**（doc 35 §0.1.1 + doc 37 §6 F3）：

| 环节 | 任务 | 内容 | 实施阶段 |
|---|---|---|---|
| **SC7（本模块）** | F3 | 传输链路**正常路径**的 CV1/CV2/CV3 校验（身份集合 / 身份映射 / 顺序） | **本阶段建调用点；实装在阶段 5（H2/H3/H4）** |
| CP54/CP55 | I4 | 注入**错位/时序错乱** → 由校验器显式 raise | 下个迭代 |

**★本阶段为何只能"占位返回 True"**（doc 50-04 §0 明确）：
CV1/CV2/CV3 的**真实校验算法**在阶段 5 的 H2/H3/H4 才实装。本阶段只做两件事：

1. **建调用点**：把校验挂到 F2 的 `batch_transfer_*` 上（传输时自动触发）
2. **占位语义**：正常路径返回 True（不误报）；异常路径的 raise 留待阶段 5

**★关键设计（防"占位变哑巴"）**：占位**必须可被替换**——阶段 5 实装时替换
:data:`_VALIDATORS` 里的三元素即可生效，**无需改校验器签名**。为此：

- 三个校验函数签名固定为 ``(src_blocks, dst_blocks, sizes, ctx=None) -> bool``
- 校验失败统一 raise :class:`ValidationError`（阶段 5 复用同一异常类）
- 调用点 :func:`on_transfer` 在 :data:`_HOOK_ENABLED` 为真时**总是**调三个校验器
  ⟹ 阶段 5 装上真校验器后**立即生效**，无需改调用链

**★★A3 修正（2026-09-18 对抗审查 CONFIRMED，主代理一审 + 真源码核对）**：

原设计的"**不改任何调用点代码**"承诺**是错的、已作废**。原因（亲验真源码）：

CV2（身份映射一致性）要比较 block 的 ``(layer_index, block_id)`` 身份，而
:func:`on_transfer` 收到的是**地址 int**（`fake_engine.py` 传 `int(src)`）。
地址 → 身份的反解需要 ``block_len`` / ``block_stride``，而这两者在真源码里是
**connector 的实例属性**：

```
mooncake_hybrid_connector.py:402-403
    self.block_len_per_addr = block_len_per_addr
    self.block_stride_per_addr = block_stride_per_addr
mooncake_hybrid_connector.py:692-696
    block_len = self.block_len_per_addr[k]
    block_stride = self.block_stride_per_addr[k]
    src = src_layer_base_addr + local_block_id[0] * block_stride
```

⟹ **它们不在传输 API 的参数里**（`batch_transfer_sync_read(session_id, src_list,
dst_list, length_list)` 只有 4 参）。若阶段 5 的 CV2 要真反解身份，
**必须扩展调用点把 stride 上下文送进来**——"不改调用点"做不到。

**本阶段的对策（已实装）**：给三个校验器和 :func:`on_transfer` 加**可选
`ctx` 参数**（默认 ``None``，向后兼容），并在 :data:`_VALIDATORS` 签名上固定它。
阶段 5 只需：
1. 在真调用点把 ``{"block_len": ..., "block_stride": ..., "layer_base_addrs": ...}``
   作为 ``ctx`` 传入（**这属于"扩展"而非"重写"**，且只动 F2 的 mock 侧一处）；
2. 替换 :data:`_VALIDATORS` 三元素为真算法。
⟹ 承诺修正为"**只需扩展 ctx 传参 + 替换校验器，不需改校验逻辑的调用链**"。

**★"身份"的定义（CV2 的核心，SC7 乱码根因）**：
真源码在 `mooncake_hybrid_connector.py:695-700` 把 block **地址**算成
``src = src_layer_base_addr + local_block_id * block_stride``，
``dst = dst_layer_base_addr + remote_block_id * block_stride``。

⟹ **block 身份 = `(layer_index, block_id)`**。乱码的根本机理是
"P 端卸载的 block 身份" ≠ "D 端加载的 block 身份"（错位写入）。
本模块的 :func:`block_identity` 提供该身份的**统一构造口径**，
供阶段 5 的三个校验器共用（避免口径不一导致误报）。
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Sequence

__all__ = [
    "ValidationError", "block_identity", "on_transfer",
    "cv1_move", "cv2_identity", "cv3_order", "cv4_addressing",
    "install_validators", "get_transfer_seq", "reset",
    "install_content_validator", "get_content_validator",
    "reset_content_validator",
]

_HOOK_ENABLED = True
_LOCK = threading.Lock()

# ★传输顺序流水（CV3 依据）：每次 on_transfer 追加一条
_TRANSFER_SEQ: list[tuple[str, str, int]] = []


class ValidationError(RuntimeError):
    """契约违例（阶段 5 的 CV1/CV2/CV3 实装后统一 raise 此异常）。

    继承 ``RuntimeError``：真源码的传输失败路径（`mooncake_hybrid_connector.py:712`
    ``raise RuntimeError("Mooncake transfer failed...")``）也是 RuntimeError
    ⟹ 上层的异常处理分支**无需为 mock 改代码**（Python 业务逻辑 0 修改）。
    """


def block_identity(entry: Any) -> tuple[Any, Any]:
    """从一条 block 记录里抽取**统一口径的身份** ``(layer_index, block_id)``。

    支持三种输入形态（覆盖真源码与 mock 记账的全部可能）：

    - ``(layer_index, block_id)`` 二元组 → 原样
    - ``dict`` 含 ``"layer"``/``"layer_index"`` 与 ``"block_id"``/``"block"``
    - 其它 → ``(None, entry)``（退化形态，身份即自身）

    ★为什么口径要统一：CV2（身份映射一致性）要比较**P 卸载**与**D 加载**两边的身份。
    若两边用不同口径（一边是元组、一边是 dict），比较必然不相等 ⟹ 误报乱码。
    """
    if isinstance(entry, tuple) and len(entry) == 2:
        return (entry[0], entry[1])
    if isinstance(entry, dict):
        layer = entry.get("layer_index", entry.get("layer"))
        block = entry.get("block_id", entry.get("block"))
        return (layer, block)
    return (None, entry)


def _entries_to_ids(blocks: Sequence[Any]) -> set[tuple[Any, Any]]:
    return {block_identity(b) for b in blocks}


# ---------- CV1 / CV2 / CV3（★本阶段为占位，阶段 5 实装算法）----------

def cv1_move(src_blocks: Sequence[Any], dst_blocks: Sequence[Any],
             sizes: Sequence[int], ctx: dict[str, Any] | None = None) -> bool:
    """CV1：**源集合 == 目标集合**（传输不丢块、不多块）。

    ★占位（阶段 5 实装）：本阶段只做**形状检查**（三序列等长），不判集合相等。

    阶段 5 实装后的语义：``_entries_to_ids(src) == _entries_to_ids(dst)`` 且
    ``len(src) == len(sizes)``，否则 raise :class:`ValidationError`。

    Args:
        ctx: ★A3 修正新增——传输上下文（``block_len`` / ``block_stride`` /
            ``layer_base_addrs`` 等）。阶段 5 的 CV1 若要判"集合同一性"，
            需用它把地址反解成身份。本阶段占位不用。
    """
    if len(src_blocks) != len(dst_blocks):
        raise ValidationError(
            f"CV1 源/目标块数不一致: {len(src_blocks)} != {len(dst_blocks)}"
        )
    if len(src_blocks) != len(sizes):
        raise ValidationError(
            f"CV1 块数与长度数不一致: {len(src_blocks)} != {len(sizes)}"
        )
    return True


def cv2_identity(src_blocks: Sequence[Any], dst_blocks: Sequence[Any],
                 ctx: dict[str, Any] | None = None) -> bool:
    """CV2：**P 卸载时的 block 身份 == D 加载时的 block 身份**（乱码根因校验）。

    ★占位（阶段 5 实装）：本阶段**只验形状**，不比较身份集合。

    ★为什么不现在就比较（A3 亲验结论，2026-09-18）：mock 的 ``_transfer_log``
    记的是**地址**（``src``/``dst`` 是 int），而真身份的
    ``layer_index``/``block_id`` 需从地址**反解**——依赖 ``block_stride``。
    真源码里 stride 是 connector **实例属性**（`mooncake_hybrid_connector.py:403`
    ``self.block_stride_per_addr``），**不在传输 API 参数中**
    （`:692-696` 才把它算进地址）。

    ⟹ 本阶段**无 stride 上下文** ⟹ 无法反解 ⟹ 强行比较只会产生假阳性。
    阶段 5 的 H3 需把 stride 经 ``ctx`` 传进来（**本阶段已把 ``ctx`` 通道备好**），
    再实装身份比较。
    """
    if len(src_blocks) != len(dst_blocks):
        raise ValidationError(
            f"CV2 源/目标块数不一致: {len(src_blocks)} != {len(dst_blocks)}"
        )
    return True


def cv3_order(transfer_seq: Sequence[Any],
              ctx: dict[str, Any] | None = None) -> bool:
    """CV3：**传输顺序**（末尾 transpose 前必须完成全部 block 传输）。

    ★占位（阶段 5 实装）：本阶段只验"序列是 list 且元素格式合法"。

    阶段 5 实装后的语义：校验 ``transfer_seq`` 里 block 的 layer 单调性 +
    "全部 layer 传完才允许 transpose"（真源码 `mooncake_hybrid_connector.py:849`
    的 ``is_kv_transfer_end`` 门控）。
    """
    for item in transfer_seq:
        if not isinstance(item, (tuple, list)) or len(item) < 3:
            raise ValidationError(f"CV3 传输序记录格式非法: {item!r}")
    return True


# 可替换校验器表（阶段 5 实装时只换这里）
# ★签名固定为 `(src, dst, sizes, ctx=None)` / `(seq, ctx=None)`——见 cv1/cv2/cv3。
# ★CV4b 的占位（I4）：**恒返 True**（正常路径不误报）。真算法由
#   `mock_validate.cv4_addressing` 经 `install_validators` 替换进来。
def cv4_addressing(dst_blocks, src_blocks=None, ctx=None, **kwargs) -> bool:  # noqa: ANN001
    """CV4b 占位：地址段校验（真算法见 `mock_validate.cv4_addressing`）。"""
    return True


_VALIDATORS: dict[str, Callable[..., bool]] = {
    "cv1_move": cv1_move,
    "cv2_identity": cv2_identity,
    "cv3_order": cv3_order,
    "cv4_addressing": cv4_addressing,
}

# ★★CV1-内容（P0-1 / L4）：KV 真搬的**字节内容**校验 —— **独立可选挂点**。
#
# ★为什么**不能**塞进上面的 `_VALIDATORS` 四元素：`on_transfer` 的入参是
#   **地址表**（`src_blocks`/`dst_blocks`/`sizes` 全是 int），**根本不含字节内容**。
#   内容比对只能在 **`fake_engine` 真搬的现场**（`_do_move` 之前取源指纹、
#   之后取目标指纹）完成 —— 那是唯一能拿到真 buffer 的地方
#   （`fake_engine._buf_of` 白名单，防裸读假地址段错误）。
#
# ⟹ 本挂点只登记"内容校验的能力"（默认 None = 未装，行为与无内容校验**完全一致**）。
#   装上后由引擎按 `get_content_validator()` 取用。契约 1（默认关）在此同样成立。
_CONTENT_VALIDATOR: Callable[..., bool] | None = None


def install_content_validator(fn: Callable[..., bool] | None) -> None:
    """登记 CV1-内容校验器（`mock_validate.install()` 调用；传 ``None`` 可卸载）。

    与 :func:`install_validators` 的区别：后者替换 `on_transfer` 链上的四元素
    （每次传输必调）；本函数登记的是**引擎按需调用**的可选挂点（因内容不在
    `on_transfer` 入参里）。两者**互不影响**。
    """
    global _CONTENT_VALIDATOR
    _CONTENT_VALIDATOR = fn


def get_content_validator() -> Callable[..., bool] | None:
    """取已登记的内容校验器（未装返 ``None`` ⟹ 引擎跳过内容比对，不误报）。"""
    return _CONTENT_VALIDATOR


def reset_content_validator() -> None:
    """卸载内容校验器（仅供测试隔离）。"""
    global _CONTENT_VALIDATOR
    _CONTENT_VALIDATOR = None


# ★CV7-结构（2026-09-23，主人要求强校验）：与内容挂点**同构**——KV 的
#   **格式/结构/布局**（dtype/shape/stride/层数/block_lens）**不在** `on_transfer`
#   的地址表里 ⟹ 同走独立可选挂点，由引擎在**传输现场**（P 声明 + D 实际都齐时）调用。
# ⟹ 默认 None = 未装，行为与无结构校验**完全一致**（契约 1 在此同样成立）。
_STRUCTURE_VALIDATOR: Callable[..., bool] | None = None


def install_structure_validator(fn: Callable[..., bool] | None) -> None:
    """登记 CV7-结构校验器（`mock_validate.install()` 调用；传 ``None`` 卸载）。"""
    global _STRUCTURE_VALIDATOR
    _STRUCTURE_VALIDATOR = fn


def get_structure_validator() -> Callable[..., bool] | None:
    """取已登记的结构校验器（未装返 ``None`` ⟹ 引擎跳过结构比对，不误报）。"""
    return _STRUCTURE_VALIDATOR


def reset_structure_validator() -> None:
    """卸载结构校验器（仅供测试隔离）。"""
    global _STRUCTURE_VALIDATOR
    _STRUCTURE_VALIDATOR = None


def install_validators(**validators: Callable[..., bool]) -> None:
    """阶段 5 用：替换占位校验器为真实算法。

    ★A3 修正后承诺（原"不改任何调用点"已作废，见模块头注）：
    阶段 5 需做**两件事**——① 在真调用点把 stride 上下文经 ``ctx`` 传入
    （**扩展**，非重写）；② 替换本表三元素。校验器的**调用链**无需改动。

    Args:
        **validators: 形如 ``cv1_move=<真函数>`` / ``cv2_identity=<真函数>`` /
            ``cv3_order=<真函数>``。签名必须接受 ``(src, dst, sizes, ctx=None)``
            或 ``(seq, ctx=None)``。未知 key 会 raise（防拼写错静默生效失败）。
    """
    unknown = [k for k in validators if k not in _VALIDATORS]
    if unknown:
        raise KeyError(f"未知校验器名: {unknown}；合法名: {list(_VALIDATORS)}")
    _VALIDATORS.update(validators)


# ---------- 传输钩子（挂在 F2 的 batch_transfer_* 上）----------

def on_transfer(session_id: Any, src_blocks: Sequence[Any],
                dst_blocks: Sequence[Any], sizes: Sequence[int],
                ctx: dict[str, Any] | None = None) -> bool:
    """F3 传输钩子：每笔传输都被三个校验器检查一遍。

    调用点（F2 的 `MockTransferEngine._record` 之后）保证：
    **任何** ``batch_transfer_sync_read/write`` / ``transfer_sync`` 都会经过此处
    ⟹ 阶段 5 装上真校验器后**立即全局生效**。

    Args:
        ctx: ★A3 修正新增的可选传输上下文（``block_len`` / ``block_stride`` /
            ``layer_base_addrs``）。阶段 5 的 CV2 需它来把地址反解成
            ``(layer_index, block_id)`` 身份。本阶段传 ``None``。

    ★违例行为：校验器 raise :class:`ValidationError`，本函数**不吞异常**
    ——即"把硬件静默乱码转成 mock 显式失败"（doc 35 §0.1.1 的核心诉求）。
    但**记账先于校验**：违例时传输仍留在 `_transfer_log` 里，便于事后取证。

    Returns:
        True（全部校验器通过）。
    """
    if not _HOOK_ENABLED:
        return True

    with _LOCK:
        _TRANSFER_SEQ.append((str(session_id), str(len(src_blocks)),
                              sum(int(s) for s in sizes)))
    _VALIDATORS["cv1_move"](src_blocks, dst_blocks, sizes, ctx)
    _VALIDATORS["cv2_identity"](src_blocks, dst_blocks, ctx)
    _VALIDATORS["cv3_order"](_TRANSFER_SEQ, ctx)
    # ★CV4b 地址段校验（I4）：可选挂点（`.get` 容错 —— 若校验器层未装 CV4b，
    #   此处静默跳过，不影响既有调用链）。判据 = 目标地址落在合法块网格内，
    #   这是 CP55「静默数据错位」**唯一**能抓到的位置（见 mock_validate.cv4_addressing）。
    _cv4b = _VALIDATORS.get("cv4_addressing")
    if _cv4b is not None:
        _cv4b(dst_blocks, src_blocks, ctx)
    return True


def get_transfer_seq() -> list[tuple[str, str, int]]:
    """返回传输序副本（CV3 / 测试读）。"""
    with _LOCK:
        return list(_TRANSFER_SEQ)


def reset() -> None:
    """清空传输序（仅供测试）。"""
    with _LOCK:
        _TRANSFER_SEQ.clear()