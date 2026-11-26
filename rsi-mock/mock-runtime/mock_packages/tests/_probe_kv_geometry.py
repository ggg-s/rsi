"""可行性探针：验证 mock 能否在不改真源码的前提下截获 KV 几何（方案甲）。

**目的（任务 #160 第一步）**：证明「D 侧 KV 格式/结构」信息**可达**——
即 mock 能在 `MooncakeConnectorWorker.register_kv_caches` 入口接住
`kv_caches: dict[str, torch.Tensor]`，从而直接读出每层的
dtype / shape / stride / data_ptr（**张量自带属性，无需沿调用栈猜**）。

**为什么这是可靠落点（亲验真源码 `mooncake_hybrid_connector.py:1626-1710`）**：
真源码在该函数里**已经算出了全部几何**——
`single_kv_cache.element_size()`（dtype 字节）/ `.shape`（块形状）/
`.stride(0)`（跨距）/ `.data_ptr()`（地址）/ `kv_cache_config.kv_cache_groups`（分组），
并把它们存进 `self.block_len_per_addr` / `self.block_stride_per_addr` /
`self.kv_caches_base_addr` / `self.addr_group_idx`，**还传给了
`KVCacheRecvingThread`（`:1745-1754`）**。也就是说**信息根本没丢**，
只是 `global_te.register_buffer(ptrs, lengths)` 那一步**只下沉了 `(ptr,size)`**。

⟹ mock 只要在**入口接住 `kv_caches`**，就能拿到全量格式/结构。

**运行方式（容器内真跑）**：
```
python3 /mock_910b/mock_packages/tests/_probe_kv_geometry.py
```
本探针**只读**：包装后仍调用原函数，绝不改其行为。

**★诚实边界**：本探针只回答「信息可达吗」。若它打印出 43 层的
dtype/shape/stride ⟹ 方案 (甲) 成立，可进入正式实装（任务 #161）。
"""

from __future__ import annotations

import json
import os
import sys

_REPORT: dict = {"probed": False, "n_layers": 0, "samples": [], "error": None}


def _install_probe() -> None:
    """包装 `MooncakeConnectorWorker.register_kv_caches`，只读采集几何。"""
    try:
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import (  # noqa: E501
            MooncakeConnectorWorker,
        )
    except Exception as exc:  # pragma: no cover - 探针环境差异
        _REPORT["error"] = f"import 失败: {type(exc).__name__}: {exc}"
        return

    orig = MooncakeConnectorWorker.register_kv_caches
    if getattr(orig, "_probe_wrapped", False):  # 幂等
        return

    def _probe(self, kv_caches):  # type: ignore[no-untyped-def]
        try:
            _REPORT["probed"] = True
            _REPORT["pid"] = os.getpid()
            _REPORT["n_layers"] = len(kv_caches)
            # 采集前若干个张量的真实几何（dtype/shape/stride —— 张量自带）
            for i, (name, tup) in enumerate(kv_caches.items()):
                if i >= 6:
                    break
                tensors = tup if isinstance(tup, (list, tuple)) else [tup]
                for t in tensors[:2]:
                    _REPORT["samples"].append({
                        "name": str(name)[:80],
                        "dtype": str(getattr(t, "dtype", "?")),
                        "shape": list(getattr(t, "shape", [])),
                        "stride0": int(t.stride(0)) if hasattr(t, "stride") else None,
                        "elem_size": int(t.element_size()) if hasattr(t, "element_size") else None,
                        "ptr_lo": int(t.data_ptr()) & 0xFFFF if hasattr(t, "data_ptr") else None,
                        "is_npu": str(getattr(getattr(t, "device", None), "type", "?")),
                    })
            # 分组信息（若可达）
            cfg = getattr(self, "kv_cache_config", None)
            if cfg is not None:
                _REPORT["n_groups"] = len(getattr(cfg, "kv_cache_groups", []) or [])
                _REPORT["num_blocks"] = getattr(cfg, "num_blocks", None)
            # ★真源码在该函数里算出的几何（若已算出，一并采走）
            _REPORT["block_len_per_addr"] = list(getattr(self, "block_len_per_addr", []) or [])[:8]
            _REPORT["block_stride_per_addr"] = list(getattr(self, "block_stride_per_addr", []) or [])[:8]
            _REPORT["n_base_addr"] = len(getattr(self, "kv_caches_base_addr", []) or [])
        except Exception as exc:  # pragma: no cover
            _REPORT["error"] = f"采集异常: {type(exc).__name__}: {exc}"
        # ★★立即落盘（不依赖 atexit —— vllm worker 被 TERM 时可能不走 atexit）
        _dump()
        return orig(self, kv_caches)  # ★只读：原样调用

    _probe._probe_wrapped = True  # type: ignore[attr-defined]
    _probe._mock_orig = orig  # type: ignore[attr-defined]
    MooncakeConnectorWorker.register_kv_caches = _probe


def _dump() -> None:
    # ★按 PID 分文件：TP worker 是多进程，同名文件会互相覆盖
    base = os.environ.get("MOCK_PROBE_OUT", "/tmp/probe_kv_geometry")
    out = f"{base}.{os.getpid()}.json"
    try:
        with open(out, "w") as fh:
            json.dump(_REPORT, fh, ensure_ascii=False, indent=2)
        print(f"[probe] 报告已写 {out} (n_layers={_REPORT['n_layers']} "
              f"samples={len(_REPORT['samples'])})")
    except Exception as exc:  # pragma: no cover
        print(f"[probe] 写报告失败: {exc}")


def main() -> int:
    import atexit

    atexit.register(_dump)
    # 必须在任何 vllm/vllm_ascend import 之前装探针（本文件由 sitecustomize 之后手动调）
    try:
        # 触发 mock bootstrap（若尚未）
        try:
            import mock_bootstrap  # noqa: F401
        except Exception:
            pass
        _install_probe()
        print("[probe] 探针已装（等 register_kv_caches 被调用）")
    except Exception as exc:  # pragma: no cover
        print(f"[probe] 安装失败: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
