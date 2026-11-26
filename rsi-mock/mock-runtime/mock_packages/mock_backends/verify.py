"""后端能力自检：``python -m mock_backends.verify [--json] [--backend NAME]``。

必须在**独立进程**里跑 —— 导入 mock 模块会产生装配副作用，
在已经跑起来的环境里再 import 会污染当前进程。

退出码：0 = 声明的能力全部可导入；1 = 有声明但导不进来的模块。
"""

from __future__ import annotations

import argparse
import json
import sys

from . import CAPABILITIES, current, registry, verify_capabilities


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="mock 硬件后端能力自检")
    ap.add_argument(
        "--backend",
        default=None,
        help="后端名（默认读 MOCK_BACKEND，再缺省 ascend）",
    )
    ap.add_argument("--json", action="store_true", help="以 JSON 输出，便于流水线消费")
    args = ap.parse_args(argv)

    backend = current(args.backend)
    info = backend.info
    ok, broken = verify_capabilities(args.backend)

    if args.json:
        payload = {
            "backend": info.name,
            "vendor": info.vendor,
            "capabilities": {
                cap: {
                    "declared": bool(info.provides.get(cap)),
                    "modules": info.provides.get(cap, []),
                }
                for cap in CAPABILITIES
            },
            "missing": info.missing(),
            "broken_modules": broken,
            "ok": ok,
            "limits": list(info.limits),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    print(f"后端：{info.name}（{info.vendor}）")
    print(f"说明：{info.description}")
    print()
    print("能力自检：")
    for cap in CAPABILITIES:
        modules = info.provides.get(cap, [])
        if not modules:
            print(f"  {cap:<16} ✗ 未提供")
            continue
        mark = "✓"
        if any(m in broken for m in modules):
            mark = "✗"
        print(f"  {cap:<16} {mark} {', '.join(modules)}")

    if broken:
        print()
        print("声明了但导入失败的模块（这是缺陷，不是环境问题）：")
        for m in broken:
            print(f"  - {m}")

    if info.limits:
        print()
        print("已知限制（如实披露）：")
        for lim in info.limits:
            print(f"  - {lim}")

    print()
    print(f"可选后端：{registry()}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
