#!/usr/bin/env python3
"""校验 docs/reference 下的方法长文是否仍有未去敏内容。

用法：python3 docs/reference/check_desensitize.py
退出码：0 = 干净；1 = 有命中（需要清理后再同步）。
"""

from __future__ import annotations

import pathlib
import re
import sys

PATTERNS: dict[str, str] = {
    "ipv4": (
        r"\b(?:(?:10|127)\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])"
        r"|223\.92)\.\d{1,3}\.\d{1,3}"
    ),
    "abs_path": r"(?:/home/|/root/|/tmp/|/mnt/)",
    "credential": r"(?i)sshpass|password|密码|root@",
    "task_id": r"任务 #\d+|#[0-9]{3,}",
    "company": r"(?i)sangfor|深信服",
    "role": r"主人",
    "relay_host": r"\bh20\b",
    "artifact_dir": r"_[A-Za-z0-9]+_artifacts/",
}


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent
    hits = 0
    for path in sorted(root.glob("50-*.md")):
        text = path.read_text(encoding="utf-8")
        for name, pattern in PATTERNS.items():
            for match in re.finditer(pattern, text):
                line = text.count("\n", 0, match.start()) + 1
                print(f"{path.name}:{line}: [{name}] {match.group(0)}")
                hits += 1
    print(f"hits={hits}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
