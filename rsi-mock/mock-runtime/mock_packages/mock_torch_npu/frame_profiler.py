"""函数级 CPU 采样器（sys.setprofile）——decode 剩余 160ms 瓶颈定位。

MOCK_FRAME_PROFILE=N：第 N 次 execute_model 调用做函数级采样，
输出 /tmp/frame_profile.txt：TOP 30 Python 函数（累计 CPU ms + 调用次数）。

纯 mock 侧（mock_packages），不改真源码；默认 0 关闭零开销。
C 层（torch op）时长不单独采样，归入最近 Python 父帧 —— 用于「哪个 Python
函数页最重」的粗定位，精确 C op 用 MOCK_TORCH_PROFILE_VLLM_FWD。
"""

import os
import sys
import threading
import time
from collections import defaultdict


def _samp_run(fn: object, args: tuple, kwargs: dict,
              out_file: str = "/tmp/frame_profile.txt") -> object:
    st: DefaultDict[str, float] = defaultdict(float)
    ct: DefaultDict[str, int] = defaultdict(int)
    cur: list = [None]
    tc: list = [0.0]
    lock = threading.Lock()
    prof_on = [True]

    def prof(frame: object, event: str, arg: object) -> None:  # noqa: N802
        """sys.setprofile 回调：call/return 统计 Python 函数累计耗时。"""
        if event == "call":
            cur[0] = frame
            tc[0] = time.perf_counter()
        elif event == "return" and frame is cur[0]:
            try:
                fnq = getattr(frame.f_code, "co_qualifiedname",
                             frame.f_code.co_name)
            except Exception:  # noqa: BLE001
                fnq = frame.f_code.co_name
            dt = time.perf_counter() - tc[0]
            with lock:
                st[fnq] += dt
                ct[fnq] += 1
            cur[0] = None
        elif event == "thread":
            prof_on[0] = False  # 忽略其它线程（避免污染单步采样）

    sys.setprofile(prof)
    try:
        out = fn(*args, **kwargs)
    finally:
        sys.setprofile(None)

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("== frame profile (call-site aggregated, cumulative ms) ==\n")
        for fnq, dt in sorted(st.items(), key=lambda kv: kv[1], reverse=True)[:30]:
            f.write(f"{dt * 1000:9.2f}ms  {ct[fnq]:6d} calls  {fnq}\n")
    return out


def run(fn: object, args: tuple, kwargs: dict) -> object:
    return _samp_run(fn, args, kwargs)
