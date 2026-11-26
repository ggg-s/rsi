"""M45 regression: a DMA event submitted before a worker flush registers and
completes after the flush (handle resurrection), control registers first.

run: cd /home/caofei/tmp/blind_v7 && bash sync_and_run.sh \
     work/results/regression/handle_after_flush.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(WORK, "lib")))
sys.path.insert(0, WORK)

import stage4_handles as H  # noqa: E402


def main():
    stock = H.case_flush_missed_submitted()
    ctl = H.case_flush_missed_submitted_control()
    out = {
        "case": "handle_after_flush",
        "stock": stock,
        "control": ctl,
        "verdict": {
            "M45_complete_after_free_resurrection":
                "CONFIRMED" if stock.get("violated") else "REFUTED",
        },
        "control_ok": bool(ctl.get("control_sees_handle")),
    }
    print("=====RESULT=====")
    print(json.dumps(out, indent=1))
    sys.stdout.flush()
    os._exit(0 if stock.get("violated") and ctl.get("control_sees_handle")
             else 1)


if __name__ == "__main__":
    main()
