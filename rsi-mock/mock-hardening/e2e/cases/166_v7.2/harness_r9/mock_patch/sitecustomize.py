"""R9 overlay sitecustomize.

Runs the proven harness bootstrap verbatim (copied as sitecustomize_base.py),
then installs the read-only R9 probe. Keeps the harness behaviour untouched.
"""
import os
import runpy
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))

try:
    runpy.run_path(os.path.join(_HERE, "sitecustomize_base.py"),
                   run_name="sitecustomize")
except Exception:
    traceback.print_exc()

try:
    sys.path.insert(0, _HERE)
    import r9_probe
    r9_probe.install()
except Exception:
    traceback.print_exc()
