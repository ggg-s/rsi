#!/bin/bash
# Rebuild /root/c48_e2e_w3/mock_packages + scripts from the known-good C48
# runtime and apply the read-only instrumentation patches.  Idempotent enough
# to re-run.  Run on 199 (host), not inside the container.
set -uo pipefail

W=${W:-/root/c48_e2e_w3}
SRC_PKGS=${SRC_PKGS:-/home/mock_910b/mock_packages}
SRC_SCRIPTS=${SRC_SCRIPTS:-/root/c48_audit/rsi-mock/mock-runtime/scripts}

mkdir -p "$W/logs" "$W/cases" "$W/patches"
rm -rf "$W/mock_packages" "$W/scripts"
cp -a "$SRC_PKGS" "$W/mock_packages"
cp -a "$SRC_SCRIPTS" "$W/scripts"
ln -sfn /home/mock_910b/vllm_src "$W/vllm_src"
ln -sfn /home/mock_910b/vllm_ascend_src "$W/vllm_ascend_src"
ln -sfn /home/mock_910b/fake_weights "$W/fake_weights"
cp "$W/patches/c48_probe.py" "$W/mock_packages/c48_probe.py"

python3 "$W/patches/apply_c48_patch.py"
python3 "$W/patches/patch_c48smg_policy.py"
python3 "$W/patches/patch_flashcomm.py"
python3 "$W/patches/fix_flashcomm_quote.py"
# dsa_cp patch must run AFTER fix_flashcomm_quote (the latter rewrites base=).
python3 "$W/patches/patch_dsa_cp.py"
python3 "$W/patches/fix_store_parser.py"
python3 "$W/patches/patch_discard_partial.py"
python3 "$W/patches/patch_force_exist.py"
python3 "$W/patches/fix_force_gate.py"
bash -n "$W/scripts/start_common.sh"
python3 - <<'PY'
import ast
for p in ("/root/c48_e2e_w3/mock_packages/sitecustomize.py",
          "/root/c48_e2e_w3/mock_packages/mock_mooncake/store.py",
          "/root/c48_e2e_w3/mock_packages/c48_probe.py"):
    ast.parse(open(p).read())
print("workspace ready")
PY
