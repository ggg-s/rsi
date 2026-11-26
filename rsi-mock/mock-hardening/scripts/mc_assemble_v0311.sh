#!/bin/bash
# 0.3.11.post1 asc 档装配：dist-v0311 wheel → skb_install_asc/mooncake（C48 同构布局）
# 容器内执行。wheel 由 mc_build_v0311_asc.sh 产出（bdist manylinux_2_35_aarch64）。
# 注：zipfile 解包丢可执行位 → 显式 chmod +x（master/client/bench）。
set -e
SRC=/mock_910b/mooncake_src_v0311
DEST=/mock_910b/_mc_build/skb_install_asc
WHEEL=$SRC/mooncake-wheel/dist-v0311/mooncake_transfer_engine_npu-0.3.11.post1-cp312-cp312-manylinux_2_35_aarch64.whl
TMP=/tmp/whl_v0311_extract

[ -f "$WHEEL" ] || { echo "WHEEL_MISS: $WHEEL"; exit 1; }
rm -rf "$DEST" "$TMP"
mkdir -p "$DEST" "$TMP"
cd "$TMP"
python3 -m zipfile -e "$WHEEL" .
[ -d mooncake ] || { echo "NO_MOONCAKE_IN_WHEEL"; exit 1; }
cp -r mooncake "$DEST/mooncake"
chmod +x "$DEST"/mooncake/mooncake_master "$DEST"/mooncake/mooncake_client "$DEST"/mooncake/transfer_engine_bench
echo "ASSEMBLE_V0311_OK"
ls -la "$DEST/mooncake/" | head -30
echo "--- 关键 .so 在否 ---"
for f in engine.so store.so ascend_transport.so libtransfer_engine.so libmooncake_store.so libasio.so; do
  [ -f "$DEST/mooncake/$f" ] && echo "OK $f" || echo "MISS $f"
done
