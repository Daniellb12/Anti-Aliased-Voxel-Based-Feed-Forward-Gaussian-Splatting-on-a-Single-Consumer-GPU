#!/usr/bin/env bash
# After DepthSplat: p2_2 dilation re-eval -> DL3DV/ACID/zoom -> p2_0 -> seeds.
# Do not edit while running. Holds outputs/gpu.lock.
main() {
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
mkdir -p outputs
exec 9>outputs/gpu.lock
if ! flock -n 9; then
  echo "GPU lock busy (outputs/gpu.lock). Refusing to start a second job."
  exit 1
fi
echo "GPU lock acquired pid=$$ (after DepthSplat: p2_2 dilation first)"
echo "=== p2_2 official dilation re-eval (overwrite invalid mip rows) ==="
bash scripts/run_p2_2_official_dilation.sh
echo "=== DL3DV / ACID / zoom ==="
bash scripts/run_dl3dv_acid_zoom.sh
echo "=== p2_0 then seeds ==="
bash scripts/run_p2_0_then_seeds.sh
echo "=== GPU CHAIN (after DepthSplat) COMPLETE ==="
}
main "$@"
