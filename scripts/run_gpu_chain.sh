#!/usr/bin/env bash
# Holds outputs/gpu.lock for the whole chain. Do not edit while running.
# Order: eval batch -> DepthSplat -> DL3DV/ACID/zoom -> p2_0 + seeds.
main() {
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
mkdir -p outputs
exec 9>outputs/gpu.lock
if ! flock -n 9; then
  echo "GPU lock busy (outputs/gpu.lock). Refusing to start a second job."
  exit 1
fi
echo "GPU lock acquired pid=$$"
echo "=== CHAIN 1/4 eval-only batch ==="
bash scripts/run_eval_only_batch.sh
echo "=== CHAIN 2/4 DepthSplat 709 ==="
bash scripts/run_depthsplat_709.sh
echo "=== CHAIN 3/4 DL3DV / ACID / zoom ==="
bash scripts/run_dl3dv_acid_zoom.sh
echo "=== CHAIN 4/4 p2_0 then seeds ==="
bash scripts/run_p2_0_then_seeds.sh
echo "=== GPU CHAIN COMPLETE ==="
}
main "$@"
