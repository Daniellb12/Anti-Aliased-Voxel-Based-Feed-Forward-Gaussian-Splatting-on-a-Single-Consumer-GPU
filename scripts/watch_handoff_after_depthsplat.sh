#!/usr/bin/env bash
# Wait for DepthSplat to finish, stop the parent before DL3DV, start p2_2-first chain.
# Does not edit any running script.
set -euo pipefail
ROOT=/mnt/c/Users/Daniel/740_Test_Piece/scale-splat
TERM_LOG=/mnt/c/Users/Daniel/.cursor/projects/c-Users-Daniel-740-Test-Piece/terminals/723875.txt
MARKER="DEPTHSPLAT INFERENCE COMPLETE"
OUTLOG="$ROOT/outputs/run_gpu_chain_after_depthsplat.log"

echo "[watch] Waiting for DepthSplat ($MARKER)..."
while true; do
  if [[ -f "$TERM_LOG" ]] && grep -q "$MARKER" "$TERM_LOG" 2>/dev/null; then
    break
  fi
  sleep 20
done
echo "[watch] DepthSplat finished. Handing off to p2_2 dilation → DL3DV → p2_0 → seeds"

pkill -f "scripts/run_gpu_chain_from_depthsplat" 2>/dev/null || true
sleep 2
pkill -f "scripts/run_dl3dv_acid_zoom" 2>/dev/null || true
pkill -f "plot_zoom_sweep_4scene" 2>/dev/null || true
pkill -f "eval_phase3_octree.py --dataset dl3dv" 2>/dev/null || true
pkill -f "eval_phase3_octree.py --dataset acid" 2>/dev/null || true

for i in $(seq 1 60); do
  if ! pgrep -f "run_gpu_chain_from_depthsplat" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
sleep 5

cd "$ROOT"
for attempt in $(seq 1 90); do
  nohup bash scripts/run_gpu_chain_after_depthsplat.sh > "$OUTLOG" 2>&1 &
  echo $! > outputs/run_gpu_chain_after_depthsplat.pid
  sleep 4
  if grep -q "GPU lock acquired" "$OUTLOG" 2>/dev/null; then
    echo "[watch] Started after-DepthSplat chain pid=$(cat outputs/run_gpu_chain_after_depthsplat.pid)"
    tail -8 "$OUTLOG" || true
    exit 0
  fi
  if grep -q "GPU lock busy" "$OUTLOG" 2>/dev/null; then
    echo "[watch] Lock busy (attempt $attempt); retry in 5s"
    sleep 5
    continue
  fi
  # Unexpected early exit — show log and retry
  echo "[watch] Unexpected start state (attempt $attempt):"
  tail -20 "$OUTLOG" || true
  sleep 5
done
echo "[watch] FAILED to acquire GPU lock"
exit 1
