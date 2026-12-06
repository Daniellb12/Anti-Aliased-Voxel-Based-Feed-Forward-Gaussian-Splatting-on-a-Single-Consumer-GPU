#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64,garbage_collection_threshold:0.6"
export OMP_NUM_THREADS=8
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
PY=~/miniconda/envs/scale-splat/bin/python

run_one() {
  local NAME="$1"
  local CFG="$2"
  local FILTER="$3"
  echo "============================================================"
  echo "=== Training ${NAME} (${CFG}) [4v ctx, eps2d=0.1] ==="
  echo "============================================================"
  PYTHONPATH=. $PY -u scripts/train_phase2.py --config "$CFG" --resume
  echo "=== Evaluating ${NAME} (filter=${FILTER}) ==="
  bash scripts/eval_phase2_ckpt.sh "$NAME" "outputs/${NAME}/ckpt_step_030000.pt" "$FILTER"
}

run_one p2_1_mip2d configs/p2_1_mip2d.yaml mip
run_one p2_2_bandlimit3d configs/p2_2_bandlimit3d.yaml dilation
run_one p2_3a_both_no_obal configs/p2_3a_both_no_obal.yaml mip
run_one p2_3b_both_obal configs/p2_3b_both_obal.yaml mip
run_one p2_5_strong_baseline_ms configs/p2_5_strong_baseline_ms.yaml mip

echo "=== FULL PHASE 2 SUITE (5v + eps2d=0.1) COMPLETE ==="
