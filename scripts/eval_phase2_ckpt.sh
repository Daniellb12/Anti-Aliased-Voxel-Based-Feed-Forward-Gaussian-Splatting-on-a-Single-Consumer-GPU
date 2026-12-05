#!/usr/bin/env bash
set -euo pipefail
# Evaluate any Phase 2 checkpoint on RE10K (50 scenes, 6v) & DL3DV (30 scenes, 6v) across all 5 scales
# Usage: bash scripts/eval_phase2_ckpt.sh <run_name> <ckpt_path> <screen_filter>
RUN_NAME="$1"
CKPT_PATH="$2"
FILTER="$3"

cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
PY=~/miniconda/envs/scale-splat/bin/python
OUT_DIR="reports/phase2"
mkdir -p "$OUT_DIR"

echo "=== Evaluating ${RUN_NAME} on RE10K (50 scenes, 6v, filter=${FILTER}) ==="
PYTHONPATH=. $PY -u eval/multiscale.py \
  --model volsplat --dataset re10k \
  --checkpoint "$CKPT_PATH" \
  --dataset_root /mnt/c/Users/Daniel/740_Test_Piece/re10k \
  --index_path eval/splits/re10k_eval_6v.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 \
  --scales 0.25,0.5,1,2,4 --screen_filter "$FILTER" \
  --output_json "${OUT_DIR}/${RUN_NAME}_re10k_6v.json" \
  --save_grid "${OUT_DIR}/grid_${RUN_NAME}_re10k.png" \
  --grid_scene 5aca87f95a9412c6

echo "=== Evaluating ${RUN_NAME} on DL3DV zero-shot (30 scenes, 6v, real 2x HR, filter=${FILTER}) ==="
PYTHONPATH=. $PY -u eval/multiscale.py \
  --model volsplat --dataset dl3dv \
  --checkpoint "$CKPT_PATH" \
  --dataset_root /mnt/c/Users/Daniel/740_Test_Piece/dl3dv \
  --index_path eval/splits/dl3dv_eval_6v.json \
  --num_context_views 6 --max_scenes 30 \
  --scales 0.25,0.5,1,2,4 --screen_filter "$FILTER" \
  --output_json "${OUT_DIR}/${RUN_NAME}_dl3dv_6v.json" \
  --save_grid "${OUT_DIR}/grid_${RUN_NAME}_dl3dv.png" \
  --grid_scene 032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7

echo "=== DONE evaluating ${RUN_NAME} ==="
