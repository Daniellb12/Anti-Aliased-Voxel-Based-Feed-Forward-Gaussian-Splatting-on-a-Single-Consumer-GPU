#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.75"
export OMP_NUM_THREADS=8
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
PY=~/miniconda/envs/scale-splat/bin/python

echo "=== Task 2.1: Training p2_1_mip2d (30K steps, 1x single-scale, decides Gate 1 row 2) ==="
PYTHONPATH=. $PY -u scripts/train_phase2.py --config configs/p2_1_mip2d.yaml --resume

echo "=== Task 2.1: Evaluating p2_1_mip2d on RE10K (50 scenes) & DL3DV (30 scenes) ==="
bash scripts/eval_phase2_ckpt.sh p2_1_mip2d outputs/p2_1_mip2d/ckpt_step_030000.pt mip

echo "=== TASK 2.1 COMPLETE ==="
