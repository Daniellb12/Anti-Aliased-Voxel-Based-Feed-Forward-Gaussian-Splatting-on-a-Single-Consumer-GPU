#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
PY=~/miniconda/envs/scale-splat/bin/python

echo "=== Smoke test 1: p2_1_mip2d (5 steps) ==="
PYTHONPATH=. $PY -u scripts/train_phase2.py --config configs/p2_1_mip2d.yaml --max_steps 5

echo "=== Smoke test 2: eval/multiscale.py loading Phase 2 checkpoint (2 scenes) ==="
PYTHONPATH=. $PY -u eval/multiscale.py \
  --model volsplat --dataset re10k \
  --checkpoint outputs/p2_1_mip2d/ckpt_latest.pt \
  --dataset_root /mnt/c/Users/Daniel/740_Test_Piece/re10k \
  --index_path eval/splits/re10k_eval_6v.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 2 \
  --scales 0.25,1 --screen_filter mip
rm -rf outputs/p2_1_mip2d

echo "=== Smoke test 3: p2_2_bandlimit3d (3 steps, dilation + 3D filter) ==="
PYTHONPATH=. $PY -u scripts/train_phase2.py --config configs/p2_2_bandlimit3d.yaml --max_steps 3
rm -rf outputs/p2_2_bandlimit3d

echo "=== Smoke test 4: p2_5_strong_baseline_ms (3 steps, both filters + multi-scale) ==="
PYTHONPATH=. $PY -u scripts/train_phase2.py --config configs/p2_5_strong_baseline_ms.yaml --max_steps 3
rm -rf outputs/p2_5_strong_baseline_ms

echo "=== ALL SMOKE TESTS PASSED ==="
