#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
PY=~/miniconda/envs/scale-splat/bin/python
PT=~/miniconda/envs/scale-splat/bin/pytest

echo "=== 1. Unit tests (eval harness + Phase 2 filter modules) ==="
PYTHONPATH=. $PT tests/test_eval_harness.py tests/test_phase2_filters.py -v

echo "=== 2. Supersample+Downsample Control: VolSplat 6v on RE10K (50 scenes) ==="
PYTHONPATH=. $PY -u eval/multiscale.py \
  --model volsplat --dataset re10k \
  --checkpoint /mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt \
  --dataset_root /mnt/c/Users/Daniel/740_Test_Piece/re10k \
  --index_path eval/splits/re10k_eval_6v.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 \
  --scales 0.25,0.5,1 --screen_filter dilation --supersample_control \
  --output_json reports/phase1/1.0_control_supersample_re10k_volsplat_6v.json

echo "=== 3. Supersample+Downsample Control: VolSplat 6v on DL3DV (30 scenes) ==="
PYTHONPATH=. $PY -u eval/multiscale.py \
  --model volsplat --dataset dl3dv \
  --checkpoint /mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt \
  --dataset_root /mnt/c/Users/Daniel/740_Test_Piece/dl3dv \
  --index_path eval/splits/dl3dv_eval_6v.json \
  --num_context_views 6 --max_scenes 30 \
  --scales 0.25,0.5,1 --screen_filter dilation --supersample_control \
  --output_json reports/phase1/1.0_control_supersample_dl3dv_volsplat_6v.json

echo "=== 4. Task 1.5 Redo: Octree-GS Pareto Curves (PSNR/LPIPS vs Gaussians, classic only) ==="
PYTHONPATH=. $PY -u scripts/phase1_octreegs_pareto.py \
  --scenes garden,bicycle,room,kitchen \
  --scales 0.25,0.5,1.0,2.0 \
  --focal_scales 1.0,2.0,4.0 \
  --output_json reports/phase1/1.5_octreegs_pareto.json

echo "=== ALL PRE-PHASE-2 GPU CONTROLS DONE ==="
