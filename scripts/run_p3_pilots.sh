#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

unset PYTORCH_CUDA_ALLOC_CONF

echo "=== [Pilot 2a-1] Single level 0.004 (10K steps, seed 111123) ==="
python -u scripts/train_phase3.py --config configs/p3_pilot_single_004.yaml
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_pilot_single_004/ckpt_step_010000.pt \
  --out_json reports/phase3/re10k50_6v_p3_pilot_single_004.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule all
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_pilot_single_004/ckpt_step_010000.pt \
  --out_json reports/phase3/re10k50_4v_p3_pilot_single_004.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --max_scenes 50 --rule all

echo "=== [Pilot 2a-2] Single level 0.008 (10K steps, seed 111123) ==="
python -u scripts/train_phase3.py --config configs/p3_pilot_single_008.yaml
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_pilot_single_008/ckpt_step_010000.pt \
  --out_json reports/phase3/re10k50_6v_p3_pilot_single_008.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule all
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_pilot_single_008/ckpt_step_010000.pt \
  --out_json reports/phase3/re10k50_4v_p3_pilot_single_008.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --max_scenes 50 --rule all

echo "=== [Pilot 2b] Single level 0.008 + SH DC residual (10K steps, seed 111123) ==="
python -u scripts/train_phase3.py --config configs/p3_pilot_single_008_shres.yaml
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_pilot_single_008_shres/ckpt_step_010000.pt \
  --out_json reports/phase3/re10k50_6v_p3_pilot_single_008_shres.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule all
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_pilot_single_008_shres/ckpt_step_010000.pt \
  --out_json reports/phase3/re10k50_4v_p3_pilot_single_008_shres.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --max_scenes 50 --rule all

echo "=== PILOTS 2a & 2b COMPLETE ==="
echo "Next: before Pilot 2c full 10K, run:"
echo "  1) python -u scripts/verify_pilot2c_init.py"
echo "  2) python -u scripts/train_phase3.py --config configs/p3_pilot_native_pyramid.yaml --resume_phase3 outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt --max_steps 100 --output_dir outputs/p3_pilot_native_pyramid_smoke100"
