#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

unset PYTORCH_CUDA_ALLOC_CONF

echo "=== [1/4] Official 709-scene RE10K Eval (4v) on flat_IN ==="
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --out_json reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --rule all

echo "=== [2/4] Supersample Control for flat_IN (50 scenes + 709-scene official, 0.25x & 0.5x) ==="
python -u scripts/eval_flat_in_supersample.py \
  --out_json reports/phase3/re10k50_6v_ss_p3_5_ctrl_flat_in.json \
  --max_scenes 50
python -u scripts/eval_flat_in_supersample.py \
  --out_json reports/phase3/official_re10k_6v_ss_p3_5_ctrl_flat_in.json

echo "=== [3/4] Harness Parity Check (5 scenes, all 5 scales) ==="
python -u scripts/verify_harness_parity.py --num_scenes 5

echo "=== [4/4] Pilot 2c Step-0 Parity Check + 100-step Smoke Test ==="
python -u scripts/verify_pilot2c_init.py
python -u scripts/train_phase3.py \
  --config configs/p3_pilot_native_pyramid.yaml \
  --resume_phase3 outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --max_steps 100 \
  --output_dir outputs/p3_pilot_native_pyramid_smoke100

echo "=== BETWEEN-2B-AND-2C CHECKS COMPLETE ==="
