#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

unset PYTORCH_CUDA_ALLOC_CONF

# Preserve aborted 2a-2 partial run (stopped at step ~7550 on machine reset) and restart from scratch
if [ -d outputs/p3_pilot_single_008 ] && [ ! -d outputs/p3_pilot_single_008_aborted_reset ]; then
  mv outputs/p3_pilot_single_008 outputs/p3_pilot_single_008_aborted_reset
fi

echo "=== [Pilot 2a-2 RESTART] Single level 0.008 (10K steps, seed 111123, from scratch) ==="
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

echo "=== PILOTS 2a-2 (restart) & 2b COMPLETE ==="
