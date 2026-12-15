#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

unset PYTORCH_CUDA_ALLOC_CONF

echo "=== [1/3] Phase 3.5 Control: Flat p2_3a + SparseTensorInstanceNorm (30K steps) ==="
python -u scripts/train_phase3.py --config configs/p3_5_ctrl_flat_in.yaml

echo "=== [2/3] 50-scene RE10K Eval (6v & 4v) on p3_5_ctrl_flat_in ==="
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --out_json reports/phase3/re10k50_6v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule all

python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --out_json reports/phase3/re10k50_4v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --max_scenes 50 --rule all

echo "=== [3/3] Official 709-scene RE10K Eval (6v) on p3_5_ctrl_flat_in ==="
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --out_json reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --test_chunk_interval 1 --rule all

echo "=== p3_5_ctrl_flat_in COMPLETE ==="
