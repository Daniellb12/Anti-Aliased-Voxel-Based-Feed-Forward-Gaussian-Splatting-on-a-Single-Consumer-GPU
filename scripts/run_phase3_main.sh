#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [1/4] Phase 3 Main: 5-level Nyquist Octree (k=1.0, 4v+4t, 30K steps) ==="
python -u scripts/train_phase3.py --config configs/p3_main_octree_k1.yaml

echo "=== [2/4] Phase 3 6v Polish: 5K steps at 6v+2t ==="
python -u scripts/train_phase3.py \
  --config configs/p3_main_octree_k1_6v_ft.yaml \
  --resume_phase3 outputs/p3_main_octree_k1/ckpt_step_030000.pt

echo "=== [3/4] Official 709-scene RE10K Eval (6v & 4v) on 30K + 6v-FT checkpoints ==="
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_main_octree_k1/ckpt_step_030000.pt \
  --out_json reports/phase3/official_re10k_6v_p3_main_30k.json \
  --num_context_views 6 --test_chunk_interval 1

python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_main_octree_k1/ckpt_step_030000.pt \
  --out_json reports/phase3/official_re10k_4v_p3_main_30k.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1

echo "=== [4/4] Official 709-scene RE10K Eval (6v & 4v) on 6v-FT checkpoint ==="
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_main_octree_k1_6v_ft/ckpt_step_005000.pt \
  --out_json reports/phase3/official_re10k_6v_p3_main_6vft.json \
  --num_context_views 6 --test_chunk_interval 1

python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_main_octree_k1_6v_ft/ckpt_step_005000.pt \
  --out_json reports/phase3/official_re10k_4v_p3_main_6vft.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1

echo "=== Phase 3 Main + 6v-FT + Official Eval COMPLETE ==="
