#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.

RE10K=/mnt/c/Users/Daniel/740_Test_Piece/re10k
VOLSPLAT_CKPT=/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt
RE10K_IDX=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json

echo "================================================================"
echo "FULL OFFICIAL RE10K TEST INDEX (all 55 chunks 000000..000540 = ~722 scenes)"
echo "Exact match to third_party/volodsplat/evaluation.sh (test_chunk_interval=10 on full 543 chunks)"
echo "================================================================"

echo "--- 1/3: VolSplat baseline (dilation) ---"
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint "${VOLSPLAT_CKPT}" \
  --dataset_root "${RE10K}" --index_path "${RE10K_IDX}" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter dilation --supersample_control \
  --output_json reports/phase2/official_re10k_6v_volsplat_baseline.json

echo "--- 2/3: p2_3a_both_no_obal (bn6v, mip) ---"
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint outputs/p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt \
  --dataset_root "${RE10K}" --index_path "${RE10K_IDX}" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter mip --supersample_control \
  --output_json reports/phase2/official_re10k_6v_p2_3a_bn6v.json

echo "--- 3/3: p2_5_strong_baseline_ms (bn6v, mip) ---"
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint outputs/p2_5_strong_baseline_ms/ckpt_step_030000_bn6v.pt \
  --dataset_root "${RE10K}" --index_path "${RE10K_IDX}" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter mip --supersample_control \
  --output_json reports/phase2/official_re10k_6v_p2_5_bn6v.json

echo "=== FULL OFFICIAL RE10K EVALUATION COMPLETE ==="
