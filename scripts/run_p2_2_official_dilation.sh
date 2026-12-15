#!/usr/bin/env bash
# Re-score p2_2 official 709 with the trained renderer (dilation, eps2d=0.3).
# Overwrites the invalid mip-scored JSONs. Do not edit while running.
main() {
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF

RE10K=/mnt/c/Users/Daniel/740_Test_Piece/re10k
IDX=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json
CKPT=outputs/p2_2_bandlimit3d/ckpt_step_030000_bn6v.pt

echo "=== p2_2 official 709 6v (dilation; overwrites invalid mip JSON) ==="
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint "$CKPT" \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter dilation --eps2d 0.3 --supersample_control \
  --output_json reports/phase2/official_re10k_6v_p2_2_bandlimit3d.json

echo "=== p2_2 official 709 4v (dilation; overwrites invalid mip JSON) ==="
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint "$CKPT" \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter dilation --eps2d 0.3 --supersample_control \
  --output_json reports/phase2/official_re10k_4v_p2_2_bandlimit3d.json

echo "=== p2_2 OFFICIAL DILATION RE-EVAL COMPLETE ==="
}
main "$@"
