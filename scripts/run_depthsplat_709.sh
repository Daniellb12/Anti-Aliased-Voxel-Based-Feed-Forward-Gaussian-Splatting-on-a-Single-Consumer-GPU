#!/usr/bin/env bash
# Do not edit while running. main() is parsed before the first command.
# DepthSplat: --screen_filter both. Dilation = released renderer; mip = test-time filter.
main() {
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF

RE10K=/mnt/c/Users/Daniel/740_Test_Piece/re10k
IDX=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json
CKPT=/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/depthsplat-re10k-baseline-256x256.ckpt
ACID=/mnt/c/Users/Daniel/740_Test_Piece/acid
ACID_IDX=third_party/volsplat/assets/acid_evaluation/evaluation_index_acid.json

echo "=== DepthSplat official 709 (6v, screen_filter=both) ==="
python -m eval.multiscale --model depthsplat --dataset re10k \
  --checkpoint "$CKPT" \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter both \
  --output_json reports/baselines/official_re10k_6v_depthsplat.json

echo "=== DepthSplat official 709 (4v, screen_filter=both) ==="
python -m eval.multiscale --model depthsplat --dataset re10k \
  --checkpoint "$CKPT" \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter both \
  --output_json reports/baselines/official_re10k_4v_depthsplat.json

if [[ -d "$ACID/test" ]]; then
  ACID_IV=$(python scripts/acid_protocol.py --print_interval --dataset_root "$ACID")
  echo "=== DepthSplat ACID zero-shot (6v, both; interval=${ACID_IV}) ==="
  python -m eval.multiscale --model depthsplat --dataset re10k \
    --checkpoint "$CKPT" \
    --dataset_root "$ACID" \
    --index_path "$ACID_IDX" \
    --num_context_views 6 --test_chunk_interval "$ACID_IV" \
    --scales 0.25,0.5,1,2,4 --screen_filter both \
    --output_json reports/baselines/official_acid_6v_depthsplat.json
  python scripts/acid_protocol.py --check_json reports/baselines/official_acid_6v_depthsplat.json
else
  echo "[skip] ACID data not on disk yet"
fi

echo "=== DEPTHSPLAT INFERENCE COMPLETE ==="
}
main "$@"
