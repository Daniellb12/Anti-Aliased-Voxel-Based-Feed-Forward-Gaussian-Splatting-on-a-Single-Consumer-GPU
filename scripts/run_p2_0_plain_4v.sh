#!/usr/bin/env bash
# Do not edit while running. main() is parsed before the first command.
main() {
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF

RE10K=/mnt/c/Users/Daniel/740_Test_Piece/re10k
IDX=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json
CKPT=outputs/p2_0_plain_4v/ckpt_step_030000.pt
CKPT6=outputs/p2_0_plain_4v/ckpt_step_030000_bn6v.pt

echo "=== Train p2_0_plain_4v (30K, 4 ctx, dilation, 1x) ==="
python -u scripts/train_phase2.py --config configs/p2_0_plain_4v.yaml --resume

if [[ ! -f "$CKPT6" ]]; then
  echo "=== Recalibrate BN stats at 6v (200 train scenes) ==="
  python -u scripts/recalibrate_bn_6v.py \
    --checkpoint "$CKPT" \
    --output "$CKPT6" \
    --num_scenes 200 --num_context_views 6
else
  echo "=== SKIP BN recapture ($CKPT6 exists) ==="
fi

echo "=== Official 709 6v (dilation) ==="
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint "$CKPT6" \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter dilation --supersample_control \
  --output_json reports/phase2/official_re10k_6v_p2_0_plain_4v.json

echo "=== Official 709 4v (dilation, 4-of-6 slice) ==="
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint "$CKPT6" \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter dilation --supersample_control \
  --output_json reports/phase2/official_re10k_4v_p2_0_plain_4v.json

echo "=== p2_0_plain_4v COMPLETE ==="
}
main "$@"
