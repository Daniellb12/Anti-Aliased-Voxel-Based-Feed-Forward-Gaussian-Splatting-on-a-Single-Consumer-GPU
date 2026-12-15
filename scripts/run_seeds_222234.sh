#!/usr/bin/env bash
# Do not edit while running. main() is parsed before the first command.
main() {
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF

for cfg in p3_5_ctrl_flat_in_s2 p3_5_ctrl_flat_in_1xonly_s2; do
  echo "=== Training ${cfg} (30K) ==="
  python -u scripts/train_phase3.py --config "configs/${cfg}.yaml"
  out="outputs/${cfg}"
  ckpt="${out}/ckpt_step_030000.pt"

  echo "=== ${cfg}: 50-scene 6v ==="
  python -u scripts/eval_phase3_octree.py \
    --ckpt "$ckpt" \
    --out_json "reports/phase3/re10k50_6v_${cfg}.json" \
    --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule all

  echo "=== ${cfg}: official 709 6v ==="
  python -u scripts/eval_phase3_octree.py \
    --ckpt "$ckpt" \
    --out_json "reports/phase3/official_re10k_6v_${cfg}.json" \
    --num_context_views 6 --test_chunk_interval 1 --rule all

  echo "=== ${cfg}: official 709 4v ==="
  python -u scripts/eval_phase3_octree.py \
    --ckpt "$ckpt" \
    --out_json "reports/phase3/official_re10k_4v_${cfg}.json" \
    --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --rule all
done
echo "=== SEED 222234 RUNS COMPLETE ==="
}
main "$@"
