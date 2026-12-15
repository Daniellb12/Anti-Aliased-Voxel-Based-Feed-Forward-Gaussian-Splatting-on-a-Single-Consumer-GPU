#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -rf outputs/p3_pilot_native_pyramid_smoke100_split
python -u scripts/train_phase3.py \
  --config configs/p3_pilot_native_pyramid.yaml \
  --resume_phase3 outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --max_steps 100 \
  --output_dir outputs/p3_pilot_native_pyramid_smoke100_split
