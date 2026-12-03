#!/usr/bin/env bash
set -euo pipefail

source "$HOME/miniconda/etc/profile.d/conda.sh"
conda activate scale-splat

# Task 0.4: Official upstream VolSplat 1x RE10K reproduction (6 context views, 8 target views)
# Note: /mnt/c/Users/Daniel/740_Test_Piece/re10k/test contains the exact every-10th chunks
# (000000.torch, 000010.torch, ..., 000540.torch), so test_chunk_interval=1 evaluates the
# identical 55-chunk benchmark as VolSplat's test_chunk_interval=10 on the full test split.
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/third_party/volsplat

python -m src.main +experiment=re10k \
  data_loader.train.batch_size=1 \
  data_loader.test.num_workers=2 \
  'dataset.roots=["/mnt/c/Users/Daniel/740_Test_Piece/re10k"]' \
  dataset.test_chunk_interval=1 \
  dataset/view_sampler=evaluation \
  dataset.view_sampler.num_context_views=6 \
  dataset.view_sampler.index_path=assets/re10k_evaluation/evaluation_index_re10k.json \
  trainer.max_steps=150000 \
  model.encoder.num_scales=2 \
  model.encoder.upsample_factor=2 \
  model.encoder.lowest_feature_resolution=4 \
  model.encoder.monodepth_vit_type=vitb \
  mode=test \
  wandb.mode=disabled \
  test.save_video=false \
  test.save_depth_concat_img=false \
  test.save_image=false \
  test.save_gt_image=false \
  test.save_input_images=false \
  test.save_gaussian=false \
  checkpointing.pretrained_model=/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt \
  output_dir=/mnt/c/Users/Daniel/740_Test_Piece/scale-splat/outputs/p0_volsplat_re10k_1x
