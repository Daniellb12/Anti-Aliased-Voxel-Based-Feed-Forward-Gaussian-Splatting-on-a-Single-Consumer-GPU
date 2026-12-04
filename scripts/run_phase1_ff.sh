#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat

REPO="/mnt/c/Users/Daniel/740_Test_Piece/scale-splat"
RE10K="/mnt/c/Users/Daniel/740_Test_Piece/re10k"
DL3DV="/mnt/c/Users/Daniel/740_Test_Piece/dl3dv"
VOL_CKPT="/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt"
DS6_CKPT="/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/depthsplat-re10k-baseline-256x256.ckpt"
DS2_CKPT="/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth"
OUT="$REPO/reports/phase1"
mkdir -p "$OUT"

cd "$REPO"
export PYTHONPATH="$REPO"

echo "=== [1.1a] VolSplat 6v on RE10K (50 scenes, dilation & mip) ==="
python -m eval.multiscale \
  --model volsplat --dataset re10k \
  --checkpoint "$VOL_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/eval/splits/re10k_eval_6v.json" \
  --num_context_views 6 --test_chunk_interval 1 \
  --max_scenes 50 --screen_filter both \
  --save_grid "$OUT/grid_indoor_re10k_volsplat.png" \
  --output_json "$OUT/1.1_re10k_volsplat_6v.json"

echo "=== [1.1b] DepthSplat 6v baseline on RE10K (50 scenes, dilation & mip) ==="
python -m eval.multiscale \
  --model depthsplat --dataset re10k \
  --checkpoint "$DS6_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/eval/splits/re10k_eval_6v.json" \
  --num_context_views 6 --test_chunk_interval 1 \
  --max_scenes 50 --screen_filter both \
  --output_json "$OUT/1.1_re10k_depthsplat_6v.json"

echo "=== [1.1c] DepthSplat 2v official on RE10K (50 scenes, dilation & mip) ==="
python -m eval.multiscale \
  --model depthsplat --dataset re10k \
  --checkpoint "$DS2_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/third_party/depthsplat/assets/evaluation_index_re10k.json" \
  --num_context_views 2 --test_chunk_interval 1 \
  --max_scenes 50 --screen_filter both \
  --output_json "$OUT/1.1_re10k_depthsplat_2v.json"

echo "=== [1.1d] VolSplat 6v zero-shot RE10K -> DL3DV (30 scenes, real 2x HR GT, dilation & mip) ==="
python -m eval.multiscale \
  --model volsplat --dataset dl3dv \
  --checkpoint "$VOL_CKPT" \
  --dataset_root "$DL3DV" \
  --index_path "$REPO/eval/splits/dl3dv_eval_6v.json" \
  --num_context_views 6 --screen_filter both \
  --save_grid "$OUT/grid_dl3dv_volsplat_first.png" \
  --output_json "$OUT/1.1_dl3dv_volsplat_6v.json"

echo "=== [1.1e] DepthSplat 6v zero-shot RE10K -> DL3DV (30 scenes, real 2x HR GT, dilation & mip) ==="
python -m eval.multiscale \
  --model depthsplat --dataset dl3dv \
  --checkpoint "$DS6_CKPT" \
  --dataset_root "$DL3DV" \
  --index_path "$REPO/eval/splits/dl3dv_eval_6v.json" \
  --num_context_views 6 --screen_filter both \
  --output_json "$OUT/1.1_dl3dv_depthsplat_6v.json"

echo "=== [1.1f] DepthSplat 2v official zero-shot RE10K -> DL3DV (30 scenes, real 2x HR GT, dilation & mip) ==="
python -m eval.multiscale \
  --model depthsplat --dataset dl3dv \
  --checkpoint "$DS2_CKPT" \
  --dataset_root "$DL3DV" \
  --index_path "$REPO/eval/splits/dl3dv_eval_2v.json" \
  --num_context_views 2 --screen_filter both \
  --output_json "$OUT/1.1_dl3dv_depthsplat_2v.json"

echo "=== [1.2a] Filter-binding rate: VolSplat 6v on RE10K (100 scenes) ==="
python "$REPO/scripts/phase1_diagnostics.py" \
  --model volsplat --checkpoint "$VOL_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/eval/splits/re10k_eval_6v.json" \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 100 \
  --output_json "$OUT/1.2_diag_volsplat_6v.json"

echo "=== [1.2b] Filter-binding rate: DepthSplat 6v on RE10K (100 scenes) ==="
python "$REPO/scripts/phase1_diagnostics.py" \
  --model depthsplat --checkpoint "$DS6_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/eval/splits/re10k_eval_6v.json" \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 100 \
  --output_json "$OUT/1.2_diag_depthsplat_6v.json"

echo "=== [1.3a] Single-view anchors & 2v binding: VolSplat 2v on RE10K (100 scenes) ==="
python "$REPO/scripts/phase1_diagnostics.py" \
  --model volsplat --checkpoint "$VOL_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/third_party/depthsplat/assets/evaluation_index_re10k.json" \
  --num_context_views 2 --test_chunk_interval 1 --max_scenes 100 \
  --output_json "$OUT/1.3_diag_volsplat_2v.json"

echo "=== [1.3b] Single-view anchors & 2v binding: DepthSplat 2v on RE10K (100 scenes) ==="
python "$REPO/scripts/phase1_diagnostics.py" \
  --model depthsplat --checkpoint "$DS2_CKPT" \
  --dataset_root "$RE10K" \
  --index_path "$REPO/third_party/depthsplat/assets/evaluation_index_re10k.json" \
  --num_context_views 2 --test_chunk_interval 1 --max_scenes 100 \
  --output_json "$OUT/1.3_diag_depthsplat_2v.json"

echo "=== ALL PHASE 1 FEED-FORWARD RUNS COMPLETE ==="
