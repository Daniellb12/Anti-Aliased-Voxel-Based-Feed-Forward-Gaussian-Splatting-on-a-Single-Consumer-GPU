#!/usr/bin/env bash
# Do not edit while running. main() is parsed before the first command.
# Failures continue so the parent chain still reaches baselines.
main() {
set -uo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF

DL3DV=/mnt/c/Users/Daniel/740_Test_Piece/dl3dv
DL3DV_IDX=eval/splits/dl3dv_eval_6v.json
ACID=/mnt/c/Users/Daniel/740_Test_Piece/acid
ACID_IDX=third_party/volsplat/assets/acid_evaluation/evaluation_index_acid.json
VOL_CKPT=/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt
FLAT=outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt
X1=outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_030000.pt
ACID_IV=$(python scripts/acid_protocol.py --print_interval --dataset_root "$ACID") || ACID_IV=10

echo "=== [1/3] DL3DV real-HR 6v: flat_IN ==="
python -u scripts/eval_phase3_octree.py \
  --dataset dl3dv \
  --ckpt "$FLAT" \
  --dataset_root "$DL3DV" --index_path "$DL3DV_IDX" \
  --out_json reports/phase3/dl3dv_6v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --rule all \
  || echo "[dl3dv_acid_zoom] dl3dv flat_IN FAILED (continuing)"

echo "=== [1/3] DL3DV real-HR 6v: 1x-only ==="
python -u scripts/eval_phase3_octree.py \
  --dataset dl3dv \
  --ckpt "$X1" \
  --dataset_root "$DL3DV" --index_path "$DL3DV_IDX" \
  --out_json reports/phase3/dl3dv_6v_p3_5_ctrl_flat_in_1xonly.json \
  --num_context_views 6 --rule all \
  || echo "[dl3dv_acid_zoom] dl3dv 1x-only FAILED (continuing)"

echo "=== [2/3] ACID zero-shot 6v (interval=${ACID_IV}, expect DepthSplat N=173) ==="
python -u scripts/eval_phase3_octree.py \
  --dataset acid \
  --ckpt "$FLAT" \
  --dataset_root "$ACID" --index_path "$ACID_IDX" \
  --out_json reports/phase3/official_acid_6v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --rule all \
  || echo "[dl3dv_acid_zoom] acid flat_IN FAILED (continuing)"

python -u scripts/eval_phase3_octree.py \
  --dataset acid \
  --ckpt "$X1" \
  --dataset_root "$ACID" --index_path "$ACID_IDX" \
  --out_json reports/phase3/official_acid_6v_p3_5_ctrl_flat_in_1xonly.json \
  --num_context_views 6 --rule all \
  || echo "[dl3dv_acid_zoom] acid 1x-only FAILED (continuing)"

python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint "$VOL_CKPT" \
  --dataset_root "$ACID" --index_path "$ACID_IDX" \
  --num_context_views 6 --test_chunk_interval "$ACID_IV" \
  --scales 0.25,0.5,1,2,4 --screen_filter dilation \
  --output_json reports/phase2/official_acid_6v_volsplat_baseline.json \
  || echo "[dl3dv_acid_zoom] acid volsplat FAILED (continuing)"
python scripts/acid_protocol.py --check_json reports/phase2/official_acid_6v_volsplat_baseline.json \
  || echo "[dl3dv_acid_zoom] acid_protocol check FAILED (continuing)"

echo "=== [3/3] 4-scene zoom-sweep figure (VolSplat vs flat_IN) ==="
python -u scripts/plot_zoom_sweep_4scene.py \
  || echo "[dl3dv_acid_zoom] zoom-sweep FAILED (continuing)"

echo "=== DL3DV / ACID / ZOOM-SWEEP COMPLETE (best-effort; continuing to baselines) ==="
return 0
}
main "$@"
