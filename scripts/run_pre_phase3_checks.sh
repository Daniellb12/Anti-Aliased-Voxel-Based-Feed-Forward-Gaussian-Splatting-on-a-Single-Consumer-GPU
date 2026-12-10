#!/usr/bin/env bash
set -euo pipefail

source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.

RE10K=/mnt/c/Users/Daniel/740_Test_Piece/re10k
DL3DV=/mnt/c/Users/Daniel/740_Test_Piece/dl3dv
VOLSPLAT_CKPT=/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt
RE10K_IDX=eval/splits/re10k_eval_6v.json
DL3DV_IDX=eval/splits/dl3dv_eval_6v.json

echo "================================================================"
echo "STEP 1: Recalibrate BN stats (6v, no-grad, 200 RE10K train scenes)"
echo "================================================================"
for RUN in p2_1_mip2d p2_2_bandlimit3d p2_3a_both_no_obal p2_3b_both_obal p2_5_strong_baseline_ms; do
  if [ ! -f "outputs/${RUN}/ckpt_step_030000_bn6v.pt" ]; then
    python scripts/recalibrate_bn_6v.py \
      --checkpoint "outputs/${RUN}/ckpt_step_030000.pt" \
      --output "outputs/${RUN}/ckpt_step_030000_bn6v.pt" \
      --num_scenes 200 --num_context_views 6
  else
    echo "[Skip] outputs/${RUN}/ckpt_step_030000_bn6v.pt already exists"
  fi
done

echo "================================================================"
echo "STEP 2: Re-score ALL 5 Phase 2 (bn6v) ckpts on RE10K (50 scenes) & DL3DV (30 scenes)"
echo "        + supersample_control on p2_3a & p2_5"
echo "        + upsample_control (1x+bicubic) on DL3DV real 2x for VolSplat, p2_3a, p2_5"
echo "================================================================"

# VolSplat baseline DL3DV with upsample_control (1x + bicubic -> real 2x HR)
python -m eval.multiscale --model volsplat --dataset dl3dv \
  --checkpoint "${VOLSPLAT_CKPT}" \
  --dataset_root "${DL3DV}" --index_path "${DL3DV_IDX}" \
  --num_context_views 6 --scales 0.25,0.5,1,2,4 --screen_filter dilation \
  --supersample_control --upsample_control \
  --output_json reports/phase2/control_volsplat_dl3dv_6v.json

for SPEC in \
  "p2_1_mip2d:mip:0" \
  "p2_2_bandlimit3d:dilation:0" \
  "p2_3a_both_no_obal:mip:1" \
  "p2_3b_both_obal:mip:0" \
  "p2_5_strong_baseline_ms:mip:1"; do
  IFS=":" read -r RUN FLT CTRL <<< "${SPEC}"
  CKPT="outputs/${RUN}/ckpt_step_030000_bn6v.pt"
  EXTRA_RE=""
  EXTRA_DL=""
  if [ "${CTRL}" = "1" ]; then
    EXTRA_RE="--supersample_control"
    EXTRA_DL="--supersample_control --upsample_control"
  fi

  echo "--- Scoring ${RUN} (bn6v) on RE10K (50 deterministic scenes, 6v, interval=1 exact match to Phase 1/2) ---"
  python -m eval.multiscale --model volsplat --dataset re10k \
    --checkpoint "${CKPT}" \
    --dataset_root "${RE10K}" --index_path "${RE10K_IDX}" \
    --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 \
    --scales 0.25,0.5,1,2,4 --screen_filter "${FLT}" ${EXTRA_RE} \
    --output_json "reports/phase2/${RUN}_bn6v_re10k_6v.json"

  echo "--- Scoring ${RUN} (bn6v) on DL3DV (30 scenes, 6v, real 2x HR) ---"
  python -m eval.multiscale --model volsplat --dataset dl3dv \
    --checkpoint "${CKPT}" \
    --dataset_root "${DL3DV}" --index_path "${DL3DV_IDX}" \
    --num_context_views 6 --scales 0.25,0.5,1,2,4 --screen_filter "${FLT}" ${EXTRA_DL} \
    --output_json "reports/phase2/${RUN}_bn6v_dl3dv_6v.json"
done

echo "================================================================"
echo "STEP 3: Large-output FPS benchmark (64x64 up to 1080p & 1440p)"
echo "================================================================"
python scripts/bench_large_output_fps.py \
  --dataset_root "${RE10K}" --index_path "${RE10K_IDX}" \
  --n_scenes 5 --output_json reports/phase2/large_output_fps.json

echo "=== ALL PRE-PHASE-3 CHECKS (ITEMS 1 & 2) COMPLETE ==="
