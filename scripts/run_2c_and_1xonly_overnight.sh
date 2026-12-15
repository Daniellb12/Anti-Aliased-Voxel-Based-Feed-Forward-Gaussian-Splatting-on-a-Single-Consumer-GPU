#!/usr/bin/env bash
set -uo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

unset PYTORCH_CUDA_ALLOC_CONF

echo "=== [1/2] Pilot 2c: Native-anchored {0.032, 0.001} (10K steps, split_backward, save_every=2500) ==="
RUN2C_OK=0
if python -u scripts/train_phase3.py \
  --config configs/p3_pilot_native_032.yaml \
  --resume_phase3 outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt; then
  RUN2C_OK=1
else
  echo "[Warn] Pilot 2c crashed on attempt 1; attempting 1 full resume from latest checkpoint..."
  LATEST_CKPT=$(ls -1 outputs/p3_pilot_native_032/ckpt_step_*.pt 2>/dev/null | sort | tail -n 1 || true)
  if [ -n "$LATEST_CKPT" ]; then
    echo "[Resume] Resuming Pilot 2c with --resume_full from $LATEST_CKPT"
    if python -u scripts/train_phase3.py \
      --config configs/p3_pilot_native_032.yaml \
      --resume_phase3 "$LATEST_CKPT" \
      --resume_full; then
      RUN2C_OK=1
    else
      echo "[Warn] Pilot 2c crashed a second time; stopping 2c and proceeding to 1x-only control."
    fi
  else
    echo "[Warn] No checkpoint found for Pilot 2c; retrying once from flat_IN..."
    if python -u scripts/train_phase3.py \
      --config configs/p3_pilot_native_032.yaml \
      --resume_phase3 outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt; then
      RUN2C_OK=1
    else
      echo "[Warn] Pilot 2c crashed a second time; stopping 2c and proceeding to 1x-only control."
    fi
  fi
fi

if [ "$RUN2C_OK" -eq 1 ] && [ -f outputs/p3_pilot_native_032/ckpt_step_010000.pt ]; then
  echo "=== Evaluating Pilot 2c on 50 scenes (6v soft/hard & 4v soft) ==="
  python -u scripts/eval_phase3_octree.py \
    --ckpt outputs/p3_pilot_native_032/ckpt_step_010000.pt \
    --out_json reports/phase3/re10k50_6v_soft_p3_pilot_native_032.json \
    --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule footprint
  python -u scripts/eval_phase3_octree.py \
    --ckpt outputs/p3_pilot_native_032/ckpt_step_010000.pt \
    --out_json reports/phase3/re10k50_6v_hard_p3_pilot_native_032.json \
    --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule footprint --hard
  python -u scripts/eval_phase3_octree.py \
    --ckpt outputs/p3_pilot_native_032/ckpt_step_010000.pt \
    --out_json reports/phase3/re10k50_4v_soft_p3_pilot_native_032.json \
    --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --max_scenes 50 --rule footprint
fi

echo "=== [2/2] Control: flat_IN 1x-only (30K steps from p2_3a, seed 111123) ==="
set -e
python -u scripts/train_phase3.py --config configs/p3_5_ctrl_flat_in_1xonly.yaml

echo "=== Evaluating flat_IN 1x-only (50 scenes 6v/4v + official 709 scenes 6v) ==="
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_030000.pt \
  --out_json reports/phase3/re10k50_6v_p3_5_ctrl_flat_in_1xonly.json \
  --num_context_views 6 --test_chunk_interval 1 --max_scenes 50 --rule all
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_030000.pt \
  --out_json reports/phase3/re10k50_4v_p3_5_ctrl_flat_in_1xonly.json \
  --num_context_views 6 --slice_ctx_views 4 --test_chunk_interval 1 --max_scenes 50 --rule all
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_030000.pt \
  --out_json reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in_1xonly.json \
  --num_context_views 6 --test_chunk_interval 1 --rule all

echo "=== OVERNIGHT CHAIN COMPLETE ==="
