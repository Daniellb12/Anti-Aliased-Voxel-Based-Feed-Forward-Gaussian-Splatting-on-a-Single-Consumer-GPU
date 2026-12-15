#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
unset PYTORCH_CUDA_ALLOC_CONF

require_ckpt() {
  local path="$1"
  if [ ! -f "$path" ]; then
    echo "[FATAL] Required checkpoint missing: $path" >&2
    exit 1
  fi
  echo "[OK] Checkpoint present: $path ($(du -h "$path" | cut -f1))"
}

echo "=== [1/2] Resume flat_IN 1x-only from step 5000 (--resume_full) ==="
require_ckpt outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_005000.pt
python -u scripts/train_phase3.py \
  --config configs/p3_5_ctrl_flat_in_1xonly.yaml \
  --resume_phase3 outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_005000.pt \
  --resume_full
require_ckpt outputs/p3_5_ctrl_flat_in_1xonly/ckpt_step_030000.pt

echo "=== Evaluating flat_IN 1x-only (50 scenes 6v/4v + official 709 6v) ==="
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

echo "=== [2/2] Re-run Pilot 2c with fixed split-backward checkpoint saves ==="
# Archive the previous no-ckpt train log so the new run is clean
if [ -d outputs/p3_pilot_native_032 ] && [ ! -d outputs/p3_pilot_native_032_nockpt_aborted ]; then
  mv outputs/p3_pilot_native_032 outputs/p3_pilot_native_032_nockpt_aborted
fi
python -u scripts/train_phase3.py \
  --config configs/p3_pilot_native_032.yaml \
  --resume_phase3 outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt
require_ckpt outputs/p3_pilot_native_032/ckpt_step_010000.pt
# Also require intermediate saves landed
require_ckpt outputs/p3_pilot_native_032/ckpt_step_002500.pt
require_ckpt outputs/p3_pilot_native_032/ckpt_step_005000.pt
require_ckpt outputs/p3_pilot_native_032/ckpt_step_007500.pt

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

echo "=== RESUME CHAIN COMPLETE ==="
