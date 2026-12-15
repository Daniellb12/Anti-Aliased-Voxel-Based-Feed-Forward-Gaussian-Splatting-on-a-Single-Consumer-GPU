#!/usr/bin/env bash
set -euo pipefail
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
OUT=/mnt/c/Users/Daniel/740_Test_Piece/acid
echo "=== Download ACID test split (lhmd/acid_torch, VolSplat test_chunk_interval=10 protocol) ==="
python -u scripts/download_data.py --dataset acid --out_dir "$OUT" --test_chunk_interval 10 --num_train_chunks 0
echo "=== ACID test download complete ==="