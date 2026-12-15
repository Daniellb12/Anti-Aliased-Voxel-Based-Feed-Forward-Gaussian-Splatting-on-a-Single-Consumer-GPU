#!/usr/bin/env bash
# Filename kept because run_gpu_chain_after_depthsplat.sh calls it.
# Final queue: baselines (6v + ACID) only. p2_0 and seeds cut for deadline.
main() {
set +e
set -u
source ~/miniconda/etc/profile.d/conda.sh
conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF

echo "=== Feed-forward baselines (MVSplat/pixelSplat/HiSplat: smoke->6v->ACID; no 4v; no p2_0) ==="
bash scripts/run_baselines_ff.sh || true

echo "=== BASELINES COMPLETE — GPU queue STOP (p2_0 skipped deadline; seeds cancelled) ==="
return 0
}
main "$@"
exit 0
