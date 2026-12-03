#!/usr/bin/env bash
set -euo pipefail

export CONDA_PREFIX="$HOME/miniconda/envs/scale-splat"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=12

ln -sf libopenblasp-r0.3.34.so "$CONDA_PREFIX/lib/libopenblas.so.0"
ln -sf libopenblasp-r0.3.34.so "$CONDA_PREFIX/lib/libopenblas.so"

mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat <<'EOF' > "$CONDA_PREFIX/etc/conda/activate.d/scale_splat_env.sh"
export OMP_NUM_THREADS=12
export CUDA_HOME="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
EOF

cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat

echo "=== Smoke test ==="
python - <<'PY'
import torch
import MinkowskiEngine as ME
import gsplat
from diff_gaussian_rasterization import GaussianRasterizer

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("MinkowskiEngine:", ME.__version__)
print("gsplat:", gsplat.__version__)
coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32)
feats = torch.randn(2, 4, device="cuda")
st = ME.SparseTensor(features=feats, coordinates=coords, device="cuda")
conv = ME.MinkowskiConvolution(4, 4, kernel_size=3, dimension=3).cuda()
out = conv(st)
print("ME 3D conv output shape:", out.F.shape)
PY

echo "=== Export environment.yml ==="
"$HOME/miniconda/bin/conda" env export -n scale-splat --no-builds > /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/environment.yml

echo "=== Run Task 0.6 eval harness unit tests ==="
PYTHONPATH=. pytest -v tests/test_eval_harness.py
