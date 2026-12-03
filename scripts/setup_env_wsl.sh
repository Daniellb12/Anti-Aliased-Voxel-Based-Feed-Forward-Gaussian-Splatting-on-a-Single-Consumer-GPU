#!/usr/bin/env bash
set -euo pipefail

export CONDA_PREFIX="$HOME/miniconda/envs/scale-splat"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/include:${CPATH:-}"
export LIBRARY_PATH="$CONDA_PREFIX/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="8.6"
export MAX_JOBS=12

echo "=== Python & NVCC ==="
which python
python --version
nvcc --version

echo "=== Step 1: PyTorch 2.4.0 + CUDA 12.1 + xformers ==="
pip install --no-cache-dir \
  torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 xformers==0.0.27.post2 \
  --index-url https://download.pytorch.org/whl/cu121

echo "=== Step 2: VolSplat requirements + eval/test tools ==="
pip install --no-cache-dir \
  beartype==0.18.5 \
  colorama==0.4.6 \
  colorspacious==1.1.2 \
  dacite==1.8.1 \
  e3nn==0.5.1 \
  einops==0.8.0 \
  hydra-core==1.3.2 \
  jaxtyping==0.2.33 \
  lpips==0.1.4 \
  matplotlib==3.9.1 \
  moviepy==1.0.3 \
  numpy==1.24.4 \
  opencv_python==4.11.0.86 \
  Pillow==10.4.0 \
  plyfile==1.1 \
  pytorch_lightning==2.4.0 \
  scikit-image==0.24.0 \
  sk-video==1.1.10 \
  tabulate==0.9.0 \
  tqdm==4.66.4 \
  wandb==0.17.7 \
  pytest \
  pyyaml \
  huggingface_hub \
  tensorboard \
  imageio \
  imageio-ffmpeg

echo "=== Step 3: diff-gaussian-rasterization-modified ==="
pip install --no-build-isolation --no-cache-dir \
  git+https://github.com/dcharatan/diff-gaussian-rasterization-modified

echo "=== Step 4: gsplat (sm_86) ==="
pip install --no-cache-dir gsplat --index-url https://docs.gsplat.studio/whl/pt24cu121 || \
  pip install --no-build-isolation --no-cache-dir gsplat

echo "=== Step 5: MinkowskiEngine (sm_86, CUDA 12.1, OpenBLAS) ==="
# Copy MinkowskiEngine to /tmp on Linux ext4 for fast compilation (third_party/volsplat stays untouched)
rm -rf /tmp/MinkowskiEngine_build
cp -r /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/third_party/volsplat/MinkowskiEngine /tmp/MinkowskiEngine_build
cd /tmp/MinkowskiEngine_build
python setup.py install \
  --force_cuda \
  --cuda_home="$CUDA_HOME" \
  --blas=openblas \
  --blas_include_dirs="$CONDA_PREFIX/include" \
  --blas_library_dirs="$CONDA_PREFIX/lib"

echo "=== Step 6: Smoke test ==="
python -c "
import torch, MinkowskiEngine as ME, gsplat
from diff_gaussian_rasterization import GaussianRasterizer
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
print('MinkowskiEngine:', ME.__version__)
print('gsplat:', gsplat.__version__)
coords = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32)
feats = torch.randn(2, 4, device='cuda')
st = ME.SparseTensor(features=feats, coordinates=coords, device='cuda')
conv = ME.MinkowskiConvolution(4, 4, kernel_size=3, dimension=3).cuda()
out = conv(st)
print('ME conv output shape:', out.F.shape)
"

echo "=== Step 7: Export environment.yml ==="
"$HOME/miniconda/bin/conda" env export -n scale-splat --no-builds > /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/environment.yml
echo "ALL DONE!"
