"""DepthSplat adapter: load VolSplat-authors 6-view RE10K ckpt and export SceneGaussians.

Does not edit third_party/depthsplat. Preferred path is export Gaussians then render via
eval/multiscale.py (classic 3DGS + 0.3-px dilation, plus optional test-time 2D mip row).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

# Stub interface — filled in when DepthSplat env is wired for the full 709-scene run.
REPO_DIR = Path(__file__).resolve().parents[2] / "third_party" / "depthsplat"
DEFAULT_CKPT = Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/depthsplat-re10k-baseline-256x256.ckpt")
HF_CKPT = "https://huggingface.co/lhmd/VolSplat/resolve/main/depthsplat-re10k-baseline-256x256.ckpt"


def describe() -> Dict[str, Any]:
    return {
        "method": "depthsplat",
        "repo": str(REPO_DIR),
        "default_ckpt": str(DEFAULT_CKPT),
        "hf_ckpt": HF_CKPT,
        "renderer": "classic_3dgs_dilation_0.3px",
        "also_report": "test_time_2d_mip_no_retrain",
        "status": "adapter_stub_ready",
    }
