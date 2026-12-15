"""MVSplat adapter — eval via scripts/eval_baseline_ff.py (export Gaussians → multiscale)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

REPO_DIR = Path(__file__).resolve().parents[2] / "third_party" / "mvsplat"
DEFAULT_CKPT = Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/mvsplat-re10k-baseline-256x256.ckpt")
HF_CKPT = "https://huggingface.co/lhmd/VolSplat/resolve/main/mvsplat-re10k-baseline-256x256.ckpt"


def describe() -> Dict[str, Any]:
    ready = REPO_DIR.is_dir() and DEFAULT_CKPT.is_file()
    return {
        "method": "mvsplat",
        "repo": str(REPO_DIR),
        "default_ckpt": str(DEFAULT_CKPT),
        "hf_ckpt": HF_CKPT,
        "renderer": "classic_3dgs_dilation_0.3px",
        "index": "use_our_official_6v_index_not_repo_assets",
        "eval_entry": "scripts/eval_baseline_ff.py --method mvsplat",
        "status": "ready" if ready else "missing_ckpt_or_repo",
    }
