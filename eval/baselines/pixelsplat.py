"""pixelSplat adapter — eval via scripts/eval_baseline_ff.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

REPO_DIR = Path(__file__).resolve().parents[2] / "third_party" / "pixelsplat"
DEFAULT_CKPT = Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/pixelsplat-re10k-baseline-256x256.ckpt")
HF_CKPT = "https://huggingface.co/lhmd/VolSplat/resolve/main/pixelsplat-re10k-baseline-256x256.ckpt"


def describe() -> Dict[str, Any]:
    ready = REPO_DIR.is_dir() and DEFAULT_CKPT.is_file()
    return {
        "method": "pixelsplat",
        "repo": str(REPO_DIR),
        "default_ckpt": str(DEFAULT_CKPT),
        "hf_ckpt": HF_CKPT,
        "renderer": "classic_3dgs_dilation_0.3px",
        "memory_note": "6v may need one-target-at-a-time + bf16 encoder on 12 GB",
        "eval_entry": "scripts/eval_baseline_ff.py --method pixelsplat",
        "status": "ready" if ready else "missing_ckpt_or_repo",
    }
