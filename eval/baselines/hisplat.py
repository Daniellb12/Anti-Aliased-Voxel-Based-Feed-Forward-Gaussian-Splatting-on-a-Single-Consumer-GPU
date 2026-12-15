"""HiSplat adapter — eval via scripts/eval_baseline_ff.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

REPO_DIR = Path(__file__).resolve().parents[2] / "third_party" / "hisplat"
DEFAULT_CKPT = Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/hisplat_re10k.ckpt")


def describe() -> Dict[str, Any]:
    ready = REPO_DIR.is_dir() and DEFAULT_CKPT.is_file()
    return {
        "method": "hisplat",
        "repo": str(REPO_DIR),
        "default_ckpt": str(DEFAULT_CKPT),
        "checkpoint_source": "local hisplat_re10k.ckpt (Google Drive / Baidu originally)",
        "renderer": "classic_3dgs_dilation_0.3px",
        "views": "official 6v index; 4v = 4-of-6 slice",
        "eval_entry": "scripts/eval_baseline_ff.py --method hisplat",
        "status": "ready" if ready else "missing_ckpt_or_repo",
    }
