"""AnySplat adapter stub (pose-free; align predicted cameras to GT targets per src/eval_nvs.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

REPO_DIR = Path(__file__).resolve().parents[2] / "third_party" / "anysplat"
HF_WEIGHTS = "lhjiang/anysplat"


def describe() -> Dict[str, Any]:
    return {
        "method": "anysplat",
        "repo": str(REPO_DIR),
        "weights": HF_WEIGHTS,
        "pose_free": True,
        "alignment": "follow_src/eval_nvs.py_record_method",
        "volodsplat_reported_1x": 19.05,
        "status": "skipped_monday_deadline",  # pose-free path not wired; run_baselines_ff skips unless status==ready
    }
