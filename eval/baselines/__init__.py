"""Common helpers for feed-forward baseline adapters.

Adapters live in eval/baselines/<method>.py and MUST NOT edit third_party.
Each adapter exports SceneGaussians (or a list of them) for eval/multiscale.py.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class BaselineMeta:
    method: str
    repo: str
    commit: str
    checkpoint: str
    checkpoint_sha256: str
    num_context_views: int
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_pinned_commit(repo_name: str, pinned_path: Path) -> Optional[str]:
    if not pinned_path.exists():
        return None
    for line in pinned_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if parts and parts[0] == repo_name and len(parts) >= 2:
            return parts[1]
    return None
