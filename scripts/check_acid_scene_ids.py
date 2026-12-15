#!/usr/bin/env python3
"""Assert ACID JSONs use the exact same scene ID list as VolSplat (not just N=173)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REF = REPO / "reports/phase2/official_acid_6v_volsplat_baseline.json"
CANDIDATES = [
    REPO / "reports/phase3/official_acid_6v_p3_5_ctrl_flat_in.json",
    REPO / "reports/phase3/official_acid_6v_p3_5_ctrl_flat_in_1xonly.json",
    REPO / "reports/baselines/official_acid_6v_depthsplat.json",
    REPO / "reports/baselines/official_acid_6v_mvsplat.json",
    REPO / "reports/baselines/official_acid_6v_pixelsplat.json",
    REPO / "reports/baselines/official_acid_6v_hisplat.json",
]


def main() -> int:
    if not REF.is_file():
        print(f"MISSING ref {REF}")
        return 2
    ref_scenes = json.loads(REF.read_text(encoding="utf-8"))["scenes"]
    ref_set = list(ref_scenes)
    print(f"VolSplat ACID ref N={len(ref_set)}")
    bad = 0
    for path in CANDIDATES:
        if not path.is_file():
            print(f"PENDING {path.relative_to(REPO)}")
            continue
        scenes = json.loads(path.read_text(encoding="utf-8"))["scenes"]
        if scenes == ref_set:
            print(f"OK exact match  N={len(scenes)}  {path.relative_to(REPO)}")
        else:
            bad += 1
            only_ref = sorted(set(ref_set) - set(scenes))
            only_new = sorted(set(scenes) - set(ref_set))
            order = "order differs" if set(scenes) == set(ref_set) else "set differs"
            print(
                f"FAIL {path.relative_to(REPO)} N={len(scenes)} ({order}); "
                f"only_ref={len(only_ref)} only_new={len(only_new)}"
            )
            if only_ref[:3]:
                print(f"  only_ref sample: {only_ref[:3]}")
            if only_new[:3]:
                print(f"  only_new sample: {only_new[:3]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
