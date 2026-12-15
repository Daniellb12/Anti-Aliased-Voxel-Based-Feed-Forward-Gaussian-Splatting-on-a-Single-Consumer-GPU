"""VolSplat ACID protocol: every 10th test chunk (~189 of 1,948 eval scenes)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPECTED = 189
LO, HI = 150, 250


def acid_test_chunk_interval(dataset_root: Path) -> int:
    """If the full ACID test tree is on disk, slice [::10]; if we already
    downloaded only every 10th file, use interval 1 so we do not thin twice."""
    n = len(list((dataset_root / "test").glob("*.torch")))
    if n >= 200:
        return 10
    return 1


def assert_acid_scene_count(json_path: Path) -> int:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    n = int(payload.get("num_scenes", -1))
    if n > 1000:
        raise SystemExit(
            f"ACID protocol FAIL: {json_path} has {n} scenes (full ~1948). "
            "Set test_chunk_interval=10 on the full test tree before continuing."
        )
    if n < LO or n > HI:
        raise SystemExit(
            f"ACID protocol unexpected count: {json_path} has {n} scenes "
            f"(want ~{EXPECTED}, range {LO}–{HI})."
        )
    print(f"[ACID] {json_path.name}: {n} scenes (protocol ~{EXPECTED})", flush=True)
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--print_interval", action="store_true")
    p.add_argument("--dataset_root", default="/mnt/c/Users/Daniel/740_Test_Piece/acid")
    p.add_argument("--check_json", default=None)
    args = p.parse_args()
    root = Path(args.dataset_root)
    if args.print_interval:
        print(acid_test_chunk_interval(root))
    if args.check_json:
        assert_acid_scene_count(Path(args.check_json))


if __name__ == "__main__":
    main()
