"""Download the full RE10K train split from lhmd/re10k_torch with atomic writes,
deterministic shuffled order, retry/backoff, and a disk-space safety guard.

Features:
- Uses direct resolve URLs / hf_hub_download with atomic `.part` -> `.torch` rename so
  any `.torch` file on disk is guaranteed complete.
- Downloads chunks in a fixed-seed random permutation so any partial prefix is already
  a uniformly random subset of RE10K train scenes.
- Automatically halts cleanly if free disk space drops below `--min_free_gb` (default 80 GB).
- Never touches the frozen `test/` split.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

from huggingface_hub import hf_hub_download


def _free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024.0 ** 3)


def _download_one(
    repo_id: str,
    chunk_name: str,
    train_dir: Path,
    min_free_gb: float,
    max_retries: int = 8,
) -> Tuple[str, str, int]:
    dest = train_dir / chunk_name
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        return chunk_name, "skip", dest.stat().st_size

    if _free_gb(train_dir) < min_free_gb:
        return chunk_name, "low_disk", 0

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/train/{chunk_name}"
    part = train_dir / f".{chunk_name}.part"

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "scale-splat/1.0"})
            hf_token = os.environ.get("HF_TOKEN")
            if hf_token:
                req.add_header("Authorization", f"Bearer {hf_token}")
            with urllib.request.urlopen(req, timeout=120) as resp:
                expected_len = resp.headers.get("Content-Length")
                expected_bytes = int(expected_len) if expected_len else None
                written = 0
                with open(part, "wb") as f:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        written += len(buf)
            if expected_bytes is not None and written != expected_bytes:
                raise IOError(f"Short read: {written} != {expected_bytes}")
            part.replace(dest)
            return chunk_name, "ok", written
        except urllib.error.HTTPError as e:
            if part.exists():
                part.unlink(missing_ok=True)
            if e.code == 429:
                wait = min(120.0, 5.0 * (2 ** attempt)) + random.uniform(0.5, 3.0)
                time.sleep(wait)
            elif e.code >= 500:
                time.sleep(min(60.0, 2.0 * (2 ** attempt)))
            else:
                return chunk_name, f"http_{e.code}", 0
        except Exception as e:
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt + 1 == max_retries:
                return chunk_name, f"err:{e}", 0
            time.sleep(min(60.0, 2.0 * (2 ** attempt)))

    return chunk_name, "failed", 0


def main() -> None:
    p = argparse.ArgumentParser(description="Download RE10K train split from lhmd/re10k_torch.")
    p.add_argument("--re10k_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--repo_id", type=str, default="lhmd/re10k_torch")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_chunks", type=int, default=None, help="Optional cap on total chunks (None = full train split)")
    p.add_argument("--min_free_gb", type=float, default=80.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(args.re10k_root)
    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    # Clean up any leftover .part files from prior interrupted runs
    for pf in train_dir.glob(".*.part"):
        pf.unlink(missing_ok=True)

    # Ensure train/index.json exists
    idx_path = train_dir / "index.json"
    if not idx_path.exists():
        hf_hub_download(args.repo_id, "train/index.json", repo_type="dataset", local_dir=str(root))
    idx = json.loads(idx_path.read_text())
    all_chunks = sorted(set(idx.values()))

    rng = random.Random(args.seed)
    shuffled = list(all_chunks)
    rng.shuffle(shuffled)
    if args.max_chunks is not None:
        target_chunks = shuffled[: args.max_chunks]
    else:
        target_chunks = shuffled

    existing = {p.name for p in train_dir.glob("*.torch") if p.stat().st_size > 1024 * 1024}
    todo = [c for c in target_chunks if c not in existing]
    print(
        f"[RE10K train] Total chunks={len(all_chunks)} ({len(idx)} scenes) | "
        f"Target={len(target_chunks)} | Already on disk={len(existing)} | To download={len(todo)} | "
        f"Free disk={_free_gb(train_dir):.1f} GB",
        flush=True,
    )

    if not todo:
        print("[RE10K train] Nothing left to download.", flush=True)
        return

    t0 = time.perf_counter()
    done_ok = 0
    done_bytes = 0
    done_fail = 0
    stopped_low_disk = False

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(_download_one, args.repo_id, c, train_dir, args.min_free_gb): c
            for c in todo
        }
        for i, fut in enumerate(as_completed(futs), 1):
            cname, status, nbytes = fut.result()
            if status == "ok":
                done_ok += 1
                done_bytes += nbytes
            elif status == "low_disk":
                stopped_low_disk = True
            elif status != "skip":
                done_fail += 1
                print(f"  [WARN] {cname}: {status}", flush=True)

            if i % 50 == 0 or i == len(todo):
                dt = max(time.perf_counter() - t0, 1e-6)
                mb_s = (done_bytes / (1024.0 ** 2)) / dt
                total_on_disk = len(existing) + done_ok
                approx_scenes = int(round(total_on_disk * (len(idx) / len(all_chunks))))
                print(
                    f"  [{total_on_disk}/{len(target_chunks)} chunks | ~{approx_scenes:,} scenes] "
                    f"new={done_ok} fail={done_fail} | {done_bytes/(1024**3):.2f} GB @ {mb_s:.1f} MB/s | "
                    f"free={_free_gb(train_dir):.1f} GB",
                    flush=True,
                )
            if stopped_low_disk:
                print(f"[STOP] Free disk reached < {args.min_free_gb:.1f} GB; stopping cleanly.", flush=True)
                for f in futs:
                    f.cancel()
                break

    print(
        f"[DONE] Downloaded {done_ok} new chunks ({done_bytes/(1024**3):.2f} GB), "
        f"total on disk={len(existing)+done_ok}/{len(all_chunks)}, fail={done_fail}",
        flush=True,
    )


if __name__ == "__main__":
    main()
