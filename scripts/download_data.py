"""Task 0.3: Dataset inspector and incremental downloader for RE10K / ACID.

Downloads preprocessed RE10K (`lhmd/re10k_torch`) and/or ACID (`lhmd/acid_torch`)
into `C:\\Users\\Daniel\\740_Test_Piece\\{re10k,acid}` (mounted in WSL2 at
`/mnt/c/Users/Daniel/740_Test_Piece/{re10k,acid}`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from huggingface_hub import HfApi, hf_hub_download


def list_repo_files(repo_id: str) -> List[tuple[str, int]]:
    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=True)
    out = []
    for sib in info.siblings:
        out.append((sib.rfilename, sib.size or 0))
    return sorted(out, key=lambda x: x[0])


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect and download RE10K/ACID chunks from HuggingFace.")
    p.add_argument("--dataset", type=str, default="re10k", choices=["re10k", "acid"])
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--inspect_only", action="store_true")
    p.add_argument(
        "--test_chunk_interval",
        type=int,
        default=10,
        help="Download every N-th test chunk (1 = all test chunks; 10 = VolSplat eval protocol).",
    )
    p.add_argument(
        "--all_test_chunks",
        action="store_true",
        help="Download all test/*.torch chunks (needed for exact test_chunk_interval indexing in DatasetRE10k).",
    )
    p.add_argument(
        "--num_train_chunks",
        type=int,
        default=2,
        help="Number of train/*.torch chunks to download (0 = none, -1 = all).",
    )
    args = p.parse_args()

    repo_id = "lhmd/re10k_torch" if args.dataset == "re10k" else "lhmd/acid_torch"
    files = list_repo_files(repo_id)

    test_torch = [(f, sz) for f, sz in files if f.startswith("test/") and f.endswith(".torch")]
    train_torch = [(f, sz) for f, sz in files if f.startswith("train/") and f.endswith(".torch")]
    meta_files = [(f, sz) for f, sz in files if f.endswith("index.json")]

    test_gb = sum(sz for _, sz in test_torch) / (1024.0 ** 3)
    train_gb = sum(sz for _, sz in train_torch) / (1024.0 ** 3)
    print(f"Repo: {repo_id}")
    print(f"  test/*.torch:  {len(test_torch)} files ({test_gb:.2f} GB)")
    print(f"  train/*.torch: {len(train_torch)} files ({train_gb:.2f} GB)")
    print(f"  index.json:    {[f for f, _ in meta_files]}")

    if args.inspect_only:
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    to_download: List[tuple[str, int]] = []
    to_download.extend(meta_files)

    if args.all_test_chunks:
        to_download.extend(test_torch)
    else:
        # VolSplat's DatasetRE10k slices `sorted(test/*.torch)[::10]`.
        # If we only download every 10th chunk, we create 0-byte placeholders? NO — better:
        # check total test size first; if downloading subset, pass test_chunk_interval=1 when running!
        # Even better: check if full test set fits comfortably (~2-8 GB) and download all test chunks!
        to_download.extend(test_torch[:: args.test_chunk_interval])

    if args.num_train_chunks < 0:
        to_download.extend(train_torch)
    elif args.num_train_chunks > 0:
        to_download.extend(train_torch[: args.num_train_chunks])

    total_gb = sum(sz for _, sz in to_download) / (1024.0 ** 3)
    print(f"Downloading {len(to_download)} files ({total_gb:.2f} GB) to {out_dir} ...")

    for i, (rfilename, sz) in enumerate(to_download, 1):
        dest = out_dir / rfilename
        if dest.exists() and (sz == 0 or dest.stat().st_size == sz):
            print(f"[{i}/{len(to_download)}] SKIP (exists): {rfilename}")
            continue
        print(f"[{i}/{len(to_download)}] GET ({sz / 1024**2:.1f} MB): {rfilename}", flush=True)
        hf_hub_download(
            repo_id=repo_id,
            filename=rfilename,
            repo_type="dataset",
            local_dir=str(out_dir),
        )
    print("Download complete!")


if __name__ == "__main__":
    main()
