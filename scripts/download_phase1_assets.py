"""Download Phase 1 assets:
1. DepthSplat RE10K checkpoints (haofeixu/depthsplat 2v ViT-B + lhmd/VolSplat 6v baseline).
2. 50-scene DL3DV-Benchmark subset with high-res frames (nerfstudio/images_2) + frozen eval splits.
3. Octree-GS released Mip-NeRF 360 checkpoints (bicycle, garden, room, kitchen).
4. Mip-NeRF 360 dataset (360_v2.zip) for those scenes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

WORKSPACE = Path("/mnt/c/Users/Daniel/740_Test_Piece")
CKPT_DIR = WORKSPACE / "checkpoints"
DL3DV_DIR = WORKSPACE / "dl3dv" / "benchmark_hr"
MIP360_DIR = WORKSPACE / "mipnerf360"
REPO_ROOT = WORKSPACE / "scale-splat"

OCTREE_GDRIVE_IDS = {
    "bicycle": "1Cgy4ZhoT8xi8W6cqkl7HCS-xGKim1Rda",
    "garden": "1DL2YSzb0lRgqBqeot7Be_hlRTvZKIZKE",
    "room": "1CxZJaLkEVYosCOFHuqNcPXlFIeQ08Og9",
    "kitchen": "1CxH_QQdGccawvCXEDywpOH6cefFfcmpM",
}


def download_depthsplat_ckpts() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    targets = [
        ("haofeixu/depthsplat", "depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth"),
        ("lhmd/VolSplat", "depthsplat-re10k-baseline-256x256.ckpt"),
    ]
    for repo_id, fname in targets:
        dst = CKPT_DIR / fname
        if dst.exists() and dst.stat().st_size > 10_000_000:
            print(f"[skip] {dst.name} already present ({dst.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"[dl] {repo_id}/{fname} -> {dst}", flush=True)
        path = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="model",
            local_dir=str(CKPT_DIR),
        )
        print(f"[ok] {path}", flush=True)


def download_dl3dv_subset(num_scenes: int = 30, workers: int = 4) -> None:
    out_dir = WORKSPACE / "dl3dv" / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.dataset_info("lhmd/dl3dv_bench_torch_960", files_metadata=True)
    torch_files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".torch"))
    has_index = any(s.rfilename == "index.json" for s in info.siblings)

    step = len(torch_files) / min(num_scenes, len(torch_files))
    selected = [torch_files[int(i * step)] for i in range(min(num_scenes, len(torch_files)))]
    print(f"[dl3dv] Downloading {len(selected)}/{len(torch_files)} chunks from lhmd/dl3dv_bench_torch_960 -> {out_dir}", flush=True)

    def _dl(fname: str) -> str:
        dst = out_dir / fname
        if dst.exists() and dst.stat().st_size > 1_000_000:
            return fname
        hf_hub_download(
            repo_id="lhmd/dl3dv_bench_torch_960",
            filename=fname,
            repo_type="dataset",
            local_dir=str(out_dir),
        )
        return fname

    if has_index:
        _dl("index.json")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_dl, f) for f in selected]
        for fut in as_completed(futs):
            f = fut.result()
            done += 1
            print(f"  [dl3dv] {done}/{len(selected)} ({f})", flush=True)

    # Build a local index.json covering exactly the downloaded chunks so VolSplat/DepthSplat
    # loaders only open present chunks.
    import torch
    local_index = {}
    for f in selected:
        chunk = torch.load(out_dir / f, map_location="cpu")
        for ex in chunk:
            local_index[ex["key"]] = f
    (out_dir / "index.json").write_text(json.dumps(local_index, indent=2))
    print(f"[dl3dv] Wrote {out_dir / 'index.json'} with {len(local_index)} scenes.", flush=True)

    # Also build frozen 2v and 6v splits matched to these scenes.
    idx_2v = json.loads((REPO_ROOT / "third_party/depthsplat/assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json").read_text())
    idx_6v = json.loads((REPO_ROOT / "third_party/depthsplat/assets/dl3dv_start_0_distance_50_ctx_6v_video_0_50.json").read_text())
    split_2v, split_6v = {}, {}
    for k in sorted(local_index.keys()):
        if idx_2v.get(k) is not None:
            split_2v[k] = idx_2v[k]
        if idx_6v.get(k) is not None:
            ctx6 = idx_6v[k]["context"]
            cands = [t for t in idx_6v[k]["target"] if t not in set(ctx6)]
            tgt6 = [cands[int(len(cands) * q)] for q in (0.15, 0.40, 0.65, 0.85)]
            split_6v[k] = {"context": ctx6, "target": tgt6}
    (REPO_ROOT / "eval/splits/dl3dv_eval_2v.json").write_text(json.dumps(split_2v, indent=2))
    (REPO_ROOT / "eval/splits/dl3dv_eval_6v.json").write_text(json.dumps(split_6v, indent=2))
    print(f"[dl3dv] Frozen eval splits: 2v={len(split_2v)}, 6v={len(split_6v)}", flush=True)


def download_octreegs_ckpts() -> None:
    out_dir = CKPT_DIR / "octree-gs"
    out_dir.mkdir(parents=True, exist_ok=True)
    import gdown

    for scene, file_id in OCTREE_GDRIVE_IDS.items():
        scene_dir = out_dir / scene
        if scene_dir.exists() and any(scene_dir.rglob("point_cloud.ply")):
            print(f"[skip] octree-gs/{scene} already extracted", flush=True)
            continue
        zip_path = out_dir / f"{scene}.zip"
        if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
            url = f"https://drive.google.com/uc?id={file_id}"
            print(f"[dl] octree-gs {scene} from {url}", flush=True)
            gdown.download(id=file_id, output=str(zip_path), quiet=False)
        print(f"[extract] {zip_path} -> {scene_dir}", flush=True)
        scene_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(scene_dir)
        zip_path.unlink(missing_ok=True)
    print("[octree-gs] Done!", flush=True)


def download_mipnerf360() -> None:
    MIP360_DIR.mkdir(parents=True, exist_ok=True)
    needed_scenes = list(OCTREE_GDRIVE_IDS.keys())
    if all((MIP360_DIR / s / "sparse").exists() for s in needed_scenes):
        print("[skip] mipnerf360 scenes already present", flush=True)
        return
    zip_path = MIP360_DIR / "360_v2.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 10_000_000_000:
        url = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
        print(f"[dl] Mip-NeRF 360 {url} -> {zip_path} (~11.8 GB)", flush=True)
        subprocess.run(
            ["curl", "-L", "-C", "-", "--progress-bar", "-o", str(zip_path), url],
            check=True,
        )
    print(f"[extract] Extracting {needed_scenes} from {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.namelist()
            if any(m.startswith(f"{s}/") for s in needed_scenes)
        ]
        print(f"  extracting {len(members)} entries...", flush=True)
        zf.extractall(MIP360_DIR, members=members)
    print("[mipnerf360] Done!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "depthsplat", "dl3dv", "octreegs", "mipnerf360"],
    )
    p.add_argument("--dl3dv_scenes", type=int, default=50)
    args = p.parse_args()

    if args.only in ("all", "depthsplat"):
        download_depthsplat_ckpts()
    if args.only in ("all", "dl3dv"):
        download_dl3dv_subset(num_scenes=args.dl3dv_scenes)
    if args.only in ("all", "octreegs"):
        download_octreegs_ckpts()
    if args.only in ("all", "mipnerf360"):
        download_mipnerf360()


if __name__ == "__main__":
    main()
