"""Benchmark render FPS & ms/view at larger output resolutions (up to 1080p / 1440p).

Also directly compares direct 1/4x rendering vs 4x-supersample+downsample at high native
resolutions (e.g. 1024x1024 -> 256x256 and 1080x1920 -> 270x480) where supersampling pays
the full 16x pixel-fill cost.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from eval.metrics import make_zoom_out_gt
from eval.multiscale import (
    SceneGaussians,
    _load_volsplat_model_and_loader,
    _move_to_cuda,
    cov3d_to_scales_quats,
    render_gaussians_dilation,
    render_gaussians_mip,
    scale_intrinsics_and_size,
)


RESOLUTIONS: List[Tuple[str, Tuple[int, int]]] = [
    ("64x64 (1/4x of 256)", (64, 64)),
    ("128x128 (1/2x of 256)", (128, 128)),
    ("256x256 (1x native)", (256, 256)),
    ("512x512 (2x)", (512, 512)),
    ("1024x1024 (4x)", (1024, 1024)),
    ("270x480 (1/4x of 1080p)", (270, 480)),
    ("540x960 (1/2x of 1080p)", (540, 960)),
    ("1080x1920 (1080p)", (1080, 1920)),
    ("1440x2560 (1440p)", (1440, 2560)),
]


@torch.no_grad()
def _time_render(
    sg: SceneGaussians,
    ext: torch.Tensor,
    intr_norm: torch.Tensor,
    near: torch.Tensor,
    far: torch.Tensor,
    hw: Tuple[int, int],
    screen_filter: str,
    eps2d: float,
    warmup: int = 1,
    repeats: int = 3,
    downsample_to: Tuple[int, int] | None = None,
) -> Dict[str, float]:
    h, w = hw
    v = int(ext.shape[0])
    scaled_px = intr_norm.clone()
    scaled_px[..., 0, 0] = intr_norm[..., 0, 0] * w
    scaled_px[..., 0, 2] = intr_norm[..., 0, 2] * w
    scaled_px[..., 1, 1] = intr_norm[..., 1, 1] * h
    scaled_px[..., 1, 2] = intr_norm[..., 1, 2] * h

    def _run_once():
        if screen_filter == "dilation":
            img = render_gaussians_dilation(sg, ext, intr_norm, near, far, hw)
        else:
            img = render_gaussians_mip(sg, ext, scaled_px, near, far, hw, eps2d=eps2d)
        if downsample_to is not None:
            img = make_zoom_out_gt(img.clamp(0.0, 1.0), downsample_to)
        return img

    for _ in range(warmup):
        _ = _run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = _run_once()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / v)

    ms_per_view = float(np.median(times) * 1000.0)
    fps = float(1000.0 / max(ms_per_view, 1e-9))
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
    return {"ms_per_view": round(ms_per_view, 3), "fps": round(fps, 1), "peak_vram_mb": round(peak_vram_mb, 1)}


@torch.no_grad()
def bench_checkpoint(
    name: str,
    checkpoint: Path,
    screen_filter: str,
    dataset_root: Path,
    index_path: Path,
    n_scenes: int = 5,
) -> Dict[str, object]:
    model, loader, _, adapter = _load_volsplat_model_and_loader(
        volsplat_root=Path("third_party/volsplat"),
        checkpoint_path=checkpoint,
        dataset_root=dataset_root,
        index_path=index_path,
        num_context_views=6,
        test_chunk_interval=10,
        build_loader=True,
    )
    eps2d = float(adapter.spec.eps2d) if adapter is not None else 0.3

    per_res: Dict[str, List[Dict[str, float]]] = {lbl: [] for lbl, _ in RESOLUTIONS}
    ss_pairs = [
        ("1024->256 (4x SS vs 256)", (1024, 1024), (256, 256)),
        ("1080p->270p (4x SS vs 270p)", (1080, 1920), (270, 480)),
        ("1080p->540p (2x SS vs 540p)", (1080, 1920), (540, 960)),
    ]
    per_ss: Dict[str, List[Dict[str, float]]] = {lbl: [] for lbl, _, _ in ss_pairs}
    gs_counts = []

    for idx, batch in enumerate(loader):
        if idx >= n_scenes:
            break
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        if adapter is not None:
            g_out = adapter.encode_gaussians(batch["context"], global_step=0, deterministic=False, training=False)
            sg = SceneGaussians(
                means=g_out["means"][0],
                covariances=g_out["covariances"][0],
                scales=g_out["scales"][0],
                rotations=g_out["rotations_wxyz"][0],
                harmonics=g_out["harmonics"][0],
                opacities=g_out["opacities"][0],
            )
            del g_out
        else:
            enc_out = model.encoder(batch["context"], global_step=0, deterministic=False)
            raw_g = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
            sc, qt = cov3d_to_scales_quats(raw_g.covariances[0]) if screen_filter == "mip" else (None, None)
            sg = SceneGaussians(
                means=raw_g.means[0],
                covariances=raw_g.covariances[0],
                scales=sc,
                rotations=qt,
                harmonics=raw_g.harmonics[0],
                opacities=raw_g.opacities[0],
            )
            del enc_out
        torch.cuda.empty_cache()
        gs_counts.append(sg.num_gaussians)

        ext = batch["target"]["extrinsics"][0]
        intr = batch["target"]["intrinsics"][0]
        near = batch["target"]["near"][0]
        far = batch["target"]["far"][0]

        for lbl, hw in RESOLUTIONS:
            per_res[lbl].append(_time_render(sg, ext, intr, near, far, hw, screen_filter, eps2d))
        for lbl, src_hw, dst_hw in ss_pairs:
            per_ss[lbl].append(
                _time_render(sg, ext, intr, near, far, src_hw, screen_filter, eps2d, downsample_to=dst_hw)
            )

    agg_res = {}
    for lbl, recs in per_res.items():
        ms = float(np.mean([r["ms_per_view"] for r in recs]))
        agg_res[lbl] = {
            "ms_per_view": round(ms, 3),
            "fps": round(1000.0 / max(ms, 1e-9), 1),
            "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in recs])), 1),
        }
    agg_ss = {}
    for lbl, recs in per_ss.items():
        ms = float(np.mean([r["ms_per_view"] for r in recs]))
        agg_ss[lbl] = {
            "ms_per_view": round(ms, 3),
            "fps": round(1000.0 / max(ms, 1e-9), 1),
            "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in recs])), 1),
        }
    return {
        "name": name,
        "checkpoint": str(checkpoint),
        "screen_filter": screen_filter,
        "eps2d": eps2d,
        "n_scenes": len(gs_counts),
        "mean_gaussians": float(np.mean(gs_counts)),
        "resolutions": agg_res,
        "supersample_large": agg_ss,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--index_path", type=str, default="eval/splits/re10k_eval_6v.json")
    p.add_argument("--n_scenes", type=int, default=5)
    p.add_argument("--output_json", type=str, default="reports/phase2/large_output_fps.json")
    args = p.parse_args()

    targets = [
        ("volsplat_baseline", Path("/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt"), "dilation"),
        ("p2_3a_both_no_obal_bn6v", Path("outputs/p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt"), "mip"),
        ("p2_5_strong_baseline_ms_bn6v", Path("outputs/p2_5_strong_baseline_ms/ckpt_step_030000_bn6v.pt"), "mip"),
    ]
    out = {}
    for name, ckpt, flt in targets:
        if not ckpt.exists():
            ckpt = Path(str(ckpt).replace("_bn6v.pt", ".pt"))
        print(f"\n=== Benchmarking {name} ({flt}) from {ckpt} ===", flush=True)
        res = bench_checkpoint(name, ckpt, flt, Path(args.dataset_root), Path(args.index_path), n_scenes=args.n_scenes)
        out[name] = res
        for lbl, m in res["resolutions"].items():
            print(f"  {lbl:28s} | {m['ms_per_view']:7.3f} ms/view | {m['fps']:7.1f} FPS | {m['peak_vram_mb']:6.1f} MB", flush=True)
        print("  --- High-Res Supersample+Downsample ---", flush=True)
        for lbl, m in res["supersample_large"].items():
            print(f"  {lbl:28s} | {m['ms_per_view']:7.3f} ms/view | {m['fps']:7.1f} FPS | {m['peak_vram_mb']:6.1f} MB", flush=True)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
