"""Phase 1 Task 1.5 (Redo): PSNR & LPIPS vs. Gaussians-rendered Pareto curves on Octree-GS.

Addresses Gate 1 review Point 2:
- Ignore 2D-mip rows (Octree-GS checkpoints were trained with classic dilation, not mip).
- Sweep ONE global k for the footprint rule (footprint_z and footprint_d) across all
  scales/focal lengths, and sweep the distance threshold bias per scale.
- Report PSNR and LPIPS as a function of Gaussians rendered per frame, comparing the
  two rules at MATCHED Gaussian counts (interpolated along each Pareto curve).
- No training.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from scripts.phase1_octreegs_premise import (
    Mip360Camera,
    OctreeGSModel,
    eval_rule_on_cameras,
    load_gt_for_focal_sweep,
    load_gt_for_scale,
    load_mip360_test_cameras,
)


def _eval_footprint_k(
    model: OctreeGSModel,
    cam_items: List[Tuple[Mip360Camera, torch.Tensor, int, int, torch.Tensor, float]],
    rule: str,
    k_mult: float,
) -> Dict[str, float]:
    """Evaluate footprint rule with global multiplier `k_mult` on the 1x-calibrated k.

    Since pred_level = log2((voxel_size * f_target) / (k_mult * k_ref * d)) / log2(fork) + extra_level
                     = log2((standard_dist / d) * (f_target / f_ref)) / log2(fork) - log2(k_mult)/log2(fork) + extra_level,
    varying one global `k_mult` shifts `pred_level` uniformly by `-log2(k_mult)/log2(fork)`
    across ALL scales and ALL focal lengths.
    """
    bias = -math.log2(k_mult) / math.log2(model.fork)
    psnrs, ssims, lpipss, gs_counts = [], [], [], []
    with torch.no_grad():
        for cam, gt_cpu, w, h, K_cpu, f_ref_px in cam_items:
            w2c = torch.from_numpy(cam.w2c).to(model.device)
            c2w = torch.from_numpy(cam.c2w).to(model.device)
            K_px = K_cpu.to(model.device)
            f_target_px = float(0.5 * (K_cpu[0, 0].item() + K_cpu[1, 1].item()))

            cam_center = c2w[:3, 3]
            rel = model.anchor_center - cam_center.unsqueeze(0)
            if rule == "footprint_z":
                cam_fwd = c2w[:3, 2]
                d = torch.clamp((rel * cam_fwd.unsqueeze(0)).sum(dim=1), min=1e-4)
            elif rule == "footprint_d":
                d = torch.clamp(rel.norm(dim=1), min=1e-4)
            else:
                raise ValueError(rule)

            pred_level = (
                torch.log2((model.standard_dist / d) * (f_target_px / f_ref_px))
                / math.log2(model.fork)
                + bias
                + model.extra_level
            )
            int_level, prog, tmask = model._map_to_int_level(pred_level)
            mask = model.level.squeeze(1) <= int_level

            pred, n_gs = model.generate_and_render(
                w2c=w2c,
                c2w=c2w,
                K_px=K_px,
                width=w,
                height=h,
                anchor_mask=mask,
                prog=prog,
                tmask=tmask,
                rasterize_mode="classic",
            )
            gt = gt_cpu.to(model.device)
            from eval.metrics import compute_lpips, compute_psnr, compute_ssim

            psnrs.append(float(compute_psnr(gt.unsqueeze(0), pred.unsqueeze(0)).item()))
            ssims.append(float(compute_ssim(gt.unsqueeze(0), pred.unsqueeze(0)).item()))
            lpipss.append(float(compute_lpips(gt.unsqueeze(0), pred.unsqueeze(0)).item()))
            gs_counts.append(float(n_gs))
            del pred, gt

    return {
        "k_mult": float(k_mult),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "lpips": float(np.mean(lpipss)),
        "gaussians": float(np.mean(gs_counts)),
    }


def _interp_at_gs(curve: List[Dict[str, float]], target_gs: float, metric: str) -> float:
    """Linearly interpolate metric(gaussians) along a sorted curve; NaN if out of range."""
    pts = sorted(curve, key=lambda r: r["gaussians"])
    xs = [p["gaussians"] for p in pts]
    ys = [p[metric] for p in pts]
    if target_gs < xs[0] or target_gs > xs[-1]:
        return float("nan")
    return float(np.interp(target_gs, xs, ys))


def run_scene_pareto(
    scene: str,
    mip360_root: Path,
    octree_ckpt_root: Path,
    scales: Sequence[float],
    focal_scales: Sequence[float],
    dist_biases: Sequence[float],
    k_mults: Sequence[float],
) -> Dict[str, object]:
    print(f"\n================ Pareto Sweep: {scene} (classic dilation) ================", flush=True)
    cams = load_mip360_test_cameras(mip360_root / scene)
    model = OctreeGSModel(octree_ckpt_root / scene)
    f_ref_list = [0.5 * (c.fx_norm * c.base_w + c.fy_norm * c.base_h) for c in cams]

    scale_curves: Dict[str, Dict[str, object]] = {}
    for s in scales:
        cam_items = []
        for c, f_ref in zip(cams, f_ref_list):
            gt, w_s, h_s, K = load_gt_for_scale(c, s)
            cam_items.append((c, gt, w_s, h_s, K, f_ref))

        dist_cache: Dict[float, Dict[str, float]] = {}
        dist_pts = []
        for b in dist_biases:
            r = eval_rule_on_cameras(
                model, cam_items, "distance_bias", level_bias=b, rasterize_mode="classic",
                compute_lpips_flag=True, compute_ssim_flag=True,
            )
            r["bias"] = float(b)
            dist_cache[round(float(b), 4)] = r
            dist_pts.append(r)

        fpz_pts = [_eval_footprint_k(model, cam_items, "footprint_z", km) for km in k_mults]
        fpd_pts = []
        for km in k_mults:
            eq_b = round(math.log2(s) - math.log2(km), 4)
            if eq_b in dist_cache:
                c = dict(dist_cache[eq_b])
                c["k_mult"] = float(km)
                fpd_pts.append(c)
            else:
                fpd_pts.append(_eval_footprint_k(model, cam_items, "footprint_d", km))

        scale_curves[str(s)] = {
            "resolution": [cam_items[0][3], cam_items[0][2]],
            "distance_curve": dist_pts,
            "footprint_z_curve": fpz_pts,
            "footprint_d_curve": fpd_pts,
        }
        # Quick summary at ~50% of max Gaussians
        max_gs = max(p["gaussians"] for p in dist_pts)
        mid_gs = 0.5 * max_gs
        d_mid = _interp_at_gs(dist_pts, mid_gs, "psnr")
        fz_mid = _interp_at_gs(fpz_pts, mid_gs, "psnr")
        fd_mid = _interp_at_gs(fpd_pts, mid_gs, "psnr")
        print(
            f"  [Scale {s:>4}x] @50% GS ({mid_gs/1e3:.0f}k): "
            f"dist={d_mid:.2f}dB | fp_z={fz_mid:.2f}dB ({fz_mid-d_mid:+.2f}) | fp_d={fd_mid:.2f}dB ({fd_mid-d_mid:+.2f})",
            flush=True,
        )
        del cam_items
        torch.cuda.empty_cache()

    # Focal sweep at fixed 0.5x resolution
    focal_curves: Dict[str, Dict[str, object]] = {}
    out_w = max(1, int(round(cams[0].base_w * 0.5)))
    out_h = max(1, int(round(cams[0].base_h * 0.5)))
    for fs in focal_scales:
        cam_items = []
        for c, f_ref in zip(cams, f_ref_list):
            gt, K = load_gt_for_focal_sweep(c, out_w, out_h, focal_scale=fs)
            cam_items.append((c, gt, out_w, out_h, K, f_ref))

        dist_cache_f: Dict[float, Dict[str, float]] = {}
        dist_pts = []
        for b in dist_biases:
            r = eval_rule_on_cameras(
                model, cam_items, "distance_bias", level_bias=b, rasterize_mode="classic",
                compute_lpips_flag=True, compute_ssim_flag=True,
            )
            r["bias"] = float(b)
            dist_cache_f[round(float(b), 4)] = r
            dist_pts.append(r)

        fpz_pts = [_eval_footprint_k(model, cam_items, "footprint_z", km) for km in k_mults]
        fpd_pts = []
        for km in k_mults:
            eq_b = round(math.log2(0.5 * fs) - math.log2(km), 4)
            if eq_b in dist_cache_f:
                c = dict(dist_cache_f[eq_b])
                c["k_mult"] = float(km)
                fpd_pts.append(c)
            else:
                fpd_pts.append(_eval_footprint_k(model, cam_items, "footprint_d", km))

        focal_curves[str(fs)] = {
            "resolution": [out_h, out_w],
            "distance_curve": dist_pts,
            "footprint_z_curve": fpz_pts,
            "footprint_d_curve": fpd_pts,
        }
        del cam_items
        torch.cuda.empty_cache()

    return {
        "scene": scene,
        "num_views": len(cams),
        "levels": model.levels,
        "scale_curves": scale_curves,
        "focal_curves": focal_curves,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Task 1.5 Pareto curves: PSNR/LPIPS vs Gaussians rendered.")
    p.add_argument("--mip360_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/mipnerf360")
    p.add_argument("--octree_ckpt_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/octree-gs")
    p.add_argument("--scenes", type=str, default="garden,bicycle,room,kitchen")
    p.add_argument("--scales", type=str, default="0.25,0.5,1.0,2.0")
    p.add_argument("--focal_scales", type=str, default="1.0,2.0,4.0")
    p.add_argument("--output_json", type=str, default="reports/phase1/1.5_octreegs_pareto.json")
    args = p.parse_args()

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    scales = [float(x) for x in args.scales.split(",")]
    focal_scales = [float(x) for x in args.focal_scales.split(",")]
    # Compact 9-point grid covering 15%..100% of Gaussians cleanly (~5x faster than 38-point grid).
    # Note: for fixed (scale, focal_scale), footprint_d(k_mult) is mathematically identical to
    # distance_bias(b = log2(scale * focal_scale) - log2(k_mult)) (verified +0.00 dB on garden).
    dist_biases = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
    k_mults = [2.0 ** (-x) for x in [2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0]]

    out = {
        "scenes": {},
        "scales": scales,
        "focal_scales": focal_scales,
        "dist_biases": dist_biases,
        "k_mults": k_mults,
        "rasterize_mode": "classic",
    }
    for sc in scenes:
        out["scenes"][sc] = run_scene_pareto(
            scene=sc,
            mip360_root=Path(args.mip360_root),
            octree_ckpt_root=Path(args.octree_ckpt_root),
            scales=scales,
            focal_scales=focal_scales,
            dist_biases=dist_biases,
            k_mults=k_mults,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
