"""Plot and summarize Task 1.5 Pareto curves (PSNR & LPIPS vs. Gaussians rendered).

Reads `reports/phase1/1.5_octreegs_pareto.json` (classic dilation mode only), computes:
1. Per-scale matched-Gaussian-count comparisons (PSNR and LPIPS of footprint_z and
   footprint_d vs per-scale distance rule at 40%, 60%, 80% of max Gaussians).
2. Joint multi-scale (mean over 1/4x, 1/2x, 1x, 2x) and multi-focal (mean over 1x, 2x, 4x)
   Pareto curves comparing ONE global `k` (footprint) vs ONE global `b` (distance) vs
   per-scale oracle `b` (distance re-tuned per scale).
3. Saves publication-ready figure `reports/phase1/fig2_octreegs_pareto.png`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _interp_curve(pts: List[Dict[str, float]], gs_grid: np.ndarray, key: str) -> np.ndarray:
    pts_s = sorted(pts, key=lambda r: r["gaussians"])
    xs = np.array([p["gaussians"] for p in pts_s], dtype=np.float64)
    ys = np.array([p[key] for p in pts_s], dtype=np.float64)
    # Deduplicate identical x by keeping max PSNR / min LPIPS
    uniq_x, idx = np.unique(xs, return_index=True)
    uniq_y = []
    for x in uniq_x:
        vals = ys[xs == x]
        uniq_y.append(float(vals.max()) if key == "psnr" else float(vals.min()))
    uniq_y = np.array(uniq_y, dtype=np.float64)
    out = np.interp(gs_grid, uniq_x, uniq_y)
    out[(gs_grid < uniq_x[0]) | (gs_grid > uniq_x[-1])] = np.nan
    return out


def main() -> None:
    root = Path("reports/phase1")
    data = json.loads((root / "1.5_octreegs_pareto.json").read_text())
    scenes = list(data["scenes"].keys())
    scales = [str(s) for s in data["scales"]]
    focal_scales = [str(fs) for fs in data["focal_scales"]]
    n_b = len(data["dist_biases"])
    n_k = len(data["k_mults"])

    # 1. Per-scale mean curves across the 4 scenes (indexed by parameter grid)
    print("=== 1. Per-Scale Matched-Gaussian Comparison (4-scene mean, classic dilation) ===")
    fracs = [0.35, 0.50, 0.65, 0.80, 0.95]
    per_scale_summary = {}

    for s in scales:
        # Compute per-scene max Gaussians for normalization
        max_gs_list = [
            max(p["gaussians"] for p in data["scenes"][sc]["scale_curves"][s]["distance_curve"])
            for sc in scenes
        ]
        mean_max_gs = float(np.mean(max_gs_list))
        per_scale_summary[s] = {}
        print(f"\nScale {s}x (mean max GS = {mean_max_gs/1e3:.0f}k):")
        print("| GS Budget (% max) | Dist PSNR / LPIPS | Footprint-z PSNR / LPIPS | Δ(fp_z − dist) | Footprint-d PSNR / LPIPS | Δ(fp_d − dist) |")
        print("|---|---|---|---|---|---|")
        for fr in fracs:
            d_p, d_l, fz_p, fz_l, fd_p, fd_l = [], [], [], [], [], []
            for sc, mg in zip(scenes, max_gs_list):
                sc_d = data["scenes"][sc]["scale_curves"][s]
                g_tgt = np.array([fr * mg])
                d_p.append(_interp_curve(sc_d["distance_curve"], g_tgt, "psnr")[0])
                d_l.append(_interp_curve(sc_d["distance_curve"], g_tgt, "lpips")[0])
                fz_p.append(_interp_curve(sc_d["footprint_z_curve"], g_tgt, "psnr")[0])
                fz_l.append(_interp_curve(sc_d["footprint_z_curve"], g_tgt, "lpips")[0])
                fd_p.append(_interp_curve(sc_d["footprint_d_curve"], g_tgt, "psnr")[0])
                fd_l.append(_interp_curve(sc_d["footprint_d_curve"], g_tgt, "lpips")[0])
            dp, dl = float(np.nanmean(d_p)), float(np.nanmean(d_l))
            fzp, fzl = float(np.nanmean(fz_p)), float(np.nanmean(fz_l))
            fdp, fdl = float(np.nanmean(fd_p)), float(np.nanmean(fd_l))
            per_scale_summary[s][str(fr)] = {
                "gs_k": fr * mean_max_gs / 1e3,
                "dist_psnr": dp, "dist_lpips": dl,
                "fpz_psnr": fzp, "fpz_lpips": fzl,
                "fpd_psnr": fdp, "fpd_lpips": fdl,
            }
            print(
                f"| {int(fr*100)}% ({fr*mean_max_gs/1e3:.0f}k) | {dp:.2f} / {dl:.4f} | "
                f"{fzp:.2f} / {fzl:.4f} | {fzp-dp:+.2f} dB / {fzl-dl:+.4f} | "
                f"{fdp:.2f} / {fdl:.4f} | {fdp-dp:+.2f} dB / {fdl-dl:+.4f} |"
            )

    # 2. Joint Multi-Scale Operating Curve: ONE global k (footprint) vs ONE global b (distance)
    print("\n=== 2. Joint Multi-Scale Pareto (mean across 0.25x, 0.5x, 1x, 2x; ONE global parameter) ===")
    joint_dist = []
    for bi in range(n_b):
        gs = np.mean([data["scenes"][sc]["scale_curves"][s]["distance_curve"][bi]["gaussians"] for sc in scenes for s in scales])
        ps = np.mean([data["scenes"][sc]["scale_curves"][s]["distance_curve"][bi]["psnr"] for sc in scenes for s in scales])
        lp = np.mean([data["scenes"][sc]["scale_curves"][s]["distance_curve"][bi]["lpips"] for sc in scenes for s in scales])
        joint_dist.append({"param": data["dist_biases"][bi], "gaussians": float(gs), "psnr": float(ps), "lpips": float(lp)})

    joint_fpz = []
    joint_fpd = []
    for ki in range(n_k):
        gs_z = np.mean([data["scenes"][sc]["scale_curves"][s]["footprint_z_curve"][ki]["gaussians"] for sc in scenes for s in scales])
        ps_z = np.mean([data["scenes"][sc]["scale_curves"][s]["footprint_z_curve"][ki]["psnr"] for sc in scenes for s in scales])
        lp_z = np.mean([data["scenes"][sc]["scale_curves"][s]["footprint_z_curve"][ki]["lpips"] for sc in scenes for s in scales])
        joint_fpz.append({"param": data["k_mults"][ki], "gaussians": float(gs_z), "psnr": float(ps_z), "lpips": float(lp_z)})

        gs_d = np.mean([data["scenes"][sc]["scale_curves"][s]["footprint_d_curve"][ki]["gaussians"] for sc in scenes for s in scales])
        ps_d = np.mean([data["scenes"][sc]["scale_curves"][s]["footprint_d_curve"][ki]["psnr"] for sc in scenes for s in scales])
        lp_d = np.mean([data["scenes"][sc]["scale_curves"][s]["footprint_d_curve"][ki]["lpips"] for sc in scenes for s in scales])
        joint_fpd.append({"param": data["k_mults"][ki], "gaussians": float(gs_d), "psnr": float(ps_d), "lpips": float(lp_d)})

    # Compare joint multi-scale curves at matched average Gaussian budgets
    grid_k = np.array([400e3, 550e3, 700e3, 850e3, 950e3])
    print("| Mean GS (4 scales) | Global Dist PSNR / LPIPS | Global fp_z PSNR / LPIPS | Δ(fp_z − dist) | Global fp_d PSNR / LPIPS | Δ(fp_d − dist) |")
    print("|---|---|---|---|---|---|")
    for g in grid_k:
        dp = _interp_curve(joint_dist, np.array([g]), "psnr")[0]
        dl = _interp_curve(joint_dist, np.array([g]), "lpips")[0]
        zp = _interp_curve(joint_fpz, np.array([g]), "psnr")[0]
        zl = _interp_curve(joint_fpz, np.array([g]), "lpips")[0]
        fp = _interp_curve(joint_fpd, np.array([g]), "psnr")[0]
        fl = _interp_curve(joint_fpd, np.array([g]), "lpips")[0]
        print(
            f"| {g/1e3:.0f}k | {dp:.2f} / {dl:.4f} | {zp:.2f} / {zl:.4f} | {zp-dp:+.2f} dB / {zl-dl:+.4f} | "
            f"{fp:.2f} / {fl:.4f} | {fp-dp:+.2f} dB / {fl-dl:+.4f} |"
        )

    # 3. Joint Focal-Sweep Operating Curve (mean across 1x, 2x, 4x at fixed 0.5x res)
    print("\n=== 3. Joint Focal-Sweep Pareto (mean across f=1x, 2x, 4x at 0.5x res; ONE global parameter) ===")
    jf_dist, jf_fpz, jf_fpd = [], [], []
    for bi in range(n_b):
        gs = np.mean([data["scenes"][sc]["focal_curves"][fs]["distance_curve"][bi]["gaussians"] for sc in scenes for fs in focal_scales])
        ps = np.mean([data["scenes"][sc]["focal_curves"][fs]["distance_curve"][bi]["psnr"] for sc in scenes for fs in focal_scales])
        lp = np.mean([data["scenes"][sc]["focal_curves"][fs]["distance_curve"][bi]["lpips"] for sc in scenes for fs in focal_scales])
        jf_dist.append({"param": data["dist_biases"][bi], "gaussians": float(gs), "psnr": float(ps), "lpips": float(lp)})
    for ki in range(n_k):
        gs_z = np.mean([data["scenes"][sc]["focal_curves"][fs]["footprint_z_curve"][ki]["gaussians"] for sc in scenes for fs in focal_scales])
        ps_z = np.mean([data["scenes"][sc]["focal_curves"][fs]["footprint_z_curve"][ki]["psnr"] for sc in scenes for fs in focal_scales])
        lp_z = np.mean([data["scenes"][sc]["focal_curves"][fs]["footprint_z_curve"][ki]["lpips"] for sc in scenes for fs in focal_scales])
        jf_fpz.append({"param": data["k_mults"][ki], "gaussians": float(gs_z), "psnr": float(ps_z), "lpips": float(lp_z)})

        gs_d = np.mean([data["scenes"][sc]["focal_curves"][fs]["footprint_d_curve"][ki]["gaussians"] for sc in scenes for fs in focal_scales])
        ps_d = np.mean([data["scenes"][sc]["focal_curves"][fs]["footprint_d_curve"][ki]["psnr"] for sc in scenes for fs in focal_scales])
        lp_d = np.mean([data["scenes"][sc]["focal_curves"][fs]["footprint_d_curve"][ki]["lpips"] for sc in scenes for fs in focal_scales])
        jf_fpd.append({"param": data["k_mults"][ki], "gaussians": float(gs_d), "psnr": float(ps_d), "lpips": float(lp_d)})

    f_grid = np.array([250e3, 350e3, 450e3, 550e3])
    print("| Mean GS (focal 1x..4x) | Global Dist PSNR / LPIPS | Global fp_z PSNR / LPIPS | Δ(fp_z − dist) | Global fp_d PSNR / LPIPS | Δ(fp_d − dist) |")
    print("|---|---|---|---|---|---|")
    for g in f_grid:
        dp = _interp_curve(jf_dist, np.array([g]), "psnr")[0]
        dl = _interp_curve(jf_dist, np.array([g]), "lpips")[0]
        zp = _interp_curve(jf_fpz, np.array([g]), "psnr")[0]
        zl = _interp_curve(jf_fpz, np.array([g]), "lpips")[0]
        fp = _interp_curve(jf_fpd, np.array([g]), "psnr")[0]
        fl = _interp_curve(jf_fpd, np.array([g]), "lpips")[0]
        print(
            f"| {g/1e3:.0f}k | {dp:.2f} / {dl:.4f} | {zp:.2f} / {zl:.4f} | {zp-dp:+.2f} dB / {zl-dl:+.4f} | "
            f"{fp:.2f} / {fl:.4f} | {fp-dp:+.2f} dB / {fl-dl:+.4f} |"
        )

    # 4. Plot 2x3 Pareto Figure: top row PSNR vs GS, bottom row LPIPS vs GS
    # Columns: (a) 1/4x Scale, (b) Joint Multi-Scale (1 global param), (c) Joint Focal Sweep (1 global param)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=160)

    def _mean_scale_curve(scale_str: str, curve_key: str):
        n_pts = len(data["scenes"][scenes[0]]["scale_curves"][scale_str][curve_key])
        pts = []
        for i in range(n_pts):
            pts.append({
                "gaussians": float(np.mean([data["scenes"][sc]["scale_curves"][scale_str][curve_key][i]["gaussians"] for sc in scenes])),
                "psnr": float(np.mean([data["scenes"][sc]["scale_curves"][scale_str][curve_key][i]["psnr"] for sc in scenes])),
                "lpips": float(np.mean([data["scenes"][sc]["scale_curves"][scale_str][curve_key][i]["lpips"] for sc in scenes])),
            })
        return sorted(pts, key=lambda r: r["gaussians"])

    panels = [
        ("Scale 1/4x (per-scale sweep)", _mean_scale_curve("0.25", "distance_curve"), _mean_scale_curve("0.25", "footprint_z_curve"), _mean_scale_curve("0.25", "footprint_d_curve")),
        ("Joint Multi-Scale (1/4x..2x, 1 global param)", sorted(joint_dist, key=lambda r: r["gaussians"]), sorted(joint_fpz, key=lambda r: r["gaussians"]), sorted(joint_fpd, key=lambda r: r["gaussians"])),
        ("Joint Focal Sweep (f=1x..4x @ 0.5x, 1 global param)", sorted(jf_dist, key=lambda r: r["gaussians"]), sorted(jf_fpz, key=lambda r: r["gaussians"]), sorted(jf_fpd, key=lambda r: r["gaussians"])),
    ]

    for col, (title, c_dist, c_fpz, c_fpd) in enumerate(panels):
        for row, (metric, ylabel) in enumerate([("psnr", "Mean PSNR (dB, ↑)"), ("lpips", "Mean LPIPS (↓)")]):
            ax = axes[row, col]
            ax.plot([p["gaussians"] / 1e3 for p in c_dist], [p[metric] for p in c_dist], "-o", color="#d62728", lw=2.0, ms=4.5, label="Distance rule (sweep b)")
            ax.plot([p["gaussians"] / 1e3 for p in c_fpz], [p[metric] for p in c_fpz], "-^", color="#1f77b4", lw=2.0, ms=4.8, label="Footprint-z (1 global k)")
            ax.plot([p["gaussians"] / 1e3 for p in c_fpd], [p[metric] for p in c_fpd], "--v", color="#17becf", lw=1.7, ms=4.2, label="Footprint-d (1 global k)")
            if row == 0:
                ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Mean Gaussians Rendered (×1,000)" if row == 1 else "")
            if col == 0:
                ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Task 1.5 Redo (Octree-GS, Classic Dilation): PSNR & LPIPS vs. Gaussians Rendered", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = root / "fig2_octreegs_pareto.png"
    fig.savefig(out_png)
    print(f"\nSaved {out_png}")


if __name__ == "__main__":
    main()
