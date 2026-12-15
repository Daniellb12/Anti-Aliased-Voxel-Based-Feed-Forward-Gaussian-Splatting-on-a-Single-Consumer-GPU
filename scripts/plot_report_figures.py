#!/usr/bin/env python3
"""CPU-only report figures (matplotlib PNG + PDF). Does not touch the GPU chain."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.report_json_utils import (  # noqa: E402
    SCALE_LABELS,
    SCALE_ORDER,
    extract_psnr_curve,
    load_json,
    psnr_at,
    rendered_gs_at,
    total_voxels,
)

OUT = REPO / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Consistent style for all report plots
plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
    }
)

# Colorblind-friendly fixed palette (same across panels)
COLORS = {
    "VolSplat": "#0072B2",
    "p2_1": "#E69F00",
    "p2_3a": "#009E73",
    "p2_5": "#CC79A7",
    "1x-only": "#D55E00",
    "flat_IN (Ours)": "#000000",
    "DepthSplat": "#56B4E9",
    "MVSplat": "#F0E442",
    "pixelSplat": "#999999",
    "HiSplat": "#882255",
}


def _save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT / stem}.png|.pdf")


def _maybe(path: Path) -> Optional[Path]:
    return path if path.exists() else None


def _add_series(ax, label: str, path: Optional[Path], prefer_filter: Optional[str] = None) -> None:
    if path is None:
        return
    d = load_json(path)
    # Skip known-invalid p2_2 mip rows if ever passed in
    if d.get("screen_filter") == "mip" and "p2_2" in path.name and "bandlimit" in path.name:
        print(f"[skip invalid mip] {path}")
        return
    xs, ys, _ = extract_psnr_curve(d, prefer_filter=prefer_filter)
    ax.plot(
        xs,
        ys,
        marker="o",
        label=label,
        color=COLORS.get(label, None),
    )


def plot_psnr_vs_scale() -> None:
    """(a) Official 709 PSNR vs scale — main 6v report panel + 4v companion."""
    # Report-body 6v: VolSplat, DepthSplat, MVSplat, HiSplat, Ours (+ 1x-only)
    series_6v_main = [
        ("VolSplat", REPO / "reports/phase2/official_re10k_6v_volsplat_baseline.json", "dilation"),
        ("DepthSplat", REPO / "reports/baselines/official_re10k_6v_depthsplat.json", "dilation"),
        ("MVSplat", REPO / "reports/baselines/official_re10k_6v_mvsplat.json", "dilation"),
        ("HiSplat", REPO / "reports/baselines/official_re10k_6v_hisplat.json", "dilation"),
        ("flat_IN (Ours)", REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json", None),
        ("1x-only", REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in_1xonly.json", None),
    ]
    series_6v_ablations = [
        ("VolSplat", REPO / "reports/phase2/official_re10k_6v_volsplat_baseline.json", "dilation"),
        ("p2_1", REPO / "reports/phase2/official_re10k_6v_p2_1_mip2d.json", "mip"),
        ("p2_3a", REPO / "reports/phase2/official_re10k_6v_p2_3a_bn6v.json", "mip"),
        ("p2_5", REPO / "reports/phase2/official_re10k_6v_p2_5_bn6v.json", "mip"),
        ("1x-only", REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in_1xonly.json", None),
        ("flat_IN (Ours)", REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json", None),
    ]
    series_4v = [
        ("VolSplat", REPO / "reports/phase2/official_re10k_4v_volsplat_baseline.json", "dilation"),
        ("p2_1", REPO / "reports/phase2/official_re10k_4v_p2_1_mip2d.json", "mip"),
        ("p2_3a", REPO / "reports/phase2/official_re10k_4v_p2_3a_bn6v.json", "mip"),
        ("p2_5", REPO / "reports/phase2/official_re10k_4v_p2_5_bn6v.json", "mip"),
        ("1x-only", REPO / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in_1xonly.json", None),
        ("flat_IN (Ours)", REPO / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json", None),
        ("DepthSplat", REPO / "reports/baselines/official_re10k_4v_depthsplat.json", "dilation"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
    for ax, title, series in (
        (axes[0], "Official RE10K 6v (main)", series_6v_main),
        (axes[1], "Official RE10K 4v", series_4v),
    ):
        for label, path, pref in series:
            _add_series(ax, label, _maybe(path), prefer_filter=pref)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SCALE_ORDER)
        ax.set_xticklabels(SCALE_LABELS)
        ax.set_xlabel("Output scale")
        ax.set_title(title)
        ax.set_ylabel("PSNR (dB)")
        ax.legend(loc="best", frameon=False, ncol=1)
    fig.suptitle("PSNR vs output scale (official 709)", y=1.02)
    _save(fig, "fig_psnr_vs_scale_official")

    # Ablation-only 6v companion (appendix)
    fig2, ax2 = plt.subplots(1, 1, figsize=(6.2, 4.4))
    for label, path, pref in series_6v_ablations:
        _add_series(ax2, label, _maybe(path), prefer_filter=pref)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(SCALE_ORDER)
    ax2.set_xticklabels(SCALE_LABELS)
    ax2.set_xlabel("Output scale")
    ax2.set_ylabel("PSNR (dB)")
    ax2.set_title("Official RE10K 6v — filter ablations")
    ax2.legend(loc="best", frameon=False)
    _save(fig2, "fig_psnr_vs_scale_6v_ablations")


def plot_crossover_1x() -> None:
    """(b) 1x PSNR at 4 vs 6 context views: VolSplat vs flat_IN."""
    pairs = [
        ("VolSplat", 6, REPO / "reports/phase2/official_re10k_6v_volsplat_baseline.json", "dilation"),
        ("VolSplat", 4, REPO / "reports/phase2/official_re10k_4v_volsplat_baseline.json", "dilation"),
        ("flat_IN (Ours)", 6, REPO / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json", None),
        ("flat_IN (Ours)", 4, REPO / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json", None),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for method in ("VolSplat", "flat_IN (Ours)"):
        xs, ys = [], []
        for label, nctx, path, pref in pairs:
            if label != method or not path.exists():
                continue
            ys.append(psnr_at(load_json(path), 1.0, prefer_filter=pref))
            xs.append(nctx)
        ax.plot(xs, ys, marker="o", label=method, color=COLORS[method])
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xticks([4, 6])
    ax.set_xlabel("Input context views")
    ax.set_ylabel("1x PSNR (dB)")
    ax.set_title("1x PSNR: 4v vs 6v (official 709)")
    ax.legend(frameon=False)
    _save(fig, "fig_crossover_1x_4v_vs_6v")


def plot_param_studies() -> None:
    """(c) Voxel size / octree k+bias / pyramid soft-hard-native."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))

    # --- voxel size pilots (50-scene 6v) ---
    ax = axes[0]
    voxel_rows = [
        ("0.001", REPO / "reports/phase3/re10k50_6v_p3_5_ctrl_flat_in.json"),
        ("0.004", REPO / "reports/phase3/re10k50_6v_p3_pilot_single_004.json"),
        ("0.008", REPO / "reports/phase3/re10k50_6v_p3_pilot_single_008.json"),
    ]
    for scale, marker, ylabel in ((1.0, "o", "1x"), (0.25, "s", "1/4x")):
        xs, ys, labs = [], [], []
        for lab, path in voxel_rows:
            if not path.exists():
                continue
            d = load_json(path)
            xs.append(total_voxels(d) / 1000.0)
            ys.append(psnr_at(d, scale))
            labs.append(lab)
        ax.plot(xs, ys, marker=marker, label=f"PSNR @ {ylabel}")
        for x, y, lab in zip(xs, ys, labs):
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Mean Gaussians (×1000)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Voxel size pilots (50-sc 6v)")
    ax.legend(frameon=False)

    # --- octree k / level bias ---
    ax = axes[1]
    # soft p3_30k is main octree k=1; diag50_30k_k05_* are k=0.5 with bias
    k_rows = [
        ("k=1, b=0", REPO / "reports/phase3/re10k50_6v_soft_p3_30k.json"),
        ("k=0.5, b=0", REPO / "reports/phase3/diag50_30k_k05_b0.json"),
        ("k=0.5, b=-0.5", REPO / "reports/phase3/diag50_30k_k05_bm05.json"),
        ("k=0.5, b=-1", REPO / "reports/phase3/diag50_30k_k05_bm10.json"),
    ]
    xs, y1, yq = [], [], []
    labels = []
    for lab, path in k_rows:
        if not path.exists():
            continue
        d = load_json(path)
        labels.append(lab)
        xs.append(len(labels))
        try:
            y1.append(psnr_at(d, 1.0))
        except Exception:
            y1.append(np.nan)
        try:
            yq.append(psnr_at(d, 0.25))
        except Exception:
            yq.append(np.nan)
    ax.plot(xs, y1, marker="o", label="1x")
    ax.plot(xs, yq, marker="s", label="1/4x")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Octree k & level bias (50-sc)")
    ax.legend(frameon=False)

    # --- pyramid soft / hard / native-only ---
    ax = axes[2]
    pyr = [
        ("soft", REPO / "reports/phase3/re10k50_6v_soft_p3_pilot_native_032.json"),
        ("hard", REPO / "reports/phase3/re10k50_6v_hard_p3_pilot_native_032.json"),
        ("native-only", REPO / "reports/phase3/re10k50_6v_nativeonly_p3_pilot_native_032.json"),
    ]
    xs, ys = [], []
    for lab, path in pyr:
        if not path.exists():
            continue
        d = load_json(path)
        xs.append(rendered_gs_at(d, 0.25) / 1000.0)
        ys.append(psnr_at(d, 0.25))
        ax.scatter([xs[-1]], [ys[-1]], s=70, label=lab)
        ax.annotate(lab, (xs[-1], ys[-1]), textcoords="offset points", xytext=(5, 4), fontsize=9)
    if len(xs) >= 2:
        ax.plot(xs, ys, color="0.5", linewidth=1.2, zorder=0)
    ax.set_xlabel("Rendered Gaussians @ 1/4x (×1000)")
    ax.set_ylabel("1/4x PSNR (dB)")
    ax.set_title("Pilot 2c partition (50-sc 6v)")
    ax.legend(frameon=False)

    fig.suptitle("Parameter studies", y=1.03)
    _save(fig, "fig_param_studies")


def main() -> None:
    plot_psnr_vs_scale()
    plot_crossover_1x()
    plot_param_studies()
    print(f"All figures in {OUT}")


if __name__ == "__main__":
    main()
