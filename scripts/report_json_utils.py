"""Shared JSON loaders for report tables/figures (CPU-only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCALE_ORDER = [0.25, 0.5, 1.0, 2.0, 4.0]
SCALE_LABELS = ["1/4x", "1/2x", "1x", "2x", "4x"]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _scale_block(scales: Dict[str, Any], s: float) -> Optional[Dict[str, Any]]:
    keys = [
        str(s),
        f"{s:g}",
        f"{s:.2f}".rstrip("0").rstrip("."),
        f"{s}x",
        f"{s:g}x",
        "1x" if abs(s - 1.0) < 1e-9 else None,
        "0.25x" if abs(s - 0.25) < 1e-9 else None,
        "0.5x" if abs(s - 0.5) < 1e-9 else None,
        "2x" if abs(s - 2.0) < 1e-9 else None,
        "4x" if abs(s - 4.0) < 1e-9 else None,
    ]
    for k in keys:
        if k and k in scales:
            return scales[k]
    return None


def extract_psnr_curve(
    data: Dict[str, Any],
    prefer_filter: Optional[str] = None,
) -> Tuple[List[float], List[float], str]:
    """Return (scale_factors, psnrs, source_tag). Prefer released renderer when both present."""
    # Phase-3 style
    if "scales" in data and any(str(k).endswith("x") or str(k) in ("0.25", "0.5", "1", "1.0") for k in data["scales"]):
        # If results_by_filter also exists, prefer filter
        if "results_by_filter" in data:
            pass
        else:
            xs, ys = [], []
            for s in SCALE_ORDER:
                blk = _scale_block(data["scales"], s)
                if blk is None:
                    continue
                xs.append(s)
                ys.append(float(blk["psnr"]))
            return xs, ys, "scales"

    rbf = data.get("results_by_filter")
    if isinstance(rbf, dict) and rbf:
        order = []
        if prefer_filter and prefer_filter in rbf:
            order.append(prefer_filter)
        # Prefer released dilation; mip is optional (DepthSplat TTF only).
        # Baselines may omit mip entirely — fall back to whatever filters exist.
        for f in ("dilation", "mip"):
            if f in rbf and f not in order:
                order.append(f)
        for f in rbf:
            if f not in order:
                order.append(f)
        for f in order:
            block = rbf[f] if isinstance(rbf[f], dict) else {}
            scales = block.get("scales", {}) if isinstance(block, dict) else {}
            if not scales and prefer_filter == "mip" and f == "mip":
                continue  # tolerate missing mip; try next filter
            xs, ys = [], []
            for s in SCALE_ORDER:
                blk = _scale_block(scales, s)
                if blk is None:
                    continue
                xs.append(s)
                ys.append(float(blk["psnr"]))
            if xs:
                return xs, ys, f"results_by_filter.{f}"

    if "scales" in data:
        xs, ys = [], []
        for s in SCALE_ORDER:
            blk = _scale_block(data["scales"], s)
            if blk is None:
                continue
            xs.append(s)
            ys.append(float(blk["psnr"]))
        return xs, ys, "scales"

    raise KeyError("No PSNR scales found")


def mean_psnr(data: Dict[str, Any], prefer_filter: Optional[str] = None) -> float:
    _, ys, _ = extract_psnr_curve(data, prefer_filter=prefer_filter)
    return sum(ys) / len(ys)


def psnr_at(data: Dict[str, Any], scale: float, prefer_filter: Optional[str] = None) -> float:
    xs, ys, _ = extract_psnr_curve(data, prefer_filter=prefer_filter)
    for x, y in zip(xs, ys):
        if abs(x - scale) < 1e-9:
            return y
    raise KeyError(f"scale {scale} missing")


def rendered_gs_at(data: Dict[str, Any], scale: float = 0.25) -> float:
    scales = data.get("scales", {})
    blk = _scale_block(scales, scale)
    if blk is None:
        raise KeyError(scale)
    if "mean_rendered_gs" in blk:
        return float(blk["mean_rendered_gs"])
    if "gaussian_count" in blk:
        return float(blk["gaussian_count"])
    raise KeyError("no gaussian count")


def total_voxels(data: Dict[str, Any]) -> float:
    if "mean_total_voxels" in data:
        return float(data["mean_total_voxels"])
    return float(sum(data.get("mean_voxels_per_level") or [0.0]))
