#!/usr/bin/env python3
"""Print mean-over-5-scales PSNR for deliverable JSON reports."""
from __future__ import annotations

import json
from pathlib import Path

SCALE_KEYS = ("0.25x", "0.5x", "1x", "2x", "4x")
SCALE_KEYS_ALT = ("0.25", "0.5", "1.0", "1", "2.0", "2", "4.0", "4")


def mean_psnr_multiscale(path: Path) -> float | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if "scales" in d:
        scales = d["scales"]
        vals = []
        for k in SCALE_KEYS:
            if k in scales:
                vals.append(float(scales[k]["psnr"]))
                continue
            alt = k.replace("x", "")
            if alt in scales:
                vals.append(float(scales[alt]["psnr"]))
            elif f"{float(alt):.1f}" in scales:
                vals.append(float(scales[f"{float(alt):.1f}"]["psnr"]))
        return sum(vals) / len(vals) if vals else None
    for flt in ("mip", "dilation"):
        if flt not in d:
            continue
        vals = []
        for s in (0.25, 0.5, 1, 2, 4):
            key = str(s) if str(s) in d[flt] else s
            if key not in d[flt]:
                continue
            block = d[flt][key]
            vals.append(float(block["psnr_mean"] if isinstance(block, dict) else block))
        if vals:
            return sum(vals) / len(vals)
    return None


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pairs = [
        ("VolSplat 6v", root / "reports/phase2/official_re10k_6v_volsplat_baseline.json"),
        ("VolSplat 4v", root / "reports/phase2/official_re10k_4v_volsplat_baseline.json"),
        ("p2_0 6v", root / "reports/phase2/official_re10k_6v_p2_0_plain_4v.json"),
        ("p2_0 4v", root / "reports/phase2/official_re10k_4v_p2_0_plain_4v.json"),
        ("p2_3a 6v", root / "reports/phase2/official_re10k_6v_p2_3a_bn6v.json"),
        ("p2_3a 4v", root / "reports/phase2/official_re10k_4v_p2_3a_bn6v.json"),
        ("Ours 6v", root / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json"),
        ("Ours 4v official", root / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in.json"),
        ("Ablation 1x-only 6v", root / "reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in_1xonly.json"),
        ("Ablation 1x-only 4v official", root / "reports/phase3/official_re10k_4v_p3_5_ctrl_flat_in_1xonly.json"),
    ]
    for label, p in pairs:
        m = mean_psnr_multiscale(p) if p.exists() else None
        print(f"{label}: {m:.3f}" if m else f"{label}: (missing {p.name})")


if __name__ == "__main__":
    main()