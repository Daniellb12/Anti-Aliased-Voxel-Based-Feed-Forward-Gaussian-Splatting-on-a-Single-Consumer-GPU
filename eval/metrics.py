"""Evaluation metrics for Scale-Aware Feed-Forward Splatting (Phase 0.5).

Matches VolSplat's exact PSNR, SSIM, and LPIPS definitions at 1x, and adds
area-downsampled zoom-out GT and SurfSplat/PaveSplat bicubic-GT HRRC zoom-in
metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from lpips import LPIPS
from skimage.metrics import structural_similarity
from torch import Tensor


@dataclass
class ScaleMetrics:
    scale: float
    psnr: float
    ssim: float
    lpips: float
    gaussian_count: float
    peak_vram_mb: float
    render_fps: float
    gt_type: str  # "area", "native", "real_hr", or "hrrc_bicubic"
    hrrc_psnr: Optional[float] = None
    hrrc_ssim: Optional[float] = None
    hrrc_lpips: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "scale": self.scale,
            "psnr": self.psnr,
            "ssim": self.ssim,
            "lpips": self.lpips,
            "gaussian_count": self.gaussian_count,
            "peak_vram_mb": self.peak_vram_mb,
            "render_fps": self.render_fps,
            "gt_type": self.gt_type,
            "hrrc_psnr": self.hrrc_psnr,
            "hrrc_ssim": self.hrrc_ssim,
            "hrrc_lpips": self.hrrc_lpips,
        }


@torch.no_grad()
def compute_psnr(ground_truth: Tensor, predicted: Tensor) -> Tensor:
    """Compute per-image PSNR in dB. Inputs: [B, C, H, W] in [0, 1]."""
    gt = ground_truth.clamp(0.0, 1.0)
    pred = predicted.clamp(0.0, 1.0)
    mse = ((gt - pred) ** 2).mean(dim=(1, 2, 3))
    return -10.0 * torch.log10(mse)


@lru_cache(maxsize=4)
def _get_lpips_model(device_str: str) -> LPIPS:
    return LPIPS(net="vgg").to(torch.device(device_str)).eval()


@torch.no_grad()
def compute_lpips(ground_truth: Tensor, predicted: Tensor) -> Tensor:
    """Compute per-image VGG LPIPS. Inputs: [B, C, H, W] in [0, 1].

    Chunks along the batch dimension for >256x256 and uses fp16 + 2x2 tiling
    for ultra-high-res images (>2 MP, e.g. 2x Mip-NeRF 360 at ~2072x3200)
    so 12 GB VRAM never triggers Windows WDDM paging.
    """
    gt = ground_truth.clamp(0.0, 1.0)
    pred = predicted.clamp(0.0, 1.0)
    model = _get_lpips_model(str(pred.device))
    b, _, h, w = pred.shape

    if h * w > 1600 * 1200 and pred.is_cuda:
        hm, wm = h // 2, w // 2
        quads = [(0, hm, 0, wm), (0, hm, wm, w), (hm, h, 0, wm), (hm, h, wm, w)]
        vals = []
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(b):
                q_vals = [
                    model(gt[i : i + 1, :, r0:r1, c0:c1], pred[i : i + 1, :, r0:r1, c0:c1], normalize=True)[0, 0, 0, 0]
                    for r0, r1, c0, c1 in quads
                ]
                vals.append(torch.stack(q_vals).mean().float().unsqueeze(0))
        return torch.cat(vals, dim=0)

    if b > 1 and h * w > 256 * 256:
        vals = []
        for i in range(b):
            v = model(gt[i : i + 1], pred[i : i + 1], normalize=True)
            vals.append(v[:, 0, 0, 0])
        return torch.cat(vals, dim=0)
    val = model(gt, pred, normalize=True)
    return val[:, 0, 0, 0]


@torch.no_grad()
def compute_ssim(ground_truth: Tensor, predicted: Tensor) -> Tensor:
    """Compute per-image SSIM matching VolSplat's scikit-image settings.

    Inputs: [B, C, H, W] in [0, 1].
    """
    gt = ground_truth.clamp(0.0, 1.0)
    pred = predicted.clamp(0.0, 1.0)
    h, w = gt.shape[-2], gt.shape[-1]
    min_dim = min(h, w)
    win_size = 11 if min_dim >= 11 else (min_dim if min_dim % 2 == 1 else max(3, min_dim - 1))

    scores = [
        structural_similarity(
            g.detach().cpu().numpy(),
            p.detach().cpu().numpy(),
            win_size=win_size,
            gaussian_weights=True,
            channel_axis=0,
            data_range=1.0,
        )
        for g, p in zip(gt, pred)
    ]
    return torch.tensor(scores, dtype=pred.dtype, device=pred.device)


@torch.no_grad()
def make_zoom_out_gt(gt_1x: Tensor, target_hw: tuple[int, int]) -> Tensor:
    """Area-downsample 1x ground-truth frames for zoom-out evaluation."""
    return F.interpolate(gt_1x.float(), size=target_hw, mode="area").clamp(0.0, 1.0)


@torch.no_grad()
def make_hrrc_gt(gt_1x: Tensor, target_hw: tuple[int, int]) -> Tensor:
    """Bicubic-upsample 1x GT clamped to [0, 1] (SurfSplat Eq. 13 / PaveSplat HRRC)."""
    return F.interpolate(
        gt_1x.float(),
        size=target_hw,
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)


@torch.no_grad()
def compute_hrrc(
    gt_1x: Tensor,
    predicted_hr: Tensor,
    target_hw: Optional[tuple[int, int]] = None,
) -> Dict[str, Tensor]:
    """Compute secondary HRRC metrics (PSNR, SSIM, LPIPS vs bicubic-upsampled GT)."""
    hw = target_hw if target_hw is not None else (predicted_hr.shape[-2], predicted_hr.shape[-1])
    gt_bicubic = make_hrrc_gt(gt_1x, hw)
    return {
        "hrrc_psnr": compute_psnr(gt_bicubic, predicted_hr),
        "hrrc_ssim": compute_ssim(gt_bicubic, predicted_hr),
        "hrrc_lpips": compute_lpips(gt_bicubic, predicted_hr),
    }


def format_scale_label(scale: float) -> str:
    if abs(scale - 0.25) < 1e-6:
        return "1/4x"
    if abs(scale - 0.5) < 1e-6:
        return "1/2x"
    if abs(scale - round(scale)) < 1e-6:
        return f"{int(round(scale))}x"
    return f"{scale:g}x"
