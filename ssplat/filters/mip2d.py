"""Task 2.1: Differentiable 2D Mip-Splatting rasterizer wrapper for VolSplat (`gsplat` antialiased mode).

Key invariants:
- Converts VolSplat's XYZW quaternions (`third_party/volsplat/.../gaussians.py`) to gsplat's WXYZ.
- Applies the exact orthogonal l=2 SH basis change (`convert_dgr_sh_to_gsplat`) so pretrained
  VolSplat degree-2 SH coefficients match `diff-gaussian-rasterization-modified` to 43.7 dB at step 0.
- Uses `gsplat.rasterization(..., rasterize_mode="antialiased")` for true 2D Mip-Splatting
  screen-space filtering with opacity compensation sqrt(det(Sigma_2D) / det(Sigma_2D + eps2d * I)).
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
from einops import rearrange
from torch import Tensor

from eval.multiscale import convert_dgr_sh_to_gsplat


def xyzw_to_wxyz(quats_xyzw: Tensor) -> Tensor:
    """Convert XYZW quaternions (VolSplat/scipy convention) to WXYZ (gsplat/3DGS convention)."""
    return torch.cat([quats_xyzw[..., 3:4], quats_xyzw[..., :3]], dim=-1)


def normalized_to_pixel_intrinsics(
    intrinsics_norm: Tensor,  # [..., 3, 3]
    image_shape: Tuple[int, int],
) -> Tensor:
    """Convert VolSplat normalized intrinsics to pixel-space intrinsics for (H, W)."""
    h, w = image_shape
    k_px = intrinsics_norm.clone()
    k_px[..., 0, 0] = intrinsics_norm[..., 0, 0] * w
    k_px[..., 0, 2] = intrinsics_norm[..., 0, 2] * w
    k_px[..., 1, 1] = intrinsics_norm[..., 1, 1] * h
    k_px[..., 1, 2] = intrinsics_norm[..., 1, 2] * h
    return k_px


def render_mip2d_batched(
    means: Tensor,  # [B, N, 3]
    scales: Tensor,  # [B, N, 3]
    rotations_xyzw: Tensor,  # [B, N, 4] (VolSplat XYZW convention)
    opacities: Tensor,  # [B, N] in [0, 1]
    harmonics: Tensor,  # [B, N, 3, d_sh] (VolSplat dgr SH convention)
    extrinsics_c2w: Tensor,  # [B, V, 4, 4]
    intrinsics_norm: Tensor,  # [B, V, 3, 3]
    near: Tensor,  # [B, V]
    far: Tensor,  # [B, V]
    image_shape: Tuple[int, int],
    background_color: Optional[Tensor] = None,  # [3] or [B, V, 3]
    eps2d: float = 0.3,
    rasterize_mode: Literal["antialiased", "classic"] = "antialiased",
    sh_convention: Literal["dgr", "gsplat"] = "dgr",
    packed: bool = True,
) -> Tensor:
    """Differentiably render batched Gaussians to [B, V, 3, H, W] using gsplat 2D mip filter."""
    from gsplat import rasterization

    b, v, _, _ = extrinsics_c2w.shape
    h, w = image_shape
    device = means.device
    d_sh = harmonics.shape[-1]
    sh_degree = math.isqrt(d_sh) - 1

    quats_wxyz = xyzw_to_wxyz(rotations_xyzw)
    k_px_all = normalized_to_pixel_intrinsics(intrinsics_norm, image_shape)
    viewmats_all = extrinsics_c2w.inverse()

    out_batches = []
    for bi in range(b):
        shs = rearrange(harmonics[bi], "g c n -> g n c")
        if sh_convention == "dgr" and sh_degree >= 2:
            shs = convert_dgr_sh_to_gsplat(shs)

        if background_color is None:
            bg = None
        else:
            bg_t = (
                background_color.to(device=device, dtype=means.dtype).unsqueeze(0).expand(v, 3)
                if background_color.ndim == 1
                else background_color[bi].to(device=device, dtype=means.dtype)
            )
            # gsplat packed=True expects backgrounds=None for zero/black background (RE10K default)
            bg = None if (packed and float(bg_t.abs().max().item()) == 0.0) else bg_t.contiguous()
            use_packed = packed and (bg is None)
        if background_color is None:
            use_packed = packed

        near_plane = float(near[bi].min().item())
        far_plane = float(far[bi].max().item())

        renders, _, _ = rasterization(
            means=means[bi].contiguous(),
            quats=quats_wxyz[bi].contiguous(),
            scales=scales[bi].contiguous(),
            opacities=opacities[bi].contiguous(),
            colors=shs.contiguous(),
            viewmats=viewmats_all[bi].contiguous(),
            Ks=k_px_all[bi].contiguous(),
            width=w,
            height=h,
            near_plane=near_plane,
            far_plane=far_plane,
            eps2d=eps2d,
            sh_degree=sh_degree,
            backgrounds=bg,
            rasterize_mode=rasterize_mode,
            packed=use_packed,
        )
        # [V, H, W, 3] -> [V, 3, H, W]
        out_batches.append(renders.permute(0, 3, 1, 2).contiguous())

    return torch.stack(out_batches, dim=0)
