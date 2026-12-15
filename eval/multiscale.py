"""The ONE multi-scale evaluation harness for Scale-Aware Feed-Forward Splatting.

Owned by Phase 0 (Task 0.5). Evaluates any feed-forward 3DGS model at arbitrary
output scales (default: 1/4x, 1/2x, 1x, 2x, 4x) and optional focal-length sweeps.

Key design invariants:
- Target intrinsics and image resolution are scaled consistently for every scale.
- Zoom-out GT uses area downsampling (`mode="area"`).
- Zoom-in GT uses real high-res frames when provided, and HRRC (bicubic-upsampled
  GT clamped to [0, 1]) as a secondary metric only.
- `--screen_filter {dilation,mip}` switches between 3DGS screen-space dilation
  (`diff_gaussian_rasterization`) and Mip-Splatting's 2D mip filter
  (`gsplat` with `rasterize_mode="antialiased"`).
- `--lod {all,distance,distance_tuned,footprint}` controls render-time octree
  level selection (Phase 4).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image, ImageDraw
from torch import Tensor

from eval.metrics import (
    ScaleMetrics,
    compute_hrrc,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    format_scale_label,
    make_hrrc_gt,
    make_zoom_out_gt,
)

ScreenFilterMode = Literal["dilation", "mip"]
LodMode = Literal["all", "distance", "distance_tuned", "footprint"]

STANDARD_SCALES: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass
class SceneGaussians:
    """Canonical representation of predicted 3D Gaussians for one scene."""

    means: Tensor  # [N, 3]
    opacities: Tensor  # [N] in [0, 1]
    harmonics: Tensor  # [N, 3, d_sh]
    covariances: Optional[Tensor] = None  # [N, 3, 3] world-space SPD
    scales: Optional[Tensor] = None  # [N, 3]
    rotations: Optional[Tensor] = None  # [N, 4] wxyz unit quaternions
    # Optional octree/LoD metadata (Phases 3-4)
    levels: Optional[Tensor] = None  # [N] int64 in [0, L-1], 0 = coarsest
    voxel_sizes: Optional[Tensor] = None  # [L] float32 voxel edge length per level

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])


def rotation_matrix_to_quaternion_wxyz(R: Tensor) -> Tensor:
    """Convert batch of 3x3 proper rotation matrices [..., 3, 3] to wxyz quaternions."""
    orig_shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    m00, m01, m02 = Rm[:, 0, 0], Rm[:, 0, 1], Rm[:, 0, 2]
    m10, m11, m12 = Rm[:, 1, 0], Rm[:, 1, 1], Rm[:, 1, 2]
    m20, m21, m22 = Rm[:, 2, 0], Rm[:, 2, 1], Rm[:, 2, 2]

    trace = m00 + m11 + m22
    q = torch.empty((Rm.shape[0], 4), dtype=Rm.dtype, device=Rm.device)

    c0 = trace > 0.0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)

    if c0.any():
        s = torch.sqrt(torch.clamp(trace[c0] + 1.0, min=1e-12)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (m21[c0] - m12[c0]) / s
        q[c0, 2] = (m02[c0] - m20[c0]) / s
        q[c0, 3] = (m10[c0] - m01[c0]) / s
    if c1.any():
        s = torch.sqrt(torch.clamp(1.0 + m00[c1] - m11[c1] - m22[c1], min=1e-12)) * 2.0
        q[c1, 0] = (m21[c1] - m12[c1]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (m01[c1] + m10[c1]) / s
        q[c1, 3] = (m02[c1] + m20[c1]) / s
    if c2.any():
        s = torch.sqrt(torch.clamp(1.0 + m11[c2] - m00[c2] - m22[c2], min=1e-12)) * 2.0
        q[c2, 0] = (m02[c2] - m20[c2]) / s
        q[c2, 1] = (m01[c2] + m10[c2]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (m12[c2] + m21[c2]) / s
    if c3.any():
        s = torch.sqrt(torch.clamp(1.0 + m22[c3] - m00[c3] - m11[c3], min=1e-12)) * 2.0
        q[c3, 0] = (m10[c3] - m01[c3]) / s
        q[c3, 1] = (m02[c3] + m20[c3]) / s
        q[c3, 2] = (m12[c3] + m21[c3]) / s
        q[c3, 3] = 0.25 * s

    q = F.normalize(q, dim=-1, eps=1e-12)
    return q.reshape(*orig_shape, 4)


def quaternion_wxyz_to_rotation_matrix(q: Tensor) -> Tensor:
    """Convert wxyz quaternions [..., 4] to 3x3 rotation matrices [..., 3, 3]."""
    q = F.normalize(q, dim=-1, eps=1e-12)
    w, x, y, z = q.unbind(dim=-1)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(*q.shape[:-1], 3, 3)


def build_covariance_from_scales_quats(scales: Tensor, quats_wxyz: Tensor) -> Tensor:
    """Build 3x3 world-space covariance Sigma = R diag(s^2) R^T."""
    R = quaternion_wxyz_to_rotation_matrix(quats_wxyz)
    RS = R * scales.unsqueeze(-2)
    return RS @ RS.transpose(-1, -2)


def cov3d_to_scales_quats(
    covariances: Tensor, eps: float = 1e-12
) -> Tuple[Tensor, Tensor]:
    """Decompose 3x3 symmetric PSD covariance matrices into (scales, quats_wxyz)."""
    sym = 0.5 * (covariances + covariances.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    scales = torch.sqrt(torch.clamp(eigvals, min=eps))
    # Ensure right-handed proper rotation matrix (det = +1).
    det = torch.linalg.det(eigvecs)
    flip = (det < 0).unsqueeze(-1).unsqueeze(-1)
    eigvecs = torch.where(
        flip,
        torch.cat([-eigvecs[..., :1], eigvecs[..., 1:]], dim=-1),
        eigvecs,
    )
    quats = rotation_matrix_to_quaternion_wxyz(eigvecs)
    return scales, quats


def scale_intrinsics_and_size(
    intrinsics_norm: Tensor,
    base_hw: Tuple[int, int],
    scale: float,
    focal_scale: float = 1.0,
) -> Tuple[Tensor, Tensor, Tuple[int, int]]:
    """Compute scaled image size, normalized intrinsics, and pixel intrinsics.

    Args:
        intrinsics_norm: [..., 3, 3] normalized intrinsics (VolSplat/pixelSplat format,
            where fx_norm = fx_px / W, fy_norm = fy_px / H, cx_norm = cx_px / W, cy_norm = cy_px / H).
        base_hw: (H, W) at 1x resolution.
        scale: output resolution multiplier (e.g. 0.25, 0.5, 1.0, 2.0, 4.0).
        focal_scale: optional focal-length multiplier at fixed resolution (for focal sweeps).

    Returns:
        scaled_norm: [..., 3, 3] normalized intrinsics after focal_scale.
        scaled_px: [..., 3, 3] pixel-space intrinsics at (H_s, W_s).
        (H_s, W_s): scaled integer image dimensions.
    """
    h0, w0 = base_hw
    h_s = max(1, int(round(h0 * scale)))
    w_s = max(1, int(round(w0 * scale)))

    scaled_norm = intrinsics_norm.clone()
    if focal_scale != 1.0:
        scaled_norm[..., 0, 0] = scaled_norm[..., 0, 0] * focal_scale
        scaled_norm[..., 1, 1] = scaled_norm[..., 1, 1] * focal_scale

    scaled_px = scaled_norm.clone()
    scaled_px[..., 0, 0] = scaled_norm[..., 0, 0] * w_s
    scaled_px[..., 0, 2] = scaled_norm[..., 0, 2] * w_s
    scaled_px[..., 1, 1] = scaled_norm[..., 1, 1] * h_s
    scaled_px[..., 1, 2] = scaled_norm[..., 1, 2] * h_s
    return scaled_norm, scaled_px, (h_s, w_s)


def select_lod_gaussians(
    gaussians: SceneGaussians,
    extrinsic_c2w: Tensor,
    intrinsic_px: Tensor,
    lod: LodMode = "all",
    scale: float = 1.0,
    footprint_k: float = 1.0,
    dist_ref: Optional[float] = None,
    soft_blend: bool = False,
) -> SceneGaussians:
    """Apply render-time LOD selection for a single target camera.

    For single-level models (gaussians.levels is None) or `lod == "all"`,
    returns `gaussians` unchanged.
    """
    if lod == "all" or gaussians.levels is None or gaussians.voxel_sizes is None:
        return gaussians

    device = gaussians.means.device
    cam_pos = extrinsic_c2w[:3, 3]
    cam_fwd = extrinsic_c2w[:3, 2]
    rel = gaussians.means - cam_pos.unsqueeze(0)
    depth = torch.clamp((rel * cam_fwd.unsqueeze(0)).sum(dim=-1), min=1e-4)
    dist = torch.clamp(rel.norm(dim=-1), min=1e-4)

    voxel_sizes = gaussians.voxel_sizes.to(device)
    num_levels = int(voxel_sizes.shape[0])
    levels = gaussians.levels.to(device)

    if lod in ("distance", "distance_tuned"):
        # VoLoDSplat / Octree-GS camera-distance rule:
        # level l = clamp(floor(log2(d_max / dist)), 0, L - 1)
        d_max = dist_ref if dist_ref is not None else float(dist.quantile(0.95).item())
        if lod == "distance_tuned":
            # Re-tuned for the output scale factor (scaling effective reference distance by scale).
            d_max = d_max * scale
        desired_f = torch.log2(torch.clamp(d_max / dist, min=1e-6))
    elif lod == "footprint":
        # Target pixel footprint rule: voxel_size(l) >= k * d_target / f_target > voxel_size(l+1)
        f_px = 0.5 * (intrinsic_px[0, 0] + intrinsic_px[1, 1])
        footprint = footprint_k * depth / torch.clamp(f_px, min=1e-6)
        # Since voxel_sizes[l] = voxel_sizes[0] / 2^l:
        # l_cont = log2(voxel_sizes[0] / footprint)
        desired_f = torch.log2(torch.clamp(voxel_sizes[0] / torch.clamp(footprint, min=1e-8), min=1e-6))
    else:
        raise ValueError(f"Unknown lod mode: {lod}")

    desired_f = torch.clamp(desired_f, 0.0, float(num_levels - 1))

    if not soft_blend:
        desired_lvl = torch.floor(desired_f).long()
        mask = levels == desired_lvl
        # Fall back to coarsest available if mask is empty.
        if not mask.any():
            mask = levels == levels.min()
        return _mask_gaussians(gaussians, mask)

    # Soft blending between floor(desired_f) and ceil(desired_f) (Octree-GS / Phase 4.2)
    lvl_lo = torch.floor(desired_f).long()
    lvl_hi = torch.clamp(lvl_lo + 1, max=num_levels - 1)
    alpha_hi = desired_f - lvl_lo.float()
    w_lo = torch.where(levels == lvl_lo, 1.0 - alpha_hi, torch.zeros_like(alpha_hi))
    w_hi = torch.where(levels == lvl_hi, alpha_hi, torch.zeros_like(alpha_hi))
    weights = torch.where(lvl_lo == lvl_hi, (levels == lvl_lo).float(), w_lo + w_hi)
    mask = weights > 1e-4
    if not mask.any():
        mask = levels == levels.min()
        weights = torch.ones_like(weights)
    sub = _mask_gaussians(gaussians, mask)
    sub.opacities = sub.opacities * weights[mask]
    return sub


def _mask_gaussians(g: SceneGaussians, mask: Tensor) -> SceneGaussians:
    return SceneGaussians(
        means=g.means[mask],
        opacities=g.opacities[mask],
        harmonics=g.harmonics[mask],
        covariances=g.covariances[mask] if g.covariances is not None else None,
        scales=g.scales[mask] if g.scales is not None else None,
        rotations=g.rotations[mask] if g.rotations is not None else None,
        levels=g.levels[mask] if g.levels is not None else None,
        voxel_sizes=g.voxel_sizes,
    )


def _get_fov(intrinsics_norm: Tensor) -> Tensor:
    """VolSplat/pixelSplat FOV calculation from normalized intrinsics [B, 3, 3]."""
    inv_k = intrinsics_norm.inverse()

    def _dir(vec):
        v = torch.tensor(vec, dtype=intrinsics_norm.dtype, device=intrinsics_norm.device)
        d = torch.einsum("bij,j->bi", inv_k, v)
        return d / d.norm(dim=-1, keepdim=True)

    fov_x = (_dir([0.0, 0.5, 1.0]) * _dir([1.0, 0.5, 1.0])).sum(dim=-1).clamp(-1.0, 1.0).acos()
    fov_y = (_dir([0.5, 0.0, 1.0]) * _dir([0.5, 1.0, 1.0])).sum(dim=-1).clamp(-1.0, 1.0).acos()
    return torch.stack((fov_x, fov_y), dim=-1)


def _get_projection_matrix(near: Tensor, far: Tensor, fov_x: Tensor, fov_y: Tensor) -> Tensor:
    tan_fov_x = (0.5 * fov_x).tan()
    tan_fov_y = (0.5 * fov_y).tan()
    top = tan_fov_y * near
    bottom = -top
    right = tan_fov_x * near
    left = -right
    b = near.shape[0]
    res = torch.zeros((b, 4, 4), dtype=torch.float32, device=near.device)
    res[:, 0, 0] = 2.0 * near / (right - left)
    res[:, 1, 1] = 2.0 * near / (top - bottom)
    res[:, 0, 2] = (right + left) / (right - left)
    res[:, 1, 2] = (top + bottom) / (top - bottom)
    res[:, 3, 2] = 1.0
    res[:, 2, 2] = far / (far - near)
    res[:, 2, 3] = -(far * near) / (far - near)
    return res


def render_gaussians_dilation(
    gaussians: SceneGaussians,
    extrinsics_c2w: Tensor,  # [V, 4, 4]
    intrinsics_norm: Tensor,  # [V, 3, 3]
    near: Tensor,  # [V]
    far: Tensor,  # [V]
    image_shape: Tuple[int, int],
    background_color: Optional[Tensor] = None,
    scale_invariant: bool = True,
) -> Tensor:
    """Render using diff-gaussian-rasterization-modified (VolSplat exact match)."""
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )

    device = gaussians.means.device
    v = extrinsics_c2w.shape[0]
    h, w = image_shape

    if background_color is None:
        bg = torch.zeros((v, 3), dtype=torch.float32, device=device)
    elif background_color.ndim == 1:
        bg = background_color.to(device=device, dtype=torch.float32).unsqueeze(0).expand(v, 3)
    else:
        bg = background_color.to(device=device, dtype=torch.float32)

    covs = gaussians.covariances
    if covs is None:
        assert gaussians.scales is not None and gaussians.rotations is not None
        covs = build_covariance_from_scales_quats(gaussians.scales, gaussians.rotations)

    d_sh = gaussians.harmonics.shape[-1]
    degree = math.isqrt(d_sh) - 1
    use_sh = d_sh > 1
    shs = rearrange(gaussians.harmonics, "g c n -> g n c").contiguous()

    row, col = torch.triu_indices(3, 3, device=device)

    images = []
    for i in range(v):
        ext_i = extrinsics_c2w[i : i + 1].clone()
        near_i = near[i : i + 1].clone()
        far_i = far[i : i + 1].clone()
        means_i = gaussians.means
        covs_i = covs

        if scale_invariant:
            sc = 1.0 / near_i
            ext_i[:, :3, 3] = ext_i[:, :3, 3] * sc[:, None]
            means_i = means_i * sc.item()
            covs_i = covs_i * (sc.item() ** 2)
            near_i = near_i * sc
            far_i = far_i * sc

        fov_x, fov_y = _get_fov(intrinsics_norm[i : i + 1]).unbind(dim=-1)
        tan_fov_x = (0.5 * fov_x).tan()
        tan_fov_y = (0.5 * fov_y).tan()

        proj = _get_projection_matrix(near_i, far_i, fov_x, fov_y).transpose(1, 2)
        view = ext_i.inverse().transpose(1, 2)
        full_proj = view @ proj

        mean_grads = torch.zeros_like(means_i)
        settings = GaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=tan_fov_x[0].item(),
            tanfovy=tan_fov_y[0].item(),
            bg=bg[i],
            scale_modifier=1.0,
            viewmatrix=view[0],
            projmatrix=full_proj[0],
            sh_degree=degree,
            campos=ext_i[0, :3, 3],
            prefiltered=False,
            debug=False,
        )
        rasterizer = GaussianRasterizer(settings)
        img, _ = rasterizer(
            means3D=means_i,
            means2D=mean_grads,
            shs=shs if use_sh else None,
            colors_precomp=None if use_sh else shs[:, 0, :],
            opacities=gaussians.opacities[..., None],
            cov3D_precomp=covs_i[:, row, col],
        )
        images.append(img)
    return torch.stack(images, dim=0)  # [V, 3, H, W]


def convert_dgr_sh_to_gsplat(shs: Tensor) -> Tensor:
    """Convert SH coefficients [N, K, 3] from dcharatan/diff-gaussian-rasterization-modified
    (e3nn Y-up l=2 convention used by pixelSplat/DepthSplat/VolSplat) to standard 3DGS/gsplat
    (Z-up l=2 convention). Exact orthogonal change of basis (43.7 dB parity at deg=2).
    """
    if shs.shape[1] < 9:
        return shs
    s3_2 = math.sqrt(3.0) / 2.0
    m_l2 = torch.tensor(
        [
            [0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -0.5, 0.0, s3_2],
            [-1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -s3_2, 0.0, -0.5],
        ],
        dtype=shs.dtype,
        device=shs.device,
    )
    out = shs.clone()
    out[:, 4:9, :] = torch.einsum("ij,gjc->gic", m_l2, shs[:, 4:9, :])
    return out


def render_gaussians_mip(
    gaussians: SceneGaussians,
    extrinsics_c2w: Tensor,  # [V, 4, 4]
    intrinsics_px: Tensor,  # [V, 3, 3] pixel-space intrinsics
    near: Tensor,  # [V]
    far: Tensor,  # [V]
    image_shape: Tuple[int, int],
    background_color: Optional[Tensor] = None,
    eps2d: float = 0.3,
    sh_convention: Literal["dgr", "gsplat"] = "dgr",
) -> Tensor:
    """Render using gsplat with 2D Mip-Splatting antialiased rasterize mode."""
    from gsplat import rasterization

    device = gaussians.means.device
    v = extrinsics_c2w.shape[0]
    h, w = image_shape

    scales = gaussians.scales
    quats = gaussians.rotations
    if scales is None or quats is None:
        assert gaussians.covariances is not None
        scales, quats = cov3d_to_scales_quats(gaussians.covariances)

    d_sh = gaussians.harmonics.shape[-1]
    sh_degree = math.isqrt(d_sh) - 1
    # gsplat expects colors as [N, K, 3] for SH, or [N, 3] when sh_degree=None
    shs = rearrange(gaussians.harmonics, "g c n -> g n c").contiguous()
    if sh_convention == "dgr" and sh_degree >= 2:
        shs = convert_dgr_sh_to_gsplat(shs).contiguous()
    viewmats = extrinsics_c2w.inverse().contiguous()  # [V, 4, 4] world-to-cam
    Ks = intrinsics_px.contiguous()  # [V, 3, 3]

    if background_color is None:
        bg = torch.zeros((v, 3), dtype=torch.float32, device=device)
    elif background_color.ndim == 1:
        bg = background_color.to(device=device, dtype=torch.float32).unsqueeze(0).expand(v, 3)
    else:
        bg = background_color.to(device=device, dtype=torch.float32)

    near_plane = float(near.min().item())
    far_plane = float(far.max().item())

    renders, _, _ = rasterization(
        means=gaussians.means.contiguous(),
        quats=quats.contiguous(),
        scales=scales.contiguous(),
        opacities=gaussians.opacities.contiguous(),
        colors=shs,
        viewmats=viewmats,
        Ks=Ks,
        width=w,
        height=h,
        near_plane=near_plane,
        far_plane=far_plane,
        eps2d=eps2d,
        sh_degree=sh_degree,
        backgrounds=bg,
        rasterize_mode="antialiased",
        packed=False,
    )
    # renders: [V, H, W, 3] -> [V, 3, H, W]
    return renders.permute(0, 3, 1, 2).contiguous()


def render_views(
    gaussians: SceneGaussians,
    extrinsics_c2w: Tensor,
    intrinsics_norm: Tensor,
    near: Tensor,
    far: Tensor,
    base_hw: Tuple[int, int],
    scale: float = 1.0,
    focal_scale: float = 1.0,
    screen_filter: ScreenFilterMode = "dilation",
    lod: LodMode = "all",
    background_color: Optional[Tensor] = None,
    eps2d: float = 0.3,
    footprint_k: float = 1.0,
    dist_ref: Optional[float] = None,
    soft_blend: bool = False,
) -> Tuple[Tensor, float]:
    """Render all target views at (scale, focal_scale) with specified filter & LOD.

    Returns:
        rendered: [V, 3, H_s, W_s]
        mean_gaussians_rendered: average number of Gaussians passed to rasterizer per view
    """
    scaled_norm, scaled_px, target_hw = scale_intrinsics_and_size(
        intrinsics_norm, base_hw, scale=scale, focal_scale=focal_scale
    )

    # Fast path when no per-view LOD filtering is active.
    if lod == "all" or gaussians.levels is None or gaussians.voxel_sizes is None:
        if screen_filter == "dilation":
            imgs = render_gaussians_dilation(
                gaussians,
                extrinsics_c2w,
                scaled_norm,
                near,
                far,
                target_hw,
                background_color=background_color,
            )
        elif screen_filter == "mip":
            imgs = render_gaussians_mip(
                gaussians,
                extrinsics_c2w,
                scaled_px,
                near,
                far,
                target_hw,
                background_color=background_color,
                eps2d=eps2d,
            )
        else:
            raise ValueError(f"Unknown screen_filter: {screen_filter}")
        return imgs, float(gaussians.num_gaussians)

    # Per-view LOD selection path (Phase 4)
    v = extrinsics_c2w.shape[0]
    imgs_list = []
    counts = []
    for i in range(v):
        g_view = select_lod_gaussians(
            gaussians,
            extrinsic_c2w=extrinsics_c2w[i],
            intrinsic_px=scaled_px[i],
            lod=lod,
            scale=scale,
            footprint_k=footprint_k,
            dist_ref=dist_ref,
            soft_blend=soft_blend,
        )
        counts.append(g_view.num_gaussians)
        bg_i = (
            None
            if background_color is None
            else (background_color if background_color.ndim == 1 else background_color[i : i + 1])
        )
        if screen_filter == "dilation":
            img_i = render_gaussians_dilation(
                g_view,
                extrinsics_c2w[i : i + 1],
                scaled_norm[i : i + 1],
                near[i : i + 1],
                far[i : i + 1],
                target_hw,
                background_color=bg_i,
            )
        elif screen_filter == "mip":
            img_i = render_gaussians_mip(
                g_view,
                extrinsics_c2w[i : i + 1],
                scaled_px[i : i + 1],
                near[i : i + 1],
                far[i : i + 1],
                target_hw,
                background_color=bg_i,
                eps2d=eps2d,
            )
        else:
            raise ValueError(f"Unknown screen_filter: {screen_filter}")
        imgs_list.append(img_i[0])
    return torch.stack(imgs_list, dim=0), float(np.mean(counts))


@torch.no_grad()
def evaluate_scene_multiscale(
    gaussians: SceneGaussians,
    target_gt_1x: Tensor,  # [V, 3, H, W] in [0, 1]
    extrinsics_c2w: Tensor,  # [V, 4, 4]
    intrinsics_norm: Tensor,  # [V, 3, 3]
    near: Tensor,  # [V]
    far: Tensor,  # [V]
    scales: Sequence[float] = STANDARD_SCALES,
    focal_scale: float = 1.0,
    screen_filter: ScreenFilterMode = "dilation",
    lod: LodMode = "all",
    real_hr_gt_by_scale: Optional[Dict[float, Tensor]] = None,
    eps2d: float = 0.3,
    footprint_k: float = 1.0,
    dist_ref: Optional[float] = None,
    soft_blend: bool = False,
    return_renders: bool = False,
) -> Tuple[Dict[float, ScaleMetrics], Optional[Dict[float, Tensor]]]:
    """Evaluate one scene's Gaussians across all target scales."""
    base_hw = (int(target_gt_1x.shape[-2]), int(target_gt_1x.shape[-1]))
    v = int(target_gt_1x.shape[0])
    results: Dict[float, ScaleMetrics] = {}
    renders_out: Optional[Dict[float, Tensor]] = {} if return_renders else None

    # Precompute (scales, rotations) once per scene if needed by mip rasterizer
    if screen_filter == "mip" and (gaussians.scales is None or gaussians.rotations is None):
        assert gaussians.covariances is not None
        sc, qt = cov3d_to_scales_quats(gaussians.covariances)
        gaussians = SceneGaussians(
            means=gaussians.means,
            opacities=gaussians.opacities,
            harmonics=gaussians.harmonics,
            covariances=gaussians.covariances,
            scales=sc,
            rotations=qt,
            levels=gaussians.levels,
            voxel_sizes=gaussians.voxel_sizes,
        )

    for s in scales:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pred, n_gauss = render_views(
            gaussians=gaussians,
            extrinsics_c2w=extrinsics_c2w,
            intrinsics_norm=intrinsics_norm,
            near=near,
            far=far,
            base_hw=base_hw,
            scale=s,
            focal_scale=focal_scale,
            screen_filter=screen_filter,
            lod=lod,
            eps2d=eps2d,
            footprint_k=footprint_k,
            dist_ref=dist_ref,
            soft_blend=soft_blend,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        else:
            peak_vram_mb = 0.0
        dt = max(time.perf_counter() - t0, 1e-9)
        fps = v / dt

        pred_clamped = pred.clamp(0.0, 1.0)
        target_hw = (int(pred_clamped.shape[-2]), int(pred_clamped.shape[-1]))

        hrrc_psnr = hrrc_ssim = hrrc_lpips = None
        if abs(s - 1.0) < 1e-6:
            gt_eval = target_gt_1x
            gt_type = "native"
            psnr = float(compute_psnr(gt_eval, pred_clamped).mean().item())
            ssim = float(compute_ssim(gt_eval, pred_clamped).mean().item())
            lpips_val = float(compute_lpips(gt_eval, pred_clamped).mean().item())
        elif s < 1.0:
            gt_eval = make_zoom_out_gt(target_gt_1x, target_hw)
            gt_type = "area"
            psnr = float(compute_psnr(gt_eval, pred_clamped).mean().item())
            ssim = float(compute_ssim(gt_eval, pred_clamped).mean().item())
            lpips_val = float(compute_lpips(gt_eval, pred_clamped).mean().item())
        else:
            # Zoom-in: always compute HRRC as secondary metric; prefer real HR GT if supplied
            hrrc = compute_hrrc(target_gt_1x, pred_clamped, target_hw=target_hw)
            hrrc_psnr = float(hrrc["hrrc_psnr"].mean().item())
            hrrc_ssim = float(hrrc["hrrc_ssim"].mean().item())
            hrrc_lpips = float(hrrc["hrrc_lpips"].mean().item())
            if real_hr_gt_by_scale is not None and s in real_hr_gt_by_scale:
                gt_eval = real_hr_gt_by_scale[s].to(pred_clamped.device)
                gt_type = "real_hr"
                psnr = float(compute_psnr(gt_eval, pred_clamped).mean().item())
                ssim = float(compute_ssim(gt_eval, pred_clamped).mean().item())
                lpips_val = float(compute_lpips(gt_eval, pred_clamped).mean().item())
            else:
                gt_type = "hrrc_bicubic"
                psnr, ssim, lpips_val = hrrc_psnr, hrrc_ssim, hrrc_lpips

        results[s] = ScaleMetrics(
            scale=s,
            psnr=psnr,
            ssim=ssim,
            lpips=lpips_val,
            gaussian_count=n_gauss,
            peak_vram_mb=peak_vram_mb,
            render_fps=fps,
            gt_type=gt_type,
            hrrc_psnr=hrrc_psnr,
            hrrc_ssim=hrrc_ssim,
            hrrc_lpips=hrrc_lpips,
        )
        if renders_out is not None:
            renders_out[s] = pred_clamped.detach().cpu()

    return results, renders_out


@torch.no_grad()
def evaluate_supersample_control(
    gaussians: SceneGaussians,
    target_gt_1x: Tensor,  # [V, 3, H, W] in [0, 1]
    extrinsics_c2w: Tensor,  # [V, 4, 4]
    intrinsics_norm: Tensor,  # [V, 3, 3]
    near: Tensor,  # [V]
    far: Tensor,  # [V]
    zoom_out_scales: Sequence[float] = (0.25, 0.5),
    focal_scale: float = 1.0,
    screen_filter: ScreenFilterMode = "dilation",
    lod: LodMode = "all",
    eps2d: float = 0.3,
) -> Dict[float, ScaleMetrics]:
    """Harness control ("supersample + downsample"): render at 1x, area-downsample
    to each zoom-out scale (1/4x, 1/2x), and score against zoom-out GT while timing
    the full 1x render + downsample cost per scale.
    """
    base_hw = (int(target_gt_1x.shape[-2]), int(target_gt_1x.shape[-1]))
    v = int(target_gt_1x.shape[0])
    results: Dict[float, ScaleMetrics] = {}

    if screen_filter == "mip" and (gaussians.scales is None or gaussians.rotations is None):
        assert gaussians.covariances is not None
        sc, qt = cov3d_to_scales_quats(gaussians.covariances)
        gaussians = SceneGaussians(
            means=gaussians.means,
            opacities=gaussians.opacities,
            harmonics=gaussians.harmonics,
            covariances=gaussians.covariances,
            scales=sc,
            rotations=qt,
            levels=gaussians.levels,
            voxel_sizes=gaussians.voxel_sizes,
        )

    for s in zoom_out_scales:
        assert s < 1.0, f"Supersample control applies to zoom-out scales (<1.0), got {s}"
        target_hw = (max(1, int(round(base_hw[0] * s))), max(1, int(round(base_hw[1] * s))))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pred_1x, n_gauss = render_views(
            gaussians=gaussians,
            extrinsics_c2w=extrinsics_c2w,
            intrinsics_norm=intrinsics_norm,
            near=near,
            far=far,
            base_hw=base_hw,
            scale=1.0,
            focal_scale=focal_scale,
            screen_filter=screen_filter,
            lod=lod,
            eps2d=eps2d,
        )
        pred_ds = make_zoom_out_gt(pred_1x.clamp(0.0, 1.0), target_hw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        else:
            peak_vram_mb = 0.0
        dt = max(time.perf_counter() - t0, 1e-9)
        fps = v / dt

        gt_eval = make_zoom_out_gt(target_gt_1x, target_hw)
        results[s] = ScaleMetrics(
            scale=s,
            psnr=float(compute_psnr(gt_eval, pred_ds).mean().item()),
            ssim=float(compute_ssim(gt_eval, pred_ds).mean().item()),
            lpips=float(compute_lpips(gt_eval, pred_ds).mean().item()),
            gaussian_count=n_gauss,
            peak_vram_mb=peak_vram_mb,
            render_fps=fps,
            gt_type="supersample_1x_area",
        )
    return results


@torch.no_grad()
def evaluate_upsample_control(
    gaussians: SceneGaussians,
    target_gt_1x: Tensor,  # [V, 3, H, W] in [0, 1]
    extrinsics_c2w: Tensor,  # [V, 4, 4]
    intrinsics_norm: Tensor,  # [V, 3, 3]
    near: Tensor,  # [V]
    far: Tensor,  # [V]
    zoom_in_scales: Sequence[float] = (2.0,),
    real_hr_gt_by_scale: Optional[Dict[float, Tensor]] = None,
    focal_scale: float = 1.0,
    screen_filter: ScreenFilterMode = "dilation",
    lod: LodMode = "all",
    eps2d: float = 0.3,
) -> Dict[float, ScaleMetrics]:
    """Harness control ("1x render + bicubic upsample"): render at 1x, bicubic-upsample
    to each zoom-in scale (e.g. 2x on DL3DV real HR), and score against real HR GT (or HRRC).
    """
    base_hw = (int(target_gt_1x.shape[-2]), int(target_gt_1x.shape[-1]))
    v = int(target_gt_1x.shape[0])
    results: Dict[float, ScaleMetrics] = {}

    if screen_filter == "mip" and (gaussians.scales is None or gaussians.rotations is None):
        assert gaussians.covariances is not None
        sc, qt = cov3d_to_scales_quats(gaussians.covariances)
        gaussians = SceneGaussians(
            means=gaussians.means,
            opacities=gaussians.opacities,
            harmonics=gaussians.harmonics,
            covariances=gaussians.covariances,
            scales=sc,
            rotations=qt,
            levels=gaussians.levels,
            voxel_sizes=gaussians.voxel_sizes,
        )

    for s in zoom_in_scales:
        assert s > 1.0, f"Upsample control applies to zoom-in scales (>1.0), got {s}"
        target_hw = (max(1, int(round(base_hw[0] * s))), max(1, int(round(base_hw[1] * s))))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pred_1x, n_gauss = render_views(
            gaussians=gaussians,
            extrinsics_c2w=extrinsics_c2w,
            intrinsics_norm=intrinsics_norm,
            near=near,
            far=far,
            base_hw=base_hw,
            scale=1.0,
            focal_scale=focal_scale,
            screen_filter=screen_filter,
            lod=lod,
            eps2d=eps2d,
        )
        pred_up = F.interpolate(
            pred_1x.clamp(0.0, 1.0), size=target_hw, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        else:
            peak_vram_mb = 0.0
        dt = max(time.perf_counter() - t0, 1e-9)
        fps = v / dt

        if real_hr_gt_by_scale is not None and s in real_hr_gt_by_scale:
            gt_eval = real_hr_gt_by_scale[s].to(pred_up.device)
            gt_type = "upsample_1x_bicubic_vs_real_hr"
        else:
            gt_eval = make_hrrc_gt(target_gt_1x, target_hw)
            gt_type = "upsample_1x_bicubic_vs_hrrc"

        results[s] = ScaleMetrics(
            scale=s,
            psnr=float(compute_psnr(gt_eval, pred_up).mean().item()),
            ssim=float(compute_ssim(gt_eval, pred_up).mean().item()),
            lpips=float(compute_lpips(gt_eval, pred_up).mean().item()),
            gaussian_count=n_gauss,
            peak_vram_mb=peak_vram_mb,
            render_fps=fps,
            gt_type=gt_type,
        )
    return results


def save_multiscale_grid(
    renders_by_scale: Dict[float, Tensor],
    gt_1x: Tensor,
    save_path: Path,
    view_idx: int = 0,
    tile_size: int = 256,
) -> None:
    """Save a 2-row comparison grid (top: GT, bottom: Rendered) across all scales."""
    scales = sorted(renders_by_scale.keys())
    label_h = 24
    pad = 4
    n_cols = len(scales)
    grid_w = n_cols * (tile_size + pad) + pad
    grid_h = 2 * (tile_size + label_h + pad) + pad
    canvas = Image.new("RGB", (grid_w, grid_h), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    gt_view = gt_1x[view_idx : view_idx + 1].detach().cpu().float()

    for col, s in enumerate(scales):
        pred_view = renders_by_scale[s][view_idx : view_idx + 1].float()
        hw = (pred_view.shape[-2], pred_view.shape[-1])
        if abs(s - 1.0) < 1e-6:
            gt_s = gt_view
        elif s < 1.0:
            gt_s = make_zoom_out_gt(gt_view, hw)
        else:
            gt_s = make_hrrc_gt(gt_view, hw)

        # Resize both to tile_size with NEAREST so pixelation/aliasing at 1/4x stays visible.
        gt_disp = F.interpolate(gt_s, size=(tile_size, tile_size), mode="nearest")[0]
        pred_disp = F.interpolate(pred_view, size=(tile_size, tile_size), mode="nearest")[0]

        gt_pil = Image.fromarray((gt_disp.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8))
        pred_pil = Image.fromarray((pred_disp.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8))

        x = pad + col * (tile_size + pad)
        y_gt = pad
        y_pred = pad + tile_size + label_h + pad

        draw.text((x + 4, y_gt + 4), f"GT {format_scale_label(s)} ({hw[0]}x{hw[1]})", fill=(235, 235, 235))
        canvas.paste(gt_pil, (x, y_gt + label_h))

        draw.text((x + 4, y_pred + 4), f"Pred {format_scale_label(s)}", fill=(235, 235, 235))
        canvas.paste(pred_pil, (x, y_pred + label_h))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)


def save_comparison_grid(
    renders_dilation: Dict[float, Tensor],
    renders_mip: Dict[float, Tensor],
    gt_1x: Tensor,
    save_path: Path,
    real_hr_gt_by_scale: Optional[Dict[float, Tensor]] = None,
    view_idx: int = 0,
    tile_size: int = 256,
    title: str = "",
) -> None:
    """Save a 3-row 5-scale comparison grid: GT vs Dilation vs Mip (Task 1.4)."""
    scales = sorted(renders_dilation.keys())
    label_h = 24
    title_h = 28 if title else 0
    pad = 4
    n_cols = len(scales)
    grid_w = n_cols * (tile_size + pad) + pad
    grid_h = title_h + 3 * (tile_size + label_h + pad) + pad
    canvas = Image.new("RGB", (grid_w, grid_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad + 4, 6), title, fill=(245, 245, 245))

    gt_view = gt_1x[view_idx : view_idx + 1].detach().cpu().float()

    for col, s in enumerate(scales):
        dil_v = renders_dilation[s][view_idx : view_idx + 1].float()
        mip_v = renders_mip[s][view_idx : view_idx + 1].float()
        hw = (dil_v.shape[-2], dil_v.shape[-1])
        if abs(s - 1.0) < 1e-6:
            gt_s, gt_lbl = gt_view, "native"
        elif s < 1.0:
            gt_s, gt_lbl = make_zoom_out_gt(gt_view, hw), "area"
        elif real_hr_gt_by_scale is not None and s in real_hr_gt_by_scale:
            gt_s, gt_lbl = real_hr_gt_by_scale[s][view_idx : view_idx + 1].detach().cpu().float(), "real HR"
        else:
            gt_s, gt_lbl = make_hrrc_gt(gt_view, hw), "HRRC"

        psnr_dil = float(compute_psnr(gt_s, dil_v).item())
        psnr_mip = float(compute_psnr(gt_s, mip_v).item())

        def _to_tile(t: Tensor) -> Image.Image:
            disp = F.interpolate(t, size=(tile_size, tile_size), mode="nearest")[0]
            return Image.fromarray((disp.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8))

        x = pad + col * (tile_size + pad)
        rows_data = [
            (f"GT {format_scale_label(s)} ({hw[0]}x{hw[1]}, {gt_lbl})", _to_tile(gt_s)),
            (f"Dilation {format_scale_label(s)} | {psnr_dil:.2f} dB", _to_tile(dil_v)),
            (f"Mip 2D {format_scale_label(s)} | {psnr_mip:.2f} dB", _to_tile(mip_v)),
        ]
        for r_idx, (lbl, pil_img) in enumerate(rows_data):
            y = title_h + pad + r_idx * (tile_size + label_h + pad)
            draw.text((x + 4, y + 4), lbl, fill=(235, 235, 235))
            canvas.paste(pil_img, (x, y + label_h))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)


def format_markdown_table(agg: Dict[float, Dict[str, float]]) -> str:
    """Format aggregated per-scale metrics in Plan 3's standard 5-column layout."""
    scales = sorted(agg.keys())
    headers = ["Metric"] + [format_scale_label(s) for s in scales]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    rows = [
        ("PSNR (dB)", "psnr", "{:.2f}"),
        ("SSIM", "ssim", "{:.4f}"),
        ("LPIPS", "lpips", "{:.4f}"),
        ("Gaussians", "gaussian_count", "{:,.0f}"),
        ("Peak VRAM (MB)", "peak_vram_mb", "{:.1f}"),
        ("Render FPS", "render_fps", "{:.1f}"),
    ]
    for label, key, fmt in rows:
        vals = [fmt.format(agg[s][key]) for s in scales]
        lines.append("| " + " | ".join([label] + vals) + " |")
    return "\n".join(lines)


def _clear_src_modules() -> None:
    """Remove cached `src.*` modules so volsplat and depthsplat don't collide."""
    to_del = [k for k in list(sys.modules.keys()) if k == "src" or k.startswith("src.")]
    for k in to_del:
        del sys.modules[k]


def _load_volsplat_model_and_loader(
    volsplat_root: Path,
    checkpoint_path: Path,
    dataset_root: Path,
    index_path: Path,
    num_context_views: int = 6,
    test_chunk_interval: int = 10,
    seed: int = 111123,
    build_loader: bool = True,
):
    """Instantiate VolSplat ModelWrapper + RE10K test DataLoader from third_party/volsplat."""
    _clear_src_modules()
    volsplat_str = str(volsplat_root.resolve())
    sys.path = [p for p in sys.path if "third_party/depthsplat" not in p]
    if volsplat_str not in sys.path:
        sys.path.insert(0, volsplat_str)

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    overrides = [
        "+experiment=re10k",
        "data_loader.train.batch_size=1",
        "data_loader.test.num_workers=0",
        f"dataset.roots=[{dataset_root.resolve().as_posix()}]",
        f"dataset.test_chunk_interval={test_chunk_interval}",
        "dataset/view_sampler=evaluation",
        f"dataset.view_sampler.num_context_views={num_context_views}",
        f"dataset.view_sampler.index_path={index_path.resolve().as_posix()}",
        "model.encoder.num_scales=2",
        "model.encoder.upsample_factor=2",
        "model.encoder.lowest_feature_resolution=4",
        "model.encoder.monodepth_vit_type=vitb",
        "mode=test",
        f"seed={seed}",
        f"checkpointing.pretrained_model={checkpoint_path.resolve().as_posix()}",
    ]

    with initialize_config_dir(
        version_base=None, config_dir=str((volsplat_root / "config").resolve())
    ):
        cfg_dict = compose(config_name="main", overrides=overrides)

    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)

    step_tracker = StepTracker()
    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    model = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        decoder,
        get_losses(cfg.loss),
        step_tracker,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model = model.cuda().eval()

    filter_spec = ckpt.get("filter_spec", None) if isinstance(ckpt, dict) else None
    adapter = None
    if filter_spec is not None:
        from ssplat.filters.volsplat_adapter import Phase2FilterSpec, ScaleVolSplatAdapter

        spec = Phase2FilterSpec.from_dict(filter_spec)
        adapter = ScaleVolSplatAdapter(model, spec)
        print(f"[Scale-VolSplat] Detected Phase 2 checkpoint filter_spec={spec.to_dict()}", flush=True)

    test_loader = None
    if build_loader:
        data_module = DataModule(cfg.dataset, cfg.data_loader, step_tracker, global_rank=0)
        test_loader = data_module.test_dataloader()
    return model, test_loader, cfg, adapter


def _load_depthsplat_model_and_loader(
    depthsplat_root: Path,
    checkpoint_path: Path,
    dataset_root: Path,
    index_path: Path,
    num_context_views: int = 2,
    test_chunk_interval: int = 10,
    seed: int = 111123,
    build_loader: bool = True,
):
    """Instantiate DepthSplat ModelWrapper + RE10K test DataLoader from third_party/depthsplat."""
    _clear_src_modules()
    ds_str = str(depthsplat_root.resolve())
    sys.path = [p for p in sys.path if "third_party/volsplat" not in p]
    if ds_str not in sys.path:
        sys.path.insert(0, ds_str)

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    overrides = [
        "+experiment=re10k",
        "data_loader.train.batch_size=1",
        "data_loader.test.num_workers=0",
        f"dataset.roots=[{dataset_root.resolve().as_posix()}]",
        f"dataset.test_chunk_interval={test_chunk_interval}",
        "dataset/view_sampler=evaluation",
        f"dataset.view_sampler.num_context_views={num_context_views}",
        f"dataset.view_sampler.index_path={index_path.resolve().as_posix()}",
        "model.encoder.num_scales=2",
        "model.encoder.upsample_factor=2",
        "model.encoder.lowest_feature_resolution=4",
        "model.encoder.monodepth_vit_type=vitb",
        "mode=test",
        f"seed={seed}",
        f"checkpointing.pretrained_model={checkpoint_path.resolve().as_posix()}",
    ]

    with initialize_config_dir(
        version_base=None, config_dir=str((depthsplat_root / "config").resolve())
    ):
        cfg_dict = compose(config_name="main", overrides=overrides)

    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)

    step_tracker = StepTracker()
    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    model = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        decoder,
        get_losses(cfg.loss),
        step_tracker,
    )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    # Handle checkpoint prefixes if needed
    res = model.load_state_dict(state_dict, strict=False)
    print(
        f"[DepthSplat] Loaded {checkpoint_path.name}: missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)}",
        flush=True,
    )
    model = model.cuda().eval()

    test_loader = None
    if build_loader:
        data_module = DataModule(cfg.dataset, cfg.data_loader, step_tracker, global_rank=0)
        test_loader = data_module.test_dataloader()
    return model, test_loader, cfg


def _rescale_and_center_crop_pil(img: Image.Image, target_hw: Tuple[int, int]) -> Tuple[Tensor, float, float]:
    """Exact match to VolSplat/DepthSplat crop_shim.rescale_and_crop on a PIL image."""
    w_in, h_in = img.size
    h_out, w_out = target_hw
    scale_factor = max(h_out / h_in, w_out / w_in)
    h_scaled = round(h_in * scale_factor)
    w_scaled = round(w_in * scale_factor)
    resized = img.resize((w_scaled, h_scaled), Image.BILINEAR)
    row = (h_scaled - h_out) // 2
    col = (w_scaled - w_out) // 2
    cropped = resized.crop((col, row, col + w_out, row + h_out))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor, w_scaled / w_out, h_scaled / h_out


def _iter_dl3dv_batches(
    dataset_root: Path,
    index_path: Path,
    base_hw: Tuple[int, int] = (256, 256),
    near_val: float = 0.5,
    far_val: float = 100.0,
):
    """Yield (batch, real_hr_gt_by_scale) for DL3DV 960p .torch chunks.

    Each source frame is 540x960, so 2x (512x512) has exact REAL high-res GT
    directly cropped/resized from the native 540x960 source image.
    """
    from io import BytesIO

    test_dir = dataset_root / "test"
    chunk_index = json.loads((test_dir / "index.json").read_text())
    split = json.loads(index_path.read_text())

    # Group scenes by chunk file so each .torch chunk is loaded once
    by_chunk: Dict[str, List[str]] = {}
    for scene_key, entry in split.items():
        if entry is None or scene_key not in chunk_index:
            continue
        by_chunk.setdefault(chunk_index[scene_key], []).append(scene_key)

    for chunk_fname in sorted(by_chunk.keys()):
        chunk = torch.load(test_dir / chunk_fname, map_location="cpu")
        ex_map = {ex["key"]: ex for ex in chunk}
        for scene_key in sorted(by_chunk[chunk_fname]):
            if scene_key not in ex_map:
                continue
            ex = ex_map[scene_key]
            cams = ex["cameras"]  # [T, 18]: fx, fy, cx, cy, 0, 0, w2c(12)
            raw_imgs = ex["images"]
            ctx_ids = split[scene_key]["context"]
            tgt_ids = split[scene_key]["target"]
            if max(ctx_ids + tgt_ids) >= len(raw_imgs):
                continue

            def _build_views(ids: List[int], hw: Tuple[int, int]):
                imgs, exts, ints = [], [], []
                for idx in ids:
                    pil = Image.open(BytesIO(raw_imgs[idx].numpy().tobytes())).convert("RGB")
                    t_img, fx_mul, fy_mul = _rescale_and_center_crop_pil(pil, hw)
                    imgs.append(t_img)

                    c = cams[idx]
                    K = torch.eye(3, dtype=torch.float32)
                    K[0, 0] = c[0] * fx_mul
                    K[1, 1] = c[1] * fy_mul
                    K[0, 2] = c[2]
                    K[1, 2] = c[3]
                    ints.append(K)

                    w2c = torch.eye(4, dtype=torch.float32)
                    w2c[:3, :4] = c[6:].reshape(3, 4)
                    c2w = torch.linalg.inv(w2c)
                    exts.append(c2w)

                v = len(ids)
                return {
                    "image": torch.stack(imgs, dim=0).unsqueeze(0),
                    "extrinsics": torch.stack(exts, dim=0).unsqueeze(0),
                    "intrinsics": torch.stack(ints, dim=0).unsqueeze(0),
                    "near": torch.full((1, v), near_val, dtype=torch.float32),
                    "far": torch.full((1, v), far_val, dtype=torch.float32),
                    "index": torch.tensor([ids], dtype=torch.int64),
                }

            ctx_views = _build_views(ctx_ids, base_hw)
            tgt_views = _build_views(tgt_ids, base_hw)

            # Real high-res 2x (512x512) GT directly from 540x960 source frames!
            hr_hw = (base_hw[0] * 2, base_hw[1] * 2)
            hr_imgs = []
            for idx in tgt_ids:
                pil = Image.open(BytesIO(raw_imgs[idx].numpy().tobytes())).convert("RGB")
                if min(pil.size[0], pil.size[1]) >= max(hr_hw):
                    t_hr, _, _ = _rescale_and_center_crop_pil(pil, hr_hw)
                    hr_imgs.append(t_hr)
            real_hr = {2.0: torch.stack(hr_imgs, dim=0)} if len(hr_imgs) == len(tgt_ids) else None

            batch = {
                "scene": [scene_key],
                "context": ctx_views,
                "target": tgt_views,
            }
            yield batch, real_hr


@torch.no_grad()
def run_eval(args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_path = Path(args.checkpoint)
    dataset_root = Path(args.dataset_root)
    index_path = Path(args.index_path)
    scales = [float(x) for x in args.scales.split(",")]
    filters: List[ScreenFilterMode] = (
        ["dilation", "mip"] if args.screen_filter == "both" else [args.screen_filter]
    )

    build_loader = args.dataset == "re10k"
    adapter = None
    if args.model == "volsplat":
        model, test_loader, _, adapter = _load_volsplat_model_and_loader(
            volsplat_root=Path(args.volsplat_root),
            checkpoint_path=ckpt_path,
            dataset_root=dataset_root,
            index_path=index_path,
            num_context_views=args.num_context_views,
            test_chunk_interval=args.test_chunk_interval,
            seed=args.seed,
            build_loader=build_loader,
        )
    elif args.model == "depthsplat":
        model, test_loader, _ = _load_depthsplat_model_and_loader(
            depthsplat_root=Path(args.depthsplat_root),
            checkpoint_path=ckpt_path,
            dataset_root=dataset_root,
            index_path=index_path,
            num_context_views=args.num_context_views,
            test_chunk_interval=args.test_chunk_interval,
            seed=args.seed,
            build_loader=build_loader,
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    if args.dataset == "re10k":
        iterator = ((b, None) for b in test_loader)
    elif args.dataset == "dl3dv":
        iterator = _iter_dl3dv_batches(dataset_root, index_path, base_hw=(256, 256))
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    if args.eps2d is not None:
        effective_eps2d = float(args.eps2d)
    elif adapter is not None:
        effective_eps2d = float(adapter.spec.eps2d)
    else:
        effective_eps2d = 0.3
    print(f"[Eval] Using effective eps2d={effective_eps2d}", flush=True)

    per_filter_records: Dict[str, Dict[float, List[ScaleMetrics]]] = {
        flt: {s: [] for s in scales} for flt in filters
    }
    zoom_out_scales = [s for s in scales if s < 1.0]
    zoom_in_scales = [s for s in scales if s > 1.0]
    ss_records: Dict[str, Dict[float, List[ScaleMetrics]]] = {
        flt: {s: [] for s in zoom_out_scales} for flt in filters
    }
    up_records: Dict[str, Dict[float, List[ScaleMetrics]]] = {
        flt: {s: [] for s in zoom_in_scales} for flt in filters
    }
    per_scene_1x: Dict[str, Dict[str, Dict[str, float]]] = {flt: {} for flt in filters}
    scene_names: List[str] = []
    saved_grid = False

    for idx, (batch, real_hr) in enumerate(iterator):
        if args.max_scenes is not None and idx >= args.max_scenes:
            break

        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        if getattr(args, "slice_ctx_views", None) is not None:
            ctx = batch["context"]
            v_all = ctx["image"].shape[1]
            if v_all > args.slice_ctx_views:
                ctx_idx = (
                    torch.linspace(0, v_all - 1, args.slice_ctx_views)
                    .round()
                    .long()
                    .to(ctx["image"].device)
                )
                batch["context"] = {
                    k: (
                        val[:, ctx_idx]
                        if torch.is_tensor(val) and val.ndim >= 2 and val.shape[1] == v_all
                        else val
                    )
                    for k, val in ctx.items()
                }
        scene = batch["scene"][0]
        scene_names.append(scene)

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
            torch.cuda.empty_cache()
        else:
            enc_out = model.encoder(batch["context"], global_step=0, deterministic=False)
            raw_g = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
            del enc_out
            torch.cuda.empty_cache()

            sg = SceneGaussians(
                means=raw_g.means[0],
                covariances=raw_g.covariances[0],
                harmonics=raw_g.harmonics[0],
                opacities=raw_g.opacities[0],
            )

        need_renders = bool(args.save_grid) and not saved_grid and (
            args.grid_scene is None or scene == args.grid_scene
        )
        renders_by_flt: Dict[str, Dict[float, Tensor]] = {}
        last_res: Dict[str, Dict[float, ScaleMetrics]] = {}

        for flt in filters:
            res, renders = evaluate_scene_multiscale(
                gaussians=sg,
                target_gt_1x=batch["target"]["image"][0],
                extrinsics_c2w=batch["target"]["extrinsics"][0],
                intrinsics_norm=batch["target"]["intrinsics"][0],
                near=batch["target"]["near"][0],
                far=batch["target"]["far"][0],
                scales=scales,
                focal_scale=args.focal_scale,
                screen_filter=flt,
                lod=args.lod,
                real_hr_gt_by_scale=real_hr,
                eps2d=effective_eps2d,
                return_renders=need_renders,
            )
            last_res[flt] = res
            for s in scales:
                per_filter_records[flt][s].append(res[s])
            if 1.0 in res:
                per_scene_1x[flt][scene] = {
                    "psnr": res[1.0].psnr,
                    "ssim": res[1.0].ssim,
                    "lpips": res[1.0].lpips,
                }
            if need_renders and renders is not None:
                renders_by_flt[flt] = renders
            if args.supersample_control and zoom_out_scales:
                ss_res = evaluate_supersample_control(
                    gaussians=sg,
                    target_gt_1x=batch["target"]["image"][0],
                    extrinsics_c2w=batch["target"]["extrinsics"][0],
                    intrinsics_norm=batch["target"]["intrinsics"][0],
                    near=batch["target"]["near"][0],
                    far=batch["target"]["far"][0],
                    zoom_out_scales=zoom_out_scales,
                    focal_scale=args.focal_scale,
                    screen_filter=flt,
                    lod=args.lod,
                    eps2d=effective_eps2d,
                )
                for s in zoom_out_scales:
                    ss_records[flt][s].append(ss_res[s])
            if args.upsample_control and zoom_in_scales:
                up_res = evaluate_upsample_control(
                    gaussians=sg,
                    target_gt_1x=batch["target"]["image"][0],
                    extrinsics_c2w=batch["target"]["extrinsics"][0],
                    intrinsics_norm=batch["target"]["intrinsics"][0],
                    near=batch["target"]["near"][0],
                    far=batch["target"]["far"][0],
                    zoom_in_scales=zoom_in_scales,
                    real_hr_gt_by_scale=real_hr,
                    focal_scale=args.focal_scale,
                    screen_filter=flt,
                    lod=args.lod,
                    eps2d=effective_eps2d,
                )
                for s in zoom_in_scales:
                    up_records[flt][s].append(up_res[s])

        if need_renders:
            if "dilation" in renders_by_flt and "mip" in renders_by_flt:
                save_comparison_grid(
                    renders_dilation=renders_by_flt["dilation"],
                    renders_mip=renders_by_flt["mip"],
                    gt_1x=batch["target"]["image"][0],
                    save_path=Path(args.save_grid),
                    real_hr_gt_by_scale=real_hr,
                    title=f"{args.model} | {args.dataset} | scene={scene} ({args.num_context_views}v)",
                )
            else:
                flt0 = filters[0]
                save_multiscale_grid(renders_by_flt[flt0], batch["target"]["image"][0], Path(args.save_grid))
            saved_grid = True

        if (idx + 1) % 10 == 0 or idx == 0:
            s1 = 1.0 if 1.0 in scales else scales[0]
            parts = []
            for flt in filters:
                r = last_res[flt][s1]
                parts.append(f"{flt}:{r.psnr:.2f}dB/{r.lpips:.3f}")
            print(
                f"[{idx + 1}] scene={scene} | {format_scale_label(s1)} "
                + " | ".join(parts)
                + f" | N={last_res[filters[0]][s1].gaussian_count:.0f}",
                flush=True,
            )

    def _agg_filter(flt: str) -> Dict[float, Dict[str, object]]:
        agg: Dict[float, Dict[str, object]] = {}
        for s in scales:
            recs = per_filter_records[flt][s]
            if not recs:
                continue
            row: Dict[str, object] = {
                "psnr": float(np.mean([r.psnr for r in recs])),
                "ssim": float(np.mean([r.ssim for r in recs])),
                "lpips": float(np.mean([r.lpips for r in recs])),
                "gaussian_count": float(np.mean([r.gaussian_count for r in recs])),
                "peak_vram_mb": float(np.max([r.peak_vram_mb for r in recs])),
                "render_fps": float(np.mean([r.render_fps for r in recs])),
                "gt_type": recs[0].gt_type,
            }
            if recs[0].hrrc_psnr is not None:
                row["hrrc_psnr"] = float(np.mean([r.hrrc_psnr for r in recs if r.hrrc_psnr is not None]))
                row["hrrc_ssim"] = float(np.mean([r.hrrc_ssim for r in recs if r.hrrc_ssim is not None]))
                row["hrrc_lpips"] = float(np.mean([r.hrrc_lpips for r in recs if r.hrrc_lpips is not None]))
            agg[s] = row
        return agg

    by_filter_out = {}
    for flt in filters:
        agg = _agg_filter(flt)
        md = format_markdown_table(agg)
        print(f"\n=== {args.model} on {args.dataset} ({args.num_context_views}v) | screen_filter={flt} ===")
        print(md + "\n", flush=True)
        entry: Dict[str, object] = {
            "scales": {str(s): agg[s] for s in agg},
            "per_scene_1x": per_scene_1x[flt],
            "markdown_table": md,
        }
        if args.supersample_control and zoom_out_scales:
            ss_agg: Dict[float, Dict[str, object]] = {}
            for s in zoom_out_scales:
                recs = ss_records[flt][s]
                if not recs:
                    continue
                fps_mean = float(np.mean([r.render_fps for r in recs]))
                direct_fps = float(agg[s]["render_fps"]) if s in agg else float("nan")
                ss_agg[s] = {
                    "psnr": float(np.mean([r.psnr for r in recs])),
                    "ssim": float(np.mean([r.ssim for r in recs])),
                    "lpips": float(np.mean([r.lpips for r in recs])),
                    "gaussian_count": float(np.mean([r.gaussian_count for r in recs])),
                    "peak_vram_mb": float(np.max([r.peak_vram_mb for r in recs])),
                    "render_fps": fps_mean,
                    "render_ms_per_view": 1000.0 / max(fps_mean, 1e-9),
                    "direct_render_ms_per_view": 1000.0 / max(direct_fps, 1e-9),
                    "slowdown_vs_direct": direct_fps / max(fps_mean, 1e-9),
                    "pixel_ratio_vs_direct": float(round(1.0 / (s * s), 2)),
                    "gt_type": recs[0].gt_type,
                }
            ss_md = format_markdown_table(ss_agg)
            print(f"=== Supersample+Downsample Control (1x -> area) | {args.model} on {args.dataset} | filter={flt} ===")
            print(ss_md + "\n", flush=True)
            entry["supersample_control"] = {str(s): ss_agg[s] for s in ss_agg}
            entry["supersample_control_markdown"] = ss_md
        if args.upsample_control and zoom_in_scales:
            up_agg: Dict[float, Dict[str, object]] = {}
            for s in zoom_in_scales:
                recs = up_records[flt][s]
                if not recs:
                    continue
                fps_mean = float(np.mean([r.render_fps for r in recs]))
                direct_fps = float(agg[s]["render_fps"]) if s in agg else float("nan")
                up_agg[s] = {
                    "psnr": float(np.mean([r.psnr for r in recs])),
                    "ssim": float(np.mean([r.ssim for r in recs])),
                    "lpips": float(np.mean([r.lpips for r in recs])),
                    "gaussian_count": float(np.mean([r.gaussian_count for r in recs])),
                    "peak_vram_mb": float(np.max([r.peak_vram_mb for r in recs])),
                    "render_fps": fps_mean,
                    "render_ms_per_view": 1000.0 / max(fps_mean, 1e-9),
                    "direct_render_ms_per_view": 1000.0 / max(direct_fps, 1e-9),
                    "gt_type": recs[0].gt_type,
                }
            up_md = format_markdown_table(up_agg)
            print(f"=== Upsample Control (1x -> bicubic) | {args.model} on {args.dataset} | filter={flt} ===")
            print(up_md + "\n", flush=True)
            entry["upsample_control"] = {str(s): up_agg[s] for s in up_agg}
            entry["upsample_control_markdown"] = up_md
        by_filter_out[flt] = entry

    # Preserve backwards-compatible top-level keys when single filter requested
    payload: Dict[str, object] = {
        "model": args.model,
        "dataset": args.dataset,
        "checkpoint": str(ckpt_path),
        "screen_filter": args.screen_filter,
        "eps2d": effective_eps2d,
        "lod": args.lod,
        "focal_scale": args.focal_scale,
        "num_context_views": int(args.slice_ctx_views or args.num_context_views),
        "slice_ctx_views": args.slice_ctx_views,
        "num_scenes": len(scene_names),
        "scenes": scene_names,
        "results_by_filter": by_filter_out,
    }
    if len(filters) == 1:
        flt0 = filters[0]
        payload["scales"] = by_filter_out[flt0]["scales"]
        payload["per_scene_1x"] = by_filter_out[flt0]["per_scene_1x"]
        payload["markdown_table"] = by_filter_out[flt0]["markdown_table"]

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
    return payload


def _move_to_cuda(obj):
    if isinstance(obj, Tensor):
        return obj.cuda()
    if isinstance(obj, dict):
        return {k: _move_to_cuda(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_cuda(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_cuda(v) for v in obj)
    return obj


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Scale-Splat unified multi-scale evaluation harness.")
    p.add_argument("--model", type=str, default="volsplat", choices=["volsplat", "depthsplat"])
    p.add_argument("--dataset", type=str, default="re10k", choices=["re10k", "dl3dv"])
    p.add_argument("--volsplat_root", type=str, default="third_party/volsplat")
    p.add_argument("--depthsplat_root", type=str, default="third_party/depthsplat")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--dataset_root", type=str, required=True)
    p.add_argument(
        "--index_path",
        type=str,
        default="third_party/volsplat/assets/re10k_evaluation/evaluation_index_re10k.json",
    )
    p.add_argument("--num_context_views", type=int, default=6)
    p.add_argument(
        "--slice_ctx_views",
        type=int,
        default=None,
        help="Evenly subsample context views (e.g. 4-of-6) after loading the official 6v index.",
    )
    p.add_argument("--test_chunk_interval", type=int, default=10)
    p.add_argument("--scales", type=str, default="0.25,0.5,1,2,4")
    p.add_argument("--focal_scale", type=float, default=1.0)
    p.add_argument("--screen_filter", type=str, default="dilation", choices=["dilation", "mip", "both"])
    p.add_argument(
        "--lod",
        type=str,
        default="all",
        choices=["all", "distance", "distance_tuned", "footprint"],
    )
    p.add_argument("--eps2d", type=float, default=None, help="Override 2D filter variance (default: inherit from ckpt filter_spec or 0.3)")
    p.add_argument("--max_scenes", type=int, default=None)
    p.add_argument("--seed", type=int, default=111123)
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--save_grid", type=str, default=None)
    p.add_argument("--grid_scene", type=str, default=None)
    p.add_argument(
        "--supersample_control",
        action="store_true",
        help="Also evaluate supersample+downsample control (render 1x -> area-downsample to <1x) with render cost.",
    )
    p.add_argument(
        "--upsample_control",
        action="store_true",
        help="Also evaluate 1x render + bicubic upsample control to >1x scales (e.g. DL3DV real 2x HR).",
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
