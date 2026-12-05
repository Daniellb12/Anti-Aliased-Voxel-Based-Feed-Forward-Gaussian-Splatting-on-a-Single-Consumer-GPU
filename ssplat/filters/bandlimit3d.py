"""Tasks 2.2 & 2.3: AA-Splat-style 3D band-limit smoothing filter and optional opacity balancing.

Follows Plan 3 (Tasks 2.2-2.4) and AA-Splat Eq. 10:
- Computes per-Gaussian maximum sampling frequency across context views:
      nu_hat_k = max_{i : visible_i(k)} (f_i / d_{ik})
  with stop-gradient through `nu_hat`.
- Scale-invariant under global scene rescaling (p -> lambda*p, t -> lambda*t, voxel_size -> lambda*voxel_size):
      nu_hat -> nu_hat / lambda  ==>  sigma_s / nu_hat -> lambda * (sigma_s / nu_hat).
- Zero-view fallback: any Gaussian visible in zero context views receives the voxel-size / parent
  fallback bound (never NaN or Inf).
- Regularizes predicted residual scales before rendering:
      s_reg = sqrt(s^2 + (sigma_s / nu_hat)^2)
- Optional AA-Splat-style opacity balancing (Task 2.3):
      opacity clamp at `opacity_cap` (default 0.6) + 3D determinant alpha normalization
      floored by `tau_alpha` (0.1 train / 0.001 test).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor


@dataclass
class BandLimit3DConfig:
    sigma_s: float = 0.2
    opacity_balancing: bool = False
    opacity_cap: float = 0.6
    tau_alpha_train: float = 0.1
    tau_alpha_test: float = 0.001
    near_eps: float = 1e-4


@torch.no_grad()
def compute_sampling_frequency(
    means: Tensor,  # [B, N, 3]
    ctx_extrinsics_c2w: Tensor,  # [B, V, 4, 4]
    ctx_intrinsics_norm: Tensor,  # [B, V, 3, 3]
    ctx_image_hw: Tuple[int, int],
    sigma_s: float = 0.2,
    fallback_voxel_size: Optional[float | Tensor] = None,
    near_eps: float = 1e-4,
) -> Tuple[Tensor, Tensor]:
    """Compute per-Gaussian max sampling rate `nu_hat` [B, N] and `visible_count` [B, N].

    Stop-gradient is enforced via `@torch.no_grad()` and `.detach()`.
    """
    means_d = means.detach()
    c2w_d = ctx_extrinsics_c2w.detach()
    k_norm_d = ctx_intrinsics_norm.detach()

    b, n, _ = means_d.shape
    v = c2w_d.shape[1]
    h_ctx, w_ctx = ctx_image_hw
    device = means_d.device
    dtype = means_d.dtype

    # World-to-camera transformation for all context views:
    # p_cam = R^T (p_world - t)
    rot_c2w = c2w_d[:, :, :3, :3]  # [B, V, 3, 3]
    pos_c2w = c2w_d[:, :, :3, 3]  # [B, V, 3]

    # rel: [B, V, N, 3]
    rel = means_d.unsqueeze(1) - pos_c2w.unsqueeze(2)
    # p_cam[..., j] = sum_k rel[..., k] * rot_c2w[..., k, j]
    p_cam = torch.einsum("bvnk,bvkj->bvnj", rel, rot_c2w)

    x_c = p_cam[..., 0]
    y_c = p_cam[..., 1]
    z_c = p_cam[..., 2]

    fx = (k_norm_d[:, :, 0, 0] * float(w_ctx)).unsqueeze(-1)  # [B, V, 1]
    fy = (k_norm_d[:, :, 1, 1] * float(h_ctx)).unsqueeze(-1)
    cx = (k_norm_d[:, :, 0, 2] * float(w_ctx)).unsqueeze(-1)
    cy = (k_norm_d[:, :, 1, 2] * float(h_ctx)).unsqueeze(-1)
    f_eff = 0.5 * (fx + fy)

    z_safe = z_c.clamp(min=near_eps)
    u = fx * (x_c / z_safe) + cx
    v_pix = fy * (y_c / z_safe) + cy

    vis = (z_c > near_eps) & (u >= 0.0) & (u <= float(w_ctx)) & (v_pix >= 0.0) & (v_pix <= float(h_ctx))
    nu_per_view = torch.where(vis, f_eff / z_safe, torch.zeros_like(z_safe))

    nu_max = nu_per_view.max(dim=1).values  # [B, N]
    vis_count = vis.sum(dim=1)  # [B, N] int64
    any_vis = vis_count > 0

    # Zero-view fallback (never NaN/Inf, strictly positive, scale-equivariant when fallback_voxel_size scales with scene)
    if (~any_vis).any():
        if fallback_voxel_size is not None:
            if isinstance(fallback_voxel_size, Tensor):
                fb_size = fallback_voxel_size.to(device=device, dtype=dtype).clamp(min=1e-8)
            else:
                fb_size = torch.full((b, n), max(float(fallback_voxel_size), 1e-8), device=device, dtype=dtype)
            nu_fb = float(sigma_s) / fb_size
        else:
            # Scale-equivariant geometric fallback: use median visible nu per batch,
            # or f_eff / median camera-to-point distance if zero points are visible at all.
            nu_fb = torch.empty((b, n), device=device, dtype=dtype)
            for bi in range(b):
                if any_vis[bi].any():
                    med_nu = nu_max[bi][any_vis[bi]].median()
                else:
                    dists = rel[bi].norm(dim=-1).clamp(min=near_eps)  # [V, N]
                    med_nu = (f_eff[bi] / dists).median()
                nu_fb[bi] = med_nu.clamp(min=1e-8)
        nu_max = torch.where(any_vis, nu_max, nu_fb)

    nu_max = torch.nan_to_num(nu_max, nan=1.0, posinf=1e6, neginf=1e-6).clamp(min=1e-8)
    return nu_max.detach(), vis_count.detach()


def apply_bandlimit_3d(
    means: Tensor,  # [B, N, 3]
    scales: Tensor,  # [B, N, 3] pre-filter predicted scales
    opacities: Tensor,  # [B, N]
    ctx_extrinsics_c2w: Tensor,  # [B, V, 4, 4]
    ctx_intrinsics_norm: Tensor,  # [B, V, 3, 3]
    ctx_image_hw: Tuple[int, int],
    cfg: BandLimit3DConfig,
    fallback_voxel_size: Optional[float | Tensor] = None,
    training: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Apply 3D Nyquist band-limit smoothing filter and optional AA-Splat opacity balancing.

    Returns:
        s_reg: [B, N, 3] band-limited scales
        op_out: [B, N] (balanced if cfg.opacity_balancing else unchanged)
        nu_hat: [B, N] detached per-Gaussian max sampling frequency
    """
    nu_hat, _ = compute_sampling_frequency(
        means=means,
        ctx_extrinsics_c2w=ctx_extrinsics_c2w,
        ctx_intrinsics_norm=ctx_intrinsics_norm,
        ctx_image_hw=ctx_image_hw,
        sigma_s=cfg.sigma_s,
        fallback_voxel_size=fallback_voxel_size,
        near_eps=cfg.near_eps,
    )

    filter_std = (float(cfg.sigma_s) / nu_hat).unsqueeze(-1)  # [B, N, 1], detached
    s_reg = torch.sqrt(scales.pow(2) + filter_std.pow(2))

    op_out = opacities
    if cfg.opacity_balancing:
        # AA-Splat opacity balancing: clamp opacity at 0.6 + 3D determinant alpha normalization
        # with floor tau_alpha (0.1 train / 0.001 test) to prevent gradient vanishing.
        op_capped = opacities.clamp(max=float(cfg.opacity_cap))
        # sqrt(det(Sigma) / det(Sigma_reg)) = prod_j (s_j / s_reg_j)
        ratio = (scales / s_reg.clamp(min=1e-8)).prod(dim=-1).clamp(0.0, 1.0)
        tau = float(cfg.tau_alpha_train if training else cfg.tau_alpha_test)
        factor = ratio.clamp(min=tau)
        op_out = op_capped * factor

    return s_reg, op_out, nu_hat
