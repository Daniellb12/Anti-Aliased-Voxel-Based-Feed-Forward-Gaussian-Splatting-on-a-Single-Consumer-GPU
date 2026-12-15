"""Phase 3 & 4: Render-time LOD level selection (footprint rule + soft blending, plus distance rule).

Implements partition-of-unity soft blending across adjacent octree levels with exact
leaf preservation:
- For any target camera `(c2w, K_norm, H_tgt, W_tgt)` and Gaussian at `mean`:
    footprint_tgt = z_cam / f_tgt
    l_star = log2(v_0 / footprint_tgt)
- Non-leaf voxel at level `l` (has active children in `l+1`):
    w = 1.0                                    if l == 0 and l_star <= 0
    w = clamp(1.0 - |l_clamped - l| / bw, 0, 1)  otherwise
- Leaf voxel at level `l` (no active children in `l+1`):
    w = 1.0                                    if l_clamped >= l
    w = clamp(1.0 - (l - l_clamped) / bw, 0, 1)  if l_clamped < l
Every root-to-leaf branch sums to 1.0, leaves never vanish at fine scales, and fine levels
with `w <= eps` are culled before rasterization.
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple

import torch
from torch import Tensor


@torch.no_grad()
def compute_target_footprint(
    means: Tensor,            # [N, 3]
    extrinsics_c2w: Tensor,   # [4, 4] single target view
    intrinsics_norm: Tensor,  # [3, 3] single target view
    image_hw: Tuple[int, int],
    near_eps: float = 1e-2,
) -> Tuple[Tensor, Tensor]:
    """Return `(footprint [N], z_cam [N])` for a single target camera."""
    h_t, w_t = image_hw
    rot = extrinsics_c2w[:3, :3]  # [3, 3]
    pos = extrinsics_c2w[:3, 3]   # [3]
    rel = means.detach() - pos.unsqueeze(0)  # [N, 3]
    # Depth along camera +z axis: z = rel @ rot[:, 2]
    z_cam = (rel * rot[:, 2].unsqueeze(0)).sum(dim=-1)
    # Use Euclidean distance fallback for points behind camera so weight stays finite
    dist = rel.norm(dim=-1).clamp(min=near_eps)
    d_eff = torch.where(z_cam > near_eps, z_cam, dist).clamp(min=near_eps)

    fx = intrinsics_norm[0, 0] * float(w_t)
    fy = intrinsics_norm[1, 1] * float(h_t)
    f_eff = (0.5 * (fx + fy)).clamp(min=1.0)
    footprint = d_eff / f_eff
    return footprint, d_eff


@torch.no_grad()
def compute_lod_weights_for_view(
    per_level_means: List[Tensor],         # List of [N_l, 3]
    per_level_has_children: List[Tensor],  # List of [N_l] bool
    voxel_sizes: Tuple[float, ...],
    extrinsics_c2w: Tensor,                # [4, 4]
    intrinsics_norm: Tensor,               # [3, 3]
    image_hw: Tuple[int, int],
    rule: Literal["footprint", "distance", "all"] = "footprint",
    soft: bool = True,
    blend_width: float = 1.0,
    dist_ref_focal: float = 200.0,         # Reference focal length for distance-only rule (Octree-GS / VoLoDSplat)
    level_bias: float = 0.0,               # Optional shift in l_star (for re-tuning distance rule in 4.5)
    level_centers: Optional[List[Optional[Tensor]]] = None,  # Per-level per-Gaussian centers in l-space (or None)
) -> List[Tensor]:
    """Compute per-level LOD opacity multipliers `w_l ∈ [0, 1]` for one target view."""
    num_levels = len(per_level_means)
    if rule == "all":
        return [torch.ones((m.shape[0],), device=m.device, dtype=m.dtype) for m in per_level_means]

    v0 = float(voxel_sizes[0])
    max_l = float(num_levels - 1)
    bw = max(float(blend_width), 1e-4)
    weights: List[Tensor] = []

    for li in range(num_levels):
        means_l = per_level_means[li]
        has_ch = per_level_has_children[li]
        if means_l.shape[0] == 0:
            weights.append(torch.empty((0,), device=means_l.device, dtype=means_l.dtype))
            continue

        fp, d_eff = compute_target_footprint(means_l, extrinsics_c2w, intrinsics_norm, image_hw)
        if rule == "footprint":
            l_star = torch.log2(v0 / fp.clamp(min=1e-8)) + float(level_bias)
        elif rule == "distance":
            # Distance-only rule (ignores target resolution & focal length; uses fixed ref focal)
            fp_dist = d_eff / float(dist_ref_focal)
            l_star = torch.log2(v0 / fp_dist.clamp(min=1e-8)) + float(level_bias)
        else:
            raise ValueError(f"Unknown LOD rule: {rule}")

        override = None if level_centers is None else level_centers[li]
        if override is None:
            # Standard octree: level li has size v0 * 2^-li, so its center in l-space is li
            center = torch.full_like(l_star, float(li))
            l_clamped = l_star.clamp(0.0, max_l)
        else:
            # Per-Gaussian center (native-anchored level): center = log2(v0 / eff_size), eff_size = 2/nu_hat.
            # No upper clamp: the native level's center is intrinsic to each Gaussian, not to the level index.
            center = override.to(l_star.dtype)
            l_clamped = l_star.clamp(min=0.0)

        if soft:
            # Non-leaf tent weight centered at this level's center
            w_nonleaf = (1.0 - (l_clamped - center).abs() / bw).clamp(0.0, 1.0)
            if override is None and li == 0:
                w_nonleaf = torch.where(l_clamped <= 0.0, torch.ones_like(w_nonleaf), w_nonleaf)
            # Leaf weight: stays 1.0 whenever l_clamped >= center
            w_leaf = torch.where(
                l_clamped >= center,
                torch.ones_like(w_nonleaf),
                (1.0 - (center - l_clamped) / bw).clamp(0.0, 1.0),
            )
            w = torch.where(has_ch, w_nonleaf, w_leaf)
        else:
            # Hard selection: nearest integer level (leaves stay active for all finer targets)
            l_int = torch.round(l_clamped)
            c_int = torch.round(center)
            w_nonleaf = (l_int == c_int).to(means_l.dtype)
            w_leaf = (l_int >= c_int).to(means_l.dtype)
            w = torch.where(has_ch, w_nonleaf, w_leaf)

        weights.append(w)

    return weights


@torch.no_grad()
def compute_native_anchored_weights_for_view(
    per_level_means: List[Tensor],
    per_level_parent_idx: List[Optional[Tensor]],
    native_parent_level: Tensor,            # [N_nat] int64 coarse parent level in [0, L-2]
    native_parent_voxel_size: Tensor,       # [N_nat] float32 voxel size of coarse parent
    native_nu_hat: Tensor,                  # [N_nat] float32 context sampling frequency
    voxel_sizes: Tuple[float, ...],
    extrinsics_c2w: Tensor,                 # [4, 4]
    intrinsics_norm: Tensor,                # [3, 3]
    image_hw: Tuple[int, int],
    rule: Literal["footprint", "distance", "all"] = "footprint",
    soft: bool = True,
    blend_width: float = 1.0,
    dist_ref_focal: float = 200.0,
    level_bias: float = 0.0,
) -> List[Tensor]:
    """Bottom-up partition-consistent LOD weights for a native-anchored pyramid.

    1. Native leaf i stays at w_nat = 1.0 until target footprint exceeds
         T_i = max(2 / nu_hat_i, v_parent_i),
       then fades linearly in log2-footprint over `blend_width` octaves (default 1.0).
    2. Each coarse parent p receives weight = 1 - mean(weight of its native children)
       (and for 3+ levels, hands off recursively to coarser parents above it).
    Every parent's weight + mean weight of its children equals 1.0, and all weights stay in [0, 1].
    """
    num_levels = len(per_level_means)
    if rule == "all":
        return [torch.ones((m.shape[0],), device=m.device, dtype=m.dtype) for m in per_level_means]

    bw = max(float(blend_width), 1e-4)
    nat_means = per_level_means[-1]
    device, dtype = nat_means.device, nat_means.dtype
    fp_nat, d_nat = compute_target_footprint(nat_means, extrinsics_c2w, intrinsics_norm, image_hw)
    if rule == "distance":
        fp_nat = d_nat / float(dist_ref_focal)
    if level_bias != 0.0:
        # Positive level_bias -> finer (smaller effective footprint); negative -> coarser
        fp_nat = fp_nat * (2.0 ** (-float(level_bias)))

    thresh = torch.maximum(2.0 / native_nu_hat.clamp(min=1e-8), native_parent_voxel_size.to(dtype))
    if soft:
        log_ratio = torch.log2(fp_nat.clamp(min=1e-8) / thresh.clamp(min=1e-8))
        w_nat = (1.0 - log_ratio / bw).clamp(0.0, 1.0)
    else:
        w_nat = (fp_nat <= thresh).to(dtype)

    weights: List[Tensor] = [
        torch.zeros((m.shape[0],), device=device, dtype=dtype) for m in per_level_means
    ]
    weights[-1] = w_nat

    # Accumulate direct native child coverage onto each coarse parent (level ci, idx p)
    nat_pidx = per_level_parent_idx[-1]
    assert nat_pidx is not None
    child_sum: List[Tensor] = [torch.zeros((m.shape[0],), device=device, dtype=dtype) for m in per_level_means[:-1]]
    child_cnt: List[Tensor] = [torch.zeros((m.shape[0],), device=device, dtype=dtype) for m in per_level_means[:-1]]

    for ci in range(num_levels - 1):
        mask = native_parent_level == ci
        if mask.any():
            p_sel = nat_pidx[mask]
            child_sum[ci].scatter_add_(0, p_sel, w_nat[mask])
            child_cnt[ci].scatter_add_(0, p_sel, torch.ones_like(w_nat[mask]))

    # Walk bottom-up across coarse levels L-2 down to 0
    for ci in range(num_levels - 2, -1, -1):
        n_c = per_level_means[ci].shape[0]
        if n_c == 0:
            continue
        has_ch = child_cnt[ci] > 0
        mean_cov = torch.where(has_ch, child_sum[ci] / child_cnt[ci].clamp(min=1.0), torch.zeros_like(child_sum[ci]))
        residual = (1.0 - mean_cov).clamp(0.0, 1.0)

        if ci == 0:
            # Root coarse level absorbs all remaining residual coverage
            weights[ci] = residual
        else:
            # Intermediate coarse level fades out once target footprint exceeds parent voxel size v_{ci-1}
            fp_c, d_c = compute_target_footprint(per_level_means[ci], extrinsics_c2w, intrinsics_norm, image_hw)
            if rule == "distance":
                fp_c = d_c / float(dist_ref_focal)
            if level_bias != 0.0:
                fp_c = fp_c * (2.0 ** (-float(level_bias)))
            v_up = float(voxel_sizes[ci - 1])
            if soft:
                stay = (1.0 - torch.log2(fp_c.clamp(min=1e-8) / v_up) / bw).clamp(0.0, 1.0)
            else:
                stay = (fp_c <= v_up).to(dtype)
            w_c = residual * stay
            weights[ci] = w_c
            # Report total coverage (mean_cov + w_c) of level ci up to its parent in ci-1
            p_up = per_level_parent_idx[ci]
            if p_up is not None:
                tot_cov_c = (mean_cov + w_c).clamp(0.0, 1.0)
                child_sum[ci - 1].scatter_add_(0, p_up, tot_cov_c)
                child_cnt[ci - 1].scatter_add_(0, p_up, torch.ones_like(tot_cov_c))

    return weights


def gather_active_gaussians(
    per_level_gs: List[Dict[str, Tensor]],
    weights: List[Tensor],
    eps: float = 1e-4,
) -> Tuple[Dict[str, Tensor], List[int]]:
    """Gather all Gaussians with `w > eps` across levels, scaling opacities by `w`.

    Returns `(active_gs_dict, rendered_counts_per_level)`.
    All tensors in `active_gs_dict` have batch dim 1: `[1, N_active, ...]`.
    """
    means_list, scales_list, rots_list, ops_list, sh_list = [], [], [], [], []
    counts_per_level: List[int] = []

    for g_l, w_l in zip(per_level_gs, weights):
        if w_l.numel() == 0:
            counts_per_level.append(0)
            continue
        mask = w_l > eps
        cnt = int(mask.sum().item())
        counts_per_level.append(cnt)
        if cnt == 0:
            continue
        w_sel = w_l[mask]
        means_list.append(g_l["means"][mask])
        scales_list.append(g_l["scales"][mask])
        rots_list.append(g_l["rotations_xyzw"][mask])
        ops_list.append(g_l["opacities"][mask] * w_sel)
        sh_list.append(g_l["harmonics"][mask])

    if not means_list:
        # Degenerate fallback: take level 0 directly so rasterizer never gets 0 Gaussians
        g0 = per_level_gs[0]
        counts_per_level[0] = int(g0["means"].shape[0])
        return (
            {
                "means": g0["means"].unsqueeze(0),
                "scales": g0["scales"].unsqueeze(0),
                "rotations_xyzw": g0["rotations_xyzw"].unsqueeze(0),
                "opacities": g0["opacities"].unsqueeze(0),
                "harmonics": g0["harmonics"].unsqueeze(0),
            },
            counts_per_level,
        )

    return (
        {
            "means": torch.cat(means_list, dim=0).unsqueeze(0),
            "scales": torch.cat(scales_list, dim=0).unsqueeze(0),
            "rotations_xyzw": torch.cat(rots_list, dim=0).unsqueeze(0),
            "opacities": torch.cat(ops_list, dim=0).unsqueeze(0),
            "harmonics": torch.cat(sh_list, dim=0).unsqueeze(0),
        },
        counts_per_level,
    )
