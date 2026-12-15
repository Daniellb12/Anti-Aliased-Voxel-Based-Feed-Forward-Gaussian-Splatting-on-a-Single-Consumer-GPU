"""Phase 3: Nyquist-bounded multi-level sparse voxel octree construction.

Builds a nested sparse voxel octree from lifted 2D depth + feature maps across a
footprint-spanning voxel-size ladder (default: {0.064, 0.032, 0.016, 0.008, 0.004}).
Uses `floor(p / v_l)` quantization so every child coordinate `(x, y, z)` maps cleanly
to its exact parent coordinate `(x >> 1, y >> 1, z >> 1)` at level `l - 1`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import torch
from einops import rearrange, repeat
from torch import Tensor

from ssplat.filters.bandlimit3d import compute_sampling_frequency


@dataclass
class OctreeConfig:
    voxel_sizes: Tuple[float, ...] = (0.064, 0.032, 0.016, 0.008, 0.004)
    nyquist_k: float = 1.0
    gate_mode: Literal["gated", "nyquist_only", "score_only", "all"] = "gated"
    score_threshold: float = 0.2
    # Cap total voxels across all levels (~VolSplat's V*H*W when set to 0 -> auto = V*H*W)
    max_total_voxels_mult: float = 1.0  # <= 1.0 * (V * H * W)
    # Per-level scale floor coefficient: s_floor = max(sigma_s/nu_hat, scale_floor_c * v_l)
    scale_floor_c: float = 0.05
    # Offset range multiplier relative to voxel size (VolSplat uses 3.0 -> +/-1.5*v_l)
    offset_mult: float = 3.0
    # Soft blending transition width in log2(footprint) units
    blend_width: float = 1.0
    # Pilot 2b: add zero-init learned residual to SH DC band instead of hard replacing it
    sh_dc_residual: bool = False
    # Pilot 2c: coarse pyramid + native 0.001 pixel-aligned level (cap applies only to native level)
    native_anchored: bool = False
    # Optional level_bias applied during training & eval cut selection (negative = coarser, positive = finer)
    level_bias: float = 0.0


@dataclass
class OctreeLevelData:
    level: int
    voxel_size: float
    coords_me: Tensor          # [N_l, 4] int32 (batch_idx, ix, iy, iz)
    centers: Tensor            # [N_l, 3] float32 mean 3D world position
    features: Tensor           # [N_l, C] float32 mean lifted features (requires_grad)
    colors: Tensor             # [N_l, 3] float32 mean RGB color
    counts: Tensor             # [N_l] int64 pixel count in voxel
    nu_hat: Tensor             # [N_l] float32 max context sampling frequency
    rgb_var: Tensor            # [N_l] float32 in-voxel RGB variance (complexity supervision target)
    parent_idx: Optional[Tensor]  # [N_l] int64 index into level l-1 (or parent_level for native_anchored)
    has_children: Tensor       # [N_l] bool whether this voxel has >=1 active child in level l+1
    parent_level: Optional[Tensor] = None       # [N_l] int64 coarse parent level (native_anchored)
    parent_voxel_size: Optional[Tensor] = None  # [N_l] float32 coarse parent voxel size (native_anchored)


def _pack_coords_4d(coords_4d: Tensor) -> Tensor:
    """Pack [N, 4] int64 (b, x, y, z) into collision-free int64 keys for fast parent lookup.

    Offsets signed coords by +2^19 (supports grid indices in [-524288, 524287], plenty for RE10K).
    """
    bias = 1 << 19
    b = coords_4d[:, 0].to(torch.int64)
    x = (coords_4d[:, 1].to(torch.int64) + bias).clamp(0, (1 << 20) - 1)
    y = (coords_4d[:, 2].to(torch.int64) + bias).clamp(0, (1 << 20) - 1)
    z = (coords_4d[:, 3].to(torch.int64) + bias).clamp(0, (1 << 20) - 1)
    return (b << 60) | (x << 40) | (y << 20) | z


def unproject_pixels_to_world(
    intrinsics: Tensor,  # [B, V, 3, 3] normalized
    extrinsics: Tensor,  # [B, V, 4, 4] c2w
    depth: Tensor,       # [B, V, H, W]
) -> Tensor:
    """Unproject all context pixels to 3D world coordinates [B*V*H*W, 3].

    Matches VolSplat's `get_world_rays` + `sample_image_grid` convention exactly.
    """
    device = depth.device
    dtype = depth.dtype
    b, v, h, w = depth.shape

    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h)
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    # Homogenous normalized image coords [H, W, 3] -> [1, 1, H*W, 3]
    uv1 = torch.stack([grid_x, grid_y, ones], dim=-1).reshape(1, 1, h * w, 3)

    # K^{-1} @ uv1
    k_inv = torch.linalg.inv(intrinsics.float()).to(dtype)  # [B, V, 3, 3]
    dirs_cam = torch.einsum("bvij,bvnj->bvni", k_inv, uv1.expand(b, v, -1, -1))
    # Rotate to world: R_c2w @ dirs_cam
    rot_c2w = extrinsics[:, :, :3, :3]  # [B, V, 3, 3]
    pos_c2w = extrinsics[:, :, :3, 3]   # [B, V, 3]
    dirs_world = torch.einsum("bvij,bvnj->bvni", rot_c2w, dirs_cam)
    depths_flat = depth.reshape(b, v, h * w, 1)
    world_pts = pos_c2w.unsqueeze(2) + dirs_world * depths_flat
    return world_pts.reshape(-1, 3)


def build_nyquist_octree(
    all_points: Tensor,         # [M, 3] world points (detached or differentiable)
    feats_flat: Tensor,         # [M, C] lifted 2D features (differentiable!)
    images_flat: Tensor,        # [M, 3] RGB colors in [0, 1]
    batch_indices: Tensor,      # [M, 1] int64 batch ids
    ctx_extrinsics_c2w: Tensor, # [B, V, 4, 4]
    ctx_intrinsics_norm: Tensor,# [B, V, 3, 3]
    ctx_image_hw: Tuple[int, int],
    cfg: OctreeConfig,
    score_fn=None,              # Optional callable(features [N, C], level: int) -> scores [N] in (0, 1)
    sigma_s: float = 0.2,
    override_cap: Optional[int] = None,
) -> Tuple[List[OctreeLevelData], Dict[str, object]]:
    """Build nested multi-level octree with Nyquist + optional learned complexity gating.

    Guarantees:
    - Exact parent-child nesting (`child_coord // 2 == parent_coord`).
    - Level 0 covers 100% of input points (no holes).
    - Total voxels across all levels <= `max_total_voxels` (VolSplat cap).
    """
    device = all_points.device
    b, v = ctx_extrinsics_c2w.shape[:2]
    h, w = ctx_image_hw
    c = feats_flat.shape[1]
    num_levels = len(cfg.voxel_sizes)

    # Sanity: voxel sizes should be strictly halving (except final native 0.001 anchor when native_anchored=True)
    check_until = num_levels - 1 if cfg.native_anchored else num_levels
    for i in range(1, check_until):
        ratio = cfg.voxel_sizes[i - 1] / cfg.voxel_sizes[i]
        if abs(ratio - 2.0) > 1e-4:
            raise ValueError(f"Octree voxel_sizes must halve at each level, got {cfg.voxel_sizes}")

    max_total_voxels = (
        int(override_cap)
        if override_cap is not None
        else int(round(cfg.max_total_voxels_mult * b * v * h * w))
    )

    levels: List[OctreeLevelData] = []
    # Active points remaining to be subdivided into the next finer level
    cur_pts = all_points
    cur_feats = feats_flat
    cur_imgs = images_flat
    cur_bidx = batch_indices

    stats: Dict[str, object] = {
        "voxel_sizes": list(cfg.voxel_sizes),
        "nyquist_k": cfg.nyquist_k,
        "gate_mode": cfg.gate_mode,
        "max_total_voxels": max_total_voxels,
        "counts_per_level": [],
        "nyquist_pass_frac_per_level": [],
    }

    # Pass 1: build all gated levels top-down without starving fine levels
    raw_levels: List[Dict[str, object]] = []
    for li, vres in enumerate(cfg.voxel_sizes):
        is_native_anchor = cfg.native_anchored and (li == num_levels - 1)
        if is_native_anchor:
            # Native anchor uses ALL input points (pixel-aligned 0.001 grid)
            pts_in, feats_in, imgs_in, bidx_in = all_points, feats_flat, images_flat, batch_indices
        else:
            pts_in, feats_in, imgs_in, bidx_in = cur_pts, cur_feats, cur_imgs, cur_bidx
        if pts_in.shape[0] == 0:
            break

        with torch.no_grad():
            q_coords = torch.floor(pts_in / float(vres)).to(torch.int64)
            combined = torch.cat([bidx_in, q_coords], dim=1)  # [M_cur, 4]
            unique_coords, inv_idx, counts = torch.unique(
                combined, dim=0, return_inverse=True, return_counts=True
            )

        num_v = int(unique_coords.shape[0])

        # Aggregate centers, colors, RGB variance (no grad), and features (WITH grad!)
        counts_f = counts.to(feats_in.dtype).unsqueeze(1)
        agg_feats = torch.zeros((num_v, c), device=device, dtype=feats_in.dtype)
        agg_feats.scatter_add_(0, inv_idx.unsqueeze(1).expand(-1, c), feats_in)
        agg_feats = agg_feats / counts_f

        with torch.no_grad():
            agg_pts = torch.zeros((num_v, 3), device=device, dtype=pts_in.dtype)
            agg_pts.scatter_add_(0, inv_idx.unsqueeze(1).expand(-1, 3), pts_in)
            agg_pts = agg_pts / counts.to(pts_in.dtype).unsqueeze(1)

            agg_cols = torch.zeros((num_v, 3), device=device, dtype=imgs_in.dtype)
            agg_cols.scatter_add_(0, inv_idx.unsqueeze(1).expand(-1, 3), imgs_in)
            agg_cols = agg_cols / counts.to(imgs_in.dtype).unsqueeze(1)

            diff_sq = (imgs_in - agg_cols[inv_idx]).pow(2).mean(dim=-1)
            rgb_var = torch.zeros((num_v,), device=device, dtype=imgs_in.dtype)
            rgb_var.scatter_add_(0, inv_idx, diff_sq)
            rgb_var = rgb_var / counts.to(imgs_in.dtype).clamp(min=1.0)

            nu_list = []
            for bi in range(b):
                bmask = unique_coords[:, 0] == bi
                if not bmask.any():
                    continue
                nu_b, _ = compute_sampling_frequency(
                    means=agg_pts[bmask].unsqueeze(0),
                    ctx_extrinsics_c2w=ctx_extrinsics_c2w[bi : bi + 1],
                    ctx_intrinsics_norm=ctx_intrinsics_norm[bi : bi + 1],
                    ctx_image_hw=ctx_image_hw,
                    sigma_s=sigma_s,
                    fallback_voxel_size=vres,
                )
                nu_list.append((bmask, nu_b.squeeze(0)))
            nu_hat = torch.empty((num_v,), device=device, dtype=agg_pts.dtype)
            for bmask, nu_b in nu_list:
                nu_hat[bmask] = nu_b

            footprint = 1.0 / nu_hat.clamp(min=1e-8)
            nyquist_ok = (float(vres) >= float(cfg.nyquist_k) * footprint)
            nyq_pass_frac = float(nyquist_ok.float().mean().item())

        keep_voxel_mask = torch.ones((num_v,), device=device, dtype=torch.bool)
        priority = rgb_var + 0.1 * (nu_hat * float(vres)).clamp(max=4.0)
        if li >= 1 and not is_native_anchor:
            if cfg.gate_mode in ("gated", "nyquist_only"):
                keep_voxel_mask = keep_voxel_mask & nyquist_ok
            if score_fn is not None and cfg.gate_mode in ("gated", "score_only"):
                with torch.no_grad():
                    scores_v = score_fn(agg_feats.detach(), li).squeeze(-1)
                priority = scores_v
                if cfg.gate_mode == "score_only":
                    keep_voxel_mask = keep_voxel_mask & (scores_v >= float(cfg.score_threshold))

        # In native_anchored mode, cap applies ONLY to the native level
        if is_native_anchor and num_v > max_total_voxels:
            with torch.no_grad():
                top_idx = torch.topk(priority, k=max_total_voxels, sorted=False).indices
                keep_voxel_mask = torch.zeros((num_v,), device=device, dtype=torch.bool)
                keep_voxel_mask[top_idx] = True

        n_kept = int(keep_voxel_mask.sum().item())
        if n_kept == 0:
            stats["nyquist_pass_frac_per_level"].append(round(nyq_pass_frac, 4))
            break

        if n_kept < num_v:
            unique_coords = unique_coords[keep_voxel_mask]
            agg_pts = agg_pts[keep_voxel_mask]
            agg_feats = agg_feats[keep_voxel_mask]
            agg_cols = agg_cols[keep_voxel_mask]
            counts = counts[keep_voxel_mask]
            nu_hat = nu_hat[keep_voxel_mask]
            rgb_var = rgb_var[keep_voxel_mask]
            priority = priority[keep_voxel_mask]

        raw_levels.append(
            {
                "level": li,
                "voxel_size": float(vres),
                "unique_coords": unique_coords,
                "agg_pts": agg_pts,
                "agg_feats": agg_feats,
                "agg_cols": agg_cols,
                "counts": counts,
                "nu_hat": nu_hat,
                "rgb_var": rgb_var,
                "priority": priority,
            }
        )
        stats["nyquist_pass_frac_per_level"].append(round(nyq_pass_frac, 4))

        if li + 1 < num_levels and not (cfg.native_anchored and (li + 1 == num_levels - 1)):
            with torch.no_grad():
                pt_keep = keep_voxel_mask[inv_idx]
                cur_pts = pts_in[pt_keep]
                cur_feats = feats_in[pt_keep]
                cur_imgs = imgs_in[pt_keep]
                cur_bidx = bidx_in[pt_keep]

    # Pass 2: proportional cap across levels >= 1 (skipped in native_anchored mode where coarse levels are extra budget)
    total_raw = sum(int(rl["unique_coords"].shape[0]) for rl in raw_levels)
    if (not cfg.native_anchored) and total_raw > max_total_voxels and len(raw_levels) > 1:
        n0 = int(raw_levels[0]["unique_coords"].shape[0])
        fine_total = max(total_raw - n0, 1)
        fine_budget = max(0, max_total_voxels - n0)
        keep_frac = min(1.0, float(fine_budget) / float(fine_total))

        # Select top-priority voxels at each level >= 1, then enforce parent nesting top-down
        for li in range(1, len(raw_levels)):
            rl = raw_levels[li]
            n_l = int(rl["unique_coords"].shape[0])
            # Filter to children whose parent survived in raw_levels[li - 1]
            with torch.no_grad():
                p_coords_prev = raw_levels[li - 1]["unique_coords"]
                p_keys_sorted, _ = torch.sort(_pack_coords_4d(p_coords_prev))
                cand_pcoords = torch.cat(
                    [rl["unique_coords"][:, :1], torch.div(rl["unique_coords"][:, 1:], 2, rounding_mode="floor")],
                    dim=1,
                )
                cand_pkeys = _pack_coords_4d(cand_pcoords)
                pos = torch.searchsorted(p_keys_sorted, cand_pkeys).clamp(max=max(p_keys_sorted.shape[0] - 1, 0))
                valid_parent = (p_keys_sorted.shape[0] > 0) and (p_keys_sorted[pos] == cand_pkeys)
                if isinstance(valid_parent, bool):
                    valid_parent = torch.zeros((n_l,), device=device, dtype=torch.bool)

                n_valid = int(valid_parent.sum().item())
                target_k = min(n_valid, int(round(n_l * keep_frac)))
                if target_k < n_l:
                    if target_k == 0:
                        sel_mask = torch.zeros((n_l,), device=device, dtype=torch.bool)
                    else:
                        valid_idx = torch.nonzero(valid_parent, as_tuple=False).squeeze(1)
                        top_local = torch.topk(rl["priority"][valid_idx], k=target_k, sorted=False).indices
                        sel_mask = torch.zeros((n_l,), device=device, dtype=torch.bool)
                        sel_mask[valid_idx[top_local]] = True
                    for key in ("unique_coords", "agg_pts", "agg_feats", "agg_cols", "counts", "nu_hat", "rgb_var", "priority"):
                        rl[key] = rl[key][sel_mask]

        # Drop any trailing empty levels
        raw_levels = [rl for rl in raw_levels if rl["unique_coords"].shape[0] > 0]

    # Pass 3: link parent_idx & has_children cleanly across final levels
    prev_keys_sorted: Optional[Tensor] = None
    prev_sort_order: Optional[Tensor] = None
    level_keys_sorted: List[Tensor] = []
    level_sort_orders: List[Tensor] = []
    total_voxels_so_far = 0
    for li, rl in enumerate(raw_levels):
        unique_coords = rl["unique_coords"]
        n_final = int(unique_coords.shape[0])
        parent_idx: Optional[Tensor] = None
        parent_level: Optional[Tensor] = None
        parent_voxel_size: Optional[Tensor] = None
        if li >= 1 and prev_keys_sorted is not None and prev_sort_order is not None:
            if cfg.native_anchored and li == len(raw_levels) - 1:
                # Map every native voxel to its deepest surviving coarse ancestor (c = li-1 down to 0)
                with torch.no_grad():
                    v_nat = float(rl["voxel_size"])
                    parent_idx = torch.full((n_final,), -1, device=device, dtype=torch.long)
                    parent_level = torch.full((n_final,), -1, device=device, dtype=torch.long)
                    parent_voxel_size = torch.zeros((n_final,), device=device, dtype=torch.float32)
                    unmatched = torch.ones((n_final,), device=device, dtype=torch.bool)
                    for ci in range(li - 1, -1, -1):
                        if not unmatched.any():
                            break
                        v_c = float(raw_levels[ci]["voxel_size"])
                        ratio = max(1, int(round(v_c / v_nat)))
                        u_idx = torch.nonzero(unmatched, as_tuple=False).squeeze(1)
                        cand_xyz = torch.div(unique_coords[u_idx, 1:], ratio, rounding_mode="floor")
                        cand_coords = torch.cat([unique_coords[u_idx, :1], cand_xyz], dim=1)
                        ckeys = _pack_coords_4d(cand_coords)
                        ks = level_keys_sorted[ci]
                        so = level_sort_orders[ci]
                        pos = torch.searchsorted(ks, ckeys).clamp(max=max(ks.shape[0] - 1, 0))
                        found = (ks.shape[0] > 0) & (ks[pos] == ckeys)
                        if found.any():
                            matched_u = u_idx[found]
                            matched_p = so[pos[found]]
                            parent_idx[matched_u] = matched_p
                            parent_level[matched_u] = ci
                            parent_voxel_size[matched_u] = v_c
                            levels[ci].has_children[matched_p] = True
                            unmatched[matched_u] = False
                    # Fallback for any rare numeric-boundary miss: attach to nearest level-0 voxel via floor(pts/v_0)
                    if unmatched.any():
                        v0 = float(raw_levels[0]["voxel_size"])
                        u_idx = torch.nonzero(unmatched, as_tuple=False).squeeze(1)
                        c0_xyz = torch.floor(rl["agg_pts"][u_idx] / v0).to(torch.int64)
                        c0 = torch.cat([unique_coords[u_idx, :1].to(torch.int64), c0_xyz], dim=1)
                        ckeys = _pack_coords_4d(c0)
                        ks, so = level_keys_sorted[0], level_sort_orders[0]
                        pos = torch.searchsorted(ks, ckeys).clamp(max=max(ks.shape[0] - 1, 0))
                        parent_idx[u_idx] = so[pos]
                        parent_level[u_idx] = 0
                        parent_voxel_size[u_idx] = v0
                        levels[0].has_children[so[pos]] = True
            else:
                with torch.no_grad():
                    parent_coords = torch.cat(
                        [unique_coords[:, :1], torch.div(unique_coords[:, 1:], 2, rounding_mode="floor")],
                        dim=1,
                    )
                    pkeys = _pack_coords_4d(parent_coords)
                    pos = torch.searchsorted(prev_keys_sorted, pkeys).clamp(max=prev_keys_sorted.shape[0] - 1)
                    parent_idx = prev_sort_order[pos]
                    levels[li - 1].has_children[parent_idx] = True

        levels.append(
            OctreeLevelData(
                level=li,
                voxel_size=float(rl["voxel_size"]),
                coords_me=unique_coords.int(),
                centers=rl["agg_pts"],
                features=rl["agg_feats"],
                colors=rl["agg_cols"],
                counts=rl["counts"],
                nu_hat=rl["nu_hat"],
                rgb_var=rl["rgb_var"],
                parent_idx=parent_idx,
                has_children=torch.zeros((n_final,), device=device, dtype=torch.bool),
                parent_level=parent_level,
                parent_voxel_size=parent_voxel_size,
            )
        )
        total_voxels_so_far += n_final
        stats["counts_per_level"].append(n_final)
        with torch.no_grad():
            ks_cur, so_cur = torch.sort(_pack_coords_4d(unique_coords))
            prev_keys_sorted, prev_sort_order = ks_cur, so_cur
            level_keys_sorted.append(ks_cur)
            level_sort_orders.append(so_cur)

    # Pad stats if finer levels were empty
    while len(stats["counts_per_level"]) < num_levels:
        stats["counts_per_level"].append(0)
    while len(stats["nyquist_pass_frac_per_level"]) < num_levels:
        stats["nyquist_pass_frac_per_level"].append(0.0)
    stats["total_voxels"] = total_voxels_so_far
    return levels, stats
