"""Phase 3: ScaleOctreeVolSplatAdapter — wraps pretrained VolSplat with a Nyquist-bounded
multi-level sparse voxel octree and render-time footprint LOD selection.

Never modifies `third_party/volsplat/`. Reuses VolSplat's frozen bf16 2D frontend and
shares its trainable fp32 `spare_unet` + `gaussian_head` across all octree levels via
zero-initialized level embeddings and per-level scale bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import MinkowskiEngine as ME
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from ssplat.filters.mip2d import render_mip2d_batched
from ssplat.filters.volsplat_adapter import Phase2FilterSpec
from ssplat.hierarchy.lod import (
    compute_lod_weights_for_view,
    compute_native_anchored_weights_for_view,
    gather_active_gaussians,
)
from ssplat.hierarchy.octree import (
    OctreeConfig,
    OctreeLevelData,
    build_nyquist_octree,
    unproject_pixels_to_world,
)


def _rgb2sh(rgb: Tensor) -> Tensor:
    c0 = 0.28209479177387814
    return (rgb - 0.5) / c0


class SparseTensorInstanceNorm(nn.Module):
    """Per-tensor channel normalization preserving pretrained MinkowskiBatchNorm affine params.

    Eliminates cross-level voxel density mismatch (0.064 dense vs 0.004 sparse) and 4v-vs-6v
    BatchNorm running-stat shift.
    """

    def __init__(self, orig_mbn: ME.MinkowskiBatchNorm) -> None:
        super().__init__()
        self.weight = nn.Parameter(orig_mbn.bn.weight.detach().clone())
        self.bias = nn.Parameter(orig_mbn.bn.bias.detach().clone())
        self.eps = float(orig_mbn.bn.eps)

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        f = x.F
        mean = f.mean(dim=0, keepdim=True)
        var = f.var(dim=0, unbiased=False, keepdim=True)
        out = (f - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias
        return ME.SparseTensor(
            features=out,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


def convert_mbn_to_instance_norm(module: nn.Module) -> int:
    """Recursively replace MinkowskiBatchNorm with SparseTensorInstanceNorm, preserving affine weights."""
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, ME.MinkowskiBatchNorm):
            setattr(module, name, SparseTensorInstanceNorm(child).to(child.bn.weight.device))
            n += 1
        else:
            n += convert_mbn_to_instance_norm(child)
    return n


@dataclass
class OctreeScene:
    per_level_gs: List[Dict[str, Tensor]]       # Each dict: means/scales/rotations_xyzw/opacities/harmonics [N_l, ...]
    per_level_has_children: List[Tensor]        # Each: [N_l] bool
    per_level_rgb_var: List[Tensor]             # Each: [N_l] float32
    per_level_score_logits: List[Tensor]        # Each: [N_l] float32
    voxel_sizes: Tuple[float, ...]
    stats: Dict[str, object]
    per_level_parent_idx: Optional[List[Optional[Tensor]]] = None
    native_parent_level: Optional[Tensor] = None
    native_parent_voxel_size: Optional[Tensor] = None
    native_nu_hat: Optional[Tensor] = None


class ScaleOctreeVolSplatAdapter(nn.Module):
    """Multi-level Nyquist-bounded octree adapter over VolSplat's ModelWrapper."""

    def __init__(
        self,
        volsplat_model: nn.Module,
        octree_cfg: OctreeConfig,
        filter_spec: Phase2FilterSpec,
        feat_dim: int = 164,
    ) -> None:
        super().__init__()
        self.model = volsplat_model
        self.octree_cfg = octree_cfg
        self.filter_spec = filter_spec
        self.num_levels = len(octree_cfg.voxel_sizes)

        device = next(volsplat_model.encoder.spare_unet.parameters()).device
        # Zero-initialized level embedding so step 0 starts identically to Phase 2 p2_3a
        self.level_embedding = nn.Embedding(self.num_levels, feat_dim).to(device)
        nn.init.zeros_(self.level_embedding.weight)

        # Learnable per-level log-scale offset (zero-initialized)
        self.level_scale_bias = nn.Parameter(torch.zeros(self.num_levels, device=device))

        # Learnable per-level residual scale on spare_unet output (prevents coarse dense-neighborhood blowup at init)
        init_out_scale = torch.linspace(0.25, 1.0, self.num_levels, device=device)
        self.level_out_scale = nn.Parameter(init_out_scale)

        # Lightweight complexity score predictor (for Task 3.2 & 3.5 ablations)
        self.score_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        ).to(device)

        # Optional zero-init SH DC base-color residual head (Pilot 2b)
        self.sh_dc_res_head: Optional[nn.Linear] = None
        if octree_cfg.sh_dc_residual:
            self.sh_dc_res_head = nn.Linear(feat_dim, 3).to(device)
            nn.init.zeros_(self.sh_dc_res_head.weight)
            nn.init.zeros_(self.sh_dc_res_head.bias)

    def phase3_new_parameters(self) -> List[nn.Parameter]:
        params = (
            list(self.level_embedding.parameters())
            + [self.level_scale_bias, self.level_out_scale]
            + list(self.score_head.parameters())
        )
        if self.sh_dc_res_head is not None:
            params += list(self.sh_dc_res_head.parameters())
        return params

    def _predict_score_prob(self, feats: Tensor, level_idx: int) -> Tensor:
        emb = self.level_embedding.weight[level_idx].unsqueeze(0)
        return torch.sigmoid(self.score_head(feats + emb))

    def _extract_lifted_2d(
        self, context: Dict[str, Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor, Tuple[int, int]]:
        """Run VolSplat's frozen 2D frontend + trainable `gaussian_regressor` to get lifted 2D features.

        Returns `(depth [B, V, H, W], out_feats [BV, 164, H, W], images_bv [BV, 3, H, W], (H, W))`.
        """
        enc = self.model.encoder
        b, v, _, h, w = context["image"].shape

        if v > 3:
            with torch.no_grad():
                xyzs = context["extrinsics"][:, :, :3, -1].detach()
                cam_dist = torch.cdist(xyzs, xyzs, p=2)
                nn_idx = torch.argsort(cam_dist)[:, :, : (enc.cfg.local_mv_match + 1)]
        else:
            nn_idx = None

        results_dict = enc.depth_predictor(
            context["image"],
            attn_splits_list=[2],
            min_depth=1.0 / context["far"],
            max_depth=1.0 / context["near"],
            intrinsics=context["intrinsics"],
            extrinsics=context["extrinsics"],
            nn_matrix=nn_idx,
        )
        depth = results_dict["depth_preds"][-1]  # [B, V, H, W]

        features = enc.feature_upsampler(
            results_dict["features_mono_intermediate"],
            cnn_features=results_dict["features_cnn_all_scales"][::-1],
            mv_features=(
                results_dict["features_mv"][0]
                if enc.cfg.num_scales == 1
                else results_dict["features_mv"][::-1]
            ),
        )

        match_prob = torch.max(results_dict["match_probs"][-1], dim=1, keepdim=True)[0]
        match_prob = F.interpolate(match_prob, size=depth.shape[-2:], mode="nearest")

        images_bv = rearrange(context["image"], "b v c h w -> (b v) c h w")
        concat = torch.cat(
            (
                images_bv,
                rearrange(depth, "b v h w -> (b v) () h w"),
                match_prob,
                features,
            ),
            dim=1,
        )
        out_reg = enc.gaussian_regressor(concat)
        out_feats = torch.cat([out_reg, images_bv, features, match_prob], dim=1)  # [BV, 164, H, W]
        return depth, out_feats, images_bv, (h, w)

    def encode_octree(
        self,
        context: Dict[str, Tensor],
        training: bool = True,
        override_cap: Optional[int] = None,
    ) -> OctreeScene:
        """Encode context views into a multi-level Nyquist-bounded octree of 3D Gaussians."""
        b, v, _, h, w = context["image"].shape
        if b != 1:
            raise ValueError(f"ScaleOctreeVolSplatAdapter expects batch_size=1, got {b}")

        depth, out_feats, images_bv, hw = self._extract_lifted_2d(context)
        device = out_feats.device
        c = out_feats.shape[1]

        with torch.no_grad():
            all_points = unproject_pixels_to_world(
                context["intrinsics"], context["extrinsics"], depth
            )
            batch_indices = torch.arange(b, device=device, dtype=torch.int64).repeat_interleave(
                v * h * w
            ).unsqueeze(1)
            images_flat = rearrange(images_bv, "bv c h w -> (bv h w) c")

        feats_flat = rearrange(out_feats, "bv c h w -> (bv h w) c")

        levels, stats = build_nyquist_octree(
            all_points=all_points,
            feats_flat=feats_flat,
            images_flat=images_flat,
            batch_indices=batch_indices,
            ctx_extrinsics_c2w=context["extrinsics"],
            ctx_intrinsics_norm=context["intrinsics"],
            ctx_image_hw=hw,
            cfg=self.octree_cfg,
            score_fn=self._predict_score_prob,
            sigma_s=self.filter_spec.sigma_s,
            override_cap=override_cap,
        )

        enc = self.model.encoder
        ga = enc.gaussian_adapter
        d_sh = ga.d_sh
        sh_mask = ga.sh_mask.to(device=device)
        scale_min = float(ga.cfg.gaussian_scale_min)
        scale_max = float(ga.cfg.gaussian_scale_max)

        per_level_gs: List[Dict[str, Tensor]] = []
        per_level_has_children: List[Tensor] = []
        per_level_rgb_var: List[Tensor] = []
        per_level_score_logits: List[Tensor] = []

        for ld in levels:
            li = ld.level
            vres = ld.voxel_size
            emb = self.level_embedding.weight[li].unsqueeze(0)  # [1, 164]
            feats_in = ld.features + emb

            # Score prediction on detached features (trains score_head directly without perturbing 3D UNet)
            score_logits = self.score_head((ld.features + emb).detach()).squeeze(-1)

            st_in = ME.SparseTensor(
                features=feats_in,
                coordinates=ld.coords_me,
                tensor_stride=1,
                device=device,
            )
            st_out = enc.spare_unet(st_in)
            if torch.equal(st_out.C, st_in.C) and st_out.F.shape[1] == st_in.F.shape[1]:
                st_res = ME.SparseTensor(
                    features=self.level_out_scale[li] * st_out.F + st_in.F,
                    coordinate_map_key=st_out.coordinate_map_key,
                    coordinate_manager=st_out.coordinate_manager,
                )
            else:
                st_res = st_out

            g_out = enc.gaussian_head(st_res)
            params = g_out.F  # [N_l, 38]
            dc_res = self.sh_dc_res_head(st_res.F) if self.sh_dc_res_head is not None else None
            del st_in, st_out, st_res, g_out

            opacities = params[:, 0].sigmoid()
            raw_g = params[:, 1:]
            offset_xyz, scales_raw, rotations, sh_raw = raw_g.split(
                (3, 3, 4, 3 * d_sh), dim=-1
            )

            is_native_anchor = self.octree_cfg.native_anchored and (li == len(levels) - 1)
            eff_offset_mult = 3.0 if is_native_anchor else float(self.octree_cfg.offset_mult)
            eff_floor_c = 0.0 if is_native_anchor else float(self.octree_cfg.scale_floor_c)

            # Offset scaled to level voxel size
            offset_world = (offset_xyz.sigmoid() - 0.5) * float(vres) * eff_offset_mult
            means = ld.centers + offset_world

            # Scales with learnable per-level bias + 3D Nyquist band-limit & per-level floor
            scales = torch.clamp(
                F.softplus(scales_raw - 4.0 + self.level_scale_bias[li]),
                min=scale_min,
                max=scale_max,
            )
            if self.filter_spec.use_bandlimit3d:
                nyq_std = float(self.filter_spec.sigma_s) / ld.nu_hat.clamp(min=1e-8)
                floor_val = torch.clamp(nyq_std, min=eff_floor_c * float(vres))
                scales = torch.sqrt(scales.pow(2) + floor_val.unsqueeze(-1).pow(2))

            rotations_xyzw = rotations / (rotations.norm(dim=-1, keepdim=True) + 1e-8)
            sh = rearrange(sh_raw, "n (xyz d) -> n xyz d", xyz=3) * sh_mask
            # Initialize SH DC band from aggregated input RGB colors (+ optional learned residual)
            sh = sh.clone()
            if dc_res is not None:
                sh[:, :, 0] = _rgb2sh(ld.colors) + dc_res
            else:
                sh[:, :, 0] = _rgb2sh(ld.colors)

            per_level_gs.append(
                {
                    "means": means,
                    "scales": scales,
                    "rotations_xyzw": rotations_xyzw,
                    "opacities": opacities,
                    "harmonics": sh,
                }
            )
            if is_native_anchor:
                # Per-Gaussian effective size for footprint selection (native level only)
                per_level_gs[-1]["eff_size"] = 2.0 / ld.nu_hat.clamp(min=1e-8)
            per_level_has_children.append(ld.has_children)
            per_level_rgb_var.append(ld.rgb_var)
            per_level_score_logits.append(score_logits)

        return OctreeScene(
            per_level_gs=per_level_gs,
            per_level_has_children=per_level_has_children,
            per_level_rgb_var=per_level_rgb_var,
            per_level_score_logits=per_level_score_logits,
            voxel_sizes=tuple(ld.voxel_size for ld in levels),
            stats=stats,
            per_level_parent_idx=[ld.parent_idx for ld in levels],
            native_parent_level=levels[-1].parent_level if self.octree_cfg.native_anchored else None,
            native_parent_voxel_size=levels[-1].parent_voxel_size if self.octree_cfg.native_anchored else None,
            native_nu_hat=levels[-1].nu_hat if self.octree_cfg.native_anchored else None,
        )

    def render_cut(
        self,
        scene: OctreeScene,
        extrinsics_c2w: Tensor,   # [1, V_t, 4, 4]
        intrinsics_norm: Tensor,  # [1, V_t, 3, 3]
        near: Tensor,             # [1, V_t]
        far: Tensor,              # [1, V_t]
        image_shape: Tuple[int, int],
        rule: Literal["footprint", "distance", "all"] = "footprint",
        soft: bool = True,
        dist_ref_focal: float = 200.0,
        level_bias: float = 0.0,
        native_only: bool = False,
    ) -> Tuple[Tensor, List[float]]:
        """Render target views using LOD cut selection; returns `(rgb [1, V_t, 3, H, W], mean_counts_per_level)`."""
        if native_only and len(scene.per_level_gs) > 1:
            li = len(scene.per_level_gs) - 1
            g = scene.per_level_gs[li]
            rgb = self.render_single_level(
                scene, li, extrinsics_c2w, intrinsics_norm, near, far, image_shape
            )
            n = float(g["means"].shape[0])
            counts = [0.0] * li + [n]
            return rgb, counts

        # Fast path for single-level control (no per-view LOD loop or tensor copies)
        if len(scene.per_level_gs) == 1:
            g0 = scene.per_level_gs[0]
            rgb = render_mip2d_batched(
                means=g0["means"].unsqueeze(0),
                scales=g0["scales"].unsqueeze(0),
                rotations_xyzw=g0["rotations_xyzw"].unsqueeze(0),
                opacities=g0["opacities"].unsqueeze(0),
                harmonics=g0["harmonics"].unsqueeze(0),
                extrinsics_c2w=extrinsics_c2w,
                intrinsics_norm=intrinsics_norm,
                near=near,
                far=far,
                image_shape=image_shape,
                background_color=self.model.decoder.background_color,
                eps2d=self.filter_spec.eps2d,
                rasterize_mode="antialiased",
                sh_convention="dgr",
            )
            return rgb, [float(g0["means"].shape[0])]

        use_native_partition = (
            self.octree_cfg.native_anchored
            and rule != "all"
            and scene.per_level_parent_idx is not None
            and scene.native_parent_level is not None
            and scene.native_parent_voxel_size is not None
            and scene.native_nu_hat is not None
        )

        v_t = extrinsics_c2w.shape[1]
        per_level_means = [g["means"] for g in scene.per_level_gs]
        rendered_views: List[Tensor] = []
        counts_accum = [0.0 for _ in range(len(scene.per_level_gs))]

        for vi in range(v_t):
            if use_native_partition:
                weights = compute_native_anchored_weights_for_view(
                    per_level_means=per_level_means,
                    per_level_parent_idx=scene.per_level_parent_idx,
                    native_parent_level=scene.native_parent_level,
                    native_parent_voxel_size=scene.native_parent_voxel_size,
                    native_nu_hat=scene.native_nu_hat,
                    voxel_sizes=scene.voxel_sizes,
                    extrinsics_c2w=extrinsics_c2w[0, vi],
                    intrinsics_norm=intrinsics_norm[0, vi],
                    image_hw=image_shape,
                    rule=rule,
                    soft=soft,
                    blend_width=self.octree_cfg.blend_width,
                    dist_ref_focal=dist_ref_focal,
                    level_bias=level_bias,
                )
            else:
                weights = compute_lod_weights_for_view(
                    per_level_means=per_level_means,
                    per_level_has_children=scene.per_level_has_children,
                    voxel_sizes=scene.voxel_sizes,
                    extrinsics_c2w=extrinsics_c2w[0, vi],
                    intrinsics_norm=intrinsics_norm[0, vi],
                    image_hw=image_shape,
                    rule=rule,
                    soft=soft,
                    blend_width=self.octree_cfg.blend_width,
                    dist_ref_focal=dist_ref_focal,
                    level_bias=level_bias,
                )
            active_gs, counts_v = gather_active_gaussians(scene.per_level_gs, weights)
            for li, c_l in enumerate(counts_v):
                counts_accum[li] += float(c_l)

            rgb_v = render_mip2d_batched(
                means=active_gs["means"],
                scales=active_gs["scales"],
                rotations_xyzw=active_gs["rotations_xyzw"],
                opacities=active_gs["opacities"],
                harmonics=active_gs["harmonics"],
                extrinsics_c2w=extrinsics_c2w[:, vi : vi + 1],
                intrinsics_norm=intrinsics_norm[:, vi : vi + 1],
                near=near[:, vi : vi + 1],
                far=far[:, vi : vi + 1],
                image_shape=image_shape,
                background_color=self.model.decoder.background_color,
                eps2d=self.filter_spec.eps2d,
                rasterize_mode="antialiased",
                sh_convention="dgr",
            )  # [1, 1, 3, H, W]
            rendered_views.append(rgb_v)

        mean_counts = [c / max(v_t, 1) for c in counts_accum]
        return torch.cat(rendered_views, dim=1), mean_counts

    def render_single_level(
        self,
        scene: OctreeScene,
        level_idx: int,
        extrinsics_c2w: Tensor,   # [1, V_t, 4, 4]
        intrinsics_norm: Tensor,  # [1, V_t, 3, 3]
        near: Tensor,             # [1, V_t]
        far: Tensor,              # [1, V_t]
        image_shape: Tuple[int, int],
    ) -> Tensor:
        """Render a single octree level standalone (for per-level supervision)."""
        li = min(level_idx, len(scene.per_level_gs) - 1)
        g = scene.per_level_gs[li]
        return render_mip2d_batched(
            means=g["means"].unsqueeze(0),
            scales=g["scales"].unsqueeze(0),
            rotations_xyzw=g["rotations_xyzw"].unsqueeze(0),
            opacities=g["opacities"].unsqueeze(0),
            harmonics=g["harmonics"].unsqueeze(0),
            extrinsics_c2w=extrinsics_c2w,
            intrinsics_norm=intrinsics_norm,
            near=near,
            far=far,
            image_shape=image_shape,
            background_color=self.model.decoder.background_color,
            eps2d=self.filter_spec.eps2d,
            rasterize_mode="antialiased",
            sh_convention="dgr",
        )
