"""Phase 1 Task 1.5: Premise test on released Octree-GS Mip-NeRF 360 checkpoints (no training).

Tests our core LOD hypothesis BEFORE Phase 3:
  Compare Octree-GS's released camera-distance level selection rule against:
    1. `distance_released`: Octree-GS as released (fixed standard_dist, ignores resolution & focal length).
    2. `distance_tuned`:    Camera-distance rule re-tuned (oracle best bias per scale / per focal length).
    3. `footprint`:         Target pixel footprint rule:
                              voxel_size(l) >= k * z / f_target
                            with a SINGLE k calibrated once at 1x (zero per-scale or per-focal re-tuning).
    4. `footprint_d`:       Same footprint rule using Euclidean distance d instead of optical-axis depth z.

Evaluates Mip-NeRF 360 test views (llffhold=8) across:
  (A) Resolution scale sweep: 1/4x, 1/2x, 1x, 2x (real HR GT from native 360_v2 `images/`!)
  (B) Focal-length sweep at fixed resolution: focal_scale in {1.0, 1.5, 2.0, 3.0, 4.0}
      (exact real-pixel center-crop GT from native 4K Mip-NeRF 360 `images/`!)

Metrics: PSNR, SSIM, LPIPS, and Gaussians rendered per frame.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat
from PIL import Image
from plyfile import PlyData
from torch import Tensor

from eval.metrics import compute_lpips, compute_psnr, compute_ssim, make_zoom_out_gt


# ---------------------------------------------------------------------------
# COLMAP binary reader (self-contained, exact match to 3DGS / Octree-GS)
# ---------------------------------------------------------------------------
import struct


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ],
        dtype=np.float64,
    )


CAMERA_MODEL_NUM_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


def read_colmap_cameras_bin(path: Path) -> Dict[int, dict]:
    cams = {}
    with open(path, "rb") as f:
        num_cams = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = CAMERA_MODEL_NUM_PARAMS[model_id]
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            cams[cam_id] = {
                "id": cam_id,
                "model": model_name,
                "width": width,
                "height": height,
                "params": np.array(params, dtype=np.float64),
            }
    return cams


def read_colmap_images_bin(path: Path) -> List[dict]:
    imgs = []
    with open(path, "rb") as f:
        num_imgs = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_imgs):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            cam_id = struct.unpack("<i", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * num_pts2d)
            imgs.append(
                {
                    "id": img_id,
                    "qvec": qvec,
                    "tvec": tvec,
                    "camera_id": cam_id,
                    "name": name,
                }
            )
    return imgs


@dataclass
class Mip360Camera:
    name: str
    image_path: Path
    w2c: np.ndarray  # [4, 4] OpenCV world-to-camera
    c2w: np.ndarray  # [4, 4] OpenCV camera-to-world
    orig_w: int
    orig_h: int
    fx_norm: float  # fx / orig_w
    fy_norm: float  # fy / orig_h
    cx_norm: float  # cx / orig_w
    cy_norm: float  # cy / orig_h
    base_w: int  # 1x Octree-GS width (<=1600)
    base_h: int  # 1x Octree-GS height


def load_mip360_test_cameras(scene_dir: Path, llffhold: int = 8) -> List[Mip360Camera]:
    sparse_dir = scene_dir / "sparse" / "0"
    cams = read_colmap_cameras_bin(sparse_dir / "cameras.bin")
    imgs = read_colmap_images_bin(sparse_dir / "images.bin")
    imgs_sorted = sorted(imgs, key=lambda x: x["name"])

    # Octree-GS / 3DGS test split: every llffhold-th camera (idx % 8 == 0)
    test_imgs = [im for idx, im in enumerate(imgs_sorted) if idx % llffhold == 0]
    img_dir = scene_dir / "images"

    out: List[Mip360Camera] = []
    for im in test_imgs:
        c = cams[im["camera_id"]]
        w, h = int(c["width"]), int(c["height"])
        p = c["params"]
        if c["model"] in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            fx = fy = float(p[0])
            cx, cy = float(p[1]), float(p[2])
        else:
            fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])

        R_w2c = _qvec2rotmat(im["qvec"])
        t_w2c = im["tvec"]
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        c2w = np.linalg.inv(w2c)

        # Match Octree-GS resolution=-1 rule: cap width to 1600
        if w > 1600:
            global_down = w / 1600.0
            base_w = int(w / global_down)
            base_h = int(h / global_down)
        else:
            base_w, base_h = w, h

        out.append(
            Mip360Camera(
                name=im["name"],
                image_path=img_dir / im["name"],
                w2c=w2c.astype(np.float32),
                c2w=c2w.astype(np.float32),
                orig_w=w,
                orig_h=h,
                fx_norm=fx / w,
                fy_norm=fy / h,
                cx_norm=cx / w,
                cy_norm=cy / h,
                base_w=base_w,
                base_h=base_h,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Octree-GS checkpoint loader & neural Gaussian generator
# ---------------------------------------------------------------------------
def _parse_cfg_args(cfg_path: Path) -> dict:
    text = cfg_path.read_text().strip()
    # Safe parse of Namespace(...)
    assert text.startswith("Namespace(") and text.endswith(")")
    inner = text[len("Namespace(") : -1]
    # Evaluate with no builtins
    return eval(f"dict({inner})", {"__builtins__": {"dict": dict}}, {})


class OctreeGSModel:
    def __init__(self, ckpt_root: Path, device: str = "cuda"):
        self.device = torch.device(device)
        # Find directory containing cfg_args
        cfg_files = list(ckpt_root.rglob("cfg_args"))
        assert cfg_files, f"No cfg_args found under {ckpt_root}"
        model_dir = cfg_files[0].parent
        self.cfg = _parse_cfg_args(cfg_files[0])

        pc_dirs = sorted((model_dir / "point_cloud").glob("iteration_*"))
        assert pc_dirs, f"No point_cloud/iteration_* under {model_dir}"
        pc_dir = pc_dirs[-1]

        self.feat_dim = int(self.cfg.get("feat_dim", 32))
        self.n_offsets = int(self.cfg.get("n_offsets", 10))
        self.fork = int(self.cfg.get("fork", 2))
        self.dist2level = str(self.cfg.get("dist2level", "round"))
        self.use_feat_bank = bool(self.cfg.get("use_feat_bank", False))
        self.appearance_dim = int(self.cfg.get("appearance_dim", 0))
        self.add_opacity_dist = bool(self.cfg.get("add_opacity_dist", False))
        self.add_cov_dist = bool(self.cfg.get("add_cov_dist", False))
        self.add_color_dist = bool(self.cfg.get("add_color_dist", False))
        self.add_level = bool(self.cfg.get("add_level", False))

        # Load PLY anchors
        ply = PlyData.read(str(pc_dir / "point_cloud.ply"))
        el = ply.elements[0]
        anchor = np.stack([np.asarray(el["x"]), np.asarray(el["y"]), np.asarray(el["z"])], axis=1).astype(np.float32)
        levels = np.asarray(el["level"])[:, None].astype(np.int32)
        extra_levels = np.asarray(el["extra_level"]).astype(np.float32)
        self.voxel_size = float(el["info"][0])
        self.standard_dist = float(el["info"][1])

        scale_names = sorted([p.name for p in el.properties if p.name.startswith("scale_")], key=lambda x: int(x.split("_")[-1]))
        scales = np.stack([np.asarray(el[n]).astype(np.float32) for n in scale_names], axis=1)

        feat_names = sorted([p.name for p in el.properties if p.name.startswith("f_anchor_feat")], key=lambda x: int(x.split("_")[-1]))
        feats = np.stack([np.asarray(el[n]).astype(np.float32) for n in feat_names], axis=1)

        off_names = sorted([p.name for p in el.properties if p.name.startswith("f_offset")], key=lambda x: int(x.split("_")[-1]))
        offsets = np.stack([np.asarray(el[n]).astype(np.float32) for n in off_names], axis=1)
        offsets = offsets.reshape(anchor.shape[0], 3, -1).transpose(0, 2, 1)  # [N, K, 3]

        self.anchor = torch.tensor(anchor, dtype=torch.float32, device=self.device)
        self.level = torch.tensor(levels, dtype=torch.int32, device=self.device)  # [N, 1]
        self.extra_level = torch.tensor(extra_levels, dtype=torch.float32, device=self.device)  # [N]
        self.anchor_feat = torch.tensor(feats, dtype=torch.float32, device=self.device)
        self.offset = torch.tensor(offsets, dtype=torch.float32, device=self.device)
        self.scaling = torch.exp(torch.tensor(scales, dtype=torch.float32, device=self.device))  # [N, 6]
        self.levels = int(self.level.max().item() - self.level.min().item() + 1)

        # Precompute voxel centers used by Octree-GS distance/footprint computation
        self.anchor_center = self.anchor + (self.voxel_size / 2.0) / (float(self.fork) ** self.level.float())

        # Load TorchScript MLP checkpoints directly (exact Octree-GS format)
        self.mlp_opacity = torch.jit.load(str(pc_dir / "opacity_mlp.pt"), map_location=self.device).eval()
        self.mlp_cov = torch.jit.load(str(pc_dir / "cov_mlp.pt"), map_location=self.device).eval()
        self.mlp_color = torch.jit.load(str(pc_dir / "color_mlp.pt"), map_location=self.device).eval()

    def _map_to_int_level(self, pred_level: Tensor) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        max_lvl = self.levels - 1
        if self.dist2level == "floor":
            return torch.clamp(torch.floor(pred_level).int(), 0, max_lvl), None, None
        elif self.dist2level == "round":
            return torch.clamp(torch.round(pred_level).int(), 0, max_lvl), None, None
        elif self.dist2level == "ceil":
            return torch.clamp(torch.ceil(pred_level).int(), 0, max_lvl), None, None
        elif self.dist2level == "progressive":
            pl = torch.clamp(pred_level + 1.0, min=0.9999, max=float(max_lvl) + 0.9999)
            il = torch.floor(pl).int()
            prog = torch.frac(pl).unsqueeze(1)
            tmask = self.level.squeeze(1) == il
            return il, prog, tmask
        raise ValueError(f"Unknown dist2level: {self.dist2level}")

    @torch.no_grad()
    def select_anchors(
        self,
        cam_c2w: Tensor,
        f_target_px: float,
        f_ref_px: float,
        rule: str,
        level_bias: float = 0.0,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """Compute active anchor mask under a specified LOD rule.

        Rules:
          - `distance_released`: log2(standard_dist / dist) + extra_level
          - `distance_bias`:     log2(standard_dist / dist) + level_bias + extra_level
                                 (used to sweep & re-tune distance per scale / focal length)
          - `footprint_z`:       voxel_size(l) >= k * z / f_target, with single k calibrated at 1x:
                                   k = voxel_size * f_ref / standard_dist
                                   => pred_level = log2(voxel_size * f_target / (k * z)) + extra_level
                                                 = log2((standard_dist / z) * (f_target / f_ref)) + extra_level
          - `footprint_d`:       same using radial distance d = ||p - c|| instead of optical-axis depth z
          - `all`:               render all levels (upper-bound / no LOD pruning)
        """
        cam_center = cam_c2w[:3, 3]
        rel = self.anchor_center - cam_center.unsqueeze(0)
        dist = torch.clamp(rel.norm(dim=1), min=1e-4)

        if rule == "all":
            return torch.ones(self.anchor.shape[0], dtype=torch.bool, device=self.device), None, None

        if rule == "distance_released":
            pred_level = torch.log2(self.standard_dist / dist) / math.log2(self.fork) + self.extra_level
        elif rule == "distance_bias":
            pred_level = torch.log2(self.standard_dist / dist) / math.log2(self.fork) + level_bias + self.extra_level
        elif rule == "footprint_z":
            cam_fwd = cam_c2w[:3, 2]
            z = torch.clamp((rel * cam_fwd.unsqueeze(0)).sum(dim=1), min=1e-4)
            # Single fixed k calibrated ONCE at 1x: k = voxel_size * f_ref / standard_dist
            k = self.voxel_size * f_ref_px / self.standard_dist
            pred_level = torch.log2((self.voxel_size * f_target_px) / (k * z)) / math.log2(self.fork) + self.extra_level
        elif rule == "footprint_d":
            k = self.voxel_size * f_ref_px / self.standard_dist
            pred_level = torch.log2((self.voxel_size * f_target_px) / (k * dist)) / math.log2(self.fork) + self.extra_level
        else:
            raise ValueError(f"Unknown rule: {rule}")

        int_level, prog, tmask = self._map_to_int_level(pred_level)
        mask = self.level.squeeze(1) <= int_level
        return mask, prog, tmask

    @torch.no_grad()
    def frustum_cull_anchors(
        self,
        anchor_mask: Tensor,
        w2c: Tensor,
        K_px: Tensor,
        w: int,
        h: int,
        margin: float = 0.25,
    ) -> Tensor:
        """Fast view-frustum culling of anchors (matching Octree-GS prefilter_voxel)."""
        idx = torch.nonzero(anchor_mask, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return anchor_mask
        pts = self.anchor[idx]
        pts_cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = pts_cam[:, 2]
        u = K_px[0, 0] * (pts_cam[:, 0] / torch.clamp(z, min=1e-4)) + K_px[0, 2]
        v = K_px[1, 1] * (pts_cam[:, 1] / torch.clamp(z, min=1e-4)) + K_px[1, 2]
        pad_x, pad_y = w * margin, h * margin
        vis = (z > 0.05) & (u >= -pad_x) & (u <= w + pad_x) & (v >= -pad_y) & (v <= h + pad_y)
        out = torch.zeros_like(anchor_mask)
        out[idx[vis]] = True
        return out

    @torch.no_grad()
    def generate_and_render(
        self,
        w2c: Tensor,
        c2w: Tensor,
        K_px: Tensor,
        width: int,
        height: int,
        anchor_mask: Tensor,
        prog: Optional[Tensor] = None,
        tmask: Optional[Tensor] = None,
        rasterize_mode: str = "classic",
    ) -> Tuple[Tensor, int]:
        from gsplat import rasterization

        vis_mask = self.frustum_cull_anchors(anchor_mask, w2c, K_px, width, height)
        if not vis_mask.any():
            return torch.zeros((3, height, width), device=self.device), 0

        anchor = self.anchor[vis_mask]
        feat = self.anchor_feat[vis_mask]
        level = self.level[vis_mask].float()
        grid_offsets = self.offset[vis_mask]
        grid_scaling = self.scaling[vis_mask]

        cam_center = c2w[:3, 3]
        ob_view = anchor - cam_center.unsqueeze(0)
        ob_dist = ob_view.norm(dim=1, keepdim=True)
        ob_view = ob_view / torch.clamp(ob_dist, min=1e-6)

        if self.add_level:
            cat_local_view = torch.cat([feat, ob_view, ob_dist, level], dim=1)
            cat_local_view_wodist = torch.cat([feat, ob_view, level], dim=1)
        else:
            cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1)
            cat_local_view_wodist = torch.cat([feat, ob_view], dim=1)

        neural_opacity = self.mlp_opacity(cat_local_view if self.add_opacity_dist else cat_local_view_wodist)
        if self.dist2level == "progressive" and prog is not None and tmask is not None:
            p_sub = prog[vis_mask].clone()
            p_sub[~tmask[vis_mask]] = 1.0
            neural_opacity = neural_opacity * p_sub

        neural_opacity = neural_opacity.reshape(-1, 1)
        mask = (neural_opacity > 0.0).view(-1)
        if not mask.any():
            return torch.zeros((3, height, width), device=self.device), 0

        opacity = neural_opacity[mask].squeeze(-1)
        color = self.mlp_color(cat_local_view if self.add_color_dist else cat_local_view_wodist)
        color = color.reshape(anchor.shape[0] * self.n_offsets, 3)[mask]

        scale_rot = self.mlp_cov(cat_local_view if self.add_cov_dist else cat_local_view_wodist)
        scale_rot = scale_rot.reshape(anchor.shape[0] * self.n_offsets, 7)[mask]

        offsets = grid_offsets.reshape(-1, 3)[mask]
        scaling_rep = repeat(grid_scaling, "n c -> (n k) c", k=self.n_offsets)[mask]
        anchor_rep = repeat(anchor, "n c -> (n k) c", k=self.n_offsets)[mask]

        scaling = scaling_rep[:, 3:] * torch.sigmoid(scale_rot[:, :3])
        rot = F.normalize(scale_rot[:, 3:7], dim=-1)  # wxyz in 3DGS / Octree-GS
        xyz = anchor_rep + offsets * scaling_rep[:, :3]

        n_gs = int(xyz.shape[0])
        renders, _, _ = rasterization(
            means=xyz.contiguous(),
            quats=rot.contiguous(),
            scales=scaling.contiguous(),
            opacities=opacity.contiguous(),
            colors=color.contiguous(),
            viewmats=w2c.unsqueeze(0).contiguous(),
            Ks=K_px.unsqueeze(0).contiguous(),
            width=width,
            height=height,
            near_plane=0.01,
            far_plane=1000.0,
            eps2d=0.3,
            sh_degree=None,
            rasterize_mode=rasterize_mode,
            packed=True,
        )
        img = renders[0].permute(2, 0, 1).clamp(0.0, 1.0).contiguous()
        return img, n_gs


def load_gt_for_scale(cam: Mip360Camera, scale: float) -> Tuple[Tensor, int, int, Tensor]:
    """Load real GT image for resolution scale s and return (gt [3,H,W], W_s, H_s, K_px)."""
    w_s = max(1, int(round(cam.base_w * scale)))
    h_s = max(1, int(round(cam.base_h * scale)))

    with Image.open(cam.image_path) as im:
        im = im.convert("RGB")
        if scale < 1.0:
            # First build exact 1x, then area-downsample (matching our unified harness invariant)
            im_1x = im.resize((cam.base_w, cam.base_h), Image.BILINEAR)
            t_1x = torch.from_numpy(np.asarray(im_1x, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            gt = make_zoom_out_gt(t_1x, (h_s, w_s))[0]
        else:
            # 1x or 2x: resize directly from native high-res Mip-NeRF 360 image!
            im_s = im.resize((w_s, h_s), Image.BILINEAR)
            gt = torch.from_numpy(np.asarray(im_s, dtype=np.float32) / 255.0).permute(2, 0, 1)

    K = torch.tensor(
        [
            [cam.fx_norm * w_s, 0.0, cam.cx_norm * w_s],
            [0.0, cam.fy_norm * h_s, cam.cy_norm * h_s],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return gt, w_s, h_s, K


def load_gt_for_focal_sweep(
    cam: Mip360Camera,
    out_w: int,
    out_h: int,
    focal_scale: float,
) -> Tuple[Tensor, Tensor]:
    """Exact real-pixel center-crop GT for telephoto focal_scale >= 1.0 at fixed (out_w, out_h)."""
    assert focal_scale >= 1.0
    with Image.open(cam.image_path) as im:
        im = im.convert("RGB")
        W0, H0 = im.size
        cx0 = cam.cx_norm * W0
        cy0 = cam.cy_norm * H0
        crop_w = W0 / focal_scale
        crop_h = H0 / focal_scale
        left = cx0 - 0.5 * crop_w
        top = cy0 - 0.5 * crop_h
        right = left + crop_w
        bottom = top + crop_h
        cropped = im.crop((left, top, right, bottom)).resize((out_w, out_h), Image.BILINEAR)
        gt = torch.from_numpy(np.asarray(cropped, dtype=np.float32) / 255.0).permute(2, 0, 1)

    # Resulting pixel intrinsics for center-cropped image resized to (out_w, out_h):
    # principal point is centered at (out_w/2, out_h/2), focal scaled by focal_scale * (out_w/W0)
    K = torch.tensor(
        [
            [cam.fx_norm * out_w * focal_scale, 0.0, 0.5 * out_w],
            [0.0, cam.fy_norm * out_h * focal_scale, 0.5 * out_h],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return gt, K


@torch.no_grad()
def eval_rule_on_cameras(
    model: OctreeGSModel,
    cam_items: List[Tuple[Mip360Camera, Tensor, int, int, Tensor, float]],
    rule: str,
    level_bias: float = 0.0,
    rasterize_mode: str = "classic",
    compute_lpips_flag: bool = True,
    compute_ssim_flag: bool = True,
) -> Dict[str, float]:
    psnrs, ssims, lpipss, gs_counts = [], [], [], []
    for cam, gt_cpu, w, h, K_cpu, f_ref_px in cam_items:
        w2c = torch.from_numpy(cam.w2c).to(model.device)
        c2w = torch.from_numpy(cam.c2w).to(model.device)
        K_px = K_cpu.to(model.device)
        f_target_px = float(0.5 * (K_cpu[0, 0].item() + K_cpu[1, 1].item()))

        mask, prog, tmask = model.select_anchors(
            cam_c2w=c2w,
            f_target_px=f_target_px,
            f_ref_px=f_ref_px,
            rule=rule,
            level_bias=level_bias,
        )
        pred, n_gs = model.generate_and_render(
            w2c=w2c,
            c2w=c2w,
            K_px=K_px,
            width=w,
            height=h,
            anchor_mask=mask,
            prog=prog,
            tmask=tmask,
            rasterize_mode=rasterize_mode,
        )
        gt = gt_cpu.to(model.device)
        psnrs.append(float(compute_psnr(gt.unsqueeze(0), pred.unsqueeze(0)).item()))
        if compute_ssim_flag:
            ssims.append(float(compute_ssim(gt.unsqueeze(0), pred.unsqueeze(0)).item()))
        if compute_lpips_flag:
            lpipss.append(float(compute_lpips(gt.unsqueeze(0), pred.unsqueeze(0)).item()))
        gs_counts.append(float(n_gs))
        del pred, gt

    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)) if ssims else float("nan"),
        "lpips": float(np.mean(lpipss)) if lpipss else float("nan"),
        "gaussians": float(np.mean(gs_counts)),
    }


def run_scene(
    scene: str,
    mip360_root: Path,
    octree_ckpt_root: Path,
    scales: Sequence[float],
    focal_scales: Sequence[float],
    tune_biases: Sequence[float],
    max_views: Optional[int],
    rasterize_mode: str,
) -> Dict[str, object]:
    print(f"\n================ Scene: {scene} (mode={rasterize_mode}) ================", flush=True)
    cams = load_mip360_test_cameras(mip360_root / scene)
    if max_views is not None:
        cams = cams[:max_views]
    model = OctreeGSModel(octree_ckpt_root / scene)
    print(
        f"  Loaded {len(cams)} test views | anchors={model.anchor.shape[0]:,} | "
        f"levels={model.levels} | voxel_size={model.voxel_size:.5f} | standard_dist={model.standard_dist:.3f} | "
        f"dist2level={model.dist2level}",
        flush=True,
    )

    # Reference 1x focal length per camera
    f_ref_list = [0.5 * (c.fx_norm * c.base_w + c.fy_norm * c.base_h) for c in cams]

    # (A) Multi-scale resolution sweep: 1/4x, 1/2x, 1x, 2x
    scale_results: Dict[str, Dict[str, object]] = {}
    for s in scales:
        cam_items = []
        for c, f_ref in zip(cams, f_ref_list):
            gt, w_s, h_s, K = load_gt_for_scale(c, s)
            cam_items.append((c, gt, w_s, h_s, K, f_ref))

        res_rel = eval_rule_on_cameras(model, cam_items, "distance_released", rasterize_mode=rasterize_mode)
        res_fp_z = eval_rule_on_cameras(model, cam_items, "footprint_z", rasterize_mode=rasterize_mode)
        res_fp_d = eval_rule_on_cameras(model, cam_items, "footprint_d", rasterize_mode=rasterize_mode)
        res_all = eval_rule_on_cameras(model, cam_items, "all", rasterize_mode=rasterize_mode)

        # Re-tune distance bias for this scale (fast sweep without LPIPS first, then exact LPIPS on best!)
        sweep_log = []
        best_bias = 0.0
        best_psnr = -1e9
        for b in tune_biases:
            r = eval_rule_on_cameras(
                model, cam_items, "distance_bias", level_bias=b, rasterize_mode=rasterize_mode,
                compute_lpips_flag=False, compute_ssim_flag=False,
            )
            sweep_log.append({"bias": b, "psnr": r["psnr"], "gaussians": r["gaussians"]})
            if r["psnr"] > best_psnr:
                best_psnr = r["psnr"]
                best_bias = b
        res_tuned = eval_rule_on_cameras(
            model, cam_items, "distance_bias", level_bias=best_bias, rasterize_mode=rasterize_mode, compute_lpips_flag=True
        )
        res_tuned["best_bias"] = best_bias

        scale_results[str(s)] = {
            "resolution": [cam_items[0][3], cam_items[0][2]],
            "distance_released": res_rel,
            "distance_tuned": res_tuned,
            "footprint_z": res_fp_z,
            "footprint_d": res_fp_d,
            "all_levels": res_all,
            "distance_sweep": sweep_log,
        }
        print(
            f"  [Scale {s:>4}x ({cam_items[0][3]}x{cam_items[0][2]})] "
            f"dist_rel={res_rel['psnr']:.2f}dB/{res_rel['lpips']:.3f} ({res_rel['gaussians']/1e3:.0f}k) | "
            f"dist_tuned(b={best_bias:+.1f})={res_tuned['psnr']:.2f}dB/{res_tuned['lpips']:.3f} ({res_tuned['gaussians']/1e3:.0f}k) | "
            f"fp_z={res_fp_z['psnr']:.2f}dB/{res_fp_z['lpips']:.3f} ({res_fp_z['gaussians']/1e3:.0f}k) | "
            f"fp_d={res_fp_d['psnr']:.2f}dB/{res_fp_d['lpips']:.3f} ({res_fp_d['gaussians']/1e3:.0f}k)",
            flush=True,
        )
        del cam_items
        torch.cuda.empty_cache()

    # (B) Focal-length sweep at FIXED resolution (0.5x base resolution so focal_scale up to 4.0 has 100% native real-pixel GT!)
    focal_results: Dict[str, Dict[str, object]] = {}
    out_w = max(1, int(round(cams[0].base_w * 0.5)))
    out_h = max(1, int(round(cams[0].base_h * 0.5)))
    # Note: the fixed-resolution distance bias tuned at scale=0.5 (focal_scale=1.0)
    fixed_res_bias = float(scale_results["0.5"]["distance_tuned"]["best_bias"]) if "0.5" in scale_results else 0.0

    for fs in focal_scales:
        cam_items = []
        for c, f_ref in zip(cams, f_ref_list):
            gt, K = load_gt_for_focal_sweep(c, out_w, out_h, focal_scale=fs)
            cam_items.append((c, gt, out_w, out_h, K, f_ref))

        res_rel = eval_rule_on_cameras(model, cam_items, "distance_released", rasterize_mode=rasterize_mode)
        res_res_tuned = eval_rule_on_cameras(
            model, cam_items, "distance_bias", level_bias=fixed_res_bias, rasterize_mode=rasterize_mode
        )
        res_fp_z = eval_rule_on_cameras(model, cam_items, "footprint_z", rasterize_mode=rasterize_mode)
        res_fp_d = eval_rule_on_cameras(model, cam_items, "footprint_d", rasterize_mode=rasterize_mode)

        best_bias = 0.0
        best_psnr = -1e9
        for b in tune_biases:
            r = eval_rule_on_cameras(
                model, cam_items, "distance_bias", level_bias=b, rasterize_mode=rasterize_mode,
                compute_lpips_flag=False, compute_ssim_flag=False,
            )
            if r["psnr"] > best_psnr:
                best_psnr = r["psnr"]
                best_bias = b
        res_oracle = eval_rule_on_cameras(
            model, cam_items, "distance_bias", level_bias=best_bias, rasterize_mode=rasterize_mode, compute_lpips_flag=True
        )
        res_oracle["best_bias"] = best_bias

        focal_results[str(fs)] = {
            "resolution": [out_h, out_w],
            "distance_released": res_rel,
            "distance_tuned_for_res": res_res_tuned,
            "distance_tuned_oracle": res_oracle,
            "footprint_z": res_fp_z,
            "footprint_d": res_fp_d,
        }
        print(
            f"  [Focal {fs:>4}x ({out_h}x{out_w})] "
            f"dist_rel={res_rel['psnr']:.2f}dB ({res_rel['gaussians']/1e3:.0f}k) | "
            f"dist_resTuned={res_res_tuned['psnr']:.2f}dB ({res_res_tuned['gaussians']/1e3:.0f}k) | "
            f"dist_oracle(b={best_bias:+.1f})={res_oracle['psnr']:.2f}dB ({res_oracle['gaussians']/1e3:.0f}k) | "
            f"fp_z={res_fp_z['psnr']:.2f}dB ({res_fp_z['gaussians']/1e3:.0f}k) | "
            f"fp_d={res_fp_d['psnr']:.2f}dB ({res_fp_d['gaussians']/1e3:.0f}k)",
            flush=True,
        )
        del cam_items
        torch.cuda.empty_cache()

    return {
        "scene": scene,
        "num_views": len(cams),
        "levels": model.levels,
        "voxel_size": model.voxel_size,
        "standard_dist": model.standard_dist,
        "dist2level": model.dist2level,
        "rasterize_mode": rasterize_mode,
        "scale_sweep": scale_results,
        "focal_sweep": focal_results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 Task 1.5: Octree-GS premise test.")
    p.add_argument("--mip360_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/mipnerf360")
    p.add_argument("--octree_ckpt_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/octree-gs")
    p.add_argument("--scenes", type=str, default="garden,bicycle,room,kitchen")
    p.add_argument("--scales", type=str, default="0.25,0.5,1.0,2.0")
    p.add_argument("--focal_scales", type=str, default="1.0,1.5,2.0,3.0,4.0")
    p.add_argument("--max_views", type=int, default=None)
    p.add_argument("--rasterize_mode", type=str, default="classic", choices=["classic", "antialiased"])
    p.add_argument("--output_json", type=str, required=True)
    args = p.parse_args()

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    scales = [float(x) for x in args.scales.split(",")]
    focal_scales = [float(x) for x in args.focal_scales.split(",")]
    tune_biases = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]

    all_out: Dict[str, object] = {
        "scenes": {},
        "scales": scales,
        "focal_scales": focal_scales,
        "rasterize_mode": args.rasterize_mode,
    }
    for sc in scenes:
        all_out["scenes"][sc] = run_scene(
            scene=sc,
            mip360_root=Path(args.mip360_root),
            octree_ckpt_root=Path(args.octree_ckpt_root),
            scales=scales,
            focal_scales=focal_scales,
            tune_biases=tune_biases,
            max_views=args.max_views,
            rasterize_mode=args.rasterize_mode,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
