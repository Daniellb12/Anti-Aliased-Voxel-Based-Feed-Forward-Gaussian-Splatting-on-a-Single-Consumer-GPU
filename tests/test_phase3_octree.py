"""Unit tests for Phase 3 Nyquist-bounded octree and footprint LOD selection."""

from __future__ import annotations

import torch

from ssplat.hierarchy.lod import compute_lod_weights_for_view, gather_active_gaussians
from ssplat.hierarchy.octree import OctreeConfig, build_nyquist_octree


def _make_dummy_scene(n_pts: int = 2000, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    # Points on a dense planar surface at z = 1.5 (realistic 2D surface merging at 0.064)
    x = (torch.rand((n_pts,), generator=g) - 0.5) * 1.0
    y = (torch.rand((n_pts,), generator=g) - 0.5) * 1.0
    z = 1.2 + 0.02 * (torch.rand((n_pts,), generator=g) - 0.5)
    pts = torch.stack([x, y, z], dim=-1)
    feats = torch.randn((n_pts, 16), generator=g, requires_grad=True)
    imgs = torch.rand((n_pts, 3), generator=g)
    bidx = torch.zeros((n_pts, 1), dtype=torch.int64)

    # Single identity camera looking down +z with f_norm = 0.8 -> f_px = 204.8 at 256x256
    c2w = torch.eye(4).view(1, 1, 4, 4)
    k_norm = torch.tensor([[0.8, 0.0, 0.5], [0.0, 0.8, 0.5], [0.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    return pts, feats, imgs, bidx, c2w, k_norm


def test_octree_nesting_cap_and_grad():
    pts, feats, imgs, bidx, c2w, k_norm = _make_dummy_scene(n_pts=1500)
    cfg = OctreeConfig(
        voxel_sizes=(0.064, 0.032, 0.016, 0.008, 0.004),
        nyquist_k=1.0,
        gate_mode="nyquist_only",
    )
    levels, stats = build_nyquist_octree(
        all_points=pts,
        feats_flat=feats,
        images_flat=imgs,
        batch_indices=bidx,
        ctx_extrinsics_c2w=c2w,
        ctx_intrinsics_norm=k_norm,
        ctx_image_hw=(256, 256),
        cfg=cfg,
        override_cap=1200,
    )
    assert len(levels) >= 3
    assert stats["total_voxels"] <= 1200

    # Verify exact parent-child coordinate nesting
    for li in range(1, len(levels)):
        child = levels[li]
        parent = levels[li - 1]
        assert child.parent_idx is not None
        expected_pcoords = torch.div(child.coords_me[:, 1:].long(), 2, rounding_mode="floor")
        actual_pcoords = parent.coords_me[child.parent_idx, 1:].long()
        assert torch.equal(expected_pcoords, actual_pcoords)
        assert parent.has_children[child.parent_idx].all()

    # Verify gradient flows back to feats
    loss = sum(ld.features.pow(2).mean() for ld in levels)
    loss.backward()
    assert feats.grad is not None
    assert torch.isfinite(feats.grad).all()
    assert feats.grad.abs().sum() > 0


def test_nyquist_gate_monotonic_in_k():
    pts, feats, imgs, bidx, c2w, k_norm = _make_dummy_scene(n_pts=1500)
    totals = []
    for k in (0.5, 1.0, 2.0):
        cfg = OctreeConfig(
            voxel_sizes=(0.064, 0.032, 0.016, 0.008, 0.004),
            nyquist_k=k,
            gate_mode="nyquist_only",
        )
        _, stats = build_nyquist_octree(
            pts, feats.detach(), imgs, bidx, c2w, k_norm, (256, 256), cfg, override_cap=100000
        )
        totals.append(stats["total_voxels"])
    # Stricter k (larger) must allow <= voxels
    assert totals[0] >= totals[1] >= totals[2]


def test_soft_blending_partition_of_unity_and_zoom_out_culling():
    # Single point at z = 3.2, f_norm = 0.8:
    # At 256x256 (f=204.8): fp = 3.2/204.8 = 0.015625 (~0.016 -> level 2)
    # At 64x64   (f=51.2):  fp = 3.2/51.2  = 0.0625   (~0.064 -> level 0)
    # At 1024x1024 (f=819.2): fp = 0.0039  (~0.004 -> level 4)
    voxel_sizes = (0.064, 0.032, 0.016, 0.008, 0.004)
    c2w = torch.eye(4)
    k_norm = torch.tensor([[0.8, 0.0, 0.5], [0.0, 0.8, 0.5], [0.0, 0.0, 1.0]])

    # Test two branches:
    # Branch A: full depth (leaf at level 4)
    # Branch B: early Nyquist termination (leaf at level 2)
    pt = torch.tensor([[0.0, 0.0, 3.2]])

    for leaf_level in (2, 4):
        means = [pt if l <= leaf_level else torch.empty((0, 3)) for l in range(5)]
        has_ch = [
            torch.tensor([l < leaf_level], dtype=torch.bool) if l <= leaf_level else torch.empty((0,), dtype=torch.bool)
            for l in range(5)
        ]
        for hw in ((64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)):
            ws = compute_lod_weights_for_view(
                means, has_ch, voxel_sizes, c2w, k_norm, hw, rule="footprint", soft=True, blend_width=1.0
            )
            total_w = sum(float(w.sum().item()) for w in ws)
            assert abs(total_w - 1.0) < 1e-5, f"leaf={leaf_level} hw={hw} total_w={total_w}"

        # At 64x64 (1/4x), fine levels 2, 3, 4 must be completely culled (weight == 0)
        ws_q = compute_lod_weights_for_view(
            means, has_ch, voxel_sizes, c2w, k_norm, (64, 64), rule="footprint", soft=True, blend_width=1.0
        )
        for fine_l in (2, 3, 4):
            assert float(ws_q[fine_l].sum().item()) == 0.0


def test_native_anchored_pyramid_cap_only_on_native():
    pts, feats, imgs, bidx, c2w, k_norm = _make_dummy_scene(n_pts=1500)
    cfg = OctreeConfig(
        voxel_sizes=(0.064, 0.032, 0.016, 0.001),
        nyquist_k=0.5,
        gate_mode="nyquist_only",
        native_anchored=True,
    )
    levels, stats = build_nyquist_octree(
        all_points=pts,
        feats_flat=feats.detach(),
        images_flat=imgs,
        batch_indices=bidx,
        ctx_extrinsics_c2w=c2w,
        ctx_intrinsics_norm=k_norm,
        ctx_image_hw=(256, 256),
        cfg=cfg,
        override_cap=1000,
    )
    assert len(levels) == 4
    # Cap applies ONLY to the native 0.001 level (<= 1000), coarse levels are extra budget
    assert levels[-1].voxel_size == 0.001
    assert levels[-1].centers.shape[0] <= 1000
    # Every native voxel must link to a valid coarse parent, and coarse parents with surviving children are marked
    assert levels[-1].parent_idx is not None and (levels[-1].parent_idx >= 0).all()
    assert levels[-1].parent_level is not None and (levels[-1].parent_level >= 0).all()
    assert levels[2].has_children.any()
