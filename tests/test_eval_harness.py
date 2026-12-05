"""Unit tests for the Phase 0 multi-scale evaluation harness (Task 0.6)."""

from __future__ import annotations

import math

import pytest
import torch

from eval.metrics import (
    compute_hrrc,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    make_hrrc_gt,
    make_zoom_out_gt,
)
from eval.multiscale import (
    STANDARD_SCALES,
    SceneGaussians,
    build_covariance_from_scales_quats,
    cov3d_to_scales_quats,
    evaluate_scene_multiscale,
    evaluate_supersample_control,
    render_views,
    scale_intrinsics_and_size,
    select_lod_gaussians,
)

C0 = 0.28209479177387814


def _make_constant_color_wall(
    rgb: tuple[float, float, float] = (0.4, 0.6, 0.8),
    device: str = "cuda",
) -> tuple[SceneGaussians, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a dense, opaque flat wall of constant-color Gaussians filling the FOV."""
    xs = torch.linspace(-4.0, 4.0, 48, device=device)
    ys = torch.linspace(-4.0, 4.0, 48, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    gz = torch.full_like(gx, 2.0)
    means = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    n = means.shape[0]

    # Large overlapping isotropic Gaussians so there are zero gaps at any scale.
    scales = torch.full((n, 3), 0.25, device=device)
    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1.0  # identity quaternion (wxyz)
    covs = build_covariance_from_scales_quats(scales, quats)
    opacities = torch.full((n,), 0.999, device=device)

    sh_dc = torch.tensor(rgb, device=device, dtype=torch.float32)
    sh_dc = (sh_dc - 0.5) / C0
    harmonics = torch.zeros((n, 3, 9), device=device)
    harmonics[:, :, 0] = sh_dc.unsqueeze(0)

    sg = SceneGaussians(
        means=means,
        opacities=opacities,
        harmonics=harmonics,
        covariances=covs,
        scales=scales,
        rotations=quats,
    )

    extrinsics = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0)
    intrinsics = torch.tensor(
        [[[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]],
        device=device,
        dtype=torch.float32,
    )
    near = torch.tensor([0.5], device=device)
    far = torch.tensor([100.0], device=device)
    return sg, extrinsics, intrinsics, near, far


def test_cov3d_to_scales_quats_roundtrip():
    torch.manual_seed(0)
    n = 64
    scales = torch.rand(n, 3) * 0.5 + 0.05
    quats = torch.randn(n, 4)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    covs = build_covariance_from_scales_quats(scales, quats)

    rec_scales, rec_quats = cov3d_to_scales_quats(covs)
    rec_covs = build_covariance_from_scales_quats(rec_scales, rec_quats)
    assert torch.allclose(covs, rec_covs, atol=1e-5, rtol=1e-4)


def test_scale_intrinsics_and_size():
    k_norm = torch.tensor([[[0.8, 0.0, 0.5], [0.0, 0.8, 0.5], [0.0, 0.0, 1.0]]])
    k_n, k_px, hw = scale_intrinsics_and_size(k_norm, (256, 256), scale=0.25, focal_scale=1.5)
    assert hw == (64, 64)
    assert math.isclose(k_n[0, 0, 0].item(), 1.2, rel_tol=1e-6)
    assert math.isclose(k_px[0, 0, 0].item(), 1.2 * 64, rel_tol=1e-5)
    assert math.isclose(k_px[0, 0, 2].item(), 32.0, rel_tol=1e-5)


def test_gt_resampling_and_metrics_cpu():
    gt = torch.full((2, 3, 64, 64), 0.5)
    down = make_zoom_out_gt(gt, (16, 16))
    assert down.shape == (2, 3, 16, 16)
    assert torch.allclose(down, torch.full_like(down, 0.5))

    up = make_hrrc_gt(gt, (128, 128))
    assert up.shape == (2, 3, 128, 128)
    assert up.min() >= 0.0 and up.max() <= 1.0

    # Slight perturbation to avoid inf PSNR
    pred = gt + 1e-3
    psnr = compute_psnr(gt, pred)
    ssim = compute_ssim(gt, pred)
    assert (psnr > 55.0).all()
    assert (ssim > 0.99).all()


def test_lod_selection_modes_cpu():
    # 3 levels: voxel sizes 0.4, 0.2, 0.1 at depth=2.0
    n_per = 10
    means = torch.zeros(3 * n_per, 3)
    means[:, 2] = 2.0
    levels = torch.cat([torch.full((n_per,), l, dtype=torch.long) for l in range(3)])
    voxel_sizes = torch.tensor([0.4, 0.2, 0.1])
    sg = SceneGaussians(
        means=means,
        opacities=torch.ones(3 * n_per),
        harmonics=torch.zeros(3 * n_per, 3, 1),
        scales=torch.ones(3 * n_per, 3) * 0.1,
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3 * n_per, 1),
        levels=levels,
        voxel_sizes=voxel_sizes,
    )
    ext = torch.eye(4)
    # At f_px = 10 -> footprint = 2.0 / 10 = 0.2 -> should pick level 1 (voxel_size=0.2)
    k_px = torch.tensor([[10.0, 0.0, 32.0], [0.0, 10.0, 32.0], [0.0, 0.0, 1.0]])
    sel_fp = select_lod_gaussians(sg, ext, k_px, lod="footprint", footprint_k=1.0)
    assert sel_fp.num_gaussians == n_per
    assert (sel_fp.levels == 1).all()

    # At f_px = 5 -> footprint = 0.4 -> level 0
    k_px_coarse = torch.tensor([[5.0, 0.0, 16.0], [0.0, 5.0, 16.0], [0.0, 0.0, 1.0]])
    sel_coarse = select_lod_gaussians(sg, ext, k_px_coarse, lod="footprint", footprint_k=1.0)
    assert (sel_coarse.levels == 0).all()

    # Distance rule vs distance_tuned
    sel_dist = select_lod_gaussians(sg, ext, k_px, lod="distance", dist_ref=4.0, scale=0.5)
    sel_tuned = select_lod_gaussians(sg, ext, k_px, lod="distance_tuned", dist_ref=4.0, scale=0.5)
    assert (sel_dist.levels == 1).all()
    assert (sel_tuned.levels == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for rasterization tests")
@pytest.mark.parametrize("screen_filter", ["dilation", "mip"])
def test_constant_color_scene_identical_across_scales(screen_filter):
    """Task 0.6 core invariant: a constant-color scene renders identically at 1/4x..4x."""
    rgb = (0.35, 0.55, 0.75)
    sg, ext, k_norm, near, far = _make_constant_color_wall(rgb=rgb, device="cuda")
    gt_1x = torch.tensor(rgb, device="cuda").view(1, 3, 1, 1).expand(1, 3, 64, 64).clone()

    results, renders = evaluate_scene_multiscale(
        gaussians=sg,
        target_gt_1x=gt_1x,
        extrinsics_c2w=ext,
        intrinsics_norm=k_norm,
        near=near,
        far=far,
        scales=STANDARD_SCALES,
        screen_filter=screen_filter,
        lod="all",
        return_renders=True,
    )

    assert renders is not None
    expected = torch.tensor(rgb).view(1, 3, 1, 1)
    for s in STANDARD_SCALES:
        img = renders[s]
        h_exp = int(round(64 * s))
        assert img.shape == (1, 3, h_exp, h_exp)
        # Every pixel at every scale should match the constant RGB color closely.
        max_err = (img - expected).abs().max().item()
        assert max_err < 0.02, f"Scale {s} ({screen_filter}) max_err={max_err:.4f}"
        assert results[s].psnr > 40.0, f"Scale {s} ({screen_filter}) PSNR={results[s].psnr:.2f}"
        assert results[s].ssim > 0.99, f"Scale {s} ({screen_filter}) SSIM={results[s].ssim:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for rasterization tests")
def test_supersample_downsample_control():
    rgb = (0.35, 0.55, 0.75)
    sg, ext, k_norm, near, far = _make_constant_color_wall(rgb=rgb, device="cuda")
    gt_1x = torch.tensor(rgb, device="cuda").view(1, 3, 1, 1).expand(1, 3, 64, 64).clone()
    ss = evaluate_supersample_control(
        gaussians=sg,
        target_gt_1x=gt_1x,
        extrinsics_c2w=ext,
        intrinsics_norm=k_norm,
        near=near,
        far=far,
        zoom_out_scales=(0.25, 0.5),
        screen_filter="dilation",
    )
    for s in (0.25, 0.5):
        assert ss[s].psnr > 40.0
        assert ss[s].render_fps > 0.0
        assert ss[s].gt_type == "supersample_1x_area"
