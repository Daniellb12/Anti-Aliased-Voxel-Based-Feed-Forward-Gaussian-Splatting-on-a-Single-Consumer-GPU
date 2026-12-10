"""Task 2.4: Unit tests for Phase 2 filter modules (`mip2d.py` and `bandlimit3d.py`).

Tests required by Plan 3:
1. `nu_hat` is scale-invariant under a global scene rescale (p -> lambda * p, t -> lambda * t,
   voxel_size -> lambda * voxel_size): `nu_hat' == nu_hat / lambda`, so
   `(sigma_s / nu_hat') == lambda * (sigma_s / nu_hat)` and `s_reg' == lambda * s_reg`.
2. A Gaussian seen by zero context views receives the voxel-size (or geometric) fallback bound,
   never NaN or Inf.
3. Stop-gradient through `nu_hat` (no gradient to `means` via `nu_hat`), while clean gradients
   flow to predicted residual scales `scales` and opacities.
4. `opacity_balancing` clamps opacities <= opacity_cap (0.6), applies scale-invariant determinant
   attenuation, and respects `tau_alpha_train` vs `tau_alpha_test`.
5. `render_mip2d_batched` (CUDA): forward + backward gradient flow through means, scales,
   rotations_xyzw, opacities, and harmonics, plus exact parity with `eval/multiscale.py`.
"""

from __future__ import annotations

import math

import pytest
import torch

from ssplat.filters.bandlimit3d import (
    BandLimit3DConfig,
    apply_bandlimit_3d,
    compute_sampling_frequency,
)
from ssplat.filters.mip2d import render_mip2d_batched, xyzw_to_wxyz


def _make_synthetic_cameras(device: str = "cpu"):
    # Two cameras looking along +z from x = -0.5 and x = +0.5
    c2w = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    c2w[0, 0, 3] = -0.5
    c2w[1, 0, 3] = 0.5
    k_norm = torch.tensor(
        [
            [[0.8, 0.0, 0.5], [0.0, 0.8, 0.5], [0.0, 0.0, 1.0]],
            [[0.8, 0.0, 0.5], [0.0, 0.8, 0.5], [0.0, 0.0, 1.0]],
        ],
        device=device,
        dtype=torch.float32,
    )
    return c2w.unsqueeze(0), k_norm.unsqueeze(0)  # [1, 2, 4, 4], [1, 2, 3, 3]


@pytest.mark.parametrize("lam", [0.1, 0.5, 2.5, 10.0])
def test_nu_hat_scale_invariance_global_rescale(lam: float):
    """Global scene rescale p -> lam*p, t -> lam*t, voxel_size -> lam*voxel_size:
    nu_hat' = nu_hat / lam, s_reg' = lam * s_reg, opacity_attenuation' = opacity_attenuation.
    """
    torch.manual_seed(0)
    c2w, k_norm = _make_synthetic_cameras()
    # Mix of visible points (in front of cameras) and invisible points (behind cameras)
    means = torch.tensor(
        [[[0.0, 0.0, 2.0], [0.3, -0.2, 4.0], [-0.4, 0.1, 1.5], [0.0, 0.0, -5.0], [100.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    scales = torch.full((1, 5, 3), 0.005)
    opacities = torch.tensor([[0.9, 0.4, 0.8, 0.7, 0.3]])
    voxel_size = 0.01

    cfg = BandLimit3DConfig(sigma_s=0.2, opacity_balancing=True)
    s_reg_1, op_1, nu_1 = apply_bandlimit_3d(
        means, scales, opacities, c2w, k_norm, (256, 256), cfg, fallback_voxel_size=voxel_size, training=True
    )

    # Apply global scene rescale by lam
    c2w_s = c2w.clone()
    c2w_s[:, :, :3, 3] = c2w_s[:, :, :3, 3] * lam
    means_s = means * lam
    scales_s = scales * lam

    s_reg_2, op_2, nu_2 = apply_bandlimit_3d(
        means_s, scales_s, opacities, c2w_s, k_norm, (256, 256), cfg, fallback_voxel_size=voxel_size * lam, training=True
    )

    # Dimensionless nu_hat * lam == nu_hat_orig (and s_reg_scaled == lam * s_reg_orig)
    assert torch.allclose(nu_2 * lam, nu_1, rtol=1e-5, atol=1e-6)
    assert torch.allclose(s_reg_2, s_reg_1 * lam, rtol=1e-5, atol=1e-6)
    assert torch.allclose(op_2, op_1, rtol=1e-5, atol=1e-6)


def test_zero_view_fallback_never_nan():
    """Gaussians seen by 0 context views get finite voxel-size / geometric fallback, never NaN/Inf."""
    c2w, k_norm = _make_synthetic_cameras()
    # All points strictly behind cameras or way outside frustum
    means = torch.tensor(
        [[[0.0, 0.0, -3.0], [50.0, 50.0, 1.0], [-50.0, 0.0, 0.5], [0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    scales = torch.full((1, 4, 3), 0.002)
    opacities = torch.full((1, 4), 0.5)

    # Case A: explicit voxel-size fallback
    voxel_size = 0.02
    nu_a, vis_a = compute_sampling_frequency(
        means, c2w, k_norm, (256, 256), sigma_s=0.2, fallback_voxel_size=voxel_size
    )
    assert (vis_a == 0).all()
    assert torch.isfinite(nu_a).all() and (nu_a > 0).all()
    assert torch.allclose(0.2 / nu_a, torch.full_like(nu_a, voxel_size), rtol=1e-5)

    # Case B: no explicit voxel_size (geometric fallback when zero points visible)
    nu_b, vis_b = compute_sampling_frequency(
        means, c2w, k_norm, (256, 256), sigma_s=0.2, fallback_voxel_size=None
    )
    assert (vis_b == 0).all()
    assert torch.isfinite(nu_b).all() and (nu_b > 0).all()

    cfg = BandLimit3DConfig(sigma_s=0.2, opacity_balancing=True)
    s_reg, op_out, _ = apply_bandlimit_3d(
        means, scales, opacities, c2w, k_norm, (256, 256), cfg, fallback_voxel_size=voxel_size
    )
    assert torch.isfinite(s_reg).all() and torch.isfinite(op_out).all()


def test_stop_gradient_through_nu_hat_and_grad_to_scales():
    """Stop-gradient through nu_hat: means.grad via bandlimit3d must be None/zero, while scales gets grad."""
    c2w, k_norm = _make_synthetic_cameras()
    means = torch.tensor([[[0.0, 0.0, 2.0], [0.2, 0.1, 3.0]]], requires_grad=True)
    scales = torch.tensor([[[0.01, 0.02, 0.015], [0.005, 0.008, 0.012]]], requires_grad=True)
    opacities = torch.tensor([[0.5, 0.8]], requires_grad=True)

    cfg = BandLimit3DConfig(sigma_s=0.2, opacity_balancing=True)
    s_reg, op_out, nu_hat = apply_bandlimit_3d(
        means, scales, opacities, c2w, k_norm, (256, 256), cfg, fallback_voxel_size=0.01
    )
    assert not nu_hat.requires_grad
    loss = s_reg.sum() + op_out.sum()
    loss.backward()

    assert means.grad is None
    assert scales.grad is not None and torch.isfinite(scales.grad).all() and (scales.grad.abs() > 0).any()
    assert opacities.grad is not None and torch.isfinite(opacities.grad).all()
    assert (op_out <= cfg.opacity_cap + 1e-6).all()


def test_opacity_balancing_train_vs_test_tau():
    c2w, k_norm = _make_synthetic_cameras()
    means = torch.tensor([[[0.0, 0.0, 4.0]]])
    # Tiny needle scale so ratio << 0.1
    scales = torch.tensor([[[1e-4, 1e-4, 1e-4]]])
    opacities = torch.tensor([[0.95]])
    cfg = BandLimit3DConfig(sigma_s=0.2, opacity_balancing=True, opacity_cap=0.6, tau_alpha_train=0.1, tau_alpha_test=0.001)

    _, op_train, _ = apply_bandlimit_3d(means, scales, opacities, c2w, k_norm, (256, 256), cfg, training=True)
    _, op_test, _ = apply_bandlimit_3d(means, scales, opacities, c2w, k_norm, (256, 256), cfg, training=False)
    assert math.isclose(op_train.item(), 0.6 * 0.1, rel_tol=1e-4)
    assert math.isclose(op_test.item(), 0.6 * 0.001, rel_tol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for gsplat mip2d test")
def test_mip2d_forward_and_backward_cuda():
    torch.manual_seed(0)
    device = "cuda"
    n = 64
    means = (torch.randn(1, n, 3, device=device) * 0.3 + torch.tensor([0.0, 0.0, 2.5], device=device)).requires_grad_(True)
    scales = (torch.rand(1, n, 3, device=device) * 0.05 + 0.02).requires_grad_(True)
    rots_raw = torch.randn(1, n, 4, device=device)
    rots_xyzw = (rots_raw / rots_raw.norm(dim=-1, keepdim=True)).detach().requires_grad_(True)
    opacities = (torch.rand(1, n, device=device) * 0.5 + 0.3).requires_grad_(True)
    harmonics = (torch.randn(1, n, 3, 9, device=device) * 0.2).requires_grad_(True)

    c2w, k_norm = _make_synthetic_cameras(device=device)
    near = torch.full((1, 2), 0.5, device=device)
    far = torch.full((1, 2), 100.0, device=device)

    img = render_mip2d_batched(
        means=means,
        scales=scales,
        rotations_xyzw=rots_xyzw,
        opacities=opacities,
        harmonics=harmonics,
        extrinsics_c2w=c2w,
        intrinsics_norm=k_norm,
        near=near,
        far=far,
        image_shape=(64, 64),
        eps2d=0.3,
        rasterize_mode="antialiased",
    )
    assert img.shape == (1, 2, 3, 64, 64)
    assert torch.isfinite(img).all()

    loss = (img - 0.5).pow(2).mean()
    loss.backward()
    for name, t in [("means", means), ("scales", scales), ("rots", rots_xyzw), ("opacities", opacities), ("harmonics", harmonics)]:
        assert t.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(t.grad).all(), f"Non-finite grad for {name}"
        assert t.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_freeze_bn_running_stats_keeps_affine_trainable():
    from ssplat.filters.volsplat_adapter import freeze_bn_running_stats

    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
    )
    net.train()
    bn = net[1]
    bn.running_mean.fill_(1.5)
    bn.running_var.fill_(2.5)
    mean_before = bn.running_mean.clone()
    var_before = bn.running_var.clone()

    n_frozen = freeze_bn_running_stats(net)
    assert n_frozen == 1
    assert not bn.training
    assert net[0].training

    x = torch.randn(2, 3, 16, 16) * 10.0 + 5.0
    out = net(x)
    out.pow(2).mean().backward()

    # Running stats must NOT change
    assert torch.equal(bn.running_mean, mean_before)
    assert torch.equal(bn.running_var, var_before)
    # Affine parameters must still receive gradients
    assert bn.weight.grad is not None and bn.weight.grad.abs().sum().item() > 0
    assert bn.bias.grad is not None and bn.bias.grad.abs().sum().item() > 0

