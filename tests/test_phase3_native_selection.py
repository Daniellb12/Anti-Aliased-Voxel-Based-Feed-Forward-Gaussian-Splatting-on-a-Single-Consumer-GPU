"""Bottom-up partition-consistent LOD weighting tests for native-anchored pyramids."""

import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ssplat.hierarchy.lod import compute_native_anchored_weights_for_view


def _cam():
    c2w = torch.eye(4)
    K = torch.tensor([[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
    return c2w, K


def test_partition_of_unity_random_footprints_two_levels():
    """For random footprints, every parent's weight + mean weight of its native children == 1, all in [0, 1]."""
    torch.manual_seed(42)
    c2w, K = _cam()
    n_parents = 50
    n_children = 400
    v_parent = 0.032

    parent_idx = torch.randint(0, n_parents, (n_children,), dtype=torch.long)
    # Ensure every parent has >= 1 child
    parent_idx[:n_parents] = torch.arange(n_parents, dtype=torch.long)

    # Random depths spanning near, mid, and far footprints
    z_nat = torch.exp(torch.empty(n_children).uniform_(math.log(0.2), math.log(20.0)))
    means_nat = torch.stack([torch.zeros(n_children), torch.zeros(n_children), z_nat], dim=-1)
    means_coarse = torch.zeros((n_parents, 3))
    means_coarse[:, 2] = 2.0

    # Random context sampling frequencies nu_hat
    nu_hat = torch.exp(torch.empty(n_children).uniform_(math.log(20.0), math.log(500.0)))
    parent_level = torch.zeros(n_children, dtype=torch.long)
    parent_vs = torch.full((n_children,), v_parent, dtype=torch.float32)

    for hw in [(64, 64), (128, 128), (256, 256)]:
        for soft in (True, False):
            w_coarse, w_nat = compute_native_anchored_weights_for_view(
                per_level_means=[means_coarse, means_nat],
                per_level_parent_idx=[None, parent_idx],
                native_parent_level=parent_level,
                native_parent_voxel_size=parent_vs,
                native_nu_hat=nu_hat,
                voxel_sizes=(v_parent, 0.001),
                extrinsics_c2w=c2w,
                intrinsics_norm=K,
                image_hw=hw,
                rule="footprint",
                soft=soft,
                blend_width=1.0,
            )
            assert (w_coarse >= 0.0).all() and (w_coarse <= 1.0).all()
            assert (w_nat >= 0.0).all() and (w_nat <= 1.0).all()

            for p in range(n_parents):
                ch_w = w_nat[parent_idx == p].mean()
                assert math.isclose(float(w_coarse[p] + ch_w), 1.0, abs_tol=1e-5)


def test_threshold_respects_max_of_2_over_nu_and_parent_voxel_size():
    """Nearby surfaces at 1/4x (fp ~0.02 < v_parent=0.032) must stay on native (w_nat == 1)."""
    c2w, K = _cam()
    # At 64x64 with K[0,0]=0.5 -> f=32 px. Depth z=0.64 -> target footprint = 0.02 < v_parent=0.032.
    # Even if 2/nu_hat = 0.005 (very fine), T_i = max(0.005, 0.032) = 0.032 -> native must stay 1.0!
    means_nat = torch.tensor([[0.0, 0.0, 0.64], [0.0, 0.0, 2.56]])  # fp = 0.02 and fp = 0.08
    means_coarse = torch.tensor([[0.0, 0.0, 0.64], [0.0, 0.0, 2.56]])
    parent_idx = torch.tensor([0, 1], dtype=torch.long)
    nu_hat = torch.tensor([400.0, 400.0])  # 2/nu_hat = 0.005
    w_coarse, w_nat = compute_native_anchored_weights_for_view(
        per_level_means=[means_coarse, means_nat],
        per_level_parent_idx=[None, parent_idx],
        native_parent_level=torch.zeros(2, dtype=torch.long),
        native_parent_voxel_size=torch.full((2,), 0.032),
        native_nu_hat=nu_hat,
        voxel_sizes=(0.032, 0.001),
        extrinsics_c2w=c2w,
        intrinsics_norm=K,
        image_hw=(64, 64),
        rule="footprint",
        soft=True,
        blend_width=1.0,
    )
    # Near point (fp=0.02 < 0.032): native stays 1.0, coarse parent is 0.0
    assert math.isclose(float(w_nat[0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(w_coarse[0]), 0.0, abs_tol=1e-6)
    # Far point (fp=0.08 > 2*0.032=0.064): native fades to 0.0, coarse parent takes over at 1.0
    assert math.isclose(float(w_nat[1]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(w_coarse[1]), 1.0, abs_tol=1e-6)
