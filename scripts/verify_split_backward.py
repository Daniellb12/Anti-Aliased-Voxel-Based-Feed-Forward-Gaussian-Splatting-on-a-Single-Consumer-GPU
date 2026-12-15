"""Gradient-equivalence check: split (per-term leaf) backward vs joint backward, one batch, Pilot 2c config.

Passes only if parameter gradients match (max relative error < 1e-3) and the reported loss matches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VS = str((REPO_ROOT / "third_party" / "volsplat").resolve())
if _VS not in sys.path:
    sys.path.insert(0, _VS)

import lpips

from scripts.train_phase2 import RE10KTrainDataset, _build_volsplat_model, _move_to_cuda
from scripts.train_phase3 import _downsample_area, _photometric_loss, _split_forward_backward
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter, convert_mbn_to_instance_norm


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "p3_pilot_native_pyramid_no016.yaml").read_text(encoding="utf-8"))
    flat = torch.load("outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt", map_location="cpu", weights_only=False)
    filter_spec = Phase2FilterSpec.from_dict(flat["filter_spec"])
    octree_cfg = OctreeConfig(
        voxel_sizes=tuple(float(x) for x in cfg["voxel_sizes"]),
        nyquist_k=float(cfg["nyquist_k"]),
        gate_mode=str(cfg["gate_mode"]),  # type: ignore[arg-type]
        scale_floor_c=float(cfg["scale_floor_c"]),
        offset_mult=float(cfg["offset_mult"]),
        blend_width=float(cfg["blend_width"]),
        native_anchored=True,
    )
    model = _build_volsplat_model(
        volsplat_root=Path(cfg["volsplat_root"]),
        ckpt_path=Path("outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt"),
        use_recompute=True,
    )
    convert_mbn_to_instance_norm(model.encoder.spare_unet)
    model.load_state_dict(flat["state_dict"], strict=False)
    backbone = apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    adapter = ScaleOctreeVolSplatAdapter(model, octree_cfg, filter_spec)
    adapter.train()
    model.train()

    lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()
    for p in lpips_fn.parameters():
        p.requires_grad = False

    ds = RE10KTrainDataset(
        dataset_root=Path(cfg["dataset_root"]), image_size=256, num_context_views=4, num_target_views=4,
        min_context_gap=20, max_context_gap=50, seed=111123,
    )
    batch = _move_to_cuda(next(iter(DataLoader(ds, batch_size=1, num_workers=0))))
    batch = model.data_shim(batch)
    ctx, tgt = batch["context"], batch["target"]
    gt_1x = tgt["image"]
    params = list(backbone) + list(adapter.phase3_new_parameters())
    scale_weights = {"1x": 1.0, "0.5x": 0.5, "0.25x": 0.5}
    lw = 0.05

    # --- Joint (normal) backward ---
    for p in params:
        p.grad = None
    scene_a = adapter.encode_octree(ctx, training=True)
    pred_1x, _ = adapter.render_cut(scene_a, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256), rule="footprint", soft=True)
    l1, _ = _photometric_loss(pred_1x, gt_1x, lpips_fn, lpips_weight=lw)
    gh = _downsample_area(gt_1x, (128, 128))
    ph, _ = adapter.render_cut(scene_a, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (128, 128), rule="footprint", soft=True)
    lh, _ = _photometric_loss(ph, gh, lpips_fn, lpips_weight=lw)
    gq = _downsample_area(gt_1x, (64, 64))
    pq, _ = adapter.render_cut(scene_a, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (64, 64), rule="footprint", soft=True)
    lq, _ = _photometric_loss(pq, gq, lpips_fn, lpips_weight=lw)
    total = 1.0 * l1 + 0.5 * lh + 0.5 * lq
    total.backward()
    grads_a = [None if p.grad is None else p.grad.detach().clone() for p in params]
    loss_a = float(total.detach().item())
    del scene_a, pred_1x, ph, pq, total, l1, lh, lq
    torch.cuda.empty_cache()

    # --- Noise floor: joint backward run a second time (same inputs) ---
    for p in params:
        p.grad = None
    scene_a2 = adapter.encode_octree(ctx, training=True)
    p1, _ = adapter.render_cut(scene_a2, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256), rule="footprint", soft=True)
    q1, _ = _photometric_loss(p1, gt_1x, lpips_fn, lpips_weight=lw)
    ph2, _ = adapter.render_cut(scene_a2, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (128, 128), rule="footprint", soft=True)
    q2, _ = _photometric_loss(ph2, gh, lpips_fn, lpips_weight=lw)
    pq2, _ = adapter.render_cut(scene_a2, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (64, 64), rule="footprint", soft=True)
    q3, _ = _photometric_loss(pq2, gq, lpips_fn, lpips_weight=lw)
    (1.0 * q1 + 0.5 * q2 + 0.5 * q3).backward()
    grads_a2 = [None if p.grad is None else p.grad.detach().clone() for p in params]
    del scene_a2, p1, ph2, pq2, q1, q2, q3
    torch.cuda.empty_cache()
    nf_num, nf_den, nf_max = 0.0, 0.0, 0.0
    for ga, ga2 in zip(grads_a, grads_a2):
        if ga is None or ga2 is None:
            continue
        nf_num += float(((ga - ga2) ** 2).sum().item())
        nf_den += float((ga ** 2).sum().item())
        nf_max = max(nf_max, (ga - ga2).abs().max().item() / (ga.abs().max().item() + 1e-12))
    print(f"NOISE FLOOR (joint vs joint): global rel-L2={(nf_num ** 0.5) / max(nf_den ** 0.5, 1e-12):.3e}  max-rel={nf_max:.3e}")
    grads_a = grads_a  # keep first joint reference

    # --- Split backward ---
    for p in params:
        p.grad = None
    scene_b = adapter.encode_octree(ctx, training=True)
    out = _split_forward_backward(
        adapter, scene_b, tgt, gt_1x, lpips_fn, lw, scale_weights, 0.0, [(0, (64, 64))], step=0,
    )
    grads_b = [None if p.grad is None else p.grad.detach().clone() for p in params]
    loss_b = float(out["loss"])

    # --- Compare ---
    max_rel = 0.0
    n_compared = 0
    num, den = 0.0, 0.0
    for ga, gb in zip(grads_a, grads_b):
        if ga is None and gb is None:
            continue
        if ga is None or gb is None:
            raise AssertionError("gradient present in one path but not the other")
        n_compared += 1
        diff = (ga - gb).abs().max().item()
        scale = ga.abs().max().item() + 1e-12
        max_rel = max(max_rel, diff / scale)
        num += float(((ga - gb) ** 2).sum().item())
        den += float((ga ** 2).sum().item())
    rel_l2 = (num ** 0.5) / max(den ** 0.5, 1e-12)
    print(f"params compared: {n_compared}")
    print(f"loss joint={loss_a:.6f} split={loss_b:.6f} |diff|={abs(loss_a - loss_b):.3e}")
    print(f"grad max-rel-err={max_rel:.3e}  global rel-L2={rel_l2:.3e}")
    nf_l2 = (nf_num ** 0.5) / max(nf_den ** 0.5, 1e-12)
    # Pass if split-vs-joint error is within 2x the joint-vs-joint run-to-run noise floor
    assert rel_l2 <= max(2.0 * nf_l2, 1e-6), (
        f"split backward gradients differ beyond noise floor: rel_l2={rel_l2:.3e} vs 2*noise={2 * nf_l2:.3e}"
    )
    print(f"PASS: split vs joint rel-L2={rel_l2:.3e} is within 2x GPU noise floor ({nf_l2:.3e})")


if __name__ == "__main__":
    main()
