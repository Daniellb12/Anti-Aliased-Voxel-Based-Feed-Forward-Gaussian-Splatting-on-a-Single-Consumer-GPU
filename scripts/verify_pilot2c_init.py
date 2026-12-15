"""Verify Pilot 2c (native-anchored pyramid) step-0 1x parity against flat_IN on 1 batch.

Parity criterion:
  - 1x PSNR within 0.01 dB of flat_IN
  - >= 99% of native Gaussians have weight == 1.0 at 1x
  - Report max_abs and mean_abs diff (do not require < 1e-4 since regions seen from >2x
    farther than their best context view legitimately hand off to the coarse parent)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VS = str((REPO_ROOT / "third_party" / "volsplat").resolve())
if _VS not in sys.path:
    sys.path.insert(0, _VS)

from eval.metrics import compute_psnr
from scripts.train_phase2 import RE10KTrainDataset, _build_volsplat_model, _move_to_cuda
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.lod import compute_native_anchored_weights_for_view
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter, convert_mbn_to_instance_norm


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--flat_ckpt", default="outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt")
    p.add_argument("--pyramid_cfg", default="configs/p3_pilot_native_032.yaml")
    args = p.parse_args()

    flat_ckpt = torch.load(args.flat_ckpt, map_location="cpu", weights_only=False)
    pyr_cfg = yaml.safe_load(Path(args.pyramid_cfg).read_text(encoding="utf-8"))
    volsplat_root = Path(pyr_cfg.get("volsplat_root", "third_party/volsplat"))
    filter_spec = Phase2FilterSpec.from_dict(flat_ckpt["filter_spec"])

    ds = RE10KTrainDataset(
        dataset_root=Path(pyr_cfg["dataset_root"]),
        image_size=256,
        num_context_views=4,
        num_target_views=4,
        min_context_gap=20,
        max_context_gap=50,
        seed=111123,
    )
    batch_raw = next(iter(DataLoader(ds, batch_size=1, num_workers=0)))

    def _build_and_render(octree_cfg: OctreeConfig, copy_native: bool):
        model = _build_volsplat_model(volsplat_root=volsplat_root, ckpt_path=Path(args.flat_ckpt), use_recompute=False)
        convert_mbn_to_instance_norm(model.encoder.spare_unet)
        model.load_state_dict(flat_ckpt["state_dict"], strict=False)
        apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
        model.eval()

        adapter = ScaleOctreeVolSplatAdapter(model, octree_cfg, filter_spec)
        p3_sd = flat_ckpt["phase3_state_dict"]
        if not copy_native:
            adapter.level_embedding.load_state_dict(p3_sd["level_embedding"])
            adapter.level_scale_bias.copy_(p3_sd["level_scale_bias"].to(adapter.level_scale_bias.device))
            adapter.level_out_scale.copy_(p3_sd["level_out_scale"].to(adapter.level_out_scale.device))
        else:
            adapter.level_embedding.weight[-1].copy_(p3_sd["level_embedding"]["weight"][0].to(adapter.level_embedding.weight.device))
            adapter.level_scale_bias[-1].copy_(p3_sd["level_scale_bias"][0].to(adapter.level_scale_bias.device))
            adapter.level_out_scale[-1].copy_(p3_sd["level_out_scale"][0].to(adapter.level_out_scale.device))
        adapter.score_head.load_state_dict(p3_sd["score_head"])
        adapter.eval()

        batch = _move_to_cuda(batch_raw)
        batch = model.data_shim(batch)
        ctx, tgt = batch["context"], batch["target"]
        gt_1x = tgt["image"]
        scene = adapter.encode_octree(ctx, training=False)
        rgb_1x, cnt_1x = adapter.render_cut(
            scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256), rule="footprint", soft=True
        )
        rgb_q, cnt_q = adapter.render_cut(
            scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (64, 64), rule="footprint", soft=True
        )
        v_t = gt_1x.shape[1]
        psnr_1x = float(
            compute_psnr(gt_1x.reshape(v_t, 3, 256, 256), rgb_1x.clamp(0, 1).reshape(v_t, 3, 256, 256)).mean().item()
        )

        frac_nat_w1 = 1.0
        if copy_native:
            fracs = []
            for vi in range(v_t):
                ws = compute_native_anchored_weights_for_view(
                    per_level_means=[g["means"] for g in scene.per_level_gs],
                    per_level_parent_idx=scene.per_level_parent_idx,
                    native_parent_level=scene.native_parent_level,
                    native_parent_voxel_size=scene.native_parent_voxel_size,
                    native_nu_hat=scene.native_nu_hat,
                    voxel_sizes=scene.voxel_sizes,
                    extrinsics_c2w=tgt["extrinsics"][0, vi],
                    intrinsics_norm=tgt["intrinsics"][0, vi],
                    image_hw=(256, 256),
                    rule="footprint",
                    soft=True,
                    blend_width=octree_cfg.blend_width,
                )
                fracs.append(float((ws[-1] >= 1.0 - 1e-6).float().mean().item()))
            frac_nat_w1 = sum(fracs) / len(fracs)

        return rgb_1x.cpu(), cnt_1x, cnt_q, scene.stats["counts_per_level"], psnr_1x, frac_nat_w1

    flat_oct = OctreeConfig(**flat_ckpt["octree_cfg"])
    pyr_oct = OctreeConfig(
        voxel_sizes=tuple(float(x) for x in pyr_cfg["voxel_sizes"]),
        nyquist_k=float(pyr_cfg.get("nyquist_k", 0.5)),
        gate_mode=str(pyr_cfg.get("gate_mode", "nyquist_only")),  # type: ignore[arg-type]
        score_threshold=float(pyr_cfg.get("score_threshold", 0.0)),
        max_total_voxels_mult=float(pyr_cfg.get("max_total_voxels_mult", 1.0)),
        scale_floor_c=float(pyr_cfg.get("scale_floor_c", 0.15)),
        offset_mult=float(pyr_cfg.get("offset_mult", 0.5)),
        blend_width=float(pyr_cfg.get("blend_width", 1.0)),
        native_anchored=True,
    )

    rgb_flat, cnt_flat, _, vox_flat, psnr_flat, _ = _build_and_render(flat_oct, copy_native=False)
    torch.cuda.empty_cache()
    rgb_pyr, cnt_pyr, cnt_pyr_q, vox_pyr, psnr_pyr, frac_nat_w1 = _build_and_render(pyr_oct, copy_native=True)

    diff = (rgb_flat - rgb_pyr).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    psnr_diff = abs(psnr_flat - psnr_pyr)
    print(f"flat_IN 1x: vox={vox_flat}, ren_1x={cnt_flat}, PSNR_1x={psnr_flat:.4f} dB")
    print(f"pyr_2c  1x: vox={vox_pyr}, ren_1x={cnt_pyr}, ren_0.25x={cnt_pyr_q}, PSNR_1x={psnr_pyr:.4f} dB")
    print(
        f"Step-0 1x parity: |dPSNR|={psnr_diff:.5f} dB (<=0.01), "
        f"native_w1_frac={frac_nat_w1*100:.2f}% (>=99%), "
        f"max_abs={max_diff:.6e}, mean_abs={mean_diff:.6e}"
    )
    assert psnr_diff <= 0.01, f"1x PSNR diff {psnr_diff:.5f} dB exceeds 0.01 dB"
    assert frac_nat_w1 >= 0.99, f"Native weight==1 fraction {frac_nat_w1*100:.2f}% < 99%"
    print("PASS: Pilot 2c step-0 1x parity criterion satisfied!")


if __name__ == "__main__":
    main()
