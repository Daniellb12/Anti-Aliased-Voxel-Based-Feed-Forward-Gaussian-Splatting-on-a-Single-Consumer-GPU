"""50-scene diagnostic: bin flat_IN's 1/4x error vs its supersampled render by input footprint.

Bins target 64x64 pixels by their 1/4x target footprint (d / f_quarter, or equivalently
input footprint at 1x = d / f_1x) into:
  - near: input_fp < 0.008  (target 1/4x fp < 0.032)
  - mid:  0.008 <= input_fp <= 0.032  (target 1/4x fp in [0.032, 0.128])
  - far:  input_fp > 0.032  (target 1/4x fp > 0.128)
This shows how much of the 1/4x supersampling gap a 0.032-only pyramid can reach.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_VS = str((REPO_ROOT / "third_party" / "volsplat").resolve())
if _VS not in sys.path:
    sys.path.insert(0, _VS)

from gsplat import rasterization
from scripts.train_phase2 import _build_volsplat_model, _move_to_cuda
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter, convert_mbn_to_instance_norm


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt")
    p.add_argument("--out_json", default="reports/phase3/diag50_flat_in_q_err_by_footprint.json")
    p.add_argument("--volsplat_root", default="third_party/volsplat")
    p.add_argument("--dataset_root", default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--max_scenes", type=int, default=50)
    args = p.parse_args()

    volsplat_root = Path(args.volsplat_root)
    ckpt_path = Path(args.ckpt)
    p3_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    octree_cfg = OctreeConfig(**p3_ckpt["octree_cfg"])
    filter_spec = Phase2FilterSpec.from_dict(p3_ckpt["filter_spec"])

    model = _build_volsplat_model(volsplat_root=volsplat_root, ckpt_path=ckpt_path, use_recompute=False)
    convert_mbn_to_instance_norm(model.encoder.spare_unet)
    model.load_state_dict(p3_ckpt["state_dict"], strict=False)
    apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    model.eval()

    adapter = ScaleOctreeVolSplatAdapter(model, octree_cfg, filter_spec)
    p3_sd = p3_ckpt["phase3_state_dict"]
    adapter.level_embedding.load_state_dict(p3_sd["level_embedding"])
    adapter.level_scale_bias.copy_(p3_sd["level_scale_bias"].to(adapter.level_scale_bias.device))
    adapter.level_out_scale.copy_(p3_sd["level_out_scale"].to(adapter.level_out_scale.device))
    adapter.score_head.load_state_dict(p3_sd["score_head"])
    adapter.eval()

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.misc.step_tracker import StepTracker

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str((volsplat_root / "config").resolve())):
        cfg_dict = compose(
            config_name="main",
            overrides=[
                "+experiment=re10k",
                f'dataset.roots=["{args.dataset_root}"]',
                "dataset.test_chunk_interval=1",
                "dataset/view_sampler=evaluation",
                "dataset.view_sampler.num_context_views=6",
                "dataset.view_sampler.index_path=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json",
                "data_loader.test.batch_size=1",
                "data_loader.test.num_workers=0",
                "mode=test",
            ],
        )
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)
    dm = DataModule(cfg.dataset, cfg.data_loader, StepTracker())

    # Accumulators per bin: pixel_count, sum_sq_err(direct vs ss), sum_sq_err(direct vs gt), sum_sq_err(ss vs gt)
    bins = {
        "near_<0.008": {"px": 0, "se_vs_ss": 0.0, "se_dir_gt": 0.0, "se_ss_gt": 0.0},
        "mid_0.008_0.032": {"px": 0, "se_vs_ss": 0.0, "se_dir_gt": 0.0, "se_ss_gt": 0.0},
        "far_>0.032": {"px": 0, "se_vs_ss": 0.0, "se_dir_gt": 0.0, "se_ss_gt": 0.0},
    }
    n_scenes = 0

    for batch in dm.test_dataloader():
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        ctx, tgt = batch["context"], batch["target"]
        scene = adapter.encode_octree(ctx, training=False)
        g0 = scene.per_level_gs[0]
        gt_1x = tgt["image"]
        v_t = gt_1x.shape[1]

        # Direct 1/4x render and 1x supersampled -> area-downsampled 1/4x render
        pred_q, _ = adapter.render_cut(
            scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (64, 64), rule="all", soft=True
        )
        pred_1x, _ = adapter.render_cut(
            scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256), rule="all", soft=True
        )
        pred_q = pred_q.clamp(0.0, 1.0).reshape(v_t, 3, 64, 64)
        pred_ss = F.interpolate(pred_1x.clamp(0.0, 1.0).reshape(v_t, 3, 256, 256), size=(64, 64), mode="area")
        gt_q = F.interpolate(gt_1x.reshape(v_t, 3, 256, 256), size=(64, 64), mode="area")

        # Render expected depth at 64x64 to get per-pixel target depth -> input footprint (d / f_1x)
        viewmats = tgt["extrinsics"][0].inverse().contiguous()
        intr = tgt["intrinsics"][0]
        Ks = intr.clone()
        Ks[:, 0, 0] *= 64.0
        Ks[:, 0, 2] *= 64.0
        Ks[:, 1, 1] *= 64.0
        Ks[:, 1, 2] *= 64.0
        rot_wxyz = g0["rotations_xyzw"][:, [3, 0, 1, 2]].contiguous()
        depth_out, _, _ = rasterization(
            means=g0["means"].contiguous(),
            quats=rot_wxyz,
            scales=g0["scales"].contiguous(),
            opacities=g0["opacities"].contiguous(),
            colors=torch.ones((g0["means"].shape[0], 3), device=g0["means"].device),
            viewmats=viewmats,
            Ks=Ks.contiguous(),
            width=64,
            height=64,
            near_plane=float(tgt["near"].min().item()),
            far_plane=float(tgt["far"].max().item()),
            eps2d=filter_spec.eps2d,
            render_mode="ED",
            rasterize_mode="antialiased",
            packed=False,
        )
        depth_map = depth_out[..., 0]  # [V_t, 64, 64]
        f_1x = 0.5 * (intr[:, 0, 0] * 256.0 + intr[:, 1, 1] * 256.0)  # [V_t]
        input_fp = depth_map / f_1x.view(v_t, 1, 1).clamp(min=1.0)  # [V_t, 64, 64]

        err_vs_ss = (pred_q - pred_ss).pow(2).mean(dim=1)    # [V_t, 64, 64]
        err_dir_gt = (pred_q - gt_q).pow(2).mean(dim=1)
        err_ss_gt = (pred_ss - gt_q).pow(2).mean(dim=1)

        masks = {
            "near_<0.008": input_fp < 0.008,
            "mid_0.008_0.032": (input_fp >= 0.008) & (input_fp <= 0.032),
            "far_>0.032": input_fp > 0.032,
        }
        for bname, m in masks.items():
            cnt = int(m.sum().item())
            if cnt > 0:
                bins[bname]["px"] += cnt
                bins[bname]["se_vs_ss"] += float(err_vs_ss[m].sum().item())
                bins[bname]["se_dir_gt"] += float(err_dir_gt[m].sum().item())
                bins[bname]["se_ss_gt"] += float(err_ss_gt[m].sum().item())

        del scene, batch
        torch.cuda.empty_cache()
        n_scenes += 1
        if n_scenes >= args.max_scenes:
            break

    tot_px = sum(b["px"] for b in bins.values())
    tot_se_vs_ss = sum(b["se_vs_ss"] for b in bins.values())
    tot_se_gap = sum(b["se_dir_gt"] - b["se_ss_gt"] for b in bins.values())

    report = {"num_scenes": n_scenes, "total_pixels": tot_px, "bins": {}}
    print(f"\n=== flat_IN 1/4x Error vs Supersampled by Input Footprint ({n_scenes} scenes) ===")
    print(f"{'Bin':>16} {'Px%':>7} {'SE(dir-ss)%':>12} {'MSE_gap%':>10} {'PSNR_dir':>9} {'PSNR_ss':>9} {'Gap(dB)':>8}")
    for bname, b in bins.items():
        px = max(b["px"], 1)
        mse_dir = b["se_dir_gt"] / px
        mse_ss = b["se_ss_gt"] / px
        psnr_dir = -10.0 * math.log10(max(mse_dir, 1e-12))
        psnr_ss = -10.0 * math.log10(max(mse_ss, 1e-12))
        gap_se = b["se_dir_gt"] - b["se_ss_gt"]
        row = {
            "px_frac": round(b["px"] / max(tot_px, 1), 4),
            "se_vs_ss_frac": round(b["se_vs_ss"] / max(tot_se_vs_ss, 1e-12), 4),
            "mse_gap_frac": round(gap_se / max(tot_se_gap, 1e-12), 4),
            "psnr_direct": round(psnr_dir, 3),
            "psnr_ss": round(psnr_ss, 3),
            "gap_db": round(psnr_ss - psnr_dir, 3),
        }
        report["bins"][bname] = row
        print(
            f"{bname:>16} {row['px_frac']*100:6.1f}% {row['se_vs_ss_frac']*100:11.1f}% "
            f"{row['mse_gap_frac']*100:9.1f}% {row['psnr_direct']:9.2f} {row['psnr_ss']:9.2f} {row['gap_db']:+8.2f}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
