"""Supersample + area-downsample control for flat_IN (1/4x and 1/2x) on RE10K.

Renders flat_IN at 1x (256x256) and area-downsamples to 64x64 (0.25x) and 128x128 (0.5x),
giving the exact supersampling headroom for Pilot 2c on both the 50-scene set and the 709-scene official index.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import lpips
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import compute_psnr, compute_ssim
from scripts.train_phase2 import _build_volsplat_model, _move_to_cuda
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter, convert_mbn_to_instance_norm


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt")
    p.add_argument("--out_json", required=True)
    p.add_argument("--volsplat_root", default="third_party/volsplat")
    p.add_argument("--dataset_root", default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--index_path", default="third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json")
    p.add_argument("--num_context_views", type=int, default=6)
    p.add_argument("--max_scenes", type=int, default=None)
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

    vs = str(volsplat_root.resolve())
    if vs not in sys.path:
        sys.path.insert(0, vs)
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
                f"dataset.view_sampler.num_context_views={args.num_context_views}",
                f"dataset.view_sampler.index_path={args.index_path}",
                "data_loader.test.batch_size=1",
                "data_loader.test.num_workers=0",
                "mode=test",
            ],
        )
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)
    dm = DataModule(cfg.dataset, cfg.data_loader, StepTracker())
    lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()

    targets = [("0.25x", (64, 64)), ("0.5x", (128, 128))]
    metrics: Dict[str, Dict[str, List[float]]] = {
        sname: {"psnr": [], "ssim": [], "lpips": [], "fps": []} for sname, _ in targets
    }
    n_scenes = 0
    t0 = time.perf_counter()

    for batch in dm.test_dataloader():
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        ctx, tgt = batch["context"], batch["target"]
        scene = adapter.encode_octree(ctx, training=False)
        gt_1x = tgt["image"]
        v_t = gt_1x.shape[1]

        torch.cuda.synchronize()
        ts = time.perf_counter()
        pred_1x, _ = adapter.render_cut(
            scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256), rule="all", soft=True
        )
        torch.cuda.synchronize()
        dt_1x = max(time.perf_counter() - ts, 1e-6)
        pred_1x_flat = pred_1x.clamp(0.0, 1.0).reshape(v_t, 3, 256, 256)
        gt_1x_flat = gt_1x.reshape(v_t, 3, 256, 256)

        for sname, hw in targets:
            torch.cuda.synchronize()
            td = time.perf_counter()
            pred_s = F.interpolate(pred_1x_flat, size=hw, mode="area")
            torch.cuda.synchronize()
            dt_tot = dt_1x + max(time.perf_counter() - td, 0.0)
            gt_s = F.interpolate(gt_1x_flat, size=hw, mode="area")

            psnr_v = float(compute_psnr(gt_s, pred_s).mean().item())
            ssim_v = float(compute_ssim(gt_s, pred_s).mean().item())
            lp_v = float(lpips_fn(pred_s * 2.0 - 1.0, gt_s * 2.0 - 1.0).mean().item())
            metrics[sname]["psnr"].append(psnr_v)
            metrics[sname]["ssim"].append(ssim_v)
            metrics[sname]["lpips"].append(lp_v)
            metrics[sname]["fps"].append(float(v_t) / dt_tot)

        del scene, batch
        torch.cuda.empty_cache()
        n_scenes += 1
        if n_scenes % 50 == 0 or (args.max_scenes and n_scenes == args.max_scenes):
            print(
                f"  [{n_scenes}] ss 0.25x={sum(metrics['0.25x']['psnr'])/n_scenes:.2f} dB | "
                f"ss 0.5x={sum(metrics['0.5x']['psnr'])/n_scenes:.2f} dB",
                flush=True,
            )
        if args.max_scenes and n_scenes >= args.max_scenes:
            break

    summary = {
        "ckpt": str(ckpt_path),
        "mode": "supersample_1x_area_downsample",
        "num_scenes": n_scenes,
        "num_context_views": args.num_context_views,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "scales": {
            sname: {
                "psnr": round(sum(m["psnr"]) / max(n_scenes, 1), 3),
                "ssim": round(sum(m["ssim"]) / max(n_scenes, 1), 4),
                "lpips": round(sum(m["lpips"]) / max(n_scenes, 1), 4),
                "fps": round(sum(m["fps"]) / max(n_scenes, 1), 1),
            }
            for sname, m in metrics.items()
        },
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}: {summary['scales']}", flush=True)


if __name__ == "__main__":
    main()
