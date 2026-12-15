"""Phase 3 & 4 multi-scale evaluator for ScaleOctreeVolSplatAdapter checkpoints.

Matches `eval/multiscale.py` metrics & ground-truth protocol (area downsampling for zoom-out,
HRRC bicubic for synthetic zoom-in, real HR GT on DL3DV) and reports:
- 5-scale PSNR / SSIM / LPIPS / FPS
- Voxel counts per level (and total)
- Rendered Gaussian counts per level (and total) at every scale
- Configurable LOD selection rule (`footprint`, `distance`, `all`) and soft/hard blending
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter


SCALES = [
    ("0.25x", 0.25, (64, 64)),
    ("0.5x", 0.5, (128, 128)),
    ("1x", 1.0, (256, 256)),
    ("2x", 2.0, (512, 512)),
    ("4x", 4.0, (1024, 1024)),
]


def _resample_gt(gt_1x: torch.Tensor, scale: float, hw: Tuple[int, int]) -> torch.Tensor:
    # gt_1x: [1, V, 3, H, W]
    b, v, c, h, w = gt_1x.shape
    if (h, w) == hw:
        return gt_1x
    flat = gt_1x.reshape(b * v, c, h, w)
    if scale < 1.0:
        out = F.interpolate(flat, size=hw, mode="area")
    else:
        out = F.interpolate(flat, size=hw, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    return out.reshape(b, v, c, hw[0], hw[1])


@torch.no_grad()
def evaluate_phase3(args: argparse.Namespace) -> None:
    volsplat_root = Path(args.volsplat_root)
    ckpt_path = Path(args.ckpt)

    p3_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    octree_cfg = OctreeConfig(**p3_ckpt["octree_cfg"])
    if args.override_k is not None:
        octree_cfg.nyquist_k = float(args.override_k)
    filter_spec = Phase2FilterSpec.from_dict(p3_ckpt["filter_spec"])

    model = _build_volsplat_model(volsplat_root=volsplat_root, ckpt_path=ckpt_path, use_recompute=False)
    from ssplat.hierarchy.octree_adapter import convert_mbn_to_instance_norm
    convert_mbn_to_instance_norm(model.encoder.spare_unet)
    # Reload Phase 3 checkpoint state_dict AFTER converting MBN -> InstanceNorm so norm weights load cleanly
    model.load_state_dict(p3_ckpt["state_dict"], strict=False)
    apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    model.eval()

    adapter = ScaleOctreeVolSplatAdapter(
        volsplat_model=model,
        octree_cfg=octree_cfg,
        filter_spec=filter_spec,
    )
    p3_sd = p3_ckpt["phase3_state_dict"]
    adapter.level_embedding.load_state_dict(p3_sd["level_embedding"])
    adapter.level_scale_bias.copy_(p3_sd["level_scale_bias"].to(adapter.level_scale_bias.device))
    if "level_out_scale" in p3_sd:
        adapter.level_out_scale.copy_(p3_sd["level_out_scale"].to(adapter.level_out_scale.device))
    adapter.score_head.load_state_dict(p3_sd["score_head"])
    if "sh_dc_res_head" in p3_sd and adapter.sh_dc_res_head is not None:
        adapter.sh_dc_res_head.load_state_dict(p3_sd["sh_dc_res_head"])
    adapter.eval()

    dataset = getattr(args, "dataset", "re10k")
    if dataset == "acid":
        from scripts.acid_protocol import acid_test_chunk_interval

        args.test_chunk_interval = acid_test_chunk_interval(Path(args.dataset_root))
        print(f"[ACID] test_chunk_interval={args.test_chunk_interval}", flush=True)

    if dataset == "dl3dv":
        from eval.multiscale import _iter_dl3dv_batches

        iterator = _iter_dl3dv_batches(Path(args.dataset_root), Path(args.index_path))
    else:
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

        overrides = [
            "+experiment=re10k",
            f'dataset.roots=["{args.dataset_root}"]',
            f"dataset.test_chunk_interval={args.test_chunk_interval}",
            "dataset/view_sampler=evaluation",
            f"dataset.view_sampler.num_context_views={args.num_context_views}",
            f"dataset.view_sampler.index_path={args.index_path}",
            "data_loader.test.batch_size=1",
            "data_loader.test.num_workers=0",
            "mode=test",
        ]
        with initialize_config_dir(version_base=None, config_dir=str((volsplat_root / "config").resolve())):
            cfg_dict = compose(config_name="main", overrides=overrides)
        set_cfg(cfg_dict)
        cfg = load_typed_root_config(cfg_dict)
        dm = DataModule(cfg.dataset, cfg.data_loader, StepTracker())
        iterator = ((b, None) for b in dm.test_dataloader())

    lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()

    active_scales = [s for s in SCALES if (not args.scales or s[0] in args.scales)]
    num_levels = len(octree_cfg.voxel_sizes)
    scale_metrics: Dict[str, Dict[str, List[float]]] = {
        sname: {"psnr": [], "ssim": [], "lpips": [], "fps": [], "ren_total": []}
        for sname, _, _ in active_scales
    }
    ren_per_level: Dict[str, List[float]] = {
        sname: [0.0] * num_levels for sname, _, _ in active_scales
    }
    vox_per_level = [0.0] * num_levels
    scene_keys: List[str] = []
    n_scenes = 0
    t0 = time.perf_counter()

    for batch, real_hr in iterator:
        scene_keys.append(str(batch["scene"][0]))
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        ctx = batch["context"]
        tgt = batch["target"]

        # Optional 4v slice from 6v official index (take evenly spaced 4 views from the 6 context views)
        if args.slice_ctx_views is not None and ctx["image"].shape[1] > args.slice_ctx_views:
            v_all = ctx["image"].shape[1]
            idx = torch.linspace(0, v_all - 1, args.slice_ctx_views).round().long().to(ctx["image"].device)
            ctx = {k: (val[:, idx] if torch.is_tensor(val) and val.ndim >= 2 and val.shape[1] == v_all else val) for k, val in ctx.items()}

        scene = adapter.encode_octree(ctx, training=False)
        for li, cnt in enumerate(scene.stats["counts_per_level"]):
            if li < num_levels:
                vox_per_level[li] += float(cnt)

        gt_1x = tgt["image"]  # [1, V_t, 3, 256, 256]
        v_t = gt_1x.shape[1]

        for sname, sfac, hw in active_scales:
            if (
                real_hr is not None
                and sfac in real_hr
                and real_hr[sfac] is not None
            ):
                gt_s = real_hr[sfac]
                if gt_s.ndim == 4:
                    gt_s = gt_s.unsqueeze(0)
                gt_s = gt_s.to(gt_1x.device)
            else:
                gt_s = _resample_gt(gt_1x, sfac, hw)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            pred_s, cnts_s = adapter.render_cut(
                scene,
                tgt["extrinsics"],
                tgt["intrinsics"],
                tgt["near"],
                tgt["far"],
                hw,
                rule=args.rule,
                soft=not args.hard,
                dist_ref_focal=args.dist_ref_focal,
                level_bias=args.level_bias,
                native_only=args.native_only,
            )
            torch.cuda.synchronize()
            dt = max(time.perf_counter() - ts, 1e-6)
            fps = float(v_t) / dt

            pred_c = pred_s.clamp(0.0, 1.0)
            p_flat = pred_c.reshape(v_t, 3, hw[0], hw[1])
            g_flat = gt_s.reshape(v_t, 3, hw[0], hw[1])

            psnr_v = float(compute_psnr(g_flat, p_flat).mean().item())
            ssim_v = float(compute_ssim(g_flat, p_flat).mean().item())
            # Chunk LPIPS 1 view at a time to keep 1024x1024 VRAM < 1 GB
            lp_vals = []
            for vi in range(v_t):
                lp_vals.append(
                    float(lpips_fn(p_flat[vi : vi + 1] * 2.0 - 1.0, g_flat[vi : vi + 1] * 2.0 - 1.0).item())
                )
            lp_v = sum(lp_vals) / max(len(lp_vals), 1)

            scale_metrics[sname]["psnr"].append(psnr_v)
            scale_metrics[sname]["ssim"].append(ssim_v)
            scale_metrics[sname]["lpips"].append(lp_v)
            scale_metrics[sname]["fps"].append(fps)
            scale_metrics[sname]["ren_total"].append(sum(cnts_s))
            for li, c_l in enumerate(cnts_s):
                if li < num_levels:
                    ren_per_level[sname][li] += float(c_l)

        del scene, batch
        torch.cuda.empty_cache()
        n_scenes += 1
        if n_scenes % 25 == 0 or (args.max_scenes and n_scenes == args.max_scenes):
            print(
                f"  [{n_scenes}] 1x={sum(scale_metrics['1x']['psnr'])/n_scenes:.2f} dB | "
                f"1/4x={sum(scale_metrics['0.25x']['psnr'])/n_scenes:.2f} dB | "
                f"ren(1/4x / 1x)={sum(scale_metrics['0.25x']['ren_total'])/n_scenes:.0f} / "
                f"{sum(scale_metrics['1x']['ren_total'])/n_scenes:.0f}",
                flush=True,
            )
        if args.max_scenes and n_scenes >= args.max_scenes:
            break

    elapsed = time.perf_counter() - t0
    summary = {
        "ckpt": str(ckpt_path),
        "step": int(p3_ckpt.get("step", -1)),
        "dataset": dataset,
        "num_scenes": n_scenes,
        "num_context_views": args.slice_ctx_views or args.num_context_views,
        "rule": args.rule,
        "soft": not args.hard,
        "native_only": bool(args.native_only),
        "voxel_sizes": list(octree_cfg.voxel_sizes),
        "nyquist_k": octree_cfg.nyquist_k,
        "mean_voxels_per_level": [round(x / max(n_scenes, 1), 1) for x in vox_per_level],
        "mean_total_voxels": round(sum(vox_per_level) / max(n_scenes, 1), 1),
        "elapsed_s": round(elapsed, 1),
        "scenes": scene_keys,
        "scales": {},
    }
    print(f"\n=== Phase 3 Eval ({ckpt_path.name}, {n_scenes} scenes, ctx={summary['num_context_views']}v, rule={args.rule}) ===")
    print(f"Voxels/level: {summary['mean_voxels_per_level']} (total={summary['mean_total_voxels']:.0f})")
    print(f"{'Scale':>6} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7} {'FPS':>7} {'RenGS':>8}  Per-level GS")
    for sname, _, _ in active_scales:
        m = scale_metrics[sname]
        r_pl = [round(x / max(n_scenes, 1), 0) for x in ren_per_level[sname]]
        s_dict = {
            "psnr": round(sum(m["psnr"]) / max(n_scenes, 1), 3),
            "ssim": round(sum(m["ssim"]) / max(n_scenes, 1), 4),
            "lpips": round(sum(m["lpips"]) / max(n_scenes, 1), 4),
            "fps": round(sum(m["fps"]) / max(n_scenes, 1), 1),
            "mean_rendered_gs": round(sum(m["ren_total"]) / max(n_scenes, 1), 1),
            "rendered_gs_per_level": r_pl,
        }
        summary["scales"][sname] = s_dict
        print(
            f"{sname:>6} {s_dict['psnr']:7.2f} {s_dict['ssim']:7.4f} {s_dict['lpips']:7.4f} "
            f"{s_dict['fps']:7.1f} {s_dict['mean_rendered_gs']:8.0f}  {[int(x) for x in r_pl]}"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    if dataset == "acid":
        from scripts.acid_protocol import assert_acid_scene_count

        assert_acid_scene_count(out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--dataset", choices=["re10k", "dl3dv", "acid"], default="re10k")
    p.add_argument("--volsplat_root", default="third_party/volsplat")
    p.add_argument("--dataset_root", default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--index_path", default="third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json")
    p.add_argument("--test_chunk_interval", type=int, default=1)
    p.add_argument("--num_context_views", type=int, default=6)
    p.add_argument("--slice_ctx_views", type=int, default=None)
    p.add_argument("--max_scenes", type=int, default=None)
    p.add_argument("--rule", choices=["footprint", "distance", "all"], default="footprint")
    p.add_argument("--hard", action="store_true")
    p.add_argument("--dist_ref_focal", type=float, default=200.0)
    p.add_argument("--level_bias", type=float, default=0.0)
    p.add_argument(
        "--native_only",
        action="store_true",
        help="Render only the finest (native) octree level at every scale; coarse level disabled.",
    )
    p.add_argument("--override_k", type=float, default=None)
    p.add_argument("--scales", type=str, nargs="+", default=None)
    args = p.parse_args()
    evaluate_phase3(args)


if __name__ == "__main__":
    main()
