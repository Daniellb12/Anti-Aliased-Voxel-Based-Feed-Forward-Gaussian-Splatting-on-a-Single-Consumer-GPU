"""Harness parity check at all 5 scales (0.25x..4x) on 5 scenes.

Renders the exact same exported Gaussians (from flat_IN, level-0 / single-level) through:
  (A) eval_phase3_octree.py: adapter.render_cut(rule="all") + _resample_gt (area / bicubic)
  (B) eval/multiscale.py: render_gaussians_mip (SceneGaussians) + scale_intrinsics_and_size
      + eval.metrics.make_zoom_out_gt (area) / make_hrrc_gt (bicubic)
and asserts PSNR matches at all 5 scales (0.25x, 0.5x, 1x, 2x, 4x).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import compute_psnr, make_hrrc_gt, make_zoom_out_gt
from eval.multiscale import SceneGaussians, render_gaussians_mip, scale_intrinsics_and_size
from scripts.eval_phase3_octree import SCALES, _resample_gt as p3_resample_gt
from scripts.train_phase2 import _build_volsplat_model, _move_to_cuda
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter, convert_mbn_to_instance_norm


def _ms_gt(gt_1x: torch.Tensor, scale: float, hw):
    """eval/multiscale.py GT path: area for zoom-out, bicubic HRRC for zoom-in."""
    if scale < 1.0:
        return make_zoom_out_gt(gt_1x, hw)
    if scale > 1.0:
        return make_hrrc_gt(gt_1x, hw)
    return gt_1x


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt")
    p.add_argument("--volsplat_root", default="third_party/volsplat")
    p.add_argument("--dataset_root", default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--num_scenes", type=int, default=5)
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

    max_psnr_diff = {sname: 0.0 for sname, _, _ in SCALES}
    scene_keys = []
    n = 0
    for batch in dm.test_dataloader():
        scene_keys.append(str(batch["scene"][0]))
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        ctx, tgt = batch["context"], batch["target"]
        scene = adapter.encode_octree(ctx, training=False)
        g0 = scene.per_level_gs[0]
        gt_1x = tgt["image"]
        v_t = gt_1x.shape[1]

        # Exported Gaussians in eval/multiscale.py's SceneGaussians convention
        # (our rotations are xyzw; multiscale expects wxyz unit quaternions)
        rot_wxyz = g0["rotations_xyzw"][:, [3, 0, 1, 2]].contiguous()
        gs = SceneGaussians(
            means=g0["means"],
            opacities=g0["opacities"],
            harmonics=g0["harmonics"],
            scales=g0["scales"],
            rotations=rot_wxyz,
        )

        for sname, sfac, hw in SCALES:
            # Path A: eval_phase3_octree.py
            pred_a, _ = adapter.render_cut(
                scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], hw, rule="all", soft=True
            )
            gt_a = p3_resample_gt(gt_1x, sfac, hw)
            psnr_a = float(
                compute_psnr(
                    gt_a.reshape(v_t, 3, hw[0], hw[1]),
                    pred_a.clamp(0, 1).reshape(v_t, 3, hw[0], hw[1]),
                ).mean().item()
            )

            # Path B: eval/multiscale.py render (gsplat mip) + its GT path
            _, scaled_px, hw_b = scale_intrinsics_and_size(
                tgt["intrinsics"], (256, 256), scale=sfac
            )
            assert tuple(hw_b) == tuple(hw), f"size mismatch {hw_b} vs {hw}"
            pred_b = render_gaussians_mip(
                gs,
                extrinsics_c2w=tgt["extrinsics"][0],
                intrinsics_px=scaled_px[0],
                near=tgt["near"][0],
                far=tgt["far"][0],
                image_shape=hw_b,
                background_color=model.decoder.background_color,
                eps2d=filter_spec.eps2d,
                sh_convention="dgr",
            )
            gt_b = _ms_gt(gt_1x[0], sfac, hw_b)
            psnr_b = float(
                compute_psnr(
                    gt_b.reshape(v_t, 3, hw[0], hw[1]),
                    pred_b.clamp(0, 1).reshape(v_t, 3, hw[0], hw[1]),
                ).mean().item()
            )

            max_psnr_diff[sname] = max(max_psnr_diff[sname], abs(psnr_a - psnr_b))
            print(f"  scene {n} {sname:>6}: p3={psnr_a:.4f} ms={psnr_b:.4f} diff={abs(psnr_a - psnr_b):.2e}", flush=True)

        n += 1
        if n >= args.num_scenes:
            break

    print(f"Scene keys (harness-check, first {n}): {scene_keys}")
    print(f"Harness parity across {n} scenes (max |PSNR_p3 - PSNR_ms|):")
    for sname, d in max_psnr_diff.items():
        print(f"  {sname:>6}: {d:.6e} dB")
    worst = max(max_psnr_diff.values())
    if worst > 1e-2:
        print(f"FAIL: harness paths disagree (worst {worst:.3e} dB). Investigate before reporting parity.")
    else:
        print("PASS: eval_phase3_octree.py and eval/multiscale.py agree at all 5 scales!")


if __name__ == "__main__":
    main()
