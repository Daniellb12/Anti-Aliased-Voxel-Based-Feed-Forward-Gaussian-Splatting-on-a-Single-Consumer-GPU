"""4-scene zoom-sweep figure: VolSplat vs Ours (flat_IN) at 1/4x..4x (official 6v)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.metrics import make_hrrc_gt, make_zoom_out_gt
from eval.multiscale import SceneGaussians, render_views
from scripts.eval_phase3_octree import SCALES
from scripts.train_phase2 import _build_volsplat_model, _move_to_cuda
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, ScaleVolSplatAdapter, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter, convert_mbn_to_instance_norm

SCENE_KEYS = json.loads((REPO / "eval/splits/re10k_per_scene_14.json").read_text())["scenes"][:4]
BODY_KEYS = ["b4ccda687d2470b1", "e374bd9f7b295de5"]  # stairs, attic
VOL_CKPT = Path("/mnt/c/Users/Daniel/740_Test_Piece/volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt")
FLAT_CKPT = REPO / "outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt"
OUT_PNG = REPO / "reports/phase3/fig_zoom_sweep_4scene.png"
OUT_RAW = REPO / "reports/phase3/fig_zoom_sweep_4scene_raw.png"
OUT2_PDF = REPO / "reports/phase3/fig_zoom_sweep_2scene.pdf"
OUT2_FIG = REPO / "reports/figures/fig_zoom_sweep_2scene.pdf"
IDX = "third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json"
RE10K = Path("/mnt/c/Users/Daniel/740_Test_Piece/re10k")
TILE = 192
METHOD_NAMES = ["GT", "VolSplat", "Ours"]


def _loader():
    vs = str((REPO / "third_party/volsplat").resolve())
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
        f'dataset.roots=["{RE10K.as_posix()}"]',
        "dataset.test_chunk_interval=1",
        "dataset/view_sampler=evaluation",
        "dataset.view_sampler.num_context_views=6",
        f"dataset.view_sampler.index_path={IDX}",
        "data_loader.test.batch_size=1",
        "data_loader.test.num_workers=0",
        "mode=test",
    ]
    with initialize_config_dir(version_base=None, config_dir=str((REPO / "third_party/volsplat/config").resolve())):
        cfg_dict = compose(config_name="main", overrides=overrides)
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)
    return DataModule(cfg.dataset, cfg.data_loader, StepTracker()).test_dataloader()


def _to_tile(t: torch.Tensor) -> Image.Image:
    x = F.interpolate(t.detach().cpu().float(), size=(TILE, TILE), mode="nearest")[0]
    arr = (x.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


@torch.no_grad()
def main() -> None:
    wanted = set(SCENE_KEYS)
    batches: Dict[str, dict] = {}
    for batch in _loader():
        key = str(batch["scene"][0])
        if key in wanted:
            batches[key] = batch
        if len(batches) == len(wanted):
            break
    missing = [k for k in SCENE_KEYS if k not in batches]
    if missing:
        raise SystemExit(f"Missing zoom-sweep scenes: {missing}")

    volsplat = _build_volsplat_model(REPO / "third_party/volsplat", VOL_CKPT, use_recompute=False)
    apply_12gb_freeze_and_bf16_2d(volsplat, freeze_bn_stats=True)
    volsplat.eval()
    vs_ad = ScaleVolSplatAdapter(volsplat, Phase2FilterSpec(renderer="dilation", eps2d=0.3))

    vol_pred: Dict[str, Dict[str, torch.Tensor]] = {k: {} for k in SCENE_KEYS}
    gt_1x: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for key in SCENE_KEYS:
            batch = _move_to_cuda(batches[key])
            batch = volsplat.data_shim(batch)
            g_out = vs_ad.encode_gaussians(batch["context"], global_step=0, deterministic=False, training=False)
            sg = SceneGaussians(
                means=g_out["means"][0],
                covariances=g_out["covariances"][0],
                scales=g_out["scales"][0],
                rotations=g_out["rotations_wxyz"][0],
                harmonics=g_out["harmonics"][0],
                opacities=g_out["opacities"][0],
            )
            tgt = batch["target"]
            gt_1x[key] = tgt["image"][0, 0:1].detach().cpu()
            for sname, sfac, hw in SCALES:
                img, _ = render_views(
                    sg,
                    tgt["extrinsics"][0],
                    tgt["intrinsics"][0],
                    tgt["near"][0],
                    tgt["far"][0],
                    (256, 256),
                    scale=sfac,
                    screen_filter="dilation",
                    background_color=volsplat.decoder.background_color,
                    eps2d=0.3,
                )
                vol_pred[key][sname] = img[0:1].detach().cpu()
            del g_out, sg
            torch.cuda.empty_cache()
    del volsplat, vs_ad
    torch.cuda.empty_cache()

    p3 = torch.load(FLAT_CKPT, map_location="cpu", weights_only=False)
    model = _build_volsplat_model(REPO / "third_party/volsplat", FLAT_CKPT, use_recompute=False)
    convert_mbn_to_instance_norm(model.encoder.spare_unet)
    model.load_state_dict(p3["state_dict"], strict=False)
    apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    model.eval()
    adapter = ScaleOctreeVolSplatAdapter(
        volsplat_model=model,
        octree_cfg=OctreeConfig(**p3["octree_cfg"]),
        filter_spec=Phase2FilterSpec.from_dict(p3["filter_spec"]),
    )
    adapter.level_embedding.load_state_dict(p3["phase3_state_dict"]["level_embedding"])
    adapter.level_scale_bias.copy_(p3["phase3_state_dict"]["level_scale_bias"].to(adapter.level_scale_bias.device))
    if "level_out_scale" in p3["phase3_state_dict"]:
        adapter.level_out_scale.copy_(
            p3["phase3_state_dict"]["level_out_scale"].to(adapter.level_out_scale.device)
        )
    adapter.score_head.load_state_dict(p3["phase3_state_dict"]["score_head"])
    adapter.eval()

    ours_pred: Dict[str, Dict[str, torch.Tensor]] = {k: {} for k in SCENE_KEYS}
    with torch.no_grad():
        for key in SCENE_KEYS:
            batch = _move_to_cuda(batches[key])
            batch = model.data_shim(batch)
            scene = adapter.encode_octree(batch["context"], training=False)
            tgt = batch["target"]
            for sname, sfac, hw in SCALES:
                pred, _ = adapter.render_cut(
                    scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], hw, rule="all"
                )
                ours_pred[key][sname] = pred[0, 0:1].detach().cpu()
            del scene
            torch.cuda.empty_cache()

    def _compose(keys: List[str], title: str) -> Image.Image:
        pad, margin_w, header_h, banner_h, scene_gap, title_h = 4, 78, 24, 22, 10, 28
        n_cols = len(SCALES)
        n_methods = 3
        block_h = banner_h + n_methods * (TILE + pad)
        gw = margin_w + pad + n_cols * (TILE + pad)
        gh = title_h + header_h + len(keys) * (block_h + scene_gap) + pad
        canvas = Image.new("RGB", (gw, gh), (22, 22, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad + 2, 6), title, fill=(240, 240, 240))
        for ci, (sname, _, _) in enumerate(SCALES):
            x = margin_w + pad + ci * (TILE + pad) + max(0, TILE // 2 - 16)
            draw.text((x, title_h + 4), sname, fill=(200, 200, 200))
        for si, key in enumerate(keys):
            top = title_h + header_h + si * (block_h + scene_gap)
            draw.rectangle((0, top, gw, top + banner_h - 2), fill=(32, 32, 32))
            draw.text((pad + 2, top + 3), key[:10], fill=(180, 180, 180))
            g0 = gt_1x[key]
            for mi, mname in enumerate(METHOD_NAMES):
                yy = top + banner_h + mi * (TILE + pad)
                draw.text((pad + 2, yy + TILE // 2 - 6), mname, fill=(230, 230, 230))
                for ci, (sname, sfac, hw) in enumerate(SCALES):
                    if abs(sfac - 1.0) < 1e-6:
                        gt_s = g0
                    elif sfac < 1.0:
                        gt_s = make_zoom_out_gt(g0, hw)
                    else:
                        gt_s = make_hrrc_gt(g0, hw)
                    if mi == 0:
                        tile = _to_tile(gt_s)
                    elif mi == 1:
                        tile = _to_tile(vol_pred[key][sname])
                    else:
                        tile = _to_tile(ours_pred[key][sname])
                    x = margin_w + pad + ci * (TILE + pad)
                    canvas.paste(tile, (x, yy))
        return canvas

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig4 = _compose(SCENE_KEYS, "Zoom-sweep 1/4x..4x  |  appendix (4 scenes)  |  GT / VolSplat / Ours")
    fig4.save(OUT_PNG)
    fig4.save(OUT_RAW)  # for CPU relayout if labels change again
    fig2 = _compose(
        [k for k in SCENE_KEYS if k in BODY_KEYS] or BODY_KEYS,
        "Zoom-sweep 1/4x..4x  |  stairs + attic  |  GT / VolSplat / Ours",
    )
    fig2.save(OUT2_PDF, "PDF", resolution=200.0)
    OUT2_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig2.save(OUT2_FIG, "PDF", resolution=200.0)
    print(f"Wrote {OUT_PNG} scenes={SCENE_KEYS}", flush=True)
    print(f"Wrote {OUT2_PDF} and {OUT2_FIG}", flush=True)


if __name__ == "__main__":
    main()
