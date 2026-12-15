#!/usr/bin/env python3
"""Feed-forward baseline eval (MVSplat / pixelSplat / HiSplat / AnySplat) via our multiscale harness.

Exports Gaussians from each third_party encoder, then scores with eval/multiscale.py
(area zoom-out, bicubic HRRC zoom-in). Released renderer only: dilation.
DepthSplat's separate mip pass is the sole test-time-filter example we report.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.multiscale import (  # noqa: E402
    SceneGaussians,
    _clear_src_modules,
    _move_to_cuda,
    evaluate_scene_multiscale,
    format_markdown_table,
)
from scripts.acid_protocol import acid_test_chunk_interval, assert_acid_scene_count  # noqa: E402

METHOD_CFG: Dict[str, Dict[str, Any]] = {
    "mvsplat": {
        "repo": REPO / "third_party" / "mvsplat",
        "ckpt": Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/mvsplat-re10k-baseline-256x256.ckpt"),
        "overrides_extra": [
            "model.encoder.num_depth_candidates=128",
            "model.encoder.gaussians_per_pixel=1",
        ],
        "released_filter": "dilation",
    },
    "pixelsplat": {
        "repo": REPO / "third_party" / "pixelsplat",
        "ckpt": Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/pixelsplat-re10k-baseline-256x256.ckpt"),
        "overrides_extra": [],
        "released_filter": "dilation",
    },
    "hisplat": {
        "repo": REPO / "third_party" / "hisplat",
        "ckpt": Path("/mnt/c/Users/Daniel/740_Test_Piece/checkpoints/hisplat_re10k.ckpt"),
        "overrides_extra": [
            "model.encoder.num_depth_candidates=128",
            "model.encoder.gaussians_per_pixel=1",
        ],
        "released_filter": "dilation",
    },
    "anysplat": {
        "repo": REPO / "third_party" / "anysplat",
        "ckpt": None,  # HF lhjiang/anysplat
        "overrides_extra": [],
        "released_filter": "dilation",
        "pose_free": True,
    },
}


def _strip_third_party_from_path() -> None:
    sys.path = [
        p
        for p in sys.path
        if "third_party/volsplat" not in p
        and "third_party/depthsplat" not in p
        and "third_party/mvsplat" not in p
        and "third_party/pixelsplat" not in p
        and "third_party/hisplat" not in p
        and "third_party/anysplat" not in p
    ]


def _load_gsplat_family(
    method: str,
    dataset_root: Path,
    index_path: Path,
    num_context_views: int,
    test_chunk_interval: int,
    seed: int = 111123,
):
    """Load MVSplat / pixelSplat / HiSplat-style ModelWrapper + official-index loader."""
    cfg_m = METHOD_CFG[method]
    repo: Path = cfg_m["repo"]
    ckpt_path: Path = cfg_m["ckpt"]
    if not repo.is_dir():
        raise FileNotFoundError(f"{method}: missing repo {repo}")
    if ckpt_path is None or not ckpt_path.is_file():
        raise FileNotFoundError(f"{method}: missing checkpoint {ckpt_path}")

    _clear_src_modules()
    _strip_third_party_from_path()
    rs = str(repo.resolve())
    if rs not in sys.path:
        sys.path.insert(0, rs)

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    idx_abs = index_path.resolve().as_posix()
    overrides = [
        "+experiment=re10k",
        "data_loader.train.batch_size=1",
        "data_loader.test.num_workers=0",
        "data_loader.test.batch_size=1",
        f"dataset.roots=[{dataset_root.resolve().as_posix()}]",
        f"dataset.test_chunk_interval={test_chunk_interval}",
        "dataset/view_sampler=evaluation",
        f"dataset.view_sampler.num_context_views={num_context_views}",
        f"dataset.view_sampler.index_path={idx_abs}",
        "mode=test",
        f"seed={seed}",
        *list(cfg_m.get("overrides_extra") or []),
    ]

    with initialize_config_dir(version_base=None, config_dir=str((repo / "config").resolve())):
        cfg_dict = compose(config_name="main", overrides=overrides)
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)

    # HiSplat hardcodes relative assets/*.json + num_context_views=2 in get_view_sampler.
    # Prefer our absolute official index and requested context count; patch all import sites.
    if method == "hisplat":
        import src.dataset as _dataset_mod
        import src.dataset.view_sampler as _vs_mod
        from src.dataset.view_sampler import VIEW_SAMPLERS
        from src.dataset.view_sampler import view_sampler_evaluation as _vse
        from src.global_cfg import get_cfg as _get_cfg

        def _hisplat_get_view_sampler(cfg_vs, stage, overfit, cameras_are_circular, step_tracker):
            if stage != "train":
                g = _get_cfg()
                cfg_vs = _vse.ViewSamplerEvaluationCfg(
                    name="evaluation",
                    index_path=Path(str(g.dataset.view_sampler.index_path)),
                    num_context_views=int(g.dataset.view_sampler.num_context_views),
                )
            return VIEW_SAMPLERS[cfg_vs.name](
                cfg_vs, stage, overfit, cameras_are_circular, step_tracker
            )

        _vs_mod.get_view_sampler = _hisplat_get_view_sampler
        _dataset_mod.get_view_sampler = _hisplat_get_view_sampler

        # Safety net: relative assets/ paths resolve from repo CWD.
        assets = REPO / "assets"
        assets.mkdir(exist_ok=True)
        for name, src in (
            ("evaluation_index_re10k.json", REPO / "third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json"),
            ("evaluation_index_acid.json", REPO / "third_party/volsplat/assets/acid_evaluation/evaluation_index_acid.json"),
        ):
            dst = assets / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                dst.symlink_to(src)
            except OSError:
                dst.write_bytes(src.read_bytes())

    step_tracker = StepTracker()
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    # HiSplat: get_encoder(cfg, decoder); MVSplat/pixelSplat: get_encoder(cfg) only
    if len(inspect.signature(get_encoder).parameters) >= 2:
        encoder, encoder_visualizer = get_encoder(cfg.model.encoder, decoder)
    else:
        encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    model = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        decoder,
        get_losses(cfg.loss),
        step_tracker,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    res = model.load_state_dict(state_dict, strict=False)
    print(
        f"[{method}] Loaded {ckpt_path.name}: missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)}",
        flush=True,
    )
    model = model.cuda().eval()
    dm = DataModule(cfg.dataset, cfg.data_loader, step_tracker, global_rank=0)
    return model, dm.test_dataloader(), ckpt_path


def _encode_gaussians(model, ctx, scene_names: Optional[List[str]] = None) -> SceneGaussians:
    """Export predicted Gaussians; handles pixelSplat/MVSplat (Gaussians) and HiSplat (tuple)."""
    try:
        enc_out = model.encoder(ctx, global_step=0, deterministic=True, scene_names=scene_names)
    except TypeError:
        enc_out = model.encoder(ctx, global_step=0, deterministic=True)

    # HiSplat: (gaussian_dict, result_dict) where gaussian_dict has stage0..stageK
    if isinstance(enc_out, tuple):
        enc_out = enc_out[0]
    if isinstance(enc_out, dict):
        stage_keys = sorted(
            [k for k in enc_out.keys() if str(k).startswith("stage")],
            key=lambda k: int(str(k).replace("stage", "")),
        )
        if stage_keys:
            # Finest pyramid stage
            raw_g = enc_out[stage_keys[-1]]["gaussians"]
        elif "gaussians" in enc_out:
            raw_g = enc_out["gaussians"]
        else:
            raise RuntimeError(f"Unrecognized encoder dict keys: {list(enc_out.keys())[:20]}")
    else:
        raw_g = enc_out

    kwargs = {
        "means": raw_g.means[0],
        "opacities": raw_g.opacities[0],
        "harmonics": raw_g.harmonics[0],
    }
    if hasattr(raw_g, "covariances") and raw_g.covariances is not None:
        kwargs["covariances"] = raw_g.covariances[0]
    if hasattr(raw_g, "scales") and raw_g.scales is not None:
        kwargs["scales"] = raw_g.scales[0]
    if hasattr(raw_g, "rotations") and raw_g.rotations is not None:
        kwargs["rotations"] = raw_g.rotations[0]
    return SceneGaussians(**kwargs)


def _run_eval(
    method: str,
    mode: str,
    max_scenes: Optional[int],
    slice_ctx_views: Optional[int],
) -> Path:
    if method == "anysplat":
        raise NotImplementedError(
            "AnySplat pose-free path not wired yet (need camera alignment per src/eval_nvs.py). "
            "Smoke fails until adapter lands — chain continues."
        )

    re10k = Path("/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    acid = Path("/mnt/c/Users/Daniel/740_Test_Piece/acid")
    idx_re10k = REPO / "third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json"
    idx_acid = REPO / "third_party/volsplat/assets/acid_evaluation/evaluation_index_acid.json"

    if mode == "acid":
        dataset_root = acid
        index_path = idx_acid
        test_chunk_interval = acid_test_chunk_interval(acid)
        out = REPO / f"reports/baselines/official_acid_6v_{method}.json"
        num_ctx = 6
        slice_ctx = None
        max_scenes = max_scenes  # usually None
    elif mode == "official_4v":
        dataset_root = re10k
        index_path = idx_re10k
        test_chunk_interval = 1
        out = REPO / f"reports/baselines/official_re10k_4v_{method}.json"
        num_ctx = 6
        slice_ctx = 4
    elif mode in ("official_6v", "smoke"):
        dataset_root = re10k
        index_path = idx_re10k
        test_chunk_interval = 1
        if mode == "smoke":
            out = REPO / f"reports/baselines/smoke5_re10k_6v_{method}.json"
            max_scenes = max_scenes or 5
        else:
            out = REPO / f"reports/baselines/official_re10k_6v_{method}.json"
        num_ctx = 6
        slice_ctx = slice_ctx_views
    else:
        raise ValueError(mode)

    model, loader, ckpt_path = _load_gsplat_family(
        method=method,
        dataset_root=dataset_root,
        index_path=index_path,
        num_context_views=num_ctx,
        test_chunk_interval=test_chunk_interval,
    )

    scales = [0.25, 0.5, 1.0, 2.0, 4.0]
    # Released renderer only. Do not score mip here (DepthSplat mip is the sole TTF example).
    filters = ["dilation"]
    per_filter: Dict[str, Dict[float, list]] = {f: {s: [] for s in scales} for f in filters}
    scene_names: List[str] = []

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if max_scenes is not None and idx >= max_scenes:
                break
            batch = _move_to_cuda(batch)
            if hasattr(model, "data_shim"):
                batch = model.data_shim(batch)
            if slice_ctx is not None:
                ctx = batch["context"]
                v_all = ctx["image"].shape[1]
                if v_all > slice_ctx:
                    ctx_idx = (
                        torch.linspace(0, v_all - 1, slice_ctx).round().long().to(ctx["image"].device)
                    )
                    batch["context"] = {
                        k: (
                            val[:, ctx_idx]
                            if torch.is_tensor(val) and val.ndim >= 2 and val.shape[1] == v_all
                            else val
                        )
                        for k, val in ctx.items()
                    }
            scene = batch["scene"][0]
            scene_names.append(str(scene))
            sg = _encode_gaussians(model, batch["context"], scene_names=batch.get("scene"))
            for flt in filters:
                res, _ = evaluate_scene_multiscale(
                    gaussians=sg,
                    target_gt_1x=batch["target"]["image"][0],
                    extrinsics_c2w=batch["target"]["extrinsics"][0],
                    intrinsics_norm=batch["target"]["intrinsics"][0],
                    near=batch["target"]["near"][0],
                    far=batch["target"]["far"][0],
                    scales=scales,
                    screen_filter=flt,  # type: ignore[arg-type]
                    eps2d=0.3,
                )
                for s in scales:
                    per_filter[flt][s].append(res[s])
            if (idx + 1) % 10 == 0 or idx == 0:
                r = per_filter["dilation"][1.0][-1]
                print(
                    f"[{idx + 1}] scene={scene} | 1x dilation:{r.psnr:.2f}dB/{r.lpips:.3f} | N={sg.num_gaussians}",
                    flush=True,
                )
            del sg
            torch.cuda.empty_cache()

    def _agg(flt: str) -> Dict[float, Dict[str, float]]:
        out_agg: Dict[float, Dict[str, float]] = {}
        for s in scales:
            recs = per_filter[flt][s]
            if not recs:
                continue
            out_agg[s] = {
                "psnr": float(np.mean([r.psnr for r in recs])),
                "ssim": float(np.mean([r.ssim for r in recs])),
                "lpips": float(np.mean([r.lpips for r in recs])),
                "gaussian_count": float(np.mean([r.gaussian_count for r in recs])),
                "render_fps": float(np.mean([r.render_fps for r in recs])),
                "peak_vram_mb": float(
                    np.mean([getattr(r, "peak_vram_mb", float("nan")) for r in recs])
                ),
            }
        return out_agg

    by_filter = {}
    for flt in filters:
        agg = _agg(flt)
        md = format_markdown_table(agg)
        print(f"\n=== {method} | filter={flt} | n={len(scene_names)} ===\n{md}\n", flush=True)
        by_filter[flt] = {"scales": {str(s): agg[s] for s in agg}, "markdown_table": md}

    notes: List[str] = []
    if method == "hisplat":
        notes.append(
            "HiSplat checkpoint is a 2-view model evaluated at 6 context views (deadline protocol)."
        )

    payload = {
        "model": method,
        "dataset": "acid" if mode == "acid" else "re10k",
        "checkpoint": str(ckpt_path),
        "screen_filter": "dilation",
        "released_renderer": METHOD_CFG[method]["released_filter"],
        "num_context_views": int(slice_ctx or num_ctx),
        "slice_ctx_views": slice_ctx,
        "num_scenes": len(scene_names),
        "scenes": scene_names,
        "results_by_filter": by_filter,  # dilation only; no mip key
        "scales": by_filter["dilation"]["scales"],
        "markdown_table": by_filter["dilation"]["markdown_table"],
        "mode": mode,
        "notes": notes,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    if mode == "acid":
        assert_acid_scene_count(out)
    if mode == "smoke" and len(scene_names) < 1:
        raise RuntimeError(f"{method} smoke produced 0 scenes")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(METHOD_CFG.keys()))
    p.add_argument("--mode", required=True, choices=["smoke", "official_6v", "official_4v", "acid"])
    p.add_argument("--max_scenes", type=int, default=None)
    args = p.parse_args()
    try:
        _run_eval(args.method, args.mode, args.max_scenes, None)
    except Exception as e:
        print(f"ERROR [{args.method}/{args.mode}]: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
