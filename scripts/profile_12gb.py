"""Task 0.7: Profile the 12 GB training recipe and 6/8-view inference on RTX 3080 Ti.

Measures peak VRAM (GB) and seconds/step for a VolSplat fine-tune at:
  - input views in {2, 3, 4}
  - target views in {2, 4}
  - activation recomputation (torch.utils.checkpoint on sparse U-Net blocks) in {False, True}
With the 12 GB recipe from Plan 3:
  - batch size 1
  - frozen 2D image encoders (depth_predictor + feature_upsampler optional / depth_predictor frozen)
  - bf16 autocast on 2D encoders only; sparse 3D U-Net in fp32
  - LPIPS on min(2, n_target) views per step

Also measures inference peak VRAM for 6 and 8 input views (fp32).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def _wrap_sparse_unet_checkpointing(sparse_unet: nn.Module) -> None:
    """Wrap SparseUNetWithAttention forward to checkpoint each encoder/bottleneck/decoder block.

    Note: MinkowskiEngine.SparseTensor is not a plain torch.Tensor, so we pass
    (features, coords) through torch.utils.checkpoint while keeping coordinate_manager
    in the closure (standard recomputation trick for sparse tensors).
    """
    import MinkowskiEngine as ME

    def _ckpt_me_block(block: nn.Module, x: ME.SparseTensor) -> ME.SparseTensor:
        coord_key = x.coordinate_map_key
        coord_mgr = x.coordinate_manager
        out_holder: List[ME.SparseTensor] = []

        def _fn(feats: torch.Tensor) -> torch.Tensor:
            st = ME.SparseTensor(
                features=feats,
                coordinate_map_key=coord_key,
                coordinate_manager=coord_mgr,
            )
            res = block(st)
            out_holder.clear()
            out_holder.append(res)
            return res.F

        out_feats = grad_checkpoint(_fn, x.F, use_reentrant=False)
        ref = out_holder[0]
        return ME.SparseTensor(
            features=out_feats,
            coordinate_map_key=ref.coordinate_map_key,
            coordinate_manager=ref.coordinate_manager,
        )

    def _forward_ckpt(self, x: ME.SparseTensor) -> ME.SparseTensor:
        encoder_outputs = []
        for encoder in self.encoders:
            x = _ckpt_me_block(encoder, x)
            encoder_outputs.append(x)

        for layer in self.bottleneck:
            x = _ckpt_me_block(layer, x)

        for i, decoder_block in enumerate(self.decoder_blocks):
            upconv, after_cat = decoder_block
            x = _ckpt_me_block(upconv, x)
            enc_index = len(encoder_outputs) - i - 1
            if 0 <= enc_index < len(encoder_outputs):
                x = ME.cat(x, encoder_outputs[enc_index])
                x = _ckpt_me_block(after_cat, x)

        output = _ckpt_me_block(self.final_upsample, x)
        del encoder_outputs
        return output

    import types

    sparse_unet.forward = types.MethodType(_forward_ckpt, sparse_unet)


def _load_sample_scene(dataset_root: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Load one real RE10K scene (up to 12 frames) from train or test .torch chunks."""
    from io import BytesIO
    from PIL import Image
    import torchvision.transforms as tf

    to_tensor = tf.ToTensor()
    for split in ("train", "test"):
        split_dir = dataset_root / split
        if not split_dir.exists():
            continue
        chunks = sorted(split_dir.glob("*.torch"))
        for cp in chunks:
            chunk = torch.load(cp, map_location="cpu")
            for ex in chunk:
                cams = ex["cameras"]
                imgs_raw = ex["images"]
                if len(imgs_raw) < 16:
                    continue
                # Pick 12 evenly spaced frames
                idxs = torch.linspace(0, len(imgs_raw) - 1, 12).long().tolist()
                imgs = []
                for idx in idxs:
                    im = Image.open(BytesIO(imgs_raw[idx].numpy().tobytes())).convert("RGB")
                    # Center crop & resize to 256x256 matching VolSplat crop_shim
                    w, h = im.size
                    s = min(w, h)
                    left = (w - s) // 2
                    top = (h - s) // 2
                    im = im.crop((left, top, left + s, top + s)).resize((256, 256), Image.BICUBIC)
                    imgs.append(to_tensor(im))
                images = torch.stack(imgs, dim=0).to(device)  # [12, 3, 256, 256]

                sel_cams = cams[idxs].float()
                fx, fy, cx, cy = sel_cams[:, 0], sel_cams[:, 1], sel_cams[:, 2], sel_cams[:, 3]
                intr = torch.zeros((len(idxs), 3, 3), dtype=torch.float32)
                intr[:, 0, 0] = fx
                intr[:, 1, 1] = fy
                intr[:, 0, 2] = cx
                intr[:, 1, 2] = cy
                intr[:, 2, 2] = 1.0

                w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(len(idxs), 1, 1)
                w2c[:, :3, :] = sel_cams[:, 6:].reshape(-1, 3, 4)
                c2w = w2c.inverse()

                return {
                    "scene": ex["key"],
                    "images": images,
                    "intrinsics": intr.to(device),
                    "extrinsics": c2w.to(device),
                }
    raise RuntimeError(f"No suitable scene with >=16 frames found under {dataset_root}")


def _build_volsplat(volsplat_root: Path, ckpt_path: Path, use_ckpt: bool):
    vs = str(volsplat_root.resolve())
    if vs not in sys.path:
        sys.path.insert(0, vs)

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.step_tracker import StepTracker
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    overrides = [
        "+experiment=re10k",
        "data_loader.train.batch_size=1",
        "model.encoder.num_scales=2",
        "model.encoder.upsample_factor=2",
        "model.encoder.lowest_feature_resolution=4",
        "model.encoder.monodepth_vit_type=vitb",
        "model.encoder.supervise_intermediate_depth=false",
        "mode=train",
    ]
    with initialize_config_dir(
        version_base=None, config_dir=str((volsplat_root / "config").resolve())
    ):
        cfg_dict = compose(config_name="main", overrides=overrides)
    set_cfg(cfg_dict)
    cfg = load_typed_root_config(cfg_dict)

    encoder, vis = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    model = ModelWrapper(
        cfg.optimizer, cfg.test, cfg.train, encoder, vis, decoder, get_losses(cfg.loss), StepTracker()
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt, strict=False)

    if use_ckpt:
        _wrap_sparse_unet_checkpointing(model.encoder.spare_unet)

    return model.cuda()


def _profile_train_setting(
    volsplat_root: Path,
    ckpt_path: Path,
    scene: Dict[str, torch.Tensor],
    n_ctx: int,
    n_tgt: int,
    use_ckpt: bool,
    lpips_views: int = 2,
    n_warmup: int = 2,
    n_iters: int = 5,
) -> Dict[str, object]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        model = _build_volsplat(volsplat_root, ckpt_path, use_ckpt=use_ckpt)
        # 12 GB recipe: freeze 2D encoders (depth_predictor + feature_upsampler)
        for p in model.encoder.depth_predictor.parameters():
            p.requires_grad = False
        for p in model.encoder.feature_upsampler.parameters():
            p.requires_grad = False
        model.encoder.depth_predictor.eval()
        model.encoder.feature_upsampler.eval()
        model.encoder.gaussian_regressor.train()
        model.encoder.spare_unet.train()
        model.encoder.gaussian_head.train()
        model.encoder.gaussian_adapter.train()

        # Monkey-patch depth_predictor and feature_upsampler to run in no_grad + bf16 autocast
        orig_dp_fwd = model.encoder.depth_predictor.forward
        orig_fu_fwd = model.encoder.feature_upsampler.forward

        def dp_bf16(*args, **kwargs):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = orig_dp_fwd(*args, **kwargs)
            # Cast outputs back to fp32 for downstream fp32 sparse 3D U-Net
            return _cast_fp32(out)

        def fu_bf16(*args, **kwargs):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = orig_fu_fwd(*args, **kwargs)
            return _cast_fp32(out)

        model.encoder.depth_predictor.forward = dp_bf16
        model.encoder.feature_upsampler.forward = fu_bf16

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)

        from lpips import LPIPS

        lpips_fn = LPIPS(net="vgg").cuda().eval()
        for p in lpips_fn.parameters():
            p.requires_grad = False

        # Slice context & target views
        ctx_imgs = scene["images"][:n_ctx].unsqueeze(0)
        ctx_ext = scene["extrinsics"][:n_ctx].unsqueeze(0)
        ctx_int = scene["intrinsics"][:n_ctx].unsqueeze(0)
        tgt_imgs = scene["images"][n_ctx : n_ctx + n_tgt].unsqueeze(0)
        tgt_ext = scene["extrinsics"][n_ctx : n_ctx + n_tgt].unsqueeze(0)
        tgt_int = scene["intrinsics"][n_ctx : n_ctx + n_tgt].unsqueeze(0)

        context = {
            "image": ctx_imgs,
            "extrinsics": ctx_ext,
            "intrinsics": ctx_int,
            "near": torch.full((1, n_ctx), 0.5, device="cuda"),
            "far": torch.full((1, n_ctx), 100.0, device="cuda"),
        }
        tgt_near = torch.full((1, n_tgt), 0.5, device="cuda")
        tgt_far = torch.full((1, n_tgt), 100.0, device="cuda")

        times = []
        n_gauss_last = 0
        for it in range(n_warmup + n_iters):
            torch.cuda.synchronize()
            if it == n_warmup:
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            enc_out = model.encoder(context, global_step=it)
            gaussians = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
            n_gauss_last = int(gaussians.means.shape[1])

            dec_out = model.decoder(
                gaussians, tgt_ext, tgt_int, tgt_near, tgt_far, (256, 256), depth_mode=None
            )
            pred = dec_out.color  # [1, n_tgt, 3, 256, 256]
            loss_mse = F.mse_loss(pred, tgt_imgs)

            # LPIPS on 1-2 target views per step
            k_lp = min(lpips_views, n_tgt)
            loss_lp = lpips_fn(pred[0, :k_lp], tgt_imgs[0, :k_lp], normalize=True).mean()
            loss = loss_mse + 0.05 * loss_lp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
            optimizer.step()

            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if it >= n_warmup:
                times.append(dt)

        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
        sec_per_step = sum(times) / len(times)
        result = {
            "n_ctx": n_ctx,
            "n_tgt": n_tgt,
            "recompute": use_ckpt,
            "oom": False,
            "peak_alloc_gb": round(peak_alloc_gb, 3),
            "peak_reserved_gb": round(peak_res_gb, 3),
            "sec_per_step": round(sec_per_step, 3),
            "steps_per_day": int(round(86400.0 / sec_per_step)),
            "gaussians": n_gauss_last,
            "trainable_params_m": round(sum(p.numel() for p in trainable_params) / 1e6, 2),
        }
    except torch.cuda.OutOfMemoryError:
        result = {
            "n_ctx": n_ctx,
            "n_tgt": n_tgt,
            "recompute": use_ckpt,
            "oom": True,
            "peak_alloc_gb": None,
            "peak_reserved_gb": None,
            "sec_per_step": None,
            "steps_per_day": None,
            "gaussians": None,
            "trainable_params_m": None,
        }
    finally:
        for obj_name in ("model", "optimizer", "lpips_fn"):
            if obj_name in locals():
                del locals()[obj_name]
        gc.collect()
        torch.cuda.empty_cache()

    return result


@torch.no_grad()
def _profile_inference(
    volsplat_root: Path,
    ckpt_path: Path,
    scene: Dict[str, torch.Tensor],
    n_ctx_list: List[int],
    n_tgt: int = 8,
) -> List[Dict[str, object]]:
    out = []
    for n_ctx in n_ctx_list:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            model = _build_volsplat(volsplat_root, ckpt_path, use_ckpt=False).eval()
            ctx_imgs = scene["images"][:n_ctx].unsqueeze(0)
            ctx_ext = scene["extrinsics"][:n_ctx].unsqueeze(0)
            ctx_int = scene["intrinsics"][:n_ctx].unsqueeze(0)
            tgt_imgs = scene["images"][:n_tgt].unsqueeze(0)
            tgt_ext = scene["extrinsics"][:n_tgt].unsqueeze(0)
            tgt_int = scene["intrinsics"][:n_tgt].unsqueeze(0)

            context = {
                "image": ctx_imgs,
                "extrinsics": ctx_ext,
                "intrinsics": ctx_int,
                "near": torch.full((1, n_ctx), 0.5, device="cuda"),
                "far": torch.full((1, n_ctx), 100.0, device="cuda"),
            }
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enc_out = model.encoder(context, global_step=0)
            gaussians = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
            _ = model.decoder(
                gaussians,
                tgt_ext,
                tgt_int,
                torch.full((1, n_tgt), 0.5, device="cuda"),
                torch.full((1, n_tgt), 100.0, device="cuda"),
                (256, 256),
                depth_mode=None,
            )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            out.append(
                {
                    "n_ctx": n_ctx,
                    "n_tgt": n_tgt,
                    "oom": False,
                    "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3),
                    "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024.0 ** 3), 3),
                    "sec_total": round(dt, 3),
                    "gaussians": int(gaussians.means.shape[1]),
                }
            )
            del model
        except torch.cuda.OutOfMemoryError:
            out.append({"n_ctx": n_ctx, "n_tgt": n_tgt, "oom": True})
        gc.collect()
        torch.cuda.empty_cache()
    return out


def _cast_fp32(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: _cast_fp32(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cast_fp32(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_fp32(v) for v in obj)
    return obj


def main() -> None:
    p = argparse.ArgumentParser(description="Profile VolSplat 12 GB training recipe (Task 0.7).")
    p.add_argument("--volsplat_root", type=str, default="third_party/volsplat")
    p.add_argument(
        "--checkpoint",
        type=str,
        default="../volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt",
    )
    p.add_argument("--dataset_root", type=str, default="../re10k")
    p.add_argument("--output_json", type=str, default="reports/0.7_profile.json")
    args = p.parse_args()

    device = torch.device("cuda")
    volsplat_root = Path(args.volsplat_root)
    ckpt_path = Path(args.checkpoint)
    dataset_root = Path(args.dataset_root)

    scene = _load_sample_scene(dataset_root, device)
    print(f"Profiling on real RE10K scene: {scene['scene']} | GPU: {torch.cuda.get_device_name(0)}")

    print("\n=== Inference VRAM check (6 and 8 context views, 8 target views, fp32) ===")
    inf_results = _profile_inference(volsplat_root, ckpt_path, scene, n_ctx_list=[6, 8], n_tgt=8)
    for r in inf_results:
        print(r, flush=True)

    print("\n=== Training 12 GB recipe sweep (ctx in {2,3,4} x tgt in {2,4} x ckpt in {False,True}) ===")
    train_results = []
    for n_ctx in (2, 3, 4):
        for n_tgt in (2, 4):
            for use_ckpt in (False, True):
                r = _profile_train_setting(
                    volsplat_root=volsplat_root,
                    ckpt_path=ckpt_path,
                    scene=scene,
                    n_ctx=n_ctx,
                    n_tgt=n_tgt,
                    use_ckpt=use_ckpt,
                )
                print(r, flush=True)
                train_results.append(r)

    # Pick largest setting under 11.0 GB peak allocated (preferring more ctx, then more tgt, then faster)
    under_11 = [
        r for r in train_results if not r["oom"] and r["peak_alloc_gb"] <= 11.0
    ]
    best = None
    if under_11:
        best = max(
            under_11,
            key=lambda r: (r["n_ctx"], r["n_tgt"], -r["sec_per_step"]),
        )

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "scene": scene["scene"],
        "inference": inf_results,
        "training": train_results,
        "recommended_under_11gb": best,
        "gate3_pass": best is not None,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print("\nRecommended (<11 GB):", best)
    print("Gate 3 PASS:", payload["gate3_pass"])


if __name__ == "__main__":
    main()
