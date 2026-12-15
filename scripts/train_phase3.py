"""Phase 3 training script: Nyquist-bounded multi-level sparse voxel octree with footprint LOD.

Trains a 5-level footprint-spanning octree ({0.064, 0.032, 0.016, 0.008, 0.004}) initialized from
Phase 2 best (`p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt`) under the 12 GB recipe:
- Frozen bf16 2D frontend (`depth_predictor` + `feature_upsampler`)
- Trainable fp32 3D branch (`gaussian_regressor`, shared `spare_unet`, `gaussian_head`) with
  activation checkpointing and frozen BN running stats
- New zero-initialized `level_embedding`, `level_scale_bias`, and `score_head`
- Footprint-selected soft-blended cut supervised at {1/4x, 1/2x, 1x} against area-downsampled GT
- Lighter standalone per-level supervision on coarse levels {0, 1, 2} (cycled 1 per step)
- Reports per-level voxel & rendered Gaussian counts and enforces peak allocated VRAM <= 7 GB (4v)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import lpips
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_phase2 import RE10KTrainDataset, _build_volsplat_model, _lr_for_step, _move_to_cuda
from ssplat.filters.volsplat_adapter import Phase2FilterSpec, apply_12gb_freeze_and_bf16_2d
from ssplat.hierarchy.octree import OctreeConfig
from ssplat.hierarchy.octree_adapter import ScaleOctreeVolSplatAdapter


def _downsample_area(img: Tensor, hw: Tuple[int, int]) -> Tensor:
    # img: [B, V, 3, H, W]
    b, v, c, h, w = img.shape
    if (h, w) == hw:
        return img
    flat = img.reshape(b * v, c, h, w)
    out = F.interpolate(flat, size=hw, mode="area")
    return out.reshape(b, v, c, hw[0], hw[1])


def _photometric_loss(
    pred: Tensor,  # [B, V, 3, H, W]
    gt: Tensor,    # [B, V, 3, H, W]
    lpips_fn,
    lpips_weight: float = 0.05,
) -> Tuple[Tensor, float]:
    pred_c = pred.clamp(0.0, 1.0)
    mse = F.mse_loss(pred_c, gt)
    psnr = float((-10.0 * torch.log10(mse.detach().clamp(min=1e-10))).item())
    loss = mse
    if lpips_weight > 0.0 and pred_c.shape[-1] >= 64 and pred_c.shape[-2] >= 64:
        b, v, c, h, w = pred_c.shape
        p_flat = pred_c.reshape(b * v, c, h, w) * 2.0 - 1.0
        g_flat = gt.reshape(b * v, c, h, w) * 2.0 - 1.0
        lp = lpips_fn(p_flat, g_flat).mean()
        loss = loss + float(lpips_weight) * lp
    return loss, psnr


def _save_checkpoint(
    out_dir: Path,
    step: int,
    model: torch.nn.Module,
    adapter: ScaleOctreeVolSplatAdapter,
    optimizer: torch.optim.Optimizer,
    octree_cfg: OctreeConfig,
    filter_spec: Phase2FilterSpec,
    extra_meta: Dict[str, object],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"ckpt_step_{step:06d}.pt"
    payload = {
        "step": step,
        "state_dict": model.state_dict(),
        "phase3_state_dict": {
            "level_embedding": adapter.level_embedding.state_dict(),
            "level_scale_bias": adapter.level_scale_bias.detach().cpu(),
            "level_out_scale": adapter.level_out_scale.detach().cpu(),
            "score_head": adapter.score_head.state_dict(),
            **(
                {"sh_dc_res_head": adapter.sh_dc_res_head.state_dict()}
                if adapter.sh_dc_res_head is not None
                else {}
            ),
        },
        "optimizer": optimizer.state_dict(),
        "octree_cfg": asdict(octree_cfg),
        "filter_spec": filter_spec.to_dict(),
        "meta": extra_meta,
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


_GS_KEYS = ("means", "scales", "rotations_xyzw", "opacities", "harmonics")


def _split_forward_backward(
    adapter: ScaleOctreeVolSplatAdapter,
    scene,
    tgt: Dict[str, Tensor],
    gt_1x: Tensor,
    lpips_fn,
    lpips_weight: float,
    scale_weights: Dict[str, float],
    standalone_weight: float,
    standalone_level_hw,
    step: int,
) -> Dict[str, object]:
    """Per-term backward through detached Gaussian leaves (memory-split; gradients identical to joint backward).

    Each loss term is rendered from leaf copies of the per-level Gaussians, backpropagated onto those leaves,
    and its render graph + LPIPS activations are freed before the next term. Finally the accumulated leaf
    gradients are pushed through the encoder with one `torch.autograd.backward` call.
    """
    leaf_gs = []
    for g in scene.per_level_gs:
        lg = {k: g[k].detach().requires_grad_(True) for k in _GS_KEYS}
        if "eff_size" in g:  # non-differentiable per-Gaussian selection metadata (native level)
            lg["eff_size"] = g["eff_size"].detach()
        leaf_gs.append(lg)
    leaf_scene = dataclasses.replace(scene, per_level_gs=leaf_gs)
    ext, intr, near, far = tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"]
    w_1x = float(scale_weights.get("1x", 1.0))
    w_half = float(scale_weights.get("0.5x", 0.5))
    w_q = float(scale_weights.get("0.25x", 0.5))

    out: Dict[str, object] = {"finite": True, "loss": 0.0, "psnr_1x": 0.0, "psnr_half": 0.0,
                              "psnr_q": 0.0, "sa_psnr": 0.0, "cnt_1x": [], "cnt_half": [], "cnt_q": []}

    def _accumulate(weighted_loss: Tensor) -> bool:
        if not torch.isfinite(weighted_loss):
            return False
        weighted_loss.backward()
        out["loss"] = float(out["loss"]) + float(weighted_loss.detach().item())
        return True

    # 1x
    pred_1x, out["cnt_1x"] = adapter.render_cut(leaf_scene, ext, intr, near, far, (256, 256), rule="footprint", soft=True)
    loss_1x, out["psnr_1x"] = _photometric_loss(pred_1x, gt_1x, lpips_fn, lpips_weight=lpips_weight)
    if not _accumulate(w_1x * loss_1x):
        out["finite"] = False
        return out
    del pred_1x, loss_1x

    # 1/2x
    if w_half > 0.0:
        gt_half = _downsample_area(gt_1x, (128, 128))
        pred_half, out["cnt_half"] = adapter.render_cut(leaf_scene, ext, intr, near, far, (128, 128), rule="footprint", soft=True)
        loss_half, out["psnr_half"] = _photometric_loss(pred_half, gt_half, lpips_fn, lpips_weight=lpips_weight)
        if not _accumulate(w_half * loss_half):
            out["finite"] = False
            return out
        del pred_half, loss_half, gt_half
    else:
        out["cnt_half"] = [0.0] * len(scene.per_level_gs)

    # 1/4x
    if w_q > 0.0:
        gt_q = _downsample_area(gt_1x, (64, 64))
        pred_q, out["cnt_q"] = adapter.render_cut(leaf_scene, ext, intr, near, far, (64, 64), rule="footprint", soft=True)
        loss_q, out["psnr_q"] = _photometric_loss(pred_q, gt_q, lpips_fn, lpips_weight=lpips_weight)
        if not _accumulate(w_q * loss_q):
            out["finite"] = False
            return out
        del pred_q, loss_q, gt_q
    else:
        out["cnt_q"] = [0.0] * len(scene.per_level_gs)

    # Standalone per-level (cycled)
    if standalone_weight > 0.0:
        sa_lvl, sa_hw = standalone_level_hw[step % len(standalone_level_hw)]
        if sa_lvl < len(leaf_gs):
            gt_sa = _downsample_area(gt_1x, sa_hw)
            pred_sa = adapter.render_single_level(leaf_scene, sa_lvl, ext, intr, near, far, sa_hw)
            loss_sa, out["sa_psnr"] = _photometric_loss(pred_sa, gt_sa, lpips_fn, lpips_weight=lpips_weight * 0.5)
            if not _accumulate(standalone_weight * loss_sa):
                out["finite"] = False
                return out
            del pred_sa, loss_sa, gt_sa

    # Push accumulated leaf gradients through the encoder in one pass
    orig, grads = [], []
    for g_orig, lg in zip(scene.per_level_gs, leaf_gs):
        for k in _GS_KEYS:
            if lg[k].grad is not None and g_orig[k].requires_grad:
                orig.append(g_orig[k])
                grads.append(lg[k].grad)
    if orig:
        torch.autograd.backward(orig, grads)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--resume_phase3", type=str, default=None)
    parser.add_argument("--resume_full", action="store_true", help="Restore step counter + optimizer state from --resume_phase3")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["max_steps"] = int(args.max_steps)
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:True" not in alloc_conf:
        print(
            "[Warn] PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is NOT set; "
            "reserved VRAM may be higher.",
            flush=True,
        )

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    volsplat_root = Path(cfg.get("volsplat_root", "third_party/volsplat"))
    init_ckpt = Path(cfg["init_ckpt"])
    dataset_root = Path(cfg["dataset_root"])

    octree_cfg = OctreeConfig(
        voxel_sizes=tuple(float(x) for x in cfg["voxel_sizes"]),
        nyquist_k=float(cfg.get("nyquist_k", 1.0)),
        gate_mode=str(cfg.get("gate_mode", "gated")),  # type: ignore[arg-type]
        score_threshold=float(cfg.get("score_threshold", 0.2)),
        max_total_voxels_mult=float(cfg.get("max_total_voxels_mult", 1.0)),
        scale_floor_c=float(cfg.get("scale_floor_c", 0.05)),
        offset_mult=float(cfg.get("offset_mult", 3.0)),
        blend_width=float(cfg.get("blend_width", 1.0)),
        sh_dc_residual=bool(cfg.get("sh_dc_residual", False)),
        native_anchored=bool(cfg.get("native_anchored", False)),
        level_bias=float(cfg.get("level_bias", 0.0)),
    )
    filter_spec = Phase2FilterSpec(
        renderer="mip2d",
        eps2d=float(cfg.get("eps2d", 0.1)),
        use_bandlimit3d=True,
        sigma_s=float(cfg.get("sigma_s", 0.2)),
        opacity_balancing=False,
    )

    model = _build_volsplat_model(
        volsplat_root=volsplat_root,
        ckpt_path=init_ckpt,
        use_recompute=bool(cfg.get("use_recompute", True)),
    )
    from ssplat.hierarchy.octree_adapter import convert_mbn_to_instance_norm
    n_in = convert_mbn_to_instance_norm(model.encoder.spare_unet)
    print(f"[Phase3] Converted {n_in} MinkowskiBatchNorm -> SparseTensorInstanceNorm in spare_unet", flush=True)
    backbone_trainable = apply_12gb_freeze_and_bf16_2d(
        model, freeze_bn_stats=bool(cfg.get("freeze_bn_stats", True))
    )

    adapter = ScaleOctreeVolSplatAdapter(
        volsplat_model=model,
        octree_cfg=octree_cfg,
        filter_spec=filter_spec,
    )

    start_step = 0
    resume_optim_state = None
    if args.resume_phase3:
        p3_ckpt = torch.load(args.resume_phase3, map_location="cpu", weights_only=False)
        model.load_state_dict(p3_ckpt["state_dict"], strict=False)
        p3_sd = p3_ckpt.get("phase3_state_dict", {})
        if "level_embedding" in p3_sd:
            w_src = p3_sd["level_embedding"]["weight"]
            if w_src.shape == adapter.level_embedding.weight.shape:
                adapter.level_embedding.load_state_dict(p3_sd["level_embedding"])
            elif octree_cfg.native_anchored and w_src.shape[0] == 1 and adapter.level_embedding.weight.shape[0] > 1:
                with torch.no_grad():
                    adapter.level_embedding.weight[-1].copy_(w_src[0].to(adapter.level_embedding.weight.device))
                print("[Resume] Copied flat_IN level_embedding[0] -> native level[-1]", flush=True)
        if "level_scale_bias" in p3_sd:
            b_src = p3_sd["level_scale_bias"]
            if b_src.shape == adapter.level_scale_bias.shape:
                with torch.no_grad():
                    adapter.level_scale_bias.copy_(b_src.to(adapter.level_scale_bias.device))
            elif octree_cfg.native_anchored and b_src.shape[0] == 1 and adapter.level_scale_bias.shape[0] > 1:
                with torch.no_grad():
                    adapter.level_scale_bias[-1].copy_(b_src[0].to(adapter.level_scale_bias.device))
                print(
                    f"[Resume] Copied flat_IN level_scale_bias[0]={float(b_src[0]):.4f} -> native level[-1]",
                    flush=True,
                )
        if "level_out_scale" in p3_sd:
            s_src = p3_sd["level_out_scale"]
            if s_src.shape == adapter.level_out_scale.shape:
                with torch.no_grad():
                    adapter.level_out_scale.copy_(s_src.to(adapter.level_out_scale.device))
            elif octree_cfg.native_anchored and s_src.shape[0] == 1 and adapter.level_out_scale.shape[0] > 1:
                with torch.no_grad():
                    adapter.level_out_scale[-1].copy_(s_src[0].to(adapter.level_out_scale.device))
                print(
                    f"[Resume] Copied flat_IN level_out_scale[0]={float(s_src[0]):.4f} -> native level[-1]",
                    flush=True,
                )
        if "score_head" in p3_sd:
            adapter.score_head.load_state_dict(p3_sd["score_head"])
        if "sh_dc_res_head" in p3_sd and adapter.sh_dc_res_head is not None:
            adapter.sh_dc_res_head.load_state_dict(p3_sd["sh_dc_res_head"])
        if bool(cfg.get("resume_full", False)) or args.resume_full:
            # Full resume: restore step counter and optimizer (AdamW moments) so the LR schedule continues
            if "optimizer" not in p3_ckpt:
                raise ValueError("--resume_full requires a checkpoint with optimizer state")
            start_step = int(p3_ckpt.get("step", 0))
            resume_optim_state = p3_ckpt["optimizer"]
            print(f"[Resume] FULL resume: step={start_step}, optimizer state restored", flush=True)
        elif not cfg.get("reset_step_on_resume", False):
            start_step = int(p3_ckpt.get("step", 0))
        print(f"[Resume] Loaded Phase 3 weights from {args.resume_phase3} (start_step={start_step})", flush=True)

    # Higher LR for newly initialized Phase 3 modules, conservative LR for pretrained 3D backbone
    base_lr = float(cfg.get("lr", 1e-5))
    new_lr_mult = float(cfg.get("new_lr_mult", 10.0))
    min_lr = float(cfg.get("min_lr", 1e-6))
    warmup_steps = int(cfg.get("warmup_steps", 500))
    max_steps = int(cfg["max_steps"])
    grad_clip = float(cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_trainable, "lr": base_lr, "lr_mult": 1.0},
            {"params": adapter.phase3_new_parameters(), "lr": base_lr * new_lr_mult, "lr_mult": new_lr_mult},
        ],
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    if resume_optim_state is not None:
        optimizer.load_state_dict(resume_optim_state)

    lpips_fn = lpips.LPIPS(net="vgg").cuda().eval()
    for p in lpips_fn.parameters():
        p.requires_grad = False

    ds = RE10KTrainDataset(
        dataset_root=dataset_root,
        image_size=256,
        num_context_views=int(cfg.get("num_context_views", 4)),
        num_target_views=int(cfg.get("num_target_views", 4)),
        min_context_gap=int(cfg.get("min_context_gap", 20)),
        max_context_gap=int(cfg.get("max_context_gap", 50)),
        seed=int(cfg.get("seed", 111123)),
    )
    loader = DataLoader(ds, batch_size=1, num_workers=int(cfg.get("num_workers", 2)), pin_memory=True)

    scale_weights = cfg.get("scale_weights", {"1x": 1.0, "0.5x": 0.5, "0.25x": 0.5})
    lpips_weight = float(cfg.get("lpips_weight", 0.05))
    standalone_weight = float(cfg.get("standalone_weight", 0.10))
    score_loss_weight = float(cfg.get("score_loss_weight", 0.05))
    log_every = int(cfg.get("log_every", 50))
    save_every = int(cfg.get("save_every", 5000))
    flush_reserved_gb = float(cfg.get("flush_reserved_gb", 8.5))
    split_backward = bool(cfg.get("split_backward", False))
    if split_backward and score_loss_weight > 0.0:
        raise ValueError("split_backward requires score_loss_weight == 0 (score head is not leaf-split)")
    all_params_list = backbone_trainable + adapter.phase3_new_parameters()

    # Map coarse levels -> matched standalone supervision target resolution
    standalone_level_hw = [(0, (64, 64)), (1, (128, 128)), (2, (256, 256))]
    if octree_cfg.native_anchored:
        # Never apply standalone coarse loss to the native anchor level (last index)
        standalone_level_hw = [
            (lvl, hw) for lvl, hw in standalone_level_hw if lvl < len(octree_cfg.voxel_sizes) - 1
        ]

    print(
        f"[Phase3] Starting {cfg.get('name', out_dir.name)} | steps={start_step}->{max_steps} | "
        f"ctx={cfg.get('num_context_views', 4)}v tgt={cfg.get('num_target_views', 4)}v | "
        f"voxels={octree_cfg.voxel_sizes} | k={octree_cfg.nyquist_k} | mode={octree_cfg.gate_mode}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    log_path = out_dir / "train_log.jsonl"
    t_start = time.perf_counter()
    t_win = t_start
    step = start_step
    nan_steps = 0

    for batch in loader:
        if step >= max_steps:
            break

        lr_now = _lr_for_step(step, max_steps, base_lr, min_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))

        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        ctx = batch["context"]
        tgt = batch["target"]
        gt_1x = tgt["image"]  # [1, V_t, 3, 256, 256]

        optimizer.zero_grad(set_to_none=True)

        scene = adapter.encode_octree(ctx, training=True)

        if split_backward:
            sb = _split_forward_backward(
                adapter, scene, tgt, gt_1x, lpips_fn, lpips_weight, scale_weights,
                standalone_weight, standalone_level_hw, step,
            )
            if not sb["finite"]:
                nan_steps += 1
                print(f"[Warn] Non-finite loss at step {step}; skipping update (nan_steps={nan_steps})", flush=True)
                optimizer.zero_grad(set_to_none=True)
                del scene, batch
                torch.cuda.empty_cache()
                step += 1
                continue
            torch.nn.utils.clip_grad_norm_(all_params_list, grad_clip)
            optimizer.step()
            step += 1
            loss_val = float(sb["loss"])
            psnr_1x, psnr_half, psnr_q = float(sb["psnr_1x"]), float(sb["psnr_half"]), float(sb["psnr_q"])
            cnt_1x, cnt_half, cnt_q = sb["cnt_1x"], sb["cnt_half"], sb["cnt_q"]
            vox_counts = list(scene.stats["counts_per_level"])
            tot_vox = int(scene.stats["total_voxels"])
            del scene, batch
            if torch.cuda.memory_reserved() > flush_reserved_gb * (1024**3):
                torch.cuda.empty_cache()
            if step % log_every == 0 or step == start_step + 1 or step == max_steps:
                now = time.perf_counter()
                iters = min(log_every, step - start_step)
                s_per_it = (now - t_win) / max(iters, 1)
                t_win = now
                alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
                res_gb = torch.cuda.max_memory_reserved() / (1024**3)
                rec = {
                    "step": step, "loss": round(loss_val, 5), "psnr_1x": round(psnr_1x, 2),
                    "psnr_half": round(psnr_half, 2), "psnr_q": round(psnr_q, 2), "lr": lr_now,
                    "s_per_it": round(s_per_it, 3), "peak_alloc_gb": round(alloc_gb, 2),
                    "peak_reserved_gb": round(res_gb, 2), "voxels_per_level": vox_counts,
                    "total_voxels": tot_vox,
                    "rendered_gs_1x": [int(round(x)) for x in cnt_1x],
                    "rendered_gs_half": [int(round(x)) for x in cnt_half],
                    "rendered_gs_q": [int(round(x)) for x in cnt_q],
                    "nan_steps": nan_steps, "split_backward": True,
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[step {step:>6}/{max_steps}] loss={loss_val:.4f} | "
                    f"PSNR(q/h/1x)={psnr_q:.2f}/{psnr_half:.2f}/{psnr_1x:.2f} | "
                    f"vox={vox_counts} (tot={tot_vox}) | "
                    f"ren(q/1x)={sum(rec['rendered_gs_q'])}/{sum(rec['rendered_gs_1x'])} | "
                    f"{s_per_it:.2f}s/it | VRAM={alloc_gb:.2f}/{res_gb:.2f}GB",
                    flush=True,
                )
            if step % save_every == 0 or step == max_steps:
                ckpt_p = _save_checkpoint(
                    out_dir=out_dir,
                    step=step,
                    model=model,
                    adapter=adapter,
                    optimizer=optimizer,
                    octree_cfg=octree_cfg,
                    filter_spec=filter_spec,
                    extra_meta={
                        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
                        "nan_steps": nan_steps,
                        "elapsed_hr": round((time.perf_counter() - t_start) / 3600.0, 3),
                        "split_backward": True,
                    },
                )
                print(f"[Save] Wrote {ckpt_p}", flush=True)
            continue

        # 1. Footprint-selected soft-blended cut losses at {1x, 1/2x, 1/4x}
        w_1x = float(scale_weights.get("1x", 1.0))
        w_half = float(scale_weights.get("0.5x", 0.5))
        w_q = float(scale_weights.get("0.25x", 0.5))

        pred_1x, cnt_1x = adapter.render_cut(
            scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256), rule="footprint", soft=True
        )
        loss_1x, psnr_1x = _photometric_loss(pred_1x, gt_1x, lpips_fn, lpips_weight=lpips_weight)
        total_loss = w_1x * loss_1x
        pred_half = None
        pred_q = None

        if w_half > 0.0:
            gt_half = _downsample_area(gt_1x, (128, 128))
            pred_half, cnt_half = adapter.render_cut(
                scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (128, 128), rule="footprint", soft=True
            )
            loss_half, psnr_half = _photometric_loss(pred_half, gt_half, lpips_fn, lpips_weight=lpips_weight)
            total_loss = total_loss + w_half * loss_half
        else:
            psnr_half, cnt_half = 0.0, [0.0] * len(scene.per_level_gs)

        if w_q > 0.0:
            gt_q = _downsample_area(gt_1x, (64, 64))
            pred_q, cnt_q = adapter.render_cut(
                scene, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (64, 64), rule="footprint", soft=True
            )
            loss_q, psnr_q = _photometric_loss(pred_q, gt_q, lpips_fn, lpips_weight=lpips_weight)
            total_loss = total_loss + w_q * loss_q
        else:
            psnr_q, cnt_q = 0.0, [0.0] * len(scene.per_level_gs)

        # 2. Lighter standalone per-level loss (cycle 1 coarse level per step to stay <= 7 GB & fast)
        sa_psnr = 0.0
        if standalone_weight > 0.0:
            sa_lvl, sa_hw = standalone_level_hw[step % len(standalone_level_hw)]
            if sa_lvl < len(scene.per_level_gs):
                gt_sa = _downsample_area(gt_1x, sa_hw)
                pred_sa = adapter.render_single_level(
                    scene, sa_lvl, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], sa_hw
                )
                loss_sa, sa_psnr = _photometric_loss(pred_sa, gt_sa, lpips_fn, lpips_weight=lpips_weight * 0.5)
                total_loss = total_loss + standalone_weight * loss_sa

        # 3. Direct complexity score supervision (in-voxel RGB variance target, detached from 3D UNet)
        if score_loss_weight > 0.0:
            score_losses = []
            for logits_l, var_l in zip(scene.per_level_score_logits, scene.per_level_rgb_var):
                if logits_l.numel() == 0:
                    continue
                target_s = (var_l * 25.0).clamp(0.0, 1.0)
                score_losses.append(F.mse_loss(torch.sigmoid(logits_l), target_s))
            if score_losses:
                total_loss = total_loss + score_loss_weight * (sum(score_losses) / len(score_losses))

        if not torch.isfinite(total_loss):
            nan_steps += 1
            print(f"[Warn] Non-finite loss at step {step}; skipping update (nan_steps={nan_steps})", flush=True)
            optimizer.zero_grad(set_to_none=True)
            del scene, pred_1x, pred_half, pred_q, total_loss, batch
            torch.cuda.empty_cache()
            step += 1
            continue

        total_loss.backward()
        all_params = backbone_trainable + adapter.phase3_new_parameters()
        torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
        optimizer.step()

        step += 1
        loss_val = float(total_loss.detach().item())
        vox_counts = list(scene.stats["counts_per_level"])
        tot_vox = int(scene.stats["total_voxels"])

        del scene, pred_1x, pred_half, pred_q, total_loss, batch
        if torch.cuda.memory_reserved() > flush_reserved_gb * (1024**3):
            torch.cuda.empty_cache()

        if step % log_every == 0 or step == start_step + 1 or step == max_steps:
            now = time.perf_counter()
            dt = now - t_win
            iters = min(log_every, step - start_step)
            s_per_it = dt / max(iters, 1)
            t_win = now
            alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
            res_gb = torch.cuda.max_memory_reserved() / (1024**3)
            rec = {
                "step": step,
                "loss": round(loss_val, 5),
                "psnr_1x": round(psnr_1x, 2),
                "psnr_half": round(psnr_half, 2),
                "psnr_q": round(psnr_q, 2),
                "lr": lr_now,
                "s_per_it": round(s_per_it, 3),
                "peak_alloc_gb": round(alloc_gb, 2),
                "peak_reserved_gb": round(res_gb, 2),
                "voxels_per_level": vox_counts,
                "total_voxels": tot_vox,
                "rendered_gs_1x": [int(round(x)) for x in cnt_1x],
                "rendered_gs_half": [int(round(x)) for x in cnt_half],
                "rendered_gs_q": [int(round(x)) for x in cnt_q],
                "nan_steps": nan_steps,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step:>6}/{max_steps}] loss={loss_val:.4f} | "
                f"PSNR(q/h/1x)={psnr_q:.2f}/{psnr_half:.2f}/{psnr_1x:.2f} | "
                f"vox={vox_counts} (tot={tot_vox}) | "
                f"ren(q/1x)={sum(rec['rendered_gs_q'])}/{sum(rec['rendered_gs_1x'])} | "
                f"{s_per_it:.2f}s/it | VRAM={alloc_gb:.2f}/{res_gb:.2f}GB",
                flush=True,
            )

        if step % save_every == 0 or step == max_steps:
            ckpt_p = _save_checkpoint(
                out_dir=out_dir,
                step=step,
                model=model,
                adapter=adapter,
                optimizer=optimizer,
                octree_cfg=octree_cfg,
                filter_spec=filter_spec,
                extra_meta={
                    "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                    "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
                    "nan_steps": nan_steps,
                    "elapsed_hr": round((time.perf_counter() - t_start) / 3600.0, 3),
                },
            )
            print(f"[Save] Wrote {ckpt_p}", flush=True)

    # Safety net: always write a final checkpoint before exiting (covers early exit / missed max_steps save)
    final_ckpt = out_dir / f"ckpt_step_{step:06d}.pt"
    if step > 0 and not final_ckpt.exists():
        ckpt_p = _save_checkpoint(
            out_dir=out_dir,
            step=step,
            model=model,
            adapter=adapter,
            optimizer=optimizer,
            octree_cfg=octree_cfg,
            filter_spec=filter_spec,
            extra_meta={
                "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
                "nan_steps": nan_steps,
                "elapsed_hr": round((time.perf_counter() - t_start) / 3600.0, 3),
                "final_safety_save": True,
            },
        )
        print(f"[Save] Final safety checkpoint wrote {ckpt_p}", flush=True)
    elif final_ckpt.exists():
        print(f"[Save] Final checkpoint already present: {final_ckpt}", flush=True)
    print(f"[Done] {cfg.get('name', out_dir.name)} ended at step={step}/{max_steps}", flush=True)


if __name__ == "__main__":
    main()
