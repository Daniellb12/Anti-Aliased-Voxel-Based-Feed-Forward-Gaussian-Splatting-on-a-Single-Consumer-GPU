"""Recalibrate MinkowskiBatchNorm / BatchNorm running stats via a no-grad 6-view pass on RE10K train.

Fixes the 4v-train vs 6v-eval BN running-stat shift on Phase 2 checkpoints without updating
any model weights. Optionally also tests transplanting original pretrained VolSplat BN stats.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from scripts.train_phase2 import RE10KTrainDataset, _build_volsplat_model, _move_to_cuda
from ssplat.filters.volsplat_adapter import apply_12gb_freeze_and_bf16_2d


def _collect_3d_bn_modules(model: nn.Module) -> List[nn.Module]:
    """Return all BatchNorm / MinkowskiBatchNorm modules inside the 3D branch."""
    targets = [
        model.encoder.gaussian_regressor,
        model.encoder.spare_unet,
        model.encoder.gaussian_head,
        model.encoder.gaussian_adapter,
    ]
    bns: List[nn.Module] = []
    for root in targets:
        for m in root.modules():
            # MinkowskiBatchNorm wraps an inner nn.BatchNorm1d at `.bn`
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                bns.append(m)
    return bns


@torch.no_grad()
def recalibrate_checkpoint(
    ckpt_path: Path,
    out_path: Path,
    volsplat_root: Path,
    dataset_root: Path,
    num_scenes: int = 500,
    num_context_views: int = 6,
    min_context_gap: int = 20,
    max_context_gap: int = 60,
    seed: int = 111123,
    transplant_from: Path | None = None,
) -> None:
    t0 = time.perf_counter()
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = raw_ckpt["state_dict"] if "state_dict" in raw_ckpt else raw_ckpt

    if transplant_from is not None:
        base_ckpt = torch.load(transplant_from, map_location="cpu", weights_only=False)
        base_sd = base_ckpt["state_dict"] if "state_dict" in base_ckpt else base_ckpt
        new_sd = {k: v.clone() if torch.is_tensor(v) else v for k, v in state_dict.items()}
        replaced = 0
        for k in list(new_sd.keys()):
            if k in base_sd and any(s in k for s in ("running_mean", "running_var", "num_batches_tracked")):
                if any(p in k for p in ("spare_unet", "gaussian_regressor", "gaussian_head")):
                    new_sd[k] = base_sd[k].clone()
                    replaced += 1
        out_payload = dict(raw_ckpt)
        out_payload["state_dict"] = new_sd
        out_payload["bn_calibration"] = f"transplanted_from_{transplant_from.name}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_payload, out_path)
        print(f"[Transplant] Replaced {replaced} BN stat tensors -> {out_path}", flush=True)
        return

    model = _build_volsplat_model(volsplat_root=volsplat_root, ckpt_path=ckpt_path, use_recompute=False)
    # Use bf16 frozen 2D encoders for speed & low VRAM, keeping 3D branch fp32
    apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    model.eval()

    bns = _collect_3d_bn_modules(model)
    orig_momenta: Dict[int, float | None] = {}
    for bn in bns:
        orig_momenta[id(bn)] = bn.momentum
        bn.reset_running_stats()
        bn.momentum = None  # Exact cumulative moving average across all N 6-view scenes
        bn.train()

    print(
        f"[Recalibrate] {ckpt_path} | {len(bns)} 3D BN layers | "
        f"{num_scenes} x {num_context_views}v RE10K train scenes",
        flush=True,
    )

    dataset = RE10KTrainDataset(
        dataset_root=dataset_root,
        image_size=256,
        num_context_views=num_context_views,
        num_target_views=1,
        min_context_gap=min_context_gap,
        max_context_gap=max_context_gap,
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=1, num_workers=4, pin_memory=True)

    seen = 0
    for batch in loader:
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        out = model.encoder(batch["context"], global_step=0, deterministic=False)
        del out, batch
        torch.cuda.empty_cache()
        seen += 1
        if seen % 50 == 0 or seen == num_scenes:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{seen:>4}/{num_scenes}] {elapsed:.1f}s ({seen/max(elapsed,1e-6):.1f} scenes/s) | "
                f"VRAM={torch.cuda.memory_allocated()/1024**3:.2f}/{torch.cuda.memory_reserved()/1024**3:.2f}GB",
                flush=True,
            )
        if seen >= num_scenes:
            break

    # Restore original momenta and eval mode
    for bn in bns:
        bn.momentum = orig_momenta[id(bn)]
        bn.eval()

    # Verify ONLY BN running stats changed relative to input checkpoint
    updated_sd = {k: v.cpu() for k, v in model.state_dict().items()}
    weight_max_diff = 0.0
    bn_max_diff = 0.0
    for k, v in updated_sd.items():
        if k in state_dict and torch.is_tensor(v) and v.is_floating_point():
            d = (v.float() - state_dict[k].float()).abs().max().item()
            if "running_mean" in k or "running_var" in k:
                bn_max_diff = max(bn_max_diff, d)
            else:
                weight_max_diff = max(weight_max_diff, d)

    assert weight_max_diff == 0.0, f"Unexpected weight drift during no-grad BN pass: {weight_max_diff}"

    out_payload = dict(raw_ckpt)
    out_payload["state_dict"] = updated_sd
    out_payload["bn_calibration"] = {
        "num_scenes": seen,
        "num_context_views": num_context_views,
        "min_context_gap": min_context_gap,
        "max_context_gap": max_context_gap,
        "seed": seed,
        "bn_max_diff": bn_max_diff,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, out_path)
    print(
        f"[Recalibrate DONE] {out_path} | weight_diff={weight_max_diff:.1e} | "
        f"bn_stat_max_diff={bn_max_diff:.4f} | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="No-grad 6-view BN stat recalibration on RE10K train split.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--volsplat_root", type=str, default="third_party/volsplat")
    p.add_argument("--dataset_root", type=str, default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--num_scenes", type=int, default=500)
    p.add_argument("--num_context_views", type=int, default=6)
    p.add_argument("--seed", type=int, default=111123)
    p.add_argument("--transplant_from", type=str, default=None)
    args = p.parse_args()

    recalibrate_checkpoint(
        ckpt_path=Path(args.checkpoint),
        out_path=Path(args.output),
        volsplat_root=Path(args.volsplat_root),
        dataset_root=Path(args.dataset_root),
        num_scenes=args.num_scenes,
        num_context_views=args.num_context_views,
        seed=args.seed,
        transplant_from=Path(args.transplant_from) if args.transplant_from else None,
    )


if __name__ == "__main__":
    main()
