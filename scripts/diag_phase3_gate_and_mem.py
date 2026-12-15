"""Phase 3 Pre-Training Diagnostics:
1. Item 1b: Nyquist gate diagnostic on p2_3a depths (fraction of 1x native voxels removed
   and 0.5x voxels allowed at k in {0.5, 1, 2}, overall and by depth bin, plus per-level counts).
2. Item 5: Memory allocator probe (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and
   MinkowskiEngine PYTORCH vs CUDA memory manager) for 4v+4t and 6v+2t training steps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from einops import rearrange, repeat
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_phase2 import RE10KTrainDataset, _build_volsplat_model, _move_to_cuda
from ssplat.filters.bandlimit3d import compute_sampling_frequency
from ssplat.filters.volsplat_adapter import (
    Phase2FilterSpec,
    ScaleVolSplatAdapter,
    apply_12gb_freeze_and_bf16_2d,
)


DEPTH_BINS: List[Tuple[str, float, float]] = [
    ("0.0-1.0", 0.0, 1.0),
    ("1.0-2.0", 1.0, 2.0),
    ("2.0-3.0", 2.0, 3.0),
    ("3.0-5.0", 3.0, 5.0),
    ("5.0-10.0", 5.0, 10.0),
    ("10.0+", 10.0, 1e9),
]


@torch.no_grad()
def _unproject_depths(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    depth: torch.Tensor,
    volsplat_root: Path,
) -> torch.Tensor:
    if str(volsplat_root) not in sys.path:
        sys.path.insert(0, str(volsplat_root))
    from src.geometry.projection import get_world_rays, sample_image_grid

    device = depth.device
    b, v, h, w = depth.shape
    intr = rearrange(intrinsics, "b v i j -> b v () () () i j")
    extr = rearrange(extrinsics, "b v i j -> b v () () () i j")
    depths = rearrange(depth, "b v h w -> b v (h w) () ()")
    uv_grid = sample_image_grid((h, w), device)[0]
    uv_grid = repeat(uv_grid, "h w c -> 1 v (h w) () () c", v=v)
    origins, directions = get_world_rays(uv_grid, extr, intr)
    world_coords = origins + directions * depths[..., None]
    world_coords = world_coords.squeeze(3).squeeze(3)  # [B, V, N, 3]
    return rearrange(world_coords, "b v n c -> (b v n) c")


@torch.no_grad()
def _quantize_centers(all_points: torch.Tensor, voxel_res: float) -> torch.Tensor:
    q = torch.round(all_points / voxel_res).long()
    unique_coords, inv, counts = torch.unique(q, dim=0, return_inverse=True, return_counts=True)
    num_v = unique_coords.shape[0]
    centers = torch.zeros((num_v, 3), device=all_points.device, dtype=all_points.dtype)
    centers.scatter_add_(0, inv.unsqueeze(1).expand(-1, 3), all_points)
    centers = centers / counts.view(-1, 1).float()
    return centers


@torch.no_grad()
def _best_view_depth_and_nu(
    centers: torch.Tensor,  # [N, 3]
    ctx_extrinsics_c2w: torch.Tensor,  # [1, V, 4, 4]
    ctx_intrinsics_norm: torch.Tensor,  # [1, V, 3, 3]
    hw: Tuple[int, int],
    fallback_voxel_size: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (nu_hat [N], d_best [N]) where d_best is depth in the best-sampling visible view."""
    means = centers.unsqueeze(0)  # [1, N, 3]
    nu_hat, _ = compute_sampling_frequency(
        means=means,
        ctx_extrinsics_c2w=ctx_extrinsics_c2w,
        ctx_intrinsics_norm=ctx_intrinsics_norm,
        ctx_image_hw=hw,
        sigma_s=0.2,
        fallback_voxel_size=fallback_voxel_size,
    )
    # Also compute depth in the best-sampling visible view
    rot_c2w = ctx_extrinsics_c2w[:, :, :3, :3]  # [1, V, 3, 3]
    pos_c2w = ctx_extrinsics_c2w[:, :, :3, 3]   # [1, V, 3]
    rel = means.unsqueeze(1) - pos_c2w.unsqueeze(2)  # [1, V, N, 3]
    p_cam = torch.einsum("bvnk,bvkj->bvnj", rel, rot_c2w)
    x_c, y_c, z_c = p_cam[..., 0], p_cam[..., 1], p_cam[..., 2]
    h_ctx, w_ctx = hw
    fx = (ctx_intrinsics_norm[:, :, 0, 0] * float(w_ctx)).unsqueeze(-1)
    fy = (ctx_intrinsics_norm[:, :, 1, 1] * float(h_ctx)).unsqueeze(-1)
    cx = (ctx_intrinsics_norm[:, :, 0, 2] * float(w_ctx)).unsqueeze(-1)
    cy = (ctx_intrinsics_norm[:, :, 1, 2] * float(h_ctx)).unsqueeze(-1)
    f_eff = 0.5 * (fx + fy)
    z_safe = z_c.clamp(min=1e-4)
    u = fx * (x_c / z_safe) + cx
    v_pix = fy * (y_c / z_safe) + cy
    vis = (z_c > 1e-4) & (u >= 0.0) & (u <= float(w_ctx)) & (v_pix >= 0.0) & (v_pix <= float(h_ctx))
    nu_per_view = torch.where(vis, f_eff / z_safe, torch.zeros_like(z_safe))
    best_v = nu_per_view.argmax(dim=1, keepdim=True)  # [1, 1, N]
    d_best = z_safe.gather(1, best_v).squeeze(1).squeeze(0)  # [N]
    return nu_hat.squeeze(0), d_best


@torch.no_grad()
def run_gate_diag(args: argparse.Namespace) -> None:
    volsplat_root = Path(args.volsplat_root)
    ckpt_path = Path(args.ckpt)
    dataset_root = Path(args.dataset_root)

    model = _build_volsplat_model(volsplat_root=volsplat_root, ckpt_path=ckpt_path, use_recompute=False)
    apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    model.eval()

    ks = [0.5, 1.0, 2.0]
    levels = [("128x", 0.128), ("64x", 0.064), ("32x", 0.032), ("16x", 0.016), ("8x", 0.008), ("4x", 0.004), ("2x", 0.002), ("1x", 0.001), ("0.5x", 0.0005)]

    results_by_v: Dict[str, object] = {}

    for num_views in args.views:
        ds = RE10KTrainDataset(
            dataset_root=dataset_root,
            image_size=256,
            num_context_views=num_views,
            num_target_views=1,
            min_context_gap=20,
            max_context_gap=50,
            seed=111123,
        )
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        # Accumulators
        level_total = {name: 0 for name, _ in levels}
        level_allowed = {name: {k: 0 for k in ks} for name, _ in levels}

        bin_1x_total = {bname: 0 for bname, _, _ in DEPTH_BINS}
        bin_1x_removed = {bname: {k: 0 for k in ks} for bname, _, _ in DEPTH_BINS}

        bin_05x_total = {bname: 0 for bname, _, _ in DEPTH_BINS}
        bin_05x_allowed = {bname: {k: 0 for k in ks} for bname, _, _ in DEPTH_BINS}

        n_scenes = 0
        t0 = time.perf_counter()
        for batch in loader:
            batch = _move_to_cuda(batch)
            batch = model.data_shim(batch)
            ctx = batch["context"]
            b, v, _, h, w = ctx["image"].shape

            # Run only the frozen 2D depth predictor (exact match to EncoderVolSplat)
            if v > 3:
                xyzs = ctx["extrinsics"][:, :, :3, -1].detach()
                cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
                cameras_dist_index = torch.argsort(cameras_dist_matrix)[:, :, :(model.encoder.cfg.local_mv_match + 1)]
            else:
                cameras_dist_index = None
            trans_features = model.encoder.depth_predictor(
                ctx["image"],
                attn_splits_list=[2],
                min_depth=1.0 / ctx["far"],
                max_depth=1.0 / ctx["near"],
                intrinsics=ctx["intrinsics"],
                extrinsics=ctx["extrinsics"],
                nn_matrix=cameras_dist_index,
            )
            depth = trans_features["depth_preds"][-1]  # [1, V, H, W]
            all_points = _unproject_depths(ctx["intrinsics"], ctx["extrinsics"], depth, volsplat_root)

            for lname, vres in levels:
                centers = _quantize_centers(all_points, vres)
                nu_hat, d_best = _best_view_depth_and_nu(
                    centers, ctx["extrinsics"], ctx["intrinsics"], (h, w), fallback_voxel_size=vres
                )
                footprint = 1.0 / nu_hat  # d / f_best
                n_v = int(centers.shape[0])
                level_total[lname] += n_v

                for k in ks:
                    allowed = vres >= (k * footprint)
                    level_allowed[lname][k] += int(allowed.sum().item())

                if lname == "1x":
                    for bname, lo, hi in DEPTH_BINS:
                        bmask = (d_best >= lo) & (d_best < hi)
                        bcnt = int(bmask.sum().item())
                        bin_1x_total[bname] += bcnt
                        if bcnt > 0:
                            fp_b = footprint[bmask]
                            for k in ks:
                                removed = (vres < (k * fp_b))
                                bin_1x_removed[bname][k] += int(removed.sum().item())
                elif lname == "0.5x":
                    for bname, lo, hi in DEPTH_BINS:
                        bmask = (d_best >= lo) & (d_best < hi)
                        bcnt = int(bmask.sum().item())
                        bin_05x_total[bname] += bcnt
                        if bcnt > 0:
                            fp_b = footprint[bmask]
                            for k in ks:
                                allowed_b = (vres >= (k * fp_b))
                                bin_05x_allowed[bname][k] += int(allowed_b.sum().item())

            del batch, trans_features, depth, all_points
            torch.cuda.empty_cache()
            n_scenes += 1
            if n_scenes >= args.num_scenes:
                break

        elapsed = time.perf_counter() - t0
        summary = {
            "num_views": num_views,
            "num_scenes": n_scenes,
            "elapsed_s": round(elapsed, 2),
            "mean_voxels_per_scene": {lname: round(level_total[lname] / n_scenes, 1) for lname, _ in levels},
            "mean_allowed_voxels_per_scene": {
                lname: {str(k): round(level_allowed[lname][k] / n_scenes, 1) for k in ks}
                for lname, _ in levels
            },
            "frac_1x_removed_overall": {
                str(k): round(1.0 - level_allowed["1x"][k] / max(level_total["1x"], 1), 4) for k in ks
            },
            "frac_05x_allowed_overall": {
                str(k): round(level_allowed["0.5x"][k] / max(level_total["0.5x"], 1), 4) for k in ks
            },
            "by_depth_bin_1x_removed": {
                bname: {
                    "frac_of_all_1x": round(bin_1x_total[bname] / max(level_total["1x"], 1), 4),
                    "removed_frac": {
                        str(k): round(bin_1x_removed[bname][k] / max(bin_1x_total[bname], 1), 4)
                        if bin_1x_total[bname] > 0 else None
                        for k in ks
                    },
                }
                for bname, _, _ in DEPTH_BINS
            },
            "by_depth_bin_05x_allowed": {
                bname: {
                    "frac_of_all_05x": round(bin_05x_total[bname] / max(level_total["0.5x"], 1), 4),
                    "allowed_frac": {
                        str(k): round(bin_05x_allowed[bname][k] / max(bin_05x_total[bname], 1), 4)
                        if bin_05x_total[bname] > 0 else None
                        for k in ks
                    },
                }
                for bname, _, _ in DEPTH_BINS
            },
        }
        results_by_v[f"{num_views}v"] = summary
        print(f"\n=== Nyquist Gate Diagnostic ({num_views}v, {n_scenes} scenes, {elapsed:.1f}s) ===")
        print("Mean ungated voxels/scene:", summary["mean_voxels_per_scene"])
        print("1x native REMOVED fraction:", summary["frac_1x_removed_overall"])
        print("0.5x fine ALLOWED fraction:", summary["frac_05x_allowed_overall"])
        print("Mean allowed voxels/scene:", summary["mean_allowed_voxels_per_scene"])
        print("\n1x native REMOVED by depth bin:")
        for bname, _, _ in DEPTH_BINS:
            row = summary["by_depth_bin_1x_removed"][bname]
            print(f"  d={bname:>8} ({row['frac_of_all_1x']*100:5.1f}% of 1x): {row['removed_frac']}")
        print("\n0.5x fine ALLOWED by depth bin:")
        for bname, _, _ in DEPTH_BINS:
            row = summary["by_depth_bin_05x_allowed"][bname]
            print(f"  d={bname:>8} ({row['frac_of_all_05x']*100:5.1f}% of 0.5x): {row['allowed_frac']}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results_by_v, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


def run_mem_probe(args: argparse.Namespace) -> None:
    import MinkowskiEngine as ME

    # Check ME memory manager options
    me_backend = args.me_backend
    if me_backend == "pytorch":
        ME.set_gpu_allocator(ME.GPUMemoryAllocatorType.PYTORCH)
    elif me_backend == "cuda":
        ME.set_gpu_allocator(ME.GPUMemoryAllocatorType.CUDA)

    volsplat_root = Path(args.volsplat_root)
    ckpt_path = Path(args.ckpt)
    dataset_root = Path(args.dataset_root)

    model = _build_volsplat_model(volsplat_root=volsplat_root, ckpt_path=ckpt_path, use_recompute=True)
    trainable = apply_12gb_freeze_and_bf16_2d(model, freeze_bn_stats=True)
    spec = Phase2FilterSpec(renderer="mip2d", eps2d=0.1, use_bandlimit3d=True, sigma_s=0.2, opacity_balancing=False)
    adapter = ScaleVolSplatAdapter(model, spec)
    opt = torch.optim.AdamW(trainable, lr=1e-5, weight_decay=1e-4)

    ds = RE10KTrainDataset(
        dataset_root=dataset_root,
        image_size=256,
        num_context_views=args.probe_ctx,
        num_target_views=args.probe_tgt,
        min_context_gap=20,
        max_context_gap=50,
        seed=111123,
    )
    loader = DataLoader(ds, batch_size=1, num_workers=0)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    step = 0
    for batch in loader:
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)
        opt.zero_grad(set_to_none=True)
        gs = adapter.encode_gaussians(batch["context"], global_step=step, training=True)
        n_gs = gs["means"].shape[1]
        tgt = batch["target"]
        pred = adapter.render_target(
            gs,
            extrinsics_c2w=tgt["extrinsics"],
            intrinsics_norm=tgt["intrinsics"],
            near=tgt["near"],
            far=tgt["far"],
            image_shape=(256, 256),
        )
        gt = batch["target"]["image"]
        loss = torch.nn.functional.mse_loss(pred, gt)
        loss.backward()
        opt.step()
        del gs, pred, gt, loss, batch
        if torch.cuda.memory_reserved() > 8.5 * 1024**3:
            torch.cuda.empty_cache()
        step += 1
        if step >= args.probe_steps:
            break

    elapsed = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_res = torch.cuda.max_memory_reserved() / 1024**3
    print(
        f"[MemProbe] alloc_conf={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'default')} | "
        f"me_backend={me_backend} | ctx={args.probe_ctx}v tgt={args.probe_tgt}v | "
        f"n_gs={n_gs} | {elapsed/step:.2f} s/it | "
        f"peak_alloc={peak_alloc:.2f} GB | peak_reserved={peak_res:.2f} GB",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["gate", "mem"], required=True)
    p.add_argument("--volsplat_root", default="third_party/volsplat")
    p.add_argument("--ckpt", default="outputs/p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt")
    p.add_argument("--dataset_root", default="/mnt/c/Users/Daniel/740_Test_Piece/re10k")
    p.add_argument("--num_scenes", type=int, default=50)
    p.add_argument("--views", type=int, nargs="+", default=[6, 4])
    p.add_argument("--out_json", default="reports/phase3/diag_nyquist_gate.json")
    p.add_argument("--me_backend", choices=["default", "pytorch", "cuda"], default="default")
    p.add_argument("--probe_ctx", type=int, default=6)
    p.add_argument("--probe_tgt", type=int, default=2)
    p.add_argument("--probe_steps", type=int, default=5)
    args = p.parse_args()
    if args.mode == "gate":
        run_gate_diag(args)
    else:
        run_mem_probe(args)


if __name__ == "__main__":
    main()
