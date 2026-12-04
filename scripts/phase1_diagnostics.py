"""Phase 1 Tasks 1.2 & 1.3 diagnostics (no training).

- Task 1.2 (Filter-binding rate):
  For every predicted Gaussian k (mean mu_k, covariance Sigma_k -> smallest scale s_min),
  compute max sampling frequency over context views:
      nu_hat_k = max_{i: visible_i(k)} (f_i / d_{ik})
  Report the fraction where the 3D smoothing filter bound exceeds s_min:
    - Primary (Plan 3 wording): sigma_s / nu_hat > s_min  with sigma_s = 0.2
    - Variance convention (Mip-Splatting / AA-Splat s=0.2 -> std = sqrt(0.2)/nu_hat): sqrt(0.2) / nu_hat > s_min
  Broken down by depth bin (closest visible context depth), for both frustum visibility
  and occlusion-aware (front-of-predicted-depth) visibility.

- Task 1.3 (Single-view anchors):
  In the 2-view setting (RE10K official 2v split), report the fraction of predicted
  Gaussians visible in exactly 1 context view (vs 2 views vs 0 views), under both
  frustum visibility and occlusion-aware depth visibility.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from eval.multiscale import (
    _load_depthsplat_model_and_loader,
    _load_volsplat_model_and_loader,
    _move_to_cuda,
    cov3d_to_scales_quats,
)

DEPTH_BIN_EDGES = [0.0, 1.5, 3.0, 6.0, 12.0, float("inf")]
DEPTH_BIN_LABELS = ["[0, 1.5)", "[1.5, 3.0)", "[3.0, 6.0)", "[6.0, 12.0)", "[12.0, inf)"]


@torch.no_grad()
def compute_visibility_and_nu_hat(
    means: Tensor,  # [N, 3]
    ctx_extrinsics_c2w: Tensor,  # [V, 4, 4]
    ctx_intrinsics_norm: Tensor,  # [V, 3, 3]
    ctx_near: Tensor,  # [V]
    ctx_far: Tensor,  # [V]
    ctx_depths: Tensor | None,  # [V, H, W] predicted context depths (optional)
    image_hw: Tuple[int, int] = (256, 256),
    occ_rel_tol: float = 0.05,
) -> Dict[str, Tensor]:
    """Compute per-Gaussian context visibility, max sampling rate nu_hat, and min depth."""
    H, W = image_hw
    V = ctx_extrinsics_c2w.shape[0]
    N = means.shape[0]
    device = means.device

    w2c = ctx_extrinsics_c2w.inverse()  # [V, 4, 4]
    R = w2c[:, :3, :3]  # [V, 3, 3]
    t = w2c[:, :3, 3]  # [V, 3]

    # Transform means to each camera frame: [V, N, 3]
    pts_cam = torch.einsum("vij,nj->vni", R, means) + t.unsqueeze(1)
    x, y, z = pts_cam[..., 0], pts_cam[..., 1], pts_cam[..., 2]

    fx = ctx_intrinsics_norm[:, 0, 0] * W  # [V]
    fy = ctx_intrinsics_norm[:, 1, 1] * H  # [V]
    cx = ctx_intrinsics_norm[:, 0, 2] * W  # [V]
    cy = ctx_intrinsics_norm[:, 1, 2] * H  # [V]
    f_mean = 0.5 * (fx + fy)  # [V]

    z_safe = torch.clamp(z, min=1e-6)
    u = fx[:, None] * (x / z_safe) + cx[:, None]
    v = fy[:, None] * (y / z_safe) + cy[:, None]

    in_frustum = (
        (z > ctx_near[:, None])
        & (z < ctx_far[:, None])
        & (u >= 0.0)
        & (u <= W - 1.0)
        & (v >= 0.0)
        & (v <= H - 1.0)
    )  # [V, N]

    # Occlusion-aware visibility: not behind the predicted context surface depth.
    if ctx_depths is not None:
        # Normalize (u, v) to [-1, 1] for grid_sample
        u_norm = 2.0 * (u / max(W - 1.0, 1.0)) - 1.0
        v_norm = 2.0 * (v / max(H - 1.0, 1.0)) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(2)  # [V, N, 1, 2]
        sampled_d = F.grid_sample(
            ctx_depths.unsqueeze(1),  # [V, 1, H, W]
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(1).squeeze(-1)  # [V, N]
        # Visible if within/in-front of predicted surface depth (with tolerance).
        vis_occ = in_frustum & (z <= sampled_d * (1.0 + occ_rel_tol))
    else:
        vis_occ = in_frustum

    nu_all = f_mean[:, None] / z_safe  # [V, N]

    def _summarize(vis_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        vis_count = vis_mask.sum(dim=0)  # [N]
        nu_masked = torch.where(vis_mask, nu_all, torch.zeros_like(nu_all))
        nu_hat = nu_masked.max(dim=0).values  # [N]
        z_masked = torch.where(vis_mask, z_safe, torch.full_like(z_safe, 1e9))
        min_depth = z_masked.min(dim=0).values
        # Fallback depth for 0-view Gaussians: closest positive z across cameras
        z_pos = torch.where(z > 0, z, torch.full_like(z, 1e9))
        fallback_d = z_pos.min(dim=0).values
        min_depth = torch.where(vis_count > 0, min_depth, fallback_d)
        return vis_count, nu_hat, min_depth

    vc_frus, nu_frus, d_frus = _summarize(in_frustum)
    vc_occ, nu_occ, d_occ = _summarize(vis_occ)

    return {
        "vis_count_frustum": vc_frus,
        "nu_hat_frustum": nu_frus,
        "min_depth_frustum": d_frus,
        "vis_count_occ": vc_occ,
        "nu_hat_occ": nu_occ,
        "min_depth_occ": d_occ,
    }


@torch.no_grad()
def run_diagnostics(args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.model == "volsplat":
        model, test_loader, _ = _load_volsplat_model_and_loader(
            volsplat_root=Path(args.volsplat_root),
            checkpoint_path=Path(args.checkpoint),
            dataset_root=Path(args.dataset_root),
            index_path=Path(args.index_path),
            num_context_views=args.num_context_views,
            test_chunk_interval=args.test_chunk_interval,
            seed=args.seed,
        )
    else:
        model, test_loader, _ = _load_depthsplat_model_and_loader(
            depthsplat_root=Path(args.depthsplat_root),
            checkpoint_path=Path(args.checkpoint),
            dataset_root=Path(args.dataset_root),
            index_path=Path(args.index_path),
            num_context_views=args.num_context_views,
            test_chunk_interval=args.test_chunk_interval,
            seed=args.seed,
        )

    sigma_s = args.sigma_s
    sqrt_s = math.sqrt(sigma_s)

    # Accumulators for both frustum and occlusion-aware visibility
    def _new_acc():
        return {
            "total": 0,
            "visible_total": 0,
            "bind_sigma_min": 0,
            "bind_sqrt_min": 0,
            "bind_sigma_mid": 0,
            "bind_sigma_max": 0,
            "vis_count_hist": {},
            "bins": {
                lbl: {
                    "count": 0,
                    "bind_sigma_min": 0,
                    "bind_sqrt_min": 0,
                    "ratio_sum": 0.0,
                }
                for lbl in DEPTH_BIN_LABELS
            },
        }

    acc_frus = _new_acc()
    acc_occ = _new_acc()
    s_min_quantiles: List[List[float]] = []
    scenes_done = 0

    for idx, batch in enumerate(test_loader):
        if args.max_scenes is not None and idx >= args.max_scenes:
            break
        batch = _move_to_cuda(batch)
        batch = model.data_shim(batch)

        vis_dump: Dict[str, Tensor] = {}
        enc_out = model.encoder(
            batch["context"],
            global_step=0,
            deterministic=False,
            visualization_dump=vis_dump,
        )
        raw_g = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
        ctx_depths = enc_out.get("depths", None) if isinstance(enc_out, dict) else None
        if ctx_depths is not None:
            ctx_depths = ctx_depths[0]  # [V, H, W]

        means = raw_g.means[0]  # [N, 3]
        if "scales" in vis_dump:
            scales = vis_dump["scales"][0]  # [N, 3]
        else:
            scales, _ = cov3d_to_scales_quats(raw_g.covariances[0])

        scales_sorted = torch.sort(scales, dim=-1).values
        s_min = scales_sorted[:, 0]
        s_mid = scales_sorted[:, 1]
        s_max = scales_sorted[:, 2]

        q_vals = torch.quantile(
            s_min.float(),
            torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=s_min.device),
        ).cpu().tolist()
        s_min_quantiles.append(q_vals)

        H, W = int(batch["context"]["image"].shape[-2]), int(batch["context"]["image"].shape[-1])
        stats = compute_visibility_and_nu_hat(
            means=means,
            ctx_extrinsics_c2w=batch["context"]["extrinsics"][0],
            ctx_intrinsics_norm=batch["context"]["intrinsics"][0],
            ctx_near=batch["context"]["near"][0],
            ctx_far=batch["context"]["far"][0],
            ctx_depths=ctx_depths,
            image_hw=(H, W),
            occ_rel_tol=args.occ_rel_tol,
        )

        for acc, key in [(acc_frus, "frustum"), (acc_occ, "occ")]:
            vc = stats[f"vis_count_{key}"]
            nu_hat = stats[f"nu_hat_{key}"]
            min_d = stats[f"min_depth_{key}"]

            n_scene = int(means.shape[0])
            vis_mask = vc > 0
            acc["total"] += n_scene
            acc["visible_total"] += int(vis_mask.sum().item())

            for c in range(args.num_context_views + 1):
                acc["vis_count_hist"][str(c)] = acc["vis_count_hist"].get(str(c), 0) + int((vc == c).sum().item())

            bound_sigma = torch.where(vis_mask, sigma_s / torch.clamp(nu_hat, min=1e-8), torch.zeros_like(nu_hat))
            bound_sqrt = torch.where(vis_mask, sqrt_s / torch.clamp(nu_hat, min=1e-8), torch.zeros_like(nu_hat))

            b_sig_min = vis_mask & (bound_sigma > s_min)
            b_sqrt_min = vis_mask & (bound_sqrt > s_min)
            b_sig_mid = vis_mask & (bound_sigma > s_mid)
            b_sig_max = vis_mask & (bound_sigma > s_max)

            acc["bind_sigma_min"] += int(b_sig_min.sum().item())
            acc["bind_sqrt_min"] += int(b_sqrt_min.sum().item())
            acc["bind_sigma_mid"] += int(b_sig_mid.sum().item())
            acc["bind_sigma_max"] += int(b_sig_max.sum().item())

            for bi, lbl in enumerate(DEPTH_BIN_LABELS):
                lo, hi = DEPTH_BIN_EDGES[bi], DEPTH_BIN_EDGES[bi + 1]
                bm = vis_mask & (min_d >= lo) & (min_d < hi)
                cnt = int(bm.sum().item())
                acc["bins"][lbl]["count"] += cnt
                if cnt > 0:
                    acc["bins"][lbl]["bind_sigma_min"] += int((bm & b_sig_min).sum().item())
                    acc["bins"][lbl]["bind_sqrt_min"] += int((bm & b_sqrt_min).sum().item())
                    ratio = (bound_sigma[bm] / torch.clamp(s_min[bm], min=1e-8)).clamp(max=100.0)
                    acc["bins"][lbl]["ratio_sum"] += float(ratio.sum().item())

        scenes_done += 1
        del enc_out, raw_g, vis_dump, stats
        torch.cuda.empty_cache()

        if scenes_done % 25 == 0 or scenes_done == 1:
            r_frus = acc_frus["bind_sigma_min"] / max(acc_frus["visible_total"], 1)
            r_occ = acc_occ["bind_sigma_min"] / max(acc_occ["visible_total"], 1)
            print(
                f"[{scenes_done}] total_G={acc_frus['total']:,} | "
                f"bind(0.2/nu > s_min) frus={100*r_frus:.2f}% occ={100*r_occ:.2f}%",
                flush=True,
            )

    def _finalize(acc: Dict) -> Dict:
        tot = max(acc["total"], 1)
        vtot = max(acc["visible_total"], 1)
        vis_fracs = {k: v / tot for k, v in acc["vis_count_hist"].items()}
        bins_out = {}
        for lbl in DEPTH_BIN_LABELS:
            b = acc["bins"][lbl]
            c = max(b["count"], 1)
            bins_out[lbl] = {
                "count": b["count"],
                "frac_of_visible": b["count"] / vtot,
                "bind_rate_sigma_min": b["bind_sigma_min"] / c,
                "bind_rate_sqrt_min": b["bind_sqrt_min"] / c,
                "mean_bound_to_smin_ratio": b["ratio_sum"] / c,
            }
        return {
            "total_gaussians": acc["total"],
            "visible_gaussians": acc["visible_total"],
            "visible_fraction": acc["visible_total"] / tot,
            "bind_rate_sigma_0p2_on_smin_visible": acc["bind_sigma_min"] / vtot,
            "bind_rate_sigma_0p2_on_smin_all": acc["bind_sigma_min"] / tot,
            "bind_rate_sqrt_0p2_on_smin_visible": acc["bind_sqrt_min"] / vtot,
            "bind_rate_sigma_0p2_on_smid_visible": acc["bind_sigma_mid"] / vtot,
            "bind_rate_sigma_0p2_on_smax_visible": acc["bind_sigma_max"] / vtot,
            "vis_count_fractions": vis_fracs,
            "single_view_anchor_fraction": vis_fracs.get("1", 0.0),
            "depth_bins": bins_out,
        }

    result = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "num_context_views": args.num_context_views,
        "num_scenes": scenes_done,
        "sigma_s": sigma_s,
        "sqrt_s": sqrt_s,
        "s_min_mean_quantiles_10_25_50_75_90": np.mean(s_min_quantiles, axis=0).tolist() if s_min_quantiles else [],
        "frustum": _finalize(acc_frus),
        "occlusion_aware": _finalize(acc_occ),
    }

    print(json.dumps(result, indent=2))
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 Tasks 1.2 & 1.3 diagnostics.")
    p.add_argument("--model", type=str, required=True, choices=["volsplat", "depthsplat"])
    p.add_argument("--volsplat_root", type=str, default="third_party/volsplat")
    p.add_argument("--depthsplat_root", type=str, default="third_party/depthsplat")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--dataset_root", type=str, required=True)
    p.add_argument("--index_path", type=str, required=True)
    p.add_argument("--num_context_views", type=int, default=6)
    p.add_argument("--test_chunk_interval", type=int, default=1)
    p.add_argument("--max_scenes", type=int, default=100)
    p.add_argument("--sigma_s", type=float, default=0.2)
    p.add_argument("--occ_rel_tol", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=111123)
    p.add_argument("--output_json", type=str, required=True)
    args = p.parse_args()
    run_diagnostics(args)


if __name__ == "__main__":
    main()
