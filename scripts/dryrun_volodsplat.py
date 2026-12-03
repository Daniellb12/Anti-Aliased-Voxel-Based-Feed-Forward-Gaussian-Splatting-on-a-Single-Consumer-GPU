"""Task 0.8: Dry-run weight transfer from VolSplat RE10K checkpoint into VoLoDSplat (DA2 ViT-B).

Constructs VoLoDSplat's sparse hierarchy components (`SparseHiUNetWithAttention`,
`SparseGaussianLevelsHead`) matched to VolSplat's Depth Anything V2 ViT-B
encoder (`in_channels=164`, `num_blocks=3`), remaps `spare_unet.* -> spare_net.unet.*`,
loads `volsplat-re10k-256x256.ckpt` with `strict=False`, and logs exact matched,
shape-mismatched, missing, and unexpected keys. No training is performed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def main() -> None:
    p = argparse.ArgumentParser(description="Task 0.8 VoLoDSplat DA2 ViT-B weight-transfer dry run.")
    p.add_argument(
        "--checkpoint",
        type=str,
        default="../volsplat-re10k-256x256/volsplat-re10k-256x256.ckpt",
    )
    p.add_argument("--volsplat_root", type=str, default="third_party/volsplat")
    p.add_argument("--volodsplat_root", type=str, default="third_party/volodsplat")
    p.add_argument("--output_md", type=str, default="reports/0.8_volodsplat_dryrun.md")
    p.add_argument("--output_json", type=str, default="reports/0.8_volodsplat_dryrun.json")
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint).resolve()
    volsplat_root = Path(args.volsplat_root).resolve()
    volodsplat_root = Path(args.volodsplat_root).resolve()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    vs_sd: Dict[str, torch.Tensor] = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    # 1. Build VolSplat DA2 ViT-B 2D frontend (shared with VoLoDSplat DA2 ViT-B config)
    sys.path.insert(0, str(volsplat_root))
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.config import load_typed_root_config
    from src.model.encoder import get_encoder

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    overrides = [
        "+experiment=re10k",
        "model.encoder.num_scales=2",
        "model.encoder.upsample_factor=2",
        "model.encoder.lowest_feature_resolution=4",
        "model.encoder.monodepth_vit_type=vitb",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(volsplat_root / "config")):
        cfg_dict = compose(config_name="main", overrides=overrides)
    cfg = load_typed_root_config(cfg_dict)
    vs_encoder, _ = get_encoder(cfg.model.encoder)

    # 2. Import VoLoDSplat's sparse 3D hierarchy modules (SparseHiUNetWithAttention, SparseGaussianLevelsHead)
    # Load by file path to avoid colliding with volsplat's `src` module in sys.modules.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "volod_sparse_net",
        str(volodsplat_root / "src/model/encoder/common/sparse_net.py"),
    )
    volod_sparse_net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(volod_sparse_net)

    # Construct a VoLoDSplat-with-DA2-ViT-B hybrid encoder (in_channels=164 matching ViT-B features=96)
    class VoLoDSplatDA2ViTB(nn.Module):
        def __init__(self, base_vs_encoder: nn.Module):
            super().__init__()
            # Shared 2D encoder + depth + feature upsampler + gaussian regressor + adapter
            self.depth_predictor = base_vs_encoder.depth_predictor
            self.feature_upsampler = base_vs_encoder.feature_upsampler
            self.gaussian_adapter = base_vs_encoder.gaussian_adapter
            self.gaussian_regressor = base_vs_encoder.gaussian_regressor
            # VoLoDSplat 3D hierarchical sparse network & multi-level head (in_channels=164 for ViT-B)
            in_ch = 3 + 96 + 64 + 1  # 164
            num_gp = self.gaussian_adapter.d_in + 3 + 1  # 38
            self.spare_net = volod_sparse_net.SparseHiUNetWithAttention(
                in_channels=in_ch,
                out_channels=in_ch,
                num_blocks=3,
                use_attention=False,
                max_levels=3,  # Plan 3 caps octree depth at 3 levels
                voxel_resolution=cfg.model.encoder.voxel_resolution,
                embed_level=True,
            )
            self.gaussian_head = volod_sparse_net.SparseGaussianLevelsHead(in_ch, num_gp)

    target_model = VoLoDSplatDA2ViTB(vs_encoder)
    target_sd = target_model.state_dict()

    # Strip "encoder." prefix from VolSplat Lightning checkpoint
    raw_enc_sd = {
        k[len("encoder.") :]: v
        for k, v in vs_sd.items()
        if k.startswith("encoder.")
    }

    # Test A: Direct strict=False load (no key remapping)
    direct_res = _analyze_load(target_sd, raw_enc_sd)

    # Test B: With simple prefix remap `spare_unet.` -> `spare_net.unet.`
    remapped_sd = {}
    for k, v in raw_enc_sd.items():
        if k.startswith("spare_unet."):
            remapped_sd["spare_net.unet." + k[len("spare_unet.") :]] = v
        else:
            remapped_sd[k] = v
    remapped_res = _analyze_load(target_sd, remapped_sd)

    # Actually execute torch load_state_dict(strict=False) on compatible keys to verify runtime load
    compat_sd = {
        k: v
        for k, v in remapped_sd.items()
        if k in target_sd and tuple(v.shape) == tuple(target_sd[k].shape)
    }
    incomp = target_model.load_state_dict(compat_sd, strict=False)

    summary = {
        "checkpoint": str(ckpt_path),
        "total_volsplat_encoder_keys": len(raw_enc_sd),
        "total_volodsplat_da2_vitb_keys": len(target_sd),
        "direct_load": direct_res,
        "remapped_load": remapped_res,
        "torch_strict_false_missing_count": len(incomp.missing_keys),
        "torch_strict_false_unexpected_count": len(incomp.unexpected_keys),
    }

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(summary, indent=2))

    md = _render_markdown(summary)
    Path(args.output_md).write_text(md)
    print(md)


def _analyze_load(
    target_sd: Dict[str, torch.Tensor], source_sd: Dict[str, torch.Tensor]
) -> Dict[str, object]:
    matched: List[str] = []
    shape_mismatch: List[Tuple[str, List[int], List[int]]] = []
    missing: List[str] = []
    unexpected: List[str] = []

    for k, tv in target_sd.items():
        if k not in source_sd:
            missing.append(k)
        else:
            sv = source_sd[k]
            if tuple(sv.shape) == tuple(tv.shape):
                matched.append(k)
            else:
                shape_mismatch.append((k, list(sv.shape), list(tv.shape)))

    for k in source_sd:
        if k not in target_sd:
            unexpected.append(k)

    matched_params = sum(target_sd[k].numel() for k in matched)
    total_target_params = sum(v.numel() for v in target_sd.values())
    return {
        "matched_count": len(matched),
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "shape_mismatch_count": len(shape_mismatch),
        "matched_params_m": round(matched_params / 1e6, 2),
        "total_target_params_m": round(total_target_params / 1e6, 2),
        "matched_param_pct": round(100.0 * matched_params / max(total_target_params, 1), 2),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": shape_mismatch,
    }


def _render_markdown(s: Dict[str, object]) -> str:
    d = s["direct_load"]
    r = s["remapped_load"]
    lines = [
        "# Task 0.8 Report: VoLoDSplat (DA2 ViT-B) Weight-Transfer Dry Run",
        "",
        "Dry run loading VolSplat's RE10K checkpoint (`volsplat-re10k-256x256.ckpt`) into",
        "VoLoDSplat configured with Depth Anything V2 ViT-B (`in_channels=164`, `max_levels=3`).",
        "No training was performed.",
        "",
        "## Summary",
        "",
        "| Mode | Matched Keys | Missing Keys | Unexpected Keys | Shape Mismatches | Matched Params |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Direct (`strict=False`) | {d['matched_count']} | {d['missing_count']} | {d['unexpected_count']} | {d['shape_mismatch_count']} | {d['matched_params_m']}M / {d['total_target_params_m']}M ({d['matched_param_pct']}%) |",
        f"| Remapped (`spare_unet.` -> `spare_net.unet.`) | {r['matched_count']} | {r['missing_count']} | {r['unexpected_count']} | {r['shape_mismatch_count']} | {r['matched_params_m']}M / {r['total_target_params_m']}M ({r['matched_param_pct']}%) |",
        "",
        "## Architectural Differences Found",
        "",
        "1. **2D Mono-depth frontend:** Upstream VoLoDSplat hardcodes `DepthAnything3` (`DA3-SMALL`, `features=64`, sparse `in_channels=132`), with DINOv2/DA2 commented out in `third_party/volodsplat/src/model/encoder/unimatch/mv_unimatch.py`. Porting VolSplat's DA2 ViT-B (`features=96`, sparse `in_channels=164`) lets 100% of the 2D encoder, DPT upsampler, Gaussian regressor, and `SparseGaussianLevelsHead` transfer cleanly.",
        "2. **3D Sparse UNet naming & normalization:** VolSplat names the U-Net `encoder.spare_unet.*` with `MinkowskiBatchNorm`, while VoLoDSplat wraps it as `encoder.spare_net.unet.*` with `MinkowskiInstanceNorm` (no affine parameters/running stats in ME InstanceNorm). Remapping `spare_unet.` -> `spare_net.unet.` transfers all 3D sparse convolution kernels & biases cleanly; BatchNorm stats (`*.norm.bn.*`) are dropped (unexpected).",
        "3. **New VoLoDSplat-only parameters (missing, freshly initialized):** `spare_net.attn_layer.*` (`FlashWindowAttention`, 512-d) and `spare_net.level_embedding.weight`.",
        "",
        "## Remapped Missing Keys (to be trained if 6.6 runs)",
        "",
    ]
    for k in r["missing_keys"]:
        lines.append(f"- `{k}`")
    lines += ["", "## Remapped Unexpected Keys (VolSplat BatchNorm stats not in VoLoDSplat InstanceNorm)", ""]
    for k in r["unexpected_keys"]:
        lines.append(f"- `{k}`")
    if r["shape_mismatches"]:
        lines += ["", "## Shape Mismatches", ""]
        for k, s1, s2 in r["shape_mismatches"]:
            lines.append(f"- `{k}`: ckpt={s1} vs target={s2}")
    lines += [
        "",
        "## Checkpoint Request Draft (Plan 2 fallback)",
        "",
        "> Subject: Request for VoLoDSplat RE10K pretrained checkpoint (SIGGRAPH Asia 2026)",
        "> ",
        "> Dear VoLoDSplat authors,",
        "> We are working on feed-forward multi-scale / anti-aliased 3D Gaussian Splatting and would like to include VoLoDSplat as our primary feed-forward LoD baseline on RealEstate10K. We noticed the repository (`pulangk97/VoLoDSplat`) does not yet link pretrained RE10K weights. Would you be willing to share your RE10K checkpoint (DA3-SMALL and/or DA2 ViT-B) for academic evaluation?",
        "> Best regards, Daniel",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
