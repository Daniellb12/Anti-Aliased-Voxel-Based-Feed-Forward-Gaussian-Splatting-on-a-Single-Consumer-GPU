"""Non-intrusive adapter wrapping VolSplat's EncoderVolSplat for Phase 2 filters.

Never modifies `third_party/volsplat/`. Captures `(scales, rotations_xyzw)` directly
from `GaussianAdapter_depth.forward` with full autograd intact, applies `bandlimit3d`
when enabled, and renders via either `mip2d` (`gsplat` antialiased) or VolSplat's
classic `dilation` (`diff_gaussian_rasterization`) decoder.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ssplat.filters.bandlimit3d import BandLimit3DConfig, apply_bandlimit_3d
from ssplat.filters.mip2d import render_mip2d_batched, xyzw_to_wxyz


@dataclass
class Phase2FilterSpec:
    renderer: Literal["dilation", "mip2d"] = "mip2d"
    eps2d: float = 0.3
    use_bandlimit3d: bool = False
    sigma_s: float = 0.2
    opacity_balancing: bool = False
    opacity_cap: float = 0.6
    tau_alpha_train: float = 0.1
    tau_alpha_test: float = 0.001

    def to_bandlimit_cfg(self) -> BandLimit3DConfig:
        return BandLimit3DConfig(
            sigma_s=self.sigma_s,
            opacity_balancing=self.opacity_balancing,
            opacity_cap=self.opacity_cap,
            tau_alpha_train=self.tau_alpha_train,
            tau_alpha_test=self.tau_alpha_test,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "renderer": self.renderer,
            "eps2d": self.eps2d,
            "use_bandlimit3d": self.use_bandlimit3d,
            "sigma_s": self.sigma_s,
            "opacity_balancing": self.opacity_balancing,
            "opacity_cap": self.opacity_cap,
            "tau_alpha_train": self.tau_alpha_train,
            "tau_alpha_test": self.tau_alpha_test,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Phase2FilterSpec":
        return cls(
            renderer=str(d.get("renderer", "mip2d")),  # type: ignore[arg-type]
            eps2d=float(d.get("eps2d", 0.3)),
            use_bandlimit3d=bool(d.get("use_bandlimit3d", False)),
            sigma_s=float(d.get("sigma_s", 0.2)),
            opacity_balancing=bool(d.get("opacity_balancing", False)),
            opacity_cap=float(d.get("opacity_cap", 0.6)),
            tau_alpha_train=float(d.get("tau_alpha_train", 0.1)),
            tau_alpha_test=float(d.get("tau_alpha_test", 0.001)),
        )


def wrap_sparse_unet_checkpointing(sparse_unet: nn.Module) -> None:
    """Enable activation recomputation on MinkowskiEngine SparseUNetWithAttention (12 GB recipe)."""
    import MinkowskiEngine as ME

    def _ckpt_me_block(block: nn.Module, x: ME.SparseTensor) -> ME.SparseTensor:
        coord_key = x.coordinate_map_key
        coord_mgr = x.coordinate_manager
        out_holder: List[ME.SparseTensor] = []

        def _fn(feats: Tensor) -> Tensor:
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
        out_holder.clear()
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

    sparse_unet.forward = types.MethodType(_forward_ckpt, sparse_unet)


def _cast_fp32(obj):
    if isinstance(obj, Tensor):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: _cast_fp32(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cast_fp32(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_fp32(v) for v in obj)
    return obj


def freeze_bn_running_stats(module: nn.Module) -> int:
    """Freeze BatchNorm / MinkowskiBatchNorm running_mean & running_var while keeping affine params trainable.

    Prevents batch_size=1 / 4-view fine-tuning from shifting running stats away from 6-view eval density.
    """
    frozen_count = 0
    for m in module.modules():
        cls_name = m.__class__.__name__
        if isinstance(m, nn.modules.batchnorm._BatchNorm) or "BatchNorm" in cls_name:
            m.eval()
            frozen_count += 1
    return frozen_count


def apply_12gb_freeze_and_bf16_2d(model: nn.Module, freeze_bn_stats: bool = True) -> List[nn.Parameter]:
    """Apply Plan 3's 12 GB recipe: freeze 2D encoders in bf16+no_grad; train 3D branch in fp32.

    When `freeze_bn_stats=True` (default), BatchNorm / MinkowskiBatchNorm layers in the trainable
    3D branch are kept in `.eval()` mode so their running_mean/running_var stay calibrated while
    their affine weight/bias parameters remain trainable.
    """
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
    if freeze_bn_stats:
        freeze_bn_running_stats(model.encoder.gaussian_regressor)
        freeze_bn_running_stats(model.encoder.spare_unet)
        freeze_bn_running_stats(model.encoder.gaussian_head)
        freeze_bn_running_stats(model.encoder.gaussian_adapter)

    orig_dp_fwd = model.encoder.depth_predictor.forward
    orig_fu_fwd = model.encoder.feature_upsampler.forward
    orig_gr_fwd = model.encoder.gaussian_regressor.forward

    def dp_bf16(*args, **kwargs):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = orig_dp_fwd(*args, **kwargs)
        out = _cast_fp32(out)
        # Reclaim fragmented temporary cost-volume cache from the frozen 2D encoder before 3D sparse U-Net.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out

    def fu_bf16(*args, **kwargs):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = orig_fu_fwd(*args, **kwargs)
        return _cast_fp32(out)

    def gr_ckpt(x: Tensor) -> Tensor:
        if torch.is_grad_enabled():
            x_req = x.detach().requires_grad_(True)
            return grad_checkpoint(orig_gr_fwd, x_req, use_reentrant=False)
        return orig_gr_fwd(x)

    model.encoder.depth_predictor.forward = dp_bf16
    model.encoder.feature_upsampler.forward = fu_bf16
    model.encoder.gaussian_regressor.forward = gr_ckpt

    return [p for p in model.parameters() if p.requires_grad]


class ScaleVolSplatAdapter(nn.Module):
    """Wraps a VolSplat ModelWrapper to extract (scales, rotations_xyzw), apply 3D band-limit
    filtering, and render with either `mip2d` or `dilation`.
    """

    def __init__(self, volsplat_model: nn.Module, spec: Phase2FilterSpec):
        super().__init__()
        self.model = volsplat_model
        self.spec = spec
        self._last_adapter_out = None
        # VolSplat calls `self.gaussian_adapter.forward(...)` directly (bypassing PyTorch
        # `__call__` hooks), so wrap `.forward` non-intrusively on the instance.
        orig_fwd = self.model.encoder.gaussian_adapter.forward

        def _wrapped_fwd(*args, **kwargs):
            out = orig_fwd(*args, **kwargs)
            self._last_adapter_out = out
            return out

        self.model.encoder.gaussian_adapter.forward = _wrapped_fwd

    def encode_gaussians(
        self,
        context: Dict[str, Tensor],
        global_step: int = 0,
        deterministic: bool = False,
        training: bool = True,
    ) -> Dict[str, Tensor]:
        """Run VolSplat encoder and apply 3D band-limit filter if enabled.

        Returns dict with:
          - means: [B, N, 3]
          - scales: [B, N, 3] (band-limited if use_bandlimit3d)
          - scales_raw: [B, N, 3] (pre-filter predicted residual scales)
          - rotations_xyzw: [B, N, 4]
          - rotations_wxyz: [B, N, 4]
          - covariances: [B, N, 3, 3]
          - harmonics: [B, N, 3, d_sh]
          - opacities: [B, N]
          - nu_hat: [B, N] (if use_bandlimit3d else None)
        """
        from src.model.encoder.common.gaussians import build_covariance

        self._last_adapter_out = None
        enc_out = self.model.encoder(context, global_step=global_step, deterministic=deterministic)
        raw_g = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
        ad = self._last_adapter_out
        assert ad is not None, "Failed to capture GaussianAdapter_depth output via forward hook"
        self._last_adapter_out = None

        means = raw_g.means  # [B, N, 3]
        harmonics = raw_g.harmonics  # [B, N, 3, d_sh]
        opacities = raw_g.opacities  # [B, N]
        scales_raw = rearrange(ad.scales, "b v r srf spp c -> b (v r srf spp) c")
        rots_xyzw = rearrange(ad.rotations, "b v r srf spp c -> b (v r srf spp) c")

        nu_hat = None
        if self.spec.use_bandlimit3d:
            h_ctx, w_ctx = int(context["image"].shape[-2]), int(context["image"].shape[-1])
            voxel_res = float(self.model.encoder.cfg.voxel_resolution)
            scales, opacities, nu_hat = apply_bandlimit_3d(
                means=means,
                scales=scales_raw,
                opacities=opacities,
                ctx_extrinsics_c2w=context["extrinsics"],
                ctx_intrinsics_norm=context["intrinsics"],
                ctx_image_hw=(h_ctx, w_ctx),
                cfg=self.spec.to_bandlimit_cfg(),
                fallback_voxel_size=voxel_res,
                training=training,
            )
            covariances = build_covariance(scales, rots_xyzw)
        else:
            scales = scales_raw
            covariances = raw_g.covariances

        return {
            "means": means,
            "scales": scales,
            "scales_raw": scales_raw,
            "rotations_xyzw": rots_xyzw,
            "rotations_wxyz": xyzw_to_wxyz(rots_xyzw),
            "covariances": covariances,
            "harmonics": harmonics,
            "opacities": opacities,
            "nu_hat": nu_hat,
        }

    def render_target(
        self,
        g: Dict[str, Tensor],
        extrinsics_c2w: Tensor,  # [B, V, 4, 4]
        intrinsics_norm: Tensor,  # [B, V, 3, 3]
        near: Tensor,  # [B, V]
        far: Tensor,  # [B, V]
        image_shape: Tuple[int, int],
    ) -> Tensor:
        """Render [B, V, 3, H, W] using configured Phase 2 renderer (`mip2d` or `dilation`)."""
        if self.spec.renderer == "mip2d":
            return render_mip2d_batched(
                means=g["means"],
                scales=g["scales"],
                rotations_xyzw=g["rotations_xyzw"],
                opacities=g["opacities"],
                harmonics=g["harmonics"],
                extrinsics_c2w=extrinsics_c2w,
                intrinsics_norm=intrinsics_norm,
                near=near,
                far=far,
                image_shape=image_shape,
                background_color=self.model.decoder.background_color,
                eps2d=self.spec.eps2d,
                rasterize_mode="antialiased",
                sh_convention="dgr",
            )
        elif self.spec.renderer == "dilation":
            from src.model.types import Gaussians

            gs_obj = Gaussians(
                means=g["means"],
                covariances=g["covariances"],
                harmonics=g["harmonics"],
                opacities=g["opacities"],
            )
            dec_out = self.model.decoder(
                gs_obj, extrinsics_c2w, intrinsics_norm, near, far, image_shape, depth_mode=None
            )
            return dec_out.color
        else:
            raise ValueError(f"Unknown renderer: {self.spec.renderer}")
