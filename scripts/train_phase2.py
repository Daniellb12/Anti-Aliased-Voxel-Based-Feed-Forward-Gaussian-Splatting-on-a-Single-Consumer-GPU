"""Phase 2 trainer: YAML-driven fine-tuning of VolSplat filter baselines on 12 GB GPU.

Implements Plan 3 Phase 2 (Tasks 2.1, 2.2, 2.3a, 2.3b) + Gate 1 strong baseline:
- 12 GB training recipe (batch 1, 3 ctx x 4 tgt views, frozen 2D encoders in bf16,
  sparse 3D U-Net activation checkpointing in fp32, LPIPS on 2 target views).
- Never trains on test split (explicitly asserts train_dir.name == "train").
- Never supervises above 1x input resolution (explicitly asserts max(train_scales) <= 1.0).
- Logs to TensorBoard + JSONL, saves periodic & final checkpoints with full filter_spec
  and git commit hash, supports automatic resume.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as tf
import yaml
from einops import rearrange, repeat
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from eval.metrics import compute_psnr, make_zoom_out_gt
from ssplat.filters.volsplat_adapter import (
    Phase2FilterSpec,
    ScaleVolSplatAdapter,
    apply_12gb_freeze_and_bf16_2d,
    wrap_sparse_unet_checkpointing,
)


def _git_commit_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


class RE10KTrainDataset(IterableDataset):
    """Streaming IterableDataset over RE10K `train/*.torch` chunks matching VolSplat's preprocessing."""

    def __init__(
        self,
        dataset_root: Path,
        image_size: int = 256,
        num_context_views: int = 3,
        num_target_views: int = 4,
        min_context_gap: int = 15,
        max_context_gap: int = 45,
        seed: int = 111123,
    ) -> None:
        super().__init__()
        self.train_dir = dataset_root / "train"
        assert self.train_dir.name == "train" and self.train_dir.exists(), (
            f"Expected RE10K train directory at {self.train_dir}"
        )
        self.image_size = image_size
        self.num_context_views = num_context_views
        self.num_target_views = num_target_views
        self.min_context_gap = min_context_gap
        self.max_context_gap = max_context_gap
        self.seed = seed
        self.to_tensor = tf.ToTensor()

    def _convert_poses(self, poses: Tensor) -> Tuple[Tensor, Tensor]:
        b = poses.shape[0]
        intr = repeat(torch.eye(3, dtype=torch.float32), "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intr[:, 0, 0] = fx
        intr[:, 1, 1] = fy
        intr[:, 0, 2] = cx
        intr[:, 1, 2] = cy
        w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return w2c.inverse(), intr

    def _sample_views(
        self, n_frames: int, rng: random.Random
    ) -> Optional[Tuple[List[int], List[int]]]:
        min_gap = self.min_context_gap
        max_gap = min(self.max_context_gap, n_frames - 1)
        if n_frames < self.num_context_views + self.num_target_views or max_gap < self.num_context_views - 1:
            return None
        gap = rng.randint(min(min_gap, max_gap), max_gap)
        start = rng.randint(0, n_frames - 1 - gap)
        end = start + gap

        # Context views evenly spaced across [start, end] (matching VolSplat bounded sampler)
        if self.num_context_views == 2:
            ctx = [start, end]
        else:
            ctx = [
                int(round(start + (end - start) * i / (self.num_context_views - 1)))
                for i in range(self.num_context_views)
            ]
        # Target views sampled uniformly inside [start, end] (preferring non-context frames)
        pool = [i for i in range(start, end + 1) if i not in ctx]
        if len(pool) >= self.num_target_views:
            tgt = sorted(rng.sample(pool, self.num_target_views))
        else:
            tgt = sorted(rng.choices(range(start, end + 1), k=self.num_target_views))
        return ctx, tgt

    def _decode_images(self, raw_imgs: list, indices: List[int]) -> Optional[Tensor]:
        out = []
        for idx in indices:
            im = Image.open(BytesIO(raw_imgs[idx].numpy().tobytes())).convert("RGB")
            t = self.to_tensor(im)
            if t.shape != (3, 360, 640):
                return None
            out.append(t)
        return torch.stack(out, dim=0)

    def __iter__(self):
        from src.dataset.shims.augmentation_shim import apply_augmentation_shim
        from src.dataset.shims.crop_shim import apply_crop_shim

        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        n_workers = worker_info.num_workers if worker_info is not None else 1

        epoch = 0
        while True:
            rng = random.Random(self.seed + epoch * 1009 + wid * 97)
            torch_gen = torch.Generator().manual_seed(self.seed + epoch * 1009 + wid * 97)

            # Re-scan train/*.torch each epoch so newly downloaded atomic chunks are picked up
            all_chunks = sorted(self.train_dir.glob("*.torch"))
            if not all_chunks:
                raise RuntimeError(f"No .torch chunks found in {self.train_dir}")
            rng.shuffle(all_chunks)
            my_chunks = all_chunks[wid::n_workers]

            for chunk_path in my_chunks:
                try:
                    chunk = torch.load(chunk_path, map_location="cpu")
                except Exception as e:
                    print(f"[WARN] Skipping unreadable chunk {chunk_path.name}: {e}", flush=True)
                    continue

                order = list(range(len(chunk)))
                rng.shuffle(order)
                for ex_idx in order:
                    ex = chunk[ex_idx]
                    raw_imgs = ex["images"]
                    sampled = self._sample_views(len(raw_imgs), rng)
                    if sampled is None:
                        continue
                    ctx_ids, tgt_ids = sampled

                    ctx_imgs = self._decode_images(raw_imgs, ctx_ids)
                    if ctx_imgs is None:
                        continue
                    tgt_imgs = self._decode_images(raw_imgs, tgt_ids)
                    if tgt_imgs is None:
                        continue

                    extrinsics, intrinsics = self._convert_poses(ex["cameras"].float())
                    example = {
                        "context": {
                            "extrinsics": extrinsics[ctx_ids],
                            "intrinsics": intrinsics[ctx_ids],
                            "image": ctx_imgs,
                            "near": torch.full((len(ctx_ids),), 0.5, dtype=torch.float32),
                            "far": torch.full((len(ctx_ids),), 100.0, dtype=torch.float32),
                            "index": torch.tensor(ctx_ids, dtype=torch.int64),
                        },
                        "target": {
                            "extrinsics": extrinsics[tgt_ids],
                            "intrinsics": intrinsics[tgt_ids],
                            "image": tgt_imgs,
                            "near": torch.full((len(tgt_ids),), 0.5, dtype=torch.float32),
                            "far": torch.full((len(tgt_ids),), 100.0, dtype=torch.float32),
                            "index": torch.tensor(tgt_ids, dtype=torch.int64),
                        },
                        "scene": ex["key"],
                    }
                    example = apply_augmentation_shim(example, generator=torch_gen)
                    example = apply_crop_shim(example, (self.image_size, self.image_size))
                    yield example

            epoch += 1


def _build_volsplat_model(volsplat_root: Path, ckpt_path: Path, use_recompute: bool):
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
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    res = model.load_state_dict(state_dict, strict=False)
    print(
        f"[Init] Loaded VolSplat pretrained weights from {ckpt_path.name}: "
        f"missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)}",
        flush=True,
    )

    if use_recompute:
        wrap_sparse_unet_checkpointing(model.encoder.spare_unet)

    return model.cuda()


def _move_to_cuda(obj):
    if isinstance(obj, Tensor):
        return obj.cuda(non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_cuda(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_cuda(v) for v in obj]
    return obj


def _lr_for_step(step: int, max_steps: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / max(1, warmup)
    prog = float(step - warmup) / max(1, max_steps - warmup)
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 VolSplat filter baseline fine-tuning.")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    p.add_argument("--max_steps", type=int, default=None, help="Optional override for smoke testing.")
    p.add_argument("--resume", action="store_true", help="Resume from output_dir/ckpt_latest.pt if present.")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_name = str(cfg["run_name"])
    seed = int(cfg.get("seed", 111123))
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    t_cfg = cfg["training"]

    train_scales: List[float] = [float(s) for s in t_cfg.get("train_scales", [1.0])]
    assert max(train_scales) <= 1.0 + 1e-6, (
        f"Plan 3 invariant violated: never supervise above 1x input resolution! Got {train_scales}"
    )

    max_steps = int(args.max_steps) if args.max_steps is not None else int(t_cfg["max_steps"])
    output_dir = Path(t_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Check RE10K train chunk availability
    train_dir = Path(d_cfg["dataset_root"]) / "train"
    n_chunks = len(list(train_dir.glob("*.torch")))
    min_chunks = int(d_cfg.get("min_train_chunks", 1))
    print(
        f"[{run_name}] git={_git_commit_hash()} | train_scales={train_scales} | "
        f"RE10K train chunks on disk={n_chunks} (min requested={min_chunks})",
        flush=True,
    )
    if n_chunks == 0:
        raise RuntimeError(f"No .torch files found in {train_dir}")

    # Build VolSplat model & 12 GB recipe
    volsplat_model = _build_volsplat_model(
        volsplat_root=Path(m_cfg["volsplat_root"]),
        ckpt_path=Path(m_cfg["pretrained_checkpoint"]),
        use_recompute=bool(t_cfg.get("use_recompute", True)),
    )
    trainable_params = apply_12gb_freeze_and_bf16_2d(volsplat_model)
    n_trainable_m = sum(p.numel() for p in trainable_params) / 1e6

    filter_spec = Phase2FilterSpec(
        renderer=str(m_cfg["renderer"]),  # type: ignore[arg-type]
        eps2d=float(m_cfg.get("eps2d", 0.3)),
        use_bandlimit3d=bool(m_cfg.get("use_bandlimit3d", False)),
        sigma_s=float(m_cfg.get("sigma_s", 0.2)),
        opacity_balancing=bool(m_cfg.get("opacity_balancing", False)),
        opacity_cap=float(m_cfg.get("opacity_cap", 0.6)),
        tau_alpha_train=float(m_cfg.get("tau_alpha_train", 0.1)),
        tau_alpha_test=float(m_cfg.get("tau_alpha_test", 0.001)),
    )
    adapter = ScaleVolSplatAdapter(volsplat_model, filter_spec)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
    )

    from lpips import LPIPS

    lpips_fn = LPIPS(net="vgg").cuda().eval()
    for p_lp in lpips_fn.parameters():
        p_lp.requires_grad = False

    # Optional TensorBoard
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(output_dir / "tb"))
    except Exception:
        writer = None

    start_step = 0
    latest_path = output_dir / "ckpt_latest.pt"
    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu")
        volsplat_model.load_state_dict(ck["state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        print(f"[{run_name}] Resumed from step {start_step}", flush=True)

    dataset = RE10KTrainDataset(
        dataset_root=Path(d_cfg["dataset_root"]),
        image_size=int(d_cfg.get("image_size", 256)),
        num_context_views=int(d_cfg.get("num_context_views", 3)),
        num_target_views=int(d_cfg.get("num_target_views", 4)),
        min_context_gap=int(d_cfg.get("min_context_gap", 15)),
        max_context_gap=int(d_cfg.get("max_context_gap", 45)),
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=int(d_cfg.get("num_workers", 4)),
        pin_memory=True,
        persistent_workers=int(d_cfg.get("num_workers", 4)) > 0,
    )
    data_iter = iter(loader)

    base_lr = float(t_cfg["lr"])
    min_lr = float(t_cfg.get("min_lr", 1e-5))
    warmup_steps = int(t_cfg.get("warmup_steps", 1000))
    grad_clip = float(t_cfg.get("grad_clip_norm", 0.5))
    lpips_w = float(t_cfg.get("lpips_weight", 0.05))
    lpips_views = int(t_cfg.get("lpips_views", 2))
    log_every = int(t_cfg.get("log_every", 100))
    save_every = int(t_cfg.get("save_every", 5000))
    base_sz = int(d_cfg.get("image_size", 256))

    log_file = open(output_dir / "train_log.jsonl", "a", encoding="utf-8")

    print(
        f"[{run_name}] Starting fine-tune: steps {start_step} -> {max_steps} | "
        f"trainable={n_trainable_m:.2f}M | spec={filter_spec.to_dict()}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    t_window_start = time.perf_counter()
    window_losses: List[float] = []
    window_psnr_1x: List[float] = []
    step_times: List[float] = []
    skipped_nan = 0

    for step in range(start_step, max_steps):
        t_step0 = time.perf_counter()
        lr_now = _lr_for_step(step, max_steps, base_lr, min_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch = next(data_iter)
        batch = _move_to_cuda(batch)
        batch = volsplat_model.data_shim(batch)

        optimizer.zero_grad(set_to_none=True)
        g = adapter.encode_gaussians(batch["context"], global_step=step, deterministic=False, training=True)

        tgt = batch["target"]
        gt_1x = tgt["image"]  # [1, V, 3, H, W]
        n_tgt = int(gt_1x.shape[1])
        k_lp = min(lpips_views, n_tgt)

        total_loss = torch.zeros((), device="cuda", dtype=torch.float32)
        psnr_1x_val = float("nan")

        for s in train_scales:
            h_s = max(1, int(round(base_sz * s)))
            w_s = max(1, int(round(base_sz * s)))
            pred_s = adapter.render_target(
                g=g,
                extrinsics_c2w=tgt["extrinsics"],
                intrinsics_norm=tgt["intrinsics"],
                near=tgt["near"],
                far=tgt["far"],
                image_shape=(h_s, w_s),
            )
            if abs(s - 1.0) < 1e-6:
                gt_s = gt_1x
            else:
                gt_s = make_zoom_out_gt(gt_1x[0], (h_s, w_s)).unsqueeze(0)

            loss_mse = F.mse_loss(pred_s, gt_s)
            loss_lp = lpips_fn(pred_s[0, :k_lp].clamp(0.0, 1.0), gt_s[0, :k_lp], normalize=True).mean()
            total_loss = total_loss + (loss_mse + lpips_w * loss_lp) / float(len(train_scales))

            if abs(s - 1.0) < 1e-6:
                with torch.no_grad():
                    psnr_1x_val = float(compute_psnr(gt_s[0], pred_s[0].clamp(0.0, 1.0)).mean().item())

        if not torch.isfinite(total_loss):
            skipped_nan += 1
            print(f"[WARN] step {step}: non-finite loss, skipping ({skipped_nan} total)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue

        if torch.cuda.memory_reserved() > 8.5 * (1024.0 ** 3):
            torch.cuda.empty_cache()
        total_loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip).item())
        if not math.isfinite(grad_norm):
            skipped_nan += 1
            print(f"[WARN] step {step}: non-finite grad_norm, skipping ({skipped_nan} total)", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.step()
        torch.cuda.synchronize()
        dt_step = time.perf_counter() - t_step0
        step_times.append(dt_step)
        window_losses.append(float(total_loss.item()))
        if math.isfinite(psnr_1x_val):
            window_psnr_1x.append(psnr_1x_val)

        n_gs_step = int(g["means"].shape[1])
        s_min_step = float(g["scales"].detach().min(dim=-1).values.median().item())
        del g, total_loss, pred_s, gt_s, loss_mse, loss_lp, batch
        # Prevent MinkowskiEngine variable-size sparse tensor fragmentation from triggering
        # Windows WDDM shared-memory paging above ~9.5 GB on 12 GB RTX 3080 Ti.
        if torch.cuda.memory_reserved() > 8.5 * (1024.0 ** 3):
            import gc
            gc.collect()
            torch.cuda.empty_cache()

        if (step + 1) % log_every == 0 or step == start_step or (step + 1) == max_steps:
            dt_win = max(time.perf_counter() - t_window_start, 1e-6)
            sec_per_step = float(np.mean(step_times[-log_every:]))
            peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            peak_res_gb = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
            mean_loss = float(np.mean(window_losses))
            mean_psnr = float(np.mean(window_psnr_1x)) if window_psnr_1x else float("nan")
            eta_h = (max_steps - (step + 1)) * sec_per_step / 3600.0
            rec = {
                "step": step + 1,
                "loss": round(mean_loss, 6),
                "psnr_1x": round(mean_psnr, 3),
                "lr": lr_now,
                "grad_norm": round(grad_norm, 4),
                "sec_per_step": round(sec_per_step, 3),
                "peak_alloc_gb": round(peak_alloc_gb, 3),
                "peak_reserved_gb": round(peak_res_gb, 3),
                "n_gaussians": n_gs_step,
                "s_min_med": round(s_min_step, 6),
            }
            log_file.write(json.dumps(rec) + "\n")
            log_file.flush()
            if writer is not None:
                writer.add_scalar("train/loss", mean_loss, step + 1)
                writer.add_scalar("train/psnr_1x", mean_psnr, step + 1)
                writer.add_scalar("train/lr", lr_now, step + 1)
                writer.add_scalar("train/s_min_med", rec["s_min_med"], step + 1)
            print(
                f"[{run_name}] step {step+1:>6}/{max_steps} | loss={mean_loss:.4f} | "
                f"psnr1x={mean_psnr:.2f}dB | s_min={rec['s_min_med']:.5f} | "
                f"{sec_per_step:.3f}s/it (ETA {eta_h:.2f}h) | VRAM={peak_alloc_gb:.2f}/{peak_res_gb:.2f}GB",
                flush=True,
            )
            window_losses.clear()
            window_psnr_1x.clear()
            t_window_start = time.perf_counter()

        if (step + 1) % save_every == 0 or (step + 1) == max_steps:
            payload = {
                "step": step + 1,
                "run_name": run_name,
                "git_commit": _git_commit_hash(),
                "filter_spec": filter_spec.to_dict(),
                "config": cfg,
                "state_dict": volsplat_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024.0 ** 3), 3),
                "mean_sec_per_step": round(float(np.mean(step_times)), 3) if step_times else None,
            }
            torch.save(payload, latest_path)
            if (step + 1) == max_steps or (step + 1) % 10000 == 0:
                step_ckpt = output_dir / f"ckpt_step_{step + 1:06d}.pt"
                torch.save(payload, step_ckpt)
            print(f"[{run_name}] Saved checkpoint at step {step + 1} -> {latest_path}", flush=True)

    summary = {
        "run_name": run_name,
        "git_commit": _git_commit_hash(),
        "max_steps": max_steps,
        "skipped_nan": skipped_nan,
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024.0 ** 3), 3),
        "mean_sec_per_step": round(float(np.mean(step_times)), 3) if step_times else None,
        "total_train_hours": round(sum(step_times) / 3600.0, 3),
        "filter_spec": filter_spec.to_dict(),
        "train_scales": train_scales,
        "train_chunks_seen": len(list(train_dir.glob("*.torch"))),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{run_name}] DONE: {json.dumps(summary)}", flush=True)

    log_file.close()
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
