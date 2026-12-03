# Single-GPU Job Queue (RTX 3080 Ti, 12 GB)

Rules:
- One GPU job at a time.
- Jobs that feed a decision gate run first.
- Log estimated duration, actual duration, config name, and status.

## Active

| Priority | Task | Config / Script | Est. Duration | Status | Notes |
|---|---|---|---|---|---|
| 1 | Phase 1 (1.1-1.5) | Awaiting Phase 0 human review | ~1-2 days | Blocked on Phase 0 review | Do not start until Phase 0 sign-off |

## Completed

| Task | Config / Script | Actual Duration | Peak VRAM | Result |
|---|---|---|---|---|
| 0.4 VolSplat 1x RE10K reproduction (709 scenes, 6v) | `configs/p0_volsplat_re10k_1x.yaml` / `scripts/run_p0_repro.sh` | 9.0 min (539s) | 8.16 GB reserved | **PASS**: PSNR 31.23 dB (-0.07 dB vs paper 31.30), SSIM 0.9401, LPIPS 0.0747, 393,176 Gaussians |
| 0.6 Eval harness 5-scale & 1x parity check (50 scenes) | `eval/multiscale.py` (`--screen_filter dilation`) | 4.0 min (237s) | 1.12 GB (render) | **PASS**: 1x PSNR 31.16 vs 31.15 dB (+0.01 dB); 6/6 pytest passed |
| 0.7 12 GB training recipe & 6/8-view inference profile | `scripts/profile_12gb.py` | 4.0 min (239s) | 8.98 GB reserved (3ctx x 4tgt, ckpt) | **Gate 3 PASS**: 0.577 s/step (~150K steps/day); 8v inference fits (9.32 GB alloc / 10.48 GB res) |
| 0.8 VoLoDSplat DA2 ViT-B weight-transfer dry run | `scripts/dryrun_volodsplat.py` | 0.6 min (34s) | CPU only | **PASS**: 99.24% params matched (137.99M / 139.05M) after `spare_unet.` -> `spare_net.unet.` remap |
