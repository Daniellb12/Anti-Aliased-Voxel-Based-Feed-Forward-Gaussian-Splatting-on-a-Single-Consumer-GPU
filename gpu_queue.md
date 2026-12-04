# Single-GPU Job Queue (RTX 3080 Ti, 12 GB)

Rules:
- One GPU job at a time.
- Jobs that feed a decision gate run first.
- Log estimated duration, actual duration, config name, and status.

## Active

| Priority | Task | Config / Script | Est. Duration | Status | Notes |
|---|---|---|---|---|---|
| 1 | Phase 2 (2.1-2.5) | `Scale-VolSplat` (3D smoothing + 2D mip + multi-scale fine-tuning from RE10K ckpt) | ~1.5-3 days | **Blocked on Gate 1 human review** | Gate 1 passed strongly; confirm RE10K training shard download & Phase 3 disposition |

## Completed

| Task | Config / Script | Actual Duration | Peak VRAM | Result |
|---|---|---|---|---|
| 0.4 VolSplat 1x RE10K reproduction (709 scenes, 6v) | `configs/p0_volsplat_re10k_1x.yaml` / `scripts/run_p0_repro.sh` | 9.0 min (539s) | 8.16 GB reserved | **PASS**: PSNR 31.23 dB (-0.07 dB vs paper 31.30), SSIM 0.9401, LPIPS 0.0747, 393,176 Gaussians |
| 0.6 Eval harness 5-scale & 1x parity check (50 scenes) | `eval/multiscale.py` (`--screen_filter dilation`) | 4.0 min (237s) | 1.12 GB (render) | **PASS**: 1x PSNR 31.16 vs 31.15 dB (+0.01 dB); 6/6 pytest passed |
| 0.7 12 GB training recipe & 6/8-view inference profile | `scripts/profile_12gb.py` | 4.0 min (239s) | 8.98 GB reserved (3ctx x 4tgt, ckpt) | **Gate 3 PASS**: 0.577 s/step (~150K steps/day); 8v inference fits (9.32 GB alloc / 10.48 GB res) |
| 0.8 VoLoDSplat DA2 ViT-B weight-transfer dry run | `scripts/dryrun_volodsplat.py` | 0.6 min (34s) | CPU only | **PASS**: 99.24% params matched (137.99M / 139.05M) after `spare_unet.` -> `spare_net.unet.` remap |
| 1.1 Multi-scale aliasing curves (RE10K 50 + DL3DV 30; VolSplat 6v, DepthSplat 6v & 2v; dilation vs 2D mip) | `scripts/run_phase1_ff.sh` / `eval/multiscale.py` | 31.4 min | ~6.5 GB | **Gate 1 PASS**: VolSplat 6v RE10K −9.02 dB at 1/4x, −16.03 dB at 4x; 2D mip collapses 1x by −18.37 dB (verified via M_L2 SH transform at 43.71 dB classic parity) |
| 1.2 & 1.3 3D filter-binding rate by depth & single-view anchor fraction (100 RE10K scenes × 4 models) | `scripts/phase1_diagnostics.py` | 4.2 min | ~5.8 GB | **Gate 1 PASS**: VolSplat 6v binds 61.1% (`0.2/ν`) / 86.1% (`√0.2/ν`) (94.5% at `>12m`); 2v single-view anchors 29.0% frustum / 46.6% occ |
| 1.4 Indoor (RE10K) & outdoor (DL3DV) 5-scale visual grids | `eval/multiscale.py` (`--save_grid`) | <1 min | ~5.5 GB | **DONE**: `reports/phase1/grid_{indoor_re10k,outdoor_dl3dv}_volsplat.png` |
| 1.5 Octree-GS premise test on Mip-NeRF 360 (`garden, bicycle, room, kitchen`; classic + mip; 1/4x..2x + focal 1x..4x) | `scripts/phase1_octreegs_premise.py` | 12.8 min | 5.30 GB (tiled fp16 LPIPS) | **MIXED/NEGATIVE signal for Phase 3**: Footprint cuts GS −59% at 1/4x and beats res-tuned dist by +1.65 dB on `garden` focal sweep, but trails re-tuned dist by −0.85 dB (classic) / −5.50 dB (mip) at 1/4x; 2D mip alone boosts 1/4x by +5.85 dB without pruning |
