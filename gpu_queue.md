# Single-GPU Job Queue (RTX 3080 Ti, 12 GB)

Rules:
- One GPU job at a time.
- Jobs that feed a decision gate run first.
- Log estimated duration, actual duration, config name, and status.

## Active

| Priority | Task | Config / Script | Est. Duration | Status | Notes |
|---|---|---|---|---|---|
| 1 | **Phase 3 (revised #4–#6): Nyquist-bounded 3-level octree (`4x, 2x, 1x` voxel sizes — confirmed NO finer level)** | `configs/p3_*` | — | **Ready to Start** | Control #2 proved ZERO zoom-in headroom on DL3DV real 2x (`0.00 / -0.02 dB` vs `1x+bicubic`, worse LPIPS `+0.022`); init from `p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt`; cap total GS `~VolSplat`, peak alloc `<= 7 GB`; fold Task 4.3 standalone per-level downsampled losses into 3.4 |
| 2 | **Task 6.6 (required, right after Phase 3): VoLoDSplat + mip2d + 3D filters** | `configs/p6_6_volodsplat_*` | — | Queued | Init from VolSplat (`99.24%` transfer from Task 0.8), same 12 GB recipe, 30K steps + run Task 4.5 selection-rule comparison on it |
| 3 | **Phase 4 (#7) & Phase 5 (#8)** | — | — | Queued | Phase 4 target: match supersample+downsample quality at `1/4x` (`33.03 dB` official RE10K / `22.09 dB` DL3DV) with far fewer GS & higher FPS; Phase 5 refiner must beat `p2_5` |

## Completed

| Task | Config / Script | Actual Duration | Peak VRAM | Result |
|---|---|---|---|---|
| **Pre-P3 #3: Full official RE10K test index (709 scenes, exact match to VoLoDSplat `evaluation.sh`)** | `scripts/run_official_re10k_eval.sh` | ~2.1 hr | 1.4 GB eval | **DONE (709 scenes, 0 NaNs)**: VolSplat `21.70 / 26.46 / 31.24 / 20.66 / 14.74` (SS `34.04 / 32.42`); `p2_3a_bn6v` `30.67 / 31.10 / 30.61 / 30.28 / 30.13` (SS `33.03 / 31.66`); `p2_5_bn6v` `31.23 / 31.26 / 30.49 / 30.08 / 29.90` (SS `32.84 / 31.52`) |
| **Pre-P3 #1 & #2: BN 6v recalibration (all 5 Phase 2 ckpts) + controls + large-output FPS** | `scripts/run_pre_phase3_checks.sh` | ~28 min | 0.59 GB recal / 1.4 GB eval | **DONE**: Frozen BN stats in `volsplat_adapter.py` (`16/16` tests); `bn6v` improved all 5 ckpts `+0.04..+0.05 dB` on DL3DV (`p2_3a: 20.29`, `p2_5: 20.33`); **Control #2 (DL3DV real 2x)**: `1x+bicubic` ties/beats direct 2x (`19.50` vs `19.50 dB`, LPIPS `0.4637` vs `0.4854`) → **NO finer octree level needed**; **Large-output FPS**: `1080p->270p` 4x SS is `2.45x` slower (`340` vs `837 FPS`), `1080p` = `353 FPS`, `1440p` = `254 FPS` |
| **2.5 Strong Baseline: flat VolSplat + both filters + MS (`1/4x, 1/2x, 1x`)** | `configs/p2_5_strong_baseline_ms.yaml` | 17.11 hr (2.053 s/it) + 12 min eval | 6.46 GB alloc / 13.66 GB res | **STRONG BASELINE**: RE10K 6v `31.19 / 31.06 / 30.31 / 29.94 / 29.79 dB` (LPIPS `0.0262` @ 1/4x); DL3DV `21.66 / 20.85 / 20.27 / 19.49 / 20.27 dB`; 0 NaNs; still 393k GS & 156 FPS @ 1/4x |
| **2.3b VolSplat + both filters + opbal (`4v, eps2d=0.1`)** | `configs/p2_3b_both_obal.yaml` | 11.97 hr (1.436 s/it) + 12 min eval | 6.46 GB alloc / 13.73 GB res | **OPBAL HURTS PSNR**: RE10K 6v `30.37 / 30.60 / 30.20 / 30.09 / 30.04 dB` (best 4x LPIPS `0.1508`); DL3DV `21.46 / 20.63 / 20.05 / 19.33 / 20.10 dB`; confirms voxel lattice removes need for opbal |
| **2.3a VolSplat + both filters, no opbal (`4v, eps2d=0.1`)** | `configs/p2_3a_both_no_obal.yaml` | 11.25 hr (1.350 s/it) + 12 min eval | 6.46 GB alloc / 13.67 GB res | **BEST 1x MODEL (Phase 3 init)**: RE10K 6v `30.64 / 30.90 / 30.41 / 30.12 / 30.00 dB` (164 FPS @ 1/4x, 684 FPS @ 1x); DL3DV `21.55 / 20.80 / 20.25 / 19.48 / 20.27 dB`; removes 4x edge pinholes |
| **2.2 VolSplat + 3D band-limit + dilation (`4v`)** | `configs/p2_2_bandlimit3d.yaml` | 13.84 hr (1.661 s/it) + 12 min eval | 6.44 GB alloc / 13.64 GB res | **3D ALONE DOES NOT FIX ZOOM-OUT**: RE10K 6v `21.96 / 26.03 / 30.30 / 23.98 / 18.33 dB` (+3.20 dB @ 4x, −0.17 dB @ 1/4x); DL3DV `18.16 / 19.58 / 20.24 / 18.48 / 17.45 dB` |
| **2.1 VolSplat + 2D mip (`4v, eps2d=0.1`)** | `configs/p2_1_mip2d.yaml` | 11.00 hr (1.320 s/it) + 12 min eval | 6.46 GB alloc / 13.68 GB res | **GATE 1 ROW 2 CONFIRMED**: RE10K 6v `30.45 / 30.78 / 30.37 / 30.18 / 30.09 dB` (+8.32 dB @ 1/4x, +14.96 dB @ 4x — recovers 92–93% of drop); DL3DV `21.53 / 20.76 / 20.20 / 19.44 / 20.23 dB` |
| **2.1 (v1: 3v, eps2d=0.3) VolSplat + 2D mip** | `outputs/p2_1_mip2d_3v_eps03` (archived) | 6.63 hr train (0.796 s/it) + 12 min eval | 5.15 GB alloc / 12.24 GB res | **ARCHIVED**: RE10K 6v `29.04 / 29.73 / 30.34 / 29.32 / 28.55 dB`; beat VolSplat at 3v (+0.07 dB), superseded by 4v + `eps2d=0.1` suite |
| 0.4 VolSplat 1x RE10K reproduction (709 scenes, 6v) | `configs/p0_volsplat_re10k_1x.yaml` / `scripts/run_p0_repro.sh` | 9.0 min (539s) | 8.16 GB reserved | **PASS**: PSNR 31.23 dB (-0.07 dB vs paper 31.30), SSIM 0.9401, LPIPS 0.0747, 393,176 Gaussians |
| 0.6 Eval harness 5-scale & 1x parity check (50 scenes) | `eval/multiscale.py` (`--screen_filter dilation`) | 4.0 min (237s) | 1.12 GB (render) | **PASS**: 1x PSNR 31.16 vs 31.15 dB (+0.01 dB); 6/6 pytest passed |
| 0.7 12 GB training recipe & 6/8-view inference profile | `scripts/profile_12gb.py` | 4.0 min (239s) | 8.98 GB reserved (3ctx x 4tgt, ckpt) | **Gate 3 PASS**: 0.577 s/step (~150K steps/day); 8v inference fits (9.32 GB alloc / 10.48 GB res) |
| 0.8 VoLoDSplat DA2 ViT-B weight-transfer dry run | `scripts/dryrun_volodsplat.py` | 0.6 min (34s) | CPU only | **PASS**: 99.24% params matched (137.99M / 139.05M) after `spare_unet.` -> `spare_net.unet.` remap |
| 1.1 Multi-scale aliasing curves (RE10K 50 + DL3DV 30; VolSplat 6v, DepthSplat 6v & 2v; dilation vs 2D mip) | `scripts/run_phase1_ff.sh` / `eval/multiscale.py` | 31.4 min | ~6.5 GB | **Gate 1 PASS**: VolSplat 6v RE10K −9.02 dB at 1/4x, −16.03 dB at 4x; inference-time 2D mip invalid on needle Gaussians (Task 2.1 decides Gate 1 row 2) |
| 1.1C Supersample+Downsample harness control (RE10K 50 + DL3DV 30) | `eval/multiscale.py --supersample_control` | 3.2 min | 883 MB | **DONE**: RE10K 1/4x 33.86 dB (4.19 ms/v, 16x px) vs direct 22.13 dB (10.32 ms/v tile contention); DL3DV 1/4x 22.04 dB vs 17.95 dB |
| 1.2 & 1.3 3D filter-binding rate by depth & single-view anchor fraction (100 RE10K scenes × 4 models) | `scripts/phase1_diagnostics.py` | 4.2 min | ~5.8 GB | **Gate 1 PASS**: VolSplat 6v binds 61.1% (`0.2/ν`) / 86.1% (`√0.2/ν`) (94.5% at `>12m`); 2v single-view anchors 29.0% frustum / 46.6% occ |
| 1.4 Indoor (RE10K) & outdoor (DL3DV) 5-scale visual grids | `eval/multiscale.py` (`--save_grid`) | <1 min | ~5.5 GB | **DONE**: `reports/phase1/grid_{indoor_re10k,outdoor_dl3dv}_volsplat.png` |
| 1.5 Redo: Octree-GS Pareto curves (PSNR/LPIPS vs Gaussians, classic only, 4 Mip-NeRF 360 scenes) | `scripts/phase1_octreegs_pareto.py` | 124 min | 5.30 GB | **POSITIVE PARETO (Keep Phase 3)**: Fixed-scale ties +0.00 dB at matched GS; 1 global `k` beats distance by +0.38..+0.44 dB multi-scale and **+0.54..+1.21 dB / −0.0055..−0.0242 LPIPS** across focal sweep |
| 2.4 Phase 2 filter modules + unit tests + 12 GB smoke tests | `ssplat/filters/{mip2d,bandlimit3d,volsplat_adapter}.py` | 2.2 min | 6.23 GB alloc / 9.68 GB res | **PASS**: 15/15 pytest passed (scale invariance, 0-view fallback, stop-grad, CUDA mip2d grads); all 4 smoke tests clean |
