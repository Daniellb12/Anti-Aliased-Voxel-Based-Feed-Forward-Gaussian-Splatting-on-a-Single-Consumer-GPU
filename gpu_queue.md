# Single-GPU Job Queue (RTX 3080 Ti, 12 GB)

Rules:
- One GPU job at a time.
- Jobs that feed a decision gate run first.
- Log estimated duration, actual duration, config name, and status.

## Active

| Priority | Task | Config / Script | Est. Duration | Status | Notes |
|---|---|---|---|---|---|
| 1 | **2.1 VolSplat + 2D mip (4v, eps2d=0.1)** | `configs/p2_1_mip2d.yaml` / `scripts/run_phase2_suite.sh` | ~7.8 hr (30K steps) | **RUNNING** | 4v ctx (`min_gap=20, max_gap=50`) + `eps2d=0.1` + `gr_ckpt` + `dp_flush` (5v hit 12.58 GB WDDM paging on wide-baseline scenes; 4v stays cleanly under 11 GB) |
| 2 | 2.2 VolSplat + 3D band-limit (4v) | `configs/p2_2_bandlimit3d.yaml` | ~7.8 hr (30K steps) | Queued (auto) | Single-scale 1x fine-tune, dilation renderer |
| 3 | 2.3a VolSplat + both filters, no opbal (4v, eps2d=0.1) | `configs/p2_3a_both_no_obal.yaml` | ~7.8 hr (30K steps) | Queued (auto) | Single-scale 1x fine-tune |
| 4 | 2.3b VolSplat + both filters + opbal (4v, eps2d=0.1) | `configs/p2_3b_both_obal.yaml` | ~7.8 hr (30K steps) | Queued (auto) | Single-scale 1x fine-tune; tests opacity clamp 0.6 + alpha norm |
| 5 | Strong baseline: flat VolSplat + both filters + MS (4v, eps2d=0.1) | `configs/p2_5_strong_baseline_ms.yaml` | ~8.5 hr (30K steps) | Queued (auto) | Separate strong baseline (Gate 1 directive #4): multi-scale (1/4x, 1/2x, 1x) |

## Completed

| Task | Config / Script | Actual Duration | Peak VRAM | Result |
|---|---|---|---|---|
| **2.1 (v1: 3v, eps2d=0.3) VolSplat + 2D mip** | `outputs/p2_1_mip2d_3v_eps03` (archived) | 6.63 hr train (0.796 s/it) + 12 min eval | 5.15 GB alloc / 12.24 GB res | **GATE 1 ROW 2 TRIGGERED**: RE10K 6v `29.04 / 29.73 / 30.34 / 29.32 / 28.55 dB` (+6.91 dB @ 1/4x, +13.42 dB @ 4x); beat VolSplat at 3v (+0.07 dB), −0.82 dB @ 6v due to 3v-only training → upgraded suite to 5v + `eps2d=0.1` |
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
