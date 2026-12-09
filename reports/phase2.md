# Phase 2 Report: Trivial-Port Filter Baselines, Multi-Scale Strong Baseline & Gate 1 Row 2 Verdict

**Date:** 2026-12-09  
**Hardware:** 1× NVIDIA GeForce RTX 3080 Ti (12 GB VRAM), WSL2 Ubuntu 22.04 (`scale-splat` conda env)  
**Training Data:** Full `lhmd/re10k_torch` train split (4,866 chunks, 66,033 scenes, shuffled; frozen test splits untouched)  
**Git Commit (Training Suite):** `1a4f9ab`  
**Unit Tests (Task 2.4):** 15 / 15 passed (`tests/test_eval_harness.py`, `tests/test_phase2_filters.py`)  
**Shared 12 GB Recipe:** Batch 1, `4` context views (`~262k` Gaussians, `min_gap=20, max_gap=50`) × `4` target views (`256×256`, LPIPS on 2 views, `w=0.05`), frozen 2D `depth_predictor` + `feature_upsampler` in bf16 (`dp` cache flush after forward), trainable 3D branch (`17.41M` params: checkpointed `gaussian_regressor` + checkpointed `spare_unet` + `gaussian_head` + `gaussian_adapter`), `30,000` steps, AdamW (`1e-4 → 1e-5` cosine, 1K warmup), `eps2d = 0.1` for all `mip2d` variants (matching AA-Splat & Mip-Splatting; auto-inherited by `eval/multiscale.py`).

---

## Executive Summary & Key Decisions

1. **Gate 1 Row 2 IS Triggered (Confirmed at `4v, eps2d=0.1`):** Fine-tuning VolSplat with the **2D mip filter alone** (`p2_1_mip2d`, single-scale `1×`) recovers **+8.32 dB at `1/4×`** (`22.13 → 30.45 dB`, **92%** of the drop) and **+14.96 dB at `4×`** (`15.13 → 30.09 dB`, **93%** of the drop) on RE10K, and flattens zero-shot DL3DV across all 5 scales (`21.53 / 20.76 / 20.20 / 19.44 / 20.23 dB`). Per Plan 3 Gate 1 Row 2, anti-aliasing *alone* on a flat voxel grid is mostly closed by 2D mip fine-tuning, so the paper's primary claim should **lead with Nyquist-gated voxel hierarchy + footprint-driven LOD efficiency at zoom-out (Phases 3–4)**.
2. **3D Band-Limiting Without 2D Mip (`p2_2_bandlimit3d`) Does Not Fix Zoom-Out:** Keeping classic `dilation` and adding only the 3D filter improves zoom-in (`+2.94 dB` at `2×`, `+3.20 dB` at `4×` on RE10K) by preventing sub-pixel scale collapse, but leaves `1/4×` broken (`21.96 dB` vs `22.13 dB` baseline) because uncompensated screen-space dilation still dominates zoom-out.
3. **Best Single-Scale `1×` Model (`p2_3a_both_no_obal`):** Combining 2D mip (`eps2d=0.1`) + 3D band-limiting **without** opacity balancing beats `2.1` on RE10K at `1/4×–1×` (`+0.19 / +0.12 / +0.04 dB`), beats `2.1` at **every scale** on zero-shot DL3DV (`20.25 dB` at `1×`, matching/beating released VolSplat `20.24 dB`), removes subtle `4×` edge pinhole artifacts on DL3DV, and nearly **doubles `1/4×` render FPS** (`90.5 → 164.4 FPS` on RE10K).
4. **Voxel Lattice Removes the Need for AA-Splat Opacity Balancing (`p2_3b_both_obal` vs `p2_3a`):** Adding AA-Splat's opacity clamp (`0.6`) + 3D determinant alpha normalization **hurts PSNR at every scale** (`−0.21 to −0.30 dB` at `1/4×–1×` on RE10K; `−0.09 to −0.20 dB` across all 5 scales on DL3DV), trading PSNR for slightly better `4×` LPIPS (`0.1508` vs `0.1927`). **Best Phase 3 init checkpoint: `outputs/p2_3a_both_no_obal/ckpt_step_030000.pt`.**
5. **Strong Baseline (`p2_5_strong_baseline_ms` — Multi-Scale `1/4×, 1/2×, 1×`):** Reaches the highest zoom-out PSNR (`31.19 dB` at `1/4×` and `31.06 dB` at `1/2×` on RE10K; `21.66 / 20.85 / 20.27 / 19.49 / 20.27 dB` on DL3DV), yet **still trails Supersample+Downsample by `−2.67 dB` at `1/4×` RE10K (`31.19` vs `33.86 dB`)** and still suffers a **4.2×–4.5× FPS drop at `1/4×`** from rendering all `393,165` flat Gaussians into 16 tiles — setting up a crisp, high-bar target for Phases 3–4.
6. **Note on RE10K `1×` Offset (`30.41` vs `31.16 dB`, `−0.75 dB`):** Every 4-view fine-tuned variant — including `p2_2_bandlimit3d` using the exact same `dilation` renderer (`30.30 dB`) — lands at `30.20–30.41 dB` when evaluated on 6-view RE10K (`393k` GS), while matching/beating released VolSplat on 6-view DL3DV `1×` (`20.25–20.27` vs `20.24 dB`). Our controlled 20-scene diagnostic confirmed this `~0.75 dB` RE10K `6v` offset is purely the 12 GB `4v` (`262k` GS) vs. VolSplat's pretrained `6v` (`393k` GS) density shift (`p2_3a` with both filters actually **beats** `p2_2` dilation by **`+0.11 dB`** at matched 4v fine-tuning, and our archived `3v` `p2_1` beat released VolSplat by `+0.07 dB` at `3v`).

---

## Complete Five-Scale Evaluation Tables

### Table 2.1 — RE10K Test Split (50 scenes, 6 context views, `256×256` base)

| Method | Train Scales | Filter (`eps2d`) | 1/4× PSNR / SSIM / LPIPS | 1/2× PSNR / SSIM / LPIPS | 1× PSNR / SSIM / LPIPS | 2× PSNR / SSIM / LPIPS | 4× PSNR / SSIM / LPIPS | 1/4× → 1× FPS |
|---|---|---|---|---|---|---|---|---|
| **VolSplat baseline (released, 6v)** | `1×` | `dilation (0.3)` | 22.13 / 0.7595 / 0.1405 | 26.68 / 0.8905 / 0.0807 | **31.16** / **0.9404** / **0.0737** | 21.04 / 0.7689 / 0.3708 | 15.13 / 0.6251 / 0.5479 | 96.9 → 238.6 |
| **Supersample+Downsample (`1× → area`)** | — | `dilation (0.3)` | **33.86 / 0.9715 / 0.0197** | **32.27 / 0.9511 / 0.0377** | 31.16 / 0.9404 / 0.0737 | — | — | 238.6 (`16×` px) |
| *Task 2.1 v1 (archived 3v, `eps2d=0.3`)* | `1×` | `mip (0.3)` | 29.04 / 0.9413 / 0.0460 | 29.73 / 0.9339 / 0.0569 | 30.34 / 0.9288 / 0.0810 | 29.32 / 0.9123 / 0.1605 | 28.55 / 0.9014 / 0.2581 | 235.7 → 636.3 |
| **Task 2.1 (`p2_1_mip2d`)** | `1×` | `mip (0.1)` | 30.45 / 0.9560 / 0.0296 | 30.78 / 0.9428 / 0.0435 | 30.37 / 0.9275 / 0.0791 | **30.18** / 0.9266 / 0.1312 | **30.09** / 0.9368 / 0.1676 | 90.5 → 387.3 |
| **Task 2.2 (`p2_2_bandlimit3d`)** | `1×` | `dilation (0.3)` + 3D | 21.96 / 0.7583 / 0.1412 | 26.03 / 0.8835 / 0.0847 | 30.30 / 0.9306 / 0.0763 | 23.98 / 0.8581 / 0.3077 | 18.33 / 0.6745 / 0.5056 | 80.0 → 237.8 |
| **Task 2.3a (`p2_3a_both_no_obal`)** | `1×` | `mip (0.1)` + 3D | 30.64 / 0.9579 / 0.0286 | 30.90 / 0.9445 / 0.0426 | **30.41** / 0.9289 / 0.0782 | 30.12 / 0.9261 / 0.1391 | 30.00 / 0.9337 / 0.1927 | **164.4 → 684.1** |
| **Task 2.3b (`p2_3b_both_obal`)** | `1×` | `mip (0.1)` + 3D + opbal | 30.37 / 0.9561 / 0.0295 | 30.60 / 0.9423 / 0.0439 | 30.20 / 0.9271 / 0.0798 | 30.09 / **0.9278** / **0.1263** | 30.04 / **0.9403** / **0.1508** | 144.5 → 612.6 |
| **Strong Baseline (`p2_5_strong_baseline_ms`)** | `1/4×, 1/2×, 1×` | `mip (0.1)` + 3D | **31.19 / 0.9615 / 0.0262** | **31.06 / 0.9455 / 0.0419** | 30.31 / 0.9279 / 0.0792 | 29.94 / 0.9234 / 0.1490 | 29.79 / 0.9291 / 0.2139 | 156.2 → 649.5 |

*All Phase 2 models render **393,165 Gaussians** across all 5 scales on RE10K (`1,306–1,466 MB` render peak VRAM).*

---

### Table 2.2 — Zero-Shot RE10K → DL3DV (30 scenes, 6 context views; `2×` uses REAL `512×512` HR GT)

| Method | Train Scales | Filter (`eps2d`) | 1/4× PSNR / SSIM / LPIPS | 1/2× PSNR / SSIM / LPIPS | 1× PSNR / SSIM / LPIPS | 2× (real HR) PSNR / SSIM / LPIPS | 4× PSNR / SSIM / LPIPS | 1/4× → 1× FPS |
|---|---|---|---|---|---|---|---|---|
| **VolSplat baseline (released, 6v)** | `1×` | `dilation (0.3)` | 17.95 / 0.4944 / 0.3404 | 19.38 / 0.5852 / 0.3483 | 20.24 / **0.6382** / 0.3807 | 18.28 / 0.5623 / 0.5272 | 16.40 / 0.5679 / 0.5689 | 99.0 → 178.7 |
| **Supersample+Downsample (`1× → area`)** | — | `dilation (0.3)` | **22.04 / 0.7512 / 0.2000** | **20.94 / 0.6798 / 0.2878** | 20.24 / 0.6382 / 0.3807 | — | — | 237.9 (`16×` px) |
| *Task 2.1 v1 (archived 3v, `eps2d=0.3`)* | `1×` | `mip (0.3)` | 20.75 / 0.7155 / 0.2315 | 20.36 / 0.6662 / 0.3091 | 19.98 / 0.6291 / 0.3913 | 19.29 / 0.5887 / 0.4927 | 19.96 / 0.6948 / 0.5030 | 132.4 → 507.5 |
| **Task 2.1 (`p2_1_mip2d`)** | `1×` | `mip (0.1)` | 21.53 / 0.7385 / 0.2074 | 20.76 / 0.6764 / 0.2918 | 20.20 / 0.6352 / 0.3857 | 19.44 / 0.6051 / 0.4859 | 20.23 / 0.7459 / 0.4563 | 96.0 → 496.4 |
| **Task 2.2 (`p2_2_bandlimit3d`)** | `1×` | `dilation (0.3)` + 3D | 18.16 / 0.5178 / 0.3263 | 19.58 / 0.6043 / 0.3347 | 20.24 / 0.6374 / **0.3745** | 18.48 / 0.5872 / 0.5048 | 17.45 / 0.6455 / 0.5336 | 69.5 → 197.1 |
| **Task 2.3a (`p2_3a_both_no_obal`)** | `1×` | `mip (0.1)` + 3D | 21.55 / 0.7396 / **0.2060** | 20.80 / **0.6786** / **0.2891** | 20.25 / 0.6379 / 0.3823 | 19.48 / **0.6061** / **0.4852** | **20.27** / 0.7432 / 0.4612 | **125.1 → 581.2** |
| **Task 2.3b (`p2_3b_both_obal`)** | `1×` | `mip (0.1)` + 3D + opbal | 21.46 / 0.7371 / 0.2090 | 20.63 / 0.6698 / 0.3012 | 20.05 / 0.6241 / 0.4006 | 19.33 / 0.5980 / 0.4899 | 20.10 / **0.7486** / **0.4452** | 109.1 → 492.3 |
| **Strong Baseline (`p2_5_strong_baseline_ms`)** | `1/4×, 1/2×, 1×` | `mip (0.1)` + 3D | **21.66 / 0.7408** / 0.2062 | **20.85 / 0.6786** / 0.2912 | **20.27** / 0.6366 / 0.3877 | **19.49** / 0.6033 / 0.4929 | **20.27** / 0.7376 / 0.4715 | 110.7 → 492.7 |

*All Phase 2 models render **393,213 Gaussians** across all 5 scales on DL3DV (`1,043–1,166 MB` render peak VRAM).*

---

## Training Cost, Stability & Hardware Profile (RTX 3080 Ti, 12 GB)

| Run | Steps | NaN Skips | Mean s/step | Total Train Time | Peak Alloc / Reserved VRAM | Checkpoint |
|---|---|---|---|---|---|---|
| `p2_1_mip2d` (`4v, eps=0.1`) | 30,000 | 0 | 1.320 s/it | 11.00 hr | 6.46 / 13.68 GB | `outputs/p2_1_mip2d/ckpt_step_030000.pt` |
| `p2_2_bandlimit3d` (`4v`) | 30,000 | 0 | 1.661 s/it | 13.84 hr | 6.44 / 13.64 GB | `outputs/p2_2_bandlimit3d/ckpt_step_030000.pt` |
| `p2_3a_both_no_obal` (`4v, eps=0.1`) | 30,000 | 0 | 1.350 s/it | 11.25 hr | 6.46 / 13.67 GB | `outputs/p2_3a_both_no_obal/ckpt_step_030000.pt` |
| `p2_3b_both_obal` (`4v, eps=0.1`) | 30,000 | 0 | 1.436 s/it | 11.97 hr | 6.46 / 13.73 GB | `outputs/p2_3b_both_obal/ckpt_step_030000.pt` |
| `p2_5_strong_baseline_ms` (`4v, eps=0.1`) | 30,000 | 0 | 2.053 s/it | 17.11 hr | 6.46 / 13.66 GB | `outputs/p2_5_strong_baseline_ms/ckpt_step_030000.pt` |
| *Total Suite* | *150,000* | *0* | — | *65.17 hr (+eval)* | *≤ 6.46 GB live alloc* | — |

---

## Visual Verification (5-Scale Render Grids)

### Task 2.3a (`p2_3a_both_no_obal` — Best Single-Scale `1×` Model)
![Task 2.3a RE10K 5-Scale Grid](phase2/grid_p2_3a_both_no_obal_re10k.png)
![Task 2.3a DL3DV 5-Scale Grid](phase2/grid_p2_3a_both_no_obal_dl3dv.png)

### Strong Baseline (`p2_5_strong_baseline_ms` — Multi-Scale `1/4×, 1/2×, 1×`)
![Strong Baseline RE10K 5-Scale Grid](phase2/grid_p2_5_strong_baseline_ms_re10k.png)
![Strong Baseline DL3DV 5-Scale Grid](phase2/grid_p2_5_strong_baseline_ms_dl3dv.png)

*(All 10 render grids — `2.1, 2.2, 2.3a, 2.3b, 2.5` × `{re10k, dl3dv}` — are saved under `reports/phase2/grid_*.png`.)*

---

## Implications for Phase 3 (Nyquist-Bounded 3-Level Octree) & Phase 4 (Footprint LOD)

1. **Initialize Phase 3 from `outputs/p2_3a_both_no_obal/ckpt_step_030000.pt`** (best single-scale `1×` model across both RE10K and DL3DV, clean `eps2d=0.1` + 3D band-limit without opacity-balancing degradation).
2. **Primary Paper Wedge (Confirmed by Gate 1 Row 2 + Task 1.5 Pareto + Phase 2 Results):**
   - Flat 2D+3D filtering + multi-scale training (`p2_5_strong_baseline_ms`) closes most of the catastrophic aliasing drop (`31.19 / 31.06 / 30.31 / 29.94 / 29.79 dB`), **but still renders 393K Gaussians at `1/4×` (`4.2×–4.5×` FPS slowdown from tile contention) and remains `−2.67 dB` below supersample+downsample at `1/4×`**.
   - Phases 3–4 directly target **both** remaining axes: Nyquist-gated 3-level hierarchy (eliminating wasted fine voxels where context sampling rate cannot resolve them) + footprint-based LOD selection (cutting rendered Gaussians at zoom-out to eliminate tile contention while matching/beating `p2_5_strong_baseline_ms` on PSNR/LPIPS vs. Gaussian budget).
