# Phase 2 Report: Trivial-Port Filter Baselines & Gate 1 Row 2 Decision

**Date:** 2026-12-05  
**Hardware:** 1× NVIDIA GeForce RTX 3080 Ti (12 GB VRAM), WSL2 Ubuntu 22.04 (`scale-splat` conda env)  
**Training Data:** Full `lhmd/re10k_torch` train split (4,866 chunks, 66,033 scenes, shuffled; frozen test splits untouched)  
**Unit Tests (Task 2.4):** 15 / 15 passed (`tests/test_eval_harness.py`, `tests/test_phase2_filters.py`)

---

## Gate 1 Row 2 Decision (Task 2.1: `p2_1_mip2d` Fine-Tune)

Per Gate 1 Directive #1, the inference-time 2D mip swap in Phase 1 was invalid on dilation-trained needle Gaussians (`12.79 dB` at \(1\times\)), so **Task 2.1 (`p2_1_mip2d`)** — a 30,000-step single-scale \(1\times\) fine-tune of VolSplat with `gsplat` antialiased 2D mip rendering (`eps2d=0.3`, no 3D band-limit filter, `17.41M` trainable params in `spare_unet + gaussian_adapter`, 6.63 hr @ `0.796 s/step`, `5.15 GB` peak alloc / `12.24 GB` peak reserved, `0` NaN skips) — explicitly decides **Gate 1 Row 2**:

> **Plan 3 Gate 1 Row 2:** *"Large drop, but the 2D mip filter alone recovers nearly all of it → Easy fix exists; weak paper → Pivot: lead with LOD efficiency at zoom-out (Phase 4) and compute savings."*

### RE10K Five-Scale Table (50 scenes, 6v)

| Method | 1/4× PSNR / SSIM / LPIPS | 1/2× PSNR / SSIM / LPIPS | 1× PSNR / SSIM / LPIPS | 2× PSNR / SSIM / LPIPS | 4× PSNR / SSIM / LPIPS | Δ(1/4× − 1×) | Δ(4× − 1×) |
|---|---|---|---|---|---|---|---|
| **VolSplat baseline (`dilation`)** | 22.13 / 0.7595 / 0.1405 | 26.68 / 0.8905 / 0.0807 | **31.16** / 0.9404 / 0.0737 | 21.04 / 0.7689 / 0.3708 | 15.13 / 0.6251 / 0.5479 | **−9.02 dB** | **−16.03 dB** |
| **Supersample+Downsample (`1× → area`)** | **33.86 / 0.9715 / 0.0197** | **32.27 / 0.9511 / 0.0377** | 31.16 / 0.9404 / 0.0737 | — | — | — | — |
| **Task 2.1 (`p2_1_mip2d`, 1× fine-tune)** | **29.04** / 0.9413 / 0.0460 | **29.73** / 0.9339 / 0.0569 | **30.34** / 0.9288 / 0.0810 | **29.32** / 0.9123 / 0.1605 | **28.55** / 0.9014 / 0.2581 | **−1.30 dB** | **−1.79 dB** |
| **Δ (Task 2.1 vs VolSplat `dilation`)** | **+6.91 dB** (−0.0945 LPIPS) | **+3.05 dB** (−0.0238 LPIPS) | **−0.82 dB** (+0.0073 LPIPS) | **+8.28 dB** (−0.2103 LPIPS) | **+13.42 dB** (−0.2898 LPIPS) | **86% recovered** | **89% recovered** |

### Zero-Shot RE10K → DL3DV Five-Scale Table (30 scenes, 6v; 2× uses real 512×512 HR GT)

| Method | 1/4× PSNR / SSIM / LPIPS | 1/2× PSNR / SSIM / LPIPS | 1× PSNR / SSIM / LPIPS | 2× (real HR) PSNR / SSIM / LPIPS | 4× PSNR / SSIM / LPIPS | Δ(1/4× − 1×) | Δ(2× − 1×) | Δ(4× − 1×) |
|---|---|---|---|---|---|---|---|---|
| **VolSplat baseline (`dilation`)** | 17.95 / 0.4944 / 0.3404 | 19.38 / 0.5852 / 0.3483 | **20.24** / 0.6382 / 0.3807 | 18.28 / 0.5623 / 0.5272 | 16.40 / 0.5679 / 0.5689 | −2.29 dB | −1.96 dB | −3.85 dB |
| **Supersample+Downsample (`1× → area`)** | **22.04 / 0.7512 / 0.2000** | **20.94 / 0.6798 / 0.2878** | 20.24 / 0.6382 / 0.3807 | — | — | — | — | — |
| **Task 2.1 (`p2_1_mip2d`, 1× fine-tune)** | **20.75** / 0.7155 / 0.2315 | **20.36** / 0.6662 / 0.3091 | **19.98** / 0.6291 / 0.3913 | **19.29** / 0.5887 / 0.4927 | **19.96** / 0.6948 / 0.5030 | **+0.77 dB** | **−0.69 dB** | **−0.02 dB** |
| **Δ (Task 2.1 vs VolSplat `dilation`)** | **+2.80 dB** (−0.1089 LPIPS) | **+0.98 dB** (−0.0392 LPIPS) | **−0.26 dB** (+0.0106 LPIPS) | **+1.01 dB** (−0.0345 LPIPS) | **+3.56 dB** (−0.0659 LPIPS) | **>100% recovered** | **65% recovered** | **99% recovered** |

### Visual Verification (Task 2.1 5-Scale Grids)

![Task 2.1 RE10K 5-Scale Grid](phase2/grid_p2_1_mip2d_re10k.png)
![Task 2.1 DL3DV 5-Scale Grid](phase2/grid_p2_1_mip2d_dl3dv.png)

### Explicit Verdict Against Gate 1 Row 2

1. **Gate 1 Row 2 IS TRIGGERED:** Fine-tuning VolSplat with the **2D mip filter alone** recovers **86%** of the \(1/4\times\) drop (`+6.91 dB`) and **89%** of the \(4\times\) drop (`+13.42 dB`) on RE10K, and **99–100%+** of the \(1/4\times / 4\times\) drops on zero-shot DL3DV (`20.75 / 20.36 / 19.98 / 19.29 / 19.96 dB`). Anti-aliasing *alone* on a flat voxel grid is therefore largely closed by 2D mip fine-tuning — confirming Plan 3's exact warning (lines 158 & 195) that **the paper's primary claim should pivot to lead with Nyquist-gated hierarchy + footprint-driven LOD efficiency at zoom-out (Phases 3–4)** rather than 3D filtering alone.
2. **Three real residual gaps remain after 2D mip alone:**
   - **Zoom-out gap vs. Supersample+Downsample control:** Task 2.1 is still **−4.82 dB** behind `1× → area` at \(1/4\times\) (`29.04` vs `33.86 dB`) and **−2.54 dB** at \(1/2\times\) (`29.73` vs `32.27 dB`) on RE10K (`−1.29 dB` / `−0.58 dB` on DL3DV).
   - **\(1\times\) native regression (`−0.82 dB` on RE10K, `31.16 → 30.34 dB`):** Outside Phase 2's `±0.3 dB` acceptance bar. Likely driven by `eps2d=0.3` (AA-Splat / Mip-Splatting use `s=0.1` to avoid `1×` over-blur) + fine-tuning on fixed `3` context views while evaluating on `6` context views (`393k` Gaussians).
   - **\(4\times\) edge pinhole erosion & flat Gaussian cost:** Subtle bright pinhole specks appear along high-contrast edges at \(4\times\) on DL3DV (`grid_p2_1_mip2d_dl3dv.png`) because no 3D scale floor prevents sub-pixel shrinkage (`s_min` drifted down to `0.00222` by step 30K), and all **393,165 Gaussians** are still rendered at \(1/4\times\) (FPS drops from `637 → 236 FPS` on RE10K and `508 → 132 FPS` on DL3DV).

---

## Remaining Phase 2 Variants (Paused Pending Gate 1 Row 2 Direction)

- `p2_2_bandlimit3d` (`configs/p2_2_bandlimit3d.yaml`): 3D band-limit + dilation, 1× single-scale
- `p2_3a_both_no_obal` (`configs/p2_3a_both_no_obal.yaml`): 2D mip + 3D band-limit, no opacity balancing, 1× single-scale
- `p2_3b_both_obal` (`configs/p2_3b_both_obal.yaml`): 2D mip + 3D band-limit + opacity balancing, 1× single-scale
- `p2_5_strong_baseline_ms` (`configs/p2_5_strong_baseline_ms.yaml`): Strong baseline (flat VolSplat + both filters + multi-scale `1/4x, 1/2x, 1x`)
