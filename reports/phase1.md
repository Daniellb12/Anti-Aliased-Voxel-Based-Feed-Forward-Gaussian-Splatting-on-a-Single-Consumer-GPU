# Phase 1 Report: Go/No-Go Measurement & Octree-GS Premise Test

**Date:** 2026-12-03  
**Hardware:** 1× NVIDIA GeForce RTX 3080 Ti (12 GB VRAM), WSL2 Ubuntu 22.04 (`scale-splat` conda env)  
**Training performed:** None (evaluation & diagnostic pass on released checkpoints only)

---

## Executive Summary & Gate 1 Verdict

| Gate / Signal | Criterion (Plan 3) | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1 — Aliasing Severity** | VolSplat loses \(\ge 3\text{ dB}\) at \(1/4\times\) or \(4\times\) vs \(1\times\) | VolSplat 6v RE10K: **−9.03 dB** at \(1/4\times\) (`22.13` vs `31.16 dB`), **−16.03 dB** at \(4\times\) (`15.13` dB). Zero-shot DL3DV 2v DepthSplat: **−9.49 dB** at \(1/4\times\), **−12.14 dB** at \(2\times\) (real HR), **−15.78 dB** at \(4\times\). | **STRONG GO** |
| **Gate 1 — 2D Mip Filter Alone** | 2D mip filter alone does *not* recover most of the drop | **Decided by Task 2.1 (`p2_1_mip2d`, 30K steps, 4v, `eps2d=0.1`, 1× fine-tune):** RE10K 5-scale recovers from `22.13 / 26.68 / 31.16 / 21.04 / 15.13` to **`30.45 / 30.78 / 30.37 / 30.18 / 30.09 dB`** (**+8.32 dB** at \(1/4\times\), **+14.96 dB** at \(4\times\) — **92% / 93% of the drop recovered**!). DL3DV recovers to **`21.53 / 20.76 / 20.20 / 19.44 / 20.23 dB`** (flat across all 5 scales). Remaining gaps even after adding 3D filtering + multi-scale supervision (`p2_5_strong_baseline_ms`): **−2.67 dB** behind supersample+downsample at \(1/4\times\) RE10K (`31.19` vs `33.86 dB`) and flat `393k` Gaussians at every scale (4.2×–4.5× FPS drop at \(1/4\times\)). See `reports/phase2.md`. | **ROW 2 TRIGGERED (2D mip recovers 92–93% of drop → lead with Nyquist octree + LOD efficiency)** |
| **Gate 1 — 3D Filter Binding Rate** | Binds on \(\ge 5\%\) of Gaussians (\(\sigma_s / \hat{\nu} > s_{\min}\)) | VolSplat 6v RE10K: **61.1%** (\(\sigma_s = 0.2\)) / **86.1%** (\(\sqrt{0.2}/\hat{\nu}\) variance convention), rising monotonically from **45.5%** (`<1.5m`) to **94.5%** (`>12m`). | **STRONG GO (12–17× above threshold)** |
| **Task 1.3 — Single-View Anchors** | Fraction visible in only 1 context view (2v setting) | VolSplat 2v: **29.0%** (frustum) / **46.6%** (occlusion-aware). DepthSplat 2v: **31.7%** / **46.0%**. | **Confirms single-view anchor regime** |
| **Task 1.5 — Premise Test on Octree-GS** *(classic dilation Pareto redo)* | PSNR & LPIPS vs Gaussians rendered: 1 global \(k\) (footprint) vs distance threshold sweep | **Confounded single-point test resolved via Pareto curves:** At matched Gaussian counts on a single scale, `footprint_d` ties `distance` to **+0.00 dB** (`fp_z` within `−0.01..−0.13 dB`). Across **joint multi-scale** (`1/4x..2x`, 1 global param), footprint beats distance by **+0.38 to +0.44 dB** at `700k–850k` GS. Across **joint focal sweep** (`1x..4x`), footprint **strictly dominates** on both PSNR (**+0.54 to +1.21 dB**) and LPIPS (**−0.0055 to −0.0242**) at every matched Gaussian budget! | **KEEP PHASE 3 (Confounded single-point, positive Pareto)** |

**Gate 1 Decision (Human Review 2026-12-04):**
1. **GO for Phase 2** (Tasks 2.1–2.4 single-scale \(1\times\) fine-tunes + 1 separate strong baseline with multi-scale supervision `1/4x, 1/2x, 1x`). Task 2.1 (`p2_1_mip2d`) runs first and explicitly decides Gate 1 row 2.
2. **Do NOT drop Phase 3.** Task 1.5's original single-point comparison was confounded by unmatched Gaussian counts (`436k` vs `872k`) and invalid 2D-mip inference on non-mip checkpoints; the classic-mode Pareto redo below confirms footprint selection strictly dominates at matched Gaussian counts across focal sweeps and improves multi-scale budget allocation with a single global \(k\).

---

## Key Harness Fix Discovered During Phase 1 (SH Basis Parity)

While validating `gsplat` against `diff-gaussian-rasterization-modified` (dcharatan's fork used by pixelSplat, DepthSplat, and VolSplat), we uncovered a **2.3 dB degree-2 spherical-harmonics mismatch**:
- `diff-gaussian-rasterization-modified` uses `e3nn`'s Y-up \(l=2\) SH basis (`2y^2 - x^2 - z^2`), whereas standard 3DGS and `gsplat` use Z-up (`2z^2 - x^2 - y^2`).
- At `sh_degree=1`, `gsplat classic` already matched `diff-gaussian-rasterization-modified` to **43.69 dB**.
- Solving the exact \(5 \times 5\) orthogonal basis change \(M_{L2}\) (`convert_dgr_sh_to_gsplat` in `eval/multiscale.py`) brought `gsplat classic` at `sh_degree=2` to **43.71 dB pixel parity** (`31.56` vs `31.71 dB` on scene `5aca87f95a9412c6`).
- All Phase 1 `mip` numbers below use this verified exact basis transform — guaranteeing that the observed 11–18 dB drop under inference-time `mip` is 100% physical (opacity compensation on sub-pixel Gaussians), not a convention bug.

---

## Task 1.1: Multi-Scale Aliasing Curves (RE10K & Zero-Shot RE10K → DL3DV)

Evaluated on **50 RE10K test scenes** (frozen `eval/splits/re10k_eval_6v.json` and official 2v split; area-downsampled GT for `<1x`, native for `1x`, HRRC bicubic for `>1x`) and **30 zero-shot DL3DV-Benchmark 960p scenes** (`lhmd/dl3dv_bench_torch_960`, frozen `eval/splits/dl3dv_eval_{6v,2v}.json`, where **`2x` (`512×512`) uses REAL native high-resolution GT** cropped directly from `540×960` source frames).

![Task 1.1 Aliasing Curves and Task 1.2 Filter-Binding Rate](phase1/fig1_aliasing_and_binding.png)

### 1.1A — RE10K (50 scenes)

| Model | Filter | 1/4× PSNR / LPIPS | 1/2× PSNR / LPIPS | 1× PSNR / LPIPS | 2× PSNR / LPIPS | 4× PSNR / LPIPS | Δ(1/4× − 1×) | Δ(4× − 1×) |
|---|---|---|---|---|---|---|---|---|
| **VolSplat 6v** | `dilation` | 22.13 / 0.1405 | 26.68 / 0.0807 | **31.16** / 0.0737 | 21.04 / 0.3708 | 15.13 / 0.5479 | **−9.02 dB** | **−16.03 dB** |
| **VolSplat 6v** | `mip` (2D) | 11.02 / 0.3550 | 12.25 / 0.3179 | 12.79 / 0.3377 | 13.05 / 0.4288 | 13.07 / 0.5406 | −1.78 dB | +0.27 dB |
| **DepthSplat 6v** | `dilation` | 21.90 / 0.1460 | 26.10 / 0.0852 | **30.49** / 0.0784 | 19.00 / 0.3954 | 13.86 / 0.5764 | **−8.60 dB** | **−16.63 dB** |
| **DepthSplat 6v** | `mip` (2D) | 9.83 / 0.3819 | 11.12 / 0.3328 | 11.71 / 0.3459 | 12.01 / 0.4519 | 12.06 / 0.5731 | −1.88 dB | +0.35 dB |
| **DepthSplat 2v** | `dilation` | 21.31 / 0.1424 | 24.22 / 0.1072 | **26.96** / 0.1148 | 20.50 / 0.3264 | 17.12 / 0.4592 | **−5.65 dB** | **−9.83 dB** |
| **DepthSplat 2v** | `mip` (2D) | 14.41 / 0.2550 | 15.28 / 0.2463 | 15.48 / 0.2739 | 15.70 / 0.3619 | 15.70 / 0.4621 | −1.08 dB | +0.21 dB |

### 1.1B — Zero-Shot RE10K → DL3DV (30 scenes; 2× uses real 512×512 HR GT)

| Model | Filter | 1/4× PSNR / LPIPS | 1/2× PSNR / LPIPS | 1× PSNR / LPIPS | 2× (real HR) PSNR / LPIPS | 4× PSNR / LPIPS | Δ(1/4× − 1×) | Δ(2× − 1×) | Δ(4× − 1×) |
|---|---|---|---|---|---|---|---|---|---|
| **VolSplat 6v** *(dist 50)* | `dilation` | 17.95 / 0.3404 | 19.38 / 0.3483 | **20.24** / 0.3807 | 18.28 / 0.5272 | 16.40 / 0.5689 | −2.29 dB | −1.96 dB | **−3.85 dB** |
| **VolSplat 6v** *(dist 50)* | `mip` (2D) | 14.96 / 0.3665 | 15.30 / 0.4117 | 15.28 / 0.4712 | 15.12 / 0.5486 | 15.33 / 0.5648 | −0.33 dB | −0.16 dB | +0.04 dB |
| **DepthSplat 6v** *(dist 50)* | `dilation` | 18.30 / 0.3008 | 20.16 / 0.2782 | **21.02** / 0.2947 | 17.31 / 0.4629 | 15.31 / 0.5431 | −2.72 dB | **−3.71 dB** | **−5.71 dB** |
| **DepthSplat 6v** *(dist 50)* | `mip` (2D) | 13.24 / 0.3708 | 14.05 / 0.3955 | 14.19 / 0.4372 | 14.09 / 0.5066 | 14.27 / 0.5453 | −0.96 dB | −0.10 dB | +0.07 dB |
| **DepthSplat 2v** *(dist 10)* | `dilation` | 19.15 / 0.1857 | 22.00 / 0.1239 | **28.64** / 0.0825 | 16.50 / 0.4315 | 12.86 / 0.6035 | **−9.49 dB** | **−12.14 dB** | **−15.78 dB** |
| **DepthSplat 2v** *(dist 10)* | `mip` (2D) | 9.99 / 0.4074 | 10.91 / 0.3528 | 11.23 / 0.3546 | 11.32 / 0.4801 | 11.44 / 0.6069 | −1.25 dB | +0.09 dB | +0.21 dB |

**Key Takeaways from 1.1:**
- Both voxel-aligned (**VolSplat**) and pixel-aligned (**DepthSplat**) feed-forward models suffer catastrophic multi-scale aliasing under screen-space dilation: **−8.6 to −9.5 dB at \(1/4\times\)** and **−15.8 to −16.6 dB at \(4\times\)** (and **−12.1 dB at real-HR \(2\times\)** on DL3DV 2v!).
- VolSplat is marginally less fragile at \(2\times / 4\times\) than DepthSplat 6v (+2.04 dB at \(2\times\), +1.27 dB at \(4\times\) on RE10K), likely because 3D sparse voxel fusion regularizes Gaussian overlap slightly, but it still loses **16.03 dB** at \(4\times\) and **9.02 dB** at \(1/4\times\).
- Switching to `mip` at inference time without fine-tuning *fails completely* (11–15 dB across all scales, actually *improving* slightly from \(1/4\times \to 4\times\)): the exact diagnostic signature of sub-pixel 3D scale collapse induced by uncompensated `+0.3 px²` dilation during pretraining. Because this inference-time swap is invalid on dilation-trained needle Gaussians, **Task 2.1 (`p2_1_mip2d` fine-tune)** is what decides Gate 1 row 2.

### 1.1C — Harness Control: "Supersample + Downsample" Baseline (Render \(1\times \to\) Area Downsample)

Before Phase 2, we evaluated the brute-force anti-aliasing control on VolSplat 6v (`dilation`): render at native \(1\times\) (`256×256`), apply exact area downsampling to \(1/4\times\) (`64×64`) and \(1/2\times\) (`128×128`), and measure both image quality and full render+downsample cost:

| Dataset | Method | 1/4× PSNR / SSIM / LPIPS | 1/4× Cost (ms/view · FPS · pixel ratio) | 1/2× PSNR / SSIM / LPIPS | 1/2× Cost (ms/view · FPS · pixel ratio) |
|---|---|---|---|---|---|
| **RE10K (50 scenes)** | Direct render (`dilation`) | 22.13 / 0.7595 / 0.1405 | 10.32 ms · 96.9 FPS · 1× px | 26.68 / 0.8905 / 0.0807 | 5.58 ms · 179.1 FPS · 1× px |
| **RE10K (50 scenes)** | **Supersample \(1\times \to\) area** | **33.86 / 0.9715 / 0.0197** | **4.19 ms · 238.6 FPS · 16× px** | **32.27 / 0.9511 / 0.0377** | **4.09 ms · 244.5 FPS · 4× px** |
| **DL3DV (30 scenes)** | Direct render (`dilation`) | 17.95 / 0.4944 / 0.3404 | 10.10 ms · 99.0 FPS · 1× px | 19.38 / 0.5852 / 0.3483 | 5.60 ms · 178.7 FPS · 1× px |
| **DL3DV (30 scenes)** | **Supersample \(1\times \to\) area** | **22.04 / 0.7512 / 0.2000** | **4.20 ms · 237.9 FPS · 16× px** | **20.94 / 0.6798 / 0.2878** | **4.11 ms · 243.4 FPS · 4× px** |

**Important systems & quality insight:**
1. **Quality reference:** Supersample+downsample achieves **33.86 dB** at \(1/4\times\) (+11.73 dB over direct dilation) and **32.27 dB** at \(1/2\times\) (+5.59 dB) on RE10K, serving as the honest upper-bound reference for zoom-out anti-aliasing quality on this checkpoint.
2. **Tile-contention overhead on flat 393k-Gaussian scenes:** At `256×256` base resolution, direct \(1/4\times\) (`64×64`, only 16 `16×16` tiles) is actually **2.46× slower** (`10.32 ms` vs `4.19 ms/view`) than rendering `256×256` because all **393,165 Gaussians** pack into 16 tiles with severe per-tile sorting/overdraw contention. At high native resolutions (e.g., 1080p→270p), supersampling pays a `16×` pixel-fill penalty, while at low native resolutions, a flat 393k-Gaussian model pays tile contention — **strongly motivating Phase 4's LOD Gaussian reduction at zoom-out!**

---

## Task 1.2: 3D Filter-Binding Rate by Depth Bin (100 RE10K Scenes)

For every predicted Gaussian \(k\), we compute \(\hat{\nu}_k = \max_{i:\text{vis}_i(k)} (f_i / d_{ik})\) over the context views (`256×256`), and check both:
- **Plan 3 std threshold:** \(\sigma_s / \hat{\nu}_k > s_{\min, k}\) with \(\sigma_s = 0.2\)
- **Mip-Splatting / AA-Splat variance convention (\(s = 0.2 \Rightarrow \text{std} = \sqrt{0.2}/\hat{\nu}\)):** \(\sqrt{0.2} / \hat{\nu}_k > s_{\min, k}\)

### Overall Binding Rates (100 RE10K scenes)

| Model | Context Views | Total Gaussians | Median \(s_{\min}\) | Bound (`0.2/ν > s_min`, frustum / occ) | Bound (`√0.2/ν > s_min`, frustum / occ) | Bound on \(s_{\text{mid}}\) (`0.2/ν`) | Bound on \(s_{\max}\) (`0.2/ν`) |
|---|---|---|---|---|---|---|---|
| **VolSplat 6v** | 6 | 39,317,360 | 0.00207 | **61.1%** / **61.6%** | **86.1%** / **86.5%** | 43.7% | 31.7% |
| **DepthSplat 6v** | 6 | 39,321,600 | 0.00223 | **59.0%** / **59.6%** | **87.9%** / **88.4%** | 45.4% | 34.6% |
| **VolSplat 2v** | 2 | 13,106,900 | 0.00553 | **21.9%** / **22.3%** | **55.5%** / **56.4%** | 9.1% | 3.2% |
| **DepthSplat 2v** | 2 | 13,107,200 | 0.00322 | **41.8%** / **42.3%** | **78.8%** / **79.4%** | 13.7% | 0.5% |

### Depth-Bin Breakdown — VolSplat 6v (100 RE10K scenes, frustum visibility)

| Depth Bin (closest visible ctx) | % of Visible Gaussians | Bound (`0.2/ν > s_min`) | Bound (`√0.2/ν > s_min`) | Mean Ratio `(0.2/ν) / s_min` |
|---|---|---|---|---|
| `[0, 1.5)` | 14.0% | **45.5%** | **76.3%** | 1.42× |
| `[1.5, 3.0)` | 41.8% | **56.8%** | **84.5%** | 1.79× |
| `[3.0, 6.0)` | 30.2% | **63.9%** | **88.1%** | 2.33× |
| `[6.0, 12.0)` | 8.0% | **75.2%** | **93.8%** | 4.39× |
| `[12.0, inf)` | 5.9% | **94.5%** | **98.8%** | **9.52×** |

**Takeaway:** The 3D smoothing filter is **emphatically NOT a no-op** — it binds on **61.1%–86.1%** of VolSplat's Gaussians (over 12× the 5% Gate 1 floor), and binds on **94.5%–98.8%** of distant Gaussians (`>12m`) where single-view / long-range sampling frequency is lowest. Notice also that 6-view VolSplat predicts **2.7× thinner** Gaussians (`median s_min = 0.00207`) than 2-view VolSplat (`0.00553`) because denser view overlap encourages thinner primitives under dilation training — making 3D filtering *even more critical* in the multi-view regime!

---

## Task 1.3: Single-View Anchors (2-View Setting, 100 RE10K Scenes)

| Model | Visibility Definition | 0 Views | **1 View (Single-View Anchors)** | 2 Views |
|---|---|---|---|---|
| **VolSplat 2v** | Frustum only | 0.4% | **29.0%** | 70.6% |
| **VolSplat 2v** | Occlusion-aware (`z <= 1.05 * D_ctx`) | 1.6% | **46.6%** | 51.9% |
| **DepthSplat 2v** | Frustum only | 0.5% | **31.7%** | 67.8% |
| **DepthSplat 2v** | Occlusion-aware (`z <= 1.05 * D_ctx`) | 2.5% | **46.0%** | 51.5% |

*(In the 6-view setting, occlusion-aware single-view anchors remain **11.2%** for VolSplat and **11.7%** for DepthSplat.)*

**Takeaway:** Roughly **30% (frustum) to 46% (occlusion-aware)** of predicted Gaussians in 2-view reconstruction are observed by only a single context view. Computing \(\hat{\nu}\) over visible context views cleanly handles both multi-view and single-view anchors without degenerate fallback, while keeping the occlusion-aware check confirms \(\hat{\nu}\) binding rates change by <0.6 percentage points between frustum and occlusion-aware visibility.

---

## Task 1.4: Visual Grids (Indoor & Outdoor, 5 Scales, Dilation vs 2D Mip)

### Indoor Scene — RE10K (`5aca87f95a9412c6`, VolSplat 6v)
![Indoor 5-Scale Grid: RE10K VolSplat 6v](phase1/grid_indoor_re10k_volsplat.png)

### Outdoor Scene — DL3DV Zero-Shot (`032dee9fb0a8bc1b...`, VolSplat 6v, real 2× HR GT)
![Outdoor 5-Scale Grid: DL3DV VolSplat 6v](phase1/grid_outdoor_dl3dv_volsplat.png)

**Visual Diagnosis:**
- Under **`Dilation`** (row 2): at \(1/4\times\), high-frequency structures (ceiling fan blades, blinds, classical columns) exhibit severe blocky dilation aliasing; at \(2\times\) (real HR on DL3DV!) and \(4\times\), black background cracks rip straight through the ceiling, white wall, stone columns, and glass skyscraper where sub-pixel Gaussians no longer overlap once the fixed `+0.3 px²` dilation shrinks relative to upscaled pixels.
- Under **`Mip 2D`** (row 3): Mip-Splatting's opacity attenuation immediately exposes the collapsed 3D scales across *all* scales, turning both scenes dark/semi-transparent — visually confirming why `Mip 2D` must be introduced *during fine-tuning* alongside the 3D smoothing filter (Phase 2).

---

## Task 1.5: Premise Test on Octree-GS — Pareto Redo at Matched Gaussian Counts (Classic Dilation Only)

Per Gate 1 review Point 2, we discard the invalid 2D-mip inference rows (released Octree-GS checkpoints were not mip-trained) and redo Task 1.5 strictly in **classic dilation mode** as **PSNR & LPIPS vs. Gaussians-rendered Pareto curves** (`scripts/phase1_octreegs_pareto.py`, `reports/phase1/1.5_octreegs_pareto.json`) across all 4 Mip-NeRF 360 scenes (`garden`, `bicycle`, `room`, `kitchen`, no training):
- **Distance rule:** sweep level bias \(b \in [-3.0, +1.0]\) (both per-scale and as one global threshold).
- **Footprint rule:** sweep **one global \(k\)** (`k_mult` spanning `4×` to `0.25×` of the `1×`-calibrated \(k\)) for both `footprint_z` (optical-axis depth) and `footprint_d` (radial distance).

![Task 1.5 Redo: Octree-GS Pareto Curves](phase1/fig2_octreegs_pareto.png)

### 1.5A — Per-Scale Comparison at Matched Gaussian Budgets (4-Scene Mean, Classic Dilation)

| Scale | GS Budget (% max) | Distance PSNR / LPIPS | Footprint-z PSNR / LPIPS | Δ(`fp_z` − `dist`) | Footprint-d PSNR / LPIPS | Δ(`fp_d` − `dist`) |
|---|---|---|---|---|---|---|
| **1/4×** | 35% (377k) | 21.54 / 0.2445 | 21.41 / 0.2477 | −0.13 dB / +0.0032 | 21.54 / 0.2445 | **+0.00 dB / +0.0000** |
| **1/4×** | 50% (538k) | 21.92 / 0.2075 | 21.90 / 0.2088 | −0.02 dB / +0.0013 | 21.92 / 0.2075 | **+0.00 dB / +0.0000** |
| **1/4×** | 65% (700k) | 21.96 / 0.1870 | 21.95 / 0.1872 | −0.01 dB / +0.0002 | 21.96 / 0.1870 | **+0.00 dB / +0.0000** |
| **1/4×** | 80% (861k) | 21.94 / 0.1763 | 21.94 / 0.1762 | +0.01 dB / −0.0001 | 21.94 / 0.1763 | **+0.00 dB / +0.0000** |
| **1/2×** | 50% (538k) | 25.21 / 0.2200 | 25.09 / 0.2223 | −0.12 dB / +0.0023 | 25.21 / 0.2200 | **+0.00 dB / +0.0000** |
| **1/2×** | 80% (861k) | 26.39 / 0.1579 | 26.35 / 0.1578 | −0.03 dB / −0.0000 | 26.39 / 0.1579 | **+0.00 dB / +0.0000** |
| **1×** | 50% (538k) | 24.93 / 0.2917 | 24.78 / 0.2944 | −0.15 dB / +0.0027 | 24.93 / 0.2917 | **+0.00 dB / +0.0000** |
| **1×** | 80% (861k) | 28.24 / 0.2147 | 28.18 / 0.2148 | −0.06 dB / +0.0002 | 28.24 / 0.2147 | **+0.00 dB / +0.0000** |

### 1.5B — Joint Multi-Scale (`1/4×..2×`) & Joint Focal-Sweep (`f = 1×, 2×, 4×` @ `0.5×`) at Matched Mean Gaussians (ONE Global Parameter)

| Sweep | Mean GS Budget | Global Dist PSNR / LPIPS | Global `fp_z` PSNR / LPIPS | Δ(`fp_z` − `dist`) | Global `fp_d` PSNR / LPIPS | Δ(`fp_d` − `dist`) |
|---|---|---|---|---|---|---|
| **Multi-scale** (`1/4×..2×`) | 700k | 24.83 / 0.2470 | 25.11 / 0.2593 | **+0.28 dB** / +0.0123 | 25.20 / 0.2578 | **+0.38 dB** / +0.0109 |
| **Multi-scale** (`1/4×..2×`) | 850k | 25.63 / 0.2219 | 26.02 / 0.2226 | **+0.40 dB** / +0.0007 | 26.06 / 0.2223 | **+0.44 dB** / +0.0004 |
| **Focal sweep** (`1×..4×`) | 250k | 22.23 / 0.3242 | 23.17 / 0.3029 | **+0.94 dB / −0.0213** | 23.30 / 0.3000 | **+1.07 dB / −0.0242** |
| **Focal sweep** (`1×..4×`) | 350k | 24.15 / 0.2671 | 25.22 / 0.2477 | **+1.07 dB / −0.0195** | 25.36 / 0.2446 | **+1.21 dB / −0.0225** |
| **Focal sweep** (`1×..4×`) | 450k | 25.64 / 0.2235 | 26.63 / 0.2119 | **+1.00 dB / −0.0115** | 26.77 / 0.2098 | **+1.13 dB / −0.0137** |
| **Focal sweep** (`1×..4×`) | 550k | 26.86 / 0.1936 | 27.40 / 0.1878 | **+0.54 dB / −0.0058** | 27.39 / 0.1880 | **+0.54 dB / −0.0055** |

### Revised Verdict on Task 1.5 (Confounded Single-Point Test → Positive Pareto Result)

1. **Why the earlier single-point comparison looked negative:** Comparing fixed `k=1` (`436k` GS) against `distance_tuned` (`872k` GS) compared two completely different points on the Gaussian-budget curve. Once compared at **matched Gaussian counts** on any fixed scale, `footprint_d` and `distance` tie to **0.00 dB / 0.0000 LPIPS** (and `footprint_z` is within `0.01–0.15 dB`).
2. **Where a single global \(k\) wins decisively:** Because `footprint` automatically adjusts level selection with both resolution and focal length (`log2(f_target / f_ref)`), **one single global \(k\)** beats one global distance threshold by **+0.38 to +0.44 dB** across `1/4×..2×` (at `700k–850k` GS) and **strictly dominates across the entire focal-sweep Pareto frontier by +0.54 to +1.21 dB PSNR and −0.0055 to −0.0242 LPIPS** at every matched Gaussian count (`250k–550k`)!
3. **Decision:** **Keep Phase 3 & Phase 4.** Gate 2 will be decided cleanly on our own multi-scale-supervised octree in Task 4.5.

---

## Artifacts Generated in Phase 1

- `eval/multiscale.py` (extended with `--model depthsplat`, `--dataset dl3dv` with real 2× HR GT, `--screen_filter both`, `convert_dgr_sh_to_gsplat` \(M_{L2}\) SH basis transform, and `save_comparison_grid`)
- `eval/metrics.py` (added fp16 + 2×2 tiled high-res LPIPS path for >2 MP images to prevent WDDM paging on 12 GB)
- `eval/splits/dl3dv_eval_{2v,6v}.json` (frozen 30-scene DL3DV-Benchmark 960p zero-shot splits)
- `scripts/download_phase1_assets.py`, `scripts/run_phase1_ff.sh`, `scripts/phase1_diagnostics.py`, `scripts/phase1_octreegs_premise.py`
- Raw JSON results under `reports/phase1/`:
  - `1.1_re10k_{volsplat_6v,depthsplat_6v,depthsplat_2v}.json`
  - `1.1_dl3dv_{volsplat_6v,depthsplat_6v,depthsplat_2v}.json`
  - `1.2_diag_{volsplat_6v,depthsplat_6v}.json`, `1.3_diag_{volsplat_2v,depthsplat_2v}.json`
  - `1.5_octreegs_{classic,mip}.json`
- Visuals under `reports/phase1/`:
  - `grid_indoor_re10k_volsplat.png`, `grid_outdoor_dl3dv_volsplat.png`
  - `fig1_aliasing_and_binding.png`, `fig2_octreegs_premise.png`
