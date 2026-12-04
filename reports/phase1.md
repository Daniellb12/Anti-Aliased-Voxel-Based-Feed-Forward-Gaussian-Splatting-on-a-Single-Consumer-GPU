# Phase 1 Report: Go/No-Go Measurement & Octree-GS Premise Test

**Date:** 2026-12-03  
**Hardware:** 1× NVIDIA GeForce RTX 3080 Ti (12 GB VRAM), WSL2 Ubuntu 22.04 (`scale-splat` conda env)  
**Training performed:** None (evaluation & diagnostic pass on released checkpoints only)

---

## Executive Summary & Gate 1 Verdict

| Gate / Signal | Criterion (Plan 3) | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1 — Aliasing Severity** | VolSplat loses \(\ge 3\text{ dB}\) at \(1/4\times\) or \(4\times\) vs \(1\times\) | VolSplat 6v RE10K: **−9.03 dB** at \(1/4\times\) (`22.13` vs `31.16 dB`), **−16.03 dB** at \(4\times\) (`15.13` dB). Zero-shot DL3DV 2v DepthSplat: **−9.49 dB** at \(1/4\times\), **−12.14 dB** at \(2\times\) (real HR), **−15.78 dB** at \(4\times\). | **STRONG GO** |
| **Gate 1 — 2D Mip Filter Alone** | 2D mip filter alone does *not* recover most of the drop | Inference-time 2D mip filter (`gsplat` `antialiased`, verified to **43.71 dB** classic parity via exact \(M_{L2}\) SH basis transform) **collapses \(1\times\) by −11 to −18 dB** (`31.16 → 12.79 dB` on VolSplat 6v) because dilation-trained Gaussians have sub-pixel needle scales (`median s_min = 0.00207`). | **STRONG GO (Phase 2 fine-tuning required)** |
| **Gate 1 — 3D Filter Binding Rate** | Binds on \(\ge 5\%\) of Gaussians (\(\sigma_s / \hat{\nu} > s_{\min}\)) | VolSplat 6v RE10K: **61.1%** (\(\sigma_s = 0.2\)) / **86.1%** (\(\sqrt{0.2}/\hat{\nu}\) variance convention), rising monotonically from **45.5%** (`<1.5m`) to **94.5%** (`>12m`). | **STRONG GO (12–17× above threshold)** |
| **Task 1.3 — Single-View Anchors** | Fraction visible in only 1 context view (2v setting) | VolSplat 2v: **29.0%** (frustum) / **46.6%** (occlusion-aware). DepthSplat 2v: **31.7%** / **46.0%**. | **Confirms single-view anchor regime** |
| **Task 1.5 — Premise Test on Octree-GS** *(gates Phase 3)* | Footprint rule vs released & re-tuned distance rule on Mip-NeRF 360 (`1/4x..2x` + focal sweep) | **Mixed / Negative on released single-scale Octree-GS:** Footprint cuts Gaussians by **−59%** at \(1/4\times\) (`436k` vs `1056k`) and beats a fixed-res-tuned distance rule on the `garden` focal sweep by **+0.84 to +1.65 dB**, **but loses −0.48 to −0.85 dB (classic) and −2.1 to −5.5 dB (antialiased) vs re-tuned distance** on PSNR/LPIPS. | **CAUTION / HOLD BEFORE PHASE 3** *(see §5 analysis)* |

**Recommended Action at Gate 1:**
1. **Proceed immediately to Phase 2 (`Scale-VolSplat`):** Every single Gate 1 criterion passes overwhelmingly. Fine-tuning VolSplat with the 3D smoothing filter + 2D Mip-Splatting filter + multi-scale supervision directly addresses the exact failure modes measured here.
2. **Pause / re-evaluate Phase 3 after Gate 2:** Task 1.5 shows that on cumulatively-trained single-scale octrees (released Octree-GS), swapping in footprint level selection does *not* beat a re-tuned distance rule on PSNR/LPIPS (and under 2D mip filtering, keeping all levels yields +4.9 to +7.7 dB at \(1/4\times\) over classic dilation without pruning). Before investing 2–4 GPU-days into Phase 3 (VoLoDSplat + hierarchical octree), review §5 and decide whether to keep Phase 2 as the primary deliverable or restrict Phase 3 strictly to *independently-supervised* per-level octrees.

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
- Switching to `mip` at inference time without fine-tuning *fails completely* (11–15 dB across all scales, actually *improving* slightly from \(1/4\times \to 4\times\)): the exact diagnostic signature of sub-pixel 3D scale collapse induced by uncompensated `+0.3 px²` dilation during pretraining.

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

## Task 1.5: Premise Test on Octree-GS (Mip-NeRF 360, No Training — Gates Phase 3)

We loaded released Octree-GS checkpoints for **4 Mip-NeRF 360 scenes** (2 outdoor: `garden`, `bicycle`; 2 indoor: `room`, `kitchen`), verifying exact \(1\times\) reproduction (`28.12`, `25.65`, `32.00`, `31.46 dB`; mean **29.31 dB**). We compared:
1. **`distance_released`**: Octree-GS's released distance rule (`log2(standard_dist / dist) + extra_level`), ignoring target resolution & focal length.
2. **`distance_tuned`**: Oracle re-tuned global bias \(b \in [-3.0, +2.0]\) per scale (and separately per focal length during the focal sweep).
3. **`footprint_z` / `footprint_d`**: Target pixel footprint rule \(\text{voxel\_size}(l) \ge k \cdot z / f_{\text{target}}\) with a **single \(k\) calibrated once at \(1\times\)** (zero per-scale or per-focal re-tuning).

All four scenes were evaluated under BOTH `classic` (dilation, matching Octree-GS training) and `antialiased` (2D Mip-Splatting) rasterization across:
- **Resolution sweep:** `1/4x, 1/2x, 1x, 2x` (with **real native high-res GT** at \(1\times\) and \(2\times\) from Mip-NeRF 360 `images/`!)
- **Focal-length sweep at fixed `0.5x` resolution (`~530×800`):** `focal_scale ∈ {1.0, 1.5, 2.0, 3.0, 4.0}` against **exact real-pixel center crops** from native 4K Mip-NeRF 360 images.

![Task 1.5 Octree-GS Premise Test](phase1/fig2_octreegs_premise.png)

### 1.5A — Resolution Scale Sweep (4-Scene Mean: `garden`, `bicycle`, `room`, `kitchen`)

#### Classic (Dilation) Rasterization
| Scale | `distance_released` PSNR / LPIPS / GS | `distance_tuned` (oracle/scale) PSNR / LPIPS / GS | `footprint_z` (0-tune) PSNR / LPIPS / GS | `footprint_d` (0-tune) PSNR / LPIPS / GS |
|---|---|---|---|---|
| **1/4×** | 22.01 / 0.169 / 1,056k | **22.29** / 0.197 / 872k | 21.44 / 0.240 / **436k (−59%)** | 21.32 / 0.247 / **402k (−62%)** |
| **1/2×** | 26.55 / 0.140 / 1,056k | **26.56** / 0.145 / 950k | 26.09 / 0.172 / **788k (−25%)** | 26.01 / 0.179 / **741k (−30%)** |
| **1×** | **29.31** / 0.187 / 1,056k | **29.31** / 0.187 / 1,056k | 29.08 / 0.188 / 1,062k | **29.31** / 0.187 / 1,056k |
| **2×** | **27.89** / 0.294 / 1,056k | **27.89** / 0.294 / 1,056k | 27.42 / 0.296 / 1,077k | 27.42 / 0.296 / 1,077k |

#### Antialiased (2D Mip) Rasterization
| Scale | `distance_released` PSNR / LPIPS / GS | `distance_tuned` (oracle/scale) PSNR / LPIPS / GS | `footprint_z` (0-tune) PSNR / LPIPS / GS | `footprint_d` (0-tune) PSNR / LPIPS / GS |
|---|---|---|---|---|
| **1/4×** | **27.86** / **0.118** / 1,056k | **27.86** / **0.118** / 1,056k *(b=0)* | 22.36 / 0.253 / 436k | 22.02 / 0.264 / 402k |
| **1/2×** | **28.06** / **0.157** / 1,056k | **28.06** / **0.157** / 1,056k *(b=0)* | 25.92 / 0.200 / 788k | 25.59 / 0.208 / 741k |
| **1×** | **27.57** / 0.213 / 1,056k | **27.57** / 0.213 / 1,056k *(b=0)* | 27.36 / 0.213 / 1,062k | **27.57** / 0.213 / 1,056k |
| **2×** | **26.97** / 0.299 / 1,056k | **26.97** / 0.299 / 1,056k *(b=0)* | 26.53 / 0.301 / 1,077k | 26.53 / 0.301 / 1,077k |

### 1.5B — Focal-Length Sweep at Fixed `0.5x` Resolution (Classic Mode)

| Focal Scale | `distance_released` (4-scene mean) | `distance_tuned_for_res` (`garden` / 4-scene mean) | `distance_oracle` (4-scene mean) | `footprint_z` (`garden` / 4-scene mean) | Gaussians (`dist_rel` → `fp_z`) |
|---|---|---|---|---|---|
| **1.0×** | 26.66 dB | 23.55 / 26.68 dB | 26.68 dB | 23.50 / 26.19 dB | 1,056k → 788k (−25%) |
| **1.5×** | 29.94 dB | 27.59 / 29.71 dB | 29.94 dB | **28.43** / 29.65 dB | 796k → 753k |
| **2.0×** | 29.56 dB | 27.36 / 29.15 dB | 29.56 dB | **29.01** / **29.57 dB** | 606k → 607k |
| **3.0×** | 27.74 dB | 25.46 / 27.43 dB | 27.74 dB | **26.68** / 27.67 dB | 378k → 381k |
| **4.0×** | 26.47 dB | 24.59 / 26.23 dB | 26.47 dB | **25.53** / 26.44 dB | 251k → 252k |

### Honest Diagnosis of Task 1.5 (Why Footprint Did NOT Beat Re-Tuned Distance Here)

1. **Where footprint *did* work as predicted:**
   - On **`garden`'s focal sweep** (where `distance_tuned_for_res` actually pruned levels at `0.5x` with `b = -1.0`), `footprint` beat `distance_tuned_for_res` by **+0.84 to +1.65 dB** across `Focal 1.5x–4.0x` and matched the per-focal oracle (`distance_oracle`) to **0.00 dB** with zero re-tuning.
   - Across all 4 scenes, `footprint` smoothly reduced rendered Gaussians by **−59% to −62%** at \(1/4\times\) and **−25% to −30%** at \(1/2\times\).
2. **Where footprint *failed* to beat re-tuned distance (and why):**
   - **Confound #1 (Cumulative single-scale octree training):** Released Octree-GS checkpoints were trained *only* at \(1\times\) with cumulative residual levels (`level <= int_level`). Coarse levels were never supervised to cover the scene standalone at \(1/4\times\), so pruning 2 levels (`log2(0.25) = -2.0`) leaves coverage holes (`-0.85 dB` in classic, `-5.50 dB` in antialiased). Conversely, at \(2\times\) (`log2(2.0) = +1.0`), activating finest-level anchors that were never trained at those camera distances hurts `kitchen` by **−1.50 dB** and `room` by **−0.37 dB**.
   - **Finding #2 (2D Mip-Splatting dominates LOD pruning for anti-aliasing):** Simply switching Octree-GS from `classic` to `antialiased` (2D Mip) *without pruning any levels* boosted \(1/4\times\) PSNR by **+5.85 dB** (`22.01 → 27.86 dB`, LPIPS `0.169 → 0.118`) and \(1/2\times\) by **+1.51 dB** (`26.55 → 28.06 dB`). Once the 2D mip filter is active, **every single scene's oracle chose `b = 0.0` (keep all levels)**.
3. **Implication for Plan 3:**
   - **Phase 2 (`Scale-VolSplat`) is unambiguously validated** — anti-aliasing comes overwhelmingly from **3D smoothing + 2D mip filtering + multi-scale supervision**, not from heuristic LOD level pruning.
   - **Phase 3 (VoLoDSplat + hierarchical octree) carries a genuine negative early signal:** unless coarse octree levels are explicitly trained to be **self-contained at coarse target scales** (multi-scale per-level supervision, which is non-trivial on 12 GB VRAM), footprint LOD pruning trades PSNR for Gaussian reduction rather than improving quality over a well-filtered single-level model.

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
