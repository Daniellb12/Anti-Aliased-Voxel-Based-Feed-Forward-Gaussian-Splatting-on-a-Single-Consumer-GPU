# Scale-Aware Feed-Forward Splatting — Agent Handoff & Results Summary (Phases 0–2 Complete)

**Last Updated:** 2026-12-09  
**Repository:** `C:\Users\Daniel\740_Test_Piece\scale-splat` (WSL: `/mnt/c/Users/Daniel/740_Test_Piece/scale-splat`)  
**Git Commit:** `f844b09` (`master`, clean working tree)  
**Master Build Plan:** `C:\Users\Daniel\740_Test_Piece\Plan_3_Full_build_plan_VolSplat_RE10K_checkpoint_only.md`  
**Status:** **Phases 0, 1, and 2 COMPLETE & VERIFIED.** Ready to begin **Phase 3 (Nyquist-bounded 3-level octree)** initialized from `outputs/p2_3a_both_no_obal/ckpt_step_030000.pt`.

---

## 1. Environment, Hardware & Hard Rules

- **GPU / Host:** 1× NVIDIA GeForce RTX 3080 Ti (**12 GB VRAM**), Windows 11 + WSL2 `Ubuntu-22.04`.
- **Conda Env (WSL):**
  ```bash
  source ~/miniconda/etc/profile.d/conda.sh && conda activate scale-splat
  cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
  ```
  - Installed stack: PyTorch + CUDA, `MinkowskiEngine`, `gsplat` (`rasterize_mode="antialiased"`), `diff-gaussian-rasterization-modified`, `lpips`, `hydra-core`, `pytest`.
- **Non-Negotiable Invariants:**
  1. **Never edit `third_party/`** (`volsplat`, `depthsplat`, `volodsplat`, `octreegs`) — wrap non-intrusively in `ssplat/`.
  2. **Never train on test splits** — `train_phase2.py` asserts `train_dir.name == "train"`; verified `0` overlapping scenes between `re10k/train` (66,033 scenes) and the 50 RE10K eval scenes.
  3. **Never supervise above `1×` input resolution** — assert `max(train_scales) <= 1.0`.
  4. **One eval harness:** `eval/multiscale.py` is the single evaluation harness for all models and phases.
  5. **12 GB WDDM paging ceiling:** On Windows WSL2 WDDM, reserving >11.5–12.0 GB triggers silent host-RAM paging (10×–30× slowdown). Always keep peak allocated ≤7 GB and flush fragmented MinkowskiEngine cache when `memory_reserved() > 8.5 GB` (`gc.collect(); torch.cuda.empty_cache()`).

---

## 2. Data & Key Artifacts on Disk

| Asset | Path (Windows / WSL `/mnt/c/...`) | Details |
|---|---|---|
| **RE10K Full Train Split** | `C:\Users\Daniel\740_Test_Piece\re10k\train\` | **4,866 / 4,866** `.torch` chunks (**66,033 scenes**, 481.3 GB) from `lhmd/re10k_torch` |
| **RE10K Test Split (frozen)** | `C:\Users\Daniel\740_Test_Piece\re10k\test\` | 50-scene eval split (`eval/splits/re10k_eval_6v.json`) |
| **DL3DV 960p Test (frozen)** | `C:\Users\Daniel\740_Test_Piece\dl3dv_bench_960\test\` | 30-scene zero-shot split (`eval/splits/dl3dv_eval_{6v,2v}.json`); native `540×960` gives **real `512×512` (`2×`) HR GT** |
| **Pretrained VolSplat RE10K** | `C:\Users\Daniel\740_Test_Piece\volsplat-re10k-256x256\volsplat-re10k-256x256.ckpt` | 6v RE10K baseline (`31.16 dB` @ `1×`) |
| **Phase 2 Final Checkpoints** | `scale-splat/outputs/p2_{1_mip2d,2_bandlimit3d,3a_both_no_obal,3b_both_obal,5_strong_baseline_ms}/ckpt_step_030000.pt` | All 5 trained 30K steps (`4v` ctx, full RE10K train, `0` NaNs, includes `filter_spec` + `git_commit`) |
| **Best Phase 2 Single-Scale Ckpt** | `scale-splat/outputs/p2_3a_both_no_obal/ckpt_step_030000.pt` | **Recommended Phase 3 initialization checkpoint** |
| **Archived Phase 2 v1 (`3v, eps=0.3`)** | `scale-splat/outputs/p2_1_mip2d_3v_eps03/` | Superseded by `4v, eps2d=0.1` suite |
| **Phase Reports & Raw JSONs** | `scale-splat/reports/{0.8_volodsplat_dryrun.md,phase1.md,phase2.md}` & `reports/{phase1,phase2}/*.{json,png}` | All tables, figures, per-scene metrics, and 5-scale render grids |
| **GPU Queue Tracker** | `scale-splat/gpu_queue.md` | Up-to-date log of all completed runs & next queued phase |

---

## 3. Phase 0 Highlights (Infrastructure, Parity & Weight Transfer)

- **Exact SH Basis Parity Fix (`eval/multiscale.py:convert_dgr_sh_to_gsplat`):** `diff-gaussian-rasterization-modified` (VolSplat / DepthSplat) uses `e3nn` Y-up \(l=2\) SH basis, whereas `gsplat` uses standard Z-up \(l=2\). Applying the exact \(5 \times 5\) orthogonal transform \(M_{L2}\) brought `gsplat` classic parity to **43.71 dB** at `sh_degree=2` (eliminating a 2.3 dB mismatch).
- **12 GB Training Recipe (`ssplat/filters/volsplat_adapter.py`):**
  - Freeze 2D `depth_predictor` + `feature_upsampler` in `bf16` + `no_grad`, flush CUDA cache right after `depth_predictor`.
  - Train 3D branch (`17.41M` params: activation-checkpointed `gaussian_regressor` + activation-checkpointed MinkowskiEngine `spare_unet` + `gaussian_head` + `gaussian_adapter`) in `fp32`.
  - VRAM limit check: `6v` (`7.11 / 12.47 GB`) and `5v` (`7.55 / 12.58 GB` on wide-baseline scenes) triggered WDDM paging; **`4v` (`min_gap=20, max_gap=50`, `~262k` GS)** ran stably at **`6.44–6.46 GB` peak alloc** with zero stalls.
- **Task 0.8 VoLoDSplat Weight-Transfer Dry Run (`reports/0.8_volodsplat_dryrun.md`):** Remapping `spare_unet.` → `spare_net.unet.` transfers **761 keys / 137.99M of 139.05M params (99.24%)** from VolSplat's RE10K checkpoint into DA2 ViT-B VoLoDSplat (`0` shape mismatches; only `MinkowskiInstanceNorm`, `FlashWindowAttention`, and `level_embedding` are fresh).

---

## 4. Phase 1 Summary & Gate 1 Decisions (`reports/phase1.md`)

### 4.1 Multi-Scale Aliasing Baselines (Released Checkpoints, `dilation`, No Training)

- **RE10K (50 scenes):**
  - **VolSplat 6v:** `1/4×: 22.13` | `1/2×: 26.68` | **`1×: 31.16`** | `2×: 21.04` | `4×: 15.13 dB` (**−9.02 dB** @ `1/4×`, **−16.03 dB** @ `4×`).
  - **DepthSplat 6v:** `21.90 / 26.10 / 30.49 / 19.00 / 13.86 dB` (**−8.60 / −16.63 dB**).
  - **DepthSplat 2v:** `21.31 / 24.22 / 26.96 / 20.50 / 17.12 dB` (**−5.65 / −9.83 dB**).
- **Zero-Shot RE10K → DL3DV (30 scenes; `2×` uses REAL `512×512` HR GT):**
  - **VolSplat 6v:** `17.95 / 19.38 / 20.24 / 18.28 (real HR) / 16.40 dB`.
  - **DepthSplat 6v:** `18.30 / 20.16 / 21.02 / 17.31 (real HR) / 15.31 dB`.
  - **DepthSplat 2v:** `19.15 / 22.00 / 28.64 / 16.50 (real HR) / 12.86 dB` (**−12.14 dB** on real HR `2×`!).
- **Inference-time 2D mip swap without fine-tuning** collapses to 11–15 dB due to dilation-induced sub-pixel needle collapse, so **Task 2.1 fine-tuning** decides Gate 1 Row 2.

### 4.2 Harness Control: "Supersample + Downsample" (`1×` render → area-downsample, VolSplat 6v `dilation`)

| Dataset | 1/4× PSNR / SSIM / LPIPS (Cost) | 1/2× PSNR / SSIM / LPIPS (Cost) |
|---|---|---|
| **RE10K (50 scenes)** | **33.86 / 0.9715 / 0.0197** (`4.19 ms`, `238.6 FPS`, `16×` px) vs direct `22.13 dB` (`10.32 ms`, `96.9 FPS`) | **32.27 / 0.9511 / 0.0377** (`4.09 ms`, `244.5 FPS`, `4×` px) vs direct `26.68 dB` (`5.58 ms`, `179.1 FPS`) |
| **DL3DV (30 scenes)** | **22.04 / 0.7512 / 0.2000** (`4.20 ms`, `237.9 FPS`, `16×` px) vs direct `17.95 dB` (`10.10 ms`, `99.0 FPS`) | **20.94 / 0.6798 / 0.2878** (`4.11 ms`, `243.4 FPS`, `4×` px) vs direct `19.38 dB` (`5.60 ms`, `178.7 FPS`) |

*Systems insight:* On a flat 393k-Gaussian scene, direct `1/4×` (`64×64` = 16 tiles) suffers **2.5×–4.5× FPS drop** from per-tile sorting/overdraw contention — directly motivating Phase 4 LOD Gaussian reduction at zoom-out.

### 4.3 3D Filter-Binding Rate (Task 1.2) & Single-View Anchors (Task 1.3) — 100 RE10K Scenes

- **3D Filter Binding (`σ_s / ν̂ > s_min`):** Binds on **61.1%** (`σ_s=0.2`) / **86.1%** (`√0.2` variance convention) of VolSplat 6v Gaussians (**12–17× above** Gate 1's 5% threshold), rising monotonically from **45.5%** (`<1.5m`) to **94.5%** (`>12m`, mean ratio `9.52×`).
- **Single-View Anchors (2v):** **29.0%** (frustum) / **46.6%** (occlusion-aware) for VolSplat 2v; **31.7% / 46.0%** for DepthSplat 2v.

### 4.4 Task 1.5 Premise Test Redo on Octree-GS (Classic Dilation Pareto Curves, 4 Mip-NeRF 360 Scenes)

- At matched Gaussian counts on any fixed scale, `footprint_d` ties `distance` to **+0.00 dB / 0.0000 LPIPS**.
- With **one global parameter `k`** across scales (`1/4×..2×`), footprint beats distance by **+0.38 to +0.44 dB** (`700k–850k` GS).
- Across **joint focal sweep (`f = 1×, 2×, 4×` @ `0.5×`)**, one global `k` **strictly dominates** distance on both PSNR (**+0.54 to +1.21 dB**) and LPIPS (**−0.0055 to −0.0242**) at every matched Gaussian budget (`250k–550k`).
- **Verdict:** **KEEP Phase 3 & Phase 4.** Gate 2 will be decided cleanly in Task 4.5 on our own octree.

---

## 5. Phase 2 Complete Results & Audited Verification (`reports/phase2.md`)

All 5 Phase 2 variants were fine-tuned from `volsplat-re10k-256x256.ckpt` for **30,000 steps** (`4v` ctx × `4v` tgt, `256×256`, AdamW `1e-4 → 1e-5` cosine, 1K warmup, LPIPS `w=0.05` on 2 views, `eps2d=0.1` for all `mip2d` runs, `0` NaN skips).

### 5.1 RE10K Five-Scale Table (50 scenes, 6v, `393,165` Gaussians at every scale)

| Method | Train Scales | Filter (`eps2d`) | 1/4× PSNR / SSIM / LPIPS | 1/2× PSNR / SSIM / LPIPS | 1× PSNR / SSIM / LPIPS | 2× PSNR / SSIM / LPIPS | 4× PSNR / SSIM / LPIPS | 1/4× → 1× FPS |
|---|---|---|---|---|---|---|---|---|
| **VolSplat baseline (6v)** | `1×` | `dilation (0.3)` | 22.13 / 0.7595 / 0.1405 | 26.68 / 0.8905 / 0.0807 | **31.16 / 0.9404 / 0.0737** | 21.04 / 0.7689 / 0.3708 | 15.13 / 0.6251 / 0.5479 | 96.9 → 238.6 |
| **Supersample+Downsample** | — | `dilation (0.3)` | **33.86 / 0.9715 / 0.0197** | **32.27 / 0.9511 / 0.0377** | 31.16 / 0.9404 / 0.0737 | — | — | 238.6 (`16×` px) |
| *2.1 v1 (archived `3v, 0.3`)* | `1×` | `mip (0.3)` | 29.04 / 0.9413 / 0.0460 | 29.73 / 0.9339 / 0.0569 | 30.34 / 0.9288 / 0.0810 | 29.32 / 0.9123 / 0.1605 | 28.55 / 0.9014 / 0.2581 | 235.7 → 636.3 |
| **2.1 `p2_1_mip2d`** | `1×` | `mip (0.1)` | 30.45 / 0.9560 / 0.0296 | 30.78 / 0.9428 / 0.0435 | 30.37 / 0.9275 / 0.0791 | **30.18** / 0.9266 / 0.1312 | **30.09** / 0.9368 / 0.1676 | 90.5 → 387.3 |
| **2.2 `p2_2_bandlimit3d`** | `1×` | `dilation (0.3)`+3D | 21.96 / 0.7583 / 0.1412 | 26.03 / 0.8835 / 0.0847 | 30.30 / 0.9306 / 0.0763 | 23.98 / 0.8581 / 0.3077 | 18.33 / 0.6745 / 0.5056 | 80.0 → 237.8 |
| **2.3a `p2_3a_both_no_obal`** | `1×` | `mip (0.1)`+3D | 30.64 / 0.9579 / 0.0286 | 30.90 / 0.9445 / 0.0426 | **30.41** / 0.9289 / 0.0782 | 30.12 / 0.9261 / 0.1391 | 30.00 / 0.9337 / 0.1927 | **164.4 → 684.1** |
| **2.3b `p2_3b_both_obal`** | `1×` | `mip (0.1)`+3D+opbal | 30.37 / 0.9561 / 0.0295 | 30.60 / 0.9423 / 0.0439 | 30.20 / 0.9271 / 0.0798 | 30.09 / **0.9278 / 0.1263** | 30.04 / **0.9403 / 0.1508** | 144.5 → 612.6 |
| **2.5 `p2_5_strong_baseline_ms`** | `1/4×,1/2×,1×` | `mip (0.1)`+3D | **31.19 / 0.9615 / 0.0262** | **31.06 / 0.9455 / 0.0419** | 30.31 / 0.9279 / 0.0792 | 29.94 / 0.9234 / 0.1490 | 29.79 / 0.9291 / 0.2139 | 156.2 → 649.5 |

### 5.2 Zero-Shot DL3DV Five-Scale Table (30 scenes, 6v, `393,213` Gaussians; `2×` = REAL `512×512` HR GT)

| Method | 1/4× PSNR / SSIM / LPIPS | 1/2× PSNR / SSIM / LPIPS | 1× PSNR / SSIM / LPIPS | 2× (real HR) PSNR / SSIM / LPIPS | 4× PSNR / SSIM / LPIPS | 1/4× → 1× FPS |
|---|---|---|---|---|---|---|
| **VolSplat baseline (6v)** | 17.95 / 0.4944 / 0.3404 | 19.38 / 0.5852 / 0.3483 | 20.24 / **0.6382** / 0.3807 | 18.28 / 0.5623 / 0.5272 | 16.40 / 0.5679 / 0.5689 | 99.0 → 178.7 |
| **Supersample+Downsample** | **22.04 / 0.7512 / 0.2000** | **20.94 / 0.6798 / 0.2878** | 20.24 / 0.6382 / 0.3807 | — | — | 237.9 (`16×` px) |
| **2.1 `p2_1_mip2d`** | 21.53 / 0.7385 / 0.2074 | 20.76 / 0.6764 / 0.2918 | 20.20 / 0.6352 / 0.3857 | 19.44 / 0.6051 / 0.4859 | 20.23 / 0.7459 / 0.4563 | 96.0 → 496.4 |
| **2.2 `p2_2_bandlimit3d`** | 18.16 / 0.5178 / 0.3263 | 19.58 / 0.6043 / 0.3347 | 20.24 / 0.6374 / **0.3745** | 18.48 / 0.5872 / 0.5048 | 17.45 / 0.6455 / 0.5336 | 69.5 → 197.1 |
| **2.3a `p2_3a_both_no_obal`** | 21.55 / 0.7396 / **0.2060** | 20.80 / **0.6786 / 0.2891** | 20.25 / 0.6379 / 0.3823 | 19.48 / **0.6061 / 0.4852** | **20.27** / 0.7432 / 0.4612 | **125.1 → 581.2** |
| **2.3b `p2_3b_both_obal`** | 21.46 / 0.7371 / 0.2090 | 20.63 / 0.6698 / 0.3012 | 20.05 / 0.6241 / 0.4006 | 19.33 / 0.5980 / 0.4899 | 20.10 / **0.7486 / 0.4452** | 109.1 → 492.3 |
| **2.5 `p2_5_strong_baseline_ms`** | **21.66 / 0.7408** / 0.2062 | **20.85 / 0.6786** / 0.2912 | **20.27** / 0.6366 / 0.3877 | **19.49** / 0.6033 / 0.4929 | **20.27** / 0.7376 / 0.4715 | 110.7 → 492.7 |

### 5.3 Phase 2 Training Cost & Audit Verification (100% Passed)

| Run | Hours | s/step | Peak Alloc / Res (GB) | Train `psnr_1x` (10k→30k) | NaNs |
|---|---:|---:|---:|---|---:|
| `p2_1_mip2d` | 11.00 | 1.320 | 6.46 / 13.68 | 31.65 → 32.05 dB | 0 |
| `p2_2_bandlimit3d` | 13.84 | 1.661 | 6.44 / 13.64 | 32.22 → 32.40 dB | 0 |
| `p2_3a_both_no_obal` | 11.25 | 1.350 | 6.46 / 13.67 | 31.81 → 32.14 dB | 0 |
| `p2_3b_both_obal` | 11.97 | 1.436 | 6.46 / 13.73 | 31.44 → 31.90 dB | 0 |
| `p2_5_strong_baseline_ms` | 17.11 | 2.053 | 6.46 / 13.66 | 31.71 → 32.00 dB | 0 |

- **Audit passed:** `15 / 15` unit tests (`python -m pytest tests/test_eval_harness.py tests/test_phase2_filters.py`), `0 / 806` non-finite weights, all **743** frozen 2D tensors bitwise identical (`0.00e+00`) to VolSplat pretrained, all 5 runs diverged (`L2 = 54.4–133.6` on the 54 trainable 3D tensors), identical eval scene ordering (`50` RE10K + `30` DL3DV), `0` train/test scene overlap, and all 10 visual grids inspected clean.

### 5.4 Scientific Verdicts from Phase 2

1. **Gate 1 Row 2 Triggered:** `p2_1_mip2d` alone recovers **92% / 93%** of the RE10K `1/4× / 4×` drop (`+8.32 / +14.96 dB`). Therefore, **the paper must lead with Nyquist-gated voxel hierarchy + footprint-driven LOD efficiency (Phases 3–4)** rather than flat anti-aliasing alone.
2. **3D Band-Limiting Alone (`p2_2`) Is Insufficient:** Improves zoom-in (`+2.94 / +3.20 dB` at `2×/4×` RE10K) but leaves `1/4×` dilation blow-up untouched (`21.96 dB`).
3. **Best Single-Scale `1×` Model (`p2_3a_both_no_obal`):** Beats `2.1` at `1/4×–1×` RE10K and at **all 5 scales** on DL3DV (`20.25 dB` @ `1×`), eliminates `4×` DL3DV edge pinholes, and nearly **doubles `1/4×` render FPS** (`90.5 → 164.4 FPS`) by preventing degenerate needle splats.
4. **Voxel Lattice Removes Need for Opacity Balancing (`p2_3b` vs `p2_3a`):** AA-Splat's opacity clamp (`0.6`) + 3D det norm **hurts PSNR at every scale** (`−0.21..−0.30 dB` RE10K, `−0.09..−0.20 dB` DL3DV), only improving `4×` LPIPS (`0.1508` vs `0.1927`).
5. **Two Clear Remaining Gaps Even vs. Strong Baseline (`p2_5_strong_baseline_ms`):**
   - **Zoom-out quality gap:** Still **`−2.67 dB` behind Supersample+Downsample at `1/4×` RE10K** (`31.19` vs `33.86 dB`) and `−1.21 dB` at `1/2×`.
   - **Zoom-out compute bottleneck:** Still renders **all `393,165` Gaussians at every scale**, causing a **4.2×–4.5× FPS drop at `1/4×`** (`649.5 → 156.2 FPS` RE10K; `492.7 → 110.7 FPS` DL3DV).

---

## 6. Known Caveats & Practical Gotchas for the Next Agent

1. **RE10K 6v `1×` Offset (`30.30–30.41` vs `31.16 dB`, `−0.75 dB`):** Uniform across *all* five `4v`-trained runs (including dilation-only `p2_2` at `30.30 dB`). Root cause: `4v` (`262k` GS) training shifts `MinkowskiBatchNorm` running stats inside `spare_unet` relative to `6v` (`393k` GS) eval (`p2_3a` beats `p2_2` by `+0.11 dB` at matched `4v` training, and beats VolSplat on 6v DL3DV `1×`). If needed in Phase 3, a brief no-grad BN recalibration pass on `6v` or freezing BN running stats can close the `4v→6v` offset without breaking 12 GB VRAM.
2. **Eval `--eps2d` Auto-Inheritance:** `eval/multiscale.py` defaults `--eps2d` to `None` and automatically reads `filter_spec["eps2d"]` from Phase 2+ checkpoints (`0.1` for mip runs, `0.3` for dilation). Do not hardcode `0.3` when evaluating `mip2d` checkpoints.
3. **PowerShell vs WSL Commands:** The workspace shell on Windows is PowerShell 5.1 (does not support `&&`; use `;` or run inside `wsl -d Ubuntu-22.04 -- bash -lc '...'`).

---

## 7. Next Phase Entry Point: Phase 3 (Nyquist-Bounded 3-Level Octree)

Per `Plan_3_Full_build_plan_VolSplat_RE10K_checkpoint_only.md` (§ Phase 3):
- **Init checkpoint:** `outputs/p2_3a_both_no_obal/ckpt_step_030000.pt` (`mip2d`, `eps2d=0.1`, 3D band-limit, no opacity balancing).
- **Tasks to implement & run:**
  - **3.1 Octree build:** Level 0 at VolSplat's default voxel size; levels 1 & 2 halve voxel size sharing origin; sparse-conv U-Net shared across levels with level embedding (note Task 0.8 already mapped VolSplat ↔ VoLoDSplat's 3-level structure).
  - **3.2 Nyquist-gated subdivision rule:** Subdivide level-\(l\) voxel only if (a) learned complexity score > threshold AND (b) child voxel size \(> k \cdot d / f_{\text{best}}\) (`k = 1`, sweep `k ∈ {0.5, 1, 2}`); supervise complexity score directly (e.g., coarse-vs-fine region error).
  - **3.3 Gaussians per level:** 1 Gaussian per occupied voxel per level; per-level scale floor \(= \max(\sigma_s / \hat{\nu}, c \cdot \text{voxel\_size})\); log \(c\).
  - **3.4 Training:** Render all levels at `1×` (VolSplat loss), ~60K steps on the 12 GB recipe.
  - **3.5 Matched-Gaussian Ablation (~30K steps/row):** (i) learned score only (OctreeSplat-style), (ii) sampling rate only, (iii) Nyquist-gated combination.
- **Phase 3 Acceptance:** `1×` PSNR ≥ VolSplat (at matched view/BN protocol), peak training VRAM ≤ 11 GB, Gaussian count reported per level.
- **Phase 4 Target (after Phase 3):** Footprint-based LOD selection + soft level blending + parent consistency (`≤ 30%` Gaussians at `1/4×`, beat Phase 2 strong baseline `p2_5` at `1/4×` & `1/2×`, decide **Gate 2** in Task 4.5).
