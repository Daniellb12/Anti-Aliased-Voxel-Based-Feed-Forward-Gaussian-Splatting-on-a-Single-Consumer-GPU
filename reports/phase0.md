# Phase 0 Report: Setup, Reproduction, Harness & 12 GB Profiling

**Date:** December 2, 2026
**Commit:** `1cff7367da04ea2ce46e2cff6304b66ea579e002`
**Configs:** `configs/p0_volsplat_re10k_1x.yaml`, `environment.yml`
**Hardware:** 1× NVIDIA GeForce RTX 3080 Ti (12 GB VRAM), WSL2 `Ubuntu-22.04` (CUDA 12.1.105, PyTorch 2.4.0+cu121)

---

## 1. What Was Done

- **0.1 Environment (`environment.yml`, `scripts/setup_env_wsl.sh`):** Created conda environment `scale-splat` in WSL2 `Ubuntu-22.04` (`~/miniconda/envs/scale-splat`) with Python 3.10.22, CUDA 12.1.105, PyTorch 2.4.0+cu121, xformers 0.0.27.post2, `diff-gaussian-rasterization-modified`, `gsplat 1.5.3+pt24cu121`, and `MinkowskiEngine 0.5.4` compiled natively for `sm_86` (RTX 3080 Ti) with OpenBLAS. All smoke tests pass.
- **0.2 Codebases (`reports/0.2_codebases.md`, `third_party/PINNED_COMMITS.txt`):** Scaffolded `scale-splat/` and cloned all 8 upstream repos into `third_party/` at pinned commits (`volsplat`, `volodsplat`, `depthsplat`, `anysplat`, `pavesplat`, `mip-splatting`, `octree-gs`, `sa-gs`). Re-audited AA-Splat, AnchorSplat, RoSplat, OctreeSplat, and VoLoDSplat (no new public code or weights released as of Dec 2, 2026).
- **0.3 Data (`scripts/download_data.py`, `eval/splits/`):** Created dataset directories `C:\Users\Daniel\740_Test_Piece\{re10k,acid,dl3dv,scannetpp}`. Frozen VolSplat evaluation split indices in `eval/splits/{re10k_eval_6v,acid_eval_6v,scannet_eval}.json`. Downloaded the exact 55 RE10K test chunks matching VolSplat's `test_chunk_interval=10` protocol (`5.49 GB`) plus 2 RE10K train chunks (`0.20 GB`) into `C:\Users\Daniel\740_Test_Piece\re10k`. Inspected HuggingFace sizes for full RE10K (`53.73 GB` test / `481.62 GB` train) and ACID (`33.45 GB` test / `109.76 GB` train).
- **0.4 Reproduce VolSplat 1× (`scripts/run_p0_repro.sh`):** Ran official upstream VolSplat on all 709 RE10K test scenes (6 context views, 8 target views, `volsplat-re10k-256x256.ckpt`).
  - **Result:** PSNR **31.23 dB** (Paper Table 1: **31.30 dB**, Δ = **-0.07 dB**, within 0.30 dB acceptance), SSIM **0.9401** (paper 0.941), LPIPS **0.0747** (paper 0.075), avg Gaussians **393,176** (paper 393,175), peak reserved VRAM **8.16 GB**.
- **0.5 & 0.6 Multi-scale Harness & Tests (`eval/multiscale.py`, `eval/metrics.py`, `tests/test_eval_harness.py`):** Implemented the unified multi-scale harness supporting `1/4x..4x`, focal-length sweeps, `--screen_filter {dilation,mip}`, `--lod {all,distance,distance_tuned,footprint}`, area-downsampled zoom-out GT, real HR / bicubic HRRC zoom-in GT, Gaussian count, peak VRAM, and render FPS.
  - All **6/6 pytest unit tests pass**, including constant-color invariance across all 5 scales for both `dilation` and `mip`.
  - **1× Parity Check (50 matched RE10K scenes):** Upstream Task 0.4 mean 1× PSNR = **31.1466 dB** vs. `eval/multiscale.py` = **31.1571 dB** (Δ = **+0.0105 dB**, mean abs SSIM diff `0.00025`, LPIPS diff `0.00027`).
- **0.7 12 GB Recipe Profiling (`scripts/profile_12gb.py`, `reports/0.7_profile.json`):** Profiled 6/8-view inference and all 12 training combinations (`ctx ∈ {2,3,4} × tgt ∈ {2,4} × recompute ∈ {False,True}`). **Gate 3 PASS.**
- **0.8 VoLoDSplat Dry Run (`scripts/dryrun_volodsplat.py`, `reports/0.8_volodsplat_dryrun.md`):** Verified loading `volsplat-re10k-256x256.ckpt` into VoLoDSplat configured with DA2 ViT-B (`in_channels=164`, `max_levels=3`) using `strict=False`. After `spare_unet.` → `spare_net.unet.` key remapping, **99.24%** of parameters transfer cleanly (**137.99M / 139.05M**, 0 shape mismatches); only `MinkowskiInstanceNorm` affine weights, `FlashWindowAttention`, and `level_embedding` are missing.

---

## 2. Multi-Scale Results Table (VolSplat `dilation`, 50 RE10K Scenes, 6 Context Views)

*1× full 709-scene reproduction (Task 0.4): PSNR 31.23 dB, SSIM 0.9401, LPIPS 0.0747, 393,176 Gaussians.*
*Zoom-out (1/4×, 1/2×) evaluated vs. area-downsampled GT; Zoom-in (2×, 4×) evaluated vs. HRRC bicubic GT on RE10K.*

| Metric | 1/4× | 1/2× | 1× | 2× | 4× |
|---|---:|---:|---:|---:|---:|
| **PSNR (dB)** | 22.13 | 26.68 | 31.16 | 21.04 | 15.13 |
| **SSIM** | 0.7595 | 0.8905 | 0.9337 | 0.8005 | 0.5869 |
| **LPIPS** | 0.1405 | 0.0807 | 0.0737 | 0.3708 | 0.5479 |
| **Gaussians** | 393,165 | 393,165 | 393,165 | 393,165 | 393,165 |
| **Peak VRAM (MB, render)** | 861.9 | 865.4 | 882.1 | 929.1 | 1115.1 |
| **Render FPS** | 98.8 | 195.6 | 266.3 | 266.2 | 223.3 |

---

## 3. Five-Scale Render Grid (Fixed Scene `5aca87f95a9412c6`)

![VolSplat 5-scale grid](phase0_grid.png)

*(Top row: GT at 1/4× area, 1/2× area, 1× native, 2× HRRC bicubic, 4× HRRC bicubic. Bottom row: VolSplat rendered with `--screen_filter dilation`. Notice severe zoom-out over-dilation blur at 1/4× and needle/hole artifacts at 4×.)*

---

## 4. Peak VRAM & Seconds/Step (Task 0.7 — Gate 3)

### Inference (fp32, 8 target views)

| Input Views | OOM? | Peak Allocated (GB) | Peak Reserved (GB) | Total Sec/Scene | Gaussians |
|---:|:---:|---:|---:|---:|---:|
| 6 | No | 7.091 | 7.971 | 1.004 | 392,632 |
| 8 | No | 9.319 | 10.479 | 1.346 | 523,357 |

**Finding:** 8-view evaluation **fits on the 12 GB RTX 3080 Ti** (9.32 GB alloc / 10.48 GB reserved), confirming 8-view evaluation is feasible in Phases 5 and 6.

### Training (12 GB Recipe: batch 1, frozen 2D encoders in bf16, fp32 sparse U-Net, 17.41M trainable params, LPIPS on 2 target views)

| Input Views | Target Views | Recompute | Peak Alloc (GB) | Peak Reserved (GB) | Sec / Step | Steps / Day | Gaussians |
|---:|---:|:---:|---:|---:|---:|---:|---:|
| 2 | 2 | No | 4.445 | 5.951 | 0.421 | 205,352 | 130,886 |
| 2 | 2 | Yes | 3.820 | 4.992 | 0.448 | 192,903 | 130,886 |
| 2 | 4 | No | 4.534 | 5.598 | 0.368 | 234,866 | 130,886 |
| 2 | 4 | Yes | 3.909 | 5.129 | 0.431 | 200,310 | 130,886 |
| 3 | 2 | No | 5.994 | 9.641 | 0.529 | 163,251 | 196,537 |
| 3 | 2 | Yes | 5.206 | 8.982 | 0.573 | 150,900 | 196,537 |
| 3 | 4 | No | 6.118 | 9.754 | 0.482 | 179,120 | 196,537 |
| **3** | **4** | **Yes** | **5.223** | **8.982** | **0.577** | **149,708** | **196,537** |
| 4 | 2 | No | 7.136 | 11.758 | 1.643 | 52,585 | 261,724 |
| 4 | 2 | Yes | 6.530 | 11.285 | 1.330 | 64,973 | 261,724 |
| 4 | 4 | No | 7.184 | 11.902 | 1.763 | 49,019 | 261,724 |
| 4 | 4 | Yes | 6.542 | 11.285 | 1.379 | 62,652 | 261,724 |

- **Gate 3 Verdict: PASS.**
- **Selected 12 GB Recipe Setting:** **`3 input views × 4 target views` with activation recomputation (`recompute=True`)** → `5.22 GB` allocated / `8.98 GB` reserved (strictly <11 GB both allocated and reserved, avoiding WDDM paging seen at 4 views where reserved exceeds 11.2 GB and latency jumps 2.4×), running at **0.577 s/step (~150K steps/day)**. For Phase 2 single-level fine-tunes, `recompute=False` (`9.75 GB` reserved, `0.482 s/step`) is also safely under 11 GB.

### Updated GPU-Time Estimates (Replacing Plan 3's 2–4 s/step Assumption with Measured 0.58 s/step; 1.0–1.5× Overhead Allowed for Phase 3–5 Octree/Refiner)

| Phase | Planned Steps | Old Estimate (2–4 s/step) | Updated Estimate (Measured) |
|---|---|---:|---:|
| Phase 2 (4 fine-tunes) | 4 × 30K = 120K | 3–6 days | **~0.8–1.0 days** (~4.8 hrs/variant) |
| Phase 3 (Octree + 2 ablations) | 60K + 2 × 30K = 120K | 4–7 days | **~1.2–2.0 days** (allowing 1.5–2× octree cost) |
| Phase 4 (LOD + 30K consistency) | 30K + evals | 2–3 days | **~0.5–1.0 days** |
| Phase 5 (2 refiner runs) | 2 × 40K = 80K | 2–4 days | **~0.8–1.5 days** |
| Phase 6 (Full eval + 2 seeds; +6.6) | evals + 2 × 40K (+50K) | 3–4 days (+2–6) | **~1.5–2.5 days** (+0.8–1.5 with 6.6) |
| **Total (Phases 1–6)** | | **17–27 days** | **~6–10 days (~7–12 with 6.6)** |

---

## 5. Unexpected Findings & Next Steps

1. **MinkowskiEngine on Windows:** Upstream `MinkowskiEngine/setup.py` blocks native Windows. Hosting the `scale-splat` conda env in WSL2 `Ubuntu-22.04` with GPU passthrough resolved this cleanly with zero code hacks to `third_party/volsplat`.
2. **4× LPIPS VRAM spike on 12 GB:** Running batched `[8, 3, 1024, 1024]` VGG-LPIPS at 4× pushed VRAM to 11.6 GB and triggered Windows WDDM host-memory thrashing. Chunking `compute_lpips` to `batch_size=1` for images `>256×256` dropped 4× eval VRAM to `1.12 GB` and restored high throughput.
3. **WDDM reserved-memory cliff at 4 context views:** Although 4-view training only allocates `6.54 GB`, CUDA allocator fragmentation pushes reserved memory to `11.29 GB` (on top of ~1.5 GB Windows desktop VRAM), causing 2.4× slowdown. Using `3 ctx × 4 tgt` (`8.98 GB` reserved) stays completely inside physical VRAM at `0.577 s/step`.
4. **Full RE10K train disk footprint (`481.62 GB`):** Full `lhmd/re10k_torch/train` exceeds the ~291 GB free on `C:`. Before Phase 2 fine-tuning begins, we should download a ~100–150 GB subset (~1,000–1,500 train chunks, ~14K–20K scenes — plenty for 30K–60K fine-tune steps) OR point training data to an external/secondary drive if available. For Phase 1 (inference only), we only need RE10K test (already downloaded!), DL3DV eval subset, and Octree-GS Mip-NeRF 360 checkpoints.
5. **Early aliasing preview:** Even on the 50-scene Phase 0 sanity check, VolSplat loses **9.03 dB** at 1/4× and **16.03 dB** at 4× (HRRC) under default dilation — strong motivation to run Phase 1!

**Recommended Next Step:** Review this Phase 0 report and confirm go-ahead for **Phase 1 (Tasks 1.1–1.5: aliasing curves with dilation vs. mip, filter-binding rate, single-view anchor rate, visual grids, and the Octree-GS premise test)**.
