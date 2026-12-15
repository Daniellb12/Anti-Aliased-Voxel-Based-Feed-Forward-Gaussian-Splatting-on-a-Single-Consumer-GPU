# Baseline Brief — Multi-Scale Comparison Tables (VolSplat-only deliverable)

Evaluate every method VoLoDSplat compared against at **all five scales** (`1/4x..4x`) under our official protocol. VoLoDSplat's published tables are 1x-only; we quote those 1x numbers as **"reported"** until we retrain it.

## Ground rules
- Clone into `third_party/<name>` at a pinned commit (`third_party/PINNED_COMMITS.txt`). **Never edit `third_party` in place**; adapters live in `eval/baselines/<name>.py` (and `scripts/eval_baseline_ff.py`). Apply eval-only diffs from `third_party/patches/` after clone.
- Separate conda env per repo if deps clash.

## Eval patches (`third_party/patches/` — include in submission)

| Patch | Reason |
|-------|--------|
| `pixelsplat_eval.patch` | Add `dataset.test_chunk_interval` (ACID/RE10K chunk stride) and widen `IndexEntry.context` to `tuple[int, ...]` so official 6-view indices load. |
| `hisplat_eval.patch` | Honor Hydra `view_sampler.index_path` + `num_context_views` (stock code hardcodes relative 2-view assets). |
- **Same 709 RE10K scene keys + 6-view context/target split** as our official eval (`third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json`). Do **not** use each repo's default index.
- Preferred path: export Gaussians → render with `eval/multiscale.py` (shared GT resampling: area zoom-out, bicubic HRRC zoom-in on RE10K). Match shipped renderer: classic 3DGS + 0.3-px dilation for pixelSplat/MVSplat/DepthSplat/HiSplat; check AnySplat's decoder. Also report **"test-time 2D mip, no retraining"** rows for VolSplat and DepthSplat.
- Output: `reports/baselines/<method>_<dataset>_<views>v.json` in the `multiscale.py` schema (PSNR/SSIM/LPIPS per scale, GS count, view count, ckpt path + sha256, commit).
- Confirm each download link before fetching. If a checkpoint is missing, **stop and report**.

## Checkpoint link status (verified 2026-12-11)
| Method | Link | Status |
|---|---|---|
| DepthSplat 6v | local `checkpoints/depthsplat-re10k-baseline-256x256.ckpt` (= HF `lhmd/VolSplat/...`) | **OK (local)** |
| pixelSplat 6v | `https://huggingface.co/lhmd/VolSplat/resolve/main/pixelsplat-re10k-baseline-256x256.ckpt` | **OK (HTTP 302)** |
| MVSplat 6v | `https://huggingface.co/lhmd/VolSplat/resolve/main/mvsplat-re10k-baseline-256x256.ckpt` | **OK (HTTP 302)** |
| AnySplat | `https://huggingface.co/lhjiang/anysplat` | **OK (HTTP 200)** |
| HiSplat RE10K/ACID | [Google Drive folder](https://drive.google.com/drive/folders/1U6GGbvk-oCMq-HTXxuIJf1q7PaRKiWdB?usp=sharing) / [Baidu](https://pan.baidu.com/s/1QpffUcBW-G8yvqwAHF5vLg?pwd=9h4j) (`hisplat_re10k.ckpt`, `hisplat_acid.ckpt`) | **needs manual download** |
| Optional: TranSplat / GGN | same HF repo | defer unless install is clean |

## Data
| Dataset | Path | Status |
|---|---|---|
| RE10K | `/mnt/c/Users/Daniel/740_Test_Piece/re10k` | **OK** |
| DL3DV | `/mnt/c/Users/Daniel/740_Test_Piece/dl3dv` | **OK** |
| ACID | `/mnt/c/Users/Daniel/740_Test_Piece/acid` | **Test split OK** (`scripts/run_download_acid_test.sh`, `lhmd/acid_torch`, `test_chunk_interval=10`, ~3.4 GB); train split still not needed for zero-shot table |

## Pinned commits
See `third_party/PINNED_COMMITS.txt`. Newly cloned: `pixelsplat`, `mvsplat`, `hisplat`.

## Order (inference between training jobs)
1. DepthSplat full 709 RE10K (`--screen_filter both`; **dilation = main row**, mip = test-time filter) + ACID ~189 scenes (`scripts/acid_protocol.py`)
2. After p2_0, **before seeds**: `scripts/run_baselines_ff.sh` (MVSplat → pixelSplat → HiSplat → AnySplat; 5-scene smoke then official 709 6v/4v + ACID; failures skip that method only)
3. Per-scene 14-scene subset (Mip-Splatting + Octree-GS + paired ours/VolSplat)

## Tables
1. **RE10K 6v**: all methods × 5 scales + mean over scales (per-scene rows marked `*`, 14 scenes)
2. **ACID zero-shot**: feed-forward methods × 5 scales (blocked until ACID torch lands)
3. **DL3DV real HR zoom-in**: ours, VolSplat, DepthSplat

VoLoDSplat: quote reported 1x only, marked `"reported"`, until retrained.
