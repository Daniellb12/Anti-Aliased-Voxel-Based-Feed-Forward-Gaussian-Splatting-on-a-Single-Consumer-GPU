# Anti-Aliased Voxel-Based Feed-Forward Gaussian Splatting on a Single Consumer GPU

Feed-forward 3D Gaussian prediction with **scale-aware** evaluation at five output resolutions (`1/4x … 4x`) on the official RE10K index (709 scenes), plus ACID / DL3DV where noted.

## Fig. 3 — Multi-scale comparisons on RE10K

Each scene uses six input views. Rows show ground truth (GT), VolSplat, and our `flat_IN` model. Columns show the output scale from ¼× to 4×. Select a panel to inspect it at full resolution.

<table>
  <tr>
    <th>Scene A · Stairs</th>
    <th>Scene B · Attic</th>
  </tr>
  <tr>
    <td><a href="reports/figures/fig3/scene_a.png"><img src="reports/figures/fig3/scene_a.png" alt="Scene A: stair railing, comparing GT, VolSplat and Ours at five scales"></a></td>
    <td><a href="reports/figures/fig3/scene_b.png"><img src="reports/figures/fig3/scene_b.png" alt="Scene B: attic, comparing GT, VolSplat and Ours at five scales"></a></td>
  </tr>
  <tr>
    <th>Scene C · Bedroom</th>
    <th>Scene D · Bathroom</th>
  </tr>
  <tr>
    <td><a href="reports/figures/fig3/scene_c.png"><img src="reports/figures/fig3/scene_c.png" alt="Scene C: bedroom, comparing GT, VolSplat and Ours at five scales"></a></td>
    <td><a href="reports/figures/fig3/scene_d.png"><img src="reports/figures/fig3/scene_d.png" alt="Scene D: bathroom, comparing GT, VolSplat and Ours at five scales"></a></td>
  </tr>
</table>

[Scenes A and B (report PDF)](reports/figures/fig_zoom_sweep_2scene.pdf) · [All four scenes with RE10K IDs (appendix)](reports/phase3/fig_zoom_sweep_4scene.png)

## Hardware recipe

| Item | Value |
|------|--------|
| GPU | NVIDIA RTX 3080 Ti 12 GB |
| OS | Windows 10 + WSL2 Ubuntu 22.04 |
| Env | conda `scale-splat` (PyTorch 2.4+cu121 + gsplat + MinkowskiEngine) |
| Allocator | default CUDA allocator (**do not** set `expandable_segments:True` on this WSL setup) |
| Data | RE10K torch under `/mnt/c/Users/Daniel/740_Test_Piece/re10k`; ACID test under `…/acid` (`test_chunk_interval` via `scripts/acid_protocol.py`, **N=173** matched to DepthSplat) |

```bash
source ~/miniconda/etc/profile.d/conda.sh && conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF
```

## Module map

| Path | Role |
|------|------|
| `ssplat/filters/` | 2D mip + 3D band-limit adapters for VolSplat fine-tunes |
| `ssplat/hierarchy/` | Octree / native-anchored LOD (`lod.py`, `octree.py`, adapters) |
| `scripts/train_phase2.py` | Phase-2 filter fine-tunes (`p2_*`) |
| `scripts/train_phase3.py` | Flat IN / octree / pilots (`p3_*`) |
| `scripts/eval_phase3_octree.py` | Phase-3 multi-scale eval (RE10K / DL3DV / ACID) |
| `eval/multiscale.py` | Unified harness (VolSplat / DepthSplat + supersample) |
| `scripts/eval_baseline_ff.py` | MVSplat / pixelSplat / HiSplat → Gaussians → harness |
| `scripts/build_report_tables.py` | All report tables (Markdown + LaTeX) + provenance |
| `scripts/plot_report_figures.py` | Report figures (PNG+PDF) |
| `scripts/plot_zoom_sweep_4scene.py` / `relayout_zoom_sweep.py` | Qualitative zoom grid (GPU render / CPU relayout) |
| `scripts/check_acid_scene_ids.py` | Assert ACID JSONs match VolSplat’s scene ID list |
| `scripts/make_submission_zip.sh` | Build grading zip (honors `reports/SUBMISSION_EXCLUDE.txt`) |
| `eval/baselines/` | Per-method adapters (do not edit `third_party/` in place) |

## Reproduce tables & figures (one command each)

```bash
# Tables → reports/tables/*.md *.tex + PROVENANCE.md
python -u scripts/build_report_tables.py

# Figures → reports/figures/fig_*.png +.pdf
python -u scripts/plot_report_figures.py

# Zoom grids (CPU relayout from cached raw tiles; no GPU)
python -u scripts/relayout_zoom_sweep.py
# → reports/figures/fig3/scene_{a,b,c,d}.png (README)
# → reports/phase3/fig_zoom_sweep_4scene.png (appendix)
# → reports/phase3/fig_zoom_sweep_2scene.pdf + reports/figures/fig_zoom_sweep_2scene.pdf (body)

# ACID scene-ID audit
python -u scripts/check_acid_scene_ids.py
```

| Artifact | Script | Primary JSON inputs |
|----------|--------|---------------------|
| `main_re10k_official` | `build_report_tables.py` | `reports/phase2/official_re10k_{6,4}v_*.json`, `reports/phase3/official_re10k_*`, `reports/baselines/official_re10k_6v_{depthsplat,mvsplat,hisplat}.json` |
| `crossover_1x_4v6v` | same | VolSplat + flat_IN official 4v/6v |
| `param_voxel_pilots` / `param_pyramid_2c` | same | `reports/phase3/re10k50_*`, 2c soft/hard/native |
| `acid_6v_n173` | same | `official_acid_6v_*` (VolSplat, flat_IN, 1x-only, DepthSplat, MVSplat, HiSplat) |
| `dl3dv_6v` | same | `control_volsplat_dl3dv_6v.json`, `dl3dv_6v_p3_5_ctrl_flat_in*.json` |
| `fig_psnr_vs_scale_official` | `plot_report_figures.py` | VolSplat, DepthSplat, MVSplat, HiSplat, flat_IN, 1x-only (6v panel) |
| `fig_psnr_vs_scale_6v_ablations` | same | VolSplat + p2_1/3a/5 + Ours |
| `fig_crossover_1x_4v_vs_6v` | same | VolSplat + flat_IN 4v/6v |
| `fig_param_studies` | same | voxel + pyramid pilot JSONs |
| Zoom 4-scene / 2-scene | `relayout_zoom_sweep.py` | tiles from `fig_zoom_sweep_4scene_raw.png` |

**Renderer rule:** score with the trained renderer (dilation: VolSplat, p2_2, FF baselines; mip: p2_1/3a/3b/5, flat_IN, 1x-only). DepthSplat’s mip pass is the sole test-time-filter example (~10–12 dB).

**Not evaluated (deadline):** pixelSplat (6-view ~88 s/scene on 12 GB); AnySplat (needs pose alignment); p2_0 10K control; baseline 4v rows for FF methods.

## Tests

```bash
PYTHONPATH=. python -m pytest tests/ -q --tb=line | tee reports/pytest_results.txt
```

Latest recorded results: `reports/pytest_results.txt`.

## Submission hygiene

Exclude list: [`reports/SUBMISSION_EXCLUDE.txt`](reports/SUBMISSION_EXCLUDE.txt).

```bash
bash scripts/make_submission_zip.sh   # → reports/scale-splat_submission.zip
```

**Include:** `configs/`, `ssplat/`, `eval/`, `scripts/` (report + train/eval), `tests/`, finished `reports/{phase1,phase2,phase3,figures,tables,baselines}/*`, `third_party/PINNED_COMMITS.txt`, `third_party/patches/`, this README.

**Exclude:** `outputs/**`, `*_aborted*`, smoke JSONs, `*.invalid_mip.json`, checkpoints, full `third_party/*` clones (pins + patches only).

## Pinned third_party commits

See [`third_party/PINNED_COMMITS.txt`](third_party/PINNED_COMMITS.txt). Never edit vendored trees in place; adapters live under `eval/baselines/`. Apply eval-only patches from [`third_party/patches/`](third_party/patches/) after clone:

| Patch | Reason |
|-------|--------|
| `pixelsplat_eval.patch` | Adds `test_chunk_interval` and widens `IndexEntry.context` for official 6-view indices. |
| `hisplat_eval.patch` | Uses Hydra absolute eval index + requested context count instead of hardcoded 2-view relative assets. |

## Qualitative grids (report picks)

| Figure | File | Why |
|------|------|-----|
| Q1 — aliasing problem | `reports/phase1/grid_indoor_re10k_volsplat.png` | Indoor RE10K; dilation fails at zoom-out / zoom-in |
| Q2 — scale-aware recovery | `reports/phase2/grid_p2_3a_both_no_obal_re10k.png` | Same scene family after mip+3D (`p2_3a`); clean across 1/4x…4x |
| Zoom body | `reports/figures/fig_zoom_sweep_2scene.pdf` | stairs + attic; GT / VolSplat / Ours |
| Zoom appendix | `reports/phase3/fig_zoom_sweep_4scene.png` | four scenes |

Copies: `reports/figures/qual_indoor_volsplat_aliasing.png`, `reports/figures/qual_p2_3a_recovery.png`.

## Monday deadline skips

| Item | Reason |
|------|--------|
| pixelSplat full 709 | ~88 s/scene on 12 GB (~17 h) |
| AnySplat | Pose-free camera alignment not wired |
| Seed 222234 | Cancelled |
| 14-scene Mip-Splatting / Octree-GS | Dropped |
| p2_0 10K-step control | Cut for baseline finish |
| FF baseline official 4v | 6v + ACID only |
