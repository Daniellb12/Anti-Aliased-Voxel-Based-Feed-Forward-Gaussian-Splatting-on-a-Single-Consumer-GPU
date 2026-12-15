# Anti-Aliased Voxel-Based Feed-Forward Gaussian Splatting on a Single Consumer GPU

Final project for CMSC740 Advanced Computer Graphics (University of Maryland, Fall 2026) by Daniel Brown.

Feed-forward 3D Gaussian splatting models are trained and tested at one image resolution. Rendered at other output scales they show dilation artifacts when zooming out and holes when zooming in. This project brings the anti-aliasing of AA-Splat (a 2D mip filter and a 3D band-limit filter) to the voxel-based model VolSplat, adds instance normalization and a cross-scale loss, and fine-tunes on one 12 GB RTX 3080 Ti. Models are evaluated at five output scales (¼×, ½×, 1×, 2×, 4×) on RealEstate10K (RE10K), ACID and DL3DV.

The method, the experiments and their limitations are described in the project report and its supplementary results PDF. This repository holds the code and every result file behind them.

## Results at a glance

RE10K, 709 test scenes, six context views, PSNR in dB:

| Model | ¼× | ½× | 1× | 2× | 4× | Mean |
|---|---|---|---|---|---|---|
| VolSplat (released) | 21.70 | 26.46 | 31.24 | 20.66 | 14.74 | 22.96 |
| Ours, 1×-only loss | 31.46 | 31.61 | 30.86 | 30.43 | 30.25 | 30.92 |
| Ours | 31.81 | 31.62 | 30.68 | 30.24 | 30.04 | 30.88 |

Zero-shot, mean PSNR over the five scales: 32.70 dB on ACID (173 scenes) against 23.68 dB for VolSplat, and 20.63 dB on DL3DV (30 scenes) against 18.45 dB.

Two caveats from the report apply to these numbers:

- At 1× our model is 0.56 dB below VolSplat. We fine-tuned with four context views because of memory, VolSplat was trained with six, and the control that would isolate this (`configs/p2_0_plain_4v.yaml`) was not run.
- In this benchmark, where one scale factor applies to the whole image, rendering at 1× and resampling is still as good or better. The supersampling and upsampling references are stored in the result files.

## Qualitative results

Each scene uses six input views. Rows show ground truth (GT), VolSplat and our final model. Columns show the output scale from ¼× to 4×. Scenes A and B are Fig. 3 of the report; scenes C and D are Fig. S3 of the supplement. Select a panel to see it at full resolution.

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

[Scenes A and B as one PDF figure](reports/figures/fig_zoom_sweep_2scene.pdf) · [All four scenes with their RE10K IDs](reports/phase3/fig_zoom_sweep_4scene.png)

## Repository layout

| Path | Contents |
|------|----------|
| `ssplat/filters/mip2d.py` | 2D mip filter rendering through gsplat's anti-aliased mode |
| `ssplat/filters/bandlimit3d.py` | 3D band-limit filter (highest context sampling rate per Gaussian) and our opacity-balancing variant |
| `ssplat/filters/volsplat_adapter.py` | Wraps VolSplat's encoder without modifying it; holds the 12 GB recipe (frozen 2D branch in bfloat16, activation checkpointing) |
| `ssplat/hierarchy/octree.py` | Builds the voxel hierarchies (merging, two-level pyramid, octree) |
| `ssplat/hierarchy/lod.py` | Level selection by pixel footprint or camera distance, and the blending weights |
| `ssplat/hierarchy/octree_adapter.py` | Model wrapper for the final stage: instance-norm conversion, multi-level prediction, rendering |
| `eval/multiscale.py` | Five-scale evaluation harness for VolSplat and DepthSplat checkpoints, with resampling references |
| `eval/metrics.py` | PSNR, SSIM, LPIPS and ground-truth resampling (area downsampling, bicubic HRRC) |
| `eval/baselines/` | Adapters that export Gaussians from MVSplat, pixelSplat and HiSplat (AnySplat is a stub) |
| `eval/splits/` | Evaluation indices (RE10K and ACID six-view, DL3DV six- and two-view) |
| `configs/` | One YAML file per training run |
| `scripts/` | Training, evaluation, diagnostics, table and figure builders, and launch scripts (see below) |
| `tests/` | 22 unit tests for the filters, the hierarchies and the evaluation harness |
| `reports/` | All result JSON files, generated tables and figures, and working notes |
| `third_party/` | `PINNED_COMMITS.txt` and two evaluation-only patches; upstream repositories are cloned here and are not part of this repository |

## Names in the code and in the report

The code keeps the working names of the project plan: "phase 2" is the set of filter fine-tunes, "phase 3" is the final stage and the level-of-detail variants, and `flat_IN` is the final model. The report uses letters.

| Report | Config | Result files |
|--------|--------|--------------|
| (a) + 2D mip | `configs/p2_1_mip2d.yaml` | `reports/phase2/official_re10k_{6v,4v}_p2_1_mip2d.json` |
| (b) + 3D only, dilation renderer | `configs/p2_2_bandlimit3d.yaml` | `reports/phase2/official_re10k_{6v,4v}_p2_2_bandlimit3d.json` |
| (c) + 2D mip + 3D | `configs/p2_3a_both_no_obal.yaml` | `reports/phase2/official_re10k_{6v,4v}_p2_3a_bn6v.json` |
| (d) (c) + opacity balancing | `configs/p2_3b_both_obal.yaml` | `reports/phase2/official_re10k_{6v,4v}_p2_3b_bn6v.json` |
| (e) (c) + multi-scale loss | `configs/p2_5_strong_baseline_ms.yaml` | `reports/phase2/official_re10k_{6v,4v}_p2_5_bn6v.json` |
| (f) Ours, 1×-only loss | `configs/p3_5_ctrl_flat_in_1xonly.yaml` | `reports/phase3/official_*_p3_5_ctrl_flat_in_1xonly.json` |
| (g) Ours | `configs/p3_5_ctrl_flat_in.yaml` | `reports/phase3/official_*_p3_5_ctrl_flat_in.json` |
| Merge to 0.004, 0.008, 0.008 + SH residual | `configs/p3_pilot_single_004.yaml`, `_008.yaml`, `_008_shres.yaml` | `reports/phase3/re10k50_6v_p3_pilot_single_*.json` |
| Two-level pyramid ("2c") | `configs/p3_pilot_native_032.yaml` | `reports/phase3/re10k50_6v_{soft,hard,nativeonly}_p3_pilot_native_032.json` |
| Octree | `configs/p3_main_octree_k1.yaml` | `reports/phase3/re10k50_6v_{soft,hard}_p3_30k.json`, `reports/phase3/diag50_*.json` |
| Plain four-view control (not run) | `configs/p2_0_plain_4v.yaml` | none |

`bn6v` marks a checkpoint whose batch-norm statistics were re-estimated with six views (`scripts/recalibrate_bn_6v.py`). The remaining configs belong to pilots and planned runs that are not in the report.

## Setup

The project ran on an RTX 3080 Ti (12 GB) under Windows 10 with WSL2 Ubuntu 22.04, in a conda environment named `scale-splat` (Python 3.10, PyTorch 2.4.0 with CUDA 12.1, gsplat, MinkowskiEngine).

1. **Environment.** `scripts/setup_env_wsl.sh` installs the packages in the order that worked: PyTorch, VolSplat's requirements, the modified diff-gaussian-rasterization, gsplat, and MinkowskiEngine built from `third_party/volsplat/MinkowskiEngine`. `environment.yml` is the exported environment and `scripts/verify_env_wsl.sh` runs a smoke test.
2. **Third-party code.** Clone the repositories listed in `third_party/PINNED_COMMITS.txt` into `third_party/<name>` and check out the pinned commits. `volsplat` is required for everything. `volodsplat` provides the RE10K evaluation index and is used by the weight-loading dry run. `depthsplat`, `mvsplat`, `pixelsplat` and `hisplat` are needed only for the baselines, and `octree-gs` only for the premise test. For the baselines, apply the two evaluation-only patches: `third_party/patches/pixelsplat_eval.patch` adds `test_chunk_interval` and accepts six-view indices, and `third_party/patches/hisplat_eval.patch` makes HiSplat read the evaluation index and the number of context views from its config instead of its fixed two-view assets. Nothing else under `third_party/` is changed.
3. **Data and checkpoints.** `scripts/download_data.py` fetches the preprocessed RE10K and ACID data, `scripts/download_re10k_train.py` the RE10K training split, and `scripts/download_phase1_assets.py` the DepthSplat checkpoints, the DL3DV benchmark subset, and the Octree-GS models with their Mip-NeRF 360 scenes. The fine-tunes start from VolSplat's released checkpoint `volsplat-re10k-256x256.ckpt`.
4. **Paths.** Paths are hard-coded for the author's machine. The configs and launch scripts expect this repository, the datasets and the checkpoints side by side under `/mnt/c/Users/Daniel/740_Test_Piece/` (`scale-splat/`, `re10k/`, `acid/`, `dl3dv/`, `mipnerf360/`, `checkpoints/`, `volsplat-re10k-256x256/`). To run elsewhere, change `dataset_root` and the checkpoint paths in `configs/*.yaml`, pass `--dataset_root` and the checkpoint argument to the Python entry points, and edit the path variables at the top of the `scripts/run_*.sh` files.

```bash
source ~/miniconda/etc/profile.d/conda.sh && conda activate scale-splat
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
export PYTHONPATH=.
unset PYTORCH_CUDA_ALLOC_CONF   # do not set expandable_segments:True on this WSL setup
```

## Training

```bash
# (a)-(e): 30K-step filter fine-tunes from the released VolSplat checkpoint
python -u scripts/train_phase2.py --config configs/p2_3a_both_no_obal.yaml

# re-estimate batch-norm statistics with six views before evaluating (a)-(e)
python scripts/recalibrate_bn_6v.py \
  --checkpoint outputs/p2_3a_both_no_obal/ckpt_step_030000.pt \
  --output outputs/p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt \
  --num_scenes 200 --num_context_views 6

# (f), (g) and the level-of-detail variants: continue from (c)
python -u scripts/train_phase3.py --config configs/p3_5_ctrl_flat_in.yaml
```

All runs use batch size 1 with four context and four target views. A 30K-step run takes 11 to 17 hours on the 3080 Ti. Checkpoints and logs go to `outputs/`, which is not part of the repository.

## Evaluation

```bash
RE10K=/mnt/c/Users/Daniel/740_Test_Piece/re10k
IDX=third_party/volodsplat/assets/re10k_evaluation/evaluation_index_re10k.json

# released VolSplat or DepthSplat checkpoints, and variants (a)-(e)
python -m eval.multiscale --model volsplat --dataset re10k \
  --checkpoint outputs/p2_3a_both_no_obal/ckpt_step_030000_bn6v.pt \
  --dataset_root "$RE10K" --index_path "$IDX" \
  --num_context_views 6 --test_chunk_interval 1 \
  --scales 0.25,0.5,1,2,4 --screen_filter mip --supersample_control \
  --output_json reports/phase2/official_re10k_6v_p2_3a_bn6v.json

# final models (f), (g) and the level-of-detail variants
python -u scripts/eval_phase3_octree.py \
  --ckpt outputs/p3_5_ctrl_flat_in/ckpt_step_030000.pt \
  --out_json reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in.json \
  --num_context_views 6 --test_chunk_interval 1 --rule all
#   four context views:  add --slice_ctx_views 4
#   hierarchies:         --rule footprint (soft blending) or --rule footprint --hard
#   ACID:   --dataset acid  --dataset_root <acid>  --index_path third_party/volsplat/assets/acid_evaluation/evaluation_index_acid.json
#   DL3DV:  --dataset dl3dv --dataset_root <dl3dv> --index_path eval/splits/dl3dv_eval_6v.json

# MVSplat and HiSplat baselines
python -u scripts/eval_baseline_ff.py --method mvsplat --mode official_6v
python -u scripts/eval_baseline_ff.py --method mvsplat --mode acid
```

Each model is scored with the renderer it was trained with: `--screen_filter dilation` for the released models and variant (b), and the 2D mip filter for the others.

Only every tenth RE10K test chunk is stored on the author's disk, which gives the 709 scenes of the report, so the commands pass `--test_chunk_interval 1`. With the full test set, use `--test_chunk_interval 10`.

The launch scripts chain these commands. The main ones:

| Script | What it runs |
|--------|--------------|
| `scripts/run_phase2_suite.sh` | Trains (a)-(e) and scores them on 50 RE10K and 30 DL3DV scenes |
| `scripts/run_pre_phase3_checks.sh` | Batch-norm re-estimation and re-scoring of (a)-(e) |
| `scripts/run_official_re10k_eval.sh`, `scripts/run_p2_2_official_dilation.sh` | 709-scene RE10K evaluations of VolSplat and the filter fine-tunes |
| `scripts/run_p3_5_ctrl_flat_in.sh` | Trains and evaluates the final model (g) |
| `scripts/run_2c_and_1xonly_overnight.sh` | Two-level pyramid and the 1×-only model (f) |
| `scripts/run_p3_pilots.sh`, `scripts/run_phase3_main.sh` | Voxel merging and the octree |
| `scripts/run_between_2b_and_2c.sh`, `scripts/run_eval_only_batch.sh` | Four-view and supersampling evaluations of the final models |
| `scripts/run_depthsplat_709.sh`, `scripts/run_baselines_ff.sh` | DepthSplat, MVSplat and HiSplat baselines |
| `scripts/run_dl3dv_acid_zoom.sh` | DL3DV and ACID evaluations and the zoom figure |

The other `run_*`, `diag_*` and `smoke_*` scripts are one-off helpers and restarts from development.

## Where the report's numbers come from

| Report | Result files |
|--------|--------------|
| Table I (RE10K, six views) | `reports/baselines/official_re10k_6v_{mvsplat,depthsplat,hisplat}.json`, `reports/phase2/official_re10k_6v_volsplat_baseline.json`, `reports/phase3/official_re10k_6v_p3_5_ctrl_flat_in{,_1xonly}.json`, `reports/phase3/official_re10k_6v_ss_p3_5_ctrl_flat_in.json` |
| Table II (ACID) | `reports/baselines/official_acid_6v_*.json`, `reports/phase2/official_acid_6v_volsplat_baseline.json`, `reports/phase3/official_acid_6v_*.json` |
| Table II (DL3DV) | `reports/phase1/1.1_dl3dv_depthsplat_6v.json`, `reports/phase2/control_volsplat_dl3dv_6v.json`, `reports/phase3/dl3dv_6v_p3_5_ctrl_flat_in{,_1xonly}.json` |
| Table III (ablation) | `reports/phase2/official_re10k_{6v,4v}_*.json`, `reports/phase3/official_re10k_{6v,4v}_*.json` |
| Table IV (level of detail) | `reports/phase3/re10k50_6v_*.json`, `reports/phase3/diag50_*.json` |
| Supplement, DL3DV ablation | `reports/phase2/*_bn6v_dl3dv_6v.json` |

```bash
python -u scripts/build_report_tables.py    # reports/tables/*.md, *.tex and PROVENANCE.md
python -u scripts/plot_report_figures.py    # reports/figures/fig_*.png and .pdf
python -u scripts/relayout_zoom_sweep.py    # zoom figures, from cached tiles (no GPU)
python -u scripts/check_acid_scene_ids.py   # all ACID results use the same 173 scenes
```

These commands rebuild the tables and plots under `reports/` from the JSON files. The tables and plots in the report were typeset from the same JSON files, so the numbers agree; the DepthSplat row for DL3DV is in the report but not in `reports/tables/dl3dv_6v.md`.

Other experiments cited in the report:

| Experiment | Script | Output |
|------------|--------|--------|
| Memory and time profile (Sec. III-E) | `scripts/profile_12gb.py` | `reports/0.7_profile.json` |
| How often the 3D filter is active (Sec. III-B) | `scripts/phase1_diagnostics.py` | `reports/phase1/1.2_diag_volsplat_6v.json` |
| Octree-GS premise test (Sec. III-F) | `scripts/phase1_octreegs_pareto.py`, `scripts/plot_octreegs_pareto.py` | `reports/phase1/1.5_octreegs_pareto.json`, `reports/phase1/fig2_octreegs_pareto.png` |
| Per-pixel footprint analysis (Sec. V-E) | `scripts/diag_flat_in_quarter_error_by_footprint.py` | `reports/phase3/diag50_flat_in_q_err_by_footprint.json` |
| Supersampling reference for the final model | `scripts/eval_flat_in_supersample.py` | `reports/phase3/official_re10k_6v_ss_p3_5_ctrl_flat_in.json` |
| Split backward pass check (Sec. III-E) | `scripts/verify_split_backward.py` | printed to the console |
| Check that the two evaluation scripts give the same PSNR | `scripts/verify_harness_parity.py` | printed to the console |
| VoLoDSplat weight-loading dry run (Sec. VI) | `scripts/dryrun_volodsplat.py` | `reports/0.8_volodsplat_dryrun.md`, `.json` |

## Tests

```bash
PYTHONPATH=. python -m pytest tests/ -q
```

The last recorded run (22 passed) is in `reports/pytest_results.txt`.

## What was not run

- **VoLoDSplat.** No trained weights are released and training it was beyond one 12 GB GPU in the time available. Only the weight-loading dry run was done.
- **Plain four-view control.** A four-view fine-tune of VolSplat without filters (`configs/p2_0_plain_4v.yaml`, `scripts/run_p2_0_plain_4v.sh`).
- **pixelSplat and AnySplat.** The pixelSplat adapter was smoke-tested on five scenes; six-view inference took about 88 s per scene. The AnySplat adapter is a stub because its predicted cameras would need alignment.
- **More baseline settings.** MVSplat and HiSplat were evaluated with six views only, and not on DL3DV. HiSplat's released checkpoint is a two-view model.
- **A second seed.** The `*_s2.yaml` configs and `scripts/run_seeds_222234.sh` were prepared but not run.

## Working notes

`reports/phase0.md`, `reports/phase1.md`, `reports/phase2.md`, `reports/HANDOFF_STATUS_PHASE0_TO_PHASE2.md` and `gpu_queue.md` are development logs. Some of their numbers come from 50-scene pilots and earlier checkpoints, so they differ from the final 709-scene results. The report and the result files listed above are authoritative.

## Third-party code and AI usage

This project builds on the official VolSplat release (model, data loading, checkpoint) and uses gsplat and MinkowskiEngine. The baselines use the MVSplat, DepthSplat, pixelSplat and HiSplat repositories, the premise test uses Octree-GS and its released models, and the evaluation index and dry run use VoLoDSplat's code. Commits are pinned in `third_party/PINNED_COMMITS.txt`; the licenses of most of them are listed in `reports/0.2_codebases.md`.

AI tools were used throughout the project. See the AI Usage Statement in the report.
