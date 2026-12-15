# VolSplat-only deliverable table (Monday deadline)

**Deadline:** report due today. GPU work **stops after baseline ACID rows**.

## Renderer rule

Score each method with the **renderer it was trained with**. Baselines: released **dilation** only (except DepthSplat, which also has a mip test-time-filter pass).

| Renderer | Methods |
|----------|---------|
| **dilation** | VolSplat, p2_2, DepthSplat main, MVSplat / pixelSplat / HiSplat |
| **mip** | p2_1, p2_3a, p2_3b, p2_5, flat_IN (Ours), 1x-only ablation; **DepthSplat mip** = sole TTF example (~10–12 dB) |

## Main RE10K rows (official 709; 6v and 4v unless noted; 5 scales + mean)

| Label | Run | Renderer | Official 6v | Official 4v | Notes |
|--------|-----|----------|-------------|-------------|-------|
| VolSplat | pretrained | dilation | on disk | on disk | |
| **p2_0 10K-step control** | — | dilation | **skipped (deadline)** | **skipped (deadline)** | Cut from final queue |
| p2_1 mip2d | Phase 2 | mip | on disk | on disk | |
| p2_2 bandlimit3d | Phase 2 | **dilation** | **re-score running** | after 6v | overwrites invalid mip JSON |
| p2_3a | mip+3D | mip | on disk | on disk | |
| p2_3b | +opbal | mip | on disk | on disk | |
| p2_5 | MS baseline | mip | on disk | on disk | |
| **Ours** | `p3_5_ctrl_flat_in` | mip | on disk | on disk | |
| **Ablation (1x-only)** | `p3_5_ctrl_flat_in_1xonly` | mip | on disk | on disk | `--resume_full` from 5K |
| DepthSplat | released | dilation (+ mip TTF) | on disk | on disk | ACID **N=173** |
| MVSplat | released | dilation | **done** (1x ~29.29) | **skipped (deadline)** | ACID N=173 exact match |
| pixelSplat | released | dilation | **not evaluated** (~88 s/scene on 12 GB) | — | stopped; would be ~17 h for 709 |
| HiSplat | released | dilation | **running** (~6 s/scene → full 6v+ACID) | **skipped (deadline)** | 2-view ckpt @ 6v |
| AnySplat | — | — | **not evaluated** | — | needs pose alignment |

Mean = unweighted average over `0.25x, 0.5x, 1x, 2x, 4x`.

## Final GPU queue (do not edit running scripts)

1. **p2_2** dilation official 6v → 4v (`run_p2_2_official_dilation.sh` — do not touch)
2. **DL3DV / ACID / zoom** (`run_dl3dv_acid_zoom.sh` — best-effort, never aborts chain)
3. **`run_p2_0_then_seeds.sh`** → `run_baselines_ff.sh` only:  
   smoke → official_6v for MVSplat / pixelSplat / HiSplat → ACID for smoke-passers → **STOP**
4. **Cut:** p2_0 train/eval; all baseline official_4v rows

## Skipped (deadline)

| Item | Why |
|------|-----|
| **p2_0 10K-step control** | Cut — finish baselines by ~11:00 |
| **Baseline official 4v** (MVSplat / pixelSplat / HiSplat) | Cut — 6v + ACID only |
| Seed 222234 runs | Cancelled |
| AnySplat | Pose-free camera alignment not wired |
| 14-scene Mip-Splatting / Octree-GS | Dropped |

## Checks as results land

- p2_2 6v @ 1x ≈ 50-scene **29.97**
- Every ACID JSON scene list = DepthSplat's **173** scenes (table labeled **N=173**)
- Zoom figure: `reports/phase3/fig_zoom_sweep_4scene.png`

## 1x-only resume footnote

Restarted from `ckpt_step_005000.pt` with **`--resume_full`**. LR matched flat_IN at every logged step; batches diverge after 5K.

## Pilot 2c (native-only)

1/4x soft **31.85** vs native-only **31.74** (~+0.11 dB from coarse). Soft edge vs flat_IN is mostly native-level training.
