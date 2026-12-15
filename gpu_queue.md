# Single-GPU Job Queue — Monday deadline

Seeds cancelled. 14-scene subset dropped. Do not edit scripts that are currently executing.

## Active

| # | Task | Script | Status |
|---|------|--------|--------|
| 1 | DepthSplat 709 (`both`) + ACID ~189 | `run_depthsplat_709.sh` (via `run_gpu_chain_from_depthsplat.sh`) | **RUNNING** |
| 2 | Watcher handoff | `watch_handoff_after_depthsplat.sh` | waiting |
| 3 | p2_2 dilation re-score → DL3DV/ACID/zoom → then_seeds | `run_gpu_chain_after_depthsplat.sh` | after #1 (**leave alone once started**) |
| 4a | Baselines MVSplat→pixelSplat→HiSplat (AnySplat skip) | `run_baselines_ff.sh` | first step of #4 |
| 4b | **p2_0 10K-step control** + BN + official **6v only** | inside `run_p2_0_then_seeds.sh` | after #4a |
| — | Seeds | — | **CANCELLED** |

`run_p2_0_then_seeds.sh` rewritten **before** start: baselines → p2_0 10K → stop. Do not edit once running.

## Skipped
- Seed 222234
- p2_0 official 4v / supersample
- AnySplat (not ready)
- 14-scene Mip-Splatting / Octree-GS
