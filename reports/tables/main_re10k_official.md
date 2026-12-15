| Label | Renderer | Ctx | 1/4x | 1/2x | 1x | 2x | 4x | Mean | Note |
|---|---|---|---|---|---|---|---|---|---|
| VolSplat | dilation | 6v | 21.70 | 26.46 | 31.24 | 20.66 | 14.74 | 22.96 |  |
| VolSplat | dilation | 4v | 21.44 | 26.15 | 30.08 | 19.96 | 15.21 | 22.57 |  |
| p2_1 mip2d | mip | 6v | 30.40 | 30.94 | 30.55 | 30.32 | 30.21 | 30.48 |  |
| p2_1 mip2d | mip | 4v | 30.60 | 30.94 | 30.39 | 30.10 | 29.96 | 30.40 |  |
| p2_2 bandlimit3d | dilation | 6v | 21.44 | 25.76 | 30.32 | 23.78 | 17.70 | 23.80 | dilation re-score (overwrite invalid mip) |
| p2_2 bandlimit3d | dilation | 4v | 21.30 | 25.71 | 30.66 | 21.49 | 16.88 | 23.21 | dilation re-score (overwrite invalid mip) |
| p2_3a | mip | 6v | 30.67 | 31.10 | 30.61 | 30.28 | 30.13 | 30.56 |  |
| p2_3a | mip | 4v | 30.84 | 31.13 | 30.51 | 30.10 | 29.91 | 30.50 |  |
| p2_3b | mip | 6v | 30.33 | 30.72 | 30.34 | 30.22 | 30.16 | 30.35 |  |
| p2_3b | mip | 4v | 30.61 | 30.81 | 30.25 | 30.09 | 30.01 | 30.35 |  |
| p2_5 | mip | 6v | 31.23 | 31.26 | 30.49 | 30.08 | 29.90 | 30.59 |  |
| p2_5 | mip | 4v | 31.57 | 31.34 | 30.35 | 29.86 | 29.63 | 30.55 |  |
| flat_IN (Ours) | mip | 6v | 31.81 | 31.62 | 30.68 | 30.24 | 30.04 | 30.88 |  |
| flat_IN (Ours) | mip | 4v | 31.86 | 31.57 | 30.58 | 30.09 | 29.84 | 30.79 |  |
| 1x-only ablation | mip | 6v | 31.46 | 31.61 | 30.86 | 30.43 | 30.25 | 30.92 |  |
| 1x-only ablation | mip | 4v | 31.05 | 31.24 | 30.61 | 30.18 | 29.95 | 30.61 |  |
| p2_0 10K-step control | dilation | 6v | — | — | — | — | — | — | skipped (deadline) |
| p2_0 10K-step control | dilation | 4v | — | — | — | — | — | — | skipped (deadline) |
| DepthSplat | dilation | 6v | 21.44 | 25.88 | 30.53 | 18.80 | 13.69 | 22.07 | mip TTF also in JSON (~10-12 dB) |
| DepthSplat | dilation | 4v | 21.34 | 25.84 | 27.90 | 17.42 | 13.70 | 21.24 | mip TTF also in JSON (~10-12 dB) |
| MVSplat | dilation | 6v | 21.19 | 24.93 | 29.29 | 19.36 | 15.16 | 21.99 | 4v skipped (deadline) |
| MVSplat | dilation | 4v | — | — | — | — | — | — | 4v skipped (deadline) |
| pixelSplat | dilation | 6v | — | — | — | — | — | — | not evaluated (6-view inference ~88 s/scene on 12 GB) |
| pixelSplat | dilation | 4v | — | — | — | — | — | — | not evaluated (6-view inference ~88 s/scene on 12 GB) |
| HiSplat | dilation | 6v | 19.66 | 22.40 | 23.22 | 23.45 | 23.54 | 22.45 | 2-view ckpt @ 6v; 4v skipped |
| HiSplat | dilation | 4v | — | — | — | — | — | — | 2-view ckpt @ 6v; 4v skipped |
| AnySplat | — | 6v | — | — | — | — | — | — | not evaluated (needs pose alignment) |
| AnySplat | — | 4v | — | — | — | — | — | — | not evaluated (needs pose alignment) |
