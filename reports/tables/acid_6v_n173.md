| Label | Renderer | N=173 | 1/4x | 1/2x | 1x | 2x | 4x | Mean | Note |
|---|---|---|---|---|---|---|---|---|---|
| VolSplat | dilation | 173 | 25.02 | 28.83 | 32.58 | 19.39 | 12.57 | 23.68 |  |
| flat_IN (Ours) | mip | 173 | 34.41 | 33.60 | 32.28 | 31.74 | 31.48 | 32.70 |  |
| 1x-only ablation | mip | 173 | 34.34 | 33.73 | 32.48 | 31.93 | 31.68 | 32.83 |  |
| DepthSplat | dilation | 173 | 24.74 | 28.45 | 32.01 | 17.30 | 11.27 | 22.75 |  |
| MVSplat | dilation | 173 | 23.67 | 26.48 | 30.94 | 18.44 | 14.10 | 22.73 |  |
| pixelSplat | dilation | — | — | — | — | — | — | — | not evaluated (6-view inference ~88 s/scene on 12 GB) |
| HiSplat | dilation | 173 | 18.97 | 22.30 | 22.95 | 23.39 | 23.60 | 22.24 | HiSplat checkpoint is a 2-view model evaluated at 6 context views (deadline protocol). |
| AnySplat | — | — | — | — | — | — | — | — | not evaluated (needs pose alignment) |
