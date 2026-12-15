# Qualitative grids selected for the report

| ID | Source | Report copy | Rationale |
|----|--------|-------------|-----------|
| Q1 | `reports/phase1/grid_indoor_re10k_volsplat.png` | `qual_indoor_volsplat_aliasing.png` | Clearest **problem** figure: same indoor RE10K scene across 1/4x…4x; classic dilation blows up at zoom-out and collapses at zoom-in (also shows why mip-on-dilation is invalid). |
| Q2 | `reports/phase2/grid_p2_3a_both_no_obal_re10k.png` | `qual_p2_3a_recovery.png` | Clearest **recovery** figure: GT vs Pred after mip+3D (`p2_3a`) on the same scene type; structure holds across all five scales. |

Not selected (still useful elsewhere): outdoor DL3DV VolSplat grid (weaker indoor structure for the aliasing story); p2_2 / p2_5 grids (redundant with Q2 once p2_3a is shown).
