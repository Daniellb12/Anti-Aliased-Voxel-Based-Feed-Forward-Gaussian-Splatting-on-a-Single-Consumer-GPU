#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
PY=~/miniconda/envs/scale-splat/bin/python

PYTHONPATH=. $PY -u scripts/phase1_octreegs_pareto.py \
  --scenes garden,bicycle,room,kitchen \
  --scales 0.25,0.5,1.0,2.0 \
  --focal_scales 1.0,2.0,4.0 \
  --output_json reports/phase1/1.5_octreegs_pareto.json

PYTHONPATH=. $PY -u scripts/plot_octreegs_pareto.py
