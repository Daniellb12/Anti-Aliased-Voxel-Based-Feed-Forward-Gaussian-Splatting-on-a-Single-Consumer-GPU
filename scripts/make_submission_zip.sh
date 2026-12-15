#!/usr/bin/env bash
# Build grading zip: include code + reports; exclude patterns in reports/SUBMISSION_EXCLUDE.txt
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat
OUT=${1:-reports/scale-splat_submission.zip}
rm -f "$OUT"
# Prefer rsync+zip for excludes
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

rsync -a \
  --exclude '.git/' \
  --exclude 'outputs/' \
  --exclude '**/__pycache__/' \
  --exclude '**/.pytest_cache/' \
  --exclude '*.pt' \
  --exclude '*.ckpt' \
  --exclude '*.log' \
  --exclude 'third_party/mvsplat/' \
  --exclude 'third_party/pixelsplat/' \
  --exclude 'third_party/hisplat/' \
  --exclude 'third_party/anysplat/' \
  --exclude 'third_party/depthsplat/' \
  --exclude 'third_party/volsplat/' \
  --exclude 'third_party/volodsplat/' \
  --exclude 'third_party/pavesplat/' \
  --exclude 'third_party/mip-splatting/' \
  --exclude 'third_party/octree-gs/' \
  --exclude 'third_party/sa-gs/' \
  --exclude 'reports/**/smoke*' \
  --exclude 'reports/phase2/*.invalid_mip.json' \
  --exclude 'reports/phase3/smoke100_eval.json' \
  --exclude 'reports/phase3/fig_zoom_sweep_4scene_raw.png' \
  --exclude 'scripts/_*.sh' \
  --exclude 'scripts/_*.py' \
  ./ "$STAGE/scale-splat/"

# Ensure pins + patches are present even if third_party clones were excluded
mkdir -p "$STAGE/scale-splat/third_party/patches"
cp -a third_party/PINNED_COMMITS.txt "$STAGE/scale-splat/third_party/" 2>/dev/null || true
cp -a third_party/patches/*.patch "$STAGE/scale-splat/third_party/patches/" 2>/dev/null || true

(
  cd "$STAGE"
  zip -rq "$OLDPWD/$OUT" scale-splat
)
ls -lh "$OUT"
echo "Wrote $OUT"
