#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/Daniel/740_Test_Piece/scale-splat/third_party

clone_if_missing() {
  local name="$1" url="$2"
  if [ ! -d "$name/.git" ]; then
    echo "Cloning $name ..."
    git clone --depth 1 "$url" "$name"
  else
    echo "Already present: $name"
  fi
}

clone_if_missing pixelsplat https://github.com/dcharatan/pixelsplat.git
clone_if_missing mvsplat https://github.com/donydchen/mvsplat.git
clone_if_missing hisplat https://github.com/Open3DVLab/HiSplat.git

echo
echo "=== pinned SHAs ==="
for d in pixelsplat mvsplat hisplat depthsplat anysplat mip-splatting octree-gs volsplat volodsplat; do
  if [ -d "$d/.git" ]; then
    printf '%s\t%s\t%s\n' "$d" "$(git -C "$d" rev-parse HEAD)" "$(git -C "$d" remote get-url origin)"
  fi
done
