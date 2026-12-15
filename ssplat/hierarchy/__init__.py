"""Phase 3 & 4: Nyquist-bounded multi-level octree hierarchy and render-time LOD selection."""

from ssplat.hierarchy.lod import (
    compute_lod_weights_for_view,
    compute_target_footprint,
    gather_active_gaussians,
)
from ssplat.hierarchy.octree import (
    OctreeConfig,
    OctreeLevelData,
    build_nyquist_octree,
    unproject_pixels_to_world,
)
from ssplat.hierarchy.octree_adapter import OctreeScene, ScaleOctreeVolSplatAdapter

__all__ = [
    "OctreeConfig",
    "OctreeLevelData",
    "OctreeScene",
    "ScaleOctreeVolSplatAdapter",
    "build_nyquist_octree",
    "compute_lod_weights_for_view",
    "compute_target_footprint",
    "gather_active_gaussians",
    "unproject_pixels_to_world",
]
