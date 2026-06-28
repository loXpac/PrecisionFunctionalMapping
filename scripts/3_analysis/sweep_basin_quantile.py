#!/usr/bin/env python3
"""Sweep BASIN_QUANTILE on the cached MSC-controls group-average watershed
edge map, reporting parcel count per quantile.

Only the post-edgemap stage depends on BASIN_QUANTILE, so we reuse the cached
`group-MSC_watershed_edgemap.dscalar.nii` and re-run run_watershed_1d + the
exact MSC cleanup sequence from watershed_parcellate (lines 663-677).
No gradient, no per-seed flooding — seconds per quantile.
"""
import sys, time
from pathlib import Path
import numpy as np
import nibabel as nib

import watershed_parcellation as wp

from neurox_config import RESULTS_DIR, CACHE_DIR, SURF_L, SURF_R
GA_DIR  = RESULTS_DIR / "MSC_controls/parcel_network/watershed/group_average"
EDGEMAP = GA_DIR / "group-MSC_watershed_edgemap.dscalar.nii"

# (weak_boundary_threshold, merge_small_minsize); BASIN_QUANTILE fixed at 0.75.
# First row = baseline (→ expect ~980). Raising either knob merges more → fewer parcels.
CONFIGS = [
    (0.52, 30),
    (0.54, 30),
    (0.56, 30),
]
BASIN_Q = 0.75


def cleanup_and_count(edgemap_h, mesh, weak_thresh, minsize, q=BASIN_Q, seed=0):
    """Replicate watershed_parcellate's run_watershed_1d + cleanup tail,
    with the two count-determining cleanup thresholds parameterised."""
    initial = wp.run_watershed_1d(edgemap_h, mesh, thresh_quantile=q, seed=seed)
    labels  = initial.copy()
    wp.remove_weak_boundaries(labels, edgemap_h, mesh, threshold=weak_thresh, radius=30.0)
    wp.merge_small_parcels   (labels, edgemap_h, mesh, minsize=minsize, radius=30.0)
    wp.threshold_high_edges  (labels, edgemap_h, mesh, threshold=0.9)
    wp.merge_small_parcels   (labels, edgemap_h, mesh, minsize=minsize, radius=30.0)
    wp.threshold_high_edges  (labels, edgemap_h, mesh, threshold=0.9)
    wp.remove_articulation_points(labels, mesh, minsize=4)
    wp.remove_small_parcels (labels, minsize=10)
    labels = wp.renumber(labels)
    return int(labels.max())


def main():
    img  = nib.load(str(EDGEMAP))
    edge = np.asarray(img.get_fdata()).ravel().astype(np.float32)
    info = wp.parse_brain_model_simple(img)
    L_sl, R_sl = info["L_slice"], info["R_slice"]
    print(f"edgemap n_gray={info['n_gray']}  L={L_sl}  R={R_sl}", flush=True)

    mesh_L = wp.HemisphereMesh(SURF_L, info["L_verts"])
    mesh_R = wp.HemisphereMesh(SURF_R, info["R_verts"])
    # prime the 30 mm distance cache (cleanup reuses self._distances)
    mesh_L.compute_distances(30.0, CACHE_DIR / f"distances_L_{mesh_L.n}verts_30mm.npz")
    mesh_R.compute_distances(30.0, CACHE_DIR / f"distances_R_{mesh_R.n}verts_30mm.npz")
    print(f"meshes: L={mesh_L.n} R={mesh_R.n}  distances primed", flush=True)

    edge_L = np.ascontiguousarray(edge[L_sl])
    edge_R = np.ascontiguousarray(edge[R_sl])

    print("\n  weak_thr  minsize    L     R    total")
    print("  " + "-" * 40)
    for weak_thresh, minsize in CONFIGS:
        t0 = time.time()
        nL = cleanup_and_count(edge_L, mesh_L, weak_thresh, minsize)
        nR = cleanup_and_count(edge_R, mesh_R, weak_thresh, minsize)
        print(f"    {weak_thresh:.2f}     {minsize:4d}     {nL:4d}  {nR:4d}  {nL+nR:5d}"
              f"   ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
