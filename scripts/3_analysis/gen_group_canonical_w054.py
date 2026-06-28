#!/usr/bin/env python3
"""Group-average watershed parcel-wise CANONICAL network map at the calibrated
parameters (remove_weak_boundaries=0.54, minsize=30) and density 2.5 %, for a
cohort. Saves a grayordinate dscalar ready for 4-view rendering.

  MSC_controls : reuse the cached w054 NPZ (parcel_map + group RSFC) → canonical.
  OUD          : rebuild from the cached group edge map (re-parcellate @0.54) +
                 group parcel RSFC over the 9 OUD members → canonical.

Pure compute (no GL).
"""
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.spatial import cKDTree

import watershed_parcellation as wp
from parcel_network_structure import (
    compute_parcel_timecourses, compute_parcel_rsfc, run_parcel_infomap_all,
    fill_network_map, _remove_small_parcel_communities, _match_communities_to_template,
)
from netmap import load_template_networks, parse_brain_model
# The driver lives in scripts/2_mapping/ — add it to the path to import it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_mapping"))
import run_watershed_parcellation as drv

from neurox_config import PROJECT_DIR as PROJECT, CACHE_DIR, SURF_L, SURF_R
TEMPLATE_NET = drv.TEMPLATE_NET

WEAK_THRESH, MINSIZE, BASIN_Q, DENSITY = 0.54, 30, 0.75, 0.025
PROX_MM = drv.PROX_MM
TRIALS, SEED = drv.INFOMAP_TRIALS, drv.INFOMAP_SEED

OUD_MEMBERS = [f"sub-{s}" for s in
               ["522CPO","525CPO","526CPO","529CPO","530CPO",
                "534CPO","536CPO","538CPO","540CPO"]]


def _parcellate_hemi(edge_h, mesh):
    lab = wp.run_watershed_1d(edge_h, mesh, thresh_quantile=BASIN_Q, seed=0).copy()
    wp.remove_weak_boundaries(lab, edge_h, mesh, threshold=WEAK_THRESH, radius=30.0)
    wp.merge_small_parcels(lab, edge_h, mesh, minsize=MINSIZE, radius=30.0)
    wp.threshold_high_edges(lab, edge_h, mesh, threshold=0.9)
    wp.merge_small_parcels(lab, edge_h, mesh, minsize=MINSIZE, radius=30.0)
    wp.threshold_high_edges(lab, edge_h, mesh, threshold=0.9)
    wp.remove_articulation_points(lab, mesh, minsize=4)
    wp.remove_small_parcels(lab, minsize=10)
    return wp.renumber(lab)


def _canonical(parcel_map, rsfc_z, parcel_xyz, parcel_size, ref_img):
    """Infomap@DENSITY → drop≤400 → greedy template match → fill → vertex_net."""
    n = int(parcel_map.max())
    prox = np.zeros((n, n), bool)
    pr = cKDTree(parcel_xyz).query_pairs(PROX_MM, output_type="ndarray")
    if len(pr):
        prox[pr[:, 0], pr[:, 1]] = True; prox[pr[:, 1], pr[:, 0]] = True
    np.fill_diagonal(prox, True)

    tpl = load_template_networks(TEMPLATE_NET, parse_brain_model(ref_img))
    parcel_template = np.zeros(n, np.int32)
    for pid in range(1, n + 1):
        ins = tpl[parcel_map == pid]; ins = ins[ins > 0]
        if ins.size:
            v, c = np.unique(ins, return_counts=True); parcel_template[pid - 1] = int(v[c.argmax()])

    infomap = run_parcel_infomap_all(rsfc_z, prox, [DENSITY], n_trials=TRIALS, seed=SEED, silent=True)
    comm = np.array([infomap[DENSITY].get(i, 0) for i in range(n)], np.int32)
    comm = _remove_small_parcel_communities(comm, parcel_size, 400)
    matched = _match_communities_to_template(comm, parcel_template, parcel_size,
                                             min_jaccard=0.1, known_only=True)
    vnet = np.zeros(tpl.shape[0], np.int32)
    for pid in range(1, n + 1):
        vnet[parcel_map == pid] = int(matched[pid - 1])
    vnet = fill_network_map(vnet, ref_img, str(SURF_L), str(SURF_R), min_piece_mm2=30.0)
    return vnet, int((matched > 0).sum()), n


def gen_msc():
    npz = PROJECT / "results/MSC_controls/parcel_network/watershed/group_average_w054/group-MSC_parcel_network_data.npz"
    ref = nib.load(str(PROJECT / "results/MSC_controls/parcel_network/watershed/group_average/group-MSC_parcel_map.dscalar.nii"))
    a = np.load(npz)
    vnet, nm, n = _canonical(a["parcel_map"].astype(np.int32), a["rsfc_z"],
                             a["parcel_xyz"], a["parcel_size"], ref)
    out = npz.parent / "group-MSC_canonical_w054_d0250.dscalar.nii"
    wp.save_parcels_dscalar(vnet.astype(np.float32), ref, out)
    print(f"MSC: {n} parcels, {nm} matched → {out.name}", flush=True)


def gen_oud():
    gd = PROJECT / "results/OUD/parcel_network/watershed/group_average"
    ref = nib.load(str(gd / "group-OUD_watershed_edgemap.dscalar.nii"))
    edge = np.asarray(ref.get_fdata()).ravel().astype(np.float32)
    info = wp.parse_brain_model_simple(ref)
    mL = wp.HemisphereMesh(SURF_L, info["L_verts"]); mR = wp.HemisphereMesh(SURF_R, info["R_verts"])
    mL.compute_distances(30.0, CACHE_DIR / f"distances_L_{mL.n}verts_30mm.npz")
    mR.compute_distances(30.0, CACHE_DIR / f"distances_R_{mR.n}verts_30mm.npz")
    lab_L = _parcellate_hemi(np.ascontiguousarray(edge[info["L_slice"]]), mL)
    lab_R = _parcellate_hemi(np.ascontiguousarray(edge[info["R_slice"]]), mR)
    parcel_map = wp.assemble_bilateral_parcellation(lab_L, lab_R, ref)
    n = int(parcel_map.max())
    parcel_xyz = wp.compute_cortical_parcel_centroids(parcel_map, ref, SURF_L, SURF_R)

    drv.DENOISED_DIR = PROJECT / "data" / "OUD" / "denoised"
    rsfc_sum = None; psize = None
    for sub in OUD_MEMBERS:
        ts, _ = wp.load_and_concat_sessions(drv._find_subject_sessions(sub))
        ptc, ps = compute_parcel_timecourses(ts, parcel_map, n)
        rz, _ = compute_parcel_rsfc(ptc, parcel_xyz, max_dist_mm=PROX_MM)
        rsfc_sum = rz.astype(np.float64) if rsfc_sum is None else rsfc_sum + rz
        psize = ps if psize is None else psize
        print(f"  OUD {sub}: RSFC accumulated", flush=True); del ts, ptc
    rsfc_z = (rsfc_sum / len(OUD_MEMBERS)).astype(np.float32)

    vnet, nm, n = _canonical(parcel_map, rsfc_z, parcel_xyz, psize, ref)
    out = gd / "group-OUD_canonical_w054_d0250.dscalar.nii"
    wp.save_parcels_dscalar(vnet.astype(np.float32), ref, out)
    # also persist the calibrated parcel map for reference
    wp.save_parcels_dscalar(parcel_map.astype(np.float32), ref,
                            gd / "group-OUD_watershed_parcels_w054.dscalar.nii")
    print(f"OUD: {n} parcels, {nm} matched → {out.name}", flush=True)


def main():
    which = sys.argv[1:] or ["msc", "oud"]
    if "msc" in which: gen_msc()
    if "oud" in which: gen_oud()
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
