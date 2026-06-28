#!/usr/bin/env python3
"""Network-template accuracy vs density for the paper-calibrated (~630-parcel)
watershed group-average parcellation.

Builds the parcellation from the cached group edge map with
remove_weak_boundaries threshold = 0.54 (→ 628 parcels), computes the
group-average parcel RSFC, and sweeps Infomap accuracy at the requested
densities using the exact §6 canonical recipe.  No gradient recompute.
"""
import sys, time
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import watershed_parcellation as wp
from parcel_network_structure import (
    compute_parcel_timecourses, compute_parcel_rsfc, run_parcel_infomap_all,
    fill_network_map, _remove_small_parcel_communities,
    _match_communities_to_template,
)
from netmap import load_template_networks, parse_brain_model
# The driver lives in scripts/2_mapping/ — add it to the path to import it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_mapping"))
import run_watershed_parcellation as drv   # for _find_subject_sessions + constants

from neurox_config import RESULTS_DIR, CACHE_DIR, SURF_L, SURF_R
GA_DIR  = RESULTS_DIR / "MSC_controls/parcel_network/watershed/group_average"
EDGEMAP = GA_DIR / "group-MSC_watershed_edgemap.dscalar.nii"
OUT_DIR = RESULTS_DIR / "MSC_controls/parcel_network/watershed/group_average_w054"
TEMPLATE_NET = drv.TEMPLATE_NET

WEAK_THRESH = 0.54
MINSIZE     = 30
BASIN_Q     = 0.75
PROX_MM     = drv.PROX_MM
INFOMAP_TRIALS = drv.INFOMAP_TRIALS
INFOMAP_SEED   = drv.INFOMAP_SEED
DENSITIES   = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020, 0.025]
MEMBERS     = drv.DEFAULT_MSC_CONTROLS


def parcellate_hemi(edgemap_h, mesh):
    initial = wp.run_watershed_1d(edgemap_h, mesh, thresh_quantile=BASIN_Q, seed=0)
    labels  = initial.copy()
    wp.remove_weak_boundaries(labels, edgemap_h, mesh, threshold=WEAK_THRESH, radius=30.0)
    wp.merge_small_parcels   (labels, edgemap_h, mesh, minsize=MINSIZE, radius=30.0)
    wp.threshold_high_edges  (labels, edgemap_h, mesh, threshold=0.9)
    wp.merge_small_parcels   (labels, edgemap_h, mesh, minsize=MINSIZE, radius=30.0)
    wp.threshold_high_edges  (labels, edgemap_h, mesh, threshold=0.9)
    wp.remove_articulation_points(labels, mesh, minsize=4)
    wp.remove_small_parcels (labels, minsize=10)
    return wp.renumber(labels)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    img  = nib.load(str(EDGEMAP))
    npz_path = OUT_DIR / "group-MSC_parcel_network_data.npz"

    if npz_path.exists():
        # Reuse the cached parcellation + group RSFC (density-independent);
        # only the Infomap sweep below depends on DENSITIES.
        print(f"reusing cached {npz_path.name} …", flush=True)
        art         = np.load(npz_path)
        parcel_map  = art["parcel_map"].astype(np.int32)
        rsfc_z      = art["rsfc_z"]
        parcel_xyz  = art["parcel_xyz"]
        parcel_size = art["parcel_size"]
        n_parcels   = int(parcel_map.max())
        from scipy.spatial import cKDTree
        prox_mask = np.zeros((n_parcels, n_parcels), dtype=bool)
        pairs = cKDTree(parcel_xyz).query_pairs(PROX_MM, output_type="ndarray")
        if len(pairs):
            prox_mask[pairs[:, 0], pairs[:, 1]] = True
            prox_mask[pairs[:, 1], pairs[:, 0]] = True
        np.fill_diagonal(prox_mask, True)
        print(f"  → {n_parcels} parcels", flush=True)
    else:
        # ── 1. build the ~630-parcel parcellation from the cached edge map ─
        edge = np.asarray(img.get_fdata()).ravel().astype(np.float32)
        info = wp.parse_brain_model_simple(img)
        L_sl, R_sl = info["L_slice"], info["R_slice"]
        mesh_L = wp.HemisphereMesh(SURF_L, info["L_verts"])
        mesh_R = wp.HemisphereMesh(SURF_R, info["R_verts"])
        mesh_L.compute_distances(30.0, CACHE_DIR / f"distances_L_{mesh_L.n}verts_30mm.npz")
        mesh_R.compute_distances(30.0, CACHE_DIR / f"distances_R_{mesh_R.n}verts_30mm.npz")
        print(f"parcellating @ weak_thresh={WEAK_THRESH} …", flush=True)
        lab_L = parcellate_hemi(np.ascontiguousarray(edge[L_sl]), mesh_L)
        lab_R = parcellate_hemi(np.ascontiguousarray(edge[R_sl]), mesh_R)
        parcel_map = wp.assemble_bilateral_parcellation(lab_L, lab_R, img)
        n_parcels  = int(parcel_map.max())
        print(f"  → {n_parcels} parcels (L={int(lab_L.max())} R={int(lab_R.max())})", flush=True)

        # ── 2. group-average parcel RSFC (Fisher-z mean over members) ──────
        parcel_xyz = wp.compute_cortical_parcel_centroids(parcel_map, img, SURF_L, SURF_R)
        rsfc_sum = None; prox_mask = None; parcel_size = None
        for sub in MEMBERS:
            sessions = drv._find_subject_sessions(sub)
            if not sessions:
                print(f"  {sub}: no sessions — skipped", flush=True); continue
            ts, _ = wp.load_and_concat_sessions(sessions)
            ptc, psize = compute_parcel_timecourses(ts, parcel_map, n_parcels)
            rz, pmask  = compute_parcel_rsfc(ptc, parcel_xyz, max_dist_mm=PROX_MM)
            if rsfc_sum is None:
                rsfc_sum, prox_mask, parcel_size = rz.astype(np.float64), pmask, psize
            else:
                rsfc_sum += rz
            print(f"  {sub}: RSFC accumulated", flush=True)
            del ts, ptc, rz
        rsfc_z = (rsfc_sum / len(MEMBERS)).astype(np.float32)

    # ── 3. per-parcel modal template network ───────────────────────────────
    template_labels = load_template_networks(TEMPLATE_NET, parse_brain_model(img))
    tpl_mask = template_labels > 0
    tpl_n    = int(tpl_mask.sum())
    parcel_template = np.zeros(n_parcels, dtype=np.int32)
    for pid in range(1, n_parcels + 1):
        inside = template_labels[parcel_map == pid]
        inside = inside[inside > 0]
        if inside.size:
            vals, cnts = np.unique(inside, return_counts=True)
            parcel_template[pid - 1] = int(vals[cnts.argmax()])

    # ── 4. Infomap sweep + canonical accuracy (§6 recipe) ──────────────────
    print(f"Infomap across {len(DENSITIES)} densities …", flush=True)
    infomap_all = run_parcel_infomap_all(rsfc_z, prox_mask, DENSITIES,
                                         n_trials=INFOMAP_TRIALS, seed=INFOMAP_SEED,
                                         silent=True)
    sweep = []
    for d in DENSITIES:
        raw     = infomap_all[d]
        comm_pp = np.array([raw.get(i, 0) for i in range(n_parcels)], dtype=np.int32)
        comm_pp = _remove_small_parcel_communities(comm_pp, parcel_size, 400)
        matched = _match_communities_to_template(comm_pp, parcel_template, parcel_size,
                                                  min_jaccard=0.1, known_only=True)
        vertex_n = np.zeros(template_labels.shape[0], dtype=np.int32)
        for pid in range(1, n_parcels + 1):
            vertex_n[parcel_map == pid] = int(matched[pid - 1])
        vertex_n = fill_network_map(vertex_n, img, str(SURF_L), str(SURF_R),
                                    min_piece_mm2=30.0)
        pct = 100.0 * int(((vertex_n == template_labels) & tpl_mask).sum()) / tpl_n
        sweep.append({"density": d, "density_%": round(d*100, 2),
                      "parcels_matched": int((matched > 0).sum()),
                      "agreement_%": round(pct, 2)})
        print(f"  density {d*100:5.2f}%: {int((matched>0).sum())}/{n_parcels} matched, "
              f"{pct:5.1f}% agreement", flush=True)

    df = pd.DataFrame(sweep)
    df.to_csv(OUT_DIR / "accuracy_vs_density.csv", index=False)
    np.savez(OUT_DIR / "group-MSC_parcel_network_data.npz",
             parcel_map=parcel_map, rsfc_z=rsfc_z, parcel_xyz=parcel_xyz,
             parcel_size=parcel_size, parcel_template=parcel_template,
             densities=np.asarray(DENSITIES, dtype=np.float32))

    best = df.loc[df["agreement_%"].idxmax()]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["density_%"], df["agreement_%"], "o-", color="seagreen", label="agreement")
    ax.scatter([best["density_%"]], [best["agreement_%"]], s=90, color="crimson", zorder=5,
               label=f"best = {best['density_%']:.2f}%  ({best['agreement_%']:.1f}%)")
    ax.set_xlabel("Infomap edge density (%)"); ax.set_ylabel("template-vertex agreement (%)")
    ax.set_title(f"watershed @ {n_parcels} parcels (weak_thr={WEAK_THRESH}): accuracy vs density")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(OUT_DIR / "accuracy_vs_density.jpeg", dpi=150, bbox_inches="tight")

    print(f"\nBEST: {best['density_%']:.2f}% → {best['agreement_%']:.1f}% "
          f"({int(best['parcels_matched'])}/{n_parcels} matched)")
    print(f"saved → {OUT_DIR}")
    print(f"total {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
