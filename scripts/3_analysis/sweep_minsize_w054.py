#!/usr/bin/env python3
"""Accuracy vs density for several merge_small_parcels `minsize` values,
holding remove_weak_boundaries threshold = 0.54, over the 12 original densities.

Builds one watershed parcellation per minsize from the cached group edge map,
de-duplicates identical parcellations (minsize is often a no-op once the
weak-boundary merge has run), then loads each member's timeseries ONCE and
computes the group-average parcel RSFC for every unique parcellation in a
single pass.  Finally sweeps Infomap template-accuracy per parcellation.
"""
import sys, time
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import watershed_parcellation as wp
from parcel_network_structure import (
    compute_parcel_timecourses, compute_parcel_rsfc, run_parcel_infomap_all,
    fill_network_map, _remove_small_parcel_communities,
    _match_communities_to_template,
)
from netmap import load_template_networks, parse_brain_model
# The driver lives in scripts/2_mapping/ — add it to the path to import it.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2_mapping"))
import run_watershed_parcellation as drv

from neurox_config import RESULTS_DIR, CACHE_DIR, SURF_L, SURF_R
GA_DIR  = RESULTS_DIR / "MSC_controls/parcel_network/watershed/group_average"
EDGEMAP = GA_DIR / "group-MSC_watershed_edgemap.dscalar.nii"
OUT_DIR = RESULTS_DIR / "MSC_controls/parcel_network/watershed/minsize_sweep_w054"
TEMPLATE_NET = drv.TEMPLATE_NET

WEAK_THRESH = 0.54
BASIN_Q     = 0.75
PROX_MM     = drv.PROX_MM
INFOMAP_TRIALS = drv.INFOMAP_TRIALS
INFOMAP_SEED   = drv.INFOMAP_SEED
MEMBERS     = drv.DEFAULT_MSC_CONTROLS
MINSIZES    = [30, 100, 200, 400]
DENSITIES   = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020,
               0.025, 0.030, 0.035, 0.040, 0.045, 0.050]


def parcellate_hemi(edgemap_h, mesh, minsize):
    initial = wp.run_watershed_1d(edgemap_h, mesh, thresh_quantile=BASIN_Q, seed=0)
    labels  = initial.copy()
    wp.remove_weak_boundaries(labels, edgemap_h, mesh, threshold=WEAK_THRESH, radius=30.0)
    wp.merge_small_parcels   (labels, edgemap_h, mesh, minsize=minsize, radius=30.0)
    wp.threshold_high_edges  (labels, edgemap_h, mesh, threshold=0.9)
    wp.merge_small_parcels   (labels, edgemap_h, mesh, minsize=minsize, radius=30.0)
    wp.threshold_high_edges  (labels, edgemap_h, mesh, threshold=0.9)
    wp.remove_articulation_points(labels, mesh, minsize=4)
    wp.remove_small_parcels (labels, minsize=10)
    return wp.renumber(labels)


def accuracy_sweep(parcel_map, rsfc_z, parcel_xyz, parcel_size, img,
                   template_labels, tpl_mask, tpl_n):
    n_parcels = int(parcel_map.max())
    prox_mask = np.zeros((n_parcels, n_parcels), dtype=bool)
    pairs = cKDTree(parcel_xyz).query_pairs(PROX_MM, output_type="ndarray")
    if len(pairs):
        prox_mask[pairs[:, 0], pairs[:, 1]] = True
        prox_mask[pairs[:, 1], pairs[:, 0]] = True
    np.fill_diagonal(prox_mask, True)

    parcel_template = np.zeros(n_parcels, dtype=np.int32)
    for pid in range(1, n_parcels + 1):
        inside = template_labels[parcel_map == pid]
        inside = inside[inside > 0]
        if inside.size:
            vals, cnts = np.unique(inside, return_counts=True)
            parcel_template[pid - 1] = int(vals[cnts.argmax()])

    infomap_all = run_parcel_infomap_all(rsfc_z, prox_mask, DENSITIES,
                                         n_trials=INFOMAP_TRIALS, seed=INFOMAP_SEED,
                                         silent=True)
    rows = []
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
        rows.append({"density": d, "density_%": round(d*100, 2),
                     "parcels_matched": int((matched > 0).sum()),
                     "agreement_%": round(pct, 2)})
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    img  = nib.load(str(EDGEMAP))
    edge = np.asarray(img.get_fdata()).ravel().astype(np.float32)
    info = wp.parse_brain_model_simple(img)
    L_sl, R_sl = info["L_slice"], info["R_slice"]
    mesh_L = wp.HemisphereMesh(SURF_L, info["L_verts"])
    mesh_R = wp.HemisphereMesh(SURF_R, info["R_verts"])
    mesh_L.compute_distances(30.0, CACHE_DIR / f"distances_L_{mesh_L.n}verts_30mm.npz")
    mesh_R.compute_distances(30.0, CACHE_DIR / f"distances_R_{mesh_R.n}verts_30mm.npz")
    edge_L = np.ascontiguousarray(edge[L_sl])
    edge_R = np.ascontiguousarray(edge[R_sl])

    # ── build one parcellation per minsize; de-duplicate identical maps ────
    print("building parcellations …", flush=True)
    unique = []   # list of dicts: {map, n, members:[minsize,...]}
    for ms in MINSIZES:
        t0 = time.time()
        pm = wp.assemble_bilateral_parcellation(
            parcellate_hemi(edge_L, mesh_L, ms),
            parcellate_hemi(edge_R, mesh_R, ms), img)
        n = int(pm.max())
        dup = next((u for u in unique if u["n"] == n and np.array_equal(u["map"], pm)), None)
        if dup is None:
            unique.append({"map": pm, "n": n, "members": [ms]})
            tag = "NEW"
        else:
            dup["members"].append(ms); tag = f"== minsize {dup['members'][0]}"
        print(f"  minsize {ms:4d} → {n} parcels  [{tag}]  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n{len(unique)} unique parcellation(s) from {len(MINSIZES)} minsize values", flush=True)

    # ── per unique parcellation: centroids + RSFC accumulators ─────────────
    for u in unique:
        u["xyz"]  = wp.compute_cortical_parcel_centroids(u["map"], img, SURF_L, SURF_R)
        u["rsfc"] = None; u["psize"] = None

    # load each member's timeseries ONCE, feed all unique parcellations
    for sub in MEMBERS:
        sessions = drv._find_subject_sessions(sub)
        if not sessions:
            print(f"  {sub}: no sessions — skipped", flush=True); continue
        ts, _ = wp.load_and_concat_sessions(sessions)
        for u in unique:
            ptc, psize = compute_parcel_timecourses(ts, u["map"], u["n"])
            rz, _      = compute_parcel_rsfc(ptc, u["xyz"], max_dist_mm=PROX_MM)
            if u["rsfc"] is None:
                u["rsfc"], u["psize"] = rz.astype(np.float64), psize
            else:
                u["rsfc"] += rz
        print(f"  {sub}: RSFC accumulated for {len(unique)} parcellation(s)", flush=True)
        del ts
    for u in unique:
        u["rsfc"] = (u["rsfc"] / len(MEMBERS)).astype(np.float32)

    # ── template + accuracy sweep per unique parcellation ──────────────────
    template_labels = load_template_networks(TEMPLATE_NET, parse_brain_model(img))
    tpl_mask = template_labels > 0
    tpl_n    = int(tpl_mask.sum())

    fig, ax = plt.subplots(figsize=(8, 5))
    summary = []
    for u in unique:
        df = accuracy_sweep(u["map"], u["rsfc"], u["xyz"], u["psize"], img,
                            template_labels, tpl_mask, tpl_n)
        label_ms = "/".join(str(m) for m in u["members"])
        csv = OUT_DIR / f"accuracy_minsize_{label_ms.replace('/', '-')}_n{u['n']}.csv"
        df.to_csv(csv, index=False)
        best = df.loc[df["agreement_%"].idxmax()]
        summary.append((label_ms, u["n"], best["density_%"], best["agreement_%"]))
        ax.plot(df["density_%"], df["agreement_%"], "o-",
                label=f"minsize {label_ms}  ({u['n']} parcels)")
        print(f"\nminsize {label_ms} ({u['n']} parcels):", flush=True)
        for _, r in df.iterrows():
            print(f"  {r['density_%']:5.2f}%: {int(r['parcels_matched']):3d} matched, "
                  f"{r['agreement_%']:5.1f}%", flush=True)

    ax.set_xlabel("Infomap edge density (%)"); ax.set_ylabel("template-vertex agreement (%)")
    ax.set_title("watershed (weak_thr=0.54): accuracy vs density by minsize")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(OUT_DIR / "accuracy_vs_density_by_minsize.jpeg", dpi=150, bbox_inches="tight")

    print("\n=== summary (best density per minsize) ===")
    for label_ms, n, bd, ba in summary:
        print(f"  minsize {label_ms:>9s}  {n:4d} parcels  →  best {bd:.2f}% = {ba:.1f}%")
    print(f"\nsaved → {OUT_DIR}")
    print(f"total {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
