"""End-to-end driver for the watershed parcellation + network identification
pipeline.  Runs headless via `run_watershed_parcellation.sh`.

Outputs land under (cohort = parent dir of DENOISED_DIR, e.g. MSC_controls / OUD):
    <PROJECT>/results/<COHORT>/parcel_network/watershed/<SUBJECT>/      (per subject)
    <PROJECT>/results/<COHORT>/parcel_network/watershed/group_average/  (GROUP mode)
        <NAME>_watershed_parcels.dscalar.nii
        <NAME>_watershed_edgemap.dscalar.nii
        <NAME>_parcel_map.dscalar.nii
        <NAME>_parcel_networks.dscalar.nii
        <NAME>_parcel_network_data.npz

The per-hemisphere geodesic-distance matrix (the slow step) is cached to
    cache/distances_<HEMI>_<N>verts_<R>mm.npz
and re-used across subjects since the fs_LR 32k surface is shared.

Configure via env vars (defaults shown in brackets):
    SUBJECT             single subject ID, sub-MSC01..sub-MSC06 [sub-MSC01]
    SUBJECTS            space-separated list (overrides SUBJECT)
    DENOISED_DIR        cohort denoised dir [/scratch/.../data/MSC_controls/denoised]
    METHOD              parcellation algorithm: "watershed" [default] or
                        "gradient" (parcel_creator). Selects the output subtree
                        results/<COHORT>/parcel_network/<METHOD>/. Both share the
                        corr-of-corr → cifti-gradient → smoothing front-end.
    N_SEEDS             corr-of-corr subsample [600]; "all" for full N×N
    NSTEPS              run_watershed threshold levels [400]  (watershed only)
    GRADIENT_STEPNUM    edge-density threshold levels [200]   (gradient only)
    MIN_RADIUS          find_minima radius in hops [3]
    BASIN_QUANTILE      run_watershed_1d thresh_quantile [0.75]
    DIST_MAX_MM         pre-computed distance cap in mm [30]
    INFOMAP_TRIALS      Infomap trials per density [10]
    INFOMAP_SEED        Infomap RNG seed [42]
    OVERWRITE           "true" to re-run subjects with existing outputs [false]
"""

from __future__ import annotations

import gc
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import nibabel as nib

# Make the src/ modules importable when run directly (works with or without
# `pip install -e .`).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import watershed_parcellation as wp
from parcel_network_structure import (
    compute_parcel_timecourses,
    compute_parcel_rsfc,
    run_parcel_infomap_all,
    parcel_consensus_assignment,
    parcel_network_consensus,
    fill_network_map,
    save_parcel_map_cifti,
    parcellate_from_gradient_maps,
)
from netmap import (
    load_template_networks,
    parse_brain_model,
    TEMPLATE_NETWORK_IDS,
    NETWORK_NAMES,
)


# ────────────────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────────────────

from neurox_config import (
    PROJECT_DIR, DATA_DIR, RESULTS_DIR, CACHE_DIR,
    SURF_L, SURF_R, NETWORKS_TEMPLATE as TEMPLATE_NET,
)

DENOISED_DIR = Path(os.environ.get(
    "DENOISED_DIR",
    str(DATA_DIR / "MSC_controls" / "denoised"),
))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Cohort is implied by which denoised dir we point at (data/<cohort>/denoised).
# Outputs land in results/<cohort>/parcel_network/<METHOD>/{<subject>|group_average}.
COHORT        = DENOISED_DIR.parent.name
# METHOD selects the parcellation algorithm and the output subtree:
#   "watershed" (default) → wp.watershed_parcellate (Julia port)
#   "gradient"            → parcel_network_structure.parcellate_from_gradient_maps
# Both share the identical corr-of-corr → cifti-gradient → cifti-smoothing
# front-end, so a group run differs only in the parcellation tail and the
# output directory — the averaged gradient is shared, isolating the algorithm.
METHOD        = (os.environ.get("METHOD", "watershed").strip().lower() or "watershed")
PARCEL_DIR    = RESULTS_DIR / COHORT / "parcel_network" / METHOD
WATERSHED_DIR = PARCEL_DIR   # back-compat alias: out_dir = WATERSHED_DIR / <id>

def _getenv(name, default, cast=str):
    v = os.environ.get(name, "")
    if v == "":
        return default
    if cast is int:
        return int(v)
    if cast is float:
        return float(v)
    return cast(v)


if "SUBJECTS" in os.environ and os.environ["SUBJECTS"].strip():
    SUBJECTS = os.environ["SUBJECTS"].split()
else:
    SUBJECTS = [_getenv("SUBJECT", "sub-MSC01")]

# ── Group-average mode (Gordon 2017 group boundary map) ─────────────────────
# GROUP=true averages the per-member smoothed gradient maps, runs watershed
# once on the average, and identifies networks from the mean per-member parcel
# RSFC.  Members default to the six MSC controls unless SUBJECTS is given.
DEFAULT_MSC_CONTROLS = [f"sub-MSC0{i}" for i in range(1, 7)]
GROUP_MODE = _getenv("GROUP", "false").lower() == "true"
GROUP_ID   = _getenv("GROUP_ID", "group-MSC")
if GROUP_MODE and not (os.environ.get("SUBJECTS", "").strip()):
    SUBJECTS = DEFAULT_MSC_CONTROLS

OVERWRITE       = _getenv("OVERWRITE", "false").lower() == "true"
N_SEEDS_RAW     = _getenv("N_SEEDS", "600")
N_SEEDS         = None if str(N_SEEDS_RAW).lower() == "all" else int(N_SEEDS_RAW)
NSTEPS          = _getenv("NSTEPS",          400, int)
# Gradient method uses its own threshold-level count (gradient_parcellate's
# default = 200), kept separate from the watershed NSTEPS so the group gradient
# parcellation matches the on-disk per-subject gradient pipeline.
GRADIENT_STEPNUM = _getenv("GRADIENT_STEPNUM", 200, int)
MIN_RADIUS_HOPS = _getenv("MIN_RADIUS",      3,   int)
BASIN_QUANTILE  = _getenv("BASIN_QUANTILE",  0.75, float)
DIST_MAX_MM     = _getenv("DIST_MAX_MM",     30.0, float)
PROX_MM         = 30.0
INFOMAP_TRIALS  = _getenv("INFOMAP_TRIALS",  10,  int)
INFOMAP_SEED    = _getenv("INFOMAP_SEED",    42,  int)

DENSITIES       = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]

def _print_config():
    print("=" * 70, flush=True)
    _algo = "gradient (parcel_creator)" if METHOD == "gradient" else "watershed (Julia port)"
    print(f" Pipeline      : Gordon {_algo} parcellation + network mapping")
    print(f" METHOD        : {METHOD}   →  results/{COHORT}/parcel_network/{METHOD}/")
    if GROUP_MODE:
        print(f" Mode          : GROUP-AVERAGE  (id={GROUP_ID})")
        print(f" Members       : {SUBJECTS}")
    else:
        print(f" Subjects      : {SUBJECTS}")
    print(f" Denoised dir  : {DENOISED_DIR}")
    print(f" N_SEEDS       : {N_SEEDS_RAW}  (None → full N×N corr-of-corr)")
    print(f" NSTEPS        : {NSTEPS}      MIN_RADIUS : {MIN_RADIUS_HOPS}")
    print(f" BASIN_QUANT.  : {BASIN_QUANTILE}    DIST_MAX_MM : {DIST_MAX_MM}")
    print(f" Densities     : {DENSITIES[0]*100:.2f}% → {DENSITIES[-1]*100:.2f}%"
          f"  ({len(DENSITIES)} steps)")
    print(f" OVERWRITE     : {OVERWRITE}")
    print("=" * 70, flush=True)


# ────────────────────────────────────────────────────────────────────────────
# One-shot mesh setup (shared across subjects)
# ────────────────────────────────────────────────────────────────────────────

def _setup_meshes(info, dist_max_mm: float):
    """Build & cache the per-hemisphere meshes + distance matrices.

    Returns (mesh_L, mesh_R)."""
    mesh_L = wp.HemisphereMesh(SURF_L, info["L_verts"])
    mesh_R = wp.HemisphereMesh(SURF_R, info["R_verts"])

    cache_L = CACHE_DIR / f"distances_L_{mesh_L.n}verts_{int(dist_max_mm)}mm.npz"
    cache_R = CACHE_DIR / f"distances_R_{mesh_R.n}verts_{int(dist_max_mm)}mm.npz"
    print(f"  L mesh: {mesh_L.n:,} verts   |  R mesh: {mesh_R.n:,} verts", flush=True)

    for label, mesh, cache in (("L", mesh_L, cache_L), ("R", mesh_R, cache_R)):
        if cache.exists():
            print(f"  {label} distances: loading from {cache.name}", flush=True)
        else:
            print(f"  {label} distances: computing (cap {dist_max_mm} mm) …",
                  flush=True)
        t0 = time.time()
        d  = mesh.compute_distances(max_mm=dist_max_mm, cache_path=cache)
        print(f"  {label} distances: {d.nnz:,} pairs   "
              f"({time.time()-t0:.1f}s)", flush=True)

    return mesh_L, mesh_R


# ────────────────────────────────────────────────────────────────────────────
# Per-subject pipeline
# ────────────────────────────────────────────────────────────────────────────

def _find_subject_sessions(subject: str) -> list[Path]:
    # Match both MSC (ses-func01…) and OUD (ses-00, ses-07…) session dirs;
    # the smoothed-dtseries suffix is what actually selects functional runs.
    sub_dir = DENOISED_DIR / subject
    files = sorted(sub_dir.glob(
        "ses-*/*MSCclean_smooth2.55mmsigma.dtseries.nii"
    ))
    return files


def _gradient_pipeline(ts_cort, n_gray, cortex_slice, template_img,
                       n_seeds, sigma_mm=2.55):
    """corr-of-corr → wb_command -cifti-gradient → -cifti-smoothing."""
    print(f"  corr-of-corr (n_seeds={n_seeds or 'all (= N×N)'}) …", flush=True)
    t0 = time.time()
    sim_cort = wp.make_corr_of_corr(ts_cort, n_seeds=n_seeds, fisher_z=True)
    print(f"    {sim_cort.shape}  ({time.time()-t0:.1f}s)", flush=True)

    n_s        = sim_cort.shape[1]
    sim_full   = np.zeros((n_gray, n_s), dtype=np.float32)
    sim_full[cortex_slice] = sim_cort
    del sim_cort; gc.collect()

    print(f"  wb_command -cifti-gradient + -cifti-smoothing (σ={sigma_mm} mm) …",
          flush=True)
    t0 = time.time()
    grad_full = wp.cifti_gradient_and_smooth(
        sim_full, template_img, SURF_L, SURF_R, sigma_mm=sigma_mm
    )
    del sim_full; gc.collect()
    print(f"    grad_full {grad_full.shape}  ({time.time()-t0:.1f}s)", flush=True)
    return grad_full


def _network_identification(parcel_map, n_parcels, ts, template_img,
                            out_dir, subject, rsfc_precomp=None):
    """Assign each parcel to a known network and persist artefacts.

    rsfc_precomp, when given, is a ``(rsfc_z, prox_mask, parcel_size,
    parcel_xyz)`` tuple used for the group-average run, where the parcel RSFC
    matrix is the mean of the per-member matrices rather than derived from a
    single ``ts``.
    """
    if rsfc_precomp is not None:
        rsfc_z, prox_mask, parcel_size, parcel_xyz = rsfc_precomp
        print(f"  using precomputed group-average parcel RSFC "
              f"({rsfc_z.shape[0]} parcels)", flush=True)
        print(f"    zeroed-pair count: {int(prox_mask.sum() / 2):,}", flush=True)
    else:
        print("  parcel timecourses + centroids …", flush=True)
        parcel_tc, parcel_size = compute_parcel_timecourses(ts, parcel_map, n_parcels)
        parcel_xyz = wp.compute_cortical_parcel_centroids(
            parcel_map, template_img, SURF_L, SURF_R,
        )

        print(f"  parcel × parcel RSFC + {PROX_MM} mm proximity mask …", flush=True)
        rsfc_z, prox_mask = compute_parcel_rsfc(
            parcel_tc, parcel_xyz, max_dist_mm=PROX_MM,
        )
        print(f"    zeroed-pair count: {int(prox_mask.sum() / 2):,}", flush=True)

    print(f"  Infomap across {len(DENSITIES)} density thresholds …", flush=True)
    infomap_all = run_parcel_infomap_all(
        rsfc_z, prox_mask, DENSITIES,
        n_trials=INFOMAP_TRIALS, seed=INFOMAP_SEED, silent=True,
    )
    n_comm_lo = len(set(infomap_all[DENSITIES[0]].values()))
    n_comm_hi = len(set(infomap_all[DENSITIES[-1]].values()))
    print(f"    {DENSITIES[0]*100:5.2f}% → {n_comm_lo} communities  |  "
          f"{DENSITIES[-1]*100:5.2f}% → {n_comm_hi} communities", flush=True)

    # ── template profile per parcel (modal group-network label) ──────────
    brain_model     = parse_brain_model(template_img)
    template_labels = load_template_networks(TEMPLATE_NET, brain_model)

    parcel_template = np.zeros(n_parcels, dtype=np.int32)
    for pid in range(1, n_parcels + 1):
        inside = template_labels[parcel_map == pid]
        inside = inside[inside > 0]
        if inside.size:
            vals, counts = np.unique(inside, return_counts=True)
            parcel_template[pid - 1] = int(vals[counts.argmax()])

    # Raw cross-threshold consensus kept only as a diagnostic in the NPZ.
    consensus = parcel_consensus_assignment(infomap_all, n_parcels, DENSITIES)

    # Paper-faithful assignment: per-density template match (with small-network
    # removal) collapsed to the sparsest known-network assignment.
    parcel_network = parcel_network_consensus(
        infomap_all, parcel_template, parcel_size, DENSITIES,
        min_jaccard=0.1, min_network_verts=400,
    )
    print(f"  parcels assigned to a known network: "
          f"{int((parcel_network > 0).sum())}/{n_parcels}", flush=True)

    print(f"  network assignments:", flush=True)
    for nid in sorted({int(n) for n in parcel_network if n != 0}):
        name = NETWORK_NAMES.get(nid, f"net_{nid}")
        print(f"    {nid:3d}  {name:>20s} : "
              f"{int((parcel_network == nid).sum())} parcels", flush=True)

    # ── project to grayordinates + spatially fill (remove <30 mm² pieces,
    #    dilate neighbours) so cortex is covered like the paper ────────────
    vertex_net = np.zeros(template_labels.shape[0], dtype=np.int32)
    for pid in range(1, n_parcels + 1):
        vertex_net[parcel_map == pid] = int(parcel_network[pid - 1])
    print("  filling network map (remove <30 mm² pieces + dilate) …", flush=True)
    vertex_net = fill_network_map(vertex_net, template_img, SURF_L, SURF_R,
                                  min_piece_mm2=30.0)

    # ── persist artefacts ────────────────────────────────────────────────
    save_parcel_map_cifti(
        parcel_map, template_img, out_dir / f"{subject}_parcel_map.dscalar.nii"
    )
    wp.save_parcels_dscalar(
        vertex_net.astype(np.float32), template_img,
        out_dir / f"{subject}_parcel_networks.dscalar.nii",
    )
    np.savez(
        out_dir / f"{subject}_parcel_network_data.npz",
        parcel_map            = parcel_map,
        rsfc_z                = rsfc_z,
        parcel_xyz            = parcel_xyz,
        parcel_size           = parcel_size,
        consensus_communities = consensus,
        parcel_template       = parcel_template,
        parcel_network        = parcel_network,
        densities             = np.asarray(DENSITIES, dtype=np.float32),
    )

    # ── dice overlap with the group network template (on the filled map) ──
    print(f"  Dice overlap vs MSC template:", flush=True)
    print(f"    {'Network':<22s} {'subj_n':>7s}  {'tpl_n':>7s}  {'dice':>6s}",
          flush=True)
    for nid in TEMPLATE_NETWORK_IDS:
        a = vertex_net == nid
        b = template_labels == nid
        if not (a.any() or b.any()):
            continue
        s = a.sum() + b.sum()
        dice = 0.0 if s == 0 else 2 * (a & b).sum() / s
        name = NETWORK_NAMES.get(nid, str(nid))
        print(f"    {name:<22s} {a.sum():>7d}  {b.sum():>7d}  {dice:>6.3f}",
              flush=True)


def process_subject(subject: str, mesh_L, mesh_R) -> bool:
    out_dir = WATERSHED_DIR / subject
    out_dir.mkdir(parents=True, exist_ok=True)

    _pcl_name   = "gradient_parcels" if METHOD == "gradient" else "watershed_parcels"
    out_parcels = out_dir / f"{subject}_{_pcl_name}.dscalar.nii"
    out_network = out_dir / f"{subject}_parcel_networks.dscalar.nii"
    if out_parcels.exists() and out_network.exists() and not OVERWRITE:
        print(f"  {subject}: outputs exist (set OVERWRITE=true to redo). Skipping.",
              flush=True)
        return True

    sessions = _find_subject_sessions(subject)
    if not sessions:
        print(f"  {subject}: no denoised sessions under {DENOISED_DIR}. Skipping.",
              flush=True)
        return False
    print(f"  {subject}: {len(sessions)} session(s) found", flush=True)

    t_sub = time.time()

    # ── 1. load data ─────────────────────────────────────────────────────
    print("  loading + concatenating sessions …", flush=True)
    t0 = time.time()
    ts, template_img = wp.load_and_concat_sessions(sessions)
    info             = wp.parse_brain_model_simple(template_img)
    print(f"    ts {ts.shape}   ({time.time()-t0:.1f}s)", flush=True)

    # ── 2. corr-of-corr + gradient + smoothing ───────────────────────────
    cortex_slice = slice(info["L_slice"].start, info["R_slice"].stop)
    grad_full    = _gradient_pipeline(
        ts[cortex_slice], info["n_gray"], cortex_slice,
        template_img, n_seeds=N_SEEDS,
    )

    # ── 3. parcellation (METHOD selects the algorithm; gradient front-end
    #       is shared) ─────────────────────────────────────────────────────
    if METHOD == "gradient":
        print(f"  parcellate_from_gradient_maps ({METHOD}) …", flush=True)
        t0 = time.time()
        parcel_map, n_parcels = parcellate_from_gradient_maps(
            grad_full, template_img, str(SURF_L), str(SURF_R),
            stepnum=GRADIENT_STEPNUM, verbose=True,
        )
        del grad_full; gc.collect()
        print(f"  {METHOD} parcellation: {n_parcels} parcels "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        wp.save_parcels_dscalar(
            parcel_map.astype(np.float32), template_img,
            out_dir / f"{subject}_gradient_parcels.dscalar.nii",
        )
    else:
        results = {}
        for hemi, mesh, gslice in (
            ("L", mesh_L, info["L_slice"]),
            ("R", mesh_R, info["R_slice"]),
        ):
            print(f"  watershed_parcellate ({hemi}, {mesh.n:,} verts) …", flush=True)
            t0 = time.time()
            grad_h = np.ascontiguousarray(grad_full[gslice])
            out    = wp.watershed_parcellate(
                grad_h, mesh,
                minima_radius   = MIN_RADIUS_HOPS,
                nsteps          = NSTEPS,
                thresh_quantile = BASIN_QUANTILE,
                cleanup         = True, seed = 0, verbose = True,
            )
            results[hemi] = out
            print(f"    {hemi}: {out['n_parcels']} parcels   "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
        del grad_full; gc.collect()

        # ── 4. stitch + save ─────────────────────────────────────────────
        parcel_map = wp.assemble_bilateral_parcellation(
            results["L"]["labels"], results["R"]["labels"], template_img,
        )
        n_parcels = int(parcel_map.max())
        print(f"  bilateral parcellation: {n_parcels} parcels", flush=True)

        wp.save_parcels_dscalar(parcel_map, template_img, out_parcels)
        edgemap_full = np.zeros(info["n_gray"], dtype=np.float32)
        edgemap_full[info["L_slice"]] = results["L"]["edgemap"]
        edgemap_full[info["R_slice"]] = results["R"]["edgemap"]
        wp.save_parcels_dscalar(
            edgemap_full, template_img,
            out_dir / f"{subject}_watershed_edgemap.dscalar.nii",
        )

    # ── 5. network identification ────────────────────────────────────────
    _network_identification(
        parcel_map, n_parcels, ts, template_img, out_dir, subject,
    )

    print(f"  ✓ {subject} done in {(time.time()-t_sub)/60:.1f} min", flush=True)
    return True


# ────────────────────────────────────────────────────────────────────────────
# Group-average pipeline (Gordon 2017 group boundary map)
# ────────────────────────────────────────────────────────────────────────────

def process_group(group_id: str, members, mesh_L, mesh_R) -> bool:
    """Average per-member smoothed gradient maps, parcellate once on the mean
    (METHOD: watershed or gradient), then identify networks from the mean
    per-member parcel RSFC."""
    out_dir = WATERSHED_DIR / "group_average"
    out_dir.mkdir(parents=True, exist_ok=True)

    _pcl_name   = "gradient_parcels" if METHOD == "gradient" else "watershed_parcels"
    out_parcels = out_dir / f"{group_id}_{_pcl_name}.dscalar.nii"
    out_network = out_dir / f"{group_id}_parcel_networks.dscalar.nii"
    if out_parcels.exists() and out_network.exists() and not OVERWRITE:
        print(f"  {group_id}: outputs exist (set OVERWRITE=true to redo). Skipping.",
              flush=True)
        return True

    t_grp = time.time()

    # ── 1. per-member gradient → average boundary map ─────────────────────
    grad_sum     = None
    template_img = None
    info         = None
    used_members = []
    for sub in members:
        sessions = _find_subject_sessions(sub)
        if not sessions:
            print(f"  {sub}: no denoised sessions — excluded from group", flush=True)
            continue
        print(f"\n  ── {sub}: {len(sessions)} session(s) → gradient ──", flush=True)
        ts, t_img = wp.load_and_concat_sessions(sessions)
        if template_img is None:
            template_img = t_img
            info         = wp.parse_brain_model_simple(template_img)
        cortex_slice = slice(info["L_slice"].start, info["R_slice"].stop)
        grad_full = _gradient_pipeline(
            ts[cortex_slice], info["n_gray"], cortex_slice,
            template_img, n_seeds=N_SEEDS,
        )
        if grad_sum is None:
            grad_sum = grad_full.astype(np.float64)
        else:
            grad_sum += grad_full
        used_members.append(sub)
        del ts, grad_full; gc.collect()

    n_used = len(used_members)
    if n_used == 0:
        print(f"  {group_id}: no members with data — aborting", flush=True)
        return False

    grad_group = (grad_sum / n_used).astype(np.float32)
    del grad_sum; gc.collect()
    print(f"\n  averaged gradient over {n_used} members: {used_members}", flush=True)

    # ── 2. parcellate the group-average gradient (METHOD selects algorithm) ─
    if METHOD == "gradient":
        print(f"  parcellate_from_gradient_maps ({METHOD}, group) …", flush=True)
        t0 = time.time()
        parcel_map, n_parcels = parcellate_from_gradient_maps(
            grad_group, template_img, str(SURF_L), str(SURF_R),
            stepnum=GRADIENT_STEPNUM, verbose=True,
        )
        del grad_group; gc.collect()
        print(f"  {METHOD} parcellation: {n_parcels} parcels "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        wp.save_parcels_dscalar(
            parcel_map.astype(np.float32), template_img, out_parcels,
        )
    else:
        results = {}
        for hemi, mesh, gslice in (
            ("L", mesh_L, info["L_slice"]),
            ("R", mesh_R, info["R_slice"]),
        ):
            print(f"  watershed_parcellate ({hemi}, {mesh.n:,} verts) …", flush=True)
            t0     = time.time()
            grad_h = np.ascontiguousarray(grad_group[gslice])
            out    = wp.watershed_parcellate(
                grad_h, mesh,
                minima_radius   = MIN_RADIUS_HOPS,
                nsteps          = NSTEPS,
                thresh_quantile = BASIN_QUANTILE,
                cleanup         = True, seed = 0, verbose = True,
            )
            results[hemi] = out
            print(f"    {hemi}: {out['n_parcels']} parcels   "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
        del grad_group; gc.collect()

        # ── 3. stitch + save ──────────────────────────────────────────────
        parcel_map = wp.assemble_bilateral_parcellation(
            results["L"]["labels"], results["R"]["labels"], template_img,
        )
        n_parcels = int(parcel_map.max())
        print(f"  bilateral parcellation: {n_parcels} parcels", flush=True)

        wp.save_parcels_dscalar(parcel_map, template_img, out_parcels)
        edgemap_full = np.zeros(info["n_gray"], dtype=np.float32)
        edgemap_full[info["L_slice"]] = results["L"]["edgemap"]
        edgemap_full[info["R_slice"]] = results["R"]["edgemap"]
        wp.save_parcels_dscalar(
            edgemap_full, template_img,
            out_dir / f"{group_id}_watershed_edgemap.dscalar.nii",
        )

    # ── 4. mean per-member parcel RSFC (Fisher-z average) ─────────────────
    print("  parcel centroids (group parcellation) …", flush=True)
    parcel_xyz = wp.compute_cortical_parcel_centroids(
        parcel_map, template_img, SURF_L, SURF_R,
    )
    rsfc_sum    = None
    prox_mask   = None
    parcel_size = None
    for sub in used_members:
        ts, _            = wp.load_and_concat_sessions(_find_subject_sessions(sub))
        parcel_tc, psize = compute_parcel_timecourses(ts, parcel_map, n_parcels)
        rsfc_z_sub, pmask = compute_parcel_rsfc(
            parcel_tc, parcel_xyz, max_dist_mm=PROX_MM,
        )
        if rsfc_sum is None:
            rsfc_sum    = rsfc_z_sub.astype(np.float64)
            prox_mask   = pmask           # depends only on (fixed) parcel_xyz
            parcel_size = psize           # depends only on (fixed) parcel_map
        else:
            rsfc_sum += rsfc_z_sub
        print(f"    {sub}: parcel RSFC accumulated", flush=True)
        del ts, parcel_tc, rsfc_z_sub; gc.collect()
    rsfc_z = (rsfc_sum / n_used).astype(np.float32)
    del rsfc_sum; gc.collect()

    # ── 5. network identification on the averaged RSFC ────────────────────
    _network_identification(
        parcel_map, n_parcels, None, template_img, out_dir, group_id,
        rsfc_precomp=(rsfc_z, prox_mask, parcel_size, parcel_xyz),
    )

    print(f"  ✓ {group_id} done in {(time.time()-t_grp)/60:.1f} min", flush=True)
    return True


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    _print_config()

    # Discover template img from the first subject to set up shared meshes.
    first_sessions = []
    for sub in SUBJECTS:
        first_sessions = _find_subject_sessions(sub)
        if first_sessions:
            break
    if not first_sessions:
        print("ERROR: no denoised sessions found for any requested subject.",
              file=sys.stderr)
        return 2

    template_img = nib.load(str(first_sessions[0]))
    info         = wp.parse_brain_model_simple(template_img)
    print("\n── setup meshes + cached distances ─────────────────────────────────",
          flush=True)
    mesh_L, mesh_R = _setup_meshes(info, DIST_MAX_MM)

    if GROUP_MODE:
        print(f"\n── GROUP {GROUP_ID} ({SUBJECTS}) ───────────────────────────────",
              flush=True)
        try:
            ok = process_group(GROUP_ID, SUBJECTS, mesh_L, mesh_R)
        except Exception as e:
            print(f"  ✗ {GROUP_ID} FAILED: {e}", flush=True)
            traceback.print_exc()
            ok = False
        print("\n" + "=" * 70, flush=True)
        print(f" Finished at  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f" Group {GROUP_ID}: {'OK' if ok else 'FAIL'}")
        print("=" * 70, flush=True)
        return 0 if ok else 1

    n_done = 0
    n_fail = 0
    for sub in SUBJECTS:
        print(f"\n── {sub} ───────────────────────────────────────────────────",
              flush=True)
        try:
            ok = process_subject(sub, mesh_L, mesh_R)
        except Exception as e:
            print(f"  ✗ {sub} FAILED: {e}", flush=True)
            traceback.print_exc()
            ok = False
        n_done += int(bool(ok))
        n_fail += int(not ok)

    print("\n" + "=" * 70, flush=True)
    print(f" Finished at  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" Subjects OK  : {n_done}")
    print(f" Subjects FAIL: {n_fail}")
    print("=" * 70, flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
