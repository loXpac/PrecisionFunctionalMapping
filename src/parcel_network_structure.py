"""
Parcel-wise network structure analysis
Gordon et al. 2017, following Power et al. 2011

Pipeline
--------
1. Gradient-based parcellation (subject-specific, ~600 parcels)
   - Pearson correlation between all grayordinate timecourses
   - Edge strength = L2 distance between connectivity profiles of adjacent surface vertices
   - Watershed segmentation on the resulting gradient map
   - Merge parcels whose shared boundary is below the 50th percentile of all boundary strengths
2. Parcel timecourses (mean timecourse within each parcel)
3. Parcel-to-parcel RSFC matrix (Pearson + Fisher-z; local pairs zeroed within 30 mm)
4. Infomap community detection at density range 0.3%–5.0%
5. Consensus network assignment across density thresholds
6. Graph metrics: modularity, global efficiency, participation coefficient (via BCT)
7. Spring-embedded plot visualization (networkx spring_layout)

Required: pip install gdist infomap bct networkx matplotlib nibabel scipy numpy
"""

import heapq
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
import sys as _sys
if not any(m in _sys.modules for m in ("ipykernel", "IPython.core.interactiveshell")):
    matplotlib.use("Agg")
del _sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import nibabel as nib
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

try:
    from infomap import Infomap as _Infomap
except ImportError:
    _Infomap = None

try:
    import bct
except ImportError:
    bct = None

# Re-use helpers from the vertex-wise module
from netmap import (
    parse_brain_model,
    compute_correlation_matrix,
    load_and_concat_sessions,
    TEMPLATE_NETWORK_IDS,
)

# Connectome Workbench location — configurable via WB_COMMAND env var (.env).
from neurox_config import WB_COMMAND

# ── Network color palette (14 MSC networks + unknown) ─────────────────────────
# Keys match Infomap community IDs after consensus assignment.
# Update with your own palette if needed.
NETWORK_COLORS = {
    1:  "#e41a1c",   # Default
    2:  "#377eb8",   # Lateral Visual
    3:  "#4daf4a",   # Motor / Somatomotor
    4:  "#984ea3",   # Cingulo-Opercular
    5:  "#ff7f00",   # Fronto-Parietal
    6:  "#a65628",   # Dorsal Attention
    7:  "#f781bf",   # Ventral Attention
    8:  "#999999",   # Salience
    9:  "#a6cee3",   # Parietal Memory
    10: "#b2df8a",   # Contextual Association
    11: "#1f78b4",   # Medial Visual
    12: "#33a02c",   # Motor Foot
    13: "#fb9a99",   # Auditory
    14: "#fdbf6f",   # (extra)
    0:  "#cccccc",   # unassigned
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  MSC-faithful gradient parcellation  (Gordon et al. 2017)
#
# Steps match surface_parcellation_singlesub.m + parcel_creator_cifti.m:
#   a) Corr-of-corr similarity maps   (paircorr_mod + FisherTransform)
#   b) Per-triangle surface gradient  (wb_command -cifti-gradient equivalent)
#   c) Geodesic Gaussian smoothing    σ = 2.55 mm
#   d) Per-seed 3-hop minima + 200-level threshold watershed  (parallel via numba)
#   e) Edge density = fraction of seeds where vertex is a border
#   f) parcel_creator_cifti: watershed on edge density + 5-step merge/clean pipeline
# ═══════════════════════════════════════════════════════════════════════════════

try:
    import numba as _numba
    _HAS_NUMBA = True
except ImportError:
    _numba    = None
    _HAS_NUMBA = False


# ── a) Correlation-of-correlations ───────────────────────────────────────────

def _paircorr(A, B):
    """Pearson r between rows of A (n_A, d) and rows of B (n_B, d) → (n_A, n_B).
    Matches MATLAB paircorr_mod operating on the transposed matrices."""
    Ac = A - A.mean(axis=1, keepdims=True)
    Bc = B - B.mean(axis=1, keepdims=True)
    na = np.sqrt((Ac * Ac).sum(axis=1, keepdims=True)).clip(min=1e-10)
    nb = np.sqrt((Bc * Bc).sum(axis=1, keepdims=True)).clip(min=1e-10)
    return (Ac @ Bc.T) / (na * nb.T)


def _corr_of_corr(corr_z, subsample=100, rng_seed=42):
    """MSC step 1: for each vertex correlate its FC profile against
    n_gray/subsample random seed profiles, Fisher-z the result.
    Returns (n_gray, n_seeds) float32."""
    n       = corr_z.shape[0]
    n_seeds = max(1, round(n / subsample))
    rng     = np.random.default_rng(rng_seed)
    ridx    = rng.permutation(n)[:n_seeds]

    # Single GEMM — corr_z is (n_gray, n_gray) ~33 GB; batching it forces
    # repeated full reads of the matrix and is 3-5× slower on this step.
    Af  = corr_z.astype(np.float32)
    Ac  = Af - Af.mean(axis=1, keepdims=True)
    na  = np.sqrt((Ac * Ac).sum(axis=1, keepdims=True)).clip(min=1e-10)
    Bs  = Af[ridx]
    Bc  = Bs - Bs.mean(axis=1, keepdims=True)
    nb  = np.sqrt((Bc * Bc).sum(axis=1, keepdims=True)).clip(min=1e-10)
    r   = (Ac @ Bc.T) / (na * nb.T)
    np.clip(r, -0.999, 0.999, out=r)
    return np.arctanh(r)


# ── b) Surface mesh helpers ───────────────────────────────────────────────────

def _build_local_mesh(surf_path, vertex_indices):
    """Return (tri_local, local_verts_mm) for triangles fully inside vertex_indices.
    tri_local  : (n_tri, 3) int32 – indices into the local vertex array
    local_verts: (n_local, 3) float32 – mm coordinates in local order"""
    surf      = nib.load(str(surf_path))
    verts_mm  = surf.darrays[0].data    # (n_total, 3)
    triangles = surf.darrays[1].data    # (n_tri_total, 3)

    idx_set    = {int(v) for v in vertex_indices}
    idx_to_loc = {int(v): i for i, v in enumerate(vertex_indices)}

    tris = []
    for tri in triangles:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if i0 in idx_set and i1 in idx_set and i2 in idx_set:
            tris.append([idx_to_loc[i0], idx_to_loc[i1], idx_to_loc[i2]])

    tri_local   = np.array(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    local_verts = verts_mm[list(vertex_indices)].astype(np.float32)
    return tri_local, local_verts


def _local_adj_csr(tri_local, n_local):
    """Symmetric 1-hop CSR adjacency from triangle list."""
    seen = set()
    rows, cols = [], []
    for tri in tri_local:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            u, v = int(tri[a]), int(tri[b])
            if (u, v) not in seen:
                seen.add((u, v)); seen.add((v, u))
                rows += [u, v]; cols += [v, u]
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_local, n_local))


def _full_surface_adj_csr(surf_path, cifti_verts):
    """1-hop adjacency for CIFTI vertices using ALL surface triangles.

    Unlike _local_adj_csr (which drops triangles that touch the medial wall),
    this includes edges between CIFTI-vertex pairs in every triangle — matching
    MATLAB's cifti_neighbors.m topology.  Vertices near the medial wall get the
    correct number of CIFTI neighbours, so fewer false local minima form there.
    """
    surf      = nib.load(str(surf_path))
    triangles = surf.darrays[1].data          # (n_tri, 3)

    idx_set    = {int(v) for v in cifti_verts}
    idx_to_loc = {int(v): i for i, v in enumerate(cifti_verts)}
    n_local    = len(cifti_verts)

    seen = set()
    rows, cols = [], []
    for tri in triangles:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        local = []
        if i0 in idx_set: local.append(idx_to_loc[i0])
        if i1 in idx_set: local.append(idx_to_loc[i1])
        if i2 in idx_set: local.append(idx_to_loc[i2])
        for ai in range(len(local)):
            for bi in range(ai + 1, len(local)):
                a, b = local[ai], local[bi]
                if (a, b) not in seen:
                    seen.add((a, b)); seen.add((b, a))
                    rows += [a, b]; cols += [b, a]

    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_local, n_local))


def _nhop_adj_csr(adj_csr, nhops=3):
    """Within-n-hop adjacency (binary CSR, diagonal zeroed).
    A_nhop[i,j] = 1  iff j is reachable from i in ≤ nhops steps."""
    A  = adj_csr.astype(np.float32)
    Ak = A.copy()
    reach = A.copy()
    for _ in range(nhops - 1):
        Ak    = Ak.dot(A)
        reach = reach + Ak
    reach = (reach > 0).astype(np.float32)
    reach.setdiag(0)
    reach.eliminate_zeros()
    return reach.tocsr()


# ── c) Per-triangle surface gradient ─────────────────────────────────────────

def _surface_gradient_maps(sim_maps, local_verts, tri_local, batch=32):
    """Compute gradient magnitude of every sim_map column on the surface mesh.

    Uses the standard FEM per-triangle formula:
        grad(f) = [(f1-f0)*cross(e2,n) + (f2-f0)*cross(n,e1)] / |n|²
    where e1=v1-v0, e2=v2-v0, n=cross(e1,e2).

    Returns (n_local, n_seeds) float32 – per-vertex per-seed gradient magnitude,
    area-weighted averaged over incident triangles (matches wb_command -cifti-gradient)."""
    n_local = sim_maps.shape[0]
    n_seeds = sim_maps.shape[1]

    p0 = local_verts[tri_local[:, 0]].astype(np.float64)   # (n_tri, 3)
    p1 = local_verts[tri_local[:, 1]].astype(np.float64)
    p2 = local_verts[tri_local[:, 2]].astype(np.float64)

    e1     = p1 - p0
    e2     = p2 - p0
    normal = np.cross(e1, e2)                               # (n_tri, 3)
    normsq = (normal * normal).sum(axis=1)                  # (n_tri,) = 4A²
    areas  = 0.5 * np.sqrt(normsq)                         # (n_tri,)
    valid  = normsq > 1e-14

    # Cross-product vectors (independent of f) for gradient formula
    c_e2_n = np.cross(e2, normal)                           # (n_tri, 3)
    c_n_e1 = np.cross(normal, e1)                           # (n_tri, 3)

    result   = np.zeros((n_local, n_seeds), dtype=np.float64)
    area_sum = np.zeros(n_local, dtype=np.float64)
    for vi in range(3):
        np.add.at(area_sum, tri_local[:, vi], np.where(valid, areas, 0.0))

    ns = normsq[:, None] + 1e-30                            # (n_tri, 1)

    try:
        from tqdm import tqdm as _tqdm
        _batches = _tqdm(range(0, n_seeds, batch), desc="    gradient batches",
                         unit="batch", leave=False)
    except ImportError:
        _batches = range(0, n_seeds, batch)

    for s0 in _batches:
        s1  = min(s0 + batch, n_seeds)
        F   = sim_maps[:, s0:s1].astype(np.float64)         # (n_local, b)
        f0  = F[tri_local[:, 0]]                            # (n_tri, b)
        df1 = F[tri_local[:, 1]] - f0
        df2 = F[tri_local[:, 2]] - f0

        gx  = (df1 * c_e2_n[:, 0:1] + df2 * c_n_e1[:, 0:1]) / ns
        gy  = (df1 * c_e2_n[:, 1:2] + df2 * c_n_e1[:, 1:2]) / ns
        gz  = (df1 * c_e2_n[:, 2:3] + df2 * c_n_e1[:, 2:3]) / ns
        mag = np.where(valid[:, None], np.sqrt(gx*gx + gy*gy + gz*gz), 0.0)

        weighted = mag * areas[:, None]                     # (n_tri, b)
        for vi in range(3):
            np.add.at(result[:, s0:s1], tri_local[:, vi], weighted)

    mask = area_sum > 0
    result[mask] /= area_sum[mask, None]
    return result.astype(np.float32)


# ── d) Geodesic Gaussian smoothing (σ = 2.55 mm) ────────────────────────────

def _mesh_smooth_gaussian(maps, tri_local, local_verts, sigma_mm):
    """One-pass edge-length Gaussian weighted smoothing (wb_command -cifti-smoothing σ).
    maps: (n_local, n_maps) float32 → same shape."""
    n_local = maps.shape[0]
    seen    = set()
    rows, cols, weights = [], [], []
    for tri in tri_local:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            u, v = int(tri[a]), int(tri[b])
            if (u, v) not in seen:
                seen.add((u, v)); seen.add((v, u))
                d = float(np.linalg.norm(local_verts[u].astype(np.float64)
                                         - local_verts[v].astype(np.float64)))
                w = float(np.exp(-d * d / (2.0 * sigma_mm * sigma_mm)))
                rows    += [u, v]
                cols    += [v, u]
                weights += [w, w]

    W        = sparse.csr_matrix((np.array(weights, np.float32), (rows, cols)),
                                  shape=(n_local, n_local))
    W        = W + sparse.eye(n_local, dtype=np.float32)    # self-weight
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    D        = sparse.diags(1.0 / row_sums)
    W        = D.dot(W)
    return W.dot(maps.astype(np.float64)).astype(np.float32)


# ── e) Per-seed watershed → edge density  (numba-parallel) ───────────────────

if _HAS_NUMBA:
    @_numba.njit(parallel=True, cache=True)
    def _watershed_parallel(grad_maps, adj_ptr, adj_arr,
                            nhop_ptr, nhop_arr, stepnum):
        """Run independent watershed on each seed column of grad_maps.

        grad_maps : (n_verts, n_seeds) float32  – smoothed gradient maps
        adj_ptr/arr  : CSR 1-hop adjacency (for watershed flooding)
        nhop_ptr/arr : CSR 3-hop adjacency (for minima detection)
        stepnum   : number of threshold levels (200 matches MSC)

        Returns (n_verts,) float32 – fraction of seeds where vertex is a border.
        """
        n_verts = grad_maps.shape[0]
        n_seeds = grad_maps.shape[1]
        is_border = np.zeros((n_verts, n_seeds), dtype=_numba.boolean)

        for s in _numba.prange(n_seeds):
            gmap = grad_maps[:, s]

            # 3-hop minima: vertex v is minimum iff gmap[v] < ALL 3-hop neighbours
            minima = np.zeros(n_verts, dtype=_numba.boolean)
            for v in range(n_verts):
                p0 = nhop_ptr[v]; p1 = nhop_ptr[v + 1]
                if p0 == p1:
                    continue
                gv     = gmap[v]
                is_min = True
                for k in range(p0, p1):
                    if gv >= gmap[nhop_arr[k]]:
                        is_min = False
                        break
                minima[v] = is_min

            # Assign unique 1-based labels to minima (deterministic order)
            label = np.zeros(n_verts, dtype=_numba.int32)
            lbl   = _numba.int32(1)
            for v in range(n_verts):
                if minima[v]:
                    label[v] = lbl
                    lbl     += _numba.int32(1)

            # 200-level threshold flooding
            wzone = np.zeros(n_verts, dtype=_numba.boolean)
            minh  = gmap[0]; maxh = gmap[0]
            for v in range(1, n_verts):
                if gmap[v] < minh: minh = gmap[v]
                if gmap[v] > maxh: maxh = gmap[v]
            step_size = ((maxh - minh) / _numba.float32(stepnum)
                         if maxh > minh else _numba.float32(1e-6))

            for i_step in range(stepnum + 1):
                thresh = minh + _numba.float32(i_step) * step_size
                for v in range(n_verts):
                    if gmap[v] >= thresh or label[v] != 0 or wzone[v]:
                        continue
                    min_lab = _numba.int32(2147483647)
                    max_lab = _numba.int32(-1)
                    for k in range(adj_ptr[v], adj_ptr[v + 1]):
                        lb = label[adj_arr[k]]
                        if lb > 0:
                            if lb < min_lab: min_lab = lb
                            if lb > max_lab: max_lab = lb
                    if min_lab == _numba.int32(2147483647):
                        continue
                    if min_lab != max_lab:
                        wzone[v] = True
                    else:
                        label[v] = min_lab

            for v in range(n_verts):
                if label[v] == 0:
                    is_border[v, s] = True

        # Serial reduction → edge density
        edge_density = np.zeros(n_verts, dtype=np.float32)
        for v in range(n_verts):
            cnt = _numba.float32(0.0)
            for s in range(n_seeds):
                if is_border[v, s]:
                    cnt += _numba.float32(1.0)
            edge_density[v] = cnt / _numba.float32(n_seeds)
        return edge_density

else:
    def _watershed_parallel(grad_maps, adj_ptr, adj_arr,
                            nhop_ptr, nhop_arr, stepnum):
        """Pure-numpy fallback: single-pass on mean gradient (no numba)."""
        n_verts = grad_maps.shape[0]
        mean_g  = grad_maps.mean(axis=1).astype(np.float32)

        # 1-hop minima
        label   = np.zeros(n_verts, dtype=np.int32)
        lbl     = 1
        for v in range(n_verts):
            nbrs = adj_arr[adj_ptr[v]:adj_ptr[v + 1]]
            if len(nbrs) and mean_g[v] < mean_g[nbrs].min():
                label[v] = lbl; lbl += 1

        minh      = float(mean_g.min()); maxh = float(mean_g.max())
        step_size = (maxh - minh) / stepnum if maxh > minh else 1e-6
        wzone     = np.zeros(n_verts, dtype=bool)

        for i_step in range(stepnum + 1):
            thresh = minh + i_step * step_size
            for v in range(n_verts):
                if mean_g[v] >= thresh or label[v] != 0 or wzone[v]:
                    continue
                nbs = adj_arr[adj_ptr[v]:adj_ptr[v + 1]]
                lbs = label[nbs]
                lbs = lbs[lbs > 0]
                if len(lbs) == 0:
                    continue
                if lbs.min() != lbs.max():
                    wzone[v] = True
                else:
                    label[v] = int(lbs[0])

        edge_density            = np.zeros(n_verts, dtype=np.float32)
        edge_density[label == 0] = 1.0
        return edge_density


def _compute_edge_density(grad_maps, adj_csr, nhop_adj_csr, stepnum=200):
    """Wrap _watershed_parallel with the required CSR arrays."""
    adj_ptr  = adj_csr.indptr.astype(np.int32)
    adj_arr  = adj_csr.indices.astype(np.int32)
    nhop_ptr = nhop_adj_csr.indptr.astype(np.int32)
    nhop_arr = nhop_adj_csr.indices.astype(np.int32)
    return _watershed_parallel(
        np.ascontiguousarray(grad_maps, dtype=np.float32),
        adj_ptr, adj_arr, nhop_ptr, nhop_arr, np.int32(stepnum),
    )


# ── f) parcel_creator_cifti: 5-step merge + clean pipeline ───────────────────

def _pairwise_borders(label, adj_csr):
    """For each border vertex (label==0), record which pair of parcel labels it
    separates. Returns dict (pi,pj)->np.ndarray of border-vertex indices.

    Matches MATLAB pairwise_border_verts: vertex is counted only when it has
    exactly 2 distinct parcel neighbours AND more than 2 total labeled neighbours
    (length(watershedneighbors)==2 && length(borderneighvals)>2)."""
    adj     = adj_csr.tocsr()
    borders = defaultdict(list)
    bverts  = np.where(label == 0)[0]
    for bv in bverts:
        nbr_lab_all = []
        for nb in adj.indices[adj.indptr[bv]:adj.indptr[bv + 1]]:
            lb = int(label[nb])
            if lb > 0:
                nbr_lab_all.append(lb)
        distinct = set(nbr_lab_all)
        if len(distinct) == 2 and len(nbr_lab_all) > 2:
            pi, pj = sorted(distinct)
            borders[(pi, pj)].append(bv)
    return {k: np.asarray(v, dtype=np.int32) for k, v in borders.items()}


def _remove_merged_borders(label, adj_csr):
    """Re-absorb border vertices (label==0) that are now entirely surrounded
    by a single parcel (their parcel neighbours all agree on one label)."""
    adj     = adj_csr.tocsr()
    changed = True
    label   = label.copy()
    while changed:
        changed = False
        for bv in np.where(label == 0)[0]:
            nb_labs = set()
            for nb in adj.indices[adj.indptr[bv]:adj.indptr[bv + 1]]:
                lb = int(label[nb])
                if lb > 0:
                    nb_labs.add(lb)
            if len(nb_labs) == 1:
                label[bv] = nb_labs.pop()
                changed   = True
    return label


def _discrete_clusters(label, adj_csr):
    """Re-label each contiguous group of vertices sharing the same positive
    label as a distinct new parcel. Border vertices (label==0) stay 0."""
    adj       = adj_csr.tocsr()
    new_label = np.zeros_like(label)
    next_id   = 1
    visited   = np.zeros(len(label), dtype=bool)

    for start in np.where(label > 0)[0]:
        if visited[start]:
            continue
        stack = [int(start)]
        while stack:
            v = stack.pop()
            if visited[v]:
                continue
            visited[v]    = True
            new_label[v]  = next_id
            for nb in adj.indices[adj.indptr[v]:adj.indptr[v + 1]]:
                if not visited[nb] and label[nb] > 0:
                    stack.append(int(nb))
        next_id += 1
    return new_label


def _parcel_creator(edge_density, adj_csr,
                    merge_thresh_pct=0.50,
                    min_parcel_size=30,
                    edge_thresh_pct=0.75,
                    min_isolated_size=10,
                    minima_thresh_pct=0.75,
                    stepnum=200):
    """Python port of parcel_creator_cifti.m (Gordon et al. 2017).

    Steps match MATLAB exactly:
    1. 1-hop local minima below minima_thresh_pct percentile of edge map.
    2. Threshold-flooding watershed on unique edge_density levels.
    3. Greedy merge: pairs whose border-median < merge_thresh_pct percentile
       of the *whole edge map* (MATLAB: prctile(edgemetric, threshperc*100)).
       Union-find handles transitive merges in a single sorted pass.
    4. Small-parcel merge (< min_parcel_size) into weakest-bordered neighbour.
    5. Zero high-edge-value vertices, re-cluster, repeat small-parcel merge.
    6. Split single-vertex bridges.
    7. Delete ALL parcels < min_isolated_size (MATLAB: any small parcel).

    Returns (n_local,) int32 label, 0 = unassigned border/gap.
    """
    n   = len(edge_density)
    adj = adj_csr.tocsr()
    ed  = edge_density.astype(np.float64)

    sorted_ed         = np.sort(ed)
    minima_thresh_val = sorted_ed[min(round(len(sorted_ed) * minima_thresh_pct),
                                     len(sorted_ed) - 1)]
    edge_thresh_val   = sorted_ed[min(round(len(sorted_ed) * edge_thresh_pct) - 1,
                                     len(sorted_ed) - 1)]
    # MATLAB: mergethresh = prctile(edgemetric, threshperc)
    # = percentile of the WHOLE edge map (not of pair medians)
    merge_thresh_val  = float(np.percentile(ed, merge_thresh_pct * 100))

    # ── Step 1: 1-hop local minima below minima_thresh_val ───────────────────
    # MATLAB modifies the working metric in-place when marking a minimum:
    # tied neighbours get bumped by 1e-5 so they cannot also be minima.
    # Edge density is quantised (step = 1/n_seeds ≈ 0.001), so many adjacent
    # vertices share the same value; without the bump Python creates ~2× too
    # many minima.  We replicate the MATLAB behaviour with ed_mod.
    ed_mod = ed.copy()
    label  = np.zeros(n, dtype=np.int32)
    lbl    = 1
    for v in range(n):
        if ed_mod[v] >= minima_thresh_val:
            continue
        nbrs = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
        if len(nbrs) and ed_mod[v] <= ed_mod[nbrs].min():
            label[v] = lbl; lbl += 1
            # Bump neighbours with equal value so they won't be minima later
            tied = nbrs[ed_mod[nbrs] == ed_mod[v]]
            if len(tied):
                ed_mod[tied] += 1e-6

    # ── Step 2: Dijkstra-style priority-queue watershed ──────────────────────
    # Equivalent to MATLAB's unique-level flooding but O(n log n) instead of
    # O(n_levels × n_unlabeled): each vertex enters the queue exactly once,
    # processed in ascending edge_density order (= ascending threshold order).
    try:
        from tqdm import tqdm as _tqdm
        _pbar = _tqdm(total=n, desc="    watershed", unit="vert", leave=False)
    except ImportError:
        _pbar = None

    wzone  = np.zeros(n, dtype=bool)
    pushed = np.zeros(n, dtype=bool)
    pq: list = []
    for v in range(n):
        if label[v] > 0:
            for nb in adj.indices[adj.indptr[v]:adj.indptr[v + 1]]:
                if label[nb] == 0 and not pushed[nb]:
                    heapq.heappush(pq, (float(ed[nb]), int(nb)))
                    pushed[nb] = True

    while pq:
        _, v = heapq.heappop(pq)
        if _pbar is not None:
            _pbar.update(1)
        if label[v] != 0 or wzone[v]:
            continue
        nbrs    = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
        nb_labs = label[nbrs]; nb_labs = nb_labs[nb_labs > 0]
        if len(nb_labs) == 0:
            continue
        if nb_labs.min() != nb_labs.max():
            wzone[v] = True
        else:
            label[v] = int(nb_labs[0])
        for nb in adj.indices[adj.indptr[v]:adj.indptr[v + 1]]:
            if label[nb] == 0 and not wzone[nb] and not pushed[nb]:
                heapq.heappush(pq, (float(ed[nb]), int(nb)))
                pushed[nb] = True

    if _pbar is not None:
        _pbar.close()

    # ── Step 3: iterative greedy merge (matches MATLAB while-loop) ──────────────
    # After each merge, borders are unioned so cascading merges work correctly.
    # This is the key difference from the one-pass union-find: MATLAB recomputes
    # the global minimum after every merge and updates shared borders, allowing
    # merges that only become valid after a prior merge has expanded a parcel.
    label = _remove_merged_borders(label, adj_csr)

    borders: dict = _pairwise_borders(label, adj_csr)

    # Per-parcel neighbour lookup — updated incrementally after each merge
    parcel_nbrs: dict = defaultdict(set)
    for pi, pj in borders:
        parcel_nbrs[pi].add(pj)
        parcel_nbrs[pj].add(pi)

    while True:
        # Find the pair with the globally smallest border median
        best_med  = merge_thresh_val   # strict upper bound; ties do NOT merge
        best_pair = None
        for (pi, pj), bvs in borders.items():
            if len(bvs) > 1:
                med = float(np.median(ed[bvs]))
                if med < best_med:
                    best_med  = med
                    best_pair = (pi, pj)
        if best_pair is None:
            break                      # no pair below threshold — done

        pi, pj = best_pair
        # Reassign all pj vertices to pi
        label[label == pj] = pi

        # Remove the pi-pj border (now interior to the merged parcel)
        key_ij = (min(pi, pj), max(pi, pj))
        borders.pop(key_ij, None)

        # For every parcel k adjacent to the absorbed parcel pj,
        # union border(pj,k) into border(pi,k) — matches MATLAB:
        #   watershedborders{wateri,k} = unique([...watershedborders{waterj,k}...])
        for k in list(parcel_nbrs.get(pj, set())):
            if k == pi:
                parcel_nbrs[k].discard(pj)
                continue
            key_jk = (min(pj, k), max(pj, k))
            key_ik = (min(pi, k), max(pi, k))
            old_jk = borders.pop(key_jk, np.array([], dtype=np.int32))
            old_ik = borders.get(key_ik, np.array([], dtype=np.int32))
            merged  = np.unique(np.concatenate([old_ik, old_jk]))
            if len(merged) > 0:
                borders[key_ik] = merged
                parcel_nbrs[pi].add(k)
                parcel_nbrs[k].add(pi)
            parcel_nbrs[k].discard(pj)

        parcel_nbrs[pi].discard(pj)
        if pj in parcel_nbrs:
            del parcel_nbrs[pj]

    label = _remove_merged_borders(label, adj_csr)

    # ── Step 4: merge small parcels (< min_parcel_size) ──────────────────────
    # MATLAB uses median for neighbor comparison (matches parcel_creator_cifti.m
    # line: "if median(...) < minedge").
    for _pass in range(2):
        borders = _pairwise_borders(label, adj_csr)
        adj_map: dict = defaultdict(dict)
        for (pi, pj), bvs in borders.items():
            med = float(np.median(ed[bvs]))
            adj_map[pi][pj] = med
            adj_map[pj][pi] = med
        for p in [p for p in np.unique(label) if p > 0]:
            if np.sum(label == p) < min_parcel_size and adj_map[p]:
                best_nb = min(adj_map[p], key=adj_map[p].get)
                label[label == p] = best_nb
        label = _remove_merged_borders(label, adj_csr)

    # ── Step 5: remove high-edge vertices, re-cluster, merge small again ──────
    label[ed > edge_thresh_val] = 0
    label = _discrete_clusters(label, adj_csr)
    label = _remove_merged_borders(label, adj_csr)

    borders = _pairwise_borders(label, adj_csr)
    adj_map = defaultdict(dict)
    for (pi, pj), bvs in borders.items():
        # MATLAB second merge: median comparison + guard requiring >2 border verts
        # with edge value at or below the threshold (nnz(...<=edgevalthresh) > 2).
        if np.sum(ed[bvs] <= edge_thresh_val) > 2:
            med = float(np.median(ed[bvs]))
            adj_map[pi][pj] = med
            adj_map[pj][pi] = med
    for p in [p for p in np.unique(label) if p > 0]:
        if np.sum(label == p) < min_parcel_size and adj_map[p]:
            best_nb = min(adj_map[p], key=adj_map[p].get)
            label[label == p] = best_nb
    label[ed > edge_thresh_val] = 0

    # ── Step 6: split single-vertex bridges ───────────────────────────────────
    for v in np.where(label > 0)[0]:
        nbrs     = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
        zero_nbs = nbrs[label[nbrs] == 0]
        par_nbs  = nbrs[label[nbrs] > 0]
        if len(zero_nbs) < 2 or len(par_nbs) < 2:
            continue
        for i, z1 in enumerate(zero_nbs):
            z1_nbs = set(adj.indices[adj.indptr[z1]:adj.indptr[z1 + 1]])
            for z2 in zero_nbs[i + 1:]:
                if z2 not in z1_nbs:
                    test   = label.copy(); test[v] = 0
                    cl     = _discrete_clusters(test, adj_csr)
                    orig_p = int(label[v])
                    parts  = np.unique(cl[test == orig_p]); parts = parts[parts > 0]
                    if len(parts) > 1:
                        sizes = [np.sum(cl == c) for c in parts]
                        if all(s >= 4 for s in sizes):
                            label[v] = 0
                    break

    label = _discrete_clusters(label, adj_csr)

    # ── Step 7: delete ALL small parcels < min_isolated_size (matches MATLAB) ─
    for p in list(np.unique(label)):
        if p > 0 and np.sum(label == p) < min_isolated_size:
            label[label == p] = 0

    # Renumber 1..n_parcels
    mapping = {old: new for new, old in enumerate(sorted(set(label[label > 0])), 1)}
    out = np.zeros_like(label)
    for old, new in mapping.items():
        out[label == old] = new
    return out


# ── Main orchestrator ─────────────────────────────────────────────────────────

def _save_dtseries_cifti(data, template_img, path):
    """Write (n_gray, n_cols) float32 array as a dtseries.nii CIFTI."""
    series_ax = template_img.header.get_axis(0)
    brain_ax  = template_img.header.get_axis(1)
    new_ax0   = nib.cifti2.SeriesAxis(
        start=series_ax.start, step=series_ax.step,
        size=data.shape[1], unit=series_ax.unit,
    )
    img = nib.Cifti2Image(
        dataobj=data.T.astype(np.float32),
        header=nib.cifti2.Cifti2Header.from_axes((new_ax0, brain_ax)),
    )
    img.to_filename(str(path))


def gradient_parcellate(data, template_img, surf_l_path, surf_r_path,
                        subsample=100, sigma_mm=2.55, stepnum=200,
                        merge_thresh_pct=0.50, verbose=True,
                        wb_command=WB_COMMAND):
    """MSC-faithful gradient-based parcellation (Gordon et al. 2017).

    Parameters
    ----------
    data             : (n_gray, n_t) float32
    template_img     : nibabel CIFTI dtseries image
    surf_l_path      : left 32k midthickness .surf.gii
    surf_r_path      : right 32k midthickness .surf.gii
    subsample        : 1/subsample of vertices used as corr-of-corr seeds (default 100)
    sigma_mm         : geodesic smoothing σ in mm (default 2.55, matches MSC)
    stepnum          : watershed threshold levels (default 200, matches MSC)
    merge_thresh_pct : parcel-merge percentile (default 0.50, matches MSC)
    wb_command       : path to the wb_command binary

    Returns
    -------
    parcel_map : (n_gray,) int32  – 1-based parcel index (0 = unassigned)
    n_parcels  : int
    """
    info   = parse_brain_model(template_img)
    n_gray = info['n_gray']
    L_verts, R_verts = info['L_verts'], info['R_verts']
    L_slice, R_slice = info['L_slice'], info['R_slice']

    brain_ax      = template_img.header.get_axis(1)
    subctx_slices = [g_slice for name, g_slice, _
                     in brain_ax.iter_structures() if 'CORTEX' not in name]

    # ── Step a: full correlation matrix (Fisher-z) ───────────────────────────
    if verbose:
        print("  Computing correlation matrix ...", flush=True)
    corr = compute_correlation_matrix(data, verbose=False)

    # ── Step b: correlation-of-correlations (n_gray, n_seeds) ────────────────
    if verbose:
        n_seeds = max(1, round(n_gray / subsample))
        print(f"  Corr-of-corr ({n_seeds} seeds) ...", flush=True)
    sim_maps = _corr_of_corr(corr, subsample=subsample)
    del corr

    # ── Steps c+d: gradient + smoothing ──────────────────────────────────────
    # Preferred path: wb_command -cifti-gradient / -cifti-smoothing on the full
    # brain CIFTI (matches MATLAB surface_parcellation_singlesub.m exactly).
    # Fallback: custom per-hemisphere FEM gradient + edge-length Gaussian when
    # wb_command is not available on this node.
    _use_wb = Path(wb_command).exists()
    if not _use_wb and verbose:
        print(f"  WARNING: wb_command not found at {wb_command}. "
              f"Falling back to custom Python gradient/smoothing.", flush=True)

    if _use_wb:
        if verbose:
            print(f"  wb_command gradient + smoothing (σ={sigma_mm} mm) ...", flush=True)
        with tempfile.TemporaryDirectory() as _tmpdir:
            tmpdir      = Path(_tmpdir)
            corr_path   = tmpdir / "corrofcorr.dtseries.nii"
            grad_path   = tmpdir / "gradients.dtseries.nii"
            smooth_path = tmpdir / "gradients_smooth.dtseries.nii"

            _save_dtseries_cifti(sim_maps, template_img, corr_path)
            sim_maps = None   # free memory; full-brain grads are in grad_maps_full

            res = subprocess.run(
                [wb_command, "-cifti-gradient",
                 str(corr_path), "COLUMN", str(grad_path),
                 "-left-surface",  str(surf_l_path),
                 "-right-surface", str(surf_r_path)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"wb_command -cifti-gradient failed:\n{res.stderr}")

            res = subprocess.run(
                [wb_command, "-cifti-smoothing",
                 str(grad_path), str(sigma_mm), str(sigma_mm), "COLUMN",
                 str(smooth_path),
                 "-left-surface",  str(surf_l_path),
                 "-right-surface", str(surf_r_path)],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"wb_command -cifti-smoothing failed:\n{res.stderr}")

            grad_maps_full = nib.load(str(smooth_path)).get_fdata(dtype=np.float32).T
            # grad_maps_full : (n_gray, n_seeds)
    else:
        grad_maps_full = None   # computed per-hemisphere in the loop below

    parcel_map = np.zeros(n_gray, dtype=np.int32)
    n_cortical = 0

    for hemi, surf_path, verts, gslice in (
        ('L', surf_l_path, L_verts, L_slice),
        ('R', surf_r_path, R_verts, R_slice),
    ):
        n_local = len(verts)
        if verbose:
            print(f"  Hemisphere {hemi} ({n_local} vertices) ...", flush=True)

        # ── Step c: build mesh adjacency ──────────────────────────────────────
        if verbose:
            print(f"    Building mesh ...", flush=True)
        tri_local, local_verts = _build_local_mesh(surf_path, verts)
        # Full-surface adjacency: includes edges from triangles that cross the
        # medial wall boundary, matching MATLAB's cifti_neighbors.m topology.
        adj_1hop = _full_surface_adj_csr(surf_path, verts)

        if _use_wb:
            # Gradient already computed for the full brain — just slice
            grad_h = grad_maps_full[gslice]                 # (n_local, n_seeds)
        else:
            # Fallback: per-hemisphere FEM gradient + edge-length Gaussian
            sim_h = sim_maps[gslice]
            if verbose:
                print(f"    Surface gradient maps ...", flush=True)
            grad_h = _surface_gradient_maps(sim_h, local_verts, tri_local)
            if verbose:
                print(f"    Smoothing (σ={sigma_mm} mm) ...", flush=True)
            grad_h = _mesh_smooth_gaussian(grad_h, tri_local, local_verts, sigma_mm)

        # ── Step e: per-seed watershed → edge density ─────────────────────────
        if verbose:
            print(f"    Edge density ({stepnum} levels, {grad_h.shape[1]} seeds) ...",
                  flush=True)
        nhop_adj     = _nhop_adj_csr(adj_1hop, nhops=3)
        edge_density = _compute_edge_density(grad_h, adj_1hop, nhop_adj, stepnum)

        # ── Step f: parcel_creator_cifti ──────────────────────────────────────
        if verbose:
            print(f"    Parcel creator (merge + clean) ...", flush=True)
        labels_h = _parcel_creator(
            edge_density, adj_1hop,
            merge_thresh_pct=merge_thresh_pct,
            stepnum=stepnum,
        )

        # Offset labels so hemispheres don't clash
        labels_h[labels_h > 0] += n_cortical
        n_cortical               = int(labels_h.max())
        parcel_map[gslice]       = labels_h

        if verbose:
            print(f"    → {int((labels_h > 0).sum())} assigned vertices, "
                  f"{int(labels_h.max())} parcels so far", flush=True)

    # ── Subcortical: one parcel per anatomical structure ──────────────────────
    for k, g_slice in enumerate(subctx_slices):
        parcel_map[g_slice] = n_cortical + k + 1
    n_parcels = n_cortical + len(subctx_slices)

    if verbose:
        print(f"  Total parcels: {n_parcels}", flush=True)
    return parcel_map, n_parcels


def parcellate_from_gradient_maps(grad_maps_full, template_img,
                                  surf_l_path, surf_r_path,
                                  stepnum=200, merge_thresh_pct=0.50, verbose=True):
    """Watershed + merge a *precomputed* smoothed gradient map into parcels.

    This is the tail end of ``gradient_parcellate`` (steps c–f: mesh adjacency →
    per-seed edge density → ``_parcel_creator``), factored out so a group-average
    gradient map — the mean of the per-member ``corr-of-corr → cifti-gradient →
    cifti-smoothing`` maps — can be parcellated with the *exact* same algorithm
    as the single-subject path.  The per-hemisphere loop mirrors
    ``gradient_parcellate`` line for line; only the gradient source differs
    (passed in rather than computed from one subject's timeseries).

    Parameters
    ----------
    grad_maps_full : (n_gray, n_seeds) float32 smoothed gradient maps
    template_img   : nibabel CIFTI image (for the brain-model axis / slices)
    surf_l_path,
    surf_r_path    : 32k midthickness .surf.gii used for mesh adjacency

    Returns (parcel_map (n_gray,) int32 — 1-based, 0 = unassigned, n_parcels).
    """
    info   = parse_brain_model(template_img)
    n_gray = info['n_gray']
    L_verts, R_verts = info['L_verts'], info['R_verts']
    L_slice, R_slice = info['L_slice'], info['R_slice']

    brain_ax      = template_img.header.get_axis(1)
    subctx_slices = [g_slice for name, g_slice, _
                     in brain_ax.iter_structures() if 'CORTEX' not in name]

    parcel_map = np.zeros(n_gray, dtype=np.int32)
    n_cortical = 0

    for hemi, surf_path, verts, gslice in (
        ('L', surf_l_path, L_verts, L_slice),
        ('R', surf_r_path, R_verts, R_slice),
    ):
        if verbose:
            print(f"  Hemisphere {hemi} ({len(verts)} vertices) ...", flush=True)

        tri_local, local_verts = _build_local_mesh(surf_path, verts)
        adj_1hop               = _full_surface_adj_csr(surf_path, verts)
        grad_h                 = np.ascontiguousarray(grad_maps_full[gslice])

        if verbose:
            print(f"    Edge density ({stepnum} levels, {grad_h.shape[1]} seeds) ...",
                  flush=True)
        nhop_adj     = _nhop_adj_csr(adj_1hop, nhops=3)
        edge_density = _compute_edge_density(grad_h, adj_1hop, nhop_adj, stepnum)

        if verbose:
            print(f"    Parcel creator (merge + clean) ...", flush=True)
        labels_h = _parcel_creator(
            edge_density, adj_1hop,
            merge_thresh_pct=merge_thresh_pct, stepnum=stepnum,
        )

        labels_h[labels_h > 0] += n_cortical
        n_cortical               = int(labels_h.max())
        parcel_map[gslice]       = labels_h

        if verbose:
            print(f"    → {int((labels_h > 0).sum())} assigned vertices, "
                  f"{int(labels_h.max())} parcels so far", flush=True)

    # Subcortical: one parcel per anatomical structure (matches gradient_parcellate)
    for k, g_slice in enumerate(subctx_slices):
        parcel_map[g_slice] = n_cortical + k + 1
    n_parcels = n_cortical + len(subctx_slices)

    if verbose:
        print(f"  Total parcels: {n_parcels}", flush=True)
    return parcel_map, n_parcels


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Parcel timecourses, centroids, and RSFC matrix
# ═══════════════════════════════════════════════════════════════════════════════

def compute_parcel_timecourses(data, parcel_map, n_parcels):
    """
    Average timecourse within each parcel.

    Returns
    -------
    parcel_tc : (n_parcels, n_t) float32  – row i = parcel (i+1), 0-based
    """
    n_t       = data.shape[1]
    parcel_tc = np.zeros((n_parcels, n_t), dtype=np.float32)
    counts    = np.zeros(n_parcels, dtype=np.int32)

    # parcel_map is 1-based (1..n_parcels); store at 0-based index (pid-1)
    for pid in range(1, n_parcels + 1):
        mask = parcel_map == pid
        if mask.any():
            parcel_tc[pid - 1] = data[mask].mean(axis=0)
            counts[pid - 1]    = mask.sum()

    return parcel_tc, counts


def compute_parcel_centroids(parcel_map, template_img):
    """
    MNI mm coordinates of each parcel's centroid.

    Cortical parcels: mean surface vertex mm position for all vertices in parcel.
    Subcortical parcels: mean voxel MNI position.

    Returns (n_parcels, 3) float32.
    """
    n_gray    = parse_brain_model(template_img)['n_gray']
    brain_ax  = template_img.header.get_axis(1)
    n_parcels = int(parcel_map.max())   # parcel_map is 1-based: 1..n_parcels

    # Build n_gray × 3 coordinate array
    coords_mm = np.zeros((n_gray, 3), dtype=np.float32)

    for name, g_slice, bm in brain_ax.iter_structures():
        ijk = bm.voxel
        mm  = nib.affines.apply_affine(brain_ax.affine, ijk)
        coords_mm[g_slice] = mm.astype(np.float32)

    # Store parcel pid (1-based) at row pid-1 (0-based) → shape (n_parcels, 3)
    centroids = np.zeros((n_parcels, 3), dtype=np.float32)
    for pid in range(1, n_parcels + 1):
        mask = parcel_map == pid
        if mask.any():
            centroids[pid - 1] = coords_mm[mask].mean(axis=0)

    return centroids


def compute_parcel_rsfc(parcel_tc, parcel_centroids=None, max_dist_mm=30.0):
    """
    Parcel-to-parcel Pearson correlation matrix, Fisher-z transformed.

    Pairs whose centroids are within max_dist_mm are set to zero (same criterion
    as vertex-wise network mapping, to remove smoothing-induced correlations).

    Returns
    -------
    rsfc_z    : (n_parcels, n_parcels) float32 Fisher-z matrix (symmetric)
    prox_mask : (n_parcels, n_parcels) bool array  (True = within max_dist_mm)
    """
    n_p = parcel_tc.shape[0]
    # Normalize timecourses
    tc = parcel_tc.astype(np.float32)
    tc -= tc.mean(axis=1, keepdims=True)
    s   = tc.std(axis=1, ddof=0, keepdims=True)
    s[s == 0] = 1.0
    tc /= s

    n_t = tc.shape[1]
    corr = (tc @ tc.T) / np.float32(n_t)
    np.clip(corr, -0.9999, 0.9999, out=corr)

    # Fisher-z transform
    rsfc_z = np.arctanh(corr).astype(np.float32)
    np.fill_diagonal(rsfc_z, 0.0)

    # Proximity mask (Euclidean distance between centroids)
    prox_mask = np.zeros((n_p, n_p), dtype=bool)
    if parcel_centroids is not None:
        pairs = cKDTree(parcel_centroids).query_pairs(max_dist_mm, output_type='ndarray')
        if len(pairs):
            prox_mask[pairs[:, 0], pairs[:, 1]] = True
            prox_mask[pairs[:, 1], pairs[:, 0]] = True
        # Zero out nearby pairs in rsfc_z
        rsfc_z[prox_mask] = 0.0

    np.fill_diagonal(prox_mask, True)   # exclude self-connections too

    return rsfc_z, prox_mask


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  Infomap on parcel RSFC
# ═══════════════════════════════════════════════════════════════════════════════

def _threshold_parcel_rsfc(rsfc_z, prox_mask, density):
    """
    Threshold the parcel RSFC matrix to achieve target density.
    Returns a symmetric sparse adjacency (Fisher-z weights, positive only).
    """
    n   = rsfc_z.shape[0]
    n_total = n * (n - 1) // 2

    # Upper-triangle excluding proximity pairs and negative values
    iu, ju = np.triu_indices(n, k=1)
    mask_ok = ~prox_mask[iu, ju]
    vals    = rsfc_z[iu, ju]
    pos     = (vals > 0) & mask_ok
    pos_r, pos_c, pos_v = iu[pos], ju[pos], vals[pos]

    n_keep = max(1, int(round(density * n_total)))
    if n_keep >= len(pos_v):
        keep = np.ones(len(pos_v), dtype=bool)
    else:
        k      = len(pos_v) - n_keep
        cutoff = float(np.partition(pos_v, k)[k])
        keep   = pos_v >= cutoff

    r_k, c_k, w_k = pos_r[keep], pos_c[keep], pos_v[keep]
    return sparse.csr_matrix(
        (np.tile(w_k, 2), (np.r_[r_k, c_k], np.r_[c_k, r_k])),
        shape=(n, n), dtype=np.float32,
    )


def run_parcel_infomap_all(rsfc_z, prox_mask, densities,
                           n_trials=10, seed=42, silent=True):
    """
    Run Infomap at each density threshold.

    Returns dict: density → dict {parcel_id: community_id} (1-based community).
    """
    if _Infomap is None:
        raise ImportError("infomap required: pip install infomap")

    results = {}
    flags   = "--two-level" + (" --silent" if silent else "")

    for density in densities:
        adj = _threshold_parcel_rsfc(rsfc_z, prox_mask, density)
        im  = _Infomap(flags, num_trials=n_trials, seed=seed)
        cx  = adj.tocoo()
        for i, j, w in zip(cx.row, cx.col, cx.data):
            if i < j:
                im.add_link(int(i), int(j), float(w))
        im.run()
        results[density] = {node.node_id: node.module_id for node in im.nodes}

    return results


def parcel_consensus_assignment(infomap_all, n_parcels, densities):
    """
    Consensus network assignment across density thresholds.

    Each parcel receives the community it was assigned at the sparsest
    threshold at which it appeared (following the vertex-wise convention).

    Returns (n_parcels,) int32 – community IDs (1-based; 0 = unassigned).
    """
    consensus = np.zeros(n_parcels, dtype=np.int32)
    for density in sorted(densities):
        assigns = infomap_all.get(density, {})
        for pid, cid in assigns.items():
            if 0 <= pid < n_parcels and consensus[pid] == 0:
                consensus[pid] = cid
    return consensus


# ── Paper-faithful network consensus (Gordon 2017 STAR Methods) ────────────────
# parcel_consensus_assignment above collapses RAW Infomap module IDs, which are
# not comparable across density thresholds, so the result inherits the sparsest
# (most fragmented) solution's labelling.  The functions below instead match
# communities to the known group networks AT EACH density, then collapse — the
# procedure the paper actually describes (see p.e4-e6).

def _remove_small_parcel_communities(comm, parcel_size, min_verts):
    """Set community ID to 0 for communities whose total vertex count ≤ min_verts.

    Mirrors "small networks with 400 or fewer vertices were considered
    unassigned and removed", applied per density threshold.
    """
    out = comm.copy()
    for cid in np.unique(comm[comm > 0]):
        if parcel_size[comm == cid].sum() <= min_verts:
            out[comm == cid] = 0
    return out


def _match_communities_to_template(comm, parcel_template, parcel_size,
                                   min_jaccard=0.1, known_only=False):
    """Greedy, vertex-weighted Jaccard match of communities → template networks.

    Each template network (in TEMPLATE_NETWORK_IDS priority order) claims its
    single best-overlapping community, which is then removed from contention.
    Overlap is weighted by parcel vertex count rather than raw parcel count.

    known_only=True  → unmatched communities become 0 (used for the per-density
                       "assigned to a known network" test in the consensus).
    known_only=False → unmatched communities keep IDs above the template range.
    """
    out       = np.zeros_like(comm)
    remaining = list(np.unique(comm[comm > 0]))
    w         = parcel_size.astype(np.float64)
    for tpl_id in TEMPLATE_NETWORK_IDS:
        tpl_mask = parcel_template == tpl_id
        if not tpl_mask.any() or not remaining:
            continue
        best_j, best_cid = 0.0, -1
        for cid in remaining:
            cmask = comm == cid
            union = w[tpl_mask | cmask].sum()
            if union == 0:
                continue
            j = w[tpl_mask & cmask].sum() / union
            if j > best_j:
                best_j, best_cid = j, cid
        if best_j >= min_jaccard and best_cid >= 0:
            out[comm == best_cid] = tpl_id
            remaining.remove(best_cid)
    if not known_only:
        nxt = max(TEMPLATE_NETWORK_IDS) + 1
        for cid in remaining:
            out[comm == cid] = nxt
            nxt += 1
    return out


def parcel_network_consensus(infomap_all, parcel_template, parcel_size, densities,
                             min_jaccard=0.1, min_network_verts=400):
    """Consensus parcel→network assignment following Gordon et al. 2017.

    For each density (sparsest→densest):
      1. Drop communities with ≤ min_network_verts total vertices.
      2. Greedily match the survivors to the known group networks
         (vertex-weighted Jaccard, TEMPLATE_NETWORK_IDS priority order).
    Collapse: each parcel takes the network it received at the *sparsest*
    density at which it was assigned to a known group network.

    Returns (n_parcels,) int32 of TEMPLATE_NETWORK_IDS values (0 = unassigned).
    """
    n_parcels = int(parcel_template.shape[0])
    consensus = np.zeros(n_parcels, dtype=np.int32)
    for d in sorted(densities):
        comm = np.zeros(n_parcels, dtype=np.int32)
        for pid, cid in infomap_all.get(d, {}).items():
            if 0 <= pid < n_parcels:
                comm[pid] = cid
        comm  = _remove_small_parcel_communities(comm, parcel_size, min_network_verts)
        known = _match_communities_to_template(
            comm, parcel_template, parcel_size,
            min_jaccard=min_jaccard, known_only=True,
        )
        take            = (consensus == 0) & (known > 0)
        consensus[take] = known[take]
    return consensus


# ── Network-map spatial cleanup: remove small pieces + dilate to fill ──────────
# Implements the paper's final step (p.e6): "contiguous network pieces smaller
# than 30 mm² were removed ... Neighboring network identities were then dilated
# into the removed regions one vertex at a time until the region was filled."

def _vertex_areas(surf_path, cifti_verts):
    """Per-vertex surface area (mm²), barycentric-lumped from incident triangles,
    returned in the local order of cifti_verts."""
    surf = nib.load(str(surf_path))
    V    = surf.darrays[0].data.astype(np.float64)
    T    = surf.darrays[1].data
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    tri_area   = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    va = np.zeros(V.shape[0], dtype=np.float64)
    for k in range(3):
        np.add.at(va, T[:, k], tri_area / 3.0)
    return va[np.asarray(cifti_verts, dtype=np.int64)]


def _remove_small_pieces(labels, adj_csr, areas, min_mm2):
    """Set to 0 any contiguous same-label patch whose total area < min_mm2."""
    adj     = adj_csr.tocsr()
    out     = labels.copy()
    visited = np.zeros(len(out), dtype=bool)
    for start in range(len(out)):
        if visited[start] or out[start] == 0:
            continue
        lab          = out[start]
        comp, stack  = [], [start]
        visited[start] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb in adj.indices[adj.indptr[v]:adj.indptr[v + 1]]:
                if not visited[nb] and out[nb] == lab:
                    visited[nb] = True
                    stack.append(int(nb))
        if areas[comp].sum() < min_mm2:
            out[np.asarray(comp, dtype=np.int64)] = 0
    return out


def _dilate_fill(labels, adj_csr):
    """Grow labels into 0-vertices one ring at a time (majority neighbour) until
    no 0-vertex has a labelled neighbour."""
    adj = adj_csr.tocsr()
    out = labels.copy()
    while True:
        zeros = np.where(out == 0)[0]
        if zeros.size == 0:
            break
        snapshot = out.copy()
        changed  = False
        for v in zeros:
            nb      = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
            nb_labs = snapshot[nb]
            nb_labs = nb_labs[nb_labs > 0]
            if nb_labs.size:
                vals, counts = np.unique(nb_labs, return_counts=True)
                out[v]       = int(vals[counts.argmax()])
                changed      = True
        if not changed:
            break
    return out


def fill_network_map(vertex_network, template_img, surf_l_path, surf_r_path,
                     min_piece_mm2=30.0):
    """Spatially regularise a grayordinate network map (Gordon et al. 2017).

    Per cortical hemisphere: remove contiguous network pieces < min_piece_mm2,
    then dilate neighbouring labels into every unlabelled cortical vertex, one
    ring at a time, until the cortex is filled.  The medial wall (vertices not
    in the CIFTI cortex models) and subcortical structures are left unchanged.

    Returns a copy of vertex_network with cortex filled.
    """
    info = parse_brain_model(template_img)
    out  = np.asarray(vertex_network, dtype=np.int32).copy()
    for verts, gslice, surf_path in (
        (info["L_verts"], info["L_slice"], surf_l_path),
        (info["R_verts"], info["R_slice"], surf_r_path),
    ):
        if verts is None or gslice is None:
            continue
        adj   = _full_surface_adj_csr(surf_path, verts)
        areas = _vertex_areas(surf_path, verts)
        local = out[gslice].copy()
        local = _remove_small_pieces(local, adj, areas, min_piece_mm2)
        local = _dilate_fill(local, adj)
        out[gslice] = local
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  Graph metrics (Brain Connectivity Toolbox)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_graph_metrics(rsfc_z, prox_mask, infomap_all, densities):
    """
    Compute modularity and global efficiency at each density threshold.

    Returns
    -------
    metrics : dict with keys 'density', 'modularity', 'global_efficiency'
              Each is a list aligned to densities.
    """
    if bct is None:
        raise ImportError("bct required: pip install bct")

    mods, effs = [], []
    for density in densities:
        # BCT expects Pearson r values, not Fisher-z; back-transform
        adj_z = _threshold_parcel_rsfc(rsfc_z, prox_mask, density).toarray()
        adj   = np.tanh(adj_z).astype(np.float32)
        ci    = infomap_all.get(density, {})
        ci_arr = np.array([ci.get(i, 0) for i in range(adj.shape[0])], dtype=float)

        # Modularity (BCT; kci fixes the community structure, returns (ci, Q))
        try:
            _, q = bct.modularity_und(adj, kci=ci_arr)
            mods.append(float(q))
        except Exception:
            mods.append(float('nan'))

        # Global efficiency (weighted)
        try:
            effs.append(float(bct.efficiency_wei(adj, local=False)))
        except Exception:
            effs.append(float('nan'))

    return {"density": list(densities), "modularity": mods, "global_efficiency": effs}


def compute_participation_coef(rsfc_z, prox_mask, infomap_all, densities):
    """
    Participation coefficient per parcel, averaged across density thresholds.

    Returns (n_parcels,) float32.
    """
    if bct is None:
        raise ImportError("bct required: pip install bct")

    n_p  = rsfc_z.shape[0]
    pc_sum = np.zeros(n_p, dtype=np.float64)
    n_valid = 0

    for density in densities:
        adj_z = _threshold_parcel_rsfc(rsfc_z, prox_mask, density).toarray()
        adj   = np.tanh(adj_z).astype(np.float32)
        ci    = infomap_all.get(density, {})
        ci_arr = np.array([ci.get(i, 1) for i in range(n_p)], dtype=float)
        try:
            with np.errstate(divide='ignore', invalid='ignore'):
                pc = bct.participation_coef(adj, ci_arr)
            # isolated parcels (Ko=0) produce NaN; treat as 0
            pc_sum += np.nan_to_num(np.array(pc, dtype=np.float64), nan=0.0)
            n_valid += 1
        except Exception:
            pass

    if n_valid == 0:
        return np.zeros(n_p, dtype=np.float32)
    return (pc_sum / n_valid).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  Spring-embedded visualization
# ═══════════════════════════════════════════════════════════════════════════════

def compute_spring_layout(rsfc_z, prox_mask, density, seed=42, n_iter=1000):
    """
    Spring-embedded layout of parcels at a given density threshold.

    Returns positions dict {parcel_id: (x, y)} as used by networkx.
    """
    adj = _threshold_parcel_rsfc(rsfc_z, prox_mask, density)
    G   = nx.from_scipy_sparse_array(adj, edge_attribute="weight",
                                     create_using=nx.Graph)
    pos = nx.spring_layout(G, weight="weight", seed=seed, iterations=n_iter)
    return pos


def plot_spring_embedded(rsfc_z, prox_mask, density, network_ids,
                         parcel_colors=None, title="", out_path=None,
                         figsize=(10, 10), seed=42):
    """
    Spring-embedded plot of the parcel network at one density threshold.

    Parameters
    ----------
    rsfc_z        : (n_p, n_p) Fisher-z matrix
    prox_mask     : (n_p, n_p) bool proximity mask
    density       : float – density threshold to visualise
    network_ids   : (n_p,) int – community/network ID per parcel
    parcel_colors : optional dict {network_id: color_hex}
    title         : str
    out_path      : Path or str – save figure if not None
    seed          : random seed for spring layout reproducibility

    Returns matplotlib Figure.
    """
    colors = parcel_colors or NETWORK_COLORS
    adj    = _threshold_parcel_rsfc(rsfc_z, prox_mask, density)
    n_p    = rsfc_z.shape[0]
    G      = nx.from_scipy_sparse_array(adj, edge_attribute="weight",
                                        create_using=nx.Graph)
    pos    = nx.spring_layout(G, weight="weight", seed=seed, iterations=500)

    node_colors = [colors.get(int(network_ids[i]), colors[0]) for i in range(n_p)]
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]

    fig, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15,
                           width=[w * 0.5 for w in edge_weights],
                           edge_color="#aaaaaa")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=20, alpha=0.9)
    ax.set_title(title or f"Spring-embedded (density={density*100:.1f}%)",
                 fontsize=12)
    ax.axis("off")

    # Legend
    present_nets = sorted({int(nid) for nid in network_ids if nid > 0})
    patches = [mpatches.Patch(color=colors.get(n, colors[0]), label=f"Net {n}")
               for n in present_nets]
    ax.legend(handles=patches, loc="upper right", fontsize=7, ncol=2)

    plt.tight_layout()
    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  Output saving
# ═══════════════════════════════════════════════════════════════════════════════

def save_parcel_network_cifti(network_map, parcel_map, template_img, out_path):
    """
    Project parcel-level network IDs back to grayordinates and save as dscalar.nii.

    network_map : (n_parcels,) int – network/community ID per parcel
    parcel_map  : (n_gray,) int   – parcel ID per grayordinate
    """
    n_gray    = parcel_map.shape[0]
    gray_data = np.zeros(n_gray, dtype=np.float32)
    # network_map is 0-based (index i = parcel i+1 in 1-based parcel_map)
    for pid0, nid in enumerate(network_map):
        gray_data[parcel_map == pid0 + 1] = float(nid)

    brain_ax  = template_img.header.get_axis(1)
    scalar_ax = nib.cifti2.ScalarAxis(["parcel_network"])
    nib.Cifti2Image(
        dataobj=gray_data[np.newaxis, :],
        header=nib.cifti2.Cifti2Header.from_axes((scalar_ax, brain_ax)),
    ).to_filename(str(out_path))


def save_parcel_map_cifti(parcel_map, template_img, out_path):
    """Save parcel assignments (0-based IDs) as dscalar.nii."""
    brain_ax  = template_img.header.get_axis(1)
    scalar_ax = nib.cifti2.ScalarAxis(["parcel_id"])
    nib.Cifti2Image(
        dataobj=parcel_map[np.newaxis, :].astype(np.float32),
        header=nib.cifti2.Cifti2Header.from_axes((scalar_ax, brain_ax)),
    ).to_filename(str(out_path))


def save_metrics_csv(metrics, participation, n_parcels, out_path):
    """
    Save graph metrics (density-level) and per-parcel participation coefficient.

    Writes two CSVs: <out_path> (density metrics) and <out_path.stem>_pc.csv.
    """
    import pandas as pd
    df_metrics = pd.DataFrame(metrics)
    df_metrics.to_csv(str(out_path), index=False)

    pc_path = Path(out_path).with_name(Path(out_path).stem + "_pc.csv")
    df_pc   = pd.DataFrame({"parcel_id": np.arange(n_parcels),
                             "participation_coef": participation})
    df_pc.to_csv(str(pc_path), index=False)
    return out_path, pc_path
