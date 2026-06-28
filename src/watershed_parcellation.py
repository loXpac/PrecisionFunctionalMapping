"""
Python port of WatershedParcellation.jl (Myers et al., 2024),
which implements the Gordon & Laumann 2016 cortical-area parcellation method
based on local minima of resting-state functional-connectivity gradients.

Reference Julia source: https://github.com/myersm0/WatershedParcellation.jl
Original method:        Gordon, E. M. et al. (2016) Cereb. Cortex 26, 288-303.
                        Laumann, T. O. et al. (2015) Neuron 87, 657-670.

Pipeline (mirrors `demo.jl`):

    1.  gradients = wb_command(-cifti-gradient + -cifti-smoothing) on corr-of-corr
    2.  minima    = find_minima(grads, mesh, radius=3)       # per-seed local minima
    3.  edgemap   = run_watershed(grads, minima, mesh)       # per-vertex edge density
    4.  labels    = run_watershed_1d(edgemap, mesh)          # initial parcellation
    5.  cleanup   = remove_weak_boundaries
                    -> merge_small_parcels
                    -> threshold_high_edges
                    -> merge_small_parcels
                    -> threshold_high_edges
                    -> remove_articulation_points
                    -> remove_small_parcels

The output is a vector of per-vertex parcel labels (0 = unassigned border / medial wall).

The module operates on one hemisphere at a time, mirroring the Julia demo's
choice to keep peak RAM under control (per-hemi gradient matrix is ~3.5 GB
in float32, vs. ~14 GB for the bilateral case).
"""

from __future__ import annotations

import heapq
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import nibabel as nib
from scipy import sparse
from scipy.sparse.csgraph import connected_components

# Connectome Workbench location — configurable via WB_COMMAND env var (.env).
from neurox_config import WB_COMMAND as WB_COMMAND_DEFAULT


# ────────────────────────────────────────────────────────────────────────────
# 1.  Hemisphere mesh
# ────────────────────────────────────────────────────────────────────────────


class HemisphereMesh:
    """Surface mesh restricted to the CIFTI vertex set of one hemisphere.

    Mirrors the role of `Hemisphere` in CorticalSurfaces.jl: it stores the
    coordinates, triangle list, 1-hop adjacency, neighbour list, and (lazily)
    geodesic distances up to a chosen radius.

    Parameters
    ----------
    surf_path : Path
        ``.surf.gii`` for the midthickness surface in 32k_fs_LR.
    cifti_vertices : (n,) int array
        Full-surface vertex indices that are present in the CIFTI brain model
        (i.e. cortical vertices, excluding the medial wall).
    """

    def __init__(self, surf_path: Path, cifti_vertices: np.ndarray):
        surf       = nib.load(str(surf_path))
        all_coords = surf.darrays[0].data.astype(np.float32)
        all_tris   = surf.darrays[1].data.astype(np.int32)

        self.surf_path     = Path(surf_path)
        self.cifti_vertices = np.asarray(cifti_vertices, dtype=np.int32)
        self.n             = len(self.cifti_vertices)
        self.coords_mm     = all_coords[self.cifti_vertices]

        full_to_local      = -np.ones(all_coords.shape[0], dtype=np.int32)
        full_to_local[self.cifti_vertices] = np.arange(self.n, dtype=np.int32)

        # Translate triangles to local indices; keep triangles that touch at
        # least two CIFTI vertices (matches MATLAB cifti_neighbors.m topology;
        # vertices adjacent to the medial wall still get correct neighbours).
        tri_local = full_to_local[all_tris]
        rows, cols = [], []
        seen = set()
        for tri in tri_local:
            ids = [int(x) for x in tri if x >= 0]
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = ids[i], ids[j]
                    if (a, b) in seen:
                        continue
                    seen.add((a, b)); seen.add((b, a))
                    rows += [a, b]; cols += [b, a]
        data        = np.ones(len(rows), dtype=np.float32)
        self.adj_csr = sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n))

        keep_tris = np.all(tri_local >= 0, axis=1)
        self.tris_local = tri_local[keep_tris]

        # adjacency list (used in tight loops; avoids re-extracting from CSR)
        self.neighbors = np.split(self.adj_csr.indices,
                                  self.adj_csr.indptr[1:-1])

        self._reach_cache: dict[int, sparse.csr_matrix] = {}
        self._distances: sparse.csr_matrix | None = None

    # ── reachability within k hops ────────────────────────────────────────
    def reach_within_hops(self, k: int) -> sparse.csr_matrix:
        """Binary CSR (n, n): True where j is reachable from i in 1..k hops."""
        if k in self._reach_cache:
            return self._reach_cache[k]
        A = self.adj_csr.astype(np.float32)
        reach, Ak = A.copy(), A.copy()
        for _ in range(k - 1):
            Ak    = Ak.dot(A)
            reach = reach + Ak
        reach = (reach > 0).astype(np.uint8)
        reach.setdiag(0); reach.eliminate_zeros()
        reach = reach.tocsr()
        self._reach_cache[k] = reach
        return reach

    # ── mesh-graph distance matrix (sparse, up to max_mm) ─────────────────
    def compute_distances(self, max_mm: float = 30.0,
                          cache_path: Path | None = None) -> sparse.csr_matrix:
        """Shortest-path distances along the 1-hop mesh edges, capped at
        ``max_mm`` mm.  Edge weights are the Euclidean length of each edge.

        Required by `remove_weak_boundaries` and `merge_small_parcels` so they
        can look up "vertices within `radius` mm of the parcel boundary".

        Uses ``scipy.sparse.csgraph.dijkstra`` (typically <30 s for a 32k mesh
        at 30 mm).  If ``cache_path`` is given the result is memoized to / loaded
        from a ``.npz`` file so subsequent runs are instant.  The Julia code
        does the equivalent by serialising the distance matrix to JLD.
        """
        if self._distances is not None and self._distances.shape[0] == self.n:
            return self._distances

        if cache_path is not None and Path(cache_path).exists():
            from scipy.sparse import load_npz
            self._distances = load_npz(str(cache_path)).tocsr()
            return self._distances

        from scipy.sparse.csgraph import dijkstra
        coo = self.adj_csr.tocoo()
        edge_len = np.linalg.norm(
            self.coords_mm[coo.row] - self.coords_mm[coo.col], axis=1
        ).astype(np.float32)
        W = sparse.csr_matrix((edge_len, (coo.row, coo.col)), shape=self.adj_csr.shape)

        dense = dijkstra(W, directed=False, limit=float(max_mm)).astype(np.float32)
        # Drop infinities (vertices beyond max_mm) and self-distance zeros
        mask = np.isfinite(dense) & (dense > 0)
        rows, cols = np.where(mask)
        data = dense[rows, cols]
        sp = sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n))
        if cache_path is not None:
            from scipy.sparse import save_npz
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            save_npz(str(cache_path), sp)
        self._distances = sp
        return self._distances


# ────────────────────────────────────────────────────────────────────────────
# 2.  find_minima  ──  per-seed local minima of a (n, n_seeds) metric matrix
# ────────────────────────────────────────────────────────────────────────────


def find_minima(metric: np.ndarray, mesh: HemisphereMesh,
                radius: int = 3) -> np.ndarray:
    """Return a boolean (n, n_seeds) mask: True where ``metric[v, s]`` is the
    strict minimum among all radius-hop neighbours of vertex *v* for seed *s*.

    Matches `find_minima(metric, surface; radius=3)` in WatershedParcellation.jl.
    """
    metric = np.ascontiguousarray(metric)
    n, n_seeds = metric.shape
    assert n == mesh.n, f"metric has {n} rows but mesh has {mesh.n} vertices"

    reach = mesh.reach_within_hops(radius)        # (n, n) bool CSR
    minima = np.zeros((n, n_seeds), dtype=bool)

    indptr, indices = reach.indptr, reach.indices
    for v in range(n):
        nbrs = indices[indptr[v]:indptr[v + 1]]
        if nbrs.size == 0:
            continue
        # v is a minimum at seed s iff metric[v, s] < metric[nbrs, s] (all)
        # equivalent: minimum-over-neighbours - metric[v] > 0
        diff      = metric[nbrs] - metric[v][np.newaxis, :]
        minima[v] = np.all(diff > 0, axis=0)
    return minima


# ────────────────────────────────────────────────────────────────────────────
# 3.  run_watershed  ──  per-seed flooding → averaged edge density
# ────────────────────────────────────────────────────────────────────────────


def _eval_at_height(h, labels, edgemetric, watershed_zones,
                    neighbors, rng):
    """One height-pass of the threshold-flooding watershed.  In-place."""
    candidates = np.where((edgemetric < h) & (labels == 0) & ~watershed_zones)[0]
    if candidates.size == 0:
        return
    rng.shuffle(candidates)                         # randomise scan order
    for v in candidates:
        labs = labels[neighbors[v]]
        labs = labs[labs > 0]
        if labs.size == 0:
            continue
        if labs.min() == labs.max():
            labels[v] = labs[0]
        else:
            watershed_zones[v] = True
            labels[v] = 0


def _watershed_iter(edgemetric, minima, neighbors, heights,
                    n, rng) -> np.ndarray:
    """Run flooding on one (n,) metric column; return border mask."""
    labels          = np.zeros(n, dtype=np.int32)
    watershed_zones = np.zeros(n, dtype=bool)
    minima_idx      = np.where(minima)[0]
    rand_ids        = rng.permutation(minima_idx.size) + 1
    labels[minima_idx] = rand_ids.astype(np.int32)

    for h in heights:
        _eval_at_height(h, labels, edgemetric, watershed_zones, neighbors, rng)
    return labels == 0


def run_watershed(metric: np.ndarray, minima: np.ndarray,
                  mesh: HemisphereMesh, *,
                  nsteps: int = 400, fracmaxh: float = 1.0,
                  seed: int = 0,
                  verbose: bool = True) -> np.ndarray:
    """Run the per-seed flooding watershed, return per-vertex edge density.

    Matches `run_watershed(grads, minima, c; nsteps=400)` in the Julia demo.

    Parameters
    ----------
    metric  : (n, n_seeds) float32 — per-vertex per-seed (smoothed) gradient
    minima  : (n, n_seeds) bool    — output of `find_minima`
    mesh    : HemisphereMesh
    nsteps  : int    — number of threshold levels (default 400, MSC value)
    fracmaxh: float  — scale factor on the ceiling of the height range

    Returns
    -------
    (n,) float32  — fraction of seeds where vertex *v* ends up on a watershed
                    border (i.e. ``label == 0`` after flooding).
    """
    assert metric.shape == minima.shape
    n, n_seeds = metric.shape
    minh = float(metric.min())
    maxh = float(metric.max()) * fracmaxh
    heights = np.linspace(minh, maxh, nsteps, dtype=np.float64)

    border = np.zeros((n, n_seeds), dtype=bool)
    rng    = np.random.default_rng(seed)
    try:
        from tqdm import tqdm
        seeds_iter = tqdm(range(n_seeds), desc="run_watershed (per-seed)",
                          unit="seed", leave=False) if verbose else range(n_seeds)
    except ImportError:
        seeds_iter = range(n_seeds)

    for s in seeds_iter:
        border[:, s] = _watershed_iter(
            metric[:, s], minima[:, s], mesh.neighbors, heights, n, rng
        )
    return border.mean(axis=1).astype(np.float32)


# ────────────────────────────────────────────────────────────────────────────
# 4.  run_watershed_1d  ──  flood the 1-D edge density to produce parcels
# ────────────────────────────────────────────────────────────────────────────


def _make_basins(edgemap: np.ndarray, neighbors: list[np.ndarray],
                 thresh_quantile: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """1-hop local minima below the given quantile.  Bumps tied neighbours
    by +1e-5 (MATLAB-style) so the same vertex value can only seed once.

    Returns
    -------
    basins : (n,) bool  — True at vertices that are basin seeds
    metric : (n,) float — modified edgemap (ties bumped); use this for flooding
    """
    metric    = edgemap.astype(np.float64).copy()
    n         = metric.size
    threshold = float(np.quantile(metric, thresh_quantile))
    basins    = np.zeros(n, dtype=bool)
    for v in range(n):
        val   = metric[v]
        nbrs  = neighbors[v]
        if nbrs.size == 0 or val >= threshold:
            continue
        min_n = metric[nbrs].min()
        if val <= min_n:
            basins[v] = True
            tied = nbrs[metric[nbrs] == val]
            if tied.size:
                metric[tied] += 1e-5
    return basins, metric


def run_watershed_1d(edgemap: np.ndarray, mesh: HemisphereMesh, *,
                     thresh_quantile: float = 0.75,
                     seed: int = 0) -> np.ndarray:
    """Second-pass watershed on the 1-D edge map → initial parcel labels.

    Matches `run_watershed(edgemap[LR][:], c; thresh_quantile=0.75)` in demo.jl.

    Returns
    -------
    labels : (n,) int32  — 1-based parcel ID (0 = border / unassigned).
    """
    n = mesh.n
    assert edgemap.shape == (n,)

    basins, metric = _make_basins(edgemap, mesh.neighbors, thresh_quantile)
    labelpos       = np.where(basins)[0]
    labels         = np.zeros(n, dtype=np.int32)
    # Label basins 1..N in ascending order of edgemap value (matches Julia)
    sorted_pos     = labelpos[np.argsort(edgemap[labelpos])]
    labels[sorted_pos] = np.arange(1, len(labelpos) + 1, dtype=np.int32)

    # Sweep every unique height in the (un-modified) edgemap, low to high.
    # Equivalent to the Julia `[eval_at_height!(h, ...) for h in sort(unique(metric))]`.
    rng             = np.random.default_rng(seed)
    watershed_zones = np.zeros(n, dtype=bool)
    for h in np.unique(metric):
        _eval_at_height(h, labels, metric, watershed_zones, mesh.neighbors, rng)
    return labels


# ────────────────────────────────────────────────────────────────────────────
# 5.  Cleanup operations  ──  ports of cleanup.jl
# ────────────────────────────────────────────────────────────────────────────


def _interstices(labels: np.ndarray, neighbors: list[np.ndarray]
                 ) -> dict[tuple[int, int], np.ndarray]:
    """Return {(pi, pj): vertex_indices} for every border vertex separating
    exactly two parcels.  Mirrors `interstices(px)` in CorticalParcels.jl."""
    out = defaultdict(list)
    bverts = np.where(labels == 0)[0]
    for bv in bverts:
        labs = labels[neighbors[bv]]
        labs = labs[labs > 0]
        distinct = np.unique(labs)
        if distinct.size == 2:
            out[(int(distinct[0]), int(distinct[1]))].append(bv)
    return {k: np.asarray(v, dtype=np.int32) for k, v in out.items()}


def _edge_strength(border_verts: np.ndarray, edges: np.ndarray,
                   distances: sparse.csr_matrix, radius: float) -> float:
    """Fraction of vertices within `radius` mm of any border vertex whose
    edge value is below the border's median.  Lower → weaker boundary.

    Uses row-slicing on the (symmetric) distance matrix — O(nnz in the chosen
    rows) — instead of column slicing which is O(n + nnz_total) on a CSR.
    """
    median_edge = float(np.median(edges[border_verts]))
    # distances is symmetric, so distances[border_verts, :] == distances[:, border_verts].T
    sub  = distances[border_verts, :]
    cols = sub.indices[sub.data < radius]
    mask = np.zeros(distances.shape[0], dtype=bool)
    mask[cols]         = True
    mask[border_verts] = True
    local_area = edges[mask]
    if local_area.size == 0:
        return 1.0
    return float(np.mean(local_area < median_edge))


def remove_weak_boundaries(labels: np.ndarray, edges: np.ndarray,
                           mesh: HemisphereMesh, *,
                           threshold: float = 0.3,
                           radius: float = 30.0) -> int:
    """Iteratively merge parcel pairs whose shared boundary is weak.

    See WatershedParcellation.jl/src/cleanup.jl :: remove_weak_boundaries!.
    Modifies ``labels`` in place.  Returns the number of merges performed.

    Strengths for unchanged margins are cached between iterations so each
    merge only triggers re-evaluation for margins that actually touch the
    affected pair of parcels.
    """
    distances     = mesh.compute_distances(max_mm=radius + 5.0)
    margins       = _interstices(labels, mesh.neighbors)
    strengths: dict[tuple[int, int], float] = {
        p: _edge_strength(v, edges, distances, radius) for p, v in margins.items()
    }
    n_merge       = 0

    while strengths:
        best = min(strengths, key=strengths.get)
        if strengths[best] >= threshold:
            break

        pi, pj = best
        labels[labels == pj] = pi
        for bv in margins[best]:
            labels[bv] = pi                       # absorb the boundary itself
        n_merge += 1

        # Recompute margins, then refresh only the strengths for pairs touching
        # pi or pj.  All other (a, b) pairs have unchanged border vertices and
        # therefore unchanged edge_strength.
        new_margins = _interstices(labels, mesh.neighbors)
        new_strengths = {}
        for p, v in new_margins.items():
            if p in strengths and pi not in p and pj not in p:
                new_strengths[p] = strengths[p]               # cache hit
            else:
                new_strengths[p] = _edge_strength(v, edges, distances, radius)
        margins   = new_margins
        strengths = new_strengths

    return n_merge


def merge_small_parcels(labels: np.ndarray, edges: np.ndarray,
                        mesh: HemisphereMesh, *,
                        minsize: int = 30,
                        radius: float = 30.0) -> int:
    """Merge each parcel < minsize vertices into the neighbour with the
    weakest shared edge.  Modifies ``labels`` in place."""
    distances = mesh.compute_distances(max_mm=radius + 5.0)
    n_merge   = 0
    for k in [int(p) for p in np.unique(labels) if p > 0]:
        if not np.any(labels == k):
            continue
        if (labels == k).sum() >= minsize:
            continue
        margins = _interstices(labels, mesh.neighbors)
        nbr_keys = [pair for pair in margins if k in pair]
        if not nbr_keys:
            continue
        strengths = []
        for pair in nbr_keys:
            other = pair[0] if pair[1] == k else pair[1]
            strengths.append((other,
                              _edge_strength(margins[pair], edges,
                                             distances, radius)))
        other, _ = min(strengths, key=lambda x: x[1])
        labels[labels == k] = other
        n_merge += 1
    return n_merge


def _split_disconnected(labels: np.ndarray, adj_csr: sparse.csr_matrix
                        ) -> np.ndarray:
    """Split parcels that became disconnected into separate parcel IDs."""
    out      = labels.copy()
    next_id  = int(out.max()) + 1
    for k in [int(p) for p in np.unique(out) if p > 0]:
        mask = out == k
        if mask.sum() <= 1:
            continue
        sub_idx     = np.where(mask)[0]
        sub_adj     = adj_csr[sub_idx, :][:, sub_idx]
        n_cc, lbl_cc = connected_components(sub_adj, directed=False)
        if n_cc <= 1:
            continue
        # leave the largest component with the original label, give the rest new IDs
        sizes = np.bincount(lbl_cc)
        keep  = int(np.argmax(sizes))
        for c in range(n_cc):
            if c == keep:
                continue
            out[sub_idx[lbl_cc == c]] = next_id
            next_id += 1
    return out


def threshold_high_edges(labels: np.ndarray, edges: np.ndarray,
                         mesh: HemisphereMesh, *,
                         threshold: float = 0.9) -> int:
    """Set ``labels[v] = 0`` for vertices whose edge value exceeds the given
    quantile (of finite edge values).  Re-split parcels that get disconnected.

    Modifies labels in place; returns the number of vertices removed.
    """
    cutoff = float(np.quantile(edges[np.isfinite(edges)], threshold))
    removed = 0
    for k in [int(p) for p in np.unique(labels) if p > 0]:
        mask = (labels == k) & (edges > cutoff)
        if not mask.any():
            continue
        labels[mask] = 0
        removed += int(mask.sum())
    labels[:] = _split_disconnected(labels, mesh.adj_csr)
    return removed


def _articulation_points(sub_adj: sparse.csr_matrix) -> list[int]:
    """Tarjan's algorithm; returns *local* indices into sub_adj that are
    cut vertices of the parcel sub-graph."""
    n        = sub_adj.shape[0]
    indptr   = sub_adj.indptr
    indices  = sub_adj.indices
    disc     = -np.ones(n, dtype=np.int32)
    low      = np.zeros(n, dtype=np.int32)
    parent   = -np.ones(n, dtype=np.int32)
    is_ap    = np.zeros(n, dtype=bool)
    timer    = [0]

    def dfs(u):
        # iterative DFS using an explicit stack of (node, neighbour iter index)
        stack = [(u, 0, 0)]            # node, nbr index, child count
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        while stack:
            v, idx, children = stack[-1]
            nbrs = indices[indptr[v]:indptr[v + 1]]
            if idx < nbrs.size:
                w = int(nbrs[idx])
                stack[-1] = (v, idx + 1, children)
                if disc[w] == -1:
                    parent[w] = v
                    disc[w] = low[w] = timer[0]
                    timer[0] += 1
                    stack.append((w, 0, 0))
                elif w != parent[v]:
                    if disc[w] < low[v]:
                        low[v] = disc[w]
                        stack[-1] = (v, idx + 1, children)
            else:
                stack.pop()
                if stack:
                    p, p_idx, p_children = stack[-1]
                    if low[v] < low[p]:
                        low[p] = low[v]
                    if parent[p] != -1 and low[v] >= disc[p]:
                        is_ap[p] = True
                    stack[-1] = (p, p_idx, p_children + 1)
                else:
                    # root: AP iff more than one DFS-tree child
                    if children > 1:
                        is_ap[v] = True

    for v in range(n):
        if disc[v] == -1:
            dfs(v)
    return list(np.where(is_ap)[0])


def remove_articulation_points(labels: np.ndarray, mesh: HemisphereMesh, *,
                               minsize: int = 4) -> int:
    """Remove cut-vertices whose removal yields >=2 components of size ≥ minsize.
    Each surviving component becomes its own parcel.  Modifies labels in place."""
    n_split = 0
    for k in [int(p) for p in np.unique(labels) if p > 0]:
        sub_idx = np.where(labels == k)[0]
        if sub_idx.size < 2 * minsize:
            continue
        sub_adj = mesh.adj_csr[sub_idx, :][:, sub_idx]
        aps     = _articulation_points(sub_adj)
        if not aps:
            continue
        # Drop the AP(s); check if the remaining pieces are large enough
        keep_mask = np.ones(sub_idx.size, dtype=bool)
        keep_mask[aps] = False
        if keep_mask.sum() < 2 * minsize:
            continue
        sub_adj_keep = sub_adj[keep_mask, :][:, keep_mask]
        n_cc, lbl_cc = connected_components(sub_adj_keep, directed=False)
        big = [c for c in range(n_cc) if (lbl_cc == c).sum() >= minsize]
        if len(big) < 2:
            continue
        next_id = int(labels.max()) + 1
        kept_idx = sub_idx[keep_mask]
        for c in big[1:]:                          # keep the first big piece with the original label
            labels[kept_idx[lbl_cc == c]] = next_id
            next_id += 1
        # Set AP vertices themselves to 0 (border)
        labels[sub_idx[~keep_mask]] = 0
        n_split += 1
    return n_split


def remove_small_parcels(labels: np.ndarray, *, minsize: int = 10) -> int:
    """Drop every parcel < minsize vertices (set them to 0)."""
    n_drop = 0
    for k in [int(p) for p in np.unique(labels) if p > 0]:
        mask = labels == k
        if mask.sum() < minsize:
            labels[mask] = 0
            n_drop += 1
    return n_drop


def renumber(labels: np.ndarray) -> np.ndarray:
    """Compact parcel IDs to 1..n_parcels (0 stays 0)."""
    out = np.zeros_like(labels)
    for new, old in enumerate(sorted({int(p) for p in labels if p > 0}), start=1):
        out[labels == old] = new
    return out


# ────────────────────────────────────────────────────────────────────────────
# 6.  Top-level orchestrator
# ────────────────────────────────────────────────────────────────────────────


def watershed_parcellate(grads: np.ndarray,
                         mesh: HemisphereMesh, *,
                         minima_radius: int = 3,
                         nsteps: int = 400,
                         thresh_quantile: float = 0.75,
                         cleanup: bool = True,
                         seed: int = 0,
                         verbose: bool = True) -> dict:
    """End-to-end Julia-style watershed parcellation on one hemisphere.

    Parameters
    ----------
    grads            : (n, n_seeds) float32  – smoothed gradient maps
    mesh             : HemisphereMesh
    minima_radius    : k-hop radius for the per-seed minima detection (default 3)
    nsteps           : threshold-level count for the per-seed flooding (default 400)
    thresh_quantile  : edge-density quantile below which a vertex can seed a basin
                       in the second-pass watershed (default 0.75)
    cleanup          : if False, return the raw initial parcellation; otherwise
                       run the five-step MSC cleanup (matches demo.jl exactly).
    seed             : RNG seed for reproducible scan ordering

    Returns
    -------
    dict with keys:
        edgemap    : (n,) float32 – per-vertex edge density (mean over seeds)
        initial    : (n,) int32   – pre-cleanup parcel labels
        labels     : (n,) int32   – final parcel labels (1..n_parcels, 0 = border)
        n_parcels  : int
    """
    if verbose:
        print(f"  find_minima (radius={minima_radius}, "
              f"{grads.shape[1]} seeds) ...", flush=True)
    minima = find_minima(grads, mesh, radius=minima_radius)

    if verbose:
        print(f"  run_watershed (nsteps={nsteps}) ...", flush=True)
    edgemap = run_watershed(grads, minima, mesh, nsteps=nsteps,
                            seed=seed, verbose=verbose)

    if verbose:
        print(f"  run_watershed_1d (thresh_quantile={thresh_quantile}) ...",
              flush=True)
    initial = run_watershed_1d(edgemap, mesh,
                               thresh_quantile=thresh_quantile, seed=seed)

    labels = initial.copy()
    if cleanup:
        if verbose:
            print(f"  cleanup ...", flush=True)
        remove_weak_boundaries(labels, edgemap, mesh,
                                threshold=0.3, radius=30.0)
        merge_small_parcels   (labels, edgemap, mesh,
                                minsize=30, radius=30.0)
        threshold_high_edges  (labels, edgemap, mesh, threshold=0.9)
        merge_small_parcels   (labels, edgemap, mesh,
                                minsize=30, radius=30.0)
        threshold_high_edges  (labels, edgemap, mesh, threshold=0.9)
        remove_articulation_points(labels, mesh, minsize=4)
        remove_small_parcels (labels, minsize=10)
        labels = renumber(labels)

    n_parcels = int(labels.max())
    if verbose:
        print(f"  → {n_parcels} parcels", flush=True)

    return dict(edgemap=edgemap, initial=initial,
                labels=labels, n_parcels=n_parcels)


# ────────────────────────────────────────────────────────────────────────────
# 7.  Gradient pipeline helpers  (corr-of-corr + wb_command -cifti-gradient)
# ────────────────────────────────────────────────────────────────────────────


def make_corr_of_corr(timeseries: np.ndarray,
                      n_seeds: int | None = None,
                      *, fisher_z: bool = True,
                      seed: int = 42) -> np.ndarray:
    """Compute the correlation-of-correlations similarity map.

    Step 1 of `make_gradients.jl`: ``cor(dconn.data)`` followed by
    ``atanh`` (Fisher-z), where ``dconn`` is the dense connectivity matrix.

    If ``n_seeds`` is given, only a random subset of seed columns is returned;
    this is the practical adaptation used in `parcel_network_structure.py`
    (subsample=100 → ~600 seeds for 59k cortical vertices).  When
    ``n_seeds is None`` the full (n, n) matrix is returned (Julia behaviour).
    """
    Z = timeseries.astype(np.float32, copy=True)
    Z -= Z.mean(axis=1, keepdims=True)
    s  = Z.std (axis=1, ddof=0, keepdims=True)
    s[s == 0] = 1.0
    Z /= s
    n_t = Z.shape[1]

    # full Pearson correlation, then Fisher-z
    n        = Z.shape[0]
    corr     = (Z @ Z.T) / np.float32(n_t)
    np.clip(corr, -0.9999, 0.9999, out=corr)
    np.fill_diagonal(corr, 0.0)

    # corr-of-corr (vertex × seed) — full or subsampled
    if n_seeds is None or n_seeds >= n:
        seed_ids = np.arange(n)
    else:
        rng       = np.random.default_rng(seed)
        seed_ids  = rng.permutation(n)[:n_seeds]

    # rows of corr are connectivity profiles; columns = seed profiles
    rows = corr
    cols = corr[seed_ids]
    rc   = rows - rows.mean(axis=1, keepdims=True)
    cc   = cols - cols.mean(axis=1, keepdims=True)
    rn   = np.sqrt((rc * rc).sum(axis=1, keepdims=True)).clip(min=1e-10)
    cn   = np.sqrt((cc * cc).sum(axis=1, keepdims=True)).clip(min=1e-10)
    cof  = (rc @ cc.T) / (rn * cn.T)
    np.clip(cof, -0.999, 0.999, out=cof)
    return np.arctanh(cof).astype(np.float32) if fisher_z else cof.astype(np.float32)


def cifti_gradient_and_smooth(sim_maps: np.ndarray,
                              template_img,
                              surf_l: Path,
                              surf_r: Path,
                              *,
                              sigma_mm: float = 2.55,
                              wb_command: str = WB_COMMAND_DEFAULT
                              ) -> np.ndarray:
    """Run ``wb_command -cifti-gradient`` followed by ``-cifti-smoothing``.

    Mirrors `make_gradients.jl`.  ``sim_maps`` is the (n_gray, n_seeds)
    matrix written as a temporary dtseries.
    """
    # Local import to avoid hard dependency at module import
    series_ax = template_img.header.get_axis(0)
    brain_ax  = template_img.header.get_axis(1)
    with tempfile.TemporaryDirectory() as tdir:
        tdir       = Path(tdir)
        sim_path   = tdir / "sim.dtseries.nii"
        grad_path  = tdir / "grad.dtseries.nii"
        smooth_path = tdir / "grad_smooth.dtseries.nii"

        new_ax0 = nib.cifti2.SeriesAxis(
            start=series_ax.start, step=series_ax.step,
            size=sim_maps.shape[1], unit=series_ax.unit,
        )
        nib.Cifti2Image(
            dataobj=sim_maps.T.astype(np.float32),
            header=nib.cifti2.Cifti2Header.from_axes((new_ax0, brain_ax)),
        ).to_filename(str(sim_path))

        for cmd in (
            [wb_command, "-cifti-gradient", str(sim_path), "COLUMN",
             str(grad_path),
             "-left-surface", str(surf_l), "-right-surface", str(surf_r)],
            [wb_command, "-cifti-smoothing", str(grad_path),
             str(sigma_mm), str(sigma_mm), "COLUMN", str(smooth_path),
             "-left-surface", str(surf_l), "-right-surface", str(surf_r)],
        ):
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"{cmd[1]} failed: {res.stderr}")

        return nib.load(str(smooth_path)).get_fdata(dtype=np.float32).T


# ────────────────────────────────────────────────────────────────────────────
# 8.  I/O helpers
# ────────────────────────────────────────────────────────────────────────────


def parse_brain_model_simple(cifti_img):
    """Return (L_verts, R_verts, L_slice, R_slice, n_gray) from a CIFTI."""
    brain_ax = cifti_img.header.get_axis(1)
    out = dict(L_verts=None, R_verts=None,
               L_slice=None, R_slice=None,
               n_gray=brain_ax.size)
    for name, slc, bm in brain_ax.iter_structures():
        if "CORTEX_LEFT" in name:
            out["L_verts"], out["L_slice"] = bm.vertex, slc
        elif "CORTEX_RIGHT" in name:
            out["R_verts"], out["R_slice"] = bm.vertex, slc
    return out


def load_and_concat_sessions(dtseries_paths: Sequence[Path]
                             ) -> tuple[np.ndarray, "nib.Cifti2Image"]:
    """Concatenate several CIFTI dtseries along the time axis."""
    arrays, template = [], None
    for p in dtseries_paths:
        img = nib.load(str(p))
        if template is None:
            template = img
        arrays.append(img.get_fdata(dtype=np.float32).T)
    return np.concatenate(arrays, axis=1), template


def save_parcels_dscalar(parcel_map: np.ndarray, template_img,
                         out_path: Path) -> None:
    """Save (n_gray,) int array as a CIFTI .dscalar.nii."""
    brain_ax  = template_img.header.get_axis(1)
    scalar_ax = nib.cifti2.ScalarAxis(["watershed_parcel"])
    nib.Cifti2Image(
        dataobj=parcel_map[np.newaxis, :].astype(np.float32),
        header=nib.cifti2.Cifti2Header.from_axes((scalar_ax, brain_ax)),
    ).to_filename(str(out_path))


def assemble_bilateral_parcellation(labels_L: np.ndarray,
                                    labels_R: np.ndarray,
                                    cifti_img) -> np.ndarray:
    """Stitch per-hemisphere parcels into a (n_gray,) CIFTI label vector.

    Right-hemisphere labels are offset so they don't collide with the left.
    Subcortical grayordinates are left at 0.
    """
    info     = parse_brain_model_simple(cifti_img)
    n_gray   = info["n_gray"]
    out      = np.zeros(n_gray, dtype=np.int32)
    out[info["L_slice"]] = labels_L
    offset = int(labels_L.max())
    R_relabel = labels_R.copy()
    R_relabel[R_relabel > 0] += offset
    out[info["R_slice"]] = R_relabel
    return out


def compute_cortical_parcel_centroids(parcel_map: np.ndarray,
                                      cifti_img,
                                      surf_l_path: Path,
                                      surf_r_path: Path) -> np.ndarray:
    """Per-parcel centroid in surface mm coordinates.

    Uses the GIFTI surface ``.coord`` arrays to pull true vertex positions,
    not the volume affine which is meaningless for surface structures
    (``bm.voxel`` is ``-1`` for cortex in the standard fs_LR CIFTI).

    Subcortical voxels are handled by `nibabel.affines.apply_affine`, so this
    function works for the bilateral cortex + subcortex CIFTI brain model.

    Returns
    -------
    (n_parcels, 3) float32  – row i = centroid of parcel (i + 1)
    """
    info      = parse_brain_model_simple(cifti_img)
    n_gray    = info["n_gray"]
    brain_ax  = cifti_img.header.get_axis(1)
    n_parcels = int(parcel_map.max())

    coords_mm = np.zeros((n_gray, 3), dtype=np.float32)

    surf_L = nib.load(str(surf_l_path)).darrays[0].data.astype(np.float32)
    surf_R = nib.load(str(surf_r_path)).darrays[0].data.astype(np.float32)

    for name, g_slice, bm in brain_ax.iter_structures():
        if "CORTEX_LEFT" in name:
            coords_mm[g_slice] = surf_L[bm.vertex]
        elif "CORTEX_RIGHT" in name:
            coords_mm[g_slice] = surf_R[bm.vertex]
        else:
            coords_mm[g_slice] = nib.affines.apply_affine(
                brain_ax.affine, bm.voxel
            ).astype(np.float32)

    centroids = np.zeros((n_parcels, 3), dtype=np.float32)
    for pid in range(1, n_parcels + 1):
        mask = parcel_map == pid
        if mask.any():
            centroids[pid - 1] = coords_mm[mask].mean(axis=0)
    return centroids
