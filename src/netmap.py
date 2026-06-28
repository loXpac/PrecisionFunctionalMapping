"""
MSC vertex-wise Infomap network mapping
Gordon et al. 2017, following Power et al. 2011

Required:  pip install gdist infomap
"""
from collections import Counter
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import sparse
from scipy.spatial import cKDTree

try:
    import gdist as _gdist
except ImportError:
    _gdist = None

try:
    from infomap import Infomap as _Infomap
except ImportError:
    _Infomap = None


# ── Brain model parsing ────────────────────────────────────────────────────────

def parse_brain_model(cifti_img):
    """
    Parse CIFTI BrainModelAxis.

    Returns dict with keys:
        n_gray       : total number of grayordinates
        L_verts      : int array, vertex indices into 32k left surface
        R_verts      : int array, vertex indices into 32k right surface
        L_slice      : slice of left cortex in grayordinate axis
        R_slice      : slice of right cortex in grayordinate axis
        subctx_mm    : (n_sub, 3) MNI mm coordinates of subcortical voxels
        subctx_start : first grayordinate index of subcortical block
    """
    brain_ax = cifti_img.header.get_axis(1)
    n_gray = brain_ax.size
    L_verts = R_verts = L_slice = R_slice = None
    subctx_chunks, subctx_slices = [], []

    for name, g_slice, bm in brain_ax.iter_structures():
        if 'CORTEX_LEFT' in name:
            L_verts, L_slice = bm.vertex, g_slice
        elif 'CORTEX_RIGHT' in name:
            R_verts, R_slice = bm.vertex, g_slice
        else:
            ijk = bm.voxel                 # (n, 3) ijk voxel indices
            subctx_chunks.append(nib.affines.apply_affine(brain_ax.affine, ijk))
            subctx_slices.append(g_slice)

    subctx_mm    = np.vstack(subctx_chunks) if subctx_chunks else np.empty((0, 3))
    subctx_start = min(s.start for s in subctx_slices) if subctx_slices else n_gray
    return dict(n_gray=n_gray, L_verts=L_verts, R_verts=R_verts,
                L_slice=L_slice, R_slice=R_slice,
                subctx_mm=subctx_mm, subctx_start=subctx_start)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_and_concat_sessions(smooth_paths):
    """
    Load and concatenate smoothed CIFTI sessions.
    Returns (n_gray, n_t_total) float32 array and template nibabel image.
    """
    arrays, template = [], None
    for p in smooth_paths:
        img = nib.load(str(p))
        if template is None:
            template = img
        arrays.append(img.get_fdata(dtype=np.float32).T)  # (n_gray, n_t)
    return np.concatenate(arrays, axis=1), template


# ── Proximity masks ────────────────────────────────────────────────────────────

def build_surface_proximity_mask(surf_path, vertex_indices, max_dist_mm=30.0):
    """
    Sparse bool CSR (n_cifti_verts, n_cifti_verts): True where geodesic
    distance is in (0, max_dist_mm).  Uses gdist.local_gdist_matrix.
    """
    if _gdist is None:
        raise ImportError("gdist required: pip install gdist")
    surf  = nib.load(str(surf_path))
    verts = surf.darrays[0].data.astype(np.float64)
    tris  = surf.darrays[1].data.astype(np.int32)
    dist_full = _gdist.local_gdist_matrix(verts, tris,
                                           max_distance=float(max_dist_mm) + 1e-6)
    idx      = np.asarray(vertex_indices)
    dist_sub = dist_full[idx, :][:, idx]
    return (dist_sub > 0).astype(bool).tocsr()


def build_euclidean_proximity_mask(coords_mm, max_dist_mm=30.0):
    """Sparse bool CSR (n, n): True where Euclidean distance ∈ (0, max_dist_mm)."""
    n = len(coords_mm)
    if n == 0:
        return sparse.csr_matrix((n, n), dtype=bool)
    pairs = cKDTree(coords_mm).query_pairs(max_dist_mm, output_type='ndarray')
    if len(pairs) == 0:
        return sparse.csr_matrix((n, n), dtype=bool)
    r = np.concatenate([pairs[:, 0], pairs[:, 1]])
    c = np.concatenate([pairs[:, 1], pairs[:, 0]])
    return sparse.csr_matrix((np.ones(len(r), dtype=bool), (r, c)), shape=(n, n))


def build_full_proximity_mask(cifti_img, surf_l_path, surf_r_path,
                               max_dist_mm=30.0, verbose=True):
    """
    Build n_gray × n_gray boolean proximity mask following Gordon et al. 2017:

      L ↔ L   : geodesic distance  < max_dist_mm  (zero out)
      R ↔ R   : geodesic distance  < max_dist_mm  (zero out)
      L ↔ R   : retain all  (smoothing not applied across mid-sagittal plane)
      * ↔ sub : Euclidean distance < max_dist_mm  (zero out)

    Returns scipy.sparse.csr_matrix (n_gray, n_gray), dtype bool.
    Suitable input for apply_proximity_mask_inplace().
    """
    info   = parse_brain_model(cifti_img)
    n_gray = info['n_gray']
    L_verts, R_verts = info['L_verts'], info['R_verts']
    subctx_mm        = info['subctx_mm']
    off_L = info['L_slice'].start
    off_R = info['R_slice'].start
    off_S = info['subctx_start']
    n_L, n_R, n_S = len(L_verts), len(R_verts), len(subctx_mm)

    blocks = []

    if verbose:
        print(f"  L↔L geodesic ({n_L} verts) ...", flush=True)
    blocks.append((off_L, off_L,
                   build_surface_proximity_mask(surf_l_path, L_verts, max_dist_mm)))

    if verbose:
        print(f"  R↔R geodesic ({n_R} verts) ...", flush=True)
    blocks.append((off_R, off_R,
                   build_surface_proximity_mask(surf_r_path, R_verts, max_dist_mm)))

    if n_S > 0:
        surf_l = nib.load(str(surf_l_path))
        surf_r = nib.load(str(surf_r_path))
        L_mm   = surf_l.darrays[0].data[L_verts]
        R_mm   = surf_r.darrays[0].data[R_verts]

        if verbose:
            print(f"  L↔subctx Euclidean ...", flush=True)
        m = build_euclidean_proximity_mask(np.vstack([L_mm, subctx_mm]), max_dist_mm)
        blocks += [(off_L, off_S, m[:n_L, n_L:]), (off_S, off_L, m[n_L:, :n_L])]

        if verbose:
            print(f"  R↔subctx Euclidean ...", flush=True)
        m = build_euclidean_proximity_mask(np.vstack([R_mm, subctx_mm]), max_dist_mm)
        blocks += [(off_R, off_S, m[:n_R, n_R:]), (off_S, off_R, m[n_R:, :n_R])]

        if verbose:
            print(f"  subctx↔subctx Euclidean ({n_S} vox) ...", flush=True)
        blocks.append((off_S, off_S,
                       build_euclidean_proximity_mask(subctx_mm, max_dist_mm)))

    if verbose:
        print("  Assembling full mask ...", flush=True)
    lil = sparse.lil_matrix((n_gray, n_gray), dtype=bool)
    for r0, c0, blk in blocks:
        cx = blk.tocoo()
        lil[cx.row + r0, cx.col + c0] = True
    return lil.tocsr()


# ── Correlation ────────────────────────────────────────────────────────────────

def compute_correlation_matrix(data, verbose=True):
    """
    Pearson correlation matrix for (n_gray, n_t) data.
    Returns float32 (n_gray, n_gray).

    Memory note: n_gray=91282 → ~33 GB float32. Ensure node has sufficient RAM.
    """
    n_gray, n_t = data.shape
    if verbose:
        print(f"  Correlation matrix ({n_gray}×{n_gray}, "
              f"~{n_gray**2*4/1e9:.0f} GB) ...", flush=True)
    # float32 throughout: peak ~34 GB vs ~100 GB with float64 intermediate
    Z = data.astype(np.float32)
    Z -= Z.mean(axis=1, keepdims=True)
    s  = Z.std(axis=1, ddof=0, keepdims=True)
    s[s == 0] = 1.0
    Z /= s
    del s
    # Chunked matmul: standard BLAS uses 32-bit integers; for n_gray=91282,
    # the row offset i*ldc overflows int32 at i≈23500, causing a SIGSEGV.
    # Each chunk keeps max BLAS index = (CHUNK-1)*91282 ≈ 374M << 2^31.
    corr  = np.empty((n_gray, n_gray), dtype=np.float32)
    CHUNK = 4096
    inv_nt = np.float32(1.0 / n_t)
    for i0 in range(0, n_gray, CHUNK):
        i1 = min(i0 + CHUNK, n_gray)
        np.dot(Z[i0:i1], Z.T, out=corr[i0:i1])
        corr[i0:i1] *= inv_nt
    del Z
    np.clip(corr, -1.0, 1.0, out=corr)
    return corr


def apply_proximity_mask_inplace(corr, prox_mask):
    """Zero correlation values for pairs within max_dist_mm (modifies corr in-place)."""
    cx = prox_mask.tocoo()
    corr[cx.row, cx.col] = 0.0


# ── Thresholding ───────────────────────────────────────────────────────────────

def extract_positive_pairs(corr, chunk_size=512):
    """
    Extract all positive upper-triangle (row, col, val) triples from a dense
    correlation matrix, processing chunk_size rows at a time.

    np.triu_indices(91282) requires ~80 GB for int64 indices; this avoids
    that by operating on CHUNK×n blocks (~190 MB each for n_gray=91282).

    Returns (pos_r int32, pos_c int32, pos_v float32).
    Call once per subject and pass the result to threshold_by_density via
    the pos_pairs argument to avoid re-extracting for every density.
    """
    n    = corr.shape[0]
    cols = np.arange(n, dtype=np.int32)
    r_list, c_list, v_list = [], [], []

    for i0 in range(0, n, chunk_size):
        i1    = min(i0 + chunk_size, n)
        rows  = np.arange(i0, i1, dtype=np.int32)
        block = corr[i0:i1, :]                              # view, no copy
        mask  = (cols[np.newaxis, :] > rows[:, np.newaxis]) & (block > 0)
        li, j = np.where(mask)
        if len(li):
            r_list.append((li + i0).astype(np.int32))
            c_list.append(j.astype(np.int32))
            v_list.append(block[li, j])

    if not r_list:
        return (np.empty(0, np.int32),
                np.empty(0, np.int32),
                np.empty(0, np.float32))
    return np.concatenate(r_list), np.concatenate(c_list), np.concatenate(v_list)


def threshold_by_density(corr, density, pos_pairs=None):
    """
    Retain positive correlations to achieve the target graph density.

    density   : fraction of all possible edges (e.g. 0.003 = 0.3%)
                n_edges_kept / (n_gray*(n_gray-1)/2)
    pos_pairs : optional (pos_r, pos_c, pos_v) from extract_positive_pairs().
                Supply when calling in a density loop to avoid re-extracting
                on every iteration (~1 pass over 33 GB instead of 48×2).

    Returns symmetric scipy.sparse.csr_matrix float32.
    """
    n       = corr.shape[0]
    n_total = n * (n - 1) // 2
    n_keep  = max(1, int(round(density * n_total)))

    if pos_pairs is None:
        pos_r, pos_c, pos_v = extract_positive_pairs(corr)
    else:
        pos_r, pos_c, pos_v = pos_pairs

    if len(pos_v) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    if n_keep >= len(pos_v):
        cutoff = 0.0
    else:
        k      = len(pos_v) - n_keep
        cutoff = float(np.partition(pos_v, k)[k])

    keep            = pos_v >= cutoff
    r_k, c_k, w_k  = pos_r[keep], pos_c[keep], pos_v[keep]
    return sparse.csr_matrix(
        (np.tile(w_k, 2), (np.r_[r_k, c_k], np.r_[c_k, r_k])),
        shape=(n, n), dtype=np.float32,
    )


# ── Infomap ────────────────────────────────────────────────────────────────────

def run_infomap(adj_sparse, n_trials=10, seed=42, silent=True):
    """
    Infomap two-level community detection on a weighted undirected graph.
    Returns dict: node_index (0-based) → module_id (1-based).
    """
    if _Infomap is None:
        raise ImportError("infomap required: pip install infomap")
    flags = "--two-level" + (" --silent" if silent else "")  # undirected is default in v2+
    im    = _Infomap(flags, num_trials=n_trials, seed=seed)
    cx    = adj_sparse.tocoo()
    for i, j, w in zip(cx.row, cx.col, cx.data):
        if i < j:
            im.add_link(int(i), int(j), float(w))
    im.run()
    return {node.node_id: node.module_id for node in im.nodes}


def filter_small_communities(assignments, min_size=400):
    """Set community ID to 0 for communities with ≤ min_size members."""
    counts = Counter(assignments.values())
    return {n: (c if counts[c] > min_size else 0) for n, c in assignments.items()}


def assignments_to_array(assignments, n_gray):
    """Convert {node_id: community_id} dict to int32 array of length n_gray."""
    arr = np.zeros(n_gray, dtype=np.int32)
    for nid, cid in assignments.items():
        if 0 <= nid < n_gray:
            arr[nid] = cid
    return arr


def save_community_cifti(community_array, template_img, out_path):
    """Save (n_gray,) int array as CIFTI dscalar.nii."""
    brain_ax  = template_img.header.get_axis(1)
    scalar_ax = nib.cifti2.ScalarAxis(['community'])
    nib.Cifti2Image(
        dataobj=community_array[np.newaxis, :].astype(np.float32),
        header=nib.cifti2.Cifti2Header.from_axes((scalar_ax, brain_ax)),
    ).to_filename(str(out_path))


# ── Network identity (consensus + template matching) ──────────────────────────

# Ordered as in consensus_maker_knowncolors.m: potential_colors = [1 2 10 9 3 5 6 11 16 15 7 8 17 12 4 14 13]
TEMPLATE_NETWORK_IDS = [1, 2, 10, 9, 3, 5, 6, 11, 16, 15, 7, 8, 17, 12, 4, 14, 13]

# Canonical template-network ID → name.  These IDs index netmap_viz.POWER_SURF
# (the rendered colours) and match the Networks_template.dscalar.nii encoding;
# netmap_viz imports this dict so the two never drift.  Validated by the
# assertion in netmap_viz (largest network = Default, second = CinguloOpercular).
NETWORK_NAMES = {
    0:  "Unassigned",
    1:  "Default",
    2:  "Visual_Lat",
    3:  "FrontoParietal",
    4:  "Visual_Med",
    5:  "DorsalAttn",
    6:  "Premotor",
    7:  "VentralAttn",
    8:  "Salience",
    9:  "CinguloOpercular",
    10: "Somatomotor_Hand",
    11: "Somatomotor_Face",
    12: "Auditory",
    13: "ParietalMemory",
    14: "PostMedTemporal",
    15: "AntMedTemporal",
    16: "ContextualAssoc",
    17: "Somatomotor_Leg",
}


def load_template_networks(template_path, brain_model):
    """
    Map Networks_template.dscalar.nii labels into the subject's grayordinate space.

    Both the template and subject CIFTIs use the 32k_fs_LR surface, so vertex
    indices align directly; only cortical grayordinates receive labels.

    Returns (n_gray,) int32; 0 = no template label.
    """
    tpl      = nib.load(str(template_path))
    tpl_data = tpl.get_fdata()[0].astype(np.int32)
    tpl_ax   = tpl.header.get_axis(1)

    L_label = np.zeros(32492, dtype=np.int32)
    R_label = np.zeros(32492, dtype=np.int32)
    for name, g_slice, bm in tpl_ax.iter_structures():
        if "CORTEX_LEFT" in name:
            L_label[bm.vertex] = tpl_data[g_slice]
        elif "CORTEX_RIGHT" in name:
            R_label[bm.vertex] = tpl_data[g_slice]

    out = np.zeros(brain_model["n_gray"], dtype=np.int32)
    if brain_model["L_slice"] is not None:
        out[brain_model["L_slice"]] = L_label[brain_model["L_verts"]]
    if brain_model["R_slice"] is not None:
        out[brain_model["R_slice"]] = R_label[brain_model["R_verts"]]
    return out


def _jaccard(mask_a, mask_b):
    inter = np.count_nonzero(mask_a & mask_b)
    if inter == 0:
        return 0.0
    return inter / np.count_nonzero(mask_a | mask_b)


def consensus_network_assignment(infomap_paths, template_labels, min_jaccard=0.1):
    """
    Collapse Infomap results across density thresholds and assign template
    network identities following consensus_maker_knowncolors (Gordon 2017).

    infomap_paths   : list of paths ordered lowest→highest density
    template_labels : (n_gray,) int32 from load_template_networks()

    Returns (n_gray,) int32 with TEMPLATE_NETWORK_IDS values (0 = unassigned).

    Algorithm (mirrors MATLAB):
      For each density column (low→high):
        1. Fill vertices with no assignment (0) from successively higher densities.
        2. Greedy Jaccard-match detected communities to template networks in
           TEMPLATE_NETWORK_IDS order.  For columns ≥3, a cross-density
           consistency check prevents a different community from stealing a
           template label that was already assigned in an earlier column.
      Collapse: take the lowest-density column as the primary output.  Replace
      any vertex whose label is not a standard template ID by the first
      higher-density assignment that carries a template ID.
    """
    raw    = [nib.load(str(p)).get_fdata()[0].astype(np.int32) for p in infomap_paths]
    n_gray = raw[0].shape[0]
    cort   = template_labels > 0          # only cortical verts have template labels

    all_recolored = []

    for c_idx, arr in enumerate(raw):

        # Step 1 — fill unassigned from higher-density columns
        col = arr.copy()
        for higher in raw[c_idx + 1:]:
            still_zero = col == 0
            if not still_zero.any():
                break
            col[still_zero] = higher[still_zero]

        # Step 2 — greedy template matching
        out_col   = np.zeros(n_gray, dtype=np.int32)
        remaining = list(np.unique(col[col > 0]))

        for tpl_id in TEMPLATE_NETWORK_IDS:
            tpl_mask = (template_labels == tpl_id) & cort
            if not tpl_mask.any() or not remaining:
                continue

            # Cross-density consistency (MATLAB: c > 2 check)
            if c_idx >= 2 and any(np.any(rc == tpl_id) for rc in all_recolored):
                prev_mask = np.zeros(n_gray, dtype=bool)
                for rc in all_recolored:
                    prev_mask |= rc == tpl_id
                prev_mask &= cort
            else:
                prev_mask = None

            best_j, best_det = 0.0, -1
            for det_id in remaining:
                det_mask = (col == det_id) & cort
                if prev_mask is not None and _jaccard(prev_mask, det_mask) < min_jaccard:
                    continue
                j = _jaccard(tpl_mask, det_mask)
                if j > best_j:
                    best_j, best_det = j, det_id

            if best_j >= min_jaccard and best_det >= 0:
                out_col[col == best_det] = tpl_id
                remaining.remove(best_det)

        # Unmatched communities keep IDs above the template range
        next_id = max(TEMPLATE_NETWORK_IDS) + 1
        for det_id in remaining:
            out_col[col == det_id] = next_id
            next_id += 1

        all_recolored.append(out_col)

    # Collapse: lowest-density is primary; replace non-template IDs from above
    out     = all_recolored[0].copy()
    non_tpl = ~np.isin(out, TEMPLATE_NETWORK_IDS + [0])
    for rc in all_recolored[1:]:
        if not non_tpl.any():
            break
        fix        = non_tpl & np.isin(rc, TEMPLATE_NETWORK_IDS)
        out[fix]   = rc[fix]
        non_tpl[fix] = False

    return out