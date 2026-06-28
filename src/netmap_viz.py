"""viz_group_helpers.py — shared helpers for network mapping surface visualisation.

All functions accept explicit path parameters so they work across subjects
without relying on module-level globals.
"""

from pathlib import Path
import gc
import io

# Conte69 32k inflated surfaces — same vertex space as CIFTI fMRI data.
# Used as the rendering geometry when surf_*_render is not explicitly provided.
# Paths come from neurox_config (the vendored assets/atlas copy by default).
from neurox_config import SURF_L_INFLATED as _SURF_L_INFLATED
from neurox_config import SURF_R_INFLATED as _SURF_R_INFLATED
CONTE69_SURF_L_INFLATED = str(_SURF_L_INFLATED)
CONTE69_SURF_R_INFLATED = str(_SURF_R_INFLATED)

import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from PIL import Image
from surfplot import Plot as SurfplotPlot

# ── Constants ─────────────────────────────────────────────────────────────────

DENSITY_TAGS = {
    "0.3%": "d0030", "0.4%": "d0040", "0.5%": "d0050",
    "1.0%": "d0100", "1.5%": "d0150", "2.0%": "d0200",
    "2.5%": "d0250", "3.0%": "d0300", "3.5%": "d0350",
    "4.0%": "d0400", "4.5%": "d0450", "5.0%": "d0500",
}

POWER_SURF = [
    (0.67, 0.67, 0.67),  # 0  unassigned / medial wall
    (1.00, 0.00, 0.00),  # 1  Default
    (0.00, 0.00, 0.60),  # 2  Visual_Lat
    (1.00, 1.00, 0.00),  # 3  FrontoParietal
    (1.00, 0.70, 0.40),  # 4  Visual_Med
    (0.00, 1.00, 0.00),  # 5  DorsalAttn
    (1.00, 0.60, 1.00),  # 6  Premotor
    (0.00, 0.60, 0.60),  # 7  VentralAttn
    (0.00, 0.00, 0.00),  # 8  Salience
    (0.35, 0.00, 0.65),  # 9  CinguloOpercular
    (0.20, 1.00, 1.00),  # 10 Somatomotor_Hand
    (1.00, 0.50, 0.00),  # 11 Somatomotor_Face
    (0.65, 0.25, 1.00),  # 12 Auditory
    (0.00, 0.20, 0.40),  # 13 ParietalMemory
    (0.60, 1.00, 0.60),  # 14 PostMedTemporal
    (0.00, 0.00, 1.00),  # 15 AntMedTemporal
    (1.00, 1.00, 0.80),  # 16 ContextualAssoc
    (0.00, 0.40, 0.00),  # 17 Somatomotor_Leg
]

# NETWORK_NAMES (ID → name) and TEMPLATE_NETWORK_IDS (size-ordered matching
# priority, Gordon 2017) live in netmap as the single source of truth; the
# POWER_SURF list above is index-aligned to those IDs.  Re-exported here so
# `from netmap_viz import NETWORK_NAMES, TEMPLATE_NETWORK_IDS` still works.
from netmap import NETWORK_NAMES, TEMPLATE_NETWORK_IDS

CORTEX_N = 59412  # CIFTI fs_LR_32k cortex (29,696 L + 29,716 R)

# ── Path helpers ──────────────────────────────────────────────────────────────

def get_surf_paths(sub, fmriprep_dir):
    """Return (surf_l, surf_r) midthickness path strings for a subject."""
    anat = Path(fmriprep_dir) / sub / "anat"
    surf_l = str(sorted(anat.glob(f"{sub}_*hemi-L*den-32k*midthickness.surf.gii"))[0])
    surf_r = str(sorted(anat.glob(f"{sub}_*hemi-R*den-32k*midthickness.surf.gii"))[0])
    return surf_l, surf_r


def get_inflated_surf_paths(sub, fmriprep_dir):
    """Return (surf_l, surf_r) inflated path strings for a subject.

    Tries fmriprep subject-specific inflated surfaces first, then falls back
    to the Conte69 template (same 32k_fs_LR vertex space, vertex indices align).
    """
    try:
        anat = Path(fmriprep_dir) / sub / "anat"
        surf_l = str(sorted(anat.glob(f"{sub}_*hemi-L*den-32k*inflated.surf.gii"))[0])
        surf_r = str(sorted(anat.glob(f"{sub}_*hemi-R*den-32k*inflated.surf.gii"))[0])
        return surf_l, surf_r
    except (IndexError, FileNotFoundError):
        return CONTE69_SURF_L_INFLATED, CONTE69_SURF_R_INFLATED


def get_available_densities(sub, out_dir):
    """Return {label: tag} for density thresholds with existing infomap dscalars."""
    out = Path(out_dir) / sub
    return {label: tag for label, tag in DENSITY_TAGS.items()
            if (out / f"infomap_{tag}.dscalar.nii").exists()}

# ── Data loading ──────────────────────────────────────────────────────────────

def load_community_fullmesh(dscalar_path, surf_l, surf_r):
    """Map CIFTI dscalar community IDs onto full 32k L/R vertex arrays."""
    img      = nib.load(str(dscalar_path))
    data     = img.get_fdata()[0]
    brain_ax = img.header.get_axis(1)
    n_L = nib.load(surf_l).darrays[0].data.shape[0]
    n_R = nib.load(surf_r).darrays[0].data.shape[0]
    L, R = np.zeros(n_L), np.zeros(n_R)
    for name, g_slice, bm in brain_ax.iter_structures():
        if   "CORTEX_LEFT"  in name: L[bm.vertex] = data[g_slice]
        elif "CORTEX_RIGHT" in name: R[bm.vertex] = data[g_slice]
    return L, R

# ── Colormap helpers ──────────────────────────────────────────────────────────

def make_community_cmap(n):
    """Generic discrete colormap for n raw Infomap communities (0 = gray)."""
    base = (list(plt.cm.tab20.colors)
            + list(plt.cm.tab20b.colors)
            + list(plt.cm.tab20c.colors))
    colors = [(0.82, 0.82, 0.82)] + base[:n]
    return mcolors.ListedColormap(colors[:n + 1])


def power_surf_cmap():
    """ListedColormap covering canonical network IDs 0..17."""
    return mcolors.ListedColormap(POWER_SURF, name="power_surf")


def power_surf_legend_patches(present_ids):
    """Return legend patches for whichever canonical IDs appear in the data."""
    return [
        mpatches.Patch(color=POWER_SURF[nid], label=NETWORK_NAMES[nid])
        for nid in sorted(present_ids)
        if nid in NETWORK_NAMES and nid != 0
    ]

# ── Single-panel left-lateral rendering ──────────────────────────────────────

def render_left_lateral_to_image(L, surf_l, cmap, color_range,
                                  size=(500, 350), zoom=1.7,
                                  brightness=0.6, dpi=100,
                                  surf_l_render=None):
    """Render a left-lateral view of vertex array L to a PIL Image.

    surf_l_render : surface used for the 3D mesh shape (e.g. inflated).
                    Defaults to surf_l (midthickness) when None.
    """
    p = SurfplotPlot(
        surf_lh=surf_l_render if surf_l_render is not None else surf_l,
        layout="row", views=["lateral"],
        size=size, zoom=zoom, brightness=brightness,
        background=(1, 1, 1),
    )
    p.add_layer(
        L.astype(float),
        cmap=cmap, color_range=color_range,
        cbar=False, zero_transparent=False,
    )
    fig = p.build(colorbar=False)
    del p
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()

# ── Full 4-view publication render ────────────────────────────────────────────

_PANEL_LABELS = ["L lateral", "L medial", "R lateral", "R medial"]


def _label_panels(fig):
    brain_axes = sorted(
        [ax for ax in fig.axes if ax.get_position().width > 0.05],
        key=lambda ax: ax.get_position().x0,
    )[:4]
    top_y = max(ax.get_position().y1 for ax in brain_axes)
    if len(brain_axes) == 4:
        for ax, lbl in zip(brain_axes, _PANEL_LABELS):
            pos = ax.get_position()
            fig.text(pos.x0 + pos.width / 2, top_y + 0.01, lbl,
                     ha="center", va="bottom", fontsize=9)
    else:
        pos = brain_axes[0].get_position()
        for i, lbl in enumerate(_PANEL_LABELS):
            x = pos.x0 + pos.width * (i + 0.5) / 4
            fig.text(x, top_y + 0.01, lbl, ha="center", va="bottom", fontsize=9)


def render_pub(L, R, surf_l, surf_r,
               title=None, out_path=None,
               cmap=None, color_range=None,
               size=(1600, 300), zoom=1.7, brightness=0.6,
               show_legend=True, dpi=150,
               surf_l_render=None, surf_r_render=None):
    """Render a 4-view brain map (L lateral, L medial, R lateral, R medial).

    surf_l_render / surf_r_render : surfaces used for the 3D mesh shape
        (e.g. inflated). Default to surf_l / surf_r (midthickness) when None.
    """
    if cmap is None:
        cmap = power_surf_cmap()
    if color_range is None:
        color_range = (0, len(POWER_SURF) - 1)

    p = SurfplotPlot(
        surf_lh=surf_l_render if surf_l_render is not None else surf_l,
        surf_rh=surf_r_render if surf_r_render is not None else surf_r,
        layout="row", views=["lateral", "medial"],
        size=size, zoom=zoom, brightness=brightness,
        background=(1, 1, 1),
    )
    p.add_layer(
        np.concatenate([L, R]).astype(float),
        cmap=cmap, color_range=color_range,
        cbar=False, zero_transparent=False,
    )
    fig = p.build(colorbar=False)
    del p
    _label_panels(fig)

    if title:
        fig.suptitle(title, fontsize=13, y=1.12)

    if show_legend:
        present = sorted({int(v) for v in np.unique(L)} | {int(v) for v in np.unique(R)})
        patches = power_surf_legend_patches(present)
        if patches:
            fig.legend(handles=patches, loc="lower center",
                       ncol=min(6, len(patches)), fontsize=9,
                       bbox_to_anchor=(0.5, -0.06), frameon=False)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved → {out_path}")

    return fig

# ── Group left-lateral grid ───────────────────────────────────────────────────

def plot_group_left_lateral(subjects, density_tag, out_dir, fmriprep_dir,
                             palette="matched_or_raw",
                             nrows=3, ncols=3,
                             panel_size=(500, 350), zoom=1.7, brightness=0.6,
                             fig_dpi=100, out_path=None,
                             surf_render="inflated",
                             group_avg_path=None,
                             group_avg_label="Group average"):
    """Plot a grid of left-lateral brain views for multiple subjects at one density.

    palette         : "matched_or_raw"  use _matched.dscalar if present, else raw (tab20)
                      "raw"             always use raw infomap IDs (tab20)
                      "matched"         require _matched.dscalar; skip subject if missing
    surf_render     : "inflated" (default) or "midthickness" — mesh shape used for rendering
    group_avg_path  : optional dscalar to render as a header panel above the subject grid.
                      IDs ≤ 17 are auto-detected as canonical (power_surf palette);
                      larger IDs fall back to raw tab20. Uses Conte69 inflated surface.
    group_avg_label : title for the group-average panel.
    """
    from matplotlib import gridspec as _gs

    out_dir = Path(out_dir)
    imgs, labels = [], []
    present_canonical_ids = set()

    for sub in subjects:
        matched_path = out_dir / sub / f"infomap_{density_tag}_matched.dscalar.nii"
        raw_path     = out_dir / sub / f"infomap_{density_tag}.dscalar.nii"

        if palette == "matched" and not matched_path.exists():
            print(f"  {sub}: matched file missing — skipping")
            continue
        use_power_surf = (palette in ("matched_or_raw", "matched")
                          and matched_path.exists())
        path = matched_path if use_power_surf else raw_path

        if not path.exists():
            print(f"  {sub}: {path.name} not found — skipping")
            continue

        try:
            surf_l, surf_r = get_surf_paths(sub, fmriprep_dir)
        except (IndexError, FileNotFoundError):
            print(f"  {sub}: surface files not found — skipping")
            continue

        if surf_render == "inflated":
            surf_l_r, _ = get_inflated_surf_paths(sub, fmriprep_dir)
        else:
            surf_l_r = surf_l

        L, _ = load_community_fullmesh(path, surf_l, surf_r)

        if use_power_surf:
            L = np.where((L >= 0) & (L < len(POWER_SURF)), L, 0)
            cmap        = power_surf_cmap()
            color_range = (0, len(POWER_SURF) - 1)
            present_canonical_ids |= {int(v) for v in np.unique(L)}
        else:
            n_comm      = int(L.max()) if L.max() > 0 else 1
            cmap        = make_community_cmap(n_comm)
            color_range = (0, n_comm)

        img = render_left_lateral_to_image(
            L, surf_l, cmap, color_range,
            size=panel_size, zoom=zoom, brightness=brightness, dpi=fig_dpi,
            surf_l_render=surf_l_r,
        )
        gc.collect()
        imgs.append(img)
        labels.append(sub)
        print(f"  {sub}: rendered ({'canonical' if use_power_surf else 'raw'})")

    n = len(imgs)
    if n == 0:
        print("No subjects rendered.")
        return None

    # ── Render group average ───────────────────────────────────────────────────
    grp_img = None
    if group_avg_path is not None:
        group_avg_path = Path(group_avg_path)
        if group_avg_path.exists():
            L_avg, _ = load_community_fullmesh(
                group_avg_path,
                CONTE69_SURF_L_INFLATED,
                CONTE69_SURF_R_INFLATED,
            )
            max_id = int(L_avg.max())
            if max_id <= len(POWER_SURF) - 1:
                L_avg = np.where((L_avg >= 0) & (L_avg < len(POWER_SURF)), L_avg, 0)
                cmap_avg        = power_surf_cmap()
                color_range_avg = (0, len(POWER_SURF) - 1)
                present_canonical_ids |= {int(v) for v in np.unique(L_avg)}
            else:
                cmap_avg        = make_community_cmap(max_id)
                color_range_avg = (0, max_id)
            grp_img = render_left_lateral_to_image(
                L_avg, CONTE69_SURF_L_INFLATED, cmap_avg, color_range_avg,
                size=panel_size, zoom=zoom, brightness=brightness, dpi=fig_dpi,
                surf_l_render=CONTE69_SURF_L_INFLATED,
            )
            gc.collect()
            print(f"  group average: rendered from {group_avg_path.name}")
        else:
            print(f"  group_avg_path not found: {group_avg_path}")

    patches = power_surf_legend_patches(present_canonical_ids)
    legend_height = 0.55 if patches else 0.0

    # ── Build figure ───────────────────────────────────────────────────────────
    density_label = next(
        (lbl for lbl, t in DENSITY_TAGS.items() if t == density_tag), density_tag
    )

    if grp_img is not None:
        total_rows = 1 + nrows
        row_h      = 3.2
        fig_h      = total_rows * row_h + legend_height
        fig = plt.figure(figsize=(ncols * 4, fig_h))
        gs  = _gs.GridSpec(
            total_rows, ncols, figure=fig,
            height_ratios=[1.0] * total_rows,
            hspace=0.4, wspace=0.05,
        )
        ax_avg = fig.add_subplot(gs[0, :])
        ax_avg.imshow(grp_img)
        ax_avg.set_title(group_avg_label, fontsize=11, pad=4)
        ax_avg.axis("off")

        for i in range(nrows * ncols):
            row, col = divmod(i, ncols)
            ax = fig.add_subplot(gs[row + 1, col])
            if i < n:
                ax.imshow(imgs[i])
                ax.set_title(labels[i], fontsize=10, pad=4)
            ax.axis("off")

        fig.suptitle(f"Left lateral  |  density = {density_label}",
                     fontsize=14, y=1.02)
        bottom_frac = legend_height / fig_h if patches else 0.0
        fig.subplots_adjust(top=0.93, bottom=bottom_frac + 0.02,
                            left=0.02, right=0.98,
                            hspace=0.35, wspace=0.05)
        if patches:
            fig.legend(
                handles=patches,
                loc="lower center",
                ncol=min(6, len(patches)),
                fontsize=8,
                bbox_to_anchor=(0.5, 0.0),
                frameon=False,
                handlelength=1.2,
                handleheight=1.0,
            )
    else:
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(ncols * 4, nrows * 3.2 + legend_height))
        axes = np.array(axes).flatten()
        for i, ax in enumerate(axes):
            if i < n:
                ax.imshow(imgs[i])
                ax.set_title(labels[i], fontsize=10, pad=4)
            ax.axis("off")

        fig.suptitle(f"Left lateral  |  density = {density_label}",
                     fontsize=14, y=1.01)
        if patches:
            fig.legend(
                handles=patches,
                loc="lower center",
                ncol=min(6, len(patches)),
                fontsize=8,
                bbox_to_anchor=(0.5, 0.0),
                frameon=False,
                handlelength=1.2,
                handleheight=1.0,
            )
            fig.tight_layout(rect=[0, legend_height / (nrows * 3.2 + legend_height), 1, 1])
        else:
            fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=fig_dpi, bbox_inches="tight", facecolor="white")
        print(f"Saved → {out_path}")

    return fig

# ── Per-subject density plot ─────────────────────────────────────────────────

def plot_density(sub, label, tag, out_dir, surf_l, surf_r,
                 fig_dir=None, save=False, palette="auto", dpi=90,
                 surf_l_render=CONTE69_SURF_L_INFLATED,
                 surf_r_render=CONTE69_SURF_R_INFLATED):
    """Plot a subject's Infomap communities on cortex (4-view, surfplot).

    tag may include a suffix, e.g. "d0250_matched". The dscalar path is
    constructed as: out_dir/sub/infomap_{tag}.dscalar.nii

    palette        : "auto"       → power_surf if tag contains "matched"/"recolored",
                                    else raw tab20
                     "power_surf" → canonical Gordon/MSC palette (IDs already matched)
                     "tab20"      → generic discrete palette for raw Infomap IDs
    surf_l_render  : surface used for the 3D mesh shape. Defaults to Conte69
    surf_r_render    inflated; pass surf_l/surf_r to revert to midthickness.
    """
    path = Path(out_dir) / sub / f"infomap_{tag}.dscalar.nii"
    if not path.exists():
        print(f"File not found: {path}")
        return None

    L, R = load_community_fullmesh(path, surf_l, surf_r)

    if palette == "auto":
        palette = ("power_surf"
                   if any(k in tag for k in ("matched", "recolored"))
                   else "tab20")

    if palette == "power_surf":
        L = np.where((L >= 0) & (L < len(POWER_SURF)), L, 0)
        R = np.where((R >= 0) & (R < len(POWER_SURF)), R, 0)
        cmap        = power_surf_cmap()
        color_range = (0, len(POWER_SURF) - 1)
        title_extra = "canonical palette"
        show_legend = True
    else:
        n_comm      = int(max(L.max(), R.max()))
        cmap        = make_community_cmap(n_comm)
        color_range = (0, n_comm)
        title_extra = f"{n_comm} communities (raw IDs)"
        show_legend = False

    out_path = None
    if save and fig_dir is not None:
        suffix = "_canonical" if palette == "power_surf" else ""
        out_path = Path(fig_dir) / sub / f"network_map_{tag}{suffix}.jpeg"

    fig = render_pub(
        L, R, surf_l, surf_r,
        title=f"{sub}  |  density = {label}  |  {title_extra}",
        out_path=out_path,
        cmap=cmap, color_range=color_range,
        show_legend=show_legend, dpi=dpi,
        surf_l_render=surf_l_render,
        surf_r_render=surf_r_render,
    )
    plt.show()
    return fig


# ── Template sanity check ─────────────────────────────────────────────────────

def check_template_mapping(template_path):
    """Print ranked network sizes and assert Default / CinguloOpercular are top-2."""
    data = nib.load(str(template_path)).get_fdata()[0].astype(int)
    ids, counts = np.unique(data, return_counts=True)
    order  = np.argsort(-counts)
    ranked = [(int(ids[i]), int(counts[i])) for i in order]

    print(f"{'rank':>4}  {'id':>4}  {'count':>7}   network")
    for rank, (nid, cnt) in enumerate(ranked[:8], start=1):
        name = NETWORK_NAMES.get(nid, f"<id {nid} unmapped>")
        print(f"{rank:>4}  {nid:>4}  {cnt:>7}   {name}")

    largest_id = ranked[0][0]
    second_id  = next(
        (nid for nid, _ in ranked
         if nid != 0 and nid in NETWORK_NAMES and nid != largest_id), None
    )
    assert NETWORK_NAMES.get(largest_id) == "Default", (
        f"Largest is id={largest_id} ({NETWORK_NAMES.get(largest_id, '?')}), "
        f"expected Default."
    )
    assert NETWORK_NAMES.get(second_id) == "CinguloOpercular", (
        f"Second-largest is id={second_id} "
        f"({NETWORK_NAMES.get(second_id, '?')}), expected CinguloOpercular."
    )
    print("\n✓ Mapping consistent: Default and CinguloOpercular are top-2.")


# ── Template surface loading ──────────────────────────────────────────────────

def load_template_surf(template_path, surf_l, surf_r):
    """Map the network template dscalar onto full fs_LR_32k L/R vertex arrays."""
    img      = nib.load(str(template_path))
    data     = img.get_fdata()[0]
    brain_ax = img.header.get_axis(1)
    n_L = nib.load(surf_l).darrays[0].data.shape[0]
    n_R = nib.load(surf_r).darrays[0].data.shape[0]
    L, R = np.zeros(n_L), np.zeros(n_R)
    for name, g_slice, bm in brain_ax.iter_structures():
        if   "CORTEX_LEFT"  in name: L[bm.vertex] = data[g_slice]
        elif "CORTEX_RIGHT" in name: R[bm.vertex] = data[g_slice]
    L = np.nan_to_num(L, nan=0).astype(int)
    R = np.nan_to_num(R, nan=0).astype(int)
    L[(L < 0) | (L >= len(POWER_SURF))] = 0
    R[(R < 0) | (R >= len(POWER_SURF))] = 0
    return L, R

# ── Template matching ─────────────────────────────────────────────────────────

def _load_template_cortex(template_path):
    img  = nib.load(str(template_path))
    data = img.get_fdata()[0].astype(int)
    data[(data < 0) | (data >= len(POWER_SURF))] = 0
    return data[:CORTEX_N]


def _greedy_match_cortex(subj_ctx, template_ctx, min_jaccard=0.10):
    """Greedy hierarchical exclusive matching of cortical community labels to
    canonical template networks (Gordon 2017).

    ``subj_ctx`` and ``template_ctx`` are (CORTEX_N,) int arrays.  Iterates over
    canonical networks in ``TEMPLATE_NETWORK_IDS`` order; each claims the
    best-overlapping unclaimed subject community (one-to-one), preventing small
    networks from stealing labels from large ones.

    Returns (relabeled_ctx (CORTEX_N,) int, match_log).
    """
    relabeled  = np.zeros_like(subj_ctx)
    remaining  = [c for c in np.unique(subj_ctx) if c != 0]
    subj_masks = {cid: (subj_ctx == cid) for cid in remaining}
    subj_sizes = {cid: int(m.sum()) for cid, m in subj_masks.items()}
    match_log  = []

    for tpl_id in TEMPLATE_NETWORK_IDS:
        tmpl_mask = (template_ctx == tpl_id)
        if not tmpl_mask.any():
            match_log.append({
                "tpl_id": tpl_id, "tpl_name": NETWORK_NAMES.get(tpl_id, "?"),
                "subj_id": 0, "size": 0, "best_j": 0.0,
            })
            continue

        best_j, best_cid = 0.0, -1
        for cid in remaining:
            inter = np.count_nonzero(subj_masks[cid] & tmpl_mask)
            if inter == 0:
                continue
            j = inter / np.count_nonzero(subj_masks[cid] | tmpl_mask)
            if j > best_j:
                best_j, best_cid = j, cid

        if best_j >= min_jaccard:
            relabeled[subj_masks[best_cid]] = tpl_id
            remaining.remove(best_cid)
            assigned_cid, assigned_size = best_cid, subj_sizes[best_cid]
        else:
            assigned_cid, assigned_size = 0, 0

        match_log.append({
            "tpl_id":   tpl_id,
            "tpl_name": NETWORK_NAMES.get(tpl_id, "?"),
            "subj_id":  assigned_cid,
            "size":     assigned_size,
            "best_j":   round(best_j, 4),
        })

    return relabeled, match_log


def match_to_template(dscalar_path, template_path, min_jaccard=0.10, verbose=False):
    """Relabel a subject's Infomap dscalar to canonical network IDs (0..17).

    Implements Gordon (2017) hierarchical exclusive matching: iterate over
    canonical networks large→small; each canonical network claims the
    best-overlapping unclaimed subject community. One-to-one assignment
    prevents small networks from stealing labels from large ones.

    Returns (relabeled, ref_img, match_log).
    """
    template_ctx = _load_template_cortex(template_path)
    subj_img = nib.load(str(dscalar_path))
    subj     = subj_img.get_fdata()[0].astype(int)

    rel_ctx, match_log   = _greedy_match_cortex(subj[:CORTEX_N], template_ctx, min_jaccard)
    relabeled            = np.zeros_like(subj)
    relabeled[:CORTEX_N] = rel_ctx

    if verbose:
        print(f"  {'tpl_id':>6}  {'canonical':>22}  {'subj_id':>7}  {'size':>6}  {'jacc':>5}  flag")
        for r in match_log:
            flag = "UNMATCHED" if r["subj_id"] == 0 else ""
            print(f"  {r['tpl_id']:>6}  {r['tpl_name']:>22}  {r['subj_id']:>7}  "
                  f"{r['size']:>6}  {r['best_j']:>5.2f}  {flag}")

    return relabeled, subj_img, match_log


def save_matched_dscalar(relabeled, ref_img, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_img = nib.Cifti2Image(
        relabeled[np.newaxis, :].astype(np.float32),
        header=ref_img.header,
        nifti_header=ref_img.nifti_header,
    )
    nib.save(new_img, str(out_path))
    return out_path


def canonical_network_map(raw_dscalar_path, template_path, surf_l_path, surf_r_path,
                          min_comm_size=400, min_piece_mm2=30.0, min_jaccard=0.10):
    """Paper-faithful canonical vertex-wise network map for ONE density (Gordon 2017).

    Applies the three regularisation steps the bare ``match_to_template`` skips —
    the same recipe the parcel path runs in ``watershed_results`` §6
    (``_remove_small_parcel_communities`` → ``_match_communities_to_template`` →
    ``fill_network_map``):

      1. drop Infomap communities ≤ ``min_comm_size`` grayordinates (the raw
         ``infomap_*`` maps are normally pre-filtered at 400, but re-applied so
         the step is explicit and robust to unfiltered inputs);
      2. greedy hierarchical exclusive match of the survivors to the canonical
         networks (``_greedy_match_cortex``);
      3. remove < ``min_piece_mm2`` contiguous network pieces and dilate
         neighbouring labels into every unlabelled cortical vertex
         (``parcel_network_structure.fill_network_map``) — the mechanism behind
         the paper's near-complete cortical coverage.

    Returns (canonical_array (n_gray,) int32, ref_img).
    """
    # Imported lazily to avoid a heavy import cycle at module load.
    from parcel_network_structure import fill_network_map

    subj_img = nib.load(str(raw_dscalar_path))
    subj     = subj_img.get_fdata()[0].astype(int)

    # 1. small-community removal (count over the full grayordinate space)
    vals, counts = np.unique(subj[subj > 0], return_counts=True)
    drop = vals[counts <= min_comm_size]
    if drop.size:
        subj = np.where(np.isin(subj, drop), 0, subj)

    # 2. greedy template match (cortex only)
    template_ctx         = _load_template_cortex(template_path)
    rel_ctx, _           = _greedy_match_cortex(subj[:CORTEX_N], template_ctx, min_jaccard)
    canonical            = np.zeros_like(subj)
    canonical[:CORTEX_N] = rel_ctx
    # Keep only standard template IDs before the spatial fill.
    canonical[~np.isin(canonical, TEMPLATE_NETWORK_IDS)] = 0

    # 3. remove small pieces + neighbour-dilation fill
    canonical = fill_network_map(canonical, subj_img, surf_l_path, surf_r_path,
                                 min_piece_mm2=min_piece_mm2)
    return canonical.astype(np.int32), subj_img


def match_and_save(sub, tag, out_dir, template_path,
                   min_jaccard=0.10, verbose=True, save_log=True):
    """Match raw infomap communities to canonical networks and save dscalar + log."""
    out_dir = Path(out_dir)
    src = out_dir / sub / f"infomap_{tag}.dscalar.nii"
    dst = out_dir / sub / f"infomap_{tag}_matched.dscalar.nii"
    log = out_dir / sub / f"infomap_{tag}_matchlog.tsv"

    if not src.exists():
        print(f"  {src} not found — skipping")
        return None, []

    print(f"\n— {sub}  {tag} —")
    relabeled, ref, match_log = match_to_template(
        src, template_path, min_jaccard=min_jaccard, verbose=verbose,
    )
    save_matched_dscalar(relabeled, ref, dst)

    if save_log:
        cols = ["tpl_id", "tpl_name", "subj_id", "size", "best_j"]
        with open(log, "w") as f:
            f.write("\t".join(cols) + "\n")
            for r in match_log:
                f.write("\t".join(str(r[c]) for c in cols) + "\n")

    n_matched = len([c for c in np.unique(relabeled) if c != 0])
    print(f"→ {n_matched} canonical networks recovered → {dst.name}")
    return dst, match_log
