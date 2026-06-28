"""
Group-level parcel-network figures (surface grids, graph metrics, participation).
Sections:
  2. Figure S4-style 3×3 network grid (left hemisphere, lateral+medial)
  3. Spring-embedded grids per density
  4. Group graph metrics plot
  5. Participation coefficient boxplot per network
"""

import os
import sys, gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap
import io
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from nilearn import plotting as nl_plotting

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from netmap_viz import (
    CONTE69_SURF_L_INFLATED, CONTE69_SURF_R_INFLATED,
    get_surf_paths, get_inflated_surf_paths,
    load_community_fullmesh, make_community_cmap,
)
from parcel_network_structure import NETWORK_COLORS

PATIENT_SUBSET = os.environ.get("PATIENT_SUBSET", "OUD")
from neurox_config import DATA_DIR as _DATA_ROOT, RESULTS_DIR as _RESULTS_ROOT
DATA_DIR     = _DATA_ROOT / PATIENT_SUBSET
OUT_DIR      = _RESULTS_ROOT / PATIENT_SUBSET / "parcel_network" / "gradient"
FIG_DIR      = OUT_DIR
FMRIPREP_DIR = DATA_DIR / "fmriprep_outputs"

SUBJECTS = [
    "sub-522CPO", "sub-525CPO", "sub-526CPO",
    "sub-529CPO", "sub-530CPO", "sub-534CPO",
    "sub-536CPO", "sub-538CPO", "sub-540CPO",
]
DENSITIES      = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020,
                  0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
PLOT_DENSITIES = [0.005, 0.010, 0.020, 0.050]

NETWORK_LABELS = {
    0:  "Unassigned",       1:  "Default",           2:  "Lateral Visual",
    3:  "Somatomotor",      4:  "Cingulo-Opercular",  5:  "Fronto-Parietal",
    6:  "Dorsal Attention",  7:  "Ventral Attention",  8:  "Salience",
    9:  "Parietal Memory",  10: "Contextual Assoc.",  11: "Medial Visual",
    12: "Motor Foot",       13: "Auditory",           14: "Extra",
}

(FIG_DIR / "group").mkdir(parents=True, exist_ok=True)


def network_cmap():
    max_id = max(NETWORK_COLORS.keys())
    colors = [NETWORK_COLORS.get(i, "#cccccc") for i in range(max_id + 1)]
    return ListedColormap(colors), max_id


def make_network_panel(dscalar_path, surf_l, surf_l_render, net_cmap, n_nets, dpi=100):
    """Left hemisphere lateral + medial stacked (Figure S4 style)."""
    L, _ = load_community_fullmesh(str(dscalar_path), surf_l, surf_l)
    L    = np.clip(L, 0, n_nets).astype(float)
    imgs = []
    for view in ["lateral", "medial"]:
        fig = nl_plotting.plot_surf(
            surf_mesh=surf_l_render, surf_map=L,
            hemi="left", view=view,
            cmap=net_cmap, vmin=0, vmax=n_nets,
            colorbar=False,
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig); buf.seek(0)
        imgs.append(PILImage.open(buf).copy())
    w = max(i.width for i in imgs)
    h = sum(i.height for i in imgs)
    panel = PILImage.new("RGB", (w, h), (255, 255, 255))
    y = 0
    for i in imgs:
        panel.paste(i, ((w - i.width) // 2, y)); y += i.height
    return panel


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Figure S4-style network grid
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Section 2: Figure S4-style network grid")
print("=" * 60)

net_cmap, n_nets = network_cmap()
NCOLS     = 3
PANEL_DPI = 100

subject_panels = {}
for sub in SUBJECTS:
    dscalar = OUT_DIR / sub / "network_map.dscalar.nii"
    if not dscalar.exists():
        print(f"  {sub}: network_map.dscalar.nii missing — skipping")
        subject_panels[sub] = None
        continue
    try:
        surf_l, _       = get_surf_paths(sub, FMRIPREP_DIR)
        surf_l_render, _ = get_inflated_surf_paths(sub, FMRIPREP_DIR)
    except (IndexError, FileNotFoundError):
        surf_l = surf_l_render = CONTE69_SURF_L_INFLATED

    print(f"  {sub} ...", end="", flush=True)
    subject_panels[sub] = make_network_panel(
        dscalar, surf_l, surf_l_render, net_cmap, n_nets, dpi=PANEL_DPI
    )
    plt.close("all"); gc.collect()
    print(" done")

valid = [p for p in subject_panels.values() if p is not None]
if valid:
    pw    = max(p.width  for p in valid)
    ph    = max(p.height for p in valid)
    nrows = (len(SUBJECTS) + NCOLS - 1) // NCOLS

    LEGEND_FRAC = 0.12
    fig = plt.figure(figsize=(NCOLS * pw / PANEL_DPI,
                               nrows * ph / PANEL_DPI + 1.0))
    gs  = gridspec.GridSpec(nrows, NCOLS, figure=fig,
                            hspace=0.08, wspace=0.02, bottom=LEGEND_FRAC)

    for idx, sub in enumerate(SUBJECTS):
        ax    = fig.add_subplot(gs[idx // NCOLS, idx % NCOLS])
        panel = subject_panels.get(sub)
        if panel is not None:
            ax.imshow(np.array(panel))
        else:
            ax.text(0.5, 0.5, f"{sub}\nmissing", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="gray")
        ax.set_xlabel(sub, fontsize=8, labelpad=3)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    for idx in range(len(SUBJECTS), nrows * NCOLS):
        fig.add_subplot(gs[idx // NCOLS, idx % NCOLS]).set_visible(False)

    patches = [
        mpatches.Patch(color=NETWORK_COLORS[i], label=NETWORK_LABELS.get(i, f"Net {i}"))
        for i in sorted(NETWORK_COLORS.keys()) if i > 0
    ]
    fig.legend(handles=patches, loc="lower center", ncol=min(7, len(patches)),
               fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.2, handletextpad=0.4, columnspacing=0.8)
    fig.suptitle(
        "Subject-specific parcellations and putative network identity of each parcel",
        fontsize=11, y=1.005)

    out_fig = FIG_DIR / "group" / "parcel_network_grid_S4.jpeg"
    fig.savefig(str(out_fig), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {out_fig}")
else:
    print("No panels generated.")


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Spring-embedded grids
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Section 3: Spring-embedded grids")
print("=" * 60)

for d in PLOT_DENSITIES:
    tag     = f"d{int(round(d * 10000)):04d}"
    out_fig = FIG_DIR / "group" / f"parcel_spring_{tag}_grid.jpeg"
    print(f"\nRendering spring grid {d*100:.1f}% ...")
    ncols     = 3
    nrows     = (len(SUBJECTS) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.5 * nrows))
    axes_flat = list(axes.flat)

    for ax, sub in zip(axes_flat, SUBJECTS):
        img_path = OUT_DIR / sub / f"spring_{tag}.png"
        if img_path.exists():
            ax.imshow(PILImage.open(str(img_path)))
            ax.set_title(sub, fontsize=9)
        else:
            ax.text(0.5, 0.5, f"{sub}\nspring_{tag}.png\nnot found",
                    ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.axis("off")

    for ax in axes_flat[len(SUBJECTS):]:
        ax.set_visible(False)

    plt.suptitle(f"Spring-embedded layouts — density {d*100:.1f}%", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(str(out_fig), dpi=150, bbox_inches="tight")
    plt.close(fig); plt.close("all"); gc.collect()
    print(f"  Saved: {out_fig}")


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Group graph metrics
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Section 4: Group graph metrics")
print("=" * 60)

all_metrics = []
for sub in SUBJECTS:
    csv_path = OUT_DIR / sub / "graph_metrics.csv"
    if csv_path.exists():
        df = pd.read_csv(str(csv_path))
        df["subject"] = sub
        all_metrics.append(df)

if all_metrics:
    df_all = pd.concat(all_metrics, ignore_index=True)
    df_grp = (df_all
              .groupby("density")[["modularity", "global_efficiency"]]
              .agg(["mean", "std"])
              .reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for sub in SUBJECTS:
        df_s = df_all[df_all["subject"] == sub]
        axes[0].plot(df_s["density"] * 100, df_s["modularity"],        alpha=0.5, lw=1.2, label=sub)
        axes[1].plot(df_s["density"] * 100, df_s["global_efficiency"], alpha=0.5, lw=1.2, label=sub)

    for ax, col, ylabel, title in zip(
        axes,
        ["modularity", "global_efficiency"],
        ["Modularity Q", "Global efficiency"],
        ["Modularity vs. density", "Global efficiency vs. density"],
    ):
        mu = df_grp[(col, "mean")]
        sd = df_grp[(col, "std")]
        xs = df_grp["density"] * 100
        ax.plot(xs, mu, "k-", lw=2.5, label="Group mean")
        ax.fill_between(xs, mu - sd, mu + sd, color="k", alpha=0.15)
        ax.set_xlabel("Graph density (%)"); ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Group graph metrics — parcel-level network structure", fontsize=13)
    plt.tight_layout()
    out_fig = FIG_DIR / "group" / "parcel_group_graph_metrics.jpeg"
    fig.savefig(str(out_fig), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_fig}")
    print("\nGroup-average graph metrics:")
    print(df_grp.to_string(index=False))
else:
    print("No graph_metrics.csv found.")


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Participation coefficient boxplot per network
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Section 5: Participation coefficient boxplot")
print("=" * 60)

all_pc = []
for sub in SUBJECTS:
    pc_path  = OUT_DIR / sub / "graph_metrics_pc.csv"
    map_path = OUT_DIR / sub / "consensus_network.npy"
    if pc_path.exists() and map_path.exists():
        df_pc            = pd.read_csv(str(pc_path))
        consensus        = np.load(str(map_path))
        df_pc["network"] = consensus[:len(df_pc)].astype(int)
        df_pc["subject"] = sub
        all_pc.append(df_pc)

if all_pc:
    df_pc_all = pd.concat(all_pc, ignore_index=True)
    net_ids   = sorted(i for i in df_pc_all["network"].unique() if i > 0)
    bp_data   = [df_pc_all[df_pc_all["network"] == i]["participation_coef"].values for i in net_ids]

    fig, ax = plt.subplots(figsize=(14, 5))
    bps = ax.boxplot(
        bp_data, positions=list(range(len(net_ids))), patch_artist=True, widths=0.6,
        medianprops=dict(color="k", lw=2),
        flierprops=dict(marker="o", markersize=2, alpha=0.4),
    )
    for patch, net_id in zip(bps["boxes"], net_ids):
        patch.set_facecolor(NETWORK_COLORS.get(net_id, "#cccccc"))

    ax.set_xticks(list(range(len(net_ids))))
    ax.set_xticklabels(
        [NETWORK_LABELS.get(i, f"Net {i}") for i in net_ids],
        rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Participation coefficient")
    ax.set_title("Participation coefficient per network — all subjects")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_fig = FIG_DIR / "group" / "parcel_participation_coef_boxplot.jpeg"
    fig.savefig(str(out_fig), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_fig}")

    summary = (
        df_pc_all[df_pc_all["network"] > 0]
        .groupby("network")["participation_coef"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "mean_PC", "std": "std_PC", "count": "n_parcels"})
    )
    summary.index = summary.index.map(lambda i: NETWORK_LABELS.get(int(i), f"Net {i}"))
    summary.index.name = "network"
    print("\nPer-network participation coefficient:")
    print(summary.round(3).to_string())
else:
    print("No participation data found.")

print("\nAll done.")
