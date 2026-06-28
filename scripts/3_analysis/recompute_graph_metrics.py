"""
Recompute graph_metrics.csv for all subjects using saved parcel_rsfc.npy and
parcel_centroids.npy. Re-runs Infomap at each density threshold and fixes the
modularity column that was previously empty due to an unpacking bug.
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from parcel_network_structure import (
    compute_parcel_rsfc,
    run_parcel_infomap_all,
    parcel_consensus_assignment,
    compute_graph_metrics,
    compute_participation_coef,
    save_metrics_csv,
    save_parcel_network_cifti,
    plot_spring_embedded,
    NETWORK_COLORS,
)

PATIENT_SUBSET = os.environ.get("PATIENT_SUBSET", "OUD")
from neurox_config import DATA_DIR as _DATA_ROOT, RESULTS_DIR as _RESULTS_ROOT
DATA_DIR   = _DATA_ROOT / PATIENT_SUBSET
OUT_DIR    = _RESULTS_ROOT / PATIENT_SUBSET / "parcel_network" / "gradient"
FIG_DIR    = _RESULTS_ROOT

DENSITIES      = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
INFOMAP_TRIALS = 10
INFOMAP_SEED   = 42
MAX_DIST_MM    = 30.0

subjects = sorted(d.name for d in OUT_DIR.iterdir()
                  if d.is_dir() and d.name.startswith("sub-"))
print(f"Subjects: {subjects}\n")

for sub in subjects:
    out_sub     = OUT_DIR / sub
    rsfc_path   = out_sub / "parcel_rsfc.npy"
    cent_path   = out_sub / "parcel_centroids.npy"
    map_path    = out_sub / "parcel_map.npy"

    if not rsfc_path.exists() or not cent_path.exists():
        print(f"  {sub}: missing rsfc or centroids — skip")
        continue

    print(f"[{sub}]")
    rsfc_z    = np.load(str(rsfc_path))
    centroids = np.load(str(cent_path))
    n_parcels = rsfc_z.shape[0]

    # Rebuild prox_mask from centroids
    dummy_tc  = np.zeros((n_parcels, 1), dtype=np.float32)
    _, prox_mask = compute_parcel_rsfc(dummy_tc, centroids, MAX_DIST_MM)

    print(f"  Running Infomap ({n_parcels} parcels) ...", flush=True)
    infomap_all = run_parcel_infomap_all(
        rsfc_z, prox_mask, DENSITIES, INFOMAP_TRIALS, INFOMAP_SEED)

    consensus = parcel_consensus_assignment(infomap_all, n_parcels, DENSITIES)
    np.save(str(out_sub / "consensus_network.npy"), consensus)
    n_nets = len({c for c in consensus if c > 0})
    print(f"  Consensus: {n_nets} networks")

    print("  Computing graph metrics ...", flush=True)
    metrics = compute_graph_metrics(rsfc_z, prox_mask, infomap_all, DENSITIES)
    pc      = compute_participation_coef(rsfc_z, prox_mask, infomap_all, DENSITIES)
    save_metrics_csv(metrics, pc, n_parcels, out_sub / "graph_metrics.csv")

    df = pd.DataFrame(metrics)
    q_vals = [f"{q:.4f}" for q in df["modularity"]]
    print(f"  Modularity Q: {q_vals}")

    print("  Regenerating spring plots ...", flush=True)
    for d in [0.005, 0.010, 0.020, 0.050]:
        tag = f"d{int(round(d * 10000)):04d}"
        fig = plot_spring_embedded(
            rsfc_z, prox_mask, d, consensus,
            title=f"{sub} – spring embedded ({d*100:.1f}%)",
            out_path=out_sub / f"spring_{tag}.png")
        plt.close(fig)

    print(f"  ✓ done\n")

# Aggregate group metrics
print("Aggregating group metrics ...")
all_dfs = []
for sub in subjects:
    csv_path = OUT_DIR / sub / "graph_metrics.csv"
    if csv_path.exists():
        df = pd.read_csv(str(csv_path))
        df["subject"] = sub
        all_dfs.append(df)

if all_dfs:
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(str(OUT_DIR / "all_subjects_graph_metrics.csv"), index=False)

    # Group-average plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for sub in subjects:
        df_s = combined[combined["subject"] == sub]
        axes[0].plot(df_s["density"] * 100, df_s["modularity"], alpha=0.6, lw=1, label=sub)
        axes[1].plot(df_s["density"] * 100, df_s["global_efficiency"], alpha=0.6, lw=1)

    grp = (combined.groupby("density")[["modularity", "global_efficiency"]]
           .mean().reset_index())
    axes[0].plot(grp["density"] * 100, grp["modularity"], "k-", lw=2.5, label="mean")
    axes[1].plot(grp["density"] * 100, grp["global_efficiency"], "k-", lw=2.5)

    axes[0].set_xlabel("Graph density (%)"); axes[0].set_ylabel("Modularity Q")
    axes[1].set_xlabel("Graph density (%)"); axes[1].set_ylabel("Global efficiency")
    axes[0].set_title("Modularity vs. density"); axes[1].set_title("Global efficiency vs. density")
    axes[0].legend(fontsize=6, ncol=2)
    plt.tight_layout()
    fig.savefig(str(OUT_DIR / "group_graph_metrics.png"), dpi=150)
    plt.close(fig)
    print("Saved: group_graph_metrics.png")

    print("\nGroup-average metrics:")
    print(grp.to_string(index=False))
else:
    print("No CSV files found.")
