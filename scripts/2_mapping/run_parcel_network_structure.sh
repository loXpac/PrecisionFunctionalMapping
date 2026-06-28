#!/bin/bash
#SBATCH --job-name=msc_parcelnet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/parcelnet_%j.out
#SBATCH --error=logs/parcelnet_%j.err

# ── Configuration ─────────────────────────────────────────────────────────────
# Override cohort at submission time:
#   PATIENT_SUBSET=MSC_controls sbatch run_parcel_network_structure.sh
export PATIENT_SUBSET="${PATIENT_SUBSET:-OUD}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DATA_DIR="${PROJECT_DIR}/data/${PATIENT_SUBSET}"

BASE_DIR="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}"
OVERWRITE="${OVERWRITE:-false}"   # override: sbatch --export=OVERWRITE=true ...

# Load machine-specific config (WB_COMMAND, etc.) if present.
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a

# ── Activate virtual environment ──────────────────────────────────────────────
[ -f "${PROJECT_DIR}/.venv/bin/activate" ] && source "${PROJECT_DIR}/.venv/bin/activate"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

mkdir -p "${BASE_DIR}/logs"

# ── Pre-flight ────────────────────────────────────────────────────────────────
echo "========================================================"
echo "Job ID  : ${SLURM_JOB_ID}"
echo "Node    : $(hostname)"
echo "Started : $(date)"
echo "CPUs    : ${SLURM_CPUS_PER_TASK}"
echo "Memory  : ${SLURM_MEM_PER_NODE} MB"
echo "========================================================"

cd "${BASE_DIR}" || { echo "ERROR: cannot cd to ${BASE_DIR}"; exit 1; }

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# ── Run ───────────────────────────────────────────────────────────────────────
python3 - << 'PYEOF'
import sys, os, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import nibabel as nib
import pandas as pd
from tqdm import tqdm

for pkg, install in [("infomap", "infomap"), ("bct", "bct"), ("networkx", "networkx")]:
    try:
        __import__(pkg)
    except ImportError:
        sys.exit(f"ERROR: '{pkg}' not installed. Run: pip install {install}")

from netmap import (
    load_and_concat_sessions,
    parse_brain_model,
    load_template_networks,
    save_community_cifti,
    TEMPLATE_NETWORK_IDS,
)
from parcel_network_structure import (
    gradient_parcellate,
    compute_parcel_timecourses,
    compute_parcel_centroids,
    compute_parcel_rsfc,
    run_parcel_infomap_all,
    parcel_network_consensus,
    fill_network_map,
    compute_graph_metrics,
    compute_participation_coef,
    save_parcel_map_cifti,
    save_metrics_csv,
)

import matplotlib
matplotlib.use("Agg")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR          = Path(".").resolve()
DATA_DIR           = Path(os.environ["DATA_DIR"])
FMRIPREP_DIR      = DATA_DIR / "fmriprep_outputs"
DENOISED_DIR      = DATA_DIR / "denoised"
from neurox_config import RESULTS_DIR, NETWORKS_TEMPLATE
OUT_DIR           = RESULTS_DIR / DATA_DIR.name / "parcel_network" / "gradient"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_SUBJECTS = set()  # equal to set() if you want to leave it empty
SMOOTH_SIGMA_MM   = 2.55
MAX_DIST_MM       = 30.0
DENSITIES         = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
INFOMAP_TRIALS    = 10
INFOMAP_SEED      = 42
OVERWRITE         = os.environ.get("OVERWRITE", "false").lower() == "true"
TEMPLATE_PATH     = NETWORKS_TEMPLATE

# ── Subject discovery ─────────────────────────────────────────────────────────
smooth_by_subject = defaultdict(list)
suffix = f"_MSCclean_smooth{SMOOTH_SIGMA_MM}mmsigma.dtseries.nii"
for p in sorted(DENOISED_DIR.rglob(f"*{suffix}")):
    parts = p.relative_to(DENOISED_DIR).parts
    if len(parts) >= 3:
        sub = parts[0]
        if sub not in EXCLUDED_SUBJECTS and sub.startswith("sub-"):
            smooth_by_subject[sub].append(p)

subjects = sorted(smooth_by_subject.keys())
if "ONLY_SUBJECT" in os.environ:
    subjects = [s for s in subjects if s == os.environ["ONLY_SUBJECT"]]
print(f"Subjects to process: {subjects}", flush=True)
print(f"Density thresholds : {DENSITIES[0]*100:.1f}%–{DENSITIES[-1]*100:.1f}%"
      f" ({len(DENSITIES)} steps)", flush=True)

n_done_total = 0
n_fail_total = 0

# ════════════════════════════════════════════════════════════════════════════
# Phase 1 — Gradient-based parcellation (per subject, cached)
# Memory peak: n_gray × n_gray float32 (~33 GB) during correlation step.
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 1: Gradient-based parcellation ─────────────────────────────────")

for sub in tqdm(subjects, desc="Phase 1 parcellation", unit="sub"):
    out_sub  = OUT_DIR / sub
    map_path = out_sub / "parcel_map.npy"

    if map_path.exists() and not OVERWRITE:
        n = np.load(str(map_path)).max() + 1
        print(f"  {sub}: cached ({n} parcels) — skipping", flush=True)
        continue

    out_sub.mkdir(parents=True, exist_ok=True)
    anat_dir = FMRIPREP_DIR / sub / "anat"
    surfs_L  = sorted(anat_dir.glob(f"{sub}_*hemi-L*den-32k*midthickness.surf.gii"))
    surfs_R  = sorted(anat_dir.glob(f"{sub}_*hemi-R*den-32k*midthickness.surf.gii"))

    if not surfs_L or not surfs_R:
        print(f"  {sub}: ⚠ 32k midthickness surface not found — skipping", flush=True)
        n_fail_total += 1
        continue

    print(f"\n  [{sub}] Parcellation ...", flush=True)
    t0 = time.time()

    try:
        data, template_img = load_and_concat_sessions(smooth_by_subject[sub])
        print(f"    Data: {data.shape[0]} grayordinates × {data.shape[1]} timepoints",
              flush=True)
        parcel_map, n_parcels = gradient_parcellate(
            data, template_img, surfs_L[0], surfs_R[0], verbose=True)
        del data

        np.save(str(map_path), parcel_map)
        save_parcel_map_cifti(parcel_map, template_img,
                              out_sub / "parcel_map.dscalar.nii")
        print(f"    ✓ {n_parcels} parcels  ({(time.time()-t0)/60:.1f} min)", flush=True)
    except Exception as e:
        print(f"    ✗ parcellation failed: {e}", flush=True)
        n_fail_total += 1

# ════════════════════════════════════════════════════════════════════════════
# Phase 2 — Parcel RSFC → Infomap → consensus + fill → graph metrics
# Parcel-level matrices are small (~620×620), so this phase is fast.
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 2: Parcel RSFC + Infomap + graph metrics ───────────────────────")

for sub in tqdm(subjects, desc="Phase 2 RSFC+metrics", unit="sub"):
    out_sub  = OUT_DIR / sub
    map_path = out_sub / "parcel_map.npy"

    if not map_path.exists():
        print(f"  {sub}: ⚠ no parcel map — skipping", flush=True)
        continue

    metrics_path = out_sub / "graph_metrics.csv"
    if metrics_path.exists() and not OVERWRITE:
        print(f"  {sub}: outputs exist — skipping", flush=True)
        continue

    print(f"\n  [{sub}]", flush=True)
    t_sub = time.time()

    try:
        parcel_map = np.load(str(map_path))
        n_parcels  = int(parcel_map.max()) + 1
        print(f"    Parcels: {n_parcels}", flush=True)

        # Load sessions
        print("    Loading sessions ...", flush=True)
        data, template_img = load_and_concat_sessions(smooth_by_subject[sub])

        # Parcel timecourses (parcel_size = per-parcel vertex count, needed
        # downstream by parcel_network_consensus for the small-network filter)
        print("    Computing parcel timecourses ...", flush=True)
        parcel_tc, parcel_size = compute_parcel_timecourses(data, parcel_map, n_parcels)
        del data

        # Subject 32k midthickness surfaces — required by fill_network_map
        anat_dir = FMRIPREP_DIR / sub / "anat"
        surfs_L  = sorted(anat_dir.glob(f"{sub}_*hemi-L*den-32k*midthickness.surf.gii"))
        surfs_R  = sorted(anat_dir.glob(f"{sub}_*hemi-R*den-32k*midthickness.surf.gii"))
        if not surfs_L or not surfs_R:
            print(f"    ⚠ 32k midthickness surface not found — skipping {sub}",
                  flush=True)
            n_fail_total += 1
            continue

        # Centroids
        centroids = compute_parcel_centroids(parcel_map, template_img)
        np.save(str(out_sub / "parcel_centroids.npy"), centroids)

        # Parcel RSFC matrix
        print("    Computing parcel RSFC matrix ...", flush=True)
        rsfc_z, prox_mask = compute_parcel_rsfc(parcel_tc, centroids, MAX_DIST_MM)
        np.save(str(out_sub / "parcel_rsfc.npy"), rsfc_z)

        # Infomap
        print("    Running Infomap ...", flush=True)
        infomap_all = run_parcel_infomap_all(
            rsfc_z, prox_mask, DENSITIES, INFOMAP_TRIALS, INFOMAP_SEED)

        # ── Paper-faithful consensus (Gordon 2017 STAR Methods, p.e6) ──
        # Per-density template match + small-network removal, collapsed to
        # the sparsest known-network assignment.  Replaces the old
        # parcel_consensus_assignment (which collapsed raw cross-threshold
        # Infomap module IDs and left ~half the parcels uncoloured).
        brain_model     = parse_brain_model(template_img)
        template_labels = load_template_networks(TEMPLATE_PATH, brain_model)
        parcel_template = np.zeros(n_parcels, dtype=np.int32)
        for pid in range(1, n_parcels + 1):
            inside = template_labels[parcel_map == pid]
            inside = inside[inside > 0]
            if inside.size:
                vals, counts = np.unique(inside, return_counts=True)
                parcel_template[pid - 1] = int(vals[counts.argmax()])

        consensus = parcel_network_consensus(
            infomap_all, parcel_template, parcel_size, DENSITIES,
            min_jaccard=0.1, min_network_verts=400,
        )
        np.save(str(out_sub / "consensus_network.npy"), consensus)
        n_nets = len({int(c) for c in consensus if c > 0})
        print(f"    Consensus: {n_nets} known networks "
              f"({int((consensus > 0).sum())}/{n_parcels} parcels assigned)",
              flush=True)

        # Project parcels → grayordinates, then spatially regularise:
        # remove <30 mm² pieces + dilate neighbours into all unlabelled
        # cortical vertices so cortex is covered like the paper.
        n_gray     = parcel_map.shape[0]
        vertex_net = np.zeros(n_gray, dtype=np.int32)
        for pid in range(1, n_parcels + 1):
            vertex_net[parcel_map == pid] = int(consensus[pid - 1])
        vertex_net = fill_network_map(vertex_net, template_img,
                                       surfs_L[0], surfs_R[0],
                                       min_piece_mm2=30.0)
        save_community_cifti(vertex_net, template_img,
                              out_sub / "network_map.dscalar.nii")

        # Graph metrics
        print("    Computing graph metrics ...", flush=True)
        metrics = compute_graph_metrics(rsfc_z, prox_mask, infomap_all, DENSITIES)
        pc      = compute_participation_coef(rsfc_z, prox_mask, infomap_all, DENSITIES)
        save_metrics_csv(metrics, pc, n_parcels, metrics_path)

        n_done_total += 1
        print(f"    ✓ done in {(time.time()-t_sub)/60:.1f} min", flush=True)

    except Exception as e:
        import traceback
        print(f"    ✗ failed: {e}", flush=True)
        traceback.print_exc()
        n_fail_total += 1

# ════════════════════════════════════════════════════════════════════════════
# Phase 3 — Aggregate group-level graph metrics CSV
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 3: Aggregate group metrics ─────────────────────────────────────")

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
    print("  Saved: all_subjects_graph_metrics.csv", flush=True)
else:
    print("  No subject metrics available.", flush=True)

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n========================================================")
print(f"Finished  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Subjects  : {n_done_total}")
print(f"Failed    : {n_fail_total}")
print("========================================================")
PYEOF

EXIT_CODE=$?
echo ""
echo "========================================================"
echo "Finished : $(date)"
echo "Exit     : ${EXIT_CODE}"
echo "========================================================"
exit ${EXIT_CODE}
