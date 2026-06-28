#!/bin/bash
#SBATCH --job-name=msc_test_sub522
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/test_sub522_%j.out
#SBATCH --error=logs/test_sub522_%j.err

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; export PROJECT_DIR
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a
[ -f "${PROJECT_DIR}/.venv/bin/activate" ] && source "${PROJECT_DIR}/.venv/bin/activate"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

mkdir -p logs

echo "========================================================"
echo "Job ID  : ${SLURM_JOB_ID:-interactive}"
echo "Node    : $(hostname)"
echo "Started : $(date)"
echo "========================================================"

cd "${PROJECT_DIR}" || exit 1

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export SKIP_PHASE1="${SKIP_PHASE1:-false}"

python3 - << 'PYEOF'
import sys, os, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import nibabel as nib
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.environ["PROJECT_DIR"], "src"))

from netmap import load_and_concat_sessions
from parcel_network_structure import (
    gradient_parcellate,
    compute_parcel_timecourses,
    compute_parcel_centroids,
    compute_parcel_rsfc,
    run_parcel_infomap_all,
    parcel_consensus_assignment,
    compute_graph_metrics,
    compute_participation_coef,
    plot_spring_embedded,
    save_parcel_network_cifti,
    save_parcel_map_cifti,
    save_metrics_csv,
)

# ── Config ────────────────────────────────────────────────────────────────────
SUBJECT       = "sub-522CPO"
DATA_DIR      = Path(os.environ["PROJECT_DIR"]) / "data" / "OUD"
FMRIPREP_DIR  = DATA_DIR / "fmriprep_outputs"
DENOISED_DIR  = DATA_DIR / "denoised"
OUT_DIR       = Path(os.environ["PROJECT_DIR"]) / "results" / DATA_DIR.name / "parcel_network" / "gradient" / SUBJECT
OUT_DIR.mkdir(parents=True, exist_ok=True)

SMOOTH_SIGMA_MM = 2.55
MAX_DIST_MM     = 30.0
DENSITIES       = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030,
                   0.035, 0.040, 0.045, 0.050]
INFOMAP_TRIALS  = 10
INFOMAP_SEED    = 42
PLOT_DENSITIES  = [0.005, 0.010, 0.020, 0.050]
SKIP_PHASE1     = os.environ.get("SKIP_PHASE1", "false").lower() == "true"

# Collect smoothed session files for this subject
suffix = f"_MSCclean_smooth{SMOOTH_SIGMA_MM}mmsigma.dtseries.nii"
session_files = sorted((DENOISED_DIR / SUBJECT).rglob(f"*{suffix}"))
print(f"Sessions found: {len(session_files)}", flush=True)
for f in session_files:
    print(f"  {f.name}", flush=True)

anat_dir = FMRIPREP_DIR / SUBJECT / "anat"
surfs_L  = sorted(anat_dir.glob(f"{SUBJECT}_*hemi-L*den-32k*midthickness.surf.gii"))
surfs_R  = sorted(anat_dir.glob(f"{SUBJECT}_*hemi-R*den-32k*midthickness.surf.gii"))
if not surfs_L or not surfs_R:
    sys.exit(f"ERROR: 32k midthickness surface not found for {SUBJECT}")
print(f"Surface L: {surfs_L[0].name}", flush=True)
print(f"Surface R: {surfs_R[0].name}", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Phase 1 — Gradient-based parcellation  (skipped when SKIP_PHASE1=true)
# ════════════════════════════════════════════════════════════════════════════
if SKIP_PHASE1:
    print("\n── Phase 1: Parcellation (skipped — loading cached map) ─────────────────")
    parcel_map = np.load(str(OUT_DIR / "parcel_map.npy"))
    n_parcels  = int(parcel_map.max())
    # need a template_img for Phase 2; load from any session file
    template_img = nib.load(str(session_files[0]))
    print(f"  Loaded {n_parcels} parcels from {OUT_DIR / 'parcel_map.npy'}", flush=True)
else:
    print("\n── Phase 1: Parcellation ────────────────────────────────────────────────")
    t0 = time.time()

    data, template_img = load_and_concat_sessions(session_files)
    print(f"Data: {data.shape[0]} grayordinates × {data.shape[1]} timepoints", flush=True)

    parcel_map, n_parcels = gradient_parcellate(
        data, template_img, surfs_L[0], surfs_R[0], verbose=True)
    del data

    np.save(str(OUT_DIR / "parcel_map.npy"), parcel_map)
    save_parcel_map_cifti(parcel_map, template_img, OUT_DIR / "parcel_map.dscalar.nii")

    n_cortical = int(np.sum(parcel_map[:59412] > 0))
    print(f"\n✓ {n_parcels} parcels  |  cortical coverage {n_cortical}/59412 "
          f"({100*n_cortical/59412:.0f}%)  |  {(time.time()-t0)/60:.1f} min", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Phase 2 — RSFC → Infomap → graph metrics → spring plots
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 2: RSFC + Infomap + graph metrics ──────────────────────────────")
t1 = time.time()

data, _ = load_and_concat_sessions(session_files)
parcel_tc, _ = compute_parcel_timecourses(data, parcel_map, n_parcels)
del data

centroids = compute_parcel_centroids(parcel_map, template_img)
np.save(str(OUT_DIR / "parcel_centroids.npy"), centroids)

rsfc_z, prox_mask = compute_parcel_rsfc(parcel_tc, centroids, MAX_DIST_MM)
np.save(str(OUT_DIR / "parcel_rsfc.npy"), rsfc_z)

print("  Running Infomap ...", flush=True)
infomap_all = run_parcel_infomap_all(
    rsfc_z, prox_mask, DENSITIES, INFOMAP_TRIALS, INFOMAP_SEED)

consensus = parcel_consensus_assignment(infomap_all, n_parcels, DENSITIES)
np.save(str(OUT_DIR / "consensus_network.npy"), consensus)
n_nets = len({c for c in consensus if c > 0})
print(f"  Consensus: {n_nets} networks", flush=True)

save_parcel_network_cifti(consensus, parcel_map, template_img,
                          OUT_DIR / "network_map.dscalar.nii")

metrics = compute_graph_metrics(rsfc_z, prox_mask, infomap_all, DENSITIES)
pc      = compute_participation_coef(rsfc_z, prox_mask, infomap_all, DENSITIES)
save_metrics_csv(metrics, pc, n_parcels, OUT_DIR / "graph_metrics.csv")

for d in tqdm(PLOT_DENSITIES, desc="  Spring plots", unit="density"):
    tag = f"d{int(round(d * 10000)):04d}"
    fig = plot_spring_embedded(rsfc_z, prox_mask, d, consensus,
                               title=f"{SUBJECT} – {d*100:.1f}%",
                               out_path=OUT_DIR / f"spring_{tag}.png")
    plt.close(fig)

print(f"\n✓ Phase 2 done in {(time.time()-t1)/60:.1f} min", flush=True)

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n========================================================")
print(f"Subject   : {SUBJECT}")
print(f"Parcels   : {n_parcels}")
print(f"Networks  : {n_nets}")
print(f"Finished  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("========================================================")
PYEOF

EXIT_CODE=$?
echo ""
echo "========================================================"
echo "Finished : $(date)"
echo "Exit     : ${EXIT_CODE}"
echo "========================================================"
exit ${EXIT_CODE}