#!/bin/bash
# Headless launcher for the watershed parcellation + network identification
# pipeline (headless; uses src/watershed_parcellation.py + parcel_network_structure.py).
#
# Quick start (one subject, log to logs/, run detached):
#     nohup ./run_watershed_parcellation.sh > /dev/null 2>&1 &
#
# Override the subject(s):
#     SUBJECT=sub-MSC02 ./run_watershed_parcellation.sh
#     SUBJECTS="sub-MSC01 sub-MSC02 sub-MSC03" ./run_watershed_parcellation.sh
#
# Group-average parcellation (Gordon 2017 group boundary map — averages the
# per-member smoothed gradient maps, watersheds once, then identifies networks
# from the mean per-member parcel RSFC).  Members default to the 6 MSC controls:
#     GROUP=true ./run_watershed_parcellation.sh
#     GROUP=true SUBJECTS="sub-MSC01 sub-MSC02" GROUP_ID=group-pair ./run_watershed_parcellation.sh
#
# Other env knobs (forwarded to the Python driver — see its docstring):
#     N_SEEDS=600          corr-of-corr subsample (default 600; "all" = full N×N)
#     NSTEPS=400           run_watershed threshold levels
#     MIN_RADIUS=3         find_minima radius in hops
#     DIST_MAX_MM=30       geodesic distance cap (mm) — cached in cache/
#     OVERWRITE=true       redo subjects with existing outputs
#
# Submit to SLURM:
#     sbatch run_watershed_parcellation.sh
# (Without sbatch, the SBATCH directives are ignored.)

#SBATCH --job-name=msc_watershed
#SBATCH --partition=cpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/watershed_%j.out
#SBATCH --error=logs/watershed_%j.err

set -u

# Resolve project root (scripts/2_mapping/<script> → repo root) so the script
# works regardless of where it's invoked from.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_DIR}" || { echo "ERROR: cannot cd to ${PROJECT_DIR}"; exit 1; }
# Load machine-specific config (WB_COMMAND, etc.) if present.
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a

# ── Resolve subject(s) ──────────────────────────────────────────────────────
export SUBJECT="${SUBJECT:-sub-MSC01}"
export SUBJECTS="${SUBJECTS:-}"           # forwarded as-is if non-empty

# Default to all MSC controls if no specific subject was named via SUBJECT/SUBJECTS
if [[ -z "${SUBJECTS}" && "${SUBJECT}" == "sub-MSC01" && "${RUN_ALL_MSC:-false}" == "true" ]]; then
    export SUBJECTS="sub-MSC01 sub-MSC02 sub-MSC03 sub-MSC04 sub-MSC05 sub-MSC06"
fi

# ── Logging ─────────────────────────────────────────────────────────────────
mkdir -p logs cache
TS="$(date +%Y%m%d_%H%M%S)"
if [[ "${GROUP:-false}" == "true" ]]; then
    TAG="${GROUP_ID:-group-MSC}"
else
    TAG="${SUBJECTS:-$SUBJECT}"
fi
TAG="${TAG// /+}"                          # join multi-subjects with '+' for filename
LOG="logs/watershed_${TAG}_${TS}.log"

# ── Activate venv if present ────────────────────────────────────────────────
if [[ -f "${PROJECT_DIR}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_DIR}/.venv/bin/activate"
fi

# Make the src/ modules importable (works with or without `pip install -e .`).
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

# Thread caps — pick from SLURM if set, else default to 8.
NPROC="${SLURM_CPUS_PER_TASK:-${NPROC:-8}}"
export OMP_NUM_THREADS="${NPROC}"
export MKL_NUM_THREADS="${NPROC}"
export OPENBLAS_NUM_THREADS="${NPROC}"

{
    echo "════════════════════════════════════════════════════════════════════"
    echo " Host         : $(hostname)"
    echo " Working dir  : ${PROJECT_DIR}"
    echo " Log          : ${LOG}"
    echo " Python       : $(command -v python3)"
    echo " SUBJECT(S)   : ${SUBJECTS:-$SUBJECT}"
    echo " GROUP        : ${GROUP:-false}  (id=${GROUP_ID:-group-MSC})"
    echo " N_SEEDS      : ${N_SEEDS:-600}"
    echo " NSTEPS       : ${NSTEPS:-400}"
    echo " DIST_MAX_MM  : ${DIST_MAX_MM:-30}"
    echo " OVERWRITE    : ${OVERWRITE:-false}"
    echo " THREADS      : ${OMP_NUM_THREADS}"
    echo " Started      : $(date)"
    echo "════════════════════════════════════════════════════════════════════"

    python3 -u scripts/2_mapping/run_watershed_parcellation.py
    rc=$?

    echo ""
    echo "════════════════════════════════════════════════════════════════════"
    echo " Finished     : $(date)"
    echo " Exit code    : ${rc}"
    echo "════════════════════════════════════════════════════════════════════"
    exit ${rc}
} 2>&1 | tee -a "${LOG}"
