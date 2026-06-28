#!/bin/bash
#SBATCH --job-name=fmriprep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --array=0-10%2
#SBATCH --output=logs/fmriprep_%A_task_%a.out
#SBATCH --error=logs/fmriprep_%A_task_%a.err
#
# This script runs in two modes:
#   - SLURM mode (when SLURM_ARRAY_TASK_ID is set): processes one subject.
#   - Pod/local mode (no SLURM): loops over every subject sequentially.
#
# Container runtime is udocker (not singularity) because the EPFL RCP pod
# lacks CAP_SYS_ADMIN and user namespaces. udocker refuses to run as root,
# so call this script via:
#   runuser -u <user> -- bash scripts/1_preprocessing/run_fmriprep_array.sh

set -eu

# ==========================================
# 0. ENVIRONMENT (udocker)
# ==========================================
if [ "$(id -u)" = "0" ]; then
    echo "udocker cannot run as root. Re-invoke with:"
    echo "  runuser -u domingos -- bash $0"
    exit 1
fi

# Resolve project root (scripts/1_preprocessing/<script> → repo root) and load .env.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a

# udocker lives in a conda env on this host (EPFL RCP pod). Set CONDA_PROFILE
# (path to conda's etc/profile.d/conda.sh) and UDOCKER_ENV in .env to activate it.
if [ -n "${CONDA_PROFILE:-}" ]; then
    # shellcheck disable=SC1090
    source "${CONDA_PROFILE}"
    conda activate "${UDOCKER_ENV:-udocker}"
fi
export UDOCKER_DIR="${UDOCKER_DIR:-$HOME/.udocker}"
UDOCKER_CONTAINER="${UDOCKER_CONTAINER:-${FMRIPREP_IMAGE:-fmriprep}}"

# ==========================================
# 1. SETUP & PATHS
# ==========================================
# Override cohort at submission time:
#   PATIENT_SUBSET=MSC_controls bash run_fmriprep_array.sh
PATIENT_SUBSET="${PATIENT_SUBSET:-OUD}"

BASE_DIR="${PROJECT_DIR}"
DATA_DIR="${BASE_DIR}/data/${PATIENT_SUBSET}"
BIDS_DIR="${DATA_DIR}/raw"
OUT_DIR="${DATA_DIR}/fmriprep_outputs"
FS_LICENSE="${FS_LICENSE:-${BASE_DIR}/license.txt}"

mkdir -p "${BASE_DIR}/logs" "${OUT_DIR}"

# ==========================================
# 2. SUBJECT MAPPING
# ==========================================
SUBJECT_LIST=( $(ls "${BIDS_DIR}" | grep "sub-" | sed 's/sub-//') )

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    SUBJECTS_TO_RUN=( "${SUBJECT_LIST[$SLURM_ARRAY_TASK_ID]:-}" )
    if [ -z "${SUBJECTS_TO_RUN[0]}" ]; then
        echo "No subject for task ${SLURM_ARRAY_TASK_ID} (${PATIENT_SUBSET} has ${#SUBJECT_LIST[@]} subjects) — exiting."
        exit 0
    fi
else
    SUBJECTS_TO_RUN=( "${SUBJECT_LIST[@]}" )
    echo "No SLURM_ARRAY_TASK_ID — running ${#SUBJECTS_TO_RUN[@]} subjects sequentially."
fi

# ==========================================
# 3. FMRIPREP EXECUTION
# ==========================================
run_one_subject() {
    local SUBJECT="$1"
    local WORK_DIR="${DATA_DIR}/fmriprep_work/sub-${SUBJECT}"

    echo "------------------------------------------------------"
    echo "Cohort  : ${PATIENT_SUBSET}"
    echo "Subject : sub-${SUBJECT}"
    echo "------------------------------------------------------"

    mkdir -p "${WORK_DIR}"

    udocker run \
        --volume="${BIDS_DIR}:/data" \
        --volume="${OUT_DIR}:/out" \
        --volume="${WORK_DIR}:/work" \
        --volume="${FS_LICENSE}:/opt/freesurfer/license.txt" \
        "${UDOCKER_CONTAINER}" \
        /data /out participant \
        --participant-label "${SUBJECT}" \
        --skip-bids-validation \
        --output-spaces MNI152NLin2009cAsym \
        --cifti-output 91k \
        --ignore fieldmaps \
        --fs-license-file /opt/freesurfer/license.txt \
        -w /work \
        --nthreads "${NTHREADS:-16}" \
        --omp-nthreads "${OMP_NTHREADS:-8}" \
        --mem_mb "${MEM_MB:-30000}"

    echo "fMRIprep finished for sub-${SUBJECT} (${PATIENT_SUBSET})"
    echo "Cleaning up working directory..."
    rm -rf "${WORK_DIR}"
    echo "Cleanup complete!"
}

for SUBJECT in "${SUBJECTS_TO_RUN[@]}"; do
    run_one_subject "${SUBJECT}"
done
