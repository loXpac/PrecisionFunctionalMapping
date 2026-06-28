#!/bin/bash
#SBATCH --job-name=fmriprep_msc
#SBATCH --partition=gpu            # The required partition
#SBATCH --gres=gpu:1               # Your "ticket" to bypass QOSMinGRES
#SBATCH --time=36:00:00            # Max walltime (FreeSurfer takes 12-24 hours)
#SBATCH --nodes=1                  
#SBATCH --ntasks=1                 
#SBATCH --cpus-per-task=16         # 16 cores for heavy processing
#SBATCH --mem=32G                  # 32GB RAM is safe for CIFTI/FreeSurfer
#SBATCH --output=fmriprep_%j.out   
#SBATCH --error=fmriprep_%j.err    

# ==========================================
# 1. USER INPUTS: Update these paths!
# ==========================================
PATIENT_SUBSET="${PATIENT_SUBSET:-OUD}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a
BASE_DIR="${PROJECT_DIR}"
DATA_DIR="${PROJECT_DIR}/data/${PATIENT_SUBSET}"

BIDS_DIR="${DATA_DIR}/raw"
OUT_DIR="${DATA_DIR}/fmriprep_outputs"
WORK_DIR="${DATA_DIR}/../fmriprep_work_${PATIENT_SUBSET}"
SIMG="${SIMG:-${PROJECT_DIR}/fmriprep-25.0.0.simg}"
FS_LICENSE="${FS_LICENSE:-${PROJECT_DIR}/license.txt}"
SUBJECT="${SUBJECT:-521CPO}"

# ==========================================
# 2. FMRIPREP EXECUTION
# ==========================================
echo "Starting fMRIprep for sub-${SUBJECT} using Singularity"

# Ensure output and work directories exist
mkdir -p ${OUT_DIR}
mkdir -p ${WORK_DIR}

singularity run --cleanenv \
    -B ${BIDS_DIR}:/data \
    -B ${OUT_DIR}:/out \
    -B ${WORK_DIR}:/work \
    -B ${FS_LICENSE}:/opt/freesurfer/license.txt \
    ${SIMG} \
    /data /out participant \
    --participant-label ${SUBJECT} \
    --skip-bids-validation \
    --output-spaces MNI152NLin2009cAsym \
    --cifti-output 91k \
    --ignore fieldmaps \
    --fs-license-file /opt/freesurfer/license.txt \
    -w /work \
    --nthreads 16 \
    --omp-nthreads 8 \
    --mem_mb 30000

echo "fMRIprep finished for sub-${SUBJECT}"