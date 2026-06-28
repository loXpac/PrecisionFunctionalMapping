#!/bin/bash
#SBATCH --job-name=msc_smooth
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/smooth_%j.out
#SBATCH --error=logs/smooth_%j.err

# ── Configuration ─────────────────────────────────────────────────────────────
# Override cohort at submission time:
#   PATIENT_SUBSET=MSC_controls sbatch run_smooth.sh
PATIENT_SUBSET="${PATIENT_SUBSET:-OUD}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_DIR="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}"
# Load machine-specific config (WB_COMMAND, etc.) if present.
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a
DATA_DIR="${PROJECT_DIR}/data/${PATIENT_SUBSET}"
FMRIPREP_DIR="${DATA_DIR}/fmriprep_outputs"
DENOISED_DIR="${DATA_DIR}/denoised"
WB_COMMAND="${WB_COMMAND:-wb_command}"   # set in .env if not on PATH
SIGMA="2.55"
OVERWRITE=false   # set to true to reprocess sessions that already have outputs

mkdir -p "${BASE_DIR}/logs"

# ── Pre-flight ────────────────────────────────────────────────────────────────
echo "========================================================"
echo "Job ID  : ${SLURM_JOB_ID}"
echo "Node    : $(hostname)"
echo "Started : $(date)"
echo "========================================================"

if ! "${WB_COMMAND}" -version &>/dev/null; then
    echo "ERROR: wb_command not found at ${WB_COMMAND}"
    exit 1
fi
echo "wb_command ok: ${WB_COMMAND}"
echo ""

# ── Discover sessions ─────────────────────────────────────────────────────────
to_do=()
skipped=0

for cifti_in in "${DENOISED_DIR}"/sub-*/ses-*/*_MSCclean.dtseries.nii; do
    [ -f "$cifti_in" ] || continue
    ses=$(basename "$(dirname "$cifti_in")")
    sub=$(basename "$(dirname "$(dirname "$cifti_in")")")
    out_name=$(basename "$cifti_in" \
               | sed "s/_MSCclean\.dtseries\.nii$/_MSCclean_smooth${SIGMA}mmsigma.dtseries.nii/")
    cifti_out="$(dirname "$cifti_in")/${out_name}"

    if [ "$OVERWRITE" = false ] && [ -f "$cifti_out" ]; then
        (( skipped++ ))
        continue
    fi
    to_do+=("${sub}|${ses}|${cifti_in}|${cifti_out}")
done

echo "Sessions to smooth : ${#to_do[@]}"
echo "Already done       : ${skipped}"
echo ""

if [ ${#to_do[@]} -eq 0 ]; then
    echo "Nothing to do. Set OVERWRITE=true to reprocess."
    exit 0
fi

# ── Smooth each session ───────────────────────────────────────────────────────
n_done=0
n_failed=0

for entry in "${to_do[@]}"; do
    IFS='|' read -r sub ses cifti_in cifti_out <<< "$entry"

    echo "--------------------------------------------------------"
    echo "[$(date +%H:%M:%S)] ${sub} ${ses}"

    # Find 32k midthickness surfaces
    surf_l=$(ls "${FMRIPREP_DIR}/${sub}/anat/${sub}_"*"hemi-L"*"den-32k"*"midthickness.surf.gii" \
             2>/dev/null | head -1)
    surf_r=$(ls "${FMRIPREP_DIR}/${sub}/anat/${sub}_"*"hemi-R"*"den-32k"*"midthickness.surf.gii" \
             2>/dev/null | head -1)

    if [ -z "$surf_l" ] || [ -z "$surf_r" ]; then
        echo "  ERROR: 32k midthickness surface not found — skipping"
        (( n_failed++ ))
        continue
    fi

    echo "  Input  : ${cifti_in}"
    echo "  Output : ${cifti_out}"

    t_start=$(date +%s)

    "${WB_COMMAND}" -cifti-smoothing \
        "${cifti_in}" \
        "${SIGMA}" "${SIGMA}" \
        COLUMN \
        "${cifti_out}" \
        -left-surface  "${surf_l}" \
        -right-surface "${surf_r}"

    status=$?
    elapsed=$(( $(date +%s) - t_start ))

    if [ $status -eq 0 ]; then
        echo "  ✓ Done in ${elapsed}s"
        (( n_done++ ))
    else
        echo "  ✗ FAILED (exit ${status}) after ${elapsed}s"
        (( n_failed++ ))
    fi
done

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "========================================================"
echo "Finished : $(date)"
echo "Done     : ${n_done}"
echo "Failed   : ${n_failed}"
echo "========================================================"
