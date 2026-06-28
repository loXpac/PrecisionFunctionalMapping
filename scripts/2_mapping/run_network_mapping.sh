#!/bin/bash
#SBATCH --job-name=msc_netmap
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --array=0-8
#SBATCH --output=logs/netmap_%A_%a.out
#SBATCH --error=logs/netmap_%A_%a.err

# ── Configuration ─────────────────────────────────────────────────────────────
# Override cohort at submission time:
#   PATIENT_SUBSET=MSC_controls sbatch run_network_mapping.sh
PATIENT_SUBSET="${PATIENT_SUBSET:-OUD}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_DIR="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}"
DATA_DIR="${PROJECT_DIR}/data/${PATIENT_SUBSET}"
OVERWRITE="${OVERWRITE:-false}"   # override: sbatch --export=OVERWRITE=true ...

# Load machine-specific config (WB_COMMAND, etc.) if present.
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a

# ── Activate virtual environment ──────────────────────────────────────────────
[ -f "${PROJECT_DIR}/.venv/bin/activate" ] && source "${PROJECT_DIR}/.venv/bin/activate"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

mkdir -p "${BASE_DIR}/logs"

# ── Pre-flight ────────────────────────────────────────────────────────────────
echo "========================================================"
echo "Job ID  : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Node    : $(hostname)"
echo "Started : $(date)"
echo "CPUs    : ${SLURM_CPUS_PER_TASK}"
echo "Memory  : ${SLURM_MEM_PER_NODE} MB"
echo "Array   : task ${SLURM_ARRAY_TASK_ID}"
echo "========================================================"

cd "${BASE_DIR}" || { echo "ERROR: cannot cd to ${BASE_DIR}"; exit 1; }

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# ── Run ───────────────────────────────────────────────────────────────────────
python3 - <<PYEOF
import sys, os, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import nibabel as nib
from scipy import sparse

for pkg, install in [("gdist", "gdist"), ("infomap", "infomap")]:
    try:
        __import__(pkg)
    except ImportError:
        sys.exit(f"ERROR: '{pkg}' not installed. Run: pip install {install}")

from netmap import (
    load_and_concat_sessions,
    build_full_proximity_mask,
    compute_correlation_matrix,
    apply_proximity_mask_inplace,
    extract_positive_pairs,
    threshold_by_density,
    run_infomap,
    filter_small_communities,
    assignments_to_array,
    save_community_cifti,
    parse_brain_model,
    load_template_networks,
    consensus_network_assignment,
    TEMPLATE_NETWORK_IDS,
)
from parcel_network_structure import fill_network_map

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR           = Path(".").resolve()
DATA_DIR           = Path("${DATA_DIR}")
FMRIPREP_DIR       = DATA_DIR / "fmriprep_outputs"
DENOISED_DIR       = DATA_DIR / "denoised"
from neurox_config import RESULTS_DIR, NETWORKS_TEMPLATE
OUT_DIR            = RESULTS_DIR / DATA_DIR.name / "network_mapping"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_SUBJECTS  = set()  # equal to set() if you want to leave it empty
SMOOTH_SIGMA_MM    = 2.55
MAX_DIST_MM        = 30.0
DENSITIES          = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020,
                      0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
MIN_COMMUNITY_SIZE = 400
INFOMAP_TRIALS     = 10
INFOMAP_SEED       = 42
OVERWRITE          = os.environ.get("OVERWRITE", "false").lower() == "true"
TEMPLATE_PATH      = NETWORKS_TEMPLATE

# ── Subject selection via array task ID ──────────────────────────────────────
smooth_by_subject = defaultdict(list)
suffix = f"_MSCclean_smooth{SMOOTH_SIGMA_MM}mmsigma.dtseries.nii"
for p in sorted(DENOISED_DIR.rglob(f"*{suffix}")):
    parts = p.relative_to(DENOISED_DIR).parts
    if len(parts) >= 3:
        sub = parts[0]
        if sub not in EXCLUDED_SUBJECTS and sub.startswith("sub-"):
            smooth_by_subject[sub].append(p)

subjects = sorted(smooth_by_subject.keys())
task_id  = int(os.environ["SLURM_ARRAY_TASK_ID"])

if task_id >= len(subjects):
    sys.exit(f"ERROR: task ID {task_id} out of range ({len(subjects)} subjects found)")

sub = subjects[task_id]
print(f"Processing subject : {sub}  (task {task_id} / {len(subjects)-1})", flush=True)
print(f"Density thresholds : {DENSITIES[0]*100:.1f}%–{DENSITIES[-1]*100:.1f}% ({len(DENSITIES)} steps)", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Phase 1 — Proximity mask (cached)
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 1: Proximity mask ──────────────────────────────────────────────")
prox_path = OUT_DIR / sub / "prox_mask.npz"

if prox_path.exists() and not OVERWRITE:
    print(f"  {sub}: cached — skipping", flush=True)
else:
    prox_path.parent.mkdir(parents=True, exist_ok=True)
    anat_dir = FMRIPREP_DIR / sub / "anat"
    surfs_L  = sorted(anat_dir.glob(f"{sub}_*hemi-L*den-32k*midthickness.surf.gii"))
    surfs_R  = sorted(anat_dir.glob(f"{sub}_*hemi-R*den-32k*midthickness.surf.gii"))

    if not surfs_L or not surfs_R:
        sys.exit(f"ERROR: 32k midthickness surface not found for {sub}")

    template_tmp = nib.load(str(smooth_by_subject[sub][0]))
    print(f"  {sub}: computing proximity mask ...", flush=True)
    t0   = time.time()
    prox = build_full_proximity_mask(template_tmp, surfs_L[0], surfs_R[0],
                                     max_dist_mm=MAX_DIST_MM, verbose=True)
    sparse.save_npz(str(prox_path), prox)
    print(f"    ✓ nnz={prox.nnz:,}  ({time.time()-t0:.0f} s)", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Phase 2 — Correlation → Infomap
# Memory peak: corr (~33 GB) + pos_pairs (~24 GB) = ~57 GB
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 2: Correlation + Infomap ───────────────────────────────────────")
t_sub  = time.time()
z_path = OUT_DIR / sub / "corr_z.npy"

if z_path.exists() and not OVERWRITE:
    print("  Loading cached Fisher-z matrix ...", flush=True)
    t0   = time.time()
    corr = np.load(str(z_path))
    np.tanh(corr, out=corr)          # invert Fisher-z → Pearson r
    n_gray = corr.shape[0]
    tpl  = nib.load(str(smooth_by_subject[sub][0]))
    print(f"  {n_gray} grayordinates loaded from cache  ({time.time()-t0:.0f} s)", flush=True)
else:
    print("  Loading sessions ...", flush=True)
    data, tpl = load_and_concat_sessions(smooth_by_subject[sub])
    n_gray = data.shape[0]
    print(f"  Data: {n_gray} grayordinates × {data.shape[1]} timepoints", flush=True)

    corr = compute_correlation_matrix(data, verbose=True)
    del data

    print("  Applying 30 mm proximity mask ...", flush=True)
    prox = sparse.load_npz(str(prox_path))
    apply_proximity_mask_inplace(corr, prox)
    del prox

out_sub  = OUT_DIR / sub
out_sub.mkdir(parents=True, exist_ok=True)
def _tag(d): return f"d{int(round(d * 10000)):04d}"
n_exist  = sum(1 for d in DENSITIES
               if (out_sub / f"infomap_{_tag(d)}.dscalar.nii").exists()
               and (out_sub / f"infomap_{_tag(d)}.dscalar.nii").stat().st_size > 0)

if not OVERWRITE and n_exist >= len(DENSITIES):
    print(f"  All {len(DENSITIES)} density outputs exist — skipping Infomap", flush=True)
else:
    print("  Extracting positive upper-triangle pairs ...", flush=True)
    t_ext     = time.time()
    pos_pairs = extract_positive_pairs(corr)
    print(f"  {len(pos_pairs[2]):,} positive pairs  ({time.time()-t_ext:.0f} s)", flush=True)

    for density in DENSITIES:
        tag      = f"d{int(round(density * 10000)):04d}"
        out_path = out_sub / f"infomap_{tag}.dscalar.nii"
        if out_path.exists() and not OVERWRITE:
            continue
        t_d  = time.time()
        adj  = threshold_by_density(corr, density, pos_pairs=pos_pairs)
        raw  = run_infomap(adj, n_trials=INFOMAP_TRIALS, seed=INFOMAP_SEED)
        flt  = filter_small_communities(raw, min_size=MIN_COMMUNITY_SIZE)
        arr  = assignments_to_array(flt, n_gray)
        save_community_cifti(arr, tpl, out_path)
        n_comm = len({v for v in flt.values() if v > 0})
        print(f"  {density*100:.1f}%  edges={adj.nnz//2:,}  communities={n_comm}  ({time.time()-t_d:.1f} s)", flush=True)

    del pos_pairs

# ════════════════════════════════════════════════════════════════════════════
# Phase 3 — Save Fisher-z correlation for group average
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 3: Saving Fisher-z correlation ─────────────────────────────────")

if z_path.exists() and not OVERWRITE:
    print(f"  {z_path.name}: cached — skipping", flush=True)
else:
    np.clip(corr, -0.9999, 0.9999, out=corr)
    np.arctanh(corr, out=corr)
    np.save(str(z_path), corr)
    print(f"  ✓ Saved → {z_path}  ({time.time()-t_sub:.0f} s total)", flush=True)

del corr

# ════════════════════════════════════════════════════════════════════════════
# Phase 4 — Consensus network identity assignment
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 4: Consensus network assignment ────────────────────────────────")
identity_path = out_sub / "network_identity.dscalar.nii"

if identity_path.exists() and not OVERWRITE:
    print(f"  {identity_path.name}: cached — skipping", flush=True)
else:
    if not TEMPLATE_PATH.exists():
        print(f"  WARNING: template not found at {TEMPLATE_PATH} — skipping Phase 4",
              flush=True)
    else:
        t4 = time.time()
        density_files = [out_sub / f"infomap_{_tag(d)}.dscalar.nii" for d in DENSITIES]
        density_files = [p for p in density_files if p.exists() and p.stat().st_size > 0]
        if len(density_files) < len(DENSITIES):
            print(f"  WARNING: only {len(density_files)}/{len(DENSITIES)} density "
                  f"files present — skipping Phase 4", flush=True)
        else:
            tpl_img     = nib.load(str(density_files[0]))
            bm          = parse_brain_model(tpl_img)
            tpl_labels  = load_template_networks(TEMPLATE_PATH, bm)
            net_arr     = consensus_network_assignment(density_files, tpl_labels)

            # Zero non-template communities, then spatially regularise:
            # remove <30 mm² pieces + dilate neighbours into all unlabelled
            # cortical vertices (Gordon 2017 p.e6).
            net_arr[~np.isin(net_arr, TEMPLATE_NETWORK_IDS)] = 0
            anat_dir = FMRIPREP_DIR / sub / "anat"
            surfs_L  = sorted(anat_dir.glob(f"{sub}_*hemi-L*den-32k*midthickness.surf.gii"))
            surfs_R  = sorted(anat_dir.glob(f"{sub}_*hemi-R*den-32k*midthickness.surf.gii"))
            if surfs_L and surfs_R:
                net_arr = fill_network_map(net_arr, tpl_img, surfs_L[0], surfs_R[0],
                                            min_piece_mm2=30.0)
            else:
                print(f"  WARNING: 32k midthickness surfaces not found — "
                      f"saving consensus without spatial fill", flush=True)

            save_community_cifti(net_arr, tpl_img, identity_path)
            n_nets = len(set(net_arr[net_arr > 0]))
            print(f"  ✓ {n_nets} networks assigned → {identity_path.name}  "
                  f"({time.time()-t4:.1f} s)", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Phase 5 — Inconsistency map across density thresholds
# A vertex is inconsistent at a transition (d_i → d_{i+1}) if:
#   (1) its network assignment changes, AND
#   (2) both the old and new network are present at both thresholds
# ════════════════════════════════════════════════════════════════════════════
print("\n── Phase 5: Inconsistency map ───────────────────────────────────────────")
incons_path = out_sub / "inconsistency_count.dscalar.nii"

if incons_path.exists() and not OVERWRITE:
    print(f"  {incons_path.name}: cached — skipping", flush=True)
else:
    density_files = [out_sub / f"infomap_{_tag(d)}.dscalar.nii" for d in DENSITIES]
    density_files = [p for p in density_files if p.exists() and p.stat().st_size > 0]

    if len(density_files) < 2:
        print(f"  WARNING: need ≥2 density files — skipping", flush=True)
    else:
        t5 = time.time()
        assignments = np.array([
            nib.load(str(p)).get_fdata()[0].astype(np.int32)
            for p in density_files
        ])  # (n_densities, n_gray)

        n_gray      = assignments.shape[1]
        incons_count = np.zeros(n_gray, dtype=np.int32)

        for i in range(len(assignments) - 1):
            net_i  = assignments[i]
            net_i1 = assignments[i + 1]

            nets_at_i  = set(net_i[net_i > 0].tolist())
            nets_at_i1 = set(net_i1[net_i1 > 0].tolist())

            changed      = (net_i != net_i1) & (net_i > 0) & (net_i1 > 0)
            both_present = np.isin(net_i, list(nets_at_i1)) & \
                           np.isin(net_i1, list(nets_at_i))
            incons_count += (changed & both_present).astype(np.int32)

        ref_img = nib.load(str(density_files[0]))
        save_community_cifti(incons_count, ref_img, incons_path)
        save_community_cifti((incons_count > 0).astype(np.int32), ref_img,
                             out_sub / "inconsistency_mask.dscalar.nii")

        n_incons = int((incons_count > 0).sum())
        print(f"  ✓ {n_incons:,} inconsistent vertices ({n_incons / n_gray * 100:.1f}%)  "
              f"max transitions={incons_count.max()}  ({time.time()-t5:.1f} s)", flush=True)

print(f"\n✓ {sub} completed in {(time.time()-t_sub)/60:.1f} min", flush=True)
PYEOF

EXIT_CODE=$?
echo ""
echo "========================================================"
echo "Finished : $(date)"
echo "Exit     : ${EXIT_CODE}"
echo "========================================================"
exit ${EXIT_CODE}
