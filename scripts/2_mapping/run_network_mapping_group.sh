#!/bin/bash
#SBATCH --job-name=msc_netmap_group
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/netmap_group_%j.out
#SBATCH --error=logs/netmap_group_%j.err

# Submit after the array job finishes:
#   sbatch --dependency=afterok:<ARRAY_JOB_ID> run_network_mapping_group.sh

# ── Configuration ─────────────────────────────────────────────────────────────
# Override cohort at submission time:
#   PATIENT_SUBSET=MSC_controls sbatch run_network_mapping_group.sh
PATIENT_SUBSET="${PATIENT_SUBSET:-OUD}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_DIR="${SLURM_SUBMIT_DIR:-$PROJECT_DIR}"
DATA_DIR="${PROJECT_DIR}/data/${PATIENT_SUBSET}"
OVERWRITE="${OVERWRITE:-false}"

# Load machine-specific config (WB_COMMAND, etc.) if present.
[ -f "${PROJECT_DIR}/.env" ] && set -a && . "${PROJECT_DIR}/.env" && set +a

[ -f "${PROJECT_DIR}/.venv/bin/activate" ] && source "${PROJECT_DIR}/.venv/bin/activate"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

mkdir -p "${BASE_DIR}/logs"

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

python3 - <<PYEOF
import sys, os, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import nibabel as nib

for pkg, install in [("infomap", "infomap")]:
    try:
        __import__(pkg)
    except ImportError:
        sys.exit(f"ERROR: '{pkg}' not installed. Run: pip install {install}")

from netmap import (
    load_and_concat_sessions,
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
DENOISED_DIR       = DATA_DIR / "denoised"
from neurox_config import RESULTS_DIR, NETWORKS_TEMPLATE
OUT_DIR            = RESULTS_DIR / DATA_DIR.name / "network_mapping"

EXCLUDED_SUBJECTS  = {"sub-521CPO", "sub-546CPO"}  # equal to set() if you want to leave it empty
SMOOTH_SIGMA_MM    = 2.55
DENSITIES          = [0.003, 0.004, 0.005, 0.010, 0.015, 0.020,
                      0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
MIN_COMMUNITY_SIZE = 400
INFOMAP_TRIALS     = 10
INFOMAP_SEED       = 42
OVERWRITE          = os.environ.get("OVERWRITE", "false").lower() == "true"
TEMPLATE_PATH      = NETWORKS_TEMPLATE

# ── Collect available Fisher-z matrices ──────────────────────────────────────
smooth_by_subject = defaultdict(list)
suffix = f"_MSCclean_smooth{SMOOTH_SIGMA_MM}mmsigma.dtseries.nii"
for p in sorted(DENOISED_DIR.rglob(f"*{suffix}")):
    parts = p.relative_to(DENOISED_DIR).parts
    if len(parts) >= 3:
        sub = parts[0]
        if sub not in EXCLUDED_SUBJECTS and sub.startswith("sub-"):
            smooth_by_subject[sub].append(p)

subjects = sorted(smooth_by_subject.keys())
z_paths  = [(sub, OUT_DIR / sub / "corr_z.npy") for sub in subjects]
z_paths  = [(sub, p) for sub, p in z_paths if p.exists()]

if not z_paths:
    sys.exit("ERROR: no corr_z.npy files found — run the array job first")

print(f"Found {len(z_paths)} Fisher-z matrices: {[s for s, _ in z_paths]}", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Accumulate Fisher-z sum, one subject at a time
# Memory peak: z_sum (~33 GB) + one loaded matrix (~33 GB) = ~66 GB
# ════════════════════════════════════════════════════════════════════════════
print("\n── Accumulating Fisher-z matrices ───────────────────────────────────────")
t0    = time.time()
z_sum = None

for sub, path in z_paths:
    print(f"  Loading {sub} ...", flush=True)
    z = np.load(str(path))
    if z_sum is None:
        z_sum = z
    else:
        z_sum += z
        del z

n_sub = len(z_paths)
print(f"  Averaging {n_sub} subjects ...", flush=True)
z_sum /= np.float32(n_sub)
np.tanh(z_sum, out=z_sum)
corr_avg = z_sum
z_sum    = None
n_gray   = corr_avg.shape[0]
print(f"  ✓ Group average ready  ({time.time()-t0:.0f} s)", flush=True)

# ── Load a template CIFTI image ──────────────────────────────────────────────
first_sub = z_paths[0][0]
_, template_img = load_and_concat_sessions(smooth_by_subject[first_sub])

# ════════════════════════════════════════════════════════════════════════════
# Group-average Infomap
# Memory peak: corr_avg (~33 GB) + pos_pairs (~24 GB) = ~57 GB
# ════════════════════════════════════════════════════════════════════════════
print("\n── Group-average Infomap ────────────────────────────────────────────────")
group_dir = OUT_DIR / "group_average"
group_dir.mkdir(parents=True, exist_ok=True)

print("  Extracting positive upper-triangle pairs ...", flush=True)
t_ext         = time.time()
pos_pairs_avg = extract_positive_pairs(corr_avg)
print(f"  {len(pos_pairs_avg[2]):,} positive pairs  ({time.time()-t_ext:.0f} s)", flush=True)

for density in DENSITIES:
    tag      = f"d{int(round(density * 10000)):04d}"
    out_path = group_dir / f"infomap_{tag}.dscalar.nii"
    if out_path.exists() and not OVERWRITE:
        continue
    t_d  = time.time()
    adj  = threshold_by_density(corr_avg, density, pos_pairs=pos_pairs_avg)
    raw  = run_infomap(adj, n_trials=INFOMAP_TRIALS, seed=INFOMAP_SEED)
    flt  = filter_small_communities(raw, min_size=MIN_COMMUNITY_SIZE)
    arr  = assignments_to_array(flt, n_gray)
    save_community_cifti(arr, template_img, out_path)
    n_comm = len({v for v in flt.values() if v > 0})
    print(f"  {density*100:.1f}%  edges={adj.nnz//2:,}  communities={n_comm}  ({time.time()-t_d:.1f} s)", flush=True)

del pos_pairs_avg, corr_avg

# ════════════════════════════════════════════════════════════════════════════
# Consensus network identity assignment (group)
# ════════════════════════════════════════════════════════════════════════════
print("\n── Consensus network assignment (group) ─────────────────────────────────")
identity_path = group_dir / "network_identity.dscalar.nii"

if identity_path.exists() and not OVERWRITE:
    print(f"  {identity_path.name}: cached — skipping", flush=True)
elif not TEMPLATE_PATH.exists():
    print(f"  WARNING: template not found at {TEMPLATE_PATH} — skipping", flush=True)
else:
    t4 = time.time()
    density_files = sorted([p for p in group_dir.glob("infomap_d*.dscalar.nii")
                            if p.stat().st_size > 0], key=lambda p: p.stem)
    if len(density_files) < len(DENSITIES):
        print(f"  WARNING: only {len(density_files)}/{len(DENSITIES)} density "
              f"files present — skipping", flush=True)
    else:
        ref_img    = nib.load(str(density_files[0]))
        bm         = parse_brain_model(ref_img)
        tpl_labels = load_template_networks(TEMPLATE_PATH, bm)
        net_arr    = consensus_network_assignment(density_files, tpl_labels)

        # Zero non-template communities, then spatially regularise: remove
        # <30 mm² pieces + dilate neighbours into unlabelled cortical vertices
        # (Gordon 2017 p.e6).  Group-level surfaces = Conte69 32k midthickness.
        net_arr[~np.isin(net_arr, TEMPLATE_NETWORK_IDS)] = 0
        conte = BASE_DIR / "MSCcodebase-master" / "Utilities" / "Conte69_atlas-v2.LR.32k_fs_LR.wb"
        surf_l = conte / "Conte69.L.midthickness.32k_fs_LR.surf.gii"
        surf_r = conte / "Conte69.R.midthickness.32k_fs_LR.surf.gii"
        if surf_l.exists() and surf_r.exists():
            net_arr = fill_network_map(net_arr, ref_img, str(surf_l), str(surf_r),
                                        min_piece_mm2=30.0)
        else:
            print(f"  WARNING: Conte69 midthickness surfaces not found — "
                  f"saving consensus without spatial fill", flush=True)

        save_community_cifti(net_arr, ref_img, identity_path)
        n_nets = len(set(net_arr[net_arr > 0]))
        print(f"  ✓ {n_nets} networks assigned → {identity_path.name}  "
              f"({time.time()-t4:.1f} s)", flush=True)

# ════════════════════════════════════════════════════════════════════════════
# Inconsistency map (group average)
# ════════════════════════════════════════════════════════════════════════════
print("\n── Inconsistency map (group) ────────────────────────────────────────────")
incons_path = group_dir / "inconsistency_count.dscalar.nii"

if incons_path.exists() and not OVERWRITE:
    print(f"  {incons_path.name}: cached — skipping", flush=True)
else:
    def _tag(d): return f"d{int(round(d * 10000)):04d}"
    density_files = [group_dir / f"infomap_{_tag(d)}.dscalar.nii" for d in DENSITIES]
    density_files = [p for p in density_files if p.exists() and p.stat().st_size > 0]

    if len(density_files) < 2:
        print(f"  WARNING: need ≥2 density files — skipping", flush=True)
    else:
        t5 = time.time()
        assignments = np.array([
            nib.load(str(p)).get_fdata()[0].astype(np.int32)
            for p in density_files
        ])

        n_gray       = assignments.shape[1]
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
                             group_dir / "inconsistency_mask.dscalar.nii")

        n_incons = int((incons_count > 0).sum())
        print(f"  ✓ {n_incons:,} inconsistent vertices ({n_incons / n_gray * 100:.1f}%)  "
              f"max transitions={incons_count.max()}  ({time.time()-t5:.1f} s)", flush=True)

print("\n========================================================")
print(f"Finished  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Subjects  : {n_sub}")
print("========================================================")
PYEOF

EXIT_CODE=$?
echo ""
echo "========================================================"
echo "Finished : $(date)"
echo "Exit     : ${EXIT_CODE}"
echo "========================================================"
exit ${EXIT_CODE}
