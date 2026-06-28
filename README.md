# NeuroX — Precision Functional Mapping in Opioid Use Disorder

A Python re-implementation of **Gordon et al. (2017), "Precision Functional
Mapping of Individual Human Brains"** (*Neuron* 95:791–807), applied to two
cohorts: the public **Midnight Scan Club** healthy controls (`MSC_controls`) and
an in-house **opioid-use-disorder** cohort (`OUD`). Starting from resting-state
fMRI, the pipeline runs fMRIPrep, denoises the surface time series, and maps each
individual's functional-connectivity networks **three ways** — vertex-wise and
two parcel-wise variants (gradient + watershed) — then derives graph-theoretic
summaries and figures. The science background lives in [docs/overview.md](docs/overview.md);
this README is the operational guide from clone to results.

---

## Pipeline at a glance

```
 raw BIDS fMRI                          data/<cohort>/raw/
      │  Stage 1 — scripts/1_preprocessing/run_fmriprep_array.sh  (fMRIPrep 25.0.0, udocker)
      ▼
 fMRIPrep derivatives (CIFTI 91k + 32k surfaces + confounds)   data/<cohort>/fmriprep_outputs/
      │  Stage 2 — src/RSFC_preprocessing.py  (run from notebooks/RSFC_preprocessing.ipynb)
      │            + scripts/1_preprocessing/run_smooth.sh  (geodesic smoothing)
      ▼
 denoised + smoothed time series        data/<cohort>/denoised/.../*_MSCclean_smooth2.55mmsigma.dtseries.nii
      │  Stage 3 — network mapping (pick one or more representations)
      ├─ 3a vertex-wise   scripts/2_mapping/run_network_mapping.sh + run_network_mapping_group.sh
      ├─ 3b parcel/gradient   scripts/2_mapping/run_parcel_network_structure.sh
      └─ 3c parcel/watershed  scripts/2_mapping/run_watershed_parcellation.sh
      ▼
 network maps + graph metrics           results/<cohort>/{network_mapping,parcel_network}/...
      │  Stage 4 — visualization & analysis
      ▼
 figures + group summaries               scripts/3_analysis/*  +  notebooks/*
```

`<cohort>` is `MSC_controls` or `OUD`, selected with the `PATIENT_SUBSET` env var.

| Stage | Command (entry point) | Reads | Produces |
|------|------------------------|-------|----------|
| 1. fMRIPrep | [run_fmriprep_array.sh](scripts/1_preprocessing/run_fmriprep_array.sh) | `data/<cohort>/raw/` + FreeSurfer license | `data/<cohort>/fmriprep_outputs/` |
| 2. RSFC denoise | [RSFC_preprocessing.py](src/RSFC_preprocessing.py) via [notebook](notebooks/RSFC_preprocessing.ipynb) | `fmriprep_outputs/` | `*_MSCclean.dtseries.nii` |
| 2. Smooth | [run_smooth.sh](scripts/1_preprocessing/run_smooth.sh) | `*_MSCclean.dtseries.nii` | `*_MSCclean_smooth2.55mmsigma.dtseries.nii` |
| 3a. Vertex-wise | [run_network_mapping.sh](scripts/2_mapping/run_network_mapping.sh) (+ [_group](scripts/2_mapping/run_network_mapping_group.sh)) | `denoised/` | `results/<cohort>/network_mapping/` |
| 3b. Parcel (gradient) | [run_parcel_network_structure.sh](scripts/2_mapping/run_parcel_network_structure.sh) | `denoised/` | `results/<cohort>/parcel_network/gradient/` |
| 3c. Parcel (watershed) | [run_watershed_parcellation.sh](scripts/2_mapping/run_watershed_parcellation.sh) | `denoised/` | `results/<cohort>/parcel_network/watershed/` |
| 4. Viz / analysis | [scripts/3_analysis/](scripts/3_analysis/) + notebooks | `results/` | figures in `results/`, `presentation/` |

---

## Setup

### Prerequisites
- **Python 3.12** (the project was built and pinned on 3.12.11).
- **Connectome Workbench** `wb_command` — used for CIFTI gradient/smoothing
  (Stages 2–3). [Download](https://www.humanconnectome.org/software/connectome-workbench).
- **For Stage 1 only:** a container runtime for fMRIPrep 25.0.0 and a
  **FreeSurfer license** (free, https://surfer.nmr.mgh.harvard.edu/registration.html).
  This repo runs fMRIPrep through **udocker** because the deployment pod lacks the
  privileges for Singularity/Apptainer (see [docs/overview.md](docs/overview.md)).
  Stages 2–4 do **not** need a container.

### Install
```bash
git clone https://github.com/loXpac/NeuroX-project.git
cd NeuroX-project

python3.12 -m venv .venv
source .venv/bin/activate

# Editable install: pins the ~16 runtime deps AND puts the src/ modules on the
# path, so `from netmap import ...` works in scripts and notebooks unchanged.
pip install -e .
```
Dependencies are pinned in [pyproject.toml](pyproject.toml) (mirrored in
[requirements.txt](requirements.txt)); `pip install -e .` installs the same set.

### Configure paths (`.env`)
Paths and tool locations are read from environment variables by
[src/neurox_config.py](src/neurox_config.py), with project-relative defaults.
Copy the template and set the two machine-specific values:
```bash
cp .env.example .env
# then edit .env:
#   WB_COMMAND=/abs/path/to/workbench/bin_linux64/wb_command
#   FS_LICENSE=/abs/path/to/freesurfer/license.txt   # Stage 1 only
```
Check it resolves:
```bash
python -m neurox_config      # prints PROJECT_DIR, ATLAS_DIR, WB_COMMAND, ...
pytest tests/                # 10 smoke checks: imports, config, vendored atlas
```
The fs_LR 32k atlas the pipeline needs (Conte69 surfaces + `Networks_template`)
is **vendored** in [assets/atlas/](assets/atlas/) — no download required.

---

## Data

Raw and derived data are **not** committed (`data/` is gitignored; it is large
and, for OUD, restricted). Expected layout:

```
data/<cohort>/
├── raw/                 # BIDS raw fMRI (sub-*/ses-*/func/…)
├── fmriprep_outputs/    # Stage 1 output (CIFTI 91k + 32k midthickness surfaces + confounds .tsv)
└── denoised/            # Stage 2 output
    └── sub-*/ses-*/*_MSCclean[_smooth2.55mmsigma].dtseries.nii
```

- **`MSC_controls`** — public Midnight Scan Club dataset (Gordon et al. 2017).
  Subjects `sub-MSC01`…`sub-MSC06` are used. Download the BIDS raw data from
  **OpenNeuro `ds000224`** into `data/MSC_controls/raw/`.
- **`OUD`** — in-house cohort (`sub-*CPO`), **not publicly available**.
  > **TODO (for the PI):** document how to obtain the OUD raw data (access
  > request / data-use agreement / contact), and the acquisition parameters
  > (scanner, TR, sequence, sessions). See the open questions in
  > [docs/overview.md](docs/overview.md) §3.

**What is committed:** code (`src/`, `scripts/`), config, the vendored atlas
(`assets/atlas/`), docs and notebooks. **What is not:** `data/`, `results/`,
`cache/`, `external/`, `.env`, `license.txt`, container images (`*.simg`) and
numeric dumps (`*.npy/*.npz`) — see [.gitignore](.gitignore).

---

## Running the pipeline

> **There is no SLURM scheduler in the reference deployment** — run the scripts
> with `bash`, not `sbatch` (the `#SBATCH` headers are inert documentation). Each
> script resolves the project root from its own location and activates `.venv`.
> Select the cohort with `PATIENT_SUBSET`.

### Stage 1 — fMRIPrep
Runs every subject in `data/<cohort>/raw/` (or one, if `SLURM_ARRAY_TASK_ID` is
set). Requires a configured container runtime (udocker on the reference pod) and
`FS_LICENSE`:
```bash
PATIENT_SUBSET=MSC_controls bash scripts/1_preprocessing/run_fmriprep_array.sh
```
→ `data/MSC_controls/fmriprep_outputs/sub-*/`. (On the udocker pod this is wrapped
as `runuser -u <user> -- bash …`; see the script header.)

### Stage 2 — denoise + smooth
Denoising (36-param regression → bandpass → geodesic smoothing) is driven from
[notebooks/RSFC_preprocessing.ipynb](notebooks/RSFC_preprocessing.ipynb), which
calls `run_msc_pipeline()` for each subject/session and writes both
`*_MSCclean.dtseries.nii` and the smoothed `*_MSCclean_smooth2.55mmsigma.dtseries.nii`.
To (re)run **just** the geodesic smoothing headless:
```bash
PATIENT_SUBSET=MSC_controls bash scripts/1_preprocessing/run_smooth.sh
```
→ `data/MSC_controls/denoised/sub-*/ses-*/`.
> **TODO:** a headless Stage-2 driver (loop over subjects without the notebook)
> would make this stage fully scriptable; today the per-subject loop lives in the
> notebook.

### Stage 3a — vertex-wise network mapping
Per-subject map (the `SLURM_ARRAY_TASK_ID` selects the subject index; loop over
all). `SLURM_CPUS_PER_TASK` sizes the BLAS/thread pools. **Memory: ~57 GB peak per
subject** — run sequentially, not in parallel.
```bash
# all 6 MSC subjects, one at a time
for i in $(seq 0 5); do
  SLURM_ARRAY_TASK_ID=$i SLURM_CPUS_PER_TASK=12 PATIENT_SUBSET=MSC_controls \
    bash scripts/2_mapping/run_network_mapping.sh
done
# then the group average
SLURM_CPUS_PER_TASK=16 PATIENT_SUBSET=MSC_controls \
  bash scripts/2_mapping/run_network_mapping_group.sh
```
→ `results/MSC_controls/network_mapping/{sub-*,group_average}/`
(`network_identity.dscalar.nii`, per-density `infomap_d*.dscalar.nii`,
`inconsistency_*`, and a cached `corr_z.npy`).

### Stage 3b — parcel-wise (gradient)
Loops over all subjects of the cohort internally:
```bash
SLURM_CPUS_PER_TASK=16 PATIENT_SUBSET=MSC_controls \
  bash scripts/2_mapping/run_parcel_network_structure.sh
```
→ `results/MSC_controls/parcel_network/gradient/{sub-*,all_subjects_graph_metrics.csv}`.

### Stage 3c — parcel-wise (watershed)
Per subject, a list, or the Gordon group-average boundary map. Geodesic distances
are cached in `cache/` and reused across subjects:
```bash
# one subject
SUBJECT=sub-MSC01 bash scripts/2_mapping/run_watershed_parcellation.sh
# group average over the 6 MSC controls
GROUP=true bash scripts/2_mapping/run_watershed_parcellation.sh
# OUD cohort: point DENOISED_DIR at the OUD denoised tree
DENOISED_DIR=data/OUD/denoised SUBJECT=sub-522CPO \
  bash scripts/2_mapping/run_watershed_parcellation.sh
```
→ `results/<cohort>/parcel_network/watershed/<id>/` (`*_parcel_map.dscalar.nii`,
`*_parcel_networks.dscalar.nii`, `*_parcel_network_data.npz`).

### Stage 4 — visualization & analysis
Figures and group summaries (run after Stage 3). For example:
```bash
PATIENT_SUBSET=MSC_controls python scripts/3_analysis/run_group_viz.py
```
plus the rendering/QC notebooks in [notebooks/](notebooks/)
(`watershed_results.ipynb`, `netmap_viz*.ipynb`, `parcel_viz.ipynb`,
`temporal_masking_QC.ipynb`). The watershed-calibration utilities
(`calibrate_w054.py`, `sweep_*`) reproduce the ~630-parcel tuning.

---

## Configuration reference

Set in `.env` (machine paths) or pass inline as env vars (run-time options).

| Variable | Default | Used by | Purpose |
|---|---|---|---|
| `WB_COMMAND` | `wb_command` (PATH) | Stages 2–3 | absolute path to Connectome Workbench |
| `FS_LICENSE` | `<project>/license.txt` | Stage 1 | FreeSurfer license file |
| `CONDA_PROFILE`, `UDOCKER_ENV`, `UDOCKER_DIR`, `FMRIPREP_IMAGE` | (pod-specific) | Stage 1 | udocker runtime for fMRIPrep |
| `NEUROX_DATA_DIR` / `NEUROX_RESULTS_DIR` / `NEUROX_CACHE_DIR` | `<project>/{data,results,cache}` | all | relocate data/output trees |
| `NEUROX_ATLAS_DIR` | `assets/atlas/` | Stages 2–3 | use a different atlas copy |
| `PATIENT_SUBSET` | `OUD` | Stages 1–3 | cohort: `MSC_controls` or `OUD` |
| `OVERWRITE` | `false` | Stage 3 | recompute subjects with existing outputs |
| `SLURM_ARRAY_TASK_ID` | — | 3a | subject index for `run_network_mapping.sh` |
| `SLURM_CPUS_PER_TASK` | 8 | 3 | thread-pool size |
| `SUBJECT` / `SUBJECTS` / `GROUP` / `DENOISED_DIR` / `METHOD` | see [driver docstring](scripts/2_mapping/run_watershed_parcellation.py) | 3c | watershed selection & options |

Analysis constants shared across Stage 3 (fixed to match the paper): edge
densities `0.3%–5.0%` (12 steps), `MIN_COMMUNITY_SIZE=400`, proximity mask
`30 mm`, geodesic smoothing `σ = 2.55 mm`.

---

## Repository structure

```
NeuroX-project/
├── src/                  # importable library (installed via `pip install -e .`)
│   ├── neurox_config.py  #   ← single source of paths/tool locations (reads .env)
│   ├── netmap.py                 # vertex-wise mapping, Infomap, consensus, template match
│   ├── parcel_network_structure.py  # parcellation, parcel RSFC, graph metrics, fill
│   ├── watershed_parcellation.py    # Python port of WatershedParcellation.jl
│   ├── netmap_viz.py             # surface-rendering helpers (surfplot)
│   └── RSFC_preprocessing.py     # Stage-2 denoising functions
├── scripts/
│   ├── 1_preprocessing/  # fMRIPrep + smoothing
│   ├── 2_mapping/        # Stage-3 drivers (vertex / gradient / watershed)
│   └── 3_analysis/       # group figures + calibration sweeps
├── notebooks/            # exploratory / QC / visualization notebooks
├── assets/atlas/         # vendored fs_LR 32k Conte69 surfaces + Networks_template
├── docs/                 # overview.md (science) + sources/ (paper citations)
├── tests/                # smoke tests (run: pytest tests/)
├── external/             # third-party reference code/atlases — gitignored; see its README
├── data/                 # raw + fMRIPrep + denoised  (gitignored, not committed)
├── results/              # pipeline outputs            (gitignored, not committed)
├── cache/                # geodesic-distance matrices  (gitignored, regenerable)
├── pyproject.toml        # package + pinned deps
├── requirements.txt      # curated, pinned runtime deps
└── .env.example          # copy to .env and edit
```

---

## Reproducibility notes

- **Seeds.** Infomap is seeded (`INFOMAP_SEED=42`); the watershed flooding uses
  `seed=0`; the corr-of-corr seed subsample uses `seed=42`. Runs are deterministic
  given identical inputs and thread counts. (BLAS thread count can perturb
  floating-point reductions at the last digits; set `SLURM_CPUS_PER_TASK`
  consistently for bit-comparability.)
- **Versions.** Python 3.12.11; key pins in [pyproject.toml](pyproject.toml)
  (numpy 2.2.6, scipy 1.15.3, nibabel 5.4.2, nilearn 0.13.1, infomap 2.9.2,
  bctpy 0.6.1, surfplot 0.2.0). fMRIPrep **25.0.0**. Connectome Workbench is
  external — record your `wb_command` version when reporting results.
- **Known deviation from Gordon 2017.** Frame censoring uses **FD > 0.4 mm** here
  vs **0.2 mm** in the paper (chosen to retain data given the shorter OUD
  sessions). See [docs/overview.md](docs/overview.md) §4.
- **Calibration.** The watershed group parcellation reaches the paper's ~630
  parcels at `remove_weak_boundaries threshold = 0.54`; the default driver uses
  `0.30` (~980 parcels). The `scripts/3_analysis/*_w054.py` utilities reproduce
  the calibrated maps.

---

## Open TODOs for the new collaborator
- **Headless Stage 2** — promote the notebook-driven denoising loop into a
  `scripts/1_preprocessing/run_denoise.sh` for full scriptability.
- **Future analysis** — OUD-vs-control group contrasts; tighten replication gaps
  (parcel count, FD threshold). See [docs/overview.md](docs/overview.md) §6.
