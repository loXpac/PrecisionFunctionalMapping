# external/ — third-party reference code & atlases (not tracked in git)

This directory holds large third-party assets the project references. It is
**gitignored** (except this file). Re-fetch the pieces you need:

| Subdirectory | What it is | How to obtain |
|---|---|---|
| `MSCcodebase-master/` | MATLAB reference implementation of the MSC pipeline (Gordon et al. 2017). Source of the fs_LR 32k **Conte69 atlas** + **`Networks_template.dscalar.nii`**. | https://github.com/MidnightScanClub/MSCcodebase (download/clone) |
| `WatershedParcellation.jl-main/` | Julia reference for the watershed parcellation (Myers et al. 2024). The project uses a **Python port** (`src/watershed_parcellation.py`), so this is reference only. | https://github.com/myersm0/WatershedParcellation.jl |
| `Parcels_release/` | Gordon (2016) group parcellation release. Reference data, not consumed by the pipeline. | https://balsa.wustl.edu/ (Gordon 2016 parcellation) |

## You usually do NOT need any of this to run the pipeline

The five small atlas files the code actually reads are **vendored** in
[`../assets/atlas/`](../assets/atlas/) and are tracked in git:

- `Conte69.{L,R}.midthickness.32k_fs_LR.surf.gii`
- `Conte69.{L,R}.inflated.32k_fs_LR.surf.gii`
- `Networks_template.dscalar.nii`

If you prefer to point the code at the full MSCcodebase atlas instead of the
vendored copy, set `NEUROX_ATLAS_DIR` in your `.env` (see `../.env.example`).
