"""Single source of truth for filesystem paths and external-tool locations.

Every path the pipeline needs is derived here from environment variables, with
sensible *project-relative* defaults, so nothing is hardcoded to one machine.
Override any value by exporting the matching env var (or putting it in a ``.env``
file at the project root — see ``.env.example``).

Usage::

    from neurox_config import (
        PROJECT_DIR, DATA_DIR, RESULTS_DIR, CACHE_DIR,
        WB_COMMAND, ATLAS_DIR, SURF_L, SURF_R, NETWORKS_TEMPLATE,
        cohort_data, cohort_results,
    )
"""
from __future__ import annotations

import os
from pathlib import Path

# ── Project root ────────────────────────────────────────────────────────────
# Default: the parent of this file's directory (``src/`` → repo root). Override
# with NEUROX_PROJECT_DIR if the code lives somewhere else relative to data.
PROJECT_DIR = Path(
    os.environ.get("NEUROX_PROJECT_DIR", Path(__file__).resolve().parent.parent)
).resolve()

# ── Optional .env loading ───────────────────────────────────────────────────
# If python-dotenv is installed, load PROJECT_DIR/.env so that the variables
# read below pick it up.  Never overrides already-exported env vars.
try:  # pragma: no cover - convenience only
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env", override=False)
except Exception:
    pass


def _path(env: str, default: Path) -> Path:
    """Return Path from env var ``env`` if set & non-empty, else ``default``."""
    val = os.environ.get(env, "").strip()
    return Path(val).expanduser() if val else Path(default)


# ── Core data / output trees ────────────────────────────────────────────────
DATA_DIR    = _path("NEUROX_DATA_DIR",    PROJECT_DIR / "data")
RESULTS_DIR = _path("NEUROX_RESULTS_DIR", PROJECT_DIR / "results")
CACHE_DIR   = _path("NEUROX_CACHE_DIR",   PROJECT_DIR / "cache")
LOGS_DIR    = _path("NEUROX_LOGS_DIR",    PROJECT_DIR / "logs")
EXTERNAL_DIR = _path("NEUROX_EXTERNAL_DIR", PROJECT_DIR / "external")
ASSETS_DIR  = _path("NEUROX_ASSETS_DIR",  PROJECT_DIR / "assets")

# ── Atlas (fs_LR 32k Conte69 surfaces + Gordon group network template) ──────
# Defaults to the small vendored copy in assets/atlas/. If you keep the full
# MSCcodebase atlas under external/, point NEUROX_ATLAS_DIR there instead.
ATLAS_DIR = _path("NEUROX_ATLAS_DIR", ASSETS_DIR / "atlas")
SURF_L            = ATLAS_DIR / "Conte69.L.midthickness.32k_fs_LR.surf.gii"
SURF_R            = ATLAS_DIR / "Conte69.R.midthickness.32k_fs_LR.surf.gii"
SURF_L_INFLATED   = ATLAS_DIR / "Conte69.L.inflated.32k_fs_LR.surf.gii"
SURF_R_INFLATED   = ATLAS_DIR / "Conte69.R.inflated.32k_fs_LR.surf.gii"
NETWORKS_TEMPLATE = ATLAS_DIR / "Networks_template.dscalar.nii"

# ── External tools ──────────────────────────────────────────────────────────
# Connectome Workbench. Default relies on PATH; override WB_COMMAND with the
# absolute path to wb_command if it isn't on your PATH.
WB_COMMAND = os.environ.get("WB_COMMAND", "wb_command")

# FreeSurfer license (used by fMRIPrep). Keep this OUTSIDE version control.
FS_LICENSE = _path("FS_LICENSE", PROJECT_DIR / "license.txt")

# fMRIPrep container runtime (udocker on the EPFL RCP pod — see README).
UDOCKER_DIR    = os.environ.get("UDOCKER_DIR", "")
FMRIPREP_IMAGE = os.environ.get("FMRIPREP_IMAGE", "fmriprep")


# ── Convenience helpers ─────────────────────────────────────────────────────
def cohort_data(cohort: str) -> Path:
    """``data/<cohort>`` (e.g. ``cohort_data('MSC_controls')``)."""
    return DATA_DIR / cohort


def cohort_results(cohort: str) -> Path:
    """``results/<cohort>``."""
    return RESULTS_DIR / cohort


if __name__ == "__main__":  # quick manual check: `python -m neurox_config`
    for k in (
        "PROJECT_DIR", "DATA_DIR", "RESULTS_DIR", "CACHE_DIR", "EXTERNAL_DIR",
        "ASSETS_DIR", "ATLAS_DIR", "NETWORKS_TEMPLATE", "WB_COMMAND", "FS_LICENSE",
    ):
        print(f"{k:18s} = {globals()[k]}")
