"""Smoke tests — validate a fresh install without touching real data.

Run after `pip install -e .`:

    pytest tests/ -v

These check that the package imports, the central config resolves, the vendored
atlas is present, and the external-tool config is wired through — i.e. that the
machine is ready to run Stages 2–4. They do NOT run the pipeline or read fMRI data.
"""
import importlib

import pytest

CORE_MODULES = [
    "neurox_config",
    "netmap",
    "parcel_network_structure",
    "watershed_parcellation",
    "netmap_viz",
    "RSFC_preprocessing",
]


@pytest.mark.parametrize("mod", CORE_MODULES)
def test_import(mod):
    """Every core module imports (proves the editable install + deps)."""
    importlib.import_module(mod)


def test_config_paths_under_project():
    import neurox_config as c

    assert c.PROJECT_DIR.is_dir()
    # The data/results/cache trees default to under the project root.
    for p in (c.DATA_DIR, c.RESULTS_DIR, c.CACHE_DIR, c.ATLAS_DIR):
        assert str(p).startswith(str(c.PROJECT_DIR))


def test_vendored_atlas_present():
    """The five atlas files the pipeline consumes are vendored & resolvable."""
    import neurox_config as c

    for f in (c.SURF_L, c.SURF_R, c.SURF_L_INFLATED, c.SURF_R_INFLATED,
              c.NETWORKS_TEMPLATE):
        assert f.exists(), f"missing vendored atlas file: {f}"


def test_wb_command_wired_into_modules():
    """WB_COMMAND from config is the single source used by every module."""
    import neurox_config as c
    import parcel_network_structure as pns
    import watershed_parcellation as wp
    import RSFC_preprocessing as rp

    assert pns.WB_COMMAND == c.WB_COMMAND
    assert wp.WB_COMMAND_DEFAULT == c.WB_COMMAND
    assert rp.WB_COMMAND == c.WB_COMMAND


def test_network_metadata_consistent():
    """netmap is the single source of truth for network ids/names."""
    import netmap

    assert len(netmap.TEMPLATE_NETWORK_IDS) > 0
    for nid in netmap.TEMPLATE_NETWORK_IDS:
        assert nid in netmap.NETWORK_NAMES
