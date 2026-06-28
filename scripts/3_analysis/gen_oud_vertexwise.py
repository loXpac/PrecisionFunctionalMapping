#!/usr/bin/env python3
"""Per-OUD-subject VERTEX-WISE canonical network map at the vertex-wise best
density (0.4 %). Applies the Gordon-2017 canonical recipe
(≤400-vertex community removal → greedy template match → <30 mm² piece removal +
neighbour-dilation fill) to each subject's existing raw Infomap map. Pure
compute (no GL) — saves infomap_d0040_canonical.dscalar.nii per subject so the
notebook render cell just loads + renders.
"""
import sys
from pathlib import Path
import nibabel as nib

from netmap_viz import canonical_network_map, save_matched_dscalar

from neurox_config import RESULTS_DIR, SURF_L as _SURF_L, SURF_R as _SURF_R, NETWORKS_TEMPLATE
NM_OUD   = RESULTS_DIR / "OUD/network_mapping"
SURF_L   = str(_SURF_L)
SURF_R   = str(_SURF_R)
TEMPLATE = str(NETWORKS_TEMPLATE)

TAG = "d0040"     # 0.4 % — vertex-wise best density
SUBJECTS = [f"sub-{s}" for s in
            ["522CPO","525CPO","526CPO","529CPO","530CPO",
             "534CPO","536CPO","538CPO","540CPO"]]


def main():
    print(f"vertex-wise canonical @ {TAG} for {len(SUBJECTS)} subjects", flush=True)
    for sub in SUBJECTS:
        raw = NM_OUD / sub / f"infomap_{TAG}.dscalar.nii"
        out = NM_OUD / sub / f"infomap_{TAG}_canonical.dscalar.nii"
        if not raw.exists():
            print(f"  {sub}: raw {raw.name} missing — skipped", flush=True); continue
        canonical, ref = canonical_network_map(
            raw, TEMPLATE, SURF_L, SURF_R,
            min_comm_size=400, min_piece_mm2=30.0, min_jaccard=0.10)
        save_matched_dscalar(canonical, ref, out)
        import numpy as np
        n_nets = len([c for c in np.unique(canonical) if c != 0])
        cov = 100.0 * int((canonical[:59412] > 0).sum()) / 59412
        print(f"  {sub}: {n_nets} nets, {cov:.0f}% cortical coverage → {out.name}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
