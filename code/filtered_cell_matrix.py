#!/usr/bin/env python3
"""Organelle-filtered occupancy × detection cell matrix used by Figure 2 and Table 1."""
from __future__ import annotations

import pandas as pd

from paths import ROOT
from load_communities import load_all
from taxonomy import load_taxonomy
from bootstrap_tables import organelle_hits, filter_Xm
from cell_partition import cell_matrix_site


def main():
    sites = load_all("F4")
    frames = []
    for site, (Xm, env) in sites.items():
        tax = load_taxonomy(site)
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        Xm_f = filter_Xm(Xm, drop_ids)
        mat, *_ = cell_matrix_site(site, Xm_f, env)
        frames.append(mat)
        print(site, "cells", len(mat), flush=True)
    out_df = pd.concat(frames, ignore_index=True)
    # Figure script expects these short names.
    slim = out_df.rename(columns={
        "frac_of_BC_seasonal_delta": "frac_fitted_BC",
        "eligible_Mge0.02": "eligible",
    })
    dest = ROOT / "results" / "organelle_filter" / "cell_matrix_filtered.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    slim.to_csv(dest, index=False)
    out_df.to_csv(ROOT / "results" / "organelle_filter" / "cell_matrix_filtered_full.csv", index=False)
    print("wrote", dest)


if __name__ == "__main__":
    main()
