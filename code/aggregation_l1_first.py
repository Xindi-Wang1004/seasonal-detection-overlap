#!/usr/bin/env python3
"""Sample-level L1 normalisation before monthly averaging, used as an aggregation sensitivity."""
from __future__ import annotations

import pandas as pd

from paths import ROOT
from load_communities import (
    cell_pair_vectors,
    occupancy_labels,
    season_from_months,
    metrics_from_cells,
)
from sequencing_depth import site_raw_tables


def l1_then_month_mean(asv, meta, id_col, date_col):
    meta = meta.copy()
    meta["Date"] = pd.to_datetime(meta[date_col], errors="coerce")
    meta = meta.dropna(subset=["Date"])
    cols = [c for c in meta[id_col].astype(str) if c in asv.columns]
    meta = meta[meta[id_col].astype(str).isin(cols)].copy()
    meta["ym"] = meta["Date"].dt.to_period("M").astype(str)
    X = asv[cols].fillna(0.0)
    frames, rows = [], []
    for ym, g in meta.groupby("ym", sort=True):
        c = g[id_col].astype(str).tolist()
        block = X[c]
        denom = block.sum(axis=0).replace(0.0, 1.0)
        frames.append((block / denom).mean(axis=1))
        rows.append(ym)
    Xm = pd.concat(frames, axis=1)
    Xm.columns = rows
    env = pd.DataFrame({
        "ym": rows,
        "month": [int(ym.split("-")[1]) for ym in rows],
        "year": [int(ym.split("-")[0]) for ym in rows],
    })
    Xraw = Xm.fillna(0.0).to_numpy(dtype=float).T
    keep = (Xraw > 0).sum(0) >= 2
    Xraw = Xraw[:, keep]
    s = Xraw.sum(1, keepdims=True)
    s[s == 0] = 1.0
    X = Xraw / s
    st = occupancy_labels(X)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(env["month"].to_numpy())[iu]
    obs = metrics_from_cells(cells, bc, d)
    return obs


def main():
    rows = []
    for site, (asv, meta, id_col, date_col) in site_raw_tables().items():
        obs = l1_then_month_mean(asv, meta, id_col, date_col)
        rows.append({
            "site": site,
            "mode": "L1_each_sample_then_month_mean",
            "delta_beta": obs["delta_beta"],
            "beta_det": obs["beta_inter_det"],
            "beta_both": obs["beta_inter_both"],
        })
        print(site, obs["delta_beta"], flush=True)
    out = ROOT / "results" / "aggregation_l1_first.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
