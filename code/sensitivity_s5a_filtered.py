#!/usr/bin/env python3
"""Organelle-filtered point estimates for Supplementary Table S5A."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_tables import filter_Xm, organelle_hits
from cell_partition import prepare_min_months
from filtered_sites import load_filtered_sites
from load_communities import (
    cell_pair_vectors,
    metrics_from_cells,
    prepare,
    season_from_months,
)
from paths import ROOT
from sequencing_depth import site_raw_tables
from taxonomy import load_taxonomy


def delta_from_prepared(X, st, months):
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    return float(metrics_from_cells(cells, bc, d)["delta_beta"])


def delta_from_xm(Xm, env, **kwargs):
    X, st, months, years, dates, yms = prepare(Xm, env, **kwargs)
    return delta_from_prepared(X, st, months)


def aggregation_filtered(site, drop_ids):
    asv, meta, id_col, date_col = site_raw_tables()[site]
    asv = filter_Xm(asv, drop_ids)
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
        "Date": [pd.Timestamp(ym + "-15") for ym in rows],
    })
    return delta_from_xm(Xm, env)


def main():
    sites = load_filtered_sites()
    rows = []
    for site, rec in sites.items():
        Xm, env = rec["Xm"], rec["env"]
        tax = load_taxonomy(site)
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        specs = [
            ("baseline_[0.20,0.90)", delta_from_xm(Xm, env)),
            ("occupancy_[0.10,0.80)", delta_from_xm(Xm, env, core_min=0.80, inter_min=0.10)),
            ("occupancy_[0.25,0.95)", delta_from_xm(Xm, env, core_min=0.95, inter_min=0.25)),
            ("floor_1e-4", delta_from_xm(Xm, env, det_floor=1e-4)),
            ("aggregation_L1_then_month_mean", aggregation_filtered(site, drop_ids)),
        ]
        X1, st1, months1, years1, nkeep, ndrop = prepare_min_months(Xm, env, min_months=1)
        specs.append(("min_months_1", delta_from_prepared(X1, st1, months1)))
        for name, val in specs:
            rows.append({"site": site, "setting": name, "delta_beta": val})
            print(site, name, f"{val:.6f}", flush=True)
    out = ROOT / "results" / "sensitivity_s5a_filtered.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
