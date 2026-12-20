#!/usr/bin/env python3
"""Bedford Basin checks for cross-year pairs, occupancy bands, feature omission and exact bootstrap."""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from paths import ROOT
from filtered_sites import load_filtered_sites
from load_communities import cell_pair_vectors, season_from_months
from product_terms import both_parts_arrays, product_decomposition
from equal_depth import product_terms_from_X
from ols import ols_beta1
from taxonomy import load_taxonomy

OUT = ROOT / "results" / "bedford_attribution"
OUT.mkdir(parents=True, exist_ok=True)


def pair_subset_slopes(X, st, months, years, mask):
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    inter = np.where(st == "intermittent")[0]
    nI = len(inter)
    p = np.zeros(len(iu[0]))
    a = np.full(len(iu[0]), np.nan)
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        if not mask[t]:
            continue
        xi, xj = X[i, inter], X[j, inter]
        both = (xi > 0) & (xj > 0)
        nb = int(both.sum())
        p[t] = nb / nI if nI else 0.0
        if nb:
            a[t] = float(np.abs(xi[both] - xj[both]).mean())
    use = mask & np.isfinite(a)
    prod = product_decomposition(cells["D_intermittent_both"][use], p[use], a[use], d[use], nI)
    return {
        "n_pairs": int(mask.sum()),
        "n_pairs_with_codetection": int(use.sum()),
        "beta_BC": ols_beta1(bc[mask], d[mask]),
        "beta_det": ols_beta1(cells["D_intermittent_det"][mask], d[mask]),
        "beta_both": ols_beta1(cells["D_intermittent_both"][mask], d[mask]),
        "beta_p": prod["beta_p"],
        "beta_a": prod["beta_a"],
        "term_opportunity": prod["term_opportunity"],
        "term_conditional": prod["term_conditional"],
        "term_interaction": prod["term_interaction"],
        "mean_p": prod["pbar"],
        "n_intermittent": nI,
    }


def omit_features(X, st, months, drop_idx):
    st2 = np.array(st, dtype=object)
    st2[list(drop_idx)] = "low"
    out = product_terms_from_X(X, st2, months)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st2)
    d = season_from_months(months)[iu]
    finite = np.isfinite(a)
    out["beta_a"] = ols_beta1(a[finite], d[finite])
    out["n_intermittent"] = int(nI)
    out["reversal"] = bool(
        out["beta_both"] < 0 and out["term_opportunity"] < 0 and out["term_conditional"] > 0
    )
    return out


def main():
    sites = load_filtered_sites()
    rows = []
    for site, rec in sites.items():
        years = np.asarray(rec["years"])
        n = rec["X"].shape[0]
        iu = np.triu_indices(n, 1)
        masks = {
            "all_pairs": np.ones(len(iu[0]), dtype=bool),
            "cross_year": years[iu[0]] != years[iu[1]],
            "within_year": years[iu[0]] == years[iu[1]],
        }
        for name, mask in masks.items():
            row = pair_subset_slopes(rec["X"], rec["st"], rec["months"], years, mask)
            row["site"] = site
            row["pair_set"] = name
            row["reversal"] = bool(
                row["beta_both"] < 0 and row["term_opportunity"] < 0 and row["term_conditional"] > 0
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "pair_subset_slopes.csv", index=False)

    rec = sites["Bedford_Basin"]
    X, st, months = rec["X"], rec["st"], rec["months"]
    Xm = rec["Xm"]
    keep = (Xm.fillna(0.0).to_numpy().T > 0).sum(0) >= 2
    feat_ids = Xm.index.astype(str).to_numpy()[keep]
    occ = (X > 0).mean(axis=0)
    inter = st == "intermittent"
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    d = season_from_months(months)[iu]
    bands = [(0.20, 0.40), (0.40, 0.60), (0.60, 0.80), (0.80, 0.85), (0.85, 0.90)]
    band_rows = []
    additive_sum = 0.0
    for lo, hi in bands:
        band = (occ >= lo) & (occ < hi)
        a_band = np.full(len(iu[0]), np.nan)
        a_add = np.zeros(len(iu[0]))
        selected = band & inter
        for t, (i, j) in enumerate(zip(iu[0], iu[1])):
            both_band = (X[i, band] > 0) & (X[j, band] > 0)
            if both_band.any():
                a_band[t] = float(np.abs(X[i, band][both_band] - X[j, band][both_band]).mean())
            if n_both[t] > 0:
                both_sel = (X[i, selected] > 0) & (X[j, selected] > 0)
                a_add[t] = (
                    float(np.abs(X[i, selected][both_sel] - X[j, selected][both_sel]).sum() / n_both[t])
                    if both_sel.any()
                    else 0.0
                )
        finite = np.isfinite(a_band)
        beta_add = ols_beta1(a_add[n_both > 0], d[n_both > 0])
        additive_sum += beta_add
        band_rows.append({
            "occupancy_lo": lo,
            "occupancy_hi": hi,
            "n_features": int(band.sum()),
            "mean_relative_abundance": float(X[:, band].sum(axis=1).mean()),
            "band_beta_a": ols_beta1(a_band[finite], d[finite]),
            "additive_beta_a": beta_add,
            "n_pairs_with_band_codetection": int(finite.sum()),
        })
    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(OUT / "occupancy_band_slopes.csv", index=False)
    primary_beta_a = ols_beta1(a[np.isfinite(a)], d[np.isfinite(a)])

    tax = load_taxonomy("Bedford_Basin")
    tax["feature_id"] = tax["feature_id"].astype(str)
    high = (occ >= 0.80) & (occ < 0.90)
    high_idx = np.where(high)[0]
    order = high_idx[np.argsort(-X[:, high_idx].mean(axis=0))]
    top_rows = []
    for rank, k in enumerate(order[:10], start=1):
        top_rows.append({
            "rank_by_mean_abundance": rank,
            "feature_id": feat_ids[k],
            "occupancy": float(occ[k]),
            "mean_relative_abundance": float(X[:, k].mean()),
        })
    top = pd.DataFrame(top_rows).merge(tax, on="feature_id", how="left")
    top.to_csv(OUT / "high_occupancy_top_abundance.csv", index=False)

    omit_rows = []
    scenarios = [("primary", [])]
    for n in (1, 5, 10):
        scenarios.append((f"omit_{n}_most_abundant_occupancy_0.80_0.90", order[:n].tolist()))
    scenarios.append(("omit_occupancy_0.85_0.90", np.where((occ >= 0.85) & (occ < 0.90))[0].tolist()))
    scenarios.append(("omit_occupancy_0.80_0.90", high_idx.tolist()))
    for name, drop in scenarios:
        out = omit_features(X, st, months, drop)
        omit_rows.append({
            "analysis": name,
            "n_omitted": len(drop),
            "n_intermittent": out["n_intermittent"],
            "beta_both": out["beta_both"],
            "term_opportunity": out["term_opportunity"],
            "term_conditional": out["term_conditional"],
            "term_interaction": out["term_interaction"],
            "beta_a": out["beta_a"],
            "reversal": out["reversal"],
        })
    pd.DataFrame(omit_rows).to_csv(OUT / "feature_omission.csv", index=False)

    years = np.asarray(rec["years"])
    uniq = np.array(sorted(np.unique(years)))
    blocks = [np.where(years == y)[0] for y in uniq]
    boot_rows = []
    for picks in product(range(len(uniq)), repeat=len(uniq)):
        counts = np.bincount(picks, minlength=len(uniq))
        idx = np.concatenate([blocks[i] for i in picks])
        out = product_terms_from_X(X[idx], st, months[idx], drop_self_idx=idx)
        boot_rows.append({
            "year_counts": ",".join(str(int(c)) for c in counts),
            "n_distinct_years": int((counts > 0).sum()),
            "is_original_combo": bool(np.array_equal(counts, np.ones(len(uniq)))),
            "beta_both": out["beta_both"],
            "term_opportunity": out["term_opportunity"],
            "term_conditional": out["term_conditional"],
            "term_interaction": out["term_interaction"],
            "reversal": bool(
                out["beta_both"] < 0 and out["term_opportunity"] < 0 and out["term_conditional"] > 0
            ),
        })
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUT / "exact_product_bootstrap_draws.csv", index=False)
    summary = []
    for col in ("beta_both", "term_opportunity", "term_conditional", "term_interaction"):
        arr = boot[col].to_numpy(float)
        summary.append({
            "estimand": col,
            "min": float(arr.min()),
            "p025": float(np.quantile(arr, 0.025)),
            "median": float(np.median(arr)),
            "p975": float(np.quantile(arr, 0.975)),
            "max": float(arr.max()),
            "n_reversal": int(boot["reversal"].sum()),
            "n_draws": int(len(boot)),
        })
    pd.DataFrame(summary).to_csv(OUT / "exact_product_bootstrap_summary.csv", index=False)

    meta = pd.read_csv(ROOT / "data" / "source" / "Bedford_Basin" / "Metadata.csv")
    meta["Date"] = pd.to_datetime(meta["Date_Merge"])
    meta["Depth"] = pd.to_numeric(meta["Depth"], errors="coerce")
    surf = meta[meta["Depth"] <= 10].copy()
    surf["month"] = surf["Date"].dt.month
    depth = pd.crosstab(surf["month"], surf["Depth"])
    depth.to_csv(OUT / "bedford_surface_depth_by_month.csv")

    print("primary beta_a", primary_beta_a, "additive sum", additive_sum)
    print(band_df.to_string(index=False))
    print(pd.DataFrame(omit_rows).to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
