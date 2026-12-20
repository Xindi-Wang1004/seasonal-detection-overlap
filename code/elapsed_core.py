#!/usr/bin/env python3
"""Elapsed-time adjustment of Bedford Basin jointly detected and product-term slopes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from paths import ROOT
from filtered_sites import load_filtered_sites
from load_communities import cell_pair_vectors, season_from_months, elapsed_from_dates
from product_terms import both_parts_arrays
from ols import ols_beta1


def joint_and_resid(y, d, elapsed):
    y = np.asarray(y, float)
    d = np.asarray(d, float)
    elapsed = np.asarray(elapsed, float)
    season = ols_beta1(y, d)
    A = np.column_stack([np.ones(len(y)), d, elapsed])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    # residualise seasonal distance on elapsed days, then refit
    Ar = np.column_stack([np.ones(len(d)), elapsed])
    d_hat, *_ = np.linalg.lstsq(Ar, d, rcond=None)
    d_resid = d - Ar @ d_hat
    resid = ols_beta1(y, d_resid)
    return {
        "season_only": season,
        "season_partial": float(coef[1]),
        "elapsed_partial": float(coef[2]),
        "season_resid": resid,
    }


def main():
    pack = load_filtered_sites()["Bedford_Basin"]
    X, st, months = pack["X"], pack["st"], pack["months"]
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    elapsed = elapsed_from_dates(pack["dates"])[iu]
    _, nI, D, p, a, n_both = both_parts_arrays(X, st)
    m = np.isfinite(a)
    C = nI / 2.0
    # product terms on the p>0 pair set, matching the manuscript identity
    p_m, a_m, d_m, e_m = p[m], a[m], d[m], elapsed[m]
    p_bar, a_bar = float(p_m.mean()), float(a_m.mean())
    series = {
        "beta_both": D[m],
        "beta_p": p_m,
        "beta_a": a_m,
        "term_codetection": C * a_bar * p_m,
        "term_conditional": C * p_bar * a_m,
        "term_centred_product": C * (p_m - p_bar) * (a_m - a_bar),
        "beta_det": cells["D_intermittent_det"][m],
        "beta_both_cells": cells["D_intermittent_both"][m],
    }
    rows = []
    for name, y in series.items():
        fit = joint_and_resid(y, d_m, e_m)
        rows.append({
            "estimand": name,
            **fit,
            "abs_partial_minus_season": abs(fit["season_partial"] - fit["season_only"]),
            "abs_resid_minus_season": abs(fit["season_resid"] - fit["season_only"]),
            "sign_season": float(np.sign(fit["season_only"])),
            "sign_partial": float(np.sign(fit["season_partial"])),
            "sign_resid": float(np.sign(fit["season_resid"])),
            "sign_retained_partial": bool(np.sign(fit["season_partial"]) == np.sign(fit["season_only"])),
            "sign_retained_resid": bool(np.sign(fit["season_resid"]) == np.sign(fit["season_only"])),
        })
    out = ROOT / "results" / "elapsed_core"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "Bedford_elapsed_core_estimands.csv", index=False)
    meta = pd.DataFrame([{
        "nI": nI,
        "C": C,
        "mean_p": p_bar,
        "mean_a": a_bar,
        "corr_d_elapsed": float(np.corrcoef(d, elapsed)[0, 1]),
        "n_pairs": int(m.sum()),
    }])
    meta.to_csv(out / "Bedford_elapsed_core_meta.csv", index=False)
    print(pd.DataFrame(rows)[["estimand", "season_only", "season_partial", "season_resid"]].to_string(index=False))


if __name__ == "__main__":
    main()
