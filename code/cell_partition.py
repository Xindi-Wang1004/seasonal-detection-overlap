#!/usr/bin/env python3
"""Occupancy by detection cell matrix, incidence slopes, and pair-composition summaries."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ols import ols_beta1, COMP_KEYS, LABELS  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "cell_partition"
OUT.mkdir(exist_ok=True)
FIG = FIGURES

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, occupancy_labels, SHARE_FLOOR,
)


def prepare_min_months(Xm, env, min_months=2, core_min=0.90, inter_min=0.20):
    Xraw = Xm.fillna(0.0).to_numpy(dtype=float).T
    keep = (Xraw > 0).sum(0) >= min_months
    Xraw = Xraw[:, keep]
    s = Xraw.sum(1, keepdims=True)
    s[s == 0] = 1.0
    X = Xraw / s
    st = occupancy_labels(X, core_min=core_min, inter_min=inter_min)
    return X, st, env["month"].to_numpy(), env["year"].to_numpy(), keep.sum(), (~keep).sum() if min_months > 1 else 0


def pred_delta(y, x, x0=0.0, x1=2.0):
    A = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float((coef[0] + coef[1] * x1) - (coef[0] + coef[1] * x0)), float(coef[1])


def incidence_metrics(X, inter_idx, iu):
    """Jaccard and Sørensen on intermittent presence/absence for each pair."""
    Xi = (X[:, inter_idx] > 0).astype(float)
    n_pairs = len(iu[0])
    jac = np.zeros(n_pairs)
    sor = np.zeros(n_pairs)
    for a, (i, j) in enumerate(zip(iu[0], iu[1])):
        a1, a2 = Xi[i], Xi[j]
        both = float(((a1 > 0) & (a2 > 0)).sum())
        union = float(((a1 > 0) | (a2 > 0)).sum())
        only1 = float(((a1 > 0) & (a2 == 0)).sum())
        only2 = float(((a1 == 0) & (a2 > 0)).sum())
        jac[a] = 1.0 - (both / union if union > 0 else 1.0)  # dissimilarity
        # Sørensen dissimilarity = (b+c)/(2a+b+c)
        den = 2 * both + only1 + only2
        sor[a] = (only1 + only2) / den if den > 0 else 0.0
    return jac, sor


def onemonth_xor_mass(Xm, env):
    """Quantify BC mass from features present in exactly one month (dropped in primary)."""
    Xraw = Xm.fillna(0.0).to_numpy(dtype=float).T  # n × p
    occ_n = (Xraw > 0).sum(0)
    one = occ_n == 1
    kept = occ_n >= 2
    # L1 on all features including one-month for mass accounting on same months
    s = Xraw.sum(1, keepdims=True)
    s[s == 0] = 1.0
    Xall = Xraw / s
    n = Xall.shape[0]
    iu = np.triu_indices(n, 1)
    mass_one = 0.0
    mass_kept = 0.0
    mass_total = 0.0
    for i, j in zip(iu[0], iu[1]):
        dp = 0.5 * np.abs(Xall[i] - Xall[j])
        mass_total += float(dp.sum())
        mass_one += float(dp[one].sum())
        mass_kept += float(dp[kept].sum())
    return {
        "n_features_onemonth": int(one.sum()),
        "n_features_kept_ge2": int(kept.sum()),
        "frac_BC_mass_onemonth_if_kept": mass_one / mass_total if mass_total else np.nan,
        "frac_BC_mass_ge2": mass_kept / mass_total if mass_total else np.nan,
        # one-month features can only contribute as XOR (never both)
        "note": "one-month features contribute only as detection-state mass when retained",
    }


def cell_matrix_site(site, Xm, env):
    X, st, months, years, dates, yms = prepare(Xm, env)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    bc_pairs = bc
    delta_bc, beta_bc = pred_delta(bc_pairs, d)
    rows = []
    for k in COMP_KEYS:
        y = cells[k]
        share = float(y.sum() / bc_pairs.sum()) if bc_pairs.sum() else np.nan
        delta, beta = pred_delta(y, d)
        rows.append({
            "site": site,
            "cell": k,
            "label": LABELS[k],
            "mean_D": float(y.mean()),
            "share_M": share,
            "beta_season": beta,
            "delta_0to2": delta,
            "frac_of_BC_seasonal_delta": delta / delta_bc if delta_bc != 0 else np.nan,
            "eligible_Mge0.02": share >= SHARE_FLOOR,
            "n_pairs": len(d),
            "n_months": X.shape[0],
            "n_years": int(len(np.unique(years))),
            "beta_BC_total": beta_bc,
            "delta_BC_0to2": delta_bc,
        })
    # leaders
    elig = [r for r in rows if r["eligible_Mge0.02"]]
    cM = max(elig, key=lambda r: r["share_M"])["label"] if elig else None
    cS = max(elig, key=lambda r: r["beta_season"])["label"] if elig else None
    for r in rows:
        r["c_M"] = cM
        r["c_S"] = cS
        r["c_M_equals_c_S"] = cM == cS
    return pd.DataFrame(rows), X, st, months, years, cells, bc, iu, d


def dseason_pair_counts(site, months, years, d):
    levels = np.array([0.0, 0.517638, 1.0, 1.414214, 1.732051, 1.931852, 2.0])
    idx = np.abs(d[:, None] - levels[None, :]).argmin(1)
    # also classify same-year / cross-year
    # need pair indices — rebuild
    n = len(months)
    iu = np.triu_indices(n, 1)
    same_year = years[iu[0]] == years[iu[1]]
    same_moy = months[iu[0]] == months[iu[1]]
    rows = []
    for i, lev in enumerate(levels):
        m = idx == i
        rows.append({
            "site": site,
            "d_season": lev,
            "n_pairs": int(m.sum()),
            "n_same_year": int((m & same_year).sum()),
            "n_cross_year": int((m & ~same_year).sum()),
            "n_cross_year_same_moy": int((m & ~same_year & same_moy).sum()),
        })
    return pd.DataFrame(rows)


def plot_cell_matrix(mat):
    sites = list(dict.fromkeys(mat.site))
    cells = COMP_KEYS
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    # share heatmap-like grouped bars is crowded; use faceted scatter size vs slope
    ax = axes[0]
    for si, site in enumerate(sites):
        g = mat[mat.site == site]
        ax.scatter(g.share_M, g.beta_season, s=40, label=site, alpha=0.85)
        for _, r in g.iterrows():
            if r["eligible_Mge0.02"]:
                ax.annotate(str(r["label"]).replace("×", "x"), (r["share_M"], r["beta_season"]), fontsize=6, alpha=0.7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Contribution share M")
    ax.set_ylabel(r"Seasonal slope $\beta$")
    ax.set_title("A. Size vs seasonal slope (all cells)")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    width = 0.18
    x = np.arange(len(cells))
    for si, site in enumerate(sites):
        g = mat[mat.site == site].set_index("cell")
        vals = [g.loc[k, "frac_of_BC_seasonal_delta"] for k in cells]
        ax.bar(x + (si - 1.5) * width, vals, width=width, label=site)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[k] for k in cells], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Fraction of predicted 0→2 BC change")
    ax.set_title("B. Cell contribution to community seasonal change")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "Fig_cell_matrix.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "FigS_cell_matrix.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "FigS_cell_matrix.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    sites = load_all("F4")
    mats = []
    inc_rows = []
    sens_rows = []
    one_rows = []
    pair_rows = []

    for site, (Xm, env) in sites.items():
        print("site", site, flush=True)
        mat, X, st, months, years, cells, bc, iu, d = cell_matrix_site(site, Xm, env)
        mats.append(mat)
        pair_rows.append(dseason_pair_counts(site, months, years, d))

        inter = np.where(st == "intermittent")[0]
        jac, sor = incidence_metrics(X, inter, iu)
        # also abundance conditional a already elsewhere; report slopes
        b_jac = ols_beta1(jac, d)
        b_sor = ols_beta1(sor, d)
        b_det = float(mat.loc[mat.cell == "D_intermittent_det", "beta_season"].iloc[0])
        b_both = float(mat.loc[mat.cell == "D_intermittent_both", "beta_season"].iloc[0])
        # conditional abundance slope from product file if needed — recompute quick mean |diff| among both
        Xi = X[:, inter]
        a = np.full(len(iu[0]), np.nan)
        for t, (i, j) in enumerate(zip(iu[0], iu[1])):
            both = (Xi[i] > 0) & (Xi[j] > 0)
            if both.any():
                a[t] = float(np.abs(Xi[i][both] - Xi[j][both]).mean())
        m = np.isfinite(a)
        b_a = ols_beta1(a[m], d[m]) if m.sum() > 3 else np.nan
        inc_rows.append({
            "site": site,
            "beta_jaccard_dissim_inter": b_jac,
            "beta_sorensen_dissim_inter": b_sor,
            "beta_inter_det_mass": b_det,
            "beta_inter_both_mass": b_both,
            "beta_conditional_a": b_a,
            "n_intermittent": int(len(inter)),
            "n_years": int(len(np.unique(years))),
            "n_pairs": int(len(d)),
        })

        # min-months sensitivity
        for mm in (1, 2):
            X2, st2, months2, years2, nkeep, ndrop = prepare_min_months(Xm, env, min_months=mm)
            cells2, bc2, iu2 = cell_pair_vectors(X2, st2)
            d2 = season_from_months(months2)[iu2]
            bdet = ols_beta1(cells2["D_intermittent_det"], d2)
            bboth = ols_beta1(cells2["D_intermittent_both"], d2)
            sens_rows.append({
                "site": site,
                "min_months": mm,
                "n_features": X2.shape[1],
                "n_intermittent": int((st2 == "intermittent").sum()),
                "beta_det": bdet,
                "beta_both": bboth,
                "delta_beta": bdet - bboth,
            })

        one = onemonth_xor_mass(Xm, env)
        one["site"] = site
        one_rows.append(one)

    mat = pd.concat(mats, ignore_index=True)
    mat.to_csv(OUT / "cell_matrix_full.csv", index=False)
    # compact primary table
    pivot_cols = ["share_M", "beta_season", "delta_0to2", "frac_of_BC_seasonal_delta"]
    wide = []
    for site in mat.site.unique():
        g = mat[mat.site == site]
        rec = {"site": site, "c_M": g.c_M.iloc[0], "c_S": g.c_S.iloc[0],
               "delta_BC_0to2": g.delta_BC_0to2.iloc[0],
               "inter_det_frac_of_BC_delta": float(g.loc[g.cell == "D_intermittent_det", "frac_of_BC_seasonal_delta"].iloc[0]),
               "inter_both_frac_of_BC_delta": float(g.loc[g.cell == "D_intermittent_both", "frac_of_BC_seasonal_delta"].iloc[0]),
               "inter_det_share": float(g.loc[g.cell == "D_intermittent_det", "share_M"].iloc[0]),
               }
        wide.append(rec)
    pd.DataFrame(wide).to_csv(OUT / "intermittent_in_community_context.csv", index=False)
    pd.DataFrame(inc_rows).to_csv(OUT / "incidence_vs_abundance_slopes.csv", index=False)
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(OUT / "min_months_sensitivity.csv", index=False)
    pd.DataFrame(one_rows).to_csv(OUT / "onemonth_feature_mass.csv", index=False)
    pd.concat(pair_rows, ignore_index=True).to_csv(OUT / "pairs_by_dseason.csv", index=False)
    plot_cell_matrix(mat)

    print("\n=== intermittent in community context ===")
    print(pd.DataFrame(wide).to_string(index=False))
    print("\n=== incidence ===")
    print(pd.DataFrame(inc_rows).to_string(index=False))
    print("\n=== min months ===")
    print(sens.to_string(index=False))
    print("\n=== one-month mass ===")
    print(pd.DataFrame(one_rows).to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
