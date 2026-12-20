#!/usr/bin/env python3
"""Minimal completion package analytics:
- occupancy-class closure (feature/abundance/BC shares)
- product decomposition of D_both (opportunity vs conditional vs interaction)
- relative change of p_both / a_both across d_season
- top intermittent contributors to D_det
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ols import ols_beta1, COMP_KEYS  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "product_terms"
FIG = FIGURES
OUT.mkdir(exist_ok=True)

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, occupancy_labels,
)

LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait F4",
    "SPOTS": "SPOTS",
}
DSEASON_LEVELS = np.array([0.0, 0.517638, 1.0, 1.414214, 1.732051, 1.931852, 2.0])


def chord_dseason(months):
    return season_from_months(months)


def occupancy_closure(X, st, cells, bc):
    n, p = X.shape
    rows = []
    total_abund = float(X.sum())
    total_bc = float(bc.sum())
    for g in ("core", "intermittent", "low"):
        ix = np.where(st == g)[0]
        abund = float(X[:, ix].sum()) if len(ix) else 0.0
        bc_g = float(cells[f"D_{g}_both"].sum() + cells[f"D_{g}_det"].sum())
        rows.append({
            "occupancy_class": g,
            "n_features": int(len(ix)),
            "frac_features": len(ix) / p if p else np.nan,
            "frac_abundance_mass": abund / total_abund if total_abund else np.nan,
            "frac_BC_contribution": bc_g / total_bc if total_bc else np.nan,
            "BC_both_share": float(cells[f"D_{g}_both"].sum()) / total_bc if total_bc else np.nan,
            "BC_det_share": float(cells[f"D_{g}_det"].sum()) / total_bc if total_bc else np.nan,
        })
    # eligible cells M_c>=0.02 among 6 cells
    shares = {k: float(cells[k].sum() / total_bc) if total_bc else np.nan for k in COMP_KEYS}
    eligible = [k for k, v in shares.items() if v >= 0.02]
    return rows, shares, eligible


def both_parts_arrays(X, st):
    inter = np.where(st == "intermittent")[0]
    nI = len(inter)
    n = X.shape[0]
    iu = np.triu_indices(n, 1)
    n_pairs = len(iu[0])
    D = np.zeros(n_pairs)
    p = np.zeros(n_pairs)
    a = np.full(n_pairs, np.nan)
    n_both = np.zeros(n_pairs, dtype=int)
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        xi, xj = X[i, inter], X[j, inter]
        both = (xi > 0) & (xj > 0)
        nb = int(both.sum())
        n_both[t] = nb
        p[t] = nb / nI if nI else 0.0
        if nb > 0:
            diffs = np.abs(xi[both] - xj[both])
            a[t] = float(diffs.mean())
            D[t] = 0.5 * diffs.sum()
    return iu, nI, D, p, a, n_both


def product_decomposition(D, p, a, d, nI):
    """On pairs with n_both>0 (a finite): D = C * p * a, C=nI/2.
    β_D = C [ ā β_p + p̄ β_a + β_{(p-p̄)(a-ā)} ] under same OLS design.
    """
    m = np.isfinite(a)
    C = nI / 2.0
    pp, aa, dd, DD = p[m], a[m], d[m], D[m]
    pbar, abar = float(pp.mean()), float(aa.mean())
    resid = (pp - pbar) * (aa - abar)
    bp = ols_beta1(pp, dd)
    ba = ols_beta1(aa, dd)
    br = ols_beta1(resid, dd)
    bD = ols_beta1(DD, dd)
    term_opp = C * abar * bp
    term_cond = C * pbar * ba
    term_int = C * br
    recon = term_opp + term_cond + term_int
    # relative change from d=0 to d=2 using linear fit predictions
    # pred(y)=alpha+beta*d; report (pred2-pred0)/pred0 if pred0>0
    def rel_change(y, x):
        A = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        y0, y2 = float(coef[0]), float(coef[0] + 2 * coef[1])
        rel = (y2 - y0) / y0 if y0 != 0 else np.nan
        return y0, y2, rel, float(coef[1])

    p0, p2, prel, _ = rel_change(pp, dd)
    a0, a2, arel, _ = rel_change(aa, dd)
    return {
        "n_pairs_used": int(m.sum()),
        "frac_pairs_used": float(m.mean()),
        "pbar": pbar,
        "abar": abar,
        "beta_D": bD,
        "beta_p": bp,
        "beta_a": ba,
        "beta_interaction": br,
        "term_opportunity": term_opp,
        "term_conditional": term_cond,
        "term_interaction": term_int,
        "recon_sum": recon,
        "recon_minus_beta_D": recon - bD,
        "p_pred_d0": p0,
        "p_pred_d2": p2,
        "p_rel_change_0to2": prel,
        "a_pred_d0": a0,
        "a_pred_d2": a2,
        "a_rel_change_0to2": arel,
    }


def predicted_contribution_span(cells, d):
    """Predicted change from d=0 to d=2 for det, both, inter total, and full BC."""
    out = {}
    for name, y in [
        ("det", cells["D_intermittent_det"]),
        ("both", cells["D_intermittent_both"]),
        ("inter_total", cells["D_intermittent_det"] + cells["D_intermittent_both"]),
        ("full_BC", sum(cells[k] for k in COMP_KEYS)),
    ]:
        A = np.column_stack([np.ones(len(d)), d])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        y0, y2 = float(coef[0]), float(coef[0] + 2 * coef[1])
        out[f"{name}_d0"] = y0
        out[f"{name}_d2"] = y2
        out[f"{name}_delta_0to2"] = y2 - y0
        out[f"{name}_beta"] = float(coef[1])
    # attenuation: how much less inter_total rises vs det alone
    out["attenuation_abs"] = out["det_delta_0to2"] - out["inter_total_delta_0to2"]
    out["attenuation_vs_det"] = (
        out["attenuation_abs"] / out["det_delta_0to2"] if out["det_delta_0to2"] != 0 else np.nan
    )
    return out


def top_det_contributors(X, st, months, top_n=30):
    """Feature-wise sum of XOR half-diffs across pairs; also month presence profile."""
    inter = np.where(st == "intermittent")[0]
    n = X.shape[0]
    iu = np.triu_indices(n, 1)
    # contribution of each intermittent feature to D_det
    contrib = np.zeros(len(inter))
    for i, j in zip(iu[0], iu[1]):
        xi, xj = X[i, inter], X[j, inter]
        xor = (xi > 0) ^ (xj > 0)
        contrib += 0.5 * np.abs(xi - xj) * xor
    order = np.argsort(-contrib)
    # month detection frequency for top features
    rows = []
    total = float(contrib.sum()) if contrib.sum() else np.nan
    cum = 0.0
    for rank, idx in enumerate(order[:top_n], start=1):
        feat_col = inter[idx]
        present_by_month = {}
        for m in range(1, 13):
            sel = months == m
            if sel.any():
                present_by_month[m] = float((X[sel, feat_col] > 0).mean())
            else:
                present_by_month[m] = np.nan
        cum += contrib[idx]
        row = {
            "rank": rank,
            "feature_index": int(feat_col),
            "det_contrib": float(contrib[idx]),
            "frac_of_inter_det": float(contrib[idx] / total) if total else np.nan,
            "cum_frac": float(cum / total) if total else np.nan,
            "occupancy": float((X[:, feat_col] > 0).mean()),
        }
        for m, v in present_by_month.items():
            row[f"month_{m:02d}_detect_freq"] = v
        rows.append(row)
    return pd.DataFrame(rows), float(contrib[order[:10]].sum() / total) if total else np.nan


def plot_opportunity_main(prod_df, bins_path=None):
    """Main-figure style: p and a vs d_season + decomposition bars."""
    # reuse both_parts bin means if available
    bins = pd.read_csv(bins_path or (BASE / "results" / "product_terms" / "both_parts_bin_means.csv"))
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    fig = plt.figure(figsize=(10.2, 7.2))
    # top 2x2: p and a
    for i, site in enumerate(sites):
        ax = fig.add_subplot(3, 2, i + 1)
        ax2 = ax.twinx()
        d_p = bins[(bins.site == site) & (bins.quantity == "p_both")].sort_values("d_season")
        d_a = bins[(bins.site == site) & (bins.quantity == "a_both")].sort_values("d_season")
        ax.plot(d_p.d_season, d_p["mean"], "o-", color="#1f4e79", ms=4, lw=1.4, label=r"$p_{\mathrm{both}}$")
        ax2.plot(d_a.d_season, d_a["mean"], "s--", color="#c45c26", ms=4, lw=1.4, label=r"$a_{\mathrm{both}}$")
        r = prod_df[prod_df.site == site].iloc[0]
        ax.set_title(LABELS[site], fontsize=10)
        ax.text(
            0.02, 0.98,
            f"Δp/p≈{r.p_rel_change_0to2:.2f}\nΔa/a≈{r.a_rel_change_0to2:.2f}",
            transform=ax.transAxes, va="top", fontsize=7.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ddd", alpha=0.9),
        )
        ax.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)
        if i in (0, 1):
            ax.set_xticklabels([])
        if i == 0:
            ax.legend(loc="lower left", fontsize=7, frameon=False)
        ax.set_xlim(-0.05, 2.08)
    # bottom: decomposition terms
    ax = fig.add_subplot(3, 1, 3)
    x = np.arange(len(sites))
    w = 0.25
    t1 = [prod_df[prod_df.site == s].iloc[0].term_opportunity for s in sites]
    t2 = [prod_df[prod_df.site == s].iloc[0].term_conditional for s in sites]
    t3 = [prod_df[prod_df.site == s].iloc[0].term_interaction for s in sites]
    ax.bar(x - w, t1, w, color="#1f4e79", label=r"opportunity $C\bar{a}\beta_p$")
    ax.bar(x, t2, w, color="#c45c26", label=r"conditional $C\bar{p}\beta_a$")
    ax.bar(x + w, t3, w, color="#6b6b6b", label="interaction")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in sites])
    ax.set_ylabel(r"Contribution to $\beta_{D_{\mathrm{both}}}$")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(r"Linear product-term diagnosis for $D_{\mathrm{both}}=C\,p\,a$ (pairs with co-detection)")
    fig.suptitle("Co-detection opportunity underlies both-detected seasonal associations", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig4_main_opportunity.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"Fig4_main_opportunity.{ext}", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    sites = load_all("F4")
    closure_rows = []
    eligible_rows = []
    prod_rows = []
    span_rows = []
    top10_share = []

    for site, (Xm, env) in sites.items():
        print("site", site, flush=True)
        X, st, months, years, dates, yms = prepare(Xm, env)
        cells, bc, iu = cell_pair_vectors(X, st)
        d = chord_dseason(months)[iu]
        crow, shares, eligible = occupancy_closure(X, st, cells, bc)
        for r in crow:
            r["site"] = site
            closure_rows.append(r)
        for k, v in shares.items():
            eligible_rows.append({
                "site": site, "cell": k, "share_M": v,
                "eligible_Mge0.02": v >= 0.02,
            })
        iu2, nI, D, p, a, n_both = both_parts_arrays(X, st)
        prod = product_decomposition(D, p, a, d, nI)
        prod["site"] = site
        prod["nI"] = nI
        prod_rows.append(prod)
        span = predicted_contribution_span(cells, d)
        span["site"] = site
        # scale relative to mean full BC
        span["mean_full_BC"] = float(sum(cells[k] for k in COMP_KEYS).mean())
        span["det_delta_over_meanBC"] = span["det_delta_0to2"] / span["mean_full_BC"]
        span["inter_delta_over_meanBC"] = span["inter_total_delta_0to2"] / span["mean_full_BC"]
        span_rows.append(span)
        topdf, share10 = top_det_contributors(X, st, months, top_n=30)
        topdf.insert(0, "site", site)
        topdf.to_csv(OUT / f"top_det_contributors_{site}.csv", index=False)
        top10_share.append({"site": site, "top10_frac_of_inter_det": share10})
        print("  product recon err", prod["recon_minus_beta_D"],
              "p_rel", prod["p_rel_change_0to2"], "a_rel", prod["a_rel_change_0to2"],
              "terms", prod["term_opportunity"], prod["term_conditional"], prod["term_interaction"],
              flush=True)

    closure = pd.DataFrame(closure_rows)
    closure.to_csv(OUT / "occupancy_closure.csv", index=False)
    pd.DataFrame(eligible_rows).to_csv(OUT / "cell_shares_eligibility.csv", index=False)
    prod_df = pd.DataFrame(prod_rows)
    prod_df.to_csv(OUT / "product_decomposition.csv", index=False)
    span_df = pd.DataFrame(span_rows)
    span_df.to_csv(OUT / "predicted_span_0to2.csv", index=False)
    pd.DataFrame(top10_share).to_csv(OUT / "top10_det_concentration.csv", index=False)

    bins_path = BASE / "results" / "product_terms" / "both_parts_bin_means.csv"
    if bins_path.exists():
        plot_opportunity_main(prod_df)
    print(closure.to_string(index=False))
    print(prod_df[["site", "beta_D", "term_opportunity", "term_conditional", "term_interaction",
                   "p_rel_change_0to2", "a_rel_change_0to2", "recon_minus_beta_D"]].to_string(index=False))
    print(span_df[["site", "det_delta_0to2", "both_delta_0to2", "inter_total_delta_0to2",
                   "attenuation_vs_det", "det_delta_over_meanBC"]].to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
