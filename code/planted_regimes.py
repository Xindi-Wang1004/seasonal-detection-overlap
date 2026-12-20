#!/usr/bin/env python3
"""Planted-regime recovery and classical partition comparisons:

1) Structural recovery of product terms under planted regimes (S0/S1/S2 + R_cond)
2) Baselga turnover–nestedness slopes on the same intermittent month pairs

Writes tables/figures under planted_regimes/ and manuscript figures/.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = ROOT
FIN = BASE / "results"
OUT = FIN / "planted_regimes"
FIG = FIGURES
OUT.mkdir(exist_ok=True)

from load_communities import load_all, prepare, season_from_months, occupancy_labels  # noqa: E402
from product_terms import both_parts_arrays, product_decomposition  # noqa: E402
from taxonomy import load_taxonomy  # noqa: E402
from organelle_filter import organelle_mask, filter_Xm  # noqa: E402

# Reuse generators from structural audit
from simulation_lib import (  # noqa: E402
    sim_S0, sim_S1, sim_S2, ols_beta, occupancy_labels as occ_lab,
    d_season_mat, row_normalize, CORE_MIN, INTER_MIN,
)

RNG = np.random.default_rng(20261119)
SITE_ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
SITE_LABEL = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait",
    "SPOTS": "SPOTS",
}
NREP = 80


def product_terms_on_matrix(X, months):
    st = occ_lab(X)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    if nI == 0 or not np.isfinite(a).any():
        return dict(
            n_inter=int(nI), delta_beta=np.nan, beta_det=np.nan, beta_both=np.nan,
            term_opportunity=np.nan, term_conditional=np.nan, term_interaction=np.nan,
        )
    S = d_season_mat(months)
    d = S[iu]
    # det / both slopes (same as audit)
    inter = np.where(st == "intermittent")[0]
    Xi = X[:, inter]
    det = np.zeros(len(iu[0]))
    both = np.zeros(len(iu[0]))
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        xi, xj = Xi[i], Xi[j]
        dp = 0.5 * np.abs(xi - xj)
        both[t] = dp[(xi > 0) & (xj > 0)].sum()
        det[t] = dp[(xi > 0) ^ (xj > 0)].sum()
    # Align β_det / β_both with product_decomposition: drop pairs with undefined a (p=0).
    m = np.isfinite(a)
    bdet = ols_beta(det[m], d[m]) if int(m.sum()) >= 3 else np.nan
    bboth = ols_beta(both[m], d[m]) if int(m.sum()) >= 3 else np.nan
    prod = product_decomposition(D, p, a, d, int(nI))
    return dict(
        n_inter=int(nI),
        delta_beta=(bdet - bboth) if np.isfinite(bdet) and np.isfinite(bboth) else np.nan,
        beta_det=bdet,
        beta_both=bboth,
        term_opportunity=float(prod["term_opportunity"]),
        term_conditional=float(prod["term_conditional"]),
        term_interaction=float(prod["term_interaction"]),
        beta_p=float(prod["beta_p"]),
        beta_a=float(prod["beta_a"]),
        frac_pairs_used=float(m.mean()),
        n_pairs_dropped=int((~m).sum()),
    )


def sim_R_cond(n=48, p=400, rng=None):
    """Plant conditional abundance divergence without seasonal presence windows.

    Presence is random (target occupancy ~0.55 → intermittent class), so
    co-detection opportunity has no planted seasonal trend. When present,
    abundances follow a strong seasonal peak so chord-distant co-detections
    diverge → positive conditional term.
    """
    rng = rng or RNG
    months = np.array([(i % 12) + 1 for i in range(n)])
    ang = 2 * np.pi * (months - 1) / 12.0
    Xraw = np.zeros((n, p))
    n_core = int(0.05 * p)
    n_inter = int(0.35 * p)
    Xraw[:, :n_core] = rng.exponential(1.0, size=(n, n_core))
    for j in range(n_core, n_core + n_inter):
        peak = rng.uniform(0, 2 * np.pi)
        for i in range(n):
            if rng.random() < 0.55:
                # strong seasonal abundance contrast when detected
                season = 0.2 + 4.0 * np.exp(2.0 * np.cos(ang[i] - peak))
                Xraw[i, j] = season * rng.exponential(1.0)
    for j in range(n_core + n_inter, p):
        for i in range(n):
            if rng.random() < 0.08:
                Xraw[i, j] = rng.exponential(1.0)
    return row_normalize(Xraw), months


def run_recovery(nrep=NREP):
    scenarios = {
        "S0_no_season": sim_S0,
        "S1_seasonal_detection_window": sim_S1,
        "S2_seasonal_presence_shuffle_abund": sim_S2,
        "R_cond_abundance_season_fixed_presence": sim_R_cond,
    }
    rows = []
    for name, fn in scenarios.items():
        print("recovery", name, flush=True)
        for r in range(nrep):
            rng = np.random.default_rng(int(RNG.integers(0, 1e9)))
            X, months = fn(rng=rng)
            met = product_terms_on_matrix(X, months)
            met["scenario"] = name
            met["rep"] = r
            rows.append(met)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "recovery_draws.csv", index=False)

    def frac_neg(s):
        return float((s < 0).mean())

    def frac_pos(s):
        return float((s > 0).mean())

    summary = (
        df.groupby("scenario")
        .agg(
            n=("delta_beta", "size"),
            mean_delta_beta=("delta_beta", "mean"),
            frac_delta_pos=("delta_beta", frac_pos),
            mean_opp=("term_opportunity", "mean"),
            frac_opp_neg=("term_opportunity", frac_neg),
            mean_cond=("term_conditional", "mean"),
            frac_cond_pos=("term_conditional", frac_pos),
            mean_int=("term_interaction", "mean"),
            mean_beta_det=("beta_det", "mean"),
            mean_beta_both=("beta_both", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "recovery_summary.csv", index=False)
    print(summary.to_string(index=False))
    return df, summary


def baselga_components(pa_i, pa_j):
    """Pairwise Baselga (2010) Sørensen-family and Jaccard-family partitions."""
    a = int(((pa_i == 1) & (pa_j == 1)).sum())
    b = int(((pa_i == 1) & (pa_j == 0)).sum())
    c = int(((pa_i == 0) & (pa_j == 1)).sum())
    # Sørensen family
    den_sor = 2 * a + b + c
    beta_sor = (b + c) / den_sor if den_sor > 0 else np.nan
    mn = min(b, c)
    den_sim = a + mn
    beta_sim = mn / den_sim if den_sim > 0 else np.nan
    beta_sne = beta_sor - beta_sim if np.isfinite(beta_sor) and np.isfinite(beta_sim) else np.nan
    # Jaccard family
    den_jac = a + b + c
    beta_jac = (b + c) / den_jac if den_jac > 0 else np.nan
    den_jtu = a + 2 * mn
    beta_jtu = (2 * mn) / den_jtu if den_jtu > 0 else np.nan
    beta_jne = beta_jac - beta_jtu if np.isfinite(beta_jac) and np.isfinite(beta_jtu) else np.nan
    return dict(
        a=a, b=b, c=c,
        beta_sor=beta_sor, beta_sim=beta_sim, beta_sne=beta_sne,
        beta_jac=beta_jac, beta_jtu=beta_jtu, beta_jne=beta_jne,
    )


def baselga_abund_bray(x, y):
    """Baselga (2013) Bray–Curtis balanced vs gradient, plus community-mass scale.

    Standard indices use the intermittent subvector totals as the Bray–Curtis
    denominator (even without re-normalising). To match the primary response
    D_inter = 0.5 Σ|x−y| on the same features (full-community relative
    abundances), convert pair-wise:
        w = (s_i + s_j)/2,  s = Σ intermittent abundances
        D_bal = w · β_BC.bal,  D_gra = w · β_BC.gra
    so D_bal + D_gra = D_inter on each pair.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    A = float(np.minimum(x, y).sum())
    B = float(np.clip(x - y, 0, None).sum())
    C = float(np.clip(y - x, 0, None).sum())
    den = 2 * A + B + C
    beta_bc = (B + C) / den if den > 0 else np.nan
    mn = min(B, C)
    den_bal = A + mn
    beta_bal = mn / den_bal if den_bal > 0 else np.nan
    beta_gra = beta_bc - beta_bal if np.isfinite(beta_bc) and np.isfinite(beta_bal) else np.nan
    # community contribution scale (primary D_inter)
    d_inter = 0.5 * float(np.abs(x - y).sum())
    s_i, s_j = float(x.sum()), float(y.sum())
    w = 0.5 * (s_i + s_j)
    d_bal = w * beta_bal if np.isfinite(beta_bal) else np.nan
    d_gra = w * beta_gra if np.isfinite(beta_gra) else np.nan
    return dict(
        A=A, B=B, C=C, s_i=s_i, s_j=s_j, w=w,
        beta_bc=beta_bc, beta_bc_bal=beta_bal, beta_bc_gra=beta_gra,
        d_inter=d_inter, d_bc_bal=d_bal, d_bc_gra=d_gra,
    )


def ols_beta1(y, x):
    m = np.isfinite(y) & np.isfinite(x)
    if m.sum() < 3:
        return np.nan
    A = np.column_stack([np.ones(m.sum()), x[m]])
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return float(coef[1])


def run_baselga_empirical():
    sites = load_all("F4")
    rows = []
    pair_rows = []
    for site, (Xm, env) in sites.items():
        tax = load_taxonomy(site)
        drop = set(tax.loc[organelle_mask(tax), "feature_id"].astype(str))
        Xm = filter_Xm(Xm, drop)
        X, st, months, years, dates, yms = prepare(Xm, env)
        inter = np.where(st == "intermittent")[0]
        PA = (X[:, inter] > 0).astype(int)
        n = X.shape[0]
        S = d_season_mat(months)
        # our product terms for side-by-side
        iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
        d_all = S[iu]
        prod = product_decomposition(D, p, a, d_all, int(nI))
        # det/both
        Xi = X[:, inter]
        det = np.zeros(len(iu[0]))
        both = np.zeros(len(iu[0]))
        for t, (i, j) in enumerate(zip(iu[0], iu[1])):
            xi, xj = Xi[i], Xi[j]
            dp = 0.5 * np.abs(xi - xj)
            both[t] = dp[(xi > 0) & (xj > 0)].sum()
            det[t] = dp[(xi > 0) ^ (xj > 0)].sum()
        bdet = ols_beta(det, d_all)
        bboth = ols_beta(both, d_all)

        comps = {k: [] for k in ["beta_sor", "beta_sim", "beta_sne", "beta_jac", "beta_jtu", "beta_jne"]}
        abund = {
            k: [] for k in [
                "beta_bc", "beta_bc_bal", "beta_bc_gra",
                "d_inter", "d_bc_bal", "d_bc_gra",
            ]
        }
        ds = []
        for i, j in combinations(range(n), 2):
            bc = baselga_components(PA[i], PA[j])
            ab = baselga_abund_bray(Xi[i], Xi[j])
            for k in comps:
                comps[k].append(bc[k])
            for k in abund:
                abund[k].append(ab[k])
            ds.append(S[i, j])
            pair_rows.append({"site": site, "i": i, "j": j, "d_season": S[i, j], **bc, **ab})
        ds = np.asarray(ds, float)
        # sanity: pair-wise D_bal+D_gra ≈ D_inter
        d_i = np.asarray(abund["d_inter"], float)
        d_b = np.asarray(abund["d_bc_bal"], float)
        d_g = np.asarray(abund["d_bc_gra"], float)
        recon_err = np.nanmax(np.abs(d_b + d_g - d_i))
        row = {
            "site": site,
            "n_months": n,
            "n_intermittent": int(len(inter)),
            "beta_det": bdet,
            "beta_both": bboth,
            "delta_beta": bdet - bboth,
            "beta_d_inter": bdet + bboth,  # primary intermittent total slope
            "term_opportunity": float(prod["term_opportunity"]),
            "term_conditional": float(prod["term_conditional"]),
            "term_interaction": float(prod["term_interaction"]),
            "beta_jaccard_ours": ols_beta1(np.asarray(comps["beta_jac"], float), ds),
            "max_abs_recon_err": float(recon_err),
        }
        for k, vals in comps.items():
            row[f"slope_{k}"] = ols_beta1(np.asarray(vals, float), ds)
        for k, vals in abund.items():
            row[f"slope_{k}"] = ols_beta1(np.asarray(vals, float), ds)
        rows.append(row)
        print(
            f"{site}: sim={row['slope_beta_sim']:.4f} sne={row['slope_beta_sne']:.4f} "
            f"D.bal={row['slope_d_bc_bal']:.4f} D.gra={row['slope_d_bc_gra']:.4f} "
            f"D.inter={row['slope_d_inter']:.4f} (primary {row['beta_d_inter']:.4f}) "
            f"recon_err={recon_err:.2e}",
            flush=True,
        )
    site_df = pd.DataFrame(rows)
    site_df.to_csv(OUT / "baselga_site_slopes.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT / "baselga_pair_values.csv", index=False)
    return site_df


def plot_recovery(df):
    order = [
        "S0_no_season",
        "S1_seasonal_detection_window",
        "S2_seasonal_presence_shuffle_abund",
        "R_cond_abundance_season_fixed_presence",
    ]
    short = {
        "S0_no_season": "S0\nno season",
        "S1_seasonal_detection_window": "S1\nseasonal window",
        "S2_seasonal_presence_shuffle_abund": "S2\nwindow + shuffle abund",
        "R_cond_abundance_season_fixed_presence": "R_cond\nrandom presence,\nabund season",
    }
    metrics = [
        ("term_opportunity", "Opportunity term"),
        ("term_conditional", "Conditional term"),
        ("delta_beta", r"$\Delta\beta$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharex=True)
    for ax, (col, title) in zip(axes, metrics):
        data = [df.loc[df.scenario == s, col].dropna().to_numpy() for s in order]
        bp = ax.boxplot(data, labels=[short[s] for s in order], patch_artist=True,
                        medianprops=dict(color="black", lw=1.2),
                        whiskerprops=dict(color="#444"),
                        capprops=dict(color="#444"),
                        boxprops=dict(facecolor="#d9e6f2", edgecolor="#444"),
                        flierprops=dict(marker="o", markersize=2, alpha=0.35))
        ax.axhline(0, color="k", lw=0.7)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_ylabel("Recovered slope contribution")
    fig.suptitle(
        "Structural recovery of product terms and $\\Delta\\beta$ under planted regimes",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig7_structural_recovery.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(FIG / f"Fig4_structural_recovery.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"Fig7_structural_recovery.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote Fig4/Fig7_structural_recovery")


def plot_baselga(site_df, dpi: int = 600):
    # Two panels only — product terms are main-text Figure 4; omit cross-refs in-figure.
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    x = np.arange(len(SITE_ORDER))
    w = 0.25

    def vals(col):
        return [float(site_df.loc[site_df.site == s, col].iloc[0]) for s in SITE_ORDER]

    ax = axes[0]
    ax.bar(x - w, vals("slope_beta_sim"), width=w, color="#1f4e79", label=r"turnover $\beta_{\mathrm{sim}}$")
    ax.bar(x, vals("slope_beta_sne"), width=w, color="#d08a2a", label=r"nestedness-resultant $\beta_{\mathrm{sne}}$")
    ax.bar(x + w, vals("slope_beta_jac"), width=w, color="#8a8f98", label=r"Jaccard $\beta_{\mathrm{jac}}$")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([SITE_LABEL[s] for s in SITE_ORDER], fontsize=8)
    ax.set_ylabel("OLS slope on seasonal distance")
    ax.set_title("A. Incidence (Baselga 2010)")
    # Keep legends below axes — in-panel corners overlap Fram/Bedford bars.
    ax.legend(
        fontsize=7, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, -0.20), ncol=1, handlelength=1.2,
    )

    ax = axes[1]
    ax.bar(x - w, vals("slope_d_bc_bal"), width=w, color="#1f4e79", label=r"balanced $D_{\mathrm{BC.bal}}$")
    ax.bar(x, vals("slope_d_bc_gra"), width=w, color="#d08a2a", label=r"gradient $D_{\mathrm{BC.gra}}$")
    ax.bar(x + w, vals("slope_d_inter"), width=w, color="#8a8f98", label=r"intermittent $D_{\mathrm{inter}}$")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([SITE_LABEL[s] for s in SITE_ORDER], fontsize=8)
    ax.set_title("B. Abundance BC on $D_{\\mathrm{inter}}$ scale")
    ax.legend(
        fontsize=7, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, -0.20), ncol=1, handlelength=1.2,
    )

    fig.suptitle("Classical partitions on intermittent pairs", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    for ext in ("png", "pdf"):
        kw = {"bbox_inches": "tight"}
        if ext == "png":
            kw["dpi"] = dpi
        fig.savefig(FIG / f"Fig8_baselga_complementarity.{ext}", **kw)
        fig.savefig(FIG / f"Fig6_classical_complementarity.{ext}", **kw)
        fig.savefig(OUT / f"Fig8_baselga_complementarity.{ext}", **kw)
    plt.close(fig)
    print("Wrote Fig6 classical complementarity (2 panels)")


def main():
    df, summary = run_recovery(NREP)
    plot_recovery(df)
    site_df = run_baselga_empirical()
    plot_baselga(site_df)
    # compact markdown-ready tables
    summary.to_csv(OUT / "Table_recovery_for_ms.csv", index=False)
    site_df.to_csv(OUT / "Table_baselga_for_ms.csv", index=False)
    print("Done →", OUT)


if __name__ == "__main__":
    main()
