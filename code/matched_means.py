#!/usr/bin/env python3
"""Matched-summary simulation: similar net β_both, different product-term structure.

Three generative regimes on 48×400 matrices (same pipeline as empirical product terms):

- M_weak: unstructured intermittent presence/abundance → near-zero β_both with weak terms
- M_offset: seasonal detection windows + seasonal abundance peaks when present
  → negative opportunity offset by positive conditional; β_both near zero
- M_opp: same seasonal detection-window design (independent detection draws),
  abundances exchangeable when present → negative opportunity, weak conditional; β_both negative

The contrast of interest is M_weak vs M_offset (similar near-zero β_both;
decomposition distinguishes uniformly weak terms from offsetting terms).
M_opp shows an opportunity-led negative net slope without requiring positive conditional.

Writes under matched_means/ and a SI-ready figure.
"""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = ROOT
FIN = BASE / "results"
OUT = FIN / "matched_means"
FIG = FIGURES
OUT.mkdir(exist_ok=True)

from simulation_lib import (  # noqa: E402
    ols_beta,
    occupancy_labels as occ_lab,
    d_season_mat,
    row_normalize,
)
from product_terms import both_parts_arrays, product_decomposition  # noqa: E402
from planted_regimes import baselga_components  # noqa: E402

SEED = 20261203
NREP = 100
N_MONTHS = 48
N_FEAT = 400


def _core_low_fill(Xraw, rng, n_core, n_inter, p):
    Xraw[:, :n_core] = rng.exponential(1.0, size=(Xraw.shape[0], n_core))
    for j in range(n_core + n_inter, p):
        for i in range(Xraw.shape[0]):
            if rng.random() < 0.08:
                Xraw[i, j] = rng.exponential(1.0)


def sim_M_weak(n=N_MONTHS, p=N_FEAT, rng=None):
    """Unstructured intermittent presence; no planted seasonal p or a."""
    rng = rng or np.random.default_rng()
    months = np.array([(i % 12) + 1 for i in range(n)])
    Xraw = np.zeros((n, p))
    n_core = int(0.05 * p)
    n_inter = int(0.35 * p)
    _core_low_fill(Xraw, rng, n_core, n_inter, p)
    for j in range(n_core, n_core + n_inter):
        for i in range(n):
            if rng.random() < 0.55:
                Xraw[i, j] = rng.exponential(1.0)
    return row_normalize(Xraw), months


def sim_M_opp(n=N_MONTHS, p=N_FEAT, window=3, win_p=0.70, out_p=0.25, rng=None):
    """Seasonal detection windows; window-dependent abundance scales, no seasonal peaks."""
    rng = rng or np.random.default_rng()
    months = np.array([(i % 12) + 1 for i in range(n)])
    Xraw = np.zeros((n, p))
    n_core = int(0.05 * p)
    n_inter = int(0.35 * p)
    _core_low_fill(Xraw, rng, n_core, n_inter, p)
    for j in range(n_core, n_core + n_inter):
        start = int(rng.integers(1, 13))
        win = {(start - 1 + k) % 12 + 1 for k in range(window)}
        for i, m in enumerate(months):
            if m in win and rng.random() < win_p:
                Xraw[i, j] = rng.exponential(1.0)
            elif m not in win and rng.random() < out_p:
                Xraw[i, j] = rng.exponential(0.5)
    return row_normalize(Xraw), months


def sim_M_offset(
    n=N_MONTHS,
    p=N_FEAT,
    window=3,
    win_p=0.70,
    out_p=0.25,
    amp=6.0,
    k_cos=2.0,
    rng=None,
):
    """Seasonal windows + seasonal abundance peaks when present → opp↓ offset by cond↑.

    Detection-window design matches M_opp (same win_p/out_p/window); detection draws are
    independent across regimes. Abundance peaks are tuned so mean β_both stays near zero
    while opportunity stays negative and conditional positive.
    """
    rng = rng or np.random.default_rng()
    months = np.array([(i % 12) + 1 for i in range(n)])
    ang = 2 * np.pi * (months - 1) / 12.0
    Xraw = np.zeros((n, p))
    n_core = int(0.05 * p)
    n_inter = int(0.35 * p)
    _core_low_fill(Xraw, rng, n_core, n_inter, p)
    for j in range(n_core, n_core + n_inter):
        start = int(rng.integers(1, 13))
        win = {(start - 1 + k) % 12 + 1 for k in range(window)}
        peak = rng.uniform(0, 2 * np.pi)
        for i, m in enumerate(months):
            in_win = m in win and rng.random() < win_p
            out_win = m not in win and rng.random() < out_p
            if in_win or out_win:
                season = 0.3 + amp * np.exp(k_cos * np.cos(ang[i] - peak))
                scale = 1.0 if in_win else 0.5
                Xraw[i, j] = scale * season * rng.exponential(1.0)
    return row_normalize(Xraw), months


def metrics(X, months):
    st = occ_lab(X)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    if nI == 0 or not np.isfinite(a).any():
        return None
    S = d_season_mat(months)
    d = S[iu]
    inter = np.where(st == "intermittent")[0]
    Xi = X[:, inter]
    det = np.zeros(len(iu[0]))
    both = np.zeros(len(iu[0]))
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        xi, xj = Xi[i], Xi[j]
        dp = 0.5 * np.abs(xi - xj)
        both[t] = dp[(xi > 0) & (xj > 0)].sum()
        det[t] = dp[(xi > 0) ^ (xj > 0)].sum()
    # community-wide BC on all features
    n = X.shape[0]
    bc = np.zeros(len(iu[0]))
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        bc[t] = 0.5 * np.abs(X[i] - X[j]).sum()
    prod = product_decomposition(D, p, a, d, int(nI))
    # Product identity uses pairs with finite a (n_both>0). Report β_both on that
    # same retained set so term_opportunity+conditional+interaction = β_both exactly.
    m = np.isfinite(a)
    PA = (Xi > 0).astype(int)
    sims = np.zeros(len(iu[0]))
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        sims[t] = baselga_components(PA[i], PA[j])["beta_sim"]
    b_both = float(ols_beta(both[m], d[m])) if int(m.sum()) >= 3 else np.nan
    b_det = float(ols_beta(det[m], d[m])) if int(m.sum()) >= 3 else np.nan
    return dict(
        n_inter=int(nI),
        beta_BC=float(ols_beta(bc, d)),
        beta_det=b_det,
        beta_both=b_both,
        delta_beta=(b_det - b_both) if np.isfinite(b_det) and np.isfinite(b_both) else np.nan,
        term_opportunity=float(prod["term_opportunity"]),
        term_conditional=float(prod["term_conditional"]),
        term_interaction=float(prod["term_interaction"]),
        beta_p=float(prod["beta_p"]),
        beta_a=float(prod["beta_a"]),
        beta_sim=float(ols_beta(sims, d)) if np.isfinite(sims).all() else np.nan,
        frac_pairs_used=float(m.mean()),
        n_pairs_dropped=int((~m).sum()),
    )


def run_all(nrep=NREP, seed=SEED):
    master = np.random.default_rng(seed)
    scenarios = {
        "M_weak": sim_M_weak,
        "M_offset": sim_M_offset,
        "M_opp": sim_M_opp,
    }
    rows = []
    for name, fn in scenarios.items():
        print("running", name, flush=True)
        for r in range(nrep):
            rng = np.random.default_rng(int(master.integers(0, 1e9)))
            X, months = fn(rng=rng)
            met = metrics(X, months)
            if met is None:
                continue
            met["scenario"] = name
            met["rep"] = r
            rows.append(met)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "matched_summary_draws.csv", index=False)

    def q05(s):
        return float(s.quantile(0.05))

    def q95(s):
        return float(s.quantile(0.95))

    summary = (
        df.groupby("scenario")
        .agg(
            n=("beta_both", "size"),
            mean_beta_BC=("beta_BC", "mean"),
            mean_beta_both=("beta_both", "mean"),
            q05_beta_both=("beta_both", q05),
            q95_beta_both=("beta_both", q95),
            mean_opp=("term_opportunity", "mean"),
            frac_opp_neg=("term_opportunity", lambda s: float((s < 0).mean())),
            mean_cond=("term_conditional", "mean"),
            frac_cond_pos=("term_conditional", lambda s: float((s > 0).mean())),
            mean_int=("term_interaction", "mean"),
            mean_beta_sim=("beta_sim", "mean"),
            mean_delta_beta=("delta_beta", "mean"),
        )
        .reset_index()
    )
    # order
    order = ["M_weak", "M_offset", "M_opp"]
    summary["scenario"] = pd.Categorical(summary["scenario"], order, ordered=True)
    summary = summary.sort_values("scenario")
    summary.to_csv(OUT / "matched_summary_table.csv", index=False)
    print(summary.to_string(index=False))

    # overlap diagnostic: |mean β_both| and IQR overlap between M_weak and M_offset
    w = df[df.scenario == "M_weak"]["beta_both"]
    o = df[df.scenario == "M_offset"]["beta_both"]
    # fraction of M_offset draws inside M_weak 5–95% interval
    lo, hi = w.quantile(0.05), w.quantile(0.95)
    overlap = float(((o >= lo) & (o <= hi)).mean())
    diag = pd.DataFrame(
        [
            {
                "contrast": "M_offset vs M_weak β_both",
                "mean_weak": float(w.mean()),
                "mean_offset": float(o.mean()),
                "abs_diff_means": float(abs(o.mean() - w.mean())),
                "frac_offset_in_weak_q05q95": overlap,
                "frac_weak_opp_neg": float((df.loc[df.scenario == "M_weak", "term_opportunity"] < 0).mean()),
                "frac_offset_opp_neg": float((df.loc[df.scenario == "M_offset", "term_opportunity"] < 0).mean()),
                "frac_weak_cond_pos": float((df.loc[df.scenario == "M_weak", "term_conditional"] > 0).mean()),
                "frac_offset_cond_pos": float((df.loc[df.scenario == "M_offset", "term_conditional"] > 0).mean()),
            }
        ]
    )
    diag.to_csv(OUT / "matched_summary_contrast.csv", index=False)
    print(diag.to_string(index=False))
    return df, summary, diag


def plot_fig(df):
    order = ["M_weak", "M_offset", "M_opp"]
    labels = {
        "M_weak": "M_weak\n(unstructured)",
        "M_offset": "M_offset\n(window + abund.)",
        "M_opp": "M_opp\n(window only)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), sharey=False)
    quantities = [
        ("beta_both", r"$\beta_{\mathrm{both}}$"),
        ("term_opportunity", "opportunity"),
        ("term_conditional", "conditional"),
    ]
    colors = {"M_weak": "#4C78A8", "M_offset": "#F58518", "M_opp": "#54A24B"}
    for ax, (col, title) in zip(axes, quantities):
        data = [df.loc[df.scenario == s, col].to_numpy() for s in order]
        bp = ax.boxplot(
            data,
            labels=[labels[s] for s in order],
            patch_artist=True,
            widths=0.55,
            showfliers=False,
        )
        for patch, s in zip(bp["boxes"], order):
            patch.set_facecolor(colors[s])
            patch.set_alpha(0.75)
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_ylabel("OLS slope on seasonal distance", fontsize=9)
    fig.suptitle(
        "Matched near-zero net slopes can hide different product-term structure",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig_matched_summary.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"FigS_matched_summary.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote figure", OUT / "Fig_matched_summary.png")


def main():
    df, summary, diag = run_all()
    plot_fig(df)


if __name__ == "__main__":
    main()
