#!/usr/bin/env python3
"""Redraw Figure 4 slope annotations and Figure 5 matched-mean summaries."""
from __future__ import annotations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = ROOT
OUT = BASE / "results" / "bedford_identity"
FIG = FIGURES

from load_communities import prepare, season_from_months  # noqa: E402
from product_terms import both_parts_arrays  # noqa: E402
from ols import ols_beta1  # noqa: E402
from sampling_checks import load_filtered_sites, bedford_lag_means  # noqa: E402

ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
LABELS = {"L4": "L4", "Bedford_Basin": "Bedford Basin", "Fram_Strait": "Fram Strait F4", "SPOTS": "SPOTS"}
# month separation labels under chord positions
MONTH_SEP = {0.0: "0", 0.517638: "1", 1.0: "2", 1.414214: "3", 1.732051: "4", 1.931852: "5", 2.0: "6"}


def fig4():
    filtered = load_filtered_sites()
    lag_df, *_ = bedford_lag_means(filtered)
    Xm, env = filtered["Bedford_Basin"]
    X, st, months, years, dates, yms = prepare(Xm, env)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    d = season_from_months(months)[iu]
    m = np.isfinite(a)
    bp = ols_beta1(p, d)
    ba = ols_beta1(a[m], d[m])
    bD = ols_beta1(D[m], d[m])
    slopes = {"p": bp, "a": ba, "D": bD}

    boot = pd.read_csv(BASE / "results/equal_depth/product_term_bootstrap.csv").set_index("site")
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.4))
    panels = [
        (axes[0, 0], "mean_p", p, np.ones(len(d), bool), r"Co-detected fraction $p$", r"$\beta_p$", slopes["p"], "#1f4e79", "A"),
        (axes[0, 1], "mean_a", a, m, r"Conditional mean $|\Delta x|$ ($a$)", r"$\beta_a$", slopes["a"], "#c45c26", "B"),
        (axes[1, 0], "mean_Dboth", D, m, r"$D_{\mathrm{both}}$", r"$\beta_{\mathrm{both}}$", slopes["D"], "#2a9d8f", "C"),
    ]
    for ax, col, yraw, mm, ylab, slab, b, color, letter in panels:
        ax.plot(lag_df.d_season, lag_df[col], "o", color=color, ms=5, zorder=3)
        A = np.column_stack([np.ones(mm.sum()), d[mm]])
        coef, *_ = np.linalg.lstsq(A, yraw[mm], rcond=None)
        xx = np.linspace(0, 2, 80)
        ax.plot(xx, coef[0] + coef[1] * xx, "-", color=color, lw=1.5, alpha=0.9)
        ax.set_xlabel(r"$d_{\mathrm{season}}$")
        ax.set_ylabel(ylab)
        ax.set_title(f"{letter}  Bedford Basin")
        # secondary tick labels: circular month separation
        xt = lag_df.d_season.to_numpy()
        ax.set_xticks(xt)
        ax.set_xticklabels([MONTH_SEP.get(round(float(v), 6), "") or MONTH_SEP.get(float(v), "") for v in xt], fontsize=7)
        # try exact match
        labs = []
        for v in xt:
            key = min(MONTH_SEP.keys(), key=lambda k: abs(k - float(v)))
            labs.append(MONTH_SEP[key] if abs(key - float(v)) < 1e-3 else "")
        ax.set_xticklabels(labs, fontsize=7)
        ax.text(0.98, 0.95, f"{slab} = {b:.3g}", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.8", alpha=0.9))
        if letter == "A":
            ax.set_xlabel(r"$d_{\mathrm{season}}$ (labels: month separation)")

    ax = axes[1, 1]
    x = np.arange(len(ORDER))
    w = 0.25
    opp = [boot.loc[s, "obs_term_opportunity"] for s in ORDER]
    cond = [boot.loc[s, "obs_term_conditional"] for s in ORDER]
    inter = [boot.loc[s, "obs_term_interaction"] for s in ORDER]
    elo = np.array([boot.loc[s, "term_opportunity_boot_lo"] for s in ORDER])
    ehi = np.array([boot.loc[s, "term_opportunity_boot_hi"] for s in ORDER])
    clo = np.array([boot.loc[s, "term_conditional_boot_lo"] for s in ORDER])
    chi = np.array([boot.loc[s, "term_conditional_boot_hi"] for s in ORDER])
    ilo = np.array([boot.loc[s, "term_interaction_boot_lo"] for s in ORDER])
    ihi = np.array([boot.loc[s, "term_interaction_boot_hi"] for s in ORDER])
    ax.bar(x - w, opp, w, color="#4C78A8", label="co-detection contrib.",
           yerr=np.vstack([np.array(opp) - elo, ehi - np.array(opp)]), capsize=2)
    ax.bar(x, cond, w, color="#F58518", label="conditional contrib.",
           yerr=np.vstack([np.array(cond) - clo, chi - np.array(cond)]), capsize=2)
    ax.bar(x + w, inter, w, color="#54A24B", label="centred-product contrib.",
           yerr=np.vstack([np.array(inter) - ilo, ihi - np.array(inter)]), capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in ORDER], rotation=20, ha="right")
    ax.set_ylabel("Slope contribution")
    ax.set_title("D  Product terms")
    ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Declining detection overlap can conceal increasing conditional abundance differences", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig4_bedford_pa_Dboth.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"Fig4_bedford_pa_Dboth.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Fig4 OK", slopes)


def fig5():
    draws = BASE / "results/matched_means/matched_summary_draws.csv"
    df = pd.read_csv(draws)
    order = ["M_weak", "M_offset", "M_opp"]
    labels = {"M_weak": "M_weak\n(unstructured)", "M_offset": "M_offset\n(window+abund.)", "M_opp": "M_opp\n(window only)"}
    colors = {"M_weak": "#4C78A8", "M_offset": "#F58518", "M_opp": "#54A24B"}
    metrics = [
        ("beta_both", r"Net $\beta_{\mathrm{both}}$"),
        ("term_opportunity", "Co-detection contrib."),
        ("term_conditional", "Conditional contrib."),
        ("term_interaction", "Centred-product"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.8, 3.8), sharey=False)
    for ax, (col, title) in zip(axes, metrics):
        data = [df.loc[df.scenario == s, col].dropna().to_numpy() for s in order]
        bp = ax.boxplot(data, tick_labels=[labels[s] for s in order], patch_artist=True, widths=0.55)
        for patch, s in zip(bp["boxes"], order):
            patch.set_facecolor(colors[s])
            patch.set_alpha(0.75)
        means = [float(np.mean(v)) for v in data]
        ax.scatter(np.arange(1, 4), means, marker="D", s=28, color="k", zorder=5, label="mean" if ax is axes[0] else None)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Similar mean net slopes can arise from weak or opposing component associations", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig5_matched_summary.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"Fig5_matched_summary.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Fig5 OK")


if __name__ == "__main__":
    fig4()
    fig5()
