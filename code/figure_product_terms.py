#!/usr/bin/env python3
"""Editorial polish of Figure 4: same estimands, clearer visual reading."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter

BASE = ROOT
OUT = BASE / "results" / "product_figure"
FIG = FIGURES
OUT.mkdir(parents=True, exist_ok=True)


from load_communities import prepare, season_from_months  # noqa: E402
from product_terms import both_parts_arrays  # noqa: E402
from ols import ols_beta1  # noqa: E402
from sampling_checks import load_filtered_sites, bedford_lag_means  # noqa: E402

ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford\nBasin",
    "Fram_Strait": "Fram Strait\nF4",
    "SPOTS": "SPOTS",
}
MONTH_SEP = {
    0.0: "0",
    0.517638: "1",
    1.0: "2",
    1.414214: "3",
    1.732051: "4",
    1.931852: "5",
    2.0: "6",
}


def month_labels(xt):
    labs = []
    for v in xt:
        key = min(MONTH_SEP.keys(), key=lambda k: abs(k - float(v)))
        labs.append(MONTH_SEP[key] if abs(key - float(v)) < 1e-3 else "")
    return labs


def main():
    filtered = load_filtered_sites()
    lag_df, *_ = bedford_lag_means(filtered)
    Xm, env = filtered["Bedford_Basin"]
    X, st, months, years, dates, yms = prepare(Xm, env)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    d = season_from_months(months)[iu]
    m = np.isfinite(a)
    slopes = {
        "p": ols_beta1(p, d),
        "a": ols_beta1(a[m], d[m]),
        "D": ols_beta1(D[m], d[m]),
    }

    boot = pd.read_csv(
        BASE / "results/equal_depth/product_term_bootstrap.csv"
    ).set_index("site")

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
    panels = [
        (
            axes[0, 0],
            "mean_p",
            p,
            np.ones(len(d), bool),
            r"Co-detected fraction $p$",
            r"$\beta_p$",
            slopes["p"],
            "#1f4e79",
            "A   Detection overlap declines",
            "{:.4f}",
        ),
        (
            axes[0, 1],
            "mean_a",
            a,
            m,
            r"Conditional mean $|\Delta x|$ ($a$)",
            r"$\beta_a$",
            slopes["a"],
            "#c45c26",
            "B   Conditional abundance differences increase",
            "{:.2e}",
        ),
        (
            axes[1, 0],
            "mean_Dboth",
            D,
            m,
            r"Jointly detected contribution $D_{\mathrm{both}}$",
            r"$\beta_{\mathrm{both}}$",
            slopes["D"],
            "#2a9d8f",
            "C   Jointly detected contribution declines",
            "{:.4f}",
        ),
    ]
    xt = lag_df.d_season.to_numpy()
    labs = month_labels(xt)
    for ax, col, yraw, mm, ylab, slab, b, color, title, fmt in panels:
        ax.plot(lag_df.d_season, lag_df[col], "o", color=color, ms=5.5, zorder=3)
        A = np.column_stack([np.ones(mm.sum()), d[mm]])
        coef, *_ = np.linalg.lstsq(A, yraw[mm], rcond=None)
        xx = np.linspace(0, 2, 80)
        ax.plot(xx, coef[0] + coef[1] * xx, "-", color=color, lw=1.7, alpha=0.95)
        ax.set_xticks(xt)
        ax.set_xticklabels(labs)
        ax.set_xlabel(r"Seasonal chord distance $d_{\mathrm{season}}$  (tick labels: month separation)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="medium")
        ax.text(
            0.98,
            0.95,
            f"{slab} = {fmt.format(b)}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="0.82", alpha=0.95),
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 1].yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    axes[0, 1].ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))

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
    ax.axvspan(0.55, 1.45, color="#f4f1ea", zorder=0)
    ax.bar(
        x - w,
        opp,
        w,
        color="#4C78A8",
        label="Co-detection",
        yerr=np.vstack([np.array(opp) - elo, ehi - np.array(opp)]),
        capsize=2,
        zorder=2,
    )
    ax.bar(
        x,
        cond,
        w,
        color="#F58518",
        label="Conditional",
        yerr=np.vstack([np.array(cond) - clo, chi - np.array(cond)]),
        capsize=2,
        zorder=2,
    )
    ax.bar(
        x + w,
        inter,
        w,
        color="#54A24B",
        label="Centred product",
        yerr=np.vstack([np.array(inter) - ilo, ihi - np.array(inter)]),
        capsize=2,
        zorder=2,
    )
    ax.axhline(0, color="k", lw=0.7, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in ORDER])
    ax.set_ylabel("Slope contribution")
    ax.set_title("D   Four-site product-term contributions", loc="left", fontweight="medium")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Declining detection overlap can conceal increasing relative-abundance differences",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig4_bedford_pa_Dboth.{ext}", dpi=600, bbox_inches="tight")
        fig.savefig(FIG / f"Fig4_bedford_pa_Dboth.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Fig4 editorial OK", slopes)


if __name__ == "__main__":
    main()
