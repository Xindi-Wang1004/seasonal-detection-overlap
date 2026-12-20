#!/usr/bin/env python3
"""Figure 3. Intermittent one-sided, both-detected and total contributions versus seasonal distance."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from paths import FIGURES
from filtered_sites import load_filtered_sites
from load_communities import cell_pair_vectors, season_from_months
from ols import ols_beta1

LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait",
    "SPOTS": "SPOTS",
}
ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]


def bin_mean(d, y):
    levels = np.unique(np.round(d, 6))
    xs, ys = [], []
    for lv in levels:
        m = np.isclose(d, lv)
        xs.append(float(d[m].mean()))
        ys.append(float(y[m].mean()))
    return np.asarray(xs), np.asarray(ys)


def main():
    FIGURES.mkdir(exist_ok=True)
    sites = load_filtered_sites()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), sharex=True)
    for ax, site in zip(axes.ravel(), ORDER):
        pack = sites[site]
        cells, bc, iu = cell_pair_vectors(pack["X"], pack["st"])
        d = season_from_months(pack["months"])[iu]
        series = {
            "detection-state": (cells["D_intermittent_det"], "o", "#1f4e79", "-"),
            "both-detected": (cells["D_intermittent_both"], "s", "#c45c26", "--"),
            "intermittent total": (
                cells["D_intermittent_det"] + cells["D_intermittent_both"], "^", "#6e6e6e", "-"
            ),
        }
        slopes = []
        for label, (y, marker, color, ls) in series.items():
            xs, ys = bin_mean(d, y)
            ax.plot(xs, ys, marker=marker, color=color, ls=ls, lw=1.4, ms=5, label=label)
            slopes.append(ols_beta1(y, d))
        ax.set_title(LABELS[site])
        ax.text(
            0.03, 0.97,
            rf"$\beta_{{\mathrm{{det}}}}={slopes[0]:.4f}$" + "\n"
            rf"$\beta_{{\mathrm{{both}}}}={slopes[1]:.4f}$" + "\n"
            rf"$\beta_{{\mathrm{{total}}}}={slopes[2]:.4f}$",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.8", "pad": 2},
        )
    axes[1, 0].set_xlabel(r"Seasonal distance $d_{\mathrm{season}}$")
    axes[1, 1].set_xlabel(r"Seasonal distance $d_{\mathrm{season}}$")
    axes[0, 0].set_ylabel("Mean cell contribution")
    axes[1, 0].set_ylabel("Mean cell contribution")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Intermittent contributions vs seasonal distance")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"Fig3_seasonal_curves.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURES / f"Fig2_main_dseason_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote Figure 3")


if __name__ == "__main__":
    main()
