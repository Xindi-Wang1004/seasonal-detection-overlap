#!/usr/bin/env python3
"""Supplementary Figure S1. Month-of-year label permutation on organelle-filtered matrices."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import FIGURES, ROOT
from filtered_sites import load_filtered_sites
from load_communities import cell_pair_vectors, season_from_months, metrics_from_cells

B = 999
RNG = np.random.default_rng(20261112)
LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait",
    "SPOTS": "SPOTS",
}
ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]


def main():
    FIGURES.mkdir(exist_ok=True)
    out = ROOT / "results" / "month_label_null"
    out.mkdir(parents=True, exist_ok=True)
    sites = load_filtered_sites()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4))
    rows = []
    for ax, site in zip(axes.ravel(), ORDER):
        pack = sites[site]
        cells, bc, iu = cell_pair_vectors(pack["X"], pack["st"])
        months = pack["months"]
        obs = metrics_from_cells(cells, bc, season_from_months(months)[iu])["delta_beta"]
        nulls = []
        for _ in range(B):
            mb = RNG.permutation(months)
            nulls.append(metrics_from_cells(cells, bc, season_from_months(mb)[iu])["delta_beta"])
        nulls = np.asarray(nulls)
        np.save(out / f"{site}_draws.npy", nulls)
        rows.append({
            "site": site,
            "obs_delta_beta": float(obs),
            "null_mean": float(nulls.mean()),
            "null_lo": float(np.quantile(nulls, 0.025)),
            "null_hi": float(np.quantile(nulls, 0.975)),
            "B": B,
        })
        ax.hist(nulls, bins=30, density=True, color="#9ecae1", edgecolor="white")
        ax.axvline(0.0, color="0.3", ls="--", lw=0.8)
        ax.axvline(obs, color="#2ca02c", lw=2.0, label=f"obs={obs:.3f}")
        ax.set_title(LABELS[site])
        ax.set_xlabel(r"Null $\Delta\beta$ (N1)")
        ax.legend(frameon=False, fontsize=8)
        print(site, obs, flush=True)
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    fig.suptitle("Calendar month-label randomization (N1)\nPreserved: composition order & occupancy classes; destroyed: calendar coupling")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"FigS1_month_label_null.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURES / f"FigS_null_N1.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "month_label_null_summary.csv", index=False)
    print("wrote Figure S1")


if __name__ == "__main__":
    main()
