#!/usr/bin/env python3
"""Supplementary Figure S2. Earlier structural simulations of Δβ under S0–S2."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import FIGURES, ROOT


def main():
    FIGURES.mkdir(exist_ok=True)
    draws = pd.read_csv(ROOT / "results" / "planted_regimes" / "recovery_draws.csv")
    order = [
        ("S0_no_season", "S0 unstructured"),
        ("S1_seasonal_detection_window", "S1 seasonal window"),
        ("S2_seasonal_presence_shuffle_abund", "S2 presence only"),
    ]
    present = set(draws["scenario"].astype(str))
    aliases = {
        "S0_no_season": "S0_no_season",
        "S1_seasonal_detection_window": "S1_seasonal_detection_window",
        "S1_seasonal_window": "S1_seasonal_detection_window",
        "S2_seasonal_presence_shuffle_abund": "S2_seasonal_presence_shuffle_abund",
        "S2_presence_only": "S2_seasonal_presence_shuffle_abund",
    }
    draws = draws.copy()
    draws["scenario"] = draws["scenario"].map(lambda s: aliases.get(str(s), str(s)))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = np.arange(len(order))
    means, lo, hi, frac = [], [], [], []
    for key, _ in order:
        vals = draws.loc[draws.scenario == key, "delta_beta"].to_numpy()
        means.append(float(np.mean(vals)))
        lo.append(float(np.quantile(vals, 0.05)))
        hi.append(float(np.quantile(vals, 0.95)))
        frac.append(float(np.mean(vals > 0)))
    yerr = np.vstack([np.asarray(means) - np.asarray(lo), np.asarray(hi) - np.asarray(means)])
    ax.errorbar(xs, means, yerr=yerr, fmt="o", color="#1f4e79", ms=8, capsize=4)
    for x, f in zip(xs, frac):
        ax.text(x, hi[x] + 0.008, f"frac+={f:.2f}", ha="center", fontsize=9)
    ax.axhline(0.0, color="0.4", ls="--", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in order], rotation=15, ha="right")
    ax.set_ylabel(r"Simulated $\Delta\beta$ (mean, 5–95%)")
    ax.set_title("Structural simulations (80 replicates)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"FigS2_early_simulations.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIGURES / f"FigS_simulations.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote Figure S2", list(present))


if __name__ == "__main__":
    main()
