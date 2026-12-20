#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bedford Basin occupancy-bound sensitivity surface (point estimates; organelle-filtered)."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = ROOT
OUT = BASE / "results" / "occupancy_surface"
FIG = FIGURES
SI = TABLES
OUT.mkdir(parents=True, exist_ok=True)


from load_communities import prepare, season_from_months  # noqa
from taxonomy import load_taxonomy  # noqa
from bootstrap_tables import organelle_hits, filter_Xm  # noqa
from load_communities import load_all  # noqa
from equal_depth import product_terms_from_X  # noqa
from product_terms import both_parts_arrays  # noqa
from ols import ols_beta1  # noqa

L_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
U_GRID = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]


def main():
    Xm, env = load_all("F4")["Bedford_Basin"]
    tax = load_taxonomy("Bedford_Basin")
    drop = set(organelle_hits(tax)["feature_id"].astype(str))
    Xm = filter_Xm(Xm, drop)
    env = env.reset_index(drop=True)

    rows = []
    for L in L_GRID:
        for U in U_GRID:
            if not (L < U):
                continue
            X, st, months, years, dates, yms = prepare(Xm, env, core_min=U, inter_min=L)
            nI = int((st == "intermittent").sum())
            if nI < 20:
                rows.append({
                    "L": L, "U": U, "n_intermittent": nI, "n_core": int((st == "core").sum()),
                    "n_pairs_p_gt0": np.nan, "frac_p_eq0": np.nan,
                    "beta_both": np.nan, "term_codetection": np.nan, "term_conditional": np.nan,
                    "term_centred_product": np.nan, "beta_p": np.nan, "beta_a": np.nan,
                    "sign_reversal": False, "valid": False,
                })
                continue
            pack = product_terms_from_X(X, st, months)
            iu, nI2, D, p, a, n_both = both_parts_arrays(X, st)
            d = season_from_months(months)[iu]
            m = np.isfinite(a) & (p > 0)
            rows.append({
                "L": L, "U": U,
                "n_intermittent": nI,
                "n_core": int((st == "core").sum()),
                "n_pairs_p_gt0": int(m.sum()),
                "frac_p_eq0": float((p <= 0).mean()),
                "beta_both": pack["beta_both"],
                "term_codetection": pack["term_opportunity"],
                "term_conditional": pack["term_conditional"],
                "term_centred_product": pack["term_interaction"],
                "beta_p": ols_beta1(p[m], d[m]) if m.sum() > 5 else np.nan,
                "beta_a": ols_beta1(a[m], d[m]) if m.sum() > 5 else np.nan,
                "sign_reversal": bool(
                    pack["beta_both"] < 0
                    and pack["term_opportunity"] < 0
                    and pack["term_conditional"] > 0
                ),
                "valid": True,
            })
            print(f"L={L:.2f} U={U:.2f} nI={nI} rev={rows[-1]['sign_reversal']} cond={rows[-1]['term_conditional']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "Bedford_occupancy_surface.csv", index=False)
    df.to_csv(SI / "TableS16_Bedford_occupancy_surface.csv", index=False)

    # heatmaps
    metrics = [
        ("beta_both", r"$\beta_{\mathrm{both}}$", "RdBu_r", True),
        ("term_codetection", r"Co-detection contrib.", "RdBu_r", True),
        ("term_conditional", r"Conditional contrib.", "RdBu_r", True),
        ("term_centred_product", r"Centred-product contrib.", "RdBu_r", True),
        ("sign_reversal", "Reversal indicator", "Greens", False),
        ("n_intermittent", r"$|I|$", "viridis", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0))
    for ax, (col, title, cmap, diverging) in zip(axes.ravel(), metrics):
        mat = np.full((len(L_GRID), len(U_GRID)), np.nan)
        for i, L in enumerate(L_GRID):
            for j, U in enumerate(U_GRID):
                hit = df[(df.L == L) & (df.U == U)]
                if len(hit) == 0:
                    continue
                val = hit.iloc[0][col]
                mat[i, j] = float(val) if pd.notna(val) else np.nan
        if diverging:
            vmax = np.nanmax(np.abs(mat))
            if not np.isfinite(vmax) or vmax == 0:
                vmax = 1.0
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
        elif col == "sign_reversal":
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1)
        else:
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
        # mark primary (0.20, 0.90)
        try:
            i0 = L_GRID.index(0.20)
            j0 = U_GRID.index(0.90)
            ax.scatter([j0], [i0], s=80, facecolors="none", edgecolors="k", linewidths=1.5)
        except ValueError:
            pass
        ax.set_xticks(range(len(U_GRID)))
        ax.set_xticklabels([f"{u:.2f}" for u in U_GRID], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(L_GRID)))
        ax.set_yticklabels([f"{v:.2f}" for v in L_GRID], fontsize=7)
        ax.set_xlabel(r"Upper bound $U$ (core $\geq U$)")
        ax.set_ylabel(r"Lower bound $L$")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Bedford Basin: sensitivity of jointly detected slopes to intermittent occupancy bounds", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"FigS17_occupancy_surface.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"FigS17_occupancy_surface.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # summary
    valid = df[df.valid]
    summ = {
        "n_grid": int(len(df)),
        "n_valid": int(len(valid)),
        "n_reversal": int(valid.sign_reversal.sum()),
        "frac_reversal_valid": float(valid.sign_reversal.mean()) if len(valid) else np.nan,
        "primary_reversal": bool(df[(df.L == 0.20) & (df.U == 0.90)].sign_reversal.iloc[0]),
        "n_reversal_U_ge_0.85": int(valid[(valid.U >= 0.85) & valid.sign_reversal].shape[0]),
        "n_reversal_U_le_0.80": int(valid[(valid.U <= 0.80) & valid.sign_reversal].shape[0]),
    }
    pd.DataFrame([summ]).to_csv(OUT / "Bedford_occupancy_surface_summary.csv", index=False)
    print(summ)
    print("DONE", OUT)


if __name__ == "__main__":
    main()
