#!/usr/bin/env python3
"""Supplementary Figure S5. Month-of-year detection calendars for top feature-level slopes."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import FIGURES, ROOT
from filtered_sites import load_filtered_sites
from taxonomy import load_taxonomy
from load_communities import cell_pair_vectors, season_from_months
from ols import ols_beta1

LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait",
    "SPOTS": "SPOTS",
}
ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]


def tax_label(row) -> str:
    for col in ("Genus", "Family", "Order", "Class", "Phylum"):
        val = row.get(col, np.nan)
        if pd.isna(val):
            continue
        text = str(val).strip()
        if text and text.lower() != "nan":
            return text.replace("_", " ")
    return "unclassified"


def main():
    FIGURES.mkdir(exist_ok=True)
    out = ROOT / "results" / "detection_calendars"
    out.mkdir(parents=True, exist_ok=True)
    sites = load_filtered_sites()
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.2))
    for ax, site in zip(axes.ravel(), ORDER):
        pack = sites[site]
        X, st, months = pack["X"], pack["st"], pack["months"]
        ids = pack["Xm"].index.astype(str).to_numpy()
        # prepare() drops features detected in fewer than two months; recover retained ids.
        raw = pack["Xm"].fillna(0.0).to_numpy(dtype=float).T
        keep = (raw > 0).sum(0) >= 2
        ids = ids[keep]
        inter = np.where(st == "intermittent")[0]
        _, _, iu = cell_pair_vectors(X, st)
        d = season_from_months(months)[iu]
        betas = []
        for j in inter:
            contrib = np.zeros(len(iu[0]))
            for t, (i, k) in enumerate(zip(iu[0], iu[1])):
                xi, xk = X[i, j], X[k, j]
                if (xi > 0) ^ (xk > 0):
                    contrib[t] = 0.5 * abs(xi - xk)
            betas.append(ols_beta1(contrib, d))
        betas = np.asarray(betas)
        order = np.argsort(-betas)[:20]
        tax = load_taxonomy(site).drop_duplicates("feature_id").set_index("feature_id")
        mat = np.zeros((20, 12))
        labels = []
        records = []
        for r, t in enumerate(order):
            j = inter[t]
            fid = str(ids[j])
            row = tax.loc[fid] if fid in tax.index else pd.Series(dtype=object)
            name = tax_label(row) if len(row) else "unclassified"
            labels.append(f"{r+1}. {name}")
            for m in range(1, 13):
                sel = months == m
                mat[r, m - 1] = float((X[sel, j] > 0).mean()) if sel.any() else np.nan
            records.append({"site": site, "rank": r + 1, "feature_id": fid, "label": name, "beta_det_k": float(betas[t])})
        pd.DataFrame(records).to_csv(out / f"top20_{site}.csv", index=False)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
        ax.set_yticks(range(20))
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_xticks(range(12))
        ax.set_xticklabels(range(1, 13), fontsize=7)
        ax.set_xlabel("Month")
        ax.set_title(rf"{LABELS[site]} — top20 by $\beta_{{\mathrm{{det}},k}}$", fontsize=10)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, label="Detection frequency")
    fig.suptitle("Seasonal detection of top positive seasonal-slope contributors (within-site; organelle-filtered)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"FigS5_detection_calendars.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote Figure S5")


if __name__ == "__main__":
    main()
