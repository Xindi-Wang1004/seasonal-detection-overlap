#!/usr/bin/env python3
"""Narrow Bedford Basin depth check: monthly series rebuilt within 1, 5 and 10 m.

Primary pooled estimates are unchanged. Each depth is collapsed to year-month
means, organelle-filtered with the primary regex, and analysed with the same
occupancy and product-term pipeline. Occupancy is recomputed on each depth series.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap_tables import filter_Xm, organelle_hits
from load_communities import _month_collapse, prepare, season_from_months
from paths import DATA, ROOT, TABLES
from product_terms import both_parts_arrays, product_decomposition
from taxonomy import load_taxonomy

OUT = ROOT / "results" / "bedford_depth"
OUT.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def analyse(Xm, env, drop_ids):
    Xm_f = filter_Xm(Xm, drop_ids)
    X, st, months, years, dates, yms = prepare(Xm_f, env)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    d = season_from_months(months)[iu]
    prod = product_decomposition(D, p, a, d, nI)
    reversal = (
        prod["beta_D"] < 0
        and prod["term_opportunity"] < 0
        and prod["term_conditional"] > 0
    )
    return {
        "n_months": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_intermittent": int(nI),
        "n_pairs": int(len(iu[0])),
        "n_pairs_p_positive": int(np.isfinite(a).sum()),
        "beta_p": prod["beta_p"],
        "beta_a": prod["beta_a"],
        "beta_both": prod["beta_D"],
        "co_detection": prod["term_opportunity"],
        "conditional": prod["term_conditional"],
        "centred_product": prod["term_interaction"],
        "reversal": reversal,
    }


def main() -> None:
    src = DATA / "Bedford_Basin"
    asv = pd.read_csv(src / "ASV_table.csv", index_col=0)
    meta = pd.read_csv(src / "Metadata.csv")
    meta["Depth"] = pd.to_numeric(meta["Depth"], errors="coerce")
    tax = load_taxonomy("Bedford_Basin")
    drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))

    rows = []
    pooled_meta = meta[meta["Depth"] <= 10].copy()
    Xm, env = _month_collapse(asv, pooled_meta, "SampleID", "Date_Merge")
    pooled = analyse(Xm, env, drop_ids)
    pooled.update({"series": "pooled_1_5_10m", "depth_m": "1+5+10", "n_samples": int(len(pooled_meta))})
    rows.append(pooled)

    for depth in (1, 5, 10):
        sub = meta[meta["Depth"] == depth].copy()
        Xm, env = _month_collapse(asv, sub, "SampleID", "Date_Merge")
        rec = analyse(Xm, env, drop_ids)
        rec.update({"series": f"{depth}m", "depth_m": str(depth), "n_samples": int(len(sub))})
        rows.append(rec)

    df = pd.DataFrame(rows)[
        [
            "series",
            "depth_m",
            "n_samples",
            "n_months",
            "n_features",
            "n_intermittent",
            "n_pairs",
            "n_pairs_p_positive",
            "beta_p",
            "beta_a",
            "beta_both",
            "co_detection",
            "conditional",
            "centred_product",
            "reversal",
        ]
    ]
    df.to_csv(OUT / "bedford_depth_strata.csv", index=False)
    df.to_csv(TABLES / "TableS20_Bedford_depth_strata.csv", index=False)
    print(df.to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
