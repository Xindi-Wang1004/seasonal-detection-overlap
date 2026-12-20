#!/usr/bin/env python3
"""Top-contributor summaries and elapsed-time adjustment of seasonal slopes."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ols import ols_beta1  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "elapsed_time"
OUT.mkdir(exist_ok=True)
FIG = FIGURES
PRE = BASE / "results" / "feature_ranking"

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, elapsed_from_dates,
)
from filtered_sites import load_filtered_sites  # noqa: E402
from taxonomy import load_taxonomy  # noqa: E402
from bootstrap_tables import organelle_hits, filter_Xm  # noqa: E402

RNG = np.random.default_rng(20261112)


def circular_mean_resultant(months_present, weights=None):
    """months 1..12; return R in [0,1] (concentration) and mean month angle."""
    m = np.asarray(months_present, float)
    if len(m) == 0:
        return np.nan, np.nan
    ang = 2 * np.pi * (m - 1.0) / 12.0
    w = np.ones(len(m)) if weights is None else np.asarray(weights, float)
    C = np.sum(w * np.cos(ang))
    S = np.sum(w * np.sin(ang))
    R = np.sqrt(C * C + S * S) / np.sum(w)
    mu = (np.arctan2(S, C) % (2 * np.pi)) * 12 / (2 * np.pi) + 1  # month-like
    return float(R), float(mu)


def window_summary_from_top(df_top, topn=20):
    """Per feature: peak months from m01..m12 detection frequency; site-level taxonomy tallies."""
    month_cols = [f"m{i:02d}" for i in range(1, 13)]
    g = df_top[df_top["rank"] <= topn].copy()
    rows = []
    for _, r in g.iterrows():
        freqs = np.array([float(r[c]) if c in r and pd.notna(r[c]) else 0.0 for c in month_cols])
        present_months = np.where(freqs > 0)[0] + 1
        # weight by detection frequency across calendar months
        R, mu = circular_mean_resultant(np.arange(1, 13), weights=freqs)
        # simple season label by mean month
        if np.isnan(mu):
            season = "NA"
        elif mu >= 3 and mu < 6:
            season = "spring-biased"
        elif mu >= 6 and mu < 9:
            season = "summer-biased"
        elif mu >= 9 and mu < 12:
            season = "autumn-biased"
        else:
            season = "winter-biased"
        rows.append({
            "site": r["site"],
            "rank": int(r["rank"]),
            "feature_id": r["feature_id"],
            "beta_det_k": float(r.get("beta_det_k", np.nan)),
            "Phylum": r.get("Phylum", np.nan),
            "Class": r.get("Class", np.nan),
            "Order": r.get("Order", np.nan),
            "Family": r.get("Family", np.nan),
            "Genus": r.get("Genus", np.nan),
            "n_months_with_detection": int((freqs > 0).sum()),
            "R_circular": R,
            "mean_month": mu,
            "season_bias": season,
            "peak_month": int(np.argmax(freqs) + 1) if freqs.sum() > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def null_R_same_occupancy(n_det_months, B=999):
    """Null: same number of detected calendar months, random placement -> distribution of R."""
    if n_det_months < 1:
        return np.array([np.nan])
    vals = []
    months = np.arange(1, 13)
    for _ in range(B):
        pick = RNG.choice(months, size=n_det_months, replace=False)
        R, _ = circular_mean_resultant(pick)
        vals.append(R)
    return np.asarray(vals)


def taxonomy_rollup(feat_df):
    rows = []
    for site, g in feat_df.groupby("site"):
        for level in ["Phylum", "Class", "Family", "Genus"]:
            vc = g[level].fillna("Unassigned").astype(str).value_counts()
            for name, cnt in vc.head(8).items():
                rows.append({
                    "site": site, "level": level, "taxon": name, "n_top20": int(cnt),
                    "frac_top20": float(cnt / len(g)),
                })
    return pd.DataFrame(rows)


def elapsed_season_models(site, Xm, env):
    X, st, months, years, dates, yms = prepare(Xm, env)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    e = elapsed_from_dates(dates)[iu]
    out = {"site": site, "n_pairs": len(d), "corr_d_elapsed": float(np.corrcoef(d, e)[0, 1])}
    for name, y in [
        ("det", cells["D_intermittent_det"]),
        ("both", cells["D_intermittent_both"]),
        ("BC", bc),
    ]:
        # season only
        b_s = ols_beta1(y, d)
        b_e = ols_beta1(y, e)
        # both predictors
        A = np.column_stack([np.ones(len(y)), d, e])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        # residualize d on e then regress y
        A_e = np.column_stack([np.ones(len(e)), e])
        c_de, *_ = np.linalg.lstsq(A_e, d, rcond=None)
        d_res = d - (c_de[0] + c_de[1] * e)
        b_s_given_e = ols_beta1(y, d_res)
        out[f"beta_{name}_season_only"] = b_s
        out[f"beta_{name}_elapsed_only"] = b_e
        out[f"beta_{name}_season_partial"] = float(coef[1])
        out[f"beta_{name}_elapsed_partial"] = float(coef[2])
        out[f"beta_{name}_season_resid_on_elapsed"] = b_s_given_e
    out["delta_beta_season_only"] = out["beta_det_season_only"] - out["beta_both_season_only"]
    out["delta_beta_partial"] = out["beta_det_season_partial"] - out["beta_both_season_partial"]
    out["delta_beta_resid"] = out["beta_det_season_resid_on_elapsed"] - out["beta_both_season_resid_on_elapsed"]
    return out


def plot_taxonomy_bars(roll):
    sites = list(dict.fromkeys(roll.site))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=False)
    for ax, site in zip(axes.ravel(), sites):
        g = roll[(roll.site == site) & (roll.level == "Class")].sort_values("n_top20", ascending=True)
        ax.barh(g.taxon.astype(str), g.n_top20, color="#4C78A8")
        ax.set_title(site.replace("_", " "), fontsize=10)
        ax.set_xlabel("Count in top-20 β contributors")
    fig.suptitle("Class composition of top-20 positive seasonal-slope contributors", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "Fig_top20_class_bars.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "FigS_top20_class_bars.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "FigS_top20_class_bars.pdf", bbox_inches="tight")
    plt.close(fig)


def attach_month_frequencies(site, df):
    sites = load_all("F4")
    Xm, env = sites[site]
    tax = load_taxonomy(site)
    drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
    Xm = filter_Xm(Xm, drop_ids)
    months = env["month"].to_numpy()
    out = df.copy()
    for m in range(1, 13):
        out[f"m{m:02d}"] = np.nan
    for i, fid in enumerate(out["feature_id"].astype(str)):
        if fid not in Xm.index:
            continue
        series = Xm.loc[fid].to_numpy(dtype=float)
        for m in range(1, 13):
            sel = months == m
            out.iat[i, out.columns.get_loc(f"m{m:02d}")] = float((series[sel] > 0).mean()) if sel.any() else np.nan
    return out


def main():
    feat_all = []
    conc_rows = []
    for site in ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]:
        df = pd.read_csv(ROOT / "results" / "organelle_filter" / f"top20_beta_{site}_filtered.csv")
        if "rank" not in df.columns:
            df = df.rename(columns={"rank_by": "rank"})
        df = df[df["beta_det_k"] > 0].copy()
        df["site"] = site
        df = attach_month_frequencies(site, df)
        feat = window_summary_from_top(df, topn=20)
        feat_all.append(feat)
        # concentration vs null for each feature
        for _, r in feat.iterrows():
            null = null_R_same_occupancy(int(r["n_months_with_detection"]), B=999)
            p = float(np.mean(null >= r["R_circular"])) if np.isfinite(r["R_circular"]) else np.nan
            conc_rows.append({
                "site": site,
                "rank": r["rank"],
                "R_circular": r["R_circular"],
                "n_months_with_detection": r["n_months_with_detection"],
                "null_mean_R": float(np.nanmean(null)),
                "frac_null_ge_obs": p,
                "season_bias": r["season_bias"],
                "Genus": r["Genus"],
                "Class": r["Class"],
            })

    feat_df = pd.concat(feat_all, ignore_index=True)
    feat_df.to_csv(OUT / "top20_beta_windows.csv", index=False)
    conc = pd.DataFrame(conc_rows)
    conc.to_csv(OUT / "top20_circular_concentration.csv", index=False)
    roll = taxonomy_rollup(feat_df)
    roll.to_csv(OUT / "top20_taxonomy_rollup.csv", index=False)
    plot_taxonomy_bars(roll)

    # site summaries
    site_sum = []
    for site, g in feat_df.groupby("site"):
        cg = conc[conc.site == site]
        site_sum.append({
            "site": site,
            "mean_R": float(g.R_circular.mean()),
            "median_R": float(g.R_circular.median()),
            "frac_R_gt_null_median": float(np.mean(cg.R_circular > cg.null_mean_R)),
            "frac_features_R_extreme_p05": float(np.mean(cg.frac_null_ge_obs <= 0.05)),
            "top_class": roll[(roll.site == site) & (roll.level == "Class")].sort_values("n_top20", ascending=False).taxon.iloc[0],
            "top_class_n": int(roll[(roll.site == site) & (roll.level == "Class")].sort_values("n_top20", ascending=False).n_top20.iloc[0]),
            "season_bias_mode": g.season_bias.value_counts().index[0],
            "n_chloroplast_or_cyano": int(g.Class.fillna("").astype(str).str.contains("Cyano|Chloroplast", case=False).sum()
                                         + g.Phylum.fillna("").astype(str).str.contains("Cyano", case=False).sum()),
            "n_flavobacteriia_like": int(g.Class.fillna("").astype(str).str.contains("Bacteroid", case=False).sum()
                                         + g.Order.fillna("").astype(str).str.contains("Flavo", case=False).sum()),
        })
    # refine cyano/flavo counts more carefully
    site_sum = []
    for site, g in feat_df.groupby("site"):
        cg = conc[conc.site == site]
        ph = g.Phylum.fillna("").astype(str)
        cl = g.Class.fillna("").astype(str)
        ge = g.Genus.fillna("").astype(str)
        site_sum.append({
            "site": site,
            "mean_R": float(g.R_circular.mean()),
            "median_R": float(g.R_circular.median()),
            "frac_R_gt_null_mean": float(np.mean(cg.R_circular > cg.null_mean_R)),
            "frac_features_p_le_0.05": float(np.mean(cg.frac_null_ge_obs <= 0.05)),
            "n_Cyanobacteria_or_Chloroplast": int(((ph.str.contains("Cyano", case=False)) | (cl.str.contains("Chloroplast|Cyano", case=False))).sum()),
            "n_Bacteroidota": int(ph.str.contains("Bacteroid", case=False).sum()),
            "n_Proteobacteria": int(ph.str.contains("Proteobacteria", case=False).sum()),
            "season_bias_mode": g.season_bias.value_counts().index[0],
            "example_genera": "; ".join([x for x in ge.head(8).tolist() if x and x != "nan"][:5]),
        })
    pd.DataFrame(site_sum).to_csv(OUT / "top20_site_summary.csv", index=False)

    # elapsed models on the organelle-filtered primary matrices
    sites = load_filtered_sites()
    el_rows = []
    for site, pack in sites.items():
        row = elapsed_season_models(site, pack["Xm"], pack["env"])
        row["filter"] = "organelle_excluded"
        el_rows.append(row)
    el = pd.DataFrame(el_rows)
    el.to_csv(OUT / "elapsed_season_models.csv", index=False)
    el.to_csv(OUT / "elapsed_season_models_filtered.csv", index=False)

    print("=== site bio summary ===")
    print(pd.DataFrame(site_sum).to_string(index=False))
    print("\n=== elapsed ===")
    print(el[["site", "corr_d_elapsed", "delta_beta_season_only", "delta_beta_partial", "delta_beta_resid"]].to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
