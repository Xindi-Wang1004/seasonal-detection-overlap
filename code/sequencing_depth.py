#!/usr/bin/env python3
"""Sequencing-depth diagnostics and rarefaction sensitivity on organelle-filtered data."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ols import ols_beta1  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "depth"
OUT.mkdir(exist_ok=True)
FIG = FIGURES

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, _month_collapse,
)
from taxonomy import load_taxonomy  # noqa: E402
from bootstrap_tables import ORGANELLE_RE, organelle_hits, filter_Xm  # noqa: E402

RNG = np.random.default_rng(20261112)
EXT = DATA


def rarefy_columns(mat: pd.DataFrame, depth: int, rng) -> pd.DataFrame:
    """Rarefy each sample (column) to `depth` reads without replacement; drop cols with sum < depth.
    Uses multinomial sampling proportional to counts (equivalent expectation to without-replacement for large N).
    """
    out = {}
    for c in mat.columns:
        v = mat[c].to_numpy(dtype=float)
        total = float(v.sum())
        if total < depth:
            continue
        p = v / total
        counts = rng.multinomial(depth, p)
        out[c] = counts
    if not out:
        return pd.DataFrame(index=mat.index)
    return pd.DataFrame(out, index=mat.index)


def sample_read_depth(Xm_raw_samples: pd.DataFrame) -> pd.Series:
    return Xm_raw_samples.sum(0)


def site_raw_tables():
    """Return dict site -> (feature x sample count table, sample meta with Date/SampleID)."""
    out = {}
    # L4
    asv = pd.read_csv(DATA / "L4" / "ASV_table.csv", index_col=0)
    meta = pd.read_csv(DATA / "L4" / "Metadata.csv")
    out["L4"] = (asv, meta, "SampleID", "Date")
    # Bedford
    asv = pd.read_csv(EXT / "Bedford_Basin" / "ASV_table.csv", index_col=0)
    meta = pd.read_csv(EXT / "Bedford_Basin" / "Metadata.csv")
    depth = pd.to_numeric(meta.get("Depth"), errors="coerce")
    meta = meta[(depth.isna()) | (depth <= 10)].copy()
    out["Bedford_Basin"] = (asv, meta, "SampleID", "Date_Merge")
    # Fram F4
    asv = pd.read_csv(EXT / "Fram_Strait" / "ASV_table.csv", index_col=0)
    meta = pd.read_csv(EXT / "Fram_Strait" / "Metadata.csv")
    meta = meta[meta["mooring"].astype(str) == "F4"].copy()
    out["Fram_Strait"] = (asv, meta, "SampleID", "date")
    # SPOTS: columns are already dated samples
    asv = pd.read_csv(EXT / "SPOTS" / "filt_merged_table.csv", index_col=0)
    rows = []
    for c in asv.columns:
        m = re.search(r"(20\d{2})-(\d{2})-(\d{2})", str(c))
        if m:
            rows.append({"SampleID": c, "Date": f"{m.group(1)}-{m.group(2)}-{m.group(3)}"})
    meta = pd.DataFrame(rows)
    out["SPOTS"] = (asv, meta, "SampleID", "Date")
    return out


def monthly_depth_table(asv, meta, id_col, date_col, drop_ids):
    meta = meta.copy()
    meta["Date"] = pd.to_datetime(meta[date_col], errors="coerce")
    meta = meta.dropna(subset=["Date"])
    cols = [c for c in meta[id_col].astype(str) if c in asv.columns]
    meta = meta[meta[id_col].astype(str).isin(cols)].copy()
    # organelle filter on features
    asv_f = asv.loc[[i for i in asv.index if str(i) not in drop_ids]]
    depths = asv_f[cols].sum(0)
    meta["library_reads"] = meta[id_col].astype(str).map(depths)
    meta["ym"] = meta["Date"].dt.to_period("M").astype(str)
    meta["month"] = meta["Date"].dt.month
    meta["year"] = meta["Date"].dt.year
    # monthly summary
    g = meta.groupby("ym", sort=True).agg(
        n_samples=("library_reads", "size"),
        mean_reads=("library_reads", "mean"),
        median_reads=("library_reads", "median"),
        min_reads=("library_reads", "min"),
        max_reads=("library_reads", "max"),
        sum_reads=("library_reads", "sum"),
        month=("month", "first"),
        year=("year", "first"),
    ).reset_index()
    return meta, g, asv_f


def intermittent_richness_by_month(Xm_month, env, core_min=0.90, inter_min=0.20):
    X, st, months, years, dates, yms = prepare(Xm_month, env)
    inter = st == "intermittent"
    # richness of intermittent features detected each month
    rich = (X[:, inter] > 0).sum(1)
    depth_proxy = None  # filled by caller via monthly mean reads aligned to yms
    return pd.DataFrame({"ym": yms, "month": months, "year": years, "inter_richness": rich})


def delta_beta_from_month_table(Xm, env):
    X, st, months, years, dates, yms = prepare(Xm, env)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    bdet = ols_beta1(cells["D_intermittent_det"], d)
    bboth = ols_beta1(cells["D_intermittent_both"], d)
    return bdet - bboth, bdet, bboth, X.shape[0], int((st == "intermittent").sum())


def main():
    raw = site_raw_tables()
    sites_month = load_all("F4")
    depth_month_rows = []
    corr_rows = []
    rare_rows = []
    sample_rows = []

    for site, (asv, meta, id_col, date_col) in raw.items():
        print("===", site, flush=True)
        tax = load_taxonomy(site)
        hits = organelle_hits(tax)
        drop_ids = set(hits["feature_id"].astype(str))
        # also write clean audit names without trailing underscore pattern
        hits.to_csv(OUT / f"organelle_removal_table_{site}.csv", index=False)

        samp, monthly, asv_f = monthly_depth_table(asv, meta, id_col, date_col, drop_ids)
        s2 = samp.copy()
        s2["site"] = site
        if id_col != "SampleID":
            s2 = s2.rename(columns={id_col: "SampleID"})
        sample_rows.append(s2[["site", "SampleID", "Date", "ym", "month", "year", "library_reads"]])

        monthly["site"] = site
        depth_month_rows.append(monthly)

        # primary monthly matrix after organelle filter
        Xm, env = sites_month[site]
        Xm_f = filter_Xm(Xm, drop_ids)
        rich = intermittent_richness_by_month(Xm_f, env)
        # align monthly depth
        m2 = monthly.merge(rich[["ym", "inter_richness"]], on="ym", how="inner")
        if len(m2) >= 5:
            # Pearson corr richness vs mean_reads
            r = float(np.corrcoef(m2["inter_richness"], m2["mean_reads"])[0, 1])
            # seasonal structure of depth: OLS of mean_reads on sin/cos month
            ang = 2 * np.pi * (m2["month"].to_numpy(dtype=float) - 1) / 12.0
            A = np.column_stack([np.ones(len(m2)), np.sin(ang), np.cos(ang)])
            coef, resid, *_ = np.linalg.lstsq(A, m2["mean_reads"].to_numpy(float), rcond=None)
            ss_tot = np.sum((m2["mean_reads"] - m2["mean_reads"].mean()) ** 2)
            ss_res = np.sum((m2["mean_reads"] - A @ coef) ** 2)
            r2_season = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
            corr_rows.append({
                "site": site,
                "n_months": len(m2),
                "corr_inter_richness_vs_mean_reads": r,
                "depth_seasonal_harmonic_R2": r2_season,
                "mean_monthly_reads_median": float(m2["mean_reads"].median()),
                "mean_monthly_reads_min": float(m2["mean_reads"].min()),
                "mean_monthly_reads_max": float(m2["mean_reads"].max()),
                "mean_n_samples_per_month": float(m2["n_samples"].mean()),
            })
            print(f"  corr richness~depth={r:.3f} depth seasonal R2={r2_season:.3f}", flush=True)

        # rarefaction sensitivity at sample level then re-collapse months
        # choose depth = max(1000, floor 10th percentile of samples used), capped
        reads = s2["library_reads"].dropna().astype(float)
        reads = reads[reads > 0]
        if len(reads) == 0:
            continue
        d_target = int(max(1000, np.floor(np.quantile(reads, 0.10))))
        # avoid unrealistically high targets
        d_target = int(min(d_target, np.floor(np.quantile(reads, 0.25))))
        print(f"  rarefy to {d_target} (n samples eligible {(reads>=d_target).sum()}/{len(reads)})", flush=True)
        # build sample matrix for samples in meta
        cols = [c for c in s2["SampleID"].astype(str) if c in asv_f.columns]
        mat = asv_f[cols].fillna(0.0)
        # drop samples below target before rarefy
        keep_cols = [c for c in cols if mat[c].sum() >= d_target]
        mat = mat[keep_cols]
        rare = rarefy_columns(mat, d_target, RNG)
        if rare.shape[1] < 10:
            print("  too few samples after rarefaction", flush=True)
            continue
        # rebuild meta for rarefied samples
        meta_r = s2[s2["SampleID"].astype(str).isin(rare.columns)].copy()
        Xm_r, env_r = _month_collapse(rare, meta_r, "SampleID", "Date")
        try:
            db, bdet, bboth, nmo, ninter = delta_beta_from_month_table(Xm_r, env_r)
            # primary filtered for comparison
            db0, bdet0, bboth0, nmo0, ninter0 = delta_beta_from_month_table(Xm_f, env)
            rare_rows.append({
                "site": site,
                "rarefy_depth": d_target,
                "n_samples_rarefied": rare.shape[1],
                "n_months_rare": nmo,
                "n_intermittent_rare": ninter,
                "delta_beta_rare": db,
                "delta_beta_primary_filtered": db0,
                "beta_det_rare": bdet,
                "beta_both_rare": bboth,
            })
            print(f"  Δβ primary={db0:.4f} rare={db:.4f}", flush=True)
        except Exception as e:
            print("  rarefy failed", e, flush=True)

    samp_all = pd.concat(sample_rows, ignore_index=True)
    samp_all.to_csv(OUT / "sample_library_reads.csv", index=False)
    mon = pd.concat(depth_month_rows, ignore_index=True)
    mon.to_csv(OUT / "monthly_library_depth.csv", index=False)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(OUT / "depth_richness_correlations.csv", index=False)
    rare = pd.DataFrame(rare_rows)
    rare.to_csv(OUT / "rarefaction_sensitivity_delta_beta.csv", index=False)

    # fitted slope denominator table from existing cell matrix
    cm = pd.read_csv(BASE / "results" / "organelle_filter" / "cell_matrix_filtered.csv")
    # need delta_BC - recompute quick
    den_rows = []
    for site, (Xm, env) in sites_month.items():
        tax = load_taxonomy(site)
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        Xm_f = filter_Xm(Xm, drop_ids)
        X, st, months, years, dates, yms = prepare(Xm_f, env)
        cells, bc, iu = cell_pair_vectors(X, st)
        d = season_from_months(months)[iu]
        from cell_partition import pred_delta
        delta_bc, beta_bc = pred_delta(bc, d)
        delta_det, beta_det = pred_delta(cells["D_intermittent_det"], d)
        den_rows.append({
            "site": site,
            "beta_BC_total": beta_bc,
            "delta_BC_fitted_0to2": delta_bc,
            "beta_inter_det": beta_det,
            "delta_inter_det_fitted_0to2": delta_det,
            "frac_inter_det_of_fitted_BC_slope": delta_det / delta_bc if delta_bc else np.nan,
        })
    pd.DataFrame(den_rows).to_csv(OUT / "fitted_slope_denominator.csv", index=False)

    # plot depth vs month
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.5), sharex=False)
    for ax, site in zip(axes.ravel(), corr["site"] if len(corr) else []):
        g = mon[mon.site == site]
        ax.scatter(g["month"], g["mean_reads"], s=18, alpha=0.8)
        ax.set_title(site.replace("_", " "))
        ax.set_xlabel("Calendar month")
        ax.set_ylabel("Mean library reads / month")
    fig.suptitle("Monthly mean sequencing depth (organelle-filtered feature sums)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "FigS_monthly_depth.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "FigS_monthly_depth.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n=== CORR ===")
    print(corr.to_string(index=False))
    print("\n=== RARE ===")
    print(rare.to_string(index=False) if len(rare) else "none")
    print("DONE", OUT)


if __name__ == "__main__":
    main()
