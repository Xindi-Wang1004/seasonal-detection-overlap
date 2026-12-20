#!/usr/bin/env python3
"""Targeted structural nulls + taxonomic landing of top intermittent det contributors.

Null A — feature-wise circular phase shifts along the monthly series order
  (calendar labels stay with rows; cross-feature calendar alignment destroyed;
   each feature's along-series trajectory shape largely retained; rows re-L1).

Null B — keep empirical presence/absence; reshuffle positive abundances within
  each feature among its present months; rows re-L1.

Neither null is claimed universal; missing months mean shifts are along observed
series order, not along a complete 12-month grid.
"""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ols import ols_beta1  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "structural_references"
FIG = FIGURES
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, occupancy_labels,
)

RNG = np.random.default_rng(20261112)
N_NULL = 199  # targeted nulls; raise at deposition if needed
LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait F4",
    "SPOTS": "SPOTS",
}


def delta_beta_from_X(X, months):
    st = occupancy_labels(X)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    bdet = ols_beta1(cells["D_intermittent_det"], d)
    bboth = ols_beta1(cells["D_intermittent_both"], d)
    return float(bdet - bboth), float(bdet), float(bboth)


def row_l1(X):
    X = np.asarray(X, dtype=float).copy()
    X[X < 0] = 0
    s = X.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return X / s


def null_phase_shift(X, months, rng):
    """Circular-shift each feature column independently along series order."""
    n, p = X.shape
    Xp = X.copy()
    for j in range(p):
        shift = int(rng.integers(0, n))
        Xp[:, j] = np.roll(X[:, j], shift)
    return row_l1(Xp)


def null_keep_detection_shuffle_abund(X, months, rng):
    """Keep presence mask; shuffle positive values within each feature."""
    Xp = X.copy()
    n, p = X.shape
    for j in range(p):
        pos = np.where(X[:, j] > 0)[0]
        if len(pos) >= 2:
            vals = X[pos, j].copy()
            rng.shuffle(vals)
            Xp[pos, j] = vals
        # absences remain zero
    return row_l1(Xp)


def run_nulls_site(site, Xm, env, n_null=N_NULL):
    X, st, months, years, dates, yms = prepare(Xm, env)
    obs_db, obs_det, obs_both = delta_beta_from_X(X, months)
    rows = []
    for kind, fn in [
        ("phase_shift", null_phase_shift),
        ("keep_detection_shuffle_abund", null_keep_detection_shuffle_abund),
    ]:
        vals = []
        for b in range(n_null):
            Xn = fn(X, months, RNG)
            db, _, _ = delta_beta_from_X(Xn, months)
            vals.append(db)
        vals = np.asarray(vals, dtype=float)
        # one-sided: fraction of nulls >= observed
        p_ge = float(np.mean(vals >= obs_db))
        rows.append({
            "site": site,
            "null": kind,
            "n_null": n_null,
            "delta_beta_obs": obs_db,
            "null_mean": float(vals.mean()),
            "null_median": float(np.median(vals)),
            "null_q05": float(np.quantile(vals, 0.05)),
            "null_q95": float(np.quantile(vals, 0.95)),
            "frac_null_ge_obs": p_ge,
            "frac_null_positive": float(np.mean(vals > 0)),
        })
        np.save(OUT / f"null_draws_{site}_{kind}.npy", vals)
        print(site, kind, "obs", round(obs_db, 4), "null mean", round(vals.mean(), 4),
              "frac>=obs", p_ge, "frac+", float(np.mean(vals > 0)), flush=True)
    return rows


def plot_nulls(summary):
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    kinds = ["phase_shift", "keep_detection_shuffle_abund"]
    titles = {
        "phase_shift": "Feature-wise phase shifts",
        "keep_detection_shuffle_abund": "Keep detection, shuffle abundances",
    }
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.6), sharey="row")
    for r, kind in enumerate(kinds):
        for c, site in enumerate(sites):
            ax = axes[r, c]
            vals = np.load(OUT / f"null_draws_{site}_{kind}.npy")
            obs = summary[(summary.site == site) & (summary["null"] == kind)].iloc[0].delta_beta_obs
            ax.hist(vals, bins=18, color="#9bb0c1", edgecolor="white", density=True)
            ax.axvline(obs, color="#1f4e79", lw=2, label="observed")
            ax.axvline(0, color="#888", lw=0.8, ls="--")
            if r == 0:
                ax.set_title(LABELS[site], fontsize=10)
            if c == 0:
                ax.set_ylabel(titles[kind] + "\ndensity", fontsize=8)
            p = summary[(summary.site == site) & (summary["null"] == kind)].iloc[0].frac_null_ge_obs
            ax.text(0.98, 0.95, f"P(null≥obs)={p:.2f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Targeted structural nulls for intermittent Δβ", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"FigS_targeted_nulls.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"FigS_targeted_nulls.{ext}", dpi=220, bbox_inches="tight")
    plt.close()


def load_taxonomy(site):
    if site == "L4":
        tax = pd.read_csv(DATA / "L4" / "Taxonomy.csv")
        tax = tax.rename(columns={"OTU_Sequence": "feature_id"})
        for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
            if c not in tax.columns:
                tax[c] = np.nan
        return tax[["feature_id", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]]
    if site == "Bedford_Basin":
        tax = pd.read_csv(DATA / "Bedford_Basin" / "Taxonomy.csv")
        tax = tax.rename(columns={"Seq_id": "feature_id"})
        return tax[["feature_id", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]]
    if site == "Fram_Strait":
        tax = pd.read_csv(DATA / "Fram_Strait" / "Taxonomy.csv")
        tax = tax.rename(columns={"ASV": "feature_id"})
        return tax[["feature_id", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]]
    if site == "SPOTS":
        tax = pd.read_csv(DATA / "SPOTS" / "taxonomy.csv")
        tax = tax.rename(columns={
            "ASV_id": "feature_id", "domain": "Kingdom", "phyla": "Phylum",
            "class": "Class", "order": "Order", "family": "Family", "genus": "Genus",
        })
        return tax[["feature_id", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]]
    raise KeyError(site)


def feature_ids_after_prepare(Xm, env):
    """Return feature IDs in the same column order as prepare()'s X."""
    Xraw = Xm.fillna(0.0)
    keep = (Xraw.to_numpy(dtype=float) > 0).sum(1) >= 2  # features are rows in Xm
    # Xm is features x months
    ids = Xraw.index.to_numpy()[keep]
    return ids


def taxonomy_landing(sites):
    all_top = []
    genus_rows = []
    for site, (Xm, env) in sites.items():
        X, st, months, years, dates, yms = prepare(Xm, env)
        ids = feature_ids_after_prepare(Xm, env)
        assert len(ids) == X.shape[1]
        # recompute top contributors with IDs
        inter = np.where(st == "intermittent")[0]
        n = X.shape[0]
        iu = np.triu_indices(n, 1)
        contrib = np.zeros(len(inter))
        for i, j in zip(iu[0], iu[1]):
            xi, xj = X[i, inter], X[j, inter]
            xor = (xi > 0) ^ (xj > 0)
            contrib += 0.5 * np.abs(xi - xj) * xor
        order = np.argsort(-contrib)
        total = float(contrib.sum()) if contrib.sum() else np.nan
        tax = load_taxonomy(site)
        tax_map = tax.drop_duplicates("feature_id").set_index("feature_id")
        rows = []
        cum = 0.0
        for rank, idx in enumerate(order[:40], start=1):
            feat_col = inter[idx]
            fid = str(ids[feat_col])
            cum += contrib[idx]
            rec = {
                "site": site,
                "rank": rank,
                "feature_id": fid,
                "det_contrib": float(contrib[idx]),
                "frac_of_inter_det": float(contrib[idx] / total) if total else np.nan,
                "cum_frac": float(cum / total) if total else np.nan,
                "occupancy": float((X[:, feat_col] > 0).mean()),
            }
            if fid in tax_map.index:
                for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
                    rec[c] = tax_map.loc[fid, c]
            else:
                for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
                    rec[c] = np.nan
            for m in range(1, 13):
                sel = months == m
                rec[f"m{m:02d}"] = float((X[sel, feat_col] > 0).mean()) if sel.any() else np.nan
            rows.append(rec)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"top40_det_with_taxonomy_{site}.csv", index=False)
        all_top.append(df)
        # genus aggregate among top40
        g = df.copy()
        g["Genus"] = g["Genus"].fillna("Unclassified").astype(str)
        gg = g.groupby("Genus", as_index=False)["frac_of_inter_det"].sum().sort_values("frac_of_inter_det", ascending=False)
        gg.insert(0, "site", site)
        genus_rows.append(gg.head(15))
        print(site, "top genera", gg.head(5)[["Genus", "frac_of_inter_det"]].to_string(index=False), flush=True)
    tops = pd.concat(all_top, ignore_index=True)
    tops.to_csv(OUT / "top40_det_with_taxonomy_all.csv", index=False)
    genus = pd.concat(genus_rows, ignore_index=True)
    genus.to_csv(OUT / "top40_genus_mass.csv", index=False)
    return tops, genus


def plot_taxonomy_heatmaps(tops):
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))
    axes = axes.ravel()
    month_cols = [f"m{m:02d}" for m in range(1, 13)]
    for ax, site in zip(axes, sites):
        df = tops[tops.site == site].head(20).copy()
        mat = df[month_cols].to_numpy(dtype=float)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1, interpolation="nearest")
        # y labels: Genus truncated
        ylab = []
        for _, r in df.iterrows():
            g = str(r.Genus) if pd.notna(r.Genus) else "NA"
            if len(g) > 18:
                g = g[:16] + "…"
            ylab.append(f"{int(r['rank'])}. {g}")
        ax.set_yticks(np.arange(len(df)))
        ax.set_yticklabels(ylab, fontsize=7)
        ax.set_xticks(np.arange(12))
        ax.set_xticklabels([str(m) for m in range(1, 13)], fontsize=7)
        ax.set_title(f"{LABELS[site]} — top20 intermittent XOR contributors", fontsize=10)
        ax.set_xlabel("Month")
    fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02, label="Detection frequency")
    fig.suptitle("Seasonal detection windows of high detection-state contributors\n(within-site feature IDs; not cross-site ASV identity)", fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 0.92, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"FigS_top_det_taxonomy_heatmap.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"FigS_top_det_taxonomy_heatmap.{ext}", dpi=220, bbox_inches="tight")
    plt.close()


def plot_genus_bars(genus):
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8))
    axes = axes.ravel()
    for ax, site in zip(axes, sites):
        g = genus[genus.site == site].head(8).iloc[::-1]
        ax.barh(g.Genus.astype(str), g.frac_of_inter_det, color="#1f4e79", alpha=0.85)
        ax.set_title(LABELS[site], fontsize=10)
        ax.set_xlabel("Share of intermittent XOR contribution (top40 pool)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Genus composition among top intermittent detection-state contributors", fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"FigS_top_det_genus_bars.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"FigS_top_det_genus_bars.{ext}", dpi=220, bbox_inches="tight")
    plt.close()


def main():
    sites = load_all("F4")
    print("=== targeted nulls ===", flush=True)
    null_rows = []
    for site, (Xm, env) in sites.items():
        null_rows.extend(run_nulls_site(site, Xm, env))
    summary = pd.DataFrame(null_rows)
    summary.to_csv(OUT / "targeted_null_summary.csv", index=False)
    plot_nulls(summary)

    print("=== taxonomy landing ===", flush=True)
    tops, genus = taxonomy_landing(sites)
    plot_taxonomy_heatmaps(tops)
    plot_genus_bars(genus)

    # compact verdict numbers
    print(summary.to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
