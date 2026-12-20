#!/usr/bin/env python3
"""Feature-level slope ranking and structural-reference audit:
- one clean recompute of primary metrics (chord d_season, mean-count then L1)
- identity checks β_inter,total = β_det+β_both
- Null B occupancy invariance assertion
- Monte Carlo p with +1 correction; exceedance counts
- feature-level β_det,k ranking vs XOR-mass ranking
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ols import ols_beta1, COMP_KEYS  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "feature_ranking"
FIG = FIGURES
OUT.mkdir(exist_ok=True)

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, occupancy_labels,
    resample_indices_year_block, resample_indices_moving_block,
)
from taxonomy import (  # noqa: E402
    null_phase_shift, null_keep_detection_shuffle_abund, load_taxonomy, feature_ids_after_prepare,
)

RNG = np.random.default_rng(20261112)
B_BOOT = 499
B_NULL = 199  # match existing; report exceedances and +1 p
LABELS = {"L4": "L4", "Bedford_Basin": "Bedford Basin", "Fram_Strait": "Fram Strait F4", "SPOTS": "SPOTS"}


def metrics(X, months):
    st = occupancy_labels(X)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    bdet = ols_beta1(cells["D_intermittent_det"], d)
    bboth = ols_beta1(cells["D_intermittent_both"], d)
    return {
        "beta_det": float(bdet),
        "beta_both": float(bboth),
        "beta_inter_total": float(bdet + bboth),
        "delta_beta": float(bdet - bboth),
        "add_err": float((bdet + bboth) - (bdet + bboth)),  # tautology placeholder
        "st": st,
        "cells": cells,
        "bc": bc,
        "iu": iu,
        "d": d,
        "X": X,
        "months": months,
    }


def bootstrap_site(X, st, months, years, site):
    n = X.shape[0]
    scheme = "moving_block" if site == "Fram_Strait" else "year_block"
    vals = {k: [] for k in ("beta_det", "beta_both", "beta_inter_total", "delta_beta")}
    for _ in range(B_BOOT):
        if scheme == "year_block":
            idx = resample_indices_year_block(years, RNG)
        else:
            idx = resample_indices_moving_block(n, 4, RNG)
        Xb = X[idx]
        mb = months[idx]
        cells, bc, iu = cell_pair_vectors(Xb, st)
        d = season_from_months(mb)[iu]
        bd = ols_beta1(cells["D_intermittent_det"], d)
        bb = ols_beta1(cells["D_intermittent_both"], d)
        vals["beta_det"].append(bd)
        vals["beta_both"].append(bb)
        vals["beta_inter_total"].append(bd + bb)
        vals["delta_beta"].append(bd - bb)
    out = {"boot_scheme": scheme, "B": B_BOOT}
    for k, arr in vals.items():
        a = np.asarray(arr, float)
        out[f"{k}_lo"] = float(np.quantile(a, 0.025))
        out[f"{k}_hi"] = float(np.quantile(a, 0.975))
    return out


def mc_p(null_vals, obs, alternative="greater"):
    null_vals = np.asarray(null_vals, float)
    if alternative == "greater":
        exceed = int(np.sum(null_vals >= obs))
    else:
        exceed = int(np.sum(null_vals <= obs))
    B = len(null_vals)
    p = (1 + exceed) / (B + 1)
    return exceed, B, float(p)


def feature_level_betas(X, st, months, ids):
    inter = np.where(st == "intermittent")[0]
    n = X.shape[0]
    iu = np.triu_indices(n, 1)
    d = season_from_months(months)[iu]
    n_pairs = len(iu[0])
    Xi = X[:, inter]
    Y = np.zeros((n_pairs, len(inter)), dtype=float)
    for a, (i, j) in enumerate(zip(iu[0], iu[1])):
        xi, xj = Xi[i], Xi[j]
        xor = (xi > 0) ^ (xj > 0)
        Y[a] = 0.5 * np.abs(xi - xj) * xor
    d_c = d - d.mean()
    denom = float(d_c @ d_c)
    Y_c = Y - Y.mean(axis=0, keepdims=True)
    betas = (Y_c.T @ d_c) / denom if denom > 0 else np.zeros(len(inter))
    masses = Y.sum(axis=0)
    beta_sum = float(betas.sum())
    total_mass = float(masses.sum())
    return {
        "inter_idx": inter,
        "betas": betas,
        "masses": masses,
        "beta_sum": beta_sum,
        "total_mass": total_mass,
        "order_mass": np.argsort(-masses),
        "order_beta": np.argsort(-betas),
        "ids": ids,
    }


def top_table(site, fl, tax, kind="beta", topn=25):
    order = fl["order_beta"] if kind == "beta" else fl["order_mass"]
    inter = fl["inter_idx"]
    rows = []
    cum_b = 0.0
    cum_m = 0.0
    sum_b_pos = float(fl["betas"][fl["betas"] > 0].sum()) or np.nan
    sum_m = float(fl["total_mass"]) or np.nan
    for rank, t in enumerate(order[:topn], 1):
        j = inter[t]
        fid = str(fl["ids"][j])
        b = float(fl["betas"][t])
        m = float(fl["masses"][t])
        cum_b += max(b, 0.0)
        cum_m += m
        rec = {
            "site": site,
            "rank_by": kind,
            "rank": rank,
            "feature_id": fid,
            "beta_det_k": b,
            "xor_mass": m,
            "frac_pos_beta": (b / sum_b_pos) if (b > 0 and sum_b_pos == sum_b_pos) else np.nan,
            "frac_mass": m / sum_m if sum_m else np.nan,
            "cum_frac_pos_beta": cum_b / sum_b_pos if sum_b_pos == sum_b_pos else np.nan,
            "cum_frac_mass": cum_m / sum_m if sum_m else np.nan,
            "occupancy": np.nan,  # filled later if needed
        }
        if tax is not None and fid in tax.index:
            for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
                rec[c] = tax.loc[fid, c] if c in tax.columns else np.nan
        else:
            for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
                rec[c] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def overlap_top(a_ids, b_ids, k=20):
    A, B = set(a_ids[:k]), set(b_ids[:k])
    return len(A & B), len(A | B), sorted(A & B)


def main():
    sites = load_all("F4")
    primary_rows = []
    null_rows = []
    fl_sum = []
    overlap_rows = []
    assert_rows = []

    for site, (Xm, env) in sites.items():
        print("===", site, flush=True)
        X, st0, months, years, dates, yms = prepare(Xm, env)
        ids = feature_ids_after_prepare(Xm, env)
        assert X.shape[1] == len(ids)
        m = metrics(X, months)
        # additivity of cell contributions
        cell_sum = sum(m["cells"][k] for k in COMP_KEYS)
        add_pair = float(np.max(np.abs(cell_sum - m["bc"])))
        # slope additivity
        slope_add_err = abs(m["beta_inter_total"] - (m["beta_det"] + m["beta_both"]))
        boot = bootstrap_site(X, st0, months, years, site)
        row = {
            "site": site,
            "n_months": X.shape[0],
            "n_features": X.shape[1],
            "n_core": int((st0 == "core").sum()),
            "n_intermittent": int((st0 == "intermittent").sum()),
            "n_low": int((st0 == "low").sum()),
            "beta_det": m["beta_det"],
            "beta_both": m["beta_both"],
            "beta_inter_total": m["beta_inter_total"],
            "delta_beta": m["delta_beta"],
            "slope_add_err": slope_add_err,
            "pair_add_err": add_pair,
            "attenuation_ratio": (-m["beta_both"] / m["beta_det"]) if m["beta_det"] else np.nan,
            "det_delta_0to2": 2 * m["beta_det"],
            "both_delta_0to2": 2 * m["beta_both"],
            "inter_delta_0to2": 2 * m["beta_inter_total"],
            **boot,
        }
        primary_rows.append(row)

        # Null B occupancy invariance
        Xb = null_keep_detection_shuffle_abund(X, months, RNG)
        st_b = occupancy_labels(Xb)
        same_occ = bool(np.array_equal(st0, st_b))
        # also presence mask identical
        mask_same = bool(np.array_equal((X > 0), (Xb > 0)))
        assert_rows.append({
            "site": site,
            "nullB_occupancy_classes_unchanged": same_occ,
            "nullB_presence_mask_unchanged": mask_same,
        })
        print("  NullB occupancy unchanged", same_occ, "mask unchanged", mask_same, flush=True)

        # Nulls with exceedances + corrected p (reuse draws if present else recompute)
        for kind, fn in [
            ("trajectory_shift", null_phase_shift),
            ("keep_detection_shuffle_abund", null_keep_detection_shuffle_abund),
        ]:
            # prefer existing draws if file exists under structural_references with old names
            old = BASE / "results" / "structural_references" / f"null_draws_{site}_{'phase_shift' if kind=='trajectory_shift' else kind}.npy"
            if old.exists() and kind == "trajectory_shift":
                vals = np.load(old)
            elif old.exists() and kind != "trajectory_shift":
                vals = np.load(old)
            else:
                vals = np.array([metrics(fn(X, months, RNG), months)["delta_beta"] for _ in range(B_NULL)])
                np.save(OUT / f"null_draws_{site}_{kind}.npy", vals)
            # ensure saved under new name
            np.save(OUT / f"null_draws_{site}_{kind}.npy", vals)
            exceed, B, p = mc_p(vals, m["delta_beta"], "greater")
            null_rows.append({
                "site": site,
                "null": kind,
                "delta_beta_obs": m["delta_beta"],
                "null_mean": float(vals.mean()),
                "null_q05": float(np.quantile(vals, 0.05)),
                "null_q95": float(np.quantile(vals, 0.95)),
                "exceedances": exceed,
                "B": B,
                "exceedances_over_B": f"{exceed}/{B}",
                "mc_p_greater_plus1": p,
                "frac_null_positive": float(np.mean(vals > 0)),
            })
            print(f"  {kind}: exceed {exceed}/{B}, p+1={p:.4f}, null_mean={vals.mean():.4f}", flush=True)

        # feature-level betas
        fl = feature_level_betas(X, st0, months, ids)
        beta_det_from_sum_err = abs(fl["beta_sum"] - m["beta_det"])
        fl_sum.append({
            "site": site,
            "beta_det": m["beta_det"],
            "sum_beta_det_k": fl["beta_sum"],
            "abs_err": beta_det_from_sum_err,
            "frac_pos_beta_mass_top10": float(fl["betas"][fl["order_beta"][:10]].clip(min=0).sum() / max(fl["betas"][fl["betas"] > 0].sum(), 1e-15)),
            "frac_xor_mass_top10": float(fl["masses"][fl["order_mass"][:10]].sum() / max(fl["total_mass"], 1e-15)),
        })
        tax = load_taxonomy(site).drop_duplicates("feature_id").set_index("feature_id")
        tb = top_table(site, fl, tax, "beta", 30)
        tm = top_table(site, fl, tax, "mass", 30)
        inter = fl["inter_idx"]
        for df, order in [(tb, fl["order_beta"]), (tm, fl["order_mass"])]:
            occs, month_mat = [], {f"m{mi:02d}": [] for mi in range(1, 13)}
            for rank_i in range(len(df)):
                t = order[rank_i]
                j = inter[t]
                occs.append(float((X[:, j] > 0).mean()))
                for mi in range(1, 13):
                    sel = months == mi
                    month_mat[f"m{mi:02d}"].append(float((X[sel, j] > 0).mean()) if sel.any() else np.nan)
            df["occupancy"] = occs
            for col, vals_m in month_mat.items():
                df[col] = vals_m
        tb.to_csv(OUT / f"top_by_beta_{site}.csv", index=False)
        tm.to_csv(OUT / f"top_by_mass_{site}.csv", index=False)
        ids_b = tb["feature_id"].tolist()
        ids_m = tm["feature_id"].tolist()
        for k in (10, 20, 30):
            n_ov, n_u, ov = overlap_top(ids_b, ids_m, k)
            overlap_rows.append({"site": site, "top_k": k, "n_overlap": n_ov, "jaccard": n_ov / n_u if n_u else np.nan})
        print("  sum β_k err", beta_det_from_sum_err, "overlap@20", overlap_top(ids_b, ids_m, 20)[0], flush=True)

    primary = pd.DataFrame(primary_rows)
    primary.to_csv(OUT / "primary_clean_rerun.csv", index=False)
    pd.DataFrame(null_rows).to_csv(OUT / "null_summary_corrected_p.csv", index=False)
    pd.DataFrame(assert_rows).to_csv(OUT / "nullB_occupancy_assertions.csv", index=False)
    pd.DataFrame(fl_sum).to_csv(OUT / "feature_beta_sum_check.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(OUT / "mass_vs_beta_overlap.csv", index=False)

    # compare to previous primary
    old = pd.read_csv(BASE / "results" / "primary_site_summary_F4only.csv")
    cmp = primary.merge(old[["site", "delta_beta", "beta_det", "beta_both"]], on="site", suffixes=("_new", "_old"))
    cmp["delta_beta_diff"] = cmp["delta_beta_new"] - cmp["delta_beta_old"]
    cmp.to_csv(OUT / "compare_to_previous_primary.csv", index=False)
    print(cmp[["site", "delta_beta_new", "delta_beta_old", "delta_beta_diff", "slope_add_err", "pair_add_err"]].to_string(index=False))

    # plot beta-ranked heatmaps
    plot_beta_heatmaps()
    plot_nulls_relabel()
    meta = {
        "d_season": "unit-circle chord length in [0,2]; same as the monthly community workflow",
        "aggregation": "mean counts within month, then L1",
        "B_boot": B_BOOT,
        "B_null": B_NULL,
        "mc_p": "(1+exceedances)/(B+1), greater",
        "nullA_name": "trajectory_shift (not calendar-alignment isolation)",
        "nullB_name": "keep empirical detection mask; shuffle positive abundances",
    }
    (OUT / "ranking_metadata.json").write_text(json.dumps(meta, indent=2))
    print("DONE", OUT)


def plot_beta_heatmaps():
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))
    axes = axes.ravel()
    month_cols = [f"m{m:02d}" for m in range(1, 13)]
    im = None
    for ax, site in zip(axes, sites):
        df = pd.read_csv(OUT / f"top_by_beta_{site}.csv").head(20)
        mat = df[month_cols].to_numpy(dtype=float)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1, interpolation="nearest")
        ylab = []
        for _, r in df.iterrows():
            g = str(r.Genus) if pd.notna(r.Genus) else "unresolved"
            if g in ("nan", "None"):
                g = "unresolved"
            if len(g) > 18:
                g = g[:16] + "…"
            ylab.append(f"{int(r['rank'])}. {g}")
        ax.set_yticks(np.arange(len(df)))
        ax.set_yticklabels(ylab, fontsize=7)
        ax.set_xticks(np.arange(12))
        ax.set_xticklabels([str(m) for m in range(1, 13)], fontsize=7)
        ax.set_title(f"{LABELS[site]} — top20 by β_det,k", fontsize=10)
        ax.set_xlabel("Month")
    fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02, label="Detection frequency")
    fig.suptitle("Seasonal detection of top positive seasonal-slope contributors (within-site)", fontsize=11, y=0.995)
    fig.tight_layout(rect=[0, 0, 0.92, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig5_seasonal_slope_contributors.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"Fig5_seasonal_slope_contributors.{ext}", dpi=220, bbox_inches="tight")
    plt.close()


def plot_nulls_relabel():
    """Relabelled null figure using feature_ranking naming."""
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    kinds = ["trajectory_shift", "keep_detection_shuffle_abund"]
    titles = {
        "trajectory_shift": "Feature-wise trajectory-shift reference",
        "keep_detection_shuffle_abund": "Keep detection mask, shuffle abundances",
    }
    summary = pd.read_csv(OUT / "null_summary_corrected_p.csv")
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.8), sharey="row")
    for r, kind in enumerate(kinds):
        for c, site in enumerate(sites):
            ax = axes[r, c]
            vals = np.load(OUT / f"null_draws_{site}_{kind}.npy")
            row = summary[(summary.site == site) & (summary["null"] == kind)].iloc[0]
            ax.hist(vals, bins=18, color="#9bb0c1", edgecolor="white", density=True)
            ax.axvline(row.delta_beta_obs, color="#1f4e79", lw=2)
            ax.axvline(0, color="#888", lw=0.8, ls="--")
            if r == 0:
                ax.set_title(LABELS[site], fontsize=10)
            if c == 0:
                ax.set_ylabel(titles[kind] + "\ndensity", fontsize=7.5)
            ax.text(0.98, 0.95, f"{int(row.exceedances)}/{int(row.B)}\np+1={row.mc_p_greater_plus1:.3f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ddd", alpha=0.9))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    fig.suptitle("Structural references for intermittent Δβ (not mechanism tests)", fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig4_targeted_nulls.{ext}", dpi=220, bbox_inches="tight")
        fig.savefig(OUT / f"Fig4_targeted_nulls.{ext}", dpi=220, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
