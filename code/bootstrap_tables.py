#!/usr/bin/env python3
"""Organelle-removal audit, self-identity-excluded bootstrap intervals, and structural references."""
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
OUT = BASE / "results" / "bootstrap"
OUT.mkdir(exist_ok=True)
FIG = FIGURES

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months,
    resample_indices_year_block, resample_indices_moving_block,
)
from taxonomy import (  # noqa: E402
    load_taxonomy, null_phase_shift, null_keep_detection_shuffle_abund, delta_beta_from_X,
)
from cell_partition import incidence_metrics  # noqa: E402

RNG = np.random.default_rng(20261112)
B_BOOT = 499
B_REF = 199
# Explicit rule: case-insensitive chloroplast OR mitochondri* (mitochondria/on/al)
ORGANELLE_RE = re.compile(r"chloroplast|mitochondri", re.IGNORECASE)


def organelle_hits(tax: pd.DataFrame):
    """Return per-feature match audit."""
    rows = []
    fields = [c for c in tax.columns if c != "feature_id"]
    for _, r in tax.iterrows():
        matched = []
        snippets = []
        for c in fields:
            val = r[c]
            if pd.isna(val):
                continue
            s = str(val)
            if ORGANELLE_RE.search(s):
                matched.append(c)
                snippets.append(f"{c}={s}")
        if matched:
            rows.append({
                "feature_id": str(r["feature_id"]),
                "matched_fields": ";".join(matched),
                "matched_strings": " | ".join(snippets),
                "has_chloroplast": bool(re.search(r"chloroplast", " ".join(snippets), re.I)),
                "has_mitochondri": bool(re.search(r"mitochondri", " ".join(snippets), re.I)),
            })
    return pd.DataFrame(rows)


def filter_Xm(Xm, drop_ids: set):
    keep = [i for i in Xm.index if str(i) not in drop_ids]
    return Xm.loc[keep]


def slopes_from_X(X, st, months, drop_self_idx=None):
    """Compute all Table1/3 slopes on one matrix. If drop_self_idx provided, drop pairs with equal original ids."""
    cells, bc, iu = cell_pair_vectors(X, st)
    dmat = season_from_months(months)
    d = dmat[iu]
    keep = np.ones(len(iu[0]), dtype=bool)
    if drop_self_idx is not None:
        keep = drop_self_idx[iu[0]] != drop_self_idx[iu[1]]
    d = d[keep]
    det = cells["D_intermittent_det"][keep]
    both = cells["D_intermittent_both"][keep]
    inter = np.where(st == "intermittent")[0]
    # rebuild iu subset for incidence
    iu0, iu1 = iu[0][keep], iu[1][keep]
    jac = np.zeros(len(iu0))
    sor = np.zeros(len(iu0))
    Xi = (X[:, inter] > 0).astype(float)
    a = np.full(len(iu0), np.nan)
    Xa = X[:, inter]
    for t, (i, j) in enumerate(zip(iu0, iu1)):
        a1, a2 = Xi[i], Xi[j]
        bothp = (a1 > 0) & (a2 > 0)
        union = (a1 > 0) | (a2 > 0)
        only1 = (a1 > 0) & (a2 == 0)
        only2 = (a1 == 0) & (a2 > 0)
        b = float(bothp.sum())
        u = float(union.sum())
        o1, o2 = float(only1.sum()), float(only2.sum())
        jac[t] = 1.0 - (b / u if u > 0 else 1.0)
        den = 2 * b + o1 + o2
        sor[t] = (o1 + o2) / den if den > 0 else 0.0
        if bothp.any():
            a[t] = float(np.abs(Xa[i][bothp] - Xa[j][bothp]).mean())
    m = np.isfinite(a)
    bdet = ols_beta1(det, d)
    bboth = ols_beta1(both, d)
    bjac = ols_beta1(jac, d)
    bsor = ols_beta1(sor, d)
    ba = ols_beta1(a[m], d[m]) if m.sum() > 3 else np.nan
    return {
        "beta_det": bdet,
        "beta_both": bboth,
        "delta_beta": bdet - bboth,
        "beta_jaccard": bjac,
        "beta_sorensen": bsor,
        "beta_conditional_a": ba,
        "pred_delta_jac_0to2": 2 * bjac,
        "pred_delta_sor_0to2": 2 * bsor,
        "pred_delta_a_0to2": 2 * ba if ba == ba else np.nan,
        "n_pairs_used": int(keep.sum()),
        "n_self_dropped": int((~keep).sum()) if drop_self_idx is not None else 0,
    }


def bootstrap_site(site, X, st, months, years, B=B_BOOT):
    """Bootstrap with occupancy fixed; exclude self-identity pairs after duplicate draws."""
    n = X.shape[0]
    obs = slopes_from_X(X, st, months, drop_self_idx=None)
    keys = ["delta_beta", "beta_jaccard", "beta_sorensen", "beta_conditional_a", "beta_det", "beta_both"]
    store = {k: [] for k in keys}
    n_self = []
    for _ in range(B):
        if site == "Fram_Strait":
            idx = resample_indices_moving_block(n, 4, RNG)
        else:
            idx = resample_indices_year_block(years, RNG)
        Xb = X[idx]
        mb = months[idx]
        sl = slopes_from_X(Xb, st, mb, drop_self_idx=idx)
        for k in keys:
            store[k].append(sl[k])
        n_self.append(sl["n_self_dropped"])
    out = {"site": site, **{f"obs_{k}": obs[k] for k in keys}}
    out.update({
        "obs_pred_delta_jac_0to2": obs["pred_delta_jac_0to2"],
        "obs_pred_delta_sor_0to2": obs["pred_delta_sor_0to2"],
        "obs_pred_delta_a_0to2": obs["pred_delta_a_0to2"],
        "mean_self_pairs_dropped": float(np.mean(n_self)),
    })
    for k in keys:
        arr = np.asarray(store[k], float)
        lo, hi = float(np.nanquantile(arr, 0.025)), float(np.nanquantile(arr, 0.975))
        meanb = float(np.nanmean(arr))
        out[f"{k}_boot_mean"] = meanb
        out[f"{k}_boot_lo"] = lo
        out[f"{k}_boot_hi"] = hi
        out[f"{k}_bias"] = meanb - float(obs[k])
        out[f"{k}_point_inside_interval"] = bool(lo <= obs[k] <= hi)
    return out, obs


def run_references(site, X, months, B=B_REF):
    obs_db, _, _ = delta_beta_from_X(X, months)
    rows = []
    draws = {}
    for kind, fn in [
        ("keep_detection", null_keep_detection_shuffle_abund),
        ("trajectory_shift", null_phase_shift),
    ]:
        vals = []
        for _ in range(B):
            Xn = fn(X, months, RNG)
            db, _, _ = delta_beta_from_X(Xn, months)
            vals.append(db)
        vals = np.asarray(vals, float)
        draws[kind] = vals
        exceed = int(np.sum(vals >= obs_db))
        rows.append({
            "site": site,
            "reference": kind,
            "delta_beta_obs": obs_db,
            "ref_mean": float(vals.mean()),
            "ref_q05": float(np.quantile(vals, 0.05)),
            "ref_q95": float(np.quantile(vals, 0.95)),
            "exceedances": exceed,
            "B": B,
            "mc_upper_tail": (1 + exceed) / (B + 1),
            "frac_ref_positive": float(np.mean(vals > 0)),
        })
        np.save(OUT / f"ref_draws_{site}_{kind}.npy", vals)
    return pd.DataFrame(rows), draws, obs_db


def plot_fig4(summary, draws_by_site):
    sites = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
    kinds = ["keep_detection", "trajectory_shift"]
    titles = {
        "keep_detection": "Keep detection, shuffle abundances",
        "trajectory_shift": "Feature-wise trajectory shifts",
    }
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.6), sharey="row")
    for r, kind in enumerate(kinds):
        for c, site in enumerate(sites):
            ax = axes[r, c]
            vals = draws_by_site[site][kind]
            ax.hist(vals, bins=20, color="#4C78A8", alpha=0.85, edgecolor="white", lw=0.3)
            obs = float(summary[(summary.site == site) & (summary.reference == kind)].delta_beta_obs.iloc[0])
            ax.axvline(obs, color="#E45756", lw=1.5, label="observed")
            ax.axvline(float(np.mean(vals)), color="0.2", lw=1.0, ls="--", label="ref mean")
            if r == 0:
                ax.set_title(site.replace("_", " "), fontsize=10)
            if c == 0:
                ax.set_ylabel(titles[kind] + "\nΔβ", fontsize=8)
            if r == 1:
                ax.set_xlabel("Δβ")
            if r == 0 and c == 3:
                ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Organelle-filtered structural references (B=199)", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "Fig4_filtered_references.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "Fig4_targeted_nulls.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "Fig4_targeted_nulls.pdf", bbox_inches="tight")
    fig.savefig(FIG / "FigS6_structural_references.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "FigS6_structural_references.pdf", bbox_inches="tight")
    plt.close(fig)


def check_cyano_retained(tax, drop_ids):
    """Confirm Synechococcus/Prochlorococcus not removed solely as organelles."""
    rows = []
    for _, r in tax.iterrows():
        blob = " ".join(str(r.get(c, "")) for c in tax.columns)
        if re.search(r"Synechococcus|Prochlorococcus", blob, re.I):
            fid = str(r["feature_id"])
            rows.append({
                "feature_id": fid,
                "dropped_as_organelle": fid in drop_ids,
                "Genus": r.get("Genus", np.nan),
                "Order": r.get("Order", np.nan),
                "Class": r.get("Class", np.nan),
            })
    return pd.DataFrame(rows)


def main():
    sites = load_all("F4")
    audit_all = []
    drop_sum = []
    boot_rows = []
    ref_rows = []
    draws_by_site = {}
    cyano_rows = []

    for site, (Xm, env) in sites.items():
        print("====", site, flush=True)
        tax = load_taxonomy(site)
        hits = organelle_hits(tax)
        hits["site"] = site
        hits.to_csv(OUT / f"organelle_removal_{site}.csv", index=False)
        audit_all.append(hits)
        drop_ids = set(hits["feature_id"].astype(str))
        # boundary: Cyanobacteriia with chloroplast string
        boundary = hits[hits["matched_strings"].str.contains("Cyanobacteriia|chloroplast", case=False, na=False)]
        drop_sum.append({
            "site": site,
            "regex": r"(?i)chloroplast|mitochondri",
            "n_tax_rows": len(tax),
            "n_removed": len(drop_ids),
            "n_chloroplast_flag": int(hits["has_chloroplast"].sum()) if len(hits) else 0,
            "n_mitochondri_flag": int(hits["has_mitochondri"].sum()) if len(hits) else 0,
            "n_in_count_table": int(sum(str(i) in drop_ids for i in Xm.index)),
            "n_boundary_cyano_chloro_string": int(len(boundary)),
        })
        cy = check_cyano_retained(tax, drop_ids)
        cy["site"] = site
        cyano_rows.append(cy)

        Xm_f = filter_Xm(Xm, drop_ids)
        X, st, months, years, dates, yms = prepare(Xm_f, env)
        print("  bootstrap (exclude self-identity pairs)", flush=True)
        boot, obs = bootstrap_site(site, X, st, months, years, B=B_BOOT)
        boot_rows.append(boot)
        print(
            f"  jac obs={obs['beta_jaccard']:.4f} interval=[{boot['beta_jaccard_boot_lo']:.4f},{boot['beta_jaccard_boot_hi']:.4f}] "
            f"inside={boot['beta_jaccard_point_inside_interval']} bias={boot['beta_jaccard_bias']:.4f}",
            flush=True,
        )
        print(
            f"  dβ obs={obs['delta_beta']:.4f} interval=[{boot['delta_beta_boot_lo']:.4f},{boot['delta_beta_boot_hi']:.4f}] "
            f"inside={boot['delta_beta_point_inside_interval']}",
            flush=True,
        )

        print("  structural references B=199", flush=True)
        ref, draws, obs_db = run_references(site, X, months, B=B_REF)
        ref_rows.append(ref)
        draws_by_site[site] = draws
        for _, r in ref.iterrows():
            print(f"  {r.reference}: obs={r.delta_beta_obs:.4f} mean={r.ref_mean:.4f} exceed={r.exceedances}/{r.B}", flush=True)

    audit = pd.concat(audit_all, ignore_index=True)
    audit.to_csv(OUT / "organelle_removal_all.csv", index=False)
    pd.DataFrame(drop_sum).to_csv(OUT / "organelle_filter_summary.csv", index=False)
    pd.concat(cyano_rows, ignore_index=True).to_csv(OUT / "synecho_prochloro_retention_check.csv", index=False)
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT / "table3_bootstrap_consistent.csv", index=False)
    ref_df = pd.concat(ref_rows, ignore_index=True)
    ref_df.to_csv(OUT / "table4_filtered_references.csv", index=False)
    plot_fig4(ref_df, draws_by_site)

    print("\n=== BOOTSTRAP INSIDE? ===")
    print(boot_df[["site", "obs_beta_jaccard", "beta_jaccard_boot_lo", "beta_jaccard_boot_hi",
                   "beta_jaccard_point_inside_interval", "beta_jaccard_bias",
                   "obs_delta_beta", "delta_beta_boot_lo", "delta_beta_boot_hi",
                   "delta_beta_point_inside_interval"]].to_string(index=False))
    print("\n=== REFERENCES ===")
    print(ref_df.to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
