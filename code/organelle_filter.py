#!/usr/bin/env python3
"""Exclude chloroplast and mitochondria features and recompute the primary contrasts."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import re
import sys
import numpy as np
import pandas as pd

from ols import ols_beta1, COMP_KEYS, LABELS  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "organelle_filter"
OUT.mkdir(exist_ok=True)

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months, occupancy_labels,
    resample_indices_year_block, resample_indices_moving_block, SHARE_FLOOR,
)
from taxonomy import load_taxonomy  # noqa: E402
from cell_partition import incidence_metrics, pred_delta  # noqa: E402
from bootstrap_tables import organelle_hits  # noqa: E402

RNG = np.random.default_rng(20261112)
B_BOOT = 499
PAT = re.compile(r"chloroplast|mitochondr", re.I)


def organelle_mask(tax: pd.DataFrame) -> pd.Series:
    m = pd.Series(False, index=tax.index)
    for c in tax.columns:
        if c == "feature_id":
            continue
        m = m | tax[c].astype(str).str.contains(PAT, na=False)
    return m


def filter_Xm(Xm: pd.DataFrame, drop_ids: set) -> pd.DataFrame:
    keep = [i for i in Xm.index if str(i) not in drop_ids]
    return Xm.loc[keep]


def metrics_pack(Xm, env):
    X, st, months, years, dates, yms = prepare(Xm, env)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    bdet = ols_beta1(cells["D_intermittent_det"], d)
    bboth = ols_beta1(cells["D_intermittent_both"], d)
    delta_bc, beta_bc = pred_delta(bc, d)
    delta_det, _ = pred_delta(cells["D_intermittent_det"], d)
    # leaders
    shares = {k: float(cells[k].sum() / bc.sum()) for k in COMP_KEYS}
    betas = {k: ols_beta1(cells[k], d) for k in COMP_KEYS}
    elig = [k for k in COMP_KEYS if shares[k] >= SHARE_FLOOR]
    cM = LABELS[max(elig, key=lambda k: shares[k])] if elig else None
    cS = LABELS[max(elig, key=lambda k: betas[k])] if elig else None
    inter = np.where(st == "intermittent")[0]
    jac, sor = incidence_metrics(X, inter, iu)
    # conditional a
    Xi = X[:, inter]
    a = np.full(len(iu[0]), np.nan)
    for t, (i, j) in enumerate(zip(iu[0], iu[1])):
        both = (Xi[i] > 0) & (Xi[j] > 0)
        if both.any():
            a[t] = float(np.abs(Xi[i][both] - Xi[j][both]).mean())
    m = np.isfinite(a)
    return {
        "n_months": X.shape[0],
        "n_features": X.shape[1],
        "n_intermittent": int(len(inter)),
        "n_years": int(len(np.unique(years))),
        "n_pairs": int(len(d)),
        "beta_det": bdet,
        "beta_both": bboth,
        "delta_beta": bdet - bboth,
        "beta_jaccard": ols_beta1(jac, d),
        "beta_sorensen": ols_beta1(sor, d),
        "beta_conditional_a": ols_beta1(a[m], d[m]) if m.sum() > 3 else np.nan,
        "inter_det_share": shares["D_intermittent_det"],
        "inter_det_frac_fitted_BC_slope": (2 * bdet) / (2 * beta_bc) if beta_bc != 0 else np.nan,
        # equivalent: delta_det/delta_bc since linear
        "inter_det_frac_fitted_BC_delta0to2": delta_det / delta_bc if delta_bc != 0 else np.nan,
        "c_M": cM,
        "c_S": cS,
        "_pack": (X, st, months, years, cells, bc, iu, d, jac, sor, a),
    }


def bootstrap_incidence(site, pack, B=B_BOOT):
    X, st, months, years, cells, bc, iu, d, jac, sor, a = pack
    n = X.shape[0]
    inter = np.where(st == "intermittent")[0]
    vals = {k: [] for k in ["delta_beta", "beta_jaccard", "beta_sorensen", "beta_conditional_a", "beta_det", "beta_both"]}
    for _ in range(B):
        if site == "Fram_Strait":
            idx = resample_indices_moving_block(n, 4, RNG)
        else:
            idx = resample_indices_year_block(years, RNG)
        Xb = X[idx]
        mb = months[idx]
        # occupancy fixed from original st
        cellsb, bcb, iub = cell_pair_vectors(Xb, st)
        db = season_from_months(mb)[iub]
        bdet = ols_beta1(cellsb["D_intermittent_det"], db)
        bboth = ols_beta1(cellsb["D_intermittent_both"], db)
        jacb, sorb = incidence_metrics(Xb, inter, iub)
        Xi = Xb[:, inter]
        ab = np.full(len(iub[0]), np.nan)
        for t, (i, j) in enumerate(zip(iub[0], iub[1])):
            both = (Xi[i] > 0) & (Xi[j] > 0)
            if both.any():
                ab[t] = float(np.abs(Xi[i][both] - Xi[j][both]).mean())
        mm = np.isfinite(ab)
        vals["delta_beta"].append(bdet - bboth)
        vals["beta_det"].append(bdet)
        vals["beta_both"].append(bboth)
        vals["beta_jaccard"].append(ols_beta1(jacb, db))
        vals["beta_sorensen"].append(ols_beta1(sorb, db))
        vals["beta_conditional_a"].append(ols_beta1(ab[mm], db[mm]) if mm.sum() > 3 else np.nan)
    out = {}
    for k, v in vals.items():
        arr = np.asarray(v, float)
        out[f"{k}_lo"] = float(np.nanquantile(arr, 0.025))
        out[f"{k}_hi"] = float(np.nanquantile(arr, 0.975))
        out[f"{k}_mean"] = float(np.nanmean(arr))
    return out


def top_beta_taxonomy(Xm, env, tax, topn=20):
    from feature_ranking import feature_level_betas
    X, st, months, years, dates, yms = prepare(Xm, env)
    # feature ids after prepare
    Xraw = Xm.fillna(0.0)
    keep = (Xraw.to_numpy(dtype=float) > 0).sum(1) >= 2
    ids = Xraw.index.astype(str).to_numpy()[keep]
    fl = feature_level_betas(X, st, months, ids)
    order = fl["order_beta"]
    tax_idx = tax.drop_duplicates("feature_id").set_index(tax.drop_duplicates("feature_id")["feature_id"].astype(str))
    rows = []
    pos_sum = float(fl["betas"][fl["betas"] > 0].sum()) or np.nan
    n_org = 0
    for rank, t in enumerate(order[:topn], 1):
        if fl["betas"][t] <= 0:
            continue
        j = fl["inter_idx"][t]
        fid = str(ids[j])
        rec = {
            "rank": rank,
            "feature_id": fid,
            "beta_det_k": float(fl["betas"][t]),
            "frac_pos_beta": float(fl["betas"][t] / pos_sum) if pos_sum else np.nan,
        }
        if fid in tax_idx.index:
            for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
                rec[c] = tax_idx.loc[fid, c] if c in tax_idx.columns else np.nan
            blob = " ".join(str(rec.get(c, "")) for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"])
            if PAT.search(blob):
                n_org += 1
                rec["organelle_flag"] = True
            else:
                rec["organelle_flag"] = False
        else:
            for c in ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]:
                rec[c] = np.nan
            rec["organelle_flag"] = False
        rows.append(rec)
    return pd.DataFrame(rows), n_org, len(rows)


def main():
    sites = load_all("F4")
    compare_rows = []
    incidence_rows = []
    drop_summary = []
    for site, (Xm, env) in sites.items():
        print("===", site, flush=True)
        tax = load_taxonomy(site)
        org = organelle_mask(tax)
        drop_ids = set(tax.loc[org, "feature_id"].astype(str))
        # how many in current table
        in_table = [i for i in Xm.index.astype(str) if i in drop_ids]
        drop_summary.append({
            "site": site,
            "n_tax_organelle": int(org.sum()),
            "n_in_count_table": len(in_table),
            "n_features_raw": Xm.shape[0],
        })
        # with organelles (primary previous)
        m_with = metrics_pack(Xm, env)
        # without
        Xm_f = filter_Xm(Xm, drop_ids)
        m_wo = metrics_pack(Xm_f, env)
        # top contributors organelle contamination under with
        top_with, n_org_top, n_top = top_beta_taxonomy(Xm, env, tax, 20)
        top_with["site"] = site
        top_with["filter"] = "with_organelles"
        top_wo, n_org_top_f, n_top_f = top_beta_taxonomy(Xm_f, env, tax, 20)
        top_wo["site"] = site
        top_wo["filter"] = "no_organelles"
        top_with.to_csv(OUT / f"top20_beta_{site}_with.csv", index=False)
        top_wo.to_csv(OUT / f"top20_beta_{site}_filtered.csv", index=False)

        print("  bootstrap filtered incidence", flush=True)
        boot = bootstrap_incidence(site, m_wo["_pack"], B=B_BOOT)

        for tag, m in [("with_organelles", m_with), ("no_organelles", m_wo)]:
            compare_rows.append({
                "site": site,
                "filter": tag,
                **{k: m[k] for k in m if k != "_pack"},
                "n_organelle_in_top20_beta": n_org_top if tag == "with_organelles" else n_org_top_f,
            })
        incidence_rows.append({
            "site": site,
            "filter": "no_organelles",
            "beta_jaccard": m_wo["beta_jaccard"],
            "beta_sorensen": m_wo["beta_sorensen"],
            "beta_conditional_a": m_wo["beta_conditional_a"],
            "delta_beta": m_wo["delta_beta"],
            **boot,
        })
        print(
            f"  delta_with={m_with['delta_beta']:.4f} delta_wo={m_wo['delta_beta']:.4f} "
            f"org_top20={n_org_top}/{n_top} -> {n_org_top_f}/{n_top_f}",
            flush=True,
        )

    pd.DataFrame(drop_summary).to_csv(OUT / "organelle_drop_summary.csv", index=False)
    cmp = pd.DataFrame(compare_rows)
    cmp.to_csv(OUT / "primary_with_vs_without_organelles.csv", index=False)
    inc = pd.DataFrame(incidence_rows)
    inc.to_csv(OUT / "incidence_bootstrap_filtered.csv", index=False)

    # wide primary filtered table for manuscript
    prim = cmp[cmp["filter"] == "no_organelles"].copy()
    prim.to_csv(OUT / "primary_filtered_summary.csv", index=False)
    print("\n=== COMPARE Δβ ===")
    print(cmp.pivot(index="site", columns="filter", values="delta_beta").to_string())
    print("\n=== FILTERED PRIMARY ===")
    cols = ["site", "delta_beta", "beta_det", "beta_both", "beta_jaccard", "beta_sorensen",
            "beta_conditional_a", "inter_det_frac_fitted_BC_delta0to2", "c_M", "c_S",
            "n_organelle_in_top20_beta"]
    print(prim[cols].to_string(index=False))
    fram_rows = []
    for label, mooring in [("F4_only", "F4"), ("F4_plus_HGIV_mixed_months", None)]:
        Xm, env = load_all(mooring)["Fram_Strait"]
        tax = load_taxonomy("Fram_Strait")
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        m = metrics_pack(filter_Xm(Xm, drop_ids), env)
        fram_rows.append({
            "fram_filter": label,
            "organelles": "excluded",
            "n_months": m["n_months"],
            "n_features": m["n_features"],
            "delta_beta": m["delta_beta"],
            "beta_det": m["beta_det"],
            "beta_both": m["beta_both"],
        })
    pd.DataFrame(fram_rows).to_csv(OUT / "fram_F4_vs_mixed_filtered.csv", index=False)

    print("\n=== filtered incidence CIs ===")
    print(inc[["site", "beta_jaccard", "beta_jaccard_lo", "beta_jaccard_hi",
               "beta_sorensen", "beta_sorensen_lo", "beta_sorensen_hi",
               "beta_conditional_a", "beta_conditional_a_lo", "beta_conditional_a_hi",
               "delta_beta", "delta_beta_lo", "delta_beta_hi"]].to_string(index=False))
    print("DONE", OUT)


if __name__ == "__main__":
    main()
