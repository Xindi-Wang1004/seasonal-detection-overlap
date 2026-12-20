#!/usr/bin/env python3
"""Product-term bootstrap intervals and repeated equal-depth redraws:
1) Block-bootstrap intervals for product terms (opportunity/conditional/interaction)
2) Repeated equal-depth multinomial redraws (B=199) with monthly re-aggregation + occupancy reassignment
"""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd

from ols import ols_beta1  # noqa: E402

BASE = ROOT
OUT = BASE / "results" / "equal_depth"
OUT.mkdir(exist_ok=True)

from load_communities import (  # noqa: E402
    load_all, prepare, cell_pair_vectors, season_from_months,
    resample_indices_year_block, resample_indices_moving_block, _month_collapse,
)
from taxonomy import load_taxonomy  # noqa: E402
from bootstrap_tables import organelle_hits, filter_Xm  # noqa: E402
from product_terms import both_parts_arrays, product_decomposition  # noqa: E402
from sequencing_depth import site_raw_tables, rarefy_columns  # noqa: E402

RNG = np.random.default_rng(20261112)
B_BOOT = 499
B_DEPTH = 199
ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]


def product_terms_from_X(X, st, months, drop_self_idx=None):
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    dmat = season_from_months(months)
    d = dmat[iu]
    keep = np.ones(len(iu[0]), dtype=bool)
    if drop_self_idx is not None:
        keep = drop_self_idx[iu[0]] != drop_self_idx[iu[1]]
    D, p, a, d, n_both = D[keep], p[keep], a[keep], d[keep], n_both[keep]
    # require finite a (n_both>0); drop undefined pairs if any
    m = np.isfinite(a)
    if m.sum() < 10:
        return {
            "beta_D": np.nan, "term_opportunity": np.nan, "term_conditional": np.nan,
            "term_interaction": np.nan, "n_pairs_used": int(m.sum()),
            "frac_pairs_with_both": float(m.mean()) if len(m) else np.nan,
            "n_self_dropped": int((~keep).sum()) if drop_self_idx is not None else 0,
            "delta_beta": np.nan, "beta_det": np.nan, "beta_both": np.nan,
        }
    prod = product_decomposition(D[m], p[m], a[m], d[m], int(nI))
    cells, bc, iu2 = cell_pair_vectors(X, st)
    d2 = dmat[iu2]
    k2 = keep if drop_self_idx is None else (drop_self_idx[iu2[0]] != drop_self_idx[iu2[1]])
    bdet = ols_beta1(cells["D_intermittent_det"][k2], d2[k2])
    bboth = ols_beta1(cells["D_intermittent_both"][k2], d2[k2])
    return {
        "beta_D": prod["beta_D"],
        "term_opportunity": prod["term_opportunity"],
        "term_conditional": prod["term_conditional"],
        "term_interaction": prod["term_interaction"],
        "n_pairs_used": prod["n_pairs_used"],
        "frac_pairs_with_both": float(m.mean()),
        "n_self_dropped": int((~keep).sum()) if drop_self_idx is not None else 0,
        "delta_beta": bdet - bboth,
        "beta_det": bdet,
        "beta_both": bboth,
    }


def bootstrap_product(site, X, st, months, years, B=B_BOOT):
    obs = product_terms_from_X(X, st, months, drop_self_idx=None)
    keys = ["term_opportunity", "term_conditional", "term_interaction", "beta_D", "delta_beta"]
    store = {k: [] for k in keys}
    for _ in range(B):
        if site == "Fram_Strait":
            idx = resample_indices_moving_block(X.shape[0], 4, RNG)
        else:
            idx = resample_indices_year_block(years, RNG)
        sl = product_terms_from_X(X[idx], st, months[idx], drop_self_idx=idx)
        for k in keys:
            store[k].append(sl[k])
    row = {"site": site}
    for k in keys:
        arr = np.asarray(store[k], float)
        lo, hi = float(np.nanquantile(arr, 0.025)), float(np.nanquantile(arr, 0.975))
        q05, q95 = float(np.nanquantile(arr, 0.05)), float(np.nanquantile(arr, 0.95))
        meanb = float(np.nanmean(arr))
        point = float(obs[k])
        row[f"obs_{k}"] = point
        row[f"{k}_boot_mean"] = meanb
        row[f"{k}_boot_lo"] = lo
        row[f"{k}_boot_hi"] = hi
        row[f"{k}_q05"] = q05
        row[f"{k}_q95"] = q95
        row[f"{k}_bias"] = meanb - point
        row[f"{k}_point_inside"] = bool(lo <= point <= hi) if point == point else False
        row[f"{k}_frac_negative"] = float(np.nanmean(arr < 0))
        row[f"{k}_frac_positive"] = float(np.nanmean(arr > 0))
    row["B"] = B
    return row, obs, store


def delta_beta_pack(Xm, env):
    X, st, months, years, dates, yms = prepare(Xm, env)
    cells, bc, iu = cell_pair_vectors(X, st)
    d = season_from_months(months)[iu]
    bdet = ols_beta1(cells["D_intermittent_det"], d)
    bboth = ols_beta1(cells["D_intermittent_both"], d)
    prod = product_terms_from_X(X, st, months)
    return {
        "delta_beta": bdet - bboth,
        "beta_det": bdet,
        "beta_both": bboth,
        "n_months": X.shape[0],
        "n_intermittent": int((st == "intermittent").sum()),
        "term_opportunity": prod["term_opportunity"],
        "term_conditional": prod["term_conditional"],
        "term_interaction": prod["term_interaction"],
    }


def repeated_equal_depth(B=B_DEPTH):
    raw = site_raw_tables()
    sites_month = load_all("F4")
    summary_rows = []
    draw_rows = []
    for site in ORDER:
        print("=== equal-depth repeats", site, flush=True)
        asv, meta, id_col, date_col = raw[site]
        tax = load_taxonomy(site)
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        asv_f = asv.loc[[i for i in asv.index if str(i) not in drop_ids]].fillna(0.0)
        meta = meta.copy()
        meta["Date"] = pd.to_datetime(meta[date_col], errors="coerce")
        meta = meta.dropna(subset=["Date"])
        meta[id_col] = meta[id_col].astype(str)
        cols = [c for c in meta[id_col] if c in asv_f.columns]
        meta = meta[meta[id_col].isin(cols)].copy()
        mat0 = asv_f[cols]
        reads = mat0.sum(0).astype(float)
        reads = reads[reads > 0]
        d_target = int(max(1000, np.floor(np.quantile(reads, 0.10))))
        d_target = int(min(d_target, np.floor(np.quantile(reads, 0.25))))
        keep_cols = [c for c in cols if mat0[c].sum() >= d_target]
        mat = mat0[keep_cols]
        meta_k = meta[meta[id_col].isin(keep_cols)].copy()
        Xm0, env0 = sites_month[site]
        Xm_f = filter_Xm(Xm0, drop_ids)
        primary = delta_beta_pack(Xm_f, env0)
        dbs, opps, ints_ = [], [], []
        for b in range(B):
            rare = rarefy_columns(mat, d_target, RNG)
            meta_r = meta_k[meta_k[id_col].isin(rare.columns)].copy()
            Xm_r, env_r = _month_collapse(rare, meta_r, id_col, "Date")
            try:
                pack = delta_beta_pack(Xm_r, env_r)
            except Exception as e:
                print("  draw failed", b, e, flush=True)
                continue
            dbs.append(pack["delta_beta"])
            opps.append(pack["term_opportunity"])
            ints_.append(pack["term_interaction"])
            draw_rows.append({
                "site": site, "draw": b, "rarefy_depth": d_target,
                "n_samples": rare.shape[1], **{k: pack[k] for k in pack},
            })
            if (b + 1) % 50 == 0:
                print(f"  {b+1}/{B} median Δβ={np.median(dbs):.4f}", flush=True)
        dbs = np.asarray(dbs, float)
        opps = np.asarray(opps, float)
        ints_ = np.asarray(ints_, float)
        summary_rows.append({
            "site": site,
            "rarefy_depth": d_target,
            "n_samples_eligible": len(keep_cols),
            "n_samples_total": len(cols),
            "B_completed": int(len(dbs)),
            "delta_beta_primary": primary["delta_beta"],
            "delta_beta_median": float(np.nanmedian(dbs)),
            "delta_beta_q05": float(np.nanquantile(dbs, 0.05)),
            "delta_beta_q95": float(np.nanquantile(dbs, 0.95)),
            "frac_delta_beta_positive": float(np.nanmean(dbs > 0)),
            "opp_median": float(np.nanmedian(opps)),
            "opp_frac_negative": float(np.nanmean(opps < 0)),
            "int_median": float(np.nanmedian(ints_)),
            "int_frac_positive": float(np.nanmean(ints_ > 0)),
        })
        print(
            f"  Δβ median={np.nanmedian(dbs):.4f} "
            f"[{np.nanquantile(dbs,0.05):.4f},{np.nanquantile(dbs,0.95):.4f}] "
            f"pos={np.nanmean(dbs>0):.3f}; opp neg={np.nanmean(opps<0):.3f}; "
            f"int pos={np.nanmean(ints_>0):.3f}",
            flush=True,
        )
    pd.DataFrame(draw_rows).to_csv(OUT / "equal_depth_redraw_draws.csv", index=False)
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(OUT / "equal_depth_redraw_summary.csv", index=False)
    return summ


def main():
    print("=== product-term bootstrap ===", flush=True)
    sites = load_all("F4")
    boot_rows = []
    for site in ORDER:
        Xm, env = sites[site]
        tax = load_taxonomy(site)
        drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
        Xm_f = filter_Xm(Xm, drop_ids)
        X, st, months, years, dates, yms = prepare(Xm_f, env)
        print(site, "n_months", X.shape[0], "n_inter", int((st == "intermittent").sum()), flush=True)
        row, obs, store = bootstrap_product(site, X, st, months, years, B=B_BOOT)
        boot_rows.append(row)
        np.savez_compressed(
            OUT / f"product_boot_draws_{site}.npz",
            **{k: np.asarray(v, float) for k, v in store.items()},
        )
        print(
            f"  opp={obs['term_opportunity']:.4f} "
            f"[{row['term_opportunity_boot_lo']:.4f},{row['term_opportunity_boot_hi']:.4f}] "
            f"neg_frac={row['term_opportunity_frac_negative']:.3f}; "
            f"int={obs['term_interaction']:.4f} "
            f"[{row['term_interaction_boot_lo']:.4f},{row['term_interaction_boot_hi']:.4f}] "
            f"pos_frac={row['term_interaction_frac_positive']:.3f}",
            flush=True,
        )
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUT / "product_term_bootstrap.csv", index=False)
    print(boot[[
        "site", "obs_term_opportunity", "term_opportunity_boot_lo", "term_opportunity_boot_hi",
        "obs_term_interaction", "term_interaction_boot_lo", "term_interaction_boot_hi",
        "obs_term_conditional", "term_conditional_boot_lo", "term_conditional_boot_hi",
    ]].to_string(index=False), flush=True)

    print("=== repeated equal-depth ===", flush=True)
    summ = repeated_equal_depth(B=B_DEPTH)
    print(summ.to_string(index=False), flush=True)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
