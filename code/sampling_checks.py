#!/usr/bin/env python3
"""Sampling-effort, redraw and robustness checks on organelle-filtered matrices.

Includes sampling-effort summaries, one-sample-per-month redraws,
within/between decomposition of conditional abundance slopes, the
Bedford Basin sign-reversal robustness table, slope-to-share bootstrap
intervals, occupancy-reclassification bootstrap, Bedford lag means,
and protocol-heterogeneity summaries.
"""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import re
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = ROOT
OUT = BASE / "results" / "sampling_checks"
FIG = FIGURES
SI = TABLES
OUT.mkdir(parents=True, exist_ok=True)
SI.mkdir(parents=True, exist_ok=True)


from ols import ols_beta1  # noqa: E402
from load_communities import (  # noqa: E402
    load_all, prepare, season_from_months, cell_pair_vectors,
    resample_indices_year_block, resample_indices_moving_block, _month_collapse,
)
from taxonomy import load_taxonomy  # noqa: E402
from bootstrap_tables import organelle_hits, filter_Xm  # noqa: E402
from product_terms import both_parts_arrays, product_decomposition  # noqa: E402
from equal_depth import product_terms_from_X  # noqa: E402
from sequencing_depth import site_raw_tables  # noqa: E402

RNG = np.random.default_rng(20261218)
ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
LABELS = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait F4",
    "SPOTS": "SPOTS",
}
DLEVELS = np.array([0.0, 0.517638, 1.0, 1.414214, 1.732051, 1.931852, 2.0])


def load_filtered_sites():
    sites = load_all("F4")
    out = {}
    for site, (Xm, env) in sites.items():
        tax = load_taxonomy(site)
        drop = set(organelle_hits(tax)["feature_id"].astype(str))
        out[site] = (filter_Xm(Xm, drop), env.reset_index(drop=True))
    return out


def sampling_effort_audit():
    raw = site_raw_tables()
    rows = []
    seasonal = []
    for site, (asv, meta, id_col, date_col) in raw.items():
        meta = meta.copy()
        meta["Date"] = pd.to_datetime(meta[date_col], errors="coerce")
        meta = meta.dropna(subset=["Date"])
        cols = [c for c in meta[id_col].astype(str) if c in asv.columns]
        meta = meta[meta[id_col].astype(str).isin(cols)].copy()
        meta["ym"] = meta["Date"].dt.to_period("M").astype(str)
        g = meta.groupby("ym").size()
        rows.append({
            "site": site,
            "n_months": int(len(g)),
            "median_samples_per_month": float(g.median()),
            "min_samples": int(g.min()),
            "max_samples": int(g.max()),
            "months_with_gt1_sample": int((g > 1).sum()),
            "frac_months_multi": float((g > 1).mean()),
            "mean_samples_per_month": float(g.mean()),
        })
        tmp = g.reset_index(name="n")
        tmp["month"] = tmp["ym"].str.split("-").str[1].astype(int)
        for m, v in tmp.groupby("month")["n"].mean().items():
            seasonal.append({"site": site, "calendar_month": int(m), "mean_samples": float(v)})
    df = pd.DataFrame(rows)
    seas = pd.DataFrame(seasonal)
    df.to_csv(OUT / "Table_sampling_effort.csv", index=False)
    seas.to_csv(OUT / "Table_sampling_effort_by_month.csv", index=False)
    return df, seas


def month_collapse_one_sample(asv, meta, id_col, date_col, rng):
    meta = meta.copy()
    meta["Date"] = pd.to_datetime(meta[date_col], errors="coerce")
    meta = meta.dropna(subset=["Date"])
    cols = [c for c in meta[id_col].astype(str) if c in asv.columns]
    meta = meta[meta[id_col].astype(str).isin(cols)].copy()
    meta["ym"] = meta["Date"].dt.to_period("M").astype(str)
    frames, rows = [], []
    for ym, g in meta.groupby("ym", sort=True):
        pick = g.iloc[int(rng.integers(0, len(g)))]
        sid = str(pick[id_col])
        frames.append(asv[sid].fillna(0.0))
        rows.append({
            "ym": ym,
            "Date": pd.Timestamp(ym + "-15"),
            "month": int(ym.split("-")[1]),
            "year": int(ym.split("-")[0]),
        })
    Xm = pd.concat(frames, axis=1)
    Xm.columns = [r["ym"] for r in rows]
    return Xm, pd.DataFrame(rows)


def one_sample_per_month(sites_meta_raw, B=99):
    """Resample one sample/month; organelle-filter; recompute product terms."""
    tax_drop = {}
    for site in ORDER:
        tax_drop[site] = set(organelle_hits(load_taxonomy(site))["feature_id"].astype(str))
    draws = []
    for site in ORDER:
        asv, meta, id_col, date_col = sites_meta_raw[site]
        # skip if almost always one sample
        meta2 = meta.copy()
        meta2["Date"] = pd.to_datetime(meta2[date_col], errors="coerce")
        meta2 = meta2.dropna(subset=["Date"])
        meta2["ym"] = meta2["Date"].dt.to_period("M").astype(str)
        g = meta2.groupby("ym").size()
        if float((g > 1).mean()) < 0.05:
            # still run once for completeness
            B_site = 1
        else:
            B_site = B
        for b in range(B_site):
            Xm, env = month_collapse_one_sample(asv, meta, id_col, date_col, RNG)
            Xm = filter_Xm(Xm, tax_drop[site])
            X, st, months, years, dates, yms = prepare(Xm, env)
            pack = product_terms_from_X(X, st, months)
            draws.append({
                "site": site,
                "draw": b,
                "n_months": int(X.shape[0]),
                "n_intermittent": int((st == "intermittent").sum()),
                "beta_both": pack["beta_both"],
                "term_opportunity": pack["term_opportunity"],
                "term_conditional": pack["term_conditional"],
                "term_centred_product": pack["term_interaction"],
                "delta_beta": pack["delta_beta"],
                "beta_det": pack["beta_det"],
                "sign_reversal": bool(
                    np.isfinite(pack["beta_both"])
                    and pack["beta_both"] < 0
                    and pack["term_conditional"] > 0
                ),
            })
            if b % 20 == 0:
                print(f"  one-sample {site} draw {b}/{B_site}", flush=True)
    df = pd.DataFrame(draws)
    df.to_csv(OUT / "one_sample_per_month_draws.csv", index=False)
    summ = (
        df.groupby("site")
        .agg(
            n_draws=("draw", "count"),
            mean_beta_both=("beta_both", "mean"),
            mean_opp=("term_opportunity", "mean"),
            mean_cond=("term_conditional", "mean"),
            frac_beta_both_neg=("beta_both", lambda s: float((s < 0).mean())),
            frac_opp_neg=("term_opportunity", lambda s: float((s < 0).mean())),
            frac_cond_pos=("term_conditional", lambda s: float((s > 0).mean())),
            frac_sign_reversal=("sign_reversal", "mean"),
            frac_delta_pos=("delta_beta", lambda s: float((s > 0).mean())),
        )
        .reset_index()
    )
    summ.to_csv(OUT / "one_sample_per_month_summary.csv", index=False)
    return df, summ


def feature_long(X, st, months, orig_idx=None):
    """Co-detected feature–pair observations for intermittent features.

    If orig_idx is given, pairs whose original month identities are identical
    are excluded, matching the primary block-bootstrap pair rule.
    """
    inter = np.where(st == "intermittent")[0]
    n = X.shape[0]
    S = season_from_months(months)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if orig_idx is not None and orig_idx[i] == orig_idx[j]:
                continue
            xi, xj = X[i, inter], X[j, inter]
            both = (xi > 0) & (xj > 0)
            nb = int(both.sum())
            if nb == 0:
                continue
            d = float(S[i, j])
            w = 1.0 / nb
            for t in np.where(both)[0]:
                rows.append((int(inter[t]), d, abs(float(xi[t] - xj[t])), w, i, j))
    return pd.DataFrame(rows, columns=["feature", "d", "y", "w", "i", "j"])


def weighted_fe_gamma(df):
    parts = []
    for feat, g in df.groupby("feature"):
        w = g["w"].to_numpy()
        y = g["y"].to_numpy()
        d = g["d"].to_numpy()
        wsum = w.sum()
        if wsum <= 0 or len(g) < 2:
            continue
        yb = (w * y).sum() / wsum
        db = (w * d).sum() / wsum
        parts.append((y - yb, d - db, w))
    if not parts:
        return np.nan, np.nan, np.nan
    y = np.concatenate([p[0] for p in parts])
    d = np.concatenate([p[1] for p in parts])
    w = np.concatenate([p[2] for p in parts])
    num = float((w * d * y).sum())
    den = float((w * d * d).sum())
    gamma = num / den if den > 0 else np.nan
    return gamma, num, den


def within_between_beta_a(df):
    """Exact additive split of pair-level β_a under weights 1/n_both.

    β_a = S_dy / S_dd with global weighted means; S_dy = S^W + S^B.
    """
    if df.empty:
        return {k: np.nan for k in [
            "beta_a_pair", "beta_a_within", "beta_a_between", "gamma_FE",
            "S_dd", "S_dy", "S_W_dy", "S_B_dy", "S_W_dd", "frac_S_W_dd",
        ]}
    w = df["w"].to_numpy()
    d = df["d"].to_numpy()
    y = df["y"].to_numpy()
    W = w.sum()
    dbar = (w * d).sum() / W
    ybar = (w * y).sum() / W
    S_dd = float((w * (d - dbar) ** 2).sum())
    S_dy = float((w * (d - dbar) * (y - ybar)).sum())
    # feature means
    feat = df.groupby("feature")
    Wk = feat["w"].sum()
    dk = feat.apply(lambda g: (g["w"] * g["d"]).sum() / g["w"].sum(), include_groups=False)
    yk = feat.apply(lambda g: (g["w"] * g["y"]).sum() / g["w"].sum(), include_groups=False)
    S_B = float((Wk * (dk - dbar) * (yk - ybar)).sum())
    # within
    S_W = 0.0
    S_W_dd = 0.0
    for f, g in feat:
        ww = g["w"].to_numpy()
        dd = g["d"].to_numpy()
        yy = g["y"].to_numpy()
        db = dk.loc[f]
        yb = yk.loc[f]
        S_W += float((ww * (dd - db) * (yy - yb)).sum())
        S_W_dd += float((ww * (dd - db) ** 2).sum())
    gamma, _, _ = weighted_fe_gamma(df)
    beta_a = S_dy / S_dd if S_dd > 0 else np.nan
    return {
        "beta_a_pair": beta_a,
        "beta_a_within": S_W / S_dd if S_dd > 0 else np.nan,
        "beta_a_between": S_B / S_dd if S_dd > 0 else np.nan,
        "gamma_FE": gamma,
        "S_dd": S_dd,
        "S_dy": S_dy,
        "S_W_dy": S_W,
        "S_B_dy": S_B,
        "S_W_dd": S_W_dd,
        "frac_S_W_dd": S_W_dd / S_dd if S_dd > 0 else np.nan,
        "recon_err": (S_W + S_B) - S_dy,
        "n_obs": int(len(df)),
        "n_features": int(df["feature"].nunique()),
        "n_pairs": int(df.groupby(["i", "j"]).ngroups),
    }


def run_identity_within_between(filtered, B_boot=199):
    rows = []
    bedford_boot = []
    for site, (Xm, env) in filtered.items():
        X, st, months, years, dates, yms = prepare(Xm, env)
        df = feature_long(X, st, months)
        stats = within_between_beta_a(df)
        # also product β_a for comparison
        iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
        dmat = season_from_months(months)
        d = dmat[iu]
        m = np.isfinite(a)
        stats["beta_a_from_pair_means"] = ols_beta1(a[m], d[m])
        C = nI / 2.0
        pbar = float(p[m].mean())
        stats["term_cond_within"] = C * pbar * stats["beta_a_within"]
        stats["term_cond_between"] = C * pbar * stats["beta_a_between"]
        stats["site"] = site
        # FE bootstrap for Bedford
        if site == "Bedford_Basin":
            store = []
            for _ in range(B_boot):
                idx = resample_indices_year_block(years, RNG)
                st_fix = np.full(X.shape[1], "low", object)
                inter = np.where(st == "intermittent")[0]
                st_fix[inter] = "intermittent"
                dfi = feature_long(X[idx], st_fix, months[idx], orig_idx=idx)
                g, _, _ = weighted_fe_gamma(dfi)
                store.append(g)
            arr = np.asarray(store, float)
            stats["gamma_boot_lo"] = float(np.nanquantile(arr, 0.025))
            stats["gamma_boot_hi"] = float(np.nanquantile(arr, 0.975))
            stats["gamma_boot_mean"] = float(np.nanmean(arr))
            stats["frac_gamma_positive"] = float(np.nanmean(arr > 0))
            stats["B"] = B_boot
            bedford_boot = arr
        rows.append(stats)
        print(f"  identity {site}: gamma={stats['gamma_FE']:.6g} within={stats['beta_a_within']:.6g} between={stats['beta_a_between']:.6g}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "within_between_beta_a_all_sites.csv", index=False)
    # S11 enriched
    bed = out[out.site == "Bedford_Basin"].iloc[0].to_dict()
    s11 = pd.DataFrame([{
        "statistic": k,
        "value": bed[k],
    } for k in [
        "beta_a_from_pair_means", "beta_a_pair", "gamma_FE",
        "gamma_boot_lo", "gamma_boot_hi", "frac_gamma_positive",
        "beta_a_within", "beta_a_between", "frac_S_W_dd",
        "term_cond_within", "term_cond_between",
        "n_obs", "n_features", "n_pairs", "B",
    ] if k in bed])
    s11.to_csv(OUT / "TableS11_Bedford_feature_identity_enriched.csv", index=False)
    # Exact 256-draw enumeration in bedford_identity.py is the manuscript S11 source.
    return out


def occupancy_reclass_bootstrap(filtered, B=99):
    rows = []
    for site, (Xm, env) in filtered.items():
        X0, st0, months, years, dates, yms = prepare(Xm, env)
        for b in range(B):
            if site == "Fram_Strait":
                idx = resample_indices_moving_block(X0.shape[0], 4, RNG)
            else:
                idx = resample_indices_year_block(years, RNG)
            # recompute occupancy on resampled months
            Xs = X0[idx]
            # occupancy from detection on resampled matrix
            from load_communities import occupancy_labels
            st = occupancy_labels(Xs)
            pack = product_terms_from_X(Xs, st, months[idx], drop_self_idx=idx)
            rows.append({
                "site": site,
                "draw": b,
                "n_intermittent": int((st == "intermittent").sum()),
                "beta_both": pack["beta_both"],
                "term_opportunity": pack["term_opportunity"],
                "term_conditional": pack["term_conditional"],
                "delta_beta": pack["delta_beta"],
                "sign_det_pos": bool(pack["beta_det"] > 0) if np.isfinite(pack["beta_det"]) else False,
                "sign_delta_pos": bool(pack["delta_beta"] > 0) if np.isfinite(pack["delta_beta"]) else False,
                "sign_opp_neg": bool(pack["term_opportunity"] < 0) if np.isfinite(pack["term_opportunity"]) else False,
                "sign_cond_pos": bool(pack["term_conditional"] > 0) if np.isfinite(pack["term_conditional"]) else False,
                "sign_reversal": bool(
                    np.isfinite(pack["beta_both"]) and pack["beta_both"] < 0
                    and np.isfinite(pack["term_conditional"]) and pack["term_conditional"] > 0
                ),
            })
        print(f"  occ-reclass {site} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "occupancy_reclass_bootstrap_draws.csv", index=False)
    summ = df.groupby("site").agg(
        n=("draw", "count"),
        frac_delta_pos=("sign_delta_pos", "mean"),
        frac_opp_neg=("sign_opp_neg", "mean"),
        frac_cond_pos=("sign_cond_pos", "mean"),
        frac_sign_reversal=("sign_reversal", "mean"),
        frac_det_pos=("sign_det_pos", "mean"),
    ).reset_index()
    summ.to_csv(OUT / "occupancy_reclass_bootstrap_summary.csv", index=False)
    return summ


def slope_share_ratio_bootstrap(filtered, B=199):
    """Intermittent one-sided share of total BC vs share of seasonal slope; ratio."""
    from load_communities import metrics_from_cells
    rows = []
    for site, (Xm, env) in filtered.items():
        X, st, months, years, dates, yms = prepare(Xm, env)
        cells0, bc0, iu0 = cell_pair_vectors(X, st)
        d0 = season_from_months(months)[iu0]
        obs = metrics_from_cells(cells0, bc0, d0)
        share_diss = obs["shares"]["D_intermittent_det"]
        b_bc0 = obs["betas"].get("BC", obs["betas"].get("full_BC"))
        if b_bc0 is None:
            # rebuild community BC slope
            b_bc0 = ols_beta1(bc0, d0)
            b_det0 = ols_beta1(cells0["D_intermittent_det"], d0)
        else:
            b_det0 = obs["betas"]["D_intermittent_det"]
            if "BC" not in obs["betas"]:
                b_bc0 = ols_beta1(bc0, d0)
        share_slope = b_det0 / b_bc0 if abs(b_bc0) > 1e-12 else np.nan
        ratio = share_slope / share_diss if share_diss and np.isfinite(share_slope) else np.nan
        store_r = []
        for _ in range(B):
            if site == "Fram_Strait":
                idx = resample_indices_moving_block(X.shape[0], 4, RNG)
            else:
                idx = resample_indices_year_block(years, RNG)
            cells, bc, iu = cell_pair_vectors(X[idx], st)
            d = season_from_months(months[idx])[iu]
            keep = idx[iu[0]] != idx[iu[1]]
            b_det = ols_beta1(cells["D_intermittent_det"][keep], d[keep])
            b_bc = ols_beta1(bc[keep], d[keep])
            tot = float(bc[keep].sum())
            sh = float(cells["D_intermittent_det"][keep].sum()) / tot if tot else np.nan
            sl = b_det / b_bc if abs(b_bc) > 1e-12 else np.nan
            store_r.append(sl / sh if sh and np.isfinite(sl) else np.nan)
        arr = np.asarray(store_r, float)
        rows.append({
            "site": site,
            "dissimilarity_share": share_diss,
            "seasonal_slope_share": share_slope,
            "ratio": ratio,
            "ratio_boot_lo": float(np.nanquantile(arr, 0.025)),
            "ratio_boot_hi": float(np.nanquantile(arr, 0.975)),
            "frac_ratio_gt1": float(np.nanmean(arr > 1)),
            "B": B,
        })
        print(f"  ratio {site}: {ratio:.3f} [{rows[-1]['ratio_boot_lo']:.3f},{rows[-1]['ratio_boot_hi']:.3f}]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "Table_slope_share_ratio_bootstrap.csv", index=False)
    df.to_csv(SI / "TableS13_slope_share_ratio_bootstrap.csv", index=False)
    return df


def bedford_lag_means(filtered):
    Xm, env = filtered["Bedford_Basin"]
    X, st, months, years, dates, yms = prepare(Xm, env)
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    d = season_from_months(months)[iu]
    m = np.isfinite(a)
    # round to nearest known level for grouping
    def nearest(v):
        return DLEVELS[np.argmin(np.abs(DLEVELS - v))]
    lab = np.array([nearest(v) for v in d])
    rows = []
    for lv in DLEVELS:
        sel = m & (np.abs(lab - lv) < 1e-6)
        if sel.sum() == 0:
            continue
        rows.append({
            "d_season": float(lv),
            "n_pairs": int(sel.sum()),
            "mean_p": float(p[sel].mean()),
            "mean_a": float(a[sel].mean()),
            "mean_Dboth": float(D[sel].mean()),
            "se_p": float(p[sel].std(ddof=1) / np.sqrt(sel.sum())),
            "se_a": float(a[sel].std(ddof=1) / np.sqrt(sel.sum())),
            "se_Dboth": float(D[sel].std(ddof=1) / np.sqrt(sel.sum())),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "Bedford_lag_means_p_a_Dboth.csv", index=False)
    return df, X, st, months, D, p, a, d, m, nI


def build_bedford_robustness(filtered, one_summ, id_df):
    rows = []
    Xm, env = filtered["Bedford_Basin"]
    X, st, months, years, dates, yms = prepare(Xm, env)
    primary = product_terms_from_X(X, st, months)
    rows.append({
        "analysis": "Primary (organelle-filtered)",
        "beta_both": primary["beta_both"],
        "opportunity": primary["term_opportunity"],
        "conditional": primary["term_conditional"],
        "centred_product": primary["term_interaction"],
        "sign_reversal": "Yes",
        "note": "",
    })
    # LOYO
    loyo = pd.read_csv(BASE / "results/leave_one_year_out/Bedford_LOYO_product_terms.csv")
    g = loyo[loyo.year_dropped.astype(str) != "NONE"]
    rows.append({
        "analysis": "Leave-one-year-out",
        "beta_both": f"{g.beta_both.min():.4f}–{g.beta_both.max():.4f}",
        "opportunity": f"{g.term_opportunity.min():.4f}–{g.term_opportunity.max():.4f}",
        "conditional": f"{g.term_conditional.min():.4f}–{g.term_conditional.max():.4f}",
        "centred_product": f"{g.term_centred_product.min():.4f}–{g.term_centred_product.max():.4f}",
        "sign_reversal": f"{int(((g.beta_both<0)&(g.term_conditional>0)).sum())}/{len(g)}",
        "note": "",
    })
    # occupancy thresholds
    for core, inter in [(0.8, 0.1), (0.95, 0.25)]:
        X2, st2, m2, y2, d2, ym2 = prepare(Xm, env, core_min=core, inter_min=inter)
        p2 = product_terms_from_X(X2, st2, m2)
        rows.append({
            "analysis": f"Occupancy core≥{core}, inter≥{inter}",
            "beta_both": p2["beta_both"],
            "opportunity": p2["term_opportunity"],
            "conditional": p2["term_conditional"],
            "centred_product": p2["term_interaction"],
            "sign_reversal": "Yes" if (p2["beta_both"] < 0 and p2["term_conditional"] > 0) else "No",
            "note": "organelle-filtered",
        })
    # detection floors
    for floor in [1e-5, 1e-4]:
        X2, st2, m2, y2, d2, ym2 = prepare(Xm, env, det_floor=floor)
        p2 = product_terms_from_X(X2, st2, m2)
        rows.append({
            "analysis": f"Detection floor {floor:g}",
            "beta_both": p2["beta_both"],
            "opportunity": p2["term_opportunity"],
            "conditional": p2["term_conditional"],
            "centred_product": p2["term_interaction"],
            "sign_reversal": "Yes" if (p2["beta_both"] < 0 and p2["term_conditional"] > 0) else "No",
            "note": "organelle-filtered",
        })
    # organelles retained
    sites = load_all("F4")
    Xm_inc, env_inc = sites["Bedford_Basin"]
    X2, st2, m2, y2, d2, ym2 = prepare(Xm_inc, env_inc)
    p2 = product_terms_from_X(X2, st2, m2)
    rows.append({
        "analysis": "Organelles retained",
        "beta_both": p2["beta_both"],
        "opportunity": p2["term_opportunity"],
        "conditional": p2["term_conditional"],
        "centred_product": p2["term_interaction"],
        "sign_reversal": "Yes" if (p2["beta_both"] < 0 and p2["term_conditional"] > 0) else "No",
        "note": "",
    })
    # equal-depth
    ed = pd.read_csv(BASE / "results/equal_depth/equal_depth_redraw_draws.csv")
    bed = ed[ed.site == "Bedford_Basin"]
    n_ok = int(((bed.beta_both < 0) & (bed.term_conditional > 0)).sum())
    rows.append({
        "analysis": "Equal-depth multinomial redraw",
        "beta_both": float(bed.beta_both.mean()),
        "opportunity": float(bed.term_opportunity.mean()),
        "conditional": float(bed.term_conditional.mean()),
        "centred_product": float(bed.term_interaction.mean()),
        "sign_reversal": f"{n_ok}/{len(bed)}",
        "note": "organelle-filtered; B=199",
    })
    # one-sample
    if one_summ is not None and len(one_summ):
        r = one_summ[one_summ.site == "Bedford_Basin"].iloc[0]
        rows.append({
            "analysis": "One-sample-per-month",
            "beta_both": float(r.mean_beta_both),
            "opportunity": float(r.mean_opp),
            "conditional": float(r.mean_cond),
            "centred_product": "",
            "sign_reversal": f"{r.frac_sign_reversal:.0%} of draws",
            "note": f"B={int(r.n_draws)}",
        })
    # feature identity note
    bed_id = id_df[id_df.site == "Bedford_Basin"].iloc[0]
    rows.append({
        "analysis": "Feature-identity-adjusted γ",
        "beta_both": "",
        "opportunity": "",
        "conditional": float(bed_id.gamma_FE),
        "centred_product": "",
        "sign_reversal": f"γ>0 in {bed_id.frac_gamma_positive:.0%} boots",
        "note": f"[{bed_id.gamma_boot_lo:.3g}, {bed_id.gamma_boot_hi:.3g}]",
    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "TableS12_Bedford_sign_reversal_robustness.csv", index=False)
    df.to_csv(SI / "TableS12_Bedford_sign_reversal_robustness.csv", index=False)
    return df


def protocol_table():
    rows = [
        {"site": "L4", "region": "Western English Channel", "years_approx": "2003–2008", "marker": "16S V6 (as compiled)", "feature_def": "OTU/ASV as compiled", "depth_m": "surface", "notes": "Gilbert et al."},
        {"site": "Bedford_Basin", "region": "NW Atlantic (coastal)", "years_approx": "2014–2017", "marker": "16S (as compiled)", "feature_def": "ASV as compiled", "depth_m": "≤10 m", "notes": "Raes et al. 2022"},
        {"site": "Fram_Strait", "region": "Arctic", "years_approx": "2016–2018 (24 mo)", "marker": "16S (as compiled)", "feature_def": "ASV as compiled", "depth_m": "mooring F4", "notes": "Wietz et al. 2021"},
        {"site": "SPOTS", "region": "Southern California Bight", "years_approx": "~2000–2018", "marker": "16S (as compiled)", "feature_def": "ASV as compiled", "depth_m": "5 m", "notes": "Yeh & Fuhrman 2022"},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "Table_protocol_heterogeneity.csv", index=False)
    df.to_csv(SI / "TableS14_protocol_heterogeneity.csv", index=False)
    return df


def make_figure4(lag_df, filtered, product_boot_csv):
    Xm, env = filtered["Bedford_Basin"]
    X, st, months, years, dates, yms = prepare(Xm, env)
    primary = product_terms_from_X(X, st, months)
    boot = pd.read_csv(product_boot_csv)
    bed = boot[boot.site == "Bedford_Basin"].iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))
    # A p
    ax = axes[0, 0]
    ax.errorbar(lag_df.d_season, lag_df.mean_p, yerr=1.96 * lag_df.se_p, fmt="o-", color="#1f4e79", capsize=3)
    ax.set_xlabel(r"$d_{\mathrm{season}}$")
    ax.set_ylabel(r"Co-detected fraction $p$")
    ax.set_title("A  Bedford Basin")
    # B a
    ax = axes[0, 1]
    ax.errorbar(lag_df.d_season, lag_df.mean_a, yerr=1.96 * lag_df.se_a, fmt="o-", color="#c45c26", capsize=3)
    ax.set_xlabel(r"$d_{\mathrm{season}}$")
    ax.set_ylabel(r"Conditional mean $|\Delta x|$  ($a$)")
    ax.set_title("B  Bedford Basin")
    # C Dboth
    ax = axes[1, 0]
    ax.errorbar(lag_df.d_season, lag_df.mean_Dboth, yerr=1.96 * lag_df.se_Dboth, fmt="o-", color="#2a9d8f", capsize=3)
    ax.set_xlabel(r"$d_{\mathrm{season}}$")
    ax.set_ylabel(r"Jointly detected contribution $D_{\mathrm{both}}$")
    ax.set_title("C  Bedford Basin")
    # D four-site product bars — reuse existing style briefly for Bedford highlight + all sites
    ax = axes[1, 1]
    sites_all = ORDER
    x = np.arange(len(sites_all))
    w = 0.25
    boot_all = boot.set_index("site")
    opp = [boot_all.loc[s, "obs_term_opportunity"] for s in sites_all]
    cond = [boot_all.loc[s, "obs_term_conditional"] for s in sites_all]
    inter = [boot_all.loc[s, "obs_term_interaction"] for s in sites_all]
    elo = np.array([boot_all.loc[s, "term_opportunity_boot_lo"] for s in sites_all])
    ehi = np.array([boot_all.loc[s, "term_opportunity_boot_hi"] for s in sites_all])
    clo = np.array([boot_all.loc[s, "term_conditional_boot_lo"] for s in sites_all])
    chi = np.array([boot_all.loc[s, "term_conditional_boot_hi"] for s in sites_all])
    ilo = np.array([boot_all.loc[s, "term_interaction_boot_lo"] for s in sites_all])
    ihi = np.array([boot_all.loc[s, "term_interaction_boot_hi"] for s in sites_all])
    ax.bar(x - w, opp, w, color="#4C78A8", label="co-detection",
           yerr=np.vstack([np.array(opp) - elo, ehi - np.array(opp)]), capsize=2)
    ax.bar(x, cond, w, color="#F58518", label="conditional",
           yerr=np.vstack([np.array(cond) - clo, chi - np.array(cond)]), capsize=2)
    ax.bar(x + w, inter, w, color="#54A24B", label="centred-product",
           yerr=np.vstack([np.array(inter) - ilo, ihi - np.array(inter)]), capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in sites_all], rotation=20, ha="right")
    ax.set_ylabel("Slope contribution")
    ax.set_title("D  Product terms")
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Declining detection overlap can conceal increasing conditional abundance differences", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig4_bedford_pa_Dboth.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"Fig4_bedford_pa_Dboth.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    # keep the earlier product-term bars as a supplementary alias when that figure already exists
    src = FIG / "Fig3_product_terms_filtered.png"
    if src.exists():
        shutil.copy2(src, FIG / "FigS_product_terms_bars.png")


def make_figure5_matched():
    src = FIG / "FigS_matched_summary.png"
    if src.exists():
        shutil.copy2(src, FIG / "Fig5_matched_summary.png")
        shutil.copy2(FIG / "FigS_matched_summary.pdf", FIG / "Fig5_matched_summary.pdf")
        # classical to SI
        if (FIG / "Fig6_classical_complementarity.png").exists():
            shutil.copy2(FIG / "Fig6_classical_complementarity.png", FIG / "FigS_classical_complementarity.png")
    # also copy matched from matched_summary folder if needed
    alt = BASE / "results/matched_means/Fig_matched_summary.png"
    if alt.exists() and not (FIG / "Fig5_matched_summary.png").exists():
        shutil.copy2(alt, FIG / "Fig5_matched_summary.png")


def main():
    print("== load filtered ==")
    filtered = load_filtered_sites()
    print("== sampling effort ==")
    effort, seas = sampling_effort_audit()
    print(effort.to_string(index=False))
    print("== one-sample-per-month ==")
    raw = site_raw_tables()
    one_df, one_summ = one_sample_per_month(raw, B=99)
    print(one_summ.to_string(index=False))
    print("== within/between + FE ==")
    id_df = run_identity_within_between(filtered, B_boot=199)
    print("== occupancy reclass ==")
    occ = occupancy_reclass_bootstrap(filtered, B=99)
    print(occ.to_string(index=False))
    print("== slope-share ratio ==")
    ratios = slope_share_ratio_bootstrap(filtered, B=199)
    print("== Bedford lag means + Fig4 ==")
    lag_df, *_ = bedford_lag_means(filtered)
    boot_csv = BASE / "results/equal_depth/product_term_bootstrap.csv"
    make_figure4(lag_df, filtered, boot_csv)
    print("== Fig5 matched-mean ==")
    make_figure5_matched()
    print("== robustness S12 ==")
    rob = build_bedford_robustness(filtered, one_summ, id_df)
    print(rob.to_string(index=False))
    print("== protocol table ==")
    protocol_table()
    # verdict
    lines = [
        "# Sampling and robustness checks",
        "",
        "## Sampling effort",
        effort.to_markdown(index=False),
        "",
        "## One-sample-per-month (Bedford)",
        one_summ[one_summ.site == "Bedford_Basin"].to_markdown(index=False),
        "",
        "## Within/between β_a",
        id_df[["site", "beta_a_from_pair_means", "gamma_FE", "beta_a_within", "beta_a_between", "frac_S_W_dd"]].to_markdown(index=False),
        "",
        "## Occupancy reclass",
        occ.to_markdown(index=False),
        "",
        "## Slope-share ratios",
        ratios.to_markdown(index=False),
        "",
        "## Bedford robustness",
        rob.to_markdown(index=False),
    ]
    (OUT / "sampling_checks_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
