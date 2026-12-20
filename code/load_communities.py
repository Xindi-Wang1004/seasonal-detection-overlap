#!/usr/bin/env python3
"""Build monthly communities and compute organelle-inclusive summaries."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import re
import sys
import numpy as np
import pandas as pd

from ols import ols_beta1, COMP_KEYS, LABELS  # noqa: E402

BASE = ROOT
EXT = DATA
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

SHARE_FLOOR = 0.02
RNG = np.random.default_rng(20261112)
B_BOOT = 499
B_NULL = 999


def season_from_months(months: np.ndarray) -> np.ndarray:
    n = len(months)
    ang = 2 * np.pi * (months.astype(float) - 1.0) / 12.0
    xy = np.column_stack([np.sin(ang), np.cos(ang)])
    S = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        S[i, j] = S[j, i] = np.linalg.norm(xy[i] - xy[j])
    return S


def elapsed_from_dates(dates) -> np.ndarray:
    n = len(dates)
    t = pd.to_datetime(dates).to_numpy().astype("datetime64[D]").astype(float)
    E = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        E[i, j] = E[j, i] = abs(t[i] - t[j])
    return E


def occupancy_labels(X: np.ndarray, core_min=0.90, inter_min=0.20) -> np.ndarray:
    occ = (X > 0).mean(0)
    st = np.full(X.shape[1], "low", object)
    st[occ >= core_min] = "core"
    st[(occ >= inter_min) & (occ < core_min)] = "intermittent"
    return st


def cell_pair_vectors(X: np.ndarray, st: np.ndarray):
    n, p = X.shape
    iu = np.triu_indices(n, 1)
    out = {k: np.zeros(len(iu[0])) for k in COMP_KEYS}
    idx = {g: np.where(st == g)[0] for g in ("core", "intermittent", "low")}
    for a, (i, j) in enumerate(zip(iu[0], iu[1])):
        xi, xj = X[i], X[j]
        dp = 0.5 * np.abs(xi - xj)
        both = (xi > 0) & (xj > 0)
        det = (xi > 0) ^ (xj > 0)
        for g, ix in idx.items():
            if len(ix) == 0:
                continue
            dpi = dp[ix]
            out[f"D_{g}_both"][a] = dpi[both[ix]].sum()
            out[f"D_{g}_det"][a] = dpi[det[ix]].sum()
    bc = sum(out[k] for k in COMP_KEYS)
    return out, bc, iu


def metrics_from_cells(cells, bc, d_season, elapsed=None):
    shares = {k: float(cells[k].sum() / bc.sum()) if bc.sum() > 0 else np.nan for k in COMP_KEYS}
    betas = {k: ols_beta1(cells[k], d_season) for k in COMP_KEYS}
    elig = [k for k in COMP_KEYS if shares[k] >= SHARE_FLOOR]
    if not elig:
        cM = cS = None
        beta_diff = M_diff = np.nan
    else:
        cM = max(elig, key=lambda k: shares[k])
        cS = max(elig, key=lambda k: betas[k])
        beta_diff = betas[cS] - betas[cM]
        M_diff = shares[cM] - shares[cS]
    dbeta = betas["D_intermittent_det"] - betas["D_intermittent_both"]
    partial = {}
    if elapsed is not None:
        for k in ("D_intermittent_det", "D_intermittent_both"):
            Y = cells[k]
            A = np.column_stack([np.ones(len(Y)), d_season, elapsed])
            coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
            partial[k] = float(coef[1])
        partial["delta_beta_partial_elapsed"] = partial["D_intermittent_det"] - partial["D_intermittent_both"]
    return {
        "shares": shares,
        "betas": betas,
        "c_M": None if cM is None else LABELS[cM],
        "c_S": None if cS is None else LABELS[cS],
        "delta_beta": float(dbeta),
        "beta_inter_det": float(betas["D_intermittent_det"]),
        "beta_inter_both": float(betas["D_intermittent_both"]),
        "beta_inter_total": float(betas["D_intermittent_det"] + betas["D_intermittent_both"]),
        "beta_cS_minus_beta_cM": float(beta_diff) if cM is not None else np.nan,
        "M_cM_minus_M_cS": float(M_diff) if cM is not None else np.nan,
        **partial,
    }


def _month_collapse(asv, meta, id_col, date_col):
    meta = meta.copy()
    meta["Date"] = pd.to_datetime(meta[date_col], errors="coerce")
    meta = meta.dropna(subset=["Date"])
    cols = [c for c in meta[id_col].astype(str) if c in asv.columns]
    meta = meta[meta[id_col].astype(str).isin(cols)].copy()
    meta["ym"] = meta["Date"].dt.to_period("M").astype(str)
    X = asv[cols].fillna(0.0)
    frames, rows = [], []
    for ym, g in meta.groupby("ym", sort=True):
        c = g[id_col].astype(str).tolist()
        frames.append(X[c].mean(axis=1))
        rows.append({"ym": ym, "Date": pd.Timestamp(ym + "-15"), "month": int(ym.split("-")[1]), "year": int(ym.split("-")[0])})
    Xm = pd.concat(frames, axis=1)
    Xm.columns = [r["ym"] for r in rows]
    return Xm, pd.DataFrame(rows)


def load_all(fram_mooring="F4"):
    sites = {}
    d = DATA / "L4"
    sites["L4"] = _month_collapse(pd.read_csv(d / "ASV_table.csv", index_col=0), pd.read_csv(d / "Metadata.csv"), "SampleID", "Date")
    d = EXT / "Bedford_Basin"
    meta = pd.read_csv(d / "Metadata.csv")
    depth = pd.to_numeric(meta.get("Depth"), errors="coerce")
    meta = meta[(depth.isna()) | (depth <= 10)].copy()
    sites["Bedford_Basin"] = _month_collapse(pd.read_csv(d / "ASV_table.csv", index_col=0), meta, "SampleID", "Date_Merge")
    d = EXT / "Fram_Strait"
    meta = pd.read_csv(d / "Metadata.csv")
    if fram_mooring is not None:
        meta = meta[meta["mooring"].astype(str) == fram_mooring].copy()
    sites["Fram_Strait"] = _month_collapse(pd.read_csv(d / "ASV_table.csv", index_col=0), meta, "SampleID", "date")
    d = EXT / "SPOTS"
    asv = pd.read_csv(d / "filt_merged_table.csv", index_col=0)
    col_dates = {}
    for c in asv.columns:
        m = re.search(r"(20\d{2})-(\d{2})-(\d{2})", str(c))
        if m:
            col_dates[c] = pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    ym_to_cols = {}
    for c, dt in col_dates.items():
        ym_to_cols.setdefault(f"{dt.year}-{dt.month:02d}", []).append(c)
    yms = sorted(ym_to_cols)
    frames, rows = [], []
    for ym in yms:
        frames.append(asv[ym_to_cols[ym]].fillna(0.0).mean(axis=1))
        rows.append({"ym": ym, "Date": pd.Timestamp(ym + "-15"), "month": int(ym.split("-")[1]), "year": int(ym.split("-")[0])})
    Xm = pd.concat(frames, axis=1)
    Xm.columns = yms
    sites["SPOTS"] = (Xm, pd.DataFrame(rows))
    return sites


def prepare(Xm, env, core_min=0.90, inter_min=0.20, det_floor=0.0):
    Xraw = Xm.fillna(0.0).to_numpy(dtype=float).T
    keep = (Xraw > 0).sum(0) >= 2
    Xraw = Xraw[:, keep]
    s = Xraw.sum(1, keepdims=True)
    s[s == 0] = 1.0
    X = Xraw / s
    if det_floor > 0:
        X = X.copy()
        X[X <= det_floor] = 0.0
        s2 = X.sum(1, keepdims=True)
        s2[s2 == 0] = 1.0
        X = X / s2
    st = occupancy_labels(X, core_min=core_min, inter_min=inter_min)
    return X, st, env["month"].to_numpy(), env["year"].to_numpy(), env["Date"], env["ym"].to_numpy()


def year_blocks(years):
    return [np.where(years == y)[0] for y in np.unique(years)]


def resample_indices_year_block(years, rng):
    blocks = year_blocks(years)
    pick = rng.integers(0, len(blocks), size=len(blocks))
    return np.concatenate([blocks[i] for i in pick])


def resample_indices_moving_block(n, block_len, rng):
    block_len = max(1, int(block_len))
    starts = rng.integers(0, n, size=int(np.ceil(n / block_len)) + 2)
    idx = []
    for s0 in starts:
        idx.extend(int((s0 + k) % n) for k in range(block_len))
        if len(idx) >= n:
            break
    return np.asarray(idx[:n], dtype=int)


def dseason_bin_means(d_season, det, both):
    # round to known chord levels
    levels = np.array([0.0, 0.517638, 1.0, 1.414214, 1.732051, 1.931852, 2.0])
    # map each pair to nearest level
    idx = np.abs(d_season[:, None] - levels[None, :]).argmin(1)
    rows = []
    for i, lev in enumerate(levels):
        m = idx == i
        if m.sum() == 0:
            continue
        rows.append({
            "d_season": lev,
            "n_pairs": int(m.sum()),
            "mean_det": float(det[m].mean()),
            "mean_both": float(both[m].mean()),
            "mean_inter_total": float((det[m] + both[m]).mean()),
        })
    return pd.DataFrame(rows)


def point_metrics(Xm, env, **prep_kw):
    X, st, months, years, dates, yms = prepare(Xm, env, **prep_kw)
    S = season_from_months(months)
    E = elapsed_from_dates(dates)
    cells, bc, iu = cell_pair_vectors(X, st)
    obs = metrics_from_cells(cells, bc, S[iu], E[iu])
    n_core = int((st == "core").sum())
    n_inter = int((st == "intermittent").sum())
    n_low = int((st == "low").sum())
    return {
        "n_months": X.shape[0],
        "n_features": X.shape[1],
        "n_core": n_core,
        "n_intermittent": n_inter,
        "n_low": n_low,
        "n_pairs": len(iu[0]),
        **{k: obs[k] for k in (
            "delta_beta", "beta_inter_det", "beta_inter_both", "beta_inter_total",
            "delta_beta_partial_elapsed", "c_M", "c_S",
            "beta_cS_minus_beta_cM", "M_cM_minus_M_cS",
        )},
        "_pack": (X, st, months, years, dates, cells, bc, iu, S, E, obs),
    }


def bootstrap_delta(Xm, env, scheme="year_block", block_len=4, B=B_BOOT, **prep_kw):
    X, st, months, years, dates, yms = prepare(Xm, env, **prep_kw)
    n = X.shape[0]
    vals = []
    for _ in range(B):
        if scheme == "year_block":
            idx = resample_indices_year_block(years, RNG)
        else:
            idx = resample_indices_moving_block(n, block_len, RNG)
        Xb = X[idx]
        mb = months[idx]
        cells_b, bc_b, iu_b = cell_pair_vectors(Xb, st)
        Sb = season_from_months(mb)
        m = metrics_from_cells(cells_b, bc_b, Sb[iu_b])
        vals.append(m["delta_beta"])
    vals = np.asarray(vals)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)), float(vals.mean())


def null_N1(Xm, env, B=B_NULL, **prep_kw):
    X, st, months, years, dates, yms = prepare(Xm, env, **prep_kw)
    cells, bc, iu = cell_pair_vectors(X, st)
    obs = metrics_from_cells(cells, bc, season_from_months(months)[iu])
    month_pool = months.copy()
    nulls = []
    for _ in range(B):
        mb = RNG.permutation(month_pool)
        Sb = season_from_months(mb)
        m = metrics_from_cells(cells, bc, Sb[iu])
        nulls.append(m["delta_beta"])
    nulls = np.asarray(nulls)
    return obs["delta_beta"], float(nulls.mean()), float(np.quantile(nulls, 0.025)), float(np.quantile(nulls, 0.975)), float((np.abs(nulls) >= abs(obs["delta_beta"])).mean())


def main():
    # ---- primary: Fram F4-only vs mixed ----
    sites_f4 = load_all("F4")
    sites_mixed = load_all(None)
    compare = []
    for label, sites in [("F4_only", sites_f4), ("F4_plus_HGIV_mixed_months", sites_mixed)]:
        Xm, env = sites["Fram_Strait"]
        m = point_metrics(Xm, env)
        compare.append({"fram_filter": label, "n_months": m["n_months"], "n_features": m["n_features"],
                        "delta_beta": m["delta_beta"], "beta_det": m["beta_inter_det"], "beta_both": m["beta_inter_both"],
                        "c_M": m["c_M"], "c_S": m["c_S"]})
    pd.DataFrame(compare).to_csv(OUT / "fram_F4_vs_mixed.csv", index=False)
    print(pd.DataFrame(compare).to_string(index=False))

    # ---- primary table all sites F4-only ----
    primary_rows = []
    bin_rows = []
    packs = {}
    for site, (Xm, env) in sites_f4.items():
        print("primary", site, flush=True)
        m = point_metrics(Xm, env)
        pack = m.pop("_pack")
        packs[site] = pack
        X, st, months, years, dates, cells, bc, iu, S, E, obs = pack
        if site == "Fram_Strait":
            lo, hi, meanb = bootstrap_delta(Xm, env, scheme="moving_block", block_len=4)
            scheme, blen = "moving_block", 4
        else:
            lo, hi, meanb = bootstrap_delta(Xm, env, scheme="year_block")
            scheme, blen = "year_block", np.nan
        dobs, nmean, nlo, nhi, npval = null_N1(Xm, env)
        primary_rows.append({
            "site": site,
            "n_months": m["n_months"],
            "n_features": m["n_features"],
            "n_core": m["n_core"],
            "n_intermittent": m["n_intermittent"],
            "n_low": m["n_low"],
            "n_pairs": m["n_pairs"],
            "beta_det": m["beta_inter_det"],
            "beta_both": m["beta_inter_both"],
            "beta_inter_total": m["beta_inter_total"],
            "delta_beta": m["delta_beta"],
            "two_delta_beta": 2 * m["delta_beta"],
            "delta_beta_partial_elapsed": m["delta_beta_partial_elapsed"],
            "boot_scheme": scheme,
            "boot_block_len": blen,
            "delta_beta_boot_lo": lo,
            "delta_beta_boot_hi": hi,
            "delta_beta_boot_mean": meanb,
            "null_N1_mean": nmean,
            "null_N1_lo": nlo,
            "null_N1_hi": nhi,
            "null_N1_p_abs": npval,
            "c_M": m["c_M"],
            "c_S": m["c_S"],
            "c_M_equals_c_S": m["c_M"] == m["c_S"],
            "beta_cS_minus_beta_cM": m["beta_cS_minus_beta_cM"],
            "M_cM_minus_M_cS": m["M_cM_minus_M_cS"],
        })
        db = dseason_bin_means(S[iu], cells["D_intermittent_det"], cells["D_intermittent_both"])
        db.insert(0, "site", site)
        bin_rows.append(db)
    primary = pd.DataFrame(primary_rows)
    primary.to_csv(OUT / "primary_site_summary_F4only.csv", index=False)
    bins = pd.concat(bin_rows, ignore_index=True)
    bins.to_csv(OUT / "dseason_bin_means_F4only.csv", index=False)
    print(primary[["site", "delta_beta", "delta_beta_boot_lo", "delta_beta_boot_hi", "c_M", "c_S"]].to_string(index=False))

    # ---- sensitivities: occupancy ----
    occ_rows = []
    for core, inter in [(0.90, 0.20), (0.80, 0.10), (0.95, 0.25)]:
        for site, (Xm, env) in sites_f4.items():
            m = point_metrics(Xm, env, core_min=core, inter_min=inter)
            m.pop("_pack", None)
            occ_rows.append({"site": site, "core_min": core, "inter_min": inter, **{k: m[k] for k in (
                "delta_beta", "beta_inter_det", "beta_inter_both", "n_intermittent", "c_M", "c_S")}})
    pd.DataFrame(occ_rows).to_csv(OUT / "sensitivity_occupancy.csv", index=False)

    # ---- detection floor ----
    det_rows = []
    for floor in [0.0, 1e-5, 1e-4]:
        for site, (Xm, env) in sites_f4.items():
            m = point_metrics(Xm, env, det_floor=floor)
            m.pop("_pack", None)
            det_rows.append({"site": site, "det_floor": floor, **{k: m[k] for k in (
                "delta_beta", "beta_inter_det", "beta_inter_both", "n_intermittent")}})
    pd.DataFrame(det_rows).to_csv(OUT / "sensitivity_detection_floor.csv", index=False)

    # ---- Fram block length ----
    Xm, env = sites_f4["Fram_Strait"]
    block_rows = []
    for bl in [3, 4, 6]:
        lo, hi, meanb = bootstrap_delta(Xm, env, scheme="moving_block", block_len=bl, B=B_BOOT)
        m = point_metrics(Xm, env)
        block_rows.append({"block_len": bl, "delta_beta": m["delta_beta"], "boot_lo": lo, "boot_hi": hi, "boot_mean": meanb})
        print("Fram block", bl, lo, hi, flush=True)
    pd.DataFrame(block_rows).to_csv(OUT / "sensitivity_fram_block.csv", index=False)

    # ---- aggregation sensitivity already exists; recompute point for F4-only mean vs L1-first ----
    agg_rows = []
    for site, (Xm, env) in sites_f4.items():
        # mean-then-L1 already primary
        m1 = point_metrics(Xm, env)
        m1.pop("_pack", None)
        # L1 each raw sample then monthly mean: rebuild from loaders is heavy; approximate on monthly matrix:
        # interpret Xm columns as already monthly means of counts -> L1-first on months is same path.
        # For true L1-first need sample-level. Reuse existing aggregation_sensitivity for L4/Bedford/SPOTS;
        # for Fram F4-only compute sample-level.
        agg_rows.append({"site": site, "mode": "mean_counts_then_L1", "delta_beta": m1["delta_beta"],
                         "beta_det": m1["beta_inter_det"], "beta_both": m1["beta_inter_both"]})
    # Fram F4 sample-level L1-first
    d = EXT / "Fram_Strait"
    asv = pd.read_csv(d / "ASV_table.csv", index_col=0)
    meta = pd.read_csv(d / "Metadata.csv")
    meta = meta[meta["mooring"].astype(str) == "F4"].copy()
    meta["Date"] = pd.to_datetime(meta["date"])
    cols = [c for c in meta["SampleID"].astype(str) if c in asv.columns]
    Xraw = asv[cols].fillna(0.0).to_numpy(dtype=float).T
    s = Xraw.sum(1, keepdims=True); s[s == 0] = 1
    Xl1 = Xraw / s
    # map back to monthly mean of relative abundances
    meta = meta[meta["SampleID"].astype(str).isin(cols)].copy()
    meta["ym"] = meta["Date"].dt.to_period("M").astype(str)
    # align order of cols
    Xl1_df = pd.DataFrame(Xl1.T, index=asv.index, columns=cols)
    frames, rows = [], []
    for ym, g in meta.groupby("ym", sort=True):
        c = g["SampleID"].astype(str).tolist()
        frames.append(Xl1_df[c].mean(axis=1))
        rows.append({"ym": ym, "Date": pd.Timestamp(ym + "-15"), "month": int(ym.split("-")[1]), "year": int(ym.split("-")[0])})
    Xm2 = pd.concat(frames, axis=1)
    Xm2.columns = [r["ym"] for r in rows]
    # renormalize months
    Xmat = Xm2.fillna(0.0).to_numpy(dtype=float).T
    keep = (Xmat > 0).sum(0) >= 2
    Xmat = Xmat[:, keep]
    s = Xmat.sum(1, keepdims=True); s[s == 0] = 1
    Xmat = Xmat / s
    env2 = pd.DataFrame(rows)
    st = occupancy_labels(Xmat)
    S = season_from_months(env2["month"].to_numpy())
    cells, bc, iu = cell_pair_vectors(Xmat, st)
    obs = metrics_from_cells(cells, bc, S[iu])
    agg_rows.append({"site": "Fram_Strait", "mode": "L1_each_sample_then_month_mean", "delta_beta": obs["delta_beta"],
                     "beta_det": obs["beta_inter_det"], "beta_both": obs["beta_inter_both"]})
    # attach previous aggregation_sensitivity for other sites
    old = pd.read_csv(BASE / "results" / "aggregation_l1_first.csv")
    for _, r in old[old.site != "Fram_Strait"].iterrows():
        agg_rows.append({"site": r.site, "mode": r["mode"], "delta_beta": r.delta_beta, "beta_det": r.beta_det, "beta_both": r.beta_both})
    pd.DataFrame(agg_rows).to_csv(OUT / "sensitivity_aggregation.csv", index=False)

    print("DONE", OUT)


if __name__ == "__main__":
    main()
