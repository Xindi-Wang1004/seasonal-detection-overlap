#!/usr/bin/env python3
"""Bedford Basin leave-one-year-out product terms and feature-identity-adjusted abundance slopes."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
from numpy.linalg import lstsq

BASE = ROOT
OUT = BASE / "results" / "leave_one_year_out"
OUT.mkdir(parents=True, exist_ok=True)


from load_communities import load_all, prepare, season_from_months  # noqa: E402
from taxonomy import load_taxonomy  # noqa: E402
from bootstrap_tables import organelle_hits, filter_Xm  # noqa: E402
from equal_depth import product_terms_from_X  # noqa: E402
from ols import ols_beta1  # noqa: E402

SITE = "Bedford_Basin"
RNG = np.random.default_rng(20261218)


def ols_coef(y, X):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < X.shape[1] + 5:
        return None
    coef, *_ = lstsq(X[m], y[m], rcond=None)
    return coef, m


def feature_identity_adjusted(X, st, months, B_year=199, orig_idx=None):
    """Descriptive: |x_ik-x_jk| ~ feature FE + gamma * d_season, weight 1/n_both.

    Year-block bootstrap on months for gamma uncertainty (coarse).
    If orig_idx is given, pairs whose original month identities are identical
    are excluded.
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
            d = S[i, j]
            w = 1.0 / nb
            idxs = np.where(both)[0]
            for t in idxs:
                k = int(inter[t])
                rows.append((k, d, abs(float(xi[t] - xj[t])), w, i, j))
    if not rows:
        return {"gamma": np.nan, "n_obs": 0}
    df = pd.DataFrame(rows, columns=["feature", "d", "absdiff", "w", "i", "j"])
    # demean within feature (weighted)
    gammas = []
    # closed form for weighted FE: within-feature demean then weighted OLS on d
    parts = []
    for feat, g in df.groupby("feature"):
        w = g["w"].to_numpy()
        y = g["absdiff"].to_numpy()
        d = g["d"].to_numpy()
        wsum = w.sum()
        if wsum <= 0 or len(g) < 2:
            continue
        yb = (w * y).sum() / wsum
        db = (w * d).sum() / wsum
        parts.append(pd.DataFrame({
            "y": y - yb,
            "d": d - db,
            "w": w,
            "i": g["i"].to_numpy(),
            "j": g["j"].to_numpy(),
        }))
    if not parts:
        return {"gamma": np.nan, "n_obs": len(df)}
    Z = pd.concat(parts, ignore_index=True)
    # weighted OLS through origin: gamma = sum(w d y)/sum(w d^2)
    num = float((Z["w"] * Z["d"] * Z["y"]).sum())
    den = float((Z["w"] * Z["d"] * Z["d"]).sum())
    gamma = num / den if den > 0 else np.nan

    # year-block bootstrap: resample months, rebuild
    years = None  # filled by caller via months index mapping externally if needed
    return {
        "gamma_point": gamma,
        "n_obs": int(len(df)),
        "n_features_used": int(df["feature"].nunique()),
        "n_pairs_with_both": int(df.groupby(["i", "j"]).ngroups),
        "mean_absdiff": float(df["absdiff"].mean()),
        "raw_beta_a_unweighted_pairs": ols_beta1(
            # pair-level a for comparison
            np.array([
                float(np.abs(X[i, inter][(X[i, inter] > 0) & (X[j, inter] > 0)] -
                      X[j, inter][(X[i, inter] > 0) & (X[j, inter] > 0)]).mean())
                if (((X[i, inter] > 0) & (X[j, inter] > 0)).sum() > 0) else np.nan
                for i in range(n) for j in range(i + 1, n)
            ]),
            np.array([S[i, j] for i in range(n) for j in range(i + 1, n)]),
        ),
    }


def feature_identity_boot(X, st, months, years, B=199):
    obs = feature_identity_adjusted(X, st, months)
    store = []
    from load_communities import resample_indices_year_block
    for _ in range(B):
        idx = resample_indices_year_block(years, RNG)
        # occupancy fixed from full-series st on original features — use prepare-like slice
        # Keep intermittent set fixed: restrict to inter columns of original st
        inter = np.where(st == "intermittent")[0]
        Xs = X[idx][:, :]
        # recompute labels would change set; for identity FE we keep intermittent columns fixed
        st_fix = np.full(X.shape[1], "low", object)
        st_fix[inter] = "intermittent"
        # months labels from resampled
        try:
            g = feature_identity_adjusted(Xs, st_fix, months[idx], orig_idx=idx)
            store.append(g.get("gamma_point", np.nan))
        except Exception:
            store.append(np.nan)
    arr = np.asarray(store, float)
    obs["gamma_boot_lo"] = float(np.nanquantile(arr, 0.025)) if np.isfinite(arr).any() else np.nan
    obs["gamma_boot_hi"] = float(np.nanquantile(arr, 0.975)) if np.isfinite(arr).any() else np.nan
    obs["gamma_boot_mean"] = float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan
    obs["frac_gamma_positive"] = float(np.nanmean(arr > 0)) if np.isfinite(arr).any() else np.nan
    obs["B"] = B
    return obs


def loyo_product(Xm, env):
    env = env.reset_index(drop=True)
    years = sorted(int(y) for y in env["year"].unique())
    X, st, months, years_arr, dates, yms = prepare(Xm, env)
    full = product_terms_from_X(X, st, months)
    rows = [{
        "analysis": "full_series",
        "year_dropped": "NONE",
        "n_months": int(X.shape[0]),
        "beta_both": full["beta_both"],
        "term_opportunity": full["term_opportunity"],
        "term_conditional": full["term_conditional"],
        "term_centred_product": full["term_interaction"],
        "delta_beta": full["delta_beta"],
        "beta_det": full["beta_det"],
    }]
    for y_drop in years:
        keep = env["year"].to_numpy() != y_drop
        if int(keep.sum()) < 12:
            continue
        env_k = env.loc[keep].reset_index(drop=True)
        Xm_k = Xm.loc[:, env_k["ym"].tolist()]
        Xk, stk, monthsk, yearsk, datesk, ymsk = prepare(Xm_k, env_k)
        pk = product_terms_from_X(Xk, stk, monthsk)
        rows.append({
            "analysis": "leave_one_year_out",
            "year_dropped": int(y_drop),
            "n_months": int(Xk.shape[0]),
            "beta_both": pk["beta_both"],
            "term_opportunity": pk["term_opportunity"],
            "term_conditional": pk["term_conditional"],
            "term_centred_product": pk["term_interaction"],
            "delta_beta": pk["delta_beta"],
            "beta_det": pk["beta_det"],
        })
    return pd.DataFrame(rows), X, st, months, years_arr


def main():
    sites = load_all("F4")
    Xm, env = sites[SITE]
    tax = load_taxonomy(SITE)
    drop_ids = set(organelle_hits(tax)["feature_id"].astype(str))
    Xm_f = filter_Xm(Xm, drop_ids)

    loyo, X, st, months, years = loyo_product(Xm_f, env)
    loyo.to_csv(OUT / "Bedford_LOYO_product_terms.csv", index=False)

    # sign stability among LOYO folds
    g = loyo[loyo.year_dropped != "NONE"]
    stab = {
        "n_years": int(len(g)),
        "frac_beta_both_neg": float((g.beta_both < 0).mean()),
        "frac_opp_neg": float((g.term_opportunity < 0).mean()),
        "frac_cond_pos": float((g.term_conditional > 0).mean()),
        "frac_centred_pos": float((g.term_centred_product > 0).mean()),
        "all_sign_reversal_pattern": bool(
            ((g.beta_both < 0) & (g.term_opportunity < 0) & (g.term_conditional > 0)).all()
        ),
    }
    pd.DataFrame([stab]).to_csv(OUT / "Bedford_LOYO_sign_stability.csv", index=False)

    ident = feature_identity_boot(X, st, months, years, B=199)
    pd.DataFrame([ident]).to_csv(OUT / "Bedford_feature_identity_adjusted.csv", index=False)

    # markdown verdict
    lines = [
        "# Bedford Basin leave-one-year-out product terms and feature-identity adjustment",
        "",
        "Organelle-filtered matrices.",
        "",
        "## Leave-one-year-out product terms",
        "",
        loyo.to_markdown(index=False),
        "",
        f"- All four omissions retain beta_both < 0, co-detection < 0 and conditional > 0: {stab['all_sign_reversal_pattern']}",
        f"- fraction beta_both < 0 = {stab['frac_beta_both_neg']:.2f}; co-detection < 0 = {stab['frac_opp_neg']:.2f}; conditional > 0 = {stab['frac_cond_pos']:.2f}",
        "",
        "## Feature-identity-adjusted seasonal association of absolute abundance differences",
        "",
        f"- gamma (within-feature demeaned, weight 1/n_both) = {ident['gamma_point']:.6g}",
        f"- year-block bootstrap 95% interval = [{ident['gamma_boot_lo']:.6g}, {ident['gamma_boot_hi']:.6g}]",
        f"- fraction of bootstrap draws with gamma > 0 = {ident['frac_gamma_positive']:.3f}",
        f"- n_obs={ident['n_obs']}, n_features={ident['n_features_used']}, pair-level raw beta_a={ident['raw_beta_a_unweighted_pairs']:.6g}",
    ]
    (OUT / "leave_one_year_out_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(loyo.to_string(index=False))
    print(stab)
    print(ident)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
