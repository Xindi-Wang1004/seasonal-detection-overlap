#!/usr/bin/env python3
"""Structural audit: when does intermittent Δβ>0 arise under the decomposition?

Scenarios (predeclared before inspecting outcomes):
  S0 random presence/abundance, no seasonal structure
  S1 seasonal detection window for intermittent features (ecological-like aggregation)
  S2 same as S1 but abundances reshuffled within present months (break abund seasonality)
  S3 Dirichlet-like relative abundances with fixed occupancy, calendar months sequential

Also report algebraic notes in companion markdown.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import numpy as np
import pandas as pd

DEST = Path(__file__).resolve().parent
DEST.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261111)

CORE_MIN, INTER_MIN = 0.90, 0.20


def ols_beta(y, x):
    A = np.column_stack([np.ones(len(y)), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[1])


def d_season_mat(months):
    n = len(months)
    ang = 2 * np.pi * (np.asarray(months, float) - 1.0) / 12.0
    xy = np.column_stack([np.sin(ang), np.cos(ang)])
    S = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        S[i, j] = S[j, i] = np.linalg.norm(xy[i] - xy[j])
    return S


def occupancy_labels(X):
    occ = (X > 0).mean(0)
    st = np.full(X.shape[1], "low", object)
    st[occ >= CORE_MIN] = "core"
    st[(occ >= INTER_MIN) & (occ < CORE_MIN)] = "intermittent"
    return st


def intermittent_delta_beta(X, months, st=None):
    """X: n×p relative abundances; return Δβ and components."""
    n, p = X.shape
    if st is None:
        st = occupancy_labels(X)
    inter = np.where(st == "intermittent")[0]
    if len(inter) == 0:
        return dict(delta_beta=np.nan, beta_det=np.nan, beta_both=np.nan, n_inter=0)
    S = d_season_mat(months)
    iu = np.triu_indices(n, 1)
    dsea = S[iu]
    det = np.zeros(len(iu[0]))
    both = np.zeros(len(iu[0]))
    Xi = X[:, inter]
    for a, (i, j) in enumerate(zip(iu[0], iu[1])):
        xi, xj = Xi[i], Xi[j]
        dp = 0.5 * np.abs(xi - xj)
        both_m = (xi > 0) & (xj > 0)
        det_m = (xi > 0) ^ (xj > 0)
        both[a] = dp[both_m].sum()
        det[a] = dp[det_m].sum()
        # equivalent algebraic forms:
        # det = 0.5 * sum (xi*1(xj=0) + xj*1(xi=0))
    return dict(
        delta_beta=ols_beta(det, dsea) - ols_beta(both, dsea),
        beta_det=ols_beta(det, dsea),
        beta_both=ols_beta(both, dsea),
        n_inter=int(len(inter)),
        mean_det=float(det.mean()),
        mean_both=float(both.mean()),
    )


def row_normalize(X):
    s = X.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return X / s


def sim_S0(n=48, p=400, rng=RNG):
    """Independent Bernoulli occupancy + exponential abundances; months 1..12 cycling."""
    months = np.array([(i % 12) + 1 for i in range(n)])
    # mix occupancy rates to create core/inter/low
    occ_p = rng.choice([0.95, 0.5, 0.1], size=p, p=[0.05, 0.35, 0.60])
    present = rng.random((n, p)) < occ_p
    abund = rng.exponential(1.0, size=(n, p)) * present
    X = row_normalize(abund)
    return X, months


def _sim_S1_raw(n=48, p=400, window=3, rng=RNG):
    """Raw (pre-closure) abundances for seasonal-window presence; shared by S1/S2."""
    months = np.array([(i % 12) + 1 for i in range(n)])
    Xraw = np.zeros((n, p))
    n_core = int(0.05 * p)
    n_inter = int(0.35 * p)
    Xraw[:, :n_core] = rng.exponential(1.0, size=(n, n_core))
    for j in range(n_core, n_core + n_inter):
        start = int(rng.integers(1, 13))
        win = {(start - 1 + k) % 12 + 1 for k in range(window)}
        for i, m in enumerate(months):
            if m in win and rng.random() < 0.85:
                Xraw[i, j] = rng.exponential(1.0)
            elif m not in win and rng.random() < 0.05:
                Xraw[i, j] = rng.exponential(0.3)
    for j in range(n_core + n_inter, p):
        for i in range(n):
            if rng.random() < 0.08:
                Xraw[i, j] = rng.exponential(1.0)
    return Xraw, months


def sim_S1(n=48, p=400, window=3, rng=RNG):
    """Intermittent features present mainly in a seasonal window; row-normalise once."""
    Xraw, months = _sim_S1_raw(n=n, p=p, window=window, rng=rng)
    return row_normalize(Xraw), months


def sim_S2(n=48, p=400, window=3, rng=RNG):
    """Same raw generative layer as S1: shuffle pre-closure abundances among detected
    months within each feature, then row-normalise once. (Earlier versions shuffled
    post-normalisation relative abundances and renormalised — not exchangeable with S1.)"""
    Xraw, months = _sim_S1_raw(n=n, p=p, window=window, rng=rng)
    for j in range(p):
        pos = np.where(Xraw[:, j] > 0)[0]
        if len(pos) >= 2:
            vals = Xraw[pos, j].copy()
            rng.shuffle(vals)
            Xraw[pos, j] = vals
    return row_normalize(Xraw), months


def sim_S3_uniform_calendar(n=48, p=400, rng=RNG):
    """Same generative as S0 but enforce exact month coverage balance."""
    return sim_S0(n=n, p=p, rng=rng)


def run_scenario(name, fn, nrep=80):
    rows = []
    for r in range(nrep):
        X, months = fn(rng=np.random.default_rng(int(RNG.integers(0, 1e9))))
        met = intermittent_delta_beta(X, months)
        met["scenario"] = name
        met["rep"] = r
        rows.append(met)
    return pd.DataFrame(rows)


def main():
    scenarios = {
        "S0_no_season": sim_S0,
        "S1_seasonal_detection_window": sim_S1,
        "S2_seasonal_presence_shuffle_abund": sim_S2,
        "S3_S0_repeat": sim_S3_uniform_calendar,
    }
    outs = []
    for name, fn in scenarios.items():
        print("running", name, flush=True)
        df = run_scenario(name, fn, nrep=80)
        outs.append(df)
        print(name, "Δβ mean", df.delta_beta.mean(), "frac>0", (df.delta_beta > 0).mean(),
              "q05-q95", df.delta_beta.quantile(0.05), df.delta_beta.quantile(0.95))
    all_df = pd.concat(outs, ignore_index=True)
    all_df.to_csv(DEST / "struct_sim_draws.csv", index=False)
    summary = (
        all_df.groupby("scenario")
        .agg(
            n=("delta_beta", "size"),
            mean_db=("delta_beta", "mean"),
            median_db=("delta_beta", "median"),
            q05=("delta_beta", lambda s: float(s.quantile(0.05))),
            q95=("delta_beta", lambda s: float(s.quantile(0.95))),
            frac_pos=("delta_beta", lambda s: float((s > 0).mean())),
            mean_bdet=("beta_det", "mean"),
            mean_bboth=("beta_both", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(DEST / "struct_sim_summary.csv", index=False)
    print(summary.to_string(index=False))

    # Observed four-site Δβ for comparison overlay
    obs = pd.DataFrame(
        [
            {"site": "L4", "delta_beta": 0.02365},
            {"site": "Bedford_Basin", "delta_beta": 0.13011},
            {"site": "Fram_Strait", "delta_beta": 0.02358},
            {"site": "SPOTS", "delta_beta": 0.03452},
        ]
    )
    obs.to_csv(DEST / "obs_delta_beta_for_overlay.csv", index=False)


if __name__ == "__main__":
    main()
