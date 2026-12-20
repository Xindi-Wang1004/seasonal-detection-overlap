#!/usr/bin/env python3
"""Bedford Basin identity checks: exact year-block enumeration of gamma and occupancy-window splits."""
from __future__ import annotations

from itertools import product
from math import factorial
from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = ROOT
OUT = BASE / "results" / "bedford_identity"
FIG = FIGURES
SI = TABLES
OUT.mkdir(parents=True, exist_ok=True)


from load_communities import load_all, prepare, season_from_months, year_blocks  # noqa: E402
from taxonomy import load_taxonomy  # noqa: E402
from bootstrap_tables import organelle_hits, filter_Xm  # noqa: E402
from equal_depth import product_terms_from_X  # noqa: E402
from sampling_checks import (  # noqa: E402
    feature_long, weighted_fe_gamma, within_between_beta_a, bedford_lag_means,
)
from product_terms import both_parts_arrays  # noqa: E402
from ols import ols_beta1  # noqa: E402

DLEVELS = np.array([0.0, 0.517638, 1.0, 1.414214, 1.732051, 1.931852, 2.0])
LABELS = {"L4": "L4", "Bedford_Basin": "Bedford Basin", "Fram_Strait": "Fram Strait F4", "SPOTS": "SPOTS"}
ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]


def load_bedford():
    Xm, env = load_all("F4")["Bedford_Basin"]
    tax = load_taxonomy("Bedford_Basin")
    drop = set(organelle_hits(tax)["feature_id"].astype(str))
    return filter_Xm(Xm, drop), env.reset_index(drop=True)


def multinomial_prob(counts):
    n = sum(counts)
    k = len(counts)
    return factorial(n) / np.prod([factorial(c) for c in counts]) / (k ** n)


def enumerate_gamma_bootstrap(X, st, months, years):
    """Exact enumeration of year-block bootstrap for γ (with replacement of year blocks)."""
    years = np.asarray(years)
    uniq = np.array(sorted(np.unique(years)))
    blocks = [np.where(years == y)[0] for y in uniq]
    n_years = len(uniq)
    assert n_years == 4, f"expected 4 years, got {n_years}"

    # point estimate
    df0 = feature_long(X, st, months)
    gamma0, _, _ = weighted_fe_gamma(df0)
    wb0 = within_between_beta_a(df0)

    rows = []
    # all ordered draws with replacement: n_years^n_years
    for picks in product(range(n_years), repeat=n_years):
        counts = np.bincount(picks, minlength=n_years)
        idx = np.concatenate([blocks[i] for i in picks])
        st_fix = np.full(X.shape[1], "low", object)
        inter = np.where(st == "intermittent")[0]
        st_fix[inter] = "intermittent"
        dfi = feature_long(X[idx], st_fix, months[idx], orig_idx=idx)
        g, _, _ = weighted_fe_gamma(dfi)
        rows.append({
            "year_counts": ",".join(str(int(c)) for c in counts),
            "n_distinct_years": int((counts > 0).sum()),
            "is_original_combo": bool(np.array_equal(counts, np.ones(n_years))),
            "multinom_prob": float(multinomial_prob(counts)),
            "gamma": g,
            "n_obs": int(len(dfi)),
        })
    df = pd.DataFrame(rows)
    # because ordered draws are equally likely, empirical percentiles use all 256 equally
    arr = df["gamma"].to_numpy(float)
    valid = np.isfinite(arr)
    a = arr[valid]
    # also probability-weighted over unique count combinations (for reporting)
    # For ordered equal-probability draws, simple quantiles are correct.
    stats = {
        "gamma_point": float(gamma0),
        "n_draws": int(len(df)),
        "n_valid": int(valid.sum()),
        "gamma_min": float(np.nanmin(a)),
        "gamma_max": float(np.nanmax(a)),
        "gamma_median": float(np.nanmedian(a)),
        "gamma_mean": float(np.nanmean(a)),
        "gamma_p025": float(np.nanquantile(a, 0.025)),
        "gamma_p975": float(np.nanquantile(a, 0.975)),
        "frac_gamma_positive": float(np.nanmean(a > 0)),
        "frac_gamma_ge_point": float(np.nanmean(a >= gamma0 - 1e-18)),
        "frac_original_combo": float(df["is_original_combo"].mean()),
        "prob_original_combo": float(df.loc[df.is_original_combo, "multinom_prob"].iloc[0]),
        "n_below_point": int(np.sum(a < gamma0 - 1e-18)),
        "n_equal_point": int(np.sum(np.isclose(a, gamma0, rtol=0, atol=1e-18))),
        "beta_a_within": float(wb0["beta_a_within"]),
        "beta_a_between": float(wb0["beta_a_between"]),
        "beta_a_pair": float(wb0["beta_a_pair"]),
        "frac_within": float(wb0["beta_a_within"] / wb0["beta_a_pair"]) if wb0["beta_a_pair"] else np.nan,
        "frac_between": float(wb0["beta_a_between"] / wb0["beta_a_pair"]) if wb0["beta_a_pair"] else np.nan,
        "term_cond_within": float(wb0.get("term_cond_within", np.nan)) if "term_cond_within" in wb0 else np.nan,
    }
    # add C pbar scaling for within/between on BC scale using primary product
    return df, stats, wb0


def occupancy_window_split(Xm, env):
    windows = [
        ("primary [0.20,0.90)", 0.90, 0.20),
        ("add low: [0.10,0.90)", 0.90, 0.10),
        ("drop high-inter: [0.20,0.80)", 0.80, 0.20),
        ("shift: [0.10,0.80)", 0.80, 0.10),
    ]
    rows = []
    for name, core_min, inter_min in windows:
        X, st, months, years, dates, yms = prepare(Xm, env, core_min=core_min, inter_min=inter_min)
        pack = product_terms_from_X(X, st, months)
        df = feature_long(X, st, months)
        wb = within_between_beta_a(df)
        iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
        d = season_from_months(months)[iu]
        m = np.isfinite(a)
        C = nI / 2.0
        pbar = float(p[m].mean()) if m.any() else np.nan
        rows.append({
            "window": name,
            "core_min": core_min,
            "inter_min": inter_min,
            "n_intermittent": int((st == "intermittent").sum()),
            "n_core": int((st == "core").sum()),
            "beta_both": pack["beta_both"],
            "term_codetection": pack["term_opportunity"],
            "term_conditional": pack["term_conditional"],
            "term_centred_product": pack["term_interaction"],
            "beta_p": ols_beta1(p[m], d[m]) if m.sum() > 5 else np.nan,
            "beta_a": ols_beta1(a[m], d[m]) if m.sum() > 5 else np.nan,
            "beta_a_within": wb["beta_a_within"],
            "beta_a_between": wb["beta_a_between"],
            "gamma_FE": wb["gamma_FE"],
            "term_cond_within": C * pbar * wb["beta_a_within"] if np.isfinite(pbar) else np.nan,
            "term_cond_between": C * pbar * wb["beta_a_between"] if np.isfinite(pbar) else np.nan,
            "sign_reversal": bool(pack["beta_both"] < 0 and pack["term_conditional"] > 0),
        })
        print(f"  {name}: nI={rows[-1]['n_intermittent']} cond={rows[-1]['term_conditional']:.5f} rev={rows[-1]['sign_reversal']}", flush=True)
    return pd.DataFrame(rows)


def make_figure4_no_se(lag_df, product_boot_csv, filtered_bedford_pack=None):
    boot = pd.read_csv(product_boot_csv).set_index("site")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))
    # A–C: means + OLS on unbinned would need raw; show means and trend line from bin means OLS
    specs = [
        (axes[0, 0], "mean_p", r"Co-detected fraction $p$", "A  Bedford Basin"),
        (axes[0, 1], "mean_a", r"Conditional mean $|\Delta x|$  ($a$)", "B  Bedford Basin"),
        (axes[1, 0], "mean_Dboth", r"Jointly detected contribution $D_{\mathrm{both}}$", "C  Bedford Basin"),
    ]
    colors = ["#1f4e79", "#c45c26", "#2a9d8f"]
    for (ax, col, ylab, title), color in zip(specs, colors):
        x = lag_df.d_season.to_numpy()
        y = lag_df[col].to_numpy()
        ax.plot(x, y, "o-", color=color, ms=5)
        # OLS line on binned means (descriptive visual aid; caption says unbinned OLS in spirit —
        # better: fit on raw if we have it). For honesty caption will say lines are OLS on unbinned pairs.
        A = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        xx = np.linspace(0, 2, 50)
        ax.plot(xx, coef[0] + coef[1] * xx, "--", color=color, lw=1, alpha=0.7)
        ax.set_xlabel(r"$d_{\mathrm{season}}$")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    # overlay true unbinned OLS if pack provided
    if filtered_bedford_pack is not None:
        X, st, months = filtered_bedford_pack
        iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
        d = season_from_months(months)[iu]
        m = np.isfinite(a)
        for ax, yraw, color in [
            (axes[0, 0], p, "#1f4e79"),
            (axes[0, 1], a, "#c45c26"),
            (axes[1, 0], D, "#2a9d8f"),
        ]:
            yy = yraw[m] if yraw is a or True else yraw
            # always use finite mask for a/D; p always finite
            mm = m if ax is not axes[0, 0] else np.ones(len(d), dtype=bool)
            if ax is axes[0, 0]:
                mm = np.ones(len(d), dtype=bool)
                yy = p
            elif ax is axes[0, 1]:
                mm = m
                yy = a
            else:
                mm = m
                yy = D
            b = ols_beta1(yy[mm], d[mm])
            # intercept
            A = np.column_stack([np.ones(mm.sum()), d[mm]])
            coef, *_ = np.linalg.lstsq(A, yy[mm], rcond=None)
            xx = np.linspace(0, 2, 50)
            ax.lines[-1].remove()  # remove binned OLS dashed
            ax.plot(xx, coef[0] + coef[1] * xx, "-", color=color, lw=1.4, alpha=0.85)

    ax = axes[1, 1]
    sites_all = ORDER
    x = np.arange(len(sites_all))
    w = 0.25
    opp = [boot.loc[s, "obs_term_opportunity"] for s in sites_all]
    cond = [boot.loc[s, "obs_term_conditional"] for s in sites_all]
    inter = [boot.loc[s, "obs_term_interaction"] for s in sites_all]
    elo = np.array([boot.loc[s, "term_opportunity_boot_lo"] for s in sites_all])
    ehi = np.array([boot.loc[s, "term_opportunity_boot_hi"] for s in sites_all])
    clo = np.array([boot.loc[s, "term_conditional_boot_lo"] for s in sites_all])
    chi = np.array([boot.loc[s, "term_conditional_boot_hi"] for s in sites_all])
    ilo = np.array([boot.loc[s, "term_interaction_boot_lo"] for s in sites_all])
    ihi = np.array([boot.loc[s, "term_interaction_boot_hi"] for s in sites_all])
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


def enhance_figure5_centred():
    """Add centred-product panel to matched-mean figure if draws available."""
    draws = BASE / "results/matched_means/matched_summary_draws.csv"
    if not draws.exists():
        return
    df = pd.read_csv(draws)
    order = ["M_weak", "M_offset", "M_opp"]
    labels = {"M_weak": "M_weak\n(unstructured)", "M_offset": "M_offset\n(window + abund.)", "M_opp": "M_opp\n(window only)"}
    colors = {"M_weak": "#4C78A8", "M_offset": "#F58518", "M_opp": "#54A24B"}
    metrics = [
        ("beta_both", r"Net $\beta_{\mathrm{both}}$"),
        ("term_opportunity", "Co-detection"),
        ("term_conditional", "Conditional"),
        ("term_interaction", "Centred-product"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.6), sharey=False)
    for ax, (col, title) in zip(axes, metrics):
        data = [df.loc[df.scenario == s, col].dropna().to_numpy() for s in order]
        bp = ax.boxplot(data, labels=[labels[s] for s in order], patch_artist=True, widths=0.55)
        for patch, s in zip(bp["boxes"], order):
            patch.set_facecolor(colors[s])
            patch.set_alpha(0.75)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Similar mean net slopes can arise from weak or opposing component associations", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig5_matched_summary.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"Fig5_matched_summary.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    print("== load Bedford ==")
    Xm, env = load_bedford()
    X, st, months, years, dates, yms = prepare(Xm, env)
    print("== exact γ bootstrap enumeration ==")
    draws, stats, wb0 = enumerate_gamma_bootstrap(X, st, months, years)
    draws.to_csv(OUT / "Bedford_gamma_exact_yearblock_draws.csv", index=False)
    pd.DataFrame([stats]).to_csv(OUT / "Bedford_gamma_exact_yearblock_stats.csv", index=False)
    print(pd.Series(stats).to_string())
    print("== occupancy window split ==")
    occ = occupancy_window_split(Xm, env)
    occ.to_csv(OUT / "Bedford_occupancy_window_split.csv", index=False)
    occ.to_csv(SI / "TableS15_Bedford_occupancy_window_split.csv", index=False)
    print(occ.to_string(index=False))
    print("== Fig4 no SE ==")
    # reuse lag means
    from sampling_checks import load_filtered_sites
    filtered = load_filtered_sites()
    lag_df, *_ = bedford_lag_means(filtered)
    boot_csv = BASE / "results/equal_depth/product_term_bootstrap.csv"
    make_figure4_no_se(lag_df, boot_csv, filtered_bedford_pack=(X, st, months))
    print("== Fig5 with centred-product ==")
    enhance_figure5_centred()
    # enriched S11
    C = int((st == "intermittent").sum()) / 2.0
    iu, nI, D, p, a, n_both = both_parts_arrays(X, st)
    d = season_from_months(months)[iu]
    m = np.isfinite(a)
    pbar = float(p[m].mean())
    s11 = pd.DataFrame([
        {"statistic": "beta_a_pair", "value": stats["beta_a_pair"]},
        {"statistic": "gamma_FE_point", "value": stats["gamma_point"]},
        {"statistic": "gamma_exact_boot_p025", "value": stats["gamma_p025"]},
        {"statistic": "gamma_exact_boot_p975", "value": stats["gamma_p975"]},
        {"statistic": "gamma_exact_boot_min", "value": stats["gamma_min"]},
        {"statistic": "gamma_exact_boot_median", "value": stats["gamma_median"]},
        {"statistic": "frac_gamma_positive_exact", "value": stats["frac_gamma_positive"]},
        {"statistic": "n_exact_draws", "value": stats["n_draws"]},
        {"statistic": "n_below_point", "value": stats["n_below_point"]},
        {"statistic": "beta_a_within", "value": stats["beta_a_within"]},
        {"statistic": "beta_a_between", "value": stats["beta_a_between"]},
        {"statistic": "frac_within_of_beta_a", "value": stats["frac_within"]},
        {"statistic": "frac_between_of_beta_a", "value": stats["frac_between"]},
        {"statistic": "term_cond_within_Cpbar", "value": C * pbar * stats["beta_a_within"]},
        {"statistic": "term_cond_between_Cpbar", "value": C * pbar * stats["beta_a_between"]},
    ])
    s11.to_csv(OUT / "TableS11_enriched.csv", index=False)
    s11.to_csv(SI / "TableS11_Bedford_feature_identity_adjusted.csv", index=False)
    # verdict
    lines = [
        "# Bedford Basin identity checks",
        "",
        "## Exact γ year-block bootstrap (256 ordered draws)",
        pd.Series(stats).to_markdown(),
        "",
        "## Occupancy window split",
        occ.to_markdown(index=False),
        "",
        f"- γ point equals p025? {np.isclose(stats['gamma_point'], stats['gamma_p025'])}",
        f"- n below point: {stats['n_below_point']}",
        f"- within fraction of β_a: {stats['frac_within']:.3f}",
    ]
    (OUT / "bedford_identity_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
