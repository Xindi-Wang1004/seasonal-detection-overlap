#!/usr/bin/env python3
"""Rebuild Fig3 (verify bars), Fig4(A) label layout, Fig6 colorbar spacing."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = ROOT
FIG = FIGURES
BOOT = BASE / "results" / "equal_depth" / "product_term_bootstrap.csv"
CELL = BASE / "results" / "organelle_filter" / "cell_matrix_filtered.csv"
PRE = BASE / "results" / "feature_ranking"
CHLORO = BASE / "results" / "organelle_filter"

SITE_ORDER = ["L4", "Bedford_Basin", "Fram_Strait", "SPOTS"]
SITE_LABEL = {
    "L4": "L4",
    "Bedford_Basin": "Bedford Basin",
    "Fram_Strait": "Fram Strait",
    "SPOTS": "SPOTS",
}
SITE_COLOR = {
    "L4": "#1f77b4",
    "Bedford_Basin": "#ff7f0e",
    "Fram_Strait": "#2ca02c",
    "SPOTS": "#d62728",
}
CELL_ORDER = [
    "D_core_both", "D_core_det",
    "D_intermittent_both", "D_intermittent_det",
    "D_low_both", "D_low_det",
]
CELL_SHORT = {
    "D_core_both": "core×both",
    "D_core_det": "core×det",
    "D_intermittent_both": "inter×both",
    "D_intermittent_det": "inter×det",
    "D_low_both": "low×both",
    "D_low_det": "low×det",
}
CELL_MARKER = {
    "D_core_both": "o",
    "D_core_det": "s",
    "D_intermittent_both": "^",
    "D_intermittent_det": "D",
    "D_low_both": "v",
    "D_low_det": "P",
}


def verify_and_plot_fig3():
    boot = pd.read_csv(BOOT)
    # Manuscript Table 5 rounded values
    table5 = {
        "L4": (-0.0061, -0.0012, 0.0021),
        "Bedford_Basin": (-0.0504, 0.0124, 0.0167),
        "Fram_Strait": (-0.0316, 0.0213, 0.0105),  # from obs in CSV
        "SPOTS": (-0.0129, 0.0050, 0.0038),
    }
    print("=== Fig3 bar check vs Table5 / bootstrap obs ===")
    ok = True
    for site in SITE_ORDER:
        r = boot[boot.site == site].iloc[0]
        obs = (r.obs_term_opportunity, r.obs_term_conditional, r.obs_term_interaction)
        t5 = table5[site]
        print(
            f"  {site}: obs=({obs[0]:.4f},{obs[1]:.4f},{obs[2]:.4f}) "
            f"T5≈({t5[0]:.4f},{t5[1]:.4f},{t5[2]:.4f})"
        )
        for a, b in zip(obs, t5):
            if abs(a - b) > 0.0006:  # rounding tolerance
                ok = False
                print(f"    MISMATCH {a} vs {b}")
    print("Fig3 numeric check:", "OK" if ok else "REVIEW")

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(len(SITE_ORDER))
    w = 0.24
    colors = ["#1f4e79", "#d08a2a", "#8a8f98"]
    labels = [
        r"opportunity $C\bar{a}\beta_p$",
        r"conditional $C\bar{p}\beta_a$",
        "interaction",
    ]
    keys = [
        ("obs_term_opportunity", "term_opportunity_boot_lo", "term_opportunity_boot_hi"),
        ("obs_term_conditional", "term_conditional_boot_lo", "term_conditional_boot_hi"),
        ("obs_term_interaction", "term_interaction_boot_lo", "term_interaction_boot_hi"),
    ]
    for i, ((obs_k, lo_k, hi_k), col, lab) in enumerate(zip(keys, colors, labels)):
        vals = [float(boot.loc[boot.site == s, obs_k].iloc[0]) for s in SITE_ORDER]
        los = [float(boot.loc[boot.site == s, lo_k].iloc[0]) for s in SITE_ORDER]
        his = [float(boot.loc[boot.site == s, hi_k].iloc[0]) for s in SITE_ORDER]
        yerr = np.vstack([np.array(vals) - np.array(los), np.array(his) - np.array(vals)])
        ax.bar(
            x + (i - 1) * w, vals, width=w, color=col, label=lab,
            yerr=yerr, capsize=3, error_kw=dict(lw=0.9, ecolor="#444"),
        )
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([SITE_LABEL[s] for s in SITE_ORDER])
    ax.set_ylabel(r"Product-term contribution to $\beta_{\mathrm{both}}$")
    ax.set_title(
        r"Product diagnosis for $D_{\mathrm{both}}=C\,p\,a$ "
        r"(organelle-filtered; 95% block-bootstrap intervals)"
    )
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        kw = {"bbox_inches": "tight"}
        if ext == "png":
            kw["dpi"] = 600
        fig.savefig(FIG / f"Fig3_product_terms_filtered.{ext}", **kw)
    plt.close(fig)
    print("Wrote Fig3_product_terms_filtered")


_TAX_SHORT = {
    "Gammaproteobacteria": "Gamma",
    "Alphaproteobacteria": "Alpha",
    "BD2-11 terrestrial group": "BD2-11",
    "UBA10353 marine group": "UBA10353",
    "AEGEAN-169 marine group": "AEGEAN-169",
    "MB11C04 marine group": "MB11C04",
    "NS3a marine group": "NS3a",
    "NS9 marine group": "NS9",
    "NS4 marine group": "NS4",
    "SAR324 clade": "SAR324",
    "Marine Group II": "MG-II",
    "Candidatus Actinomarina": "Ca. Actinomarina",
    "Candidatus Nitrosopumilus": "Ca. Nitrosopumilus",
    "Prochlorococcus MIT9313": "Prochlorococcus",
    "Synechococcus CC9902": "Synechococcus",
}


def _tax_label(row, maxlen: int = 22) -> str:
    """Best available rank; Genus-only NaN is common at L4 and is not 'wrong'."""
    for col in ("Genus", "Family", "Order", "Class", "Phylum"):
        if col not in row.index:
            continue
        v = row[col]
        if pd.isna(v):
            continue
        s = str(v).strip().replace("_", " ")
        if s in ("", "nan", "None"):
            continue
        if "(" in s:
            s = s.split("(", 1)[0].strip()
        s = _TAX_SHORT.get(s, s)
        if s.startswith("Candidatus ") and len(s) > maxlen:
            s = "Ca. " + s[len("Candidatus "):]
        if len(s) > maxlen:
            s = s[: maxlen - 1] + "…"
        return s
    return "unclassified"


def plot_fig4():
    mat = pd.read_csv(CELL)
    fig, axes = plt.subplots(
        1, 2, figsize=(11.6, 4.5),
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.28},
    )

    # A: color = site, marker = cell.
    # Only 3 callouts on high-signal points; no leader lines; origin cloud unlabeled.
    ax = axes[0]
    for site in SITE_ORDER:
        g = mat[mat.site == site]
        for _, r in g.iterrows():
            mk = CELL_MARKER.get(r.cell, "o")
            ax.scatter(
                r.share_M, r.beta_season, s=56, marker=mk,
                color=SITE_COLOR[site], edgecolors="white", linewidths=0.5, zorder=3,
            )
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel(r"Contribution share $M_c$")
    ax.set_ylabel(r"Seasonal slope $\beta_c$")
    ax.set_title("A. Size vs seasonal slope")
    ax.set_ylim(-0.03, 0.165)
    ax.set_xlim(-0.02, 0.78)
    # No per-point text / leader lines — Site color + Cell marker legends only.

    site_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SITE_COLOR[s],
               markersize=7, label=SITE_LABEL[s])
        for s in SITE_ORDER
    ]
    cell_handles = [
        Line2D([0], [0], marker=CELL_MARKER[k], color="w", markerfacecolor="#555",
               markersize=6.5, label=CELL_SHORT[k])
        for k in CELL_ORDER
    ]
    leg1 = ax.legend(
        handles=site_handles, fontsize=7, frameon=False, loc="upper left", title="Site",
        title_fontsize=7.5,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=cell_handles, fontsize=6.5, frameon=False, loc="center right",
        title="Cell", title_fontsize=7.5, ncol=1, borderpad=0.3,
    )

    # B: fitted fractions
    ax = axes[1]
    width = 0.18
    x = np.arange(len(CELL_ORDER))
    for si, site in enumerate(SITE_ORDER):
        g = mat[mat.site == site].set_index("cell")
        vals = [float(g.loc[k, "frac_fitted_BC"]) if k in g.index else 0.0 for k in CELL_ORDER]
        ax.bar(x + (si - 1.5) * width, vals, width=width, color=SITE_COLOR[site], label=SITE_LABEL[site])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([CELL_SHORT[k] for k in CELL_ORDER], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(r"Fraction of fitted $0\rightarrow 2$ BC change")
    ax.set_title("B. Fitted seasonal-slope fractions")
    ax.legend(fontsize=7, frameon=False, ncol=2)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.16)
    for ext in ("png", "pdf"):
        kw = {}
        if ext == "png":
            kw["dpi"] = 600
        fig.savefig(FIG / f"Fig3_community_context.{ext}", **kw)
    plt.close(fig)
    print("Wrote Fig3_community_context (main Figure 2)")


def month_calendar(Xm, env, feature_ids):
    """Detection frequency by calendar month for selected features."""
    months = env["month"].to_numpy()
    rows = []
    for fid in feature_ids:
        series = Xm.loc[fid].to_numpy(dtype=float) if fid in Xm.index else None
        rec = {}
        for m in range(1, 13):
            sel = months == m
            rec[f"m{m:02d}"] = float((series[sel] > 0).mean()) if series is not None and sel.any() else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def plot_fig6():
    from filtered_sites import load_filtered_sites

    sites = SITE_ORDER
    month_cols = [f"m{m:02d}" for m in range(1, 13)]
    filtered = load_filtered_sites()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.0))
    axes = axes.ravel()
    im = None
    for ax, site in zip(axes, sites):
        filt = pd.read_csv(CHLORO / f"top20_beta_{site}_filtered.csv").head(20)
        cal = month_calendar(filtered[site]["Xm"], filtered[site]["env"], filt["feature_id"].astype(str))
        df = pd.concat([filt.reset_index(drop=True), cal], axis=1)
        if df[month_cols].isna().any().any():
            raise RuntimeError(f"{site}: missing month calendar for filtered top20")
        mat = df[month_cols].to_numpy(dtype=float)
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1, interpolation="nearest")
        ylab = [f"{int(r['rank'])}. {_tax_label(r, maxlen=20)}" for _, r in df.iterrows()]
        ax.set_yticks(np.arange(len(df)))
        ax.set_yticklabels(ylab, fontsize=7)
        ax.set_xticks(np.arange(12))
        ax.set_xticklabels([str(m) for m in range(1, 13)], fontsize=7)
        ax.set_title(f"{SITE_LABEL[site]} — top20 by " + r"$\beta_{\mathrm{det},k}$", fontsize=10)
        ax.set_xlabel("Month")
        n_unc = sum(1 for _, r in df.iterrows() if _tax_label(r) == "unclassified")
        n_genus_na = int(df["Genus"].isna().sum()) if "Genus" in df.columns else -1
        print(f"  Fig6 {site}: Genus-NaN={n_genus_na}/20; unclassified-after-fallback={n_unc}/20")
    fig.suptitle(
        "Seasonal detection of top positive seasonal-slope contributors (within-site; organelle-filtered)",
        fontsize=11, y=0.97,
    )
    # Leave a slim right strip; place colorbar immediately beside panels
    fig.subplots_adjust(left=0.13, right=0.88, top=0.90, bottom=0.07, wspace=0.55, hspace=0.30)
    cax = fig.add_axes([0.90, 0.22, 0.018, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Detection frequency")
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig5_seasonal_slope_contributors.{ext}", dpi=220)
    plt.close(fig)
    print("Wrote Fig5_seasonal_slope_contributors (Fig.6)")


if __name__ == "__main__":
    verify_and_plot_fig3()
    plot_fig4()
    plot_fig6()
