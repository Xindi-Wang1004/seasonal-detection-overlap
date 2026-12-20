#!/usr/bin/env python3
"""Check that regenerated tables recover the manuscript point estimates."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def close(actual, expected, tol, label):
    if abs(float(actual) - float(expected)) > tol:
        raise SystemExit(f"{label}: got {actual}, expected {expected}")
    print(f"ok  {label}: {actual}")


def main() -> None:
    primary = pd.read_csv(RESULTS / "organelle_filter" / "primary_filtered_summary.csv").set_index("site")
    close(primary.loc["Bedford_Basin", "delta_beta"], 0.1061, 5e-4, "Bedford delta_beta")
    close(primary.loc["L4", "delta_beta"], 0.0230, 5e-4, "L4 delta_beta")
    close(primary.loc["Fram_Strait", "delta_beta"], 0.0409, 5e-4, "Fram delta_beta")
    close(primary.loc["SPOTS", "delta_beta"], 0.0358, 5e-4, "SPOTS delta_beta")

    boot = pd.read_csv(RESULTS / "equal_depth" / "product_term_bootstrap.csv").set_index("site")
    bedford = boot.loc["Bedford_Basin"]
    close(bedford["obs_beta_D"], -0.0213, 5e-4, "Bedford beta_both")
    close(bedford["obs_term_opportunity"], -0.0504, 5e-4, "Bedford co-detection contribution")
    close(bedford["obs_term_conditional"], 0.0124, 5e-4, "Bedford conditional contribution")
    close(bedford["obs_term_interaction"], 0.0167, 5e-4, "Bedford centred-product contribution")

    s11 = pd.read_csv(RESULTS / "bedford_identity" / "TableS11_enriched.csv")
    frac = s11.loc[s11["statistic"] == "frac_within_of_beta_a", "value"].iloc[0]
    close(frac, 0.615258, 5e-3, "Bedford within-feature fraction")
    close(
        s11.loc[s11["statistic"] == "gamma_FE_point", "value"].iloc[0],
        5.070032688807806e-05,
        1e-12,
        "Bedford gamma point",
    )
    close(
        s11.loc[s11["statistic"] == "frac_gamma_positive_exact", "value"].iloc[0],
        255 / 256,
        1e-12,
        "Bedford exact gamma positive fraction",
    )
    close(
        s11.loc[s11["statistic"] == "gamma_exact_boot_p025", "value"].iloc[0],
        1.8454534320044942e-05,
        1e-12,
        "Bedford exact gamma p025",
    )

    surface = pd.read_csv(RESULTS / "occupancy_surface" / "Bedford_occupancy_surface_summary.csv").iloc[0]
    if int(surface["n_reversal_U_le_0.80"]) != 0:
        raise SystemExit("occupancy surface: reversal found at U <= 0.80")
    if not bool(surface["primary_reversal"]):
        raise SystemExit("occupancy surface: primary window lost the sign reversal")
    print("ok  occupancy surface primary reversal and U<=0.80 check")

    elapsed = pd.read_csv(RESULTS / "elapsed_time" / "elapsed_season_models_filtered.csv")
    max_diff = (elapsed["delta_beta_partial"] - elapsed["delta_beta_season_only"]).abs().max()
    close(max_diff, 0.0018, 5e-4, "elapsed max absolute difference")

    fram = pd.read_csv(RESULTS / "organelle_filter" / "fram_F4_vs_mixed_filtered.csv").set_index("fram_filter")
    close(fram.loc["F4_only", "delta_beta"], 0.0409, 5e-4, "Fram F4-only filtered delta_beta")
    close(fram.loc["F4_plus_HGIV_mixed_months", "delta_beta"], 0.0181, 5e-4, "Fram mixed filtered delta_beta")
    print("verification finished")


if __name__ == "__main__":
    main()
