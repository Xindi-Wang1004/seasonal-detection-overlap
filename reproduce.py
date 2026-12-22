#!/usr/bin/env python3
"""Reproduce the analysis tables and figures from the downloaded source tables."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"

STEPS = [
    "aggregation_l1_first.py",
    "load_communities.py",
    "organelle_filter.py",
    "onemonth_filtered.py",
    "filtered_cell_matrix.py",
    "cell_partition.py",
    "bootstrap_tables.py",
    "sequencing_depth.py",
    "product_terms.py",
    "feature_ranking.py",
    "elapsed_time.py",
    "planted_regimes.py",
    "matched_means.py",
    "equal_depth.py",
    "leave_one_year_out.py",
    "bedford_identity.py",
    "bedford_attribution.py",
    "bedford_depth_strata.py",
    "sampling_checks.py",
    "occupancy_surface.py",
    "elapsed_core.py",
    "figure_concept.py",
    "figure_community_context.py",
    "figure_seasonal_curves.py",
    "figure_product_terms.py",
    "figure_matched_means.py",
    "figure_month_label_null.py",
    "figure_early_simulations.py",
    "figure_detection_calendars.py",
    "taxonomy.py",
    "collect_figures.py",
]


REQUIRED_INPUTS = [
    ROOT / "data" / "source" / "L4" / "ASV_table.csv",
    ROOT / "data" / "source" / "L4" / "Metadata.csv",
    ROOT / "data" / "source" / "L4" / "Taxonomy.csv",
    ROOT / "data" / "source" / "Bedford_Basin" / "ASV_table.csv",
    ROOT / "data" / "source" / "Bedford_Basin" / "Metadata.csv",
    ROOT / "data" / "source" / "Bedford_Basin" / "Taxonomy.csv",
    ROOT / "data" / "source" / "Fram_Strait" / "ASV_table.csv",
    ROOT / "data" / "source" / "Fram_Strait" / "Metadata.csv",
    ROOT / "data" / "source" / "Fram_Strait" / "Taxonomy.csv",
    ROOT / "data" / "source" / "SPOTS" / "filt_merged_table.csv",
    ROOT / "data" / "source" / "SPOTS" / "Metadata_5m.csv",
    ROOT / "data" / "source" / "SPOTS" / "taxonomy.csv",
]


def main() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED_INPUTS if not path.is_file()]
    if missing:
        raise SystemExit(
            "Missing input tables:\n  "
            + "\n  ".join(missing)
            + "\nDownload them first with: python3 data/download_source_tables.py"
        )
    for folder in ("results", "figures", "tables"):
        (ROOT / folder).mkdir(exist_ok=True)
    for script in STEPS:
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(CODE / script)], cwd=CODE, check=True)
    subprocess.run([sys.executable, str(ROOT / "verify_outputs.py")], cwd=ROOT, check=True)
    print("\nReproduction finished.")


if __name__ == "__main__":
    main()
