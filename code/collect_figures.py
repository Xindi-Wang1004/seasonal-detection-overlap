#!/usr/bin/env python3
"""Copy regenerated figures to the names used by the manuscript and supplement."""
from __future__ import annotations

import shutil
from pathlib import Path

from paths import FIGURES, ROOT

ALIASES = {
    "Fig2_main_dseason_curves.png": ["Fig3_seasonal_curves.png"],
    "Fig2_main_dseason_curves.pdf": ["Fig3_seasonal_curves.pdf"],
    "FigS_null_N1.png": ["FigS1_month_label_null.png"],
    "FigS_null_N1.pdf": ["FigS1_month_label_null.pdf"],
    "FigS_simulations.png": ["FigS2_early_simulations.png"],
    "FigS_simulations.pdf": ["FigS2_early_simulations.pdf"],
    "FigS6_structural_references.png": [
        "Fig4_targeted_nulls.png",
        str(ROOT / "results" / "bootstrap" / "Fig4_filtered_references.png"),
    ],
    "FigS5_detection_calendars.png": ["Fig5_seasonal_slope_contributors.png"],
    "FigS5_detection_calendars.pdf": ["Fig5_seasonal_slope_contributors.pdf"],
    "FigS_classical_complementarity.png": ["Fig6_classical_complementarity.png"],
    "Fig4_structural_recovery.png": ["Fig7_structural_recovery.png"],
    "Fig4_structural_recovery.pdf": ["Fig7_structural_recovery.pdf"],
    "FigS_product_terms_bars.png": ["Fig3_product_terms_filtered.png"],
    "FigS_product_terms_bars.pdf": ["Fig3_product_terms_filtered.pdf"],
}

REQUIRED = [
    "Fig1_main_concept.png",
    "Fig3_community_context.png",
    "Fig2_main_dseason_curves.png",
    "Fig4_bedford_pa_Dboth.png",
    "Fig5_matched_summary.png",
    "FigS_null_N1.png",
    "FigS_simulations.png",
    "FigS_cell_matrix.png",
    "FigS_top20_class_bars.png",
    "FigS5_detection_calendars.png",
    "FigS6_structural_references.png",
    "Fig4_structural_recovery.png",
    "FigS_matched_summary.png",
    "Fig6_classical_complementarity.png",
    "FigS17_occupancy_surface.png",
]


def resolve(name: str) -> Path | None:
    direct = FIGURES / name
    if direct.exists():
        return direct
    candidate = Path(name)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    return None


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    for dest_name, sources in ALIASES.items():
        dest = FIGURES / dest_name
        if dest.exists():
            continue
        for source in sources:
            path = resolve(source) or resolve(str(FIGURES / source))
            if path is not None:
                shutil.copy2(path, dest)
                break
    missing = [name for name in REQUIRED if not (FIGURES / name).exists()]
    if missing:
        raise SystemExit("missing figures: " + ", ".join(missing))
    print("manuscript figure names are present")


if __name__ == "__main__":
    main()
