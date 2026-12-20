#!/usr/bin/env python3
"""One-month feature Bray-Curtis mass shares on organelle-filtered matrices."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cell_partition import onemonth_xor_mass  # noqa: E402
from filtered_sites import load_filtered_sites  # noqa: E402
from paths import ROOT  # noqa: E402

OUT = ROOT / "results" / "organelle_filter"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rows = []
    for site, rec in load_filtered_sites().items():
        one = onemonth_xor_mass(rec["Xm"], rec["env"])
        one["site"] = site
        rows.append(one)
    out = OUT / "onemonth_feature_mass_filtered.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
