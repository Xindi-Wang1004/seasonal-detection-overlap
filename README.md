# Seasonal detection overlap and relative-abundance differences

This archive reproduces the analyses, tables and figures for a study of seasonal Bray–Curtis turnover in four marine prokaryotic 16S rRNA gene time series: L4, Bedford Basin, Fram Strait mooring F4 and SPOTS.

The analysis asks whether a declining contribution from jointly detected intermittent taxa can conceal increasing relative-abundance differences among those taxa.

## What is included

| Path | Contents |
|---|---|
| `code/` | Analysis and figure scripts |
| `data/download_source_tables.py` | Downloads the cited compilation tables and checks their checksums |
| `data/checksums_sha256.txt` | SHA-256 checksums for the analysis input files |
| `data/fram_accessions/` | Fram Strait F4 sample identifiers matched to public sequence accessions |
| `reproduce.py` | One command that reruns the workflow |
| `verify_outputs.py` | Checks regenerated point estimates against the manuscript values |
| `results/`, `tables/`, `figures/` | Outputs from the reported analysis run |

The compiled count, metadata and taxonomy tables are not redistributed here. They were taken from [EricRaes/Time-series-Analyses](https://github.com/EricRaes/Time-series-Analyses) at commit `6475a2fdd30ab3edcbee05c89188c53c224a3e16`. L4 files in that repository are stored under `Data_files/L4_Engl_Channel/`. Download them before running the analysis.

## Requirements

Python 3.9 or later, with the packages listed in `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
```

The reported manuscript values were produced with NumPy 1.24.4, pandas 2.3.3 and Matplotlib 3.9.4.

## Download the input tables

From the archive root:

```bash
python3 data/download_source_tables.py
```

The script writes the files under `data/source/` and stops if any SHA-256 digest differs from `data/checksums_sha256.txt`.

## Reproduce the analysis

After the input tables are in place:

```bash
python3 reproduce.py
```

The script reads `data/source/`, writes numerical outputs to `results/`, writes supplementary tables to `tables/`, and writes figures to `figures/`. It then runs `verify_outputs.py`.

Random seeds are fixed in the scripts. Small floating-point differences can still appear across library versions.

A full run recomputes block bootstraps, structural references, resampling checks, occupancy grids and simulations, so it can take a long time on a laptop.

## Workflow

1. `aggregation_l1_first.py` records the sample-level normalisation sensitivity.
2. `load_communities.py` builds monthly community matrices and organelle-inclusive summaries.
3. `organelle_filter.py` removes features annotated as chloroplast or mitochondria and recomputes the primary contrasts.
4. `onemonth_filtered.py` records the organelle-filtered Bray–Curtis mass share of features detected in exactly one month.
5. `filtered_cell_matrix.py` writes the organelle-filtered occupancy × detection cell matrix.
6. Later scripts add bootstrap intervals, sequencing-depth checks, product-term decompositions, elapsed-time adjustments, resampling checks, occupancy surfaces, Bedford Basin attribution checks, Bedford depth-stratified point estimates and simulations.
7. Figure scripts redraw the main and supplementary figures under the manuscript filenames.

Primary manuscript results use the organelle-filtered matrices. Organelle-inclusive outputs are retained as sensitivity analyses.

## Analysis definitions used throughout

- Monthly profiles average sample counts within each year–month, drop features detected in fewer than two months, then apply \(L_1\) normalisation.
- Bedford Basin uses depths of 10 m or shallower. Fram Strait uses mooring F4 only.
- Occupancy classes: core ≥ 0.90, intermittent [0.20, 0.90), low otherwise.
- Organelle exclusion uses case-insensitive matching of `chloroplast` or `mitochondri` in taxonomy fields.
- Seasonal distance is the chord length between month-of-year positions on the unit circle.
- L4, Bedford Basin and SPOTS use year-block bootstrap. Fram Strait uses a moving block of length 4.

## Figures

| Manuscript item | File |
|---|---|
| Figure 1 | `figures/Fig1_main_concept.png` |
| Figure 2 | `figures/Fig3_community_context.png` |
| Figure 3 | `figures/Fig2_main_dseason_curves.png` |
| Figure 4 | `figures/Fig4_bedford_pa_Dboth.png` |
| Figure 5 | `figures/Fig5_matched_summary.png` |
| Supplementary Figure S1 | `figures/FigS_null_N1.png` |
| Supplementary Figure S2 | `figures/FigS_simulations.png` |
| Supplementary Figure S3 | `figures/FigS_cell_matrix.png` |
| Supplementary Figure S4 | `figures/FigS_top20_class_bars.png` |
| Supplementary Figure S5 | `figures/FigS5_detection_calendars.png` |
| Supplementary Figure S6 | `figures/FigS6_structural_references.png` |
| Supplementary Figure S7 | `figures/Fig4_structural_recovery.png` |
| Supplementary Figure S8 | `figures/FigS_matched_summary.png` |
| Supplementary Figure S16 | `figures/Fig6_classical_complementarity.png` |
| Supplementary Figure S17 | `figures/FigS17_occupancy_surface.png` |
| Supplementary Table S20 | `tables/TableS20_Bedford_depth_strata.csv` |

## Input provenance

| Site | Files used here | Primary studies |
|---|---|---|
| L4 | `Data_files/L4_Engl_Channel/` at the cited commit | Gilbert et al. 2009, 2012 |
| Bedford Basin | `Data_files/Bedford_Basin/` at the cited commit | Raes et al. 2022; depths ≤ 10 m |
| Fram Strait F4 | `Data_files/Fram_Strait/` at the cited commit | Wietz et al. 2021; F4 samples only |
| SPOTS | `Data_files/SPOTS/` at the cited commit | Yeh and Fuhrman 2022; 5 m series |

Fram Strait sample identity can be checked against Zenodo record [10.5281/zenodo.14586635](https://doi.org/10.5281/zenodo.14586635). The matched table is in `data/fram_accessions/`.

## Verify the inputs

After downloading the tables:

```bash
python3 - <<'PY'
import hashlib
from pathlib import Path
root = Path("data")
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "checksums_sha256.txt" and path.suffix != ".py" and path.name != "README.md":
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(digest, path)
PY
```

Compare the printed digests with `data/checksums_sha256.txt`.

## Citation

Wang X, Li Y. Analysis archive for seasonal detection overlap and relative-abundance differences among marine prokaryotes. Zenodo. doi:10.5281/zenodo.25437532.

## Contact

Corresponding author: Yixue Li, Guangzhou National Laboratory. ORCID: [0000-0002-1198-7176](https://orcid.org/0000-0002-1198-7176).

First author: Xindi Wang. ORCID: [0009-0003-5042-9534](https://orcid.org/0009-0003-5042-9534).
