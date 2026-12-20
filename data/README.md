# Source data

The compiled count, metadata and taxonomy tables are analysis inputs. They are not stored in this repository. Download them from the public compilation

https://github.com/EricRaes/Time-series-Analyses

at commit `6475a2fdd30ab3edcbee05c89188c53c224a3e16`.

| Local folder after download | Upstream path |
|---|---|
| `source/L4/` | `Data_files/L4_Engl_Channel/` |
| `source/Bedford_Basin/` | `Data_files/Bedford_Basin/` |
| `source/Fram_Strait/` | `Data_files/Fram_Strait/` |
| `source/SPOTS/` | `Data_files/SPOTS/` |

`checksums_sha256.txt` records the SHA-256 digest of each input file.

To download the upstream files:

```bash
python3 data/download_source_tables.py
```

The download script checks each compiled table against the archived checksum and stops if a digest differs. The Fram Strait accession files in `fram_accessions/` are included in this repository and are also listed in the checksum file.
