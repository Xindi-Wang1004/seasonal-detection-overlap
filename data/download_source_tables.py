#!/usr/bin/env python3
"""Download the cited compilation tables and check them against the archive checksums."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

COMMIT = "6475a2fdd30ab3edcbee05c89188c53c224a3e16"
BASE = f"https://raw.githubusercontent.com/EricRaes/Time-series-Analyses/{COMMIT}/"
ROOT = Path(__file__).resolve().parent
FILES = {
    "Data_files/L4_Engl_Channel/ASV_table.csv": ROOT / "source" / "L4" / "ASV_table.csv",
    "Data_files/L4_Engl_Channel/Metadata.csv": ROOT / "source" / "L4" / "Metadata.csv",
    "Data_files/L4_Engl_Channel/Taxonomy.csv": ROOT / "source" / "L4" / "Taxonomy.csv",
    "Data_files/Bedford_Basin/ASV_table.csv": ROOT / "source" / "Bedford_Basin" / "ASV_table.csv",
    "Data_files/Bedford_Basin/Metadata.csv": ROOT / "source" / "Bedford_Basin" / "Metadata.csv",
    "Data_files/Bedford_Basin/Taxonomy.csv": ROOT / "source" / "Bedford_Basin" / "Taxonomy.csv",
    "Data_files/Fram_Strait/ASV_table.csv": ROOT / "source" / "Fram_Strait" / "ASV_table.csv",
    "Data_files/Fram_Strait/Metadata.csv": ROOT / "source" / "Fram_Strait" / "Metadata.csv",
    "Data_files/Fram_Strait/Taxonomy.csv": ROOT / "source" / "Fram_Strait" / "Taxonomy.csv",
    "Data_files/SPOTS/filt_merged_table.csv": ROOT / "source" / "SPOTS" / "filt_merged_table.csv",
    "Data_files/SPOTS/Metadata_5m.csv": ROOT / "source" / "SPOTS" / "Metadata_5m.csv",
    "Data_files/SPOTS/taxonomy.csv": ROOT / "source" / "SPOTS" / "taxonomy.csv",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    expected = {}
    for line in (ROOT / "checksums_sha256.txt").read_text().splitlines()[1:]:
        sha, _size, rel = line.split()
        expected[rel] = sha
    for remote, local in FILES.items():
        print("download", remote, flush=True)
        data = urllib.request.urlopen(BASE + remote, timeout=180).read()
        rel = str(local.relative_to(ROOT.parent))
        got = digest(data)
        if expected.get(rel) != got:
            raise SystemExit(f"checksum mismatch for {rel}: {got}")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        print("  ok", rel)
    for rel, sha in expected.items():
        if not rel.startswith("data/fram_accessions/"):
            continue
        path = ROOT.parent / rel
        if not path.is_file():
            raise SystemExit(f"missing archived accession file: {rel}")
        got = digest(path.read_bytes())
        if got != sha:
            raise SystemExit(f"checksum mismatch for {rel}: {got}")
        print("  ok", rel)
    print("all source tables match the archive checksums")


if __name__ == "__main__":
    main()
