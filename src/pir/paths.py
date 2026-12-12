"""Project folders, found from the location of this file (src/pir/paths.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # src/pir/paths.py -> heston_model/
RAW = ROOT / "data" / "raw"                  # market snapshots, never modified
PROCESSED = ROOT / "data" / "processed"      # computed results
FIGURES = ROOT / "figures"                   # figures for the report

for folder in (RAW, PROCESSED, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
