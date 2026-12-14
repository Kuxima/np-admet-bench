"""Build a molecule -> publication-year index from the raw ChEMBL JSONL files.

Used by the time split. Year of a molecule = median document_year over all
records that contributed to any ADMET endpoint table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402


def build(years_out: Path | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted(C.API_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                y = r.get("document_year")
                mid = r.get("molecule_chembl_id")
                if mid and y:
                    rows.append((mid, int(y)))
    df = pd.DataFrame(rows, columns=["molecule_chembl_id", "year"])
    agg = df.groupby("molecule_chembl_id")["year"].agg(
        year_med="median", year_min="min", year_max="max", n_docs="size"
    ).reset_index()
    if years_out is None:
        years_out = C.PROCESSED / "molecule_year.parquet"
    agg.to_parquet(years_out, index=False)
    print(f"molecules with year: {len(agg):,} -> {years_out}")
    print(agg["year_med"].describe().to_string())
    return agg


if __name__ == "__main__":
    build()
