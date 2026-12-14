"""Shared endpoint loading: one canonical table per endpoint for every model.

Molecules without a parent SMILES cannot be featurised by any model (ECFP or
D-MPNN), so they are dropped here rather than being represented as all-zero
fingerprints. All missing-SMILES rows are non-natural-product records, so the
natural-product test pools are unaffected.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C


def load_endpoint(key: str, years: pd.DataFrame | None = None) -> pd.DataFrame:
    df = pd.read_parquet(C.PROCESSED / f"{key}.parquet")
    df = df[df["smiles_parent"].notna()].copy()
    if years is not None:
        df = df.merge(years[["molecule_chembl_id", "year_med"]], on="molecule_chembl_id", how="left")
        df = df.rename(columns={"year_med": "year"})
    return df.reset_index(drop=True)


def load_years() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED / "molecule_year.parquet")
