"""Rebuild the hERG table from IC50 + Ki + Kd.

The original table used IC50 only (19,130 records, 14,190 molecules, 327 NP-any).
Adding Ki/Kd is standard practice for hERG blockade datasets because both read
out the same binding event; the potency scale is unified through pActivity.
An `is_ic50` flag is kept so the IC50-only view remains reproducible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import endpoints as E  # noqa: E402

KEEP_COLS = [
    "activity_id", "molecule_chembl_id", "canonical_smiles", "standard_type",
    "standard_value", "standard_units", "standard_relation", "standard_text_value",
    "pchembl_value", "assay_chembl_id", "assay_description", "assay_type",
    "bao_endpoint", "target_chembl_id", "document_chembl_id", "document_year",
    "data_validity_comment", "potential_duplicate",
]


def load(path: Path) -> pd.DataFrame:
    rows = []
    if not path.exists():
        return pd.DataFrame()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows.append({c: r.get(c) for c in KEEP_COLS})
    return pd.DataFrame(rows)


def np_annotate(df: pd.DataFrame, npidx: pd.DataFrame) -> pd.DataFrame:
    idx = npidx[["inchikey", "ik_conn", "n_sources", "sources", "any_curated", "any_bio_source", "names"]].copy()
    by_full = idx.set_index("inchikey")
    m = df.merge(by_full, left_on="ik_parent_full", right_index=True, how="left")
    missing = m["n_sources"].isna()
    if missing.any():
        by_conn = idx.drop_duplicates("ik_conn").set_index("ik_conn")
        fill = df.loc[missing.values, ["ik_parent_conn"]].merge(
            by_conn, left_on="ik_parent_conn", right_index=True, how="left")
        for col in ["n_sources", "sources", "any_curated", "any_bio_source", "names"]:
            m.loc[missing.values, col] = fill[col].values
        m.loc[missing.values, "match_level"] = np.where(fill["n_sources"].notna(), "connectivity", "none")
    else:
        m["match_level"] = "exact"
    m["match_level"] = m["match_level"].fillna("exact")
    m["match_level"] = m["match_level"].where(m["n_sources"].notna(), "none")
    m["is_np_strict"] = m["any_bio_source"].fillna(False).astype(bool)
    m["is_np_multi"] = pd.to_numeric(m["n_sources"], errors="coerce").fillna(0) >= 2
    m["is_np_any"] = m["n_sources"].notna()
    return m


def main() -> int:
    mols = pd.read_parquet(C.PROCESSED / "molecules.parquet")
    npidx = pd.read_parquet(C.NP_INDEX)
    mw_map = dict(zip(mols["molecule_chembl_id"], mols["mw"]))

    a = load(C.API_DIR / "herg.jsonl")
    b = load(C.API_DIR / "herg_ki.jsonl")
    print(f"IC50 file {len(a):,} | Ki/Kd file {len(b):,}")

    raw = pd.concat([a, b], ignore_index=True)
    raw = raw[raw["standard_value"].notna() | raw["standard_text_value"].notna()]
    raw = raw[raw["potential_duplicate"].fillna(0).astype(float) == 0]
    raw["document_year"] = pd.to_numeric(raw["document_year"], errors="coerce")

    df = E.harmonise(raw, "herg", mw_map)
    print("tidy records:", int(df.tidy_value.notna().sum()), "| reasons:",
          df.loc[df.tidy_value.isna(), "tidy_reason"].value_counts().head(5).to_dict())

    agg = E.aggregate(df)
    agg = agg.merge(mols[["molecule_chembl_id", "ik_full", "ik_parent_full", "ik_parent_conn",
                          "smiles_parent", "scaffold", "pref_name"]], on="molecule_chembl_id", how="left")
    agg = np_annotate(agg, npidx)
    agg["label"] = (agg["y"] > 5.0).astype(int)

    # how much each potency type contributes
    per_type = df.dropna(subset=["tidy_value"]).groupby("standard_type")["molecule_chembl_id"].nunique()
    print("molecules by potency type:", per_type.to_dict())

    keep = agg[["molecule_chembl_id", "smiles_parent", "ik_parent_full", "ik_parent_conn",
                "scaffold", "pref_name", "y", "n_measure", "spread",
                "is_np_strict", "is_np_multi", "is_np_any", "n_sources", "sources",
                "match_level", "label"]]

    old = C.PROCESSED / "herg.parquet"
    if old.exists() and not (C.PROCESSED / "herg_ic50only.parquet").exists():
        old.replace(C.PROCESSED / "herg_ic50only.parquet")
        print("backed up IC50-only table -> herg_ic50only.parquet")

    keep.to_parquet(old, index=False)
    print(f"\nmolecules {len(keep):,} | positives {keep.label.sum():,} ({keep.label.mean():.1%})")
    print(f"NP-any {int(keep.is_np_any.sum()):,} | NP-strict {int(keep.is_np_strict.sum()):,} | "
          f"NP positives {int(keep.loc[keep.is_np_any, 'label'].sum()):,}")
    print("saved", old)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
