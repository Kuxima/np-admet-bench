"""Standardise external hERG compounds and measure their natural-product overlap."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.standardize import standardize  # noqa: E402

EXT = C.RAW / "external"
OUT = C.PROCESSED / "herg_external.parquet"


def main() -> None:
    df = pd.read_parquet(EXT / "herg_external.parquet")
    print(f"external rows {len(df):,}")

    uniq = df[["smiles"]].drop_duplicates()
    recs = [standardize(s) for s in uniq.smiles]
    std = pd.DataFrame([{
        "smiles": r.smiles_input, "smiles_parent": r.smiles_parent,
        "ik_parent_full": r.ik_parent_full, "ik_parent_conn": r.ik_parent_conn,
        "scaffold": r.scaffold, "error": r.error,
    } for r in recs])
    print("standardisation errors:", std.error.value_counts(dropna=False).to_dict())

    df = df.merge(std, on="smiles", how="left")

    npidx = pd.read_parquet(C.NP_INDEX)
    idx = npidx[["inchikey", "ik_conn", "n_sources", "sources", "any_bio_source"]].copy()
    by_full = idx.set_index("inchikey")
    m = df.merge(by_full, left_on="ik_parent_full", right_index=True, how="left")
    miss = m["n_sources"].isna()
    if miss.any():
        by_conn = idx.drop_duplicates("ik_conn").set_index("ik_conn")
        fill = m.loc[miss, ["ik_parent_conn"]].merge(by_conn, left_on="ik_parent_conn",
                                                     right_index=True, how="left")
        for c in ["n_sources", "sources", "any_bio_source"]:
            m.loc[miss, c] = fill[c].values
    m["is_np_any"] = m["n_sources"].notna()
    m["is_np_strict"] = m["any_bio_source"].fillna(False).astype(bool)

    print("\nNP overlap by source:")
    print(m.groupby("source").agg(rows=("smiles", "size"),
                                  np_any=("is_np_any", "sum"),
                                  np_strict=("is_np_strict", "sum")).to_string())

    np_ext = m[m.is_np_any]
    print(f"\nexternal NP rows {len(np_ext):,}, unique structures "
          f"{np_ext.ik_parent_full.nunique():,}")

    # how many of these are new relative to the ChEMBL hERG table
    chembl = pd.read_parquet(C.PROCESSED / "herg.parquet")
    known = set(chembl.ik_parent_full.dropna())
    new = np_ext[~np_ext.ik_parent_full.isin(known)]
    print(f"NP structures already in ChEMBL hERG table: "
          f"{np_ext.ik_parent_full.nunique() - new.ik_parent_full.nunique():,}")
    print(f"NP structures NEW: {new.ik_parent_full.nunique():,}")
    print(new.groupby("source").ik_parent_full.nunique().to_string())
    print("\nlabel balance among new NP:", new.groupby("ik_parent_full").label.first().mean().round(3))

    m.to_parquet(OUT, index=False)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
