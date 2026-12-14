"""Build a unified natural-product structure index from COCONUT, LOTUS and NPAtlas.

All three sources are reduced to (InChIKey, source, source_id, name, has_source_record)
so that ChEMBL molecules can be matched by exact structure identity.

Evidence tiers used downstream (see docs):
  tier1  NP-strict       : exact full InChIKey in LOTUS, COCONUT annotation_level 1,
                           or NPAtlas, AND at least one biological-source record
  tier2  NP-multi        : exact match in >=2 independent databases
  tier3  NP-derived      : match only on connectivity block (14-char) or only
                           automated-annotation sources
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

from . import config as C

RDLogger.DisableLog("rdApp.*")


def _ik_from_smiles(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        from rdkit.Chem import inchi

        return inchi.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        return None


def load_coconut() -> pd.DataFrame:
    with zipfile.ZipFile(C.COCONUT_ZIP) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as fh:
            df = pd.read_csv(fh, usecols=lambda c: c in {
                "id", "identifier", "canonical_smiles", "standard_inchi_key",
                "name", "annotation_level", "molecular_formula",
            }, low_memory=False)
    df = df.rename(columns={"standard_inchi_key": "inchikey", "canonical_smiles": "smiles"})
    df["inchikey"] = df["inchikey"].fillna("")
    missing = df["inchikey"].str.len() != 27
    if missing.any():
        df.loc[missing, "inchikey"] = df.loc[missing, "smiles"].map(_ik_from_smiles).fillna("")
    df = df[df["inchikey"].str.len() == 27].copy()
    # COCONUT annotation_level: 1 = manually curated, 2/3 = automatic
    df["curated"] = pd.to_numeric(df.get("annotation_level"), errors="coerce").eq(1)
    df["source"] = "COCONUT"
    df["source_id"] = df["identifier"].astype(str)
    df["has_source_record"] = df["curated"]  # lite dump has no organism field
    return df[["inchikey", "source", "source_id", "name", "curated", "has_source_record", "smiles"]]


def load_lotus() -> pd.DataFrame:
    df = pd.read_csv(C.LOTUS_COMPOUNDS, sep="\t", low_memory=False)
    df = df.rename(columns={"inchiKey": "inchikey", "isomericSmiles": "smiles"})
    df["inchikey"] = df["inchikey"].fillna("")
    df = df[df["inchikey"].str.len() == 27].copy()

    # biological source evidence: compound -> taxon links
    taxa = pd.read_csv(C.LOTUS_TAXA, sep="\t", low_memory=False)
    taxon_counts = taxa.groupby("compound")["taxon"].nunique().rename("n_taxa")
    df = df.merge(taxon_counts, left_on="wikidataId", right_index=True, how="left")
    df["n_taxa"] = df["n_taxa"].fillna(0).astype(int)
    df["source"] = "LOTUS"
    df["source_id"] = df["wikidataId"].astype(str).str.rsplit("/", n=1).str[-1]
    df["name"] = pd.NA
    df["curated"] = True
    df["has_source_record"] = df["n_taxa"] > 0
    return df[["inchikey", "source", "source_id", "name", "curated", "has_source_record", "smiles", "n_taxa"]]


def load_npatlas() -> pd.DataFrame:
    df = pd.read_csv(C.NPATLAS_TSV, sep="\t", low_memory=False, dtype=str)
    df = df.rename(columns={"compound_inchikey": "inchikey", "compound_smiles": "smiles",
                            "compound_name": "name", "npaid": "source_id"})
    df["inchikey"] = df["inchikey"].fillna("")
    df = df[df["inchikey"].str.len() == 27].copy()
    df["source"] = "NPAtlas"
    df["curated"] = True
    df["has_source_record"] = df["origin_species"].notna() | df["origin_type"].notna()
    return df[["inchikey", "source", "source_id", "name", "curated", "has_source_record", "smiles"]]


def build_index(out_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (compound-level index, long-form evidence table)."""
    frames = [load_coconut(), load_lotus(), load_npatlas()]
    long = pd.concat(frames, ignore_index=True)
    long["n_taxa"] = long.get("n_taxa", 0)
    long["n_taxa"] = pd.to_numeric(long["n_taxa"], errors="coerce").fillna(0).astype(int)

    long["ik_conn"] = long["inchikey"].str[:14]
    long = long.drop_duplicates(subset=["inchikey", "source", "source_id"])

    grp = long.groupby("inchikey")
    idx = pd.DataFrame({
        "n_sources": grp["source"].nunique(),
        "sources": grp["source"].apply(lambda s: "|".join(sorted(set(s)))),
        "source_ids": grp["source_id"].apply(lambda s: "|".join(sorted(set(s.astype(str))))[:500]),
        "names": grp["name"].apply(lambda s: "|".join(sorted({str(x) for x in s.dropna()}))[:300]),
        "any_curated": grp["curated"].any(),
        "any_bio_source": grp["has_source_record"].any(),
        "n_taxa": grp["n_taxa"].max(),
        "has_coconut": grp["source"].apply(lambda s: "COCONUT" in set(s)),
        "has_lotus": grp["source"].apply(lambda s: "LOTUS" in set(s)),
        "has_npatlas": grp["source"].apply(lambda s: "NPAtlas" in set(s)),
    }).reset_index()
    idx["ik_conn"] = idx["inchikey"].str[:14]

    out_path = out_path or C.NP_INDEX
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        idx.to_parquet(out_path, index=False)
        long.to_parquet(out_path.with_name(out_path.stem + "_long.parquet"), index=False)
    except Exception as exc:  # noqa: BLE001
        print("parquet write failed, falling back to csv:", exc)
        idx.to_csv(out_path.with_suffix(".csv"), index=False)
        long.to_csv(out_path.with_name(out_path.stem + "_long.csv"), index=False)
    return idx, long


if __name__ == "__main__":
    idx, long = build_index()
    print(f"indexed compounds: {len(idx):,} | evidence rows: {len(long):,}")
    print(idx["sources"].value_counts().head(10))
