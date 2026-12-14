"""Build a deduplicated molecule table with standardised structures.

Reads every extracted JSONL, keeps unique ChEMBL molecule ids, standardises the
SMILES in parallel and caches the result so downstream stages never repeat the
RDKit work.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

from . import config as C
from .standardize import standardize

RDLogger.DisableLog("rdApp.*")


def collect_molecules(keys: list[str] | None = None) -> pd.DataFrame:
    keys = keys or [e.key for e in C.ENDPOINTS]
    rows: dict[str, dict] = {}
    for key in keys:
        path = C.API_DIR / f"{key}.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                mid = r.get("molecule_chembl_id")
                smi = r.get("canonical_smiles")
                if not mid or mid in rows:
                    continue
                rows[mid] = {"molecule_chembl_id": mid, "smiles": smi, "pref_name": r.get("molecule_pref_name")}
    return pd.DataFrame(rows.values())


def _work(item: tuple[str, str]):
    mid, smi = item
    rec = standardize(smi or "")
    mol = Chem.MolFromSmiles(smi) if smi else None
    mw = Descriptors.MolWt(mol) if mol is not None else None
    return (mid, rec.smiles_parent, rec.ik_full, rec.ik_parent_full, rec.ik_parent_conn,
            rec.scaffold, rec.n_frags, rec.error, mw)


def build(keys: list[str] | None = None, workers: int | None = None) -> pd.DataFrame:
    base = collect_molecules(keys)
    print(f"unique molecules: {len(base):,}")
    items = list(zip(base["molecule_chembl_id"], base["smiles"].fillna("")))
    workers = workers or max(1, (mp.cpu_count() or 4) - 2)
    with mp.Pool(workers, maxtasksperchild=5000) as pool:
        out = pool.map(_work, items, chunksize=2000)
    df = pd.DataFrame(out, columns=[
        "molecule_chembl_id", "smiles_parent", "ik_full", "ik_parent_full",
        "ik_parent_conn", "scaffold", "n_frags", "error", "mw",
    ])
    df = df.merge(base[["molecule_chembl_id", "smiles", "pref_name"]], on="molecule_chembl_id", how="left")
    out_path = C.PROCESSED / "molecules.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"written {out_path} ({len(df):,} rows)")
    print(df["error"].value_counts(dropna=False).head())
    return df


if __name__ == "__main__":
    build()
