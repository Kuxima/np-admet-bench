"""Build a normalised external hERG table from open datasets.

Sources
-------
cardiotox  : Abdulk084/CardioTox (J Cheminform 2021) train + 3 external test sets
bindingdb  : BindingDB REST API, hERG (UniProt Q12809) ligands

Output: data/raw/external/herg_external.parquet with columns
    source, smiles, label (1 = blocker at 10 uM)
"""
from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "raw" / "external"
OUT = EXT / "herg_external.parquet"


def load_cardiotox() -> pd.DataFrame:
    d = EXT / "cardiotox"
    frames = []
    with tarfile.open(d / "train_validation_cardio_tox_data.tar.xz") as t:
        name = t.getnames()[0]
        raw = t.extractfile(name).read()
    df = pd.read_csv(io.BytesIO(raw), usecols=["ACTIVITY", "smiles"])
    df["source"] = "cardiotox_train"
    frames.append(df)
    for f, src in [("external_test_set_pos.csv", "cardiotox_test_pos"),
                   ("external_test_set_neg.csv", "cardiotox_test_neg"),
                   ("external_test_set_new.csv", "cardiotox_test_new")]:
        x = pd.read_csv(d / f, usecols=["ACTIVITY", "smiles"])
        x["source"] = src
        frames.append(x)
    out = pd.concat(frames, ignore_index=True)
    print(out.groupby("source").ACTIVITY.value_counts().to_string())
    return out


def load_bindingdb() -> pd.DataFrame:
    """BindingDB REST: hERG UniProt Q12809."""
    import requests

    url = ("https://bindingdb.org/rest/getLigandsByUniprot"
           "?uniprot=Q12809&response=application/json")
    try:
        r = requests.get(url, timeout=180, headers={"User-Agent": "np-admet-bench/0.1"})
        if r.status_code != 200:
            print("bindingdb HTTP", r.status_code, r.text[:200])
            return pd.DataFrame()
        js = r.json()
        rows = js.get("getLigandsByUniprotResponse", {}).get("getLigandsByUniprot", [])
        recs = []
        for x in rows:
            smi = x.get("smiles") or x.get("Smiles")
            val = x.get("affinity_value")
            typ = (x.get("affinity_type") or "").upper()
            if not smi or val is None:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                continue
            # normalise to Ki-like potency in nM when possible
            if typ in ("KI", "IC50", "EC50", "KD"):
                recs.append({"smiles": smi, "value_nM": v, "type": typ})
        df = pd.DataFrame(recs)
        print(f"bindingdb raw rows {len(rows)}, usable {len(df)}")
        return df
    except Exception as exc:  # noqa: BLE001
        print("bindingdb failed:", exc)
        return pd.DataFrame()


def main() -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    ct = load_cardiotox()
    ct = ct.rename(columns={"ACTIVITY": "label"})
    ct = ct[["source", "smiles", "label"]]

    bdb = load_bindingdb()
    if not bdb.empty:
        # blocker if potency <= 10 uM
        bdb["label"] = (bdb["value_nM"] <= 10_000).astype(int)
        bdb = bdb.assign(source="bindingdb")[["source", "smiles", "label"]]
        allx = pd.concat([ct, bdb], ignore_index=True)
    else:
        allx = ct

    allx = allx.dropna(subset=["smiles"]).drop_duplicates(subset=["source", "smiles"])
    allx.to_parquet(OUT, index=False)
    print(f"\ntotal {len(allx):,} rows -> {OUT}")
    print(allx.groupby("source").label.agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
