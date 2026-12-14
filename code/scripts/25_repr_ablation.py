"""Representation ablation: ECFP4 vs ECFP6 vs MACCS vs RDKit descriptors vs concat.

Same splits / same LightGBM budget, seeds 42/1/7, on random and NP cold start.
Writes results/pilot/repr_ablation.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

RDLogger.DisableLog("rdApp.*")
OUT = C.RESULTS / "pilot"
FEAT = C.PROCESSED / "features"
SEEDS = [42, 1, 7]
SPLITS = ["random", "np_coldstart"]
EPS = [("solubility", "regression"), ("logd", "regression"), ("ppb", "regression"),
       ("t12_micro", "regression"), ("vdss", "regression"), ("herg", "classification"),
       ("cyp3a4", "classification"), ("cyp2d6", "classification")]


def maccs_matrix(smiles: pd.Series) -> np.ndarray:
    out = np.zeros((len(smiles), 167), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        fp = MACCSkeys.GenMACCSKeys(mol)
        arr = np.zeros((167,), dtype=np.uint8)
        from rdkit import DataStructs
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[i] = arr
    return out


def cache_matrix(df, name, builder):
    path = FEAT / f"{name}.npy"
    if path.exists():
        X = np.load(path)
        if X.shape[0] == len(df):
            return X
    X = builder(df["smiles_parent"])
    FEAT.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X


def main() -> None:
    years = D.load_years()
    rows = []
    for ep, task in EPS:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        X4 = cache_matrix(df, f"{ep}_ecfp4", M.morgan_matrix)
        X6 = cache_matrix(df, f"{ep}_ecfp6",
                          lambda s: M.morgan_matrix(s, radius=3))
        Xm = cache_matrix(df, f"{ep}_maccs", maccs_matrix)
        Xd = M.load_descriptors(df, FEAT / f"{ep}_desc.npy")
        mats = {"ecfp4": X4, "ecfp6": X6, "maccs": Xm, "desc": Xd,
                "desc+ecfp4": np.hstack([Xd, X4.astype(np.float32)])}
        print(f"[{ep}] n={len(df):,} ({time.time()-t0:.0f}s)", flush=True)

        for seed in SEEDS:
            assign = S.build_all(df, np_col="is_np_any", seed=seed)
            for col in ("random", "scaffold", "time", "np_coldstart"):
                df[col] = assign[col].values
            for split in SPLITS:
                roles = ("test", "test_id") if split == "np_coldstart" else ("test",)
                for name, X in mats.items():
                    model = M.LGBMModel(task=task, seed=seed, name=f"repr:{name}",
                                        params=dict(feature_fraction=0.8 if name.startswith("desc") else 0.3,
                                                    num_leaves=63 if name.startswith("desc") else 31))
                    res = M.run_scenario(df, split, task, X, [model], test_roles=roles)
                    rows += [{"endpoint": ep, "task": task, "seed": seed, "split": split,
                              "role": r.role, "repr": name, "n": r.n, **r.metrics} for r in res]
            print(f"  seed={seed} ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "repr_ablation.csv", index=False, encoding="utf-8-sig")
    print("saved repr_ablation.csv")


if __name__ == "__main__":
    main()
