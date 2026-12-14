"""Fairness control: is the descriptor / concat advantage just a hyperparameter effect?

Runs ECFP4 with the descriptor model's hyperparameters (feature_fraction=0.8,
num_leaves=63, min_data_in_leaf default) under identical splits, 3 seeds,
random + NP cold start. Writes results/pilot/hparam_control.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "pilot"
FEAT = C.PROCESSED / "features"
SEEDS = [42, 1, 7]
SPLITS = ["random", "np_coldstart"]
EPS = [("solubility", "regression"), ("logd", "regression"), ("ppb", "regression"),
       ("t12_micro", "regression"), ("vdss", "regression"), ("herg", "classification"),
       ("cyp3a4", "classification"), ("cyp2d6", "classification")]

VARIANTS = {
    "ecfp4_default": dict(feature_fraction=0.3, num_leaves=31),   # reference (already run)
    "ecfp4_desc_hp": dict(feature_fraction=0.8, num_leaves=63),   # this run
}


def main() -> None:
    years = D.load_years()
    rows = []
    for ep, task in EPS:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        X = M.load_features(df, FEAT / f"{ep}_ecfp4.npy")
        for seed in SEEDS:
            assign = S.build_all(df, np_col="is_np_any", seed=seed)
            for col in ("random", "scaffold", "time", "np_coldstart"):
                df[col] = assign[col].values
            for split in SPLITS:
                roles = ("test", "test_id") if split == "np_coldstart" else ("test",)
                model = M.LGBMModel(task=task, seed=seed, name="ecfp4_desc_hp",
                                    params=VARIANTS["ecfp4_desc_hp"])
                res = M.run_scenario(df, split, task, X, [model], test_roles=roles)
                rows += [{"endpoint": ep, "task": task, "seed": seed, "split": split,
                          "role": r.role, "model": "ecfp4_desc_hp", "n": r.n, **r.metrics}
                         for r in res]
            print(f"[{ep}] seed={seed} ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "hparam_control.csv", index=False, encoding="utf-8-sig")
    print("saved hparam_control.csv")


if __name__ == "__main__":
    main()
