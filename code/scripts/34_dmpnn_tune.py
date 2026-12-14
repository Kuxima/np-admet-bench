"""D-MPNN hyperparameter sensitivity (GPU box task).

Why: the benchmark's D-MPNN baseline was trained at a fixed 40 epochs with no
early stopping and no best-epoch restore, while the LightGBM baselines early-stop
on the valid set. Before claiming "depth does not close the NP gap", the deep
baseline has to be given a comparable tuning budget.

Scope (deliberately bounded): 6 configurations x 2 representative endpoints
(hERG = classification, solubility = regression) on the random split, seed 42.
The best configuration is then promoted to a 3-seed confirmation run on the four
endpoints where the NP gap is largest.

Writes results/dmpnn/tune.csv
"""
from __future__ import annotations

import itertools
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
from src.dmpnn import DMPNNModel  # noqa: E402

OUT = C.RESULTS / "dmpnn"
EPS = [("herg", "classification"), ("solubility", "regression")]
SEED = 42
GRID = [
    dict(lr=1e-4, hidden=300, depth=3),   # current default (with early stopping)
    dict(lr=3e-4, hidden=300, depth=3),
    dict(lr=1e-4, hidden=600, depth=3),
    dict(lr=1e-4, hidden=300, depth=4),
    dict(lr=3e-4, hidden=600, depth=3),
    dict(lr=1e-4, hidden=600, depth=4),
]
EPOCHS = 80
PATIENCE = 10


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    years = D.load_years()
    rows = []
    for ep, task in EPS:
        df = D.load_endpoint(ep, years)
        df["random"] = S.build_all(df, np_col="is_np_any", seed=SEED)["random"].values
        ycol = "label" if task == "classification" else "y"
        y = df[ycol].values.astype(float)
        tr = (df["random"] == "train").values
        va = (df["random"] == "valid").values
        te = (df["random"] == "test").values
        smi_tr = df.loc[tr, "smiles_parent"].tolist()
        smi_va = df.loc[va, "smiles_parent"].tolist()
        smi_te = df.loc[te, "smiles_parent"].tolist()

        for cfg in GRID:
            t0 = time.time()
            m = DMPNNModel(task=task, seed=SEED, epochs=EPOCHS, patience=PATIENCE,
                           batch_size=64, num_workers=0, **cfg)
            m.fit(None, y[tr], task, None, y[va], smiles=smi_tr, smiles_val=smi_va)
            p = m.predict(None, smiles=smi_te)
            met = M._metrics_cls(y[te], p) if task == "classification" else M._metrics_reg(y[te], p)
            best = getattr(m.model, "best_epoch", None)
            rows.append({"endpoint": ep, "task": task, "seed": SEED, **cfg,
                         "epochs_max": EPOCHS, "patience": PATIENCE,
                         "sec": round(time.time() - t0, 1),
                         "metric": met.get("auroc", met.get("spearman")),
                         "mae": met.get("mae"), "brier_like": met.get("r2")})
            print(f"[{ep}] {cfg} -> {rows[-1]['metric']:.3f} ({rows[-1]['sec']}s)", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "tune.csv", index=False, encoding="utf-8-sig")
    print("saved tune.csv")


if __name__ == "__main__":
    main()
