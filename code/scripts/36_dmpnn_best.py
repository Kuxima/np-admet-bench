"""Confirmation run with the D-MPNN configuration selected by the tuning grid.

Best configuration on both tuned endpoints: lr=1e-4, hidden=600, depth=4.
Resistance to a reviewer's "the GNN was under-tuned" objection requires this
configuration to be evaluated on the endpoints that carry the NP gap argument.

Runs 4 endpoints x {random, np_coldstart} x seeds {42, 1, 7} and writes
results/dmpnn/dmpnn_tuned.csv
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
from src.dmpnn import DMPNNModel  # noqa: E402

OUT = C.RESULTS / "dmpnn"
EPS = [("solubility", "regression"), ("logd", "regression"), ("ppb", "regression"),
       ("herg", "classification")]
SPLITS = ["random", "np_coldstart"]
SEEDS = [42, 1, 7]
CFG = dict(lr=1e-4, hidden=600, depth=4)
EPOCHS, PATIENCE = 80, 10


def main() -> None:
    years = D.load_years()
    rows = []
    for ep, task in EPS:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        y = df["label" if task == "classification" else "y"].values.astype(float)
        smis = df["smiles_parent"].tolist()
        for seed in SEEDS:
            assign = S.build_all(df, np_col="is_np_any", seed=seed)
            for split in SPLITS:
                roles = assign[split].values
                tr = roles == "train"
                va = roles == "valid"
                m = DMPNNModel(task=task, seed=seed, epochs=EPOCHS, patience=PATIENCE,
                               batch_size=64, num_workers=0, **CFG)
                m.fit(None, y[tr], task, None, y[va],
                      smiles=[smis[i] for i in np.where(tr)[0]],
                      smiles_val=[smis[i] for i in np.where(va)[0]])
                for role in ("test", "test_id"):
                    idx = np.where(roles == role)[0]
                    if len(idx) < 20:
                        continue
                    p = m.predict(None, smiles=[smis[i] for i in idx])
                    met = M._metrics_cls(y[idx], p) if task == "classification" \
                        else M._metrics_reg(y[idx], p)
                    rows.append({"endpoint": ep, "task": task, "seed": seed, "split": split,
                                 "role": role, "model": "dmpnn_tuned", "n": len(idx), **met})
            print(f"[{ep}] seed={seed} ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "dmpnn_tuned.csv", index=False, encoding="utf-8-sig")
    print("saved dmpnn_tuned.csv")


if __name__ == "__main__":
    main()
