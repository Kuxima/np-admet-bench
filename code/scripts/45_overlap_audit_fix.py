"""Recompute the cross-set overlap audit (A1) correctly.

The stored results/ablation/overlap.csv carries a constant `scaffold_overlap = 4`
and `test_scaffold_in_train_frac = 1.0` for every endpoint and partition, which
cannot be right: the solubility NP cold-start test pool alone contains 751 distinct
Bemis-Murcko scaffolds of which only 260 also occur in training. The audit is
therefore recomputed here and the old file is kept as overlap_broken.csv.

Output: results/ablation/overlap.csv with columns
    endpoint, split, n_train, n_test_np, mol_overlap, train_np_frac,
    n_test_scaffolds, n_overlap_scaffolds, scaffold_overlap (same as n_overlap),
    test_scaffold_in_train_frac (molecule-weighted fraction),
    distinct_scaffold_frac
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "ablation"
SEEDS = [42, 1, 7]
EPS = [
    ("solubility", "regression"),
    ("logd", "regression"),
    ("ppb", "regression"),
    ("t12_micro", "regression"),
    ("vdss", "regression"),
    ("herg", "classification"),
    ("cyp3a4", "classification"),
    ("cyp2d6", "classification"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old = OUT / "overlap.csv"
    if old.exists() and not (OUT / "overlap_broken.csv").exists():
        old.rename(OUT / "overlap_broken.csv")

    years = D.load_years()
    rows = []
    for ep, _task in EPS:
        df = D.load_endpoint(ep, years).reset_index(drop=True)
        assign = S.build_all(df, np_col="is_np_any", seed=SEEDS[0])
        ske = df["scaffold"].astype(str).values
        ids = df["molecule_chembl_id"].values
        np_pool = df["is_np_any"].values.astype(bool)

        for split in ("random", "np_coldstart"):
            role = assign[split].values
            tr_m = role == "train"
            te_m = (role == "test") & np_pool
            tr_ske = set(ske[tr_m])
            te_ske = ske[te_m]
            te_ske_set = set(te_ske)
            tr_ids = set(ids[tr_m])
            rows.append(
                {
                    "endpoint": ep,
                    "split": split,
                    "n_train": int(tr_m.sum()),
                    "n_test_np": int(te_m.sum()),
                    "mol_overlap": int(len(set(ids[te_m]) & tr_ids)),
                    "train_np_frac": float(np_pool[tr_m].mean()),
                    "n_test_scaffolds": int(len(te_ske_set)),
                    "n_overlap_scaffolds": int(len(te_ske_set & tr_ske)),
                    "scaffold_overlap": int(len(te_ske_set & tr_ske)),
                    "test_scaffold_in_train_frac": float(
                        np.mean([s in tr_ske for s in te_ske])
                    ),
                    "distinct_scaffold_frac": float(
                        len(te_ske_set & tr_ske) / max(len(te_ske_set), 1)
                    ),
                }
            )
        print(f"done {ep}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / "overlap.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
