"""Mandatory ablations from the plan (module 13).

A1  cross-set deduplication audit: molecular- and scaffold-level overlap between
    the NP test pool and the training pool (should be zero at molecule level for
    NP cold start; scaffold overlap is the interesting number)
A2  high-similarity training filter: drop training molecules with Tanimoto >= 0.7
    to any test molecule, retrain, and measure how much of the reported
    performance was nearest-neighbour memorisation
A3  equal-data control: subsample the training set to the NP pool size and
    re-evaluate on both the NP and non-NP test splits

Writes results/ablation/{overlap.csv, drop_sim.csv, equal_n.csv, report.md}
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

OUT = C.RESULTS / "ablation"
FEAT = C.PROCESSED / "features"
SEEDS = [42, 1, 7]
EPS = [("solubility", "regression"), ("logd", "regression"), ("ppb", "regression"),
       ("t12_micro", "regression"), ("vdss", "regression"), ("herg", "classification"),
       ("cyp3a4", "classification"), ("cyp2d6", "classification")]
PARAMS = dict(feature_fraction=0.8, num_leaves=63)
SIM_CUT = 0.7
EQ_N = 5000


def max_sim_to(rows: np.ndarray, ref: np.ndarray, chunk: int = 1024) -> np.ndarray:
    ref = ref.astype(np.float32)
    nr = ref.sum(1)
    out = np.zeros(len(rows), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        e = min(s + chunk, len(rows))
        x = rows[s:e].astype(np.float32)
        inter = x @ ref.T
        un = x.sum(1)[:, None] + nr[None, :] - inter
        out[s:e] = (np.divide(inter, un, out=np.zeros_like(inter), where=un > 0)).max(1)
    return out


def run(df, X, task, split, train_mask, seeds, tag, ep):
    """Train on train_mask, report test and test_id metrics per seed."""
    rows = []
    ycol = "label" if task == "classification" else "y"
    y = df[ycol].values.astype(float)
    va = (df[split] == "valid").values
    for seed in seeds:
        model = M.LGBMModel(task=task, seed=seed, name=tag, params=PARAMS)
        model.fit(X[train_mask], y[train_mask], task, X[va], y[va])
        for role in ("test", "test_id"):
            m = (df[split] == role).values
            if m.sum() < 20:
                continue
            p = model.predict(X[m])
            met = M._metrics_cls(y[m], p) if task == "classification" else M._metrics_reg(y[m], p)
            rows.append({"endpoint": ep, "task": task, "seed": seed, "split": split,
                         "role": role, "arm": tag, "n_train": int(train_mask.sum()),
                         "n_test": int(m.sum()), **met})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    years = D.load_years()
    overlap, dropped, equal = [], [], []

    for ep, task in EPS:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        Xfp = M.load_features(df, FEAT / f"{ep}_ecfp4.npy")
        Xd = M.load_descriptors(df, FEAT / f"{ep}_desc.npy")
        X = np.hstack([Xd, Xfp]).astype(np.float32)

        assign = S.build_all(df, np_col="is_np_any", seed=SEEDS[0])
        for col in ("random", "scaffold", "time", "np_coldstart"):
            df[col] = assign[col].values

        np_pool = df["is_np_any"].values.astype(bool)

        # ---- A1: molecule / scaffold overlap between NP pool and train pool
        ske = df["scaffold"].astype(str).values
        for split in ("random", "np_coldstart"):
            tr_m = (df[split] == "train").values
            # Audit NP molecules in the actual test role for both partitions.
            te_m = (df[split] == "test").values & np_pool
            tr_ids = set(df.loc[tr_m, "molecule_chembl_id"])
            tr_ske = set(ske[tr_m])
            te_sk = ske[te_m]
            overlap.append({
                "endpoint": ep, "split": split,
                "n_train": int(tr_m.sum()), "n_test_np": int(te_m.sum()),
                "mol_overlap": int(len(set(df.loc[te_m, "molecule_chembl_id"]) & tr_ids)),
                "train_np_frac": float(np_pool[tr_m].mean()),
                "scaffold_overlap": int(len(set(te_sk) & tr_ske)),
                "test_scaffold_in_train_frac": float(np.mean([s in tr_ske for s in te_sk])),
            })

        # ---- A2 + A3 on NP cold start, A2 also on random
        for split in ("np_coldstart", "random"):
            tr_m = (df[split] == "train").values
            # Audit the actual test role. Under NP cold start, role=test is the
            # NP pool; role=test_id is only the in-domain control.
            te_m = (df[split] == "test").values
            te_idx = np.where(te_m)[0]
            # rows in train that are >= SIM_CUT to any test row
            keep = np.ones(tr_m.sum(), dtype=bool)
            chunk = 1024
            ref = Xfp[tr_m].astype(np.float32)
            nr = ref.sum(1)
            for s in range(0, len(te_idx), chunk):
                sub = Xfp[te_idx[s:s + chunk]].astype(np.float32)
                inter = sub @ ref.T
                un = sub.sum(1)[:, None] + nr[None, :] - inter
                sm = np.divide(inter, un, out=np.zeros_like(inter), where=un > 0)
                keep &= (sm.max(0) < SIM_CUT)

            filt = np.zeros(len(df), dtype=bool)
            idx_tr = np.where(tr_m)[0]
            filt[idx_tr[keep]] = True
            dropped += [{"endpoint": ep, "split": split, "n_train": int(tr_m.sum()),
                         "n_kept": int(keep.sum()), "drop_frac": float(1 - keep.mean())}]

            dropped += run(df, X, task, split, filt, SEEDS, "drop_sim", ep)

            # equal-data arm
            rng = np.random.default_rng(SEEDS[0])
            eq = np.zeros(len(df), dtype=bool)
            n_eq = min(EQ_N, int(tr_m.sum()))
            eq[rng.choice(idx_tr, n_eq, replace=False)] = True
            equal += run(df, X, task, split, eq, SEEDS, "equal_n", ep)

        print(f"[{ep}] done ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(overlap).to_csv(OUT / "overlap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dropped).to_csv(OUT / "drop_sim.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(equal).to_csv(OUT / "equal_n.csv", index=False, encoding="utf-8-sig")
    print("saved 3 csv files")


if __name__ == "__main__":
    main()
