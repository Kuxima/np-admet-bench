"""Leakage audit + similarity-stratified error analysis.

Outputs
-------
results/audit/leak_audit.csv
results/audit/similarity_error_bins.csv
results/audit/fig_similarity_error.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import audit as A  # noqa: E402
from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "audit"
FEAT_DIR = C.PROCESSED / "features"
SPLIT_COLS = ("random", "scaffold", "time", "np_coldstart")

AUDIT_SET = [
    ("solubility", "regression"), ("logd", "regression"), ("ppb", "regression"),
    ("t12_micro", "regression"), ("vdss", "regression"),
    ("herg", "classification"), ("cyp3a4", "classification"), ("cyp2d6", "classification"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="", help="逗号分隔的终点子集；留空则跑全部")
    args = ap.parse_args()
    todo = AUDIT_SET
    if args.endpoints:
        want = {s.strip() for s in args.endpoints.split(",") if s.strip()}
        todo = [(e, t) for e, t in AUDIT_SET if e in want]

    OUT.mkdir(parents=True, exist_ok=True)
    A.self_test()
    years = pd.read_parquet(C.PROCESSED / "molecule_year.parquet")

    audit_rows, bin_rows = [], []

    for ep, task in todo:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        X = M.load_features(df, FEAT_DIR / f"{ep}_ecfp4.npy")
        assign = S.build_all(df, np_col="is_np_any")
        for col in SPLIT_COLS:
            df[col] = assign[col].values

        # ---------- leakage audit ----------
        for split in SPLIT_COLS:
            test_roles = ("test",) if split != "np_coldstart" else ("test", "test_id")
            for role in test_roles:
                tr = (df[split] == "train").values
                te = (df[split] == role).values
                r = A.audit_split(df, split, test_roles=(role,))
                r["role"] = role
                r["endpoint"] = ep
                r["L5_near_dup_095"] = A.near_duplicate_count(X[te], X[tr], thr=0.95)
                r["L5_near_dup_095_pct"] = round(100 * r["L5_near_dup_095"] / max(te.sum(), 1), 2)
                audit_rows.append(r)
        print(f"[{ep}] audit done ({time.time()-t0:.1f}s)")

        # ---------- similarity-stratified error ----------
        y_all = df["label"].values.astype(float) if task == "classification" else df["y"].values.astype(float)
        for split in ("random", "scaffold", "np_coldstart"):
            tr = (df[split] == "train").values
            te = (df[split] == "test").values
            model = M.LGBMModel(task=task, seed=42)
            va = (df[split] == "valid").values
            model.fit(X[tr], y_all[tr], task, X[va], y_all[va])
            pred = model.predict(X[te])
            _, sim = M._tanimoto_topk(X[te], X[tr], k=1)
            sim = sim[:, 0]
            is_np = df.loc[te, "is_np_any"].fillna(False).values.astype(bool)
            for grp, mask in (("all", np.ones(len(sim), bool)), ("NP", is_np), ("nonNP", ~is_np)):
                if mask.sum() < 30:
                    continue
                if task == "regression":
                    tab = A.stratify_regression(y_all[te][mask], pred[mask], sim[mask])
                else:
                    tab = A.stratify_classification(y_all[te][mask], pred[mask], sim[mask])
                tab.insert(0, "group", grp)
                tab.insert(0, "split", split)
                tab.insert(0, "endpoint", ep)
                bin_rows.append(tab)
            print(f"  [{ep}] strata {split} done ({time.time()-t0:.1f}s)")

    new_audit = pd.DataFrame(audit_rows)
    new_bins = pd.concat(bin_rows, ignore_index=True) if bin_rows else pd.DataFrame()

    def _merge(path: Path, new: pd.DataFrame) -> None:
        if new.empty:
            return
        if path.exists():
            old = pd.read_csv(path)
            old = old[~old.endpoint.isin(set(new.endpoint))]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False, encoding="utf-8-sig")

    _merge(OUT / "leak_audit.csv", new_audit)
    _merge(OUT / "similarity_error_bins.csv", new_bins)
    print("saved", OUT)


if __name__ == "__main__":
    main()

