"""ChemBERTa baseline on the same four splits as the pilot.

python scripts/27_chemberta.py --endpoints herg --seeds 42 --splits random --epochs 4

Writes results/chemberta/chemberta_results.csv (append-safe per endpoint/seed/split).
"""
from __future__ import annotations

import argparse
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
from src.chemberta import ChemBERTaModel  # noqa: E402

OUT = C.RESULTS / "chemberta"

RUN = [
    ("solubility", "regression"),
    ("logd", "regression"),
    ("ppb", "regression"),
    ("t12_micro", "regression"),
    ("herg", "classification"),
    ("cyp3a4", "classification"),
    ("cyp2d6", "classification"),
    ("vdss", "regression"),
]


def append_rows(rows: list[dict]) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows)
    path = OUT / "chemberta_results.csv"
    if path.exists():
        old = pd.read_csv(path)
        key = set(zip(new.endpoint, new.seed, new.split, new.role))
        keep = old[[(e, s, sp, r) not in key for e, s, sp, r in
                    zip(old.endpoint, old.seed, old.split, old.role)]]
        new = pd.concat([keep, new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--splits", default="random,scaffold,time,np_coldstart")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    want = [s.strip() for s in args.endpoints.split(",") if s.strip()] or [e for e, _ in RUN]
    todo = [(e, t) for e, t in RUN if e in want]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not todo:
        raise SystemExit(f"no endpoint matched; available: {[e for e, _ in RUN]}")

    OUT.mkdir(parents=True, exist_ok=True)
    years = D.load_years()

    for ep, task in todo:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        y = df["label"].values.astype(float) if task == "classification" else df["y"].values.astype(float)
        smi = df["smiles_parent"].values
        print(f"[{ep}] n={len(df):,} ({time.time()-t0:.0f}s)", flush=True)

        for seed in seeds:
            assign = S.build_all(df, np_col="is_np_any", seed=seed)
            for col in ("random", "scaffold", "time", "np_coldstart"):
                df[col] = assign[col].values

            rows = []
            for split in splits:
                tr = (df[split] == "train").values
                va = (df[split] == "valid").values
                roles = ["test", "test_id"] if split == "np_coldstart" else ["test"]
                print(f"  [{ep}] seed={seed} {split}: train={tr.sum():,} valid={va.sum():,}",
                      flush=True)
                model = ChemBERTaModel(task=task, seed=seed, epochs=args.epochs,
                                       batch_size=args.batch_size, lr=args.lr)
                model.fit(None, y[tr], task, None, y[va],
                          smiles=smi[tr], smiles_val=smi[va])
                for role in roles:
                    te = (df[split] == role).values
                    if te.sum() == 0:
                        continue
                    pred = model.predict(smi[te])
                    m = M._metrics_cls(y[te], pred) if task == "classification" else M._metrics_reg(y[te], pred)
                    rows.append({"endpoint": ep, "task": task, "seed": seed, "split": split,
                                 "role": role, "model": "chemberta", "n": int(te.sum()), **m})
                    print(f"  {split:13s} {role:8s} n={te.sum():5d} "
                          f"{ {k: round(v, 3) for k, v in m.items()} } ({time.time()-t0:.0f}s)",
                          flush=True)
                append_rows(rows)
            print(f"  seed={seed} flushed ({time.time()-t0:.0f}s)", flush=True)

    print("saved", OUT / "chemberta_results.csv")


if __name__ == "__main__":
    main()
