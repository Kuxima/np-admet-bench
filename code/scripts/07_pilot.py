"""Pilot experiment: four evaluation regimes x four baselines, multi-seed.

Baselines: dummy, Tanimoto-kNN, LightGBM on ECFP4, LightGBM on RDKit 2D
descriptors. Every seed re-draws the random / scaffold / NP cold-start splits
(the temporal split is deterministic) and re-seeds LightGBM.

Writes
------
results/pilot/pilot_results_seeds.csv          metrics per (endpoint, seed, split, model)
results/pilot/predictions/{endpoint}.parquet   per-molecule y_true / y_pred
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

OUT = C.RESULTS / "pilot"
FEAT_DIR = C.PROCESSED / "features"
PRED_DIR = OUT / "predictions"

PILOT = [
    ("solubility", "regression"),
    ("logd", "regression"),
    ("ppb", "regression"),
    ("t12_micro", "regression"),
    ("vdss", "regression"),
    ("herg", "classification"),
    ("cyp3a4", "classification"),
    ("cyp2d6", "classification"),
]
SPLITS = ("random", "scaffold", "time", "np_coldstart")


def build_models(task: str, seed: int, which: list) -> list:
    out = []
    for name in which:
        if name == "dummy":
            out.append(M.DummyModel())
        elif name == "knn":
            out.append(M.KNNModel(k=5))
        elif name == "lgbm":
            out.append(M.LGBMModel(task=task, seed=seed))
        elif name == "desc":
            out.append(M.LGBMModel(task=task, seed=seed, name="lgbm_desc",
                                   params=dict(feature_fraction=0.8, num_leaves=63)))
        else:
            raise ValueError(f"unknown model {name}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", default="", help="逗号分隔的终点子集；留空则跑全部")
    ap.add_argument("--seeds", default="42", help="逗号分隔的随机种子")
    ap.add_argument("--splits", default=",".join(SPLITS), help="逗号分隔的划分子集")
    ap.add_argument("--models", default="dummy,knn,lgbm,desc", help="基线子集")
    ap.add_argument("--no-preds", action="store_true", help="不保存逐分子预测")
    args = ap.parse_args()

    todo = PILOT
    if args.endpoints:
        want = [s.strip() for s in args.endpoints.split(",") if s.strip()]
        todo = [(e, t) for e, t in PILOT if e in want]
        missing = set(want) - {e for e, _ in todo}
        if missing:
            raise SystemExit(f"unknown endpoints: {sorted(missing)}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    models = [s.strip() for s in args.models.split(",") if s.strip()]

    OUT.mkdir(parents=True, exist_ok=True)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    years = D.load_years()
    all_rows, keep_preds = [], not args.no_preds

    for ep, task in todo:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        need_fp = any(m in models for m in ("dummy", "knn", "lgbm"))
        X_fp = M.load_features(df, FEAT_DIR / f"{ep}_ecfp4.npy") if need_fp else None
        X_desc = None
        if "desc" in models:
            X_desc = M.load_descriptors(df, FEAT_DIR / f"{ep}_desc.npy")
        print(f"[{ep}] n={len(df):,} fp_shape="
              f"{None if X_fp is None else X_fp.shape} desc_shape="
              f"{None if X_desc is None else X_desc.shape} ({time.time()-t0:.1f}s)", flush=True)

        pred_chunks = []
        for seed in seeds:
            assign = S.build_all(df, np_col="is_np_any", seed=seed)
            for col in SPLITS:
                df[col] = assign[col].values

            for split in splits:
                roles = ("test", "test_id") if split == "np_coldstart" else ("test",)
                for name, X in (("fingerprint", X_fp), ("descriptor", X_desc)):
                    subset = [n for n in models
                              if (n != "desc") == (name == "fingerprint")]
                    if not subset:
                        continue
                    mods = build_models(task, seed, subset)
                    res, prs = M.run_scenario(df, split, task, X, mods,
                                              test_roles=roles, collect=keep_preds)
                    all_rows += [{"endpoint": ep, "task": task, "seed": seed, "split": r.split,
                                  "role": r.role, "model": r.model, "n": r.n, **r.metrics}
                                 for r in res]
                    if keep_preds:
                        pred_chunks += prs
            print(f"  seed={seed} done ({time.time()-t0:.1f}s)", flush=True)

        if keep_preds and pred_chunks:
            pdf = pd.concat(pred_chunks, ignore_index=True)
            pdf.insert(0, "endpoint", ep)
            pdf.insert(1, "task", task)
            pdf.to_parquet(PRED_DIR / f"{ep}.parquet", index=False)
            print(f"  predictions saved {len(pdf):,} rows", flush=True)

    new = pd.DataFrame(all_rows)
    path = OUT / "pilot_results_seeds.csv"
    if path.exists() and not new.empty:
        old = pd.read_csv(path)
        key = set(zip(new.endpoint, new.seed, new.split, new.role, new.model))
        keep = old[[(e, s, sp, r, m) not in key for e, s, sp, r, m in
                    zip(old.endpoint, old.seed, old.split, old.role, old.model)]]
        new = pd.concat([keep, new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8-sig")

    if seeds == [42] and set(splits) == set(SPLITS):
        single = new.drop(columns=["seed"])
        single.to_csv(OUT / "pilot_results.csv", index=False, encoding="utf-8-sig")
        with (OUT / "pilot_results.md").open("w", encoding="utf-8") as fh:
            fh.write("# 试点实验：四类划分 × 四个基线（seed 42）\n\n")
            for ep in dict.fromkeys(single.endpoint):
                sub = single[single.endpoint == ep]
                cols = [c for c in ("model", "split", "role", "n", "spearman", "mae", "r2",
                                    "auroc", "auprc", "mcc", "pos_rate") if c in sub.columns]
                fh.write(f"## {ep}（{sub.task.iloc[0]}）\n\n")
                fh.write(sub[cols].to_markdown(index=False, floatfmt=".3f"))
                fh.write("\n\n")
    print("saved", path)


if __name__ == "__main__":
    main()
