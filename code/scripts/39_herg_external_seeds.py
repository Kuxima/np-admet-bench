"""External hERG evaluation, multi-seed and with the strong (RDKit+ECFP4) features.

The original external evaluation (17_herg_external_eval.py) used ECFP4 only and
a single seed. This script repeats it for three seeds with the concatenated
representation that is the benchmark's strong baseline, so the zero-shot number
can be reported with an SD instead of a point estimate.

Training never sees external compounds: the NP cold-start split trains on ChEMBL
non-NP molecules only.

Writes results/herg_external/eval_seeds.csv and bins_seeds.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "herg_external"
FEAT = C.PROCESSED / "features"
SEEDS = [42, 1, 7]


def build_external() -> pd.DataFrame:
    d = pd.read_parquet(C.PROCESSED / "herg_external.parquet")
    npd = d[d.is_np_any].copy()
    chembl = pd.read_parquet(C.PROCESSED / "herg.parquet")
    known = set(chembl.ik_parent_full.dropna())
    npd = npd[~npd.ik_parent_full.isin(known)]
    g = npd.groupby("ik_parent_full", as_index=False).agg(
        smiles_parent=("smiles_parent", "first"),
        label=("label", "mean"),
        source=("source", "first"),
    )
    g["label"] = (g["label"] >= 0.5).astype(int)
    return g


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    years = pd.read_parquet(C.PROCESSED / "molecule_year.parquet")
    df = pd.read_parquet(C.PROCESSED / "herg.parquet").merge(
        years[["molecule_chembl_id", "year_med"]], on="molecule_chembl_id", how="left")
    df = df.rename(columns={"year_med": "year"}).reset_index(drop=True)
    Xfp = M.load_features(df, FEAT / "herg_ecfp4.npy")
    Xd = M.load_descriptors(df, FEAT / "herg_desc.npy")
    X = np.hstack([Xd, Xfp]).astype(np.float32)

    ext = build_external()
    Xe = np.hstack([M.descriptor_matrix(ext.smiles_parent), M.morgan_matrix(ext.smiles_parent)])
    Xe = Xe.astype(np.float32)
    print(f"external NP structures: {len(ext):,} (positives {ext.label.mean():.1%})")

    rows, bins = [], []
    for seed in SEEDS:
        asg = S.build_all(df, np_col="is_np_any", seed=seed)["np_coldstart"].values
        tr = asg == "train"
        va = asg == "valid"
        np_m = asg == "test"
        ctrl = asg == "test_id"
        model = M.LGBMModel(task="classification", seed=seed, name="lgbm_concat",
                            params=dict(feature_fraction=0.8, num_leaves=63))
        model.fit(X[tr], df.label.values[tr], "classification", X[va], df.label.values[va])

        s_np = model.predict(X[np_m])
        s_ctrl = model.predict(X[ctrl])
        s_ext = model.predict(Xe)
        for name, y, s in (("chembl_NP", df.label.values[np_m], s_np),
                           ("chembl_in_domain_control", df.label.values[ctrl], s_ctrl),
                           ("external_NP", ext.label.values, s_ext),
                           ("combined_NP", np.concatenate([df.label.values[np_m], ext.label.values]),
                            np.concatenate([s_np, s_ext]))):
            rows.append({"test_set": name, "seed": seed, "n": len(y),
                         "pos_rate": float(y.mean()),
                         "auroc": float(roc_auc_score(y, s)),
                         "auprc": float(average_precision_score(y, s))})

        # similarity of external molecules to training molecules, ECFP4 space
        _, sim = M._tanimoto_topk(M.morgan_matrix(ext.smiles_parent), Xfp[tr], k=1)
        ext_s = sim[:, 0]
        cut = pd.cut(ext_s, [0, 0.3, 0.4, 0.5, 0.6, 1.01],
                     labels=["0-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-1.0"])
        for b in cut.categories:
            m = np.asarray(cut == b)
            if m.sum() < 20 or len(np.unique(ext.label.values[m])) < 2:
                continue
            bins.append({"seed": seed, "bin": str(b), "n": int(m.sum()),
                         "pos_rate": float(ext.label.values[m].mean()),
                         "auroc": float(roc_auc_score(ext.label.values[m], s_ext[m]))})
        print(f"[seed={seed}] external AUROC {rows[-2]['auroc']:.3f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "eval_seeds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bins).to_csv(OUT / "bins_seeds.csv", index=False, encoding="utf-8-sig")

    t = pd.DataFrame(rows).groupby("test_set").agg(
        n=("n", "first"), pos_rate=("pos_rate", "first"),
        auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
        auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std")).round(3)
    print(t.to_string())
    print("saved eval_seeds.csv, bins_seeds.csv")


if __name__ == "__main__":
    main()
