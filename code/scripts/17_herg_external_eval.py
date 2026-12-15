"""Evaluate hERG models on an expanded natural-product test pool.

ChEMBL NP test set (331) is extended with 583 natural products that only exist
in the external CardioTox / Karim integrated dataset. The external compounds are
used for evaluation only - never for training - so the zero-shot setting holds.

Outputs
  results/herg_external/eval.csv
  results/herg_external/fig_external_np.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "herg_external"
FEAT = C.PROCESSED / "features"


def build_external() -> pd.DataFrame:
    d = pd.read_parquet(C.PROCESSED / "herg_external.parquet")
    npd = d[d.is_np_any].copy()
    chembl = pd.read_parquet(C.PROCESSED / "herg.parquet")
    known = set(chembl.ik_parent_full.dropna())
    npd = npd[~npd.ik_parent_full.isin(known)]
    # majority label per structure
    g = npd.groupby("ik_parent_full", as_index=False).agg(
        smiles_parent=("smiles_parent", "first"),
        ik_parent_conn=("ik_parent_conn", "first"),
        scaffold=("scaffold", "first"),
        label=("label", "mean"),
        n_ext=("label", "size"),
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
    X = M.load_features(df, FEAT / "herg_ecfp4.npy")
    asg = S.build_all(df, np_col="is_np_any")
    df["np_coldstart"] = asg["np_coldstart"].values

    tr = (df.np_coldstart == "train").values
    va = (df.np_coldstart == "valid").values
    te_chembl_np = (df.np_coldstart == "test").values
    te_ctrl = (df.np_coldstart == "test_id").values

    model = M.LGBMModel(task="classification", seed=42)
    model.fit(X[tr], df.label.values[tr], "classification", X[va], df.label.values[va])

    ext = build_external()
    Xe = M.morgan_matrix(ext.smiles_parent)
    print(f"external NP structures used for evaluation: {len(ext):,} "
          f"(positives {ext.label.mean():.1%})")

    from sklearn.metrics import average_precision_score, roc_auc_score

    def score(y, s):
        return {"n": len(y), "pos_rate": float(np.mean(y)),
                "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan"),
                "auprc": float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")}

    rows = []
    for name, mask, Xs, ys in [
        ("chembl_NP", te_chembl_np, X, df.label.values),
        ("chembl_in_domain_control", te_ctrl, X, df.label.values),
        ("external_NP", np.ones(len(ext), bool), Xe, ext.label.values),
        ("combined_NP", None, None, None),
    ]:
        if name == "combined_NP":
            s1 = model.predict(X[te_chembl_np])
            s2 = model.predict(Xe)
            y = np.concatenate([df.label.values[te_chembl_np], ext.label.values])
            s = np.concatenate([s1, s2])
        else:
            s = model.predict(Xs[mask]) if mask is not None and mask.shape[0] == len(Xs) else model.predict(Xs)
            y = ys[mask] if mask is not None and mask.shape[0] == len(ys) else ys
        r = score(y, s)
        r["test_set"] = name
        rows.append(r)
        print(name, r)

    res = pd.DataFrame(rows)[["test_set", "n", "pos_rate", "auroc", "auprc"]]
    res.to_csv(OUT / "eval.csv", index=False, encoding="utf-8-sig")

    # per-molecule predictions for downstream CIs / figures
    pred_frames = []
    s_chembl = model.predict(X[te_chembl_np])
    pred_frames.append(pd.DataFrame({"test_set": "chembl_NP", "y": df.label.values[te_chembl_np],
                                     "score": s_chembl}))
    s_ctrl = model.predict(X[te_ctrl])
    pred_frames.append(pd.DataFrame({"test_set": "chembl_in_domain_control",
                                     "y": df.label.values[te_ctrl], "score": s_ctrl}))
    s_ext = model.predict(Xe)
    pred_frames.append(pd.DataFrame({"test_set": "external_NP", "y": ext.label.values, "score": s_ext}))

    # similarity of external NP to training data
    _, sim = M._tanimoto_topk(Xe, X[tr], k=1)
    ext = ext.assign(sim=sim[:, 0])
    pred_frames[-1]["sim"] = sim[:, 0]
    pd.concat(pred_frames, ignore_index=True).to_csv(
        OUT / "predictions.csv", index=False, encoding="utf-8-sig")

    # structures are not redistributable for this subset: export InChIKey + label only
    ext[["ik_parent_full", "label", "sim", "source"]].to_csv(
        OUT / "external_np_similarity.csv", index=False, encoding="utf-8-sig")
    print("external NP max-sim: median %.3f, <0.4 %.1f%%" % (
        np.median(ext.sim), 100 * (ext.sim < 0.4).mean()))

    # AUROC by similarity bin (external NP only)
    from sklearn.metrics import roc_auc_score

    ext["score"] = model.predict(Xe)
    ext["bin"] = pd.cut(ext.sim, [0, 0.3, 0.4, 0.5, 0.6, 1.01],
                        labels=["0-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-1.0"])
    rows = []
    for b, g in ext.groupby("bin", observed=True):
        rows.append({"bin": str(b), "n": len(g), "pos_rate": g.label.mean(),
                     "auroc": roc_auc_score(g.label, g.score) if g.label.nunique() == 2 else np.nan})
    binstat = pd.DataFrame(rows)
    binstat.to_csv(OUT / "external_np_bins.csv", index=False, encoding="utf-8-sig")
    print(binstat.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
