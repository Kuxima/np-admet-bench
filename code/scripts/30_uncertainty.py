"""Module 12 — uncertainty: calibration, split conformal, applicability domain.

For each endpoint x split x seed, trains LightGBM baselines, predicts valid
(calibration set) and test (plus test_id for NP cold start), then:

  classification  Platt (logistic on logit) and isotonic on the calibration set
                  -> Brier, ECE, accuracy before/after
  regression      split conformal at 50/80/90% with calibration residuals
                  -> test coverage and interval width
  both            applicability domain: substructure novelty (fraction of ECFP4
                  on-bits absent from training) and Tanimoto-to-train top-1
  both            selective prediction risk-coverage curves ranked by AD

Writes results/uncertainty/{calib.csv, conformal.csv, conformal_strata.csv,
selective.csv, report.md, fig_*.png}
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src import data as D  # noqa: E402
from src import models as M  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "uncertainty"
FEAT = C.PROCESSED / "features"
SEEDS = [42, 1, 7]
SPLITS = ["random", "scaffold", "time", "np_coldstart"]
SIM_SPLITS = ["random", "time", "np_coldstart"]
LEVELS = [0.50, 0.80, 0.90]
EPS = [("solubility", "regression"), ("logd", "regression"), ("ppb", "regression"),
       ("t12_micro", "regression"), ("vdss", "regression"), ("herg", "classification"),
       ("cyp3a4", "classification"), ("cyp2d6", "classification")]
MODELS = {
    "lgbm_ecfp4": dict(feature_fraction=0.3, num_leaves=31),
    "lgbm_concat": dict(feature_fraction=0.8, num_leaves=63),
}
NAME = {"solubility": "溶解度", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
        "vdss": "Vdss*", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
GRID = np.linspace(0.1, 1.0, 10)


def ece(y, p, bins=15):
    p = np.clip(p, 0, 1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() / len(y) * abs(y[m].mean() - p[m].mean())
    return float(tot)


def platt(p_valid, y_valid, p_test):
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit(p_valid), y_valid)
    return lr.predict_proba(logit(p_test))[:, 1]


def novelty(X_test: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """Fraction of a molecule's on-bits that never occur in the training set."""
    seen = (X_train.sum(0) > 0)
    on = X_test > 0
    n_on = on.sum(1)
    unseen = (on & ~seen[None, :]).sum(1)
    return np.divide(unseen, n_on, out=np.zeros(len(X_test)), where=n_on > 0)


def risk_curve(y, pred, score, task):
    order = np.argsort(score)
    rows = []
    for cov in GRID:
        k = max(int(round(cov * len(y))), 3)
        sel = order[:k]
        if task == "regression":
            rows.append({"coverage": float(cov), "value": float(np.mean(np.abs(y[sel] - pred[sel])))})
        else:
            rows.append({"coverage": float(cov),
                         "value": float(np.mean((pred[sel] >= 0.5).astype(int) == y[sel]))})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    years = D.load_years()
    calib, conf, strata, sel = [], [], [], []

    for ep, task in EPS:
        t0 = time.time()
        df = D.load_endpoint(ep, years)
        Xfp = M.load_features(df, FEAT / f"{ep}_ecfp4.npy")
        Xd = M.load_descriptors(df, FEAT / f"{ep}_desc.npy")
        Xs = {"lgbm_ecfp4": Xfp, "lgbm_concat": np.hstack([Xd, Xfp]).astype(np.float32)}
        ycol = "label" if task == "classification" else "y"

        for seed in SEEDS:
            assign = S.build_all(df, np_col="is_np_any", seed=seed)
            for col in SPLITS:
                df[col] = assign[col].values
            for split in SPLITS:
                tr_m = (df[split] == "train").values
                va_m = (df[split] == "valid").values
                roles = ("test", "test_id") if split == "np_coldstart" else ("test",)
                te_m = (df[split] == "test").values | (df[split] == "test_id").values

                nov = novelty(Xfp[te_m], Xfp[tr_m])
                te_idx = np.where(te_m)[0]
                if split in SIM_SPLITS:
                    _, sim = M._tanimoto_topk(Xfp[te_m], Xfp[tr_m], 1)
                    sim1 = sim[:, 0]
                else:
                    sim1 = np.full(len(te_idx), np.nan)

                for mname, params in MODELS.items():
                    X = Xs[mname]
                    model = M.LGBMModel(task=task, seed=seed, name=mname, params=params)
                    model.fit(X[tr_m], df[ycol].values[tr_m].astype(float), task,
                              X[va_m], df[ycol].values[va_m].astype(float))
                    p_va = model.predict(X[va_m])
                    p_te_all = model.predict(X[te_m])
                    pos = {g: i for i, g in enumerate(te_idx)}

                    for role in roles:
                        rm = (df[split] == role).values[te_m]
                        idx_sel = np.where(rm)[0]
                        p = p_te_all[idx_sel]
                        y = df[ycol].values[te_idx[idx_sel]].astype(float)
                        nv = nov[idx_sel]
                        sm = sim1[idx_sel]
                        if len(y) < 20:
                            continue

                        if task == "classification":
                            yv = df[ycol].values[va_m].astype(float)
                            variants = {"raw": p,
                                        "platt": platt(p_va, yv, p),
                                        "isotonic": IsotonicRegression(out_of_bounds="clip",
                                                                       y_min=0, y_max=1)
                                        .fit(p_va, yv).predict(p)}
                            for tag, pv in variants.items():
                                calib.append({"endpoint": ep, "model": mname, "seed": seed,
                                              "split": split, "role": role, "method": tag,
                                              "brier": float(np.mean((pv - y) ** 2)),
                                              "ece": ece(y, pv),
                                              "acc": float(np.mean((pv >= .5).astype(int) == y)),
                                              "mean_conf": float(pv.mean())})
                            score = nv + (1 - sm) / 2 if np.isfinite(sm).any() else nv
                            for r in risk_curve(y, p, score, task):
                                sel.append({"endpoint": ep, "task": task, "model": mname,
                                            "seed": seed, "split": split, "role": role, **r})
                        else:
                            yv = df[ycol].values[va_m].astype(float)
                            res_va = np.abs(yv - p_va)
                            for lv in LEVELS:
                                q = float(np.quantile(res_va, lv, method="higher"))
                                ok = (y >= p - q) & (y <= p + q)
                                conf.append({"endpoint": ep, "model": mname, "seed": seed,
                                             "split": split, "role": role, "level": lv,
                                             "coverage": float(ok.mean()), "width": float(2 * q),
                                             "median_y_span": float(np.percentile(y, 95)
                                                                    - np.percentile(y, 5))})
                                if lv != 0.90:
                                    continue
                                bins = pd.qcut(sm, 4, labels=False, duplicates="drop") \
                                    if np.isfinite(sm).all() else np.zeros(len(sm), int)
                                for b in np.unique(bins):
                                    mm = bins == b
                                    strata.append({"endpoint": ep, "model": mname, "seed": seed,
                                                   "split": split, "role": role,
                                                   "stratum": f"sim_q{int(b)+1}",
                                                   "n": int(mm.sum()),
                                                   "sim_lo": float(np.nanmin(sm[mm])) if np.isfinite(sm).any() else np.nan,
                                                   "sim_hi": float(np.nanmax(sm[mm])) if np.isfinite(sm).any() else np.nan,
                                                   "coverage": float(ok[mm].mean())})
                                if "is_np_any" in df.columns:
                                    flag = df["is_np_any"].values[te_idx[idx_sel]].astype(bool)
                                    for v, lab in ((True, "NP"), (False, "non-NP")):
                                        mm = flag == v
                                        if mm.sum() < 20:
                                            continue
                                        strata.append({"endpoint": ep, "model": mname,
                                                       "seed": seed, "split": split,
                                                       "role": role, "stratum": lab,
                                                       "n": int(mm.sum()), "coverage":
                                                       float(ok[mm].mean())})
                            score = nv + (1 - sm) / 2 if np.isfinite(sm).any() else nv
                            for r in risk_curve(y, p, score, task):
                                sel.append({"endpoint": ep, "task": task, "model": mname,
                                            "seed": seed, "split": split, "role": role, **r})
        print(f"[{ep}] done ({time.time()-t0:.0f}s)", flush=True)

    pd.DataFrame(calib).to_csv(OUT / "calib.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(conf).to_csv(OUT / "conformal.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(strata).to_csv(OUT / "conformal_strata.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sel).to_csv(OUT / "selective.csv", index=False, encoding="utf-8-sig")
    print("saved 4 csv files")


if __name__ == "__main__":
    main()
