"""Feature builders and baseline models for the ADMET benchmark."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

FP_BITS = 2048
FP_RADIUS = 2


def morgan_matrix(smiles: pd.Series, n_bits: int = FP_BITS, radius: int = FP_RADIUS) -> np.ndarray:
    """Dense uint8 ECFP matrix; rows with unparsable SMILES are all zeros."""
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        fp = gen.GetFingerprint(mol)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[i] = arr
    return out


def load_features(df: pd.DataFrame, cache: Path, smiles_col: str = "smiles_parent") -> np.ndarray:
    if cache.exists():
        X = np.load(cache)
        if X.shape[0] == len(df):
            return X
    X = morgan_matrix(df[smiles_col])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X


_DESC_CACHE: dict = {}


def descriptor_names() -> list[str]:
    from rdkit.Chem import Descriptors

    return [name for name, _ in Descriptors.descList]


def descriptor_matrix(smiles: pd.Series) -> np.ndarray:
    """Dense RDKit 2D descriptor matrix; failed descriptors become NaN."""
    from rdkit.Chem import Descriptors

    names = descriptor_names()
    funcs = [fn for _, fn in Descriptors.descList]
    out = np.full((len(smiles), len(names)), np.nan, dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        row = out[i]
        for j, fn in enumerate(funcs):
            try:
                v = fn(mol)
                if v is not None and np.isfinite(v) and abs(v) < 1e30:
                    row[j] = v
            except Exception:
                pass
    return out


def load_descriptors(df: pd.DataFrame, cache: Path, smiles_col: str = "smiles_parent") -> np.ndarray:
    if cache.exists():
        X = np.load(cache)
        if X.shape[0] == len(df):
            return X
    X = descriptor_matrix(df[smiles_col])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X


@dataclass
class Result:
    model: str
    split: str
    role: str
    n: int
    metrics: dict = field(default_factory=dict)


def _metrics_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import mean_absolute_error, r2_score

    if len(y_true) < 3:
        return {}
    rho = spearmanr(y_true, y_pred).statistic
    return {
        "spearman": float(rho) if np.isfinite(rho) else float("nan"),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _metrics_cls(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

    if len(np.unique(y_true)) < 2:
        return {}
    y_hat = (y_score >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
        "mcc": float(matthews_corrcoef(y_true, y_hat)),
        "pos_rate": float(y_true.mean()),
    }


def _tanimoto_topk(X_test: np.ndarray, X_train: np.ndarray, k: int, chunk: int = 512):
    """Return (idx, sim) of the k most similar training rows for each test row."""
    Xt = X_test.astype(np.float32)
    Xr = X_train.astype(np.float32)
    nt = Xt.sum(1)
    nr = Xr.sum(1)
    out_idx = np.zeros((len(Xt), k), dtype=np.int32)
    out_sim = np.zeros((len(Xt), k), dtype=np.float32)
    for s in range(0, len(Xt), chunk):
        e = min(s + chunk, len(Xt))
        inter = Xt[s:e] @ Xr.T
        union = nt[s:e, None] + nr[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        kk = min(k, sim.shape[1])
        part = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-vals, axis=1)
        out_idx[s:e, :kk] = np.take_along_axis(part, order, axis=1)
        out_sim[s:e, :kk] = np.take_along_axis(vals, order, axis=1)
    return out_idx, out_sim


class DummyModel:
    name = "dummy"

    def fit(self, X, y, task):
        self.task = task
        self.const = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.const)


class KNNModel:
    name = "knn_tanimoto"

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y, task):
        self.task = task
        self.y = y.astype(np.float32)
        self.Xtr = X
        return self

    def predict(self, X):
        idx, sim = _tanimoto_topk(X, self.Xtr, self.k)
        yv = self.y[idx]
        w = np.clip(sim, 1e-6, None)
        if self.task == "regression":
            return (yv * w).sum(1) / w.sum(1)
        return (yv * w).sum(1) / w.sum(1)


class LGBMModel:
    def __init__(self, task: str, seed: int = 42, n_estimators: int = 2000,
                 name: str = "lgbm_ecfp4", params: dict | None = None):
        self.task = task
        self.seed = seed
        self.n_estimators = n_estimators
        self.name = name
        self.extra = dict(params or {})

    def fit(self, X, y, task, X_val=None, y_val=None):
        import lightgbm as lgb

        params = dict(
            objective="l2" if task == "regression" else "binary",
            metric="rmse" if task == "regression" else "auc",
            learning_rate=0.05,
            num_leaves=31,
            min_data_in_leaf=20,
            feature_fraction=0.3,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=1.0,
            num_threads=16,
            verbosity=-1,
            seed=self.seed,
        )
        params.update(self.extra)
        dtrain = lgb.Dataset(X, label=y)
        valid_sets, callbacks = [], []
        if X_val is not None and len(X_val) > 0:
            valid_sets = [lgb.Dataset(X_val, label=y_val, reference=dtrain)]
            callbacks = [lgb.early_stopping(100, verbose=False)]
        self.booster = lgb.train(
            params, dtrain, num_boost_round=self.n_estimators,
            valid_sets=valid_sets, callbacks=callbacks,
        )
        return self

    def predict(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration or self.n_estimators)


def run_scenario(df: pd.DataFrame, role_col: str, task: str, X: np.ndarray,
                 models: list, test_roles=("test",), collect: bool = False):
    y = df["label"].values.astype(float) if task == "classification" else df["y"].values.astype(float)
    tr = (df[role_col] == "train").values
    va = (df[role_col] == "valid").values
    ids = df["molecule_chembl_id"].values
    results, preds = [], []
    for model in models:
        if isinstance(model, LGBMModel):
            model.fit(X[tr], y[tr], task, X[va], y[va])
        else:
            model.fit(X[tr], y[tr], task)
        for role in test_roles:
            mask = (df[role_col] == role).values
            if mask.sum() == 0:
                continue
            pred = model.predict(X[mask])
            m = _metrics_cls(y[mask], pred) if task == "classification" else _metrics_reg(y[mask], pred)
            results.append(Result(model.name, role_col, role, int(mask.sum()), m))
            if collect:
                preds.append(pd.DataFrame({"role": role, "model": model.name,
                                           "molecule_chembl_id": ids[mask],
                                           "y_true": y[mask], "y_pred": np.asarray(pred, dtype=float)}))
    if collect:
        return results, preds
    return results
