"""Leakage audit and similarity-stratified error analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAYERS = {
    "L1_exact_molecule": "molecule_chembl_id",
    "L2_same_parent": "ik_parent_full",
    "L3_same_connectivity": "ik_parent_conn",
    "L4_same_scaffold": "scaffold",
}


def audit_split(df: pd.DataFrame, role_col: str, train_roles=("train",), test_roles=("test",)) -> dict:
    """Count test entries whose key also occurs in train, per leakage layer."""
    tr = df[df[role_col].isin(train_roles)]
    te = df[df[role_col].isin(test_roles)]
    out = {"split": role_col, "n_train": len(tr), "n_test": len(te)}
    for name, col in LAYERS.items():
        tr_keys = set(tr[col].dropna().astype(str))
        te_keys = te[col].fillna("").astype(str)
        hit = te_keys.isin(tr_keys) & (te_keys != "")
        out[name] = int(hit.sum())
        out[name + "_pct"] = round(100 * hit.mean(), 2) if len(te) else float("nan")
    return out


def near_duplicate_count(X_test: np.ndarray, X_train: np.ndarray, thr: float = 0.95) -> int:
    from .models import _tanimoto_topk

    if len(X_test) == 0 or len(X_train) == 0:
        return 0
    _, sim = _tanimoto_topk(X_test, X_train, k=1)
    return int((sim[:, 0] >= thr).sum())


def self_test() -> None:
    """Injection test: a copied structure must be reported by the audit."""
    df = pd.DataFrame({
        "molecule_chembl_id": ["a", "b", "c", "d"],
        "ik_parent_full": ["K1", "K2", "K1", "K3"],
        "ik_parent_conn": ["K1", "K2", "K1", "K3"],
        "scaffold": ["S1", "S2", "S1", "S3"],
        "role": ["train", "train", "test", "test"],
    })
    r = audit_split(df, "role")
    assert r["L2_same_parent"] == 1, r
    assert r["L4_same_scaffold"] == 1, r
    print("self-test ok: injected duplicate detected")


def similarity_strata(sim: np.ndarray, edges=(0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)) -> np.ndarray:
    return pd.cut(sim, bins=list(edges), right=False, labels=[f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(len(edges) - 1)])


def stratify_regression(y: np.ndarray, pred: np.ndarray, sim: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import mean_absolute_error

    df = pd.DataFrame({"y": y, "pred": pred, "sim": sim,
                       "bin": similarity_strata(sim)})
    rows = []
    for b, g in df.groupby("bin", observed=True):
        rows.append({"bin": str(b), "n": len(g), "mae": mean_absolute_error(g.y, g.pred),
                     "bias": float((g.pred - g.y).mean()),
                     "y_sd": float(g.y.std()), "pred_sd": float(g.pred.std()),
                     "sim_mean": float(g.sim.mean())})
    return pd.DataFrame(rows)


def stratify_classification(y: np.ndarray, score: np.ndarray, sim: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    df = pd.DataFrame({"y": y, "score": score, "sim": sim, "bin": similarity_strata(sim)})
    rows = []
    for b, g in df.groupby("bin", observed=True):
        auc = roc_auc_score(g.y, g.score) if g.y.nunique() == 2 else float("nan")
        rows.append({"bin": str(b), "n": len(g), "auroc": auc,
                     "pos_rate": float(g.y.mean()), "mean_score": float(g.score.mean()),
                     "sim_mean": float(g.sim.mean())})
    return pd.DataFrame(rows)
