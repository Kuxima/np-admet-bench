"""Summarise the pilot grid into one row per endpoint (LGBM + kNN)."""
from __future__ import annotations

import numpy as np
import pandas as pd

R = pd.read_csv("results/pilot/pilot_results.csv")
R["metric"] = np.where(R.task.eq("classification"), R.auroc, R.spearman)


def get(ep, split, role, model):
    s = R[(R.endpoint == ep) & (R.split == split) & (R.role == role) & (R.model == model)]
    return float(s.metric.iloc[0]) if len(s) else np.nan


rows = []
for ep, g in R.groupby("endpoint", sort=False):
    task = g.task.iloc[0]
    met = "AUROC" if task == "classification" else "Spearman"
    rand = get(ep, "random", "test", "lgbm_ecfp4")
    scaf = get(ep, "scaffold", "test", "lgbm_ecfp4")
    tim = get(ep, "time", "test", "lgbm_ecfp4")
    npc = get(ep, "np_coldstart", "test", "lgbm_ecfp4")
    idm = get(ep, "np_coldstart", "test_id", "lgbm_ecfp4")
    knn = get(ep, "np_coldstart", "test", "knn_tanimoto")
    knn_id = get(ep, "np_coldstart", "test_id", "knn_tanimoto")
    n_np = int(g[(g.split == "np_coldstart") & (g.role == "test") & (g.model == "lgbm_ecfp4")].n.iloc[0])
    rows.append(dict(endpoint=ep, metric=met, n_NP=n_np, random=rand, scaffold=scaf, time=tim,
                     np_cold=npc, in_domain=idm,
                     np_over_in=(npc / idm if idm else np.nan),
                     knn_np=knn, knn_in=knn_id,
                     knn_np_over_in=(knn / knn_id if knn_id else np.nan)))

s = pd.DataFrame(rows)
s.to_csv("results/pilot/pilot_summary.csv", index=False, encoding="utf-8-sig")
print(s.round(3).to_string(index=False))
