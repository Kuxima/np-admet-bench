"""Compare the D-MPNN baseline with the fingerprint baselines.

Outputs results/dmpnn/dmpnn_vs_fingerprint.csv and fig_dmpnn.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

OUT = C.RESULTS / "dmpnn"
DISP = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB (fu)",
        "t12_micro": "Microsomal t1/2", "herg": "hERG",
        "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}


def pick(df: pd.DataFrame, ep: str, split: str, role: str, metric: str) -> float:
    s = df[(df.endpoint == ep) & (df.split == split) & (df.role == role)]
    return float(s[metric].iloc[0]) if len(s) else np.nan


def main() -> None:
    fp = pd.read_csv(C.RESULTS / "pilot" / "pilot_results.csv")
    dp = pd.read_csv(OUT / "dmpnn_results.csv")

    rows = []
    for ep, g in dp.groupby("endpoint", sort=False):
        task = g.task.iloc[0]
        met = "auroc" if task == "classification" else "spearman"
        fp_ep = fp[fp.endpoint == ep]
        rows.append({
            "endpoint": ep, "task": task, "metric": "AUROC" if task == "classification" else "Spearman",
            "lgbm_random": pick(fp_ep[fp_ep.model == "lgbm_ecfp4"], ep, "random", "test", met),
            "dmpnn_random": pick(g, ep, "random", "test", met),
            "lgbm_np": pick(fp_ep[fp_ep.model == "lgbm_ecfp4"], ep, "np_coldstart", "test", met),
            "dmpnn_np": pick(g, ep, "np_coldstart", "test", met),
            "lgbm_in": pick(fp_ep[fp_ep.model == "lgbm_ecfp4"], ep, "np_coldstart", "test_id", met),
            "dmpnn_in": pick(g, ep, "np_coldstart", "test_id", met),
            "lgbm_scaffold": pick(fp_ep[fp_ep.model == "lgbm_ecfp4"], ep, "scaffold", "test", met),
            "dmpnn_scaffold": pick(g, ep, "scaffold", "test", met),
            "lgbm_time": pick(fp_ep[fp_ep.model == "lgbm_ecfp4"], ep, "time", "test", met),
            "dmpnn_time": pick(g, ep, "time", "test", met),
        })
    tab = pd.DataFrame(rows)
    tab["lgbm_retention"] = tab.lgbm_np / tab.lgbm_in
    tab["dmpnn_retention"] = tab.dmpnn_np / tab.dmpnn_in
    tab.to_csv(OUT / "dmpnn_vs_fingerprint.csv", index=False, encoding="utf-8-sig")
    print(tab.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})

    ax = axes[0]
    x = np.arange(len(tab))
    ax.bar(x - 0.2, tab.lgbm_random, width=0.38, color="#4C72B0", label="LightGBM (ECFP4)")
    ax.bar(x + 0.2, tab.dmpnn_random, width=0.38, color="#C44E52", label="D-MPNN (Chemprop)")
    ax.set_xticks(x)
    ax.set_xticklabels([DISP.get(e, e) for e in tab.endpoint], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Random split: AUROC / Spearman", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("A  In-distribution performance", fontsize=9, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    ax.grid(axis="y", ls=":", alpha=0.4)

    ax = axes[1]
    ax.bar(x - 0.2, tab.lgbm_retention, width=0.38, color="#4C72B0", label="LightGBM")
    ax.bar(x + 0.2, tab.dmpnn_retention, width=0.38, color="#C44E52", label="D-MPNN")
    ax.set_xticks(x)
    ax.set_xticklabels([DISP.get(e, e) for e in tab.endpoint], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("NP performance / in-domain control", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, ls=":", c="gray", lw=0.8)
    ax.set_title("B  How much of the in-domain skill survives on NPs", fontsize=9, loc="left")
    ax.grid(axis="y", ls=":", alpha=0.4)
    

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.01))
    path = OUT / "fig_dmpnn.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()

