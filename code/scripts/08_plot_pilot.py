"""Plot the pilot split-degradation figure across all eight endpoints.

Panel A: regression endpoints, performance normalised to the random split
(fraction of the in-distribution ceiling retained).
Panel B: classification endpoints, absolute AUROC.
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

OUT = C.RESULTS / "pilot"
SPLITS = ["random", "scaffold", "time", "np_coldstart"]
LABELS = ["Random", "Scaffold", "Temporal", "NP cold start"]

REG = [("solubility", "#4C72B0", "Solubility"),
       ("logd", "#DD8452", "logD"),
       ("ppb", "#55A868", "PPB (fu)"),
       ("t12_micro", "#8172B3", "Microsomal t1/2"),
       ("vdss", "#937860", "Vdss")]
CLS = [("herg", "#C44E52", "hERG"),
       ("cyp3a4", "#DA8BC3", "CYP3A4"),
       ("cyp2d6", "#64B5CD", "CYP2D6")]


def series(res: pd.DataFrame, ep: str, metric: str) -> list[float]:
    sub = res[(res.endpoint == ep) & (res.model == "lgbm_ecfp4")]
    vals = []
    for s in SPLITS:
        r = sub[(sub.split == s) & (sub.role == "test")]
        vals.append(float(r[metric].iloc[0]) if len(r) else np.nan)
    return vals


def main() -> None:
    res = pd.read_csv(OUT / "pilot_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7),
                             gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    for ep, c, lab in REG:
        v = series(res, ep, "spearman")
        rel = [x / v[0] if v[0] else np.nan for x in v]
        ax.plot(range(len(SPLITS)), rel, marker="o", ms=4, lw=1.6, color=c, label=lab)
    ax.set_xticks(range(len(SPLITS)))
    ax.set_xticklabels(LABELS, fontsize=8, rotation=12)
    ax.set_ylabel("Spearman ρ relative to random split", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.axhline(1.0, ls=":", c="gray", lw=0.8)
    ax.set_title("A  Regression: fraction of in-distribution performance retained", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.grid(axis="y", ls=":", alpha=0.4)

    ax = axes[1]
    for ep, c, lab in CLS:
        v = series(res, ep, "auroc")
        ax.plot(range(len(SPLITS)), v, marker="o", ms=4, lw=1.6, color=c, label=lab)
    ax.set_xticks(range(len(SPLITS)))
    ax.set_xticklabels(LABELS, fontsize=8, rotation=12)
    ax.set_ylabel("AUROC (test)", fontsize=8)
    ax.set_ylim(0.5, 0.95)
    ax.axhline(0.5, ls=":", c="gray", lw=0.8)
    ax.set_title("B  Classification: absolute AUROC", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout()
    out = OUT / "fig_split_degradation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
