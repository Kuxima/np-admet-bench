"""Figures for the similarity / leakage analysis."""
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

OUT = C.RESULTS / "audit"


def main() -> None:
    bins = pd.read_csv(OUT / "similarity_error_bins.csv")
    simdist = pd.read_csv(OUT / "similarity_distribution.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))

    # A: similarity distribution
    ax = axes[0]
    for g, color, lbl in (("NP", "#C44E52", "Natural products"),
                          ("nonNP", "#4C72B0", "Non-NP control")):
        for ep, ls in (("solubility", "-"), ("herg", "--")):
            s = simdist[(simdist.endpoint == ep) & (simdist.group == g)].sim.values
            if len(s) == 0:
                continue
            ax.hist(s, bins=np.arange(0, 1.02, 0.05), density=True,
                    histtype="step", lw=1.5, ls=ls, color=color,
                    label=f"{lbl} · {ep}")
    ax.set_xlabel("Max Tanimoto similarity to training set")
    ax.set_ylabel("Density")
    ax.set_title("Chemical distance of the NP test set", fontsize=10)
    ax.legend(fontsize=6, frameon=False)

    # B: solubility MAE vs similarity
    ax = axes[1]
    s = bins[(bins.endpoint == "solubility") & (bins.split == "random") & (bins.group == "all")]
    ax.plot(range(len(s)), s.mae.values, "o-", color="#4C72B0")
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s.bin.values, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Similarity bin")
    ax.set_ylabel("MAE (logS)")
    ax.set_title("Solubility error grows away from training data", fontsize=10)
    ax.grid(axis="y", ls=":", alpha=0.4)

    # C: hERG AUROC vs similarity
    ax = axes[2]
    r = bins[(bins.endpoint == "herg") & (bins.split == "random") & (bins.group == "all")]
    ax.plot(range(len(r)), r.auroc.values, "o-", color="#55A868", label="random split, all")
    n = bins[(bins.endpoint == "herg") & (bins.split == "np_coldstart") & (bins.group == "all")]
    ax.plot(np.arange(len(n)), n.auroc.values, "s--", color="#C44E52", label="NP cold start")
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels(r.bin.values, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Similarity bin")
    ax.set_ylabel("AUROC")
    ax.set_title("hERG: performance tracks similarity", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout()
    out = OUT / "fig_similarity_analysis.png"
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
