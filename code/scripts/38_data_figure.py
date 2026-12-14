"""Figure 1: data landscape — endpoint sizes, NP share, split composition.

Reads data/processed/*.parquet through src.data.load_endpoint so the numbers match
every downstream table. Writes results/figures/fig1_data_landscape.png and
results/figures/table1_endpoints.csv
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
from src import data as D  # noqa: E402
from src import splits as S  # noqa: E402

OUT = C.RESULTS / "figures"
EPS = [("solubility", "Solubility (logS)"), ("logd", "logD"), ("ppb", "PPB"),
       ("t12_micro", "Microsomal t1/2"), ("vdss", "Vdss*"), ("herg", "hERG"),
       ("cyp3a4", "CYP3A4"), ("cyp2d6", "CYP2D6")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    years = D.load_years()
    rows = []
    for ep, _ in EPS:
        df = D.load_endpoint(ep, years)
        rows.append({"endpoint": ep, "n": len(df),
                     "n_np": int(df["is_np_any"].sum()),
                     "np_frac": float(df["is_np_any"].mean() * 100)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table1_endpoints.csv", index=False, encoding="utf-8-sig")

    # split composition for the largest endpoint (representative)
    df = D.load_endpoint("solubility", years)
    assign = S.build_all(df, np_col="is_np_any", seed=42)

    fig = plt.figure(figsize=(11, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.1, 1.0], wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    labels = [d for _, d in EPS]
    x = np.arange(len(EPS))
    ax.barh(x, t.n, color="#DCE3EF", edgecolor="white")
    ax.barh(x, t.n_np, color="#8172B2", label="Natural product")
    for i, r in t.iterrows():
        ax.text(r.n * 1.01, i, f"{r.n:,}  ({r.n_np:,} NP, {r.np_frac:.1f}%)",
                va="center", fontsize=7.5)
    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Molecules with a curated label", fontsize=8)
    ax.set_title("A  Endpoint size, NP share", loc="left", fontsize=9)
    ax.set_xlim(0, t.n.max() * 1.22)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(axis="x", ls=":", alpha=0.4)

    ax = fig.add_subplot(gs[0, 1])
    ax.barh(x, t.n_np, color="#8172B2")
    for i, v in enumerate(t.n_np):
        ax.text(v + 8, i, f"{v:,}", va="center", fontsize=7.5)
    ax.set_yticks(x)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(0, t.n_np.max() * 1.28)
    ax.set_xlabel("NP molecules (absolute)", fontsize=8)
    ax.set_title("B  Absolute NP evidence", loc="left", fontsize=9)
    ax.grid(axis="x", ls=":", alpha=0.4)

    ax = fig.add_subplot(gs[0, 2])
    splits = ["random", "scaffold", "time", "np_coldstart"]
    comps = ["train", "valid", "test", "test_id"]
    colors = {"train": "#9DB2CE", "valid": "#C8D3E2", "test": "#C44E52", "test_id": "#8FA8CE"}
    bottom = np.zeros(len(splits))
    for c in comps:
        vals = [(assign[s] == c).sum() for s in splits]
        if sum(vals) == 0:
            continue
        ax.bar(range(len(splits)), vals, 0.62, bottom=bottom, color=colors[c],
               label=("held-out (in-domain)" if c == "test_id" else c))
        bottom += np.array(vals)
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels(["Rand", "Scaf", "Time", "NP"], fontsize=7.5)
    ax.set_ylabel("Molecules (solubility)", fontsize=8)
    ax.set_title("C  Split composition", loc="left", fontsize=9)
    ax.legend(fontsize=6.5, frameon=True, framealpha=0.9, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(axis="y", ls=":", alpha=0.4)

    fig.savefig(OUT / "fig1_data_landscape.png", dpi=300, bbox_inches="tight")
    print(t.to_string(index=False))
    print("saved fig1_data_landscape.png")


if __name__ == "__main__":
    main()
