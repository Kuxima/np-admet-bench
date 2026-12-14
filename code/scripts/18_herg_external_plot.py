"""Figure: hERG performance on the expanded NP test pool, with bootstrap CIs."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

OUT = C.RESULTS / "herg_external"
LABEL = {
    "chembl_in_domain_control": "in-domain control",
    "chembl_NP": "NP (ChEMBL, n=331)",
    "external_NP": "NP (external, n=583)",
}


def boot_auc(y, s, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(vals, [2.5, 97.5])


def main() -> None:
    pred = pd.read_csv(OUT / "predictions.csv")

    # combined pool
    np_rows = pred[pred.test_set.isin(["chembl_NP", "external_NP"])]
    comb = {"test_set": "combined_NP", "y": np_rows.y.values, "score": np_rows.score.values}

    order = ["chembl_in_domain_control", "chembl_NP", "external_NP"]
    stats = []
    for k in order:
        g = pred[pred.test_set == k]
        auc = roc_auc_score(g.y, g.score)
        lo, hi = boot_auc(g.y.values, g.score.values)
        stats.append({"set": LABEL[k], "auc": auc, "lo": lo, "hi": hi, "n": len(g)})
    auc = roc_auc_score(comb["y"], comb["score"])
    lo, hi = boot_auc(comb["y"], comb["score"])
    stats.append({"set": "combined NP (n=914)", "auc": auc, "lo": lo, "hi": hi, "n": len(comb["y"])})

    st = pd.DataFrame(stats)
    st.to_csv(OUT / "auroc_ci.csv", index=False, encoding="utf-8-sig")
    print(st.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))

    ax = axes[0]
    y = np.arange(len(st))[::-1]
    colors = ["#4C72B0", "#C44E52", "#DD8452", "#55A868"]
    ax.barh(y, st.auc, color=colors, height=0.6)
    ax.errorbar(st.auc, y, xerr=[st.auc - st.lo, st.hi - st.auc], fmt="none",
                ecolor="#333", capsize=3, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(st.set, fontsize=8)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC (95% bootstrap CI)")
    ax.set_title("hERG blockade, zero-shot on natural products", fontsize=10)
    ax.grid(axis="x", ls=":", alpha=0.4)

    ax = axes[1]
    b = pd.read_csv(OUT / "external_np_bins.csv")
    ax.plot(range(len(b)), b.auroc, "o-", color="#DD8452")
    for i, r in b.iterrows():
        ax.annotate(f"n={int(r.n)}", (i, r.auroc), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=6, color="#666")
    ax.set_xticks(range(len(b)))
    ax.set_xticklabels(b.bin, rotation=30, ha="right", fontsize=7)
    ax.set_xlabel("Max similarity to ChEMBL training set")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("External NP: performance tracks similarity", fontsize=10)
    ax.grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout()
    out = OUT / "fig_external_np.png"
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    main()
