"""Decompose the natural-product performance gap into chemical-distance and
domain-specific components (direct standardisation on the similarity bins).

Regression endpoints -> share of the MAE gap explained by re-weighting the
in-domain error profile to the NP similarity profile.
Classification endpoints -> AUROC compared inside a matched similarity window
(0.3-0.6), where both NP and in-domain molecules are represented.

Writes results/audit/np_gap_decomposition.csv, np_gap_classification.csv and
fig_np_gap.png.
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

OUT = C.RESULTS / "audit"
WINDOW = ["0.3-0.4", "0.4-0.5", "0.5-0.6"]
DISP = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB (fu)",
        "t12_micro": "Microsomal t1/2", "vdss": "Vdss",
        "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}


def decompose(bins: pd.DataFrame, ep: str, boot: int = 500, seed: int = 42) -> dict:
    np_t = bins[(bins.endpoint == ep) & (bins.split == "np_coldstart") & (bins.group == "all")]
    nn = bins[(bins.endpoint == ep) & (bins.split == "random") & (bins.group == "nonNP")]
    m = np_t[["bin", "n", "mae", "y_sd"]].rename(
        columns={"n": "n_np", "mae": "mae_np", "y_sd": "sd_np"}).merge(
        nn[["bin", "n", "mae", "y_sd"]].rename(
            columns={"n": "n_nn", "mae": "mae_nn", "y_sd": "sd_nn"}), on="bin", how="left")
    m = m.dropna()
    if m.empty:
        return {}
    w = m.n_np / m.n_np.sum()
    np_mae = float((w * m.mae_np).sum())
    nn_mae = float((m.n_nn * m.mae_nn).sum() / m.n_nn.sum())
    rew = float((w * m.mae_nn).sum())
    gap = np_mae - nn_mae
    explained = np_mae - rew

    # parametric bootstrap: bin MAEs are means of |error| over n molecules,
    # so their standard error is approximated by y_sd / sqrt(n)
    rng = np.random.default_rng(seed)
    se_np = (m.sd_np / np.sqrt(m.n_np)).to_numpy()
    se_nn = (m.sd_nn / np.sqrt(m.n_nn)).to_numpy()
    wv = w.to_numpy()
    pcts = []
    for _ in range(boot):
        a = rng.normal(m.mae_np.to_numpy(), se_np)
        b = rng.normal(m.mae_nn.to_numpy(), se_nn)
        np_b = (wv * a).sum()
        nn_b = (m.n_nn.to_numpy() * b).sum() / m.n_nn.sum()
        rew_b = (wv * b).sum()
        g = np_b - nn_b
        if g:
            pcts.append(100 * (np_b - rew_b) / g)
    lo, hi = (float(np.percentile(pcts, 2.5)), float(np.percentile(pcts, 97.5))) if pcts else (np.nan, np.nan)

    return {
        "endpoint": ep, "mae_np": np_mae, "mae_nonNP": nn_mae, "mae_nonNP_reweighted": rew,
        "gap": gap, "explained_by_similarity": explained,
        "explained_pct": 100 * explained / gap if gap else float("nan"),
        "explained_pct_lo": lo, "explained_pct_hi": hi,
        "n_NP": int(m.n_np.sum()), "n_nonNP_lowbin": int(m[m.bin.isin(["0.0-0.3", "0.3-0.4"])].n_nn.sum()),
    }


def matched_auroc(bins: pd.DataFrame, ep: str) -> dict:
    np_t = bins[(bins.endpoint == ep) & (bins.split == "np_coldstart") & (bins.group == "all")]
    nn = bins[(bins.endpoint == ep) & (bins.split == "random") & (bins.group == "all")]
    a = np_t[np_t.bin.isin(WINDOW)]
    b = nn[nn.bin.isin(WINDOW)]
    if a.empty or b.empty:
        return {}
    return {
        "endpoint": ep, "window": "0.3-0.6",
        "auroc_NP": float((a.n * a.auroc).sum() / a.n.sum()),
        "auroc_nonNP": float((b.n * b.auroc).sum() / b.n.sum()),
        "n_NP": int(a.n.sum()), "n_nonNP": int(b.n.sum()),
    }


def main() -> None:
    bins = pd.read_csv(OUT / "similarity_error_bins.csv")
    reg = [e for e in dict.fromkeys(bins.endpoint)
           if bins[(bins.endpoint == e)].mae.notna().any()]
    cls = [e for e in dict.fromkeys(bins.endpoint) if e not in reg]

    dec = pd.DataFrame([d for e in reg if (d := decompose(bins, e))])
    dec.to_csv(OUT / "np_gap_decomposition.csv", index=False, encoding="utf-8-sig")
    print(dec.round(3).to_string(index=False))

    # Vdss has only 84 in-domain molecules in its two lowest similarity bins and a
    # 0.02 MAE gap: the standardised share is numerically unstable, so it is kept in
    # the CSV but excluded from the figure.
    plot_dec = dec[(dec.gap >= 0.05) & dec.explained_pct.between(0, 100)].copy()

    cl = pd.DataFrame([d for e in cls if (d := matched_auroc(bins, e))])
    cl["delta"] = cl.auroc_NP - cl.auroc_nonNP
    cl.to_csv(OUT / "np_gap_classification.csv", index=False, encoding="utf-8-sig")
    print("\nmatched-similarity window (0.3-0.6) for classifiers:")
    print(cl.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1),
                             gridspec_kw={"width_ratios": [1.4, 1]})

    ax = axes[0]
    y = np.arange(len(plot_dec))
    pct = plot_dec.explained_pct.values
    ax.barh(y, pct, color="#4C72B0", label="explained by chemical distance")
    ax.barh(y, 100 - pct, left=pct, color="#C44E52", label="domain-specific residual")
    ax.errorbar(pct, y, xerr=[pct - plot_dec.explained_pct_lo.values,
                              plot_dec.explained_pct_hi.values - pct],
                fmt="none", ecolor="#333333", elinewidth=0.9, capsize=2.5)
    for i, r in enumerate(plot_dec.itertuples()):
        ax.text(3, i, f"{r.explained_pct:.0f}%", va="center", ha="left", fontsize=8, color="white")
        ax.text(101, i, f"gap {r.gap:.2f}", va="center", ha="left", fontsize=7, color="#444")
    ax.set_yticks(y)
    ax.set_yticklabels([DISP.get(e, e) for e in plot_dec.endpoint], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the NP-vs-in-domain error gap (%)", fontsize=8)
    ax.set_title("A  Regression: gap decomposition (95% CI)", fontsize=9, loc="left")
    ax.invert_yaxis()

    ax = axes[1]
    y = np.arange(len(cl))
    ax.barh(y - 0.19, cl.auroc_nonNP, height=0.36, color="#8C8C8C", label="in-domain")
    ax.barh(y + 0.19, cl.auroc_NP, height=0.36, color="#C44E52", label="natural product")
    for i, r in enumerate(cl.itertuples()):
        ax.text(r.auroc_NP + 0.008, i + 0.19, f"{r.auroc_NP:.2f}", va="center", fontsize=7)
        ax.text(r.auroc_nonNP + 0.008, i - 0.19, f"{r.auroc_nonNP:.2f}", va="center", fontsize=7, color="#555")
    ax.set_yticks(y)
    ax.set_yticklabels([DISP.get(e, e) for e in cl.endpoint], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC, similarity window 0.3-0.6", fontsize=8)
    ax.set_title("B  Classification: matched window", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    fig.tight_layout()
    out = OUT / "fig_np_gap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()



