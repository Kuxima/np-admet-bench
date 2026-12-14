"""Aggregate multi-seed pilot and D-MPNN runs into mean / SD / 95% CI.

Outputs
-------
results/pilot/pilot_seed_summary.csv   (fingerprint baselines + D-MPNN if present)
results/pilot/fig_seed_ci.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

OUT = C.RESULTS / "pilot"
DISP = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB",
        "t12_micro": "t1/2", "vdss": "Vdss",
        "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}


def summarise(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    g = df.groupby(["endpoint", "task", "model", "split", "role"], observed=True)[metric_col]
    out = g.agg(n_seeds="count", mean="mean", sd="std").reset_index()
    out["stderr"] = out["sd"] / np.sqrt(out["n_seeds"])
    tcrit = stats.t.ppf(0.975, np.maximum(out["n_seeds"] - 1, 1))
    out["ci_lo"] = out["mean"] - tcrit * out["stderr"]
    out["ci_hi"] = out["mean"] + tcrit * out["stderr"]
    return out


def main() -> None:
    frames = []

    fp = pd.read_csv(OUT / "pilot_results_seeds.csv")
    fp["metric"] = np.where(fp.task.eq("classification"), fp.auroc, fp.spearman)
    s = summarise(fp, "metric")
    s["family"] = "fingerprint"
    frames.append(s)

    dpath = C.RESULTS / "dmpnn" / "dmpnn_results_seeds.csv"
    if dpath.exists():
        dp = pd.read_csv(dpath)
        dp["metric"] = np.where(dp.task.eq("classification"), dp.auroc, dp.spearman)
        sd = summarise(dp, "metric")
        sd["family"] = "dmpnn"
        frames.append(sd)

    tab = pd.concat(frames, ignore_index=True)
    tab.to_csv(OUT / "pilot_seed_summary.csv", index=False, encoding="utf-8-sig")

    # paired per-seed delta: D-MPNN minus LightGBM on identical splits
    if dpath.exists() and {"lgbm_ecfp4", "dmpnn_chemprop"} <= set(tab.model):
        a = fp[fp.model == "lgbm_ecfp4"][["endpoint", "split", "role", "seed", "metric"]]
        b = pd.read_csv(dpath)
        b["metric"] = np.where(b.task.eq("classification"), b.auroc, b.spearman)
        b = b[["endpoint", "split", "role", "seed", "metric"]]
        pair = a.merge(b, on=["endpoint", "split", "role", "seed"], suffixes=("_fp", "_dmpnn"))
        pair["delta"] = pair["metric_dmpnn"] - pair["metric_fp"]
        g = pair.groupby(["endpoint", "split", "role"], observed=True)["delta"]
        pd_ = g.agg(n_seeds="count", mean="mean", sd="std").reset_index()
        pd_["frac_pos"] = g.apply(lambda s: float((s > 0).mean())).values
        pd_["stderr"] = pd_["sd"] / np.sqrt(pd_["n_seeds"])
        tcrit = stats.t.ppf(0.975, np.maximum(pd_["n_seeds"] - 1, 1))
        pd_["ci_lo"] = pd_["mean"] - tcrit * pd_["stderr"]
        pd_["ci_hi"] = pd_["mean"] + tcrit * pd_["stderr"]
        pd_.to_csv(OUT / "paired_delta.csv", index=False, encoding="utf-8-sig")
        print("\npaired delta (D-MPNN - LightGBM) over shared seeds:")
        print(pd_.pivot_table(index="endpoint", columns=["split", "role"], values="mean",
                              observed=True).round(3).to_string())
        print("\nshare of seeds with delta > 0:")
        print(pd_.pivot_table(index="endpoint", columns=["split", "role"], values="frac_pos",
                              observed=True).round(2).to_string())

    # main-table view: LGBM and D-MPNN, test roles only
    keep_models = {"lgbm_ecfp4": "LightGBM", "dmpnn_chemprop": "D-MPNN"}
    view = tab[tab.model.isin(keep_models)].copy()
    view["model"] = view.model.map(keep_models)
    piv = view.pivot_table(index=["endpoint", "task"], columns=["model", "split", "role"],
                           values="mean", observed=True)
    print("\nmean over seeds (LGBM | D-MPNN):")
    print(piv.round(3).to_string())

    print("\nseed spread (SD), LGBM:")
    sd_view = view[view.model == "LightGBM"].pivot_table(
        index="endpoint", columns=["split", "role"], values="sd", observed=True)
    print(sd_view.round(3).to_string())

    # figure: four splits x two models, mean ± 95% CI, paired-delta significance
    avail = [m for m in ("LightGBM", "D-MPNN")
             if view[view.model == m].groupby("endpoint").n_seeds.max().min() >= 2]
    style = {"LightGBM": ("#4C72B0", -0.2), "D-MPNN": ("#C44E52", 0.2)}
    eps = [e for e in DISP if e in set(view.endpoint)]
    panels = [("random", "A  Random split"), ("scaffold", "B  Scaffold split"),
              ("time", "C  Time split"), ("np_coldstart", "D  Natural-product cold start")]
    sig_tab = pd_.set_index(["endpoint", "split", "role"]) if "pd_" in locals() else None
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6))
    for ax, (split, title) in zip(axes.ravel(), panels):
        x = np.arange(len(eps))
        tops = np.zeros(len(eps))
        for model in avail:
            color, off = style[model] if len(avail) > 1 else (style[model][0], 0.0)
            sub = view[(view.model == model) & (view.split == split) & (view.role == "test")]
            means, lo, hi = [], [], []
            for e in eps:
                row = sub[sub.endpoint == e]
                means.append(float(row["mean"].iloc[0]) if len(row) else np.nan)
                lo.append(float(row["ci_lo"].iloc[0]) if len(row) else np.nan)
                hi.append(float(row["ci_hi"].iloc[0]) if len(row) else np.nan)
            means, lo, hi = map(np.asarray, (means, lo, hi))
            ax.bar(x + off, means, width=0.38 if len(avail) > 1 else 0.55, color=color, label=model)
            ax.errorbar(x + off, means, yerr=[means - lo, hi - means],
                        fmt="none", ecolor="#333", elinewidth=0.9, capsize=2.5)
            tops = np.fmax(tops, np.nan_to_num(hi))
        if sig_tab is not None and len(avail) > 1:
            for i, e in enumerate(eps):
                key = (e, split, "test")
                if key not in sig_tab.index:
                    continue
                r = sig_tab.loc[key]
                sig = (r["ci_lo"] > 0) or (r["ci_hi"] < 0)
                y = tops[i] + 0.035
                ax.plot([x[i] - 0.2, x[i] + 0.2], [y, y], color="#555", lw=0.8)
                if sig:
                    c = "#C44E52" if r["mean"] > 0 else "#4C72B0"
                    ax.text(x[i], y + 0.006, "*", ha="center", va="bottom",
                            fontsize=14, color=c, fontweight="bold")
                else:
                    ax.text(x[i], y + 0.006, "ns", ha="center", va="bottom",
                            fontsize=6.5, color="#777")
        ax.set_xticks(x)
        ax.set_xticklabels([DISP[e] for e in eps], rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("AUROC / Spearman (mean, 95% CI)", fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", ls=":", alpha=0.4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.005,
             "* paired Δ (D-MPNN − LightGBM) 95% CI excludes 0 (n = 3 shared seeds);  ns = not significant;  "
             "red * = D-MPNN better, blue * = LightGBM better",
             ha="center", fontsize=7, color="#444")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    path = OUT / "fig_seed_ci.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
