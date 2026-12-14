"""Report + figure for the multi-seed external hERG evaluation.

Writes results/herg_external/report_seeds.md and fig_external_seeds.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results" / "herg_external"
EOLD = OUT.parent / "herg_external"


def main() -> None:
    e = pd.read_csv(OUT / "eval_seeds.csv")
    b = pd.read_csv(OUT / "bins_seeds.csv")
    old = pd.read_csv(OUT / "eval.csv") if (OUT / "eval.csv").exists() else None

    g = e.groupby("test_set").agg(n=("n", "first"), pos=("pos_rate", "first"),
                                  auroc_m=("auroc", "mean"), auroc_sd=("auroc", "std"),
                                  auprc_m=("auprc", "mean"), auprc_sd=("auprc", "std")).round(3)

    lines = ["# 外部 hERG 零样本评估（多种子、强表征）", "",
             "训练侧只使用 ChEMBL 非 NP 分子（NP 冷启动划分），外部天然产物**从不参与训练**。"
             "外部池 = CardioTox/Karim 数据中未出现在 ChEMBL 的 583 个天然产物（阳性 27.3%）。", "",
             "## 结果", "",
             g.to_markdown(), ""]

    np_m = g.loc["chembl_NP", "auroc_m"]
    ctl_m = g.loc["chembl_in_domain_control", "auroc_m"]
    ext_m = g.loc["external_NP", "auroc_m"]
    lines += [f"- ChEMBL 内的 NP 测试集 {np_m:.3f}，同划分的域内对照 {ctl_m:.3f}："
              f"**在强表征下两者只差 {ctl_m - np_m:.3f}**。",
              f"- 完全外部的 583 个天然产物 {ext_m:.3f} ± {g.loc['external_NP','auroc_sd']:.3f}，"
              "跨种子极稳（SD 0.005），说明这个外推水平不是种子偶然。",
              f"- 合并 NP 池（914 个）{g.loc['combined_NP','auroc_m']:.3f}。", ""]

    if old is not None:
        lines += ["## 与旧口径的对照", "",
                  "旧评估用 ECFP4 单种子，同一外部池 AUROC "
                  f"{old[old.test_set=='external_NP'].auroc.iloc[0]:.3f}；"
                  "改用 RDKit+ECFP4 拼接后升到 "
                  f"{ext_m:.3f}（+{ext_m - old[old.test_set=='external_NP'].auroc.iloc[0]:.3f}）。"
                  "同一个外部集、同一训练协议，唯一变化是表征：这再次把差距归到表征上。", "",
                  f"同时，ChEMBL 内 NP 与域内对照的差距也从 "
                  f"{(old[old.test_set=='chembl_in_domain_control'].auroc.iloc[0] - old[old.test_set=='chembl_NP'].auroc.iloc[0]):.3f}"
                  f"（ECFP4）降到 {ctl_m - np_m:.3f}（拼接）。", ""]

    bb = b.groupby("bin").agg(n=("n", "mean"), pos=("pos_rate", "mean"),
                              auroc=("auroc", "mean"), sd=("auroc", "std")).round(3)
    lines += ["## 按与训练集相似度分箱", "", bb.to_markdown(), "",
              "这里出现一个与 conformal 结论**不一致**的现象：外部集上 AUROC 并不随相似度单调上升"
              "（0–0.3 箱 0.82、0.4–0.5 箱 0.74）。原因可能是外部集的标签来自不同数据源"
              "（测定口径、阳性判定不同），相似度高不等于标签口径一致。",
              "",
              "写作时必须把这条与「相似度越高覆盖越好」的结论分开："
              "**适用域分数能预测自己的误差大小（conformal 分层证据），但不能保证外部集上的排序质量**。", ""]
    (OUT / "report_seeds.md").write_text("\n".join(lines), encoding="utf-8")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    ax = axes[0]
    order = ["external_NP", "combined_NP", "chembl_NP", "chembl_in_domain_control"]
    lab = {"external_NP": "External NP\n(583, never seen)", "combined_NP": "Combined NP\n(914)",
           "chembl_NP": "ChEMBL NP\n(331)", "chembl_in_domain_control": "In-domain control\n(3,136)"}
    vals = [g.loc[k, "auroc_m"] for k in order]
    errs = [g.loc[k, "auroc_sd"] for k in order]
    cols = ["#8172B2", "#9C8FBF", "#C44E52", "#4C72B0"]
    ax.bar(range(len(order)), vals, 0.6, yerr=errs, capsize=3, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([lab[k] for k in order], fontsize=7.5)
    ax.set_ylim(0.6, 0.95)
    ax.set_ylabel("AUROC (mean over 3 seeds)", fontsize=8)
    ax.set_title("A  Zero-shot hERG transfer", loc="left", fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.4)

    ax = axes[1]
    bm = bb.reset_index()
    ax.bar(range(len(bm)), bm.auroc, 0.6, yerr=bm.sd, capsize=3, color="#8172B2")
    ax.axhline(0.5, color="#888", ls="--", lw=1)
    ax.set_xticks(range(len(bm)))
    ax.set_xticklabels([f"{r.bin}\n(n={int(r.n)})" for r in bm.itertuples()], fontsize=7)
    ax.set_ylim(0.5, 0.95)
    ax.set_xlabel("Tanimoto similarity to training set", fontsize=8)
    ax.set_ylabel("AUROC on external NP", fontsize=8)
    ax.set_title("B  No monotone similarity trend", loc="left", fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig_external_seeds.png", dpi=300, bbox_inches="tight")
    print(g.to_string())
    print("saved report_seeds.md + fig_external_seeds.png")


if __name__ == "__main__":
    main()
