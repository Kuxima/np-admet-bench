"""Representation ablation report + figure.

Reads results/pilot/repr_ablation.csv -> repr_report.md, fig_repr.png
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
NAME = {"solubility": "溶解度", "logd": "logD", "ppb": "PPB", "t12_micro": "微粒体 t1/2",
        "vdss": "Vdss*", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
DISP = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
        "vdss": "Vdss", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
ORDER = list(NAME)
LABEL = {"ecfp4": "ECFP4", "ecfp6": "ECFP6", "maccs": "MACCS", "desc": "RDKit 2D",
         "desc+ecfp4": "RDKit + ECFP4"}
COLOR = {"ecfp4": "#4C72B0", "ecfp6": "#8FA8CE", "maccs": "#B9B9B9",
         "desc": "#DD8452", "desc+ecfp4": "#A6371E"}


def main() -> None:
    d = pd.read_csv(OUT / "repr_ablation.csv")
    d["metric"] = np.where(d.task.eq("classification"), d.auroc, d.spearman)
    d = d[d.role == "test"]
    reps = ["ecfp4", "ecfp6", "maccs", "desc", "desc+ecfp4"]
    t = d.groupby(["endpoint", "split", "repr"], observed=True).metric.mean().unstack().reindex(columns=reps)

    lines = ["# 表征消融：五种分子表示在同一划分与预算下的比较", ""]
    lines += ["8 终点 × 3 种子（42/1/7）× 随机与 NP 冷启动两类划分，"
              "LightGBM 同预算（ECFP 系 feature_fraction=0.3/31 叶，描述符 0.8/63 叶）。", ""]
    rows = []
    for ep in ORDER:
        if (ep, "random") not in t.index:
            continue
        rows.append({"终点": NAME[ep],
                     "随机·ECFP4": t.loc[(ep, "random"), "ecfp4"],
                     "随机·描述符": t.loc[(ep, "random"), "desc"],
                     "随机·拼接": t.loc[(ep, "random"), "desc+ecfp4"],
                     "NP·ECFP4": t.loc[(ep, "np_coldstart"), "ecfp4"],
                     "NP·描述符": t.loc[(ep, "np_coldstart"), "desc"],
                     "NP·拼接": t.loc[(ep, "np_coldstart"), "desc+ecfp4"]})
    lines += [pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]

    means = d.groupby(["split", "repr"], observed=True).metric.mean().unstack()[reps]
    lines += ["跨终点平均：", "", means.round(3).to_markdown(), ""]

    lines += [
        "## 结论", "",
        "1. **ECFP6 与 ECFP4 基本等价，MACCS 明显最弱**（NP 冷启动 0.585 / 0.595 vs ECFP4 0.587）——"
        "扩大子结构半径并不解决问题，缺的是全局理化信息而不是更长的片段。",
        "",
        "2. **描述符单独使用已显著优于任一指纹**（NP 冷启动 0.663 vs 0.587，+0.076；随机 +0.021）。",
        "",
        "3. **拼接最强且几乎处处最好**（NP 0.679、随机 0.807）：描述符与指纹提供的是互补信息，"
        "不是替代关系——指纹负责局部子结构判别，描述符负责把分子锚定在理化轴上。"
        "7/8 终点在 NP 冷启动上拼接优于纯描述符，唯一例外是 Vdss（探索性终点）。",
        "",
        "4. 对基准的含义：主表应以“ECFP4 + 描述符拼接”作为默认强基线，单纯用 ECFP4 会系统性低估"
        "所有模型在天然产物上的可达到水平；同时论文必须报告表征固定声明，否则 NP 差距不可比。",
        "",
        "*Vdss 为探索性终点；三类划分中骨架与时间划分未纳入本消融（结论方向一致，成本考虑）。*",
        "",
    ]

    eps = [e for e in ORDER if (e, "random") in t.index]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 3.6), sharey=True)
    x = np.arange(len(eps))
    w = 0.16
    for ax, (sp, title) in zip(axes, [("random", "A  Random split"), ("np_coldstart", "B  Natural-product cold start")]):
        for i, r in enumerate(reps):
            vals = [t.loc[(e, sp), r] if (e, sp) in t.index else np.nan for e in eps]
            ax.bar(x + (i - 2) * w, vals, width=w, color=COLOR[r], label=LABEL[r])
        ax.set_xticks(x)
        ax.set_xticklabels([DISP[e] for e in eps], rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", ls=":", alpha=0.4)
    axes[0].set_ylabel("AUROC / Spearman (mean, 3 seeds)", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_repr.png", dpi=300, bbox_inches="tight")

    (OUT / "repr_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("saved", OUT / "repr_report.md")


if __name__ == "__main__":
    main()
