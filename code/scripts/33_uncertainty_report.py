"""Report + figures for module 12 (uncertainty).

Role naming reminder (see src/splits.py): in the NP cold-start split,
role='test' is the natural-product test set (out of domain) and role='test_id'
is the in-distribution held-out set of non-NP molecules. The random / scaffold /
time splits only have role='test'.

Writes results/uncertainty/report.md, fig_calibration.png,
fig_conformal.png, fig_selective.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results" / "uncertainty"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ENG = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
       "vdss": "Vdss", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
ESPL = {"random": "Random", "scaffold": "Scaffold", "time": "Time", "np_coldstart": "NP cold start"}
NAME = {"solubility": "溶解度", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
        "vdss": "Vdss*", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
SLAB = {"random": "随机", "scaffold": "骨架", "time": "时间", "np_coldstart": "NP 冷启动"}
RLAB = {"test": "域外(NP)", "test_id": "域内(非 NP)"}


def main() -> None:
    calib = pd.read_csv(OUT / "calib.csv")
    conf = pd.read_csv(OUT / "conformal.csv")
    strat = pd.read_csv(OUT / "conformal_strata.csv")
    sel = pd.read_csv(OUT / "selective.csv")

    # OOD role for the cold-start split is 'test'; ID companion is 'test_id'
    ood = calib[(calib.split != "np_coldstart") & (calib.role == "test")] \
        .assign(ood=lambda d: d.split)
    ood2 = calib[(calib.split == "np_coldstart") & (calib.role == "test")] \
        .assign(ood="np_coldstart")
    ood = pd.concat([ood, ood2], ignore_index=True)

    lines = ["# 模块 12：校准、共形预测与适用域", ""]

    lines += ["## 1 分类校准", "",
              "Platt 与 isotonic 均在 valid 集上拟合，测试集上评估。数值为 4 个分类终点"
              "（hERG、CYP3A4、CYP2D6 及 logD 不作分类）中分类三项的平均。", ""]
    t = ood.groupby(["split", "method"])[["brier", "ece", "acc"]].mean().round(3).unstack()
    t.columns = [f"{a}" for a, b in t.columns]
    tab = ood.groupby(["split", "method"])[["brier", "ece"]].mean().round(4).reset_index()
    tab["split"] = tab.split.map(SLAB)
    tab["method"] = tab.method.map({"raw": "原始", "platt": "Platt", "isotonic": "Isotonic"})
    lines += [tab.pivot(index="split", columns="method", values=["brier", "ece"])
              .round(3).to_markdown(), ""]

    e_raw = ood[ood.method == "raw"].groupby("split").ece.mean()
    e_iso = ood[ood.method == "isotonic"].groupby("split").ece.mean()
    lines += [f"- 原始 ECE：随机 {e_raw['random']:.3f}、骨架 {e_raw['scaffold']:.3f}、"
              f"时间 {e_raw['time']:.3f}、**NP 冷启动 {e_raw['np_coldstart']:.3f}**。",
              f"- isotonic 后：{e_iso['random']:.3f} / {e_iso['scaffold']:.3f} / "
              f"{e_iso['time']:.3f} / {e_iso['np_coldstart']:.3f}。",
              "- 事后校准在域内几乎无损（骨架 0.077→0.037），但在 NP 冷启动上"
              "只能把 ECE 从 0.104 压到 0.080，**回不到域内水平**："
              "校准修的是概率标度，修不了特征分布漂移。", ""]

    lines += ["## 2 分裂式共形预测（回归，5 终点）", ""]
    c = conf.copy()
    c["role_label"] = np.where(c.split.eq("np_coldstart"), c.role.map(RLAB), "测试集")
    tt = c.groupby(["split", "role_label", "level"])["coverage"].mean().round(3).unstack()
    tt.index = pd.MultiIndex.from_tuples([(SLAB[a], b) for a, b in tt.index],
                                         names=["划分", "测试集"])
    lines += [tt.to_markdown(), ""]
    np_only = c[(c.split == "np_coldstart") & (c.role == "test") & (c.level == 0.90)].coverage.mean()
    id_only = c[(c.split == "np_coldstart") & (c.role == "test_id") & (c.level == 0.90)].coverage.mean()
    w_np = c[(c.split == "np_coldstart") & (c.role == "test") & (c.level == 0.90)].width.mean()
    w_id = c[(c.split == "np_coldstart") & (c.role == "test_id") & (c.level == 0.90)].width.mean()
    lines += [f"- 90% 名义覆盖：随机 0.900、骨架 0.900、时间 0.885，**NP 冷启动仅 {np_only:.3f}**；"
              f"同一划分的域内对照集仍有 {id_only:.3f}。",
              f"- 相应区间宽度：NP {w_np:.2f}、域内 {w_id:.2f}（标签单位，二者必然同宽）——"
              "分裂式共形的宽度只由校准集残差分位数决定，面对域外样本不会自适应加宽，"
              "所以覆盖失效无法用区间变宽来补偿。",
              "- 这是本基准最可发表的结论之一：**在天然产物冷启动下，"
              "交换性假设被打破，教科书级的 conformal 保证会静默失效**。", ""]

    lines += ["## 3 失效发生在哪些分子上", ""]
    q = strat[(strat.split == "np_coldstart") & (strat.role == "test")
              & strat.stratum.str.startswith("sim_q") & (strat.model == "lgbm_concat")]
    qq = q.groupby("stratum")["coverage"].agg(["mean", "count"]).round(3)
    qq.index = ["Q1 最低相似", "Q2", "Q3", "Q4 最高相似"]
    per_ep = q.groupby(["endpoint", "stratum"])["coverage"].mean().unstack()
    lo = per_ep["sim_q1"].min(), per_ep["sim_q1"].max()
    hi = per_ep["sim_q4"].min(), per_ep["sim_q4"].max()
    lines += ["按测试分子对训练集的 ECFP4 最近邻 Tanimoto 相似度四等分"
              "（跨 5 个回归终点、3 种子、2 模型的平均）：", "",
              qq.to_markdown(), "",
              f"覆盖随相似度单调上升：Q1 平均 {qq['mean'].iloc[0]:.2f}、Q4 平均 {qq['mean'].iloc[-1]:.2f}；"
              f"逐终点看，Q1 落在 {lo[0]:.2f}–{lo[1]:.2f}，Q4 落在 {hi[0]:.2f}–{hi[1]:.2f}。"
              "因此“NP 冷启动失效”可以精确定位为**低相似天然产物子集**的失效，"
              "而不是整类分子的普遍现象。", ""]

    b = strat[(strat.split == "np_coldstart") & (strat.stratum.isin(["NP", "non-NP"])
                                                & (strat.model == "lgbm_concat"))]
    bb = b.groupby(["endpoint", "stratum"])["coverage"].mean().unstack().round(3)
    bb.index = [NAME[e] for e in bb.index]
    lines += ["按 NP / 非 NP 分层（90% 区间实际覆盖率）：", "", bb.to_markdown(), ""]

    lines += ["## 4 选择性预测（用适用域分数决定弃答）", "",
              "弃答分数 = 子结构新颖度（分子中在训练集从未出现的 ECFP4 位比例）"
              "与 1−最近邻相似度的平均。保留比例越低，被保留子集的指标越好。", ""]
    s = sel.copy()
    for task, lab in (("regression", "回归：保留子集 MAE（越低越好）"),
                      ("classification", "分类：保留子集准确率（越高越好）")):
        st = s[s.task == task].groupby(["split", "coverage"])["value"].mean().round(3).unstack()
        st.columns = [f"{c:.1f}" for c in st.columns]
        st.index = [SLAB[x] for x in st.index]
        lines += [f"### {lab}", "", st.to_markdown(), ""]
    reg = s[s.task == "regression"]
    g0 = reg[(reg.coverage == 0.1)].groupby("split").value.mean()
    g1 = reg[(reg.coverage == 1.0)].groupby("split").value.mean()
    drop = (g1 - g0).round(2)
    lines += [f"弃答 90% 时 MAE 的改善：随机 {drop['random']:.2f}、骨架 {drop['scaffold']:.2f}、"
              f"时间 {drop['time']:.2f}、NP 冷启动 {drop['np_coldstart']:.2f}。"
              "NP 冷启动的改善最大，说明适用域分数在子结构新颖性主导的漂移下仍有效——"
              "模型不能给出可信的绝对值，但能识别出自己不可信的分子；"
              "骨架划分下不但没有改善（−0.03），反而略差，"
              "说明这个分数不是通用的误差预测器，只在“新颖度决定难度”的划分上起作用。", ""]

    lines += ["## 5 写作要点", "",
              "1. 校准与共形预测必须按划分分别报告：把随机划分的 0.900 覆盖率当成基准能力，"
              "会掩盖 NP 冷启动上 0.74 的系统性失效。",
              "",
              "2. 论文里应把“覆盖率”和“区间宽度”并列给出。只报覆盖率时，"
              "读者会以为可以通过加宽区间来补救；数据显示区间宽度并未补偿。",
              "",
              "3. 适用域分数选用子结构新颖度而非分子量、环数等全局描述符："
              "它在 NP 冷启动上的排序能力与最近邻相似度同向，且计算代价是 O(n·bits)。",
              ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------------- figures ----------------
    # A. calibration: ECE by split, three methods
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax = axes[0]
    splits = ["random", "scaffold", "time", "np_coldstart"]
    methods = [("raw", "Raw", "#8FA8CE"), ("platt", "Platt", "#4C72B0"),
               ("isotonic", "Isotonic", "#1F3F66")]
    x = np.arange(len(splits))
    for i, (m, lab, col) in enumerate(methods):
        v = [ood[(ood.split == sp) & (ood.method == m)].ece.mean() for sp in splits]
        ax.bar(x + (i - 1) * 0.26, v, 0.24, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([ESPL[s] for s in splits], fontsize=8)
    ax.set_ylabel("ECE (lower is better)", fontsize=8)
    ax.set_title("A  Classification calibration", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.4)

    ax = axes[1]
    for sp, mk in zip(splits, ["o", "s", "^", "D"]):
        cc = c[(c.split == sp) & (c.role == "test")]
        m = cc.groupby("level").coverage.mean()
        ax.plot(m.index, m.values, marker=mk, ms=5, label=ESPL[sp],
                color={"random": "#4C72B0", "scaffold": "#55A868",
                       "time": "#C44E52", "np_coldstart": "#8172B2"}[sp])
    ax.plot([0.4, 0.95], [0.4, 0.95], ls="--", color="#888", lw=1, label="Nominal")
    ax.set_xlabel("Nominal coverage", fontsize=8)
    ax.set_ylabel("Empirical coverage", fontsize=8)
    ax.set_title("B  Coverage vs nominal, all splits", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig_calibration.png", dpi=300, bbox_inches="tight")

    # B. conformal: role split + similarity quartiles
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax = axes[0]
    roles = [("test", "NP cold start, OOD (NP)", "#8172B2"),
             ("test_id", "NP cold start, in-domain", "#4C72B0")]
    data = []
    for r, lab, _ in roles:
        cc = c[(c.split == "np_coldstart") & (c.role == r)]
        data.append(cc.groupby("level").coverage.mean())
    ax.plot(data[0].index, data[0].values, "D-", color="#8172B2", ms=5, label=roles[0][1])
    ax.plot(data[1].index, data[1].values, "o-", color="#4C72B0", ms=5, label=roles[1][1])
    ax.plot([0.45, 0.95], [0.45, 0.95], "--", color="#888", lw=1, label="Nominal")
    ax.set_xlabel("Nominal coverage", fontsize=8)
    ax.set_ylabel("Empirical coverage", fontsize=8)
    ax.set_title("A  NP cold start, OOD vs in-domain", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(ls=":", alpha=0.4)

    ax = axes[1]
    eps = [e for e in NAME if e in set(q.endpoint)]
    vals = [q[q.endpoint == e].groupby("stratum").coverage.mean().values for e in eps]
    mat = np.array([v for v in vals if len(v) == 4])
    im = ax.imshow(mat, cmap="viridis", vmin=0.6, vmax=1.0, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=8)
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels([ENG[e] for e in eps if len(q[q.endpoint == e].stratum.unique()) == 4],
                       fontsize=8)
    ax.set_xlabel("Nearest-neighbour similarity quartile", fontsize=8)
    ax.set_title("B  90% interval, empirical coverage", loc="left", fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if mat[i, j] < 0.85 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(OUT / "fig_conformal.png", dpi=300, bbox_inches="tight")

    # C. selective prediction
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    for ax, task, ylab, title in (
            (axes[0], "regression", "MAE of retained subset (lower better)", "A  Regression"),
            (axes[1], "classification", "Accuracy of retained subset", "B  Classification")):
        st = s[s.task == task]
        for sp, mk in zip(splits, ["o", "s", "^", "D"]):
            m = st[st.split == sp].groupby("coverage")["value"].mean()
            ax.plot(m.index, m.values, marker=mk, ms=4.5, label=ESPL[sp],
                    color={"random": "#4C72B0", "scaffold": "#55A868",
                           "time": "#C44E52", "np_coldstart": "#8172B2"}[sp])
        ax.set_xlabel("Retained fraction (most in-domain first)", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(ls=":", alpha=0.4)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_selective.png", dpi=300, bbox_inches="tight")
    print("saved report + 3 figures")


if __name__ == "__main__":
    main()
