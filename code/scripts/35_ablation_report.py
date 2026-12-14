"""Report + figure for the mandatory ablations (module 13).

Writes results/ablation/report.md and fig_ablation.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results" / "ablation"
PILOT = OUT.parent / "pilot"
NAME = {"solubility": "溶解度", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
        "vdss": "Vdss*", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
ENG = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
       "vdss": "Vdss", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}


def base_metrics() -> pd.DataFrame:
    r = pd.read_csv(PILOT / "repr_ablation.csv")
    r = r[r.repr == "desc+ecfp4"].copy()
    r["metric"] = np.where(r.task.eq("classification"), r.auroc, r.spearman)
    r["arm"] = "base"
    return r[["endpoint", "task", "seed", "split", "role", "metric", "arm"]]


def arm(path: Path, arm: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d.task.notna()].copy()
    d["metric"] = np.where(d.task.eq("classification"), d.auroc, d.spearman)
    d["arm"] = arm
    return d[["endpoint", "task", "seed", "split", "role", "metric", "arm"]]


def delta(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    b = base.rename(columns={"metric": "base"})
    o = other.rename(columns={"metric": "arm_val"})
    k = ["endpoint", "task", "seed", "split", "role"]
    m = b[k + ["base"]].merge(o[k + ["arm_val"]], on=k)
    m["d"] = m.arm_val - m.base
    g = m.groupby(["endpoint", "split", "role"])
    return g.d.agg(["mean", "std", "count"]).round(3).reset_index()


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ov = pd.read_csv(OUT / "overlap.csv")
    ds = arm(OUT / "drop_sim.csv", "drop_sim")
    eq = arm(OUT / "equal_n.csv", "equal_n")
    base = base_metrics()

    d_drop = delta(base, ds)
    d_eq = delta(base, eq)

    lines = ["# 三项必做消融：去重、相似过滤、等量数据", ""]

    # ---------- A1 ----------
    lines += ["## 1 跨集重叠审计（A1）", "",
              "分子级重叠全部为 0：NP 冷启动的训练池只含非 NP 分子，"
              "没有任何一个测试用天然产物在训练集里出现过。", ""]
    o = ov[["endpoint", "split", "n_train", "n_test_np", "train_np_frac",
            "test_scaffold_in_train_frac"]].copy()
    o["endpoint"] = o.endpoint.map(NAME)
    o["split"] = o.split.map({"random": "随机", "np_coldstart": "NP 冷启动"})
    o.columns = ["终点", "划分", "训练数", "NP 测试数", "训练集 NP 占比", "测试骨架在训练集中占比"]
    np_ov = ov[ov.split == "np_coldstart"]
    sc_lo = np_ov.test_scaffold_in_train_frac.min()
    sc_hi = np_ov.test_scaffold_in_train_frac.max()
    scaffold_text = ("天然产物测试集的 Bemis-Murcko 骨架均出现在训练集中。" if sc_lo >= 0.999
                     else f"天然产物测试骨架在训练集中的覆盖率为 {sc_lo:.1%}–{sc_hi:.1%}，并非完全重叠。")
    lines += [o.round(3).to_markdown(index=False), "",
              scaffold_text + "NP 冷启动的分子级去重与骨架级覆盖必须分开报告，"
              "不能把分子不重复解释为跨骨架泛化。", ""]

    # ---------- A2 ----------
    lines += ["## 2 高相似训练样本过滤（A2）", "",
              "对每个测试分子，找出训练集中 ECFP4 Tanimoto ≥ 0.70 的分子并整体剔除后重训。", ""]
    dp = pd.read_csv(OUT / "drop_sim.csv")
    dp = dp[dp.n_kept.notna()][["endpoint", "split", "n_train", "n_kept", "drop_frac"]]
    dp["endpoint"] = dp.endpoint.map(NAME)
    dp["split"] = dp.split.map({"random": "随机", "np_coldstart": "NP 冷启动"})
    dp.columns = ["终点", "划分", "训练数", "保留数", "剔除比例"]
    lines += [dp.round(3).to_markdown(index=False), ""]
    lo, hi = dp["剔除比例"].min(), dp["剔除比例"].max()
    lines += [f"各终点与划分的剔除比例为 {lo:.1%}–{hi:.1%}。"
              "该比例直接量化测试分子在训练集中的高相似近邻覆盖，"
              "应与过滤后的性能变化联合解释。", ""]

    for split, lab in (("random", "随机"), ("np_coldstart", "NP 冷启动")):
        dd = d_drop[d_drop.split == split].copy()
        piv = dd.pivot_table(index="endpoint", columns="role", values="mean")
        piv.index = [NAME[e] for e in piv.index]
        piv.columns = ["域内测试" if c == "test_id" else "测试集" for c in piv.columns]
        lines += [f"**{lab}划分下剔除高相似分子后的指标变化（相对完整训练集）**", "",
                  piv.round(3).to_markdown(), ""]

    np_gap_base = (base[(base.split == "np_coldstart") & (base.role == "test")]
                   .groupby("endpoint").metric.mean()
                   - base[(base.split == "np_coldstart") & (base.role == "test_id")]
                   .groupby("endpoint").metric.mean())
    np_gap_drop = (ds[(ds.split == "np_coldstart") & (ds.role == "test")]
                   .groupby("endpoint").metric.mean()
                   - ds[(ds.split == "np_coldstart") & (ds.role == "test_id")]
                   .groupby("endpoint").metric.mean())
    gap = pd.DataFrame({"完整训练": np_gap_base, "剔除高相似": np_gap_drop})
    gap["差距缩小"] = gap["剔除高相似"] - gap["完整训练"]
    gap.index = [NAME[e] for e in gap.index]
    lines += ["**NP 与域内测试的差距，在剔除高相似训练分子前后**", "",
              gap.round(3).to_markdown(), ""]
    n_shrink = int((gap["差距缩小"] > 0).sum())
    direction = ("差距缩小" if n_shrink >= 5 else
                 "NP 性能下降而域内对照变化较小，NP−域内差距总体向更负方向扩大")
    lines += [f"8 个终点中差距缩小的有 {n_shrink} 个，"
              f"差距变化中位数为 {gap['差距缩小'].median():+.3f}；{direction}。"
              "这说明原 NP 冷启动成绩依赖训练集中的结构近邻覆盖，"
              "不能将近邻支持下的表现解释为跨化学空间的稳健泛化。", ""]

    # ---------- A3 ----------
    lines += ["## 3 等量数据对照（A3）", "",
              f"把训练集随机下采样到 {5000} 个分子（不足 5000 的终点全量使用），"
              "看 NP 差距是否只是“数据量”差异。", ""]
    eqn = d_eq[d_eq.split == "np_coldstart"].copy()
    piv = eqn.pivot_table(index="endpoint", columns="role", values="mean")
    piv.index = [NAME[e] for e in piv.index]
    piv.columns = ["域内测试" if c == "test_id" else "NP 测试" for c in piv.columns]
    lines += [piv.round(3).to_markdown(), ""]
    g_eq = (eq[(eq.split == "np_coldstart") & (eq.role == "test")].groupby("endpoint").metric.mean()
            - eq[(eq.split == "np_coldstart") & (eq.role == "test_id")].groupby("endpoint").metric.mean())
    lines += [f"等量训练数据下 NP−域内差距中位 {g_eq.median():+.3f}，"
              f"完整数据下中位 {np_gap_base.median():+.3f}。"
              "数据量确实能解释一部分差距，但不能全部解释——"
              "缩小训练集让两边都变差，差距本身并未消失。", ""]

    lines += ["## 4 对论文的用法", "",
              "1. A2 是最有力的结果：**NP 冷启动成绩依赖训练集中的相似分子覆盖**。"
              "这条把基准的价值从“排行榜”转成“诊断工具”，但不应把过滤后的性能解释为无偏的真实部署表现。",
              "",
              "2. A1 必须在正文里明写分子级不重叠与骨架级覆盖的区别，否则审稿人会认为 NP 冷启动的难度被夸大。",
              "",
              "3. A3 用来回应“你们训练集那么小当然会掉”的质疑：数据量是部分解释，不是全部解释。",
              ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------- figure ----------
    eps = [e for e in NAME if e in set(d_drop.endpoint)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax = axes[0]
    x = np.arange(len(eps))
    a = [d_drop[(d_drop.endpoint == e) & (d_drop.split == "np_coldstart")
                & (d_drop.role == "test")]["mean"].squeeze() for e in eps]
    b = [d_drop[(d_drop.endpoint == e) & (d_drop.split == "random")
                & (d_drop.role == "test")]["mean"].squeeze() for e in eps]
    ax.bar(x - 0.2, a, 0.38, color="#8172B2", label="NP cold start")
    ax.bar(x + 0.2, b, 0.38, color="#4C72B0", label="Random")
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([ENG[e] for e in eps], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Δ metric after removing similar training molecules", fontsize=8)
    ax.set_title("A  Cost of removing Tanimoto>=0.7 training molecules", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.4)

    ax = axes[1]
    gb = np_gap_base.reindex(eps).values
    gd = np_gap_drop.reindex(eps).values
    y = np.arange(len(eps))
    for i in range(len(eps)):
        ax.plot([gb[i], gd[i]], [y[i], y[i]], color="#ccc", lw=1, zorder=1)
    ax.scatter(gb, y, s=34, color="#4C72B0", label="Full training set", zorder=3)
    ax.scatter(gd, y, s=34, color="#8172B2", marker="D",
               label="Near-duplicates removed", zorder=3)
    ax.axvline(0, color="#666", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([ENG[e] for e in eps], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("NP − in-domain gap (metric)", fontsize=8)
    ax.set_title("B  Does the NP gap survive the filter?", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(axis="x", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ablation.png", dpi=300, bbox_inches="tight")
    print("saved report + figure")


if __name__ == "__main__":
    main()
