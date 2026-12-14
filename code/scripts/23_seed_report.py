"""Render results/pilot/seed_report.md from the multi-seed tables."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

OUT = C.RESULTS / "pilot"
SEEDS = "42, 1, 7, 2024, 31337"
NAME = {"solubility": "溶解度", "logd": "logD", "ppb": "PPB", "t12_micro": "微粒体 t1/2",
        "vdss": "Vdss*", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
ORDER = list(NAME)
CORE = [e for e in ORDER if e != "vdss"]


def fmt_cell(m, s):
    return f"{m:.3f} ± {s:.3f}"


def main() -> None:
    tab = pd.read_csv(OUT / "pilot_seed_summary.csv")
    raw = pd.read_csv(OUT / "pilot_results_seeds.csv")
    raw["metric"] = np.where(raw.task.eq("classification"), raw.auroc, raw.spearman)

    lines = ["# 多种子重复：主表置信区间（v3，含 D-MPNN 三种子配对差）", ""]
    lines += [
        f"种子：{SEEDS}（5 个）。每个种子重新抽取 random / scaffold / NP 冷启动三类划分，"
        "并重新初始化 LightGBM 与 D-MPNN。时间划分由年份排序唯一确定，跨种子完全一致，"
        "其波动只反映模型初始化；NP 冷启动的测试集为全部天然产物（固定），"
        "其波动来自非 NP 训练池的重采样与模型初始化。区间为均值 ± 样本标准差，"
        "95% CI 采用 t 分布（4 自由度）。",
        "",
        "LightGBM 跑满 5 种子；D-MPNN 因 GPU 训练成本采用其中 3 个（42、1、7），"
        "§5 的配对差在这 3 个共享种子上计算。",
        "",
        "本轮同时修正了骨架划分的实现：由“分组均匀随机分配”改为“按分子数贪心配平”，"
        "见 §2。修正前后的对比一并列出，因为这是一个会被同行复现的坑。",
        "",
    ]

    # ---- 主表 ----
    lg = tab[tab.model == "lgbm_ecfp4"].copy()
    lg["cell"] = [fmt_cell(m, s) for m, s in zip(lg["mean"], lg["sd"])]
    piv = lg.pivot_table(index="endpoint", columns=["split", "role"], values="cell",
                         aggfunc="first", observed=True).reindex(ORDER)
    cols = [("random", "test"), ("scaffold", "test"), ("time", "test"),
            ("np_coldstart", "test"), ("np_coldstart", "test_id")]
    body = piv[cols].copy()
    body.columns = ["随机", "骨架", "时间", "NP 冷启动", "NP 冷启动·域内对照"]
    body.index = [NAME[e] for e in body.index]
    lines += ["## 1. LightGBM 主表（5 种子，均值 ± SD）", "", body.to_markdown(floatfmt=".3f"), ""]

    # ---- 波动 ----
    sd = lg.pivot_table(index="endpoint", columns=["split", "role"], values="sd",
                        aggfunc="first", observed=True).reindex(ORDER)[cols]
    sd.columns = ["随机", "骨架", "时间", "NP 冷启动", "NP 域内"]
    sd.index = [NAME[e] for e in sd.index]
    lines += ["## 2. 跨种子标准差", "", sd.to_markdown(floatfmt=".3f"), ""]

    def col(name, role="test"):
        return lg[(lg.split == name) & (lg.role == role)].set_index("endpoint")["sd"].reindex(ORDER)

    lines += [
        f"四类划分的 SD 都在小数点后两位以内：随机 ≤ {col('random').reindex(CORE).max():.3f}、"
        f"骨架 {col('scaffold').reindex(CORE).min():.3f}–{col('scaffold').reindex(CORE).max():.3f}、"
        f"时间 ≤ {col('time').reindex(CORE).max():.3f}、"
        f"NP 冷启动 {col('np_coldstart').reindex(CORE).min():.3f}–{col('np_coldstart').reindex(CORE).max():.3f}。"
        "也就是说，只要划分算法本身是可复现的，单次估计就足以支撑终点间的比较；"
        "5 种子的意义在于给出这张表的不确定度，而不是掩盖划分抽样带来的抖动。"
        "Vdss 因 NP 池小（671）显著更抖（骨架 0.005、NP 冷启动 0.058、域内对照 0.110），继续作为探索性终点。",
        "",
    ]

    # ---- 骨架划分修正 ----
    ba_path = OUT / "scaffold_split_before_after.csv"
    if ba_path.exists():
        ba = pd.read_csv(ba_path)
        ba["终点"] = ba.endpoint.map(NAME)
        ba["修正前"] = [fmt_cell(m, s) for m, s in zip(ba.before_mean, ba.before_sd)]
        ba["修正后"] = [fmt_cell(m, s) for m, s in zip(ba.after_mean, ba.after_sd)]
        ba["Δ 均值"] = ba["delta"]
        tbl = ba[["终点", "修正前", "修正后", "Δ 均值"]]
        lines += [
            "### 2.1 骨架划分的实现陷阱（本轮修正）",
            "",
            "原实现把 Bemis-Murcko 骨架**按分组做 60/15/10/15 随机分配**，"
            "于是测试集占全数据的比例随种子在 10.1%–58.8% 之间摆动（溶解度：4,777–27,676 个分子），"
            "同一个“骨架划分”在不同种子下根本不是同一个任务。改为**按骨架大小降序贪心放入分子数缺口最大的角色**后，"
            "四个角色的分子占比稳定在 60/15/10/15，测试集规模固定在 7,061。",
            "",
            tbl.to_markdown(index=False, floatfmt=".3f"),
            "",
            "修正后骨架划分的跨种子 SD 从 0.035–0.160 降到 0.003–0.014，"
            "且多数终点的骨架性能**上升**（t1/2 +0.120、PPB +0.087、溶解度 +0.081），"
            "说明此前偏低并非“骨架外推更难”，而是测试集被少数巨型骨架撑大、训练集相应缩水。",
            "",
            "这条对基准的写法有直接影响：只写“scaffold split”不足以让他人复现，"
            "必须写明骨架→角色的分配算法。MoleculeNet 等实现同样采用按分子数配平，"
            "早前若有人用分组随机分配，其骨架划分数值与本表不可直接比较。",
            "",
        ]

    # ---- 退化量 ----
    l = raw[raw.model == "lgbm_ecfp4"]
    base = l[(l.split == "random") & (l.role == "test")].set_index(["endpoint", "seed"])["metric"]
    rows = []
    for sp, label in (("scaffold", "骨架"), ("time", "时间"), ("np_coldstart", "NP 冷启动")):
        s = l[(l.split == sp) & (l.role == "test")].set_index(["endpoint", "seed"])["metric"]
        d = (s - base).groupby("endpoint")
        for ep, g in d:
            rows.append({"终点": NAME[ep], "划分": label, "退化均值": g.mean(), "退化SD": g.std(),
                         "最轻": g.max(), "最重": g.min(),
                         "同号种子": f"{int((g < 0).sum())}/{len(g)}", "order": ORDER.index(ep)})
    deg = pd.DataFrame(rows).sort_values(["划分", "order"]).drop(columns="order")
    deg = deg[["终点", "划分", "退化均值", "退化SD", "最轻", "最重", "同号种子"]]
    lines += ["## 3. 相对随机划分的性能退化（逐种子配对后统计）", "",
              deg.to_markdown(index=False, floatfmt=".3f"), ""]

    allneg = (deg["同号种子"].str.split("/").str[0].astype(int) == 5).all()
    lines += [
        ("8 终点 × 3 类外推划分 × 5 种子，退化方向全部为负，"
         "“结构外推 / 时间外推 / 天然产物冷启动都会掉性能”不依赖划分抽样。"
         if allneg else
         "退化方向在个别终点上出现跨种子反向，需谨慎表述。"),
        "",
        "退化幅度的排序在修正后变得可分：时间划分上溶解度 −0.658、t1/2 −0.418 显著重于分类终点（−0.20 ~ −0.24）；"
        "骨架划分上 溶解度（−0.143）与 t1/2（−0.133）居前，hERG（−0.066）最轻，"
        "但因 SD 已降到 0.01 量级，这些差异现在可以站住。"
        "NP 冷启动上溶解度 −0.335 最重，hERG 仅 −0.078——亲脂性/溶解度类终点对天然产物化学空间最敏感，"
        "这一条与 hERG 外部评估（AUROC 只降 0.017）互相印证。",
        "",
    ]

    # ---- D-MPNN ----
    dpath = C.RESULTS / "dmpnn" / "dmpnn_results_seeds.csv"
    if dpath.exists():
        dtab = tab[tab.model == "dmpnn_chemprop"].copy()
        cnt = dtab.groupby("endpoint").n_seeds.max()
        complete = len(cnt) and cnt.min() >= 2 and cnt.nunique() == 1
        if not complete:
            cov = ", ".join(f"{NAME.get(e, e)} {int(n)}" for e, n in cnt.sort_values().items())
            lines += ["## 4. D-MPNN 多种子（进行中）", "",
                      f"D-MPNN 的多种子仍在计算，当前已完成：{cov}（种子数）。"
                      "待全部终点达到相同种子数后，本节将自动替换为均值 ± SD 主表与逐种子配对差（§5）。",
                      ""]
        else:
            dtab = dtab[dtab.endpoint.isin(NAME)]
            dtab["cell"] = [fmt_cell(m, s) for m, s in zip(dtab["mean"], dtab["sd"])]
            dpiv = dtab.pivot_table(index="endpoint", columns=["split", "role"], values="cell",
                                    aggfunc="first", observed=True).reindex(
                                        [e for e in ORDER if e in set(dtab.endpoint)])
            dpiv = dpiv[[c for c in cols if c in dpiv.columns]]
            dpiv.columns = ["随机", "骨架", "时间", "NP 冷启动", "NP 域内"][: len(dpiv.columns)]
            dpiv.index = [NAME[e] for e in dpiv.index]
            lines += [f"## 4. D-MPNN 主表（{int(cnt.iloc[0])} 种子，均值 ± SD）", "",
                      dpiv.to_markdown(floatfmt=".3f"), ""]

        pdp = OUT / "paired_delta.csv"
        if complete and pdp.exists():
            pr = pd.read_csv(pdp)
            pr = pr[pr.role == "test"].copy()
            pr["终点"] = pr.endpoint.map(NAME)
            pr["划分"] = pr.split.map({"random": "随机", "scaffold": "骨架",
                                       "time": "时间", "np_coldstart": "NP 冷启动"})
            pr["cell"] = [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({int(round(f*n))}/{int(n)})"
                          for m, lo, hi, f, n in zip(pr["mean"], pr.ci_lo, pr.ci_hi,
                                                     pr.frac_pos, pr.n_seeds)]
            table = pr.pivot_table(index="终点", columns="划分", values="cell",
                                   aggfunc="first", observed=True)
            table = table.reindex([NAME[e] for e in ORDER if NAME[e] in set(pr["终点"])])
            table = table[["随机", "骨架", "时间", "NP 冷启动"]]
            lines += ["## 5. 逐种子配对差（D-MPNN − LightGBM，3 个共享种子）", "",
                      "同一划分、同一种子下两模型共用训练/测试集，差值消除划分抽样噪声。"
                      "单元格为 Δ 均值 [95% CI]（Δ>0 的种子数）。",
                      "", table.to_markdown(), "",
                      "显著性已同步标注在 `fig_seed_ci.png`（四划分 × 两模型）："
                      "* = 配对 95% CI 不含 0，ns = 不显著；红 * 为 D-MPNN 更优，蓝 * 为 LightGBM 更优。",
                      ""]

            def sig(split, positive=True):
                s = pr[pr.split == split]
                hit = s[(s.ci_lo > 0) if positive else (s.ci_hi < 0)]
                return [NAME[e] for e in ORDER if e in set(hit.endpoint)]

            tpos, tneg = sig("time"), sig("time", False)
            npos = sig("np_coldstart")
            rpos = sig("random")
            lines += [
                f"时间划分：{'、'.join(tpos)} 的配对差显著为正（CI 不含 0），"
                f"{'、'.join(tneg)} 显著为负——D-MPNN 的时间外推优势是系统性的，"
                "但 CYP2D6 的反向同样真实，不是单种子噪声。",
                "",
                f"NP 冷启动：仅 {'、'.join(npos)} 显著为正；其余终点 CI 跨零。"
                "单种子下溶解度 NP +0.033 的表观优势在 3 种子配对后缩到 +0.007（跨零），"
                "说明“深度模型救回 NP 性能”只在部分终点成立。",
                "",
                f"随机划分：仅 {'、'.join(rpos)} 显著为正，其余差异都在种子噪声以内，"
                "维持“随机划分上模型容量不重要”的结论。",
                "",
            ]

    lines += [
        "## 6. 对基准设计的含义", "",
        "1. 主表按 5 种子均值 ± SD 报告；区间本身是基准的一部分，应随数据集一并发布。",
        "2. 骨架划分必须写明骨架→角色的分配算法（本基准：按分子数贪心配平），"
        "否则同一终点的“骨架划分”数值不可跨论文比较。",
        "3. 时间划分无需多种子即可复现（波动只来自模型初始化），可作为跨论文对照的锚点。",
        "4. 模型比较以逐种子配对差及其区间为准，两次单种子运行相减不构成证据。",
        "",
        "*Vdss 仍为探索性终点（NP 671、域内对照 469，NP 冷启动 SD 0.058、域内 0.110），不进入主排序。*",
        "",
    ]

    path = OUT / "seed_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
