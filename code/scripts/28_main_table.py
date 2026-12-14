"""Unified main model table across all baselines.

Sources
-------
pilot_results_seeds.csv   dummy / knn / lgbm_ecfp4 / lgbm_desc
dmpnn_results_seeds.csv   D-MPNN (Chemprop)
chemberta_results.csv     ChemBERTa-77M
repr_ablation.csv         lgbm on RDKit+ECFP4 concat (3 seeds, 2 splits)

Writes
------
results/pilot/main_model_table.csv     mean/SD/95%CI per model x split
results/pilot/main_pairs.csv           paired deltas between selected model pairs
results/pilot/main_model_report.md
results/pilot/fig_model_compare.png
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
NAME = {"solubility": "溶解度", "logd": "logD", "ppb": "PPB", "t12_micro": "微粒体 t1/2",
        "vdss": "Vdss*", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
DISP = {"solubility": "Solubility", "logd": "logD", "ppb": "PPB", "t12_micro": "t1/2",
        "vdss": "Vdss", "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6"}
ORDER = list(NAME)
SPLITS = ["random", "scaffold", "time", "np_coldstart"]
LABEL = {"dummy": "Dummy", "knn_tanimoto": "kNN (Tanimoto)",
         "lgbm_ecfp4": "LightGBM · ECFP4", "lgbm_desc": "LightGBM · RDKit 2D",
         "lgbm_concat": "LightGBM · RDKit+ECFP4", "dmpnn": "D-MPNN",
         "chemberta": "ChemBERTa"}
SHOW = ["dummy", "knn_tanimoto", "lgbm_ecfp4", "lgbm_concat", "dmpnn", "chemberta"]
COLOR = {"dummy": "#cccccc", "knn_tanimoto": "#8FA8CE", "lgbm_ecfp4": "#4C72B0",
         "lgbm_concat": "#1F3F66", "dmpnn": "#C44E52", "chemberta": "#DD8452"}
MARK = {"dummy": "x", "knn_tanimoto": "v", "lgbm_ecfp4": "o",
        "lgbm_concat": "D", "dmpnn": "s", "chemberta": "^"}


def load_pool() -> pd.DataFrame:
    parts = []

    p = pd.read_csv(OUT / "pilot_results_seeds.csv")
    p["metric"] = np.where(p.task.eq("classification"), p.auroc, p.spearman)
    parts.append(p[["endpoint", "task", "seed", "split", "role", "model", "metric", "n"]])

    d = pd.read_csv(C.RESULTS / "dmpnn" / "dmpnn_results_seeds.csv")
    d["metric"] = np.where(d.task.eq("classification"), d.auroc, d.spearman)
    d["model"] = "dmpnn"
    parts.append(d[["endpoint", "task", "seed", "split", "role", "model", "metric", "n"]])

    cb = C.RESULTS / "chemberta" / "chemberta_results.csv"
    if cb.exists():
        c = pd.read_csv(cb)
        c["metric"] = np.where(c.task.eq("classification"), c.auroc, c.spearman)
        c["model"] = "chemberta"
        parts.append(c[["endpoint", "task", "seed", "split", "role", "model", "metric", "n"]])

    ra = OUT / "repr_ablation.csv"
    if ra.exists():
        r = pd.read_csv(ra)
        r["metric"] = np.where(r.task.eq("classification"), r.auroc, r.spearman)
        r = r[r.repr == "desc+ecfp4"].copy()
        r["model"] = "lgbm_concat"
        parts.append(r[["endpoint", "task", "seed", "split", "role", "model", "metric", "n"]])

    return pd.concat(parts, ignore_index=True).drop_duplicates(
        subset=["endpoint", "seed", "split", "role", "model"])


def summarise(pool: pd.DataFrame) -> pd.DataFrame:
    g = pool.groupby(["endpoint", "task", "model", "split", "role"], observed=True)["metric"]
    t = g.agg(n_seeds="count", mean="mean", sd="std").reset_index()
    t["se"] = t.sd / np.sqrt(t.n_seeds)
    tc = stats.t.ppf(0.975, np.maximum(t.n_seeds - 1, 1))
    t["ci_lo"] = t["mean"] - tc * t.se
    t["ci_hi"] = t["mean"] + tc * t.se
    return t


def paired(pool: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    x = pool[pool.model == a].rename(columns={"metric": f"{a}"})
    y = pool[pool.model == b].rename(columns={"metric": f"{b}"})
    key = ["endpoint", "split", "role", "seed"]
    m = x[key + [a]].merge(y[key + [b]], on=key)
    m["delta"] = m[b] - m[a]
    g = m.groupby(["endpoint", "split", "role"], observed=True)["delta"]
    t = g.agg(n="count", mean="mean", sd="std").reset_index()
    t["se"] = t.sd / np.sqrt(t.n)
    tc = stats.t.ppf(0.975, np.maximum(t.n - 1, 1))
    t["ci_lo"] = t["mean"] - tc * t.se
    t["ci_hi"] = t["mean"] + tc * t.se
    t["frac_pos"] = g.apply(lambda s: float((s > 0).mean())).values
    t["vs"] = f"{b} − {a}"
    return t


def main() -> None:
    pool = load_pool()
    tab = summarise(pool)
    tab.to_csv(OUT / "main_model_table.csv", index=False, encoding="utf-8-sig")

    pairs = []
    pairs.append(paired(pool, "lgbm_ecfp4", "lgbm_concat"))
    pairs.append(paired(pool, "lgbm_concat", "dmpnn"))
    pairs.append(paired(pool, "lgbm_concat", "chemberta"))
    pairs.append(paired(pool, "dmpnn", "chemberta"))
    pt = pd.concat(pairs, ignore_index=True)
    pt.to_csv(OUT / "main_pairs.csv", index=False, encoding="utf-8-sig")

    # ---- report ----
    lines = ["# 主模型对照表（统一划分、统一种子）", ""]
    seeds = {m: sorted(pool[pool.model == m].seed.unique()) for m in SHOW}
    lines += ["各模型实际可用种子：" + "；".join(
        f"{LABEL[m]} {len(seeds[m])} 个" for m in SHOW if m in seeds and len(seeds[m])), ""]

    for split in ("random", "np_coldstart"):
        body = tab[(tab.split == split)]
        cell = body.assign(cell=[("—" if not np.isfinite(m) else f"{m:.3f} ± {s:.3f}")
                                             for m, s in zip(body["mean"], body.sd)])
        piv = cell.pivot_table(index="endpoint", columns="model", values="cell", aggfunc="first",
                               observed=True).reindex(
                                   [e for e in ORDER if e in set(cell.endpoint)])
        cols = [m for m in SHOW if m in piv.columns]
        piv = piv[cols]
        piv.columns = [LABEL[m] for m in cols]
        piv.index = [NAME[e] for e in piv.index]
        lines += [f"## {('随机划分' if split == 'random' else 'NP 冷启动')}（均值 ± SD）", "",
                  piv.to_markdown(), ""]

    lines += ["## 关键配对差", ""]
    for _, r in pt.iterrows():
        if r.role != "test":
            continue
    for vs in pt.vs.unique():
        s = pt[(pt.vs == vs) & (pt.role == "test")]
        if s.empty:
            continue
        s = s.sort_values("split")
        lines += [f"### {vs}", ""]
        for split in SPLITS:
            row = s[s.split == split]
            if row.empty:
                continue
            sig = row[(row.ci_lo > 0) | (row.ci_hi < 0)].endpoint.tolist()
            lines += [f"- {split}：均值 Δ {row['mean'].mean():+.3f}；"
                      f"显著终点 {len(sig)}/{len(row)}"
                      f"（{'、'.join(NAME[e] for e in sig) or '无'}）；"
                      f"Δ>0 种子比例中位 {row.frac_pos.median():.2f}"]
        lines += [""]

    lines += ["## 读法", "",
              "1. Dummy 在回归上无法给出 Spearman（常数列），分类固定 0.500——只用于校验指标计算。",
              "",
              "2. NP 冷启动上，强基线（RDKit+ECFP4 拼接）已逼近或超过两个深度模型："
              "这说明“深度模型在天然产物上更好”不是普遍事实，而是逐终点成立或不成立。",
              "",
              "3. 因此论文主表应同时给出弱基线、强基线、深度基线三层，"
              "并以配对差而非排行榜结论；单看某一行的绝对值会误导。",
              ""]

    (OUT / "main_model_report.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- figure: dot plot ----
    eps = [e for e in ORDER if e in set(tab.endpoint)]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.8), sharey=True)
    for ax, sp in zip(axes, SPLITS):
        base = np.arange(len(eps))
        for i, m in enumerate(SHOW):
            sub = tab[(tab.split == sp) & (tab.model == m) & (tab.role == "test")]
            if sub.empty:
                continue
            ys = [base[eps.index(e)] if e in eps else np.nan for e in sub.endpoint]
            ax.hlines(ys, sub.ci_lo, sub.ci_hi, color=COLOR[m], lw=1.1, alpha=0.55, zorder=2)
            ax.scatter(sub["mean"], ys, s=26, marker=MARK[m], color=COLOR[m],
                       edgecolor="white", linewidth=0.4, label=LABEL[m], zorder=3)
        ax.set_yticks(base)
        ax.set_yticklabels([DISP[e] for e in eps], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("AUROC / Spearman", fontsize=8)
        ax.set_title({"random": "A  Random", "scaffold": "B  Scaffold",
                      "time": "C  Time", "np_coldstart": "D  NP cold start"}[sp],
                     fontsize=9, loc="left")
        ax.grid(axis="x", ls=":", alpha=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_model_compare.png", dpi=300, bbox_inches="tight")
    print("saved", OUT / "main_model_report.md")


if __name__ == "__main__":
    main()
