"""Compose seven JMC-style main figures from frozen result CSV files.

No model is retrained and no result value is edited. All uncertainty intervals are
Student-t 95% CIs over the units stated in docs/jmc_figure_legends.md.
Outputs: PNG (600 dpi), TIFF (600 dpi, LZW), PDF (vector), and a manifest.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
R = ROOT / "results"
# Earlier seven-panel composite set, kept for provenance only.
# The figures used in the paper are produced by 43_redraw_jmc_figures_vivid.py.
OUT = R / "composite_v1"
OUT.mkdir(parents=True, exist_ok=True)

EPS = ["solubility", "logd", "ppb", "t12_micro", "vdss", "herg", "cyp3a4", "cyp2d6"]
REG = ["solubility", "logd", "ppb", "t12_micro", "vdss"]
ELAB = {
    "solubility": "Solubility", "logd": "logD", "ppb": "PPB",
    "t12_micro": "Microsomal $t_{1/2}$", "vdss": "Vdss*",
    "herg": "hERG", "cyp3a4": "CYP3A4", "cyp2d6": "CYP2D6",
}
SPLITS = ["random", "scaffold", "time", "np_coldstart"]
SLAB = {"random": "Random", "scaffold": "Scaffold", "time": "Temporal", "np_coldstart": "NP cold start"}
COL = {
    "random": "#0072B2", "scaffold": "#009E73", "time": "#D55E00",
    "np_coldstart": "#CC79A7", "full": "#0072B2", "filtered": "#CC79A7",
}
MARK = {"random": "o", "scaffold": "s", "time": "^", "np_coldstart": "D"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.linewidth": 0.7, "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.25,
    "lines.markersize": 4.2, "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
})


def read(rel: str) -> pd.DataFrame:
    return pd.read_csv(R / rel)


def metric(df: pd.DataFrame) -> pd.Series:
    return df["spearman"].fillna(df["auroc"])


def ci(values, axis=None):
    """Mean and two-sided Student-t 95% CI; returns mean, lo, hi, n."""
    a = np.asarray(values, dtype=float)
    if axis is not None:
        n = np.sum(np.isfinite(a), axis=axis)
        mean = np.nanmean(a, axis=axis)
        sd = np.nanstd(a, axis=axis, ddof=1)
        se = sd / np.sqrt(np.maximum(n, 1))
        half = student_t.ppf(0.975, np.maximum(n - 1, 1)) * se
        half = np.where(n > 1, half, 0.0)
        return mean, mean - half, mean + half, n
    a = a[np.isfinite(a)]
    n = len(a)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(a))
    if n == 1:
        return mean, mean, mean, 1
    half = float(student_t.ppf(0.975, n - 1) * np.std(a, ddof=1) / np.sqrt(n))
    return mean, mean - half, mean + half, n


def summary(df: pd.DataFrame, keys: list[str], value="_metric") -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, dropna=False, sort=False):
        if not isinstance(k, tuple):
            k = (k,)
        m, lo, hi, n = ci(g[value].to_numpy())
        rows.append(dict(zip(keys, k)) | {"mean": m, "lo": lo, "hi": hi, "n": n})
    return pd.DataFrame(rows)


def panel(ax, letter: str, title: str):
    ax.set_title(title, loc="left", pad=5)
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top", ha="left")


def clean(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#D9D9D9", lw=0.5, ls=":", zorder=0)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, stem: str, sources: str):
    for ext in ["png", "tiff", "pdf"]:
        kwargs = {"dpi": 600, "bbox_inches": "tight", "pad_inches": 0.03}
        if ext == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(OUT / f"{stem}.{ext}", **kwargs)
    manifest.append({"figure": stem, "width_in": round(fig.get_size_inches()[0], 2),
                     "height_in": round(fig.get_size_inches()[1], 2), "sources": sources})
    plt.close(fig)


def paired_table(df: pd.DataFrame, keys: list[str], arm_a: dict, arm_b: dict) -> pd.DataFrame:
    """Paired B-A differences, matched on keys and seed."""
    a = df.copy()
    for c, v in (arm_a | arm_b).items():
        if c not in a:
            a[c] = np.nan
    av = a[np.logical_and.reduce([a[c].eq(v) for c, v in arm_a.items()])]
    bv = a[np.logical_and.reduce([a[c].eq(v) for c, v in arm_b.items()])]
    av = av[keys + ["seed", "_metric"]].rename(columns={"_metric": "a"})
    bv = bv[keys + ["seed", "_metric"]].rename(columns={"_metric": "b"})
    p = bv.merge(av, on=keys + ["seed"], how="inner")
    p["delta"] = p["b"] - p["a"]
    return p


def star(lo: float, hi: float) -> str:
    return "*" if np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0) else "ns"


manifest: list[dict] = []

# ---------------------------------------------------------------- Figure 1
from src import data as D  # noqa: E402
from src import splits as S  # noqa: E402

t = read("figures/table1_endpoints.csv").set_index("endpoint").loc[EPS].reset_index()
years = D.load_years()
df_sol = D.load_endpoint("solubility", years)
assign = S.build_all(df_sol, np_col="is_np_any", seed=42)

fig = plt.figure(figsize=(7.2, 3.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.85, 0.9], wspace=0.32,
                      left=0.14, right=0.985, top=0.89, bottom=0.22)
y = np.arange(len(EPS))
ax = fig.add_subplot(gs[0, 0])
non_np = t["n"] - t["n_np"]
ax.barh(y, non_np, color="#C9D7E8", height=0.65, label="Non-NP")
ax.barh(y, t["n_np"], left=non_np, color="#8172B2", height=0.65, label="NP")
for i, r in t.iterrows():
    ax.text(r["n"] + 650, i, f'{int(r["n"]):,}', va="center", fontsize=6.6)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(0, 55500)
ax.set_xlabel("Curated molecules (total count shown)")
ax.legend(frameon=False, loc="lower right", ncol=2)
panel(ax, "A", "Endpoint size")
clean(ax, "x")

ax = fig.add_subplot(gs[0, 1])
ax.barh(y, t["n_np"], color="#8172B2", height=0.65)
for i, r in t.iterrows():
    ax.text(r["n_np"] + 24, i, f'{int(r["n_np"]):,}  ({r["np_frac"]:.1f}%)', va="center", fontsize=6.6)
ax.set_yticks(y, [])
ax.invert_yaxis()
ax.set_xlim(0, 1910)
ax.set_xlabel("NP molecules (count, %)")
panel(ax, "B", "NP evidence")
clean(ax, "x")

ax = fig.add_subplot(gs[0, 2])
roles = ["train", "valid", "test", "test_id"]
role_col = {"train": "#9DB2CE", "valid": "#D5DEE9", "test": "#D55E00", "test_id": "#0072B2"}
role_lab = {"train": "Train", "valid": "Validation", "test": "Test", "test_id": "In-domain test"}
counts = pd.DataFrame({s: pd.Series(assign[s]).value_counts() for s in SPLITS}).fillna(0)
bottom = np.zeros(len(SPLITS))
for role in roles:
    vals = np.array([counts.loc[role, s] if role in counts.index else 0 for s in SPLITS], dtype=float)
    totals = np.array([counts[s].sum() for s in SPLITS])
    pct = vals / totals * 100
    ax.bar(np.arange(4), pct, bottom=bottom, width=0.66, color=role_col[role], label=role_lab[role])
    bottom += pct
ax.set_xticks(np.arange(4), ["Random", "Scaffold", "Temporal", "NP\ncold start"], rotation=28, ha="right")
ax.set_ylim(0, 100)
ax.set_ylabel("Molecules (%)")
ax.set_xlabel("Solubility, seed 42")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25), columnspacing=0.9)
panel(ax, "C", "Partition composition")
ax.texts[-1].set_x(-0.16)
clean(ax, "y")
save(fig, "Figure_1_data_landscape", "figures/table1_endpoints.csv; data/processed/solubility.parquet; src/splits.py")

# ---------------------------------------------------------------- Figure 2
pilot = read("pilot/pilot_results_seeds.csv")
pilot["_metric"] = metric(pilot)
b = pilot[(pilot.model == "lgbm_ecfp4") & (pilot.role == "test")].copy()
bs = summary(b, ["endpoint", "split"])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), gridspec_kw={"width_ratios": [1.45, 1]})
fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.20, wspace=0.33)
ax = axes[0]
x = np.arange(len(EPS))
offsets = np.linspace(-0.27, 0.27, 4)
for s, off in zip(SPLITS, offsets):
    z = bs[bs.split == s].set_index("endpoint").loc[EPS]
    ax.errorbar(x + off, z["mean"], yerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt=MARK[s], ms=4.1, lw=0.8, capsize=2, capthick=0.7,
                color=COL[s], label=SLAB[s])
ax.set_xticks(x, [ELAB[e] for e in EPS], rotation=32, ha="right")
ax.set_ylim(0, 1.0)
ax.set_ylabel("AUROC / Spearman $\\rho$")
ax.legend(frameon=False, ncol=2, loc="upper left")
panel(ax, "A", "Five-seed performance by partition")
clean(ax, "y")

# paired split-minus-random differences, matched by endpoint and seed
rows = []
for (ep, seed, split), g in b.groupby(["endpoint", "seed", "split"]):
    if split == "random":
        continue
    ref = b[(b.endpoint == ep) & (b.seed == seed) & (b.split == "random")]
    if len(ref) == 1 and len(g) == 1:
        rows.append({"endpoint": ep, "seed": seed, "split": split,
                     "delta": float(g._metric.iloc[0] - ref._metric.iloc[0])})
deltas = pd.DataFrame(rows)
ds = summary(deltas, ["endpoint", "split"], "delta")
sign_rows = []
for (ep, split), g in deltas.groupby(["endpoint", "split"]):
    z = ds[(ds.endpoint == ep) & (ds.split == split)].iloc[0]
    sign_rows.append({"endpoint": ep, "split": split, "significant": star(z.lo, z.hi) == "*",
                      "all_negative": bool((g.delta < 0).all()), "n_pairs": len(g)})
pd.DataFrame(sign_rows).to_csv(OUT / "Figure_2_statistics.csv", index=False)

ax = axes[1]
y = np.arange(len(EPS))
for s, off in zip(SPLITS[1:], np.linspace(-0.22, 0.22, 3)):
    z = ds[ds.split == s].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt=MARK[s], ms=4.0, lw=0.8, capsize=2, capthick=0.7,
                color=COL[s], label=SLAB[s])
    for i, (_, r) in enumerate(z.iterrows()):
        if star(r.lo, r.hi) == "*":
            ax.text(r.lo - 0.012, i + off, "*", color=COL[s], fontsize=9,
                    fontweight="bold", ha="right", va="center")
ax.axvline(0, color="#333333", lw=0.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(-0.75, 0.07)
ax.set_xlabel("Paired $\\Delta$ vs random (95% CI)")
ax.text(0.02, 0.015, "* CI excludes 0\n120/120 differences < 0", transform=ax.transAxes,
        fontsize=6.3, ha="left", va="bottom")
panel(ax, "B", "Paired degradation against random")
clean(ax, "x")
save(fig, "Figure_2_partition_degradation", "pilot/pilot_results_seeds.csv; Figure_2_statistics.csv")

# ---------------------------------------------------------------- Figure 3
repr_df = read("pilot/repr_ablation.csv")
repr_df["_metric"] = metric(repr_df)
repr_test = repr_df[repr_df.role == "test"]
repr_order = ["ecfp4", "ecfp6", "maccs", "desc", "desc+ecfp4"]
repr_lab = {"ecfp4": "ECFP4", "ecfp6": "ECFP6", "maccs": "MACCS", "desc": "RDKit 2D", "desc+ecfp4": "RDKit + ECFP4"}
repr_col = {"ecfp4": "#0072B2", "ecfp6": "#56B4E9", "maccs": "#999999", "desc": "#E69F00", "desc+ecfp4": "#D55E00"}
# Average per endpoint first, then across eight endpoints.
ep_repr = summary(repr_test, ["endpoint", "split", "repr"])
pairs = read("pilot/main_pairs.csv")
cp = pairs[(pairs.vs == "lgbm_concat − lgbm_ecfp4") & (pairs.role == "test") & pairs.split.isin(["random", "np_coldstart"])].copy()
cp = cp.rename(columns={"ci_lo": "lo", "ci_hi": "hi"})
hp = read("pilot/hparam_control_summary.csv")

fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
fig.subplots_adjust(left=0.14, right=0.985, top=0.94, bottom=0.12, wspace=0.28, hspace=0.52)
for ax, split, letter in [(axes[0, 0], "random", "A"), (axes[0, 1], "np_coldstart", "B")]:
    zall = ep_repr[ep_repr.split == split]
    x = np.arange(len(repr_order))
    vals = []
    for j, rp in enumerate(repr_order):
        z = zall[zall.repr == rp].set_index("endpoint").loc[EPS]
        m, lo, hi, _ = ci(z["mean"].to_numpy())
        vals.append(m)
        ax.errorbar(j, m, yerr=[[m - lo], [hi - m]], fmt="o", color=repr_col[rp], capsize=3, lw=1.0)
        ax.scatter(np.full(len(z), j) + np.linspace(-0.07, 0.07, len(z)), z["mean"],
                   s=7, color=repr_col[rp], alpha=0.32, edgecolors="none")
    ax.set_xticks(x, [repr_lab[r] for r in repr_order], rotation=24, ha="right")
    ax.set_ylim(0.3, 0.9)
    ax.set_ylabel("Mean AUROC / Spearman $\\rho$")
    panel(ax, letter, f'{SLAB[split]}: representation comparison')
    clean(ax, "y")

ax = axes[1, 0]
y = np.arange(len(EPS))
for split, off, color in [("random", -0.14, COL["random"]), ("np_coldstart", 0.14, COL["np_coldstart"])]:
    z = cp[cp.split == split].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt="o", ms=3.8, lw=0.8, capsize=2, color=color, label=SLAB[split])
    for i, (_, r) in enumerate(z.iterrows()):
        ax.text(r.hi + 0.006, i + off, star(r.lo, r.hi), fontsize=6.2,
                color=color if star(r.lo, r.hi) == "*" else "#666666", va="center", fontweight="bold")
ax.axvline(0, color="#333333", lw=0.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(-0.01, 0.19)
ax.set_xlabel("RDKit + ECFP4 minus ECFP4 (95% CI)")
ax.legend(frameon=False, loc="lower right")
panel(ax, "C", "Paired representation gain")
clean(ax, "x")

ax = axes[1, 1]
y = np.arange(len(EPS))
for split, off, color in [("random", -0.14, COL["random"]), ("np_coldstart", 0.14, COL["np_coldstart"])]:
    z = hp[hp.split == split].set_index("endpoint").loc[EPS]
    ax.scatter(z["B_minus_A"], y + off - 0.055, marker="o", s=20, facecolors="none", edgecolors=color,
               linewidths=1.0, label=f"{SLAB[split]}: capacity")
    ax.scatter(z["C_minus_B"], y + off + 0.055, marker="D", s=20, color=color,
               label=f"{SLAB[split]}: representation")
    for i, (_, r) in enumerate(z.iterrows()):
        ax.plot([r.B_minus_A, r.C_minus_B], [i + off - 0.055, i + off + 0.055], color=color, lw=0.5, alpha=0.45)
ax.axvline(0, color="#333333", lw=0.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlabel("Metric increment")
ax.legend(frameon=False, loc="lower right", fontsize=5.3, ncol=2, columnspacing=0.7)
panel(ax, "D", "Capacity-controlled decomposition")
clean(ax, "x")
fig.text(0.5, 0.025, "A,B: points are endpoint means (3 seeds); error bars are 95% CIs across 8 endpoints.  C: per-seed paired CI; * excludes 0.",
         ha="center", fontsize=6.2)
save(fig, "Figure_3_representation_capacity", "pilot/repr_ablation.csv; pilot/main_pairs.csv; pilot/hparam_control_summary.csv")

# ---------------------------------------------------------------- Figure 4
main = read("pilot/main_model_table.csv").rename(columns={"ci_lo": "lo", "ci_hi": "hi"})
models = ["dummy", "knn_tanimoto", "chemberta", "dmpnn", "lgbm_ecfp4", "lgbm_concat"]
mlab = {"dummy": "Dummy", "knn_tanimoto": "kNN (Tanimoto)", "chemberta": "ChemBERTa",
        "dmpnn": "D-MPNN", "lgbm_ecfp4": "LightGBM: ECFP4", "lgbm_concat": "LightGBM: RDKit + ECFP4"}
mcol = {"dummy": "#BBBBBB", "knn_tanimoto": "#56B4E9", "chemberta": "#E69F00",
        "dmpnn": "#CC79A7", "lgbm_ecfp4": "#0072B2", "lgbm_concat": "#009E73"}
mmark = {"dummy": "x", "knn_tanimoto": "v", "chemberta": "^", "dmpnn": "s", "lgbm_ecfp4": "o", "lgbm_concat": "D"}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.15), sharey=True)
fig.subplots_adjust(left=0.14, right=0.985, top=0.88, bottom=0.31, wspace=0.16)
for ax, split, letter in zip(axes, ["random", "np_coldstart"], ["A", "B"]):
    zsplit = main[(main.split == split) & (main.role == "test")]
    y = np.arange(len(EPS))
    offsets = np.linspace(0.26, -0.26, len(models))
    for m, off in zip(models, offsets):
        z = zsplit[zsplit.model == m].set_index("endpoint").reindex(EPS)
        ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                    fmt=mmark[m], ms=3.8, lw=0.65, capsize=1.5, color=mcol[m], label=mlab[m])
        if m in ["dmpnn", "chemberta"]:
            pp = pairs[(pairs.vs == f"{m} − lgbm_concat") & (pairs.split == split) & (pairs.role == "test")].set_index("endpoint")
            for i, ep in enumerate(EPS):
                if ep in pp.index:
                    r = pp.loc[ep]
                    if star(r.ci_lo, r.ci_hi) == "*":
                        xm = z.loc[ep, "mean"]
                        ax.text(xm, i + off - 0.10, "*", color=mcol[m], fontsize=8, ha="center", va="bottom", fontweight="bold")
    ax.set_yticks(y, [ELAB[e] for e in EPS])
    ax.set_xlim(0.42, 0.96)
    ax.set_xlabel("AUROC / Spearman $\\rho$")
    panel(ax, letter, SLAB[split])
    clean(ax, "x")
axes[0].invert_yaxis()
axes[0].set_ylabel("Endpoint")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.015))
fig.text(0.5, 0.18, "Mean and 95% CI. * versus RDKit + ECFP4: paired 95% CI excludes 0 (3 shared seeds).",
         ha="center", fontsize=6.3)
save(fig, "Figure_4_model_comparison", "pilot/main_model_table.csv; pilot/main_pairs.csv")

# ---------------------------------------------------------------- Figure 5
over = read("ablation/overlap.csv")
drop = read("ablation/drop_sim.csv")
drop["_metric"] = metric(drop)
drop_arm = drop[drop.task.notna()].copy()
# The ablation arms use the concatenated representation; use the same frozen
# three-seed full-training arm for a like-for-like paired comparison.
full = repr_df[repr_df.repr == "desc+ecfp4"].copy()
# Align seed/endpoint/split/role for filter minus full.
f = full[["endpoint", "split", "role", "seed", "_metric"]].rename(columns={"_metric": "full"})
d = drop_arm[["endpoint", "split", "role", "seed", "_metric"]].rename(columns={"_metric": "filtered"})
dd = d.merge(f, on=["endpoint", "split", "role", "seed"], how="inner")
dd["cost"] = dd["filtered"] - dd["full"]
# NP-in-domain gaps before/after filtering.
np_gap = dd[dd.split == "np_coldstart"].pivot_table(index=["endpoint", "seed"], columns="role", values=["full", "filtered"], aggfunc="first")
gap_rows = []
for (ep, seed), r in np_gap.iterrows():
    gap_rows.append({"endpoint": ep, "seed": seed, "full": r[("full", "test")] - r[("full", "test_id")],
                     "filtered": r[("filtered", "test")] - r[("filtered", "test_id")]})
gap = pd.DataFrame(gap_rows)
# Equal-N gap.
eq = read("ablation/equal_n.csv")
eq["_metric"] = metric(eq)
eq_gap_rows = []
for (ep, seed), g in eq[eq.split == "np_coldstart"].groupby(["endpoint", "seed"]):
    if set(g.role) >= {"test", "test_id"}:
        a = g.set_index("role")._metric
        eq_gap_rows.append({"endpoint": ep, "seed": seed, "equal_n": a["test"] - a["test_id"]})
eq_gap = pd.DataFrame(eq_gap_rows).merge(gap[["endpoint", "seed", "full"]], on=["endpoint", "seed"], how="inner")

fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7))
fig.subplots_adjust(left=0.15, right=0.985, top=0.94, bottom=0.12, wspace=0.30, hspace=0.50)
ax = axes[0, 0]
drop_sum = drop[drop.n_kept.notna() & drop.task.isna()].copy()
x = np.arange(len(EPS))
for split, off in [("random", -0.18), ("np_coldstart", 0.18)]:
    z = drop_sum[drop_sum.split == split].set_index("endpoint").loc[EPS]
    ax.bar(x + off, z.drop_frac * 100, width=0.34, color=COL[split], label=SLAB[split])
ax.set_xticks(x, [ELAB[e] for e in EPS], rotation=32, ha="right")
ax.set_ylabel("Training molecules removed (%)")
ax.set_ylim(0, 55)
ax.legend(frameon=False)
np_over = over[over.split == "np_coldstart"]
scaf_lo = np_over.test_scaffold_in_train_frac.min() * 100
scaf_hi = np_over.test_scaffold_in_train_frac.max() * 100
scaf_text = f"{scaf_lo:.0f}%" if scaf_lo == scaf_hi else f"{scaf_lo:.0f}–{scaf_hi:.0f}%"
ax.text(0.02, 0.96, f"Molecule overlap = {int(over.mol_overlap.max())}\nNP-test scaffolds found in training = {scaf_text}",
        transform=ax.transAxes, va="top", fontsize=5.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#BBBBBB", "lw": 0.6})
panel(ax, "A", "Near-neighbour filter and overlap audit")
clean(ax, "y")

ax = axes[0, 1]
cost = summary(dd[dd.role == "test"], ["endpoint", "split"], "cost")
y = np.arange(len(EPS))
for split, off in [("random", -0.15), ("np_coldstart", 0.15)]:
    z = cost[cost.split == split].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt="o", ms=3.8, lw=0.8, capsize=2, color=COL[split], label=SLAB[split])
    for i, ep in enumerate(EPS):
        vals = dd[(dd.endpoint == ep) & (dd.split == split) & (dd.role == "test")].cost.to_numpy()
        _, dlo, dhi, _ = ci(vals)
        if star(dlo, dhi) == "*":
            ax.text(z.loc[ep, "hi"] + 0.006, y[i] + off, "*", color=COL[split],
                    fontsize=8, fontweight="bold", va="center")
ax.axvline(0, color="#333333", lw=0.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlabel("Filtered minus full training (95% CI)")
ax.legend(frameon=False, loc="upper right")
panel(ax, "B", "Asymmetric cost of near-duplicate removal")
clean(ax, "x")

ax = axes[1, 0]
gap_long = gap.melt(id_vars=["endpoint", "seed"], value_vars=["full", "filtered"], var_name="arm", value_name="gap")
gsum = summary(gap_long, ["endpoint", "arm"], "gap")
y = np.arange(len(EPS))
for arm, off, lab in [("full", -0.15, "Full training"), ("filtered", 0.15, "Near-duplicates removed")]:
    z = gsum[gsum.arm == arm].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt="o" if arm == "full" else "D", ms=3.8, lw=0.8, capsize=2, color=COL[arm], label=lab)
    if arm == "filtered":
        for i, ep in enumerate(EPS):
            vals = (gap[gap.endpoint == ep].filtered - gap[gap.endpoint == ep].full).to_numpy()
            _, dlo, dhi, _ = ci(vals)
            if star(dlo, dhi) == "*":
                ax.text(z.loc[ep, "hi"] + 0.012, y[i] + off, "*", color=COL[arm],
                        fontsize=8, fontweight="bold", va="center")
ax.axvline(0, color="#333333", lw=0.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlabel("NP minus in-domain metric (95% CI)")
ax.legend(frameon=False, loc="upper right")
panel(ax, "C", "Near-neighbour removal widens the NP gap")
clean(ax, "x")

ax = axes[1, 1]
eq_long = eq_gap.melt(id_vars=["endpoint", "seed"], value_vars=["full", "equal_n"], var_name="arm", value_name="gap")
esum = summary(eq_long, ["endpoint", "arm"], "gap")
y = np.arange(len(EPS))
for arm, off, color, lab in [("full", -0.15, "#0072B2", "Full training"), ("equal_n", 0.15, "#E69F00", "5,000 training molecules")]:
    z = esum[esum.arm == arm].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt="o" if arm == "full" else "s", ms=3.8, lw=0.8, capsize=2, color=color, label=lab)
    if arm == "equal_n":
        for i, ep in enumerate(EPS):
            vals = (eq_gap[eq_gap.endpoint == ep].equal_n - eq_gap[eq_gap.endpoint == ep].full).to_numpy()
            _, dlo, dhi, _ = ci(vals)
            if star(dlo, dhi) == "*":
                ax.text(z.loc[ep, "hi"] + 0.012, y[i] + off, "*", color=color,
                        fontsize=8, fontweight="bold", va="center")
ax.axvline(0, color="#333333", lw=0.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlabel("NP minus in-domain metric (95% CI)")
ax.legend(frameon=False, loc="upper right")
panel(ax, "D", "Equal-data control")
clean(ax, "x")
fig.text(0.5, 0.025, "* Paired filtered/subsampled-minus-full 95% CI excludes 0 (3 seeds).",
         ha="center", fontsize=6.2)
save(fig, "Figure_5_coverage_decomposition", "ablation/overlap.csv; ablation/drop_sim.csv; ablation/equal_n.csv; pilot/repr_ablation.csv")

# ---------------------------------------------------------------- Figure 6
cal = read("uncertainty/calib.csv")
con = read("uncertainty/conformal.csv")
strata = read("uncertainty/conformal_strata.csv")
sel = read("uncertainty/selective.csv")
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
fig.subplots_adjust(left=0.10, right=0.98, top=0.94, bottom=0.12, wspace=0.27, hspace=0.48)
ax = axes[0, 0]
methods = ["raw", "platt", "isotonic"]
mth_col = {"raw": "#9BB7D4", "platt": "#0072B2", "isotonic": "#16425B"}
x = np.arange(4)
for j, method in enumerate(methods):
    z = cal[cal.method == method]
    means, lows, highs = [], [], []
    for split in SPLITS:
        m, lo, hi, _ = ci(z[z.split == split].ece.to_numpy())
        means.append(m); lows.append(lo); highs.append(hi)
    means = np.array(means)
    ax.bar(x + (j - 1) * 0.25, means, width=0.23, color=mth_col[method],
           yerr=[means - np.array(lows), np.array(highs) - means], capsize=2,
           error_kw={"lw": 0.6, "capthick": 0.6}, label=method.capitalize())
# paired isotonic-vs-raw significance annotations
for i, split in enumerate(SPLITS):
    p = paired_table(cal.assign(_metric=cal.ece), ["endpoint", "model"], {"method": "raw", "split": split}, {"method": "isotonic", "split": split})
    m, lo, hi, _ = ci(p.delta.to_numpy())
    if star(lo, hi) == "*":
        ymax = cal[(cal.split == split)].groupby("method").ece.mean().max()
        ax.text(i + 0.25, ymax + 0.011, "*", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x, [SLAB[s] for s in SPLITS], rotation=18, ha="right")
ax.set_ylabel("Expected calibration error")
ax.set_ylim(0, 0.125)
ax.legend(frameon=False, ncol=3, loc="upper left")
panel(ax, "A", "Post-hoc classification calibration")
clean(ax, "y")

ax = axes[0, 1]
conditions = [("random", "test", "Random", COL["random"], "o"),
              ("scaffold", "test", "Scaffold", COL["scaffold"], "s"),
              ("time", "test", "Temporal", COL["time"], "^"),
              ("np_coldstart", "test", "NP cold start: NP", COL["np_coldstart"], "D"),
              ("np_coldstart", "test_id", "NP cold start: in-domain", "#0072B2", "o")]
for split, role, lab, color, marker in conditions:
    z = con[(con.split == split) & (con.role == role)]
    levels = sorted(z.level.unique())
    means, lows, highs = [], [], []
    for level in levels:
        m, lo, hi, _ = ci(z[z.level == level].coverage.to_numpy())
        means.append(m); lows.append(lo); highs.append(hi)
    ax.errorbar(levels, means, yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
                fmt=marker, ms=3.8, lw=1.1, capsize=2, color=color, label=lab)
ax.plot([0.28, 0.94], [0.28, 0.94], ls="--", color="#777777", lw=0.8, label="Nominal")
ax.set_xlabel("Nominal interval coverage")
ax.set_ylabel("Empirical coverage")
ax.set_xlim(0.28, 0.94); ax.set_ylim(0.28, 0.94)
ax.legend(frameon=False, loc="lower right", fontsize=5.6)
ax.text(0.04, 0.96, "90%: NP = 0.740; in-domain = 0.904\nMean width: 1.89 vs 1.89 label units",
        transform=ax.transAxes, va="top", fontsize=6.1)
panel(ax, "B", "Conformal coverage under distribution shift")
clean(ax, "both")

ax = axes[1, 0]
st = strata[(strata.split == "np_coldstart") & (strata.role == "test") & strata.stratum.isin(["sim_q1", "sim_q2", "sim_q3", "sim_q4"])]
heat = np.array([[st[(st.endpoint == ep) & (st.stratum == f"sim_q{q}")].coverage.mean() for q in range(1, 5)] for ep in REG])
im = ax.imshow(heat, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=6.8,
                color="white" if heat[i, j] < 0.82 else "black")
ax.set_xticks(range(4), ["Q1\nlowest", "Q2", "Q3", "Q4\nhighest"])
ax.set_yticks(range(len(REG)), [ELAB[e] for e in REG])
ax.set_xlabel("Nearest-neighbour similarity quartile")
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Coverage", fontsize=7)
cb.ax.tick_params(labelsize=6)
panel(ax, "C", "90% coverage by similarity stratum")

ax = axes[1, 1]
sr = sel[sel.task == "regression"]
for split in SPLITS:
    z = sr[sr.split == split]
    levels = sorted(z.coverage.unique())
    means, lows, highs = [], [], []
    for level in levels:
        m, lo, hi, _ = ci(z[z.coverage == level].value.to_numpy())
        means.append(m); lows.append(lo); highs.append(hi)
    ax.errorbar(levels, means, yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
                fmt=MARK[split], ms=3.0, lw=1.0, capsize=1.3, color=COL[split], label=SLAB[split])
    # paired retained-10% minus full-set MAE significance
    p = paired_table(z.assign(_metric=z.value), ["endpoint", "model"], {"coverage": 1.0}, {"coverage": 0.1})
    m, lo, hi, _ = ci(p.delta.to_numpy())
    if star(lo, hi) == "*":
        ax.text(0.1, means[0] - 0.018, "*", color=COL[split], fontsize=9, ha="center", va="top", fontweight="bold")
ax.set_xlabel("Retained fraction (most in-domain first)")
ax.set_ylabel("MAE of retained subset")
ax.legend(frameon=False, loc="upper right")
ax.text(0.98, 0.04, "* 10% vs 100%, paired CI excludes 0", transform=ax.transAxes,
        ha="right", fontsize=6.1)
panel(ax, "D", "Selective prediction")
clean(ax, "both")
save(fig, "Figure_6_uncertainty", "uncertainty/calib.csv; uncertainty/conformal.csv; uncertainty/conformal_strata.csv; uncertainty/selective.csv")

# ---------------------------------------------------------------- Figure 7
ev = read("herg_external/eval_seeds.csv")
bins = read("herg_external/bins_seeds.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.15, 1]})
fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.25, wspace=0.28)
ax = axes[0]
order = ["external_NP", "combined_NP", "chembl_NP", "chembl_in_domain_control"]
labels = ["External NP\n(absent from ChEMBL)", "Combined NP", "ChEMBL NP", "In-domain control"]
colors = ["#8172B2", "#56B4E9", "#D55E00", "#0072B2"]
x = np.arange(len(order))
means, los, his, ns = [], [], [], []
for key in order:
    z = ev[ev.test_set == key]
    m, lo, hi, _ = ci(z.auroc.to_numpy())
    means.append(m); los.append(lo); his.append(hi); ns.append(int(z.n.iloc[0]))
means = np.array(means)
ax.bar(x, means, color=colors, width=0.64,
       yerr=[means - np.array(los), np.array(his) - means], capsize=3,
       error_kw={"lw": 0.8, "capthick": 0.8})
for i, (m, hi, n) in enumerate(zip(means, his, ns)):
    ax.text(i, hi + 0.006, f"{m:.3f}", ha="center", fontsize=6.8)
    ax.text(i, 0.607, f"n={n:,}", ha="center", fontsize=6.2, color="white", fontweight="bold")
ax.set_xticks(x, labels, rotation=15, ha="right")
ax.set_ylim(0.60, 0.91)
ax.set_ylabel("AUROC")
panel(ax, "A", "Zero-shot hERG transfer")
clean(ax, "y")

ax = axes[1]
bin_order = ["0-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-1.0"]
x = np.arange(len(bin_order))
means, los, his, ns = [], [], [], []
for key in bin_order:
    z = bins[bins["bin"] == key]
    m, lo, hi, _ = ci(z.auroc.to_numpy())
    means.append(m); los.append(lo); his.append(hi); ns.append(int(round(z.n.mean())))
means = np.array(means)
ax.bar(x, means, color="#8172B2", width=0.62,
       yerr=[means - np.array(los), np.array(his) - means], capsize=3,
       error_kw={"lw": 0.8, "capthick": 0.8})
for i, (m, hi, n) in enumerate(zip(means, his, ns)):
    ax.text(i, hi + 0.006, f"{m:.3f}", ha="center", fontsize=6.6)
    ax.text(i, 0.51, f"n≈{n}", ha="center", fontsize=6.2, color="white", fontweight="bold")
ax.set_xticks(x, bin_order)
ax.set_ylim(0.50, 1.04)
ax.set_xlabel("Tanimoto similarity to training set")
ax.set_ylabel("AUROC on external NP")
panel(ax, "B", "Similarity does not order external ranking quality")
clean(ax, "y")
fig.text(0.5, 0.04, "Bars show mean and Student-t 95% CI over 3 seeds; sample counts are shown in each panel.",
         ha="center", fontsize=6.3)
save(fig, "Figure_7_external_herg", "herg_external/eval_seeds.csv; herg_external/bins_seeds.csv")

pd.DataFrame(manifest).to_csv(OUT / "figure_manifest.csv", index=False)
print(pd.DataFrame(manifest).to_string(index=False))
print(f"Saved {len(manifest)} figures to {OUT}")
