"""Redraw the five JMC main figures using the approved vivid redesign.

All values are recomputed from frozen result CSV files. No model is retrained.
The script writes fixed-width 600-dpi PNG, RGB/LZW TIFF, vector PDF, long-format
plot data, a provenance manifest, and English captions to main_figures_v2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
R = ROOT / "results"
OUT = R / "figures"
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
COL = {"random": "#0072B2", "scaffold": "#009E73", "time": "#D55E00", "np_coldstart": "#CC79A7",
       "full": "#0072B2", "filtered": "#CC79A7"}
MARK = {"random": "o", "scaffold": "s", "time": "^", "np_coldstart": "D"}
INK = "#252525"
MUTED = "#6E6E6E"
GRID = "#D8D8D8"
SEQ = LinearSegmentedColormap.from_list("np_admet_seq", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#08519C"])
DIV = LinearSegmentedColormap.from_list("np_admet_div", ["#B2182B", "#F7F7F7", "#2166AC"])
DIV.set_bad("#E6E6E6")
SEQ.set_bad("#E6E6E6")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.65, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.1,
    "lines.markersize": 4, "savefig.facecolor": "white", "figure.facecolor": "white",
    "axes.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

manifest: list[dict] = []


def read(rel: str) -> pd.DataFrame:
    return pd.read_csv(R / rel)


def metric(df: pd.DataFrame) -> pd.Series:
    return df["spearman"].fillna(df["auroc"])


def lighten(color: str, amount: float = 0.55) -> str:
    import matplotlib.colors as mcolors
    rgb = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb + (1 - rgb) * amount)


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
    ax.set_title(title, loc="left", pad=5, fontweight="semibold")
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top", ha="left")


def clean(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=INK)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.45, ls=":", zorder=0)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, stem: str, sources: str, recipes: str):
    """Export at the exact designed physical size; no tight-bbox resizing."""
    png = OUT / f"{stem}.png"
    tiff = OUT / f"{stem}.tiff"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=600, facecolor="white", edgecolor="none")
    fig.savefig(pdf, dpi=600, facecolor="white", edgecolor="none")
    # ACS artwork must be RGB: matplotlib writes RGBA PNGs, so flatten to RGB here
    with Image.open(png) as im:
        rgb = im.convert("RGB")
        rgb.save(png, dpi=(600, 600))
        rgb.save(tiff, compression="tiff_lzw", dpi=(600, 600))
    width, height = fig.get_size_inches()
    manifest.append({"figure": stem, "width_in": round(float(width), 2),
                     "height_in": round(float(height), 2), "sources": sources,
                     "recipes": recipes, "png": png.name, "tiff": tiff.name, "pdf": pdf.name})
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
    return "*" if np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0) else ""


def endpoint_mean_row(z: pd.DataFrame, splits: list[str]) -> pd.DataFrame:
    rows = []
    for s in splits:
        vals = z[z.split == s].set_index("endpoint").loc[EPS, "mean"].to_numpy()
        m, lo, hi, n = ci(vals)
        rows.append({"split": s, "mean": m, "lo": lo, "hi": hi, "n": n})
    return pd.DataFrame(rows)


def heatmap(ax, values: np.ndarray, row_labels: list[str], col_labels: list[str],
            cmap, norm, best_by_row: bool = False, stars: np.ndarray | None = None,
            show_y: bool = True):
    im = ax.pcolormesh(np.arange(values.shape[1]), np.arange(values.shape[0]), values,
                       cmap=cmap, norm=norm, shading="auto", edgecolors="white", linewidth=.8)
    ax.set_xlim(-.5, values.shape[1] - .5)
    ax.set_ylim(values.shape[0] - .5, -.5)
    ax.set_xticks(np.arange(len(col_labels)), col_labels)
    ax.set_yticks(np.arange(len(row_labels)), row_labels if show_y else [])
    ax.set_xticks(np.arange(-.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="x", rotation=28)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            rgba = im.cmap(im.norm(val))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            color = MUTED if not np.isfinite(val) else ("white" if luminance < 0.48 else INK)
            suffix = stars[i, j] if stars is not None else ""
            label = "NA" if not np.isfinite(val) else f"{val:.3f}{suffix}"
            ax.text(j, i, label, ha="center", va="center", fontsize=5.6,
                    color=color, fontweight="bold" if suffix else "normal")
        if best_by_row and np.isfinite(values[i]).any():
            j = int(np.nanargmax(values[i]))
            ax.add_patch(Rectangle((j - .49, i - .49), .98, .98, fill=False,
                                   edgecolor=INK, linewidth=1.0, zorder=5))
    ax.spines[:].set_visible(False)
    return im


def vector_colorbar(cax, mappable, ticks, label):
    """Continuous color scale made from vector quadrilaterals, never a raster strip."""
    norm, cmap = mappable.norm, mappable.cmap
    vals = np.linspace(norm.vmin, norm.vmax, 256)
    edges = np.linspace(norm.vmin, norm.vmax, 257)
    cax.pcolormesh([0, 1], edges, vals[:, None], cmap=cmap, norm=norm, shading="auto")
    cax.set(xlim=(0, 1), ylim=(norm.vmin, norm.vmax), xticks=[], yticks=ticks)
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel(label, fontsize=6.5)
    cax.tick_params(axis="y", labelsize=5.8, length=2)
    cax.spines[:].set_visible(False)
    return cax


# ---------------------------------------------------------------- Figure 1
from src import data as D  # noqa: E402
from src import splits as S  # noqa: E402

t = read("figures/table1_endpoints.csv").set_index("endpoint").loc[EPS].reset_index()
years = D.load_years()
df_sol = D.load_endpoint("solubility", years)
assign = S.build_all(df_sol, np_col="is_np_any", seed=42)

fig = plt.figure(figsize=(7.2, 3.60))
gs = fig.add_gridspec(1, 3, width_ratios=[1.52, .90, .92], wspace=.30,
                      left=.13, right=.985, top=.88, bottom=.30)
y = np.arange(len(EPS))
ax = fig.add_subplot(gs[0, 0])
non_np = t["n"] - t["n_np"]
ax.barh(y + .025, non_np, color="#D0D0D0", alpha=.16, height=.63, zorder=1)
ax.barh(y, non_np, color=lighten(COL["random"], .70), edgecolor=COL["random"],
        linewidth=.65, height=.63, label="Non-NP", zorder=2)
ax.barh(y, t["n_np"], left=non_np, color=lighten(COL["np_coldstart"], .30),
        edgecolor=COL["np_coldstart"], linewidth=.65, height=.63, label="NP", zorder=3)
for i, r in t.iterrows():
    ax.text(r["n"] + 600, i, f'{int(r["n"]):,}', va="center", fontsize=5.8)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(0, 55500)
ax.set_xlabel("Curated molecules (total count shown)")
ax.legend(frameon=False, loc="lower right", ncol=2)
panel(ax, "A", "Endpoint size")
clean(ax, "x")

ax = fig.add_subplot(gs[0, 1])
for i, r in t.iterrows():
    is_vdss = r.endpoint == "vdss"
    ax.barh(i, r.n_np, color=lighten(COL["np_coldstart"], .35),
            edgecolor=MUTED if is_vdss else COL["np_coldstart"], linewidth=.7,
            linestyle="--" if is_vdss else "-", height=.63)
    ax.text(r.n_np + 24, i, f'{int(r.n_np):,}  ({r.np_frac:.1f}%)', va="center", fontsize=5.8)
ax.set_yticks(y, [])
ax.invert_yaxis()
ax.set_xlim(0, 1910)
ax.set_xlabel("NP molecules (count, %)")
ax.text(.98, .02, "* Vdss: exploratory", transform=ax.transAxes, ha="right", fontsize=5.6, color=MUTED)
panel(ax, "B", "NP evidence")
clean(ax, "x")

ax = fig.add_subplot(gs[0, 2])
roles = ["train", "valid", "test", "test_id"]
role_col = {"train": "#9DB2CE", "valid": "#D5DEE9", "test": "#D55E00", "test_id": "#0072B2"}
role_lab = {"train": "Train", "valid": "Validation", "test": "Test", "test_id": "In-domain test"}
counts = pd.DataFrame({s: pd.Series(assign[s]).value_counts() for s in SPLITS}).fillna(0)
bottom = np.zeros(len(SPLITS))
totals = np.array([counts[s].sum() for s in SPLITS])
for role in roles:
    vals = np.array([counts.loc[role, s] if role in counts.index else 0 for s in SPLITS], dtype=float)
    pct = vals / totals * 100
    ax.bar(np.arange(4), pct, bottom=bottom, width=.66, color=lighten(role_col[role], .22),
           edgecolor=role_col[role], linewidth=.55, label=role_lab[role])
    bottom += pct
for i, total in enumerate(totals):
    ax.text(i, 102, f"n={int(total):,}", ha="center", va="bottom", fontsize=5.5)
ax.set_xticks(np.arange(4), ["Random", "Scaffold", "Temporal", "NP\ncold start"], rotation=25, ha="right")
ax.set_ylim(0, 110)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Molecules (%)")
ax.set_xlabel("Solubility, seed 42")
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center",
           bbox_to_anchor=(.5, .012), columnspacing=1.0)
panel(ax, "C", "Partition composition")
clean(ax, "y")
t.assign(split_example="solubility_seed_42").to_csv(OUT / "Figure_1_plot_data.csv", index=False)
save(fig, "Figure_1_data_landscape", "figures/table1_endpoints.csv; data/processed/solubility.parquet; src/splits.py",
     "basic.stacked_bar")

# ---------------------------------------------------------------- Figure 2
pilot = read("pilot/pilot_results_seeds.csv")
pilot["_metric"] = metric(pilot)
b = pilot[(pilot.model == "lgbm_ecfp4") & (pilot.role == "test")].copy()
bs = summary(b, ["endpoint", "split"])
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
mean_summary = endpoint_mean_row(bs, SPLITS)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.15), gridspec_kw={"width_ratios": [1.28, 1]})
fig.subplots_adjust(left=.12, right=.985, top=.88, bottom=.22, wspace=.30)
ax = axes[0]
y = np.arange(len(EPS) + 1)
offsets = np.linspace(-.27, .27, 4)
for s, off in zip(SPLITS, offsets):
    z = bs[bs.split == s].set_index("endpoint").loc[EPS]
    yy = np.arange(len(EPS)) + off
    ax.errorbar(z["mean"], yy, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt=MARK[s], ms=4.0, lw=.75, capsize=1.8, capthick=.65,
                markeredgecolor="white", markeredgewidth=.45, color=COL[s], label=SLAB[s], zorder=3)
    m = mean_summary[mean_summary.split == s].iloc[0]
    ax.errorbar(m["mean"], len(EPS) + off, xerr=[[m["mean"] - m["lo"]], [m["hi"] - m["mean"]]],
                fmt="D", ms=5.0, lw=.8, capsize=1.8, color=COL[s], markeredgecolor="white",
                markeredgewidth=.5, zorder=4)
ax.axhline(len(EPS) - .55, color="#B8B8B8", lw=.6)
ax.set_yticks(y, [ELAB[e] for e in EPS] + ["Mean$^{\u2020}$"])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("AUROC / Spearman $\\rho$")
split_handles, split_labels = ax.get_legend_handles_labels()
panel(ax, "A", "Five-seed performance by partition")
clean(ax, "x")

ax = axes[1]
y = np.arange(len(EPS))
for s, off in zip(SPLITS[1:], np.linspace(-.25, .25, 3)):
    z = ds[ds.split == s].set_index("endpoint").loc[EPS]
    yy = y + off
    ax.barh(yy + .018, z["mean"], height=.19, color="#C8C8C8", alpha=.14, zorder=1)
    ax.barh(yy, z["mean"], height=.19, color=lighten(COL[s], .60), edgecolor=COL[s],
            linewidth=.7, label=SLAB[s], zorder=2)
    ax.errorbar(z["mean"], yy, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt="none", ecolor=COL[s], elinewidth=.65, capsize=1.6, capthick=.6, zorder=4)
    for i, (_, r) in enumerate(z.iterrows()):
        if star(r.lo, r.hi):
            ax.text(r.lo - .012, yy[i], "*", color=COL[s], fontsize=8,
                    fontweight="bold", ha="right", va="center")
ax.axvspan(-.75, 0, color=COL["time"], alpha=.025, zorder=0)
ax.axvline(0, color=INK, lw=.85)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(-.75, .055)
ax.set_xlabel("Paired $\\Delta$ vs random (95% CI)")
panel(ax, "B", "Paired degradation against random")
clean(ax, "x")
fig.legend(split_handles, split_labels, frameon=False, ncol=4, loc="lower center",
           bbox_to_anchor=(.5, .060), columnspacing=1.2)
fig.text(.5, .015, "Points/bars: mean and Student-t 95% CI; * CI excludes 0.  $^{\u2020}$Descriptive mean across 8 endpoints, not a meta-analysis.",
         ha="center", fontsize=5.8)
bs.assign(panel="A").to_csv(OUT / "Figure_2_performance.csv", index=False)
ds.assign(panel="B").to_csv(OUT / "Figure_2_statistics.csv", index=False)
mean_summary.to_csv(OUT / "Figure_2_endpoint_summary.csv", index=False)
save(fig, "Figure_2_partition_degradation", "pilot/pilot_results_seeds.csv; Figure_2_statistics.csv",
     "advanced.dot_ci; advanced.diverging_bar")

# ---------------------------------------------------------------- Figure 3
repr_df = read("pilot/repr_ablation.csv")
repr_df["_metric"] = metric(repr_df)
repr_test = repr_df[repr_df.role == "test"]
repr_order = ["ecfp4", "ecfp6", "maccs", "desc", "desc+ecfp4"]
repr_lab = {"ecfp4": "ECFP4", "ecfp6": "ECFP6", "maccs": "MACCS", "desc": "RDKit 2D", "desc+ecfp4": "RDKit + ECFP4"}
ep_repr = summary(repr_test, ["endpoint", "split", "repr"])
pairs = read("pilot/main_pairs.csv")
cp = pairs[(pairs.vs == "lgbm_concat − lgbm_ecfp4") & (pairs.role == "test") & pairs.split.isin(["random", "np_coldstart"])].copy()
cp = cp.rename(columns={"ci_lo": "lo", "ci_hi": "hi"})
main = read("pilot/main_model_table.csv").rename(columns={"ci_lo": "lo", "ci_hi": "hi"})
model_order = ["dmpnn", "chemberta", "knn_tanimoto", "lgbm_ecfp4"]
mlab = {"dmpnn": "D-MPNN", "chemberta": "ChemBERTa", "knn_tanimoto": "kNN", "lgbm_ecfp4": "ECFP4"}
fig = plt.figure(figsize=(7.2, 6.65))
gs = fig.add_gridspec(2, 2, left=.12, right=.91, top=.94, bottom=.15, wspace=.30, hspace=.48)
heat_norm = Normalize(vmin=.30, vmax=.90)
heat_im = None
model_delta_rows = []
for idx, (split, letter) in enumerate([("random", "A"), ("np_coldstart", "B")]):
    ax = fig.add_subplot(gs[0, idx])
    zall = ep_repr[ep_repr.split == split]
    vals = np.array([[zall[(zall.endpoint == ep) & (zall.repr == rp)]["mean"].iloc[0] for rp in repr_order] for ep in EPS])
    mean_vals = vals.mean(axis=0)
    vals_ext = np.vstack([vals, mean_vals])
    heat_im = heatmap(ax, vals_ext, [ELAB[e] for e in EPS] + ["Mean$^{\u2020}$"], [repr_lab[r] for r in repr_order],
                      SEQ, heat_norm, best_by_row=True, show_y=(idx == 0))
    panel(ax, letter, f"{SLAB[split]}: representation matrix")
cax = fig.add_axes([.935, .57, .015, .32])
vector_colorbar(cax, heat_im, np.arange(.3, 1.0, .1), "AUROC / Spearman $\\rho$")

ax = fig.add_subplot(gs[1, 0])
y = np.arange(len(EPS))
for split, off in [("random", -.15), ("np_coldstart", .15)]:
    z = cp[cp.split == split].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt=MARK[split], ms=3.8, lw=.75, capsize=1.8, color=COL[split],
                markeredgecolor="white", markeredgewidth=.4, label=SLAB[split])
    for i, (_, r) in enumerate(z.iterrows()):
        if z.index[i] == "vdss" and split == "np_coldstart":
            ax.text(r["mean"], y[i] + off + .28, f'{r["mean"]:+.3f}{star(r.lo, r.hi)}', fontsize=5.5,
                    color=COL[split], va="center", ha="center")
        else:
            ax.text(.232, y[i] + off, f'{r["mean"]:+.3f}{star(r.lo, r.hi)}', fontsize=5.5,
                    color=COL[split], va="center", ha="right")
ax.axvline(0, color=INK, lw=.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(-.012, .24)
ax.set_xlabel("RDKit + ECFP4 minus ECFP4 (95% CI)")
rep_handles, rep_labels = ax.get_legend_handles_labels()
panel(ax, "C", "Paired representation gain")
clean(ax, "x")

ax = fig.add_subplot(gs[1, 1])
np_main = main[(main.split == "np_coldstart") & (main.role == "test")]
model_delta = np.full((len(EPS), len(model_order)), np.nan, dtype=float)
model_stars = np.full((len(EPS), len(model_order)), "", dtype=object)
for i, ep in enumerate(EPS):
    ref = np_main[(np_main.endpoint == ep) & (np_main.model == "lgbm_concat")]["mean"].iloc[0]
    for j, model in enumerate(model_order):
        hit = np_main[(np_main.endpoint == ep) & (np_main.model == model)]
        pp = pairs[(pairs.vs == f"{model} − lgbm_concat") & (pairs.split == "np_coldstart") &
                   (pairs.role == "test") & (pairs.endpoint == ep)]
        if len(hit):
            row = hit.iloc[0]
            delta = row["mean"] - ref
            model_mean = row["mean"]
        else:
            delta = np.nan
            model_mean = np.nan
        model_delta[i, j] = delta
        sig = star(pp.ci_lo.iloc[0], pp.ci_hi.iloc[0]) if len(pp) else ""
        model_stars[i, j] = sig
        model_delta_rows.append({"endpoint": ep, "split": "np_coldstart", "model": model,
                                 "delta_mean": delta, "model_mean": model_mean, "reference_mean": ref,
                                 "paired_ci_lo": pp.ci_lo.iloc[0] if len(pp) else np.nan,
                                 "paired_ci_hi": pp.ci_hi.iloc[0] if len(pp) else np.nan,
                                 "n_pairs": pp.n.iloc[0] if len(pp) else np.nan})
mean_delta = np.nanmean(model_delta, axis=0)
model_delta_ext = np.vstack([model_delta, mean_delta])
model_stars_ext = np.vstack([model_stars, np.full((1, len(model_order)), "", dtype=object)])
vmax = max(.10, float(np.nanmax(np.abs(model_delta_ext))))
div_norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
heatmap(ax, model_delta_ext, [ELAB[e] for e in EPS] + ["Mean$^{\u2020}$"], [mlab[m] for m in model_order],
        DIV, div_norm, best_by_row=False, stars=model_stars_ext, show_y=False)
panel(ax, "D", "NP cold start: model $\\Delta$ vs RDKit + ECFP4")
ax.set_xlabel("Blue: better; red: worse. * paired 95% CI excludes 0", fontsize=5.8)
fig.legend(rep_handles, rep_labels, frameon=False, ncol=2, loc="lower left",
           bbox_to_anchor=(.25, .042), columnspacing=1.0)
fig.text(.5, .009, "A,B: means over 3 seeds; frames = best per endpoint. C,D: paired 95% CIs (3 seeds); * excludes 0.\n$^{\u2020}$Descriptive endpoint average; NA = not available; no multiplicity adjustment.",
         ha="center", fontsize=5.7)
ep_repr.to_csv(OUT / "Figure_3_representation_summary.csv", index=False)
cp.to_csv(OUT / "Figure_3_representation_pairs.csv", index=False)
pd.DataFrame(model_delta_rows).to_csv(OUT / "Figure_3_model_delta.csv", index=False)
save(fig, "Figure_3_representation_and_models", "pilot/repr_ablation.csv; pilot/main_pairs.csv; pilot/main_model_table.csv",
     "advanced.method_heatmap; advanced.dot_ci")

# ---------------------------------------------------------------- Figure 4
over = read("ablation/overlap.csv")
drop = read("ablation/drop_sim.csv")
drop["_metric"] = metric(drop)
drop_arm = drop[drop.task.notna()].copy()
full = repr_df[repr_df.repr == "desc+ecfp4"].copy()
f = full[["endpoint", "split", "role", "seed", "_metric"]].rename(columns={"_metric": "full"})
d = drop_arm[["endpoint", "split", "role", "seed", "_metric"]].rename(columns={"_metric": "filtered"})
dd = d.merge(f, on=["endpoint", "split", "role", "seed"], how="inner")
dd["cost"] = dd["filtered"] - dd["full"]
np_gap = dd[dd.split == "np_coldstart"].pivot_table(index=["endpoint", "seed"], columns="role", values=["full", "filtered"], aggfunc="first")
gap_rows = []
for (ep, seed), r in np_gap.iterrows():
    gap_rows.append({"endpoint": ep, "seed": seed, "full": r[("full", "test")] - r[("full", "test_id")],
                     "filtered": r[("filtered", "test")] - r[("filtered", "test_id")]})
gap = pd.DataFrame(gap_rows)
gap_long = gap.melt(id_vars=["endpoint", "seed"], value_vars=["full", "filtered"], var_name="arm", value_name="gap")
gsum = summary(gap_long, ["endpoint", "arm"], "gap")
cost = summary(dd[dd.role == "test"], ["endpoint", "split"], "cost")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.15), gridspec_kw={"width_ratios": [1.03, 1, 1.12]})
fig.subplots_adjust(left=.11, right=.985, top=.86, bottom=.26, wspace=.34)
ax = axes[0]
drop_sum = drop[drop.n_kept.notna() & drop.task.isna()].copy()
x = np.arange(len(EPS))
for split, off in [("random", -.18), ("np_coldstart", .18)]:
    z = drop_sum[drop_sum.split == split].set_index("endpoint").loc[EPS]
    vals = z.drop_frac.to_numpy() * 100
    ax.bar(x + off + .015, vals, width=.33, color="#C8C8C8", alpha=.13, zorder=1)
    bars = ax.bar(x + off, vals, width=.33, color=lighten(COL[split], .58), edgecolor=COL[split],
                  linewidth=.75, label=SLAB[split], zorder=2)
    for rect, val in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width()/2, val + .8, f"{val:.1f}", ha="center", va="bottom", fontsize=5.1)
ax.set_xticks(x, [ELAB[e] for e in EPS], rotation=32, ha="right")
ax.set_ylabel("Training molecules removed (%)")
ax.set_ylim(0, 48)
ax.legend(frameon=False, loc="upper left")
panel(ax, "A", "Near-neighbour filter")
clean(ax, "y")

ax = axes[1]
y = np.arange(len(EPS))
for split, off in [("random", -.15), ("np_coldstart", .15)]:
    z = cost[cost.split == split].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y + off, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt=MARK[split], ms=3.7, lw=.75, capsize=1.8, color=COL[split],
                markeredgecolor="white", markeredgewidth=.4, label=SLAB[split])
    for i, (_, r) in enumerate(z.iterrows()):
        if star(r.lo, r.hi):
            ax.text(r.hi + .004, y[i] + off, "*", color=COL[split], fontsize=8, fontweight="bold", va="center")
ax.axvline(0, color=INK, lw=.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(-.155, .025)
ax.set_xlabel("Filtered minus full training (95% CI)")
cost_handles, cost_labels = ax.get_legend_handles_labels()
panel(ax, "B", "Cost of near-duplicate removal")
clean(ax, "x")

ax = axes[2]
y = np.arange(len(EPS))
for i, ep in enumerate(EPS):
    a = gsum[(gsum.endpoint == ep) & (gsum.arm == "full")].iloc[0]
    c = gsum[(gsum.endpoint == ep) & (gsum.arm == "filtered")].iloc[0]
    ax.plot([a["mean"], c["mean"]], [i, i], color="#A6A6A6", lw=1.4, solid_capstyle="round", zorder=1)
    ax.annotate("", xy=(c["mean"], i), xytext=(a["mean"], i),
                arrowprops=dict(arrowstyle="->", color="#8C8C8C", lw=.65), zorder=2)
for arm, marker, label in [("full", "o", "Full training"), ("filtered", "D", "Filtered")]:
    z = gsum[gsum.arm == arm].set_index("endpoint").loc[EPS]
    ax.errorbar(z["mean"], y, xerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]], fmt=marker,
                ms=4.2 if arm == "full" else 4.0, lw=.65, capsize=1.5, color=COL[arm],
                markerfacecolor="white" if arm == "full" else COL[arm],
                markeredgecolor=COL[arm], markeredgewidth=.8, label=label, zorder=3)
    if arm == "filtered":
        for i, ep in enumerate(EPS):
            vals = (gap[gap.endpoint == ep].filtered - gap[gap.endpoint == ep].full).to_numpy()
            _, dlo, dhi, _ = ci(vals)
            if star(dlo, dhi):
                ax.text(z.loc[ep, "hi"] + .012, i, "*", color=COL[arm], fontsize=8, fontweight="bold", va="center")
ax.axvline(0, color=INK, lw=.75)
ax.set_yticks(y, [ELAB[e] for e in EPS])
ax.invert_yaxis()
ax.set_xlim(-.62, .08)
ax.set_xlabel("NP minus in-domain metric (95% CI)")
gap_handles, gap_labels = ax.get_legend_handles_labels()
panel(ax, "C", "NP gap before and after filtering")
clean(ax, "x")
fig.legend(cost_handles, cost_labels, frameon=False, ncol=2, loc="lower center",
           bbox_to_anchor=(.47, .070), columnspacing=.8)
fig.legend(gap_handles, gap_labels, frameon=False, ncol=2, loc="lower center",
           bbox_to_anchor=(.82, .070), columnspacing=.8)
fig.text(.5, .015, "A: deterministic molecule counts.  B,C: mean and Student-t 95% CI over 3 seeds; * paired filtered-minus-full CI excludes 0; no multiplicity adjustment.",
         ha="center", fontsize=5.7)
drop_sum[["endpoint", "split", "drop_frac", "n_kept"]].to_csv(OUT / "Figure_4_filter_counts.csv", index=False)
cost.to_csv(OUT / "Figure_4_filter_cost.csv", index=False)
gsum.to_csv(OUT / "Figure_4_np_gap.csv", index=False)
save(fig, "Figure_4_coverage_ablation", "ablation/overlap.csv; ablation/drop_sim.csv; pilot/repr_ablation.csv",
     "basic.grouped_bar; advanced.dot_ci; advanced.dumbbell")

# ---------------------------------------------------------------- Figure 5
cal = read("uncertainty/calib.csv")
con = read("uncertainty/conformal.csv")
strata = read("uncertainty/conformal_strata.csv")
sel = read("uncertainty/selective.csv")
ev = read("herg_external/eval_seeds.csv")
cal_sum = summary(cal.assign(_metric=cal.ece), ["split", "method"])
con_sum = summary(con.assign(_metric=con.coverage), ["split", "role", "level"])
sr = sel[sel.task == "regression"]
sel_sum = summary(sr.assign(_metric=sr.value), ["split", "coverage"])
fig = plt.figure(figsize=(7.2, 7.15))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.04, .78], left=.12, right=.97,
                      top=.96, bottom=.075, wspace=.30, hspace=.55)
ax = fig.add_subplot(gs[0, 0])
methods = ["raw", "platt", "isotonic"]
mth_col = {"raw": "#7F7F7F", "platt": "#56B4E9", "isotonic": "#0072B2"}
mth_mark = {"raw": "o", "platt": "s", "isotonic": "D"}
x = np.arange(4)
for j, method in enumerate(methods):
    z = cal_sum[cal_sum.method == method].set_index("split").loc[SPLITS]
    xx = x + (j - 1) * .22
    ax.errorbar(xx, z["mean"], yerr=[z["mean"] - z["lo"], z["hi"] - z["mean"]],
                fmt=mth_mark[method], ms=4, lw=.75, capsize=1.8, color=mth_col[method],
                markeredgecolor="white", markeredgewidth=.45, label=method.capitalize())
for i, split in enumerate(SPLITS):
    p = paired_table(cal.assign(_metric=cal.ece), ["endpoint", "model"], {"method": "raw", "split": split}, {"method": "isotonic", "split": split})
    m, lo, hi, n = ci(p.delta.to_numpy())
    if star(lo, hi):
        ymax = cal_sum[cal_sum.split == split]["hi"].max()
        ax.text(i + .22, ymax + .006, "*", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x, [SLAB[s] for s in SPLITS], rotation=18, ha="right")
ax.set_ylabel("Expected calibration error")
ax.set_ylim(0, .13)
ax.legend(frameon=False, ncol=3, loc="upper left")
panel(ax, "A", "Post-hoc classification calibration")
clean(ax, "y")

ax = fig.add_subplot(gs[0, 1])
conditions = [("random", "test", "Random", COL["random"], "o"),
              ("scaffold", "test", "Scaffold", COL["scaffold"], "s"),
              ("time", "test", "Temporal", COL["time"], "^"),
              ("np_coldstart", "test", "NP cold start: NP", COL["np_coldstart"], "D"),
              ("np_coldstart", "test_id", "NP cold start: in-domain", "#0072B2", "o")]
for split, role, lab, color, marker in conditions:
    z = con_sum[(con_sum.split == split) & (con_sum.role == role)].sort_values("level")
    levels = z.level.to_numpy()
    means = z["mean"].to_numpy(); lows = z.lo.to_numpy(); highs = z.hi.to_numpy()
    ax.fill_between(levels, lows, highs, color=color, alpha=.10, linewidth=0)
    ax.plot(levels, means, marker=marker, ms=3.4, lw=1.05, color=color, label=lab)
ax.plot([.28, .94], [.28, .94], ls="--", color=MUTED, lw=.85, label="Nominal")
ax.axhline(.9, color="#AAAAAA", lw=.55, ls=":")
ax.text(.30, .905, "90%", fontsize=5.6, color=MUTED)
ax.set_xlabel("Nominal interval coverage")
ax.set_ylabel("Empirical coverage")
ax.set_xlim(.28, .94); ax.set_ylim(.28, .94)
ax.legend(frameon=False, loc="lower right", fontsize=5.1)
panel(ax, "B", "Conformal coverage under distribution shift")
clean(ax, "both")

ax = fig.add_subplot(gs[1, 0])
st = strata[(strata.split == "np_coldstart") & (strata.role == "test") & strata.stratum.isin(["sim_q1", "sim_q2", "sim_q3", "sim_q4"])]
heat = np.array([[st[(st.endpoint == ep) & (st.stratum == f"sim_q{q}")].coverage.mean() for q in range(1, 5)] for ep in REG])
im = heatmap(ax, heat, [ELAB[e] for e in REG], ["Q1\nleast", "Q2", "Q3", "Q4\nmost"], SEQ, Normalize(vmin=.5, vmax=1.0))
ax.tick_params(axis="x", rotation=0)
for label in ax.get_xticklabels():
    label.set_ha("center")
ax.set_xlabel("Nearest-neighbour similarity quartile")
pos = ax.get_position()
cax = fig.add_axes([pos.x1 + .006, pos.y0, .010, pos.height])
vector_colorbar(cax, im, np.arange(.5, 1.01, .1), "Coverage")
cax.set_ylabel("")
cax.set_title("Coverage", fontsize=5.8, pad=3)
panel(ax, "C", "90% coverage by similarity stratum")

ax = fig.add_subplot(gs[1, 1])
for split in SPLITS:
    z = sel_sum[sel_sum.split == split].sort_values("coverage")
    levels = z.coverage.to_numpy(); means = z["mean"].to_numpy(); lows = z.lo.to_numpy(); highs = z.hi.to_numpy()
    ax.fill_between(levels, lows, highs, color=COL[split], alpha=.10, linewidth=0)
    ax.plot(levels, means, marker=MARK[split], ms=2.8, lw=1.05, color=COL[split], label=SLAB[split])
    ax.scatter([.1, 1.0], [means[0], means[-1]], s=17, marker=MARK[split], color=COL[split],
               edgecolor="white", linewidth=.4, zorder=4)
    p = paired_table(sr[sr.split == split].assign(_metric=sr[sr.split == split].value), ["endpoint", "model"], {"coverage": 1.0}, {"coverage": .1})
    m, lo, hi, n = ci(p.delta.to_numpy())
    if star(lo, hi):
        ax.text(.1, lows[0] - .012, "*", color=COL[split], fontsize=8, ha="center", va="top", fontweight="bold")
ax.set_xlabel("Retained fraction (most in-domain first)")
ax.set_ylabel("MAE of retained subset")
ax.legend(frameon=False, loc="upper right")
panel(ax, "D", "Selective prediction")
clean(ax, "both")

ax = fig.add_subplot(gs[2, :])
pos = ax.get_position()
ax.set_position([.27, pos.y0, .70, pos.height])
order = ["external_NP", "combined_NP", "chembl_NP", "chembl_in_domain_control"]
labels = ["External NP (not in ChEMBL)", "Combined NP", "ChEMBL NP", "In-domain control"]
colors = [COL["np_coldstart"], "#56B4E9", COL["time"], COL["random"]]
y = np.arange(len(order))
ext_rows = []
for i, key in enumerate(order):
    z = ev[ev.test_set == key]
    m, lo, hi, nseed = ci(z.auroc.to_numpy())
    n = int(z.n.iloc[0])
    ext_rows.append({"test_set": key, "mean": m, "lo": lo, "hi": hi, "n_seeds": nseed, "n_molecules": n})
    ax.errorbar(m, i, xerr=[[m-lo], [hi-m]], fmt="D" if key == "external_NP" else "o",
                ms=4.6, lw=.85, capsize=2.2, color=colors[i], markeredgecolor="white", markeredgewidth=.5)
    ax.text(.917, i, f"{m:.3f}   n={n:,}", va="center", ha="right", fontsize=6, color=colors[i])
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xlim(.70, .925)
ax.set_xticks([.70, .75, .80, .85, .90])
ax.set_xlabel("AUROC (mean and Student-t 95% CI over 3 seeds)")
panel(ax, "E", "Zero-shot hERG transfer to external natural products")
clean(ax, "x")
fig.text(.5, .018, "Shaded bands and error bars: Student-t 95% CI over the recorded endpoint/seed units.  * Paired CI excludes 0; no multiplicity adjustment. Heatmap cells are means over seeds.",
         ha="center", fontsize=5.7)
cal_sum.to_csv(OUT / "Figure_5_calibration.csv", index=False)
con_sum.to_csv(OUT / "Figure_5_conformal.csv", index=False)
st.to_csv(OUT / "Figure_5_similarity_strata.csv", index=False)
sel_sum.to_csv(OUT / "Figure_5_selective.csv", index=False)
pd.DataFrame(ext_rows).to_csv(OUT / "Figure_5_external_herg.csv", index=False)
save(fig, "Figure_5_uncertainty_and_external", "uncertainty/calib.csv; uncertainty/conformal.csv; uncertainty/conformal_strata.csv; uncertainty/selective.csv; herg_external/eval_seeds.csv",
     "advanced.dot_ci; advanced.cluster_heatmap (fixed biological order); empirical.prediction_ci (CI-band styling)")

# ---------------------------------------------------------------- Captions and provenance
pd.DataFrame(manifest).to_csv(OUT / "figure_manifest.csv", index=False)
legends = """# JMC main figures — vivid redesign (v2)

All figure text is in English. Regression panels report Spearman's rho and classification panels report AUROC, as indicated by the shared axis labels. Error bars and shaded bands are two-sided Student-t 95% confidence intervals. An asterisk denotes a prespecified paired difference whose 95% CI excludes zero; these CIs are not multiplicity-adjusted P values. The cross-endpoint rows marked with a dagger are descriptive arithmetic averages, not meta-analytic pooled effects. Vdss remains exploratory because of its small, NP-dominated dataset.

## Figure 1. Data landscape and partition construction.
(A) Numbers of curated non-NP and NP molecules for each ADMET endpoint; total counts are printed at the bar ends. (B) NP counts and percentages; the dashed Vdss bar marks the exploratory endpoint. (C) Train, validation, test, and in-domain-test composition for solubility at seed 42 under random, scaffold, temporal, and NP-cold-start partitions. NP cold start separates the complete external NP test pool from the non-NP in-domain control.

## Figure 2. Predictive performance degrades under leakage-aware partitions.
(A) LightGBM with ECFP4 across eight endpoints and four partitions. Points and intervals summarize five seeds; the dagger row is a descriptive average of the eight endpoint means. (B) Within-endpoint, seed-matched differences relative to random partitioning for scaffold, temporal, and NP-cold-start evaluation. Bars show mean paired differences and error bars show 95% CIs (five pairs per endpoint/partition). Negative values indicate degradation. Asterisks mark CIs that exclude zero.

## Figure 3. Molecular representations and model comparisons under distribution shift.
(A,B) Endpoint-by-representation matrices for random and NP-cold-start evaluation. Each cell is the mean over three seeds; black frames identify the best representation within an endpoint. (C) Seed-matched gains of RDKit descriptors plus ECFP4 over ECFP4 alone, with three pairs per endpoint and partition. Numeric deltas and significance markers are shown at the right. (D) NP-cold-start mean differences of D-MPNN, ChemBERTa, Tanimoto kNN, and ECFP4 LightGBM relative to RDKit-plus-ECFP4 LightGBM. Blue indicates better performance and red worse performance than the reference. Asterisks use the corresponding three-seed paired 95% CI. `NA` marks the unavailable D-MPNN result for exploratory Vdss; no value was imputed. Capacity-controlled decomposition and the full random-partition model comparison are reserved for the Supporting Information.

## Figure 4. Near-neighbour coverage shapes NP-cold-start performance.
(A) Percentages of training molecules removed by the prespecified high-similarity filter under random and NP-cold-start partitioning. These are deterministic counts and therefore have no seed CI. (B) Filtered-minus-full performance differences for the concatenated representation, using three matched seeds per endpoint. (C) Dumbbell display of the NP-minus-in-domain performance gap before and after filtering; points and intervals summarize three seeds, and the arrow shows the direction of change. Asterisks in B and C denote paired filtered-minus-full 95% CIs that exclude zero. The equal-training-size control is reserved for the Supporting Information.

## Figure 5. Uncertainty quantification and external hERG validation.
(A) Expected calibration error before and after Platt or isotonic calibration, shown as means and 95% CIs over the recorded endpoint/seed units for each partition. A reliability curve was not reconstructed because the frozen table contains summary calibration metrics rather than probability-bin observations. (B) Nominal versus empirical conformal coverage; shaded bands are 95% CIs and the diagonal denotes exact nominal coverage. (C) Mean 90% conformal coverage across nearest-neighbour-similarity quartiles in NP cold start (Q1, least similar; Q4, most similar). (D) Selective-prediction MAE as the most in-domain samples are retained; lines show means and shaded bands show 95% CIs. The 10% and 100% retained fractions are highlighted, and asterisks denote paired 10%-versus-100% CIs that exclude zero. (E) Zero-shot hERG AUROC for external NP absent from ChEMBL, combined NP, ChEMBL NP, and the in-domain control. Points show three-seed means, bars show 95% CIs, and molecule counts are printed at the right. External-similarity bins are reserved for the Supporting Information because the highest-similarity bins contain few molecules and have wide intervals.

## Source and reproducibility
Generated by `code/scripts/43_redraw_jmc_figures_vivid.py` from the frozen CSV files listed in `figure_manifest.csv`. Long-format plotting tables are supplied beside each figure. PNG and RGB TIFF files were rendered at 600 dpi at the exact designed page width; TIFF uses LZW compression. PDF files retain vector text and line art. Vivid recipe identifiers are recorded in the manifest; all demonstration arrays and simulated significance values in those recipes were discarded.
"""
(OUT / "jmc_figure_legends_v2.md").write_text(legends, encoding="utf-8")
print(pd.DataFrame(manifest).to_string(index=False))
print(f"Saved {len(manifest)} redesigned figures to {OUT}")
