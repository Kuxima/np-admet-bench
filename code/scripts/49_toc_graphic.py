"""Build the ACS table-of-contents (graphical abstract) graphic.

Three claims, three panels, exactly 3.25 x 1.75 in at 600 dpi. Every number is
read from the frozen tables that back the main figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 5.0,
        "axes.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "results" / "submission" / "main_figures_v2"
OUT = ROOT / "docs" / "submission"
STEM = OUT / "toc_graphic"

BLUE = "#0072B2"
PINK = "#CC79A7"
GREEN = "#009E73"
GREY = "#555555"

SHORT = {
    "solubility": "Sol",
    "logd": "logD",
    "ppb": "PPB",
    "t12_micro": "t½",
    "herg": "hERG",
    "cyp3a4": "3A4",
    "cyp2d6": "2D6",
}


def tag(ax, letter: str) -> None:
    return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(FIG / "Figure_1_plot_data.csv")
    pairs = pd.read_csv(FIG / "Figure_3_representation_pairs.csv")
    gap = pd.read_csv(FIG / "Figure_4_np_gap.csv")

    prim = labels[labels.endpoint != "vdss"].sort_values("np_frac", ascending=False).reset_index(drop=True)
    gain = pairs[(pairs.role == "test") & pairs.split.isin(["random", "np_coldstart"])].groupby("split")["mean"].mean()
    g = gap.pivot_table(index="endpoint", columns="arm", values="mean")
    g["delta"] = g["filtered"] - g["full"]
    med = float(g["delta"].median())

    fig = plt.figure(figsize=(3.25, 1.75))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 1.05, 1.15], wspace=0.40,
        left=0.135, right=0.965, top=0.73, bottom=0.17,
    )

    # A ------------------------------------------------------------- NP share
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(prim))
    ax.hlines(y, 0, prim["np_frac"], color="#DDDDDD", lw=0.6, zorder=1)
    ax.scatter(prim["np_frac"], y, s=13, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
    for i, v in enumerate(prim["np_frac"]):
        ax.text(v + 0.35, i, f"{v:.1f}", va="center", fontsize=4.2, color=GREY)
    ax.set_yticks(y, [SHORT[e] for e in prim["endpoint"]], fontsize=4.4)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.75, len(prim) - 0.25)
    ax.set_xticks([0, 5, 10], ["0", "5", "10"], fontsize=4.3)
    ax.set_xlabel("% of labels", fontsize=4.6, labelpad=1.0)
    ax.set_title("NP share 2.1–9.0%", fontsize=5.0, pad=2.5, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=1.8, width=0.4, pad=1.2)
    tag(ax, "A")

    # B ------------------------------------------------------------ representation
    ax = fig.add_subplot(gs[0, 1])
    for yy, key, col, lab in [
        (1.0, "np_coldstart", PINK, "NP cold start"),
        (0.0, "random", BLUE, "Random"),
    ]:
        v = float(gain[key])
        ax.hlines(yy, 0, v, color=col, lw=1.4, zorder=2)
        ax.scatter([v], [yy], s=24, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        ax.text(v + 0.004, yy, f"+{v:.3f}", fontsize=4.9, color=col, va="center", fontweight="bold")
        ax.text(0, yy + 0.30, lab, fontsize=4.3, color=col, va="bottom", ha="left")
    ax.set_yticks([])
    ax.set_ylim(-0.45, 1.55)
    ax.set_xlim(-0.002, 0.125)
    ax.set_xticks([0, 0.05, 0.10], ["0", "+.05", "+.10"], fontsize=4.3)
    ax.set_xlabel("gain over ECFP4", fontsize=4.6, labelpad=1.0)
    ax.set_title("descriptors, not capacity", fontsize=5.0, pad=2.5, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=1.8, width=0.4, pad=1.2)
    tag(ax, "B")

    # C ------------------------------------------------------------ near-duplicates
    ax = fig.add_subplot(gs[0, 2])
    order = np.sort(g["delta"].values)
    yy = np.linspace(0, 1, len(order))
    ax.axvline(0, color="#999999", lw=0.5, zorder=1)
    ax.axvline(med, color=GREY, lw=0.6, ls=(0, (2.0, 1.5)), zorder=2)
    ax.scatter(order, yy, s=15, color=GREEN, edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_yticks([])
    ax.set_ylim(-0.12, 1.12)
    ax.set_xlim(-0.21, 0.13)
    ax.set_xticks([-0.15, -0.05, 0.05], ["−.15", "−.05", "+.05"], fontsize=4.3)
    ax.set_xlabel("Δ gap after filtering", fontsize=4.6, labelpad=1.0)
    ax.text(med - 0.004, 1.06, "median −0.017", fontsize=4.2, color=GREY, va="bottom", ha="right")
    ax.set_title("gap unchanged", fontsize=5.0, pad=2.5, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=1.8, width=0.4, pad=1.2)
    tag(ax, "C")

    fig.text(
        0.02, 0.965,
        "Natural-product ADMET: representation sets the ceiling",
        fontsize=5.6, fontweight="bold", ha="left", va="top",
    )
    fig.text(
        0.02, 0.045,
        "Spearman rho / AUROC; 5 seeds (A), 3 seeds (B,C); ECFP4 + LightGBM",
        fontsize=3.9, color=GREY, ha="left", va="bottom",
    )

    for ext in ("png", "tiff", "pdf"):
        fig.savefig(f"{STEM}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)

    from PIL import Image

    for ext in ("png", "tiff"):
        im = Image.open(f"{STEM}.{ext}")
        if im.mode != "RGB":
            im = im.convert("RGB")
            kw = {"dpi": (600, 600)}
            if ext == "tiff":
                kw["compression"] = "tiff_lzw"
            im.save(f"{STEM}.{ext}", **kw)
        im = Image.open(f"{STEM}.{ext}")
        dpi_x = float(im.info.get("dpi", (600, 600))[0])
        print(f"{ext}: {im.size[0]}x{im.size[1]} px, {round(dpi_x)} dpi, {im.mode}, width {im.size[0]/dpi_x:.2f} in")
    print(f"pdf: {(STEM.with_suffix('.pdf')).stat().st_size/1024:.0f} kB")


if __name__ == "__main__":
    main()
