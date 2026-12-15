"""Build the Supporting Information draft from the frozen result tables.

Every table is read from results/ and written verbatim (mean and 95% CI); nothing
is typed in by hand. Output: docs/supporting_information.md.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
FIG = RES / "submission" / "main_figures_v2"
OUT = ROOT / "docs" / "supporting_information.md"

EPS_ORDER = [
    "solubility",
    "logd",
    "ppb",
    "t12_micro",
    "vdss",
    "herg",
    "cyp3a4",
    "cyp2d6",
]
EP_LABEL = {
    "solubility": "Solubility",
    "logd": "logD",
    "ppb": "Plasma protein binding",
    "t12_micro": "Microsomal t1/2",
    "vdss": "Vdss (exploratory)",
    "herg": "hERG",
    "cyp3a4": "CYP3A4",
    "cyp2d6": "CYP2D6",
}
SPLIT_LABEL = {"random": "Random", "scaffold": "Scaffold", "time": "Temporal", "np_coldstart": "NP cold start"}


def read(rel: str) -> pd.DataFrame:
    return pd.read_csv(RES / rel)


def f3(x) -> str:
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.3f}"
    except (TypeError, ValueError):
        return str(x)


def ci_cell(mean, lo, hi) -> str:
    return f"{f3(mean)} ({f3(lo)} to {f3(hi)})"


def md_table(df: pd.DataFrame, headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- S1
def s1() -> str:
    d = read("submission/main_figures_v2/Figure_1_plot_data.csv")
    d["endpoint"] = d["endpoint"].map(EP_LABEL).reindex(d["endpoint"].map(EP_LABEL).index)
    d = d.set_index("endpoint").loc[[EP_LABEL[e] for e in EPS_ORDER if EP_LABEL[e] in d["endpoint"].values]].reset_index()
    table = pd.DataFrame(
        {
            "Endpoint": d["endpoint"],
            "Molecules with labels": d["n"].map(lambda x: f"{int(x):,}"),
            "NP molecules": d["n_np"].map(lambda x: f"{int(x):,}"),
            "NP share (%)": d["np_frac"].map(lambda x: f"{float(x):.1f}"),
            "Role": ["primary"] * 4 + ["exploratory"] + ["primary"] * 3,
        }
    )
    return (
        "## S1 Endpoint extraction, curation and natural-product annotation\n\n"
        "Endpoints were retained when at least 300 NP-annotated molecules carried a usable label "
        "after parent-structure standardisation and InChIKey-level deduplication. CYP2C9 (222 NP "
        "molecules) and Caco-2 (25) were excluded rather than reported with unstable estimates.\n\n"
        "**Table S1.** Endpoint inventory.\n\n"
        + md_table(table, list(table.columns))
        + "\n\n*Source:* `Figure_1_plot_data.csv`. NP annotation uses the any-level match against the "
        "unified COCONUT/LOTUS/NPAtlas index (765,335 unique InChIKeys).\n\n"
        "Curation that changed results: 1,226 hERG molecules (7.7% of that endpoint) lacked a parent "
        "SMILES and had entered training as all-zero fingerprints; removing them raised "
        "scaffold-partition AUROC by 0.034. The three annotation levels (strict InChIKey, connectivity "
        "block, any-level) differ by less than 0.01 AUROC on the NP test pool, and the any-level "
        "definition is used throughout so that the pool can only be varied upwards.\n\n"
    )


# ---------------------------------------------------------------- S2
def s2() -> str:
    d = read("pilot/scaffold_split_before_after.csv")
    table = pd.DataFrame(
        {
            "Endpoint": d["endpoint"].map(EP_LABEL),
            "Random scaffold assignment (mean)": d["before_mean"].map(f3),
            "SD (random assignment)": d["before_sd"].map(f3),
            "Greedy allocation (mean)": d["after_mean"].map(f3),
            "SD (greedy)": d["after_sd"].map(f3),
            "Δ": d["delta"].map(lambda x: f"{float(x):+.3f}"),
        }
    )
    return (
        "## S2 Scaffold allocation: the source of the historical drift\n\n"
        "Assigning whole Bemis–Murcko scaffold groups at random is the standard recipe, but when a "
        "handful of scaffolds carry thousands of molecules the realised test fraction follows the "
        "seed: the solubility test set ranged from 4,777 to 27,676 molecules (10.1–58.8% of the "
        "endpoint) across five seeds. The greedy allocation used here fixes the molecule-level "
        "targets at 60/15/10/15 and places each scaffold group in the role furthest below its "
        "target, which fixes the solubility test set at 7,061 molecules and reduces cross-seed SD "
        "to 0.003–0.014.\n\n"
        "**Table S2.** Scaffold-partition performance before and after the allocation change.\n\n"
        + md_table(table, list(table.columns))
        + "\n\n*Source:* `scaffold_split_before_after.csv`. The Δ column is 'greedy minus random' on "
        "the same endpoints and seeds.\n\n"
    )


# ---------------------------------------------------------------- S3
def s3() -> str:
    d = read("submission/main_figures_v2/Figure_2_performance.csv")
    rows = []
    for ep in EPS_ORDER:
        z = d[d.endpoint == ep].set_index("split")
        rows.append(
            {
                "Endpoint": EP_LABEL[ep],
                **{SPLIT_LABEL[s]: ci_cell(z.loc[s, "mean"], z.loc[s, "lo"], z.loc[s, "hi"]) for s in SPLIT_LABEL if s in z.index},
            }
        )
    table = pd.DataFrame(rows)
    summ = read("submission/main_figures_v2/Figure_2_endpoint_summary.csv").set_index("split")
    summary_line = "; ".join(
        f"{SPLIT_LABEL[s]} {f3(summ.loc[s,'mean'])}" for s in ["random", "scaffold", "time", "np_coldstart"] if s in summ.index
    )
    return (
        "## S3 Endpoint × partition performance\n\n"
        "Mean and two-sided Student-t 95% CI over five seeds for the ECFP4 + LightGBM baseline. "
        "Metric is Spearman rho for regression endpoints and AUROC for classification endpoints. "
        "The cross-endpoint averages are " + summary_line + ".\n\n"
        "**Table S3.** Performance by endpoint and partition.\n\n"
        + md_table(table, list(table.columns))
        + "\n\n*Source:* `Figure_2_performance.csv`, `Figure_2_endpoint_summary.csv`. Cross-endpoint "
        "values are arithmetic means of endpoint means, not pooled estimates.\n\n"
    )


# ---------------------------------------------------------------- S4
def s4() -> str:
    d = read("submission/main_figures_v2/Figure_3_representation_summary.csv")
    blocks = []
    for split in ["random", "np_coldstart"]:
        z = d[d.split == split].pivot_table(index="endpoint", columns="repr", values="mean")
        z = z.reindex([e for e in EPS_ORDER if e in z.index])
        tbl = pd.DataFrame({"Endpoint": [EP_LABEL[e] for e in z.index]})
        for c in ["ecfp4", "ecfp6", "maccs", "desc", "desc+ecfp4"]:
            if c in z.columns:
                tbl[c] = z[c].map(f3)
        blocks.append(
            f"**Table S4{'a' if split=='random' else 'b'}.** {SPLIT_LABEL[split]} partition.\n\n"
            + md_table(tbl, list(tbl.columns))
            + "\n"
        )
    pairs = read("submission/main_figures_v2/Figure_3_representation_pairs.csv")
    p = pairs[(pairs.role == "test") & (pairs.split.isin(["random", "np_coldstart"]))]
    pt = p.pivot_table(index="endpoint", columns="split", values="mean")
    pt = pt.reindex([e for e in EPS_ORDER if e in pt.index])
    delta_tbl = pd.DataFrame(
        {
            "Endpoint": [EP_LABEL[e] for e in pt.index],
            "Random": pt["random"].map(lambda x: f"{float(x):+.3f}"),
            "NP cold start": pt["np_coldstart"].map(lambda x: f"{float(x):+.3f}"),
        }
    )
    return (
        "## S4 Representation ablation, all endpoints and seeds\n\n"
        "Five representations under an identical LightGBM budget, three seeds per cell. Values are "
        "means over seeds; the full per-seed table is in the plotting data.\n\n"
        + blocks[0]
        + "\n" + blocks[1]
        + "\n**Table S4c.** Seed-matched gain of descriptors + ECFP4 over ECFP4 alone.\n\n"
        + md_table(delta_tbl, list(delta_tbl.columns))
        + "\n\n*Source:* `Figure_3_representation_summary.csv`, `Figure_3_representation_pairs.csv`. "
        "Vdss remains exploratory.\n\n"
    )


# ---------------------------------------------------------------- S5
def s5() -> str:
    d = read("pilot/hparam_control_summary.csv")
    d = d[d.split.isin(["random", "np_coldstart"])].copy()
    rows = []
    for _, r in d.iterrows():
        rows.append(
            {
                "Split": SPLIT_LABEL[r["split"]],
                "Endpoint": EP_LABEL[r["endpoint"]],
                "A: ECFP4 default": f3(r["A_ecfp4_default"]),
                "B: ECFP4 strong HP": f3(r["B_ecfp4_strong_hp"]),
                "C: concat": f3(r["C_concat"]),
                "B-A": f"{float(r['B_minus_A']):+.3f}",
                "C-A": f"{float(r['C_minus_A']):+.3f}",
                "Representation share": f"{float(r['share_from_representation'])*100:.0f}%",
            }
        )
    table = pd.DataFrame(rows)
    tune = read("dmpnn/tune.csv")
    tune = tune[tune.task == "classification"]
    tt = tune.groupby(["lr", "hidden", "depth"])["metric"].agg(["mean", "count"]).reset_index().sort_values("mean", ascending=False)
    tune_tbl = pd.DataFrame(
        {
            "Learning rate": tt["lr"],
            "Hidden": tt["hidden"],
            "Depth": tt["depth"],
            "Mean AUROC": tt["mean"].map(f3),
            "Cells": tt["count"],
        }
    )
    return (
        "## S5 Capacity control and D-MPNN configuration sweep\n\n"
        "A is the default ECFP4 configuration used throughout, B gives ECFP4 the hyperparameter "
        "budget used for the descriptors (feature fraction 0.8, 63 leaves), and C is the "
        "descriptor-plus-ECFP4 concatenation. 'Representation share' is (C-B)/(C-A).\n\n"
        "**Table S5a.** Capacity-controlled decomposition.\n\n"
        + md_table(table, list(table.columns))
        + "\n\n*Source:* `hparam_control_summary.csv`.\n\n"
        "**Table S5b.** D-MPNN sensitivity sweep (hERG, classification; six configurations).\n\n"
        + md_table(tune_tbl, list(tune_tbl.columns))
        + "\n\n*Source:* `results/dmpnn/tune.csv`. Regression cells are omitted because MAE is not "
        "comparable across configurations; the classification sweep moves AUROC by 0.019 and does "
        "not close the gap to the concatenated baseline. The claim in the main text is a bounded "
        "tuning budget, not an exhaustive search.\n\n"
    )


# ---------------------------------------------------------------- S6
def s6() -> str:
    e = read("ablation/equal_n.csv")
    full = read("pilot/repr_ablation.csv")
    full = full[(full.repr == "desc+ecfp4") & (full.split == "np_coldstart") & (full.role.isin(["test", "test_id"]))]
    rows = []
    for ep in EPS_ORDER:
        ze = e[e.endpoint == ep]
        zf = full[full.endpoint == ep]
        if ze.empty or zf.empty:
            continue
        metric = "auroc" if ze["auroc"].notna().any() else "spearman"
        me = ze.groupby("role")[metric].mean()
        mf = zf.groupby("role")[metric].mean()
        rows.append(
            {
                "Endpoint": EP_LABEL[ep],
                "Metric": "AUROC" if metric == "auroc" else "Spearman rho",
                "Full: NP test": f3(mf.get("test")),
                "Full: in-domain": f3(mf.get("test_id")),
                "Matched n: NP test": f3(me.get("test")),
                "Matched n: in-domain": f3(me.get("test_id")),
                "Gap, full": f3(mf.get("test") - mf.get("test_id")),
                "Gap, matched n": f3(me.get("test") - me.get("test_id")),
            }
        )
    table = pd.DataFrame(rows)
    return (
        "## S6 Equal-training-size control\n\n"
        "The control subsamples training to 5,000 molecules and re-evaluates both the NP pool and "
        "the non-NP in-domain test set. The full-training arm is the concatenated representation "
        "under NP cold start.\n\n"
        "**Table S6.** NP cold start with matched training size.\n\n"
        + md_table(table, list(table.columns))
        + "\n\n*Source:* `ablation/equal_n.csv` (matched arm) and `pilot/repr_ablation.csv` "
        "(full arm, `desc+ecfp4`, three seeds). Gaps are NP test minus in-domain test; they survive "
        "size matching at every endpoint.\n\n"
    )


# ---------------------------------------------------------------- S7
def s7() -> str:
    c = read("submission/main_figures_v2/Figure_4_filter_counts.csv")
    cost = read("submission/main_figures_v2/Figure_4_filter_cost.csv")
    gap = read("submission/main_figures_v2/Figure_4_np_gap.csv")
    over = read("ablation/overlap.csv")
    cnt = pd.DataFrame(
        {
            "Endpoint": c["endpoint"].map(EP_LABEL),
            "Split": c["split"].map(SPLIT_LABEL),
            "Removed (%)": c["drop_frac"].map(lambda x: f"{float(x)*100:.1f}"),
            "Kept": c["n_kept"].map(lambda x: f"{int(x):,}" if pd.notna(x) else "-"),
        }
    )
    crows = [
        {
            "Endpoint": EP_LABEL[r["endpoint"]],
            "Split": SPLIT_LABEL[r["split"]],
            "Delta metric": ci_cell(r["mean"], r["lo"], r["hi"]),
        }
        for _, r in cost.iterrows()
    ]
    costt = pd.DataFrame(crows)
    grows = [
        {
            "Endpoint": EP_LABEL[r["endpoint"]],
            "Arm": {"full": "Full training set", "filtered": "After near-duplicate removal"}[r["arm"]],
            "NP minus in-domain": ci_cell(r["mean"], r["lo"], r["hi"]),
        }
        for _, r in gap[gap.arm.isin(["full", "filtered"])].iterrows()
    ]
    gt = pd.DataFrame(grows)
    ov = over[over.split == "np_coldstart"].copy()
    ovt = pd.DataFrame(
        {
            "Endpoint": ov["endpoint"].map(EP_LABEL),
            "NP test molecules": ov["n_test_np"].map(lambda x: f"{int(x):,}"),
            "Distinct NP test scaffolds": ov["n_test_scaffolds"],
            "Also in training": ov["n_overlap_scaffolds"],
            "Molecule-weighted share": ov["test_scaffold_in_train_frac"].map(lambda x: f"{float(x)*100:.0f}%"),
            "Distinct-scaffold share": ov["distinct_scaffold_frac"].map(lambda x: f"{float(x)*100:.0f}%"),
        }
    )
    return (
        "## S7 Near-duplicate filtering and the overlap audit\n\n"
        "Training molecules with Tanimoto >= 0.7 (ECFP4) to any test molecule were removed and the "
        "model retrained with three matched seeds.\n\n"
        "**Table S7a.** Training data removed.\n\n"
        + md_table(cnt, list(cnt.columns))
        + "\n\n**Table S7b.** Filtered-minus-full performance change.\n\n"
        + md_table(costt, list(costt.columns))
        + "\n\n**Table S7c.** NP-minus-in-domain gap before and after filtering.\n\n"
        + md_table(gt, list(gt.columns))
        + "\n\n**Table S7d.** Cross-set scaffold audit under NP cold start.\n\n"
        + md_table(ovt, list(ovt.columns))
        + "\n\n*Source:* `Figure_4_filter_counts.csv`, `Figure_4_filter_cost.csv`, "
        "`Figure_4_np_gap.csv`, `ablation/overlap.csv`. Molecular identity overlap is zero in every "
        "endpoint and partition. The audit was recomputed from the splits "
        "(`code/scripts/45_overlap_audit_fix.py`); the earlier file, which reported a constant "
        "scaffold overlap of four and a share of 1.0, is retained as `overlap_broken.csv`.\n\n"
    )


# ---------------------------------------------------------------- S8
def s8() -> str:
    cal = read("submission/main_figures_v2/Figure_5_calibration.csv")
    conf = read("submission/main_figures_v2/Figure_5_conformal.csv")
    width = read("uncertainty/conformal_width_summary.csv")
    ct = pd.DataFrame(
        [
            {"Split": SPLIT_LABEL[r["split"]], "Method": r["method"], "ECE": ci_cell(r["mean"], r["lo"], r["hi"])}
            for _, r in cal.iterrows()
        ]
    )
    cf = conf[conf.level.isin([0.8, 0.9])]
    cft = pd.DataFrame(
        [
            {
                "Split": SPLIT_LABEL[r["split"]],
                "Role": r["role"],
                "Nominal": f"{float(r['level'])*100:.0f}%",
                "Empirical": ci_cell(r["mean"], r["lo"], r["hi"]),
            }
            for _, r in cf.iterrows()
        ]
    )
    wt = pd.DataFrame(
        [
            {
                "Endpoint": EP_LABEL[r["endpoint"]],
                "Width, NP test": f3(r["test"]),
                "Width, in-domain": f3(r["test_id"]),
                "Difference": f"{float(r['diff']):+.4f}",
            }
            for _, r in width.iterrows()
        ]
    )
    return (
        "## S8 Calibration and conformal prediction, full tables\n\n"
        "**Table S8a.** Expected calibration error before and after post-hoc calibration.\n\n"
        + md_table(ct, list(ct.columns))
        + "\n\n**Table S8b.** Empirical coverage at nominal 80% and 90%.\n\n"
        + md_table(cft, list(cft.columns))
        + "\n\n**Table S8c.** Mean 90% conformal interval width, NP versus in-domain test set.\n\n"
        + md_table(wt, list(wt.columns))
        + "\n\n*Source:* `Figure_5_calibration.csv`, `Figure_5_conformal.csv`, "
        "`uncertainty/conformal_width_summary.csv`. Width is identical in both test sets at every "
        "endpoint because it is computed from validation residuals alone. Widths are in label units "
        "for the regression endpoints; classification endpoints are not conformalised and therefore "
        "carry coverage but no width.\n\n"
    )


# ---------------------------------------------------------------- S9
def s9() -> str:
    st = read("submission/main_figures_v2/Figure_5_similarity_strata.csv")
    z = st[(st.split == "np_coldstart") & (st.role == "test")]
    t = z.groupby(["endpoint", "stratum"])["coverage"].mean().unstack()
    t = t.reindex([e for e in EPS_ORDER if e in t.index])
    stt = pd.DataFrame({"Endpoint": [EP_LABEL[e] for e in t.index]})
    for q in ["sim_q1", "sim_q2", "sim_q3", "sim_q4"]:
        if q in t.columns:
            stt[q.replace("sim_q", "Q")] = t[q].map(f3)
    sel = read("submission/main_figures_v2/Figure_5_selective.csv")
    s = sel[sel.coverage.isin([0.1, 1.0])]
    selt = pd.DataFrame(
        [
            {
                "Split": SPLIT_LABEL[r["split"]],
                "Retained": f"{float(r['coverage'])*100:.0f}%",
                "MAE": ci_cell(r["mean"], r["lo"], r["hi"]),
            }
            for _, r in s.iterrows()
        ]
    )
    return (
        "## S9 Similarity strata and selective prediction\n\n"
        "**Table S9a.** Mean 90% conformal coverage by nearest-neighbour-similarity quartile "
        "(NP cold start, Q1 least similar).\n\n"
        + md_table(stt, list(stt.columns))
        + "\n\n**Table S9b.** Selective-prediction MAE at 10% and 100% retained.\n\n"
        + md_table(selt, list(selt.columns))
        + "\n\n*Source:* `Figure_5_similarity_strata.csv`, `Figure_5_selective.csv`. The full "
        "risk-coverage curve uses 10% increments and is released with the plotting data.\n\n"
    )


# ---------------------------------------------------------------- S10
def s10() -> str:
    ev = read("herg_external/eval_seeds.csv")
    ev["set"] = ev["test_set"].map(
        {
            "external_NP": "External NP (absent from ChEMBL)",
            "combined_NP": "Combined NP",
            "chembl_NP": "ChEMBL NP",
            "chembl_in_domain_control": "In-domain control",
        }
    )
    t = ev.pivot_table(index="set", columns="seed", values="auroc")
    t["mean"] = t.mean(axis=1)
    t = t.reset_index()
    evt = pd.DataFrame(
        {
            "Test set": t["set"],
            "n": ev.groupby("set")["n"].first().reindex(t["set"]).astype(int).map(lambda x: f"{x:,}"),
            "Seed 42": t[42].map(f3) if 42 in t.columns else "—",
            "Seed 1": t[1].map(f3) if 1 in t.columns else "—",
            "Seed 7": t[7].map(f3) if 7 in t.columns else "—",
            "Mean": t["mean"].map(f3),
        }
    )
    bins = read("herg_external/bins_seeds.csv")
    bt = bins.pivot_table(index="bin", columns="seed", values="auroc")
    bt["mean"] = bt.mean(axis=1)
    bt = bt.reset_index()
    btt = pd.DataFrame(
        {
            "Similarity bin": bt["bin"],
            "n": bins.groupby("bin")["n"].first().reindex(bt["bin"]).map(lambda x: f"{int(x):,}"),
            "AUROC (mean of three seeds)": bt["mean"].map(f3),
        }
    )
    return (
        "## S10 External hERG validation, per seed and by similarity\n\n"
        "Training used ChEMBL non-NP molecules only; the external set contains 583 natural products "
        "absent from ChEMBL (27.3% positive).\n\n"
        "**Table S10a.** Zero-shot AUROC by test set and seed.\n\n"
        + md_table(evt, list(evt.columns))
        + "\n\n**Table S10b.** External AUROC by maximum Tanimoto similarity to training.\n\n"
        + md_table(btt, list(btt.columns))
        + "\n\n*Source:* `herg_external/eval_seeds.csv`, `herg_external/bins_seeds.csv`. The ECFP4 arm "
        "(0.757 external, 0.067 NP-versus-control gap) is taken from `herg_external/auroc_ci.csv` and "
        "is not repeated row by row here.\n\n"
    )


# ---------------------------------------------------------------- S11/S12
def versions() -> str:
    code = (
        "import importlib\n"
        "mods=['rdkit','lightgbm','numpy','pandas','sklearn','torch','matplotlib']\n"
        "out=[]\n"
        "for m in mods:\n"
        "    try:\n"
        "        mod=importlib.import_module(m)\n"
        "        out.append(f'{m} {getattr(mod,\"__version__\",\"?\")}')\n"
        "    except Exception:\n"
        "        out.append(f'{m} not installed')\n"
        "import sys\n"
        "out.append('python '+sys.version.split()[0])\n"
        "print('; '.join(out))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    return r.stdout.strip()


def s11() -> str:
    v = versions()
    return (
        "## S11 Software, seeds and hardware\n\n"
        f"Environment as recorded for this release: {v}. "
        "LightGBM used feature fraction 0.8 and 63 leaves for the descriptor configurations, and the "
        "default budget otherwise (learning rate 0.05, 400 rounds with early stopping on the "
        "validation split). Chemprop 2.3 D-MPNN: hidden 300, depth 3, 40 epochs, early stopping with "
        "best-epoch restoration. ChemBERTa-77M-MTR: learning rate 1e-4, 10 epochs, maximum length "
        "128. Splits were generated with seeds 42, 1, 7, 2024 and 31337; representation and "
        "filtering comparisons used the first three. All experiments ran on a single workstation "
        "(Intel i7-14790F, 64 GB RAM, NVIDIA RTX 5080).\n\n"
    )


def s12() -> str:
    return (
        "## S12 Data and code availability, licence terms\n\n"
        "The release contains the split tables (molecule identifier, role, seed), per-molecule "
        "predictions for every model and partition, the plotting data behind Figures 1–5, and the "
        "scripts that regenerate each figure and table. ChEMBL data are redistributed under the "
        "CC-BY-SA terms of the source release, and the natural-product index is derived from "
        "COCONUT, LOTUS and NPAtlas under their respective licences. The external hERG evaluation is "
        "distributed as an InChIKey-plus-label table only, because the source licence does not permit "
        "redistribution of structures; users who need the full records should obtain them from the "
        "original provider.\n\n"
    )


def main() -> None:
    parts = [
        "# Supporting Information\n\n",
        "**Split-controlled ADMET benchmarking for natural products: representation dominates, "
        "capacity and near-duplicate coverage do not**\n\n",
        "All tables are generated from the frozen result files listed under each caption. Values are "
        "means with two-sided Student-t 95% confidence intervals over seeds; asterisks and P values "
        "are not used, and no multiplicity adjustment is applied. Vdss is exploratory throughout.\n\n",
        s1(), s2(), s3(), s4(), s5(), s6(), s7(), s8(), s9(), s10(), s11(), s12(),
    ]
    OUT.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.1f} kB)")


if __name__ == "__main__":
    main()
