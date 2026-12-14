"""Patch the SI builder: row-wise CI cells, classification-only tuning table,
and an equal-n comparison that uses the full-training arm from the ablation."""

from __future__ import annotations

import re
from pathlib import Path

P = Path(r"F:\trae_project\制药bench项目\code\scripts\47_build_supporting_information.py")
t = P.read_text(encoding="utf-8")

S5 = '''def s5() -> str:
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
        "## S5 Capacity control and D-MPNN configuration sweep\\n\\n"
        "A is the default ECFP4 configuration used throughout, B gives ECFP4 the hyperparameter "
        "budget used for the descriptors (feature fraction 0.8, 63 leaves), and C is the "
        "descriptor-plus-ECFP4 concatenation. 'Representation share' is (C-B)/(C-A).\\n\\n"
        "**Table S5a.** Capacity-controlled decomposition.\\n\\n"
        + md_table(table, list(table.columns))
        + "\\n\\n*Source:* `hparam_control_summary.csv`.\\n\\n"
        "**Table S5b.** D-MPNN sensitivity sweep (hERG, classification; six configurations).\\n\\n"
        + md_table(tune_tbl, list(tune_tbl.columns))
        + "\\n\\n*Source:* `results/dmpnn/tune.csv`. Regression cells are omitted because MAE is not "
        "comparable across configurations; the classification sweep moves AUROC by 0.019 and does "
        "not close the gap to the concatenated baseline. The claim in the main text is a bounded "
        "tuning budget, not an exhaustive search.\\n\\n"
    )


'''

S6 = '''def s6() -> str:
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
        "## S6 Equal-training-size control\\n\\n"
        "The control subsamples training to 5,000 molecules and re-evaluates both the NP pool and "
        "the non-NP in-domain test set. The full-training arm is the concatenated representation "
        "under NP cold start.\\n\\n"
        "**Table S6.** NP cold start with matched training size.\\n\\n"
        + md_table(table, list(table.columns))
        + "\\n\\n*Source:* `ablation/equal_n.csv` (matched arm) and `pilot/repr_ablation.csv` "
        "(full arm, `desc+ecfp4`, three seeds). Gaps are NP test minus in-domain test; they survive "
        "size matching at every endpoint.\\n\\n"
    )


'''

S7 = '''def s7() -> str:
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
        "## S7 Near-duplicate filtering and the overlap audit\\n\\n"
        "Training molecules with Tanimoto >= 0.7 (ECFP4) to any test molecule were removed and the "
        "model retrained with three matched seeds.\\n\\n"
        "**Table S7a.** Training data removed.\\n\\n"
        + md_table(cnt, list(cnt.columns))
        + "\\n\\n**Table S7b.** Filtered-minus-full performance change.\\n\\n"
        + md_table(costt, list(costt.columns))
        + "\\n\\n**Table S7c.** NP-minus-in-domain gap before and after filtering.\\n\\n"
        + md_table(gt, list(gt.columns))
        + "\\n\\n**Table S7d.** Cross-set scaffold audit under NP cold start.\\n\\n"
        + md_table(ovt, list(ovt.columns))
        + "\\n\\n*Source:* `Figure_4_filter_counts.csv`, `Figure_4_filter_cost.csv`, "
        "`Figure_4_np_gap.csv`, `ablation/overlap.csv`. Molecular identity overlap is zero in every "
        "endpoint and partition. The audit was recomputed from the splits "
        "(`code/scripts/45_overlap_audit_fix.py`); the earlier file, which reported a constant "
        "scaffold overlap of four and a share of 1.0, is retained as `overlap_broken.csv`.\\n\\n"
    )


'''

S8 = '''def s8() -> str:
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
        "## S8 Calibration and conformal prediction, full tables\\n\\n"
        "**Table S8a.** Expected calibration error before and after post-hoc calibration.\\n\\n"
        + md_table(ct, list(ct.columns))
        + "\\n\\n**Table S8b.** Empirical coverage at nominal 80% and 90%.\\n\\n"
        + md_table(cft, list(cft.columns))
        + "\\n\\n**Table S8c.** Mean 90% conformal interval width, NP versus in-domain test set.\\n\\n"
        + md_table(wt, list(wt.columns))
        + "\\n\\n*Source:* `Figure_5_calibration.csv`, `Figure_5_conformal.csv`, "
        "`uncertainty/conformal_width_summary.csv`. Width is identical in both test sets at every "
        "endpoint because it is computed from validation residuals alone. Widths are in label units "
        "for the regression endpoints; classification endpoints are not conformalised and therefore "
        "carry coverage but no width.\\n\\n"
    )


'''

S9 = '''def s9() -> str:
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
        "## S9 Similarity strata and selective prediction\\n\\n"
        "**Table S9a.** Mean 90% conformal coverage by nearest-neighbour-similarity quartile "
        "(NP cold start, Q1 least similar).\\n\\n"
        + md_table(stt, list(stt.columns))
        + "\\n\\n**Table S9b.** Selective-prediction MAE at 10% and 100% retained.\\n\\n"
        + md_table(selt, list(selt.columns))
        + "\\n\\n*Source:* `Figure_5_similarity_strata.csv`, `Figure_5_selective.csv`. The full "
        "risk-coverage curve uses 10% increments and is released with the plotting data.\\n\\n"
    )


'''


def swap(text: str, name: str, new: str) -> str:
    pat = re.compile(r"def %s\(\) -> str:\n.*?\n\n\n" % name, re.S)
    if not pat.search(text):
        raise SystemExit(f"function {name} not found")
    return pat.sub(lambda m: new, text, count=1)


for name, body in [("s5", S5), ("s6", S6), ("s7", S7), ("s8", S8), ("s9", S9)]:
    t = swap(t, name, body)

P.write_text(t, encoding="utf-8")
print("patched")
