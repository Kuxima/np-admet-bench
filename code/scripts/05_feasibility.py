"""Feasibility stage (Gate 1): per-endpoint size, quality and natural-product coverage.

For each endpoint this script reports
  * raw / valid / aggregated record and molecule counts,
  * unit-harmonisation retention and the reasons records were dropped,
  * description filters applied,
  * NP-strict / NP-multi / NP-any coverage after exact-structure matching,
  * class balance and publication-year coverage for classification endpoints.

Outputs
  results/feasibility/endpoint_feasibility.csv
  results/feasibility/endpoint_feasibility.md
  data/processed/{endpoint}.parquet  (analysis-ready, one row per molecule)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import endpoints as E  # noqa: E402

OUT = C.RESULTS / "feasibility"
OUT.mkdir(parents=True, exist_ok=True)

KEEP_COLS = [
    "activity_id", "molecule_chembl_id", "canonical_smiles", "standard_type",
    "standard_value", "standard_units", "standard_relation", "standard_text_value",
    "pchembl_value", "assay_chembl_id", "assay_description", "assay_type",
    "bao_endpoint", "target_chembl_id", "document_chembl_id", "document_year",
    "data_validity_comment", "potential_duplicate",
]


def load_activities(key: str) -> pd.DataFrame:
    ep = C.ENDPOINT_BY_KEY[key]
    stems = [ep.source_file or key] + list(ep.extra_files)
    frames = []
    for stem in stems:
        path = C.API_DIR / f"{stem}.jsonl"
        if not path.exists():
            continue
        rows = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                rows.append({c: r.get(c) for c in KEEP_COLS})
        frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["document_year"] = pd.to_numeric(df["document_year"], errors="coerce")
    if ep.std_types:
        df = df[df["standard_type"].isin(ep.std_types)]
    return df.reset_index(drop=True)


def np_annotate(df: pd.DataFrame, npidx: pd.DataFrame) -> pd.DataFrame:
    idx = npidx[["inchikey", "ik_conn", "n_sources", "sources", "any_curated", "any_bio_source", "names"]].copy()
    by_full = idx.set_index("inchikey")
    m = df.merge(by_full, left_on="ik_parent_full", right_index=True, how="left")
    missing = m["n_sources"].isna()
    if missing.any():
        by_conn = idx.drop_duplicates("ik_conn").set_index("ik_conn")
        fill = df.loc[missing.values, ["ik_parent_conn"]].merge(
            by_conn, left_on="ik_parent_conn", right_index=True, how="left"
        )
        for col in ["n_sources", "sources", "any_curated", "any_bio_source", "names"]:
            m.loc[missing.values, col] = fill[col].values
        m.loc[missing.values, "match_level"] = np.where(fill["n_sources"].notna(), "connectivity", "none")
    else:
        m["match_level"] = "exact"
    m["match_level"] = m["match_level"].fillna("exact")
    m["match_level"] = m["match_level"].where(m["n_sources"].notna(), "none")
    m["is_np_strict"] = m["any_bio_source"].fillna(False).astype(bool)
    m["is_np_multi"] = (pd.to_numeric(m["n_sources"], errors="coerce").fillna(0) >= 2)
    m["is_np_any"] = m["n_sources"].notna()
    return m


def main(keys: list[str] | None = None) -> int:
    keys = keys or [e.key for e in C.ENDPOINTS]
    mols = pd.read_parquet(C.PROCESSED / "molecules.parquet")
    npidx = pd.read_parquet(C.NP_INDEX)
    mw_map = dict(zip(mols["molecule_chembl_id"], mols["mw"]))

    summary = []
    lines = ["# Gate 1 feasibility report\n"]

    for key in keys:
        ep = C.ENDPOINT_BY_KEY[key]
        raw = load_activities(key)
        if raw.empty:
            print(f"[skip] {key}: no data")
            continue

        n_raw = len(raw)
        # --- QC filters -----------------------------------------------------
        df = raw.copy()
        df = df[df["standard_value"].notna() | df["standard_text_value"].notna()]
        n_with_value = len(df)
        df = df[df["potential_duplicate"].fillna(0).astype(float) == 0]
        n_nodup = len(df)

        desc = df["assay_description"].fillna("").str.lower()
        if ep.desc_any:
            mask = np.ones(len(df), dtype=bool)
            for kw in ep.desc_any:
                mask &= desc.str.contains(kw, regex=False)
            df = df[mask]
        for kw in ep.desc_none:
            df = df[~desc.loc[df.index].str.contains(kw, regex=False)]
        n_desc = len(df)

        # --- unit harmonisation --------------------------------------------
        df = E.harmonise(df, key, mw_map)
        n_tidy = int(df["tidy_value"].notna().sum())
        reasons = df.loc[df["tidy_value"].isna(), "tidy_reason"].value_counts().head(8).to_dict()

        agg = E.aggregate(df)
        if agg.empty:
            print(f"[skip] {key}: no tidy values")
            continue
        agg = agg.merge(mols[["molecule_chembl_id", "ik_full", "ik_parent_full", "ik_parent_conn",
                              "smiles_parent", "scaffold", "pref_name"]], on="molecule_chembl_id", how="left")
        agg = np_annotate(agg, npidx)

        if ep.task == "classification":
            cut = 5.0  # pIC50 > 5  <=>  IC50 < 10 uM
            agg["label"] = (agg["y"] > cut).astype(int)
            n_pos = int(agg["label"].sum())
            n_np_pos = int(agg.loc[agg["is_np_strict"], "label"].sum())
            balance = f"{n_pos}/{len(agg)} ({n_pos/len(agg):.1%})"
        else:
            n_pos, n_np_pos, balance = None, None, ""

        years = df["document_year"].dropna()
        es = {
            "endpoint": key,
            "name": ep.name,
            "task": ep.task,
            "priority": ep.priority,
            "n_raw": n_raw,
            "n_with_value": n_with_value,
            "n_after_dup": n_nodup,
            "n_after_desc": n_desc,
            "n_tidy_records": n_tidy,
            "n_molecules": len(agg),
            "n_mol_np_strict": int(agg["is_np_strict"].sum()),
            "n_mol_np_multi": int(agg["is_np_multi"].sum()),
            "n_mol_np_any": int(agg["is_np_any"].sum()),
            "pct_np_strict": round(100 * agg["is_np_strict"].mean(), 2),
            "n_conn_only": int((agg["match_level"] == "connectivity").sum()),
            "class_balance": balance,
            "n_np_label_pos": n_np_pos,
            "year_min": int(years.min()) if len(years) else None,
            "year_max": int(years.max()) if len(years) else None,
            "year_coverage": round(len(years) / max(n_raw, 1), 3),
            "y_median": round(float(agg["y"].median()), 3),
            "y_iqr": round(float(agg["y"].quantile(0.75) - agg["y"].quantile(0.25)), 3),
            "top_drop_reasons": "; ".join(f"{k}:{v}" for k, v in list(reasons.items())[:4]),
        }
        summary.append(es)

        keep = agg[["molecule_chembl_id", "smiles_parent", "ik_parent_full", "ik_parent_conn",
                    "scaffold", "pref_name", "y", "n_measure", "spread",
                    "is_np_strict", "is_np_multi", "is_np_any", "n_sources", "sources", "match_level"]]
        if ep.task == "classification":
            keep = keep.assign(label=agg["label"].values)
        keep.to_parquet(C.PROCESSED / f"{key}.parquet", index=False)

        lines.append(f"\n## {ep.name} (`{key}`)\n")
        lines.append(f"- raw activities {n_raw:,} → with value {n_with_value:,} → dedup {n_nodup:,} → description filter {n_desc:,} → tidy {n_tidy:,}")
        lines.append(f"- molecules {len(agg):,}; NP-strict {int(agg['is_np_strict'].sum()):,} ({100*agg['is_np_strict'].mean():.1f}%), "
                     f"NP-multi {int(agg['is_np_multi'].sum()):,}, NP-any {int(agg['is_np_any'].sum()):,}")
        if ep.task == "classification":
            lines.append(f"- positives {n_pos:,} ({n_pos/len(agg):.1%}); NP-strict positives {n_np_pos:,}")
        if reasons:
            lines.append(f"- dropped by units/format: {reasons}")
        print(f"[ok] {key}: {len(agg):,} molecules, NP-strict {int(agg['is_np_strict'].sum()):,}")

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT / "endpoint_feasibility.csv", index=False)
    (OUT / "endpoint_feasibility.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + sdf[["endpoint", "n_molecules", "n_mol_np_strict", "pct_np_strict", "class_balance"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or None))
