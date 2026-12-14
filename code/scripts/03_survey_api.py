"""Survey ChEMBL via the REST API (no full-database download needed).

Step 1 samples activities to learn the real standard_type vocabulary for
ADME (assay_type=A) and physicochemical (P) assays.
Step 2 counts each observed standard_type under each assay_type.
Step 3 profiles hERG / CYP targets and Ames assays.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import chembl_api as api  # noqa: E402

OUT = C.RESULTS / "survey"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = {"hERG": "CHEMBL240", "CYP3A4": "CHEMBL340", "CYP2D6": "CHEMBL289", "CYP2C9": "CHEMBL3397"}


def sample_standard_types(assay_type: str, pages: int = 8) -> Counter:
    cnt: Counter = Counter()
    for i, rows in enumerate(api.iter_pages("activity", {"assay_type": assay_type}, page_size=1000)):
        for r in rows:
            cnt[r.get("standard_type")] += 1
        if i + 1 >= pages:
            break
    return cnt


def main() -> int:
    lines: list[str] = []

    sampled = {}
    for at in ("A", "P", "T"):
        c = sample_standard_types(at, pages=6)
        sampled[at] = c
        top = pd.DataFrame(c.most_common(25), columns=["standard_type", "n_sampled"])
        top.to_csv(OUT / f"sampled_types_assay_{at}.csv", index=False)
        lines.append(f"\n## sampled standard_type (assay_type={at}, 6000 activities)\n")
        lines.append(top.to_string(index=False))

    vocab = sorted({t for c in sampled.values() for t in c if t})
    lines.append(f"\nvocabulary size: {len(vocab)}")

    rows = []
    for st in vocab:
        for at in ("A", "P", "T", ""):
            params = {"standard_type": st}
            if at:
                params["assay_type"] = at
            try:
                n = api.count("activity", params)
            except Exception as exc:  # noqa: BLE001
                n = -1
                print("count failed", st, at, exc)
            rows.append({"standard_type": st, "assay_type": at or "any", "n_activities": n})
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT / "standard_type_counts.csv", index=False)
    pivot = counts.pivot_table(index="standard_type", columns="assay_type", values="n_activities", aggfunc="max").fillna(0).astype(int)
    pivot = pivot.sort_values("A", ascending=False)
    pivot.to_csv(OUT / "standard_type_counts_pivot.csv")
    lines.append("\n## activity counts by standard_type x assay_type\n")
    lines.append(pivot.to_string())

    trows = []
    for name, cid in TARGETS.items():
        base = {"target_chembl_id": cid}
        st_types = ["IC50", "Ki", "Kd", "EC50", "Inhibition", "Activity", "AC50", "Potency"]
        for st in st_types:
            p = dict(base)
            p["standard_type"] = st
            try:
                n = api.count("activity", p)
            except Exception:  # noqa: BLE001
                n = -1
            trows.append({"target": name, "standard_type": st, "n_activities": n})
        trows.append({"target": name, "standard_type": "ANY", "n_activities": api.count("activity", base)})
    tdf = pd.DataFrame(trows)
    tdf.to_csv(OUT / "target_endpoint_counts.csv", index=False)
    lines.append("\n## target endpoint counts\n")
    lines.append(tdf.pivot(index="standard_type", columns="target", values="n_activities").to_string())

    arows = []
    for at in ("T", "A", "F", "B", ""):
        p = {"description__icontains": "ames"}
        if at:
            p["assay_type"] = at
        try:
            arows.append({"assay_type": at or "any", "n_assays": api.count("assay", p)})
        except Exception as exc:  # noqa: BLE001
            arows.append({"assay_type": at or "any", "n_assays": -1})
    adf = pd.DataFrame(arows)
    adf.to_csv(OUT / "ames_assay_counts.csv", index=False)
    lines.append("\n## ames assays\n")
    lines.append(adf.to_string(index=False))

    txt = "\n".join(lines)
    (OUT / "chembl_api_survey.md").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
