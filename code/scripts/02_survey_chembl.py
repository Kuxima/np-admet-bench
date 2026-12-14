"""Data-driven survey of ChEMBL 37 to ground endpoint definitions.

Writes plain-text tables under results/survey/ so that endpoint filters can be
chosen from observed content rather than assumed vocabulary.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

OUT = C.RESULTS / "survey"
OUT.mkdir(parents=True, exist_ok=True)


def q(con: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, con, params=params)


def cols(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def main() -> int:
    if not C.CHEMBL_DB.exists():
        print(f"missing {C.CHEMBL_DB}")
        return 2
    con = sqlite3.connect(f"file:{C.CHEMBL_DB}?mode=ro", uri=True)
    con.execute("PRAGMA temp_store=MEMORY")

    report: list[str] = []

    def emit(title: str, df: pd.DataFrame, n: int = 40) -> None:
        report.append(f"\n## {title}\n")
        report.append(df.head(n).to_string(index=False))
        df.to_csv(OUT / f"{title.split('|')[0].strip().replace(' ', '_').lower()}.csv", index=False)

    emit("assay_type", q(con, """
        SELECT assay_type, COUNT(*) AS n_assays FROM assays GROUP BY assay_type ORDER BY n_assays DESC
    """))

    emit("adme_standard_type", q(con, """
        SELECT a.standard_type, COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE s.assay_type = 'A'
        GROUP BY a.standard_type ORDER BY n_act DESC
    """), 60)

    emit("adme_units", q(con, """
        SELECT a.standard_type, a.standard_units, COUNT(*) AS n_act
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE s.assay_type = 'A' AND a.standard_value IS NOT NULL
        GROUP BY a.standard_type, a.standard_units ORDER BY n_act DESC
    """), 60)

    emit("adme_description_tokens", q(con, """
        SELECT lower(trim(s.description)) AS description, COUNT(*) AS n_act,
               COUNT(DISTINCT a.molregno) AS n_mol
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE s.assay_type = 'A'
        GROUP BY description ORDER BY n_act DESC
    """), 80)

    targets = {
        "hERG": "CHEMBL240",
        "CYP3A4": "CHEMBL340",
        "CYP2D6": "CHEMBL289",
        "CYP2C9": "CHEMBL3397",
    }
    has_target_col = "target_chembl_id" in cols(con, "assays")
    for name, cid in targets.items():
        if has_target_col:
            df = q(con, """
                SELECT a.standard_type, COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol
                FROM activities a JOIN assays s ON s.assay_id = a.assay_id
                WHERE s.target_chembl_id = ?
                GROUP BY a.standard_type ORDER BY n_act DESC
            """, (cid,))
        else:
            df = q(con, """
                SELECT a.standard_type, COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol
                FROM activities a
                JOIN assays s ON s.assay_id = a.assay_id
                JOIN target_dictionary t ON t.tid = s.tid
                WHERE t.chembl_id = ?
                GROUP BY a.standard_type ORDER BY n_act DESC
            """, (cid,))
        emit(f"target_{name}_standard_type", df)

    emit("ames_assays", q(con, """
        SELECT lower(trim(s.description)) AS description, s.assay_type,
               s.assay_organism, COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol,
               SUM(CASE WHEN a.standard_text_value IS NOT NULL THEN 1 ELSE 0 END) AS n_text
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE lower(s.description) LIKE '%ames%'
        GROUP BY description, s.assay_type, s.assay_organism
        ORDER BY n_act DESC
    """), 40)

    emit("ames_text_values", q(con, """
        SELECT a.standard_type, a.standard_text_value, COUNT(*) AS n
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE lower(s.description) LIKE '%ames%'
        GROUP BY a.standard_type, a.standard_text_value
        ORDER BY n DESC
    """), 40)

    emit("solubility_variants", q(con, """
        SELECT a.standard_type, a.standard_units, s.assay_type, COUNT(*) AS n_act
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE lower(a.standard_type) LIKE '%solub%' OR lower(a.standard_type) = 'logs'
        GROUP BY a.standard_type, a.standard_units, s.assay_type
        ORDER BY n_act DESC
    """), 30)

    emit("permeability_variants", q(con, """
        SELECT lower(trim(s.description)) AS description, a.standard_type, a.standard_units,
               s.assay_type, COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE lower(a.standard_type) LIKE '%permeab%'
           OR lower(s.description) LIKE '%caco%'
        GROUP BY description, a.standard_type, a.standard_units, s.assay_type
        ORDER BY n_act DESC
    """), 40)

    emit("clearance_variants", q(con, """
        SELECT a.standard_type, a.standard_units, s.assay_type,
               lower(trim(s.description)) AS description,
               COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE (lower(a.standard_type) LIKE '%clint%' OR lower(a.standard_type) LIKE '%clearance%'
               OR lower(a.standard_type) LIKE '%half-life%' OR lower(a.standard_type) LIKE '%t1/2%')
        GROUP BY a.standard_type, a.standard_units, s.assay_type, description
        ORDER BY n_act DESC
    """), 60)

    emit("ppb_variants", q(con, """
        SELECT a.standard_type, a.standard_units, s.assay_type,
               lower(trim(s.description)) AS description,
               COUNT(*) AS n_act, COUNT(DISTINCT a.molregno) AS n_mol
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE lower(a.standard_type) LIKE '%protein%bind%'
           OR lower(a.standard_type) LIKE '%unbound%'
           OR lower(a.standard_type) = 'fu'
           OR lower(s.description) LIKE '%protein binding%'
        GROUP BY a.standard_type, a.standard_units, s.assay_type, description
        ORDER BY n_act DESC
    """), 40)

    emit("logd_variants", q(con, """
        SELECT a.standard_type, a.standard_units, s.assay_type,
               lower(trim(s.description)) AS description, COUNT(*) AS n_act
        FROM activities a JOIN assays s ON s.assay_id = a.assay_id
        WHERE lower(a.standard_type) IN ('logd','logp','logd7.4','logd (ph 7.4)')
        GROUP BY a.standard_type, a.standard_units, s.assay_type, description
        ORDER BY n_act DESC
    """), 40)

    emit("molecule_np_flag", q(con, """
        SELECT natural_product, COUNT(*) AS n_mol FROM molecule_dictionary
        GROUP BY natural_product
    """))

    emit("activity_relations", q(con, """
        SELECT standard_relation, COUNT(*) AS n FROM activities GROUP BY standard_relation
    """))

    emit("docs_year_coverage", q(con, """
        SELECT (year_of_publication IS NULL) AS year_missing, COUNT(*) AS n
        FROM docs GROUP BY year_missing
    """))

    txt = "\n".join(report)
    (OUT / "chembl37_survey.md").write_text(txt, encoding="utf-8")
    print(txt[:6000])
    print(f"\nfull report -> {OUT/'chembl37_survey.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
