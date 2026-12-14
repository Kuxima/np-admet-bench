"""Freeze a manifest of all raw data sources: version, URL, size, sha256, licence.

Run after downloads complete; the manifest is what the paper's data-availability
statement and the Zenodo archive refer to.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

SOURCES = [
    {
        "dataset": "ChEMBL (REST API)",
        "version": "ChEMBL_37 (release 2026-05-01)",
        "url": "https://www.ebi.ac.uk/chembl/api/data",
        "path": C.API_DIR,
        "licence": "CC BY-SA 4.0",
        "note": "activity endpoint, endpoint-specific queries logged in docs/analysis_plan_v1.md",
    },
    {
        "dataset": "COCONUT",
        "version": "coconut_csv_lite-12-2026",
        "url": "https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv_lite-12-2026.zip",
        "path": C.COCONUT_ZIP,
        "licence": "CC BY 4.0",
    },
    {
        "dataset": "LOTUS compounds",
        "version": "zenodo 7534083 compounds.tsv",
        "url": "https://zenodo.org/api/records/7534083/files/compounds.tsv/content",
        "path": C.LOTUS_COMPOUNDS,
        "licence": "CC0 / CC BY 4.0",
    },
    {
        "dataset": "LOTUS compound-taxon links",
        "version": "zenodo 7534083 compound_reference_taxon.tsv",
        "url": "https://zenodo.org/api/records/7534083/files/compound_reference_taxon.tsv/content",
        "path": C.LOTUS_TAXA,
        "licence": "CC0 / CC BY 4.0",
    },
    {
        "dataset": "NPAtlas",
        "version": "NPAtlas_download.tsv (retrieved 2026-12-07)",
        "url": "https://www.npatlas.org/static/downloads/NPAtlas_download.tsv",
        "path": C.NPATLAS_TSV,
        "licence": "CC BY 4.0",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows = []
    for s in SOURCES:
        p: Path = s["path"]
        if p.is_dir():
            for f in sorted(p.glob("*")):
                rows.append({
                    "dataset": s["dataset"], "version": s["version"], "file": f.name,
                    "bytes": f.stat().st_size, "sha256": sha256(f), "url": s["url"],
                    "licence": s["licence"], "note": s.get("note", ""),
                    "frozen_on": date.today().isoformat(),
                })
        elif p.exists():
            rows.append({
                "dataset": s["dataset"], "version": s["version"], "file": p.name,
                "bytes": p.stat().st_size, "sha256": sha256(p), "url": s["url"],
                "licence": s["licence"], "note": s.get("note", ""),
                "frozen_on": date.today().isoformat(),
            })
        else:
            rows.append({"dataset": s["dataset"], "version": s["version"], "file": str(p),
                         "bytes": 0, "sha256": "MISSING", "url": s["url"], "licence": s["licence"],
                         "note": s.get("note", ""), "frozen_on": date.today().isoformat()})
    df = pd.DataFrame(rows)
    C.DOCS.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.DOCS / "data_manifest.csv", index=False)
    (C.DOCS / "data_manifest.json").write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    print(df[["dataset", "file", "bytes", "sha256"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
