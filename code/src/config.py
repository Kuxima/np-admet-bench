"""Endpoint registry for NP-ADMET Bench (validated against ChEMBL 37 API counts).

Counts refer to ChEMBL 37 activity records retrieved on 2026-12-07 with the
query shown in `api_params`. Local post-filters (description keywords) are
applied after download and are recorded in `desc_any`/`desc_none`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
DOCS = ROOT / "docs"

API_DIR = RAW / "chembl_api"
CHEMBL_DB = RAW / "chembl" / "chembl_37_sqlite" / "chembl_37.db"

NP_DIR = RAW / "np"
COCONUT_ZIP = NP_DIR / "coconut_csv_lite-12-2026.zip"
LOTUS_COMPOUNDS = NP_DIR / "lotus_compounds.tsv"
LOTUS_TAXA = NP_DIR / "lotus_compound_reference_taxon.tsv"
NPATLAS_TSV = NP_DIR / "NPAtlas_download.tsv"

NP_INDEX = PROCESSED / "np_index.parquet"


@dataclass
class Endpoint:
    key: str
    name: str
    task: str                       # regression | classification
    unit_target: str
    direction: str                  # higher_is_worse | higher_is_better
    priority: str                   # core | candidate | exploratory
    api_params: dict
    source_file: str | None = None  # jsonl stem if it differs from key
    extra_files: list[str] = field(default_factory=list)  # additional jsonl stems merged in
    std_types: list[str] = field(default_factory=list)
    desc_any: list[str] = field(default_factory=list)
    desc_none: list[str] = field(default_factory=list)
    threshold: float | None = None  # classification cut on tidy value
    threshold_rule: str = ""
    notes: str = ""


# tidy value scales:
#   solubility -> logS (log10 mol/L), higher = more soluble (better)
#   logd       -> logD, higher = more lipophilic (worse for developability at extreme)
#   clint      -> log10(mL/min/kg), higher = faster metabolism (worse)
#   t12        -> log10(min), higher = more stable (better)
#   ppb        -> fraction unbound, higher = less bound (better)
#   herg/cyp   -> pActivity (-log10 M), higher = stronger inhibition (worse)
#   vdss       -> log10(L/kg)
#   ames       -> binary 1 = mutagenic
ENDPOINTS: list[Endpoint] = [
    Endpoint(
        key="solubility",
        name="Aqueous solubility",
        task="regression",
        unit_target="logS (log10 mol/L)",
        direction="higher_is_better",
        priority="core",
        api_params={"assay_type": "P", "standard_type__in": "Solubility,Log S,LogS"},
        std_types=["Solubility", "Log S", "LogS"],
        desc_none=["calculated", "predicted", "clogp"],
        notes="Physicochemical assays; convert ug/mL and mM to logS, keep explicit logS as-is",
    ),
    Endpoint(
        key="logd",
        name="Distribution coefficient logD",
        task="regression",
        unit_target="logD",
        direction="higher_is_worse",
        priority="core",
        api_params={"assay_type": "P", "standard_type__in": "LogD,LogD7.4,LogD6.5,CLogD,Partition coefficient"},
        std_types=["LogD", "LogD7.4", "LogD6.5", "CLogD", "Partition coefficient"],
        desc_none=["calculated", "predicted"],
        notes="pH recorded in description; only pool same-pH assays in the primary analysis",
    ),
    Endpoint(
        key="t12_micro",
        name="Microsomal stability (half-life)",
        task="regression",
        unit_target="log10(t1/2, min)",
        direction="higher_is_better",
        priority="core",
        api_params={"assay_type": "A", "standard_type__in": "CLint,Intrinsic Clearance,Clearance,T1/2,Half-life"},
        source_file="clint",
        std_types=["T1/2", "Half-life"],
        desc_any=["microsom"],
        notes="ChEMBL microsomal stability is stored as T1/2 in hours (29.6k human+mouse+rat records); "
              "converted to log10(min). CLint records are too few (7) to stand alone",
    ),
    Endpoint(
        key="ppb",
        name="Plasma protein binding (fraction unbound)",
        task="regression",
        unit_target="fraction unbound",
        direction="higher_is_better",
        priority="core",
        api_params={"assay_type": "A", "standard_type__in": "Protein binding,Protein Binding,Fu,Fraction unbound,PPB"},
        std_types=["Protein binding", "Protein Binding", "Fu", "Fraction unbound", "PPB"],
        notes="Species and % bound vs % unbound resolved from standard_type + units + description",
    ),
    Endpoint(
        key="herg",
        name="hERG inhibition",
        task="classification",
        unit_target="pIC50",
        direction="higher_is_worse",
        priority="core",
        api_params={"target_chembl_id": "CHEMBL240", "standard_type": "IC50"},
        extra_files=["herg_ki"],
        std_types=["IC50", "Ki", "Kd"],
        threshold=1.0,  # pIC50 > 6 -> IC50 < 1 uM ; placeholder, set below
        threshold_rule="blocker if IC50 < 10 uM (pIC50 > 5)",
        notes="IC50 (19.1k) + Ki (3.7k) + Kd (47); Ki/Kd add few new natural products "
              "(NP-any 327 -> 331), so the NP gap is a data-availability limit, not a record-type limit",
    ),
    Endpoint(
        key="cyp3a4",
        name="CYP3A4 inhibition",
        task="classification",
        unit_target="pIC50",
        direction="higher_is_worse",
        priority="core",
        api_params={"target_chembl_id": "CHEMBL340", "standard_type": "IC50"},
        std_types=["IC50"],
        threshold_rule="inhibitor if IC50 < 10 uM (pIC50 > 5)",
    ),
    Endpoint(
        key="cyp2d6",
        name="CYP2D6 inhibition",
        task="classification",
        unit_target="pIC50",
        direction="higher_is_worse",
        priority="candidate",
        api_params={"target_chembl_id": "CHEMBL289", "standard_type": "IC50"},
        std_types=["IC50"],
        threshold_rule="inhibitor if IC50 < 10 uM (pIC50 > 5)",
    ),
    Endpoint(
        key="cyp2c9",
        name="CYP2C9 inhibition",
        task="classification",
        unit_target="pIC50",
        direction="higher_is_worse",
        priority="candidate",
        api_params={"target_chembl_id": "CHEMBL3397", "standard_type": "IC50"},
        std_types=["IC50"],
        threshold_rule="inhibitor if IC50 < 10 uM (pIC50 > 5)",
    ),
    Endpoint(
        key="caco2",
        name="Caco-2 permeability",
        task="regression",
        unit_target="log10(Papp, cm/s)",
        direction="higher_is_better",
        priority="exploratory",
        api_params={"assay_type": "A", "standard_type": "Permeability"},
        std_types=["Permeability"],
        desc_any=["caco"],
        notes="Only 350 ADME permeability records in ChEMBL 37 - likely exploratory",
    ),
    Endpoint(
        key="vdss",
        name="Volume of distribution",
        task="regression",
        unit_target="log10(Vdss, L/kg)",
        direction="higher_is_worse",
        priority="candidate",
        api_params={"assay_type": "A", "standard_type": "Vdss"},
        std_types=["Vdss"],
    ),
]

ENDPOINT_BY_KEY = {e.key: e for e in ENDPOINTS}
