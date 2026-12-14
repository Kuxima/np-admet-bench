"""Probe the exact activity counts for the candidate endpoint specifications.

Runs a small number of targeted count queries (concurrently) instead of the
full vocabulary sweep, so that endpoint definitions can be frozen quickly.
"""
from __future__ import annotations

import concurrent.futures as cf
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import chembl_api as api  # noqa: E402

SPECS = [
    ("solubility_P", {"assay_type": "P", "standard_type__in": "Solubility,Log S,LogS"}),
    ("solubility_A", {"assay_type": "A", "standard_type__in": "Solubility,Log S,LogS"}),
    ("solubility_any", {"standard_type__in": "Solubility,Log S,LogS"}),
    ("logd_P", {"assay_type": "P", "standard_type__in": "LogD,LogD7.4,LogD6.5,CLogD,Partition coefficient"}),
    ("logd_any", {"standard_type__in": "LogD,LogD7.4,LogD6.5,CLogD,Partition coefficient"}),
    ("permeability_A", {"assay_type": "A", "standard_type": "Permeability"}),
    ("permeability_any", {"standard_type": "Permeability"}),
    ("clint_A", {"assay_type": "A", "standard_type__in": "CLint,Intrinsic Clearance,Clearance,CL"}),
    ("clint_any", {"standard_type__in": "CLint,Intrinsic Clearance,Clearance,CL"}),
    ("t12_A", {"assay_type": "A", "standard_type__in": "T1/2,Half-life,half life"}),
    ("ppb_A", {"assay_type": "A", "standard_type__in": "Protein binding,Protein Binding,Fu,Fraction unbound,PPB"}),
    ("ppb_any", {"standard_type__in": "Protein binding,Protein Binding,Fu,Fraction unbound,PPB"}),
    ("herg_all", {"target_chembl_id": "CHEMBL240"}),
    ("herg_ic50", {"target_chembl_id": "CHEMBL240", "standard_type": "IC50"}),
    ("cyp3a4_all", {"target_chembl_id": "CHEMBL340"}),
    ("cyp3a4_ic50", {"target_chembl_id": "CHEMBL340", "standard_type": "IC50"}),
    ("cyp2d6_ic50", {"target_chembl_id": "CHEMBL289", "standard_type": "IC50"}),
    ("cyp2c9_ic50", {"target_chembl_id": "CHEMBL3397", "standard_type": "IC50"}),
    ("vdss_A", {"assay_type": "A", "standard_type": "Vdss"}),
    ("pgp_A", {"assay_type": "A", "standard_type__in": "P-gp,Efflux ratio"}),
]

ASSAY_SPECS = [
    ("ames_assay_T", {"assay_type": "T", "description__icontains": "ames"}),
    ("ames_assay_any", {"description__icontains": "ames"}),
    ("caco2_assay", {"description__icontains": "caco"}),
    ("microsome_assay", {"description__icontains": "microsom"}),
]


def run(item):
    kind, name, params = item
    resource = "activity" if kind == "act" else "assay"
    try:
        return {"name": name, "resource": resource, "count": api.count(resource, params), "params": str(params)}
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "resource": resource, "count": -1, "params": f"{params} ERR {exc}"}


def main() -> int:
    items = [("act", n, p) for n, p in SPECS] + [("assay", n, p) for n, p in ASSAY_SPECS]
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run, items))
    df = pd.DataFrame(rows)
    out = C.RESULTS / "survey" / "endpoint_probe.csv"
    df.to_csv(out, index=False)
    print(df[["name", "resource", "count"]].to_string(index=False))
    print(df[["name", "params"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
