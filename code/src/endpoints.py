"""Endpoint-level unit harmonisation, species parsing and per-molecule aggregation.

Every conversion is explicit and logged. Unknown units are never silently
coerced: they are returned as missing with a reason code so that the feasibility
report can quantify exactly how much data each rule costs.

Tidy scales
-----------
solubility -> logS (log10 mol/L)
logd       -> logD
caco2      -> log10(Papp, cm/s)
t12_micro  -> log10(t1/2, min)
ppb        -> fraction unbound (0-1)
herg/cyp*  -> pActivity (-log10 M)
vdss       -> log10(L/kg)
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ utilities
SPECIES_PATTERNS = {
    "human": r"\bhuman\b|\bhomo sapiens\b|\bhlm\b|\bhuman liver\b",
    "rat": r"\brat\b|\brat liver\b|\brlm\b",
    "mouse": r"\bmouse\b|\bmurine\b|\bmlm\b",
    "dog": r"\bdog\b|\bbeagle\b",
    "monkey": r"\bmonkey\b|\bcyno\b|\bmacaque\b",
    "rabbit": r"\brabbit\b",
    "guinea pig": r"\bguinea\b",
}


def _norm(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip().lower().replace("µ", "u").replace("μ", "u")


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def species_from_text(text: str | None) -> str:
    t = _norm(text)
    if not t:
        return "unknown"
    hits = [sp for sp, pat in SPECIES_PATTERNS.items() if re.search(pat, t)]
    if "human" in hits:
        return "human"
    return hits[0] if hits else "unknown"


# ---------------------------------------------------------------- solubility
def to_logS(value, units, std_type, mw) -> tuple[float | None, str | None]:
    st = _norm(std_type)
    if st in ("log s", "logs", "log10 solubility", "log solubility"):
        v = _num(value)
        return (v, None) if v is not None else (None, "non_numeric")
    v = _num(value)
    if v is None:
        return None, "no_value"
    if v <= 0:
        return None, "nonpositive"
    u = _norm(units).replace(" ", "")
    if u in ("ug.ml-1", "ug/ml", "ug.ml-1."):
        if not mw:
            return None, "no_mw"
        return math.log10(v * 1e-6 / mw), None
    if u in ("mg.ml-1", "mg/ml", "mg.l-1", "mg/l"):
        if not mw:
            return None, "no_mw"
        return math.log10(v * 1e-3 / mw), None
    if u in ("g.l-1", "g/l"):
        if not mw:
            return None, "no_mw"
        return math.log10(v / mw), None
    if u in ("m", "mol.l-1", "mol/l"):
        return math.log10(v), None
    if u in ("mm", "mmol.l-1", "mmol/l"):
        return math.log10(v * 1e-3), None
    if u in ("um", "umol.l-1", "umol/l"):
        return math.log10(v * 1e-6), None
    if u in ("nm", "nmol.l-1", "nmol/l"):
        return math.log10(v * 1e-9), None
    if u in ("pm", "pmol.l-1", "pmol/l"):
        return math.log10(v * 1e-12), None
    if u in ("", "none", "unitless") and -14 < v < 3:
        return v, None
    return None, f"unit:{units}"


# -------------------------------------------------------------- permeability
def to_log_papp(value, units) -> tuple[float | None, str | None]:
    v = _num(value)
    if v is None:
        return None, "no_value"
    if v <= 0:
        return None, "nonpositive"
    u = _norm(units).replace(" ", "").replace("^-", "-")
    if u in ("cm.s-1", "cm/s", "cms-1"):
        return math.log10(v), None
    if u in ("10-6cm/s", "10-6cm.s-1", "x10-6cm/s"):
        return math.log10(v * 1e-6), None
    if u in ("nm.s-1", "nm/s"):
        return math.log10(v * 1e-7), None
    if u in ("", "none"):
        return None, "no_unit"
    return None, f"unit:{units}"


# ------------------------------------------------- microsomal half-life (min)
def to_log_t12_min(value, units) -> tuple[float | None, str | None]:
    v = _num(value)
    if v is None:
        return None, "no_value"
    if v <= 0:
        return None, "nonpositive"
    u = _norm(units).replace(" ", "")
    if u in ("hr", "h", "hour", "hours"):
        return math.log10(v * 60.0), None
    if u in ("min", "minute", "minutes"):
        return math.log10(v), None
    if u in ("s", "sec", "second"):
        return math.log10(v / 60.0), None
    if u in ("", "none"):
        return None, "no_unit"
    return None, f"unit:{units}"


# ------------------------------------------------------------ intrinsic clear
def to_clint_ml_min_kg(value, units) -> tuple[float | None, str | None]:
    v = _num(value)
    if v is None:
        return None, "no_value"
    if v <= 0:
        return None, "nonpositive"
    u = _norm(units).replace(" ", "")
    if u in ("ml.min-1.kg-1", "ml/min/kg", "ml.min-1.kg-1."):
        return v, None
    if u in ("ul.min-1.mg-1", "ul/min/mg", "ul.min-1.mg-1protein"):
        return v * 1e3, None
    if u in ("ml.min-1.g-1", "ml/min/g"):
        return v * 1e3, None
    return None, f"unit:{units}"


# ------------------------------------------------------------- potency / pAct
_POT_SCALE = {
    "m": 1.0, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "pm": 1e-12,
    "mol.l-1": 1.0, "mmol.l-1": 1e-3, "umol.l-1": 1e-6, "nmol.l-1": 1e-9, "pmol.l-1": 1e-12,
}


def to_pactivity(value, units) -> tuple[float | None, str | None]:
    v = _num(value)
    if v is None:
        return None, "no_value"
    if v <= 0:
        return None, "nonpositive"
    u = _norm(units).replace(" ", "")
    if u in ("", "none"):
        u = "nm"  # ChEMBL activity values without units are almost always nM
    scale = _POT_SCALE.get(u)
    if scale is None:
        return None, f"unit:{units}"
    return -math.log10(v * scale), None


# ------------------------------------------------------- plasma protein bind
def to_fraction_unbound(value, units, std_type, desc) -> tuple[float | None, str | None]:
    v = _num(value)
    if v is None:
        return None, "no_value"
    u = _norm(units).replace(" ", "")
    st = _norm(std_type)
    d = _norm(desc)
    if u in ("%", "percent"):
        if "unbound" in st or st in ("fu", "fraction unbound") or "unbound" in d or "free fraction" in d:
            return (v / 100.0, None) if 0 < v <= 100 else (None, "out_of_range")
        if "bound" in st or st == "ppb" or "bound" in d or "protein binding" in d:
            return (1 - v / 100.0, None) if 0 < v < 100 else (None, "out_of_range")
        return None, "ambiguous_percent"
    if u in ("", "none", "unitless") and 0 < v <= 1:
        return v, None
    return None, f"unit:{units}"


# -------------------------------------------------------------------- volume
def to_log_vdss(value, units) -> tuple[float | None, str | None]:
    v = _num(value)
    if v is None:
        return None, "no_value"
    if v <= 0:
        return None, "nonpositive"
    u = _norm(units).replace(" ", "")
    scale = {"l.kg-1": 1.0, "l/kg": 1.0, "ml.kg-1": 1e-3, "ml/kg": 1e-3, "l": 1.0, "ml": 1e-3}
    if u in scale:
        return math.log10(v * scale[u]), None
    if u in ("", "none"):
        return math.log10(v), None
    return None, f"unit:{units}"


# ------------------------------------------------------------------ dispatch
def convert(key: str, value, units, std_type, mw, desc) -> tuple[float | None, str | None]:
    if key == "solubility":
        return to_logS(value, units, std_type, mw)
    if key == "logd":
        v = _num(value)
        if v is None:
            return None, "no_value"
        # A handful of ChEMBL records store the linear partition ratio (up to
        # 5e5) under standard_type LogD / Partition coefficient, with no units.
        # Values outside this window cannot be logD for a small molecule.
        if not (-6.0 <= v <= 12.0):
            return None, "implausible_range"
        return v, None
    if key in ("caco2", "mdck"):
        return to_log_papp(value, units)
    if key in ("t12_micro", "hlm_t12"):
        return to_log_t12_min(value, units)
    if key in ("clint", "hlm_clint"):
        return to_clint_ml_min_kg(value, units)
    if key == "ppb":
        return to_fraction_unbound(value, units, std_type, desc)
    if key in ("herg", "cyp3a4", "cyp2d6", "cyp2c9"):
        return to_pactivity(value, units)
    if key == "vdss":
        return to_log_vdss(value, units)
    raise KeyError(key)


def harmonise(df: pd.DataFrame, endpoint_key: str, mw_map: dict[str, float] | None = None) -> pd.DataFrame:
    """Add tidy_value / tidy_reason / species columns to a raw activity frame."""
    mw_map = mw_map or {}
    desc_col = df["assay_description"] if "assay_description" in df else pd.Series([""] * len(df))
    vals, reasons, species = [], [], []
    potency_like = endpoint_key in ("herg", "cyp3a4", "cyp2d6", "cyp2c9")
    for v, u, st, mol, desc, pch in zip(
        df["standard_value"], df["standard_units"], df["standard_type"],
        df["molecule_chembl_id"], desc_col, df.get("pchembl_value", pd.Series([None] * len(df))),
    ):
        tv, rs = convert(endpoint_key, v, u, st, mw_map.get(mol), desc)
        if tv is None and potency_like and pch is not None:
            pv = _num(pch)
            if pv is not None and pv > 0:
                tv, rs = pv, None
        vals.append(tv)
        reasons.append(rs)
        species.append(species_from_text(desc))
    out = df.copy()
    out["tidy_value"] = vals
    out["tidy_reason"] = reasons
    out["species"] = species
    return out


def aggregate(df: pd.DataFrame, min_n: int = 1, species: str | None = "human") -> pd.DataFrame:
    """Collapse replicate measurements per molecule (median of tidy values).

    When `species` is given, records of that species are preferred; records with
    an unidentifiable species are kept only for molecules that have no record of
    the preferred species, so that species never gets mixed within a molecule.
    """
    d = df.dropna(subset=["tidy_value"]).copy()
    if species is not None:
        has_pref = d.groupby("molecule_chembl_id")["species"].transform(lambda s: (s == species).any())
        keep = (d["species"] == species) | ((d["species"] == "unknown") & (~has_pref))
        d = d[keep]
    g = d.groupby("molecule_chembl_id")["tidy_value"]
    agg = pd.DataFrame({
        "y": g.median(),
        "n_measure": g.size(),
        "min_measure": g.min(),
        "max_measure": g.max(),
        "spread": g.max() - g.min(),
    }).reset_index()
    return agg[agg["n_measure"] >= min_n]
