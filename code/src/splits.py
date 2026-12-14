"""Evaluation splits: random, scaffold, time and natural-product cold start.

All splits are molecule-level and are emitted as an explicit assignment table
(molecule_chembl_id -> role) so every downstream model reads the same file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROLES = ("train", "valid", "calib", "test")


def _assign_roles(n: int, rng: np.random.Generator, frac=(0.60, 0.15, 0.10, 0.15)) -> np.ndarray:
    roles = np.array(ROLES, dtype=object)
    out = rng.choice(roles, size=n, p=frac)
    # guarantee every role is non-empty for small n
    for i, r in enumerate(ROLES):
        if (out == r).sum() == 0 and n >= 4:
            out[i] = r
    return out


def random_split(df: pd.DataFrame, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    roles = _assign_roles(len(df), rng)
    return pd.Series(roles, index=df.index, name="role")


def scaffold_split(df: pd.DataFrame, seed: int = 42, balanced: bool = True,
                   frac=(0.60, 0.15, 0.10, 0.15)) -> pd.Series:
    """Assign whole Bemis-Murcko scaffolds to a single role.

    balanced=True (default) greedily places the largest scaffolds first, each
    into the role that is furthest below its *molecule-level* target.  Assigning
    whole scaffolds uniformly at random lets the test set swing between 10% and
    60% of the data depending on which mega-scaffolds land there, which makes
    the metric incomparable across seeds.
    """
    scaffolds = df["scaffold"].fillna("").replace("", "NO_SCAFFOLD")
    groups, sizes = np.unique(scaffolds.values, return_counts=True)
    rng = np.random.default_rng(seed)
    tie = rng.permutation(len(groups))

    if not balanced:
        order = rng.permutation(len(groups))
        return pd.Series(scaffolds.map(dict(zip(groups[order], _assign_roles(len(groups), rng)))).values,
                         index=df.index, name="role")

    n = int(sizes.sum())
    target = np.asarray(frac, dtype=float) * n
    filled = np.zeros(len(ROLES))
    role_idx = np.lexsort((tie, -sizes))  # largest scaffolds first, random tie-break
    assign = np.empty(len(groups), dtype=object)
    for i in role_idx:
        j = int(np.argmax(target - filled))
        assign[i] = ROLES[j]
        filled[j] += sizes[i]
    return pd.Series(scaffolds.map(dict(zip(groups, assign))).values, index=df.index, name="role")


def time_split(df: pd.DataFrame, year_col: str = "year", seed: int = 42) -> pd.Series:
    """Earliest 60% train, next 15% valid, next 10% calib, latest 15% test."""
    years = pd.to_numeric(df[year_col], errors="coerce")
    order = years.fillna(years.median()).sort_values(kind="mergesort").index
    n = len(order)
    cuts = np.cumsum([int(0.60 * n), int(0.15 * n), int(0.10 * n)])
    roles = pd.Series("test", index=df.index, name="role")
    roles.loc[order[: cuts[0]]] = "train"
    roles.loc[order[cuts[0]: cuts[1]]] = "valid"
    roles.loc[order[cuts[1]: cuts[2]]] = "calib"
    return roles


def np_coldstart(df: pd.DataFrame, np_col: str = "is_np_any", seed: int = 42) -> pd.Series:
    """Train/valid/calib from non-NP molecules only; all NP molecules are test.

    A fraction of the non-NP pool is held out as an in-domain control test set,
    stored under the role 'test_id' (not used for model selection).
    """
    rng = np.random.default_rng(seed)
    roles = pd.Series(index=df.index, dtype=object, name="role")
    is_np = df[np_col].fillna(False).astype(bool)
    non_np_idx = df.index[~is_np]
    roles.loc[df.index[is_np]] = "test"

    perm = rng.permutation(len(non_np_idx))
    idx = non_np_idx[perm]
    n = len(idx)
    n_train, n_valid, n_calib, n_id = int(0.55 * n), int(0.15 * n), int(0.10 * n), int(0.15 * n)
    roles.loc[idx[:n_train]] = "train"
    roles.loc[idx[n_train:n_train + n_valid]] = "valid"
    roles.loc[idx[n_train + n_valid:n_train + n_valid + n_calib]] = "calib"
    roles.loc[idx[n_train + n_valid + n_calib: n_train + n_valid + n_calib + n_id]] = "test_id"
    roles = roles.fillna("test_id")
    return roles


BUILDERS = {
    "random": random_split,
    "scaffold": scaffold_split,
    "time": time_split,
    "np_coldstart": np_coldstart,
}


def build_all(df: pd.DataFrame, year_col: str = "year", np_col: str = "is_np_any",
              seed: int = 42) -> pd.DataFrame:
    out = pd.DataFrame({"molecule_chembl_id": df["molecule_chembl_id"].values}, index=df.index)
    for name, fn in BUILDERS.items():
        if name == "time":
            out[name] = time_split(df, year_col=year_col, seed=seed).values
        elif name == "np_coldstart":
            out[name] = np_coldstart(df, np_col=np_col, seed=seed).values
        else:
            out[name] = fn(df, seed=seed).values
    return out
