"""SMILES parsing, parent-structure generation and structure identity keys."""
from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem import inchi, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

LC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
UNCHARGER = rdMolStandardize.Uncharger()
TE = rdMolStandardize.TautomerEnumerator()


@dataclass
class StructRecord:
    smiles_input: str
    smiles_parent: str | None
    ik_full: str | None
    ik_parent_full: str | None
    ik_parent_conn: str | None
    scaffold: str | None
    n_frags: int
    error: str | None


def _ik(mol: Chem.Mol) -> str | None:
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        return None


def standardize(smiles: str, tautomer: bool = False) -> StructRecord:
    """Parse and normalise one SMILES.

    Parent structure = largest organic fragment, uncharged, optionally
    canonical tautomer. Full InChIKey keeps stereo; connectivity key is the
    first block (14 chars) and is used only for leak checking, never for
    labelling compounds as identical.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return StructRecord(smiles or "", None, None, None, None, None, 0, "empty")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return StructRecord(smiles, None, None, None, None, None, 0, "parse_fail")

    n_frags = len(Chem.GetMolFrags(mol))
    try:
        parent = LC.choose(mol)
    except Exception:  # noqa: BLE001
        parent = mol
    try:
        parent = UNCHARGER.uncharge(parent)
    except Exception:  # noqa: BLE001
        pass
    if tautomer:
        try:
            parent = TE.Canonicalize(parent)
        except Exception:  # noqa: BLE001
            pass

    ik_full = _ik(mol)
    ik_p_full = _ik(parent)
    ik_p_conn = ik_p_full.split("-")[0] if ik_p_full else None
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=parent, includeChirality=False)
    except Exception:  # noqa: BLE001
        scaffold = None

    return StructRecord(
        smiles_input=smiles,
        smiles_parent=Chem.MolToSmiles(parent),
        ik_full=ik_full,
        ik_parent_full=ik_p_full,
        ik_parent_conn=ik_p_conn,
        scaffold=scaffold,
        n_frags=n_frags,
        error=None,
    )


def morgan_fp(mol: Chem.Mol, radius: int = 2, n_bits: int = 2048):
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return gen.GetFingerprint(mol)


def np_likeness(mol: Chem.Mol) -> float | None:
    """Ertl NP-likeness score if the contrib package is available."""
    try:
        from rdkit.Chem import RDConfig
        import os
        import sys

        sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
        import np_score  # type: ignore

        return float(np_score.GetNPScore(mol))
    except Exception:  # noqa: BLE001
        return None
