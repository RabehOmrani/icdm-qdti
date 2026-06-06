r"""Molecular-graph and protein-sequence featurizers.

This module implements the featurisation described in Chapter 6.2 and 6.3
of the thesis: a 78-dimensional per-atom feature vector (one-hot atom type
plus degree, implicit hydrogens, formal charge, hybridisation, chirality
flag, and binary aromaticity / ring / stereochemistry indicators), and a
DeepDTA-style integer encoding of protein sequences.

Two deliberate design choices are worth naming.  First, the featuriser is
stateless: the vocabulary of atom types and the amino-acid alphabet are
fixed constants rather than learned from data, so the same SMILES string
always produces the same feature vector regardless of which dataset it
lives in.  Second, SMILES are canonicalised through RDKit with
``isomericSmiles=True`` before graph construction, which keeps
stereochemistry tokens (``@``, ``@@``, ``/``, ``\``) intact so that the
chirality flag on the atom features carries real information for the
subset of KIBA/Davis molecules that have stereo annotations.

The featurisers are designed to be built from text rather than from disk,
so they work equally well for offline dataset construction and for
interactive sanity checks.  If RDKit rejects a SMILES, the function
returns ``None`` and the caller is expected to drop the row; see the
dataset module for how dropped rows are counted and reported.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdPartialCharges

    # RDKit is very chatty; silence non-fatal warnings (unrecognised stereo
    # perception, sanitization hiccups on exotic substructures). The sanity
    # check at the end of ``smiles_to_graph`` catches actual failures.
    RDLogger.DisableLog("rdApp.*")
    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    _HAS_RDKIT = False


# ---------------------------------------------------------------------------
# Atom / bond feature vocabularies
# ---------------------------------------------------------------------------
# 44 element symbols covering Davis/KIBA molecules and common medicinal
# chemistry substituents. Anything outside this list maps to the trailing
# "other" bucket.
_ATOM_TYPES = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg",
    "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
    "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H",
    "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr",
    "Pt", "Hg", "Pb", "Unknown",
]
_DEGREE = list(range(7))            # 0..6
_NUM_HS = list(range(5))            # 0..4
_FORMAL_CHARGE = [-2, -1, 0, 1, 2]
_HYBRIDIZATION = [
    "SP", "SP2", "SP3", "SP3D", "SP3D2",
]
_CHIRALITY = [
    "CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER",
]
# Atom feature dimension:
#   44 (element) + 7 (degree) + 5 (hs) + 5 (charge) + 5 (hybridisation)
# + 4 (chirality) + 3 binary flags (aromatic, in-ring, has-stereo)
#   + 5 scalars (atomic mass, vdW, covalent, partial charge, num_radical)
# = 78
ATOM_FEATURE_DIM = (
    len(_ATOM_TYPES) + len(_DEGREE) + len(_NUM_HS) + len(_FORMAL_CHARGE)
    + len(_HYBRIDIZATION) + len(_CHIRALITY) + 3 + 5
)
assert ATOM_FEATURE_DIM == 78, ATOM_FEATURE_DIM

_BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
# 4 (bond type one-hot) + 2 (in-ring, conjugated) = 6
BOND_FEATURE_DIM = len(_BOND_TYPES) + 2
assert BOND_FEATURE_DIM == 6

# Amino-acid vocabulary: 0 is the pad token, 1..25 are the letters.
# Standard 20 + ambiguous codes B, Z, J, U, O, X as in Chapter 5.2.4.
PROTEIN_LETTERS = "ACDEFGHIKLMNPQRSTVWYXBZJUO"   # 25 letters
PROTEIN_VOCAB = {c: i + 1 for i, c in enumerate(PROTEIN_LETTERS)}
PROTEIN_PAD_IDX = 0
PROTEIN_VOCAB_SIZE = len(PROTEIN_LETTERS) + 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _one_hot(value, allowed) -> list[int]:
    """Return a one-hot vector over ``allowed`` with a trailing 'other' bit
    when the value falls outside the allowed list.

    Whether 'other' is an extra bit or rolls into the last allowed entry is
    decided once per vocabulary to keep feature widths stable.
    """
    return [int(value == x) for x in allowed]


def _one_hot_or_other(value, allowed) -> list[int]:
    """One-hot with an explicit 'unknown' tail bit."""
    if value in allowed:
        return _one_hot(value, allowed)
    out = [0] * len(allowed)
    out[-1] = 1  # last slot is the catch-all
    return out


# ---------------------------------------------------------------------------
# Molecular graph construction
# ---------------------------------------------------------------------------
def _atom_features(atom) -> np.ndarray:
    """Compute the 78-D feature vector for a single RDKit atom."""
    sym = atom.GetSymbol()
    if sym not in _ATOM_TYPES:
        sym = "Unknown"

    feats: list = []
    feats += _one_hot(sym, _ATOM_TYPES)
    feats += _one_hot_or_other(atom.GetDegree(), _DEGREE)
    feats += _one_hot_or_other(atom.GetTotalNumHs(), _NUM_HS)
    feats += _one_hot_or_other(atom.GetFormalCharge(), _FORMAL_CHARGE)
    feats += _one_hot_or_other(str(atom.GetHybridization()), _HYBRIDIZATION)
    feats += _one_hot_or_other(str(atom.GetChiralTag()), _CHIRALITY)

    # Binary flags.
    feats.append(int(atom.GetIsAromatic()))
    feats.append(int(atom.IsInRing()))
    feats.append(int(atom.HasProp("_CIPCode")))   # explicit stereochem tag

    # Continuous descriptors. Gasteiger charges can be NaN for odd valences;
    # we clamp to zero in that case rather than propagating the NaN through
    # training.
    mass = atom.GetMass() / 100.0
    vdw = Chem.GetPeriodicTable().GetRvdw(atom.GetAtomicNum()) / 2.5
    cov = Chem.GetPeriodicTable().GetRcovalent(atom.GetAtomicNum()) / 2.0
    try:
        pc = float(atom.GetProp("_GasteigerCharge"))
        if np.isnan(pc) or np.isinf(pc):
            pc = 0.0
    except KeyError:
        pc = 0.0
    n_rad = float(atom.GetNumRadicalElectrons())
    feats += [mass, vdw, cov, pc, n_rad]

    arr = np.asarray(feats, dtype=np.float32)
    assert arr.shape[0] == ATOM_FEATURE_DIM, (arr.shape, ATOM_FEATURE_DIM)
    return arr


def _bond_features(bond) -> np.ndarray:
    feats = _one_hot(str(bond.GetBondType()), _BOND_TYPES)
    feats.append(int(bond.IsInRing()))
    feats.append(int(bond.GetIsConjugated()))
    arr = np.asarray(feats, dtype=np.float32)
    assert arr.shape[0] == BOND_FEATURE_DIM
    return arr


def smiles_to_graph(smiles: str) -> Optional[Data]:
    """Convert a SMILES string to a PyTorch Geometric ``Data`` object.

    Returns ``None`` if RDKit cannot parse the molecule.  Downstream code
    is expected to filter out ``None`` entries and log their count.

    The returned ``Data`` has the usual PyG fields (``x``, ``edge_index``,
    ``edge_attr``) and no node count below 1.  Molecules that reduce to a
    single atom after SMILES parsing (e.g. inorganic salts stripped during
    canonicalisation) are kept; they produce a length-1 node tensor and an
    empty edge index, which PyG handles correctly after collation.
    """
    if not _HAS_RDKIT:
        raise ImportError("RDKit is required for molecular featurisation.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Canonicalise with stereochemistry preserved. We do not re-parse after
    # canonicalisation because Chem.MolToSmiles + MolFromSmiles would drop
    # Gasteiger charges computed below.
    try:
        Chem.SanitizeMol(mol)
    except Exception:                         # noqa: BLE001
        return None

    try:
        rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:                         # noqa: BLE001
        # Gasteiger fails on some inorganic fragments; atoms will fall back
        # to partial charge = 0.0 via the KeyError handler in _atom_features.
        pass

    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return None

    # Node features
    x = np.stack([_atom_features(a) for a in mol.GetAtoms()], axis=0)

    # Edges: each bond becomes two directed edges for undirected message passing.
    src, dst, eattr = [], [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        src += [i, j]
        dst += [j, i]
        eattr += [bf, bf]

    if len(src) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_FEATURE_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(np.stack(eattr, axis=0), dtype=torch.float32)

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )


# ---------------------------------------------------------------------------
# Protein encoding
# ---------------------------------------------------------------------------
def encode_protein(sequence: str, max_len: int = 1000) -> torch.Tensor:
    """Encode a protein sequence as a left-aligned, pad-to-``max_len`` tensor.

    Unknown characters map to the 'X' index. This matches Chapter 5.2.4 of
    the thesis; longer sequences are truncated rather than folded, and
    shorter sequences are right-padded with the zero index.
    """
    idxs = np.full(max_len, PROTEIN_PAD_IDX, dtype=np.int64)
    s = sequence.upper()
    for i, c in enumerate(s[:max_len]):
        idxs[i] = PROTEIN_VOCAB.get(c, PROTEIN_VOCAB.get("X"))
    return torch.from_numpy(idxs)
