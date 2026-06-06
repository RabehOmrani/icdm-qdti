"""PyTorch dataset for DTI regression.

The loader takes a DataFrame with columns ``compound_iso_smiles``,
``target_sequence``, ``affinity`` and materialises three things:

1. A list of unique drug graphs, indexed by canonical SMILES.
2. A list of unique protein tensors, indexed by sequence.
3. A pairs table that maps each row (drug_id, prot_id, label) to the
   index positions above.

Storing drugs and proteins deduplicated is worthwhile: Davis has 68 unique
proteins for 30k pairs, so without deduplication we would featurise the
same sequence ~440 times.  The cost of re-tokenisation is small, but the
same logic makes the cold-drug / cold-target splits trivial to implement,
because the splits partition the *deduplicated* drug or protein IDs and
then select pair rows by membership.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from .featurizers import encode_protein, smiles_to_graph


# ---------------------------------------------------------------------------
# Cache loading / building
# ---------------------------------------------------------------------------
def _canonical_smiles(s: str) -> Optional[str]:
    """Canonicalise a SMILES string; return None if RDKit can't parse it."""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:                          # noqa: BLE001
        return None


def _load_csv(csv_path: Path) -> pd.DataFrame:
    """Load a KIBA/Davis CSV with minimal tolerance for column-name variants."""
    df = pd.read_csv(csv_path)

    # Normalise common variant names.
    rename = {}
    for col in df.columns:
        low = col.lower().strip()
        if low in {"smiles", "compound_smiles", "drug_smiles"}:
            rename[col] = "compound_iso_smiles"
        elif low in {"target", "protein_sequence", "sequence", "target_seq"}:
            rename[col] = "target_sequence"
        elif low in {"label", "y", "pkd", "kiba", "binding_affinity"}:
            rename[col] = "affinity"
    if rename:
        df = df.rename(columns=rename)

    missing = {"compound_iso_smiles", "target_sequence", "affinity"} - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path.name} is missing columns: {sorted(missing)}; "
            f"found: {list(df.columns)}"
        )
    df = df[["compound_iso_smiles", "target_sequence", "affinity"]].copy()
    df = df.dropna(subset=["compound_iso_smiles", "target_sequence", "affinity"])
    df["affinity"] = df["affinity"].astype(np.float32)
    return df.reset_index(drop=True)


def build_cache(
    csv_path: str | Path,
    cache_path: str | Path,
    protein_max_len: int = 1000,
    force: bool = False,
    verbose: bool = True,
) -> Dict:
    """Build a featurised cache from a raw CSV, or load it from disk.

    The cache is a dict with keys::

        drugs          List[Data]               unique featurised drugs
        drug_id_of     Dict[str, int]           canonical SMILES -> index
        proteins       Tensor (n_prot, max_len) protein indices
        protein_id_of  Dict[str, int]           sequence -> index
        pairs          Tensor (n_pairs, 3)      (drug_idx, prot_idx, affinity*1e6)
        labels         Tensor (n_pairs,)        float32 affinities
        meta           Dict                     pre/post counts, dataset name

    The affinity is stored once as a float32 tensor; the pairs tensor
    stores it as an int32 scaled value only as a tiebreaker during
    sanity checks. (It is not used during training.)
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        if verbose:
            print(f"[data] loading cache: {cache_path}")
        return torch.load(cache_path, weights_only=False)

    df = _load_csv(Path(csv_path))
    n_raw = len(df)

    # Canonicalise SMILES and drop parse failures.
    if verbose:
        print(f"[data] canonicalising {n_raw} SMILES…")
    df["compound_iso_smiles"] = df["compound_iso_smiles"].map(_canonical_smiles)
    df = df.dropna(subset=["compound_iso_smiles"]).reset_index(drop=True)

    # Build unique drug graphs.
    unique_smiles = sorted(df["compound_iso_smiles"].unique().tolist())
    drug_id_of: Dict[str, int] = {}
    drugs: List[Data] = []
    for s in unique_smiles:
        g = smiles_to_graph(s)
        if g is None:
            continue
        drug_id_of[s] = len(drugs)
        drugs.append(g)

    # Discard rows whose drug was un-graphable.
    df = df[df["compound_iso_smiles"].isin(drug_id_of)].reset_index(drop=True)

    # Unique proteins.
    unique_prot = sorted(df["target_sequence"].unique().tolist())
    protein_id_of = {p: i for i, p in enumerate(unique_prot)}
    prot_tensor = torch.stack(
        [encode_protein(p, max_len=protein_max_len) for p in unique_prot], dim=0
    )

    # Pairs table.
    drug_idx = df["compound_iso_smiles"].map(drug_id_of).to_numpy(np.int64)
    prot_idx = df["target_sequence"].map(protein_id_of).to_numpy(np.int64)
    labels = df["affinity"].to_numpy(np.float32)

    pairs = np.stack([drug_idx, prot_idx], axis=1)

    cache = {
        "drugs": drugs,
        "drug_id_of": drug_id_of,
        "proteins": prot_tensor,
        "protein_id_of": protein_id_of,
        "pairs": torch.from_numpy(pairs),
        "labels": torch.from_numpy(labels),
        "meta": {
            "dataset": Path(csv_path).stem,
            "protein_max_len": protein_max_len,
            "n_raw_rows": int(n_raw),
            "n_kept_rows": int(len(df)),
            "n_unique_drugs": int(len(drugs)),
            "n_unique_proteins": int(len(unique_prot)),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    if verbose:
        print(
            f"[data] cached {cache['meta']['n_kept_rows']} pairs, "
            f"{cache['meta']['n_unique_drugs']} drugs, "
            f"{cache['meta']['n_unique_proteins']} proteins "
            f"-> {cache_path}"
        )
    return cache


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class DTIDataset(Dataset):
    """Indexed view into a cached DTI dataset.

    ``indices`` is the list of pair-row indices that belong to this split
    (train / val / test).  ``cache`` is the output of ``build_cache``.
    ``__getitem__`` returns a tuple of (drug graph ``Data``, protein index
    tensor, scalar label tensor); collation is handled by ``dti_collate``
    below so that the Data objects can be batched by PyG's ``Batch.from_data_list``.
    """

    def __init__(self, cache: Dict, indices: np.ndarray):
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, i: int) -> Tuple[Data, torch.Tensor, torch.Tensor]:
        pair_idx = int(self.indices[i])
        drug_idx, prot_idx = self.cache["pairs"][pair_idx].tolist()
        drug = self.cache["drugs"][drug_idx]
        protein = self.cache["proteins"][prot_idx]
        label = self.cache["labels"][pair_idx].clone()
        return drug, protein, label


def dti_collate(batch):
    """Custom collate: PyG Batch for drugs, stacked protein tensor, stacked labels."""
    drugs, proteins, labels = zip(*batch)
    drug_batch = Batch.from_data_list(list(drugs))
    protein_tensor = torch.stack(proteins, dim=0)
    label_tensor = torch.stack(labels, dim=0)
    return drug_batch, protein_tensor, label_tensor


# ---------------------------------------------------------------------------
# Convenience: build train/val/test Datasets in one call
# ---------------------------------------------------------------------------
def build_datasets(
    cache: Dict,
    split: Dict[str, np.ndarray],
) -> Tuple[DTIDataset, DTIDataset, DTIDataset]:
    return (
        DTIDataset(cache, split["train"]),
        DTIDataset(cache, split["val"]),
        DTIDataset(cache, split["test"]),
    )
