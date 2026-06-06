"""Train / val / test splitting.

Four regimes are supported, matching Chapter 5.2.5 of the thesis:

* ``random``       stratified 80 / 10 / 10 on all pairs;
* ``cold_drug``    drugs are partitioned so that each appears in exactly
                   one of train / val / test;
* ``cold_target``  same, for protein targets;
* ``cold_pair``    both drug AND target must be unseen at evaluation time.

The split dictionary returned by ``make_splits`` maps the strings
``"train"``, ``"val"``, ``"test"`` to numpy arrays of pair indices,
where each index is the row position in ``cache["pairs"]``.

The split is a function of the seed alone, not of the model being trained,
so a hybrid and a size-matched classical baseline evaluate on the same
set of test pairs — which is the precondition for every paired statistical
test later in the pipeline.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _stratified_partition(
    rng: np.random.Generator,
    ids: np.ndarray,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle ``ids`` and slice into three contiguous chunks by ratio."""
    assert abs(sum(ratios) - 1.0) < 1e-9
    ids = np.array(ids, copy=True)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    train = ids[:n_train]
    val = ids[n_train : n_train + n_val]
    test = ids[n_train + n_val :]
    return train, val, test


def _random_split(
    pairs: np.ndarray,
    labels: np.ndarray,
    seed: int,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> Dict[str, np.ndarray]:
    """Stratified random split over all pair indices.

    Stratification uses coarse deciles of the label so that the
    distribution of affinities is approximately preserved across the
    three splits.  This matters slightly more on Davis (bimodal: the
    non-binder floor at pKd=5 and the binder mass above) than on KIBA,
    but costs nothing to apply uniformly.
    """
    rng = np.random.default_rng(seed)
    n = len(pairs)
    indices = np.arange(n)

    # Decile bins of the label.
    q = np.quantile(labels, np.linspace(0, 1, 11))
    # Avoid zero-width bins by nudging duplicates.
    q = np.unique(q)
    if len(q) < 2:
        return _dict(*_stratified_partition(rng, indices, ratios))
    bins = np.clip(np.digitize(labels, q[1:-1]), 0, len(q) - 1)

    trains, vals, tests = [], [], []
    for b in np.unique(bins):
        ids = indices[bins == b]
        tr, va, te = _stratified_partition(rng, ids, ratios)
        trains.append(tr)
        vals.append(va)
        tests.append(te)
    return _dict(
        np.concatenate(trains),
        np.concatenate(vals),
        np.concatenate(tests),
    )


def _cold_entity_split(
    pairs: np.ndarray,
    entity_col: int,
    seed: int,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> Dict[str, np.ndarray]:
    """Split so that every unique entity is in exactly one of train/val/test.

    ``entity_col`` is 0 for drugs and 1 for targets.
    """
    rng = np.random.default_rng(seed)
    entities = np.unique(pairs[:, entity_col])
    tr_e, va_e, te_e = _stratified_partition(rng, entities, ratios)
    sets = {int(e): "train" for e in tr_e}
    sets.update({int(e): "val" for e in va_e})
    sets.update({int(e): "test" for e in te_e})

    assigned = np.array([sets[int(e)] for e in pairs[:, entity_col]])
    return {
        "train": np.where(assigned == "train")[0],
        "val": np.where(assigned == "val")[0],
        "test": np.where(assigned == "test")[0],
    }


def _cold_pair_split(
    pairs: np.ndarray,
    seed: int,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> Dict[str, np.ndarray]:
    """Cold-pair: both drug and target must be unseen at test time.

    We partition drugs and targets independently, then assign each pair
    to a split only if both sides agree. Pairs where the two sides fall
    into different splits are discarded from the evaluation; this shrinks
    the effective val/test sizes, which is the reason cold-pair is the
    hardest regime.
    """
    rng = np.random.default_rng(seed)
    drugs = np.unique(pairs[:, 0])
    targets = np.unique(pairs[:, 1])

    # Independent drug and target partitions.
    tr_d, va_d, te_d = _stratified_partition(rng, drugs, ratios)
    tr_t, va_t, te_t = _stratified_partition(rng, targets, ratios)

    drug_split = {int(e): "train" for e in tr_d}
    drug_split.update({int(e): "val" for e in va_d})
    drug_split.update({int(e): "test" for e in te_d})

    target_split = {int(e): "train" for e in tr_t}
    target_split.update({int(e): "val" for e in va_t})
    target_split.update({int(e): "test" for e in te_t})

    out = {"train": [], "val": [], "test": []}
    for i, (d, t) in enumerate(pairs):
        d_s = drug_split[int(d)]
        t_s = target_split[int(t)]
        if d_s == t_s:
            out[d_s].append(i)
        # else: boundary pair, discarded
    return {k: np.array(v, dtype=np.int64) for k, v in out.items()}


def _dict(train, val, test) -> Dict[str, np.ndarray]:
    return {"train": np.asarray(train), "val": np.asarray(val), "test": np.asarray(test)}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------
def make_splits(
    cache: Dict,
    split_type: str,
    seed: int,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> Dict[str, np.ndarray]:
    """Dispatch to the appropriate split routine.

    Parameters
    ----------
    cache : dict
        Output of ``build_cache``.
    split_type : {"random", "cold_drug", "cold_target", "cold_pair"}
    seed : int
        Deterministic seed. Same seed => same split, regardless of model.
    """
    pairs = cache["pairs"].numpy()
    labels = cache["labels"].numpy()

    if split_type == "random":
        return _random_split(pairs, labels, seed, ratios)
    if split_type == "cold_drug":
        return _cold_entity_split(pairs, entity_col=0, seed=seed, ratios=ratios)
    if split_type == "cold_target":
        return _cold_entity_split(pairs, entity_col=1, seed=seed, ratios=ratios)
    if split_type == "cold_pair":
        return _cold_pair_split(pairs, seed=seed, ratios=ratios)
    raise ValueError(f"unknown split_type={split_type!r}")
