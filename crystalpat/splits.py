"""Outer and inner folds. Every function returns one fold number per segment."""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def segment_folds(y, n_folds=10, seed=0):
    """Stratified folds by segment. Recordings may appear on both sides."""
    folds = np.empty(len(y), dtype=int)
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for f, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y)):
        folds[test] = f
    return folds


def group_folds(groups, n_folds=10, seed=0):
    """Random folds of near-equal group counts; a group is never divided."""
    names = np.unique(groups)
    if len(names) < n_folds:
        raise ValueError(f"{len(names)} groups cannot fill {n_folds} folds")
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[g]: position % n_folds for position, g in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


def held_id_folds(ids):
    """One fold per file ID."""
    return np.unique(ids, return_inverse=True)[1]


def mixed_folds(ids, blocks, is_clean):
    """Artifact IDs give the folds; whole clean blocks are added largest first,
    each to the fold with the fewest clean segments (ties: lowest fold)."""
    ids, blocks, is_clean = map(np.asarray, (ids, blocks, is_clean))
    folds = np.empty(len(ids), dtype=int)
    folds[~is_clean] = held_id_folds(ids[~is_clean])
    n_folds = folds[~is_clean].max() + 1
    names, sizes = np.unique(blocks[is_clean], return_counts=True)
    load = np.zeros(n_folds, dtype=int)
    for b in np.argsort(-sizes, kind="stable"):
        target = int(np.argmin(load))
        folds[is_clean & (blocks == names[b])] = target
        load[target] += sizes[b]
    return folds
