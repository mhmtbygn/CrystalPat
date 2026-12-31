"""tkNN: 60 k-nearest neighbor outcomes, 58 majority votes, best of 118 (Eq. 13)."""

import numpy as np
from scipy.spatial.distance import cdist

DISTANCES = ("cityblock", "euclidean")
WEIGHTINGS = ("equal", "inverse", "squaredinverse")
MAX_K = 10
SETTINGS = [
    (d, w, k) for d in DISTANCES for w in WEIGHTINGS for k in range(1, MAX_K + 1)
]


def _votes_to_label(votes):
    return votes.argmax(axis=1)  # ties go to the smallest label


def _outcomes_from_distances(dist, train_y, n_classes):
    """30 outcomes (weighting x k) for one distance matrix (queries, references)."""
    # A stable sort resolves equal distances by the order of the references.
    near = np.argsort(dist, axis=1, kind="stable")[:, :MAX_K]
    d = np.take_along_axis(dist, near, axis=1)
    onehot = np.eye(n_classes)[train_y[near]]
    out = []
    for weighting in WEIGHTINGS:
        if weighting == "equal":
            w = np.ones_like(d)
        else:
            exact = d == 0
            with np.errstate(divide="ignore"):
                w = 1.0 / d if weighting == "inverse" else 1.0 / d**2
            # An exact match outweighs every neighbor at a positive distance.
            w = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), w)
        cumulative = np.cumsum(onehot * w[:, :, None], axis=1)
        out += [_votes_to_label(cumulative[:, k]) for k in range(MAX_K)]
    return np.array(out)


def knn_outcomes(train_z, train_y, test_z, n_classes):
    """All 60 outcomes for the test rows, in the order of SETTINGS."""
    if len(train_z) < MAX_K:
        raise ValueError(f"tkNN needs at least {MAX_K} reference segments")
    return np.concatenate(
        [
            _outcomes_from_distances(cdist(test_z, train_z, metric), train_y, n_classes)
            for metric in DISTANCES
        ]
    )


def inner_outcomes(z, y, folds, n_classes):
    """Out-of-fold outcomes (60, N) on the training data."""
    out = np.empty((len(SETTINGS), len(y)), dtype=np.int64)
    for f in np.unique(folds):
        held = folds == f
        out[:, held] = knn_outcomes(z[~held], y[~held], z[held], n_classes)
    return out


def majority(outcomes, n_classes):
    """Mode over the first axis; ties go to the smallest label."""
    votes = np.zeros((outcomes.shape[1], n_classes), dtype=np.int64)
    for row in outcomes:
        votes[np.arange(len(row)), row] += 1
    return _votes_to_label(votes)


def choose_rule(outcomes, y, n_classes):
    """Tuple of outcome rows whose vote is most accurate; a single row means no vote."""
    accuracy = (outcomes == y).mean(axis=1)
    order = np.argsort(-accuracy, kind="stable")
    best_rule, best = (int(order[0]),), accuracy[order[0]]
    votes = np.zeros((len(y), n_classes), dtype=np.int64)
    rows = np.arange(len(y))
    for used, index in enumerate(order, start=1):
        votes[rows, outcomes[index]] += 1
        if used >= 3:
            score = (_votes_to_label(votes) == y).mean()
            if score > best:
                best_rule, best = tuple(int(i) for i in order[:used]), score
    return best_rule, float(best)
