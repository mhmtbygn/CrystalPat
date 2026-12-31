"""Cumulative weighted iterative NCA (CWINCA), Eqs. (11)-(12)."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True, fastmath=True)
def _prefix_correct(x, y, folds, first, last):
    """Correct out-of-fold 1-NN (city block) predictions for each prefix first..last.

    Distances are updated one feature at a time, so the cost is O(N^2 last).
    """
    n = x.shape[0]
    hits = np.zeros((n, last - first + 1), dtype=np.int64)
    for i in prange(n):
        dist = np.zeros(n, dtype=np.float64)
        for r in range(last):
            v = x[i, r]
            for j in range(n):
                dist[j] += abs(v - x[j, r])
            if r + 1 >= first:
                best, arg = np.inf, -1
                for j in range(n):
                    if folds[j] != folds[i] and dist[j] < best:
                        best, arg = dist[j], j
                hits[i, r + 1 - first] = arg >= 0 and y[arg] == y[i]
    out = np.zeros(last - first + 1, dtype=np.int64)
    for i in range(n):
        out += hits[i]
    return out


def cumulative_range(weights, low=0.50, high=0.99):
    """Descending feature ranking Id, and v(low), v(high) of Eq. (11)."""
    ranking = np.argsort(-weights, kind="stable")
    cumulative = np.cumsum(weights[ranking])
    if not cumulative[-1] > 0:
        raise ValueError("all feature weights are zero")
    share = cumulative / cumulative[-1]
    v = [int(np.argmax(share >= tau - 1e-12)) + 1 for tau in (low, high)]
    return ranking, v[0], v[1]


def cwinca(z, y, folds, weights, low=0.50, high=0.99):
    """Selected feature indices. z is standardized; folds holds inner fold numbers.

    Ties in accuracy keep the shortest prefix.
    """
    ranking, first, last = cumulative_range(weights, low, high)
    ordered = np.asfortranarray(z[:, ranking[:last]], dtype=np.float64)
    correct = _prefix_correct(ordered, np.asarray(y), np.asarray(folds), first, last)
    size = first + int(np.argmax(correct))
    return ranking[:size], {"range": (first, last), "correct": correct}
