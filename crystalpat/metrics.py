"""Pooled scores, cluster bootstrap and Holm correction (Section 3.7)."""

import numpy as np


def confusion(y_true, y_pred, labels):
    index = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(cm, ([index[v] for v in y_true], [index[v] for v in y_pred]), 1)
    return cm


def scores_from_confusion(cm):
    """All reported scores in percent. Rows are true classes. Accepts a stack of matrices."""
    cm = np.asarray(cm, dtype=float)
    support, predicted = cm.sum(-1), cm.sum(-2)
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    n = support.sum(-1)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)

    recall, precision = ratio(hit, support), ratio(hit, predicted)
    f1 = ratio(2 * hit, support + predicted)
    share = support / n[..., None]
    accuracy = hit.sum(-1) / n
    chance = (support * predicted).sum(-1) / n**2
    covariance = accuracy - chance
    spread = np.sqrt(
        (1 - (predicted**2).sum(-1) / n**2) * (1 - (support**2).sum(-1) / n**2)
    )
    result = {
        "accuracy": accuracy,
        "macro_precision": precision.mean(-1),
        "macro_recall": recall.mean(-1),
        "macro_f1": f1.mean(-1),
        "weighted_precision": (share * precision).sum(-1),
        "weighted_f1": (share * f1).sum(-1),
        "geometric_mean": np.prod(recall, axis=-1) ** (1 / cm.shape[-1]),
        "kappa": ratio(covariance, 1 - chance),
        "mcc": ratio(covariance, spread),
    }
    return {name: 100 * value for name, value in result.items()}


def cluster_bootstrap(y_true, y_pred, clusters, strata=None, n_draws=10_000, seed=2026):
    """95% percentile intervals from resampled whole clusters.

    Pass strata to resample clean blocks separately from artifact IDs.
    """
    labels = np.unique(np.concatenate([y_true, y_pred]))
    clusters = np.asarray(clusters)
    strata = np.zeros(len(clusters), dtype=int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    total = np.zeros((n_draws, len(labels), len(labels)))
    for s in np.unique(strata):
        inside = strata == s
        names = np.unique(clusters[inside])
        matrices = np.array(
            [
                confusion(
                    y_true[inside & (clusters == c)], y_pred[inside & (clusters == c)], labels
                )
                for c in names
            ]
        )
        weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), n_draws)
        total += np.tensordot(weights, matrices, axes=1)
    draws = scores_from_confusion(total)
    return {k: tuple(np.percentile(draws[k], [2.5, 97.5])) for k in ("accuracy", "macro_f1")}


def holm(p_values):
    """Holm-adjusted p values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out
