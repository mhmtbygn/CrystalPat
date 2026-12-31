"""Symbolic explanation: Directed Lobish, Cardioish and Algorithm 1 (Section 3.5)."""

from collections import Counter

import numpy as np

from .transform import decode_feature

EMOTIV_14 = (
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
)
DLOB = {
    "AF3": "FL", "F7": "FL", "F3": "FL", "FC5": "FL", "T7": "TL", "P7": "PL", "O1": "OL",
    "O2": "OR", "P8": "PR", "T8": "TR", "FC6": "FR", "F4": "FR", "F8": "FR", "AF4": "FR",
}
ECG_12 = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
CARDIOISH = dict(
    zip(
        ECG_12,
        ("Ld1", "Ld2", "Ld3", "AVR", "AVL", "AVF", "V1S", "V2S", "V3A", "V4A", "V5L", "V6L"),
    )
)
TYPES = ("Texture", "Edge", "Corner", "Breakpoint")


def transition_type(a, b):
    """Algorithm 1 for two consecutive symbols."""
    if a == b:
        return "Texture"
    la = "".join(ch for ch in a if ch.isalpha())
    lb = "".join(ch for ch in b if ch.isalpha())
    if la[0] == lb[0]:
        return "Edge"
    if la[1] == lb[1]:
        return "Corner"
    return "Breakpoint"


def sentence(selected, channels, symbols, order="column"):
    """Symbols of the selected features in ranking order: 2m symbols for m features."""
    out = []
    for e in selected:
        _, q, w = decode_feature(e, len(channels), order)
        out += [symbols[channels[q]], symbols[channels[w]]]
    return out


def normalized_entropy(items, n_categories):
    """Eq. (15) in percent."""
    counts = np.array(list(Counter(items).values()), dtype=float)
    p = counts / counts.sum()
    return float(-100 * (p * np.log2(p)).sum() / np.log2(n_categories))


def transition_statistics(words, n_shuffles=100_000, seed=0):
    """Observed and expected counts of each type over the 2m - 1 transitions.

    Expected counts come from random orders of the same symbols.
    """
    names, codes = np.unique(words, return_inverse=True)
    lookup = np.array([[TYPES.index(transition_type(a, b)) for b in names] for a in names])

    def count(sequence):
        return np.bincount(lookup[sequence[:-1], sequence[1:]], minlength=4)

    observed = count(codes)
    rng = np.random.default_rng(seed)
    drawn = np.array([count(rng.permutation(codes)) for _ in range(n_shuffles)])
    out = {}
    for t, name in enumerate(TYPES):
        upper = (1 + (drawn[:, t] >= observed[t]).sum()) / (n_shuffles + 1)
        lower = (1 + (drawn[:, t] <= observed[t]).sum()) / (n_shuffles + 1)
        out[name] = {
            "observed": int(observed[t]),
            "expected": float(drawn[:, t].mean()),
            "p_two_sided": float(min(1.0, 2 * min(upper, lower))),
        }
    return out


def selection_stability(selections, n_features):
    """Nogueira, Sechidis and Brown (2018) stability of feature sets across folds."""
    z = np.zeros((len(selections), n_features))
    for row, chosen in zip(z, selections):
        row[list(chosen)] = 1
    m = len(z)
    mean_size = z.sum(axis=1).mean() / n_features
    variance = m / (m - 1) * z.mean(axis=0) * (1 - z.mean(axis=0))
    return float(1 - variance.mean() / (mean_size * (1 - mean_size)))
