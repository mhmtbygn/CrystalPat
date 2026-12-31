"""Crystal Transformation (Eqs. 1-4) and transition table feature extraction (Eqs. 9-10).

Signals have shape (samples, channels). Indices are zero-based in code; the
equation numbers refer to the manuscript, which counts from one.
"""

import numpy as np
from numba import njit, prange

WINDOW = 6
N_BRANCHES = 8


def crystal_edges(window=WINDOW):
    """(minuend, subtrahend) sample offsets of each branch: the edges of K(2, W-2)."""
    interior = range(1, window - 1)
    return np.array(
        [(0, a) for a in interior] + [(window - 1, a) for a in interior], dtype=np.int64
    )


def incidence_matrix(window=WINDOW):
    """Signed incidence matrix B of Eq. (3)."""
    edges = crystal_edges(window)
    b = np.zeros((len(edges), window), dtype=int)
    for row, (plus, minus) in enumerate(edges):
        b[row, plus], b[row, minus] = 1, -1
    return b


@njit(cache=True)
def _stable_order(values, order):
    # Insertion sort: ascending, and equal values keep the order of the channels.
    for i in range(values.shape[0]):
        v = values[i]
        j = i
        while j > 0 and values[order[j - 1]] > v:
            order[j] = order[j - 1]
            j -= 1
        order[j] = i


@njit(cache=True)
def _crystal_orderings(x, edges, window):
    n_windows = x.shape[0] - window + 1
    n_channels = x.shape[1]
    out = np.empty((edges.shape[0], n_windows, n_channels), dtype=np.int64)
    d = np.empty(n_channels)
    for u in range(edges.shape[0]):
        plus, minus = edges[u, 0], edges[u, 1]
        for t in range(n_windows):
            for c in range(n_channels):
                d[c] = x[t + plus, c] - x[t + minus, c]
            _stable_order(d, out[u, t])
    return out


@njit(cache=True)
def _raw_orderings(x):
    out = np.empty(x.shape, dtype=np.int64)
    for t in range(x.shape[0]):
        _stable_order(x[t].copy(), out[t])
    return out


@njit(cache=True)
def _transition_table(ordering, across_windows):
    n_windows, n_channels = ordering.shape
    table = np.zeros((n_channels, n_channels), dtype=np.int64)
    for t in range(n_windows):
        for j in range(n_channels - 1):
            table[ordering[t, j], ordering[t, j + 1]] += 1
        if across_windows and t + 1 < n_windows:
            table[ordering[t, n_channels - 1], ordering[t + 1, 0]] += 1
    return table


@njit(cache=True)
def _same_rank_table(ordering):
    n_windows, n_channels = ordering.shape
    table = np.zeros((n_channels, n_channels), dtype=np.int64)
    for t in range(n_windows - 1):
        for j in range(n_channels):
            table[ordering[t, j], ordering[t + 1, j]] += 1
    return table


@njit(cache=True, parallel=True)
def _crystal_batch(x, edges, window, across_windows):
    n, c, b = x.shape[0], x.shape[2], edges.shape[0]
    out = np.zeros((n, b, c, c), dtype=np.int64)
    for i in prange(n):
        orderings = _crystal_orderings(x[i], edges, window)
        for u in range(b):
            out[i, u] = _transition_table(orderings[u], across_windows)
    return out


def _as_batch(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError("expected (samples, channels) or (segments, samples, channels)")
    if not np.isfinite(x).all():
        raise ValueError("signals contain NaN or infinite values")
    return x


def _vectorize(tables, order):
    """Flatten (n, tables, C, C). 'column' is Eq. (10); 'row' is the older Python order."""
    if order == "column":
        tables = tables.transpose(0, 1, 3, 2)
    elif order != "row":
        raise ValueError("order must be 'column' or 'row'")
    return tables.reshape(len(tables), -1).astype(np.float64)


def crystal_orderings(x, window=WINDOW):
    """T_u(t) of Eq. (4) for one signal: array (branches, windows, channels)."""
    x = _as_batch(x)[0]
    if len(x) < window:
        raise ValueError("signal is shorter than the window")
    return _crystal_orderings(x, crystal_edges(window), window)


def crystal_tables(x, window=WINDOW, across_windows=True):
    """Transition tables (segments, branches, C, C); entry [q, w] counts q followed by w."""
    x = _as_batch(x)
    if x.shape[1] < window:
        raise ValueError("signal is shorter than the window")
    return _crystal_batch(x, crystal_edges(window), window, across_windows)


def crystal_features(x, window=WINDOW, across_windows=True, order="column"):
    """CrystalPat features: 8 C^2 per segment for the default window of six samples."""
    return _vectorize(crystal_tables(x, window, across_windows), order)


def raw_rank_features(x, order="column"):
    """The same counting applied to the raw channel values (no differencing): C^2 features."""
    x = _as_batch(x)
    tables = np.stack([_transition_table(_raw_orderings(s), True) for s in x])
    return _vectorize(tables[:, None], order)


def ttpat_features(x, order="column"):
    """TTPat as described in Table S2: consecutive ranks (counted as in Eq. 9), and the
    same rank in consecutive samples. 2 C^2 features. See ASSUMPTIONS.md (A5)."""
    tables = []
    for s in _as_batch(x):
        ordering = _raw_orderings(s)
        tables.append([_transition_table(ordering, True), _same_rank_table(ordering)])
    return _vectorize(np.array(tables), order)


def decode_feature(e, n_channels, order="column"):
    """Eq. (14): zero-based feature index -> zero-based (branch, from channel, to channel)."""
    u, rest = divmod(int(e), n_channels**2)
    major, minor = divmod(rest, n_channels)
    if order == "column":
        return u, minor, major
    if order == "row":
        return u, major, minor
    raise ValueError("order must be 'column' or 'row'")
