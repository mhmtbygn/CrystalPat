"""Neighborhood component feature selection (Yang et al., 2012) by mini-batch SGD.

Maximizes mean_i p_i - lambda * sum_r w_r^2, where p_i is the probability that a
stochastic nearest neighbor of i has the same label under the distance
sum_r w_r^2 |x_ir - x_jr|. Table S2 fixes batch 10, 5 passes, lambda = 1/N, unit
initial weights and an initial step tuned on 100 observations. The step decay and
the tuning grid are not stated there; see ASSUMPTIONS.md (A1).
"""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True, fastmath=True)
def _objective_gradient(x, y, w, batch, lam):
    """Mean of -p_i over the batch plus the penalty, and its gradient."""
    n, p = x.shape
    b = batch.shape[0]
    w2 = w * w
    grads = np.zeros((b, p), dtype=np.float64)
    losses = np.zeros(b)
    for a in prange(b):
        i = batch[a]
        xi = x[i]
        dist = np.empty(n)
        for j in range(n):
            s = np.float32(0.0)
            xj = x[j]
            for r in range(p):
                s += w2[r] * abs(xi[r] - xj[r])
            dist[j] = s
        dist[i] = 1e300
        nearest = dist.min()
        total = 0.0
        same = 0.0
        for j in range(n):
            q = np.exp(nearest - dist[j]) if j != i else 0.0
            dist[j] = q
            total += q
            if y[j] == y[i]:
                same += q
        p_i = same / total
        losses[a] = -p_i
        g = grads[a]
        for j in range(n):
            q = dist[j] / total
            if q < 1e-10:
                continue
            # d(-p_i)/dw_r = 2 w_r * sum_j q_ij |d_r| (1[same] - p_i)
            coef = q * ((1.0 if y[j] == y[i] else 0.0) - p_i)
            xj = x[j]
            for r in range(p):
                g[r] += coef * abs(xi[r] - xj[r])
    grad = np.zeros(p)
    for a in range(b):
        for r in range(p):
            grad[r] += grads[a, r]
    penalty = 0.0
    for r in range(p):
        grad[r] = 2.0 * w[r] * (grad[r] / b + lam)
        penalty += w2[r]
    return losses.mean() + lam * penalty, grad


def _sgd(x, y, lam, step, passes, batch_size, rng):
    n, p = x.shape
    w = np.ones(p, dtype=np.float32)
    k = 0
    for _ in range(passes):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            _, grad = _objective_gradient(x, y, w, order[start : start + batch_size], lam)
            k += 1
            w = (w - step / np.sqrt(k) * grad).astype(np.float32)
            if not np.isfinite(w).all():
                return None
    return w


def tune_step(x, y, rng, batch_size=10, subset=100, grid=None):
    """Initial step with the lowest objective after one pass over a random subset."""
    grid = 2.0 ** np.arange(-6, 14) if grid is None else grid
    idx = rng.permutation(len(x))[:subset]
    xs, ys = np.ascontiguousarray(x[idx]), y[idx]
    lam = 1.0 / len(idx)
    everyone = np.arange(len(idx))
    seed = int(rng.integers(2**31))
    best_step, best = float(grid[0]), np.inf
    for step in grid:
        w = _sgd(xs, ys, lam, step, 1, batch_size, np.random.default_rng(seed))
        if w is None:
            break
        value, _ = _objective_gradient(xs, ys, w, everyone, lam)
        if np.isfinite(value) and value < best:
            best_step, best = float(step), value
    return best_step


def nca_weights(x, y, seed=0, passes=5, batch_size=10, step=None):
    """Nonnegative feature weights for min-max scaled features x (N, p)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.unique(y, return_inverse=True)[1].astype(np.int64)
    rng = np.random.default_rng(seed)
    if step is None:
        step = tune_step(x, y, rng, batch_size)
    w = _sgd(x, y, 1.0 / len(x), step, passes, batch_size, rng)
    if w is None:
        raise FloatingPointError(f"NCA diverged with initial step {step}")
    return np.abs(w).astype(np.float64)
