"""Wavelet baseline and the radial SVMs (Section 3.6, Table S2)."""

import numpy as np
import pywt
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def wavelet_features(x, eps=1e-12):
    """Four statistics of six db4 sub-bands per channel: 24 C features."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    x = x - x.mean(axis=1, keepdims=True)
    columns = []
    for band in pywt.wavedec(x, "db4", mode="symmetric", level=5, axis=1):
        energy = (band**2).sum(axis=1)
        share = band**2 / (energy[:, None] + eps)
        columns += [
            np.log(energy + eps),
            np.abs(band).mean(axis=1),
            band.std(axis=1),
            -(share * np.log(share + eps)).sum(axis=1),
        ]
    return np.stack(columns, axis=2).reshape(len(x), -1)


def fixed_svm():
    """Radial SVM on standardized inputs with C = 1 and gamma = 'scale'."""
    return make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale"))


def tuned_svm(n_features, inner_folds):
    """C in {1, 10, 100} and gamma in {0.3/p, 1/p}, chosen on the given inner folds."""
    grid = {"svc__C": [1, 10, 100], "svc__gamma": [0.3 / n_features, 1.0 / n_features]}
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    return GridSearchCV(model, grid, cv=PredefinedSplit(inner_folds), scoring="accuracy")
