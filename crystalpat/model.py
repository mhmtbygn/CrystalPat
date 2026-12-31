"""Nested selection and classification (Section 3.4)."""

import numpy as np

from .nca import nca_weights
from .selection import cwinca
from .tknn import choose_rule, inner_outcomes, knn_outcomes, majority


def _safe(scale):
    return np.where(scale > 0, scale, 1.0)


class TransitionClassifier:
    """CWINCA followed by tkNN.

    Scaling and the NCA ranking are fitted once on the training data. Inner folds
    then choose the prefix length and the voting rule. Test data are never used.
    """

    def __init__(self, seed=0, low=0.50, high=0.99, nca_step=None):
        self.seed, self.low, self.high, self.nca_step = seed, low, high, nca_step

    def fit(self, x, y, inner_folds):
        x = np.asarray(x, dtype=np.float64)
        inner_folds = np.asarray(inner_folds)
        if len(np.unique(inner_folds)) < 2:
            raise ValueError("at least two inner folds are required")
        self.classes_, codes = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)

        low = x.min(axis=0)
        unit = (x - low) / _safe(x.max(axis=0) - low)
        self.weights_ = nca_weights(unit, codes, self.seed, step=self.nca_step)

        self.mean_, self.scale_ = x.mean(axis=0), _safe(x.std(axis=0, ddof=1))
        z = (x - self.mean_) / self.scale_
        self.selected_, self.search_ = cwinca(
            z, codes, inner_folds, self.weights_, self.low, self.high
        )
        self.train_z_, self.train_y_ = z[:, self.selected_], codes
        outcomes = inner_outcomes(self.train_z_, codes, inner_folds, n_classes)
        self.rule_, self.inner_accuracy_ = choose_rule(outcomes, codes, n_classes)
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        z = ((x - self.mean_) / self.scale_)[:, self.selected_]
        n_classes = len(self.classes_)
        outcomes = knn_outcomes(self.train_z_, self.train_y_, z, n_classes)
        rows = outcomes[list(self.rule_)]
        return self.classes_[rows[0] if len(rows) == 1 else majority(rows, n_classes)]
