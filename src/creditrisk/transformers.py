"""Fit-on-train transformers. Every statistic (median, cap) is learned from TRAIN only."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TrainCapper(BaseEstimator, TransformerMixin):
    """Caps each column at its train upper quantile. NaN is preserved."""

    def __init__(self, quantile: float = 0.995) -> None:
        self.quantile = quantile

    def fit(self, X: np.ndarray, y: object = None) -> TrainCapper:
        self.caps_ = np.nanquantile(np.asarray(X, dtype=float), self.quantile, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        return np.minimum(arr, self.caps_)
