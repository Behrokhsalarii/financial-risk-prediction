"""Population Stability Index. No time column exists in this dataset, so PSI here compares
random partitions (train vs test). It is NOT an out-of-time stability test; see limitations."""

from __future__ import annotations

import numpy as np


def psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    e_nan, a_nan = np.isnan(expected), np.isnan(actual)
    e, a = expected[~e_nan], actual[~a_nan]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e_cnt = np.histogram(e, bins=edges)[0].astype(float)
    a_cnt = np.histogram(a, bins=edges)[0].astype(float)
    # Missing values are treated as their own bin
    e_cnt = np.append(e_cnt, e_nan.sum())
    a_cnt = np.append(a_cnt, a_nan.sum())
    e_pct = np.clip(e_cnt / e_cnt.sum(), 1e-6, None)
    a_pct = np.clip(a_cnt / a_cnt.sum(), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def psi_label(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "monitor"
    return "retrain / investigate"
