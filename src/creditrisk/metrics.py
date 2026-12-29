"""Discrimination, calibration and paired-bootstrap inference."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, groups: int = 10) -> tuple[float, float]:
    """Hosmer-Lemeshow chi-square on equal-size risk groups. Returns (statistic, p-value)."""
    order = np.argsort(p)
    chunks = np.array_split(order, groups)
    stat = 0.0
    for c in chunks:
        n = len(c)
        obs = y[c].sum()
        exp = p[c].sum()
        var = max(exp * (1 - exp / n), 1e-12)
        stat += (obs - exp) ** 2 / var
    pval = float(1 - stats.chi2.cdf(stat, df=groups - 2))
    return float(stat), pval


def calibration_table(y: np.ndarray, p: np.ndarray, groups: int = 10) -> list[dict[str, float]]:
    order = np.argsort(p)
    rows = []
    for g, c in enumerate(np.array_split(order, groups), start=1):
        rows.append(
            {
                "group": g,
                "n": int(len(c)),
                "mean_predicted_pd": float(p[c].mean()),
                "observed_default_rate": float(y[c].mean()),
                "abs_gap": float(abs(p[c].mean() - y[c].mean())),
            }
        )
    return rows


def summary(y: np.ndarray, p: np.ndarray, cfg_ece_bins: int = 10) -> dict[str, float]:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    hl_stat, hl_p = hosmer_lemeshow(y, p)
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(y, p, cfg_ece_bins),
        "hosmer_lemeshow_stat": hl_stat,
        "hosmer_lemeshow_p": hl_p,
        "mean_predicted_pd": float(p.mean()),
        "observed_default_rate": float(y.mean()),
        "calibration_in_the_large_gap": float(abs(p.mean() - y.mean())),
        "n": int(len(y)),
        "positives": int(y.sum()),
    }


def paired_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int,
    ci: float,
    seed: int,
) -> dict[str, float]:
    """Bootstrap CI for metric(A) - metric(B) on identical resamples (paired)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        yi = y[idx]
        if yi.min() == yi.max():
            diffs[i] = np.nan
            continue
        diffs[i] = fn(yi, p_a[idx]) - fn(yi, p_b[idx])
    diffs = diffs[~np.isnan(diffs)]
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(diffs, [alpha, 1 - alpha])
    return {
        "diff": float(fn(y, p_a) - fn(y, p_b)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_valid_resamples": int(len(diffs)),
    }


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int,
    ci: float,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        yi = y[idx]
        if yi.min() == yi.max():
            continue
        vals.append(fn(yi, p[idx]))
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(vals, [alpha, 1 - alpha])
    return float(fn(y, p)), float(lo), float(hi)


def auc_fn(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def ap_fn(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p))
