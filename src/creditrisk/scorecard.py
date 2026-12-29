"""Champion model: WoE logistic scorecard with PDO scaling and reason codes.

Mathematics
-----------
For each feature j, values are binned on TRAIN. Weight of evidence of bin b:
    woe_jb = ln( %good_jb / %bad_jb )          (smoothed counts, so bins are never empty)
A logistic regression is fitted on woe features with target = default:
    logit(PD) = b0 + sum_j beta_j * woe_j(x)
Scaling (points to double the good:bad odds every `pdo` points, `base_score` at `base_odds`):
    factor = pdo / ln 2,  offset = base_score - factor * ln(base_odds)
    score  = offset - factor * logit(PD)      (higher score = lower risk)
Points for bin b of feature j:  pts_jb = -factor * beta_j * woe_jb
Therefore score = offset - factor*b0 + sum_j pts_j(x). This additivity gives exact
reason codes: a feature's deficit is (best achievable points) - (applicant's points).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from creditrisk.config import load_base

REASON_TEXT: dict[str, str] = {
    "RevolvingUtilizationOfUnsecuredLines": "High balance relative to unsecured credit limits",
    "age": "Age profile associated with higher historical default rates in this portfolio",
    "NumberOfTime30-59DaysPastDueNotWorse": "Recent 30-59 day late payments",
    "DebtRatio": "High debt payments relative to income",
    "MonthlyIncome": "Reported monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Number of open credit lines and loans",
    "NumberOfTimes90DaysLate": "Past 90+ day delinquencies",
    "NumberRealEstateLoansOrLines": "Number of real-estate loans or lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "Recent 60-89 day late payments",
    "NumberOfDependents": "Number of dependents",
    "MonthlyIncome_missing": "Income not reported",
    "NumberOfDependents_missing": "Dependents not reported",
    "SentinelFlag": "Reporting-code (96/98) present in late-payment history",
    "UtilizationOver1Flag": "Utilisation reported above the credit limit",
}


@dataclass
class FeatureBins:
    name: str
    mode: str  # "exact" for low-cardinality integers, "quantile" otherwise
    keys: np.ndarray  # exact values or interior quantile edges
    woe: np.ndarray = field(default_factory=lambda: np.empty(0))
    labels: list[str] = field(default_factory=list)
    counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))

    @property
    def n_regular(self) -> int:
        return len(self.keys) + 1 if self.mode == "quantile" else len(self.keys)

    @property
    def n_total(self) -> int:
        return self.n_regular + 1  # + missing bin

    def index(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        missing = np.isnan(x)
        if self.mode == "exact":
            idx = np.searchsorted(self.keys, np.where(missing, self.keys[0], x))
            idx = np.clip(idx, 0, len(self.keys) - 1)
        else:
            idx = np.searchsorted(self.keys, np.where(missing, 0.0, x), side="right")
        idx = np.where(missing, self.n_regular, idx)
        return idx.astype(int)


def _fit_bins(name: str, x: np.ndarray, y: np.ndarray, n_bins: int, smooth: float) -> FeatureBins:
    """Bin one feature on TRAIN.

    * Low-cardinality integers -> exact categories. Rare values (< min_count rows) are not
      given their own bin; they fall into the next higher retained category.
    * Otherwise -> quantile edges, strictly inside the observed range (no empty first bin).
    Empty bins (no train rows, e.g. an unseen 'missing') get WoE = 0 (neutral), not a
    smoothing artefact, so unseen categories never move the score.
    """
    valid = x[~np.isnan(x)]
    uniq, counts = np.unique(valid, return_counts=True)
    integer_like = np.all(np.mod(valid, 1) == 0) if len(valid) else False
    min_count = max(50, int(0.001 * len(valid)))
    if len(uniq) <= n_bins or (integer_like and len(uniq) <= 25):
        keys = uniq[counts >= min_count]
        if len(keys) == 0:
            keys = uniq[:1]
        fb = FeatureBins(name=name, mode="exact", keys=keys)
    else:
        edges = np.unique(np.nanquantile(valid, np.linspace(0, 1, n_bins + 1)[1:-1]))
        edges = edges[(edges > valid.min()) & (edges < valid.max())]
        fb = FeatureBins(name=name, mode="quantile", keys=edges)
    idx = fb.index(x)
    raw_good = np.bincount(idx[y == 0], minlength=fb.n_total).astype(float)
    raw_bad = np.bincount(idx[y == 1], minlength=fb.n_total).astype(float)
    good = raw_good + smooth
    bad = raw_bad + smooth
    woe = np.log((good / good.sum()) / (bad / bad.sum()))
    woe[(raw_good + raw_bad) == 0] = 0.0
    fb.woe = woe
    fb.labels = _labels(fb)
    fb.counts = (raw_good + raw_bad).astype(int)
    return fb


def _labels(fb: FeatureBins) -> list[str]:
    if fb.mode == "exact":
        labs = [f"= {v:g}" for v in fb.keys]
    else:
        edges = [-np.inf, *fb.keys.tolist(), np.inf]
        labs = [f"[{edges[i]:.4g}, {edges[i + 1]:.4g})" for i in range(fb.n_regular)]
    return [*labs, "missing"]


class Scorecard:
    """Interpretable champion model. Fit on TRAIN only."""

    def __init__(
        self,
        features: list[str],
        n_bins: int,
        smooth: float,
        base_score: float,
        pdo: float,
        base_odds: float | None = None,
    ) -> None:
        self.features = features
        self.n_bins = n_bins
        self.smooth = smooth
        self.base_score = base_score
        self.pdo = pdo
        self.base_odds = base_odds
        self.bins: dict[str, FeatureBins] = {}
        self.beta: np.ndarray = np.empty(0)
        self.b0: float = 0.0
        self.recalibration: dict[str, Any] | None = None

    # ----- fitting -----
    def fit(self, X: pd.DataFrame, y: np.ndarray, C: float = 1.0) -> Scorecard:
        y = np.asarray(y).astype(int)
        p = float(y.mean())
        self.base_odds = (1 - p) / p if self.base_odds is None else self.base_odds
        for f in self.features:
            self.bins[f] = _fit_bins(f, X[f].to_numpy(dtype=float), y, self.n_bins, self.smooth)
        W = self._woe_matrix(X)
        lr = LogisticRegression(C=C, max_iter=1000)
        lr.fit(W, y)
        self.beta = lr.coef_.ravel()
        self.b0 = float(lr.intercept_[0])
        return self

    def recalibrate(self, a: float, c: float) -> None:
        """Fold a validation-fitted Platt map z' = a*z + c into the coefficients.
        Points stay exactly additive: beta' = a*beta, b0' = a*b0 + c. No new parameters appear
        in the scorecard, so the printed points table remains the complete model."""
        self.beta = self.beta * a
        self.b0 = a * self.b0 + c
        self.recalibration = {"method": "platt_on_validation", "a": a, "c": c}

    # ----- derived quantities -----
    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        assert self.base_odds is not None
        return self.base_score - self.factor * math.log(self.base_odds)

    def _woe_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for f in self.features:
            fb = self.bins[f]
            cols.append(fb.woe[fb.index(X[f].to_numpy(dtype=float))])
        return np.column_stack(cols)

    def points_table(self) -> list[dict[str, Any]]:
        """Points per bin, the scorecard that a credit officer would print."""
        rows: list[dict[str, Any]] = []
        for j, f in enumerate(self.features):
            fb = self.bins[f]
            for b, label in enumerate(fb.labels):
                rows.append(
                    {
                        "feature": f,
                        "bin": label,
                        "train_rows": int(fb.counts[b]),
                        "woe": float(fb.woe[b]),
                        "points": float(-self.factor * self.beta[j] * fb.woe[b]),
                    }
                )
        return rows

    def intercept_points(self) -> float:
        return float(self.offset - self.factor * self.b0)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        z = self.b0 + self._woe_matrix(X) @ self.beta
        return 1.0 / (1.0 + np.exp(-z))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        pts = self._points_matrix(X)
        return self.intercept_points() + pts.sum(axis=1)

    def _points_matrix(self, X: pd.DataFrame) -> np.ndarray:
        return -self.factor * self._woe_matrix(X) * self.beta

    def reason_codes(self, X: pd.DataFrame, k: int = 4) -> list[list[dict[str, Any]]]:
        """Top-k reasons per row: features whose points fall furthest below their best bin.

        The max attainable points per feature are computed from the fitted table, so the
        codes are exact for the scorecard (no approximation such as local SHAP).
        """
        pts = self._points_matrix(X)
        best = np.array([(-self.factor * self.beta[j] * self.bins[f].woe).max() for j, f in enumerate(self.features)])
        deficit = best[None, :] - pts
        out: list[list[dict[str, Any]]] = []
        for row in deficit:
            order = np.argsort(-row)
            codes = []
            for j in order[:k]:
                if row[j] <= 1e-9:
                    break
                codes.append(
                    {
                        "feature": self.features[j],
                        "points_lost": round(float(row[j]), 2),
                        "reason": REASON_TEXT.get(self.features[j], self.features[j]),
                    }
                )
            out.append(codes)
        return out

    # ----- serialisation (JSON, no pickle) -----
    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "woe_logistic_scorecard",
            "features": self.features,
            "n_bins": self.n_bins,
            "smooth": self.smooth,
            "base_score": self.base_score,
            "pdo": self.pdo,
            "base_odds": self.base_odds,
            "b0": self.b0,
            "beta": self.beta.tolist(),
            "recalibration": self.recalibration,
            "bins": {
                f: {
                    "mode": b.mode,
                    "keys": b.keys.tolist(),
                    "woe": b.woe.tolist(),
                    "labels": b.labels,
                    "counts": b.counts.tolist(),
                }
                for f, b in self.bins.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Scorecard:
        sc = cls(d["features"], d["n_bins"], d["smooth"], d["base_score"], d["pdo"], d["base_odds"])
        sc.b0 = d["b0"]
        sc.beta = np.asarray(d["beta"])
        sc.recalibration = d.get("recalibration")
        for f, b in d["bins"].items():
            sc.bins[f] = FeatureBins(
                name=f,
                mode=b["mode"],
                keys=np.asarray(b["keys"]),
                woe=np.asarray(b["woe"]),
                labels=b["labels"],
                counts=np.asarray(b.get("counts", []), dtype=int),
            )
        return sc


def default_scorecard(features: list[str]) -> Scorecard:
    cfg = load_base()["scorecard"]
    return Scorecard(features, cfg["n_bins"], cfg["woe_smoothing"], cfg["base_score"], cfg["pdo"])
