"""Post-hoc probability calibration (Platt scaling) fitted on the VALIDATION split only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class Platt:
    coef: float = 1.0
    intercept: float = 0.0

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> Platt:
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(_logit(p_raw).reshape(-1, 1), y)
        self.coef = float(lr.coef_[0, 0])
        self.intercept = float(lr.intercept_[0])
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        z = self.coef * _logit(p_raw) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, Any]:
        return {"method": "platt", "coef": self.coef, "intercept": self.intercept}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Platt:
        return cls(coef=d["coef"], intercept=d["intercept"])
