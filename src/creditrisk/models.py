"""Challenger models and a dependency-free, pickle-free artifact format.

All models share one preprocessing contract (fit on TRAIN): cap at the train 99.5th
percentile, then impute train medians. Missingness flags are features in their own right.
Gradient-boosting models are saved in their native text/JSON formats so the deployed object
is exactly the object that was evaluated (audit F-03). Pickle is never used.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from creditrisk.calibration import Platt
from creditrisk.transformers import TrainCapper

SEED_DEFAULT = 42


def make_preprocessor(quantile: float) -> Any:
    from sklearn.pipeline import Pipeline

    return Pipeline([("cap", TrainCapper(quantile)), ("impute", SimpleImputer(strategy="median"))])


def make_linear(quantile: float, C: float = 1.0) -> Any:
    return make_pipeline(make_preprocessor(quantile), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def make_rf(quantile: float, min_samples_leaf: int, seed: int) -> Any:
    return make_pipeline(
        make_preprocessor(quantile),
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=min_samples_leaf,
            n_jobs=2,
            random_state=seed,
        ),
    )


def fit_xgb(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    max_depth: int,
    seed: int,
    rounds: int,
    patience: int,
    scale_pos_weight: float = 1.0,
) -> Any:
    from xgboost import XGBClassifier

    m = XGBClassifier(
        n_estimators=rounds,
        learning_rate=0.05,
        max_depth=max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=patience,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=2,
    )
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def fit_lgbm(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    num_leaves: int,
    seed: int,
    rounds: int,
    patience: int,
) -> Any:
    import lightgbm as lgb

    m = lgb.LGBMClassifier(
        n_estimators=rounds,
        learning_rate=0.05,
        num_leaves=num_leaves,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(patience, verbose=False)])
    return m


# ---------- artifact: preprocessing + booster + Platt, JSON only ----------


@dataclass
class ChallengerArtifact:
    features: list[str]
    caps: np.ndarray
    medians: np.ndarray
    kind: str  # "xgboost" or "lightgbm"
    booster: Any
    platt: Platt

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        arr = X[self.features].to_numpy(dtype=float)
        arr = np.minimum(arr, self.caps)
        return np.where(np.isnan(arr), self.medians, arr)

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        arr = self._prep(X)
        if self.kind == "xgboost":
            return self.booster.predict_proba(arr)[:, 1]
        return self.booster.predict_proba(arr)[:, 1]

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.platt.transform(self.predict_raw(X))

    def save(self, directory: Path) -> dict[str, str]:
        directory.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        if self.kind == "xgboost":
            p = directory / "challenger_xgboost.json"
            self.booster.save_model(p)
        else:
            p = directory / "challenger_lightgbm.txt"
            self.booster.booster_.save_model(str(p))
        files["booster"] = p.name
        meta = {
            "features": self.features,
            "caps": self.caps.tolist(),
            "medians": self.medians.tolist(),
            "kind": self.kind,
            "platt": self.platt.to_dict(),
            "booster_file": p.name,
        }
        mp = directory / "challenger_meta.json"
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        files["meta"] = mp.name
        return files

    @classmethod
    def load(cls, directory: Path) -> ChallengerArtifact:
        meta = json.loads((directory / "challenger_meta.json").read_text(encoding="utf-8"))
        if meta["kind"] == "xgboost":
            from xgboost import XGBClassifier

            booster: Any = XGBClassifier()
            booster.load_model(directory / meta["booster_file"])
        else:
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(directory / meta["booster_file"]))
            booster = _LGBWrapper(booster)
        return cls(
            features=meta["features"],
            caps=np.asarray(meta["caps"]),
            medians=np.asarray(meta["medians"]),
            kind=meta["kind"],
            booster=booster,
            platt=Platt.from_dict(meta["platt"]),
        )


class _LGBWrapper:
    """Gives a native lightgbm.Booster the sklearn predict_proba interface."""

    def __init__(self, booster: Any) -> None:
        self.booster = booster

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.booster.predict(X)
        return np.column_stack([1 - p, p])


def build_artifact(
    kind: str,
    booster: Any,
    features: list[str],
    caps: np.ndarray,
    medians: np.ndarray,
    platt: Platt,
) -> ChallengerArtifact:
    return ChallengerArtifact(features=features, caps=caps, medians=medians, kind=kind, booster=booster, platt=platt)
