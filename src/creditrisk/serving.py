"""Scoring service used by the CLI and the FastAPI app. Loads only JSON artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from creditrisk.config import ROOT
from creditrisk.data import MODEL_FEATURES
from creditrisk.models import ChallengerArtifact
from creditrisk.policy import breakeven_pd, policy_config
from creditrisk.scorecard import Scorecard

ARTIFACTS = ROOT / "artifacts"

INPUT_ALIASES = {"NumberRealEstateLoansOrLines": "NumberRealEstateLoansOrLines"}


def _row(applicant: dict[str, Any]) -> pd.DataFrame:
    """Build a model-ready row. Missing income/dependents become NaN (flags are derived)."""
    raw = {
        f: applicant.get(f)
        for f in MODEL_FEATURES
        if f
        not in (
            "MonthlyIncome_missing",
            "NumberOfDependents_missing",
            "SentinelFlag",
            "UtilizationOver1Flag",
        )
    }
    late_cols = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ]
    sentinel = int(any(applicant.get(c) in (96, 98) for c in late_cols))
    util_raw = float(applicant["RevolvingUtilizationOfUnsecuredLines"])
    raw["RevolvingUtilizationOfUnsecuredLines"] = min(util_raw, 1.0)
    raw["UtilizationOver1Flag"] = int(util_raw > 1.0)
    raw["SentinelFlag"] = sentinel
    raw["MonthlyIncome_missing"] = int(applicant.get("MonthlyIncome") is None)
    raw["NumberOfDependents_missing"] = int(applicant.get("NumberOfDependents") is None)
    row = {k: (np.nan if v is None else float(v)) for k, v in raw.items()}
    return pd.DataFrame([row])[MODEL_FEATURES]


class Service:
    def __init__(self, champion: Scorecard, challenger: ChallengerArtifact) -> None:
        self.champion = champion
        self.challenger = challenger
        self.policy = policy_config()
        self.cut = breakeven_pd(self.policy["gain"], self.policy["loss"])

    @classmethod
    def load(cls) -> Service:
        import json

        sc = Scorecard.from_dict(json.loads((ARTIFACTS / "scorecard.json").read_text(encoding="utf-8")))
        ch = ChallengerArtifact.load(ARTIFACTS)
        return cls(sc, ch)

    def decide(self, applicant: dict[str, Any]) -> dict[str, Any]:
        X = _row(applicant)
        pd_champ = float(self.champion.predict_pd(X)[0])
        score = float(self.champion.score(X)[0])
        approve = pd_champ < self.cut
        reasons = [] if approve else self.champion.reason_codes(X, k=4)[0]
        return {
            "decision": "approve" if approve else "decline",
            "pd_champion_scorecard": round(pd_champ, 6),
            "score": round(score, 1),
            "decision_rule": f"approve iff PD < {self.cut:.4f} (break-even from gain/loss policy)",
            "pd_challenger_reference_only": round(float(self.challenger.predict_pd(X)[0]), 6),
            "reason_codes": reasons,
        }
