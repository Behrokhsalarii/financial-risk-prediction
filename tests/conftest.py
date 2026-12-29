from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RAW_COLS = [
    "SeriousDlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def make_synthetic(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Small synthetic frame with the same schema and a real (learnable) signal.
    Used by CI so tests never depend on the Kaggle-licensed file."""
    rng = np.random.default_rng(seed)
    util = rng.beta(0.5, 2.0, n) * 1.2
    age = rng.integers(21, 90, n).astype(float)
    late30 = rng.poisson(0.3, n).astype(float)
    late60 = rng.poisson(0.1, n).astype(float)
    late90 = rng.poisson(0.1, n).astype(float)
    debt = rng.lognormal(-1, 1.2, n)
    income = rng.lognormal(8.5, 0.6, n)
    income[rng.random(n) < 0.2] = np.nan
    lines = rng.integers(0, 20, n).astype(float)
    re = rng.integers(0, 4, n).astype(float)
    dep = rng.integers(0, 5, n).astype(float)
    dep[rng.random(n) < 0.1] = np.nan
    logit = (
        -3.0 + 1.5 * util + 0.6 * late30 + 0.9 * late60 + 1.2 * late90 + 0.3 * np.log1p(debt) - 0.02 * (age - 50) * 0.1
    )
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame(
        {
            "SeriousDlqin2yrs": y,
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late30,
            "DebtRatio": debt,
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": lines,
            "NumberOfTimes90DaysLate": late90,
            "NumberRealEstateLoansOrLines": re,
            "NumberOfTime60-89DaysPastDueNotWorse": late60,
            "NumberOfDependents": dep,
        }
    )
    return df[RAW_COLS]


@pytest.fixture(scope="session")
def synth() -> pd.DataFrame:
    return make_synthetic()
